# 09 · Plan ABI：主机算一次、设备端查表的元数据

> 本讲对象：`csrc/deepep/ops/common/include/cam_moe_layered_plan.h` 的
> `PlanHeader`、`SourcePacketDesc`、`DispatchBatchMeta` 等结构体，以及 `MakePlanLayout`。
> 与 08 的分工：08 讲"HCCL 窗口里的字节怎么排"，本讲讲"plan tensor 里的 int32 元数据怎么排"。
> 两者是**两套独立内存**：plan 是 host 分配、device 读写的持久 GM tensor；window 是 HCCL 注册的通信内存。

---

## 09.0 为什么要 plan

dispatch/combine 需要知道：每个 token 该走哪个 round、哪个 slot、每个目标 server 有几个 member、
每个 local expert 从第几行开始收……这些信息**在 notify 阶段由 host 侧规划一次**，写成一份 int32 数组（plan），
dispatch 和 combine kernel 只读它、按固定偏移取字段。

为什么不每个 kernel 自己算？因为**"一次规划、三方共用"**才能保证三处对同一 token 的 round/slot/row 认知完全一致——
任何一处重算，只要有一处边界条件处理不同，就会出现"A 认为这行是专家 3、B 认为这行是专家 5"，直接数据错乱。

---

## 09.1 常量头（plan.h L16-24）

```cpp
constexpr uint32_t PLAN_MAGIC   = 0x4C4D4F45U;   // "LMOE" ASCII
constexpr uint32_t PLAN_VERSION = 26U;
constexpr uint32_t DISPATCH_CHUNK_TARGET_BYTES = 128U * 1024U;
constexpr int32_t  INVALID_SLOT = -1;
constexpr uint32_t ALIGN_BYTES  = 32U;
constexpr uint32_t CACHE_LINE_ISOLATION_BYTES = 128U;
constexpr uint32_t CONTROL_FLAG_STRIDE = CACHE_LINE_ISOLATION_BYTES;
```

- `PLAN_MAGIC`：`0x4C4D4F45` 拆成 4 字节是 `'L''M''O''E'`。Host 填 plan 时写魔数，device 读前校验，
  防止把旧版本/别的协议生成的 tensor 当成自己的 plan 读（后果是乱读偏移 → 越界或错位）。
- `PLAN_VERSION=26`：ABI 版本。dispatch/combine 必须拒绝不匹配版本（注释 L63）。改任何结构体布局都要 +1。
- `DISPATCH_CHUNK_TARGET_BYTES=128KB`：见 08.2.8 的 chunk 推导。
- `INVALID_SLOT=-1`：packetSlot 数组里"该 token 对这个 server 无 member"的标记。用 -1 而非 0，
  因为 slot 0 是合法槽位；用负值让"未初始化/无效"和"第 0 槽"可区分。
- `ALIGN_BYTES=32`：所有 int32 段起点 32B 对齐（8 个 int32），让后续 RDMA/UB 搬运不跨自然边界。
- `CACHE_LINE_ISOLATION_BYTES=128`、`CONTROL_FLAG_STRIDE=128`：见 08.2.2。

---

## 09.2 `Phase` 枚举（L26-45）——flag 的状态机

```cpp
enum class Phase : uint32_t {
    CONTROL_COUNT_READY = 1,      // 源→目标：count 数据已写
    CONTROL_BASE_READY = 2,       // 目标→源：base(row 起点)已回
    DISPATCH_DATA_READY = 4,      // token 数据已到
    SERVER_FANOUT_DONE = 5,       // 跨机部分 fanout 完成
    PARTIAL_READY = 6,            // partial 已到
    BUFFER_REUSABLE = 7,          // 缓冲可复用
    DISPATCH_FANOUT_READY = 9,    // 节点内 fanout 完成
    DISPATCH_METADATA_READY = 11, // 元数据可读
    DISPATCH_PROXY_REUSABLE = 12, // proxy 缓冲可复用
    COMBINE_OWNER_READY = 16,     // owner 已备好
    COMBINE_OWNER_CONSUMED = 17,
    COMBINE_SOURCE_READY = 18,
    COMBINE_SOURCE_CONSUMED = 19,
    COMBINE_GLOBAL_READY = 20,
    DISPATCH_CHUNK_READY = 21,
    DISPATCH_REUSABLE = 22,
    DISPATCH_REVERSE_DONE = 23,
    DISPATCH_PIPELINE_ERROR = 24,
};
```

**为什么枚举值不连续（1,2,4,5,6,7,9,11,12,16..24）？**
这些数字直接作为 `stateOffset` 里 phase flag 数组的**下标**（`PhaseFlagOffset` L547-553：
`(targetServer*serverNum+sourceServer)*stateLaneStride + phase`）。
不连续是有意的：早期版本删掉的 phase 留下空洞，但**空洞地址不回收**，避免改动已发布 flag 地址导致新旧 kernel 对不上。
`static_cast<uint32_t>(phase)` 直接当下标，所以枚举值必须 < stateLaneStride 的前 16 个槽（16+... 是 stride 的前段）。

### 09.2.1 `ComposeFlag` 与 epoch（L47-50）

```cpp
constexpr uint64_t ComposeFlag(uint64_t epoch, Phase phase) {
    return (epoch << 8U) | static_cast<uint64_t>(phase);
}
```

flag 是 64-bit：**低 8 位放 phase，高 56 位放 epoch**。
- 为什么合并成一个 64-bit 字？RDMA 一次写 8 字节原子，读写不撕裂（配合 64B/128B 隔离）。
- 为什么要 epoch？ping-pong 复用窗口，但**上一批的旧 flag 还留在同一地址**。接收方必须区分"这是本批的 flag"还是"上一批残留"。
  epoch 每批 +1（host 在 plan header 写入，见 09.3），接收方轮询到 `ComposeFlag(thisEpoch, phase)` 才认为有效。
- 为什么 phase 只用低 8 位？24 < 256，足够；高 56 位全给 epoch，`2^56` 批次内不会回绕。
- `epoch` 由 host 侧的 readiness/notify 递增（见 tiling 章 `epoch` 字段）。

### 09.2.2 为什么先 payload 后 flag（发送顺序）

注释在 comm.h L217-220 说得很明确：**ready flag 绝不和 payload 打包进同一个 WQE**。
发送方先发 payload 的 WQE，再单独发一个 8B 的 flag WQE。接收方只轮询那一个 64-bit 字。
否则 PCIe/RoCE 不保证两个不同 cache line 的写序，接收方可能"看到 flag 但 payload 还没落地"。

---

## 09.3 `PlanHeader`（L59-154）——32 个 u32 的头

`static_assert(sizeof(PlanHeader) == 32*sizeof(uint32_t))`（L243）：**头恰好 128B**。
为什么固定 128B？一个 cache line + 各 section 起点对齐，host/device 按固定偏移读字段，字节级稳定。

字段逐组（含义来自 L60-153 注释 + 用途推断）：

| 字段 | 类型 | 含义 | 从哪里来 / 到哪里去 |
|---|---|---|---|
| `magic` | u32 | `0x4C4D4F45` | host 写；device 读前校验 |
| `version` | u32 | 26 | host 写；device 校验 |
| `epochLo/epochHi` | u32×2 | 64-bit epoch | host 每批 +1；`ComposeFlag` 用 |
| `bs` | u32 | 本 rank 实际 token 数 | Python 传入 |
| `maxBs` | u32 | 每 rank 统一容量 | tiling（对齐后） |
| `validRounds` | u32 | 有效轮数 = ceil(bs/slots) | tiling |
| `hiddenSize` | u32 | h（7168） | Python |
| `topk` | u32 | K（8） | Python |
| `expertNum` | u32 | 全局专家数 | Python |
| `worldSize` | u32 | EP rank 数（32） | Python |
| `serverNum` | u32 | 节点数（2） | tiling |
| `ranksPerServer` | u32 | 每节点卡数（16） | tiling |
| `rankId` | u32 | 全局 rank | Python |
| `rankInServer` | u32 | 节点内 rank | 计算 `rankId % ranksPerServer` |
| `physicalRounds` | u32 | ceil(maxBs/slots) | tiling |
| `slotsPerServer` | u32 | 每轮槽位 | tiling |
| `recordStrideBytes` | u32 | 14400 | tiling（DispatchRecordStride） |
| `packetCountOffset` | u32 | section 元素偏移 | MakePlanLayout |
| `packetSlotOffset` | u32 | section 元素偏移 | MakePlanLayout |
| `expertCountOffset` | u32 | section 元素偏移 | MakePlanLayout |
| `localExpertOffset` | u32 | section 元素偏移 | MakePlanLayout |
| `localExpertCountOffset` | u32 | section 元素偏移 | MakePlanLayout |
| `packetDescOffset` | u32 | section 元素偏移 | MakePlanLayout |
| `memberDescOffset` | u32 | section 元素偏移 | MakePlanLayout |
| `totalElements` | u32 | plan 总 int32 数 | MakePlanLayout（`total`） |
| `dispatchMemberCountOffset` | u32 | section 元素偏移 | MakePlanLayout |
| `globalCombineRows` | u32 | 全局最大 compact 行数 | notify BaseAck 回程写 |
| `reserved[4]` | u32×4 | 占位 | 保持 128B |

**关键**：`*Offset` 都是**int32 元素下标**，不是字节偏移（L57-58 注释）。kernel 取数组要 `plan[offset + i]`。

`rankInServer`：注释 L100-102 说"用于确定跨 server RDMA 的同号 landing rank"。因为 A3 只布线同号卡
（rank r ↔ rank r+16），源 rank 的 `rankInServer` 就是它在对端目标 server 的 landing rank。

---

## 09.4 描述符结构体（L156-241）

| 结构 | 字段 | 大小 | 作用 |
|---|---|---|---|
| `SourcePacketDesc` | sourceToken, memberBegin, memberCount, dispatchOrdinal | 16B | 源侧记录每个 token 发往某 server 的 packet 信息 |
| `ReversePacketDesc` | sourceRank, sourceToken | 8B | 反向索引：从 proxy 恢复源 token |
| `MemberDesc` | expertId, expertRow, topkSlot | 12B | 一个 member 的目标专家、compact 行、topk 槽 |
| `ReverseMember` | expertId, expertRow, topkSlot, weightBits | 16B | proxy 本地反向索引，跨 dispatch/窗口复用保留 |
| `CountControlMeta` | sourceReturnBase + padding[7] | 32B | 固定 32B 控制块，后续数组对齐 |
| `BaseAckControlMeta` | serverMaxRows, ingressOffset(Lo/Hi), payloadBytes(Lo/Hi), reserved[3] | 32B | BaseAck 回程：行 base + 最大行数 + ingress 偏移 |
| `DispatchBatchMeta` | packetCount, memberCount, packetMetaOffset, tokenRecordOffset, memberMetaOffset, reserved, ingressOffsetLo/Hi | 32B | 一个 batch 的固定头 |
| `DispatchPacketMeta` | sourceToken, memberBegin, memberCount | 12B | batch 内每 packet 元数据 |
| `DispatchMemberMeta` | expertId, expertRow, topkSlot | 12B | batch 内每 member 元数据 |
| `DispatchTopkRouteRecord` | expertId, weightBits | 8B | 每 token 的完整路由（expert + 权重量化位） |
| `PartialRecordHeader` | epoch, sourceRank, sourceToken, round, sourceSlot, dstServer, reserved | 32B | partial 记录头 |

`static_assert` 群（L243-256）逐一钉死上面每个大小与 `DispatchBatchMeta` 的 ingress 偏移（word 6/7），
防止有人改字段顺序导致 ABI 与 kernel 硬编码偏移（L166/168 等）对不上。

**为什么 `weightBits` 是 int32 而不是 float？** 权重要跨 RDMA 传输且要位精确（多卡累加必须复现同样的浮点值），
用 `int32` 存 `float` 的位模式（`__float_as_int` 语义），避免 RDMA 传输中的浮点规约/NaN 归一化。

**为什么 `CountControlMeta` 和 `BaseAckControlMeta` 都是 32B 且带 padding？**
注释 L184-185："The fixed 32B control block keeps the following arrays aligned for RDMA"。
32B 块让后续数组从 32B 对齐地址开始，RDMA 搬运不必处理 unaligned 尾部。

---

## 09.5 `MakePlanLayout`（L738-770）——int32 偏移的逐段推导

返回 `PlanLayout`（L714-736），每个字段是**某 section 在 plan 数组里的起始 int32 下标**，`total` 是总元素数。

### 09.5.1 逐段（带小例子）

```cpp
l.packetCount        = HeaderElements();                          // 32（header 占 32 个 int32）
l.dispatchMemberCount= l.packetCount + rounds*serverNum;          // packetCount 段 [rounds,serverNum]
l.packetSlot         = l.dispatchMemberCount + rounds*serverNum;  // dispatchMemberCount 段同尺寸
l.expertCount        = l.packetSlot + maxBs*serverNum;            // packetSlot 段 [maxBs,serverNum]
l.localExpertOffset  = l.expertCount + rounds*serverNum*expertsPerServer;  // expertCount 段 [round,server,expertInServer]
l.localExpertCount   = l.localExpertOffset + LocalExpertNum(expertNum, worldSize == 0 ? 0 : expertNum/worldSize); // 每 rank localExperts
l.packetDesc         = l.localExpertCount + LocalExpertNum(expertNum, worldSize);
l.memberDesc         = l.packetDesc + rounds*serverNum*slots*PacketElements();   // 每 packet 4 个 int32
l.sourceReturnBase   = l.memberDesc + rounds*serverNum*slots*k*MemberElements(); // 每 member 3 个 int32
...
```

- `PacketElements() = sizeof(SourcePacketDesc)/4 = 4`；`MemberElements() = 3`；`ReverseMemberElements() = 4`（L258-277）。
- `LocalExpertNum(expertNum, worldSize) = expertNum/worldSize`（L278-281）：每 rank 分到的专家数。
  本仓假设专家在 rank 间**均分**（EP）。256/32 = **8**（与 08 里 localExperts=8 一致）。
- `packetSlot` 段尺寸 `maxBs*serverNum`：注释 L746-749 解释——"token determines its physical round,
  so slots only need [BS, server] storage rather than a redundant [round, BS, server] matrix"。
  即一个 token 的物理轮次由 token 自身决定，不必为每个 round 再存一份 slot 矩阵，省内存。

### 09.5.2 尾段（ingress 字节偏移、反向索引）

```cpp
l.sourceReturnBase = ...;
l.outboundBase       = l.sourceReturnBase + serverNum;
l.outboundBytes      = l.outboundBase + 2*serverNum;
l.outboundTotalBytes = l.outboundBytes + 2*serverNum;
l.sendIngressBase    = l.outboundTotalBytes + 2;
l.sendIngressBytes   = l.sendIngressBase + 2*serverNum;
l.recvIngressBase    = l.sendIngressBytes + 2*serverNum;
l.recvIngressBytes   = l.recvIngressBase + 2*serverNum;
l.reverseCount       = l.recvIngressBytes + 2*serverNum;
l.reverseReturnBase  = l.reverseCount + serverNum;
l.reversePacket      = l.reverseReturnBase + serverNum;
l.reverseMember      = l.reversePacket + worldSize*maxBs*ReversePacketElements();  // 每个 (srcRank, token) 的逆向 packet
l.total              = l.reverseMember + worldSize*maxBs*k*ReverseMemberElements(); // 每 member 4 个 int32
```

`outboundBytes` / `*IngressBytes` 存的是 `Lo/Hi` **两半**（`2*serverNum` 个 int32：Lo 和 Hi 各 serverNum 个），
因为窗口可能 >4GB，字节偏移用 64-bit，拆成两个 u32 存（与 `DispatchBatchMeta::ingressOffsetLo/Hi` 一致）。

`reversePacket` 尺寸 `worldSize*maxBs`：每个源 rank 最多 maxBs 个 token，每 token 一个 `ReversePacketDesc(2 int32)`。
`reverseMember` 尺寸 `worldSize*maxBs*k`：每 token 最多 k 个 `ReverseMember(4 int32)`。

### 09.5.3 一个完整例子（本仓：bs=maxBs=64, k=8, worldSize=32, serverNum=2, rounds=ceil(64/slotsPerServer), slots=maxBs?）

> 具体 rounds/slots 取值取决于 tiling 对 slotsPerServer 的定义，详见 12 章。此处只给结构式：
```
total = 32(header)
      + rounds*2(packetCount) + rounds*2(dispatchMemberCount)
      + 64*2(packetSlot=128)
      + rounds*2*128(expertCount)
      + 8 + 8 (localExpertOffset/Count, 每 rank 8 专家)
      + rounds*2*slots*4(packetDesc, 每 packet 4 int32)
      + rounds*2*slots*8*3(memberDesc, 每 member 3 int32)
      + 2 + 2 + 2 + 2 + 2 + 2 + 2 + 2 + 2(sourceReturnBase..recvIngressBytes 各 2*serverNum=4? 见下)
      + ...
```
（精确数值以 tiling 章按实际 rounds/slots 重算为准；本讲只证明"每个 section 下标 = 前一段起点 + 前一段元素数"的加法链是自洽的。）

---

## 09.6 plan 与 window 的分工（易混淆点）

| 维度 | plan tensor | HCCL window |
|---|---|---|
| 分配者 | host（`planElements` 决定大小） | HCCL（cann 按 requiredBytes 注册） |
| 生命周期 | 持久，跨批复用（只改 epoch/计数） | ping-pong 两半，按批切换 |
| 内容 | 路由规划（int32：slot/round/row/expert） | 实际 token 字节 + flag |
| 读写者 | notify 写、dispatch/combine 读 | 三算子都读写 |
| 大小 | 与 bs 线性、与 k 线性 | 与 bs 线性但系数 1024（partial 区）→ 二次增长感 |

**为什么不全放进 window？** plan 是"控制面"，需要随机访问、跨批复用、host 可直接校验；window 是"数据面"，
要对称、要能被 RDMA 直接寻址。混在一起会让"窗口容量"被控制信息挤兑，且 plan 的持久性会被 ping-pong 破坏。

---

## 09.7 严谨性备注

- 已证实（源码）：PlanHeader=128B；各描述符 static_assert 大小；MakePlanLayout 加法链；LocalExpertNum=expertNum/worldSize。
- 推断：`weightBits` 存 float 位模式的动机（源码无注释直说，依据"跨卡位精确累加"的工程常识）。
- 待验证：09.5.3 的完整数值需在 12 章按 tiling 实际 rounds/slots 代入后复核；本讲不写死未验证的数字。
