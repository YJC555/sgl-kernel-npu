# 08 · 窗口模型：数据从哪里来、到哪里去（逐行推导）

> 本讲对象：`csrc/deepep/ops/common/include/window_layout.h`（A3 段）与
> `csrc/deepep/ops/common/include/cam_moe_layered_plan.h` 中的 `MakeWindowLayout` / `MakeCombineWindowLayout`。
> 目标：看懂 HCCL 窗口（windowsIn/windowsOut）里每一块字节是谁的、为什么在那个偏移、占用多大。

---

## 08.0 一句话总览

A3 分层通信的全部"跨卡数据"只住在一个东西里：**HCCL 窗口**（每张卡注册的一块对称 GM 内存）。
本讲回答四个问题：

1. 窗口顶部（低地址区）预留给谁？（`window_layout.h`）
2. 窗口中间（元数据区）的每条 lane、每个 flag 为什么按那个步长排布？（`MakeWindowLayout` 前半）
3. 窗口下部（payload 区）dispatch/notify/combine 如何共用一个 arena？（`MakeWindowLayout` 后半 + `MakeCombineWindowLayout`）
4. 总需求 `requiredBytes` 怎么算？为什么 4096 tokens 时会到 128GB、64 tokens 时却只有约 2GB？

---

## 08.1 `window_layout.h`：A3 窗口的"宪法"

文件：`csrc/deepep/ops/common/include/window_layout.h`
`Moe::A3WindowLayout` 命名空间（L7-87），全部是编译期常量（`constexpr`），不含任何可执行逻辑。

### 08.1.1 为什么窗口要分"两半"（ping-pong）

```
windowsIn + dataState * (totalWinSize / 2)
```

`dataState` 是 0/1 切换的执行批次下标。HCCL 窗口容量有限，dispatch 与 combine 都要读写它；
用两个半区轮流（double buffer），可以让**前一批的 combine 消费与后一批的 dispatch 写入互不干扰**。
代价是容量减半，换来的是"不需要等前一批彻底结束"。

### 08.1.2 A3 半区布局表（L30-46 常量逐一拆解）

| 常量 | 值 | 推导 | 用途 |
|---|---|---|---|
| `kNotifyDispatchSize` | 102 MB | 字面量 | notify/dispatch 的 state+payload 区。注意：本仓 layered 的 notify/dispatch **不再用它做 payload**，只把它当成"前面必须让开的地盘"（见 08.4） |
| `kNormalCombineStateSize` | 4 MB | 字面量 | normal combine 的 token-state 区（每个 entry 32B，见下） |
| `kNormalCombineStateHalfSize` | 2 MB | 4MB/2 | combine 也分 ping-pong 两个半区 |
| `kNormalCombineStateEntrySize` | 32 B | 字面量 | 每个 token 状态条目大小 |
| `kAivCount` | 48 | A3 每芯片可用的 AIV 核数（**A3 是 48，A5 是 72**，见 A5 段 L120） | 决定 selector 元数据总大小 |
| `kAivMetadataStride` | 512 B | 字面量 | 每个 AIV 的 selector 元数据跨度 |
| `kLlSelectorMetadataSize` | 48×512 = 24576 B = 24 KB | `kAivCount*kAivMetadataStride` | low-latency（ll）dispatch selector 元数据 |
| `kLlStateTimeoutBytes` | 32 B | 8×sizeof(float) | ll state 槽末尾 32B 留给超时探针 |
| `kLlStateSize` | 512 KB | 字面量 | ll dispatch/combine 的 working state 大小 |
| `kLlStateTimeoutOffset` | 512KB−32B | `kLlStateSize - kLlStateTimeoutBytes` | 探针地址（static_assert 保证在 state 内部） |
| `kLlStateEntrySize` | 32 B | 字面量 | ll state 每个 entry |
| `kLlMaxBs` | 512 | 字面量 | ll 最大 batch |
| `kLlMaxTopK` | 16 | 字面量 | ll 最大 topk |
| `kLlMaxSharedExpertNum` | 4 | 字面量 | ll 最大共享专家数 |

### 08.1.3 连续区段地址（L76-81）——这是"A3 数据区到底从哪开始"的答案

```cpp
constexpr uint64_t kLlDispatchSelectorOffset = kNotifyDispatchSize + kNormalCombineStateSize;   // 106MB
constexpr uint64_t kLlDispatchStateOffset     = kLlDispatchSelectorOffset + kLlSelectorMetadataSize; // 106MB+24KB
constexpr uint64_t kLlCombineSelectorOffset   = kLlDispatchStateOffset + kLlStateSize;               // 106MB+24KB+512KB
constexpr uint64_t kLlCombineStateOffset      = kLlCombineSelectorOffset + kLlSelectorMetadataSize;  // 106MB+24KB+512KB+24KB
constexpr uint64_t kDataOffset                = kLlCombineStateOffset + kLlStateSize;               // 107MB+48KB
constexpr uint64_t kPerHalfReservedSize       = kDataOffset;                                         // 107MB+48KB
```

**关键结论**：A3 半区内，`[0, 107MB+48KB)` 全部是"别人的地盘"（notify-dispatch state、combine state、ll 全部元数据与 state）。
**普通 layered 的 payload 数据一律从 `kDataOffset = 107MB + 48KB` 起**，不能低于这个地址。
layout 表原文 L13-23 写的也是这个结构。

为什么是 107MB+48KB？逐项相加：
102MB(notify-dispatch) + 4MB(combine state) + 24KB(ll dispatch selector) + 512KB(ll dispatch state) + 24KB(ll combine selector) + 512KB(ll combine state) = 102+4 MB + 24+512+24+512 KB = 106MB + 1072KB = 107MB + 48KB。✓

### 08.1.4 两个 static_assert 在防什么

```cpp
static_assert(kLlStateTimeoutOffset + kLlStateTimeoutBytes <= kLlStateSize, ...);          // 探针不能越界
static_assert(kLlMaxBs * (kLlMaxTopK + kLlMaxSharedExpertNum) * kLlStateEntrySize
              <= kLlStateTimeoutOffset, ...);                                             // ll combine 的 512×(16+4)×32B 必须塞进 512KB 且不能碰到探针
```

512×20×32 = 327,680 B = 320 KB ≤ 512KB−32B。✓ 这是编译期守卫：一旦有人改大 `kLlMaxTopK` 或 `kLlMaxBs`，编译直接失败，而不是运行期踩坏探针区。

### 08.1.5 A5 段为什么不同（对照，供理解差异）

A5 的 `kAivCount=72`、多一个 `kMteStateWinSize=4MB`（MTE/state 前缀，窗口级只算一次，见 L115、L141-143 的 static_assert）。
A3 没有 MTE 前缀，也没有 `__DAV_C310__`（见 plan.h L602-603 的 `#ifdef __DAV_C310__`）。

---

## 08.2 `MakeWindowLayout`：payload 区的逐块推导

文件：`csrc/deepep/ops/common/include/cam_moe_layered_plan.h` L554-640。

### 08.2.0 函数签名与输入含义

```cpp
MakeWindowLayout(expertNum, worldSize, ranksPerServer, serverNum,
                 rounds, slots, recordStride, partialStride, topk, hybridDeployment=false)
```

- `expertNum`：全局 MoE 专家数（如 256）
- `worldSize`：EP 域总 rank 数（如 32 = 2×16）
- `ranksPerServer`：每节点卡数（16）
- `serverNum`：节点数（2）
- `rounds`：物理搬运轮数 = ceil(maxBs / slotsPerServer)
- `slots`：每轮 packet 槽位数（= slotsPerServer）
- `recordStride`：一条 token 记录字节跨度（本仓 14400）
- `partialStride`：一条 partial 记录字节跨度（本仓 28704）
- `topk`：K（本仓 8）

输出 `WindowLayout`（L348-396）是一张"GM 偏移表"，全部字段为字节偏移/字节数。

### 08.2.1 第一块：RDMA 控制区（CountControl）

```cpp
const uint32_t expertsPerServer = expertNum / serverNum;             // 128 = 256/2
l.controlStride = AlignUp64(AllRoundCountPayloadBytes(rounds, expertsPerServer), 128);
```

`AllRoundCountPayloadBytes(rounds, expertsPerServer)`（L398-402）：
`CountControlMeta(32B) + rounds×(4B 每轮每 server 的 packetCount? + expertsPerServer×4B)`。
即每个"发送 rank→目标 server"的 lane 里，要容纳全部 round 的 count 数据。
`AlignUp64(...,128)`：一条 lane 至少 128B，满足"独立 DCCI 线隔离"要求（plan.h L21-23 注释）。
CACHE_LINE_ISOLATION_BYTES=128 是保守粒度：不同 AIV 各自写自己 lane 的 flag，若共享 128B cache line 会互相 invalidate。

```cpp
l.baseAckStride = AlignUp64(AllRoundBasePayloadBytes(rounds, expertsPerServer), 128);
l.controlBytes   = l.controlStride * serverNum * worldSize;          // lane 数 = targetServer × sourceRank
l.baseAckOffset  = AlignUp64(l.controlBytes, 128);
l.baseAckBytes   = l.baseAckStride * serverNum * worldSize;
```

lane 数为什么是 `serverNum × worldSize`？看 `ControlLaneOffset`（L481-485）：
`(targetServer * worldSize + sourceRank) * controlStride`。
**每个源 rank（32 个）对每个目标 server（2 个）各占一条 lane**——因为每个源 rank 只把数据发给对端同号 proxy，
lane 必须按 source rank 区分（注释 L564-566 明说："controls are addressed by source rank, not by source server"）。
如果只按 source server（2 条）分 lane，32 个 rank 的 count 会互相覆盖。

### 08.2.2 第二块：控制 flag 区

```cpp
l.controlFlagOffset = AlignUp64(l.baseAckOffset + l.baseAckBytes, 128);
const uint64_t controlFlagBytes = serverNum * worldSize * CONTROL_FLAG_STRIDE;   // 2×32×128B
l.baseAckFlagOffset = AlignUp64(l.controlFlagOffset + controlFlagBytes, 128);
const uint64_t baseAckFlagBytes = serverNum * worldSize * CONTROL_FLAG_STRIDE;
```

`CONTROL_FLAG_STRIDE = CACHE_LINE_ISOLATION_BYTES = 128`（plan.h L24）。
每个 (targetServer, sourceRank) 组合一个 64-bit flag，但每条 flag 之间隔 128B。
为什么一个 8 字节的 flag 要占 128B？**因为接收方 AIV 轮询的是这条 flag，发送方写的是另一条**；
如果两条 flag 挤在同一 cache line，发送方写自己那条会把接收方轮询的那条一起 invalidate，产生总线乒乓。

### 08.2.3 第三块：server 本地 DataCopy 暂存（proxyAggregate）

```cpp
const uint32_t localExperts = ranksPerServer == 0U ? 0U : expertsPerServer / ranksPerServer; // 8 = 128/16
l.proxyAggregateStride = AlignUp64(serverNum * rounds * localExperts * sizeof(int32_t), 128);
```

`serverNum × rounds × localExperts` 个 int32 = 2×rounds×8×4B。
这是一个 proxy 从对端"同号源 rank 们"汇总回来的矩阵的一行跨度。
```cpp
l.proxyAggregateStageOffset = AlignUp64(l.baseAckFlagOffset + baseAckFlagBytes);
l.proxyAggregateStageBytes  = l.proxyAggregateStride * ranksPerServer;   // 每个 proxy 一行
l.proxyAggregateOffset      = AlignUp64(l.proxyAggregateStageOffset + l.proxyAggregateStageBytes);
l.proxyAggregateBytes       = l.proxyAggregateStride * ranksPerServer;
l.proxyAggregateFlagOffset  = AlignUp64(l.proxyAggregateOffset + l.proxyAggregateBytes);
```

"stage"（暂存）与"正式"两块大小相同、布局相同（L577-579 注释：staging and destination lanes
intentionally use the same owner-local source-preserving layout, so one proxy can copy a complete owner matrix）。
**为什么需要两块？** proxy（落地卡）先把各源 rank 的 partial count 累加到 stage，再一次性 DataCopy 到正式区
（正式区是按 owner 排布的，见 08.2.7 的 consume 阶段）；两块同布局，拷贝可以用同一套偏移计算。

### 08.2.4 第四块：BaseAck stage 与 fanout

```cpp
const uint64_t baseAckSliceBytes = AlignUp64(rounds * localExperts * sizeof(int32_t), 128);
l.baseAckStageOffset = AlignUp64(l.proxyAggregateFlagOffset + ranksPerServer * sizeof(uint64_t), 128);
l.baseAckStageSliceStride = baseAckSliceBytes;
l.baseAckStageOwnerRowsOffset = l.baseAckStageSliceStride * serverNum;     // 每个 owner 的 rows 区紧随各 source server slice
l.baseAckStageProxyStride = AlignUp64(l.baseAckStageOwnerRowsOffset + 128, 128);
l.baseAckStageBytes = l.baseAckStageProxyStride * ranksPerServer;
```

BaseAck（回程 ack）按 `[proxyInServer][sourceServer][round][localExpert]` 排布（`BaseAckStageOffset` L421-425）。
owner rows（每 owner 一行"总行数"）放在 `sliceStride*serverNum` 之后，是为了让 **proxy 一次 DataCopy 搬完自己的整个矩阵时，连 owner rows 一起带上**（L443-445 的 `BaseAckFanoutOwnerRowsOffset` 复用了同一偏移）。
注意这里 `ranksPerServer * sizeof(uint64_t)` 是每个 proxy 一个 flag（proxyAggregateFlag）。

```cpp
l.baseAckFanoutOffset = AlignUp64(l.baseAckStageOffset + l.baseAckStageBytes, 128);
l.baseAckFanoutOwnerStride = l.baseAckStageProxyStride;                 // 复用同一 stride
l.baseAckFanoutBytes = l.baseAckFanoutOwnerStride * ranksPerServer;
l.baseAckFanoutFlagOffset = AlignUp64(l.baseAckFanoutOffset + l.baseAckFanoutBytes);
```

**为什么 fanout 区与 stage 区同 stride？** fanout 是 owner 收到 stage 后，把"各 source server 的 rows 信息"分发给同节点其它 owner。
布局与 stage 镜像，可以让 combine kernel 用同一套地址公式读写（`BaseAckFanoutOwnerOffset` L432-435 与 `BaseAckStageOffset` 结构一致）。

### 08.2.5 元数据结束 → payload 起点

```cpp
const uint64_t metadataEnd = AlignUp64(l.baseAckFanoutFlagOffset + ranksPerServer * sizeof(uint64_t));
#ifdef __DAV_C310__
l.dispatchPayloadOffset = hybridDeployment ? Moe::A5WindowLayout::kDataOffset : metadataEnd;
#else
l.dispatchPayloadOffset = metadataEnd;                                 // A3 走这里
#endif
```

A3（非 `__DAV_C310__`）：payload 紧贴 metadata 之后。
A5 的 hybrid 部署：payload 必须从 A5 窗口布局的 `kDataOffset`（107MB+72KB）起，避开 MTE 前缀和 ll state。

### 08.2.6 payload 内部：dispatch batch 布局（核心）

```cpp
l.dispatchPacketMetaOffset = sizeof(DispatchBatchMeta);                                  // 32B 头之后
l.dispatchTokenRecordOffset = AlignUp64(32 + slots * sizeof(DispatchPacketMeta));        // packet 元数据数组之后
l.dispatchMemberMetaOffset = AlignUp64(l.dispatchTokenRecordOffset + slots * recordStride);
l.dispatchPacketMetaStride = sizeof(DispatchPacketMeta);                                 // 12B
l.dispatchMemberMetaStride = sizeof(DispatchMemberMeta);                                 // 12B
const uint64_t maxMembers = slots * topk;
l.dispatchBatchStride = AlignUp64(l.dispatchMemberMetaOffset + maxMembers * sizeof(DispatchMemberMeta));
```

一个 dispatch batch 的内存布局（与 `DispatchBatchPayloadBytes` L458-477 的注释一致）：
```
[ DispatchBatchMeta 32B
| slots × DispatchPacketMeta (12B each)
| slots × recordStride (token 记录, 14400B each)
| maxMembers × DispatchMemberMeta (12B each) ]
```
- 为什么 packet 元数据用 `slots`（容量）而不是实际 packetCount？因为**容量必须按最坏情况预留**，实际数量在运行期才知道。
- `maxMembers = slots × topk`：最坏情况每个 slot 的 token 都有 k 个 member。
- 为什么要对齐（AlignUp64 默认 32B）？member 数组后面要接另一个 batch，32B 对齐保证后续 RDMA 段不跨自然对齐边界。

```cpp
l.dispatchPayloadCapacity = 2 * serverNum * l.dispatchBatchStride;
```

**为什么 ×2×serverNum？** payload arena 要同时装"出站 staging"和"入站 ingress"两类数据（注释 L372-373：
"cross-server outbound staging occupies a prefix; inbound ingress follows the actual outbound bytes"）。
每类有 serverNum 个（每目标 server 一个 batch），再 ×2 是 staging+ingress 双份。
但注意：**这里是"预留最坏情况"**；实际运行时 notify 计算的是精确、不重叠的区间（注释 L609）。

### 08.2.7 server 本地 fanout 元数据区

```cpp
l.dispatchFanoutMemberMetaOffset = AlignUp64(32 + slots * sizeof(DispatchPacketMeta));
l.dispatchFanoutBatchStride = AlignUp64(l.dispatchFanoutMemberMetaOffset + maxMembers * sizeof(DispatchMemberMeta));
l.dispatchFanoutOffset = AlignUp64(l.dispatchPayloadOffset + l.dispatchPayloadCapacity);
l.dispatchFanoutBytes = serverNum * ranksPerServer * l.dispatchFanoutBatchStride;
```

fanout 区给"节点内分发给 owner"用：`[sourceServer][proxyInServer]` 共 `serverNum×ranksPerServer` 个 batch（L522-527）。
注意这里的 batch **没有 token 记录区**（只有 packetMeta + memberMeta），因为 fanout 时 token 数据已经在节点内可直达（HCCS），
不需要 RDMA 的"记录+元数据"分离结构。

### 08.2.8 dispatch 流水线 flag 区

```cpp
l.dispatchMaxChunks = DispatchMaxChunks(slots, recordStride);
l.dispatchPipelineFlagOffset = AlignUp64(l.dispatchFanoutOffset + l.dispatchFanoutBytes);
l.dispatchPipelineFlagBytes = serverNum * ranksPerServer * (dispatchMaxChunks + 2) * sizeof(uint64_t);
```

`DispatchChunkPackets`（L287-292）：
```cpp
byBytes = DISPATCH_CHUNK_TARGET_BYTES / recordStride;   // 128KB/14400 = 9（整除取整）
packets = byBytes==0 ? 1 : byBytes;                      // 9
return packets < maxBs ? packets : maxBs;                // min(9, maxBs)
```
所以本仓 dispatchChunkPackets=9：**每个 chunk 最多 9 个 packet，目标是让一次 RDMA 的字节数 ≤128KB**（DISPATCH_CHUNK_TARGET_BYTES，plan.h L18）。
为什么定 128KB？RDMA 单次传输过大会挤占 QP 队列、过小则 WQE 开销占比高；128KB 是保守折中（注释"target"，非硬限）。

`DispatchMaxChunks`（L293-297）= ceil(maxBs / 9)。每 (sourceServer, proxyInServer) 的 pipeline flag 数 = chunks+2
（+2 是"首尾哨兵/当前 chunk 前后各留一个"，配合 slot 从 1 起始的语义，见 dispatch kernel 章）。

### 08.2.9 partial 区（最大的一块）

```cpp
l.partialOffset = AlignUp64(l.dispatchPipelineFlagOffset + l.dispatchPipelineFlagBytes);
l.localPartialBytes = ranksPerServer * ranksPerServer * serverNum * serverNum * slots * partialStride;
l.returnPartialOffset = AlignUp64(l.partialOffset + l.localPartialBytes);
l.returnPartialBytes = ranksPerServer * serverNum * serverNum * slots * partialStride;
```

**这就是 128GB 的来源。** 代入本仓常量（rps=16, sn=2, slots=bs）：
- `localPartialBytes = 16² × 2² × slots × 28704 = 1024 × slots × 28704`
- slots=4096 → 1024×4096×28704 = **120,393,302,016 B ≈ 120.4 GB**
- slots=64   → 1024×64×28704   = **1,881,145,344 B ≈ 1.88 GB**

`partialStride` 的推导在 plan.h L341-345：
```cpp
PartialRecordStride(h, elementBytes) = AlignUp(sizeof(PartialRecordHeader) + h * sizeof(float))
```
`PartialRecordHeader` 是 32B（plan.h L233-241：`uint64_t epoch`(8B) + `sourceRank/sourceToken/round/sourceSlot/dstServer/reserved` 六个 `uint32_t`(6×4B=24B)，合计 32B，恰好等于 `ALIGN_BYTES=32`，无需再对齐）。
h=7168 → `32 + 7168×sizeof(float)=32+28672=28704`，28704 是 32 的倍数，`AlignUp` 不再补位。**28704 就是这么来的。**

为什么 partial 要按 `rps²×sn²×slots` 全量预留？partial（中间激活值）在每个 (proxy rank × owner rank × 源 server × 目标 server) 组合都要有独立空间（L628-630），
这是**通信原语层不做复用**的代价——正确性优先于容量。这也是为什么窗口需求随 bs 二次方增长，导致 4096 tokens 时必须 128GB 窗口。

### 08.2.10 state 区与总大小

```cpp
l.stateOffset = AlignUp64(l.returnPartialOffset + l.returnPartialBytes);
l.stateLaneStride = 16 + ranksPerServer * ranksPerServer + l.dispatchMaxChunks;
l.requiredBytes = AlignUp64(l.stateOffset
                 + serverNum * serverNum * rounds * l.stateLaneStride * sizeof(uint64_t));
```

`stateLaneStride = 16 + 256 + chunks`：每个 (sourceServer, targetServer) lane 有：
- 16 个 phase flag（`Phase` 枚举值 1..24，本仓用到 16 个槽位，见 plan.h L26-45）
- `rps²=256` 个 source-pipeline flag（`DispatchSourcePipelineFlagOffset` L538-546）
- `chunks` 个 owner-pipeline flag（`DispatchOwnerPipelineFlagOffset` L528-537，注意那边是 `(dispatchMaxChunks+2)` 的跨度）

`serverNum²×rounds` 个 lane：每个 (源, 目标) server 对、每轮一个 lane。

**总账（slots=4096）**：
```
control/baseAck/flags/aggregate/stage/fanout ≈ 250 MB（元数据，随 rounds 增长）
localPartial ≈ 120.39 GB
returnPartial ≈ 7.52 GB
state ≈ 很小（rounds×lanes×stride×8）
requiredBytes ≈ 128,169,994,880 B ≈ 128.17 GB
```
128.17GB 与 HCCL_BUFFSIZE=8GB（8589934592B）相差 15 倍 → 4096 tokens 必然报"窗口不足"。
**这是"为什么 64 tokens 可行、4096 不可行"的数学根源：partial 区随 slots 线性增长（且系数是 1024），slots 又随 bs 线性增长。**

### 08.2.11 逐块地址公式（kernel 如何定位一块数据）

所有地址公式都是纯函数，kernel 只查 `WindowLayout` + 枚举下标：
- `ControlLaneOffset`：`(targetServer*worldSize + sourceRank)*controlStride`（L481-485）
- `BaseAckLaneOffset` / `BaseAckFlagOffset`：同下标 + `baseAckOffset`/`baseAckFlagOffset`（L486-500）
- `ProxyAggregateOffset(proxyRankInServer)`：`proxyAggregateOffset + proxy*rps*stride`（L501-504）
- `BaseAckStageOffset`：`stageOffset + proxy*proxyStride + sourceServer*sliceStride`（L421-425）
- `BaseAckFanoutOwnerOffset`：`fanoutOffset + owner*fanoutOwnerStride`（L432-435）
- `DispatchPayloadAddress`：`dispatchPayloadOffset + compactOffset`（L518-521）——compactOffset 是运行期算的
- `DispatchOwnerPipelineFlagOffset`：`pipelineFlagOffset + (srcSn*rps+proxy)*(chunks+2)*8 + slot*8`（L528-537）
- `DispatchSourcePipelineFlagOffset`：`stateOffset + ((dstSn*sn+srcSn)*laneStride + 13 + rps² + slot)*8`（L538-546）
  ——注意 `+13`：phase 枚举从 1 起，13 号槽是 `DISPATCH_METADATA_READY`？不对——这里 13 是"跳过前 13 个 u64"
  （phase 1..13 之后的槽位给 source pipeline flag）。详见 dispatch kernel 章。

---

## 08.3 `MakeCombineWindowLayout`：combine 的窗口（L686-712）

combine 复用 dispatch 释放后的 partial 区（`c.ownerStageOffset = base.partialOffset`，L693）。
为什么可以复用？**combine 永远在 dispatch 之后跑，dispatch 的 partial 区在 DISPATCH_REVERSE_DONE 后已无人读写**（注释 L643-644）。

```cpp
c.ownerStageStride = AlignUp64(hidden * elementBytes);                       // 7168×2=14336
c.ownerStageOffset = base.partialOffset;
c.expertBaseOffset = AlignUp64(ownerStageOffset + ownerCapacity * ownerStageStride);
c.expertBaseStride = AlignUp64((localExperts + 1) * sizeof(uint32_t));       // 9×4=36 → 64
c.expertBaseBytes  = ranksPerServer * c.expertBaseStride;                    // 16×64=1024
c.partialStride    = AlignUp64(hidden * sizeof(float));                      // 7168×4=28672
```

- `ownerCapacity`：每个 owner 能收的最大行数（由 tiling 传入）。
- `expertBaseStride = AlignUp(9×4=36) = 64`：每个 rank 一行 expert base（localExperts+1 个偏移，最后一个作 sentinel），
  36→64 对齐是为 64B 缓存行整行拷贝。
- `partialStride = 28672`（combine 的 partial 是 float，28672 恰是 32 的倍数，无需补）。

```cpp
const uint64_t partialBytes = serverNum * maxBs * c.partialStride;          // 2×maxBs×28672
c.proxyPartialOffset = AlignUp64(c.expertBaseOffset + c.expertBaseBytes);
c.sourcePartialOffset = AlignUp64(c.proxyPartialOffset + partialBytes);
```

每个源 server 的 partial 按 `maxBs` 全量预留（最坏：每个 token 的 k 个 member 都来自该 server）。

```cpp
c.ownerReadyOffset   = AlignUp64(c.sourcePartialOffset + partialBytes, COMBINE_FLAG_STRIDE);
c.ownerConsumedOffset = ... + ranksPerServer * 64;
c.serverReadyOffset  = ... + serverNum * 64;
c.sourceReadyOffset  = ... + serverNum * 64;
c.sourceConsumedOffset = ... + serverNum * 64;
c.serverFlagStageOffset  = ... + serverNum * 64;
c.sourceFlagStageOffset  = ... + serverNum * 64;
c.consumedFlagStageOffset = ... + serverNum * 64;
c.requiredBytes = AlignUp64(consumedFlagStageOffset + serverNum * 64, 64);
```

`COMBINE_FLAG_STRIDE = 64`（L684）：combine 的 flag 每个占 64B。
为什么 combine 用 64、control 用 128？注释 L683："Short flag writes from different AIVs must not share a cache line"——
64B 是典型 cache line 宽度；combine 的 flag 写者多但每个 flag 的写频率低，64B 已足够隔离；control 区用 128B 更保守（跨 DCCI）。
static_assert（L657-661）：`CombineOwnerRowUbBytes(33,2)=96`、`CombinePartialUbBytes(33)=160` 等，验证 UB 缓冲区能装下完整 hidden。

---

## 08.4 现在回答"从哪里来，到哪里去"

```
发送侧（dispatch）：
  token 记录 → 本卡 windowOut 的 dispatchPayload（出站 staging 区）
           → RDMA WQE 写 → 对端同号卡的 windowIn 同偏移
  flag（DISPATCH_DATA_READY 等）→ windowIn/Out 的 control flag 区（128B 一条）

节点内（proxy → owner）：
  proxy 收齐跨机数据 → 从 windowIn 的 fanout 元数据区取描述
  → DataCopy 到 windowIn 的 dispatchFanout payload（HCCS 直拷，不经网卡）

combine（反方向）：
  各 rank 把 partial 写回 windowOut 的 partial 区 → RDMA → 对端同号卡
  owner 从 windowIn 的 combine partial 区读 → 累加 → 写回结果
```

**一句话**：window_layout.h 划地盘（上半区给 ll/notify/combine-state 让路，payload 从 107MB+48KB 起），
MakeWindowLayout 排格子（下半区的 metadata + payload arena 每块多大、每块的步长），
MakeCombineWindowLayout 在 dispatch 释放后复用 partial 区。
所有 kernel 只拿着 `WindowLayout` 查表定位，不自己发明偏移——这就是"同一份 ABI 两端一致"的保证。

---

## 08.5 严谨性备注

- 已证实（源码常量）：kDataOffset=107MB+48KB；recordStride=14400；partialStride=28704；
  dispatchChunkPackets=9；stateLaneStride=16+256+chunks；localPartialBytes 公式。
- 已证实（运行报错）：4096 tokens 时 requiredBytes≈128,169,994,880 超出 HCCL_BUFFSIZE=8GB（见 05/07 文档日志段）。
- 推断：128KB chunk 目标与 64/128B flag 步长的"性能最优"属性为设计注释给出的动机，未经基准直接验证。
- 本讲所有对齐均为 32B（AlignUp/AlignUp64 默认），仅 combine 的 flag 区用 64B，control flag 用 128B。
