# 14 · Dispatch Kernel：cam_moe_dispatch_normal_layered.cpp 逐行讲解

> 本章对象：dispatch 算子的 device 侧（AIV kernel）完整实现，1141 行。
> 对应源码（仓库根 `d:\trae_codes\1204\sgl-kernel-npu\`）：
>
> - `csrc\deepep\ops\op_kernel\cam_moe_dispatch_normal_layered.cpp`（下称 dispatch kernel）
> - 公共通信适配：`csrc\deepep\ops\op_kernel\cam_moe_layered_comm.h`（comm.h，见第 10 章）
> - 公共布局/plan 数学：`csrc\deepep\ops\common\include\cam_moe_layered_plan.h`（plan.h，见第 08/09 章）
>
> 前置阅读：第 08 章（窗口模型）、第 09 章（plan ABI）、第 12 章（tiling，`info_` 各字段来源）、第 13 章（notify kernel——plan 里的路由表、行基、ingress 偏移都是 notify 算好并回填的）。
>
> 本章回答一个问题：**notify 把路线刻进 plan 之后，dispatch kernel 如何把每个 token 的 hidden 向量按路线搬到目标 server、再按 owner 分发给本 rank 的本地专家，并把反向索引持久化给 combine 用——每一行在做什么、为什么、数据从哪来到哪去。**

---

## 14.0 一句话总览

dispatch kernel 做四件事，对应 `Process()` 的四段流水（段间各一次 `SyncAll<true>()`）：

1. **打包**：`BuildBatchMeta` + `BuildRecordsParallel` 把本 rank 的 `x_`/`topk_`/`weights_` 按 plan 里的路由表，组装成 per-target-server 的紧凑 batch（头 + PacketMeta + TokenRecord + MemberMeta），放在自己 WindowOut 的 outbound 前缀里；
2. **发送**：每个"发送核"把 batch 经 RDMA（同 server 则本地拷贝）写到**对端同号 rank** WindowIn 的 ingress 槽位，并按 chunk 推进置 `DISPATCH_DATA_READY` / `DISPATCH_CHUNK_READY`；
3. **接收与扇出**：每个"接收核"等源 server 同号 twin 的批到达后，把元数据扇出到本 server 全部 16 个 owner 的窗口 fanout 槽位，并持久化反向索引（`PersistReverseBatch`）供 combine 回送；
4. **消费**：44 个 owner worker 核从**同节点 proxy rank** 的窗口读 payload，把属于本 rank 专家的行写进 `recv_`，把 topk 路由与权重写进 `recvTopk_`/`recvWeights_`；最后全员回 `DISPATCH_REUSABLE` 让源端释放缓冲。

一句话：**notify 算好舱位图，dispatch 负责"装船—跨船—卸货—分货到各家—留回程单"的全过程。**

---

## 14.1 文件骨架

| 行号 | 内容 |
| --- | --- |
| L1 | `#if DEEPEP_CANN_VERSION_NUM >= DEEPEP_LAYERED_MIN_CANN_VERSION`：CANN 版本守卫，不达标则整文件编译为空 |
| L3-9 | 头文件：`kernel_operator.h`、本算子 tiling、comm.h、plan.h |
| L13-18 | 匿名命名空间常量：`kPeerCopyTileBytes`、`kMaxTopk`、`kCrossPostTimeoutCycles`（14.2） |
| L20-52 | `Init`：绑定 GM 指针、构造 layout、初始化 comm、算 epoch（14.3） |
| L54-65 | `Process`：四段流水（14.0） |
| L67-199 | 工具函数族：ActiveAivNum/PacketIndex/BatchOffset/IngressOffset/DispatchReadyAddress/CopyPeerBytes/CopyPeerFlag/StoreWords×2/LoadWord/LoadPeerBytes/CopyLocalBytes（14.4） |
| L201-307 | 打包：`BuildBatchMeta`/`BuildRecordsParallel`/`BuildDispatchRecord`（14.5） |
| L309-350 | scratch 与角色：ScratchStride/Scratch/InitPipelineScratch/DedicatedRoles/OwnerWorkerCount/OwnerWorkerCore（14.6） |
| L352-403 | flag 原语：ProbeFlag/HasFlag/SourcePipelineAddress/OwnerPipelineAddress/SendFlagToRank（14.7） |
| L405-479 | 发送原语：WriteBatchRange/PacketCount/ChunkCount/SendMetadata/SendChunk（14.8） |
| L481-545 | 发送状态机 TrySendServer + DrainOutbound（14.9） |
| L547-651 | 接收状态机 PublishOwnerPipelineFlag + TryReceiveSource（14.10） |
| L653-738 | 消费状态机 TryConsumeOwner（14.11） |
| L740-778 | RunPipeline 主循环（14.12） |
| L780-803 | PublishDispatchReady（14.8.4） |
| L805-890 | 扇出元数据族：DispatchMetadataAddress/WriteMetadataHeader/MetadataOwnerAddress/WriteMetadataHeaderToOwner/CopyPacketMetaRangeToOwner/CopyMemberMetaRangeToOwner/FanoutMetadataForOwnerGroup（14.13） |
| L892-935 | PersistReverseBatch 反向索引（14.14） |
| L937-1075 | 消费族：ConsumeMetadataLaneSlice/ConsumeMetadataPacket/CollectLocalPacketMembers/LoadPacketTopkRoute/CopyPacketTopkRouteToRows/CopyPacketPayloadToRows（14.15） |
| L1077-1097 | 成员变量 |
| L1100-1139 | 全局入口 `cam_moe_dispatch_normal_layered`（14.16） |
| L1141 | `#endif` |

---

## 14.2 常量逐条（L13-18）

```cpp
constexpr uint32_t kPeerCopyTileBytes = 16U * 1024U;
constexpr uint32_t kMaxTopk = 16U;
constexpr uint64_t kCrossPostTimeoutCycles = 1ULL << 32;
```

- `kPeerCopyTileBytes = 16384`：所有"GM→UB→GM"搬运的 UB 暂存块大小。**为什么 16KB**：`copyUb` 在入口只申请这么大（L1116-1117 `pipe.InitBuffer(copyUb, kPeerCopyTileBytes)`），而 UB 是全核共享的稀缺资源；hidden=7168、bf16 时一条 token 是 14336B，恰好能一次装下（14336 ≤ 16384），多数场景一趟就搬完一条 record 的 payload 段。超过 16KB 的批量（如 chunk 段）则按 16KB 分片循环。
- `kMaxTopk = 16`：单个 packet 消费时，栈上数组 `compactRows[]`/`routeExperts[]`/`routeWeightBits[]` 的固定容量。**为什么 16**：它是"每 token 命中本 rank 的 member 数"的安全上限——一个 token 最多 k 个 topk，而 k ≤ 16 是本协议假设；`ConsumeMetadataPacket` 里还有 `memberCount > info_.k` 的防御性检查（L964-966），注释说明：若元数据被破坏还继续解析，`compactRows` 会越界写，触发 vector core exception。**为什么是常量而非 `info_.k`**：栈数组必须编译期定长。
- `kCrossPostTimeoutCycles = 1<<32`（约 42.9 亿个 cycle）：跨节点 RDMA post 等 SQ credit 的上限。注释（L15-18 之上）写明原因：曾经无限等待，单个 QP 卡死会把整轮变成 30~50 秒的相互死等；加上界后失败即返，调用方 fail-fast。这个值传入 `PostRdmaSend`/`PostReadyFlag`/`Drain`。

---

## 14.3 Init（L20-52）：把 GM 指针、layout、epoch 全部就位

逐字段看（每个赋值都对应 tiling 或 plan 的一个来源）：

```cpp
info_ = tiling;
header_ = (__gm__ PlanHeader *)layeredPlan;
plan_ = (__gm__ int32_t *)layeredPlan;
```

- `info_` 是 `CamMoeLayeredInfo`，全部字段由 host 侧 tiling 填（第 12 章）：`epRankId`、`epWorldSize`、`serverNum`、`ranksPerServer`、`rankInServer`、`moeExpertNum`、`k`、`h`、`maxBs`、`slotsPerServer`、`recordStride`、`dispatchChunkPackets`、`aivNum`、`isHybridDeployment` 等。
- `header_` 与 `plan_` 指向**同一块 GM**（layeredPlan tensor），只是一个按 `PlanHeader` 结构体读头 128B，一个按 int32 数组读各 section（偏移由 `MakePlanLayout` 给出）。**为什么两个指针**：头用结构体字段名可读性好，section 用数组索引可计算。

```cpp
x_ = (__gm__ T *)x;
weights_ = (__gm__ float *)topkWeights;
topk_ = (__gm__ int32_t *)topkIdx;
recv_ = (__gm__ T *)recvX;
recvTopk_ = (__gm__ int32_t *)recvTopkIdx;
recvWeights_ = (__gm__ float *)recvTopkWeights;
doorbellUb_ = &doorbellUb; headUb_ = &headUb; copyUb_ = &copyUb;
scratch_ = (__gm__ uint32_t *)workspace;
```

- `x_` 是输入 hidden（[bs, h]，T=bf16/fp16）；`weights_`/`topk_` 是 [bs, k] 的路由权重与专家 id；`recv_`/`recvTopk_`/`recvWeights_` 是输出：compact 行布局的 recv_x、recv_topk_idx、recv_topk_weights。
- `doorbellUb_`/`headUb_` 是 RDMA post 用的门铃与队列头暂存（**headUb 必须 32B 对齐**，见 14.16 的 507035 注释）。
- `copyUb_` 是 16KB 通用搬运暂存。
- `scratch_` 指向 workspace GM，是**每核 48 词的状态区**（14.6），不是 window——window 由 comm_ 管理。

```cpp
sourceServer_ = info_.epRankId / info_.ranksPerServer;
localExperts_ = info_.moeExpertNum / info_.epWorldSize;
expertsPerServer_ = localExperts_ * info_.ranksPerServer;
```

- `sourceServer_`：本 rank 属于哪台 server（rankId / 16）。**命名容易误导**：它表示"我自己所在的 server"，在发送侧是 source、在接收侧是 target，全文件通用。
- `localExperts_` = 256/32 = 8（满载例）；`expertsPerServer_` = 8*16 = 128。专家 id 归属判定：rank R 拥有 `[R*8, (R+1)*8)`；server S 拥有 `[S*128, (S+1)*128)`。

```cpp
layout_ = MakeWindowLayout(...);  // 与 notify 完全相同的入参
comm_.Init(info_.epRankId, roceContext, hcommUb, ...);
localOut_ = (__gm__ uint8_t *)comm_.WindowOut(info_.epRankId);
epoch_ = (uint64_t)header_->epochLo | ((uint64_t)header_->epochHi << 32);
```

- `layout_` 用与 notify 相同的参数重算 `MakeWindowLayout`——**两边独立重算同一布局**，这是 ABI 一致性的关键：只要 plan.h 的函数不变，两个 kernel 对同一个 window 的每个偏移都得到相同值。所有字段数值见 14.17 工作例。
- `WindowOut(epRankId)`：A3 上即 `rdmaContext_->ipcBuffer[rank]` 的本 rank 窗口基址（第 10 章）。`localOut_` 是本 kernel 所有"本地出站 staging"的基址。
- `epoch_`：notify 在阶段 2 写进 plan 头的批次号。dispatch 只是**读**它——同一 epoch 贯穿 notify→dispatch→combine，flag 用 `(epoch<<8)|phase` 区分批次，防止上一轮残留 flag 被误认。

## 14.4 工具函数族（L67-199）

### 14.4.1 ActiveAivNum（L67-70）

`return info_.aivNum == 0 ? 1 : info_.aivNum;`——实际并发核数。满载 48。**为什么兜底 1**：host 异常给 0 时避免除零，退化为单核顺序执行（此时 DedicatedRoles=false，角色映射用取模，见 14.6）。

### 14.4.2 PacketIndex（L72-75）

`server * slotsPerServer + slot`：把 (目标 server, round 内槽位) 映射到 plan 的 `[serverNum*slots]` packetDesc 行。**为什么是二维压平**：notify 阶段 3 按同一公式写入，两边必须一致。

### 14.4.3 BatchOffset（L77-88）——outbound 槽位地址

```cpp
const auto p = MakePlanLayout(bs, maxBs, k, moeExpertNum, epWorldSize, serverNum, ranksPerServer, 1U, maxBs);
const uint32_t base = p.outboundBase + 2U * targetServer;
const uint64_t compactOffset = (uint32_t)plan_[base] | ((uint64_t)(uint32_t)plan_[base+1] << 32);
return DispatchPayloadAddress(layout_, compactOffset);
```

- **为什么每次调用都重算 MakePlanLayout**：PlanLayout 是纯函数、无状态，编译器会把常量折叠；重算避免了把 PlanLayout 存成员（省 8 字节寄存器/缓存）。代价是每次几十条整数指令，相对 GM 搬运可忽略。
- `outboundBase + 2*targetServer`：plan 里每个目标 server 存一对 int32（lo, hi）拼成 64 位字节偏移——**64 位是因为 window 可达 ~2GB，32 位不够**（requiredBytes ≈ 2,002,779,776 已超过 2^31，但单偏移仍 < 2^32；用 64 位是为与未来更大容量兼容，且与 ingress 的表示法一致）。
- 值是谁写的：notify 阶段 5 `PlanOutboundPayloads`（第 13 章），`= targetServer * dispatchBatchStride` 的紧凑前缀。
- `DispatchPayloadAddress(layout_, x) = layout_.dispatchPayloadOffset + x`：把"payload 区内相对偏移"翻译成"window 内绝对字节偏移"。

### 14.4.4 IngressOffset（L90-99）——ingress 槽位偏移（动态分配！）

```cpp
const uint32_t base = (send ? p.sendIngressBase : p.recvIngressBase) + 2U * sourceServer;
return (uint32_t)plan_[base] | ((uint64_t)(uint32_t)plan_[base+1] << 32);
```

**这是全章最容易误解的一处，务必逐字理解**：

- ingress 偏移**不是静态布局常量**，而是 notify 在阶段 11 `AssembleBaseAcksAtProxies` **按本轮实际 outbound 字节数动态分配**的：
  `ingressBase(sourceServer) = outboundTotalBytes + Σ_{preceding source servers} AlignUp64(DispatchBatchPayloadBytes(packetCount, memberCount, recordStride))`。
  即 payload 区 = `[outbound 紧凑前缀][按源 server 顺序紧凑排列的 ingress 槽位]`，互不重叠、不浪费。
- 该值经 BaseAck 的 `BaseAckControlMeta.ingressOffsetLo/Hi` 回传给源 server 的同号 rank；源侧 notify 阶段 13 `ApplyAllReturnedRowBases` 把它存进 `sendIngressBase + 2*target`；目标侧 notify 把它存进本 rank plan 的 `recvIngressBase + 2*sourceServer`。
- 于是 dispatch 发送侧读 `IngressOffset(dest, /*send=*/true)` 得到"我该写到对端哪个槽"；接收侧读 `IngressOffset(src, /*send=*/false)` 得到"我该从本窗口哪个槽读"。**同一数值经 BaseAck 握手，两端 plan 各存一份**——这是跨 server 搬运能无额外同步对接的根本原因。
- `DispatchPayloadAddress(layout_, ingress)` 在两侧分别叠加各自窗口的同一 `dispatchPayloadOffset`，地址天然对齐。

### 14.4.5 DispatchReadyAddress（L101-104）

`PhaseFlagOffset(layout_, serverNum, sourceServer, targetServer, DISPATCH_DATA_READY)`——某个 (sourceServer→targetServer) 对的"数据就绪"flag 在 window 里的偏移。公式展开（plan.h L547-553）：

`stateOffset + ((targetServer*serverNum + sourceServer)*stateLaneStride + phase)*8`

**为什么 lane 用 (target, source) 顺序**：每条 lane 属于"target 接收 source"这一对方向；接收核按 `DispatchReadyAddress(sourceServer, sourceServer_)` 取"source→我"的 lane。`stateLaneStride=280` 词的推导见 14.17。

### 14.4.6 CopyPeerBytes / CopyLocalBytes（L106-124 / L188-199）

完全相同的双函数：GM→UB→GM，按 16KB 分片。两个名字区分语义（peer=可能指向 window 内他人区域，local=只在本窗口/普通 GM），实现一致：

```cpp
DataCopyPad(*copyUb_, srcTensor, params, padParams);   // GM -> UB (MTE2)
SyncFunc<HardEvent::MTE2_MTE3>();                       // 等 MTE2 完成再发 MTE3
DataCopyPad(dstTensor, *copyUb_, params);               // UB -> GM (MTE3)
SyncFunc<HardEvent::MTE3_S>();                          // 等 MTE3 完成再返回（标量可见）
```

- 注释明确：**GM→UB→GM 没有 vector 阶段，依赖是 MTE2→MTE3 而非 MTE2→V**。这是 Ascend 流水线事件模型最容易写错的地方，注释防退化。
- **为什么 A3 上能用 LoadPeerBytes/DataCopyPad 读同节点他人窗口**：同 server 16 卡经 HCCS 全互联，peer window 映射到本核 GM 地址空间，MTE 可直接访问；跨 server 则**不允许**（无映射），必须 RDMA——这正是 14.11 里 `proxyRank = sourceServer_*rps + proxy`（同节点）而非 `sourceServer*rps+proxy`（远端节点）的生死差别，误用即 507035。

### 14.4.7 CopyPeerFlag（L126-135）——写单个 64 位 flag

`doorbellUb_->SetValue(0, value)` 借 doorbell UB 当 8B staging（借用合法：此时门铃不在用），`DataCopyPad` 8B 到 GM。前后 `S_MTE3` / `MTE3_S` 保证标量写→MTE3→返回的顺序。

### 14.4.8 StoreWords（L137-162，两个重载）

把最多 count 个 uint32 经 copyUb 批量写到 GM（`uint32_t*` 与 `uint8_t*` 两个目标类型）。**为什么走 UB 而不是直接 scalar store**：AIV 标量写 GM 会绕过 DCCI 一致性粒度且性能差；UB 缓冲 + DataCopyPad 是推荐路径，且天然满足 32B 对齐（count*4 不足 32B 时 DataCopyPad 自动 pad）。

### 14.4.9 LoadWord / LoadPeerBytes（L164-186）

- `LoadWord`：从 GM 读 4B 到 UB 再 `GetValue(0)`，同步 `MTE2_S`。用于读 scratch 状态词。
- `LoadPeerBytes`：GM→UB 任意字节，同步 `MTE2_S`，数据留在 copyUb 供后续 `GetValue` 或再 DataCopyPad 写出。**这是消费侧"读同节点 proxy 窗口"的唯一入口**。

## 14.5 打包（L201-307）

### 14.5.1 BuildBatchMeta（L201-227）

按 `destinationServer = aiv; destinationServer += aivNum` 分核（serverNum=2 ⇒ 只有 AIV0/1 各写一条）。对每个目标 server，在其 outbound 槽位头部写 8 词：

```cpp
const uint32_t headerWords[8] = {packets, members, sizeof(DispatchBatchMeta),
                                 tokenOffset, memberOffset, 0U, 0U, 0U};
```

- `packets = plan_[packetCountOffset + destinationServer]`：notify 阶段 4 归约后的"本 rank→该 server 的 packet 数"。
- `members = plan_[dispatchMemberCountOffset + destinationServer]`：同理的 member 总数。
- `tokenOffset = AlignUp(32 + packets*12)`：PacketMeta 数组之后 32B 对齐，TokenRecord 起点。
- `memberOffset = AlignUp(tokenOffset + packets*recordStride)`：MemberMeta 起点。
- **word5=0、word6/7（ingressOffsetLo/Hi）=0**：网络 ingress 头里这两个词必须为零——plan.h L209 注释明确：Lo/Hi 词**只**在 owner-fanout 头里使用（14.13 的 WriteMetadataHeader 才填），网络头填了反而会让消费侧误以为收到的是 fanout 头。这是 ABI 的微妙约定。
- 注意这里算 token/member 偏移用的是 `AlignUp`（32B），与 plan.h `DispatchBatchPayloadBytes` 用的 `AlignUp64` 在满载例中数值一致（800/922400/928544），因为 64B 是 32B 的倍数且各段边界本来就是 64 的倍数。**这是"恰好一致"而非"同一函数"，记录为已证实的一致数值、实现上两处独立**。

### 14.5.2 BuildRecordsParallel（L229-243）

`packets = serverNum * slotsPerServer = 128`，按 aiv 平分 [begin, end)。**为什么是 128 而不是实际 packets 之和 128**：槽位包含空槽（memberCount≤0 的 packet 不发往该 server），`BuildDispatchRecord` 开头会跳过。满载时每 server 恰好 64/64 满。

### 14.5.3 BuildDispatchRecord（L245-307）——单个 packet 的完整装配

输入 (destinationServer, slot)：

1. 读 `packetDesc = plan 的 SourcePacketDesc`（{sourceToken, memberBegin, memberCount, dispatchOrdinal}）；`memberCount <= 0` 直接 return（空槽）。
2. `ordinal = dispatchOrdinal`：notify 归约时分配的**该 server 批内紧凑序号**。packet/topic 一律按 ordinal 紧凑排列，接收侧才能用连续区间切 chunk。
3. 重算 packets/tokenRecordOffset/memberMetaOffset（与 BuildBatchMeta 同公式）——**每个核独立重算而非读回头**，因为头部此刻可能正被另一个核（AIV0/1）写着，读后写竞争；公式是纯函数，重算免费且安全。
4. 写 PacketMeta[ordinal] = {sourceToken, memberBegin, memberCount}（3 词，12B）。
5. `CopyLocalBytes(record, x_ + sourceToken*h, h*sizeof(T))`：把源 token 的 hidden 向量搬进 record 前 14336B。
6. 在 `record + DispatchTopkRouteOffset(h, sizeof(T))`（=AlignUp(14336)=14336）起写 k 条 `DispatchTopkRouteRecord{expertId, weightBits}`。`weight.value` 经 union 取 bits——**浮点按位搬运而非数值转换**，combine 端原样还原。
7. 写 MemberMeta：从 plan 的 memberDesc 区把该 packet 的每条 member（{expertId, expertRow, topkSlot}）原样复制到 batch 的 memberMetaOffset+memberBegin 起。**注意 expertRow 此时是最终行号**（notify 阶段 13 已用 BaseAck 回填），dispatch 不需要再算任何偏移——"发车前路线已全部定死"的又一体现。

## 14.6 Scratch 与角色分工（L309-350）

### 14.6.1 ScratchStride/Scratch/InitPipelineScratch（L309-329）

```cpp
words = serverNum * (ranksPerServer + 2);   // 2*(16+2)=36
return (words + 15) / 16 * 16;              // 48 词/核
```

每核 48 词 = 192B 的 GM scratch，布局（注释 L311）：

| 词范围 | 内容 |
| --- | --- |
| [0, serverNum) | 发送进度 state[server]：bit0-28=next、bit30=OUTBOUND_ACK、bit31=INBOUND_ACK（14.9） |
| [serverNum, 2*serverNum) | 接收进度 state[serverNum+sourceServer]：0/1..chunks+1（14.10） |
| [2*serverNum, 36) | 消费进度 index=`2*serverNum + src*rps + proxy`，取值 0/1..chunks/0xffffffff/0xfffffffe（14.11） |
| [36, 48) | padding（16 词对齐补齐） |

`InitPipelineScratch` 每次 16 词一批 StoreWords 清零。**为什么清零在 BuildRecords 之后、RunPipeline 之前**：状态必须全 0 起跑，而清零本身也是 GM 写，要赶在第二个 SyncAll 前完成，保证所有核看到干净状态。

### 14.6.2 DedicatedRoles（L331-335）

`ActiveAivNum() >= 2*serverNum + ranksPerServer` ⇒ 48 ≥ 20 成立。**含义**：核够多，发送核（0/1）、接收核（2/3）专职化，其余 44 核全给 owner worker。若不成立（核少），所有角色用取模映射到现有核，同一核身兼多职（正确性不变、吞吐下降）。

### 14.6.3 OwnerWorkerCount / OwnerWorkerCore（L337-350）

```cpp
ownerCores = aivNum - 2*serverNum;              // 48-4=44
count(proxy) = (44 + 16 - 1 - proxy) / 16;      // = (59-proxy)/16
core(proxy, worker) = 4 + proxy + worker*16;
```

- proxy 0..11 → 3 人，proxy 12..15 → 2 人，合计 44。proxy 编号小的多分 1 人——`(59-proxy)/16` 在 proxy=11 时 = 48/16 = 3，proxy=12 时 = 47/16 = 2。
- `OwnerWorkerCore` 把 44 个核按"proxy 为主键、worker 跨 rps 步进"铺开：worker w 的核号 = 4+proxy+16w，保证同一 proxy 的多个 worker 核号不撞，且随 proxy 连续铺满 4..47。
- **为什么要多个 worker 伺候一个 proxy**：一个 proxy（同号 rank）可能带来整 server 64 条 token，消费是 LoadPeerBytes + 写 recv_ 的重活，3 核区间平分（14.11 的 myBegin/myEnd）把延迟摊到 1/3。

## 14.7 flag 原语（L352-403）

### 14.7.1 ProbeFlag（L352-366）——为什么先 cacheReadInvalidate

```cpp
cacheReadInvalidate((__gm__ uint8_t*)flag, 8);   // 丢掉本核缓存行
DataCopyPad(copyUb, source, 8B);                  // 从 GM 重读
```

注释原文：该词由**对端 RDMA 引擎**写入，绕过本核 cache；不 invalidate，轮询循环可能永远读到到达前的旧值。notify 的 Wait() 同款处理。这是 RDMA 直写 window 与 AIV cache 一致性模型的关键差异，**少这一句就是偶发死等**。

### 14.7.2 HasFlag（L368-371）

`ProbeFlag(offset) == ComposeFlag(epoch_, phase)`：值精确等于 (epoch<<8)|phase。**为什么精确比较而非 ≥**：flag 单调不换相，但不同 epoch 会复用同一地址；epoch 匹配是"本轮"的判据。

### 14.7.3 两类 pipeline flag 地址（L373-382）

- `SourcePipelineAddress(src, dst, slot)` = `DispatchSourcePipelineFlagOffset`：state 区 lane (dst,src) 的词 `13 + rps*rps + slot`（plan.h L538-545）。slot ∈ [0, maxChunks+2)：0..maxChunks-1 是 chunk ready，maxChunks 是 reusable，maxChunks+1 是 reverse_done。
- `OwnerPipelineAddress(src, proxy, slot)` = `DispatchOwnerPipelineFlagOffset`：`dispatchPipelineFlagOffset + ((src*rps+proxy)*(maxChunks+2)+slot)*8`。每个 (src, proxy) 对独立一条 (maxChunks+2) 词的 lane。
- **为什么 source 用 state 区而 owner 用独立 fanout flag 区**：source pipeline 是跨 server 的（flag 经 RDMA 写到对端），state 区是所有跨 server phase flag 的集中地；owner pipeline 是本 server 内 AIV 间 DataCopy 通信，走 fanout 区避免与 RDMA flag 区混布（也便于 fanout 区整体隔离在 dispatchPipelineFlagOffset 之后）。

### 14.7.4 SendFlagToRank（L384-403）

```cpp
CopyPeerFlag(local, ComposeFlag(epoch_, phase));       // 先写本地副本
#ifndef __DAV_C310__
cacheWriteThrough(local, 8);                            // A3: flush 到 GM
#endif
remote = WindowIn(rank) + offset;
if (rank == epRankId) CopyPeerFlag(remote, ...);        // 本 rank：本地拷贝
else { PipeBarrier<PIPE_ALL>(); PostReadyFlag(local, remote, rank, ...); }
```

- **为什么先写本地再发远端**：A3 的 AiRMA ready-flag WQE 从 **GM** 取源字，不从 AIV cache；不 flush，NIC 读到上一轮值，对端 HasFlag 永不匹配（注释 L388-390 原文）。`cacheWriteThrough` 在 A3（`__DAV_C310__` 未定义）执行；A5 路径由 hcomm 处理，不需要。
- `PipeBarrier<PIPE_ALL>` 在 post 前排空全部流水线，保证 flag 数据已对 GM 可见再敲门铃。
- **同 rank 分支**：目标就是自己（本 server 自环），本地拷贝即可，跳过 RDMA。

## 14.8 发送原语（L405-479）

### 14.8.1 WriteBatchRange（L405-418）

```cpp
if (bytes == 0) return true;
if (rank == epRankId) { CopyPeerBytes(dst, src, bytes); return true; }
const bool ok = comm_.PostRdmaSend(src, dst, rank, bytes, doorbell, head, timeout);
return ok;
```

- 注释（L414-415）：**返回值曾经被查掉**，AiRMA 表为空/endpoint 为空的拒绝与成功入队无法区分；现在 ok 必须回传，调用链一路向上（虽然 TrySendServer 目前不据此改状态，但保留给上层日志与后续重试）。
- 注意参数顺序 `PostRdmaSend(src, dst, ...)`：src 是本窗口 GM，dst 是对端 window 地址。

### 14.8.2 SendMetadata（L430-460）——头 + 元数据段先行

```cpp
rank = destinationServer*rps + rankInServer;      // 对端同号 twin
bytes = DispatchBatchPayloadBytes(packets, members, recordStride);
ingress = IngressOffset(destinationServer, /*send=*/true);
cacheWriteThrough(batch, bytes);                  // A3 only
remote = WindowIn(rank) + DispatchPayloadAddress(layout_, ingress);
if (chunks <= 1) WriteBatchRange(rank, remote, batch, bytes);
else {
    WriteBatchRange(rank, remote, batch, tokenOffset);                        // [头+packetMeta]
    WriteBatchRange(rank, remote+memberOffset, batch+memberOffset, members*12); // [memberMeta]
}
PublishDispatchReady(destinationServer, rank);
```

- **为什么多 chunk 只写两段**：tokenRecord 段（最大 922400B）由 SendChunk 分块推进，元数据先到位让对端尽早开 fanout；单 chunk 时一次全写省一次 post。
- flush 注释（L441-444）：member 段是较早的本地写，WQE 从 GM 取数，不 flush 可能读到上一轮字节，而头（更早写的独立写）看起来却正常——**症状是"头对、member 错"**，极难排查，故注释立此存照。
- 末尾 `PublishDispatchReady` 置 DISPATCH_DATA_READY（14.8.4）。

### 14.8.3 SendChunk（L462-479）

```cpp
begin = chunk*dispatchChunkPackets; end = min(packets, begin+dispatchChunkPackets);
offset = tokenOffset + begin*recordStride;
dst = WindowIn(rank) + DispatchPayloadAddress(layout_, ingress) + offset;
WriteBatchRange(rank, dst, batch+offset, (end-begin)*recordStride);
SendFlagToRank(rank, SourcePipelineAddress(sourceServer_, dest, chunk), DISPATCH_CHUNK_READY);
```

- 每 chunk 写一段连续 tokenRecord 区间；flag 写到**对端** state 区 lane (dst=destinationServer, src=sourceServer_) 的 chunk 词。**注意 lane 方向**：发送核写 `(sourceServer_, dest)` 于对端窗口，接收核在自己窗口读 `(dest=sourceServer_, src)`——同一对 (src,dst) 在两端窗口各有一份，方向语义一致。

### 14.8.4 PublishDispatchReady（L780-803）

与 SendFlagToRank 同构，但：本地 flag 在 `localOut_ + readyOffset`；若 destinationServer == sourceServer_（自环），直接 `CopyPeerFlag(remoteFlag)` 完事，否则 flush + PipeBarrier + `PostReadyFlag`。**DISPATCH_DATA_READY 是接收核状态机的起点触发**（14.10）。

## 14.9 发送状态机 TrySendServer（L481-531）

每个发送核（aiv=server）对**一个**目标 server 循环调用，state 词 bit 布局（注释 L483-487）：

| 位 | 含义 |
| --- | --- |
| bit0-28 | next：发送进度（0=未发元数据，1..chunks=已发到第 next-1 chunk，>chunks 后不再发） |
| bit30 | OUTBOUND_ACK：对方已回 DISPATCH_REUSABLE（我的 outbound 可复用） |
| bit31 | INBOUND_ACK：我已向对端同号 rank 发 DISPATCH_REUSABLE（对方释放对我的 ingress） |

循环体三步：

1. **推进发送**（L493-504）：`next <= chunks` 时，next==0 → SendMetadata，否则 SendChunk(next-1)；然后 `current = (current & 0xc0000000) | (next+1)` 写回。**为什么保留高两位再 +1**：两位 ACK 可能已置，不能覆盖。
2. **INBOUND 收尾**（L505-522）：等**本地** `SourcePipelineAddress(server, sourceServer_, maxChunks+1) == DISPATCH_REVERSE_DONE`（本地接收核已把该 server 发来的元数据全部转发完，14.10），且本 server 全部 16 个 owner 的 `OwnerPipelineAddress(server, owner, maxChunks+1) == DISPATCH_REUSABLE`（14.11 的 worker0 发布）；都齐了，向对端同号 rank 发 `SourcePipelineAddress(server, sourceServer_, maxChunks) = DISPATCH_REUSABLE`，置 INBOUND_ACK。**含义**："你发给我的数据我全部消费完，你写在我窗口的 ingress 可以回收了"。
3. **OUTBOUND 收尾**（L523-528）：`next > chunks`（我已发完）且对端窗口 lane `(sourceServer_, server)` 的 maxChunks 词 == DISPATCH_REUSABLE——**对方告诉我它消费完了我发给它的**，置 OUTBOUND_ACK。

返回 `(OUTBOUND_ACK|INBOUND_ACK) 均置位`。两个 ACK 方向相反、缺一不可：一个释放我的 outbound，一个释放对方在我窗口的 ingress。

### DrainOutbound（L533-545）

发送核对其目标 rank 调 `comm_.Drain(rank, kCrossPostTimeoutCycles)`：等所有已 post 的 WQE 真正完成（SQ 清空）。**为什么需要**：RunPipeline 结束只代表"flag 都置了"，RDMA 写可能还在飞；不 Drain 就进 SyncAll 后下一轮 notify 可能改写 window，把在飞的写覆盖。这是四段流水最后设 Drain + SyncAll 的原因。

## 14.10 接收状态机 TryReceiveSource（L557-651）

每个接收核（aiv=serverNum+sourceServer）对**一个**源 server，进度存 `state[serverNum+sourceServer]`：

**next == 0（等元数据）**：

1. `ProbeFlag(DispatchReadyAddress(sourceServer, sourceServer_))` 等 DISPATCH_DATA_READY（L564-568），不到即返回 false 下轮再来。
2. 读 control lane（`ControlLaneOffset(layout_, worldSize, sourceRank, sourceServer_)`，`sourceRank = sourceServer*rps + rankInServer`）的 `CountControlMeta.word0 = returnBase`，存 plan `reverseReturnBase + sourceServer`——**这是 combine 回送时源 rank 的 return 槽位基址**。
3. 读 control + 32B（`CountControlDataOffset()`）的 round0 packetCount：
   - **== 0**：源无货。reverseCount=0；给每个本地 owner `WriteMetadataHeader(空, IngressOffset(src,false))`；PublishOwnerPipelineFlag(METADATA_READY@slot0)；本地写 DISPATCH_REVERSE_DONE@maxChunks+1；state=1；**返回 true**（该源已彻底完事）。
   - **≠ 0**：读 batch 头 5 词（packetCount/memberCount/packetMetaOffset/tokenRecordOffset/memberMetaOffset），reverseCount=packetCount；对 16 个 owner 各 `FanoutMetadataForOwnerGroup(src, owner, batch, meta, 0, 1)`；PublishOwnerPipelineFlag(METADATA_READY)；state=1；返回 false（还有 chunk 要等）。

**1 ≤ next ≤ chunks（等逐 chunk）**：

- chunk = next-1；等 `SourcePipelineAddress(src, sourceServer_, chunk) == DISPATCH_CHUNK_READY`；
- 重读 batch 头（发送端多 chunk 时分两段写，头先到）；`PublishOwnerPipelineFlag(src, chunk+1, DISPATCH_CHUNK_READY)` 通知本 server owner；
- `PersistReverseBatch(src, batch, meta, begin=chunk*9, end=min(packets, begin+9))` 建反向索引（14.14）；next++ 写回。

**next > chunks**：写本地 DISPATCH_REVERSE_DONE@maxChunks+1，返回 true。

**关键设计**：接收核**不搬 token 数据**，只做"元数据扇出 + 反向索引 + flag 中继"；token 由 owner worker 直接从 proxy 窗口拉（14.11/14.15）。这种"控制面集中、数据面分散"是 48 核分工的核心。

## 14.11 消费状态机 TryConsumeOwner（L653-738）

44 个 worker 核每人对 (source, proxy, worker) 三元组循环。index = `2*serverNum + src*rps + proxy`（注意：**不含 worker**——同一 proxy 的多个 worker 共享一条进度？不，见下）。

> 严谨说明（已证实）：index 不含 worker，但每个 worker 核有自己的 scratch 区（`Scratch(OwnerWorkerCore(proxy,worker))`），所以同一 proxy 的不同 worker 在各自 scratch 的同一 index 各记各的进度，互不覆盖。worker0 汇总时去读同伴 scratch 的同 index（L673-674）。

状态值：0=未开始；1..chunks=已消费 chunk next-1；0xffffffff=全部消费完；0xfffffffe=已向 proxy 发 DISPATCH_REUSABLE。

流程：

1. `0xfffffffe` → true（完事）。
2. `0xffffffff` → worker0 汇总：查 peer worker 的 scratch 同 index 都是 0xffffffff；齐了则向 `proxyRank = sourceServer_*rps + proxy` 窗口写 `OwnerPipelineAddress(src, rankInServer, maxChunks+1) = DISPATCH_REUSABLE`（告诉 proxy：本 rank 把你的货全拉完了），state=0xfffffffe。**非 worker0 直接返回 true**。
3. 等 `OwnerPipelineAddress(src, proxy, 0) == DISPATCH_METADATA_READY`（接收核 14.10 发的）。
4. 读**自己窗口**的 fanout 头（`DispatchMetadataFanoutOffset(layout_, rps, src, proxy)`，proxy=本核服务的 proxy=写入者 rankInServer）：packets=w0、packetOffset=w2、memberOffset=w4、ingress=w6|w7<<32（**这两个词就是 WriteMetadataHeader 填的 ingressOffsetLo/Hi**）。
5. next==0 → 置 1（已读头）；next>chunks → 置 0xffffffff。
6. chunk=next-1，等 `OwnerPipelineAddress(src, proxy, chunk+1) == DISPATCH_CHUNK_READY`。
7. 区间划分：`myBegin = begin + (end-begin)*worker/workers`，`myEnd = begin + (end-begin)*(worker+1)/workers`（整数比例切分，worker 间不重不漏）。
8. **proxyRank = sourceServer_*rps + proxy（同节点！）**，`proxyBatch = WindowIn(proxyRank) + DispatchPayloadAddress(layout_, ingress)`；`tokenOffset = AlignUp(packetOffset + packets*12)`；调 `ConsumeMetadataLaneSlice(...)` 拉数据。L725-729 注释：**若用 sourceServer 会解析到远端节点 rank，LoadPeerBytes 变成跨设备 MTE 访问 → 507035**。payload 在同号 twin（proxy）窗口里，只有元数据跨 server 扇出——这是 owner-fanout 双键寻址 (sourceServer, proxy=写入者 rankInServer) 的核心。
9. next+1 写回，返回 false（继续循环）。

**为什么 ingress 在 fanout 头里**：每个源 server 的 ingress 槽位动态分配（14.4.4），fanout 头把该值带给每个 owner，owner 才知道去 proxy 窗口的哪段读。这就是 plan.h L209 注释"ingress offsets used by owner-fanout header"的全部含义。

## 14.12 RunPipeline 主循环（L740-778）

```cpp
while (true) {
    bool done = true;
    for (server...)   if (aiv==sendCore) done &= TrySendServer(server, state);
                      if (aiv==recvCore) done &= TryReceiveSource(server, state);
    for (proxy...) for (worker...) if (aiv==OwnerWorkerCore(proxy,worker))
                       for (source...) done &= TryConsumeOwner(source, proxy, worker, workers, state);
    if (done) break;
    AscendC::GetSystemCycle();
}
```

- **每个核每轮只做自己的角色**：发送核 0/1、接收核 2/3、worker 核 4..47。`done &=` 表示"我负责的所有子任务都完成才算完"。
- 非本核角色跳过；不属于任何角色的核（不存在，48 核正好分完）done 恒 true。
- `GetSystemCycle()`：让流水线在空转时让出，避免死循环把 MTE/S 流水线堵死（也给 flag 到达留时间）。
- **退出条件是全角色 done**：发送双 ACK 齐、接收 reverse_done 写、消费全 0xfffffffe。任一未完成就继续自旋——这是软件流水，不是硬件 event。

## 14.13 扇出元数据族（L805-890）

### DispatchMetadataAddress（L805-808）

`DispatchMetadataFanoutOffset(layout_, rps, sourceServer, rankInServer)` = `dispatchFanoutOffset + (sourceServer*rps + rankInServer)*fanoutBatchStride`。**双键 (sourceServer, rankInServer)**：本 rank 作为接收核时，"我（rankInServer）从 sourceServer 收到的那批"的元数据要扇出到所有 owner 的窗口同一相对槽位。每个 owner 消费时按 (src, proxy) 取，proxy=写入者的 rankInServer，于是互不覆盖。

### WriteMetadataHeader（L810-829）

向 dst（owner 窗口的 fanout 槽）写 32B 头：w0=packetCount、w1=memberCount、w2=32（packetMeta 偏移）、**w3=0（tokenRecord 偏移——置 0 表示"本 owner 不适用"**，注释 L817；token 偏移由消费侧用 packets 重算）、w4=memberOffset=AlignUp(32+packets*12)、w5=0、w6/w7=ingressOffset lo/hi。

**为什么重算 memberOffset 而不照抄网络头的 w4**：fanout 槽的 batch stride 布局 member 区起点不同（fanoutBatchStride 的 memberMetaOffset 定义在 plan.h L619-621），且 fanout 头里 packetMeta 紧跟头（32+packets*12 对齐），与网络批相同的布局才能让 CopyPacket/MemberMetaRangeToOwner 的目标地址一致。

### CopyPacketMetaRangeToOwner / CopyMemberMetaRangeToOwner（L844-872）

从源 batch（本窗口 ingress 槽）的 packetMetaOffset/memberMetaOffset 起，把 [begin,end) 区间搬到 owner 窗口 fanout 槽的对应位置（CopyPeerBytes，同节点 HCCS 拷贝）。memberOffset 按 fanout 布局重算（L866-867）。

### FanoutMetadataForOwnerGroup（L874-890）

`localAiv==0` 写头（避免多核重复写头竞争）；packet/member 区间按 groupSize 比例切分。**当前调用点都是 (0,1)**（接收核单线程扇出），groupSize 参数为将来并行化预留——这是"为已知扩展留参数、但不过度设计"的取舍。

## 14.14 PersistReverseBatch（L892-935）——combine 的回程单

注释 L892-895 原文：在目标 server 的 proxy 卡上，把源 server batch 的路由信息持久化成反向索引，供 combine 把专家计算结果回送到正确的源 token。

对每个 ordinal ∈ [begin, end)：

1. 读 PacketMeta → {sourceToken, begin(memberBegin), count}。
2. `index = sourceServer*maxBs + ordinal`；写 `ReversePacketDesc{sourceServer*rps + rankInServer, sourceToken}` 到 plan `reversePacket` 区——**combine 据此知道"这行结果要送回哪个 rank 的哪个 token"**。注意 sourceRank 写的是 `sourceServer*rps + rankInServer`：源 server 的同号 twin，即真正持有该 token 的 rank。
3. 先把 k 条 `ReverseMember` 全填 INVALID_SLOT(-1)，再逐 member：读 MemberMeta{expert,row,slot}，再读该 packet 的 topkRoute[slot] 取 weightBits，写 `ReverseMember{expert,row,slot,weightBits}` 到 `reverseMember + index*k + slot`。**先填 -1 再覆盖**：token 发往该 server 的 member 可能少于 k（部分专家在另一 server），空余 slot 保持 -1，combine 跳过。

**为什么 dispatch 就建反向索引而不是 combine 现场解析**：反向索引写在 proxy 卡（持久 GM plan），跨后续多次 dispatch 与 window 复用都保留（plan.h L152 注释"retained across later dispatches and window reuse"）；combine 只需按图索骥，不必再解析网络批。

## 14.15 消费族（L937-1075）

### ConsumeMetadataPacket（L949-984）——单 packet 的落盘

1. 读 PacketMeta{sourceToken, memberBegin, memberCount}；`memberCount==0` 跳过；**`memberCount > k` 跳过**（防御：元数据已坏，继续解析会把 compactRows 写越界 → vector core exception，注释 L962-963）。
2. `CollectLocalPacketMembers` 筛出属于本 rank 专家的 member，得 compactRows[]（本 rank recv_ 的行号）。
3. `LoadPacketTopkRoute`：从 proxyBatch 的 tokenRecord + `DispatchTopkRouteOffset(h, sizeof(T))` 读 k 条 {expert, weightBits}。
4. `CopyPacketTopkRouteToRows`：对每个命中 member 的行 row，写 `recvTopk_[row*k .. +k]` 与 `recvWeights_[row*k .. +k]`——**整 k 条路由都写**，不只命中的那条（recv_topk 需要完整 topk 列表供后续 reduce）。
5. `CopyPacketPayloadToRows`：把 tokenRecord 的 payload（h*sizeof(T)=14336B）按 16KB 分片 LoadPeerBytes 进 copyUb，再对每个 compactRow `DataCopyPad` 写到 `recv_ + row*h*sizeof(T) + byteOffset`，同步 MTE3_S。**一读多写**：同 token 命中本 rank 多个 member（多个本地专家行）时只拉一次网络数据。

### CollectLocalPacketMembers（L986-1028）——归属与越界判定

- `rowBound = plan_[localExpertOffset+last] + plan_[localExpertCount+last]`：本 rank recv_ 的最高合法行（注释 L991-993：越过它写 recv_ 会在 MTE3 写时 fault）。
- `expertBegin = sourceServer_*expertsPerServer_`；expert 不在本 server 段 → 跳过（发往本 server 的 member 专家必然在本 server，防御性）。
- `ownerInServer = (expertId / localExperts_) % rps != rankInServer` → 跳过（不是本 rank 的专家）。
- `row = localExpertOffset[localExpert] + expertRow`；`row >= rowBound` → 跳过。
- `localMemberCount >= kMaxTopk` → break（栈数组防爆）。

### CopyPacketTopkRouteToRows（L1043-1057）

先把 routeExperts/weightBits 转成 uint32 栈数组（StoreWords 需要），再逐 member 写整 k 条。`rowOffset = compactRows[member] * k`。

## 14.16 入口函数（L1100-1139）

```cpp
REGISTER_TILING_DEFAULT(...); TPipe pipe;
if (TILING_KEY_IS(13000)) {
#if (ORIG_DTYPE_X == DT_BF16 || ORIG_DTYPE_X == DT_FLOAT16)
    GET_TILING_DATA_WITH_STRUCT(...);
    TBuf rdmaUb;  pipe.InitBuffer(rdmaUb, 64U);
    TBuf copyUb;  pipe.InitBuffer(copyUb, kPeerCopyTileBytes);
    auto doorbellUb = rdmaUb.GetWithOffset<uint64_t>(1U, 0U);
    auto headUb     = rdmaUb.GetWithOffset<uint32_t>(1U, 32U);
    ...
    hcommTensor = copyTensor;   // A3: hcomm 不用
    op.Init(...); op.Process();
#endif
}
```

- `TILING_KEY_IS(13000)`：注释 L1108-1110——声明这个 key 才让 op 编译器生成 `_13000` funcEntry；host 侧 `SetTilingKey(13000U)` 与之配对，没有它只生成默认 key-0 入口。
- **headUb 偏移 32 的 507035 注释（L1123-1126，原文）**：DataCopyPad 的 UB→GM 方向要求 UB 地址 32B 对齐；head 原放在偏移 16，与 doorbell 挤在同一个 32B 块里，PostRdmaSend 回写 head 时 UB 地址未对齐，触发 vector core exception（507035）。notify 已按同样方式修正为 32。**rdmaUb 64B 布局**：doorbell@[0,8)、padding@[8,32)、head@[32,36)。
- A3 无 `__DAV_C310__`，`hcommTensor = copyTensor`（占位，comm_.Init 在 A3 不使用 hcomm）。

## 14.17 满载工作例（bs=64, maxBs=64, k=8, h=7168, bf16 eb=2, serverNum=2, rps=16, worldSize=32, rounds=1, slots=64, aivNum=48）

### 14.17.1 record 与 chunk

- `DispatchTopkRouteOffset = AlignUp(7168*2) = 14336`；`recordStride = AlignUp(14336 + 8*8) = AlignUp(14400) = 14400`。
- `DispatchChunkPackets(64, 14400) = min(64, max(1, 131072/14400)) = min(64, 9) = 9`；`maxChunks = (64-1)/9+1 = 8`。
- 满载 packets=64 ⇒ chunks=8；最后 chunk 有 64-7*9=1 条。

### 14.17.2 batch 布局（outbound/ingress 同构）

| 段 | 偏移 | 计算 |
| --- | --- | --- |
| 头 | 0 | 32B |
| PacketMeta | 32 | 64×12=768 → 末端 800 |
| tokenRecordOffset | 800 | AlignUp(800)=800 |
| TokenRecord | 800 | 64×14400=921600 → 末端 922400 |
| memberMetaOffset | 922400 | AlignUp(922400) |
| MemberMeta | 922400 | 512×12=6144 → 末端 928544 |
| **batchStride** | **928544** | AlignUp64(928544)（本身已是 64 倍数） |

`dispatchPayloadCapacity = 2*2*928544 = 3,714,176`。
`outboundBase[0]=0`、`outboundBase[1]=928544`，`outboundTotalBytes=1,857,088`。
**ingress 动态分配**（源 server 0/1 各 928544B）：recv/send ingress[0]=1,857,088、ingress[1]=2,785,632，末端 3,714,176 = capacity——**恰好占满**，证明容量公式 `2*serverNum*batchStride` 是最坏情况（双方向都满载）的紧上界。

### 14.17.3 window 关键偏移（MakeWindowLayout 输出）

| 字段 | 数值 | 推导 |
| --- | --- | --- |
| dispatchPayloadOffset | 114,944 | metadataEnd（notify 各区 AlignUp 后，推导见 13 章） |
| dispatchPayloadCapacity | 3,714,176 | 2×2×928544 |
| fanoutBatchStride | 6,944 | AlignUp64(AlignUp(32+64×12)=800 + 512×12=6144)=6944 |
| dispatchFanoutOffset | 3,829,120 | AlignUp64(114944+3714176) |
| dispatchFanoutBytes | 222,208 | 2×16×6944 |
| dispatchPipelineFlagOffset | 4,051,328 | AlignUp64(3829120+222208) |
| pipelineFlagBytes | 5,120 | 2×16×(8+2)×8 |
| partialOffset | 4,056,448 | — |
| stateOffset | 2,002,770,816 | AlignUp64(returnPartialOffset+returnPartialBytes)（partial 区 ~1.997GB，推导见 13 章） |
| stateLaneStride | 280 | 16 + 16×16 + 8 |
| **requiredBytes** | **2,002,779,776** | AlignUp64(stateOffset + 2×2×1×280×8 = 8960) = 2,002,779,776 |

`SourcePipelineAddress(src=0, dst=1, slot=0)` = stateOffset + ((1×2+0)×280 + 13 + 256 + 0)×8 = stateOffset + 829×8 = **2,002,777,448**。
`OwnerPipelineAddress(src=1, proxy=15, slot=9)` = 4,051,328 + ((1×16+15)×10+9)×8 = 4,051,328+319×8 = **4,053,880**。

### 14.17.4 48 核分工一览

| aiv | 角色 | 职责 |
| --- | --- | --- |
| 0 | 发送核→server0 + （打包/接收核无关） | TrySendServer(0) |
| 1 | 发送核→server1 | TrySendServer(1) |
| 2 | 接收核←server0 | TryReceiveSource(0) |
| 3 | 接收核←server1 | TryReceiveSource(1) |
| 4..47 | owner worker | (proxy=0..15, worker 0..2/0..1)：TryConsumeOwner(src∈{0,1}) |

打包阶段 BuildBatchMeta 由 aiv0/1 各写一条；BuildRecordsParallel 128 条按 48 核平分（每核 2~3 条）。

## 14.18 已证实 / 推断 / 遗留

**已证实（源码+注释直接证据）**：

- 全部行号、常量、公式、状态机 bit 布局、flag 协议、双键寻址、507035 三处注释（headUb 32、proxyRank 同节点、cacheWriteThrough 必要性）。
- ingress 动态分配链路：notify AssembleBaseAcksAtProxies 计算 → BaseAck 回传 → ApplyAllReturnedRowBases 存 sendIngress；recvIngress 由目标侧 notify 存。
- 反向索引语义（ReversePacketDesc/ReverseMember，先填 -1）。

**推断（无源码直接注释，据行为推理）**：

- `FanoutMetadataForOwnerGroup` 的 (localAiv, groupSize) 参数为并行化预留（当前恒为 (0,1)）。
- 发送侧 `WriteBatchRange` 的 ok 目前不驱动状态机动作，仅防静默失败。

**遗留**：

- TrySendServer 中 RDMA 失败（ok=false）无重试路径，失败将表现为对端 flag 不到、最终依赖 Drain 超时暴露；未在源码中找到更强的错误传播（DISPATCH_PIPELINE_ERROR 枚举存在但 dispatch kernel 未使用——如实记录）。
- BuildBatchMeta 用 `AlignUp`（32B）、plan.h 同公式用 `AlignUp64`（64B）：满载例数值一致，但对某些 (packets, recordStride) 组合可能给出不同 tokenOffset/memberOffset——发送端用 BuildBatchMeta 的公式、接收侧 plan.h 公式重算头时理论上一致性依赖"两端参数相同"。已核对：两端实际都用同一组 (packets, recordStride)，且 tokenOffset 恒为 64 倍数场景相同，但**严格说这是两个独立实现**，标记为需要注意的 ABI 细节。

## 下一章预告

第 15 章：combine kernel（`cam_moe_combine_normal_layered.cpp`，741 行）——专家计算完成后，如何按本章 PersistReverseBatch 留下的回程单，把结果 partial 写回源 rank 并归约。
