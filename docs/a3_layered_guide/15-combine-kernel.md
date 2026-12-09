# 15 · Combine Kernel：cam_moe_combine_normal_layered.cpp 逐行讲解

> 本章对象：combine 算子的 device 侧（AIV kernel）完整实现，786 行。
> 对应源码（仓库根 `d:\trae_codes\1204\sgl-kernel-npu\`）：
>
> - `csrc\deepep\ops\op_kernel\cam_moe_combine_normal_layered.cpp`（下称 combine kernel）
> - 公共通信适配：`csrc\deepep\ops\op_kernel\cam_moe_layered_comm.h`（comm.h，见第 10 章）
> - 公共布局/plan 数学：`csrc\deepep\ops\common\include\cam_moe_layered_plan.h`（plan.h，见第 08/09 章）
> - Host 侧 tiling：`csrc\deepep\ops\op_host\cam_moe_combine_normal_layered_tiling.cc`（第 12 章）
>
> 前置阅读：第 13 章（notify——`localExpertCount`/`localExpertOffset`/`packetSlot`/`sourceReturnBase`/`globalCombineRows` 的来源）、第 14 章（dispatch——`reverseCount`/`reverseReturnBase`/`reversePacket`/`reverseMember` 反向索引就是它的 `PersistReverseBatch` 持久化的，本章是它们的唯一消费者）。
>
> 本章回答一个问题：**dispatch 把 token 送到目标 server、本地专家算完之后，combine kernel 如何把每个 expert 的输出行按反向索引加权打包成 partial、送回源 rank，并在源侧跨 server 归约出最终 `xOut`——每一行在做什么、为什么、数据从哪来到哪去。**

---

## 15.0 一句话总览

combine kernel 是 dispatch 的**逆过程**，`Process()`（L62-90）按五个阶段顺序执行（段间各一次 `SyncAll<true>()`）：

1. **备料**：`StageOwnerRowsAndBases` + `FanoutExpertBases`——每个 rank 把自己专家的输出行（dispatch 写进 `recv_` 的 compact 行）搬进自己窗口的 ownerStage 区，并把"本 rank 各专家行的前缀和表"（expertBases）广播给本 server 全部 16 个 rank；
2. **屏障**：`PublishOwnerReady` + `WaitOwnerReady` + `PublishServerReady` + `WaitServerReady`（只 AIV0）——保证**全集群所有 rank 都备好料**之后才允许任何人读别人的 ownerStage；
3. **回送**：`RunPartialPipeline`——前 2 个核做 sender、46 个核分两组做 worker，按 dispatch 留下的反向索引把"属于发往某源 server 的 packet"的若干专家行读回来、按路由权重加权求和成一个 fp32 partial，再按 chunk 经 RDMA（同 server 则本地拷贝）写进**源 rank** 窗口的 sourcePartial 槽位，发完置 `COMBINE_SOURCE_READY`；
4. **归约**：`FinalizeOutput`——每个源 rank 按自己的 `packetSlot` 找到每个目标 server 回来的 partial，fp32 累加后 `CAST_RINT` 转回 bf16/fp16 写进 `xOut`；
5. **释放**：`PublishSourceConsumed` + `WaitConsumed` + `DrainOutbound`——通知对方 ownerStage 与 sourcePartial 都可复用，排空 RDMA 队列。

一句话：**dispatch 是"按路线图发货"，combine 是"按回程单把各家成品加权装箱、送回、开箱合并"。**

---

## 15.1 文件骨架

| 行号 | 内容 |
| --- | --- |
| L1 | `#if DEEPEP_CANN_VERSION_NUM >= DEEPEP_LAYERED_MIN_CANN_VERSION`：CANN 版本守卫 |
| L3-9 | 头文件：kernel_operator、本算子 tiling、comm.h、plan.h |
| L11-20 | 匿名命名空间常量（15.2） |
| L22-60 | `Init`：指针绑定、CombineWindowLayout、epoch（15.3） |
| L62-90 | `Process`：五段流水（15.0） |
| L93-119 | `AivNum`/`Expected`/`WaitFlag`：flag 轮询原语（15.4.1） |
| L121-152 | `CopyBytes`/`CopyFlag` 搬运原语（15.4.2） |
| L154-197 | `SendFlag`/`SendPayload`：同 server 本地拷贝、跨 server RDMA（15.4.3） |
| L199-232 | `StageOwnerRowsAndBases`（15.5.1） |
| L234-248 | `FanoutExpertBases`（15.5.2） |
| L250-280 | OwnerReady/ServerReady 四个屏障函数（15.6） |
| L282-355 | `BuildPartialPacket`：反向索引→加权 partial（15.7） |
| L357-364 | `PublishOwnerConsumed`（15.12） |
| L366-430 | Worker 角色与 chunk 进度簿记（15.8） |
| L432-455 | `ChunkCount`/`BuildNextChunkPacket`（15.8） |
| L457-489 | `TrySendPartialChunk` sender 状态机（15.9） |
| L491-528 | `RunGroupedPipeline`（15.10.1） |
| L530-601 | `RunRoundRobinPipeline`（15.10.2） |
| L603-627 | `RunPartialPipeline` 入口（15.10.3） |
| L629-634 | `WaitSourcePartials`（15.11.1） |
| L636-674 | `FinalizeOutput`（15.11.2） |
| L676-701 | 释放三件套（15.12） |
| L703-725 | 成员变量 |
| L728-784 | 全局入口 `cam_moe_combine_normal_layered`（15.13） |
| L786 | `#endif` |

---

## 15.2 常量逐条（L12-20）

```cpp
constexpr uint32_t kCopyTileBytes = 4096U;
constexpr uint32_t kMaxTopk = 16U;
constexpr uint32_t kMaxServers = 32U;
constexpr uint32_t kProgressStride = static_cast<uint32_t>(COMBINE_FLAG_STRIDE);
constexpr uint64_t kCrossPostTimeoutCycles = 1ULL << 32;
```

| 常量 | 值 | 为什么 |
| --- | --- | --- |
| `kCopyTileBytes` | 4096 | 本 kernel 所有 GM→UB→GM 搬运的 UB 暂存块（`copyUb`）。**比 dispatch 的 16KB 小**：combine 的通用搬运只搬 flag/进度字/expertBases 表这类小对象；真正的大批量搬运（hidden 行、partial）走专用的 `ownerRowUb`/`partialUb`，不经过 copyUb。 |
| `kMaxTopk` | 16 | `BuildPartialPacket` 栈数组 `ownerRows[kMaxTopk]`/`weights[kMaxTopk]` 的容量。语义与 dispatch 相同：一个 packet 最多 k 个 member，k ≤ 16 是协议假设；栈数组必须编译期定长，故用常量而非 `info_.k`。 |
| `kMaxServers` | 32 | `RunRoundRobinPipeline`/`RunPartialPipeline` 里 `counts[]`/`bases[]`/`buildChunk[]` 等栈数组容量，对应 plan.h 的 `MAX_SERVERS`。 |
| `kProgressStride` | 64 | = `COMBINE_FLAG_STRIDE`（plan.h L684）。chunk 进度簿记区里**每个 (source, worker) 槽独占 64B**，注释明确说"Short flag writes from different AIVs must not share a cache line"——46 个 worker 并发写同一 cache line 会互相覆盖，必须按 cache line 隔离。 |
| `kCrossPostTimeoutCycles` | `1<<32` | 与 dispatch 完全一致的 SQ credit 等待上界（注释 L16-19：默认无限等会让单个卡死 QP 把整轮变成 30~50s 挂死，最后被报成 vector core exception；加上界后打印失败 rank/QP 并继续）。传给 `PostReadyFlag`/`PostRdmaSend`/`Drain`。 |

---

## 15.3 Init（L26-60）

### 15.3.1 指针绑定

```cpp
info_ = tiling;
header_ = (__gm__ PlanHeader *)layeredPlan;
plan_ = (__gm__ int32_t *)layeredPlan;
recv_ = (__gm__ T *)recvX;
progress_ = (__gm__ uint8_t *)workspace;
chunkPackets_ = chunkPackets;
out_ = (__gm__ T *)xOut;
```

- `recv_`：dispatch kernel 的**输出** `recvX`（compact 行布局的本 rank 专家输入），同时是本地专家计算的输出——专家算子原地或另行计算后，combine 把它当作"本 rank 各专家的输出行表"读。**本章中 `recv_` 是唯一的数据源。**
- `out_`：最终输出 `xOut`（[bs, h]，每个源 token 的归约结果）。
- `progress_`：workspace GM 的前 `serverNum*workers*64` 字节，做 chunk 进度簿记（15.8），与窗口无关。
- `chunkPackets_`：tiling 算好的"每 chunk 几个 packet"（满载例 = 4，推导见 15.13.2）。
- 8 个 UB 指针（`doorbellUb_`/`headUb_`/`expertBasesUb_`/`copyUb_`/`progressUb_`/`partialUb_`/`weightedUb_`/`ownerRowUb_`）存为成员，它们的分工与尺寸见 15.13。

### 15.3.2 派生量与 layout

```cpp
server_ = info_.epRankId / info_.ranksPerServer;
localExperts_ = info_.moeExpertNum / info_.epWorldSize;
const auto base = MakeWindowLayout(...);
layout_ = MakeCombineWindowLayout(base, serverNum, ranksPerServer, localExperts_,
                                  ownerCapacity, info_.realMaxBs, info_.h, info_.elementBytes);
comm_.Init(...);
in_ = (__gm__ uint8_t *)comm_.WindowIn(info_.epRankId);
outWindow_ = (__gm__ uint8_t *)comm_.WindowOut(info_.epRankId);
epoch_ = info_.epoch;
```

- `server_`：本 rank 所在 server 编号（dispatch 里叫 `sourceServer_`，含义相同、命名不同）。
- `MakeWindowLayout` 用与 notify/dispatch **完全相同**的参数重算，只为取 `base.partialOffset`（dispatch partial 区起点）作为 combine 窗口布局的起点。**已证实**（plan.h L642-644 注释）：combine 在 dispatch 释放 window lane 之后运行，所以 combine 的整个区域**叠在 dispatch 的 partial 区之上**；owner rows、出站 partial、入站 partial 各占互不重叠的区段（即便 A5 上 WindowIn/WindowOut 别名）。
- `MakeCombineWindowLayout` 的关键入参：`ownerCapacity` = tiling 的 attr `globalCombineRows`（notify 阶段 13 写进 plan 头的"全局最大 compact 行数"，第 13 章），决定 ownerStage 区容量；`info_.realMaxBs` 作为 `maxBs` 只用于 partial 区容量计算 `partialBytes = serverNum*maxBs*partialStride`。
- **epoch 来源差异（已证实）**：combine 的 `epoch_ = info_.epoch`，即 tiling attr `invocation_id`；notify 也用 `info_.epoch`；只有 dispatch 从 plan 头读（notify 阶段 2 写入）。三者数值相同，只是取处不同。
- 满载例的 `CombineWindowLayout` 全部字段数值见 15.15。

---

## 15.4 通信原语族（L93-197）

### 15.4.1 WaitFlag（L102-119）：轮询等一个 flag

```cpp
auto *flag = (__gm__ uint64_t *)(in_ + offset);
while (true) {
    cacheReadInvalidate((__gm__ uint8_t *)flag, sizeof(uint64_t));
    DataCopyPad(*copyUb_, source, {1U, 8U, ...});
    SyncFunc<HardEvent::MTE2_S>();
    if (words.GetValue(0) == Expected(phase)) break;
    AscendC::GetSystemCycle();
}
```

- 读的是**自己 WindowIn** 里的 flag（对方已经写进来）。`cacheReadInvalidate` 先作废 cache 再经 MTE2 读进 UB，保证看到对方的最新写而不是 cache 里的上一轮残留。
- `Expected(phase) = ComposeFlag(epoch_, phase)` = `(epoch<<8)|phase`：带批次号，上一轮的同相位残留 flag 不可能被误认为本轮（epoch 单调）。
- `GetSystemCycle()` 是降频自旋让出流水线。

### 15.4.2 CopyBytes / CopyFlag（L121-152）

`CopyBytes`：GM→UB→GM 按 4KB 分片，`dst==src` 直接返回（同 rank 本地拷贝时源目的可能是同一地址）。L132-135 注释与 notify/dispatch 完全相同：GM→UB→GM 没有 vector 段，依赖是 MTE2→MTE3，若等 `MTE2_V` 会把 UB→GM 与载入竞争、把上一轮 UB 残留写出去。

`CopyFlag`：把 8B flag 值先放进 `doorbellUb_`（SetValue），`S_MTE3` 后 DataCopyPad 到 GM。借 doorbell UB 当 8B staging——因为 flag 太小，不值得动 copyUb。

### 15.4.3 SendFlag / SendPayload（L154-197）

两个函数同构：**同 server（`rank / ranksPerServer == server_`）走本地拷贝**（`CopyFlag`/`CopyBytes`，经 MTE3 写对方 WindowIn）；**跨 server 走 RDMA**：

```cpp
auto *src = (__gm__ uint64_t *)(outWindow_ + stagingOffset);
CopyFlag(src, Expected(phase));
cacheWriteThrough(src, 8);   // 非 A5 平台
AscendC::PipeBarrier<PIPE_ALL>();
comm_.PostReadyFlag((GM_ADDR)src, (GM_ADDR)dst, rank, *doorbellUb_, *headUb_, kCrossPostTimeoutCycles);
```

- **为什么先写自己 WindowOut 再 Post**：AiRMA 的 WQE 从 **GM 经网卡**读 flag 字，不经过 AIV cache；L162-165 注释（与 dispatch `SendFlagToRank` 同款）说明若不做 `cacheWriteThrough`，对端会一直读到上一次调用的残留值直到看门狗报 vector core exception。staging 偏移（`serverFlagStageOffset`/`sourceFlagStageOffset`/`consumedFlagStageOffset` 三段）就是为了给这种 WQE 源 flag 准备**专属、不重叠**的 GM 槽位。
- `SendPayload`（L175-197）用于 partial 数据本体：同 server 本地 `CopyBytes`；跨 server 按 **1MB 分片**循环 `PostRdmaSend`（`1U<<20U`），每片先 `cacheWriteThrough`。**为什么 1MB 分片**：RDMA 单 WQE 长度上限与 SQ credit 的实用折中——一次 chunk 的 partial 是 `chunkPackets*partialStride = 4*28672 = 114688B`（满载例），一次 post 就够；分片逻辑是为更大配置预留。失败返回 false，调用方（`TrySendPartialChunk`）保持 `nextChunk` 不变重试——L475-478 注释：若失败还发 SOURCE_READY，对端会消费一个根本没到的 partial。

---

## 15.5 备料：StageOwnerRowsAndBases + FanoutExpertBases

### 15.5.1 StageOwnerRowsAndBases（L199-232）

```cpp
uint32_t prefix = 0U;
const bool publishBases = GetBlockIdx() == 0U;
for (uint32_t expert = 0U; expert < localExperts_; ++expert) {
    if (publishBases) expertBasesUb_->SetValue(expert, prefix);
    const uint32_t count = plan_[header_->localExpertCountOffset + expert];
    const uint32_t physicalBase = plan_[header_->localExpertOffset + expert];
    for (uint32_t row = GetBlockIdx(); row < count; row += AivNum()) {
        CopyBytes(in_ + layout_.ownerStageOffset + (prefix + row) * layout_.ownerStageStride,
                  (__gm__ uint8_t *)(recv_ + (physicalBase + row) * info_.h),
                  info_.h * sizeof(T));
    }
    prefix += count;
}
```

逐行要点：

- **输入**只有两个 plan section：`localExpertCountOffset[expert]`（本 rank 第 expert 个本地专家实际收到的行数）与 `localExpertOffset[expert]`（它在 `recv_` 里的物理起点）。两者都是 notify 阶段 8 `ApplyProxyAggregatesToOwner` 写入（第 13 章，已证实）。
- **packed 前缀 vs 物理偏移**（本章最易踩的一处）：`physicalBase` 带 `expertAlignment` 对齐填充（notify L870-873：每个专家的物理偏移按对齐后的行数累加），而 `prefix` 是**纯 count 累加、无填充**的紧凑前缀。也就是说 ownerStage 区是 packed 布局 `row = prefix(expert) + rowInExpert`，`recv_` 是 padded 布局 `row = physicalBase + rowInExpert`。两套行号体系靠 count 一一对应。**为什么 packed**：ownerStage 按跨 server 统一的 `ownerCapacity` 预留容量，紧凑排列才不浪费；而 `recv_` 的对齐填充是给上游专家 GEMM 的对齐友好。
- 行复制按 `GetBlockIdx()` 步进 `AivNum()` 分核，48 核并行；每行 `h*sizeof(T)=14336B`，经 4KB copyUb 分 4 片。
- `prefix` 最终 = 本 rank 的总行数 ownerRows = Σ count（无填充），必须 ≤ `ownerCapacity`（tiling 用 globalCombineRows 校验过容量）。
- AIV0 额外写 `expertBasesUb_[localExperts_] = prefix`（表尾 = 总行数，共 localExperts_+1 = 9 项），并把自己这份前缀表经 MTE3 写到**自己窗口**的 `expertBaseOffset + rankInServer*expertBaseStride` 槽位（15.7 所有人读它）；随后 `InitPartialProgress()` 把 progress_ 区清零（15.8）。

### 15.5.2 FanoutExpertBases（L234-248）

```cpp
for (uint32_t proxy = GetBlockIdx(); proxy < ranksPerServer; proxy += AivNum()) {
    if (proxy == rankInServer) continue;
    const uint32_t rank = server_ * ranksPerServer + proxy;
    CopyBytes(WindowIn(rank) + expertBaseOffset + rankInServer * expertBaseStride, source, bytes);
}
```

- 把**自己的**前缀表拷给本 server 其余 15 个 rank，落到对方窗口的**同一槽位**（`rankInServer * expertBaseStride`——表按"谁的表"索引，不按"放谁家"索引）。结果：每个 rank 的窗口里都有全 16 个 owner 的前缀表，槽位 i = 第 i 个 rankInServer 的表。
- 分核：proxy 维度按 AIV 步进，48 核分摊 15 次拷贝（只有前 15 核干活）。
- **为什么必须扇出**：15.7 的 worker 核要从**任意 owner** 的窗口读行，读之前必须先知道该 owner 的表。本地拷贝（同 server）不走 RDMA，延迟极低。

---

## 15.6 双屏障（L250-280）：全集群备料完成才放行

四个函数都只由 **AIV0** 在 `Process` 里调用（L68-73），其余 47 核在 `SyncAll<true>()` 处等。

1. `PublishOwnerReady`（L250-257）：向本 server 全部 16 个 rank 各发一个 `COMBINE_OWNER_READY`，写到对方窗口 `ownerReadyOffset + rankInServer*64`。**每个 rank 只写自己的槽位**，16 个槽合起来表示 16 家都备好。
2. `WaitOwnerReady`（L259-264）：等齐自己窗口里 16 个槽（`owner*64`，owner=0..15）全部到达本 epoch 的 `COMBINE_OWNER_READY`。
3. `PublishServerReady`（L266-273）：向**每个目标 server 的同号 rank**（`targetServer*rps + rankInServer`）发 `COMBINE_GLOBAL_READY`，写对方 `serverReadyOffset + server_*64`；跨 server 的那个走 WQE staging（staging 槽 = `serverFlagStageOffset + targetServer*64`）。
4. `WaitServerReady`（L275-280）：等齐 `serverNum` 个 server 的 `COMBINE_GLOBAL_READY`。

**为什么是两级屏障**：ownerReady 只保证**本 server** 备料完成；worker 读 owner 行只读本 server 的（15.7 的 `ownerRank/ranksPerServer != server_` 过滤），看似一级就够。但 sender 之后要往**源 rank**（跨 server）的 sourcePartial 写数据并要求对方已就绪可收，且全局进度一致性要求任何 server 不得在别的 server 备料完成前进入回送阶段——否则源侧 `FinalizeOutput` 可能在本 server 还在备料时就开始等一个永远不会按时来的 partial。二级屏障 = "全集群备料完成"的显式同步点。

---

## 15.7 BuildPartialPacket（L282-355）：反向索引→一个加权 partial

这是 combine 的计算核心。输入 `(source, ordinal, base, p)`：source = 源 server 编号，ordinal = 该源 server 的第几个 reverse packet，base = 本 rank 上源 server 前缀（Σ 之前 source 的 reverseCount），p = PlanLayout。输出：在**自己 WindowOut** 的 proxyPartial 区写出一个 fp32 partial（`partialStride` 字节）。

### 15.7.1 读反向索引（L284-293）

```cpp
const uint32_t packetIndex = source * info_.maxBs + ordinal;
auto *members = (__gm__ uint8_t *)(plan_ + p.reverseMember) +
                packetIndex * info_.k * sizeof(ReverseMember);
DataCopyPad(*copyUb_, memberSource, {1U, k*sizeof(ReverseMember), ...});
```

- 反向索引就是 dispatch `PersistReverseBatch` 写的（第 14 章 14.14，已证实）：`reverseMember` 区按 `sourceServer*maxBs + ordinal` 索引，每 packet k 条 `ReverseMember{expertId, expertRow, topkSlot, weightBits}`（4 个 int32，16B），未命中槽位在 dispatch 侧已预填 `INVALID_SLOT=-1`。
- 注意 packetIndex 用的是 `info_.maxBs`（而 PlanLayout 的 section 尺寸按 worldSize*maxBs 预留），与 dispatch 写入侧同一公式。

### 15.7.2 收集本 server 的有效 member（L294-332）

```cpp
__gm__ T *ownerRows[kMaxTopk];
float weights[kMaxTopk];
uint32_t validMembers = 0U;
for (uint32_t slot = 0U; slot < info_.k; ++slot) {
    const int32_t expertId = memberWords.GetValue(slot * ReverseMemberElements());
    if (expertId < 0) continue;                       // 空槽跳过
    const int32_t expertRow = memberWords.GetValue(memberOffset + 1U);
    const int32_t weightBits = memberWords.GetValue(memberOffset + 3U);
    const uint32_t ownerRank = expert / localExperts_;
    const uint32_t localExpert = expert % localExperts_;
    if (ownerRank / info_.ranksPerServer != server_) continue;   // 非本 server 的 owner 跳过
    auto *ownerWindow = (__gm__ uint8_t *)comm_.WindowIn(ownerRank);
    auto *expertBases = (__gm__ uint32_t *)(in_ + expertBaseOffset +
                        (ownerRank % ranksPerServer) * expertBaseStride);
    const uint32_t ownerRow = expertBases[localExpert] + expertRow;
    ownerRows[validMembers] = (__gm__ T *)(ownerWindow + ownerStageOffset + ownerRow*ownerStageStride);
    union { int32_t bits; float value; } weight{}; weight.bits = weightBits;
    weights[validMembers] = weight.value;
    ++validMembers;
}
```

逐字段抠：

- `expertId` 属于哪台 server 判断：`ownerRank = expert / localExperts_`（每 rank 8 个专家），`ownerRank / ranksPerServer` = server 编号。**为什么要跳过非本 server 的 owner**（L311-317 注释，已证实）：WindowIn 是放进 WQE 的远端地址，跨 server 时**不是本地可读地址**；别的 server 的 owner 行存在那台 server 的窗口里，本核读不到。于是**每台 server 的同号 mirror rank 只贡献自己 server 的 owner 行**，各自的 partial 送回源 rank 后由 `FinalizeOutput` 把两份加起来——这就是"每个 token 跨 server 归约"的物理实现。
- `expertRow` 语义（与 13/14 章对齐）：member 在**owner rank 的该专家行块内**的最终行号（notify 阶段 13 由 BaseAck 回传、dispatch 持久化），即 packed 前缀体系。`expertBases[localExpert]` 是该 owner 的前缀表项（15.5 扇出的），二者相加 = ownerStage 里的行号。**为什么是 packed**：ownerStage 就是 packed 布局（15.5.1）。
- `weightBits`：dispatch 从 token record 的 topk 路由尾巴里取出的 float 位模式（`DispatchTopkRouteRecord` 第 2 词），union 位转换回 float。**用位转换而非 Cast**：float 在 GM 里就是 32 位位模式，读成 int32 再位转 float 是零成本等价。
- `ownerRows[]`/`weights[]` 容量 `kMaxTopk=16`：一个 packet 最多 k=8 个有效 member，够用；`validMembers` 紧凑收集，与槽位是否连续无关（`continue` 而不是 `break`，**空洞槽位不会漏数据**）。

### 15.7.3 fp32 加权求和（L333-354）

```cpp
AscendC::Duplicate(*partialUb_, 0.0F, partialStride / sizeof(float));
PipeBarrier<PIPE_V>();
for (uint32_t member = 0U; member < validMembers; ++member) {
    DataCopyPad(*ownerRowUb_, sourceRow, {1U, h*sizeof(T), ...});   // owner 行 -> UB (MTE2)
    SyncFunc<HardEvent::MTE2_V>();
    AscendC::Cast(*weightedUb_, *ownerRowUb_, RoundMode::CAST_NONE, info_.h);   // T -> fp32
    PipeBarrier<PIPE_V>();
    AscendC::Muls(*weightedUb_, *weightedUb_, weights[member], info_.h);        // * w
    PipeBarrier<PIPE_V>();
    AscendC::Add(*partialUb_, *partialUb_, *weightedUb_, info_.h);              // 累加
    PipeBarrier<PIPE_V>();
}
SyncFunc<HardEvent::V_MTE3>();
DataCopyPad(destination, *partialUb_, {1U, partialStride, ...});   // 写回 proxyPartial
SyncFunc<HardEvent::MTE3_S>();
```

- **精度链（已证实）**：owner 行是 T（bf16/fp16），先 `CAST_NONE` 升到 fp32，**全部加权与累加都在 fp32 域**进行，直到 `FinalizeOutput` 最后才 `CAST_RINT` 转回 T。combine 的数学是 `Σ_member w_m · row_m`（member 间）+ `Σ_target partial`（15.11），全程 fp32 累加，只有一次舍入回 bf16——这与 PyTorch 参考实现的精度差距主要来自这一次舍入。
- `ownerRowUb` = `CombineOwnerRowUbBytes(h, 2) = AlignUp(14336) = 14336B`；`partialUb`/`weightedUb` = `CombinePartialUbBytes(h) = AlignUp(28672) = 28672B`（plan.h L645-656，含 static_assert 用例）。
- 结果写到 `outWindow_ + proxyPartialOffset + (base + ordinal)*partialStride`：**proxyPartial 区按"本 rank 收到的全部 reverse packet"紧凑排列**（base 是源 server 维度的前缀），是出站 staging。
- `partialStride`（combine layout）= `AlignUp64(h*sizeof(float)) = 28672`。**注意与 base 窗口布局的 `partialStride=28704` 不同**（后者含 32B `PartialRecordHeader`，dispatch 遗留区按 28704 预留容量）；combine 自己用 28672 的无头裸 fp32 数组，区域整体仍落在 base 预留范围内（15.15 数值验证）。

---

## 15.8 chunk 簿记（L366-455）

combine 的回送按 chunk 推进：`chunkPackets_=4` 个 packet 为一 chunk（满载例），`ChunkCount(count) = 1 + (count-1)/4`。

### 15.8.1 角色（L366-379）

```cpp
WorkerCount()  = AivNum() > serverNum ? AivNum() - serverNum : AivNum();   // 46
IsWorker()     = AivNum() <= serverNum || GetBlockIdx() >= serverNum;      // AIV2..47
WorkerIndex()  = AivNum() > serverNum ? GetBlockIdx() - serverNum : GetBlockIdx();  // 0..45
```

- 48 核 = **2 sender（AIV0/1，各管一个源 server）+ 46 worker（AIV2..47）**。分组模式（15.10.1）：46 个 worker 均分两组，每组 23 人固定服务一个源 server。

### 15.8.2 进度区（L381-430）

```cpp
CompletedChunks(source, worker) = progress_ + (source*WorkerCount() + worker) * 64;
```

- 每 (source, worker) 一个 64B 槽（15.2 的 cache line 隔离），`InitPartialProgress` 在备料阶段由 AIV0 清零（必须在任何 Publish 之前，否则上一轮残留会被误判为已完成）。
- `PublishChunkComplete(source, worker, completed)`：worker 写完自己负责的 packet 后把槽位写成 `completed`（= chunk+1，即"已完成的 chunk 数"）。
- `ChunkComplete(source, completed, workers)`：sender 轮询该 source 全部 `workers` 个槽，**全部 ≥ completed 才放行**。progress 读法与 WaitFlag 相同（cacheReadInvalidate + MTE2）。

### 15.8.3 BuildNextChunkPacket（L437-455）：worker 的单步状态机

```cpp
const uint32_t begin = chunk * chunkPackets_;
const uint32_t end = begin + min(chunkPackets_, count - begin);
if (ordinal < end) { BuildPartialPacket(source, ordinal, base, p); ordinal += workers; }
if (ordinal >= end) {
    PublishChunkComplete(source, worker, chunk + 1U);
    ++chunk;
    if (chunk < ChunkCount(count)) {
        const uint32_t nextBegin = chunk * chunkPackets_;
        ordinal = worker < count - nextBegin ? nextBegin + worker : count;
    }
}
```

- worker 在 chunk 内按 `ordinal = localWorker` 起步、`+= groupSize` 交错领 packet。满载例 groupSize=23 > chunkPackets=4，所以**每个 worker 每 chunk 最多领一个 packet**，localWorker ≥ 4 的 worker 直接跳过构建、立即 publish（`ordinal >= end` 分支），保证进度槽每个 worker 每 chunk 都会+1——`ChunkComplete` 要求全员签到，不做活的也要报到。
- 这是"chunk 内并行构建、chunk 间全员同步点"的结构：sender 要等整 chunk 的 23 个槽都到 chunk+1 才发（15.9）。

---

## 15.9 TrySendPartialChunk（L457-489）：sender 的单步状态机

```cpp
const uint32_t chunks = ChunkCount(count);
if (nextChunk < chunks && !ChunkComplete(source, nextChunk + 1U, workers)) return false;  // 等工人
const uint32_t rank = source * ranksPerServer + rankInServer;     // 源 server 的同号 rank
if (nextChunk < chunks) {
    const uint32_t returnBase = plan_[p.reverseReturnBase + source];
    auto *payload = outWindow_ + proxyPartialOffset + (base + begin)*partialStride;
    auto *destination = WindowIn(rank) + sourcePartialOffset + (returnBase + begin)*partialStride;
    if (!SendPayload(rank, payload, destination, (end - begin)*partialStride)) return false;  // 失败重试
    ++nextChunk;
}
if (nextChunk == chunks) {
    SendFlag(rank, sourceReadyOffset + server_*64, sourceFlagStageOffset + source*64,
             Phase::COMBINE_SOURCE_READY);
    return true;
}
```

- **寻址握手（已证实，本章最关键的一处）**：`returnBase` 读的是**本 rank（proxy 侧）plan 的 `reverseReturnBase[source]`**，它由 dispatch 的 `TryReceiveSource` 从 CountControlMeta 第 0 词抄来；而那个值是**源 rank 的 notify** 在 `PublishCountControls` 里算的 `Σ_{preceding<target} packetCount[preceding]`，同时源 rank 把它存进自己 plan 的 `sourceReturnBase[target]`。两侧数值相同——源侧 `FinalizeOutput` 用 `sourceReturnBase[target] + dispatchOrdinal` 读到的，正是 proxy 侧用 `reverseReturnBase[source] + ordinal` 写进的那一行。与 ingress 偏移同款"notify 分配、CountControl 传递、两侧 plan 各存一份"模式。
- 发送主体 = 本 chunk 的 `(end-begin)` 个连续 partial，一次（或按 1MB 分片）RDMA 写进**源 rank 窗口的 sourcePartial 区**。
- 全部 chunk 发完才发 `COMBINE_SOURCE_READY`（目标槽 = 源 rank 窗口 `sourceReadyOffset + server_*64`，按**发送方 server** 索引槽位）；staging 槽 `sourceFlagStageOffset + source*64` 按**源 server** 索引。两个偏移域不同，别混。

---

## 15.10 两种 pipeline 编排（L491-627）

### 15.10.1 RunGroupedPipeline（L491-528）——满载例走这条

- 前提：`AivNum(48) > serverNum(2)` 且 `workers(46) ≥ serverNum`。
- sender：AIV0/1 各绑定一个 source，`groupSize = 23`（`groupWidth=46/2=23`，`extraWorkers=0`），循环 `TrySendPartialChunk` 直到返回 true。
- worker：`worker = aiv-2 ∈ [0,46)`，按组前缀落在 source 0 组（worker 0..22）或 source 1 组（worker 23..45），`localWorker = worker - groupBegin`。每组内循环 `BuildNextChunkPacket` 直到所有 chunk 完成。
- **静态分组、无负载均衡**：组间互不帮忙。两个 source 的 packet 数相近时（均衡路由）最划算。

### 15.10.2 RunRoundRobinPipeline（L530-601）——核数不足时的回退

- 触发条件：`AivNum ≤ serverNum` 或 `workers < serverNum`（L620-621）。满载 48 核不会走。
- 每个核同时维护每个 source 的 `{buildChunk, buildOrdinal, sendChunk}` 三元组（栈数组，容量 kMaxServers=32），外层循环按 `sendCursor`/`buildCursor` 轮转：sender 部分每轮挑一个 source 推进一步，worker 部分同理；`advanced` 为 false 时 `GetSystemCycle()` 降频。
- `sendChunk[source] = ChunkCount + 1` 作为"该 source 已发完"的哨兵值，`sendRemaining`/`buildRemaining` 归零退出。

### 15.10.3 RunPartialPipeline（L603-627）——入口

```cpp
uint32_t counts[kMaxServers]; uint64_t bases[kMaxServers]; uint64_t base = 0U;
for (source...) { counts[source] = plan_[p.reverseCount + source]; bases[source] = base; base += counts[source]; }
```

- `reverseCount[source]` = 本 rank 从该源 server 收到的 packet 数（dispatch `TryReceiveSource` 写入，第 14 章）。`bases` 是 proxyPartial 区内的源前缀（15.7 的 `base` 参数来源）。

---

## 15.11 归约：WaitSourcePartials + FinalizeOutput

### 15.11.1 WaitSourcePartials（L629-634）

等自己窗口里 `sourceReadyOffset + target*64` 全部到达 `COMBINE_SOURCE_READY`（target = 0..serverNum-1），按 AIV 步进分摊。**此刻本 rank 的 sourcePartial 区已收齐所有 server 回来的 partial。**

### 15.11.2 FinalizeOutput（L636-674）

```cpp
for (uint32_t token = GetBlockIdx(); token < info_.bs; token += AivNum()) {
    Duplicate(*partialUb_, 0.0F, ...);
    for (uint32_t target = 0U; target < serverNum; ++target) {
        const int32_t slot = plan_[header_->packetSlotOffset + token*serverNum + target];
        if (slot < 0) continue;                                // 该 token 未发往此 server
        const auto *packet = SourcePacketDesc(plan + packetDescOffset) + target*maxBs + slot;
        const uint32_t base = plan_[p.sourceReturnBase + target];
        auto *partial = in_ + sourcePartialOffset + (base + packet->dispatchOrdinal)*partialStride;
        DataCopyPad(*weightedUb_, source, {1U, h*sizeof(float), ...});
        SyncFunc<HardEvent::MTE2_V>();
        AscendC::Add(*partialUb_, *partialUb_, *weightedUb_, info_.h);
        PipeBarrier<PIPE_V>();
        SyncFunc<HardEvent::V_MTE2>();
    }
    AscendC::Cast(*ownerRowUb_, *partialUb_, RoundMode::CAST_RINT, info_.h);   // fp32 -> T
    DataCopyPad(out_ + token*h, ownerRowUb, {1U, h*sizeof(T), ...});
    SyncFunc<HardEvent::MTE3_S>();
}
```

逐行抠：

- `packetSlot[token*serverNum + target]`：notify 阶段 3 写入（第 13 章），`INVALID_SLOT` 表示该 token 没有任何 member 发往 target server——跳过。**这就是"每个 token 只归约它真正用过的 server"的实现**。
- `packet->dispatchOrdinal`：该 token 是发往 target 的第几个 packet（notify 阶段 4 `ReduceLocalCounts` 由 packetPrefix 回填，第 13 章 L556-557）。地址 = `sourceReturnBase[target] + dispatchOrdinal`——与 15.9 的写入侧逐字对齐（那里 `begin/ordinal` 就是同一 ordinal）。
- fp32 累加跨 target；`SyncFunc<V_MTE2>` 保证下一次 MTE2 读 partial 时上一次 Add 已写完（同 UB 复用的 WAR 依赖）。
- `CAST_RINT`：fp32→bf16 的最近舍入（round-to-nearest-even）。**这是整条 combine 链唯一一次精度舍入**；`ownerRowUb` 此时复用为"输出行"暂存（15.7 用它读 owner 行，此时 pipeline 已结束，复用安全）。
- 输出 `out_[token]` = 源 token 的最终 MoE 输出。

**topk 权重去哪了**：`recvTopkWeights_` 不是 combine 写的——dispatch 的 `CopyPacketTopkRouteToRows` 已把权重写进 owner 侧（第 14 章）；combine 只需 `weightBits` 做加权，源侧的 topk 元数据本来就是源 rank 自己的输入，无需回送。

### 15.12 释放三件套（L676-701）

1. `PublishSourceConsumed`：向每个 target server 的同号 rank 发 `COMBINE_SOURCE_CONSUMED`（槽 = `sourceConsumedOffset + server_*64`，staging = `consumedFlagStageOffset + target*64`）——**我已读完你送来的 partial，你的 proxyPartial/sourcePartial 区可复用**。
2. `PublishOwnerConsumed`（L357-364，在 `RunPartialPipeline` 之后由 AIV0 发）：向本 server 全部 16 rank 发 `COMBINE_OWNER_CONSUMED`——**本 server 各 proxy 已读完你的 ownerStage，你的备料区可复用**。注意它在 WaitSourcePartials 之前发布：proxy 读完 ownerStage 的时刻就是 partial 全部构建完的时刻，无需等源侧消费。
3. `WaitConsumed`：等齐 16 个 `COMBINE_OWNER_CONSUMED` + serverNum 个 `COMBINE_SOURCE_CONSUMED`，按 AIV 步进分摊。
4. `DrainOutbound`：对每个 server 的同号 rank `comm_.Drain(rank, kCrossPostTimeoutCycles)`，排空 SQ——**kernel 退出前必须确认所有 WQE 已完结**，否则下一次调用可能读到本轮的 window 残留。

---

## 15.13 全局入口（L728-784）与 UB 预算

```cpp
REGISTER_TILING_DEFAULT(...);
TPipe pipe;
if (TILING_KEY_IS(13000)) {                       // 与 tiling 的 SetTilingKey(13000U) 配对
#if (ORIG_DTYPE_RECV_X == DT_BF16 || DT_FLOAT16)
    GET_TILING_DATA_WITH_STRUCT(CamMoeCombineNormalLayeredTilingData, data, tiling);
    TBuf rdmaUb;      pipe.InitBuffer(rdmaUb, 64U);
    TBuf copyUb;      pipe.InitBuffer(copyUb, CombineExpertBasesUbBytes(localExperts) + kCopyTileBytes);  // 64+4096
    TBuf progressUb;  pipe.InitBuffer(progressUb, serverNum * workers * kProgressStride);                 // 5888
    TBuf partialUb;   pipe.InitBuffer(partialUb, CombinePartialUbBytes(h));                               // 28672
    TBuf weightedUb;  pipe.InitBuffer(weightedUb, CombinePartialUbBytes(h));                              // 28672
    TBuf ownerRowUb;  pipe.InitBuffer(ownerRowUb, CombineOwnerRowUbBytes(h, sizeof(DTYPE_RECV_X)));       // 14336
```

- `rdmaUb` 布局与 dispatch/notify 完全一致：`doorbell @0`，`head @32`——L763-765 注释再次说明 head 不能和 doorbell 挤在同一个 32B 块里（UB→GM 写回需 32B 对齐，否则 507035）。
- `copyUb` 一分为二：`expertBasesTensor = copyUb.GetWithOffset<uint32_t>(localExperts+1, 0)`（前缀表放偏移 0，9 个 uint32 占 36B，分配 64B），`copyTensor = copyUb.GetWithOffset<uint8_t>(kCopyTileBytes, expertBasesUbBytes)`（通用 4KB 搬运区从偏移 64 起）。**两块互不重叠**。
- 满载例 UB 合计：64 + 4160 + 5888 + 28672 + 28672 + 14336 = **81,792B ≈ 79.9KB**，无 hcommUb（A3 无 HCOMM）。这在 AIV UB 预算内（推断：A3 UB 每核约 192KB 量级）。
- `data.ownerCapacity`/`data.chunkPackets` 由 tiling 传入（15.3.2）。
- dtype 守卫：`ORIG_DTYPE_RECV_X ∈ {bf16, fp16}` 才编译本体，与 op_host 的 dtype 校验一致。

---

## 15.14 满载工作例数值（serverNum=2, rps=16, worldSize=32, localExperts=8, h=7168, eb=2, maxBs=64）

### 15.14.1 CombineWindowLayout（15.3.2 公式逐项代入）

`ownerCapacity` = notify 写进 plan 头的 `globalCombineRows`，**取值依赖路由分布**；均衡合成负载下每 rank ≈ 1024 行（推断：4096 token × k=8 / 256 专家 = 128 行/专家 × 8 专家 = 1024）。以下以 **OC=1024 为例**（代入公式可换任意值）：

| 字段 | 公式 | 值 |
| --- | --- | --- |
| `ownerStageStride` | AlignUp64(7168×2) | 14336 |
| `ownerStageOffset` | = base.partialOffset | 4,053,888 |
| `expertBaseOffset` | AlignUp64(4,053,888 + 1024×14336) | 18,733,952 |
| `expertBaseStride` | AlignUp64((8+1)×4) | 64 |
| `expertBaseBytes` | 16×64 | 1024 |
| `partialStride` | AlignUp64(7168×4) | 28672 |
| `proxyPartialOffset` | AlignUp64(18,733,952 + 1024) | 18,734,976 |
| `partialBytes` | 2×64×28672 | 3,670,016 |
| `sourcePartialOffset` | 18,734,976 + 3,670,016 | 22,404,992 |
| `ownerReadyOffset` | 22,404,992 + 3,670,016 | 26,075,008 |
| `ownerConsumedOffset` | + 16×64 | 26,076,032 |
| `serverReadyOffset` | + 16×64 | 26,077,056 |
| `sourceReadyOffset` | + 2×64 | 26,077,184 |
| `sourceConsumedOffset` | + 2×64 | 26,077,312 |
| `serverFlagStageOffset` | + 2×64 | 26,077,440 |
| `sourceFlagStageOffset` | + 2×64 | 26,077,568 |
| `consumedFlagStageOffset` | + 2×64 | 26,077,696 |
| `requiredBytes` | + 2×64 | 26,077,824 |

- ownerStage 区容量 = 1024×14336 = 14,680,064B（每个 owner 的窗口里都有自己 16 家的备料空间？**不是**——每 rank 只在自己的窗口备自己的料，`ownerCapacity` 是统一容量上限，不是各家之和）。
- `requiredBytes ≈ 26MB`，远小于 dispatch 窗口的 `requiredBytes ≈ 2,002,779,776`（第 08 章）：combine 复用 dispatch 已释放的 partial 区，且 partial 区只按 (serverNum, maxBs) 预留而非 dispatch 的 (rps², serverNum², slots)。tiling 侧校验 `combineWindow.requiredBytes ≤ totalWinSize` 且 `requiredBytes ≥ window.partialOffset`（第 12 章）。

### 15.14.2 派生量

| 量 | 值 | 来源 |
| --- | --- | --- |
| `chunkPackets_` | 4 | tiling：`max(1, min(maxBs, 131072/partialStride))`，131072/28672=4.57→4（PARTIAL_CHUNK_BYTES=128KB 单 chunk 目标字节） |
| `ChunkCount(64)` | 16 | 1 + (64-1)/4 |
| `WorkerCount` | 46 | 48-2 |
| 分组 | 2 sender + 2×23 worker | 15.10.1 |
| `progressBytes` | 5888 | 2×46×64 |
| 单 chunk 发送字节 | ≤ 114,688 | 4×28672 |
| `sourceReadyOffset + server_*64` 槽位 | 26,077,184 + {0,64} | 两个源 server 各占一槽 |

---

## 15.15 已证实 / 推断 / 遗留

### 已证实（源码直接可见）

1. 五段流水与角色划分（Process/RunPartialPipeline）；2 sender + 46 worker、两组 23 人（48 核、2 server 时）。
2. ownerStage packed 前缀体系与 `recv_` padded 物理体系并存；expertBases 扇出到全部本地 rank。
3. `reverseCount`/`reverseReturnBase`/`reversePacket`/`reverseMember` 由 dispatch 写入（TryReceiveSource/PersistReverseBatch），combine 只读。
4. 回程寻址握手：`reverseReturnBase[source]`(proxy 侧) ≡ `sourceReturnBase[target]`(源侧)，由 notify CountControl 分发。
5. fp32 域加权累加，`CAST_RINT` 单次舍入回 T；`weightBits` 位转换。
6. 非本 server owner 的 member 被跳过（WindowIn 跨 server 不可本地读），两 partial 在源侧相加。
7. chunk 进度簿记 64B 隔离；SendPayload 失败保持 nextChunk 重试；SOURCE_READY 只在全部 chunk 发完后置位。
8. epoch 取自 `info_.epoch`（tiling attr invocation_id），notify 同值、dispatch 从 plan 头取同值。
9. combine 布局 `partialStride=28672`（无头）与 base 布局 `partialStride=28704`（含 32B 头）不同，combine 区域叠在 dispatch partial 区之上（plan.h 注释）。

### 推断（已标注）

1. OC=1024 的取值：均衡合成负载下的期望值，实际由路由决定；公式已给出，任意值可代入重算。
2. UB 预算 81,792B 在 A3 每核 UB 容量内（依据 A3 通用规格估算，未在本仓库直接取证）。
3. `SendPayload` 的 1MB 分片动机（WQE 长度/SQ credit 折中）为推断，源码只给了"同 dispatch SendMetadata"的注释。

### 遗留

1. `recvTopkWeights_` 的回送路径：本章确认 combine 不写它，源 rank 若需要回程后的权重只能靠自己原有的 `topkWeights` 输入——测试如何校验见第 16 章。
2. `RunRoundRobinPipeline` 在本测试配置下不会触发（48 > 2 且 46 ≥ 2），其正确性只有小核数配置覆盖。

---

## 下一章预告

第 16 章把 08-15 章散落的全部常量汇总成一张总表，给出 `requiredBytes` 的完整端到端推导、测试脚本（`test_internode_a3.py`/`run_a3_layered.sh`/`rebuild_deepep.sh`）逐段讲解与验收判据。
