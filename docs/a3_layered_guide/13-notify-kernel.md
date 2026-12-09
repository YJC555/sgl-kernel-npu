# 13 · Notify Kernel：notify_dispatch_normal_layered.cpp 逐行讲解

> 本章对象：notify 算子的 device 侧（AIV kernel）完整实现。
> 对应源码（本仓库，路径以 `d:\trae_codes\1204\sgl-kernel-npu\` 为根）：
>
> - `csrc\deepep\ops\op_kernel\notify_dispatch_normal_layered.cpp`（1267 行，下称 notify kernel）
> - 公共通信适配：`csrc\deepep\ops\op_kernel\cam_moe_layered_comm.h`（下称 comm.h）
> - 公共布局/plan 数学：`csrc\deepep\ops\common\include\cam_moe_layered_plan.h`（下称 plan.h）
> - Host 侧 tiling：`csrc\deepep\ops\op_host\notify_dispatch_normal_layered_tiling.cc`（12 章对象）
>
> 前置阅读：第 08 章（窗口模型，本文件所有 window 偏移都来自 `MakeWindowLayout`）、第 09 章（plan ABI，本文件在 plan 的各 section 里写数据）、第 12 章（tiling，本文件的 `info_`（`CamMoeLayeredInfo`）全部字段由 tiling data 填充）。
>
> 本章假定你已经知道"窗口是什么、plan 是什么、tiling 给了哪些参数"，只回答一个问题：**notify kernel 从读 topk_idx 到把 plan 回填成 dispatch/combine 可用的完整路由计划，每一行代码在做什么、为什么这样做、数据从哪来、写到哪去。**

---

## 13.0 一句话总览

notify kernel 是一个**AIV-only 的 14 阶段软件流水**（每阶段之间用 `StageBoundary` 做全核同步）。它读入本次调用每个 token 的 topk 专家选择，在本 server 内部并行构建本地路由表，再把各 AIV 的私有计数归约成全局计数，通过 HCCL 窗口把计数与行基（row base）信息在两台 server 之间来回搬运两次（一次"发送计数"、一次"回收行号"），最终把 plan 填成三个部分：

1. **路由元数据**（packetDesc / memberDesc / packetSlot / 各计数 section）——dispatch kernel 据此把 token 送往目标 server；
2. **发送/接收字节规划**（outbound / sendIngress / recvIngress / sourceReturnBase）——dispatch kernel 据此在 payload 区里定位数据；
3. **专家行基**（localExpertOffset / localExpertCount / memberDesc.expertRow / globalCombineRows）——dispatch 写回、combine 读取。

一句话：**notify 是"发车前把所有路由路线和行李舱位算好并刻进 plan"的那个角色。**

---

## 13.1 文件总览与 14 阶段流水

### 13.1.1 文件骨架

| 行号 | 内容 |
| --- | --- |
| L1 | `#if DEEPEP_CANN_VERSION_NUM >= DEEPEP_LAYERED_MIN_CANN_VERSION`：版本守卫，CANN 版本不够则整个文件编译为空（与 op_host 的注册守卫一致） |
| L3-9 | 头文件：`kernel_operator.h`（AscendC 算子 API）、tiling 结构体、plan.h、comm.h |
| L11-62 | 匿名命名空间：常量（13.2）、`static_assert`、调试日志宏（`DEEPEP_LAYERED_DEBUG_LOG` / `LAYERED_LOG`） |
| L64-1184 | `class NotifyDispatchNormalLayered`：`Init` / `Process` / 各阶段私有方法 / 成员变量 |
| L1187-1265 | 全局入口 `notify_dispatch_normal_layered`（extern "C"，13.19） |
| L1267 | `#endif` |

### 13.1.2 14 阶段流水表（`Process()`，L136-165）

每一阶段之间是 `StageBoundary(stage)`：本核先 2 次 `PipeBarrier<PIPE_ALL>()`（把本核所有流水线排空），再 `SyncAll<true>()`（48 个 AIV 全部汇合）。**这是正确性的硬前提**：下一阶段要读的 GM 数据可能刚被别的核写，不收敛就读写竞争。

| 阶段 | 函数（行号） | 做什么 | 谁在写 plan/窗口 |
| --- | --- | --- | --- |
| 1 | `Cleanup()`（L262） | 清零 plan 普通元数据 + 各 AIV 私有计数片；packetSlot 填 `INVALID_SLOT` | 本核自己的 workspace 计数片 |
| 2 | `InitPlanHeader()`（L363） | 只 AIV0：写 plan 头 128B + `total_=0` | plan 头 |
| 3 | `BuildLocalRoutePlanParallel()`（L407） | 按 topk_idx 构建本地路由：每 token 每目标 server 一条 packet 描述，每 (token,k) 一条 member 描述 | plan 的 packetDesc/memberDesc/packetSlot + 本核计数片 |
| 4 | `ReduceLocalCounts()`（L489） | 48 个 AIV 的计数片归约成全局计数，写 plan 的 packetCount/dispatchMemberCount/expertCount；给 desc/member 补全局偏移 | plan 计数区 + 各 desc |
| 5 | `PlanOutboundPayloads()`（L579） | 只 AIV0：为每目标 server 算 outbound 字节偏移/长度（`DispatchBatchPayloadBytes`） | plan 的 outboundBase/outboundBytes/outboundTotalBytes |
| 6 | `PublishCountControls()`（L675） | 把本 rank 的计数消息（CountControl）发给目标 server 的同号卡 proxy | 对方 server 同号卡窗口的 control lane + flag |
| 7 | `AggregateServerCounts()`（L758） | 本 rank 作 proxy：收齐各 server 同号卡发来的计数，按 owner 聚合进自己的窗口 | 本窗口 aggregate stage + 各 owner 窗口 |
| 8 | `ApplyProxyAggregatesToOwner()`（L833） | 本 rank 作 owner：收齐所有 proxy 的聚合，算每个本地专家的行基，写 plan 与 BaseAckStage | plan 的 localExpertOffset/localExpertCount + recv_ + 自己窗口 stage |
| 9 | `FanoutBaseAckSlicesToProxies()`（L889） | 把 BaseAckStage 的切片分发给本 server 内各 proxy 的窗口 | 各 proxy 窗口的 fanout 区 + flag |
| 10 | `WaitAllBaseAckSlices()`（L913） | 等本 server 内所有 owner 的 fanout 切片到齐 | — |
| 11 | `AssembleBaseAcksAtProxies()`（L926） | 作 proxy：把各 owner 的切片组装成一条完整的 BaseAck lane（控制元数据 + 专家行基矩阵） | 自己窗口的 ack lane + plan 的 recvIngressBase/recvIngressBytes |
| 12 | `PublishBaseAcksFromProxies()`（L1007） | 把 BaseAck lane RDMA 发回源 server 的源 rank | 对方窗口 ack lane + flag |
| 13 | `ApplyAllReturnedRowBases()`（L1051） | 等所有目标 server 的 CONTROL_BASE_READY，回填每个 member 的最终行号；算 total_ 与 globalCombineRows | plan 的 memberDesc.expertRow、sendIngress、total_、header |
| 14 | — | 整个接收计划已完成（收尾同步） | — |

**为什么是"发送计数 + 回收行号"两次跨 server？** 因为 A3 分层路由的 payload 是"紧凑排布"的（见 11 章 dispatch 的 partial 写入），源 rank 不知道目标 server 上各专家会收多少行，必须先发计数、让对方算出偏移（outbound→ingress），再回传偏移让源 rank 把行号填进 memberDesc。这样 dispatch kernel 无需任何额外同步即可直接搬运。

---

## 13.2 常量与宏逐条（L14-62）

### 13.2.1 常量

```cpp
#ifdef __DAV_C310__
constexpr uint32_t kHcommUbBytes = HCOMM_UB_BUF_SIZE;
#else
constexpr uint32_t kHcommUbBytes = 0U;
#endif

constexpr uint32_t kInitTileBytes = 60U * 1024U;              // 61440
constexpr uint32_t kInitTileElements = kInitTileBytes / sizeof(int32_t);   // 15360
constexpr uint32_t kReduceTileBytes = 60U * 1024U;            // 61440
constexpr uint32_t kReduceTileElements = kReduceTileBytes / sizeof(int32_t); // 15360
constexpr uint32_t kAggregateCopyTileBytes = 60U * 1024U;     // 61440
constexpr uint32_t kSharedWorkUbBytes = 2U * kReduceTileBytes; // 122880 = 120KB
constexpr uint32_t kMaxPrefixExperts = 1024U;
constexpr uint32_t kMaxPrefixServers = 32U;
constexpr uint32_t kExpertPrefixBytes = kMaxPrefixExperts * sizeof(int32_t); // 4096
constexpr uint32_t kServerPrefixBytes = kMaxPrefixServers * sizeof(int32_t); // 128
constexpr uint32_t kDataCopyThreshold = 128U;
constexpr uint32_t kMaxRowsScratchStride = CACHE_LINE_ISOLATION_BYTES / sizeof(int32_t); // 32
constexpr uint32_t kUbCopyAlignmentElements = 32U / sizeof(int32_t); // 8
constexpr uint32_t kDrainAivCount = 16U;
```

逐条解释"为什么是这些值"：

| 常量 | 值 | 为什么 |
| --- | --- | --- |
| `kHcommUbBytes` | A3=0，A5=`HCOMM_UB_BUF_SIZE` | A5 才有 hcomm（通信 AIV 引擎），A3 没有，直接 0（与 tiling 的 `HCOMM_UB_BYTES` 一致，已证实） |
| `kInitTileBytes` | 60KB | 零填充/拷贝一次搬的最大字节数 = **UB 半区 60KB**（共享 UB 120KB = 2×60KB）。选 60KB 是 A3 UB 容量预算的一半，留出另一半给归约累加器 |
| `kInitTileElements` | 15360 | 60KB ÷ 4B = 15360 个 int32 |
| `kReduceTileBytes` | 60KB | 归约分片大小，与 `kInitTileBytes` 一致，便于共用 UB 地址 |
| `kAggregateCopyTileBytes` | 60KB | 窗口 GM→UB→GM 搬运的单片大小（`CopyWindowBytes` 用） |
| `kSharedWorkUbBytes` | 120KB | 共享工作 UB 总预算 = 2×60KB。tiling 侧 `SHARED_WORK_UB_BYTES=120KB`，两处一致（已证实） |
| `kMaxPrefixExperts` | 1024 | 前缀表最多容纳 1024 个专家 = `MAX_PREFIX_EXPERTS`（12 章），即专家数上限 |
| `kMaxPrefixServers` | 32 | 前缀表最多容纳 32 个 server = `MAX_SERVERS`（12 章） |
| `kExpertPrefixBytes` | 4096 | 1024 专家 × 4B |
| `kServerPrefixBytes` | 128 | 32 server × 4B |
| `kDataCopyThreshold` | 128 | 归约元素数阈值：<128 个元素时不做 UB 分片流水，直接标量 GM 累加。128 对应 cache line 隔离粒度（128B/4B=32 元素）的 4 倍——比一个小分片（32 元素）大，保证进入分片路径时每片至少能填满几个 cache line，减少 DataCopyPad 开销 |
| `kMaxRowsScratchStride` | 32 | = `CACHE_LINE_ISOLATION_BYTES(128)/4`。每个 AIV 的 MaxRowsScratch 槽占 128B（一个隔离粒度），避免相邻 AIV 的写入互相踩 cache line |
| `kUbCopyAlignmentElements` | 8 | 32B ÷ 4B。UB 描述区对齐到 32B 块（DataCopyPad 的 32B 对齐要求） |
| `kDrainAivCount` | 16 | DrainPoint 只在前 16 个 AIV 上生效。原因见 L33-37 注释：这些 DrainPoint 曾是打印日志的位置，只有前 16 个 AIV 打印过，保留这些核的管线顺序即可（已证实） |

### 13.2.2 五个 static_assert（L39-44）

```cpp
static_assert(kInitTileBytes <= kReduceTileBytes);
static_assert(kAggregateCopyTileBytes <= kReduceTileBytes);
static_assert(kReduceTileBytes % 32U == 0U);
static_assert(kExpertPrefixBytes + 2U * kServerPrefixBytes <= kReduceTileBytes);
static_assert(CACHE_LINE_ISOLATION_BYTES % AscendC::CACHE_LINE_SIZE == 0U,
              "Aggregate owner slices must isolate Ascend C cache lines");
```

| 断言 | 防止什么 | 数值代入（A3） |
| --- | --- | --- |
| 1 | `initUb_` 与 `reduceSrcUb_` 在 UB 中重叠（都从偏移 0 开始），若 init 瓦片大于 reduce 瓦片则归约会把 init 数据踩坏 | 61440 ≤ 61440 ✓ |
| 2 | `aggregateCopyUb_` 与 `initUb_`/`reduceSrcUb_` 也在偏移 0 重叠，瓦片必须 ≤ reduce 瓦片 | 61440 ≤ 61440 ✓ |
| 3 | DataCopyPad 需要 32B 对齐的搬运尺寸 | 61440 % 32 = 0 ✓ |
| 4 | expert 前缀表 + 两个 server 前缀表必须塞进 60KB 半区（`expertPrefixTensor` 在 60KB 处，`packetPrefix`/`memberPrefix` 在 60KB+4KB 处） | 4096 + 2×128 = 4352 ≤ 61440 ✓ |
| 5 | 窗口的 owner 聚合切片按 128B 隔离粒度切分，必须是设备 cache line 的整数倍，否则相邻切片共享 cache line 互相污染 | 128 % CACHE_LINE_SIZE = 0 ✓ |

### 13.2.3 调试日志宏（L46-62）

```cpp
#ifndef DEEPEP_LAYERED_DEBUG_LOG
#define DEEPEP_LAYERED_DEBUG_LOG 1
#endif

#if DEEPEP_LAYERED_DEBUG_LOG
#define LAYERED_LOG(...) printf(__VA_ARGS__)
#else
#define LAYERED_LOG(...) \
    do {                 \
    } while (0)
#endif
```

- 默认开启打印；编译时 `-DDEEPEP_LAYERED_DEBUG_LOG=0` 可关闭。
- 注释（L46-49）说明设计：kernel 是 AIV-only，每阶段之间都有全核同步，所以**每阶段只从 AIV0 打印一个标记**就足以定位崩溃/挂死阶段——最后一个打出的标记就是出错的阶段。
- 本文件里 `LAYERED_LOG` 本身几乎不被调用（旧版打印已被移除），但宏保留；`DrainPoint` 里的两个 `PipeBarrier<PIPE_ALL>` 是这些旧打印留下的"功能化顺序"。

---

## 13.3 Init（L94-134）：指针绑定与本地派生量

### 13.3.1 指针绑定（L102-116）

```cpp
topk_ = (__gm__ int32_t *)topkIdx;
plan_ = (__gm__ int32_t *)layeredPlan;
recv_ = (__gm__ int32_t *)recvTokensPerExpert;
total_ = (__gm__ int32_t *)expertTotalCount;
workspace_ = (__gm__ int32_t *)workspace;
info_ = info;
doorbell_ = &doorbell;
head_ = &head;
initUb_ = &initUb;
reduceSrcUb_ = &reduceSrcUb;
reduceAccUb_ = &reduceAccUb;
aggregateCopyUb_ = &aggregateCopyUb;
packetPrefixUb_ = &packetPrefixUb;
memberPrefixUb_ = &memberPrefixUb;
expertPrefixUb_ = &expertPrefixUb;
```

- 5 个 GM 指针对应入口签名：`topk_idx`（输入）、`layeredPlan`、`recvTokensPerExpert`、`expertTotalCount`（输出）、`workspace`（临时计数区）。
- **注意**：`Init` 的参数顺序是 `(roceContext, topkIdx, layeredPlan, recvTokensPerExpert, expertTotalCount, workspace, ...)`，而入口签名的输出顺序是 `recvTokensPerExpert, layeredPlan`（见 L1187-1194 注释，13.19 详述）——`Init` 内部按名字绑定，顺序错位只影响入口调用处，且入口处已按 op prototype 顺序传参。
- 8 个 UB LocalTensor 指针保存为成员（`doorbell_` 等），因为后续大量成员函数要访问它们。

### 13.3.2 派生量（L117-133）

```cpp
DrainPoint(101U, info.epRankId);
localExperts_ = info_.moeExpertNum / info_.epWorldSize;      // 256 / 32 = 8
expertsPerServer_ = info_.moeExpertNum / info_.serverNum;    // 256 / 2 = 128
sourceServer_ = info_.epRankId / info_.ranksPerServer;       // 0 或 1
comm_.Init(info_.epRankId, roceContext, hcommUb, info_.isHybridDeployment != 0U);
DrainPoint(102U, info.epRankId);
layout_ = CamMoeLayered::MakeWindowLayout(
    info_.moeExpertNum, info_.epWorldSize, info_.ranksPerServer, info_.serverNum, info_.physicalRounds,
    info_.slotsPerServer, info_.recordStride, info_.partialStride, info_.k, info_.isHybridDeployment != 0U);
countSlice_ = info_.physicalRounds * info_.serverNum * expertsPerServer_;   // 1*2*128 = 256
packetSlice_ = info_.physicalRounds * info_.serverNum;                      // 1*2 = 2
countSlicePadded_ = AlignWorkspaceElements(countSlice_);                    // 256
packetSlicePadded_ = AlignWorkspaceElements(packetSlice_);                  // 32
memberCountSlicePadded_ = packetSlicePadded_;                               // 32
DrainPoint(103U, info.epRankId);
```

| 量 | 公式 | 代入 | 含义 |
| --- | --- | --- | --- |
| `localExperts_` | `moeExpertNum/epWorldSize` | 8 | 本 rank 拥有的本地专家数（08/09 章恒等式，整除性由 tiling 校验保证） |
| `expertsPerServer_` | `moeExpertNum/serverNum` | 128 | 每个 server 的专家数 |
| `sourceServer_` | `epRankId/ranksPerServer` | 0 或 1 | 本 rank 所在 server 编号 |
| `layout_` | `MakeWindowLayout(...)` | 见 08 章 | 窗口布局（含所有 stride/offset），全部 Offset 函数都要用它 |
| `countSlice_` | `physicalRounds·serverNum·expertsPerServer` | 1·2·128=256 | 本 AIV 私有计数片大小（按专家 × server 矩阵） |
| `packetSlice_` | `physicalRounds·serverNum` | 2 | 本 AIV 私有 packet 计数片大小（按 server） |
| `countSlicePadded_` | 对齐到 128B | 256 | 256 本身已是 32 元素整数倍 |
| `packetSlicePadded_` | 对齐到 128B | 32 | 2 对齐到 32（128B） |
| `memberCountSlicePadded_` | = packetSlicePadded_ | 32 | member 计数片与 packet 计数片同宽 |

**为什么三个切片都要 padded 对齐到 128B？** 因为 48 个 AIV 各自独立写自己的计数片，若两个相邻 AIV 的切片共享同一 cache line，DMA 写回与另一核的读会互相污染（cache line 撕裂）。对齐到 `CACHE_LINE_ISOLATION_BYTES`（128B）保证每核一片独占。

**`comm_.Init` 干了什么？** 这是 comm.h 的 `CommAdapter::Init(rankId, roceContext, hcommUb, isHybridDeployment)`：A3 路径下 `context_=(__gm__ HcclOpParam*)GetHcclContext<HCCL_GROUP_ID_0>()`、`rdmaInfo_=context_->aiRMAInfo`（已证实，10 章详述）。注释 L122-123 明确指出 A3 依赖这个绑定来的 AI-RMA 上下文。

---

## 13.4 工作区切片公式（L168-196）

```cpp
__aicore__ inline uint64_t CountSlice(uint32_t aiv) const
{
    return (uint64_t)aiv * countSlicePadded_;
}

__aicore__ inline uint64_t PacketSlice(uint32_t aiv) const
{
    return (uint64_t)info_.aivNum * countSlicePadded_ + (uint64_t)aiv * packetSlicePadded_;
}

__aicore__ inline uint64_t MemberCountSlice(uint32_t aiv) const
{
    return (uint64_t)info_.aivNum * countSlicePadded_ + (uint64_t)info_.aivNum * packetSlicePadded_ +
           (uint64_t)aiv * memberCountSlicePadded_;
}

__aicore__ inline uint64_t MaxRowsScratch(uint32_t aiv) const
{
    const uint32_t aivNum = info_.aivNum == 0U ? 1U : info_.aivNum;
    const uint64_t counters =
        static_cast<uint64_t>(aivNum) * (countSlicePadded_ + packetSlicePadded_ + memberCountSlicePadded_);
    return counters + static_cast<uint64_t>(aiv) * kMaxRowsScratchStride;
}

__aicore__ inline uint32_t AlignWorkspaceElements(uint32_t elements) const
{
    constexpr uint32_t elementsPerBlock = CACHE_LINE_ISOLATION_BYTES / sizeof(int32_t);
    return (elements + elementsPerBlock - 1U) / elementsPerBlock * elementsPerBlock;
}
```

### 13.4.1 布局：四个区顺序排布

workspace 的 int32 元素布局（每个 AIV 一片）：

```
区 1（count）      : AIV0[countSlicePadded_] | AIV1[...] | ... | AIV47[...]
区 2（packet）     : 接在区 1 之后，48 × packetSlicePadded_
区 3（memberCount）: 接在区 2 之后，48 × memberCountSlicePadded_
区 4（MaxRows）    : 接在区 3 之后，48 × kMaxRowsScratchStride(32)
```

- `CountSlice(aiv) = aiv·countSlicePadded_`
- `PacketSlice(aiv) = 48·countSlicePadded_ + aiv·packetSlicePadded_`
- `MemberCountSlice(aiv) = 48·countSlicePadded_ + 48·packetSlicePadded_ + aiv·memberCountSlicePadded_`
- `MaxRowsScratch(aiv) = 48·(countSlicePadded_+packetSlicePadded_+memberCountSlicePadded_) + aiv·32`

**为什么分四区而不是每核一个连续块？** 归约（ReduceLocalCounts）需要对**同一逻辑槽的 48 个 AIV 值求和**（`srcOffset+i + p·sourceStride`，p 遍历 AIV）。把 48 个 AIV 的相同槽位排成 stride 相同的列，归约就是"按 stride 步进扫描列"；而 MaxRowsScratch 是**每核独立只写自己的**（13.18 的 localMaxRows），放最前面会破坏列排布，放最后单独按 32 元素 stride 排布。

### 13.4.2 数值（bs=64 工作例）

| 切片 | 未对齐 | padded | 48 AIV 总元素 | 总字节 |
| --- | --- | --- | --- | --- |
| countSlice | 256 | 256 | 12288 | 49152 |
| packetSlice | 2 | 32 | 1536 | 6144 |
| memberCountSlice | 2（=packetSlice） | 32 | 1536 | 6144 |
| 前三区合计 | — | — | 15360 | 61440 |
| MaxRowsScratch | 32×48=1536 | — | 1536 | 6144 |

**workspace 计数器区总字节 = 61440 + 6144 = 67584 B**，与 12 章 tiling 的 `counterBytes=67584` 完全一致（已证实）。这解释了 tiling 里 `SYSTEM_NEED_WORKSPACE + AlignUp64(counterBytes)` 的 counterBytes 构成。

**`aivNum` 为什么用 `info_.aivNum == 0U ? 1U : info_.aivNum`？** 防御 tiling data 未正确填充时 aivNum=0 导致除零/空循环。tiling 正常值为 `GetCoreNumAiv()`=48（12 章已证实）。

### 13.4.3 `AlignWorkspaceElements`：按 128B（32 元素）向上对齐

```cpp
return (elements + 32 - 1U) / 32U * 32U;   // 等价展开
```

- `elementsPerBlock = 128B/4B = 32`。
- 代入：`AlignWorkspaceElements(256)=256`、`AlignWorkspaceElements(2)=32`。
- 理由同 13.3.2：**每核一片独占 cache line**，避免 48 核写入互踩。

---

## 13.5 Cleanup（L262-303）：plan 归零与计数片初始化

```cpp
const uint32_t aiv = GetBlockIdx();
const uint32_t aivNum = info_.aivNum == 0U ? 1U : info_.aivNum;
const uint64_t packetSlotElements = static_cast<uint64_t>(info_.maxBs) * info_.serverNum;
const uint32_t packetSlotBegin = info_.packetSlotOffset;
const uint32_t packetSlotEnd = packetSlotBegin + static_cast<uint32_t>(packetSlotElements);
const uint32_t dataBegin = HeaderElements();
const uint32_t dataEnd = info_.planElements;
const uint32_t dataSize = dataEnd - dataBegin;
const uint32_t begin = dataBegin + static_cast<uint32_t>(static_cast<uint64_t>(dataSize) * aiv / aivNum);
const uint32_t end = dataBegin + static_cast<uint32_t>(static_cast<uint64_t>(dataSize) * (aiv + 1U) / aivNum);
DrainPoint(201U, begin);

// Clear all ordinary plan metadata except packetSlot, whose sentinel
// value is INVALID_SLOT rather than zero.
if (begin < packetSlotBegin) {
    FillPlanRange(begin, min(end, packetSlotBegin), 0);
}
if (end > packetSlotEnd) {
    const uint32_t zeroBegin = begin > packetSlotEnd ? begin : packetSlotEnd;
    FillPlanRange(zeroBegin, end, 0);
}
DrainPoint(202U, end);

// Initialize each AIV's private reduction slices before route building.
ZeroWorkspaceRange(workspace_ + CountSlice(aiv), countSlicePadded_);
ZeroWorkspaceRange(workspace_ + PacketSlice(aiv), packetSlicePadded_);
ZeroWorkspaceRange(workspace_ + MemberCountSlice(aiv), memberCountSlicePadded_);
cacheReadInvalidate(reinterpret_cast<__gm__ uint8_t *>(workspace_ + CountSlice(aiv)),
                    static_cast<uint64_t>(countSlicePadded_) * sizeof(int32_t));
cacheReadInvalidate(reinterpret_cast<__gm__ uint8_t *>(workspace_ + PacketSlice(aiv)),
                    static_cast<uint64_t>(packetSlicePadded_) * sizeof(int32_t));
cacheReadInvalidate(reinterpret_cast<__gm__ uint8_t *>(workspace_ + MemberCountSlice(aiv)),
                    static_cast<uint64_t>(memberCountSlicePadded_) * sizeof(int32_t));

// packetSlot is initialized independently because zero is a valid slot.
const uint32_t packetBegin = static_cast<uint32_t>(packetSlotElements * aiv / aivNum);
const uint32_t packetEnd = static_cast<uint32_t>(packetSlotElements * (aiv + 1U) / aivNum);
FillPlanRange(packetSlotBegin + packetBegin, packetSlotBegin + packetEnd, INVALID_SLOT);
DrainPoint(203U, packetEnd);
```

### 13.5.1 为什么要归零 plan？

plan 是**持久 GM 元数据**（跨调用复用，见 09 章）。本次调用只有 `bs=64` 个 token，而 plan 按 `maxBs=64` 容量构建；若某些 slot 本次没被填，残留的旧数据会被 dispatch kernel 误读。所以每次调用先清零，再按需填。

### 13.5.2 数据段均分（48 核并行清零）

- `packetSlotElements = maxBs·serverNum = 64·2 = 128`（packetSlot 区大小，见 09 章）。
- `packetSlotBegin = packetSlotOffset = 36`，`packetSlotEnd = 36+128 = 164`。
- `dataBegin = HeaderElements() = 32`（plan 头 32 个 int32，不清零，InitPlanHeader 会重写）。
- `dataEnd = planElements = 73684`，`dataSize = 73652`。
- 每核分得 `[begin, end)`：`begin = 32 + 73652·aiv/48`，`end = 32 + 73652·(aiv+1)/48`（整数除法，后核略多 1 个元素）。

**为什么从 32 开始而不是 0？** 头 32 个 int32 是 PlanHeader，AIV0 在阶段 2 会全部重写，这里清零是浪费；而且头里有 magic/version 等固定值，不归零更安全（避免半清空状态被误读）。

### 13.5.3 packetSlot 的哨兵值 `INVALID_SLOT = -1`

注释（L298）是关键：**0 是合法 slot**（token 0 的 slot 就是 0），所以不能用 0 做"空"标记，必须用 `-1`。因此 packetSlot 区**跳过**普通清零，单独用 `FillPlanRange(..., INVALID_SLOT)` 填。

- `packetBegin = 128·aiv/48`、`packetEnd = 128·(aiv+1)/48`：128 个 slot 均分到 48 核（每核 2-3 个）。
- 普通区 [36,164) 恰好被"掐掉"：`begin<36` 的核清 [begin,36)，`end>164` 的核清 [164,end)。由于 aiv=0 的 begin=32、aiv=47 的 end=73684，两边都覆盖得到。

### 13.5.4 计数片清零 + cacheReadInvalidate

- `ZeroWorkspaceRange` 把本核三个计数片写 0（每个整片，含 padding——padding 区域也必须归零，否则归约时按 stride 取列会读到垃圾）。
- 随后 `cacheReadInvalidate` 三个片：**让本核 L2 对该 GM 区域失效**，确保后续读取（BuildLocalRoutePlanParallel 的 `counts[target]++`）看到的是刚写回的值，而不是过期的 cache。这是多核共享 GM 时典型的"写后失效再读"模式。

### 13.5.5 数值小结（bs=64）

| 量 | 值 |
| --- | --- |
| dataBegin / dataEnd / dataSize | 32 / 73684 / 73652 |
| packetSlotBegin / End | 36 / 164 |
| packetSlotElements | 128 |
| aiv0 的 [begin,end) | [32, 32+73652/48) = [32, 1566) |

---

## 13.6 InitPlanHeader（L363-405）：AIV0 写 plan 头

```cpp
if (GetBlockIdx() != 0U) {
    return;
}
auto *h = (__gm__ PlanHeader *)plan_;
h->magic = PLAN_MAGIC;
h->version = PLAN_VERSION;
h->epochLo = (uint32_t)info_.epoch;
h->epochHi = (uint32_t)(info_.epoch >> 32U);
h->bs = info_.bs;
h->maxBs = info_.maxBs;
h->validRounds = info_.validRounds;
h->hiddenSize = info_.h;
h->topk = info_.k;
h->expertNum = info_.moeExpertNum;
h->worldSize = info_.epWorldSize;
h->serverNum = info_.serverNum;
h->ranksPerServer = info_.ranksPerServer;
h->rankId = info_.epRankId;
h->rankInServer = info_.rankInServer;
h->physicalRounds = info_.physicalRounds;
h->slotsPerServer = info_.slotsPerServer;
h->recordStrideBytes = info_.recordStride;
h->packetCountOffset = info_.packetCountOffset;
h->dispatchMemberCountOffset = info_.dispatchMemberCountOffset;
h->packetSlotOffset = info_.packetSlotOffset;
h->expertCountOffset = info_.expertCountOffset;
h->localExpertOffset = info_.localExpertOffset;
h->localExpertCountOffset = info_.localExpertCountOffset;
h->packetDescOffset = info_.packetDescOffset;
h->memberDescOffset = info_.memberDescOffset;
h->totalElements = info_.planElements;
h->globalCombineRows = 0U;
h->reserved[0] = 0U; h->reserved[1] = 0U; h->reserved[2] = 0U; h->reserved[3] = 0U;
StoreInt32(total_, 0);
cacheWriteThrough(reinterpret_cast<__gm__ uint8_t *>(h), sizeof(PlanHeader));
DrainPoint(301U, static_cast<uint32_t>(info_.planElements));
```

### 13.6.1 为什么只 AIV0？

PlanHeader 是**每个 rank 只有一份**的全局元数据，多核写同一块会导致竞争，且内容与 AIV 无关（全是拓扑/容量常量）。只让 AIV0 写，其余核直接返回。

### 13.6.2 字段逐一

| 字段 | 来源 | 用途（下游谁读） |
| --- | --- | --- |
| `magic` | `PLAN_MAGIC=0x4C4D4F45`（"LMOE"） | dispatch/combine 校验 plan 是否本协议生成（09 章） |
| `version` | `PLAN_VERSION=26` | 下游拒绝不兼容版本 |
| `epochLo/Hi` | `info_.epoch` 高/低 32 位 | 区分执行批次，flag/record 防复用冲突 |
| `bs` | 本次 token 数 | dispatch 循环上界 |
| `maxBs` | 容量 | 各 section 大小计算 |
| `validRounds` | physicalRounds（tiling 保证） | 下游轮数 |
| `hiddenSize` | `info_.h` = 7168 | dispatch 记录字节数（h×2） |
| `topk` | `info_.k` = 8 | member 上界（防御校验） |
| `expertNum/worldSize/serverNum/ranksPerServer` | tiling | 下游布局 |
| `rankId/rankInServer` | tiling | 本 rank 身份 |
| `physicalRounds` | tiling =1 | 计数区布局 |
| `slotsPerServer` | = maxBs | packet 槽位数 |
| `recordStrideBytes` | `info_.recordStride` = 14400 | dispatch batch 内 token 记录跨度 |
| 8 个 Offset | `info_` 对应字段 | **下游拿到的是 tiling 算好的偏移**，与 09 章 plan 布局一致 |
| `totalElements` | `info_.planElements` = 73684 | host/dispatch 校验 plan 张量长度 |
| `globalCombineRows` | 先 0，阶段 13 填 | combine 的全局行数 |

### 13.6.3 `StoreInt32(total_, 0)` 与 `cacheWriteThrough`

- `total_`（expertTotalCount 输出，长度 1）先清零，阶段 13 写真实总和。
- `cacheWriteThrough(h, sizeof(PlanHeader))`：把 PlanHeader 128B **直写**到 GM，确保后续 dispatch kernel（另一算子实例，可能另一核）读到的是最新值，而不是留在 L2 里的脏行。**凡是"本 kernel 写完、别人要读"的 GM 数据，都以 cacheWriteThrough/cacheReadInvalidate 收尾**——这是整个文件贯穿的模式。

### 13.6.4 PlanHeader 填充了 28 个字段（32-4 reserved=28 字段），行号 L370-401 一一对应 09 章 PlanHeader 结构体（32×u32=128B），两个 `static_assert`（`sizeof(PlanHeader)==32*4`、`offsetof(DispatchBatchMeta,...)`）在 plan.h 里锁死 ABI（已证实）。

---

## 13.7 BuildLocalRoutePlanParallel（L407-487）：本地路由表构建

这是**最核心的路由数据产生阶段**：每个 token 的每个 topk 选择，被翻译成"发给哪个 server、占哪个 packet、是第几个 member"。

### 13.7.0 角色定义（贯穿 6-12 阶段）

先厘清三个身份，因为后续阶段全部围绕它们：

- **owner（拥有者）**：本 server 内，rank 拥有 `localExperts_=8` 个专家（编号 `rankInServer·8 .. rankInServer·8+7`），负责算这些专家收多少行。
- **proxy（转发者）**：为**另一台 server 的同号卡**转发计数/行基。rank `r` 在 server `s` 的同号卡是 `s·rps + r`。
- 每个 rank **同时**是 owner（自己的专家）和 proxy（别人的同号卡）。

### 13.7.1 初始化（L409-421）

```cpp
const uint32_t aiv = GetBlockIdx();
const uint32_t n = info_.aivNum == 0U ? 1U : info_.aivNum;
const uint32_t begin = info_.bs * aiv / n;
const uint32_t end = info_.bs * (aiv + 1U) / n;

auto *counts = workspace_ + CountSlice(aiv);    // 本AIV内：发给每个expert的member数量
auto *packets = workspace_ + PacketSlice(aiv);  // 本AIV内：发给每个server的packet数量
auto *memberCounts = workspace_ + MemberCountSlice(aiv); // 本AIV内：发给每个server的member数量
const uint32_t descScratch = 0U;
const uint32_t descStride = CamMoeLayered::AlignUp(PacketElements(), kUbCopyAlignmentElements); // AlignUp(4,8)=8
const uint32_t memberScratch = info_.serverNum * descStride;   // 2*8 = 16
const uint32_t memberScratchStride = CamMoeLayered::AlignUp(MemberElements(), kUbCopyAlignmentElements); // AlignUp(3,8)=8
const uint32_t packetSlotScratch = memberScratch + memberScratchStride; // 16+8 = 24
```

- token 区间 `[begin,end)`：48 核均分 64 个 token（每核 1-2 个）。`begin=64·aiv/48`。
- 三个 GM 计数片指针：counts（按专家 256）、packets（按 server 2）、memberCounts（按 server 2）。
- **UB 内 scratch 布局**（`initUb_`，15360 元素）：

| 偏移（int32） | 用途 |
| --- | --- |
| 0-15 | 2 个 SourcePacketDesc 的现场（每个 8 个 int32：descStride=8，4 个有效 + 4 个 pad） |
| 16-23 | member 现场（3 个 int32：expertId/expertRow/topkSlot + 5 pad） |
| 24-25 | packetSlotScratch（每 server 一个 token 槽） |

- `descStride=AlignUp(4,8)=8`：SourcePacketDesc 4 个有效 int32，但 CopyUbToPlan 的 DataCopyPad 读侧要求 32B 对齐，所以每个 desc 占 8 个 int32（32B）。
- `memberScratchStride=AlignUp(3,8)=8`：MemberDesc 3 个有效 int32，同样对齐到 8。

### 13.7.2 每 token 初始化描述区（L423-434）

```cpp
for (uint32_t token = begin; token < end; ++token) {
    if ((token & 63U) == 0U) {
        DrainPoint(402U, token);
    }
    for (uint32_t target = 0U; target < info_.serverNum; ++target) {
        const uint32_t desc = descScratch + target * descStride;
        initUb_->SetValue(desc, static_cast<int32_t>(token));   // 源 token
        initUb_->SetValue(desc + 1U, 0);                        // memberBegin（发给该server的member偏移）
        initUb_->SetValue(desc + 2U, 0);                        // memberCount（发给该server的member数量）
        initUb_->SetValue(desc + 3U, 0);                        // dispatchOrdinal（发给该server的packet偏移）
        initUb_->SetValue(packetSlotScratch + target, INVALID_SLOT); // 记录要给哪些server发送数据
    }
    ...
```

- 每 token 有 `serverNum=2` 个潜在 packet（目标 server 0 和 1），对应 2 个 desc 现场。
- desc[0]=token（源 token id），desc[1..3] 先置 0，后面按命中情况填充。
- `packetSlotScratch[target]=INVALID_SLOT`：默认"不发给该 server"；若该 token 有成员去 target server，则改写为 token。

### 13.7.3 topk 遍历与成员落表（L436-467）

```cpp
for (uint32_t topkSlot = 0; topkSlot < info_.k; ++topkSlot) {
    const int32_t expert = topk_[(uint64_t)token * info_.k + topkSlot];
    if (expert == INVALID_SLOT) {
        continue;
    }
    const uint32_t expertId = static_cast<uint32_t>(expert);
    if (expertId >= info_.moeExpertNum) {
        continue;   // 防御：越界 expert 会被丢弃
    }
    const uint32_t target = expertId / expertsPerServer_;  // 目标server
    const uint32_t packet = target * info_.slotsPerServer + token;
    const uint32_t desc = descScratch + target * descStride;
    const uint32_t member = static_cast<uint32_t>(initUb_->GetValue(desc + 2U));
    if (member == 0U) {
        initUb_->SetValue(desc + 1U, static_cast<int32_t>(memberCounts[target]));
        initUb_->SetValue(desc + 3U, static_cast<int32_t>(packets[target]++));
    }
    initUb_->SetValue(desc + 2U, static_cast<int32_t>(member + 1U));
    memberCounts[target]++;
    const uint32_t mb = info_.memberDescOffset + (packet * info_.k + member) * MemberElements();
    const uint32_t ordinal = counts[expertId]++;
    initUb_->SetValue(memberScratch, expert);                              // 专家id
    initUb_->SetValue(memberScratch + 1U, static_cast<int32_t>(ordinal));  // 发给该expert的member偏移
    initUb_->SetValue(memberScratch + 2U, static_cast<int32_t>(topkSlot)); // topk id
    CopyUbToPlan(mb, *initUb_, sizeof(MemberDesc), memberScratch);
    initUb_->SetValue(packetSlotScratch + target, static_cast<int32_t>(token));
}
```

逐行拆解：

1. **读取 expert**：`topk_[(u64)token·k + topkSlot]`。topk_idx 是 `[bs, k]` 的 int32 矩阵，`expert` 是第 token 行第 topkSlot 列的专家 id。
2. **两个跳过**：
   - `expert == INVALID_SLOT(-1)`：该 topk 槽是填充符（不是合法专家），跳过。
   - `expertId >= moeExpertNum`：注释（L442-445）说明这是**设备输入**，越界 id 会导致 `packetSlotScratch+target` 与 GM 计数片越界索引，必须防御。
3. **target = expertId / expertsPerServer_**：`expertsPerServer_=128`，所以 expert 0-127 → server 0，128-255 → server 1。**这是 expert→server 的映射**（09 章：目标 server = expert/128）。
4. **packet = target·slotsPerServer + token**：目标 server 内，token 的 packet 槽号。`slotsPerServer=maxBs=64`，所以 server 0 的 packet 0-63 对应 token 0-63，server 1 的 packet 64-127 对应 token 0-63。**每个 token 每 server 最多占一个 packet**（9 章：`packetSlot[bs][server]` 矩阵，物理上 `[maxBs·serverNum]`）。
5. **member 计数**：`member=desc[2]` 是当前 token 已累积的 member 数。**`member==0` 表示这是该 packet 的第一个 member**，此时才锁定 desc[1]（memberBegin=本 AIV 内该 server 已累积的 member 数 `memberCounts[target]`）与 desc[3]（dispatchOrdinal=本 AIV 内该 server 已累积的 packet 数 `packets[target]++`，自增）。之后的 member 沿用同一 begin/ordinal。
6. **desc[2]=member+1**、`memberCounts[target]++`：更新本次计数。
7. **mb = memberDescOffset + (packet·k + member)·3**：member 描述符地址。**每个 packet 固定有 k=8 个 member 槽**（9 章：memberDesc `[maxBs·serverNum][k]`），`packet·8+member` 是全局唯一槽号。代入：`mb = 948 + (packet·8+member)·3`。
8. **ordinal = counts[expertId]++**：该专家在本 AIV 内已收到的 member 数，作为本 member 的**局部行号**（阶段 13 会加上全局基址）。注意 counts 下标是**专家 id（全局 0-255）**，不是本地专家——因为 `countSlice_=serverNum·expertsPerServer=256` 正好覆盖全部专家。
9. **memberScratch 三字段 + CopyUbToPlan(mb, ..., 12B, memberScratch)**：把 MemberDesc{expertId, expertRow(=ordinal), topkSlot} 从 UB 偏移 16 拷到 plan 的 mb 处。MemberDesc 12B（3×int32，已证实）。
10. **packetSlotScratch[target]=token**：标记该 token 会给 target server 发包。

### 13.7.4 每 token 收尾（L468-477）

```cpp
for (uint32_t target = 0U; target < info_.serverNum; ++target) {
    const uint32_t desc = descScratch + target * descStride;
    if (initUb_->GetValue(desc + 2U) > 0) {
        const uint32_t packet = target * info_.slotsPerServer + token;
        CopyUbToPlan(info_.packetDescOffset + packet * PacketElements(), *initUb_, sizeof(SourcePacketDesc), desc);
    }
}
CopyUbToPlan(info_.packetSlotOffset + token * info_.serverNum, *initUb_, info_.serverNum * sizeof(int32_t),
             packetSlotScratch);
```

- 若 desc[2]>0（该 packet 确实有成员），把完整的 SourcePacketDesc 16B 从 UB 拷到 `packetDescOffset + packet·4`。代入：`packetDescOffset=436`，server0/token0 在 436，server1/token0 在 436+64·4=692。
- packetSlot 行拷贝：`packetSlotOffset + token·serverNum`（=36+token·2）处写两个 int32（两 server 的 slot=token 或 -1）。SourcePacketDesc 各字段定义见 09 章（sourceToken/memberBegin/memberCount/dispatchOrdinal）。

### 13.7.5 计数片写回（L480-485）

```cpp
cacheWriteThrough((__gm__ uint8_t *)counts, countSlicePadded_ * sizeof(int32_t));
cacheWriteThrough((__gm__ uint8_t *)packets, packetSlicePadded_ * sizeof(int32_t));
cacheWriteThrough((__gm__ uint8_t *)memberCounts, memberCountSlicePadded_ * sizeof(int32_t));
```

三个计数片**直写回 GM**，阶段 4 的归约才能跨 AIV 求和。注意这里也把 padding 区域直写（虽然值恒 0，保证 cache 一致性）。

### 13.7.6 工作例（bs=64，取 token=0、k=8）

假设 token 0 的 topk 选择为 `[5, 130, 200, -1, -1, -1, -1, -1]`（8 槽，后 5 个为填充 -1）：

| topkSlot | expert | target | 动作 |
| --- | --- | --- | --- |
| 0 | 5 | 0 | packet=0；member=0 → desc[1]=memberCounts[0](0)、desc[3]=packets[0](0)→1；desc[2]=1；memberCounts[0]=1；mb=948；ordinal=counts[5]++(0)；MemberDesc{5,0,0} 写 plan@948 |
| 1 | 130 | 1 | packet=64；member=0 → desc[1]=memberCounts[1](0)、desc[3]=packets[1](0)→1；desc[2]=1；memberCounts[1]=1；mb=948+(64·8+0)·3=2484；ordinal=counts[130]++(0)；MemberDesc{130,0,1} 写 plan@2484 |
| 2 | 200 | 1 | packet=64；member=desc[2]=1 → desc[2]=2；memberCounts[1]=2；mb=2484+3=2487；ordinal=counts[200]++(0)；MemberDesc{200,0,2} 写 plan@2487 |
| 3-7 | -1 | — | 跳过 |

token 0 收尾：server0 的 desc[2]=1>0 → SourcePacketDesc{token=0, memberBegin=0, memberCount=1, ordinal=0} 写 plan@436；server1 的 desc[2]=2>0 → SourcePacketDesc{0, 0, 2, 0} 写 plan@692；packetSlot 行写 `[0, 0]`（两 server 都收 token 0）。

**注意**：`counts`/`packets`/`memberCounts` 是本 AIV 私有计数，只反映本 AIV 分到的 token；阶段 4 会跨 AIV 归约并重排 member 顺序。

---

## 13.8 通用搬运/存储工具（L198-260）

这 6 个工具是"最小可复用原语"，几乎每个阶段都用。逐一看为什么这样实现。

### 13.8.1 ZeroWorkspaceRange（L198-211）

```cpp
__aicore__ inline void ZeroWorkspaceRange(__gm__ int32_t *dst, uint32_t elements)
{
    if (elements == 0U) {
        return;
    }
    Duplicate(*initUb_, 0, kInitTileElements);
    for (uint32_t offset = 0; offset < elements; offset += kInitTileElements) {
        const uint32_t count = min(kInitTileElements, elements - offset);
        GlobalTensor<int32_t> dstTensor;
        dstTensor.SetGlobalBuffer(dst + offset);
        DataCopy(dstTensor, *initUb_, count);
    }
    SyncFunc<HardEvent::MTE3_S>();
}
```

- 把 `initUb_` 全片 `Duplicate` 成 0（一次），再按 60KB 瓦片 `DataCopy` 到 GM。**一次 Duplicate + 多次 DataCopy** 比每片都 Duplicate 省 V 单元指令。
- `DataCopy`（非 Pad）要求 60KB 对齐边界，count=15360 是 60KB/4 的整数倍，满足。
- 结尾 `MTE3_S`：等 MTE3（GM 写）全部完成才返回，保证调用方后续的 cacheReadInvalidate 有意义。

### 13.8.2 FillPlanRange（L213-225）

```cpp
__aicore__ inline void FillPlanRange(uint32_t begin, uint32_t end, int32_t value)
{
    for (uint32_t offset = begin; offset < end;) {
        const uint32_t count = min(kInitTileElements, end - offset);
        Duplicate(*initUb_, value, count);
        GlobalTensor<int32_t> dst;
        dst.SetGlobalBuffer(plan_ + offset);
        DataCopyPad(dst, *initUb_,
                    DataCopyExtParams{1U, static_cast<uint32_t>(count * sizeof(int32_t)), 0U, 0U, 0U});
        SyncFunc<HardEvent::MTE3_S>();
        offset += count;
    }
}
```

- 与 ZeroWorkspaceRange 的区别：目标固定是 `plan_`，且用 **DataCopyPad**（允许任意 GM 偏移，不要求对齐边界——plan 的 section 偏移如 36、164 不是 60KB 对齐）。
- **每片都 `Duplicate` + `MTE3_S`**：因为 value 可任意（0 或 -1），且 plan 各 section 偏移不对齐，必须逐片同步。用 Pad 时源 32B 对齐由 Duplicate 保证。

### 13.8.3 CopyPlanToUb（L227-234）

```cpp
__aicore__ inline void CopyPlanToUb(uint32_t planOffset, LocalTensor<int32_t> &ub, uint32_t bytes)
{
    GlobalTensor<int32_t> src;
    src.SetGlobalBuffer(plan_ + planOffset);
    DataCopyPad(ub, src, DataCopyExtParams{1U, bytes, 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
    SyncFunc<HardEvent::MTE2_S>();
}
```

- GM→UB 的窄读（4B/12B/16B），用 DataCopyPad 的 pad 参数 `{false,0,0,0}`（不做四角填充、不掩码）。`MTE2_S` 等 MTE2 读完。

### 13.8.4 CopyUbToPlan（L236-244）

```cpp
__aicore__ inline void CopyUbToPlan(uint32_t planOffset, LocalTensor<int32_t> &ub, uint32_t bytes,
                                    uint32_t ubOffset = 0U)
{
    SyncFunc<HardEvent::S_MTE3>();
    GlobalTensor<int32_t> dst;
    dst.SetGlobalBuffer(plan_ + planOffset);
    DataCopyPad(dst, ub[ubOffset], DataCopyExtParams{1U, bytes, 0U, 0U, 0U});
    SyncFunc<HardEvent::MTE3_S>();
}
```

- UB→GM 的窄写。**开头的 `S_MTE3` 是读侧要求**：DataCopyPad 的 UB 源必须与之前的 MTE2 活动同步（防止上一笔 MTE2 还在写这个 UB 地址）。结尾 `MTE3_S` 等写完成。
- 这是**本文件最频繁的调用**（写 plan 的 desc/member/计数都在用它）。

### 13.8.5 StorePlanValue（L246-250）

```cpp
__aicore__ inline void StorePlanValue(uint32_t planOffset, int32_t value)
{
    initUb_->SetValue(0U, value);
    CopyUbToPlan(planOffset, *initUb_, sizeof(int32_t));
}
```

- 在 `initUb_[0]` 里放一个 int32，再经 CopyUbToPlan 写 4B。用 UB 中转而不是直接标量写 GM：**保证写序与 MTE 管线一致**，且对 GM 地址是统一走 MTE3（标量写会绕过 MTE 顺序，多核/多阶段下可能乱序）。

### 13.8.6 StoreInt32（L252-260）

```cpp
__aicore__ inline void StoreInt32(__gm__ int32_t *dst, int32_t value)
{
    initUb_->SetValue(0U, value);
    SyncFunc<HardEvent::S_MTE3>();
    GlobalTensor<int32_t> destination;
    destination.SetGlobalBuffer(dst);
    DataCopyPad(destination, *initUb_, DataCopyExtParams{1U, sizeof(int32_t), 0U, 0U, 0U});
    SyncFunc<HardEvent::MTE3_S>();
}
```

- 与 StorePlanValue 唯一区别：目标是**任意 GM 指针**（total_），而非 plan 内偏移。流程同：UB 中转 → S_MTE3 → DataCopyPad → MTE3_S。

---

## 13.9 ReduceWorkspaceRange 与 BuildPrefix（L305-361）

### 13.9.1 ReduceWorkspaceRange（L305-345）：跨 48 核归约

```cpp
__aicore__ inline void ReduceWorkspaceRange(uint32_t dstOffset, uint32_t srcOffset, uint32_t elements,
                                            uint64_t sourceBase, uint32_t sourceStride)
{
    if (elements == 0U) {
        return;
    }
    const uint32_t aivNum = info_.aivNum == 0U ? 1U : info_.aivNum;
    if (elements < kDataCopyThreshold) {  // 小于阈值直接对GM进行读写
        for (uint32_t i = 0; i < elements; ++i) {
            int32_t value = 0;
            for (uint32_t p = 0; p < aivNum; ++p) {
                value += workspace_[sourceBase + static_cast<uint64_t>(p) * sourceStride + srcOffset + i];
            }
            reduceAccUb_->SetValue(i, value);
        }
        CopyUbToPlan(dstOffset, *reduceAccUb_, elements * sizeof(int32_t));
        return;
    }

    for (uint32_t offset = 0; offset < elements; offset += kReduceTileElements) {
        const uint32_t count = min(kReduceTileElements, elements - offset);
        Duplicate(*reduceAccUb_, 0, count);
        for (uint32_t p = 0; p < aivNum; ++p) {
            GlobalTensor<int32_t> srcTensor;
            srcTensor.SetGlobalBuffer(workspace_ + sourceBase + static_cast<uint64_t>(p) * sourceStride +
                                      srcOffset + offset);
            DataCopyExtParams copyParams{1U, static_cast<uint32_t>(count * sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
            DataCopyPad(*reduceSrcUb_, srcTensor, copyParams, padParams);
            SyncFunc<HardEvent::MTE2_V>();
            Add(*reduceAccUb_, *reduceAccUb_, *reduceSrcUb_, count);
            SyncFunc<HardEvent::V_MTE2>();
        }
        SyncFunc<HardEvent::V_MTE3>();
        GlobalTensor<int32_t> dstTensor;
        dstTensor.SetGlobalBuffer(plan_ + dstOffset + offset);
        DataCopyExtParams copyParams{1U, static_cast<uint32_t>(count * sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(dstTensor, *reduceAccUb_, copyParams);
        SyncFunc<HardEvent::MTE3_V>();
    }
}
```

**语义**：对"同一逻辑槽位"的 48 个 AIV 值求和（`sourceBase + p·sourceStride + srcOffset + i`，p 遍历 0..47），结果写 plan。

**为什么分两条路径？** 元素数 <128 时（如 packet 计数只有 2 个元素），开 UB 流水（MTE2/V/MTE3 三角）的固定开销比直接标量读 48×2 次 GM 还大，所以走标量路径。≥128 时（expert 计数 256 个元素）走 UB 流水：60KB 瓦片（15360 元素）分片，每片先 `Duplicate(reduceAcc,0)`，再对每个 p：GM→UB(MTE2)→`Add`（V 单元）累加，最后 V→MTE3 把结果写 plan。

**同步细节**（每条都是硬性要求）：
- `MTE2_V`：等 MTE2 读完 src 再启动 V 的 Add（读后算）。
- `V_MTE2`：等 V 算完再启动下一片 MTE2 拷贝——**否则下一片数据会把上一片正在累加的 UB 覆盖**。
- `V_MTE3`：等 V 完成再让 MTE3 把结果写 GM（算后写）。
- `MTE3_V`：等 MTE3 写完再进入下一瓦片（避免累加器被复用冲突）。

**工作例（expert 计数，bs=64 满载）**：
- 调用：`ReduceWorkspaceRange(expertCountOffset+expertBegin=164+…, expertBegin, expertEnd-expertBegin, 0, countSlicePadded_=256)`。
- 逻辑：`result[i] = Σ_p workspace_[p·256 + i]`，i∈[0,256)。即 48 个 AIV 的 counts 片按专家槽求和。
- 每个元素 48 次 GM 读（标量路径）或 48 次 DataCopyPad+Add（UB 路径）。

### 13.9.2 BuildPrefix（L347-361）：本 AIV 之前的累计量

```cpp
__aicore__ inline void BuildPrefix(LocalTensor<int32_t> &prefixUb, uint32_t elements, uint64_t sourceBase,
                                   uint32_t sourceStride, uint32_t aiv)
{
    Duplicate(prefixUb, 0, elements);
    for (uint32_t p = 0U; p < aiv; ++p) {
        GlobalTensor<int32_t> source;
        source.SetGlobalBuffer(workspace_ + sourceBase + static_cast<uint64_t>(p) * sourceStride);
        DataCopyPad(*reduceSrcUb_, source,
                    DataCopyExtParams{1U, static_cast<uint32_t>(elements * sizeof(int32_t)), 0U, 0U, 0U},
                    DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
        SyncFunc<HardEvent::MTE2_V>();
        Add(prefixUb, prefixUb, *reduceSrcUb_, elements);
        SyncFunc<HardEvent::V_MTE2>();
    }
}
```

- **前缀和语义**：`prefixUb[i] = Σ_{p<aiv} workspace_[sourceBase + p·sourceStride + i]`，即**本 AIV 之前的**所有 AIV 在同一槽位的累计量。
- **为什么是"之前的"？** 阶段 4 里，AIV 处理 token 区间 [begin,end)。要给该 token 的 member/packet 加"全局（跨 AIV）偏移"，必须加上比本 AIV 小的所有 AIV 的计数——前缀和刚好给出。例如 AIV3 处理 token 3-4，member 的全局偏移 = AIV0+1+2 的 memberCounts 之和。
- `Duplicate(prefixUb,0,elements)` 清零后循环 p<aiv 累加。注意：**本 AIV 自己的计数不加进去**（因为阶段 4 的 desc 里已经是本 AIV 内的相对偏移，而阶段 4 要把它改成全局偏移）。

---

## 13.10 ReduceLocalCounts（L489-577）：归约 + 全局偏移回填

这是阶段 4，作用是把 48 个 AIV 的私有计数合并成 plan 的全局计数，并给 packetDesc/memberDesc 补上全局偏移。

### 13.10.1 区间切分与三段归约（L491-520）

```cpp
const uint32_t packetElements = info_.serverNum;              // 2
const uint32_t expertElements = packetElements * expertsPerServer_; // 256
const uint32_t packetBegin = packetElements * aiv / n;
const uint32_t packetEnd = packetElements * (aiv + 1U) / n;
const uint32_t expertBegin = expertElements * aiv / n;
const uint32_t expertEnd = expertElements * (aiv + 1U) / n;
const uint32_t memberBegin = packetElements * aiv / n;
const uint32_t memberEnd = packetElements * (aiv + 1U) / n;
const uint64_t counterBytes = n * (countSlicePadded_ + packetSlicePadded_ + memberCountSlicePadded_) * sizeof(int32_t);

cacheReadInvalidate(workspace_, counterBytes);
cacheReadInvalidate(plan_ + packetDescOffset, serverNum * slotsPerServer * sizeof(SourcePacketDesc));
cacheReadInvalidate(plan_ + memberDescOffset, serverNum * slotsPerServer * k * sizeof(MemberDesc));

ReduceWorkspaceRange(packetCountOffset + packetBegin, packetBegin, packetEnd - packetBegin,
                     n * countSlicePadded_, packetSlicePadded_);
ReduceWorkspaceRange(dispatchMemberCountOffset + memberBegin, memberBegin, memberEnd - memberBegin,
                     n * countSlicePadded_ + n * packetSlicePadded_, memberCountSlicePadded_);
ReduceWorkspaceRange(expertCountOffset + expertBegin, expertBegin, expertEnd - expertBegin, 0U, countSlicePadded_);
```

**三段归约各自在算什么**（与 13.4 的三个区一一对应）：

| 归约 | 写 plan 位置 | 源（workspace） | 内容 |
| --- | --- | --- | --- |
| packetCount | `packetCountOffset+…`（32 起，2 个） | `PacketSlice` 区，base=`48·256`，stride=32 | 本 rank 发给**每个目标 server** 的 packet 总数 |
| dispatchMemberCount | `dispatchMemberCountOffset+…`（34 起，2 个） | `MemberCountSlice` 区，base=`48·256+48·32`，stride=32 | 本 rank 发给**每个目标 server** 的 member 总数 |
| expertCount | `expertCountOffset+…`（164 起，256 个） | `CountSlice` 区，base=0，stride=256 | 本 rank 发给**每个专家**的 member 总数（256 个专家） |

- **三个 cacheReadInvalidate 为什么需要？** workspace 刚被阶段 3 用 cacheWriteThrough 直写回 GM；plan 的 desc 区是阶段 3 由 CopyUbToPlan 写的。本阶段**先让 L2 失效再读**，保证归约/读取看到的是真实 GM 值。packetDesc 区大小 = `2·64·16B=2048B`，memberDesc 区 = `2·64·8·12B=12288B`。

### 13.10.2 前缀表构建（L522-533）

```cpp
const uint32_t begin = info_.bs * aiv / n;
const uint32_t end = info_.bs * (aiv + 1U) / n;
if (begin == end) {
    return;
}
BuildPrefix(*packetPrefixUb_, packetElements, n * countSlicePadded_, packetSlicePadded_, aiv);
BuildPrefix(*memberPrefixUb_, packetElements, n * (countSlicePadded_ + packetSlicePadded_), memberCountSlicePadded_, aiv);
BuildPrefix(*expertPrefixUb_, expertElements, 0U, countSlicePadded_, aiv);
SyncFunc<HardEvent::V_S>();
```

- **`begin==end` 直接 return**：当 48 整除 bs 的区间边界（如 bs 小到某核无 token）时，该核不需要回填 desc，直接返回（前面归约仍做了，因为归约是全 48 核分摊的）。
- 三张前缀表（UB 里）：
  - `packetPrefixUb[target]` = 本 AIV 之前各 AIV 发给 target server 的 **packet** 数（区 2）。
  - `memberPrefixUb[target]` = 本 AIV 之前各 AIV 发给 target server 的 **member** 数（区 3）。
  - `expertPrefixUb[expert]` = 本 AIV 之前各 AIV 发给 expert 的 **member** 数（区 1，256 个槽）。
- `V_S`：等 V 单元的 Add 全部完成后，标量才能读前缀表。

### 13.10.3 token 循环：packetDesc 全局化（L536-558）

```cpp
for (uint32_t token = begin; token < end; ++token) {
    for (uint32_t target = 0; target < info_.serverNum; ++target) {
        const uint32_t packet = target * info_.slotsPerServer + token;
        CopyPlanToUb(packetDescOffset + packet * PacketElements(), *initUb_, sizeof(SourcePacketDesc));
        const uint32_t memberCount = static_cast<uint32_t>(initUb_->GetValue(2U));
        if (memberCount == 0) {
            continue;
        }
        if (memberCount > info_.k) {   // 防御：memberCount 必须 ≤ k
            continue;
        }
        initUb_->SetValue(1U, initUb_->GetValue(1U) + memberPrefixUb_->GetValue(target));
        initUb_->SetValue(3U, initUb_->GetValue(3U) + packetPrefixUb_->GetValue(target));
        CopyUbToPlan(packetDescOffset + packet * PacketElements(), *initUb_, sizeof(SourcePacketDesc));

        const uint32_t memberOffset = memberDescOffset + packet * info_.k * MemberElements();
        const uint32_t memberBytes = memberCount * sizeof(MemberDesc);
        CopyPlanToUb(memberOffset, *initUb_, memberBytes);
        for (uint32_t m = 0U; m < memberCount; ++m) {
            const uint32_t memberUbOffset = m * MemberElements();
            const uint32_t expert = static_cast<uint32_t>(initUb_->GetValue(memberUbOffset));
            const int32_t localRow = initUb_->GetValue(memberUbOffset + 1U);
            const uint32_t expertIndex = expert < info_.moeExpertNum ? expert : 0U;  // clamp
            initUb_->SetValue(memberUbOffset + 1U, localRow + expertPrefixUb_->GetValue(expertIndex));
        }
        CopyUbToPlan(memberOffset, *initUb_, memberBytes);
    }
}
```

- 从 plan 读回本 AIV 自己写的 SourcePacketDesc（token 在 [begin,end) 区间，desc 一定存在）。
- `memberCount==0`：该 token 没给 target server 发成员，跳过。
- `memberCount > k`（防御，注释 L547-550）：一个 packet 至多 k 个 member；若读到 >k，说明 desc 不属于本次调用（plan 持久区残留），直接跳过避免 UB 越界读。
- **关键：`desc[1] += memberPrefix[target]`、`desc[3] += packetPrefix[target]`**——把本 AIV 内的相对 memberBegin / dispatchOrdinal 加上"本 AIV 之前的累计量"，变成**全局（跨 48 AIV）偏移**，写回 plan。
- member 循环：读本 packet 的 `memberCount` 个 MemberDesc（一次 12B×memberCount 读到 UB），对每个：`expertRow += expertPrefix[expertId]`——把本 AIV 内的局部行号加上全局前缀，变成**全局专家内行号**。
- `expertIndex = expert<moeExpertNum ? expert : 0`（clamp，注释 L567-569）：expertPrefixUb 只有 256 个槽，越界专家 id 被 clamp 到 0，防止 UB 越界读。**这是第二道专家防御**（第一道在阶段 3 丢弃越界 expert）。

### 13.10.4 工作例

接 13.7.6：AIV0 处理 token 0。假定 AIV0 是第一个 AIV（p<0 为空）：
- packetPrefix[0]=0、memberPrefix[0]=0、expertPrefix[5]=0。
- token0/server0 的 SourcePacketDesc 读回 {0, 0, 1, 0}，memberCount=1 ≤ 8，desc[1]+=0、desc[3]+=0，写回不变（AIV0 无前缀）。
- member0：expert=5，localRow=0，expertIndex=5，expertRow = 0+0=0，写回。
- 若 token 在 AIV3：`packetPrefix[0]=AIV0+1+2 的 packets[0]`，member 的 expertRow 会加上前 3 个 AIV 给 expert 5 的总数。

---

## 13.11 PlanOutboundPayloads（L579-614）：outbound 字节规划

```cpp
const auto p = MakePlanLayout(info_.bs, info_.maxBs, info_.k, info_.moeExpertNum, info_.epWorldSize,
                              info_.serverNum, info_.ranksPerServer, 1U, info_.maxBs);
if (GetBlockIdx() != 0U) {
    return;
}
cacheReadInvalidate(plan_ + packetCountOffset, serverNum * sizeof(int32_t));
cacheReadInvalidate(plan_ + dispatchMemberCountOffset, serverNum * sizeof(int32_t));

for (uint32_t target = 0U; target < info_.serverNum; ++target) {
    uint64_t base = 0U;
    for (uint32_t previous = 0U; previous < target; ++previous) {
        base += DispatchBatchPayloadBytes(plan_[packetCountOffset + previous],
                                          plan_[dispatchMemberCountOffset + previous], info_.recordStride);
    }
    const uint64_t bytes = DispatchBatchPayloadBytes(plan_[packetCountOffset + target],
                                                    plan_[dispatchMemberCountOffset + target], info_.recordStride);
    StorePlanValue(p.outboundBase + 2U * target, static_cast<int32_t>(base));
    StorePlanValue(p.outboundBase + 2U * target + 1U, static_cast<int32_t>(base >> 32U));
    StorePlanValue(p.outboundBytes + 2U * target, static_cast<int32_t>(bytes));
    StorePlanValue(p.outboundBytes + 2U * target + 1U, static_cast<int32_t>(bytes >> 32U));
    if (target + 1U == info_.serverNum) {
        const uint64_t total = base + bytes;
        StorePlanValue(p.outboundTotalBytes, static_cast<int32_t>(total));
        StorePlanValue(p.outboundTotalBytes + 1U, static_cast<int32_t>(total >> 32U));
    }
}
```

**做了什么**：dispatch kernel 要把 token 数据按 server 紧凑写入本 rank 的 payload 区。每个 target server 的 payload 块大小 = `DispatchBatchPayloadBytes(packetCount, memberCount, recordStride)`。这里为每个 target 算好**块内起始偏移 base** 与 **块字节数 bytes**，写入 plan。

**`DispatchBatchPayloadBytes` 展开**（plan.h L458-477，已证实）：

```
packetMetaOffset  = 32                          // sizeof(DispatchBatchMeta)=8×u32=32B
tokenRecordOffset = AlignUp64(32 + packetCount×12)   // DispatchPacketMeta=3×u32=12B
memberMetaOffset  = AlignUp64(tokenRecordOffset + packetCount×recordStride)
return AlignUp64(memberMetaOffset + memberCount×12)  // DispatchMemberMeta=3×i32=12B
```

即一个 batch = `DispatchBatchMeta(32B) | packetMeta 数组 | token 记录(packetCount×14400B) | memberMeta 数组`，整体 32B 对齐。

**满载工作例**（每 server 64 packet、512 member，k=8，h=7168）：
- `recordStride = h×2 + k×4 + k×4 = 14336 + 32 + 32 = 14400`。
- `DispatchBatchPayloadBytes(64, 512, 14400)`：
  - packetMetaOffset=32；
  - tokenRecordOffset = AlignUp64(32 + 64×12) = AlignUp64(800) = 800；
  - memberMetaOffset = AlignUp64(800 + 64×14400) = AlignUp64(922400) = 922400；
  - return = AlignUp64(922400 + 512×12) = AlignUp64(928544) = **928544**（≈907KB）。
- server0：base=0，bytes=928544 → plan[outboundBase+0]=0、plan[outboundBase+1]=0、plan[outboundBytes+0]=928544、plan[outboundBytes+1]=0。
- server1：base=928544，bytes=928544 → outboundBase+2=928544、outboundBytes+2=928544。
- outboundTotalBytes = 928544+928544 = **1857088**。

**lo/hi 分存**：所有 outbound/sendIngress/recvIngress 都是 64 位字节数，plan 用 2 个 int32 存（低 32 位 + 高 32 位），读取处用 `lo | (hi<<32)` 拼回。

**为什么只 AIV0？** outbound 是 rank 级总量（与 AIV 无关），且依赖阶段 4 已完成的全局计数，一次算即可。

---

## 13.12 四个窗口原语（L616-674）

### 13.12.1 Wait（L616-625）

```cpp
__aicore__ inline bool Wait(__gm__ uint64_t *f, uint64_t expected)
{
    while (true) {
        cacheReadInvalidate((__gm__ uint8_t *)f, sizeof(uint64_t));
        if (*f == expected) {
            return true;
        }
        GetSystemCycle();
    }
}
```

- 自旋等待 flag 达到期望值。**每次读前 cacheReadInvalidate**：flag 由远端网卡/别的核 RDMA 写入，不失效 L2 就会一直读旧值。
- `GetSystemCycle()`：刷 CPU 周期（防止循环被过度优化/占满流水）。
- **无超时**：注释（L616 上下文）说明这是设计选择——通信契约要求对方最终必然发来 flag，超时逻辑在 host 侧兜底。**推断**：无超时意味着若 peer 崩溃会死等（协议内无故障检测）。

### 13.12.2 CopyWindowFlag（L627-636）

```cpp
__aicore__ inline void CopyWindowFlag(__gm__ uint64_t *dst, uint64_t value)
{
    doorbell_->SetValue(0, value);
    GlobalTensor<uint64_t> dstTensor;
    dstTensor.SetGlobalBuffer(dst);
    DataCopyPad(dstTensor, *doorbell_, DataCopyExtParams{1U, sizeof(uint64_t), 0U, 0U, 0U});
    SyncFunc<HardEvent::MTE3_S>();
}
```

- 把 8B flag 写到 peer 窗口（`WindowIn(peer)` 是映射的 peer 窗口地址）。
- **为什么要 MTE3 而不是标量写**：注释 L629-630——peer 窗口是 RDMA 映射的远端地址，标量 store 不走 MTE 管线，写序无保证；用 doorbell UB 中转 + MTE3 保证顺序与可见性。

### 13.12.3 CopyBaseAckControl（L638-653）

```cpp
__aicore__ inline void CopyBaseAckControl(__gm__ uint8_t *dst, const BaseAckControlMeta &control)
{
    initUb_->SetValue(0U, control.serverMaxRows);
    initUb_->SetValue(1U, control.ingressOffsetLo);
    initUb_->SetValue(2U, control.ingressOffsetHi);
    initUb_->SetValue(3U, control.payloadBytesLo);
    initUb_->SetValue(4U, control.payloadBytesHi);
    initUb_->SetValue(5U, 0); initUb_->SetValue(6U, 0); initUb_->SetValue(7U, 0);
    SyncFunc<HardEvent::S_MTE3>();
    GlobalTensor<int32_t> dstTensor;
    dstTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(dst));
    DataCopyPad(dstTensor, *initUb_, DataCopyExtParams{1U, sizeof(BaseAckControlMeta), 0U, 0U, 0U});
    SyncFunc<HardEvent::MTE3_S>();
}
```

- 把 BaseAckControlMeta（32B，5 个有效字段 + reserved[3]）填进 initUb_ 前 8 个 int32，一次 DataCopyPad 32B 写窗口。
- 字段 = `serverMaxRows | ingressOffsetLo/Hi | payloadBytesLo/Hi`（13.16 会详述每个字段来源）。

### 13.12.4 CopyWindowBytes（L655-674）

```cpp
__aicore__ inline void CopyWindowBytes(__gm__ uint8_t *src, __gm__ uint8_t *dst, uint64_t bytes)
{
    for (uint64_t offset = 0; offset < bytes;) {
        const uint32_t count = static_cast<uint32_t>(min(kAggregateCopyTileBytes, bytes - offset));
        GlobalTensor<uint8_t> srcTensor;
        srcTensor.SetGlobalBuffer(src + offset);
        const DataCopyExtParams copyParams{1U, count, 0U, 0U, 0U};
        const DataCopyPadExtParams<uint8_t> padParams{false, 0U, 0U, 0U};
        DataCopyPad(*aggregateCopyUb_, srcTensor, copyParams, padParams);
        // GM -> UB -> GM 没有 V 段，必须等 MTE2 完成再启动 MTE3；只用 MTE2_V 会让
        // UB->GM 与载入竞争，把 UB 里的上一轮内容写出去。
        SyncFunc<HardEvent::MTE2_MTE3>();
        GlobalTensor<uint8_t> dstTensor;
        dstTensor.SetGlobalBuffer(dst + offset);
        DataCopyPad(dstTensor, *aggregateCopyUb_, copyParams);
        SyncFunc<HardEvent::MTE3_S>();
        offset += count;
    }
}
```

- GM→UB→GM 的窗口间搬运（本地窗口到本地窗口，或本窗口到映射 peer 窗口）。
- **关键同步 `MTE2_MTE3`**：注释 L665-666 说明——这个流水**没有 V 段**（纯搬运），必须等 MTE2 读完再放 MTE3 写；若只等 `MTE2_V`，UB→GM 会与下一次载入竞争，**把 UB 里上一轮的内容写出去**（数据错乱）。
- 60KB 瓦片分片，覆盖任意字节数（640B/384B/928544B…）。

**四原语的关系**：`CopyWindowBytes` 搬"数据块"，`CopyWindowFlag` 搬"8B flag"，`CopyBaseAckControl` 搬"32B 控制头"，`Wait` 读 flag。它们组合出阶段 6-13 的全部窗口通信。

---

## 13.13 PublishCountControls（L675-756）：阶段 6，发送计数给目标 server

### 13.13.1 全局视角

本 rank 是源（source），要告诉**每个目标 server**："我发给你多少 packet、每个专家多少 member、我的返回基址在哪"。信息通过 `CountControl`（32B 头 + 计数数组）放进目标 server 的同号卡的窗口。

- **同号卡**：目标 server s 里，与"本 rank 的 rankInServer 相同"的那张卡。因为窗口是按 `[targetServer][sourceRank]` 排的 lane（08 章），目标 server 必须有一张卡来"接"源 server 发来的数据——它就是 proxy。
- 发送走 RDMA write（WQE+doorbell，10 章 `PostRdmaSend`）；`source==target`（server 内）时本地拷贝。

### 13.13.2 代码逐段

```cpp
auto *out = (__gm__ uint8_t *)comm_.WindowOut(info_.epRankId);
const uint32_t aiv = GetBlockIdx();
const uint32_t aivNum = info_.aivNum == 0U ? 1U : info_.aivNum;
cacheReadInvalidate(plan_ + info_.packetCountOffset, info_.serverNum * sizeof(int32_t));
cacheReadInvalidate(plan_ + info_.expertCountOffset, info_.serverNum * expertsPerServer_ * sizeof(int32_t));

for (uint32_t target = aiv; target < info_.serverNum; target += aivNum) {
    DrainPoint(701U, target);
    const uint64_t off = ControlLaneOffset(layout_, info_.epWorldSize, info_.epRankId, target);
    auto *payload = out + off;
    CountControlMeta meta{};
    for (uint32_t i = 0; i < 7U; ++i) {
        meta.padding[i] = 0U;
    }
    uint32_t returnBase = 0U;
    for (uint32_t preceding = 0U; preceding < target; ++preceding) {
        returnBase += static_cast<uint32_t>(plan_[info_.packetCountOffset + preceding]);
    }
    meta.sourceReturnBase = returnBase;
    StorePlanValue(p.sourceReturnBase + target, static_cast<int32_t>(returnBase));

    auto *entry = (__gm__ uint32_t *)(payload + CountControlDataOffset());
    entry[0] = static_cast<uint32_t>(plan_[info_.packetCountOffset + target]);
    for (uint32_t e = 0U; e < expertsPerServer_; ++e) {
        entry[1 + e] = static_cast<uint32_t>(plan_[info_.expertCountOffset + target * expertsPerServer_ + e]);
    }
    const uint64_t flagOff = ControlFlagOffset(layout_, info_.epWorldSize, info_.epRankId, target);
    *(__gm__ uint64_t *)(out + flagOff) = ComposeFlag(info_.epoch, Phase::CONTROL_COUNT_READY);
    cacheWriteThrough((__gm__ uint8_t *)(out + flagOff), sizeof(uint64_t));
    cacheWriteThrough((__gm__ uint8_t *)payload, layout_.controlStride);
    const uint32_t proxyRank = target * info_.ranksPerServer + info_.rankInServer;
    auto *in = (__gm__ uint8_t *)comm_.WindowIn(proxyRank);
    auto *dst = in + off;
    auto *remoteFlag = in + flagOff;
    if (proxyRank == info_.epRankId) {
        // 同 server：本地拷贝，调试时可把 peer 地址暴露出来。
        CopyWindowBytes(payload, dst, layout_.controlStride);
#if DEEPEP_LAYERED_DEBUG_LOG
        SyncFunc<HardEvent::MTE3_S>();
#endif
    } else {
        if (!comm_.PostRdmaSend(payload, dst, proxyRank, layout_.controlStride, *doorbell_, *head_)) {
            DrainPoint(705U, proxyRank);
        }
    }
    if (proxyRank == info_.epRankId) {
        CopyWindowFlag(remoteFlag, ComposeFlag(info_.epoch, Phase::CONTROL_COUNT_READY));
    } else {
        comm_.PostReadyFlag((GM_ADDR)(out + flagOff), (GM_ADDR)remoteFlag, proxyRank, *doorbell_, *head_);
        DrainPoint(706U, proxyRank);
    }
}
```

**逐行**：

1. **cacheReadInvalidate**：阶段 4/5 刚写过 plan 的 packetCount/expertCount，读前失效 L2。
2. **lane 与 payload**：`off = ControlLaneOffset = (target·world + self)·controlStride`（plan.h L481-485），`payload=out+off`。以 bs=64 为例：`off = (target·32+self)·640`。
3. **CountControlMeta**：`sourceReturnBase` = **排在本 target 之前的 server 的 packet 数之和**。为什么？返回时，peer 需要知道"源 rank 发来的 packet 在 reverse 区里的基址"，而 reverse 是按 `[sourceServer][packet]` 顺序排的（阶段 13 用），所以 base = Σ 前序 server 的 packet 数。同时也写 plan 的 `sourceReturnBase`。
4. **entry 数组**：`payload+32`（`CountControlDataOffset()=32`）起，先写本 target 的 packetCount，再写本 target 的 expertsPerServer_=128 个 expertCount。
5. **flag 本地先写**：`out+flagOff` 写 `ComposeFlag(epoch, CONTROL_COUNT_READY)`，然后 cacheWriteThrough——**为什么先写本地再发远端？** 因为 peer 的 flag 是另一条路径（PostReadyFlag 的 WQE 读的是本窗口这个词）。注释 L719-720：必须先把本地 flag 词直写可见，PostReadyFlag 发出去时网卡才能读到它。
6. **proxyRank = target·rps + rankInServer**：目标 server 内的同号卡。
7. **数据发送**：proxyRank==self 时本地 `CopyWindowBytes`（同 server，避免 RDMA 自环），否则 `PostRdmaSend(payload, dst, proxyRank, controlStride, ...)`。失败 DrainPoint(705)。**dst 是 peer 窗口的远端虚地址**（A3：`rdmaContext_->ipcBuffer[rank]` + off，见 10 章）。
8. **flag 发送**：本地 `CopyWindowFlag` 或 `PostReadyFlag`（8B 的 PostRdmaSend，flag 绝不与数据同 WQE——已证实）。

**工作例**：rank 0（server0），target=0 的 payload 发往 rank 0（self）→ 本地拷贝；target=1 发往 rank 16（server1 同号卡 rankInServer=0）。

---

## 13.14 AggregateServerCounts（L758-831）：阶段 7，proxy 聚合计数

### 13.14.1 全局视角

现在本 rank 是 **proxy**（proxyInServer = rankInServer）：收齐**所有 server 的源 rank（同号卡）发来的计数**，按 **owner**（本 server 内 16 张卡）聚合，写进每张 owner 卡的窗口。

每张 source 卡发的 CountControl 的 entry 是 `[packetCount, expertCount[0..127]]`，其中 expertCount 的 128 个槽对应**整个目标 server 的专家**。而每个 owner 只关心其中 8 个（`owner·8 .. owner·8+7`）。所以 proxy 要做的是：**转置**——把"按 source 组织"的计数变成"按 owner 组织"。

### 13.14.2 代码逐段

```cpp
auto *in = (__gm__ uint8_t *)comm_.WindowIn(info_.epRankId);
auto *out = (__gm__ uint8_t *)comm_.WindowOut(info_.epRankId);
const uint32_t proxyInServer = info_.rankInServer;
for (uint32_t sourceServer = 0U; sourceServer < info_.serverNum; ++sourceServer) {
    const uint32_t source = proxyInServer + sourceServer * info_.ranksPerServer;
    const uint64_t flagOff = ControlFlagOffset(layout_, info_.epWorldSize, source, sourceServer_);
    DrainPoint(801U, source);
    auto *f = (__gm__ uint64_t *)(in + flagOff);
    Wait(f, ComposeFlag(info_.epoch, Phase::CONTROL_COUNT_READY));
}
SyncAll<true>();
DrainPoint(802U, 0U);

for (uint32_t ownerInServer = aiv; ownerInServer < info_.ranksPerServer; ownerInServer += aivNum) {
    auto *aggregate = out + ProxyAggregateStageOffset(layout_, ownerInServer);
    for (uint32_t sourceServer = 0U; sourceServer < info_.serverNum; ++sourceServer) {
        const uint32_t source = proxyInServer + sourceServer * info_.ranksPerServer;
        const uint64_t lane = ControlLaneOffset(layout_, info_.epWorldSize, source, sourceServer_);
        auto *payload = in + lane;
        cacheReadInvalidate(payload, layout_.controlStride);
        auto *counts = (__gm__ int32_t *)(payload + CountControlDataOffset() + sizeof(uint32_t));
        for (uint32_t localExpert = 0U; localExpert < localExperts_; ++localExpert) {
            const uint32_t expert = ownerInServer * localExperts_ + localExpert;
            *(__gm__ int32_t *)(aggregate + ProxyOwnerCountOffset(sourceServer, localExpert, localExperts_)) =
                counts[expert];
        }
    }
    cacheWriteThrough((__gm__ uint8_t *)aggregate, layout_.proxyAggregateStride);

    const uint32_t owner = sourceServer_ * info_.ranksPerServer + ownerInServer;
    auto *ownerWindow = (__gm__ uint8_t *)comm_.WindowIn(owner);
    // blockBytes=32 与 cache line 对齐，aggregate 是 128B（proxyAggregateStride=128）
    constexpr uint32_t blockBytes = 32U;
    const uint32_t blockCount = layout_.proxyAggregateStride / blockBytes;
    for (uint32_t block = 0; block < blockCount; ++block) {
        const uint64_t byteOffset = static_cast<uint64_t>(block) * blockBytes;
        auto *dst = ownerWindow + ProxyAggregateOffset(layout_, proxyInServer) + byteOffset;
        GlobalTensor<uint8_t> srcTensor;
        srcTensor.SetGlobalBuffer(aggregate + byteOffset);
        DataCopyPad(*aggregateCopyUb_, srcTensor, DataCopyExtParams{1U, blockBytes, 0U, 0U, 0U}, ...);
        SyncFunc<HardEvent::MTE2_MTE3>();
        GlobalTensor<uint8_t> dstTensor;
        dstTensor.SetGlobalBuffer(dst);
        DataCopyPad(dstTensor, *aggregateCopyUb_, DataCopyExtParams{1U, blockBytes, 0U, 0U, 0U}, ...);
        SyncFunc<HardEvent::MTE3_S>();
    }
    auto *flag = (__gm__ uint64_t *)(ownerWindow + ProxyAggregateFlagOffset(layout_, proxyInServer));
    CopyWindowFlag(flag, ComposeFlag(info_.epoch, Phase::SERVER_FANOUT_DONE));
}
```

**逐行**：

1. **等待所有 sourceServer 的 CONTROL_COUNT_READY**：`source = proxyInServer + sourceServer·rps` 是"server s 里 rankInServer 号卡"——即从 server 0 和 server 1 发来的计数都要到齐。flag 位置 `ControlFlagOffset(world, source, sourceServer_)` 与阶段 6 写的位置**对称**：阶段 6 写 `(target·world+self)`，阶段 7 读 `(sourceServer_·world+source)`，在 `target=sourceServer_`、`self=source` 时重合。✓（这也验证了 flag 公式的自洽。）
2. **SyncAll**：所有 AIV 都等到了 flag，才允许开始读 payload（防止某 AIV 先读而另一 AIV 还没等到就退出流水）。
3. **按 owner 分核**：48 核分摊 16 个 owner。`aggregate = out + ProxyAggregateStageOffset(ownerInServer)` = `proxyAggregateStageOffset + ownerInServer·proxyAggregateStride` = `98304 + owner·128`。
4. **转置写**：`expert = owner·8 + localExpert`；`aggregate[ProxyOwnerCountOffset(sourceServer, localExpert, localExperts)] = counts[expert]`。即把源卡计数里"第 owner 个 8 专家块"抽出来，放进本 owner 的 128B 聚合片（按 `[sourceServer][localExpert]` 排，stride 见 plan.h L513-517）。
5. **cacheWriteThrough(aggregate, 128)**：聚合片直写可见。
6. **分发到 owner 窗口**：`owner = sourceServer_·rps + ownerInServer`（本 server 内的 owner 卡）；把聚合片拷到 `ownerWindow + ProxyAggregateOffset(proxyInServer)` = `100352 + proxyInServer·128`。**用 32B 块 + MTE2_MTE3**：注释 L814-816——块尺寸 32B 与 cache line 对齐，128B 切成 4 块。这里用的是 raw DataCopyPad 而非 CopyWindowBytes，因为单块 32B 更小、避免一次搬 128B 的 UB 占用，且两次 SyncFunc 保证不竞争。
7. **CopyWindowFlag(SERVER_FANOUT_DONE)**：告诉 owner 卡"我的聚合片已就绪"。

**转置的意义**：经过阶段 7，每个 owner 卡的窗口里有 `[proxyInServer][sourceServer][localExpert]` 的 16×2×8 计数矩阵（每个 proxy 一块）。阶段 8 的 owner 读这个矩阵就能算出自己 8 个专家的总行数。

---

## 13.15 ApplyProxyAggregatesToOwner（L833-887）：阶段 8，owner 算行基

### 13.15.1 全局视角

本 rank 作 owner：收齐 16 个 proxy 的聚合片，为**自己的 8 个本地专家**算两件事：

- `localExpertCount[local]`：该专家的**总接收行数**（所有 source 卡之和）；
- `localExpertOffset[local]`：该专家在紧凑 recv_x 里的**起始行**（前面专家的行数累计，且按 alignment 对齐）。

同时把**每个 proxy 的 stage 表**（`[sourceServer][localExpert]` 的行偏移，供阶段 9 切片用）写进自己的 out 窗口。

### 13.15.2 代码逐段

```cpp
auto *own = (__gm__ uint8_t *)comm_.WindowIn(info_.epRankId);
auto *out = (__gm__ uint8_t *)comm_.WindowOut(info_.epRankId);
const uint32_t aiv = GetBlockIdx();
for (uint32_t proxy = aiv; proxy < info_.ranksPerServer; proxy += aivNum) {
    auto *flag = (__gm__ uint64_t *)(own + ProxyAggregateFlagOffset(layout_, proxy));
    Wait(flag, ComposeFlag(info_.epoch, Phase::SERVER_FANOUT_DONE));
}
SyncAll<true>();
DrainPoint(902U, 0U);

if (aiv == 0U) {
    uint32_t ownerRows = 0U;
    int32_t physicalOffset = 0;
    const uint32_t alignment = info_.expertAlignment == 0U ? 1U : info_.expertAlignment;
    for (uint32_t local = 0U; local < localExperts_; ++local) {
        int32_t running = 0;
        for (uint32_t sourceServer = 0U; sourceServer < info_.serverNum; ++sourceServer) {
            for (uint32_t proxy = 0U; proxy < info_.ranksPerServer; ++proxy) {
                auto *stage = out + BaseAckStageOffset(layout_, proxy, sourceServer);
                *(__gm__ int32_t *)(stage + static_cast<uint64_t>(local) * sizeof(int32_t)) = running;
                auto *counts = own + ProxyAggregateOffset(layout_, proxy);
                running += *(__gm__ int32_t *)(counts + ProxyOwnerCountOffset(sourceServer, local, localExperts_));
            }
        }
        plan_[info_.localExpertCountOffset + local] = running;
        plan_[info_.localExpertOffset + local] = physicalOffset;
        const uint32_t alignedRows = (static_cast<uint32_t>(running) + alignment - 1U) / alignment * alignment;
        recv_[local] = static_cast<int32_t>(alignedRows);
        ownerRows += static_cast<uint32_t>(running);
        physicalOffset += static_cast<int32_t>(alignedRows);
    }
    for (uint32_t proxy = 0U; proxy < info_.ranksPerServer; ++proxy) {
        *(__gm__ uint32_t *)(out + BaseAckStageOwnerRowsOffset(layout_, proxy)) = ownerRows;
    }
    cacheWriteThrough(out + BaseAckStageOffset(layout_, 0U, 0U), layout_.baseAckStageBytes);
    cacheWriteThrough(reinterpret_cast<__gm__ uint8_t *>(plan_ + info_.localExpertCountOffset), localExperts_ * sizeof(int32_t));
    cacheWriteThrough(reinterpret_cast<__gm__ uint8_t *>(plan_ + info_.localExpertOffset), localExperts_ * sizeof(int32_t));
    cacheWriteThrough(reinterpret_cast<__gm__ uint8_t *>(recv_), localExperts_ * sizeof(int32_t));
}
```

**逐行**：

1. **等待 16 个 proxy 的聚合片**：`own + ProxyAggregateFlagOffset(proxy)`（阶段 7 写的 flag 位置，`proxyAggregateFlagOffset + proxy·8`）。
2. **SyncAll + 仅 AIV0**：聚合读全是 GM 标量循环，只让 AIV0 干。
3. **双循环算 running**：对每个 localExpert，遍历 (sourceServer, proxy) 的 2×16 组合：
   - `stage = out + BaseAckStageOffset(proxy, sourceServer)` = `baseAckStageOffset + proxy·384 + sourceServer·128`；
   - 先写 `stage[local] = running`（**当前已累计的行数 = 该 (proxy,source) 切片里 local 专家的起始行**，即"第几个 member 起属于这个 source 卡"）；
   - 再加 `counts[ProxyOwnerCountOffset(sourceServer, local, 8)]` = 该 proxy 处记录的、来自 source 卡的 local 专家 member 数。
   - 于是 running 依次累加 16×2 个值，stage 的 16×2 个切片各记一个"前缀行基"。
4. **写 plan**：`localExpertCount[local]=running`（总行数）、`localExpertOffset[local]=physicalOffset`（紧凑偏移）。
5. **对齐**：`alignedRows = AlignUp(running, alignment)`，`alignment = expertAlignment==0 ? 1 : expertAlignment`。`recv_[local]=alignedRows`、`ownerRows += running`、`physicalOffset += alignedRows`。**为什么 recv_ 存对齐后的行数而 ownerRows 用未对齐的 running？** recv_ 是"要告诉 dispatch/combine 这个专家占多少行"——必须按 alignment 对齐（否则各 rank 的 recv_x 布局不一致，combine 对不齐）；ownerRows 是"总共多少 member"，用于 BaseAck 的 serverMaxRows 语义（精确 member 总数）。
6. **写 stage ownerRows**：`out + BaseAckStageOwnerRowsOffset(proxy) = baseAckStageOffset + proxy·384 + 256`，每个 proxy 切片写总行数（阶段 11 的 serverMaxRows 数据来源）。
7. **四个 cacheWriteThrough**：stage 区、plan 两个 section、recv_ 全部直写可见（recv_ 是 `recvTokensPerExpert` 输出张量，下游 combine 要读）。

**为什么 ownerRows 只在一处、stage 却按 (proxy, sourceServer) 写全？** stage 表是给阶段 9/11 做**矩阵切片**用的：每个 proxy 只拿自己那 384B 切片（`baseAckStageProxyStride`）发出去，切片里含 2 个 source 的 8 个 local 行基 + ownerRows。全表写全后，proxy 只读自己那份。

---

## 13.16 Fanout / Wait / Assemble（L889-1005）：阶段 9-11

这三个阶段在 proxy 侧把"每 owner 算的行基表"组装成"完整 ack lane"。

### 13.16.1 FanoutBaseAckSlicesToProxies（L889-911）：阶段 9

```cpp
auto *out = (__gm__ uint8_t *)comm_.WindowOut(info_.epRankId);
for (uint32_t proxyInServer = proxyBegin; proxyInServer < proxyEnd; ++proxyInServer) {
    const uint32_t proxy = sourceServer_ * info_.ranksPerServer + proxyInServer;
    auto *proxyWindow = (__gm__ uint8_t *)comm_.WindowIn(proxy);
    CopyWindowBytes(out + BaseAckStageOffset(layout_, proxyInServer, 0U),
                    proxyWindow + BaseAckFanoutOwnerOffset(layout_, info_.rankInServer),
                    layout_.baseAckStageProxyStride);
    CopyWindowFlag((__gm__ uint64_t *)(proxyWindow + BaseAckFanoutFlagOffset(layout_, info_.rankInServer)),
                   ComposeFlag(info_.epoch, Phase::SERVER_FANOUT_DONE));
}
```

- 本 rank 是 owner，把自己的 stage 表中 **proxyInServer 那份 384B 切片**（`baseAckStageProxyStride`）拷进 proxy 卡的 `BaseAckFanoutOwnerOffset(rankInServer)` = `108672 + rankInServer·384`。
- 每个 owner 只发**自己的那份**；proxy 会收到本 server 内 16 个 owner 各一份，按 `[ownerInServer]` 排布在 fanout 区。
- 写完发 `SERVER_FANOUT_DONE` flag（fanout flag 区 `114816 + rankInServer·8`）。

**为什么是"每个 owner→每个 proxy 各发一份"的 16×16 全连接？** ack lane 需要每个 owner 的行基矩阵（16×8 专家），而组装在 proxy 侧做，所以每个 proxy 必须拿到所有 owner 的切片。

### 13.16.2 WaitAllBaseAckSlices（L913-924）：阶段 10

```cpp
for (uint32_t owner = aiv; owner < info_.ranksPerServer; owner += aivNum) {
    Wait((__gm__ uint64_t *)(own + BaseAckFanoutFlagOffset(layout_, owner)),
         ComposeFlag(info_.epoch, Phase::SERVER_FANOUT_DONE));
}
```

- proxy 等 16 个 owner 的 fanout 切片到齐。`own` = 本 rank 的 WindowIn。

### 13.16.3 AssembleBaseAcksAtProxies（L926-1005）：阶段 11

```cpp
const auto p = MakePlanLayout(...);
cacheReadInvalidate(plan_ + p.outboundTotalBytes, 2 * sizeof(int32_t));
const uint64_t outboundBytes = (uint32_t)plan_[p.outboundTotalBytes] | ((uint64_t)(uint32_t)plan_[p.outboundTotalBytes+1] << 32U);
for (uint32_t sourceServer = aiv; sourceServer < info_.serverNum; sourceServer += aivNum) {
    const uint32_t sourceRank = sourceServer * info_.ranksPerServer + info_.rankInServer;
    auto *ack = out + BaseAckLaneOffset(layout_, info_.epWorldSize, sourceRank, sourceServer_);
    uint32_t serverMaxRows = 0U;
    for (uint32_t owner = 0U; owner < info_.ranksPerServer; ++owner) {
        auto *ownerRowsAddr = in + BaseAckFanoutOwnerRowsOffset(layout_, owner);
        cacheReadInvalidate(ownerRowsAddr, sizeof(uint32_t));
        serverMaxRows = max(serverMaxRows, *ownerRowsAddr);
    }
    BaseAckControlMeta control{};
    control.serverMaxRows = serverMaxRows;
    uint64_t ingressBase = outboundBytes;
    for (uint32_t preceding = 0U; preceding < sourceServer; ++preceding) {
        // 计算前序 server 的 batch 字节数，累加到 ingressBase
        ingressBase += AlignUp64(DispatchBatchPayloadBytes(packetCount, memberCount, info_.recordStride));
    }
    // 当前 server 的 payloadBytes
    const uint64_t payloadBytes = DispatchBatchPayloadBytes(packetCount, memberCount, info_.recordStride);
    StorePlanValue(p.recvIngressBase + 2U * sourceServer, (int32_t)ingressBase);
    StorePlanValue(p.recvIngressBase + 2U * sourceServer + 1U, (int32_t)(ingressBase >> 32U));
    StorePlanValue(p.recvIngressBytes + 2U * sourceServer, (int32_t)payloadBytes);
    StorePlanValue(p.recvIngressBytes + 2U * sourceServer + 1U, (int32_t)(payloadBytes >> 32U));
    control.ingressOffsetLo/Hi = ingressBase; control.payloadBytesLo/Hi = payloadBytes;
    CopyBaseAckControl(ack, control);
    for (uint32_t owner = 0; owner < info_.ranksPerServer; ++owner) {
        auto *slice = in + BaseAckFanoutSliceOffset(layout_, owner, sourceServer);
        const uint64_t dstOffset = (uint64_t)owner * localExperts_ * sizeof(int32_t);
        CopyWindowBytes(slice, ack + sizeof(BaseAckControlMeta) + dstOffset, localExperts_ * sizeof(int32_t));
    }
}
```

**为什么这里能算 ingress（接收侧偏移）？** 本 rank 是 proxy，它的窗口 **in** 里有所有 source 卡发来的 CountControl（阶段 6 写入、阶段 7 读过）。其中 `packetCount`/`memberCount`（各 source 卡发给目标 server 的量）决定 dispatch 会给本 server 发多少字节。而本 server 的 payload 区（dispatchPayload，见 08 章）是**从本 rank 的 outboundTotalBytes 之后紧凑排布**的——注释 L952-954 说得很清楚：ingress 紧跟实际 outbound 字节之后，而不是按最坏情况每 server 预留。

- `outboundBytes`：本 rank 的 outbound 总量（阶段 5 写的 `outboundTotalBytes`），是**本地 payload 区已用部分**。
- `ingressBase`：从 outboundBytes 起步，对每个排在 sourceServer 之前的 server（preceding），加上它 batch 的字节数（`DispatchBatchPayloadBytes`，用**它的 packetCount/memberCount** 精确算）。于是 `ingressBase` = 本 server（sourceServer）的数据在**对方 rank** payload 区里的写入起点。
- `payloadBytes`：当前 server 的 batch 字节。
- **注意**：`ingressBase` 和 `payloadBytes` 是**64 位**（累加可能超 4GB，虽然实际小），所以 lo/hi 分存进 plan 和 BaseAckControlMeta。
- `BaseAckControlMeta{serverMaxRows, ingressOffsetLo/Hi, payloadBytesLo/Hi}` 写进 ack lane 头 32B。
- 然后 `[owner][localExpert]` 行基矩阵：对每个 owner，把 fanout 切片（阶段 9 拷来的 `BaseAckFanoutSliceOffset(owner, sourceServer)` = `BaseAckFanoutOwnerOffset(owner)+sourceServer·128`）拷进 `ack + 32 + owner·8·4`。

**组装后 ack lane 布局**：

```
ack lane (640B):
  [0..31]   BaseAckControlMeta（serverMaxRows, ingressLo/Hi, payloadLo/Hi）
  [32..]    [owner0][8 local experts] [owner1][8] ... [owner15][8]   ← 16×8×4B = 512B
```

`BaseAckOwnerExpertOffset(owner, local, 8) = 32 + (owner·8+local)·4` 正好对上（plan.h L414-419）。

**工作例**（满载）：
- sourceServer=0：ingressBase = outboundBytes + 0 = 1857088；payloadBytes = 928544。
- sourceServer=1：ingressBase = 1857088 + 928544 = **2785632**；payloadBytes = 928544。
- 写 plan：`recvIngressBase+0 = 1857088`、`recvIngressBase+2 = 2785632`、`recvIngressBytes+0 = 928544`、`recvIngressBytes+2 = 928544`。

---

## 13.17 PublishBaseAcksFromProxies（L1007-1050）：阶段 12

把组装好的 ack lane RDMA 发回源 rank（对应 sourceServer 里的同号卡）。

```cpp
for (uint32_t sourceServer = aiv; sourceServer < info_.serverNum; sourceServer += aivNum) {
    const uint32_t source = sourceServer * info_.ranksPerServer + info_.rankInServer;
    auto *ack = out + BaseAckLaneOffset(layout_, info_.epWorldSize, source, sourceServer_);
    auto *sin = (__gm__ uint8_t *)comm_.WindowIn(source);
    auto *dst = sin + BaseAckLaneOffset(layout_, info_.epWorldSize, source, sourceServer_);
    if (source == info_.epRankId) {
        CopyWindowBytes(ack, dst, layout_.baseAckStride);
    } else {
        if (!comm_.PostRdmaSend(ack, dst, source, layout_.baseAckStride, *doorbell_, *head_)) {
            DrainPoint(1304U, source);
        }
    }
    auto *flag = (__gm__ uint64_t *)(out + BaseAckFlagOffset(layout_, info_.epWorldSize, source, sourceServer_));
    *flag = ComposeFlag(info_.epoch, Phase::CONTROL_BASE_READY);
    cacheWriteThrough((__gm__ uint8_t *)flag, sizeof(uint64_t));
    auto *remoteFlag = (__gm__ uint64_t *)(sin + BaseAckFlagOffset(layout_, info_.epWorldSize, source, sourceServer_));
    if (source == info_.epRankId) {
        CopyWindowFlag(remoteFlag, *flag);
    } else {
        comm_.PostReadyFlag((GM_ADDR)flag, (GM_ADDR)remoteFlag, source, *doorbell_, *head_);
        DrainPoint(1305U, source);
    }
}
```

- **ack 目标 = 源 rank 自己的窗口**：`dst = sin + BaseAckLaneOffset(world, source, sourceServer_)`。这里 `BaseAckLaneOffset` 的 `(targetServer·world + sourceRank)` 在**源 rank 的窗口**里定位：源 rank 看自己是 target（接收方）时，`targetServer=sourceServer_`、`sourceRank=source`，位置与阶段 13 的读一致。
- 数据走 `PostRdmaSend(640B)` 或本地拷贝；flag 走 PostReadyFlag / CopyWindowFlag（`CONTROL_BASE_READY`）。
- 与阶段 6 相同的关键顺序：**先写本地 flag + cacheWriteThrough，再 PostReadyFlag**（注释 L1037-1039）——网卡读本窗口这个词时必须看到已直写的值。

---

## 13.18 ApplyAllReturnedRowBases（L1051-1158）：阶段 13，回填行号

### 13.18.1 total_ 与 globalCombineRows

```cpp
if (aiv == 0U) {
    int32_t total = 0;
    for (uint32_t i = 0; i < localExperts_; ++i) total += recv_[i];
    total_[0] = total;
    cacheWriteThrough((__gm__ uint8_t *)total_, sizeof(int32_t));
}
```

- `total_`（expertTotalCount 输出）= 8 个专家对齐行数之和（`recv_[i]` 是对齐后的，阶段 8 存的）。这是**本 rank 将收到的总行数**，dispatch 用它做 recv_x 的分配量。

### 13.18.2 等待并读取各 target 的 ack

```cpp
uint32_t localMaxRows = 0U;
for (uint32_t target = aiv; target < info_.serverNum; target += aivNum) {
    auto *f = (__gm__ uint64_t *)(self + BaseAckFlagOffset(layout_, info_.epWorldSize, info_.epRankId, target));
    Wait(f, ComposeFlag(info_.epoch, Phase::CONTROL_BASE_READY));
    auto *ack = self + BaseAckLaneOffset(layout_, info_.epWorldSize, info_.epRankId, target);
    cacheReadInvalidate(ack, layout_.baseAckStride);
    auto *control = (__gm__ BaseAckControlMeta *)ack;
    StorePlanValue(p.sendIngressBase + 2U * target, (int32_t)control->ingressOffsetLo);
    StorePlanValue(p.sendIngressBase + 2U * target + 1U, (int32_t)control->ingressOffsetHi);
    StorePlanValue(p.sendIngressBytes + 2U * target, (int32_t)control->payloadBytesLo);
    StorePlanValue(p.sendIngressBytes + 2U * target + 1U, (int32_t)control->payloadBytesHi);
    localMaxRows = max(localMaxRows, control->serverMaxRows);
}
workspace_[MaxRowsScratch(aiv)] = (int32_t)localMaxRows;
cacheWriteThrough((__gm__ uint8_t *)(workspace_ + MaxRowsScratch(aiv)), sizeof(int32_t));
SyncAll<true>();
```

- **等待 CONTROL_BASE_READY**：flag 位置 `BaseAckFlagOffset(world, self, target)` = `baseAckFlagOffset + (target·world+self)·128`——**与阶段 12 写的 flag 位置对称**（阶段 12 写 `(sourceServer_·world+source)`，这里 target 遍历 server，`source=self`，在 `target=sourceServer_` 时重合）。
- 读出 `BaseAckControlMeta`：`ingressOffset` = 对方算好的**发送到对端 proxy 的偏移/长度**，写进 plan 的 `sendIngressBase/sendIngressBytes`（dispatch 用）。`serverMaxRows` = 目标 server 的**最大精确 member 数**。
- 每核取自己的 `localMaxRows`（max over targets），存进 workspace 的 `MaxRowsScratch(aiv)`（13.4 的第 4 区），SyncAll 后 AIV0 汇总。

### 13.18.3 globalCombineRows

```cpp
if (aiv == 0U) {
    uint32_t globalMaxRows = 0U;
    for (uint32_t worker = 0U; worker < aivNum; ++worker) {
        auto *value = workspace_ + MaxRowsScratch(worker);
        cacheReadInvalidate((__gm__ uint8_t *)value, sizeof(int32_t));
        globalMaxRows = max(globalMaxRows, (uint32_t)*value);
    }
    auto *header = (__gm__ PlanHeader *)plan_;
    header->globalCombineRows = globalMaxRows;
    cacheWriteThrough((__gm__ uint8_t *)&header->globalCombineRows, sizeof(uint32_t));
}
```

- AIV0 跨 48 个 worker 取 max，写 plan 头的 `globalCombineRows`。**这是"全 rank 一致的最大行数"**，combine 据此对齐轮数（08 章）。注意 max 是在**本 rank 内的 48 个 AIV 的 localMaxRows** 上取的——localMaxRows 已经是对所有 target server 的 max，所以 globalCombineRows = 本 rank 所见所有 server 的 max 行数。

### 13.18.4 回填 member 行号

```cpp
const uint32_t packetElements = info_.serverNum * info_.slotsPerServer;   // 2×64=128
const uint32_t begin = packetElements * aiv / aivNum;
const uint32_t end = packetElements * (aiv + 1U) / aivNum;
cacheReadInvalidate(plan_ + info_.packetDescOffset, packetElements * sizeof(SourcePacketDesc));
cacheReadInvalidate(plan_ + info_.memberDescOffset, packetElements * info_.k * sizeof(MemberDesc));
for (uint32_t packet = begin; packet < end; ++packet) {
    const uint32_t target = (packet / info_.slotsPerServer) % info_.serverNum;  // packet/64 % 2
    const uint32_t slot = packet % info_.slotsPerServer;
    const uint32_t token = slot;
    if (token >= info_.bs) continue;
    CopyPlanToUb(info_.packetDescOffset + packet * PacketElements(), *initUb_, sizeof(SourcePacketDesc));
    const uint32_t memberCount = (uint32_t)initUb_->GetValue(2U);
    if (memberCount > info_.k) continue;   // 与 ReduceLocalCounts 相同的防御
    auto *ack = self + BaseAckLaneOffset(layout_, info_.epWorldSize, info_.epRankId, target);
    cacheReadInvalidate(ack, layout_.baseAckStride);
    const uint32_t expertBegin = target * expertsPerServer_;
    for (uint32_t m = 0U; m < memberCount; ++m) {
        const uint32_t mb = info_.memberDescOffset + (packet * info_.k + m) * MemberElements();
        CopyPlanToUb(mb, *initUb_, sizeof(MemberDesc));
        const uint32_t expert = (uint32_t)initUb_->GetValue(0U);
        // 范围守卫：expert 不属于该 packet 的目标 server 时，无符号减法会回绕，
        // owner 变成巨大值，*base 读成任意 GM 地址（507035），因此必须跳过。
        if (expert < expertBegin || expert - expertBegin >= expertsPerServer_) continue;
        const uint32_t expertInServer = expert - expertBegin;
        const uint32_t owner = expertInServer / localExperts_;   // 8 专家一块 → owner 卡
        const uint32_t local = expertInServer % localExperts_;
        auto *base = (__gm__ int32_t *)(ack + BaseAckOwnerExpertOffset(owner, local, localExperts_));
        initUb_->SetValue(1U, initUb_->GetValue(1U) + *base);
        CopyUbToPlan(mb, *initUb_, sizeof(MemberDesc));
    }
}
```

**逐行**：

1. **packet 均分 128 个**（48 核，每核 2-3 个），target/slot/token 解码：`target=(packet/64)%2`、`token=packet%64`（注意 token=slot，因为 plan 按 `[BS][server]` 排）。
2. **`token >= bs` 跳过**：packet 槽按 maxBs 排，本次只有 bs=64，但 plan 容量是 maxBs=64，所以**其实不会有** token≥64……这个检查是**通用性防御**（当 bs<maxBs 时，多出来的 packet 槽是残留/未用）。
3. 读 SourcePacketDesc，`memberCount>k` 跳过（同 13.10 防御）。
4. **ack lane 读取**：`self + BaseAckLaneOffset(world, self, target)`——之前 13.17 阶段 12 写的 ack 就在这。
5. **member 循环**：读 MemberDesc，取 `expert`。
6. **范围守卫**（L1143-1147）：`expert < expertBegin || expert-expertBegin >= expertsPerServer_` 则跳过。注释说明了**真正的 bug 场景**：若 member 的 expert 不属于该 packet 的目标 server，`expert-expertBegin` 无符号回绕成巨大值，`owner` 巨大，`ack+BaseAckOwnerExpertOffset(owner,...)` 就成了任意 GM 地址，读到垃圾值甚至 507035 越界错误。**这是"严谨性"的活例子**：阶段 3 的防御只丢越界 expert（≥256），但**属于另一个 server 的合法 expert**（如 expert 130 但 packet 目标是 server0）必须在这里拦——它来自 13.10 中专家映射的正确性保证，但代码仍防御式检查。
7. `expertInServer = expert - expertBegin`（0..127），`owner = expertInServer/8`、`local = expertInServer%8`：**目标 owner 卡与本地专家号**。
8. `base = ack + BaseAckOwnerExpertOffset(owner, local, 8)` = `ack + 32 + (owner·8+local)·4`——**目标 owner 算好的该专家起始行**。
9. `memberDesc.expertRow = localRow + *base`：`localRow` 是阶段 3/10 算好的"该 member 在此专家内的序号"，加上专家起始行 = **最终全局行号**，写回 plan。
10. 全部完成后，plan 的 memberDesc.expertRow 就是 dispatch 用来写 recv_x 的行号。

---

## 13.19 入口函数（L1187-1265）

```cpp
extern "C" __global__ __aicore__ void notify_dispatch_normal_layered(
    GM_ADDR roceContext, GM_ADDR topkIdx, GM_ADDR recvTokensPerExpert, GM_ADDR layeredPlan,
    GM_ADDR expertTotalCount, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(NotifyDispatchNormalLayeredTilingData);
    // TPipe 必须先于 GET_TILING_DATA 构造：tiling 拷贝通过 GetTPipePtr() 解析 UB staging
    // 缓冲；缓冲池未初始化时拷贝作用于陈旧的 UB 地址，是 507035 类错误（与 bs/topk/
    // expert/hidden/网络均无关）。cam_moe_dispatch_normal_layered 入口同样如此排序。
    TPipe pipe;
    PipeBarrier<PIPE_ALL>();
    PipeBarrier<PIPE_ALL>();
    if (TILING_KEY_IS(23)) {
        PipeBarrier<PIPE_ALL>();
        PipeBarrier<PIPE_ALL>();
        GET_TILING_DATA_WITH_STRUCT(NotifyDispatchNormalLayeredTilingData, data, tiling);
        PipeBarrier<PIPE_ALL>();
        PipeBarrier<PIPE_ALL>();
#ifdef __DAV_C310__
        TBuf hcommUb;
        pipe.InitBuffer(hcommUb, kHcommUbBytes);
#endif
        TBuf rdmaUb;
        pipe.InitBuffer(rdmaUb, 64U);
        TBuf sharedWorkUb;
        pipe.InitBuffer(sharedWorkUb, kSharedWorkUbBytes);
        auto doorbell = rdmaUb.GetWithOffset<uint64_t>(1U, 0U);
        // DataCopyPad 读出侧（UB->GM）要求 32B 对齐；head 不能和 doorbell 挤在同一
        // 32B 块（原来的偏移 16 会让搬运指令访问未对齐的 UB 地址）。
        auto head = rdmaUb.GetWithOffset<uint32_t>(1U, 32U);
        auto initTensor = sharedWorkUb.GetWithOffset<int32_t>(kInitTileElements, 0U);
        auto reduceSrcTensor = sharedWorkUb.GetWithOffset<int32_t>(kReduceTileElements, 0U);
        auto reduceAccTensor = sharedWorkUb.GetWithOffset<int32_t>(kReduceTileElements, kReduceTileBytes);
        auto aggregateCopyTensor = sharedWorkUb.GetWithOffset<uint8_t>(kAggregateCopyTileBytes, 0U);
        auto expertPrefixTensor = sharedWorkUb.GetWithOffset<int32_t>(kMaxPrefixExperts, kReduceTileBytes);
        auto packetPrefixTensor = sharedWorkUb.GetWithOffset<int32_t>(kMaxPrefixServers, kReduceTileBytes + kExpertPrefixBytes);
        auto memberPrefixTensor = sharedWorkUb.GetWithOffset<int32_t>(kMaxPrefixServers, kReduceTileBytes + kExpertPrefixBytes + kServerPrefixBytes);
#ifdef __DAV_C310__
        auto hcommTensor = hcommUb.Get<uint8_t>();
#else
        auto hcommTensor = aggregateCopyTensor;   // A3：hcomm UB 与 aggregateCopy 复用
#endif
        NotifyDispatchNormalLayered op;
        PipeBarrier<PIPE_ALL>();
        PipeBarrier<PIPE_ALL>();
        op.Init(roceContext, topkIdx, layeredPlan, recvTokensPerExpert, expertTotalCount, workspace,
                data.layered, doorbell, head, initTensor, reduceSrcTensor, reduceAccTensor, aggregateCopyTensor,
                hcommTensor, packetPrefixTensor, memberPrefixTensor, expertPrefixTensor);
        PipeBarrier<PIPE_ALL>();
        PipeBarrier<PIPE_ALL>();
        op.Process();
        PipeBarrier<PIPE_ALL>(); PipeBarrier<PIPE_ALL>(); PipeBarrier<PIPE_ALL>(); PipeBarrier<PIPE_ALL>();
        op.DrainPoint(1406U, 0U);
    }
}
```

**逐项**：

1. **签名顺序与 op prototype 一致**（L1187-1194 注释强调）：inputs `roce_context, topk_idx`，outputs `recvTokensPerExpert, layeredPlan, expertTotalCount`，再 `workspace, tiling`。**若调换两个 plan 输出，`plan_` 会指向只有 8 个 int32 的 recvTokensPerExpert 张量，plan 所有偏移（memberDescOffset=948 等）全部越界**，读回垃圾计数——这是注释里点名的经典错误，值得记录。
2. **`TPipe` 必须先于 `GET_TILING_DATA_WITH_STRUCT`**（L1202-1207 注释）：tiling 数据拷贝用 `GetTPipePtr()` 解析 UB staging 缓冲，缓冲池未初始化时是陈旧 UB 地址 → 507035 类错误。**这是 507035 的又一类成因**（与 13.18 的地址回绕成因不同）。
3. **`TILING_KEY_IS(23)`**：必须与 tiling 的 `SetTilingKey(23U)` 一致（12 章）。声明 key 才会让算子编译器生成 `_23` funcEntry，否则只有默认 key-0 入口。
4. **UB 布局**（120KB sharedWorkUb + 64B rdmaUb）：

| Tensor | 类型/元素 | UB 偏移 | 复用关系 |
| --- | --- | --- | --- |
| initTensor | int32[15360] | 0 | 与 reduceSrc/aggregateCopy 重叠（不同阶段用） |
| reduceSrcTensor | int32[15360] | 0 | |
| reduceAccTensor | int32[15360] | 60KB | 归约累加器独占后半 |
| aggregateCopyTensor | u8[61440] | 0 | |
| expertPrefixTensor | int32[1024] | 60KB | 4KB |
| packetPrefixTensor | int32[32] | 60KB+4KB | 128B |
| memberPrefixTensor | int32[32] | 60KB+4KB+128B | 128B |
| doorbell | u64 | 0（rdmaUb） | |
| head | u32 | 32（rdmaUb） | |

- **head 必须放在 32B**（L1230-1233）：DataCopyPad 的 UB 读侧要求 32B 对齐；原偏移 16 会让 doorbell/head 搬运访问未对齐 UB 地址（已证实，源码注释）。doorbell 在 0 占 8B，head 在 32（下一 32B 块）。
- **A3 的 hcommTensor = aggregateCopyTensor**：A3 无 hcomm（`kHcommUbBytes=0`），把 A5 专用 UB 复用给 aggregateCopy——**同一个物理 UB 不同用途分时复用**，是 120KB 预算能塞下这么多张量的原因。
- 5. **`op.Init(...)` 参数顺序**：`(roceContext, topkIdx, layeredPlan, recvTokensPerExpert, expertTotalCount, workspace, data.layered, ...)`——注意与入口签名不同（Init 把 layeredPlan 放在 recvTokensPerExpert 前），因为 Init 内部按形参名绑定，无影响。
- 6. **两两 PipeBarrier 包裹 op.Init/Process**：确保 Init 的 UB 写入与 Process 的读取、以及 tiling 拷贝之间全部排序。
- 7. **DrainPoint(1406U,0U)**：流水末端，前 16 个 AIV 排空 PIPE_ALL。

---

## 13.20 与 08/09/12 章交叉对照与严谨性备注

### 13.20.1 本文件用到的窗口/plan 常量（bs=64 工作例，全部已证实）

| 符号 | 值 | 来源 |
| --- | --- | --- |
| controlStride / controlBytes | 640 / 40960 | 08 章 window_layout（tiling 传入） |
| baseAckStride / baseAckOffset | 640 / 40960 | 08 章 |
| controlFlagOffset / baseAckFlagOffset | 81920 / 90112 | 08 章 |
| proxyAggregateOffset / Stage / Flag | 100352 / 98304 / 102400 | 08 章 |
| proxyAggregateStride | 128 | 08 章 |
| baseAckStageOffset / OwnerRowsOffset / SliceStride / ProxyStride | 102528 / 256 / 128 / 384 | 08 章 |
| baseAckFanoutOffset / OwnerStride / FlagOffset | 108672 / 384 / 114816 | 08 章 |
| dispatchPayloadOffset / capacity | 114944 / 3714176 | 08 章 |
| countSlice_ / packetSlice_ | 256 / 2 | 13.4 |
| countSlicePadded_ / packetSlicePadded_ / memberCountSlicePadded_ | 256 / 32 / 32 | 13.4 |
| counterBytes（workspace 计数区） | 67584 B | 13.4 + 12 章 |
| aivNum | 48 | tiling `GetCoreNumAiv()`（已证实） |
| planElements | 73684 | 09 章 MakePlanLayout（本会话已重算核对） |
| recordStride | 14400 | tiling（h×2+k×4+k×4） |
| DispatchBatchMeta | 32B | plan.h static_assert（**已修正：非 24B**） |
| plan 偏移链 | 32/34/36/164/420/428/436/948/4020/4022/4026/4030/4032/4036/4040/4044/4048/4050/4052/8148/73684 | 09 章（**本会话重算，修正了旧摘要 4024/4030/4036 等错误值**） |

### 13.20.2 三个 507035 成因对照（本文件内）

| 场景 | 位置 | 成因 | 防护 |
| --- | --- | --- | --- |
| member expert 与 packet target 不匹配 | 13.18.4 | 无符号减法回绕 → owner 巨大 → 读任意 GM 地址 | `expert<expertBegin \|\| expert-expertBegin>=expertsPerServer_` 守卫 |
| TPipe 晚于 GET_TILING_DATA | 13.19 | tiling 拷贝用未初始化缓冲池的陈旧 UB 地址 | `TPipe pipe;` 先构造 |
| UB 搬运未对齐 | 13.19 doorbell/head | DataCopyPad 读侧 32B 对齐要求 | head 放 UB 偏移 32 |

### 13.20.3 正确性闭环：flag 位置公式自洽

阶段 6 写 `ControlFlagOffset(world, self, target)`；阶段 7 读 `ControlFlagOffset(world, source, sourceServer_)`，在 `source` 取"server s 同号卡"时与前者重合。阶段 12 写 / 阶段 13 读 `BaseAckFlagOffset` 同理。**同一 flag 槽位由"发送方的 (target=对方, self)" 与 "接收方的 (source=发送方, target=自己)" 双视角指向同一个地址**，这是 flag 协议能工作的根本（已证实，公式见 plan.h L491-500）。

### 13.20.4 已证实 / 推断 / 手算三分类

**已证实（源码/注释/static_assert 直接可证）**：所有常量值、窗口与 plan 偏移、`MakePlanLayout`/`DispatchBatchPayloadBytes`/各 Offset 公式、flag 位置对称性、`kHcommUbBytes=0`（A3）、`aivNum=48`、`counterBytes=67584`、A3 hcommTensor 复用 aggregateCopy、head 32B 对齐、TPipe 顺序要求、13.18 的范围守卫与 13.10 的 memberCount>k 防御、DrainPoint 前 16 AIV。

**推断（无运行时证据，仅从代码结构推导）**：
- `Wait` 无超时：协议假设 peer 必然发来 flag；若 peer 崩溃则死等（host 侧兜底）。
- 满载工作例（928544 / 1857088 / 2785632）基于"每 server 64 packet、512 member"的假设，真实值随 topk 数据变化。
- `expertAlignment` 在 A3 运行配置下的具体值（12 章 InferNotify 不一致处已记录）。

**手算（已重算并三方核对）**：plan 偏移链（MakePlanLayout 逐行重算 ↔ tiling cc 恒等式 ↔ 12 章表格，total=73684 一致）；DispatchBatchPayloadBytes 满载例；workspace 各片字节数。

### 13.20.5 遗留问题

1. **16 章验收时实测 requiredBytes** 是否与 08 章手算的 `2,002,779,776` 完全一致（当前为手算值，未跑真机）。
2. `DispatchBatchMeta` 的 `reserved` 与 `ingressOffsetLo/Hi` 字段在本文件未被写入（notify 只当它们是 0），dispatch kernel（14 章）会写/读它们——14 章验证。
3. `localExpertOffset` 语义在 13.15 是"紧凑 recv_x 起始行"，与 12 章 tiling 校验 `localExpertOffset <= localExpertCount` 一致。

### 13.20.6 本文件与 12 章的不一致核对（无新增不一致）

12 章记录的 InferNotify `get(9U)` 当 maxBs 用的不一致**在本文件不受影响**：kernel 的 `info_.maxBs` 来自 tiling data（正确值），plan 容量校验在 tiling 侧 `ValidPlanLayout`。InferShape 偏大的 plan 张量只是分配偏大，不会传入 kernel 造成错误。

---

> 下一章：14 · dispatch kernel（cam_moe_dispatch_normal_layered.cpp）——消费本章产出的 plan，把 token 数据搬运到目标 server 的紧凑 payload 区。
