# A3 分层通信 · 全过程讲解（图 + 承接版）

> 配套 PPT：`A3_layered_comm_全过程解析_v2.pptx`
> 代码依据：`cam_moe_layered_plan.h`（plan ABI / `MakeWindowLayout`）、`cam_moe_layered_comm.h`（通信适配）、`cam_moe_layered_comm_context.cpp`（`HCCL_BUFFSIZE` 解析）
> 全文所有数字均由公式逐项代入得出，推导链随文给出。

**本版结构与上一版的区别**：按「全景 → 拓扑 → 契约 → 三算子 → 布局」五个块重排（原 §7 plan ABI 前移到 §4，因为三算子的所有偏移都引用它）；每节配一张 Mermaid 图（VS Code / IDE 可直接预览）；每节末尾加 **承接句**，标明"本节给了下节什么"，让流程不再断节。

**阅读路径**：先看 §0 全景图把握全局 → §1–§2 定参数与形状 → §4 记下契约 → §5–§7 逐算子走流程 → §8 看所有地址的物理归宿。

---

# 块 A · 全景与场景

## 0. 一句话概括 + 全景图

A3 分层通信把 MoE 的 EP 跨机流量拆成**两段**：跨机只走**同号 rank**（`rankInServer` 相同）的 proxy 直连 RDMA，机内用 window 拷贝扇出/聚合；三个算子（Notify / Dispatch / Combine）共享同一份持久 `layered_plan` 元数据与同一块 HCCL 注册窗口，用 `ComposeFlag(epoch, phase)` 做 64-bit 阶段握手。

```mermaid
flowchart TD
    P["共享持久状态<br/>layered_plan · HCCL window · Phase flag"]

    N["① Notify<br/>13 阶段 · 两轮 RDMA 控制交换<br/>只算路由，不搬 token"]
    Q1["CountControl 40 KB<br/>去程：问『你要多少』"]
    Q2["BaseAck 40 KB<br/>回程：答『你从哪行开始放』"]
    D["② Dispatch<br/>去程 chunk 流水<br/>GM → UB → GM"]
    C["③ Combine<br/>回程反向流水<br/>源 rank 跨 server 求和"]

    N -->|① RDMA| Q1
    Q1 -->|② RDMA| N
    N --> D --> C

    P -. "读写" .- N
    P -. "读写" .- D
    P -. "读写" .- C
```

怎么读这张图：**竖线是数据流（Notify 算好 → Dispatch 搬去 → Combine 搬回），虚线是共享对象（三个算子都读写同一份 plan / window / flag），两条 RDMA 只发生在 Notify 里**。三个算子的职责边界：

| 算子 | 职责 | 关键特征 |
|---|---|---|
| `NotifyDispatchNormalLayered` | 建 plan + 两轮 RDMA 控制交换 | 13 阶段；只算路由，不搬 token |
| `CamMoeDispatchNormalLayered` | 按 plan 把 token 搬到目标 server | 128 KiB chunk 流水，GM→UB→GM |
| `CamMoeCombineNormalLayered` | 回收 partial，在源 rank 跨 server 求和 | 与 dispatch 同构的反向 chunk 流水 |

三者共享的持久状态：

- **`layered_plan`**：32 字 `PlanHeader` + 各 section 偏移，常驻 GM，跨轮复用；
- **HCCL window**：对称注册内存，对端地址可直接写进 RDMA WQE；
- **Phase flag**：`ComposeFlag(epoch, phase) = (epoch << 8) | phase`，64-bit，按 `CONTROL_FLAG_STRIDE = 128 B` / `COMBINE_FLAG_STRIDE = 64 B` 隔离在不同 cache line。

职责边界一句话：Notify 只算出"谁给谁多少、从哪行开始放"；Dispatch 只负责把 token 按计划搬过去；Combine 只负责把 partial 收回并在源 rank 求和。**路由计算与数据搬运彻底解耦。**

> ▶ **承接 → 下一节**：全景图里的数字（32 个 rank、1024 token、8 个 topk 等）从哪来？下一节给出所有输入参数与派生量，之后每个算子的字节数都由它们代入得出。

---

## 1. 场景参数与派生量

### 1.1 输入参数

| 参数 | 值 | 含义 |
|---|---|---|
| tokens (bs) | 1024 | 每 rank 本批 token 数，`maxBs = 1024` |
| hidden (h) | 7168 | hidden_size，每 token 的 x 维度 |
| buffsize | 4096 MiB | **HCCL 通信窗口容量**（`HCCL_BUFFSIZE` 环境变量），单位 MiB，**不是维度** |
| serverNum | 2 | 节点数 |
| ranksPerServer | 16 | 每节点 rank 数 |
| topk (k) | 8 | 每 token 路由专家数 |
| expertNum | 256 | 全局专家数（A3 测试默认值） |
| elementBytes | 2 | bf16 |

### 1.2 buffsize 的正确语义

`HCCL_BUFFSIZE` / `DEEPEP_HCCL_BUFFSIZE` 的解析在 `cam_moe_layered_comm_context.cpp` 的 `ParseCapacity`：

```
capacity = parsed * kMiB        // parsed 必须是正整数 MiB 计数值
```

它只用于**容量校验**：

```
minimumWindowBytes（= MakeWindowLayout 的 requiredBytes）
        ≤  GetPayloadCapacity()（= buffsize MiB）
```

不满足则 tiling / 运行时直接报 `HCCL_E_MEMORY` / "HCCL_BUFFSIZE is too SMALL"。所以 `buffsize = 4096` 表示申请 **4096 MiB = 4 GiB** 的对称注册窗口，与 hidden 维度无关。

### 1.3 派生量

| 派生量 | 公式 | 代入 | 结果 |
|---|---|---|---|
| worldSize | serverNum × ranksPerServer | 2 × 16 | **32** |
| expertsPerServer | expertNum / serverNum | 256 / 2 | **128** |
| localExperts | expertsPerServer / ranksPerServer | 128 / 16 | **8** |
| rounds | ⌈maxBs / slotsPerServer⌉ | ⌈1024 / 1024⌉ | **1**（slotsPerServer = maxBs = 1024） |
| recordStride | AlignUp(h × elementBytes + k × 8, 32) | AlignUp(7168×2 + 8×8) = AlignUp(14400) | **14400 B** |
| chunkPackets | min(⌊128KB / recordStride⌋, maxBs) | min(131072 / 14400 = 9, 1024) | **9** |
| maxChunks | ⌈maxBs / chunkPackets⌉ | ⌈1024 / 9⌉ | **114** |

其中 `recordStride` 是一条 dispatch 记录的固定跨度：`h × 2 B`（bf16 token 数据）+ `k × 8 B`（topk 路由项，每项 expertId + weightBits 各 4 B）。

`chunkPackets = 9` 时单个 chunk 实际字节 = 9 × 14400 = **129600 B ≈ 126.6 KiB**，贴近 128 KiB 的目标值；`maxChunks = 114` 是把 1024 个 packet 每 9 个一批切完所需的批数。

> ▶ **承接 → 下一节**：派生量里 `worldSize=32`、`serverNum=2`、`ranksPerServer=16` 直接决定下一节的连线形状与 QP 数；`recordStride / chunkPackets / maxChunks` 则决定 §6 Dispatch 的搬运粒度。

---

# 块 B · 拓扑

## 2. 分层拓扑：同号 rank 跨机直连

### 2.1 结构

```mermaid
flowchart LR
    subgraph S0["Server 0 · rank 0–15"]
        direction TB
        a0["rank 0"]
        a1["rank 1"]
        a2["…"]
        a3["rank 15"]
    end
    subgraph S1["Server 1 · rank 16–31"]
        direction TB
        b0["rank 16（同号 r0）"]
        b1["rank 17（同号 r1）"]
        b2["…"]
        b3["rank 31（同号 r15）"]
    end
    a0 -- "RDMA 直连（仅同号）" --> b0
    a1 --> b1
    a3 --> b3
```

- 跨机 RDMA **只发生在 `rankInServer` 相同的两个 rank** 之间；
- 机内（同 server 的 16 个 rank）通过 HCCL window 的内存拷贝完成扇出（fanout）与聚合（aggregate），不走网络；
- 每个 rank 同时是"本机某号 proxy"和"对端同号 proxy"的通信端点。

### 2.2 连接数对比

| 方案 | QP 数量 | 公式 |
|---|---|---|
| 全互联 | **992** | worldSize × (worldSize − 1) = 32 × 31 |
| 分层 | **32** | worldSize × (serverNum − 1) = 32 × 1 |

减少约 **96.8%**。这是分层最直接的收益：每个 rank 只维持 1 条跨机出向 QP，而不是 31 条。

> ▶ **承接 → 下一节**：拓扑定下了"通信形状"——每个 rank 的跨机邻居是且仅是对端同号 proxy。三算子（§5–§7）的所有寻址和窗口布局（§8）都建立在这个形状上；而它们共同依赖的"契约"（plan ABI）先一步在 §4 讲清。

---

# 块 C · 共享契约

## 3. 三算子流水全景：数据流 + 共享状态

```mermaid
flowchart TD
    N["① NotifyDispatchNormalLayered<br/>13 阶段 · 两轮 RDMA 控制交换<br/>只算路由，不搬 token"]
    D["② CamMoeDispatchNormalLayered<br/>去程 chunk 流水 · GM→UB→GM<br/>9 packets × 114 chunks"]
    C["③ CamMoeCombineNormalLayered<br/>回程反向流水 · 跨 server 求和<br/>源 rank 按 (sourceToken, round) 叠加"]
    S["共享持久状态<br/>layered_plan · HCCL window · Phase flag"]

    N --> D --> C
    S -.- N
    S -.- D
    S -.- C
```

数据通路（三个算子共用同一条 GM→UB→GM 通路，方向相反）：

```mermaid
flowchart LR
    G["GM 源 window"] -->|"MTE2_MTE3"| U["UB 双缓冲"]
    U -->|"MTE3_S"| T["目标 window"]
```

- `CopyPeerBytes` 做 GM → UB → GM；`MTE2_MTE3` 先把数据搬入 UB（等待搬完），再 `MTE3_S` 搬出到目标 window，两段依赖串成流水；
- 按 128 KiB 目标每 chunk 双缓冲：9 × 14400 = **129600 B**，`maxChunks = 114`。

> ▶ **承接 → 下一节**：三个算子"什么时候握手、写哪个 flag、往哪个偏移写"，全部由 plan ABI 定义。它是 host 与 device 之间字节级一致的唯一真源。

---

## 4. plan ABI：host 与 device 的唯一真源

同一份 `constexpr` 布局函数（`MakeWindowLayout`）编译进 host 与 device 两侧，用 `static_assert` 锁死每个结构体的字节数，保证两侧对 `layered_plan` 与窗口分区的理解字节级一致。

```mermaid
flowchart LR
    L["MakeWindowLayout（constexpr）<br/>同一份代码编译进 host 与 device"] --> H["PlanHeader<br/>32 字 = 128 B"]
    L --> O["各 section 偏移<br/>编译期 static_assert 锁定字节数"]
    L --> F["ComposeFlag(epoch, phase)<br/>64-bit 阶段握手"]
```

### 4.1 PlanHeader（32 字，共 128 B）

| 组 | 字段 |
|---|---|
| 标识组 | magic(`0x4C4D4F45` "LMOE") · version(26) · epochLo · epochHi |
| 形状组 | bs · maxBs · validRounds · hiddenSize · topk · expertNum · worldSize · serverNum · ranksPerServer · rankId · rankInServer · physicalRounds · slotsPerServer · recordStrideBytes |
| 偏移组 | packetCountOffset · packetSlotOffset · expertCountOffset · localExpertOffset · localExpertCountOffset · packetDescOffset · memberDescOffset · dispatchMemberCountOffset |
| 总计组 | totalElements · globalCombineRows · reserved[4] |

### 4.2 阶段握手

```
ComposeFlag(epoch, phase) = (epoch << 8) | phase      // 64-bit
```

Phase 分段：

| 区间 | 用途 |
|---|---|
| 1, 2, 4 … 12 | notify / dispatch 控制阶段 |
| 16 … 20 | combine 阶段（OWNER_READY / CONSUMED / SOURCE_READY / CONSUMED / GLOBAL_READY） |
| 21 … 24 | dispatch 流水（CHUNK_READY / REUSABLE / REVERSE_DONE / PIPELINE_ERROR） |

### 4.3 对齐常量

| 常量 | 值 | 作用 |
|---|---|---|
| ALIGN_BYTES | 32 | `AlignUp` 默认对齐 |
| CACHE_LINE_ISOLATION_BYTES | 128 | 独立发布记录的 DCCI 行隔离粒度 |
| CONTROL_FLAG_STRIDE | 128 | 控制 flag 步长（= cache line 隔离） |
| COMBINE_FLAG_STRIDE | 64 | combine 短写 flag 步长，防止不同 AIV 共享 cache line |
| DISPATCH_CHUNK_TARGET_BYTES | 128 KiB | chunk 目标字节数 |

> ▶ **承接 → 下一节**：`MakeWindowLayout` 在编译期就算出每个 section 的偏移。§5 Notify 的 control/baseAck、§6 Dispatch 的 payload、§7 Combine 的 partial 区，全部直接引用这些偏移——先记下"偏移由唯一真源给出"这个事实，后面代入数字时不会迷路。

---

# 块 D · 三算子流水

## 5. Notify：两轮控制交换的 13 个阶段

核心直觉：**去程问"你要多少"，回程答"你从哪行开始放"**。

```mermaid
sequenceDiagram
    participant SRC as 源 Server · rank
    participant PRX as 对端同号 proxy
    Note over SRC: 阶段 1–5 · 本地路由计算（plan 就绪）
    SRC->>PRX: ① 阶段 6 PublishCountControls（40 KB 去程）
    Note over PRX: 阶段 7–11 · 机内聚合 / 重排 / 组装 BaseAck
    PRX->>SRC: ② 阶段 12 PublishBaseAcksFromProxies（40 KB 回程）
    Note over SRC: 阶段 13 · 回填全局行号
```

| # | 阶段 | 动作 |
|---|---|---|
| 1 | Cleanup | 清理上一 epoch 残留 flag / 元数据 |
| 2 | InitPlanHeader | 写 magic / version / epoch / 形状字段 |
| 3 | BuildLocalRoutePlanParallel | 把 topk_idx 展开成路由记录（SourcePacketDesc / MemberDesc） |
| 4 | ReduceLocalCounts | 归约出每专家本地计数 |
| 5 | PlanOutboundPayloads | 生成 SourcePacketDesc（每 token 的 member 区间与序号） |
| 6 | **PublishCountControls** | **① RDMA**：向同号 proxy 发送 CountControl（计数 + returnBase） |
| 7 | AggregateServerCounts | 本机按专家重排、分发给各 rank（机内拷贝） |
| 8 | ApplyProxyAggregatesToOwner | 按专家重排 recv_x 的起始行 |
| 9 | FanoutBaseAckSlicesToProxies | baseAck 切片送各 proxy |
| 10 | WaitAllBaseAckSlices | 等所有切片到齐 |
| 11 | AssembleBaseAcksAtProxies | 在 proxy 处 inbuffer → outbuffer 组装 |
| 12 | **PublishBaseAcksFromProxies** | **② RDMA**：把 BaseAck 写回源 server |
| 13 | ApplyAllReturnedRowBases | 回填每个 member 的全局行号 |

其中第 6、12 步是仅有的两次跨机 RDMA，且都是**控制流**（几十 KB 量级），token 数据不在 Notify 中移动。

### 5.1 控制区代入数字

**① CountControl（去程）**

```
AllRoundCountPayloadBytes = 32 + rounds × (4 + expertsPerServer × 4)
                          = 32 + 1 × (4 + 128×4)
                          = 32 + 4 + 512
                          = 548 B
controlStride = AlignUp64(548, 128) = 640 B
controlBytes  = 640 × serverNum × worldSize = 640 × 2 × 32 = 40960 B (40 KiB)
```

**② BaseAck（回程）**

```
AllRoundBasePayloadBytes = 32 + rounds × expertsPerServer × 4
                         = 32 + 1 × 128 × 4
                         = 544 B
baseAckStride = AlignUp64(544, 128) = 640 B
baseAckBytes  = 640 × 2 × 32 = 40960 B (40 KiB)
```

寻址维度是 **source rank（32 个）**，而不是目的 server：每个源 rank 在每个目标 server 上都有独立 lane，保证同号 proxy 之间的控制流互不踩踏，机内扇出与跨机 RDMA 两段也不会互相覆盖。

`BaseAckControlMeta` 中的 `serverMaxRows` 会在同一次回程里带回来，供 Combine 计算所有 rank 一致的轮数，避免再单独做一次 Combine 控制交换。

> ▶ **承接 → 下一节**：Notify 的产物是"行基址计划"和 BaseAck 带回的 `serverMaxRows`。Dispatch 不做任何路由决策——它只是照 plan 的行号，把 token 按 §6 的 chunk 流水搬过去。

---

## 6. Dispatch：每 server 一核的 chunk 流水

### 6.1 核分工

| 角色 | 映射 | 职责 |
|---|---|---|
| sendCore | = server 号 | 每 server 一个发送核，出站 chunk |
| recvCore | = n + server 号 | 每 server 一个接收核，入站 chunk |
| TrySendServer | 出站 | GM → UB → GM `DataCopyPad` |
| TryReceiveSource | 入站 | `MTE2_MTE3` + `MTE3_S` 依赖链 |
| TryConsumeOwner | 消费 | 按 proxy 分组 `OwnerWorkerCount` |

```mermaid
flowchart LR
    G["GM 源 window（源 server）"] -->|"MTE2_MTE3 搬入"| U["UB 双缓冲<br/>chunk = 129600 B"]
    U -->|"MTE3_S 搬出"| T["目标 window（对端同号 proxy）"]
```

### 6.2 偏移与容量代入（slots = maxBs = 1024，recordStride = 14400）

| 量 | 计算 | 结果 |
|---|---|---|
| dispatchPacketMetaOffset | `sizeof(DispatchBatchMeta)` = 32 | **32 B** |
| dispatchTokenRecordOffset | AlignUp64(32 + 1024×12) = AlignUp64(12320) | **12352 B** |
| dispatchMemberMetaOffset | AlignUp64(12352 + 1024×14400) = AlignUp64(14757952) | **14757952 B** |
| maxMembers | slots × topk = 1024 × 8 | **8192** |
| dispatchBatchStride | AlignUp64(14757952 + 8192×12) = AlignUp64(14856256) | **14856256 B ≈ 14.2 MiB** |
| dispatchPayloadCapacity | 2 × serverNum × dispatchBatchStride = 2×2×14856256 | **59425024 B ≈ 56.7 MiB** |
| dispatchMaxChunks | ⌈1024 / 9⌉ | **114** |
| stateLaneStride | 16 + ranksPerServer² + maxChunks = 16+256+114 | **386** |

`dispatchTokenRecordOffset` 之前有 `32 + 1024×12 = 12320`，必须再 `AlignUp64` 到 64 得 **12352**——这一步对齐不能省。

> ▶ **承接 → 下一节**：Dispatch 把 chunk 写进 `dispatchPayload` 区（§8 分区 6），状态推进写 `pipelineFlag`（§4 的 phase 21–24）。Combine 走的是与它完全同构、方向相反的流水——只需把"GM→UB→GM"反向读一遍。

---

## 7. Combine：回程回收 + 跨 server 求和

```mermaid
flowchart LR
    O["StageOwnerRowsAndBases → FanoutExpertBases<br/>把 token 搬到窗口并扇出专家基址"]
    R["PublishOwnerReady<br/>owner 就绪（全卡 barrier 语义）"]
    P["RunPartialPipeline<br/>与 dispatch 同构的反向 chunk 流水"]
    W["WaitSourcePartials<br/>等所有源 partial 到齐"]
    F["FinalizeOutput<br/>在源 rank 按 (sourceToken, round) 跨 server 求和"]

    O --> R --> P --> W --> F
```

### 7.1 流程

| 阶段 | 作用 |
|---|---|
| StageOwnerRowsAndBases | 把 token 搬到窗口并构造专家偏移 |
| FanoutExpertBases | 把专家基址扇出到本机各 rank |
| PublishOwnerReady | owner 就绪（全卡 barrier 语义） |
| RunPartialPipeline | 与 dispatch 同构的反向 chunk 流水，搬 partial |
| PublishOwnerConsumed | owner 缓冲可复用 |
| WaitSourcePartials | 等所有源 partial 到齐 |
| FinalizeOutput | 在源 rank 按 (sourceToken, round) 跨 server 求和 |

### 7.2 UB 占用（h = 7168）

| 缓冲 | 公式 | 结果 |
|---|---|---|
| CombineOwnerRowUbBytes | AlignUp(7168 × 2) | **14336 B** |
| CombinePartialUbBytes | AlignUp(7168 × 4) | **28672 B** |
| CombineExpertBasesUbBytes | AlignUp64((localExperts+1) × 4) = AlignUp64(9×4) | **64 B** |

合计约 43 KiB。与 `CombineWindowLayout` 里的 `static_assert` 证据一致：(33,2)→96/160、(513,2)→1056/2080、(0)→32、(8)→64。

> ▶ **承接 → 下一节**：三算子所有读写的地址——控制区、payload、fanout、flag、state——最终都落在 §8 的同一块窗口里。窗口布局就是它们共用的物理地址空间。

---

# 块 E · 窗口 · 坑 · 差异 · 汇总

## 8. 窗口布局与容量（h=7168 代入）

全部 `AlignUp64`，A3 非 hybrid 分支下 `dispatchPayloadOffset = metadataEnd`。

```mermaid
pie title 静态窗口占用比例（total ≈ 60.2 MiB）
    "dispatchPayload 56.7 MiB" : 59425024
    "dispatchFanout 3.4 MiB" : 3540992
    "控制区 112 KB" : 114688
    "pipelineFlag 30 KB" : 29696
    "state 12 KB" : 12352
```

**内存视图（0 → 63123008）**：

```
0 ─── control 40960 ─── baseAck 40960 ─── flags 16384 ─── proxyAgg 4096 ─── baseAckStage 12288
114944 ─── dispatchPayload 59425024（2 × 2 × 14856256）
59539968 ─── dispatchFanout 3540992
63080960 ─── pipelineFlag 29696
63110656 ─── state 12352
63123008 = requiredBytes（≈ 60.2 MiB）
```

| # | 分区 | 代入计算 | 字节 |
|---|---|---|---|
| 1 | control | stride 640 × 2 × 32 | 40960 |
| 2 | baseAck | stride 640 × 2 × 32 | 40960 |
| 3 | controlFlag / baseAckFlag | 2×32×128 × 2 | 16384 |
| 4 | proxyAggregate | stride 128 × 16 × 2 | 4096 |
| 5 | baseAckStage / Fanout | proxyStride 384 × 16 × 2 | 12288 |
| 6 | dispatchPayload | 2 × 2 × 14856256 | 59425024 |
| 7 | dispatchFanout | 2 × 16 × 110656 | 3540992 |
| 8 | pipelineFlag | 2 × 16 × 116 × 8 | 29696 |
| 9 | state | 4 × 1 × 386 × 8 | 12352 |
| 10 | partialOffset | AlignUp64(63110656 + 12352, 64) | 63123008 |
| 11 | **requiredBytes** | AlignUp64(partialOffset) | **63123008 B ≈ 60.2 MiB** |

补充推导：

```
metadataEnd = AlignUp64(baseAckFanoutFlagOffset + ranksPerServer × 8) = 114944 B
dispatchPayload 之后依次：dispatchFanout(3540992) → pipelineFlag(29696) → state(12352)
partialOffset = AlignUp64(63110656 + 12352, 64) = 63123008
```

**容量校验**：`requiredBytes = 63123008 B`，`buffsize = 4096 MiB = 4294967296 B`，占用仅 **1.47%**，窗口绰绰有余。注意 Combine overlay 是动态叠加在 payload 区上的，不进入 `requiredBytes`（只统计静态 arena），校验时也不能把它算进去。

> ▶ **承接 → 下一节**：布局里的三个"边界条件"——64 对齐、overlay 不计容量、buffsize 只是容量——直接产生 §9 的三个坑。看完坑再回去看表，就能记住为什么这些数字不能乱动。

---

## 9. 三个必须记住的坑

1. **`partialOffset` 必须 `AlignUp64(..., COMBINE_FLAG_STRIDE=64)`，不能沿用默认 32。** 原因是 host 侧算的是相对偏移镜像，device 侧用的是绝对地址，两者若差 32 B，整个 partial 区会错位一格。
2. **`requiredBytes` 只含静态 arena，不含 Combine overlay。** 容量比较时若把动态叠加算进来会虚高，导致误报 buffsize 不足。
3. **`buffsize` 是容量不是维度。** 它只参与 `requiredBytes ≤ buffsize` 的校验，与 hidden / topk 等形状无关；单位是 MiB 计数值（`parsed × kMiB`）。

---

## 10. A2 · A3 · A5 三条路线差异

| 维度 | A2 | A3 | A5 |
|---|---|---|---|
| 通信机制 | IPC 共享内存 + 800MB RDMA buffer | AiRMA 手写 WQE（`hns_roce_rc_sq_wqe`） | Hcomm 库 `WriteNbi`（roce_/uboe_） |
| 契约 | 无 plan ABI，tiling 直传 | 统一 plan ABI（32 字 header） | 同一 plan ABI |
| AIV 数 | — | 48 | 72 |
| 窗口 | `IPC_MAGIC = 2MB − 128×32` | 每半 102MB + 4MB + LL 区 | 4MB MTE 前缀，payload 从 `kDataOffset` 起 |
| 标志 | `SHOULD_SEND=0x0f0f0f0f` 等 | `ComposeFlag(epoch, phase)` | 同 A3，`hcommHandle` per peer |
| 数据布局 | `EXTRA_TOKEN_INFO_NUM=4` 拼尾 | 独立 plan section | `isHybridDeployment` 区分 |
| 地址模型 | `IPC_DATA_OFFSET = 4MB` | `WindowIn` / `WindowOut` 分离 | `WindowIn == WindowOut` |

三者在数据面传输机制、地址模型、标志体系上完全不同，不能合并成一类讲解。A3 的独特之处是：跨机只走同号 proxy 的 RDMA write，机内走 window 拷贝，两层中间用 `proxyAggregate` / `baseAckStage` 做重排与切片。

---

## 11. 全文数字汇总

| 量 | 值 |
|---|---|
| worldSize / expertsPerServer / localExperts | 32 / 128 / 8 |
| rounds / slots | 1 / 1024 |
| recordStride | 14400 B |
| chunkPackets / maxChunks | 9 / 114 |
| chunk 实际字节 | 9 × 14400 = 129600 B |
| controlBytes / baseAckBytes | 40960 B / 40960 B |
| dispatchBatchStride | 14856256 B |
| dispatchPayloadCapacity | 59425024 B（≈56.7 MiB） |
| dispatchFanoutBytes | 3540992 B |
| pipelineFlagBytes | 29696 B |
| stateLaneStride / stateBytes | 386 / 12352 B |
| partialOffset = requiredBytes | 63123008 B（≈60.2 MiB） |
| buffsize | 4096 MiB（占用 1.47%） |
| Combine UB | 14336 / 28672 / 64 B |
| QP：全互联 → 分层 | 992 → 32（−96.8%） |

---

## 12. 总结

A3 分层通信的本质是**用 plan ABI 把"路由"与"搬运"解耦**：

1. Notify 只做路由计算，两轮 RDMA 交换几十 KB 控制信息（CountControl 40 KiB + BaseAck 40 KiB），换回全量行基址；
2. Dispatch 按 plan 做去程搬运，128 KiB 目标 chunk 流水，9 packets × 114 chunks；
3. Combine 按 plan 做回程搬运，与 dispatch 同构反向流水，在源 rank 按 (sourceToken, round) 跨 server 求和；
4. 三者共享 `layered_plan` 与 HCCL 窗口，跨机流量集中在同号 proxy，QP 从 992 降到 32；
5. 静态 arena 总需求 60.2 MiB，只占 4096 MiB 窗口的 1.47%，容量上留有充分余量。
