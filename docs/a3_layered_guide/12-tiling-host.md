# 12 · Host 侧 Tiling：三个 Tiling 函数逐行推导

> 本章对象：三个 op 的 host 侧编译期（tiling）代码与注册代码。
> 对应源码（本仓库，路径以 `d:\trae_codes\1204\sgl-kernel-npu\` 为根）：
>
> - 注册（OpDef / InferShape）：`csrc\deepep\ops\op_host\notify_dispatch_normal_layered.cpp`、`cam_moe_dispatch_normal_layered.cpp`、`cam_moe_combine_normal_layered.cpp`、`cam_moe_layered_infer.cpp`
> - Tiling：`csrc\deepep\ops\op_host\notify_dispatch_normal_layered_tiling.cc`（330 行）、`cam_moe_dispatch_normal_layered_tiling.cc`（294 行）、`cam_moe_combine_normal_layered_tiling.cc`（311 行）
> - Tiling 数据结构：`csrc\deepep\ops\op_kernel\cam_moe_layered_tiling.h`、`notify_dispatch_normal_layered_tiling.h`、`cam_moe_dispatch_normal_layered_tiling.h`、`cam_moe_combine_normal_layered_tiling.h`
> - 公共算术：`csrc\deepep\ops\common\include\cam_moe_layered_plan.h`（下称 plan.h）、`cam_moe_layered_host_validation.h`（下称 host_validation.h）
>
> 前置阅读：第 08 章（窗口模型）、第 09 章（plan ABI）、第 11 章（入口链）。本章假定你已经知道“窗口是什么、plan 是什么”，只回答一个问题：**这三个 Tiling 函数到底把哪些参数从 attrs/shape 变成了 kernel 可见的 tiling data，每一步为什么这么算、算完要交给谁。**

---

## 12.0 一句话总览

Tiling 是“编译期推理”：给定拓扑（world、ranks_per_server）、容量（max_bs、slots、hidden、k）与形状（bs、k），在 host 侧把窗口布局（08 章）与 plan 布局（09 章）**独立重算一遍**，再与公共头文件里的 `MakeWindowLayout` / `MakePlanLayout` **双重核算**，任何不一致（溢出、错位、超容量）都在编译期直接报错，绝不让 kernel 拿一个算错的地址去发 RDMA。三个 Tiling 的差异只在“各自该准备什么”：

| Op | 额外职责 | TilingKey |
| --- | --- | --- |
| NotifyDispatchNormalLayered | 算 plan 长度、counter 区、workspace | 23 |
| CamMoeDispatchNormalLayered | 算 chunk 切分、TP 组 AllGather 声明 | 13000 |
| CamMoeCombineNormalLayered | 算 combine 专属窗口（owner 区）、进度区 | 13000 |

`TilingKey` 是框架用来区分“同一算子不同 tiling 方案”的标签（已证实：三个源文件里 `SetTilingKey` 的字面值）。23 与 13000 之间没有继承关系，只是 notify 与另两个 op 的独立编号。

---

## 12.1 注册层：三个 OpDef 在声明什么

### 12.1.1 NotifyDispatchNormalLayered（op_host 注册文件，40 行）

```cpp
this->Input("roce_context").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
this->Input("topk_idx").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
this->Output("recvTokensPerExpert").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
this->Output("layeredPlan").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
this->Output("expertTotalCount").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
```

- 两个输入都是 **int32**：`roce_context` 是 HCCL 给通信算子发的“RDMA 上下文句柄”（int32，因为一个 rank 对应一个通信域实例，用整数索引即可），`topk_idx` 是每个 token 的 topk 专家选择 `[bs, k]`。
- 三个输出都是 int32 一维：`recvTokensPerExpert`（长度 = `experts/world`，见 12.2 InferNotify）、`layeredPlan`（长度 = `plan.total`，见 12.6.1）、`expertTotalCount`（长度 1，全局总 token 数）。
- 10 个 attr（顺序即索引，**这个顺序就是 12.2/12.3 里 `Attr(c, i)` 的下标来源**）：

| 索引 | 名称 | 语义（来自 11 章入口链的 aclnn 调用） |
| --- | --- | --- |
| 0 | comm_group | HCCL 通信组名（`hcom_ep_name`） |
| 1 | rank_size | world（EP 域大小 = 32） |
| 2 | rank_id | 本 rank 编号（0..31） |
| 3 | ranks_per_server | 16（A3 单节点卡数） |
| 4 | moe_expert_num | 专家总数（256） |
| 5 | slots_per_server | 每 server 槽位数（= max_bs） |
| 6 | epoch | 调用代数（`++layered_epoch`） |
| 7 | hidden_size | h（7168） |
| 8 | max_bs | 容量上限（round×per_round_tokens） |
| 9 | expert_alignment | 专家数对齐（下一轮再细说） |

- 末尾 `this->MC2().HcclGroup("comm_group")`：声明本 op 属于 MC2（多卡通信）算子族，HCCL 会为它准备通信域。notify 只声明了一个组（它只做 plan 统计与窗口写，不做 TP AllGather）。
- `AddConfig("ascend910_93", config)`：**A3（910_93）是主平台**；`#ifdef __DAV_C310__` 才追加 A5（950）。与 11 章“A3 专属路径”一致（已证实）。

### 12.1.2 CamMoeDispatchNormalLayered（op_host 注册文件，43 行）

```cpp
Input("roce_context")[int32] / Input("x")[bf16|fp16] / Input("topk_weights")[float] /
Input("topk_idx")[int32] / Input("layered_plan")[int32]
Output("recv_x")[bf16|fp16] / Output("recv_topk_idx")[int32] / Output("recv_topk_weights")[float]
```

- 类型约束把 dispatch 的“数据通道”钉死在 **BF16/FP16 输入、FP32 权重**：这正好是 MoE 专家路由的常见组合（token 是半精度、路由权重是单精度）。x 是二维 `[bs, h]`，weights 是二维 `[bs, k]`，topk_idx 是二维 `[bs, k]`。
- `layered_plan` 作为**输入**：dispatch 是 plan 的**消费者**（plan 是 notify 的产物，见 11 章流水）。这也解释了为什么 12.4 里要校验 `plan 长度 ≥ planLayout.total`（防 notify 与 dispatch 的容量配置不一致）。
- 7 个 attr：`group_ep`(0)、`ep_world_size`(1)、`ep_rank_id`(2)、`group_tp`(3)、`moe_expert_num`(4)、`ranks_per_server`(5)、`max_bs`(6)。
- `HcclGroup({"group_ep", "group_tp"})`：**两个**通信组。TP 组是 12.4 里额外 `SetAlgConfig("AllGather=level0:ring")` 的对象——dispatch 需要把本 TP 组的 token 收集起来做路由，所以它不只是 EP 通信。

### 12.1.3 CamMoeCombineNormalLayered（op_host 注册文件，46 行）

```cpp
Input("roce_context")[int32] / Input("recv_x")[bf16|fp16] / Input("layered_plan")[int32]
Output("x")[bf16|fp16]
```

- 只回传专家输出 `x`，没有 topk 相关输出（topk 已在 dispatch 消费完）。
- 12 个 attr：`ep_group_name`(0)、`ep_world_size`(1)、`ep_rank_id`(2)、`tp_group_name`(3)、`moe_expert_num`(4)、`real_max_bs`(5)、`round`(6)、`per_round_tokens`(7)、`ranks_per_server`(8)、`topk`(9)、`max_bs`(10)、`owner_capacity`(11)、`invocation_id`(12)、`window_capacity`(13)。

**注意 attr 布局差异**：dispatch 的 `topk` 是从输入形状推的，combine 则显式传了 `topk`(9) 与 `max_bs`(10)；combine 还多了 `owner_capacity`(11)、`invocation_id`(12)、`window_capacity`(13) 三个运行期参数——它们的来源在 11 章 deep_ep.cpp 的 `internode_combine`（`owner_capacity=max(globalCombineRows,1)`、`invocation_id=++layered_combine_epoch`、`window_capacity=layered_window_bytes`（A3 为 0））。

### 12.1.4 共同点

三个 op 都声明了：
- `DynamicCompileStaticFlag(true)` + `DynamicShapeSupportFlag(true)`：形状可变，但编译参数（tiling）可以提前确定，即“动态形状、静态 tiling”。
- `ExtendCfgInfo("aclnnSupport.value", "support_aclnn")`：有 aclnn 前端（11 章已见 aclnn 调用）。
- `ascend910_93` 平台配置 + A5 平台条件编译。

---

## 12.2 形状推导：cam_moe_layered_infer.cpp（106 行）

InferShape 在**构图期**把输出 shape 定下来。三件事：

### 12.2.1 InferNotify（L9-44）

```cpp
const uint32_t world = get(1U);          // rank_size
const uint32_t ranksPerServer = get(3U); // ranks_per_server
const uint32_t servers = world / ranksPerServer;
const uint32_t experts = get(4U);
const uint32_t slots = get(5U);          // slots_per_server
const uint32_t maxBs = get(9U);          // 见下方"不一致"说明
const uint32_t bs = topk->GetDim(0);     // 本次实际 token 数
const uint32_t rounds = (maxBs + slots - 1) / slots;
...
const auto layout = MakePlanLayout(bs, maxBs, topk dim1, experts, world, servers, ranksPerServer, rounds, slots);
plan->SetDim(0, layout.total);
recvCounts->SetDim(0, experts / world);   // 8
total->SetDim(0, 1);
```

- `recvTokensPerExpert` 长度 = `experts/world`：每个本地 rank 只关心**本地 8 个专家**各自收多少 token（256/32=8，与 08 章 localExperts 一致）。
- `layeredPlan` 长度 = `MakePlanLayout(...).total`：**plan 的容量必须一次算准**，因为这是个输出张量，构图期就要分配内存。
- `rounds = ceil(maxBs/slots)`：notify 的 aclnn 调用里 slots=max_bs，所以这里 rounds=1。写成 ceil 是为了让 infer 在“slots 小于 max_bs”的其它配置下也能给出上界。

**已证实的不一致（需知晓）**：L29 `maxBs = get(9U)` 取的是 **expert_alignment**（索引 9），而 tiling 里 `MAX_BS = 8` 才是 max_bs（12.1.1 表）。在 A3 运行配置（expert_alignment 通常大于 max_bs）下，InferNotify 算出的 plan 长度会比 tiling 算出的 `plan.total` **大**（用 expert_alignment 当 max_bs 会把 `maxBs*serverNum`、`maxBs*world` 等项放大）。后果：
- plan 张量分配偏大 → 不会越界（tiling 12.4 会校验 `plan 长度 ≥ 自己的 total`，只会因偏大通过）；
- 不致命，但属于“形状上界被错误放大”，是**源码级不一致**，不是文档推断。

### 12.2.2 InferDispatch（L54-84）

```cpp
recv->SetDim(0, -1);       // 行数未知
recv->SetDim(1, x->GetDim(1));      // hidden 与输入一致
recvTopk->SetDim(0, -1); recvTopk->SetDim(1, topk dim1);
recvWeights->SetDim(0, -1); recvWeights->SetDim(1, topk dim1);
```

- dispatch 的 `recv_x` 行数 = 本 rank 实际收到的 token 数，**只有 kernel 跑完才知道**，所以构图期填 `-1`（动态维）。
- `recv_hidden`、`recv_topk` 宽度与输入一致：这是 tiling 校验 `recvHidden != hidden`、`recvTopkWidth != topk` 的依据。

### 12.2.3 InferCombine（L86-107）

```cpp
auto *bs = attrs->GetAttrPointer<int64_t>(7);   // per_round_tokens
out->SetDim(0, *bs);
out->SetDim(1, recv->GetDim(1));
```

- 输出行数 = **per_round_tokens**（attr 索引 7），不是 max_bs——combine 每次调用处理一整轮 token，行数在构图期就已知（`recv_x` 的 hidden 直接透传）。

---

## 12.3 notify Tiling 逐行（notify_dispatch_normal_layered_tiling.cc，330 行）

### 12.3.0 文件骨架

- L11-24：attr 下标常量（GROUP=0 … EXPERT_ALIGNMENT=9，与 12.1.1 表一一对应）。
- L26-30：拓扑上限 `MAX_WORLD=384`、`MAX_SERVERS=32`、`MAX_TOPK=16`、`MAX_PREFIX_EXPERTS=1024`。
- L31：`WORKSPACE_BYTES = 16MB`。
- L33-34：`SYSTEM_NEED_WORKSPACE = 16MB`——**MC2（AICPU server type）需要在 workspace 头保留框架系统区**，counter 区接在其后（注释原文，已证实）。
- L36-47：UB 预算常量。A3（非 `__DAV_C310__`）：`RDMA_UB_BYTES=32`、`HCOMM_UB_BYTES=0`、`SHARED_WORK_UB_BYTES=120KB`，`REQUIRED_NOTIFY_UB_BYTES = 32+0+122880 = 122912`。
- L49-102：辅助函数 `Attr`（取 attr，空指针回退 -1）、`Shape2D`、`FitsUint32`、`MulFits`（溢出安全乘法）、`AddFits`、`AlignElements`（按 32B/4B=8 元素对齐）、`Align32`、`ValidPlanLayout`、`SetComm`（12.3.10）。
- L117-120：取输入 desc、`Shape2D(s, bs, k)`（topk_idx 的 `[bs, k]`）。

### 12.3.1 输入校验链（L128-137）——每条都对应一个"防什么"

```cpp
!d || !roceDesc || !desc || !Shape2D(s, bs, k) || roceDesc->GetDataType() != DT_INT32 ||
desc->GetDataType() != DT_INT32 || !g || world <= 0 || world > MAX_WORLD || rank < 0 ||
rank >= world || ranks <= 0 || world % ranks || world / ranks > MAX_SERVERS || experts <= 0 ||
experts > MAX_PREFIX_EXPERTS || experts % world || experts % (world / ranks) || slots <= 0 ||
maxBs <= 0 || slots != maxBs || bs <= 0 || bs > maxBs || k <= 0 || k > MAX_TOPK || hidden <= 0 ||
expertAlignment <= 0 || experts > UINT32_MAX || slots > UINT32_MAX || hidden > UINT32_MAX
```

逐条拆解"为什么"：

| 条件 | 防什么 |
| --- | --- |
| `world > MAX_WORLD(384)` | 窗口按 world 定下标，超上限则 8 章所有乘法可能溢出 32 位 |
| `rank >= world` | rank 下标越界 |
| `world % ranks` | 分组的**整除性前提**（08 章 rps 定义） |
| `world / ranks > MAX_SERVERS` | server 数上限（32） |
| `experts > MAX_PREFIX_EXPERTS(1024)` | plan 里 expert 相关数组的容量上限 |
| `experts % world`、`experts % (world/ranks)` | localExperts、expertsPerServer 必须整除（08/09 章的前提） |
| `slots != maxBs` | **notify 强制 slots==maxBs**：A3 分层路径每轮只跑一次（rounds=1），plan 的 `[BS, server]` 槽位矩阵按 maxBs 建，若 slots 更小则 plan 结构不匹配（已证实，L131 字面校验） |
| `bs > maxBs` | 实际 token 数不得超过容量 |
| `k > MAX_TOPK(16)` | 路由宽度上限 |
| `expertAlignment <= 0` | 12.3.9 里 kernel 要按它对齐专家计数 |

**为什么 tiling 要校验而不是 kernel 校验？** 因为 tiling 是编译期/构图期代码，报错越早，成本越低；而且这些约束一旦违反，后续所有乘法都会以错误的量级继续，宁可在源头拦住。

### 12.3.2 整数宽度与溢出检查（L138-159）

```cpp
const uint64_t worldU = ..., ranksU, expertsU, bsU, maxBsU, slotsU;   // 统一升 u64
const uint64_t serversU = worldU / ranksU, roundsU = 1U;              // rounds 硬编码 = 1
const uint64_t prefixBytes = AlignUp64(expertsU * sizeof(int32_t)) +
                             2U * AlignUp64(serversU * sizeof(int32_t));
OP_TILING_CHECK(prefixBytes > SHARED_WORK_UB_BYTES / 2U, ...);        // 前缀表必须能进 UB
```

- **所有 u64 化**：防止 32 位乘法在中间量溢出。这是整个 tiling 文件的风格——每一步乘法都走 `MulFits`（先查 `b > UINT64_MAX/a` 再乘）。
- `roundsU = 1U`：A3 分层 notify 每一轮（每批 max_bs token）只调一次，rounds 永远是 1（与 08 章 `rounds=1` 一致）。
- `prefixBytes`：notify kernel 要在 UB 里放一段**专家路由前缀表**（长度 = experts 的 int32）加两段**每 server 一张的小表**（长度 = servers）。校验是 `> 120KB/2`：给 SHARED_WORK_UB 留一半余量（另一半给 kernel 的其它临时工作区，推断）。
- `arithmeticValid`：counter 区三段切片的溢出安全累加（12.3.4）。

### 12.3.3 counter 区算术（L160-165 的声明 + L150-158 的计算）——"每个 AIV 一列计数器"

notify kernel 会让 **每个 AIV 核** 统计"本地专家接收量"，统计结果要落在一个 **workspace 的 counter 区**。三块切片：

| 切片 | 元素数 | 是什么 |
| --- | --- | --- |
| countSlicePadded | `AlignElements(roundsServersLocalExperts)` | 每 (round, server, 本地专家) 一个计数的完整矩阵 |
| packetSlicePadded | `AlignElements(roundsServers)` | 每 (round, server) 一个 packet 计数 |
| memberCountSlicePadded | `AlignElements(roundsServers)` | 每 (round, server) 一个 member 计数 |

`AlignElements` 按 **8 个 int32（32B 缓存行）** 对齐——RDMA 与 AIV 访问都要 32B 对齐（08 章 ALIGN_BYTES=32）。

工作例（bs=maxBs=64，见 12.6）：`roundsServersLocalExperts = 1×2×128 = 256`（已是 8 的倍数 → countSlicePadded=256）；`roundsServers = 2` → packetSlicePadded=32、memberCountSlicePadded=32；`counterSlices = 256+32+32 = 320`。

### 12.3.4 window 算术链（L160-191）——recordStride / partialStride 的来龙去脉

这是 08 章结论在 tiling 里的"重现"，但**用溢出安全函数逐项重推**：

```cpp
MulFits(hidden, 2U, hiddenBytes);                                        // h×2B（BF16 元素字节）
MulFits(k, sizeof(DispatchTopkRouteRecord), routeBytes);                 // k×8（路由记录）
Align32(hiddenBytes, routeOffset);                                       // 路由区从 h×2B 对齐处开始
AddFits(routeOffset, routeBytes, recordBytes);                           // = h×2B + k×8
Align32(recordBytes, recordStride);                                      // recordStride（14400）
MulFits(hidden, sizeof(float), partialBytes);                            // h×4B
AddFits(sizeof(PartialRecordHeader), partialBytes, partialBytes);        // +32B 头
Align32(partialBytes, partialStride);                                    // partialStride（28704）
```

- 为什么 `recordStride` 要含路由记录？08 章已述：token 记录是 `[权重位宽区 h×2B][路由记录 k×8B]` 的一个整体单元，每个 token 一单元，发给对端专家时整块拷走。
- 为什么 `partialStride` 是 `32 + h×4B`？partial（残差）记录 = `PartialRecordHeader(32B) + hidden×4B`，发给对端做累加。**推导结果**：`Align32(32+7168×4) = Align32(28704) = 28704`（28704 恰是 32 的倍数，无需补位）。
- 接着的 `dispatchWindowBytes = servers × 2 × dispatchBatchStride`（每个目标 server 的 outbound+inbound 两个 batch 区，08 章"收发双区"设计）、`localPartialWindowBytes = rankPairs × serverPairs × slots × partialStride`（08 章 L629-630 公式的再现）、`returnPartialWindowBytes = ranks × serverPairs × slots × partialStride`（L632）、`stateLaneStride = 16 + ranks² + dispatchMaxChunks`（L634）——这些值后续要和 `MakeWindowLayout` 的返回值**逐位对账**（12.3.8）。

### 12.3.5 plan 算术链（L192-223）——plan 长度的独立重推

与 09 章 `MakePlanLayout` 一一对应，全部用 `AddFits/MulFits` 防溢出。链式结构（`planX 表示"plan 中第 X 个段的元素偏移"`）：

```
planPacketCount           = HeaderElements() = 32                    // PlanHeader 占 128B → 32 个 int32
planDispatchMemberCount   = + roundsServers(2)                        // L744
planPacketSlot            = + roundsServers(2)                        // L745
planExpertCount           = + packetSlots = maxBs×servers(128)        // L751
planLocalExpertOffset     = + roundsServersLocalExperts(256)          // L752
planLocalExpertCount      = + localExpertsU(8)                        // L753
planPacketDesc            = + localExpertsU(8)                        // L754
planMemberDesc            = + roundsServers×slots×4 (512)             // L755 PacketElements=4
planSourceReturnBase      = + roundsServers×slots×k×3 (3072)          // L756 MemberElements=3
planIngressElements       = servers×13 + 2 (28)                       // L212
planReverseCount          = + planIngressElements (28)                // L764
planReverseReturnBase     = + servers(2)                              // L765
planReversePacket         = + servers(2)                              // L766
planReverseMember         = + maxBs×world×2 (4096)                    // L767 ReversePacketElements=2
planTotal                 = + maxBs×world×k×4 (65536)                 // L768 ReverseMemberElements=4
```

数值见 12.6.1 重算表。这一整条链的意义：**tiling 与 kernel（以及构图期的 InferNotify）必须对"plan 有多长"达成完全一致**，否则 plan 张量分配错、下标错、RDMA 地址错——所以 12.3.8 还要和 `MakePlanLayout` 逐字段对账。

### 12.3.6 layered 字段赋值（L224-255）

```cpp
auto &l = d->layered;              // CamMoeLayeredInfo（49 个字段的结构体，见 tiling 头文件）
l.epWorldSize = world;  l.epRankId = rank;  l.ranksPerServer = ranks;  l.serverNum = servers;
l.rankInServer = rank % ranks;  l.moeExpertNum = experts;  l.bs = bs;
l.realMaxBs = maxBs;  l.maxBs = maxBs;  l.k = k;  l.h = hidden;
l.validRounds = 1U;  l.physicalRounds = rounds;  l.slotsPerServer = slots;
l.expertAlignment = expertAlignment;
l.epoch = epoch < 0 ? 0 : epoch;   // 负 epoch 兜底为 0
l.elementBytes = 2;  l.isHybridDeployment = Mc2TilingUtils::IsHybridDeployment() ? 1U : 0U;
```

- `CamMoeLayeredInfo`（cam_moe_layered_tiling.h L7-45）是 **kernel 与 host 之间的契约**：kernel 通过 `GetTilingData` 直接读这些字段，不再自己解析 attr。字段名与 08/09 章的布局一一对应（recordStride、partialStride、controlStride、各 plan 偏移、epoch、aivNum、totalWinSize、activeWindowBytes、windowRequiredBytes…）。
- `rankInServer = rank % ranks`：同机内编号（0..15），08 章分层代理编号的来源。
- `isHybridDeployment`：混部部署标志，`MakeWindowLayout` 在 A5 上用它选择 `kDataOffset`（08 章）。A3 走 `#else` 分支，该标志不影响 A3。
- `epoch < 0 ? 0 : epoch`：负 epoch（例如从未赋值的 attr）直接归零，避免 kernel 里 `ComposeFlag(epoch, phase)` 产生负代数（09 章 flag 协议要求非负）。

### 12.3.7 controlStride（L248-252）

```cpp
controlStride = AlignUp64(AllRoundCountPayloadBytes(rounds=1, expertsPerServer=128), 128);
// AllRoundCountPayloadBytes = 32 + 1×(4 + 128×4) = 548 → AlignUp64 → 640
```

- 每 (sourceRank → targetServer) 一条 count 控制 lane，lane 内是 `CountControlMeta(32B) + 每专家一个 int32 计数(128×4)`。按 128B 缓存行隔离（`CACHE_LINE_ISOLATION_BYTES=128`）——**flag 与计数绝不在同一缓存行**（09 章 flag 协议原则）。
- `AlignUp64(548, 128) = 640`：一个 lane 的步长。640×64 lanes = 40960B 的 control 区（12.6.2 重算）。

### 12.3.8 MakeWindowLayout 双算与校验（L256-274）——"两遍算术，逐位对账"

```cpp
auto w = MakeWindowLayout(moeExpertNum, epWorldSize, ranksPerServer, servers, rounds, slots,
                          recordStride, partialStride, k, isHybridDeployment);
l.totalWinSize = GetMaxWindowSize();                       // HCCL 注册的窗口容量（默认 8GB）
OP_TILING_CHECK(!ValidWindowLayout(w, ...) ||
                w.dispatchPayloadCapacity != dispatchWindowBytes ||
                w.localPartialBytes != localPartialWindowBytes ||
                w.returnPartialBytes != returnPartialWindowBytes ||
                w.stateLaneStride != stateLaneStride ||
                w.requiredBytes - w.stateOffset < stateWindowBytes ||
                !ValidWindowCapacity(w, GetMaxWindowSize()), ...);
```

- **为什么算两遍？** tiling 里的 `windowArithmetic` 链是"手写的、带溢检查的逐步累加"；`MakeWindowLayout`（plan.h L554-640）是"单函数表达式"。两者用**不同代码路径**算出同一组值，任何一处写错（对齐、漏项、乘错）都会导致不相等而**编译期报错**。这是"双算冗余"——宁可多算一遍，不让错误地址进 kernel。
- `totalWinSize = GetMaxWindowSize()`：HCCL 缓冲（默认 8GB，`HCCL_BUFFSIZE`）。`ValidWindowCapacity` 就是"requiredBytes ≤ totalWinSize"的检查（host_validation.h，已证实与 08 章 8GB 结论一致）。
- 校验失败时日志打印 `requiredBytes/configuredBytes/slots/recordStride/partialStride`——这正是 4096 token 超 8GB 时你在日志里看到的那几行。

### 12.3.9 maxProxyRank 与 plan 双算（L273-293）

```cpp
maxProxyRank = (servers-1)×ranks + (ranks-1);              // = 1×16+15 = 31
OP_TILING_CHECK(maxProxyRank >= worldU, ...);              // 必须 < 32
auto p = MakePlanLayout(bs, maxBs, k, experts, world, servers, ranksPerServer, rounds, slots);
OP_TILING_CHECK(!ValidPlanLayout(p, packetSlots, planElements) || planElements != planTotal ||
                p.packetCount != planPacketCount || ... || p.outboundBase != planSourceReturnBase + serversU ||
                p.outboundBytes != planSourceReturnBase + 3U*serversU ||
                p.outboundTotalBytes != planSourceReturnBase + 5U*serversU ||
                p.sendIngressBase != planSourceReturnBase + 5U*serversU + 2U || ...,
                ...);
```

- `maxProxyRank`：对端每张卡的同号代理的最大 rank 编号。若 ≥ world，说明"代理编号"超出 EP 域（拓扑自相矛盾）。
- plan 的恒等式组：`outboundBase = sourceReturnBase + servers`、`outboundBytes = +3×servers`、`outboundTotalBytes = +5×servers`、`sendIngressBase = +5×servers+2`、`sendIngressBytes = +7×servers+2`、`recvIngressBase = +9×servers+2`、`recvIngressBytes = +11×servers+2`——这 7 条就是 09 章 `MakePlanLayout` L757-764 的加法链，tiling 用自己的加法链**逐条对账**（12.6.1 重算）。
- 通过后把 `planElements`、`packetCountOffset`、`dispatchMemberCountOffset`、`packetSlotOffset`、`expertCountOffset`、`localExpertOffset`、`localExpertCountOffset`、`packetDescOffset`、`memberDescOffset` 写进 `CamMoeLayeredInfo`——kernel 直接读这些偏移找 plan 各区（13 章再展开）。

### 12.3.10 UB / workspace / BlockDim / TilingKey（L303-323）

```cpp
auto platform = PlatformAscendC(c->GetPlatformInfo());
l.aivNum = platform.GetCoreNumAiv();                       // A3 可用的 AIV 核数（48）
platform.GetCoreMemSize(CoreMemType::UB, l.totalUbSize);   // UB 总容量
const bool workspaceArithmetic =
    MulFits(aivNum, counterSlices, counterElements) &&
    MulFits(aivNum, 32, roundMaxScratchElements) &&         // 32 = 128B/4B，每核一个缓存行的 scratch
    AddFits(counterElements, roundMaxScratchElements, workspaceElements) &&
    MulFits(workspaceElements, 4, counterBytes);
OP_TILING_CHECK(aivNum == 0 || !ws || !workspaceArithmetic || counterBytes > WORKSPACE_BYTES ||
                totalUbSize < REQUIRED_NOTIFY_UB_BYTES, ...);
ws[0] = SYSTEM_NEED_WORKSPACE + AlignUp64(counterBytes);   // 16MB 系统区 + counter 区
```

- `counterElements = aivNum × (countSlicePadded + packetSlicePadded + memberCountSlicePadded) + aivNum × 32`：**每个 AIV 一列**（320 元素）+ 每核一个 32B 的 round scratch（给 kernel 每轮清零用）。A3（aiv=48）：`48×320 + 48×32 = 16896` 元素 → `counterBytes = 67584`。
- `ws[0] = 16MB + AlignUp64(67584) = 16MB + 67584`：**16MB 头给 MC2 系统区**（AICPU server type 预留），counter 区紧接其后（注释原文）。
- `SetBlockDim(aivNum)`：一个 AIV 核一个线程。
- `SetScheduleMode(1)`：单轮/流水调度（值 1 的具体含义由框架调度器解释，此处按注释与惯例取单轮模式，推断）。
- `SetTilingKey(23U)`：见 12.0。
- `SetComm`（L86-113，notify 版）：`crossServer`（servers>1）时声明 `AlltoAll=level1:hierarchy`（只连同号卡）；单机时 `level0:fullmesh;level1:pairwise`。A3 走 `#else` 分支（不建 A5 的 hcomm），返回 0 表示成功。

---

## 12.4 dispatch Tiling 逐行（cam_moe_dispatch_normal_layered_tiling.cc，294 行）

### 12.4.1 输入与校验（L73-132）

- 输入 desc 检查：`roce_context` int32、`x` bf16/fp16、`topk_weights` float、`topk_idx` int32、`layered_plan` int32；输出 `recv_x/recv_topk_idx/recv_topk_weights` 类型与形状联动（`recvTopkRows == recvRows` 等）。
- `Shape2D`：x `[bs,h]`、weights `[bs,k]`、topk_idx `[bs,k]`；并校验 `weightBs == bs`、`topkBs == bs`、`topkWidth == topk`——三路输入的 bs/k 必须完全一致（dispatch 的路由权重、选择、token 是同一批）。
- plan 校验：一维且 `长度 ≥ HeaderElements(32)`（至少装得下 PlanHeader，具体容量在 12.4.3 二次校验）。
- 拓扑校验（L121-132）：与 notify 相同的整除性要求，另加 `hidden > MAX_HIDDEN(8192)`、`recvRows <= 0` 等。

### 12.4.2 字段赋值与 chunk 切分（L134-166）

```cpp
l.recordStride      = DispatchRecordStride(h, k, elementBytes);   // 14400
l.dispatchChunkPackets = DispatchChunkPackets(maxBs, recordStride); // 09 章 = min(128KB/14400, maxBs) = 9
l.dispatchMaxChunks = DispatchMaxChunks(maxBs, recordStride);       // = 1 + (64-1)/9 = 8
OP_TILING_CHECK(dispatchChunkPackets == 0 || dispatchMaxChunks >= 0x1fffffff, ...);
l.partialStride     = PartialRecordStride(h, elementBytes);        // 28704
```

- `dispatchChunkPackets`：**一次 WQE 最多能塞的 packet 数**。128KB 是单次 RDMA 发送长度上限（`PARTIAL_CHUNK_BYTES`），除以单 packet 的 recordStride 得到 9；若 max_bs 更小则取 max_bs（小批量直接一次发完）。
- `dispatchMaxChunks`：把 64 个 packet 分成 `ceil(64/9)=8` 个 chunk。这个数进了 `stateLaneStride`（08 章 L634）与 `dispatchPipelineFlagBytes`（09 章 L626）——**chunk 数变了，整个窗口布局都变**，所以 tiling 必须先算。
- `>= 0x1fffffff` 的检查：chunk 数超出调度器状态区可表达的范围（约 5.4 亿），基本是防溢出的极限检查。

### 12.4.3 plan 双算与容量检查（L178-242）

与 notify 的 plan 链结构相同（12.3.5），但 dispatch 用 `l.maxBs` 与 `l.bs` 双参：`packetSlots = l.maxBs × servers`（plan 按容量建）、`planTotal` 按 `l.maxBs × world` 建 reverse 区。然后：

```cpp
OP_TILING_CHECK(planShape->GetStorageShape().GetDim(0) < planLayout.total, ...);
```

**plan 张量的实际容量必须 ≥ 布局要求的长度**——这是"notify 写的 plan 能不能装进 dispatch 读的 plan"的运行时防线。

### 12.4.4 normal 信息与 workspace（L244-278）

```cpp
data->normal.camMoeDispatchNormalInfo = { epWorldSize, epRankId, moeExpertNum, bs, k, h, totalWinSize };
workspace[0] = WORKSPACE_BYTES;                        // 先给 16MB
// ... 然后重算:
scratchElements = serverNum × (ranksPerServer+2) = 2×18 = 36;
scratchBytes = ((36+15)/16)×64 × aiv = 3×64×48 = 9216;
workspace[0] = max(16MB, Align32(9216)) = 16MB;       // 16MB 兜底
```

- `scratchElements = servers×(rps+2)`：每 server 一个调度 scratch 槽（+2 是收发各一个，推断）。
- workspace 是 16MB 兜底——dispatch 的调度器区远小于 16MB，所以 A3 上始终 16MB。

### 12.4.5 ConfigureMc2（L62-79）——TP 组的 AllGather

```cpp
const char *algConfig = crossServer ? "AlltoAll=level1:hierarchy"
                                    : "AlltoAll=level0:fullmesh;level1:pairwise";
Mc2CcTilingConfig config(epGroup, 8U, algConfig);   // 8 = uint8 的 rank 宽度?（推断）
config.SetCommEngine(mc2tiling::AIV_ENGINE);
config.GetTiling(mc2InitTiling);  config.GetTiling(mc2CcTiling1);
config.SetGroupName(tpGroup);  config.SetOpType(6U);  config.SetAlgConfig("AllGather=level0:ring");
config.GetTiling(mc2CcTiling2);
```

- `mc2CcTiling2` 就是 **TP 组的 AllGather**（`level0:ring`）：dispatch 需要在 TP 组内收集 token 做路由。`SetOpType(6U)` 是算子类型编号（由 MC2 框架约定，推断，不做断言）。
- 两个 group 的 tiling blob 都塞进 `CamMoeDispatchNormalLayeredTilingData.normal`（继承自非分层 dispatch 的 tiling 结构）——kernel 侧 `Init` 会按 `mc2InitTiling / mc2CcTiling1 / mc2CcTiling2` 顺序初始化通信。

### 12.4.6 BlockDim / TilingKey（L280-282）

```cpp
context->SetBlockDim(platform.CalcTschBlockDim(aiv, 0, aiv));
context->SetScheduleMode(1);
context->SetTilingKey(13000U);
```

`CalcTschBlockDim(aiv, 0, aiv)`：以全部 AIV 为调度块（tsch 模式），dispatch 的 kernel 是 tsch（任务流）式调度，与 notify 的直接 `SetBlockDim(aivNum)` 不同——13/14 章会看到 notify kernel 与 dispatch kernel 的调度结构确实不同。

---

## 12.5 combine Tiling 逐行（cam_moe_combine_normal_layered_tiling.cc，311 行）

### 12.5.1 常量与 attrs（L9-40）

```cpp
constexpr uint32_t MAX_RANKS_PER_SERVER = 16U;
// A3 超节点单节点 16 卡；原来按 8 卡节点写的上限会让 16 卡的 combine tiling
// 直接失败（Failed to execute tiling function），而 dispatch 侧没有这个限制。
```

- **MAX_RANKS_PER_SERVER=16 的来历**：combine 的窗口把 owner 区按 `ranksPerServer` 张子表排布（09 章 CombineWindowLayout），原作者按 8 卡节点写死上限 8，A3 是 16 卡 → tiling 直接失败。本仓库把它改成 16 并在注释里说明了"dispatch 侧没有这个限制"（**已证实**，含中文注释原文）。
- `PROGRESS_STRIDE_BYTES = COMBINE_FLAG_STRIDE = 64`：进度区一个条目的步长（64B，缓存行隔离）。
- A3：`RDMA_UB_BYTES=32`、`HCOMM_UB_BYTES=0`、`PEER_COPY_UB_BYTES=4096`。

### 12.5.2 校验链（L113-149）

与 dispatch 相比多了几项：

```cpp
OP_TILING_CHECK(windowCapacity <= 0, ...);   // 仅 __DAV_C310__（A5）分支
world % ranksPerServer != 0 || experts % world != 0 || experts % (world/ranksPerServer) != 0 ||
maxBs <= 0 || ownerCapacity <= 0 || ownerCapacity > maxLocalRows || invocationId <= 0 ||
windowCapacity < 0 || outRows > maxBs || topk > MAX_TOPK || hidden > MAX_HIDDEN ||
world/ranksPerServer > MAX_SERVERS || ranksPerServer > MAX_RANKS_PER_SERVER || ...
```

- `ownerCapacity > maxLocalRows`：owner 行数不能超过本 rank 理论上能拥有的最大行数（`world×maxBs×topk` 上限检查，`maxLocalRows` 由 `MulFits` 链算出）。
- `invocationId <= 0` 报错：combine 的 `epoch` 来自调用代数，必须为正（deep_ep.cpp 从 1 开始自增）。
- `windowCapacity < 0`：允许 0（A3 时 Python 层没传 → 0），但不允许负数。
- A5 分支要求 `windowCapacity > 0`：A5 依赖显式注册的窗口容量，A3 不依赖（`#ifdef __DAV_C310__`，已证实）。

### 12.5.3 字段赋值与窗口（L151-236）

```cpp
l.epoch = invocationId;  l.recordStride = DispatchRecordStride(...);  l.partialStride = PartialRecordStride(...);
auto window = MakeWindowLayout(...);
l.totalWinSize = GetMaxWindowSize();
if (windowCapacity > 0) l.totalWinSize = min(totalWinSize, windowCapacity);   // 显式容量兜底
...
const auto combineWindow = MakeCombineWindowLayout(window, serverNum, ranksPerServer,
                                                   localExperts, ownerCapacity, maxBs, h, elementBytes);
OP_TILING_CHECK(combineWindow.requiredBytes != checkedCombineBytes ||
                combineWindow.requiredBytes > l.totalWinSize ||
                combineWindow.ownerStageOffset % ALIGN_BYTES ||
                ... 16 项对齐/包含检查 ...);
```

- **windowCapacity 兜底**：`totalWinSize` 默认 8GB；若 Python 层给了更小的 `layered_window_bytes`，取两者较小值，并用它校验 combine 窗口必须装得下（A3 兜底 8GB，已证实）。
- combine 窗口 = 09 章 `MakeCombineWindowLayout`：owner 行区（`ownerCapacity×h×2B`）、专家基址表、proxy 残差区、source 残差区、五组 flag 区（ownerReady/ownerConsumed/serverReady/sourceReady/sourceConsumed，每组 64B/条）。`checkedCombineBytes` 由 host_validation.h 的 `ValidCombineWindowArithmetic` 独立算出，再与 `MakeCombineWindowLayout().requiredBytes` 对账——又是"双算"。
- 16 项 `% ALIGN_BYTES(32)` / `% COMBINE_FLAG_STRIDE(64)` 对齐检查：owner 区 32B 对齐、flag 区 64B 缓存行对齐——**一个 flag 一条缓存行**（09 章 flag 协议）。

### 12.5.4 chunk / worker / progress（L274-292）

```cpp
const uint64_t chunkPackets = max(1, min(maxBs, PARTIAL_CHUNK_BYTES(128KB) / combineWindow.partialStride(28672)));
// = max(1, min(64, 4.57→4)) = 4
const uint64_t maxChunks = 1 + (maxBs - 1) / chunkPackets;      // 1 + 63/4 = 16
const uint64_t workerCount = aiv > serverNum ? aiv - serverNum : aiv;  // 48-2 = 46
const uint64_t progressBytes = serverNum × workerCount × 64;    // 2×46×64 = 5888
```

- `chunkPackets=4`：一次 WQE 最多发 `128KB/28672 = 4.57 → 4` 个 partial 记录（combine 的 partial 步长比 dispatch 的 recordStride 更大）。
- `maxChunks=16`：64 个 token 分 4 包 = 16 块。
- `workerCount = aiv - serverNum`：combine kernel 每 server 占掉一个 AIV 做"代理/调度"（推断，14/15 章 kernel 里验证），剩下的 46 个核才是搬运工。
- `progressBytes = servers × workers × 64B`：每 (server, worker) 一个 64B 进度条目，kernel 用它报告"我搬完哪一块了"。

### 12.5.5 UB / workspace / BlockDim（L254-299）

```cpp
expertBaseEntries = localExperts + 1 = 9;  expertBaseBytes = 9×4 = 36 → Align32 = 64;
expertBaseBytes > (1<<21)-1 报错;                       // 2MB 上限（UB 段内嵌）
copyUbBytes = 64 + 4096 = 4160;
combineUbBytes = RDMA(32) + HCOMM(0) + 4160 + 2×CombinePartialUbBytes(h) + CombineOwnerRowUbBytes(h, 2);
// = 32 + 4160 + 2×28672 + 14336 = 75872（+progressBytes 5888 → 81760）
OP_TILING_CHECK(totalUbSize < combineUbBytes, ...);
workspace[0] = max(16MB, progressBytes);                // 16MB
```

- `2×CombinePartialUbBytes(h)`：kernel 要在 UB 里同时装"收进来的一个 partial"和"累加用的一个 partial"，各 `AlignUp(7168×4)=28672B`。
- `CombineOwnerRowUbBytes(h,2) = AlignUp(7168×2)=14336`：一次搬运一整个 owner 行。
- 合计约 81.8KB < UB（约 192KB/核）——UB 预算成立。
- `workspace[0] = max(16MB, 5888) = 16MB`。

---

## 12.6 工作例：bs=maxBs=64, world=32, rps=16, servers=2, experts=256, k=8, h=7168

### 12.6.1 plan 链重算（与 09 章 MakePlanLayout 逐项对应）

| 段 | 公式（plan.h 行号） | 值 |
| --- | --- | --- |
| packetCount | `HeaderElements()` L743 | 32 |
| dispatchMemberCount | `+rounds×servers` L744 | 34 |
| packetSlot | `+rounds×servers` L745 | 36 |
| expertCount | `+maxBs×servers` L751 | 164 |
| localExpertOffset | `+rounds×servers×expertsPerServer` L752 | 420 |
| localExpertCount | `+LocalExpertNum(8)` L753 | 428 |
| packetDesc | `+8` L754 | 436 |
| memberDesc | `+rounds×servers×slots×4` L755 | 948 |
| sourceReturnBase | `+rounds×servers×slots×k×3` L756 | 4020 |
| outboundBase | `+servers` L757 | 4022 |
| outboundBytes | `+2×servers` L758 | 4026 |
| outboundTotalBytes | `+2×servers` L759 | 4030 |
| sendIngressBase | `+2` L760 | 4032 |
| sendIngressBytes | `+2×servers` L761 | 4036 |
| recvIngressBase | `+2×servers` L762 | 4040 |
| recvIngressBytes | `+2×servers` L763 | 4044 |
| reverseCount | `+2×servers` L764 | 4048 |
| reverseReturnBase | `+servers` L765 | 4050 |
| reversePacket | `+servers` L766 | 4052 |
| reverseMember | `+world×maxBs×2` L767 | 8148 |
| total | `+world×maxBs×k×4` L768 | **73684** |

与 tiling 恒等式组核对：`outboundBase(4022) == 4020+2 ✓`、`sendIngressBase(4032) == 4020+5×2+2 ✓`、`recvIngressBytes(4044) == 4020+11×2+2 ✓`、`reverseCount(4048) == 4020+28 ✓`。

### 12.6.2 notify 关键值

- `recordStride = Align32(Align32(7168×2) + 8×8) = Align32(14336+64) = 14400`（已证实）。
- `partialStride = Align32(32 + 7168×4) = 28704`（已证实）。
- `controlStride = AlignUp64(32 + (4+128×4), 128) = 640`；`controlBytes = 640×2×32 = 40960`。
- `counterSlices = 256+32+32 = 320`；`counterBytes = 48×320×4 + 48×32×4 = 61440+6144 = 67584`。
- `ws[0] = 16MB + 67584`。
- `stateLaneStride = 16 + 256 + 8 = 280`；`stateWindowBytes = 4×280×8 = 8960`。
- 窗口总长（手算，公式取 plan.h L554-640）：`requiredBytes ≈ 2,002,779,776 B ≈ 1.87 GiB`，其中 `localPartialBytes = 256×4×64×28704 = 1,881,145,344 B ≈ 1.75 GiB` 占绝对大头。该值 < 8GB（HCCL_BUFFSIZE），所以 bs=64 的 A3 配置能跑通（推断判定：日志未报 8GB 错误即通过）。
  - 更正记录：早期版本误算为 `1,881,161,728 / 2,002,796,160`（差 16,384 = 128×128，来源是把 `256×64` 的中间乘积错加了一次）；本次按 plan.h L554-640 逐行重推得到 `requiredBytes = stateOffset(2,002,770,816) + stateWindowBytes(8,960) = 2,002,779,776`，与 08 章 L291 的 `1,881,145,344` 一致。

> 手算说明：上面所有中间值与 `requiredBytes` 均按 plan.h 公式逐项手算核对；最终数值是否与线上日志完全一致，建议以第 16 章列出的运行脚本实测核对。

### 12.6.3 dispatch 关键值

- `dispatchChunkPackets = min(131072/14400, 64) = min(9.10→9, 64) = 9`。
- `dispatchMaxChunks = 1 + (64-1)/9 = 8`。
- `dispatchPayloadCapacity = 2×2×928544 = 3,714,176 B ≈ 3.54 MiB`（`dispatchBatchStride=928544` 见 12.3.4 链）。
- `workspace[0] = max(16MB, 9216) = 16MB`。

### 12.6.4 combine 关键值

- `chunkPackets = max(1, min(64, 131072/28672)) = 4`；`maxChunks = 16`。
- `workerCount = 48-2 = 46`；`progressBytes = 2×46×64 = 5888`。
- `combineUbBytes = 32 + 4160 + 57344 + 14336 + 5888 = 81,760 < UB`（手算）。
- `expertBaseUbBytes = Align32((8+1)×4) = 64`。

---

## 12.7 三个 Tiling 对照表

| 维度 | notify | dispatch | combine |
| --- | --- | --- | --- |
| TilingKey | 23 | 13000 | 13000 |
| BlockDim | `aivNum`（直设） | `CalcTschBlockDim(aiv,0,aiv)` | `CalcTschBlockDim(aiv,0,aiv)` |
| plan 角色 | 生产者（算长度） | 消费者（校验容量） | 消费者（校验容量） |
| 通信组 | `comm_group`（1 个） | `group_ep`+`group_tp`（AllGather） | `ep_group_name`+`tp_group_name` |
| 窗口 | MakeWindowLayout | MakeWindowLayout | MakeWindowLayout + MakeCombineWindowLayout |
| 特有字段 | expertAlignment、epoch、counter 区 | dispatchChunkPackets、dispatchMaxChunks | ownerCapacity、invocationId、windowCapacity、chunkPackets |
| workspace | 16MB+67584 | 16MB | 16MB |
| 双算对账 | window+plan 全字段 | window+plan 全字段 | window+plan+combine 窗口 |

---

## 12.8 严谨性备注

1. **已证实**：三个 tiling 文件全部行号、字段、常量、TilingKey 均来自本次会话逐字阅读；`MAX_RANKS_PER_SERVER=16` 的中文注释原文、`slots != maxBs` 校验、`epoch<0→0` 兜底、`windowCapacity` 的 `min` 兜底均为源码字面。
2. **已证实（不一致）**：InferNotify L29 用 `get(9U)`（expert_alignment）当作 `maxBs`，与 tiling 的 `MAX_BS=8` 不一致，导致 plan 张量上界偏大。属"安全但错误放大"，已在本章 12.2.1 明确标注。
3. **推断**：`SetScheduleMode(1)` 的调度语义、`SetOpType(6U)` 的算子编号含义、`scratchElements = servers×(rps+2)` 中 +2 的确切用途、`workerCount = aiv - serverNum` 中"每 server 占 1 个 AIV"的职责分工——这几处只有代码注释/惯例支撑，无运行时证据，已在正文标注"推断"。
4. **手算值**：12.6 的全部数值由本文公式逐项手算，未与运行日志比对；其中 `requiredBytes≈2,002,779,776`（已按 plan.h L554-640 重推核对，见 12.6.2 更正记录）请以第 16 章运行脚本实测为准。
5. 与 08/09 章交叉引用关系：08 章给"窗口长什么样"，09 章给"plan 怎么排"，本章给"host 编译期怎么把这些算出来并双重校验"。三者共同构成 kernel（13/14/15 章）的输入契约。
