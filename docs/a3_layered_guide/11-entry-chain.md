# 11 · 入口链：从 Python 一行调用到 aclnn（谁在什么时候决定分层）

> 本讲对象：`python/deep_ep/deep_ep/strategies/normal_strategy.py`、`csrc/deepep/deep_ep.cpp`
> （构造函数 / `GetLayeredProtocol` / `layered_topology` / `internode_dispatch` / `internode_combine`）、
> `csrc/deepep/layered_config.hpp`、三个 `op_api/aclnn_*layered.cpp`。
> 目标：看清楚"分层模式在哪一层被打开、由哪个环境变量、经过哪些断言、最终变成哪些 aclnn 传参"。

---

## 11.0 三层入口，各管什么

```
第 1 层 Python（normal_strategy.py）   —— 决定"走不走分层"，做 BF16-only 门禁
第 2 层 C++ Host（deep_ep.cpp）        —— 解析拓扑、算 max_bs/plan、按顺序发 3 个 aclnn
第 3 层 aclnn（op_api/*.cpp）          —— 设置 HCCL server type=MTE，转调 aclnnop
```

三层的分工不是随意切的：Python 知道自己传的 dtype/quant，C++ 知道 rank/world 与 tensor 形状，
aclnn 知道 CANN 的 HCCL 接口。**每层只做自己能可靠判断的事**，避免错层判断带来的误杀或漏判。

---

## 11.1 第 1 层：Python 策略（normal_strategy.py）

### 11.1.1 开关：`num_rdma_ranks > 1`

```python
if self.runtime.get_num_rdma_ranks() > 1:      # 跨机
    ...
    return self._internode_dispatch(...)
return self._intranode_dispatch(...)
```

`get_num_rdma_ranks()` 来自 C++ Buffer 的 `num_rdma_ranks`（见 11.2）。**判据是"rdma rank 数 > 1"**，
不是"低延迟模式"、不是"是否有环境变量"。
为什么用它？因为在 A2/A3 的分层语境里，`num_rdma_ranks` 语义就是"跨机的 server 数"——
>1 就意味着至少两个 server、需要 level1 跨机链路。这是最直接的物理判据。

### 11.1.2 BF16/FP16 门禁（L103-112 附近）

```python
if self.runtime.get_num_rdma_ranks() > 1:
    if quant_mode not in (None, "bf16") or isinstance(x, tuple) or int8_flag:
        raise ValueError("normal layered dispatch currently supports BF16/FP16 only")
```

三个触发条件：
- `quant_mode not in (None, "bf16")`：调用方显式要了 fp8/int8 量化。
- `isinstance(x, tuple)`：Python 侧把"数据+scale"打包成 tuple 传入，即量化数据。
- `DEEP_NORMAL_MODE_USE_INT8_QUANT=1`：环境变量强制 int8。

**为什么必须在 Python 侧拦？** 因为 C++ 的断言（11.2.3）虽然也会拦，但 Python 侧先拦能在**分配大 tensor 之前**失败，
避免"先花几十 GB 分配、再报错"；且报错信息能带上 Python 调用栈，定位更快。
C++ 侧同样的断言（deep_ep.cpp L770-773）是**第二道防线**，防止有绕过 Python 的 C++ 调用方。

### 11.1.3 `_internode_dispatch` / `_internode_combine` 只是转调

```python
def _internode_dispatch(self, ...): return self.runtime.internode_dispatch(...)
def _internode_combine(self, ...):  return self.runtime.internode_combine(...)
```

`self.runtime` 是绑定 C++ `Buffer` 的对象。真正逻辑在 C++（11.2）。

---

## 11.2 第 2 层：C++ Buffer（deep_ep.cpp）

### 11.2.1 构造函数：分层模式在此确定（L81-114）

```cpp
soc_version = op::GetCurrentPlatformInfo().GetSocVersion();
num_rdma_ranks = 1; num_nvl_ranks = num_ranks; rdma_rank = rank; nvl_rank = rank;
if (soc_version == ASCEND910B) { ...A2 固定 8 卡一组... }

const bool isA3OrA5 = soc_version == ASCEND910_93 || soc_version == ASCEND950;
if (isA3OrA5 && std::getenv("DEEPEP_LAYERED_RANKS_PER_SERVER") != nullptr) {
    const LayeredTopology topology = layered_topology(rank, num_ranks);
    num_rdma_ranks = topology.server_num;
    num_nvl_ranks = topology.ranks_per_server;
    rdma_rank = rank / topology.ranks_per_server;
    nvl_rank = rank % topology.ranks_per_server;
    layered_mode = num_rdma_ranks > 1;
    if (layered_mode) layered_protocol = GetLayeredProtocol(soc_version);
}
```

逐句：
- **默认**：`num_rdma_ranks=1`，即"不分层、全节点内"。这样未设环境变量时行为与老路径完全一致（安全默认）。
- **A2**：`ASCEND910B` 按 `A2_MAX_HCCS_PEERS`（通常 8）切组，与 A3 的 `DEEPEP_LAYERED_RANKS_PER_SERVER` 是**两套机制**，
  不要混淆。
- **A3/A5**：只有 `DEEPEP_LAYERED_RANKS_PER_SERVER` **环境变量存在**时才尝试分层。
  这不是"有变量就分层"——`layered_mode = server_num > 1` 才是最终判据：单机（server_num=1）设了变量也不会进入分层。
- `rdma_rank`（全局 server 号）= `rank / ranks_per_server`；`nvl_rank`（节点内号）= `rank % ranks_per_server`。
  **这两个式子是后面所有"同号卡"地址计算的地基**：跨机只连 `rdma_rank` 相同、`nvl_rank` 相同的卡。

### 11.2.2 协议选择：`GetLayeredProtocol`（L48-69）

```cpp
if (socVersion == ASCEND910_93) {
    assert(value == nullptr || strcmp(value,"roce")==0);   // A3 只允许 roce（或未设）
    return CAM_MOE_LAYERED_PROTOCOL_ROCE;
}
if (socVersion == ASCEND950 && value==nullptr) return ROCE;
if (value && strcmp(value,"roce")==0) return ROCE;
if (socVersion == ASCEND950 && value && strcmp(value,"uboe")==0) return UBOE;
assert(false);   // 非法组合
```

- **A3 强制 roce**：A3 没有 UBOE 数据面（UBOE 是 A5 的 Unified Bus over Ethernet 路径）。
  如果用户在 A3 上写 `DEEPEP_LAYERED_PROTOCAL=uboe`，这里直接断言失败，而不是"忽略变量悄悄用 roce"——
  静默降级会让用户以为在用 UBOE，得到错误的性能预期。
- **A5**：可 roce 可 uboe，默认 roce。UBOE 需要显式设置。
- 这个分支保证：下游 `layered_context_manager->Create(..., layered_protocol, ...)`（仅 A5）拿到的协议一定与 SoC 匹配。

### 11.2.3 A5-only 的 hcomm 上下文（L126-160）

```cpp
const bool layeredEngineSoc = (soc_version == ASCEND950);
if (layered_mode && layeredEngineSoc) {
    ... HcomGetCommHandleByGroup / HcclGetCommName ...
    layered_context_manager = std::make_unique<LayeredCommContextManager>();
    LayeredCommResource resource;
    const HcclResult contextRet = layered_context_manager->Create(
        layeredComm, contextTag, layered_protocol, num_nvl_ranks, 1U, resource);
    HCCL_CHECK(contextRet);
    layered_window_bytes = resource.windowBytes;
    ... layered_context = from_blob(resource.engineContext, {elements}, int_options);
}
```

**A3 绝不进入这个块**。为什么？L127-134 注释给了三条理由（本仓作者原话意译）：
1. A5 分层数据面跑在 hcomm channel 上，需要 AIV engine 上下文绑定到算子所在通信域；
2. A3（910_93）**没有 `COMM_ENGINE_AIV` 后端**，`HcclEngineCtxGet` 返回 `HCCL_E_PARA`；
3. A3 的通信域由 op_host tiling 用 `Mc2CcTilingConfig` 声明 `AlltoAll=level1:hierarchy + AIV_ENGINE`、
   aclnn 设 server type=MTE 建立；kernel 用 `GetHcclContext` 读 `aiRMAInfo` 直接发 RDMA WQE，
   **不用任何 `Hccl<AICPU>` 对象**。

所以 A3 上没有 `layered_context`（C++ 侧）。但 dispatch 需要把这个"上下文 tensor"作为输入传给 aclnn——
A3 分支在 `internode_dispatch` 里做了兜底（11.2.4 的 L789-791：`at::empty({1})` 占位）。
这是"接口统一、平台分支填不同内容"的写法：A3 传一个哑元，kernel 也不读它（A3 kernel 的 Init 走 `aiRMAInfo` 分支）。

**这是 G1/G11 的核心**：A3 不创建、不依赖 hcomm engine context；缺失时不是崩溃，而是用占位 tensor。

### 11.2.4 `internode_dispatch`：一次 dispatch 的完整 host 编排（L769-854）

```cpp
if (layered_mode) {
    EP_HOST_ASSERT_S(!use_quant, ...);                       // 第二道 BF16 门禁
    EP_HOST_ASSERT_S(dtype==BF16||Half, ...);
    EP_HOST_ASSERT_S(expert_alignment > 0, ...);
    const int64_t max_bs = round * per_round_tokens;          // 关键：max_bs 的定义
    EP_HOST_ASSERT_S(max_bs > 0, ...);
    const int32_t slots_per_server = static_cast<int32_t>(max_bs);   // slots=max_bs

    char hcom_ep_name[HCOMM_NAME_LEN];                        // 取 EP 通信域名
    ...
#ifdef __DAV_C310__
    EP_HOST_ASSERT_S(layered_context.defined(), ...);         // A5 必须有真上下文
#else
    if (!layered_context.defined()) layered_context = at::empty({1}, int_options);  // A3 占位
#endif

    const auto plan_layout = layered_plan_layout(max_bs, num_topk, num_experts,
                                                 num_ranks, num_rdma_ranks, max_bs);   // slots=max_bs
    auto recv_tokens_per_expert_i32 = at::empty({num_local_experts}, int_options);
    auto plan = at::empty({plan_layout.total}, int_options);
    auto expert_total = at::empty({1}, int_options);
    const int64_t epoch = ++layered_epoch;                    // 每批自增

    EXEC_NPU_CMD(aclnnNotifyDispatchNormalLayered, layered_context, expert_ids, hcom_ep_name,
                 notify_rank_size, notify_rank_id, notify_ranks_per_server, notify_moe_experts,
                 notify_slots_per_server, epoch, notify_hidden, notify_max_bs, notify_expert_alignment,
                 recv_tokens_per_expert_i32, plan, expert_total);

    const int64_t actual_total = expert_total.to(at::kCPU).item<int32_t>();   // 回读全局 compact 行数
    EP_HOST_ASSERT_S(actual_total >= 0, ...);
    const int64_t recv_rows = std::max(actual_total, 1);      // 至少 1 行（空 batch 也要给合法 tensor）

    auto recv_x = at::empty({recv_rows, hidden}, x.options());                 // 实际接收容量
    auto recv_topk_idx_i32 = at::full({recv_rows, num_topk}, INVALID_SLOT, int_options);
    auto recv_topk_weights = at::zeros({recv_rows, num_topk}, float);

    EXEC_NPU_CMD(aclnnCamMoeDispatchNormalLayered, layered_context, new_x, new_topk_weights, expert_ids, plan,
                 hcom_ep_name, ep_world, ep_rank, hcom_ep_name, moe_experts, ranks_per_server, max_bs,
                 recv_x, recv_topk_idx_i32, recv_topk_weights);
    ...
    return { recv_x, empty_scales, recv_topk_idx, recv_topk_weights, compact_counts,
             empty_src_idx, plan, plan.narrow(local_expert_count,...), plan.narrow(local_expert_offset,...),
             recv_tokens_per_expert_i32, handle_marker, empty_event };
}
```

逐点解释"为什么"：
- **`max_bs = round * per_round_tokens`**：这是本仓对"每 rank 每批最大 token"的定义。
  默认 `round=1, per_round_tokens=8192`（构造函数 L173-175），即默认 max_bs=8192。
  但测试脚本会把它调小（如 64/256），因为窗口随 max_bs 增长。**`max_bs` 是窗口容量的直接输入**：
  `slots_per_server = max_bs`，进而 `localPartialBytes = 1024 × slots × 28704`。
  这是"为什么 4096 tokens 会爆 128GB 窗口"的最上游：`DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS` 或 max_bs 直接进窗口公式。
- **`slots_per_server = max_bs`**：tiling 里强制 `slots == maxBs`（见 12 章），即每轮槽位等于整批容量。
  这简化了"token→slot"映射：slot 号直接用 token 在批内的下标。
- **`epoch = ++layered_epoch`**：每批 +1，写进 plan header，供接收方 `ComposeFlag` 区分新旧批次（见 09.2.1）。
- **`plan = at::empty({plan_layout.total})`**：plan tensor 大小由 `layered_plan_layout` 算（=MakePlanLayout 的 total），
  是 int32 元素数。与 C++ 侧 `kLayered*` 常量严格对应（见 layered_config.hpp L13-17）。
- **必须"notify → 回读 expert_total → 再 dispatch"三步串行**：dispatch 需要先知道 `recv_rows`（接收缓冲多大）
  才能分配 `recv_x`。`expert_total` 是 notify 算出的全局 compact 行数，`to(at::kCPU)` 强制一次 D2H 同步。
  **这是当前实现的同步点，也是性能瓶颈之一**（05/07 文档记录 notify 平均 5503us 的主因之一）。
- **`recv_rows = max(actual_total, 1)`**：即使 0 个 token，也返回 1 行，避免 `at::empty({0, hidden})` 在后续 kernel 里
  出现 0 步长导致的除法/映射异常。

### 11.2.5 `internode_combine`：ABI 校验 + 单 aclnn（L995-1052）

```cpp
if (layered_mode) {
    EP_HOST_ASSERT_S(expand_scales 是 1 个 int 且值 == 0x4C48444C("LHDL"), ...);  // 确认是 layered dispatch 的产物
    auto plan_header_cpu = send_head.narrow(0,0,32).to(at::kCPU).contiguous();
    const auto *plan_header = reinterpret_cast<const PlanHeader *>(plan_header_cpu.data_ptr<int32_t>());
    EP_HOST_ASSERT_S(
        plan_header->magic == PLAN_MAGIC && plan_header->version == PLAN_VERSION &&
        plan_header->worldSize == num_ranks && plan_header->rankId == rank &&
        plan_header->ranksPerServer == num_nvl_ranks, ...);      // 拓扑必须与当前 Buffer 一致

    EP_HOST_ASSERT_S(x.dim()==2 && x.is_contiguous() && x.size(1)==plan_header->hiddenSize, ...);
    // 行数必须等于各 expert 计数之和
    int64_t expected_rows = sum(countOuter); assert(x.size(0) == max(expected_rows,1));
    EP_HOST_ASSERT_S(topk_idx.size(0) == plan_header->bs, ...);

    const int64_t owner_capacity = std::max(plan_header->globalCombineRows, 1);
    auto combined_x = torch::empty({plan_header->bs, plan_header->hiddenSize}, x.options());
    const int64_t invocation_id = ++layered_combine_epoch;
    const int64_t window_capacity = layered_window_bytes;

    EXEC_NPU_CMD(aclnnCamMoeCombineNormalLayered, layered_context, x, send_head, hcom_ep_name,
                 num_ranks, rank, hcom_ep_name, combine_moe_experts, combine_real_max_bs,
                 round, per_round_tokens, num_nvl_ranks, topk, combine_max_bs,
                 owner_capacity, invocation_id, window_capacity, combined_x);
}
```

- **"LHDL" handle 校验**：combine 必须消费"由同一次 layered dispatch 产生的 plan"。若传入的是别的路径的 tensor
  （例如非分层 dispatch 的 output），magic 不对 → 直接报错，而不是用错 ABI 读 plan 导致乱码。
- **plan_header 回读校验（magic/version/worldSize/rankId/ranksPerServer）**：防止"A 卡的 plan 被 B 卡拿来 combine"
  这种拓扑错配。`rankId == rank` 确保这是本卡的 plan。
- **expected_rows = Σ countOuter**：combine 的输入 x 行数必须精确等于"各 local expert 实际收到的 member 数之和"。
  这是对 dispatch 输出形状的二次确认（dispatch 用 `recv_rows` 分配，combine 再验证一遍）。多一行少一行都报错。
- **`owner_capacity = max(globalCombineRows, 1)`**：combine 的 owner 暂存区按"全局 compact 行数"预留（该值由 notify 的 BaseAck 回程算出，
  写进 plan_header）。为什么用全局值而不是本 rank 的？因为一个 owner 可能收到来自任意源 rank 的 member，最坏情况是整个全局行数。
- **`invocation_id = ++layered_combine_epoch`**：combine 也有自己的 epoch，理由同 dispatch（区分复用窗口的新旧批）。
  注意 combine 不读 plan 里的 epoch，而是用它自己的 `invocationId` 属性——因为 combine 的 flag 写在 combine 自己的窗口区（08.3）。
- **`window_capacity = layered_window_bytes`**：A3 上这个值是 0（没走 `Create`），combine tiling 里 `windowCapacity<=0` 就用
  `GetMaxWindowSize()` 兜底（见 12 章 combine tiling）。这是 A3 的又一处"接口统一、分支兜底"。

---

## 11.3 `layered_config.hpp`：host 与 device 的 ABI 镜像

### 11.3.1 `layered_topology`（L94-109）

```cpp
parsed = strtol(getenv("DEEPEP_LAYERED_RANKS_PER_SERVER"));
assert(parsed > 0 && parsed <= INT32_MAX);          // 必须是正 int32
assert(world_size > 0 && world_size % parsed == 0);// 必须整除
assert(world_size / parsed <= 32);                  // server 数 ≤ 32
assert(rank in [0, world));
return {ranks_per_server, world_size/ranks_per_server, rank % ranks_per_server};
```

四条断言逐一防：
- `parsed>0 && ≤INT32_MAX`：防 0、负数、溢出。
- `world % rps == 0`：**必须整除**，否则最后一个 server 不完整，分层拓扑无意义。
- `server_num ≤ 32`：与 device 端 `MAX_SERVERS=32`（notify tiling）一致；超过则 device 数组越界。
- `rank∈[0,world)`：防非法 rank。

**这就是"为什么 2×16 可行、3×11 不行、64 卡一机不行"的宿主侧原因**：16 整除 32、server_num=2≤32。

### 11.3.2 `layered_plan_layout`（L64-92）——与 device `MakePlanLayout` 逐项对应

```cpp
local_experts = experts / world;            // 每 rank 专家数
experts_per_server = experts / servers;     // 每 server 专家数
packet_count          = 32;                              // header
dispatch_member_count = packet_count + servers;
packet_slot           = dispatch_member_count + servers;
expert_count          = packet_slot + max_bs*servers;
local_expert_offset   = expert_count + servers*experts_per_server;
local_expert_count    = local_expert_offset + local_experts;
packet_desc           = local_expert_count + local_experts;
member_desc           = packet_desc + servers*slots*4;
source_return_base    = member_desc + servers*slots*topk*3;
... outbound/ingress 段 ...
reverse_packet = reverse_return_base + servers;
reverse_member = reverse_packet + world*max_bs*2;
total = reverse_member + world*max_bs*topk*4;
```

**必须与 cam_moe_layered_plan.h 的 `MakePlanLayout` 一字不差**（09.5）。这是 ABI 的"两份定义"：
host 用这份算 tensor 大小，device 用那份算偏移。任何一边改了加法顺序而另一边没改，就会错位。
注释 L11-12 原话："These values are counts of int32 elements, not bytes. Keep them in sync with cam_moe_layered_plan.h."。

---

## 11.4 第 3 层：aclnn 三个入口

三个 aclnn 文件结构几乎相同，核心只有两件事：

### 11.4.1 设置 HCCL server type = MTE（A3）或等价（A5）

```cpp
// aclnn_notify_dispatch_normal_layered.cpp
#if __DAV_C310__  (A5)
    HcclServerType serverType = HcclServerType::HCCL_SERVER_TYPE_AICPU;
#else            (A3)
    HcclServerType serverType = HcclServerType::HCCL_SERVER_TYPE_MTE;
#endif
NnopbaseSetHcclServerType(opExecutor, serverType);
```

- **A3 必须 MTE**：A3 的 AIV engine context 通过 MTE server 类型建立；
  若用 AICPU，HCCL 会尝试走 AICPU 引擎（A3 没有 COMM_ENGINE_AIV 对应实现），导致 `aiRMAInfo` 不发布。
- **A5 用 AICPU**：A5 的 hcomm channel 需要 AICPU 引擎上下文。
- `NnopbaseSetHcclServerType` 是 **weak symbol**（见下），若 CANN 版本未导出该符号，调用被跳过而非链接失败——
  这是 G10 host 兼容性的一部分。

### 11.4.2 weak symbol 的优雅降级

```cpp
extern "C" void NnopbaseSetHcclServerType(...) __attribute__((weak));
if (NnopbaseSetHcclServerType != nullptr) {
    NnopbaseSetHcclServerType(opExecutor, serverType);
}
```

**为什么 weak？** aclnn 二进制要与多个 CANN 小版本共存。某些旧 CANN 没有这个 API。
若强链接，加载即失败；用 weak + null 检查，则在旧 CANN 上"不设 server type"继续跑（可能退化但能加载）。
注释里明确这是为兼容性留的口子，不是"忘了判空"。

### 11.4.3 `OP_TYPE` 与 `AddInput/AddOutput`

每个 aclnn 用 `CreateOpExecutor("...")` 声明算子名（notify/dispatch/combine），
把 tensor 与标量按 op_host 注册的 schema 顺序 `AddInput`/`AddOutput`。
**顺序必须与 op_host cpp 的 `std::tuple<Tensor,...>` 输入输出列表严格一致**，否则 aclnnop 按索引取错参数。
这是 aclnn 层唯一的"易错点"：加一个输入却不改 aclnn 的 AddInput，就会整体错位。

---

## 11.5 完整调用顺序（一次 dispatch+combine）

```
Python strategy.dispatch()
  └─ runtime.internode_dispatch(x, topk_idx, topk_weights, ...)
      └─ Buffer::internode_dispatch (deep_ep.cpp)
          ├─ layered_plan_layout(...)              // 算 plan 大小
          ├─ EXEC aclnnNotifyDispatchNormalLayered // 1) 规划：写 plan、算 expert_total
          ├─ expert_total.to(kCPU)                 // 同步回读行数
          ├─ 分配 recv_x / recv_topk_idx / weights
          └─ EXEC aclnnCamMoeDispatchNormalLayered // 2) 搬数据：token 从源→owner
Python strategy.combine()
  └─ runtime.internode_combine(x, topk_idx, ..., send_head=plan, ...)
      └─ Buffer::internode_combine
          ├─ 校验 plan_header（magic/version/topology/shape）
          └─ EXEC aclnnCamMoeCombineNormalLayered  // 3) 回程：owner 结果→源
```

每个 aclnn → op_host 的 cpp → tiling → 三个 kernel 的展开见 12/13/14/15 章。

---

## 11.6 严谨性备注

- 已证实（源码）：Python 门禁三条；max_bs=round*per_round_tokens；slots=max_bs；epoch 自增；A3 占位 tensor；
  combine 的 ABI 校验链；layered_topology 四条断言；server_num≤32；aclnn MTE/AICPU 分支。
- 推断：`NnopbaseSetHcclServerType` 为 weak 的具体兼容动机（代码有 weak 声明与判空，注释未逐版本列举）；
  `to(kCPU)` 是性能瓶颈的主因之一（有 [ln] 计时支持，见 07 文档）。
- 待验证：不同 CANN 版本是否导出该 weak symbol（影响 A3 是否真的设上 MTE），需在实际环境 nm 检查。
