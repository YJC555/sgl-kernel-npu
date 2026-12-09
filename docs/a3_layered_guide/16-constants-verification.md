# 16 · 常量总表 · requiredBytes 完整推导 · 测试验收判据 · 运行脚本

> 本章对象：把 08-15 章散落的全部常量汇总并逐项给出推导与出处；给出窗口 `requiredBytes` 的端到端完整推导；讲解测试 `tests\python\deepep\test_internode_a3.py` 的验收判据与三个运行脚本（`tests\python\deepep\run_test_internode_a3.sh`、`scripts\run_a3_layered.sh`、`scripts\rebuild_deepep.sh`）。
>
> 前置阅读：第 08-15 章。本章不做新机制讲解，只做**收口**：所有数字在这里对得上，才算全书闭环。
>
> 全书工作例（08-15 章一致使用）：`bs=64, maxBs=64, slots=64, rounds=1, k=8, h=7168, bf16(elementBytes=2), serverNum=2, ranksPerServer(rps)=16, worldSize=32, moeExpertNum=256, localExperts=8, aivNum=48`。

---

## 16.0 一句话总览

本章回答三个问题：**(1) 每个常量的值是多少、从哪来、为什么要这个值；(2) 窗口为什么恰好是 2,002,779,776 字节；(3) 怎么编译、怎么跑、跑完凭什么判定"对"。**

---

## 16.1 常量总表

### 16.1.1 拓扑与数据形状（来源：12 章 tiling attr / 测试 argparse）

| 常量 | 值 | 推导/来源 |
| --- | --- | --- |
| `serverNum` | 2 | A3 双节点；测试断言 `WORLD_SIZE == A3_NUM_NODES = 2`（test L762-765） |
| `ranksPerServer` | 16 | env `DEEPEP_LAYERED_RANKS_PER_SERVER=16`（启动脚本 L50）；每节点 NPU 数 |
| `worldSize` | 32 | serverNum × rps |
| `moeExpertNum` | 256 | argparse `--num-experts` 默认 256（test L700-702） |
| `localExperts` | 8 | 256 / 32（每 rank 专家数） |
| `h` | 7168 | `--hidden` 默认 7168（test L694-696） |
| `k` | 8 | `--num-topk` 默认 8（test L697-699） |
| `elementBytes` | 2 | dtype bf16（`--bf16` 默认开启路径；fp16 同为 2B） |
| `num_tokens`（每 rank bs） | 4096（test 默认）/ 1024（run_a3_layered 默认） | `--num-tokens`（test L691-693）；`test_main` 里 `base_num_tokens` 直接作每 rank token 数（test L112/144，已证实**不按 rank 数平分**）；`MAX_BATCH_SIZE=4096` 断言上限 |
| 工作例 `bs=maxBs=slots` | 64 | 全书采用的"最小满载单轮"配置：等价于 `--num-tokens 64`（每 rank 64 token 恰好装满 maxBs 容量），所有派生值按此代入 |
| `aivNum` | 48 | A3 每核 AIV 数（12 章 tiling 的 blockDim 计算） |

### 16.1.2 布局派生量（来源：plan.h，08/09 章）

| 常量 | 值 | 推导 |
| --- | --- | --- |
| `recordStride` | 14400 | DispatchRecordStride(7168, 2) = AlignUp32(32 + 7168×2) = 14368 → 14400 含对齐（08 章推导） |
| `partialStride`（base 窗口） | 28704 | PartialRecordStride(7168, 2) = AlignUp32(32 + 7168×4)；**含 32B PartialRecordHeader**（已证实，plan.h） |
| `partialStride`（combine 布局） | 28672 | AlignUp64(7168×4)，**无头裸 fp32**（15 章，plan.h L650-652） |
| `dispatchChunkPackets` | 9 | DISPATCH_CHUNK_TARGET_BYTES(131072) / recordStride(14400) = 9 |
| `combine chunkPackets` | 4 | max(1, min(maxBs, PARTIAL_CHUNK_BYTES(131072) / 28672)) = 4 |
| `dispatchMaxChunks` | 8 | DispatchMaxChunks(64, 14400) = 1 + (64-1)/9 |
| `dispatchBatchStride` | 928544 | AlignUp64(memberMetaOffset + slots·k·12)（08/12 章） |
| `dispatchPayloadCapacity` | 3714176 | 2 × serverNum × batchStride（plan.h L618：2×2×928544） |
| `fanoutStride` | 6944 | AlignUp64(sizeof(DispatchBatchMeta) + slots×8 + maxMembers×12) 去掉 record 段（plan.h L619-621） |
| `ownerStageStride` | 14336 | AlignUp64(h×elementBytes)（15 章） |
| `expertBaseStride` | 64 | AlignUp64((8+1)×4)（15 章） |
| `stateLaneStride` | 280 | 16 + rps² + dispatchMaxChunks = 16 + 256 + 8（plan.h L634，已证实） |

### 16.1.3 flag / phase（来源：plan.h `enum class Phase`）

| phase | 值 | 用途（出处章节） |
| --- | --- | --- |
| CONTROL_COUNT_READY | 1 | notify 计数消息（13 章） |
| CONTROL_BASE_READY | 2 | notify BaseAck 回程（13 章） |
| DISPATCH_DATA_READY | 4 | dispatch 整批就绪（14 章） |
| DISPATCH_CHUNK_READY | 21 | dispatch chunk 推进（14 章） |
| DISPATCH_FANOUT_READY | 9 | dispatch 扇出完成（14 章） |
| DISPATCH_METADATA_READY | 11 | owner 元数据就绪（14 章） |
| DISPATCH_PROXY_REUSABLE | 12 | proxy 元数据可复用（14 章） |
| DISPATCH_REUSABLE | 22 | 源端缓冲释放（14 章） |
| DISPATCH_REVERSE_DONE | 23 | 反向索引持久化完成（14 章） |
| DISPATCH_PIPELINE_ERROR | 24 | dispatch 错误兜底（14 章） |
| COMBINE_OWNER_READY | 16 | 全 server 备料完成（15 章） |
| COMBINE_OWNER_CONSUMED | 17 | ownerStage 可复用（15 章） |
| COMBINE_SOURCE_READY | 18 | 某 server 的 partial 全部到达（15 章） |
| COMBINE_SOURCE_CONSUMED | 19 | sourcePartial 已消费（15 章） |
| COMBINE_GLOBAL_READY | 20 | 全集群备料屏障（15 章） |
| 未用值 | 3/8/10/13-15 | 预留（ABI 演进空位，推断） |

`ComposeFlag(epoch, phase) = (epoch << 8) | phase`：phase 值全部 < 256 才不会污染 epoch（plan.h，已证实）。

### 16.1.4 其他运行时常量

| 常量 | 值 | 来源/为什么 |
| --- | --- | --- |
| PLAN_MAGIC | 0x4C4D4F45 ("LMOE") | plan.h；识别 plan 归属 |
| PLAN_VERSION | 26 | plan.h；dispatch/combine 拒绝不支持版本 |
| INVALID_SLOT | -1 | plan.h；packetSlot/ReverseMember 空槽哨兵 |
| ALIGN_BYTES | 32 | plan.h；DataCopyPad 32B 对齐 |
| CACHE_LINE_ISOLATION_BYTES | 128 | plan.h；独立发布记录按 DCCI 行隔离 |
| COMBINE_FLAG_STRIDE | 64 | plan.h；combine flag/进度槽 64B 隔离（15.2 注释） |
| kMaxTopk | 16 | 三个 kernel 各自的栈数组容量；协议假设 k ≤ 16 |
| kCrossPostTimeoutCycles | 1<<32 | dispatch/combine；SQ credit 等待上界，防 30~50s 挂死（14.2/15.2 注释） |
| kCopyTileBytes(combine) | 4096 | combine 通用搬运 UB（15.2） |
| kPeerCopyTileBytes(dispatch) | 16384 | dispatch 通用搬运 UB；一条 bf16 record payload 14336B 一趟装下（14.2） |
| kMaxServers / MAX_SERVERS | 32 | plan.h / combine kernel；栈数组容量 |
| MAX_PREFIX_EXPERTS | 1024 | notify kernel；前缀表专家上限 |
| kDrainAivCount | 16 | notify kernel；旧打印位置的功能化保留（13.2） |
| DISPATCH_CHUNK_TARGET_BYTES | 128KB | plan.h；dispatch 单 chunk 目标字节 |
| PARTIAL_CHUNK_BYTES | 128KB | combine tiling；combine 单 chunk 目标字节 |
| HCCL_BUFFSIZE | 2048MB（test 默认）/ 1024MB（run_a3_layered 默认） | 启动脚本；必须 ≥ requiredBytes |
| num_qps_per_rank | 1 | test L307 `Buffer(..., num_qps_per_rank=1)` |
| Buffer 容量 | int(2e9) ≈ 2GB | test L307 `deep_ep.Buffer(group, int(2e9), 0, ...)` |

---

## 16.2 requiredBytes 端到端完整推导（工作例）

按 plan.h L611-638 逐行代入（serverNum=2, rps=16, slots=64, rounds=1, recordStride=14400, partialStride=28704, maxChunks=8, topk=8）：

```text
dispatchPacketMetaOffset   = AlignUp64(sizeof(DispatchBatchMeta))        （08 章）
dispatchTokenRecordOffset  = AlignUp64(pmOffset + 64×sizeof(DispatchPacketMeta))
dispatchMemberMetaOffset   = AlignUp64(trOffset + 64×14400)
maxMembers                 = 64×8 = 512
dispatchBatchStride        = AlignUp64(mmOffset + 512×12)          = 928544
dispatchPayloadCapacity    = 2×2×928544                            = 3714176
dispatchPayloadOffset      = 114944                                 （08 章）
dispatchFanoutOffset       = AlignUp64(114944 + 3714176)           = 3829120
dispatchFanoutBytes        = 2×16×6944                             = 222208
dispatchPipelineFlagOffset = AlignUp64(3829120 + 222208)           = 4051328
dispatchPipelineFlagBytes  = 2×16×(8+2)×8                          = 2560
partialOffset              = AlignUp64(4051328 + 2560)             = 4053888
localPartialBytes          = 16×16×2×2×64×28704                    = 1881145344
returnPartialOffset        = AlignUp64(4053888 + 1881145344)       = 1885199232
returnPartialBytes         = 16×2×2×64×28704                       = 117571584
stateOffset                = AlignUp64(1885199232 + 117571584)     = 2002770816
stateLaneStride            = 16 + 256 + 8                          = 280
requiredBytes              = AlignUp64(2002770816 + 2×2×1×280×8)   = 2002779776
```

- **主导项是 `localPartialBytes`（1.88GB，占 94%）**：它是 dispatch 扇出后 owner 消费前的本地 partial 暂存容量，按 `rps²·serverNum²·slots` 放大——这就是"窗口需求约 1~2GB"（run_test_internode_a3.sh 注释）的来源，也是 slots 缩小（run_a3_layered.sh 用 ROUND×PER_ROUND_TOKENS 覆盖）能直接把窗口压到 1024MB 内的原因（推断：slots 减半则该项减半）。
- **验证**：requiredBytes = 2,002,779,776B ÷ 2²⁰ ≈ **1910MB < HCCL_BUFFSIZE 默认 2048MB**，余量约 138MB；test 的 `Buffer(int(2e9))`（2,000,000,000B）略小于 requiredBytes（推断：HCCL 窗口分配按 HCCL_BUFFSIZE 而非 Buffer 的 num_nvl_bytes 精确对应，02 章 baseline-gap 已讨论）。
- combine 的 `CombineWindowLayout.requiredBytes`（OC=1024 例）= 26,077,824B ≈ 24.9MB，叠在 dispatch partial 区之上（15 章），不新增窗口需求。

---

## 16.3 测试 test_internode_a3.py：数据、验收判据、流程

### 16.3.1 拓扑与初始化

- `init_dist`（utils.py）：HCCL backend，`rank = node_rank×16 + local_rank`，`world = num_nodes×16`，每 rank `torch.npu.set_device(local_rank)`。
- 入口断言：`WORLD_SIZE(env) == A3_NUM_NODES = 2`（test L762-765）；`num_local_ranks=16`；`is_layered = buffer.runtime.get_num_rdma_ranks() > 1`（test L118-119）——**只有分层模式（DEEPEP_LAYERED_RANKS_PER_SERVER 注入后）才走本套 kernel**，否则回退全互联（`A3_FULLMESH_DISPATCH_KERNELS`）。
- `Buffer(group, int(2e9), 0, low_latency_mode=False, num_qps_per_rank=1)`（test L307）：normal 模式、2GB 通信域、单 QP。

### 16.3.2 数据生成（每 rank 独立）

- `x = ones × rank`（常量模式）与 `x_pure_rand = randn`（随机模式）双份；`topk_weights` 同样双份（test L350 附近，08 章引用）。
- `topk_idx = randn(...).topk(k)`：随机路由，**不是均衡路由**——所以 15 章 OC=1024 只是期望量级，实际由路由决定（推断已标注）。
- `--topk-drop-prob` / `--topk-drop-row`：把部分 topk 置 -1（掉帧测试）；`--active-ranks`：限制只有指定 rank 收 token。
- `--enable-dynamic-tokens`：bs 在 ±10%（或 ±2）抖动（test L128-144），验证 capacity 边界。

### 16.3.3 验收判据（全部已证实）

1. **layout 校验**：`get_dispatch_layout` 输出的 `num_tokens_per_rank` / `num_tokens_per_expert` / `is_token_in_rank` 与本地参考 `allclose`（test L110-350 段）——对应 notify 的计数数学。
2. **专家计数校验**：`recv_num_tokens_per_expert_list == local_expert_token_list`（本地按 topk_idx 统计）——对应 notify `localExpertCount`。
3. **combine 数值校验**（核心）：

```python
desire_x = ref_x * Σ_k topk_weights      # 广播乘，掉帧 token 用 mask 排除
diff = calc_diff(combined_x[mask].float(), desire_x[mask].float())
assert diff < get_diff_threshold("bf16")  # bf16 阈值 1e-5
```

`calc_diff`（utils.py，已证实）：把 (x+1, y+1) 转 double，算 `1 - 2Σxy/(Σx²+Σy²)` 的类余弦距离；`get_diff_threshold("bf16") = 1e-5`。**这个判据印证了 combine 语义**：dispatch 把同一行 x 发给 k 个专家、combine 对每个 member 做 `w·x` 加权、跨 server 归约 ⇒ 输出 = x·Σw。掉帧 token（topk 全 -1）被 mask 掉，因为协议本来就不为它们搬运。

4. **diagnose 模式**（`--enable-diagnose`）：逐字节对比 recv_x 与参考布局（08-15 章各偏移的可观测验证）。

### 16.3.4 流程

`__main__`：argparse（默认 16 进程/4096 tokens/7168 hidden/8 topk/256 experts）→ baremetal 分支跳过 K8s 主节点发现（env `DEEPEp_BAREMETAL=1`）→ 每节点一个日志 `logs/a3_internode_node{RANK}_*.log` → `torch.multiprocessing.spawn(test_loop, nprocs=16)`（test L766-768）。test_loop 内：init_dist → Buffer → test_main（校验）→ test_tuning（bench_kineto 带宽打点，跨 RDMA 按 `num_rdma_token_sent` 折算）。

---

## 16.4 运行脚本

### 16.4.1 run_test_internode_a3.sh（两台裸机各跑一次）

| 段 | 行 | 作用 |
| --- | --- | --- |
| RANK0_IP | L4-10 | 主节点 IP，必须外部注入 |
| HCCL_BUFFSIZE | L15-41 | 优先级：env HCCL_BUFFSIZE > `--hccl-buffer` 参数 > 默认 2048MB；`DEEPEP_HCCL_BUFFSIZE` 跟随；注释给出分层窗口需求公式与"4096/256/7168/8 时约 1~2GB" |
| WORLD_SIZE | L33 | =2（节点数） |
| 通信开关 | L42-44 | `HCCL_INTRA_PCIE_ENABLE=0`（关 A2 的 PCIe 分层）、`HCCL_INTRA_ROCE_ENABLE=1`（跨节点 RoCE）、`DEEPEp_BAREMETAL=1` |
| 分层开关 | L48-52 | `DEEPEP_LAYERED_RANKS_PER_SERVER=16`、`DEEPEP_LAYERED_PROTOCAL=roce`；置 0 回退全互联 |
| 长序列清理 | L57-61 | unset ROUND/PER_ROUND_TOKENS，防止残留触发 `num_tokens ≤ ROUND×PER_ROUND_TOKENS` 断言（KEEP_LONG_SEQ_ENV=1 可保留） |
| RANK 判定 | L63-74 | 外部 RANK 优先，否则按本机 IP 是否等于 RANK0_IP 判 0/1 |
| 启动 | L76 | `python test_internode_a3.py --num-processes 16` |

### 16.4.2 run_a3_layered.sh（小规格一键跑通）

- 默认 `NUM_TOKENS=1024`、`HCCL_BUFFSIZE=1024`（L32-33），并**显式覆盖** `DEEPEP_NORMAL_LONG_SEQ_ROUND=1`、`DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=$NUM_TOKENS`（L37-39）——让分层窗口按实际 token 数构造而非默认 8192/轮，窗口需求与 slots(=ROUND×PER_ROUND_TOKENS) 成正比（L35-36 注释）。`KEEP_LONG_SEQ_ENV=1` 防止内层脚本 unset。
- 未显式传 `--num-tokens` 时自动补上（L42-49），保证 `num_tokens ≤ ROUND×PER_ROUND_TOKENS`。
- CANN 日志落 `logs/cann`（`ASCEND_PROCESS_LOG_PATH`），kernel printf 需要 `ASCEND_GLOBAL_LOG_LEVEL ≤ 1`（L26-30）；终端只回显 `[ln]/[config]/ERROR` 等关键行（L64-65 的 grep 过滤），完整输出在 `logs/a3-<时间>-rank<N>.log`，退出后汇总 `[ln]` 打点到 `logs/last-trace.log`（L76-83）。
- 两个节点各执行一次（先 RANK=1 后 RANK=0，L5-7 注释），`RANK0_IP` 默认 61.47.19.68（L20，集群内网地址，按需覆盖）。

### 16.4.3 rebuild_deepep.sh（改 kernel 后必做）

- `-c` 清 build/output/build_out 全量重编；`-d` DEBUG；`-s` 只编不装（L26-34）。
- **关键坑（L44-47，已证实）**：AscendC 的 kernel 缓存不会因 .cpp 改动自动失效，脚本每次都会 `find ... -name kernel_meta -exec rm -rf`，否则改完 `op_kernel/*.cpp` 重编仍链接旧算子。
- `build.sh -a deepep` 出 `output/deep_ep-*.whl`，`pip install --force-reinstall --no-deps`，并在 site-packages 根目录补 `deep_ep_cpp*.so` 软链接（L78-79），最后校验 import 与 .so 时间戳（L83-98）。
- 双机部署：从节点同步仓库后执行同一脚本（L100）。

---

## 16.5 一页纸速查（工作例全部派生值）

```text
拓扑: serverNum=2 rps=16 world=32 experts=256 localExperts=8 h=7168 k=8 bf16 aiv=48
容量: bs=64 maxBs=64 slots=64 rounds=1
stride: record=14400 partial(base)=28704 partial(combine)=28672 batch=928544 fanout=6944
        ownerStage=14336 expertBase=64 stateLane=280
chunk:  dispatchPackets=9 maxChunks=8 combinePackets=4 combineChunks(64)=16
窗口(dispatch): payloadOffset=114944 payloadCapacity=3714176 fanoutOffset=3829120
        pipelineFlagOffset=4051328 partialOffset=4053888 localPartial=1881145344
        returnPartialOffset=1885199232 returnPartial=117571584 stateOffset=2002770816
        requiredBytes=2002779776 (≈1910MB)
窗口(combine, OC=1024): ownerStageOffset=4053888 expertBaseOffset=18733952
        proxyPartialOffset=18734976 sourcePartialOffset=22404992 ownerReadyOffset=26075008
        requiredBytes=26077824 (≈24.9MB)
plan:   magic=0x4C4D4F45 version=26 epoch=(tiling invocation_id)
flag:   ComposeFlag=(epoch<<8)|phase; phase 集合见 16.1.3
门槛:   HCCL_BUFFSIZE ≥ requiredBytes; calc_diff < 1e-5 (bf16)
```

---

## 16.6 已证实 / 推断 / 遗留

### 已证实
1. 16.2 全部中间量与 plan.h L611-638 逐项一致；stateOffset=2,002,770,816 与 requiredBytes=2,002,779,776 闭合并与 08/14 章交叉一致。
2. 测试验收三条判据（layout allclose、专家计数相等、combine diff < 1e-5）与 calc_diff/阈值定义。
3. `num_tokens` 为每 rank token 数（不平分）；MAX_BATCH_SIZE=4096 上限断言。
4. kernel_meta 缓存必须清理（rebuild_deepep.sh 注释）。

### 推断
1. HCCL_BUFFSIZE=2048MB 相对 1910MB 的余量（138MB）为排障余量，非协议要求。
2. slots 缩放对 requiredBytes 的影响按 localPartialBytes 主导项线性外推。
3. `DEEPEP_LAYERED_PROTOCAL` 的拼写为源码原样（protocal），非笔误修正。

### 遗留
1. `DEEPEP_NORMAL_LONG_SEQ_ROUND/PER_ROUND_TOKENS` 到 `slotsPerServer` 的精确换算系数在 layered_config 内，本书未逐行展开（只给出"slots 与 ROUND×PER_ROUND_TOKENS 成正比"的脚本注释级结论）。
2. `Buffer(int(2e9))` 与 requiredBytes(2,002,779,776) 的 277 万字节差：HCCL 窗口实际分配口径未在本仓库取证。
3. test_tuning 的带宽打点（bench_kineto）仅作性能观测，不参与正确性验收。

---

## 全书收尾

至此 08-16 章闭环：**窗口模型（08）→ plan ABI（09）→ 通信适配（10）→ 入口链（11）→ tiling（12）→ notify（13）→ dispatch（14）→ combine（15）→ 常量/验收/脚本（16）**。任何一行代码的地址、flag、计数都可以在 plan.h 的纯函数里独立重算验证——这是本协议"可推演"的根本保证。
