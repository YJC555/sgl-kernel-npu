# A3 分层通信调试打点清理说明

> 适用范围：`a5_layered` 分支中 A3（Ascend910_93）分层通信相关代码。
> 目标：把当前散落在 kernel / host / tiling / aclnn / 脚本中的调试打点逐处说清楚——**它是什么、为什么加、删了会不会报错、应该怎么删**。
>
> 结论先行：
> 1. 绝大多数打点是纯 `printf` / `fprintf` / 写 `/tmp` 文件，删除**不会改变计算结果**。
> 2. 有 5 类东西**不能直接删**：`StageBoundary()` 里的 `SyncAll`、`ProbeFlag()` 的 cache invalidate、跨机 post 的超时上限、combine tiling 的自定义 `OP_TILING_CHECK` 语义、以及被日志"顺带"使用的成员/常量——删了会编译失败或改变行为。
> 3. 想最快止血，不要逐行删：先把 `DEEPEP_LAYERED_DEBUG_LOG` 编译期设为 0（默认是 1），再按第 6 节分批物理删除。

---

## 1. 打点总体分布

| 文件 | 打点形式 | 默认是否输出 | 数量级 | 性质 |
|---|---|---|---|---|
| [notify_dispatch_normal_layered.cpp](../csrc/deepep/ops/op_kernel/notify_dispatch_normal_layered.cpp) | `[ln]` + `LAYERED_LOG` / `TracePoint` / `StageBoundary` | 是 | ~100 行 | 纯调试 |
| [cam_moe_dispatch_normal_layered.cpp](../csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal_layered.cpp) | `[ln] dx` + `DXLOG` / `DXVERBOSE` | `DXLOG` 是，`DXVERBOSE` 否 | ~55 行 | 纯调试 |
| [cam_moe_combine_normal_layered.cpp](../csrc/deepep/ops/op_kernel/cam_moe_combine_normal_layered.cpp) | `[ln] cx` + `CXLOG` | 是 | ~17 行 | 纯调试 |
| [cam_moe_layered_comm.h](../csrc/deepep/ops/op_kernel/cam_moe_layered_comm.h) | `[ln] qpa` / `[ln] sq` / `[ln] sqtimeout` | `qpa` 是，`sq` 否 | 3 处 | 混合（1 处功能性超时） |
| [deep_ep.cpp](../csrc/deepep/deep_ep.cpp) | `[ln-host]` / `[host]` / `/tmp/deepep_combine_probe.log` | 是 | 6 处 | 纯调试 |
| [notify_dispatch_normal_layered_tiling.cc](../csrc/deepep/ops/op_host/notify_dispatch_normal_layered_tiling.cc) | `[ln-host]` | 是 | 8 处 | 纯调试 |
| [cam_moe_dispatch_normal_layered_tiling.cc](../csrc/deepep/ops/op_host/cam_moe_dispatch_normal_layered_tiling.cc) | `[ln-host]` | 是 | 1 处 | 纯调试 |
| [cam_moe_combine_normal_layered_tiling.cc](../csrc/deepep/ops/op_host/cam_moe_combine_normal_layered_tiling.cc) | `[ln-host]` + `/tmp/deepep_tiling_*.log` | 是 | 4 处 | 混合同步宏 |
| [aclnn_notify_dispatch_normal_layered.cpp](../csrc/deepep/ops/op_host/op_api/aclnn_notify_dispatch_normal_layered.cpp) | `[ln-host]` | 是 | 5 处 | 纯调试 |
| [cam_moe_layered_comm_context.cpp](../csrc/deepep/cam_moe_layered_comm_context.cpp) | `HostTrace` → stderr + `/tmp/deepep_layered_host.log` | A5 路径 | 15 处 | 纯调试 |
| [run_a3_layered.sh](../scripts/run_a3_layered.sh) | grep `[ln]` / `last-trace.log` | 是 | 4 处 | 日志消费方 |

关键字统一以 `[ln]` 开头，目的就是让 `scripts/run_a3_layered.sh` 一处 grep 全部收走。

---

## 2. 构建级总开关

三个 kernel 文件都在文件头定义了同名宏：

```cpp
#ifndef DEEPEP_LAYERED_DEBUG_LOG
#define DEEPEP_LAYERED_DEBUG_LOG 1
#endif
```

| 文件 | 行号 | 宏 | 默认 |
|---|---|---|---|
| notify | L53-L55 | `DEEPEP_LAYERED_DEBUG_LOG` | 1 |
| dispatch | L20-L22 | `DEEPEP_LAYERED_DEBUG_LOG` | 1 |
| combine | L25-L27 | `DEEPEP_LAYERED_DEBUG_LOG` | 1 |

关闭方式（优先级从低到高）：

1. 编译命令加 `-DDEEPEP_LAYERED_DEBUG_LOG=0`（`#ifndef` 不会覆盖命令行定义）。
2. 直接把文件里的默认值改成 0（会随代码提交，适合永久关闭）。
3. 逐条删除打点（见第 6 节）。

注意：

- notify 还有 `DEEPEP_LAYERED_DEBUG_AIVS`（L62-L65，默认 16），只控制 `TracePoint` 从哪些 AIV 打印，不影响 `LAYERED_LOG`。
- dispatch 还有 `DEEPEP_DISPATCH_VERBOSE_TRACE`（L37-L39，默认 0），只控制 `DXVERBOSE` 的逐包逐块日志。
- combine 的 `CXLOG` 调用**没有**包在 `#if` 里，只靠宏展开为空；所以**不能只删宏定义而保留调用**，否则编译报 `CXLOG was not declared`。

---

## 3. Notify 算子打点明细

文件：[notify_dispatch_normal_layered.cpp](../csrc/deepep/ops/op_kernel/notify_dispatch_normal_layered.cpp)

### 3.1 宏与公共函数

| 行号 | 打点 | 作用 | 删除风险 | 建议 |
|---|---|---|---|---|
| L53-L55 | `DEEPEP_LAYERED_DEBUG_LOG` | 总开关 | 🟡 只删宏不删调用会编译错 | 保留宏，改 0 |
| L62-L65 | `DEEPEP_LAYERED_DEBUG_AIVS` / `kDebugAivCount` | 限制 TracePoint 打印核数 | 🟡 `TracePoint` 内引用 | 与 TracePoint 一起删 |
| L67-L73 | `LAYERED_LOG` | 日志宏 | 🟡 调用点很多 | 保留 |
| L86-L136 | `DumpEndState()` | kernel 末尾重打 window/context 绑定，trap 时保留最后现场；**只算地址不解引用** | 🟢 纯打印 | 可删；同时删 L1556-L1558 调用 |
| L141-L153 | `StageBoundary(stage)` | 打印 stage 号 + 全核同步。**L152 的 `SyncAll<true>()` 是功能同步，不是打点** | 🔴 整函数删除会导致算子死锁/结果错 | 只删 L144-L148 的打印，保留 `SyncAll` |
| L162-L177 | `TracePoint(point, detail)` | 阶段内细粒度打点，id = stage*100+step，只在 `kDebugAivCount` 个核打印 | 🟢 纯打印 + PipeBarrier | 可整函数删除，但需同步删 49 处调用 |
| L1474-L1482 | `[ln] boot` | 证明 kernel printf 通路可用 | 🟢 | 可删 |
| L1487-L1493 | `[ln] tiling key 23 entered` | 证明进入 key 23 分支 | 🟢 | 可删 |
| L1495-L1502 | `[ln] t23 data ok` | 回显 tiling 关键字段 | 🟢 | 可删 |
| L1532-L1538 | `[ln] t23 pre-init` | Init 前标记 | 🟢 | 可删 |
| L1542-L1548 | `[ln] t23 post-init` | Init 后标记 | 🟢 | 可删 |
| L1550-L1563 | `TracePoint(1406)` + `DumpEndState()` + `[ln] t23 post-process` | 收尾现场 | 🟢 | 可删（`DumpEndState` 一并删） |
| L1564-L1570 | `[ln] done` | 正常结束标记 | 🟢 | 可删 |

### 3.2 14 个 StageBoundary 调用

行号：L291、L293、L295、L297、L299、L301、L303、L305、L307、L309、L311、L313、L315、L317。

| 风险 | 说明 |
|---|---|
| 🔴 | 这些调用里包含 `SyncAll<true>()`，是 Notify 14 阶段的**跨核同步点**。删调用会让 `Cleanup/BuildLocalRoutePlan/...` 之间失去屏障，直接导致 plan 数据竞争。**只能删函数内部的 printf，不能删调用。** |

### 3.3 各阶段 LAYERED_LOG

| 行号 | 标记 | 作用 | 风险 |
|---|---|---|---|
| L222-L240 | `init rank/aiv/gm/off` | 打印拓扑、GM 指针、plan 各段偏移 | 🟢 |
| L250-L283 | `ctx raw/sz/same/peer/qptab` | 打印 HCCL context 与 AiRMA QP 表 | 🟢 |
| L577 | `route aiv tok dstride mscratch sscratch` | 本地路由分核范围 | 🟢 |
| L696 | `reduce pkt exp tok aiv cslice` | 计数归约分片 | 🟢 |
| L752 | `outbound srv stride` | 出站 payload 规划 | 🟢 |
| L907-L914 | `ctl self/proxy/dst/in/off/foff` | 向目标 server 发 count control 的地址 | 🟢 |
| L939-L973 | `qp/sq/qpr/mem/key` | A3 AiRMA QP/WQ/mem key 现场 | 🟢 |
| L1113 | `owner rows phys lexp` | owner 行区间 | 🟢 |
| L1265 | `ack src in ack dst st` | base ack 回传地址 | 🟢 |
| L1402 | `s14 bad` | 第 14 阶段 member 越界/异常 | 🟢 |
| L1415 | `s14 base` | 第 14 阶段行基址采样 | 🟢 |

### 3.4 49 个 TracePoint 调用点

id 规则：`stage * 100 + step`。用 `grep -n "TracePoint("` 可定位全部。

| stage | 函数 | id / 行号 |
|---|---|---|
| Init | `Init` | 101 L202、102 L209、103 L286 |
| 4 | `BuildLocalRoutePlanParallel` | 201 L427、202 L438、203 L455 |
| 5 | `ReduceLocalCounts` | 301 L557、401 L581、402 L584、403 L638、404 L645 |
| 5 | `ReduceLocalCounts`（前半） | 501 L680、502 L693、503 L703、504 L741 |
| 6 | `PublishCountControls` | 601 L781 |
| 7 | `AggregateServerCounts` | 700 L895、701 L888、702 L992、703 L902、704 L983、705 L980、706 L988 |
| 8 | `ApplyProxyAggregatesToOwner` | 801 L1010、802 L1016、803 L1042、804 L1067 |
| 9 | `FanoutBaseAckSlicesToProxies` | 901 L1079、902 L1083、903 L1092、904 L1126 |
| 10 | `WaitAllBaseAckSlices` | 1001 L1143、1002 L1150 |
| 11 | `AssembleBaseAcksAtProxies` | 1101 L1159、1102 L1163 |
| 12 | `PublishBaseAcksFromProxies` | 1201 L1180、1202 L1244 |
| 13 | `ApplyAllReturnedRowBases` | 1300 L1258、1301 L1262、1302 L1302、1303 L1285、1304 L1282、1305 L1298 |
| 14 | `FinishPlan` / 汇总 | 1401 L1316、1402 L1323、1403 L1346、1404 L1371、1405 L1422、1406 L1554 |

> 说明：上表 501-504 与 401-404 分属 `ReduceLocalCounts` 内部不同循环；id 本身不保证与函数顺序严格一致，排障时以行号为准。

---

## 4. Dispatch 算子打点明细

文件：[cam_moe_dispatch_normal_layered.cpp](../csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal_layered.cpp)

### 4.1 宏与常量

| 行号 | 名称 | 作用 | 删除风险 | 建议 |
|---|---|---|---|---|
| L20-L30 | `DEEPEP_LAYERED_DEBUG_LOG` / `DXLOG` | 默认日志开关 | 🟡 调用多 | 保留宏改 0 |
| L37-L46 | `DEEPEP_DISPATCH_VERBOSE_TRACE` / `DXVERBOSE` | 逐包/逐块详细日志，默认 0 | 🟡 | 保留 |
| L47 | `kDebugPacketLines = 6` | 限制异常路径每个核打印条数 | 🟡 被 6 处 `dbg*` 计数器引用 | 与异常路径日志一起删 |
| L55-L56 | `kFlagProbePollsEarly/Late` | 死锁探针触发轮次 | 🟡 仅被 `rflag` 调试块使用 | 与 `rflag` 一起删 |
| L61 | `kCrossPostTimeoutCycles` | **跨机 post/Drain 超时上限（功能）** | 🔴 删除会退回无限等待 | **保留**，不是打点 |

### 4.2 一次性/几何/plan 自检

| 行号 | 打点 | 作用 | 风险 |
|---|---|---|---|
| L98 / L274-L288 | `DumpGeometry()` → `[ln] dx geom` | 打印 ingress/send 页间距，核对页重叠 | 🟢 纯读 |
| L110 / L291-L322 | `DumpPlanValues()` → `[ln] dx planv` | 打印 Notify 写好的 plan 原始值，区分“plan 错”与“搬错” | 🟢 纯读 |
| L111 / L326-L366 | `DumpSendBatches()` → `[ln] dx bchk` | 发送端构建后自检批头/成员校验和，定位损坏发生在哪一跳 | 🟢 纯读（`DXVERBOSE`，默认不输出） |

删除这三个函数时，同时删 Process 里 L98/L110/L111 三处调用即可，无其他依赖。

### 4.3 阶段/状态日志（`DXLOG`，默认输出）

| 行号 | 标记 | 作用 | 风险 |
|---|---|---|---|
| L95 | `dx boot` | 入口参数快照 | 🟢 |
| L105/L109/L113/L117 | `dx s1`~`s4` | 四个构建阶段标记 | 🟢 |
| L570 | `dx flagsendfail` | 跨机 flag 发送失败 | 🟢 |
| L589 | `dx postfail` | PostRdmaSend 失败 | 🟢 |
| L646 | `dx mddone` | 元数据发送完成 | 🟢 |
| L744/L746 | `dx drain/drained` | QP drain 开始/完成 | 🟢 |
| L779-L787 | `dx rflag` | `DISPATCH_DATA_READY` 轮询死锁探针（早/晚两个里程碑） | 🟡 需连 `dbgRflag_` 一起删 |
| L932 | `dx rdone` | 某 source server 反查项建完 | 🟢 |
| L1095 | `dx stall` | 每 2^20 次循环输出一次三类角色进度，定位卡住的 lane | 🟢 |
| L1132 | `dx flagfail` | 本地 flag 写失败 | 🟢 |
| L1248/L1250 | `dx fchk` | fanout 后校验和采样 | 🟢 |
| L1265 / L1350 / L1395 / L1407 / L1453 / L1470 | `dx badmc/badexp/badrow/...` | 异常 member/slot/expert 行诊断，受 `kDebugPacketLines` 限制 | 🟢 与 `dbgPers_/dbgSlot_/dbgBad_/dbgPkt_` 一起删 |

### 4.4 详细日志（`DXVERBOSE`，默认不输出）

| 行号 | 标记 | 作用 |
|---|---|---|
| L350/L363 | `dx bchk` | 发送端批头/成员校验和 |
| L801 | `dx recv0` | 该 source server 无 token |
| L831 | `dx ihdr` | 接收端 ingress 头原始字 |
| L853/L855 | `dx rmem` | 跨机落盘后的成员校验和 |
| L882 | `dx snap` | fanout 前后 member 段采样，判断是否被并发覆盖 |
| L890 | `dx recv` | 接收批次摘要 |
| L919 | `dx rhdr` | 逐 chunk 重读 ingress 头，检测漂移 |
| L927 | `dx rchunk` | chunk 处理完成 |
| L1303/L1307/L1317 | `dx aaddr/aaddr3/nbor` | 地址截断/页重叠探针 |

这些默认不输出，但仍占代码体积；可整块删除。

### 4.5 调试专用成员

| 行号 | 成员 | 用途 | 风险 |
|---|---|---|---|
| L1560 附近 | `dbgRflag_` | `rflag` 探针轮次 | 🟡 与 L777-L789 一起删 |
| L1560 附近 | `dbgRmem_` | `rmem` 采样次数 | 🟡 与 L836-L857 一起删 |
| L1560 附近 | `dbgSnap_` | `snap` 采样次数 | 🟡 与 L861-L885 一起删 |
| L1560 附近 | `dbgProbe_` | 地址探针次数 | 🟡 与 L1278-L1321 一起删 |
| L1560 附近 | `dbgPers_/dbgSlot_/dbgBad_/dbgPkt_` | 异常路径打印限流 | 🟡 与 L1265/1350/1395/1407/1453/1470 一起删 |

---

## 5. Combine 算子打点明细

文件：[cam_moe_combine_normal_layered.cpp](../csrc/deepep/ops/op_kernel/cam_moe_combine_normal_layered.cpp)

### 5.1 宏

| 行号 | 名称 | 作用 | 风险 |
|---|---|---|---|
| L25-L27 | `DEEPEP_LAYERED_DEBUG_LOG` | 总开关 | 🟡 |
| L29-L35 | `CXLOG` | 日志宏；调用点未包 `#if` | 🟡 只删宏会编译错 |

### 5.2 打点清单

| 行号 | 标记 | 作用 | 风险 |
|---|---|---|---|
| L50 | `cx init0` | Init 入口 | 🟢 |
| L73 | `cx init1` | window/layout 算完 | 🟢 |
| L77-L79 | `cx boot` | 参数快照（bs/real/k/srv/h/lexp/oc/ck） | 🟢 |
| L86 | `cx c1` | owner stage 完成 | 🟢 |
| L89 | `cx c2` | expert base fanout 完成 | 🟢 |
| L92/L94/L96/L98 | `cx c2p/c2o/c2s/c2r` | owner/server/source ready 各屏障前 | 🟢 |
| L101/L105/L111/L115/L120 | `cx c3`~`c7` | partial 流水线各阶段 | 🟢 |
| L155 | `cx wait` | 等待远端 flag 超时/未到时的现场 | 🟢 在轮询循环内，纯打印 |
| L215 | `cx flagfail` | 跨机 flag 写失败 | 🟢 |
| L237 | `cx postfail` | PostRdmaSend 失败 | 🟢 |

> 注意：L155 的 `cx wait` 位于 `WaitRemoteFlag` 轮询里，删打印不影响等待逻辑；但不要误删循环本身（它是功能同步）。

---

## 6. Host 侧打点明细

### 6.1 `deep_ep.cpp`

| 行号 | 打点 | 作用 | 风险 |
|---|---|---|---|
| L141-L142 | `[ln-host] group=... comm=...` | A5 分层通信域句柄 | 🟢 |
| L803-L804 | `[ln-host] launch notify rank/epoch/ctx` | 区分“算子没启动”与“启动了但 kernel 没打印” | 🟢 |
| L1033-L1045 | `/tmp/deepep_combine_probe.log` 参数快照 | tiling 失败时对比参数 | 🟢 纯文件写 |
| L1050-L1057 | `[host] combine launch before` → stdout + probe 文件 | 判断卡在 host 还是 kernel | 🟢 |
| L1061-L1066 | `[host] combine launch after` | 与 before 配对 | 🟢 |

### 6.2 三个 tiling

| 文件 / 行号 | 打点 | 作用 | 风险 |
|---|---|---|---|
| notify tiling L102、L110 | `[ln-host] mc2 opType=8 alg=...` | 输出 MC2 算法配置（hierarchy/fullmesh） | 🟢 |
| notify tiling L114 | `[ln-host] mc2 tiling init/cc` | MC2 tiling 返回码 | 🟢 |
| notify tiling L122 | `[ln-host] tp 0 tiling enter` | tiling 是否被调用 | 🟢 |
| notify tiling L142 | `[ln-host] tp 1 inputs ok` | 输入/拓扑校验通过 | 🟢 |
| notify tiling L323 | `[ln-host] tp 2 counters ok` | 计数器区大小 | 🟢 |
| notify tiling L329 | `[ln-host] tiling world/ranks/...` | 最终 tiling 摘要 | 🟢 |
| notify tiling L333 | `[ln-host] tp 3 mc2 ok` | block/key 信息 | 🟢 |
| dispatch tiling L75 | `[ln-host] dispatch-layered mc2 ...` | dispatch MC2 配置 | 🟢 |
| combine tiling L104 | `[ln-host] combine-layered mc2 ...` | combine MC2 配置 | 🟢 |
| combine tiling L70-L100 | `TilingReport()` + 自定义 `OP_TILING_CHECK` | 把失败条件/行号写 `/tmp/deepep_tiling_stage.log` | 🟡 见 6.4 |
| combine tiling L147-L158 | `/tmp/deepep_tiling_probe.log` 参数快照 | tiling 入口参数 | 🟢 |

### 6.3 aclnn notify

| 行号 | 打点 | 作用 | 风险 |
|---|---|---|---|
| L20 | `aclnn notify ws enter` | GetWorkspaceSize 入口 | 🟢 |
| L25 | `aclnn notify ws ret/size` | 返回码与 workspace 大小 | 🟢 |
| L43 | `aclnn notify exec soc/hook/server` | SoC 与 HCCL server type | 🟢 |
| L49 | `tp 4 pre-inner` | 调 inner 前 | 🟢 |
| L53 | `tp 5 post-inner ret` | 调 inner 后 | 🟢 |

### 6.4 combine tiling 的自定义 `OP_TILING_CHECK`

位置：[cam_moe_combine_normal_layered_tiling.cc L70-L100](../csrc/deepep/ops/op_host/cam_moe_combine_normal_layered_tiling.cc#L70-L100)。

```cpp
#undef OP_TILING_CHECK
#define OP_TILING_CHECK(cond, log, ...)                      \
    do {                                                     \
        if (cond) {                                          \
            TilingReport("fail", rank, __LINE__, 0U, #cond); \
            log;                                             \
            __VA_ARGS__;                                     \
        }                                                    \
    } while (0)
```

- 作用：框架的 `OP_LOGE` 在当前收集方式下不可见，于是把“哪个条件失败、第几行”写到 `/tmp/deepep_tiling_stage.log`。
- 语义：仍然保持“`cond` 为真即失败”，与框架宏一致。
- 删除风险：🟡 如果只删 `TilingReport` 而保留宏 → 编译错；如果整块删掉 → 恢复框架默认宏即可，但会丢失行号定位；`rank` 变量可能变成未使用（取决于编译选项是否 `-Werror`）。

### 6.5 A5 context 创建路径

文件：[cam_moe_layered_comm_context.cpp](../csrc/deepep/cam_moe_layered_comm_context.cpp)

| 行号 | 打点 | 作用 | 风险 |
|---|---|---|---|
| L25-L44 | `HostTrace()` | 同时写 stderr 和 `/tmp/deepep_layered_host.log`，防止 launcher 吞掉其中一路 | 🟢 |
| L362-L440 | 15 处 `HostTrace("enter/rankinfo/stage/fail...")` | 记录 Create 各阶段与失败步骤 | 🟢 |

这段只在 A5（`layeredEngineSoc`）创建 context 时执行；A3 不走。删除时要把 `HostTrace` 函数和所有调用一起删，否则编译错。

---

## 7. 脚本与测试中的“打点消费方”

| 文件 | 行号 | 内容 | 删除日志后的影响 |
|---|---|---|---|
| [run_a3_layered.sh](../scripts/run_a3_layered.sh) | L24/L27/L30 | `ASCEND_PROCESS_LOG_PATH`、`ASCEND_GLOBAL_LOG_LEVEL=1`、`ASCEND_SLOG_PRINT_TO_STDOUT=0` | 无影响；但级别调高后 kernel printf 可能不再落盘 |
| 同上 | L65 | `grep -E '\[ln\]\|\[ln-host\]\|...'` | 不报错，只是终端不再回显 |
| 同上 | L76 | `grep -rh '\[ln\]' ... > logs/last-trace.log` | 不报错，生成空文件 |
| 同上 | L82 | 提示“没抓到 `[ln]` 打点” | 会一直命中该提示 |
| [run_test_internode_a3.sh](../tests/python/deepep/run_test_internode_a3.sh) | L39-L51 | `HCCL_BUFFSIZE`、`DEEPEP_LAYERED_RANKS_PER_SERVER` 等 | 属于功能配置，**不要删** |
| [test_internode_a3.py](../tests/python/deepep/test_internode_a3.py) | L57-L91 | `_TeeStream` 把每个 rank 输出写 `logs/a3_internode_node*.log` | 属于测试基础设施，**建议保留** |

---

## 8. 删除风险分级

### 🔴 绝对不能直接删（与功能耦合）

1. **`StageBoundary()` 里的 `SyncAll<true>()`**
   - 位置：notify [L141-L153](../csrc/deepep/ops/op_kernel/notify_dispatch_normal_layered.cpp#L141-L153)，L152。
   - 14 个阶段之间的唯一全核屏障。删掉后 plan 计数/路由会数据竞争。

2. **`ProbeFlag()` 的 `cacheReadInvalidate`**
   - 位置：dispatch [L519-L537](../csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal_layered.cpp#L519-L537)。
   - 不刷新 cache 会读到旧 flag，表现为随机卡死；它是功能读，不是打点。

3. **`kCrossPostTimeoutCycles`**
   - 位置：dispatch L61、combine L20。
   - 它让 `PostRdmaSend/Drain` 在 QP 卡住时返回 false 而不是永久等待。删掉会退回 30-50s 静默死锁。

4. **combine tiling 的自定义 `OP_TILING_CHECK`**
   - 如果要恢复框架宏，必须整块删除 `#undef/#define`，不能只删 `TilingReport`。

5. **各 `Wait*` / `Try*` 循环本身**
   - 日志只是在循环里打印；删日志时不要顺手删 `return false`、`StoreWords`、`CopyPeerFlag` 等功能语句。

### 🟡 删除时必须连带清理

| 对象 | 连带项 |
|---|---|
| `LAYERED_LOG` / `DXLOG` / `CXLOG` 宏 | 所有调用点；否则宏未定义 |
| `TracePoint()` | 49 处调用、`kDebugAivCount`、`DEEPEP_LAYERED_DEBUG_AIVS` |
| `DumpEndState()` | L1556-L1558 调用 |
| `DumpGeometry/DumpPlanValues/DumpSendBatches` | Process 里 L98/L110/L111 调用 |
| `dbgRflag_` | L777-L789 探针块、`kFlagProbePollsEarly/Late` |
| `dbgRmem_/dbgSnap_/dbgProbe_/dbgPers_/dbgSlot_/dbgBad_/dbgPkt_` | 对应异常/采样块 |
| `HostTrace()` | 所有调用点 |
| 自定义 `OP_TILING_CHECK` | `TilingReport`、`rank` 变量 |

### 🟢 直接删除安全

- 所有单独的 `printf/fprintf` 行（不参与控制流）。
- `/tmp/deepep_*_probe.log`、`/tmp/deepep_tiling_*.log`、`/tmp/deepep_layered_host.log` 的文件写入块。
- `DXVERBOSE` 的逐包/逐块日志。
- `Dump*` 函数体（只要同时删调用）。

---

## 9. 推荐清理步骤

### 第 0 步：先验证“关日志不影响结果”

在编译命令或 CMake 中加：

```bash
-DDEEPEP_LAYERED_DEBUG_LOG=0
```

跑一遍 `test_internode_a3.py` 的正确性用例。若能通过，说明打点确实不参与计算，可以进入物理删除。

### 第 1 步：删除纯日志（低风险，先做）

1. notify：
   - 删 `DumpEndState()` + 调用。
   - 删 Init / 各阶段的 `LAYERED_LOG`。
   - 删入口 boot/t23/done 日志。
   - **保留** `StageBoundary` 调用和 `SyncAll`。
2. dispatch：
   - 删 `DumpGeometry/DumpPlanValues/DumpSendBatches` 及调用。
   - 删所有 `DXLOG`/`DXVERBOSE` 行。
   - 删 `dbg*` 成员与探针块。
3. combine：删所有 `CXLOG` 行。

### 第 2 步：删除宏与常量

1. 三个 kernel 的 `DEEPEP_LAYERED_DEBUG_LOG` / `LAYERED_LOG` / `DXLOG` / `DXVERBOSE` / `CXLOG`。
2. `DEEPEP_LAYERED_DEBUG_AIVS`、`kDebugAivCount`。
3. `DEEPEP_DISPATCH_VERBOSE_TRACE`、`kDebugPacketLines`、`kFlagProbePollsEarly/Late`。
4. **不要删** `kCrossPostTimeoutCycles`。

### 第 3 步：删除 host 打点

1. `deep_ep.cpp`：`[ln-host] group`、`launch notify`、combine probe 的 before/after。
2. 三个 tiling 的 `[ln-host]`（保留 combine tiling 的 `TilingReport` 决策）。
3. aclnn notify 的 5 条。
4. A5 `HostTrace`（若确定不再需要）。

### 第 4 步：处理 tiling 自定义宏

二选一：

- **方案 A（推荐，保留排障能力）**：保留 `TilingReport` + 自定义 `OP_TILING_CHECK`，只把 `fprintf` 定向到文件，不输出 stderr。
- **方案 B（彻底清理）**：整块删除 `#undef/#define` 与 `TilingReport`，恢复框架默认宏；确认 `rank` 变量仍被使用或一并删除。

### 第 5 步：调整脚本

- `run_a3_layered.sh` 的 `last-trace.log` 逻辑可以保留（空文件不报错），也可以改成“日志已移除”的提示。
- `test_internode_a3.py` 的 `_TeeStream` 与 `run_test_internode_a3.sh` 的配置**不要动**。

### 第 6 步：编译与回归

```bash
# 编译
bash build.sh   # 或仓库实际构建命令

# 静态检查是否还有残留
grep -rn "LAYERED_LOG\|DXLOG\|DXVERBOSE\|CXLOG\|\[ln\]\|\[ln-host\]\|DumpEndState\|TracePoint\|dbgRflag_\|dbgProbe_\|HostTrace\|TilingReport" csrc/deepep
```

预期残留只应出现在：

- 注释/文档；
- `kCrossPostTimeoutCycles`；
- 你决定保留的 `TilingReport` 方案。

回归：

- 2 节点 × 16 卡跑 `test_internode_a3.py` 的 `dispatch/combine` 正确性；
- 确认 `DEEPEP_LAYERED_RANKS_PER_SERVER=16` 时仍进入分层；
- 确认 `combine` 的 `globalCombineRows` 与输出 diff 正常；
- 观察是否有新的 `507035` / `MTE_ERR` / 超时。

---

## 10. 日志关键字速查

| 前缀 | 来源 | 含义 |
|---|---|---|
| `[ln] boot` / `[ln] done` | notify | 入口/正常结束 |
| `[ln] stage N` | notify | 第 N 阶段开始（N=1..14） |
| `[ln] tp <id> aiv <n> v <detail>` | notify | 阶段内细粒度点位 |
| `[ln] init ...` | notify | 拓扑/GM/plan 偏移 |
| `[ln] ctx ...` / `[ln] qp ...` | notify | HCCL context / AiRMA QP 表 |
| `[ln] route/reduce/outbound` | notify | 路由/归约/出站规划 |
| `[ln] ctl ...` / `[ln] ack ...` | notify | count control / base ack |
| `[ln] end ...` | notify | kernel 末尾现场 |
| `[ln] dx boot/s1..s4` | dispatch | 构建阶段 |
| `[ln] dx geom/planv/bchk` | dispatch | 几何/plan/发送端自检 |
| `[ln] dx rflag/stall/drain` | dispatch | 死锁探针/卡住角色/QP 收尾 |
| `[ln] dx badmc/badexp/badrow` | dispatch | 异常 member/slot/expert |
| `[ln] cx init/boot/c1..c7` | combine | 初始化与各屏障 |
| `[ln] cx wait` | combine | 等远端 flag 的现场 |
| `[ln] qpa` | comm | QP 描述符一次性快照 |
| `[ln] sq` | comm | 每次 ≥512B post（默认关） |
| `[ln] sqtimeout` | comm | SQ credit 超时，命名卡住的 QP |
| `[ln-host] ...` | host/tiling/aclnn | host 侧里程碑 |
| `[host] combine launch before/after` | deep_ep | combine host 卡点 |
| `[config]` | 脚本 | 运行配置回显 |

---

## 11. 一句话总结

**能放心删的是“只写不读”的 printf/fprintf 和 `/tmp` 探针；不能碰的是 `StageBoundary` 的 `SyncAll`、`ProbeFlag` 的 cache 失效、跨机超时上限、以及 tiling 自定义宏的语义。** 最安全的路径是先把 `DEEPEP_LAYERED_DEBUG_LOG` 设为 0 跑通回归，再按第 9 节从纯日志到宏、到 host、到 tiling 分批删除。
