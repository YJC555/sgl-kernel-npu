# A3 分层通信问题汇总（NotifyDispatchNormalLayered）

本文汇总 A3（910_93）分层通信算子 `NotifyDispatchNormalLayered`（tiling key = 23）在双机联调过程中遇到的全部报错、根因、处理方式，以及当前仍未闭环的建链超时问题。

> 说明：文中 `ret = 2` / `ret = 9` / `507035` / `561000` 等错误均来自 CANN 系统侧日志（`OpParamMaker.cpp` → Nnopbase → HCCL / Runtime），**不是**算子内部新增的调试打印，因此不需要为此修改算子代码。

---

## 1. 运行环境

| 项目 | 取值 |
| --- | --- |
| 平台 | A3（910_93），双机 2 × 16 = 32 rank |
| 算子 | NotifyDispatchNormalLayered，tiling key 23 |
| 计算引擎 | AIV_ENGINE（40 个 AIV block） |
| 通信算法 | `AlltoAll=level1:hierarchy`（两级分层 AlltoAll） |
| 主节点 | 61.47.19.68，`RANK=0`，`HCCL_LOGIC_SUPERPOD_ID=0` |
| 从节点 | 61.47.19.69，`RANK=1`，`HCCL_LOGIC_SUPERPOD_ID=1` |
| 业务网卡 | 两端均为 `enp196s0f0`（持 61.47.19.x） |

启动命令（两端相同，仅 `RANK` / `HCCL_LOGIC_SUPERPOD_ID` 不同）：

```bash
HCCL_SOCKET_IFNAME=enp196s0f0 \
RANK=0 RANK0_IP=61.47.19.68 NUM_TOKENS=64 HCCL_BUFFSIZE=2048 \
HCCL_LOGIC_SUPERPOD_ID=0 HCCL_OP_EXPANSION_MODE=AIV \
./scripts/run_a3_layered.sh
```

---

## 2. 错误总览

| # | 现象 / 错误码 | 所在层 | 根因 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | `post-inner ret=561000`，`aclnn... failed` | aclnn | aclnn 对内部错误的包装码，无根因信息 | 已知，忽略 |
| 2 | `HcclAllocComResourceByTiling ret = 2`（`HCCL_E_PTR`） | HCCL | 双机跨 SuperPod 未设置 `HCCL_LOGIC_SUPERPOD_ID` | 已解决 |
| 3 | `HcclAllocComResourceByTiling ret = 9`（`HCCL_E_TIMEOUT`） | HCCL / 网络 | 从节点通告的地址是 docker 网桥 `172.18.0.1`，主节点不可达 | 已解决 |
| 4 | `507035` / `netCode=0x31` vector core exception | 设备侧（AIV） | doorbell 的 `head` 放在 UB 偏移 16，非 32B 对齐就做 `DataCopyPad` | 已修复 |
| 5 | 日志停在 `t23 post-process` 不再推进 | 设备 / 主机 | 对端进程在无超时的 `Wait()` 中自旋，本端 kernel 已结束、卡在后续同步 | 已缓解 |
| 6 | `ret = 9`，部分 rank 对建链超时 | HCCL / 网络 | **待定位**（残留进程 / 端口占用 / 防火墙） | **未解决（当前）** |

分层关系：

```
aclnn 调用失败
 └─ 561000（aclnn 包装码，无信息量）
     └─ HcclAllocComResourceByTiling ret=2   ← 配置层：缺少 superpod 上下文
     └─ HcclAllocComResourceByTiling ret=9   ← 网络层：TCP 建链超时
设备侧：507035 vector core exception（AIV 非法访存）
```

---

## 3. 逐项分析

### 3.1 ret = 2：`HCCL_E_PTR`

**错误全名**：`HcclResult` 枚举中的 `HCCL_E_PTR`（数值 2，语义为指针参数非法 / 内部上下文指针为空）。

**原始日志**：

```
EZ9999:Internal error
Failed to invoke the HcclAllocComResourceByTiling function of the hccl module, ret = 2, comm = 0xaaab16a32ea0
Check DoHcclAllocComResourceByTiling(executor, commHandle, stream, ...) failed
Check NnopbaseGetHcomResource(executor, stream) failed
Check NnopbaseExecutorGetMc2Num(executor, stream, &argsAddr, &mc2Num) failed
Check NnopbaseExecutorPrepareParamsExt(executor, stream) failed
Check NnopbaseRunWithWorkspace(executor, stream, workspace, workspaceSize) failed
```

**根因**：双机属于不同 SuperPod（`61.47.19.68_0` / `61.47.19.69_1`），两端都没有设置 `HCCL_LOGIC_SUPERPOD_ID`。HCCL 在 `HcclAllocComResourceByTiling` 内部取不到对应“逻辑超节点”的通信上下文，指针校验失败，返回 `HCCL_E_PTR(2)`。

注意它是 `PTR` 而不是 `PARA` / `NOT_FOUND`：参数形式合法，缺的是运行时该存在的上下文对象，容易误导为空指针缺陷。

**处理**：主节点 `HCCL_LOGIC_SUPERPOD_ID=0`、从节点 `HCCL_LOGIC_SUPERPOD_ID=1`，两端同时设置并重启进程。设置后 `ret = 2` 不再出现。

### 3.2 ret = 9：`HCCL_E_TIMEOUT`（两种形态）

**错误全名**：`HCCL_E_TIMEOUT`（数值 9），表示建链超时，属于网络层而不是配置层。

#### 形态一：地址通告错误（已解决）

```
Communication_Error_Get_Socket(EI0006): Getting socket times out.
Reason: This node (server 61.47.19.68_0, device ID 3) detects that
srcRank (61.47.19.68_0, device 3) fails to connect to
dstRank (172.18.0.1_1, device 11,12,13,14,15)
Failed to invoke the HcclAllocComResourceByTiling function of the hccl module, ret = 9
```

**根因**：从节点上存在 docker 网桥 `br-fcb4eacfc31e`（地址 `172.18.0.1`）。HCCL 自动选择网卡时会过滤 `docker0`，但不过滤自定义的 `br-xxxx` 网桥，于是把 `172.18.0.1` 当成本机地址通告给对端，主节点无法路由到该地址。

两端地址对比如下（`ip -o -4 addr show` / `hostname -I` / `cat /proc/net/route`）：

| 节点 | 默认网卡 | 本机 IP | 导致问题的地址 |
| --- | --- | --- | --- |
| 68 | `enp196s0f0` | 61.47.19.68、172.17.0.1（docker0） | 无 |
| 69 | `enp196s0f0` | 61.47.19.69、172.17.0.1、**172.18.0.1（br-fcb4eacfc31e）** | 172.18.0.1 |

**处理**：两端显式指定业务网卡，绕开自动探测：

```bash
HCCL_SOCKET_IFNAME=enp196s0f0
```

修复后错误中的 server 名由 `172.18.0.1_1` 变为 `61.47.19.69_1`。

#### 形态二：地址正确仍部分 rank 建链超时（当前未解决）

见第 4 节。

### 3.3 507035：vector core exception

**原始日志**：

```
for details, see the troubleshooting document on the Ascend official website.
Search for the keyword "AI Core Error".
An error occurred in the kernel task, netCode=0x31, [vector core exception].
rtStreamSynchronize execution failed, reason=vector core exception
NPU warning, error code is 507035[Error]: the vector core execution is abnormal
```

**出现位置**：`AIV Block 1/40`，在完成跨节点 QP/SQ 打印之后、下一次打点之前，即 `PostRdmaSend` 内部。

**根因**：doorbell 与 head 两个 `DataCopyPad` 共用一个 32B 的 UB 缓冲区，head 放在 UB 偏移 16 处。`DataCopyPad` 要求 UB 源地址 32B 对齐，偏移 16 违反约束，触发向量核异常。

**修复**：

- `rdmaUb` 由 32B 扩大到 64B；
- doorbell 使用偏移 0，head 使用偏移 32（各自独立 32B 对齐）。

### 3.4 卡在 `t23 post-process`

**现象**：主节点一侧打印 `t23 post-process`（甚至 `done notify_dispatch_normal_layered`）后不再推进，但进程不退出。

**根因**：`Wait()` 为无超时自旋（无 sleep、无 timeout）。对端节点若在某个 stage 等不到 flag，就会一直自旋，其 device task 永不结束；本节点 kernel 已退出，随后卡在下一个算子或 `rtStreamSynchronize`。

**判断方法**：`StageBoundary` 是“进入该 stage 前”打印的，所以卡住节点最后一行 `stage N` 即指向出问题的 stage。重点检查：stage 8（等待对端 count）、stage 10（等待本节点 base ack 切片）、stage 13（等待对端回传 base ack）。

**状态**：在地址与会话问题修复后，32 个 rank 均可完整跑到 `t23 post-process` + `done`，暂未复现。

### 3.5 ret = 561000

`tp 5 post-inner ret=561000` 之后紧跟 `call aclnnNotifyDispatchNormalLayered failed`，是 aclnn 框架对内部错误的包装码，本身不含根因。真正的失败原因总在同一条信息的后续行（如 `ret = 2` / `ret = 9`）。排查时应忽略 561000，直接看内层返回值。

---

## 4. 当前未解决问题：部分 rank 对建链超时

### 4.1 现象

地址已修正为 `61.47.19.68_0` / `61.47.19.69_1`，kernel 侧全部正常（每个 rank 都有 `t23 post-process` + `done`），但**某一轮调用**在 `HcclAllocComResourceByTiling` 阶段失败：

```
[rank14] ... 09:04:59
This node (server 61.47.19.68_0, device ID 14) detects that
srcRank (61.47.19.68_0, device 14) fails to connect to
dstRank (61.47.19.69_1, device 0,1,2,3,4,5,6)          ret = 9

[rank7]  ... 09:04:59
srcRank (61.47.19.68_0, device 7)  ->  dstRank (61.47.19.69_1, device 15)   ret = 9

[rank25] ... 09:14:19（从节点，约 9 分 20 秒后级联超时）
srcRank (61.47.19.69_1, device 9)  ->  dstRank (61.47.19.68_0, device 0,1)  ret = 9
```

### 4.2 已确认

1. 两端 IP 通告正确，`172.18.0.1` 已消失；
2. 数据面（RoCE QP / HCCL window 读写）正常——kernel 能完成跨节点 ctl 交换与 base ack 回收；
3. 失败发生在 **kernel 启动之前** 的 HCCL 资源分配阶段，与算子计算逻辑无关；
4. 失败是**部分 rank 对**、**部分轮次**的，同一 rank 上一轮成功、下一轮失败；
5. 两端报错时间差约 9 分 20 秒，符合“一端先失败退出 → 另一端等待超时”的级联特征。

### 4.3 已排除

- `HCCL_BUFFSIZE` 不足（2048MB 足够，无相关报错）；
- `algConfig` 未启用分层（`level1:hierarchy` 已生效）；
- `HCCL_OP_EXPANSION_MODE=AIV` 未生效（引擎已走 AIV）；
- tiling 数据错误（40 个 AIV block、14 个 stage 全部正常执行）。

### 4.4 待排查方向

按优先级：

1. **残留进程占用设备 / HCCL 端口**
   此前多次失败/卡住的运行可能留下未退出的进程，仍持有设备或监听端口，导致新进程连接到旧监听后无人应答。
2. **宿主机防火墙拦截 HCCL TCP 端口段**
   RoCE 走 UDP/RDMA 不受影响，因此“数据能通、host socket 不能通”的形态与防火墙策略高度吻合。
3. **并发建链超时窗口偏小**
   16 × 2 个 rank 同时建立 op 级 server 连接，默认连接超时可能不足。

### 4.5 排查与处理清单

```bash
# 1) 两端清理残留进程，确认每端恰好 16 个 worker
ps -ef | grep -E "test_internode_a3|python.*deepep" | grep -v grep | wc -l
npu-smi info | grep -i python
pkill -9 -f test_internode_a3; sleep 30

# 2) 确认 HCCL 监听端口与绑定地址（应为 61.47.19.x 或 0.0.0.0）
ss -ltnp | grep -E ":6[0-9]{3}"

# 3) 跨节点连通性验证
nc -vz 61.47.19.69 <上面看到的端口>

# 4) 防火墙
systemctl status firewalld; iptables -S | head -40

# 5) 对照两端同时间的 HCCL plog（HCCL 官方建议）
grep -r "09:04:59" logs/cann | grep -iE "connect|socket|listen|bind|refused|timeout" | head -40
```

可选加固：

```bash
HCCL_CONNECT_TIMEOUT=600   # 加大连接超时（秒）
```

若确认 `br-fcb4eacfc31e` 上没有容器在用，可删除该网桥以彻底消除歧义：

```bash
ip link set br-fcb4eacfc31e down && ip link del br-fcb4eacfc31e
```

### 4.6 验收标准

- 两端 `grep -r "172.18.0.1" logs/cann` 为空；
- 32 个 rank 均出现 `t23 post-process` + `done notify_dispatch_normal_layered`；
- 不再出现 `ret = 2` / `ret = 9` / `507035`。

---

## 5. 命令速查

| 目的 | 命令 |
| --- | --- |
| 查看本机 IP 与网卡 | `ip -o -4 addr show \| awk '{print $2, $4}'`，或 `hostname -I` |
| 无 iproute2 时查看默认网卡 | `cat /proc/net/route`（Destination 为 `00000000` 的行，Iface 即默认网卡） |
| 查看网卡列表 | `ls /sys/class/net` |
| 路由验证 | `ip route get 61.47.19.68` |
| 端口监听 | `ss -ltnp \| grep -E ":6[0-9]{3}"` |
| 端口连通性 | `nc -vz <ip> <port>` |
| 统计完成的 rank 数 | `grep -c "done notify_dispatch_normal_layered" logs/last-trace.log` |
| 检查是否仍通告错误地址 | `grep -r "172.18.0.1" logs/cann` |
