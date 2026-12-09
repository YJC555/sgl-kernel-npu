# 10 · 传输层：`cam_moe_layered_comm.h` 逐行（WQE 怎么构造、为什么）

> 本讲对象：`csrc/deepep/ops/op_kernel/cam_moe_layered_comm.h`（436 行）。
> 这是三个 kernel 共同依赖的 `CommAdapter`。读完本讲，你应该能回答：
> 一次 RDMA 发送，从"调用 `PostRdmaSend`"到"对端可见"，中间每一字节写进哪里、为什么。

---

## 10.0 文件开头注释（L17-22）——协议的"总纲"

```
910_93 uses the same data plane as A5: tiling declares AlltoAll with
AIV_ENGINE and aclnn selects the MTE server, so HCCL builds the AIV engine
context and publishes the AiRMA QP/SQ/mem-key table in
HcclOpResParam::aiRMAInfo. Every non-local send is an RDMA write posted by
PostRdmaSend (WQE + doorbell); the peer window address only supplies the
remote virtual address written into the WQE, never a local copy target.
```

拆解（每条都有后续代码印证）：
1. **A3 与 A5 数据面相同**：都靠 tiling 声明 `AlltoAll` + `AIV_ENGINE`，aclnn 选 MTE server。
2. HCCL 因此构建 AIV engine 上下文，并把 QP/发送队列/内存 key 表发布到 `HcclOpResParam::aiRMAInfo`。
3. **一切非本卡发送 = RDMA write**：构造 WQE + 敲 doorbell，NIC 搬运。
4. **对端窗口地址只是 WQE 里的远端虚拟地址**，不是本卡可拷贝的目标——这纠正了一个常见误解
   （在 A5 上窗口地址可用于 DataCopy；在 A3 的跨机路径上它只进 WQE）。

### 10.0.1 为什么 A3 能直接复用 A5 的 QP 描述符 ABI

A3（910_93）与 A5 的 AiRMA 描述符结构（`HcclAiRMAInfo`、`HcclAiRMAWQ`、`HcclAiRMAMemInfo`、`MemDetails1`）
由 HCCL 发布，device 侧 kernel 只需按 `sizeOfAiRMAWQ`/`sizeOfAiRMAMem` 步长遍历。
只要 CANN 版本发布的布局不变，kernel 的硬编码偏移（L166-186）就不用改。
这是"一处发布、两端读取"：kernel 从不假设自己分配 QP，只消费 HCCL 给的表。

---

## 10.1 `SyncFunc<event>`（L24-30）——AIV 事件同步

```cpp
template <AscendC::HardEvent event>
__aicore__ inline void SyncFunc() {
    const int32_t eventId = static_cast<int32_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventId);
    AscendC::WaitFlag<event>(eventId);
}
```

Fetch→Set→Wait：先取事件 ID，置位，再等置位生效。这是 AIV 上"我写的数据对后续核可见"的屏障。
在发送路径里，它被用来保证"AIV 把 batch 从 UB 写回 GM 完成后，才开始发 WQE"（对应 G5 的 flush，见 14 章）。

---

## 10.2 `CommAdapter::Init`（L35-56）——拿到两张表的指针

```cpp
context_ = (__gm__ HcclOpParam *)AscendC::GetHcclContext<AscendC::HCCL_GROUP_ID_0>();
#ifndef __DAV_C310__   // A3 分支
rdmaInfo_ = (__gm__ HcclAiRMAInfo *)context_->aiRMAInfo;
#else                  // A5 分支
rdmaContext_ = (__gm__ CamMoeLayeredCommContext *)roceContext;
...roce_.Init / uboe_.Init...
#endif
```

- `GetHcclContext<HCCL_GROUP_ID_0>()`：**HCCL 组 0** 的上下文。为什么是组 0？EP 通信域由 tiling 在 `Mc2CcTilingConfig`
  里声明，其 group id 固定为 0（见 12 章）。kernel 不猜组号，直接用宏。
- A3 分支：`aiRMAInfo` 是 `HcclOpParam` 里的**一个指针字段**。注意它可能为 null——`HcclEngineCtxGet` 失败的场景下
  HCCL 不发布表。`PostRdmaSend` 的第一行就判 null（L142），返回 false，调用方 `bail out`，**绝不静默退化为窗口拷贝**
  （注释 L43-45 明说：silently falling back to a window copy 是不允许的——因为那会绕过真实拓扑，给出错误性能/错误语义）。
- A5 分支按 `protocol` 选 ROCE 或 UBOE 传输。

---

## 10.3 地址解析：`GetBufferAddrByRankId` / `WindowIn` / `WindowOut`（L74-105）

```cpp
if (rank == rankId_)  return (GM_ADDR)context_->localWindowsIn;
auto *relation = (__gm__ HcclRankRelationResV2 *)context_->remoteRes[rank].nextDevicePtr;
return relation == nullptr ? (GM_ADDR)nullptr : (GM_ADDR)relation->windowsIn;
```

- 本卡：`localWindowsIn`（自己的接收缓冲）。
- 对端：`remoteRes[rank].nextDevicePtr` 指向 `HcclRankRelationResV2`，取其 `windowsIn`。
  **这是 G4 改动的落点**（对照基线：基线可能只取 local 或按 A5 方式取）。
- `nullptr` 兜底：对端窗口没建立时返回 null，而不是解引用野指针——宁可让后续 `PostRdmaSend` 返回 false，
  也不能让 kernel 把地址 0 塞进 WQE（注释 L141-142："a WQE with remote address 0 would corrupt the peer"）。

`WindowOut` 与 `WindowIn` 对称：本卡 `localWindowsOut`，对端 `remoteRes[rank].windowsOut`。

---

## 10.4 `PostRdmaSend`（L134-215）——核心：A3 的 WQE 构造

签名：
```cpp
bool PostRdmaSend(GM_ADDR src, GM_ADDR dst, uint32_t dstRank, uint32_t bytes,
                  LocalTensor<uint64_t> &doorbellUb, LocalTensor<uint32_t> &headUb,
                  uint64_t timeoutCycles = 0U)
```

### 10.4.1 第一步：流控（L142-163）

```cpp
if (rdmaInfo_ == nullptr || src == nullptr || dst == nullptr) return false;
auto qpNum = rdmaInfo_->qpNum;
auto *qp = (__gm__ HcclAiRMAWQ *)(rdmaInfo_->sqPtr + dstRank * qpNum * rdmaInfo_->sizeOfAiRMAWQ);
auto *headAddr = (__gm__ uint32_t *)qp->headAddr;
auto *tailAddr = (__gm__ uint32_t *)qp->tailAddr;
cacheWriteThrough((__gm__ uint8_t *)headAddr, sizeof(uint64_t));
uint64_t head = *headAddr;
const uint64_t start = AscendC::GetSystemCycle();
AscendC::PipeBarrier<PIPE_ALL>();
while (true) {
    cacheWriteThrough((__gm__ uint8_t *)tailAddr, sizeof(uint64_t));
    if (head - *tailAddr < qp->depth - 1U) break;
    if (timeoutCycles != 0U && GetSystemCycle() - start > timeoutCycles) return false;
    AscendC::GetSystemCycle();
}
```

- **为什么 `dstRank * qpNum * sizeOfAiRMAWQ`？** HCCL 为每个目标 rank 发布 `qpNum` 个 QP，
  本 kernel 只用每个对端的第 0 个 QP（AIV 与对端 QP 一一对应的说法在注释 L132-133：
  "one destination rank/QP per AIV during the full submission phase"）。
- `head`（生产者 index，本 kernel 维护）与 `tail`（消费者 index，NIC 推进）都是 GM 里的 u32。
- `cacheWriteThrough(head, 8)`：**先回写再读**——head 是本 kernel 上次写的，可能在 L2 里；直接读可能读到陈旧值。
- 循环条件 `head - tail < depth - 1`：**留一个空位**。为什么不是 `< depth`？环形缓冲满的标准判据是
  "生产者追平消费者"；留一空位避免 head==tail 时"空/满"无法区分。
- `GetSystemCycle()` 空转：既作为超时时钟源，也顺便让轮询不要以最高频率击穿缓存层级。

### 10.4.2 第二步：WQE 头 20B（L164-176）

```cpp
auto *wqe = (__gm__ uint8_t *)(qp->bufAddr + qp->wqeSize * (head % qp->depth));
const uint64_t ownBit = (head >> 15U) & 1U;
*(__gm__ uint32_t *)(wqe)      = 3U | (((~ownBit) << 7U) & (1U << 7U)) | (1U << 8U);
*(__gm__ uint32_t *)(wqe + 4U) = bytes;
*(__gm__ uint32_t *)(wqe + 8U) = 0U;
*(__gm__ uint32_t *)(wqe + 12U) = 1U << 24U;
*(__gm__ uint32_t *)(wqe + 16U) = 0U;
```

逐位拆解：
- `wqe = bufAddr + wqeSize * (head % depth)`：WQE 在环形缓冲中的槽位。
- `ownBit = (head >> 15) & 1`：**这是"本 WQE 属于哪一轮生产周期"的位**。环形队列深度是 2 的幂时，
  槽位每 2×depth 次复用同一物理槽。硬件用这个位区分"新旧"。`head>>15` 取 head 第 15 位（depth=32768 时正好一轮）。
- 第 0 字：`3`（opcode：RDMA write?）| `~ownBit<<7`（对侧期望的 own 位，取反表示"这轮该轮到对方"）| `1<<8`（标志）。
- `+12` 字：`1<<24`（SGE 个数/长度相关位）——具体 bit 语义由 hns_roce 协议定义（推断：这是 `rdma_rc_sq_wqe` 的 `flag`/`sge_num` 域）。

### 10.4.3 第三步：远端 key 与地址（L171-177）

```cpp
auto *remoteMem = (__gm__ HcclAiRMAMemInfo *)(rdmaInfo_->memPtr + dstRank * rdmaInfo_->sizeOfAiRMAMem);
auto *remoteKey = (__gm__ MemDetails1 *)(remoteMem->memDetailPtr
                  + remoteMem->sizeOfMemDetails * (uint32_t)HcclAiRMAMemType::REMOTE_INPUT);
*(__gm__ uint32_t *)(wqe + 20U) = remoteKey->key;
*(__gm__ uint64_t *)(wqe + 24U) = reinterpret_cast<uint64_t>(dst);
```

- `memPtr` 表按 `dstRank` 步长取条目；每条 `MemDetails1` 里有两把 key：`REMOTE_INPUT`（读对端窗口用）与
  `LOCAL_OUTPUT`（读本卡 buffer 用）。枚举下标 `HcclAiRMAMemType` 直接当数组下标。
- `wqe+20`：远端 rkey；`wqe+24`：**远端虚拟地址 = dst（对端窗口 + 调用方给的 lane 偏移）**。
  这就是"对端窗口地址只是 WQE 里的远端 VA"的实现。

### 10.4.4 第四步：SGE（L178-186）

```cpp
auto *sge = wqe + sizeof(hns_roce_rc_sq_wqe);     // 跳过 WQE 头
*(__gm__ uint32_t *)(sge) = bytes;                // SGE length
... localKey ...
*(__gm__ uint32_t *)(sge + 4)  = localKey->key;   // 本卡 lkey
*(__gm__ uint64_t *)(sge + 8)  = reinterpret_cast<uint64_t>(src);  // 本卡源地址
cacheWriteThrough(wqe, sizeof(hns_roce_rc_sq_wqe) + sizeof(hns_roce_lite_wqe_data_seg));
```

- 一个 SGE（scatter-gather element）描述**本地源**：长度、lkey、本地 VA。
- `cacheWriteThrough(wqe, 头+段)`：**把整个 WQE 回写到 GM**。为什么必须？NIC 通过 DMA 读 GM，若 WQE 只停留在
  L2 缓存，NIC 读到的是旧内容。这一步是"发送前 flush"的传输层版本（G5 在数据层、这里是 WQE 层）。

### 10.4.5 第五步：doorbell + head 回写（L187-201）

```cpp
++head;
uint64_t db = qp->wqn | ((head % 65536ULL) << 32U) | (static_cast<uint64_t>(qp->sl) << 48U);
doorbellUb.SetValue(0, db);
dbGm.SetGlobalBuffer((__gm__ uint64_t *)qp->dbAddr);
DataCopyPad(dbGm, doorbellUb, DataCopyExtParams{1U, 8U, 0U, 0U, 0U});
...
headUb.SetValue(0, head);
headGm.SetGlobalBuffer(headAddr);
DataCopyPad(headGm, headUb, DataCopyExtParams{1U, 4U, 0U, 0U, 0U});
```

- **doorbell 是什么**：通知 NIC"发送队列有新 WQE"的 MMIO 写入。不写 doorbell，NIC 不知道 WQE 就绪。
- `db` 的位布局：低 16 位 `wqn`（队列号），32-47 位 `head%65536`（生产者 index 的低 16 位——hns_roce doorbell
  只关心低位），48 位起 `sl`（服务等级/优先级）。
- 为什么 doorbell 用 `DataCopyPad` 从 UB 敲而不是直接 `*(volatile uint64_t*)dbAddr = db`？
  **写 MMIO 页面需要走特定数据通路**，直接写 GM 可能被写合并/缓存，NIC 收不到。经 UB→MTE 的 DataCopyPad 保证
  以设备内存语义落到 db 地址（推断：此为 Ascend 平台约定，代码注释未展开）。
- `head` 回写 `headAddr`：这是给**后续自己**的 `PostRdmaSend`/`Drain` 用的（head 是生产者游标）。

---

## 10.5 `Drain`（L405-439）——等 WQE 完成

```cpp
if (dstRank == rankId_) return true;                 // 本卡无需 drain
cacheReadInvalidate(head, 4);
const uint32_t submitted = *head;
while (true) {
    cacheReadInvalidate(tail, 4);
    if (static_cast<int32_t>(*tail - submitted) >= 0) return true;   // 关键：有符号差
    ...
}
```

- **为什么要 Drain**：combine 需要确保发给对端的 partial 已确认完成，才能复用该 QP/缓冲（无确认的写会覆盖未发完的数据）。
- `submitted` 先快照。`*tail - submitted >= 0` 用**有符号差**判断：注释 L420-424 讲透——
  "a snapshot taken before the last post lands would otherwise wait for that exact value forever"。
  即：快照 head 后，NIC 可能已经把 tail 推进超过该值；若按 `tail==submitted` 严格等，会死等一个永远追不上的精确值。
  有符号比较处理回绕。

---

## 10.6 调试辅助族（L110-403）：为什么这么多 "null 安全" 读取

`LoadPeerWindow`/`LoadQpDesc`/`LoadContextDesc`/`LoadQpState`/`LoadQpRing`/`LoadInfoRank`/`LoadMemDesc`/`LoadMemKeys`
全部遵循同一模式：**把可能为 null 的指针先判空，返回 0 而不是解引用崩溃**。
它们服务于 `[ln]` 诊断探针（G9）。为什么这么设计？注释 L106-109、L228-230、L254-260 明说：
- 远程条目缺失时报 0 而不是 fault；
- 区分失败模式：ctx==0（拿不到上下文）≠ dim==0（结构不对）≠ size==0（AiRMA 段没建）≠ info==0（表指针没发布）；
- 崩溃发生前先让日志有机会输出（L312-315："so either one being garbage traps the vector core before any log line"）。

这是"宁可输出假零、不可 deref 崩溃"的可观测性取舍：**探针自身绝不能成为新的崩溃点**。

---

## 10.7 与 08/09 章的接口总结

| kernel 需要的服务 | comm.h 提供 | 数据来自 |
|---|---|---|
| 对端窗口地址 | `WindowIn/Out` | HCCL `remoteRes[rank].windowsIn/Out` |
| 远端 rkey/lkey | WQE 里现场取 | HCCL `memPtr` 表 |
| 发送 | `PostRdmaSend` | caller 给 src/dst/bytes |
| 完成确认 | `Drain` | QP tail |
| 诊断 | Load* 族 | 同源 |

---

## 10.8 严谨性备注

- 已证实（源码）：WQE 布局、流控条件 `head-tail<depth-1`、Drain 有符号差、doorbell 位布局（wqn/head/sl）。
- 推断：`3U|(1U<<8U)` 与 `1U<<24U` 的精确协议语义（hns_roce 私有定义，代码未注释）；doorbell 必须经 UB→MTE 的动机。
- 已证实（运行日志）：notify 阶段因 QP/tail 冻结出现长时间等待（见 07 文档 [ln] 探针记录），与 L282-285 注释吻合。
