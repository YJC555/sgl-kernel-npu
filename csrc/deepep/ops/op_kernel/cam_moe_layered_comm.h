#ifndef CAM_MOE_LAYERED_COMM_H
#define CAM_MOE_LAYERED_COMM_H

#include "kernel_operator.h"
#ifdef __DAV_C310__
#include "adv_api/hcomm/hcomm.h"
#endif
#include "cam_moe_layered_comm_context.h"
#include "moe_distribute_base.h"
#include "cam_moe_layered_plan.h"
#include "window_layout.h"

namespace CamMoeLayered {

using namespace AscendC;

// Cross-node SQ credit trace. Every >=512B post from AIV0/1 prints one
// "[ln] sq" line; in dispatch that is hundreds of lines per rank and it pushes
// the stage markers (s3/s4/drain/stall/drained) out of the small per-core
// printf ring buffer, which is why a stuck dispatch looked silent. Off by
// default: "[ln] sqtimeout" still names a stalled QP when the wait gives up.
#ifndef DEEPEP_LAYERED_TX_VERBOSE
#define DEEPEP_LAYERED_TX_VERBOSE 0
#endif

// 910_93 uses the same data plane as A5: tiling declares AlltoAll with
// AIV_ENGINE and aclnn selects the MTE server, so HCCL builds the AIV engine
// context and publishes the AiRMA QP/SQ/mem-key table in
// HcclOpResParam::aiRMAInfo. Every non-local send is an RDMA write posted by
// PostRdmaSend (WQE + doorbell); the peer window address only supplies the
// remote virtual address written into the WQE, never a local copy target.

template <AscendC::HardEvent event>
__aicore__ inline void SyncFunc()
{
    const int32_t eventId = static_cast<int32_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventId);
    AscendC::WaitFlag<event>(eventId);
}

class CommAdapter
{
public:
    __aicore__ inline void Init(uint32_t rankId, GM_ADDR roceContext, AscendC::LocalTensor<uint8_t> &hcommUb,
                                bool isHybridDeployment = false)
    {
        rankId_ = rankId;
        (void)isHybridDeployment;
        context_ = (__gm__ HcclOpParam *)AscendC::GetHcclContext<AscendC::HCCL_GROUP_ID_0>();
#ifndef __DAV_C310__  // A3 AiRMA RDMA write transport
        // aiRMAInfo is published by the AIV communication engine. When HCCL
        // leaves it null (e.g. HcclEngineCtxGet(COMM_ENGINE_AIV) failed) every
        // PostRdmaSend returns false and the kernel's send trace points report
        // it, instead of the op silently falling back to a window copy.
        rdmaInfo_ = (__gm__ HcclAiRMAInfo *)context_->aiRMAInfo;
        (void)roceContext;
#else  // A5 Hcomm transport
        rdmaContext_ = (__gm__ CamMoeLayeredCommContext *)roceContext;
        if (rdmaContext_->protocol == CAM_MOE_LAYERED_PROTOCOL_ROCE) {
            hcommInitOk_ = roce_.Init(hcommUb, AscendC::HCOMM_UB_BUF_SIZE) == 0;
        } else {
            hcommInitOk_ = uboe_.Init(hcommUb, AscendC::HCOMM_UB_BUF_SIZE) == 0;
        }
#endif
    }

    __aicore__ inline uint32_t RankId() const
    {
        return rankId_;
    }
    __aicore__ inline uint32_t RankSize() const
    {
        return GetRankDim(context_);
    }
    __aicore__ inline uint64_t RegisteredWindowBytes() const
    {
#ifdef __DAV_C310__
        return rdmaContext_->windowBytes;
#else
        return 0U;
#endif
    }
    __aicore__ inline GM_ADDR GetBufferAddrByRankId(uint32_t rank) const
    {
#ifdef __DAV_C310__
        return (GM_ADDR)rdmaContext_->ipcBuffer[rank];
#else
        if (rank == rankId_) {
            return (GM_ADDR)context_->localWindowsIn;
        }
        auto *relation = (__gm__ HcclRankRelationResV2 *)context_->remoteRes[rank].nextDevicePtr;
        return relation == nullptr ? (GM_ADDR)nullptr : (GM_ADDR)relation->windowsIn;
#endif
    }
    __aicore__ inline GM_ADDR WindowIn(uint32_t rank) const
    {
        return GetBufferAddrByRankId(rank);
    }
    __aicore__ inline GM_ADDR WindowOut(uint32_t rank) const
    {
#ifdef __DAV_C310__
        return WindowIn(rank);
#else
        if (rank == rankId_) {
            return (GM_ADDR)context_->localWindowsOut;
        }
        auto *relation = (__gm__ HcclRankRelationResV2 *)context_->remoteRes[rank].nextDevicePtr;
        return relation == nullptr ? (GM_ADDR)nullptr : (GM_ADDR)relation->windowsOut;
#endif
    }
    __aicore__ inline uint64_t WinSizeBytes() const
    {
        return GetWinSize(context_);
    }
    // Debug helper: snapshot of a peer relation resource with a null guard, so a
    // missing remote entry reports 0 instead of faulting on the dereference.
    // windowIn is the remote virtual address that PostRdmaSend puts into the
    // WQE (plus the lane offset), not a locally writable address.
    __aicore__ inline void LoadPeerWindow(uint32_t rank, uint64_t &nextDevPtr, uint64_t &windowIn) const
    {
#ifndef __DAV_C310__
        nextDevPtr = reinterpret_cast<uint64_t>(context_->remoteRes[rank].nextDevicePtr);
        windowIn = 0U;
        if (nextDevPtr != 0U) {
            windowIn = ((__gm__ HcclRankRelationResV2 *)nextDevPtr)->windowsIn;
        }
#else
        (void)rank;
        nextDevPtr = 0U;
        windowIn = 0U;
#endif
    }
#ifdef __DAV_C310__
    __aicore__ inline AscendC::ChannelHandle GetChannel(uint32_t dstRank) const
    {
        const uint32_t peerIndex = dstRank < rankId_ ? dstRank : dstRank - 1U;
        return static_cast<AscendC::ChannelHandle>(rdmaContext_->hcommHandle[peerIndex]);
    }
#endif

    // Runtime initialization guarantees the WQE and memory ABI. Callers own
    // one destination rank/QP per AIV during the full submission phase.
    __aicore__ inline bool PostRdmaSend(GM_ADDR src, GM_ADDR dst, uint32_t dstRank, uint32_t bytes,
                                        AscendC::LocalTensor<uint64_t> &doorbellUb,
                                        AscendC::LocalTensor<uint32_t> &headUb, uint64_t timeoutCycles = 0U) const
    {
#ifndef __DAV_C310__  // A3 AiRMA RDMA write
        // A null table means HCCL never published the QP descriptor; a null
        // endpoint means the peer window was not mapped (a WQE with remote
        // address 0 would corrupt the peer instead of signalling the fault).
        if (rdmaInfo_ == nullptr || src == nullptr || dst == nullptr) {
            return false;
        }
        auto qpNum = rdmaInfo_->qpNum;
        auto *qp = (__gm__ HcclAiRMAWQ *)(rdmaInfo_->sqPtr +
                                          static_cast<uint64_t>(dstRank) * qpNum * rdmaInfo_->sizeOfAiRMAWQ);
        auto *headAddr = (__gm__ uint32_t *)qp->headAddr;
        auto *tailAddr = (__gm__ uint32_t *)qp->tailAddr;
        // Debug: dump the QP descriptor targets so a faulting AIV (named by its
        // [ln] line) shows exactly which GM addresses PostRdmaSend dereferences.
        // raddr/rkey come from the AiRMA REMOTE_INPUT mem detail; dva is the
        // address the WQE actually writes (caller's windowIn). Comparing dva
        // with raddr tells whether the RDMA target matches the registered window.
        // Guarded to AIV 0..15 and to the first post on each QP: the descriptor
        // only needs to be seen once per destination, and printing it on every
        // post floods the per-core ring until the stage markers are lost.
        if (GetBlockIdx() < 16U && *(__gm__ uint32_t *)headAddr == 0U) {
            auto *dbgRemoteMem = (__gm__ HcclAiRMAMemInfo *)(rdmaInfo_->memPtr +
                                                             static_cast<uint64_t>(dstRank) * rdmaInfo_->sizeOfAiRMAMem);
            auto *dbgRemoteKey =
                (__gm__ MemDetails1 *)(dbgRemoteMem->memDetailPtr +
                                       dbgRemoteMem->sizeOfMemDetails *
                                           static_cast<uint32_t>(HcclAiRMAMemType::REMOTE_INPUT));
            const uint64_t dva = reinterpret_cast<uint64_t>(dst);
            printf("[ln] qpa aiv=%u dst=%u dva=%x.%x rkey=%u raddr=%x.%x rsz=%x.%x head=%x tail=%x buf=%x db=%x\n",
                   static_cast<uint32_t>(GetBlockIdx()), dstRank,
                   static_cast<uint32_t>(dva >> 32U), static_cast<uint32_t>(dva),
                   dbgRemoteKey->key,
                   static_cast<uint32_t>(dbgRemoteKey->addr >> 32U), static_cast<uint32_t>(dbgRemoteKey->addr),
                   static_cast<uint32_t>(dbgRemoteKey->size >> 32U), static_cast<uint32_t>(dbgRemoteKey->size),
                   static_cast<uint32_t>(reinterpret_cast<uint64_t>(headAddr)),
                   static_cast<uint32_t>(reinterpret_cast<uint64_t>(tailAddr)),
                   static_cast<uint32_t>(qp->bufAddr), static_cast<uint32_t>(qp->dbAddr));
        }
        cacheWriteThrough((__gm__ uint8_t *)headAddr, sizeof(uint64_t));
        uint64_t head = *headAddr;
        const uint64_t start = AscendC::GetSystemCycle();
        AscendC::PipeBarrier<PIPE_ALL>();
        while (true) {
            cacheWriteThrough((__gm__ uint8_t *)tailAddr, sizeof(uint64_t));
            if (head - *tailAddr < qp->depth - 1U) {
                break;
            }
            if (timeoutCycles != 0U && AscendC::GetSystemCycle() - start > timeoutCycles) {
                // The caller only gets false, so name the stalled QP here. This
                // is the last line the core prints before the caller gives up,
                // which is what makes it survive the per-core ring buffer.
                printf("[ln] sqtimeout aiv=%u dst=%u head=%x tail=%x depth=%x bytes=%u\n",
                       static_cast<uint32_t>(GetBlockIdx()), dstRank, static_cast<uint32_t>(head),
                       static_cast<uint32_t>(*tailAddr), static_cast<uint32_t>(qp->depth), bytes);
                return false;
            }
            AscendC::GetSystemCycle();
        }
        // Debug: this line is reached only after the SQ entry wait returned, so
        // a large dispatch post with a "[ln] qpa" line but no matching "[ln] sq"
        // line was blocked waiting for SQ credits (the NIC stopped consuming).
        if (DEEPEP_LAYERED_TX_VERBOSE && GetBlockIdx() < 2U && bytes >= 512U) {
            printf("[ln] sq aiv=%u dst=%u head=%x tail=%x depth=%x bytes=%u\n",
                   static_cast<uint32_t>(GetBlockIdx()), dstRank, static_cast<uint32_t>(head),
                   static_cast<uint32_t>(*tailAddr), static_cast<uint32_t>(qp->depth), bytes);
        }
        auto *wqe = (__gm__ uint8_t *)(qp->bufAddr + qp->wqeSize * (head % qp->depth));
        const uint64_t ownBit = (head >> 15U) & 1U;
        *(__gm__ uint32_t *)(wqe) = 3U | (((~ownBit) << 7U) & (1U << 7U)) | (1U << 8U);
        *(__gm__ uint32_t *)(wqe + 4U) = bytes;
        *(__gm__ uint32_t *)(wqe + 8U) = 0U;
        *(__gm__ uint32_t *)(wqe + 12U) = 1U << 24U;
        *(__gm__ uint32_t *)(wqe + 16U) = 0U;
        auto *remoteMem =
            (__gm__ HcclAiRMAMemInfo *)(rdmaInfo_->memPtr + static_cast<uint64_t>(dstRank) * rdmaInfo_->sizeOfAiRMAMem);
        auto *remoteKey =
            (__gm__ MemDetails1 *)(remoteMem->memDetailPtr +
                                   remoteMem->sizeOfMemDetails * static_cast<uint32_t>(HcclAiRMAMemType::REMOTE_INPUT));
        *(__gm__ uint32_t *)(wqe + 20U) = remoteKey->key;
        *(__gm__ uint64_t *)(wqe + 24U) = reinterpret_cast<uint64_t>(dst);
        auto *sge = wqe + sizeof(hns_roce_rc_sq_wqe);
        *(__gm__ uint32_t *)(sge) = bytes;
        auto *localMem =
            (__gm__ HcclAiRMAMemInfo *)(rdmaInfo_->memPtr + static_cast<uint64_t>(dstRank) * rdmaInfo_->sizeOfAiRMAMem);
        auto *localKey =
            (__gm__ MemDetails1 *)(localMem->memDetailPtr +
                                   localMem->sizeOfMemDetails * static_cast<uint32_t>(HcclAiRMAMemType::LOCAL_OUTPUT));
        *(__gm__ uint32_t *)(sge + sizeof(uint32_t)) = localKey->key;
        *(__gm__ uint64_t *)(sge + 2U * sizeof(uint32_t)) = reinterpret_cast<uint64_t>(src);
        cacheWriteThrough(wqe, sizeof(hns_roce_rc_sq_wqe) + sizeof(hns_roce_lite_wqe_data_seg));
        AscendC::PipeBarrier<PIPE_ALL>();
        ++head;
        uint64_t db = qp->wqn | ((head % 65536ULL) << 32U) | (static_cast<uint64_t>(qp->sl) << 48U);
        AscendC::PipeBarrier<PIPE_ALL>();
        doorbellUb.SetValue(0, db);
        GlobalTensor<uint64_t> dbGm;
        dbGm.SetGlobalBuffer((__gm__ uint64_t *)qp->dbAddr);
        DataCopyPad(dbGm, doorbellUb, DataCopyExtParams{1U, sizeof(uint64_t), 0U, 0U, 0U});
        AscendC::PipeBarrier<PIPE_ALL>();
        headUb.SetValue(0, static_cast<uint32_t>(head));
        GlobalTensor<uint32_t> headGm;
        headGm.SetGlobalBuffer(headAddr);
        DataCopyPad(headGm, headUb, DataCopyExtParams{1U, sizeof(uint32_t), 0U, 0U, 0U});
        AscendC::PipeBarrier<PIPE_ALL>();
        return true;
#else
        (void)doorbellUb;
        (void)headUb;
        (void)timeoutCycles;
        if (!hcommInitOk_) {
            return false;
        }
        if (rdmaContext_->protocol == CAM_MOE_LAYERED_PROTOCOL_ROCE) {
            return roce_.WriteNbi<true, PIPE_S, PIPE_MTE3>(GetChannel(dstRank), dst, src, bytes) == 0;
        }
        return uboe_.WriteNbi<true, PIPE_S, PIPE_MTE3>(GetChannel(dstRank), dst, src, bytes) == 0;
#endif
    }

    // A ready flag is never embedded in a payload WQE.  The caller posts the
    // payload first, then calls this helper with the flag word in its own GM
    // staging address.  Receivers may therefore poll exactly one 64-bit word
    // without relying on PCIe/RoCE write ordering of unrelated cache lines.
    __aicore__ inline bool PostReadyFlag(GM_ADDR localFlag, GM_ADDR remoteFlag, uint32_t dstRank,
                                         AscendC::LocalTensor<uint64_t> &doorbellUb,
                                         AscendC::LocalTensor<uint32_t> &headUb, uint64_t timeoutCycles = 0U) const
    {
        return PostRdmaSend(localFlag, remoteFlag, dstRank, sizeof(uint64_t), doorbellUb, headUb, timeoutCycles);
    }

    // Debug helper: zero-dereference view of the AiRMA descriptor layout for
    // dstRank. The base pointer is only dereferenced when it is non-null, so a
    // missing transport context reports zeros instead of faulting.
    __aicore__ inline void LoadQpDesc(uint32_t dstRank, uint64_t &infoPtr, uint32_t &qpNum, uint32_t &qpSize,
                                      uint64_t &qpAddr) const
    {
#ifndef __DAV_C310__
        infoPtr = reinterpret_cast<uint64_t>(rdmaInfo_);
        qpNum = 0U;
        qpSize = 0U;
        qpAddr = 0U;
        if (infoPtr != 0U) {
            qpNum = rdmaInfo_->qpNum;
            qpSize = rdmaInfo_->sizeOfAiRMAWQ;
            qpAddr = reinterpret_cast<uint64_t>(rdmaInfo_->sqPtr) +
                     static_cast<uint64_t>(dstRank) * static_cast<uint64_t>(qpNum) * static_cast<uint64_t>(qpSize);
        }
#else
        (void)dstRank;
        (void)infoPtr;
        (void)qpNum;
        (void)qpSize;
        (void)qpAddr;
#endif
    }

    // Debug helper: raw binding of the HCCL context that carries the AiRMA
    // table, read without dereferencing a null context. The context is always
    // HcclOpResParam on 910_93, even on the AICPU domain. The three fields
    // separate the failure modes: ctx==0 means GetHcclContext returned nothing
    // for HCCL_GROUP_ID_0, dim==0 or a wrong rank count means the context is not
    // the expected struct, size==0 means the AiRMA section was never built, and
    // size!=0 with info==0 means the table pointer was left unpublished.
    __aicore__ inline void LoadContextDesc(uint64_t &ctx, uint32_t &dim, uint64_t &infoSize, uint64_t &info) const
    {
#ifndef __DAV_C310__
        ctx = reinterpret_cast<uint64_t>(context_);
        dim = 0U;
        infoSize = 0U;
        info = 0U;
        if (ctx != 0U) {
            dim = context_->rankSize;
            infoSize = context_->sizeOfAiRMAInfo;
            info = context_->aiRMAInfo;
        }
#else
        (void)infoSize;
        (void)info;
        ctx = reinterpret_cast<uint64_t>(context_);
        dim = ctx != 0U ? GetRankDim(context_) : 0U;
#endif
    }

    // Debug helper: snapshot of the AiRMA SQ flow-control words for dstRank.
    // head is the producer index this kernel maintains; tail is advanced by the
    // transport when WQEs complete. A frozen tail is what turns the queue-space
    // spin inside PostRdmaSend into a hang.
    __aicore__ inline void LoadQpState(uint32_t dstRank, uint32_t &head, uint32_t &tail, uint32_t &depth) const
    {
#ifndef __DAV_C310__
        head = 0U;
        tail = 0U;
        depth = 0U;
        if (rdmaInfo_ == nullptr) {
            return;
        }
        const uint32_t qpNum = rdmaInfo_->qpNum;
        auto *qp = (__gm__ HcclAiRMAWQ *)(rdmaInfo_->sqPtr +
                                          static_cast<uint64_t>(dstRank) * qpNum * rdmaInfo_->sizeOfAiRMAWQ);
        auto *headAddr = (__gm__ uint32_t *)qp->headAddr;
        auto *tailAddr = (__gm__ uint32_t *)qp->tailAddr;
        cacheWriteThrough((__gm__ uint8_t *)headAddr, sizeof(uint64_t));
        cacheWriteThrough((__gm__ uint8_t *)tailAddr, sizeof(uint64_t));
        head = *headAddr;
        tail = *tailAddr;
        depth = qp->depth;
#else
        (void)dstRank;
        head = 0U;
        tail = 0U;
        depth = 0U;
#endif
    }

    // Debug helper: the remaining QP fields PostRdmaSend touches after the
    // flow-control words. bufAddr is the WQE ring this core writes and dbAddr is
    // the doorbell page, so either one being garbage traps the vector core
    // before any log line gets a chance to run.
    __aicore__ inline void LoadQpRing(uint32_t dstRank, uint64_t &bufAddr, uint32_t &wqeSize, uint32_t &wqn,
                                      uint64_t &dbAddr, uint32_t &sl) const
    {
        bufAddr = 0U;
        wqeSize = 0U;
        wqn = 0U;
        dbAddr = 0U;
        sl = 0U;
#ifndef __DAV_C310__
        if (rdmaInfo_ == nullptr) {
            return;
        }
        auto *qp = (__gm__ HcclAiRMAWQ *)(rdmaInfo_->sqPtr +
                                          static_cast<uint64_t>(dstRank) * rdmaInfo_->qpNum * rdmaInfo_->sizeOfAiRMAWQ);
        bufAddr = qp->bufAddr;
        wqeSize = qp->wqeSize;
        wqn = qp->wqn;
        dbAddr = qp->dbAddr;
        sl = qp->sl;
#else
        (void)dstRank;
#endif
    }

    __aicore__ inline void LoadInfoRank(uint32_t &rankNum, uint32_t &curRank) const
    {
        rankNum = 0U;
        curRank = 0U;
#ifndef __DAV_C310__
        if (rdmaInfo_ == nullptr) {
            return;
        }
        rankNum = rdmaInfo_->rankNum;
        curRank = rdmaInfo_->curRankId;
#endif
    }

    // Debug helper: transport memory table entry that supplies rkey/lkey.
    // Split from LoadMemKeys so a bogus memDetailPtr still reaches the log
    // before the key dereference faults.
    __aicore__ inline void LoadMemDesc(uint32_t dstRank, uint64_t &table, uint32_t &stride, uint32_t &maxNum,
                                       uint64_t &detail) const
    {
        table = 0U;
        stride = 0U;
        maxNum = 0U;
        detail = 0U;
#ifndef __DAV_C310__
        if (rdmaInfo_ == nullptr) {
            return;
        }
        table = rdmaInfo_->memPtr;
        stride = rdmaInfo_->sizeOfAiRMAMem;
        if (table == 0U || stride == 0U) {
            return;
        }
        auto *mem = (__gm__ HcclAiRMAMemInfo *)(table + static_cast<uint64_t>(dstRank) * stride);
        maxNum = mem->memMaxNum;
        detail = mem->memDetailPtr;
#else
        (void)dstRank;
#endif
    }

    __aicore__ inline void LoadMemKeys(uint32_t dstRank, uint32_t &remoteKey, uint32_t &localKey) const
    {
        remoteKey = 0U;
        localKey = 0U;
#ifndef __DAV_C310__
        uint64_t table = 0U;
        uint64_t detail = 0U;
        uint32_t stride = 0U;
        uint32_t maxNum = 0U;
        LoadMemDesc(dstRank, table, stride, maxNum, detail);
        if (detail == 0U) {
            return;
        }
        auto *mem = (__gm__ HcclAiRMAMemInfo *)(table + static_cast<uint64_t>(dstRank) * stride);
        auto *remoteMem =
            (__gm__ MemDetails1 *)(detail + mem->sizeOfMemDetails * static_cast<uint32_t>(HcclAiRMAMemType::REMOTE_INPUT));
        auto *localMem =
            (__gm__ MemDetails1 *)(detail + mem->sizeOfMemDetails * static_cast<uint32_t>(HcclAiRMAMemType::LOCAL_OUTPUT));
        remoteKey = remoteMem->key;
        localKey = localMem->key;
#else
        (void)dstRank;
#endif
    }

    __aicore__ inline bool Drain(uint32_t dstRank, uint64_t timeoutCycles) const
    {
        if (dstRank == rankId_) return true;
#ifndef __DAV_C310__
        if (rdmaInfo_ == nullptr) return false;
        const uint32_t qpNum = rdmaInfo_->qpNum;
        auto *qp = (__gm__ HcclAiRMAWQ *)(rdmaInfo_->sqPtr +
                                          static_cast<uint64_t>(dstRank) * qpNum * rdmaInfo_->sizeOfAiRMAWQ);
        auto *head = (__gm__ uint32_t *)qp->headAddr;
        auto *tail = (__gm__ uint32_t *)qp->tailAddr;
        cacheReadInvalidate((__gm__ uint8_t *)head, sizeof(uint32_t));
        const uint32_t submitted = *head;
        const uint64_t start = AscendC::GetSystemCycle();
        while (true) {
            cacheReadInvalidate((__gm__ uint8_t *)tail, sizeof(uint32_t));
            // The completion index only moves forward. Compare with a signed
            // difference: a snapshot taken before the last post lands would
            // otherwise wait for that exact value forever, even though the NIC
            // already moved past it.
            if (static_cast<int32_t>(*tail - submitted) >= 0) return true;
            if (timeoutCycles != 0U && AscendC::GetSystemCycle() - start > timeoutCycles) {
                // Silent by design until now: a stalled QP only surfaced as the
                // caller's 30-50s hang. Name the submission/completion counters
                // so the gap (head - tail) shows how many WQEs never completed.
                printf("[ln] draintimeout aiv=%u rank=%u dst=%u h=%x t=%x d=%x\n",
                       static_cast<uint32_t>(GetBlockIdx()), rankId_, dstRank, static_cast<uint32_t>(submitted),
                       static_cast<uint32_t>(*tail), static_cast<uint32_t>(qp->depth));
                return false;
            }
        }
#else
        (void)timeoutCycles;
        if (!hcommInitOk_) {
            return false;
        }
        if (rdmaContext_->protocol == CAM_MOE_LAYERED_PROTOCOL_ROCE) {
            return roce_.Drain(GetChannel(dstRank)) == 0;
        }
        return uboe_.Drain(GetChannel(dstRank)) == 0;
#endif
    }

private:
    __gm__ HcclOpParam *context_{nullptr};
#ifdef __DAV_C310__
    __gm__ CamMoeLayeredCommContext *rdmaContext_{nullptr};
    mutable AscendC::Hcomm<AscendC::COMM_PROTOCOL_ROCE> roce_;
    mutable AscendC::Hcomm<AscendC::COMM_PROTOCOL_UBC_CTP> uboe_;
    bool hcommInitOk_{false};
#else
    __gm__ HcclAiRMAInfo *rdmaInfo_{nullptr};
#endif
    uint32_t rankId_{0};
};

}  // namespace CamMoeLayered

#endif
