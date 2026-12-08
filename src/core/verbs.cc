// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "verbs.hpp"

#include <arpa/inet.h>
#include <malloc.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <mscclpp/core.hpp>
#include <mscclpp/env.hpp>
#include <mscclpp/errors.hpp>
#include <mscclpp/utils.hpp>
#include <sstream>
#include <string>
#include <unordered_map>

#include "api.h"
#include "gpunetio.hpp"
#if defined(USE_IBVERBS)
#include "ibverbs_wrapper.hpp"
#if defined(MSCCLPP_USE_MLX5DV)
#include "mlx5dv_wrapper.hpp"
#endif  // defined(MSCCLPP_USE_MLX5DV)
#endif  // defined(USE_IBVERBS)
#include "logger.hpp"

#if !defined(MSCCLPP_USE_ROCM)

// Check if nvidia_peermem kernel module is loaded
[[maybe_unused]] static bool checkNvPeerMemLoaded() {
  std::ifstream file("/proc/modules");
  std::string line;
  while (std::getline(file, line)) {
    if (line.find("nvidia_peermem") != std::string::npos) return true;
  }
  return false;
}

#endif  // !defined(MSCCLPP_USE_ROCM)

namespace mscclpp {

#if defined(USE_IBVERBS)

template <typename Verbs>
static inline bool isDmabufSupportedByGpu(int gpuId) {
  static std::unordered_map<int, bool> cache;
  if (gpuId < 0 || !Verbs::isDmabufSupported()) {
    return false;
  }
  if (cache.find(gpuId) != cache.end()) {
    return cache[gpuId];
  }
  int dmaBufSupported = 0;
#if !defined(MSCCLPP_USE_ROCM)
  CUdevice dev;
  MSCCLPP_CUTHROW(cuDeviceGet(&dev, gpuId));
  MSCCLPP_CUTHROW(cuDeviceGetAttribute(&dmaBufSupported, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, dev));
#endif  // !defined(MSCCLPP_USE_ROCM)
  bool ret = dmaBufSupported != 0;
  if (!ret) {
    DEBUG(NET, "GPU ", gpuId, " does not support DMABUF");
  }
  cache[gpuId] = ret;
  return ret;
}

template <typename Verbs>
static ibv_mr* registerVerbsMr(ibv_pd* pd, void* buff, std::size_t size, [[maybe_unused]] bool isDataDirect,
                               std::size_t& registeredSize) {
  ibv_mr* mr = nullptr;
  if (size == 0) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "invalid MR size: 0");
  }
  static __thread uintptr_t pageSize = 0;
  if (pageSize == 0) {
    pageSize = sysconf(_SC_PAGESIZE);
  }
  uintptr_t buffIntPtr = reinterpret_cast<uintptr_t>(buff);
  uintptr_t addr = buffIntPtr & -pageSize;
  std::size_t pages = (size + (buffIntPtr - addr) + pageSize - 1) / pageSize;

  int gpuId = detail::gpuIdFromAddress(buff);
  bool isGpuBuff = (gpuId != -1);
  if (isGpuBuff && isDmabufSupportedByGpu<Verbs>(gpuId)) {
#if !defined(MSCCLPP_USE_ROCM)
    int fd = -1;
    auto closeFd = [](int* fd) {
      if (*fd >= 0) ::close(*fd);
    };
    std::unique_ptr<int, decltype(closeFd)> fdGuard(&fd, closeFd);
    size_t rangeSize = pages * pageSize;

    // Obtain a DMA-BUF file descriptor for the GPU memory range. On platforms with a CPU-GPU
    // bridge that reorders posted writes (e.g., Grace/GB200 NVLink-C2C), the PCIe mapping flag
    // routes DMA through the Data Direct engine for correct ordering and higher throughput.
    // Fall back to the default (non-PCIe) mapping if the flag is unsupported.
#if (CUDA_VERSION >= 12080)
    CUresult cuRes = cuMemGetHandleForAddressRange(&fd, addr, rangeSize, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                                   CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE);
    if (cuRes != CUDA_SUCCESS || fd < 0) {
      if (fd >= 0) ::close(fd);
      fd = -1;
    }
    bool usedPcieFlag = (fd >= 0);
#endif  // CUDA_VERSION >= 12080
    if (fd < 0) {
      MSCCLPP_CUTHROW(cuMemGetHandleForAddressRange(&fd, addr, rangeSize, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
    }

    // Register the DMA-BUF memory region. When Data Direct is available, use the mlx5dv API
    // which enables hardware-level Data Direct routing for the MR. Otherwise use standard verbs.
    size_t offsetInDmaBuf = buffIntPtr % pageSize;
    int accessFlags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                      IBV_ACCESS_RELAXED_ORDERING | IBV_ACCESS_REMOTE_ATOMIC;

#if defined(MSCCLPP_USE_MLX5DV)
    if (isDataDirect) {
      // Data Direct requires an aligned MR; VerbsMr retains the logical buffer address.
      mr = MLX5DV::mlx5dv_reg_dmabuf_mr(pd, 0, rangeSize, addr, fd, accessFlags);
    }
#endif
    if (mr == nullptr) {
      mr = Verbs::ibv_reg_dmabuf_mr(pd, offsetInDmaBuf, size, buffIntPtr, fd, accessFlags);
    }

    // If MR registration failed with a PCIe-mapped fd, retry with the default mapping.
#if (CUDA_VERSION >= 12080)
    if (mr == nullptr && usedPcieFlag) {
      ::close(fd);
      fd = -1;
      MSCCLPP_CUTHROW(cuMemGetHandleForAddressRange(&fd, addr, rangeSize, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
      mr = Verbs::ibv_reg_dmabuf_mr(pd, offsetInDmaBuf, size, buffIntPtr, fd, accessFlags);
    }
#endif  // CUDA_VERSION >= 12080

    if (mr == nullptr) {
      THROW(NET, IbError, errno, "ibv_reg_dmabuf_mr failed (errno ", errno, ")");
    }
#else   // defined(MSCCLPP_USE_ROCM)
    THROW(NET, Error, ErrorCode::InvalidUsage, "We don't support DMABUF on HIP platforms yet");
#endif  // defined(MSCCLPP_USE_ROCM)
  } else {
#if !defined(MSCCLPP_USE_ROCM)
    if (isGpuBuff) {
      if (isCuMemMapAllocated(buff)) {
        THROW(NET, Error, ErrorCode::InvalidUsage, "DMABUF is required but is not supported in this platform.");
      }
      // Need nvidia-peermem when DMABUF is not supported
      if (!checkNvPeerMemLoaded()) {
        THROW(NET, Error, ErrorCode::SystemError, "nvidia_peermem kernel module is not loaded");
      }
    }
#endif  // !defined(MSCCLPP_USE_ROCM)
    mr = Verbs::ibv_reg_mr(pd, reinterpret_cast<void*>(addr), pages * pageSize,
                           IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                               IBV_ACCESS_RELAXED_ORDERING | IBV_ACCESS_REMOTE_ATOMIC);
    if (mr == nullptr) {
      THROW(NET, IbError, errno, "ibv_reg_mr failed (errno ", errno, ")");
    }
  }

  registeredSize = pages * pageSize;
  return mr;
}

VerbsMr::VerbsMr(ibv_pd* pd, void* buff, std::size_t size, bool isDataDirect, bool native)
    : mr_(nullptr), buff_(buff), size_(0), native_(native) {
  mr_ = native_ ? registerVerbsMr<NativeIBVerbs>(pd, buff, size, isDataDirect, size_)
                : registerVerbsMr<IBVerbs>(pd, buff, size, isDataDirect, size_);
}

VerbsMr::~VerbsMr() {
  if (native_)
    NativeIBVerbs::ibv_dereg_mr(mr_);
  else
    IBVerbs::ibv_dereg_mr(mr_);
}

VerbsMrInfo VerbsMr::getInfo() const {
  VerbsMrInfo info;
  info.addr = reinterpret_cast<uint64_t>(buff_);
  info.rkey = mr_->rkey;
  return info;
}

const void* VerbsMr::getBuff() const { return buff_; }

uint32_t VerbsMr::getLkey() const { return mr_->lkey; }

template <typename Adapter>
VerbsQp<Adapter>::VerbsQp(typename Adapter::Context* ctx, ibv_context* verbsCtx, ibv_pd* pd, int portNum, int gidIndex,
                          int maxSendCqSize, int maxSendCqPollNum, int maxSendWr, int maxRecvWr, int maxWrPerSend,
                          bool noAtomic, const EndpointConfig::RdmaOptions::Mrc& mrc)
    : portNum_(portNum),
      gidIndex_(gidIndex),
      info_(),
      qp_(nullptr),
      hint_(nullptr),
      sendCq_(nullptr),
      recvCq_(nullptr),
      sendWcs_(),
      recvWcs_(),
      sendWrs_(),
      sendSges_(),
      recvWrs_(),
      recvSges_(),
      numStagedSend_(0),
      numStagedRecv_(0),
      numPostedSignaledSend_(0),
      numStagedSignaledSend_(0),
      maxSendCqSize_(maxSendCqSize),
      maxSendCqPollNum_(maxSendCqPollNum),
      maxSendWr_(maxSendWr),
      maxWrPerSend_(maxWrPerSend),
      maxRecvWr_(maxRecvWr),
      noAtomic_(noAtomic) {
  if (maxSendCqSize <= 0 || maxSendCqPollNum <= 0 || maxSendWr <= 0 || maxWrPerSend <= 0 || maxRecvWr < 0 ||
      (noAtomic && maxRecvWr == 0)) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Invalid RDMA queue sizes");
  }
  try {
    hint_ = Adapter::createHint(ctx, mrc);
    sendCq_ = Adapter::createCq(ctx, maxSendCqSize);
    if (sendCq_ == nullptr) {
      THROW(NET, IbError, errno, Adapter::name, " create CQ failed (errno ", errno, ")");
    }

    // Only create recv CQ if maxRecvWr > 0
    if (maxRecvWr > 0) {
      recvCq_ = Adapter::createCq(ctx, maxRecvWr);
      if (recvCq_ == nullptr) {
        THROW(NET, IbError, errno, Adapter::name, " create CQ failed (errno ", errno, ")");
      }
    }

    ibv_qp_cap cap = {};
    // Use separate recv CQ if created, otherwise use the send CQ
    cap.max_send_wr = maxSendWr;
    cap.max_recv_wr = maxRecvWr;
    cap.max_send_sge = 1;
    cap.max_recv_sge = 1;
    cap.max_inline_data = 0;

    qp_ = Adapter::createQp(ctx, pd, sendCq_, recvCq_ ? recvCq_ : sendCq_, cap);
    if (qp_ == nullptr) {
      THROW(NET, IbError, errno, Adapter::name, " create QP failed (errno ", errno, ")");
    }

    struct ibv_port_attr portAttr;
    if (Verbs::ibv_query_port(verbsCtx, portNum_, &portAttr) != 0) {
      THROW(NET, IbError, errno, "ibv_query_port failed (errno ", errno, ")");
    }
    info_.lid = portAttr.lid;
    info_.linkLayer = portAttr.link_layer;
    if (Adapter::getQpn(qp_, &info_.qpn) != 0) {
      THROW(NET, IbError, errno, Adapter::name, " get QPN failed (errno ", errno, ")");
    }
    info_.mtu = portAttr.active_mtu;
    info_.isGrh = (portAttr.flags & IBV_QPF_GRH_REQUIRED);

    if (portAttr.link_layer != IBV_LINK_LAYER_INFINIBAND || info_.isGrh) {
      if (gidIndex_ < 0 || gidIndex_ >= portAttr.gid_tbl_len) {
        THROW(NET, Error, ErrorCode::InvalidUsage, "invalid GID index ", gidIndex_, " for port ", portNum_,
              " (max index is ", portAttr.gid_tbl_len - 1, ")");
      }

      union ibv_gid gid = {};
      if (Verbs::ibv_query_gid(verbsCtx, portNum_, gidIndex_, &gid) != 0) {
        THROW(NET, IbError, errno, "ibv_query_gid failed for port ", portNum_, " index ", gidIndex_, " (errno ", errno,
              ")");
      }
      info_.spn = gid.global.subnet_prefix;
      info_.iid = gid.global.interface_id;
    }

    struct ibv_qp_attr qpAttr = {};
    qpAttr.qp_state = IBV_QPS_INIT;
    qpAttr.pkey_index = 0;
    qpAttr.port_num = portNum_;
    qpAttr.qp_access_flags = noAtomic_ ? IBV_ACCESS_REMOTE_WRITE
                                       : (IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC);
    int ret =
        Adapter::modifyQp(qp_, &qpAttr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS, hint_);
    if (ret != 0) {
      THROW(NET, IbError, ret < 0 ? errno : ret, Adapter::name, " modify QP failed");
    }
    sendWrs_ = std::make_shared<std::vector<ibv_send_wr>>(maxWrPerSend_);
    sendSges_ = std::make_shared<std::vector<ibv_sge>>(maxWrPerSend_);
    sendWcs_ = std::make_shared<std::vector<ibv_wc>>(maxSendCqPollNum_);
    recvWcs_ = std::make_shared<std::vector<ibv_wc>>(maxRecvWr_);
    if (maxRecvWr_ > 0) {
      recvWrs_ = std::make_shared<std::vector<ibv_recv_wr>>(maxRecvWr_);
      recvSges_ = std::make_shared<std::vector<ibv_sge>>(maxRecvWr_);
    }
  } catch (...) {
    reset();
    throw;
  }
}

template <typename Adapter>
VerbsQp<Adapter>::~VerbsQp() {
  reset();
}

template <typename Adapter>
void VerbsQp<Adapter>::reset() {
  if (!detail::destroyQpAndHint<Adapter>(qp_, hint_)) {
    WARN(NET, Adapter::name, " QP/hint cleanup failed; retaining dependent resources");
    return;
  }
  if (sendCq_) Adapter::destroyCq(sendCq_);
  if (recvCq_) Adapter::destroyCq(recvCq_);
  qp_ = nullptr;
  sendCq_ = recvCq_ = nullptr;
}

template <typename Adapter>
void VerbsQp<Adapter>::rtr(const VerbsQpInfo& info) {
  struct ibv_qp_attr qp_attr = {};
  qp_attr.qp_state = IBV_QPS_RTR;
  qp_attr.path_mtu = static_cast<ibv_mtu>(info.mtu);
  qp_attr.dest_qp_num = info.qpn;
  qp_attr.rq_psn = 0;
  qp_attr.max_dest_rd_atomic = noAtomic_ ? 0 : 1;
  qp_attr.min_rnr_timer = 0x12;
  if (info.linkLayer == IBV_LINK_LAYER_ETHERNET || info.isGrh) {
    qp_attr.ah_attr.is_global = 1;
    qp_attr.ah_attr.grh.dgid.global.subnet_prefix = info.spn;
    qp_attr.ah_attr.grh.dgid.global.interface_id = info.iid;
    qp_attr.ah_attr.grh.flow_label = 0;
    qp_attr.ah_attr.grh.sgid_index = gidIndex_;
    qp_attr.ah_attr.grh.hop_limit = 255;
    qp_attr.ah_attr.grh.traffic_class = 0;
  } else {
    qp_attr.ah_attr.is_global = 0;
  }
  qp_attr.ah_attr.dlid = info.lid;
  qp_attr.ah_attr.sl = 0;
  qp_attr.ah_attr.src_path_bits = 0;
  qp_attr.ah_attr.port_num = portNum_;
  int ret = Adapter::modifyQp(qp_, &qp_attr,
                              IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                  IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
  if (ret != 0) {
    THROW(NET, IbError, ret < 0 ? errno : ret, Adapter::name, " modify QP failed");
  }
}

template <typename Adapter>
void VerbsQp<Adapter>::rts() {
  struct ibv_qp_attr qp_attr = {};
  qp_attr.qp_state = IBV_QPS_RTS;
  qp_attr.timeout = 18;
  qp_attr.retry_cnt = 7;
  qp_attr.rnr_retry = 7;
  qp_attr.sq_psn = 0;
  qp_attr.max_rd_atomic = noAtomic_ ? 0 : 1;
  int ret = Adapter::modifyQp(
      qp_, &qp_attr,
      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
  if (ret != 0) {
    THROW(NET, IbError, ret < 0 ? errno : ret, Adapter::name, " modify QP failed");
  }
}

template <typename Adapter>
typename VerbsQp<Adapter>::SendWrInfo VerbsQp<Adapter>::getNewSendWrInfo() {
  if (numStagedSend_ >= maxWrPerSend_) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "too many staged work requests. limit is ", maxWrPerSend_);
  }
  ibv_send_wr* wr_ = &sendWrs_->data()[numStagedSend_];
  ibv_sge* sge_ = &sendSges_->data()[numStagedSend_];
  wr_->sg_list = sge_;
  wr_->num_sge = 1;
  wr_->next = nullptr;
  if (numStagedSend_ > 0) {
    (*sendWrs_)[numStagedSend_ - 1].next = wr_;
  }
  numStagedSend_++;
  return SendWrInfo{wr_, sge_};
}

template <typename Adapter>
void VerbsQp<Adapter>::stageSendWrite(const VerbsMr* mr, const VerbsMrInfo& info, uint32_t size, uint64_t wrId,
                                      uint64_t srcOffset, uint64_t dstOffset, bool signaled) {
  auto wrInfo = this->getNewSendWrInfo();
  wrInfo.wr->wr_id = wrId;
  wrInfo.wr->opcode = IBV_WR_RDMA_WRITE;
  wrInfo.wr->send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wrInfo.wr->wr.rdma.remote_addr = (uint64_t)(info.addr) + dstOffset;
  wrInfo.wr->wr.rdma.rkey = info.rkey;
  wrInfo.sge->addr = (uint64_t)(mr->getBuff()) + srcOffset;
  wrInfo.sge->length = size;
  wrInfo.sge->lkey = mr->getLkey();
  if (signaled) numStagedSignaledSend_++;
}

template <typename Adapter>
void VerbsQp<Adapter>::stageSendAtomicAdd(const VerbsMr* mr, const VerbsMrInfo& info, uint64_t wrId, uint64_t dstOffset,
                                          uint64_t addVal, bool signaled) {
  if constexpr (Adapter::nativeMrc) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC does not support network atomics");
  }
  auto wrInfo = this->getNewSendWrInfo();
  wrInfo.wr->wr_id = wrId;
  wrInfo.wr->opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
  wrInfo.wr->send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wrInfo.wr->wr.atomic.remote_addr = (uint64_t)(info.addr) + dstOffset;
  wrInfo.wr->wr.atomic.rkey = info.rkey;
  wrInfo.wr->wr.atomic.compare_add = addVal;
  wrInfo.sge->addr = (uint64_t)(mr->getBuff());
  wrInfo.sge->length = sizeof(uint64_t);  // atomic op is always on uint64_t
  wrInfo.sge->lkey = mr->getLkey();
  if (signaled) numStagedSignaledSend_++;
}

template <typename Adapter>
void VerbsQp<Adapter>::stageSendWriteWithImm(const VerbsMr* mr, const VerbsMrInfo& info, uint32_t size, uint64_t wrId,
                                             uint64_t srcOffset, uint64_t dstOffset, bool signaled,
                                             unsigned int immData) {
  auto wrInfo = this->getNewSendWrInfo();
  wrInfo.wr->wr_id = wrId;
  wrInfo.wr->opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wrInfo.wr->send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wrInfo.wr->wr.rdma.remote_addr = (uint64_t)(info.addr) + dstOffset;
  wrInfo.wr->wr.rdma.rkey = info.rkey;
  wrInfo.wr->imm_data = htonl(immData);
  if (mr != nullptr) {
    wrInfo.sge->addr = (uint64_t)(mr->getBuff()) + srcOffset;
    wrInfo.sge->length = size;
    wrInfo.sge->lkey = mr->getLkey();
  } else {
    // 0-byte write-with-imm: no source buffer needed
    wrInfo.sge->addr = 0;
    wrInfo.sge->length = 0;
    wrInfo.sge->lkey = 0;
  }
  if (signaled) numStagedSignaledSend_++;
}

template <typename Adapter>
void VerbsQp<Adapter>::postSend() {
  if (numStagedSend_ == 0) {
    return;
  }
  struct ibv_send_wr* bad_wr;
  int err = Adapter::postSend(qp_, sendWrs_->data(), &bad_wr);
  if (err != 0) {
    THROW(NET, IbError, err < 0 ? errno : err, Adapter::name, " post send failed");
  }
  numStagedSend_ = 0;
  numPostedSignaledSend_ += numStagedSignaledSend_;
  numStagedSignaledSend_ = 0;
  if (numPostedSignaledSend_ + 4 > maxSendCqSize_) {
    INFO(NET, Adapter::name, ": CQ is almost full (", numPostedSignaledSend_, " / ", maxSendCqSize_,
         "). The connection needs to be flushed to prevent timeout errors.");
  }
}

template <typename Adapter>
typename VerbsQp<Adapter>::RecvWrInfo VerbsQp<Adapter>::getNewRecvWrInfo() {
  if (numStagedRecv_ >= maxRecvWr_) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "too many outstanding recv work requests. limit is ", maxRecvWr_);
  }
  ibv_recv_wr* wr = &recvWrs_->data()[numStagedRecv_];
  ibv_sge* sge = &recvSges_->data()[numStagedRecv_];
  wr->next = nullptr;
  if (numStagedRecv_ > 0) {
    (*recvWrs_)[numStagedRecv_ - 1].next = wr;
  }
  numStagedRecv_++;
  return RecvWrInfo{wr, sge};
}

template <typename Adapter>
void VerbsQp<Adapter>::stageRecv(uint64_t wrId) {
  auto wrInfo = this->getNewRecvWrInfo();
  // For RDMA write-with-imm, data goes to remote_addr specified by sender.
  // We only need the recv WR to get the completion notification with imm_data.
  wrInfo.wr->wr_id = wrId;
  wrInfo.wr->sg_list = nullptr;
  wrInfo.wr->num_sge = 0;
}

template <typename Adapter>
void VerbsQp<Adapter>::stageRecv(const VerbsMr* mr, uint64_t wrId, uint32_t size, uint64_t offset) {
  auto wrInfo = this->getNewRecvWrInfo();
  wrInfo.wr->wr_id = wrId;
  wrInfo.sge->addr = reinterpret_cast<uint64_t>(mr->getBuff()) + offset;
  wrInfo.sge->length = size;
  wrInfo.sge->lkey = mr->getLkey();
  wrInfo.wr->sg_list = wrInfo.sge;
  wrInfo.wr->num_sge = 1;
}

template <typename Adapter>
void VerbsQp<Adapter>::postRecv() {
  if (numStagedRecv_ == 0) return;
  struct ibv_recv_wr* bad_wr;
  int err = Adapter::postRecv(qp_, recvWrs_->data(), &bad_wr);
  if (err != 0) {
    THROW(NET, IbError, err < 0 ? errno : err, Adapter::name, " post recv failed");
  }
  numStagedRecv_ = 0;
}

template <typename Adapter>
int VerbsQp<Adapter>::pollSendCq() {
  int wcNum = Adapter::pollCq(sendCq_, maxSendCqPollNum_, sendWcs_->data());
  if (wcNum > 0) {
    numPostedSignaledSend_ -= wcNum;
  }
  return wcNum;
}

template <typename Adapter>
int VerbsQp<Adapter>::pollRecvCq() {
  int wcNum = Adapter::pollCq(recvCq_, maxRecvWr_, recvWcs_->data());
  return wcNum;
}

template <typename Adapter>
int VerbsQp<Adapter>::getSendWcStatus(int idx) const {
  return (*sendWcs_)[idx].status;
}

template <typename Adapter>
std::string VerbsQp<Adapter>::getSendWcStatusString(int idx) const {
  return Verbs::ibv_wc_status_str((*sendWcs_)[idx].status);
}

template <typename Adapter>
int VerbsQp<Adapter>::getNumSendCqItems() const {
  return numPostedSignaledSend_;
}

template <typename Adapter>
int VerbsQp<Adapter>::getRecvWcStatus(int idx) const {
  return (*recvWcs_)[idx].status;
}

template <typename Adapter>
std::string VerbsQp<Adapter>::getRecvWcStatusString(int idx) const {
  return Verbs::ibv_wc_status_str((*recvWcs_)[idx].status);
}

template <typename Adapter>
unsigned int VerbsQp<Adapter>::getRecvWcImmData(int idx) const {
  return ntohl((*recvWcs_)[idx].imm_data);
}

template <typename Adapter>
VerbsCtx<Adapter>::VerbsCtx(const std::string& devName)
    : devName_(devName),
      verbsCtx_(nullptr),
      ctx_(nullptr),
      pd_(nullptr),
      supportsRdmaAtomics_(false),
      isMlx5_(false),
      isDataDirect_(false),
      isVF_(false) {
  try {
    int num = 0;
    struct ibv_device** devices = Verbs::ibv_get_device_list(&num);
    auto freeDevices = [](ibv_device** devices) { Verbs::ibv_free_device_list(devices); };
    std::unique_ptr<ibv_device*, decltype(freeDevices)> deviceList(devices, freeDevices);
    if (!devices) {
      THROW(NET, IbError, errno, "ibv_get_device_list failed");
    }
    for (int i = 0; i < num; ++i) {
      if (std::string(devices[i]->name) == devName_) {
        verbsCtx_ = Verbs::ibv_open_device(devices[i]);

        // Detect if this IB device is a Virtual Function (VF).
        // VFs have a 'physfn' sysfs symlink pointing to their parent PF; PFs do not.
        {
          std::string physfnPath = "/sys/class/infiniband/" + devName_ + "/device/physfn";
          isVF_ = (access(physfnPath.c_str(), F_OK) == 0);
          if (isVF_) {
            INFO(NET, Adapter::name, " device ", devName_, " is a Virtual Function (Data Direct ordering available)");
          }
        }

#if defined(MSCCLPP_USE_MLX5DV)
        if (MLX5DV::isAvailable()) {
          isMlx5_ = MLX5DV::mlx5dv_is_supported(devices[i]);
          if (isMlx5_) {
            INFO(NET, Adapter::name, " device ", devName_, " supports mlx5 Direct Verbs");
          }
        }
#endif  // defined(MSCCLPP_USE_MLX5DV)
        break;
      }
    }
    deviceList.reset();
    if (verbsCtx_ == nullptr) {
      THROW(NET, IbError, errno, "ibv_open_device failed (errno ", errno, ", device name ", devName_, ")");
    }
    ctx_ = Adapter::createContext(verbsCtx_);
    if (ctx_ == nullptr) {
      THROW(NET, IbError, errno, Adapter::name, " create context failed (device ", devName_, ")");
    }
    pd_ = Verbs::ibv_alloc_pd(verbsCtx_);
    if (pd_ == nullptr) {
      THROW(NET, IbError, errno, "ibv_alloc_pd failed (errno ", errno, ")");
    }

    // Detect Data Direct support via mlx5dv_get_data_direct_sysfs_path
#if defined(MSCCLPP_USE_MLX5DV)
    if (isMlx5_ && MLX5DV::isAvailable()) {
      char sysfsPath[256];
      int ret = MLX5DV::mlx5dv_get_data_direct_sysfs_path(verbsCtx_, sysfsPath, sizeof(sysfsPath));
      if (ret == 0) {
        isDataDirect_ = true;
        INFO(NET, Adapter::name, " device ", devName_, " supports Data Direct (sysfs: ", sysfsPath, ")");
      } else {
        INFO(NET, Adapter::name, " device ", devName_, " does not support Data Direct");
      }
    }
#endif  // defined(MSCCLPP_USE_MLX5DV)

    // Query and cache RDMA atomics capability
    if constexpr (!Adapter::nativeMrc) {
      struct ibv_device_attr attr = {};
      if (Verbs::ibv_query_device(verbsCtx_, &attr) == 0) {
        supportsRdmaAtomics_ = (attr.atomic_cap == IBV_ATOMIC_HCA || attr.atomic_cap == IBV_ATOMIC_GLOB);
      }
    } else {
      INFO(NET, "Native MRC context on ", devName_, " using mrc_* API (no verbs shim or network atomics)");
    }
  } catch (...) {
    reset();
    throw;
  }
}

template <typename Adapter>
VerbsCtx<Adapter>::~VerbsCtx() {
  reset();
}

template <typename Adapter>
void VerbsCtx<Adapter>::reset() {
  // Opened on pd_.
  gpuNetIoDevice_.reset();
  if (ctx_) {
    Adapter::destroyContext(ctx_);
    ctx_ = nullptr;
  }
  if (pd_ != nullptr) {
    Verbs::ibv_dealloc_pd(pd_);
    pd_ = nullptr;
  }
  if (verbsCtx_ != nullptr) {
    Verbs::ibv_close_device(verbsCtx_);
    verbsCtx_ = nullptr;
  }
}

template <typename Adapter>
bool VerbsCtx<Adapter>::isPortUsable(int port, int gidIndex) const {
  struct ibv_port_attr portAttr = {};
  if (Verbs::ibv_query_port(verbsCtx_, port, &portAttr) != 0) {
    THROW(NET, IbError, errno, "ibv_query_port failed (errno ", errno, ", port ", port, ")");
  }

  // Check if port is active and has a supported link layer
  if (portAttr.state != IBV_PORT_ACTIVE) {
    return false;
  }
  if (portAttr.link_layer != IBV_LINK_LAYER_ETHERNET && portAttr.link_layer != IBV_LINK_LAYER_INFINIBAND) {
    return false;
  }

  if (gidIndex >= 0) {
    // For Ethernet/RoCE or InfiniBand with GRH, check if GID table has entries
    if (portAttr.link_layer == IBV_LINK_LAYER_ETHERNET || (portAttr.flags & IBV_QPF_GRH_REQUIRED)) {
      if (gidIndex >= portAttr.gid_tbl_len) {
        return false;
      }
      union ibv_gid gid = {};
      if (Verbs::ibv_query_gid(verbsCtx_, port, gidIndex, &gid) != 0) {
        return false;
      }
    }
  }

  return true;
}

template <typename Adapter>
int VerbsCtx<Adapter>::getAnyUsablePort(int gidIndex) const {
  struct ibv_device_attr devAttr;
  if (Verbs::ibv_query_device(verbsCtx_, &devAttr) != 0) {
    THROW(NET, IbError, errno, "ibv_query_device failed (errno ", errno, ")");
  }
  for (uint8_t port = 1; port <= devAttr.phys_port_cnt; ++port) {
    if (this->isPortUsable(port, gidIndex)) {
      return port;
    }
  }
  return -1;
}

template <typename Adapter>
std::shared_ptr<VerbsQp<Adapter>> VerbsCtx<Adapter>::createQp(int port, int gidIndex, int maxSendCqSize,
                                                              int maxSendCqPollNum, int maxSendWr, int maxRecvWr,
                                                              int maxWrPerSend, bool noAtomic,
                                                              const EndpointConfig::RdmaOptions::Mrc& mrc) {
  if (port == -1) {
    port = this->getAnyUsablePort(gidIndex);
    if (port == -1) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "No usable port found (device: ", devName_, ")");
    }
  } else if (!this->isPortUsable(port, gidIndex)) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "invalid IB port: ", port);
  }
  return std::shared_ptr<VerbsQp<Adapter>>(new VerbsQp<Adapter>(ctx_, verbsCtx_, pd_, port, gidIndex, maxSendCqSize,
                                                                maxSendCqPollNum, maxSendWr, maxRecvWr, maxWrPerSend,
                                                                noAtomic || Adapter::nativeMrc, mrc));
}

template <typename Adapter>
VerbsQpInfo VerbsCtx<Adapter>::getPortInfo(int& port, int gidIndex) const {
  if (port == -1) {
    port = this->getAnyUsablePort(gidIndex);
    if (port == -1) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "No usable port found (device: ", devName_, ")");
    }
  } else if (!this->isPortUsable(port, gidIndex)) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "invalid IB port: ", port);
  }
  struct ibv_port_attr portAttr;
  if (Verbs::ibv_query_port(verbsCtx_, port, &portAttr) != 0) {
    THROW(NET, IbError, errno, "ibv_query_port failed (errno ", errno, ")");
  }
  VerbsQpInfo info = {};
  info.lid = portAttr.lid;
  info.linkLayer = portAttr.link_layer;
  info.mtu = portAttr.active_mtu;
  info.isGrh = (portAttr.flags & IBV_QPF_GRH_REQUIRED);
  if (portAttr.link_layer != IBV_LINK_LAYER_INFINIBAND || info.isGrh) {
    if (gidIndex < 0 || gidIndex >= portAttr.gid_tbl_len) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "invalid GID index ", gidIndex, " for port ", port, " (max index is ",
            portAttr.gid_tbl_len - 1, ")");
    }
    union ibv_gid gid = {};
    if (Verbs::ibv_query_gid(verbsCtx_, port, gidIndex, &gid) != 0) {
      THROW(NET, IbError, errno, "ibv_query_gid failed for port ", port, " index ", gidIndex, " (errno ", errno, ")");
    }
    info.spn = gid.global.subnet_prefix;
    info.iid = gid.global.interface_id;
  }
  return info;
}

template <typename Adapter>
std::unique_ptr<const VerbsMr> VerbsCtx<Adapter>::registerMr(void* buff, std::size_t size) {
  return std::unique_ptr<const VerbsMr>(new VerbsMr(pd_, buff, size, isDataDirect_, Adapter::nativeMrc));
}

template <typename Adapter>
bool VerbsCtx<Adapter>::supportsRdmaAtomics() const {
  return supportsRdmaAtomics_;
}

template <typename Adapter>
bool VerbsCtx<Adapter>::isMlx5() const {
  return isMlx5_;
}

template <typename Adapter>
bool VerbsCtx<Adapter>::isDataDirect() const {
  return isDataDirect_;
}

template <typename Adapter>
bool VerbsCtx<Adapter>::isVirtualFunction() const {
  return isVF_;
}

MSCCLPP_API_CPP int getIBDeviceCount() {
  int num = 0;
  struct ibv_device** devices = IBVerbs::ibv_get_device_list(&num);
  if (devices == nullptr) return 0;
  IBVerbs::ibv_free_device_list(devices);
  return num;
}

std::string getHcaDevices(int deviceIndex) {
  std::string envStr = env()->hcaDevices;
  if (envStr != "") {
    std::vector<std::string> devices;
    std::stringstream ss(envStr);
    std::string device;
    while (std::getline(ss, device, ',')) {
      devices.push_back(device);
    }
    if (deviceIndex >= (int)devices.size()) {
      THROW(NET, Error, ErrorCode::InvalidUsage,
            "Not enough HCA devices are defined with MSCCLPP_HCA_DEVICES: ", envStr);
    }
    return devices[deviceIndex];
  }
  return "";
}

template <typename Adapter>
std::string getVerbsDeviceName(Transport transport) {
  using Verbs = typename Adapter::Verbs;
  if (!AllRDMATransports.has(transport)) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Not an ", Adapter::name, " transport");
  }
  int deviceIndex = static_cast<int>(transport) - static_cast<int>(Transport::RDMA0);
  std::string userHcaDevice = getHcaDevices(deviceIndex);
  if (!userHcaDevice.empty()) {
    return userHcaDevice;
  }

  int num = 0;
  struct ibv_device** devices = Verbs::ibv_get_device_list(&num);
  auto freeDevices = [](ibv_device** devices) { Verbs::ibv_free_device_list(devices); };
  std::unique_ptr<ibv_device*, decltype(freeDevices)> deviceList(devices, freeDevices);
  if (!devices || deviceIndex >= num) {
    THROW(NET, Error, ErrorCode::InvalidUsage, Adapter::name, " transport out of range: ", deviceIndex, " >= ", num);
  }
  return devices[deviceIndex]->name;
}

MSCCLPP_API_CPP std::string getIBDeviceName(Transport ibTransport) {
  return getVerbsDeviceName<IbAdapter>(ibTransport);
}

MSCCLPP_API_CPP Transport getIBTransportByDeviceName(const std::string& ibDeviceName) {
  int num;
  struct ibv_device** devices = IBVerbs::ibv_get_device_list(&num);
  for (int i = 0; i < num; ++i) {
    if (ibDeviceName == devices[i]->name) {
      switch (i) {  // TODO: get rid of this ugly switch
        case 0:
          return Transport::RDMA0;
        case 1:
          return Transport::RDMA1;
        case 2:
          return Transport::RDMA2;
        case 3:
          return Transport::RDMA3;
        case 4:
          return Transport::RDMA4;
        case 5:
          return Transport::RDMA5;
        case 6:
          return Transport::RDMA6;
        case 7:
          return Transport::RDMA7;
        default:
          THROW(NET, Error, ErrorCode::InvalidUsage, "IB device index out of range");
      }
    }
  }
  THROW(NET, Error, ErrorCode::InvalidUsage, "IB device not found");
}

#else  // !defined(USE_IBVERBS)

MSCCLPP_API_CPP int getIBDeviceCount() { return 0; }

MSCCLPP_API_CPP std::string getIBDeviceName(Transport) { return ""; }

MSCCLPP_API_CPP Transport getIBTransportByDeviceName(const std::string&) { return Transport::Unknown; }

VerbsMr::~VerbsMr() {}
VerbsMrInfo VerbsMr::getInfo() const { return VerbsMrInfo(); }
const void* VerbsMr::getBuff() const { return nullptr; }
uint32_t VerbsMr::getLkey() const { return 0; }

template <typename Adapter>
VerbsQp<Adapter>::~VerbsQp() {}
template <typename Adapter>
void VerbsQp<Adapter>::rtr(const VerbsQpInfo&) {}
template <typename Adapter>
void VerbsQp<Adapter>::rts() {}
template <typename Adapter>
void VerbsQp<Adapter>::stageSendWrite(const VerbsMr*, const VerbsMrInfo&, uint32_t, uint64_t, uint64_t, uint64_t,
                                      bool) {}
template <typename Adapter>
void VerbsQp<Adapter>::stageSendAtomicAdd(const VerbsMr*, const VerbsMrInfo&, uint64_t, uint64_t, uint64_t, bool) {}
template <typename Adapter>
void VerbsQp<Adapter>::stageSendWriteWithImm(const VerbsMr*, const VerbsMrInfo&, uint32_t, uint64_t, uint64_t, uint64_t,
                                             bool, unsigned int) {}
template <typename Adapter>
void VerbsQp<Adapter>::postSend() {}
template <typename Adapter>
void VerbsQp<Adapter>::stageRecv(uint64_t) {}
template <typename Adapter>
void VerbsQp<Adapter>::stageRecv(const VerbsMr*, uint64_t, uint32_t, uint64_t) {}
template <typename Adapter>
void VerbsQp<Adapter>::postRecv() {}
template <typename Adapter>
int VerbsQp<Adapter>::pollSendCq() {
  return 0;
}
template <typename Adapter>
int VerbsQp<Adapter>::pollRecvCq() {
  return 0;
}
template <typename Adapter>
int VerbsQp<Adapter>::getSendWcStatus(int) const {
  return 0;
}
template <typename Adapter>
std::string VerbsQp<Adapter>::getSendWcStatusString(int) const {
  return "";
}
template <typename Adapter>
int VerbsQp<Adapter>::getNumSendCqItems() const {
  return 0;
}
template <typename Adapter>
int VerbsQp<Adapter>::getRecvWcStatus(int) const {
  return 0;
}
template <typename Adapter>
std::string VerbsQp<Adapter>::getRecvWcStatusString(int) const {
  return "";
}
template <typename Adapter>
unsigned int VerbsQp<Adapter>::getRecvWcImmData(int) const {
  return 0;
}

template <typename Adapter>
std::string getVerbsDeviceName(Transport) {
  return "";
}

#endif  // !defined(USE_IBVERBS)

template class VerbsQp<IbAdapter>;
template class VerbsQp<MrcAdapter>;
template class VerbsCtx<IbAdapter>;
template class VerbsCtx<MrcAdapter>;
template std::string getVerbsDeviceName<IbAdapter>(Transport transport);
template std::string getVerbsDeviceName<MrcAdapter>(Transport transport);

}  // namespace mscclpp
