// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <cerrno>
#include <cstring>
#include <limits>
#include <mscclpp/errors.hpp>

#include "verbs_adapter.hpp"

#if defined(MSCCLPP_USE_MRC)
#include <mrc.h>
#endif

#include "logger.hpp"

namespace mscclpp {

// The version-1 vendor ABI uses provider units, not bits/s. Reserved bytes stay zero.
MrcAdapter::CcHint MrcAdapter::makeCcHint(const EndpointConfig::RdmaOptions::Mrc& options, int numQpsPerPeer) {
  static_assert(sizeof(CcHint) == 16);
  if (numQpsPerPeer <= 0) {
    throw Error("MRC QP hint requires a positive QP count", ErrorCode::InvalidUsage);
  }
  const auto initRate = options.ccInitRate;
  auto minRate = options.ccMinRate;
  const auto maxRate = options.ccMaxRate;
  constexpr auto max = std::numeric_limits<uint32_t>::max();
  if (initRate < 0 || minRate < 0 || maxRate < 0 || initRate > max || maxRate > max || minRate / numQpsPerPeer > max) {
    throw Error("MRC CC rates must be nonnegative and fit uint32_t per QP", ErrorCode::InvalidUsage);
  }
  minRate /= numQpsPerPeer;
  CcHint hint{};
  if (initRate || minRate || maxRate) {
    hint.version = 1;
    hint.initRate = static_cast<uint32_t>(initRate);
    hint.minRate = static_cast<uint32_t>(minRate);
    hint.maxRate = static_cast<uint32_t>(maxRate);
  }
  return hint;
}

#if defined(MSCCLPP_USE_MRC)
MrcAdapter::Context* MrcAdapter::createContext(ibv_context* context) {
  mrc_attr attr = {};
  int supported = 0;
  int ret = ::mrc_query_device(context, &attr, &supported);
  if (ret != 0) {
    THROW(NET, IbError, ret < 0 ? errno : ret, "mrc_query_device failed");
  }
  if (!supported) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Selected device does not support native MRC");
  }
  mrc_context_attr contextAttr = {};
  contextAttr.mrc_api_version_used = MRC_API_VER_USED;
  return ::mrc_create_context(context, &contextAttr);
}
void MrcAdapter::destroyContext(Context* context) { (void)::mrc_destroy_context(context); }
MrcAdapter::Cq* MrcAdapter::createCq(Context* context, int size) {
  return ::mrc_create_cq(context, size, nullptr, nullptr, 0);
}
void MrcAdapter::destroyCq(Cq* cq) { (void)::mrc_destroy_cq(cq); }
MrcAdapter::Hint* MrcAdapter::createHint(Context* context, const EndpointConfig::RdmaOptions::Mrc& options) {
  if (!options.qpHintEnable) return nullptr;
  // MSCCL++ currently owns one QP per connection. Preserve the plugin's
  // connection-wide MIN_RATE / QP-count semantics without inventing a mesh size.
  constexpr int numQpsPerPeer = 1;
  const auto cc = makeCcHint(options, numQpsPerPeer);
  static_assert(sizeof(cc) <= MRC_MAX_VENDOR_CFG_SIZE);
  mrc_qp_hint_init_attr attr{};
  attr.attr.num_qps_per_peer = numQpsPerPeer;
  attr.attr.num_send_peers = 1;
  std::memcpy(attr.attr.vendor_cfg, &cc, sizeof(cc));
  INFO(NET, "Native MRC QP hint num_qps_per_peer=1 num_send_peers=1 cc_version=", cc.version,
       " cc_init_rate=", cc.initRate, " cc_min_rate=", cc.minRate, " cc_max_rate=", cc.maxRate);
  auto* hint = ::mrc_create_qp_hint(context, &attr);
  if (!hint) {
    THROW(NET, IbError, errno, "mrc_create_qp_hint failed (errno ", errno, ")");
  }
  return hint;
}
int MrcAdapter::destroyHint(Hint* hint) { return ::mrc_destroy_qp_hint(hint); }
MrcAdapter::Qp* MrcAdapter::createQp(Context* context, ibv_pd* pd, Cq* sendCq, Cq* recvCq, const ibv_qp_cap& cap) {
  mrc_qp_init_attr attr = {};
  attr.send_cq = sendCq;
  attr.recv_cq = recvCq;
  attr.pd = pd;
  attr.cap = cap;
  return ::mrc_create_qp(context, &attr);
}
int MrcAdapter::destroyQp(Qp* qp) { return ::mrc_destroy_qp(qp); }
int MrcAdapter::getQpn(Qp* qp, uint32_t* qpn) { return ::mrc_get_qpn(qp, qpn); }
int MrcAdapter::modifyQp(Qp* qp, ibv_qp_attr* attr, int mask, Hint* hint) {
  mrc_qp_attr mrcAttr = {};
  int mrcMask = 0;
  if (hint && (mask & IBV_QP_STATE) && attr->qp_state == IBV_QPS_INIT) {
    mrcAttr.qp_hint = hint;
    mrcMask |= MRC_QP_HINT;
  }
  if (mask & IBV_QP_TIMEOUT) {
    // MRC uses 1.024us rather than IB's 4.096us base. Preserve the nominal
    // timeout (IB exponent 18 -> MRC exponent 20), not the packet retry policy.
    if (attr->timeout > 22) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "Timeout exceeds the native MRC limit");
    }
    mrcAttr.timeout = attr->timeout + 2;
    mrcMask |= MRC_QP_TIMEOUT;
  }
  // Keep PORT and retry/RNR fields, as in the native plugin. Despite the
  // header's unsupported-mask list, DOCA 3.2 uses these fields: omitting PORT
  // leaves port 0; omitting retry/RNR leaves zero retries (verified by query).
  // Timeout uses the native mask; read/atomic and alternate-path masks do not.
  mask &=
      ~(IBV_QP_TIMEOUT | IBV_QP_MAX_QP_RD_ATOMIC | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_ALT_PATH | IBV_QP_PATH_MIG_STATE);
  return ::mrc_modify_qp(qp, attr, mask, &mrcAttr, mrcMask);
}
int MrcAdapter::postSend(Qp* qp, ibv_send_wr* wr, ibv_send_wr** badWr) { return ::mrc_post_send(qp, wr, badWr); }
int MrcAdapter::postRecv(Qp* qp, ibv_recv_wr* wr, ibv_recv_wr** badWr) { return ::mrc_post_recv(qp, wr, badWr); }
int MrcAdapter::pollCq(Cq* cq, int count, ibv_wc* wc) { return ::mrc_poll_cq(cq, count, wc); }
#else
MrcAdapter::Context* MrcAdapter::createContext(ibv_context*) {
  THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
}
void MrcAdapter::destroyContext(Context*) {}
MrcAdapter::Cq* MrcAdapter::createCq(Context*, int) {
  THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
}
void MrcAdapter::destroyCq(Cq*) {}
MrcAdapter::Hint* MrcAdapter::createHint(Context*, const EndpointConfig::RdmaOptions::Mrc&) {
  THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
}
int MrcAdapter::destroyHint(Hint*) { return 0; }
MrcAdapter::Qp* MrcAdapter::createQp(Context*, ibv_pd*, Cq*, Cq*, const ibv_qp_cap&) {
  THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
}
int MrcAdapter::destroyQp(Qp*) { return 0; }
int MrcAdapter::getQpn(Qp*, uint32_t*) {
  THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
}
int MrcAdapter::modifyQp(Qp*, ibv_qp_attr*, int, Hint*) {
  THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
}
int MrcAdapter::postSend(Qp*, ibv_send_wr*, ibv_send_wr**) {
  THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
}
int MrcAdapter::postRecv(Qp*, ibv_recv_wr*, ibv_recv_wr**) {
  THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
}
int MrcAdapter::pollCq(Cq*, int, ibv_wc*) {
  THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
}
#endif

}  // namespace mscclpp
