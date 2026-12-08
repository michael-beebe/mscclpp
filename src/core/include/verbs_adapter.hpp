// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_VERBS_ADAPTER_HPP_
#define MSCCLPP_VERBS_ADAPTER_HPP_

#include <mscclpp/core.hpp>
#include <string_view>

// Forward declarations of SDK structures
struct ibv_context;
struct ibv_pd;
struct ibv_mr;
struct ibv_qp;
struct ibv_cq;
struct ibv_wc;
struct ibv_send_wr;
struct ibv_recv_wr;
struct ibv_sge;
struct ibv_qp_attr;
struct ibv_qp_cap;
struct mrc_context;
struct mrc_qp;
struct mrc_cq;
struct mrc_qp_hint;

namespace mscclpp {

template <bool Native>
struct VerbsLib;

enum class RdmaProtocol : uint8_t { Ib, Mrc };

// Only the context/CQ/QP API differs. Both backends use native verbs PDs, MRs,
// work requests and completions. MRC must not open a context through the shim.
struct IbAdapter {
  struct Hint {};
  using Context = ibv_context;
  using Qp = ibv_qp;
  using Cq = ibv_cq;
  using Verbs = VerbsLib<false>;
  static constexpr bool nativeMrc = false;
  static constexpr std::string_view name = "IB";
  static constexpr RdmaProtocol protocol = RdmaProtocol::Ib;

  static Context* createContext(ibv_context* context);
  static void destroyContext(Context* context);
  static Cq* createCq(Context* context, int size);
  static void destroyCq(Cq* cq);
  static Hint* createHint(Context* context, const EndpointConfig::RdmaOptions::Mrc& options);
  static int destroyHint(Hint* hint);
  static Qp* createQp(Context* context, ibv_pd* pd, Cq* sendCq, Cq* recvCq, const ibv_qp_cap& cap);
  static int destroyQp(Qp* qp);
  static int getQpn(Qp* qp, uint32_t* qpn);
  static int modifyQp(Qp* qp, ibv_qp_attr* attr, int mask, Hint* hint = nullptr);
  static int postSend(Qp* qp, ibv_send_wr* wr, ibv_send_wr** badWr);
  static int postRecv(Qp* qp, ibv_recv_wr* wr, ibv_recv_wr** badWr);
  static int pollCq(Cq* cq, int count, ibv_wc* wc);
};

struct MrcAdapter {
  struct CcHint {
    uint8_t version;
    uint8_t reserved[3];
    uint32_t initRate;
    uint32_t minRate;
    uint32_t maxRate;
  };
  static CcHint makeCcHint(const EndpointConfig::RdmaOptions::Mrc& options, int numQpsPerPeer = 1);
  using Hint = mrc_qp_hint;
  using Context = mrc_context;
  using Qp = mrc_qp;
  using Cq = mrc_cq;
  using Verbs = VerbsLib<true>;
  static constexpr bool nativeMrc = true;
  static constexpr std::string_view name = "MRC";
  static constexpr RdmaProtocol protocol = RdmaProtocol::Mrc;

  static Context* createContext(ibv_context* context);
  static void destroyContext(Context* context);
  static Cq* createCq(Context* context, int size);
  static void destroyCq(Cq* cq);
  static Hint* createHint(Context* context, const EndpointConfig::RdmaOptions::Mrc& options);
  static int destroyHint(Hint* hint);
  static Qp* createQp(Context* context, ibv_pd* pd, Cq* sendCq, Cq* recvCq, const ibv_qp_cap& cap);
  static int destroyQp(Qp* qp);
  static int getQpn(Qp* qp, uint32_t* qpn);
  static int modifyQp(Qp* qp, ibv_qp_attr* attr, int mask, Hint* hint = nullptr);
  static int postSend(Qp* qp, ibv_send_wr* wr, ibv_send_wr** badWr);
  static int postRecv(Qp* qp, ibv_recv_wr* wr, ibv_recv_wr** badWr);
  static int pollCq(Cq* cq, int count, ibv_wc* wc);
};

}  // namespace mscclpp

#endif  // MSCCLPP_VERBS_ADAPTER_HPP_
