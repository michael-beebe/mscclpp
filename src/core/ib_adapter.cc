// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "verbs_adapter.hpp"

#if defined(USE_IBVERBS)
#include "ibverbs_wrapper.hpp"

namespace mscclpp {

IbAdapter::Context* IbAdapter::createContext(ibv_context* context) { return context; }
void IbAdapter::destroyContext(Context*) {}
IbAdapter::Cq* IbAdapter::createCq(Context* context, int size) {
  return Verbs::ibv_create_cq(context, size, nullptr, nullptr, 0);
}
void IbAdapter::destroyCq(Cq* cq) { Verbs::ibv_destroy_cq(cq); }
IbAdapter::Hint* IbAdapter::createHint(Context*, const EndpointConfig::RdmaOptions::Mrc&) { return nullptr; }
int IbAdapter::destroyHint(Hint*) { return 0; }
IbAdapter::Qp* IbAdapter::createQp(Context*, ibv_pd* pd, Cq* sendCq, Cq* recvCq, const ibv_qp_cap& cap) {
  ibv_qp_init_attr attr = {};
  attr.send_cq = sendCq;
  attr.recv_cq = recvCq;
  attr.qp_type = IBV_QPT_RC;
  attr.cap = cap;
  return Verbs::ibv_create_qp(pd, &attr);
}
int IbAdapter::destroyQp(Qp* qp) { return Verbs::ibv_destroy_qp(qp); }
int IbAdapter::getQpn(Qp* qp, uint32_t* qpn) {
  *qpn = qp->qp_num;
  return 0;
}
int IbAdapter::modifyQp(Qp* qp, ibv_qp_attr* attr, int mask, Hint*) { return Verbs::ibv_modify_qp(qp, attr, mask); }
int IbAdapter::postSend(Qp* qp, ibv_send_wr* wr, ibv_send_wr** badWr) { return Verbs::ibv_post_send(qp, wr, badWr); }
int IbAdapter::postRecv(Qp* qp, ibv_recv_wr* wr, ibv_recv_wr** badWr) { return Verbs::ibv_post_recv(qp, wr, badWr); }
int IbAdapter::pollCq(Cq* cq, int count, ibv_wc* wc) { return Verbs::ibv_poll_cq(cq, count, wc); }

}  // namespace mscclpp
#endif  // defined(USE_IBVERBS)
