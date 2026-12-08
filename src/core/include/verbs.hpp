// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_VERBS_HPP_
#define MSCCLPP_VERBS_HPP_

#include <memory>
#include <string>
#include <vector>

#include "verbs_adapter.hpp"

namespace mscclpp {

struct GpuNetIoDevice;

template <typename Adapter>
class VerbsCtx;

struct VerbsMrInfo {
  uint64_t addr;
  uint32_t rkey;
};

class VerbsMr {
 public:
  ~VerbsMr();

  VerbsMrInfo getInfo() const;
  const void* getBuff() const;
  uint32_t getLkey() const;

 private:
  VerbsMr(ibv_pd* pd, void* buff, std::size_t size, bool isDataDirect, bool native);

  ibv_mr* mr_;
  void* buff_;
  std::size_t size_;
  bool native_;

  template <typename Adapter>
  friend class VerbsCtx;
};
using IbMr = VerbsMr;
using IbMrInfo = VerbsMrInfo;

// QP info to be shared with the remote peer
struct VerbsQpInfo {
  uint16_t lid;
  uint8_t linkLayer;
  uint32_t qpn;
  uint64_t spn;
  int mtu;
  uint64_t iid;
  bool isGrh;
};
using IbQpInfo = VerbsQpInfo;

enum class WsStatus {
  Success,
};

template <typename Adapter>
class VerbsQp {
 public:
  ~VerbsQp();

  void rtr(const VerbsQpInfo& info);
  void rts();
  void stageSendWrite(const VerbsMr* mr, const VerbsMrInfo& info, uint32_t size, uint64_t wrId, uint64_t srcOffset,
                      uint64_t dstOffset, bool signaled);
  void stageSendAtomicAdd(const VerbsMr* mr, const VerbsMrInfo& info, uint64_t wrId, uint64_t dstOffset,
                          uint64_t addVal, bool signaled);
  void stageSendWriteWithImm(const VerbsMr* mr, const VerbsMrInfo& info, uint32_t size, uint64_t wrId,
                             uint64_t srcOffset, uint64_t dstOffset, bool signaled, unsigned int immData);
  void postSend();

  void stageRecv(uint64_t wrId);
  void stageRecv(const VerbsMr* mr, uint64_t wrId, uint32_t size, uint64_t offset = 0);
  void postRecv();

  int pollSendCq();
  int pollRecvCq();

  VerbsQpInfo& getInfo() { return info_; }
  int getSendWcStatus(int idx) const;
  std::string getSendWcStatusString(int idx) const;
  int getNumSendCqItems() const;
  int getRecvWcStatus(int idx) const;
  std::string getRecvWcStatusString(int idx) const;
  unsigned int getRecvWcImmData(int idx) const;

 private:
  using Verbs = typename Adapter::Verbs;

  struct SendWrInfo {
    ibv_send_wr* wr;
    ibv_sge* sge;
  };

  struct RecvWrInfo {
    ibv_recv_wr* wr;
    ibv_sge* sge;
  };

  VerbsQp(typename Adapter::Context* ctx, ibv_context* verbsCtx, ibv_pd* pd, int portNum, int gidIndex,
          int maxSendCqSize, int maxSendCqPollNum, int maxSendWr, int maxRecvWr, int maxWrPerSend, bool noAtomic,
          const EndpointConfig::RdmaOptions::Mrc& mrc);
  void reset();
  SendWrInfo getNewSendWrInfo();
  RecvWrInfo getNewRecvWrInfo();

  int portNum_;
  int gidIndex_;

  VerbsQpInfo info_;

  typename Adapter::Qp* qp_;
  typename Adapter::Hint* hint_;
  typename Adapter::Cq* sendCq_;
  typename Adapter::Cq* recvCq_;
  std::shared_ptr<std::vector<ibv_wc>> sendWcs_;
  std::shared_ptr<std::vector<ibv_wc>> recvWcs_;
  std::shared_ptr<std::vector<ibv_send_wr>> sendWrs_;
  std::shared_ptr<std::vector<ibv_sge>> sendSges_;
  std::shared_ptr<std::vector<ibv_recv_wr>> recvWrs_;
  std::shared_ptr<std::vector<ibv_sge>> recvSges_;
  int numStagedSend_;
  int numStagedRecv_;
  int numPostedSignaledSend_;
  int numStagedSignaledSend_;

  const int maxSendCqSize_;
  const int maxSendCqPollNum_;
  const int maxSendWr_;
  const int maxWrPerSend_;
  const int maxRecvWr_;
  const bool noAtomic_;

  friend class VerbsCtx<Adapter>;
};

template <typename Adapter>
class VerbsCtx {
 public:
#if defined(USE_IBVERBS)
  VerbsCtx(const std::string& devName);
  ~VerbsCtx();

  std::shared_ptr<VerbsQp<Adapter>> createQp(int port, int gidIndex, int maxSendCqSize, int maxSendCqPollNum,
                                             int maxSendWr, int maxRecvWr, int maxWrPerSend, bool noAtomic,
                                             const EndpointConfig::RdmaOptions::Mrc& mrc = {});
  std::unique_ptr<const VerbsMr> registerMr(void* buff, std::size_t size);
  bool supportsRdmaAtomics() const;
  bool isMlx5() const;
  bool isDataDirect() const;
  bool isVirtualFunction() const;

  /// Resolve `port` (or pick any usable port if it is -1) and return the local port/GID addressing info that a
  /// remote QP needs to connect to a QP on this port. `qpn` is left as 0.
  VerbsQpInfo getPortInfo(int& port, int gidIndex) const;
  ibv_pd* getPd() const { return pd_; }

  /// DOCA GPUNetIO handles opened on this device's protection domain, created on first use. Requires GPUNetIO.
  GpuNetIoDevice& gpuNetIoDevice();
#else
  VerbsCtx(const std::string& devName) : devName_(devName) {}
  ~VerbsCtx() {}

  std::shared_ptr<VerbsQp<Adapter>> createQp(int, int, int, int, int, int, int, bool,
                                             const EndpointConfig::RdmaOptions::Mrc& = {}) {
    return nullptr;
  }
  std::unique_ptr<const VerbsMr> registerMr([[maybe_unused]] void* buff, [[maybe_unused]] std::size_t size) {
    return nullptr;
  }
  bool supportsRdmaAtomics() const { return false; }
  bool isMlx5() const { return false; }
  bool isDataDirect() const { return false; }
  bool isVirtualFunction() const { return false; }
  VerbsQpInfo getPortInfo(int&, int) const { return {}; }
  ibv_pd* getPd() const { return nullptr; }
#endif

  const std::string& getDevName() const { return devName_; };

 private:
  using Verbs = typename Adapter::Verbs;
  void reset();
  bool isPortUsable(int port, int gidIndex) const;
  int getAnyUsablePort(int gidIndex) const;

  const std::string devName_;
  ibv_context* verbsCtx_;
  typename Adapter::Context* ctx_;
  ibv_pd* pd_;
  bool supportsRdmaAtomics_;
  bool isMlx5_;
  bool isDataDirect_;
  bool isVF_;
#if defined(USE_IBVERBS)
  std::unique_ptr<GpuNetIoDevice> gpuNetIoDevice_;
#endif
};

using IbCtx = VerbsCtx<IbAdapter>;
using MrcCtx = VerbsCtx<MrcAdapter>;
using IbQp = VerbsQp<IbAdapter>;
using MrcQp = VerbsQp<MrcAdapter>;

#if defined(USE_IBVERBS)
template <>
GpuNetIoDevice& VerbsCtx<IbAdapter>::gpuNetIoDevice();
#endif

template <typename Adapter>
std::string getVerbsDeviceName(Transport transport);

namespace detail {

// A failed QP destruction must not free its attached hint.
template <typename Adapter>
bool destroyQpAndHint(typename Adapter::Qp*& qp, typename Adapter::Hint*& hint) {
  if (qp) {
    if (Adapter::destroyQp(qp) != 0) return false;
    qp = nullptr;
  }
  if (hint) {
    if (Adapter::destroyHint(hint) != 0) return false;
    hint = nullptr;
  }
  return true;
}

}  // namespace detail
}  // namespace mscclpp

#endif  // MSCCLPP_VERBS_HPP_
