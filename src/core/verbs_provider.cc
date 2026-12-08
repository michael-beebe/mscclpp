// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "verbs_provider.hpp"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <mscclpp/env.hpp>
#include <mscclpp/errors.hpp>
#include <mscclpp/numa.hpp>
#include <mscclpp/utils.hpp>
#include <thread>

#if defined(ENABLE_NPKIT)
#include <mscclpp/npkit/npkit.hpp>
#endif

#include "atomic.hpp"
#include "connection.hpp"
#include "gdr.hpp"
#include "gpunetio.hpp"
#include "logger.hpp"
#include "serialization.hpp"

namespace mscclpp {

template <typename Adapter>
class VerbsConnection : public BaseConnection {
 private:
  Transport transport_;
  Transport remoteTransport_;
  std::weak_ptr<VerbsQp<Adapter>> qp_;
  std::unique_ptr<uint64_t> atomicSrc_;
  RegisteredMemory atomicSrcMem_;
  const VerbsMr* atomicSrcMr_ = nullptr;

  // For write-with-imm mode (HostNoAtomic): uses RDMA write-with-imm to signal
  // instead of atomic operations, with a host thread forwarding to GPU for memory consistency.
  bool ibNoAtomic_;
  bool gdrSignalForwarding_;  // ibNoAtomic_ && gdrEnabled() — decided once at construction
  std::thread recvThread_;
  std::atomic<bool> stopRecvThread_;
  std::atomic<bool> recvThreadError_;  // Set by recv thread on fatal error
  std::string recvThreadErrorMsg_;     // Error message from recv thread (written before recvThreadError_ is set)
  int localGpuDeviceId_;               // Local GPU device ID for CUDA context and GDR mapping

  // Signal forwarding design (HostNoAtomic mode):
  // - Sender: 0-byte RDMA WRITE_WITH_IMM carrying the lower 32 bits of the token in imm_data.
  // - Receiver: CPU recv thread polls recv CQ for WRITE_WITH_IMM completions (CQE), reads
  //   the lower 32 bits from imm_data, reconstructs the full 64-bit token using wrap-around
  //   detection (monotonically increasing tokens: if lower 32 bits decrease, the upper half
  //   incremented), then writes it to signalAddr_ via atomicStore through GDRCopy BAR1.
  uint64_t signalAddr_;
  std::shared_ptr<uint64_t> signalToken_;

  std::unique_ptr<GdrMap> signalGdrMap_;

  void recvThreadFunc();

 public:
  VerbsConnection(std::shared_ptr<Context> context, const Endpoint& localEndpoint, const Endpoint& remoteEndpoint);
  ~VerbsConnection();

  /// Start signal forwarding to the given memory address.
  /// Must be called before the remote sends any updateAndSync in HostNoAtomic mode.
  /// @param mem Shared pointer to the GPU memory for the signal token.
  void startSignalForwarding(std::shared_ptr<uint64_t> mem) override;

  /// Stop signal forwarding and release associated resources.
  void stopSignalForwarding() override;

  bool isSignalForwarding() const override;

  Transport transport() const override;

  Transport remoteTransport() const override;

  void write(RegisteredMemory dst, uint64_t dstOffset, RegisteredMemory src, uint64_t srcOffset,
             uint64_t size) override;
  void updateAndSync(RegisteredMemory dst, uint64_t dstOffset, uint64_t* src, uint64_t newValue) override;
  void accumulate(RegisteredMemory dst, uint64_t dstOffset, int64_t value) override;

  void flush(int64_t timeoutUsec) override;

  void requestFlush() override;
  bool progressFlush() override;
};

VerbsMemory::VerbsMemory(std::shared_ptr<RdmaProvider> provider, std::unique_ptr<const VerbsMr> mr)
    : RdmaMemory(std::move(provider)), mr_(std::move(mr)), info_(mr_->getInfo()) {}

VerbsMemory::VerbsMemory(const VerbsMrInfo& info) { std::memcpy(&info_, &info, sizeof(info_)); }

void VerbsMemory::serialize(std::vector<char>& data) const { detail::serialize(data, info_); }

template <typename Adapter>
VerbsEndpoint<Adapter>::VerbsEndpoint(std::shared_ptr<RdmaProvider> provider, VerbsCtx<Adapter>& context,
                                      EndpointConfig& config)
    : RdmaEndpoint(std::move(provider)), context_(&context), noAtomic_(Adapter::nativeMrc) {
  if (config.maxWriteQueueSize <= 0) {
    config.maxWriteQueueSize = config.ib.maxCqSize;
  }

  if (config.ib.mode == EndpointConfig::Ib::Mode::Device) {
    if constexpr (Adapter::nativeMrc) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC does not support Device mode");
    } else {
      if (config.device.type != DeviceType::GPU) {
        THROW(NET, Error, ErrorCode::InvalidUsage, "IB Device mode requires a GPU endpoint");
      }
      if (config.ib.gidIndex < 0) {
        config.ib.gidIndex = env()->ibGidIndex;
      }
      gpuNetIoQp_ = std::make_shared<GpuNetIoQp>(context, config.device.id, config.ib.port, config.ib.gidIndex);
      std::memcpy(&info_, &gpuNetIoQp_->info(), sizeof(info_));
      return;
    }
  }

  if (config.ib.mode == EndpointConfig::Ib::Mode::HostNoAtomic) {
    noAtomic_ = true;
  } else if (config.ib.mode == EndpointConfig::Ib::Mode::Default) {
    noAtomic_ = Adapter::nativeMrc || (env()->ibvMode == "host-no-atomic");
  }

  if (!noAtomic_ && !context.supportsRdmaAtomics()) {
    WARN(NET, "IB device ", context.getDevName(),
         " does not support RDMA atomics. Falling back to write-with-immediate mode (HostNoAtomic).");
    noAtomic_ = true;
  }

  if (config.ib.gidIndex < 0) {
    config.ib.gidIndex = env()->ibGidIndex;
  }

  int maxRecvWr = noAtomic_ ? config.ib.maxRecvWr : 0;
  qp_ = context.createQp(config.ib.port, config.ib.gidIndex, config.ib.maxCqSize, config.ib.maxCqPollNum,
                         config.ib.maxSendWr, maxRecvWr, config.ib.maxWrPerSend, noAtomic_, config.ib.mrc);
  std::memcpy(&info_, &qp_->getInfo(), sizeof(info_));
}

template <typename Adapter>
VerbsEndpoint<Adapter>::VerbsEndpoint(const VerbsQpInfo& info, bool noAtomic) : noAtomic_(noAtomic) {
  std::memcpy(&info_, &info, sizeof(info_));
}

template <typename Adapter>
void VerbsEndpoint<Adapter>::serialize(std::vector<char>& data) const {
  detail::serialize(data, Adapter::protocol);
  detail::serialize(data, info_);
  detail::serialize(data, noAtomic_);
}

template <typename Adapter>
std::shared_ptr<BaseConnection> VerbsEndpoint<Adapter>::createConnection(std::shared_ptr<Context> context,
                                                                         const Endpoint& local,
                                                                         const Endpoint& remote) const {
  if (!isLocal()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "Cannot create a connection from a remote ", Adapter::name,
          " endpoint");
  }
  if constexpr (!Adapter::nativeMrc) {
    if (gpuNetIoQp_) {
      return std::make_shared<GpuNetIoConnection>(std::move(context), local, remote);
    }
  }
  return std::make_shared<VerbsConnection<Adapter>>(std::move(context), local, remote);
}

template <typename Adapter>
VerbsProvider<Adapter>::VerbsProvider(Transport transport) : context_(getVerbsDeviceName<Adapter>(transport)) {}

template <typename Adapter>
std::shared_ptr<RdmaEndpoint> VerbsProvider<Adapter>::createEndpoint(EndpointConfig& config) {
  return std::make_shared<VerbsEndpoint<Adapter>>(shared_from_this(), context_, config);
}

template <typename Adapter>
std::shared_ptr<RdmaMemory> VerbsProvider<Adapter>::registerMemory(void* data, size_t size) {
  return std::make_shared<VerbsMemory>(shared_from_this(), context_.registerMr(data, size));
}

template <typename Adapter>
static const VerbsEndpoint<Adapter>& getVerbsEndpoint(const RdmaEndpoint& endpoint) {
  const auto* verbsEndpoint = dynamic_cast<const VerbsEndpoint<Adapter>*>(&endpoint);
  if (!verbsEndpoint) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "RDMA protocol mismatch: expected an ", Adapter::name, " endpoint");
  }
  return *verbsEndpoint;
}

const IbEndpoint& getIbEndpoint(const RdmaEndpoint& endpoint) { return getVerbsEndpoint<IbAdapter>(endpoint); }

static const VerbsMemory& getVerbsMemory(const TransportInfo& info) {
  if (!getRdmaTransports().has(info.transport) || !info.rdmaMemory) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Expected verbs memory");
  }
  // Both native backends bind transport records to the same MR representation.
  return static_cast<const VerbsMemory&>(*info.rdmaMemory);
}

const VerbsMemory& getIbMemory(const TransportInfo& info) {
  if (!AllRDMATransports.has(info.transport) || !info.rdmaMemory) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Expected IB memory");
  }
  return getVerbsMemory(info);
}

std::vector<char>::const_iterator deserializeVerbsEndpoint(const std::vector<char>::const_iterator& pos,
                                                           std::shared_ptr<RdmaEndpoint>& endpoint) {
  RdmaProtocol protocol;
  VerbsQpInfo info;
  bool noAtomic;
  auto it = detail::deserialize(pos, protocol);
  it = detail::deserialize(it, info);
  it = detail::deserialize(it, noAtomic);
  switch (protocol) {
    case RdmaProtocol::Ib:
      endpoint = std::make_shared<IbEndpoint>(info, noAtomic);
      break;
    case RdmaProtocol::Mrc:
      endpoint = std::make_shared<MrcEndpoint>(info, noAtomic);
      break;
    default:
      THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA protocol");
  }
  return it;
}

std::vector<char>::const_iterator deserializeVerbsMemory(const std::vector<char>::const_iterator& pos,
                                                         std::shared_ptr<RdmaMemory>& memory) {
  VerbsMrInfo info;
  auto it = detail::deserialize(pos, info);
  memory = std::make_shared<VerbsMemory>(info);
  return it;
}

// Shared host connection protocol for IB and native MRC.

template <typename Adapter>
void VerbsConnection<Adapter>::recvThreadFunc() {
  // Set the CUDA device context for this thread
  if (localGpuDeviceId_ >= 0) {
    cudaError_t err = cudaSetDevice(localGpuDeviceId_);
    if (err != cudaSuccess) {
      WARN(NET, "IBConnection recvThreadFunc: cudaSetDevice(", localGpuDeviceId_,
           ") failed: ", cudaGetErrorString(err));
      return;
    }
    // Bind this thread to the NUMA node of the local GPU for optimal memory access
    int deviceNumaNode = getDeviceNumaNode(localGpuDeviceId_);
    if (deviceNumaNode >= 0) {
      numaBind(deviceNumaNode);
    }
  }

  uint32_t lastImmData = 0;
  uint64_t immHighBits = 0;
  uint64_t newValueHost = 0;

  auto qp = qp_.lock();
  if (!qp) return;

  while (!stopRecvThread_.load(std::memory_order_relaxed)) {
    int wcNum = qp->pollRecvCq();
    if (wcNum < 0) {
      recvThreadErrorMsg_ = "pollRecvCq failed";
      recvThreadError_.store(true, std::memory_order_release);
      WARN(NET, "IBConnection recvThreadFunc: ", recvThreadErrorMsg_);
      break;
    }

    for (int i = 0; i < wcNum; ++i) {
      int status = qp->getRecvWcStatus(i);
      if (status != static_cast<int>(WsStatus::Success)) {
        // A failed recv WC typically means the QP entered error state (e.g., WR Flushed Error).
        // All remaining WRs will also fail — no recovery without QP recreation. Exit the thread
        // and set the error flag so the main thread can detect it.
        recvThreadErrorMsg_ = std::string("recv work completion failed: ") + qp->getRecvWcStatusString(i);
        recvThreadError_.store(true, std::memory_order_release);
        WARN(NET, "IBConnection recvThreadFunc: ", recvThreadErrorMsg_);
        return;
      }

      // Read the lower 32 bits of the token from imm_data. Reconstruct the full 64-bit value
      // using wrap-around detection: tokens increase monotonically, so if the new lower 32 bits
      // are less than the previous value, the upper 32 bits must have incremented by 1.
      uint32_t immData = qp->getRecvWcImmData(i);
      if (immData < lastImmData) {
        immHighBits += (1ULL << 32);
      }
      lastImmData = immData;
      newValueHost = immHighBits | static_cast<uint64_t>(immData);

      // Forward the token to the semaphore's inbound token address via atomicStore
      // through the GDRCopy BAR1 mapping. The GPU reads with system-scope acquire.
      if (signalAddr_ != 0) {
        if (signalGdrMap_ && signalGdrMap_->valid()) {
          atomicStore(signalGdrMap_->hostPtr(), newValueHost, memoryOrderRelaxed);
        } else if (localGpuDeviceId_ < 0) {
          atomicStore(reinterpret_cast<uint64_t*>(signalAddr_), newValueHost, memoryOrderRelease);
        } else {
          // For HIP/ROCm.
          // NOTE: may need a fix in the future to ensure BAR1 mapping.
          *reinterpret_cast<volatile uint64_t*>(signalAddr_) = newValueHost;
        }
      }

      // Post another recv for future messages
      qp->stageRecv(/*wrId=*/0);
      qp->postRecv();
    }
  }
}

template <typename Adapter>
VerbsConnection<Adapter>::VerbsConnection(std::shared_ptr<Context> context, const Endpoint& localEndpoint,
                                          const Endpoint& remoteEndpoint)
    : BaseConnection(context, localEndpoint),
      transport_(localEndpoint.transport()),
      remoteTransport_(remoteEndpoint.transport()),
      atomicSrc_(std::make_unique<uint64_t>(0)),
      ibNoAtomic_(false),
      gdrSignalForwarding_(false),
      stopRecvThread_(false),
      recvThreadError_(false),
      localGpuDeviceId_(localEndpoint.device().type == DeviceType::GPU ? localEndpoint.device().id : -1),
      signalAddr_(0) {
  const auto& localIbEndpoint = getVerbsEndpoint<Adapter>(*getImpl(localEndpoint).rdmaEndpoint_);
  const auto& remoteIbEndpoint = getVerbsEndpoint<Adapter>(*getImpl(remoteEndpoint).rdmaEndpoint_);
  ibNoAtomic_ = localIbEndpoint.noAtomic();
  if constexpr (Adapter::nativeMrc) {
    if (!ibNoAtomic_ || !remoteIbEndpoint.noAtomic()) {
      THROW(CONN, Error, ErrorCode::InvalidUsage, "Native MRC requires write-with-immediate signaling on both peers");
    }
  }
  qp_ = localIbEndpoint.qp();
  qp_.lock()->rtr(remoteIbEndpoint.info());
  qp_.lock()->rts();
  atomicSrcMem_ = context->registerMemory(atomicSrc_.get(), sizeof(uint64_t), transport_);
  validateTransport(atomicSrcMem_, transport_);
  atomicSrcMr_ = getVerbsMemory(getImpl(atomicSrcMem_).getTransportInfo(transport_)).mr();

  if (ibNoAtomic_) {
#if defined(MSCCLPP_USE_CUDA)
    // On CUDA, HostNoAtomic requires GDRCopy for CPU→GPU signal forwarding through BAR1.
    if (localGpuDeviceId_ >= 0 && !gdrEnabled()) {
      THROW(CONN, Error, ErrorCode::InvalidUsage,
            "IB host-no-atomic mode on CUDA requires GDRCopy: ", gdrStatusMessage());
    }
    gdrSignalForwarding_ = localGpuDeviceId_ >= 0;
#endif  // defined(MSCCLPP_USE_CUDA)

    // On platforms with a CPU-GPU bridge that reorders posted writes (e.g., Grace/GB200
    // NVLink-C2C), HostNoAtomic requires Data Direct for correct memory ordering. Data Direct
    // routes NIC DMA through the PCIe Data Direct engine, bypassing the bridge. It is available
    // on Virtual Function (VF) devices. On platforms without such a bridge (x86, non-Grace
    // aarch64), HostNoAtomic works without Data Direct.
    //
    // We cannot reliably detect the bridge at compile time or runtime, so we emit a warning
    // when the device is not a VF. If data corruption occurs, switching to VF devices with
    // Data Direct or using IbMode::Host with RDMA atomics will resolve it.
    {
      const auto& ibCtx = localIbEndpoint.context();
      if (!ibCtx.isVirtualFunction()) {
        WARN(CONN,
             "IB HostNoAtomic mode without a Virtual Function (VF) device may cause data corruption "
             "on platforms with a CPU-GPU bridge that reorders posted writes (e.g., Grace/GB200). "
             "Device ",
             ibCtx.getDevName(),
             " is not a VF. "
             "If you experience data corruption, use VF devices with Data Direct or IbMode::Host.");
      }
    }

    // Pre-post receive requests for incoming WRITE_WITH_IMM notifications.
    // The recv CQE guarantees the preceding data WRITE has been committed to GPU memory.
    auto qp = qp_.lock();
    int maxRecvWr = localEndpoint.config().ib.maxRecvWr;
    for (int i = 0; i < maxRecvWr; ++i) {
      qp->stageRecv(/*wrId=*/0);
    }
    qp->postRecv();
    // The recv thread is started later in startSignalForwarding() when the semaphore
    // provides the signal forwarding destination. This ensures the thread lifetime is
    // bounded by the GdrMap lifetime (created before start, destroyed after stop).
    INFO(CONN, Adapter::name, "Connection via ", localIbEndpoint.context().getDevName(),
         " created with signal forwarding (HostNoAtomic) mode");
  } else {
    INFO(CONN, Adapter::name, "Connection via ", localIbEndpoint.context().getDevName(), " created with atomic mode");
  }
}

template <typename Adapter>
VerbsConnection<Adapter>::~VerbsConnection() {
  stopSignalForwarding();
}

template <typename Adapter>
Transport VerbsConnection<Adapter>::transport() const {
  return transport_;
}

template <typename Adapter>
Transport VerbsConnection<Adapter>::remoteTransport() const {
  return remoteTransport_;
}

template <typename Adapter>
bool VerbsConnection<Adapter>::isSignalForwarding() const {
  return ibNoAtomic_;
}

template <typename Adapter>
void VerbsConnection<Adapter>::startSignalForwarding(std::shared_ptr<uint64_t> mem) {
  if (!ibNoAtomic_) return;
  if (!mem || recvThread_.joinable()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "Signal forwarding requires a token and an idle receive thread");
  }
  // Set up the forwarding destination and GdrMap, then start the recv thread.
  // Order: set address → create GdrMap → start thread.
  signalAddr_ = reinterpret_cast<uint64_t>(mem.get());
  if (gdrSignalForwarding_) {
    signalGdrMap_ = std::make_unique<GdrMap>(mem, localGpuDeviceId_);
  }
  signalToken_ = std::move(mem);
  if (ibNoAtomic_) {
    stopRecvThread_.store(false, std::memory_order_relaxed);
    recvThread_ = std::thread([this]() { this->recvThreadFunc(); });
  }
  INFO(CONN, "IBConnection startSignalForwarding: ", (void*)signalAddr_);
}

template <typename Adapter>
void VerbsConnection<Adapter>::stopSignalForwarding() {
  // Stop the recv thread, then tear down GdrMap and address.
  // Order: stop thread → destroy GdrMap → clear address.
  if (ibNoAtomic_) {
    stopRecvThread_.store(true, std::memory_order_relaxed);
    if (recvThread_.joinable()) {
      recvThread_.join();
    }
  }
  if (gdrSignalForwarding_) {
    signalGdrMap_.reset();
  }
  signalAddr_ = 0;
  signalToken_.reset();
  INFO(CONN, "IBConnection stopSignalForwarding");
}

template <typename Adapter>
void VerbsConnection<Adapter>::write(RegisteredMemory dst, uint64_t dstOffset, RegisteredMemory src, uint64_t srcOffset,
                                     uint64_t size) {
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_WRITE_ENTRY)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_WRITE_ENTRY, uint32_t(size), 0, *NpKit::GetCpuTimestamp(), 0);
#endif

  validateTransport(dst, remoteTransport(), dstOffset, size);
  validateTransport(src, transport(), srcOffset, size);

  const auto& dstMemory = getVerbsMemory(getImpl(dst).getTransportInfo(remoteTransport()));
  if (dstMemory.isLocal()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "dst is local, which is not supported");
  }
  const auto& srcMemory = getVerbsMemory(getImpl(src).getTransportInfo(transport()));
  if (!srcMemory.isLocal()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "src is remote, which is not supported");
  }

  auto dstMrInfo = dstMemory.info();
  auto srcMr = srcMemory.mr();

  qp_.lock()->stageSendWrite(srcMr, dstMrInfo, (uint32_t)size, /*wrId=*/0, /*srcOffset=*/srcOffset,
                             /*dstOffset=*/dstOffset, /*signaled=*/true);

  qp_.lock()->postSend();
  INFO(CONN, "IBConnection write: from ", (uint8_t*)srcMr->getBuff() + srcOffset, " to ",
       (uint8_t*)dstMrInfo.addr + dstOffset, ", size ", size);

#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_WRITE_EXIT)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_WRITE_EXIT, uint32_t(size), 0, *NpKit::GetCpuTimestamp(), 0);
#endif
}

template <typename Adapter>
void VerbsConnection<Adapter>::updateAndSync(RegisteredMemory dst, uint64_t dstOffset, uint64_t* src,
                                             uint64_t newValue) {
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_UPDATE_AND_SYNC_ENTRY)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_UPDATE_AND_SYNC_ENTRY, 0, 0, *NpKit::GetCpuTimestamp(), 0);
#endif

  validateTransport(dst, remoteTransport());
  const auto& dstMemory = getVerbsMemory(getImpl(dst).getTransportInfo(remoteTransport()));
  if (dstMemory.isLocal()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "dst is local, which is not supported");
  }

  auto dstMrInfo = dstMemory.info();
  // assert that src is on host
  uint64_t oldValue = *src;
  *src = newValue;

  if (ibNoAtomic_) {
    // Signal forwarding: send a 0-byte RDMA WRITE_WITH_IMM with the lower 32 bits of the
    // token in imm_data. The receiver reconstructs the full 64-bit value using wrap-around
    // detection (tokens are monotonically increasing, so a decrease in the lower 32 bits
    // indicates the upper 32 bits incremented by 1).
    if (newValue <= oldValue) {
      WARN(CONN, "IBConnection signal forwarding: token is not monotonically increasing: ", oldValue, " -> ", newValue);
    } else if (newValue - oldValue >= (1ULL << 32)) {
      WARN(CONN,
           "IBConnection signal forwarding: token increment too large for 32-bit wrap-around detection: ", oldValue,
           " -> ", newValue, " (delta ", newValue - oldValue, " >= 2^32)");
    }
    unsigned int immData = static_cast<unsigned int>(newValue);
    qp_.lock()->stageSendWriteWithImm(nullptr, dstMrInfo,
                                      /*size=*/0, /*wrId=*/0,
                                      /*srcOffset=*/0, /*dstOffset=*/0,
                                      /*signaled=*/true, /*immData=*/immData);
    qp_.lock()->postSend();
    INFO(CONN, "IBConnection signal forwarding: value ", oldValue, " -> ", newValue);
  } else {
    qp_.lock()->stageSendAtomicAdd(atomicSrcMr_, dstMrInfo, /*wrId=*/0, dstOffset, newValue - oldValue,
                                   /*signaled=*/true);
    qp_.lock()->postSend();
    INFO(CONN, "IBConnection atomic write: from ", src, " to ", (uint8_t*)dstMrInfo.addr + dstOffset, ", ", oldValue,
         " -> ", newValue);
  }

#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_UPDATE_AND_SYNC_EXIT)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_UPDATE_AND_SYNC_EXIT, 0, 0, *NpKit::GetCpuTimestamp(), 0);
#endif
}

template <typename Adapter>
void VerbsConnection<Adapter>::flush(int64_t timeoutUsec) {
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_FLUSH_ENTRY)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_FLUSH_ENTRY, 0, 0, *NpKit::GetCpuTimestamp(), 0);
#endif

  // Check if the recv thread has already reported an error (e.g., QP entered error state).
  if (recvThreadError_.load(std::memory_order_acquire)) {
    THROW(CONN, Error, ErrorCode::SystemError, "IBConnection recv thread failed: ", recvThreadErrorMsg_);
  }

  Timer timer;
  while (qp_.lock()->getNumSendCqItems()) {
    int wcNum = qp_.lock()->pollSendCq();
    if (wcNum < 0) {
      THROW(NET, IbError, errno, "pollSendCq failed");
    } else if (timeoutUsec >= 0) {
      auto elapsed = timer.elapsed();
      if (elapsed > timeoutUsec) {
        THROW(CONN, Error, ErrorCode::Timeout, "pollSendCq timed out: waited for ", elapsed / 1e6,
              " seconds. Expected ", qp_.lock()->getNumSendCqItems(), " signals");
      }
    }
    for (int i = 0; i < wcNum; ++i) {
      int status = qp_.lock()->getSendWcStatus(i);
      if (status != static_cast<int>(WsStatus::Success)) {
        THROW(NET, Error, ErrorCode::SystemError, "an IB work item failed: ", qp_.lock()->getSendWcStatusString(i));
      }
    }
  }
  INFO(CONN, "IBConnection flushing connection");

#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_FLUSH_EXIT)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_FLUSH_EXIT, 0, 0, *NpKit::GetCpuTimestamp(), 0);
#endif
}

template <typename Adapter>
void VerbsConnection<Adapter>::accumulate(RegisteredMemory dst, uint64_t dstOffset, int64_t value) {
  validateTransport(dst, remoteTransport());
  validateAccumulateBounds(dst, dstOffset);
  const auto& dstMemory = getVerbsMemory(getImpl(dst).getTransportInfo(remoteTransport()));
  if (dstMemory.isLocal()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "dst is local, which is not supported");
  }
  auto dstMrInfo = dstMemory.info();
  validateAccumulateAlignment(static_cast<uintptr_t>(dstMrInfo.addr), dstOffset);

  if (ibNoAtomic_) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "accumulate is not supported in ", Adapter::name, " no-atomic mode");
  }

  qp_.lock()->stageSendAtomicAdd(atomicSrcMr_, dstMrInfo, /*wrId=*/0, dstOffset, static_cast<uint64_t>(value),
                                 /*signaled=*/true);
  qp_.lock()->postSend();
  INFO(CONN, "IBConnection accumulate: dst ", (uint8_t*)dstMrInfo.addr + dstOffset, ", value ", value);
}

template <typename Adapter>
void VerbsConnection<Adapter>::requestFlush() {
  // No-op: IB sends were already posted by prior conn.write() calls in handleTrigger.
  // progressFlush() drives completion by polling the send CQ.
}

template <typename Adapter>
bool VerbsConnection<Adapter>::progressFlush() {
  if (recvThreadError_.load(std::memory_order_acquire)) {
    THROW(CONN, Error, ErrorCode::SystemError, "IBConnection recv thread failed: ", recvThreadErrorMsg_);
  }

  auto qp = qp_.lock();
  if (!qp || qp->getNumSendCqItems() == 0) {
    return true;  // QP expired or CQ already drained.
  }

  int wcNum = qp->pollSendCq();
  if (wcNum < 0) {
    THROW(NET, IbError, errno, "pollSendCq failed in progressFlush");
  }
  for (int i = 0; i < wcNum; ++i) {
    int status = qp->getSendWcStatus(i);
    if (status != static_cast<int>(WsStatus::Success)) {
      THROW(NET, Error, ErrorCode::SystemError,
            "an IB work item failed in progressFlush: ", qp->getSendWcStatusString(i));
    }
  }
  return qp->getNumSendCqItems() == 0;
}

template class VerbsEndpoint<IbAdapter>;
template class VerbsEndpoint<MrcAdapter>;
template class VerbsProvider<IbAdapter>;
template class VerbsProvider<MrcAdapter>;

}  // namespace mscclpp
