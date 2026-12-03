// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <atomic>
#include <chrono>
#include <memory>
#include <mscclpp/core.hpp>
#include <mscclpp/errors.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/port_channel.hpp>
#include <thread>
#include <type_traits>
#include <vector>

#include "../framework.hpp"
#include "connection.hpp"
#include "ib.hpp"

namespace {
template <class Func>
bool rejectsInvalidUsage(Func&& func) {
  try {
    func();
  } catch (const mscclpp::Error& error) {
    return error.getErrorCode() == mscclpp::ErrorCode::InvalidUsage;
  }
  return false;
}
}  // namespace

TEST(ProxyServiceTest, UnassignedChannels) {
  using Backend = mscclpp::PortChannelBackend;
  mscclpp::BasePortChannel hostBase;
  mscclpp::BasePortChannel deviceBase;
  mscclpp::PortChannel host;
  mscclpp::PortChannel device;
  auto hostCopy = host;
  auto deviceCopy = device;
  EXPECT_TRUE(rejectsInvalidUsage([&] { hostBase.deviceHandle<Backend::Host>(); }));
  EXPECT_TRUE(rejectsInvalidUsage([&] { deviceBase.deviceHandle<Backend::Device>(); }));
  EXPECT_TRUE(rejectsInvalidUsage([&] { hostCopy.deviceHandle<Backend::Host>(); }));
  EXPECT_TRUE(rejectsInvalidUsage([&] { deviceCopy.deviceHandle<Backend::Device>(); }));
  EXPECT_TRUE(rejectsInvalidUsage(
      [&] { mscclpp::BasePortChannel invalid(0, std::shared_ptr<mscclpp::Host2DeviceSemaphore>{}, nullptr); }));
  EXPECT_TRUE(rejectsInvalidUsage(
      [&] { mscclpp::BasePortChannel invalid(std::shared_ptr<mscclpp::PortDevice2DeviceSemaphore>{}); }));
}

TEST(ProxyServiceTest, PlainHandleDefaults) {
  using Host = mscclpp::PortChannelDeviceHandle<>;
  using Device = mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Device>;
  static_assert(std::is_trivially_copyable_v<Host> && std::is_trivially_copyable_v<Device>);
  Host host;
  Device device;
  EXPECT_EQ(host.semaphoreId_, 0u);
  EXPECT_EQ(host.src_, 0u);
  EXPECT_EQ(host.dst_, 0u);
  EXPECT_TRUE(host.fifo_.head == nullptr && host.flushDonePos_ == nullptr);
  EXPECT_TRUE(device.device_.qp == nullptr);
  EXPECT_EQ(device.srcMemory_.addr, uint64_t{0});
  EXPECT_EQ(device.dstMemory_.addr, uint64_t{0});
  // Public writable fields remain usable, including registry ID0.
  host.src_ = 0;
  host.dst_ = 0;
  auto copy = host;
  EXPECT_EQ(copy.src_, 0u);
}

__global__ void kernelProxyServiceTransfer(mscclpp::PortChannelDeviceHandle<> channel, size_t bytes) {
  channel.putWithSignalAndFlush(0, 0, bytes);
  channel.wait();
}

namespace {

class PendingFlushConnection final : public mscclpp::BaseConnection {
 public:
  using BaseConnection::BaseConnection;
  mscclpp::Transport transport() const override { return localEndpoint_.transport(); }
  mscclpp::Transport remoteTransport() const override { return transport(); }
  void write(mscclpp::RegisteredMemory, uint64_t, mscclpp::RegisteredMemory, uint64_t, uint64_t) override {}
  void updateAndSync(mscclpp::RegisteredMemory, uint64_t, uint64_t*, uint64_t) override {}
  void accumulate(mscclpp::RegisteredMemory, uint64_t, int64_t) override {}
  void flush(int64_t) override {
    if (failNextDrain.exchange(false)) throw mscclpp::Error("Flush is pending", mscclpp::ErrorCode::Timeout);
  }
  void requestFlush() override {}
  bool progressFlush() override {
    polled.store(true);
    if (failProgress) throw mscclpp::Error("Test progress failure", mscclpp::ErrorCode::Timeout);
    return false;
  }
  std::atomic<bool> polled{false};
  std::atomic<bool> failNextDrain{false};
  bool failProgress = false;
};

struct FlushObservation {
  uint64_t fifoPos;
  uint64_t donePos;
  mscclpp::detail::ProxyWait flush;
  mscclpp::detail::ProxyWait slot;
};

__global__ void enqueueProxyFlush(mscclpp::BasePortChannelDeviceHandle<> channel, FlushObservation* observation) {
  // Enqueue without waiting: a correctly uncompleted flush must not leave the test kernel spinning.
  observation->fifoPos = channel.fifo_.push({mscclpp::TriggerFlush, 0, 0, 0, 0, 0, channel.semaphoreId_});
}

__global__ void sampleProxyFlush(mscclpp::BasePortChannelDeviceHandle<> channel, FlushObservation* observation,
                                 uint64_t slotPos) {
  observation->flush = channel.fifo_.progress(channel.flushDonePos_, observation->fifoPos, observation->donePos);
  uint64_t tail;
  observation->slot = channel.fifo_.progress(channel.fifo_.tail, slotPos, tail);
}

__global__ void enqueueAroundHole(mscclpp::BasePortChannelDeviceHandle<> channel) {
  mscclpp::atomicFetchAdd<uint64_t, mscclpp::scopeDevice>(channel.fifo_.head, 1, mscclpp::memoryOrderRelaxed);
  channel.fifo_.push({mscclpp::TriggerFlush, 0, 0, 0, 0, 0, channel.semaphoreId_});
}

struct TestConnection {
  TestConnection() {
    auto context = mscclpp::Context::create();
    auto endpoint = context->createEndpoint({mscclpp::Transport::CudaIpc, {mscclpp::DeviceType::GPU, 0}});
    pending = std::make_shared<PendingFlushConnection>(context, endpoint);
    mscclpp::BaseConnection::getImpl(connection) = pending;
  }
  mscclpp::Connection connection;
  std::shared_ptr<PendingFlushConnection> pending;
};

template <typename Func>
bool throwsTimeout(Func fn) {
  try {
    fn();
  } catch (const mscclpp::Error& e) {
    return e.getErrorCode() == mscclpp::ErrorCode::Timeout;
  }
  return false;
}

}  // namespace

TEST(ProxyServiceTest, ShutdownDoesNotCompletePendingFlush) {
  MSCCLPP_CUDATHROW(cudaSetDevice(0));
  TestConnection test;
  mscclpp::SemaphoreStub stub(test.connection);
  mscclpp::ProxyService service;
  auto id = service.addSemaphore(mscclpp::Semaphore(stub, stub));
  auto channel = service.basePortChannel(id);
  auto handle = channel.deviceHandle<mscclpp::PortChannelBackend::Host>();
  auto observed = mscclpp::detail::gpuCallocShared<FlushObservation>();
  service.startProxy(true);
  enqueueProxyFlush<<<1, 1>>>(handle, observed.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());

  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!test.pending->polled.load() && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
  ASSERT_TRUE(test.pending->polled.load());
  ASSERT_EQ(mscclpp::atomicLoad(handle.flushDonePos_, mscclpp::memoryOrderAcquire), uint64_t{0});
  // No work was submitted; reporting the failed flush must not require a DMA drain at destruction.
  test.pending->failNextDrain.store(true);
  EXPECT_TRUE(throwsTimeout([&] { service.stopProxy(); }));
  EXPECT_TRUE(throwsTimeout([&] { service.stopProxy(); }));
  EXPECT_TRUE(throwsTimeout([&] { service.startProxy(true); }));

  sampleProxyFlush<<<1, 1>>>(handle, observed.get(), 1);
  MSCCLPP_CUDATHROW(cudaGetLastError());
  FlushObservation result;
  MSCCLPP_CUDATHROW(cudaMemcpy(&result, observed.get(), sizeof(result), cudaMemcpyDeviceToHost));
  EXPECT_LE(result.donePos, result.fifoPos);
  EXPECT_TRUE(result.flush == mscclpp::detail::ProxyWait::Failed);
  EXPECT_TRUE(result.slot == mscclpp::detail::ProxyWait::Failed);
}

TEST(ProxyServiceTest, DrainsCommittedWorkBeyondReservationHole) {
  MSCCLPP_CUDATHROW(cudaSetDevice(0));
  TestConnection test;
  mscclpp::SemaphoreStub stub(test.connection);
  mscclpp::Semaphore semaphore(stub, stub);
  mscclpp::ProxyService service(2);
  auto channel = service.basePortChannel(service.addSemaphore(semaphore));
  auto handle = channel.deviceHandle<mscclpp::PortChannelBackend::Host>();
  service.startProxy(true);
  enqueueAroundHole<<<1, 1>>>(handle);
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());

  bool closing = false;
  std::thread producer([&] {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline) {
      if (mscclpp::atomicLoad(handle.fifo_.state, mscclpp::memoryOrderAcquire) ==
          static_cast<uint32_t>(mscclpp::detail::ProxyState::Closing)) {
        closing = true;
        break;
      }
      std::this_thread::yield();
    }
    // Finish the reserved first slot; the actual GPU submission in the second must not be lost.
    mscclpp::ProxyTrigger trigger{};
    trigger.fields.type = mscclpp::TriggerFlush;
    trigger.fields.reserved = 1;
    mscclpp::atomicStore(&handle.fifo_.triggers[0].snd, trigger.snd, mscclpp::memoryOrderRelease);
  });
  try {
    service.stopProxy();
  } catch (...) {
    producer.join();
    throw;
  }
  producer.join();
  EXPECT_TRUE(closing);
  EXPECT_EQ(mscclpp::atomicLoad(handle.flushDonePos_, mscclpp::memoryOrderAcquire), uint64_t{2});
  mscclpp::ProxyService next;
  auto nextChannel = next.basePortChannel(next.addSemaphore(semaphore));
  EXPECT_EQ(mscclpp::atomicLoad(nextChannel.deviceHandle<mscclpp::PortChannelBackend::Host>().flushDonePos_,
                                mscclpp::memoryOrderAcquire),
            uint64_t{0});
}

TEST(ProxyServiceTest, ReportsWorkerInitializationFailure) {
  mscclpp::Proxy proxy([](mscclpp::ProxyTrigger) { return mscclpp::ProxyHandlerResult::Continue; },
                       [] { throw mscclpp::Error("Test initialization failure", mscclpp::ErrorCode::Timeout); });
  EXPECT_TRUE(throwsTimeout([&] { proxy.start(true); }));
  EXPECT_TRUE(throwsTimeout([&] { proxy.stop(); }));
}

TEST(ProxyServiceTest, FullFifoDoesNotAcknowledgeASlotOnFailure) {
  MSCCLPP_CUDATHROW(cudaSetDevice(0));
  TestConnection test;
  mscclpp::SemaphoreStub stub(test.connection);
  mscclpp::ProxyService service(2);
  auto channel = service.basePortChannel(service.addSemaphore(mscclpp::Semaphore(stub, stub)));
  auto handle = channel.deviceHandle<mscclpp::PortChannelBackend::Host>();
  auto observed = mscclpp::detail::gpuCallocShared<FlushObservation>();
  service.startProxy(true);
  enqueueAroundHole<<<1, 1>>>(handle);
  MSCCLPP_CUDATHROW(cudaGetLastError());
  // Both positions are reserved. The next producer needs slot 0 to be popped.
  // Sample its actual wait predicate; don't trap the GPU in the test.
  auto slotState = [&] {
    sampleProxyFlush<<<1, 1>>>(handle, observed.get(), 0);
    MSCCLPP_CUDATHROW(cudaGetLastError());
    FlushObservation result;
    MSCCLPP_CUDATHROW(cudaMemcpy(&result, observed.get(), sizeof(result), cudaMemcpyDeviceToHost));
    return result.slot;
  };
  EXPECT_TRUE(slotState() == mscclpp::detail::ProxyWait::Pending);
  EXPECT_TRUE(throwsTimeout([&] { service.stopProxy(); }));
  EXPECT_TRUE(slotState() == mscclpp::detail::ProxyWait::Failed);
  EXPECT_EQ(mscclpp::atomicLoad(handle.fifo_.tail, mscclpp::memoryOrderAcquire), uint64_t{0});
}

TEST(ProxyServiceTest, ProgressFailureReachesGpuBeforeStop) {
  MSCCLPP_CUDATHROW(cudaSetDevice(0));
  TestConnection test;
  test.pending->failProgress = true;
  mscclpp::SemaphoreStub stub(test.connection);
  mscclpp::ProxyService service;
  auto channel = service.basePortChannel(service.addSemaphore(mscclpp::Semaphore(stub, stub)));
  auto handle = channel.deviceHandle<mscclpp::PortChannelBackend::Host>();
  auto observed = mscclpp::detail::gpuCallocShared<FlushObservation>();
  service.startProxy();
  enqueueProxyFlush<<<1, 1>>>(handle, observed.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  auto failed = static_cast<uint32_t>(mscclpp::detail::ProxyState::Failed);
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (mscclpp::atomicLoad(handle.fifo_.state, mscclpp::memoryOrderAcquire) != failed &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  sampleProxyFlush<<<1, 1>>>(handle, observed.get(), 1);
  MSCCLPP_CUDATHROW(cudaGetLastError());
  FlushObservation result;
  MSCCLPP_CUDATHROW(cudaMemcpy(&result, observed.get(), sizeof(result), cudaMemcpyDeviceToHost));
  EXPECT_TRUE(result.flush == mscclpp::detail::ProxyWait::Failed);
  EXPECT_LE(result.donePos, result.fifoPos);
  EXPECT_TRUE(throwsTimeout([&] { service.stopProxy(); }));
}

TEST(ProxyServiceTest, Lifecycle) {
  MSCCLPP_CUDATHROW(cudaSetDevice(0));
  auto bootstrap = std::make_shared<mscclpp::TcpBootstrap>(0, 1);
  bootstrap->initialize(mscclpp::TcpBootstrap::createUniqueId());
  mscclpp::Communicator communicator(bootstrap);
  auto connection = communicator.connect(mscclpp::Transport::CudaIpc, 0).get();
  constexpr size_t count = 1024;
  constexpr size_t bytes = count * sizeof(int);
  auto src = mscclpp::GpuBuffer(bytes).memory();
  auto dst = mscclpp::GpuBuffer(bytes).memory();
  auto srcMemory = communicator.registerMemory(src.get(), bytes, mscclpp::Transport::CudaIpc);
  auto dstMemory = communicator.registerMemory(dst.get(), bytes, mscclpp::Transport::CudaIpc);
  std::vector<int> expected(count, 777);
  std::vector<int> actual(count);
  MSCCLPP_CUDATHROW(cudaMemcpy(src.get(), expected.data(), bytes, cudaMemcpyHostToDevice));

  {
    mscclpp::ProxyService service;
    service.stopProxy();
    service.stopProxy();
  }

  for (int iteration = 0; iteration < 12; ++iteration) {
    auto service = std::make_unique<mscclpp::ProxyService>();
    auto srcId = service->addMemory(srcMemory);
    auto dstId = service->addMemory(dstMemory);
    auto semaphoreId = service->buildAndAddSemaphore(communicator, connection);
    auto channel = std::make_unique<mscclpp::PortChannel>(service->portChannel(semaphoreId, dstId, srcId));
    const auto zero = service->portChannel(semaphoreId, 0, 0).deviceHandle<mscclpp::PortChannelBackend::Host>();
    EXPECT_EQ(zero.src_, 0u);
    EXPECT_EQ(zero.dst_, 0u);
    EXPECT_TRUE(rejectsInvalidUsage(
        [&] { mscclpp::BasePortChannel invalid(semaphoreId, service->semaphore(semaphoreId), nullptr); }));
    for (int run = 0; run < 2; ++run) {
      MSCCLPP_CUDATHROW(cudaMemset(dst.get(), 0, bytes));
      service->startProxy(true);
      kernelProxyServiceTransfer<<<1, 1>>>(channel->deviceHandle<mscclpp::PortChannelBackend::Host>(), bytes);
      MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
      MSCCLPP_CUDATHROW(cudaMemcpy(actual.data(), dst.get(), bytes, cudaMemcpyDeviceToHost));
      EXPECT_TRUE(actual == expected);
      if (run == 0) {
        service->stopProxy();
        service->stopProxy();
      }
    }
    if (iteration % 3 == 0) {
      service->stopProxy();
      service->stopProxy();
      service.reset();
    } else if (iteration % 3 == 1) {
      channel.reset();
      service.reset();
    } else {
      // Retain the channel while destroying the service through its virtual base.
      std::unique_ptr<mscclpp::BaseProxyService> base = std::move(service);
      base.reset();
      // Give stale callbacks time to execute under host memory sanitizers.
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      channel.reset();
    }
  }
}

namespace {

__global__ void enqueueIbWrites(mscclpp::PortChannelDeviceHandle<> channel, size_t bytesPerWrite, int writes,
                                bool flush, FlushObservation* observation) {
  for (int i = 0; i < writes; ++i) {
    const auto offset = i * bytesPerWrite;
    observation->fifoPos = channel.fifo_.push(
        {mscclpp::TriggerPut, channel.dst_, offset, channel.src_, offset, bytesPerWrite, channel.semaphoreId_});
  }
  if (flush) {
    observation->fifoPos = channel.fifo_.push({mscclpp::TriggerFlush, 0, 0, 0, 0, 0, channel.semaphoreId_});
  }
}

}  // namespace

class ProxyServiceIbTest : public mscclpp::test::TestCase {
 protected:
  static constexpr int Writes = 8;
  static constexpr size_t BytesPerWrite = 256 * 1024;
  static constexpr size_t Elements = Writes * BytesPerWrite / sizeof(int);
  std::shared_ptr<mscclpp::Context> context;
  mscclpp::Endpoint senderEndpoint, receiverEndpoint;
  mscclpp::Connection sender, receiver;
  std::shared_ptr<int> src, dst;
  mscclpp::RegisteredMemory srcMemory, dstMemory;
  std::shared_ptr<mscclpp::Host2DeviceSemaphore> semaphore;
  std::vector<int> expected;

  void SetUp() override {
    using namespace mscclpp;
    if (getIBDeviceCount() == 0) SKIP_TEST() << "Requires an IB device";
    {
      IbCtx ibContext(getIBDeviceName(Transport::RDMA0));
      if (!ibContext.supportsRdmaAtomics()) SKIP_TEST() << "Requires IB host mode with RDMA atomics";
    }
    MSCCLPP_CUDATHROW(cudaSetDevice(0));
    context = Context::create();
    EndpointConfig config(Transport::RDMA0, Device(DeviceType::GPU, 0), /*maxWriteQueueSize=*/64);
    config.ib.mode = EndpointConfig::Ib::Mode::Host;
    config.ib.gidIndex = 0;
    senderEndpoint = context->createEndpoint(config);
    receiverEndpoint = context->createEndpoint(config);
    sender = context->connect(senderEndpoint, Endpoint::deserialize(receiverEndpoint.serialize()));
    receiver = context->connect(receiverEndpoint, Endpoint::deserialize(senderEndpoint.serialize()));
    src = GpuBuffer<int>(Elements).memory();
    dst = GpuBuffer<int>(Elements).memory();
    srcMemory = context->registerMemory(src.get(), Elements * sizeof(int), Transport::RDMA0);
    dstMemory = context->registerMemory(dst.get(), Elements * sizeof(int), Transport::RDMA0);
    SemaphoreStub local(sender), remote(receiver);
    semaphore = std::make_shared<Host2DeviceSemaphore>(Semaphore(local, remote));
    expected.resize(Elements);
  }

  mscclpp::PortChannelDeviceHandle<> channel(mscclpp::ProxyService& service) {
    auto id = service.addSemaphore(semaphore);
    auto dstId = service.addMemory(mscclpp::RegisteredMemory::deserialize(dstMemory.serialize()));
    auto srcId = service.addMemory(srcMemory);
    return service.portChannel(id, dstId, srcId).deviceHandle<mscclpp::PortChannelBackend::Host>();
  }

  void prepare(int salt) {
    for (size_t i = 0; i < Elements; ++i) expected[i] = static_cast<int>(i) ^ salt;
    MSCCLPP_CUDATHROW(cudaMemcpy(src.get(), expected.data(), Elements * sizeof(int), cudaMemcpyHostToDevice));
    MSCCLPP_CUDATHROW(cudaMemset(dst.get(), 0, Elements * sizeof(int)));
  }

  void checkTransfer() {
    // Reusing the source is legal only after stop/flush has drained the real DMA.
    MSCCLPP_CUDATHROW(cudaMemset(src.get(), 0xcc, Elements * sizeof(int)));
    std::vector<int> actual(Elements);
    MSCCLPP_CUDATHROW(cudaMemcpy(actual.data(), dst.get(), Elements * sizeof(int), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(actual == expected);
  }
};

TEST(ProxyServiceIbTest, ShutdownDrainsWritesWithoutFlush) {
  mscclpp::ProxyService service;
  auto handle = channel(service);
  auto observed = mscclpp::detail::gpuCallocHostShared<FlushObservation>();
  for (int run = 0; run < 2; ++run) {
    prepare(101 + run);
    service.startProxy(true);
    enqueueIbWrites<<<1, 1>>>(handle, BytesPerWrite, Writes, false, observed.get());
    MSCCLPP_CUDATHROW(cudaGetLastError());
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    service.stopProxy();
    service.stopProxy();
    EXPECT_EQ(mscclpp::atomicLoad(handle.fifo_.tail, mscclpp::memoryOrderAcquire), observed->fifoPos + 1);
    EXPECT_EQ(mscclpp::atomicLoad(handle.flushDonePos_, mscclpp::memoryOrderAcquire), uint64_t{0});
    checkTransfer();
  }
}

TEST(ProxyServiceIbTest, CompletionIsScopedToEachProxy) {
  mscclpp::ProxyService first, second;
  auto firstHandle = channel(first);
  auto secondHandle = channel(second);
  ASSERT_NE(firstHandle.flushDonePos_, secondHandle.flushDonePos_);
  auto observed = mscclpp::detail::gpuCallocHostShared<FlushObservation>();
  // Only one proxy drives the shared connection at a time; the QP is not a concurrent-poster API.
  for (auto* service : {&first, &second}) {
    auto handle = service == &first ? firstHandle : secondHandle;
    prepare(service == &first ? 303 : 404);
    service->startProxy(true);
    enqueueIbWrites<<<1, 1>>>(handle, BytesPerWrite, Writes, true, observed.get());
    MSCCLPP_CUDATHROW(cudaGetLastError());
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (mscclpp::atomicLoad(handle.flushDonePos_, mscclpp::memoryOrderAcquire) <= observed->fifoPos &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    EXPECT_EQ(mscclpp::atomicLoad(handle.flushDonePos_, mscclpp::memoryOrderAcquire), observed->fifoPos + 1);
    service->stopProxy();
    sampleProxyFlush<<<1, 1>>>(handle, observed.get(), observed->fifoPos);
    MSCCLPP_CUDATHROW(cudaGetLastError());
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    EXPECT_TRUE(observed->flush == mscclpp::detail::ProxyWait::Ready);
    if (service == &first) {
      EXPECT_EQ(mscclpp::atomicLoad(secondHandle.flushDonePos_, mscclpp::memoryOrderAcquire), uint64_t{0});
    }
    checkTransfer();
  }
}
