// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

#include <mscclpp/core.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/numa.hpp>
#include <mscclpp/proxy.hpp>
#include <mscclpp/utils.hpp>

#include "api.h"
#include "atomic.hpp"
#include "logger.hpp"
#include "proxy_impl.hpp"

namespace mscclpp {

constexpr int ProxyStopCheckPeriod = 1000;
constexpr int ProxyStartWarnPeriod = 1000;

MSCCLPP_API_CPP Proxy::Proxy(ProxyHandler handler, std::function<void()> threadInit, int fifoSize) {
  pimpl_ = std::make_unique<Impl>(handler, threadInit, fifoSize);
}

MSCCLPP_API_CPP Proxy::Proxy(ProxyHandler handler, int fifoSize) {
  int cudaDevice;
  MSCCLPP_CUDATHROW(cudaGetDevice(&cudaDevice));
  int deviceNumaNode = getDeviceNumaNode(cudaDevice);
  auto initFunc = [cudaDevice, deviceNumaNode]() {
    MSCCLPP_CUDATHROW(cudaSetDevice(cudaDevice));
    if (deviceNumaNode >= 0) {
      numaBind(deviceNumaNode);
    }
  };
  pimpl_ = std::make_unique<Impl>(handler, initFunc, fifoSize);
}

MSCCLPP_API_CPP Proxy::~Proxy() {
  if (pimpl_) pimpl_->join();
}

uint64_t* Proxy::Impl::flushDone(const std::shared_ptr<BaseConnection>& conn) {
  // FIFO positions from different proxies are not comparable, even on the same connection.
  std::lock_guard<std::mutex> lock(positionsMutex);
  auto& position = flushPositions[conn];
  if (!position) position = detail::gpuCallocHostShared<uint64_t>();
  return position.get();
}

void Proxy::Impl::setState(detail::ProxyState state) {
  if (auto* word = fifo->deviceHandle().state) atomicStore(word, static_cast<uint32_t>(state), memoryOrderRelease);
}

void Proxy::Impl::run() {
  threadInit();
  auto mode = cudaStreamCaptureModeRelaxed;
  MSCCLPP_CUDATHROW(cudaThreadExchangeStreamCaptureMode(&mode));
  threadStarted.store(true, std::memory_order_release);

  ProxyTrigger trigger;
  auto dispatch = [&] {
    auto result = handler(trigger);
    fifo->pop();
    return result;
  };
  int runCnt = 0;
  for (;;) {
    if (runCnt-- == 0) {
      if (!running.load(std::memory_order_acquire)) break;
      runCnt = ProxyStopCheckPeriod;
    }
    if (progressHandler) progressHandler();
    if (fifo->poll(trigger) && dispatch() == ProxyHandlerResult::Stop) break;
  }
  if (!drainHandler) return;

  setState(detail::ProxyState::Closing);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  const auto end = fifo->committedEnd();
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (fifo->tail() < end) {
    if (fifo->poll(trigger)) {
      dispatch();
    } else if (std::chrono::steady_clock::now() >= deadline) {
      throw Error("Proxy stopped with an uncommitted FIFO slot ahead of queued work", ErrorCode::Timeout);
    }
    if (progressHandler) progressHandler();
  }
  drainHandler();
  setState(detail::ProxyState::Stopped);
}

MSCCLPP_API_CPP void Proxy::start(bool blocking) {
  if (pimpl_->service.joinable()) throw Error("Proxy is already started", ErrorCode::InvalidUsage);
  if (pimpl_->failure) std::rethrow_exception(pimpl_->failure);
  try {
    if (pimpl_->drainHandler) {
      if (pimpl_->fifo->committedEnd() != pimpl_->fifo->tail()) {
        throw Error("Cannot restart a proxy with work submitted during shutdown", ErrorCode::Aborted);
      }
      pimpl_->setState(detail::ProxyState::Open);
    }
    pimpl_->running.store(true, std::memory_order_release);
    pimpl_->service = std::thread([this] {
      try {
        pimpl_->run();
      } catch (...) {
        pimpl_->failure = std::current_exception();
        pimpl_->setState(detail::ProxyState::Failed);
        pimpl_->initFailed.store(!pimpl_->threadStarted.load(), std::memory_order_release);
      }
    });
  } catch (...) {
    pimpl_->failure = std::current_exception();
    pimpl_->setState(detail::ProxyState::Failed);
    throw;
  }

  if (blocking) {
    int count = ProxyStartWarnPeriod;
    while (!pimpl_->threadStarted.load(std::memory_order_acquire)) {
      if (pimpl_->initFailed.load(std::memory_order_acquire)) stop();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      count--;
      if (count == 0) {
        count = ProxyStartWarnPeriod;
        WARN(CONN, "Proxy thread startup taking longer than expected.");
      }
    }
  }
}

void Proxy::Impl::join() {
  running.store(false, std::memory_order_release);
  if (service.joinable()) service.join();
  threadStarted.store(false, std::memory_order_release);
}

MSCCLPP_API_CPP void Proxy::stop() {
  pimpl_->join();
  if (pimpl_->failure) std::rethrow_exception(pimpl_->failure);
}

MSCCLPP_API_CPP std::shared_ptr<Fifo> Proxy::fifo() { return pimpl_->fifo; }

}  // namespace mscclpp
