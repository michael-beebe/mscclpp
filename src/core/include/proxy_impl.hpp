// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

#ifndef MSCCLPP_PROXY_IMPL_HPP_
#define MSCCLPP_PROXY_IMPL_HPP_

#include <atomic>
#include <exception>
#include <functional>
#include <memory>
#include <mscclpp/fifo.hpp>
#include <mscclpp/proxy.hpp>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace mscclpp {

class BaseConnection;

struct Proxy::Impl {
  ProxyHandler handler;
  std::function<void()> threadInit;
  std::function<void()> progressHandler;
  std::function<void()> drainHandler;
  std::shared_ptr<Fifo> fifo;
  std::atomic_bool threadStarted;
  std::thread service;
  std::atomic_bool running;
  std::exception_ptr failure;
  std::atomic_bool initFailed{false};
  std::mutex positionsMutex;
  std::unordered_map<std::shared_ptr<BaseConnection>, std::shared_ptr<uint64_t>> flushPositions;

  Impl(ProxyHandler handler, std::function<void()> threadInit, int fifoSize)
      : handler(handler),
        threadInit(threadInit),
        fifo(std::make_shared<Fifo>(fifoSize)),
        threadStarted(false),
        running(false) {}

  void manageAdmission() { fifo->manageAdmission(); }
  uint64_t* flushDone(const std::shared_ptr<BaseConnection>& conn);
  void setState(detail::ProxyState state);
  void run();
  void join();
};

}  // namespace mscclpp

#endif  // MSCCLPP_PROXY_IMPL_HPP_
