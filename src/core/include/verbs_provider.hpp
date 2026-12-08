// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_VERBS_PROVIDER_HPP_
#define MSCCLPP_VERBS_PROVIDER_HPP_

#include "rdma_provider.hpp"
#include "verbs.hpp"

namespace mscclpp {

struct TransportInfo;
class GpuNetIoQp;

// Registration and imported MR metadata are identical for native IB and MRC.
class VerbsMemory final : public RdmaMemory {
 public:
  VerbsMemory(std::shared_ptr<RdmaProvider> provider, std::unique_ptr<const VerbsMr> mr);
  explicit VerbsMemory(const VerbsMrInfo& info);
  bool isLocal() const override { return mr_ != nullptr; }
  void serialize(std::vector<char>& data) const override;
  const VerbsMr* mr() const { return mr_.get(); }
  const VerbsMrInfo& info() const { return info_; }

 private:
  std::unique_ptr<const VerbsMr> mr_;
  VerbsMrInfo info_;
};
using IbMemory = VerbsMemory;

template <typename Adapter>
class VerbsEndpoint final : public RdmaEndpoint {
 public:
  VerbsEndpoint(std::shared_ptr<RdmaProvider> provider, VerbsCtx<Adapter>& context, EndpointConfig& config);
  VerbsEndpoint(const VerbsQpInfo& info, bool noAtomic);
  bool isLocal() const override { return qp_ != nullptr || gpuNetIoQp_ != nullptr; }
  void serialize(std::vector<char>& data) const override;
  std::shared_ptr<BaseConnection> createConnection(std::shared_ptr<Context> context, const Endpoint& local,
                                                   const Endpoint& remote) const override;
  const std::shared_ptr<VerbsQp<Adapter>>& qp() const { return qp_; }
  const std::shared_ptr<GpuNetIoQp>& gpuNetIoQp() const { return gpuNetIoQp_; }
  const VerbsQpInfo& info() const { return info_; }
  bool noAtomic() const { return noAtomic_; }
  const VerbsCtx<Adapter>& context() const { return *context_; }

 private:
  VerbsCtx<Adapter>* context_ = nullptr;
  std::shared_ptr<VerbsQp<Adapter>> qp_;
  std::shared_ptr<GpuNetIoQp> gpuNetIoQp_;
  VerbsQpInfo info_;
  bool noAtomic_;
};

template <typename Adapter>
class VerbsProvider final : public RdmaProvider {
 public:
  explicit VerbsProvider(Transport transport);
  std::shared_ptr<RdmaEndpoint> createEndpoint(EndpointConfig& config) override;
  std::shared_ptr<RdmaMemory> registerMemory(void* data, size_t size) override;

 private:
  VerbsCtx<Adapter> context_;
};

using IbEndpoint = VerbsEndpoint<IbAdapter>;
using MrcEndpoint = VerbsEndpoint<MrcAdapter>;
using IbProvider = VerbsProvider<IbAdapter>;
using MrcProvider = VerbsProvider<MrcAdapter>;

const IbEndpoint& getIbEndpoint(const RdmaEndpoint& endpoint);
const VerbsMemory& getIbMemory(const TransportInfo& info);

std::vector<char>::const_iterator deserializeVerbsEndpoint(const std::vector<char>::const_iterator& pos,
                                                           std::shared_ptr<RdmaEndpoint>& endpoint);
std::vector<char>::const_iterator deserializeVerbsMemory(const std::vector<char>::const_iterator& pos,
                                                         std::shared_ptr<RdmaMemory>& memory);

}  // namespace mscclpp

#endif  // MSCCLPP_VERBS_PROVIDER_HPP_
