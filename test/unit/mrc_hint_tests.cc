// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <array>
#include <cstring>
#include <limits>
#include <mscclpp/errors.hpp>
#include <mscclpp/utils.hpp>

#include "../framework.hpp"
#include "verbs.hpp"

namespace {

bool invalidRate(int64_t init, int64_t min, int64_t max, int qps = 1) {
  try {
    mscclpp::MrcAdapter::makeCcHint({true, init, min, max}, qps);
  } catch (const mscclpp::Error& error) {
    return error.getErrorCode() == mscclpp::ErrorCode::InvalidUsage;
  }
  return false;
}

struct HintProtocol {
  struct Hint {
    int refs = 0;
  };
  struct Qp {
    Hint* hint = nullptr;
  };
  static inline bool failQp = false;
  static inline bool failHint = false;
  static inline std::string events;
  static int destroyQp(Qp* qp) {
    events += 'Q';
    if (failQp) return 5;
    if (qp->hint) --qp->hint->refs;
    return 0;
  }
  static int destroyHint(Hint* hint) {
    EXPECT_EQ(hint->refs, 0);
    events += 'H';
    return failHint ? 5 : 0;
  }
};

}  // namespace

TEST(MrcHintTest, ZeroRatesPreserveProviderDefaults) {
  std::array<unsigned char, 16> zero{};
  for (int qps : {1, 2, 3, 8}) {
    auto hint = mscclpp::MrcAdapter::makeCcHint({}, qps);
    EXPECT_EQ(std::memcmp(&hint, zero.data(), zero.size()), 0);
  }
  auto truncated = mscclpp::MrcAdapter::makeCcHint({true, 0, 1, 0}, 8);
  EXPECT_EQ(std::memcmp(&truncated, zero.data(), zero.size()), 0);
}

TEST(MrcHintTest, VersionOneAbiAndMinimumDivision) {
  constexpr int64_t max = std::numeric_limits<uint32_t>::max();
  for (int qps : {1, 2, 3, 8}) {
    for (auto rates : {std::array<int64_t, 3>{1048576, 65536, 1048576},
                       {100, 0, 0},
                       {0, 65536, 0},
                       {0, 0, 1048576},
                       {max, max * qps, max}}) {
      auto hint = mscclpp::MrcAdapter::makeCcHint({true, rates[0], rates[1], rates[2]}, qps);
      std::array<unsigned char, 16> expected{};
      expected[0] = 1;
      std::array<uint32_t, 3> encoded{static_cast<uint32_t>(rates[0]), static_cast<uint32_t>(rates[1] / qps),
                                      static_cast<uint32_t>(rates[2])};
      std::memcpy(expected.data() + 4, encoded.data(), sizeof(encoded));
      EXPECT_EQ(std::memcmp(&hint, expected.data(), expected.size()), 0);
    }
  }
}

TEST(MrcHintTest, InvalidRatesAreRejected) {
  constexpr int64_t overflow = int64_t{std::numeric_limits<uint32_t>::max()} + 1;
  for (auto bad : {std::array<int64_t, 3>{-1, 0, 0},
                   {0, -1, 0},
                   {0, 0, -1},
                   {overflow, 0, 0},
                   {0, overflow, 0},
                   {0, 0, overflow}}) {
    EXPECT_TRUE(invalidRate(bad[0], bad[1], bad[2]));
  }
  EXPECT_TRUE(invalidRate(0, 0, 0, 0));
  EXPECT_TRUE(invalidRate(0, 0, 0, -1));
}

TEST(MrcHintTest, CleanupOrdersQpBeforeHint) {
  HintProtocol::Hint storage{1};
  HintProtocol::Qp qpStorage{&storage};
  auto* qp = &qpStorage;
  auto* hint = &storage;
  HintProtocol::events.clear();
  EXPECT_TRUE(mscclpp::detail::destroyQpAndHint<HintProtocol>(qp, hint));
  EXPECT_EQ(qp, nullptr);
  EXPECT_EQ(hint, nullptr);
  EXPECT_TRUE(HintProtocol::events == "QH");
  EXPECT_TRUE(mscclpp::detail::destroyQpAndHint<HintProtocol>(qp, hint));
  EXPECT_TRUE(HintProtocol::events == "QH");
  hint = &storage;
  HintProtocol::events.clear();
  EXPECT_TRUE(mscclpp::detail::destroyQpAndHint<HintProtocol>(qp, hint));
  EXPECT_TRUE(HintProtocol::events == "H");
}

TEST(MrcHintTest, CleanupFailuresRetainDependentHandles) {
  HintProtocol::Hint storage{1};
  HintProtocol::Qp qpStorage{&storage};
  auto* qp = &qpStorage;
  auto* hint = &storage;
  HintProtocol::events.clear();
  HintProtocol::failQp = true;
  bool first = mscclpp::detail::destroyQpAndHint<HintProtocol>(qp, hint);
  HintProtocol::failQp = false;
  EXPECT_FALSE(first);
  EXPECT_EQ(qp, &qpStorage);
  EXPECT_EQ(hint, &storage);
  EXPECT_EQ(storage.refs, 1);
  HintProtocol::failHint = true;
  bool second = mscclpp::detail::destroyQpAndHint<HintProtocol>(qp, hint);
  HintProtocol::failHint = false;
  EXPECT_FALSE(second);
  EXPECT_EQ(qp, nullptr);
  EXPECT_EQ(hint, &storage);
  EXPECT_TRUE(mscclpp::detail::destroyQpAndHint<HintProtocol>(qp, hint));
  EXPECT_EQ(hint, nullptr);
  EXPECT_TRUE(HintProtocol::events == "QQHH");
}

TEST(MrcHintTest, NativeConfiguredResourceLifetime) {
#if defined(MSCCLPP_USE_MRC)
  using namespace mscclpp;
  if (getIBDeviceCount() == 0) SKIP_TEST() << "Requires an MRC-capable NIC";
  for (bool enabled : {false, true}) {
    auto context = Context::create();
    EndpointConfig config(Transport::RDMA0, DeviceType::CPU);
    config.ib.maxCqSize = config.ib.maxCqPollNum = config.ib.maxRecvWr = 8;
    config.ib.maxSendWr = 16;
    config.ib.mrc = {enabled, enabled ? 1048576 : -1, 65536, 1048576};
    auto endpoint = context->createEndpoint(config);
    auto bytes = endpoint.serialize();
    context.reset();
    EXPECT_TRUE(endpoint.serialize() == bytes);
  }
#else
  SKIP_TEST() << "Native MRC support is not enabled";
#endif
}
