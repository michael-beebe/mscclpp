# Native MRC

`RDMA0`-`RDMA7` identify devices for all RDMA protocols. Select the protocol at
build time:

| CMake options | Protocol |
|---|---|
| `MSCCLPP_USE_IB=ON` | IB (default) |
| `MSCCLPP_USE_IB=ON`, `MSCCLPP_USE_MRC=ON` | Native MRC through the MRC SDK |
| `MSCCLPP_USE_IB=ON`, `MSCCLPP_USE_MRC_SHIM=ON` | MRC through the existing libibverbs shim |

Native MRC and shim mode are mutually exclusive. Shim mode retains the existing
`MSCCLPP_IBV_SO` and `VMRC_LIBIBVERBS_SO` library settings. Native MRC bypasses
those shim settings and requires the MRC SDK headers and `libnv_mrc`.

Native MRC supports host WRITE and WRITE_WITH_IMM; network atomics and Device
(GPUNetIO) mode are unsupported. GPU signal forwarding on CUDA requires GDRCopy;
CPU endpoints do not. Use matching protocols on both peers. Endpoint metadata
includes a protocol discriminator to reject IB/MRC mismatches. Endpoint options
and metadata have changed, so communicating processes must use matching versions.
RDMA transport values and the 11-bit transport flag layout are unchanged.

## Queue pair hints

Hints are configured per endpoint, not through environment variables:

```cpp
mscclpp::EndpointConfig config(mscclpp::Transport::RDMA0);
config.ib.mrc.qpHintEnable = true;
config.ib.mrc.ccInitRate = 1048576;
config.ib.mrc.ccMinRate = 65536;
config.ib.mrc.ccMaxRate = 1048576;
auto endpoint = context->createEndpoint(config);
```

`EndpointConfig::RdmaOptions` is the canonical options type;
`EndpointConfig::Ib` and the `ib` member remain source-compatible names.
Hints are ignored by IB and shim builds. Disabled hints do not validate rates.
Enabled hints advertise one QP per peer and one sending peer per connection.

Rates are nonnegative provider-specific units, **not bits per second**. The
minimum is connection-wide and divided by the QP count; effective per-QP values
must fit `uint32_t`. Nonzero rates produce the native plugin's version-1, 16-byte
vendor payload. All-zero rates preserve provider CC defaults. Requested hint
creation or attachment failures fail endpoint construction rather than silently
discarding the options.
