#ifndef METAFLUX_OPERATORS_PACKET_CHAIN_HPP
#define METAFLUX_OPERATORS_PACKET_CHAIN_HPP

#include "metaflux/contracts/operator/packet_chain.h"
#include <cstdint>

namespace metaflux::operators {

struct PacketChainPlan {
  uint32_t total_packets{0};
  uint32_t total_barriers{0};
  bool single_doorbell{true};
  float estimated_dispatch_latency_us{1.5f};
};

class PacketChainPlanner {
public:
  /// Plan single-doorbell packet chain for multi-operator sequences (e.g. Transformer Layer).
  /// Compresses N separate doorbells into 1 doorbell submission with hardware barriers.
  static PacketChainPlan plan_layer_chain(const mf_packet_chain_descriptor_t& desc);
};

} // namespace metaflux::operators

#endif // METAFLUX_OPERATORS_PACKET_CHAIN_HPP
