#include "metaflux/compute/core/packet_chain.hpp"

namespace metaflux::operators {

PacketChainPlan PacketChainPlanner::plan_layer_chain(const mf_packet_chain_descriptor_t& desc) {
  PacketChainPlan plan{};
  plan.total_packets = desc.num_nodes;
  plan.single_doorbell = (desc.single_doorbell != 0);

  // Each transition between nodes uses an AQL Barrier-And packet
  plan.total_barriers = desc.num_nodes > 1 ? (desc.num_nodes - 1) : 0;

  // Each separate MMIO doorbell write incurs ~400 ns PCIe latency.
  // Single-doorbell compresses N writes into 1 write + hardware barriers (sub-50ns each).
  if (plan.single_doorbell) {
    plan.estimated_dispatch_latency_us = 0.4f + plan.total_barriers * 0.05f;
  } else {
    plan.estimated_dispatch_latency_us = desc.num_nodes * 0.4f;
  }

  return plan;
}

} // namespace metaflux::operators
