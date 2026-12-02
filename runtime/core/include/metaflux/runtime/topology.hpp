#ifndef METAFLUX_RUNTIME_TOPOLOGY_HPP
#define METAFLUX_RUNTIME_TOPOLOGY_HPP

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace metaflux::runtime {

// Zero-context Linux hardware/NUMA/cgroup topology discovery (modeled on DeepInfer deep_cluster).
// Reads only /sys, /proc/self/cgroup, and sched_getaffinity — NEVER initializes Vulkan/HSA/CUDA.

struct CpuCoreInfo {
  std::uint32_t logical_cpu = 0U;
  std::uint32_t physical_core_id = 0U;
  std::uint32_t package_id = 0U;
  std::uint32_t numa_node = 0U;
  bool is_primary_smt_thread = true;
};

struct GpuTopologyInfo {
  std::string render_node; // e.g. "renderD128"
  std::string pci_bdf;     // e.g. "0000:c4:00.0"
  std::uint32_t vendor_id = 0U;
  std::uint32_t device_id = 0U;
  std::uint32_t numa_node = 0U;
  std::vector<std::uint32_t> local_cpus;
};

struct HostTopologySnapshot {
  std::vector<std::uint32_t> allowed_cpus;
  std::vector<CpuCoreInfo> cpus;
  std::vector<GpuTopologyInfo> gpus;
  std::uint32_t numa_node_count = 1U;
};

struct RankCpuPartition {
  std::uint32_t rank = 0U;
  std::uint32_t numa_node = 0U;
  std::vector<std::uint32_t> logical_cpus;
};

// Parse Linux cpulist format (e.g., "0-3,8,10-11\n") into sorted unique CPU IDs.
[[nodiscard]] std::vector<std::uint32_t> parse_cpu_list(std::string_view text);

// Discover current host CPU, NUMA, cgroup cpuset, and DRM GPU render-node topology with zero GPU contexts.
[[nodiscard]] HostTopologySnapshot discover_host_topology();

// Partition physical cores (stripping SMT siblings when strip_smt=true) across `rank_count` workers,
// prioritizing cores on each rank's preferred NUMA node (or GPU local NUMA node if available).
[[nodiscard]] std::vector<RankCpuPartition>
partition_cpus_for_ranks(const HostTopologySnapshot& topo, std::uint32_t rank_count,
                         bool strip_smt = true);

} // namespace metaflux::runtime

#endif
