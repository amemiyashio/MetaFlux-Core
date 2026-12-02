#include "metaflux/runtime/topology.hpp"

#include <algorithm>
#include <charconv>
#include <dirent.h>
#include <fstream>
#include <map>
#include <sched.h>
#include <set>
#include <sstream>
#include <unistd.h>

namespace metaflux::runtime {
namespace {

std::string read_small_file(const std::string& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    return {};
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\n' || s.front() == '\r')) {
    s.remove_prefix(1U);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) {
    s.remove_suffix(1U);
  }
  return std::string(s);
}

bool parse_u32(std::string_view sv, std::uint32_t& out, int base = 10) noexcept {
  const std::string t = trim(sv);
  if (t.empty()) {
    return false;
  }
  std::string_view v = t;
  if (base == 16 && v.size() >= 2U && v[0] == '0' && (v[1] == 'x' || v[1] == 'X')) {
    v.remove_prefix(2U);
  }
  std::uint32_t parsed = 0U;
  const auto res = std::from_chars(v.data(), v.data() + v.size(), parsed, base);
  if (res.ec != std::errc{} || res.ptr != v.data() + v.size()) {
    return false;
  }
  out = parsed;
  return true;
}

bool parse_i32(std::string_view sv, std::int32_t& out) noexcept {
  const std::string t = trim(sv);
  if (t.empty()) {
    return false;
  }
  std::int32_t parsed = 0;
  const auto res = std::from_chars(t.data(), t.data() + t.size(), parsed, 10);
  if (res.ec != std::errc{} || res.ptr != t.data() + t.size()) {
    return false;
  }
  out = parsed;
  return true;
}

std::vector<std::uint32_t> read_sched_affinity() {
  std::vector<std::uint32_t> out;
  cpu_set_t set;
  CPU_ZERO(&set);
  if (::sched_getaffinity(0, sizeof(set), &set) != 0) {
    return out;
  }
  for (int i = 0; i < CPU_SETSIZE; ++i) {
    if (CPU_ISSET(i, &set)) {
      out.push_back(static_cast<std::uint32_t>(i));
    }
  }
  return out;
}

std::vector<std::uint32_t> read_cgroup_allowed_cpus() {
  const std::string cg = read_small_file("/proc/self/cgroup");
  std::istringstream iss(cg);
  std::string line;
  while (std::getline(iss, line)) {
    const auto p1 = line.find(':');
    if (p1 == std::string::npos) {
      continue;
    }
    const auto p2 = line.find(':', p1 + 1U);
    if (p2 == std::string::npos) {
      continue;
    }
    const std::string controllers = line.substr(p1 + 1U, p2 - p1 - 1U);
    const std::string rel = trim(line.substr(p2 + 1U));
    if (controllers.empty()) {
      // cgroup v2 unified hierarchy
      const std::string eff =
          read_small_file("/sys/fs/cgroup" + rel + "/cpuset.cpus.effective");
      auto cpus = parse_cpu_list(eff);
      if (!cpus.empty()) {
        return cpus;
      }
      const std::string root_eff = read_small_file("/sys/fs/cgroup/cpuset.cpus.effective");
      cpus = parse_cpu_list(root_eff);
      if (!cpus.empty()) {
        return cpus;
      }
    } else if (controllers.find("cpuset") != std::string::npos) {
      const std::string eff = read_small_file("/sys/fs/cgroup/cpuset" + rel + "/cpuset.cpus");
      auto cpus = parse_cpu_list(eff);
      if (!cpus.empty()) {
        return cpus;
      }
    }
  }
  return {};
}

} // namespace

std::vector<std::uint32_t> parse_cpu_list(std::string_view text) {
  std::set<std::uint32_t> unique_cpus;
  const std::string cleaned = trim(text);
  std::size_t pos = 0U;
  while (pos < cleaned.size()) {
    std::size_t comma = cleaned.find(',', pos);
    if (comma == std::string::npos) {
      comma = cleaned.size();
    }
    const std::string_view token = std::string_view(cleaned).substr(pos, comma - pos);
    const std::size_t dash = token.find('-');
    if (dash == std::string_view::npos) {
      std::uint32_t id = 0U;
      if (parse_u32(token, id)) {
        unique_cpus.insert(id);
      }
    } else {
      std::uint32_t lo = 0U;
      std::uint32_t hi = 0U;
      if (parse_u32(token.substr(0U, dash), lo) && parse_u32(token.substr(dash + 1U), hi) &&
          lo <= hi && (hi - lo) <= 65536U) {
        for (std::uint32_t c = lo; c <= hi; ++c) {
          unique_cpus.insert(c);
        }
      }
    }
    pos = comma + 1U;
  }
  return std::vector<std::uint32_t>(unique_cpus.begin(), unique_cpus.end());
}

HostTopologySnapshot discover_host_topology() {
  HostTopologySnapshot snap{};

  // 1. Intersect sched_getaffinity with cgroup cpuset.cpus.effective (if readable).
  std::vector<std::uint32_t> aff = read_sched_affinity();
  const std::vector<std::uint32_t> cg = read_cgroup_allowed_cpus();
  if (!aff.empty() && !cg.empty()) {
    std::set<std::uint32_t> cg_set(cg.begin(), cg.end());
    for (std::uint32_t c : aff) {
      if (cg_set.count(c) != 0U) {
        snap.allowed_cpus.push_back(c);
      }
    }
  }
  if (snap.allowed_cpus.empty()) {
    snap.allowed_cpus = !aff.empty() ? aff : cg;
  }
  if (snap.allowed_cpus.empty()) {
    const long nproc = ::sysconf(_SC_NPROCESSORS_ONLN);
    const std::uint32_t count = (nproc > 0) ? static_cast<std::uint32_t>(nproc) : 1U;
    for (std::uint32_t i = 0U; i < count; ++i) {
      snap.allowed_cpus.push_back(i);
    }
  }

  // 2. Discover NUMA node -> CPU map from /sys/devices/system/node/node*/cpulist.
  std::map<std::uint32_t, std::uint32_t> cpu_to_numa;
  std::uint32_t max_node = 0U;
  if (DIR* d = ::opendir("/sys/devices/system/node"); d != nullptr) {
    while (const dirent* ent = ::readdir(d)) {
      const std::string name(ent->d_name);
      if (name.rfind("node", 0U) == 0U && name.size() > 4U) {
        std::uint32_t nid = 0U;
        if (parse_u32(std::string_view(name).substr(4U), nid)) {
          max_node = std::max(max_node, nid);
          const auto ncpus =
              parse_cpu_list(read_small_file("/sys/devices/system/node/" + name + "/cpulist"));
          for (std::uint32_t c : ncpus) {
            cpu_to_numa[c] = nid;
          }
        }
      }
    }
    ::closedir(d);
  }
  snap.numa_node_count = max_node + 1U;

  // 3. Per-CPU physical core, package, and SMT primary thread discovery.
  std::set<std::pair<std::uint32_t, std::uint32_t>> seen_physical_cores;
  for (std::uint32_t c : snap.allowed_cpus) {
    const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
    CpuCoreInfo info{};
    info.logical_cpu = c;
    info.physical_core_id = c;
    info.package_id = 0U;
    (void)parse_u32(read_small_file(base + "core_id"), info.physical_core_id);
    (void)parse_u32(read_small_file(base + "physical_package_id"), info.package_id);
    if (const auto it = cpu_to_numa.find(c); it != cpu_to_numa.end()) {
      info.numa_node = it->second;
    }
    const auto siblings = parse_cpu_list(read_small_file(base + "thread_siblings_list"));
    const auto core_key = std::make_pair(info.package_id, info.physical_core_id);
    if (!siblings.empty()) {
      // Primary SMT thread is the lowest allowed sibling ID on this physical core.
      info.is_primary_smt_thread = (seen_physical_cores.insert(core_key).second);
    } else {
      info.is_primary_smt_thread = (seen_physical_cores.insert(core_key).second);
    }
    snap.cpus.push_back(info);
  }

  // 4. Zero-context DRM render-node discovery from /sys/class/drm/renderD*.
  if (DIR* d = ::opendir("/sys/class/drm"); d != nullptr) {
    std::vector<std::string> render_names;
    while (const dirent* ent = ::readdir(d)) {
      const std::string name(ent->d_name);
      if (name.rfind("renderD", 0U) == 0U) {
        render_names.push_back(name);
      }
    }
    ::closedir(d);
    std::sort(render_names.begin(), render_names.end());
    for (const auto& rname : render_names) {
      const std::string dev_dir = "/sys/class/drm/" + rname + "/device/";
      GpuTopologyInfo g{};
      g.render_node = rname;
      (void)parse_u32(read_small_file(dev_dir + "vendor"), g.vendor_id, 16);
      (void)parse_u32(read_small_file(dev_dir + "device"), g.device_id, 16);
      std::int32_t raw_numa = -1;
      if (parse_i32(read_small_file(dev_dir + "numa_node"), raw_numa) && raw_numa >= 0) {
        g.numa_node = static_cast<std::uint32_t>(raw_numa);
      }
      g.local_cpus = parse_cpu_list(read_small_file(dev_dir + "local_cpulist"));
      const std::string uevent = read_small_file(dev_dir + "uevent");
      std::istringstream uiss(uevent);
      std::string uline;
      while (std::getline(uiss, uline)) {
        constexpr std::string_view kPrefix = "PCI_SLOT_NAME=";
        if (uline.rfind(kPrefix, 0U) == 0U) {
          g.pci_bdf = trim(std::string_view(uline).substr(kPrefix.size()));
          break;
        }
      }
      snap.gpus.push_back(std::move(g));
    }
  }

  return snap;
}

std::vector<RankCpuPartition> partition_cpus_for_ranks(const HostTopologySnapshot& topo,
                                                       std::uint32_t rank_count, bool strip_smt) {
  std::vector<RankCpuPartition> result;
  if (rank_count == 0U) {
    return result;
  }

  // Group candidate CPUs by NUMA node (stripping SMT siblings if requested).
  std::map<std::uint32_t, std::vector<std::uint32_t>> by_numa;
  std::vector<std::uint32_t> flat_pool;
  for (const auto& cpu : topo.cpus) {
    if (strip_smt && !cpu.is_primary_smt_thread) {
      continue;
    }
    by_numa[cpu.numa_node].push_back(cpu.logical_cpu);
    flat_pool.push_back(cpu.logical_cpu);
  }
  if (flat_pool.empty()) {
    for (std::uint32_t c : topo.allowed_cpus) {
      by_numa[0U].push_back(c);
      flat_pool.push_back(c);
    }
  }
  if (flat_pool.empty()) {
    result.resize(rank_count);
    for (std::uint32_t r = 0U; r < rank_count; ++r) {
      result[r].rank = r;
    }
    return result;
  }

  // Assign each rank a preferred NUMA node (matching GPU topology if present).
  std::map<std::uint32_t, std::vector<std::uint32_t>> ranks_per_numa;
  result.resize(rank_count);
  for (std::uint32_t r = 0U; r < rank_count; ++r) {
    result[r].rank = r;
    std::uint32_t pref_numa = 0U;
    if (r < topo.gpus.size()) {
      pref_numa = topo.gpus[r].numa_node;
    } else if (topo.numa_node_count > 1U) {
      pref_numa = r % topo.numa_node_count;
    }
    if (by_numa.find(pref_numa) == by_numa.end()) {
      pref_numa = by_numa.begin()->first;
    }
    result[r].numa_node = pref_numa;
    ranks_per_numa[pref_numa].push_back(r);
  }

  // Partition each NUMA node's physical cores contiguously & disjointly across its ranks.
  for (const auto& [nid, ranks] : ranks_per_numa) {
    const auto& pool = by_numa[nid];
    const std::size_t n_ranks = ranks.size();
    const std::size_t base = pool.size() / n_ranks;
    const std::size_t rem = pool.size() % n_ranks;
    std::size_t cursor = 0U;
    for (std::size_t i = 0U; i < n_ranks; ++i) {
      const std::size_t count = base + (i < rem ? 1U : 0U);
      auto& dst = result[ranks[i]].logical_cpus;
      for (std::size_t k = 0U; k < count; ++k) {
        dst.push_back(pool[cursor++]);
      }
      if (dst.empty()) {
        // More ranks than physical cores on this node: round-robin fallback.
        dst.push_back(pool[i % pool.size()]);
      }
    }
  }
  return result;
}

} // namespace metaflux::runtime
