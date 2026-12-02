#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/runtime/shm_broadcast.hpp"
#include "metaflux/runtime/topology.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

void test_shm_broadcast_multithread() {
  metaflux::runtime::ShmBroadcastRing prod;
  std::string err;
  assert(prod.create_memfd({.capacity_slots = 16U, .slot_payload_bytes = 256U, .num_consumers = 3U},
                           &err));
  assert(prod.valid());
  assert(prod.capacity_slots() == 16U);
  assert(prod.slot_payload_bytes() == 256U);

  constexpr std::uint32_t kMessages = 4096U;
  std::vector<std::thread> readers;
  readers.reserve(3U);
  for (std::uint32_t cid = 0U; cid < 3U; ++cid) {
    readers.emplace_back([fd = prod.fd(), cid]() {
      metaflux::runtime::ShmBroadcastRing cons;
      std::string cerr;
      assert(cons.attach_fd(fd, cid, &cerr));
      std::vector<std::uint8_t> buf(256U);
      for (std::uint32_t m = 0U; m < kMessages; ++m) {
        std::uint32_t bytes = 0U;
        std::uint32_t flags = 0U;
        std::uint64_t seq = 0U;
        assert(cons.consume(buf, bytes, UINT64_C(5000000000), &flags, &seq));
        assert(bytes == sizeof(std::uint64_t) * 2U);
        assert(flags == (m & 7U));
        assert(seq == static_cast<std::uint64_t>(m + 1U));
        std::uint64_t vals[2] = {};
        std::memcpy(vals, buf.data(), sizeof(vals));
        assert(vals[0] == static_cast<std::uint64_t>(m));
        assert(vals[1] == static_cast<std::uint64_t>(m) * UINT64_C(0x9E3779B97F4A7C15));
      }
    });
  }

  for (std::uint32_t m = 0U; m < kMessages; ++m) {
    const std::uint64_t vals[2] = {
        static_cast<std::uint64_t>(m),
        static_cast<std::uint64_t>(m) * UINT64_C(0x9E3779B97F4A7C15),
    };
    const auto span = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(vals), sizeof(vals));
    std::uint64_t seq = 0U;
    assert(prod.publish(span, UINT64_C(5000000000), m & 7U, &seq));
    assert(seq == static_cast<std::uint64_t>(m + 1U));
  }
  for (auto& t : readers) {
    t.join();
  }
  std::printf("[PASS] ShmBroadcastRing SPMC 3-consumer x %u wrap-around stress\n", kMessages);
}

void test_shm_broadcast_cross_process_backpressure() {
  metaflux::runtime::ShmBroadcastRing prod;
  std::string err;
  assert(prod.create_memfd({.capacity_slots = 4U, .slot_payload_bytes = 64U, .num_consumers = 1U},
                           &err));

  // Fill all 4 slots -> 5th try_publish MUST return false (backpressure).
  std::uint32_t payload = 0U;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    payload = 100U + i;
    assert(prod.try_publish({reinterpret_cast<const std::uint8_t*>(&payload), sizeof(payload)}));
  }
  payload = 999U;
  assert(!prod.try_publish({reinterpret_cast<const std::uint8_t*>(&payload), sizeof(payload)}));

  // Fork a separate process consumer attaching via memfd.
  const pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) {
    metaflux::runtime::ShmBroadcastRing child;
    std::string cerr;
    if (!child.attach_fd(prod.fd(), 0U, &cerr)) {
      _exit(2);
    }
    std::uint8_t buf[64]{};
    for (std::uint32_t i = 0U; i < 64U; ++i) {
      std::uint32_t n = 0U;
      if (!child.consume(buf, n, UINT64_C(5000000000)) || n != sizeof(std::uint32_t)) {
        _exit(3);
      }
      std::uint32_t got = 0U;
      std::memcpy(&got, buf, sizeof(got));
      if (got != 100U + i) {
        _exit(4);
      }
    }
    _exit(0);
  }

  for (std::uint32_t i = 4U; i < 64U; ++i) {
    payload = 100U + i;
    assert(prod.publish({reinterpret_cast<const std::uint8_t*>(&payload), sizeof(payload)},
                        UINT64_C(5000000000)));
  }
  int status = 0;
  assert(::waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  std::printf("[PASS] ShmBroadcastRing cross-process fork + backpressure verified\n");
}

void test_topology_discovery_and_partition() {
  // 1. Unit test parse_cpu_list
  const auto parsed = metaflux::runtime::parse_cpu_list("0-3, 8, 10-12\n");
  const std::vector<std::uint32_t> expected = {0U, 1U, 2U, 3U, 8U, 10U, 11U, 12U};
  assert(parsed == expected);

  // 2. Synthetic dual-NUMA SMT-stripped rank partitioning
  metaflux::runtime::HostTopologySnapshot synth{};
  synth.numa_node_count = 2U;
  for (std::uint32_t c = 0U; c < 16U; ++c) {
    synth.allowed_cpus.push_back(c);
    synth.cpus.push_back({
        .logical_cpu = c,
        .physical_core_id = c % 8U,
        .package_id = (c % 8U) >= 4U ? 1U : 0U,
        .numa_node = (c % 8U) >= 4U ? 1U : 0U,
        .is_primary_smt_thread = (c < 8U),
    });
  }
  synth.gpus.push_back({.render_node = "renderD128", .pci_bdf = "0000:01:00.0", .vendor_id = 0x1002U, .device_id = 0x15bfU, .numa_node = 0U, .local_cpus = {0, 1, 2, 3}});
  synth.gpus.push_back({.render_node = "renderD129", .pci_bdf = "0000:81:00.0", .vendor_id = 0x1002U, .device_id = 0x15bfU, .numa_node = 1U, .local_cpus = {4, 5, 6, 7}});
  const auto parts = metaflux::runtime::partition_cpus_for_ranks(synth, 4U, true);
  assert(parts.size() == 4U);
  std::set<std::uint32_t> all_assigned;
  for (const auto& p : parts) {
    assert(p.logical_cpus.size() == 2U);
    for (std::uint32_t c : p.logical_cpus) {
      assert(c < 8U); // SMT threads 8..15 stripped!
      assert(all_assigned.insert(c).second); // strictly disjoint!
    }
  }
  assert(parts[0].numa_node == 0U && parts[1].numa_node == 1U);

  // 3. Live zero-context host topology discovery
  const auto live = metaflux::runtime::discover_host_topology();
  assert(!live.allowed_cpus.empty());
  assert(!live.cpus.empty());
  assert(live.numa_node_count >= 1U);
  std::uint32_t primary_count = 0U;
  for (const auto& cpu : live.cpus) {
    if (cpu.is_primary_smt_thread) {
      ++primary_count;
    }
  }
  assert(primary_count >= 1U && primary_count <= live.cpus.size());
  const auto live_parts = metaflux::runtime::partition_cpus_for_ranks(live, 2U, true);
  assert(live_parts.size() == 2U);
  assert(!live_parts[0].logical_cpus.empty() && !live_parts[1].logical_cpus.empty());
  std::printf("[PASS] Zero-context topology: allowed=%zu physical=%u numa_nodes=%u gpus=%zu",
              live.allowed_cpus.size(), primary_count, live.numa_node_count, live.gpus.size());
  if (!live.gpus.empty()) {
    std::printf(" (gpu0=%s vendor=0x%04x dev=0x%04x bdf=%s numa=%u)",
                live.gpus[0].render_node.c_str(), live.gpus[0].vendor_id, live.gpus[0].device_id,
                live.gpus[0].pci_bdf.c_str(), live.gpus[0].numa_node);
  }
  std::printf("\n");
}

} // namespace

int main() {
  test_shm_broadcast_multithread();
  test_shm_broadcast_cross_process_backpressure();
  test_topology_discovery_and_partition();
  std::printf("metaflux.unit.runtime-shm-topology: PASS\n");
  return 0;
}
