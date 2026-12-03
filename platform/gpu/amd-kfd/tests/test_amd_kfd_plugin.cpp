#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/native_kernels_blob.hpp"
#include "metaflux/backend/api.h"
#include "metaflux/backend/execution.h"

#include <dlfcn.h>

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace kfd = metaflux::backend::amdgpu_rdna3_kfd_direct;

std::vector<std::uint8_t> make_hsaco_envelope(const std::string& symbol_name,
                                              const unsigned char* elf_bytes,
                                              std::size_t elf_size) {
  constexpr char kMagic[8] = {'M', 'F', 'H', 'S', 'A', 'C', 'O', '\0'};
  const auto name_len = static_cast<std::uint32_t>(symbol_name.size());
  std::vector<std::uint8_t> out;
  out.reserve(12U + name_len + elf_size);
  out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(kMagic),
             reinterpret_cast<const std::uint8_t*>(kMagic) + 8U);
  const auto* len_ptr = reinterpret_cast<const std::uint8_t*>(&name_len);
  out.insert(out.end(), len_ptr, len_ptr + sizeof(name_len));
  out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(symbol_name.data()),
             reinterpret_cast<const std::uint8_t*>(symbol_name.data()) + name_len);
  out.insert(out.end(), elf_bytes, elf_bytes + elf_size);
  return out;
}

void pack_arg(std::uint8_t* rec, std::uint32_t kind, std::uint32_t subkind, std::uint32_t sz,
              std::uint64_t val) {
  std::memset(rec, 0, 48U);
  std::memcpy(rec + 0U, &kind, 4U);
  std::memcpy(rec + 4U, &subkind, 4U);
  std::memcpy(rec + 8U, &sz, 4U);
  std::memcpy(rec + 24U, &val, 8U);
}

void test_kernarg_ring_concurrent_wrap() {
  const auto devs = kfd::KfdDevice::enumerate_devices();
  if (devs.empty()) {
    std::cout << "test_kernarg_ring_concurrent_wrap: no AMD KFD GPU, skipping\n";
    return;
  }
  kfd::KfdDevice dev;
  assert(dev.initialize(devs[0].gpu_id) == kfd::AmdgpuStatus::Success);
  kfd::KfdMemoryPool pool;
  assert(pool.initialize(dev) == kfd::AmdgpuStatus::Success);

  const auto probe = pool.allocate_kernarg_raw(64U);
  assert(probe.is_valid());
  const std::uintptr_t ring_base = reinterpret_cast<std::uintptr_t>(probe.cpu_ptr);
  constexpr std::size_t kRingSize = 4U * 1024U * 1024U;

  std::atomic<bool> failed{false};
  std::vector<std::thread> workers;
  for (int t = 0; t < 8; ++t) {
    workers.emplace_back([&, t]() {
      for (int i = 0; i < 20000; ++i) {
        const std::size_t sz = 64U + static_cast<std::size_t>((i + t * 13) % 7) * 64U;
        const auto a = pool.allocate_kernarg_raw(sz);
        if (!a.is_valid()) {
          failed.store(true, std::memory_order_relaxed);
          return;
        }
        const std::uintptr_t p = reinterpret_cast<std::uintptr_t>(a.cpu_ptr);
        if ((p & 63U) != 0U || p < ring_base || (p + sz) > (ring_base + kRingSize)) {
          failed.store(true, std::memory_order_relaxed);
          return;
        }
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  assert(!failed.load());
  pool.shutdown();
  dev.shutdown();
}

} // namespace

int main(int argc, char** argv) {
  assert(argc == 2);
  const char* plugin_path = argv[1];

  test_kernarg_ring_concurrent_wrap();

  void* dl = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
  assert(dl != nullptr);
  auto get_api = reinterpret_cast<mf_backend_get_api_v1_fn>(dlsym(dl, "mf_backend_get_api_v1"));
  assert(get_api != nullptr);
  const mf_backend_api_v1* api = get_api();
  assert(api != nullptr);
  const mf_backend_fastpath_ext_v1* fp = mf_backend_find_fastpath_ext_v1(api);
  assert(fp != nullptr);

  mf_backend_host_api_v1 host{};
  host.abi_version = MF_BACKEND_ABI_VERSION_1;
  host.struct_size = sizeof(host);
  mf_backend_instance_v1 inst = 0U;
  assert(api->create_instance(&host, &inst) == MF_BACKEND_SUCCESS && inst != 0U);

  std::uint32_t dev_count = 0U;
  assert(api->enumerate_devices(inst, &dev_count, nullptr) == MF_BACKEND_SUCCESS);
  if (dev_count == 0U) {
    api->destroy_instance(inst);
    dlclose(dl);
    return 77;
  }

  mf_backend_fastpath_caps_v1 caps{};
  caps.struct_size = sizeof(caps);
  assert(fp->query_fastpath_caps(inst, 0U, &caps) == MF_BACKEND_SUCCESS);
  assert((caps.capability_flags &
          (MF_FASTPATH_CAP_HOST_MAPPED | MF_FASTPATH_CAP_DEVICE_LOCAL |
           MF_FASTPATH_CAP_QUEUE_WAIT_EVENT | MF_FASTPATH_CAP_BATCH_COPY)) ==
         (MF_FASTPATH_CAP_HOST_MAPPED | MF_FASTPATH_CAP_DEVICE_LOCAL |
          MF_FASTPATH_CAP_QUEUE_WAIT_EVENT | MF_FASTPATH_CAP_BATCH_COPY));

  mf_backend_context_v1 ctx = 0U;
  assert(api->create_context(inst, 0U, &ctx) == MF_BACKEND_SUCCESS);
  mf_backend_queue_v1 q0 = 0U, q1 = 0U;
  assert(fp->create_queue_ex(inst, ctx, MF_BACKEND_QUEUE_COMPUTE, 0U, &q0) == MF_BACKEND_SUCCESS);
  assert(fp->create_queue_ex(inst, ctx, MF_BACKEND_QUEUE_COMPUTE, 0U, &q1) == MF_BACKEND_SUCCESS);

  constexpr std::uint32_t kN = 256U;
  constexpr std::uint64_t kBytes = kN * sizeof(std::uint32_t);
  mf_backend_memory_v1 m_a = 0U, m_b = 0U, m_mid = 0U, m_out = 0U;
  assert(fp->allocate_memory_ex(inst, ctx, kBytes, 256U, MF_BACKEND_MEM_HOST_CACHED, &m_a) ==
         MF_BACKEND_SUCCESS);
  assert(fp->allocate_memory_ex(inst, ctx, kBytes, 256U, MF_BACKEND_MEM_DEVICE_LOCAL, &m_b) ==
         MF_BACKEND_SUCCESS);
  assert(fp->allocate_memory_ex(inst, ctx, kBytes, 256U, MF_BACKEND_MEM_DEFAULT, &m_mid) ==
         MF_BACKEND_SUCCESS);
  assert(fp->allocate_memory_ex(inst, ctx, kBytes, 256U, MF_BACKEND_MEM_HOST_CACHED, &m_out) ==
         MF_BACKEND_SUCCESS);

  void* mapped_a = nullptr;
  std::uint64_t va_a = 0U;
  assert(fp->get_memory_info(inst, m_a, &mapped_a, &va_a) == MF_BACKEND_SUCCESS);
  assert(mapped_a != nullptr && va_a != 0U);

  std::vector<std::uint32_t> host_a(kN), host_b(kN), host_out(kN, 0U);
  for (std::uint32_t i = 0U; i < kN; ++i) {
    host_a[i] = 100U + i;
    host_b[i] = 200U + i * 2U;
  }
  mf_backend_copy_v1 batch[2]{};
  batch[0].struct_size = sizeof(mf_backend_copy_v1);
  batch[0].flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
  batch[0].destination = m_a;
  batch[0].source = reinterpret_cast<std::uintptr_t>(host_a.data());
  batch[0].byte_count = kBytes;
  batch[1].struct_size = sizeof(mf_backend_copy_v1);
  batch[1].flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
  batch[1].destination = m_b;
  batch[1].source = reinterpret_cast<std::uintptr_t>(host_b.data());
  batch[1].byte_count = kBytes;
  assert(fp->copy_batch(inst, q0, batch, 2U, 0U) == MF_BACKEND_SUCCESS);

  const auto env = make_hsaco_envelope("elementwise_add_i32.kd",
                                       g_amdgpu_rdna3_kfd_direct_kernels_hsaco,
                                       g_amdgpu_rdna3_kfd_direct_kernels_hsaco_size);
  mf_backend_module_v1 mod = 0U;
  assert(api->load_module(inst, 0U, env.data(), env.size(), &mod) == MF_BACKEND_SUCCESS);

  // 1. Test DEFER_DOORBELL | NO_COMPLETION | AGENT_COHERENCE + flush_queue + auto-drain on copy.
  alignas(8) std::uint8_t args_mid[4U * 48U]{};
  pack_arg(args_mid + 0U * 48U, 1U, 0U, 8U, m_mid);
  pack_arg(args_mid + 1U * 48U, 1U, 0U, 8U, m_a);
  pack_arg(args_mid + 2U * 48U, 1U, 0U, 8U, m_b);
  pack_arg(args_mid + 3U * 48U, 0U, 0U, 4U, kN);

  mf_backend_launch_v1 l1{};
  l1.struct_size = sizeof(l1);
  l1.flags = MF_BACKEND_LAUNCH_NO_COMPLETION | MF_BACKEND_LAUNCH_DEFER_DOORBELL |
             MF_BACKEND_LAUNCH_AGENT_COHERENCE;
  l1.module = mod;
  l1.argument_bytes = args_mid;
  l1.argument_size = sizeof(args_mid);
  l1.grid[0] = 1U;
  l1.grid[1] = 1U;
  l1.grid[2] = 1U;
  l1.block[0] = 256U;
  l1.block[1] = 1U;
  l1.block[2] = 1U;
  assert(api->submit(inst, q0, &l1, 0U) == MF_BACKEND_SUCCESS);
  assert(fp->flush_queue(inst, q0) == MF_BACKEND_SUCCESS);

  mf_backend_copy_v1 d2h_mid{};
  d2h_mid.struct_size = sizeof(d2h_mid);
  d2h_mid.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  d2h_mid.source = m_mid;
  d2h_mid.destination = reinterpret_cast<std::uintptr_t>(host_out.data());
  d2h_mid.byte_count = kBytes;
  assert(api->copy(inst, q0, &d2h_mid, 0U) == MF_BACKEND_SUCCESS);
  for (std::uint32_t i = 0U; i < kN; ++i) {
    assert(host_out[i] == host_a[i] + host_b[i]);
  }

  // 2. Test cross-queue GPU dependency via queue_wait_event + concurrent submit/wait across queues.
  mf_backend_event_v1 ev0 = 0U, ev1 = 0U;
  assert(api->create_event(inst, ctx, &ev0) == MF_BACKEND_SUCCESS);
  assert(api->create_event(inst, ctx, &ev1) == MF_BACKEND_SUCCESS);

  l1.flags = 0U;
  assert(api->submit(inst, q0, &l1, ev0) == MF_BACKEND_SUCCESS);
  assert(fp->queue_wait_event(inst, q1, ev0) == MF_BACKEND_SUCCESS);

  alignas(8) std::uint8_t args_out[4U * 48U]{};
  pack_arg(args_out + 0U * 48U, 1U, 0U, 8U, m_out);
  pack_arg(args_out + 1U * 48U, 1U, 0U, 8U, m_mid);
  pack_arg(args_out + 2U * 48U, 1U, 0U, 8U, m_b);
  pack_arg(args_out + 3U * 48U, 0U, 0U, 4U, kN);
  mf_backend_launch_v1 l2 = l1;
  l2.argument_bytes = args_out;
  l2.argument_size = sizeof(args_out);
  assert(api->submit(inst, q1, &l2, ev1) == MF_BACKEND_SUCCESS);

  std::thread waiter([&]() { assert(api->wait_event(inst, ev1, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS); });
  std::uint32_t complete = 0U;
  assert(api->query_event(inst, ev0, &complete) == MF_BACKEND_SUCCESS);
  waiter.join();

  mf_backend_copy_v1 d2h_out{};
  d2h_out.struct_size = sizeof(d2h_out);
  d2h_out.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  d2h_out.source = m_out;
  d2h_out.destination = reinterpret_cast<std::uintptr_t>(host_out.data());
  d2h_out.byte_count = kBytes;
  assert(api->copy(inst, q1, &d2h_out, 0U) == MF_BACKEND_SUCCESS);
  for (std::uint32_t i = 0U; i < kN; ++i) {
    assert(host_out[i] == host_a[i] + host_b[i] * 2U);
  }

  // 3. Verify MF_BACKEND_EXT_POWER_V1 contract & exact 0x1002:0x1900 model matching (dry-run).
  {
    const auto* pwr = mf_backend_find_power_ext_v1(api);
    assert(pwr != nullptr && pwr->query_power_caps != nullptr && pwr->set_power_policy != nullptr &&
           pwr->read_power_telemetry != nullptr && pwr->restore_power_defaults != nullptr);
    mf_power_caps_v1 pcaps{};
    pcaps.struct_size = sizeof(pcaps);
    assert(pwr->query_power_caps(inst, 0U, &pcaps) == MF_BACKEND_SUCCESS);
    if (pcaps.vendor_id == 0x1002U && pcaps.device_id == 0x1900U) {
      assert(pcaps.is_exact_model_match == 1U);
      assert(std::strcmp(pcaps.matched_profile_id, "amd-radeon-780m-hawkpoint-0x1900") == 0);
    }
    mf_power_policy_v1 eff{};
    eff.struct_size = sizeof(eff);
    eff.mode = MF_POWER_MODE_EFFICIENCY;
    eff.flags = MF_POWER_FLAG_DRY_RUN | MF_POWER_FLAG_NO_THRASH;
    mf_power_telemetry_v1 tel{};
    tel.struct_size = sizeof(tel);
    assert(pwr->set_power_policy(inst, 0U, &eff, &tel) == MF_BACKEND_SUCCESS);
    assert(tel.effective_mode == MF_POWER_MODE_EFFICIENCY);
    assert(tel.effective_wait_policy == MF_POWER_WAIT_INTERRUPT_C6);
    assert(pwr->restore_power_defaults(inst, 0U) == MF_BACKEND_SUCCESS);
  }

  api->destroy_event(inst, ev1);
  api->destroy_event(inst, ev0);
  api->unload_module(inst, mod);
  api->free_memory(inst, m_out);
  api->free_memory(inst, m_mid);
  api->free_memory(inst, m_b);
  api->free_memory(inst, m_a);
  api->destroy_queue(inst, q1);
  api->destroy_queue(inst, q0);
  api->destroy_context(inst, ctx);
  api->destroy_instance(inst);
  dlclose(dl);
  std::cout << "metaflux.platform.amd-kfd.plugin: ALL PASSED\n";
  return 0;
}
