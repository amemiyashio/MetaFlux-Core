// Raw acceptance protocol for the native benchmark. No retries or summaries
// substitute for individual timings and checked outputs.
#pragma once
#include <array>
#include <hsa/hsa.h>

uint64_t read_mix(uint64_t value) {
  value ^= value >> 30;
  value *= UINT64_C(0xbf58476d1ce4e5b9);
  value ^= value >> 27;
  value *= UINT64_C(0x94d049bb133111eb);
  return value ^ (value >> 31);
}

std::array<uint64_t, 2> fingerprint(const std::vector<uint32_t>& data) {
  std::array<uint64_t, 2> result{};
  for (std::size_t i = 0; i < data.size(); ++i) {
    result[0] += data[i];
    result[1] += read_mix(data[i] ^ read_mix(i));
  }
  return result;
}

bool copy_memory(void* dst, const void* src, std::size_t size) {
  return hsa_memory_copy(dst, src, size) == HSA_STATUS_SUCCESS;
}

std::array<uint64_t, 2> read_partials(const KfdBuffer& sink, uint32_t workgroups) {
  const auto* partial = static_cast<const uint64_t*>(sink.cpu_ptr());
  std::array<uint64_t, 2> result{};
  for (uint32_t i = 0; i < workgroups; ++i) {
    result[0] += partial[2 * i];
    result[1] += partial[2 * i + 1];
  }
  return result;
}

bool dispatch(KfdQueue& queue, KfdFence& fence, const KfdKernel& kernel,
              const KfdBuffer& args, uint32_t workgroups) {
  fence.reset(1);
  (void)queue.submit_kernel(kernel, args.gpu_va(), workgroups * 256, 1, 1, 256, 1, 1, &fence);
  return fence.wait_equal(0, std::chrono::seconds(15));
}

void print_pair(const std::array<uint64_t, 2>& data) {
  std::printf("[%llu,%llu]", static_cast<unsigned long long>(data[0]), static_cast<unsigned long long>(data[1]));
}

int acceptance_oracle(KfdMemoryPool& pool, KfdQueue& queue, KfdFence& fence, const KfdKernel& kernel) {
  constexpr uint32_t workgroups = 24;
  std::vector<uint32_t> original(4096 + 4);
  for (std::size_t i = 0; i < original.size(); ++i) original[i] = static_cast<uint32_t>(read_mix(i + 17));
  const auto reference = fingerprint(original);
  auto src = pool.allocate_shared_host(original.size() * 4);
  auto sink = pool.allocate_shared_host(workgroups * 16);
  auto args = pool.allocate_kernarg(sizeof(ReadArgs));
  if (!src || !sink || !args) return 1;
  std::printf("{\"repo_read_oracle\":[");
  bool first = true;
  for (const std::string name : {"legal", "lane-nonzero", "tail", "paired-bit-flip", "swapped-elements", "missed-read", "stale-output"}) {
    auto data = original;
    if (name == "lane-nonzero") data[4] ^= 1;
    if (name == "tail") data.back() ^= 1;
    if (name == "paired-bit-flip") { data[4] ^= 1; data[8] ^= 1; }
    if (name == "swapped-elements") std::swap(data[4], data[8]);
    std::memcpy(src->cpu_ptr(), data.data(), data.size() * 4);
    std::memset(sink->cpu_ptr(), 0xA5, workgroups * 16);
    ReadArgs value{src->gpu_va(), sink->gpu_va(), data.size() / 4 - (name == "missed-read" ? 1 : 0), workgroups, 0};
    std::memcpy(args->cpu_ptr(), &value, sizeof(value));
    if (name != "stale-output" && !dispatch(queue, fence, kernel, *args, workgroups)) return 1;
    auto actual = read_partials(*sink, workgroups);
    if ((actual == reference) != (name == "legal")) return 1;
    std::printf("%s{\"repo_case\":\"%s\",\"repo_actual\":", first ? "" : ",", name.c_str());
    print_pair(actual);
    std::printf(",\"repo_reference\":");
    print_pair(reference);
    std::printf("}");
    first = false;
  }
  std::printf("]}\n");
  return 0;
}

int acceptance_samples(const std::string& device_name, const std::string& placement, const std::string& op,
                       std::size_t bytes, std::size_t runs, uint32_t workgroups, KfdMemoryPool* pool,
                       KfdQueue* queue, KfdFence* fence, const KfdKernel* kernel) {
  if (bytes == 0 || bytes % 16 || bytes > 128 * 1024 * 1024 || runs < 10 || runs > 1000 ||
      workgroups == 0 || workgroups > 256) return 2;
  std::vector<uint32_t> a(bytes / 4), b(bytes / 4), expected(bytes / 4), output(bytes / 4);
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (op == "triad") {
      const float x = static_cast<float>(i % 257) / 256.0f, y = static_cast<float>(i % 127) / 128.0f;
      const float z = x + 2.0f * y;
      std::memcpy(&a[i], &x, 4); std::memcpy(&b[i], &y, 4); std::memcpy(&expected[i], &z, 4);
    } else {
      a[i] = static_cast<uint32_t>(read_mix(i + 17));
      b[i] = static_cast<uint32_t>(read_mix(i + 31));
      expected[i] = op == "write" ? 0x12345678u + static_cast<uint32_t>(i % 4) : a[i];
    }
  }
  const auto reference = fingerprint(expected);
  std::shared_ptr<KfdBuffer> src, second, dst, sink, args;
  if (device_name == "gpu") {
    auto allocate = [&](std::size_t size) { return placement == "coarse" ? pool->allocate_gpu_local(size) : pool->allocate_shared_host(size); };
    src = allocate(bytes); second = allocate(bytes); dst = allocate(bytes);
    sink = pool->allocate_shared_host(workgroups * 16);
    args = pool->allocate_kernarg(sizeof(TriadArgs));
    if (!src || !second || !dst || !sink || !args) return 1;
    const uint32_t flag = placement == "coarse" ? HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED : HSA_REGION_GLOBAL_FLAG_FINE_GRAINED;
    if (!(src->flags() & flag) || !(second->flags() & flag) || !(dst->flags() & flag)) return 1;
    if (!copy_memory(src->cpu_ptr(), a.data(), bytes) || !copy_memory(second->cpu_ptr(), b.data(), bytes)) return 1;
    if (op == "read") { ReadArgs v{src->gpu_va(), sink->gpu_va(), bytes / 16, workgroups, 0}; std::memcpy(args->cpu_ptr(), &v, sizeof(v)); }
    if (op == "write") { WriteArgs v{dst->gpu_va(), 0x12345678u, 0, bytes / 16, workgroups, 0}; std::memcpy(args->cpu_ptr(), &v, sizeof(v)); }
    if (op == "copy") { CopyArgs v{dst->gpu_va(), src->gpu_va(), bytes / 16, workgroups, 0}; std::memcpy(args->cpu_ptr(), &v, sizeof(v)); }
    if (op == "triad") { TriadArgs v{dst->gpu_va(), src->gpu_va(), second->gpu_va(), 2.0f, 0, bytes / 16, workgroups, 0}; std::memcpy(args->cpu_ptr(), &v, sizeof(v)); }
  } else if (device_name != "cpu" || placement != "host" || op != "read") return 2;
  for (std::size_t i = 0; i <= runs; ++i) {
    const auto start = std::chrono::steady_clock::now();
    std::array<uint64_t, 2> actual{};
    if (device_name == "cpu") {
      // Volatile reads prevent the compiler from reusing a prior fingerprint.
      const volatile uint32_t* data = a.data();
      for (std::size_t n = 0; n < a.size(); ++n) {
        const uint32_t word = data[n]; actual[0] += word; actual[1] += read_mix(word ^ read_mix(n));
      }
    } else if (!dispatch(*queue, *fence, *kernel, *args, workgroups)) return 1;
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    if (device_name == "gpu") {
      if (op == "read") actual = read_partials(*sink, workgroups);
      else { if (!copy_memory(output.data(), dst->cpu_ptr(), bytes)) return 1; actual = fingerprint(output); }
    }
    if (actual != reference) return 1;
    if (i == 0) continue; // One explicit warmup, not part of the sample set.
    std::printf("{\"repo_elapsed_ns\":%lld,\"repo_actual\":", static_cast<long long>(elapsed)); print_pair(actual);
    std::printf(",\"repo_reference\":"); print_pair(reference);
    std::printf(",\"repo_actual_pool\":\"%s\"}\n", placement.c_str());
  }
  return 0;
}
