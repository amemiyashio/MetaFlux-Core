#include "metaflux/compute/kernels/vulkan/dispatcher.hpp"
#include "metaflux/compute/kernels/vulkan/spirv_kernels_blob.hpp"

#include <array>
#include <cstring>
#include <memory>

namespace metaflux::compute::vulkan_uni {
namespace {

constexpr std::size_t kPackedArgBytes = 48U;

void pack_arg(std::uint8_t* dst, std::uint32_t kind, std::uint32_t subkind,
              std::uint32_t size_bytes, std::uint64_t value) noexcept {
  std::memset(dst, 0, kPackedArgBytes);
  std::memcpy(dst, &kind, sizeof(kind));
  std::memcpy(dst + 4U, &subkind, sizeof(subkind));
  std::memcpy(dst + 8U, &size_bytes, sizeof(size_bytes));
  std::memcpy(dst + 24U, &value, sizeof(value));
}

void pack_buf_ro(std::uint8_t* dst, mf_backend_memory_v1 mem) noexcept {
  pack_arg(dst, 1U, MF_BACKEND_ARG_BUFFER_ACCESS_RO, 8U, mem);
}

void pack_buf_wo(std::uint8_t* dst, mf_backend_memory_v1 mem) noexcept {
  pack_arg(dst, 1U, MF_BACKEND_ARG_BUFFER_ACCESS_WO, 8U, mem);
}

void pack_buf_rw(std::uint8_t* dst, mf_backend_memory_v1 mem) noexcept {
  pack_arg(dst, 1U, MF_BACKEND_ARG_BUFFER_ACCESS_RW, 8U, mem);
}

void pack_u32(std::uint8_t* dst, std::uint32_t val) noexcept {
  pack_arg(dst, 0U, 0U, 4U, static_cast<std::uint64_t>(val));
}

void pack_u64(std::uint8_t* dst, std::uint64_t val) noexcept {
  pack_arg(dst, 0U, 0U, 8U, val);
}

void pack_f32(std::uint8_t* dst, float val) noexcept {
  std::uint32_t bits = 0U;
  std::memcpy(&bits, &val, sizeof(bits));
  pack_arg(dst, 0U, 1U, 4U, static_cast<std::uint64_t>(bits));
}

std::uint32_t div_ceil(std::uint32_t n, std::uint32_t d) noexcept {
  return (n + d - 1U) / d;
}

class VulkanUniGemmExecutor final : public metaflux::operators::GemmExecutor {
public:
  metaflux::operators::OperatorStatus execute(const mf_gemm_descriptor_t& desc,
                                              mf_compute_context* context) override {
    if (context != nullptr) {
      return metaflux::operators::execute_context(metaflux::operators::TargetBackend::Vulkan,
                                                  MF_COMPUTE_GEMM, &desc, sizeof(desc), context);
    }
    if (desc.m == 0U || desc.n == 0U || desc.k == 0U || desc.a.device_address == 0U ||
        desc.b.device_address == 0U ||
        (desc.c.device_address == 0U && desc.d.device_address == 0U)) {
      return metaflux::operators::OperatorStatus::InvalidArgs;
    }
    return metaflux::operators::OperatorStatus::Unsupported;
  }
};

class VulkanUniFlashAttentionExecutor final : public metaflux::operators::FlashAttentionExecutor {
public:
  metaflux::operators::OperatorStatus execute(const mf_flash_attention_descriptor_t& desc,
                                              mf_compute_context* context) override {
    if (context != nullptr) {
      return metaflux::operators::execute_context(metaflux::operators::TargetBackend::Vulkan,
                                                  MF_COMPUTE_FLASH_ATTENTION, &desc, sizeof(desc),
                                                  context);
    }
    if (desc.batch_size == 0U || desc.num_heads_q == 0U || desc.num_heads_kv == 0U ||
        desc.seq_len_q == 0U || desc.seq_len_kv == 0U || desc.head_dim == 0U ||
        desc.head_dim > 128U) {
      return metaflux::operators::OperatorStatus::InvalidArgs;
    }
    return metaflux::operators::OperatorStatus::Unsupported;
  }
};

class VulkanUniAttentionExecutor final : public metaflux::operators::AttentionExecutor {
public:
  metaflux::operators::OperatorStatus execute(const mf_paged_attention_descriptor_t& desc,
                                              mf_compute_context* context) override {
    if (context != nullptr) {
      return metaflux::operators::execute_context(metaflux::operators::TargetBackend::Vulkan,
                                                  MF_COMPUTE_ATTENTION, &desc, sizeof(desc),
                                                  context);
    }
    if (desc.batch_size == 0U || desc.num_heads_q == 0U || desc.num_heads_kv == 0U ||
        desc.head_dim == 0U || desc.head_dim > 128U || (desc.head_dim & 3U) != 0U ||
        desc.block_size == 0U || desc.q_ptr == 0U || desc.k_cache_ptr == 0U ||
        desc.v_cache_ptr == 0U || desc.block_tables_ptr == 0U || desc.out_ptr == 0U) {
      return metaflux::operators::OperatorStatus::InvalidArgs;
    }
    return metaflux::operators::OperatorStatus::Unsupported;
  }
};

} // namespace

VulkanUniDispatcher::VulkanUniDispatcher(const mf_backend_api_v1* api,
                                         mf_backend_instance_v1 instance,
                                         std::uint32_t device_index,
                                         mf_backend_context_v1 context,
                                         mf_backend_queue_v1 queue) noexcept
    : api_(api), instance_(instance), device_index_(device_index), context_(context),
      queue_(queue) {
  caps_.struct_size = static_cast<std::uint32_t>(sizeof(caps_));
  if (api_ != nullptr) {
    uni_ext_ = mf_backend_find_vulkan_uni_ext_v1(api_);
    if (uni_ext_ != nullptr && uni_ext_->query_device_caps != nullptr) {
      (void)uni_ext_->query_device_caps(instance_, device_index_, &caps_);
    }
  }
}

VulkanUniDispatcher::~VulkanUniDispatcher() noexcept {
  if (api_ != nullptr && api_->unload_module != nullptr && instance_ != 0U) {
    for (const auto& [name, mod] : modules_) {
      if (mod != 0U) {
        api_->unload_module(instance_, mod);
      }
    }
  }
  modules_.clear();
}

mf_backend_status_v1 VulkanUniDispatcher::get_or_load_module(std::string_view kernel_name,
                                                             mf_backend_module_v1& out_mod) noexcept {
  return get_or_load_module_spec(kernel_name, {}, out_mod);
}

mf_backend_status_v1
VulkanUniDispatcher::get_or_load_module_spec(std::string_view kernel_name,
                                             std::span<const SpecConstEntry> spec_consts,
                                             mf_backend_module_v1& out_mod) noexcept {
  out_mod = 0U;
  if (api_ == nullptr || api_->load_module == nullptr || instance_ == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  try {
    std::string key(kernel_name);
    for (const auto& sc : spec_consts) {
      key.push_back('#');
      key += std::to_string(sc.constant_id);
      key.push_back('=');
      key += std::to_string(sc.value_u32);
    }
    const auto it = modules_.find(key);
    if (it != modules_.end()) {
      out_mod = it->second;
      return MF_BACKEND_SUCCESS;
    }
    const auto artifact = find_embedded_kernel(kernel_name);
    if (artifact.empty()) {
      return MF_BACKEND_UNSUPPORTED;
    }
    const std::uint8_t* load_ptr = artifact.data();
    std::size_t load_size = artifact.size();
    std::vector<std::uint8_t> stamped;
    if (!spec_consts.empty()) {
      if (!stamp_mfspv2_spec_consts(artifact, spec_consts, stamped)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      load_ptr = stamped.data();
      load_size = stamped.size();
    }
    mf_backend_module_v1 mod = 0U;
    const auto st = api_->load_module(instance_, device_index_, load_ptr, load_size, &mod);
    if (st != MF_BACKEND_SUCCESS || mod == 0U) {
      return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_COMPILATION_FAILED;
    }
    modules_.emplace(std::move(key), mod);
    out_mod = mod;
    return MF_BACKEND_SUCCESS;
  } catch (...) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
}

mf_backend_status_v1 VulkanUniDispatcher::elementwise_add_i32(mf_backend_memory_v1 dst,
                                                              mf_backend_memory_v1 lhs,
                                                              mf_backend_memory_v1 rhs,
                                                              std::uint32_t n,
                                                              mf_backend_event_v1 ev) noexcept {
  if (n == 0U) {
    return MF_BACKEND_SUCCESS;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("elementwise_add_i32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 4U * kPackedArgBytes> args{};
  pack_buf_wo(args.data() + 0U * kPackedArgBytes, dst);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, lhs);
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, rhs);
  pack_u32(args.data() + 3U * kPackedArgBytes, n);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(n, 256U);
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::silu_mul_f32(mf_backend_memory_v1 dst,
                                                       mf_backend_memory_v1 gate,
                                                       mf_backend_memory_v1 up, std::uint32_t n,
                                                       mf_backend_event_v1 ev) noexcept {
  if (n == 0U) {
    return MF_BACKEND_SUCCESS;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("silu_mul_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 4U * kPackedArgBytes> args{};
  pack_buf_wo(args.data() + 0U * kPackedArgBytes, dst);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, gate);
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, up);
  pack_u32(args.data() + 3U * kPackedArgBytes, n);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(div_ceil(n, 4U), 256U);
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::rmsnorm_f32(mf_backend_memory_v1 dst,
                                                      mf_backend_memory_v1 x,
                                                      mf_backend_memory_v1 weight,
                                                      std::uint32_t rows, std::uint32_t cols,
                                                      float eps, mf_backend_event_v1 ev) noexcept {
  if (rows == 0U || cols == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("rmsnorm_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 6U * kPackedArgBytes> args{};
  pack_buf_wo(args.data() + 0U * kPackedArgBytes, dst);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, x);
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, weight);
  pack_u32(args.data() + 3U * kPackedArgBytes, rows);
  pack_u32(args.data() + 4U * kPackedArgBytes, cols);
  pack_f32(args.data() + 5U * kPackedArgBytes, eps);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = rows;
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::rope_f32(mf_backend_memory_v1 dst,
                                                   mf_backend_memory_v1 src, std::uint32_t seq_len,
                                                   std::uint32_t num_heads, std::uint32_t head_dim,
                                                   std::uint32_t pos_offset, float theta_base,
                                                   mf_backend_event_v1 ev) noexcept {
  if (seq_len == 0U || num_heads == 0U || head_dim == 0U || (head_dim & 1U) != 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("rope_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 7U * kPackedArgBytes> args{};
  pack_buf_wo(args.data() + 0U * kPackedArgBytes, dst);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, src);
  pack_u32(args.data() + 2U * kPackedArgBytes, seq_len);
  pack_u32(args.data() + 3U * kPackedArgBytes, num_heads);
  pack_u32(args.data() + 4U * kPackedArgBytes, head_dim);
  pack_u32(args.data() + 5U * kPackedArgBytes, pos_offset);
  pack_f32(args.data() + 6U * kPackedArgBytes, theta_base);

  const std::uint32_t total_pairs = seq_len * num_heads * (head_dim >> 1U);
  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(total_pairs, 256U);
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::gemm_coopmat_fp16(mf_backend_memory_v1 a_f16,
                                                            mf_backend_memory_v1 b_f16,
                                                            mf_backend_memory_v1 d_f32,
                                                            std::uint32_t m, std::uint32_t n,
                                                            std::uint32_t k, float alpha,
                                                            mf_backend_event_v1 ev) noexcept {
  if (m == 0U || n == 0U || k == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (!supports_coopmat_fp16()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("gemm_coopmat_fp16", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 11U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, a_f16);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, b_f16);
  pack_buf_wo(args.data() + 2U * kPackedArgBytes, d_f32);
  pack_u32(args.data() + 3U * kPackedArgBytes, m);
  pack_u32(args.data() + 4U * kPackedArgBytes, n);
  pack_u32(args.data() + 5U * kPackedArgBytes, k);
  pack_f32(args.data() + 6U * kPackedArgBytes, alpha);
  pack_u32(args.data() + 7U * kPackedArgBytes, n);
  pack_u32(args.data() + 8U * kPackedArgBytes, 0U);
  pack_u32(args.data() + 9U * kPackedArgBytes, k);
  pack_u32(args.data() + 10U * kPackedArgBytes, 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(n, 128U);
  launch.grid[1] = div_ceil(m, 64U);
  launch.grid[2] = 1U;
  launch.block[0] = 128U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::gemm_tiled_f32(mf_backend_memory_v1 a_f32,
                                                         mf_backend_memory_v1 b_f32,
                                                         mf_backend_memory_v1 d_f32,
                                                         std::uint32_t m, std::uint32_t n,
                                                         std::uint32_t k, float alpha,
                                                         mf_backend_event_v1 ev) noexcept {
  if (m == 0U || n == 0U || k == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("gemm_tiled_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 7U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, a_f32);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, b_f32);
  pack_buf_wo(args.data() + 2U * kPackedArgBytes, d_f32);
  pack_u32(args.data() + 3U * kPackedArgBytes, m);
  pack_u32(args.data() + 4U * kPackedArgBytes, n);
  pack_u32(args.data() + 5U * kPackedArgBytes, k);
  pack_f32(args.data() + 6U * kPackedArgBytes, alpha);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(n, 64U);
  launch.grid[1] = div_ceil(m, 64U);
  launch.grid[2] = 1U;
  launch.block[0] = 16U;
  launch.block[1] = 16U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::gemv_w4_f32(mf_backend_memory_v1 w_q4,
                                                      mf_backend_memory_v1 scales,
                                                      mf_backend_memory_v1 x,
                                                      mf_backend_memory_v1 y, std::uint32_t n,
                                                      std::uint32_t k,
                                                      mf_backend_event_v1 ev) noexcept {
  if (n == 0U || k == 0U || (k & 31U) != 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  constexpr std::array<SpecConstEntry, 1> kSpec = {{{0U, 0U}}};
  const auto st = get_or_load_module_spec("gemv_w4", kSpec, mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 6U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, w_q4);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, scales);
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, x);
  pack_buf_wo(args.data() + 3U * kPackedArgBytes, y);
  pack_u32(args.data() + 4U * kPackedArgBytes, n);
  pack_u32(args.data() + 5U * kPackedArgBytes, k);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(n, 8U);
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 128U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::gemv_w4_f16s(mf_backend_memory_v1 w_q4,
                                                       mf_backend_memory_v1 scales_f16,
                                                       mf_backend_memory_v1 x,
                                                       mf_backend_memory_v1 y, std::uint32_t n,
                                                       std::uint32_t k,
                                                       mf_backend_event_v1 ev) noexcept {
  if (n == 0U || k == 0U || (k & 31U) != 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if ((caps_.capability_flags & (MF_VULKAN_UNI_CAP_STORAGE_16BIT | MF_VULKAN_UNI_CAP_FLOAT16)) !=
      (MF_VULKAN_UNI_CAP_STORAGE_16BIT | MF_VULKAN_UNI_CAP_FLOAT16)) {
    return MF_BACKEND_UNSUPPORTED;
  }
  mf_backend_module_v1 mod = 0U;
  constexpr std::array<SpecConstEntry, 1> kSpec = {{{0U, 1U}}};
  const auto st = get_or_load_module_spec("gemv_w4", kSpec, mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 6U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, w_q4);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, scales_f16);
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, x);
  pack_buf_wo(args.data() + 3U * kPackedArgBytes, y);
  pack_u32(args.data() + 4U * kPackedArgBytes, n);
  pack_u32(args.data() + 5U * kPackedArgBytes, k);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(n, 8U);
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 128U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::flash_attention_v2(
    mf_backend_memory_v1 q, mf_backend_memory_v1 k, mf_backend_memory_v1 v, mf_backend_memory_v1 o,
    std::uint32_t batch, std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t seq_q,
    std::uint32_t seq_kv, std::uint32_t head_dim, float scale, bool is_causal,
    mf_backend_event_v1 ev) noexcept {
  if (batch == 0U || num_q_heads == 0U || num_kv_heads == 0U || seq_q == 0U || seq_kv == 0U ||
      head_dim == 0U || head_dim > 128U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("flash_attention_v2", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 12U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, q);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, k);
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, v);
  pack_buf_wo(args.data() + 3U * kPackedArgBytes, o);
  pack_u32(args.data() + 4U * kPackedArgBytes, batch);
  pack_u32(args.data() + 5U * kPackedArgBytes, num_q_heads);
  pack_u32(args.data() + 6U * kPackedArgBytes, num_kv_heads);
  pack_u32(args.data() + 7U * kPackedArgBytes, seq_q);
  pack_u32(args.data() + 8U * kPackedArgBytes, seq_kv);
  pack_u32(args.data() + 9U * kPackedArgBytes, head_dim);
  pack_f32(args.data() + 10U * kPackedArgBytes, scale);
  pack_u32(args.data() + 11U * kPackedArgBytes, is_causal ? 1U : 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(seq_q, 16U);
  launch.grid[1] = num_q_heads;
  launch.grid[2] = batch;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::flash_attention_v2_coopmat_fp16(
    mf_backend_memory_v1 q_f16, mf_backend_memory_v1 k_f16, mf_backend_memory_v1 v_f16,
    mf_backend_memory_v1 o_f32, std::uint32_t batch, std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads, std::uint32_t seq_q, std::uint32_t seq_kv, std::uint32_t head_dim,
    float scale, bool is_causal, mf_backend_event_v1 ev) noexcept {
  if (batch == 0U || num_q_heads == 0U || num_kv_heads == 0U || seq_q == 0U || seq_kv == 0U ||
      (head_dim != 64U && head_dim != 128U)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (!supports_coopmat_fp16()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("flash_attention_v2_coopmat_fp16", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 12U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, q_f16);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, k_f16);
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, v_f16);
  pack_buf_wo(args.data() + 3U * kPackedArgBytes, o_f32);
  pack_u32(args.data() + 4U * kPackedArgBytes, batch);
  pack_u32(args.data() + 5U * kPackedArgBytes, num_q_heads);
  pack_u32(args.data() + 6U * kPackedArgBytes, num_kv_heads);
  pack_u32(args.data() + 7U * kPackedArgBytes, seq_q);
  pack_u32(args.data() + 8U * kPackedArgBytes, seq_kv);
  pack_u32(args.data() + 9U * kPackedArgBytes, head_dim);
  pack_f32(args.data() + 10U * kPackedArgBytes, scale);
  pack_u32(args.data() + 11U * kPackedArgBytes, is_causal ? 1U : 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(seq_q, 64U);
  launch.grid[1] = num_q_heads;
  launch.grid[2] = batch;
  launch.block[0] = 128U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::stream_triad_f32(mf_backend_memory_v1 dst,
                                                           mf_backend_memory_v1 a,
                                                           mf_backend_memory_v1 b,
                                                           std::uint32_t n_vec4, float scalar,
                                                           mf_backend_event_v1 ev) noexcept {
  if (n_vec4 == 0U) {
    return MF_BACKEND_SUCCESS;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("stream_triad_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 5U * kPackedArgBytes> args{};
  pack_buf_wo(args.data() + 0U * kPackedArgBytes, dst);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, a);
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, b);
  pack_u32(args.data() + 3U * kPackedArgBytes, n_vec4);
  pack_f32(args.data() + 4U * kPackedArgBytes, scalar);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(n_vec4, 256U);
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::fma_ilp16_f32(mf_backend_memory_v1 out_buf,
                                                        std::uint32_t workgroups,
                                                        std::uint32_t iters, float alpha,
                                                        float beta,
                                                        mf_backend_event_v1 ev) noexcept {
  if (workgroups == 0U || iters == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("fma_ilp16_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 4U * kPackedArgBytes> args{};
  pack_buf_wo(args.data() + 0U * kPackedArgBytes, out_buf);
  pack_u32(args.data() + 1U * kPackedArgBytes, iters);
  pack_f32(args.data() + 2U * kPackedArgBytes, alpha);
  pack_f32(args.data() + 3U * kPackedArgBytes, beta);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = workgroups;
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::sample_fixed_f32(
    mf_backend_memory_v1 out_tokens, mf_backend_memory_v1 out_logprobs, mf_backend_memory_v1 probs,
    mf_backend_memory_v1 seeds, mf_backend_memory_v1 positions, std::uint64_t probs_stride,
    std::uint32_t vocab, std::uint32_t rows, std::uint32_t stream_kind,
    mf_backend_event_v1 ev) noexcept {
  if (rows == 0U || vocab == 0U || probs_stride < static_cast<std::uint64_t>(vocab) * 4ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("ggml_sample_fixed_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 10U * kPackedArgBytes> args{};
  pack_buf_wo(args.data() + 0U * kPackedArgBytes, out_tokens);
  if (out_logprobs != 0U) {
    pack_buf_wo(args.data() + 1U * kPackedArgBytes, out_logprobs);
  } else {
    pack_u64(args.data() + 1U * kPackedArgBytes, 0ULL);
  }
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, probs);
  pack_buf_ro(args.data() + 3U * kPackedArgBytes, seeds);
  pack_buf_ro(args.data() + 4U * kPackedArgBytes, positions);
  pack_u64(args.data() + 5U * kPackedArgBytes, probs_stride);
  pack_u32(args.data() + 6U * kPackedArgBytes, vocab);
  pack_u32(args.data() + 7U * kPackedArgBytes, rows);
  pack_u32(args.data() + 8U * kPackedArgBytes, stream_kind);
  pack_u32(args.data() + 9U * kPackedArgBytes, 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = 1U;
  launch.grid[1] = rows;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::rejection_sample_f32(
    mf_backend_memory_v1 out_tokens, mf_backend_memory_v1 out_accepted,
    mf_backend_memory_v1 target_probs, mf_backend_memory_v1 draft_probs,
    mf_backend_memory_v1 draft_tokens, mf_backend_memory_v1 seeds, mf_backend_memory_v1 positions,
    std::uint64_t probs_stride, std::uint32_t vocab, std::uint32_t rows,
    mf_backend_event_v1 ev) noexcept {
  if (rows == 0U || vocab == 0U || probs_stride < static_cast<std::uint64_t>(vocab) * 4ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("ggml_rejection_sample_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 10U * kPackedArgBytes> args{};
  pack_buf_wo(args.data() + 0U * kPackedArgBytes, out_tokens);
  if (out_accepted != 0U) {
    pack_buf_wo(args.data() + 1U * kPackedArgBytes, out_accepted);
  } else {
    pack_u64(args.data() + 1U * kPackedArgBytes, 0ULL);
  }
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, target_probs);
  pack_buf_ro(args.data() + 3U * kPackedArgBytes, draft_probs);
  pack_buf_ro(args.data() + 4U * kPackedArgBytes, draft_tokens);
  pack_buf_ro(args.data() + 5U * kPackedArgBytes, seeds);
  pack_buf_ro(args.data() + 6U * kPackedArgBytes, positions);
  pack_u64(args.data() + 7U * kPackedArgBytes, probs_stride);
  pack_u32(args.data() + 8U * kPackedArgBytes, vocab);
  pack_u32(args.data() + 9U * kPackedArgBytes, rows);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = 1U;
  launch.grid[1] = rows;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::paged_attention_f16(
    mf_backend_memory_v1 q_f16, mf_backend_memory_v1 k_cache_f16, mf_backend_memory_v1 v_cache_f16,
    mf_backend_memory_v1 block_tables_u32, mf_backend_memory_v1 context_lens_u32,
    mf_backend_memory_v1 out_f32, std::uint32_t batch_size, std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t block_size,
    std::uint32_t block_table_stride, float sm_scale, mf_backend_event_v1 ev,
    mf_backend_memory_v1 sinks_f32) noexcept {
  if (batch_size == 0U || num_q_heads == 0U || num_kv_heads == 0U || head_dim == 0U ||
      head_dim > 128U || (head_dim & 3U) != 0U || block_size == 0U || block_table_stride == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("paged_attention_f16", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 15U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, q_f16);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, k_cache_f16);
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, v_cache_f16);
  pack_buf_ro(args.data() + 3U * kPackedArgBytes, block_tables_u32);
  pack_buf_ro(args.data() + 4U * kPackedArgBytes, context_lens_u32);
  pack_buf_wo(args.data() + 5U * kPackedArgBytes, out_f32);
  if (sinks_f32 != 0U) {
    pack_buf_ro(args.data() + 6U * kPackedArgBytes, sinks_f32);
  } else {
    pack_u64(args.data() + 6U * kPackedArgBytes, 0ULL);
  }
  pack_u32(args.data() + 7U * kPackedArgBytes, batch_size);
  pack_u32(args.data() + 8U * kPackedArgBytes, num_q_heads);
  pack_u32(args.data() + 9U * kPackedArgBytes, num_kv_heads);
  pack_u32(args.data() + 10U * kPackedArgBytes, head_dim);
  pack_u32(args.data() + 11U * kPackedArgBytes, block_size);
  pack_u32(args.data() + 12U * kPackedArgBytes, block_table_stride);
  pack_f32(args.data() + 13U * kPackedArgBytes, sm_scale);
  pack_u32(args.data() + 14U * kPackedArgBytes, (sinks_f32 != 0U) ? 1U : 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = num_q_heads;
  launch.grid[1] = batch_size;
  launch.grid[2] = 1U;
  launch.block[0] = 128U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::gemm_fp8_mxfp4_group32(
    mf_backend_memory_v1 a_f16, mf_backend_memory_v1 b_quant, mf_backend_memory_v1 scales,
    mf_backend_memory_v1 d_f32, std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t quant_format, float alpha, mf_backend_event_v1 ev) noexcept {
  if (m == 0U || n == 0U || k == 0U || (k & 31U) != 0U || quant_format > kQuantFormatMxfp4Ue8M0) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (!supports_coopmat_fp16()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const std::array<SpecConstEntry, 1> spec = {SpecConstEntry{0U, quant_format}};
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module_spec("gemm_fp8_mxfp4_group32", spec, mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 8U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, a_f16);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, b_quant);
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, scales);
  pack_buf_wo(args.data() + 3U * kPackedArgBytes, d_f32);
  pack_u32(args.data() + 4U * kPackedArgBytes, m);
  pack_u32(args.data() + 5U * kPackedArgBytes, n);
  pack_u32(args.data() + 6U * kPackedArgBytes, k);
  pack_f32(args.data() + 7U * kPackedArgBytes, alpha);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(n, 64U);
  launch.grid[1] = div_ceil(m, 32U);
  launch.grid[2] = 1U;
  launch.block[0] = 128U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::moe_grouped_gemm_f16(
    mf_backend_memory_v1 a_f16, mf_backend_memory_v1 b_experts_f16, mf_backend_memory_v1 out_f32,
    mf_backend_memory_v1 expert_offsets_u32, mf_backend_memory_v1 token_indices_u32,
    mf_backend_memory_v1 token_weights_f32, std::uint32_t num_experts,
    std::uint32_t max_tokens_per_expert, std::uint32_t n, std::uint32_t k,
    mf_backend_event_v1 ev) noexcept {
  if (num_experts == 0U || max_tokens_per_expert == 0U || n == 0U || k == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (!supports_coopmat_fp16()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("moe_grouped_gemm_f16", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 10U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, a_f16);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, b_experts_f16);
  pack_buf_wo(args.data() + 2U * kPackedArgBytes, out_f32);
  pack_buf_ro(args.data() + 3U * kPackedArgBytes, expert_offsets_u32);
  pack_buf_ro(args.data() + 4U * kPackedArgBytes, token_indices_u32);
  if (token_weights_f32 != 0U) {
    pack_buf_ro(args.data() + 5U * kPackedArgBytes, token_weights_f32);
  } else {
    pack_u64(args.data() + 5U * kPackedArgBytes, 0ULL);
  }
  pack_u32(args.data() + 6U * kPackedArgBytes, num_experts);
  pack_u32(args.data() + 7U * kPackedArgBytes, n);
  pack_u32(args.data() + 8U * kPackedArgBytes, k);
  pack_u32(args.data() + 9U * kPackedArgBytes, 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(n, 64U);
  launch.grid[1] = div_ceil(max_tokens_per_expert, 32U);
  launch.grid[2] = num_experts;
  launch.block[0] = 128U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::kv_quant_v41(
    mf_backend_memory_v1 src_ckv_f32, mf_backend_memory_v1 src_kpe_f32,
    mf_backend_memory_v1 dst_kv_bytes, mf_backend_memory_v1 slot_mapping_i32,
    std::uint32_t n_tokens, std::uint32_t token_stride_bytes, std::uint32_t kpe_offset_bytes,
    std::uint32_t kv_format, mf_backend_event_v1 ev) noexcept {
  const std::uint32_t min_stride = (kv_format == kKvFormatV41Fp8) ? 528U : 288U;
  if (n_tokens == 0U || kv_format > kKvFormatV41Fp4 || token_stride_bytes < min_stride) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::array<SpecConstEntry, 1> spec = {SpecConstEntry{0U, kv_format}};
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module_spec("kv_quant_v41", spec, mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 8U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, src_ckv_f32);
  if (src_kpe_f32 != 0U) {
    pack_buf_ro(args.data() + 1U * kPackedArgBytes, src_kpe_f32);
  } else {
    pack_u64(args.data() + 1U * kPackedArgBytes, 0ULL);
  }
  pack_buf_wo(args.data() + 2U * kPackedArgBytes, dst_kv_bytes);
  if (slot_mapping_i32 != 0U) {
    pack_buf_ro(args.data() + 3U * kPackedArgBytes, slot_mapping_i32);
  } else {
    pack_u64(args.data() + 3U * kPackedArgBytes, 0ULL);
  }
  pack_u32(args.data() + 4U * kPackedArgBytes, n_tokens);
  pack_u32(args.data() + 5U * kPackedArgBytes, token_stride_bytes);
  pack_u32(args.data() + 6U * kPackedArgBytes, kpe_offset_bytes);
  pack_u32(args.data() + 7U * kPackedArgBytes, 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = n_tokens;
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 128U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::mla_decode_v41(
    mf_backend_memory_v1 q_nope_f32, mf_backend_memory_v1 q_pe_f32,
    mf_backend_memory_v1 kv_cache_bytes, mf_backend_memory_v1 block_tables_i32,
    mf_backend_memory_v1 context_lens_i32, mf_backend_memory_v1 out_f32,
    mf_backend_memory_v1 sinks_f32, std::uint32_t batch_size, std::uint32_t num_heads,
    std::uint32_t default_seq_kv, std::uint32_t block_size, std::uint32_t block_table_stride,
    std::uint32_t token_stride_bytes, std::uint32_t kpe_offset_bytes, float sm_scale,
    std::uint32_t kv_format, mf_backend_event_v1 ev) noexcept {
  const std::uint32_t min_stride = (kv_format == kKvFormatV41Fp8) ? 528U : 288U;
  if (batch_size == 0U || num_heads == 0U || kv_format > kKvFormatV41Fp4 ||
      token_stride_bytes < min_stride || (block_tables_i32 != 0U && block_size == 0U)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::array<SpecConstEntry, 1> spec = {SpecConstEntry{0U, kv_format}};
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module_spec("mla_decode_v41", spec, mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 16U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, q_nope_f32);
  if (q_pe_f32 != 0U) {
    pack_buf_ro(args.data() + 1U * kPackedArgBytes, q_pe_f32);
  } else {
    pack_u64(args.data() + 1U * kPackedArgBytes, 0ULL);
  }
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, kv_cache_bytes);
  if (block_tables_i32 != 0U) {
    pack_buf_ro(args.data() + 3U * kPackedArgBytes, block_tables_i32);
  } else {
    pack_u64(args.data() + 3U * kPackedArgBytes, 0ULL);
  }
  if (context_lens_i32 != 0U) {
    pack_buf_ro(args.data() + 4U * kPackedArgBytes, context_lens_i32);
  } else {
    pack_u64(args.data() + 4U * kPackedArgBytes, 0ULL);
  }
  pack_buf_wo(args.data() + 5U * kPackedArgBytes, out_f32);
  if (sinks_f32 != 0U) {
    pack_buf_ro(args.data() + 6U * kPackedArgBytes, sinks_f32);
  } else {
    pack_u64(args.data() + 6U * kPackedArgBytes, 0ULL);
  }
  pack_u32(args.data() + 7U * kPackedArgBytes, batch_size);
  pack_u32(args.data() + 8U * kPackedArgBytes, num_heads);
  pack_u32(args.data() + 9U * kPackedArgBytes, default_seq_kv);
  pack_u32(args.data() + 10U * kPackedArgBytes, block_size);
  pack_u32(args.data() + 11U * kPackedArgBytes, block_table_stride);
  pack_u32(args.data() + 12U * kPackedArgBytes, token_stride_bytes);
  pack_u32(args.data() + 13U * kPackedArgBytes, kpe_offset_bytes);
  pack_f32(args.data() + 14U * kPackedArgBytes, sm_scale);
  pack_u32(args.data() + 15U * kPackedArgBytes, 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = num_heads;
  launch.grid[1] = batch_size;
  launch.grid[2] = 1U;
  launch.block[0] = 128U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::deep_select_topk_f32(
    mf_backend_memory_v1 src_f32, mf_backend_memory_v1 dst_idx_i32,
    mf_backend_memory_v1 dst_vals_f32, std::uint32_t rows, std::uint32_t cols, std::uint32_t k,
    std::uint32_t src_stride_elems, std::uint32_t dst_stride_elems, std::uint32_t flags,
    mf_backend_event_v1 ev) noexcept {
  if (rows == 0U || cols == 0U || k == 0U || k > cols || src_stride_elems < cols ||
      dst_stride_elems < k) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("deep_select_topk_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 9U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, src_f32);
  pack_buf_wo(args.data() + 1U * kPackedArgBytes, dst_idx_i32);
  if (dst_vals_f32 != 0U) {
    pack_buf_wo(args.data() + 2U * kPackedArgBytes, dst_vals_f32);
  } else {
    pack_u64(args.data() + 2U * kPackedArgBytes, 0ULL);
  }
  pack_u32(args.data() + 3U * kPackedArgBytes, rows);
  pack_u32(args.data() + 4U * kPackedArgBytes, cols);
  pack_u32(args.data() + 5U * kPackedArgBytes, k);
  pack_u32(args.data() + 6U * kPackedArgBytes, src_stride_elems);
  pack_u32(args.data() + 7U * kPackedArgBytes, dst_stride_elems);
  pack_u32(args.data() + 8U * kPackedArgBytes, flags);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = rows;
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::moe_topk_router_f32(
    mf_backend_memory_v1 logits_f32, mf_backend_memory_v1 correction_bias_f32,
    mf_backend_memory_v1 topk_ids_i32, mf_backend_memory_v1 topk_weights_f32,
    mf_backend_memory_v1 expert_counts_u32, std::uint32_t num_tokens, std::uint32_t num_experts,
    std::uint32_t top_k, std::uint32_t flags, float routed_scaling_factor,
    mf_backend_event_v1 ev) noexcept {
  if (num_tokens == 0U || num_experts == 0U || num_experts > 256U || top_k == 0U ||
      top_k > num_experts) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("moe_topk_router_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 11U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, logits_f32);
  if (correction_bias_f32 != 0U) {
    pack_buf_ro(args.data() + 1U * kPackedArgBytes, correction_bias_f32);
  } else {
    pack_u64(args.data() + 1U * kPackedArgBytes, 0ULL);
  }
  pack_buf_wo(args.data() + 2U * kPackedArgBytes, topk_ids_i32);
  pack_buf_wo(args.data() + 3U * kPackedArgBytes, topk_weights_f32);
  if (expert_counts_u32 != 0U) {
    pack_buf_rw(args.data() + 4U * kPackedArgBytes, expert_counts_u32);
  } else {
    pack_u64(args.data() + 4U * kPackedArgBytes, 0ULL);
  }
  pack_u32(args.data() + 5U * kPackedArgBytes, num_tokens);
  pack_u32(args.data() + 6U * kPackedArgBytes, num_experts);
  pack_u32(args.data() + 7U * kPackedArgBytes, top_k);
  pack_u32(args.data() + 8U * kPackedArgBytes, flags);
  pack_f32(args.data() + 9U * kPackedArgBytes, routed_scaling_factor);
  pack_u32(args.data() + 10U * kPackedArgBytes, 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = num_tokens;
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::moe_permute_tokens(
    mf_backend_memory_v1 topk_ids_i32, mf_backend_memory_v1 topk_weights_f32,
    mf_backend_memory_v1 expert_offsets_u32, mf_backend_memory_v1 token_indices_u32,
    mf_backend_memory_v1 perm_weights_f32, mf_backend_memory_v1 scatter_map_u32,
    std::uint32_t num_tokens, std::uint32_t num_experts, std::uint32_t top_k,
    mf_backend_event_v1 ev) noexcept {
  if (num_tokens == 0U || num_experts == 0U || num_experts > 256U || top_k == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("moe_permute_tokens", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 10U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, topk_ids_i32);
  if (topk_weights_f32 != 0U) {
    pack_buf_ro(args.data() + 1U * kPackedArgBytes, topk_weights_f32);
  } else {
    pack_u64(args.data() + 1U * kPackedArgBytes, 0ULL);
  }
  pack_buf_wo(args.data() + 2U * kPackedArgBytes, expert_offsets_u32);
  pack_buf_wo(args.data() + 3U * kPackedArgBytes, token_indices_u32);
  if (perm_weights_f32 != 0U) {
    pack_buf_wo(args.data() + 4U * kPackedArgBytes, perm_weights_f32);
  } else {
    pack_u64(args.data() + 4U * kPackedArgBytes, 0ULL);
  }
  if (scatter_map_u32 != 0U) {
    pack_buf_wo(args.data() + 5U * kPackedArgBytes, scatter_map_u32);
  } else {
    pack_u64(args.data() + 5U * kPackedArgBytes, 0ULL);
  }
  pack_u32(args.data() + 6U * kPackedArgBytes, num_tokens);
  pack_u32(args.data() + 7U * kPackedArgBytes, num_experts);
  pack_u32(args.data() + 8U * kPackedArgBytes, top_k);
  pack_u32(args.data() + 9U * kPackedArgBytes, 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = 1U;
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::moe_grouped_gemm_quant(
    mf_backend_memory_v1 a_f16, mf_backend_memory_v1 b_experts_quant, mf_backend_memory_v1 b_scales,
    mf_backend_memory_v1 out_f32, mf_backend_memory_v1 expert_offsets_u32,
    mf_backend_memory_v1 token_indices_u32, mf_backend_memory_v1 token_weights_f32,
    mf_backend_memory_v1 task_table_uvec2, std::uint32_t num_experts,
    std::uint32_t max_tokens_per_expert, std::uint32_t num_tasks, std::uint32_t n, std::uint32_t k,
    std::uint32_t quant_format, mf_backend_event_v1 ev) noexcept {
  if (num_experts == 0U || n == 0U || k == 0U || (k & 31U) != 0U ||
      quant_format > kMoeQuantMxfp4 ||
      (task_table_uvec2 == 0U && max_tokens_per_expert == 0U) ||
      (task_table_uvec2 != 0U && num_tasks == 0U)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (!supports_coopmat_fp16()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const std::array<SpecConstEntry, 1> spec = {SpecConstEntry{0U, quant_format}};
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module_spec("moe_grouped_gemm_quant", spec, mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 12U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, a_f16);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, b_experts_quant);
  pack_buf_ro(args.data() + 2U * kPackedArgBytes, b_scales);
  pack_buf_wo(args.data() + 3U * kPackedArgBytes, out_f32);
  pack_buf_ro(args.data() + 4U * kPackedArgBytes, expert_offsets_u32);
  pack_buf_ro(args.data() + 5U * kPackedArgBytes, token_indices_u32);
  if (token_weights_f32 != 0U) {
    pack_buf_ro(args.data() + 6U * kPackedArgBytes, token_weights_f32);
  } else {
    pack_u64(args.data() + 6U * kPackedArgBytes, 0ULL);
  }
  if (task_table_uvec2 != 0U) {
    pack_buf_ro(args.data() + 7U * kPackedArgBytes, task_table_uvec2);
  } else {
    pack_u64(args.data() + 7U * kPackedArgBytes, 0ULL);
  }
  pack_u32(args.data() + 8U * kPackedArgBytes, num_experts);
  pack_u32(args.data() + 9U * kPackedArgBytes, num_tasks);
  pack_u32(args.data() + 10U * kPackedArgBytes, n);
  pack_u32(args.data() + 11U * kPackedArgBytes, k);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(n, 64U);
  if (task_table_uvec2 != 0U) {
    launch.grid[1] = num_tasks;
    launch.grid[2] = 1U;
  } else {
    launch.grid[1] = div_ceil(max_tokens_per_expert, 32U);
    launch.grid[2] = num_experts;
  }
  launch.block[0] = 128U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::moe_unpermute_combine_f32(
    mf_backend_memory_v1 expert_out_f32, mf_backend_memory_v1 scatter_map_u32,
    mf_backend_memory_v1 weights_f32, mf_backend_memory_v1 shared_out_f32,
    mf_backend_memory_v1 dst_f32, std::uint32_t num_tokens, std::uint32_t hidden,
    std::uint32_t top_k, mf_backend_event_v1 ev) noexcept {
  if (num_tokens == 0U || hidden == 0U || top_k == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("moe_unpermute_combine_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 9U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, expert_out_f32);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, scatter_map_u32);
  if (weights_f32 != 0U) {
    pack_buf_ro(args.data() + 2U * kPackedArgBytes, weights_f32);
  } else {
    pack_u64(args.data() + 2U * kPackedArgBytes, 0ULL);
  }
  if (shared_out_f32 != 0U) {
    pack_buf_ro(args.data() + 3U * kPackedArgBytes, shared_out_f32);
  } else {
    pack_u64(args.data() + 3U * kPackedArgBytes, 0ULL);
  }
  pack_buf_wo(args.data() + 4U * kPackedArgBytes, dst_f32);
  pack_u32(args.data() + 5U * kPackedArgBytes, num_tokens);
  pack_u32(args.data() + 6U * kPackedArgBytes, hidden);
  pack_u32(args.data() + 7U * kPackedArgBytes, top_k);
  pack_u32(args.data() + 8U * kPackedArgBytes, 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(hidden, 256U);
  launch.grid[1] = num_tokens;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::swiglu_to_fp8_certified(
    mf_backend_memory_v1 gate_f32, mf_backend_memory_v1 up_f32, mf_backend_memory_v1 dst_fp8_u8,
    mf_backend_memory_v1 dst_scales, mf_backend_memory_v1 cert_fallback_count_u32,
    std::uint32_t rows, std::uint32_t cols, std::uint32_t flags,
    mf_backend_event_v1 ev) noexcept {
  if (rows == 0U || cols == 0U || (cols & 31U) != 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("swiglu_to_fp8_certified", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 9U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, gate_f32);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, up_f32);
  pack_buf_wo(args.data() + 2U * kPackedArgBytes, dst_fp8_u8);
  pack_buf_wo(args.data() + 3U * kPackedArgBytes, dst_scales);
  if (cert_fallback_count_u32 != 0U) {
    pack_buf_rw(args.data() + 4U * kPackedArgBytes, cert_fallback_count_u32);
  } else {
    pack_u64(args.data() + 4U * kPackedArgBytes, 0ULL);
  }
  pack_u32(args.data() + 5U * kPackedArgBytes, rows);
  pack_u32(args.data() + 6U * kPackedArgBytes, cols);
  pack_u32(args.data() + 7U * kPackedArgBytes, flags);
  pack_u32(args.data() + 8U * kPackedArgBytes, 0U);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = cols >> 5U;
  launch.grid[1] = rows;
  launch.grid[2] = 1U;
  launch.block[0] = 32U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::apply_vocab_bitmask_f32(
    mf_backend_memory_v1 logits_f32, mf_backend_memory_v1 bitmask_u32,
    mf_backend_memory_v1 row_mask_u32, std::uint32_t batch_size, std::uint32_t vocab_size,
    std::uint32_t logits_stride_elems, std::uint32_t bitmask_stride_words,
    mf_backend_event_v1 ev) noexcept {
  const std::uint32_t min_words = (vocab_size + 31U) >> 5U;
  if (batch_size == 0U || vocab_size == 0U || logits_stride_elems < vocab_size ||
      bitmask_stride_words < min_words) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("apply_vocab_bitmask_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 7U * kPackedArgBytes> args{};
  pack_buf_rw(args.data() + 0U * kPackedArgBytes, logits_f32);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, bitmask_u32);
  if (row_mask_u32 != 0U) {
    pack_buf_ro(args.data() + 2U * kPackedArgBytes, row_mask_u32);
  } else {
    pack_u64(args.data() + 2U * kPackedArgBytes, 0ULL);
  }
  pack_u32(args.data() + 3U * kPackedArgBytes, batch_size);
  pack_u32(args.data() + 4U * kPackedArgBytes, vocab_size);
  pack_u32(args.data() + 5U * kPackedArgBytes, logits_stride_elems);
  pack_u32(args.data() + 6U * kPackedArgBytes, bitmask_stride_words);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(vocab_size, 256U);
  launch.grid[1] = batch_size;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::collective_allreduce_f32(
    mf_backend_memory_v1 peer_ptrs_u64, mf_backend_memory_v1 dst_f32,
    mf_backend_memory_v1 sync_word_u32, mf_backend_memory_v1 error_status_u32,
    std::uint32_t n_elems, std::uint32_t num_ranks, std::uint32_t op_kind, std::uint32_t epoch_tag,
    mf_backend_event_v1 ev) noexcept {
  if (n_elems == 0U || num_ranks == 0U || op_kind > kAllReduceAvg) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_module_v1 mod = 0U;
  const auto st = get_or_load_module("collective_allreduce_f32", mod);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::array<std::uint8_t, 8U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, peer_ptrs_u64);
  pack_buf_wo(args.data() + 1U * kPackedArgBytes, dst_f32);
  if (sync_word_u32 != 0U) {
    pack_buf_rw(args.data() + 2U * kPackedArgBytes, sync_word_u32);
  } else {
    pack_u64(args.data() + 2U * kPackedArgBytes, 0ULL);
  }
  if (error_status_u32 != 0U) {
    pack_buf_rw(args.data() + 3U * kPackedArgBytes, error_status_u32);
  } else {
    pack_u64(args.data() + 3U * kPackedArgBytes, 0ULL);
  }
  pack_u32(args.data() + 4U * kPackedArgBytes, n_elems);
  pack_u32(args.data() + 5U * kPackedArgBytes, num_ranks);
  pack_u32(args.data() + 6U * kPackedArgBytes, op_kind);
  pack_u32(args.data() + 7U * kPackedArgBytes, epoch_tag);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = div_ceil(n_elems, 256U);
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;
  return api_->submit(instance_, queue_, &launch, ev);
}

mf_backend_status_v1 VulkanUniDispatcher::prefetch_async(
    mf_backend_queue_v1 transfer_queue, mf_backend_memory_v1 dst_dev, std::uint64_t dst_offset,
    mf_backend_memory_v1 src_host_or_dev, std::uint64_t src_offset, std::uint64_t size_bytes,
    mf_backend_event_v1 ready_event) noexcept {
  if (api_ == nullptr || transfer_queue == 0U || dst_dev == 0U || src_host_or_dev == 0U ||
      size_bytes == 0U || ready_event == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_copy_v1 copy{};
  copy.struct_size = sizeof(copy);
  copy.flags = 0U;
  copy.destination = dst_dev;
  copy.destination_offset = dst_offset;
  copy.source = src_host_or_dev;
  copy.source_offset = src_offset;
  copy.byte_count = size_bytes;
  auto st = api_->copy(instance_, transfer_queue, &copy, ready_event);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  if (uni_ext_ != nullptr && uni_ext_->flush_queue != nullptr) {
    st = uni_ext_->flush_queue(instance_, transfer_queue);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
  }
  if (uni_ext_ != nullptr && uni_ext_->queue_wait_event != nullptr) {
    return uni_ext_->queue_wait_event(instance_, queue_, ready_event);
  }
  return api_->wait_event(instance_, ready_event, UINT64_C(10000000000));
}

mf_backend_status_v1 VulkanUniDispatcher::flush() noexcept {
  if (uni_ext_ != nullptr && uni_ext_->flush_queue != nullptr) {
    return uni_ext_->flush_queue(instance_, queue_);
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 VulkanUniDispatcher::synchronize(std::uint64_t timeout_ns) noexcept {
  if (api_ == nullptr || api_->synchronize_queue == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return api_->synchronize_queue(instance_, queue_, timeout_ns);
}

void register_vulkan_uni_operators() {
  auto& registry = metaflux::operators::OperatorRegistry::instance();
  registry.register_gemm(metaflux::operators::TargetBackend::Vulkan,
                         std::make_shared<VulkanUniGemmExecutor>());
  registry.register_attention(metaflux::operators::TargetBackend::Vulkan,
                              std::make_shared<VulkanUniAttentionExecutor>());
  registry.register_flash_attention(metaflux::operators::TargetBackend::Vulkan,
                                    std::make_shared<VulkanUniFlashAttentionExecutor>());
}

} // namespace metaflux::compute::vulkan_uni
