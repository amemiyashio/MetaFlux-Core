#include "metaflux/compute/vulkan_uni/dispatcher.hpp"
#include "metaflux/compute/vulkan_uni/spirv_kernels_blob.hpp"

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

void pack_u32(std::uint8_t* dst, std::uint32_t val) noexcept {
  pack_arg(dst, 0U, 0U, 4U, static_cast<std::uint64_t>(val));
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
  out_mod = 0U;
  if (api_ == nullptr || api_->load_module == nullptr || instance_ == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  try {
    const std::string key(kernel_name);
    const auto it = modules_.find(key);
    if (it != modules_.end()) {
      out_mod = it->second;
      return MF_BACKEND_SUCCESS;
    }
    const auto artifact = find_embedded_kernel(kernel_name);
    if (artifact.empty()) {
      return MF_BACKEND_UNSUPPORTED;
    }
    mf_backend_module_v1 mod = 0U;
    const auto st =
        api_->load_module(instance_, device_index_, artifact.data(), artifact.size(), &mod);
    if (st != MF_BACKEND_SUCCESS || mod == 0U) {
      return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_COMPILATION_FAILED;
    }
    modules_.emplace(key, mod);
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
  std::array<std::uint8_t, 7U * kPackedArgBytes> args{};
  pack_buf_ro(args.data() + 0U * kPackedArgBytes, a_f16);
  pack_buf_ro(args.data() + 1U * kPackedArgBytes, b_f16);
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
  launch.grid[0] = div_ceil(n, 128U);
  launch.grid[1] = div_ceil(m, 128U);
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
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
  const auto st = get_or_load_module("gemv_w4_i8", mod);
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
  const auto st = get_or_load_module("gemv_w4_f16s", mod);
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
  registry.register_flash_attention(metaflux::operators::TargetBackend::Vulkan,
                                    std::make_shared<VulkanUniFlashAttentionExecutor>());
}

} // namespace metaflux::compute::vulkan_uni
