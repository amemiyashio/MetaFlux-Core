#ifndef METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_TYPES_HPP
#define METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_TYPES_HPP

#include <cstddef>
#include <cstdint>
#include <string>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

enum class AmdgpuStatus : std::int32_t {
  Success = 0,
  ErrorOpenKfd = 1,
  ErrorOpenDri = 2,
  ErrorAcquireVm = 3,
  ErrorDeviceNotFound = 4,
  ErrorAllocMemory = 5,
  ErrorMapMemory = 6,
  ErrorCreateQueue = 7,
  ErrorDestroyQueue = 8,
  ErrorInvalidArg = 9,
  ErrorTimeout = 10,
  ErrorHardwareFault = 11,
  ErrorKernelLoad = 12,
  ErrorKernelNotFound = 13,
};

[[nodiscard]] inline const char* status_string(AmdgpuStatus status) noexcept {
  switch (status) {
    case AmdgpuStatus::Success: return "Success";
    case AmdgpuStatus::ErrorOpenKfd: return "Failed to open /dev/kfd";
    case AmdgpuStatus::ErrorOpenDri: return "Failed to open DRI render node";
    case AmdgpuStatus::ErrorAcquireVm: return "Failed to acquire GPUVM";
    case AmdgpuStatus::ErrorDeviceNotFound: return "No compatible AMD GPU device found in KFD topology";
    case AmdgpuStatus::ErrorAllocMemory: return "Failed to allocate memory on GPU";
    case AmdgpuStatus::ErrorMapMemory: return "Failed to map memory to GPUVM";
    case AmdgpuStatus::ErrorCreateQueue: return "Failed to create KFD hardware compute queue";
    case AmdgpuStatus::ErrorDestroyQueue: return "Failed to destroy KFD hardware queue";
    case AmdgpuStatus::ErrorInvalidArg: return "Invalid argument provided";
    case AmdgpuStatus::ErrorTimeout: return "Operation timed out";
    case AmdgpuStatus::ErrorHardwareFault: return "Hardware execution reported fault";
    case AmdgpuStatus::ErrorKernelLoad: return "Failed to load HSA kernel code object";
    case AmdgpuStatus::ErrorKernelNotFound: return "Kernel symbol not found in code object";
  }
  return "Unknown error";
}

struct GpuDeviceInfo final {
  std::uint32_t node_id = 0;
  std::uint32_t gpu_id = 0;
  std::uint32_t device_id = 0;
  std::uint32_t vendor_id = 0;
  std::uint32_t gfx_ip = 0;
  std::int32_t drm_render_minor = -1;
  std::uint32_t simd_count = 0;
  std::uint32_t cu_count = 0;
  std::uint32_t wave_size = 32;
  std::uint32_t max_engine_clk_mhz = 0;
  std::uint64_t vram_size_bytes = 0;
  std::uint64_t sys_mem_size_bytes = 0;
  std::string name;
  std::string render_node_path;
};

// HSA / AQL 64-byte packet header bit definitions
constexpr std::uint16_t AQL_PACKET_TYPE_VENDOR_SPECIFIC = 0;
constexpr std::uint16_t AQL_PACKET_TYPE_INVALID = 1;
constexpr std::uint16_t AQL_PACKET_TYPE_KERNEL_DISPATCH = 2;
constexpr std::uint16_t AQL_PACKET_TYPE_BARRIER_AND = 3;
constexpr std::uint16_t AQL_PACKET_TYPE_AGENT_DISPATCH = 4;
constexpr std::uint16_t AQL_PACKET_TYPE_BARRIER_OR = 5;

constexpr std::uint16_t AQL_HEADER_TYPE_MASK = 0x00FF;
constexpr std::uint16_t AQL_HEADER_BARRIER_BIT = 1U << 8;
constexpr std::uint16_t AQL_HEADER_SCACQUIRE_AGENT = 1U << 9;
constexpr std::uint16_t AQL_HEADER_SCRELEASE_AGENT = 1U << 11;
constexpr std::uint16_t AQL_HEADER_SCACQUIRE_SYSTEM = 2U << 9;
constexpr std::uint16_t AQL_HEADER_SCRELEASE_SYSTEM = 2U << 11;

enum class AqlCoherenceScope : std::uint8_t {
  System = 0, // Flush and invalidate all caches across host system memory
  Agent = 1,  // GPU device / APU L2 cache scope (avoids full DRAM flush for chained kernels)
};

// Standard AMD HSA Queue hardware descriptor structure expected by CP microcode
struct alignas(64) AmdQueueHw final {
  std::uint32_t type = 0;
  std::uint32_t features = 1;
  std::uint64_t base_address = 0;
  std::uint64_t doorbell_signal = 0;
  std::uint32_t size = 0;
  std::uint32_t reserved1 = 0;
  std::uint64_t id = 0;
  std::uint32_t caps = 0;
  std::uint32_t reserved2[3] = {0, 0, 0};
  volatile std::uint64_t write_dispatch_id = 0; // offset 0x38
  std::uint32_t group_segment_aperture_base_hi = 0;
  std::uint32_t private_segment_aperture_base_hi = 0;
  std::uint32_t max_cu_id = 0;
  std::uint32_t max_wave_id = 0;
  volatile std::uint64_t max_legacy_doorbell_dispatch_id_plus_1 = 0;
  volatile std::uint32_t legacy_doorbell_lock = 0;
  std::uint32_t reserved3[9] = {0};
  volatile std::uint64_t read_dispatch_id = 0; // offset 0x80
  std::uint32_t read_dispatch_id_field_base_byte_offset = 128; // offset 0x88
  std::uint32_t compute_tmpring_size = 0;
  std::uint32_t scratch_resource_descriptor[4] = {0};
  std::uint64_t scratch_backing_memory_location = 0;
  std::uint32_t reserved4[2] = {0, 0};
  std::uint32_t scratch_wave64_lane_byte_size = 0;
  std::uint32_t queue_properties = 2; // offset 0xb4 (IS_PTR64)
  std::uint32_t reserved5[18] = {0}; // pad to 256 bytes
};
static_assert(sizeof(AmdQueueHw) == 256, "AmdQueueHw must be exactly 256 bytes");
static_assert(offsetof(AmdQueueHw, write_dispatch_id) == 0x38, "write_dispatch_id must be at offset 0x38");
static_assert(offsetof(AmdQueueHw, read_dispatch_id) == 0x80, "read_dispatch_id must be at offset 0x80");
static_assert(offsetof(AmdQueueHw, read_dispatch_id_field_base_byte_offset) == 0x88, "read_dispatch_id_field_base_byte_offset must be at offset 0x88");
static_assert(offsetof(AmdQueueHw, queue_properties) == 0xb4, "queue_properties must be at offset 0xb4");


// Standard 64-byte Architected Queuing Language (AQL) Kernel Dispatch Packet
struct alignas(64) AqlKernelDispatchPacket final {
  std::uint16_t header;
  std::uint16_t setup;
  std::uint16_t workgroup_size_x;
  std::uint16_t workgroup_size_y;
  std::uint16_t workgroup_size_z;
  std::uint16_t reserved0;
  std::uint32_t grid_size_x;
  std::uint32_t grid_size_y;
  std::uint32_t grid_size_z;
  std::uint32_t private_segment_size;
  std::uint32_t group_segment_size;
  std::uint64_t kernel_object;
  std::uint64_t kernarg_address;
  std::uint64_t reserved2;
  std::uint64_t completion_signal;
};
static_assert(sizeof(AqlKernelDispatchPacket) == 64, "AqlKernelDispatchPacket must be exactly 64 bytes");

// Standard 64-byte AQL Barrier Packet
struct alignas(64) AqlBarrierPacket final {
  std::uint16_t header;
  std::uint16_t reserved0;
  std::uint32_t reserved1;
  std::uint64_t dep_signal[5];
  std::uint64_t reserved2;
  std::uint64_t completion_signal;
};
static_assert(sizeof(AqlBarrierPacket) == 64, "AqlBarrierPacket must be exactly 64 bytes");

// AMD Hardware Signal ABI structure recognized by CP/firmware
constexpr std::int64_t AMD_SIGNAL_KIND_USER = 1;
constexpr std::int64_t AMD_SIGNAL_KIND_DOORBELL = -1;

struct alignas(64) AmdSignal final {
  std::int64_t kind = AMD_SIGNAL_KIND_USER;
  volatile std::int64_t value = 1;
  std::uint64_t event_mailbox_ptr = 0;
  std::uint32_t event_id = 0;
  std::uint32_t reserved1 = 0;
  std::uint64_t start_ts = 0;
  std::uint64_t end_ts = 0;
  std::uint64_t reserved2 = 0;
  std::uint32_t reserved3[2] = {0, 0};
};
static_assert(sizeof(AmdSignal) == 64, "AmdSignal must be exactly 64 bytes");

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct

#endif // METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_TYPES_HPP
