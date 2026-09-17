#!/usr/bin/env python3
"""Native AMD GPU compute submission through KFD ioctls -- no Mesa, no ROCr.

This is the interface ROCr itself drives (proven end to end by the HIP
benchmark); hand-rolling it removes the ROCm userspace. Flow:

  open /dev/kfd
  -> AMDKFD_IOC_GET_VERSION
  -> gpu_id from /sys/class/kfd/.../topology
  -> AMDKFD_IOC_ACQUIRE_VM (drm_fd)            (share the GEM GPUVM)
  -> DRM GEM object + exact-size GEM_VA mappings
     (kfd_queue_buffer_get requires each queue buffer to start at a
      mapping boundary and span exactly its declared size)
  -> AMDKFD_IOC_CREATE_QUEUE                   (kernel builds the MQD)
  -> write PM4 dispatch into the ring, ring the doorbell
  -> poll read pointer, verify the output readback

Queue sizing must match the node topology: ctl_stack_size == 8192,
ctx_save_restore_size >= cwsr_size (4186112), EOP optional on gfx11
(pass 0/0). The compute kernel is the same hand-assembled RDNA3 program
used by the DRM probe (constant store through user SGPRs,
llvm-mc -mcpu=gfx1103).
"""
import ctypes
import fcntl
import mmap
import os
import struct
import sys
import time

# --- KFD ioctl encoding: (3<<30) | (size<<16) | ('K'<<8) | nr ---
KFD_IOCTL_BASE = 0x4B  # 'K'


def _IOWR(nr, size):
    return (3 << 30) | (size << 16) | (KFD_IOCTL_BASE << 8) | nr


# command numbers (linux/kfd_ioctl.h)
KFD_GET_VERSION = 0x01
KFD_CREATE_QUEUE = 0x02
KFD_ACQUIRE_VM = 0x15

KFD_IOC_QUEUE_TYPE_COMPUTE = 0x0
KFD_ALLOC_MEMORY_OF_GPU = 0x1C
KFD_MAP_MEMORY_TO_GPU = 0x1E
KFD_IOC_ALLOC_MEM_FLAGS_GTT = 1 << 1
KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE = 1 << 31

# PM4 (gfx11) constants, from Mesa sid.h / gfx11.json
SI_SH_REG_OFFSET = 0xB000
COMPUTE_NUM_THREAD_X = 0xB81C
COMPUTE_PGM_LO = 0xB830
COMPUTE_PGM_HI = 0xB834
COMPUTE_PGM_RSRC1 = 0xB848
COMPUTE_PGM_RSRC2 = 0xB84C
COMPUTE_TMPRING_SIZE = 0xB860
COMPUTE_USER_DATA_0 = 0xB900
COMPUTE_DISPATCH_INITIATOR = 0xB800
PKT3_SET_SH_REG = 0x76
PKT3_DISPATCH_DIRECT = 0x15

KERNEL_CODE = [
    0xD71F0000, 0x000100C1,  # v_mbcnt_lo_u32_b32 v0, -1, 0
    0x30000082,              # v_lshlrev_b32 v0, 2, v0
    0xD5250002, 0x00000100,  # v_add_nc_u32 v2, v0, s0
    0x7E060281,              # v_mov_b32 v3, s1
    0x7E0802FF, 0x5A5A5A5A,  # v_mov_b32 v4, imm
    0xDC680000, 0x007C0402,  # flat_store_b32 v[2:3], v4
    0xBFB00000,              # s_endpgm
]


def pkt3(op, count, shader_type=0):
    return (3 << 30) | (count << 16) | (shader_type << 8) | op


def set_sh_reg_seq(first_index, values):
    out = [pkt3(PKT3_SET_SH_REG, len(values)), first_index]
    out.extend(values)
    return out


def build_dispatch(code_va, c_va):
    """PM4 packets for one 1x1x1 workgroup dispatch of 64 wave32 lanes."""
    idx = lambda reg: (reg - SI_SH_REG_OFFSET) >> 2
    ib = []
    ib += set_sh_reg_seq(idx(COMPUTE_PGM_LO), [code_va >> 8, code_va >> 40])
    rsrc1 = (1 << 0) | (1 << 20) | (1 << 21) | (1 << 30)  # VGPRS, PRIV, DX10_CLAMP, MEM_ORDERED
    rsrc2 = 2 << 1                                        # USER_SGPR = 2
    ib += set_sh_reg_seq(idx(COMPUTE_PGM_RSRC1), [rsrc1, rsrc2])
    ib += set_sh_reg_seq(idx(COMPUTE_TMPRING_SIZE), [0])
    ib += set_sh_reg_seq(idx(COMPUTE_USER_DATA_0), [c_va & 0xFFFFFFFF, c_va >> 32])
    ib += set_sh_reg_seq(idx(COMPUTE_NUM_THREAD_X), [64, 1, 1])
    initiator = (1 << 0) | (1 << 2) | (1 << 6) | (1 << 15)
    ib += [pkt3(PKT3_DISPATCH_DIRECT, 3, shader_type=1), 1, 1, 1, initiator]
    ib += [pkt3(0x10, 0)]  # NOP
    return ib


class KfdNative:
    KFD_NODE = "/dev/kfd"

    def __init__(self):
        self.fd = os.open(self.KFD_NODE, os.O_RDWR)

    def _ioctl(self, nr, size, data):
        buf = ctypes.create_string_buffer(bytes(data), max(size, len(data)))
        fcntl.ioctl(self.fd, _IOWR(nr, size), buf, True)
        return buf

    def get_version(self):
        buf = self._ioctl(KFD_GET_VERSION, 8, bytearray(8))
        return struct.unpack_from("<II", buf.raw, 0)

    def gpu_id(self):
        """First GPU node id, from the kernel's topology sysfs."""
        for node in sorted(os.listdir("/sys/class/kfd/kfd/topology/nodes")):
            path = f"/sys/class/kfd/kfd/topology/nodes/{node}/gpu_id"
            try:
                value = int(open(path).read().strip())
            except (OSError, ValueError):
                continue
            if value:
                return value
        raise RuntimeError("no GPU node found in KFD topology")

    def acquire_vm(self, drm_fd, gpu_id):
        self._ioctl(KFD_ACQUIRE_VM, 8, struct.pack("<II", drm_fd, gpu_id))

    def alloc_memory_of_gpu(self, va, size, gpu_id):
        """KFD-owned GTT allocation; returns (handle, mmap_offset)."""
        args = bytearray(32)
        struct.pack_into("<QQQII", args, 0, va, size, 0, gpu_id,
                         KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE)
        buf = self._ioctl(KFD_ALLOC_MEMORY_OF_GPU, 32, args)
        return (struct.unpack_from("<Q", buf.raw, 16)[0],
                struct.unpack_from("<Q", buf.raw, 24)[0])

    def map_memory_to_gpu(self, handle, gpu_id):
        ids = ctypes.create_string_buffer(struct.pack("<I", gpu_id), 64)
        args = bytearray(24)
        struct.pack_into("<QQII", args, 0, handle,
                         ctypes.addressof(ids), 1, 0)
        buf = self._ioctl(KFD_MAP_MEMORY_TO_GPU, 24, args)
        return struct.unpack_from("<I", buf.raw, 16)[0]

    def create_queue(self, ring_va, ring_size, wptr_va, rptr_va, gpu_id,
                     eop_va=0, eop_size=0, csr_va=0, csr_size=0, ctl_stack=0):
        args = bytearray(96)
        struct.pack_into("<QQQ", args, 0, ring_va, wptr_va, rptr_va)  # doorbell out @24
        struct.pack_into("<IIIIII", args, 32, ring_size, gpu_id,
                         KFD_IOC_QUEUE_TYPE_COMPUTE, 100, 1, 0)       # queue_id out @52
        struct.pack_into("<QQQ", args, 56, eop_va, eop_size, csr_va)
        struct.pack_into("<IIII", args, 80, csr_size, ctl_stack, 0, 0)
        buf = self._ioctl(KFD_CREATE_QUEUE, 96, args)
        queue_id = struct.unpack_from("<I", buf.raw, 52)[0]
        doorbell_offset = struct.unpack_from("<Q", buf.raw, 24)[0]
        return queue_id, doorbell_offset


def main():
    print("=== KFD compute submission probe (no Mesa, no Vulkan, no ROCr) ===")
    kfd = KfdNative()
    major, minor = kfd.get_version()
    print(f"kfd version {major}.{minor}")

    gpu_id = kfd.gpu_id()
    print(f"gpu_id {gpu_id:#x}")

    drm_fd = os.open("/dev/dri/renderD128", os.O_RDWR)
    kfd.acquire_vm(drm_fd, gpu_id)
    print(f"acquired VM of drm fd {drm_fd}")

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import amdgpu_native_probe as drm
    gpu = drm.AmdGpuNative()

    # GEM object for code + output only (queue buffers must be KFD-owned
    # allocations; each becomes its own exact-size VM mapping).
    bo_handle, mem, base_va = gpu.gem_alloc(0x8000)
    code_va, c_va = base_va, base_va + 0x1000

    kfd_va = 0x200000000
    ring_size = 0x10000
    ring_va = kfd_va
    wptr_va = kfd_va + 0x100000
    rptr_va = kfd_va + 0x110000
    csr_va = kfd_va + 0x200000
    csr_size = 0x401000  # ALIGN(cwsr_size 0x3FE000 + debug 0x3000, PAGE)
    eop_va = kfd_va + 0x700000
    eop_size = 4096      # node_props.eop_buffer_size for gfx11

    ring_handle, ring_mmap_off = kfd.alloc_memory_of_gpu(ring_va, ring_size, gpu_id)
    wptr_handle, wptr_mmap_off = kfd.alloc_memory_of_gpu(wptr_va, 0x1000, gpu_id)
    rptr_handle, rptr_mmap_off = kfd.alloc_memory_of_gpu(rptr_va, 0x1000, gpu_id)
    csr_handle, csr_mmap_off = kfd.alloc_memory_of_gpu(csr_va, csr_size, gpu_id)
    eop_handle, eop_mmap_off = kfd.alloc_memory_of_gpu(eop_va, eop_size, gpu_id)
    for handle in (ring_handle, wptr_handle, rptr_handle, csr_handle, eop_handle):
        kfd.map_memory_to_gpu(handle, gpu_id)
    print("kfd queue memory allocated and mapped")

    ring = mmap.mmap(kfd.fd, ring_size, prot=mmap.PROT_READ | mmap.PROT_WRITE,
                     flags=mmap.MAP_SHARED, offset=ring_mmap_off)
    wptr_map = mmap.mmap(kfd.fd, 0x1000, prot=mmap.PROT_READ | mmap.PROT_WRITE,
                         flags=mmap.MAP_SHARED, offset=wptr_mmap_off)
    rptr_map = mmap.mmap(kfd.fd, 0x1000, prot=mmap.PROT_READ | mmap.PROT_WRITE,
                         flags=mmap.MAP_SHARED, offset=rptr_mmap_off)

    struct.pack_into("<512Q", mem, 0x1000, *([0xDEADBEEFDEADBEEF] * 512))
    code_words = (len(KERNEL_CODE) + 1) // 2 * 2
    struct.pack_into(f"<{code_words}I", mem, 0,
                     *(KERNEL_CODE + [0] * (code_words - len(KERNEL_CODE))))

    queue_id, doorbell_offset = kfd.create_queue(
        ring_va, ring_size, wptr_va, rptr_va, gpu_id,
        eop_va=eop_va, eop_size=eop_size,
        csr_va=csr_va, csr_size=csr_size, ctl_stack=8192)
    print(f"queue {queue_id} created, doorbell_offset {doorbell_offset:#x}")

    packets = build_dispatch(code_va, c_va)
    struct.pack_into(f"<{len(packets)}I", ring, 0, *packets)
    wptr_bytes = len(packets) * 4
    struct.pack_into("<Q", wptr_map, 0, wptr_bytes)

    # The returned doorbell offset encodes type bits [63:62], gpu_id
    # [61:46], and the in-process doorbell frame offset below; mmap the
    # process doorbell frame and write the write pointer (in dwords).
    db = mmap.mmap(kfd.fd, 0x2000, prot=mmap.PROT_READ | mmap.PROT_WRITE,
                   flags=mmap.MAP_SHARED, offset=doorbell_offset & 0x3FFFFFFFFF)
    struct.pack_into("<I", db, doorbell_offset & 0xFFF, wptr_bytes // 4)

    deadline = time.time() + 10.0
    while time.time() < deadline:
        rptr = struct.unpack_from("<Q", rptr_map, 0)[0]
        if rptr >= wptr_bytes:
            break
        time.sleep(0.01)

    words = struct.unpack_from("<512Q", mem, 0x1000)
    bad = [i for i, w in enumerate(words[:64]) if w != 0x5A5A5A5A]
    if not bad:
        print("KFD VERIFIED: all 64 output slots contain 0x5A5A5A5A")
        return 0
    rptr = struct.unpack_from("<Q", rptr_map, 0)[0]
    print(f"KFD dispatch not confirmed; {len(bad)}/64 slots wrong, rptr={rptr:#x}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
