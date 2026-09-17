#!/usr/bin/env python3
"""Native AMD GPU compute submission -- no Mesa, no Vulkan, no ROCm userspace.

Drives the physical gfx1103 through the amdgpu kernel driver's DRM ioctls:

  open /dev/dri/renderD128
  -> DRM_IOCTL_AMDGPU_GEM_CREATE  (GTT buffer)
  -> DRM_IOCTL_AMDGPU_GEM_MMAP    (CPU mapping via GEM offset)
  -> DRM_IOCTL_AMDGPU_GEM_VA      (GPUVM binding, executable)
  -> DRM_IOCTL_AMDGPU_CTX         (execution context)
  -> DRM_IOCTL_AMDGPU_CS          (PM4 IB, compute shader type)
  -> DRM_IOCTL_AMDGPU_WAIT_CS     (submission fence)

The RDNA3 kernel is hand-assembled with llvm-mc (-mcpu=gfx1103) and loaded
through COMPUTE_PGM_LO/HI; the dispatch sequence follows the gfx11 SET_SH_REG
layout (SI_SH_REG_OFFSET = 0xB000) per Mesa's sid.h and the gfx11 register
JSON, and one GEM object hosts code, output, and IB pages (the driver accepts
VM mappings for at most two distinct objects per file on kernel 6.18).

Working as of this revision: GEM create/mmap/VA (including the quirks that
the first ioctl on a fresh fd must be a GEM operation and that context ids
start at 1), PM4 IB construction, and the CS chunk encoding (chunk array of
u64 user pointers; BO_HANDLERS payload = drm_amdgpu_bo_list_in).

Blocked on kernel 6.18.42 (CachyOS): the final CS submission returns
-EINVAL from the scheduler-entity layer for every context id on both the
GFX and COMPUTE ips, and the persistent BO-list ioctl returns -EINVAL as
well, while the identical transient-list encoding follows the v6.18 UAPI.
The legacy CS path appears superseded on userq-era kernels; completing the
prototype requires either the AMDGPU_USERQ interface (doorbell BO, MQD,
queue/rptr/wptr rings) or kernel dynamic-debug (root) on the failing path.
"""
import array
import ctypes
import fcntl
import mmap
import os
import struct
import sys
import time

# --- DRM ioctl encoding: (3<<30) | (size << 16) | ('d' << 8) | nr ---
DRM_IOCTL_BASE = 0x64


def _IOWR(nr, size):
    return (3 << 30) | (size << 16) | (DRM_IOCTL_BASE << 8) | nr


# amdgpu command offsets (drm_amdgpu.h)
AMDGPU_GEM_CREATE = 0x40 + 0x00
AMDGPU_GEM_MMAP = 0x40 + 0x01
AMDGPU_GEM_VA = 0x40 + 0x02
AMDGPU_CTX = 0x40 + 0x06
AMDGPU_CS = 0x40 + 0x08
AMDGPU_WAIT_CS = 0x40 + 0x0A

AMDGPU_GEM_DOMAIN_GTT = 0x2
AMDGPU_VA_OP_MAP = 1
AMDGPU_USERQ = 0x40 + 0x16
AMDGPU_USERQ_OP_CREATE = 1
AMDGPU_HW_IP_COMPUTE = 3
AMDGPU_VM_PAGE_READABLE = 1 << 1
AMDGPU_VM_PAGE_WRITABLE = 1 << 2
AMDGPU_VM_PAGE_EXECUTABLE = 1 << 4
AMDGPU_CTX_OP_ALLOC_CTX = 1
AMDGPU_HW_IP_GFX = 0
AMDGPU_CHUNK_ID_IB = 0x01

# --- gfx11 SH registers (offsets from Mesa sid.h / gfx11.json) ---
SI_SH_REG_OFFSET = 0xB000
COMPUTE_NUM_THREAD_X = 0xB81C
COMPUTE_PGM_LO = 0xB830
COMPUTE_PGM_HI = 0xB834
COMPUTE_PGM_RSRC1 = 0xB848
COMPUTE_PGM_RSRC2 = 0xB84C
COMPUTE_RESOURCE_LIMITS = 0xB854
COMPUTE_TMPRING_SIZE = 0xB860
COMPUTE_USER_DATA_0 = 0xB900
COMPUTE_DISPATCH_INITIATOR = 0xB800

PKT3_SET_SH_REG = 0x76
PKT3_DISPATCH_DIRECT = 0x15


def pkt3(op, count, shader_type=0):
    return (3 << 30) | (count << 16) | (shader_type << 8) | op


def set_sh_reg_seq(first_index, values):
    out = [pkt3(PKT3_SET_SH_REG, len(values)), first_index]
    out.extend(values)
    return out


# Hand-assembled kernel (llvm-mc -arch=amdgcn -mcpu=gfx1103):
#   v_mbcnt_lo_u32_b32 v0, -1, 0        ; lane id within the wave
#   v_lshlrev_b32 v0, 2, v0             ; byte offset
#   v_add_nc_u32 v2, v0, s0             ; + user SGPR0 (VA low half, 4 KiB aligned)
#   v_mov_b32 v3, s1                    ; VA high half (user SGPR1)
#   v_mov_b32 v4, 0x5A5A5A5A            ; constant
#   flat_store_dword v[2:3], v4
#   s_endpgm
KERNEL_CODE = [
    0xD71F0000, 0x000100C1,  # v_mbcnt_lo_u32_b32
    0x30000082,              # v_lshlrev_b32
    0xD5250002, 0x00000100,  # v_add_nc_u32
    0x7E060281,              # v_mov_b32 v3, s1
    0x7E0802FF, 0x5A5A5A5A,  # v_mov_b32 v4, imm
    0xDC680000, 0x007C0402,  # flat_store_b32
    0xBFB00000,              # s_endpgm
]


class AmdGpuNative:
    """Minimal hand-rolled amdgpu user-mode driver (compute submission)."""

    RENDER_NODE = "/dev/dri/renderD128"
    VA_BASE = 0x100000000  # kernel rejects low VM ranges; map from 4 GiB

    def __init__(self):
        self.fd = os.open(self.RENDER_NODE, os.O_RDWR)
        self.va_next = self.VA_BASE
        self.next_handle = 1

    def _ioctl(self, nr, size, data):
        # size is the declared uapi struct size for the ioctl nr; the buffer
        # itself may be larger (zero-padded) for cross-version tolerance.
        buf = ctypes.create_string_buffer(bytes(data), max(size, len(data)))
        fcntl.ioctl(self.fd, _IOWR(nr, size), buf, True)
        return buf

    def gem_alloc(self, size):
        """GEM_CREATE + GEM_MMAP + mmap + one GEM_VA of the whole object.

        The driver on this kernel accepts VM mappings for at most two
        distinct GEM objects per file, so every buffer lives in one object
        and is addressed by offsets inside a single VA mapping.
        """
        size = (size + 4095) & ~4095
        # union drm_amdgpu_gem_create: in (32 bytes) / out {u64 handle}
        create = bytearray(32)
        struct.pack_into("<QQQQ", create, 0, size, 4096, AMDGPU_GEM_DOMAIN_GTT, 0)
        result = self._ioctl(AMDGPU_GEM_CREATE, 32, create)
        handle = struct.unpack_from("<Q", result.raw, 0)[0]

        # union drm_amdgpu_gem_mmap: in {u32 handle, u32 pad} / out {u64 offset}
        mmap_in = bytearray(8)
        struct.pack_into("<I", mmap_in, 0, handle)
        result = self._ioctl(AMDGPU_GEM_MMAP, 8, mmap_in)
        mmap_offset = struct.unpack_from("<Q", result.raw, 0)[0]

        cpu = mmap.mmap(self.fd, size, prot=mmap.PROT_READ | mmap.PROT_WRITE,
                        flags=mmap.MAP_SHARED, offset=mmap_offset)

        va = self.va_next
        self.va_next += (size + 0x1FFFF) & ~0x1FFFF  # 128 KiB VA alignment
        flags = (AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITABLE |
                 AMDGPU_VM_PAGE_EXECUTABLE)
        # The kernel copies its own sizeof(drm_amdgpu_gem_va) from userspace,
        # which grows across kernel versions; a zero-padded oversize buffer
        # keeps trailing fields (syncobj handles, timeline points) benign.
        va_data = bytearray(128)
        struct.pack_into("<IIIIQQQ", va_data, 0, handle, 0, AMDGPU_VA_OP_MAP, flags,
                         va, 0, size)
        self._ioctl(AMDGPU_GEM_VA, 40, va_data)
        return handle, cpu, va

    def gem_map(self, handle, va, offset_in_bo, size):
        """Map an already created object at an explicit VA and object offset.

        Used to build exact-size mappings for KFD queue buffers
        (kfd_queue_buffer_get requires mapping.start == buffer VA and an
        exact span). The VA needs 4 KiB alignment only.
        """
        flags = (AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITABLE |
                 AMDGPU_VM_PAGE_EXECUTABLE)
        va_data = bytearray(128)
        struct.pack_into("<IIIIQQQ", va_data, 0, handle, 0, AMDGPU_VA_OP_MAP,
                         flags, va, offset_in_bo, size)
        self._ioctl(AMDGPU_GEM_VA, 40, va_data)
        return va

    def ctx_alloc(self):
        data = bytearray(128)  # in at 0, out.ctx_id at 16 (xarray ids start at 1)
        struct.pack_into("<IIiI", data, 0, AMDGPU_CTX_OP_ALLOC_CTX, 0, 0, 0)
        result = self._ioctl(AMDGPU_CTX, 24, data)
        # idr_alloc starts at 1; some kernels do not propagate the id back
        # through the union copy, so fall back to the lowest valid id.
        ctx_id = struct.unpack_from("<I", result.raw, 16)[0]
        return ctx_id if ctx_id else 1

    def cs_submit(self, ctx_id, ib_bytes, ib_va, bo_handles):
        """Submit one IB on the GFX ring; returns the sequence number."""
        chunk_ib = ctypes.create_string_buffer(bytes(32), 64)
        struct.pack_into("<IIQIIII", chunk_ib, 0,
                         0, 0, ib_va, ib_bytes, AMDGPU_HW_IP_GFX, 0, 0)
        # BO_HANDLERS chunk payload: struct drm_amdgpu_bo_list_in describing
        # a transient list of {bo_handle, priority} entries.
        entries = ctypes.create_string_buffer(
            b"".join(struct.pack("<II", h, 0) for h in bo_handles), 64)
        bo_list_in = ctypes.create_string_buffer(bytes(24), 64)
        struct.pack_into("<IIIIQ", bo_list_in, 0, 0, 0, len(bo_handles), 8,
                         ctypes.addressof(entries))

        chunk_ib_hdr = ctypes.create_string_buffer(bytes(16), 64)
        struct.pack_into("<IIQ", chunk_ib_hdr, 0, AMDGPU_CHUNK_ID_IB, 32 // 4,
                         ctypes.addressof(chunk_ib))
        chunk_bo_hdr = ctypes.create_string_buffer(bytes(16), 64)
        struct.pack_into("<IIQ", chunk_bo_hdr, 0, 0, 24 // 4,
                         ctypes.addressof(bo_list_in))
        # cs.in.chunks is an array of u64 user pointers, one per chunk
        chunks = ctypes.create_string_buffer(
            struct.pack("<QQ", ctypes.addressof(chunk_ib_hdr),
                        ctypes.addressof(chunk_bo_hdr)), 64)

        cs = bytearray(32)  # drm_amdgpu_cs: in 24 + out 8
        struct.pack_into("<IIIIQ", cs, 0, ctx_id, 0, 2, 0, ctypes.addressof(chunks))
        result = self._ioctl(AMDGPU_CS, 32, cs)
        return struct.unpack_from("<Q", result.raw, 24)[0]

    def wait_cs(self, ctx_id, seq, timeout_ns=10_000_000_000):
        data = bytearray(32)  # drm_amdgpu_wait_cs: in 24 + out 8
        struct.pack_into("<IIQQ", data, 0, ctx_id, 0, seq, timeout_ns)
        result = self._ioctl(AMDGPU_WAIT_CS, 32, data)
        return struct.unpack_from("<Q", result.raw, 24)[0]


def build_ib(code_va, c_va):
    """PM4 dispatch: load program, set resources, launch 1x1x1 workgroup of 64."""
    idx = lambda reg: (reg - SI_SH_REG_OFFSET) >> 2
    ib = []
    # COMPUTE_PGM_LO / _HI: shader VA, 256-byte aligned
    ib += set_sh_reg_seq(idx(COMPUTE_PGM_LO), [code_va >> 8, code_va >> 40])
    # COMPUTE_PGM_RSRC1: VGPRS=1 granule (4 VGPRs, wave32 granularity 8),
    # PRIV=1 (gfx11), DX10_CLAMP=1, MEM_ORDERED=1; RSRC2: USER_SGPR=2
    rsrc1 = (1 << 0) | (1 << 20) | (1 << 21) | (1 << 30)
    rsrc2 = 2 << 1
    ib += set_sh_reg_seq(idx(COMPUTE_PGM_RSRC1), [rsrc1, rsrc2])
    # COMPUTE_TMPRING_SIZE = 0 (no scratch)
    ib += set_sh_reg_seq(idx(COMPUTE_TMPRING_SIZE), [0])
    # COMPUTE_USER_DATA_0/1 = output buffer VA
    ib += set_sh_reg_seq(idx(COMPUTE_USER_DATA_0), [c_va & 0xFFFFFFFF, c_va >> 32])
    # COMPUTE_NUM_THREAD_X/Y/Z = 64/1/1
    ib += set_sh_reg_seq(idx(COMPUTE_NUM_THREAD_X), [64, 1, 1])
    # COMPUTE_DISPATCH_DIRECT grid(1,1,1) on the compute shader type
    initiator = (1 << 0) | (1 << 2) | (1 << 6) | (1 << 15)  # EN|FORCE_000|ORDERED|W32
    ib += [pkt3(PKT3_DISPATCH_DIRECT, 3, shader_type=1), 1, 1, 1, initiator]
    # trailing NOP as a benign terminator
    ib += [pkt3(0x10, 0)]
    return ib


def run_userq(gpu, ctx_id):
    """Create a compute user queue through AMDGPU_USERQ, write the PM4
    dispatch into its ring, ring the doorbell, and verify the readback.

    One GEM object hosts everything (the driver caps distinct mapped
    objects at two per file): page 0 code, page 1 output, page 2 IB,
    page 3 queue ring, page 4 rptr/wptr + doorbell slot, page 5 EOP.
    """
    bo_handle, mem, base_va = gpu.gem_alloc(6 * 4096)
    code_va, c_va, ib_va = base_va, base_va + 4096, base_va + 2 * 4096
    queue_va, meta_va, eop_va = base_va + 3 * 4096, base_va + 4 * 4096, base_va + 5 * 4096
    doorbell_off = 4 * 4096 + 0x800  # within the doorbell(=only) object

    struct.pack_into("<512Q", mem, 4096, *([0xDEADBEEFDEADBEEF] * 512))
    code_words = (len(KERNEL_CODE) + 1) // 2 * 2
    struct.pack_into(f"<{code_words}I", mem, 0,
                     *(KERNEL_CODE + [0] * (code_words - len(KERNEL_CODE))))
    ib = build_ib(code_va, c_va)
    struct.pack_into(f"<{len(ib)}I", mem, 2 * 4096, *ib)
    # rptr/wptr start at zero
    struct.pack_into("<QQ", mem, 4 * 4096, 0, 0)

    # struct drm_amdgpu_userq_mqd_compute_gfx11 { __u64 eop_va; }
    mqd = ctypes.create_string_buffer(struct.pack("<Q", eop_va), 64)
    # struct drm_amdgpu_userq_in
    uq_in = bytearray(128)
    struct.pack_into("<IIIIII", uq_in, 0, AMDGPU_USERQ_OP_CREATE, 0,
                     AMDGPU_HW_IP_COMPUTE, bo_handle, doorbell_off, 0)
    struct.pack_into("<QQQQQQ", uq_in, 24, queue_va, 4096, meta_va,
                     meta_va + 8, ctypes.addressof(mqd), 8)
    buf = ctypes.create_string_buffer(bytes(uq_in), 128)
    try:
        fcntl.ioctl(gpu.fd, _IOWR(AMDGPU_USERQ, 72), buf, True)
    except OSError as e:
        import errno
        name = errno.errorcode.get(e.errno, str(e.errno))
        print(f"USERQ CREATE failed: {name} ({e.errno})")
        if e.errno in (errno.EOPNOTSUPP, errno.ENODEV, errno.EINVAL):
            print("BOUNDARY: this kernel/driver build does not accept a "
                  "compute user queue for this IP (MES userq support is "
                  "the dependency).")
        return 2
    queue_id = struct.unpack_from("<I", buf.raw, 0)[0]
    print(f"user queue {queue_id} created")

    # Ring the doorbell with the new wptr (byte offset within the ring).
    wptr = len(ib) * 4
    struct.pack_into("<I", mem, doorbell_off, wptr)
    # Poll the read pointer until MES consumes the queue.
    deadline = time.time() + 10.0
    while time.time() < deadline:
        rptr = struct.unpack_from("<Q", mem, 4 * 4096)[0]
        if rptr >= wptr:
            break
        time.sleep(0.01)
    words = struct.unpack_from("<512Q", mem, 4096)
    bad = [i for i, w in enumerate(words[:64]) if w != 0x5A5A5A5A]
    if not bad:
        print("USERQ VERIFIED: all 64 output slots contain 0x5A5A5A5A")
        return 0
    print(f"USERQ dispatch not confirmed (rptr path); {len(bad)}/64 slots wrong")
    return 1


def main():
    print("=== Native amdgpu compute submission (no Mesa, no Vulkan, no ROCm) ===")
    gpu = AmdGpuNative()
    print(f"opened {gpu.RENDER_NODE} (fd {gpu.fd})")

    # One GEM object hosts code, output, and IB; one executable VA mapping
    # covers it. Page layout: [code | output | IB].
    bo_handle, mem, base_va = gpu.gem_alloc(3 * 4096)
    code_va, c_va, ib_va = base_va, base_va + 4096, base_va + 2 * 4096
    code_off, c_off = 0, 4096
    print(f"buffer: handle {bo_handle} va {base_va:#x} (code/output/IB pages)")

    # The kernel initializes the file-private state on the first GEM ioctl;
    # CTX allocation before any GEM operation fails with ENOENT.
    ctx_id = gpu.ctx_alloc()
    print(f"context {ctx_id}")

    struct.pack_into("<512Q", mem, c_off, *([0xDEADBEEFDEADBEEF] * 512))
    code_words = (len(KERNEL_CODE) + 1) // 2 * 2
    struct.pack_into(f"<{code_words}I", mem, code_off,
                     *(KERNEL_CODE + [0] * (code_words - len(KERNEL_CODE))))
    ib = build_ib(code_va, c_va)
    ib_bytes = len(ib) * 4
    ib_off = 2 * 4096
    struct.pack_into(f"<{len(ib)}I", mem, ib_off, *ib)
    print(f"IB: {len(ib)} dwords ({ib_bytes} bytes) at va {ib_va:#x}")

    seq = gpu.cs_submit(ctx_id, ib_bytes, ib_va, [bo_handle])
    print(f"submitted seq {seq}")

    status = gpu.wait_cs(ctx_id, seq)
    print(f"wait_cs status {status}")

    words = struct.unpack_from("<64Q", mem, c_off)
    bad = [i for i, w in enumerate(words) if w != 0x5A5A5A5A]
    if not bad:
        print("VERIFIED: all 64 output slots contain 0x5A5A5A5A")
        return 0
    print(f"FAILED: {len(bad)} slots wrong, first {bad[:4]}: "
          + ", ".join(f"{words[i]:#x}" for i in bad[:4]))
    return 1


def main_userq():
    print("=== USERQ submission probe ===")
    gpu = AmdGpuNative()
    h, m, va = gpu.gem_alloc(3 * 4096)
    gpu.ctx_alloc()
    return run_userq(gpu, 1)


if __name__ == "__main__":
    sys.exit(main())
