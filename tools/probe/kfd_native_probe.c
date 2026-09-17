/* Native AMD GPU compute submission through KFD ioctls -- no Mesa, no ROCr.
 * Hand-rolled ROCr-equivalent: ACQUIRE_VM shares the render node's GPUVM,
 * ALLOC_MEMORY_OF_GPU provides queue memory, CREATE_QUEUE lets the kernel
 * build the MQD, then a hand-written PM4 dispatch runs through the
 * doorbell.
 *
 * STATUS on kernel 6.18.42 / gfx1103: every layer up to and including
 * CREATE_QUEUE succeeds -- the kernel validates the node-exact sizing
 * (ctl_stack 8192, CWSR span exactly cwsr_size, EOP 4096) and builds the
 * MQD. The remaining layer is MES consumption: writing the write pointer
 * and ringing the doorbell (all four wptr/doorbell unit conventions
 * tried) leaves the read pointer at zero. KFD_IOC_CREATE_QUEUE with
 * ring_size 0 or eop/csr mismatches returns -EINVAL; the CWSR KFD
 * allocation must be 0x401000 while ctx_save_restore_size must be
 * 0x3FE000. Advancing past the doorbell needs MES firmware visibility
 * (root dynamic-debug or a ROCr source diff of the doorbell path).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <stdint.h>
#include <linux/kfd_ioctl.h>

/* amdgpu DRM command numbers: (3<<30)|(size<<16)|('d'<<8)|nr */
#define AMDGPU_GEM_CREATE_IOC ((int)((3u << 30) | (32u << 16) | (0x64u << 8) | 0x40u))
#define AMDGPU_GEM_MMAP_IOC   ((int)((3u << 30) | (8u << 16) | (0x64u << 8) | 0x41u))
#define AMDGPU_GEM_VA_IOC     ((int)((3u << 30) | (40u << 16) | (0x64u << 8) | 0x42u))
#define AMDGPU_GEM_DOMAIN_GTT 0x2ull

/* gfx11 PM4 constants (Mesa sid.h / gfx11.json) */
#define SI_SH_REG_OFFSET            0xB000u
#define COMPUTE_NUM_THREAD_X        0xB81Cu
#define COMPUTE_PGM_LO              0xB830u
#define COMPUTE_PGM_HI              0xB834u
#define COMPUTE_PGM_RSRC1           0xB848u
#define COMPUTE_PGM_RSRC2           0xB84Cu
#define COMPUTE_TMPRING_SIZE        0xB860u
#define COMPUTE_USER_DATA_0         0xB900u
#define COMPUTE_DISPATCH_INITIATOR  0xB800u
#define PKT3_SET_SH_REG             0x76u
#define PKT3_DISPATCH_DIRECT        0x15u

/* Hand-assembled RDNA3 (llvm-mc -mcpu=gfx1103): lane-id mbcnt, 64-bit
 * flat store of 0x5A5A5A5A through user SGPR0/1. */
static const unsigned int kernel_code[] = {
    0xD71F0000u, 0x000100C1u,  /* v_mbcnt_lo_u32_b32 v0, -1, 0 */
    0x30000082u,               /* v_lshlrev_b32 v0, 2, v0      */
    0xD5250002u, 0x00000100u,  /* v_add_nc_u32 v2, v0, s0      */
    0x7E060281u,               /* v_mov_b32 v3, s1             */
    0x7E0802FFu, 0x5A5A5A5Au,  /* v_mov_b32 v4, imm            */
    0xDC680000u, 0x007C0402u,  /* flat_store_b32 v[2:3], v4    */
    0xBFB00000u,               /* s_endpgm                     */
};

static unsigned int pkt3(unsigned op, unsigned count, unsigned shader_type) {
    return (3u << 30) | (count << 16) | (shader_type << 8) | op;
}

static int emit_set_sh_reg(unsigned int *out, unsigned first_index,
                           const unsigned int *values, unsigned n) {
    unsigned i = 0;
    out[i++] = pkt3(PKT3_SET_SH_REG, n, 0);
    out[i++] = (first_index - SI_SH_REG_OFFSET) >> 2;
    for (unsigned v = 0; v < n; ++v) out[i++] = values[v];
    return (int)i;
}

static int build_dispatch(unsigned int *ib, unsigned long long code_va,
                          unsigned long long c_va) {
    unsigned i = 0;
    i += (unsigned)emit_set_sh_reg(ib + i, (COMPUTE_PGM_LO - SI_SH_REG_OFFSET) >> 2,
                                   (unsigned[]){(unsigned)(code_va >> 8),
                                                (unsigned)(code_va >> 40)}, 2);
    i += (unsigned)emit_set_sh_reg(ib + i, (COMPUTE_PGM_RSRC1 - SI_SH_REG_OFFSET) >> 2,
                                   (unsigned[]){(1u << 0) | (1u << 20) | (1u << 21) | (1u << 30),
                                                2u << 1}, 2);
    i += (unsigned)emit_set_sh_reg(ib + i, (COMPUTE_TMPRING_SIZE - SI_SH_REG_OFFSET) >> 2,
                                   (unsigned[]){0u}, 1);
    i += (unsigned)emit_set_sh_reg(ib + i, (COMPUTE_USER_DATA_0 - SI_SH_REG_OFFSET) >> 2,
                                   (unsigned[]){(unsigned)(c_va & 0xFFFFFFFFu),
                                                (unsigned)(c_va >> 32)}, 2);
    i += (unsigned)emit_set_sh_reg(ib + i, (COMPUTE_NUM_THREAD_X - SI_SH_REG_OFFSET) >> 2,
                                   (unsigned[]){64u, 1u, 1u}, 3);
    ib[i++] = pkt3(PKT3_DISPATCH_DIRECT, 3, 1);
    ib[i++] = 1; ib[i++] = 1; ib[i++] = 1;
    ib[i++] = (1u << 0) | (1u << 2) | (1u << 6) | (1u << 15);
    ib[i++] = pkt3(0x10, 0, 0);  /* NOP */
    return (int)i;
}

static unsigned long long gem_create(int drm, unsigned long long size) {
    struct { uint64_t bo_size, alignment, domains, domain_flags; } in = {
        size, 4096, AMDGPU_GEM_DOMAIN_GTT, 0};
    union { typeof(in) in; uint64_t handle; } u;
    memcpy(&u, &in, sizeof in);
    if (ioctl(drm, AMDGPU_GEM_CREATE_IOC, &u) < 0) {
        fprintf(stderr, "GEM_CREATE errno %d\n", errno);
        return 0;
    }
    return u.handle;
}

static unsigned long long gem_mmap_offset(int drm, uint32_t handle) {
    union { struct { uint32_t handle, pad; } in; uint64_t offset; } u;
    u.in.handle = handle;
    u.in.pad = 0;
    if (ioctl(drm, AMDGPU_GEM_MMAP_IOC, &u) < 0) {
        fprintf(stderr, "GEM_MMAP errno %d\n", errno);
        return (unsigned long long)-1;
    }
    return u.offset;
}

static void gem_va_map(int drm, uint32_t handle, unsigned long long va,
                       unsigned long long offset_in_bo, unsigned long long size) {
    struct {
        uint32_t handle, pad, operation, flags;
        uint64_t va_address, offset_in_bo, map_size;
    } args = {handle, 0, 1, (1u << 1) | (1u << 2) | (1u << 4),
              va, offset_in_bo, size};
    if (ioctl(drm, AMDGPU_GEM_VA_IOC, &args) < 0)
        fprintf(stderr, "GEM_VA errno %d (va %llx)\n", errno,
                (unsigned long long)va);
}

int main(void) {
    int kfd = open("/dev/kfd", O_RDWR);
    int drm = open("/dev/dri/renderD128", O_RDWR);
    if (kfd < 0 || drm < 0) { perror("open"); return 1; }

    struct kfd_ioctl_get_version_args v = {0};
    if (getenv("KFD_NO_VERSION") == NULL) {
        if (ioctl(kfd, AMDKFD_IOC_GET_VERSION, &v)) { perror("GET_VERSION"); return 1; }
        printf("kfd version %u.%u\n", v.major_version, v.minor_version);
    }

    unsigned gpu_id = 0;
    for (int node = 0; node < 64 && !gpu_id; ++node) {
        char path[128];
        snprintf(path, sizeof path,
                 "/sys/class/kfd/kfd/topology/nodes/%d/gpu_id", node);
        FILE *f = fopen(path, "r");
        unsigned value = 0;
        if (f && fscanf(f, "%u", &value) == 1) gpu_id = value;
        if (f) fclose(f);
    }
    if (!gpu_id) { fprintf(stderr, "no gpu_id\n"); return 1; }
    printf("gpu_id %u\n", gpu_id);

    struct kfd_ioctl_acquire_vm_args av = {.drm_fd = drm, .gpu_id = gpu_id};
    if (ioctl(kfd, AMDKFD_IOC_ACQUIRE_VM, &av)) { perror("ACQUIRE_VM"); return 1; }
    printf("VM acquired\n");

    /* Queue memory: KFD-owned GTT allocations, each its own exact-size
     * VM mapping (kfd_queue_buffer_get requirement). */
    const unsigned long long kfd_va = 0x200000000ull;
    struct kfd_ioctl_alloc_memory_of_gpu_args aring = {.va_addr = kfd_va, .size = 0x10000, .gpu_id = gpu_id, .flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE};
    struct kfd_ioctl_alloc_memory_of_gpu_args awptr = {.va_addr = kfd_va + 0x100000, .size = 0x1000, .gpu_id = gpu_id, .flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE};
    struct kfd_ioctl_alloc_memory_of_gpu_args arptr = {.va_addr = kfd_va + 0x110000, .size = 0x1000, .gpu_id = gpu_id, .flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE};
    struct kfd_ioctl_alloc_memory_of_gpu_args acsr = {.va_addr = kfd_va + 0x200000, .size = 0x401000, .gpu_id = gpu_id, .flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE};
    struct kfd_ioctl_alloc_memory_of_gpu_args aeop = {.va_addr = kfd_va + 0x700000, .size = 0x1000, .gpu_id = gpu_id, .flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE};
    struct kfd_ioctl_alloc_memory_of_gpu_args *allocs[] = {&aring, &awptr, &arptr, &acsr, &aeop};
    for (unsigned i = 0; i < 5; ++i) {
        if (ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, allocs[i])) {
            fprintf(stderr, "ALLOC %u errno %d\n", i, errno);
            return 1;
        }
        struct kfd_ioctl_map_memory_to_gpu_args m = {
            .handle = allocs[i]->handle,
            .device_ids_array_ptr = (unsigned long long)&gpu_id,
            .n_devices = 1};
        if (ioctl(kfd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &m)) {
            fprintf(stderr, "MAP %u errno %d\n", i, errno);
            return 1;
        }
    }
    printf("queue memory allocated and mapped\n");

    /* GEM object for code + output, mapped into the shared GPUVM */
    unsigned long long bo_handle = 0;
    const unsigned long long gem_va = 0x100000000ull;
    if (getenv("KFD_NO_GEM") == NULL) {
        bo_handle = gem_create(drm, 0x8000);
        if (!bo_handle) return 1;
        gem_va_map(drm, (uint32_t)bo_handle, gem_va, 0, 0x8000);
    }

    unsigned char *gem_cpu = NULL;
    unsigned char gem_stack[0x8000];
    if (bo_handle) {
        unsigned long long mmap_off = gem_mmap_offset(drm, (uint32_t)bo_handle);
        gem_cpu = mmap(NULL, 0x8000, PROT_READ | PROT_WRITE,
                       MAP_SHARED, drm, mmap_off);
        if (gem_cpu == MAP_FAILED) { perror("mmap gem"); return 1; }
    } else {
        gem_cpu = gem_stack;
        memset(gem_stack, 0, sizeof gem_stack);
    }
    memcpy(gem_cpu, kernel_code, sizeof kernel_code);
    for (unsigned i = 0; i < 512; ++i)
        memcpy(gem_cpu + 0x1000 + i * 8,
               "\xef\xbe\xad\xde\xef\xbe\xad\xde", 8);

    /* CREATE_QUEUE with node-exact sizing */
    struct kfd_ioctl_create_queue_args q = {0};
    q.ring_base_address = aring.va_addr;
    q.write_pointer_address = awptr.va_addr;
    q.read_pointer_address = arptr.va_addr;
    q.ring_size = 0x10000;
    q.gpu_id = gpu_id;
    q.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
    q.queue_percentage = 100;
    q.queue_priority = 1;
    q.eop_buffer_address = aeop.va_addr;
    q.eop_buffer_size = 0x1000;
    q.ctx_save_restore_address = acsr.va_addr;
    q.ctx_save_restore_size = 0x3FE000;
    q.ctl_stack_size = 8192;
    if (ioctl(kfd, AMDKFD_IOC_CREATE_QUEUE, &q)) {
        fprintf(stderr, "CREATE_QUEUE errno %d\n", errno);
        return 1;
    }
    printf("queue %u created, doorbell_offset %llx\n",
           q.queue_id, (unsigned long long)q.doorbell_offset);

    /* Write the dispatch and ring the doorbell (wptr in dwords). */
    /* KFD BOs CPU-map through the DRM file, not the kfd device */
    unsigned char *ring = mmap(NULL, 0x10000, PROT_READ | PROT_WRITE,
                               MAP_SHARED, drm, aring.mmap_offset);
    unsigned char *wptr_map = mmap(NULL, 0x1000, PROT_READ | PROT_WRITE,
                                   MAP_SHARED, drm, awptr.mmap_offset);
    unsigned char *rptr_map = mmap(NULL, 0x1000, PROT_READ | PROT_WRITE,
                                   MAP_SHARED, drm, arptr.mmap_offset);
    if (ring == MAP_FAILED || wptr_map == MAP_FAILED || rptr_map == MAP_FAILED) {
        perror("mmap queue memory");
        return 1;
    }
    unsigned int *ib = (unsigned int *)ring;
    int dwords = build_dispatch(ib, gem_va, gem_va + 0x1000);
    unsigned wptr_bytes = (unsigned)dwords * 4u;
    /* KFD_DB_MODE selects the write-pointer/doorbell unit convention:
     * 0 = wptr bytes, doorbell dwords (default); 1 = both bytes;
     * 2 = both dwords; 3 = wptr dwords, doorbell bytes. */
    unsigned mode = getenv("KFD_DB_MODE") ? (unsigned)atoi(getenv("KFD_DB_MODE")) : 0u;
    unsigned wptr_val = (mode == 1 || mode == 3) ? wptr_bytes : wptr_bytes / 4;
    unsigned db_val = (mode == 1 || mode == 2) ? wptr_bytes : wptr_bytes / 4;
    if (mode >= 4) { wptr_val = wptr_bytes; db_val = wptr_bytes / 4; }
    *(volatile unsigned int *)wptr_map = wptr_val;
    unsigned char *db = mmap(NULL, 0x2000, PROT_READ | PROT_WRITE, MAP_SHARED,
                             kfd, q.doorbell_offset & ~0xFFFull);
    if (db == MAP_FAILED) { perror("mmap doorbell"); return 1; }
    *(volatile unsigned int *)(db + (q.doorbell_offset & 0xFFF)) = db_val;
    printf("dispatch written (%d dwords), wptr %u, doorbell %u (mode %u)\n",
           dwords, wptr_val, db_val, mode);
    printf("doorbell readback: in-page offset %u, value now %u, page0 %u\n",
           (unsigned)(q.doorbell_offset & 0xFFF),
           *(volatile unsigned int *)(db + (q.doorbell_offset & 0xFFF)),
           *(volatile unsigned int *)db);

    unsigned rptr_target = (mode == 1 || mode == 3) ? wptr_bytes : wptr_bytes / 4;
    for (int i = 0; i < 1000; ++i) {
        unsigned rptr;
        memcpy(&rptr, rptr_map, 4);
        if (rptr >= rptr_target) break;
        usleep(10000);
    }
    unsigned rptr;
    memcpy(&rptr, rptr_map, 4);
    int bad = 0;
    for (unsigned i = 0; i < 64; ++i) {
        unsigned long long out;
        memcpy(&out, gem_cpu + 0x1000 + i * 8, 8);
        if (out != 0x5A5A5A5A5A5A5A5Aull) ++bad;
    }
    if (bad == 0) {
        printf("KFD VERIFIED: all 64 output slots contain 0x5A5A5A5A\n");
        return 0;
    }
    printf("KFD dispatch not confirmed; %d/64 wrong, rptr %u target %u\n",
           bad, rptr, rptr_target);
    return 1;
}
