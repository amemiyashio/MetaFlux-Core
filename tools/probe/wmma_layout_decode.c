/* WMMA fragment-layout decoder for gfx1103 (RDNA3) via the AQL path.
 *
 * Runs the same wmma_decode kernel with different host stagings:
 *  phase 1 (L_C):   A = identity-linear, B = shifted diagonal j=0..15
 *                   C[m][n] = (m == (n+j)%16) -> lit positions decode
 *                   the C store layout.
 *  phase 2 (L_A):   A = linear codes (a_lin[x] = x+1), B = identity-linear
 *                   C[m][n] = A_hw(m,n) = l_A(m,n)*16 + s_A(m,n) + 1.
 *  phase 3 (L_B):   A = identity-linear, B = linear codes
 *                   C[m][n] = B_hw(m,n) = l_B(m,n)*16 + s_B(m,n) + 1.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hsa/hsa.h>
#include <stdint.h>
typedef _Float16 f16;

static hsa_agent_t g_gpu = {0};
static hsa_region_t g_kernarg = {0};
static hsa_region_t g_fine = {0};

static hsa_status_t find_gpu(hsa_agent_t agent, void *data) {
    hsa_device_type_t type;
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (type == HSA_DEVICE_TYPE_GPU && g_gpu.handle == 0) g_gpu = agent;
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_regions(hsa_region_t region, void *data) {
    hsa_region_segment_t segment;
    hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment);
    if (segment != HSA_REGION_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    uint32_t flags = 0;
    hsa_region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags);
    if ((flags & HSA_REGION_GLOBAL_FLAG_KERNARG) && g_kernarg.handle == 0)
        g_kernarg = region;
    if ((flags & HSA_REGION_GLOBAL_FLAG_FINE_GRAINED) && g_fine.handle == 0)
        g_fine = region;
    return HSA_STATUS_SUCCESS;
}

#define DIM 16
static hsa_queue_t *queue = NULL;
static hsa_executable_t exec = {0};
static uint64_t kernel_object = 0;
static void *kernarg_ptr = NULL;
static f16 *a_mem, *b_mem;  /* fine-grained host+GPU visible */
static float *c_mem;

static int run_once(const char *label, float *outs) {
    void *a_p = a_mem, *b_p = b_mem, *c_p = c_mem;
    memcpy(kernarg_ptr, &a_p, sizeof(void *));
    memcpy((char *)kernarg_ptr + 8, &b_p, sizeof(void *));
    memcpy((char *)kernarg_ptr + 16, &c_p, sizeof(void *));

    hsa_kernel_dispatch_packet_t packet;
    memset(&packet, 0, sizeof(packet));
    uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                      (1 << HSA_PACKET_HEADER_BARRIER) |
                      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    packet.header = header;
    packet.setup = 1u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
    packet.workgroup_size_x = 32;
    packet.workgroup_size_y = 1;
    packet.workgroup_size_z = 1;
    packet.grid_size_x = 32;
    packet.grid_size_y = 1;
    packet.grid_size_z = 1;
    packet.kernel_object = kernel_object;
    packet.kernarg_address = kernarg_ptr;
    packet.completion_signal = *(hsa_signal_t *)&(hsa_signal_t){0};

    hsa_signal_t signal;
    if (hsa_signal_create(1, 0, NULL, &signal) != HSA_STATUS_SUCCESS) return 1;
    packet.completion_signal = signal;

    uint64_t index = hsa_queue_add_write_index_screlease(queue, 1);
    hsa_kernel_dispatch_packet_t *ring =
        (hsa_kernel_dispatch_packet_t *)queue->base_address;
    uint32_t slot = (uint32_t)(index % queue->size);
    memcpy(&ring[slot], &packet, sizeof(packet));
    __atomic_store_n(&ring[slot].header, header, __ATOMIC_RELEASE);
    hsa_signal_store_screlease(queue->doorbell_signal, (int64_t)index);
    hsa_signal_value_t val = hsa_signal_wait_scacquire(
        signal, HSA_SIGNAL_CONDITION_EQ, 0, 2000000000ull, HSA_WAIT_STATE_BLOCKED);
    hsa_signal_destroy(signal);
    if (val != 0) {
        printf("%s: TIMEOUT\n", label);
        return 1;
    }
    (void)outs;
    return 0;
}

static void stage_linear_identity(f16 *m) {
    for (int i = 0; i < DIM; ++i)
        for (int j = 0; j < DIM; ++j)
            m[i * DIM + j] = (i == j) ? (_Float16)1.0f : (_Float16)0.0f;
}

static void stage_shift_diag(f16 *m, int j) {
    for (int i = 0; i < DIM; ++i)
        for (int k = 0; k < DIM; ++k)
            m[i * DIM + k] = (k == ((i + j) % DIM)) ? (_Float16)1.0f : (_Float16)0.0f;
}

int main(int argc, char **argv) {
    const char *hsaco = argc > 1 ? argv[1] : "/tmp/wmma_decode.hsaco";

    hsa_init();
    hsa_iterate_agents(find_gpu, NULL);
    hsa_agent_iterate_regions(g_gpu, find_regions, NULL);

    FILE *f = fopen(hsaco, "rb");
    if (!f) { perror("hsaco"); return 1; }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc(size);
    if (fread(buf, 1, size, f) != (size_t)size) return 1;
    fclose(f);

    hsa_code_object_reader_t reader;
    hsa_code_object_reader_create_from_memory(buf, size, &reader);
    hsa_executable_create_alt(HSA_PROFILE_BASE,
                              HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &exec);
    hsa_status_t lst = hsa_executable_load_agent_code_object(exec, g_gpu, reader, NULL, NULL);
    if (lst != HSA_STATUS_SUCCESS) {
        const char *estr = NULL;
        hsa_status_string(lst, &estr);
        fprintf(stderr, "load failed: 0x%x %s\n", lst, estr ? estr : "");
        return 1;
    }
    hsa_executable_freeze(exec, NULL);
    hsa_executable_symbol_t symbol;
    if (hsa_executable_get_symbol_by_name(exec, "wmma_decode.kd", &g_gpu, &symbol)) {
        fprintf(stderr, "symbol wmma_decode.kd not found\n");
        return 1;
    }
    hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                                   &kernel_object);

    hsa_queue_create(g_gpu, 256, HSA_QUEUE_TYPE_MULTI, NULL, NULL,
                     UINT32_MAX, UINT32_MAX, &queue);

    hsa_memory_allocate(g_kernarg, 32, &kernarg_ptr);
    hsa_memory_allocate(g_fine, DIM * DIM * sizeof(f16), (void **)&a_mem);
    hsa_memory_allocate(g_fine, DIM * DIM * sizeof(f16), (void **)&b_mem);
    hsa_memory_allocate(g_fine, DIM * DIM * sizeof(float), (void **)&c_mem);

    /* C layout tables: lit_c[shift][position] */
    static int c_of_pos[DIM * DIM];      /* position -> n - m offset known */
    int decode_c[DIM * DIM];
    memset(decode_c, -1, sizeof decode_c);
    f16 ident[DIM * DIM];
    stage_linear_identity(ident);

    for (int j = 0; j < DIM; ++j) {
        stage_shift_diag(b_mem, j);
        memcpy(a_mem, ident, sizeof ident);
        memset(c_mem, 0, DIM * DIM * sizeof(float));
        char label[64];
        snprintf(label, sizeof label, "LC shift %d", j);
        if (run_once(label, c_mem)) return 1;
        for (int p = 0; p < DIM * DIM; ++p)
            if (c_mem[p] > 0.5f) decode_c[p] = j;
    }
    /* position p holds C element (m, n): from j = (m - n) % 16.
     * Fix p's (row/col pair) with the value constraint: not fully unique
     * per position yet; resolve with one more run: A = linear codes,
     * B = identity: C[m][n] = m*16+n+1 gives (m,n) directly. */
    f16 lin[DIM * DIM];
    for (int i = 0; i < DIM; ++i)
        for (int k = 0; k < DIM; ++k)
            lin[i * DIM + k] = (_Float16)(float)(i * DIM + k + 1);
    memcpy(a_mem, lin, sizeof lin);
    stage_linear_identity(b_mem);
    memset(c_mem, 0, DIM * DIM * sizeof(float));
    if (run_once("LC resolve", c_mem)) return 1;
    int pos_m[DIM * DIM], pos_n[DIM * DIM];
    int resolved = 0;
    for (int p = 0; p < DIM * DIM; ++p) {
        int v = (int)c_mem[p] - 1;
        pos_m[p] = v / DIM;
        pos_n[p] = v % DIM;
        if (v >= 0 && v < DIM * DIM) ++resolved;
    }
    printf("C layout resolved: %d/%d positions\n", resolved, DIM * DIM);

    /* A layout: A = linear codes -> C[m][n] = l*16 + s + 1
     * (lane l = code/32 would need 32 lanes; here lane = code/16,
     * slot = code%16, using DIM=16 staging so code = pos_in_row_block) */
    f16 alin[DIM * DIM];
    for (int i = 0; i < DIM * DIM; ++i) alin[i] = (_Float16)(float)(i + 1);
    memcpy(a_mem, alin, sizeof alin);
    stage_linear_identity(b_mem);
    memset(c_mem, 0, DIM * DIM * sizeof(float));
    if (run_once("LA", c_mem)) return 1;
    printf("A fragment layout (C position p -> A linear source index):\n");
    for (int lane = 0; lane < 4; ++lane) {
        printf("  lane %2d slots:", lane);
        for (int s = 0; s < 8; ++s) {
            int p = lane * 8 + s;
            printf(" %4d", (int)c_mem[p] - 1);
        }
        printf("\n");
    }

    /* B layout: B = linear codes -> C[m][n] = l*16 + s + 1 */
    f16 blin[DIM * DIM];
    for (int i = 0; i < DIM * DIM; ++i) blin[i] = (_Float16)(float)(i + 1);
    stage_linear_identity(a_mem);
    memcpy(b_mem, blin, sizeof blin);
    memset(c_mem, 0, DIM * DIM * sizeof(float));
    if (run_once("LB", c_mem)) return 1;
    printf("B fragment layout (C position p -> B linear source index):\n");
    for (int lane = 0; lane < 4; ++lane) {
        printf("  lane %2d slots:", lane);
        for (int s = 0; s < 8; ++s) {
            int p = lane * 8 + s;
            printf(" %4d", (int)c_mem[p] - 1);
        }
        printf("\n");
    }

    /* C store layout: position p holds C element (m, n) */
    printf("C store layout (position -> (m,n)), first 4 lanes:\n");
    for (int lane = 0; lane < 4; ++lane) {
        printf("  lane %2d:", lane);
        for (int s = 0; s < 8; ++s) {
            int p = lane * 8 + s;
            printf(" (%2d,%2d)", pos_m[p], pos_n[p]);
        }
        printf("\n");
    }
    return 0;
}
