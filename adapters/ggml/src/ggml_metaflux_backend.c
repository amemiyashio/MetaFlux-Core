/* MetaFlux ggml backend.
 *
 * An unmodified llama.cpp resolves its ggml backends from shared objects at
 * startup, so this module is the application-side entry to the repository's own
 * GPU execution: the client loads it from its backend path, lists the MetaFlux
 * device and hands it the tensors it can hold. Nothing here interposes a client
 * symbol and nothing here loads a CUDA library, which is what makes the path
 * direct.
 *
 * The module resolves ggml's ABI from the client that loads it, so it is built
 * against the pinned client revision named in
 * toolchains/llama-cpp-client-1.json; the backend api_version must equal the
 * client's own constant or the client refuses the module.
 *
 * Scope today: the device entry, its properties, and a buffer type whose
 * allocations are page-aligned host ranges the device reaches through the
 * bridge's registration. Operator execution arrives with the dispatch that
 * follows this same route, one family at a time.
 */

/* posix_memalign is what gives a buffer its page alignment. */
#define _POSIX_C_SOURCE 200809L

#include "metaflux_compute.h"
#include "metaflux_quant.h"

#include "ggml-backend-impl.h"

#include "kfd_driver_bridge.h"
#include "metaflux_matmul.h"
#include "metaflux_ops.h"
#include "metaflux_queue.h"
#include "metaflux_tensor.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define METAFLUX_BACKEND_NAME "MetaFlux"
#define METAFLUX_DEVICE_NAME  "MetaFlux0"
#define METAFLUX_DEVICE_DESC  "MetaFlux direct KFD execution on gfx1103"

/* -------------------------------------------------------------- execution */

/* The bridge owns the device queue and the kernel code object; a client process
 * brings it up once and every node the backend claims runs through it. Nothing
 * here is CUDA: the bridge talks to /dev/kfd directly. */
static int metaflux_bridge_state = -1; /* -1 unknown, 1 up, 0 unavailable */

static bool metaflux_bridge_up(void) {
    if (metaflux_bridge_state < 0) {
        metaflux_bridge_state = (mf_runtime_amd_init() == 0) ? 1 : 0;
        if (metaflux_bridge_state == 0) {
            fprintf(stderr, "MetaFlux backend: the KFD bridge is unavailable, so no operator is "
                            "claimed and the client keeps the graph where it is\n");
        }
    }
    return metaflux_bridge_state == 1;
}

static float metaflux_op_param_f32(const struct ggml_tensor * node, int index) {
    float value = 0.0f;
    memcpy(&value, &node->op_params[index], sizeof(value));
    return value;
}

/* A unit norm weight, allocated once per hidden size, for the RMSNorm nodes the
 * client builds without one. */
/* RMSNorm over contiguous rows of an F32 tensor, as the repository's kernel
 * implements it. */
static bool metaflux_norm_shape(const struct ggml_tensor * node, uint32_t * rows, uint32_t * hidden,
                               float * eps) {
    if (node == NULL || node->op != GGML_OP_RMS_NORM || node->src[0] == NULL) {
        return false;
    }
    const struct ggml_tensor * x = node->src[0];
    const struct ggml_tensor * gamma = node->src[1];
    if (node->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[0] <= 0 || x->ne[1] <= 0 || node->ne[0] != x->ne[0] || node->ne[1] != x->ne[1] ||
        node->ne[2] != 1 || node->ne[3] != 1) {
        return false;
    }
    if (gamma != NULL && (gamma->type != GGML_TYPE_F32 || gamma->ne[0] != x->ne[0] || gamma->ne[1] != 1)) {
        return false;
    }
    if ((size_t) x->nb[1] != (size_t) x->ne[0] * sizeof(float) ||
        (size_t) node->nb[1] != (size_t) node->ne[0] * sizeof(float)) {
        return false;
    }
    *rows = (uint32_t) x->ne[1];
    *hidden = (uint32_t) x->ne[0];
    *eps = metaflux_op_param_f32(node, 0);
    return true;
}

/* Flat add/multiply; GPU-compute also accepts a contiguous broadcast row. */
static bool metaflux_elementwise_shape(const struct ggml_tensor * node, uint32_t * elements) {
    if (node == NULL || (node->op != GGML_OP_ADD && node->op != GGML_OP_MUL) || node->src[0] == NULL ||
        node->src[1] == NULL) {
        return false;
    }
    const struct ggml_tensor * a = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    if (node->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return false;
    }
    if (a->ne[0]<=0 || a->ne[1]<=0 || (uint64_t)a->ne[0]*(uint64_t)a->ne[1]>UINT32_MAX-255U ||
        a->ne[0] != b->ne[0] || (a->ne[1] != b->ne[1] && !(mf_gpu_compute_enabled() && b->ne[1]==1)) ||
        node->ne[0] != a->ne[0] || node->ne[1] != a->ne[1] ||
        a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1 ||
        node->ne[2]!=1 || node->ne[3]!=1 || a->nb[0]!=4 || b->nb[0]!=4 || node->nb[0]!=4) {
        return false;
    }
    const size_t row_bytes = (size_t) a->ne[0] * sizeof(float);
    if ((size_t) a->nb[1] != row_bytes || (size_t) b->nb[1] != row_bytes ||
        (size_t) node->nb[1] != row_bytes) {
        return false;
    }
    /* Whether the bytes are placed and whether the ranges overlap is decided at
     * dispatch: the scheduler asks about a node before it allocates the graph. */
    *elements = (uint32_t) (a->ne[0] * a->ne[1]);
    return true;
}

/* A single flat pass reads element i then writes element i, so overlapping
 * buffers are only safe when the destination shares an operand's address. */
static bool metaflux_elementwise_ranges_ok(const struct ggml_tensor * node) {
    const struct ggml_tensor * a = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    if (node->data == NULL || a->data == NULL || b->data == NULL) {
        return false;
    }
    const size_t bytes=ggml_nbytes(node),b_bytes=ggml_nbytes(b);
    const uintptr_t dst=(uintptr_t)node->data,pa=(uintptr_t)a->data,pb=(uintptr_t)b->data;
    return (dst==pa || dst+bytes<=pa || pa+bytes<=dst) &&
        ((dst==pb && b_bytes==bytes) || dst+bytes<=pb || pb+b_bytes<=dst);
}

static bool metaflux_dispatch_norm(struct ggml_tensor * node) {
    uint32_t rows = 0, hidden = 0;
    float eps = 0.0f;
    if (!metaflux_norm_shape(node, &rows, &hidden, &eps) || node->data == NULL ||
        node->src[0]->data == NULL ||
        (node->src[1] != NULL && node->src[1]->data == NULL)) {
        return false;
    }
    mf_compute_norm_request request={0};
    request.rows=rows; request.hidden=hidden; request.eps=eps;
    if (!mf_tensor_address(node,&request.y) || !mf_tensor_address(node->src[0],&request.x)) return false;
    if (node->src[1] && !mf_tensor_address(node->src[1],&request.gamma)) return false;
    return mf_adapter_compute(MF_COMPUTE_NORM,&request,sizeof(request),NULL,0);
}

/* Fuse GGML_OP_RMS_NORM(x, gamma=NULL) + GGML_OP_MUL(norm, weight) into one rmsnorm_f32 launch
 * when the intermediate norm tensor has no other consumer in the graph. Bit-exact with unfused
 * execution because rmsnorm_f32 computes (x * inv_rms) * gamma in the exact same order. */
static bool metaflux_can_fuse_norm_mul(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                       struct ggml_tensor ** out_gamma) {
    if (index + 1 >= n_nodes) {
        return false;
    }
    struct ggml_tensor * norm = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * mul = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    if (norm == NULL || mul == NULL || ggml_is_empty(mul) ||
        norm->op != GGML_OP_RMS_NORM || norm->src[1] != NULL ||
        mul->op != GGML_OP_MUL || mul->src[0] == NULL || mul->src[1] == NULL) {
        return false;
    }
    uint32_t rows = 0, hidden = 0, elements = 0;
    float eps = 0.0f;
    if (!metaflux_norm_shape(norm, &rows, &hidden, &eps) ||
        !metaflux_elementwise_shape(mul, &elements) ||
        !metaflux_elementwise_ranges_ok(mul)) {
        return false;
    }
    if (mul->ne[0] != norm->ne[0] || mul->ne[1] != norm->ne[1]) {
        return false;
    }
    struct ggml_tensor * gamma = NULL;
    if (mul->src[0] == norm && mul->src[1] != norm) {
        gamma = mul->src[1];
    } else if (mul->src[1] == norm && mul->src[0] != norm) {
        gamma = mul->src[0];
    } else {
        return false;
    }
    if (gamma->type != GGML_TYPE_F32 || gamma->ne[0] != norm->ne[0] || gamma->ne[1] != 1 ||
        gamma->ne[2] != 1 || gamma->ne[3] != 1 || gamma->nb[0] != sizeof(float) ||
        norm->src[0]->data == NULL || mul->data == NULL || gamma->data == NULL) {
        return false;
    }
    const size_t bytes = ggml_nbytes(mul);
    const size_t gbytes = ggml_nbytes(gamma);
    const uintptr_t dst = (uintptr_t) mul->data;
    const uintptr_t px = (uintptr_t) norm->src[0]->data;
    const uintptr_t pg = (uintptr_t) gamma->data;
    if (!(dst == px || dst + bytes <= px || px + bytes <= dst)) {
        return false;
    }
    if (!((dst == pg && gbytes == bytes) || dst + bytes <= pg || pg + gbytes <= dst)) {
        return false;
    }
    for (int j = index + 2; j < n_nodes; ++j) {
        const struct ggml_tensor * later = ggml_graph_node((struct ggml_cgraph *) cgraph, j);
        if (later == NULL) continue;
        if (later->view_src == norm) return false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (later->src[s] == norm) return false;
        }
    }
    *out_gamma = gamma;
    return true;
}

static bool metaflux_ranges_disjoint(const void * a, size_t a_bytes, const void * b, size_t b_bytes) {
    const uintptr_t pa = (uintptr_t) a;
    const uintptr_t pb = (uintptr_t) b;
    return (pa + a_bytes <= pb) || (pb + b_bytes <= pa);
}

static bool metaflux_can_fuse_add_norm_mul(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                           struct ggml_tensor ** out_gamma) {
    if (index + 2 >= n_nodes) {
        return false;
    }
    struct ggml_tensor * add = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * norm = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    struct ggml_tensor * mul = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 2);
    if (add == NULL || norm == NULL || mul == NULL || ggml_is_empty(add) || ggml_is_empty(norm) ||
        ggml_is_empty(mul) || add->op != GGML_OP_ADD || norm->op != GGML_OP_RMS_NORM ||
        norm->src[0] != add || norm->src[1] != NULL) {
        return false;
    }
    uint32_t elements = 0;
    if (!metaflux_elementwise_shape(add, &elements) || !metaflux_elementwise_ranges_ok(add) ||
        add->src[0]->ne[1] != add->src[1]->ne[1]) {
        return false;
    }
    struct ggml_tensor * gamma = NULL;
    if (!metaflux_can_fuse_norm_mul(cgraph, index + 1, n_nodes, &gamma)) {
        return false;
    }
    const size_t bytes = ggml_nbytes(mul);
    const size_t gbytes = ggml_nbytes(gamma);
    if (!metaflux_ranges_disjoint(mul->data, bytes, add->data, bytes) ||
        !metaflux_ranges_disjoint(mul->data, bytes, add->src[0]->data, bytes) ||
        !metaflux_ranges_disjoint(mul->data, bytes, add->src[1]->data, bytes) ||
        !metaflux_ranges_disjoint(mul->data, bytes, gamma->data, gbytes) ||
        !metaflux_ranges_disjoint(add->data, bytes, gamma->data, gbytes)) {
        return false;
    }
    *out_gamma = gamma;
    return true;
}

static bool metaflux_dispatch_add_norm_mul(struct ggml_tensor * add, struct ggml_tensor * norm,
                                           struct ggml_tensor * mul, struct ggml_tensor * gamma) {
    uint32_t rows = 0, hidden = 0;
    float eps = 0.0f;
    if (!metaflux_norm_shape(norm, &rows, &hidden, &eps)) {
        return false;
    }
    mf_compute_residual_norm_request request = {0};
    request.norm.rows = rows;
    request.norm.hidden = hidden;
    request.norm.eps = eps;
    if (!mf_tensor_address(mul, &request.norm.y) ||
        !mf_tensor_address(add->src[0], &request.norm.x) ||
        !mf_tensor_address(gamma, &request.norm.gamma) ||
        !mf_tensor_address(add->src[1], &request.residual_in) ||
        !mf_tensor_address(add, &request.residual_out)) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_NORM, &request, sizeof(request), NULL, 0);
}

static bool metaflux_can_fuse_matmul_bias(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                          struct ggml_tensor ** out_bias) {
    if (index + 1 >= n_nodes) {
        return false;
    }
    struct ggml_tensor * mm = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * add = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    if (mm == NULL || add == NULL || ggml_is_empty(mm) || ggml_is_empty(add) ||
        mm->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD ||
        add->src[0] == NULL || add->src[1] == NULL) {
        return false;
    }
    if (mf_affine_weight_selected(mm->src[0]) || !mf_mul_mat_supported(mm)) {
        return false;
    }
    uint32_t elements = 0;
    if (!metaflux_elementwise_shape(add, &elements) || !metaflux_elementwise_ranges_ok(add) ||
        add->ne[0] != mm->ne[0] || add->ne[1] != mm->ne[1] ||
        add->nb[1] != mm->nb[1]) {
        return false;
    }
    struct ggml_tensor * bias = NULL;
    if (add->src[0] == mm && add->src[1] != mm) {
        bias = add->src[1];
    } else if (add->src[1] == mm && add->src[0] != mm) {
        bias = add->src[0];
    } else {
        return false;
    }
    if (bias->type != GGML_TYPE_F32 || bias->ne[0] != mm->ne[0] || bias->ne[1] != 1 ||
        bias->ne[2] != 1 || bias->ne[3] != 1 || bias->nb[0] != sizeof(float) ||
        bias->data == NULL || add->data == NULL ||
        (((uintptr_t) bias->data | (uintptr_t) add->data) & 15U) != 0U) {
        return false;
    }
    if (!metaflux_ranges_disjoint(add->data, ggml_nbytes(add), bias->data, ggml_nbytes(bias))) {
        return false;
    }
    for (int j = index + 2; j < n_nodes; ++j) {
        const struct ggml_tensor * later = ggml_graph_node((struct ggml_cgraph *) cgraph, j);
        if (later == NULL) continue;
        if (later->view_src == mm) return false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (later->src[s] == mm) return false;
        }
    }
    *out_bias = bias;
    return true;
}

static bool metaflux_dispatch_norm_fused_mul(struct ggml_tensor * norm, struct ggml_tensor * mul,
                                             struct ggml_tensor * gamma) {
    uint32_t rows = 0, hidden = 0;
    float eps = 0.0f;
    if (!metaflux_norm_shape(norm, &rows, &hidden, &eps)) {
        return false;
    }
    mf_compute_norm_request request = {0};
    request.rows = rows;
    request.hidden = hidden;
    request.eps = eps;
    if (!mf_tensor_address(mul, &request.y) ||
        !mf_tensor_address(norm->src[0], &request.x) ||
        !mf_tensor_address(gamma, &request.gamma)) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_NORM, &request, sizeof(request), NULL, 0);
}

static bool metaflux_dispatch_elementwise(struct ggml_tensor * node) {
    uint32_t elements = 0;
    if (!metaflux_elementwise_shape(node, &elements) || elements == 0 ||
        !metaflux_elementwise_ranges_ok(node)) {
        return false;
    }
    mf_compute_binary_request request={0};
    request.n=elements;
    request.b_elements=(uint32_t)ggml_nelements(node->src[1]);
    if (!mf_tensor_address(node,&request.c) || !mf_tensor_address(node->src[0],&request.a) ||
        !mf_tensor_address(node->src[1],&request.b)) return false;
    return mf_adapter_compute(node->op==GGML_OP_ADD ? MF_COMPUTE_ADD : MF_COMPUTE_MUL,&request,sizeof(request),NULL,0);
}

/* ------------------------------------------------------------------ device */

static const char * metaflux_dev_name(ggml_backend_dev_t dev) {
    (void) dev;
    return METAFLUX_DEVICE_NAME;
}

static const char * metaflux_dev_description(ggml_backend_dev_t dev) {
    (void) dev;
    return METAFLUX_DEVICE_DESC;
}

static void metaflux_dev_memory(ggml_backend_dev_t dev, size_t * free_bytes, size_t * total_bytes) {
    (void) dev;
    /* The device executes out of system memory, so the arena the client may use
     * is bounded by the host, not by a separate pool. */
    size_t available = 0;
    FILE * f = fopen("/proc/meminfo", "r");
    if (f != NULL) {
        char line[256];
        while (fgets(line, sizeof(line), f) != NULL) {
            size_t kib = 0;
            if (sscanf(line, "MemAvailable: %zu kB", &kib) == 1) {
                available = kib * 1024u;
                break;
            }
        }
        fclose(f);
    }
    if (free_bytes != NULL) {
        *free_bytes = available;
    }
    if (total_bytes != NULL) {
        *total_bytes = available;
    }
}

static enum ggml_backend_dev_type metaflux_dev_type(ggml_backend_dev_t dev) {
    (void) dev;
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void metaflux_dev_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name = metaflux_dev_name(dev);
    props->description = metaflux_dev_description(dev);
    props->type = metaflux_dev_type(dev);
    metaflux_dev_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async = false;
    /* Host-accessible storage does not implement these optional callbacks. */
    props->caps.host_buffer = false;
    props->caps.buffer_from_host_ptr = false;
    props->caps.events = false;
}

static ggml_backend_t metaflux_backend_create(ggml_backend_dev_t dev, const char * params);
static ggml_backend_buffer_type_t metaflux_buft(ggml_backend_dev_t dev);

/* Diagnostic: names the operators this backend does not claim, once each, so a
 * graph split can be attributed rather than guessed at. */
static void metaflux_trace_unclaimed(const struct ggml_tensor * op) {
    static long budget = -2;
    if (budget == -2) {
        const char * value = getenv("MF_BACKEND_TRACE_OPS");
        budget = (value != NULL) ? atol(value) : 0;
    }
    if (budget <= 0 || op == NULL) {
        return;
    }
    budget--;
    fprintf(stderr, "MetaFlux backend: unclaimed op=%d type=%d ne=%lld,%lld,%lld,%lld\n", (int) op->op,
            (int) op->type, (long long) op->ne[0], (long long) op->ne[1], (long long) op->ne[2],
            (long long) op->ne[3]);
    fflush(stderr);
}

static bool metaflux_dev_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    (void) dev;
    /* A wedged queue stops being claimed: the client routes new graphs to the CPU
     * rather than sending them to a device that will not answer. */
    if (!metaflux_bridge_up() || mf_kfd_bridge_is_wedged()) {
        return false;
    }
    /* Diagnostic filter: MF_METAFLUX_ONLY=<family> claims that one family alone
     * and leaves the rest to the CPU, so a corruption can be attributed to the
     * family whose presence causes it. Families: matmul, norm, ew, glu, rope,
     * attn. */
    static const char * only = NULL;
    if (only == NULL) {
        only = getenv("MF_METAFLUX_ONLY");
        if (only != NULL && only[0] == '\0') {
            only = NULL;
        }
    }
    if (only != NULL) {
        const char * family = (op->op == GGML_OP_MUL_MAT) ? "matmul"
                            : (op->op == GGML_OP_RMS_NORM) ? "norm"
                            : (op->op == GGML_OP_ADD || op->op == GGML_OP_MUL) ? "ew"
                            : (op->op == GGML_OP_GLU) ? "glu"
                            : (op->op == GGML_OP_ROPE) ? "rope"
                            : (op->op == GGML_OP_FLASH_ATTN_EXT) ? "attn"
                            : NULL;
        if (family == NULL || strstr(only, family) == NULL) {
            return false;
        }
    }
    /* Claim exactly what the dispatch below executes, so the client only routes
     * nodes this backend can actually run. */
    uint32_t rows = 0, hidden = 0, elements = 0;
    float eps = 0.0f;
    const bool claimed = metaflux_norm_shape(op, &rows, &hidden, &eps) ||
                         metaflux_elementwise_shape(op, &elements) || mf_ops_supported(op) ||
                         mf_mul_mat_supported(op);
    if (!claimed) {
        metaflux_trace_unclaimed(op);
    }
    return claimed;
}

static bool metaflux_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    (void) dev;
    return buft == metaflux_buft(dev);
}

static const struct ggml_backend_device_i metaflux_device_iface = {
    .get_name             = metaflux_dev_name,
    .get_description      = metaflux_dev_description,
    .get_memory           = metaflux_dev_memory,
    .get_type             = metaflux_dev_type,
    .get_props            = metaflux_dev_props,
    .init_backend         = metaflux_backend_create,
    .get_buffer_type      = metaflux_buft,
    .get_host_buffer_type = NULL,
    .buffer_from_host_ptr = NULL,
    .supports_op          = metaflux_dev_supports_op,
    .supports_buft        = metaflux_dev_supports_buft,
    .offload_op           = NULL,
    .event_new            = NULL,
    .event_free           = NULL,
    .event_synchronize    = NULL,
};

/* ------------------------------------------------------------- buffer type */

static const char * metaflux_buft_name(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return METAFLUX_BACKEND_NAME;
}

static size_t metaflux_buft_alignment(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return 4096;
}

static size_t metaflux_buft_max_size(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return SIZE_MAX;
}

static size_t metaflux_buft_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    (void) buft;
    return ggml_nbytes(tensor);
}

static bool metaflux_buft_is_host(ggml_backend_buffer_type_t buft) {
    (void) buft;
    /* The arena is host memory the device has mapped, so a host copy into it is
     * valid and the client may hand tensors to it directly. */
    return true;
}

/* ---------------------------------------------------------------- buffers */

static void metaflux_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer->context == NULL) {
        return;
    }
    mf_kfd_bridge_free(buffer->context, buffer->size);
}

static void * metaflux_buffer_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

static enum ggml_status metaflux_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    (void) buffer;
    (void) tensor;
    return GGML_STATUS_SUCCESS;
}

static void metaflux_buffer_memset(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value,
                                   size_t offset, size_t size) {
    (void) buffer;
    (void) mf_queue_flush();
    memset((char *) tensor->data + offset, value, size);
}

static void metaflux_buffer_set(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
                                size_t offset, size_t size) {
    (void) buffer;
    (void) mf_queue_flush();
    const uint64_t started = mf_repo_measurement_start();
    memcpy((char *) tensor->data + offset, data, size);
    mf_repo_measurement_transfer(started);
}

static void metaflux_buffer_get(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
                                size_t offset, size_t size) {
    (void) buffer;
    (void) mf_queue_flush();
    const uint64_t started = mf_repo_measurement_start();
    memcpy(data, (const char *) tensor->data + offset, size);
    mf_repo_measurement_transfer(started);
}

static void metaflux_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    (void) mf_queue_flush();
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i metaflux_buffer_iface = {
    .free_buffer   = metaflux_buffer_free,
    .get_base      = metaflux_buffer_base,
    .init_tensor   = metaflux_buffer_init_tensor,
    .memset_tensor = metaflux_buffer_memset,
    .set_tensor    = metaflux_buffer_set,
    .get_tensor    = metaflux_buffer_get,
    .set_tensor_2d = NULL,
    .get_tensor_2d = NULL,
    .cpy_tensor    = NULL,
    .clear         = metaflux_buffer_clear,
    .reset         = NULL,
};

static ggml_backend_buffer_t metaflux_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    if (size == 0) {
        return NULL;
    }
    void * base = NULL;
    uint64_t va = 0;
    /* The bridge's arena is host memory the device can address, so a tensor in
     * this buffer is readable by a kernel without a copy. */
    if (metaflux_bridge_up() && mf_kfd_bridge_alloc(size, &base, &va) == 0) {
        memset(base, 0, size);
        return ggml_backend_buffer_init(buft, metaflux_buffer_iface, base, size);
    }
    /* A device buffer must have a live mapping; surface allocation failure. */
    return NULL;
}

static const struct ggml_backend_buffer_type_i metaflux_buft_iface = {
    .get_name       = metaflux_buft_name,
    .alloc_buffer   = metaflux_buft_alloc_buffer,
    .get_alignment  = metaflux_buft_alignment,
    .get_max_size   = metaflux_buft_max_size,
    .get_alloc_size = metaflux_buft_alloc_size,
    .is_host        = metaflux_buft_is_host,
};

static ggml_backend_buffer_type_t metaflux_buft(ggml_backend_dev_t dev) {
    static struct ggml_backend_buffer_type buffer_type;
    buffer_type.iface = metaflux_buft_iface;
    buffer_type.device = dev;
    buffer_type.context = NULL;
    return &buffer_type;
}

/* ---------------------------------------------------------------- backend */

static const char * metaflux_backend_name(ggml_backend_t backend) {
    (void) backend;
    return METAFLUX_BACKEND_NAME;
}

static void metaflux_backend_free(ggml_backend_t backend) {
    free(backend);
}

/* Diagnostic identity of the last successfully submitted node. Used together
 * with the client's per-node evaluation callback, not inferred from buffers. */
static const struct ggml_tensor *last_gpu_node;
const struct ggml_tensor *mf_repo_last_gpu_node(void) { return last_gpu_node; }
/* The graph owns tensor identities. Another node, including an in-place or
 * strided view writer, may overwrite the same storage under a different name. */
struct prepared_input {
    const struct ggml_tensor *tensor;
    uintptr_t address;
    size_t bytes;
    uint64_t version;
};

static uint64_t input_version(struct prepared_input *input, const struct ggml_tensor *tensor) {
    static _Thread_local uint64_t sequence;
    if (!tensor || !tensor->data) return 0;
    if (input->tensor != tensor) {
        input->tensor = tensor;
        input->address = (uintptr_t)tensor->data;
        input->bytes = ggml_nbytes(tensor);
        input->version = ++sequence;
    }
    return input->version;
}

static void retire_written_input(struct prepared_input *input, uintptr_t output, size_t bytes) {
    if (!input->tensor) return;
    const uintptr_t start = input->address;
    if (start <= output ? output-start < input->bytes : start-output < bytes)
        input->tensor = NULL;
}

static enum ggml_status metaflux_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    (void) backend;
    if (!metaflux_bridge_up()) {
        return GGML_STATUS_FAILED;
    }
    struct prepared_input positions={0}, activation={0};
    static int reuse_cached = -1;
    if (reuse_cached < 0) {
        const char *mode = getenv("MF_GRAPH_REUSE");
        reuse_cached = (!mode || strcmp(mode,"both")==0) ? 3 :
                       (strcmp(mode,"rope")==0 ? 1 : (strcmp(mode,"cast")==0 ? 2 : 0));
    }
    const bool rope_enabled = (reuse_cached & 1) != 0;
    const bool cast_enabled = (reuse_cached & 2) != 0;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    int last_exec = -1;
    for (int i = n_nodes - 1; i >= 0; --i) {
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        if (!ggml_is_empty(node) && !mf_meta_op(node) && node->op != GGML_OP_NONE) {
            last_exec = i;
            break;
        }
    }
    if (last_exec > 0) {
        mf_queue_set_graph_async(true);
    }
    static int fuse_norm_mul_cached = -1;
    if (fuse_norm_mul_cached < 0) {
        const char *fuse_env = getenv("MF_METAFLUX_FUSE_NORM_MUL");
        fuse_norm_mul_cached = (!fuse_env || strcmp(fuse_env, "0") != 0) ? 1 : 0;
    }
    static int fuse_res_norm_cached = -1;
    if (fuse_res_norm_cached < 0) {
        const char *res_env = getenv("MF_METAFLUX_FUSE_RES_NORM");
        fuse_res_norm_cached = (!res_env || strcmp(res_env, "0") != 0) ? 1 : 0;
    }
    static int fuse_mm_bias_cached = -1;
    if (fuse_mm_bias_cached < 0) {
        const char *bias_env = getenv("MF_METAFLUX_FUSE_MM_BIAS");
        fuse_mm_bias_cached = (!bias_env || strcmp(bias_env, "0") != 0) ? 1 : 0;
    }
    for (int i = 0; i < n_nodes; ++i) {
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        /* Microbatches without requested logits can contain zero-row nodes.
         * Like the client CPU backend, skip them without touching storage. */
        if (ggml_is_empty(node)) {
            continue;
        }
        /* Final compute node releases SYSTEM coherence and drains before host readback. */
        if (i == last_exec) {
            mf_queue_set_graph_async(false);
        }
        struct ggml_tensor * fused_gamma = NULL;
        if (fuse_res_norm_cached != 0 &&
            metaflux_can_fuse_add_norm_mul(cgraph, i, n_nodes, &fused_gamma)) {
            struct ggml_tensor * norm_node = ggml_graph_node(cgraph, i + 1);
            struct ggml_tensor * mul_node = ggml_graph_node(cgraph, i + 2);
            if (i + 2 == last_exec) {
                mf_queue_set_graph_async(false);
            }
            if (metaflux_dispatch_add_norm_mul(node, norm_node, mul_node, fused_gamma)) {
                if (positions.tensor || activation.tensor) {
                    const size_t add_bytes = ggml_nbytes(node);
                    const size_t mul_bytes = ggml_nbytes(mul_node);
                    retire_written_input(&positions, (uintptr_t) node->data, add_bytes);
                    retire_written_input(&activation, (uintptr_t) node->data, add_bytes);
                    retire_written_input(&positions, (uintptr_t) mul_node->data, mul_bytes);
                    retire_written_input(&activation, (uintptr_t) mul_node->data, mul_bytes);
                }
                last_gpu_node = mul_node;
                i += 2;
                continue;
            }
        }
        if (fuse_norm_mul_cached != 0 &&
            metaflux_can_fuse_norm_mul(cgraph, i, n_nodes, &fused_gamma)) {
            struct ggml_tensor * mul_node = ggml_graph_node(cgraph, i + 1);
            if (i + 1 == last_exec) {
                mf_queue_set_graph_async(false);
            }
            if (metaflux_dispatch_norm_fused_mul(node, mul_node, fused_gamma)) {
                if (positions.tensor || activation.tensor) {
                    const size_t bytes = ggml_nbytes(mul_node);
                    retire_written_input(&positions, (uintptr_t) mul_node->data, bytes);
                    retire_written_input(&activation, (uintptr_t) mul_node->data, bytes);
                }
                last_gpu_node = mul_node;
                ++i;
                continue;
            }
        }
        struct ggml_tensor * fused_bias = NULL;
        if (fuse_mm_bias_cached != 0 &&
            metaflux_can_fuse_matmul_bias(cgraph, i, n_nodes, &fused_bias)) {
            struct ggml_tensor * add_node = ggml_graph_node(cgraph, i + 1);
            if (i + 1 == last_exec) {
                mf_queue_set_graph_async(false);
            }
            const uint64_t cv = cast_enabled ? input_version(&activation, node->src[1]) : 0;
            if (mf_mul_mat_dispatch_fused_bias(node, cv, fused_bias, add_node)) {
                if (positions.tensor || activation.tensor) {
                    const size_t bytes = ggml_nbytes(add_node);
                    retire_written_input(&positions, (uintptr_t) add_node->data, bytes);
                    retire_written_input(&activation, (uintptr_t) add_node->data, bytes);
                }
                last_gpu_node = add_node;
                ++i;
                continue;
            }
        }
        uint64_t rope_version=0, cast_version=0;
        if (rope_enabled && node->op==GGML_OP_ROPE)
            rope_version=input_version(&positions,node->src[1]);
        if (cast_enabled && node->op==GGML_OP_MUL_MAT)
            cast_version=input_version(&activation,node->src[1]);
        if (metaflux_dispatch_norm(node) || metaflux_dispatch_elementwise(node) ||
            mf_ops_dispatch_versioned(node,rope_version) || mf_mul_mat_dispatch_versioned(node,cast_version)) {
            if ((positions.tensor || activation.tensor) && !mf_meta_op(node) && node->op!=GGML_OP_NONE) {
                const size_t bytes=ggml_nbytes(node);
                retire_written_input(&positions,(uintptr_t)node->data,bytes);
                retire_written_input(&activation,(uintptr_t)node->data,bytes);
            }
            last_gpu_node=node;
            continue;
        }
        mf_queue_set_graph_async(false);
        (void)mf_queue_flush();
        /* The client routed a node this backend does not execute. Saying so is
         * the honest answer: silence would leave the tensor stale. */
        if (getenv("MF_BACKEND_TRACE_OPS") != NULL) {
            fprintf(stderr,
                    "MetaFlux backend: cannot dispatch op=%d type=%d ne=%lld,%lld,%lld,%lld "
                    "src0=%d src1=%d data=%p src0_data=%p\n",
                    (int) node->op, (int) node->type, (long long) node->ne[0], (long long) node->ne[1],
                    (long long) node->ne[2], (long long) node->ne[3], node->src[0] ? (int) node->src[0]->type : -1,
                    node->src[1] ? (int) node->src[1]->type : -1, node->data,
                    node->src[0] ? node->src[0]->data : NULL);
            fflush(stderr);
        }
        return GGML_STATUS_FAILED;
    }
    mf_queue_set_graph_async(false);
    /* One wait per graph: the queue runs its packets in order, so waiting for the
     * last of them proves every dispatch of this graph finished. */
    return mf_queue_flush() ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static const struct ggml_backend_i metaflux_backend_iface = {
    .get_name           = metaflux_backend_name,
    .free               = metaflux_backend_free,
    .set_tensor_async   = NULL,
    .get_tensor_async   = NULL,
    .set_tensor_2d_async = NULL,
    .get_tensor_2d_async = NULL,
    .cpy_tensor_async   = NULL,
    .synchronize        = NULL,
    .graph_plan_create  = NULL,
    .graph_plan_free    = NULL,
    .graph_plan_update  = NULL,
    .graph_plan_compute = NULL,
    .graph_compute      = metaflux_backend_graph_compute,
    .event_record       = NULL,
    .event_wait         = NULL,
    .graph_optimize     = NULL,
};

static ggml_backend_t metaflux_backend_create(ggml_backend_dev_t dev, const char * params) {
    (void) params;
    struct ggml_backend * backend = calloc(1, sizeof(struct ggml_backend));
    if (backend == NULL) {
        return NULL;
    }
    backend->guid = (ggml_guid_t) NULL;
    backend->iface = metaflux_backend_iface;
    backend->device = dev;
    backend->context = NULL;
    return backend;
}

/* ----------------------------------------------------------- registration */

static struct ggml_backend_device metaflux_device;

static const char * metaflux_reg_name(ggml_backend_reg_t reg) {
    (void) reg;
    return METAFLUX_BACKEND_NAME;
}

static size_t metaflux_reg_device_count(ggml_backend_reg_t reg) {
    (void) reg;
    return 1;
}

static ggml_backend_dev_t metaflux_reg_device(ggml_backend_reg_t reg, size_t index) {
    (void) reg;
    return (index == 0) ? &metaflux_device : NULL;
}

/* A backend may publish functions beyond the standard interface. This one lets
 * a caller identify the device the module registers without opening it. */
const char * ggml_backend_metaflux_device_description(void) {
    return METAFLUX_DEVICE_DESC;
}

static void * metaflux_reg_proc_address(ggml_backend_reg_t reg, const char * name) {
    (void) reg;
    if (name == NULL) {
        return NULL;
    }
    if (strcmp(name, "ggml_backend_metaflux_device_description") == 0) {
        return (void *) ggml_backend_metaflux_device_description;
    }
    return NULL;
}

static const struct ggml_backend_reg_i metaflux_reg_iface = {
    .get_name         = metaflux_reg_name,
    .get_device_count = metaflux_reg_device_count,
    .get_device       = metaflux_reg_device,
    .get_proc_address = metaflux_reg_proc_address,
};

static struct ggml_backend_reg metaflux_reg = {
    .api_version = GGML_BACKEND_API_VERSION,
    .iface       = metaflux_reg_iface,
    .context     = NULL,
};

static struct ggml_backend_device metaflux_device = {
    .iface   = metaflux_device_iface,
    .reg     = NULL,
    .context = NULL,
};

/* The client calls this first; a zero score means the module does not apply to
 * this system. */
int ggml_backend_score(void) {
    return 10;
}

ggml_backend_reg_t ggml_backend_init(void) {
    metaflux_device.reg = &metaflux_reg;
    metaflux_device.context = NULL;
    return &metaflux_reg;
}
