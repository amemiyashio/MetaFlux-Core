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

#include "ggml-backend-impl.h"

#include "kfd_driver_bridge.h"
#include "metaflux_matmul.h"
#include "metaflux_ops.h"
#include "metaflux_queue.h"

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
        metaflux_bridge_state = (mf_kfd_bridge_init() == 0) ? 1 : 0;
        if (metaflux_bridge_state == 0) {
            fprintf(stderr, "MetaFlux backend: the KFD bridge is unavailable, so no operator is "
                            "claimed and the client keeps the graph where it is\n");
        }
    }
    return metaflux_bridge_state == 1;
}

/* A device address for a client tensor. The bridge pins the range once and
 * caches it by (pointer, length), so a tensor reused by every graph execution
 * is registered once. */
static bool metaflux_tensor_address(const struct ggml_tensor * tensor, uint64_t * out_va) {
    if (tensor == NULL || tensor->data == NULL || out_va == NULL) {
        return false;
    }
    const size_t bytes = ggml_nbytes(tensor);
    if (bytes == 0) {
        return false;
    }
    return mf_kfd_bridge_register_host_range(tensor->data, bytes, out_va) == 0;
}

static float metaflux_op_param_f32(const struct ggml_tensor * node, int index) {
    float value = 0.0f;
    memcpy(&value, &node->op_params[index], sizeof(value));
    return value;
}

/* A unit norm weight, allocated once per hidden size, for the RMSNorm nodes the
 * client builds without one. */
static bool metaflux_unit_weight(uint32_t hidden, uint64_t * out_va) {
    static uint64_t cached_va = 0;
    static uint32_t cached_hidden = 0;
    if (cached_va != 0 && cached_hidden == hidden) {
        *out_va = cached_va;
        return true;
    }
    void * cpu = NULL;
    uint64_t va = 0;
    if (mf_kfd_bridge_alloc((size_t) hidden * sizeof(float), &cpu, &va) != 0) {
        return false;
    }
    float * values = (float *) cpu;
    for (uint32_t i = 0; i < hidden; ++i) {
        values[i] = 1.0f;
    }
    cached_va = va;
    cached_hidden = hidden;
    *out_va = va;
    return true;
}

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

/* Elementwise add or multiply over three identically shaped contiguous tensors. */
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
    if (a->ne[0] != b->ne[0] || a->ne[1] != b->ne[1] || node->ne[0] != a->ne[0] || node->ne[1] != a->ne[1] ||
        a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) {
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
    const size_t bytes = (size_t) a->ne[0] * (size_t) a->ne[1] * sizeof(float);
    return (node->data == a->data || node->data == b->data)
               ? true
               : ((const char *) node->data + bytes <= (const char *) a->data ||
                  (const char *) a->data + bytes <= (const char *) node->data) &&
                 ((const char *) node->data + bytes <= (const char *) b->data ||
                  (const char *) b->data + bytes <= (const char *) node->data) &&
                 ((const char *) a->data + bytes <= (const char *) b->data ||
                  (const char *) b->data + bytes <= (const char *) a->data);
}

static bool metaflux_dispatch_norm(struct ggml_tensor * node) {
    uint32_t rows = 0, hidden = 0;
    float eps = 0.0f;
    if (!metaflux_norm_shape(node, &rows, &hidden, &eps) || node->data == NULL ||
        node->src[0]->data == NULL ||
        (node->src[1] != NULL && node->src[1]->data == NULL)) {
        return false;
    }
    const uint64_t kernel = mf_kfd_bridge_get_kernel_object("rmsnorm_f32");
    if (kernel == 0) {
        return false;
    }
    struct {
        uint64_t y;
        uint64_t x;
        uint64_t gamma;
        uint32_t rows;
        uint32_t hidden;
        float eps;
        uint32_t pad;
    } args;
    memset(&args, 0, sizeof(args));
    if (!metaflux_tensor_address(node, &args.y) || !metaflux_tensor_address(node->src[0], &args.x)) {
        return false;
    }
    if (node->src[1] != NULL) {
        if (!metaflux_tensor_address(node->src[1], &args.gamma)) {
            return false;
        }
    } else if (!metaflux_unit_weight(hidden, &args.gamma)) {
        return false;
    }
    args.rows = rows;
    args.hidden = hidden;
    args.eps = eps;
    const uint32_t lds = mf_kfd_bridge_get_kernel_group_segment_size("rmsnorm_f32");
    return mf_queue_launch(kernel, &args, sizeof(args), rows * 256U, 1U, 1U, 256U, 1U, 1U, lds);
}

static bool metaflux_dispatch_elementwise(struct ggml_tensor * node) {
    uint32_t elements = 0;
    if (!metaflux_elementwise_shape(node, &elements) || elements == 0 ||
        !metaflux_elementwise_ranges_ok(node)) {
        return false;
    }
    const uint64_t kernel = mf_kfd_bridge_get_kernel_object(
        node->op == GGML_OP_ADD ? "elementwise_add_f32" : "elementwise_mul_f32");
    if (kernel == 0) {
        return false;
    }
    struct {
        uint64_t c;
        uint64_t a;
        uint64_t b;
        uint32_t n;
        uint32_t pad;
    } args;
    memset(&args, 0, sizeof(args));
    if (!metaflux_tensor_address(node, &args.c) || !metaflux_tensor_address(node->src[0], &args.a) ||
        !metaflux_tensor_address(node->src[1], &args.b)) {
        return false;
    }
    args.n = elements;
    /* Four elements per workitem, rounded up so a tail is never dropped. */
    const uint32_t quads = (elements + 3U) / 4U;
    const uint32_t groups = (quads + 255U) / 256U;
    return mf_queue_launch(kernel, &args, sizeof(args), groups * 256U, 1U, 1U, 256U, 1U, 1U, 0U);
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
    props->caps.host_buffer = true;
    props->caps.buffer_from_host_ptr = true;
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
    if (mf_kfd_bridge_free(buffer->context, buffer->size) != 0) {
        free(buffer->context);
    }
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
    memset((char *) tensor->data + offset, value, size);
}

static void metaflux_buffer_set(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
                                size_t offset, size_t size) {
    (void) buffer;
    const uint64_t started = mf_repo_measurement_start();
    memcpy((char *) tensor->data + offset, data, size);
    mf_repo_measurement_transfer(started);
}

static void metaflux_buffer_get(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
                                size_t offset, size_t size) {
    (void) buffer;
    const uint64_t started = mf_repo_measurement_start();
    memcpy(data, (const char *) tensor->data + offset, size);
    mf_repo_measurement_transfer(started);
}

static void metaflux_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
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
    if (posix_memalign(&base, 4096, size) != 0) {
        return NULL;
    }
    memset(base, 0, size);
    return ggml_backend_buffer_init(buft, metaflux_buffer_iface, base, size);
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

static enum ggml_status metaflux_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    (void) backend;
    if (!metaflux_bridge_up()) {
        return GGML_STATUS_FAILED;
    }
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    for (int i = 0; i < n_nodes; ++i) {
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        if (metaflux_dispatch_norm(node) || metaflux_dispatch_elementwise(node) ||
            mf_ops_dispatch(node) || mf_mul_mat_dispatch(node)) {
            continue;
        }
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
    /* One wait per graph: the queue runs its packets in order, so waiting for the
     * last of them proves every dispatch of this graph finished. */
    mf_queue_flush();
    return GGML_STATUS_SUCCESS;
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
