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

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define METAFLUX_BACKEND_NAME "MetaFlux"
#define METAFLUX_DEVICE_NAME  "MetaFlux0"
#define METAFLUX_DEVICE_DESC  "MetaFlux direct KFD execution on gfx1103"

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

static bool metaflux_dev_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    (void) dev;
    (void) op;
    /* No family is claimed yet, so the client keeps every node where it is. */
    return false;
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
    free(buffer->context);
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
    memcpy((char *) tensor->data + offset, data, size);
}

static void metaflux_buffer_get(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
                                size_t offset, size_t size) {
    (void) buffer;
    memcpy(data, (const char *) tensor->data + offset, size);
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
    void * base = NULL;
    if (size == 0 || posix_memalign(&base, 4096, size) != 0) {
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
    (void) cgraph;
    /* Unreachable while no operator is claimed: the client only routes a graph
     * to this backend for nodes that supports_op accepted. */
    return GGML_STATUS_FAILED;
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
