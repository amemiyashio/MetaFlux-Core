/* Bind tensor views to their backing allocation, whose extent stays fixed. */
#ifndef METAFLUX_LLAMA_TENSOR_H
#define METAFLUX_LLAMA_TENSOR_H
#include "ggml-backend.h"
#ifdef METAFLUX_GGML_BACKEND_VULKAN
#include "metaflux_backend_bridge.h"
#else
#include "metaflux/hal/gpu/amd_kfd/bridge.h"
#endif
#include <stdbool.h>
#include <stdint.h>

static inline bool mf_tensor_address(const struct ggml_tensor * tensor, uint64_t * address) {
    if (tensor == NULL || tensor->data == NULL || address == NULL) return false;
    const size_t bytes = ggml_nbytes(tensor);
    if (bytes == 0) return false;
    const struct ggml_tensor * storage = tensor;
    while (storage->buffer == NULL && storage->view_src != NULL) storage = storage->view_src;
    if (storage->buffer == NULL) {
        void * base = storage->data;
        const size_t size = ggml_nbytes(storage);
        const uintptr_t start = (uintptr_t)base, data = (uintptr_t)tensor->data;
        if (base == NULL || data < start || data - start >= size || bytes > size - (data - start)) return false;
        uint64_t device = 0;
        if (mf_kfd_bridge_register_host_range(base, size, &device) != 0) return false;
        *address = device + (data - start);
        return true;
    }
    if (!ggml_backend_buffer_is_host(storage->buffer)) return false;
    void * base = ggml_backend_buffer_get_base(storage->buffer);
    const size_t size = ggml_backend_buffer_get_size(storage->buffer);
    const uintptr_t start = (uintptr_t)base, data = (uintptr_t)tensor->data;
    if (base == NULL || data < start || data - start >= size || bytes > size - (data - start)) return false;
    uint64_t device = 0;
    if (mf_kfd_bridge_register_host_range(base, size, &device) != 0) return false;
    *address = device + (data - start);
    return true;
}
#endif
