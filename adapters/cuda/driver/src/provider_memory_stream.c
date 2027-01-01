#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include "provider_internal.h"

#include <sys/mman.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

static CUresult mf_cuda_memory_control_status(uint32_t control_status) {
  switch (control_status) {
  case MF_CLIENT_CONTROL_OK:
    return CUDA_SUCCESS;
  case MF_CLIENT_CONTROL_STALE_GENERATION:
    return CUDA_ERROR_INVALID_HANDLE;
  case MF_CLIENT_CONTROL_NOT_FOUND:
    return CUDA_ERROR_NOT_FOUND;
  case MF_CLIENT_CONTROL_INVALID_ARGUMENT:
  case MF_CLIENT_CONTROL_MALFORMED:
    return CUDA_ERROR_INVALID_VALUE;
  case MF_CLIENT_CONTROL_RESOURCE_EXHAUSTED:
    return CUDA_ERROR_OUT_OF_MEMORY;
  case MF_CLIENT_CONTROL_UNSUPPORTED:
    return CUDA_ERROR_NOT_SUPPORTED;
  case MF_CLIENT_CONTROL_INTERNAL_ERROR:
  default:
    return CUDA_ERROR_UNKNOWN;
  }
}

static CUresult mf_cuda_register_shared_payload_locked(const mf_client_payload_v1* payload,
                                                       uint64_t mapped_bytes,
                                                       uint64_t* out_host_id,
                                                       uint64_t* out_host_generation) {
  const uint16_t register_flags = (uint16_t)(MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD |
                                             MF_CLIENT_CONTROL_FLAG_READ |
                                             MF_CLIENT_CONTROL_FLAG_WRITE);
  if (payload == (const mf_client_payload_v1*)0 || payload->mapping == (void*)0 ||
      mapped_bytes == UINT64_C(0) || out_host_id == (uint64_t*)0 ||
      out_host_generation == (uint64_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *out_host_id = UINT64_C(0);
  *out_host_generation = UINT64_C(0);
  if (mf_cuda_global.transport.control != (void*)0) {
    return mf_cuda_control_locked(MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1, register_flags,
                                  mf_cuda_global.transport.runtime_context_id, mapped_bytes,
                                  payload->mapping, mapped_bytes, out_host_id, out_host_generation);
  }
  if (mf_cuda_global.session.socket_fd >= 0) {
    mf_client_control_response_v1 response;
    mf_shared_status_v1 status = MF_SHARED_SUCCESS;
    uint32_t control_status = MF_CLIENT_CONTROL_INTERNAL_ERROR;
    CUresult result = CUDA_SUCCESS;
    (void)memset(&response, 0, sizeof(response));
    mf_cuda_gate_lock(&mf_cuda_global.control_gate);
    status = mf_client_session_control_v1(
        &mf_cuda_global.session, MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1, register_flags,
        mf_cuda_global.transport.runtime_context_id, mapped_bytes,
        mf_client_payload_borrow_fd_v1(payload), &response, (int32_t*)0);
    mf_atomic_store_u32_release(&mf_cuda_global.control_gate, UINT32_C(0));
    if (status != MF_SHARED_SUCCESS) {
      return mf_cuda_status(status);
    }
    control_status = mf_client_load_le32_v1(response.bytes + 12);
    result = mf_cuda_memory_control_status(control_status);
    if (result == CUDA_SUCCESS) {
      *out_host_id = mf_client_load_le64_v1(response.bytes + 48);
      *out_host_generation = mf_client_load_le64_v1(response.bytes + 56);
    }
    return result;
  }
  return CUDA_ERROR_NOT_SUPPORTED;
}

static CUresult mf_cuda_alloc_shared_memfd_locked(uint32_t context_index,
                                                  const mf_cuda_object* context, size_t bytesize,
                                                  uint32_t flags, mf_cuda_object** out_record) {
  uint32_t memory_index = MF_CUDA_MEMORY_CAPACITY;
  uint64_t mapped_bytes = UINT64_C(0);
  uint64_t host_id = UINT64_C(0);
  uint64_t host_generation = UINT64_C(0);
  mf_client_payload_v1 payload;
  mf_shared_status_v1 payload_status = MF_SHARED_SUCCESS;
  CUresult result = CUDA_SUCCESS;

  mf_cuda_payload_initialize_empty(&payload);
  if (context == (const mf_cuda_object*)0 || bytesize == (size_t)0 ||
      out_record == (mf_cuda_object**)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *out_record = (mf_cuda_object*)0;
  if ((uint64_t)bytesize > UINT64_MAX - UINT64_C(4095)) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  mapped_bytes = ((uint64_t)bytesize + UINT64_C(4095)) & ~UINT64_C(4095);
  memory_index = mf_cuda_free_memory_slot();
  if (memory_index == MF_CUDA_MEMORY_CAPACITY) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  payload_status = mf_client_payload_create_v1((const uint8_t*)0, mapped_bytes,
                                               MF_CLIENT_PAYLOAD_WRITABLE_V1, &payload);
  if (payload_status != MF_SHARED_SUCCESS || payload.mapping == (void*)0) {
    mf_client_payload_close_v1(&payload);
    return payload_status == MF_SHARED_SUCCESS ? CUDA_ERROR_OUT_OF_MEMORY
                                               : mf_cuda_status(payload_status);
  }
#ifdef MADV_HUGEPAGE
  if (mapped_bytes >= UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024)) {
    (void)madvise(payload.mapping, (size_t)mapped_bytes, MADV_HUGEPAGE);
  }
#endif
  result = mf_cuda_register_shared_payload_locked(&payload, mapped_bytes, &host_id,
                                                  &host_generation);
  if (result == CUDA_SUCCESS && (host_id == UINT64_C(0) || host_generation == UINT64_C(0))) {
    result = CUDA_ERROR_UNKNOWN;
  }
  if (result == CUDA_SUCCESS) {
    mf_cuda_object* record = &mf_cuda_global.memories[memory_index];
    /* Store MF_CUDA_INDEX_NONE in owner_context so cuCtxDestroy_v2 in
       provider_context.c does not submit MF_CUDA_COMMAND_FREE for a
       kHostMemory handle; host_owner_context retains logical context ownership. */
    result = mf_cuda_activate_locked(record, MF_CUDA_OBJECT_MEMORY, context->device_index,
                                     MF_CUDA_INDEX_NONE);
    if (result == CUDA_SUCCESS) {
      record->remote_id = host_id;
      record->remote_generation = host_generation;
      record->address = (uint64_t)(uintptr_t)payload.mapping;
      record->size = (uint64_t)bytesize;
      record->flags = flags | MF_CUDA_MEMORY_FLAG_MEMFD_BACKED;
      record->host_ptr = payload.mapping;
      record->host_mapped_bytes = (size_t)mapped_bytes;
      record->host_payload = payload;
      record->host_owner_context = context_index;
      record->host_owner_generation = context->generation;
      mf_cuda_payload_initialize_empty(&payload);
      atomic_store_explicit(&mf_cuda_global.memory_pending_refs[memory_index], UINT32_C(0),
                            memory_order_release);
      if (memory_index + UINT32_C(1) > mf_cuda_global.memory_bound) {
        mf_cuda_global.memory_bound = memory_index + UINT32_C(1);
      }
      mf_cuda_memory_addr_hash_insert_locked(memory_index, record->address);
      *out_record = record;
    }
  }
  if (result != CUDA_SUCCESS) {
    if (host_id != UINT64_C(0) && host_generation != UINT64_C(0)) {
      (void)mf_cuda_control_locked(MF_CLIENT_CONTROL_HOST_MEMORY_RELEASE_V1, UINT16_C(0), host_id,
                                   host_generation, (const void*)0, UINT64_C(0), (uint64_t*)0,
                                   (uint64_t*)0);
    }
    mf_client_payload_close_v1(&payload);
  }
  return result;
}

CUresult mf_cuda_h2d_stage_release_context_locked(uint32_t context_index) {
  CUresult first_error = CUDA_SUCCESS;
  uint32_t slot_index = UINT32_C(0);
  mf_cuda_h2d_stage_ring* ring = (mf_cuda_h2d_stage_ring*)0;
  if (context_index >= MF_CUDA_OBJECT_CAPACITY) {
    return CUDA_SUCCESS;
  }
  ring = &mf_cuda_global.h2d_stage[context_index];
  for (slot_index = UINT32_C(0); slot_index < MF_CUDA_H2D_STAGE_SLOTS; ++slot_index) {
    mf_cuda_h2d_stage_slot* slot = &ring->slots[slot_index];
    if (slot->active != UINT32_C(0)) {
      if (slot->host_id != UINT64_C(0) && slot->host_generation != UINT64_C(0)) {
        const CUresult rc = mf_cuda_control_locked(
            MF_CLIENT_CONTROL_HOST_MEMORY_RELEASE_V1, UINT16_C(0), slot->host_id,
            slot->host_generation, (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
        if (first_error == CUDA_SUCCESS && rc != CUDA_SUCCESS) {
          first_error = rc;
        }
      }
      mf_client_payload_close_v1(&slot->payload);
    }
    mf_cuda_payload_initialize_empty(&slot->payload);
    slot->host_id = UINT64_C(0);
    slot->host_generation = UINT64_C(0);
    slot->last_request = UINT64_C(0);
    slot->used_bytes = UINT64_C(0);
    slot->active = UINT32_C(0);
  }
  ring->next_slot = UINT32_C(0);
  ring->context_generation = UINT32_C(0);
  return first_error;
}

void mf_cuda_h2d_stage_reset_local_locked(void) {
  uint32_t ctx_index = UINT32_C(0);
  uint32_t slot_index = UINT32_C(0);
  for (ctx_index = UINT32_C(0); ctx_index < MF_CUDA_OBJECT_CAPACITY; ++ctx_index) {
    mf_cuda_h2d_stage_ring* ring = &mf_cuda_global.h2d_stage[ctx_index];
    for (slot_index = UINT32_C(0); slot_index < MF_CUDA_H2D_STAGE_SLOTS; ++slot_index) {
      mf_cuda_h2d_stage_slot* slot = &ring->slots[slot_index];
      if (slot->active != UINT32_C(0)) {
        mf_client_payload_close_v1(&slot->payload);
      }
      mf_cuda_payload_initialize_empty(&slot->payload);
      slot->host_id = UINT64_C(0);
      slot->host_generation = UINT64_C(0);
      slot->last_request = UINT64_C(0);
      slot->used_bytes = UINT64_C(0);
      slot->active = UINT32_C(0);
    }
    ring->next_slot = UINT32_C(0);
    ring->context_generation = UINT32_C(0);
  }
}

static CUresult mf_cuda_release_host_memory_locked(uint32_t memory_index, mf_cuda_object* record) {
  CUresult result = CUDA_SUCCESS;
  const uint32_t is_memfd_backed =
      (record->flags & MF_CUDA_MEMORY_FLAG_MEMFD_BACKED) != UINT32_C(0) ? UINT32_C(1) : UINT32_C(0);
  if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) != UINT32_C(0) &&
      (memory_index >= MF_CUDA_MEMORY_CAPACITY ||
       atomic_load_explicit(&mf_cuda_global.memory_pending_refs[memory_index],
                            memory_order_acquire) != UINT32_C(0))) {
    result = mf_cuda_drain_reference_locked(MF_CUDA_REFERENCE_MEMORY, memory_index,
                                            record->generation);
  }
  if (result == CUDA_SUCCESS && memory_index < MF_CUDA_MEMORY_CAPACITY) {
    atomic_store_explicit(&mf_cuda_global.memory_pending_refs[memory_index], UINT32_C(0),
                          memory_order_release);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_argument_cache_release_locked(MF_CUDA_ARGUMENT_CACHE_MEMORY, memory_index,
                                                   record->generation);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_copy_cache_release_locked(MF_CUDA_ARGUMENT_CACHE_MEMORY, memory_index,
                                               record->generation);
  }
  if (result == CUDA_SUCCESS && record->remote_id != UINT64_C(0) &&
      record->remote_generation != UINT64_C(0)) {
    result = mf_cuda_control_locked(MF_CLIENT_CONTROL_HOST_MEMORY_RELEASE_V1, UINT16_C(0),
                                    record->remote_id, record->remote_generation, (const void*)0,
                                    UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
  }
  if (result == CUDA_SUCCESS) {
    mf_cuda_memory_addr_hash_remove_locked(memory_index, record->address);
    if (is_memfd_backed != UINT32_C(0)) {
      mf_client_payload_close_v1(&record->host_payload);
    }
    mf_cuda_payload_initialize_empty(&record->host_payload);
    record->host_ptr = (void*)0;
    record->host_mapped_bytes = (size_t)0;
    record->host_owner_context = MF_CUDA_INDEX_NONE;
    record->host_owner_generation = UINT32_C(0);
    record->flags = UINT32_C(0);
    record->remote_id = UINT64_C(0);
    record->remote_generation = UINT64_C(0);
    record->address = UINT64_C(0);
    record->size = UINT64_C(0);
    record->active = UINT32_C(0);
  }
  return result;
}

CUresult cuMemAlloc_v2(CUdeviceptr* device_pointer, size_t bytes) {
  uint32_t context_index = 0;
  uint32_t memory_index = 0;
  uint64_t aligned_bytes = 0;
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_client_completion_v1 completion = {0};
  mf_cuda_command command = {MF_CUDA_COMMAND_ALLOC, 0, {0, 0, 0, 0}, 0};
  CUresult result = CUDA_SUCCESS;
  if (device_pointer == (CUdeviceptr*)0 || bytes == (size_t)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if ((uint64_t)bytes > UINT64_MAX - UINT64_C(255)) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  aligned_bytes = ((uint64_t)bytes + UINT64_C(255)) & ~UINT64_C(255);
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  memory_index = mf_cuda_free_memory_slot();
  if (result == CUDA_SUCCESS && memory_index == MF_CUDA_MEMORY_CAPACITY) {
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS &&
      mf_cuda_global.next_address > UINT64_MAX - aligned_bytes - MF_CUDA_ADDRESS_GUARD) {
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS) {
    command.target = mf_cuda_global.transport.runtime_context_id;
    command.arguments[0] = (uint64_t)bytes;
    command.arguments[1] = UINT64_C(256);
    result = mf_cuda_submit_locked(&command, &completion);
  }
  if (result == CUDA_SUCCESS &&
      (completion.result_id == UINT64_C(0) || completion.result_generation == UINT64_C(0))) {
    result = CUDA_ERROR_UNKNOWN;
  }
  if (result == CUDA_SUCCESS) {
    mf_cuda_object* record = &mf_cuda_global.memories[memory_index];
    result = mf_cuda_activate_locked(record, MF_CUDA_OBJECT_MEMORY, context->device_index,
                                     context_index);
    if (result == CUDA_SUCCESS) {
      record->remote_id = completion.result_id;
      record->remote_generation = completion.result_generation;
      record->address = mf_cuda_global.next_address;
      record->size = (uint64_t)bytes;
      record->flags = UINT32_C(0);
      record->host_ptr = (void*)0;
      record->host_mapped_bytes = (size_t)0;
      mf_cuda_payload_initialize_empty(&record->host_payload);
      record->host_owner_context = MF_CUDA_INDEX_NONE;
      record->host_owner_generation = UINT32_C(0);
      atomic_store_explicit(&mf_cuda_global.memory_pending_refs[memory_index], UINT32_C(0),
                            memory_order_release);
      mf_cuda_global.next_address += aligned_bytes + MF_CUDA_ADDRESS_GUARD;
      if (memory_index + UINT32_C(1) > mf_cuda_global.memory_bound) {
        mf_cuda_global.memory_bound = memory_index + UINT32_C(1);
      }
      mf_cuda_memory_addr_hash_insert_locked(memory_index, record->address);
      *device_pointer = (CUdeviceptr)record->address;
    }
  }
  if (result != CUDA_SUCCESS && completion.result_id != UINT64_C(0) &&
      completion.result_generation != UINT64_C(0)) {
    mf_client_completion_v1 cleanup_completion;
    const mf_cuda_command cleanup_command = {
        MF_CUDA_COMMAND_FREE, completion.result_id, {completion.result_generation, 0, 0, 0}, 0};
    (void)mf_cuda_submit_locked(&cleanup_command, &cleanup_completion);
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuMemAlloc(CUdeviceptr_v1* device_pointer, unsigned int bytes) {
  CUdeviceptr wide_pointer = (CUdeviceptr)0;
  CUresult result = CUDA_SUCCESS;
  if (device_pointer == (CUdeviceptr_v1*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = cuMemAlloc_v2(&wide_pointer, (size_t)bytes);
  if (result == CUDA_SUCCESS && wide_pointer > (CUdeviceptr)UINT32_MAX) {
    (void)cuMemFree_v2(wide_pointer);
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS) {
    *device_pointer = (CUdeviceptr_v1)wide_pointer;
  }
  return result;
}

CUresult cuMemFree_v2(CUdeviceptr device_pointer) {
  MF_ENTRY_TRACE();
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* memory = (mf_cuda_object*)0;
  uint64_t offset = 0;
  CUresult result = CUDA_SUCCESS;
  /* cudart uses cuMemFree(NULL)/cudaFree(0) as a context-init probe; a real
     driver returns SUCCESS without requiring a current context. */
  if (device_pointer == (CUdeviceptr)0) {
    return CUDA_SUCCESS;
  }
  if (mf_cuda_adam_ph_has_any() != 0 && mf_cuda_queue_lock(UINT32_C(0)) == CUDA_SUCCESS) {
    if (mf_cuda_require_locked() == CUDA_SUCCESS &&
        mf_cuda_current_locked(&context_index, &context) == CUDA_SUCCESS &&
        mf_cuda_memory_locked(device_pointer, (size_t)0, &memory, &offset) == CUDA_SUCCESS &&
        offset == UINT64_C(0)) {
      mf_cuda_norm_rstd_invalidate_range((uint64_t)device_pointer, memory->size);
      (void)mf_cuda_adam_ph_on_free_locked(context_index, context, (uint64_t)device_pointer,
                                           memory->size);
    }
    mf_cuda_queue_unlock();
  } else if (mf_cuda_queue_lock(UINT32_C(0)) == CUDA_SUCCESS) {
    if (mf_cuda_require_locked() == CUDA_SUCCESS &&
        mf_cuda_current_locked(&context_index, &context) == CUDA_SUCCESS &&
        mf_cuda_memory_locked(device_pointer, (size_t)0, &memory, &offset) == CUDA_SUCCESS &&
        offset == UINT64_C(0)) {
      mf_cuda_norm_rstd_invalidate_range((uint64_t)device_pointer, memory->size);
    }
    mf_cuda_queue_unlock();
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_memory_locked(device_pointer, (size_t)0, &memory, &offset);
  }
  if (result == CUDA_SUCCESS &&
      (memory->flags & (MF_CUDA_MEMORY_FLAG_HOST_PINNED | MF_CUDA_MEMORY_FLAG_HOST_REGISTERED)) !=
          UINT32_C(0)) {
    result = CUDA_ERROR_INVALID_VALUE;
  }
  if (result == CUDA_SUCCESS && !mf_cuda_memory_accessible_in_context(memory, context_index)) {
    result = CUDA_ERROR_INVALID_CONTEXT;
  }
  if (result == CUDA_SUCCESS && offset != UINT64_C(0)) {
    result = CUDA_ERROR_INVALID_VALUE;
  }
  if (result == CUDA_SUCCESS) {
    const uint32_t memory_index = (uint32_t)(memory - mf_cuda_global.memories);
    if ((memory->flags & MF_CUDA_MEMORY_FLAG_MEMFD_BACKED) != UINT32_C(0)) {
      result = mf_cuda_release_host_memory_locked(memory_index, memory);
    } else {
      result = mf_cuda_release_memory_locked(memory_index, memory);
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuMemFree(CUdeviceptr_v1 device_pointer) {
  return cuMemFree_v2((CUdeviceptr)device_pointer);
}

CUresult cuMemAllocManaged(CUdeviceptr* dptr, size_t bytesize, unsigned int flags) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* record = (mf_cuda_object*)0;
  CUdeviceptr allocated = (CUdeviceptr)0;
  mf_cuda_object* memory = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;
  if (dptr == (CUdeviceptr*)0 || bytesize == (size_t)0 ||
      (flags != UINT32_C(1) /* CU_MEM_ATTACH_GLOBAL */ &&
       flags != UINT32_C(2) /* CU_MEM_ATTACH_HOST */)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_alloc_shared_memfd_locked(
        context_index, context, bytesize, (flags & UINT32_C(0x3)) | MF_CUDA_MEMORY_FLAG_MANAGED,
        &record);
    if (result == CUDA_SUCCESS && record != (mf_cuda_object*)0) {
      *dptr = (CUdeviceptr)record->address;
      mf_cuda_unlock();
      return CUDA_SUCCESS;
    }
  }
  mf_cuda_unlock();
  if (result != CUDA_ERROR_NOT_SUPPORTED) {
    return result;
  }
  /* Fallback if HOST_MEMORY_REGISTER_V1 is unavailable in a minimal fixture. */
  result = cuMemAlloc_v2(&allocated, bytesize);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  mf_cuda_lock();
  if (mf_cuda_memory_locked(allocated, (size_t)0, &memory, &offset) == CUDA_SUCCESS &&
      memory != (mf_cuda_object*)0 && offset == UINT64_C(0)) {
    memory->flags = (flags & UINT32_C(0x3)) | MF_CUDA_MEMORY_FLAG_MANAGED;
  }
  mf_cuda_unlock();
  *dptr = allocated;
  return CUDA_SUCCESS;
}

CUresult cuMemHostAlloc(void** pp, size_t bytesize, unsigned int Flags) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* record = (mf_cuda_object*)0;
  CUresult result = CUDA_ERROR_NOT_SUPPORTED;
  void* fallback = (void*)0;

  if (pp == (void**)0 || (Flags & ~UINT32_C(0x7)) != UINT32_C(0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (bytesize == (size_t)0) {
    fallback = malloc((size_t)1);
    if (fallback == (void*)0) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    *pp = fallback;
    return CUDA_SUCCESS;
  }
  if ((uint64_t)bytesize > UINT64_MAX - UINT64_C(4095)) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  mf_cuda_lock();
  if (mf_cuda_require_locked() == CUDA_SUCCESS &&
      mf_cuda_current_locked(&context_index, &context) == CUDA_SUCCESS) {
    result = mf_cuda_alloc_shared_memfd_locked(
        context_index, context, bytesize,
        MF_CUDA_MEMORY_FLAG_HOST_PINNED | (Flags & MF_CUDA_MEMORY_HOST_FLAGS_MASK), &record);
    if (result == CUDA_SUCCESS && record != (mf_cuda_object*)0) {
      *pp = record->host_ptr;
      mf_cuda_unlock();
      return CUDA_SUCCESS;
    }
  }
  mf_cuda_unlock();
  /* Fallback to page-aligned host allocation when called before context init,
     when HOST_MEMORY_REGISTER_V1 is unavailable, or when the tracking table is full. */
  if (posix_memalign(&fallback, (size_t)4096, bytesize) != 0) {
    fallback = malloc(bytesize);
  }
  if (fallback == (void*)0) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  *pp = fallback;
  return CUDA_SUCCESS;
}

CUresult cuMemFreeHost(void* p) {
  mf_cuda_object* record = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;
  int found = 0;

  if (p == (void*)0) {
    return CUDA_SUCCESS;
  }
  mf_cuda_lock();
  if (mf_cuda_memory_locked((CUdeviceptr)(uintptr_t)p, (size_t)0, &record, &offset) ==
          CUDA_SUCCESS &&
      record != (mf_cuda_object*)0 && offset == UINT64_C(0) &&
      (record->flags & MF_CUDA_MEMORY_FLAG_HOST_PINNED) != UINT32_C(0) &&
      record->host_ptr == p) {
    found = 1;
    result = mf_cuda_release_host_memory_locked(
        (uint32_t)(record - mf_cuda_global.memories), record);
  }
  mf_cuda_unlock();
  if (found == 0) {
    free(p);
  }
  return result;
}

CUresult cuMemHostGetDevicePointer(CUdeviceptr* pdptr, void* p, unsigned int Flags) {
  mf_cuda_object* memory = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);

  if (pdptr == (CUdeviceptr*)0 || p == (void*)0 || Flags != UINT32_C(0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  if (mf_cuda_memory_locked((CUdeviceptr)(uintptr_t)p, (size_t)0, &memory, &offset) ==
          CUDA_SUCCESS &&
      memory != (mf_cuda_object*)0 && offset < memory->size &&
      (memory->flags & (MF_CUDA_MEMORY_FLAG_HOST_PINNED | MF_CUDA_MEMORY_FLAG_HOST_REGISTERED |
                        MF_CUDA_MEMORY_FLAG_MANAGED)) != UINT32_C(0)) {
    *pdptr = (CUdeviceptr)(memory->address + offset);
  } else {
    *pdptr = (CUdeviceptr)(uintptr_t)p;
  }
  mf_cuda_unlock();
  return CUDA_SUCCESS;
}

CUresult cuMemHostGetFlags(unsigned int* pFlags, void* p) {
  mf_cuda_object* memory = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);

  if (pFlags == (unsigned int*)0 || p == (void*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  if (mf_cuda_memory_locked((CUdeviceptr)(uintptr_t)p, (size_t)0, &memory, &offset) ==
          CUDA_SUCCESS &&
      memory != (mf_cuda_object*)0 && offset < memory->size &&
      (memory->flags & (MF_CUDA_MEMORY_FLAG_HOST_PINNED | MF_CUDA_MEMORY_FLAG_HOST_REGISTERED)) !=
          UINT32_C(0)) {
    *pFlags = (unsigned int)(memory->flags & MF_CUDA_MEMORY_HOST_FLAGS_MASK);
  } else {
    *pFlags = UINT32_C(0);
  }
  mf_cuda_unlock();
  return CUDA_SUCCESS;
}

CUresult cuMemHostRegister(void* p, size_t bytesize, unsigned int Flags) {
  uint32_t context_index = UINT32_C(0);
  uint32_t memory_index = MF_CUDA_MEMORY_CAPACITY;
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* existing = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;

  if (p == (void*)0 || bytesize == (size_t)0 || (Flags & ~UINT32_C(0x1f)) != UINT32_C(0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  if (mf_cuda_require_locked() == CUDA_SUCCESS &&
      mf_cuda_current_locked(&context_index, &context) == CUDA_SUCCESS) {
    if (mf_cuda_memory_locked((CUdeviceptr)(uintptr_t)p, (size_t)0, &existing, &offset) ==
            CUDA_SUCCESS &&
        existing != (mf_cuda_object*)0 && offset < existing->size &&
        (existing->flags &
         (MF_CUDA_MEMORY_FLAG_HOST_PINNED | MF_CUDA_MEMORY_FLAG_HOST_REGISTERED)) != UINT32_C(0)) {
      mf_cuda_unlock();
      return CUDA_ERROR_INVALID_VALUE;
    }
    memory_index = mf_cuda_free_memory_slot();
    if (memory_index < MF_CUDA_MEMORY_CAPACITY) {
      mf_cuda_object* record = &mf_cuda_global.memories[memory_index];
      result = mf_cuda_activate_locked(record, MF_CUDA_OBJECT_MEMORY, context->device_index,
                                       MF_CUDA_INDEX_NONE);
      if (result == CUDA_SUCCESS) {
        record->remote_id = UINT64_C(0);
        record->remote_generation = UINT64_C(0);
        record->address = (uint64_t)(uintptr_t)p;
        record->size = (uint64_t)bytesize;
        record->flags =
            MF_CUDA_MEMORY_FLAG_HOST_REGISTERED | (Flags & MF_CUDA_MEMORY_HOST_FLAGS_MASK);
        record->host_ptr = p;
        record->host_mapped_bytes = (size_t)0;
        mf_cuda_payload_initialize_empty(&record->host_payload);
        record->host_owner_context = context_index;
        record->host_owner_generation = context->generation;
        atomic_store_explicit(&mf_cuda_global.memory_pending_refs[memory_index], UINT32_C(0),
                              memory_order_release);
        if (memory_index + UINT32_C(1) > mf_cuda_global.memory_bound) {
          mf_cuda_global.memory_bound = memory_index + UINT32_C(1);
        }
        mf_cuda_memory_addr_hash_insert_locked(memory_index, record->address);
      }
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuMemHostUnregister(void* p) {
  mf_cuda_object* record = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;

  if (p == (void*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  if (mf_cuda_memory_locked((CUdeviceptr)(uintptr_t)p, (size_t)0, &record, &offset) ==
          CUDA_SUCCESS &&
      record != (mf_cuda_object*)0 && offset == UINT64_C(0) &&
      (record->flags & MF_CUDA_MEMORY_FLAG_HOST_REGISTERED) != UINT32_C(0) &&
      record->host_ptr == p) {
    result = mf_cuda_release_host_memory_locked(
        (uint32_t)(record - mf_cuda_global.memories), record);
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_client_telemetry_snapshot_v1 telemetry;
  mf_client_fence_snapshot_v1 fence;
  CUresult result = CUDA_SUCCESS;

  if (free_bytes == (size_t*)0 || total_bytes == (size_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  (void)memset(&telemetry, 0, sizeof(telemetry));
  (void)memset(&fence, 0, sizeof(fence));
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    if (mf_client_registry_read_telemetry_v1(&mf_cuda_global.registry, &context->handle,
                                             &telemetry) == MF_SHARED_SUCCESS &&
        telemetry.memory_capacity_bytes > UINT64_C(0)) {
      *total_bytes = (size_t)telemetry.memory_capacity_bytes;
      *free_bytes = telemetry.memory_capacity_bytes > telemetry.memory_used_bytes
                        ? (size_t)(telemetry.memory_capacity_bytes - telemetry.memory_used_bytes)
                        : (size_t)0;
    } else if (mf_client_registry_validate_device_v1(&mf_cuda_global.registry, &context->handle,
                                                     &fence) == MF_SHARED_SUCCESS &&
               fence.effective_quota_bytes > UINT64_C(0)) {
      *total_bytes = (size_t)fence.effective_quota_bytes;
      *free_bytes = (size_t)fence.effective_quota_bytes;
    } else {
      *total_bytes = (size_t)16ULL * 1024ULL * 1024ULL * 1024ULL;
      *free_bytes = (size_t)14ULL * 1024ULL * 1024ULL * 1024ULL;
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuMemGetAddressRange(CUdeviceptr* pbase, size_t* psize, CUdeviceptr dptr) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* memory = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;
  if (dptr == (CUdeviceptr)0) {
    return CUDA_ERROR_NOT_FOUND;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_memory_locked(dptr, (size_t)0, &memory, &offset);
    if (result != CUDA_SUCCESS || memory == (mf_cuda_object*)0 || offset >= memory->size) {
      result = CUDA_ERROR_NOT_FOUND;
    } else if (!mf_cuda_memory_accessible_in_context(memory, context_index)) {
      result = CUDA_ERROR_NOT_FOUND;
    } else {
      if (pbase != (CUdeviceptr*)0) {
        *pbase = (CUdeviceptr)memory->address;
      }
      if (psize != (size_t*)0) {
        *psize = (size_t)memory->size;
      }
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuPointerGetAttribute(void* data, CUpointer_attribute attribute, CUdeviceptr ptr) {
  mf_cuda_object* memory = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;
  int found_device = 0;
  if (data == (void*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS && ptr != (CUdeviceptr)0 &&
      mf_cuda_memory_locked(ptr, (size_t)0, &memory, &offset) == CUDA_SUCCESS &&
      memory != (mf_cuda_object*)0 && offset < memory->size) {
    found_device = 1;
  }
  if (result == CUDA_SUCCESS) {
    switch ((int)attribute) {
      case 1: /* CU_POINTER_ATTRIBUTE_CONTEXT */
        if (found_device == 0) {
          result = CUDA_ERROR_INVALID_VALUE;
        } else {
          const uint32_t owner_ctx = memory->owner_context != MF_CUDA_INDEX_NONE
                                         ? memory->owner_context
                                         : memory->host_owner_context;
          if (owner_ctx >= MF_CUDA_OBJECT_CAPACITY ||
              mf_cuda_global.contexts[owner_ctx].active == UINT32_C(0)) {
            result = CUDA_ERROR_INVALID_VALUE;
          } else {
            const mf_cuda_object* owner = &mf_cuda_global.contexts[owner_ctx];
            *(CUcontext*)data = (CUcontext)(uintptr_t)mf_cuda_token(
                MF_CUDA_TAG_CONTEXT, owner_ctx, owner->generation);
          }
        }
        break;
      case 2: /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */
        if (found_device != 0) {
          if ((memory->flags &
               (MF_CUDA_MEMORY_FLAG_HOST_PINNED | MF_CUDA_MEMORY_FLAG_HOST_REGISTERED)) !=
              UINT32_C(0)) {
            *(unsigned int*)data = UINT32_C(1); /* CU_MEMORYTYPE_HOST */
          } else {
            *(unsigned int*)data = UINT32_C(2); /* CU_MEMORYTYPE_DEVICE */
          }
        } else if (ptr != (CUdeviceptr)0) {
          *(unsigned int*)data = UINT32_C(1); /* CU_MEMORYTYPE_HOST */
        } else {
          result = CUDA_ERROR_INVALID_VALUE;
        }
        break;
      case 3: /* CU_POINTER_ATTRIBUTE_DEVICE_POINTER */
        if (found_device == 0) {
          result = CUDA_ERROR_INVALID_VALUE;
        } else {
          *(CUdeviceptr*)data = ptr;
        }
        break;
      case 4: /* CU_POINTER_ATTRIBUTE_HOST_POINTER */
        if (found_device == 0 || memory->host_ptr == (void*)0) {
          result = CUDA_ERROR_INVALID_VALUE;
        } else {
          *(void**)data = (void*)((uint8_t*)memory->host_ptr + offset);
        }
        break;
      case 8: /* CU_POINTER_ATTRIBUTE_IS_MANAGED */
        *(unsigned int*)data =
            (found_device != 0 && (memory->flags & MF_CUDA_MEMORY_FLAG_MANAGED) != UINT32_C(0))
                ? UINT32_C(1)
                : UINT32_C(0);
        break;
      case 9: /* CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL */
        if (found_device == 0) {
          result = CUDA_ERROR_INVALID_VALUE;
        } else {
          CUdevice visible_device = 0;
          result = mf_cuda_visible_ordinal_locked(memory->device_index, &visible_device);
          if (result == CUDA_SUCCESS) {
            *(int*)data = (int)visible_device;
          }
        }
        break;
      case 10: /* CU_POINTER_ATTRIBUTE_RANGE_START_ADDR */
        if (found_device == 0) {
          result = CUDA_ERROR_INVALID_VALUE;
        } else {
          *(CUdeviceptr*)data = (CUdeviceptr)memory->address;
        }
        break;
      case 11: /* CU_POINTER_ATTRIBUTE_RANGE_SIZE */
        if (found_device == 0) {
          result = CUDA_ERROR_INVALID_VALUE;
        } else {
          *(size_t*)data = (size_t)memory->size;
        }
        break;
      default:
        result = CUDA_ERROR_NOT_SUPPORTED;
        break;
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuPointerGetAttributes(unsigned int numAttributes, CUpointer_attribute* attributes,
                                void** data, CUdeviceptr ptr) {
  unsigned int index = UINT32_C(0);
  if (numAttributes == UINT32_C(0)) {
    return CUDA_SUCCESS;
  }
  if (attributes == (CUpointer_attribute*)0 || data == (void**)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  for (index = UINT32_C(0); index < numAttributes; ++index) {
    CUresult result = cuPointerGetAttribute(data[index], attributes[index], ptr);
    if (result != CUDA_SUCCESS) {
      return result;
    }
  }
  return CUDA_SUCCESS;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static int mf_cuda_cpu_supports_avx2(void) {
  static atomic_int cached = -1;
  int v = atomic_load_explicit(&cached, memory_order_relaxed);
  if (v < 0) {
    v = __builtin_cpu_supports("avx2") != 0 ? 1 : 0;
    atomic_store_explicit(&cached, v, memory_order_relaxed);
  }
  return v;
}

__attribute__((target("avx2"))) static void mf_cuda_copy_avx2_nt(uint8_t* dst, const uint8_t* src,
                                                                 size_t bytes) {
  size_t i = (size_t)0;
  const uintptr_t mis = (uintptr_t)dst & (uintptr_t)31U;
  if (mis != (uintptr_t)0) {
    size_t lead = (size_t)32U - (size_t)mis;
    if (lead > bytes) {
      lead = bytes;
    }
    (void)memcpy(dst, src, lead);
    dst += lead;
    src += lead;
    bytes -= lead;
  }
  for (; i + (size_t)128U <= bytes; i += (size_t)128U) {
    const __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
    const __m256i v1 = _mm256_loadu_si256((const __m256i*)(const void*)(src + i + (size_t)32U));
    const __m256i v2 = _mm256_loadu_si256((const __m256i*)(const void*)(src + i + (size_t)64U));
    const __m256i v3 = _mm256_loadu_si256((const __m256i*)(const void*)(src + i + (size_t)96U));
    _mm256_stream_si256((__m256i*)(void*)(dst + i), v0);
    _mm256_stream_si256((__m256i*)(void*)(dst + i + (size_t)32U), v1);
    _mm256_stream_si256((__m256i*)(void*)(dst + i + (size_t)64U), v2);
    _mm256_stream_si256((__m256i*)(void*)(dst + i + (size_t)96U), v3);
  }
  for (; i + (size_t)32U <= bytes; i += (size_t)32U) {
    const __m256i v0 = _mm256_loadu_si256((const __m256i*)(const void*)(src + i));
    _mm256_stream_si256((__m256i*)(void*)(dst + i), v0);
  }
  if (i < bytes) {
    (void)memcpy(dst + i, src + i, bytes - i);
  }
  _mm_sfence();
}

static void mf_cuda_copy_range_fast(uint8_t* dst, const uint8_t* src, size_t bytes,
                                    uint32_t use_nt) {
  if (use_nt != UINT32_C(0) && mf_cuda_cpu_supports_avx2() != 0) {
    mf_cuda_copy_avx2_nt(dst, src, bytes);
    return;
  }
  (void)memcpy(dst, src, bytes);
}
#else
static void mf_cuda_copy_range_fast(uint8_t* dst, const uint8_t* src, size_t bytes,
                                    uint32_t use_nt) {
  (void)use_nt;
  (void)memcpy(dst, src, bytes);
}
#endif

/* Persistent fork-safe multi-threaded stripe pool for >= 2 MiB non-pinned H2D staging.
   Saturates DDR5 channels on the client side (matching daemon PeerCopyPool::copy_local)
   with zero heap allocations and zero overhead on small copies or kernel launches.
   L3-fitting 2..8 MiB multi-stripe copies use temporal memcpy so daemon reads hit L3;
   >= 16 MiB (exceeding L3) and 1 MiB single-threaded copies use AVX2 streaming stores. */
#define MF_CUDA_H2D_POOL_STRIPES UINT32_C(8)
#define MF_CUDA_H2D_POOL_WORKERS (MF_CUDA_H2D_POOL_STRIPES - UINT32_C(1))
#define MF_CUDA_H2D_POOL_MIN_BYTES (UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024))
#define MF_CUDA_H2D_NT_LARGE_BYTES (UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024))

typedef struct mf_cuda_h2d_copy_pool {
  pthread_mutex_t mu;
  pthread_cond_t cv_work;
  pthread_cond_t cv_done;
  pthread_t workers[MF_CUDA_H2D_POOL_WORKERS];
  uint32_t worker_ids[MF_CUDA_H2D_POOL_WORKERS];
  uint8_t* dst;
  const uint8_t* src;
  size_t total_bytes;
  size_t stripe_bytes;
  uint32_t active_workers;
  uint32_t use_nt;
  uint64_t generation;
  _Atomic(uint32_t) remaining;
  int started;
  int stop;
  pid_t owner_pid;
} mf_cuda_h2d_copy_pool;

static mf_cuda_h2d_copy_pool mf_cuda_h2d_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
};

static void* mf_cuda_h2d_pool_worker(void* arg) {
  const uint32_t widx = *(const uint32_t*)arg;
  uint64_t seen_gen = UINT64_C(0);
  for (;;) {
    uint8_t* dst = (uint8_t*)0;
    const uint8_t* src = (const uint8_t*)0;
    size_t len = (size_t)0;
    uint32_t use_nt = UINT32_C(0);
    (void)pthread_mutex_lock(&mf_cuda_h2d_pool.mu);
    while (mf_cuda_h2d_pool.stop == 0 &&
           (mf_cuda_h2d_pool.generation == seen_gen ||
            widx >= mf_cuda_h2d_pool.active_workers)) {
      (void)pthread_cond_wait(&mf_cuda_h2d_pool.cv_work, &mf_cuda_h2d_pool.mu);
    }
    if (mf_cuda_h2d_pool.stop != 0) {
      (void)pthread_mutex_unlock(&mf_cuda_h2d_pool.mu);
      return (void*)0;
    }
    seen_gen = mf_cuda_h2d_pool.generation;
    const size_t stripe_idx = (size_t)widx + (size_t)1U;
    const size_t off = stripe_idx * mf_cuda_h2d_pool.stripe_bytes;
    const size_t total = mf_cuda_h2d_pool.total_bytes;
    const int is_last = (widx + UINT32_C(1) == mf_cuda_h2d_pool.active_workers) ? 1 : 0;
    len = (is_last != 0) ? (total - off) : mf_cuda_h2d_pool.stripe_bytes;
    dst = mf_cuda_h2d_pool.dst + off;
    src = mf_cuda_h2d_pool.src + off;
    use_nt = mf_cuda_h2d_pool.use_nt;
    (void)pthread_mutex_unlock(&mf_cuda_h2d_pool.mu);
    if (len > (size_t)0) {
      mf_cuda_copy_range_fast(dst, src, len, use_nt);
    }
    if (atomic_fetch_sub_explicit(&mf_cuda_h2d_pool.remaining, UINT32_C(1),
                                  memory_order_acq_rel) == UINT32_C(1)) {
      (void)pthread_mutex_lock(&mf_cuda_h2d_pool.mu);
      (void)pthread_cond_signal(&mf_cuda_h2d_pool.cv_done);
      (void)pthread_mutex_unlock(&mf_cuda_h2d_pool.mu);
    }
  }
}

static int mf_cuda_h2d_pool_ensure_started(void) {
  const pid_t self_pid = getpid();
  if (mf_cuda_h2d_pool.started != 0 && mf_cuda_h2d_pool.owner_pid == self_pid) {
    return 1;
  }
  if (mf_cuda_h2d_pool.started != 0 && mf_cuda_h2d_pool.owner_pid != self_pid) {
    (void)pthread_mutex_init(&mf_cuda_h2d_pool.mu, (const pthread_mutexattr_t*)0);
    (void)pthread_cond_init(&mf_cuda_h2d_pool.cv_work, (const pthread_condattr_t*)0);
    (void)pthread_cond_init(&mf_cuda_h2d_pool.cv_done, (const pthread_condattr_t*)0);
    mf_cuda_h2d_pool.started = 0;
    mf_cuda_h2d_pool.stop = 0;
    mf_cuda_h2d_pool.generation = UINT64_C(0);
    mf_cuda_h2d_pool.active_workers = UINT32_C(0);
    atomic_store_explicit(&mf_cuda_h2d_pool.remaining, UINT32_C(0), memory_order_release);
  }
  mf_cuda_h2d_pool.stop = 0;
  mf_cuda_h2d_pool.owner_pid = self_pid;
  uint32_t spawned = UINT32_C(0);
  for (uint32_t w = UINT32_C(0); w < MF_CUDA_H2D_POOL_WORKERS; ++w) {
    mf_cuda_h2d_pool.worker_ids[w] = w;
    if (pthread_create(&mf_cuda_h2d_pool.workers[w], (const pthread_attr_t*)0,
                       mf_cuda_h2d_pool_worker, &mf_cuda_h2d_pool.worker_ids[w]) != 0) {
      break;
    }
    spawned += UINT32_C(1);
  }
  if (spawned < MF_CUDA_H2D_POOL_WORKERS) {
    (void)pthread_mutex_lock(&mf_cuda_h2d_pool.mu);
    mf_cuda_h2d_pool.stop = 1;
    (void)pthread_cond_broadcast(&mf_cuda_h2d_pool.cv_work);
    (void)pthread_mutex_unlock(&mf_cuda_h2d_pool.mu);
    for (uint32_t w = UINT32_C(0); w < spawned; ++w) {
      (void)pthread_join(mf_cuda_h2d_pool.workers[w], (void**)0);
    }
    mf_cuda_h2d_pool.stop = 0;
    mf_cuda_h2d_pool.started = 0;
    return 0;
  }
  mf_cuda_h2d_pool.started = 1;
  return 1;
}

__attribute__((destructor)) static void mf_cuda_h2d_pool_shutdown(void) {
  if (mf_cuda_h2d_pool.started == 0 || mf_cuda_h2d_pool.owner_pid != getpid()) {
    return;
  }
  (void)pthread_mutex_lock(&mf_cuda_h2d_pool.mu);
  mf_cuda_h2d_pool.stop = 1;
  (void)pthread_cond_broadcast(&mf_cuda_h2d_pool.cv_work);
  (void)pthread_mutex_unlock(&mf_cuda_h2d_pool.mu);
  for (uint32_t w = UINT32_C(0); w < MF_CUDA_H2D_POOL_WORKERS; ++w) {
    (void)pthread_join(mf_cuda_h2d_pool.workers[w], (void**)0);
  }
  mf_cuda_h2d_pool.started = 0;
  mf_cuda_h2d_pool.stop = 0;
}

static void mf_cuda_h2d_stage_copy_locked(uint8_t* dst, const uint8_t* src, size_t bytes) {
  const uintptr_t dst_addr = (uintptr_t)dst;
  const uintptr_t src_addr = (uintptr_t)src;
  const int disjoint =
      (dst_addr >= src_addr) ? ((dst_addr - src_addr) >= bytes) : ((src_addr - dst_addr) >= bytes);
  if (disjoint == 0) {
    (void)memmove(dst, src, bytes);
    return;
  }
  if ((uint64_t)bytes < MF_CUDA_H2D_POOL_MIN_BYTES || mf_cuda_h2d_pool_ensure_started() == 0) {
    const uint32_t st_nt =
        ((uint64_t)bytes >= MF_CUDA_H2D_STAGE_MIN_BYTES) ? UINT32_C(1) : UINT32_C(0);
    mf_cuda_copy_range_fast(dst, src, bytes, st_nt);
    return;
  }
  const uint32_t use_nt =
      ((uint64_t)bytes >= MF_CUDA_H2D_NT_LARGE_BYTES) ? UINT32_C(1) : UINT32_C(0);
  const uint32_t stripes =
      ((uint64_t)bytes >= (UINT64_C(8) * UINT64_C(1024) * UINT64_C(1024)))
          ? MF_CUDA_H2D_POOL_STRIPES
          : UINT32_C(4);
  const size_t stripe = ((bytes / (size_t)stripes) & ~(size_t)4095U);
  if (stripe == (size_t)0) {
    mf_cuda_copy_range_fast(dst, src, bytes, use_nt);
    return;
  }
  const uint32_t nworkers = stripes - UINT32_C(1);
  (void)pthread_mutex_lock(&mf_cuda_h2d_pool.mu);
  mf_cuda_h2d_pool.dst = dst;
  mf_cuda_h2d_pool.src = src;
  mf_cuda_h2d_pool.total_bytes = bytes;
  mf_cuda_h2d_pool.stripe_bytes = stripe;
  mf_cuda_h2d_pool.active_workers = nworkers;
  mf_cuda_h2d_pool.use_nt = use_nt;
  atomic_store_explicit(&mf_cuda_h2d_pool.remaining, nworkers, memory_order_release);
  mf_cuda_h2d_pool.generation += UINT64_C(1);
  (void)pthread_cond_broadcast(&mf_cuda_h2d_pool.cv_work);
  (void)pthread_mutex_unlock(&mf_cuda_h2d_pool.mu);

  mf_cuda_copy_range_fast(dst, src, stripe, use_nt);

  if (atomic_load_explicit(&mf_cuda_h2d_pool.remaining, memory_order_acquire) != UINT32_C(0)) {
    (void)pthread_mutex_lock(&mf_cuda_h2d_pool.mu);
    while (atomic_load_explicit(&mf_cuda_h2d_pool.remaining, memory_order_acquire) !=
           UINT32_C(0)) {
      (void)pthread_cond_wait(&mf_cuda_h2d_pool.cv_done, &mf_cuda_h2d_pool.mu);
    }
    (void)pthread_mutex_unlock(&mf_cuda_h2d_pool.mu);
  }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2"))) static void mf_cuda_fill_avx2_nt(uint8_t* dst,
                                                                 unsigned char fill_byte,
                                                                 size_t bytes) {
  const __m256i val = _mm256_set1_epi8((char)fill_byte);
  size_t i = (size_t)0;
  const uintptr_t mis = (uintptr_t)dst & (uintptr_t)31U;
  if (mis != (uintptr_t)0) {
    size_t lead = (size_t)32U - (size_t)mis;
    if (lead > bytes) {
      lead = bytes;
    }
    (void)memset(dst, (int)fill_byte, lead);
    dst += lead;
    bytes -= lead;
  }
  for (; i + (size_t)128U <= bytes; i += (size_t)128U) {
    _mm256_stream_si256((__m256i*)(void*)(dst + i), val);
    _mm256_stream_si256((__m256i*)(void*)(dst + i + (size_t)32U), val);
    _mm256_stream_si256((__m256i*)(void*)(dst + i + (size_t)64U), val);
    _mm256_stream_si256((__m256i*)(void*)(dst + i + (size_t)96U), val);
  }
  for (; i + (size_t)32U <= bytes; i += (size_t)32U) {
    _mm256_stream_si256((__m256i*)(void*)(dst + i), val);
  }
  if (i < bytes) {
    (void)memset(dst + i, (int)fill_byte, bytes - i);
  }
  _mm_sfence();
}
#endif

static void mf_cuda_h2d_stage_try_retire_locked(mf_cuda_h2d_stage_slot* slot) {
  if (slot->last_request != UINT64_C(0) &&
      mf_cuda_request_pending_locked(slot->last_request) == 0) {
    slot->last_request = UINT64_C(0);
    slot->used_bytes = UINT64_C(0);
  }
}

static CUresult mf_cuda_copy_impl_core_locked(
    uint32_t context_index, mf_cuda_object* context, uint32_t direction,
    CUdeviceptr destination_device, void* destination_host, CUdeviceptr source_device,
    const void* source_host, size_t bytes, CUstream stream, uint32_t asynchronous,
    uint32_t per_thread_default, uint32_t fill_mode, unsigned char fill_byte) {
  uint64_t destination_offset = 0;
  uint64_t source_offset = 0;
  uint64_t host_id = 0;
  uint64_t host_generation = 0;
  uint64_t argument_id = 0;
  uint64_t argument_generation = 0;
  uint32_t argument_cached = UINT32_C(0);
  uint32_t direct_host_copy = UINT32_C(0);
  uint32_t use_persistent_host = UINT32_C(0);
  uint32_t use_staged_h2d = UINT32_C(0);
  uint32_t staged_slot_index = UINT32_C(0);
  uint64_t staged_offset = UINT64_C(0);
  uint64_t staged_aligned_bytes = UINT64_C(0);
  int staged_can_bump = 0;
  uint32_t region_copy = UINT32_C(0);
  uint32_t must_drain = UINT32_C(0);
  uint32_t memory_indices[2] = {MF_CUDA_INDEX_NONE, MF_CUDA_INDEX_NONE};
  uint32_t memory_generations[2] = {UINT32_C(0), UINT32_C(0)};
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  mf_cuda_object* destination_memory = (mf_cuda_object*)0;
  mf_cuda_object* source_memory = (mf_cuda_object*)0;
  mf_cuda_object* persistent_host_memory = (mf_cuda_object*)0;
  mf_cuda_h2d_stage_ring* staged_ring = (mf_cuda_h2d_stage_ring*)0;
  mf_cuda_h2d_stage_slot* staged_slot = (mf_cuda_h2d_stage_slot*)0;
  mf_client_completion_v1 completion = {0};
  mf_client_payload_v1 host_payload;
  mf_cuda_copy_argument_block arguments;
  mf_cuda_pending pending;
  mf_cuda_command command = {MF_CUDA_COMMAND_COPY, 0, {0, 0, 0, 0}, 0};
  uint64_t request_id = UINT64_C(0);
  uint64_t stream_last_request = UINT64_C(0);
  CUresult completion_result = CUDA_SUCCESS;
  CUresult result = CUDA_SUCCESS;
  mf_cuda_payload_initialize_empty(&host_payload);
  mf_cuda_pending_initialize(&pending);
  if (direction != MF_CUDA_COPY_D2H) {
    mf_cuda_invalidate_launch_hints_locked();
  }
  result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_scope_locked(context_index, context, stream_record, per_thread_default,
                                         &pending.stream_index, &pending.stream_generation,
                                         &stream_last_request);
  }
  if (result == CUDA_SUCCESS && direction != MF_CUDA_COPY_D2H) {
    result =
        mf_cuda_memory_locked(destination_device, bytes, &destination_memory, &destination_offset);
  }
  if (result == CUDA_SUCCESS && direction != MF_CUDA_COPY_H2D) {
    result = mf_cuda_memory_locked(source_device, bytes, &source_memory, &source_offset);
  }
  if (result == CUDA_SUCCESS &&
      ((destination_memory != (mf_cuda_object*)0 &&
        !mf_cuda_memory_accessible_in_context(destination_memory, context_index)) ||
       (source_memory != (mf_cuda_object*)0 &&
        !mf_cuda_memory_accessible_in_context(source_memory, context_index)))) {
    result = CUDA_ERROR_INVALID_CONTEXT;
  }
  if (result == CUDA_SUCCESS && stream_record != (mf_cuda_object*)0) {
    const uint32_t cap_stream_index = (uint32_t)(stream_record - mf_cuda_global.streams);
    uint32_t captured = UINT32_C(0);
    result = mf_cuda_graph_try_record_copy(cap_stream_index, stream_record->generation, direction,
                                           destination_device, destination_host, source_device,
                                           source_host, bytes, &captured);
    if (captured != UINT32_C(0)) {
      mf_client_payload_close_v1(&host_payload);
      (void)stream_last_request;
      return result;
    }
  }
  if (result == CUDA_SUCCESS && direction == MF_CUDA_COPY_D2D && bytes == (size_t)4 &&
      stream == (CUstream)0 && mf_cuda_adam_ph_has_any() != 0 &&
      mf_cg_lp_try_stack_d2d_locked(context_index, context, per_thread_default,
                                    (uint64_t)destination_device, (uint64_t)source_device) != 0) {
    mf_client_payload_close_v1(&host_payload);
    (void)stream_last_request;
    return CUDA_SUCCESS;
  }
  if (result == CUDA_SUCCESS && direction == MF_CUDA_COPY_D2D && stream == (CUstream)0 &&
      asynchronous != UINT32_C(0) && per_thread_default == UINT32_C(0) &&
      mf_cuda_adam_ph_has_any() != 0 &&
      mf_lazy_sort_try_d2d_locked(context_index, context, (uint64_t)destination_device,
                                  (uint64_t)source_device, (uint64_t)bytes) != 0) {
    mf_client_payload_close_v1(&host_payload);
    (void)stream_last_request;
    return CUDA_SUCCESS;
  }
  if (result == CUDA_SUCCESS && direction != MF_CUDA_COPY_D2H && bytes > (size_t)0) {
    mf_cuda_norm_rstd_invalidate_range((uint64_t)destination_device, (uint64_t)bytes);
  }
  if (result == CUDA_SUCCESS && mf_cuda_adam_ph_has_any() != 0) {
    result = mf_cuda_adam_ph_sync_copy_locked(context_index, context, (uint32_t)direction,
                                              (uint64_t)destination_device,
                                              (uint64_t)source_device, (uint64_t)bytes);
  }
  /* Coherent UMA / pinned host in-process copy path: when both endpoints have
     direct CPU-visible pointers (H2D into managed/pinned, D2H from managed/pinned,
     or D2D between two managed/pinned buffers), drain prior stream work and copy
     directly into the shared memfd mapping with zero IPC overhead. */
  if (result == CUDA_SUCCESS &&
      ((direction == MF_CUDA_COPY_H2D && destination_memory != (mf_cuda_object*)0 &&
        destination_memory->host_ptr != (void*)0) ||
       (direction == MF_CUDA_COPY_D2H && source_memory != (mf_cuda_object*)0 &&
        source_memory->host_ptr != (void*)0) ||
       (direction == MF_CUDA_COPY_D2D && destination_memory != (mf_cuda_object*)0 &&
        source_memory != (mf_cuda_object*)0 && destination_memory->host_ptr != (void*)0 &&
        source_memory->host_ptr != (void*)0))) {
    if (stream_last_request != UINT64_C(0)) {
      result = mf_cuda_drain_through_locked(stream_last_request);
    }
    if (result == CUDA_SUCCESS) {
      void* dst_cpu = (direction == MF_CUDA_COPY_D2H)
                          ? destination_host
                          : (void*)((uint8_t*)destination_memory->host_ptr + destination_offset);
      if (fill_mode != UINT32_C(0) && direction == MF_CUDA_COPY_H2D) {
        (void)memset(dst_cpu, (int)fill_byte, bytes);
      } else {
        const void* src_cpu =
            (direction == MF_CUDA_COPY_H2D)
                ? source_host
                : (const void*)((const uint8_t*)source_memory->host_ptr + source_offset);
        (void)memmove(dst_cpu, src_cpu, bytes);
      }
    }
    mf_client_payload_close_v1(&host_payload);
    return result;
  }
  /* Mixed D2D where one side is CPU-mapped host/managed memory and the other is
     pure device memory: if using the mock transport (which does not share memfd
     pages) or a registered buffer with remote_id == 0, convert cleanly to H2D/D2H. */
  if (result == CUDA_SUCCESS && direction == MF_CUDA_COPY_D2D &&
      destination_memory != (mf_cuda_object*)0 && source_memory != (mf_cuda_object*)0) {
    if (source_memory->host_ptr != (void*)0 && destination_memory->host_ptr == (void*)0 &&
        (mf_cuda_global.transport.control != (void*)0 || source_memory->remote_id == UINT64_C(0))) {
      if (stream_last_request != UINT64_C(0)) {
        result = mf_cuda_drain_through_locked(stream_last_request);
      }
      direction = MF_CUDA_COPY_H2D;
      source_host = (const void*)((const uint8_t*)source_memory->host_ptr + source_offset);
      source_memory = (mf_cuda_object*)0;
      source_offset = UINT64_C(0);
    } else if (destination_memory->host_ptr != (void*)0 && source_memory->host_ptr == (void*)0 &&
               (mf_cuda_global.transport.control != (void*)0 ||
                destination_memory->remote_id == UINT64_C(0))) {
      direction = MF_CUDA_COPY_D2H;
      destination_host = (void*)((uint8_t*)destination_memory->host_ptr + destination_offset);
      destination_memory = (mf_cuda_object*)0;
      destination_offset = UINT64_C(0);
    }
  }
  /* Real metafluxd zero-copy path for pinned/managed host buffers used with
     H2D/D2H against pure device memory: reuse the persistent kHostMemory handle
     directly so async copies stay non-blocking with zero staging memcpy. */
  if (result == CUDA_SUCCESS && fill_mode == UINT32_C(0) &&
      mf_cuda_global.transport.control == (void*)0 &&
      mf_cuda_global.cdev_active == UINT32_C(0) && direction != MF_CUDA_COPY_D2D) {
    mf_cuda_object* candidate = (mf_cuda_object*)0;
    uint64_t candidate_offset = UINT64_C(0);
    const CUdeviceptr host_addr = (CUdeviceptr)(uintptr_t)(direction == MF_CUDA_COPY_H2D
                                                               ? source_host
                                                               : (const void*)destination_host);
    if (mf_cuda_memory_locked(host_addr, bytes, &candidate, &candidate_offset) == CUDA_SUCCESS &&
        candidate != (mf_cuda_object*)0 &&
        (candidate->flags & MF_CUDA_MEMORY_FLAG_MEMFD_BACKED) != UINT32_C(0) &&
        candidate->remote_id != UINT64_C(0) && candidate->remote_generation != UINT64_C(0) &&
        (candidate_offset == UINT64_C(0) ||
         (mf_cuda_global.transport.negotiated_capabilities & MF_CLIENT_CAP_COPY_REGION_V1) !=
             UINT64_C(0))) {
      persistent_host_memory = candidate;
      use_persistent_host = UINT32_C(1);
      host_id = candidate->remote_id;
      host_generation = candidate->remote_generation;
      if (direction == MF_CUDA_COPY_H2D) {
        source_offset = candidate_offset;
      } else {
        destination_offset = candidate_offset;
      }
    }
  }
  /* 4-slot 16 MiB registered memfd H2D staging ring with bump-allocator packing:
     - Uses temporal memset for < 8 MiB (zero source RFO; stays L3-warm for daemon reads) and
       AVX2 non-temporal streaming stores for copies >= 1 MiB / fills >= 8 MiB.
     - Prefers registered kHostMemory memfd (avoiding process_vm_readv double-copy for async).
     - Async H2D & staged memset: packs 1 B .. 16 MiB into active slot at 64B alignment.
     - Sync H2D uses direct_host_copy (single 8-thread daemon pass, zero staging copy) when
       negotiated; falls back to staged ring for 1..16 MiB when direct_host_copy is unavailable. */
  if (result == CUDA_SUCCESS && direction == MF_CUDA_COPY_H2D &&
      use_persistent_host == UINT32_C(0) && mf_cuda_global.cdev_active == UINT32_C(0) &&
      (uint64_t)bytes <= MF_CUDA_H2D_STAGE_MAX_BYTES &&
      (asynchronous != UINT32_C(0) || fill_mode != UINT32_C(0) ||
       ((uint64_t)bytes >= MF_CUDA_H2D_STAGE_MIN_BYTES &&
        (mf_cuda_global.direct_host_copy_ready == UINT32_C(0) ||
         (mf_cuda_global.transport.negotiated_capabilities & MF_CLIENT_CAP_DIRECT_HOST_COPY_V1) ==
             UINT64_C(0))))) {
    const int can_copy_region =
        ((mf_cuda_global.transport.negotiated_capabilities & MF_CLIENT_CAP_COPY_REGION_V1) !=
         UINT64_C(0))
            ? 1
            : 0;
    const int use_direct_stage =
        (mf_cuda_global.direct_host_copy_ready != UINT32_C(0) &&
         (mf_cuda_global.transport.negotiated_capabilities & MF_CLIENT_CAP_DIRECT_HOST_COPY_V1) !=
             UINT64_C(0))
            ? 1
            : 0;
    const int use_shared_memfd =
        (mf_cuda_global.transport.control == (void*)0 &&
         mf_cuda_global.session.socket_fd >= 0 &&
         (use_direct_stage == 0 || (uint64_t)bytes >= MF_CUDA_H2D_STAGE_MIN_BYTES) &&
         (destination_offset == UINT64_C(0) || can_copy_region != 0))
            ? 1
            : 0;
    if (use_shared_memfd != 0 || use_direct_stage != 0) {
      mf_cuda_h2d_stage_ring* ring = &mf_cuda_global.h2d_stage[context_index];
      uint32_t slot_index = UINT32_C(0);
      mf_cuda_h2d_stage_slot* slot = (mf_cuda_h2d_stage_slot*)0;
      const uint64_t aligned_bytes = ((uint64_t)bytes + UINT64_C(63)) & ~UINT64_C(63);
      const int can_bump_pack = (use_shared_memfd == 0 || can_copy_region != 0) ? 1 : 0;
      uint64_t stage_offset = UINT64_C(0);
      if (ring->context_generation != context->generation) {
        uint32_t si = UINT32_C(0);
        ring->next_slot = UINT32_C(0);
        ring->context_generation = context->generation;
        for (si = UINT32_C(0); si < MF_CUDA_H2D_STAGE_SLOTS; ++si) {
          ring->slots[si].last_request = UINT64_C(0);
          ring->slots[si].used_bytes = UINT64_C(0);
        }
      }
      slot_index = ring->next_slot % MF_CUDA_H2D_STAGE_SLOTS;
      slot = &ring->slots[slot_index];
      if (slot->active != UINT32_C(0) && slot->used_bytes > UINT64_C(0)) {
        mf_cuda_h2d_stage_try_retire_locked(slot);
      }
      if (slot->active != UINT32_C(0) && slot->used_bytes > UINT64_C(0)) {
        /* When copying to offset 0 via registered memfd, prefer an idle slot at
           stage_offset 0 (region_copy = 0, zero control IPCs) before bump-packing. */
        if (use_shared_memfd != 0 && destination_offset == UINT64_C(0)) {
          uint32_t probe = UINT32_C(1);
          uint32_t chosen = MF_CUDA_H2D_STAGE_SLOTS;
          for (probe = UINT32_C(1); probe < MF_CUDA_H2D_STAGE_SLOTS; ++probe) {
            const uint32_t cand_idx = (slot_index + probe) % MF_CUDA_H2D_STAGE_SLOTS;
            mf_cuda_h2d_stage_slot* cand = &ring->slots[cand_idx];
            if (cand->active != UINT32_C(0)) {
              mf_cuda_h2d_stage_try_retire_locked(cand);
              if (cand->last_request == UINT64_C(0) && cand->used_bytes == UINT64_C(0)) {
                chosen = cand_idx;
                break;
              }
            } else if ((uint64_t)bytes >= MF_CUDA_H2D_STAGE_MIN_BYTES &&
                       chosen == MF_CUDA_H2D_STAGE_SLOTS) {
              chosen = cand_idx;
            }
          }
          if (chosen < MF_CUDA_H2D_STAGE_SLOTS) {
            slot_index = chosen;
            ring->next_slot = chosen;
            slot = &ring->slots[chosen];
            stage_offset = UINT64_C(0);
          }
        }
        if (slot->active != UINT32_C(0) && slot->used_bytes > UINT64_C(0)) {
          if (can_bump_pack != 0 && slot->used_bytes <= MF_CUDA_H2D_STAGE_MAX_BYTES &&
              (uint64_t)bytes <= MF_CUDA_H2D_STAGE_MAX_BYTES - slot->used_bytes) {
            stage_offset = slot->used_bytes;
          } else {
            /* Seal current slot for reuse at offset 0 on wraparound and advance. */
            slot->used_bytes = UINT64_C(0);
            slot_index = (slot_index + UINT32_C(1)) % MF_CUDA_H2D_STAGE_SLOTS;
            ring->next_slot = slot_index;
            slot = &ring->slots[slot_index];
            stage_offset = UINT64_C(0);
          }
        }
      }
      if (slot->active == UINT32_C(0)) {
        mf_client_payload_v1 new_payload;
        mf_cuda_payload_initialize_empty(&new_payload);
        if (mf_client_payload_create_v1((const uint8_t*)0, MF_CUDA_H2D_STAGE_MAX_BYTES,
                                        MF_CLIENT_PAYLOAD_WRITABLE_V1, &new_payload) ==
                MF_SHARED_SUCCESS &&
            new_payload.mapping != (void*)0) {
#ifdef MADV_HUGEPAGE
          (void)madvise(new_payload.mapping, (size_t)MF_CUDA_H2D_STAGE_MAX_BYTES, MADV_HUGEPAGE);
#endif
          uint64_t reg_id = UINT64_C(0);
          uint64_t reg_gen = UINT64_C(0);
          int reg_ok = 1;
          if (use_shared_memfd != 0) {
            if (mf_cuda_register_shared_payload_locked(&new_payload, MF_CUDA_H2D_STAGE_MAX_BYTES,
                                                       &reg_id, &reg_gen) != CUDA_SUCCESS ||
                reg_id == UINT64_C(0) || reg_gen == UINT64_C(0)) {
              reg_id = UINT64_C(0);
              reg_gen = UINT64_C(0);
              reg_ok = (use_direct_stage != 0) ? 1 : 0;
            }
          }
          if (reg_ok != 0) {
            slot->payload = new_payload;
            slot->host_id = reg_id;
            slot->host_generation = reg_gen;
            slot->last_request = UINT64_C(0);
            slot->used_bytes = UINT64_C(0);
            slot->active = UINT32_C(1);
          } else {
            mf_client_payload_close_v1(&new_payload);
          }
        } else {
          mf_client_payload_close_v1(&new_payload);
        }
      }
      if (slot->active != UINT32_C(0) && slot->payload.mapping != (void*)0 &&
          ((use_shared_memfd != 0 && slot->host_id != UINT64_C(0) &&
            slot->host_generation != UINT64_C(0)) ||
           use_direct_stage != 0)) {
        if (stage_offset == UINT64_C(0) && slot->last_request != UINT64_C(0)) {
          mf_cuda_h2d_stage_try_retire_locked(slot);
          if (slot->last_request != UINT64_C(0)) {
            result = mf_cuda_drain_through_locked(slot->last_request);
            if (result == CUDA_SUCCESS) {
              slot->last_request = UINT64_C(0);
              slot->used_bytes = UINT64_C(0);
            }
          }
        }
        if (result == CUDA_SUCCESS) {
          uint8_t* stage_dst = (uint8_t*)slot->payload.mapping + stage_offset;
          if (fill_mode != UINT32_C(0)) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if ((uint64_t)bytes >= (UINT64_C(8) * UINT64_C(1024) * UINT64_C(1024)) &&
                mf_cuda_cpu_supports_avx2() != 0) {
              mf_cuda_fill_avx2_nt(stage_dst, fill_byte, bytes);
            } else
#endif
            {
              (void)memset(stage_dst, (int)fill_byte, bytes);
            }
          } else {
            mf_cuda_h2d_stage_copy_locked(stage_dst, (const uint8_t*)source_host, bytes);
          }
          staged_ring = ring;
          staged_slot = slot;
          staged_slot_index = slot_index;
          staged_offset = stage_offset;
          staged_aligned_bytes = aligned_bytes;
          staged_can_bump = can_bump_pack;
          use_staged_h2d = UINT32_C(1);
          if (use_shared_memfd != 0 && slot->host_id != UINT64_C(0) &&
              slot->host_generation != UINT64_C(0)) {
            use_persistent_host = UINT32_C(1);
            host_id = slot->host_id;
            host_generation = slot->host_generation;
            source_offset = stage_offset;
          } else {
            direct_host_copy = UINT32_C(1);
            source_host = (const void*)stage_dst;
          }
        }
      }
    }
  }
  if (result == CUDA_SUCCESS && fill_mode != UINT32_C(0) && use_staged_h2d == UINT32_C(0)) {
    mf_client_payload_close_v1(&host_payload);
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  if (result == CUDA_SUCCESS && use_persistent_host == UINT32_C(0) &&
      use_staged_h2d == UINT32_C(0) && mf_cuda_global.cdev_active == UINT32_C(0) &&
      direction != MF_CUDA_COPY_D2D && mf_cuda_global.direct_host_copy_ready != UINT32_C(0) &&
      (mf_cuda_global.transport.negotiated_capabilities & MF_CLIENT_CAP_DIRECT_HOST_COPY_V1) !=
          UINT64_C(0)) {
    direct_host_copy = UINT32_C(1);
  }
  region_copy = (mf_cuda_global.cdev_active != UINT32_C(0) ||
                 destination_offset != UINT64_C(0) || source_offset != UINT64_C(0))
                    ? UINT32_C(1)
                    : UINT32_C(0);
  if (result == CUDA_SUCCESS &&
      region_copy != UINT32_C(0) &&
      direct_host_copy == UINT32_C(0) &&
      (mf_cuda_global.transport.negotiated_capabilities & MF_CLIENT_CAP_COPY_REGION_V1) ==
          UINT64_C(0)) {
    result = CUDA_ERROR_NOT_SUPPORTED;
  }
  if (result == CUDA_SUCCESS && direct_host_copy == UINT32_C(0) &&
      use_persistent_host == UINT32_C(0)) {
    if (direction == MF_CUDA_COPY_H2D) {
      result =
          mf_cuda_control_locked(MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1,
                                 MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ,
                                 mf_cuda_global.transport.runtime_context_id, (uint64_t)bytes,
                                 source_host, (uint64_t)bytes, &host_id, &host_generation);
    } else if (direction == MF_CUDA_COPY_D2H) {
      result = mf_cuda_control_payload_locked(
          MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1,
          MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_WRITE,
          mf_cuda_global.transport.runtime_context_id, (uint64_t)bytes, destination_host,
          (uint64_t)bytes, &host_id, &host_generation, &host_payload);
    }
  }
  (void)memset(&arguments, 0, sizeof(arguments));
  if (result == CUDA_SUCCESS && direct_host_copy == UINT32_C(0) && region_copy != UINT32_C(0)) {
    arguments.header.magic = MF_SHARED_ARGUMENT_BLOCK_MAGIC;
    arguments.header.abi_version = MF_SHARED_DEVICE_ABI_VERSION_1;
    arguments.header.header_size = (uint32_t)sizeof(arguments.header);
    arguments.header.entry_size = (uint32_t)sizeof(arguments.entries[0]);
    arguments.header.entry_count = MF_COPY_REGION_ARGUMENT_ENTRY_COUNT_V1;
    arguments.header.flags = MF_ARGUMENT_BLOCK_FLAG_COPY_REGION_V1;
    arguments.header.total_size = (uint64_t)MF_CUDA_COPY_ARGUMENT_SIZE;
    arguments.entries[MF_COPY_REGION_DESTINATION_INDEX_V1].kind = MF_ARGUMENT_KIND_BUFFER;
    arguments.entries[MF_COPY_REGION_DESTINATION_INDEX_V1].flags = MF_ARGUMENT_BUFFER_WRITE;
    arguments.entries[MF_COPY_REGION_DESTINATION_INDEX_V1].object_id =
        direction == MF_CUDA_COPY_D2H ? host_id : destination_memory->remote_id;
    arguments.entries[MF_COPY_REGION_DESTINATION_INDEX_V1].object_generation =
        direction == MF_CUDA_COPY_D2H ? host_generation : destination_memory->remote_generation;
    arguments.entries[MF_COPY_REGION_DESTINATION_INDEX_V1].value = destination_offset;
    arguments.entries[MF_COPY_REGION_SOURCE_INDEX_V1].kind = MF_ARGUMENT_KIND_BUFFER;
    arguments.entries[MF_COPY_REGION_SOURCE_INDEX_V1].flags = MF_ARGUMENT_BUFFER_READ;
    arguments.entries[MF_COPY_REGION_SOURCE_INDEX_V1].object_id =
        direction == MF_CUDA_COPY_H2D ? host_id : source_memory->remote_id;
    arguments.entries[MF_COPY_REGION_SOURCE_INDEX_V1].object_generation =
        direction == MF_CUDA_COPY_H2D ? host_generation : source_memory->remote_generation;
    arguments.entries[MF_COPY_REGION_SOURCE_INDEX_V1].value = source_offset;
    arguments.entries[MF_COPY_REGION_BYTE_COUNT_INDEX_V1].kind = MF_ARGUMENT_KIND_U64;
    arguments.entries[MF_COPY_REGION_BYTE_COUNT_INDEX_V1].value = (uint64_t)bytes;
    result = mf_cuda_status(mf_client_copy_region_argument_block_validate_v1(
        (const uint8_t*)&arguments, (uint64_t)MF_CUDA_COPY_ARGUMENT_SIZE));
  }
  if (result == CUDA_SUCCESS && direct_host_copy == UINT32_C(0) && region_copy != UINT32_C(0)) {
    if (destination_memory != (mf_cuda_object*)0) {
      memory_indices[0] = (uint32_t)(destination_memory - mf_cuda_global.memories);
      memory_generations[0] = destination_memory->generation;
    } else if (persistent_host_memory != (mf_cuda_object*)0 && direction == MF_CUDA_COPY_D2H) {
      memory_indices[0] = (uint32_t)(persistent_host_memory - mf_cuda_global.memories);
      memory_generations[0] = persistent_host_memory->generation;
    }
    if (source_memory != (mf_cuda_object*)0) {
      memory_indices[1] = (uint32_t)(source_memory - mf_cuda_global.memories);
      memory_generations[1] = source_memory->generation;
    } else if (persistent_host_memory != (mf_cuda_object*)0 && direction == MF_CUDA_COPY_H2D) {
      memory_indices[1] = (uint32_t)(persistent_host_memory - mf_cuda_global.memories);
      memory_generations[1] = persistent_host_memory->generation;
    }
    result = mf_cuda_copy_cache_acquire_locked(
        &arguments, context_index, context->generation, memory_indices, memory_generations,
        (direction == MF_CUDA_COPY_D2D ||
         (use_persistent_host != UINT32_C(0) && use_staged_h2d == UINT32_C(0)) ||
         (use_staged_h2d != UINT32_C(0) && direct_host_copy == UINT32_C(0)))
            ? UINT32_C(1)
            : UINT32_C(0),
        &argument_id, &argument_generation, &argument_cached);
  }
  if (result == CUDA_SUCCESS) {
    if (direct_host_copy != UINT32_C(0)) {
      mf_cuda_object* device_memory =
          direction == MF_CUDA_COPY_H2D ? destination_memory : source_memory;
      const void* host_pointer =
          direction == MF_CUDA_COPY_H2D ? source_host : (const void*)destination_host;
      command.target = device_memory->remote_id;
      command.arguments[0] = device_memory->remote_generation;
      command.arguments[1] = (uint64_t)(uintptr_t)host_pointer;
      command.arguments[2] = direction == MF_CUDA_COPY_H2D ? destination_offset : source_offset;
      command.arguments[3] = (uint64_t)bytes;
      command.flags = direction == MF_CUDA_COPY_H2D ? MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1
                                                    : MF_RING_COPY_FLAG_DIRECT_HOST_DESTINATION_V1;
    } else if (argument_id != UINT64_C(0)) {
      command.target = argument_id;
      command.arguments[0] = argument_generation;
      command.arguments[1] = UINT64_C(0);
      command.arguments[2] = UINT64_C(0);
      command.arguments[3] = UINT64_C(0);
      command.flags = MF_RING_COPY_FLAG_REGION_ARGUMENT_BLOCK_V1;
    } else {
      command.target = direction == MF_CUDA_COPY_D2H ? host_id : destination_memory->remote_id;
      command.arguments[0] =
          direction == MF_CUDA_COPY_D2H ? host_generation : destination_memory->remote_generation;
      command.arguments[1] = direction == MF_CUDA_COPY_H2D ? host_id : source_memory->remote_id;
      command.arguments[2] =
          direction == MF_CUDA_COPY_H2D ? host_generation : source_memory->remote_generation;
      command.arguments[3] = (uint64_t)bytes;
      command.flags = UINT32_C(0);
    }
    pending.kind = (uint32_t)MF_CUDA_PENDING_COPY;
    must_drain = (use_staged_h2d == UINT32_C(0) &&
                  (asynchronous == UINT32_C(0) ||
                   (direct_host_copy != UINT32_C(0) && direction == MF_CUDA_COPY_H2D)))
                     ? UINT32_C(1)
                     : UINT32_C(0);
    pending.defer_error = must_drain != UINT32_C(0) ? UINT32_C(0) : UINT32_C(1);
    pending.context_index = context_index;
    pending.context_generation = context->generation;
    if (destination_memory != (mf_cuda_object*)0) {
      pending.memory_indices[0] = (uint32_t)(destination_memory - mf_cuda_global.memories);
      pending.memory_generations[0] = destination_memory->generation;
    }
    if (source_memory != (mf_cuda_object*)0) {
      const uint32_t reference_index =
          destination_memory == (mf_cuda_object*)0 ? UINT32_C(0) : UINT32_C(1);
      pending.memory_indices[reference_index] = (uint32_t)(source_memory - mf_cuda_global.memories);
      pending.memory_generations[reference_index] = source_memory->generation;
    }
    if (persistent_host_memory != (mf_cuda_object*)0) {
      const uint32_t reference_index =
          (destination_memory == (mf_cuda_object*)0 && source_memory == (mf_cuda_object*)0)
              ? UINT32_C(0)
              : UINT32_C(1);
      pending.memory_indices[reference_index] =
          (uint32_t)(persistent_host_memory - mf_cuda_global.memories);
      pending.memory_generations[reference_index] = persistent_host_memory->generation;
    }
    pending.host_id = use_persistent_host != UINT32_C(0) ? UINT64_C(0) : host_id;
    pending.host_generation = use_persistent_host != UINT32_C(0) ? UINT64_C(0) : host_generation;
    pending.host_destination =
        direct_host_copy == UINT32_C(0) && use_persistent_host == UINT32_C(0) &&
                direction == MF_CUDA_COPY_D2H
            ? destination_host
            : (void*)0;
    pending.host_byte_count =
        direct_host_copy == UINT32_C(0) && use_persistent_host == UINT32_C(0) &&
                direction == MF_CUDA_COPY_D2H
            ? (uint64_t)bytes
            : UINT64_C(0);
    pending.host_payload = host_payload;
    pending.argument_id = argument_id;
    pending.argument_generation = argument_generation;
    pending.argument_cached = argument_cached;
    if (use_staged_h2d != UINT32_C(0) &&
        mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) >=
            MF_CUDA_PENDING_CAPACITY - UINT32_C(16)) {
      result = mf_cuda_drain_pending_below_locked(MF_CUDA_PENDING_CAPACITY - UINT32_C(16));
    }
    if (result == CUDA_SUCCESS) {
      uint32_t pmi = UINT32_C(0);
      for (pmi = UINT32_C(0); pmi < UINT32_C(2); ++pmi) {
        if (pending.memory_indices[pmi] < MF_CUDA_MEMORY_CAPACITY) {
          (void)atomic_fetch_add_explicit(&mf_cuda_global.memory_pending_refs[pending.memory_indices[pmi]],
                                          UINT32_C(1), memory_order_acq_rel);
        }
      }
      result = mf_cuda_enqueue_locked(&command, &pending, &request_id);
    }
    if (result == CUDA_SUCCESS) {
      mf_cuda_payload_initialize_empty(&host_payload);
      if (staged_slot != (mf_cuda_h2d_stage_slot*)0) {
        const uint64_t next_used = staged_offset + staged_aligned_bytes;
        staged_slot->last_request = request_id;
        if (next_used >= MF_CUDA_H2D_STAGE_MAX_BYTES || staged_can_bump == 0) {
          staged_slot->used_bytes = UINT64_C(0);
          staged_ring->next_slot = (staged_slot_index + UINT32_C(1)) % MF_CUDA_H2D_STAGE_SLOTS;
        } else {
          staged_slot->used_bytes = next_used;
          staged_ring->next_slot = staged_slot_index;
        }
      }
    }
  }
  if (result == CUDA_SUCCESS && must_drain != UINT32_C(0)) {
    result = mf_cuda_drain_request_locked(request_id, &completion, &completion_result);
    if (result == CUDA_SUCCESS) {
      result = completion_result;
    }
  }
  if (result != CUDA_SUCCESS && request_id == UINT64_C(0) && argument_id != UINT64_C(0) &&
      argument_cached == UINT32_C(0)) {
    const CUresult release_result = mf_cuda_control_locked(
        MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, UINT16_C(0), argument_id, argument_generation,
        (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
    if (result == CUDA_SUCCESS) {
      result = release_result;
    }
  }
  if (result != CUDA_SUCCESS && request_id == UINT64_C(0) &&
      use_persistent_host == UINT32_C(0) && host_id != UINT64_C(0)) {
    const CUresult release_result = mf_cuda_control_locked(
        MF_CLIENT_CONTROL_HOST_MEMORY_RELEASE_V1, UINT16_C(0), host_id, host_generation,
        (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
    if (result == CUDA_SUCCESS) {
      result = release_result;
    }
  }
  mf_client_payload_close_v1(&host_payload);
  (void)stream_last_request;
  return result;
}

CUresult mf_cuda_h2d_async_locked(uint32_t context_index, mf_cuda_object* context,
                                  CUdeviceptr destination_device, const void* source_host,
                                  size_t bytes, CUstream stream, uint32_t per_thread_default) {
  if (bytes == (size_t)0) {
    return CUDA_SUCCESS;
  }
  if (context == (mf_cuda_object*)0 || source_host == (const void*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return mf_cuda_copy_impl_core_locked(context_index, context, MF_CUDA_COPY_H2D, destination_device,
                                       (void*)0, (CUdeviceptr)0, source_host, bytes, stream,
                                       UINT32_C(1), per_thread_default, UINT32_C(0), UINT8_C(0));
}

CUresult mf_cuda_d2d_async_locked(uint32_t context_index, mf_cuda_object* context,
                                  CUdeviceptr destination_device, CUdeviceptr source_device,
                                  size_t bytes, CUstream stream, uint32_t per_thread_default) {
  if (bytes == (size_t)0) {
    return CUDA_SUCCESS;
  }
  if (context == (mf_cuda_object*)0 || destination_device == (CUdeviceptr)0 ||
      source_device == (CUdeviceptr)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return mf_cuda_copy_impl_core_locked(context_index, context, MF_CUDA_COPY_D2D, destination_device,
                                       (void*)0, source_device, (const void*)0, bytes, stream,
                                       UINT32_C(1), per_thread_default, UINT32_C(0), UINT8_C(0));
}

static CUresult mf_cuda_copy_impl(uint32_t direction, CUdeviceptr destination_device,
                                  void* destination_host, CUdeviceptr source_device,
                                  const void* source_host, size_t bytes, CUstream stream,
                                  uint32_t asynchronous, uint32_t per_thread_default,
                                  uint32_t fill_mode, unsigned char fill_byte) {
  uint32_t context_index = 0;
  mf_cuda_object* context = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (bytes == (size_t)0) {
    return CUDA_SUCCESS;
  }
  if ((direction == MF_CUDA_COPY_H2D && fill_mode == UINT32_C(0) &&
       source_host == (const void*)0) ||
      (direction == MF_CUDA_COPY_D2H && destination_host == (void*)0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_queue_lock(UINT32_C(0));
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_copy_impl_core_locked(context_index, context, direction, destination_device,
                                           destination_host, source_device, source_host, bytes,
                                           stream, asynchronous, per_thread_default, fill_mode,
                                           fill_byte);
  }
  mf_cuda_queue_unlock();
  return result;
}

static CUresult mf_cuda_copy(uint32_t direction, CUdeviceptr destination_device,
                             void* destination_host, CUdeviceptr source_device,
                             const void* source_host, size_t bytes, CUstream stream,
                             uint32_t asynchronous, uint32_t per_thread_default) {
  return mf_cuda_copy_impl(direction, destination_device, destination_host, source_device,
                           source_host, bytes, stream, asynchronous, per_thread_default,
                           UINT32_C(0), UINT8_C(0));
}

CUresult cuMemcpyHtoD_v2(CUdeviceptr destination, const void* source, size_t bytes) {
  return mf_cuda_copy(MF_CUDA_COPY_H2D, destination, (void*)0, (CUdeviceptr)0, source, bytes,
                      (CUstream)0, UINT32_C(0), UINT32_C(0));
}

CUresult cuMemcpyHtoD(CUdeviceptr_v1 destination, const void* source, unsigned int bytes) {
  return cuMemcpyHtoD_v2((CUdeviceptr)destination, source, (size_t)bytes);
}

CUresult cuMemcpyHtoD_v2_ptds(CUdeviceptr destination, const void* source, size_t bytes) {
  return mf_cuda_copy(MF_CUDA_COPY_H2D, destination, (void*)0, (CUdeviceptr)0, source, bytes,
                      (CUstream)0, UINT32_C(0), UINT32_C(1));
}

CUresult cuMemcpyDtoH_v2(void* destination, CUdeviceptr source, size_t bytes) {
  return mf_cuda_copy(MF_CUDA_COPY_D2H, (CUdeviceptr)0, destination, source, (const void*)0, bytes,
                      (CUstream)0, UINT32_C(0), UINT32_C(0));
}

CUresult cuMemcpyDtoH(void* destination, CUdeviceptr_v1 source, unsigned int bytes) {
  return cuMemcpyDtoH_v2(destination, (CUdeviceptr)source, (size_t)bytes);
}

CUresult cuMemcpyDtoH_v2_ptds(void* destination, CUdeviceptr source, size_t bytes) {
  return mf_cuda_copy(MF_CUDA_COPY_D2H, (CUdeviceptr)0, destination, source, (const void*)0, bytes,
                      (CUstream)0, UINT32_C(0), UINT32_C(1));
}

CUresult cuMemcpyDtoD_v2(CUdeviceptr destination, CUdeviceptr source, size_t bytes) {
  return mf_cuda_copy(MF_CUDA_COPY_D2D, destination, (void*)0, source, (const void*)0, bytes,
                      (CUstream)0, UINT32_C(0), UINT32_C(0));
}

CUresult cuMemcpyDtoD(CUdeviceptr_v1 destination, CUdeviceptr_v1 source, unsigned int bytes) {
  return cuMemcpyDtoD_v2((CUdeviceptr)destination, (CUdeviceptr)source, (size_t)bytes);
}

CUresult cuMemcpyDtoD_v2_ptds(CUdeviceptr destination, CUdeviceptr source, size_t bytes) {
  return mf_cuda_copy(MF_CUDA_COPY_D2D, destination, (void*)0, source, (const void*)0, bytes,
                      (CUstream)0, UINT32_C(0), UINT32_C(1));
}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr destination, const void* source, size_t bytes,
                              CUstream stream) {
  return mf_cuda_copy(MF_CUDA_COPY_H2D, destination, (void*)0, (CUdeviceptr)0, source, bytes,
                      stream, UINT32_C(1), UINT32_C(0));
}

CUresult cuMemcpyHtoDAsync(CUdeviceptr_v1 destination, const void* source, unsigned int bytes,
                           CUstream stream) {
  return cuMemcpyHtoDAsync_v2((CUdeviceptr)destination, source, (size_t)bytes, stream);
}

CUresult cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr destination, const void* source, size_t bytes,
                                   CUstream stream) {
  return mf_cuda_copy(MF_CUDA_COPY_H2D, destination, (void*)0, (CUdeviceptr)0, source, bytes,
                      stream, UINT32_C(1), UINT32_C(1));
}

CUresult cuMemcpyDtoHAsync_v2(void* destination, CUdeviceptr source, size_t bytes,
                              CUstream stream) {
  return mf_cuda_copy(MF_CUDA_COPY_D2H, (CUdeviceptr)0, destination, source, (const void*)0, bytes,
                      stream, UINT32_C(1), UINT32_C(0));
}

CUresult cuMemcpyDtoHAsync(void* destination, CUdeviceptr_v1 source, unsigned int bytes,
                           CUstream stream) {
  return cuMemcpyDtoHAsync_v2(destination, (CUdeviceptr)source, (size_t)bytes, stream);
}

CUresult cuMemcpyDtoHAsync_v2_ptsz(void* destination, CUdeviceptr source, size_t bytes,
                                   CUstream stream) {
  return mf_cuda_copy(MF_CUDA_COPY_D2H, (CUdeviceptr)0, destination, source, (const void*)0, bytes,
                      stream, UINT32_C(1), UINT32_C(1));
}

CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr destination, CUdeviceptr source, size_t bytes,
                              CUstream stream) {
  return mf_cuda_copy(MF_CUDA_COPY_D2D, destination, (void*)0, source, (const void*)0, bytes,
                      stream, UINT32_C(1), UINT32_C(0));
}

CUresult cuMemcpyDtoDAsync(CUdeviceptr_v1 destination, CUdeviceptr_v1 source, unsigned int bytes,
                           CUstream stream) {
  return cuMemcpyDtoDAsync_v2((CUdeviceptr)destination, (CUdeviceptr)source, (size_t)bytes, stream);
}

CUresult cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr destination, CUdeviceptr source, size_t bytes,
                                   CUstream stream) {
  return mf_cuda_copy(MF_CUDA_COPY_D2D, destination, (void*)0, source, (const void*)0, bytes,
                      stream, UINT32_C(1), UINT32_C(1));
}

static CUresult mf_cuda_memset_d8(CUdeviceptr dst_device, unsigned char value, size_t count,
                                  CUstream stream, uint32_t asynchronous) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  mf_cuda_object* memory = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;
  unsigned char stack_buf[4096];
  unsigned char* fill_buf = stack_buf;
  size_t chunk_cap = sizeof(stack_buf);
  size_t done = (size_t)0;

  if (dst_device == (CUdeviceptr)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_queue_lock(UINT32_C(0));
  if (result != CUDA_SUCCESS) {
    mf_cuda_lock();
    result = mf_cuda_require_locked();
    if (result == CUDA_SUCCESS) {
      result = mf_cuda_current_locked(&context_index, &context);
    }
    mf_cuda_unlock();
    return result;
  }
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS && stream_record != (mf_cuda_object*)0 &&
      mf_cuda_graph_stream_is_capturing((uint32_t)(stream_record - mf_cuda_global.streams),
                                        stream_record->generation) != 0) {
    result = CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_memory_locked(dst_device, count, &memory, &offset);
  }
  int can_stage_fill = 0;
  if (result == CUDA_SUCCESS && !mf_cuda_memory_accessible_in_context(memory, context_index)) {
    result = CUDA_ERROR_INVALID_CONTEXT;
  }
  if (result == CUDA_SUCCESS && count > (size_t)0) {
    mf_cuda_norm_rstd_invalidate_range((uint64_t)dst_device, (uint64_t)count);
  }
  if (result == CUDA_SUCCESS && mf_cuda_adam_ph_has_any() != 0) {
    result = mf_cuda_adam_ph_sync_copy_locked(context_index, context, MF_CUDA_COPY_H2D,
                                              (uint64_t)dst_device, UINT64_C(0),
                                              (uint64_t)count);
  }
  if (result == CUDA_SUCCESS && count > (size_t)0) {
    const int has_host_ptr = (memory->host_ptr != (void*)0) ? 1 : 0;
    const int has_memfd_stage =
        (mf_cuda_global.cdev_active == UINT32_C(0) &&
         mf_cuda_global.transport.control == (void*)0 &&
         mf_cuda_global.session.socket_fd >= 0 &&
         (offset == UINT64_C(0) ||
          (mf_cuda_global.transport.negotiated_capabilities & MF_CLIENT_CAP_COPY_REGION_V1) !=
              UINT64_C(0)))
            ? 1
            : 0;
    const int has_direct_stage =
        (mf_cuda_global.cdev_active == UINT32_C(0) &&
         mf_cuda_global.direct_host_copy_ready != UINT32_C(0) &&
         (mf_cuda_global.transport.negotiated_capabilities & MF_CLIENT_CAP_DIRECT_HOST_COPY_V1) !=
             UINT64_C(0))
            ? 1
            : 0;
    can_stage_fill = (has_host_ptr != 0 || has_memfd_stage != 0 || has_direct_stage != 0) ? 1 : 0;
  }
  mf_cuda_queue_unlock();
  if (result != CUDA_SUCCESS || count == (size_t)0) {
    return result;
  }
  if (can_stage_fill != 0) {
    const size_t max_stage = (size_t)MF_CUDA_H2D_STAGE_MAX_BYTES;
    while (done < count && result == CUDA_SUCCESS) {
      const size_t rem = count - done;
      const size_t step = rem < max_stage ? rem : max_stage;
      result = mf_cuda_copy_impl(MF_CUDA_COPY_H2D, dst_device + (CUdeviceptr)done, (void*)0,
                                 (CUdeviceptr)0, (const void*)0, step, stream, asynchronous,
                                 UINT32_C(0), UINT32_C(1), value);
      if (result == CUDA_SUCCESS) {
        done += step;
      }
    }
    if (result != CUDA_ERROR_NOT_SUPPORTED) {
      return result;
    }
    result = CUDA_SUCCESS;
  }
  if (count - done > sizeof(stack_buf)) {
    const size_t wanted = (count - done) < (size_t)262144 ? (count - done) : (size_t)262144;
    unsigned char* heap_buf = (unsigned char*)malloc(wanted);
    if (heap_buf != (unsigned char*)0) {
      fill_buf = heap_buf;
      chunk_cap = wanted;
    }
  }
  (void)memset(fill_buf, (int)value, (count - done) < chunk_cap ? (count - done) : chunk_cap);
  while (done < count && result == CUDA_SUCCESS) {
    const size_t rem = count - done;
    const size_t step = rem < chunk_cap ? rem : chunk_cap;
    result = mf_cuda_copy(MF_CUDA_COPY_H2D, dst_device + (CUdeviceptr)done, (void*)0,
                          (CUdeviceptr)0, fill_buf, step, stream, asynchronous, UINT32_C(0));
    done += step;
  }
  if (fill_buf != stack_buf) {
    free(fill_buf);
  }
  return result;
}

CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
  return mf_cuda_memset_d8(dstDevice, uc, N, (CUstream)0, UINT32_C(0));
}

CUresult cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) {
  return mf_cuda_memset_d8(dstDevice, uc, N, hStream, UINT32_C(1));
}

CUresult cuMemAllocPitch(CUdeviceptr* dptr, size_t* pPitch, size_t WidthInBytes, size_t Height,
                         unsigned int ElementSizeBytes) {
  size_t pitch = (size_t)0;
  size_t total_bytes = (size_t)0;
  CUresult result = CUDA_SUCCESS;

  if (dptr == (CUdeviceptr*)0 || pPitch == (size_t*)0 || WidthInBytes == (size_t)0 ||
      Height == (size_t)0 ||
      (ElementSizeBytes != UINT32_C(4) && ElementSizeBytes != UINT32_C(8) &&
       ElementSizeBytes != UINT32_C(16))) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (WidthInBytes > SIZE_MAX - (size_t)255) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  pitch = (WidthInBytes + (size_t)255) & ~(size_t)255;
  if (pitch > SIZE_MAX / Height) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  total_bytes = pitch * Height;
  result = cuMemAlloc_v2(dptr, total_bytes);
  if (result == CUDA_SUCCESS) {
    *pPitch = pitch;
  }
  return result;
}

static CUresult mf_cuda_memset_d2d8(CUdeviceptr dst_device, size_t dst_pitch, unsigned char value,
                                    size_t width, size_t height, CUstream stream,
                                    uint32_t asynchronous) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  mf_cuda_object* memory = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);
  size_t span_bytes = (size_t)0;
  CUresult result = CUDA_SUCCESS;

  if (dst_device == (CUdeviceptr)0 || (height > (size_t)1 && dst_pitch < width)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (width > (size_t)0 && height > (size_t)0) {
    if (height > (size_t)1 &&
        (dst_pitch > (SIZE_MAX - width) / (height - (size_t)1))) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    span_bytes = (height - (size_t)1) * dst_pitch + width;
  }
  mf_cuda_lock();
  mf_cuda_invalidate_launch_hints_locked();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS && stream_record != (mf_cuda_object*)0 &&
      mf_cuda_graph_stream_is_capturing((uint32_t)(stream_record - mf_cuda_global.streams),
                                        stream_record->generation) != 0) {
    result = CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_memory_locked(dst_device, span_bytes, &memory, &offset);
  }
  if (result == CUDA_SUCCESS && !mf_cuda_memory_accessible_in_context(memory, context_index)) {
    result = CUDA_ERROR_INVALID_CONTEXT;
  }
  mf_cuda_unlock();
  if (result != CUDA_SUCCESS || width == (size_t)0 || height == (size_t)0) {
    return result;
  }
  if (height == (size_t)1 || dst_pitch == width) {
    return mf_cuda_memset_d8(dst_device, value, width * height, stream, asynchronous);
  }
  for (size_t row = (size_t)0; row < height && result == CUDA_SUCCESS; ++row) {
    result = mf_cuda_memset_d8(dst_device + (CUdeviceptr)(row * dst_pitch), value, width, stream,
                               asynchronous);
  }
  return result;
}

CUresult cuMemsetD2D8(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width,
                      size_t Height) {
  return mf_cuda_memset_d2d8(dstDevice, dstPitch, uc, Width, Height, (CUstream)0, UINT32_C(0));
}

CUresult cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width,
                           size_t Height, CUstream hStream) {
  return mf_cuda_memset_d2d8(dstDevice, dstPitch, uc, Width, Height, hStream, UINT32_C(1));
}

static CUresult mf_cuda_resolve_2d_endpoint_locked(CUmemorytype mem_type, const void* host_ptr,
                                                   CUdeviceptr dev_ptr, uint32_t context_index,
                                                   uint32_t* out_is_device,
                                                   CUdeviceptr* out_dev_base,
                                                   const unsigned char** out_host_base) {
  if (mem_type == CU_MEMORYTYPE_HOST) {
    if (host_ptr == (const void*)0) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    *out_is_device = UINT32_C(0);
    *out_dev_base = (CUdeviceptr)0;
    *out_host_base = (const unsigned char*)host_ptr;
    return CUDA_SUCCESS;
  }
  if (mem_type == CU_MEMORYTYPE_DEVICE) {
    if (dev_ptr == (CUdeviceptr)0) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    *out_is_device = UINT32_C(1);
    *out_dev_base = dev_ptr;
    *out_host_base = (const unsigned char*)0;
    return CUDA_SUCCESS;
  }
  if (mem_type == CU_MEMORYTYPE_UNIFIED) {
    mf_cuda_object* mem = (mf_cuda_object*)0;
    uint64_t off = UINT64_C(0);
    if (dev_ptr == (CUdeviceptr)0) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    if (mf_cuda_memory_locked(dev_ptr, (size_t)0, &mem, &off) == CUDA_SUCCESS &&
        mem != (mf_cuda_object*)0) {
      if ((mem->flags & (MF_CUDA_MEMORY_FLAG_HOST_PINNED | MF_CUDA_MEMORY_FLAG_HOST_REGISTERED)) !=
          UINT32_C(0)) {
        *out_is_device = UINT32_C(0);
        *out_dev_base = (CUdeviceptr)0;
        *out_host_base = (const unsigned char*)mem->host_ptr + off;
      } else {
        if (!mf_cuda_memory_accessible_in_context(mem, context_index)) {
          return CUDA_ERROR_INVALID_CONTEXT;
        }
        *out_is_device = UINT32_C(1);
        *out_dev_base = dev_ptr;
        *out_host_base = (const unsigned char*)0;
      }
    } else {
      *out_is_device = UINT32_C(0);
      *out_dev_base = (CUdeviceptr)0;
      *out_host_base = (const unsigned char*)(uintptr_t)dev_ptr;
    }
    return CUDA_SUCCESS;
  }
  if (mem_type == CU_MEMORYTYPE_ARRAY) {
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  return CUDA_ERROR_INVALID_VALUE;
}

static CUresult mf_cuda_memcpy_2d(const CUDA_MEMCPY2D* pCopy, CUstream stream,
                                  uint32_t asynchronous) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  uint32_t src_is_dev = UINT32_C(0);
  uint32_t dst_is_dev = UINT32_C(0);
  CUdeviceptr src_dev_base = (CUdeviceptr)0;
  CUdeviceptr dst_dev_base = (CUdeviceptr)0;
  const unsigned char* src_host_base = (const unsigned char*)0;
  const unsigned char* dst_host_base_c = (const unsigned char*)0;
  unsigned char* dst_host_base = (unsigned char*)0;
  size_t width = (size_t)0;
  size_t height = (size_t)0;
  size_t src_pitch = (size_t)0;
  size_t dst_pitch = (size_t)0;
  size_t src_start_off = (size_t)0;
  size_t dst_start_off = (size_t)0;
  size_t src_span = (size_t)0;
  size_t dst_span = (size_t)0;
  CUresult result = CUDA_SUCCESS;

  if (pCopy == (const CUDA_MEMCPY2D*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  width = pCopy->WidthInBytes;
  height = pCopy->Height;
  src_pitch = (height <= (size_t)1 && pCopy->srcPitch == (size_t)0) ? width : pCopy->srcPitch;
  dst_pitch = (height <= (size_t)1 && pCopy->dstPitch == (size_t)0) ? width : pCopy->dstPitch;
  if (width > (size_t)0 && height > (size_t)0) {
    if ((height > (size_t)1 && (src_pitch < width || dst_pitch < width)) ||
        (pCopy->srcY > (size_t)0 && src_pitch > SIZE_MAX / pCopy->srcY) ||
        (pCopy->dstY > (size_t)0 && dst_pitch > SIZE_MAX / pCopy->dstY)) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    const size_t src_y_off = pCopy->srcY * src_pitch;
    const size_t dst_y_off = pCopy->dstY * dst_pitch;
    if (pCopy->srcXInBytes > SIZE_MAX - src_y_off || pCopy->dstXInBytes > SIZE_MAX - dst_y_off) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    src_start_off = src_y_off + pCopy->srcXInBytes;
    dst_start_off = dst_y_off + pCopy->dstXInBytes;
    if ((height > (size_t)1 && src_pitch > (SIZE_MAX - width) / (height - (size_t)1)) ||
        (height > (size_t)1 && dst_pitch > (SIZE_MAX - width) / (height - (size_t)1))) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    src_span = (height - (size_t)1) * src_pitch + width;
    dst_span = (height - (size_t)1) * dst_pitch + width;
  }

  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_resolve_2d_endpoint_locked(pCopy->srcMemoryType, pCopy->srcHost,
                                                pCopy->srcDevice, context_index, &src_is_dev,
                                                &src_dev_base, &src_host_base);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_resolve_2d_endpoint_locked(pCopy->dstMemoryType, pCopy->dstHost,
                                                pCopy->dstDevice, context_index, &dst_is_dev,
                                                &dst_dev_base, &dst_host_base_c);
  }
  if (result == CUDA_SUCCESS && width > (size_t)0 && height > (size_t)0) {
    mf_cuda_object* mem = (mf_cuda_object*)0;
    uint64_t off = UINT64_C(0);
    if (src_is_dev != UINT32_C(0)) {
      result = mf_cuda_memory_locked(src_dev_base + (CUdeviceptr)src_start_off, src_span, &mem,
                                     &off);
      if (result == CUDA_SUCCESS && !mf_cuda_memory_accessible_in_context(mem, context_index)) {
        result = CUDA_ERROR_INVALID_CONTEXT;
      }
    }
    if (result == CUDA_SUCCESS && dst_is_dev != UINT32_C(0)) {
      result = mf_cuda_memory_locked(dst_dev_base + (CUdeviceptr)dst_start_off, dst_span, &mem,
                                     &off);
      if (result == CUDA_SUCCESS && !mf_cuda_memory_accessible_in_context(mem, context_index)) {
        result = CUDA_ERROR_INVALID_CONTEXT;
      }
    }
  }
  mf_cuda_unlock();
  if (result != CUDA_SUCCESS || width == (size_t)0 || height == (size_t)0) {
    return result;
  }

  dst_host_base = (unsigned char*)(uintptr_t)dst_host_base_c;
  const int contiguous =
      (height == (size_t)1 || (src_pitch == width && dst_pitch == width)) ? 1 : 0;
  if (src_is_dev == UINT32_C(0) && dst_is_dev == UINT32_C(0)) {
    if (contiguous) {
      (void)memmove(dst_host_base + dst_start_off, src_host_base + src_start_off, width * height);
    } else {
      for (size_t row = (size_t)0; row < height; ++row) {
        (void)memmove(dst_host_base + dst_start_off + row * dst_pitch,
                      src_host_base + src_start_off + row * src_pitch, width);
      }
    }
    return CUDA_SUCCESS;
  }

  const uint32_t dir = (src_is_dev == UINT32_C(0))
                           ? MF_CUDA_COPY_H2D
                           : ((dst_is_dev == UINT32_C(0)) ? MF_CUDA_COPY_D2H : MF_CUDA_COPY_D2D);
  if (contiguous) {
    return mf_cuda_copy(dir, dst_is_dev ? (dst_dev_base + (CUdeviceptr)dst_start_off) : 0,
                        dst_is_dev ? (void*)0 : (void*)(dst_host_base + dst_start_off),
                        src_is_dev ? (src_dev_base + (CUdeviceptr)src_start_off) : 0,
                        src_is_dev ? (const void*)0 : (const void*)(src_host_base + src_start_off),
                        width * height, stream, asynchronous, UINT32_C(0));
  }
  for (size_t row = (size_t)0; row < height && result == CUDA_SUCCESS; ++row) {
    const size_t s_off = src_start_off + row * src_pitch;
    const size_t d_off = dst_start_off + row * dst_pitch;
    result = mf_cuda_copy(dir, dst_is_dev ? (dst_dev_base + (CUdeviceptr)d_off) : 0,
                          dst_is_dev ? (void*)0 : (void*)(dst_host_base + d_off),
                          src_is_dev ? (src_dev_base + (CUdeviceptr)s_off) : 0,
                          src_is_dev ? (const void*)0 : (const void*)(src_host_base + s_off),
                          width, stream, asynchronous, UINT32_C(0));
  }
  return result;
}

CUresult cuMemcpy2D(const CUDA_MEMCPY2D* pCopy) {
  return mf_cuda_memcpy_2d(pCopy, (CUstream)0, UINT32_C(0));
}

CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D* pCopy, CUstream hStream) {
  return mf_cuda_memcpy_2d(pCopy, hStream, UINT32_C(1));
}

CUresult cuStreamAttachMemAsync(CUstream hStream, CUdeviceptr dptr, size_t length,
                                unsigned int flags) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  mf_cuda_object* memory = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;

  if (dptr == (CUdeviceptr)0 ||
      (flags != UINT32_C(1) /* CU_MEM_ATTACH_GLOBAL */ &&
       flags != UINT32_C(2) /* CU_MEM_ATTACH_HOST */ &&
       flags != UINT32_C(4) /* CU_MEM_ATTACH_SINGLE */)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (flags == UINT32_C(4) && hStream == (CUstream)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(hStream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_memory_locked(dptr, length, &memory, &offset);
    if (result == CUDA_SUCCESS &&
        (memory == (mf_cuda_object*)0 || offset >= memory->size ||
         (memory->flags & MF_CUDA_MEMORY_FLAG_MANAGED) == UINT32_C(0))) {
      result = CUDA_ERROR_INVALID_VALUE;
    }
  }
  if (result == CUDA_SUCCESS && !mf_cuda_memory_accessible_in_context(memory, context_index)) {
    result = CUDA_ERROR_INVALID_CONTEXT;
  }
  if (result == CUDA_SUCCESS) {
    /* Coherent UMA: update attachment visibility bits without host/device page migration. */
    memory->flags = (memory->flags & ~UINT32_C(0x7)) | (flags & UINT32_C(0x7));
  }
  mf_cuda_unlock();
  return result;
}

static CUresult mf_cuda_memcpy_unified(CUdeviceptr dst, CUdeviceptr src, size_t byte_count,
                                       CUstream stream, uint32_t asynchronous,
                                       uint32_t per_thread_default) {
  uint32_t context_index = UINT32_C(0);
  uint32_t stream_index = MF_CUDA_INDEX_NONE;
  uint32_t stream_generation = UINT32_C(0);
  uint64_t stream_last_request = UINT64_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  mf_cuda_object* dst_mem = (mf_cuda_object*)0;
  mf_cuda_object* src_mem = (mf_cuda_object*)0;
  uint64_t dst_off = UINT64_C(0);
  uint64_t src_off = UINT64_C(0);
  int dst_is_device = 0;
  int src_is_device = 0;
  CUresult result = CUDA_SUCCESS;

  if (byte_count == (size_t)0) {
    return CUDA_SUCCESS;
  }
  if (dst == (CUdeviceptr)0 || src == (CUdeviceptr)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_queue_lock(UINT32_C(0));
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_scope_locked(context_index, context, stream_record, per_thread_default,
                                         &stream_index, &stream_generation, &stream_last_request);
  }
  if (result == CUDA_SUCCESS) {
    if (mf_cuda_memory_locked(dst, (size_t)0, &dst_mem, &dst_off) == CUDA_SUCCESS &&
        dst_mem != (mf_cuda_object*)0 && dst_off < dst_mem->size &&
        (dst_mem->flags &
         (MF_CUDA_MEMORY_FLAG_HOST_PINNED | MF_CUDA_MEMORY_FLAG_HOST_REGISTERED)) == UINT32_C(0)) {
      dst_is_device = 1;
    }
    if (mf_cuda_memory_locked(src, (size_t)0, &src_mem, &src_off) == CUDA_SUCCESS &&
        src_mem != (mf_cuda_object*)0 && src_off < src_mem->size &&
        (src_mem->flags &
         (MF_CUDA_MEMORY_FLAG_HOST_PINNED | MF_CUDA_MEMORY_FLAG_HOST_REGISTERED)) == UINT32_C(0)) {
      src_is_device = 1;
    }
    if (dst_is_device == 0 && src_is_device == 0) {
      if (stream_last_request != UINT64_C(0)) {
        result = mf_cuda_drain_through_locked(stream_last_request);
      }
      if (result == CUDA_SUCCESS) {
        (void)memmove((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, byte_count);
      }
      mf_cuda_queue_unlock();
      return result;
    }
  }
  mf_cuda_queue_unlock();
  if (result != CUDA_SUCCESS) {
    return result;
  }
  if (dst_is_device != 0 && src_is_device != 0) {
    return mf_cuda_copy(MF_CUDA_COPY_D2D, dst, (void*)0, src, (const void*)0, byte_count, stream,
                        asynchronous, per_thread_default);
  }
  if (dst_is_device != 0) {
    return mf_cuda_copy(MF_CUDA_COPY_H2D, dst, (void*)0, (CUdeviceptr)0,
                        (const void*)(uintptr_t)src, byte_count, stream, asynchronous,
                        per_thread_default);
  }
  return mf_cuda_copy(MF_CUDA_COPY_D2H, (CUdeviceptr)0, (void*)(uintptr_t)dst, src, (const void*)0,
                      byte_count, stream, asynchronous, per_thread_default);
}

CUresult mf_cuda_memcpy(CUdeviceptr dst, CUdeviceptr src, size_t byte_count) {
  return mf_cuda_memcpy_unified(dst, src, byte_count, (CUstream)0, UINT32_C(0), UINT32_C(0));
}

CUresult mf_cuda_memcpy_ptds(CUdeviceptr dst, CUdeviceptr src, size_t byte_count) {
  return mf_cuda_memcpy_unified(dst, src, byte_count, (CUstream)0, UINT32_C(0), UINT32_C(1));
}

CUresult mf_cuda_memcpy_async(CUdeviceptr dst, CUdeviceptr src, size_t byte_count,
                              CUstream stream) {
  return mf_cuda_memcpy_unified(dst, src, byte_count, stream, UINT32_C(1), UINT32_C(0));
}

CUresult mf_cuda_memcpy_async_ptsz(CUdeviceptr dst, CUdeviceptr src, size_t byte_count,
                                   CUstream stream) {
  return mf_cuda_memcpy_unified(dst, src, byte_count, stream, UINT32_C(1), UINT32_C(1));
}

CUresult mf_cuda_mem_advise(CUdeviceptr dev_ptr, size_t count, int advice, CUdevice device) {
  uint32_t context_index = UINT32_C(0);
  uint32_t registry_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* memory = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;

  if (dev_ptr == (CUdeviceptr)0 || count == (size_t)0 || advice < 1 || advice > 6) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS && advice >= 3 && device != (CUdevice)-1) {
    result = mf_cuda_registry_index_locked(device, &registry_index);
    if (result != CUDA_SUCCESS) {
      result = CUDA_ERROR_INVALID_DEVICE;
    }
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_memory_locked(dev_ptr, count, &memory, &offset);
  }
  if (result == CUDA_SUCCESS && !mf_cuda_memory_accessible_in_context(memory, context_index)) {
    result = CUDA_ERROR_INVALID_CONTEXT;
  }
  if (result == CUDA_SUCCESS) {
    switch (advice) {
    case 1: /* CU_MEM_ADVISE_SET_READ_MOSTLY */
      memory->flags |= MF_CUDA_MEMORY_FLAG_READ_MOSTLY;
      break;
    case 2: /* CU_MEM_ADVISE_UNSET_READ_MOSTLY */
      memory->flags &= ~MF_CUDA_MEMORY_FLAG_READ_MOSTLY;
      break;
    case 3: /* CU_MEM_ADVISE_SET_PREFERRED_LOCATION */
      memory->flags |= MF_CUDA_MEMORY_FLAG_PREFERRED_LOCATION;
      break;
    case 4: /* CU_MEM_ADVISE_UNSET_PREFERRED_LOCATION */
      memory->flags &= ~MF_CUDA_MEMORY_FLAG_PREFERRED_LOCATION;
      break;
    case 5: /* CU_MEM_ADVISE_SET_ACCESSED_BY */
      memory->flags |= MF_CUDA_MEMORY_FLAG_ACCESSED_BY;
      break;
    case 6: /* CU_MEM_ADVISE_UNSET_ACCESSED_BY */
      memory->flags &= ~MF_CUDA_MEMORY_FLAG_ACCESSED_BY;
      break;
    default:
      result = CUDA_ERROR_INVALID_VALUE;
      break;
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult mf_cuda_mem_prefetch_async(CUdeviceptr dev_ptr, size_t count, CUdevice dst_device,
                                    CUstream stream) {
  uint32_t context_index = UINT32_C(0);
  uint32_t registry_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  mf_cuda_object* memory = (mf_cuda_object*)0;
  uint64_t offset = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;

  if (dev_ptr == (CUdeviceptr)0 || count == (size_t)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS && dst_device != (CUdevice)-1) {
    result = mf_cuda_registry_index_locked(dst_device, &registry_index);
    if (result != CUDA_SUCCESS) {
      result = CUDA_ERROR_INVALID_DEVICE;
    }
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_memory_locked(dev_ptr, count, &memory, &offset);
  }
  if (result == CUDA_SUCCESS && !mf_cuda_memory_accessible_in_context(memory, context_index)) {
    result = CUDA_ERROR_INVALID_CONTEXT;
  }
  mf_cuda_unlock();
  return result;
}

CUresult mf_cuda_mem_alloc_async(CUdeviceptr* dptr, size_t bytesize, CUstream stream) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;

  if (dptr == (CUdeviceptr*)0 || bytesize == (size_t)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  mf_cuda_unlock();
  if (result != CUDA_SUCCESS) {
    return result;
  }
  return cuMemAlloc_v2(dptr, bytesize);
}

CUresult mf_cuda_mem_free_async(CUdeviceptr dptr, CUstream stream) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;

  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  mf_cuda_unlock();
  if (result != CUDA_SUCCESS || dptr == (CUdeviceptr)0) {
    return result;
  }
  return cuMemFree_v2(dptr);
}

CUresult mf_cuda_copy_replay(uint32_t direction, CUdeviceptr destination_device,
                             void* destination_host, CUdeviceptr source_device,
                             const void* source_host, size_t bytes, CUstream stream,
                             uint32_t per_thread_default) {
  return mf_cuda_copy(direction, destination_device, destination_host, source_device, source_host,
                      bytes, stream, UINT32_C(1), per_thread_default);
}

CUresult cuStreamCreate(CUstream* stream, unsigned int flags) {
  uint32_t context_index = 0;
  uint32_t stream_index = 0;
  mf_cuda_object* context = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (stream == (CUstream*)0 || (flags & ~(unsigned int)CU_STREAM_NON_BLOCKING) != UINT32_C(0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  stream_index = mf_cuda_free_slot(mf_cuda_global.streams);
  if (result == CUDA_SUCCESS && stream_index == MF_CUDA_OBJECT_CAPACITY) {
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_activate_locked(&mf_cuda_global.streams[stream_index], MF_CUDA_OBJECT_STREAM,
                                     context->device_index, context_index);
  }
  if (result == CUDA_SUCCESS) {
    mf_cuda_object* record = &mf_cuda_global.streams[stream_index];
    record->remote_id = mf_cuda_global.transport.submission_queue_id;
    record->remote_generation = mf_cuda_global.transport.submission_queue_generation;
    record->flags = flags;
    *stream =
        (CUstream)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_STREAM, stream_index, record->generation);
  }
  mf_cuda_unlock();
  return result;
}

CUresult mf_cuda_stream_create_with_priority(CUstream* stream, unsigned int flags, int priority) {
  (void)priority;
  return cuStreamCreate(stream, flags);
}

CUresult mf_cuda_stream_get_priority(CUstream stream, int* priority) {
  uint32_t context_index = 0;
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (priority == (int*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    *priority = 0;
  }
  mf_cuda_unlock();
  return result;
}

static CUresult mf_cuda_stream_query(CUstream stream, uint32_t per_thread_default) {
  uint32_t context_index = 0;
  uint32_t stream_index = MF_CUDA_INDEX_NONE;
  uint32_t stream_generation = UINT32_C(0);
  uint64_t target_request = UINT64_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  CUresult result = mf_cuda_queue_lock(UINT32_C(0));
  if (result != CUDA_SUCCESS) {
    mf_cuda_lock();
    result = mf_cuda_require_locked();
    if (result == CUDA_SUCCESS) {
      result = mf_cuda_current_locked(&context_index, &context);
    }
    mf_cuda_unlock();
    return result;
  }
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_scope_locked(context_index, context, stream_record, per_thread_default,
                                         &stream_index, &stream_generation, &target_request);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_poll_locked();
    if (result == CUDA_SUCCESS &&
        mf_cuda_has_pending_stream_locked(context_index, context->generation, stream_index,
                                          stream_generation) != 0) {
      result = CUDA_ERROR_NOT_READY;
    }
    if (result == CUDA_SUCCESS) {
      result = mf_cuda_take_async_error_locked(context_index, context->generation, UINT32_C(1),
                                               stream_index, stream_generation, target_request);
    }
  }
  mf_cuda_queue_unlock();
  return result;
}

CUresult cuStreamQuery(CUstream stream) { return mf_cuda_stream_query(stream, UINT32_C(0)); }

CUresult cuStreamQuery_ptsz(CUstream stream) { return mf_cuda_stream_query(stream, UINT32_C(1)); }

static CUresult mf_cuda_stream_synchronize(CUstream stream, uint32_t per_thread_default) {
  uint32_t context_index = 0;
  uint32_t stream_index = MF_CUDA_INDEX_NONE;
  uint32_t stream_generation = UINT32_C(0);
  uint64_t target_request = UINT64_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  CUresult result = mf_cuda_queue_lock(UINT32_C(0));
  if (result != CUDA_SUCCESS) {
    mf_cuda_lock();
    result = mf_cuda_require_locked();
    if (result == CUDA_SUCCESS) {
      result = mf_cuda_current_locked(&context_index, &context);
    }
    mf_cuda_unlock();
    return result;
  }
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    if (stream_record != (mf_cuda_object*)0 &&
        mf_cuda_graph_stream_is_capturing((uint32_t)(stream_record - mf_cuda_global.streams),
                                          stream_record->generation) != 0) {
      result = CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    }
  }
  if (result == CUDA_SUCCESS && mf_cuda_adam_ph_has_pending() != 0) {
    result = mf_cuda_adam_ph_flush_for_sync_locked(context_index, context);
  }
  if (result == CUDA_SUCCESS) {
    /* Capture target_request after flushing pending deferred launches so the drain and
       async-error check include flushed work on this stream without draining other streams. */
    result = mf_cuda_stream_scope_locked(context_index, context, stream_record, per_thread_default,
                                         &stream_index, &stream_generation, &target_request);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_drain_through_locked(target_request);
    if (result == CUDA_SUCCESS) {
      result = mf_cuda_take_async_error_locked(context_index, context->generation, UINT32_C(1),
                                               stream_index, stream_generation, target_request);
    }
  }
  mf_cuda_queue_unlock();
  return result;
}

CUresult cuStreamSynchronize(CUstream stream) {
  return mf_cuda_stream_synchronize(stream, UINT32_C(0));
}

CUresult cuStreamSynchronize_ptsz(CUstream stream) {
  return mf_cuda_stream_synchronize(stream, UINT32_C(1));
}

CUresult cuStreamDestroy_v2(CUstream stream) {
  uint32_t context_index = 0;
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (stream == (CUstream)0) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    const uint32_t stream_index = (uint32_t)(stream_record - mf_cuda_global.streams);
    mf_cuda_graph_clear_stream_capture(stream_index, stream_record->generation);
    result = mf_cuda_clear_async_errors_locked(context_index, context->generation, UINT32_C(1),
                                               stream_index, stream_record->generation,
                                               stream_record->last_request);
    stream_record->active = UINT32_C(0);
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuStreamDestroy(CUstream stream) { return cuStreamDestroy_v2(stream); }

CUresult cuEventCreate(CUevent* event, unsigned int flags) {
  const unsigned int valid_flags =
      CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING | CU_EVENT_INTERPROCESS;
  uint32_t context_index = 0;
  uint32_t event_index = 0;
  mf_cuda_object* context = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (event == (CUevent*)0 || (flags & ~valid_flags) != UINT32_C(0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  event_index = mf_cuda_free_slot(mf_cuda_global.events);
  if (result == CUDA_SUCCESS && event_index == MF_CUDA_OBJECT_CAPACITY) {
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_activate_locked(&mf_cuda_global.events[event_index], MF_CUDA_OBJECT_EVENT,
                                     context->device_index, context_index);
  }
  if (result == CUDA_SUCCESS) {
    mf_cuda_object* record = &mf_cuda_global.events[event_index];
    record->remote_id = mf_cuda_global.transport.runtime_event_id;
    record->remote_generation = mf_cuda_global.transport.runtime_event_generation;
    record->flags = flags;
    record->aux = UINT32_C(0);
    record->size = UINT64_C(0);
    *event = (CUevent)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_EVENT, event_index, record->generation);
  }
  mf_cuda_unlock();
  return result;
}

static CUresult mf_cuda_event_record(CUevent event, CUstream stream, uint32_t per_thread_default) {
  uint32_t context_index = 0;
  uint64_t stream_last_request = UINT64_C(0);
  uint64_t timeline = UINT64_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  mf_cuda_object* event_record = (mf_cuda_object*)0;
  mf_cuda_pending pending;
  mf_cuda_command command = {MF_CUDA_COMMAND_EVENT_RECORD, 0, {0, 0, 0, 0}, 0};
  uint64_t request_id = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;
  mf_cuda_pending_initialize(&pending);
  result = mf_cuda_queue_lock(UINT32_C(0));
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_event_locked(event, &event_record);
  }
  if (result == CUDA_SUCCESS && event_record->owner_context != context_index) {
    result = CUDA_ERROR_INVALID_CONTEXT;
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_scope_locked(context_index, context, stream_record, per_thread_default,
                                         &pending.stream_index, &pending.stream_generation,
                                         &stream_last_request);
  }
  if (result == CUDA_SUCCESS && stream_record != (mf_cuda_object*)0) {
    const uint32_t cap_stream_index = (uint32_t)(stream_record - mf_cuda_global.streams);
    uint32_t captured = UINT32_C(0);
    result = mf_cuda_graph_try_record_event_record(cap_stream_index, stream_record->generation,
                                                   event, &captured);
    if (captured != UINT32_C(0)) {
      (void)stream_last_request;
      mf_cuda_queue_unlock();
      return result;
    }
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_next_timeline_locked(&timeline);
  }
  if (result == CUDA_SUCCESS) {
    command.target = event_record->remote_id;
    command.arguments[0] = event_record->remote_generation;
    command.arguments[1] = timeline;
    pending.kind = (uint32_t)MF_CUDA_PENDING_EVENT_RECORD;
    pending.defer_error = UINT32_C(1);
    pending.context_index = context_index;
    pending.context_generation = context->generation;
    pending.event_index = (uint32_t)(event_record - mf_cuda_global.events);
    pending.event_generation = event_record->generation;
    result = mf_cuda_enqueue_locked(&command, &pending, &request_id);
  }
  if (result == CUDA_SUCCESS) {
    event_record->size = timeline;
    event_record->aux = UINT32_C(1);
    event_record->last_request = request_id;
    event_record->record_stream_index = pending.stream_index;
    event_record->record_stream_generation = pending.stream_generation;
    event_record->completion_status = (int32_t)CUDA_ERROR_NOT_READY;
  }
  (void)stream_last_request;
  mf_cuda_queue_unlock();
  return result;
}

CUresult cuEventRecord(CUevent event, CUstream stream) {
  return mf_cuda_event_record(event, stream, UINT32_C(0));
}

CUresult cuEventRecord_ptsz(CUevent event, CUstream stream) {
  return mf_cuda_event_record(event, stream, UINT32_C(1));
}

CUresult mf_cuda_event_record_with_flags(CUevent event, CUstream stream, unsigned int flags) {
  if ((flags & ~1U) != 0U) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return mf_cuda_event_record(event, stream, UINT32_C(0));
}

CUresult mf_cuda_event_record_with_flags_ptsz(CUevent event, CUstream stream, unsigned int flags) {
  if ((flags & ~1U) != 0U) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return mf_cuda_event_record(event, stream, UINT32_C(1));
}

static CUresult mf_cuda_stream_wait_event(CUstream stream, CUevent event, unsigned int flags,
                                          uint32_t per_thread_default) {
  uint32_t context_index = 0;
  uint64_t stream_last_request = UINT64_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  mf_cuda_object* event_record = (mf_cuda_object*)0;
  mf_cuda_pending pending;
  mf_cuda_command command = {MF_CUDA_COMMAND_EVENT_WAIT, 0, {0, 0, 0, 0}, 0};
  uint64_t request_id = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;
  mf_cuda_pending_initialize(&pending);
  if (flags != UINT32_C(0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_queue_lock(UINT32_C(0));
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_event_locked(event, &event_record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_scope_locked(context_index, context, stream_record, per_thread_default,
                                         &pending.stream_index, &pending.stream_generation,
                                         &stream_last_request);
  }
  if (result == CUDA_SUCCESS && stream_record != (mf_cuda_object*)0) {
    const uint32_t cap_stream_index = (uint32_t)(stream_record - mf_cuda_global.streams);
    uint32_t captured = UINT32_C(0);
    result = mf_cuda_graph_try_record_event_wait(cap_stream_index, stream_record->generation, event,
                                                 flags, &captured);
    if (captured != UINT32_C(0)) {
      (void)stream_last_request;
      mf_cuda_queue_unlock();
      return result;
    }
  }
  if (result == CUDA_SUCCESS && event_record->aux != UINT32_C(0)) {
    command.target = event_record->remote_id;
    command.arguments[0] = event_record->remote_generation;
    command.arguments[1] = event_record->size;
    pending.kind = (uint32_t)MF_CUDA_PENDING_EVENT_WAIT;
    pending.defer_error = UINT32_C(1);
    pending.context_index = context_index;
    pending.context_generation = context->generation;
    pending.event_index = (uint32_t)(event_record - mf_cuda_global.events);
    pending.event_generation = event_record->generation;
    result = mf_cuda_enqueue_locked(&command, &pending, &request_id);
  }
  (void)request_id;
  (void)stream_last_request;
  mf_cuda_queue_unlock();
  return result;
}

CUresult cuStreamWaitEvent(CUstream stream, CUevent event, unsigned int flags) {
  return mf_cuda_stream_wait_event(stream, event, flags, UINT32_C(0));
}

CUresult cuStreamWaitEvent_ptsz(CUstream stream, CUevent event, unsigned int flags) {
  return mf_cuda_stream_wait_event(stream, event, flags, UINT32_C(1));
}

CUresult cuEventQuery(CUevent event) {
  mf_cuda_object* record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_event_locked(event, &record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_poll_locked();
  }
  if (result == CUDA_SUCCESS && record->aux == UINT32_C(1)) {
    result = CUDA_ERROR_NOT_READY;
  }
  if (result == CUDA_SUCCESS && record->aux == UINT32_C(2)) {
    result = mf_cuda_take_async_error_locked(
        record->owner_context, mf_cuda_global.contexts[record->owner_context].generation,
        UINT32_C(1), record->record_stream_index, record->record_stream_generation,
        record->last_request);
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuEventSynchronize(CUevent event) {
  mf_cuda_object* record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_event_locked(event, &record);
  }
  if (result == CUDA_SUCCESS && record->aux != UINT32_C(0)) {
    result = mf_cuda_drain_through_locked(record->last_request);
    if (result == CUDA_SUCCESS) {
      result = mf_cuda_take_async_error_locked(
          record->owner_context, mf_cuda_global.contexts[record->owner_context].generation,
          UINT32_C(1), record->record_stream_index, record->record_stream_generation,
          record->last_request);
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuEventDestroy_v2(CUevent event) {
  mf_cuda_object* record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_event_locked(event, &record);
  }
  if (result == CUDA_SUCCESS) {
    if (record->aux != UINT32_C(0) && record->owner_context < MF_CUDA_OBJECT_CAPACITY &&
        mf_cuda_global.contexts[record->owner_context].active != UINT32_C(0)) {
      result = mf_cuda_clear_async_errors_locked(
          record->owner_context, mf_cuda_global.contexts[record->owner_context].generation,
          UINT32_C(1), record->record_stream_index, record->record_stream_generation,
          record->last_request);
    }
    record->active = UINT32_C(0);
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuEventDestroy(CUevent event) { return cuEventDestroy_v2(event); }

CUresult cuEventElapsedTime(float* milliseconds, CUevent start, CUevent end) {
  mf_cuda_object* start_record = (mf_cuda_object*)0;
  mf_cuda_object* end_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (milliseconds == (float*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_event_locked(start, &start_record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_event_locked(end, &end_record);
  }
  mf_cuda_unlock();
  return result == CUDA_SUCCESS ? CUDA_ERROR_NOT_SUPPORTED : result;
}
