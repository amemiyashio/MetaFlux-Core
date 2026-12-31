#include "provider_internal.h"

static CUresult mf_cuda_create_context_locked(CUcontext* out_context, CUdevice device,
                                              uint32_t primary) {
  mf_virtual_device_identity_v1 identity;
  mf_client_fence_snapshot_v1 fence;
  mf_generation_handle_v1 device_handle;
  uint32_t index = 0;
  uint32_t registry_index = UINT32_C(0);
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  CUresult result = CUDA_SUCCESS;
  if (out_context == (CUcontext*)0 ||
      mf_cuda_registry_index_locked(device, &registry_index) != CUDA_SUCCESS) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  *out_context = (CUcontext)0;
  status = mf_client_registry_make_handle_v1(&mf_cuda_global.registry, registry_index,
                                             (uint64_t)registry_index + UINT64_C(1), UINT64_C(1),
                                             MF_CUDA_OBJECT_DEVICE, &device_handle);
  if (status == MF_SHARED_SUCCESS) {
    status =
        mf_client_registry_validate_device_v1(&mf_cuda_global.registry, &device_handle, &fence);
  }
  if (status == MF_SHARED_SUCCESS) {
    status = mf_client_registry_identity_v1(&mf_cuda_global.registry, registry_index, &identity);
  }
  if (status != MF_SHARED_SUCCESS) {
    return mf_cuda_status(status);
  }
  index = mf_cuda_free_slot(mf_cuda_global.contexts);
  if (index == MF_CUDA_OBJECT_CAPACITY) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  result = mf_cuda_activate_locked(&mf_cuda_global.contexts[index], MF_CUDA_OBJECT_CONTEXT,
                                   registry_index, index);
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_control_locked(MF_CLIENT_CONTROL_CONTEXT_ACQUIRE_V1, UINT16_C(0),
                                    mf_cuda_global.transport.runtime_context_id,
                                    device_handle.device_generation, (const void*)0, UINT64_C(0),
                                    (uint64_t*)0, (uint64_t*)0);
  }
  if (result == CUDA_SUCCESS) {
    if (index >= mf_cuda_global.locked_gate_bound) {
      uint32_t gate_index = UINT32_C(0);
      for (gate_index = mf_cuda_global.locked_gate_bound; gate_index <= index; ++gate_index) {
        mf_cuda_gate_lock(&mf_cuda_global.context_gates[gate_index]);
      }
      mf_cuda_global.locked_gate_bound = index + UINT32_C(1);
      mf_atomic_store_u32_release(&mf_cuda_global.context_gate_bound, index + UINT32_C(1));
    }
    mf_cuda_global.contexts[index].flags = primary;
    mf_cuda_global.contexts[index].aux = primary;
    *out_context = (CUcontext)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_CONTEXT, index,
                                                       mf_cuda_global.contexts[index].generation);
  } else {
    mf_cuda_global.contexts[index].active = UINT32_C(0);
  }
  return result;
}

CUresult cuCtxCreate_v2(CUcontext* context, unsigned int flags, CUdevice device) {
  MF_ENTRY_TRACE();
  mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(1));
  CUresult result = CUDA_SUCCESS;
  if (context == (CUcontext*)0 || flags != UINT32_C(0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (state == (mf_cuda_tls_state*)0) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS && state->depth == MF_CUDA_CONTEXT_STACK_CAPACITY) {
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_create_context_locked(context, device, UINT32_C(0));
  }
  if (result == CUDA_SUCCESS) {
    state->stack[state->depth] = state->current;
    state->depth += UINT32_C(1);
    state->current = *context;
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuCtxCreate(CUcontext* context, unsigned int flags, CUdevice device) {
  return cuCtxCreate_v2(context, flags, device);
}

CUresult cuCtxCreate_v4(CUcontext* context, CUctxCreateParams* parameters, unsigned int flags,
                        CUdevice device) {
  MF_ENTRY_TRACE();
  const unsigned int known_flags = UINT32_C(0xff);
  const unsigned int scheduling_flags = flags & UINT32_C(0x07);
  if ((flags & ~known_flags) != UINT32_C(0) || scheduling_flags == UINT32_C(3) ||
      scheduling_flags > UINT32_C(4)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (parameters != (CUctxCreateParams*)0 &&
      ((parameters->execAffinityParams == (CUexecAffinityParam*)0) !=
           (parameters->numExecAffinityParams == 0) ||
       parameters->numExecAffinityParams < 0 ||
       (parameters->execAffinityParams != (CUexecAffinityParam*)0 &&
        parameters->cigParams != (CUctxCigParam*)0))) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  /* Scheduling-flag bits are inert in the managed backend (one deterministic
     scheduler); the context is created through the same path as flags=0.
     MetaFlux-strengthened behavior. */
  return cuCtxCreate_v2(context, UINT32_C(0), device);
}

CUresult cuDevicePrimaryCtxRetain(CUcontext* context, CUdevice device) {
  MF_ENTRY_TRACE();
  mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(1));
  uint32_t index = 0;
  uint32_t registry_index = UINT32_C(0);
  CUresult result = CUDA_SUCCESS;
  if (context == (CUcontext*)0 || device < 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *context = (CUcontext)0;
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_registry_index_locked(device, &registry_index);
  }
  if (result == CUDA_SUCCESS) {
    for (index = 0; index < MF_CUDA_OBJECT_CAPACITY; ++index) {
      mf_cuda_object* record = &mf_cuda_global.contexts[index];
      if (record->active != UINT32_C(0) && record->flags != UINT32_C(0) &&
          record->device_index == registry_index) {
        result = mf_cuda_validate_locked(record, record->generation, MF_CUDA_OBJECT_CONTEXT);
        if (result == CUDA_SUCCESS) {
          if (record->aux == UINT32_MAX) {
            result = CUDA_ERROR_OUT_OF_MEMORY;
          } else {
            record->aux += UINT32_C(1);
            *context =
                (CUcontext)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_CONTEXT, index, record->generation);
          }
        }
        break;
      }
    }
    if (index == MF_CUDA_OBJECT_CAPACITY) {
      result = mf_cuda_create_context_locked(context, device, UINT32_C(1));
    }
  }
  /* cudart's device-state construction keys the per-device container on the
     CURRENT context immediately after retain; a real retain+use sequence
     always observes the primary context as current. MetaFlux-strengthened:
     retaining the primary context makes it current on this thread. */
  if (result == CUDA_SUCCESS && state != (mf_cuda_tls_state*)0) {
    state->current = *context;
  }
  mf_cuda_unlock();
  if (mf_cuda_entry_trace_enabled() != 0) {
    fprintf(stderr, "MF_PCR dev=%d ctx=%p rc=%d\n", (int)device, (void*)*context, (int)result);
  }
  return result;
}

static void mf_cuda_invalidate_module_functions_locked(uint32_t module_index) {
  uint32_t index = 0;
  for (index = 0; index < MF_CUDA_FUNCTION_CAPACITY; ++index) {
    if (mf_cuda_global.functions[index].active != UINT32_C(0) &&
        mf_cuda_global.functions[index].aux == module_index) {
      mf_cuda_global.functions[index].active = UINT32_C(0);
    }
  }
}

static void mf_cuda_clear_deferred_module_locked(uint32_t module_index) {
  mf_module_deferred[module_index] = UINT8_C(0);
  mf_module_jiterator_flags[module_index] = UINT8_C(0);
  mf_module_jiterator_extra[module_index] = UINT8_C(0);
  mf_module_uses_baseline_cache[module_index] = UINT8_C(0);
  mf_module_kernel_operation[module_index] = UINT32_C(0);
  mf_module_materialized_operation[module_index] = UINT32_C(0);
  mf_module_materialized_variant[module_index] = UINT32_C(0);
  mf_module_blob[module_index] = (const unsigned char*)0;
  mf_module_blob_size[module_index] = (size_t)0;
  mf_kernel_entry_parsed[module_index] = UINT32_C(0);
}

CUresult mf_cuda_release_module_locked(uint32_t module_index, mf_cuda_object* record) {
  mf_client_completion_v1 completion = {0};
  mf_cuda_command command = {MF_CUDA_COMMAND_MODULE_UNLOAD, 0, {0, 0, 0, 0}, 0};
  CUresult result =
      mf_cuda_drain_reference_locked(MF_CUDA_REFERENCE_MODULE, module_index, record->generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_argument_cache_release_locked(MF_CUDA_ARGUMENT_CACHE_MODULE, module_index,
                                                 record->generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  if (mf_module_uses_baseline_cache[module_index] != UINT8_C(0)) {
    record->active = UINT32_C(0);
    mf_cuda_invalidate_module_functions_locked(module_index);
    mf_cuda_clear_deferred_module_locked(module_index);
    return CUDA_SUCCESS;
  }
  if (record->remote_id == UINT64_C(0)) {
    /* Deferred library intake never materialized; release the artifact only if registered. */
    const CUresult deferred_release =
        record->materialized_id != UINT64_C(0)
            ? mf_cuda_control_locked(MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1, UINT16_C(0),
                                     record->materialized_id, record->materialized_generation,
                                     (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0)
            : CUDA_SUCCESS;
    record->active = UINT32_C(0);
    mf_cuda_invalidate_module_functions_locked(module_index);
    mf_cuda_clear_deferred_module_locked(module_index);
    return deferred_release;
  }
  command.target = record->remote_id;
  command.arguments[0] = record->remote_generation;
  result = mf_cuda_submit_locked(&command, &completion);
  if (result == CUDA_SUCCESS) {
    const CUresult release_result = mf_cuda_control_locked(
        MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1, UINT16_C(0), record->materialized_id,
        record->materialized_generation, (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
    record->active = UINT32_C(0);
    mf_cuda_invalidate_module_functions_locked(module_index);
    mf_cuda_clear_deferred_module_locked(module_index);
    result = release_result;
  }
  return result;
}

CUresult mf_cuda_release_baseline_cache_locked(uint32_t context_index,
                                               uint32_t context_generation) {
  uint32_t index = UINT32_C(0);
  CUresult first_error = CUDA_SUCCESS;
  for (index = UINT32_C(0); index < MF_CUDA_BASELINE_CACHE_CAPACITY; ++index) {
    mf_cuda_baseline_cache_entry* entry = &mf_cuda_baseline_cache[index];
    if (entry->active == UINT32_C(0) || entry->context_index != context_index ||
        entry->context_generation != context_generation) {
      continue;
    }
    if (entry->remote_id != UINT64_C(0) && entry->remote_generation != UINT64_C(0)) {
      mf_client_completion_v1 completion = {0};
      const mf_cuda_command command = {MF_CUDA_COMMAND_MODULE_UNLOAD,
                                       entry->remote_id,
                                       {entry->remote_generation, 0, 0, 0}, UINT32_C(0)};
      const CUresult rc = mf_cuda_submit_locked(&command, &completion);
      if (first_error == CUDA_SUCCESS && rc != CUDA_SUCCESS) {
        first_error = rc;
      }
    }
    if (entry->artifact_id != UINT64_C(0) && entry->artifact_generation != UINT64_C(0)) {
      const CUresult rc = mf_cuda_control_locked(
          MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1, UINT16_C(0), entry->artifact_id,
          entry->artifact_generation, (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
      if (first_error == CUDA_SUCCESS && rc != CUDA_SUCCESS) {
        first_error = rc;
      }
    }
    (void)memset(entry, 0, sizeof(*entry));
  }
  return first_error;
}

/* Retire one superseded profile materialization without touching the live
   provider module record or its argument cache. The module reference drain is
   required because pending launches identify the provider module slot, even
   after a newer daemon module has been loaded for the same slot. */
CUresult mf_cuda_retire_materialized_variant_locked(
    uint32_t module_index, uint32_t module_generation, uint64_t remote_id,
    uint64_t remote_generation, uint64_t artifact_id, uint64_t artifact_generation) {
  mf_client_completion_v1 completion = {0};
  mf_cuda_command command = {MF_CUDA_COMMAND_MODULE_UNLOAD, remote_id,
                             {remote_generation, 0, 0, 0}, UINT32_C(0)};
  CUresult result = CUDA_SUCCESS;

  if (remote_id != UINT64_C(0) && remote_generation != UINT64_C(0)) {
    result = mf_cuda_drain_reference_locked(MF_CUDA_REFERENCE_MODULE, module_index,
                                             module_generation);
    if (result != CUDA_SUCCESS) {
      return result;
    }
    result = mf_cuda_submit_locked(&command, &completion);
    if (result != CUDA_SUCCESS) {
      return result;
    }
  }
  if (artifact_id != UINT64_C(0) && artifact_generation != UINT64_C(0)) {
    result = mf_cuda_control_locked(MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1, UINT16_C(0),
                                    artifact_id, artifact_generation, (const void*)0,
                                    UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
  }
  return result;
}

CUresult mf_cuda_release_memory_locked(uint32_t memory_index, mf_cuda_object* record) {
  mf_cuda_command command = {MF_CUDA_COMMAND_FREE, 0, {0, 0, 0, 0}, 0};
  mf_cuda_pending pending;
  uint64_t request_id = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;
  if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) != UINT32_C(0) &&
      (memory_index >= MF_CUDA_MEMORY_CAPACITY ||
       atomic_load_explicit(&mf_cuda_global.memory_pending_refs[memory_index],
                            memory_order_acquire) != UINT32_C(0))) {
    result =
        mf_cuda_drain_reference_locked(MF_CUDA_REFERENCE_MEMORY, memory_index, record->generation);
    if (result != CUDA_SUCCESS) {
      return result;
    }
  }
  if (memory_index < MF_CUDA_MEMORY_CAPACITY) {
    atomic_store_explicit(&mf_cuda_global.memory_pending_refs[memory_index], UINT32_C(0),
                          memory_order_release);
  }
  result = mf_cuda_argument_cache_release_locked(MF_CUDA_ARGUMENT_CACHE_MEMORY, memory_index,
                                                 record->generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_copy_cache_release_locked(MF_CUDA_ARGUMENT_CACHE_MEMORY, memory_index,
                                             record->generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) >=
      MF_CUDA_PENDING_CAPACITY - UINT32_C(16)) {
    result = mf_cuda_drain_pending_below_locked(MF_CUDA_PENDING_CAPACITY - UINT32_C(16));
    if (result != CUDA_SUCCESS) {
      return result;
    }
  }
  command.target = record->remote_id;
  command.arguments[0] = record->remote_generation;
  mf_cuda_pending_initialize(&pending);
  pending.kind = (uint32_t)MF_CUDA_PENDING_GENERIC;
  pending.defer_error = UINT32_C(1);
  if (record->owner_context < MF_CUDA_OBJECT_CAPACITY &&
      mf_cuda_global.contexts[record->owner_context].active != UINT32_C(0)) {
    pending.context_index = record->owner_context;
    pending.context_generation = mf_cuda_global.contexts[record->owner_context].generation;
  } else {
    mf_cuda_tls_state* thread = mf_cuda_thread_state(UINT32_C(0));
    if (thread != (mf_cuda_tls_state*)0 && thread->current != (CUcontext)0) {
      uint32_t ctx_index = UINT32_C(0);
      uint32_t ctx_generation = UINT32_C(0);
      if (mf_cuda_decode((void*)thread->current, MF_CUDA_TAG_CONTEXT, &ctx_index,
                         &ctx_generation)) {
        pending.context_index = ctx_index;
        pending.context_generation = ctx_generation;
      }
    }
  }
  result = mf_cuda_enqueue_locked(&command, &pending, &request_id);
  if (result == CUDA_SUCCESS) {
    mf_cuda_memory_addr_hash_remove_locked(memory_index, record->address);
    record->active = UINT32_C(0);
  }
  return result;
}

static void mf_cuda_invalidate_local_children_locked(uint32_t context_index) {
  mf_cuda_object* groups[] = {mf_cuda_global.streams, mf_cuda_global.events};
  size_t group = 0;
  uint32_t index = 0;
  for (index = 0; index < MF_CUDA_FUNCTION_CAPACITY; ++index) {
    if (mf_cuda_global.functions[index].active != UINT32_C(0) &&
        mf_cuda_global.functions[index].owner_context == context_index) {
      mf_cuda_global.functions[index].active = UINT32_C(0);
    }
  }
  for (group = 0; group < sizeof(groups) / sizeof(groups[0]); ++group) {
    for (index = 0; index < MF_CUDA_OBJECT_CAPACITY; ++index) {
      if (groups[group][index].active != UINT32_C(0) &&
          groups[group][index].owner_context == context_index) {
        groups[group][index].active = UINT32_C(0);
      }
    }
  }
}

static CUresult mf_cuda_reset_context_state_locked(uint32_t context_index, mf_cuda_object* record,
                                                   uint32_t* out_cleanup_complete) {
  uint32_t child_index = UINT32_C(0);
  CUresult result = CUDA_SUCCESS;
  *out_cleanup_complete = UINT32_C(0);
  result =
      mf_cuda_drain_reference_locked(MF_CUDA_REFERENCE_CONTEXT, context_index, record->generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  for (child_index = UINT32_C(0); child_index < MF_CUDA_MODULE_CAPACITY; ++child_index) {
    if (mf_cuda_global.modules[child_index].active != UINT32_C(0) &&
        mf_cuda_global.modules[child_index].owner_context == context_index) {
      result = mf_cuda_release_module_locked(child_index, &mf_cuda_global.modules[child_index]);
      if (result != CUDA_SUCCESS) {
        return result;
      }
    }
  }
  result = mf_cuda_release_baseline_cache_locked(context_index, record->generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  for (child_index = UINT32_C(0); child_index < MF_CUDA_MEMORY_CAPACITY; ++child_index) {
    if (mf_cuda_global.memories[child_index].active != UINT32_C(0) &&
        mf_cuda_global.memories[child_index].owner_context == context_index) {
      result = mf_cuda_release_memory_locked(child_index, &mf_cuda_global.memories[child_index]);
      if (result != CUDA_SUCCESS) {
        return result;
      }
    }
  }
  result = mf_cuda_argument_cache_release_locked(MF_CUDA_ARGUMENT_CACHE_CONTEXT, context_index,
                                                 record->generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_copy_cache_release_locked(MF_CUDA_ARGUMENT_CACHE_CONTEXT, context_index,
                                             record->generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result =
      mf_cuda_drain_reference_locked(MF_CUDA_REFERENCE_CONTEXT, context_index, record->generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_h2d_stage_release_context_locked(context_index);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_clear_async_errors_locked(context_index, record->generation, UINT32_C(0),
                                             MF_CUDA_INDEX_NONE, UINT32_C(0), UINT64_MAX);
  mf_cuda_invalidate_local_children_locked(context_index);
  *out_cleanup_complete = UINT32_C(1);
  return result;
}

static CUresult mf_cuda_destroy_context_locked(CUcontext context, uint32_t allow_primary) {
  mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(0));
  uint32_t index = 0;
  uint32_t cleanup_complete = UINT32_C(0);
  mf_cuda_object* record = (mf_cuda_object*)0;
  CUresult result = mf_cuda_context_locked(context, &index, &record);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  if (record->flags != UINT32_C(0) && allow_primary == UINT32_C(0)) {
    do { if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_INVALID_CONTEXT %s:%d\n", __func__, __LINE__); } return CUDA_ERROR_INVALID_CONTEXT; } while (0);
  }
  result = mf_cuda_reset_context_state_locked(index, record, &cleanup_complete);
  if (cleanup_complete == UINT32_C(0)) {
    return result;
  }
  {
    const CUresult release_result = mf_cuda_control_locked(
        MF_CLIENT_CONTROL_CONTEXT_RELEASE_V1, UINT16_C(0),
        mf_cuda_global.transport.runtime_context_id, record->handle.device_generation,
        (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
    if (release_result != CUDA_SUCCESS) {
      return release_result;
    }
  }
  record->active = UINT32_C(0);
  if (state != (mf_cuda_tls_state*)0 && state->current == context) {
    if (state->depth != UINT32_C(0)) {
      state->depth -= UINT32_C(1);
      state->current = state->stack[state->depth];
    } else {
      state->current = (CUcontext)0;
    }
  }
  return result;
}

CUresult cuCtxDestroy_v2(CUcontext context) {
  MF_ENTRY_TRACE();
  CUresult result = CUDA_SUCCESS;
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_destroy_context_locked(context, UINT32_C(0));
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuCtxDestroy(CUcontext context) { return cuCtxDestroy_v2(context); }

CUresult cuDevicePrimaryCtxRelease_v2(CUdevice device) {
  MF_ENTRY_TRACE();
  uint32_t index = 0;
  uint32_t registry_index = UINT32_C(0);
  CUresult result = CUDA_ERROR_INVALID_CONTEXT;
  if (device < 0) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  mf_cuda_lock();
  if (mf_cuda_require_locked() != CUDA_SUCCESS) {
    mf_cuda_unlock();
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  if (mf_cuda_registry_index_locked(device, &registry_index) != CUDA_SUCCESS) {
    mf_cuda_unlock();
    return CUDA_ERROR_INVALID_DEVICE;
  }
  for (index = 0; index < MF_CUDA_OBJECT_CAPACITY; ++index) {
    mf_cuda_object* record = &mf_cuda_global.contexts[index];
    if (record->active != UINT32_C(0) && record->flags != UINT32_C(0) &&
        record->device_index == registry_index) {
      if (record->aux > UINT32_C(1)) {
        record->aux -= UINT32_C(1);
        result = CUDA_SUCCESS;
      } else {
        CUcontext token =
            (CUcontext)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_CONTEXT, index, record->generation);
        result = mf_cuda_destroy_context_locked(token, UINT32_C(1));
      }
      break;
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuDevicePrimaryCtxRelease(CUdevice device) { return cuDevicePrimaryCtxRelease_v2(device); }

CUresult cuDevicePrimaryCtxReset_v2(CUdevice device) {
  MF_ENTRY_TRACE();
  uint32_t index = 0;
  uint32_t registry_index = UINT32_C(0);
  CUresult result = CUDA_SUCCESS;
  if (device < 0) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_registry_index_locked(device, &registry_index);
  }
  if (result == CUDA_SUCCESS) {
    for (index = 0; index < MF_CUDA_OBJECT_CAPACITY; ++index) {
      mf_cuda_object* record = &mf_cuda_global.contexts[index];
      if (record->active != UINT32_C(0) && record->flags != UINT32_C(0) &&
          record->device_index == registry_index) {
        uint32_t cleanup_complete = UINT32_C(0);
        result = mf_cuda_reset_context_state_locked(index, record, &cleanup_complete);
        break;
      }
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuDevicePrimaryCtxReset(CUdevice device) { return cuDevicePrimaryCtxReset_v2(device); }

CUresult cuDevicePrimaryCtxGetState(CUdevice device, unsigned int* flags, int* active) {
  MF_ENTRY_TRACE();
  uint32_t registry_index = UINT32_C(0);
  uint32_t index = 0;
  CUresult result = CUDA_SUCCESS;
  if (flags == (unsigned int*)0 || active == (int*)0 || device < 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *flags = 0;
  *active = 0;
  /* Fast path: when this thread has an active primary context for `device`,
     holding its context gate via mf_cuda_queue_lock(0) excludes all global
     mf_cuda_lock() writers (ctx create/destroy/reset/setflags) while avoiding
     the global spinlock, context_gate_bound loop, and 64-slot scan. */
  {
    mf_cuda_tls_state* tls_state = (mf_cuda_tls_state*)0;
    uint32_t ctx_idx = MF_CUDA_INDEX_NONE;
    if (mf_cuda_queue_lock_with_tls(UINT32_C(0), &tls_state, &ctx_idx, (uint32_t*)0) ==
        CUDA_SUCCESS) {
      if (mf_cuda_require_locked() == CUDA_SUCCESS &&
          mf_cuda_registry_index_locked(device, &registry_index) == CUDA_SUCCESS &&
          ctx_idx < MF_CUDA_OBJECT_CAPACITY) {
        const mf_cuda_object* record = &mf_cuda_global.contexts[ctx_idx];
        if (record->active != UINT32_C(0) && record->flags != UINT32_C(0) &&
            record->device_index == registry_index) {
          *active = 1;
          *flags = (unsigned int)(record->last_request & UINT64_C(0xffffffff));
          mf_cuda_queue_unlock_tls(tls_state);
          if (mf_cuda_entry_trace_enabled() != 0) {
            fprintf(stderr, "MF_PCGS dev=%d flags=%u active=%d rc=%d\n", (int)device, *flags,
                    *active, (int)result);
          }
          return CUDA_SUCCESS;
        }
      }
      mf_cuda_queue_unlock_tls(tls_state);
    }
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_registry_index_locked(device, &registry_index);
  }
  if (result == CUDA_SUCCESS) {
    for (index = 0; index < MF_CUDA_OBJECT_CAPACITY; ++index) {
      mf_cuda_object* record = &mf_cuda_global.contexts[index];
      if (record->active != UINT32_C(0) && record->flags != UINT32_C(0) &&
          record->device_index == registry_index) {
        *active = 1;
        /* Primary context flags live in the low bits of record->flags after the
           primary marker bit; expose zero until SetFlags stores a value. */
        *flags = (unsigned int)(record->last_request & UINT64_C(0xffffffff));
        break;
      }
    }
  }
  mf_cuda_unlock();
  if (mf_cuda_entry_trace_enabled() != 0) {
    fprintf(stderr, "MF_PCGS dev=%d flags=%u active=%d rc=%d\n", (int)device, *flags, *active,
            (int)result);
  }
  return result;
}

CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice device, unsigned int flags) {
  MF_ENTRY_TRACE();
  uint32_t registry_index = UINT32_C(0);
  uint32_t index = 0;
  CUresult result = CUDA_SUCCESS;
  if (device < 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_registry_index_locked(device, &registry_index);
  }
  if (result == CUDA_SUCCESS) {
    for (index = 0; index < MF_CUDA_OBJECT_CAPACITY; ++index) {
      mf_cuda_object* record = &mf_cuda_global.contexts[index];
      if (record->active != UINT32_C(0) && record->flags != UINT32_C(0) &&
          record->device_index == registry_index) {
        record->last_request = (uint64_t)flags;
        break;
      }
    }
    /* Setting flags before retain is valid; store on a side table keyed by
       device only when a primary context already exists. */
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuDevicePrimaryCtxSetFlags(CUdevice device, unsigned int flags) {
  return cuDevicePrimaryCtxSetFlags_v2(device, flags);
}


CUresult cuCtxSetCurrent(CUcontext context) {
  MF_ENTRY_TRACE();
  mf_cuda_tls_state* state =
      mf_cuda_thread_state(context == (CUcontext)0 ? UINT32_C(0) : UINT32_C(1));
  uint32_t index = 0;
  mf_cuda_object* record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS && context != (CUcontext)0) {
    result = mf_cuda_context_locked(context, &index, &record);
  }
  if (result == CUDA_SUCCESS && state == (mf_cuda_tls_state*)0 && context != (CUcontext)0) {
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS && state != (mf_cuda_tls_state*)0) {
    state->current = context;
  }
  mf_cuda_unlock();
  if (mf_cuda_entry_trace_enabled() != 0) {
    fprintf(stderr, "MF_CSC ctx=%p rc=%d\n", (void*)context, (int)result);
  }
  return result;
}

CUresult cuCtxGetCurrent(CUcontext* context) {
  MF_ENTRY_TRACE();
  mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(0));
  uint32_t index = 0;
  mf_cuda_object* record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (context == (CUcontext*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  /* Fast path: when TLS already holds a current context, acquire only its
     per-context gate (excluding all mf_cuda_lock() writers) instead of the
     global spinlock + full gate sweep. */
  if (state != (mf_cuda_tls_state*)0 && state->current != (CUcontext)0) {
    uint32_t ctx_idx = UINT32_C(0);
    uint32_t ctx_gen = UINT32_C(0);
    if (mf_cuda_queue_lock_with_tls(UINT32_C(0), &state, &ctx_idx, &ctx_gen) == CUDA_SUCCESS) {
      result = mf_cuda_require_locked();
      if (result == CUDA_SUCCESS) {
        result = mf_cuda_context_decoded_locked(ctx_idx, ctx_gen, &record);
        if (result == CUDA_SUCCESS) {
          *context = state->current;
        }
      }
      mf_cuda_queue_unlock_tls(state);
      if (mf_cuda_entry_trace_enabled() != 0) {
        fprintf(stderr, "MF_CGC ctx=%p rc=%d\n", (void*)*context, (int)result);
      }
      return result;
    }
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    if (state != (mf_cuda_tls_state*)0 && state->current != (CUcontext)0) {
      result = mf_cuda_context_locked(state->current, &index, &record);
      if (result == CUDA_SUCCESS) {
        *context = state->current;
      }
    } else {
      *context = (CUcontext)0;
      for (index = 0; index < MF_CUDA_OBJECT_CAPACITY; ++index) {
        record = &mf_cuda_global.contexts[index];
        if (record->active != UINT32_C(0) && record->flags != UINT32_C(0)) {
          *context = (CUcontext)(uintptr_t)mf_cuda_token(MF_CUDA_TAG_CONTEXT, index, record->generation);
          if (state != (mf_cuda_tls_state*)0) {
            state->current = *context;
          }
          break;
        }
      }
    }
  }
  mf_cuda_unlock();
  if (mf_cuda_entry_trace_enabled() != 0) {
    fprintf(stderr, "MF_CGC ctx=%p rc=%d\n", (void*)*context, (int)result);
  }
  return result;
}

CUresult cuCtxGetDevice(CUdevice* device) {
  uint32_t index = 0;
  mf_cuda_object* context = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (device == (CUdevice*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_visible_ordinal_locked(context->device_index, device);
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuCtxPushCurrent_v2(CUcontext context) {
  mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(1));
  uint32_t index = 0;
  mf_cuda_object* record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_context_locked(context, &index, &record);
  }
  if (result == CUDA_SUCCESS && state == (mf_cuda_tls_state*)0) {
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS && state->depth == MF_CUDA_CONTEXT_STACK_CAPACITY) {
    result = CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (result == CUDA_SUCCESS) {
    state->stack[state->depth] = state->current;
    state->depth += UINT32_C(1);
    state->current = context;
  }
  mf_cuda_unlock();
  if (mf_cuda_entry_trace_enabled() != 0) {
    fprintf(stderr, "MF_PUSH ctx=%p rc=%d\n", (void*)context, (int)result);
  }
  return result;
}

CUresult cuCtxPushCurrent(CUcontext context) { return cuCtxPushCurrent_v2(context); }

CUresult cuCtxPopCurrent_v2(CUcontext* context) {
  mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(0));
  if (context == (CUcontext*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  if (mf_cuda_require_locked() != CUDA_SUCCESS) {
    mf_cuda_unlock();
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  if (state == (mf_cuda_tls_state*)0 || state->current == (CUcontext)0 ||
      state->depth == UINT32_C(0)) {
    mf_cuda_unlock();
    do { if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_INVALID_CONTEXT %s:%d\n", __func__, __LINE__); } return CUDA_ERROR_INVALID_CONTEXT; } while (0);
  }
  *context = state->current;
  state->depth -= UINT32_C(1);
  state->current = state->stack[state->depth];
  mf_cuda_unlock();
  return CUDA_SUCCESS;
}

CUresult cuCtxPopCurrent(CUcontext* context) { return cuCtxPopCurrent_v2(context); }

CUresult cuCtxSynchronize(void) {
  uint32_t index = 0;
  mf_cuda_object* context = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (mf_cuda_adam_ph_has_pending() != 0 && mf_cuda_queue_lock(UINT32_C(0)) == CUDA_SUCCESS) {
    if (mf_cuda_require_locked() == CUDA_SUCCESS &&
        mf_cuda_current_locked(&index, &context) == CUDA_SUCCESS) {
      result = mf_cuda_adam_ph_flush_locked(index, context);
    }
    mf_cuda_queue_unlock();
    if (result != CUDA_SUCCESS) {
      return result;
    }
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&index, &context);
  }
  if (result == CUDA_SUCCESS) {
    const uint64_t target_request = context->last_request;
    result = mf_cuda_drain_through_locked(target_request);
    if (result == CUDA_SUCCESS) {
      result = mf_cuda_take_async_error_locked(index, context->generation, UINT32_C(0),
                                               MF_CUDA_INDEX_NONE, UINT32_C(0), target_request);
    }
  }
  mf_cuda_unlock();
  return result;
}
