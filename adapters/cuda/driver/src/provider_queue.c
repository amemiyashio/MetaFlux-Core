#include "provider_internal.h"

static uint64_t mf_cuda_pending_pack(uint64_t tag, uint32_t state) {
  return (tag << 8U) | (uint64_t)(state & UINT32_C(0xff));
}

static uint64_t mf_cuda_pending_tag(uint64_t tagged_state) { return tagged_state >> 8U; }

static uint32_t mf_cuda_pending_state(uint64_t tagged_state) {
  return (uint32_t)(tagged_state & UINT64_C(0xff));
}

static uint64_t mf_cuda_pending_context_key(uint32_t context_index, uint32_t context_generation) {
  return ((uint64_t)context_generation << 32U) | (uint64_t)context_index;
}

void mf_cuda_pending_tables_clear_locked(void) {
  uint32_t i = UINT32_C(0);
  for (i = UINT32_C(0); i < MF_CUDA_PENDING_CAPACITY; ++i) {
    atomic_store_explicit(&mf_cuda_global.pending_req_slot[i], (int16_t)-1, memory_order_relaxed);
    mf_cuda_global.pending[i].ctx_next_slot = (int16_t)-1;
  }
  for (i = UINT32_C(0); i < MF_CUDA_OBJECT_CAPACITY; ++i) {
    mf_cuda_global.ctx_pending_head[i] = (int16_t)-1;
    mf_cuda_global.ctx_pending_tail[i] = (int16_t)-1;
  }
  mf_cuda_global.pending_tables_ready = UINT32_C(1);
}

static void mf_cuda_ctx_pending_push_locked(uint32_t context_index, uint32_t slot_index) {
  if (context_index >= MF_CUDA_OBJECT_CAPACITY || slot_index >= MF_CUDA_PENDING_CAPACITY) {
    return;
  }
  mf_cuda_global.pending[slot_index].ctx_next_slot = (int16_t)-1;
  {
    const int16_t tail = mf_cuda_global.ctx_pending_tail[context_index];
    if (tail < 0) {
      mf_cuda_global.ctx_pending_head[context_index] = (int16_t)slot_index;
      mf_cuda_global.ctx_pending_tail[context_index] = (int16_t)slot_index;
    } else {
      mf_cuda_global.pending[(uint32_t)tail].ctx_next_slot = (int16_t)slot_index;
      mf_cuda_global.ctx_pending_tail[context_index] = (int16_t)slot_index;
    }
  }
}

static void mf_cuda_ctx_pending_unlink_locked(uint32_t context_index, uint32_t slot_index) {
  int16_t prev = (int16_t)-1;
  int16_t cur = (int16_t)-1;
  if (context_index >= MF_CUDA_OBJECT_CAPACITY || slot_index >= MF_CUDA_PENDING_CAPACITY) {
    return;
  }
  cur = mf_cuda_global.ctx_pending_head[context_index];
  while (cur >= 0) {
    if ((uint32_t)cur == slot_index) {
      const int16_t next = mf_cuda_global.pending[slot_index].ctx_next_slot;
      if (prev < 0) {
        mf_cuda_global.ctx_pending_head[context_index] = next;
      } else {
        mf_cuda_global.pending[(uint32_t)prev].ctx_next_slot = next;
      }
      if (mf_cuda_global.ctx_pending_tail[context_index] == (int16_t)slot_index) {
        mf_cuda_global.ctx_pending_tail[context_index] = prev;
      }
      mf_cuda_global.pending[slot_index].ctx_next_slot = (int16_t)-1;
      return;
    }
    prev = cur;
    cur = mf_cuda_global.pending[(uint32_t)cur].ctx_next_slot;
  }
}

static int mf_cuda_completion_ring_should_poll_on_enqueue_locked(uint32_t pending_count) {
  if (mf_cuda_global.completion.header != (mf_ring_header_v1*)0) {
    const uint32_t cap = mf_cuda_global.completion.capacity;
    const uint32_t thresh = (cap >= UINT32_C(64))
                                ? UINT32_C(32)
                                : (cap > UINT32_C(1) ? (cap >> 1U) : UINT32_C(1));
    if (pending_count >= thresh &&
        (cap < UINT32_C(64) || (pending_count & UINT32_C(31)) == UINT32_C(0) ||
         pending_count + UINT32_C(32) >= cap)) {
      const uint64_t prod =
          mf_atomic_load_u64_acquire(&mf_cuda_global.completion.header->producer.position);
      const uint64_t cons =
          mf_atomic_load_u64_relaxed(&mf_cuda_global.completion.header->consumer.position);
      if (prod - cons >= (uint64_t)thresh) {
        return 1;
      }
    }
  }
#if METAFLUX_PROVIDER_CDEV
  if (mf_cuda_global.cdev_active != UINT32_C(0) &&
      mf_cuda_global.cdev_session.completion.header != (mf_ring_header_v1*)0) {
    const uint32_t cap = mf_cuda_global.cdev_session.completion.capacity;
    const uint32_t thresh = (cap >= UINT32_C(64))
                                ? UINT32_C(32)
                                : (cap > UINT32_C(1) ? (cap >> 1U) : UINT32_C(1));
    if (pending_count >= thresh) {
      const uint64_t prod = mf_atomic_load_u64_acquire(
          &mf_cuda_global.cdev_session.completion.header->producer.position);
      const uint64_t cons = mf_atomic_load_u64_relaxed(
          &mf_cuda_global.cdev_session.completion.header->consumer.position);
      if (prod - cons >= (uint64_t)thresh) {
        return 1;
      }
    }
  }
#endif
  return 0;
}

static int mf_cuda_completion_ring_has_ready_locked(void) {
  if (mf_cuda_global.completion.header != (mf_ring_header_v1*)0) {
    const uint64_t prod =
        mf_atomic_load_u64_acquire(&mf_cuda_global.completion.header->producer.position);
    const uint64_t cons =
        mf_atomic_load_u64_relaxed(&mf_cuda_global.completion.header->consumer.position);
    if (prod != cons) {
      return 1;
    }
  }
#if METAFLUX_PROVIDER_CDEV
  if (mf_cuda_global.cdev_active != UINT32_C(0) &&
      mf_cuda_global.cdev_session.completion.header != (mf_ring_header_v1*)0) {
    const uint64_t prod = mf_atomic_load_u64_acquire(
        &mf_cuda_global.cdev_session.completion.header->producer.position);
    const uint64_t cons = mf_atomic_load_u64_relaxed(
        &mf_cuda_global.cdev_session.completion.header->consumer.position);
    if (prod != cons) {
      return 1;
    }
  }
#endif
  return 0;
}

static void mf_cuda_pending_release_slot(mf_cuda_pending_slot* slot, uint64_t tag,
                                         uint32_t close_payload) {
  const uint32_t slot_index = (uint32_t)(slot - mf_cuda_global.pending);
  const uint64_t req_id = mf_atomic_load_u64_relaxed(&slot->request_id);
  if (req_id != UINT64_C(0)) {
    const uint32_t h = (uint32_t)(req_id & (uint64_t)(MF_CUDA_PENDING_CAPACITY - UINT32_C(1)));
    if (atomic_load_explicit(&mf_cuda_global.pending_req_slot[h], memory_order_relaxed) ==
        (int16_t)slot_index) {
      atomic_store_explicit(&mf_cuda_global.pending_req_slot[h], (int16_t)-1, memory_order_relaxed);
    }
  }
  if (close_payload != UINT32_C(0)) {
    mf_client_payload_close_v1(&slot->pending.host_payload);
  }
  if (close_payload == UINT32_C(0) && slot->pending.kind == (uint32_t)MF_CUDA_PENDING_LAUNCH &&
      slot->pending.host_id == UINT64_C(0) && slot->pending.host_payload.owned_fd < 0 &&
      slot->pending.memory_count > UINT32_C(0) &&
      slot->pending.memory_count <= MF_CUDA_LAUNCH_BUFFER_CAPACITY) {
    const uint32_t mc = slot->pending.memory_count;
    for (uint32_t mi = UINT32_C(0); mi < mc; ++mi) {
      slot->pending.memory_indices[mi] = MF_CUDA_INDEX_NONE;
    }
    slot->pending.argument_id = UINT64_C(0);
    slot->pending.argument_generation = UINT64_C(0);
    slot->pending.request_id = UINT64_C(0);
    slot->pending.kind = (uint32_t)MF_CUDA_PENDING_GENERIC;
    slot->pending.defer_error = UINT32_C(0);
    slot->pending.argument_cached = UINT32_C(0);
    slot->pending.synchronous = UINT32_C(0);
    slot->pending.memory_count = UINT32_C(0);
  } else {
    mf_cuda_pending_initialize(&slot->pending);
  }
  (void)memset(&slot->completion, 0, sizeof(slot->completion));
  slot->completion_result = (int32_t)CUDA_SUCCESS;
  slot->ctx_next_slot = (int16_t)-1;
  mf_atomic_store_u64_relaxed(&slot->request_id, UINT64_C(0));
  mf_atomic_store_u64_relaxed(&slot->context_key, UINT64_C(0));
  mf_atomic_store_u64_release(&slot->tagged_state,
                              mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_FREE));
  if (mf_atomic_fetch_sub_u32_acq_rel(&mf_cuda_global.pending_count, UINT32_C(1)) == UINT32_C(1)) {
    atomic_store_explicit(&mf_cuda_global.pending_slot_hint, UINT32_C(0), memory_order_relaxed);
  }
}

void mf_cuda_abandon_pending_locked(void) {
  mf_cuda_tls_state* thread = mf_cuda_thread_state(UINT32_C(0));
  const uint32_t all_contexts = thread != (mf_cuda_tls_state*)0 && thread->lock_depth != UINT32_C(0)
                                    ? UINT32_C(1)
                                    : UINT32_C(0);
  const uint32_t context_index =
      thread != (mf_cuda_tls_state*)0 ? thread->queue_context_index : MF_CUDA_INDEX_NONE;
  const uint64_t context_key =
      context_index < MF_CUDA_OBJECT_CAPACITY
          ? mf_cuda_pending_context_key(context_index,
                                        mf_cuda_global.contexts[context_index].generation)
          : UINT64_C(0);
  uint32_t index = UINT32_C(0);
  for (index = UINT32_C(0); index < MF_CUDA_PENDING_CAPACITY; ++index) {
    mf_cuda_pending_slot* slot = &mf_cuda_global.pending[index];
    for (;;) {
      uint64_t tagged_state = mf_atomic_load_u64_acquire(&slot->tagged_state);
      const uint32_t state = mf_cuda_pending_state(tagged_state);
      const uint64_t desired =
          mf_cuda_pending_pack(mf_cuda_pending_tag(tagged_state), MF_CUDA_PENDING_STATE_FINALIZING);
      if (state == MF_CUDA_PENDING_STATE_FREE || state == MF_CUDA_PENDING_STATE_FINALIZING ||
          (all_contexts == UINT32_C(0) &&
           mf_atomic_load_u64_acquire(&slot->context_key) != context_key)) {
        break;
      }
      if (state == MF_CUDA_PENDING_STATE_COMPLETING) {
        (void)sched_yield();
        continue;
      }
      if (!mf_atomic_compare_exchange_u64_seq_cst(&slot->tagged_state, &tagged_state, desired)) {
        continue;
      }
      if (state == MF_CUDA_PENDING_STATE_COMPLETION_READY) {
        (void)atomic_fetch_sub_explicit(&mf_cuda_global.completion_ready_count, UINT32_C(1),
                                        memory_order_acq_rel);
      }
      mf_cuda_pending_release_slot(slot, mf_cuda_pending_tag(tagged_state), UINT32_C(1));
      break;
    }
  }
  if (all_contexts != UINT32_C(0)) {
    for (index = UINT32_C(0); index < MF_CUDA_OBJECT_CAPACITY; ++index) {
      mf_cuda_global.ctx_pending_head[index] = (int16_t)-1;
      mf_cuda_global.ctx_pending_tail[index] = (int16_t)-1;
    }
  } else if (context_index < MF_CUDA_OBJECT_CAPACITY) {
    mf_cuda_global.ctx_pending_head[context_index] = (int16_t)-1;
    mf_cuda_global.ctx_pending_tail[context_index] = (int16_t)-1;
  }
  for (index = UINT32_C(0); index < MF_CUDA_PENDING_CAPACITY; ++index) {
    mf_cuda_async_error* error = &mf_cuda_global.async_errors[index];
    uint32_t expected = MF_CUDA_ASYNC_ERROR_READY;
    if (mf_atomic_compare_exchange_u32_seq_cst(&error->active, &expected,
                                               MF_CUDA_ASYNC_ERROR_WRITING)) {
      if (all_contexts != UINT32_C(0) ||
          mf_atomic_load_u64_acquire(&error->context_key) == context_key) {
        mf_atomic_store_u32_release(&error->active, MF_CUDA_ASYNC_ERROR_FREE);
        (void)atomic_fetch_sub_explicit(&mf_cuda_global.async_error_count, UINT32_C(1),
                                        memory_order_release);
      } else {
        mf_atomic_store_u32_release(&error->active, MF_CUDA_ASYNC_ERROR_READY);
      }
    }
  }
}

static void mf_cuda_record_async_error_locked(const mf_cuda_pending* pending, CUresult result) {
  uint32_t index = UINT32_C(0);
  if (pending->defer_error == UINT32_C(0) || result == CUDA_SUCCESS) {
    return;
  }
  for (index = UINT32_C(0); index < MF_CUDA_PENDING_CAPACITY; ++index) {
    mf_cuda_async_error* error = &mf_cuda_global.async_errors[index];
    uint32_t expected = MF_CUDA_ASYNC_ERROR_FREE;
    if (mf_atomic_compare_exchange_u32_seq_cst(&error->active, &expected,
                                               MF_CUDA_ASYNC_ERROR_WRITING)) {
      error->request_id = pending->request_id;
      error->result = (int32_t)result;
      error->context_index = pending->context_index;
      error->context_generation = pending->context_generation;
      error->stream_index = pending->stream_index;
      error->stream_generation = pending->stream_generation;
      mf_atomic_store_u64_relaxed(
          &error->context_key,
          mf_cuda_pending_context_key(pending->context_index, pending->context_generation));
      (void)atomic_fetch_add_explicit(&mf_cuda_global.async_error_count, UINT32_C(1),
                                      memory_order_acq_rel);
      mf_atomic_store_u32_release(&error->active, MF_CUDA_ASYNC_ERROR_READY);
      return;
    }
  }
  /* Request IDs are monotonic, so a full table already preserves the oldest failures. */
}

CUresult mf_cuda_take_async_error_locked(uint32_t context_index, uint32_t context_generation,
                                                uint32_t match_stream, uint32_t stream_index,
                                                uint32_t stream_generation,
                                                uint64_t target_request) {
  uint64_t selected_request = UINT64_MAX;
  uint32_t selected_index = MF_CUDA_PENDING_CAPACITY;
  uint32_t index = UINT32_C(0);
  if (atomic_load_explicit(&mf_cuda_global.async_error_count, memory_order_acquire) != UINT32_C(0)) {
    for (index = UINT32_C(0); index < MF_CUDA_PENDING_CAPACITY; ++index) {
      const mf_cuda_async_error* error = &mf_cuda_global.async_errors[index];
      if (mf_atomic_load_u32_acquire(&error->active) != MF_CUDA_ASYNC_ERROR_READY ||
          error->request_id > target_request || error->context_index != context_index ||
          error->context_generation != context_generation ||
          (match_stream != UINT32_C(0) &&
           (error->stream_index != stream_index || error->stream_generation != stream_generation)) ||
          error->request_id >= selected_request) {
        continue;
      }
      selected_request = error->request_id;
      selected_index = index;
    }
  }
  if (selected_index != MF_CUDA_PENDING_CAPACITY) {
    const CUresult result = (CUresult)mf_cuda_global.async_errors[selected_index].result;
    uint32_t expected = MF_CUDA_ASYNC_ERROR_READY;
    if (mf_atomic_compare_exchange_u32_seq_cst(
            &mf_cuda_global.async_errors[selected_index].active, &expected,
            MF_CUDA_ASYNC_ERROR_FREE)) {
      (void)atomic_fetch_sub_explicit(&mf_cuda_global.async_error_count, UINT32_C(1),
                                      memory_order_release);
    }
    return result;
  }
  {
    const CUresult transport_error =
        (CUresult)mf_atomic_load_u32_acquire(&mf_cuda_global.transport_error);
    return transport_error == CUDA_SUCCESS ? CUDA_SUCCESS : transport_error;
  }
}

CUresult mf_cuda_clear_async_errors_locked(uint32_t context_index,
                                                  uint32_t context_generation,
                                                  uint32_t match_stream, uint32_t stream_index,
                                                  uint32_t stream_generation,
                                                  uint64_t target_request) {
  uint64_t first_request = UINT64_MAX;
  CUresult first_result = CUDA_SUCCESS;
  uint32_t index = UINT32_C(0);
  if (atomic_load_explicit(&mf_cuda_global.async_error_count, memory_order_acquire) == UINT32_C(0)) {
    return CUDA_SUCCESS;
  }
  for (index = UINT32_C(0); index < MF_CUDA_PENDING_CAPACITY; ++index) {
    mf_cuda_async_error* error = &mf_cuda_global.async_errors[index];
    if (mf_atomic_load_u32_acquire(&error->active) != MF_CUDA_ASYNC_ERROR_READY ||
        error->request_id > target_request || error->context_index != context_index ||
        error->context_generation != context_generation ||
        (match_stream != UINT32_C(0) &&
         (error->stream_index != stream_index || error->stream_generation != stream_generation))) {
      continue;
    }
    if (error->request_id < first_request) {
      first_request = error->request_id;
      first_result = (CUresult)error->result;
    }
    {
      uint32_t expected = MF_CUDA_ASYNC_ERROR_READY;
      if (mf_atomic_compare_exchange_u32_seq_cst(&error->active, &expected,
                                                 MF_CUDA_ASYNC_ERROR_FREE)) {
        (void)atomic_fetch_sub_explicit(&mf_cuda_global.async_error_count, UINT32_C(1),
                                        memory_order_release);
      }
    }
  }
  return first_result;
}

static mf_shared_status_v1 mf_cuda_try_submit_locked(const mf_cuda_command* command,
                                                     uint64_t request_id) {
  mf_client_ring_v1* submission = mf_cuda_submission_ring_locked(command);
#if METAFLUX_PROVIDER_CDEV
  if (mf_cuda_global.cdev_active != UINT32_C(0) &&
      command->kind == MF_CUDA_COMMAND_LAUNCH) {
    const mf_cdev_launch_v0 launch = {
        .module_id = command->target,
        .module_generation = command->arguments[0],
        .argument_block_id = command->arguments[2],
        .argument_block_generation = command->arguments[3],
    };
    mf_ring_descriptor_v1 descriptor;
    mf_shared_status_v1 status = mf_cdev_launch_descriptor_v0(
        request_id, mf_cuda_global.cdev_session.device_generation, &launch, &descriptor);
    return status == MF_SHARED_SUCCESS ? mf_client_ring_try_submit_v1(submission, &descriptor)
                                       : status;
  }
#endif
  switch (command->kind) {
  case MF_CUDA_COMMAND_ALLOC:
    return mf_client_submit_memory_alloc_v1(submission, request_id, command->target,
                                            command->arguments[0], command->arguments[1],
                                            command->flags);
  case MF_CUDA_COMMAND_FREE:
    return mf_client_submit_memory_free_v1(submission, request_id, command->target,
                                           command->arguments[0]);
  case MF_CUDA_COMMAND_MODULE_LOAD:
    return mf_client_submit_module_load_v1(submission, request_id, command->target,
                                           command->arguments[0], command->flags);
  case MF_CUDA_COMMAND_MODULE_UNLOAD:
    return mf_client_submit_module_unload_v1(submission, request_id,
                                             command->target, command->arguments[0]);
  case MF_CUDA_COMMAND_COPY:
    if (command->flags == MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1 ||
        command->flags == MF_RING_COPY_FLAG_DIRECT_HOST_DESTINATION_V1) {
      return mf_client_submit_direct_host_copy_v1(
          submission, request_id, command->target, command->arguments[0],
          command->arguments[1], command->arguments[2], command->arguments[3], command->flags);
    }
    if (command->flags == MF_RING_COPY_FLAG_REGION_ARGUMENT_BLOCK_V1) {
      return mf_client_submit_copy_region_v1(submission, request_id,
                                             command->target, command->arguments[0]);
    }
    return mf_client_submit_copy_v1(submission, request_id, command->target,
                                    command->arguments[0], command->arguments[1],
                                    command->arguments[2], command->arguments[3], command->flags);
  case MF_CUDA_COMMAND_LAUNCH:
    return mf_client_submit_launch_v1(submission, request_id, command->target,
                                      command->arguments[0], command->arguments[1],
                                      command->arguments[2], command->arguments[3], command->flags);
  case MF_CUDA_COMMAND_EVENT_RECORD:
    return mf_client_submit_event_record_v1(submission, request_id, command->target,
                                            command->arguments[0], command->arguments[1],
                                            command->flags);
  case MF_CUDA_COMMAND_EVENT_WAIT:
    return mf_client_submit_event_wait_v1(submission, request_id, command->target,
                                          command->arguments[0], command->arguments[1],
                                          command->flags);
  case MF_CUDA_COMMAND_QUEUE_SYNC:
    return mf_client_submit_queue_control_v1(submission,
                                             MF_RING_OPCODE_QUEUE_SYNCHRONIZE, request_id,
                                             command->arguments[0], command->flags);
  }
  return MF_SHARED_INVALID_ARGUMENT;
}

static void mf_cuda_note_submission_locked(const mf_cuda_pending* pending) {
  if (pending->context_index != MF_CUDA_INDEX_NONE) {
    mf_cuda_object* context = &mf_cuda_global.contexts[pending->context_index];
    if (context->active != UINT32_C(0) && context->generation == pending->context_generation) {
      context->last_request = pending->request_id;
      if (pending->stream_index == MF_CUDA_INDEX_NONE &&
          pending->stream_generation == UINT32_C(0)) {
        context->default_stream_last_request = pending->request_id;
      } else if (pending->stream_index == MF_CUDA_INDEX_NONE) {
        mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(0));
        if (state != (mf_cuda_tls_state*)0) {
          mf_cuda_tls_default_stream* default_stream =
              &state->default_streams[pending->context_index];
          if (default_stream->context_generation == pending->context_generation &&
              default_stream->stream_generation == pending->stream_generation) {
            default_stream->last_request = pending->request_id;
          }
        }
      }
    }
  }
  if (pending->stream_index != MF_CUDA_INDEX_NONE) {
    mf_cuda_object* stream = &mf_cuda_global.streams[pending->stream_index];
    if (stream->active != UINT32_C(0) && stream->generation == pending->stream_generation) {
      stream->last_request = pending->request_id;
    }
  }
}

static CUresult mf_cuda_finish_pending_locked(mf_cuda_pending* pending,
                                              mf_client_completion_v1* completion) {
  CUresult result = mf_cuda_status(completion->status);
  if (result == CUDA_SUCCESS && pending->kind == (uint32_t)MF_CUDA_PENDING_COPY &&
      pending->host_destination != (void*)0) {
    if (mf_cuda_global.transport.read_object != (void*)0) {
      result = mf_cuda_status(mf_cuda_global.transport.read_object(
          mf_cuda_global.transport.control_context, pending->host_id, pending->host_generation,
          UINT64_C(0), (uint8_t*)pending->host_destination, pending->host_byte_count));
    } else if (pending->host_payload.mapping != (void*)0 &&
               pending->host_payload.mapping_size == pending->host_byte_count &&
               pending->host_byte_count <= (uint64_t)SIZE_MAX) {
      (void)memcpy(pending->host_destination, pending->host_payload.mapping,
                   (size_t)pending->host_byte_count);
    } else {
      result = CUDA_ERROR_NOT_SUPPORTED;
    }
  }
  if (pending->host_id != UINT64_C(0)) {
    const CUresult release_result = mf_cuda_control_locked(
        MF_CLIENT_CONTROL_HOST_MEMORY_RELEASE_V1, UINT16_C(0), pending->host_id,
        pending->host_generation, (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
    if (result == CUDA_SUCCESS) {
      result = release_result;
    }
  }
  if (pending->argument_id != UINT64_C(0) && pending->argument_cached == UINT32_C(0)) {
    const CUresult release_result = mf_cuda_control_locked(
        MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, UINT16_C(0), pending->argument_id,
        pending->argument_generation, (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
    if (result == CUDA_SUCCESS) {
      result = release_result;
    }
  }
  if (pending->host_payload.mapping != (void*)0 || pending->host_payload.owned_fd >= 0) {
    mf_client_payload_close_v1(&pending->host_payload);
  }
  if (pending->kind == (uint32_t)MF_CUDA_PENDING_EVENT_RECORD &&
      pending->event_index != MF_CUDA_INDEX_NONE) {
    mf_cuda_object* event = &mf_cuda_global.events[pending->event_index];
    if (event->active != UINT32_C(0) && event->generation == pending->event_generation &&
        event->last_request == pending->request_id) {
      if (result == CUDA_SUCCESS && completion->timeline_value == UINT64_C(0)) {
        result = CUDA_ERROR_UNKNOWN;
      }
      if (result == CUDA_SUCCESS) {
        event->size = completion->timeline_value;
      }
      event->completion_status = (int32_t)result;
      event->aux = UINT32_C(2);
    }
  }
  mf_cuda_record_async_error_locked(pending, result);
  return result;
}

static int mf_cuda_pending_slot_for_request(uint64_t request_id, uint32_t* out_index,
                                            uint64_t* out_tagged_state) {
  const uint32_t h = (uint32_t)(request_id & (uint64_t)(MF_CUDA_PENDING_CAPACITY - UINT32_C(1)));
  const int16_t fast_slot =
      atomic_load_explicit(&mf_cuda_global.pending_req_slot[h], memory_order_acquire);
  if (fast_slot >= 0 && (uint32_t)fast_slot < MF_CUDA_PENDING_CAPACITY) {
    const mf_cuda_pending_slot* slot = &mf_cuda_global.pending[(uint32_t)fast_slot];
    const uint64_t tagged_state = mf_atomic_load_u64_acquire(&slot->tagged_state);
    const uint32_t state = mf_cuda_pending_state(tagged_state);
    if (state != MF_CUDA_PENDING_STATE_FREE && state != MF_CUDA_PENDING_STATE_PREPARING &&
        mf_atomic_load_u64_acquire(&slot->request_id) == request_id) {
      *out_index = (uint32_t)fast_slot;
      *out_tagged_state = tagged_state;
      return 1;
    }
  }
  {
    const uint32_t bound =
        atomic_load_explicit(&mf_cuda_global.pending_bound, memory_order_acquire);
    uint32_t index = UINT32_C(0);
    for (index = UINT32_C(0); index < bound; ++index) {
      const mf_cuda_pending_slot* slot = &mf_cuda_global.pending[index];
      const uint64_t tagged_state = mf_atomic_load_u64_acquire(&slot->tagged_state);
      const uint32_t state = mf_cuda_pending_state(tagged_state);
      if (state != MF_CUDA_PENDING_STATE_FREE && state != MF_CUDA_PENDING_STATE_PREPARING &&
          mf_atomic_load_u64_acquire(&slot->request_id) == request_id) {
        *out_index = index;
        *out_tagged_state = tagged_state;
        return 1;
      }
    }
  }
  return 0;
}

static CUresult mf_cuda_process_ready_context_locked(uint32_t context_index,
                                                     uint32_t context_generation) {
  if (context_index < MF_CUDA_OBJECT_CAPACITY) {
    const uint64_t context_key = mf_cuda_pending_context_key(context_index, context_generation);
    for (;;) {
      const int16_t head = mf_cuda_global.ctx_pending_head[context_index];
      if (head < 0 || (uint32_t)head >= MF_CUDA_PENDING_CAPACITY) {
        return CUDA_SUCCESS;
      }
      {
        mf_cuda_pending_slot* slot = &mf_cuda_global.pending[(uint32_t)head];
        uint64_t tagged_state = mf_atomic_load_u64_acquire(&slot->tagged_state);
        if (mf_atomic_load_u64_acquire(&slot->context_key) != context_key ||
            mf_cuda_pending_state(tagged_state) != MF_CUDA_PENDING_STATE_COMPLETION_READY) {
          return CUDA_SUCCESS;
        }
        {
          const uint64_t tag = mf_cuda_pending_tag(tagged_state);
          const uint64_t finalizing = mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_FINALIZING);
          CUresult result = CUDA_SUCCESS;
          if (!mf_atomic_compare_exchange_u64_seq_cst(&slot->tagged_state, &tagged_state,
                                                      finalizing)) {
            continue;
          }
          (void)atomic_fetch_sub_explicit(&mf_cuda_global.completion_ready_count, UINT32_C(1),
                                          memory_order_acq_rel);
          {
            const int16_t next = slot->ctx_next_slot;
            mf_cuda_global.ctx_pending_head[context_index] = next;
            if (next < 0) {
              mf_cuda_global.ctx_pending_tail[context_index] = (int16_t)-1;
            }
            slot->ctx_next_slot = (int16_t)-1;
          }
          result = mf_cuda_finish_pending_locked(&slot->pending, &slot->completion);
          if (slot->pending.synchronous != UINT32_C(0)) {
            slot->completion_result = (int32_t)result;
            mf_atomic_store_u64_release(
                &slot->tagged_state,
                mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_COMPLETED));
          } else {
            mf_cuda_pending_release_slot(slot, tag, UINT32_C(0));
          }
        }
      }
    }
  }
  for (;;) {
    const uint64_t context_key = mf_cuda_pending_context_key(context_index, context_generation);
    const uint32_t bound =
        atomic_load_explicit(&mf_cuda_global.pending_bound, memory_order_acquire);
    uint64_t first_request = UINT64_MAX;
    uint64_t first_tagged_state = UINT64_C(0);
    uint32_t first_index = MF_CUDA_PENDING_CAPACITY;
    uint32_t index = UINT32_C(0);
    for (index = UINT32_C(0); index < bound; ++index) {
      const mf_cuda_pending_slot* slot = &mf_cuda_global.pending[index];
      const uint64_t tagged_state = mf_atomic_load_u64_acquire(&slot->tagged_state);
      const uint32_t state = mf_cuda_pending_state(tagged_state);
      if (state == MF_CUDA_PENDING_STATE_FREE || state == MF_CUDA_PENDING_STATE_PREPARING ||
          mf_atomic_load_u64_acquire(&slot->context_key) != context_key ||
          mf_atomic_load_u64_acquire(&slot->request_id) >= first_request) {
        continue;
      }
      first_request = mf_atomic_load_u64_acquire(&slot->request_id);
      first_tagged_state = tagged_state;
      first_index = index;
    }
    if (first_index == MF_CUDA_PENDING_CAPACITY ||
        mf_cuda_pending_state(first_tagged_state) != MF_CUDA_PENDING_STATE_COMPLETION_READY) {
      return CUDA_SUCCESS;
    }
    {
      mf_cuda_pending_slot* slot = &mf_cuda_global.pending[first_index];
      const uint64_t tag = mf_cuda_pending_tag(first_tagged_state);
      const uint64_t finalizing = mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_FINALIZING);
      CUresult result = CUDA_SUCCESS;
      if (!mf_atomic_compare_exchange_u64_seq_cst(&slot->tagged_state, &first_tagged_state,
                                                  finalizing)) {
        continue;
      }
      (void)atomic_fetch_sub_explicit(&mf_cuda_global.completion_ready_count, UINT32_C(1),
                                      memory_order_acq_rel);
      result = mf_cuda_finish_pending_locked(&slot->pending, &slot->completion);
      if (slot->pending.synchronous != UINT32_C(0)) {
        slot->completion_result = (int32_t)result;
        mf_atomic_store_u64_release(&slot->tagged_state,
                                    mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_COMPLETED));
      } else {
        mf_cuda_pending_release_slot(slot, tag, UINT32_C(0));
      }
    }
  }
}

static CUresult mf_cuda_process_ready_locked(void) {
  mf_cuda_tls_state* thread = mf_cuda_thread_state(UINT32_C(0));
  CUresult first_result = CUDA_SUCCESS;
  if (atomic_load_explicit(&mf_cuda_global.completion_ready_count, memory_order_acquire) ==
          UINT32_C(0) ||
      mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0)) {
    return CUDA_SUCCESS;
  }
  if (thread != (mf_cuda_tls_state*)0 && thread->lock_depth != UINT32_C(0)) {
    uint32_t context_index = UINT32_C(0);
    const uint32_t bound = mf_cuda_global.locked_gate_bound;
    for (context_index = UINT32_C(0); context_index < bound; ++context_index) {
      const mf_cuda_object* context = &mf_cuda_global.contexts[context_index];
      const CUresult result = mf_cuda_process_ready_context_locked(
          context_index, context->active != UINT32_C(0) ? context->generation : UINT32_C(0));
      if (first_result == CUDA_SUCCESS && result != CUDA_SUCCESS) {
        first_result = result;
      }
      if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0)) {
        return first_result;
      }
    }
    if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) != UINT32_C(0)) {
      const CUresult result = mf_cuda_process_ready_context_locked(MF_CUDA_INDEX_NONE, UINT32_C(0));
      if (first_result == CUDA_SUCCESS && result != CUDA_SUCCESS) {
        first_result = result;
      }
    }
    return first_result;
  }
  if (thread == (mf_cuda_tls_state*)0 || thread->queue_context_index == MF_CUDA_INDEX_NONE) {
    do { if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_INVALID_CONTEXT %s:%d\n", __func__, __LINE__); } return CUDA_ERROR_INVALID_CONTEXT; } while (0);
  }
  return mf_cuda_process_ready_context_locked(
      thread->queue_context_index, mf_cuda_global.contexts[thread->queue_context_index].generation);
}

static uint32_t mf_cuda_earliest_pending_transport_locked(void) {
  uint64_t first_request = UINT64_MAX;
  uint32_t transport = MF_CUDA_SUBMISSION_UNIX;
  uint32_t index = UINT32_C(0);
  if (mf_cuda_global.cdev_active == UINT32_C(0)) {
    return MF_CUDA_SUBMISSION_UNIX;
  }
  for (index = UINT32_C(0); index < MF_CUDA_PENDING_CAPACITY; ++index) {
    const mf_cuda_pending_slot* slot = &mf_cuda_global.pending[index];
    const uint64_t tagged_state = mf_atomic_load_u64_acquire(&slot->tagged_state);
    const uint32_t state = mf_cuda_pending_state(tagged_state);
    const uint64_t request_id = mf_atomic_load_u64_acquire(&slot->request_id);
    if (state == MF_CUDA_PENDING_STATE_FREE || state == MF_CUDA_PENDING_STATE_PREPARING ||
        request_id == UINT64_C(0) || request_id >= first_request) {
      continue;
    }
    first_request = request_id;
    transport = slot->pending.submission_transport;
  }
  return transport;
}

static CUresult mf_cuda_consume_one_locked(uint32_t blocking,
                                           mf_client_completion_v1* out_completion,
                                           CUresult* out_result, uint32_t* out_consumed) {
  mf_client_completion_v1 completion;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  uint64_t wait_deadline_ns = UINT64_C(0);
  uint64_t tagged_state = UINT64_C(0);
  uint32_t pending_index = MF_CUDA_PENDING_CAPACITY;
  *out_consumed = UINT32_C(0);
  {
    const CUresult transport_error =
        (CUresult)mf_atomic_load_u32_acquire(&mf_cuda_global.transport_error);
    if (transport_error != CUDA_SUCCESS) {
      return transport_error;
    }
  }
  for (;;) {
    if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0)) {
      return CUDA_ERROR_NOT_READY;
    }
    status = MF_SHARED_WOULD_BLOCK;
#if METAFLUX_PROVIDER_CDEV
    if (mf_cuda_global.cdev_active != UINT32_C(0)) {
      status = mf_client_try_consume_completion_v1(&mf_cuda_global.cdev_session.completion,
                                                   &completion);
    }
#endif
    if (status == MF_SHARED_WOULD_BLOCK) {
      status = mf_client_try_consume_completion_v1(&mf_cuda_global.completion, &completion);
    }
    if (status == MF_SHARED_SUCCESS) {
      break;
    }
    if (status != MF_SHARED_WOULD_BLOCK) {
      mf_atomic_store_u32_release(&mf_cuda_global.transport_error,
                                  (uint32_t)mf_cuda_status(status));
      mf_cuda_abandon_pending_locked();
      return (CUresult)mf_atomic_load_u32_acquire(&mf_cuda_global.transport_error);
    }
    if (blocking == MF_CUDA_CONSUME_NONBLOCKING) {
      return CUDA_ERROR_NOT_READY;
    }
    if (blocking == MF_CUDA_CONSUME_BLOCKING_COOPERATIVE) {
      status = mf_cuda_wait_ring_locked(
          mf_cuda_completion_ring_for_transport_locked(
              mf_cuda_earliest_pending_transport_locked()),
          UINT32_C(1), wait_deadline_ns);
      if (status == MF_SHARED_RETRY && wait_deadline_ns == UINT64_C(0)) {
        const mf_shared_status_v1 dl_status = mf_cuda_wait_deadline(
            MF_CUDA_WAIT_NS - MF_CUDA_WAIT_SLICE_NS, &wait_deadline_ns);
        if (dl_status != MF_SHARED_SUCCESS) {
          return mf_cuda_status(dl_status);
        }
      }
    } else {
      status = mf_client_ring_wait_readable_v1(
          mf_cuda_completion_ring_for_transport_locked(
              mf_cuda_earliest_pending_transport_locked()),
          MF_CUDA_WAIT_NS);
    }
    if (status != MF_SHARED_SUCCESS && status != MF_SHARED_RETRY) {
      mf_atomic_store_u32_release(&mf_cuda_global.transport_error,
                                  (uint32_t)mf_cuda_status(status));
      mf_cuda_abandon_pending_locked();
      return (CUresult)mf_atomic_load_u32_acquire(&mf_cuda_global.transport_error);
    }
  }
  if (!mf_cuda_pending_slot_for_request(completion.request_id, &pending_index, &tagged_state) ||
      mf_cuda_pending_state(tagged_state) != MF_CUDA_PENDING_STATE_SUBMITTED) {
    mf_atomic_store_u32_release(&mf_cuda_global.transport_error, (uint32_t)CUDA_ERROR_UNKNOWN);
    mf_cuda_abandon_pending_locked();
    return CUDA_ERROR_UNKNOWN;
  }
  {
    mf_cuda_pending_slot* slot = &mf_cuda_global.pending[pending_index];
    const uint64_t tag = mf_cuda_pending_tag(tagged_state);
    const uint64_t completing = mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_COMPLETING);
    const uint32_t slot_ci = slot->pending.context_index;
    mf_cuda_tls_state* thread = mf_cuda_thread_state(UINT32_C(0));
    const int caller_owns_ctx =
        (thread != (mf_cuda_tls_state*)0 &&
         (thread->lock_depth != UINT32_C(0) ||
          (slot_ci < MF_CUDA_OBJECT_CAPACITY && thread->queue_context_index == slot_ci)))
            ? 1
            : 0;
    if (!mf_atomic_compare_exchange_u64_seq_cst(&mf_cuda_global.pending[pending_index].tagged_state,
                                                &tagged_state, completing)) {
      mf_atomic_store_u32_release(&mf_cuda_global.transport_error, (uint32_t)CUDA_ERROR_UNKNOWN);
      mf_cuda_abandon_pending_locked();
      return CUDA_ERROR_UNKNOWN;
    }
    if (caller_owns_ctx != 0 && slot_ci < MF_CUDA_OBJECT_CAPACITY &&
        mf_cuda_global.ctx_pending_head[slot_ci] == (int16_t)pending_index) {
      /* O(1) in-order completion fast path: finalize & release immediately without ring scan. */
      const int16_t next = slot->ctx_next_slot;
      CUresult finish_res = CUDA_SUCCESS;
      mf_cuda_global.ctx_pending_head[slot_ci] = next;
      if (next < 0) {
        mf_cuda_global.ctx_pending_tail[slot_ci] = (int16_t)-1;
      }
      slot->ctx_next_slot = (int16_t)-1;
      mf_atomic_store_u64_release(&slot->tagged_state,
                                  mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_FINALIZING));
      finish_res = mf_cuda_finish_pending_locked(&slot->pending, &completion);
      if (slot->pending.synchronous != UINT32_C(0)) {
        slot->completion = completion;
        slot->completion_result = (int32_t)finish_res;
        mf_atomic_store_u64_release(&slot->tagged_state,
                                    mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_COMPLETED));
      } else {
        mf_cuda_pending_release_slot(slot, tag, UINT32_C(0));
      }
      *out_completion = completion;
      *out_result = mf_cuda_status(completion.status);
      *out_consumed = UINT32_C(1);
      if (atomic_load_explicit(&mf_cuda_global.completion_ready_count, memory_order_acquire) !=
          UINT32_C(0)) {
        return mf_cuda_process_ready_locked();
      }
      return CUDA_SUCCESS;
    }
    slot->completion = completion;
    (void)atomic_fetch_add_explicit(&mf_cuda_global.completion_ready_count, UINT32_C(1),
                                    memory_order_acq_rel);
    mf_atomic_store_u64_release(&slot->tagged_state,
                                mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_COMPLETION_READY));
  }
  *out_completion = completion;
  *out_result = mf_cuda_status(completion.status);
  *out_consumed = UINT32_C(1);
  return mf_cuda_process_ready_locked();
}

static void mf_cuda_pending_flush_batch_released(uint32_t* batch_released, int single_ctx,
                                                 uint32_t min_freed_slot) {
  const uint32_t n = *batch_released;
  if (n != UINT32_C(0)) {
    *batch_released = UINT32_C(0);
    if (single_ctx != 0) {
      const uint32_t cur = mf_atomic_load_u32_relaxed(&mf_cuda_global.pending_count);
      const uint32_t rem = cur >= n ? (cur - n) : UINT32_C(0);
      mf_atomic_store_u32_release(&mf_cuda_global.pending_count, rem);
      if (rem == UINT32_C(0)) {
        atomic_store_explicit(&mf_cuda_global.pending_slot_hint, UINT32_C(0), memory_order_relaxed);
      } else if (min_freed_slot < MF_CUDA_PENDING_CAPACITY) {
        const uint32_t cur_hint =
            atomic_load_explicit(&mf_cuda_global.pending_slot_hint, memory_order_relaxed);
        if (min_freed_slot < cur_hint) {
          atomic_store_explicit(&mf_cuda_global.pending_slot_hint, min_freed_slot,
                                memory_order_relaxed);
        }
      }
    } else if (mf_atomic_fetch_sub_u32_acq_rel(&mf_cuda_global.pending_count, n) == n) {
      atomic_store_explicit(&mf_cuda_global.pending_slot_hint, UINT32_C(0), memory_order_relaxed);
    }
  }
}

CUresult mf_cuda_poll_locked(void) {
  CUresult result = mf_cuda_process_ready_locked();
  if (result != CUDA_SUCCESS) {
    return result;
  }
#if METAFLUX_PROVIDER_CDEV
  if (mf_cuda_global.cdev_active == UINT32_C(0))
#endif
  {
    const CUresult transport_error =
        (CUresult)mf_atomic_load_u32_acquire(&mf_cuda_global.transport_error);
    if (transport_error != CUDA_SUCCESS) {
      return transport_error;
    }
    if (mf_cuda_global.completion.header != (mf_ring_header_v1*)0) {
      mf_cuda_tls_state* const thread = mf_cuda_thread_state(UINT32_C(0));
      const uint32_t thread_lock_depth =
          thread != (mf_cuda_tls_state*)0 ? thread->lock_depth : UINT32_C(0);
      const uint32_t thread_qctx =
          thread != (mf_cuda_tls_state*)0 ? thread->queue_context_index : MF_CUDA_INDEX_NONE;
      const int single_ctx =
          (mf_atomic_load_u32_relaxed(&mf_cuda_global.context_gate_bound) <= UINT32_C(1)) ? 1 : 0;
      for (;;) {
        mf_ring_descriptor_v1 descs[32];
        uint32_t n_consumed = UINT32_C(0);
        uint32_t batch_released = UINT32_C(0);
        uint32_t min_freed_slot = MF_CUDA_PENDING_CAPACITY;
        mf_shared_status_v1 status = MF_SHARED_SUCCESS;
        if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0)) {
          return CUDA_SUCCESS;
        }
        status = mf_client_ring_try_consume_batch_v1(&mf_cuda_global.completion, descs,
                                                     UINT32_C(32), &n_consumed);
        if (status == MF_SHARED_WOULD_BLOCK || n_consumed == UINT32_C(0)) {
          return CUDA_SUCCESS;
        }
        if (status != MF_SHARED_SUCCESS) {
          mf_atomic_store_u32_release(&mf_cuda_global.transport_error,
                                      (uint32_t)mf_cuda_status(status));
          mf_cuda_abandon_pending_locked();
          return (CUresult)mf_atomic_load_u32_acquire(&mf_cuda_global.transport_error);
        }
        for (uint32_t di = UINT32_C(0); di < n_consumed; ++di) {
          const mf_ring_descriptor_v1* d = &descs[di];
          uint32_t pending_index = MF_CUDA_PENDING_CAPACITY;
          uint64_t tagged_state = UINT64_C(0);
          if (d->opcode != MF_RING_OPCODE_COMPLETION || d->request_id == UINT64_C(0)) {
            mf_cuda_pending_flush_batch_released(&batch_released, single_ctx, min_freed_slot);
            mf_atomic_store_u32_release(&mf_cuda_global.transport_error,
                                        (uint32_t)mf_cuda_status(MF_SHARED_MALFORMED));
            mf_cuda_abandon_pending_locked();
            return (CUresult)mf_atomic_load_u32_acquire(&mf_cuda_global.transport_error);
          }
          if (!mf_cuda_pending_slot_for_request(d->request_id, &pending_index, &tagged_state) ||
              mf_cuda_pending_state(tagged_state) != MF_CUDA_PENDING_STATE_SUBMITTED) {
            mf_cuda_pending_flush_batch_released(&batch_released, single_ctx, min_freed_slot);
            mf_atomic_store_u32_release(&mf_cuda_global.transport_error,
                                        (uint32_t)CUDA_ERROR_UNKNOWN);
            mf_cuda_abandon_pending_locked();
            return CUDA_ERROR_UNKNOWN;
          }
          {
            mf_cuda_pending_slot* slot = &mf_cuda_global.pending[pending_index];
            const uint64_t tag = mf_cuda_pending_tag(tagged_state);
            const uint32_t slot_ci = slot->pending.context_index;
            const int caller_owns_ctx =
                (thread_lock_depth != UINT32_C(0) ||
                 (slot_ci < MF_CUDA_OBJECT_CAPACITY && thread_qctx == slot_ci))
                    ? 1
                    : 0;
            if (caller_owns_ctx != 0 && slot_ci < MF_CUDA_OBJECT_CAPACITY &&
                mf_cuda_global.ctx_pending_head[slot_ci] == (int16_t)pending_index &&
                slot->pending.synchronous == UINT32_C(0) &&
                (int32_t)(uint32_t)d->arguments[0] == MF_SHARED_SUCCESS &&
                slot->pending.kind == (uint32_t)MF_CUDA_PENDING_LAUNCH &&
                slot->pending.argument_cached != UINT32_C(0) &&
                slot->pending.host_id == UINT64_C(0) &&
                slot->pending.host_payload.owned_fd < 0 &&
                slot->pending.host_payload.mapping == (void*)0 &&
                slot->pending.memory_count > UINT32_C(0) &&
                slot->pending.memory_count <= MF_CUDA_LAUNCH_BUFFER_CAPACITY) {
              const uint64_t finalizing =
                  mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_FINALIZING);
              if (single_ctx != 0) {
                mf_atomic_store_u64_release(&slot->tagged_state, finalizing);
              } else if (!mf_atomic_compare_exchange_u64_seq_cst(&slot->tagged_state, &tagged_state,
                                                                 finalizing)) {
                mf_cuda_pending_flush_batch_released(&batch_released, single_ctx, min_freed_slot);
                mf_atomic_store_u32_release(&mf_cuda_global.transport_error,
                                            (uint32_t)CUDA_ERROR_UNKNOWN);
                mf_cuda_abandon_pending_locked();
                return CUDA_ERROR_UNKNOWN;
              }
              {
                const int16_t next = slot->ctx_next_slot;
                mf_cuda_global.ctx_pending_head[slot_ci] = next;
                if (next < 0) {
                  mf_cuda_global.ctx_pending_tail[slot_ci] = (int16_t)-1;
                }
                slot->ctx_next_slot = (int16_t)-1;
              }
              {
                const uint32_t h =
                    (uint32_t)(d->request_id & (uint64_t)(MF_CUDA_PENDING_CAPACITY - UINT32_C(1)));
                if (atomic_load_explicit(&mf_cuda_global.pending_req_slot[h],
                                         memory_order_relaxed) == (int16_t)pending_index) {
                  atomic_store_explicit(&mf_cuda_global.pending_req_slot[h], (int16_t)-1,
                                        memory_order_relaxed);
                }
              }
              {
                const uint32_t mc = slot->pending.memory_count;
                for (uint32_t mi = UINT32_C(0); mi < mc; ++mi) {
                  slot->pending.memory_indices[mi] = MF_CUDA_INDEX_NONE;
                }
              }
              slot->pending.argument_id = UINT64_C(0);
              slot->pending.argument_generation = UINT64_C(0);
              slot->pending.request_id = UINT64_C(0);
              slot->pending.kind = (uint32_t)MF_CUDA_PENDING_GENERIC;
              slot->pending.defer_error = UINT32_C(0);
              slot->pending.argument_cached = UINT32_C(0);
              slot->pending.synchronous = UINT32_C(0);
              slot->pending.memory_count = UINT32_C(0);
              slot->completion_result = (int32_t)CUDA_SUCCESS;
              mf_atomic_store_u64_relaxed(&slot->request_id, UINT64_C(0));
              mf_atomic_store_u64_relaxed(&slot->context_key, UINT64_C(0));
              mf_atomic_store_u64_release(&slot->tagged_state,
                                          mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_FREE));
              if (pending_index < min_freed_slot) {
                min_freed_slot = pending_index;
              }
              batch_released += UINT32_C(1);
              continue;
            }
            mf_cuda_pending_flush_batch_released(&batch_released, single_ctx, min_freed_slot);
            min_freed_slot = MF_CUDA_PENDING_CAPACITY;
            {
              mf_client_completion_v1 completion;
              const uint64_t completing =
                  mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_COMPLETING);
              completion.request_id = d->request_id;
              completion.status = (int32_t)(uint32_t)d->arguments[0];
              completion.flags = d->flags;
              completion.result_id = d->target_id;
              completion.result_generation = d->arguments[1];
              completion.timeline_value = d->arguments[2];
              completion.detail = d->arguments[3];
              if (!mf_atomic_compare_exchange_u64_seq_cst(&slot->tagged_state, &tagged_state,
                                                          completing)) {
                mf_atomic_store_u32_release(&mf_cuda_global.transport_error,
                                            (uint32_t)CUDA_ERROR_UNKNOWN);
                mf_cuda_abandon_pending_locked();
                return CUDA_ERROR_UNKNOWN;
              }
              if (caller_owns_ctx != 0 && slot_ci < MF_CUDA_OBJECT_CAPACITY &&
                  mf_cuda_global.ctx_pending_head[slot_ci] == (int16_t)pending_index) {
                const int16_t next = slot->ctx_next_slot;
                CUresult finish_res = CUDA_SUCCESS;
                mf_cuda_global.ctx_pending_head[slot_ci] = next;
                if (next < 0) {
                  mf_cuda_global.ctx_pending_tail[slot_ci] = (int16_t)-1;
                }
                slot->ctx_next_slot = (int16_t)-1;
                mf_atomic_store_u64_release(
                    &slot->tagged_state,
                    mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_FINALIZING));
                finish_res = mf_cuda_finish_pending_locked(&slot->pending, &completion);
                if (slot->pending.synchronous != UINT32_C(0)) {
                  slot->completion = completion;
                  slot->completion_result = (int32_t)finish_res;
                  mf_atomic_store_u64_release(
                      &slot->tagged_state,
                      mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_COMPLETED));
                } else {
                  mf_cuda_pending_release_slot(slot, tag, UINT32_C(0));
                }
              } else {
                slot->completion = completion;
                (void)atomic_fetch_add_explicit(&mf_cuda_global.completion_ready_count, UINT32_C(1),
                                                memory_order_acq_rel);
                mf_atomic_store_u64_release(
                    &slot->tagged_state,
                    mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_COMPLETION_READY));
              }
            }
          }
        }
        mf_cuda_pending_flush_batch_released(&batch_released, single_ctx, min_freed_slot);
        if (atomic_load_explicit(&mf_cuda_global.completion_ready_count, memory_order_acquire) !=
            UINT32_C(0)) {
          result = mf_cuda_process_ready_locked();
          if (result != CUDA_SUCCESS) {
            return result;
          }
        }
        if (n_consumed < UINT32_C(32)) {
          return CUDA_SUCCESS;
        }
      }
    }
  }
  for (;;) {
    mf_client_completion_v1 completion;
    CUresult completion_result = CUDA_SUCCESS;
    uint32_t consumed = UINT32_C(0);
    result = mf_cuda_consume_one_locked(MF_CUDA_CONSUME_NONBLOCKING, &completion,
                                        &completion_result, &consumed);
    if (result == CUDA_ERROR_NOT_READY) {
      return CUDA_SUCCESS;
    }
    if (result != CUDA_SUCCESS) {
      return result;
    }
    (void)completion;
    (void)completion_result;
    if (consumed == UINT32_C(0)) {
      return CUDA_SUCCESS;
    }
  }
}

CUresult mf_cuda_drain_pending_below_locked(uint32_t target_count) {
  CUresult result = mf_cuda_poll_locked();
  while (result == CUDA_SUCCESS &&
         mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) >= target_count) {
    mf_client_completion_v1 completion;
    CUresult completion_result = CUDA_SUCCESS;
    uint32_t consumed = UINT32_C(0);
    result = mf_cuda_consume_one_locked(MF_CUDA_CONSUME_BLOCKING_LOCKED, &completion,
                                        &completion_result, &consumed);
    (void)completion;
    (void)completion_result;
    if (result == CUDA_ERROR_NOT_READY || consumed == UINT32_C(0)) {
      result = CUDA_SUCCESS;
      break;
    }
    if (result == CUDA_SUCCESS) {
      result = mf_cuda_poll_locked();
    }
  }
  return result;
}

static CUresult mf_cuda_claim_pending_slot(mf_cuda_pending_slot** out_slot, uint64_t* out_tag) {
  const uint32_t hint =
      atomic_load_explicit(&mf_cuda_global.pending_slot_hint, memory_order_relaxed) %
      MF_CUDA_PENDING_CAPACITY;
  uint32_t probe = UINT32_C(0);
  for (probe = UINT32_C(0); probe < MF_CUDA_PENDING_CAPACITY; ++probe) {
    const uint32_t index = (hint + probe) % MF_CUDA_PENDING_CAPACITY;
    mf_cuda_pending_slot* slot = &mf_cuda_global.pending[index];
    uint64_t tagged_state = mf_atomic_load_u64_acquire(&slot->tagged_state);
    const uint64_t old_tag = mf_cuda_pending_tag(tagged_state);
    uint64_t new_tag = UINT64_C(0);
    uint64_t preparing = UINT64_C(0);
    if (mf_cuda_pending_state(tagged_state) != MF_CUDA_PENDING_STATE_FREE ||
        old_tag >= MF_CUDA_PENDING_TAG_MAX) {
      continue;
    }
    new_tag = old_tag + UINT64_C(1);
    preparing = mf_cuda_pending_pack(new_tag, MF_CUDA_PENDING_STATE_PREPARING);
    if (!mf_atomic_compare_exchange_u64_seq_cst(&slot->tagged_state, &tagged_state, preparing)) {
      continue;
    }
    atomic_store_explicit(&mf_cuda_global.pending_slot_hint,
                          (index + UINT32_C(1)) % MF_CUDA_PENDING_CAPACITY,
                          memory_order_relaxed);
    mf_cuda_raise_bound(&mf_cuda_global.pending_bound, index + UINT32_C(1));
    (void)mf_atomic_fetch_add_u32_acq_rel(&mf_cuda_global.pending_count, UINT32_C(1));
    *out_slot = slot;
    *out_tag = new_tag;
    return CUDA_SUCCESS;
  }
  return CUDA_ERROR_OUT_OF_MEMORY;
}

CUresult mf_cuda_enqueue_locked(const mf_cuda_command* command, mf_cuda_pending* pending,
                                       uint64_t* out_request_id) {
  uint64_t request_id = UINT64_C(0);
  uint64_t wait_deadline_ns = UINT64_C(0);
  uint64_t pending_tag = UINT64_C(0);
  mf_cuda_pending_slot* slot = (mf_cuda_pending_slot*)0;
  uint32_t slot_index = MF_CUDA_PENDING_CAPACITY;
  int ctx_linked = 0;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  CUresult result = (CUresult)mf_atomic_load_u32_acquire(&mf_cuda_global.transport_error);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  {
    const uint32_t pending_count = mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count);
    if (pending_count >= (MF_CUDA_PENDING_CAPACITY / UINT32_C(2)) ||
        atomic_load_explicit(&mf_cuda_global.completion_ready_count, memory_order_acquire) !=
            UINT32_C(0) ||
        mf_cuda_completion_ring_should_poll_on_enqueue_locked(pending_count) != 0) {
      result = mf_cuda_poll_locked();
      if (result != CUDA_SUCCESS) {
        return result;
      }
    }
  }
  result = mf_cuda_claim_pending_slot(&slot, &pending_tag);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  slot_index = (uint32_t)(slot - mf_cuda_global.pending);
  result = mf_cuda_next_request_locked(&request_id);
  if (result != CUDA_SUCCESS) {
    goto done;
  }
  pending->request_id = request_id;
  pending->submission_transport = mf_cuda_command_uses_cdev_locked(command) != 0
                                      ? MF_CUDA_SUBMISSION_CDEV
                                      : MF_CUDA_SUBMISSION_UNIX;
  pending->synchronous = pending->defer_error == UINT32_C(0) ? UINT32_C(1) : UINT32_C(0);
  if (pending->kind == (uint32_t)MF_CUDA_PENDING_LAUNCH &&
      pending->host_id == UINT64_C(0) && pending->host_payload.owned_fd < 0 &&
      pending->memory_count > UINT32_C(0) &&
      pending->memory_count <= MF_CUDA_LAUNCH_BUFFER_CAPACITY) {
    mf_cuda_pending* dst = &slot->pending;
    const uint32_t mc = pending->memory_count;
    dst->host_payload.mapping = (void*)0;
    dst->host_payload.owned_fd = -1;
    dst->host_destination = (void*)0;
    dst->host_byte_count = UINT64_C(0);
    dst->host_id = UINT64_C(0);
    dst->host_generation = UINT64_C(0);
    dst->argument_id = pending->argument_id;
    dst->argument_generation = pending->argument_generation;
    dst->request_id = request_id;
    dst->context_index = pending->context_index;
    dst->context_generation = pending->context_generation;
    dst->stream_index = pending->stream_index;
    dst->stream_generation = pending->stream_generation;
    dst->event_index = pending->event_index;
    dst->event_generation = pending->event_generation;
    dst->module_index = pending->module_index;
    dst->module_generation = pending->module_generation;
    for (uint32_t mi = UINT32_C(0); mi < mc; ++mi) {
      dst->memory_indices[mi] = pending->memory_indices[mi];
      dst->memory_generations[mi] = pending->memory_generations[mi];
    }
    dst->kind = pending->kind;
    dst->defer_error = pending->defer_error;
    dst->argument_cached = pending->argument_cached;
    dst->synchronous = pending->synchronous;
    dst->submission_transport = pending->submission_transport;
    dst->memory_count = mc;
  } else {
    slot->pending = *pending;
  }
  slot->completion_result = (int32_t)CUDA_SUCCESS;
  mf_atomic_store_u64_relaxed(&slot->request_id, request_id);
  mf_atomic_store_u64_relaxed(
      &slot->context_key,
      mf_cuda_pending_context_key(pending->context_index, pending->context_generation));
  {
    const uint32_t h = (uint32_t)(request_id & (uint64_t)(MF_CUDA_PENDING_CAPACITY - UINT32_C(1)));
    atomic_store_explicit(&mf_cuda_global.pending_req_slot[h], (int16_t)slot_index,
                          memory_order_release);
  }
  if (pending->context_index < MF_CUDA_OBJECT_CAPACITY) {
    mf_cuda_ctx_pending_push_locked(pending->context_index, slot_index);
    ctx_linked = 1;
  }
  mf_atomic_store_u64_release(&slot->tagged_state,
                              mf_cuda_pending_pack(pending_tag, MF_CUDA_PENDING_STATE_SUBMITTED));
  for (;;) {
    status = mf_cuda_try_submit_locked(command, request_id);
    if (status != MF_SHARED_WOULD_BLOCK) {
      break;
    }
    result = mf_cuda_poll_locked();
    if (result != CUDA_SUCCESS) {
      goto done;
    }
    if (wait_deadline_ns == UINT64_C(0)) {
      status = mf_cuda_wait_deadline(MF_CUDA_WAIT_NS, &wait_deadline_ns);
      if (status != MF_SHARED_SUCCESS) {
        result = mf_cuda_status(status);
        goto done;
      }
    }
    status = mf_cuda_wait_ring_locked(mf_cuda_submission_ring_locked(command), UINT32_C(0),
                                      wait_deadline_ns);
    if (status != MF_SHARED_SUCCESS && status != MF_SHARED_RETRY) {
      result = mf_cuda_status(status);
      goto done;
    }
  }
  if (status != MF_SHARED_SUCCESS) {
    result = mf_cuda_status(status);
    goto done;
  }
  mf_cuda_note_submission_locked(pending);
  *out_request_id = request_id;
  result = CUDA_SUCCESS;

done:
  if (result != CUDA_SUCCESS && slot != (mf_cuda_pending_slot*)0) {
    uint64_t tagged_state = mf_cuda_pending_pack(
        pending_tag, request_id == UINT64_C(0) ? MF_CUDA_PENDING_STATE_PREPARING
                                               : MF_CUDA_PENDING_STATE_SUBMITTED);
    const uint64_t finalizing = mf_cuda_pending_pack(pending_tag, MF_CUDA_PENDING_STATE_FINALIZING);
    if (mf_atomic_compare_exchange_u64_seq_cst(&slot->tagged_state, &tagged_state, finalizing)) {
      if (ctx_linked != 0) {
        mf_cuda_ctx_pending_unlink_locked(pending->context_index, slot_index);
      }
      mf_cuda_pending_release_slot(slot, pending_tag, UINT32_C(0));
    }
  }
  return result;
}

static CUresult mf_cuda_claim_pending_slot_fast(int single_ctx, mf_cuda_pending_slot** out_slot,
                                                uint64_t* out_tag) {
  if (single_ctx == 0) {
    return mf_cuda_claim_pending_slot(out_slot, out_tag);
  }
  const uint32_t mask = MF_CUDA_PENDING_CAPACITY - UINT32_C(1);
  const uint32_t hint =
      atomic_load_explicit(&mf_cuda_global.pending_slot_hint, memory_order_relaxed) & mask;
  for (uint32_t probe = UINT32_C(0); probe < MF_CUDA_PENDING_CAPACITY; ++probe) {
    const uint32_t index = (hint + probe) & mask;
    mf_cuda_pending_slot* slot = &mf_cuda_global.pending[index];
    const uint64_t tagged_state = mf_atomic_load_u64_relaxed(&slot->tagged_state);
    const uint64_t old_tag = mf_cuda_pending_tag(tagged_state);
    if (mf_cuda_pending_state(tagged_state) != MF_CUDA_PENDING_STATE_FREE ||
        old_tag >= MF_CUDA_PENDING_TAG_MAX) {
      continue;
    }
    const uint64_t new_tag = old_tag + UINT64_C(1);
    mf_atomic_store_u64_release(
        &slot->tagged_state, mf_cuda_pending_pack(new_tag, MF_CUDA_PENDING_STATE_PREPARING));
    atomic_store_explicit(&mf_cuda_global.pending_slot_hint, (index + UINT32_C(1)) & mask,
                          memory_order_relaxed);
    if (index + UINT32_C(1) >
        atomic_load_explicit(&mf_cuda_global.pending_bound, memory_order_relaxed)) {
      atomic_store_explicit(&mf_cuda_global.pending_bound, index + UINT32_C(1),
                            memory_order_release);
    }
    {
      const uint32_t prev_cnt = mf_atomic_load_u32_relaxed(&mf_cuda_global.pending_count);
      mf_atomic_store_u32_release(&mf_cuda_global.pending_count, prev_cnt + UINT32_C(1));
    }
    *out_slot = slot;
    *out_tag = new_tag;
    return CUDA_SUCCESS;
  }
  return CUDA_ERROR_OUT_OF_MEMORY;
}

CUresult mf_cuda_enqueue_launch_fast_locked(
    uint64_t module_remote_id, uint64_t module_remote_gen, uint64_t function_remote_id,
    uint64_t arg_id, uint64_t arg_gen, uint32_t arg_cached, uint32_t context_index,
    mf_cuda_object* context, uint32_t module_index, uint32_t module_generation,
    uint32_t stream_index, uint32_t stream_generation, uint32_t buffer_count,
    const uint32_t* memory_indices, const uint32_t* memory_generations, uint64_t* out_request_id) {
#if METAFLUX_PROVIDER_CDEV
  if (mf_cuda_global.cdev_active != UINT32_C(0)) {
    const mf_cuda_command command = {MF_CUDA_COMMAND_LAUNCH,
                                     module_remote_id,
                                     {module_remote_gen, function_remote_id, arg_id, arg_gen},
                                     UINT32_C(0)};
    mf_cuda_pending pending;
    pending.host_payload.mapping = (void*)0;
    pending.host_payload.owned_fd = -1;
    pending.host_id = UINT64_C(0);
    pending.argument_id = arg_id;
    pending.argument_generation = arg_gen;
    pending.request_id = UINT64_C(0);
    pending.context_index = context_index;
    pending.context_generation = context->generation;
    pending.stream_index = stream_index;
    pending.stream_generation = stream_generation;
    pending.event_index = MF_CUDA_INDEX_NONE;
    pending.event_generation = UINT32_C(0);
    pending.module_index = module_index;
    pending.module_generation = module_generation;
    for (uint32_t pi = UINT32_C(0); pi < buffer_count; ++pi) {
      pending.memory_indices[pi] = memory_indices[pi];
      pending.memory_generations[pi] = memory_generations[pi];
    }
    pending.kind = (uint32_t)MF_CUDA_PENDING_LAUNCH;
    pending.defer_error = UINT32_C(1);
    pending.argument_cached = arg_cached;
    pending.synchronous = UINT32_C(0);
    pending.submission_transport = MF_CUDA_SUBMISSION_CDEV;
    pending.memory_count = buffer_count;
    if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) >=
        MF_CUDA_PENDING_CAPACITY - UINT32_C(16)) {
      CUresult dr = mf_cuda_drain_pending_below_locked(MF_CUDA_PENDING_CAPACITY - UINT32_C(16));
      if (dr != CUDA_SUCCESS) {
        return dr;
      }
    }
    return mf_cuda_enqueue_locked(&command, &pending, out_request_id);
  }
#endif
  uint64_t request_id = UINT64_C(0);
  uint64_t wait_deadline_ns = UINT64_C(0);
  uint64_t pending_tag = UINT64_C(0);
  mf_cuda_pending_slot* slot = (mf_cuda_pending_slot*)0;
  uint32_t slot_index = MF_CUDA_PENDING_CAPACITY;
  int ctx_linked = 0;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  const int single_ctx =
      (mf_atomic_load_u32_relaxed(&mf_cuda_global.context_gate_bound) <= UINT32_C(1)) ? 1 : 0;
  CUresult result = (CUresult)mf_atomic_load_u32_acquire(&mf_cuda_global.transport_error);
  if (__builtin_expect(result != CUDA_SUCCESS, 0)) {
    return result;
  }
  {
    const uint32_t pending_count = mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count);
    if (__builtin_expect(pending_count >= MF_CUDA_PENDING_CAPACITY - UINT32_C(16), 0)) {
      result = mf_cuda_drain_pending_below_locked(MF_CUDA_PENDING_CAPACITY - UINT32_C(16));
      if (result != CUDA_SUCCESS) {
        return result;
      }
    } else if (__builtin_expect(
                   atomic_load_explicit(&mf_cuda_global.completion_ready_count,
                                        memory_order_acquire) != UINT32_C(0) ||
                       mf_cuda_completion_ring_should_poll_on_enqueue_locked(pending_count) != 0 ||
                       (pending_count >= (MF_CUDA_PENDING_CAPACITY / UINT32_C(2)) &&
                        (pending_count & UINT32_C(31)) == UINT32_C(0)),
                   0)) {
      result = mf_cuda_poll_locked();
      if (result != CUDA_SUCCESS) {
        return result;
      }
    }
  }
  result = mf_cuda_claim_pending_slot_fast(single_ctx, &slot, &pending_tag);
  if (__builtin_expect(result != CUDA_SUCCESS, 0)) {
    return result;
  }
  slot_index = (uint32_t)(slot - mf_cuda_global.pending);
  result = mf_cuda_next_request_locked(&request_id);
  if (__builtin_expect(result != CUDA_SUCCESS, 0)) {
    goto fast_done;
  }
  {
    mf_cuda_pending* dst = &slot->pending;
    const uint32_t ctx_gen = context->generation;
    dst->host_payload.mapping = (void*)0;
    dst->host_payload.owned_fd = -1;
    dst->host_destination = (void*)0;
    dst->host_byte_count = UINT64_C(0);
    dst->host_id = UINT64_C(0);
    dst->host_generation = UINT64_C(0);
    dst->argument_id = arg_id;
    dst->argument_generation = arg_gen;
    dst->request_id = request_id;
    dst->context_index = context_index;
    dst->context_generation = ctx_gen;
    dst->stream_index = stream_index;
    dst->stream_generation = stream_generation;
    dst->event_index = MF_CUDA_INDEX_NONE;
    dst->event_generation = UINT32_C(0);
    dst->module_index = module_index;
    dst->module_generation = module_generation;
    for (uint32_t mi = UINT32_C(0); mi < buffer_count; ++mi) {
      dst->memory_indices[mi] = memory_indices[mi];
      dst->memory_generations[mi] = memory_generations[mi];
    }
    dst->kind = (uint32_t)MF_CUDA_PENDING_LAUNCH;
    dst->defer_error = UINT32_C(1);
    dst->argument_cached = arg_cached;
    dst->synchronous = UINT32_C(0);
    dst->submission_transport = MF_CUDA_SUBMISSION_UNIX;
    dst->memory_count = buffer_count;
    slot->completion_result = (int32_t)CUDA_SUCCESS;
    mf_atomic_store_u64_relaxed(&slot->request_id, request_id);
    mf_atomic_store_u64_relaxed(&slot->context_key,
                                mf_cuda_pending_context_key(context_index, ctx_gen));
  }
  {
    const uint32_t h = (uint32_t)(request_id & (uint64_t)(MF_CUDA_PENDING_CAPACITY - UINT32_C(1)));
    atomic_store_explicit(&mf_cuda_global.pending_req_slot[h], (int16_t)slot_index,
                          memory_order_release);
  }
  if (context_index < MF_CUDA_OBJECT_CAPACITY) {
    mf_cuda_ctx_pending_push_locked(context_index, slot_index);
    ctx_linked = 1;
  }
  mf_atomic_store_u64_release(&slot->tagged_state,
                              mf_cuda_pending_pack(pending_tag, MF_CUDA_PENDING_STATE_SUBMITTED));
  for (;;) {
    status = mf_client_submit_launch_v1(&mf_cuda_global.submission, request_id, module_remote_id,
                                        module_remote_gen, function_remote_id, arg_id, arg_gen,
                                        UINT32_C(0));
    if (status != MF_SHARED_WOULD_BLOCK) {
      break;
    }
    result = mf_cuda_poll_locked();
    if (result != CUDA_SUCCESS) {
      goto fast_done;
    }
    if (wait_deadline_ns == UINT64_C(0)) {
      status = mf_cuda_wait_deadline(MF_CUDA_WAIT_NS, &wait_deadline_ns);
      if (status != MF_SHARED_SUCCESS) {
        result = mf_cuda_status(status);
        goto fast_done;
      }
    }
    status = mf_cuda_wait_ring_locked(&mf_cuda_global.submission, UINT32_C(0), wait_deadline_ns);
    if (status != MF_SHARED_SUCCESS && status != MF_SHARED_RETRY) {
      result = mf_cuda_status(status);
      goto fast_done;
    }
  }
  if (status != MF_SHARED_SUCCESS) {
    result = mf_cuda_status(status);
    goto fast_done;
  }
  context->last_request = request_id;
  if (stream_index == MF_CUDA_INDEX_NONE) {
    if (stream_generation == UINT32_C(0)) {
      context->default_stream_last_request = request_id;
    } else {
      mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(0));
      if (state != (mf_cuda_tls_state*)0 && context_index < MF_CUDA_OBJECT_CAPACITY) {
        mf_cuda_tls_default_stream* ds = &state->default_streams[context_index];
        if (ds->context_generation == context->generation &&
            ds->stream_generation == stream_generation) {
          ds->last_request = request_id;
        }
      }
    }
  } else {
    mf_cuda_object* srec = &mf_cuda_global.streams[stream_index];
    if (srec->active != UINT32_C(0) && srec->generation == stream_generation) {
      srec->last_request = request_id;
    }
  }
  *out_request_id = request_id;
  return CUDA_SUCCESS;

fast_done:
  if (slot != (mf_cuda_pending_slot*)0) {
    uint64_t tagged_state = mf_cuda_pending_pack(
        pending_tag, request_id == UINT64_C(0) ? MF_CUDA_PENDING_STATE_PREPARING
                                               : MF_CUDA_PENDING_STATE_SUBMITTED);
    const uint64_t finalizing = mf_cuda_pending_pack(pending_tag, MF_CUDA_PENDING_STATE_FINALIZING);
    if (mf_atomic_compare_exchange_u64_seq_cst(&slot->tagged_state, &tagged_state, finalizing)) {
      if (ctx_linked != 0) {
        mf_cuda_ctx_pending_unlink_locked(context_index, slot_index);
      }
      mf_cuda_pending_release_slot(slot, pending_tag, UINT32_C(0));
    }
  }
  return result;
}

CUresult mf_cuda_enqueue_launch_batch_locked(
    const mf_cuda_batch_launch_item* items, uint32_t item_count, uint32_t context_index,
    mf_cuda_object* context, uint32_t stream_index, uint32_t stream_generation,
    uint64_t* out_last_request_id) {
  if (items == (const mf_cuda_batch_launch_item*)0 || item_count == UINT32_C(0) ||
      item_count > MF_CUDA_LAUNCH_BATCH_MAX || context == (mf_cuda_object*)0 ||
      out_last_request_id == (uint64_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *out_last_request_id = UINT64_C(0);
  if (item_count == UINT32_C(1)
#if METAFLUX_PROVIDER_CDEV
      || mf_cuda_global.cdev_active != UINT32_C(0)
#endif
  ) {
    uint64_t last_req = UINT64_C(0);
    for (uint32_t i = UINT32_C(0); i < item_count; ++i) {
      const mf_cuda_batch_launch_item* it = &items[i];
      uint64_t req_id = UINT64_C(0);
      const CUresult rc = mf_cuda_enqueue_launch_fast_locked(
          it->module_remote_id, it->module_remote_gen, it->function_remote_id, it->arg_id,
          it->arg_gen, it->arg_cached, context_index, context, it->module_index,
          it->module_generation, stream_index, stream_generation, it->buffer_count,
          it->memory_indices, it->memory_generations, &req_id);
      if (rc != CUDA_SUCCESS) {
        return rc;
      }
      last_req = req_id;
    }
    *out_last_request_id = last_req;
    return CUDA_SUCCESS;
  }
  CUresult result = (CUresult)mf_atomic_load_u32_acquire(&mf_cuda_global.transport_error);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  {
    const uint32_t pending_count = mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count);
    const uint32_t high_water =
        (MF_CUDA_PENDING_CAPACITY > UINT32_C(16) + item_count)
            ? (MF_CUDA_PENDING_CAPACITY - UINT32_C(16) - item_count)
            : UINT32_C(0);
    if (pending_count > high_water) {
      result = mf_cuda_drain_pending_below_locked(high_water);
      if (result != CUDA_SUCCESS) {
        return result;
      }
    } else if (pending_count >= (MF_CUDA_PENDING_CAPACITY / UINT32_C(2)) ||
               atomic_load_explicit(&mf_cuda_global.completion_ready_count, memory_order_acquire) !=
                   UINT32_C(0) ||
               mf_cuda_completion_ring_should_poll_on_enqueue_locked(pending_count) != 0) {
      result = mf_cuda_poll_locked();
      if (result != CUDA_SUCCESS) {
        return result;
      }
    }
  }
  mf_cuda_pending_slot* slots[MF_CUDA_LAUNCH_BATCH_MAX];
  uint64_t pending_tags[MF_CUDA_LAUNCH_BATCH_MAX];
  uint32_t slot_indices[MF_CUDA_LAUNCH_BATCH_MAX];
  uint8_t ctx_linked[MF_CUDA_LAUNCH_BATCH_MAX];
  uint8_t slot_submitted[MF_CUDA_LAUNCH_BATCH_MAX];
  mf_client_launch_request_v1 reqs[MF_CUDA_LAUNCH_BATCH_MAX];
  uint32_t claimed = UINT32_C(0);
  const uint32_t ctx_gen = context->generation;
  const uint64_t ctx_key = mf_cuda_pending_context_key(context_index, ctx_gen);

  for (uint32_t i = UINT32_C(0); i < item_count; ++i) {
    mf_cuda_pending_slot* slot = (mf_cuda_pending_slot*)0;
    uint64_t tag = UINT64_C(0);
    uint64_t request_id = UINT64_C(0);
    result = mf_cuda_claim_pending_slot(&slot, &tag);
    if (result != CUDA_SUCCESS) {
      goto batch_unwind;
    }
    slots[claimed] = slot;
    pending_tags[claimed] = tag;
    slot_indices[claimed] = (uint32_t)(slot - mf_cuda_global.pending);
    ctx_linked[claimed] = UINT8_C(0);
    slot_submitted[claimed] = UINT8_C(0);
    ++claimed;
    result = mf_cuda_next_request_locked(&request_id);
    if (result != CUDA_SUCCESS) {
      goto batch_unwind;
    }
    const mf_cuda_batch_launch_item* it = &items[i];
    mf_cuda_pending* dst = &slot->pending;
    dst->host_payload.mapping = (void*)0;
    dst->host_payload.owned_fd = -1;
    dst->host_destination = (void*)0;
    dst->host_byte_count = UINT64_C(0);
    dst->host_id = UINT64_C(0);
    dst->host_generation = UINT64_C(0);
    dst->argument_id = it->arg_id;
    dst->argument_generation = it->arg_gen;
    dst->request_id = request_id;
    dst->context_index = context_index;
    dst->context_generation = ctx_gen;
    dst->stream_index = stream_index;
    dst->stream_generation = stream_generation;
    dst->event_index = MF_CUDA_INDEX_NONE;
    dst->event_generation = UINT32_C(0);
    dst->module_index = it->module_index;
    dst->module_generation = it->module_generation;
    for (uint32_t mi = UINT32_C(0); mi < it->buffer_count; ++mi) {
      dst->memory_indices[mi] = it->memory_indices[mi];
      dst->memory_generations[mi] = it->memory_generations[mi];
    }
    dst->kind = (uint32_t)MF_CUDA_PENDING_LAUNCH;
    dst->defer_error = UINT32_C(1);
    dst->argument_cached = it->arg_cached;
    dst->synchronous = UINT32_C(0);
    dst->submission_transport = MF_CUDA_SUBMISSION_UNIX;
    dst->memory_count = it->buffer_count;
    slot->completion_result = (int32_t)CUDA_SUCCESS;
    mf_atomic_store_u64_relaxed(&slot->request_id, request_id);
    mf_atomic_store_u64_relaxed(&slot->context_key, ctx_key);
    {
      const uint32_t h =
          (uint32_t)(request_id & (uint64_t)(MF_CUDA_PENDING_CAPACITY - UINT32_C(1)));
      atomic_store_explicit(&mf_cuda_global.pending_req_slot[h], (int16_t)slot_indices[i],
                            memory_order_release);
    }
    if (context_index < MF_CUDA_OBJECT_CAPACITY) {
      mf_cuda_ctx_pending_push_locked(context_index, slot_indices[i]);
      ctx_linked[i] = UINT8_C(1);
    }
    mf_atomic_store_u64_release(&slot->tagged_state,
                                mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_SUBMITTED));
    slot_submitted[i] = UINT8_C(1);

    reqs[i].request_id = request_id;
    reqs[i].module_id = it->module_remote_id;
    reqs[i].module_generation = it->module_remote_gen;
    reqs[i].kernel_id = it->function_remote_id;
    reqs[i].argument_block_id = it->arg_id;
    reqs[i].argument_block_generation = it->arg_gen;
    reqs[i].flags = UINT32_C(0);
    reqs[i].reserved = UINT32_C(0);
  }

  uint64_t wait_deadline_ns = UINT64_C(0);
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  for (;;) {
    status = mf_client_submit_launch_batch_v1(&mf_cuda_global.submission, reqs, item_count);
    if (status != MF_SHARED_WOULD_BLOCK) {
      break;
    }
    result = mf_cuda_poll_locked();
    if (result != CUDA_SUCCESS) {
      goto batch_unwind;
    }
    if (wait_deadline_ns == UINT64_C(0)) {
      status = mf_cuda_wait_deadline(MF_CUDA_WAIT_NS, &wait_deadline_ns);
      if (status != MF_SHARED_SUCCESS) {
        result = mf_cuda_status(status);
        goto batch_unwind;
      }
    }
    status = mf_cuda_wait_ring_locked(&mf_cuda_global.submission, UINT32_C(0), wait_deadline_ns);
    if (status != MF_SHARED_SUCCESS && status != MF_SHARED_RETRY) {
      result = mf_cuda_status(status);
      goto batch_unwind;
    }
  }
  if (status != MF_SHARED_SUCCESS) {
    result = mf_cuda_status(status);
    goto batch_unwind;
  }
  {
    const uint64_t last_req = reqs[item_count - UINT32_C(1)].request_id;
    context->last_request = last_req;
    if (stream_index == MF_CUDA_INDEX_NONE) {
      if (stream_generation == UINT32_C(0)) {
        context->default_stream_last_request = last_req;
      } else {
        mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(0));
        if (state != (mf_cuda_tls_state*)0 && context_index < MF_CUDA_OBJECT_CAPACITY) {
          mf_cuda_tls_default_stream* ds = &state->default_streams[context_index];
          if (ds->context_generation == ctx_gen && ds->stream_generation == stream_generation) {
            ds->last_request = last_req;
          }
        }
      }
    } else {
      mf_cuda_object* srec = &mf_cuda_global.streams[stream_index];
      if (srec->active != UINT32_C(0) && srec->generation == stream_generation) {
        srec->last_request = last_req;
      }
    }
    *out_last_request_id = last_req;
  }
  return CUDA_SUCCESS;

batch_unwind:
  for (uint32_t j = claimed; j > UINT32_C(0); --j) {
    const uint32_t idx = j - UINT32_C(1);
    mf_cuda_pending_slot* slot = slots[idx];
    const uint64_t tag = pending_tags[idx];
    uint64_t tagged_state = mf_cuda_pending_pack(
        tag, slot_submitted[idx] != UINT8_C(0) ? MF_CUDA_PENDING_STATE_SUBMITTED
                                               : MF_CUDA_PENDING_STATE_PREPARING);
    const uint64_t finalizing = mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_FINALIZING);
    if (mf_atomic_compare_exchange_u64_seq_cst(&slot->tagged_state, &tagged_state, finalizing)) {
      if (ctx_linked[idx] != UINT8_C(0)) {
        mf_cuda_ctx_pending_unlink_locked(context_index, slot_indices[idx]);
      }
      mf_cuda_pending_release_slot(slot, tag, UINT32_C(0));
    }
  }
  return result;
}

CUresult mf_cuda_drain_request_locked(uint64_t request_id,
                                      mf_client_completion_v1* out_completion,
                                      CUresult* out_completion_result) {
  for (;;) {
    uint32_t pending_index = MF_CUDA_PENDING_CAPACITY;
    uint64_t tagged_state = UINT64_C(0);
    CUresult result = mf_cuda_process_ready_locked();
    if (result != CUDA_SUCCESS) {
      return result;
    }
    if (!mf_cuda_pending_slot_for_request(request_id, &pending_index, &tagged_state)) {
      return CUDA_ERROR_UNKNOWN;
    }
    if (mf_cuda_pending_state(tagged_state) == MF_CUDA_PENDING_STATE_COMPLETED) {
      mf_cuda_pending_slot* slot = &mf_cuda_global.pending[pending_index];
      const uint64_t tag = mf_cuda_pending_tag(tagged_state);
      const uint64_t finalizing = mf_cuda_pending_pack(tag, MF_CUDA_PENDING_STATE_FINALIZING);
      if (!mf_atomic_compare_exchange_u64_seq_cst(&slot->tagged_state, &tagged_state, finalizing)) {
        continue;
      }
      *out_completion = slot->completion;
      *out_completion_result = (CUresult)slot->completion_result;
      mf_cuda_pending_release_slot(slot, tag, UINT32_C(0));
      return CUDA_SUCCESS;
    }
    {
      mf_client_completion_v1 completion;
      CUresult completion_result = CUDA_SUCCESS;
      uint32_t consumed = UINT32_C(0);
      result = mf_cuda_consume_one_locked(MF_CUDA_CONSUME_BLOCKING_LOCKED, &completion,
                                          &completion_result, &consumed);
      if (result != CUDA_SUCCESS) {
        return result;
      }
      (void)completion;
      (void)completion_result;
      (void)consumed;
    }
  }
}

CUresult mf_cuda_submit_locked(const mf_cuda_command* command,
                                      mf_client_completion_v1* completion) {
  mf_cuda_pending pending;
  uint64_t request_id = UINT64_C(0);
  CUresult completion_result = CUDA_SUCCESS;
  CUresult result = CUDA_SUCCESS;
  mf_cuda_tls_state* thread = mf_cuda_thread_state(UINT32_C(0));
  mf_cuda_pending_initialize(&pending);
  if (thread != (mf_cuda_tls_state*)0 && thread->current != (CUcontext)0) {
    uint32_t context_index = UINT32_C(0);
    uint32_t context_generation = UINT32_C(0);
    if (mf_cuda_decode((void*)thread->current, MF_CUDA_TAG_CONTEXT, &context_index,
                       &context_generation)) {
      pending.context_index = context_index;
      pending.context_generation = context_generation;
    }
  }
  result = mf_cuda_enqueue_locked(command, &pending, &request_id);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_drain_request_locked(request_id, completion, &completion_result);
  return result == CUDA_SUCCESS ? completion_result : result;
}
static int mf_cuda_pending_references(const mf_cuda_pending* pending, mf_cuda_reference_kind kind,
                                      uint32_t index, uint32_t generation) {
  uint32_t memory_index = UINT32_C(0);
  switch (kind) {
  case MF_CUDA_REFERENCE_CONTEXT:
    return pending->context_index == index && pending->context_generation == generation;
  case MF_CUDA_REFERENCE_STREAM:
    return pending->stream_index == index && pending->stream_generation == generation;
  case MF_CUDA_REFERENCE_EVENT:
    return pending->event_index == index && pending->event_generation == generation;
  case MF_CUDA_REFERENCE_MODULE:
    return pending->module_index == index && pending->module_generation == generation;
  case MF_CUDA_REFERENCE_MEMORY: {
    const uint32_t mem_limit =
        (pending->memory_count > UINT32_C(0) &&
         pending->memory_count <= MF_CUDA_LAUNCH_BUFFER_CAPACITY)
            ? pending->memory_count
            : MF_CUDA_LAUNCH_BUFFER_CAPACITY;
    for (memory_index = UINT32_C(0); memory_index < mem_limit; ++memory_index) {
      if (pending->memory_indices[memory_index] == index &&
          pending->memory_generations[memory_index] == generation) {
        return 1;
      }
    }
    return 0;
  }
  }
  return 0;
}

static int mf_cuda_has_pending_reference_locked(mf_cuda_reference_kind kind, uint32_t index,
                                                uint32_t generation) {
  uint32_t owner_ctx = MF_CUDA_INDEX_NONE;
  if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0)) {
    return 0;
  }
  if (kind == MF_CUDA_REFERENCE_MEMORY && index < MF_CUDA_MEMORY_CAPACITY) {
    if (atomic_load_explicit(&mf_cuda_global.memory_pending_refs[index], memory_order_acquire) ==
        UINT32_C(0)) {
      return 0;
    }
    owner_ctx = mf_cuda_global.memories[index].owner_context;
  } else if (kind == MF_CUDA_REFERENCE_CONTEXT) {
    owner_ctx = index;
  } else if (kind == MF_CUDA_REFERENCE_STREAM && index < MF_CUDA_OBJECT_CAPACITY) {
    owner_ctx = mf_cuda_global.streams[index].owner_context;
  } else if (kind == MF_CUDA_REFERENCE_EVENT && index < MF_CUDA_OBJECT_CAPACITY) {
    owner_ctx = mf_cuda_global.events[index].owner_context;
  } else if (kind == MF_CUDA_REFERENCE_MODULE && index < MF_CUDA_MODULE_CAPACITY) {
    owner_ctx = mf_cuda_global.modules[index].owner_context;
  }
  if (owner_ctx < MF_CUDA_OBJECT_CAPACITY) {
    int16_t cur = mf_cuda_global.ctx_pending_head[owner_ctx];
    while (cur >= 0 && (uint32_t)cur < MF_CUDA_PENDING_CAPACITY) {
      const mf_cuda_pending_slot* slot = &mf_cuda_global.pending[(uint32_t)cur];
      const uint32_t state = mf_cuda_pending_state(mf_atomic_load_u64_acquire(&slot->tagged_state));
      if (state != MF_CUDA_PENDING_STATE_FREE && state != MF_CUDA_PENDING_STATE_PREPARING &&
          mf_cuda_pending_references(&slot->pending, kind, index, generation) != 0) {
        return 1;
      }
      cur = slot->ctx_next_slot;
    }
    return 0;
  }
  {
    const uint32_t bound =
        atomic_load_explicit(&mf_cuda_global.pending_bound, memory_order_acquire);
    uint32_t pending_index = UINT32_C(0);
    for (pending_index = UINT32_C(0); pending_index < bound; ++pending_index) {
      const mf_cuda_pending_slot* slot = &mf_cuda_global.pending[pending_index];
      const uint32_t state = mf_cuda_pending_state(mf_atomic_load_u64_acquire(&slot->tagged_state));
      if (state != MF_CUDA_PENDING_STATE_FREE && state != MF_CUDA_PENDING_STATE_PREPARING &&
          mf_cuda_pending_references(&slot->pending, kind, index, generation) != 0) {
        return 1;
      }
    }
  }
  return 0;
}

CUresult mf_cuda_drain_reference_locked(mf_cuda_reference_kind kind, uint32_t index,
                                               uint32_t generation) {
  while (mf_cuda_has_pending_reference_locked(kind, index, generation) != 0) {
    mf_client_completion_v1 completion;
    CUresult completion_result = CUDA_SUCCESS;
    uint32_t consumed = UINT32_C(0);
    CUresult result = mf_cuda_process_ready_locked();
    if (result == CUDA_SUCCESS &&
        mf_cuda_has_pending_reference_locked(kind, index, generation) == 0) {
      return CUDA_SUCCESS;
    }
    if (result == CUDA_SUCCESS) {
      result = mf_cuda_consume_one_locked(MF_CUDA_CONSUME_BLOCKING_COOPERATIVE, &completion,
                                          &completion_result, &consumed);
    }
    if (result == CUDA_ERROR_NOT_READY) {
      continue;
    }
    if (result != CUDA_SUCCESS) {
      return result;
    }
    (void)completion;
    (void)completion_result;
    if (consumed == UINT32_C(0)) {
      return CUDA_ERROR_UNKNOWN;
    }
  }
  return CUDA_SUCCESS;
}

CUresult mf_cuda_drain_through_locked(uint64_t request_id) {
  mf_cuda_global.topk_sorted_hint.valid = UINT32_C(0);
  for (;;) {
    mf_client_completion_v1 completion;
    CUresult completion_result = CUDA_SUCCESS;
    uint32_t consumed = UINT32_C(0);
    uint32_t pending_index = UINT32_C(0);
    uint32_t found = UINT32_C(0);
    CUresult result = mf_cuda_process_ready_locked();
    if (result != CUDA_SUCCESS) {
      return result;
    }
    if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0)) {
      return CUDA_SUCCESS;
    }
    {
      const uint32_t bound =
          atomic_load_explicit(&mf_cuda_global.pending_bound, memory_order_acquire);
      for (pending_index = UINT32_C(0); pending_index < bound; ++pending_index) {
        const mf_cuda_pending_slot* slot = &mf_cuda_global.pending[pending_index];
        const uint32_t state =
            mf_cuda_pending_state(mf_atomic_load_u64_acquire(&slot->tagged_state));
        if (state != MF_CUDA_PENDING_STATE_FREE && state != MF_CUDA_PENDING_STATE_PREPARING &&
            mf_atomic_load_u64_acquire(&slot->request_id) <= request_id) {
          found = UINT32_C(1);
          break;
        }
      }
    }
    if (found == UINT32_C(0)) {
      return CUDA_SUCCESS;
    }
    result = mf_cuda_consume_one_locked(MF_CUDA_CONSUME_BLOCKING_COOPERATIVE, &completion,
                                        &completion_result, &consumed);
    if (result == CUDA_ERROR_NOT_READY) {
      continue;
    }
    if (result != CUDA_SUCCESS) {
      return result;
    }
    (void)completion;
    (void)completion_result;
    if (consumed == UINT32_C(0)) {
      return CUDA_ERROR_UNKNOWN;
    }
  }
}

int mf_cuda_request_pending_locked(uint64_t request_id) {
  uint32_t pending_index = UINT32_C(0);
  uint64_t tagged_state = UINT64_C(0);
  if (request_id == UINT64_C(0) ||
      mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0)) {
    return 0;
  }
  if (mf_cuda_completion_ring_has_ready_locked() != 0 ||
      atomic_load_explicit(&mf_cuda_global.completion_ready_count, memory_order_acquire) !=
          UINT32_C(0)) {
    if (mf_cuda_poll_locked() != CUDA_SUCCESS) {
      return 1;
    }
  }
  if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0)) {
    return 0;
  }
  if (mf_cuda_pending_slot_for_request(request_id, &pending_index, &tagged_state) == 0) {
    return 0;
  }
  return mf_cuda_pending_state(tagged_state) != MF_CUDA_PENDING_STATE_FREE ? 1 : 0;
}

int mf_cuda_copy_argument_in_pending_locked(uint64_t argument_id, uint64_t argument_generation) {
  const uint32_t bound = atomic_load_explicit(&mf_cuda_global.pending_bound, memory_order_acquire);
  uint32_t index = UINT32_C(0);
  if (argument_id == UINT64_C(0) ||
      mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0)) {
    return 0;
  }
  for (index = UINT32_C(0); index < bound; ++index) {
    const mf_cuda_pending_slot* slot = &mf_cuda_global.pending[index];
    const uint32_t state = mf_cuda_pending_state(mf_atomic_load_u64_acquire(&slot->tagged_state));
    if (state != MF_CUDA_PENDING_STATE_FREE && state != MF_CUDA_PENDING_STATE_PREPARING &&
        slot->pending.argument_id == argument_id &&
        slot->pending.argument_generation == argument_generation) {
      return 1;
    }
  }
  return 0;
}

int mf_cuda_has_pending_stream_locked(uint32_t context_index, uint32_t context_generation,
                                             uint32_t stream_index, uint32_t stream_generation) {
  if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0)) {
    return 0;
  }
  if (context_index < MF_CUDA_OBJECT_CAPACITY) {
    const uint64_t ctx_key = mf_cuda_pending_context_key(context_index, context_generation);
    int16_t cur = mf_cuda_global.ctx_pending_head[context_index];
    while (cur >= 0 && (uint32_t)cur < MF_CUDA_PENDING_CAPACITY) {
      const mf_cuda_pending_slot* slot = &mf_cuda_global.pending[(uint32_t)cur];
      const uint32_t state = mf_cuda_pending_state(mf_atomic_load_u64_acquire(&slot->tagged_state));
      const mf_cuda_pending* pending = &slot->pending;
      if (state != MF_CUDA_PENDING_STATE_FREE && state != MF_CUDA_PENDING_STATE_PREPARING &&
          mf_atomic_load_u64_acquire(&slot->context_key) == ctx_key &&
          pending->stream_index == stream_index &&
          pending->stream_generation == stream_generation) {
        return 1;
      }
      cur = slot->ctx_next_slot;
    }
    return 0;
  }
  return 0;
}

uint32_t mf_cuda_free_slot(mf_cuda_object* objects) {
  uint32_t* hint = (uint32_t*)0;
  uint32_t start = UINT32_C(0);
  uint32_t probe = UINT32_C(0);
  if (objects == mf_cuda_global.contexts) {
    hint = &mf_cuda_global.context_free_hint;
  } else if (objects == mf_cuda_global.streams) {
    hint = &mf_cuda_global.stream_free_hint;
  } else if (objects == mf_cuda_global.events) {
    hint = &mf_cuda_global.event_free_hint;
  }
  if (hint != (uint32_t*)0 && *hint < MF_CUDA_OBJECT_CAPACITY) {
    start = *hint;
  }
  for (probe = UINT32_C(0); probe < MF_CUDA_OBJECT_CAPACITY; ++probe) {
    uint32_t index = start + probe;
    if (index >= MF_CUDA_OBJECT_CAPACITY) {
      index -= MF_CUDA_OBJECT_CAPACITY;
    }
    if (objects[index].active == UINT32_C(0)) {
      if (hint != (uint32_t*)0) {
        *hint = (index + UINT32_C(1) < MF_CUDA_OBJECT_CAPACITY) ? (index + UINT32_C(1)) : UINT32_C(0);
      }
      return index;
    }
  }
  return MF_CUDA_OBJECT_CAPACITY;
}

uint32_t mf_cuda_free_module_slot(void) {
  uint32_t start = mf_cuda_global.module_free_hint;
  uint32_t probe = UINT32_C(0);
  if (start >= MF_CUDA_MODULE_CAPACITY) {
    start = UINT32_C(0);
  }
  for (probe = UINT32_C(0); probe < MF_CUDA_MODULE_CAPACITY; ++probe) {
    uint32_t index = start + probe;
    if (index >= MF_CUDA_MODULE_CAPACITY) {
      index -= MF_CUDA_MODULE_CAPACITY;
    }
    if (mf_cuda_global.modules[index].active == UINT32_C(0)) {
      mf_cuda_global.module_free_hint =
          (index + UINT32_C(1) < MF_CUDA_MODULE_CAPACITY) ? (index + UINT32_C(1)) : UINT32_C(0);
      return index;
    }
  }
  return MF_CUDA_MODULE_CAPACITY;
}

uint32_t mf_cuda_free_function_slot(void) {
  uint32_t start = mf_cuda_global.function_free_hint;
  uint32_t probe = UINT32_C(0);
  if (start >= MF_CUDA_FUNCTION_CAPACITY) {
    start = UINT32_C(0);
  }
  for (probe = UINT32_C(0); probe < MF_CUDA_FUNCTION_CAPACITY; ++probe) {
    uint32_t index = start + probe;
    if (index >= MF_CUDA_FUNCTION_CAPACITY) {
      index -= MF_CUDA_FUNCTION_CAPACITY;
    }
    if (mf_cuda_global.functions[index].active == UINT32_C(0)) {
      mf_cuda_global.function_free_hint =
          (index + UINT32_C(1) < MF_CUDA_FUNCTION_CAPACITY) ? (index + UINT32_C(1)) : UINT32_C(0);
      return index;
    }
  }
  return MF_CUDA_FUNCTION_CAPACITY;
}

static uint64_t mf_cuda_memory_addr_hash_key(uint64_t address) {
  uint64_t x = address;
  x ^= x >> 30U;
  x *= UINT64_C(0xbf58476d1ce4e5b9);
  x ^= x >> 27U;
  x *= UINT64_C(0x94d049bb133111eb);
  x ^= x >> 31U;
  return x;
}

static void mf_cuda_memory_addr_hash_ensure_nolock(void) {
  if (mf_cuda_global.memory_addr_hash_ready == UINT32_C(0)) {
    (void)memset(mf_cuda_global.memory_addr_hash, 0xff, sizeof(mf_cuda_global.memory_addr_hash));
    mf_cuda_global.memory_range_count = UINT32_C(0);
    mf_cuda_global.memory_mru_count = UINT32_C(0);
    mf_cuda_global.memory_mru_next = UINT32_C(0);
    mf_cuda_global.memory_ranges_has_overlap = UINT32_C(0);
    mf_cuda_global.memory_free_hint = UINT32_C(0);
    mf_cuda_global.memory_addr_hash_ready = UINT32_C(1);
  }
}

void mf_cuda_memory_addr_hash_clear_locked(void) {
  mf_cuda_gate_lock(&mf_cuda_global.memory_hash_gate);
  (void)memset(mf_cuda_global.memory_addr_hash, 0xff, sizeof(mf_cuda_global.memory_addr_hash));
  mf_cuda_global.memory_range_count = UINT32_C(0);
  mf_cuda_global.memory_mru_count = UINT32_C(0);
  mf_cuda_global.memory_mru_next = UINT32_C(0);
  mf_cuda_global.memory_ranges_has_overlap = UINT32_C(0);
  mf_cuda_global.memory_free_hint = UINT32_C(0);
  mf_cuda_global.memory_addr_hash_ready = UINT32_C(1);
  mf_cuda_gate_unlock(&mf_cuda_global.memory_hash_gate);
}

static void mf_cuda_memory_ranges_insert_nolock(uint32_t memory_index, uint64_t address,
                                                uint64_t size) {
  uint32_t count = mf_cuda_global.memory_range_count;
  uint32_t lo = UINT32_C(0);
  uint32_t hi = count;
  if (count >= MF_CUDA_MEMORY_CAPACITY) {
    return;
  }
  while (lo < hi) {
    const uint32_t mid = lo + ((hi - lo) >> 1U);
    if (mf_cuda_global.memory_ranges[mid].addr < address ||
        (mf_cuda_global.memory_ranges[mid].addr == address &&
         mf_cuda_global.memory_ranges[mid].slot < memory_index)) {
      lo = mid + UINT32_C(1);
    } else {
      hi = mid;
    }
  }
  if (lo < count && mf_cuda_global.memory_ranges[lo].addr == address &&
      mf_cuda_global.memory_ranges[lo].slot == memory_index) {
    mf_cuda_global.memory_ranges[lo].size = size;
  } else {
    if (lo < count) {
      (void)memmove(&mf_cuda_global.memory_ranges[lo + UINT32_C(1)],
                    &mf_cuda_global.memory_ranges[lo],
                    (size_t)(count - lo) * sizeof(mf_cuda_global.memory_ranges[0]));
    }
    mf_cuda_global.memory_ranges[lo].addr = address;
    mf_cuda_global.memory_ranges[lo].size = size;
    mf_cuda_global.memory_ranges[lo].slot = memory_index;
    mf_cuda_global.memory_ranges[lo].reserved = UINT32_C(0);
    count += UINT32_C(1);
    mf_cuda_global.memory_range_count = count;
  }
  if ((lo > UINT32_C(0) &&
       address - mf_cuda_global.memory_ranges[lo - UINT32_C(1)].addr <
           mf_cuda_global.memory_ranges[lo - UINT32_C(1)].size) ||
      (lo + UINT32_C(1) < count &&
       mf_cuda_global.memory_ranges[lo + UINT32_C(1)].addr - address < size)) {
    mf_cuda_global.memory_ranges_has_overlap = UINT32_C(1);
  }
}

static void mf_cuda_memory_ranges_remove_nolock(uint32_t memory_index, uint64_t address) {
  const uint32_t count = mf_cuda_global.memory_range_count;
  uint32_t mru_i = UINT32_C(0);
  while (mru_i < mf_cuda_global.memory_mru_count) {
    if (mf_cuda_global.memory_mru[mru_i].slot == memory_index) {
      const uint32_t last = mf_cuda_global.memory_mru_count - UINT32_C(1);
      if (mru_i < last) {
        mf_cuda_global.memory_mru[mru_i] = mf_cuda_global.memory_mru[last];
      }
      mf_cuda_global.memory_mru_count = last;
      if (mf_cuda_global.memory_mru_next >= last && last != UINT32_C(0)) {
        mf_cuda_global.memory_mru_next = UINT32_C(0);
      }
    } else {
      ++mru_i;
    }
  }
  if (count == UINT32_C(0)) {
    return;
  }
  uint32_t found = count;
  if (address != UINT64_C(0)) {
    uint32_t lo = UINT32_C(0);
    uint32_t hi = count;
    while (lo < hi) {
      const uint32_t mid = lo + ((hi - lo) >> 1U);
      if (mf_cuda_global.memory_ranges[mid].addr < address) {
        lo = mid + UINT32_C(1);
      } else {
        hi = mid;
      }
    }
    for (uint32_t scan = lo; scan < count && mf_cuda_global.memory_ranges[scan].addr == address;
         ++scan) {
      if (mf_cuda_global.memory_ranges[scan].slot == memory_index) {
        found = scan;
        break;
      }
    }
  }
  if (found == count) {
    for (uint32_t scan = UINT32_C(0); scan < count; ++scan) {
      if (mf_cuda_global.memory_ranges[scan].slot == memory_index) {
        found = scan;
        break;
      }
    }
  }
  if (found < count) {
    const uint32_t rem = count - found - UINT32_C(1);
    if (rem > UINT32_C(0)) {
      (void)memmove(&mf_cuda_global.memory_ranges[found],
                    &mf_cuda_global.memory_ranges[found + UINT32_C(1)],
                    (size_t)rem * sizeof(mf_cuda_global.memory_ranges[0]));
    }
    mf_cuda_global.memory_range_count = count - UINT32_C(1);
    if (mf_cuda_global.memory_range_count == UINT32_C(0)) {
      mf_cuda_global.memory_ranges_has_overlap = UINT32_C(0);
    }
  }
}

static void mf_cuda_memory_mru_insert_nolock(uint64_t addr, uint64_t size, uint32_t slot) {
  const uint32_t count = mf_cuda_global.memory_mru_count;
  uint32_t dst = UINT32_C(0);
  for (uint32_t i = UINT32_C(0); i < count; ++i) {
    if (mf_cuda_global.memory_mru[i].slot == slot) {
      mf_cuda_global.memory_mru[i].addr = addr;
      mf_cuda_global.memory_mru[i].size = size;
      return;
    }
  }
  if (count < MF_CUDA_MEMORY_MRU_CAPACITY) {
    dst = count;
    mf_cuda_global.memory_mru_count = count + UINT32_C(1);
  } else {
    dst = mf_cuda_global.memory_mru_next;
    mf_cuda_global.memory_mru_next =
        (dst + UINT32_C(1)) & (MF_CUDA_MEMORY_MRU_CAPACITY - UINT32_C(1));
  }
  mf_cuda_global.memory_mru[dst].addr = addr;
  mf_cuda_global.memory_mru[dst].size = size;
  mf_cuda_global.memory_mru[dst].slot = slot;
  mf_cuda_global.memory_mru[dst].reserved = UINT32_C(0);
}

void mf_cuda_memory_addr_hash_insert_locked(uint32_t memory_index, uint64_t address) {
  const uint32_t mask = MF_CUDA_MEMORY_ADDR_HASH_CAPACITY - UINT32_C(1);
  uint32_t pos = (uint32_t)(mf_cuda_memory_addr_hash_key(address) & (uint64_t)mask);
  uint32_t probe = UINT32_C(0);
  if (memory_index >= MF_CUDA_MEMORY_CAPACITY || address == UINT64_C(0)) {
    return;
  }
  mf_cuda_gate_lock(&mf_cuda_global.memory_hash_gate);
  mf_cuda_memory_addr_hash_ensure_nolock();
  for (probe = UINT32_C(0); probe < MF_CUDA_MEMORY_ADDR_HASH_CAPACITY; ++probe) {
    const int32_t cur = mf_cuda_global.memory_addr_hash[pos];
    if (cur < 0 || (uint32_t)cur == memory_index) {
      mf_cuda_global.memory_addr_hash[pos] = (int32_t)memory_index;
      break;
    }
    pos = (pos + UINT32_C(1)) & mask;
  }
  mf_cuda_memory_ranges_insert_nolock(memory_index, address,
                                      mf_cuda_global.memories[memory_index].size);
  mf_cuda_gate_unlock(&mf_cuda_global.memory_hash_gate);
}

void mf_cuda_memory_addr_hash_remove_locked(uint32_t memory_index, uint64_t address) {
  const uint32_t mask = MF_CUDA_MEMORY_ADDR_HASH_CAPACITY - UINT32_C(1);
  uint32_t pos = UINT32_C(0);
  uint32_t probe = UINT32_C(0);
  uint32_t hole = MF_CUDA_MEMORY_ADDR_HASH_CAPACITY;
  if (memory_index >= MF_CUDA_MEMORY_CAPACITY) {
    return;
  }
  mf_cuda_gate_lock(&mf_cuda_global.memory_hash_gate);
  mf_cuda_memory_addr_hash_ensure_nolock();
  if (address != UINT64_C(0)) {
    pos = (uint32_t)(mf_cuda_memory_addr_hash_key(address) & (uint64_t)mask);
    for (probe = UINT32_C(0); probe < MF_CUDA_MEMORY_ADDR_HASH_CAPACITY; ++probe) {
      const int32_t cur = mf_cuda_global.memory_addr_hash[pos];
      if (cur < 0) {
        break;
      }
      if ((uint32_t)cur == memory_index) {
        hole = pos;
        break;
      }
      pos = (pos + UINT32_C(1)) & mask;
    }
  }
  if (hole < MF_CUDA_MEMORY_ADDR_HASH_CAPACITY) {
    pos = (hole + UINT32_C(1)) & mask;
    for (probe = UINT32_C(0); probe < MF_CUDA_MEMORY_ADDR_HASH_CAPACITY; ++probe) {
      const int32_t cur = mf_cuda_global.memory_addr_hash[pos];
      uint32_t home = UINT32_C(0);
      if (cur < 0) {
        break;
      }
      home = (uint32_t)(mf_cuda_memory_addr_hash_key(
                            mf_cuda_global.memories[(uint32_t)cur].address) &
                        (uint64_t)mask);
      if (((hole - home) & mask) < ((pos - home) & mask)) {
        mf_cuda_global.memory_addr_hash[hole] = cur;
        hole = pos;
      }
      pos = (pos + UINT32_C(1)) & mask;
    }
    mf_cuda_global.memory_addr_hash[hole] = -1;
  }
  mf_cuda_memory_ranges_remove_nolock(memory_index, address);
  if (memory_index < mf_cuda_global.memory_free_hint ||
      mf_cuda_global.memory_free_hint >= MF_CUDA_MEMORY_CAPACITY) {
    mf_cuda_global.memory_free_hint = memory_index;
  }
  mf_cuda_gate_unlock(&mf_cuda_global.memory_hash_gate);
}

uint32_t mf_cuda_free_memory_slot(void) {
  uint32_t start = mf_cuda_global.memory_free_hint;
  uint32_t probe = UINT32_C(0);
  if (start >= MF_CUDA_MEMORY_CAPACITY) {
    start = UINT32_C(0);
  }
  for (probe = UINT32_C(0); probe < MF_CUDA_MEMORY_CAPACITY; ++probe) {
    uint32_t index = start + probe;
    if (index >= MF_CUDA_MEMORY_CAPACITY) {
      index -= MF_CUDA_MEMORY_CAPACITY;
    }
    if (mf_cuda_global.memories[index].active == UINT32_C(0)) {
      uint32_t next_hint = index + UINT32_C(1);
      if (next_hint >= MF_CUDA_MEMORY_CAPACITY) {
        next_hint = UINT32_C(0);
      }
      mf_cuda_global.memory_free_hint = next_hint;
      return index;
    }
  }
  return MF_CUDA_MEMORY_CAPACITY;
}

CUresult mf_cuda_activate_locked(mf_cuda_object* object, uint32_t type,
                                        uint32_t device_index, uint32_t owner_context) {
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  object->generation = mf_cuda_next_generation(object->generation);
  object->id = mf_cuda_next_id_locked();
  object->type = type;
  object->device_index = device_index;
  object->owner_context = owner_context;
  object->active = UINT32_C(1);
  object->reserved = UINT32_C(0);
  object->last_request = UINT64_C(0);
  object->default_stream_last_request = UINT64_C(0);
  object->record_stream_index = MF_CUDA_INDEX_NONE;
  object->record_stream_generation = UINT32_C(0);
  object->completion_status = (int32_t)CUDA_SUCCESS;
  status = mf_client_registry_make_handle_v1(&mf_cuda_global.registry, device_index, object->id,
                                             (uint64_t)object->generation, type, &object->handle);
  if (status != MF_SHARED_SUCCESS) {
    object->active = UINT32_C(0);
  }
  return mf_cuda_status(status);
}

CUresult mf_cuda_validate_locked(const mf_cuda_object* object, uint32_t generation,
                                        uint32_t type) {
  mf_client_fence_snapshot_v1 fence;
  if (object->active == UINT32_C(0) || object->generation != generation || object->type != type ||
      object->handle.object_id != object->id ||
      object->handle.object_generation != (uint64_t)object->generation ||
      object->handle.object_type != type) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  return mf_cuda_status(
      mf_client_registry_validate_device_v1(&mf_cuda_global.registry, &object->handle, &fence));
}

CUresult mf_cuda_validate_same_device_locked(const mf_cuda_object* object, uint32_t generation,
                                             uint32_t type, const mf_cuda_object* context) {
  if (object->active == UINT32_C(0) || object->generation != generation || object->type != type ||
      object->handle.object_id != object->id ||
      object->handle.object_generation != (uint64_t)object->generation ||
      object->handle.object_type != type) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  if (context != (const mf_cuda_object*)0 &&
      mf_registry_view_id_equal_v1(object->handle.registry_view_id,
                                   context->handle.registry_view_id) &&
      object->handle.identity_record_id == context->handle.identity_record_id &&
      object->handle.device_generation == context->handle.device_generation) {
    return CUDA_SUCCESS;
  }
  return mf_cuda_validate_locked(object, generation, type);
}

CUresult mf_cuda_lookup_token_locked(void* token, uint64_t tag, uint32_t type,
                                            mf_cuda_object* objects, uint32_t* out_index,
                                            mf_cuda_object** out_object) {
  uint32_t index = 0;
  uint32_t generation = 0;
  CUresult result = CUDA_SUCCESS;
  if (!mf_cuda_decode(token, tag, &index, &generation)) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  if (index >= (type == MF_CUDA_OBJECT_MODULE
                    ? MF_CUDA_MODULE_CAPACITY
                    : (type == MF_CUDA_OBJECT_FUNCTION
                           ? MF_CUDA_FUNCTION_CAPACITY
                           : (type == MF_CUDA_OBJECT_MEMORY ? MF_CUDA_MEMORY_CAPACITY
                                                            : MF_CUDA_OBJECT_CAPACITY)))) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  result = mf_cuda_validate_locked(&objects[index], generation, type);
  if (result == CUDA_SUCCESS) {
    *out_index = index;
    *out_object = &objects[index];
  }
  return result;
}

CUresult mf_cuda_lookup_token_same_device_locked(void* token, uint64_t tag, uint32_t type,
                                                 mf_cuda_object* objects,
                                                 const mf_cuda_object* context,
                                                 uint32_t* out_index, mf_cuda_object** out_object) {
  uint32_t index = 0;
  uint32_t generation = 0;
  CUresult result = CUDA_SUCCESS;
  if (!mf_cuda_decode(token, tag, &index, &generation)) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  if (index >= (type == MF_CUDA_OBJECT_MODULE
                    ? MF_CUDA_MODULE_CAPACITY
                    : (type == MF_CUDA_OBJECT_FUNCTION
                           ? MF_CUDA_FUNCTION_CAPACITY
                           : (type == MF_CUDA_OBJECT_MEMORY ? MF_CUDA_MEMORY_CAPACITY
                                                            : MF_CUDA_OBJECT_CAPACITY)))) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  result = mf_cuda_validate_same_device_locked(&objects[index], generation, type, context);
  if (result == CUDA_SUCCESS) {
    *out_index = index;
    *out_object = &objects[index];
  }
  return result;
}

CUresult mf_cuda_context_decoded_locked(uint32_t index, uint32_t generation,
                                        mf_cuda_object** context) {
  if (__builtin_expect(index >= MF_CUDA_OBJECT_CAPACITY, 0)) {
    return CUDA_ERROR_INVALID_CONTEXT;
  }
  mf_cuda_object* record = &mf_cuda_global.contexts[index];
  const CUresult result = mf_cuda_validate_locked(record, generation, MF_CUDA_OBJECT_CONTEXT);
  if (__builtin_expect(result == CUDA_SUCCESS, 1)) {
    *context = record;
    return CUDA_SUCCESS;
  }
  if (result == CUDA_ERROR_INVALID_HANDLE && record->generation == generation &&
      record->type == MF_CUDA_OBJECT_CONTEXT && record->active == UINT32_C(0)) {
    return CUDA_ERROR_CONTEXT_IS_DESTROYED;
  }
  return result == CUDA_ERROR_INVALID_HANDLE ? CUDA_ERROR_INVALID_CONTEXT : result;
}

CUresult mf_cuda_context_locked(CUcontext token, uint32_t* index, mf_cuda_object** context) {
  uint32_t decoded_index = 0;
  uint32_t generation = 0;
  CUresult result =
      mf_cuda_lookup_token_locked((void*)token, MF_CUDA_TAG_CONTEXT, MF_CUDA_OBJECT_CONTEXT,
                                  mf_cuda_global.contexts, index, context);
  if (result == CUDA_ERROR_INVALID_HANDLE &&
      mf_cuda_decode((void*)token, MF_CUDA_TAG_CONTEXT, &decoded_index, &generation) &&
      decoded_index < MF_CUDA_OBJECT_CAPACITY &&
      mf_cuda_global.contexts[decoded_index].generation == generation &&
      mf_cuda_global.contexts[decoded_index].type == MF_CUDA_OBJECT_CONTEXT &&
      mf_cuda_global.contexts[decoded_index].active == UINT32_C(0)) {
    return CUDA_ERROR_CONTEXT_IS_DESTROYED;
  }
  return result == CUDA_ERROR_INVALID_HANDLE ? CUDA_ERROR_INVALID_CONTEXT : result;
}

CUresult mf_cuda_current_locked(uint32_t* index, mf_cuda_object** context) {
  mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(0));
  if (state != (mf_cuda_tls_state*)0 && state->current != (CUcontext)0) {
    return mf_cuda_context_locked(state->current, index, context);
  }
  for (uint32_t i = 0; i < MF_CUDA_OBJECT_CAPACITY; ++i) {
    mf_cuda_object* record = &mf_cuda_global.contexts[i];
    if (record->active != UINT32_C(0) && record->flags != UINT32_C(0)) {
      const CUresult vres =
          mf_cuda_validate_locked(record, record->generation, MF_CUDA_OBJECT_CONTEXT);
      if (vres != CUDA_SUCCESS) {
        return vres == CUDA_ERROR_INVALID_HANDLE ? CUDA_ERROR_INVALID_CONTEXT : vres;
      }
      *index = i;
      *context = record;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_CONTEXT;
}

CUresult mf_cuda_stream_scope_locked(uint32_t context_index, const mf_cuda_object* context,
                                            mf_cuda_object* stream_record,
                                            uint32_t per_thread_default, uint32_t* stream_index,
                                            uint32_t* stream_generation, uint64_t* last_request) {
  if (stream_record != (mf_cuda_object*)0) {
    *stream_index = (uint32_t)(stream_record - mf_cuda_global.streams);
    *stream_generation = stream_record->generation;
    *last_request = stream_record->last_request;
    return CUDA_SUCCESS;
  }
  *stream_index = MF_CUDA_INDEX_NONE;
  if (per_thread_default == UINT32_C(0)) {
    *stream_generation = UINT32_C(0);
    *last_request = context->default_stream_last_request;
    return CUDA_SUCCESS;
  }
  {
    mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(0));
    mf_cuda_tls_default_stream* default_stream = (mf_cuda_tls_default_stream*)0;
    if (state == (mf_cuda_tls_state*)0 || context_index >= MF_CUDA_OBJECT_CAPACITY) {
      do { if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_INVALID_CONTEXT %s:%d\n", __func__, __LINE__); } return CUDA_ERROR_INVALID_CONTEXT; } while (0);
    }
    default_stream = &state->default_streams[context_index];
    if (default_stream->stream_generation == UINT32_C(0) ||
        default_stream->context_generation != context->generation) {
      if (mf_cuda_global.next_ptds_stream_generation == UINT32_MAX) {
        return CUDA_ERROR_OUT_OF_MEMORY;
      }
      mf_cuda_global.next_ptds_stream_generation += UINT32_C(1);
      default_stream->last_request = UINT64_C(0);
      default_stream->context_generation = context->generation;
      default_stream->stream_generation = mf_cuda_global.next_ptds_stream_generation;
    }
    *stream_generation = default_stream->stream_generation;
    *last_request = default_stream->last_request;
  }
  return CUDA_SUCCESS;
}

CUresult mf_cuda_stream_locked(CUstream token, uint32_t owner_context,
                                      mf_cuda_object** stream) {
  uint32_t index = 0;
  CUresult result = CUDA_SUCCESS;
  if (token == (CUstream)0) {
    *stream = (mf_cuda_object*)0;
    return CUDA_SUCCESS;
  }
  result = mf_cuda_lookup_token_locked((void*)token, MF_CUDA_TAG_STREAM, MF_CUDA_OBJECT_STREAM,
                                       mf_cuda_global.streams, &index, stream);
  if (result == CUDA_SUCCESS && (*stream)->owner_context != owner_context) {
    do { if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_INVALID_CONTEXT %s:%d\n", __func__, __LINE__); } return CUDA_ERROR_INVALID_CONTEXT; } while (0);
  }
  return result;
}

CUresult mf_cuda_stream_same_device_locked(CUstream token, uint32_t owner_context,
                                           const mf_cuda_object* context,
                                           mf_cuda_object** stream) {
  uint32_t index = 0;
  CUresult result = CUDA_SUCCESS;
  if (token == (CUstream)0) {
    *stream = (mf_cuda_object*)0;
    return CUDA_SUCCESS;
  }
  result = mf_cuda_lookup_token_same_device_locked((void*)token, MF_CUDA_TAG_STREAM,
                                                   MF_CUDA_OBJECT_STREAM, mf_cuda_global.streams,
                                                   context, &index, stream);
  if (result == CUDA_SUCCESS && (*stream)->owner_context != owner_context) {
    do { if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_INVALID_CONTEXT %s:%d\n", __func__, __LINE__); } return CUDA_ERROR_INVALID_CONTEXT; } while (0);
  }
  return result;
}

CUresult mf_cuda_event_locked(CUevent token, mf_cuda_object** event) {
  uint32_t index = 0;
  return mf_cuda_lookup_token_locked((void*)token, MF_CUDA_TAG_EVENT, MF_CUDA_OBJECT_EVENT,
                                     mf_cuda_global.events, &index, event);
}

static mf_cuda_object* mf_cuda_memory_lookup_nolock(uint64_t address, uint64_t count,
                                                    uint64_t* out_offset) {
  /* 1. 16-slot L1-hot MRU cache checked FIRST (avoids 256 KiB hash probe). */
  {
    const uint32_t mru_n = mf_cuda_global.memory_mru_count;
    for (uint32_t mi = UINT32_C(0); mi < mru_n; ++mi) {
      const mf_cuda_memory_range* r = &mf_cuda_global.memory_mru[mi];
      if (address >= r->addr) {
        const uint64_t off = address - r->addr;
        if (off <= r->size && count <= r->size - off && r->slot < MF_CUDA_MEMORY_CAPACITY) {
          mf_cuda_object* candidate = &mf_cuda_global.memories[r->slot];
          if (candidate->active != UINT32_C(0) && candidate->address == r->addr &&
              candidate->size == r->size) {
            if (mi >= UINT32_C(2)) {
              const mf_cuda_memory_range tmp = mf_cuda_global.memory_mru[mi];
              mf_cuda_global.memory_mru[mi] = mf_cuda_global.memory_mru[0];
              mf_cuda_global.memory_mru[0] = tmp;
            }
            *out_offset = off;
            return candidate;
          }
        }
      }
    }
  }
  /* 2. O(1) exact-base lookup for offset == 0 allocations. */
  {
    const uint32_t mask = MF_CUDA_MEMORY_ADDR_HASH_CAPACITY - UINT32_C(1);
    uint32_t pos = (uint32_t)(mf_cuda_memory_addr_hash_key(address) & (uint64_t)mask);
    uint32_t probe = UINT32_C(0);
    for (probe = UINT32_C(0); probe < MF_CUDA_MEMORY_ADDR_HASH_CAPACITY; ++probe) {
      const int32_t slot = mf_cuda_global.memory_addr_hash[pos];
      if (slot < 0) {
        break;
      }
      if ((uint32_t)slot < MF_CUDA_MEMORY_CAPACITY) {
        mf_cuda_object* candidate = &mf_cuda_global.memories[(uint32_t)slot];
        if (candidate->active != UINT32_C(0) && candidate->address == address &&
            count <= candidate->size) {
          mf_cuda_memory_mru_insert_nolock(candidate->address, candidate->size, (uint32_t)slot);
          *out_offset = UINT64_C(0);
          return candidate;
        }
      }
      pos = (pos + UINT32_C(1)) & mask;
    }
  }
  /* 3. O(log N) binary search over sorted active ranges. */
  if (mf_cuda_global.memory_range_count > UINT32_C(0)) {
    const uint32_t rcount = mf_cuda_global.memory_range_count;
    uint32_t lo = UINT32_C(0);
    uint32_t hi = rcount;
    while (lo < hi) {
      const uint32_t mid = lo + ((hi - lo) >> 1U);
      if (mf_cuda_global.memory_ranges[mid].addr <= address) {
        lo = mid + UINT32_C(1);
      } else {
        hi = mid;
      }
    }
    if (lo > UINT32_C(0)) {
      uint32_t idx = lo - UINT32_C(1);
      for (;;) {
        const mf_cuda_memory_range* r = &mf_cuda_global.memory_ranges[idx];
        const uint64_t off = address - r->addr;
        if (off <= r->size && count <= r->size - off && r->slot < MF_CUDA_MEMORY_CAPACITY) {
          mf_cuda_object* candidate = &mf_cuda_global.memories[r->slot];
          if (candidate->active != UINT32_C(0) && candidate->address == r->addr &&
              candidate->size == r->size) {
            mf_cuda_memory_mru_insert_nolock(r->addr, r->size, r->slot);
            *out_offset = off;
            return candidate;
          }
        }
        if (mf_cuda_global.memory_ranges_has_overlap == UINT32_C(0) || idx == UINT32_C(0)) {
          break;
        }
        idx -= UINT32_C(1);
      }
    }
  }
  return (mf_cuda_object*)0;
}

CUresult mf_cuda_memory_locked(CUdeviceptr pointer, size_t bytes, mf_cuda_object** memory,
                               uint64_t* offset) {
  const uint64_t address = (uint64_t)pointer;
  const uint64_t count = (uint64_t)bytes;
  mf_cuda_object* hit = (mf_cuda_object*)0;
  uint64_t hit_offset = UINT64_C(0);
  if (address == UINT64_C(0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const int need_gate =
      (mf_atomic_load_u32_relaxed(&mf_cuda_global.context_gate_bound) > UINT32_C(1)) ? 1 : 0;
  if (need_gate != 0) {
    mf_cuda_gate_lock(&mf_cuda_global.memory_hash_gate);
  }
  mf_cuda_memory_addr_hash_ensure_nolock();
  hit = mf_cuda_memory_lookup_nolock(address, count, &hit_offset);
  if (need_gate != 0) {
    mf_cuda_gate_unlock(&mf_cuda_global.memory_hash_gate);
  }
  if (hit != (mf_cuda_object*)0) {
    const CUresult result =
        mf_cuda_validate_locked(hit, hit->generation, MF_CUDA_OBJECT_MEMORY);
    if (result != CUDA_SUCCESS) {
      return result;
    }
    *offset = hit_offset;
    *memory = hit;
    return CUDA_SUCCESS;
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult mf_cuda_memory_batch_locked(uint32_t count, const uint32_t* kinds,
                                     void* const* kernel_parameters, uint32_t context_index,
                                     CUdeviceptr* pointers, mf_cuda_object** memories,
                                     uint64_t* offsets) {
  CUresult result = CUDA_SUCCESS;
  uint32_t idx = UINT32_C(0);
  mf_cuda_object* last_mem = (mf_cuda_object*)0;
  const int need_gate =
      (mf_atomic_load_u32_relaxed(&mf_cuda_global.context_gate_bound) > UINT32_C(1)) ? 1 : 0;
  if (need_gate != 0) {
    mf_cuda_gate_lock(&mf_cuda_global.memory_hash_gate);
  }
  mf_cuda_memory_addr_hash_ensure_nolock();
  {
    const uint32_t no_overlap =
        (mf_cuda_global.memory_ranges_has_overlap == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
    for (idx = UINT32_C(0); idx < count; ++idx) {
      CUdeviceptr ptr = (CUdeviceptr)0;
      mf_cuda_object* hit = (mf_cuda_object*)0;
      uint64_t hit_offset = UINT64_C(0);
      if (kinds[idx] != UINT32_C(0)) {
        pointers[idx] = (CUdeviceptr)0;
        memories[idx] = (mf_cuda_object*)0;
        offsets[idx] = UINT64_C(0);
        continue;
      }
      (void)memcpy(&ptr, kernel_parameters[idx], sizeof(ptr));
      pointers[idx] = ptr;
      if ((uint64_t)ptr == UINT64_C(0)) {
        result = CUDA_ERROR_INVALID_VALUE;
        break;
      }
      if (idx > UINT32_C(0) && kinds[idx - UINT32_C(1)] == UINT32_C(0) &&
          ptr == pointers[idx - UINT32_C(1)]) {
        memories[idx] = memories[idx - UINT32_C(1)];
        offsets[idx] = offsets[idx - UINT32_C(1)];
        continue;
      }
      if (idx > UINT32_C(1) && kinds[0] == UINT32_C(0) && ptr == pointers[0]) {
        memories[idx] = memories[0];
        offsets[idx] = offsets[0];
        continue;
      }
      if (no_overlap != UINT32_C(0) && last_mem != (mf_cuda_object*)0 &&
          (uint64_t)ptr >= last_mem->address &&
          ((uint64_t)ptr - last_mem->address) < last_mem->size) {
        memories[idx] = last_mem;
        offsets[idx] = (uint64_t)ptr - last_mem->address;
        continue;
      }
      hit = mf_cuda_memory_lookup_nolock((uint64_t)ptr, UINT64_C(1), &hit_offset);
      if (hit == (mf_cuda_object*)0) {
        result = CUDA_ERROR_INVALID_VALUE;
        break;
      }
      memories[idx] = hit;
      offsets[idx] = hit_offset;
      last_mem = hit;
    }
  }
  if (need_gate != 0) {
    mf_cuda_gate_unlock(&mf_cuda_global.memory_hash_gate);
  }
  if (result != CUDA_SUCCESS) {
    return result;
  }
  {
    const mf_cuda_object* context_ref = context_index < MF_CUDA_OBJECT_CAPACITY
                                            ? &mf_cuda_global.contexts[context_index]
                                            : (const mf_cuda_object*)0;
    for (idx = UINT32_C(0); idx < count; ++idx) {
      if (kinds[idx] != UINT32_C(0)) {
        continue;
      }
      if (idx > UINT32_C(0) && kinds[idx - UINT32_C(1)] == UINT32_C(0) &&
          memories[idx] == memories[idx - UINT32_C(1)]) {
        continue;
      }
      if (idx > UINT32_C(1) && kinds[0] == UINT32_C(0) && memories[idx] == memories[0]) {
        continue;
      }
      result = mf_cuda_validate_same_device_locked(memories[idx], memories[idx]->generation,
                                                   MF_CUDA_OBJECT_MEMORY, context_ref);
      if (result != CUDA_SUCCESS) {
        return result;
      }
      if (!mf_cuda_memory_accessible_in_context(memories[idx], context_index)) {
        return CUDA_ERROR_INVALID_CONTEXT;
      }
    }
  }
  return CUDA_SUCCESS;
}

CUresult mf_cuda_memory_batch_ptrs_locked(uint32_t count, const CUdeviceptr* pointers,
                                          uint32_t context_index, const mf_cuda_object* context,
                                          mf_cuda_object** memories, uint64_t* offsets) {
  CUresult result = CUDA_SUCCESS;
  mf_cuda_object* last_mem = (mf_cuda_object*)0;
  const int need_gate =
      (mf_atomic_load_u32_relaxed(&mf_cuda_global.context_gate_bound) > UINT32_C(1)) ? 1 : 0;
  if (need_gate != 0) {
    mf_cuda_gate_lock(&mf_cuda_global.memory_hash_gate);
  }
  mf_cuda_memory_addr_hash_ensure_nolock();
  {
    const uint32_t no_overlap =
        (mf_cuda_global.memory_ranges_has_overlap == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
    for (uint32_t idx = UINT32_C(0); idx < count; ++idx) {
      const CUdeviceptr ptr = pointers[idx];
      mf_cuda_object* hit = (mf_cuda_object*)0;
      uint64_t hit_offset = UINT64_C(0);
      if ((uint64_t)ptr == UINT64_C(0)) {
        result = CUDA_ERROR_INVALID_VALUE;
        break;
      }
      if (idx > UINT32_C(0) && ptr == pointers[idx - UINT32_C(1)]) {
        memories[idx] = memories[idx - UINT32_C(1)];
        offsets[idx] = offsets[idx - UINT32_C(1)];
        continue;
      }
      if (idx > UINT32_C(1) && ptr == pointers[0]) {
        memories[idx] = memories[0];
        offsets[idx] = offsets[0];
        continue;
      }
      if (no_overlap != UINT32_C(0) && last_mem != (mf_cuda_object*)0 &&
          (uint64_t)ptr >= last_mem->address &&
          ((uint64_t)ptr - last_mem->address) < last_mem->size) {
        memories[idx] = last_mem;
        offsets[idx] = (uint64_t)ptr - last_mem->address;
        continue;
      }
      hit = mf_cuda_memory_lookup_nolock((uint64_t)ptr, UINT64_C(1), &hit_offset);
      if (hit == (mf_cuda_object*)0) {
        result = CUDA_ERROR_INVALID_VALUE;
        break;
      }
      memories[idx] = hit;
      offsets[idx] = hit_offset;
      last_mem = hit;
    }
  }
  if (need_gate != 0) {
    mf_cuda_gate_unlock(&mf_cuda_global.memory_hash_gate);
  }
  if (result != CUDA_SUCCESS) {
    return result;
  }
  for (uint32_t idx = UINT32_C(0); idx < count; ++idx) {
    if (idx > UINT32_C(0) && memories[idx] == memories[idx - UINT32_C(1)]) {
      continue;
    }
    if (idx > UINT32_C(1) && memories[idx] == memories[0]) {
      continue;
    }
    result = mf_cuda_validate_same_device_locked(memories[idx], memories[idx]->generation,
                                                 MF_CUDA_OBJECT_MEMORY, context);
    if (result != CUDA_SUCCESS) {
      return result;
    }
    if (!mf_cuda_memory_accessible_in_context(memories[idx], context_index)) {
      return CUDA_ERROR_INVALID_CONTEXT;
    }
  }
  return CUDA_SUCCESS;
}

size_t mf_cuda_string_length(const char* text, size_t limit) {
  size_t length = 0;
  while (length < limit && text[length] != '\0') {
    ++length;
  }
  return length;
}

uint32_t mf_cuda_provider_bootstrap_abi_version(void) {
  return mf_client_fastpath_bootstrap_abi_version();
}

void mf_cuda_provider_managed_rollback_v1(void) {
  mf_cuda_lock();
  mf_cuda_close_locked();
  mf_cuda_unlock();
}

int32_t mf_cuda_provider_managed_is_pristine_v1(void) {
  int32_t pristine = INT32_C(0);
  mf_cuda_lock();
  pristine = mf_cuda_global.initialized == UINT32_C(0) && mf_cuda_global.session.socket_fd < 0 &&
                     mf_cuda_global.registry.mapping == (void*)0 &&
                     mf_cuda_global.submission.mapping == (void*)0 &&
                     mf_cuda_global.completion.mapping == (void*)0 &&
                     mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0) &&
                     mf_cuda_argument_cache_is_empty_locked() != 0 &&
                     mf_cuda_copy_cache_is_empty_locked() != 0 &&
                     mf_cuda_global.direct_host_copy_ready == UINT32_C(0) &&
                     mf_cuda_global.visible_devices == (uint32_t*)0
                 ? INT32_C(1)
                 : INT32_C(0);
  mf_cuda_unlock();
  return pristine;
}

#if defined(METAFLUX_PROVIDER_TESTING)
extern uint64_t mf_cuda_provider_test_dispatch_lock_count_v1(void);

int mf_cuda_provider_test_install_transport_v1(
    const mf_cuda_provider_test_transport_v1* transport) {
  if (transport == (const mf_cuda_provider_test_transport_v1*)0 || transport->registry_fd < 0 ||
      transport->submission_fd < 0 || transport->completion_fd < 0 ||
      transport->registry_view_id.daemon_incarnation == UINT64_C(0) ||
      transport->registry_view_id.view_serial == UINT64_C(0) ||
      transport->submission_queue_id == UINT64_C(0) ||
      transport->submission_queue_generation == UINT64_C(0) ||
      transport->completion_queue_id == UINT64_C(0) ||
      transport->completion_queue_generation == UINT64_C(0) ||
      transport->runtime_context_id == UINT64_C(0) || transport->runtime_event_id == UINT64_C(0) ||
      transport->runtime_event_generation == UINT64_C(0) ||
      transport->runtime_add_kernel_id == UINT64_C(0) || transport->control == (void*)0 ||
      transport->read_object == (void*)0) {
    return -1;
  }
  mf_cuda_lock();
  mf_cuda_close_locked();
  (void)memset(&mf_cuda_global.transport, 0, sizeof(mf_cuda_global.transport));
  mf_cuda_global.transport.registry_fd = transport->registry_fd;
  mf_cuda_global.transport.submission_fd = transport->submission_fd;
  mf_cuda_global.transport.completion_fd = transport->completion_fd;
  mf_cuda_global.transport.view_id = transport->registry_view_id;
  mf_cuda_global.transport.submission_queue_id = transport->submission_queue_id;
  mf_cuda_global.transport.submission_queue_generation = transport->submission_queue_generation;
  mf_cuda_global.transport.completion_queue_id = transport->completion_queue_id;
  mf_cuda_global.transport.completion_queue_generation = transport->completion_queue_generation;
  mf_cuda_global.transport.runtime_context_id = transport->runtime_context_id;
  mf_cuda_global.transport.runtime_event_id = transport->runtime_event_id;
  mf_cuda_global.transport.runtime_event_generation = transport->runtime_event_generation;
  mf_cuda_global.transport.runtime_add_kernel_id = transport->runtime_add_kernel_id;
  mf_cuda_global.transport.negotiated_capabilities = transport->negotiated_capabilities;
  mf_cuda_global.transport.control_context = transport->control_context;
  mf_cuda_global.transport.control = transport->control;
  mf_cuda_global.transport.read_object = transport->read_object;
  mf_cuda_global.transport.configured = UINT32_C(1);
  mf_cuda_unlock();
  return 0;
}

int mf_cuda_provider_test_set_direct_registration_v1(uint32_t local_unavailable,
                                                     mf_shared_status_v1 transport_status,
                                                     uint32_t control_status) {
  int result = -1;
  if (local_unavailable > UINT32_C(1)) {
    return -1;
  }
  mf_cuda_lock();
  if (mf_cuda_global.initialized == UINT32_C(0)) {
    mf_cuda_test_direct_registration.transport_status = transport_status;
    mf_cuda_test_direct_registration.control_status = control_status;
    mf_cuda_test_direct_registration.local_unavailable = local_unavailable;
    mf_cuda_test_direct_registration.active = UINT32_C(1);
    result = 0;
  }
  mf_cuda_unlock();
  return result;
}

uint32_t mf_cuda_provider_test_managed_is_pristine_v1(void) {
  return mf_cuda_provider_managed_is_pristine_v1() == INT32_C(1) ? UINT32_C(1) : UINT32_C(0);
}

uint64_t mf_cuda_provider_test_process_view_revision_v1(void) {
  uint64_t revision = UINT64_C(0);
  mf_cuda_lock();
  revision = mf_cuda_global.process_view_revision;
  mf_cuda_unlock();
  return revision;
}

int mf_cuda_provider_test_set_next_request_v1(uint64_t next_request) {
  int result = -1;
  mf_cuda_lock();
  if (mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0)) {
    atomic_store_explicit(&mf_cuda_global.next_request, next_request, memory_order_release);
    result = 0;
  }
  mf_cuda_unlock();
  return result;
}

int mf_cuda_provider_test_set_primary_refcount_v1(CUdevice device, uint32_t refcount) {
  uint32_t index = UINT32_C(0);
  uint32_t registry_index = UINT32_C(0);
  int result = -1;
  mf_cuda_lock();
  if (refcount != UINT32_C(0) && mf_cuda_require_locked() == CUDA_SUCCESS &&
      mf_cuda_registry_index_locked(device, &registry_index) == CUDA_SUCCESS) {
    for (index = UINT32_C(0); index < MF_CUDA_OBJECT_CAPACITY; ++index) {
      mf_cuda_object* record = &mf_cuda_global.contexts[index];
      if (record->active != UINT32_C(0) && record->flags != UINT32_C(0) &&
          record->device_index == registry_index) {
        record->aux = refcount;
        result = 0;
        break;
      }
    }
  }
  mf_cuda_unlock();
  return result;
}

uint32_t mf_cuda_provider_test_pending_count_v1(void) {
  uint32_t count = UINT32_C(0);
  mf_cuda_lock();
  count = mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count);
  mf_cuda_unlock();
  return count;
}

uint32_t mf_cuda_provider_test_pending_capacity_v1(void) { return MF_CUDA_PENDING_CAPACITY; }

uint32_t mf_cuda_provider_test_async_error_count_v1(void) {
  uint32_t count = UINT32_C(0);
  uint32_t index = UINT32_C(0);
  mf_cuda_lock();
  for (index = UINT32_C(0); index < MF_CUDA_PENDING_CAPACITY; ++index) {
    count += mf_atomic_load_u32_acquire(&mf_cuda_global.async_errors[index].active) ==
                     MF_CUDA_ASYNC_ERROR_READY
                 ? UINT32_C(1)
                 : UINT32_C(0);
  }
  mf_cuda_unlock();
  return count;
}

uint32_t mf_cuda_provider_test_active_waiter_count_v1(void) {
  return atomic_load_explicit(&mf_cuda_global.active_waiters, memory_order_acquire);
}

void mf_cuda_provider_test_get_path_counters_v1(mf_cuda_provider_test_path_counters_v1* counters) {
  if (counters == (mf_cuda_provider_test_path_counters_v1*)0) {
    return;
  }
  counters->dispatch_lock_acquisitions = mf_cuda_provider_test_dispatch_lock_count_v1();
  counters->global_lock_acquisitions = (uint64_t)atomic_load_explicit(
      &mf_cuda_global.global_lock_acquisitions, memory_order_relaxed);
  counters->queue_gate_acquisitions =
      (uint64_t)atomic_load_explicit(&mf_cuda_global.queue_gate_acquisitions, memory_order_relaxed);
  counters->heap_allocation_attempts = (uint64_t)atomic_load_explicit(
      &mf_cuda_global.heap_allocation_attempts, memory_order_relaxed);
}

void mf_cuda_provider_test_reset_managed_v1(void) {
  mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(0));
  uint32_t lock_depth = UINT32_C(0);
  uint32_t queue_depth = UINT32_C(0);
  mf_cuda_lock();
  mf_cuda_close_locked();
  (void)memset(&mf_cuda_global.transport, 0, sizeof(mf_cuda_global.transport));
  (void)memset(mf_cuda_global.contexts, 0, sizeof(mf_cuda_global.contexts));
  (void)memset(mf_cuda_global.modules, 0, sizeof(mf_cuda_global.modules));
  (void)memset(mf_cuda_global.functions, 0, sizeof(mf_cuda_global.functions));
  mf_cuda_module_reset_test_state_locked();
  (void)memset(mf_cuda_global.memories, 0, sizeof(mf_cuda_global.memories));
  mf_cuda_global.memory_bound = UINT32_C(0);
  mf_cuda_memory_addr_hash_clear_locked();
  (void)memset(mf_cuda_global.streams, 0, sizeof(mf_cuda_global.streams));
  (void)memset(mf_cuda_global.events, 0, sizeof(mf_cuda_global.events));
  (void)memset(mf_cuda_global.pending, 0, sizeof(mf_cuda_global.pending));
  mf_cuda_pending_tables_clear_locked();
  (void)memset(mf_cuda_global.async_errors, 0, sizeof(mf_cuda_global.async_errors));
  (void)memset(mf_cuda_global.argument_cache, 0, sizeof(mf_cuda_global.argument_cache));
  mf_cuda_argument_cache_hash_clear_locked();
  mf_cuda_global.argument_cache_clock = UINT32_C(0);
  (void)memset(mf_cuda_global.copy_cache, 0, sizeof(mf_cuda_global.copy_cache));
  atomic_store_explicit(&mf_cuda_global.pending_bound, UINT32_C(0), memory_order_release);
  atomic_store_explicit(&mf_cuda_global.pending_slot_hint, UINT32_C(0), memory_order_release);
  atomic_store_explicit(&mf_cuda_global.completion_ready_count, UINT32_C(0), memory_order_release);
  atomic_store_explicit(&mf_cuda_global.active_graph_captures, UINT32_C(0), memory_order_release);
  atomic_store_explicit(&mf_cuda_global.argument_cache_bound, UINT32_C(0), memory_order_release);
  atomic_store_explicit(&mf_cuda_global.copy_cache_bound, UINT32_C(0), memory_order_release);
  (void)memset(&mf_cuda_test_direct_registration, 0, sizeof(mf_cuda_test_direct_registration));
  mf_cuda_global.next_id = UINT64_C(0);
  atomic_store_explicit(&mf_cuda_global.next_request, UINT64_C(0), memory_order_release);
  mf_cuda_global.next_address = UINT64_C(0);
  mf_atomic_store_u64_release(&mf_cuda_global.next_timeline, UINT64_C(0));
  mf_atomic_store_u32_release(&mf_cuda_global.pending_count, UINT32_C(0));
  atomic_store_explicit(&mf_cuda_global.async_error_count, UINT32_C(0), memory_order_release);
  mf_atomic_store_u32_release(&mf_cuda_global.transport_error, (uint32_t)CUDA_SUCCESS);
  if (state != (mf_cuda_tls_state*)0) {
    lock_depth = state->lock_depth;
    queue_depth = state->queue_depth;
    (void)memset(state, 0, sizeof(*state));
    state->lock_depth = lock_depth;
    state->queue_depth = queue_depth;
    state->queue_context_index = MF_CUDA_INDEX_NONE;
  }
  mf_cuda_unlock();
}
#endif
