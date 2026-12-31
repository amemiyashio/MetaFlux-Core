#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "provider_internal.h"

_Static_assert(MF_CUDA_ARGUMENT_CACHE_CAPACITY == UINT32_C(16384),
               "Batch 118 requires 16K argument cache capacity");
_Static_assert(MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY == UINT32_C(32768) &&
                   (MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY &
                    (MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY - UINT32_C(1))) == UINT32_C(0),
               "Batch 118 requires 32K power-of-2 argument cache hash capacity");
_Static_assert(MF_CUDA_MEMORY_CAPACITY == UINT32_C(24576),
               "Batch 118 requires 24K memory slot capacity");
_Static_assert(MF_CUDA_MEMORY_ADDR_HASH_CAPACITY == UINT32_C(65536) &&
                   (MF_CUDA_MEMORY_ADDR_HASH_CAPACITY &
                    (MF_CUDA_MEMORY_ADDR_HASH_CAPACITY - UINT32_C(1))) == UINT32_C(0),
               "Batch 118 requires 64K power-of-2 memory address hash capacity");

#include <sys/prctl.h>
#include <sys/socket.h>

int mf_cuda_entry_trace_enabled(void) {
  static int enabled = -1;
  if (enabled < 0) {
    enabled = getenv("METAFLUX_TRACE_STUBS") != (void*)0 ? 1 : 0;
  }
  return enabled;
}
mf_cuda_state mf_cuda_global = {.lock = ATOMIC_FLAG_INIT,
                                       .active_waiters = UINT32_C(0),
                                       .session = {.registry = {.owned_fd = -1},
                                                   .submission = {.owned_fd = -1},
                                                   .completion = {.owned_fd = -1},
                                                   .socket_fd = -1},
                                       .registry = {.owned_fd = -1},
                                       .submission = {.owned_fd = -1},
                                       .completion = {.owned_fd = -1},
#if METAFLUX_PROVIDER_CDEV
                                       .cdev_session = {.submission = {.owned_fd = -1},
                                                         .completion = {.owned_fd = -1},
                                                         .device_fd = -1,
                                                         .submission_eventfd = -1,
                                                         .completion_eventfd = -1},
                                       .cdev_payload = {.device_fd = -1},
#endif
};
static pthread_key_t mf_cuda_tls_key;
static pthread_once_t mf_cuda_tls_once = PTHREAD_ONCE_INIT;
static int mf_cuda_tls_key_status = -1;
#if defined(__GNUC__) || defined(__clang__)
static _Thread_local mf_cuda_tls_state* mf_cuda_tls_cached
    __attribute__((tls_model("initial-exec"))) = (mf_cuda_tls_state*)0;
#else
static _Thread_local mf_cuda_tls_state* mf_cuda_tls_cached = (mf_cuda_tls_state*)0;
#endif
#if defined(METAFLUX_PROVIDER_TESTING)
mf_cuda_direct_registration_override mf_cuda_test_direct_registration;
#endif

static void mf_cuda_tls_destructor(void* ptr) {
  mf_cuda_tls_cached = (mf_cuda_tls_state*)0;
  free(ptr);
}

static void mf_cuda_make_tls_key(void) {
  mf_cuda_tls_key_status = pthread_key_create(&mf_cuda_tls_key, mf_cuda_tls_destructor);
}

static void* mf_cuda_heap_calloc(size_t count, size_t size) {
#if defined(METAFLUX_PROVIDER_TESTING)
  (void)atomic_fetch_add_explicit(&mf_cuda_global.heap_allocation_attempts, UINT64_C(1),
                                  memory_order_relaxed);
#endif
  return calloc(count, size);
}

static void* mf_cuda_heap_malloc(size_t size) {
#if defined(METAFLUX_PROVIDER_TESTING)
  (void)atomic_fetch_add_explicit(&mf_cuda_global.heap_allocation_attempts, UINT64_C(1),
                                  memory_order_relaxed);
#endif
  return malloc(size);
}

mf_cuda_tls_state* mf_cuda_thread_state(uint32_t create) {
  mf_cuda_tls_state* state = mf_cuda_tls_cached;
  if (state != (mf_cuda_tls_state*)0) {
    return state;
  }
  if (pthread_once(&mf_cuda_tls_once, mf_cuda_make_tls_key) != 0 || mf_cuda_tls_key_status != 0) {
    return (mf_cuda_tls_state*)0;
  }
  state = (mf_cuda_tls_state*)pthread_getspecific(mf_cuda_tls_key);
  if (state == (mf_cuda_tls_state*)0 && create != UINT32_C(0)) {
    state = (mf_cuda_tls_state*)mf_cuda_heap_calloc((size_t)1, sizeof(*state));
    if (state == (mf_cuda_tls_state*)0 || pthread_setspecific(mf_cuda_tls_key, state) != 0) {
      free(state);
      return (mf_cuda_tls_state*)0;
    }
    state->queue_context_index = MF_CUDA_INDEX_NONE;
  }
  mf_cuda_tls_cached = state;
  return state;
}

int mf_cuda_decode(const void* token, uint64_t tag, uint32_t* index, uint32_t* generation);

void mf_cuda_gate_lock(uint32_t* gate) {
  uint32_t expected = UINT32_C(0);
  while (!mf_atomic_compare_exchange_u32_seq_cst(gate, &expected, UINT32_C(1))) {
    expected = UINT32_C(0);
    (void)sched_yield();
  }
}

void mf_cuda_gate_unlock(uint32_t* gate) { mf_atomic_store_u32_release(gate, UINT32_C(0)); }

/* A warm call owns only its current context. Different contexts submit concurrently. */
CUresult mf_cuda_queue_lock_with_tls(uint32_t create_thread_state, mf_cuda_tls_state** out_tls,
                                     uint32_t* out_context_index,
                                     uint32_t* out_context_generation) {
  mf_cuda_tls_state* state = mf_cuda_thread_state(create_thread_state);
  uint32_t context_index = UINT32_C(0);
  uint32_t context_generation = UINT32_C(0);
  if (__builtin_expect(state == (mf_cuda_tls_state*)0, 0)) {
    return create_thread_state == UINT32_C(0) ? CUDA_ERROR_INVALID_CONTEXT
                                              : CUDA_ERROR_OUT_OF_MEMORY;
  }
  if (__builtin_expect(state->current == (CUcontext)0 ||
                           !mf_cuda_decode((void*)state->current, MF_CUDA_TAG_CONTEXT,
                                           &context_index, &context_generation) ||
                           context_index >= MF_CUDA_OBJECT_CAPACITY,
                       0)) {
    do { if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_INVALID_CONTEXT %s:%d\n", __func__, __LINE__); } return CUDA_ERROR_INVALID_CONTEXT; } while (0);
  }
  if (__builtin_expect(
          context_index >= mf_atomic_load_u32_acquire(&mf_cuda_global.context_gate_bound), 0)) {
    do { if (mf_cuda_entry_trace_enabled() != 0) { fprintf(stderr, "MF_INVALID_CONTEXT %s:%d\n", __func__, __LINE__); } return CUDA_ERROR_INVALID_CONTEXT; } while (0);
  }
  if (__builtin_expect(state->queue_depth != UINT32_C(0), 0)) {
    if (state->queue_depth == UINT32_MAX || state->queue_context_index != context_index) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    state->queue_depth += UINT32_C(1);
    if (out_tls != (mf_cuda_tls_state**)0) {
      *out_tls = state;
    }
    if (out_context_index != (uint32_t*)0) {
      *out_context_index = context_index;
    }
    if (out_context_generation != (uint32_t*)0) {
      *out_context_generation = context_generation;
    }
    return CUDA_SUCCESS;
  }
  mf_cuda_gate_lock(&mf_cuda_global.context_gates[context_index]);
  state->queue_depth = UINT32_C(1);
  state->queue_context_index = context_index;
#if defined(METAFLUX_PROVIDER_TESTING)
  (void)atomic_fetch_add_explicit(&mf_cuda_global.queue_gate_acquisitions, UINT64_C(1),
                                  memory_order_relaxed);
#endif
  if (out_tls != (mf_cuda_tls_state**)0) {
    *out_tls = state;
  }
  if (out_context_index != (uint32_t*)0) {
    *out_context_index = context_index;
  }
  if (out_context_generation != (uint32_t*)0) {
    *out_context_generation = context_generation;
  }
  return CUDA_SUCCESS;
}

CUresult mf_cuda_queue_lock(uint32_t create_thread_state) {
  return mf_cuda_queue_lock_with_tls(create_thread_state, (mf_cuda_tls_state**)0, (uint32_t*)0,
                                     (uint32_t*)0);
}

void mf_cuda_queue_unlock_tls(mf_cuda_tls_state* state) {
  if (__builtin_expect(state == (mf_cuda_tls_state*)0 || state->queue_depth == UINT32_C(0), 0)) {
    return;
  }
  state->queue_depth -= UINT32_C(1);
  if (__builtin_expect(state->queue_depth == UINT32_C(0), 1)) {
    mf_cuda_gate_unlock(&mf_cuda_global.context_gates[state->queue_context_index]);
    state->queue_context_index = MF_CUDA_INDEX_NONE;
  }
}

void mf_cuda_queue_unlock(void) {
  mf_cuda_queue_unlock_tls(mf_cuda_thread_state(UINT32_C(0)));
}

void mf_cuda_lock(void) {
  mf_cuda_tls_state* state = (mf_cuda_tls_state*)0;
  uint32_t context_index = UINT32_C(0);
  uint32_t bound = UINT32_C(0);
  state = mf_cuda_thread_state(UINT32_C(1));
  if (state == (mf_cuda_tls_state*)0) {
    return;
  }
  if (state->lock_depth != UINT32_C(0)) {
    if (state->lock_depth == UINT32_MAX) {
      return;
    }
    state->lock_depth += UINT32_C(1);
    return;
  }
  while (atomic_flag_test_and_set_explicit(&mf_cuda_global.lock, memory_order_acquire)) {
    (void)sched_yield();
  }
  bound = mf_atomic_load_u32_acquire(&mf_cuda_global.context_gate_bound);
  mf_cuda_global.locked_gate_bound = bound;
  for (context_index = UINT32_C(0); context_index < bound; ++context_index) {
    mf_cuda_gate_lock(&mf_cuda_global.context_gates[context_index]);
  }
#if defined(METAFLUX_PROVIDER_TESTING)
  (void)atomic_fetch_add_explicit(&mf_cuda_global.global_lock_acquisitions, UINT64_C(1),
                                  memory_order_relaxed);
#endif
  state->lock_depth = UINT32_C(1);
}

void mf_cuda_unlock(void) {
  mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(0));
  uint32_t context_index = UINT32_C(0);
  if (state != (mf_cuda_tls_state*)0 && state->lock_depth > UINT32_C(1)) {
    state->lock_depth -= UINT32_C(1);
    return;
  }
  if (state != (mf_cuda_tls_state*)0 && state->lock_depth == UINT32_C(0)) {
    return;
  }
  if (state != (mf_cuda_tls_state*)0) {
    state->lock_depth = UINT32_C(0);
  }
  context_index = mf_cuda_global.locked_gate_bound;
  while (context_index != UINT32_C(0)) {
    --context_index;
    mf_cuda_gate_unlock(&mf_cuda_global.context_gates[context_index]);
  }
  atomic_flag_clear_explicit(&mf_cuda_global.lock, memory_order_release);
}

mf_shared_status_v1 mf_cuda_wait_deadline(uint64_t timeout_ns, uint64_t* out_deadline_ns) {
  struct timespec now;
  uint64_t now_ns = UINT64_C(0);
  if (out_deadline_ns == (uint64_t*)0 || clock_gettime(CLOCK_MONOTONIC, &now) != 0 ||
      now.tv_sec < 0) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  now_ns = (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
  *out_deadline_ns = timeout_ns > UINT64_MAX - now_ns ? UINT64_MAX : now_ns + timeout_ns;
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 mf_cuda_wait_ring_locked(mf_client_ring_v1* ring, uint32_t readable,
                                                    uint64_t deadline_ns) {
  mf_cuda_tls_state* state = mf_cuda_thread_state(UINT32_C(0));
  struct timespec now;
  uint64_t now_ns = UINT64_C(0);
  uint64_t remaining_ns = UINT64_C(0);
  uint64_t slice_ns = MF_CUDA_WAIT_SLICE_NS;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  const uint32_t state_gate_held =
      state != (mf_cuda_tls_state*)0 && state->lock_depth != UINT32_C(0) ? UINT32_C(1)
                                                                         : UINT32_C(0);
  const uint32_t saved_queue_depth =
      (state != (mf_cuda_tls_state*)0 && state_gate_held == UINT32_C(0)) ? state->queue_depth
                                                                         : UINT32_C(0);
  const uint32_t saved_queue_ctx =
      (saved_queue_depth != UINT32_C(0)) ? state->queue_context_index : MF_CUDA_INDEX_NONE;
  if (mf_cuda_global.closing != UINT32_C(0)) {
    return MF_SHARED_TERMINAL_VIEW;
  }
  if (deadline_ns != UINT64_C(0)) {
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0 || now.tv_sec < 0) {
      return MF_SHARED_SYSTEM_ERROR;
    }
    now_ns = (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
    if (now_ns >= deadline_ns) {
      return MF_SHARED_TIMEOUT;
    }
    remaining_ns = deadline_ns - now_ns;
    slice_ns = remaining_ns < MF_CUDA_WAIT_SLICE_NS ? remaining_ns : MF_CUDA_WAIT_SLICE_NS;
  }
  (void)atomic_fetch_add_explicit(&mf_cuda_global.active_waiters, UINT32_C(1),
                                  memory_order_acq_rel);
  if (state_gate_held != UINT32_C(0)) {
    mf_cuda_unlock();
  } else if (saved_queue_depth != UINT32_C(0) && saved_queue_ctx < MF_CUDA_OBJECT_CAPACITY) {
    state->queue_depth = UINT32_C(0);
    state->queue_context_index = MF_CUDA_INDEX_NONE;
    mf_cuda_gate_unlock(&mf_cuda_global.context_gates[saved_queue_ctx]);
  }
  status = readable != UINT32_C(0) ? mf_client_ring_wait_readable_v1(ring, slice_ns)
                                   : mf_client_ring_wait_writable_v1(ring, slice_ns);
  if (state_gate_held != UINT32_C(0)) {
    mf_cuda_lock();
  } else if (saved_queue_depth != UINT32_C(0) && saved_queue_ctx < MF_CUDA_OBJECT_CAPACITY) {
    mf_cuda_gate_lock(&mf_cuda_global.context_gates[saved_queue_ctx]);
    state->queue_context_index = saved_queue_ctx;
    state->queue_depth = saved_queue_depth;
  }
  (void)atomic_fetch_sub_explicit(&mf_cuda_global.active_waiters, UINT32_C(1),
                                  memory_order_acq_rel);
  if (mf_cuda_global.closing != UINT32_C(0)) {
    return MF_SHARED_TERMINAL_VIEW;
  }
  if (status == MF_SHARED_TIMEOUT && (deadline_ns == UINT64_C(0) || slice_ns < remaining_ns)) {
    return MF_SHARED_RETRY;
  }
  return status;
}

uint32_t mf_cuda_next_generation(uint32_t generation) {
  generation += UINT32_C(1);
  return generation == UINT32_C(0) ? UINT32_C(1) : generation;
}

uint64_t mf_cuda_next_id_locked(void) {
  mf_cuda_global.next_id += UINT64_C(1);
  if (mf_cuda_global.next_id == UINT64_C(0)) {
    mf_cuda_global.next_id = UINT64_C(1);
  }
  return mf_cuda_global.next_id;
}

CUresult mf_cuda_next_request_locked(uint64_t* out_request_id) {
  if (__builtin_expect(out_request_id == (uint64_t*)0, 0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (__builtin_expect(
          mf_atomic_load_u32_relaxed(&mf_cuda_global.context_gate_bound) <= UINT32_C(1), 1)) {
    const uint64_t prev = atomic_load_explicit(&mf_cuda_global.next_request, memory_order_relaxed);
    if (__builtin_expect(prev == UINT64_MAX, 0)) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    const uint64_t next = prev + UINT64_C(1);
    atomic_store_explicit(&mf_cuda_global.next_request, next, memory_order_relaxed);
    *out_request_id = next;
    return CUDA_SUCCESS;
  }
  if (atomic_load_explicit(&mf_cuda_global.next_request, memory_order_relaxed) == UINT64_MAX) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  {
    const uint64_t prev =
        atomic_fetch_add_explicit(&mf_cuda_global.next_request, UINT64_C(1), memory_order_relaxed);
    if (prev == UINT64_MAX) {
      atomic_store_explicit(&mf_cuda_global.next_request, UINT64_MAX, memory_order_relaxed);
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    *out_request_id = prev + UINT64_C(1);
    return CUDA_SUCCESS;
  }
}

CUresult mf_cuda_next_timeline_locked(uint64_t* out_timeline) {
  uint64_t current = UINT64_C(0);
  if (out_timeline == (uint64_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  current = mf_atomic_load_u64_acquire(&mf_cuda_global.next_timeline);
  for (;;) {
    uint64_t expected = current;
    if (current == UINT64_MAX) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (mf_atomic_compare_exchange_u64_seq_cst(&mf_cuda_global.next_timeline, &expected,
                                               current + UINT64_C(1))) {
      *out_timeline = current + UINT64_C(1);
      return CUDA_SUCCESS;
    }
    current = expected;
  }
}

uint64_t mf_cuda_token(uint64_t tag, uint32_t index, uint32_t generation) {
  return tag | ((uint64_t)(index + UINT32_C(1)) << 32U) | (uint64_t)generation;
}

int mf_cuda_decode(const void* token, uint64_t tag, uint32_t* index, uint32_t* generation) {
  const uint64_t value = (uint64_t)(uintptr_t)token;
  const uint64_t encoded_index = (value & MF_CUDA_INDEX_MASK) >> 32U;
  if ((value & MF_CUDA_TAG_MASK) != tag || encoded_index == UINT64_C(0) ||
      encoded_index > (uint64_t)MF_CUDA_MODULE_CAPACITY ||
      (value & MF_CUDA_GENERATION_MASK) == UINT64_C(0)) {
    return 0;
  }
  *index = (uint32_t)(encoded_index - UINT64_C(1));
  *generation = (uint32_t)(value & MF_CUDA_GENERATION_MASK);
  return 1;
}

CUresult mf_cuda_status(mf_shared_status_v1 status) {
  switch (status) {
  case MF_SHARED_SUCCESS:
    return CUDA_SUCCESS;
  case MF_SHARED_WOULD_BLOCK:
  case MF_SHARED_TIMEOUT:
  case MF_SHARED_INTERRUPTED:
  case MF_SHARED_RETRY:
    return CUDA_ERROR_NOT_READY;
  case MF_SHARED_STALE_HANDLE:
    return CUDA_ERROR_INVALID_HANDLE;
  case MF_SHARED_DEVICE_LOST:
    return CUDA_ERROR_CONTEXT_IS_DESTROYED;
  case MF_SHARED_TERMINAL_VIEW:
    return CUDA_ERROR_DEINITIALIZED;
  case MF_SHARED_INVALID_ARGUMENT:
  case MF_SHARED_MALFORMED:
  case MF_SHARED_OVERFLOW:
    return CUDA_ERROR_INVALID_VALUE;
  case MF_SHARED_RESOURCE_EXHAUSTED:
    return CUDA_ERROR_OUT_OF_MEMORY;
  case MF_SHARED_NOT_SUPPORTED:
    if (getenv("METAFLUX_TRACE_STUBS") != (void*)0) {
      fprintf(stderr, "MF_NS_MAP ret=%p\n", __builtin_return_address(0));
    }
    return CUDA_ERROR_NOT_SUPPORTED;
  case MF_SHARED_SYSTEM_ERROR:
  default:
    return CUDA_ERROR_UNKNOWN;
  }
}

static CUresult mf_cuda_control_status(uint32_t status) {
  switch (status) {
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

void mf_cuda_payload_initialize_empty(mf_client_payload_v1* payload) {
  (void)memset(payload, 0, sizeof(*payload));
  payload->owned_fd = -1;
}

static CUresult mf_cuda_control_payload_serialized(uint16_t opcode, uint16_t flags,
                                                   uint64_t object_id, uint64_t argument,
                                                   const void* payload, uint64_t payload_size,
                                                   uint64_t* out_id, uint64_t* out_generation,
                                                   mf_client_payload_v1* retained_payload) {
  mf_client_control_request_v1 request;
  mf_client_control_response_v1 response;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  uint32_t control_status = MF_CLIENT_CONTROL_INTERNAL_ERROR;
  if (mf_cuda_global.transport.control != (void*)0) {
    uint64_t request_id = UINT64_C(0);
    const CUresult request_result = mf_cuda_next_request_locked(&request_id);
    if (request_result != CUDA_SUCCESS) {
      return request_result;
    }
    mf_client_control_request_init_v1(
        &request, opcode, flags, request_id, mf_cuda_global.transport.view_id.daemon_incarnation,
        mf_cuda_global.transport.view_id.view_serial, object_id, argument);
    status = mf_cuda_global.transport.control(mf_cuda_global.transport.control_context, &request,
                                              (const uint8_t*)payload, payload_size, &response);
    if (status != MF_SHARED_SUCCESS ||
        mf_client_control_response_validate_v1(&response) != MF_CLIENT_CONTROL_OK ||
        mf_client_load_le64_v1(response.bytes + 24) != request_id ||
        mf_client_load_le64_v1(response.bytes + 32) !=
            mf_cuda_global.transport.view_id.daemon_incarnation ||
        mf_client_load_le64_v1(response.bytes + 40) !=
            mf_cuda_global.transport.view_id.view_serial) {
      return status == MF_SHARED_SUCCESS ? CUDA_ERROR_UNKNOWN : mf_cuda_status(status);
    }
  } else if (mf_cuda_global.session.socket_fd >= 0) {
    mf_client_payload_v1 created_payload;
    int32_t payload_fd = -1;
    CUresult result = CUDA_SUCCESS;
    mf_cuda_payload_initialize_empty(&created_payload);
    if (payload_size != UINT64_C(0)) {
      const uint32_t payload_flags = (flags & MF_CLIENT_CONTROL_FLAG_WRITE) != UINT16_C(0)
                                         ? MF_CLIENT_PAYLOAD_WRITABLE_V1
                                         : UINT32_C(0);
      if (payload == (const void*)0 || (flags & MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD) == UINT16_C(0)) {
        return CUDA_ERROR_INVALID_VALUE;
      }
      status = mf_client_payload_create_v1((const uint8_t*)payload, payload_size, payload_flags,
                                           &created_payload);
      if (status != MF_SHARED_SUCCESS) {
        return mf_cuda_status(status);
      }
      payload_fd = mf_client_payload_borrow_fd_v1(&created_payload);
    } else if ((flags & MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD) != UINT16_C(0)) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    status = mf_client_session_control_v1(&mf_cuda_global.session, opcode, flags, object_id,
                                          argument, payload_fd, &response, (int32_t*)0);
    if (status != MF_SHARED_SUCCESS) {
      result = mf_cuda_status(status);
    } else {
      control_status = mf_client_load_le32_v1(response.bytes + 12);
      result = mf_cuda_control_status(control_status);
    }
    if (result == CUDA_SUCCESS && retained_payload != (mf_client_payload_v1*)0 &&
        created_payload.mapping != (void*)0) {
      *retained_payload = created_payload;
      mf_cuda_payload_initialize_empty(&created_payload);
    }
    mf_client_payload_close_v1(&created_payload);
    if (result != CUDA_SUCCESS) {
      return result;
    }
  } else {
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  control_status = mf_client_load_le32_v1(response.bytes + 12);
  if (control_status == MF_CLIENT_CONTROL_OK) {
    if (out_id != (uint64_t*)0) {
      *out_id = mf_client_load_le64_v1(response.bytes + 48);
    }
    if (out_generation != (uint64_t*)0) {
      *out_generation = mf_client_load_le64_v1(response.bytes + 56);
    }
  }
  return mf_cuda_control_status(control_status);
}

CUresult mf_cuda_control_payload_locked(uint16_t opcode, uint16_t flags, uint64_t object_id,
                                               uint64_t argument, const void* payload,
                                               uint64_t payload_size, uint64_t* out_id,
                                               uint64_t* out_generation,
                                               mf_client_payload_v1* retained_payload) {
  CUresult result = CUDA_SUCCESS;
  mf_cuda_gate_lock(&mf_cuda_global.control_gate);
  result =
      mf_cuda_control_payload_serialized(opcode, flags, object_id, argument, payload, payload_size,
                                         out_id, out_generation, retained_payload);
  mf_cuda_gate_unlock(&mf_cuda_global.control_gate);
  return result;
}

CUresult mf_cuda_control_locked(uint16_t opcode, uint16_t flags, uint64_t object_id,
                                       uint64_t argument, const void* payload,
                                       uint64_t payload_size, uint64_t* out_id,
                                       uint64_t* out_generation) {
  return mf_cuda_control_payload_locked(opcode, flags, object_id, argument, payload, payload_size,
                                        out_id, out_generation, (mf_client_payload_v1*)0);
}

static mf_cuda_direct_registration_result
mf_cuda_classify_direct_registration(uint32_t local_unavailable,
                                     mf_shared_status_v1 transport_status, uint32_t control_status,
                                     CUresult* out_failure) {
  *out_failure = CUDA_SUCCESS;
  if (local_unavailable != UINT32_C(0)) {
    return MF_CUDA_DIRECT_REGISTRATION_FALLBACK;
  }
  if (transport_status != MF_SHARED_SUCCESS) {
    *out_failure = transport_status == MF_SHARED_SYSTEM_ERROR ? CUDA_ERROR_SYSTEM_NOT_READY
                                                              : mf_cuda_status(transport_status);
    return MF_CUDA_DIRECT_REGISTRATION_FATAL;
  }
  if (control_status == MF_CLIENT_CONTROL_OK) {
    return MF_CUDA_DIRECT_REGISTRATION_READY;
  }
  if (control_status == MF_CLIENT_CONTROL_UNSUPPORTED ||
      control_status == MF_CLIENT_CONTROL_INVALID_ARGUMENT) {
    return MF_CUDA_DIRECT_REGISTRATION_FALLBACK;
  }
  *out_failure = mf_cuda_control_status(control_status);
  return MF_CUDA_DIRECT_REGISTRATION_FATAL;
}

static mf_cuda_direct_registration_result
mf_cuda_register_host_address_space_locked(CUresult* out_failure) {
  mf_client_control_response_v1 response;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  uint32_t control_status = MF_CLIENT_CONTROL_INTERNAL_ERROR;
  int32_t memory_fd = -1;
#if defined(METAFLUX_PROVIDER_TESTING)
  if (mf_cuda_test_direct_registration.active != UINT32_C(0)) {
    return mf_cuda_classify_direct_registration(mf_cuda_test_direct_registration.local_unavailable,
                                                mf_cuda_test_direct_registration.transport_status,
                                                mf_cuda_test_direct_registration.control_status,
                                                out_failure);
  }
#endif
  memory_fd = open("/proc/self/mem", O_RDWR | O_CLOEXEC);
  if (memory_fd < 0) {
    return mf_cuda_classify_direct_registration(UINT32_C(1), MF_SHARED_SUCCESS,
                                                MF_CLIENT_CONTROL_INTERNAL_ERROR, out_failure);
  }
  if (mf_cuda_global.session.socket_fd < 0) {
    (void)close(memory_fd);
    return mf_cuda_classify_direct_registration(UINT32_C(0), MF_SHARED_SYSTEM_ERROR,
                                                MF_CLIENT_CONTROL_INTERNAL_ERROR, out_failure);
  }
#if defined(PR_SET_PTRACER) && defined(SO_PEERCRED)
  {
    struct ucred peer_cred;
    socklen_t peer_len = (socklen_t)sizeof(peer_cred);
    if (getsockopt(mf_cuda_global.session.socket_fd, SOL_SOCKET, SO_PEERCRED, &peer_cred,
                   &peer_len) == 0 &&
        peer_len == (socklen_t)sizeof(peer_cred) && peer_cred.pid > 0) {
      (void)prctl(PR_SET_PTRACER, (unsigned long)peer_cred.pid, 0UL, 0UL, 0UL);
    }
  }
#endif
  mf_cuda_gate_lock(&mf_cuda_global.control_gate);
  status = mf_client_session_control_v1(
      &mf_cuda_global.session, MF_CLIENT_CONTROL_HOST_ADDRESS_SPACE_REGISTER_V1,
      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ |
          MF_CLIENT_CONTROL_FLAG_WRITE,
      mf_cuda_global.transport.runtime_context_id, UINT64_C(0), memory_fd, &response, (int32_t*)0);
  (void)close(memory_fd);
  if (status != MF_SHARED_SUCCESS) {
    mf_cuda_gate_unlock(&mf_cuda_global.control_gate);
    return mf_cuda_classify_direct_registration(UINT32_C(0), status, control_status, out_failure);
  }
  control_status = mf_client_load_le32_v1(response.bytes + 12);
  mf_cuda_gate_unlock(&mf_cuda_global.control_gate);
  return mf_cuda_classify_direct_registration(UINT32_C(0), status, control_status, out_failure);
}

static void mf_cuda_take_session_mappings_locked(void) {
  mf_cuda_global.registry = mf_cuda_global.session.registry;
  mf_cuda_global.submission = mf_cuda_global.session.submission;
  mf_cuda_global.completion = mf_cuda_global.session.completion;
  (void)memset(&mf_cuda_global.session.registry, 0, sizeof(mf_cuda_global.session.registry));
  (void)memset(&mf_cuda_global.session.submission, 0, sizeof(mf_cuda_global.session.submission));
  (void)memset(&mf_cuda_global.session.completion, 0, sizeof(mf_cuda_global.session.completion));
  mf_cuda_global.session.registry.owned_fd = -1;
  mf_cuda_global.session.submission.owned_fd = -1;
  mf_cuda_global.session.completion.owned_fd = -1;
}

static void mf_cuda_close_cdev_locked(void) {
#if METAFLUX_PROVIDER_CDEV
  mf_cdev_memory_close_v0(&mf_cuda_global.cdev_payload);
  mf_cdev_session_close_v0(&mf_cuda_global.cdev_session);
#endif
  mf_cuda_global.cdev_active = UINT32_C(0);
}

int mf_cuda_command_uses_cdev_locked(const mf_cuda_command* command) {
#if METAFLUX_PROVIDER_CDEV
  return mf_cuda_global.cdev_active != UINT32_C(0) && command != (const mf_cuda_command*)0 &&
         (command->kind == MF_CUDA_COMMAND_COPY || command->kind == MF_CUDA_COMMAND_LAUNCH);
#else
  (void)command;
  return 0;
#endif
}

mf_client_ring_v1* mf_cuda_submission_ring_locked(const mf_cuda_command* command) {
#if METAFLUX_PROVIDER_CDEV
  return mf_cuda_command_uses_cdev_locked(command) != 0 ? &mf_cuda_global.cdev_session.submission
                                                        : &mf_cuda_global.submission;
#else
  (void)command;
  return &mf_cuda_global.submission;
#endif
}

mf_client_ring_v1* mf_cuda_completion_ring_for_transport_locked(uint32_t transport) {
#if METAFLUX_PROVIDER_CDEV
  return transport == MF_CUDA_SUBMISSION_CDEV ? &mf_cuda_global.cdev_session.completion
                                               : &mf_cuda_global.completion;
#else
  (void)transport;
  return &mf_cuda_global.completion;
#endif
}

void mf_cuda_pending_initialize(mf_cuda_pending* pending) {
  uint32_t index = UINT32_C(0);
  (void)memset(pending, 0, sizeof(*pending));
  pending->host_payload.owned_fd = -1;
  pending->context_index = MF_CUDA_INDEX_NONE;
  pending->stream_index = MF_CUDA_INDEX_NONE;
  pending->event_index = MF_CUDA_INDEX_NONE;
  pending->module_index = MF_CUDA_INDEX_NONE;
  for (index = UINT32_C(0); index < MF_CUDA_LAUNCH_BUFFER_CAPACITY; ++index) {
    pending->memory_indices[index] = MF_CUDA_INDEX_NONE;
  }
}
static int mf_cuda_argument_cache_matches_scope(const mf_cuda_argument_cache_entry* entry,
                                                mf_cuda_argument_cache_scope scope, uint32_t index,
                                                uint32_t generation) {
  uint32_t memory_index = UINT32_C(0);
  if (scope == MF_CUDA_ARGUMENT_CACHE_ALL) {
    return 1;
  }
  if (scope == MF_CUDA_ARGUMENT_CACHE_CONTEXT) {
    return entry->context_index == index && entry->context_generation == generation;
  }
  if (scope == MF_CUDA_ARGUMENT_CACHE_MODULE) {
    return entry->module_index == index && entry->module_generation == generation;
  }
  for (memory_index = UINT32_C(0); memory_index < MF_CUDA_LAUNCH_BUFFER_CAPACITY; ++memory_index) {
    if (entry->memory_indices[memory_index] == index &&
        entry->memory_generations[memory_index] == generation) {
      return 1;
    }
  }
  return 0;
}

void mf_cuda_raise_bound(_Atomic(uint32_t)* bound, uint32_t needed) {
  uint32_t current = atomic_load_explicit(bound, memory_order_relaxed);
  while (needed > current &&
         !atomic_compare_exchange_weak_explicit(bound, &current, needed, memory_order_release,
                                                memory_order_relaxed)) {
  }
}

static uint64_t mf_cuda_mix64(uint64_t x) {
  x ^= x >> 30U;
  x *= UINT64_C(0xbf58476d1ce4e5b9);
  x ^= x >> 27U;
  x *= UINT64_C(0x94d049bb133111eb);
  x ^= x >> 31U;
  return x;
}

static void mf_cuda_memory_ref_inc(_Atomic(uint32_t)* table, uint32_t index) {
  if (index < MF_CUDA_MEMORY_CAPACITY) {
    (void)atomic_fetch_add_explicit(&table[index], UINT32_C(1), memory_order_acq_rel);
  }
}

static void mf_cuda_memory_ref_dec(_Atomic(uint32_t)* table, uint32_t index) {
  if (index < MF_CUDA_MEMORY_CAPACITY) {
    uint32_t cur = atomic_load_explicit(&table[index], memory_order_acquire);
    while (cur > UINT32_C(0) &&
           !atomic_compare_exchange_weak_explicit(&table[index], &cur, cur - UINT32_C(1),
                                                  memory_order_acq_rel, memory_order_acquire)) {
    }
  }
}

static void mf_cuda_arg_cache_refs_inc(
    const uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY]) {
  uint32_t i = UINT32_C(0);
  for (i = UINT32_C(0); i < MF_CUDA_LAUNCH_BUFFER_CAPACITY; ++i) {
    mf_cuda_memory_ref_inc(mf_cuda_global.memory_arg_cache_refs, memory_indices[i]);
  }
}

static void mf_cuda_arg_cache_refs_dec(
    const uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY]) {
  uint32_t i = UINT32_C(0);
  for (i = UINT32_C(0); i < MF_CUDA_LAUNCH_BUFFER_CAPACITY; ++i) {
    mf_cuda_memory_ref_dec(mf_cuda_global.memory_arg_cache_refs, memory_indices[i]);
  }
}

static void mf_cuda_pending_refs_mark(
    const uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY], uint32_t buffer_count) {
  const uint32_t limit =
      buffer_count <= MF_CUDA_LAUNCH_BUFFER_CAPACITY ? buffer_count : MF_CUDA_LAUNCH_BUFFER_CAPACITY;
  uint32_t i = UINT32_C(0);
  for (i = UINT32_C(0); i < limit; ++i) {
    const uint32_t mi = memory_indices[i];
    if (mi < MF_CUDA_MEMORY_CAPACITY &&
        atomic_load_explicit(&mf_cuda_global.memory_pending_refs[mi], memory_order_relaxed) ==
            UINT32_C(0)) {
      atomic_store_explicit(&mf_cuda_global.memory_pending_refs[mi], UINT32_C(1),
                            memory_order_release);
    }
  }
}

static uint64_t mf_cuda_argument_cache_hash_key(const mf_cuda_add_argument_block* block,
                                                uint32_t context_index,
                                                uint32_t context_generation, uint32_t module_index,
                                                uint32_t module_generation) {
  uint64_t h = UINT64_C(14695981039346656037);
  const uint32_t entry_count = block->header.entry_count <= MF_CUDA_LAUNCH_ARGUMENT_CAPACITY
                                   ? block->header.entry_count
                                   : MF_CUDA_LAUNCH_ARGUMENT_CAPACITY;
  const uint64_t meta0 = ((uint64_t)context_index << 32U) | (uint64_t)context_generation;
  const uint64_t meta1 = ((uint64_t)module_index << 32U) | (uint64_t)module_generation;
  const uint64_t hdr0 = ((uint64_t)entry_count << 32U) | (uint64_t)block->header.flags;
  uint32_t i = UINT32_C(0);
  h = (h ^ meta0) * UINT64_C(1099511628211);
  h = (h ^ meta1) * UINT64_C(1099511628211);
  h = (h ^ hdr0) * UINT64_C(1099511628211);
  h = (h ^ block->header.reserved[0]) * UINT64_C(1099511628211);
  h = (h ^ block->header.reserved[1]) * UINT64_C(1099511628211);
  h = (h ^ block->header.reserved[2]) * UINT64_C(1099511628211);
  h = (h ^ block->header.reserved[3]) * UINT64_C(1099511628211);
  for (i = UINT32_C(0); i < entry_count; ++i) {
    const mf_argument_entry_v1* e = &block->entries[i];
    const uint64_t kf = ((uint64_t)e->kind << 32U) | (uint64_t)e->flags;
    h = (h ^ kf) * UINT64_C(1099511628211);
    h = (h ^ e->value) * UINT64_C(1099511628211);
    if (e->kind == MF_ARGUMENT_KIND_BUFFER) {
      h = (h ^ e->object_id) * UINT64_C(1099511628211);
      h = (h ^ e->object_generation) * UINT64_C(1099511628211);
    }
  }
  return mf_cuda_mix64(h);
}

#define MF_CUDA_ARG_MRU_CAPACITY UINT32_C(16)

typedef struct mf_arg_ctx_mru {
  uint64_t fp[MF_CUDA_ARG_MRU_CAPACITY];
  int32_t slot[MF_CUDA_ARG_MRU_CAPACITY];
  uint32_t count;
  uint32_t next;
} mf_arg_ctx_mru;

static mf_arg_ctx_mru mf_arg_mru[MF_CUDA_OBJECT_CAPACITY];

static inline uint64_t mf_arg_fast_fp(const mf_cuda_add_argument_block* block,
                                      uint32_t module_index) {
  const uint32_t n = block->header.entry_count;
  uint64_t f = ((uint64_t)module_index << 48U) ^ block->header.total_size ^
               ((uint64_t)block->header.flags << 40U) ^ (block->header.reserved[0] << 16U) ^
               (block->header.reserved[1] * UINT64_C(0x9e3779b97f4a7c15));
  if (n > UINT32_C(0)) {
    f ^= (block->entries[0].object_id * UINT64_C(0x9e3779b97f4a7c15)) ^
         (block->entries[0].value << 3U) ^ ((uint64_t)block->entries[0].flags << 32U);
  }
  if (n > UINT32_C(1)) {
    f ^= (block->entries[1].object_id * UINT64_C(0xbf58476d1ce4e5b9)) ^
         (block->entries[1].value << 7U);
  }
  if (n > UINT32_C(2)) {
    f ^= (block->entries[2].object_id * UINT64_C(0x94d049bb133111eb)) ^
         (block->entries[2].value << 11U);
  }
  if (n > UINT32_C(3)) {
    f ^= (block->entries[n - UINT32_C(1)].value * UINT64_C(0x517cc1b727220a95));
  }
  return f;
}

static inline void mf_arg_mru_insert_nolock(uint32_t context_index, uint64_t fp, int32_t slot) {
  mf_arg_ctx_mru* mru = &mf_arg_mru[context_index];
  const uint32_t count = mru->count;
  for (uint32_t i = UINT32_C(0); i < count; ++i) {
    if (mru->slot[i] == slot) {
      mru->fp[i] = fp;
      return;
    }
  }
  uint32_t dst = UINT32_C(0);
  if (count < MF_CUDA_ARG_MRU_CAPACITY) {
    dst = count;
    mru->count = count + UINT32_C(1);
  } else {
    dst = mru->next;
    mru->next = (dst + UINT32_C(1)) & (MF_CUDA_ARG_MRU_CAPACITY - UINT32_C(1));
  }
  mru->fp[dst] = fp;
  mru->slot[dst] = slot;
}

static void mf_cuda_argument_cache_hash_ensure_nolock(void) {
  if (mf_cuda_global.argument_cache_hash_ready == UINT32_C(0)) {
    (void)memset(mf_cuda_global.argument_cache_hash, 0xff,
                 sizeof(mf_cuda_global.argument_cache_hash));
    (void)memset(mf_cuda_global.mem_arg_head, 0xff, sizeof(mf_cuda_global.mem_arg_head));
    (void)memset(mf_cuda_global.mem_arg_prev, 0xfe, sizeof(mf_cuda_global.mem_arg_prev));
    (void)memset(mf_cuda_global.mem_arg_next, 0xfe, sizeof(mf_cuda_global.mem_arg_next));
    (void)memset(mf_arg_mru, 0, sizeof(mf_arg_mru));
    mf_cuda_global.argument_cache_free_hint = UINT32_C(0);
    mf_cuda_global.argument_cache_hash_ready = UINT32_C(1);
  }
}

void mf_cuda_argument_cache_hash_clear_locked(void) {
  mf_cuda_gate_lock(&mf_cuda_global.argument_cache_gate);
  (void)memset(mf_cuda_global.argument_cache_hash, 0xff,
               sizeof(mf_cuda_global.argument_cache_hash));
  (void)memset(mf_cuda_global.mem_arg_head, 0xff, sizeof(mf_cuda_global.mem_arg_head));
  (void)memset(mf_cuda_global.mem_arg_prev, 0xfe, sizeof(mf_cuda_global.mem_arg_prev));
  (void)memset(mf_cuda_global.mem_arg_next, 0xfe, sizeof(mf_cuda_global.mem_arg_next));
  (void)memset(mf_arg_mru, 0, sizeof(mf_arg_mru));
  mf_cuda_global.argument_cache_free_hint = UINT32_C(0);
  mf_cuda_global.argument_cache_hash_ready = UINT32_C(1);
  mf_cuda_gate_unlock(&mf_cuda_global.argument_cache_gate);
}

static void mf_cuda_arg_cache_mem_link_nolock(
    uint32_t cache_index, const uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY]) {
  uint32_t s = UINT32_C(0);
  mf_cuda_argument_cache_hash_ensure_nolock();
  for (s = UINT32_C(0); s < MF_CUDA_LAUNCH_BUFFER_CAPACITY; ++s) {
    const uint32_t mi = memory_indices[s];
    uint32_t p = UINT32_C(0);
    int dup = 0;
    if (mi >= MF_CUDA_MEMORY_CAPACITY) {
      mf_cuda_global.mem_arg_prev[cache_index][s] = MF_CUDA_MEM_ARG_UNLINKED;
      mf_cuda_global.mem_arg_next[cache_index][s] = MF_CUDA_MEM_ARG_UNLINKED;
      continue;
    }
    for (p = UINT32_C(0); p < s; ++p) {
      if (memory_indices[p] == mi) {
        dup = 1;
        break;
      }
    }
    if (dup != 0) {
      mf_cuda_global.mem_arg_prev[cache_index][s] = MF_CUDA_MEM_ARG_UNLINKED;
      mf_cuda_global.mem_arg_next[cache_index][s] = MF_CUDA_MEM_ARG_UNLINKED;
      continue;
    }
    {
      const int32_t node = (int32_t)((cache_index << 5U) | s);
      const int32_t old_head = mf_cuda_global.mem_arg_head[mi];
      mf_cuda_global.mem_arg_prev[cache_index][s] = -1;
      mf_cuda_global.mem_arg_next[cache_index][s] = old_head;
      if (old_head >= 0) {
        const uint32_t oh_ci = (uint32_t)old_head >> 5U;
        const uint32_t oh_s = (uint32_t)old_head & UINT32_C(31);
        mf_cuda_global.mem_arg_prev[oh_ci][oh_s] = node;
      }
      mf_cuda_global.mem_arg_head[mi] = node;
    }
  }
}

static void mf_cuda_arg_cache_mem_unlink_nolock(
    uint32_t cache_index, const uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY]) {
  uint32_t s = UINT32_C(0);
  mf_cuda_argument_cache_hash_ensure_nolock();
  for (s = UINT32_C(0); s < MF_CUDA_LAUNCH_BUFFER_CAPACITY; ++s) {
    const int32_t prev = mf_cuda_global.mem_arg_prev[cache_index][s];
    const int32_t next = mf_cuda_global.mem_arg_next[cache_index][s];
    const uint32_t mi = memory_indices[s];
    if (prev == MF_CUDA_MEM_ARG_UNLINKED) {
      continue;
    }
    if (prev >= 0) {
      const uint32_t p_ci = (uint32_t)prev >> 5U;
      const uint32_t p_s = (uint32_t)prev & UINT32_C(31);
      mf_cuda_global.mem_arg_next[p_ci][p_s] = next;
    } else if (mi < MF_CUDA_MEMORY_CAPACITY) {
      mf_cuda_global.mem_arg_head[mi] = next;
    }
    if (next >= 0) {
      const uint32_t n_ci = (uint32_t)next >> 5U;
      const uint32_t n_s = (uint32_t)next & UINT32_C(31);
      mf_cuda_global.mem_arg_prev[n_ci][n_s] = prev;
    }
    mf_cuda_global.mem_arg_prev[cache_index][s] = MF_CUDA_MEM_ARG_UNLINKED;
    mf_cuda_global.mem_arg_next[cache_index][s] = MF_CUDA_MEM_ARG_UNLINKED;
  }
}

static void mf_cuda_argument_cache_hash_insert_nolock(uint32_t slot_index, uint64_t key_hash) {
  const uint32_t mask = MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY - UINT32_C(1);
  uint32_t pos = (uint32_t)(key_hash & (uint64_t)mask);
  uint32_t probe = UINT32_C(0);
  mf_cuda_argument_cache_hash_ensure_nolock();
  for (probe = UINT32_C(0); probe < MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY; ++probe) {
    const int32_t cur = mf_cuda_global.argument_cache_hash[pos];
    if (cur < 0 || (uint32_t)cur == slot_index) {
      mf_cuda_global.argument_cache_hash[pos] = (int32_t)slot_index;
      return;
    }
    pos = (pos + UINT32_C(1)) & mask;
  }
}

static void mf_cuda_argument_cache_hash_remove_nolock(uint32_t slot_index, uint64_t key_hash) {
  const uint32_t mask = MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY - UINT32_C(1);
  uint32_t pos = (uint32_t)(key_hash & (uint64_t)mask);
  uint32_t probe = UINT32_C(0);
  uint32_t hole = MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY;
  mf_cuda_argument_cache_hash_ensure_nolock();
  for (probe = UINT32_C(0); probe < MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY; ++probe) {
    const int32_t cur = mf_cuda_global.argument_cache_hash[pos];
    if (cur < 0) {
      return;
    }
    if ((uint32_t)cur == slot_index) {
      hole = pos;
      break;
    }
    pos = (pos + UINT32_C(1)) & mask;
  }
  if (hole == MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY) {
    return;
  }
  pos = (hole + UINT32_C(1)) & mask;
  for (probe = UINT32_C(0); probe < MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY; ++probe) {
    const int32_t cur = mf_cuda_global.argument_cache_hash[pos];
    uint32_t home = UINT32_C(0);
    if (cur < 0) {
      break;
    }
    home = (uint32_t)(mf_cuda_global.argument_cache[(uint32_t)cur].key_hash & (uint64_t)mask);
    if (((hole - home) & mask) < ((pos - home) & mask)) {
      mf_cuda_global.argument_cache_hash[hole] = cur;
      hole = pos;
    }
    pos = (pos + UINT32_C(1)) & mask;
  }
  mf_cuda_global.argument_cache_hash[hole] = -1;
}

CUresult mf_cuda_argument_cache_release_locked(mf_cuda_argument_cache_scope scope,
                                               uint32_t index, uint32_t generation) {
  CUresult first_result = CUDA_SUCCESS;
  const uint32_t bound =
      atomic_load_explicit(&mf_cuda_global.argument_cache_bound, memory_order_acquire);
  uint32_t cache_index = UINT32_C(0);
  if (scope == MF_CUDA_ARGUMENT_CACHE_MEMORY && index < MF_CUDA_MEMORY_CAPACITY) {
    if (atomic_load_explicit(&mf_cuda_global.memory_arg_cache_refs[index], memory_order_acquire) ==
        UINT32_C(0)) {
      return CUDA_SUCCESS;
    }
    /* O(k) intrusive per-memory linked-list walk (avoids O(16384) scan on cuMemFree). */
    int32_t cursor = -1;
    int start = 1;
    for (;;) {
      uint32_t match_index = MF_CUDA_ARGUMENT_CACHE_CAPACITY;
      mf_cuda_gate_lock(&mf_cuda_global.argument_cache_gate);
      mf_cuda_argument_cache_hash_ensure_nolock();
      {
        int32_t node = start != 0 ? mf_cuda_global.mem_arg_head[index] : cursor;
        start = 0;
        while (node >= 0) {
          const uint32_t ci = (uint32_t)node >> 5U;
          const uint32_t bs = (uint32_t)node & UINT32_C(31);
          const int32_t nxt = mf_cuda_global.mem_arg_next[ci][bs];
          mf_cuda_argument_cache_entry* e = &mf_cuda_global.argument_cache[ci];
          uint32_t expected = MF_CUDA_CACHE_READY;
          if (mf_atomic_load_u32_acquire(&e->active) == MF_CUDA_CACHE_READY &&
              mf_cuda_argument_cache_matches_scope(e, scope, index, generation) != 0 &&
              mf_atomic_compare_exchange_u32_seq_cst(&e->active, &expected,
                                                     MF_CUDA_CACHE_WRITING)) {
            match_index = ci;
            cursor = nxt;
            break;
          }
          node = nxt;
        }
        if (match_index == MF_CUDA_ARGUMENT_CACHE_CAPACITY) {
          cursor = -1;
        }
      }
      mf_cuda_gate_unlock(&mf_cuda_global.argument_cache_gate);
      if (match_index == MF_CUDA_ARGUMENT_CACHE_CAPACITY) {
        break;
      }
      {
        mf_cuda_argument_cache_entry* entry = &mf_cuda_global.argument_cache[match_index];
        CUresult result = mf_cuda_control_locked(
            MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, UINT16_C(0), entry->id, entry->generation,
            (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
        if (result == CUDA_SUCCESS) {
          mf_cuda_arg_cache_refs_dec(entry->memory_indices);
          mf_cuda_gate_lock(&mf_cuda_global.argument_cache_gate);
          mf_cuda_arg_cache_mem_unlink_nolock(match_index, entry->memory_indices);
          mf_cuda_argument_cache_hash_remove_nolock(match_index, entry->key_hash);
          if (match_index < mf_cuda_global.argument_cache_free_hint ||
              mf_cuda_global.argument_cache_free_hint >= MF_CUDA_ARGUMENT_CACHE_CAPACITY) {
            mf_cuda_global.argument_cache_free_hint = match_index;
          }
          mf_cuda_gate_unlock(&mf_cuda_global.argument_cache_gate);
          (void)memset(entry, 0, offsetof(mf_cuda_argument_cache_entry, active));
          mf_atomic_store_u32_release(&entry->active, MF_CUDA_CACHE_FREE);
          if (atomic_load_explicit(&mf_cuda_global.memory_arg_cache_refs[index],
                                   memory_order_acquire) == UINT32_C(0)) {
            break;
          }
        } else {
          if (first_result == CUDA_SUCCESS) {
            first_result = result;
          }
          mf_atomic_store_u32_release(&entry->active, MF_CUDA_CACHE_READY);
        }
      }
    }
    return first_result;
  }
  for (cache_index = UINT32_C(0); cache_index < bound; ++cache_index) {
    mf_cuda_argument_cache_entry* entry = &mf_cuda_global.argument_cache[cache_index];
    CUresult result = CUDA_SUCCESS;
    uint32_t expected = MF_CUDA_CACHE_READY;
    if (mf_atomic_load_u32_acquire(&entry->active) != MF_CUDA_CACHE_READY ||
        mf_cuda_argument_cache_matches_scope(entry, scope, index, generation) == 0) {
      continue;
    }
    if (!mf_atomic_compare_exchange_u32_seq_cst(&entry->active, &expected, MF_CUDA_CACHE_WRITING)) {
      continue;
    }
    result = mf_cuda_control_locked(MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, UINT16_C(0),
                                    entry->id, entry->generation, (const void*)0, UINT64_C(0),
                                    (uint64_t*)0, (uint64_t*)0);
    if (result == CUDA_SUCCESS) {
      mf_cuda_arg_cache_refs_dec(entry->memory_indices);
      mf_cuda_gate_lock(&mf_cuda_global.argument_cache_gate);
      mf_cuda_arg_cache_mem_unlink_nolock(cache_index, entry->memory_indices);
      mf_cuda_argument_cache_hash_remove_nolock(cache_index, entry->key_hash);
      if (cache_index < mf_cuda_global.argument_cache_free_hint ||
          mf_cuda_global.argument_cache_free_hint >= MF_CUDA_ARGUMENT_CACHE_CAPACITY) {
        mf_cuda_global.argument_cache_free_hint = cache_index;
      }
      mf_cuda_gate_unlock(&mf_cuda_global.argument_cache_gate);
      (void)memset(entry, 0, offsetof(mf_cuda_argument_cache_entry, active));
      mf_atomic_store_u32_release(&entry->active, MF_CUDA_CACHE_FREE);
    } else if (first_result == CUDA_SUCCESS) {
      first_result = result;
      mf_atomic_store_u32_release(&entry->active, MF_CUDA_CACHE_READY);
    } else {
      mf_atomic_store_u32_release(&entry->active, MF_CUDA_CACHE_READY);
    }
  }
  if (scope == MF_CUDA_ARGUMENT_CACHE_ALL && first_result == CUDA_SUCCESS) {
    mf_cuda_argument_cache_hash_clear_locked();
    (void)memset(mf_cuda_global.memory_arg_cache_refs, 0,
                 sizeof(mf_cuda_global.memory_arg_cache_refs));
  }
  return first_result;
}

int mf_cuda_argument_cache_is_empty_locked(void) {
  uint32_t cache_index = UINT32_C(0);
  for (cache_index = UINT32_C(0); cache_index < MF_CUDA_ARGUMENT_CACHE_CAPACITY; ++cache_index) {
    if (mf_atomic_load_u32_acquire(&mf_cuda_global.argument_cache[cache_index].active) !=
        MF_CUDA_CACHE_FREE) {
      return 0;
    }
  }
  return 1;
}

CUresult mf_cuda_argument_cache_acquire_slot_locked(
    const mf_cuda_add_argument_block* block, uint32_t context_index, uint32_t context_generation,
    uint32_t module_index, uint32_t module_generation, uint32_t buffer_count,
    const uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY],
    const uint32_t memory_generations[MF_CUDA_LAUNCH_BUFFER_CAPACITY], uint64_t* out_id,
    uint64_t* out_generation, uint32_t* out_cached, uint32_t* out_slot) {
  uint64_t key_hash = UINT64_C(0);
  const uint32_t hash_mask = MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY - UINT32_C(1);
  const uint32_t cap_mask = MF_CUDA_ARGUMENT_CACHE_CAPACITY - UINT32_C(1);
  uint32_t claimed_index = MF_CUDA_ARGUMENT_CACHE_CAPACITY;
  CUresult result = CUDA_SUCCESS;
  *out_id = UINT64_C(0);
  *out_generation = UINT64_C(0);
  *out_cached = UINT32_C(0);
  if (out_slot != (uint32_t*)0) {
    *out_slot = MF_CUDA_ARGUMENT_CACHE_CAPACITY;
  }

  /* Single-context gate elision: when context_gate_bound <= 1, the caller's held
     context_gates[0] (or mf_cuda_lock) already guarantees total mutual exclusion.
     Check 16-slot per-context fingerprint MRU first to avoid FNV-1a hashing and
     128 KiB hash-table probing on multi-buffer storms and rotating RoPE ops. */
  const int need_gate =
      (mf_atomic_load_u32_relaxed(&mf_cuda_global.context_gate_bound) > UINT32_C(1)) ? 1 : 0;
  const uint64_t fast_fp = mf_arg_fast_fp(block, module_index);
  if (need_gate != 0) {
    mf_cuda_gate_lock(&mf_cuda_global.argument_cache_gate);
  }
  mf_cuda_argument_cache_hash_ensure_nolock();
  if (context_index < MF_CUDA_OBJECT_CAPACITY) {
    mf_arg_ctx_mru* mru = &mf_arg_mru[context_index];
    const uint32_t mru_n = mru->count;
    for (uint32_t mi = UINT32_C(0); mi < mru_n; ++mi) {
      if (mru->fp[mi] != fast_fp) {
        continue;
      }
      const int32_t cand_slot = mru->slot[mi];
      if (cand_slot >= 0 && (uint32_t)cand_slot < MF_CUDA_ARGUMENT_CACHE_CAPACITY) {
        const mf_cuda_argument_cache_entry* entry =
            &mf_cuda_global.argument_cache[(uint32_t)cand_slot];
        if (mf_atomic_load_u32_acquire(&entry->active) == MF_CUDA_CACHE_READY &&
            entry->context_index == context_index &&
            entry->context_generation == context_generation &&
            entry->module_index == module_index &&
            entry->module_generation == module_generation &&
            entry->block.header.total_size == block->header.total_size &&
            (block->header.entry_count == UINT32_C(0) ||
             (entry->block.entries[0].value == block->entries[0].value &&
              entry->block.entries[0].object_id == block->entries[0].object_id)) &&
            memcmp(&entry->block, block, (size_t)block->header.total_size) == 0) {
          if (mi != UINT32_C(0)) {
            const uint64_t tmp_fp = mru->fp[0];
            const int32_t tmp_slot = mru->slot[0];
            mru->fp[0] = mru->fp[mi];
            mru->slot[0] = cand_slot;
            mru->fp[mi] = tmp_fp;
            mru->slot[mi] = tmp_slot;
          }
          *out_id = entry->id;
          *out_generation = entry->generation;
          *out_cached = UINT32_C(1);
          if (out_slot != (uint32_t*)0) {
            *out_slot = (uint32_t)cand_slot;
          }
          if (need_gate != 0) {
            mf_cuda_gate_unlock(&mf_cuda_global.argument_cache_gate);
          }
          mf_cuda_pending_refs_mark(memory_indices, buffer_count);
          return CUDA_SUCCESS;
        }
      }
    }
  }

  key_hash = mf_cuda_argument_cache_hash_key(block, context_index, context_generation,
                                             module_index, module_generation);

  {
    uint32_t pos = (uint32_t)(key_hash & (uint64_t)hash_mask);
    uint32_t probe = UINT32_C(0);
    for (probe = UINT32_C(0); probe < MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY; ++probe) {
      const int32_t slot = mf_cuda_global.argument_cache_hash[pos];
      if (slot < 0) {
        break;
      }
      if ((uint32_t)slot < MF_CUDA_ARGUMENT_CACHE_CAPACITY) {
        const mf_cuda_argument_cache_entry* entry =
            &mf_cuda_global.argument_cache[(uint32_t)slot];
        if (mf_atomic_load_u32_acquire(&entry->active) == MF_CUDA_CACHE_READY &&
            entry->key_hash == key_hash && entry->context_index == context_index &&
            entry->context_generation == context_generation &&
            entry->module_index == module_index &&
            entry->module_generation == module_generation &&
            entry->block.header.total_size == block->header.total_size &&
            (block->header.entry_count == UINT32_C(0) ||
             (entry->block.entries[0].value == block->entries[0].value &&
              entry->block.entries[0].object_id == block->entries[0].object_id)) &&
            memcmp(&entry->block, block, (size_t)block->header.total_size) == 0) {
          *out_id = entry->id;
          *out_generation = entry->generation;
          *out_cached = UINT32_C(1);
          if (out_slot != (uint32_t*)0) {
            *out_slot = (uint32_t)slot;
          }
          if (context_index < MF_CUDA_OBJECT_CAPACITY) {
            mf_arg_mru_insert_nolock(context_index, fast_fp, slot);
          }
          if (need_gate != 0) {
            mf_cuda_gate_unlock(&mf_cuda_global.argument_cache_gate);
          }
          mf_cuda_pending_refs_mark(memory_indices, buffer_count);
          return CUDA_SUCCESS;
        }
      }
      pos = (pos + UINT32_C(1)) & hash_mask;
    }
  }
  {
    const uint32_t start = mf_cuda_global.argument_cache_free_hint & cap_mask;
    uint32_t probe = UINT32_C(0);
    for (probe = UINT32_C(0); probe < MF_CUDA_ARGUMENT_CACHE_CAPACITY; ++probe) {
      const uint32_t cand = (start + probe) & cap_mask;
      uint32_t expected = MF_CUDA_CACHE_FREE;
      if (mf_atomic_load_u32_acquire(&mf_cuda_global.argument_cache[cand].active) ==
              MF_CUDA_CACHE_FREE &&
          mf_atomic_compare_exchange_u32_seq_cst(&mf_cuda_global.argument_cache[cand].active,
                                                 &expected, MF_CUDA_CACHE_WRITING)) {
        claimed_index = cand;
        mf_cuda_global.argument_cache_free_hint = (cand + UINT32_C(1)) & cap_mask;
        break;
      }
    }
  }
  if (need_gate != 0) {
    mf_cuda_gate_unlock(&mf_cuda_global.argument_cache_gate);
  }

  if (claimed_index == MF_CUDA_ARGUMENT_CACHE_CAPACITY) {
    /* Clock eviction: reclaim one idle (not referenced by any pending launch)
       argument_cache slot so long-running serving & CUDAGraph replays keep
       hitting cache instead of thrashing REGISTER_V1/RELEASE_V1 IPC. */
    const uint32_t pbound =
        atomic_load_explicit(&mf_cuda_global.pending_bound, memory_order_acquire);
    uint32_t probe = UINT32_C(0);
    uint32_t clock_pos = mf_cuda_global.argument_cache_clock & cap_mask;
    for (probe = UINT32_C(0); probe < MF_CUDA_ARGUMENT_CACHE_CAPACITY; ++probe) {
      const uint32_t cand = (clock_pos + probe) & cap_mask;
      mf_cuda_argument_cache_entry* victim = &mf_cuda_global.argument_cache[cand];
      uint32_t expected = MF_CUDA_CACHE_READY;
      int in_flight = 0;
      uint32_t pi = UINT32_C(0);
      if (mf_atomic_load_u32_acquire(&victim->active) != MF_CUDA_CACHE_READY) {
        continue;
      }
      for (pi = UINT32_C(0); pi < pbound; ++pi) {
        const uint32_t pstate = (uint32_t)(
            mf_atomic_load_u64_acquire(&mf_cuda_global.pending[pi].tagged_state) & UINT64_C(0xff));
        if (pstate != MF_CUDA_PENDING_STATE_FREE &&
            mf_cuda_global.pending[pi].pending.argument_id == victim->id &&
            mf_cuda_global.pending[pi].pending.argument_generation == victim->generation) {
          in_flight = 1;
          break;
        }
      }
      if (in_flight != 0) {
        continue;
      }
      if (!mf_atomic_compare_exchange_u32_seq_cst(&victim->active, &expected,
                                                  MF_CUDA_CACHE_WRITING)) {
        continue;
      }
      if (mf_cuda_control_locked(MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, UINT16_C(0),
                                 victim->id, victim->generation, (const void*)0, UINT64_C(0),
                                 (uint64_t*)0, (uint64_t*)0) == CUDA_SUCCESS) {
        mf_cuda_arg_cache_refs_dec(victim->memory_indices);
        mf_cuda_gate_lock(&mf_cuda_global.argument_cache_gate);
        mf_cuda_arg_cache_mem_unlink_nolock(cand, victim->memory_indices);
        mf_cuda_argument_cache_hash_remove_nolock(cand, victim->key_hash);
        mf_cuda_global.argument_cache_clock = (cand + UINT32_C(1)) & cap_mask;
        mf_cuda_gate_unlock(&mf_cuda_global.argument_cache_gate);
        (void)memset(victim, 0, offsetof(mf_cuda_argument_cache_entry, active));
        claimed_index = cand;
        break;
      }
      mf_atomic_store_u32_release(&victim->active, MF_CUDA_CACHE_READY);
    }
  }

  result = mf_cuda_control_locked(
      MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1, MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD,
      mf_cuda_global.transport.runtime_context_id, block->header.total_size, block,
      block->header.total_size, out_id, out_generation);
  if (result == CUDA_SUCCESS && claimed_index != MF_CUDA_ARGUMENT_CACHE_CAPACITY) {
    mf_cuda_argument_cache_entry* entry = &mf_cuda_global.argument_cache[claimed_index];
    uint32_t memory_index = UINT32_C(0);
    (void)memset(entry, 0, offsetof(mf_cuda_argument_cache_entry, active));
    (void)memcpy(&entry->block, block, (size_t)block->header.total_size);
    entry->key_hash = key_hash;
    entry->id = *out_id;
    entry->generation = *out_generation;
    entry->context_index = context_index;
    entry->context_generation = context_generation;
    entry->module_index = module_index;
    entry->module_generation = module_generation;
    for (memory_index = UINT32_C(0); memory_index < MF_CUDA_LAUNCH_BUFFER_CAPACITY;
         ++memory_index) {
      if (memory_index < block->header.entry_count &&
          block->entries[memory_index].kind == MF_ARGUMENT_KIND_BUFFER) {
        entry->memory_indices[memory_index] = memory_indices[memory_index];
        entry->memory_generations[memory_index] = memory_generations[memory_index];
      } else {
        entry->memory_indices[memory_index] = MF_CUDA_INDEX_NONE;
        entry->memory_generations[memory_index] = UINT32_C(0);
      }
    }
    mf_cuda_arg_cache_refs_inc(entry->memory_indices);
    mf_cuda_raise_bound(&mf_cuda_global.argument_cache_bound, claimed_index + UINT32_C(1));
    mf_cuda_gate_lock(&mf_cuda_global.argument_cache_gate);
    mf_cuda_arg_cache_mem_link_nolock(claimed_index, entry->memory_indices);
    mf_cuda_argument_cache_hash_insert_nolock(claimed_index, key_hash);
    if (context_index < MF_CUDA_OBJECT_CAPACITY) {
      mf_arg_mru_insert_nolock(context_index, fast_fp, (int32_t)claimed_index);
    }
    mf_atomic_store_u32_release(&entry->active, MF_CUDA_CACHE_READY);
    mf_cuda_gate_unlock(&mf_cuda_global.argument_cache_gate);
    *out_cached = UINT32_C(1);
    if (out_slot != (uint32_t*)0) {
      *out_slot = claimed_index;
    }
  } else if (claimed_index != MF_CUDA_ARGUMENT_CACHE_CAPACITY) {
    mf_atomic_store_u32_release(&mf_cuda_global.argument_cache[claimed_index].active,
                                MF_CUDA_CACHE_FREE);
    mf_cuda_gate_lock(&mf_cuda_global.argument_cache_gate);
    mf_cuda_global.argument_cache_free_hint = claimed_index;
    mf_cuda_gate_unlock(&mf_cuda_global.argument_cache_gate);
  }
  if (result == CUDA_SUCCESS) {
    mf_cuda_pending_refs_mark(memory_indices, buffer_count);
  }
  return result;
}

CUresult mf_cuda_argument_cache_acquire_locked(
    const mf_cuda_add_argument_block* block, uint32_t context_index, uint32_t context_generation,
    uint32_t module_index, uint32_t module_generation, uint32_t buffer_count,
    const uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY],
    const uint32_t memory_generations[MF_CUDA_LAUNCH_BUFFER_CAPACITY], uint64_t* out_id,
    uint64_t* out_generation, uint32_t* out_cached) {
  return mf_cuda_argument_cache_acquire_slot_locked(
      block, context_index, context_generation, module_index, module_generation, buffer_count,
      memory_indices, memory_generations, out_id, out_generation, out_cached, (uint32_t*)0);
}

static int mf_cuda_copy_cache_matches_scope(const mf_cuda_copy_cache_entry* entry,
                                            mf_cuda_argument_cache_scope scope, uint32_t index,
                                            uint32_t generation) {
  uint32_t memory_index = UINT32_C(0);
  if (scope == MF_CUDA_ARGUMENT_CACHE_ALL) {
    return 1;
  }
  if (scope == MF_CUDA_ARGUMENT_CACHE_CONTEXT) {
    return entry->context_index == index && entry->context_generation == generation;
  }
  if (scope != MF_CUDA_ARGUMENT_CACHE_MEMORY) {
    return 0;
  }
  for (memory_index = UINT32_C(0); memory_index < UINT32_C(2); ++memory_index) {
    if (entry->memory_indices[memory_index] == index &&
        entry->memory_generations[memory_index] == generation) {
      return 1;
    }
  }
  return 0;
}

CUresult mf_cuda_copy_cache_release_locked(mf_cuda_argument_cache_scope scope,
                                                  uint32_t index, uint32_t generation) {
  CUresult first_result = CUDA_SUCCESS;
  const uint32_t bound =
      atomic_load_explicit(&mf_cuda_global.copy_cache_bound, memory_order_acquire);
  uint32_t cache_index = UINT32_C(0);
  if (scope == MF_CUDA_ARGUMENT_CACHE_MEMORY && index < MF_CUDA_MEMORY_CAPACITY &&
      atomic_load_explicit(&mf_cuda_global.memory_copy_cache_refs[index], memory_order_acquire) ==
          UINT32_C(0)) {
    return CUDA_SUCCESS;
  }
  for (cache_index = UINT32_C(0); cache_index < bound; ++cache_index) {
    mf_cuda_copy_cache_entry* entry = &mf_cuda_global.copy_cache[cache_index];
    CUresult result = CUDA_SUCCESS;
    uint32_t expected = MF_CUDA_CACHE_READY;
    if (mf_atomic_load_u32_acquire(&entry->active) != MF_CUDA_CACHE_READY ||
        mf_cuda_copy_cache_matches_scope(entry, scope, index, generation) == 0) {
      continue;
    }
    if (!mf_atomic_compare_exchange_u32_seq_cst(&entry->active, &expected, MF_CUDA_CACHE_WRITING)) {
      continue;
    }
    result = mf_cuda_control_locked(MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, UINT16_C(0),
                                    entry->id, entry->generation, (const void*)0, UINT64_C(0),
                                    (uint64_t*)0, (uint64_t*)0);
    if (result == CUDA_SUCCESS) {
      mf_cuda_memory_ref_dec(mf_cuda_global.memory_copy_cache_refs, entry->memory_indices[0]);
      mf_cuda_memory_ref_dec(mf_cuda_global.memory_copy_cache_refs, entry->memory_indices[1]);
      (void)memset(entry, 0, offsetof(mf_cuda_copy_cache_entry, active));
      mf_atomic_store_u32_release(&entry->active, MF_CUDA_CACHE_FREE);
      if (scope == MF_CUDA_ARGUMENT_CACHE_MEMORY && index < MF_CUDA_MEMORY_CAPACITY &&
          atomic_load_explicit(&mf_cuda_global.memory_copy_cache_refs[index],
                               memory_order_acquire) == UINT32_C(0)) {
        break;
      }
    } else if (first_result == CUDA_SUCCESS) {
      first_result = result;
      mf_atomic_store_u32_release(&entry->active, MF_CUDA_CACHE_READY);
    } else {
      mf_atomic_store_u32_release(&entry->active, MF_CUDA_CACHE_READY);
    }
  }
  if (scope == MF_CUDA_ARGUMENT_CACHE_ALL && first_result == CUDA_SUCCESS) {
    (void)memset(mf_cuda_global.memory_copy_cache_refs, 0,
                 sizeof(mf_cuda_global.memory_copy_cache_refs));
  }
  return first_result;
}

int mf_cuda_copy_cache_is_empty_locked(void) {
  uint32_t cache_index = UINT32_C(0);
  for (cache_index = UINT32_C(0); cache_index < MF_CUDA_COPY_CACHE_CAPACITY; ++cache_index) {
    if (mf_atomic_load_u32_acquire(&mf_cuda_global.copy_cache[cache_index].active) !=
        MF_CUDA_CACHE_FREE) {
      return 0;
    }
  }
  return 1;
}

CUresult mf_cuda_copy_cache_acquire_locked(
    const mf_cuda_copy_argument_block* block, uint32_t context_index, uint32_t context_generation,
    const uint32_t memory_indices[2], const uint32_t memory_generations[2], uint32_t cacheable,
    uint64_t* out_id, uint64_t* out_generation, uint32_t* out_cached) {
  const uint32_t bound =
      atomic_load_explicit(&mf_cuda_global.copy_cache_bound, memory_order_acquire);
  uint32_t cache_index = UINT32_C(0);
  uint32_t free_index = MF_CUDA_COPY_CACHE_CAPACITY;
  uint32_t victim_index = MF_CUDA_COPY_CACHE_CAPACITY;
  uint32_t victim_last_use = UINT32_MAX;
  int evicted = 0;
  CUresult result = CUDA_SUCCESS;
  *out_id = UINT64_C(0);
  *out_generation = UINT64_C(0);
  *out_cached = UINT32_C(0);
  if (cacheable != UINT32_C(0)) {
    for (cache_index = UINT32_C(0); cache_index < bound; ++cache_index) {
      mf_cuda_copy_cache_entry* entry = &mf_cuda_global.copy_cache[cache_index];
      const uint32_t active = mf_atomic_load_u32_acquire(&entry->active);
      if (active == MF_CUDA_CACHE_FREE) {
        if (free_index == MF_CUDA_COPY_CACHE_CAPACITY) {
          free_index = cache_index;
        }
        continue;
      }
      if (active == MF_CUDA_CACHE_READY && entry->context_index == context_index &&
          entry->context_generation == context_generation) {
        if (memcmp(&entry->block, block, MF_CUDA_COPY_ARGUMENT_SIZE) == 0) {
          const uint32_t tick =
              atomic_fetch_add_explicit(&mf_cuda_global.copy_cache_clock, UINT32_C(1),
                                        memory_order_relaxed) +
              UINT32_C(1);
          atomic_store_explicit(&entry->last_use, tick, memory_order_relaxed);
          *out_id = entry->id;
          *out_generation = entry->generation;
          *out_cached = UINT32_C(1);
          return CUDA_SUCCESS;
        }
        /* Eviction candidate must belong to caller's context (held under context gate)
           and have no in-flight pending references. */
        if (free_index == MF_CUDA_COPY_CACHE_CAPACITY &&
            bound >= MF_CUDA_COPY_CACHE_CAPACITY) {
          const uint32_t lu = atomic_load_explicit(&entry->last_use, memory_order_relaxed);
          if ((victim_index == MF_CUDA_COPY_CACHE_CAPACITY ||
               (int32_t)(lu - victim_last_use) < 0) &&
              mf_cuda_copy_argument_in_pending_locked(entry->id, entry->generation) == 0) {
            victim_index = cache_index;
            victim_last_use = lu;
          }
        }
      }
    }
    if (free_index == MF_CUDA_COPY_CACHE_CAPACITY && bound < MF_CUDA_COPY_CACHE_CAPACITY) {
      free_index = bound;
    }
    if (free_index == MF_CUDA_COPY_CACHE_CAPACITY &&
        victim_index != MF_CUDA_COPY_CACHE_CAPACITY) {
      mf_cuda_copy_cache_entry* victim = &mf_cuda_global.copy_cache[victim_index];
      uint32_t expected = MF_CUDA_CACHE_READY;
      if (mf_atomic_compare_exchange_u32_seq_cst(&victim->active, &expected,
                                                 MF_CUDA_CACHE_WRITING)) {
        if (mf_cuda_copy_argument_in_pending_locked(victim->id, victim->generation) == 0) {
          const CUresult rel_rc = mf_cuda_control_locked(
              MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, UINT16_C(0), victim->id,
              victim->generation, (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
          if (rel_rc == CUDA_SUCCESS) {
            mf_cuda_memory_ref_dec(mf_cuda_global.memory_copy_cache_refs,
                                   victim->memory_indices[0]);
            mf_cuda_memory_ref_dec(mf_cuda_global.memory_copy_cache_refs,
                                   victim->memory_indices[1]);
            (void)memset(victim, 0, offsetof(mf_cuda_copy_cache_entry, active));
            free_index = victim_index;
            evicted = 1;
          } else {
            mf_atomic_store_u32_release(&victim->active, MF_CUDA_CACHE_READY);
          }
        } else {
          mf_atomic_store_u32_release(&victim->active, MF_CUDA_CACHE_READY);
        }
      }
    }
  }
  result = mf_cuda_control_locked(
      MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1, MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD,
      mf_cuda_global.transport.runtime_context_id, (uint64_t)MF_CUDA_COPY_ARGUMENT_SIZE, block,
      (uint64_t)MF_CUDA_COPY_ARGUMENT_SIZE, out_id, out_generation);
  if (result == CUDA_SUCCESS && cacheable != UINT32_C(0) &&
      free_index != MF_CUDA_COPY_CACHE_CAPACITY) {
    mf_cuda_copy_cache_entry* entry = &mf_cuda_global.copy_cache[free_index];
    if (evicted == 0) {
      uint32_t expected = MF_CUDA_CACHE_FREE;
      if (!mf_atomic_compare_exchange_u32_seq_cst(&entry->active, &expected,
                                                  MF_CUDA_CACHE_WRITING)) {
        return result;
      }
    }
    (void)memset(entry, 0, offsetof(mf_cuda_copy_cache_entry, active));
    entry->block = *block;
    entry->id = *out_id;
    entry->generation = *out_generation;
    entry->context_index = context_index;
    entry->context_generation = context_generation;
    entry->memory_indices[0] = memory_indices[0];
    entry->memory_indices[1] = memory_indices[1];
    entry->memory_generations[0] = memory_generations[0];
    entry->memory_generations[1] = memory_generations[1];
    {
      const uint32_t tick =
          atomic_fetch_add_explicit(&mf_cuda_global.copy_cache_clock, UINT32_C(1),
                                    memory_order_relaxed) +
          UINT32_C(1);
      atomic_store_explicit(&entry->last_use, tick, memory_order_relaxed);
    }
    mf_cuda_memory_ref_inc(mf_cuda_global.memory_copy_cache_refs, entry->memory_indices[0]);
    mf_cuda_memory_ref_inc(mf_cuda_global.memory_copy_cache_refs, entry->memory_indices[1]);
    mf_cuda_raise_bound(&mf_cuda_global.copy_cache_bound, free_index + UINT32_C(1));
    mf_atomic_store_u32_release(&entry->active, MF_CUDA_CACHE_READY);
    *out_cached = UINT32_C(1);
  } else if (evicted != 0) {
    mf_atomic_store_u32_release(&mf_cuda_global.copy_cache[free_index].active,
                                MF_CUDA_CACHE_FREE);
  }
  return result;
}
static unsigned char mf_cuda_ascii_lower(unsigned char value) {
  return value >= (unsigned char)'A' && value <= (unsigned char)'Z'
             ? (unsigned char)(value + ((unsigned char)'a' - (unsigned char)'A'))
             : value;
}

static int mf_cuda_prefix_equal(const char* left, const char* right, size_t count) {
  size_t index = 0;
  for (index = 0; index < count; ++index) {
    if (mf_cuda_ascii_lower((unsigned char)left[index]) !=
        mf_cuda_ascii_lower((unsigned char)right[index])) {
      return 0;
    }
  }
  return 1;
}

static void mf_cuda_format_uuid(const uint8_t bytes[16], char output[41]) {
  (void)snprintf(output, (size_t)41,
                 "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
                 "%02x%02x%02x%02x%02x%02x",
                 bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                 bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                 bytes[15]);
}

static CUresult mf_cuda_resolve_visible_token_locked(const char* token, size_t token_size,
                                                     uint32_t registry_count,
                                                     uint32_t* out_registry_index,
                                                     uint32_t* out_matched) {
  uint64_t numeric = UINT64_C(0);
  size_t index = 0;
  *out_matched = UINT32_C(0);
  if (token_size == (size_t)0) {
    return CUDA_SUCCESS;
  }
  for (index = 0; index < token_size; ++index) {
    if (token[index] < '0' || token[index] > '9') {
      break;
    }
    const uint64_t digit = (uint64_t)(unsigned int)(token[index] - '0');
    if (numeric > ((uint64_t)UINT32_MAX - digit) / UINT64_C(10)) {
      return CUDA_SUCCESS;
    }
    numeric = numeric * UINT64_C(10) + digit;
  }
  if (index == token_size) {
    if (numeric < (uint64_t)registry_count) {
      *out_registry_index = (uint32_t)numeric;
      *out_matched = UINT32_C(1);
    }
    return CUDA_SUCCESS;
  }
  if (token_size <= (size_t)4 || token_size > (size_t)40 ||
      !mf_cuda_prefix_equal(token, "GPU-", (size_t)4)) {
    return CUDA_SUCCESS;
  }
  for (index = 0; index < (size_t)registry_count; ++index) {
    mf_virtual_device_identity_v1 identity;
    char candidate[41];
    const mf_shared_status_v1 status =
        mf_client_registry_identity_v1(&mf_cuda_global.registry, (uint32_t)index, &identity);
    if (status != MF_SHARED_SUCCESS) {
      return mf_cuda_status(status);
    }
    mf_cuda_format_uuid(identity.gpu_uuid, candidate);
    if (mf_cuda_prefix_equal(token, candidate, token_size)) {
      if (*out_matched != UINT32_C(0)) {
        *out_matched = UINT32_C(0);
        return CUDA_SUCCESS;
      }
      *out_registry_index = (uint32_t)index;
      *out_matched = UINT32_C(1);
    }
  }
  return CUDA_SUCCESS;
}

static CUresult mf_cuda_build_visible_devices_locked(void) {
  const uint32_t registry_count = mf_client_registry_device_count_v1(&mf_cuda_global.registry);
  const char* configured = getenv("CUDA_VISIBLE_DEVICES");
  const char* cursor = configured;
  uint32_t* visible_devices = (uint32_t*)0;
  uint32_t visible_count = UINT32_C(0);
  uint32_t index = UINT32_C(0);
  if (registry_count > (uint32_t)INT32_MAX) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (configured != (const char*)0 && configured[0] == '\0') {
    return CUDA_SUCCESS;
  }
  if (registry_count != UINT32_C(0)) {
    visible_devices =
        (uint32_t*)mf_cuda_heap_malloc((size_t)registry_count * sizeof(*visible_devices));
    if (visible_devices == (uint32_t*)0) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
  }
  if (configured == (const char*)0) {
    for (index = UINT32_C(0); index < registry_count; ++index) {
      visible_devices[index] = index;
    }
    visible_count = registry_count;
  } else {
    for (;;) {
      const char* token_end = strchr(cursor, ',');
      const size_t token_size =
          token_end == (const char*)0 ? strlen(cursor) : (size_t)(token_end - cursor);
      uint32_t registry_index = UINT32_C(0);
      uint32_t matched = UINT32_C(0);
      CUresult result = mf_cuda_resolve_visible_token_locked(cursor, token_size, registry_count,
                                                             &registry_index, &matched);
      if (result != CUDA_SUCCESS) {
        free(visible_devices);
        return result;
      }
      if (matched == UINT32_C(0)) {
        break;
      }
      for (index = UINT32_C(0); index < visible_count; ++index) {
        if (visible_devices[index] == registry_index) {
          matched = UINT32_C(0);
          break;
        }
      }
      if (matched == UINT32_C(0)) {
        break;
      }
      visible_devices[visible_count] = registry_index;
      visible_count += UINT32_C(1);
      if (token_end == (const char*)0) {
        break;
      }
      cursor = token_end + 1;
    }
  }
  mf_cuda_global.visible_devices = visible_devices;
  mf_cuda_global.visible_count = visible_count;
  return CUDA_SUCCESS;
}

CUresult mf_cuda_registry_index_locked(CUdevice device, uint32_t* out_registry_index) {
  if (device < 0 || (uint32_t)device >= mf_cuda_global.visible_count) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  *out_registry_index = mf_cuda_global.visible_devices[(uint32_t)device];
  return CUDA_SUCCESS;
}

CUresult mf_cuda_visible_ordinal_locked(uint32_t registry_index, CUdevice* out_device) {
  uint32_t index = UINT32_C(0);
  for (index = UINT32_C(0); index < mf_cuda_global.visible_count; ++index) {
    if (mf_cuda_global.visible_devices[index] == registry_index) {
      *out_device = (CUdevice)index;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_DEVICE;
}

void mf_cuda_close_locked(void) {
  mf_cuda_global.closing = UINT32_C(1);
  mf_cuda_graph_reset_capture_state();
  while (atomic_load_explicit(&mf_cuda_global.active_waiters, memory_order_acquire) !=
         UINT32_C(0)) {
    mf_cuda_unlock();
    (void)sched_yield();
    mf_cuda_lock();
  }
  if (mf_cuda_global.initialized != UINT32_C(0) &&
      mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) == UINT32_C(0) &&
      mf_atomic_load_u32_acquire(&mf_cuda_global.transport_error) == (uint32_t)CUDA_SUCCESS) {
    (void)mf_cuda_copy_cache_release_locked(MF_CUDA_ARGUMENT_CACHE_ALL, UINT32_C(0), UINT32_C(0));
    (void)mf_cuda_argument_cache_release_locked(MF_CUDA_ARGUMENT_CACHE_ALL, UINT32_C(0),
                                                UINT32_C(0));
  }
  mf_cuda_abandon_pending_locked();
  mf_cuda_close_cdev_locked();
  if (mf_cuda_global.session.socket_fd >= 0) {
    mf_client_session_close_v1(&mf_cuda_global.session);
  }
  if (mf_cuda_global.completion.mapping != (void*)0) {
    mf_client_ring_close_v1(&mf_cuda_global.completion);
  }
  if (mf_cuda_global.submission.mapping != (void*)0) {
    mf_client_ring_close_v1(&mf_cuda_global.submission);
  }
  if (mf_cuda_global.registry.mapping != (void*)0) {
    mf_client_registry_close_v1(&mf_cuda_global.registry);
  }
  free(mf_cuda_global.visible_devices);
  (void)memset(mf_cuda_global.argument_cache, 0, sizeof(mf_cuda_global.argument_cache));
  (void)memset(mf_cuda_global.copy_cache, 0, sizeof(mf_cuda_global.copy_cache));
  (void)memset(mf_cuda_global.memory_arg_cache_refs, 0,
               sizeof(mf_cuda_global.memory_arg_cache_refs));
  (void)memset(mf_cuda_global.memory_copy_cache_refs, 0,
               sizeof(mf_cuda_global.memory_copy_cache_refs));
  (void)memset(mf_cuda_global.memory_pending_refs, 0, sizeof(mf_cuda_global.memory_pending_refs));
  mf_cuda_argument_cache_hash_clear_locked();
  mf_cuda_memory_addr_hash_clear_locked();
  mf_cuda_pending_tables_clear_locked();
  mf_cuda_global.module_free_hint = UINT32_C(0);
  mf_cuda_global.function_free_hint = UINT32_C(0);
  mf_cuda_global.context_free_hint = UINT32_C(0);
  mf_cuda_global.stream_free_hint = UINT32_C(0);
  mf_cuda_global.event_free_hint = UINT32_C(0);
  mf_cuda_global.argument_cache_clock = UINT32_C(0);
  atomic_store_explicit(&mf_cuda_global.pending_bound, UINT32_C(0), memory_order_release);
  atomic_store_explicit(&mf_cuda_global.pending_slot_hint, UINT32_C(0), memory_order_release);
  atomic_store_explicit(&mf_cuda_global.completion_ready_count, UINT32_C(0), memory_order_release);
  atomic_store_explicit(&mf_cuda_global.argument_cache_bound, UINT32_C(0), memory_order_release);
  atomic_store_explicit(&mf_cuda_global.copy_cache_bound, UINT32_C(0), memory_order_release);
  mf_cuda_global.visible_devices = (uint32_t*)0;
  mf_cuda_global.visible_count = UINT32_C(0);
  mf_cuda_global.process_view_revision = UINT64_C(0);
  mf_cuda_global.direct_host_copy_ready = UINT32_C(0);
  mf_cuda_global.cdev_active = UINT32_C(0);
  mf_atomic_store_u32_release(&mf_cuda_global.transport_error, (uint32_t)CUDA_SUCCESS);
  mf_cuda_global.initialized = UINT32_C(0);
  mf_cuda_global.closing = UINT32_C(0);
}

static mf_shared_status_v1 mf_cuda_try_initialize_cdev_locked(uint32_t* out_fallback) {
#if METAFLUX_PROVIDER_CDEV
  const uint64_t required_capabilities =
      MF_CLIENT_CAP_SHARED_DEVICE_V1 | MF_CLIENT_CAP_MEMFD_RING_V1 |
      MF_CLIENT_CAP_FUTEX_DOORBELL_V1 | MF_CLIENT_CAP_LIVE_CONTEXT_ACCOUNTING_V1 |
      MF_CLIENT_CAP_CDEV_BINDING_V1 | MF_CLIENT_CAP_KERNEL_REQUEST_V1;
  const uint64_t optional_capabilities = MF_CLIENT_CAP_TIMELINE_V1 | MF_CLIENT_CAP_TELEMETRY_V1 |
                                         MF_CLIENT_CAP_COPY_REGION_V1 |
                                         MF_CLIENT_CAP_DIRECT_HOST_COPY_V1;
  mf_client_control_response_v1 response;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  uint32_t control_status = MF_CLIENT_CONTROL_INTERNAL_ERROR;
  if (out_fallback == (uint32_t*)0) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  *out_fallback = UINT32_C(0);
  status = mf_cdev_session_open_default_v0(&mf_cuda_global.cdev_session);
  if (status == MF_SHARED_NOT_SUPPORTED) {
    *out_fallback = UINT32_C(1);
    return MF_SHARED_SUCCESS;
  }
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  status = mf_client_session_connect_default_capabilities_v1(
      required_capabilities, optional_capabilities, &mf_cuda_global.session);
  if (status == MF_SHARED_NOT_SUPPORTED) {
    *out_fallback = UINT32_C(1);
    mf_cuda_close_cdev_locked();
    mf_client_session_close_v1(&mf_cuda_global.session);
    return MF_SHARED_SUCCESS;
  }
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  if (!mf_registry_view_id_equal_v1(mf_cuda_global.cdev_session.registry_view_id,
                                    mf_cuda_global.session.registry_view_id) ||
      mf_cuda_global.cdev_session.device_generation != MF_CLIENT_QUEUE_GENERATION_V1) {
    return MF_SHARED_STALE_HANDLE;
  }
  status = mf_cdev_memory_alloc_v0(&mf_cuda_global.cdev_session, MF_CDEV_PAYLOAD_MAX_SIZE_V0,
                                   UINT64_C(4096), &mf_cuda_global.cdev_payload);
  if (status == MF_SHARED_NOT_SUPPORTED) {
    *out_fallback = UINT32_C(1);
    mf_cuda_close_cdev_locked();
    mf_client_session_close_v1(&mf_cuda_global.session);
    return MF_SHARED_SUCCESS;
  }
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  status = mf_client_session_control_v1(
      &mf_cuda_global.session, MF_CLIENT_CONTROL_CDEV_BIND_V1, UINT16_C(0),
      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, mf_cuda_global.cdev_session.device_generation, -1, &response,
      (int32_t*)0);
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  control_status = mf_client_load_le32_v1(response.bytes + 12);
  if (control_status == MF_CLIENT_CONTROL_UNSUPPORTED) {
    *out_fallback = UINT32_C(1);
    mf_cuda_close_cdev_locked();
    mf_client_session_close_v1(&mf_cuda_global.session);
    return MF_SHARED_SUCCESS;
  }
  if (control_status != MF_CLIENT_CONTROL_OK ||
      mf_client_load_le16_v1(response.bytes + 16) != UINT16_C(0) ||
      mf_client_load_le64_v1(response.bytes + 48) != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 ||
      mf_client_load_le64_v1(response.bytes + 56) == UINT64_C(0)) {
    return control_status == MF_CLIENT_CONTROL_OK ? MF_SHARED_MALFORMED
                                                   : MF_SHARED_INVALID_ARGUMENT;
  }
  mf_cuda_global.transport.view_id = mf_cuda_global.session.registry_view_id;
  mf_cuda_global.transport.submission_queue_id = MF_CLIENT_SUBMISSION_QUEUE_ID_V1;
  mf_cuda_global.transport.submission_queue_generation = MF_CLIENT_QUEUE_GENERATION_V1;
  mf_cuda_global.transport.completion_queue_id = MF_CLIENT_COMPLETION_QUEUE_ID_V1;
  mf_cuda_global.transport.completion_queue_generation = MF_CLIENT_QUEUE_GENERATION_V1;
  mf_cuda_global.transport.runtime_context_id = MF_CLIENT_RUNTIME_CONTEXT_ID_V1;
  mf_cuda_global.transport.runtime_event_id = MF_CLIENT_RUNTIME_EVENT_ID_V1;
  mf_cuda_global.transport.runtime_event_generation = MF_CLIENT_RUNTIME_EVENT_GENERATION_V1;
  mf_cuda_global.transport.runtime_add_kernel_id = MF_CLIENT_RUNTIME_ADD_KERNEL_ID_V1;
  mf_cuda_global.transport.negotiated_capabilities =
      mf_cuda_global.session.negotiated_capabilities & ~MF_CLIENT_CAP_DIRECT_HOST_COPY_V1;
  mf_cuda_global.session.negotiated_capabilities &= ~MF_CLIENT_CAP_DIRECT_HOST_COPY_V1;
  mf_cuda_global.cdev_active = UINT32_C(1);
  mf_cuda_take_session_mappings_locked();
  return MF_SHARED_SUCCESS;
#else
  if (out_fallback == (uint32_t*)0) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  *out_fallback = UINT32_C(1);
  return MF_SHARED_SUCCESS;
#endif
}

CUresult mf_cuda_initialize_locked(void) {
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  CUresult result = CUDA_SUCCESS;
  if (mf_cuda_global.closing != UINT32_C(0)) {
    return CUDA_ERROR_DEINITIALIZED;
  }
  if (mf_cuda_global.initialized != UINT32_C(0)) {
    return CUDA_SUCCESS;
  }
  (void)memset(mf_cuda_global.memory_arg_cache_refs, 0,
               sizeof(mf_cuda_global.memory_arg_cache_refs));
  (void)memset(mf_cuda_global.memory_copy_cache_refs, 0,
               sizeof(mf_cuda_global.memory_copy_cache_refs));
  (void)memset(mf_cuda_global.memory_pending_refs, 0, sizeof(mf_cuda_global.memory_pending_refs));
  mf_cuda_argument_cache_hash_clear_locked();
  mf_cuda_memory_addr_hash_clear_locked();
  mf_cuda_pending_tables_clear_locked();
  mf_cuda_global.module_free_hint = UINT32_C(0);
  mf_cuda_global.function_free_hint = UINT32_C(0);
  mf_cuda_global.context_free_hint = UINT32_C(0);
  mf_cuda_global.stream_free_hint = UINT32_C(0);
  mf_cuda_global.event_free_hint = UINT32_C(0);
  atomic_store_explicit(&mf_cuda_global.completion_ready_count, UINT32_C(0), memory_order_release);
  mf_cuda_global.argument_cache_clock = UINT32_C(0);
  mf_cuda_global.direct_host_copy_ready = UINT32_C(0);
  if (mf_cuda_global.transport.configured != UINT32_C(0)) {
    status =
        mf_client_registry_attach_v1(mf_cuda_global.transport.registry_fd,
                                     mf_cuda_global.transport.view_id, &mf_cuda_global.registry);
    if (status == MF_SHARED_SUCCESS) {
      status = mf_client_ring_attach_v1(
          mf_cuda_global.transport.submission_fd, mf_cuda_global.transport.view_id,
          mf_cuda_global.transport.submission_queue_id,
          mf_cuda_global.transport.submission_queue_generation, &mf_cuda_global.submission);
    }
    if (status == MF_SHARED_SUCCESS) {
      status = mf_client_ring_attach_v1(
          mf_cuda_global.transport.completion_fd, mf_cuda_global.transport.view_id,
          mf_cuda_global.transport.completion_queue_id,
          mf_cuda_global.transport.completion_queue_generation, &mf_cuda_global.completion);
    }
#if defined(METAFLUX_PROVIDER_TESTING)
    if (status == MF_SHARED_SUCCESS && (mf_cuda_global.transport.negotiated_capabilities &
                                        MF_CLIENT_CAP_DIRECT_HOST_COPY_V1) != UINT64_C(0)) {
      CUresult registration_failure = CUDA_SUCCESS;
      const mf_cuda_direct_registration_result registration =
          mf_cuda_register_host_address_space_locked(&registration_failure);
      if (registration == MF_CUDA_DIRECT_REGISTRATION_READY) {
        mf_cuda_global.direct_host_copy_ready = UINT32_C(1);
      } else if (registration == MF_CUDA_DIRECT_REGISTRATION_FALLBACK) {
        mf_cuda_global.transport.negotiated_capabilities &= ~MF_CLIENT_CAP_DIRECT_HOST_COPY_V1;
      } else {
        result = registration_failure;
      }
    }
#endif
  } else {
    uint32_t cdev_fallback = UINT32_C(0);
    status = mf_cuda_try_initialize_cdev_locked(&cdev_fallback);
    if (status == MF_SHARED_SUCCESS && cdev_fallback != UINT32_C(0)) {
      const uint64_t required_capabilities =
          MF_CLIENT_CAP_SHARED_DEVICE_V1 | MF_CLIENT_CAP_MEMFD_RING_V1 |
          MF_CLIENT_CAP_FUTEX_DOORBELL_V1 | MF_CLIENT_CAP_LIVE_CONTEXT_ACCOUNTING_V1 |
          MF_CLIENT_CAP_KERNEL_REQUEST_V1;
      const uint64_t optional_capabilities =
          MF_CLIENT_CAP_TIMELINE_V1 | MF_CLIENT_CAP_TELEMETRY_V1 | MF_CLIENT_CAP_COPY_REGION_V1 |
          MF_CLIENT_CAP_DIRECT_HOST_COPY_V1;
      status = mf_client_session_connect_default_capabilities_v1(
          required_capabilities, optional_capabilities, &mf_cuda_global.session);
    }
    if (status == MF_SHARED_SUCCESS && mf_cuda_global.cdev_active == UINT32_C(0)) {
      mf_cuda_global.transport.view_id = mf_cuda_global.session.registry_view_id;
      mf_cuda_global.transport.submission_queue_id = MF_CLIENT_SUBMISSION_QUEUE_ID_V1;
      mf_cuda_global.transport.submission_queue_generation = MF_CLIENT_QUEUE_GENERATION_V1;
      mf_cuda_global.transport.completion_queue_id = MF_CLIENT_COMPLETION_QUEUE_ID_V1;
      mf_cuda_global.transport.completion_queue_generation = MF_CLIENT_QUEUE_GENERATION_V1;
      mf_cuda_global.transport.runtime_context_id = MF_CLIENT_RUNTIME_CONTEXT_ID_V1;
      mf_cuda_global.transport.runtime_event_id = MF_CLIENT_RUNTIME_EVENT_ID_V1;
      mf_cuda_global.transport.runtime_event_generation = MF_CLIENT_RUNTIME_EVENT_GENERATION_V1;
      mf_cuda_global.transport.runtime_add_kernel_id = MF_CLIENT_RUNTIME_ADD_KERNEL_ID_V1;
      mf_cuda_global.transport.negotiated_capabilities =
          mf_cuda_global.session.negotiated_capabilities;
      if ((mf_cuda_global.transport.negotiated_capabilities & MF_CLIENT_CAP_DIRECT_HOST_COPY_V1) !=
          UINT64_C(0)) {
        CUresult registration_failure = CUDA_SUCCESS;
        const mf_cuda_direct_registration_result registration =
            mf_cuda_register_host_address_space_locked(&registration_failure);
        if (registration == MF_CUDA_DIRECT_REGISTRATION_READY) {
          mf_cuda_global.direct_host_copy_ready = UINT32_C(1);
        } else if (registration == MF_CUDA_DIRECT_REGISTRATION_FALLBACK) {
          mf_cuda_global.transport.negotiated_capabilities &= ~MF_CLIENT_CAP_DIRECT_HOST_COPY_V1;
          mf_cuda_global.session.negotiated_capabilities &= ~MF_CLIENT_CAP_DIRECT_HOST_COPY_V1;
        } else {
          result = registration_failure;
        }
      }
      if (result == CUDA_SUCCESS) {
        mf_cuda_take_session_mappings_locked();
      }
    }
  }
  if (status != MF_SHARED_SUCCESS) {
    mf_cuda_close_locked();
    return status == MF_SHARED_SYSTEM_ERROR ? CUDA_ERROR_SYSTEM_NOT_READY : mf_cuda_status(status);
  }
  if (result != CUDA_SUCCESS) {
    mf_cuda_close_locked();
    return result;
  }
  mf_cuda_global.process_view_revision =
      mf_client_registry_process_view_revision_v1(&mf_cuda_global.registry);
  if (mf_cuda_global.process_view_revision == UINT64_C(0)) {
    mf_cuda_close_locked();
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_build_visible_devices_locked();
  if (result != CUDA_SUCCESS) {
    mf_cuda_close_locked();
    return result;
  }
  mf_cuda_global.next_address = MF_CUDA_ADDRESS_BASE;
  mf_atomic_store_u32_release(&mf_cuda_global.transport_error, (uint32_t)CUDA_SUCCESS);
  mf_cuda_global.initialized = UINT32_C(1);
  return CUDA_SUCCESS;
}

CUresult mf_cuda_require_locked(void) {
  if (mf_cuda_global.closing != UINT32_C(0)) {
    return CUDA_ERROR_DEINITIALIZED;
  }
  if (mf_cuda_global.initialized == UINT32_C(0) &&
      getenv("METAFLUX_TRACE_STUBS") != (void*)0) {
    fprintf(stderr, "MF_REQUIRE_FAIL closing=%u initialized=%u\n",
            mf_cuda_global.closing, mf_cuda_global.initialized);
  }
  return mf_cuda_global.initialized == UINT32_C(0) ? CUDA_ERROR_NOT_INITIALIZED : CUDA_SUCCESS;
}
