#define _GNU_SOURCE

#include "metaflux/cuda/provider.h"

#include <linux/memfd.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define MF_TEST_OBJECT_CAPACITY UINT32_C(8192)
#define MF_TEST_OBJECT_DEVICE_MEMORY UINT32_C(1)
#define MF_TEST_OBJECT_HOST_MEMORY UINT32_C(2)
#define MF_TEST_OBJECT_ARTIFACT UINT32_C(3)
#define MF_TEST_OBJECT_ARGUMENT_BLOCK UINT32_C(4)
#define MF_TEST_OBJECT_MODULE UINT32_C(5)
#define MF_TEST_CONTEXT_ID UINT64_C(1)
#define MF_TEST_SUBMISSION_QUEUE_ID UINT64_C(1)
#define MF_TEST_COMPLETION_QUEUE_ID UINT64_C(2)
#define MF_TEST_QUEUE_GENERATION UINT64_C(1)
#define MF_TEST_EVENT_ID UINT64_C(1)
#define MF_TEST_EVENT_GENERATION UINT64_C(1)
#define MF_TEST_ADD_KERNEL_ID UINT64_C(1)
#define MF_TEST_DEVICE_COUNT UINT32_C(3)
#define MF_TEST_WARM_THREAD_COUNT UINT32_C(4)
#define MF_TEST_WARM_THREAD_ITERATIONS UINT32_C(4)
#define MF_CUDA_PROVIDER_TEST_COPY_ARGUMENT_SIZE                                                   \
  (sizeof(mf_argument_block_header_v1) +                                                           \
   ((size_t)MF_COPY_REGION_ARGUMENT_ENTRY_COUNT_V1 * sizeof(mf_argument_entry_v1)))

typedef struct mf_test_object {
  uint64_t id;
  uint64_t generation;
  uint64_t linked_id;
  uint64_t linked_generation;
  uint8_t* bytes;
  uint64_t byte_count;
  uint32_t kind;
  uint32_t active;
} mf_test_object;

typedef struct mf_test_add_argument_block {
  mf_argument_block_header_v1 header;
  mf_argument_entry_v1 entries[4];
} mf_test_add_argument_block;

typedef struct mf_cuda_fixture {
  int registry_fd;
  void* registry_mapping;
  uint64_t registry_size;
  mf_registry_view_id_v1 view_id;
  mf_client_ring_v1 submission;
  mf_client_ring_v1 completion;
  mf_test_object objects[MF_TEST_OBJECT_CAPACITY];
  uint64_t next_object_id;
  uint64_t event_timeline;
  pthread_mutex_t object_mutex;
  uint32_t object_mutex_initialized;
  atomic_uint stop;
  atomic_uint pause_completions;
  atomic_uint command_processed;
  atomic_uint injected_status;
  atomic_uint persistent_status;
  atomic_uint mismatch_next_request;
  atomic_uint fail_next_kernel_request_register;
  atomic_uint fail_next_module_load;
  atomic_uint argument_register_calls;
  atomic_uint argument_release_calls;
  atomic_uint live_contexts;
  atomic_uint context_acquire_calls;
  atomic_uint context_release_calls;
  atomic_uint reenter_control_once;
  atomic_uint reenter_control_result;
  atomic_uint reenter_read_once;
  atomic_uint reenter_read_result;
  pthread_t worker;
  uint32_t worker_started;
} mf_cuda_fixture;

typedef struct mf_cuda_context_thread_args {
  CUdevice device;
  atomic_uint* failure;
} mf_cuda_context_thread_args;

typedef struct mf_cuda_warm_thread_args {
  CUcontext context;
  CUfunction function;
  CUstream stream;
  CUevent event;
  CUdeviceptr output;
  CUdeviceptr left;
  CUdeviceptr right;
  unsigned int element_count;
  atomic_uint* ready;
  atomic_uint* go;
  atomic_uint* failure;
} mf_cuda_warm_thread_args;

typedef struct mf_cuda_ptds_thread_args {
  CUcontext context;
  CUevent event;
  CUresult set_current_result;
  CUresult query_result;
  CUresult synchronize_result;
  CUresult record_result;
} mf_cuda_ptds_thread_args;

typedef enum mf_cuda_release_kind {
  MF_CUDA_RELEASE_MEMORY,
  MF_CUDA_RELEASE_MODULE,
  MF_CUDA_RELEASE_STREAM,
  MF_CUDA_RELEASE_EVENT,
  MF_CUDA_RELEASE_STREAM_SYNCHRONIZE
} mf_cuda_release_kind;

typedef struct mf_cuda_release_thread_args {
  mf_cuda_release_kind kind;
  CUdeviceptr memory;
  CUcontext context;
  CUmodule module;
  CUstream stream;
  CUevent event;
  CUresult result;
  atomic_uint started;
  atomic_uint finished;
} mf_cuda_release_thread_args;

static void* mf_cuda_release_thread(void* context) {
  mf_cuda_release_thread_args* args = (mf_cuda_release_thread_args*)context;
  atomic_store_explicit(&args->started, UINT32_C(1), memory_order_release);
  switch (args->kind) {
  case MF_CUDA_RELEASE_MEMORY:
    args->result = cuCtxSetCurrent(args->context);
    if (args->result == CUDA_SUCCESS) {
      args->result = cuMemFree_v2(args->memory);
    }
    break;
  case MF_CUDA_RELEASE_MODULE:
    args->result = cuModuleUnload(args->module);
    break;
  case MF_CUDA_RELEASE_STREAM:
    args->result = cuCtxSetCurrent(args->context);
    if (args->result == CUDA_SUCCESS) {
      args->result = cuStreamDestroy_v2(args->stream);
    }
    break;
  case MF_CUDA_RELEASE_EVENT:
    args->result = cuEventDestroy_v2(args->event);
    break;
  case MF_CUDA_RELEASE_STREAM_SYNCHRONIZE:
    args->result = cuCtxSetCurrent(args->context);
    if (args->result == CUDA_SUCCESS) {
      args->result = cuStreamSynchronize(args->stream);
    }
    break;
  }
  atomic_store_explicit(&args->finished, UINT32_C(1), memory_order_release);
  return (void*)0;
}

static int mf_cuda_wait_finished(const atomic_uint* finished, uint64_t timeout_ns) {
  struct timespec start;
  struct timespec now;
  uint64_t start_ns = UINT64_C(0);
  uint64_t now_ns = UINT64_C(0);
  if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
    return 0;
  }
  start_ns = (uint64_t)start.tv_sec * UINT64_C(1000000000) + (uint64_t)start.tv_nsec;
  do {
    if (atomic_load_explicit(finished, memory_order_acquire) != UINT32_C(0)) {
      return 1;
    }
    (void)sched_yield();
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
      return 0;
    }
    now_ns = (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
  } while (now_ns - start_ns < timeout_ns);
  return 0;
}

static int mf_cuda_wait_for_provider_waiter(uint64_t timeout_ns) {
  struct timespec start;
  struct timespec now;
  uint64_t start_ns = UINT64_C(0);
  uint64_t now_ns = UINT64_C(0);
  if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
    return 0;
  }
  start_ns = (uint64_t)start.tv_sec * UINT64_C(1000000000) + (uint64_t)start.tv_nsec;
  do {
    if (mf_cuda_provider_test_active_waiter_count_v1() != UINT32_C(0)) {
      return 1;
    }
    (void)sched_yield();
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
      return 0;
    }
    now_ns = (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
  } while (now_ns - start_ns < timeout_ns);
  return 0;
}

static void* mf_cuda_ptds_thread(void* context) {
  mf_cuda_ptds_thread_args* args = (mf_cuda_ptds_thread_args*)context;
  args->set_current_result = cuCtxSetCurrent(args->context);
  if (args->set_current_result == CUDA_SUCCESS) {
    args->query_result = cuStreamQuery_ptsz((CUstream)0);
    args->synchronize_result = cuStreamSynchronize_ptsz((CUstream)0);
    args->record_result = cuEventRecord_ptsz(args->event, (CUstream)0);
  }
  return (void*)0;
}

static void* mf_cuda_context_thread(void* context) {
  mf_cuda_context_thread_args* args = (mf_cuda_context_thread_args*)context;
  uint32_t iteration = 0;
  for (iteration = 0; iteration < UINT32_C(32); ++iteration) {
    CUcontext created = (CUcontext)0;
    CUcontext current = (CUcontext)0;
    if (cuInit(UINT32_C(0)) != CUDA_SUCCESS ||
        cuCtxCreate_v2(&created, UINT32_C(0), args->device) != CUDA_SUCCESS ||
        cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != created ||
        cuCtxDestroy_v2(created) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
        current != (CUcontext)0) {
      atomic_store_explicit(args->failure, UINT32_C(1), memory_order_release);
      break;
    }
  }
  return (void*)0;
}

static int mf_cuda_run_context_threads(CUdevice device) {
  mf_cuda_context_thread_args args;
  pthread_t threads[4];
  atomic_uint failure;
  uint32_t created = 0;
  uint32_t index = 0;
  int result = 0;
  atomic_init(&failure, UINT32_C(0));
  args.device = device;
  args.failure = &failure;
  for (index = 0; index < (uint32_t)(sizeof(threads) / sizeof(threads[0])); ++index) {
    if (pthread_create(&threads[index], (const pthread_attr_t*)0, mf_cuda_context_thread, &args) !=
        0) {
      result = -1;
      break;
    }
    created += UINT32_C(1);
  }
  for (index = 0; index < created; ++index) {
    if (pthread_join(threads[index], (void**)0) != 0) {
      result = -1;
    }
  }
  return result == 0 && atomic_load_explicit(&failure, memory_order_acquire) == UINT32_C(0) ? 0
                                                                                            : -1;
}

static void* mf_cuda_warm_thread(void* context) {
  mf_cuda_warm_thread_args* args = (mf_cuda_warm_thread_args*)context;
  CUdeviceptr output = args->output;
  CUdeviceptr left = args->left;
  CUdeviceptr right = args->right;
  unsigned int element_count = args->element_count;
  void* parameters[4] = {&output, &left, &right, &element_count};
  uint32_t iteration = UINT32_C(0);
  if (cuCtxSetCurrent(args->context) != CUDA_SUCCESS) {
    atomic_store_explicit(args->failure, UINT32_C(1), memory_order_release);
  }
  (void)atomic_fetch_add_explicit(args->ready, UINT32_C(1), memory_order_acq_rel);
  while (atomic_load_explicit(args->go, memory_order_acquire) == UINT32_C(0)) {
    (void)sched_yield();
  }
  if (atomic_load_explicit(args->failure, memory_order_acquire) != UINT32_C(0)) {
    return (void*)0;
  }
  for (iteration = UINT32_C(0); iteration < MF_TEST_WARM_THREAD_ITERATIONS; ++iteration) {
    if (cuMemcpyDtoDAsync_v2(output, left, (size_t)element_count * sizeof(uint32_t),
                             args->stream) != CUDA_SUCCESS ||
        cuLaunchKernel(args->function, UINT32_C(1), UINT32_C(2), UINT32_C(1), UINT32_C(2),
                       UINT32_C(2), UINT32_C(1), UINT32_C(0), args->stream, parameters,
                       (void**)0) != CUDA_SUCCESS ||
        cuEventRecord(args->event, args->stream) != CUDA_SUCCESS ||
        cuStreamWaitEvent(args->stream, args->event, UINT32_C(0)) != CUDA_SUCCESS) {
      atomic_store_explicit(args->failure, UINT32_C(1), memory_order_release);
      break;
    }
  }
  return (void*)0;
}

static int mf_cuda_run_warm_path_threads(CUcontext context, CUfunction function, CUdeviceptr output,
                                         CUdeviceptr left, CUdeviceptr right,
                                         unsigned int element_count) {
  mf_cuda_warm_thread_args args[MF_TEST_WARM_THREAD_COUNT];
  mf_cuda_provider_test_path_counters_v1 before = {0};
  mf_cuda_provider_test_path_counters_v1 after = {0};
  pthread_t threads[MF_TEST_WARM_THREAD_COUNT];
  atomic_uint ready;
  atomic_uint go;
  atomic_uint failure;
  uint32_t created = UINT32_C(0);
  uint32_t index = UINT32_C(0);
  int result = 0;
  (void)memset(args, 0, sizeof(args));
  (void)memset(threads, 0, sizeof(threads));
  atomic_init(&ready, UINT32_C(0));
  atomic_init(&go, UINT32_C(0));
  atomic_init(&failure, UINT32_C(0));
  for (index = UINT32_C(0); index < MF_TEST_WARM_THREAD_COUNT; ++index) {
    args[index].context = context;
    args[index].function = function;
    args[index].output = output;
    args[index].left = left;
    args[index].right = right;
    args[index].element_count = element_count;
    args[index].ready = &ready;
    args[index].go = &go;
    args[index].failure = &failure;
    if (cuStreamCreate(&args[index].stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        cuEventCreate(&args[index].event, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS ||
        pthread_create(&threads[index], (const pthread_attr_t*)0, mf_cuda_warm_thread,
                       &args[index]) != 0) {
      result = -1;
      break;
    }
    created += UINT32_C(1);
  }
  while (result == 0 &&
         atomic_load_explicit(&ready, memory_order_acquire) != MF_TEST_WARM_THREAD_COUNT) {
    (void)sched_yield();
  }
  mf_cuda_provider_test_get_path_counters_v1(&before);
  atomic_store_explicit(&go, UINT32_C(1), memory_order_release);
  for (index = UINT32_C(0); index < created; ++index) {
    if (pthread_join(threads[index], (void**)0) != 0) {
      result = -1;
    }
  }
  mf_cuda_provider_test_get_path_counters_v1(&after);
  if (created != MF_TEST_WARM_THREAD_COUNT ||
      atomic_load_explicit(&failure, memory_order_acquire) != UINT32_C(0) ||
      after.dispatch_lock_acquisitions != before.dispatch_lock_acquisitions ||
      after.global_lock_acquisitions != before.global_lock_acquisitions ||
      after.heap_allocation_attempts != before.heap_allocation_attempts ||
      after.queue_gate_acquisitions - before.queue_gate_acquisitions !=
          (uint64_t)MF_TEST_WARM_THREAD_COUNT * (uint64_t)MF_TEST_WARM_THREAD_ITERATIONS *
              UINT64_C(4)) {
    result = -1;
  }
  for (index = UINT32_C(0); index < MF_TEST_WARM_THREAD_COUNT; ++index) {
    if (args[index].stream != (CUstream)0 &&
        cuStreamSynchronize(args[index].stream) != CUDA_SUCCESS) {
      result = -1;
    }
    if (args[index].event != (CUevent)0 && cuEventDestroy_v2(args[index].event) != CUDA_SUCCESS) {
      result = -1;
    }
    if (args[index].stream != (CUstream)0 &&
        cuStreamDestroy_v2(args[index].stream) != CUDA_SUCCESS) {
      result = -1;
    }
  }
  return result;
}

static int mf_cuda_audit_warm_aliases(CUfunction function, CUstream stream, CUevent event,
                                      CUdeviceptr output, CUdeviceptr left, CUdeviceptr right,
                                      const uint32_t host_values[8], unsigned int element_count) {
  uint32_t host_readback[8] = {0};
  CUdeviceptr parameter_output = output;
  CUdeviceptr parameter_left = left;
  CUdeviceptr parameter_right = right;
  unsigned int parameter_count = element_count;
  void* parameters[4] = {&parameter_output, &parameter_left, &parameter_right, &parameter_count};
  mf_cuda_provider_test_path_counters_v1 before = {0};
  mf_cuda_provider_test_path_counters_v1 after = {0};
  mf_cuda_provider_test_get_path_counters_v1(&before);
  if (cuMemcpyHtoD_v2(left, host_values, (size_t)element_count * sizeof(uint32_t)) !=
          CUDA_SUCCESS ||
      cuMemcpyDtoH_v2(host_readback, left, (size_t)element_count * sizeof(uint32_t)) !=
          CUDA_SUCCESS ||
      cuMemcpyDtoD_v2(output, left, (size_t)element_count * sizeof(uint32_t)) != CUDA_SUCCESS ||
      cuMemcpyHtoD_v2_ptds(left, host_values, (size_t)element_count * sizeof(uint32_t)) !=
          CUDA_SUCCESS ||
      cuMemcpyDtoH_v2_ptds(host_readback, left, (size_t)element_count * sizeof(uint32_t)) !=
          CUDA_SUCCESS ||
      cuMemcpyDtoD_v2_ptds(output, left, (size_t)element_count * sizeof(uint32_t)) !=
          CUDA_SUCCESS ||
      cuMemcpyHtoDAsync_v2(left, host_values, (size_t)element_count * sizeof(uint32_t), stream) !=
          CUDA_SUCCESS ||
      cuMemcpyDtoHAsync_v2(host_readback, left, (size_t)element_count * sizeof(uint32_t), stream) !=
          CUDA_SUCCESS ||
      cuMemcpyDtoDAsync_v2(output, left, (size_t)element_count * sizeof(uint32_t), stream) !=
          CUDA_SUCCESS ||
      cuMemcpyHtoDAsync_v2_ptsz(left, host_values, (size_t)element_count * sizeof(uint32_t),
                                stream) != CUDA_SUCCESS ||
      cuMemcpyDtoHAsync_v2_ptsz(host_readback, left, (size_t)element_count * sizeof(uint32_t),
                                stream) != CUDA_SUCCESS ||
      cuMemcpyDtoDAsync_v2_ptsz(output, left, (size_t)element_count * sizeof(uint32_t), stream) !=
          CUDA_SUCCESS ||
      cuLaunchKernel(function, UINT32_C(1), UINT32_C(2), UINT32_C(1), UINT32_C(2), UINT32_C(2),
                     UINT32_C(1), UINT32_C(0), stream, parameters, (void**)0) != CUDA_SUCCESS ||
      cuLaunchKernel_ptsz(function, UINT32_C(1), UINT32_C(2), UINT32_C(1), UINT32_C(2), UINT32_C(2),
                          UINT32_C(1), UINT32_C(0), stream, parameters,
                          (void**)0) != CUDA_SUCCESS ||
      cuEventRecord(event, stream) != CUDA_SUCCESS ||
      cuEventRecord_ptsz(event, stream) != CUDA_SUCCESS ||
      cuStreamWaitEvent(stream, event, UINT32_C(0)) != CUDA_SUCCESS ||
      cuStreamWaitEvent_ptsz(stream, event, UINT32_C(0)) != CUDA_SUCCESS) {
    return -1;
  }
  mf_cuda_provider_test_get_path_counters_v1(&after);
  if (after.dispatch_lock_acquisitions != before.dispatch_lock_acquisitions ||
      after.global_lock_acquisitions != before.global_lock_acquisitions ||
      after.heap_allocation_attempts != before.heap_allocation_attempts ||
      after.queue_gate_acquisitions - before.queue_gate_acquisitions != UINT64_C(18) ||
      cuStreamSynchronize(stream) != CUDA_SUCCESS ||
      memcmp(host_readback, host_values, (size_t)element_count * sizeof(uint32_t)) != 0) {
    return -1;
  }
  return 0;
}

static mf_test_object* mf_test_find(mf_cuda_fixture* fixture, uint64_t id) {
  uint32_t index = 0;
  for (index = 0; index < MF_TEST_OBJECT_CAPACITY; ++index) {
    if (fixture->objects[index].active != UINT32_C(0) && fixture->objects[index].id == id) {
      return &fixture->objects[index];
    }
  }
  return (mf_test_object*)0;
}

static uint32_t mf_test_active_object_count(mf_cuda_fixture* fixture) {
  uint32_t active = 0;
  uint32_t index = 0;
  (void)pthread_mutex_lock(&fixture->object_mutex);
  for (index = 0; index < MF_TEST_OBJECT_CAPACITY; ++index) {
    active += fixture->objects[index].active != UINT32_C(0) ? UINT32_C(1) : UINT32_C(0);
  }
  (void)pthread_mutex_unlock(&fixture->object_mutex);
  return active;
}

static uint32_t mf_test_active_kind_count(mf_cuda_fixture* fixture, uint32_t kind) {
  uint32_t active = UINT32_C(0);
  uint32_t index = UINT32_C(0);
  (void)pthread_mutex_lock(&fixture->object_mutex);
  for (index = UINT32_C(0); index < MF_TEST_OBJECT_CAPACITY; ++index) {
    active += fixture->objects[index].active != UINT32_C(0) && fixture->objects[index].kind == kind
                  ? UINT32_C(1)
                  : UINT32_C(0);
  }
  (void)pthread_mutex_unlock(&fixture->object_mutex);
  return active;
}

static uint64_t mf_test_active_kind_id(mf_cuda_fixture* fixture, uint32_t kind) {
  uint32_t index = UINT32_C(0);
  uint64_t id = UINT64_C(0);
  (void)pthread_mutex_lock(&fixture->object_mutex);
  for (index = UINT32_C(0); index < MF_TEST_OBJECT_CAPACITY; ++index) {
    if (fixture->objects[index].active != UINT32_C(0) && fixture->objects[index].kind == kind) {
      id = fixture->objects[index].id;
      break;
    }
  }
  (void)pthread_mutex_unlock(&fixture->object_mutex);
  return id;
}

static int mf_test_copy_latest_arg_block(mf_cuda_fixture* fixture,
                                         mf_argument_block_header_v1* out_header,
                                         mf_argument_entry_v1 out_entries[16]) {
  uint32_t index = UINT32_C(0);
  uint64_t best_id = UINT64_C(0);
  int found = 0;
  (void)pthread_mutex_lock(&fixture->object_mutex);
  for (index = UINT32_C(0); index < MF_TEST_OBJECT_CAPACITY; ++index) {
    const mf_test_object* obj = &fixture->objects[index];
    if (obj->active != UINT32_C(0) && obj->kind == MF_TEST_OBJECT_ARGUMENT_BLOCK &&
        obj->bytes != (const uint8_t*)0 && obj->byte_count >= sizeof(*out_header) &&
        obj->id > best_id) {
      mf_argument_block_header_v1 hdr;
      (void)memcpy(&hdr, obj->bytes, sizeof(hdr));
      if (hdr.entry_count <= UINT32_C(16) &&
          obj->byte_count >= sizeof(hdr) + (size_t)hdr.entry_count * sizeof(mf_argument_entry_v1)) {
        best_id = obj->id;
        *out_header = hdr;
        (void)memset(out_entries, 0, 16U * sizeof(mf_argument_entry_v1));
        (void)memcpy(out_entries, obj->bytes + sizeof(hdr),
                     (size_t)hdr.entry_count * sizeof(mf_argument_entry_v1));
        found = 1;
      }
    }
  }
  (void)pthread_mutex_unlock(&fixture->object_mutex);
  return found;
}

static int mf_test_copy_prev_arg_block(mf_cuda_fixture* fixture,
                                       mf_argument_block_header_v1* out_header,
                                       mf_argument_entry_v1 out_entries[16]) {
  uint32_t index = UINT32_C(0);
  uint64_t best_id = UINT64_C(0);
  uint64_t prev_id = UINT64_C(0);
  int found = 0;
  (void)pthread_mutex_lock(&fixture->object_mutex);
  for (index = UINT32_C(0); index < MF_TEST_OBJECT_CAPACITY; ++index) {
    const mf_test_object* obj = &fixture->objects[index];
    if (obj->active != UINT32_C(0) && obj->kind == MF_TEST_OBJECT_ARGUMENT_BLOCK &&
        obj->bytes != (const uint8_t*)0 && obj->byte_count >= sizeof(*out_header) &&
        obj->id > best_id) {
      best_id = obj->id;
    }
  }
  for (index = UINT32_C(0); index < MF_TEST_OBJECT_CAPACITY; ++index) {
    const mf_test_object* obj = &fixture->objects[index];
    if (obj->active != UINT32_C(0) && obj->kind == MF_TEST_OBJECT_ARGUMENT_BLOCK &&
        obj->bytes != (const uint8_t*)0 && obj->byte_count >= sizeof(*out_header) &&
        obj->id < best_id && obj->id > prev_id) {
      mf_argument_block_header_v1 hdr;
      (void)memcpy(&hdr, obj->bytes, sizeof(hdr));
      if (hdr.entry_count <= UINT32_C(16) &&
          obj->byte_count >= sizeof(hdr) + (size_t)hdr.entry_count * sizeof(mf_argument_entry_v1)) {
        prev_id = obj->id;
        *out_header = hdr;
        (void)memset(out_entries, 0, 16U * sizeof(mf_argument_entry_v1));
        (void)memcpy(out_entries, obj->bytes + sizeof(hdr),
                     (size_t)hdr.entry_count * sizeof(mf_argument_entry_v1));
        found = 1;
      }
    }
  }
  (void)pthread_mutex_unlock(&fixture->object_mutex);
  return found;
}

static mf_shared_status_v1 mf_test_resolve(mf_cuda_fixture* fixture, uint64_t id,
                                           uint64_t generation, uint32_t kind,
                                           mf_test_object** output) {
  mf_test_object* object = mf_test_find(fixture, id);
  if (object == (mf_test_object*)0 || object->generation != generation || object->kind != kind) {
    return MF_SHARED_STALE_HANDLE;
  }
  *output = object;
  return MF_SHARED_SUCCESS;
}

static int mf_test_memory_kind(uint32_t kind) {
  return kind == MF_TEST_OBJECT_DEVICE_MEMORY || kind == MF_TEST_OBJECT_HOST_MEMORY;
}

static mf_shared_status_v1 mf_test_resolve_memory(mf_cuda_fixture* fixture, uint64_t id,
                                                  uint64_t generation, mf_test_object** output) {
  mf_test_object* object = mf_test_find(fixture, id);
  if (object == (mf_test_object*)0 || object->generation != generation ||
      !mf_test_memory_kind(object->kind)) {
    return MF_SHARED_STALE_HANDLE;
  }
  *output = object;
  return MF_SHARED_SUCCESS;
}

static mf_shared_status_v1 mf_test_add_object(mf_cuda_fixture* fixture, uint32_t kind,
                                              const uint8_t* bytes, uint64_t byte_count,
                                              uint64_t linked_id, uint64_t linked_generation,
                                              uint64_t* out_id, uint64_t* out_generation) {
  uint32_t index = 0;
  mf_test_object* object = (mf_test_object*)0;
  if (byte_count > (uint64_t)SIZE_MAX) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  for (index = 0; index < MF_TEST_OBJECT_CAPACITY; ++index) {
    if (fixture->objects[index].active == UINT32_C(0)) {
      object = &fixture->objects[index];
      break;
    }
  }
  if (object == (mf_test_object*)0) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  object->bytes = byte_count == UINT64_C(0) ? (uint8_t*)0 : (uint8_t*)malloc((size_t)byte_count);
  if (byte_count != UINT64_C(0) && object->bytes == (uint8_t*)0) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  if (byte_count != UINT64_C(0)) {
    if (bytes == (const uint8_t*)0) {
      (void)memset(object->bytes, 0, (size_t)byte_count);
    } else {
      (void)memcpy(object->bytes, bytes, (size_t)byte_count);
    }
  }
  fixture->next_object_id += UINT64_C(1);
  object->id = fixture->next_object_id;
  object->generation += UINT64_C(1);
  if (object->generation == UINT64_C(0)) {
    object->generation = UINT64_C(1);
  }
  object->linked_id = linked_id;
  object->linked_generation = linked_generation;
  object->byte_count = byte_count;
  object->kind = kind;
  object->active = UINT32_C(1);
  *out_id = object->id;
  *out_generation = object->generation;
  return MF_SHARED_SUCCESS;
}

static mf_shared_status_v1 mf_test_release(mf_cuda_fixture* fixture, uint64_t id,
                                           uint64_t generation, uint32_t kind) {
  mf_test_object* object = (mf_test_object*)0;
  mf_shared_status_v1 status = mf_test_resolve(fixture, id, generation, kind, &object);
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  free(object->bytes);
  object->bytes = (uint8_t*)0;
  object->byte_count = UINT64_C(0);
  object->active = UINT32_C(0);
  return MF_SHARED_SUCCESS;
}

static uint32_t mf_test_control_status(mf_shared_status_v1 status) {
  switch (status) {
  case MF_SHARED_SUCCESS:
    return MF_CLIENT_CONTROL_OK;
  case MF_SHARED_STALE_HANDLE:
    return MF_CLIENT_CONTROL_STALE_GENERATION;
  case MF_SHARED_INVALID_ARGUMENT:
    return MF_CLIENT_CONTROL_INVALID_ARGUMENT;
  case MF_SHARED_RESOURCE_EXHAUSTED:
    return MF_CLIENT_CONTROL_RESOURCE_EXHAUSTED;
  case MF_SHARED_NOT_SUPPORTED:
    return MF_CLIENT_CONTROL_UNSUPPORTED;
  default:
    return MF_CLIENT_CONTROL_INTERNAL_ERROR;
  }
}

static mf_shared_status_v1 mf_test_control(void* context,
                                           const mf_client_control_request_v1* request,
                                           const uint8_t* payload, uint64_t payload_size,
                                           mf_client_control_response_v1* response) {
  mf_cuda_fixture* fixture = (mf_cuda_fixture*)context;
  uint16_t opcode = 0;
  uint16_t flags = 0;
  uint64_t object_id = 0;
  uint64_t argument = 0;
  uint64_t response_id = 0;
  uint64_t response_generation = 0;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  if (fixture == (mf_cuda_fixture*)0 || response == (mf_client_control_response_v1*)0 ||
      mf_client_control_request_validate_v1(request) != MF_CLIENT_CONTROL_OK) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  if (mf_client_load_le64_v1(request->bytes + 32) != fixture->view_id.daemon_incarnation ||
      mf_client_load_le64_v1(request->bytes + 40) != fixture->view_id.view_serial) {
    status = MF_SHARED_STALE_HANDLE;
  }
  opcode = mf_client_load_le16_v1(request->bytes + 12);
  flags = mf_client_load_le16_v1(request->bytes + 14);
  object_id = mf_client_load_le64_v1(request->bytes + 48);
  argument = mf_client_load_le64_v1(request->bytes + 56);
  response_id = object_id;
  response_generation = argument;
  if (status == MF_SHARED_SUCCESS) {
    if (atomic_exchange_explicit(&fixture->reenter_control_once, UINT32_C(0),
                                 memory_order_acq_rel) != UINT32_C(0)) {
      int count = -1;
      const CUresult reenter_result = cuDeviceGetCount(&count);
      atomic_store_explicit(&fixture->reenter_control_result,
                            (uint32_t)(reenter_result == CUDA_SUCCESS && count == 2
                                           ? CUDA_SUCCESS
                                           : CUDA_ERROR_UNKNOWN),
                            memory_order_release);
    }
    (void)pthread_mutex_lock(&fixture->object_mutex);
    switch (opcode) {
    case MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1:
      if ((flags & MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD) == UINT16_C(0) ||
          (flags & (MF_CLIENT_CONTROL_FLAG_READ | MF_CLIENT_CONTROL_FLAG_WRITE)) == UINT16_C(0) ||
          object_id != MF_TEST_CONTEXT_ID || argument == UINT64_C(0) ||
          payload == (const uint8_t*)0 || payload_size != argument) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else {
        status = mf_test_add_object(fixture, MF_TEST_OBJECT_HOST_MEMORY, payload, payload_size,
                                    UINT64_C(0), UINT64_C(0), &response_id, &response_generation);
      }
      break;
    case MF_CLIENT_CONTROL_HOST_MEMORY_RELEASE_V1:
      status = flags == UINT16_C(0) && payload_size == UINT64_C(0)
                   ? mf_test_release(fixture, object_id, argument, MF_TEST_OBJECT_HOST_MEMORY)
                   : MF_SHARED_INVALID_ARGUMENT;
      break;
    case MF_CLIENT_CONTROL_ARTIFACT_REGISTER_V1:
      if (flags != (MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_PTX) ||
          object_id != MF_TEST_CONTEXT_ID || argument == UINT64_C(0) ||
          payload == (const uint8_t*)0 || payload_size != argument) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else {
        status = mf_test_add_object(fixture, MF_TEST_OBJECT_ARTIFACT, payload, payload_size,
                                    UINT64_C(0), UINT64_C(0), &response_id, &response_generation);
      }
      break;
    case MF_CLIENT_CONTROL_KERNEL_REQUEST_REGISTER_V1:
      if (flags != MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD || object_id != MF_TEST_CONTEXT_ID ||
          argument == UINT64_C(0) || payload == (const uint8_t*)0 || payload_size != argument ||
          mf_client_kernel_request_validate_v1(payload, payload_size) != MF_CLIENT_CONTROL_OK) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else if (atomic_exchange_explicit(&fixture->fail_next_kernel_request_register,
                                          UINT32_C(0), memory_order_acq_rel) != UINT32_C(0)) {
        status = MF_SHARED_SYSTEM_ERROR;
      } else {
        status = mf_test_add_object(fixture, MF_TEST_OBJECT_ARTIFACT, payload, payload_size,
                                    UINT64_C(0), UINT64_C(0), &response_id, &response_generation);
      }
      break;
    case MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1:
      status = flags == UINT16_C(0) && payload_size == UINT64_C(0)
                   ? mf_test_release(fixture, object_id, argument, MF_TEST_OBJECT_ARTIFACT)
                   : MF_SHARED_INVALID_ARGUMENT;
      break;
    case MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1:
      (void)atomic_fetch_add_explicit(&fixture->argument_register_calls, UINT32_C(1),
                                      memory_order_relaxed);
      if (flags != MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD || object_id != MF_TEST_CONTEXT_ID ||
          argument == UINT64_C(0) || payload == (const uint8_t*)0 || payload_size != argument ||
          mf_client_argument_block_validate_v1(payload, payload_size) != MF_SHARED_SUCCESS) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else {
        status = mf_test_add_object(fixture, MF_TEST_OBJECT_ARGUMENT_BLOCK, payload, payload_size,
                                    UINT64_C(0), UINT64_C(0), &response_id, &response_generation);
      }
      break;
    case MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1:
      (void)atomic_fetch_add_explicit(&fixture->argument_release_calls, UINT32_C(1),
                                      memory_order_relaxed);
      status = flags == UINT16_C(0) && payload_size == UINT64_C(0)
                   ? mf_test_release(fixture, object_id, argument, MF_TEST_OBJECT_ARGUMENT_BLOCK)
                   : MF_SHARED_INVALID_ARGUMENT;
      break;
    case MF_CLIENT_CONTROL_CONTEXT_ACQUIRE_V1:
      if (flags != UINT16_C(0) || object_id != MF_TEST_CONTEXT_ID || argument != UINT64_C(1) ||
          payload_size != UINT64_C(0)) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else if (atomic_load_explicit(&fixture->live_contexts, memory_order_relaxed) ==
                 UINT32_MAX) {
        status = MF_SHARED_RESOURCE_EXHAUSTED;
      } else {
        (void)atomic_fetch_add_explicit(&fixture->live_contexts, UINT32_C(1), memory_order_relaxed);
        (void)atomic_fetch_add_explicit(&fixture->context_acquire_calls, UINT32_C(1),
                                        memory_order_relaxed);
      }
      break;
    case MF_CLIENT_CONTROL_CONTEXT_RELEASE_V1:
      if (flags != UINT16_C(0) || object_id != MF_TEST_CONTEXT_ID || argument != UINT64_C(1) ||
          payload_size != UINT64_C(0) ||
          atomic_load_explicit(&fixture->live_contexts, memory_order_relaxed) == UINT32_C(0)) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else {
        (void)atomic_fetch_sub_explicit(&fixture->live_contexts, UINT32_C(1), memory_order_relaxed);
        (void)atomic_fetch_add_explicit(&fixture->context_release_calls, UINT32_C(1),
                                        memory_order_relaxed);
      }
      break;
    default:
      status = MF_SHARED_NOT_SUPPORTED;
      break;
    }
    (void)pthread_mutex_unlock(&fixture->object_mutex);
  }
  mf_client_control_response_init_v1(
      response, mf_test_control_status(status), UINT32_C(0),
      mf_client_load_le64_v1(request->bytes + 24), fixture->view_id.daemon_incarnation,
      fixture->view_id.view_serial, status == MF_SHARED_SUCCESS ? response_id : UINT64_C(0),
      status == MF_SHARED_SUCCESS ? response_generation : UINT64_C(0));
  return MF_SHARED_SUCCESS;
}

static mf_shared_status_v1 mf_test_read_object(const void* context, uint64_t object_id,
                                               uint64_t object_generation, uint64_t offset,
                                               uint8_t* bytes, uint64_t byte_count) {
  mf_cuda_fixture* fixture = (mf_cuda_fixture*)context;
  mf_test_object* object = (mf_test_object*)0;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  if (fixture == (mf_cuda_fixture*)0 || (byte_count != UINT64_C(0) && bytes == (uint8_t*)0)) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  if (atomic_exchange_explicit(&fixture->reenter_read_once, UINT32_C(0), memory_order_acq_rel) !=
      UINT32_C(0)) {
    int count = -1;
    const CUresult reenter_result = cuDeviceGetCount(&count);
    atomic_store_explicit(&fixture->reenter_read_result,
                          (uint32_t)(reenter_result == CUDA_SUCCESS && count == 2
                                         ? CUDA_SUCCESS
                                         : CUDA_ERROR_UNKNOWN),
                          memory_order_release);
  }
  (void)pthread_mutex_lock(&fixture->object_mutex);
  status = mf_test_resolve_memory(fixture, object_id, object_generation, &object);
  if (status == MF_SHARED_SUCCESS &&
      (offset > object->byte_count || byte_count > object->byte_count - offset)) {
    status = MF_SHARED_INVALID_ARGUMENT;
  }
  if (status == MF_SHARED_SUCCESS && byte_count != UINT64_C(0)) {
    (void)memcpy(bytes, object->bytes + (size_t)offset, (size_t)byte_count);
  }
  (void)pthread_mutex_unlock(&fixture->object_mutex);
  return status;
}

static int mf_test_registry_create(mf_cuda_fixture* fixture) {
  uint64_t offset = sizeof(mf_shared_registry_header_v1);
  mf_shared_registry_header_v1* header = (mf_shared_registry_header_v1*)0;
  mf_view_admission_control_v1* view_admission = (mf_view_admission_control_v1*)0;
  mf_registry_view_control_v1* view_control = (mf_registry_view_control_v1*)0;
  mf_virtual_device_identity_v1* identity = (mf_virtual_device_identity_v1*)0;
  mf_device_admission_control_v1* device_admission = (mf_device_admission_control_v1*)0;
  mf_virtual_device_lifecycle_fence_v1* fence = (mf_virtual_device_lifecycle_fence_v1*)0;
  mf_telemetry_control_v1* telemetry_control = (mf_telemetry_control_v1*)0;
  mf_virtual_device_telemetry_v1* bank0 = (mf_virtual_device_telemetry_v1*)0;
  mf_virtual_device_telemetry_v1* bank1 = (mf_virtual_device_telemetry_v1*)0;
  uint32_t index = 0;
  fixture->registry_size =
      sizeof(mf_shared_registry_header_v1) + sizeof(mf_view_admission_control_v1) +
      sizeof(mf_registry_view_control_v1) +
      ((uint64_t)MF_TEST_DEVICE_COUNT * sizeof(mf_virtual_device_identity_v1)) +
      ((uint64_t)MF_TEST_DEVICE_COUNT * sizeof(mf_device_admission_control_v1)) +
      ((uint64_t)MF_TEST_DEVICE_COUNT * sizeof(mf_virtual_device_lifecycle_fence_v1)) +
      sizeof(mf_telemetry_control_v1) +
      (UINT64_C(2) * (uint64_t)MF_TEST_DEVICE_COUNT * sizeof(mf_virtual_device_telemetry_v1));
  fixture->registry_fd = memfd_create("metaflux-cuda-test-registry", MFD_CLOEXEC);
  if (fixture->registry_fd < 0 ||
      ftruncate(fixture->registry_fd, (off_t)fixture->registry_size) != 0) {
    return -1;
  }
  fixture->registry_mapping = mmap((void*)0, (size_t)fixture->registry_size, PROT_READ | PROT_WRITE,
                                   MAP_SHARED, fixture->registry_fd, 0);
  if (fixture->registry_mapping == MAP_FAILED) {
    fixture->registry_mapping = (void*)0;
    return -1;
  }
  (void)memset(fixture->registry_mapping, 0, (size_t)fixture->registry_size);
  header = (mf_shared_registry_header_v1*)fixture->registry_mapping;
  header->magic = MF_SHARED_REGISTRY_MAGIC;
  header->abi_version = MF_SHARED_DEVICE_ABI_VERSION_1;
  header->header_size = (uint32_t)sizeof(*header);
  header->total_size = fixture->registry_size;
  header->registry_view_id = fixture->view_id;
  header->process_view_revision = UINT64_C(1);
  header->device_count = MF_TEST_DEVICE_COUNT;
  header->telemetry_row_count = MF_TEST_DEVICE_COUNT;
  header->view_admission_offset = offset;
  view_admission = (mf_view_admission_control_v1*)((uint8_t*)fixture->registry_mapping + offset);
  offset += sizeof(*view_admission);
  header->view_control_offset = offset;
  view_control = (mf_registry_view_control_v1*)((uint8_t*)fixture->registry_mapping + offset);
  offset += sizeof(*view_control);
  header->identities_offset = offset;
  identity = (mf_virtual_device_identity_v1*)((uint8_t*)fixture->registry_mapping + offset);
  offset += (uint64_t)MF_TEST_DEVICE_COUNT * sizeof(*identity);
  header->device_admission_offset = offset;
  device_admission =
      (mf_device_admission_control_v1*)((uint8_t*)fixture->registry_mapping + offset);
  offset += (uint64_t)MF_TEST_DEVICE_COUNT * sizeof(*device_admission);
  header->lifecycle_fences_offset = offset;
  fence = (mf_virtual_device_lifecycle_fence_v1*)((uint8_t*)fixture->registry_mapping + offset);
  offset += (uint64_t)MF_TEST_DEVICE_COUNT * sizeof(*fence);
  header->telemetry_control_offset = offset;
  telemetry_control = (mf_telemetry_control_v1*)((uint8_t*)fixture->registry_mapping + offset);
  offset += sizeof(*telemetry_control);
  header->telemetry_bank0_offset = offset;
  bank0 = (mf_virtual_device_telemetry_v1*)((uint8_t*)fixture->registry_mapping + offset);
  offset += (uint64_t)MF_TEST_DEVICE_COUNT * sizeof(*bank0);
  header->telemetry_bank1_offset = offset;
  bank1 = (mf_virtual_device_telemetry_v1*)((uint8_t*)fixture->registry_mapping + offset);

  view_admission->registry_view_id = fixture->view_id;
  view_admission->state_generation = mf_view_admission_pack_v1(UINT64_C(1), MF_VIEW_ADMISSION_OPEN);
  view_control->registry_view_id = fixture->view_id;
  view_control->process_view_revision = UINT64_C(1);
  view_control->gate_state = MF_VIEW_GATE_OPEN;
  telemetry_control->snapshot_sequence = UINT64_C(1);
  telemetry_control->active_bank_state =
      mf_telemetry_bank_state_pack_v1(UINT32_C(0), MF_TELEMETRY_STATE_READY);
  telemetry_control->row_count = MF_TEST_DEVICE_COUNT;
  for (index = UINT32_C(0); index < MF_TEST_DEVICE_COUNT; ++index) {
    uint32_t uuid_index = UINT32_C(0);
    identity[index].identity_record_id = (uint64_t)index + UINT64_C(1);
    for (uuid_index = UINT32_C(0); uuid_index < UINT32_C(16); ++uuid_index) {
      identity[index].gpu_uuid[uuid_index] =
          (uint8_t)(index * UINT32_C(16) + uuid_index + UINT32_C(1));
    }
    (void)snprintf((char*)identity[index].display_name, sizeof(identity[index].display_name),
                   "MetaFlux CUDA Test %u", index);
    identity[index].committed_generation = UINT64_C(1);
    identity[index].virtual_compute_capability = UINT32_C(80);
    identity[index].pci_domain = UINT32_C(0);
    identity[index].pci_bus = UINT32_C(3) + index;
    identity[index].pci_device = UINT32_C(4);
    identity[index].pci_function = UINT32_C(0);
    device_admission[index].identity_record_id = (uint64_t)index + UINT64_C(1);
    device_admission[index].state_generation_tag =
        mf_device_admission_pack_v1(UINT32_C(1), MF_DEVICE_ADMISSION_OPEN, UINT32_C(1));
    fence[index].identity_record_id = (uint64_t)index + UINT64_C(1);
    fence[index].lifecycle_sequence = UINT64_C(1);
    fence[index].epoch = UINT64_C(1);
    fence[index].effective_quota_bytes = UINT64_C(1073741824);
    fence[index].device_state = MF_DEVICE_STATE_ONLINE;
    bank0[index].identity_record_id = (uint64_t)index + UINT64_C(1);
    bank0[index].observed_lifecycle_sequence = UINT64_C(1);
    bank0[index].memory_capacity_bytes = UINT64_C(1073741824);
    bank0[index].sample_time_ns = UINT64_C(100000000);
    bank1[index] = bank0[index];
  }
  return offset + ((uint64_t)MF_TEST_DEVICE_COUNT * sizeof(*bank1)) == fixture->registry_size ? 0
                                                                                              : -1;
}

static void mf_test_registry_set_process_view_revision(mf_cuda_fixture* fixture,
                                                        uint64_t revision) {
  mf_shared_registry_header_v1* header = (mf_shared_registry_header_v1*)fixture->registry_mapping;
  mf_registry_view_control_v1* view_control =
      (mf_registry_view_control_v1*)((uint8_t*)fixture->registry_mapping +
                                     header->view_control_offset);
  header->process_view_revision = revision;
  view_control->process_view_revision = revision;
}

static mf_shared_status_v1 mf_test_launch(mf_cuda_fixture* fixture,
                                          const mf_ring_descriptor_v1* command) {
  mf_test_object* module = (mf_test_object*)0;
  mf_test_object* argument_block = (mf_test_object*)0;
  mf_test_object* destination = (mf_test_object*)0;
  mf_test_object* left = (mf_test_object*)0;
  mf_test_object* right = (mf_test_object*)0;
  mf_test_add_argument_block arguments;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  uint64_t byte_count = 0;
  uint64_t logical_x_threads = 0;
  uint64_t logical_y_threads = 0;
  uint64_t logical_threads = 0;
  uint64_t index = 0;
  status = mf_test_resolve(fixture, command->target_id, command->arguments[0],
                           MF_TEST_OBJECT_MODULE, &module);
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  if (command->arguments[1] != MF_TEST_ADD_KERNEL_ID) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  status = mf_test_resolve(fixture, command->arguments[2], command->arguments[3],
                           MF_TEST_OBJECT_ARGUMENT_BLOCK, &argument_block);
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  if (argument_block->byte_count != sizeof(arguments)) {
    const mf_argument_block_header_v1* header =
        (const mf_argument_block_header_v1*)argument_block->bytes;
    if (header->entry_count <= UINT32_C(4)) {
      return MF_SHARED_MALFORMED;
    }
    /* Profile materialization tests use the larger normalized matmul block;
       the fixture only needs to acknowledge its successful daemon launch. */
    return MF_SHARED_SUCCESS;
  }
  (void)module;
  (void)memcpy(&arguments, argument_block->bytes, sizeof(arguments));
  status = mf_client_argument_block_validate_v1((const uint8_t*)&arguments, sizeof(arguments));
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  if (arguments.entries[2].kind != MF_ARGUMENT_KIND_BUFFER) {
    /* 2-buffer + 2-scalar profile kernels (e.g. general-cast-f32-to-16b). */
    return MF_SHARED_SUCCESS;
  }
  if ((arguments.header.flags & MF_ARGUMENT_BLOCK_FLAG_LAUNCH_DIMENSIONS_XY_V1) == UINT32_C(0) ||
      arguments.entries[3].value > UINT64_MAX / sizeof(uint32_t) ||
      arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(0) ||
      arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_Y_INDEX_V1] == UINT64_C(0) ||
      arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(0) ||
      arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_Y_INDEX_V1] == UINT64_C(0) ||
      arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] >
          UINT64_MAX / arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] ||
      arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_Y_INDEX_V1] >
          UINT64_MAX / arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_Y_INDEX_V1]) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  byte_count = arguments.entries[3].value * sizeof(uint32_t);
  logical_x_threads = arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] *
                      arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1];
  logical_y_threads = arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_Y_INDEX_V1] *
                      arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_Y_INDEX_V1];
  if (logical_x_threads > UINT64_MAX / logical_y_threads) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  logical_threads = logical_x_threads * logical_y_threads;
  if (mf_test_resolve(fixture, arguments.entries[0].object_id,
                      arguments.entries[0].object_generation, MF_TEST_OBJECT_DEVICE_MEMORY,
                      &destination) != MF_SHARED_SUCCESS ||
      mf_test_resolve(fixture, arguments.entries[1].object_id,
                      arguments.entries[1].object_generation, MF_TEST_OBJECT_DEVICE_MEMORY,
                      &left) != MF_SHARED_SUCCESS ||
      mf_test_resolve(fixture, arguments.entries[2].object_id,
                      arguments.entries[2].object_generation, MF_TEST_OBJECT_DEVICE_MEMORY,
                      &right) != MF_SHARED_SUCCESS) {
    return MF_SHARED_STALE_HANDLE;
  }
  if (arguments.entries[0].value > destination->byte_count ||
      arguments.entries[1].value > left->byte_count ||
      arguments.entries[2].value > right->byte_count ||
      byte_count > destination->byte_count - arguments.entries[0].value ||
      byte_count > left->byte_count - arguments.entries[1].value ||
      byte_count > right->byte_count - arguments.entries[2].value) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  for (index = 0; index < arguments.entries[3].value && index < logical_threads; ++index) {
    uint32_t left_value = 0;
    uint32_t right_value = 0;
    uint32_t sum = 0;
    const size_t offset = (size_t)(index * sizeof(uint32_t));
    (void)memcpy(&left_value, left->bytes + arguments.entries[1].value + offset,
                 sizeof(left_value));
    (void)memcpy(&right_value, right->bytes + arguments.entries[2].value + offset,
                 sizeof(right_value));
    sum = left_value + right_value;
    (void)memcpy(destination->bytes + arguments.entries[0].value + offset, &sum, sizeof(sum));
  }
  return MF_SHARED_SUCCESS;
}

static mf_shared_status_v1 mf_test_process_command(mf_cuda_fixture* fixture,
                                                   const mf_ring_descriptor_v1* command,
                                                   uint64_t* result_id, uint64_t* result_generation,
                                                   uint64_t* timeline) {
  mf_test_object* object = (mf_test_object*)0;
  mf_test_object* source = (mf_test_object*)0;
  mf_test_object* destination = (mf_test_object*)0;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  *result_id = command->target_id;
  *result_generation = UINT64_C(1);
  *timeline = UINT64_C(0);
  switch (command->opcode) {
  case MF_RING_OPCODE_MEMORY_ALLOC:
    if (command->target_id != MF_TEST_CONTEXT_ID || command->arguments[0] == UINT64_C(0) ||
        command->arguments[1] == UINT64_C(0)) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    return mf_test_add_object(fixture, MF_TEST_OBJECT_DEVICE_MEMORY, (const uint8_t*)0,
                              command->arguments[0], UINT64_C(0), UINT64_C(0), result_id,
                              result_generation);
  case MF_RING_OPCODE_MEMORY_FREE:
    *result_generation = command->arguments[0];
    return mf_test_release(fixture, command->target_id, command->arguments[0],
                           MF_TEST_OBJECT_DEVICE_MEMORY);
  case MF_RING_OPCODE_MODULE_LOAD:
    status = mf_test_resolve(fixture, command->target_id, command->arguments[0],
                             MF_TEST_OBJECT_ARTIFACT, &object);
    if (status != MF_SHARED_SUCCESS) {
      return status;
    }
    if (atomic_exchange_explicit(&fixture->fail_next_module_load, UINT32_C(0),
                                 memory_order_acq_rel) != UINT32_C(0)) {
      *result_id = UINT64_C(0);
      *result_generation = UINT64_C(0);
      return MF_SHARED_SYSTEM_ERROR;
    }
    return mf_test_add_object(fixture, MF_TEST_OBJECT_MODULE, (const uint8_t*)0, UINT64_C(0),
                              object->id, object->generation, result_id, result_generation);
  case MF_RING_OPCODE_MODULE_UNLOAD:
    *result_generation = command->arguments[0];
    return mf_test_release(fixture, command->target_id, command->arguments[0],
                           MF_TEST_OBJECT_MODULE);
  case MF_RING_OPCODE_COPY: {
    mf_test_add_argument_block copy_arguments;
    uint64_t destination_offset = UINT64_C(0);
    uint64_t source_offset = UINT64_C(0);
    uint64_t byte_count = UINT64_C(0);
    *result_generation = command->arguments[0];
    if (command->flags == MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1 ||
        command->flags == MF_RING_COPY_FLAG_DIRECT_HOST_DESTINATION_V1) {
      mf_test_object* dev_obj = (mf_test_object*)0;
      const int host_is_src = (command->flags == MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1);
      if (mf_test_resolve(fixture, command->target_id, command->arguments[0],
                          MF_TEST_OBJECT_DEVICE_MEMORY, &dev_obj) != MF_SHARED_SUCCESS) {
        return MF_SHARED_STALE_HANDLE;
      }
      const uint64_t dev_off = command->arguments[2];
      byte_count = command->arguments[3];
      if (byte_count == UINT64_C(0) || dev_off > dev_obj->byte_count ||
          byte_count > dev_obj->byte_count - dev_off || command->arguments[1] == UINT64_C(0)) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      if (host_is_src != 0) {
        (void)memcpy(dev_obj->bytes + (size_t)dev_off,
                     (const void*)(uintptr_t)command->arguments[1], (size_t)byte_count);
      } else {
        (void)memcpy((void*)(uintptr_t)command->arguments[1], dev_obj->bytes + (size_t)dev_off,
                     (size_t)byte_count);
      }
      return MF_SHARED_SUCCESS;
    }
    if (command->flags == MF_RING_COPY_FLAG_REGION_ARGUMENT_BLOCK_V1) {
      if (command->arguments[1] != UINT64_C(0) || command->arguments[2] != UINT64_C(0) ||
          command->arguments[3] != UINT64_C(0) ||
          mf_test_resolve(fixture, command->target_id, command->arguments[0],
                          MF_TEST_OBJECT_ARGUMENT_BLOCK, &object) != MF_SHARED_SUCCESS ||
          object->byte_count != (uint64_t)MF_CUDA_PROVIDER_TEST_COPY_ARGUMENT_SIZE) {
        return MF_SHARED_MALFORMED;
      }
      (void)memset(&copy_arguments, 0, sizeof(copy_arguments));
      (void)memcpy(&copy_arguments, object->bytes, MF_CUDA_PROVIDER_TEST_COPY_ARGUMENT_SIZE);
      if (mf_client_copy_region_argument_block_validate_v1(
              (const uint8_t*)&copy_arguments, MF_CUDA_PROVIDER_TEST_COPY_ARGUMENT_SIZE) !=
          MF_SHARED_SUCCESS) {
        return MF_SHARED_MALFORMED;
      }
      if (mf_test_resolve_memory(
              fixture, copy_arguments.entries[MF_COPY_REGION_DESTINATION_INDEX_V1].object_id,
              copy_arguments.entries[MF_COPY_REGION_DESTINATION_INDEX_V1].object_generation,
              &destination) != MF_SHARED_SUCCESS ||
          mf_test_resolve_memory(
              fixture, copy_arguments.entries[MF_COPY_REGION_SOURCE_INDEX_V1].object_id,
              copy_arguments.entries[MF_COPY_REGION_SOURCE_INDEX_V1].object_generation,
              &source) != MF_SHARED_SUCCESS) {
        return MF_SHARED_STALE_HANDLE;
      }
      destination_offset = copy_arguments.entries[MF_COPY_REGION_DESTINATION_INDEX_V1].value;
      source_offset = copy_arguments.entries[MF_COPY_REGION_SOURCE_INDEX_V1].value;
      byte_count = copy_arguments.entries[MF_COPY_REGION_BYTE_COUNT_INDEX_V1].value;
    } else if (command->flags == UINT32_C(0)) {
      if (mf_test_resolve_memory(fixture, command->target_id, command->arguments[0],
                                 &destination) != MF_SHARED_SUCCESS ||
          mf_test_resolve_memory(fixture, command->arguments[1], command->arguments[2], &source) !=
              MF_SHARED_SUCCESS) {
        return MF_SHARED_STALE_HANDLE;
      }
      byte_count = command->arguments[3];
    } else {
      return MF_SHARED_MALFORMED;
    }
    if (destination == (mf_test_object*)0 || source == (mf_test_object*)0) {
      return MF_SHARED_STALE_HANDLE;
    }
    if (byte_count == UINT64_C(0) || destination_offset > destination->byte_count ||
        source_offset > source->byte_count ||
        byte_count > destination->byte_count - destination_offset ||
        byte_count > source->byte_count - source_offset) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    (void)memmove(destination->bytes + (size_t)destination_offset,
                  source->bytes + (size_t)source_offset, (size_t)byte_count);
    return MF_SHARED_SUCCESS;
  }
  case MF_RING_OPCODE_LAUNCH:
    *result_generation = command->arguments[0];
    return mf_test_launch(fixture, command);
  case MF_RING_OPCODE_EVENT_RECORD:
    *result_generation = command->arguments[0];
    if (command->target_id != MF_TEST_EVENT_ID ||
        command->arguments[0] != MF_TEST_EVENT_GENERATION || command->arguments[1] == UINT64_C(0)) {
      return MF_SHARED_STALE_HANDLE;
    }
    fixture->event_timeline = command->arguments[1];
    *timeline = fixture->event_timeline;
    return MF_SHARED_SUCCESS;
  case MF_RING_OPCODE_EVENT_WAIT:
    *result_generation = command->arguments[0];
    if (command->target_id != MF_TEST_EVENT_ID ||
        command->arguments[0] != MF_TEST_EVENT_GENERATION) {
      return MF_SHARED_STALE_HANDLE;
    }
    if (fixture->event_timeline < command->arguments[1]) {
      return MF_SHARED_WOULD_BLOCK;
    }
    *timeline = fixture->event_timeline;
    return MF_SHARED_SUCCESS;
  case MF_RING_OPCODE_QUEUE_SYNCHRONIZE:
    if (command->target_id != MF_TEST_SUBMISSION_QUEUE_ID) {
      return MF_SHARED_STALE_HANDLE;
    }
    *result_generation = MF_TEST_QUEUE_GENERATION;
    return MF_SHARED_SUCCESS;
  default:
    return MF_SHARED_NOT_SUPPORTED;
  }
}

static void* mf_test_worker(void* context) {
  mf_cuda_fixture* fixture = (mf_cuda_fixture*)context;
  while (atomic_load_explicit(&fixture->stop, memory_order_acquire) == UINT32_C(0)) {
    mf_ring_descriptor_v1 command;
    mf_ring_descriptor_v1 completion;
    mf_shared_status_v1 status = mf_client_ring_try_consume_v1(&fixture->submission, &command);
    uint64_t result_id = UINT64_C(0);
    uint64_t result_generation = UINT64_C(0);
    uint64_t timeline = UINT64_C(0);
    if (status == MF_SHARED_WOULD_BLOCK) {
      (void)mf_client_ring_wait_readable_v1(&fixture->submission, UINT64_C(10000000));
      continue;
    }
    if (status != MF_SHARED_SUCCESS) {
      continue;
    }
    (void)pthread_mutex_lock(&fixture->object_mutex);
    status = mf_test_process_command(fixture, &command, &result_id, &result_generation, &timeline);
    (void)pthread_mutex_unlock(&fixture->object_mutex);
    atomic_fetch_add_explicit(&fixture->command_processed, UINT32_C(1), memory_order_release);
    while (atomic_load_explicit(&fixture->pause_completions, memory_order_acquire) != UINT32_C(0) &&
           atomic_load_explicit(&fixture->stop, memory_order_acquire) == UINT32_C(0)) {
      (void)sched_yield();
    }
    {
      const uint32_t injected =
          atomic_exchange_explicit(&fixture->injected_status, UINT32_MAX, memory_order_acq_rel);
      if (injected != UINT32_MAX) {
        status = (mf_shared_status_v1)injected;
      } else {
        const uint32_t persistent =
            atomic_load_explicit(&fixture->persistent_status, memory_order_acquire);
        if (persistent != UINT32_MAX) {
          status = (mf_shared_status_v1)persistent;
        }
      }
    }
    (void)memset(&completion, 0, sizeof(completion));
    completion.opcode = MF_RING_OPCODE_COMPLETION;
    completion.flags = command.flags;
    completion.request_id = command.request_id;
    if (atomic_exchange_explicit(&fixture->mismatch_next_request, UINT32_C(0),
                                 memory_order_acq_rel) != UINT32_C(0)) {
      completion.request_id += UINT64_C(1);
    }
    completion.target_id = result_id;
    completion.arguments[0] = (uint64_t)(uint32_t)status;
    completion.arguments[1] = result_generation;
    completion.arguments[2] = timeline;
    for (;;) {
      const mf_shared_status_v1 submit_status =
          mf_client_ring_try_submit_v1(&fixture->completion, &completion);
      if (submit_status == MF_SHARED_SUCCESS) {
        break;
      }
      if (submit_status != MF_SHARED_WOULD_BLOCK) {
        break;
      }
      (void)mf_client_ring_wait_writable_v1(&fixture->completion, UINT64_C(10000000));
    }
  }
  return (void*)0;
}

static int mf_test_fixture_create(mf_cuda_fixture* fixture) {
  (void)memset(fixture, 0, sizeof(*fixture));
  fixture->registry_fd = -1;
  fixture->submission.owned_fd = -1;
  fixture->completion.owned_fd = -1;
  fixture->view_id.daemon_incarnation = UINT64_C(31);
  fixture->view_id.view_serial = UINT64_C(37);
  fixture->next_object_id = UINT64_C(100);
  if (pthread_mutex_init(&fixture->object_mutex, (const pthread_mutexattr_t*)0) != 0) {
    return -1;
  }
  fixture->object_mutex_initialized = UINT32_C(1);
  atomic_init(&fixture->stop, UINT32_C(0));
  atomic_init(&fixture->pause_completions, UINT32_C(0));
  atomic_init(&fixture->command_processed, UINT32_C(0));
  atomic_init(&fixture->injected_status, UINT32_MAX);
  atomic_init(&fixture->persistent_status, UINT32_MAX);
  atomic_init(&fixture->mismatch_next_request, UINT32_C(0));
  atomic_init(&fixture->fail_next_kernel_request_register, UINT32_C(0));
  atomic_init(&fixture->fail_next_module_load, UINT32_C(0));
  atomic_init(&fixture->argument_register_calls, UINT32_C(0));
  atomic_init(&fixture->argument_release_calls, UINT32_C(0));
  atomic_init(&fixture->live_contexts, UINT32_C(0));
  atomic_init(&fixture->context_acquire_calls, UINT32_C(0));
  atomic_init(&fixture->context_release_calls, UINT32_C(0));
  atomic_init(&fixture->reenter_control_once, UINT32_C(0));
  atomic_init(&fixture->reenter_control_result, (uint32_t)CUDA_ERROR_UNKNOWN);
  atomic_init(&fixture->reenter_read_once, UINT32_C(0));
  atomic_init(&fixture->reenter_read_result, (uint32_t)CUDA_ERROR_UNKNOWN);
  if (mf_test_registry_create(fixture) != 0 ||
      mf_client_ring_create_v1(UINT32_C(256), fixture->view_id, MF_TEST_SUBMISSION_QUEUE_ID,
                               MF_TEST_QUEUE_GENERATION,
                               &fixture->submission) != MF_SHARED_SUCCESS ||
      mf_client_ring_create_v1(UINT32_C(256), fixture->view_id, MF_TEST_COMPLETION_QUEUE_ID,
                               MF_TEST_QUEUE_GENERATION,
                               &fixture->completion) != MF_SHARED_SUCCESS ||
      pthread_create(&fixture->worker, (const pthread_attr_t*)0, mf_test_worker, fixture) != 0) {
    return -1;
  }
  fixture->worker_started = UINT32_C(1);
  return 0;
}

static void mf_test_fixture_destroy(mf_cuda_fixture* fixture) {
  uint32_t index = 0;
  atomic_store_explicit(&fixture->stop, UINT32_C(1), memory_order_release);
  if (fixture->worker_started != UINT32_C(0)) {
    (void)pthread_join(fixture->worker, (void**)0);
  }
  for (index = 0; index < MF_TEST_OBJECT_CAPACITY; ++index) {
    free(fixture->objects[index].bytes);
  }
  mf_client_ring_close_v1(&fixture->completion);
  mf_client_ring_close_v1(&fixture->submission);
  if (fixture->registry_mapping != (void*)0) {
    (void)munmap(fixture->registry_mapping, (size_t)fixture->registry_size);
  }
  if (fixture->registry_fd >= 0) {
    (void)close(fixture->registry_fd);
  }
  if (fixture->object_mutex_initialized != UINT32_C(0)) {
    (void)pthread_mutex_destroy(&fixture->object_mutex);
    fixture->object_mutex_initialized = UINT32_C(0);
  }
}

#define MF_TEST_REQUIRE(condition, error_code)                                                     \
  do {                                                                                             \
    if (!(condition)) {                                                                            \
      (void)fprintf(stderr, "cuda-provider-test: requirement %d failed at line %d: %s\n",          \
                    (error_code), __LINE__, #condition);                                           \
      result = (error_code);                                                                       \
      goto cleanup;                                                                                \
    }                                                                                              \
  } while (0)

static int mf_cuda_run_direct_registration_tests(mf_cuda_provider_test_transport_v1* transport) {
  static const struct {
    uint32_t local_unavailable;
    mf_shared_status_v1 transport_status;
    uint32_t control_status;
  } fallback_cases[] = {
      {UINT32_C(1), MF_SHARED_SUCCESS, MF_CLIENT_CONTROL_INTERNAL_ERROR},
      {UINT32_C(0), MF_SHARED_SUCCESS, MF_CLIENT_CONTROL_UNSUPPORTED},
      {UINT32_C(0), MF_SHARED_SUCCESS, MF_CLIENT_CONTROL_INVALID_ARGUMENT},
  };
  static const struct {
    mf_shared_status_v1 transport_status;
    uint32_t control_status;
    CUresult expected;
  } fatal_cases[] = {
      {MF_SHARED_MALFORMED, MF_CLIENT_CONTROL_INTERNAL_ERROR, CUDA_ERROR_INVALID_VALUE},
      {MF_SHARED_STALE_HANDLE, MF_CLIENT_CONTROL_INTERNAL_ERROR, CUDA_ERROR_INVALID_HANDLE},
      {MF_SHARED_SYSTEM_ERROR, MF_CLIENT_CONTROL_INTERNAL_ERROR, CUDA_ERROR_SYSTEM_NOT_READY},
      {MF_SHARED_SUCCESS, MF_CLIENT_CONTROL_STALE_GENERATION, CUDA_ERROR_INVALID_HANDLE},
      {MF_SHARED_SUCCESS, MF_CLIENT_CONTROL_INTERNAL_ERROR, CUDA_ERROR_UNKNOWN},
  };
  const uint32_t input[] = {UINT32_C(11), UINT32_C(23), UINT32_C(47), UINT32_C(89)};
  uint32_t output[sizeof(input) / sizeof(input[0])];
  size_t index = 0;
  int result = 0;

  if (setenv("METAFLUX_MODE", "managed", 1) != 0 ||
      mf_cuda_provider_test_set_direct_registration_v1(UINT32_C(2), MF_SHARED_SUCCESS,
                                                       MF_CLIENT_CONTROL_OK) != -1) {
    return 1;
  }
  for (index = 0; index < sizeof(fallback_cases) / sizeof(fallback_cases[0]); ++index) {
    CUcontext context = (CUcontext)0;
    CUdeviceptr memory = (CUdeviceptr)0;
    CUdevice device = 0;
    mf_cuda_provider_test_reset_v1();
    transport->negotiated_capabilities = MF_CLIENT_CAP_DIRECT_HOST_COPY_V1;
    (void)memset(output, 0, sizeof(output));
    if (mf_cuda_provider_test_install_transport_v1(transport) != 0 ||
        mf_cuda_provider_test_set_direct_registration_v1(
            fallback_cases[index].local_unavailable, fallback_cases[index].transport_status,
            fallback_cases[index].control_status) != 0 ||
        cuInit(UINT32_C(0)) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuCtxCreate_v2(&context, UINT32_C(0), device) != CUDA_SUCCESS ||
        cuMemAlloc_v2(&memory, sizeof(input)) != CUDA_SUCCESS ||
        cuMemcpyHtoD_v2(memory, input, sizeof(input)) != CUDA_SUCCESS ||
        cuMemcpyDtoH_v2(output, memory, sizeof(output)) != CUDA_SUCCESS ||
        memcmp(input, output, sizeof(input)) != 0 || cuMemFree_v2(memory) != CUDA_SUCCESS ||
        cuCtxDestroy_v2(context) != CUDA_SUCCESS) {
      result = 10 + (int)index;
      break;
    }
  }
  for (index = 0; result == 0 && index < sizeof(fatal_cases) / sizeof(fatal_cases[0]); ++index) {
    mf_cuda_provider_test_reset_v1();
    transport->negotiated_capabilities = MF_CLIENT_CAP_DIRECT_HOST_COPY_V1;
    if (mf_cuda_provider_test_install_transport_v1(transport) != 0 ||
        mf_cuda_provider_test_set_direct_registration_v1(UINT32_C(0),
                                                         fatal_cases[index].transport_status,
                                                         fatal_cases[index].control_status) != 0 ||
        cuInit(UINT32_C(0)) != fatal_cases[index].expected ||
        mf_cuda_provider_test_managed_is_pristine_v1() != UINT32_C(1)) {
      result = 20 + (int)index;
      break;
    }
  }
  mf_cuda_provider_test_reset_v1();
  transport->negotiated_capabilities = UINT64_C(0);
  (void)unsetenv("METAFLUX_MODE");
  if (result != 0) {
    (void)fprintf(stderr, "direct-registration scenario %d failed\n", result);
  }
  return result;
}

static void mf_test_user_object_destroy(void* user_data) {
  uint32_t* counter = (uint32_t*)user_data;
  if (counter != (uint32_t*)0) {
    *counter += UINT32_C(1);
  }
}

static void mf_test_build_jiterator_cubin(uint8_t out_buf[512], uint32_t stg_w, int add_f2f,
                                          int add_dfp, int param2_trivial) {
  static const char shstr[] = "\0.shstrtab\0.text.jit\0.nv.info.jit\0";
  const uint64_t shoff = UINT64_C(256);
  const uint16_t shent = UINT16_C(64);
  const uint16_t shnum = UINT16_C(4);
  const uint16_t shstrndx = UINT16_C(1);
  const uint64_t shstr_off = UINT64_C(64);
  const uint64_t shstr_sz = (uint64_t)(sizeof(shstr) - 1U);
  const uint64_t text_off = UINT64_C(128);
  const uint64_t text_sz = UINT64_C(48);
  const uint64_t nv_off = UINT64_C(192);
  const uint64_t nv_sz = UINT64_C(16);
  (void)memset(out_buf, 0, (size_t)512);
  out_buf[0] = UINT8_C(0x7f);
  out_buf[1] = (uint8_t)'E';
  out_buf[2] = (uint8_t)'L';
  out_buf[3] = (uint8_t)'F';
  out_buf[4] = UINT8_C(2); /* ELF64 */
  out_buf[5] = UINT8_C(1); /* LSB */
  (void)memcpy(out_buf + 0x28U, &shoff, sizeof(shoff));
  (void)memcpy(out_buf + 0x3aU, &shent, sizeof(shent));
  (void)memcpy(out_buf + 0x3cU, &shnum, sizeof(shnum));
  (void)memcpy(out_buf + 0x3eU, &shstrndx, sizeof(shstrndx));
  (void)memcpy(out_buf + (size_t)shstr_off, shstr, (size_t)shstr_sz);
  /* .text.jit: up to 3 x 16-byte sm_70 SASS instructions */
  {
    const uint64_t lo0 = UINT64_C(0x386);
    const uint64_t hi0 = ((uint64_t)(stg_w & UINT32_C(0xf))) << 8U;
    const uint64_t lo1 = add_f2f != 0 ? UINT64_C(0x304) : UINT64_C(0x918);
    const uint64_t hi1 = UINT64_C(0);
    const uint64_t lo2 = add_dfp != 0 ? UINT64_C(0x229) : UINT64_C(0x918);
    const uint64_t hi2 = UINT64_C(0);
    (void)memcpy(out_buf + (size_t)text_off + 0U, &lo0, 8U);
    (void)memcpy(out_buf + (size_t)text_off + 8U, &hi0, 8U);
    (void)memcpy(out_buf + (size_t)text_off + 16U, &lo1, 8U);
    (void)memcpy(out_buf + (size_t)text_off + 24U, &hi1, 8U);
    (void)memcpy(out_buf + (size_t)text_off + 32U, &lo2, 8U);
    (void)memcpy(out_buf + (size_t)text_off + 40U, &hi2, 8U);
  }
  /* .nv.info.jit: EIATTR_KPARAM_INFO (fmt=0x04, attr=0x17, plen=12, ord=2, size_hi) */
  {
    const uint16_t plen = UINT16_C(12);
    const uint16_t ord = UINT16_C(2);
    const uint32_t size_hi = (param2_trivial != 0 ? UINT32_C(4) : UINT32_C(404)) << 18U;
    out_buf[nv_off + 0U] = UINT8_C(0x04);
    out_buf[nv_off + 1U] = UINT8_C(0x17);
    (void)memcpy(out_buf + (size_t)nv_off + 2U, &plen, 2U);
    (void)memcpy(out_buf + (size_t)nv_off + 8U, &ord, 2U);
    (void)memcpy(out_buf + (size_t)nv_off + 12U, &size_hi, 4U);
  }
  /* Section 1: .shstrtab (name offset 1, type 3) */
  {
    const uint32_t nm = UINT32_C(1);
    const uint32_t tp = UINT32_C(3);
    uint8_t* sh = out_buf + (size_t)shoff + (size_t)1 * (size_t)64;
    (void)memcpy(sh + 0U, &nm, 4U);
    (void)memcpy(sh + 4U, &tp, 4U);
    (void)memcpy(sh + 24U, &shstr_off, 8U);
    (void)memcpy(sh + 32U, &shstr_sz, 8U);
  }
  /* Section 2: .text.jit (name offset 11, type 1) */
  {
    const uint32_t nm = UINT32_C(11);
    const uint32_t tp = UINT32_C(1);
    uint8_t* sh = out_buf + (size_t)shoff + (size_t)2 * (size_t)64;
    (void)memcpy(sh + 0U, &nm, 4U);
    (void)memcpy(sh + 4U, &tp, 4U);
    (void)memcpy(sh + 24U, &text_off, 8U);
    (void)memcpy(sh + 32U, &text_sz, 8U);
  }
  /* Section 3: .nv.info.jit (name offset 21, type 1) */
  {
    const uint32_t nm = UINT32_C(21);
    const uint32_t tp = UINT32_C(1);
    uint8_t* sh = out_buf + (size_t)shoff + (size_t)3 * (size_t)64;
    (void)memcpy(sh + 0U, &nm, 4U);
    (void)memcpy(sh + 4U, &tp, 4U);
    (void)memcpy(sh + 24U, &nv_off, 8U);
    (void)memcpy(sh + 32U, &nv_sz, 8U);
  }
}

int main(void) {
  static const char ptx[] = ".version 9.0\n.target sm_70\n.visible .entry add_u32() { ret; }\n";
  const uint32_t left_values[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const uint32_t right_values[] = {8, 7, 6, 5, 4, 3, 2, 1};
  const uint32_t zero_values[8] = {0};
  const uint8_t interior_bytes[] = {0xa1U, 0xb2U, 0xc3U, 0xd4U, 0xe5U, 0xf6U, 0x17U};
  uint32_t asynchronous_source[8];
  uint32_t output_values[8] = {0};
  uint32_t copied_values[8] = {0};
  uint8_t interior_readback[sizeof(interior_bytes)] = {0};
  uint8_t interior_full_readback[sizeof(output_values)] = {0};
  unsigned int element_count = UINT32_C(8);
  unsigned int interior_element_count = UINT32_C(7);
  mf_cuda_fixture fixture;
  mf_cuda_release_thread_args release_args;
  mf_cuda_ptds_thread_args ptds_args;
  mf_cuda_provider_test_transport_v1 transport;
  pthread_t release_thread;
  pthread_t ptds_thread;
  CUctxCreateParams create_parameters;
  CUdevice device = -1;
  CUdevice current_device = -1;
  CUdevice reordered_device = -1;
  CUcontext context = (CUcontext)0;
  CUcontext malformed_context = (CUcontext)0;
  CUcontext primary_context = (CUcontext)0;
  CUcontext retained_primary_context = (CUcontext)0;
  CUcontext overflow_primary_context = (CUcontext)0;
  CUcontext foreign_context = (CUcontext)0;
  CUcontext transient_context = (CUcontext)0;
  CUcontext version_four_context = (CUcontext)0;
  CUcontext popped_context = (CUcontext)0;
  CUmodule module = (CUmodule)0;
  CUmodule collision_module = (CUmodule)0;
  CUmodule reused_module = (CUmodule)0;
  CUmodule stale_module = (CUmodule)0;
  CUfunction function = (CUfunction)0;
  CUfunction collision_function = (CUfunction)0;
  CUfunction invalid_function = (CUfunction)0;
  CUfunction missing_function = (CUfunction)0;
  CUfunction repeated_function = (CUfunction)0;
  CUfunction reused_function = (CUfunction)0;
  CUfunction stale_function = (CUfunction)0;
  CUstream stream = (CUstream)0;
  CUstream transient_stream = (CUstream)0;
  CUevent event = (CUevent)0;
  CUevent ptds_event = (CUevent)0;
  CUevent transient_event = (CUevent)0;
  CUdeviceptr device_left = (CUdeviceptr)0;
  CUdeviceptr device_right = (CUdeviceptr)0;
  CUdeviceptr device_output = (CUdeviceptr)0;
  CUdeviceptr device_copy = (CUdeviceptr)0;
  CUdeviceptr primary_memory = (CUdeviceptr)0;
  CUdeviceptr foreign_memory = (CUdeviceptr)0;
  CUdeviceptr interior_output = (CUdeviceptr)0;
  CUdeviceptr interior_left = (CUdeviceptr)0;
  CUdeviceptr interior_right = (CUdeviceptr)0;
  void* parameters[4];
  void* resolved = (void*)0;
  void* legacy_resolved = (void*)0;
  void* versioned_resolved = (void*)0;
  CUresult (*resolved_stream_query)(CUstream) = (CUresult (*)(CUstream))0;
  CUresult (*resolved_stream_synchronize)(CUstream) = (CUresult (*)(CUstream))0;
  CUresult (*resolved_event_record)(CUevent, CUstream) = (CUresult (*)(CUevent, CUstream))0;
  CUresult (*a094_unknown_slot)(void) = (CUresult (*)(void))0;
  CUresult (*c693_slot0)(uintptr_t, void*, void*, void*) =
      (CUresult (*)(uintptr_t, void*, void*, void*))0;
  void (*c693_slot1)(void*, void*) = (void (*)(void*, void*))0;
  CUresult (*c693_slot2)(void*, void*, void*) = (CUresult (*)(void*, void*, void*))0;
  CUresult (*c693_unknown_slot)(void) = (CUresult (*)(void))0;
  int c693_key_token = 0;
  int c693_val_token = 0;
  void* c693_lookup_out = (void*)0;
  CUresult (*table_unknown_slot)(void) = (CUresult (*)(void))0;
  CUdriverProcAddressQueryResult query_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  static const CUuuid a094_uuid = {{
      0xa0, 0x94, 0x79, 0x8c, 0x2e, 0x74, 0x2e, 0x74,
      0x93, 0xf2, 0x08, 0x00, 0x20, 0x0c, 0x0a, 0x66}};
  static const CUuuid table_42d8_uuid = {{
      0x42, 0xd8, 0x5a, 0x81, 0x23, 0xf6, 0xcb, 0x47,
      0x82, 0x98, 0xf6, 0xe7, 0x8a, 0x3a, 0xec, 0xdc}};
  static const CUuuid c693_uuid = {{
      0xc6, 0x93, 0x33, 0x6e, 0x11, 0x21, 0xdf, 0x11,
      0xa8, 0xc3, 0x68, 0xf3, 0x55, 0xd8, 0x95, 0x93}};
  static const CUuuid table_d408_uuid = {{
      0xd4, 0x08, 0x20, 0x55, 0xbd, 0xe6, 0x70, 0x4b,
      0x8d, 0x34, 0xba, 0x12, 0x3c, 0x66, 0xe1, 0xf2}};
  const void* a094_table = (const void*)0;
  const void* table_42d8 = (const void*)0;
  const void* c693_table = (const void*)0;
  const void* table_d408 = (const void*)0;
  CUuuid uuid;
  char name[64];
  char pci_bus_id[32];
  int count = 0;
  int driver_version = 0;
  int major = 0;
  int minor = 0;
  float elapsed_ms = 0.0F;
  int result = 0;
  uint32_t fixture_created = UINT32_C(0);
  uint32_t pending_capacity = UINT32_C(0);
  uint32_t async_index = UINT32_C(0);
  uint32_t argument_register_calls = UINT32_C(0);
  uint32_t copy_argument_register_calls = UINT32_C(0);
  uint32_t primary_acquire_calls = UINT32_C(0);
  uint32_t primary_release_calls = UINT32_C(0);
  uint32_t synchronization_thread_created = UINT32_C(0);
  uint32_t waiter_observed = UINT32_C(0);
  uint32_t synchronization_was_blocked = UINT32_C(0);
  int concurrent_device_count = -1;
  CUresult concurrent_count_result = CUDA_ERROR_UNKNOWN;
  int synchronization_join_result = -1;
  uint8_t matmul_request_payload[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U] = {0};
  uint32_t matmul_descriptor[11] = {0};
  void* matmul_parameters[14] = {0};
  uint64_t materialized_module_id = UINT64_C(0);
  uint64_t materialized_artifact_id = UINT64_C(0);

  MF_TEST_REQUIRE(setenv("METAFLUX_SOCKET", "/tmp/metaflux-provider-test-no-daemon.sock", 1) == 0 &&
                      unsetenv("CUDA_VISIBLE_DEVICES") == 0,
                  83);
  mf_cuda_provider_test_reset_v1();
  MF_TEST_REQUIRE(cuInit(UINT32_C(0)) == CUDA_ERROR_SYSTEM_NOT_READY, 1);
  MF_TEST_REQUIRE(mf_test_fixture_create(&fixture) == 0, 2);
  fixture_created = UINT32_C(1);
  MF_TEST_REQUIRE(setenv("CUDA_VISIBLE_DEVICES", "2,0,-1,1", 1) == 0, 84);
  (void)memset(&transport, 0, sizeof(transport));
  transport.registry_fd = fixture.registry_fd;
  transport.submission_fd = mf_client_ring_borrow_fd_v1(&fixture.submission);
  transport.completion_fd = mf_client_ring_borrow_fd_v1(&fixture.completion);
  transport.registry_view_id = fixture.view_id;
  transport.submission_queue_id = MF_TEST_SUBMISSION_QUEUE_ID;
  transport.submission_queue_generation = MF_TEST_QUEUE_GENERATION;
  transport.completion_queue_id = MF_TEST_COMPLETION_QUEUE_ID;
  transport.completion_queue_generation = MF_TEST_QUEUE_GENERATION;
  transport.runtime_context_id = MF_TEST_CONTEXT_ID;
  transport.runtime_event_id = MF_TEST_EVENT_ID;
  transport.runtime_event_generation = MF_TEST_EVENT_GENERATION;
  transport.runtime_add_kernel_id = MF_TEST_ADD_KERNEL_ID;
  transport.negotiated_capabilities = UINT64_C(0);
  transport.control_context = &fixture;
  transport.control = mf_test_control;
  transport.read_object = mf_test_read_object;
  MF_TEST_REQUIRE(mf_cuda_run_direct_registration_tests(&transport) == 0, 158);
  copy_argument_register_calls =
      atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed);
  MF_TEST_REQUIRE(mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
                      cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
                      mf_cuda_provider_test_process_view_revision_v1() == UINT64_C(1) &&
                      cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                      cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_left, sizeof(left_values)) == CUDA_SUCCESS,
                  156);
  MF_TEST_REQUIRE(cuMemcpyHtoD_v2(device_left, left_values, sizeof(left_values)) == CUDA_SUCCESS &&
                      cuMemcpyHtoD_v2(device_left + UINT64_C(1), interior_bytes,
                                      sizeof(interior_bytes)) == CUDA_ERROR_NOT_SUPPORTED &&
                      atomic_load_explicit(&fixture.argument_register_calls,
                                           memory_order_relaxed) == copy_argument_register_calls &&
                      cuMemFree_v2(device_left) == CUDA_SUCCESS &&
                      cuCtxDestroy_v2(context) == CUDA_SUCCESS,
                  157);
  mf_cuda_provider_test_reset_v1();
  context = (CUcontext)0;
  device_left = (CUdeviceptr)0;
  transport.negotiated_capabilities =
      MF_CLIENT_CAP_COPY_REGION_V1 | MF_CLIENT_CAP_KERNEL_REQUEST_V1;
  MF_TEST_REQUIRE(mf_cuda_provider_test_install_transport_v1(&transport) == 0, 3);
  MF_TEST_REQUIRE(cuInit(UINT32_C(0)) == CUDA_SUCCESS, 4);
  MF_TEST_REQUIRE(cuDriverGetVersion(&driver_version) == CUDA_SUCCESS && driver_version == 12060 &&
                      cuDeviceGetCount(&count) == CUDA_SUCCESS && count == 2 &&
                      cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                      cuDeviceGet(&reordered_device, 1) == CUDA_SUCCESS && reordered_device == 1 &&
                      cuDeviceGetName(name, (int)sizeof(name), device) == CUDA_SUCCESS &&
                      strcmp(name, "MetaFlux CUDA Test 2") == 0 &&
                      cuDeviceGetPCIBusId(pci_bus_id, (int)sizeof(pci_bus_id), device) ==
                          CUDA_SUCCESS &&
                      strcmp(pci_bus_id, "0000:05:04.0") == 0 &&
                      cuDeviceGetUuid_v2(&uuid, device) == CUDA_SUCCESS &&
                      cuDeviceComputeCapability(&major, &minor, device) == CUDA_SUCCESS &&
                      major == 8 && minor == 0 && setenv("CUDA_VISIBLE_DEVICES", "1", 1) == 0 &&
                      cuDeviceGetCount(&count) == CUDA_SUCCESS && count == 2,
                  5);
  mf_test_registry_set_process_view_revision(&fixture, UINT64_C(2));
  MF_TEST_REQUIRE(cuDeviceGetCount(&count) == CUDA_SUCCESS && count == 2 &&
                      mf_cuda_provider_test_process_view_revision_v1() == UINT64_C(1),
                  160);
  MF_TEST_REQUIRE(cuGetProcAddress_v2("cuLaunchKernel", &resolved, MF_CUDA_DRIVER_API_VERSION,
                                      CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                                      &query_status) == CUDA_SUCCESS &&
                      resolved != (void*)0 && query_status == CU_GET_PROC_ADDRESS_SUCCESS,
                  6);
  MF_TEST_REQUIRE(cuGetExportTable(&a094_table, &a094_uuid) == CUDA_SUCCESS &&
                      a094_table != (const void*)0 &&
                      ((const void* const*)a094_table)[2] != (const void*)0 &&
                      ((const void* const*)a094_table)[5] != (const void*)0 &&
                      ((const void* const*)a094_table)[6] != (const void*)0,
                  161);
  (void)memcpy(&a094_unknown_slot, &((const void* const*)a094_table)[1],
               sizeof(a094_unknown_slot));
  MF_TEST_REQUIRE(a094_unknown_slot != (CUresult (*)(void))0 &&
                      a094_unknown_slot() == CUDA_ERROR_NOT_SUPPORTED,
                  162);
  MF_TEST_REQUIRE(cuGetExportTable(&c693_table, &c693_uuid) == CUDA_SUCCESS &&
                      c693_table != (const void*)0,
                  163);
  (void)memcpy(&c693_slot0, &((const void* const*)c693_table)[0], sizeof(c693_slot0));
  (void)memcpy(&c693_slot1, &((const void* const*)c693_table)[1], sizeof(c693_slot1));
  (void)memcpy(&c693_slot2, &((const void* const*)c693_table)[2], sizeof(c693_slot2));
  (void)memcpy(&c693_unknown_slot, &((const void* const*)c693_table)[3],
               sizeof(c693_unknown_slot));
  MF_TEST_REQUIRE(c693_slot0 != (CUresult (*)(uintptr_t, void*, void*, void*))0 &&
                      c693_slot1 != (void (*)(void*, void*))0 &&
                      c693_slot2 != (CUresult (*)(void*, void*, void*))0 &&
                      c693_unknown_slot != (CUresult (*)(void))0 &&
                      c693_slot0((uintptr_t)0, (void*)0, (void*)0, (void*)0) == CUDA_SUCCESS &&
                      (c693_slot1((void*)0, (void*)0), 1) &&
                      c693_slot2(&c693_lookup_out, (void*)0, &c693_key_token) != CUDA_SUCCESS &&
                      c693_slot0((uintptr_t)0, &c693_key_token, &c693_val_token, (void*)0) ==
                          CUDA_SUCCESS &&
                      c693_slot2(&c693_lookup_out, (void*)0, &c693_key_token) == CUDA_SUCCESS &&
                      c693_lookup_out == &c693_val_token &&
                      (c693_slot1((void*)0, &c693_key_token), 1) &&
                      c693_slot2(&c693_lookup_out, (void*)0, &c693_key_token) != CUDA_SUCCESS &&
                      c693_unknown_slot() == CUDA_ERROR_NOT_SUPPORTED,
                  164);
  MF_TEST_REQUIRE(cuGetExportTable(&table_42d8, &table_42d8_uuid) == CUDA_SUCCESS &&
                      table_42d8 != (const void*)0 &&
                      cuGetExportTable(&table_d408, &table_d408_uuid) == CUDA_SUCCESS &&
                      table_d408 != (const void*)0,
                  165);
  (void)memcpy(&table_unknown_slot, &((const void* const*)table_42d8)[1],
               sizeof(table_unknown_slot));
  MF_TEST_REQUIRE(table_unknown_slot != (CUresult (*)(void))0 &&
                      table_unknown_slot() == CUDA_ERROR_NOT_SUPPORTED,
                  166);
  (void)memcpy(&table_unknown_slot, &((const void* const*)table_d408)[2],
               sizeof(table_unknown_slot));
  MF_TEST_REQUIRE(table_unknown_slot != (CUresult (*)(void))0 &&
                      table_unknown_slot() == CUDA_ERROR_NOT_SUPPORTED,
                  167);
  resolved = (void*)1;
  query_status = CU_GET_PROC_ADDRESS_SUCCESS;
  MF_TEST_REQUIRE(cuGetProcAddress_v2("cuMissing", &resolved, MF_CUDA_DRIVER_API_VERSION,
                                      CU_GET_PROC_ADDRESS_DEFAULT, &query_status) == CUDA_SUCCESS &&
                      resolved == (void*)0 && query_status == CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND,
                  7);
  MF_TEST_REQUIRE(cuGetProcAddress_v2("cuInit", &resolved, 999, CU_GET_PROC_ADDRESS_DEFAULT,
                                      &query_status) == CUDA_SUCCESS &&
                      query_status == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT,
                  8);
  MF_TEST_REQUIRE(
      cuGetProcAddress_v2("cuMemAlloc", &legacy_resolved, 3010, CU_GET_PROC_ADDRESS_DEFAULT,
                          &query_status) == CUDA_SUCCESS &&
          legacy_resolved != (void*)0 && query_status == CU_GET_PROC_ADDRESS_SUCCESS &&
          cuGetProcAddress_v2("cuMemAlloc", &versioned_resolved, 3020, CU_GET_PROC_ADDRESS_DEFAULT,
                              &query_status) == CUDA_SUCCESS &&
          versioned_resolved != (void*)0 && versioned_resolved != legacy_resolved &&
          cuGetProcAddress_v2("cuMemAlloc", &resolved, 13000, CU_GET_PROC_ADDRESS_DEFAULT,
                              (CUdriverProcAddressQueryResult*)0) == CUDA_SUCCESS &&
          resolved == versioned_resolved &&
          cuGetProcAddress_v2("cuInit", &resolved, MF_CUDA_DRIVER_API_VERSION,
                              CU_GET_PROC_ADDRESS_LEGACY_STREAM |
                                  CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                              &query_status) == CUDA_ERROR_INVALID_VALUE,
      81);
  MF_TEST_REQUIRE(cuGetProcAddress_v2("cuStreamQuery", &resolved, MF_CUDA_DRIVER_API_VERSION,
                                      CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                                      &query_status) == CUDA_SUCCESS &&
                      query_status == CU_GET_PROC_ADDRESS_SUCCESS,
                  132);
  (void)memcpy(&resolved_stream_query, &resolved, sizeof(resolved_stream_query));
  MF_TEST_REQUIRE(resolved_stream_query == cuStreamQuery_ptsz, 133);
  MF_TEST_REQUIRE(cuGetProcAddress_v2("cuStreamSynchronize", &resolved, MF_CUDA_DRIVER_API_VERSION,
                                      CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                                      &query_status) == CUDA_SUCCESS &&
                      query_status == CU_GET_PROC_ADDRESS_SUCCESS,
                  134);
  (void)memcpy(&resolved_stream_synchronize, &resolved, sizeof(resolved_stream_synchronize));
  MF_TEST_REQUIRE(resolved_stream_synchronize == cuStreamSynchronize_ptsz, 135);
  MF_TEST_REQUIRE(cuGetProcAddress_v2("cuEventRecord", &resolved, MF_CUDA_DRIVER_API_VERSION,
                                      CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                                      &query_status) == CUDA_SUCCESS &&
                      query_status == CU_GET_PROC_ADDRESS_SUCCESS,
                  136);
  (void)memcpy(&resolved_event_record, &resolved, sizeof(resolved_event_record));
  MF_TEST_REQUIRE(resolved_event_record == cuEventRecord_ptsz, 137);
  MF_TEST_REQUIRE(
      mf_cuda_run_context_threads(device) == 0 &&
          atomic_load_explicit(&fixture.live_contexts, memory_order_relaxed) == UINT32_C(0) &&
          atomic_load_explicit(&fixture.context_acquire_calls, memory_order_relaxed) ==
              atomic_load_explicit(&fixture.context_release_calls, memory_order_relaxed),
      82);
  (void)memset(&create_parameters, 0, sizeof(create_parameters));
  MF_TEST_REQUIRE(
      cuCtxCreate_v4(&version_four_context, (CUctxCreateParams*)0, UINT32_C(0), device) ==
              CUDA_SUCCESS &&
          cuCtxDestroy_v2(version_four_context) == CUDA_SUCCESS &&
          cuCtxCreate_v4(&version_four_context, &create_parameters, UINT32_C(0), device) ==
              CUDA_SUCCESS &&
          cuCtxDestroy_v2(version_four_context) == CUDA_SUCCESS &&
          atomic_load_explicit(&fixture.live_contexts, memory_order_relaxed) == UINT32_C(0) &&
          atomic_load_explicit(&fixture.context_acquire_calls, memory_order_relaxed) ==
              atomic_load_explicit(&fixture.context_release_calls, memory_order_relaxed),
      87);
  create_parameters.numExecAffinityParams = 1;
  MF_TEST_REQUIRE(cuCtxCreate_v4(&version_four_context, &create_parameters, UINT32_C(0), device) ==
                      CUDA_ERROR_INVALID_VALUE,
                  88);
  create_parameters.execAffinityParams = (CUexecAffinityParam*)(uintptr_t)UINT64_C(1);
  MF_TEST_REQUIRE(cuCtxCreate_v4(&version_four_context, &create_parameters, UINT32_C(0), device) ==
                          CUDA_SUCCESS &&
                      cuCtxDestroy_v2(version_four_context) == CUDA_SUCCESS &&
                      cuCtxCreate_v4(&version_four_context, (CUctxCreateParams*)0, UINT32_C(0x100),
                                     device) == CUDA_ERROR_INVALID_VALUE &&
                      atomic_load_explicit(&fixture.live_contexts, memory_order_relaxed) ==
                          UINT32_C(0) &&
                      atomic_load_explicit(&fixture.context_acquire_calls, memory_order_relaxed) ==
                          atomic_load_explicit(&fixture.context_release_calls, memory_order_relaxed),
                  89);
  primary_acquire_calls =
      atomic_load_explicit(&fixture.context_acquire_calls, memory_order_relaxed);
  primary_release_calls =
      atomic_load_explicit(&fixture.context_release_calls, memory_order_relaxed);
  MF_TEST_REQUIRE(
      cuDevicePrimaryCtxRetain(&primary_context, device) == CUDA_SUCCESS &&
          primary_context != (CUcontext)0 &&
          cuDevicePrimaryCtxRetain(&retained_primary_context, device) == CUDA_SUCCESS &&
          retained_primary_context == primary_context &&
          atomic_load_explicit(&fixture.live_contexts, memory_order_relaxed) == UINT32_C(1) &&
          atomic_load_explicit(&fixture.context_acquire_calls, memory_order_relaxed) ==
              primary_acquire_calls + UINT32_C(1) &&
          cuCtxSetCurrent(primary_context) == CUDA_SUCCESS &&
          cuMemAlloc_v2(&primary_memory, sizeof(left_values)) == CUDA_SUCCESS &&
          cuDevicePrimaryCtxReset_v2(device) == CUDA_SUCCESS &&
          atomic_load_explicit(&fixture.live_contexts, memory_order_relaxed) == UINT32_C(1) &&
          atomic_load_explicit(&fixture.context_release_calls, memory_order_relaxed) ==
              primary_release_calls &&
          cuCtxGetCurrent(&popped_context) == CUDA_SUCCESS && popped_context == primary_context &&
          cuMemFree_v2(primary_memory) == CUDA_ERROR_INVALID_VALUE &&
          mf_cuda_provider_test_set_primary_refcount_v1(device, UINT32_MAX) == 0 &&
          cuDevicePrimaryCtxRetain(&overflow_primary_context, device) == CUDA_ERROR_OUT_OF_MEMORY &&
          overflow_primary_context == (CUcontext)0 &&
          mf_cuda_provider_test_set_primary_refcount_v1(device, UINT32_C(2)) == 0 &&
          cuDevicePrimaryCtxRelease_v2(device) == CUDA_SUCCESS &&
          atomic_load_explicit(&fixture.live_contexts, memory_order_relaxed) == UINT32_C(1) &&
          atomic_load_explicit(&fixture.context_release_calls, memory_order_relaxed) ==
              primary_release_calls &&
          cuDevicePrimaryCtxRelease_v2(device) == CUDA_SUCCESS &&
          atomic_load_explicit(&fixture.live_contexts, memory_order_relaxed) == UINT32_C(0) &&
          atomic_load_explicit(&fixture.context_release_calls, memory_order_relaxed) ==
              primary_release_calls + UINT32_C(1) &&
          cuCtxGetCurrent(&popped_context) == CUDA_SUCCESS && popped_context == (CUcontext)0,
      147);
  primary_context = (CUcontext)0;
  retained_primary_context = (CUcontext)0;
  primary_memory = (CUdeviceptr)0;
  atomic_store_explicit(&fixture.reenter_control_once, UINT32_C(1), memory_order_release);
  MF_TEST_REQUIRE(cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
                      atomic_load_explicit(&fixture.reenter_control_result, memory_order_acquire) ==
                          (uint32_t)CUDA_SUCCESS &&
                      cuCtxGetDevice(&current_device) == CUDA_SUCCESS && current_device == device &&
                      cuCtxPopCurrent_v2(&popped_context) == CUDA_SUCCESS &&
                      popped_context == context && cuCtxPushCurrent_v2(context) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_left, sizeof(left_values)) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_right, sizeof(right_values)) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_output, sizeof(output_values)) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_copy, sizeof(copied_values)) == CUDA_SUCCESS,
                  9);
  atomic_store_explicit(&fixture.reenter_read_once, UINT32_C(1), memory_order_release);
  MF_TEST_REQUIRE(
      cuMemcpyHtoD_v2(device_left, left_values, sizeof(left_values)) == CUDA_SUCCESS &&
          cuMemcpyHtoD_v2(device_right, right_values, sizeof(right_values)) == CUDA_SUCCESS &&
          cuMemcpyDtoD_v2(device_copy, device_left, sizeof(left_values)) == CUDA_SUCCESS &&
          cuMemcpyDtoH_v2(copied_values, device_copy, sizeof(copied_values)) == CUDA_SUCCESS &&
          atomic_load_explicit(&fixture.reenter_read_result, memory_order_acquire) ==
              (uint32_t)CUDA_SUCCESS &&
          memcmp(copied_values, left_values, sizeof(left_values)) == 0,
      10);
  /* Verify Unified Memory cuMemAllocManaged, cuMemGetAddressRange, cuPointerGetAttribute(s),
     and cuFuncSetAttribute dynamic shared memory sizing. */
  {
    CUdeviceptr managed_ptr = (CUdeviceptr)0;
    CUdeviceptr range_base = (CUdeviceptr)0;
    size_t range_size = (size_t)0;
    unsigned int mem_type = UINT32_C(0);
    unsigned int is_managed = UINT32_C(0);
    int dev_ordinal = -1;
    CUdeviceptr attr_start = (CUdeviceptr)0;
    size_t attr_size = (size_t)0;
    CUcontext attr_ctx = (CUcontext)0;
    CUpointer_attribute batch_attrs[4] = {
        (CUpointer_attribute)2,  /* MEMORY_TYPE */
        (CUpointer_attribute)8,  /* IS_MANAGED */
        (CUpointer_attribute)10, /* RANGE_START_ADDR */
        (CUpointer_attribute)11, /* RANGE_SIZE */
    };
    void* batch_data[4] = {&mem_type, &is_managed, &attr_start, &attr_size};
    uint32_t um_in[4] = {11U, 22U, 33U, 44U};
    uint32_t um_out[4] = {0U, 0U, 0U, 0U};

    MF_TEST_REQUIRE(cuMemAllocManaged(&managed_ptr, 0, UINT32_C(1)) == CUDA_ERROR_INVALID_VALUE &&
                        cuMemAllocManaged(&managed_ptr, 64, UINT32_C(0)) == CUDA_ERROR_INVALID_VALUE &&
                        cuMemAllocManaged(&managed_ptr, 64, UINT32_C(4)) == CUDA_ERROR_INVALID_VALUE &&
                        cuMemAllocManaged(&managed_ptr, sizeof(um_in), UINT32_C(1)) == CUDA_SUCCESS,
                    108);
    MF_TEST_REQUIRE(cuMemGetAddressRange(&range_base, &range_size, managed_ptr + 8U) == CUDA_SUCCESS &&
                        range_base == managed_ptr && range_size == sizeof(um_in) &&
                        cuMemGetAddressRange(&range_base, &range_size, managed_ptr + sizeof(um_in)) ==
                            CUDA_ERROR_NOT_FOUND &&
                        cuMemGetAddressRange(&range_base, &range_size, (CUdeviceptr)0) ==
                            CUDA_ERROR_NOT_FOUND,
                    109);
    MF_TEST_REQUIRE(cuPointerGetAttributes(4U, batch_attrs, batch_data, managed_ptr + 4U) ==
                            CUDA_SUCCESS &&
                        mem_type == UINT32_C(2) && is_managed == UINT32_C(1) &&
                        attr_start == managed_ptr && attr_size == sizeof(um_in) &&
                        cuPointerGetAttribute(&dev_ordinal, (CUpointer_attribute)9, managed_ptr) ==
                            CUDA_SUCCESS &&
                        dev_ordinal == (int)device &&
                        cuPointerGetAttribute(&attr_ctx, (CUpointer_attribute)1, managed_ptr) ==
                            CUDA_SUCCESS &&
                        attr_ctx == context,
                    110);
    MF_TEST_REQUIRE(cuPointerGetAttribute(&is_managed, (CUpointer_attribute)8, device_left) ==
                            CUDA_SUCCESS &&
                        is_managed == UINT32_C(0) &&
                        cuMemcpyHtoD_v2(managed_ptr, um_in, sizeof(um_in)) == CUDA_SUCCESS &&
                        cuMemcpyDtoH_v2(um_out, managed_ptr, sizeof(um_in)) == CUDA_SUCCESS &&
                        memcmp(um_in, um_out, sizeof(um_in)) == 0,
                    111);
    /* Verify cuStreamAttachMemAsync, cuMemsetD8, and cuMemsetD8Async semantics. */
    {
      CUstream attach_stream = (CUstream)0;
      unsigned char memset_read[16] = {0};
      unsigned char expected_sync[16] = {
          0x5AU, 0x5AU, 0x5AU, 0x5AU, 0x5AU, 0x5AU, 0x5AU, 0x5AU,
          0x5AU, 0x5AU, 0x5AU, 0x5AU, 0x5AU, 0x5AU, 0x5AU, 0x5AU};
      unsigned char expected_async[16] = {
          0x5AU, 0x5AU, 0xA5U, 0xA5U, 0xA5U, 0xA5U, 0xA5U, 0xA5U,
          0xA5U, 0xA5U, 0x5AU, 0x5AU, 0x5AU, 0x5AU, 0x5AU, 0x5AU};
      MF_TEST_REQUIRE(cuStreamCreate(&attach_stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
                          cuStreamAttachMemAsync((CUstream)0, (CUdeviceptr)0, 0, UINT32_C(1)) ==
                              CUDA_ERROR_INVALID_VALUE &&
                          cuStreamAttachMemAsync((CUstream)0, managed_ptr, 0, UINT32_C(0)) ==
                              CUDA_ERROR_INVALID_VALUE &&
                          cuStreamAttachMemAsync((CUstream)0, managed_ptr, 0, UINT32_C(4)) ==
                              CUDA_ERROR_INVALID_VALUE &&
                          cuStreamAttachMemAsync(attach_stream, device_left, 0, UINT32_C(1)) ==
                              CUDA_ERROR_INVALID_VALUE &&
                          cuStreamAttachMemAsync(attach_stream, managed_ptr, sizeof(um_in) + 1U,
                                                 UINT32_C(1)) == CUDA_ERROR_INVALID_VALUE &&
                          cuStreamAttachMemAsync((CUstream)0, managed_ptr, 0, UINT32_C(1)) ==
                              CUDA_SUCCESS &&
                          cuStreamAttachMemAsync(attach_stream, managed_ptr, 0, UINT32_C(4)) ==
                              CUDA_SUCCESS &&
                          cuStreamAttachMemAsync(attach_stream, managed_ptr, sizeof(um_in),
                                                 UINT32_C(2)) == CUDA_SUCCESS,
                      113);
      MF_TEST_REQUIRE(cuMemsetD8((CUdeviceptr)0, 0x5AU, 4U) == CUDA_ERROR_INVALID_VALUE &&
                          cuMemsetD8(managed_ptr, 0x5AU, sizeof(um_in) + 1U) ==
                              CUDA_ERROR_INVALID_VALUE &&
                          cuMemsetD8(managed_ptr, 0x5AU, 0U) == CUDA_SUCCESS &&
                          cuMemsetD8(managed_ptr, 0x5AU, sizeof(memset_read)) == CUDA_SUCCESS &&
                          cuMemcpyDtoH_v2(memset_read, managed_ptr, sizeof(memset_read)) ==
                              CUDA_SUCCESS &&
                          memcmp(memset_read, expected_sync, sizeof(expected_sync)) == 0 &&
                          cuMemsetD8Async(managed_ptr + 2U, 0xA5U, 8U, attach_stream) ==
                              CUDA_SUCCESS &&
                          cuStreamSynchronize(attach_stream) == CUDA_SUCCESS &&
                          cuMemcpyDtoH_v2(memset_read, managed_ptr, sizeof(memset_read)) ==
                              CUDA_SUCCESS &&
                          memcmp(memset_read, expected_async, sizeof(expected_async)) == 0 &&
                          cuStreamDestroy_v2(attach_stream) == CUDA_SUCCESS &&
                          cuMemFree_v2(managed_ptr) == CUDA_SUCCESS,
                      114);
    }
    /* Verify cuMemAllocPitch, cuMemsetD2D8/Async, and cuMemcpy2D/Async (H2D/D2D/D2H/H2H/UNIFIED). */
    {
      CUdeviceptr pitch_a = (CUdeviceptr)0;
      CUdeviceptr pitch_b = (CUdeviceptr)0;
      size_t pitch_bytes_a = (size_t)0;
      size_t pitch_bytes_b = (size_t)0;
      CUstream copy2d_stream = (CUstream)0;
      unsigned char host_src[4 * 20];
      unsigned char host_dst[4 * 20];
      unsigned char host_h2h[4 * 20];
      CUDA_MEMCPY2D c2d;
      MF_TEST_REQUIRE(cuMemAllocPitch((CUdeviceptr*)0, &pitch_bytes_a, 12U, 4U, 4U) ==
                              CUDA_ERROR_INVALID_VALUE &&
                          cuMemAllocPitch(&pitch_a, (size_t*)0, 12U, 4U, 4U) ==
                              CUDA_ERROR_INVALID_VALUE &&
                          cuMemAllocPitch(&pitch_a, &pitch_bytes_a, 0U, 4U, 4U) ==
                              CUDA_ERROR_INVALID_VALUE &&
                          cuMemAllocPitch(&pitch_a, &pitch_bytes_a, 12U, 0U, 4U) ==
                              CUDA_ERROR_INVALID_VALUE &&
                          cuMemAllocPitch(&pitch_a, &pitch_bytes_a, 12U, 4U, 3U) ==
                              CUDA_ERROR_INVALID_VALUE &&
                          cuMemAllocPitch(&pitch_a, &pitch_bytes_a, 12U, 4U, 4U) == CUDA_SUCCESS &&
                          pitch_bytes_a == (size_t)256 &&
                          cuMemAllocPitch(&pitch_b, &pitch_bytes_b, 20U, 4U, 8U) == CUDA_SUCCESS &&
                          pitch_bytes_b == (size_t)256 &&
                          cuStreamCreate(&copy2d_stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS,
                      115);
      /* 2D memset: fill full 4x12 rect with 0x11 sync, then inner 2x6 rect with 0x7E async. */
      MF_TEST_REQUIRE(cuMemsetD2D8((CUdeviceptr)0, 256U, 0x11U, 12U, 4U) ==
                              CUDA_ERROR_INVALID_VALUE &&
                          cuMemsetD2D8(pitch_a, 8U, 0x11U, 12U, 4U) == CUDA_ERROR_INVALID_VALUE &&
                          cuMemsetD2D8(pitch_a, pitch_bytes_a, 0x11U, 12U, 4U) == CUDA_SUCCESS &&
                          cuMemsetD2D8Async(pitch_a + pitch_bytes_a + 3U, pitch_bytes_a, 0x7EU, 6U,
                                            2U, copy2d_stream) == CUDA_SUCCESS &&
                          cuStreamSynchronize(copy2d_stream) == CUDA_SUCCESS,
                      116);
      (void)memset(host_dst, 0xCC, sizeof(host_dst));
      (void)memset(&c2d, 0, sizeof(c2d));
      c2d.srcMemoryType = CU_MEMORYTYPE_DEVICE;
      c2d.srcDevice = pitch_a;
      c2d.srcPitch = pitch_bytes_a;
      c2d.dstMemoryType = CU_MEMORYTYPE_HOST;
      c2d.dstHost = host_dst;
      c2d.dstPitch = 20U;
      c2d.WidthInBytes = 12U;
      c2d.Height = 4U;
      MF_TEST_REQUIRE(cuMemcpy2D((const CUDA_MEMCPY2D*)0) == CUDA_ERROR_INVALID_VALUE &&
                          cuMemcpy2D(&c2d) == CUDA_SUCCESS,
                      117);
      for (size_t r = 0U; r < 4U; ++r) {
        for (size_t c = 0U; c < 12U; ++c) {
          const unsigned char want =
              (r >= 1U && r <= 2U && c >= 3U && c < 9U) ? 0x7EU : 0x11U;
          MF_TEST_REQUIRE(host_dst[r * 20U + c] == want, 118);
        }
        MF_TEST_REQUIRE(host_dst[r * 20U + 12U] == 0xCCU, 119);
      }
      /* 2D H2D -> D2DAsync (with X/Y offsets) -> D2HAsync -> H2H + UNIFIED verification. */
      for (size_t i = 0U; i < sizeof(host_src); ++i) {
        host_src[i] = (unsigned char)((i * 13U + 5U) & 0xFFU);
      }
      (void)memset(&c2d, 0, sizeof(c2d));
      c2d.srcXInBytes = 4U;
      c2d.srcY = 1U;
      c2d.srcMemoryType = CU_MEMORYTYPE_HOST;
      c2d.srcHost = host_src;
      c2d.srcPitch = 20U;
      c2d.dstXInBytes = 2U;
      c2d.dstY = 0U;
      c2d.dstMemoryType = CU_MEMORYTYPE_DEVICE;
      c2d.dstDevice = pitch_a;
      c2d.dstPitch = pitch_bytes_a;
      c2d.WidthInBytes = 10U;
      c2d.Height = 3U;
      MF_TEST_REQUIRE(cuMemcpy2D(&c2d) == CUDA_SUCCESS, 120);
      (void)memset(&c2d, 0, sizeof(c2d));
      c2d.srcXInBytes = 2U;
      c2d.srcY = 0U;
      c2d.srcMemoryType = CU_MEMORYTYPE_UNIFIED;
      c2d.srcDevice = pitch_a;
      c2d.srcPitch = pitch_bytes_a;
      c2d.dstXInBytes = 8U;
      c2d.dstY = 1U;
      c2d.dstMemoryType = CU_MEMORYTYPE_DEVICE;
      c2d.dstDevice = pitch_b;
      c2d.dstPitch = pitch_bytes_b;
      c2d.WidthInBytes = 10U;
      c2d.Height = 3U;
      MF_TEST_REQUIRE(cuMemcpy2DAsync(&c2d, copy2d_stream) == CUDA_SUCCESS, 121);
      (void)memset(host_dst, 0x00, sizeof(host_dst));
      (void)memset(&c2d, 0, sizeof(c2d));
      c2d.srcXInBytes = 8U;
      c2d.srcY = 1U;
      c2d.srcMemoryType = CU_MEMORYTYPE_DEVICE;
      c2d.srcDevice = pitch_b;
      c2d.srcPitch = pitch_bytes_b;
      c2d.dstXInBytes = 0U;
      c2d.dstY = 0U;
      c2d.dstMemoryType = CU_MEMORYTYPE_HOST;
      c2d.dstHost = host_dst;
      c2d.dstPitch = 20U;
      c2d.WidthInBytes = 10U;
      c2d.Height = 3U;
      MF_TEST_REQUIRE(cuMemcpy2DAsync(&c2d, copy2d_stream) == CUDA_SUCCESS &&
                          cuStreamSynchronize(copy2d_stream) == CUDA_SUCCESS,
                      122);
      /* H2H 2D copy from host_dst -> host_h2h and ARRAY rejection check. */
      (void)memset(host_h2h, 0xEE, sizeof(host_h2h));
      (void)memset(&c2d, 0, sizeof(c2d));
      c2d.srcMemoryType = CU_MEMORYTYPE_HOST;
      c2d.srcHost = host_dst;
      c2d.srcPitch = 20U;
      c2d.dstMemoryType = CU_MEMORYTYPE_HOST;
      c2d.dstHost = host_h2h;
      c2d.dstPitch = 20U;
      c2d.WidthInBytes = 10U;
      c2d.Height = 3U;
      MF_TEST_REQUIRE(cuMemcpy2D(&c2d) == CUDA_SUCCESS, 123);
      for (size_t r = 0U; r < 3U; ++r) {
        MF_TEST_REQUIRE(memcmp(host_h2h + r * 20U, host_src + (r + 1U) * 20U + 4U, 10U) == 0, 124);
      }
      c2d.srcMemoryType = CU_MEMORYTYPE_ARRAY;
      MF_TEST_REQUIRE(cuMemcpy2D(&c2d) == CUDA_ERROR_NOT_SUPPORTED &&
                          cuStreamDestroy_v2(copy2d_stream) == CUDA_SUCCESS &&
                          cuMemFree_v2(pitch_b) == CUDA_SUCCESS &&
                          cuMemFree_v2(pitch_a) == CUDA_SUCCESS,
                      125);
    }
    MF_TEST_REQUIRE(cuFuncSetAttribute((CUfunction)0, (CUfunction_attribute)8, 65536) ==
                            CUDA_ERROR_INVALID_HANDLE &&
                        cuFuncSetAttribute((CUfunction)(uintptr_t)0x1, (CUfunction_attribute)8,
                                           98304) == CUDA_SUCCESS &&
                        cuFuncSetAttribute((CUfunction)(uintptr_t)0x1, (CUfunction_attribute)8,
                                           200000) == CUDA_ERROR_INVALID_VALUE &&
                        cuFuncSetAttribute((CUfunction)(uintptr_t)0x1, (CUfunction_attribute)9,
                                           100) == CUDA_SUCCESS &&
                        cuFuncSetAttribute((CUfunction)(uintptr_t)0x1, (CUfunction_attribute)99,
                                           0) == CUDA_ERROR_NOT_SUPPORTED,
                    112);
  }
  MF_TEST_REQUIRE(
      cuMemcpyHtoD_v2(device_copy, zero_values, sizeof(zero_values)) == CUDA_SUCCESS &&
          cuMemcpyHtoD_v2(device_output, zero_values, sizeof(zero_values)) == CUDA_SUCCESS &&
          cuMemcpyHtoD_v2(device_copy + UINT64_C(1), interior_bytes, sizeof(interior_bytes)) ==
              CUDA_SUCCESS &&
          cuMemcpyDtoH_v2(interior_readback, device_copy + UINT64_C(1),
                          sizeof(interior_readback)) == CUDA_SUCCESS &&
          memcmp(interior_readback, interior_bytes, sizeof(interior_bytes)) == 0 &&
          cuMemcpyDtoD_v2(device_output + UINT64_C(3), device_copy + UINT64_C(2),
                          sizeof(interior_bytes) - (size_t)2) == CUDA_SUCCESS,
      154);
  copy_argument_register_calls =
      atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed);
  MF_TEST_REQUIRE(
      cuMemcpyDtoD_v2(device_output + UINT64_C(3), device_copy + UINT64_C(2),
                      sizeof(interior_bytes) - (size_t)2) == CUDA_SUCCESS &&
          atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed) ==
              copy_argument_register_calls &&
          cuMemcpyDtoH_v2(interior_full_readback, device_output, sizeof(interior_full_readback)) ==
              CUDA_SUCCESS &&
          interior_full_readback[0] == UINT8_C(0) && interior_full_readback[1] == UINT8_C(0) &&
          interior_full_readback[2] == UINT8_C(0) &&
          memcmp(interior_full_readback + (size_t)3, interior_bytes + (size_t)1,
                 sizeof(interior_bytes) - (size_t)2) == 0 &&
          interior_full_readback[8] == UINT8_C(0) &&
          cuMemcpyHtoD_v2(device_copy + sizeof(copied_values) - (size_t)1, interior_bytes,
                          (size_t)2) == CUDA_ERROR_INVALID_VALUE &&
          cuMemcpyDtoH_v2(interior_readback, device_copy + sizeof(copied_values) - (size_t)1,
                          (size_t)2) == CUDA_ERROR_INVALID_VALUE &&
          cuMemcpyDtoD_v2(device_output, device_copy + sizeof(copied_values) - (size_t)1,
                          (size_t)2) == CUDA_ERROR_INVALID_VALUE,
      155);
  MF_TEST_REQUIRE(cuMemcpyDtoD_v2(device_output + sizeof(uint32_t), device_left,
                                  sizeof(left_values)) == CUDA_ERROR_INVALID_VALUE &&
                      cuMemFree_v2(device_left + UINT64_C(1)) == CUDA_ERROR_INVALID_VALUE,
                  11);
  /* Kernel-name resolution is permissive since the daemon-side module
     surface expanded: unknown names resolve to function tokens and fail at
     launch with the backend's kernel diagnostics. */
  MF_TEST_REQUIRE(cuModuleLoadData(&module, ptx) == CUDA_SUCCESS &&
                      cuModuleGetFunction(&missing_function, module, "shadow_add_u32") ==
                          CUDA_SUCCESS &&
                      missing_function != (CUfunction)0 &&
                      cuModuleGetFunction(&missing_function, module, "add_u32_suffix") ==
                          CUDA_SUCCESS &&
                      missing_function != (CUfunction)0 &&
                      cuModuleGetFunction(&function, module, "add_u32") == CUDA_SUCCESS &&
                      cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
                      cuEventCreate(&event, CU_EVENT_DISABLE_TIMING) == CUDA_SUCCESS,
                  12);
  /* MF_HANDLE_CASE: repeated-live-lookup, invalid-module */
  invalid_function = (CUfunction)(uintptr_t)UINT64_C(1);
  MF_TEST_REQUIRE(
      cuModuleGetFunction(&repeated_function, module, "add_u32") == CUDA_SUCCESS &&
          repeated_function == function &&
          cuModuleGetFunction(&invalid_function, (CUmodule)(uintptr_t)UINT64_C(1), "add_u32") ==
              CUDA_ERROR_INVALID_HANDLE &&
          invalid_function == (CUfunction)(uintptr_t)UINT64_C(1),
      168);
  /* MF_HANDLE_CASE: cross-module-name-collision */
  MF_TEST_REQUIRE(cuModuleLoadData(&collision_module, ptx) == CUDA_SUCCESS &&
                      collision_module != module &&
                      cuModuleGetFunction(&collision_function, collision_module, "add_u32") ==
                          CUDA_SUCCESS &&
                      collision_function != function &&
                      cuModuleGetFunction(&repeated_function, collision_module, "add_u32") ==
                          CUDA_SUCCESS &&
                      repeated_function == collision_function,
                  169);
  stale_module = collision_module;
  stale_function = collision_function;
  /* MF_HANDLE_CASE: destroyed-module, duplicate-teardown */
  MF_TEST_REQUIRE(cuModuleUnload(collision_module) == CUDA_SUCCESS &&
                      cuModuleUnload(stale_module) == CUDA_ERROR_INVALID_HANDLE &&
                      cuModuleGetFunction(&invalid_function, stale_module, "add_u32") ==
                          CUDA_ERROR_INVALID_HANDLE,
                  170);
  collision_module = (CUmodule)0;
  collision_function = (CUfunction)0;
  /* MF_HANDLE_CASE: stale-generation, capacity-reuse */
  MF_TEST_REQUIRE(cuModuleLoadData(&reused_module, ptx) == CUDA_SUCCESS &&
                      reused_module != stale_module &&
                      cuModuleGetFunction(&reused_function, reused_module, "add_u32") ==
                          CUDA_SUCCESS &&
                      reused_function != stale_function,
                  171);
  parameters[0] = &device_output;
  parameters[1] = &device_left;
  parameters[2] = &device_right;
  parameters[3] = &element_count;
  MF_TEST_REQUIRE(
      cuLaunchKernel(stale_function, UINT32_C(1), UINT32_C(1), UINT32_C(1), element_count,
                      UINT32_C(1), UINT32_C(1), UINT32_C(0), stream, parameters, (void**)0) ==
              CUDA_ERROR_INVALID_HANDLE &&
          cuModuleUnload(reused_module) == CUDA_SUCCESS,
      172);
  /* MF_HANDLE_CASE: malformed-context-index */
  malformed_context = (CUcontext)(uintptr_t)(UINT64_C(0x4355000000000000) |
                                             (UINT64_C(4096) << 32U) | UINT64_C(1));
  MF_TEST_REQUIRE(cuCtxSetCurrent(malformed_context) == CUDA_ERROR_INVALID_CONTEXT &&
                      cuCtxGetCurrent(&popped_context) == CUDA_SUCCESS && popped_context == context,
                  173);
  malformed_context = (CUcontext)0;
  reused_module = (CUmodule)0;
  reused_function = (CUfunction)0;
  MF_TEST_REQUIRE(cuCtxCreate_v2(&foreign_context, UINT32_C(0), device) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&foreign_memory, sizeof(left_values)) == CUDA_SUCCESS &&
                      cuCtxSetCurrent(context) == CUDA_SUCCESS,
                  148);
  parameters[1] = &foreign_memory;
  MF_TEST_REQUIRE(cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), element_count,
                                 UINT32_C(1), UINT32_C(1), UINT32_C(0), stream, parameters,
                                 (void**)0) == CUDA_ERROR_INVALID_CONTEXT &&
                      cuMemFree_v2(foreign_memory) == CUDA_ERROR_INVALID_CONTEXT &&
                      cuMemcpyHtoD_v2(foreign_memory, left_values, sizeof(left_values)) ==
                          CUDA_ERROR_INVALID_CONTEXT &&
                      cuMemcpyDtoH_v2(copied_values, foreign_memory, sizeof(copied_values)) ==
                          CUDA_ERROR_INVALID_CONTEXT &&
                      cuMemcpyDtoD_v2(foreign_memory, device_left, sizeof(left_values)) ==
                          CUDA_ERROR_INVALID_CONTEXT &&
                      cuMemcpyDtoD_v2(device_output, foreign_memory, sizeof(left_values)) ==
                          CUDA_ERROR_INVALID_CONTEXT &&
                      mf_cuda_provider_test_pending_count_v1() == UINT32_C(0) &&
                      cuCtxSetCurrent(foreign_context) == CUDA_SUCCESS &&
                      cuMemFree_v2(foreign_memory) == CUDA_SUCCESS &&
                      cuCtxDestroy_v2(foreign_context) == CUDA_SUCCESS &&
                      cuCtxGetCurrent(&popped_context) == CUDA_SUCCESS && popped_context == context,
                  149);
  parameters[1] = &device_left;
  foreign_context = (CUcontext)0;
  foreign_memory = (CUdeviceptr)0;
  (void)memcpy(asynchronous_source, left_values, sizeof(asynchronous_source));
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
  MF_TEST_REQUIRE(
      cuMemcpyHtoDAsync_v2(device_left, asynchronous_source, sizeof(asynchronous_source), stream) ==
              CUDA_SUCCESS &&
          (memset(asynchronous_source, 0, sizeof(asynchronous_source)) != (void*)0) &&
          cuLaunchKernel(function, UINT32_C(1), UINT32_C(2), UINT32_C(1), UINT32_C(2), UINT32_C(2),
                         UINT32_C(1), UINT32_C(0), stream, parameters, (void**)0) == CUDA_SUCCESS &&
          cuEventRecord(event, stream) == CUDA_SUCCESS &&
          cuStreamWaitEvent(stream, event, UINT32_C(0)) == CUDA_SUCCESS &&
          cuMemcpyDtoHAsync_v2(output_values, device_output, sizeof(output_values), stream) ==
              CUDA_SUCCESS &&
          mf_cuda_provider_test_pending_count_v1() == UINT32_C(5) &&
          mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARGUMENT_BLOCK) == UINT32_C(2) &&
          mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_HOST_MEMORY) == UINT32_C(2) &&
          cuEventQuery(event) == CUDA_ERROR_NOT_READY &&
          memcmp(output_values, (const uint32_t[8]){0}, sizeof(output_values)) == 0,
      13);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
  MF_TEST_REQUIRE(
      cuEventSynchronize(event) == CUDA_SUCCESS &&
          mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARGUMENT_BLOCK) == UINT32_C(2) &&
          cuStreamSynchronize(stream) == CUDA_SUCCESS &&
          mf_cuda_provider_test_pending_count_v1() == UINT32_C(0) &&
          mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_HOST_MEMORY) == UINT32_C(0) &&
          cuEventElapsedTime(&elapsed_ms, event, event) == CUDA_ERROR_NOT_SUPPORTED &&
          cuEventQuery(event) == CUDA_SUCCESS,
      91);
  argument_register_calls =
      atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed);
  MF_TEST_REQUIRE(
      argument_register_calls == copy_argument_register_calls + UINT32_C(1) &&
          cuLaunchKernel(function, UINT32_C(1), UINT32_C(2), UINT32_C(1), UINT32_C(2), UINT32_C(2),
                         UINT32_C(1), UINT32_C(0), stream, parameters, (void**)0) == CUDA_SUCCESS &&
          cuStreamSynchronize(stream) == CUDA_SUCCESS &&
          atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed) ==
              argument_register_calls &&
          mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARGUMENT_BLOCK) == UINT32_C(2),
      115);
  MF_TEST_REQUIRE(mf_cuda_audit_warm_aliases(function, stream, event, device_output, device_left,
                                             device_right, left_values, element_count) == 0,
                  158);
  MF_TEST_REQUIRE(mf_cuda_run_warm_path_threads(context, function, device_output, device_left,
                                                device_right, element_count) == 0,
                  159);
  for (count = 0; count < (int)element_count; ++count) {
    MF_TEST_REQUIRE(output_values[count] == left_values[count] + right_values[count], 14);
  }
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
  (void)memset(&release_args, 0, sizeof(release_args));
  release_args.kind = MF_CUDA_RELEASE_STREAM_SYNCHRONIZE;
  release_args.context = context;
  release_args.stream = stream;
  release_args.result = CUDA_ERROR_UNKNOWN;
  atomic_init(&release_args.started, UINT32_C(0));
  atomic_init(&release_args.finished, UINT32_C(0));
  if (cuMemcpyDtoDAsync_v2(device_output, device_left, sizeof(left_values), stream) ==
          CUDA_SUCCESS &&
      pthread_create(&release_thread, (const pthread_attr_t*)0, mf_cuda_release_thread,
                     &release_args) == 0) {
    synchronization_thread_created = UINT32_C(1);
    waiter_observed = (uint32_t)mf_cuda_wait_for_provider_waiter(UINT64_C(100000000));
    if (waiter_observed != UINT32_C(0)) {
      concurrent_count_result = cuDeviceGetCount(&concurrent_device_count);
      synchronization_was_blocked =
          atomic_load_explicit(&release_args.finished, memory_order_acquire) == UINT32_C(0)
              ? UINT32_C(1)
              : UINT32_C(0);
    }
  }
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
  if (synchronization_thread_created != UINT32_C(0)) {
    synchronization_join_result = pthread_join(release_thread, (void**)0);
  }
  MF_TEST_REQUIRE(synchronization_thread_created != UINT32_C(0) && waiter_observed != UINT32_C(0) &&
                      concurrent_count_result == CUDA_SUCCESS && concurrent_device_count == 2 &&
                      synchronization_was_blocked != UINT32_C(0) &&
                      synchronization_join_result == 0 && release_args.result == CUDA_SUCCESS &&
                      mf_cuda_provider_test_active_waiter_count_v1() == UINT32_C(0),
                  146);
  MF_TEST_REQUIRE(cuMemcpyHtoD_v2(device_output, zero_values, sizeof(zero_values)) ==
                          CUDA_SUCCESS &&
                      cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(2), UINT32_C(1),
                                     UINT32_C(1), UINT32_C(1), UINT32_C(0), stream, parameters,
                                     (void**)0) == CUDA_ERROR_NOT_SUPPORTED &&
                      cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                     UINT32_C(1), UINT32_C(1), UINT32_C(1), stream, parameters,
                                     (void**)0) == CUDA_ERROR_NOT_SUPPORTED,
                  142);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
  MF_TEST_REQUIRE(cuLaunchKernel_ptsz(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                      UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                      parameters, (void**)0) == CUDA_SUCCESS &&
                      cuStreamQuery((CUstream)0) == CUDA_SUCCESS &&
                      cuStreamQuery_ptsz((CUstream)0) == CUDA_ERROR_NOT_READY,
                  143);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
  MF_TEST_REQUIRE(
      cuStreamSynchronize_ptsz((CUstream)0) == CUDA_SUCCESS &&
          cuMemcpyDtoH_v2(output_values, device_output, sizeof(output_values)) == CUDA_SUCCESS &&
          atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed) ==
              argument_register_calls + 1U,
      144);
  argument_register_calls += UINT32_C(1);
  for (count = 0; count < (int)element_count; ++count) {
    const uint32_t expected = count == 0 ? left_values[count] + right_values[count] : UINT32_C(0);
    MF_TEST_REQUIRE(output_values[count] == expected, 145);
  }
  atomic_store_explicit(&fixture.injected_status, (uint32_t)MF_SHARED_DEVICE_LOST,
                        memory_order_release);
  MF_TEST_REQUIRE(cuMemcpyDtoDAsync_v2(device_copy, device_left, sizeof(left_values), stream) ==
                          CUDA_SUCCESS &&
                      cuStreamSynchronize(stream) == CUDA_ERROR_CONTEXT_IS_DESTROYED &&
                      cuStreamSynchronize(stream) == CUDA_SUCCESS,
                  92);

  pending_capacity = mf_cuda_provider_test_pending_capacity_v1();
  MF_TEST_REQUIRE(pending_capacity == UINT32_C(128), 93);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
  for (async_index = UINT32_C(0); async_index < pending_capacity; ++async_index) {
    if (cuMemcpyDtoDAsync_v2(device_copy, device_left, sizeof(left_values), stream) !=
        CUDA_SUCCESS) {
      break;
    }
  }
  MF_TEST_REQUIRE(async_index == pending_capacity &&
                      mf_cuda_provider_test_pending_count_v1() == pending_capacity &&
                      cuMemcpyDtoDAsync_v2(device_copy, device_left, sizeof(left_values), stream) ==
                          CUDA_ERROR_OUT_OF_MEMORY,
                  94);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
  MF_TEST_REQUIRE(cuStreamSynchronize(stream) == CUDA_SUCCESS &&
                      mf_cuda_provider_test_pending_count_v1() == UINT32_C(0),
                  95);

  MF_TEST_REQUIRE(mf_cuda_provider_test_set_next_request_v1(UINT64_MAX) == 0 &&
                      cuMemcpyDtoDAsync_v2(device_copy, device_left, sizeof(left_values), stream) ==
                          CUDA_ERROR_OUT_OF_MEMORY &&
                      mf_cuda_provider_test_pending_count_v1() == UINT32_C(0) &&
                      mf_cuda_provider_test_set_next_request_v1(UINT64_C(1000000)) == 0,
                  96);

  for (async_index = UINT32_C(0); async_index <= pending_capacity; ++async_index) {
    transient_stream = (CUstream)0;
    MF_TEST_REQUIRE(cuStreamCreate(&transient_stream, CU_STREAM_DEFAULT) == CUDA_SUCCESS, 108);
    atomic_store_explicit(&fixture.injected_status, (uint32_t)MF_SHARED_DEVICE_LOST,
                          memory_order_release);
    MF_TEST_REQUIRE(cuMemcpyDtoDAsync_v2(device_copy, device_left, sizeof(left_values),
                                         transient_stream) == CUDA_SUCCESS &&
                        cuStreamDestroy_v2(transient_stream) == CUDA_SUCCESS &&
                        cuCtxSynchronize() == CUDA_ERROR_CONTEXT_IS_DESTROYED &&
                        mf_cuda_provider_test_pending_count_v1() == UINT32_C(0) &&
                        mf_cuda_provider_test_async_error_count_v1() == UINT32_C(0),
                    109);
  }
  for (async_index = UINT32_C(0); async_index <= pending_capacity; ++async_index) {
    transient_event = (CUevent)0;
    MF_TEST_REQUIRE(cuEventCreate(&transient_event, CU_EVENT_DEFAULT) == CUDA_SUCCESS, 110);
    atomic_store_explicit(&fixture.injected_status, (uint32_t)MF_SHARED_DEVICE_LOST,
                          memory_order_release);
    MF_TEST_REQUIRE(cuEventRecord(transient_event, stream) == CUDA_SUCCESS &&
                        cuEventDestroy_v2(transient_event) == CUDA_SUCCESS &&
                        cuCtxSynchronize() == CUDA_ERROR_CONTEXT_IS_DESTROYED &&
                        mf_cuda_provider_test_pending_count_v1() == UINT32_C(0) &&
                        mf_cuda_provider_test_async_error_count_v1() == UINT32_C(0),
                    111);
  }
  for (async_index = UINT32_C(0); async_index <= pending_capacity; ++async_index) {
    transient_context = (CUcontext)0;
    transient_event = (CUevent)0;
    MF_TEST_REQUIRE(cuCtxCreate_v2(&transient_context, UINT32_C(0), device) == CUDA_SUCCESS &&
                        cuEventCreate(&transient_event, CU_EVENT_DEFAULT) == CUDA_SUCCESS,
                    112);
    atomic_store_explicit(&fixture.injected_status, (uint32_t)MF_SHARED_DEVICE_LOST,
                          memory_order_release);
    MF_TEST_REQUIRE(cuEventRecord(transient_event, (CUstream)0) == CUDA_SUCCESS &&
                        cuCtxDestroy_v2(transient_context) == CUDA_ERROR_CONTEXT_IS_DESTROYED &&
                        mf_cuda_provider_test_pending_count_v1() == UINT32_C(0) &&
                        mf_cuda_provider_test_async_error_count_v1() == UINT32_C(0),
                    113);
  }
  MF_TEST_REQUIRE(cuCtxGetDevice(&current_device) == CUDA_SUCCESS && current_device == device &&
                      cuStreamSynchronize(stream) == CUDA_SUCCESS,
                  114);

  MF_TEST_REQUIRE(cuEventCreate(&ptds_event, CU_EVENT_DEFAULT) == CUDA_SUCCESS, 138);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
  atomic_store_explicit(&fixture.injected_status, (uint32_t)MF_SHARED_DEVICE_LOST,
                        memory_order_release);
  MF_TEST_REQUIRE(cuMemcpyDtoDAsync_v2_ptsz(device_output, device_left, sizeof(left_values),
                                            (CUstream)0) == CUDA_SUCCESS &&
                      cuStreamQuery_ptsz((CUstream)0) == CUDA_ERROR_NOT_READY,
                  139);
  (void)memset(&ptds_args, 0, sizeof(ptds_args));
  ptds_args.context = context;
  ptds_args.event = ptds_event;
  ptds_args.set_current_result = CUDA_ERROR_UNKNOWN;
  ptds_args.query_result = CUDA_ERROR_UNKNOWN;
  ptds_args.synchronize_result = CUDA_ERROR_UNKNOWN;
  ptds_args.record_result = CUDA_ERROR_UNKNOWN;
  MF_TEST_REQUIRE(
      pthread_create(&ptds_thread, (const pthread_attr_t*)0, mf_cuda_ptds_thread, &ptds_args) ==
              0 &&
          pthread_join(ptds_thread, (void**)0) == 0 &&
          ptds_args.set_current_result == CUDA_SUCCESS && ptds_args.query_result == CUDA_SUCCESS &&
          ptds_args.synchronize_result == CUDA_SUCCESS && ptds_args.record_result == CUDA_SUCCESS,
      140);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
  MF_TEST_REQUIRE(cuEventSynchronize(ptds_event) == CUDA_SUCCESS &&
                      cuStreamSynchronize_ptsz((CUstream)0) == CUDA_ERROR_CONTEXT_IS_DESTROYED &&
                      cuStreamSynchronize_ptsz((CUstream)0) == CUDA_SUCCESS &&
                      cuEventDestroy_v2(ptds_event) == CUDA_SUCCESS,
                  141);
  ptds_event = (CUevent)0;

  transient_stream = (CUstream)0;
  MF_TEST_REQUIRE(cuStreamCreate(&transient_stream, CU_STREAM_DEFAULT) == CUDA_SUCCESS, 118);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
  MF_TEST_REQUIRE(cuMemcpyDtoDAsync_v2(device_output, device_left, sizeof(left_values),
                                       transient_stream) == CUDA_SUCCESS,
                  119);
  (void)memset(&release_args, 0, sizeof(release_args));
  release_args.kind = MF_CUDA_RELEASE_STREAM;
  release_args.context = context;
  release_args.stream = transient_stream;
  release_args.result = CUDA_ERROR_UNKNOWN;
  atomic_init(&release_args.started, UINT32_C(0));
  atomic_init(&release_args.finished, UINT32_C(0));
  MF_TEST_REQUIRE(pthread_create(&release_thread, (const pthread_attr_t*)0, mf_cuda_release_thread,
                                 &release_args) == 0,
                  120);
  while (atomic_load_explicit(&release_args.started, memory_order_acquire) == UINT32_C(0)) {
    (void)sched_yield();
  }
  async_index = (uint32_t)mf_cuda_wait_finished(&release_args.finished, UINT64_C(100000000));
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
  MF_TEST_REQUIRE(pthread_join(release_thread, (void**)0) == 0 && async_index == UINT32_C(1) &&
                      release_args.result == CUDA_SUCCESS,
                  121);
  MF_TEST_REQUIRE(cuCtxSynchronize() == CUDA_SUCCESS &&
                      mf_cuda_provider_test_pending_count_v1() == UINT32_C(0),
                  130);
  transient_stream = (CUstream)0;

  transient_event = (CUevent)0;
  MF_TEST_REQUIRE(cuEventCreate(&transient_event, CU_EVENT_DEFAULT) == CUDA_SUCCESS, 122);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
  MF_TEST_REQUIRE(cuEventRecord(transient_event, stream) == CUDA_SUCCESS, 123);
  (void)memset(&release_args, 0, sizeof(release_args));
  release_args.kind = MF_CUDA_RELEASE_EVENT;
  release_args.event = transient_event;
  release_args.result = CUDA_ERROR_UNKNOWN;
  atomic_init(&release_args.started, UINT32_C(0));
  atomic_init(&release_args.finished, UINT32_C(0));
  MF_TEST_REQUIRE(pthread_create(&release_thread, (const pthread_attr_t*)0, mf_cuda_release_thread,
                                 &release_args) == 0,
                  124);
  while (atomic_load_explicit(&release_args.started, memory_order_acquire) == UINT32_C(0)) {
    (void)sched_yield();
  }
  async_index = (uint32_t)mf_cuda_wait_finished(&release_args.finished, UINT64_C(100000000));
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
  MF_TEST_REQUIRE(pthread_join(release_thread, (void**)0) == 0 && async_index == UINT32_C(1) &&
                      release_args.result == CUDA_SUCCESS,
                  125);
  MF_TEST_REQUIRE(cuCtxSynchronize() == CUDA_SUCCESS &&
                      mf_cuda_provider_test_pending_count_v1() == UINT32_C(0),
                  131);
  transient_event = (CUevent)0;

  MF_TEST_REQUIRE(cuEventCreate(&transient_event, CU_EVENT_DEFAULT) == CUDA_SUCCESS, 126);
  atomic_store_explicit(&fixture.persistent_status, (uint32_t)MF_SHARED_DEVICE_LOST,
                        memory_order_release);
  for (async_index = UINT32_C(0); async_index <= pending_capacity; ++async_index) {
    MF_TEST_REQUIRE(cuMemcpyDtoDAsync_v2(device_output, device_left, sizeof(left_values), stream) ==
                        CUDA_SUCCESS,
                    127);
    while (mf_cuda_provider_test_pending_count_v1() != UINT32_C(0)) {
      MF_TEST_REQUIRE(cuEventQuery(transient_event) == CUDA_SUCCESS, 128);
      (void)sched_yield();
    }
  }
  atomic_store_explicit(&fixture.persistent_status, UINT32_MAX, memory_order_release);
  MF_TEST_REQUIRE(mf_cuda_provider_test_async_error_count_v1() == pending_capacity &&
                      cuStreamDestroy_v2(stream) == CUDA_ERROR_CONTEXT_IS_DESTROYED &&
                      mf_cuda_provider_test_async_error_count_v1() == UINT32_C(0) &&
                      cuEventDestroy_v2(transient_event) == CUDA_SUCCESS &&
                      cuStreamCreate(&stream, CU_STREAM_DEFAULT) == CUDA_SUCCESS &&
                      cuMemcpyDtoDAsync_v2(device_output, device_left, sizeof(left_values),
                                           stream) == CUDA_SUCCESS &&
                      cuStreamSynchronize(stream) == CUDA_SUCCESS,
                  129);
  transient_event = (CUevent)0;

  atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
  MF_TEST_REQUIRE(cuMemcpyDtoDAsync_v2(device_copy, device_left, sizeof(left_values), stream) ==
                      CUDA_SUCCESS,
                  97);
  (void)memset(&release_args, 0, sizeof(release_args));
  release_args.kind = MF_CUDA_RELEASE_MEMORY;
  release_args.memory = device_copy;
  release_args.context = context;
  release_args.result = CUDA_ERROR_UNKNOWN;
  atomic_init(&release_args.started, UINT32_C(0));
  atomic_init(&release_args.finished, UINT32_C(0));
  MF_TEST_REQUIRE(pthread_create(&release_thread, (const pthread_attr_t*)0, mf_cuda_release_thread,
                                 &release_args) == 0,
                  98);
  while (atomic_load_explicit(&release_args.started, memory_order_acquire) == UINT32_C(0)) {
    (void)sched_yield();
  }
  async_index = atomic_load_explicit(&release_args.finished, memory_order_acquire);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
  MF_TEST_REQUIRE(pthread_join(release_thread, (void**)0) == 0 && async_index == UINT32_C(0) &&
                      release_args.result == CUDA_SUCCESS &&
                      cuCtxSynchronize() == CUDA_SUCCESS &&
                      mf_cuda_provider_test_pending_count_v1() == UINT32_C(0),
                  99);
  device_copy = (CUdeviceptr)0;

  interior_output = device_output + sizeof(uint32_t);
  interior_left = device_left + sizeof(uint32_t);
  interior_right = device_right + sizeof(uint32_t);
  parameters[0] = &interior_output;
  parameters[1] = &interior_left;
  parameters[2] = &interior_right;
  parameters[3] = &interior_element_count;
  MF_TEST_REQUIRE(
      cuMemcpyHtoD_v2(device_output, zero_values, sizeof(zero_values)) == CUDA_SUCCESS &&
          cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), interior_element_count,
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), stream, parameters,
                         (void**)0) == CUDA_SUCCESS &&
          cuStreamSynchronize(stream) == CUDA_SUCCESS &&
          cuMemcpyDtoH_v2(output_values, device_output, sizeof(output_values)) == CUDA_SUCCESS &&
          output_values[0] == UINT32_C(0),
      150);
  for (count = 1; count < (int)element_count; ++count) {
    MF_TEST_REQUIRE(output_values[count] == left_values[count] + right_values[count], 151);
  }
  interior_output = device_output + UINT64_C(1);
  MF_TEST_REQUIRE(cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 interior_element_count, UINT32_C(1), UINT32_C(1), UINT32_C(0),
                                 stream, parameters, (void**)0) == CUDA_ERROR_INVALID_VALUE,
                  152);
  interior_output = device_output + sizeof(uint32_t);
  parameters[3] = &element_count;
  MF_TEST_REQUIRE(cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), element_count,
                                 UINT32_C(1), UINT32_C(1), UINT32_C(0), stream, parameters,
                                 (void**)0) == CUDA_ERROR_INVALID_VALUE,
                  153);
  parameters[0] = &device_output;
  parameters[1] = &device_left;
  parameters[2] = &device_right;
  parameters[3] = &element_count;
  argument_register_calls =
      atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed);

  atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
  MF_TEST_REQUIRE(cuLaunchKernel(function, UINT32_C(1), UINT32_C(2), UINT32_C(1), UINT32_C(2),
                                 UINT32_C(2), UINT32_C(1), UINT32_C(0), stream, parameters,
                                 (void**)0) == CUDA_SUCCESS,
                  100);
  (void)memset(&release_args, 0, sizeof(release_args));
  release_args.kind = MF_CUDA_RELEASE_MODULE;
  release_args.module = module;
  release_args.result = CUDA_ERROR_UNKNOWN;
  atomic_init(&release_args.started, UINT32_C(0));
  atomic_init(&release_args.finished, UINT32_C(0));
  MF_TEST_REQUIRE(pthread_create(&release_thread, (const pthread_attr_t*)0, mf_cuda_release_thread,
                                 &release_args) == 0,
                  101);
  while (atomic_load_explicit(&release_args.started, memory_order_acquire) == UINT32_C(0)) {
    (void)sched_yield();
  }
  async_index = atomic_load_explicit(&release_args.finished, memory_order_acquire);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
  MF_TEST_REQUIRE(
      pthread_join(release_thread, (void**)0) == 0 && async_index == UINT32_C(0) &&
          release_args.result == CUDA_SUCCESS &&
          mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARGUMENT_BLOCK) == UINT32_C(0) &&
          atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed) ==
              argument_register_calls &&
          atomic_load_explicit(&fixture.argument_release_calls, memory_order_relaxed) ==
              argument_register_calls,
      102);
  module = (CUmodule)0;
  function = (CUfunction)0;
  MF_TEST_REQUIRE(
      cuStreamDestroy_v2(stream) == CUDA_SUCCESS &&
          cuStreamQuery(stream) == CUDA_ERROR_INVALID_HANDLE &&
          cuEventDestroy_v2(event) == CUDA_SUCCESS && cuMemFree_v2(device_output) == CUDA_SUCCESS &&
          cuMemFree_v2(device_right) == CUDA_SUCCESS && cuMemFree_v2(device_left) == CUDA_SUCCESS &&
          cuCtxDestroy_v2(context) == CUDA_SUCCESS &&
          atomic_load_explicit(&fixture.live_contexts, memory_order_relaxed) == UINT32_C(0) &&
          atomic_load_explicit(&fixture.context_acquire_calls, memory_order_relaxed) ==
              atomic_load_explicit(&fixture.context_release_calls, memory_order_relaxed),
      15);
  context = (CUcontext)0;
  module = (CUmodule)0;
  function = (CUfunction)0;
  stream = (CUstream)0;
  event = (CUevent)0;
  device_left = (CUdeviceptr)0;
  device_right = (CUdeviceptr)0;
  device_output = (CUdeviceptr)0;
  MF_TEST_REQUIRE(cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_left, sizeof(left_values)) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_right, sizeof(right_values)) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_output, sizeof(output_values)) == CUDA_SUCCESS &&
                      cuModuleLoadData(&module, ptx) == CUDA_SUCCESS &&
                      cuModuleGetFunction(&function, module, "add_u32") == CUDA_SUCCESS &&
                      cuStreamCreate(&stream, CU_STREAM_DEFAULT) == CUDA_SUCCESS &&
                      cuEventCreate(&event, CU_EVENT_DEFAULT) == CUDA_SUCCESS &&
                      cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), element_count,
                                     UINT32_C(1), UINT32_C(1), UINT32_C(0), stream, parameters,
                                     (void**)0) == CUDA_SUCCESS &&
                      cuStreamSynchronize(stream) == CUDA_SUCCESS,
                  16);
  MF_TEST_REQUIRE(cuCtxDestroy_v2(context) == CUDA_SUCCESS, 138);
  MF_TEST_REQUIRE(cuModuleUnload(module) == CUDA_ERROR_INVALID_HANDLE, 139);
  MF_TEST_REQUIRE(cuMemFree_v2(device_left) == CUDA_ERROR_INVALID_CONTEXT, 140);
  MF_TEST_REQUIRE(cuEventQuery(event) == CUDA_ERROR_INVALID_HANDLE, 141);
  MF_TEST_REQUIRE(atomic_load_explicit(&fixture.argument_release_calls, memory_order_relaxed) ==
                      argument_register_calls + UINT32_C(1),
                  142);
  MF_TEST_REQUIRE(mf_test_active_object_count(&fixture) == UINT32_C(0), 143);

  mf_cuda_provider_test_reset_v1();
  context = (CUcontext)0;
  module = (CUmodule)0;
  function = (CUfunction)0;
  device_left = (CUdeviceptr)0;
  device_right = (CUdeviceptr)0;
  device_output = (CUdeviceptr)0;
  {
    mf_client_kernel_request_v1* request =
        (mf_client_kernel_request_v1*)matmul_request_payload;
    uint32_t descriptor_index = UINT32_C(0);
    mf_client_kernel_request_init_v1(
        request, MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
        MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
        MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
        sizeof(matmul_request_payload));
    matmul_request_payload[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
    for (descriptor_index = UINT32_C(0); descriptor_index < 11U; ++descriptor_index) {
      matmul_parameters[descriptor_index + 3U] = &matmul_descriptor[descriptor_index];
    }
    matmul_descriptor[0] = UINT32_C(4);
    matmul_descriptor[1] = UINT32_C(0);
    matmul_descriptor[2] = UINT32_C(0);
    matmul_descriptor[3] = UINT32_C(2);
    matmul_descriptor[4] = UINT32_C(2);
    matmul_descriptor[5] = UINT32_C(2);
    matmul_descriptor[6] = UINT32_C(2);
    matmul_descriptor[7] = UINT32_C(2);
    matmul_descriptor[8] = UINT32_C(2);
    matmul_descriptor[9] = UINT32_C(0x3f800000);
    matmul_descriptor[10] = UINT32_C(0);
    MF_TEST_REQUIRE(
        setenv("CUDA_VISIBLE_DEVICES", "0", 1) == 0 &&
            mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
            cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
            cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
            cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&device_left, sizeof(left_values)) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&device_right, sizeof(right_values)) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&device_output, sizeof(output_values)) == CUDA_SUCCESS &&
            cuModuleLoadData(&module, matmul_request_payload) == CUDA_SUCCESS &&
            cuModuleGetFunction(&function, module, "metaflux_cublas_sgemm_f32") == CUDA_SUCCESS,
        118);
    matmul_parameters[0] = &device_output;
    matmul_parameters[1] = &device_left;
    matmul_parameters[2] = &device_right;
    MF_TEST_REQUIRE(
        cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                       UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, matmul_parameters,
                       (void**)0) == CUDA_SUCCESS,
        119);
    MF_TEST_REQUIRE(cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS, 120);
    MF_TEST_REQUIRE(mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_MODULE) == UINT32_C(1),
                    121);
    MF_TEST_REQUIRE(mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARTIFACT) == UINT32_C(1),
                    122);
    materialized_module_id = mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_MODULE);
    materialized_artifact_id = mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_ARTIFACT);
    MF_TEST_REQUIRE(materialized_module_id != UINT64_C(0) && materialized_artifact_id != UINT64_C(0),
                    128);
    matmul_descriptor[0] = UINT32_C(4);
    matmul_descriptor[1] = UINT32_C(1);
    matmul_descriptor[2] = UINT32_C(0);
    matmul_descriptor[3] = UINT32_C(2);
    matmul_descriptor[4] = UINT32_C(2);
    matmul_descriptor[5] = UINT32_C(3);
    matmul_descriptor[6] = UINT32_C(3);
    matmul_descriptor[7] = UINT32_C(3);
    matmul_descriptor[8] = UINT32_C(2);
    matmul_descriptor[9] = UINT32_C(0x3f800000);
    matmul_descriptor[10] = UINT32_C(0);
    atomic_store_explicit(&fixture.fail_next_kernel_request_register, UINT32_C(1),
                          memory_order_release);
    MF_TEST_REQUIRE(
        cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                       UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, matmul_parameters,
                       (void**)0) == CUDA_ERROR_UNKNOWN &&
            atomic_load_explicit(&fixture.fail_next_kernel_request_register,
                                 memory_order_acquire) == UINT32_C(0) &&
            mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_MODULE) == UINT32_C(1) &&
            mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARTIFACT) == UINT32_C(1) &&
            mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_MODULE) == materialized_module_id &&
            mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_ARTIFACT) == materialized_artifact_id,
        129);
    MF_TEST_REQUIRE(
        cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                       UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, matmul_parameters,
                       (void**)0) == CUDA_SUCCESS,
        123);
    MF_TEST_REQUIRE(cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS, 124);
    MF_TEST_REQUIRE(mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_MODULE) == UINT32_C(1),
                    125);
    MF_TEST_REQUIRE(mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARTIFACT) == UINT32_C(1),
                    126);
    MF_TEST_REQUIRE(
        mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_MODULE) != materialized_module_id &&
            mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_ARTIFACT) != materialized_artifact_id,
        130);
    materialized_module_id = mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_MODULE);
    materialized_artifact_id = mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_ARTIFACT);
    matmul_descriptor[0] = UINT32_C(4);
    matmul_descriptor[1] = UINT32_C(0);
    matmul_descriptor[2] = UINT32_C(0);
    matmul_descriptor[3] = UINT32_C(2);
    matmul_descriptor[4] = UINT32_C(2);
    matmul_descriptor[5] = UINT32_C(2);
    matmul_descriptor[6] = UINT32_C(2);
    matmul_descriptor[7] = UINT32_C(2);
    matmul_descriptor[8] = UINT32_C(2);
    matmul_descriptor[9] = UINT32_C(0x3f800000);
    matmul_descriptor[10] = UINT32_C(0);
    atomic_store_explicit(&fixture.fail_next_module_load, UINT32_C(1), memory_order_release);
    MF_TEST_REQUIRE(
        cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                       UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, matmul_parameters,
                       (void**)0) == CUDA_ERROR_UNKNOWN &&
            atomic_load_explicit(&fixture.fail_next_module_load, memory_order_acquire) ==
                UINT32_C(0) &&
            mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_MODULE) == UINT32_C(1) &&
            mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARTIFACT) == UINT32_C(1) &&
            mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_MODULE) == materialized_module_id &&
            mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_ARTIFACT) == materialized_artifact_id,
        131);
    MF_TEST_REQUIRE(
        cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                       UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, matmul_parameters,
                       (void**)0) == CUDA_SUCCESS &&
            cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
            mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_MODULE) == UINT32_C(1) &&
            mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARTIFACT) == UINT32_C(1) &&
            mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_MODULE) != materialized_module_id &&
            mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_ARTIFACT) != materialized_artifact_id,
        132);
    materialized_module_id = mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_MODULE);
    materialized_artifact_id = mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_ARTIFACT);
    MF_TEST_REQUIRE(
        cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                       UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, matmul_parameters,
                       (void**)0) == CUDA_SUCCESS &&
            cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
            mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_MODULE) == materialized_module_id &&
            mf_test_active_kind_id(&fixture, MF_TEST_OBJECT_ARTIFACT) == materialized_artifact_id,
        133);
    MF_TEST_REQUIRE(
        cuModuleUnload(module) == CUDA_SUCCESS && cuMemFree_v2(device_output) == CUDA_SUCCESS &&
            cuMemFree_v2(device_right) == CUDA_SUCCESS && cuMemFree_v2(device_left) == CUDA_SUCCESS &&
            cuCtxDestroy_v2(context) == CUDA_SUCCESS &&
            mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_MODULE) == UINT32_C(0) &&
            mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARTIFACT) == UINT32_C(0),
        127);
  }
  {
    /* Test FP16/BF16 and extended opcodes 47 through 61 */
    uint8_t payload_buf[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U] = {0};
    mf_client_kernel_request_v1* req = (mf_client_kernel_request_v1*)payload_buf;
    CUdeviceptr dev_out = 0, dev_in1 = 0, dev_in2 = 0, dev_in3 = 0;
    CUcontext test_ctx = 0;
    CUmodule test_mod = 0;
    CUfunction test_func = 0;
    uint32_t count_val = 4;
    uint32_t desc_matmul[11] = {4, 0, 0, 2, 2, 2, 2, 2, 2, 0x3f800000, 0};
    uint32_t desc_sdpa[8] = {1, 1, 4, 4, 4, 0, 0x3f800000, 0};
    uint32_t desc_rope[4] = {1, 4, 1, 4};
    uint32_t desc_layernorm[3] = {2, 4, 0x3c000000};
    uint32_t desc_rmsnorm[3] = {2, 4, 0x3c000000};
    uint32_t op_code = 0;

    mf_cuda_provider_test_reset_v1();
    MF_TEST_REQUIRE(
        setenv("CUDA_VISIBLE_DEVICES", "0", 1) == 0 &&
            mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
            cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
            cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
            cuCtxCreate_v2(&test_ctx, UINT32_C(0), device) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&dev_out, 64) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&dev_in1, 64) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&dev_in2, 64) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&dev_in3, 64) == CUDA_SUCCESS,
        250);

    for (op_code = 47; op_code <= 61; ++op_code) {
      void* launch_params[14] = {0};
      uint32_t i = 0;
      mf_client_kernel_request_init_v1(
          req, MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
          op_code,
          MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
          sizeof(payload_buf));
      payload_buf[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);

      const char* func_name = "test_op_func";
      if (op_code == 51) {
        func_name = "metaflux_cublas_hgemm_bf16";
      }

      MF_TEST_REQUIRE(cuModuleLoadData(&test_mod, payload_buf) == CUDA_SUCCESS, 251);
      MF_TEST_REQUIRE(cuModuleGetFunction(&test_func, test_mod, func_name) == CUDA_SUCCESS, 252);

      if (op_code == 47 || op_code == 48 || op_code == 49 || op_code == 50) {
        /* Elementwise ADD / MUL (F16 / BF16) */
        launch_params[0] = &dev_out;
        launch_params[1] = &dev_in1;
        launch_params[2] = &dev_in2;
        launch_params[3] = &count_val;
      } else if (op_code == 51) {
        /* MATMUL BF16 */
        launch_params[0] = &dev_out;
        launch_params[1] = &dev_in1;
        launch_params[2] = &dev_in2;
        for (i = 0; i < 11; ++i) {
          launch_params[3 + i] = &desc_matmul[i];
        }
      } else if (op_code == 52 || op_code == 53 || op_code == 54) {
        /* SDPA (F32 / F16 / BF16) */
        launch_params[0] = &dev_out;
        launch_params[1] = &dev_in1;
        launch_params[2] = &dev_in2;
        launch_params[3] = &dev_in3;
        for (i = 0; i < 8; ++i) {
          launch_params[4 + i] = &desc_sdpa[i];
        }
      } else if (op_code == 55 || op_code == 56 || op_code == 57) {
        /* ROPE (F32 / F16 / BF16) */
        launch_params[0] = &dev_out;
        launch_params[1] = &dev_in1;
        launch_params[2] = &dev_in2;
        launch_params[3] = &dev_in3;
        for (i = 0; i < 4; ++i) {
          launch_params[4 + i] = &desc_rope[i];
        }
      } else if (op_code == 58 || op_code == 59) {
        /* LayerNorm (F16 / BF16) */
        launch_params[0] = &dev_out;
        launch_params[1] = &dev_in1;
        launch_params[2] = &dev_in2;
        launch_params[3] = &dev_in3;
        for (i = 0; i < 3; ++i) {
          launch_params[4 + i] = &desc_layernorm[i];
        }
      } else if (op_code == 60 || op_code == 61) {
        /* RMSNorm (F16 / BF16) */
        launch_params[0] = &dev_out;
        launch_params[1] = &dev_in1;
        launch_params[2] = &dev_in2;
        for (i = 0; i < 3; ++i) {
          launch_params[3 + i] = &desc_rmsnorm[i];
        }
      }

      MF_TEST_REQUIRE(
          cuLaunchKernel(test_func, 1, 1, 1, 8, 8, 1, 0, (CUstream)0, launch_params, (void**)0) ==
              CUDA_SUCCESS,
          253);
      MF_TEST_REQUIRE(cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS, 254);
      MF_TEST_REQUIRE(cuModuleUnload(test_mod) == CUDA_SUCCESS, 255);
    }

    /* Test alignment check: 2-byte aligned vs 1-byte misaligned for FP16 opcode 47 */
    {
      void* align_params[4] = {0};
      CUdeviceptr misaligned_out = dev_out + 1;
      CUdeviceptr half_aligned_out = dev_out + 2;

      mf_client_kernel_request_init_v1(
          req, MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
          MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F16_V1,
          MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
          sizeof(payload_buf));
      payload_buf[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);

      MF_TEST_REQUIRE(cuModuleLoadData(&test_mod, payload_buf) == CUDA_SUCCESS, 256);
      MF_TEST_REQUIRE(cuModuleGetFunction(&test_func, test_mod, "test_align_func") == CUDA_SUCCESS, 257);

      /* Odd byte offset should fail for half precision (requires 2-byte alignment) */
      align_params[0] = &misaligned_out;
      align_params[1] = &dev_in1;
      align_params[2] = &dev_in2;
      align_params[3] = &count_val;
      MF_TEST_REQUIRE(
          cuLaunchKernel(test_func, 1, 1, 1, 8, 8, 1, 0, (CUstream)0, align_params, (void**)0) ==
              CUDA_ERROR_INVALID_VALUE,
          258);

      /* 2-byte aligned offset (dev_out + 2) should succeed for FP16 */
      align_params[0] = &half_aligned_out;
      MF_TEST_REQUIRE(
          cuLaunchKernel(test_func, 1, 1, 1, 8, 8, 1, 0, (CUstream)0, align_params, (void**)0) ==
              CUDA_SUCCESS,
          259);
      MF_TEST_REQUIRE(cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS, 260);
      MF_TEST_REQUIRE(cuModuleUnload(test_mod) == CUDA_SUCCESS, 261);
    }

    MF_TEST_REQUIRE(cuMemFree_v2(dev_in3) == CUDA_SUCCESS &&
                        cuMemFree_v2(dev_in2) == CUDA_SUCCESS &&
                        cuMemFree_v2(dev_in1) == CUDA_SUCCESS &&
                        cuMemFree_v2(dev_out) == CUDA_SUCCESS &&
                        cuCtxDestroy_v2(test_ctx) == CUDA_SUCCESS,
                    262);
  }
  context = (CUcontext)0;
  module = (CUmodule)0;
  function = (CUfunction)0;
  device_left = (CUdeviceptr)0;
  device_right = (CUdeviceptr)0;
  device_output = (CUdeviceptr)0;
  argument_register_calls =
      atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed);

  mf_cuda_provider_test_reset_v1();
  context = (CUcontext)0;
  module = (CUmodule)0;
  function = (CUfunction)0;
  stream = (CUstream)0;
  device_left = (CUdeviceptr)0;
  device_right = (CUdeviceptr)0;
  device_output = (CUdeviceptr)0;
  MF_TEST_REQUIRE(
          setenv("CUDA_VISIBLE_DEVICES", "0", 1) == 0 &&
          mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
          cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
          mf_cuda_provider_test_process_view_revision_v1() == UINT64_C(2) &&
          cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
          cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
          cuMemAlloc_v2(&device_left, sizeof(left_values)) == CUDA_SUCCESS &&
          cuMemAlloc_v2(&device_right, sizeof(right_values)) == CUDA_SUCCESS &&
          cuMemAlloc_v2(&device_output, sizeof(output_values)) == CUDA_SUCCESS &&
          cuModuleLoadData(&module, ptx) == CUDA_SUCCESS &&
          cuModuleGetFunction(&function, module, "add_u32") == CUDA_SUCCESS &&
          cuStreamCreate(&stream, CU_STREAM_DEFAULT) == CUDA_SUCCESS &&
          cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), element_count,
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), stream, parameters,
                         (void**)0) == CUDA_SUCCESS &&
          cuStreamSynchronize(stream) == CUDA_SUCCESS &&
          atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed) ==
              argument_register_calls + UINT32_C(1) &&
          mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARGUMENT_BLOCK) == UINT32_C(1),
      116);
  mf_cuda_provider_test_reset_v1();
  MF_TEST_REQUIRE(atomic_load_explicit(&fixture.argument_release_calls, memory_order_relaxed) ==
                          argument_register_calls + UINT32_C(1) &&
                      mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARGUMENT_BLOCK) ==
                          UINT32_C(0),
                  117);
  context = (CUcontext)0;
  module = (CUmodule)0;
  function = (CUfunction)0;
  stream = (CUstream)0;
  device_left = (CUdeviceptr)0;
  device_right = (CUdeviceptr)0;
  device_output = (CUdeviceptr)0;

  /* Stream priority and CUDA Graph capture, instantiation, replay, and
     reference-counted user object lifecycle via cuGetProcAddress_v2. */
  {
    typedef CUresult (*mf_stream_create_prio_fn)(CUstream*, unsigned int, int);
    typedef CUresult (*mf_stream_get_prio_fn)(CUstream, int*);
    typedef CUresult (*mf_stream_begin_capture_fn)(CUstream, CUstreamCaptureMode);
    typedef CUresult (*mf_stream_end_capture_fn)(CUstream, CUgraph*);
    typedef CUresult (*mf_stream_get_capture_info_v2_fn)(CUstream, CUstreamCaptureStatus*,
                                                         cuuint64_t*, CUgraph*, const CUgraphNode**,
                                                         size_t*);
    typedef CUresult (*mf_stream_get_capture_info_v3_fn)(CUstream, CUstreamCaptureStatus*,
                                                         cuuint64_t*, CUgraph*, const CUgraphNode**,
                                                         const CUgraphEdgeData**, size_t*);
    typedef CUresult (*mf_graph_get_nodes_fn)(CUgraph, CUgraphNode*, size_t*);
    typedef CUresult (*mf_graph_launch_fn)(CUgraphExec, CUstream);
    typedef CUresult (*mf_graph_destroy_fn)(CUgraph);
    typedef CUresult (*mf_graph_exec_destroy_fn)(CUgraphExec);

    void* fn_ptr = (void*)0;
    CUdriverProcAddressQueryResult qres = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    mf_stream_create_prio_fn fn_stream_create_prio = (mf_stream_create_prio_fn)0;
    mf_stream_get_prio_fn fn_stream_get_prio = (mf_stream_get_prio_fn)0;
    mf_stream_begin_capture_fn fn_begin_capture = (mf_stream_begin_capture_fn)0;
    mf_stream_end_capture_fn fn_end_capture = (mf_stream_end_capture_fn)0;
    mf_stream_get_capture_info_v2_fn fn_capture_info_v2 = (mf_stream_get_capture_info_v2_fn)0;
    mf_stream_get_capture_info_v3_fn fn_capture_info_v3 = (mf_stream_get_capture_info_v3_fn)0;
    mf_graph_get_nodes_fn fn_graph_get_nodes = (mf_graph_get_nodes_fn)0;
    mf_graph_launch_fn fn_graph_launch = (mf_graph_launch_fn)0;
    mf_graph_destroy_fn fn_graph_destroy = (mf_graph_destroy_fn)0;
    mf_graph_exec_destroy_fn fn_graph_exec_destroy = (mf_graph_exec_destroy_fn)0;
    CUstream cap_stream = (CUstream)0;
    int prio = -1;
    CUstreamCaptureStatus cap_status = CU_STREAM_CAPTURE_STATUS_NONE;
    cuuint64_t cap_id = UINT64_C(0);
    CUgraph cap_graph_peek = (CUgraph)0;
    CUgraph captured_graph = (CUgraph)0;
    CUgraphExec graph_exec = (CUgraphExec)0;
    CUDA_GRAPH_INSTANTIATE_PARAMS inst_params;
    CUuserObject user_obj = (CUuserObject)0;
    uint32_t user_obj_destroyed = UINT32_C(0);
    size_t node_count = (size_t)0;
    uint32_t graph_left[4] = {10U, 20U, 30U, 40U};
    uint32_t graph_right[4] = {1U, 2U, 3U, 4U};
    uint32_t graph_out[4] = {0U, 0U, 0U, 0U};
    uint32_t graph_copy[4] = {0U, 0U, 0U, 0U};
    unsigned int graph_count = UINT32_C(4);
    void* graph_parameters[4] = {&device_output, &device_left, &device_right, &graph_count};

    mf_cuda_provider_test_reset_v1();
    MF_TEST_REQUIRE(mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
                        cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
                        cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                        cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&device_left, sizeof(graph_left)) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&device_right, sizeof(graph_right)) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&device_output, sizeof(graph_out)) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&device_copy, sizeof(graph_copy)) == CUDA_SUCCESS &&
                        cuModuleLoadData(&module, ptx) == CUDA_SUCCESS &&
                        cuModuleGetFunction(&function, module, "add_u32") == CUDA_SUCCESS,
                    140);

    MF_TEST_REQUIRE(cuGetProcAddress_v2("cuStreamCreateWithPriority", &fn_ptr, 12000, UINT64_C(0),
                                        &qres) == CUDA_SUCCESS &&
                        qres == CU_GET_PROC_ADDRESS_SUCCESS && fn_ptr != (void*)0,
                    141);
    fn_stream_create_prio = __extension__((mf_stream_create_prio_fn)fn_ptr);
    MF_TEST_REQUIRE(cuGetProcAddress_v2("cuStreamGetPriority", &fn_ptr, 12000, UINT64_C(0),
                                        &qres) == CUDA_SUCCESS &&
                        qres == CU_GET_PROC_ADDRESS_SUCCESS && fn_ptr != (void*)0,
                    142);
    fn_stream_get_prio = __extension__((mf_stream_get_prio_fn)fn_ptr);
    MF_TEST_REQUIRE(cuGetProcAddress_v2("cuStreamBeginCapture", &fn_ptr, 12000, UINT64_C(0),
                                        &qres) == CUDA_SUCCESS &&
                        qres == CU_GET_PROC_ADDRESS_SUCCESS && fn_ptr != (void*)0,
                    143);
    fn_begin_capture = __extension__((mf_stream_begin_capture_fn)fn_ptr);
    MF_TEST_REQUIRE(cuGetProcAddress_v2("cuStreamEndCapture", &fn_ptr, 12000, UINT64_C(0),
                                        &qres) == CUDA_SUCCESS &&
                        qres == CU_GET_PROC_ADDRESS_SUCCESS && fn_ptr != (void*)0,
                    144);
    fn_end_capture = __extension__((mf_stream_end_capture_fn)fn_ptr);
    MF_TEST_REQUIRE(cuGetProcAddress_v2("cuStreamGetCaptureInfo", &fn_ptr, 11030, UINT64_C(0),
                                        &qres) == CUDA_SUCCESS &&
                        qres == CU_GET_PROC_ADDRESS_SUCCESS && fn_ptr != (void*)0,
                    145);
    fn_capture_info_v2 = __extension__((mf_stream_get_capture_info_v2_fn)fn_ptr);
    MF_TEST_REQUIRE(cuGetProcAddress_v2("cuStreamGetCaptureInfo", &fn_ptr, 12030, UINT64_C(0),
                                        &qres) == CUDA_SUCCESS &&
                        qres == CU_GET_PROC_ADDRESS_SUCCESS && fn_ptr != (void*)0,
                    146);
    fn_capture_info_v3 = __extension__((mf_stream_get_capture_info_v3_fn)fn_ptr);
    MF_TEST_REQUIRE(cuGetProcAddress_v2("cuGraphGetNodes", &fn_ptr, 12000, UINT64_C(0), &qres) ==
                            CUDA_SUCCESS &&
                        qres == CU_GET_PROC_ADDRESS_SUCCESS && fn_ptr != (void*)0,
                    147);
    fn_graph_get_nodes = __extension__((mf_graph_get_nodes_fn)fn_ptr);
    MF_TEST_REQUIRE(cuGetProcAddress_v2("cuGraphLaunch", &fn_ptr, 12000, UINT64_C(0), &qres) ==
                            CUDA_SUCCESS &&
                        qres == CU_GET_PROC_ADDRESS_SUCCESS && fn_ptr != (void*)0,
                    148);
    fn_graph_launch = __extension__((mf_graph_launch_fn)fn_ptr);
    MF_TEST_REQUIRE(cuGetProcAddress_v2("cuGraphDestroy", &fn_ptr, 12000, UINT64_C(0), &qres) ==
                            CUDA_SUCCESS &&
                        qres == CU_GET_PROC_ADDRESS_SUCCESS && fn_ptr != (void*)0,
                    149);
    fn_graph_destroy = __extension__((mf_graph_destroy_fn)fn_ptr);
    MF_TEST_REQUIRE(cuGetProcAddress_v2("cuGraphExecDestroy", &fn_ptr, 12000, UINT64_C(0), &qres) ==
                            CUDA_SUCCESS &&
                        qres == CU_GET_PROC_ADDRESS_SUCCESS && fn_ptr != (void*)0,
                    150);
    fn_graph_exec_destroy = __extension__((mf_graph_exec_destroy_fn)fn_ptr);

    MF_TEST_REQUIRE(fn_stream_create_prio(&cap_stream, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                        cap_stream != (CUstream)0 &&
                        fn_stream_get_prio(cap_stream, &prio) == CUDA_SUCCESS && prio == 0,
                    151);
    MF_TEST_REQUIRE(fn_begin_capture((CUstream)0, CU_STREAM_CAPTURE_MODE_GLOBAL) ==
                        CUDA_ERROR_STREAM_CAPTURE_IMPLICIT,
                    152);
    MF_TEST_REQUIRE(cuMemcpyHtoD_v2(device_left, graph_left, sizeof(graph_left)) == CUDA_SUCCESS &&
                        cuMemcpyHtoD_v2(device_right, graph_right, sizeof(graph_right)) ==
                            CUDA_SUCCESS &&
                        cuMemcpyHtoD_v2(device_output, graph_out, sizeof(graph_out)) ==
                            CUDA_SUCCESS &&
                        cuMemcpyHtoD_v2(device_copy, graph_copy, sizeof(graph_copy)) ==
                            CUDA_SUCCESS,
                    153);

    MF_TEST_REQUIRE(fn_begin_capture(cap_stream, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS &&
                        cuStreamIsCapturing(cap_stream, &cap_status) == CUDA_SUCCESS &&
                        cap_status == CU_STREAM_CAPTURE_STATUS_ACTIVE &&
                        fn_capture_info_v2(cap_stream, &cap_status, &cap_id, &cap_graph_peek,
                                           (const CUgraphNode**)0, (size_t*)0) == CUDA_SUCCESS &&
                        cap_status == CU_STREAM_CAPTURE_STATUS_ACTIVE && cap_id != UINT64_C(0) &&
                        cap_graph_peek != (CUgraph)0 &&
                        fn_capture_info_v3(cap_stream, &cap_status, &cap_id, &cap_graph_peek,
                                           (const CUgraphNode**)0, (const CUgraphEdgeData**)0,
                                           (size_t*)0) == CUDA_SUCCESS &&
                        cap_status == CU_STREAM_CAPTURE_STATUS_ACTIVE &&
                        cuStreamSynchronize(cap_stream) == CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED,
                    154);

    MF_TEST_REQUIRE(cuUserObjectCreate(&user_obj, &user_obj_destroyed, mf_test_user_object_destroy,
                                       1U, 0U) == CUDA_SUCCESS &&
                        cuGraphRetainUserObject(cap_graph_peek, user_obj, 1U, 1U) == CUDA_SUCCESS &&
                        user_obj_destroyed == UINT32_C(0),
                    155);

    MF_TEST_REQUIRE(cuLaunchKernel(function, UINT32_C(1), UINT32_C(1), UINT32_C(1), graph_count,
                                   UINT32_C(1), UINT32_C(1), UINT32_C(0), cap_stream,
                                   graph_parameters, (void**)0) == CUDA_SUCCESS &&
                        cuMemcpyDtoDAsync_v2(device_copy, device_output, sizeof(graph_out),
                                             cap_stream) == CUDA_SUCCESS &&
                        fn_end_capture(cap_stream, &captured_graph) == CUDA_SUCCESS &&
                        captured_graph != (CUgraph)0 &&
                        cuStreamIsCapturing(cap_stream, &cap_status) == CUDA_SUCCESS &&
                        cap_status == CU_STREAM_CAPTURE_STATUS_NONE &&
                        fn_graph_get_nodes(captured_graph, (CUgraphNode*)0, &node_count) ==
                            CUDA_SUCCESS &&
                        node_count == (size_t)2,
                    156);

    /* Capture must NOT have executed the kernel yet. */
    MF_TEST_REQUIRE(cuMemcpyDtoH_v2(graph_copy, device_copy, sizeof(graph_copy)) == CUDA_SUCCESS &&
                        graph_copy[0] == 0U && graph_copy[3] == 0U,
                    157);

    (void)memset(&inst_params, 0, sizeof(inst_params));
    MF_TEST_REQUIRE(cuGraphInstantiateWithParams(&graph_exec, captured_graph, &inst_params) ==
                            CUDA_SUCCESS &&
                        inst_params.result_out == CUDA_GRAPH_INSTANTIATE_SUCCESS &&
                        graph_exec != (CUgraphExec)0 &&
                        fn_graph_destroy(captured_graph) == CUDA_SUCCESS &&
                        user_obj_destroyed == UINT32_C(0),
                    158);

    /* Replay #1 with [10,20,30,40] + [1,2,3,4] -> [11,22,33,44]. */
    MF_TEST_REQUIRE(fn_graph_launch(graph_exec, cap_stream) == CUDA_SUCCESS &&
                        cuStreamSynchronize(cap_stream) == CUDA_SUCCESS &&
                        cuMemcpyDtoH_v2(graph_copy, device_copy, sizeof(graph_copy)) ==
                            CUDA_SUCCESS &&
                        graph_copy[0] == 11U && graph_copy[1] == 22U && graph_copy[2] == 33U &&
                        graph_copy[3] == 44U,
                    159);

    /* Mutate inputs in-place and replay #2: [100,200,300,400] + [5,6,7,8] -> [105,206,307,408]. */
    graph_left[0] = 100U;
    graph_left[1] = 200U;
    graph_left[2] = 300U;
    graph_left[3] = 400U;
    graph_right[0] = 5U;
    graph_right[1] = 6U;
    graph_right[2] = 7U;
    graph_right[3] = 8U;
    MF_TEST_REQUIRE(cuMemcpyHtoD_v2(device_left, graph_left, sizeof(graph_left)) == CUDA_SUCCESS &&
                        cuMemcpyHtoD_v2(device_right, graph_right, sizeof(graph_right)) ==
                            CUDA_SUCCESS &&
                        fn_graph_launch(graph_exec, cap_stream) == CUDA_SUCCESS &&
                        cuStreamSynchronize(cap_stream) == CUDA_SUCCESS &&
                        cuMemcpyDtoH_v2(graph_copy, device_copy, sizeof(graph_copy)) ==
                            CUDA_SUCCESS &&
                        graph_copy[0] == 105U && graph_copy[1] == 206U && graph_copy[2] == 307U &&
                        graph_copy[3] == 408U,
                    160);

    /* Destroying graph_exec releases the last user-object reference and fires destroy callback. */
    MF_TEST_REQUIRE(fn_graph_exec_destroy(graph_exec) == CUDA_SUCCESS &&
                        user_obj_destroyed == UINT32_C(1) &&
                        cuStreamDestroy_v2(cap_stream) == CUDA_SUCCESS &&
                        cuModuleUnload(module) == CUDA_SUCCESS &&
                        cuMemFree_v2(device_copy) == CUDA_SUCCESS &&
                        cuMemFree_v2(device_output) == CUDA_SUCCESS &&
                        cuMemFree_v2(device_right) == CUDA_SUCCESS &&
                        cuMemFree_v2(device_left) == CUDA_SUCCESS &&
                        cuCtxDestroy_v2(context) == CUDA_SUCCESS,
                    161);
    context = (CUcontext)0;
    module = (CUmodule)0;
    function = (CUfunction)0;
    device_left = (CUdeviceptr)0;
    device_right = (CUdeviceptr)0;
    device_output = (CUdeviceptr)0;
    device_copy = (CUdeviceptr)0;
  }

  /* Verify coherent UMA cuMemAllocManaged, zero-copy cuMemHost*, live cuMemGetInfo,
     graduated gap stubs (cuMemcpy/Async, cuMemAdvise, cuMemPrefetchAsync,
     cuMemAllocAsync/cuMemFreeAsync), and arbitrary GEMM alpha/beta. */
  {
    typedef CUresult (*fn_cuMemcpy_t)(CUdeviceptr, CUdeviceptr, size_t);
    typedef CUresult (*fn_cuMemcpyAsync_t)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    typedef CUresult (*fn_cuMemAdvise_t)(CUdeviceptr, size_t, int, CUdevice);
    typedef CUresult (*fn_cuMemPrefetchAsync_t)(CUdeviceptr, size_t, CUdevice, CUstream);
    typedef CUresult (*fn_cuMemAllocAsync_t)(CUdeviceptr*, size_t, CUstream);
    typedef CUresult (*fn_cuMemFreeAsync_t)(CUdeviceptr, CUstream);

    void* sym_memcpy = (void*)0;
    void* sym_memcpy_async = (void*)0;
    void* sym_mem_advise = (void*)0;
    void* sym_mem_prefetch = (void*)0;
    void* sym_mem_alloc_async = (void*)0;
    void* sym_mem_free_async = (void*)0;
    CUdriverProcAddressQueryResult qres = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;

    CUdeviceptr managed_buf = (CUdeviceptr)0;
    CUdeviceptr dev_buf = (CUdeviceptr)0;
    CUdeviceptr async_buf = (CUdeviceptr)0;
    CUdeviceptr pinned_dev = (CUdeviceptr)0;
    CUdeviceptr reg_dev = (CUdeviceptr)0;
    void* pinned_host = (void*)0;
    void* queried_host = (void*)0;
    unsigned int mem_type = UINT32_C(0);
    unsigned int host_flags = UINT32_C(0);
    size_t mem_free = (size_t)0;
    size_t mem_total = (size_t)0;
    CUstream uma_stream = (CUstream)0;
    uint32_t cpu_src[4] = {0x11110001U, 0x22220002U, 0x33330003U, 0x44440004U};
    uint32_t cpu_dst[4] = {0U, 0U, 0U, 0U};
    uint32_t h2h_dst[4] = {0U, 0U, 0U, 0U};
    uint32_t reg_stack[8] = {0U};

    MF_TEST_REQUIRE(cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
                        cuStreamCreate(&uma_stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS,
                    162);

    /* Live cuMemGetInfo reads fixture telemetry (1 GiB total, 0 used). */
    MF_TEST_REQUIRE(cuMemGetInfo((size_t*)0, &mem_total) == CUDA_ERROR_INVALID_VALUE &&
                        cuMemGetInfo(&mem_free, (size_t*)0) == CUDA_ERROR_INVALID_VALUE &&
                        cuMemGetInfo(&mem_free, &mem_total) == CUDA_SUCCESS &&
                        mem_total == (size_t)1073741824ULL && mem_free == mem_total,
                    163);

    /* Coherent UMA cuMemAllocManaged: direct CPU deref + HOST_POINTER + D2D coherence. */
    MF_TEST_REQUIRE(cuMemAllocManaged(&managed_buf, sizeof(cpu_src), UINT32_C(1)) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&dev_buf, sizeof(cpu_src)) == CUDA_SUCCESS &&
                        cuPointerGetAttribute(&queried_host, (CUpointer_attribute)4, managed_buf) ==
                            CUDA_SUCCESS &&
                        queried_host == (void*)(uintptr_t)managed_buf &&
                        cuPointerGetAttribute(&queried_host, (CUpointer_attribute)4, dev_buf) ==
                            CUDA_ERROR_INVALID_VALUE,
                    164);
    /* Directly write through CPU pointer and verify via DtoH and D2D -> pure device -> DtoH. */
    (void)memcpy((void*)(uintptr_t)managed_buf, cpu_src, sizeof(cpu_src));
    MF_TEST_REQUIRE(cuMemcpyDtoH_v2(cpu_dst, managed_buf, sizeof(cpu_dst)) == CUDA_SUCCESS &&
                        memcmp(cpu_dst, cpu_src, sizeof(cpu_src)) == 0 &&
                        cuMemcpyDtoD_v2(dev_buf, managed_buf, sizeof(cpu_src)) == CUDA_SUCCESS &&
                        cuMemcpyDtoH_v2(cpu_dst, dev_buf, sizeof(cpu_dst)) == CUDA_SUCCESS &&
                        memcmp(cpu_dst, cpu_src, sizeof(cpu_src)) == 0,
                    165);

    /* Zero-copy pinned host allocation + queries + host register/unregister. */
    MF_TEST_REQUIRE(cuMemHostAlloc((void**)0, 64U, UINT32_C(0)) == CUDA_ERROR_INVALID_VALUE &&
                        cuMemHostAlloc(&pinned_host, 64U, UINT32_C(0x10)) ==
                            CUDA_ERROR_INVALID_VALUE &&
                        cuMemHostAlloc(&pinned_host, 64U, UINT32_C(0x3)) == CUDA_SUCCESS &&
                        pinned_host != (void*)0 &&
                        (((uintptr_t)pinned_host) & (uintptr_t)4095U) == (uintptr_t)0 &&
                        cuMemHostGetDevicePointer(&pinned_dev, pinned_host, UINT32_C(1)) ==
                            CUDA_ERROR_INVALID_VALUE &&
                        cuMemHostGetDevicePointer(&pinned_dev, pinned_host, UINT32_C(0)) ==
                            CUDA_SUCCESS &&
                        pinned_dev == (CUdeviceptr)(uintptr_t)pinned_host &&
                        cuMemHostGetFlags(&host_flags, pinned_host) == CUDA_SUCCESS &&
                        host_flags == UINT32_C(0x3) &&
                        cuPointerGetAttribute(&mem_type, (CUpointer_attribute)2, pinned_dev) ==
                            CUDA_SUCCESS &&
                        mem_type == UINT32_C(1) &&
                        cuPointerGetAttribute(&queried_host, (CUpointer_attribute)4, pinned_dev) ==
                            CUDA_SUCCESS &&
                        queried_host == pinned_host &&
                        cuMemFree_v2(pinned_dev) == CUDA_ERROR_INVALID_VALUE,
                    166);
    MF_TEST_REQUIRE(cuMemHostRegister((void*)0, 16U, UINT32_C(0)) == CUDA_ERROR_INVALID_VALUE &&
                        cuMemHostRegister(reg_stack, 0U, UINT32_C(0)) == CUDA_ERROR_INVALID_VALUE &&
                        cuMemHostRegister(reg_stack, sizeof(reg_stack), UINT32_C(0x1)) ==
                            CUDA_SUCCESS &&
                        cuMemHostGetFlags(&host_flags, reg_stack) == CUDA_SUCCESS &&
                        host_flags == UINT32_C(0x1) &&
                        cuMemHostGetDevicePointer(&reg_dev, reg_stack, UINT32_C(0)) ==
                            CUDA_SUCCESS &&
                        reg_dev == (CUdeviceptr)(uintptr_t)reg_stack &&
                        cuMemHostUnregister(reg_stack) == CUDA_SUCCESS &&
                        cuMemFreeHost(pinned_host) == CUDA_SUCCESS,
                    167);

    /* Graduated gap stubs via cuGetProcAddress_v2. */
    MF_TEST_REQUIRE(
        cuGetProcAddress_v2("cuMemcpy", &sym_memcpy, 12000, UINT64_C(0), &qres) == CUDA_SUCCESS &&
            qres == CU_GET_PROC_ADDRESS_SUCCESS && sym_memcpy != (void*)0 &&
            cuGetProcAddress_v2("cuMemcpyAsync", &sym_memcpy_async, 12000, UINT64_C(0), &qres) ==
                CUDA_SUCCESS &&
            qres == CU_GET_PROC_ADDRESS_SUCCESS && sym_memcpy_async != (void*)0 &&
            cuGetProcAddress_v2("cuMemAdvise", &sym_mem_advise, 12000, UINT64_C(0), &qres) ==
                CUDA_SUCCESS &&
            qres == CU_GET_PROC_ADDRESS_SUCCESS && sym_mem_advise != (void*)0 &&
            cuGetProcAddress_v2("cuMemPrefetchAsync", &sym_mem_prefetch, 12000, UINT64_C(0),
                                &qres) == CUDA_SUCCESS &&
            qres == CU_GET_PROC_ADDRESS_SUCCESS && sym_mem_prefetch != (void*)0 &&
            cuGetProcAddress_v2("cuMemAllocAsync", &sym_mem_alloc_async, 12000, UINT64_C(0),
                                &qres) == CUDA_SUCCESS &&
            qres == CU_GET_PROC_ADDRESS_SUCCESS && sym_mem_alloc_async != (void*)0 &&
            cuGetProcAddress_v2("cuMemFreeAsync", &sym_mem_free_async, 12000, UINT64_C(0),
                                &qres) == CUDA_SUCCESS &&
            qres == CU_GET_PROC_ADDRESS_SUCCESS && sym_mem_free_async != (void*)0,
        168);

    {
      fn_cuMemcpy_t fn_memcpy = (fn_cuMemcpy_t)0;
      fn_cuMemcpyAsync_t fn_memcpy_async = (fn_cuMemcpyAsync_t)0;
      fn_cuMemAdvise_t fn_mem_advise = (fn_cuMemAdvise_t)0;
      fn_cuMemPrefetchAsync_t fn_mem_prefetch = (fn_cuMemPrefetchAsync_t)0;
      fn_cuMemAllocAsync_t fn_mem_alloc_async = (fn_cuMemAllocAsync_t)0;
      fn_cuMemFreeAsync_t fn_mem_free_async = (fn_cuMemFreeAsync_t)0;
      uint32_t mutated[4] = {9U, 8U, 7U, 6U};
      (void)memcpy(&fn_memcpy, &sym_memcpy, sizeof(fn_memcpy));
      (void)memcpy(&fn_memcpy_async, &sym_memcpy_async, sizeof(fn_memcpy_async));
      (void)memcpy(&fn_mem_advise, &sym_mem_advise, sizeof(fn_mem_advise));
      (void)memcpy(&fn_mem_prefetch, &sym_mem_prefetch, sizeof(fn_mem_prefetch));
      (void)memcpy(&fn_mem_alloc_async, &sym_mem_alloc_async, sizeof(fn_mem_alloc_async));
      (void)memcpy(&fn_mem_free_async, &sym_mem_free_async, sizeof(fn_mem_free_async));

      /* cuMemcpy / cuMemcpyAsync across H2H, H2D, D2D, D2H, and 0-byte no-op. */
      MF_TEST_REQUIRE(
          fn_memcpy((CUdeviceptr)0, (CUdeviceptr)0, (size_t)0) == CUDA_SUCCESS &&
              fn_memcpy((CUdeviceptr)0, dev_buf, sizeof(mutated)) == CUDA_ERROR_INVALID_VALUE &&
              fn_memcpy((CUdeviceptr)(uintptr_t)h2h_dst, (CUdeviceptr)(uintptr_t)mutated,
                        sizeof(mutated)) == CUDA_SUCCESS &&
              memcmp(h2h_dst, mutated, sizeof(mutated)) == 0 &&
              fn_memcpy(dev_buf, (CUdeviceptr)(uintptr_t)mutated, sizeof(mutated)) ==
                  CUDA_SUCCESS &&
              fn_memcpy(managed_buf, dev_buf, sizeof(mutated)) == CUDA_SUCCESS &&
              memcmp((const void*)(uintptr_t)managed_buf, mutated, sizeof(mutated)) == 0 &&
              fn_memcpy_async((CUdeviceptr)(uintptr_t)cpu_dst, dev_buf, sizeof(cpu_dst),
                              uma_stream) == CUDA_SUCCESS &&
              cuStreamSynchronize(uma_stream) == CUDA_SUCCESS &&
              memcmp(cpu_dst, mutated, sizeof(mutated)) == 0,
          169);

      /* cuMemAdvise + cuMemPrefetchAsync validation and success paths. */
      MF_TEST_REQUIRE(
          fn_mem_advise((CUdeviceptr)0, 16U, 1, device) == CUDA_ERROR_INVALID_VALUE &&
              fn_mem_advise(managed_buf, 0U, 1, device) == CUDA_ERROR_INVALID_VALUE &&
              fn_mem_advise(managed_buf, 16U, 0, device) == CUDA_ERROR_INVALID_VALUE &&
              fn_mem_advise(managed_buf, 16U, 7, device) == CUDA_ERROR_INVALID_VALUE &&
              fn_mem_advise(managed_buf, 16U, 3, (CUdevice)99) == CUDA_ERROR_INVALID_DEVICE &&
              fn_mem_advise(managed_buf, sizeof(cpu_src), 1, device) == CUDA_SUCCESS &&
              fn_mem_advise(managed_buf, sizeof(cpu_src), 2, device) == CUDA_SUCCESS &&
              fn_mem_advise(managed_buf, sizeof(cpu_src), 3, device) == CUDA_SUCCESS &&
              fn_mem_advise(managed_buf, sizeof(cpu_src), 4, (CUdevice)-1) == CUDA_SUCCESS &&
              fn_mem_advise(managed_buf, sizeof(cpu_src), 5, device) == CUDA_SUCCESS &&
              fn_mem_advise(managed_buf, sizeof(cpu_src), 6, device) == CUDA_SUCCESS &&
              fn_mem_prefetch((CUdeviceptr)0, 16U, device, uma_stream) ==
                  CUDA_ERROR_INVALID_VALUE &&
              fn_mem_prefetch(managed_buf, 0U, device, uma_stream) == CUDA_ERROR_INVALID_VALUE &&
              fn_mem_prefetch(managed_buf, 16U, (CUdevice)99, uma_stream) ==
                  CUDA_ERROR_INVALID_DEVICE &&
              fn_mem_prefetch(managed_buf, sizeof(cpu_src), device, uma_stream) == CUDA_SUCCESS &&
              fn_mem_prefetch(managed_buf, sizeof(cpu_src), (CUdevice)-1, uma_stream) ==
                  CUDA_SUCCESS,
          170);

      /* cuMemAllocAsync / cuMemFreeAsync. */
      MF_TEST_REQUIRE(
          fn_mem_alloc_async((CUdeviceptr*)0, 16U, uma_stream) == CUDA_ERROR_INVALID_VALUE &&
              fn_mem_alloc_async(&async_buf, 0U, uma_stream) == CUDA_ERROR_INVALID_VALUE &&
              fn_mem_alloc_async(&async_buf, sizeof(mutated), uma_stream) == CUDA_SUCCESS &&
              fn_memcpy_async(async_buf, (CUdeviceptr)(uintptr_t)mutated, sizeof(mutated),
                              uma_stream) == CUDA_SUCCESS &&
              fn_memcpy_async((CUdeviceptr)(uintptr_t)cpu_dst, async_buf, sizeof(cpu_dst),
                              uma_stream) == CUDA_SUCCESS &&
              fn_mem_free_async(async_buf, uma_stream) == CUDA_SUCCESS &&
              memcmp(cpu_dst, mutated, sizeof(mutated)) == 0 &&
              fn_mem_free_async((CUdeviceptr)0, uma_stream) == CUDA_SUCCESS,
          171);
    }

    /* Arbitrary finite GEMM alpha/beta (0.5f / 2.0f) accepted; NaN rejected. */
    {
      uint8_t gemm_req_buf[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U] = {0};
      mf_client_kernel_request_v1* gemm_req = (mf_client_kernel_request_v1*)gemm_req_buf;
      CUmodule gemm_mod = (CUmodule)0;
      CUfunction gemm_fn = (CUfunction)0;
      CUdeviceptr g_out = (CUdeviceptr)0;
      CUdeviceptr g_a = (CUdeviceptr)0;
      CUdeviceptr g_b = (CUdeviceptr)0;
      uint32_t g_desc[11] = {16U, 0U, 0U, 4U, 4U, 4U, 4U, 4U, 4U, UINT32_C(0x3f000000),
                             UINT32_C(0x40000000)};
      void* g_params[14] = {0};
      uint32_t di = UINT32_C(0);
      mf_client_kernel_request_init_v1(gemm_req, MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                       MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
                                       MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                       sizeof(gemm_req_buf));
      gemm_req_buf[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
      g_params[0] = &g_out;
      g_params[1] = &g_a;
      g_params[2] = &g_b;
      for (di = UINT32_C(0); di < UINT32_C(11); ++di) {
        g_params[UINT32_C(3) + di] = &g_desc[di];
      }
      MF_TEST_REQUIRE(
          cuMemAlloc_v2(&g_out, 64U) == CUDA_SUCCESS && cuMemAlloc_v2(&g_a, 64U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&g_b, 64U) == CUDA_SUCCESS &&
              cuModuleLoadData(&gemm_mod, gemm_req_buf) == CUDA_SUCCESS &&
              cuModuleGetFunction(&gemm_fn, gemm_mod, "metaflux_cublas_sgemm_f32") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(gemm_fn, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, g_params,
                             (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
          172);
      g_desc[9] = UINT32_C(0x7fc00000); /* NaN alpha */
      MF_TEST_REQUIRE(
          cuLaunchKernel(gemm_fn, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                         UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, g_params,
                         (void**)0) == CUDA_ERROR_INVALID_VALUE &&
              cuModuleUnload(gemm_mod) == CUDA_SUCCESS && cuMemFree_v2(g_b) == CUDA_SUCCESS &&
              cuMemFree_v2(g_a) == CUDA_SUCCESS && cuMemFree_v2(g_out) == CUDA_SUCCESS,
          173);
    }

    /* Verify PyTorch FP16/BF16 launch_clamp_scalar (ReLU), FP16/BF16 mse_kernel_cuda,
       threshold_kernel_impl (FP32/FP16/BF16 ReLU backward), and mse_backward_cuda_kernel
       (FP32 contiguous + 0-D scalar broadcast OffsetCalculator<4>). */
    {
      CUlibrary vision_lib = (CUlibrary)0;
      CUmodule vision_mod = (CUmodule)0;
      CUfunction fn_relu_f16 = (CUfunction)0;
      CUfunction fn_relu_bf16 = (CUfunction)0;
      CUfunction fn_mse_f16 = (CUfunction)0;
      CUfunction fn_mse_bf16 = (CUfunction)0;
      CUfunction fn_tb_f32 = (CUfunction)0;
      CUfunction fn_tb_f16 = (CUfunction)0;
      CUfunction fn_tb_bf16 = (CUfunction)0;
      CUfunction fn_mb_f32 = (CUfunction)0;
      CUfunction fn_mb_bcast_f32 = (CUfunction)0;
      CUdeviceptr v_dst = (CUdeviceptr)0;
      CUdeviceptr v_in1 = (CUdeviceptr)0;
      CUdeviceptr v_in2 = (CUdeviceptr)0;
      CUdeviceptr v_gout = (CUdeviceptr)0;
      uint32_t v_count = UINT32_C(4);
      uint32_t clamp_closure[3] = {UINT32_C(0), UINT32_C(0), UINT32_C(0)};
      uint32_t tb_closure_f32[2] = {UINT32_C(0), UINT32_C(0)};
      uint16_t tb_closure_16[2] = {UINT16_C(0), UINT16_C(0)};
      uint32_t mb_closure_f32 = UINT32_C(0x3f000000); /* 0.5f */
      void* v_ptrs4[4] = {0, 0, 0, 0};
      void* v_params3[3] = {0, 0, 0};
      unsigned char bcast_closure[768];
      void* bcast_params2[2] = {0, 0};

      MF_TEST_REQUIRE(
          cuMemAlloc_v2(&v_dst, 32U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&v_in1, 32U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&v_in2, 32U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&v_gout, 32U) == CUDA_SUCCESS &&
              cuLibraryLoadData(&vision_lib, ".version 9.0\n", (CUjit_option*)0, (void**)0,
                                UINT32_C(0), (CUjit_option*)0, (void**)0, UINT32_C(0)) ==
                  CUDA_SUCCESS &&
              cuLibraryGetModule(&vision_mod, vision_lib) == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_relu_f16, vision_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0E"
                  "TensorCompare_launch_clamp_scalar_4Half_EJS9_ffEESt5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_relu_bf16, vision_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0E"
                  "TensorCompare_launch_clamp_scalar_8BFloat16_EJS9_ffEESt5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mse_f16, vision_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0E"
                  "15mse_kernel_cuda_4Half_St5arrayIPcLm3EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mse_bf16, vision_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0E"
                  "15mse_kernel_cuda_8BFloat16_St5arrayIPcLm3EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_tb_f32, vision_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BinaryFunctorIfff"
                  "21threshold_kernel_implIfEESt5arrayIPcLm3EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_tb_f16, vision_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BinaryFunctorIN3c104HalfE"
                  "21threshold_kernel_implIS4_EESt5arrayIPcLm3EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_tb_bf16, vision_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BinaryFunctorIN3c108BFloat16E"
                  "21threshold_kernel_implIS4_EESt5arrayIPcLm3EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mb_f32, vision_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E24mse_backward_cuda_kernel"
                  "EEFffffEJfEESt5arrayIPcLm4EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mb_bcast_f32, vision_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi4E24mse_backward_cuda_kernel"
                  "EEFffffEJfEEgpu_kernel_impl_nocast16OffsetCalculatorILi4EjLb0EESt5arrayIPcLm4EEEEviT1_") ==
                  CUDA_SUCCESS,
          175);

      v_ptrs4[0] = (void*)(uintptr_t)v_dst;
      v_ptrs4[1] = (void*)(uintptr_t)v_in1;
      v_ptrs4[2] = (void*)(uintptr_t)v_in2;
      v_ptrs4[3] = (void*)(uintptr_t)v_gout;

      v_params3[0] = &v_count;
      v_params3[1] = clamp_closure;
      v_params3[2] = v_ptrs4;
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_relu_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, v_params3,
                         (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_relu_bf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, v_params3,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_mse_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, v_params3,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_mse_bf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, v_params3,
                             (void**)0) == CUDA_SUCCESS,
          176);

      v_params3[1] = tb_closure_f32;
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_tb_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, v_params3,
                         (void**)0) == CUDA_SUCCESS,
          177);
      v_params3[1] = tb_closure_16;
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_tb_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, v_params3,
                         (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_tb_bf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, v_params3,
                             (void**)0) == CUDA_SUCCESS,
          178);

      v_params3[1] = &mb_closure_f32;
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_mb_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, v_params3,
                         (void**)0) == CUDA_SUCCESS,
          179);

      /* Build 1D OffsetCalculator<4> closure with 0-D scalar broadcast on grad_output (stride 0). */
      (void)memset(bcast_closure, 0, sizeof(bcast_closure));
      {
        int32_t dims = INT32_C(1);
        uint32_t st4[4] = {UINT32_C(4), UINT32_C(4), UINT32_C(4), UINT32_C(0)};
        uint64_t ptrs4[4] = {(uint64_t)v_dst, (uint64_t)v_in1, (uint64_t)v_in2, (uint64_t)v_gout};
        (void)memcpy(bcast_closure + 0, &dims, sizeof(dims));
        (void)memcpy(bcast_closure + 4, &v_count, sizeof(v_count));
        (void)memcpy(bcast_closure + 304, st4, sizeof(st4));
        (void)memcpy(bcast_closure + 704, ptrs4, sizeof(ptrs4));
        (void)memcpy(bcast_closure + 736, &mb_closure_f32, sizeof(mb_closure_f32));
      }
      bcast_params2[0] = &v_count;
      bcast_params2[1] = bcast_closure;
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_mb_bcast_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, bcast_params2,
                         (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
              cuLibraryUnload(vision_lib) == CUDA_SUCCESS &&
              cuMemFree_v2(v_gout) == CUDA_SUCCESS && cuMemFree_v2(v_in2) == CUDA_SUCCESS &&
              cuMemFree_v2(v_in1) == CUDA_SUCCESS && cuMemFree_v2(v_dst) == CUDA_SUCCESS,
          180);
    }

    MF_TEST_REQUIRE(cuStreamDestroy_v2(uma_stream) == CUDA_SUCCESS &&
                        cuMemFree_v2(dev_buf) == CUDA_SUCCESS &&
                        cuMemFree_v2(managed_buf) == CUDA_SUCCESS &&
                        cuCtxDestroy_v2(context) == CUDA_SUCCESS &&
                        mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_HOST_MEMORY) ==
                            UINT32_C(0),
                    174);
    context = (CUcontext)0;

    /* Verify Batch 110 Part 1: fused mode=3 (dK+dV) on general-fmha-bwd-coopmat
       dispatches 3 phases (delta, dQ, dK+dV) for K=64 and K=128 (N%16==0), and
       falls back cleanly to 4 phases (delta, dQ, dK, dV) for K=128 (N%16!=0). */
    {
      typedef struct mf_test_fmha_bwd_params {
        uint64_t query_ptr;
        uint64_t key_ptr;
        uint64_t value_ptr;
        uint64_t bias_ptr;
        uint64_t logsumexp_ptr;
        uint64_t output_ptr;
        uint64_t grad_output_ptr;
        uint64_t delta_ptr;
        uint64_t cu_seqlens_q_ptr;
        uint64_t cu_seqlens_k_ptr;
        uint64_t grad_query_ptr;
        uint64_t grad_key_ptr;
        uint64_t grad_value_ptr;
        uint64_t grad_bias_ptr;
        uint64_t workspace;
        uint64_t workspace_gv;
        uint64_t workspace_gq;
        int32_t window_size;
        float scale;
        int32_t head_dim;
        int32_t head_dim_value;
        int32_t num_queries;
        int32_t num_keys;
        int32_t num_heads;
        uint8_t custom_mask_type;
        uint8_t _pad0[3];
        int64_t q_strideM;
        int64_t k_strideM;
        int64_t v_strideM;
        int64_t bias_strideM;
        int64_t gO_strideM;
        int64_t gB_strideM;
        int8_t gQKV_strideM_multiplier;
        uint8_t _pad1[7];
        uint64_t rng_engine_inputs[4];
        uint64_t dropout_batch_head_rng_offset;
        float dropout_prob;
        uint32_t _pad2;
        int64_t o_strideH;
        int32_t q_strideH;
        int32_t k_strideH;
        int32_t v_strideH;
        uint32_t _pad3;
        int64_t bias_strideH;
        int64_t o_strideB;
        int64_t q_strideB;
        int64_t k_strideB;
        int64_t v_strideB;
        int64_t bias_strideB;
        int64_t lse_strideB;
        int64_t lse_strideH;
        int64_t delta_strideB;
        int64_t delta_strideH;
        int32_t num_batches;
        int16_t num_splits_key;
        uint16_t _pad4;
        int64_t gO_strideB;
        int64_t gQ_strideB;
        int64_t gK_strideB;
        int64_t gV_strideB;
        int64_t gB_strideB;
        int64_t gO_strideH;
        int64_t gQ_strideH;
        int64_t gK_strideH;
        int64_t gV_strideH;
        int64_t gB_strideH;
      } mf_test_fmha_bwd_params;
      CUlibrary fmha_lib = (CUlibrary)0;
      CUmodule fmha_mod = (CUmodule)0;
      CUfunction fn_fmha_bwd = (CUfunction)0;
      CUdeviceptr buf_qkv = (CUdeviceptr)0;
      CUdeviceptr buf_grad = (CUdeviceptr)0;
      CUdeviceptr buf_stat = (CUdeviceptr)0;
      mf_test_fmha_bwd_params bp;
      void* fmha_params[1] = {0};
      uint32_t arg_before = UINT32_C(0);
      uint32_t arg_after = UINT32_C(0);

      MF_TEST_REQUIRE(
          cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&buf_qkv, 65536U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&buf_grad, 65536U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&buf_stat, 8192U) == CUDA_SUCCESS &&
              cuLibraryLoadData(&fmha_lib, ".version 9.0\n", (CUjit_option*)0, (void**)0,
                                UINT32_C(0), (CUjit_option*)0, (void**)0, UINT32_C(0)) ==
                  CUDA_SUCCESS &&
              cuLibraryGetModule(&fmha_mod, fmha_lib) == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_fmha_bwd, fmha_mod,
                                  "_ZN7cutlass13fmha_cutlassB_f16_aligned_64x64_rf_sm80Ev") ==
                  CUDA_SUCCESS,
          181);

      /* Case 1: K=64, M=N=64 -> fused 3-phase (delta + dQ + dK+dV). */
      (void)memset(&bp, 0, sizeof(bp));
      bp.query_ptr = (uint64_t)buf_qkv;
      bp.key_ptr = (uint64_t)buf_qkv;
      bp.value_ptr = (uint64_t)buf_qkv;
      bp.output_ptr = (uint64_t)buf_qkv;
      bp.grad_output_ptr = (uint64_t)buf_qkv;
      bp.logsumexp_ptr = (uint64_t)buf_stat;
      bp.delta_ptr = (uint64_t)buf_stat;
      bp.grad_query_ptr = (uint64_t)buf_grad;
      bp.grad_key_ptr = (uint64_t)buf_grad;
      bp.grad_value_ptr = (uint64_t)buf_grad;
      bp.scale = 0.125f;
      bp.head_dim = INT32_C(64);
      bp.head_dim_value = INT32_C(64);
      bp.num_queries = INT32_C(64);
      bp.num_keys = INT32_C(64);
      bp.num_heads = INT32_C(2);
      bp.num_batches = INT32_C(1);
      bp.gQKV_strideM_multiplier = INT8_C(1);
      bp.q_strideM = INT64_C(64);
      bp.k_strideM = INT64_C(64);
      bp.v_strideM = INT64_C(64);
      bp.gO_strideM = INT64_C(64);
      bp.q_strideH = INT32_C(4096);
      bp.k_strideH = INT32_C(4096);
      bp.v_strideH = INT32_C(4096);
      bp.o_strideH = INT64_C(4096);
      bp.gO_strideH = INT64_C(4096);
      bp.gQ_strideH = INT64_C(4096);
      bp.gK_strideH = INT64_C(4096);
      bp.gV_strideH = INT64_C(4096);
      bp.lse_strideH = INT64_C(64);
      bp.delta_strideH = INT64_C(64);
      fmha_params[0] = &bp;
      arg_before = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_fmha_bwd, UINT32_C(2), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, fmha_params,
                         (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
          182);
      arg_after = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(arg_after - arg_before == UINT32_C(3), 183);

      /* Case 2: K=128, M=N=64 (N%16==0) -> fused 3-phase. */
      bp.head_dim = INT32_C(128);
      bp.head_dim_value = INT32_C(128);
      bp.q_strideM = INT64_C(128);
      bp.k_strideM = INT64_C(128);
      bp.v_strideM = INT64_C(128);
      bp.gO_strideM = INT64_C(128);
      bp.q_strideH = INT32_C(8192);
      bp.k_strideH = INT32_C(8192);
      bp.v_strideH = INT32_C(8192);
      bp.o_strideH = INT64_C(8192);
      bp.gO_strideH = INT64_C(8192);
      bp.gQ_strideH = INT64_C(8192);
      bp.gK_strideH = INT64_C(8192);
      bp.gV_strideH = INT64_C(8192);
      arg_before = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_fmha_bwd, UINT32_C(2), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, fmha_params,
                         (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
          184);
      arg_after = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(arg_after - arg_before == UINT32_C(3), 185);

      /* Case 3: K=128, M=64, N=53 (N%16!=0) -> 4-phase fallback (delta, dQ, dK, dV). */
      bp.num_keys = INT32_C(53);
      bp.k_strideH = INT32_C(53 * 128);
      bp.v_strideH = INT32_C(53 * 128);
      bp.gK_strideH = INT64_C(53 * 128);
      bp.gV_strideH = INT64_C(53 * 128);
      arg_before = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_fmha_bwd, UINT32_C(2), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, fmha_params,
                         (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
              cuLibraryUnload(fmha_lib) == CUDA_SUCCESS &&
              cuMemFree_v2(buf_stat) == CUDA_SUCCESS &&
              cuMemFree_v2(buf_grad) == CUDA_SUCCESS &&
              cuMemFree_v2(buf_qkv) == CUDA_SUCCESS &&
              cuCtxDestroy_v2(context) == CUDA_SUCCESS,
          186);
      arg_after = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(arg_after - arg_before == UINT32_C(4), 187);
      context = (CUcontext)0;
    }

    /* Verify Batch 110 Part 2 (Vision CNN Closure / Frontier F2):
       int64 scalar add (num_batches_tracked), BatchNorm (calc_invstd, collect_stats,
       transform_input, backward_reduce, backward_elemt, fused backward), MaxPool2d,
       AvgPool2d, AdaptiveAvgPool2d + BUnaryFunctor broadcast mul, and Depthwise Conv2d. */
    {
      typedef struct mf_test_pta1 {
        uint64_t data;
        int32_t sizes[1];
        int32_t strides[1];
      } mf_test_pta1;
      typedef struct mf_test_pta3 {
        uint64_t data;
        int32_t sizes[3];
        int32_t strides[3];
      } mf_test_pta3;
      typedef struct mf_test_pta4 {
        uint64_t data;
        int32_t sizes[4];
        int32_t strides[4];
      } mf_test_pta4;
      CUlibrary cnn_lib = (CUlibrary)0;
      CUmodule cnn_mod = (CUmodule)0;
      CUfunction fn_add_i64 = (CUfunction)0;
      CUfunction fn_bn_inv = (CUfunction)0;
      CUfunction fn_bn_collect = (CUfunction)0;
      CUfunction fn_bn_xform = (CUfunction)0;
      CUfunction fn_bn_red = (CUfunction)0;
      CUfunction fn_bn_elemt = (CUfunction)0;
      CUfunction fn_bn_bwd = (CUfunction)0;
      CUfunction fn_mp_fwd = (CUfunction)0;
      CUfunction fn_mp_bwd = (CUfunction)0;
      CUfunction fn_ap_fwd = (CUfunction)0;
      CUfunction fn_ap_bwd = (CUfunction)0;
      CUfunction fn_aap_fwd = (CUfunction)0;
      CUfunction fn_aap_bwd = (CUfunction)0;
      CUfunction fn_bunary_bcast = (CUfunction)0;
      CUfunction fn_dw_fwd = (CUfunction)0;
      CUfunction fn_dw_bwd_in = (CUfunction)0;
      CUfunction fn_dw_bwd_wt = (CUfunction)0;
      CUdeviceptr c_buf0 = (CUdeviceptr)0;
      CUdeviceptr c_buf1 = (CUdeviceptr)0;
      CUdeviceptr c_buf2 = (CUdeviceptr)0;
      CUdeviceptr c_buf3 = (CUdeviceptr)0;

      MF_TEST_REQUIRE(
          cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&c_buf0, 4096U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&c_buf1, 4096U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&c_buf2, 4096U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&c_buf3, 4096U) == CUDA_SUCCESS &&
              cuLibraryLoadData(&cnn_lib, ".version 9.0\n", (CUjit_option*)0, (void**)0,
                                UINT32_C(0), (CUjit_option*)0, (void**)0, UINT32_C(0)) ==
                  CUDA_SUCCESS &&
              cuLibraryGetModule(&cnn_mod, cnn_lib) == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_add_i64, cnn_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi2ENS0_21CUDAFunctorOnSelf_addIlEE"
                  "St5arrayIPcLm2EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bn_inv, cnn_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_22batch_norm_calc_invstd"
                  "EUlfE_St5arrayIPcLm2EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bn_collect, cnn_mod,
                  "_ZN2at6native36batch_norm_collect_statistics_kernelINS0_3VarEfffiEEv") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bn_xform, cnn_mod,
                  "_ZN2at6native33batch_norm_transform_input_kernelIfffLb1EiEEv") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bn_red, cnn_mod,
                  "_ZN2at6native33batch_norm_backward_reduce_kernelIfffiEEv") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bn_elemt, cnn_mod,
                  "_ZN2at6native32batch_norm_backward_elemt_kernelIfffiEEv") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bn_bwd, cnn_mod,
                  "_ZN2at6native26batch_norm_backward_kernelIfffiEEv") == CUDA_SUCCESS,
          188);

      /* 1. CUDAFunctorOnSelf_addIlE + batch_norm_calc_invstd */
      {
        uint32_t cnt1 = UINT32_C(1);
        int64_t inc1[2] = {INT64_C(1), INT64_C(1)};
        float eps = 1e-5f;
        uint32_t cnt4 = UINT32_C(4);
        void* ptrs2[2] = {(void*)(uintptr_t)c_buf0, (void*)(uintptr_t)c_buf1};
        void* p_add[3] = {&cnt1, inc1, ptrs2};
        void* p_inv[3] = {&cnt4, &eps, ptrs2};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_add_i64, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_add,
                           (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_bn_inv, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_inv,
                               (void**)0) == CUDA_SUCCESS &&
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
            189);
      }

      /* 2. BatchNorm collect_statistics, transform_input, backward_reduce, elemt, fused bwd */
      {
        mf_test_pta3 p_in = {(uint64_t)c_buf0, {2, 4, 9}, {36, 9, 1}};
        mf_test_pta3 p_out = {(uint64_t)c_buf1, {2, 4, 9}, {36, 9, 1}};
        mf_test_pta1 p_stat = {(uint64_t)c_buf2, {4}, {1}};
        mf_test_pta1 p_stat2 = {(uint64_t)c_buf3, {4}, {1}};
        float eps = 1e-5f;
        float mom = 0.1f;
        float norm_fct = 1.0f / 18.0f;
        uint8_t train_flag = UINT8_C(1);
        void* p_col[5] = {&p_in, &eps, &mom, &p_stat, &p_stat2};
        void* p_xf[7] = {&p_in, &p_out, &p_stat, &p_stat2, &p_stat, &p_stat2, &eps};
        void* p_red[8] = {&p_in, &p_out, &p_stat, &p_stat2, &p_stat, &p_stat2, &p_stat, &p_stat2};
        void* p_el[9] = {&p_in, &p_out, &p_stat, &p_stat2, &p_stat, &p_stat2, &p_stat, &p_out,
                         &norm_fct};
        void* p_bwd[12] = {&p_in,  &p_out, &p_out,  &p_stat,  &p_stat2,   &p_stat,
                           &p_stat, &p_stat2, &p_stat, &p_stat2, &train_flag, &eps};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_bn_collect, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(64),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_col,
                           (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_bn_xform, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_xf,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_bn_red, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(64),
                               UINT32_C(2), UINT32_C(1), UINT32_C(0), (CUstream)0, p_red,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_bn_elemt, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_el,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_bn_bwd, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(64),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_bwd,
                               (void**)0) == CUDA_SUCCESS &&
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                cuLibraryUnload(cnn_lib) == CUDA_SUCCESS &&
                cuMemFree_v2(c_buf3) == CUDA_SUCCESS && cuMemFree_v2(c_buf2) == CUDA_SUCCESS &&
                cuMemFree_v2(c_buf1) == CUDA_SUCCESS && cuMemFree_v2(c_buf0) == CUDA_SUCCESS &&
                cuCtxDestroy_v2(context) == CUDA_SUCCESS,
            190);
        context = (CUcontext)0;
        cnn_lib = (CUlibrary)0;
        cnn_mod = (CUmodule)0;
        c_buf0 = (CUdeviceptr)0;
        c_buf1 = (CUdeviceptr)0;
        c_buf2 = (CUdeviceptr)0;
        c_buf3 = (CUdeviceptr)0;
      }

      /* Fresh context for Pool2d + BUnary broadcast + DepthwiseConv2d (keeps fixture object
         count well below the 32-slot mock capacity across cached argument blocks). */
      MF_TEST_REQUIRE(
          cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&c_buf0, 4096U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&c_buf1, 4096U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&c_buf2, 4096U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&c_buf3, 4096U) == CUDA_SUCCESS &&
              cuLibraryLoadData(&cnn_lib, ".version 9.0\n", (CUjit_option*)0, (void**)0,
                                UINT32_C(0), (CUjit_option*)0, (void**)0, UINT32_C(0)) ==
                  CUDA_SUCCESS &&
              cuLibraryGetModule(&cnn_mod, cnn_lib) == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_mp_fwd, cnn_mod,
                                  "_ZN2at6native21max_pool_forward_nchwIfiEEv") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_mp_bwd, cnn_mod,
                                  "_ZN2at6native22max_pool_backward_nchwIffiEEv") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_ap_fwd, cnn_mod,
                                  "_ZN2at6native25avg_pool2d_out_cuda_frameIffEEvi") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_ap_bwd, cnn_mod,
                                  "_ZN2at6native34avg_pool2d_backward_out_cuda_frameIffiEEv") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_aap_fwd, cnn_mod,
                                  "_ZN2at6native21adaptive_average_poolIfEEv") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_aap_bwd, cnn_mod,
                                  "_ZN2at6native26adaptive_average_gradinputIfEEv") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bunary_bcast, cnn_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocast"
                  "INS0_13BUnaryFunctorIfffNS0_10MulFunctorIfEEEEEEvRNS_18TensorIteratorBaseERKT_"
                  "EUliE_EEviT1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_dw_fwd, cnn_mod,
                  "_ZN2at6native39conv_depthwise2d_forward_kernel_genericIfiEEv") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_dw_bwd_in, cnn_mod,
                                  "_ZN2at6native32conv_depthwise2d_backward_kernelILi0ELi0EfiEEv") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_dw_bwd_wt, cnn_mod,
                                  "_ZN2at6native35conv_depthwise2d_grad_weight_kernelIfjEEv") ==
                  CUDA_SUCCESS,
          195);

      /* 3. MaxPool2d fwd+bwd, AvgPool2d fwd+bwd, AdaptiveAvgPool2d fwd+bwd + BUnary bcast */
      {
        int32_t mp_nth = INT32_C(16);
        uint64_t p_src = (uint64_t)c_buf0;
        uint64_t p_dst = (uint64_t)c_buf1;
        uint64_t p_idx = (uint64_t)c_buf2;
        int64_t c64 = INT64_C(2);
        int64_t h64 = INT64_C(4);
        int64_t w64 = INT64_C(4);
        int64_t oh64 = INT64_C(2);
        int64_t ow64 = INT64_C(2);
        int32_t n32 = INT32_C(2);
        int32_t c32 = INT32_C(2);
        int32_t h32 = INT32_C(4);
        int32_t w32 = INT32_C(4);
        int32_t oh32 = INT32_C(2);
        int32_t ow32 = INT32_C(2);
        int32_t k2 = INT32_C(2);
        int32_t s2 = INT32_C(2);
        int32_t pad0 = INT32_C(0);
        int32_t dil1 = INT32_C(1);
        int32_t div0 = INT32_C(0);
        uint8_t b_true = UINT8_C(1);
        uint8_t b_false = UINT8_C(0);
        int32_t ap_bwd_nth = INT32_C(64);
        int64_t is_d = INT64_C(16);
        int64_t is_h = INT64_C(4);
        int64_t is_w = INT64_C(1);
        void* p_mpf[17] = {&mp_nth, &p_src, &c64,  &h64,  &w64,  &oh32, &ow32,  &k2,  &k2,
                           &s2,     &s2,    &pad0, &pad0, &dil1, &dil1, &p_dst, &p_idx};
        void* p_mpb[17] = {&p_dst, &p_idx, &n32,  &c32,  &h32,  &w32,  &oh32, &ow32, &k2,
                           &k2,    &s2,    &s2,   &pad0, &pad0, &dil1, &dil1, &p_src};
        void* p_apf[17] = {&mp_nth, &p_src, &c64,  &h64,  &w64,  &oh64, &ow32,   &k2,     &k2,
                           &s2,     &s2,    &pad0, &pad0, &p_dst, &div0, &b_true, &b_false};
        void* p_apb[17] = {&ap_bwd_nth, &p_dst, &c64,  &h64,  &w64,  &oh64, &ow64,   &k2,     &k2,
                           &s2,         &s2,    &pad0, &pad0, &p_src, &div0, &b_true, &b_false};
        void* p_aapf[9] = {&p_src, &p_dst, &h32, &w32, &oh32, &ow32, &is_d, &is_h, &is_w};
        void* p_aapb[6] = {&p_src, &p_dst, &h32, &w32, &oh32, &ow32};
        unsigned char bu_cl[560];
        uint32_t bu_cnt = UINT32_C(16);
        void* p_bu[2] = {&bu_cnt, bu_cl};
        (void)memset(bu_cl, 0, sizeof(bu_cl));
        {
          int32_t d1 = INT32_C(1);
          uint32_t st2[2] = {UINT32_C(4), UINT32_C(0)};
          uint64_t bp2[2] = {(uint64_t)c_buf0, (uint64_t)c_buf1};
          float sc = 0.25f;
          (void)memcpy(bu_cl + 0, &d1, sizeof(d1));
          (void)memcpy(bu_cl + 4, &bu_cnt, sizeof(bu_cnt));
          (void)memcpy(bu_cl + 304, st2, sizeof(st2));
          (void)memcpy(bu_cl + 504, bp2, sizeof(bp2));
          (void)memcpy(bu_cl + 524, &sc, sizeof(sc));
        }
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_mp_fwd, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_mpf,
                           (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_mp_bwd, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_mpb,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_ap_fwd, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_apf,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_ap_bwd, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_apb,
                               (void**)0) == CUDA_SUCCESS &&
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_aap_fwd, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(32),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_aapf,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_aap_bwd, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(32),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_aapb,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_bunary_bcast, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                               UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                               p_bu, (void**)0) == CUDA_SUCCESS &&
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
            191);
      }

      /* 4. Depthwise Conv2d fwd (fused bias -> 1 launch with flags bit 6), bwd_in, bwd_wt */
      {
        mf_test_pta4 p_in4 = {(uint64_t)c_buf0, {2, 4, 4, 4}, {64, 16, 4, 1}};
        mf_test_pta4 p_out4 = {(uint64_t)c_buf1, {2, 4, 4, 4}, {64, 16, 4, 1}};
        mf_test_pta4 p_wt4 = {(uint64_t)c_buf2, {4, 1, 3, 3}, {9, 9, 3, 1}};
        mf_test_pta1 p_bi1 = {(uint64_t)c_buf3, {4}, {1}};
        uint8_t bias_en = UINT8_C(1);
        int32_t tot = INT32_C(128);
        int32_t d_n = INT32_C(2);
        int32_t d_c = INT32_C(4);
        int32_t d_m = INT32_C(1);
        int32_t d_hw = INT32_C(4);
        int32_t d_k = INT32_C(3);
        int32_t d_st = INT32_C(1);
        int32_t d_pad = INT32_C(1);
        int32_t d_dil = INT32_C(1);
        void* p_dwf[20] = {&p_in4, &p_out4, &p_wt4, &p_bi1, &bias_en, &tot,  &d_c,
                           &d_m,   &d_hw,   &d_hw,  &d_hw,  &d_hw,    &d_k,  &d_k,
                           &d_st,  &d_st,   &d_pad, &d_pad, &d_dil,   &d_dil};
        void* p_dwi[19] = {&p_out4, &p_in4, &p_wt4, &tot,   &d_c,   &d_m,   &d_c,
                           &d_hw,   &d_hw,  &d_hw,  &d_hw,  &d_k,   &d_k,   &d_st,
                           &d_st,   &d_pad, &d_pad, &d_dil, &d_dil};
        void* p_dww[19] = {&p_out4, &p_in4, &p_wt4, &d_n,   &d_c,   &d_c,   &d_m,
                           &d_hw,   &d_hw,  &d_hw,  &d_hw,  &d_k,   &d_k,   &d_st,
                           &d_st,   &d_pad, &d_pad, &d_dil, &d_dil};
        uint32_t dw_before =
            atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
        mf_argument_block_header_v1 dw_hdr;
        mf_argument_entry_v1 dw_entries[16];
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_dw_fwd, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_dwf,
                           (void**)0) == CUDA_SUCCESS &&
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
            192);
        MF_TEST_REQUIRE(
            atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                    dw_before ==
                UINT32_C(1) &&
                mf_test_copy_latest_arg_block(&fixture, &dw_hdr, dw_entries) != 0 &&
                (dw_entries[5].value & (UINT64_C(1) << 6U)) != UINT64_C(0),
            193);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_dw_bwd_in, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_dwi,
                           (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_dw_bwd_wt, UINT32_C(9), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_dww,
                               (void**)0) == CUDA_SUCCESS &&
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                cuLibraryUnload(cnn_lib) == CUDA_SUCCESS &&
                cuMemFree_v2(c_buf3) == CUDA_SUCCESS && cuMemFree_v2(c_buf2) == CUDA_SUCCESS &&
                cuMemFree_v2(c_buf1) == CUDA_SUCCESS && cuMemFree_v2(c_buf0) == CUDA_SUCCESS &&
                cuCtxDestroy_v2(context) == CUDA_SUCCESS,
            194);
        context = (CUcontext)0;
      }
    }

    /* Batch 111 WS3: MF_CUDA_MEMORY_CAPACITY=4096 (>200 simultaneous allocations) and
       general-rng / general-index / general-topk PyTorch 2.11 dispatch routes. */
    {
      CUdeviceptr many_ptrs[256];
      uint32_t mi = UINT32_C(0);
      (void)memset(many_ptrs, 0, sizeof(many_ptrs));
      MF_TEST_REQUIRE(cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS, 196);
      for (mi = UINT32_C(0); mi < UINT32_C(256); ++mi) {
        MF_TEST_REQUIRE(cuMemAlloc_v2(&many_ptrs[mi], (size_t)256) == CUDA_SUCCESS &&
                            many_ptrs[mi] != (CUdeviceptr)0 &&
                            (mi == UINT32_C(0) || many_ptrs[mi] > many_ptrs[mi - UINT32_C(1)]),
                        197);
      }
      for (mi = UINT32_C(0); mi < UINT32_C(256); ++mi) {
        MF_TEST_REQUIRE(cuMemFree_v2(many_ptrs[mi]) == CUDA_SUCCESS, 198);
      }

      /* General-RNG, General-Index, General-TopK dispatch routes */
      {
        CUlibrary ws3_lib = (CUlibrary)0;
        CUmodule ws3_mod = (CUmodule)0;
        CUdeviceptr w_buf0 = (CUdeviceptr)0;
        CUdeviceptr w_buf1 = (CUdeviceptr)0;
        CUdeviceptr w_buf2 = (CUdeviceptr)0;
        CUdeviceptr w_buf3 = (CUdeviceptr)0;
        CUfunction fn_unif = (CUfunction)0;
        CUfunction fn_norm = (CUfunction)0;
        CUfunction fn_berns = (CUfunction)0;
        CUfunction fn_bernt = (CUfunction)0;
        CUfunction fn_bernt_f16 = (CUfunction)0;
        CUfunction fn_rndi = (CUfunction)0;
        CUfunction fn_dropf = (CUfunction)0;
        CUfunction fn_dropb = (CUfunction)0;
        CUfunction fn_dropb_bcast = (CUfunction)0;
        CUfunction fn_gath = (CUfunction)0;
        CUfunction fn_scat_v = (CUfunction)0;
        CUfunction fn_scat_s = (CUfunction)0;
        CUfunction fn_scat_a = (CUfunction)0;
        CUfunction fn_isel = (CUfunction)0;
        CUfunction fn_iadd_s = (CUfunction)0;
        CUfunction fn_iadd_l = (CUfunction)0;
        CUfunction fn_iadd_l0 = (CUfunction)0;
        CUfunction fn_copy64 = (CUfunction)0;
        CUfunction fn_topk = (CUfunction)0;
        CUfunction fn_rsort = (CUfunction)0;
        CUfunction fn_bsort = (CUfunction)0;
        mf_argument_block_header_v1 hdr;
        mf_argument_entry_v1 entries[16];
        MF_TEST_REQUIRE(
            cuMemAlloc_v2(&w_buf0, (size_t)8192) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&w_buf1, (size_t)8192) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&w_buf2, (size_t)8192) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&w_buf3, (size_t)8192) == CUDA_SUCCESS &&
                cuLibraryLoadData(&ws3_lib, ".version 9.0\n", (CUjit_option*)0, (void**)0,
                                  UINT32_C(0), (CUjit_option*)0, (void**)0, UINT32_C(0)) ==
                    CUDA_SUCCESS &&
                cuLibraryGetModule(&ws3_mod, ws3_lib) == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_unif, ws3_mod,
                    "_ZN2at6native43distribution_elementwise_grid_stride_kernelIfLi4E"
                    "uniform_kernelIffEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_norm, ws3_mod,
                    "_ZN2at6native43distribution_elementwise_grid_stride_kernelIfLi4E"
                    "normal_kernelIN3c108BFloat16EfEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_berns, ws3_mod,
                    "_ZN2at6native43distribution_elementwise_grid_stride_kernelIfLi4E"
                    "bernoulli_kernelIN3c104HalfEfEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_bernt, ws3_mod,
                    "_ZN2at4cuda21kernelPointwiseApply2IZN28bernoulli_tensor_cuda_kernelIffEEvE"
                    "_fSC_jLi1ELi1ELi4ELi512ELi2EEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_bernt_f16, ws3_mod,
                    "_ZN2at4cuda21kernelPointwiseApply2IZN28bernoulli_tensor_cuda_kernelIN3c104HalfEfEEvE"
                    "_S8_SE_jLi1ELi1ELi4ELi512ELi2EEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_rndi, ws3_mod,
                    "_ZN2at6native43distribution_elementwise_grid_stride_kernelIjLi4E"
                    "random_from_to_kernel27distribution_nullary_kernelIljEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_dropf, ws3_mod,
                    "_ZN2at6native24fused_dropout_kernel_vecIffjLi1ELi4EbEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_dropb, ws3_mod,
                    "_ZN2at6native29vectorized_elementwise_kernelILi4E"
                    "19masked_scale_kernelIbffEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_dropb_bcast, ws3_mod,
                    "_ZN2at6native18elementwise_kernelILi128ELi2E"
                    "22gpu_kernel_impl_nocast19masked_scale_kernelIbffEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_gath, ws3_mod,
                    "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8E"
                    "36_cuda_scatter_gather_internal_kernelILb0ENS0_10OpaqueTypeILi4EEElEclI"
                    "12TensorAssignEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_scat_v, ws3_mod,
                    "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8E"
                    "34_cuda_scatter_fill_internal_kernelINS0_10OpaqueTypeILi2EEElEclI"
                    "12TensorAssignEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_scat_s, ws3_mod,
                    "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8E"
                    "36_cuda_scatter_gather_internal_kernelILb1ENS0_10OpaqueTypeILi4EEElEclI"
                    "12TensorAssignEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_scat_a, ws3_mod,
                    "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8E"
                    "36_cuda_scatter_gather_internal_kernelILb1EN3c108BFloat16ElEclI"
                    "9ReduceAddEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_isel, ws3_mod,
                    "_ZN2at6native21indexSelectSmallIndexIfijLi3ELi3ELin2EEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_iadd_s, ws3_mod,
                    "_ZN2at6native19indexFuncSmallIndexIfljLi3ELi3ELin2E9ReduceAddEEEv") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_iadd_l, ws3_mod,
                    "_ZN2at6native19indexFuncLargeIndexIfljLi3ELi3ELin2ELb1E9ReduceAddEEEv") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_iadd_l0, ws3_mod,
                    "_ZN2at6native19indexFuncLargeIndexIfljLi2ELi2ELin2ELb0E9ReduceAddEEEv") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_copy64, ws3_mod,
                    "_ZN2at6native18elementwise_kernelILi128ELi2E"
                    "22gpu_kernel_impl_nocast23direct_copy_kernel_cudaEUllE_EEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_topk, ws3_mod,
                    "_ZN2at6native6sbtopk10gatherTopKIfjLi2ELb0EEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_rsort, ws3_mod,
                    "_ZN2at6native18radixSortKVInPlaceILi2ELin1ELi32ELi4EfljEEv") == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_bsort, ws3_mod,
                    "_ZN2at6native20bitonicSortKVInPlaceILi2ELin1ELi16ELi16EflNS0_4LTOpIfLb1EEEjEEv") ==
                    CUDA_SUCCESS,
            199);

        /* RNG: uniform f32, normal bf16, bernoulli scalar f16, bernoulli tensor f32, randint i64 */
        {
          int64_t numel = INT64_C(64);
          uint8_t philox[32];
          uint64_t seed = UINT64_C(0x1122334455667788);
          uint64_t off = UINT64_C(0x0000000000000010);
          uint8_t dummy = UINT8_C(0);
          uint8_t tf[64];
          uint64_t dst_p = (uint64_t)w_buf0;
          int32_t st4 = INT32_C(4);
          int32_t st2 = INT32_C(2);
          int32_t st8 = INT32_C(8);
          float range_f = 7.75f;
          float from_f = -2.5f;
          float mean_f = 1.5f;
          float std_f = 0.75f;
          double p_ber = 0.35;
          uint64_t r_span = UINT64_C(100);
          int64_t r_base = INT64_C(-10);
          void* p_dist[4] = {&numel, philox, &dummy, tf};
          (void)memset(philox, 0, sizeof(philox));
          (void)memcpy(philox, &seed, 8U);
          (void)memcpy(philox + 8U, &off, 8U);

          (void)memset(tf, 0, sizeof(tf));
          (void)memcpy(tf, &dst_p, 8U);
          (void)memcpy(tf + 8U, &st4, 4U);
          (void)memcpy(tf + 12U, &range_f, 4U);
          (void)memcpy(tf + 16U, &from_f, 4U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_unif, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(256),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_dist,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(16) && entries[4].value == UINT64_C(64) &&
                  entries[5].value == UINT64_C(0) && entries[6].value == UINT64_C(0x55667788) &&
                  entries[7].value == UINT64_C(0x11223344) &&
                  entries[11].value == UINT64_C(0xc0200000) &&
                  entries[12].value == UINT64_C(0x40f80000),
              200);

          (void)memset(tf, 0, sizeof(tf));
          (void)memcpy(tf, &dst_p, 8U);
          (void)memcpy(tf + 8U, &st2, 4U);
          (void)memcpy(tf + 12U, &mean_f, 4U);
          (void)memcpy(tf + 16U, &std_f, 4U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_norm, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(256),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_dist,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(1) | (UINT64_C(1) << 2U)) &&
                  entries[11].value == UINT64_C(0x3fc00000) &&
                  entries[12].value == UINT64_C(0x3f400000),
              201);

          (void)memset(tf, 0, sizeof(tf));
          (void)memcpy(tf, &dst_p, 8U);
          (void)memcpy(tf + 8U, &st2, 4U);
          (void)memcpy(tf + 16U, &p_ber, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_berns, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(256),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_dist,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(2) | (UINT64_C(2) << 2U)),
              202);

          (void)memset(tf, 0, sizeof(tf));
          (void)memcpy(tf, &dst_p, 8U);
          (void)memcpy(tf + 8U, &st8, 4U);
          (void)memcpy(tf + 16U, &r_span, 8U);
          (void)memcpy(tf + 24U, &r_base, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_rndi, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(256),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_dist,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(3) | (UINT64_C(5) << 2U)) &&
                  entries[13].value == UINT64_C(100),
              203);

          /* Bernoulli tensor_p + Dropout fwd (verify p_keep=0.8 -> p_drop=0.2, inv_keep=1.25!) +
             Dropout bwd (masked_scale_kernel) */
          {
            uint8_t ti_dst[216];
            uint8_t ti_src[216];
            uint8_t ti_msk[216];
            uint64_t p0_d = (uint64_t)w_buf0;
            uint64_t p1_d = (uint64_t)w_buf1;
            uint64_t p2_d = (uint64_t)w_buf2;
            uint32_t sz64 = UINT32_C(64);
            uint32_t st1 = UINT32_C(1);
            int32_t dm1 = INT32_C(1);
            float p_keep = 0.8f;
            float inv_keep = 1.25f;
            int32_t n64 = INT32_C(64);
            void* ms_arr[3] = {(void*)(uintptr_t)w_buf0, (void*)(uintptr_t)w_buf1,
                               (void*)(uintptr_t)w_buf2};
            void* p_bt[4] = {ti_dst, ti_src, &sz64, philox};
            void* p_df[6] = {ti_src, ti_dst, ti_msk, &sz64, &p_keep, philox};
            void* p_db[3] = {&n64, &inv_keep, ms_arr};
            uint32_t exp_pdrop = UINT32_C(0);
            uint32_t exp_invk = UINT32_C(0);
            float f_pdrop = 1.0f - p_keep;
            (void)memcpy(&exp_pdrop, &f_pdrop, 4U);
            (void)memcpy(&exp_invk, &inv_keep, 4U);
            (void)memset(ti_dst, 0, sizeof(ti_dst));
            (void)memset(ti_src, 0, sizeof(ti_src));
            (void)memset(ti_msk, 0, sizeof(ti_msk));
            (void)memcpy(ti_dst, &p0_d, 8U);
            (void)memcpy(ti_dst + 8U, &sz64, 4U);
            (void)memcpy(ti_dst + 108U, &st1, 4U);
            (void)memcpy(ti_dst + 208U, &dm1, 4U);
            (void)memcpy(ti_src, &p1_d, 8U);
            (void)memcpy(ti_src + 8U, &sz64, 4U);
            (void)memcpy(ti_src + 108U, &st1, 4U);
            (void)memcpy(ti_src + 208U, &dm1, 4U);
            (void)memcpy(ti_msk, &p2_d, 8U);
            (void)memcpy(ti_msk + 8U, &sz64, 4U);
            (void)memcpy(ti_msk + 108U, &st1, 4U);
            (void)memcpy(ti_msk + 208U, &dm1, 4U);

            MF_TEST_REQUIRE(
                cuLaunchKernel(fn_bernt, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_bt,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == (UINT64_C(0) | (UINT64_C(2) << 2U) | (UINT64_C(1) << 5U)),
                204);
            {
              uint32_t before_bt16 =
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
              MF_TEST_REQUIRE(
                  cuLaunchKernel(fn_bernt_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                                 UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_bt,
                                 (void**)0) == CUDA_SUCCESS &&
                      cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                      atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                              before_bt16 ==
                          UINT32_C(2) &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[5].value ==
                          (UINT64_C(2) | (UINT64_C(2) << 2U) | (UINT64_C(1) << 5U)),
                  220);
            }
            MF_TEST_REQUIRE(
                cuLaunchKernel(fn_dropf, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(256),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_df,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == (UINT64_C(0) | (UINT64_C(3) << 2U)) &&
                    entries[11].value == (uint64_t)exp_pdrop &&
                    entries[12].value == (uint64_t)exp_invk,
                205);
            MF_TEST_REQUIRE(
                cuLaunchKernel(fn_dropb, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_db,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == (UINT64_C(0) | (UINT64_C(4) << 2U)) &&
                    entries[12].value == (uint64_t)exp_invk &&
                    hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1),
                206);
            /* Broadcast scalar grad_out dropout_bwd (F.dropout(x).sum().backward()): 2 subphases */
            {
              uint8_t db_cl[656];
              uint32_t st3_bc[3] = {UINT32_C(4), UINT32_C(0), UINT32_C(1)};
              uint64_t ptr3_bc[3] = {p0_d, p1_d, p2_d};
              void* p_dbb[2] = {&n64, db_cl};
              uint32_t before_dbb = UINT32_C(0);
              (void)memset(db_cl, 0, sizeof(db_cl));
              (void)memcpy(db_cl, &dm1, 4U);
              (void)memcpy(db_cl + 4U, &sz64, 4U);
              (void)memcpy(db_cl + 304U, st3_bc, sizeof(st3_bc));
              (void)memcpy(db_cl + 608U, ptr3_bc, sizeof(ptr3_bc));
              (void)memcpy(db_cl + 632U, &inv_keep, 4U);
              before_dbb =
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
              MF_TEST_REQUIRE(
                  cuLaunchKernel(fn_dropb_bcast, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_dbb, (void**)0) == CUDA_SUCCESS &&
                      cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                      atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                              before_dbb ==
                          UINT32_C(2) &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[5].value == (UINT64_C(0) | (UINT64_C(4) << 2U)) &&
                      entries[12].value == (uint64_t)exp_invk,
                  219);
            }
          }
        }

        /* Index: gather, scatter_val (f16), scatter_src, scatter_add (bf16), index_select (3D i32 idx),
           index_add_ (small & large with alpha=2.5f) */
        {
          uint8_t sg[672];
          int32_t iter_n = INT32_C(72);
          void* p_sg[2] = {&iter_n, sg};
          uint32_t d3 = UINT32_C(3);
          uint32_t s_arr[3] = {UINT32_C(6), UINT32_C(3), UINT32_C(4)};
          uint64_t p0_d = (uint64_t)w_buf0;
          uint64_t p1_d = (uint64_t)w_buf1;
          uint64_t p2_d = (uint64_t)w_buf2;
          int64_t idx_sz8 = INT64_C(8);
          int64_t inner6 = INT64_C(6);
          int64_t self_n = INT64_C(192);

          /* gather dim=1 f32: (4, 8, 6) -> (4, 3, 6) */
          (void)memset(sg, 0, sizeof(sg));
          (void)memcpy(sg, &d3, 4U);
          (void)memcpy(sg + 4U, &s_arr[0], 4U);
          (void)memcpy(sg + 16U, &s_arr[1], 4U);
          (void)memcpy(sg + 28U, &s_arr[2], 4U);
          {
            uint32_t st3[9] = {4U, 4U, 8U, 24U, 0U, 48U, 72U, 192U, 144U};
            (void)memcpy(sg + 304U, st3, sizeof(st3));
          }
          (void)memcpy(sg + 608U, &p2_d, 8U);
          (void)memcpy(sg + 616U, &idx_sz8, 8U);
          (void)memcpy(sg + 632U, &p0_d, 8U);
          (void)memcpy(sg + 640U, &inner6, 8U);
          (void)memcpy(sg + 648U, &self_n, 8U);
          (void)memcpy(sg + 656U, &p1_d, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_gath, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_sg,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[4].value == UINT64_C(72) && entries[5].value == UINT64_C(0) &&
                  entries[6].value == UINT64_C(4) && entries[7].value == UINT64_C(8) &&
                  entries[9].value == UINT64_C(3) && entries[10].value == UINT64_C(6),
              207);

          /* scatter_val dim=1 OpaqueType<2> (raw 16-bit 0x4100 = f16 2.5) */
          (void)memset(sg, 0, sizeof(sg));
          (void)memcpy(sg, &d3, 4U);
          (void)memcpy(sg + 4U, &s_arr[0], 4U);
          (void)memcpy(sg + 16U, &s_arr[1], 4U);
          (void)memcpy(sg + 28U, &s_arr[2], 4U);
          {
            uint32_t st2[6] = {2U, 8U, 0U, 48U, 96U, 144U};
            uint32_t raw_v = UINT32_C(0xdead4100);
            (void)memcpy(sg + 304U, st2, sizeof(st2));
            (void)memcpy(sg + 504U, &p2_d, 8U);
            (void)memcpy(sg + 512U, &idx_sz8, 8U);
            (void)memcpy(sg + 528U, &p0_d, 8U);
            (void)memcpy(sg + 536U, &inner6, 8U);
            (void)memcpy(sg + 544U, &self_n, 8U);
            (void)memcpy(sg + 552U, &raw_v, 4U);
          }
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_scat_v, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_sg,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(1) | (UINT64_C(2) << 2U)) &&
                  entries[11].value == UINT64_C(0x41000000),
              208);

          /* scatter_src f32 & scatter_add bf16 (total_elems = outer*dst_dim*inner = 192!) */
          (void)memset(sg, 0, sizeof(sg));
          (void)memcpy(sg, &d3, 4U);
          (void)memcpy(sg + 4U, &s_arr[0], 4U);
          (void)memcpy(sg + 16U, &s_arr[1], 4U);
          (void)memcpy(sg + 28U, &s_arr[2], 4U);
          {
            uint32_t st3[9] = {4U, 4U, 8U, 0U, 24U, 48U, 192U, 72U, 144U};
            (void)memcpy(sg + 304U, st3, sizeof(st3));
          }
          (void)memcpy(sg + 608U, &p2_d, 8U);
          (void)memcpy(sg + 616U, &idx_sz8, 8U);
          (void)memcpy(sg + 632U, &p0_d, 8U);
          (void)memcpy(sg + 640U, &inner6, 8U);
          (void)memcpy(sg + 648U, &self_n, 8U);
          (void)memcpy(sg + 656U, &p1_d, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_scat_s, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_sg,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[4].value == UINT64_C(72) &&
                  entries[5].value == (UINT64_C(0) | (UINT64_C(3) << 2U)),
              209);
          {
            uint32_t st3b[9] = {2U, 2U, 8U, 0U, 12U, 48U, 96U, 36U, 144U};
            (void)memcpy(sg + 304U, st3b, sizeof(st3b));
          }
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_scat_a, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_sg,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[4].value == UINT64_C(192) &&
                  entries[5].value == (UINT64_C(1) | (UINT64_C(4) << 2U)),
              210);

          /* index_select 3D dim=1 (i32 indices) & index_add_ small + large (alpha=2.5f) */
          {
            uint8_t ti_d[216];
            uint8_t ti_s[216];
            uint8_t ti_i[216];
            uint32_t sz3[3] = {UINT32_C(4), UINT32_C(1), UINT32_C(6)};
            uint32_t st_dst_sel[3] = {UINT32_C(18), UINT32_C(6), UINT32_C(1)};
            uint32_t st_src_sel[3] = {UINT32_C(48), UINT32_C(6), UINT32_C(1)};
            uint32_t idx3 = UINT32_C(3);
            uint32_t st1 = UINT32_C(1);
            int32_t dm3 = INT32_C(3);
            int32_t dm1 = INT32_C(1);
            int32_t sel_dim = INT32_C(1);
            uint32_t inner24 = UINT32_C(24);
            uint32_t tot72 = UINT32_C(72);
            int64_t dim8 = INT64_C(8);
            int64_t numel192 = INT64_C(192);
            uint64_t dummy_red = UINT64_C(0);
            float alpha25 = 2.5f;
            void* p_is[7] = {ti_d, ti_s, ti_i, &sel_dim, &sel_dim, &inner24, &dim8};
            void* p_ias[10] = {ti_s, ti_d, ti_i, &sel_dim, &sel_dim,
                               &inner24, &dim8, &numel192, &dummy_red, &alpha25};
            void* p_ial[11] = {ti_s, ti_d, ti_i, &sel_dim, &sel_dim, &tot72,
                               &inner24, &dim8, &numel192, &dummy_red, &alpha25};
            (void)memset(ti_d, 0, sizeof(ti_d));
            (void)memset(ti_s, 0, sizeof(ti_s));
            (void)memset(ti_i, 0, sizeof(ti_i));
            (void)memcpy(ti_d, &p0_d, 8U);
            (void)memcpy(ti_d + 8U, sz3, 12U);
            (void)memcpy(ti_d + 108U, st_dst_sel, 12U);
            (void)memcpy(ti_d + 208U, &dm3, 4U);
            (void)memcpy(ti_s, &p1_d, 8U);
            (void)memcpy(ti_s + 8U, sz3, 12U);
            (void)memcpy(ti_s + 108U, st_src_sel, 12U);
            (void)memcpy(ti_s + 208U, &dm3, 4U);
            (void)memcpy(ti_i, &p2_d, 8U);
            (void)memcpy(ti_i + 8U, &idx3, 4U);
            (void)memcpy(ti_i + 108U, &st1, 4U);
            (void)memcpy(ti_i + 208U, &dm1, 4U);
            MF_TEST_REQUIRE(
                cuLaunchKernel(fn_isel, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(24),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_is,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[4].value == UINT64_C(72) &&
                    entries[5].value == (UINT64_C(0) | (UINT64_C(1) << 2U) | (UINT64_C(1) << 5U)),
                211);
            MF_TEST_REQUIRE(
                cuLaunchKernel(fn_iadd_s, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(24),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ias,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[4].value == UINT64_C(192) &&
                    entries[5].value == (UINT64_C(0) | (UINT64_C(5) << 2U)) &&
                    entries[11].value == UINT64_C(0x40200000),
                212);
            MF_TEST_REQUIRE(
                cuLaunchKernel(fn_iadd_l, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ial,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[4].value == UINT64_C(192) &&
                    entries[11].value == UINT64_C(0x40200000),
                213);
            /* indexFuncLargeIndex with IndexIsMajor=false (Lb0E, innerSize=idx_dim) */
            {
              uint32_t sz2_d2[2] = {UINT32_C(32), UINT32_C(1)};
              uint32_t st_d2_dst[2] = {UINT32_C(6), UINT32_C(1)};
              uint32_t st_d2_src[2] = {UINT32_C(3), UINT32_C(1)};
              int32_t dm2_ia = INT32_C(2);
              int32_t add_dim1 = INT32_C(1);
              uint32_t tot96 = UINT32_C(96);
              int64_t dim6 = INT64_C(6);
              void* p_ial0[11] = {ti_s, ti_d, ti_i, &add_dim1, &add_dim1, &tot96,
                                  &idx3, &dim6, &numel192, &dummy_red, &alpha25};
              (void)memset(ti_d, 0, sizeof(ti_d));
              (void)memset(ti_s, 0, sizeof(ti_s));
              (void)memcpy(ti_d, &p0_d, 8U);
              (void)memcpy(ti_d + 8U, sz2_d2, 8U);
              (void)memcpy(ti_d + 108U, st_d2_src, 8U);
              (void)memcpy(ti_d + 208U, &dm2_ia, 4U);
              (void)memcpy(ti_s, &p1_d, 8U);
              (void)memcpy(ti_s + 8U, sz2_d2, 8U);
              (void)memcpy(ti_s + 108U, st_d2_dst, 8U);
              (void)memcpy(ti_s + 208U, &dm2_ia, 4U);
              MF_TEST_REQUIRE(
                  cuLaunchKernel(fn_iadd_l0, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                 UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ial0,
                                 (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[4].value == UINT64_C(192) && entries[6].value == UINT64_C(32) &&
                      entries[8].value == UINT64_C(6) && entries[10].value == UINT64_C(1),
                  221);
            }
            /* 8-byte int64 broadcast strided copy (EUllE_) prepends 2-word inner dim */
            {
              uint8_t c64_cl[528];
              uint32_t c64_n = UINT32_C(64);
              int32_t c64_d = INT32_C(2);
              uint32_t c64_s0 = UINT32_C(16);
              uint32_t c64_s1 = UINT32_C(4);
              uint32_t c64_st[4] = {UINT32_C(8), UINT32_C(8), UINT32_C(128), UINT32_C(0)};
              uint64_t c64_ptrs[2] = {p0_d, p1_d};
              void* p_c64[2] = {&c64_n, c64_cl};
              (void)memset(c64_cl, 0, sizeof(c64_cl));
              (void)memcpy(c64_cl, &c64_d, 4U);
              (void)memcpy(c64_cl + 4U, &c64_s0, 4U);
              (void)memcpy(c64_cl + 16U, &c64_s1, 4U);
              (void)memcpy(c64_cl + 304U, c64_st, sizeof(c64_st));
              (void)memcpy(c64_cl + 504U, c64_ptrs, sizeof(c64_ptrs));
              MF_TEST_REQUIRE(
                  cuLaunchKernel(fn_copy64, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                 UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_c64,
                                 (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[2].value == UINT64_C(128) && entries[3].value == UINT64_C(3) &&
                      entries[4].value == UINT64_C(2) && entries[8].value == UINT64_C(1) &&
                      entries[12].value == UINT64_C(1),
                  222);
            }
          }
        }

        /* TopK (verify 1-byte bool largest with garbage upper bits 0x4001 vs 0x400!) and
           radixSortKVInPlace / bitonicSortKVInPlace (4-step KV sort) */
        {
          uint8_t ti_in[216];
          uint8_t ti_val[216];
          uint8_t ti_idx[216];
          uint64_t p0_d = (uint64_t)w_buf0;
          uint64_t p1_d = (uint64_t)w_buf1;
          uint64_t p2_d = (uint64_t)w_buf2;
          uint32_t sz2[2] = {UINT32_C(4), UINT32_C(1)};
          uint32_t st_in[2] = {UINT32_C(64), UINT32_C(1)};
          uint32_t st_tk[2] = {UINT32_C(5), UINT32_C(1)};
          int32_t dm2 = INT32_C(2);
          uint32_t slice64 = UINT32_C(64);
          uint32_t k5 = UINT32_C(5);
          uint32_t lg_true_dirty = UINT32_C(0x4001);
          uint32_t lg_false_dirty = UINT32_C(0x0400);
          uint32_t rows4 = UINT32_C(4);
          uint32_t st1 = UINT32_C(1);
          uint64_t kth_null = UINT64_C(0);
          void* p_tk_t[11] = {ti_in,  &slice64, &k5,     &lg_true_dirty, &rows4,   &st1,
                              ti_val, &st1,     ti_idx,  &st1,           &kth_null};
          void* p_tk_f[11] = {ti_in,  &slice64, &k5,     &lg_false_dirty, &rows4,   &st1,
                              ti_val, &st1,     ti_idx,  &st1,            &kth_null};
          (void)memset(ti_in, 0, sizeof(ti_in));
          (void)memset(ti_val, 0, sizeof(ti_val));
          (void)memset(ti_idx, 0, sizeof(ti_idx));
          (void)memcpy(ti_in, &p0_d, 8U);
          (void)memcpy(ti_in + 8U, sz2, 8U);
          (void)memcpy(ti_in + 108U, st_in, 8U);
          (void)memcpy(ti_in + 208U, &dm2, 4U);
          (void)memcpy(ti_val, &p1_d, 8U);
          (void)memcpy(ti_val + 8U, sz2, 8U);
          (void)memcpy(ti_val + 108U, st_tk, 8U);
          (void)memcpy(ti_val + 208U, &dm2, 4U);
          (void)memcpy(ti_idx, &p2_d, 8U);
          (void)memcpy(ti_idx + 8U, sz2, 8U);
          (void)memcpy(ti_idx + 108U, st_tk, 8U);
          (void)memcpy(ti_idx + 208U, &dm2, 4U);

          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_topk, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(64),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_tk_t,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[3].value == UINT64_C(4) &&
                  entries[4].value == ((UINT64_C(1) << 2U) | (UINT64_C(1) << 5U)) &&
                  entries[5].value == UINT64_C(64) && entries[6].value == UINT64_C(5) &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1),
              214);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_topk, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(64),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_tk_f,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[4].value == (UINT64_C(1) << 5U),
              215);

          /* radixSortKVInPlace & bitonicSortKVInPlace (4 subphases each) */
          {
            uint32_t desc1 = UINT32_C(0x2001);
            uint32_t comp_dummy = UINT32_C(0);
            void* p_rs[7] = {ti_in, &rows4, &slice64, &st1, ti_idx, &st1, &desc1};
            void* p_bs[7] = {ti_in, &rows4, &slice64, &st1, ti_idx, &st1, &comp_dummy};
            uint32_t before_rs = UINT32_C(0);
            (void)memcpy(ti_idx + 108U, st_in, 8U);
            before_rs =
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
            MF_TEST_REQUIRE(
                cuLaunchKernel(fn_rsort, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(32),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rs,
                               (void**)0) == CUDA_SUCCESS &&
                    cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                    atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                            before_rs ==
                        UINT32_C(4),
                216);
            MF_TEST_REQUIRE(
                cuLaunchKernel(fn_bsort, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(16),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_bs,
                               (void**)0) == CUDA_SUCCESS &&
                    cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
                217);
          }
        }

        MF_TEST_REQUIRE(cuLibraryUnload(ws3_lib) == CUDA_SUCCESS &&
                            cuMemFree_v2(w_buf3) == CUDA_SUCCESS &&
                            cuMemFree_v2(w_buf2) == CUDA_SUCCESS &&
                            cuMemFree_v2(w_buf1) == CUDA_SUCCESS &&
                            cuMemFree_v2(w_buf0) == CUDA_SUCCESS &&
                            cuCtxDestroy_v2(context) == CUDA_SUCCESS,
                        218);
        context = (CUcontext)0;
      }
    }
  }

  /* Batch 112 WS3: 64x multi_tensor contiguous-chunk coalescer + Stock PyTorch 2.11
     general-compute CUDA driver wiring (N-ary/i64 cat, extrema, comparisons, bool->numeric
     cast, masked_fill, clamp(lo,hi)/log/tanh, cumsum, F.interpolate nearest2d/bilinear2d). */
  {
    CUlibrary b112_lib = (CUlibrary)0;
    CUmodule b112_mod = (CUmodule)0;
    CUdeviceptr b_buf0 = (CUdeviceptr)0;
    CUdeviceptr b_buf1 = (CUdeviceptr)0;
    CUdeviceptr b_buf2 = (CUdeviceptr)0;
    CUdeviceptr b_buf3 = (CUdeviceptr)0;
    mf_argument_block_header_v1 hdr;
    mf_argument_entry_v1 entries[16];

    mf_cuda_provider_test_reset_v1();
    MF_TEST_REQUIRE(mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
                        cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
                        cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                        cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&b_buf0, (size_t)36U * 1024U * 1024U) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&b_buf1, (size_t)36U * 1024U * 1024U) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&b_buf2, (size_t)4U * 1024U * 1024U) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&b_buf3, (size_t)4U * 1024U * 1024U) == CUDA_SUCCESS &&
                        cuLibraryLoadData(&b112_lib, ".version 9.0\n", (CUjit_option*)0,
                                          (void**)0, UINT32_C(0), (CUjit_option*)0, (void**)0,
                                          UINT32_C(0)) == CUDA_SUCCESS &&
                        cuLibraryGetModule(&b112_mod, b112_lib) == CUDA_SUCCESS,
                    221);

    /* Part A: 64x multi_tensor contiguous-chunk coalescer (normal, 65535*128 cap,
       lpnorm coalescing + aux tail-zeroing, and CUDA Graph capture). */
    {
      CUfunction fn_mt_mul = (CUfunction)0;
      CUfunction fn_mt_lp = (CUfunction)0;
      uint8_t mt_meta_buf[4096];
      uint32_t mt_depth = UINT32_C(1);
      uint32_t mt_max_t = UINT32_C(110);
      size_t numel_off = (size_t)mt_depth * (size_t)mt_max_t * (size_t)8;
      size_t b2t_off = numel_off + (size_t)mt_max_t * (size_t)8;
      size_t b2c_off = b2t_off + (size_t)320;
      uint64_t p_t0 = (uint64_t)b_buf0;
      uint64_t p_t1 = (uint64_t)b_buf1;
      int64_t n_t0 = INT64_C(6) * INT64_C(65536);
      int64_t n_t1 = INT64_C(4) * INT64_C(65536);
      float sc_val = 2.0f;
      uint32_t dummy_f = UINT32_C(0);
      void* p_mt[4] = {mt_meta_buf, &dummy_f, &sc_val, &sc_val};
      uint32_t before_mt = UINT32_C(0);

      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_mt_mul, b112_mod,
              "_ZN2at6native25multi_tensor_apply_kernelILi2048E21TensorListMetadataILi1EE"
              "23BinaryOpScalarFunctorIfSt10multipliesIfEEJfEEEvT0_T1_DpT2_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mt_lp, b112_mod,
                  "_ZN2at6native25multi_tensor_apply_kernelILi2048E21TensorListMetadataILi1EE"
                  "13LpNormFunctorIfEEJPiPfiEEEvT0_T1_DpT2_") == CUDA_SUCCESS,
          222);

      /* 10 blocks across 2 tensors (6 + 4 contiguous chunks) -> coalesces to 2 dispatches! */
      (void)memset(mt_meta_buf, 0, sizeof(mt_meta_buf));
      (void)memcpy(mt_meta_buf + 0U, &p_t0, 8U);
      (void)memcpy(mt_meta_buf + 8U, &p_t1, 8U);
      (void)memcpy(mt_meta_buf + numel_off + 0U, &n_t0, 8U);
      (void)memcpy(mt_meta_buf + numel_off + 8U, &n_t1, 8U);
      for (uint32_t bi = 0U; bi < 6U; ++bi) {
        int32_t ci = (int32_t)bi;
        mt_meta_buf[b2t_off + bi] = UINT8_C(0);
        (void)memcpy(mt_meta_buf + b2c_off + (size_t)bi * 4U, &ci, 4U);
      }
      for (uint32_t bi = 0U; bi < 4U; ++bi) {
        int32_t ci = (int32_t)bi;
        mt_meta_buf[b2t_off + 6U + bi] = UINT8_C(1);
        (void)memcpy(mt_meta_buf + b2c_off + (size_t)(6U + bi) * 4U, &ci, 4U);
      }
      before_mt = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_mt_mul, UINT32_C(10), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_mt,
                         (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                      before_mt ==
                  UINT32_C(2) &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(262144) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(512),
          223);

      /* Cap at 65535*128: 130 contiguous chunks of one 8,519,680-elem tensor -> 2 dispatches
         (127 chunks = 8,323,072 elems [grid_x=65024 <= 65535], then 3 chunks = 196,608). */
      {
        int64_t n_big = INT64_C(130) * INT64_C(65536);
        (void)memset(mt_meta_buf, 0, sizeof(mt_meta_buf));
        (void)memcpy(mt_meta_buf + 0U, &p_t0, 8U);
        (void)memcpy(mt_meta_buf + numel_off + 0U, &n_big, 8U);
        for (uint32_t bi = 0U; bi < 130U; ++bi) {
          int32_t ci = (int32_t)bi;
          mt_meta_buf[b2t_off + bi] = UINT8_C(0);
          (void)memcpy(mt_meta_buf + b2c_off + (size_t)bi * 4U, &ci, 4U);
        }
        before_mt = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_mt_mul, UINT32_C(130), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_mt,
                           (void**)0) == CUDA_SUCCESS &&
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                        before_mt ==
                    UINT32_C(2) &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[4].value == UINT64_C(196608) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(384),
            224);
      }

      /* lpnorm (mt_is_lpnorm == 1) coalesces contiguous chunks of the same tensor into 1
         dispatch with aux = run_len - 1 (tail slots zeroed by thread 0 in general-lpnorm-f32). */
      {
        uint64_t lp_out = (uint64_t)b_buf2;
        int32_t lp_mc = INT32_C(4);
        int32_t lp_start = INT32_C(0);
        void* p_lp[5] = {mt_meta_buf, &dummy_f, &lp_out, &lp_mc, &lp_start};
        int64_t n_lp = INT64_C(4) * INT64_C(65536);
        (void)memset(mt_meta_buf, 0, sizeof(mt_meta_buf));
        (void)memcpy(mt_meta_buf + 0U, &p_t0, 8U);
        (void)memcpy(mt_meta_buf + numel_off + 0U, &n_lp, 8U);
        for (uint32_t bi = 0U; bi < 4U; ++bi) {
          int32_t ci = (int32_t)bi;
          mt_meta_buf[b2t_off + bi] = UINT8_C(0);
          (void)memcpy(mt_meta_buf + b2c_off + (size_t)bi * 4U, &ci, 4U);
        }
        before_mt = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_mt_lp, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_lp,
                           (void**)0) == CUDA_SUCCESS &&
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                        before_mt ==
                    UINT32_C(1) &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[2].value == UINT64_C(262144) &&
                entries[3].value == UINT64_C(0) &&
                entries[4].value == UINT64_C(0) &&
                entries[5].value == ((UINT64_C(3) << 16U) | UINT64_C(3)) &&
                (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(4),
            225);

        /* Two tensors (3 + 2 contiguous chunks) -> 2 dispatches (second has dst_off=4, aux=1). */
        int64_t n_lp0 = INT64_C(3) * INT64_C(65536);
        int64_t n_lp1 = INT64_C(2) * INT64_C(65536);
        (void)memset(mt_meta_buf, 0, sizeof(mt_meta_buf));
        (void)memcpy(mt_meta_buf + 0U, &p_t0, 8U);
        (void)memcpy(mt_meta_buf + 8U, &p_t1, 8U);
        (void)memcpy(mt_meta_buf + numel_off + 0U, &n_lp0, 8U);
        (void)memcpy(mt_meta_buf + numel_off + 8U, &n_lp1, 8U);
        for (uint32_t bi = 0U; bi < 3U; ++bi) {
          int32_t ci = (int32_t)bi;
          mt_meta_buf[b2t_off + bi] = UINT8_C(0);
          (void)memcpy(mt_meta_buf + b2c_off + (size_t)bi * 4U, &ci, 4U);
        }
        for (uint32_t bi = 0U; bi < 2U; ++bi) {
          int32_t ci = (int32_t)bi;
          mt_meta_buf[b2t_off + 3U + bi] = UINT8_C(1);
          (void)memcpy(mt_meta_buf + b2c_off + (size_t)(3U + bi) * 4U, &ci, 4U);
        }
        before_mt = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_mt_lp, UINT32_C(5), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_lp,
                           (void**)0) == CUDA_SUCCESS &&
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                        before_mt ==
                    UINT32_C(2) &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[2].value == UINT64_C(131072) &&
                entries[3].value == UINT64_C(4) &&
                entries[5].value == ((UINT64_C(1) << 16U) | UINT64_C(1)) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2),
            253);

        /* Non-contiguous lpnorm chunk indices (0, 2) must NOT coalesce -> 2 dispatches, aux=0. */
        (void)memset(mt_meta_buf, 0, sizeof(mt_meta_buf));
        (void)memcpy(mt_meta_buf + 0U, &p_t0, 8U);
        (void)memcpy(mt_meta_buf + numel_off + 0U, &n_lp, 8U);
        {
          int32_t c0 = INT32_C(0);
          int32_t c2 = INT32_C(2);
          mt_meta_buf[b2t_off + 0U] = UINT8_C(0);
          mt_meta_buf[b2t_off + 1U] = UINT8_C(0);
          (void)memcpy(mt_meta_buf + b2c_off + 0U, &c0, 4U);
          (void)memcpy(mt_meta_buf + b2c_off + 4U, &c2, 4U);
        }
        before_mt = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_mt_lp, UINT32_C(2), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_lp,
                           (void**)0) == CUDA_SUCCESS &&
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                        before_mt ==
                    UINT32_C(2) &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[2].value == UINT64_C(65536) &&
                entries[3].value == UINT64_C(2) &&
                entries[5].value == UINT64_C(0),
            254);
      }

      /* CUDA Graph capture with coalesced multi_tensor launch records exactly 2 nodes! */
      {
        typedef CUresult (*b112_begin_cap_fn)(CUstream, CUstreamCaptureMode);
        typedef CUresult (*b112_end_cap_fn)(CUstream, CUgraph*);
        typedef CUresult (*b112_get_nodes_fn)(CUgraph, CUgraphNode*, size_t*);
        typedef CUresult (*b112_graph_launch_fn)(CUgraphExec, CUstream);
        typedef CUresult (*b112_graph_destroy_fn)(CUgraph);
        typedef CUresult (*b112_graph_exec_destroy_fn)(CUgraphExec);
        void* fp_bc = (void*)0;
        void* fp_ec = (void*)0;
        void* fp_gn = (void*)0;
        void* fp_gl = (void*)0;
        void* fp_gd = (void*)0;
        void* fp_ge = (void*)0;
        CUdriverProcAddressQueryResult qr = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        CUstream cap_s = (CUstream)0;
        CUgraph cap_g = (CUgraph)0;
        CUgraphExec cap_e = (CUgraphExec)0;
        CUDA_GRAPH_INSTANTIATE_PARAMS inst_p;
        size_t cap_nodes = (size_t)0;
        (void)memset(&inst_p, 0, sizeof(inst_p));
        (void)memset(mt_meta_buf, 0, sizeof(mt_meta_buf));
        (void)memcpy(mt_meta_buf + 0U, &p_t0, 8U);
        (void)memcpy(mt_meta_buf + 8U, &p_t1, 8U);
        (void)memcpy(mt_meta_buf + numel_off + 0U, &n_t0, 8U);
        (void)memcpy(mt_meta_buf + numel_off + 8U, &n_t1, 8U);
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
          int32_t ci = (int32_t)bi;
          mt_meta_buf[b2t_off + bi] = UINT8_C(0);
          (void)memcpy(mt_meta_buf + b2c_off + (size_t)bi * 4U, &ci, 4U);
        }
        for (uint32_t bi = 0U; bi < 4U; ++bi) {
          int32_t ci = (int32_t)bi;
          mt_meta_buf[b2t_off + 6U + bi] = UINT8_C(1);
          (void)memcpy(mt_meta_buf + b2c_off + (size_t)(6U + bi) * 4U, &ci, 4U);
        }
        MF_TEST_REQUIRE(
            cuGetProcAddress_v2("cuStreamBeginCapture", &fp_bc, 12000, UINT64_C(0), &qr) ==
                    CUDA_SUCCESS &&
                cuGetProcAddress_v2("cuStreamEndCapture", &fp_ec, 12000, UINT64_C(0), &qr) ==
                    CUDA_SUCCESS &&
                cuGetProcAddress_v2("cuGraphGetNodes", &fp_gn, 12000, UINT64_C(0), &qr) ==
                    CUDA_SUCCESS &&
                cuGetProcAddress_v2("cuGraphLaunch", &fp_gl, 12000, UINT64_C(0), &qr) ==
                    CUDA_SUCCESS &&
                cuGetProcAddress_v2("cuGraphDestroy", &fp_gd, 12000, UINT64_C(0), &qr) ==
                    CUDA_SUCCESS &&
                cuGetProcAddress_v2("cuGraphExecDestroy", &fp_ge, 12000, UINT64_C(0), &qr) ==
                    CUDA_SUCCESS &&
                cuStreamCreate(&cap_s, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
                __extension__((b112_begin_cap_fn)fp_bc)(cap_s, CU_STREAM_CAPTURE_MODE_GLOBAL) ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_mt_mul, UINT32_C(10), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), cap_s, p_mt,
                               (void**)0) == CUDA_SUCCESS &&
                __extension__((b112_end_cap_fn)fp_ec)(cap_s, &cap_g) == CUDA_SUCCESS &&
                __extension__((b112_get_nodes_fn)fp_gn)(cap_g, (CUgraphNode*)0, &cap_nodes) ==
                    CUDA_SUCCESS &&
                cap_nodes == (size_t)2 &&
                cuGraphInstantiateWithParams(&cap_e, cap_g, &inst_p) == CUDA_SUCCESS &&
                __extension__((b112_graph_launch_fn)fp_gl)(cap_e, cap_s) == CUDA_SUCCESS &&
                cuStreamSynchronize(cap_s) == CUDA_SUCCESS &&
                __extension__((b112_graph_exec_destroy_fn)fp_ge)(cap_e) == CUDA_SUCCESS &&
                __extension__((b112_graph_destroy_fn)fp_gd)(cap_g) == CUDA_SUCCESS &&
                cuStreamDestroy_v2(cap_s) == CUDA_SUCCESS,
            226);
      }
    }

    /* Part B.1: N-ary (2..128) & i64 cat/stack + negative sentinel guards. */
    {
      CUfunction fn_cat4 = (CUfunction)0;
      CUfunction fn_cat8 = (CUfunction)0;
      uint8_t cat_meta[2800];
      uint32_t os_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      uint64_t out_p = (uint64_t)b_buf0;
      uint64_t s0_p = (uint64_t)b_buf1;
      uint64_t s1_p = (uint64_t)b_buf2;
      uint64_t s2_p = (uint64_t)b_buf3;
      uint32_t cdim = UINT32_C(1);
      uint32_t trail = UINT32_C(4);
      void* p_cat[5] = {&out_p, cat_meta, os_buf, &cdim, &trail};
      const size_t off_b = 128U * 8U;
      const size_t dim_b = 128U * 8U + 128U * 4U;
      const size_t el_b = 128U * 8U + 256U * 4U;
      const size_t cg_b = 128U * 8U + 384U * 4U;
      uint32_t before_cat = UINT32_C(0);

      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_cat4, b112_mod,
              "_ZN2at6native30CatArrayBatchedCopy_vectorizedINS0_10OpaqueTypeILj4EEEjLi1ELi128ELi1EEEv") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_cat8, b112_mod,
                  "_ZN2at6native19CatArrayBatchedCopyINS0_10OpaqueTypeILj8EEEjLi1ELi128ELi1EEEv") ==
                  CUDA_SUCCESS,
          227);

      /* 4-source f32 cat on dim=1 (outer=2, trailing=4, dims=[2, 0, 3, 1]) -> 3 dispatches (skips empty). */
      (void)memset(cat_meta, 0, sizeof(cat_meta));
      {
        uint64_t sp[4] = {s0_p, UINT64_C(0), s1_p, s2_p};
        uint32_t so[4] = {0U, 2U, 2U, 5U};
        uint32_t sd[4] = {2U, 0U, 3U, 1U};
        uint32_t se[4] = {16U, 0U, 24U, 8U};
        uint8_t sc[4] = {1U, 1U, 1U, 1U};
        (void)memcpy(cat_meta, sp, sizeof(sp));
        (void)memcpy(cat_meta + off_b, so, sizeof(so));
        (void)memcpy(cat_meta + dim_b, sd, sizeof(sd));
        (void)memcpy(cat_meta + el_b, se, sizeof(se));
        (void)memcpy(cat_meta + cg_b, sc, sizeof(sc));
      }
      before_cat = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_cat4, UINT32_C(1), UINT32_C(4), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cat,
                         (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                      before_cat ==
                  UINT32_C(3) &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
              entries[4].value == UINT64_C(8) &&
              entries[5].value == (UINT64_C(0) | (UINT64_C(6) << 2U)) &&
              entries[6].value == UINT64_C(2) && entries[8].value == UINT64_C(6) &&
              entries[11].value == UINT64_C(5) && entries[13].value == UINT64_C(24),
          228);

      /* 2-source i64 cat -> 2 dispatches with dt=3 (mode 6). */
      (void)memset(cat_meta, 0, sizeof(cat_meta));
      cdim = UINT32_C(0);
      trail = UINT32_C(1);
      {
        uint64_t sp[2] = {s0_p, s1_p};
        uint32_t so[2] = {0U, 8U};
        uint32_t sd[2] = {8U, 12U};
        uint32_t se[2] = {8U, 12U};
        uint8_t sc[2] = {1U, 1U};
        (void)memcpy(cat_meta, sp, sizeof(sp));
        (void)memcpy(cat_meta + off_b, so, sizeof(so));
        (void)memcpy(cat_meta + dim_b, sd, sizeof(sd));
        (void)memcpy(cat_meta + el_b, se, sizeof(se));
        (void)memcpy(cat_meta + cg_b, sc, sizeof(sc));
      }
      before_cat = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_cat8, UINT32_C(1), UINT32_C(2), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cat,
                         (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                      before_cat ==
                  UINT32_C(2) &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(3) | (UINT64_C(6) << 2U)) &&
              entries[11].value == UINT64_C(8),
          229);

      /* Negative regression guards: 3x6 sentinel, 32x6 sentinel, total<16, non-contiguous. */
      (void)memset(cat_meta, 0, sizeof(cat_meta));
      for (uint32_t i = 0U; i < 32U; ++i) {
        uint32_t so = i * 6U;
        uint32_t sd = 6U;
        uint32_t se = 6U;
        uint8_t sc = 1U;
        (void)memcpy(cat_meta + (size_t)i * 8U, &s0_p, 8U);
        (void)memcpy(cat_meta + off_b + (size_t)i * 4U, &so, 4U);
        (void)memcpy(cat_meta + dim_b + (size_t)i * 4U, &sd, 4U);
        (void)memcpy(cat_meta + el_b + (size_t)i * 4U, &se, 4U);
        (void)memcpy(cat_meta + cg_b + (size_t)i, &sc, 1U);
      }
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_cat4, UINT32_C(1), UINT32_C(3), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cat,
                         (void**)0) == CUDA_ERROR_NOT_SUPPORTED &&
              cuLaunchKernel(fn_cat4, UINT32_C(1), UINT32_C(32), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cat,
                             (void**)0) == CUDA_ERROR_NOT_SUPPORTED,
          230);
      {
        uint8_t zero_c = 0U;
        (void)memcpy(cat_meta + cg_b + 1U, &zero_c, 1U);
        MF_TEST_REQUIRE(cuLaunchKernel(fn_cat4, UINT32_C(1), UINT32_C(4), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0),
                                       (CUstream)0, p_cat, (void**)0) == CUDA_ERROR_NOT_SUPPORTED,
                        231);
      }
    }

    /* Part B.2: argmax / argmin / max(dim) / min(dim) / amax / amin + legacy i32-6 guard. */
    {
      CUfunction fn_amx16 = (CUfunction)0;
      CUfunction fn_amn32 = (CUfunction)0;
      CUfunction fn_mx2 = (CUfunction)0;
      CUfunction fn_minnan_f32 = (CUfunction)0;
      CUfunction fn_maxnan_i32 = (CUfunction)0;
      uint8_t rop[1200];
      void* p_red[1] = {rop};
      uint64_t src_p = (uint64_t)b_buf1;
      uint64_t dst0_p = (uint64_t)b_buf2;
      uint64_t dst1_p = (uint64_t)b_buf3;

      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_amx16, b112_mod,
              "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIN3c104HalfENS0_9ArgMaxOpsIS3_EEjliLi4EEEEEvT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_amn32, b112_mod,
                  "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIiNS0_9ArgMinOpsIiEEjliLi4EEEEEvT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mx2, b112_mod,
                  "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_6MaxOpsIfEEjfiLi4EEEEEvT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_minnan_f32, b112_mod,
                  "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_13MinNanFunctorIfEEjfiLi4EEEEEvT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_maxnan_i32, b112_mod,
                  "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIiNS0_13MaxNanFunctorIiEEjiiLi4EEEEEvT1_") ==
                  CUDA_SUCCESS,
          232);

      /* ArgMax f16 middle dim [2, 8, 4] -> outer=2, N=8, inner=4: general-topk K=1 skip_val=1 nan_wins=1. */
      {
        const uint32_t cfg_off = 24U;
        const uint32_t ico = cfg_off + 64U;
        const uint32_t oco = ico + 404U;
        const uint32_t roff = oco + 508U;
        int32_t cfg[3] = {16, 8, 8};
        int32_t in_d = 1, out_d = 2;
        uint32_t in_sz = 8U, in_st = 8U; /* inner=4 * 2B = 8B */
        uint32_t os0 = 4U, os1 = 2U;
        uint32_t ost0[2] = {8U, 2U};   /* dst(i64)=8B, src(f16)=2B */
        uint32_t ost1[2] = {32U, 64U}; /* dst=4*8B, src=8*4*2B */
        (void)memset(rop, 0, sizeof(rop));
        (void)memcpy(rop + cfg_off, cfg, sizeof(cfg));
        (void)memcpy(rop + ico, &in_d, 4U);
        (void)memcpy(rop + ico + 4U, &in_sz, 4U);
        (void)memcpy(rop + ico + 304U, &in_st, 4U);
        (void)memcpy(rop + oco, &out_d, 4U);
        (void)memcpy(rop + oco + 4U, &os0, 4U);
        (void)memcpy(rop + oco + 16U, &os1, 4U);
        (void)memcpy(rop + oco + 304U, ost0, sizeof(ost0));
        (void)memcpy(rop + oco + 312U, ost1, sizeof(ost1));
        (void)memcpy(rop + roff, &src_p, 8U);
        (void)memcpy(rop + roff + 8U, &dst0_p, 8U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_amx16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_red,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[3].value == UINT64_C(8) &&
                entries[4].value ==
                    (UINT64_C(2) | (UINT64_C(1) << 2U) | (UINT64_C(1) << 5U) |
                     (UINT64_C(1) << 6U) | (UINT64_C(1) << 8U)) &&
                entries[5].value == UINT64_C(8) && entries[6].value == UINT64_C(1) &&
                entries[7].value == UINT64_C(4) && entries[8].value == UINT64_C(32) &&
                entries[9].value == UINT64_C(4),
            233);
      }

      /* 2-output 6MaxOps f32 [4, 8] + ArgMin i32 [4, 8] + multi-dim MinNanFunctor f32 (op=3)
         + legacy 6-elem i32 MaxNanFunctor guard. */
      {
        const uint32_t cfg_off = 24U;
        const uint32_t ico = cfg_off + 64U;
        const uint32_t oco = ico + 404U;
        const uint32_t roff = oco + 508U;
        int32_t cfg[3] = {16, 8, 4};
        int32_t in_d = 1, out_d = 1;
        uint32_t in_sz = 8U, in_st = 4U;
        uint32_t os0 = 4U;
        uint32_t ost0[2] = {4U, 32U};
        (void)memset(rop, 0, sizeof(rop));
        (void)memcpy(rop + cfg_off, cfg, sizeof(cfg));
        (void)memcpy(rop + ico, &in_d, 4U);
        (void)memcpy(rop + ico + 4U, &in_sz, 4U);
        (void)memcpy(rop + ico + 304U, &in_st, 4U);
        (void)memcpy(rop + oco, &out_d, 4U);
        (void)memcpy(rop + oco + 4U, &os0, 4U);
        (void)memcpy(rop + oco + 304U, ost0, sizeof(ost0));
        (void)memcpy(rop + roff, &src_p, 8U);
        (void)memcpy(rop + roff + 8U, &dst0_p, 8U);
        (void)memcpy(rop + roff + 16U, &dst1_p, 8U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_mx2, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_red,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[4].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 2U) | (UINT64_C(1) << 5U) |
                     (UINT64_C(1) << 8U)),
            234);

        /* ArgMin i32 (dst0 stride = 8B for int64!). */
        ost0[0] = 8U;
        (void)memcpy(rop + oco + 304U, ost0, sizeof(ost0));
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_amn32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_red,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[4].value ==
                    (UINT64_C(3) | (UINT64_C(0) << 2U) | (UINT64_C(1) << 5U) |
                     (UINT64_C(1) << 6U) | (UINT64_C(1) << 8U)),
            235);

        /* Multi-dim MinNanFunctor f32 (in_n == 2) -> general-reduce-strided op=3. */
        {
          int32_t cfg2[3] = {4, 32, 3};
          int32_t in_d2 = 2;
          uint32_t isz0 = 8U, isz1 = 4U;
          uint32_t ist0 = 4U, ist1 = 96U;
          uint32_t os_m = 3U;
          uint32_t ost_m[2] = {4U, 32U};
          (void)memset(rop, 0, sizeof(rop));
          (void)memcpy(rop + cfg_off, cfg2, sizeof(cfg2));
          (void)memcpy(rop + ico, &in_d2, 4U);
          (void)memcpy(rop + ico + 4U, &isz0, 4U);
          (void)memcpy(rop + ico + 16U, &isz1, 4U);
          (void)memcpy(rop + ico + 304U, &ist0, 4U);
          (void)memcpy(rop + ico + 308U, &ist1, 4U);
          (void)memcpy(rop + oco, &out_d, 4U);
          (void)memcpy(rop + oco + 4U, &os_m, 4U);
          (void)memcpy(rop + oco + 304U, ost_m, sizeof(ost_m));
          (void)memcpy(rop + roff, &src_p, 8U);
          (void)memcpy(rop + roff + 8U, &dst0_p, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_minnan_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_red,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[4].value ==
                      (UINT64_C(0) | (UINT64_C(3) << 2U) | (UINT64_C(2) << 4U) |
                       (UINT64_C(1) << 8U)),
              236);
        }

        /* Legacy 6-elem 1D i32 MaxNanFunctor guard -> stays on legacy reduce-max-i32 (4 entries). */
        {
          uint32_t count6 = UINT32_C(6);
          (void)memset(rop, 0, sizeof(rop));
          (void)memcpy(rop + 12U, &count6, 4U);
          (void)memcpy(rop + 984U, &src_p, 8U);
          (void)memcpy(rop + 992U, &dst0_p, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_maxnan_i32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(32),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_red,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(4) && entries[3].value == UINT64_C(6),
              237);
        }
      }
    }

    /* Part B.3 + B.4 + B.5: Comparisons, bool->numeric cast, masked_fill, clamp(lo,hi), log, tanh. */
    {
      CUfunction fn_eq_i64 = (CUfunction)0;
      CUfunction fn_sc_f32 = (CUfunction)0;
      CUfunction fn_au_f16 = (CUfunction)0;
      CUfunction fn_bc_le = (CUfunction)0;
      CUfunction fn_leg_eq6 = (CUfunction)0;
      CUfunction fn_leg_gt6 = (CUfunction)0;
      CUfunction fn_leg_lt4 = (CUfunction)0;
      CUfunction fn_b2f32 = (CUfunction)0;
      CUfunction fn_b2i64 = (CUfunction)0;
      CUfunction fn_mfill_f32 = (CUfunction)0;
      CUfunction fn_mfill_i64_bc = (CUfunction)0;
      CUfunction fn_clamp_bf16 = (CUfunction)0;
      CUfunction fn_log_f16 = (CUfunction)0;
      CUfunction fn_tanh_bf16 = (CUfunction)0;

      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_eq_i64, b112_mod,
              "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BinaryFunctorIllb"
              "16CompareEqFunctorIlEEESt5arrayIPcLm3EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_sc_f32, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E"
                  "21compare_scalar_kernelIfESt5arrayIPcLm2EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_au_f16, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13AUnaryFunctorIN3c104HalfES4_b"
                  "14CompareFunctorIS4_EEESt5arrayIPcLm2EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bc_le, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastI"
                  "14CompareFunctorIfEEEEviT1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_leg_eq6, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BinaryFunctorIiib"
                  "16CompareEqFunctorIiEEESt5arrayIPcLm3EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_leg_gt6, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E"
                  "14CompareFunctorIiESt5arrayIPcLm3EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_leg_lt4, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E"
                  "14CompareFunctorIfESt5arrayIPcLm3EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_b2f32, b112_mod,
                  "_ZN2at6native27unrolled_elementwise_kernelIZNS0_23direct_copy_kernel_cudaEUlfE_"
                  "12LoadWithCastILi1EE16StoreWithoutCastEEviT0_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_b2i64, b112_mod,
                  "_ZN2at6native27unrolled_elementwise_kernelIZNS0_23direct_copy_kernel_cudaEUllE_"
                  "12LoadWithCastILi1EE16StoreWithoutCastEEviT0_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mfill_f32, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E"
                  "18masked_fill_kernelEUlfbE_St5arrayIPcLm3EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mfill_i64_bc, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi2E"
                  "22gpu_kernel_impl_nocast18masked_fill_kernelEUllbE_EEviT1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_clamp_bf16, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E"
                  "TensorCompare_launch_clamp_scalar_8BFloat16_St5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_log_f16, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E"
                  "15log_kernel_cudaEUlN3c104HalfEE_St5arrayIPcLm2EEEEviT0_T1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_tanh_bf16, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E"
                  "16tanh_kernel_cudaEUlN3c108BFloat16EE_St5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS,
          238);

      {
        uint32_t n16 = UINT32_C(16);
        uint32_t n6 = UINT32_C(6);
        uint32_t n4 = UINT32_C(4);
        void* d3[3] = {(void*)(uintptr_t)b_buf0, (void*)(uintptr_t)b_buf1,
                       (void*)(uintptr_t)b_buf2};
        uint32_t f_ne[2] = {UINT32_C(1), UINT32_C(0)};
        uint32_t f_ge_sc[2] = {UINT32_C(0), UINT32_C(0x3fc00000)}; /* GE=0, 1.5f */
        uint32_t f_au_lt16[2] = {UINT32_C(3), UINT32_C(0x3c00)};   /* LT=3 -> flipped GT=4, f16 1.0 */
        uint32_t f_eq0 = UINT32_C(0);
        uint32_t f_gt1 = UINT32_C(1);
        uint32_t f_lt3 = UINT32_C(3);
        void* p_ne[3] = {&n16, f_ne, d3};
        void* p_sc[3] = {&n16, f_ge_sc, d3};
        void* p_au[3] = {&n16, f_au_lt16, d3};
        void* p_leq[3] = {&n6, &f_eq0, d3};
        void* p_lgt[3] = {&n6, &f_gt1, d3};
        void* p_llt[3] = {&n4, &f_lt3, d3};

        /* i64 != -> mode 6, dt=4, cmp_op=1 */
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_eq_i64, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ne,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == (UINT64_C(6) | (UINT64_C(4) << 4U) | (UINT64_C(1) << 8U)),
            239);
        /* f32 >= scalar (compare_scalar_kernel: no flip, GE=0 -> cmp_op=5, rhs_sc=1) */
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_sc_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_sc,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value ==
                    (UINT64_C(6) | (UINT64_C(0) << 4U) | (UINT64_C(5) << 8U) |
                     (UINT64_C(1) << 12U)) &&
                entries[13].value == UINT64_C(0x3fc00000),
            240);
        /* f16 AUnaryFunctor LT -> flipped to GT (cmp_op=4), raw u16 sc_lo=0x3c00 */
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_au_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_au,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value ==
                    (UINT64_C(6) | (UINT64_C(1) << 4U) | (UINT64_C(4) << 8U) |
                     (UINT64_C(1) << 12U)) &&
                entries[13].value == UINT64_C(0x3c00),
            241);
        /* 2D broadcast f32 <= (op=2 -> cmp_op=3, dm=1) */
        {
          uint8_t bc_cl[660];
          int32_t dm2 = 2;
          uint32_t s0 = 4U, s1 = 4U;
          uint32_t st_d0[3] = {1U, 4U, 4U};
          uint32_t st_d1[3] = {4U, 16U, 0U}; /* b broadcast across dim1 */
          uint64_t pt3[3] = {(uint64_t)b_buf0, (uint64_t)b_buf1, (uint64_t)b_buf2};
          int32_t op_le = 2;
          void* p_bc[2] = {&n16, bc_cl};
          (void)memset(bc_cl, 0, sizeof(bc_cl));
          (void)memcpy(bc_cl, &dm2, 4U);
          (void)memcpy(bc_cl + 4U, &s0, 4U);
          (void)memcpy(bc_cl + 16U, &s1, 4U);
          (void)memcpy(bc_cl + 304U, st_d0, sizeof(st_d0));
          (void)memcpy(bc_cl + 316U, st_d1, sizeof(st_d1));
          (void)memcpy(bc_cl + 608U, pt3, sizeof(pt3));
          (void)memcpy(bc_cl + 632U, &op_le, 4U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_bc_le, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_bc,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value ==
                      (UINT64_C(6) | (UINT64_C(0) << 4U) | (UINT64_C(3) << 8U) |
                       (UINT64_C(1) << 16U)) &&
                  entries[6].value == UINT64_C(4) && entries[11].value == UINT64_C(0),
              242);
        }
        /* Legacy CPU-frontier comparison guards: eq-i32(6), gt-i32(6), lt-f32(4) -> 4-entry blocks. */
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_leg_eq6, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(64),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_leq,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(4) &&
                cuLaunchKernel(fn_leg_gt6, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(64),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_lgt,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(4) &&
                cuLaunchKernel(fn_leg_lt4, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(64),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_llt,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(4),
            243);

        /* bool -> f32 & bool -> i64 cast via general-mask-cond-u8 mode 7 (src_dtype == 11). */
        {
          uint8_t sd_bool = UINT8_C(11);
          uint32_t d_zero = UINT32_C(0);
          void* p_bc7[6] = {&n16, &d_zero, d3, &d_zero, &d_zero, &sd_bool};
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_b2f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_bc7,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(7) | (UINT64_C(0) << 4U)) &&
                  cuLaunchKernel(fn_b2i64, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                 UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_bc7,
                                 (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(7) | (UINT64_C(4) << 4U)),
              244);
        }

        /* masked_fill_kernel (f32 contiguous = 2 subphases, i64 2D broadcast = 3 subphases). */
        {
          float fill_neg_inf = -1.0e9f;
          void* p_mf[3] = {&n16, &fill_neg_inf, d3};
          uint32_t before_mf =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_mfill_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_mf,
                             (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                          before_mf ==
                      UINT32_C(2) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(0) | (UINT64_C(4) << 4U)) &&
                  entries[10].value == UINT64_C(0) && entries[13].value == UINT64_C(1),
              245);
        }
        {
          uint8_t mf_cl[660];
          int32_t dm2 = 2;
          uint32_t s0 = 4U, s1 = 4U;
          uint32_t st_d0[3] = {8U, 8U, 1U};
          uint32_t st_d1[3] = {32U, 32U, 0U}; /* mask broadcast across dim1 */
          uint64_t pt3[3] = {(uint64_t)b_buf0, (uint64_t)b_buf0, (uint64_t)b_buf2};
          int64_t fill_i64 = INT64_C(-100);
          void* p_mfb[2] = {&n16, mf_cl};
          uint32_t before_mf =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          (void)memset(mf_cl, 0, sizeof(mf_cl));
          (void)memcpy(mf_cl, &dm2, 4U);
          (void)memcpy(mf_cl + 4U, &s0, 4U);
          (void)memcpy(mf_cl + 16U, &s1, 4U);
          (void)memcpy(mf_cl + 304U, st_d0, sizeof(st_d0));
          (void)memcpy(mf_cl + 316U, st_d1, sizeof(st_d1));
          (void)memcpy(mf_cl + 608U, pt3, sizeof(pt3));
          (void)memcpy(mf_cl + 632U, &fill_i64, sizeof(fill_i64));
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_mfill_i64_bc, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_mfb,
                             (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                          before_mf ==
                      UINT32_C(3) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(0) | (UINT64_C(8) << 4U) | (UINT64_C(1) << 16U)) &&
                  entries[8].value == UINT64_C(0) && entries[10].value == UINT64_C(0) &&
                  entries[14].value == UINT64_C(4),
              246);
        }

        /* clamp(lo, hi) (mode 2 -> 2 subphases) + log (mode 19) + tanh (mode 20). */
        {
          uint32_t cl_mm[3] = {UINT32_C(2), UINT32_C(0xbf800000), UINT32_C(0x40000000)};
          void* p_cl[3] = {&n16, cl_mm, d3};
          uint32_t d_zero = UINT32_C(0);
          void* p_u[3] = {&n16, &d_zero, d3};
          uint32_t before_cl =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_clamp_bf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cl,
                             (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                          before_cl ==
                      UINT32_C(2) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(13) | UINT64_C(0x02000000)) &&
                  entries[6].value == UINT64_C(0x40000000) &&
                  cuLaunchKernel(fn_log_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                 UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_u,
                                 (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == UINT64_C(19) &&
                  cuLaunchKernel(fn_tanh_bf16, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_u, (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == UINT64_C(20),
              247);
        }
      }
    }

    /* Part B.6: torch.cumsum (CUB init no-op, CUB 1D scan, outer_dim, innermost_dim). */
    {
      CUfunction fn_scan_init = (CUfunction)0;
      CUfunction fn_scan_cub = (CUfunction)0;
      CUfunction fn_scan_out = (CUfunction)0;
      CUfunction fn_scan_in = (CUfunction)0;
      uint64_t dst_p = (uint64_t)b_buf0;
      uint64_t src_p = (uint64_t)b_buf1;
      uint32_t d_zero = UINT32_C(0);
      int32_t cub_n = INT32_C(64);
      void* p_init[2] = {&d_zero, &cub_n};
      void* p_cub[7] = {&src_p, &dst_p, &d_zero, &d_zero, &d_zero, &d_zero, &cub_n};
      uint32_t out_o = UINT32_C(2), out_i = UINT32_C(4), out_n = UINT32_C(8);
      void* p_out[5] = {&dst_p, &src_p, &out_o, &out_i, &out_n};
      uint32_t in_o = UINT32_C(3), in_n = UINT32_C(16);
      void* p_in[4] = {&dst_p, &src_p, &in_o, &in_n};
      uint32_t before_init = UINT32_C(0);

      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_scan_init, b112_mod,
              "_ZN14at_cuda_detail3cub20DeviceScanInitKernelINS0_13ScanTileStateIfLb1EEEEEvT_i") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_scan_cub, b112_mod,
                  "_ZN14at_cuda_detail3cub16DeviceScanKernelINS0_16DeviceScanPolicyIfSt4plusIfEE"
                  "9Policy900EPKfPfNS0_13ScanTileStateIfLb1EEES4_NS0_8NullTypeEifEEvT0_T1_T2_iT3_T4_T5_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_scan_out, b112_mod,
                  "_ZN2at6native28tensor_kernel_scan_outer_dimIljSt4plusIlEEEvPT_PKS4_jjjS4_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_scan_in, b112_mod,
                  "_ZN2at6native32tensor_kernel_scan_innermost_dimIN3c108BFloat16EjSt4plusIS3_EEEv") ==
                  CUDA_SUCCESS,
          248);

      before_init = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_scan_init, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_init,
                         (void**)0) == CUDA_SUCCESS &&
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) ==
                  before_init &&
              cuLaunchKernel(fn_scan_cub, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cub,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(1) &&
              entries[5].value == (UINT64_C(0) | (UINT64_C(7) << 2U)) &&
              entries[7].value == UINT64_C(64) && entries[13].value == UINT64_C(64) &&
              cuLaunchKernel(fn_scan_out, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_out,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
              entries[4].value == UINT64_C(8) &&
              entries[5].value == (UINT64_C(3) | (UINT64_C(7) << 2U)) &&
              entries[6].value == UINT64_C(2) && entries[7].value == UINT64_C(8) &&
              entries[10].value == UINT64_C(4) && entries[13].value == UINT64_C(32) &&
              cuLaunchKernel(fn_scan_in, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_in,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(3) &&
              entries[5].value == (UINT64_C(1) | (UINT64_C(7) << 2U)) &&
              entries[7].value == UINT64_C(16) && entries[10].value == UINT64_C(1),
          249);
    }

    /* Part B.7: F.interpolate nearest2d & bilinear2d fwd/bwd -> general-pool2d modes 9..12. */
    {
      CUfunction fn_nn_f = (CUfunction)0;
      CUfunction fn_nn_b = (CUfunction)0;
      CUfunction fn_bl_f = (CUfunction)0;
      CUfunction fn_bl_b = (CUfunction)0;
      uint64_t dst_p = (uint64_t)b_buf0;
      uint64_t src_p = (uint64_t)b_buf1;
      uint64_t nc4 = UINT64_C(4), n2 = UINT64_C(2), c2 = UINT64_C(2);
      uint64_t h4 = UINT64_C(4), w4 = UINT64_C(4), oh8 = UINT64_C(8), ow8 = UINT64_C(8);
      float sc_half = 0.5f;
      float sc_two = 2.0f;
      void* p_nnf[9] = {&src_p, &dst_p, &nc4, &h4, &w4, &oh8, &ow8, &sc_half, &sc_half};
      void* p_nnb[10] = {&src_p, &n2, &c2, &oh8, &ow8, &h4, &w4, &dst_p, &sc_two, &sc_two};
      int32_t bl_n = INT32_C(64);
      int32_t h4_i = INT32_C(4), w4_i = INT32_C(4), oh8_i = INT32_C(8), ow8_i = INT32_C(8);
      uint8_t ac1 = UINT8_C(1), ac0 = UINT8_C(0);
      struct {
        uint64_t data;
        int64_t sizes[4];
        int64_t strides[4];
      } pta_in = {src_p, {2, 2, 4, 4}, {32, 16, 4, 1}},
        pta_out = {dst_p, {2, 2, 8, 8}, {128, 64, 8, 1}};
      void* p_blf[6] = {&bl_n, &sc_half, &sc_half, &ac1, &pta_in, &pta_out};
      void* p_blb[10] = {&nc4,    &h4_i,    &w4_i, &oh8_i, &ow8_i,
                         &sc_half, &sc_half, &ac0,  &dst_p, &src_p};

      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_nn_f, b112_mod,
              "_ZN2at6native28upsample_nearest2d_out_frameIfXadL_ZNS0_37nearest_neighbor_compute_source_indexEfiiEEEEv") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_nn_b, b112_mod,
                  "_ZN2at6native37upsample_nearest2d_backward_out_frameIN3c104HalfEfXadL_ZNS0_40nearest_neighbor_bw_compute_source_indexEfiiEEEEv") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bl_f, b112_mod,
                  "_ZN2at6native29upsample_bilinear2d_out_frameIN3c108BFloat16EfEEviT0_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bl_b, b112_mod,
                  "_ZN2at6native38upsample_bilinear2d_backward_out_frameIffEEvmiiiiT0_") ==
                  CUDA_SUCCESS,
          250);

      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_nn_f, UINT32_C(2), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_nnf,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(256) &&
              entries[5].value == (UINT64_C(0) | (UINT64_C(9) << 2U)) &&
              entries[10].value == UINT64_C(0x3f000000) &&
              cuLaunchKernel(fn_nn_b, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_nnb,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(64) &&
              entries[5].value == (UINT64_C(2) | (UINT64_C(11) << 2U)) &&
              entries[10].value == UINT64_C(0x3f000000) && /* 1.0f / 2.0f = 0.5f */
              cuLaunchKernel(fn_bl_f, UINT32_C(2), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_blf,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(256) &&
              entries[5].value ==
                  (UINT64_C(1) | (UINT64_C(10) << 2U) | (UINT64_C(1) << 6U)) &&
              cuLaunchKernel(fn_bl_b, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_blb,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(64) &&
              entries[5].value == (UINT64_C(0) | (UINT64_C(12) << 2U)),
          251);
    }

    /* Batch 113 Part 1: FP16/BF16 multi_tensor_apply_kernel foreach functors. */
    {
      CUfunction fn_mt_f16 = (CUfunction)0;
      CUfunction fn_mt_bf16_z = (CUfunction)0;
      uint8_t mt_meta[4096];
      uint32_t max_t = UINT32_C(110);
      size_t numel_off = (size_t)max_t * (size_t)8;
      size_t b2t_off = numel_off + (size_t)max_t * (size_t)8;
      size_t b2c_off = b2t_off + (size_t)320;
      uint64_t p_t0 = (uint64_t)b_buf0;
      int64_t n_t0 = INT64_C(2) * INT64_C(65536);
      float sc_val = 0.5f;
      uint32_t dummy_f = UINT32_C(0);
      void* p_f16[4] = {mt_meta, &dummy_f, &sc_val, &sc_val};
      void* p_z[2] = {mt_meta, &dummy_f};
      uint32_t before = UINT32_C(0);
      (void)memset(mt_meta, 0, sizeof(mt_meta));
      (void)memcpy(mt_meta + 0U, &p_t0, 8U);
      (void)memcpy(mt_meta + numel_off, &n_t0, 8U);
      for (uint32_t bi = 0U; bi < 2U; ++bi) {
        int32_t ci = (int32_t)bi;
        mt_meta[b2t_off + bi] = UINT8_C(0);
        (void)memcpy(mt_meta + b2c_off + (size_t)bi * 4U, &ci, 4U);
      }
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_mt_f16, b112_mod,
              "_ZN2at6native25multi_tensor_apply_kernelINS1_18TensorListMetadataILi1EEE"
              "NS1_21BinaryOpScalarFunctorIN3c104HalfELi1ELi1ELi0EEEJSt10multipliesIfEfEEEvT_T0_DpT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mt_bf16_z, b112_mod,
                  "_ZN2at6native25multi_tensor_apply_kernelINS1_18TensorListMetadataILi1EEE"
                  "NS1_11ZeroFunctorIN3c108BFloat16ELi1ELi1ELi0EEEJEEEvT_T0_DpT1_") == CUDA_SUCCESS,
          255);
      before = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_mt_f16, UINT32_C(2), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_f16,
                         (void**)0) == CUDA_SUCCESS &&
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                      before ==
                  UINT32_C(1) &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(131072) &&
              entries[5].value == (UINT64_C(8) | UINT64_C(0x02000000)) &&
              entries[6].value == UINT64_C(0x3f000000) &&
              cuLaunchKernel(fn_mt_bf16_z, UINT32_C(2), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_z,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(4) &&
              entries[1].value == UINT64_C(0) &&
              entries[2].value == UINT64_C(0) &&
              entries[3].value == UINT64_C(65536),
          255);
    }

    /* Batch 113 Part 2: nn.GroupNorm (fwd + bwd, gn_mode 0..6, f32/f16/bf16, 1D & 2D). */
    {
      CUfunction fn_rm_f32 = (CUfunction)0;
      CUfunction fn_rm_f16 = (CUfunction)0;
      CUfunction fn_rm_ln = (CUfunction)0;
      CUfunction fn_cfp = (CUfunction)0;
      CUfunction fn_cfp_f16 = (CUfunction)0;
      CUfunction fn_gn_aff = (CUfunction)0;
      CUfunction fn_gn_noaff = (CUfunction)0;
      CUfunction fn_gn1d_f = (CUfunction)0;
      CUfunction fn_cig = (CUfunction)0;
      CUfunction fn_cbfp = (CUfunction)0;
      CUfunction fn_gnb_c1 = (CUfunction)0;
      CUfunction fn_gnb_dx = (CUfunction)0;
      CUfunction fn_gnb_nog = (CUfunction)0;
      CUfunction fn_gn1d_b7 = (CUfunction)0;
      CUfunction fn_gn1d_b6 = (CUfunction)0;
      CUfunction fn_gb1 = (CUfunction)0;
      CUfunction fn_gb2 = (CUfunction)0;
      CUfunction fn_gb1d = (CUfunction)0;
      uint64_t x_p = (uint64_t)b_buf0;
      uint64_t y_p = (uint64_t)b_buf1;
      uint64_t m_p = (uint64_t)b_buf2;
      uint64_t r_p = (uint64_t)b_buf2 + UINT64_C(4096);
      uint64_t g_p = (uint64_t)b_buf2 + UINT64_C(8192);
      uint64_t b_p = (uint64_t)b_buf2 + UINT64_C(12288);
      uint64_t a_p = (uint64_t)b_buf3;
      uint64_t bp_p = (uint64_t)b_buf3 + UINT64_C(4096);
      uint64_t zero_p = UINT64_C(0);
      int64_t cols64 = INT64_C(64);
      int64_t gn_n = INT64_C(2), gn_c = INT64_C(8), gn_g = INT64_C(4), gn_hxw = INT64_C(16);
      float eps_f = 1e-5f;
      uint16_t eps_f16 = UINT16_C(0x3c00); /* 1.0 in f16 -> 0x3f800000 in f32 */
      uint32_t before = UINT32_C(0);

      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_rm_f32, b112_mod,
              "_ZN2at6native59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813124RowwiseMomentsCUDAKernelIfEEvlT_PKS3_PS3_S6_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_rm_f16, b112_mod,
                  "_ZN2at6native59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813124RowwiseMomentsCUDAKernelIN3c104HalfEEEvlT_PKS5_PS5_S8_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_rm_ln, b112_mod,
                  "_ZN2at6native53_GLOBAL__N__21739cd4_20_layer_norm_kernel_cu_9c5ada8a24RowwiseMomentsCUDAKernelIN3c108BFloat16EfLb0EEEvlT0_PKT_PS5_S9_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_cfp, b112_mod,
                  "_ZN2at6native59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813128ComputeFusedParamsCUDAKernelIfEEvlllPKT_S5_S5_S5_PNS_14AccumulateTypeIS3_Lb1EE4typeES9_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_cfp_f16, b112_mod,
                  "_ZN2at6native59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813128ComputeFusedParamsCUDAKernelIN3c104HalfEEEvlllPKT_S7_S7_S7_PNS_14AccumulateTypeIS5_Lb1EE4typeESB_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_gn_aff, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi2E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKS2_ILb0ELb1ELb0ES3_IPFvRKNS_6TensorES8_S8_llllfRS6_S9_S9_EXadL_ZNS0_59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813127GroupNormKernelImplInternalIfEEvS8_S8_S8_llllT_S9_S9_S9_EELj2EEFffffEJEEEXadL_ZNS0_22gpu_kernel_impl_nocastISH_EEvS5_RKSE_EELj1EEFviEJ16OffsetCalculatorILi4EjLb0EESt5arrayIPcLm4EESI_EEEEviT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_gn_noaff, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKS2_ILb0ELb1ELb0ES3_IPFvRKNS_6TensorES8_S8_llllN3c104HalfERS6_SB_SB_EXadL_ZNS0_59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813127GroupNormKernelImplInternalISA_EEvS8_S8_S8_llllT_SB_SB_SB_EELj1EEFSA_SA_SA_SA_EJEEEXadL_ZNS0_22gpu_kernel_impl_nocastISJ_EEvS5_RKSG_EELj1EEFviEJ16OffsetCalculatorILi4EjLb0EESt5arrayIPcLm4EESK_EEEEviT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_gn1d_f, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi2E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKS2_ILb0ELb1ELb0ES3_IPFvRKNS_6TensorES8_S8_S8_S8_lllRS6_EXadL_ZNS0_59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813118GroupNorm1dForwardIfEEvS8_S8_S8_S8_S8_lllS9_EELj1EEFffffffEJEEEXadL_ZNS0_22gpu_kernel_impl_nocastISG_EEvS5_RKT_EELj1EEFviEJ16OffsetCalculatorILi6EjLb0EESt5arrayIPcLm6EESH_EEEEviT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_cig, b112_mod,
                  "_ZN2at6native59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813134ComputeInternalGradientsCUDAKernelIN3c108BFloat16EEEvlPKT_S7_PNS_14AccumulateTypeIS5_Lb1EE4typeESB_") ==
                  CUDA_SUCCESS,
          257);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_cbfp, b112_mod,
              "_ZN2at6native59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813136ComputeBackwardFusedParamsCUDAKernelIfEEvlllPKT_S5_S5_PKNS_14AccumulateTypeIS3_Lb1EE4typeESA_PS8_SB_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_gnb_c1, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi2E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKS2_ILb0ELb1ELb0ES3_IPFvRKNS_6TensorES8_S8_S8_S8_llllRS6_S9_S9_EXadL_ZNS0_59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813135GroupNormBackwardKernelImplInternalIN3c104HalfEEEvS8_S8_S8_S8_S8_llllS9_S9_S9_EELj1EEFfSF_SF_EJEEEXadL_ZNS0_22gpu_kernel_impl_nocastISI_EEvS5_RKT_EELj1EEFviEJ16OffsetCalculatorILi3EjLb0EESt5arrayIPcLm3EESJ_EEEEviT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_gnb_dx, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi2E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKS2_ILb0ELb1ELb0ES3_IPFvRKNS_6TensorES8_S8_S8_S8_llllRS6_S9_S9_EXadL_ZNS0_59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813135GroupNormBackwardKernelImplInternalIfEEvS8_S8_S8_S8_S8_llllS9_S9_S9_EELj2EEFffffffEJEEEXadL_ZNS0_22gpu_kernel_impl_nocastISG_EEvS5_RKT_EELj1EEFviEJ16OffsetCalculatorILi6EjLb0EESt5arrayIPcLm6EESH_EEEEviT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_gnb_nog, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi2E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKS2_ILb0ELb1ELb0ES3_IPFvRKNS_6TensorES8_S8_S8_S8_llllRS6_S9_S9_EXadL_ZNS0_59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813135GroupNormBackwardKernelImplInternalIfEEvS8_S8_S8_S8_S8_llllS9_S9_S9_EELj3EEFffffffEJEEEXadL_ZNS0_22gpu_kernel_impl_nocastISG_EEvS5_RKT_EELj1EEFviEJ16OffsetCalculatorILi6EjLb0EESt5arrayIPcLm6EESH_EEEEviT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_gn1d_b7, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi2E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKS2_ILb0ELb1ELb0ES3_IPFvNS_6TensorES6_S6_S6_S6_lllRS6_S7_S7_EXadL_ZNS0_59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813119GroupNorm1dBackwardIfEEvS6_S6_S6_S6_S6_lllS7_S7_S7_EELj1EEFfffffffEJEEEXadL_ZNS0_22gpu_kernel_impl_nocastISE_EEvS5_RKT_EELj1EEFviEJ16OffsetCalculatorILi7EjLb0EESt5arrayIPcLm7EESF_EEEEviT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_gn1d_b6, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi2E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKS2_ILb0ELb1ELb0ES3_IPFvNS_6TensorES6_S6_S6_S6_lllRS6_S7_S7_EXadL_ZNS0_59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813119GroupNorm1dBackwardIfEEvS6_S6_S6_S6_S6_lllS7_S7_S7_EELj2EEFffffffEJEEEXadL_ZNS0_22gpu_kernel_impl_nocastISE_EEvS5_RKT_EELj1EEFviEJ16OffsetCalculatorILi6EjLb0EESt5arrayIPcLm6EESF_EEEEviT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_gb1, b112_mod,
                  "_ZN2at6native59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813128GammaBetaBackwardCUDAKernel1IfEEvlllPKT_S5_PKNS_14AccumulateTypeIS3_Lb1EE4typeESA_PS3_SB_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_gb2, b112_mod,
                  "_ZN2at6native59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813128GammaBetaBackwardCUDAKernel2IN3c104HalfEEEvlllPKT_S7_PKNS_14AccumulateTypeIS5_Lb1EE4typeESC_PS5_SD_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_gb1d, b112_mod,
                  "_ZN2at6native59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813130GammaBeta1dBackwardCUDAKernel1IfEEvlllPKT_S5_S5_S5_PS3_S6_") ==
                  CUDA_SUCCESS,
          285);

      /* Step 1: RowwiseMomentsCUDAKernel -> gn_mode = 6 (GroupNorm f32, f16 [2B eps], LayerNorm bf16 [stats_f32=1]). */
      {
        void* p_rm32[5] = {&cols64, &eps_f, &x_p, &m_p, &r_p};
        void* p_rm16[5] = {&cols64, &eps_f16, &x_p, &m_p, &r_p};
        void* p_rmln[5] = {&cols64, &eps_f, &x_p, &m_p, &r_p};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_rm_f32, UINT32_C(8), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rm32,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(6) << 12U)) &&
                entries[13].value == UINT64_C(64) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8) &&
                cuLaunchKernel(fn_rm_f16, UINT32_C(8), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rm16,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(2) | (UINT64_C(0) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(6) << 12U)) &&
                entries[14].value == UINT64_C(0x3f800000) &&
                cuLaunchKernel(fn_rm_ln, UINT32_C(8), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rmln,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(1) | (UINT64_C(1) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(6) << 12U)),
            258);
      }

      /* Step 2: ComputeFusedParamsCUDAKernel -> gn_mode = 0. */
      {
        void* p_cfp[9] = {&gn_n, &gn_c, &gn_g, &m_p, &r_p, &g_p, &b_p, &a_p, &bp_p};
        void* p_cfp16[9] = {&gn_n, &gn_c, &gn_g, &m_p, &r_p, &g_p, &zero_p, &a_p, &bp_p};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_cfp, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cfp,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 5U) |
                     (UINT64_C(1) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(0) << 12U)) &&
                entries[12].value == ((UINT64_C(2) << 16U) | UINT64_C(8)) &&
                entries[15].value == UINT64_C(4) &&
                cuLaunchKernel(fn_cfp_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cfp16,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(2) | (UINT64_C(1) << 4U) | (UINT64_C(0) << 5U) |
                     (UINT64_C(0) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(0) << 12U)),
            259);
      }

      /* Step 3: GroupNormKernelImplInternal (affine -> gn_mode 1, non-affine -> gn_mode 0+1)
         and GroupNorm1dForward (6-tensor -> gn_mode 0+1). */
      {
        uint8_t cl[1200];
        uint32_t tot = UINT32_C(256); /* N=2, C=8, S=16 */
        int32_t dims2 = INT32_C(2);
        uint32_t s0 = UINT32_C(16), s1 = UINT32_C(16);
        uint32_t st0[4] = {4U, 4U, 0U, 0U};
        uint32_t st1[4] = {64U, 64U, 4U, 4U};
        uint64_t ptrs4[4] = {y_p, x_p, a_p, bp_p};
        void* p_ew[2] = {&tot, cl};
        (void)memset(cl, 0, sizeof(cl));
        (void)memcpy(cl, &dims2, 4U);
        (void)memcpy(cl + 4U, &s0, 4U);
        (void)memcpy(cl + 16U, &s1, 4U);
        (void)memcpy(cl + 304U, st0, 16U);
        (void)memcpy(cl + 320U, st1, 16U);
        (void)memcpy(cl + 704U, ptrs4, 32U);
        before = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_gn_aff, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ew,
                           (void**)0) == CUDA_SUCCESS &&
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                        before ==
                    UINT32_C(1) &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(1) << 12U)) &&
                entries[13].value == UINT64_C(16),
            260);

        /* Non-affine Half: N=2, G=4, DS=32 -> 2 subphases (gn_mode 0 + gn_mode 1). */
        uint32_t s0_na = UINT32_C(32), s1_na = UINT32_C(8);
        uint32_t st0_na[4] = {2U, 2U, 0U, 0U};
        uint32_t st1_na[4] = {64U, 64U, 2U, 2U};
        uint64_t ptrs4_na[4] = {y_p, x_p, m_p, r_p};
        (void)memset(cl, 0, sizeof(cl));
        (void)memcpy(cl, &dims2, 4U);
        (void)memcpy(cl + 4U, &s0_na, 4U);
        (void)memcpy(cl + 16U, &s1_na, 4U);
        (void)memcpy(cl + 304U, st0_na, 16U);
        (void)memcpy(cl + 320U, st1_na, 16U);
        (void)memcpy(cl + 704U, ptrs4_na, 32U);
        before = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_gn_noaff, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ew,
                           (void**)0) == CUDA_SUCCESS &&
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                        before ==
                    UINT32_C(2) &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(2) | (UINT64_C(1) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(1) << 12U)) &&
                entries[13].value == UINT64_C(32),
            261);

        /* GroupNorm1dForward 6-tensor (N=2, G=4, D=2 -> total=16): 2 subphases. */
        uint32_t tot1d = UINT32_C(16);
        int32_t dims3 = INT32_C(3);
        uint32_t d0 = UINT32_C(2), d1 = UINT32_C(4), d2 = UINT32_C(2);
        uint32_t f0[6] = {4U, 4U, 0U, 0U, 4U, 4U};
        uint32_t f1[6] = {8U, 8U, 4U, 4U, 8U, 8U};
        uint32_t f2[6] = {32U, 32U, 16U, 16U, 0U, 0U};
        uint64_t ptrs6[6] = {y_p, x_p, m_p, r_p, g_p, b_p};
        void* p_1df[2] = {&tot1d, cl};
        (void)memset(cl, 0, sizeof(cl));
        (void)memcpy(cl, &dims3, 4U);
        (void)memcpy(cl + 4U, &d0, 4U);
        (void)memcpy(cl + 16U, &d1, 4U);
        (void)memcpy(cl + 28U, &d2, 4U);
        (void)memcpy(cl + 304U, f0, 24U);
        (void)memcpy(cl + 328U, f1, 24U);
        (void)memcpy(cl + 352U, f2, 24U);
        (void)memcpy(cl + 904U, ptrs6, 48U);
        before = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_gn1d_f, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_1df,
                           (void**)0) == CUDA_SUCCESS &&
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                        before ==
                    UINT32_C(2) &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[12].value == ((UINT64_C(2) << 16U) | UINT64_C(8)) &&
                entries[13].value == UINT64_C(1) &&
                entries[15].value == UINT64_C(4),
            262);
      }

      /* Steps 4 & 5: ComputeInternalGradients (gn_mode=2) & ComputeBackwardFusedParams (gn_mode=3, grid=(N,G)). */
      {
        void* p_cig[5] = {&gn_hxw, &y_p, &x_p, &a_p, &bp_p};
        void* p_cbfp[10] = {&gn_c, &gn_hxw, &gn_g, &m_p, &r_p, &g_p, &a_p, &bp_p, &m_p, &r_p};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_cig, UINT32_C(16), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cig,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(1) | (UINT64_C(1) << 11U) | (UINT64_C(2) << 12U)) &&
                entries[13].value == UINT64_C(16) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16) &&
                cuLaunchKernel(fn_cbfp, UINT32_C(2), UINT32_C(4), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cbfp,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 6U) |
                     (UINT64_C(1) << 11U) | (UINT64_C(3) << 12U)) &&
                entries[12].value == ((UINT64_C(2) << 16U) | UINT64_C(8)) &&
                entries[13].value == UINT64_C(16) &&
                entries[15].value == UINT64_C(4) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8),
            263);
      }

      /* Step 6: GroupNormBackwardKernelImplInternal (3-tensor c1=rstd*gamma, 6-tensor opt_bit7=1,
         6-tensor no-gamma opt_bit7=0) and GroupNorm1dBackward (7-tensor & 6-tensor). */
      {
        uint8_t cl[1280];
        /* 3-tensor c1 = rstd(f16) * gamma(f16) -> general-mixed-bcast-bin (alpha = 0x7fc0dead). */
        uint32_t nc16 = UINT32_C(16);
        int32_t dims3 = INT32_C(3);
        uint32_t d0 = UINT32_C(2), d1 = UINT32_C(4), d2 = UINT32_C(2);
        uint32_t c1_st0[3] = {4U, 0U, 2U};
        uint32_t c1_st1[3] = {8U, 2U, 4U};
        uint32_t c1_st2[3] = {32U, 8U, 0U};
        uint64_t ptrs3[3] = {a_p, r_p, g_p};
        void* p_c1[2] = {&nc16, cl};
        (void)memset(cl, 0, sizeof(cl));
        (void)memcpy(cl, &dims3, 4U);
        (void)memcpy(cl + 4U, &d0, 4U);
        (void)memcpy(cl + 16U, &d1, 4U);
        (void)memcpy(cl + 28U, &d2, 4U);
        (void)memcpy(cl + 304U, c1_st0, 12U);
        (void)memcpy(cl + 316U, c1_st1, 12U);
        (void)memcpy(cl + 328U, c1_st2, 12U);
        (void)memcpy(cl + 608U, ptrs3, 24U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_gnb_c1, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_c1,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[3].value == UINT64_C(16) &&
                entries[4].value == UINT64_C(0x7fc0dead),
            264);

        /* 6-tensor dX with c1 (opt_bit7 = 1): [N*G=8, D=2, S=16], total = 256. */
        uint32_t tot256 = UINT32_C(256);
        uint32_t s_a = UINT32_C(16), s_b = UINT32_C(2), s_c = UINT32_C(8);
        uint32_t b6_st0[6] = {4U, 4U, 4U, 0U, 0U, 0U};
        uint32_t b6_st1[6] = {64U, 64U, 64U, 4U, 0U, 0U};
        uint32_t b6_st2[6] = {128U, 128U, 128U, 8U, 4U, 4U};
        uint64_t ptrs6[6] = {y_p, x_p, x_p, a_p, bp_p, bp_p};
        void* p_dx[2] = {&tot256, cl};
        (void)memset(cl, 0, sizeof(cl));
        (void)memcpy(cl, &dims3, 4U);
        (void)memcpy(cl + 4U, &s_a, 4U);
        (void)memcpy(cl + 16U, &s_b, 4U);
        (void)memcpy(cl + 28U, &s_c, 4U);
        (void)memcpy(cl + 304U, b6_st0, 24U);
        (void)memcpy(cl + 328U, b6_st1, 24U);
        (void)memcpy(cl + 352U, b6_st2, 24U);
        (void)memcpy(cl + 904U, ptrs6, 48U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_gnb_dx, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_dx,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 7U) | (UINT64_C(1) << 11U) | (UINT64_C(4) << 12U)) &&
                entries[13].value == UINT64_C(16),
            265);

        /* 6-tensor dX without gamma (EELj3E -> opt_bit7 = 0, has_w = 0): [N*G=8, DS=32]. */
        int32_t dims2 = INT32_C(2);
        uint32_t ds32 = UINT32_C(32), ng8 = UINT32_C(8);
        uint32_t ng_st0[6] = {4U, 4U, 4U, 0U, 0U, 0U};
        uint32_t ng_st1[6] = {128U, 128U, 128U, 4U, 4U, 4U};
        (void)memset(cl, 0, sizeof(cl));
        (void)memcpy(cl, &dims2, 4U);
        (void)memcpy(cl + 4U, &ds32, 4U);
        (void)memcpy(cl + 16U, &ng8, 4U);
        (void)memcpy(cl + 304U, ng_st0, 24U);
        (void)memcpy(cl + 328U, ng_st1, 24U);
        (void)memcpy(cl + 904U, ptrs6, 48U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_gnb_nog, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_dx,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(4) << 12U)) &&
                entries[13].value == UINT64_C(32),
            266);

        /* GroupNorm1dBackward 7-tensor (with gamma -> has_w=1) & 6-tensor (no gamma -> has_w=0). */
        uint32_t b7_st0[7] = {4U, 4U, 4U, 0U, 4U, 0U, 0U};
        uint32_t b7_st1[7] = {8U, 8U, 8U, 4U, 8U, 4U, 4U};
        uint32_t b7_st2[7] = {32U, 32U, 32U, 16U, 0U, 16U, 16U};
        uint64_t ptrs7[7] = {y_p, x_p, x_p, r_p, g_p, a_p, bp_p};
        void* p_1db[2] = {&nc16, cl};
        (void)memset(cl, 0, sizeof(cl));
        (void)memcpy(cl, &dims3, 4U);
        (void)memcpy(cl + 4U, &d0, 4U);
        (void)memcpy(cl + 16U, &d1, 4U);
        (void)memcpy(cl + 28U, &d2, 4U);
        (void)memcpy(cl + 304U, b7_st0, 28U);
        (void)memcpy(cl + 332U, b7_st1, 28U);
        (void)memcpy(cl + 360U, b7_st2, 28U);
        (void)memcpy(cl + 1008U, ptrs7, 56U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_gn1d_b7, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_1db,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 6U) |
                     (UINT64_C(1) << 11U) | (UINT64_C(4) << 12U)) &&
                entries[12].value == ((UINT64_C(2) << 16U) | UINT64_C(8)) &&
                entries[15].value == UINT64_C(4),
            267);
        (void)memset(cl, 0, sizeof(cl));
        (void)memcpy(cl, &dims2, 4U);
        (void)memcpy(cl + 4U, &d0, 4U);
        (void)memcpy(cl + 16U, &ng8, 4U);
        uint32_t b61d_st0[6] = {4U, 4U, 4U, 0U, 0U, 0U};
        uint32_t b61d_st1[6] = {8U, 8U, 8U, 4U, 4U, 4U};
        (void)memcpy(cl + 304U, b61d_st0, 24U);
        (void)memcpy(cl + 328U, b61d_st1, 24U);
        (void)memcpy(cl + 904U, ptrs6, 48U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_gn1d_b6, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_1db,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(4) << 12U)),
            268);
      }

      /* Step 7: GammaBetaBackwardCUDAKernel1/2 (gn_mode=5) & GammaBeta1dBackwardCUDAKernel1 (gn_mode=2+5). */
      {
        void* p_gb1[9] = {&gn_n, &gn_c, &gn_g, &m_p, &r_p, &a_p, &bp_p, &g_p, &b_p};
        void* p_gb2[9] = {&gn_n, &gn_c, &gn_g, &m_p, &r_p, &a_p, &bp_p, &zero_p, &b_p};
        void* p_gb1d[9] = {&gn_n, &gn_c, &gn_g, &y_p, &x_p, &m_p, &r_p, &g_p, &b_p};
        before = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_gb1, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_gb1,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 5U) |
                     (UINT64_C(1) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(5) << 12U)) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8) &&
                cuLaunchKernel(fn_gb2, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_gb2,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(2) | (UINT64_C(0) << 4U) | (UINT64_C(1) << 5U) |
                     (UINT64_C(0) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(5) << 12U)) &&
                cuLaunchKernel(fn_gb1d, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_gb1d,
                               (void**)0) == CUDA_SUCCESS &&
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                        before ==
                    UINT32_C(4) &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 5U) |
                     (UINT64_C(1) << 6U) | (UINT64_C(1) << 11U) | (UINT64_C(5) << 12U)),
            269);
      }
    }

    /* Batch 113 Part 3: F.pad (reflect & replicate, 1D & 2D, fwd & bwd, f32/f16/bf16) -> general-pool2d modes 13/14. */
    {
      CUfunction fn_r1f = (CUfunction)0, fn_r1fl = (CUfunction)0, fn_r1b = (CUfunction)0;
      CUfunction fn_r2f = (CUfunction)0, fn_r2b = (CUfunction)0, fn_r2bd = (CUfunction)0;
      CUfunction fn_p1f = (CUfunction)0, fn_p2f = (CUfunction)0;
      CUfunction fn_p1b = (CUfunction)0, fn_p2b = (CUfunction)0;
      uint64_t src_p = (uint64_t)b_buf0, dst_p = (uint64_t)b_buf1;
      int64_t w6 = INT64_C(6), h4 = INT64_C(4), pl2 = INT64_C(2), pr1 = INT64_C(1);
      int64_t ow9 = INT64_C(9), nc4 = INT64_C(4);
      int32_t pt1 = INT32_C(1), pb2 = INT32_C(2), pl2_i = INT32_C(2), pr1_i = INT32_C(1);
      int32_t z0 = INT32_C(0), np2 = INT32_C(2);
      struct {
        uint64_t data;
        int64_t sizes[3];
        int64_t strides[3];
      } pta3_in = {src_p, {2, 2, 6}, {12, 6, 1}}, pta3_out = {dst_p, {2, 2, 9}, {18, 9, 1}};
      struct {
        uint64_t data;
        int64_t sizes[4];
        int64_t strides[4];
      } pta4_in = {src_p, {2, 2, 4, 6}, {48, 24, 6, 1}},
        pta4_out = {dst_p, {2, 2, 7, 9}, {126, 63, 9, 1}};
      void* p_r1f[5] = {&src_p, &dst_p, &w6, &pl2, &pr1};
      void* p_r1fl[7] = {&src_p, &dst_p, &w6, &pl2, &pr1, &ow9, &nc4};
      void* p_r1b[5] = {&dst_p, &src_p, &w6, &pl2, &pr1};
      void* p_r2f[11] = {&src_p, &dst_p, &w6, &h4, &pt1, &pb2, &pl2_i, &pr1_i, &z0, &z0, &np2};
      void* p_r2b[11] = {&dst_p, &src_p, &w6, &h4, &pt1, &pb2, &pl2_i, &pr1_i, &z0, &z0, &np2};
      void* p_p1f[5] = {&pta3_in, &pta3_out, &pl2_i, &z0, &z0};
      void* p_p2f[6] = {&pta4_in, &pta4_out, &pt1, &pl2_i, &z0, &z0};
      void* p_p1b[5] = {&pta3_in, &pta3_out, &pl2_i, &z0, &z0};
      void* p_p2b[6] = {&pta4_in, &pta4_out, &pt1, &pl2_i, &z0, &z0};

      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_r1f, b112_mod,
              "_ZN2at6native49_GLOBAL__N__7861cdb6_16_ReflectionPad_cu_f800513927reflection_pad1d_out_kernelIfEEvPKT_PS3_lll") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_r1fl, b112_mod,
                  "_ZN2at6native49_GLOBAL__N__7861cdb6_16_ReflectionPad_cu_f800513921reflection_pad1d_flatIfEEvPKT_PS3_lllll") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_r1b, b112_mod,
                  "_ZN2at6native49_GLOBAL__N__7861cdb6_16_ReflectionPad_cu_f800513936reflection_pad1d_backward_out_kernelIN3c104HalfEEEvPT_PKS5_lll") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_r2f, b112_mod,
                  "_ZN2at6native49_GLOBAL__N__7861cdb6_16_ReflectionPad_cu_f800513927reflection_pad2d_out_kernelIN3c108BFloat16EEEvPKT_PS5_lliiiiiii") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_r2b, b112_mod,
                  "_ZN2at6native49_GLOBAL__N__7861cdb6_16_ReflectionPad_cu_f800513936reflection_pad2d_backward_out_kernelIfEEvPT_PKS3_lliiiiiii") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_r2bd, b112_mod,
                  "_ZN2at6native49_GLOBAL__N__7861cdb6_16_ReflectionPad_cu_f800513940reflection_pad2d_backward_det_out_kernelIN3c104HalfEEEvPT_PKS5_lliiiiiii") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_p1f, b112_mod,
                  "_ZN2at6native54_GLOBAL__N__97d1f621_21_ReplicationPadding_cu_4a93dcdf32replication_pad_forward_kernel1dIfEEvN5torch10headeronly6detail27GenericPackedTensorAccessorILm3ElEEiii") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_p2f, b112_mod,
                  "_ZN2at6native54_GLOBAL__N__97d1f621_21_ReplicationPadding_cu_4a93dcdf32replication_pad_forward_kernel2dIN3c104HalfEEEvN5torch10headeronly6detail27GenericPackedTensorAccessorILm4ElEEiiii") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_p1b, b112_mod,
                  "_ZN2at6native54_GLOBAL__N__97d1f621_21_ReplicationPadding_cu_4a93dcdf31replication_pad_backward_kernelIN3c108BFloat16EEEvN5torch10headeronly6detail27GenericPackedTensorAccessorILm3ElEEiii") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_p2b, b112_mod,
                  "_ZN2at6native54_GLOBAL__N__97d1f621_21_ReplicationPadding_cu_4a93dcdf31replication_pad_backward_kernelIfEEvN5torch10headeronly6detail27GenericPackedTensorAccessorILm4ElEEiiii") ==
                  CUDA_SUCCESS,
          270);

      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_r1f, UINT32_C(1), UINT32_C(2), UINT32_C(2), UINT32_C(128), UINT32_C(1),
                         UINT32_C(1), UINT32_C(0), (CUstream)0, p_r1f, (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(36) &&
              entries[5].value == (UINT64_C(0) | (UINT64_C(13) << 2U) | (UINT64_C(0) << 6U)) &&
              entries[6].value == UINT64_C(1) && entries[7].value == UINT64_C(6) &&
              entries[8].value == UINT64_C(1) && entries[9].value == UINT64_C(9) &&
              entries[10].value == UINT64_C(0) &&
              entries[11].value == ((UINT64_C(2) << 16U) | UINT64_C(1)) &&
              cuLaunchKernel(fn_r1fl, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_r1fl,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(36) &&
              cuLaunchKernel(fn_r1b, UINT32_C(1), UINT32_C(2), UINT32_C(2), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_r1b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(24) &&
              entries[5].value == (UINT64_C(2) | (UINT64_C(14) << 2U) | (UINT64_C(0) << 6U)) &&
              cuLaunchKernel(fn_r2f, UINT32_C(1), UINT32_C(2), UINT32_C(2), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_r2f,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(252) &&
              entries[5].value == (UINT64_C(1) | (UINT64_C(13) << 2U) | (UINT64_C(0) << 6U)) &&
              entries[6].value == UINT64_C(4) && entries[7].value == UINT64_C(6) &&
              entries[8].value == UINT64_C(7) && entries[9].value == UINT64_C(9) &&
              entries[10].value == ((UINT64_C(1) << 16U) | UINT64_C(2)) &&
              entries[11].value == ((UINT64_C(2) << 16U) | UINT64_C(1)) &&
              cuLaunchKernel(fn_r2b, UINT32_C(1), UINT32_C(2), UINT32_C(2), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_r2b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(96) &&
              entries[5].value == (UINT64_C(0) | (UINT64_C(14) << 2U) | (UINT64_C(0) << 6U)) &&
              cuLaunchKernel(fn_r2bd, UINT32_C(1), UINT32_C(2), UINT32_C(2), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_r2b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(2) | (UINT64_C(14) << 2U) | (UINT64_C(0) << 6U)),
          271);

      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_p1f, UINT32_C(1), UINT32_C(2), UINT32_C(2), UINT32_C(128), UINT32_C(1),
                         UINT32_C(1), UINT32_C(0), (CUstream)0, p_p1f, (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(36) &&
              entries[5].value == (UINT64_C(0) | (UINT64_C(13) << 2U) | (UINT64_C(1) << 6U)) &&
              entries[11].value == ((UINT64_C(2) << 16U) | UINT64_C(1)) &&
              cuLaunchKernel(fn_p2f, UINT32_C(1), UINT32_C(2), UINT32_C(2), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_p2f,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(252) &&
              entries[5].value == (UINT64_C(2) | (UINT64_C(13) << 2U) | (UINT64_C(1) << 6U)) &&
              entries[10].value == ((UINT64_C(1) << 16U) | UINT64_C(2)) &&
              entries[11].value == ((UINT64_C(2) << 16U) | UINT64_C(1)) &&
              cuLaunchKernel(fn_p1b, UINT32_C(1), UINT32_C(2), UINT32_C(2), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_p1b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(24) &&
              entries[5].value == (UINT64_C(1) | (UINT64_C(14) << 2U) | (UINT64_C(1) << 6U)) &&
              cuLaunchKernel(fn_p2b, UINT32_C(1), UINT32_C(2), UINT32_C(2), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_p2b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(96) &&
              entries[5].value == (UINT64_C(0) | (UINT64_C(14) << 2U) | (UINT64_C(1) << 6U)),
          272);
    }

    /* Batch 113 Part 4: torch.flip (flip_kernel_impl<OpaqueType<B>>) -> mask_cond_u8 mode 8. */
    {
      CUfunction fn_fl4 = (CUfunction)0;
      CUfunction fn_fl2 = (CUfunction)0;
      CUfunction fn_fl16 = (CUfunction)0;
      uint8_t fl_cl[528];
      int64_t n_el = INT64_C(32); /* 4x8 f32 flipped on both dims */
      int32_t dims2 = INT32_C(2);
      uint32_t sz0 = UINT32_C(8), sz1 = UINT32_C(4);
      int32_t so0 = INT32_C(4), si0 = INT32_C(-4);
      int32_t so1 = INT32_C(32), si1 = INT32_C(-32);
      uint64_t dst_p = (uint64_t)b_buf1;
      uint64_t src_interior = (uint64_t)b_buf0 + UINT64_C(31) * UINT64_C(4);
      void* p_fl[2] = {&n_el, fl_cl};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_fl4, b112_mod,
              "_ZN2at6native24index_elementwise_kernelILi128ELi4EZNS0_16flip_kernel_implINS0_10OpaqueTypeILi4EEEEEvRNS_14TensorIteratorEEUliE_EEvlT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_fl2, b112_mod,
                  "_ZN2at6native24index_elementwise_kernelILi128ELi4EZNS0_16flip_kernel_implINS0_10OpaqueTypeILi2EEEEEvRNS_14TensorIteratorEEUliE_EEvlT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_fl16, b112_mod,
                  "_ZN2at6native24index_elementwise_kernelILi128ELi4EZNS0_16flip_kernel_implINS0_10OpaqueTypeILi16EEEEEvRNS_14TensorIteratorEEUliE_EEvlT1_") ==
                  CUDA_SUCCESS,
          273);
      (void)memset(fl_cl, 0, sizeof(fl_cl));
      (void)memcpy(fl_cl, &dims2, 4U);
      (void)memcpy(fl_cl + 4U, &sz0, 4U);
      (void)memcpy(fl_cl + 16U, &sz1, 4U);
      (void)memcpy(fl_cl + 304U, &so0, 4U);
      (void)memcpy(fl_cl + 308U, &si0, 4U);
      (void)memcpy(fl_cl + 312U, &so1, 4U);
      (void)memcpy(fl_cl + 316U, &si1, 4U);
      (void)memcpy(fl_cl + 504U, &dst_p, 8U);
      (void)memcpy(fl_cl + 512U, &src_interior, 8U);
      /* Note: si1 == si0 * sz0 (-32 == -4 * 8) -> coalesces to 1 dim of size 32, in_st0 = -4! */
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_fl4, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128), UINT32_C(1),
                         UINT32_C(1), UINT32_C(0), (CUstream)0, p_fl, (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(32) &&
              entries[5].value == (UINT64_C(8) | (UINT64_C(4) << 4U)) &&
              entries[6].value == UINT64_C(0) &&
              entries[7].value == UINT64_C(124) &&
              entries[8].value == UINT64_C(32) &&
              entries[11].value == (uint64_t)(uint32_t)INT32_C(-4),
          274);

      /* 5D flip where only inner dim is flipped and outer 4 dims are contiguous (B=2 & B=16). */
      int64_t n5 = INT64_C(64);
      int32_t dims5 = INT32_C(5);
      uint32_t d5[5] = {4U, 2U, 2U, 2U, 2U};
      int32_t so5[5] = {2, 8, 16, 32, 64};
      int32_t si5[5] = {-2, 8, 16, 32, 64};
      uint64_t src_in2 = (uint64_t)b_buf0 + UINT64_C(6);
      void* p_fl5[2] = {&n5, fl_cl};
      (void)memset(fl_cl, 0, sizeof(fl_cl));
      (void)memcpy(fl_cl, &dims5, 4U);
      for (uint32_t d = 0U; d < 5U; ++d) {
        (void)memcpy(fl_cl + 4U + (size_t)d * 12U, &d5[d], 4U);
        (void)memcpy(fl_cl + 304U + (size_t)d * 8U, &so5[d], 4U);
        (void)memcpy(fl_cl + 308U + (size_t)d * 8U, &si5[d], 4U);
      }
      (void)memcpy(fl_cl + 504U, &dst_p, 8U);
      (void)memcpy(fl_cl + 512U, &src_in2, 8U);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_fl2, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128), UINT32_C(1),
                         UINT32_C(1), UINT32_C(0), (CUstream)0, p_fl5, (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(64) &&
              entries[5].value == (UINT64_C(8) | (UINT64_C(2) << 4U)) &&
              entries[7].value == UINT64_C(6) &&
              entries[8].value == UINT64_C(4) &&
              entries[9].value == UINT64_C(16) &&
              entries[11].value == (uint64_t)(uint32_t)INT32_C(-2) &&
              entries[12].value == UINT64_C(8),
          275);
      /* B = 16 (complex128 / 16B opaque) 1D flip of 4 elements. */
      int64_t n16 = INT64_C(4);
      int32_t dims1 = INT32_C(1);
      uint32_t sz4 = UINT32_C(4);
      int32_t so16 = INT32_C(16), si16 = INT32_C(-16);
      uint64_t src_in16 = (uint64_t)b_buf0 + UINT64_C(48);
      void* p_fl16[2] = {&n16, fl_cl};
      (void)memset(fl_cl, 0, sizeof(fl_cl));
      (void)memcpy(fl_cl, &dims1, 4U);
      (void)memcpy(fl_cl + 4U, &sz4, 4U);
      (void)memcpy(fl_cl + 304U, &so16, 4U);
      (void)memcpy(fl_cl + 308U, &si16, 4U);
      (void)memcpy(fl_cl + 504U, &dst_p, 8U);
      (void)memcpy(fl_cl + 512U, &src_in16, 8U);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_fl16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128), UINT32_C(1),
                         UINT32_C(1), UINT32_C(0), (CUstream)0, p_fl16, (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(8) | (UINT64_C(16) << 4U)) &&
              entries[7].value == UINT64_C(48),
          276);
    }

    /* Batch 113 Part 5: bwd_elem modes 22..30, FP16/BF16 rsqrt/reciprocal/pow, & 4D where. */
    {
      CUfunction fn_exp16 = (CUfunction)0, fn_sigbf = (CUfunction)0;
      CUfunction fn_sigb = (CUfunction)0, fn_tanhb = (CUfunction)0;
      CUfunction fn_sign = (CUfunction)0, fn_lsigf = (CUfunction)0;
      CUfunction fn_lsigb = (CUfunction)0, fn_lsigb_ew = (CUfunction)0;
      CUfunction fn_lrelu = (CUfunction)0, fn_lrelub = (CUfunction)0;
      CUfunction fn_rsqrt16 = (CUfunction)0, fn_recipbf = (CUfunction)0;
      CUfunction fn_pow16_e2 = (CUfunction)0, fn_powbf_e2 = (CUfunction)0;
      CUfunction fn_where4d = (CUfunction)0, fn_where_unr = (CUfunction)0;
      uint32_t n64 = UINT32_C(64);
      uint32_t dummy = UINT32_C(0);
      float slope02 = 0.2f;
      uint16_t pow_f16_half = UINT16_C(0x3800); /* 0.5f -> 0x3f000000 */
      uint16_t pow_bf16_1p5 = UINT16_C(0x3fc0); /* 1.5f -> 0x3fc00000 */
      void* d2[2] = {(void*)(uintptr_t)b_buf1, (void*)(uintptr_t)b_buf0};
      void* d3[3] = {(void*)(uintptr_t)b_buf1, (void*)(uintptr_t)b_buf0,
                     (void*)(uintptr_t)b_buf2};
      void* p_u[3] = {&n64, &dummy, d2};
      void* p_b[3] = {&n64, &dummy, d3};
      void* p_lr[3] = {&n64, &slope02, d2};
      void* p_lrb[3] = {&n64, &slope02, d3};
      void* p_p16[3] = {&n64, &pow_f16_half, d2};
      void* p_pbf[3] = {&n64, &pow_bf16_1p5, d2};
      uint32_t before = UINT32_C(0);

      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_exp16, b112_mod,
              "_ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_15exp_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvENKUlvE1_clEvEUlN3c104HalfEE_St5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_sigbf, b112_mod,
                  "_ZN2at6native27unrolled_elementwise_kernelIZZZNS0_19sigmoid_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvENKUlvE2_clEvEUlN3c108BFloat16EE_St5arrayIPcLm2EE23TrivialOffsetCalculatorILi1EjESB_ILi1EjE15LoadWithoutCast16StoreWithoutCastEEviT_T0_T1_T2_T3_T4_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_sigb, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_28sigmoid_backward_kernel_cudaES5_EELj4EEFN3c108BFloat16ESA_SA_EJEESt5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_tanhb, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_25tanh_backward_kernel_cudaES5_EELj3EEFN3c104HalfESA_SA_EJEESt5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_sign, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_16sign_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvENKUlvE5_clEvEUlfE_St5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_lsigf, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_33launch_log_sigmoid_forward_kernelES5_EELj3EEFN3c104HalfESA_EJEESt5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_lsigb, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_14TensorIteratorEEXadL_ZNS0_62_GLOBAL__N__f0d1b509_29_ActivationLogSigmoidKernel_cu_9d16a0dc27log_sigmoid_backward_kernelES5_EELj4EEFN3c108BFloat16ESB_SB_EJEESt5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_lsigb_ew, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi2E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKS2_ILb0ELb1ELb0ES3_IPFvRNS_14TensorIteratorEEXadL_ZNS0_62_GLOBAL__N__f0d1b509_29_ActivationLogSigmoidKernel_cu_9d16a0dc27log_sigmoid_backward_kernelES7_EELj1EEFfffEJEEEXadL_ZNS0_22gpu_kernel_impl_nocastISD_EEvS5_RKT_EELj1EEFviEJ16OffsetCalculatorILi3EjLb0EESt5arrayIPcLm3EESE_EEEEviT1_") ==
                  CUDA_SUCCESS,
          277);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_lrelu, b112_mod,
              "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKN3c106ScalarEEXadL_ZNS0_17leaky_relu_kernelES5_S9_EELj3EEFNS6_4HalfESE_EJfEESt5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_lrelub, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKN3c106ScalarEEXadL_ZNS0_26leaky_relu_backward_kernelES5_S9_EELj4EEFNS6_8BFloat16ESE_SE_EJfEESt5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_rsqrt16, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_17rsqrt_kernel_cudaES5_EELj4EEFN3c104HalfESA_EJEESt5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_recipbf, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_22reciprocal_kernel_cudaES5_EELj6EEFN3c108BFloat16ESA_EJEESt5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_pow16_e2, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_29pow_tensor_scalar_kernel_implIN3c104HalfES5_EEvRNS_18TensorIteratorBaseET0_EUlS5_E2_St5arrayIPcLm2EEEEviS8_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_powbf_e2, b112_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_29pow_tensor_scalar_kernel_implIN3c108BFloat16ES5_EEvRNS_18TensorIteratorBaseET0_EUlS5_E2_St5arrayIPcLm2EEEEviS8_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_where4d, b112_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocastIZNS0_17where_kernel_implERNS_14TensorIteratorEEUlbfE_EEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_where_unr, b112_mod,
                  "_ZN2at6native27unrolled_elementwise_kernelIZNS0_17where_kernel_implERNS_14TensorIteratorEEUlbN3c104HalfES4_E_St5arrayIPcLm4EE23TrivialOffsetCalculatorILi3EjES7_ILi1EjE15LoadWithoutCast16StoreWithoutCastEEviT_T0_T1_T2_T3_T4_") ==
                  CUDA_SUCCESS,
          286);

      /* Verify modes 22..27, 29, 30, rsqrt/recip/pow f16/bf16. */
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_exp16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_u,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(22) | UINT64_C(0x02000000)) &&
              cuLaunchKernel(fn_sigbf, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_u,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(23) | UINT64_C(0x02000000)) &&
              cuLaunchKernel(fn_sigb, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(24) &&
              cuLaunchKernel(fn_tanhb, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(25) &&
              cuLaunchKernel(fn_sign, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_u,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(26) &&
              cuLaunchKernel(fn_lsigf, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_u,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(27),
          278);

      /* Verify mode 28 (log_sigmoid_backward: SWAPPED a=data[2]=b_buf2, b=data[1]=b_buf0) and
         mode 30 (leaky_relu_backward: UNSWAPPED a=data[1]=b_buf0, b=data[2]=b_buf2, slope=0.2f). */
      {
        uint64_t h_lsig_a = UINT64_C(0), h_lsig_b = UINT64_C(0);
        uint64_t h_lrelu_a = UINT64_C(0), h_lrelu_b = UINT64_C(0);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_lsigb, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_b,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(28),
            279);
        h_lsig_a = entries[1].object_id;
        h_lsig_b = entries[2].object_id;
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_lrelu, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_lr,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == (UINT64_C(29) | UINT64_C(0x02000000)) &&
                entries[6].value == UINT64_C(0x3e4ccccd) &&
                cuLaunchKernel(fn_lrelub, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_lrb,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(30) &&
                entries[6].value == UINT64_C(0x3e4ccccd),
            280);
        h_lrelu_a = entries[1].object_id;
        h_lrelu_b = entries[2].object_id;
        MF_TEST_REQUIRE(h_lsig_a != h_lsig_b && h_lsig_a == h_lrelu_b && h_lsig_b == h_lrelu_a,
                        281);
      }

      /* Scalar-broadcast dy in 18elementwise_kernel log_sigmoid_backward -> 2 subphases (mask_cond mode 4 + bwd_elem mode 28). */
      {
        uint8_t cl[720];
        int32_t dims1 = INT32_C(1);
        uint32_t st3[3] = {4U, 4U, 0U}; /* dst=contig, self(x)=contig, dy=scalar broadcast! */
        uint64_t ptrs3[3] = {(uint64_t)b_buf1, (uint64_t)b_buf0, (uint64_t)b_buf2};
        void* p_ew[2] = {&n64, cl};
        (void)memset(cl, 0, sizeof(cl));
        (void)memcpy(cl, &dims1, 4U);
        (void)memcpy(cl + 4U, &n64, 4U);
        (void)memcpy(cl + 304U, st3, 12U);
        (void)memcpy(cl + 608U, ptrs3, 24U);
        before = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_lsigb_ew, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ew,
                           (void**)0) == CUDA_SUCCESS &&
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                        before ==
                    UINT32_C(2) &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[4].value == UINT64_C(64) &&
                entries[5].value == UINT64_C(28),
            282);
      }

      /* FP16/BF16 rsqrt, reciprocal, and pow_tensor_scalar (16-bit exponent decode). */
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_rsqrt16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_u,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(18) &&
              entries[6].value == UINT64_C(0xbf000000) &&
              cuLaunchKernel(fn_recipbf, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_u,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(16) | UINT64_C(0x02000000)) &&
              cuLaunchKernel(fn_pow16_e2, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_p16,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(18) &&
              entries[6].value == UINT64_C(0x3f000000) &&
              cuLaunchKernel(fn_powbf_e2, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_pbf,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(18) &&
              entries[6].value == UINT64_C(0x3fc00000),
          283);

      /* 4D (B=2, C=4, H=8, W=8) diffusion mask torch.where coalesced to <=3D + unrolled where. */
      {
        uint8_t cl[800];
        uint32_t tot512 = UINT32_C(512);
        int32_t dims4 = INT32_C(4);
        /* cond shape [2, 1, 8, 8] broadcast over C=4; a,b shape [2, 4, 8, 8] -> H*W coalesces! */
        uint32_t w_sz[4] = {8U, 8U, 4U, 2U};
        uint32_t w_st[4][4] = {
            {4U, 1U, 4U, 4U},
            {32U, 8U, 32U, 32U},
            {256U, 0U, 256U, 256U},
            {1024U, 64U, 1024U, 1024U},
        };
        uint64_t w_ptrs[4] = {(uint64_t)b_buf1, (uint64_t)b_buf2, (uint64_t)b_buf0,
                              (uint64_t)b_buf3};
        void* p_w4[2] = {&tot512, cl};
        void* w_u_data[4] = {(void*)(uintptr_t)b_buf1, (void*)(uintptr_t)b_buf2,
                             (void*)(uintptr_t)b_buf0, (void*)(uintptr_t)b_buf3};
        void* p_wu[3] = {&n64, &dummy, w_u_data};
        (void)memset(cl, 0, sizeof(cl));
        (void)memcpy(cl, &dims4, 4U);
        for (uint32_t d = 0U; d < 4U; ++d) {
          (void)memcpy(cl + 4U + (size_t)d * 12U, &w_sz[d], 4U);
          (void)memcpy(cl + 304U + (size_t)d * 16U, w_st[d], 16U);
        }
        (void)memcpy(cl + 704U, w_ptrs, 32U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_where4d, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_w4,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[4].value == UINT64_C(512) &&
                entries[5].value == (UINT64_C(0) | (UINT64_C(4) << 4U) | (UINT64_C(2) << 16U)) &&
                entries[6].value == (UINT64_C(64) | (UINT64_C(4) << 16U)) &&
                entries[7].value == UINT64_C(1) && entries[8].value == UINT64_C(0) &&
                entries[9].value == UINT64_C(64) &&
                cuLaunchKernel(fn_where_unr, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_wu,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[4].value == UINT64_C(64) &&
                entries[5].value == (UINT64_C(0) | (UINT64_C(2) << 4U)),
            284);
      }

      /* Batch 113 integration edge cases:
         - CUDAFunctorOnSelf_addIfE scalar subtraction (other=1.0f, alpha=-1.0f -> -1.0f = 0xbf800000)
         - Compute1dBackwardFusedParamsCUDAKernel<f32> (2-subphase gn_mode=2 + gn_mode=3)
         - GroupNormBackwardKernelImplInternal<Half> EUlS6_S6_E_ (3-tensor c1 = rstd * gamma)
         - flip_kernel_impl<OpaqueType<4>> with negative output strides (PyTorch Flip.cu layout) */
      {
        CUfunction fn_add_sc = (CUfunction)0, fn_c1db = (CUfunction)0;
        CUfunction fn_gnb_s6 = (CUfunction)0, fn_fl4_neg = (CUfunction)0;
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_add_sc, b112_mod,
                "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_21CUDAFunctorOnSelf_addIfEESt5arrayIPcLm2EEEEviT0_T1_") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_c1db, b112_mod,
                    "_ZN2at6native59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813138Compute1dBackwardFusedParamsCUDAKernelIfEEvllPKT_S5_S5_S5_S5_PNS_14AccumulateTypeIS3_Lb1EE4typeES9_") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_gnb_s6, b112_mod,
                    "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocastIZNS0_59_GLOBAL__N__133be68c_20_group_norm_kernel_cu_4c693f97_2813135GroupNormBackwardKernelImplInternalIN3c104HalfEEEvRKNS_6TensorES9_S9_S9_S9_llllRS7_SA_SA_EUlS6_S6_E_EEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_fl4_neg, b112_mod,
                    "_ZN2at6native24index_elementwise_kernelILi128ELi4EZNS0_16flip_kernel_implINS0_10OpaqueTypeILi4EEEEEvRNS_14TensorIteratorEEUliE_EEvlT1_") ==
                    CUDA_SUCCESS,
            285);
        /* 1. CUDAFunctorOnSelf_addIfE with alpha = -1.0f -> bwd_elem mode 1 scalar = -1.0f. */
        float sub_pair[2] = {1.0f, -1.0f};
        void* p_sub[3] = {&n64, sub_pair, d2};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_add_sc, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_sub,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == (UINT64_C(1) | UINT64_C(0x01000000)) &&
                entries[6].value == UINT64_C(0xbf800000),
            286);
        /* 2. Compute1dBackwardFusedParamsCUDAKernel<float>(C=12, G=3, grid=(N=3, G=3)) -> gn_mode 3. */
        int64_t gn1d_c = INT64_C(12), gn1d_g = INT64_C(3);
        uint64_t p_dy = (uint64_t)b_buf0, p_x = (uint64_t)b_buf1;
        uint64_t p_mn = (uint64_t)b_buf2, p_rs = (uint64_t)b_buf2 + UINT64_C(256);
        uint64_t p_gm = (uint64_t)b_buf2 + UINT64_C(512);
        uint64_t p_c2 = (uint64_t)b_buf3, p_c3 = (uint64_t)b_buf3 + UINT64_C(256);
        void* p_c1db[9] = {&gn1d_c, &gn1d_g, &p_dy, &p_x, &p_mn, &p_rs, &p_gm, &p_c2, &p_c3};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_c1db, UINT32_C(3), UINT32_C(3), UINT32_C(1), UINT32_C(32),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_c1db,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[11].value ==
                    (UINT64_C(0) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 6U) |
                     (UINT64_C(1) << 11U) | (UINT64_C(3) << 12U)) &&
                entries[12].value == ((UINT64_C(3) << 16U) | UINT64_C(12)) &&
                entries[13].value == UINT64_C(1) &&
                entries[15].value == UINT64_C(3),
            287);
        /* 3. GroupNormBackwardKernelImplInternal<Half> EUlS6_S6_E_ (3-tensor c1 = rstd * gamma). */
        uint8_t cl6[800];
        uint32_t nc32 = UINT32_C(32);
        int32_t dims2_s6 = INT32_C(2);
        uint32_t sz_s6[2] = {4U, 8U};
        uint32_t st_s6[2][3] = {{4U, 0U, 2U}, {16U, 2U, 8U}};
        uint64_t ptrs_s6[3] = {(uint64_t)b_buf3, (uint64_t)b_buf0, (uint64_t)b_buf1};
        void* p_s6[2] = {&nc32, cl6};
        (void)memset(cl6, 0, sizeof(cl6));
        (void)memcpy(cl6, &dims2_s6, 4U);
        for (uint32_t d = 0U; d < 2U; ++d) {
          (void)memcpy(cl6 + 4U + (size_t)d * 12U, &sz_s6[d], 4U);
          (void)memcpy(cl6 + 304U + (size_t)d * 12U, st_s6[d], 12U);
        }
        (void)memcpy(cl6 + 608U, ptrs_s6, 24U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_gnb_s6, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_s6,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[3].value == UINT64_C(32) &&
                entries[4].value == UINT64_C(0x7fc0dead),
            288);
        /* 4. flip_kernel_impl<OpaqueType<4>> with negative st_out (PyTorch Flip.cu layout). */
        uint8_t fl_neg[528];
        int64_t n_neg = INT64_C(210);
        int32_t dims4_neg = INT32_C(4);
        uint32_t fsz[4] = {7U, 5U, 3U, 2U};
        int32_t fso[4] = {-4, 28, -140, 420};
        int32_t fsi[4] = {4, 28, 140, 420};
        uint64_t out_interior = (uint64_t)b_buf1 + UINT64_C(304);
        uint64_t in_base = (uint64_t)b_buf0;
        void* p_fln[2] = {&n_neg, fl_neg};
        (void)memset(fl_neg, 0, sizeof(fl_neg));
        (void)memcpy(fl_neg, &dims4_neg, 4U);
        for (uint32_t d = 0U; d < 4U; ++d) {
          (void)memcpy(fl_neg + 4U + (size_t)d * 12U, &fsz[d], 4U);
          (void)memcpy(fl_neg + 304U + (size_t)d * 8U, &fso[d], 4U);
          (void)memcpy(fl_neg + 308U + (size_t)d * 8U, &fsi[d], 4U);
        }
        (void)memcpy(fl_neg + 504U, &out_interior, 8U);
        (void)memcpy(fl_neg + 512U, &in_base, 8U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_fl4_neg, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                           UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_fln,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[4].value == UINT64_C(210) &&
                entries[6].value == UINT64_C(0) &&
                entries[7].value == UINT64_C(304) &&
                entries[11].value == (uint64_t)(uint32_t)INT32_C(-4) &&
                entries[12].value == UINT64_C(28) &&
                entries[13].value == (uint64_t)(uint32_t)INT32_C(-140) &&
                entries[14].value == UINT64_C(420) &&
                (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
            289);
      }

      /* Batch 114: DISCARD_V1 positive & negative allowlist, 128x128 GEMM & 64x128 BMM grids,
         multi-WG lpnorm clamps, FusedAdamMathFunctor (Adam/AdamW/AMSGrad/GradScaler/lr_ptr/BF16/FP16),
         BinaryOpListFunctorIf St5minusIfE, gelu_tanh fwd/bwd, bwd_elem modes 31..62,
         WelfordOps & NormOps on general-reduce-strided, and 16roll_cuda_kernel mode 8. */
      {
        /* 1. Dense GEMM 128x128 (f32/bf16) vs untouched 64x128 (f16) + DISCARD_V1 positive & negative. */
        uint8_t gm_req_f32[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U] = {0};
        uint8_t gm_req_bf16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U] = {0};
        uint8_t gm_req_f16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U] = {0};
        CUmodule mod_gf32 = (CUmodule)0, mod_gbf16 = (CUmodule)0, mod_gf16 = (CUmodule)0;
        CUfunction fn_gf32 = (CUfunction)0, fn_gbf16 = (CUfunction)0, fn_gf16 = (CUfunction)0;
        CUfunction fn_bgf32 = (CUfunction)0, fn_bgbf16 = (CUfunction)0, fn_bgf16 = (CUfunction)0;
        CUdeviceptr d_c_f32 = (CUdeviceptr)0, d_c_16 = (CUdeviceptr)0, d_c_big = (CUdeviceptr)0;
        CUdeviceptr d_a_gm = (CUdeviceptr)0, d_b_gm = (CUdeviceptr)0;
        CUdeviceptr d_bc_f32 = (CUdeviceptr)0, d_bc_16 = (CUdeviceptr)0;
        mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)gm_req_f32,
                                         MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                         MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
                                         MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                         sizeof(gm_req_f32));
        mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)gm_req_bf16,
                                         MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                         MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1,
                                         MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                         sizeof(gm_req_bf16));
        mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)gm_req_f16,
                                         MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                         MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1,
                                         MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                         sizeof(gm_req_f16));
        gm_req_f32[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
        gm_req_bf16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
        gm_req_f16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
        MF_TEST_REQUIRE(
            cuMemAlloc_v2(&d_c_f32, (size_t)256U * 256U * 4U) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&d_c_16, (size_t)256U * 256U * 2U) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&d_c_big, (size_t)256U * 256U * 4U + 256U) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&d_a_gm, (size_t)256U * 256U * 4U) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&d_b_gm, (size_t)256U * 256U * 4U) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&d_bc_f32, (size_t)3U * 128U * 256U * 4U) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&d_bc_16, (size_t)2U * 128U * 256U * 2U) == CUDA_SUCCESS &&
                cuModuleLoadData(&mod_gf32, gm_req_f32) == CUDA_SUCCESS &&
                cuModuleLoadData(&mod_gbf16, gm_req_bf16) == CUDA_SUCCESS &&
                cuModuleLoadData(&mod_gf16, gm_req_f16) == CUDA_SUCCESS &&
                cuModuleGetFunction(&fn_gf32, mod_gf32, "metaflux_cublas_sgemm_f32") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(&fn_gbf16, mod_gbf16, "metaflux_cublas_hgemm_bf16") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(&fn_gf16, mod_gf16, "metaflux_cublas_hgemm_f16") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(&fn_bgf32, mod_gf32,
                                    "metaflux_cublas_strided_batched_sgemm_f32") == CUDA_SUCCESS &&
                cuModuleGetFunction(&fn_bgbf16, mod_gbf16,
                                    "metaflux_cublas_strided_batched_hgemm_bf16") == CUDA_SUCCESS &&
                cuModuleGetFunction(&fn_bgf16, mod_gf16,
                                    "metaflux_cublas_strided_batched_hgemm_f16") == CUDA_SUCCESS,
            290);
        {
          uint32_t gd[11] = {65536U, 0U, 0U, 256U, 256U, 16U, 256U, 16U, 256U,
                             UINT32_C(0x3f800000), UINT32_C(0)};
          void* gp[14] = {0};
          gp[0] = &d_c_f32;
          gp[1] = &d_a_gm;
          gp[2] = &d_b_gm;
          for (uint32_t di = 0U; di < 11U; ++di) gp[3U + di] = &gd[di];
          /* Dense GEMM f32 256x256 (wg128=4 < 48, beta=0): dual-tile routes to 64x128 (4*2=8),
             entry_count=16, DISCARD_V1 set! */
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_gf32, UINT32_C(32), UINT32_C(32), UINT32_C(1), UINT32_C(8),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                             (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(16) &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8) &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(128) &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
              291);
          /* Negative DISCARD_V1: beta != 0, ldc > M, slab write_bytes < size, non-zero offset, C == A. */
          gd[10] = UINT32_C(0x3f800000); /* beta = 1.0 */
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_gf32, UINT32_C(32), UINT32_C(32), UINT32_C(1), UINT32_C(8),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
              292);
          gd[10] = UINT32_C(0);
          gd[0] = 16384U; gd[3] = 128U; gd[4] = 128U; gd[6] = 128U; gd[8] = 132U; /* ldc > M */
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_gf32, UINT32_C(16), UINT32_C(16), UINT32_C(1), UINT32_C(8),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
              293);
          gd[0] = 65536U; gd[3] = 256U; gd[4] = 256U; gd[6] = 256U; gd[8] = 256U;
          gp[0] = &d_c_big; /* write_bytes < size */
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_gf32, UINT32_C(32), UINT32_C(32), UINT32_C(1), UINT32_C(8),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
              294);
          CUdeviceptr d_c_off = d_c_big + UINT64_C(64);
          gp[0] = &d_c_off; /* offset != 0 */
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_gf32, UINT32_C(32), UINT32_C(32), UINT32_C(1), UINT32_C(8),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
              295);
          gp[0] = &d_a_gm; /* C == A alias */
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_gf32, UINT32_C(32), UINT32_C(32), UINT32_C(1), UINT32_C(8),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
              296);
          /* BF16 GEMM 256x256 (wg128=4 < 48 -> dual-tile 64x128 grid_x=8) & F16 GEMM 64x128 (grid_x=8) + DISCARD_V1. */
          gp[0] = &d_c_16;
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_gbf16, UINT32_C(32), UINT32_C(32), UINT32_C(1), UINT32_C(8),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(16) &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8) &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                  cuLaunchKernel(fn_gf16, UINT32_C(32), UINT32_C(32), UINT32_C(1), UINT32_C(8),
                                 UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                                 (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8) &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
              297);
          /* Batched GEMM: f32 (64x128), bf16 (64x128), f16 (untouched 64x64) + DISCARD_V1 & strideC hazard. */
          uint32_t bd[13] = {3U * 128U * 256U, 0U, 0U, 128U, 256U, 16U, 128U, 16U, 128U,
                             2048U, 4096U, 128U * 256U, UINT32_C(0x3f800000)};
          void* bp[16] = {0};
          bp[0] = &d_bc_f32; bp[1] = &d_a_gm; bp[2] = &d_b_gm;
          for (uint32_t di = 0U; di < 13U; ++di) bp[3U + di] = &bd[di];
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_bgf32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, bp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(12) &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
              298);
          /* BMM bf16 (64x128 -> 2*2*2=8) & f16 (64x64 -> 2*2*4=16) + strideC > M*N negative DISCARD_V1. */
          bd[0] = 2U * 128U * 256U;
          bp[0] = &d_bc_16;
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_bgbf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, bp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8) &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                  cuLaunchKernel(fn_bgf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                 UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, bp,
                                 (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16) &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
              299);
          bd[11] = 128U * 256U + 64U; /* strideC > M*N */
          bp[0] = &d_bc_f32;
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_bgf32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, bp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
              300);
        }
        MF_TEST_REQUIRE(
            cuModuleUnload(mod_gf16) == CUDA_SUCCESS &&
                cuModuleUnload(mod_gbf16) == CUDA_SUCCESS &&
                cuModuleUnload(mod_gf32) == CUDA_SUCCESS &&
                cuMemFree_v2(d_bc_16) == CUDA_SUCCESS &&
                cuMemFree_v2(d_bc_f32) == CUDA_SUCCESS &&
                cuMemFree_v2(d_b_gm) == CUDA_SUCCESS &&
                cuMemFree_v2(d_a_gm) == CUDA_SUCCESS &&
                cuMemFree_v2(d_c_big) == CUDA_SUCCESS &&
                cuMemFree_v2(d_c_16) == CUDA_SUCCESS &&
                cuMemFree_v2(d_c_f32) == CUDA_SUCCESS,
            301);

        /* 2. Multi-WG lpnorm clamps (>48 clamp and <4096 clamp), FusedAdamMathFunctor (AdamW/Adam/
              AMSGrad/GradScaler/lr_ptr/BF16/FP16) & BinaryOpListFunctorIf St5minusIfE + DISCARD_V1. */
        {
          CUfunction f_adamw_f32 = (CUfunction)0, f_adam_ams_bf16 = (CUfunction)0;
          CUfunction f_adamw_f16 = (CUfunction)0, f_mt_sub = (CUfunction)0;
          CUfunction f_mt_sub_oop = (CUfunction)0, f_mt_lp_big = (CUfunction)0;
          CUdeviceptr d_w = (CUdeviceptr)0, d_g = (CUdeviceptr)0, d_m = (CUdeviceptr)0;
          CUdeviceptr d_v = (CUdeviceptr)0, d_vm = (CUdeviceptr)0, d_step = (CUdeviceptr)0;
          CUdeviceptr d_lr = (CUdeviceptr)0, d_gs = (CUdeviceptr)0, d_fi = (CUdeviceptr)0;
          CUdeviceptr d_exact_mt = (CUdeviceptr)0, d_lp_big = (CUdeviceptr)0;
          CUdeviceptr d_lp_dst = (CUdeviceptr)0;
          MF_TEST_REQUIRE(
              cuModuleGetFunction(
                  &f_adamw_f32, b112_mod,
                  "_ZN2at6native52_GLOBAL__N__c815dac0_19_fused_adamw_impl_cu_8b44fa2325multi_tensor_apply_kernelINS1_32FusedOptimizerTensorListMetadataILi4EEENS1_20FusedAdamMathFunctorIfLi4ELNS0_9ADAM_MODEE1ELb0EEEJPKfdddddbS9_S9_EEEvT_T0_DpT1_") ==
                  CUDA_SUCCESS &&
                  cuModuleGetFunction(
                      &f_adam_ams_bf16, b112_mod,
                      "_ZN2at6native59_GLOBAL__N__72f4167f_26_fused_adam_amsgrad_impl_cu_169fdea025multi_tensor_apply_kernelINS1_32FusedOptimizerTensorListMetadataILi5EEENS1_20FusedAdamMathFunctorIN3c108BFloat16ELi5ELNS0_9ADAM_MODEE0ELb1EEEJPKfdddddbSB_SB_EEEvT_T0_DpT1_") ==
                      CUDA_SUCCESS &&
                  cuModuleGetFunction(
                      &f_adamw_f16, b112_mod,
                      "_ZN2at6native52_GLOBAL__N__c815dac0_19_fused_adamw_impl_cu_8b44fa2325multi_tensor_apply_kernelINS1_32FusedOptimizerTensorListMetadataILi4EEENS1_20FusedAdamMathFunctorIN3c104HalfELi4ELNS0_9ADAM_MODEE1ELb0EEEJPKfdddddbSB_SB_EEEvT_T0_DpT1_") ==
                      CUDA_SUCCESS &&
                  cuModuleGetFunction(
                      &f_mt_sub, b112_mod,
                      "_ZN2at6native25multi_tensor_apply_kernelINS0_18TensorListMetadataILi2EEENS0_21BinaryOpListFunctorIfLi2ESt5minusIfEEEEEviT_T0_") ==
                      CUDA_SUCCESS &&
                  cuModuleGetFunction(
                      &f_mt_sub_oop, b112_mod,
                      "_ZN2at6native25multi_tensor_apply_kernelINS0_18TensorListMetadataILi3EEENS0_21BinaryOpListFunctorIfLi3ESt5minusIfEEEEEviT_T0_") ==
                      CUDA_SUCCESS &&
                  cuModuleGetFunction(
                      &f_mt_lp_big, b112_mod,
                      "_ZN2at6native25multi_tensor_apply_kernelINS0_18TensorListMetadataILi1EEENS0_13LpNormFunctorIfLNS0_8NormTypeE1EEEEJPiEEvT_T0_DpT1_") ==
                      CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_w, (size_t)131072U * 4U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_g, (size_t)131072U * 4U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_m, (size_t)131072U * 4U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_v, (size_t)131072U * 4U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_vm, (size_t)131072U * 4U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_step, 4U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_lr, 4U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_gs, 4U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_fi, 4U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_exact_mt, 256U * 4U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_lp_big, (size_t)60U * 65536U * 4U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_lp_dst, 256U * 4U) == CUDA_SUCCESS,
              302);
          /* Fused AdamW f32 with 2 contiguous chunks coalesced -> 1 dispatch, 9 bufs + 7 scalars. */
          uint8_t adam_meta[4096];
          uint8_t adam_fn_dummy = UINT8_C(0);
          uint64_t a_lr_p = (uint64_t)d_lr, a_gs_p = (uint64_t)d_gs, a_fi_p = (uint64_t)d_fi;
          double a_lr = 0.001, a_b1 = 0.9, a_b2 = 0.999, a_wd = 0.01, a_eps = 1e-8;
          uint8_t a_max = UINT8_C(1);
          void* p_adam[11] = {adam_meta, &adam_fn_dummy, &a_lr_p, &a_lr, &a_b1, &a_b2,
                              &a_wd,     &a_eps,         &a_max,  &a_gs_p, &a_fi_p};
          (void)memset(adam_meta, 0, sizeof(adam_meta));
          {
            uint64_t pw = (uint64_t)d_w, pg = (uint64_t)d_g, pm = (uint64_t)d_m, pv = (uint64_t)d_v;
            uint64_t pst = (uint64_t)d_step;
            int64_t n_a = INT64_C(131072);
            int32_t c0 = INT32_C(0), c1 = INT32_C(1);
            (void)memcpy(adam_meta + 0U * 36U * 8U, &pw, 8U);
            (void)memcpy(adam_meta + 1U * 36U * 8U, &pg, 8U);
            (void)memcpy(adam_meta + 2U * 36U * 8U, &pm, 8U);
            (void)memcpy(adam_meta + 3U * 36U * 8U, &pv, 8U);
            (void)memcpy(adam_meta + 1152U, &n_a, 8U);
            (void)memcpy(adam_meta + 1440U, &pst, 8U);
            adam_meta[1728U + 0U] = UINT8_C(0);
            adam_meta[1728U + 1U] = UINT8_C(0);
            (void)memcpy(adam_meta + 2048U + 0U, &c0, 4U);
            (void)memcpy(adam_meta + 2048U + 4U, &c1, 4U);
          }
          uint32_t before_a =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          float lr_f = (float)a_lr, b1_f = (float)a_b1, b2_f = (float)a_b2;
          float wd_f = (float)a_wd, eps_f = (float)a_eps;
          uint32_t lr_u = 0, b1_u = 0, b2_u = 0, wd_u = 0, eps_u = 0;
          (void)memcpy(&lr_u, &lr_f, 4U);
          (void)memcpy(&b1_u, &b1_f, 4U);
          (void)memcpy(&b2_u, &b2_f, 4U);
          (void)memcpy(&wd_u, &wd_f, 4U);
          (void)memcpy(&eps_u, &eps_f, 4U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(f_adamw_f32, UINT32_C(2), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_adam,
                             (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                          before_a ==
                      UINT32_C(1) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(16) &&
                  entries[9].value == UINT64_C(131072) &&
                  entries[10].value ==
                      (UINT64_C(0) | (UINT64_C(1) << 2U) | (UINT64_C(1) << 4U) |
                       (UINT64_C(1) << 5U) | (UINT64_C(1) << 6U) | (UINT64_C(1) << 7U) |
                       (UINT64_C(1) << 9U)) &&
                  entries[11].value == (uint64_t)lr_u &&
                  entries[12].value == (uint64_t)b1_u &&
                  entries[13].value == (uint64_t)b2_u &&
                  entries[14].value == (uint64_t)wd_u &&
                  entries[15].value == (uint64_t)eps_u &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_READ) != UINT32_C(0) &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                  (entries[2].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                  (entries[3].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                  (entries[4].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(128),
              303);
          /* Fused Adam AMSGrad BF16 (depth=5, kMaxT=30, optional ptrs NULL). */
          a_lr_p = UINT64_C(0); a_gs_p = UINT64_C(0); a_fi_p = UINT64_C(0); a_max = UINT8_C(0);
          (void)memset(adam_meta, 0, sizeof(adam_meta));
          {
            uint64_t pw = (uint64_t)d_w, pg = (uint64_t)d_g, pm = (uint64_t)d_m;
            uint64_t pv = (uint64_t)d_v, pvm = (uint64_t)d_vm, pst = (uint64_t)d_step;
            int64_t n_a = INT64_C(256);
            int32_t c0 = INT32_C(0);
            (void)memcpy(adam_meta + 0U * 30U * 8U, &pw, 8U);
            (void)memcpy(adam_meta + 1U * 30U * 8U, &pg, 8U);
            (void)memcpy(adam_meta + 2U * 30U * 8U, &pm, 8U);
            (void)memcpy(adam_meta + 3U * 30U * 8U, &pv, 8U);
            (void)memcpy(adam_meta + 4U * 30U * 8U, &pvm, 8U);
            (void)memcpy(adam_meta + 1200U, &n_a, 8U);
            (void)memcpy(adam_meta + 1440U, &pst, 8U);
            adam_meta[1680U] = UINT8_C(0);
            (void)memcpy(adam_meta + 2000U, &c0, 4U);
          }
          MF_TEST_REQUIRE(
              cuLaunchKernel(f_adam_ams_bf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_adam,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[9].value == UINT64_C(256) &&
                  entries[10].value == (UINT64_C(1) | (UINT64_C(1) << 3U) | (UINT64_C(1) << 8U)) &&
                  entries[4].object_id != entries[3].object_id &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1),
              304);
          /* Fused AdamW FP16 (depth=4, kMaxT=36, dt=2, adamw=1). */
          (void)memset(adam_meta, 0, sizeof(adam_meta));
          {
            uint64_t pw = (uint64_t)d_w, pg = (uint64_t)d_g, pm = (uint64_t)d_m, pv = (uint64_t)d_v;
            uint64_t pst = (uint64_t)d_step;
            int64_t n_a = INT64_C(128);
            int32_t c0 = INT32_C(0);
            (void)memcpy(adam_meta + 0U * 36U * 8U, &pw, 8U);
            (void)memcpy(adam_meta + 1U * 36U * 8U, &pg, 8U);
            (void)memcpy(adam_meta + 2U * 36U * 8U, &pm, 8U);
            (void)memcpy(adam_meta + 3U * 36U * 8U, &pv, 8U);
            (void)memcpy(adam_meta + 1152U, &n_a, 8U);
            (void)memcpy(adam_meta + 1440U, &pst, 8U);
            adam_meta[1728U] = UINT8_C(0);
            (void)memcpy(adam_meta + 2048U, &c0, 4U);
          }
          MF_TEST_REQUIRE(
              cuLaunchKernel(f_adamw_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_adam,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[9].value == UINT64_C(128) &&
                  entries[10].value == (UINT64_C(2) | (UINT64_C(1) << 2U) | (UINT64_C(1) << 8U)),
              305);
          /* BinaryOpListFunctorIf St5minusIfE: in-place (NO DISCARD_V1) & out-of-place exact-size (DISCARD_V1!). */
          {
            uint8_t sub_meta[4096];
            void* p_sub[2] = {sub_meta, &adam_fn_dummy};
            uint64_t pa = (uint64_t)d_w, pb = (uint64_t)d_g, pc = (uint64_t)d_exact_mt;
            int64_t ns = INT64_C(256);
            int32_t c0 = INT32_C(0);
            /* depth=2 (kMaxT=64): in-place a -= b -> mode 0, scalar -1.0f, NO DISCARD_V1 */
            (void)memset(sub_meta, 0, sizeof(sub_meta));
            (void)memcpy(sub_meta + 0U * 64U * 8U, &pa, 8U);
            (void)memcpy(sub_meta + 1U * 64U * 8U, &pb, 8U);
            (void)memcpy(sub_meta + 2U * 64U * 8U, &ns, 8U);
            sub_meta[3U * 64U * 8U] = UINT8_C(0);
            (void)memcpy(sub_meta + 3U * 64U * 8U + 320U, &c0, 4U);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_mt_sub, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_sub,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == (UINT64_C(0) | UINT64_C(0x01000000)) &&
                    entries[6].value == UINT64_C(0xbf800000) &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
                306);
            /* depth=3 (kMaxT=48): out-of-place exact-size dst -> DISCARD_V1 SET! */
            (void)memset(sub_meta, 0, sizeof(sub_meta));
            (void)memcpy(sub_meta + 0U * 48U * 8U, &pa, 8U);
            (void)memcpy(sub_meta + 1U * 48U * 8U, &pb, 8U);
            (void)memcpy(sub_meta + 2U * 48U * 8U, &pc, 8U);
            (void)memcpy(sub_meta + 3U * 48U * 8U, &ns, 8U);
            sub_meta[4U * 48U * 8U] = UINT8_C(0);
            (void)memcpy(sub_meta + 4U * 48U * 8U + 320U, &c0, 4U);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_mt_sub_oop, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_sub,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == (UINT64_C(0) | UINT64_C(0x01000000)) &&
                    entries[6].value == UINT64_C(0xbf800000) &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                307);
          }
          /* Multi-WG lpnorm >48 clamp (60 chunks -> lp_w=48) & <4096 clamp (1000 elems -> lp_w=1). */
          {
            uint8_t lp_meta[4096];
            uint64_t lout = (uint64_t)d_lp_dst, lsrc = (uint64_t)d_lp_big;
            int32_t lmc = INT32_C(60);
            void* p_lpb[4] = {lp_meta, &adam_fn_dummy, &lout, &lmc};
            int64_t n60 = INT64_C(60) * INT64_C(65536);
            (void)memset(lp_meta, 0, sizeof(lp_meta));
            (void)memcpy(lp_meta + 0U, &lsrc, 8U);
            (void)memcpy(lp_meta + 110U * 8U, &n60, 8U);
            for (uint32_t ci = 0U; ci < 60U; ++ci) {
              int32_t cval = (int32_t)ci;
              lp_meta[2U * 110U * 8U + ci] = UINT8_C(0);
              (void)memcpy(lp_meta + 2U * 110U * 8U + 320U + (size_t)ci * 4U, &cval, 4U);
            }
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_mt_lp_big, UINT32_C(60), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_lpb,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[2].value == (uint64_t)n60 &&
                    entries[5].value == ((UINT64_C(47) << 16U) | UINT64_C(59)) &&
                    hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(48),
                308);
            int64_t n_sm = INT64_C(1000);
            (void)memcpy(lp_meta + 110U * 8U, &n_sm, 8U);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_mt_lp_big, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_lpb,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[2].value == UINT64_C(1000) &&
                    entries[5].value == UINT64_C(0) &&
                    hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1),
                309);
          }
          MF_TEST_REQUIRE(
              cuMemFree_v2(d_lp_dst) == CUDA_SUCCESS && cuMemFree_v2(d_lp_big) == CUDA_SUCCESS &&
                  cuMemFree_v2(d_exact_mt) == CUDA_SUCCESS && cuMemFree_v2(d_fi) == CUDA_SUCCESS &&
                  cuMemFree_v2(d_gs) == CUDA_SUCCESS && cuMemFree_v2(d_lr) == CUDA_SUCCESS &&
                  cuMemFree_v2(d_step) == CUDA_SUCCESS && cuMemFree_v2(d_vm) == CUDA_SUCCESS &&
                  cuMemFree_v2(d_v) == CUDA_SUCCESS && cuMemFree_v2(d_m) == CUDA_SUCCESS &&
                  cuMemFree_v2(d_g) == CUDA_SUCCESS && cuMemFree_v2(d_w) == CUDA_SUCCESS,
              310);
        }

        /* 3. gelu_tanh fwd/bwd & bwd_elem modes 31..62 (incl. SELU, Softplus FP16 thr, Huber/
              SmoothL1 bwd permute+norm+0D broadcast, unary math 47..58, atan2/xlogy 59/60,
              2-subphase hardtanh_bwd 61+62 + exact-size DISCARD_V1 positive & negative). */
        {
          CUdeviceptr d_ex_dst = (CUdeviceptr)0, d_ex_a = (CUdeviceptr)0;
          CUdeviceptr d_ex_b = (CUdeviceptr)0, d_ex_c = (CUdeviceptr)0;
          CUdeviceptr d_ex_16 = (CUdeviceptr)0;
          uint32_t ne = UINT32_C(16);
          MF_TEST_REQUIRE(
              cuMemAlloc_v2(&d_ex_dst, 64U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_ex_a, 64U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_ex_b, 64U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_ex_c, 64U) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_ex_16, 32U) == CUDA_SUCCESS,
              311);
          void* ptrs4[4] = {(void*)(uintptr_t)d_ex_dst, (void*)(uintptr_t)d_ex_a,
                            (void*)(uintptr_t)d_ex_b, (void*)(uintptr_t)d_ex_c};
          uint8_t fn_cap[32] = {0};
          void* p_vec[3] = {&ne, fn_cap, ptrs4};

          /* gelu_tanh fwd (EELj2EE -> 1, EELj6EE -> 0) + DISCARD_V1 positive/negative. */
          {
            CUfunction f_gt = (CUfunction)0, f_ge = (CUfunction)0, f_gbt = (CUfunction)0, f_gbe = (CUfunction)0;
            MF_TEST_REQUIRE(
                cuModuleGetFunction(
                    &f_gt, b112_mod,
                    "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseENS0_8GeluTypeEEXadL_ZNS0_18GeluCUDAKernelImplES5_S6_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_") ==
                    CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_ge, b112_mod,
                        "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseENS0_8GeluTypeEEXadL_ZNS0_18GeluCUDAKernelImplES5_S6_EELj6EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_gbt, b112_mod,
                        "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseENS0_8GeluTypeEEXadL_ZNS0_26GeluBackwardCUDAKernelImplES5_S6_EELj2EEFfffEJEESt5arrayIPcLm3EEEEviT0_T1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_gbe, b112_mod,
                        "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseENS0_8GeluTypeEEXadL_ZNS0_26GeluBackwardCUDAKernelImplES5_S6_EELj6EEFfffEJEESt5arrayIPcLm3EEEEviT0_T1_") ==
                        CUDA_SUCCESS,
                312);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_gt, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[3].value == (UINT64_C(1) | UINT64_C(0x100)) &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                    cuLaunchKernel(f_ge, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                   UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                                   (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[3].value == (UINT64_C(0) | UINT64_C(0x100)) &&
                    cuLaunchKernel(f_gbt, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                   UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                                   (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == (UINT64_C(31) | UINT64_C(0x01000000)) &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                    cuLaunchKernel(f_gbe, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                   UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                                   (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == (UINT64_C(6) | UINT64_C(0x01000000)),
                313);
            /* Sub-allocated bwd_elem (write_bytes < size) must NOT emit DISCARD_V1. */
            uint32_t ne_half = UINT32_C(8);
            void* p_vec_half[3] = {&ne_half, fn_cap, ptrs4};
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_gbt, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec_half,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
                314);
          }

          /* Table-driven verification of bwd_elem modes 32..39, 47..60 (single-dispatch). */
          {
            static const struct {
              const char* sym;
              uint32_t exp_mode;
              uint32_t cap_u32;
            } be_cases[] = {
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_14TensorIteratorEEXadL_ZNS0_16hardswish_kernelES5_EELj2EEFffEJKfS6_S6_S6_EESt5arrayIPcLm2EEEEviT0_T1_",
                 32U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_14TensorIteratorEEXadL_ZNS0_25hardswish_backward_kernelES5_EELj2EEFfffEJKfS6_S6_S6_EESt5arrayIPcLm3EEEEviT0_T1_",
                 33U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_18hardsigmoid_kernelES5_EELj2EEFffEJKfS6_S6_S6_EESt5arrayIPcLm2EEEEviT0_T1_",
                 34U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_27hardsigmoid_backward_kernelES5_EELj2EEFfffEJKfS6_S6_S6_EESt5arrayIPcLm3EEEEviT0_T1_",
                 35U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_11mish_kernelES5_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 36U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_14TensorIteratorEEXadL_ZNS0_20mish_backward_kernelES5_EELj2EEFfffEJEESt5arrayIPcLm3EEEEviT0_T1_",
                 37U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_14TensorIteratorEdEXadL_ZNS0_17huber_kernel_cudaES5_dEELj2EEFfffEJfEESt5arrayIPcLm3EEEEviT0_T1_",
                 38U, UINT32_C(0x3fc00000)},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEdEXadL_ZNS0_21smooth_l1_kernel_cudaES5_dEELj2EEFfffEJfEESt5arrayIPcLm3EEEEviT0_T1_",
                 39U, UINT32_C(0x3f000000)},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_17floor_kernel_cudaES5_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 47U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_16ceil_kernel_cudaES5_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 48U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_17round_kernel_cudaES5_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 49U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_17trunc_kernel_cudaES5_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 50U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_17log1p_kernel_cudaES5_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 51U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_17expm1_kernel_cudaES5_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 52U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_16exp2_kernel_cudaES5_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 53U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_16log2_kernel_cudaES5_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 54U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_15erf_kernel_cudaES5_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 55U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_16atan_kernel_cudaES5_EELj2EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 56U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_16asin_kernel_cudaES5_EELj5EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 57U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_16acos_kernel_cudaES5_EELj5EEFffEJEESt5arrayIPcLm2EEEEviT0_T1_",
                 58U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BinaryFunctorIfff18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_17atan2_kernel_cudaES6_EELj2EEFfffEJEEEESt5arrayIPcLm3EEEEviT0_T1_",
                 59U, 0U},
                {"_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BinaryFunctorIfff18__nv_hdl_wrapper_tILb0ELb1ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseEEXadL_ZNS0_17xlogy_kernel_cudaES6_EELj2EEFfffEJEEEESt5arrayIPcLm3EEEEviT0_T1_",
                 60U, 0U},
            };
            for (size_t ci = 0U; ci < sizeof(be_cases) / sizeof(be_cases[0]); ++ci) {
              CUfunction f_op = (CUfunction)0;
              (void)memset(fn_cap, 0, sizeof(fn_cap));
              (void)memcpy(fn_cap, &be_cases[ci].cap_u32, 4U);
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(&f_op, b112_mod, be_cases[ci].sym) == CUDA_SUCCESS &&
                      cuLaunchKernel(f_op, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                     UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[5].value == (uint64_t)be_cases[ci].exp_mode &&
                      entries[6].value == (uint64_t)be_cases[ci].cap_u32,
                  315);
            }
          }

          /* Special bwd_elem modes: ELU/SELU (40/41/42), Softplus FP16 thr (43/44),
             Huber/SmoothL1 bwd (45/46 + norm + 0D broadcast), Hardtanh bwd (61+62). */
          {
            CUfunction f_elu = (CUfunction)0, f_elub = (CUfunction)0;
            CUfunction f_sp = (CUfunction)0, f_spb = (CUfunction)0;
            CUfunction f_hubb = (CUfunction)0, f_sl1b = (CUfunction)0, f_htb = (CUfunction)0;
            CUfunction f_hubb_bc = (CUfunction)0;
            MF_TEST_REQUIRE(
                cuModuleGetFunction(
                    &f_elu, b112_mod,
                    "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKN3c106ScalarES7_S7_EXadL_ZNS0_10elu_kernelES5_S7_S7_S7_EELj2EEFffEJfffEESt5arrayIPcLm2EEEEviT0_T1_") ==
                    CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_elub, b112_mod,
                        "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKN3c106ScalarES7_S7_bEXadL_ZNS0_19elu_backward_kernelES5_S7_S7_S7_bEELj2EEFfffEJfffbEESt5arrayIPcLm3EEEEviT0_T1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_sp, b112_mod,
                        "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKN3c106ScalarES7_EXadL_ZNS0_15softplus_kernelES5_S7_S7_EELj2EEFffEJffEESt5arrayIPcLm2EEEEviT0_T1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_spb, b112_mod,
                        "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKN3c106ScalarES7_EXadL_ZNS0_24softplus_backward_kernelES5_S7_S7_EELj2EEFfffEJffEESt5arrayIPcLm3EEEEviT0_T1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_hubb, b112_mod,
                        "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_14TensorIteratorERKN3c106ScalarEdEXadL_ZNS0_26huber_backward_cuda_kernelES5_S8_dEELj2EEFffffEJffEESt5arrayIPcLm4EEEEviT0_T1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_hubb_bc, b112_mod,
                        "_ZN2at6native18elementwise_kernelILi128ELi2E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKS2_ILb0ELb0ELb0ES3_IPFvRNS_14TensorIteratorERKN3c106ScalarEdEXadL_ZNS0_26huber_backward_cuda_kernelES7_SB_dEELj2EEFffffEJffEEEXadL_ZNS0_22gpu_kernel_impl_nocastISG_EEvS5_RKT_EELj1EEFviEJ16OffsetCalculatorILi4EjLb0EESt5arrayIPcLm4EESH_EEEEviT1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_sl1b, b112_mod,
                        "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_14TensorIteratorERKN3c106ScalarEdEXadL_ZNS0_30smooth_l1_backward_cuda_kernelES5_S8_dEELj9EEFN3c108BFloat16ES9_S9_S9_EJS9_S9_EESt5arrayIPcLm4EEEEviT0_T1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_htb, b112_mod,
                        "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_14TensorIteratorERKN3c106ScalarES8_EXadL_ZNS0_24hardtanh_backward_kernelES5_S8_S8_EELj2EEFfffEJffEESt5arrayIPcLm3EEEEviT0_T1_") ==
                        CUDA_SUCCESS,
                316);
            /* ELU fwd (alpha=1.0, scale=1.0, input_scale=1.0 -> single mode 40) & SELU (2 subphases). */
            float elu_c[3] = {1.0f, 1.0f, 1.0f};
            (void)memcpy(fn_cap, elu_c, sizeof(elu_c));
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_elu, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == UINT64_C(40) &&
                    entries[6].value == UINT64_C(0x3f800000),
                317);
            elu_c[0] = 3.0f; elu_c[1] = 2.0f; elu_c[2] = 1.0f; /* eff_a=1.5, scale=2.0 -> 2 subphases ending with mode 8 (*2.0) */
            (void)memcpy(fn_cap, elu_c, sizeof(elu_c));
            uint32_t before_sp =
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_elu, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                               (void**)0) == CUDA_SUCCESS &&
                    cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                    atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                            before_sp ==
                        UINT32_C(2) &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == (UINT64_C(8) | UINT64_C(0x01000000)) &&
                    entries[6].value == UINT64_C(0x40000000),
                318);
            /* ELU bwd is_result=0 -> mode 41; is_result=1 -> mode 42; SELU is_result=1 -> 3 subphases. */
            float elub_c[3] = {1.5f, 1.0f, 1.0f};
            (void)memcpy(fn_cap, elub_c, sizeof(elub_c));
            fn_cap[12] = UINT8_C(0);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_elub, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == UINT64_C(41) &&
                    entries[6].value == UINT64_C(0x3fc00000),
                319);
            fn_cap[12] = UINT8_C(1);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_elub, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == UINT64_C(42) &&
                    entries[6].value == UINT64_C(0x3fc00000),
                320);
            elub_c[0] = 1.758f; elub_c[1] = 1.0507f; elub_c[2] = 1.0f;
            (void)memcpy(fn_cap, elub_c, sizeof(elub_c));
            fn_cap[12] = UINT8_C(1);
            before_sp =
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_elub, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                               (void**)0) == CUDA_SUCCESS &&
                    cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                    atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                            before_sp ==
                        UINT32_C(3),
                321);
            /* Softplus fwd/bwd: beta=2.0f, threshold=20.0f (FP16 0x4d00 -> (0x4d00<<8)|43/44). */
            float sp_c[2] = {2.0f, 20.0f};
            (void)memcpy(fn_cap, sp_c, sizeof(sp_c));
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_sp, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == ((UINT64_C(0x4d00) << 8U) | UINT64_C(43)) &&
                    entries[6].value == UINT64_C(0x40000000) &&
                    cuLaunchKernel(f_spb, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                   UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                                   (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == ((UINT64_C(0x4d00) << 8U) | UINT64_C(44)) &&
                    entries[6].value == UINT64_C(0x40000000),
                322);
            /* Huber bwd: norm=1.0 -> single mode 45 with permuted (a=dy=c, b=x=a, c=y=b);
               norm=0.25 -> 2 subphases (mode 45 then mode 8 * 0.25); 0D broadcast dy -> 2+ subphases. */
            float hb_c[2] = {1.0f, 1.5f};
            (void)memcpy(fn_cap, hb_c, sizeof(hb_c));
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_hubb, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == UINT64_C(45) &&
                    entries[6].value == UINT64_C(0x3fc00000),
                323);
            hb_c[0] = 0.25f;
            hb_c[1] = 2.0f;
            (void)memcpy(fn_cap, hb_c, sizeof(hb_c));
            before_sp =
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_hubb, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                               (void**)0) == CUDA_SUCCESS &&
                    cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                    atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                            before_sp ==
                        UINT32_C(2) &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == (UINT64_C(8) | UINT64_C(0x01000000)) &&
                    entries[6].value == UINT64_C(0x3e800000),
                324);
            /* Huber bwd with 0D broadcast grad_output (st4[3] == 0) via 18elementwise_kernel! */
            {
              uint8_t cl4[800];
              int32_t dims1 = INT32_C(1);
              uint32_t sz0 = UINT32_C(16);
              uint32_t st4_v[4] = {4U, 4U, 4U, 0U};
              uint64_t p4_v[4] = {(uint64_t)d_ex_dst, (uint64_t)d_ex_a,
                                  (uint64_t)d_ex_b, (uint64_t)d_ex_c};
              void* p_bc4[2] = {&ne, cl4};
              (void)memset(cl4, 0, sizeof(cl4));
              (void)memcpy(cl4 + 0U, &dims1, 4U);
              (void)memcpy(cl4 + 4U, &sz0, 4U);
              (void)memcpy(cl4 + 304U, st4_v, sizeof(st4_v));
              (void)memcpy(cl4 + 704U, p4_v, sizeof(p4_v));
              float hb_bc[2] = {0.5f, 2.5f};
              (void)memcpy(cl4 + 736U, hb_bc, sizeof(hb_bc));
              before_sp =
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
              MF_TEST_REQUIRE(
                  cuLaunchKernel(f_hubb_bc, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                 UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_bc4,
                                 (void**)0) == CUDA_SUCCESS &&
                      cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                      atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                              before_sp ==
                          UINT32_C(3),
                  325);
            }
            /* SmoothL1 bwd BF16: captures 2 x uint16 (norm=1.0 -> 0x3f80, beta=0.5 -> 0x3f00). */
            uint16_t sl1_bf16[2] = {UINT16_C(0x3f80), UINT16_C(0x3f00)};
            (void)memcpy(fn_cap, sl1_bf16, sizeof(sl1_bf16));
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_sl1b, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == UINT64_C(46) &&
                    entries[6].value == UINT64_C(0x3f000000),
                326);
            /* Hardtanh bwd: 2 subphases (mode 61 min_val=-1.0f, mode 62 max_val=1.0f). */
            float ht_c[2] = {-1.0f, 1.0f};
            (void)memcpy(fn_cap, ht_c, sizeof(ht_c));
            before_sp =
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_htb, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                               (void**)0) == CUDA_SUCCESS &&
                    cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                    atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                            before_sp ==
                        UINT32_C(2) &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == UINT64_C(62) &&
                    entries[6].value == UINT64_C(0x3f800000),
                327);
          }

          /* 4. WelfordOps (var/std + var_mean) & NormOps (L2/L2_sq/L1/Linf) on general-reduce-strided. */
          {
            CUfunction f_welf_f32 = (CUfunction)0, f_welf_bf16 = (CUfunction)0;
            CUfunction f_n2_f32 = (CUfunction)0, f_n2_bf16_sq = (CUfunction)0;
            CUfunction f_n1_f16 = (CUfunction)0, f_ninf_f32 = (CUfunction)0;
            MF_TEST_REQUIRE(
                cuModuleGetFunction(
                    &f_welf_f32, b112_mod,
                    "_ZN2at6native13reduce_kernelILi128ELi4ENS0_8ReduceOpIfNS0_10WelfordOpsIffiN6thrust44THRUST_200500_500_600_700_750_800_860_900_NS4pairIffEEEEjfLi2ELi2EEEEEvT1_") ==
                    CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_welf_bf16, b112_mod,
                        "_ZN2at6native13reduce_kernelILi128ELi4ENS0_8ReduceOpIN3c108BFloat16ENS0_10WelfordOpsIS4_fiN6thrust44THRUST_200500_500_600_700_750_800_860_900_NS4pairIS4_S4_EEEEjS4_Li2ELi2EEEEEvT1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_n2_f32, b112_mod,
                        "_ZN2at6native13reduce_kernelILi128ELi4ENS0_8ReduceOpIfNS0_10NormTwoOpsIfffLb1EEEjfLi4ELi4EEEEEvT1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_n2_bf16_sq, b112_mod,
                        "_ZN2at6native13reduce_kernelILi128ELi4ENS0_8ReduceOpIN3c108BFloat16ENS0_10NormTwoOpsIS4_fS4_Lb0EEEjS4_Li4ELi4EEEEEvT1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_n1_f16, b112_mod,
                        "_ZN2at6native13reduce_kernelILi128ELi4ENS0_8ReduceOpIN3c104HalfENS0_10NormOneOpsIS4_fS4_EEjS4_Li4ELi4EEEEEvT1_") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_ninf_f32, b112_mod,
                        "_ZN2at6native13reduce_kernelILi128ELi4ENS0_8ReduceOpIfNS0_9AbsMaxOpsIfffEEjfLi4ELi4EEEEEvT1_") ==
                        CUDA_SUCCESS,
                328);
            /* Build standard ReduceOp struct (ops@0, cfg@24, in_calc@88, out_calc@492, src@1000, dst0@1008, dst1@1016, nout@1040). */
            uint8_t rop[1120];
            void* p_rop[1] = {rop};
            uint64_t rsrc = (uint64_t)d_ex_a, rdst0 = (uint64_t)d_ex_dst, rdst1 = (uint64_t)d_ex_b;
            int32_t cfg_w[3] = {16, 4, 4}; /* 4 outputs x 4 inputs */
            int32_t d1 = 1;
            uint32_t sz4 = 4U, st_in_f32 = 4U, st_out_f32[2] = {4U, 16U};
            float corr1 = 1.0f, corr0 = 0.0f;
            (void)memset(rop, 0, sizeof(rop));
            (void)memcpy(rop + 0U, &corr1, 4U);
            rop[4U] = UINT8_C(0); /* var, correction=1 */
            (void)memcpy(rop + 24U, cfg_w, sizeof(cfg_w));
            (void)memcpy(rop + 88U, &d1, 4U);
            (void)memcpy(rop + 92U, &sz4, 4U);
            (void)memcpy(rop + 392U, &st_in_f32, 4U);
            (void)memcpy(rop + 492U, &d1, 4U);
            (void)memcpy(rop + 496U, &sz4, 4U);
            (void)memcpy(rop + 796U, st_out_f32, sizeof(st_out_f32));
            (void)memcpy(rop + 1000U, &rsrc, 8U);
            (void)memcpy(rop + 1008U, &rdst0, 8U);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_welf_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rop,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[2].value == UINT64_C(4) &&
                    entries[3].value == UINT64_C(4) &&
                    entries[4].value ==
                        (UINT64_C(0) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 8U) |
                         (UINT64_C(2) << 12U) | (UINT64_C(1) << 16U)),
                329);
            /* WelfordOps 2-output var_mean (dst1@1016, nout=2@1040 -> 2 subphases, 2nd is mean op=1). */
            int32_t nout2 = 2;
            float corr2 = 2.0f;
            (void)memcpy(rop + 0U, &corr2, 4U);
            (void)memcpy(rop + 1016U, &rdst1, 8U);
            (void)memcpy(rop + 1040U, &nout2, 4U);
            uint32_t before_w =
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_welf_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rop,
                               (void**)0) == CUDA_SUCCESS &&
                    cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                    atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                            before_w ==
                        UINT32_C(2) &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[4].value ==
                        (UINT64_C(0) | (UINT64_C(1) << 2U) | (UINT64_C(1) << 4U) |
                         (UINT64_C(1) << 8U)),
                330);
            /* WelfordOps BF16 std (correction=0, take_sqrt=1 -> dt=1, op_ext=3, corr=0). */
            uint32_t st_in_16 = 2U, st_out_16[2] = {2U, 8U};
            uint64_t zero64 = UINT64_C(0);
            int32_t nout1 = 1;
            (void)memcpy(rop + 0U, &corr0, 4U);
            rop[4U] = UINT8_C(1);
            (void)memcpy(rop + 392U, &st_in_16, 4U);
            (void)memcpy(rop + 796U, st_out_16, sizeof(st_out_16));
            (void)memcpy(rop + 1016U, &zero64, 8U);
            (void)memcpy(rop + 1040U, &nout1, 4U);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_welf_bf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rop,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[4].value ==
                        (UINT64_C(1) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 8U) |
                         (UINT64_C(3) << 12U)),
                331);
            /* NormTwoOps (L2 f32 & L2_sq bf16), NormOneOps (L1 f16), AbsMaxOps (Linf f32). */
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_n2_bf16_sq, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rop,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[4].value ==
                        (UINT64_C(1) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 8U) |
                         (UINT64_C(4) << 12U) | (UINT64_C(3) << 16U)) &&
                    cuLaunchKernel(f_n1_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                   UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rop,
                                   (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[4].value ==
                        (UINT64_C(2) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 8U) |
                         (UINT64_C(4) << 12U) | (UINT64_C(1) << 16U)),
                332);
            (void)memcpy(rop + 392U, &st_in_f32, 4U);
            (void)memcpy(rop + 796U, st_out_f32, sizeof(st_out_f32));
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_n2_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rop,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[4].value ==
                        (UINT64_C(0) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 8U) |
                         (UINT64_C(4) << 12U)) &&
                    cuLaunchKernel(f_ninf_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                   UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rop,
                                   (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[4].value ==
                        (UINT64_C(0) | (UINT64_C(1) << 4U) | (UINT64_C(1) << 8U) |
                         (UINT64_C(4) << 12U) | (UINT64_C(2) << 16U)),
                333);
          }

          /* 5. 16roll_cuda_kernel (f32/bf16/f16/i64/i32) -> general-index mode 8, NO DISCARD_V1. */
          {
            CUfunction f_rf32 = (CUfunction)0, f_rbf16 = (CUfunction)0, f_rf16 = (CUfunction)0;
            CUfunction f_ri64 = (CUfunction)0, f_ri32 = (CUfunction)0;
            MF_TEST_REQUIRE(
                cuModuleGetFunction(&f_rf32, b112_mod,
                                    "_ZN2at6native16roll_cuda_kernelIfEEvPKT_PS2_llllll") ==
                    CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_rbf16, b112_mod,
                        "_ZN2at6native16roll_cuda_kernelIN3c108BFloat16EEEvPKT_PS4_llllll") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_rf16, b112_mod,
                        "_ZN2at6native16roll_cuda_kernelIN3c104HalfEEEvPKT_PS4_llllll") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(&f_ri64, b112_mod,
                                        "_ZN2at6native16roll_cuda_kernelIlEEvPKT_PS2_llllll") ==
                        CUDA_SUCCESS &&
                    cuModuleGetFunction(&f_ri32, b112_mod,
                                        "_ZN2at6native16roll_cuda_kernelIiEEvPKT_PS2_llllll") ==
                        CUDA_SUCCESS,
                334);
            uint64_t r_in = (uint64_t)d_ex_a, r_out = (uint64_t)d_ex_dst;
            int64_t r_n = INT64_C(16), r_dim = INT64_C(1), r_start = INT64_C(3);
            int64_t r_size = INT64_C(4), r_stride = INT64_C(2), r_tdims = INT64_C(3);
            void* p_roll[8] = {&r_in, &r_out, &r_n, &r_dim, &r_start, &r_size, &r_stride, &r_tdims};
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_rf32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_roll,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[4].value == UINT64_C(16) &&
                    entries[5].value == (UINT64_C(0) | (UINT64_C(1) << 8U)) &&
                    entries[6].value == UINT64_C(4) &&
                    entries[7].value == UINT64_C(3) &&
                    entries[8].value == UINT64_C(2) &&
                    entries[9].value == UINT64_C(2) &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
                335);
            /* BF16 with negative start=-1 -> normalized mod 4 = 3; F16 dt=2; I32 dt=0|(1<<8)|(1<<9); I64 N=8 dt=3. */
            r_start = INT64_C(-1);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_rbf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_roll,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == (UINT64_C(1) | (UINT64_C(1) << 8U)) &&
                    entries[7].value == UINT64_C(3) &&
                    cuLaunchKernel(f_rf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                   UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_roll,
                                   (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value == (UINT64_C(2) | (UINT64_C(1) << 8U)) &&
                    cuLaunchKernel(f_ri32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                   UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_roll,
                                   (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[5].value ==
                        (UINT64_C(0) | (UINT64_C(1) << 8U) | (UINT64_C(1) << 9U)),
                336);
            r_n = INT64_C(8); r_stride = INT64_C(1); r_start = INT64_C(1);
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_ri64, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_roll,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[4].value == UINT64_C(8) &&
                    entries[5].value == (UINT64_C(3) | (UINT64_C(1) << 8U)) &&
                    entries[7].value == UINT64_C(1) &&
                    entries[9].value == UINT64_C(2),
                337);
          }

          /* 6. Cast positive DISCARD_V1 (general-cast-f32-to-16b exact-size) & cat negative DISCARD_V1. */
          {
            CUfunction f_cf16 = (CUfunction)0, f_cat_neg = (CUfunction)0;
            void* p_cast_arr[2] = {(void*)(uintptr_t)d_ex_16, (void*)(uintptr_t)d_ex_a};
            void* p_cast[3] = {&ne, fn_cap, p_cast_arr};
            MF_TEST_REQUIRE(
                cuModuleGetFunction(
                    &f_cf16, b112_mod,
                    "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_24float16_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlfE_St5arrayIPcLm2EEEEviT0_T1_") ==
                    CUDA_SUCCESS &&
                    cuModuleGetFunction(
                        &f_cat_neg, b112_mod,
                        "_ZN2at6native19CatArrayBatchedCopyINS0_10OpaqueTypeILj2EEEjLi1ELi128ELi1EEEv") ==
                        CUDA_SUCCESS &&
                    cuLaunchKernel(f_cf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                   UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cast,
                                   (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                338);
            /* CatArrayBatchedCopy (exact-size 16x2B = 32B output): must NEVER emit DISCARD_V1. */
            uint8_t cat_in[2800];
            uint32_t cat_os[8] = {0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
            uint64_t cat_dst = (uint64_t)d_ex_16;
            uint64_t cat_sp[2] = {(uint64_t)d_ex_a, (uint64_t)d_ex_b};
            uint32_t cat_so[2] = {UINT32_C(0), UINT32_C(8)};
            uint32_t cat_sd[2] = {UINT32_C(8), UINT32_C(8)};
            uint32_t cat_se[2] = {UINT32_C(8), UINT32_C(8)};
            uint8_t cat_sc[2] = {UINT8_C(1), UINT8_C(1)};
            uint32_t cat_dim = UINT32_C(0);
            uint32_t cat_trail = UINT32_C(1);
            void* p_cat[5] = {&cat_dst, cat_in, cat_os, &cat_dim, &cat_trail};
            (void)memset(cat_in, 0, sizeof(cat_in));
            (void)memcpy(cat_in + 0U, cat_sp, sizeof(cat_sp));
            (void)memcpy(cat_in + 128U * 8U, cat_so, sizeof(cat_so));
            (void)memcpy(cat_in + 128U * 8U + 128U * 4U, cat_sd, sizeof(cat_sd));
            (void)memcpy(cat_in + 128U * 8U + 256U * 4U, cat_se, sizeof(cat_se));
            (void)memcpy(cat_in + 128U * 8U + 384U * 4U, cat_sc, sizeof(cat_sc));
            MF_TEST_REQUIRE(
                cuLaunchKernel(f_cat_neg, UINT32_C(1), UINT32_C(2), UINT32_C(1), UINT32_C(128),
                               UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cat,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
                340);

            /* 7. Verify MF_CUDA_ARGUMENT_CACHE_CAPACITY=2048 holds >512 distinct blocks with 0 evictions. */
            CUfunction f_cache_elu = (CUfunction)0;
            uint32_t rel_before =
                atomic_load_explicit(&fixture.argument_release_calls, memory_order_acquire);
            MF_TEST_REQUIRE(
                cuModuleGetFunction(
                    &f_cache_elu, b112_mod,
                    "_ZN2at6native29vectorized_elementwise_kernelILi4E18__nv_hdl_wrapper_tILb0ELb0ELb0E11__nv_dl_tagIPFvRNS_18TensorIteratorBaseERKN3c106ScalarES7_S7_EXadL_ZNS0_10elu_kernelES5_S7_S7_S7_EELj2EEFffEJfffEESt5arrayIPcLm2EEEEviT0_T1_") ==
                    CUDA_SUCCESS,
                341);
            for (uint32_t ci = UINT32_C(0); ci < UINT32_C(600); ++ci) {
              float c_elu[3] = {10.0f + (float)ci, 1.0f, 1.0f};
              (void)memcpy(fn_cap, c_elu, sizeof(c_elu));
              MF_TEST_REQUIRE(
                  cuLaunchKernel(f_cache_elu, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                 UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                                 (void**)0) == CUDA_SUCCESS,
                  342);
            }
            uint32_t reg_after_600 =
                atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
            for (uint32_t ci = UINT32_C(0); ci < UINT32_C(16); ++ci) {
              float c_elu[3] = {10.0f + (float)ci, 1.0f, 1.0f};
              (void)memcpy(fn_cap, c_elu, sizeof(c_elu));
              MF_TEST_REQUIRE(
                  cuLaunchKernel(f_cache_elu, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                                 UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_vec,
                                 (void**)0) == CUDA_SUCCESS,
                  343);
            }
            MF_TEST_REQUIRE(
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                    atomic_load_explicit(&fixture.argument_release_calls, memory_order_acquire) ==
                        rel_before &&
                    atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) ==
                        reg_after_600,
                344);
          }

          MF_TEST_REQUIRE(
              cuMemFree_v2(d_ex_16) == CUDA_SUCCESS && cuMemFree_v2(d_ex_c) == CUDA_SUCCESS &&
                  cuMemFree_v2(d_ex_b) == CUDA_SUCCESS && cuMemFree_v2(d_ex_a) == CUDA_SUCCESS &&
                  cuMemFree_v2(d_ex_dst) == CUDA_SUCCESS,
              339);
        }

        /* Batch 115: Dual-tile GEMM, im2col vec8/vec4, 1-WG/row norm/softmax & cunn_SoftMax*,
           2-subphase O(M*N) norm-bwd, expanded DISCARD_V1 allowlist + dummy-slot repoints,
           and 25+ PyTorch 2.11 ops (bwd-elem 12/63..83, mask-cond-u8 9..10, index 7/9). */
        {
          mf_argument_block_header_v1 prev_hdr;
          mf_argument_entry_v1 prev_entries[16];
          CUdeviceptr d_115_a = (CUdeviceptr)0, d_115_b = (CUdeviceptr)0, d_115_c = (CUdeviceptr)0;
          CUdeviceptr d_115_d = (CUdeviceptr)0, d_115_e = (CUdeviceptr)0;
          /* 1. Dual-Tile FP32/BF16 GEMM: 1024x1024 -> 128x128 (grid_x=64), 3136x256 -> 64x128 (grid_x=98),
                3136x256 beta!=0 -> 128x128 (grid_x=50, DISCARD_V1=0). */
          {
            uint8_t gm115_f32[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U] = {0};
            uint8_t gm115_bf16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U] = {0};
            CUdeviceptr d_gc_1k = (CUdeviceptr)0, d_gc_rn = (CUdeviceptr)0, d_gc_rn16 = (CUdeviceptr)0;
            CUdeviceptr d_ga = (CUdeviceptr)0, d_gb = (CUdeviceptr)0;
            CUmodule m115_gf32 = (CUmodule)0, m115_gbf16 = (CUmodule)0;
            CUfunction f115_gf32 = (CUfunction)0, f115_gbf16 = (CUfunction)0;
            mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)gm115_f32,
                                             MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                             MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
                                             MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                             sizeof(gm115_f32));
            mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)gm115_bf16,
                                             MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                             MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1,
                                             MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                             sizeof(gm115_bf16));
            MF_TEST_REQUIRE(
                cuMemAlloc_v2(&d_gc_1k, (size_t)(1024U * 1024U * 4U)) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_gc_rn, (size_t)(3136U * 256U * 4U)) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_gc_rn16, (size_t)(3136U * 256U * 2U)) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_ga, (size_t)(3136U * 16U * 4U)) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_gb, (size_t)(16U * 1024U * 4U)) == CUDA_SUCCESS &&
                    cuModuleLoadData(&m115_gf32, gm115_f32) == CUDA_SUCCESS &&
                    cuModuleLoadData(&m115_gbf16, gm115_bf16) == CUDA_SUCCESS &&
                    cuModuleGetFunction(&f115_gf32, m115_gf32, "metaflux_cublas_sgemm_f32") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&f115_gbf16, m115_gbf16, "metaflux_cublas_hgemm_bf16") == CUDA_SUCCESS,
                345);
            uint32_t gd[11] = {1024U * 1024U, 0U, 0U, 1024U, 1024U, 16U, 1024U, 16U, 1024U,
                               UINT32_C(0x3f800000), UINT32_C(0)};
            void* gp[14] = {0};
            gp[0] = &d_gc_1k; gp[1] = &d_ga; gp[2] = &d_gb;
            for (uint32_t di = 0U; di < 11U; ++di) gp[3U + di] = &gd[di];
            /* 1024x1024: wg128=64 >= 48 && M%128==0 -> stays on 128x128 (grid_x=64, entry_count=14). */
            MF_TEST_REQUIRE(
                cuLaunchKernel(f115_gf32, UINT32_C(128), UINT32_C(128), UINT32_C(1), UINT32_C(8),
                               UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    hdr.entry_count == UINT32_C(14) &&
                    hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(64) &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                346);
            /* 3136x256 (ResNet-50 3x3 Conv2d: 49*64 x 2*128, wg128=50 <= 72, M%128!=0, M%64==0)
               -> dual-tile 64x128 (grid_x=98, entry_count=16, DISCARD_V1=1) for both FP32 & BF16;
               beta != 0 -> stays on 128x128 (grid_x=50, entry_count=14, DISCARD_V1=0). */
            gd[0] = 3136U * 256U; gd[3] = 3136U; gd[4] = 256U; gd[6] = 3136U; gd[8] = 3136U;
            gp[0] = &d_gc_rn;
            MF_TEST_REQUIRE(
                cuLaunchKernel(f115_gf32, UINT32_C(392), UINT32_C(32), UINT32_C(1), UINT32_C(8),
                               UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    hdr.entry_count == UINT32_C(16) &&
                    hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(98) &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                347);
            gp[0] = &d_gc_rn16;
            MF_TEST_REQUIRE(
                cuLaunchKernel(f115_gbf16, UINT32_C(392), UINT32_C(32), UINT32_C(1), UINT32_C(8),
                               UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    hdr.entry_count == UINT32_C(16) &&
                    hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(98) &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                348);
            gd[10] = UINT32_C(0x3f800000); /* beta = 1.0f */
            gp[0] = &d_gc_rn;
            MF_TEST_REQUIRE(
                cuLaunchKernel(f115_gf32, UINT32_C(392), UINT32_C(32), UINT32_C(1), UINT32_C(8),
                               UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp,
                               (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    hdr.entry_count == UINT32_C(14) &&
                    hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(50) &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
                349);
            MF_TEST_REQUIRE(
                cuModuleUnload(m115_gbf16) == CUDA_SUCCESS &&
                    cuModuleUnload(m115_gf32) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_gb) == CUDA_SUCCESS && cuMemFree_v2(d_ga) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_gc_rn16) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_gc_rn) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_gc_1k) == CUDA_SUCCESS,
                350);
          }

          /* 2. im2col vec8 (16b W%8==0), vec4 (f32 W%4==0, padH=0), scalar fallback (W%4!=0 / unaligned)
                + col2im_batched DISCARD_V1 gating. */
          {
            CUfunction k_ic_bf16 = (CUfunction)0, k_ic_f32 = (CUfunction)0, k_c2i_b = (CUfunction)0;
            CUdeviceptr d_im16 = (CUdeviceptr)0, d_col16 = (CUdeviceptr)0;
            CUdeviceptr d_im32 = (CUdeviceptr)0, d_col32 = (CUdeviceptr)0, d_im32_big = (CUdeviceptr)0;
            /* C=2, H=8, W=16 -> im16=2*8*16*2=512B, col16=2*9*8*16*2=4608B. */
            /* C=2, H=6, W=12, padH=0 -> oH=4, oW=12 -> im32=2*6*12*4=576B, col32=2*9*4*12*4=3456B. */
            MF_TEST_REQUIRE(
                cuModuleGetFunction(&k_ic_bf16, b112_mod,
                                   "_ZN2at6native13im2col_kernelIN3c108BFloat16EEEvlPKT_llllllllllPS3_") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_ic_f32, b112_mod,
                                       "_ZN2at6native13im2col_kernelIfEEvlPKT_llllllllllPS2_") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_c2i_b, b112_mod,
                                       "_ZN2at6native21col2im_batched_kernelIffEEvlPKT_llllllllllllllPS2_l") == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_im16, (size_t)512) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_col16, (size_t)4608) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_im32, (size_t)576) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_col32, (size_t)3456) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_im32_big, (size_t)4096) == CUDA_SUCCESS,
                351);
            int64_t n_sl = 2 * 8 * 16, ih = 8, iw = 16, kh = 3, kw = 3, ph = 1, pw = 1;
            int64_t sh = 1, sw = 1, dh = 1, dw = 1, oh = 8, ow = 16;
            uint64_t src_u = (uint64_t)d_im16, dst_u = (uint64_t)d_col16;
            void* p_ic[15] = {&n_sl, &src_u, &ih, &iw, &kh, &kw, &ph, &pw,
                              &sh, &sw, &dh, &dw, &oh, &ow, &dst_u};
            /* BF16 vec8: vec_shift=3 in arg3 bits[4:3], arg2=2*8*(16>>3)=32, arg15=0, DISCARD_V1=1. */
            MF_TEST_REQUIRE(
                cuLaunchKernel(k_ic_bf16, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                               UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                               p_ic, (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[2].value == UINT64_C(32) &&
                    entries[3].value == (UINT64_C(1) | (UINT64_C(3) << 3U)) &&
                    entries[15].value == UINT64_C(0) &&
                    hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1) &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                352);
            /* FP32 vec4 with padH=0 (oH=4, W=12 -> vec_shift=2, arg2=2*4*3=24, DISCARD_V1=1). */
            n_sl = 2 * 4 * 12; ih = 6; iw = 12; ph = 0; pw = 1; oh = 4; ow = 12;
            src_u = (uint64_t)d_im32; dst_u = (uint64_t)d_col32;
            MF_TEST_REQUIRE(
                cuLaunchKernel(k_ic_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                               UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                               p_ic, (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[2].value == UINT64_C(24) &&
                    entries[3].value == (UINT64_C(0) | (UINT64_C(2) << 3U)) &&
                    entries[15].value == UINT64_C(0) &&
                    (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                353);
            /* Unaligned src_off (+4B) -> scalar fallback vec_shift=0, arg2=96. */
            src_u = (uint64_t)(d_im32_big + UINT64_C(4));
            MF_TEST_REQUIRE(
                cuLaunchKernel(k_ic_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                               UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                               p_ic, (void**)0) == CUDA_SUCCESS &&
                    mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                    entries[2].value == UINT64_C(96) &&
                    entries[3].value == UINT64_C(0),
                354);
            /* col2im_batched: im_bstride == im_elems_one -> DISCARD_V1=1; im_bstride > im_elems_one -> 0. */
            {
              CUdeviceptr d_c2i_dst = (CUdeviceptr)0, d_c2i_src = (CUdeviceptr)0;
              int64_t cn_sl = 2 * 4 * 4, col_bs = 2 * 9 * 4 * 4, nb = 2, im_bs = 2 * 4 * 4;
              int64_t ch = 4, cw = 4, coh = 4, cow = 4, cph = 1, cpw = 1;
              MF_TEST_REQUIRE(
                  cuMemAlloc_v2(&d_c2i_dst, (size_t)(2 * 32 * 4)) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&d_c2i_src, (size_t)(2 * 288 * 4)) == CUDA_SUCCESS,
                  355);
              uint64_t cs_u = (uint64_t)d_c2i_src, cd_u = (uint64_t)d_c2i_dst;
              void* p_c2i[18] = {&cn_sl, &cs_u, &col_bs, &nb, &ch, &cw, &kh, &kw, &cph, &cpw,
                                 &sh, &sw, &dh, &dw, &coh, &cow, &cd_u, &im_bs};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_c2i_b, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_c2i, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                  356);
              im_bs = 40; /* padded batch stride -> DISCARD_V1 MUST be 0! */
              cd_u = (uint64_t)d_im32_big;
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_c2i_b, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_c2i, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
                  357);
              MF_TEST_REQUIRE(
                  cuMemFree_v2(d_c2i_src) == CUDA_SUCCESS && cuMemFree_v2(d_c2i_dst) == CUDA_SUCCESS &&
                      cuMemFree_v2(d_im32_big) == CUDA_SUCCESS && cuMemFree_v2(d_col32) == CUDA_SUCCESS &&
                      cuMemFree_v2(d_im32) == CUDA_SUCCESS && cuMemFree_v2(d_col16) == CUDA_SUCCESS &&
                      cuMemFree_v2(d_im16) == CUDA_SUCCESS,
                  358);
            }
          }

          /* 3. Updated Grids: LayerNorm/RMSNorm (1 WG/row), Softmax/Bwd (cols<=256 bit 30 vs 1 WG/row),
                cunn_SoftMaxForward{,Reg} & cunn_SoftMaxBackward{,Reg} (param swap!),
                general-norm-bwd dX (1 WG/row + dummy repoint) & 2-subphase O(M*N) dgamma/dbeta. */
          {
            CUfunction k_ln_f32 = (CUfunction)0, k_rms_bf16 = (CUfunction)0;
            CUfunction k_sm_fwd = (CUfunction)0, k_sm_bwd = (CUfunction)0;
            CUfunction k_csm_freg = (CUfunction)0, k_csm_fwd = (CUfunction)0;
            CUfunction k_csm_breg = (CUfunction)0, k_csm_bwd = (CUfunction)0;
            CUfunction k_nb_dx = (CUfunction)0, k_nb_gb_f32 = (CUfunction)0, k_nb_gb_bf16_rms = (CUfunction)0;
            CUdeviceptr d_y = (CUdeviceptr)0, d_x = (CUdeviceptr)0, d_dy = (CUdeviceptr)0;
            CUdeviceptr d_g = (CUdeviceptr)0, d_b = (CUdeviceptr)0;
            CUdeviceptr d_big_y = (CUdeviceptr)0, d_big_x = (CUdeviceptr)0, d_big_dy = (CUdeviceptr)0;
            MF_TEST_REQUIRE(
                cuModuleGetFunction(&k_ln_f32, b112_mod,
                                   "_ZN2at6native28vectorized_layer_norm_kernelILi4EfffEEviT0_PKT_S4_S4_PT1_S6_PS3_") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_rms_bf16, b112_mod,
                                       "_ZN2at6native28vectorized_layer_norm_kernelILi4EN3c108BFloat16EfLb1EEEviT0_PKT_S5_S5_PT1_S7_PS4_") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_sm_fwd, b112_mod,
                                       "_ZN2at6native20softmax_warp_forwardIfffLi10ELb0ELb0EEEvPT1_PKT_iiiPKbi") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_sm_bwd, b112_mod,
                                       "_ZN2at6native21softmax_warp_backwardIfffLi10ELb1ELb0EEEvPT1_PKT_S5_iii") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_csm_freg, b112_mod,
                                       "_ZN2at6native43_GLOBAL__N__b6de9c8c_10_SoftMax_cu_9f978f6322cunn_SoftMaxForwardRegIN3c104HalfEfS4_NS1_22SoftMaxForwardEpilogueElLi4EEEvPT1_PKT_T3_") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_csm_fwd, b112_mod,
                                       "_ZN2at6native43_GLOBAL__N__b6de9c8c_10_SoftMax_cu_9f978f6319cunn_SoftMaxForwardILi4EfffNS1_25LogSoftMaxForwardEpilogueEEEvPT2_PKT0_i") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_csm_breg, b112_mod,
                                       "_ZN2at6native43_GLOBAL__N__b6de9c8c_10_SoftMax_cu_9f978f6323cunn_SoftMaxBackwardRegIN3c108BFloat16EfS4_NS1_26LogSoftMaxBackwardEpilogueElLi4EEEvPT_PKT1_SB_T3_") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_csm_bwd, b112_mod,
                                       "_ZN2at6native43_GLOBAL__N__b6de9c8c_10_SoftMax_cu_9f978f6320cunn_SoftMaxBackwardILi4EfffNS1_23SoftMaxBackwardEpilogueEEEvPT0_PKT2_S9_i") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_nb_dx, b112_mod,
                                       "_ZN2at6native38layer_norm_grad_input_kernel_vectorizedIffLi4ELb0EEEvPKT_S4_PKT0_S7_S4_PS2_i") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_nb_gb_f32, b112_mod,
                                       "_ZN2at6native34GammaBetaBackwardCUDAKernelTemplateIffLb0EEEvllPKT_S4_PKT0_S7_PS2_S8_") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_nb_gb_bf16_rms, b112_mod,
                                       "_ZN2at6native34GammaBetaBackwardCUDAKernelTemplateIN3c108BFloat16EfLb1EEEvllPKT_S6_PKT0_S9_PS4_SA_") == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_y, (size_t)(16U * 64U * 4U)) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_x, (size_t)(16U * 64U * 4U)) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_dy, (size_t)(16U * 64U * 4U)) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_g, (size_t)(64U * 4U)) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_b, (size_t)(64U * 4U)) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_big_y, (size_t)(4U * 32000U * 4U)) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_big_x, (size_t)(4U * 32000U * 4U)) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_big_dy, (size_t)(4U * 32000U * 4U)) == CUDA_SUCCESS,
                359);
            /* LayerNorm f32 & RMSNorm bf16: M=16, N=64 -> grid_x == 16 (1 WG/row) + DISCARD_V1! */
            {
              uint32_t ln_n64 = 64U;
              float eps = 1e-5f;
              uint64_t null_p = 0;
              void* p_ln[8] = {&ln_n64, &eps, &d_x, &d_g, &d_b, &null_p, &null_p, &d_y};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_ln_f32, UINT32_C(16), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_ln, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                  360);
              CUdeviceptr d_y16 = (CUdeviceptr)0, d_x16 = (CUdeviceptr)0, d_g16 = (CUdeviceptr)0;
              MF_TEST_REQUIRE(
                  cuMemAlloc_v2(&d_y16, (size_t)(16U * 64U * 2U)) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&d_x16, (size_t)(16U * 64U * 2U)) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&d_g16, (size_t)(64U * 2U)) == CUDA_SUCCESS,
                  361);
              void* p_rms[8] = {&ln_n64, &eps, &d_x16, &d_g16, &null_p, &null_p, &null_p, &d_y16};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_rms_bf16, UINT32_C(16), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_rms, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                      cuMemFree_v2(d_g16) == CUDA_SUCCESS &&
                      cuMemFree_v2(d_x16) == CUDA_SUCCESS &&
                      cuMemFree_v2(d_y16) == CUDA_SUCCESS,
                  362);
            }
            /* softmax_warp_forward & backward: cols=128 (<=256 -> bit 30, grid_x=(8+3)/4=2) vs cols=512 (>256 -> bit 30=0, grid_x=8). */
            {
              int32_t sr = 8, sc = 128, ss = 128, cs = -1;
              uint64_t mp = 0; uint8_t ut = 0;
              void* p_sf[8] = {&d_y, &d_x, &sr, &sc, &ss, &mp, &cs, &ut};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_sm_fwd, UINT32_C(2), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_sf, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[2].value == (UINT64_C(8) | UINT64_C(0x40000000)) &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                  363);
              sc = 512; ss = 512;
              p_sf[0] = &d_big_y; p_sf[1] = &d_big_x;
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_sm_fwd, UINT32_C(8), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_sf, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[2].value == UINT64_C(8) &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8),
                  364);
              sc = 128; ss = 128;
              void* p_sb[6] = {&d_x, &d_dy, &d_y, &sr, &ss, &sc};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_sm_bwd, UINT32_C(2), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_sb, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[3].value == (UINT64_C(8) | UINT64_C(0xc0000000)) &&
                      entries[5].value == UINT64_C(1) &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2),
                  365);
              sc = 512; ss = 512;
              p_sb[0] = &d_big_x; p_sb[1] = &d_big_dy; p_sb[2] = &d_big_y;
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_sm_bwd, UINT32_C(8), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_sb, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[3].value == (UINT64_C(8) | UINT64_C(0x80000000)) &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8),
                  366);
            }
            /* cunn_SoftMaxForwardReg (f16, i64 dim=4096) & cunn_SoftMaxForward (f32, i32 dim=32000, log)
               + cunn_SoftMaxBackward{,Reg} verifying exact (gradInput, output, gradOutput) -> (dx, dy, y) swap! */
            {
              int64_t dim4k = 4096;
              int32_t dim32k = 32000;
              void* p_cfreg[3] = {&d_big_y, &d_big_x, &dim4k};
              void* p_cfwd[3] = {&d_big_y, &d_big_x, &dim32k};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_csm_freg, UINT32_C(4), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_cfreg, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[2].value == UINT64_C(4) && entries[3].value == UINT64_C(4096) &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(4),
                  367);
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_csm_fwd, UINT32_C(4), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_cfwd, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[2].value == (UINT64_C(4) | UINT64_C(0x80000000)) &&
                      entries[3].value == UINT64_C(32000) &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(4) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                  368);
              /* PyTorch cunn_SoftMaxBackward(gradInput=d_big_x, output=d_big_y, gradOutput=d_big_dy, dim).
                 Verify entries[1] is d_big_dy and entries[2] is d_big_y (swapped vs warp_bwd)! */
              void* p_cbreg[4] = {&d_big_x, &d_big_y, &d_big_dy, &dim4k};
              void* p_cbwd[4] = {&d_big_x, &d_big_y, &d_big_dy, &dim32k};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_csm_breg, UINT32_C(4), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_cbreg, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[3].value == (UINT64_C(4) | UINT64_C(0x80000000)) &&
                      entries[4].value == UINT64_C(4096) && entries[5].value == UINT64_C(1) &&
                      entries[1].object_id != entries[2].object_id &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(4),
                  369);
              uint64_t saved_dy_id = entries[1].object_id;
              uint64_t saved_y_id = entries[2].object_id;
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_csm_bwd, UINT32_C(4), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_cbwd, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[1].object_id == saved_dy_id && entries[2].object_id == saved_y_id &&
                      entries[3].value == UINT64_C(4) && entries[4].value == UINT64_C(32000) &&
                      entries[5].value == UINT64_C(0) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                  370);
            }
            /* general-norm-bwd: dX (1 WG/row, write_mask=3) & 2-subphase dgamma/dbeta (f32 LN + bf16 RMS). */
            {
              int32_t nb_n64 = 64;
              uint64_t null_p = 0;
              void* p_dx[7] = {&d_dy, &d_x, &null_p, &null_p, &d_g, &d_y, &nb_n64};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_nb_dx, UINT32_C(16), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_dx, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16) &&
                      entries[9].value == UINT64_C(0) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      (entries[1].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                      entries[1].object_id == entries[0].object_id,
                  371);
              int64_t m16 = 16, n64_64 = 64;
              void* p_gb[8] = {&m16, &n64_64, &d_dy, &d_x, &null_p, &null_p, &d_g, &d_b};
              uint32_t reg_b =
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_nb_gb_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_gb, (void**)0) == CUDA_SUCCESS &&
                      cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                      atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                              reg_b ==
                          UINT32_C(2) &&
                      mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      prev_entries[9].value == UINT64_C(4) &&
                      prev_hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16) &&
                      (prev_entries[0].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      (prev_entries[1].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      prev_entries[1].object_id == prev_entries[0].object_id &&
                      entries[9].value == UINT64_C(6) &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1) &&
                      entries[4].object_id == prev_entries[0].object_id &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                      (entries[1].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                  372);
              /* BF16 RMS dgamma (dbeta ignored -> write_mask=3, entries[1] aliases dgamma, never x_p; stats ALWAYS f32!). */
              CUdeviceptr d_g16 = (CUdeviceptr)0;
              MF_TEST_REQUIRE(cuMemAlloc_v2(&d_g16, (size_t)(64U * 2U)) == CUDA_SUCCESS, 373);
              p_gb[6] = &d_g16; p_gb[7] = &null_p;
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_nb_gb_bf16_rms, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_gb, (void**)0) == CUDA_SUCCESS &&
                      cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                      mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      prev_entries[9].value == UINT64_C(5) &&
                      prev_hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16) &&
                      entries[9].value == UINT64_C(7) &&
                      entries[4].object_id == prev_entries[0].object_id &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      (entries[1].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                      entries[1].object_id == entries[0].object_id &&
                      entries[1].object_id != entries[3].object_id &&
                      cuMemFree_v2(d_g16) == CUDA_SUCCESS,
                  374);
            }
            MF_TEST_REQUIRE(
                cuMemFree_v2(d_big_dy) == CUDA_SUCCESS && cuMemFree_v2(d_big_x) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_big_y) == CUDA_SUCCESS && cuMemFree_v2(d_b) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_g) == CUDA_SUCCESS && cuMemFree_v2(d_dy) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_x) == CUDA_SUCCESS && cuMemFree_v2(d_y) == CUDA_SUCCESS,
                375);
          }

          /* 4. DISCARD_V1 Allowlist Expansion + Strict-Contiguity + Dummy-Slot Repoints. */
          {
            MF_TEST_REQUIRE(
                cuMemAlloc_v2(&d_115_a, (size_t)256) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_115_b, (size_t)256) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_115_c, (size_t)256) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_115_d, (size_t)256) == CUDA_SUCCESS &&
                    cuMemAlloc_v2(&d_115_e, (size_t)256) == CUDA_SUCCESS,
                376);
            /* Direct DISCARD_V1: FillFunctor f32 (64*4=256B), scadd_i64 (32*8=256B), relu f32,
               compare (64*1=64B bool), arange (32*8=256B), strided-copy contig vs non-contig. */
            CUfunction k_fill = (CUfunction)0, k_sc64 = (CUfunction)0, k_relu = (CUfunction)0;
            CUfunction k_arng = (CUfunction)0, k_scpy = (CUfunction)0, k_pool_avg = (CUfunction)0;
            CUfunction k_bn_xf = (CUfunction)0, k_bn_col = (CUfunction)0, k_drop_f = (CUfunction)0;
            MF_TEST_REQUIRE(
                cuModuleGetFunction(&k_fill, b112_mod,
                                   "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIfEENS_6detail5ArrayIPcLi1EEEEEviT0_T1_") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_sc64, b112_mod,
                                       "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_22CUDAFunctorOnSelf_addIlEENS_6detail5ArrayIPcLi2EEEEEviT0_T1_") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_relu, b112_mod,
                                       "_ZN2at6native29vectorized_elementwise_kernelILi4EZN13TensorCompare19launch_clamp_scalarERNS_18TensorIteratorBaseEN3c106ScalarES6_EUlfE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_arng, b112_mod,
                                       "_ZN2at6native29elementwise_kernel_with_indexILi128ELi4EZNS0_17arange_cuda_outIlEEvT_S3_S3_EUllE_EEviT0_NS_6detail5ArrayIPcLi1EEE") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_scpy, b112_mod,
                                       "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastIZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEEUlfE_EEvS4_RKT_EUliE_EEviS7_") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_pool_avg, b112_mod,
                                       "_ZN2at6native25avg_pool2d_out_cuda_frameIffEEviPKT_lllllliiiiiiPT0_ibb") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_bn_xf, b112_mod,
                                       "_ZN2at6native32batch_norm_transform_input_kernelIfffLb1EiEEvNS_22GenericPackedTensorAccessorIKT_Lm3ENS_16DefaultPtrTraitsEiEENS3_IS4_Lm1ES6_iEES9_S9_S9_NS3_IS4_Lm3ES6_iEEf") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_bn_col, b112_mod,
                                       "_ZN2at6native36batch_norm_collect_statistics_kernelINS0_6InvStdEfffiEEvNS_22GenericPackedTensorAccessorIKT0_Lm3ENS_16DefaultPtrTraitsEiEENS3_IT1_Lm1ES7_iEESB_f") == CUDA_SUCCESS &&
                    cuModuleGetFunction(&k_drop_f, b112_mod,
                                       "_ZN2at6native23fused_dropout_kernel_vecIffjLi4EEEvNS_4cuda6detail10TensorInfoIT_T1_EENS4_IT0_S6_EENS4_IhS6_EES6_fNS_15PhiloxCudaStateE") == CUDA_SUCCESS,
                377);
            {
              uint32_t b115_n64 = 64U, n32 = 32U, fval = UINT32_C(0x3f800000);
              uint64_t add64[2] = {UINT64_C(1), UINT64_C(1)};
              uint32_t cl_fn[3] = {0U, 0U, 0U};
              uint64_t ar_fn[2] = {0U, 1U};
              void* d1[1] = {(void*)(uintptr_t)d_115_a};
              void* b115_d2[2] = {(void*)(uintptr_t)d_115_a, (void*)(uintptr_t)d_115_b};
              void* pf[3] = {&b115_n64, &fval, d1};
              void* ps[3] = {&n32, add64, b115_d2};
              void* pr[3] = {&b115_n64, cl_fn, b115_d2};
              void* pa[3] = {&n32, ar_fn, d1};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_fill, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 pf, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                      cuLaunchKernel(k_sc64, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                     UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                     ps, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                      cuLaunchKernel(k_relu, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                     UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                     pr, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                      cuLaunchKernel(k_arng, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                     UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                     pa, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                  378);
              /* strided-copy-u32: contiguous dst -> DISCARD_V1=1; non-contig dst -> DISCARD_V1=0. */
              uint8_t cl[640];
              (void)memset(cl, 0, sizeof(cl));
              int32_t d2_dims = 2; uint32_t sz0 = 8U, sz1 = 8U;
              uint32_t dst_st0 = 4U, src_st0 = 32U, dst_st1 = 32U, src_st1 = 4U;
              uint64_t cp2[2] = {(uint64_t)d_115_a, (uint64_t)d_115_b};
              (void)memcpy(cl + 0U, &d2_dims, 4U);
              (void)memcpy(cl + 4U, &sz0, 4U); (void)memcpy(cl + 16U, &sz1, 4U);
              (void)memcpy(cl + 304U, &dst_st0, 4U); (void)memcpy(cl + 308U, &src_st0, 4U);
              (void)memcpy(cl + 312U, &dst_st1, 4U); (void)memcpy(cl + 316U, &src_st1, 4U);
              (void)memcpy(cl + 504U, cp2, 16U);
              void* p_sc[2] = {&b115_n64, cl};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_scpy, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_sc, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                  379);
              /* Transposed dst (dst_st0=32, dst_st1=4) -> strict contiguity check rejects DISCARD_V1! */
              dst_st0 = 32U; dst_st1 = 4U;
              (void)memcpy(cl + 304U, &dst_st0, 4U); (void)memcpy(cl + 312U, &dst_st1, 4U);
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_scpy, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_sc, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
                  380);
              /* avg_pool2d (mode 2): dummy slot 1 repointed to src, READ-ONLY, slot 0 DISCARD_V1=1! */
              int32_t nt_p = 64, ow_p = 4, kh_p = 1, kw_p = 1, sh_p = 1, sw_p = 1, ph_p = 0, pw_p = 0, div_o = 0;
              int64_t c_p = 4, h_p = 4, w_p = 4, oh_p = 4;
              uint8_t cip = 1, udiv = 0;
              void* p_ap[17] = {&nt_p, &d_115_b, &c_p, &h_p, &w_p, &oh_p, &ow_p, &kh_p, &kw_p,
                                &sh_p, &sw_p, &ph_p, &pw_p, &d_115_a, &div_o, &cip, &udiv};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_pool_avg, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_ap, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      (entries[1].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                      entries[1].object_id == entries[0].object_id,
                  381);
              /* batchnorm transform_input (mode 1) & collect_statistics (mode 0):
                 static write_mask=0x0F (roles[0..3]=Write), unused write slots alias dst0, DISCARD_V1=0. */
              uint8_t pta3_in[32], pta3_out[32], pta1_s[16], pta1_v[16], pta1_0[16];
              (void)memset(pta3_in, 0, sizeof(pta3_in)); (void)memset(pta3_out, 0, sizeof(pta3_out));
              (void)memset(pta1_s, 0, sizeof(pta1_s)); (void)memset(pta1_v, 0, sizeof(pta1_v));
              (void)memset(pta1_0, 0, sizeof(pta1_0));
              int32_t bn_sz[3] = {2, 4, 8}, bn_st[3] = {32, 8, 1}, c4 = 4, s1 = 1;
              (void)memcpy(pta3_in, &d_115_b, 8U); (void)memcpy(pta3_in + 8U, bn_sz, 12U);
              (void)memcpy(pta3_in + 20U, bn_st, 12U);
              (void)memcpy(pta3_out, &d_115_a, 8U); (void)memcpy(pta3_out + 8U, bn_sz, 12U);
              (void)memcpy(pta3_out + 20U, bn_st, 12U);
              (void)memcpy(pta1_s, &d_115_c, 8U); (void)memcpy(pta1_s + 8U, &c4, 4U); (void)memcpy(pta1_s + 12U, &s1, 4U);
              (void)memcpy(pta1_v, &d_115_d, 8U); (void)memcpy(pta1_v + 8U, &c4, 4U); (void)memcpy(pta1_v + 12U, &s1, 4U);
              float bn_eps = 1e-5f, bn_mom = 0.1f;
              void* p_bn1[7] = {pta3_in, pta3_out, pta1_s, pta1_v, pta1_0, pta1_0, &bn_eps};
              void* p_bn0[5] = {pta3_in, &bn_eps, &bn_mom, pta1_s, pta1_v};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_bn_xf, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_bn1, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      (entries[1].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      (entries[2].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      (entries[3].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                      entries[1].object_id == entries[0].object_id &&
                      entries[2].object_id == entries[0].object_id &&
                      entries[3].object_id == entries[0].object_id &&
                      cuLaunchKernel(k_bn_col, UINT32_C(4), UINT32_C(1), UINT32_C(1),
                                     UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                     p_bn0, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                      (entries[1].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
                  382);
              /* dropout_fwd (general-rng mode 3): slot 3 repointed to src, DISCARD_V1 on BOTH dst & mask! */
              CUdeviceptr d_mask64 = (CUdeviceptr)0;
              MF_TEST_REQUIRE(cuMemAlloc_v2(&d_mask64, (size_t)64) == CUDA_SUCCESS, 383);
              uint8_t ti_s[216], ti_d[216], ti_m[216], phx[24];
              (void)memset(ti_s, 0, sizeof(ti_s)); (void)memset(ti_d, 0, sizeof(ti_d));
              (void)memset(ti_m, 0, sizeof(ti_m)); (void)memset(phx, 0, sizeof(phx));
              int32_t dm1 = 1; uint32_t st1 = 1U; float pkeep = 0.5f;
              (void)memcpy(ti_s, &d_115_b, 8U); (void)memcpy(ti_s + 8U, &b115_n64, 4U);
              (void)memcpy(ti_s + 108U, &st1, 4U); (void)memcpy(ti_s + 208U, &dm1, 4U);
              (void)memcpy(ti_d, &d_115_a, 8U); (void)memcpy(ti_d + 8U, &b115_n64, 4U);
              (void)memcpy(ti_d + 108U, &st1, 4U); (void)memcpy(ti_d + 208U, &dm1, 4U);
              (void)memcpy(ti_m, &d_mask64, 8U); (void)memcpy(ti_m + 8U, &b115_n64, 4U);
              (void)memcpy(ti_m + 108U, &st1, 4U); (void)memcpy(ti_m + 208U, &dm1, 4U);
              void* p_df[6] = {ti_s, ti_d, ti_m, &b115_n64, &pkeep, phx};
              MF_TEST_REQUIRE(
                  cuLaunchKernel(k_drop_f, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                 UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                 p_df, (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                      (entries[1].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                      entries[3].object_id == entries[2].object_id &&
                      cuMemFree_v2(d_mask64) == CUDA_SUCCESS,
                  384);
            }

            /* 5. 25+ Zero-New-Kernel PyTorch 2.11 Ops:
               - bwd-elem modes 12, 63..83 + widened lerp_scalar/addcmul/addcdiv + BinaryOpListFunctor minimumIfE
               - mask-cond-u8 modes 9 (logical_* / bitwise_*) & 10 (nan_to_num)
               - general-index mode 7 (cumprod bit 12) & mode 9 (searchsorted / bucketize) */
            {
              const struct {
                const char* name;
                uint32_t expected_mode;
                uint32_t n_ptrs;
                int has_scalar_at4;
              } bwd_cases[] = {
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZN19maximum_kernel_cudaERNS_18TensorIteratorBaseEEUlffE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_", 12U, 3U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZN19minimum_kernel_cudaERNS_18TensorIteratorBaseEEUlffE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_", 63U, 3U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZN16fmax_kernel_cudaERNS_18TensorIteratorBaseEEUlffE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_", 64U, 3U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZN16fmin_kernel_cudaERNS_18TensorIteratorBaseEEUlffE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_", 65U, 3U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZN18lerp_tensor_kernelERNS_18TensorIteratorBaseEEUlfffE_NS_6detail5ArrayIPcLi4EEEEEviT0_T1_", 66U, 4U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZN16fmod_kernel_cudaERNS_18TensorIteratorBaseEEUlffE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_", 67U, 3U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZN21remainder_kernel_cudaERNS_18TensorIteratorBaseEEUlffE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_", 68U, 3U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZN17hypot_kernel_cudaERNS_18TensorIteratorBaseEEUlffE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_", 69U, 3U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZN20copysign_kernel_cudaERNS_18TensorIteratorBaseEEUlffE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_", 70U, 3U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_15tan_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlfE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_", 71U, 2U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_16sinh_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlfE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_", 72U, 2U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_16cosh_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlfE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_", 73U, 2U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_17asinh_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlfE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_", 74U, 2U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_17acosh_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlfE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_", 75U, 2U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_17atanh_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlfE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_", 76U, 2U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_17log10_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlfE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_", 77U, 2U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_16frac_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlfE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_", 78U, 2U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BUnaryFunctorIfffZZNS0_16fmod_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlffE_EENS_6detail5ArrayIPcLi2EEEEEviT0_T1_", 79U, 2U, 1},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BUnaryFunctorIfffZZNS0_21remainder_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlffE_EENS_6detail5ArrayIPcLi2EEEEEviT0_T1_", 80U, 2U, 1},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_12prelu_kernelERNS_18TensorIteratorBaseEENKUlvE_clEvEUlffE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_", 81U, 3U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_18lerp_scalar_kernelERNS_18TensorIteratorBaseERKN3c106ScalarEENKUlvE_clEvEUlNS5_4HalfES9_E_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_", 2U, 3U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_19addcmul_cuda_kernelERNS_18TensorIteratorBaseERKN3c106ScalarEENKUlvE_clEvEUlNS5_4HalfES9_S9_E_NS_6detail5ArrayIPcLi4EEEEEviT0_T1_", 3U, 4U, 0},
                  {"_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_19addcdiv_cuda_kernelERNS_18TensorIteratorBaseERKN3c106ScalarEENKUlvE_clEvEUlNS5_8BFloat16ES9_S9_E_NS_6detail5ArrayIPcLi4EEEEEviT0_T1_", 4U, 4U, 0},
              };
              uint32_t b115_be_n64 = 64U;
              uint32_t fn8[2] = {UINT32_C(0x40000000), UINT32_C(0x40400000)}; /* 2.0f @0, 3.0f @4 */
              void* d4[4] = {(void*)(uintptr_t)d_115_a, (void*)(uintptr_t)d_115_b,
                             (void*)(uintptr_t)d_115_c, (void*)(uintptr_t)d_115_d};
              void* pb[3] = {&b115_be_n64, fn8, d4};
              for (size_t ci = 0U; ci < sizeof(bwd_cases) / sizeof(bwd_cases[0]); ++ci) {
                CUfunction kb = (CUfunction)0;
                MF_TEST_REQUIRE(
                    cuModuleGetFunction(&kb, b112_mod, bwd_cases[ci].name) == CUDA_SUCCESS &&
                        cuLaunchKernel(kb, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0),
                                       (CUstream)0, pb, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value ==
                            ((uint64_t)bwd_cases[ci].expected_mode |
                             ((bwd_cases[ci].expected_mode == 2U ||
                               bwd_cases[ci].expected_mode == 3U ||
                               bwd_cases[ci].expected_mode == 4U)
                                  ? UINT64_C(0x02000000)
                                  : ((bwd_cases[ci].expected_mode == 12U ||
                                      bwd_cases[ci].expected_mode == 63U)
                                         ? UINT64_C(0x01000000)
                                         : UINT64_C(0)))) &&
                        (!bwd_cases[ci].has_scalar_at4 ||
                         entries[6].value == UINT64_C(0x40400000)),
                    385);
              }
              /* prelu_backward_kernel (2-subphase: mode 82 dx + mode 83 dw_coll, contiguous +
                 OffsetCalculator<3> element-stride broadcast materialization). */
              {
                CUfunction k_prb = (CUfunction)0;
                void* d5[5] = {(void*)(uintptr_t)d_115_a, (void*)(uintptr_t)d_115_b,
                               (void*)(uintptr_t)d_115_c, (void*)(uintptr_t)d_115_d,
                               (void*)(uintptr_t)d_115_e};
                void* p_prb[3] = {&b115_be_n64, fn8, d5};
                MF_TEST_REQUIRE(
                    cuModuleGetFunction(&k_prb, b112_mod,
                                       "_ZN2at6native45unrolled_elementwise_kernel_for_multi_outputsILi4EZZNS0_21prelu_backward_kernelERNS_18TensorIteratorBaseEENKUlvE_clEvEUlfffE_NS_6detail5ArrayIPcLi5EEENS0_23TrivialOffsetCalculatorILi5EjEEEEviT0_T1_T2_") == CUDA_SUCCESS &&
                        cuLaunchKernel(k_prb, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0),
                                       (CUstream)0, p_prb, (void**)0) == CUDA_SUCCESS &&
                        cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                        mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        prev_entries[5].value == UINT64_C(82) &&
                        entries[5].value == UINT64_C(83) &&
                        prev_entries[1].object_id == entries[1].object_id &&
                        prev_entries[2].object_id == entries[2].object_id &&
                        prev_entries[0].object_id != entries[0].object_id &&
                        prev_entries[1].object_id != prev_entries[2].object_id &&
                        prev_entries[2].object_id != prev_entries[3].object_id,
                    386);
                CUfunction k_prb_bc = (CUfunction)0;
                uint8_t ic_buf[640];
                (void)memset(ic_buf, 0, sizeof(ic_buf));
                const int32_t ic_dims = 1;
                const uint32_t ic_sz0 = b115_be_n64;
                const uint32_t ic_st0[3] = {1U, 0U, 0U}; /* x contiguous, w & dy 0-stride broadcast */
                (void)memcpy(ic_buf, &ic_dims, sizeof(ic_dims));
                (void)memcpy(ic_buf + 4U, &ic_sz0, sizeof(ic_sz0));
                (void)memcpy(ic_buf + 304U, ic_st0, sizeof(ic_st0));
                uint8_t oc_buf[640];
                (void)memset(oc_buf, 0, sizeof(oc_buf));
                void* p_prb_bc[5] = {&b115_be_n64, fn8, d5, ic_buf, oc_buf};
                MF_TEST_REQUIRE(
                    cuModuleGetFunction(&k_prb_bc, b112_mod,
                                       "_ZN2at6native57_GLOBAL__N__54d86290_24_ActivationPreluKernel_cu_bc9ca66845unrolled_elementwise_kernel_for_multi_outputsILi2EZZZNS0_21prelu_backward_kernelERNS_14TensorIteratorEENKUlvE_clEvENKUlvE0_clEvEUlfffE_St5arrayIPcLm5EE16OffsetCalculatorILi3EjLb0EESB_ILi2EjLb0EEEEviT0_T1_T2_T3_") == CUDA_SUCCESS &&
                        cuLaunchKernel(k_prb_bc, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0),
                                       (CUstream)0, p_prb_bc, (void**)0) == CUDA_SUCCESS &&
                        cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                        mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        prev_entries[5].value == UINT64_C(82) &&
                        entries[5].value == UINT64_C(83),
                    386);
              }
              /* BinaryOpListFunctorIf St7minimumIfE -> mode 63. */
              {
                CUfunction k_mt_min = (CUfunction)0;
                uint8_t meta_min[4096];
                (void)memset(meta_min, 0, sizeof(meta_min));
                uint64_t p_t[3] = {(uint64_t)d_115_b, (uint64_t)d_115_c, (uint64_t)d_115_a};
                int64_t sz_mt = 64;
                int32_t c0_mt = 0;
                uint32_t d_off = 0U;
                (void)memcpy(meta_min + 0U * 48U * 8U, &p_t[0], 8U);
                (void)memcpy(meta_min + 1U * 48U * 8U, &p_t[1], 8U);
                (void)memcpy(meta_min + 2U * 48U * 8U, &p_t[2], 8U);
                (void)memcpy(meta_min + 3U * 48U * 8U, &sz_mt, 8U);
                meta_min[4U * 48U * 8U] = UINT8_C(0);
                (void)memcpy(meta_min + 4U * 48U * 8U + 320U, &c0_mt, 4U);
                void* p_mm[2] = {meta_min, &d_off};
                MF_TEST_REQUIRE(
                    cuModuleGetFunction(&k_mt_min, b112_mod,
                                       "_ZN2at6native25multi_tensor_apply_kernelINS0_18TensorListMetadataILi3EEENS0_21BinaryOpListFunctorIfLi3ESt7minimumIfEEEEEviT_T0_") == CUDA_SUCCESS &&
                        cuLaunchKernel(k_mt_min, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(512), UINT32_C(1), UINT32_C(1), UINT32_C(0),
                                       (CUstream)0, p_mm, (void**)0) == CUDA_SUCCESS &&
                        cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(63) | UINT64_C(0x01000000)) &&
                        (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                    387);
              }
              /* general-mask-cond-u8 mode 9: logical_{and,or,xor,not} + bitwise_{and,or,xor,not}
                 (incl. bool_not=1, i64 BUnaryFunctor scalar, 2D broadcast!). */
              {
                CUfunction k_land = (CUfunction)0, k_lor = (CUfunction)0, k_lxor = (CUfunction)0, k_lnot = (CUfunction)0;
                CUfunction k_bwand = (CUfunction)0, k_bwand_sc64 = (CUfunction)0, k_bwor = (CUfunction)0;
                CUfunction k_bwxor = (CUfunction)0, k_bwnot_i32 = (CUfunction)0, k_bwnot_bool = (CUfunction)0;
                CUfunction k_lnot_strided = (CUfunction)0;
                MF_TEST_REQUIRE(
                    cuModuleGetFunction(&k_land, b112_mod,
                                       "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_23logical_and_kernel_cudaERNS_18TensorIteratorEEUlbbE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_lor, b112_mod,
                                           "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_22logical_or_kernel_cudaERNS_18TensorIteratorEEUlbbE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_lxor, b112_mod,
                                           "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_23logical_xor_kernel_cudaERNS_18TensorIteratorEEUlbbE_NS_6detail5ArrayIPcLi3EEEEEviT0_T1_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_lnot, b112_mod,
                                           "_ZN2at6native27unrolled_elementwise_kernelIZNS0_23logical_not_kernel_cudaERNS_18TensorIteratorBaseEEUlbE_NS_6detail5ArrayIPcLi2EEENS0_23TrivialOffsetCalculatorILi2EjEENS0_15LoadWithoutCastENS0_16StoreWithoutCastEEEviT0_T1_T2_T3_T4_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_lnot_strided, b112_mod,
                                           "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastIZNS0_23logical_not_kernel_cudaERNS_18TensorIteratorBaseEEUlbE_EEvS4_RKT_EUliE_EEviS7_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_bwand, b112_mod,
                                           "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BinaryFunctorIiiiNS0_17BitwiseAndFunctorIiEEEENS_6detail5ArrayIPcLi3EEEEEviT0_T1_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_bwand_sc64, b112_mod,
                                           "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BUnaryFunctorIlllNS0_17BitwiseAndFunctorIlEEEENS_6detail5ArrayIPcLi2EEEEEviT0_T1_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_bwor, b112_mod,
                                           "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BinaryFunctorIsssNS0_16BitwiseOrFunctorIsEEEENS_6detail5ArrayIPcLi3EEEEEviT0_T1_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_bwxor, b112_mod,
                                           "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BinaryFunctorIhhhNS0_17BitwiseXorFunctorIhEEEENS_6detail5ArrayIPcLi3EEEEEviT0_T1_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_bwnot_i32, b112_mod,
                                           "_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_23bitwise_not_kernel_cudaERNS_18TensorIteratorBaseEEUliE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_bwnot_bool, b112_mod,
                                           "_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_23bitwise_not_kernel_cudaERNS_18TensorIteratorBaseEEUlbE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_") == CUDA_SUCCESS,
                    388);
                uint32_t n256 = 256U, n128 = 128U, n32 = 32U;
                uint64_t sc64_fn[2] = {UINT64_C(0), UINT64_C(0x1122334455667788)};
                void* p_l256[3] = {&n256, fn8, d4};
                void* p_b128[3] = {&n128, fn8, d4};
                void* p_b64[3] = {&b115_be_n64, fn8, d4};
                void* p_s32[3] = {&n32, sc64_fn, d4};
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_land, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                   UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                   p_l256, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(9) | (UINT64_C(1) << 4U) | (UINT64_C(4) << 8U)) &&
                        (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                        cuLaunchKernel(k_lor, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                       p_l256, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(9) | (UINT64_C(1) << 4U) | (UINT64_C(5) << 8U)) &&
                        cuLaunchKernel(k_lxor, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                       p_l256, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(9) | (UINT64_C(1) << 4U) | (UINT64_C(6) << 8U)) &&
                        cuLaunchKernel(k_lnot, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                       p_l256, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(9) | (UINT64_C(1) << 4U) | (UINT64_C(7) << 8U)),
                    389);
                /* Strided logical_not (2D broadcast/transpose) -> mode 9, sub 7, dm=1. */
                {
                  uint8_t cl[640];
                  (void)memset(cl, 0, sizeof(cl));
                  int32_t d2_dims = 2; uint32_t sz0 = 16U, sz1 = 16U;
                  uint32_t st0[2] = {1U, 16U}, st1[2] = {16U, 1U};
                  uint64_t cp2[2] = {(uint64_t)d_115_a, (uint64_t)d_115_b};
                  (void)memcpy(cl + 0U, &d2_dims, 4U);
                  (void)memcpy(cl + 4U, &sz0, 4U); (void)memcpy(cl + 16U, &sz1, 4U);
                  (void)memcpy(cl + 304U, st0, 8U); (void)memcpy(cl + 312U, st1, 8U);
                  (void)memcpy(cl + 504U, cp2, 16U);
                  void* p_ls[2] = {&n256, cl};
                  MF_TEST_REQUIRE(
                      cuLaunchKernel(k_lnot_strided, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                     UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                     p_ls, (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          entries[5].value ==
                              (UINT64_C(9) | (UINT64_C(1) << 4U) | (UINT64_C(7) << 8U) |
                               (UINT64_C(1) << 16U)),
                      390);
                }
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_bwand, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                   UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                   p_b64, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(9) | (UINT64_C(4) << 4U) | (UINT64_C(0) << 8U)) &&
                        (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                        cuLaunchKernel(k_bwand_sc64, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                       p_s32, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value ==
                            (UINT64_C(9) | (UINT64_C(8) << 4U) | (UINT64_C(0) << 8U) | UINT64_C(0x1000)) &&
                        entries[13].value == UINT64_C(0x55667788) &&
                        entries[14].value == UINT64_C(0x11223344) &&
                        cuLaunchKernel(k_bwor, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                       p_b128, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(9) | (UINT64_C(2) << 4U) | (UINT64_C(1) << 8U)) &&
                        cuLaunchKernel(k_bwxor, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                       p_l256, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(9) | (UINT64_C(1) << 4U) | (UINT64_C(2) << 8U)) &&
                        cuLaunchKernel(k_bwnot_i32, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                       p_b64, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(9) | (UINT64_C(4) << 4U) | (UINT64_C(3) << 8U)) &&
                        cuLaunchKernel(k_bwnot_bool, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                       p_l256, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value ==
                            (UINT64_C(9) | (UINT64_C(1) << 4U) | (UINT64_C(3) << 8U) | UINT64_C(0x2000)),
                    391);
              }
              /* general-mask-cond-u8 mode 10: nan_to_num (f32, f16, bf16) extracting (nan, posinf, neginf). */
              {
                CUfunction k_ntn_f32 = (CUfunction)0, k_ntn_f16 = (CUfunction)0, k_ntn_bf16 = (CUfunction)0;
                MF_TEST_REQUIRE(
                    cuModuleGetFunction(&k_ntn_f32, b112_mod,
                                       "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_22nan_to_num_kernel_cudaERNS_18TensorIteratorBaseESt8optionalIdES6_S6_ENKUlvE_clEvEUlfE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_ntn_f16, b112_mod,
                                           "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_22nan_to_num_kernel_cudaERNS_18TensorIteratorBaseESt8optionalIdES6_S6_ENKUlvE_clEvEUlN3c104HalfEE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_ntn_bf16, b112_mod,
                                           "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_22nan_to_num_kernel_cudaERNS_18TensorIteratorBaseESt8optionalIdES6_S6_ENKUlvE_clEvEUlN3c108BFloat16EE_NS_6detail5ArrayIPcLi2EEEEEviT0_T1_") == CUDA_SUCCESS,
                    392);
                uint32_t ntn_f32[3] = {UINT32_C(0x3f800000), UINT32_C(0x41200000), UINT32_C(0xc1200000)}; /* 1.0, 10.0, -10.0 */
                uint16_t ntn_f16[3] = {UINT16_C(0x3c00), UINT16_C(0x4000), UINT16_C(0xc000)}; /* 1.0, 2.0, -2.0 */
                uint16_t ntn_bf16[3] = {UINT16_C(0x3f80), UINT16_C(0x4080), UINT16_C(0xc080)}; /* 1.0, 4.0, -4.0 */
                uint32_t n128 = 128U;
                void* p_n32[3] = {&b115_be_n64, ntn_f32, d4};
                void* p_n16[3] = {&n128, ntn_f16, d4};
                void* p_nb16[3] = {&n128, ntn_bf16, d4};
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_ntn_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                   UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                   p_n32, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(10) | (UINT64_C(4) << 4U) | (UINT64_C(0) << 8U)) &&
                        entries[6].value == UINT64_C(0x3f800000) &&
                        entries[7].value == UINT64_C(0x41200000) &&
                        entries[8].value == UINT64_C(0xc1200000) &&
                        (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                        cuLaunchKernel(k_ntn_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                       p_n16, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(10) | (UINT64_C(2) << 4U) | (UINT64_C(1) << 8U)) &&
                        entries[6].value == UINT64_C(0x3f800000) &&
                        entries[7].value == UINT64_C(0x40000000) &&
                        entries[8].value == UINT64_C(0xc0000000) &&
                        cuLaunchKernel(k_ntn_bf16, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                       UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                       p_nb16, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(10) | (UINT64_C(2) << 4U) | (UINT64_C(2) << 8U)) &&
                        entries[6].value == UINT64_C(0x3f800000) &&
                        entries[7].value == UINT64_C(0x40800000) &&
                        entries[8].value == UINT64_C(0xc0800000),
                    393);
              }
              /* general-index mode 7 (cumprod bit 12) & mode 9 (searchsorted / bucketize). */
              {
                CUfunction k_cp_in = (CUfunction)0, k_ss_f32_i64 = (CUfunction)0, k_ss_bf16_i32 = (CUfunction)0;
                MF_TEST_REQUIRE(
                    cuModuleGetFunction(&k_cp_in, b112_mod,
                                       "_ZN2at6native32tensor_kernel_scan_innermost_dimIN3c108BFloat16EjSt10multipliesIS3_EEEvPT_PKS4_jjS4_T1_") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_ss_f32_i64, b112_mod,
                                           "_ZN2at6native24searchsorted_cuda_kernelIflEEvPT0_PKT_S6_PKllllbb") == CUDA_SUCCESS &&
                        cuModuleGetFunction(&k_ss_bf16_i32, b112_mod,
                                           "_ZN2at6native24searchsorted_cuda_kernelIN3c108BFloat16EiEEvPT0_PKT_S7_PKllllbb") == CUDA_SUCCESS,
                    394);
                uint32_t cp_o = 8U, cp_n = 16U;
                void* p_cp[4] = {&d_115_a, &d_115_b, &cp_o, &cp_n};
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_cp_in, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                   UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                   p_cp, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(1) | (UINT64_C(7) << 2U) | UINT64_C(0x1000)),
                    395);
                /* searchsorted f32->i64: outer=4, val_row_len=8, seq_len=16, total=32 (32*8=256B out!), right=1, is_1d=1. */
                uint64_t sorter0 = 0, sorter_bad = (uint64_t)d_115_d;
                int64_t idim_in = 8, idim_bd = 16, numel_in = 32;
                uint8_t right1 = 1, is_1d1 = 1;
                void* p_ss[9] = {&d_115_a, &d_115_c, &d_115_b, &sorter0, &idim_in, &idim_bd,
                                 &numel_in, &right1, &is_1d1};
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_ss_f32_i64, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                   UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                   p_ss, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[4].value == UINT64_C(32) &&
                        entries[5].value == UINT64_C(0x104) &&
                        entries[6].value == UINT64_C(4) &&
                        entries[7].value == UINT64_C(16) &&
                        entries[8].value == UINT64_C(8) &&
                        entries[9].value == UINT64_C(3) &&
                        entries[1].object_id == entries[3].object_id &&
                        entries[1].object_id != entries[2].object_id &&
                        (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                    396);
                /* searchsorted bf16->i32: total=64 (64*4=256B out!), right=0, is_1d=0 -> flags=1|0x104|0x20, flags_ext=0. */
                idim_in = 16; idim_bd = 16; numel_in = 64; right1 = 0; is_1d1 = 0;
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_ss_bf16_i32, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                   UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                   p_ss, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[4].value == UINT64_C(64) &&
                        entries[5].value == (UINT64_C(1) | UINT64_C(0x104) | UINT64_C(0x20)) &&
                        entries[6].value == UINT64_C(4) &&
                        entries[7].value == UINT64_C(16) &&
                        entries[8].value == UINT64_C(16) &&
                        entries[9].value == UINT64_C(0) &&
                        (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
                    397);
                /* Batch 122: Non-null sorter now routes cleanly with flags_ext |= 4 (bit 2). */
                idim_in = 8; idim_bd = 8; numel_in = 32; right1 = 0; is_1d1 = 0;
                p_ss[3] = &sorter_bad;
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_ss_f32_i64, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                                   UINT32_C(128), UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0,
                                   p_ss, (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[9].value == UINT64_C(4) &&
                        entries[3].object_id != entries[1].object_id,
                    398);
              }
            }

            MF_TEST_REQUIRE(
                cuMemFree_v2(d_115_e) == CUDA_SUCCESS && cuMemFree_v2(d_115_d) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_115_c) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_115_b) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_115_a) == CUDA_SUCCESS,
                399);
          }

          /* Batch 116 unit tests (requirements 400..432): GEMV driver routing, Jiterator ELF64
             CUBIN deferral + torch.prod + pointwise exp2/erfc/erfinv/sinc, fused_adam vec4/scalar,
             Adamax, nll_loss weight+f16+no_reduce, 6D pixel_shuffle copy, exponential_, glu fwd/bwd,
             softshrink/hardshrink, logaddexp/div_floor/div_trunc/lshift/rshift/logit/ldexp/heaviside/
             nextafter, LSTM/GRU fwd+bwd, kthvalue/median, scatter_reduce_/index_reduce_, cdist,
             EmbeddingBag, bicubic, grid_sample, index_put_. */
          {
            CUdeviceptr d_116_a = (CUdeviceptr)0;
            CUdeviceptr d_116_b = (CUdeviceptr)0;
            CUdeviceptr d_116_c = (CUdeviceptr)0;
            CUdeviceptr d_116_d = (CUdeviceptr)0;
            CUdeviceptr d_116_e = (CUdeviceptr)0;
            CUdeviceptr d_116_f = (CUdeviceptr)0;
            CUdeviceptr d_116_g = (CUdeviceptr)0;
            CUdeviceptr d_116_h = (CUdeviceptr)0;
            MF_TEST_REQUIRE(cuMemAlloc_v2(&d_116_a, (size_t)65536) == CUDA_SUCCESS &&
                                cuMemAlloc_v2(&d_116_b, (size_t)65536) == CUDA_SUCCESS &&
                                cuMemAlloc_v2(&d_116_c, (size_t)65536) == CUDA_SUCCESS &&
                                cuMemAlloc_v2(&d_116_d, (size_t)65536) == CUDA_SUCCESS &&
                                cuMemAlloc_v2(&d_116_e, (size_t)65536) == CUDA_SUCCESS &&
                                cuMemAlloc_v2(&d_116_f, (size_t)65536) == CUDA_SUCCESS &&
                                cuMemAlloc_v2(&d_116_g, (size_t)65536) == CUDA_SUCCESS &&
                                cuMemAlloc_v2(&d_116_h, (size_t)65536) == CUDA_SUCCESS,
                            400);

            /* 401: Driver-side metaflux_cublas_sgemm_f32 tiny GEMV (m=3, n=1, k=4 & transpose m=1, n=3, k=4)
               with arbitrary alpha=2.5f, beta=0.5f -> general-gemm-f32. */
            {
              CUmodule gemv_mod = (CUmodule)0;
              CUfunction gemv_fn = (CUfunction)0;
              uint8_t gemv_req[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + sizeof(ptx)];
              const uint64_t gemv_req_sz =
                  (uint64_t)(MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + sizeof(ptx) - 1U);
              mf_client_kernel_request_init_v1(
                  (mf_client_kernel_request_v1*)gemv_req,
                  MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                  MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
                  MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1, gemv_req_sz);
              (void)memcpy(gemv_req + MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1, ptx, sizeof(ptx) - 1U);
              MF_TEST_REQUIRE(cuModuleLoadData(&gemv_mod, gemv_req) == CUDA_SUCCESS &&
                                  cuModuleGetFunction(&gemv_fn, gemv_mod, "metaflux_cublas_sgemm_f32") ==
                                      CUDA_SUCCESS,
                              401);
              {
                uint64_t pa = (uint64_t)d_116_a, pb = (uint64_t)d_116_b, pc = (uint64_t)d_116_c;
                const float af = 2.5f, bf = 0.5f;
                uint32_t ab = 0U, bb = 0U;
                (void)memcpy(&ab, &af, 4U);
                (void)memcpy(&bb, &bf, 4U);
                /* (1) incx=1, incy=1: m=3, n=1, k=4, lda=3, ldb=4, ldc=3 */
                uint32_t d1[12] = {3U, 0U, 0U, 3U, 1U, 4U, 3U, 4U, 3U, ab, bb, 0U};
                void* gp1[15] = {&pc, &pa, &pb, &d1[0], &d1[1], &d1[2], &d1[3], &d1[4],
                                 &d1[5], &d1[6], &d1[7], &d1[8], &d1[9], &d1[10], &d1[11]};
                /* (2) incx=2, incy=2 transpose identity: m=1, n=3, k=4, transB=T, lda=2, ldb=3, ldc=2 */
                uint32_t gd2[12] = {3U, 0U, 1U, 1U, 3U, 4U, 2U, 3U, 2U, ab, bb, 0U};
                void* gp2[15] = {&pc, &pb, &pa, &gd2[0], &gd2[1], &gd2[2], &gd2[3], &gd2[4],
                                 &gd2[5], &gd2[6], &gd2[7], &gd2[8], &gd2[9], &gd2[10], &gd2[11]};
                MF_TEST_REQUIRE(
                    cuLaunchKernel(gemv_fn, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                                   UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp1,
                                   (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[3].value == UINT64_C(3) && entries[6].value == UINT64_C(3) &&
                        entries[7].value == UINT64_C(1) && entries[8].value == UINT64_C(4) &&
                        entries[12].value == (uint64_t)ab && entries[13].value == (uint64_t)bb &&
                        cuLaunchKernel(gemv_fn, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                                       UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp2,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(1) && entries[6].value == UINT64_C(1) &&
                        entries[7].value == UINT64_C(3) && entries[9].value == UINT64_C(2) &&
                        entries[11].value == UINT64_C(2) &&
                        cuModuleUnload(gemv_mod) == CUDA_SUCCESS,
                    402);
              }
            }

            /* 403..406: PyTorch 2.11 Jiterator ELF64 CUBIN deferral (exp2/erfc/erfinv/sinc + prod + f64 reject). */
            {
              uint8_t cubin_f32[512], cubin_f16[512], cubin_bf16[512], cubin_strided[512], cubin_f64[512];
              CUmodule jm_f32 = (CUmodule)0, jm_f16 = (CUmodule)0, jm_bf16 = (CUmodule)0;
              CUmodule jm_st = (CUmodule)0, jm_f64 = (CUmodule)0;
              CUfunction jf_exp2 = (CUfunction)0, jf_erfc = (CUfunction)0, jf_erfinv = (CUfunction)0;
              CUfunction jf_sinc = (CUfunction)0, jf_f16 = (CUfunction)0, jf_bf16 = (CUfunction)0;
              CUfunction jf_st = (CUfunction)0, jf_triv = (CUfunction)0, jf_f64 = (CUfunction)0;
              CUfunction jf_prod_f32 = (CUfunction)0, jf_prod_f16 = (CUfunction)0;
              CUfunction jf_prod_bf16 = (CUfunction)0, jf_prod_f64 = (CUfunction)0;
              /* f32 vec4: STG.128 (w=0xd -> 16B, 16/4=4B); f16 vec4: f2f + STG.64 (w=0xb -> 8B, 8/4=2B);
                 bf16 vec2: no f2f + STG.32 (w=0x9 -> 4B, 4/2=2B); strided f32: STG.32 (w=0x9 -> 4B, vec=1);
                 f64: add_dfp=1 + STG.128. */
              mf_test_build_jiterator_cubin(cubin_f32, UINT32_C(0xd), 0, 0, 1);
              mf_test_build_jiterator_cubin(cubin_f16, UINT32_C(0xb), 1, 0, 1);
              mf_test_build_jiterator_cubin(cubin_bf16, UINT32_C(0x9), 0, 0, 1);
              mf_test_build_jiterator_cubin(cubin_strided, UINT32_C(0x9), 0, 0, 0);
              mf_test_build_jiterator_cubin(cubin_f64, UINT32_C(0xd), 0, 1, 1);
              MF_TEST_REQUIRE(
                  cuModuleLoadData(&jm_f32, cubin_f32) == CUDA_SUCCESS &&
                      cuModuleLoadData(&jm_f16, cubin_f16) == CUDA_SUCCESS &&
                      cuModuleLoadData(&jm_bf16, cubin_bf16) == CUDA_SUCCESS &&
                      cuModuleLoadData(&jm_st, cubin_strided) == CUDA_SUCCESS &&
                      cuModuleLoadData(&jm_f64, cubin_f64) == CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_exp2, jm_f32, "exp2_kernel_vectorized4_kernel") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_erfc, jm_f32, "erfc_kernel_vectorized4_kernel") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_erfinv, jm_f32, "erfinv_kernel_vectorized4_kernel") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_sinc, jm_f32, "sinc_kernel_vectorized4_kernel") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_triv, jm_bf16, "exp2_kernel") == CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_f16, jm_f16, "exp2_kernel_vectorized4_kernel") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_bf16, jm_bf16, "erfc_kernel_vectorized2_kernel") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_st, jm_st, "exp2_kernel") == CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_f64, jm_f64, "exp2_kernel_vectorized2_kernel") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_prod_f32, jm_f32, "reduction_prod_kernel") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_prod_f16, jm_f16, "reduction_prod_kernel") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_prod_bf16, jm_bf16, "reduction_prod_kernel") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(&jf_prod_f64, jm_f64, "reduction_prod_kernel") ==
                          CUDA_SUCCESS,
                  403);
              {
                int64_t jn = INT64_C(64);
                void* jdata[2] = {(void*)(uintptr_t)d_116_a, (void*)(uintptr_t)d_116_b};
                void* jp[2] = {&jn, jdata};
                MF_TEST_REQUIRE(
                    cuLaunchKernel(jf_exp2, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, jp,
                                   (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[4].value == UINT64_C(64) && entries[5].value == UINT64_C(100) &&
                        cuLaunchKernel(jf_erfc, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, jp,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(101) &&
                        cuLaunchKernel(jf_erfinv, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, jp,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(102) &&
                        cuLaunchKernel(jf_sinc, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, jp,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(103) &&
                        cuLaunchKernel(jf_f16, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, jp,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(100) &&
                        cuLaunchKernel(jf_bf16, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, jp,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(101) &&
                        cuLaunchKernel(jf_triv, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, jp,
                                       (void**)0) == CUDA_SUCCESS &&
                        cuLaunchKernel(jf_f64, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, jp,
                                       (void**)0) == CUDA_ERROR_NOT_SUPPORTED,
                    404);
                /* Non-vectorized strided exp2_kernel with OffsetCalculator<1> (2D transposed src) */
                uint8_t oc_ic[404], oc_oc[404];
                int32_t dm2_j = INT32_C(2);
                uint32_t s0 = UINT32_C(8), s1 = UINT32_C(8);
                uint32_t ic_st0 = UINT32_C(32), ic_st1 = UINT32_C(4);
                uint32_t oc_st0 = UINT32_C(4), oc_st1 = UINT32_C(32);
                void* jp4[4] = {&jn, jdata, oc_ic, oc_oc};
                (void)memset(oc_ic, 0, sizeof(oc_ic));
                (void)memset(oc_oc, 0, sizeof(oc_oc));
                (void)memcpy(oc_ic, &dm2_j, 4U);
                (void)memcpy(oc_ic + 4U, &s0, 4U);
                (void)memcpy(oc_ic + 16U, &s1, 4U);
                (void)memcpy(oc_ic + 304U, &ic_st0, 4U);
                (void)memcpy(oc_ic + 308U, &ic_st1, 4U);
                (void)memcpy(oc_oc, &dm2_j, 4U);
                (void)memcpy(oc_oc + 4U, &s0, 4U);
                (void)memcpy(oc_oc + 16U, &s1, 4U);
                (void)memcpy(oc_oc + 304U, &oc_st0, 4U);
                (void)memcpy(oc_oc + 308U, &oc_st1, 4U);
                {
                  const uint32_t before_s = atomic_load_explicit(&fixture.argument_register_calls,
                                                                 memory_order_acquire);
                  MF_TEST_REQUIRE(
                      cuLaunchKernel(jf_st, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, jp4,
                                     (void**)0) == CUDA_SUCCESS &&
                          cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                          atomic_load_explicit(&fixture.argument_register_calls,
                                               memory_order_acquire) -
                                  before_s ==
                              UINT32_C(2) &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          entries[4].value == UINT64_C(64) && entries[5].value == UINT64_C(100),
                      405);
                }
                /* Jiterator reduction_prod_kernel (f32, f16, bf16, and f64 / i32 reject) */
                {
                  uint8_t rcfg[1280];
                  void* rp[1] = {rcfg};
                  uint32_t f32_one = UINT32_C(0x3f800000);
                  int32_t cv_f32[3] = {4, 16, 4};
                  int32_t cv_16[3] = {2, 16, 4};
                  int32_t rd1 = INT32_C(1);
                  uint32_t in_sz = UINT32_C(16), out_sz = UINT32_C(4);
                  uint32_t st4 = UINT32_C(4), st2 = UINT32_C(2);
                  uint32_t ost4[2] = {UINT32_C(4), UINT32_C(64)};
                  uint32_t ost2[2] = {UINT32_C(2), UINT32_C(32)};
                  uint64_t rptrs[2] = {(uint64_t)d_116_b, (uint64_t)d_116_a};
                  /* roff=1040, oco=1040-508=532, ico=532-404=128, cfg=128-64=64 */
                  (void)memset(rcfg, 0, sizeof(rcfg));
                  (void)memcpy(rcfg + 0U, &f32_one, 4U);
                  (void)memcpy(rcfg + 64U, cv_f32, sizeof(cv_f32));
                  (void)memcpy(rcfg + 128U, &rd1, 4U);
                  (void)memcpy(rcfg + 132U, &in_sz, 4U);
                  (void)memcpy(rcfg + 128U + 304U, &st4, 4U);
                  (void)memcpy(rcfg + 532U, &rd1, 4U);
                  (void)memcpy(rcfg + 536U, &out_sz, 4U);
                  (void)memcpy(rcfg + 532U + 304U, ost4, sizeof(ost4));
                  (void)memcpy(rcfg + 1040U, rptrs, sizeof(rptrs));
                  MF_TEST_REQUIRE(
                      cuLaunchKernel(jf_prod_f32, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, rp,
                                     (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          entries[2].value == UINT64_C(4) && entries[3].value == UINT64_C(16) &&
                          (entries[4].value & UINT64_C(3)) == UINT64_C(0) &&
                          ((entries[4].value >> 12U) & UINT64_C(15)) == UINT64_C(1) &&
                          cuLaunchKernel(jf_prod_f64, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, rp,
                                         (void**)0) == CUDA_ERROR_NOT_SUPPORTED,
                      406);
                  /* Non-float int32 identity (1 != 0x3f800000) rejected cleanly; f16 & bf16 pass. */
                  {
                    uint32_t i32_one = UINT32_C(1);
                    (void)memcpy(rcfg + 0U, &i32_one, 4U);
                    MF_TEST_REQUIRE(
                        cuLaunchKernel(jf_prod_f32, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, rp,
                                       (void**)0) == CUDA_ERROR_NOT_SUPPORTED,
                        407);
                    (void)memcpy(rcfg + 64U, cv_16, sizeof(cv_16));
                    (void)memcpy(rcfg + 128U + 304U, &st2, 4U);
                    (void)memcpy(rcfg + 532U + 304U, ost2, sizeof(ost2));
                    MF_TEST_REQUIRE(
                        cuLaunchKernel(jf_prod_f16, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, rp,
                                       (void**)0) == CUDA_SUCCESS &&
                            mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                            (entries[4].value & UINT64_C(3)) == UINT64_C(2) &&
                            ((entries[4].value >> 12U) & UINT64_C(15)) == UINT64_C(1) &&
                            cuLaunchKernel(jf_prod_bf16, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0,
                                           rp, (void**)0) == CUDA_SUCCESS &&
                            mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                            (entries[4].value & UINT64_C(3)) == UINT64_C(1) &&
                            ((entries[4].value >> 12U) & UINT64_C(15)) == UINT64_C(1) &&
                            cuModuleUnload(jm_f32) == CUDA_SUCCESS &&
                            cuModuleUnload(jm_f16) == CUDA_SUCCESS &&
                            cuModuleUnload(jm_bf16) == CUDA_SUCCESS &&
                            cuModuleUnload(jm_st) == CUDA_SUCCESS &&
                            cuModuleUnload(jm_f64) == CUDA_SUCCESS,
                        408);
                  }
                }
              }
            }

            /* 409: general-fused-adam vec4 scalar-fallback (odd count & unaligned offset) + Adamax (mode 85). */
            {
              CUfunction f_adam_v4 = (CUfunction)0;
              CUfunction f_adamax = (CUfunction)0;
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(
                      &f_adam_v4, b112_mod,
                      "_ZN2at6native52_GLOBAL__N__c815dac0_19_fused_adamw_impl_cu_8b44fa2325multi_"
                      "tensor_apply_kernelINS1_32FusedOptimizerTensorListMetadataILi4EEENS1_20Fused"
                      "AdamMathFunctorIfLi4ELNS0_9ADAM_MODEE1ELb0EEEJPKfdddddbSB_SB_EEEvT_T0_DpT1_") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &f_adamax, b112_mod,
                          "_ZN2at6native25multi_tensor_apply_kernelINS0_18TensorListMetadataILi2EE"
                          "ENS0_26BinaryOpListAlphaFunctorIfLi2E7maximumIfEEEEEviT_T0_f") ==
                          CUDA_SUCCESS,
                  409);
              {
                uint8_t ameta[4096];
                uint64_t a_lr_p = 0, a_gs_p = 0, a_fi_p = 0;
                uint8_t dummy_fn = 0, a_max = 0;
                double a_lr = 0.001, a_b1 = 0.9, a_b2 = 0.999, a_wd = 0.01, a_eps = 1e-8;
                void* pa_v4[11] = {ameta, &dummy_fn, &a_lr_p, &a_lr, &a_b1, &a_b2,
                                   &a_wd, &a_eps,    &a_max,  &a_gs_p, &a_fi_p};
                uint64_t pw = (uint64_t)d_116_a, pg = (uint64_t)d_116_b;
                uint64_t pm = (uint64_t)d_116_c, pv = (uint64_t)d_116_d, pst = (uint64_t)d_116_e;
                int64_t n_odd = INT64_C(255);
                int32_t c0 = INT32_C(0);
                /* Batch 119: 16B-aligned odd count uses vec4 + scalar tail -> bit8 != 0,
                   grid_x = ((255 >> 2) + 1 + 127) / 128 = 1 */
                (void)memset(ameta, 0, sizeof(ameta));
                (void)memcpy(ameta + 0U * 36U * 8U, &pw, 8U);
                (void)memcpy(ameta + 1U * 36U * 8U, &pg, 8U);
                (void)memcpy(ameta + 2U * 36U * 8U, &pm, 8U);
                (void)memcpy(ameta + 3U * 36U * 8U, &pv, 8U);
                (void)memcpy(ameta + 1152U, &n_odd, 8U);
                (void)memcpy(ameta + 1440U, &pst, 8U);
                (void)memcpy(ameta + 2048U, &c0, 4U);
                MF_TEST_REQUIRE(
                    cuLaunchKernel(f_adam_v4, 1U, 1U, 1U, 512U, 1U, 1U, 0U, (CUstream)0, pa_v4,
                                   (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        (entries[10].value & UINT64_C(0x300)) == (UINT64_C(1) << 9U) &&
                        hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1),
                    410);
                /* Unaligned offset (+4 bytes on f32) even with cnt=256 -> scalar fallback (vec_mode == 0) */
                {
                  uint64_t pw_un = (uint64_t)d_116_a + UINT64_C(4);
                  int64_t n_256 = INT64_C(256);
                  (void)memcpy(ameta + 0U * 36U * 8U, &pw_un, 8U);
                  (void)memcpy(ameta + 1152U, &n_256, 8U);
                  MF_TEST_REQUIRE(
                      cuLaunchKernel(f_adam_v4, 1U, 1U, 1U, 512U, 1U, 1U, 0U, (CUstream)0, pa_v4,
                                     (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          (entries[10].value & UINT64_C(0x300)) == UINT64_C(0) &&
                          hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2),
                      411);
                }
                /* Adamax: BinaryOpListAlphaFunctor + 7maximumI -> general-bwd-elem mode 85 */
                {
                  float alpha_ax = 0.999f;
                  uint32_t ax_bits = 0U;
                  int64_t n_ax = INT64_C(64);
                  void* p_ax[4] = {ameta, &dummy_fn, &dummy_fn, &alpha_ax};
                  (void)memcpy(&ax_bits, &alpha_ax, 4U);
                  (void)memset(ameta, 0, sizeof(ameta));
                  (void)memcpy(ameta + 0U * 64U * 8U, &pw, 8U);
                  (void)memcpy(ameta + 1U * 64U * 8U, &pg, 8U);
                  (void)memcpy(ameta + 2U * 64U * 8U, &n_ax, 8U);
                  (void)memcpy(ameta + 3U * 64U * 8U + 320U, &c0, 4U);
                  MF_TEST_REQUIRE(
                      cuLaunchKernel(f_adamax, 1U, 1U, 1U, 512U, 1U, 1U, 0U, (CUstream)0, p_ax,
                                     (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          entries[4].value == UINT64_C(64) && entries[5].value == UINT64_C(85) &&
                          entries[6].value == (uint64_t)ax_bits,
                      412);
                }
              }
            }

            /* 413..415: F.nll_loss reduced (weights + 4Half) & no_reduce (fwd & bwd, with & without weights). */
            {
              CUfunction k_nll_rf16 = (CUfunction)0, k_nll_rb16 = (CUfunction)0;
              CUfunction k_nll_nrf = (CUfunction)0, k_nll_nrb = (CUfunction)0;
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(
                      &k_nll_rf16, b112_mod,
                      "_ZN2at6native36nll_loss_forward_reduce_cuda_kernel_2dIN3c104HalfEflEEvPT_S4_"
                      "PKS2_PKlS6_bll") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_nll_rb16, b112_mod,
                          "_ZN2at6native37nll_loss_backward_reduce_cuda_kernel_2dIN3c104HalfElEEvPT_"
                          "PKS2_PKlS6_S6_bll") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_nll_nrf, b112_mod,
                          "_ZN2at6native39nll_loss_forward_no_reduce_cuda_kernelIfEEvlNS_25PackedTensor"
                          "Accessor32IKfLm2ENS_19DefaultPtrTraitsEiEEPKlPfPKfll") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_nll_nrb, b112_mod,
                          "_ZN2at6native40nll_loss_backward_no_reduce_cuda_kernelIfEEviPKlNS_25Packed"
                          "TensorAccessor32IKfLm1ENS_19DefaultPtrTraitsEiEENS2_IfLm2ES4_iEEPKfll") ==
                          CUDA_SUCCESS,
                  413);
              {
                uint64_t p_out = (uint64_t)d_116_a, p_tw = (uint64_t)d_116_b;
                uint64_t p_in = (uint64_t)d_116_c, p_tgt = (uint64_t)d_116_d;
                uint64_t p_w = (uint64_t)d_116_e, p_null = UINT64_C(0);
                uint8_t sz_avg = UINT8_C(1);
                int64_t nf = INT64_C(16), nc = INT64_C(8), ign = INT64_C(-100);
                int32_t nf32_r = INT32_C(16), nc32_r = INT32_C(8), stride_r = INT32_C(8);
                void* p_rf[10] = {&p_out, &p_tw, &p_in, &p_tgt, &p_w,
                                  &sz_avg, &nf, &nc, &stride_r, &ign};
                void* p_rb[10] = {&p_out, &p_in, &p_tgt, &p_w, &p_tw,
                                  &sz_avg, &nf32_r, &nc32_r, &stride_r, &ign};
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_nll_rf16, 1U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_rf,
                                   (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(16) && entries[6].value == UINT64_C(8) &&
                        entries[8].value == ((UINT64_C(1) << 1U) | (UINT64_C(1) << 2U) |
                                             (UINT64_C(1) << 4U)) &&
                        hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1) &&
                        cuLaunchKernel(k_nll_rb16, 1U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_rb,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[8].value == (UINT64_C(1) | (UINT64_C(1) << 1U) |
                                             (UINT64_C(1) << 2U) | (UINT64_C(1) << 4U)) &&
                        entries[1].object_id != entries[0].object_id &&
                        entries[4].object_id != entries[1].object_id &&
                        hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1),
                    414);
                /* no_reduce forward & backward (with weights & without weights) */
                {
                  uint8_t pta_in2[40], pta_go1[24], pta_gi2[40];
                  int32_t sz2[2] = {16, 8}, st2[2] = {8, 1};
                  int32_t sz1 = 16, st1 = 1;
                  int32_t nf32 = 16;
                  (void)memset(pta_in2, 0, sizeof(pta_in2));
                  (void)memset(pta_go1, 0, sizeof(pta_go1));
                  (void)memset(pta_gi2, 0, sizeof(pta_gi2));
                  (void)memcpy(pta_in2, &p_in, 8U);
                  (void)memcpy(pta_in2 + 8U, sz2, 8U);
                  (void)memcpy(pta_in2 + 16U, st2, 8U);
                  (void)memcpy(pta_go1, &p_tw, 8U);
                  (void)memcpy(pta_go1 + 8U, &sz1, 4U);
                  (void)memcpy(pta_go1 + 12U, &st1, 4U);
                  (void)memcpy(pta_gi2, &p_out, 8U);
                  (void)memcpy(pta_gi2 + 8U, sz2, 8U);
                  (void)memcpy(pta_gi2 + 16U, st2, 8U);
                  void* p_nrf[7] = {&nf, pta_in2, &p_tgt, &p_out, &p_w, &nc, &ign};
                  void* p_nrb_w[7] = {&nf32, &p_tgt, pta_go1, pta_gi2, &p_w, &nc, &ign};
                  void* p_nrb_nw[7] = {&nf32, &p_tgt, pta_go1, pta_gi2, &p_null, &nc, &ign};
                  MF_TEST_REQUIRE(
                      cuLaunchKernel(k_nll_nrf, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_nrf,
                                     (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          entries[8].value == ((UINT64_C(1) << 2U) | (UINT64_C(1) << 3U)) &&
                          entries[1].object_id == entries[0].object_id &&
                          hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1) &&
                          cuLaunchKernel(k_nll_nrb, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0,
                                         p_nrb_w, (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          entries[8].value ==
                              (UINT64_C(1) | (UINT64_C(1) << 2U) | (UINT64_C(1) << 3U)) &&
                          entries[1].object_id == entries[0].object_id &&
                          entries[4].object_id != entries[2].object_id &&
                          cuLaunchKernel(k_nll_nrb, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0,
                                         p_nrb_nw, (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          entries[8].value == (UINT64_C(1) | (UINT64_C(1) << 3U)) &&
                          entries[4].object_id == entries[2].object_id,
                      415);
                }
              }
            }

            /* 416: 6D F.pixel_shuffle strided copy (contig dst, 6D permuted src) + non-contig dst reject. */
            {
              CUfunction k_ps6 = (CUfunction)0;
              uint8_t cl6[528];
              uint32_t n6 = UINT32_C(64);
              int32_t d6 = INT32_C(6);
              uint32_t sz6[6] = {2U, 2U, 2U, 2U, 2U, 2U};
              /* Contiguous dst byte strides: 4, 8, 16, 32, 64, 128; permuted src strides */
              uint32_t dst_b6[6] = {4U, 8U, 16U, 32U, 64U, 128U};
              uint32_t src_b6[6] = {128U, 64U, 32U, 16U, 8U, 4U};
              uint64_t p6[2] = {(uint64_t)d_116_a, (uint64_t)d_116_b};
              void* kp6[2] = {&n6, cl6};
              (void)memset(cl6, 0, sizeof(cl6));
              (void)memcpy(cl6, &d6, 4U);
              for (uint32_t di = 0U; di < 6U; ++di) {
                (void)memcpy(cl6 + 4U + (size_t)di * 12U, &sz6[di], 4U);
                (void)memcpy(cl6 + 304U + (size_t)di * 8U, &dst_b6[di], 4U);
                (void)memcpy(cl6 + 308U + (size_t)di * 8U, &src_b6[di], 4U);
              }
              (void)memcpy(cl6 + 504U, p6, sizeof(p6));
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(
                      &k_ps6, b112_mod,
                      "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocast"
                      "IZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEEUlfE_EEvS4_RKT_E"
                      "UlvE_EEviT1_") == CUDA_SUCCESS &&
                      cuLaunchKernel(k_ps6, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, kp6,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[2].value == UINT64_C(64) &&
                      entries[3].value == (UINT64_C(6) | (UINT64_C(1) << 8U)) &&
                      entries[8].value == UINT64_C(2) && entries[9].value == UINT64_C(2) &&
                      entries[10].value == UINT64_C(2) && entries[11].value == UINT64_C(1) &&
                      entries[12].value == UINT64_C(32) && entries[15].value == UINT64_C(4),
                  416);
              /* Non-contiguous 6D dst must cleanly reject. */
              {
                uint32_t bad_dst = UINT32_C(8);
                (void)memcpy(cl6 + 304U, &bad_dst, 4U);
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_ps6, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, kp6,
                                   (void**)0) == CUDA_ERROR_NOT_SUPPORTED,
                    417);
              }
            }

            /* 418: exponential_ (mode 6) + GLU fwd (mode 86) + GLU bwd (contig 2-step & strided 6-step). */
            {
              CUfunction k_exp_rng = (CUfunction)0, k_glu_fwd = (CUfunction)0, k_glu_bwd = (CUfunction)0;
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(
                      &k_exp_rng, b112_mod,
                      "_ZN2at6native41distribution_elementwise_grid_stride_kernelIfLi4EZZNS0_27"
                      "distribution_nullary_kernelIffNS_6detail10OffsetCalculatorILi1EjLb0EEEE"
                      "EvRNS_18TensorIteratorBaseENS_18PhiloxCudaStateET1_ENKUlvE_clEv18"
                      "exponential_kernelEEvlS4_S7_T1_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_glu_fwd, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E10glu_kernelIfE"
                          "NS_6detail5ArrayIPcLi3EEEEEvlT0_T1_EUlffE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_glu_bwd, b112_mod,
                          "_ZN2at6native19glu_backward_kernelIfEEviPT_PKS1_S4_16OffsetCalculatorILi3EjLb0EEll") ==
                          CUDA_SUCCESS,
                  418);
              {
                /* exponential_ */
                uint8_t philox[32];
                uint8_t tf_exp[32];
                uint64_t seed = UINT64_C(42), off = UINT64_C(8);
                int64_t n_r = INT64_C(64);
                float lam = 2.0f;
                uint32_t lam_bits = 0U;
                int32_t st4_r = INT32_C(4);
                uint64_t rptr = (uint64_t)d_116_a;
                uint8_t dummy_d = UINT8_C(0);
                void* p_exp[4] = {&n_r, philox, &dummy_d, tf_exp};
                (void)memcpy(&lam_bits, &lam, 4U);
                (void)memset(philox, 0, sizeof(philox));
                (void)memcpy(philox + 0U, &seed, 8U);
                (void)memcpy(philox + 8U, &off, 8U);
                (void)memset(tf_exp, 0, sizeof(tf_exp));
                (void)memcpy(tf_exp + 0U, &rptr, 8U);
                (void)memcpy(tf_exp + 8U, &st4_r, 4U);
                (void)memcpy(tf_exp + 12U, &lam, 4U);
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_exp_rng, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_exp,
                                   (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[4].value == UINT64_C(64) &&
                        ((entries[5].value >> 2U) & UINT64_C(7)) == UINT64_C(6) &&
                        entries[11].value == (uint64_t)lam_bits,
                    419);
                /* GLU fwd + GLU bwd (contig + strided) */
                uint32_t gn = UINT32_C(32);
                uint8_t gfn_d = 0U;
                void* gdata[3] = {(void*)(uintptr_t)d_116_a, (void*)(uintptr_t)d_116_b,
                                  (void*)(uintptr_t)d_116_c};
                void* p_gf[3] = {&gn, &gfn_d, gdata};
                int32_t gbn = INT32_C(32);
                uint64_t p_gI = (uint64_t)d_116_a, p_I = (uint64_t)d_116_b, p_gO = (uint64_t)d_116_c;
                int64_t gI_sb = INT64_C(128), I_sb = INT64_C(128);
                uint8_t oc3[604];
                int32_t d1 = INT32_C(1);
                uint32_t st3_c[3] = {1U, 1U, 1U};
                void* p_gb[7] = {&gbn, &p_gI, &p_I, &p_gO, oc3, &gI_sb, &I_sb};
                (void)memset(oc3, 0, sizeof(oc3));
                (void)memcpy(oc3, &d1, 4U);
                (void)memcpy(oc3 + 4U, &gn, 4U);
                (void)memcpy(oc3 + 304U, st3_c, sizeof(st3_c));
                {
                  const uint32_t before_gc = atomic_load_explicit(&fixture.argument_register_calls,
                                                                  memory_order_acquire);
                  MF_TEST_REQUIRE(
                      cuLaunchKernel(k_glu_fwd, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_gf,
                                     (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          entries[5].value == UINT64_C(86) &&
                          cuLaunchKernel(k_glu_bwd, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_gb,
                                         (void**)0) == CUDA_SUCCESS &&
                          cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                          atomic_load_explicit(&fixture.argument_register_calls,
                                               memory_order_acquire) -
                                  before_gc ==
                              UINT32_C(3) &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          entries[5].value == UINT64_C(87),
                      420);
                }
                /* Strided 2D (B=4, H=8, 2*H=16) GLU bwd: 2 mat I + 2 bwd-elem + 2 strided-copy = 6 steps */
                {
                  int32_t dm2_g = INT32_C(2);
                  uint32_t h8 = UINT32_C(8), b4 = UINT32_C(4);
                  uint32_t st3_0[3] = {1U, 1U, 1U};
                  uint32_t st3_1[3] = {16U, 16U, 8U};
                  gI_sb = INT64_C(32);
                  I_sb = INT64_C(32);
                  (void)memset(oc3, 0, sizeof(oc3));
                  (void)memcpy(oc3, &dm2_g, 4U);
                  (void)memcpy(oc3 + 4U, &h8, 4U);
                  (void)memcpy(oc3 + 16U, &b4, 4U);
                  (void)memcpy(oc3 + 304U, st3_0, sizeof(st3_0));
                  (void)memcpy(oc3 + 316U, st3_1, sizeof(st3_1));
                  const uint32_t before_gs = atomic_load_explicit(&fixture.argument_register_calls,
                                                                  memory_order_acquire);
                  MF_TEST_REQUIRE(
                      cuLaunchKernel(k_glu_bwd, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_gb,
                                     (void**)0) == CUDA_SUCCESS &&
                          cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                          atomic_load_explicit(&fixture.argument_register_calls,
                                               memory_order_acquire) -
                                  before_gs ==
                              UINT32_C(6) &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          entries[3].value == UINT64_C(2) &&
                          entries[9].value == UINT64_C(16) &&
                          (entries[0].flags & MF_ARGUMENT_BUFFER_READ) != UINT32_C(0) &&
                          (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
                      421);
                }
              }
            }

            /* 422..424: softshrink/hardshrink/shrink_bwd, logaddexp, div_floor/div_trunc (float+int),
               lshift/rshift (bin/BUnary/AUnary), logit (with & without eps), ldexp (f32+i32 & f16+i32),
               heaviside, nextafter. */
            {
              CUfunction k_sshr = (CUfunction)0, k_hshr = (CUfunction)0, k_shrb = (CUfunction)0;
              CUfunction k_lae = (CUfunction)0, k_df_f = (CUfunction)0, k_df_bu = (CUfunction)0;
              CUfunction k_dt_au = (CUfunction)0, k_lgt_e = (CUfunction)0, k_lgt_n = (CUfunction)0;
              CUfunction k_ldx_f = (CUfunction)0, k_ldx_h = (CUfunction)0, k_heav = (CUfunction)0;
              CUfunction k_next = (CUfunction)0;
              CUfunction k_lsh_i64 = (CUfunction)0, k_rsh_au = (CUfunction)0;
              CUfunction k_df_i32_bu = (CUfunction)0, k_dt_i64_au = (CUfunction)0;
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(
                      &k_sshr, b112_mod,
                      "_ZN2at6native29vectorized_elementwise_kernelILi4E17softshrink_kernelIfE"
                      "NS_6detail5ArrayIPcLi2EEEEEvlT0_T1_EUlfE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_hshr, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E17hardshrink_kernelIfE"
                          "NS_6detail5ArrayIPcLi2EEEEEvlT0_T1_EUlfE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_shrb, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E22shrink_backward_kernelIfE"
                          "NS_6detail5ArrayIPcLi3EEEEEvlT0_T1_EUlffE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_lae, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E21logaddexp_kernel_cuda"
                          "NS_6detail5ArrayIPcLi3EEEEEvlT0_T1_EUlffE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_df_f, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E21div_floor_kernel_cuda"
                          "NS_6detail5ArrayIPcLi3EEEEEvlT0_T1_EUlffE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_df_bu, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E13BUnaryFunctorIfff"
                          "21div_floor_kernel_cudaENS_6detail5ArrayIPcLi2EEEEEvlT0_T1_") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_dt_au, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E13AUnaryFunctorIfff"
                          "21div_trunc_kernel_cudaENS_6detail5ArrayIPcLi2EEEEEvlT0_T1_") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_lgt_e, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E17logit_kernel_cuda"
                          "IfJKfSG_EENS_6detail5ArrayIPcLi2EEEEEvlT0_T1_EUlfE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_lgt_n, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E17logit_kernel_cuda"
                          "IfEJEENS_6detail5ArrayIPcLi2EEEEEvlT0_T1_EUlfE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_ldx_f, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E17ldexp_kernel_cuda"
                          "NS_6detail5ArrayIPcLi3EEEEEvlT0_T1_EUlfiE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_ldx_h, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E17ldexp_kernel_cuda"
                          "IN3c104HalfEEENS_6detail5ArrayIPcLi3EEEEEvlT0_T1_EUlS3_iE_") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_heav, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E21heaviside_kernel_cuda"
                          "NS_6detail5ArrayIPcLi3EEEEEvlT0_T1_EUlffE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_next, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E21nextafter_kernel_cuda"
                          "NS_6detail5ArrayIPcLi3EEEEEvlT0_T1_EUlffE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_lsh_i64, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E18lshift_kernel_cuda"
                          "NS_6detail5ArrayIPcLi3EEEEEvlT0_T1_EUlllE_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_rsh_au, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E13AUnaryFunctorIlll"
                          "18rshift_kernel_cudaENS_6detail5ArrayIPcLi2EEEEEvlT0_T1_") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_df_i32_bu, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E13BUnaryFunctorIiii"
                          "21div_floor_kernel_cudaENS_6detail5ArrayIPcLi2EEEEEvlT0_T1_") ==
                          CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_dt_i64_au, b112_mod,
                          "_ZN2at6native29vectorized_elementwise_kernelILi4E13AUnaryFunctorIlll"
                          "21div_trunc_kernel_cudaENS_6detail5ArrayIPcLi2EEEEEvlT0_T1_") ==
                          CUDA_SUCCESS,
                  422);
              {
                uint32_t en = UINT32_C(32);
                float lam_s = 0.5f, eps_s = 1e-4f, sc_div = 3.0f;
                uint32_t lam_u = 0U, eps_u = 0U, div_u = 0U;
                uint8_t fn_bu[16];
                void* ed2[2] = {(void*)(uintptr_t)d_116_a, (void*)(uintptr_t)d_116_b};
                void* ed3[3] = {(void*)(uintptr_t)d_116_a, (void*)(uintptr_t)d_116_b,
                                (void*)(uintptr_t)d_116_c};
                void* p_ss[3] = {&en, &lam_s, ed2};
                void* p_sb[3] = {&en, &lam_s, ed3};
                void* p_bin[3] = {&en, fn_bu, ed3};
                void* p_bu[3] = {&en, fn_bu, ed2};
                void* p_lg[3] = {&en, &eps_s, ed2};
                (void)memcpy(&lam_u, &lam_s, 4U);
                (void)memcpy(&eps_u, &eps_s, 4U);
                (void)memcpy(&div_u, &sc_div, 4U);
                (void)memset(fn_bu, 0, sizeof(fn_bu));
                (void)memcpy(fn_bu + 4U, &sc_div, 4U);
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_sshr, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ss,
                                   (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(88) && entries[6].value == (uint64_t)lam_u &&
                        cuLaunchKernel(k_hshr, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ss,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(89) &&
                        cuLaunchKernel(k_shrb, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_sb,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(90) &&
                        cuLaunchKernel(k_lae, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bin,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(91) &&
                        cuLaunchKernel(k_df_f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bin,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(92) &&
                        cuLaunchKernel(k_df_bu, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bu,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(93) && entries[6].value == (uint64_t)div_u &&
                        cuLaunchKernel(k_dt_au, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bu,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(97) && entries[6].value == (uint64_t)div_u,
                    423);
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_lgt_e, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_lg,
                                   (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(98) && entries[6].value == (uint64_t)eps_u &&
                        cuLaunchKernel(k_lgt_n, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_lg,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(98) &&
                        entries[6].value == UINT64_C(0xbf800000) &&
                        cuLaunchKernel(k_ldx_f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bin,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(99) &&
                        cuLaunchKernel(k_ldx_h, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bin,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(99) &&
                        cuLaunchKernel(k_heav, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bin,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(104) &&
                        cuLaunchKernel(k_next, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bin,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == UINT64_C(105),
                    424);
                /* Int lshift/rshift/div_floor/div_trunc -> general-mask-cond-u8 mode 9 sub 8..11 */
                {
                  int32_t sc32 = INT32_C(7);
                  int64_t sc64 = INT64_C(0x123456789abcdef0);
                  uint8_t fn_i32[16], fn_i64[16];
                  void* p_i32[3] = {&en, fn_i32, ed2};
                  void* p_i64[3] = {&en, fn_i64, ed2};
                  (void)memset(fn_i32, 0, sizeof(fn_i32));
                  (void)memcpy(fn_i32 + 4U, &sc32, 4U);
                  (void)memset(fn_i64, 0, sizeof(fn_i64));
                  (void)memcpy(fn_i64 + 8U, &sc64, 8U);
                  MF_TEST_REQUIRE(
                      cuLaunchKernel(k_lsh_i64, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bin,
                                     (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          (entries[5].value & UINT64_C(0xfff)) ==
                              (UINT64_C(9) | (UINT64_C(8) << 4U) | (UINT64_C(8) << 8U)) &&
                          cuLaunchKernel(k_rsh_au, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_i64,
                                         (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          (entries[5].value & UINT64_C(0x3fff)) ==
                              (UINT64_C(9) | (UINT64_C(8) << 4U) | (UINT64_C(9) << 8U) |
                               (UINT64_C(1) << 13U)) &&
                          entries[13].value == UINT64_C(0x9abcdef0) &&
                          entries[14].value == UINT64_C(0x12345678) &&
                          cuLaunchKernel(k_df_i32_bu, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0,
                                         p_i32, (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          (entries[5].value & UINT64_C(0x3fff)) ==
                              (UINT64_C(9) | (UINT64_C(4) << 4U) | (UINT64_C(10) << 8U) |
                               (UINT64_C(1) << 12U)) &&
                          entries[13].value == UINT64_C(7) &&
                          cuLaunchKernel(k_dt_i64_au, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0,
                                         p_i64, (void**)0) == CUDA_SUCCESS &&
                          mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                          (entries[5].value & UINT64_C(0x3fff)) ==
                              (UINT64_C(9) | (UINT64_C(8) << 4U) | (UINT64_C(11) << 8U) |
                               (UINT64_C(1) << 13U)),
                      425);
                }
              }
            }

            /* 426..427: nn.LSTM & nn.GRU fwd + bwd -> general-rnn-cell (variant 37, write_mask 0x07). */
            {
              CUfunction k_lstm_f = (CUfunction)0, k_lstm_b = (CUfunction)0;
              CUfunction k_gru_f = (CUfunction)0, k_gru_b = (CUfunction)0;
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(
                      &k_lstm_f, b112_mod,
                      "_ZN2at6native12_GLOBAL__N_117lstm_cell_forwardIffiEEvNS_4cuda6detail10TensorInfo"
                      "IfiEES5_S5_S5_S5_S5_S5_S5_ii") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_lstm_b, b112_mod,
                          "_ZN2at6native12_GLOBAL__N_118lstm_cell_backwardIffiEEvNS_4cuda6detail10"
                          "TensorInfoIfiEES5_S5_S5_S5_S5_S5_ii") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_gru_f, b112_mod,
                          "_ZN2at6native12_GLOBAL__N_116gru_cell_forwardIN3c104HalfEfiEEvNS_4cuda6"
                          "detail10TensorInfoIS3_iEES6_S6_S6_S6_S6_S6_ii") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_gru_b, b112_mod,
                          "_ZN2at6native12_GLOBAL__N_117gru_cell_backwardIN3c108BFloat16EflEEvNS_4"
                          "cuda6detail10TensorInfoIS3_lEES6_S6_S6_S6_ll") == CUDA_SUCCESS,
                  426);
              {
                /* Build i32 TensorInfos for B=4, H=16 (4H=64, 3H=48, 5H=80) */
                uint8_t ti_ig[216], ti_hg[216], ti_ib[216], ti_hb[216], ti_cx[216], ti_hy[216];
                uint8_t ti_cy[216], ti_ws[216], ti_null[216];
                uint32_t b4 = 4U, h16 = 16U, g4 = 64U, g3 = 48U, g5 = 80U, one = 1U;
                int32_t dm1_r = 1, dm2_r = 2;
                uint32_t hsz32 = 16U, tot32 = 64U;
                uint64_t rp_a = (uint64_t)d_116_a, rp_b = (uint64_t)d_116_b, rp_c = (uint64_t)d_116_c;
                uint64_t rp_d = (uint64_t)d_116_d, rp_e = (uint64_t)d_116_e, rp_f = (uint64_t)d_116_f;
                uint64_t rp_g = (uint64_t)d_116_g, rp_h = (uint64_t)d_116_h;
                (void)memset(ti_ig, 0, sizeof(ti_ig));
                (void)memset(ti_hg, 0, sizeof(ti_hg));
                (void)memset(ti_ib, 0, sizeof(ti_ib));
                (void)memset(ti_hb, 0, sizeof(ti_hb));
                (void)memset(ti_cx, 0, sizeof(ti_cx));
                (void)memset(ti_hy, 0, sizeof(ti_hy));
                (void)memset(ti_cy, 0, sizeof(ti_cy));
                (void)memset(ti_ws, 0, sizeof(ti_ws));
                (void)memset(ti_null, 0, sizeof(ti_null));
                /* ig/hg/ws: [4, 64] */
                (void)memcpy(ti_ig, &rp_d, 8U); (void)memcpy(ti_ig + 8U, &b4, 4U); (void)memcpy(ti_ig + 12U, &g4, 4U);
                (void)memcpy(ti_ig + 108U, &g4, 4U); (void)memcpy(ti_ig + 112U, &one, 4U); (void)memcpy(ti_ig + 208U, &dm2_r, 4U);
                (void)memcpy(ti_hg, &rp_e, 8U); (void)memcpy(ti_hg + 8U, &b4, 4U); (void)memcpy(ti_hg + 12U, &g4, 4U);
                (void)memcpy(ti_hg + 108U, &g4, 4U); (void)memcpy(ti_hg + 112U, &one, 4U); (void)memcpy(ti_hg + 208U, &dm2_r, 4U);
                (void)memcpy(ti_ws, &rp_c, 8U); (void)memcpy(ti_ws + 8U, &b4, 4U); (void)memcpy(ti_ws + 12U, &g4, 4U);
                (void)memcpy(ti_ws + 108U, &g4, 4U); (void)memcpy(ti_ws + 112U, &one, 4U); (void)memcpy(ti_ws + 208U, &dm2_r, 4U);
                /* ib/hb: [64] */
                (void)memcpy(ti_ib, &rp_g, 8U); (void)memcpy(ti_ib + 8U, &g4, 4U); (void)memcpy(ti_ib + 108U, &one, 4U); (void)memcpy(ti_ib + 208U, &dm1_r, 4U);
                (void)memcpy(ti_hb, &rp_h, 8U); (void)memcpy(ti_hb + 8U, &g4, 4U); (void)memcpy(ti_hb + 108U, &one, 4U); (void)memcpy(ti_hb + 208U, &dm1_r, 4U);
                /* cx/hy/cy: [4, 16] */
                (void)memcpy(ti_cx, &rp_f, 8U); (void)memcpy(ti_cx + 8U, &b4, 4U); (void)memcpy(ti_cx + 12U, &h16, 4U);
                (void)memcpy(ti_cx + 108U, &h16, 4U); (void)memcpy(ti_cx + 112U, &one, 4U); (void)memcpy(ti_cx + 208U, &dm2_r, 4U);
                (void)memcpy(ti_hy, &rp_a, 8U); (void)memcpy(ti_hy + 8U, &b4, 4U); (void)memcpy(ti_hy + 12U, &h16, 4U);
                (void)memcpy(ti_hy + 108U, &h16, 4U); (void)memcpy(ti_hy + 112U, &one, 4U); (void)memcpy(ti_hy + 208U, &dm2_r, 4U);
                (void)memcpy(ti_cy, &rp_b, 8U); (void)memcpy(ti_cy + 8U, &b4, 4U); (void)memcpy(ti_cy + 12U, &h16, 4U);
                (void)memcpy(ti_cy + 108U, &h16, 4U); (void)memcpy(ti_cy + 112U, &one, 4U); (void)memcpy(ti_cy + 208U, &dm2_r, 4U);
                void* plf[10] = {ti_ig, ti_hg, ti_ib, ti_hb, ti_cx, ti_hy, ti_cy, ti_ws, &hsz32, &tot32};
                /* lstm_bwd: [ws, grad_gates, cx, cy, grad_hy, grad_cy=NULL, grad_cx, hsz, tot] */
                void* plb_ok[9] = {ti_ws, ti_ig, ti_cx, ti_cy, ti_hy, ti_null, ti_hy, &hsz32, &tot32};
                /* gru_fwd: no bias, ig/hg [4,48], ws [4,80] */
                uint8_t ti_ig3[216], ti_hg3[216], ti_ws5[216];
                (void)memset(ti_ig3, 0, sizeof(ti_ig3));
                (void)memset(ti_hg3, 0, sizeof(ti_hg3));
                (void)memset(ti_ws5, 0, sizeof(ti_ws5));
                (void)memcpy(ti_ig3, &rp_d, 8U); (void)memcpy(ti_ig3 + 8U, &b4, 4U); (void)memcpy(ti_ig3 + 12U, &g3, 4U);
                (void)memcpy(ti_ig3 + 108U, &g3, 4U); (void)memcpy(ti_ig3 + 112U, &one, 4U); (void)memcpy(ti_ig3 + 208U, &dm2_r, 4U);
                (void)memcpy(ti_hg3, &rp_e, 8U); (void)memcpy(ti_hg3 + 8U, &b4, 4U); (void)memcpy(ti_hg3 + 12U, &g3, 4U);
                (void)memcpy(ti_hg3 + 108U, &g3, 4U); (void)memcpy(ti_hg3 + 112U, &one, 4U); (void)memcpy(ti_hg3 + 208U, &dm2_r, 4U);
                (void)memcpy(ti_ws5, &rp_c, 8U); (void)memcpy(ti_ws5 + 8U, &b4, 4U); (void)memcpy(ti_ws5 + 12U, &g5, 4U);
                (void)memcpy(ti_ws5 + 108U, &g5, 4U); (void)memcpy(ti_ws5 + 112U, &one, 4U); (void)memcpy(ti_ws5 + 208U, &dm2_r, 4U);
                void* pgf[9] = {ti_ig3, ti_hg3, ti_null, ti_null, ti_cx, ti_hy, ti_ws5, &hsz32, &tot32};
                /* gru_bwd: i64 TensorInfos (416 bytes), bf16 */
                uint8_t ti64_ghy[416], ti64_ws[416], ti64_gig[416], ti64_ghg[416], ti64_ghx[416];
                uint64_t b4_64 = 4U, h16_64 = 16U, g3_64 = 48U, g5_64 = 80U, one_64 = 1U;
                uint64_t hsz64 = 16U, tot64 = 64U;
                (void)memset(ti64_ghy, 0, sizeof(ti64_ghy));
                (void)memset(ti64_ws, 0, sizeof(ti64_ws));
                (void)memset(ti64_gig, 0, sizeof(ti64_gig));
                (void)memset(ti64_ghg, 0, sizeof(ti64_ghg));
                (void)memset(ti64_ghx, 0, sizeof(ti64_ghx));
                (void)memcpy(ti64_ghy, &rp_d, 8U); (void)memcpy(ti64_ghy + 8U, &b4_64, 8U); (void)memcpy(ti64_ghy + 16U, &h16_64, 8U);
                (void)memcpy(ti64_ghy + 208U, &h16_64, 8U); (void)memcpy(ti64_ghy + 216U, &one_64, 8U); (void)memcpy(ti64_ghy + 408U, &dm2_r, 4U);
                (void)memcpy(ti64_ws, &rp_e, 8U); (void)memcpy(ti64_ws + 8U, &b4_64, 8U); (void)memcpy(ti64_ws + 16U, &g5_64, 8U);
                (void)memcpy(ti64_ws + 208U, &g5_64, 8U); (void)memcpy(ti64_ws + 216U, &one_64, 8U); (void)memcpy(ti64_ws + 408U, &dm2_r, 4U);
                (void)memcpy(ti64_gig, &rp_a, 8U); (void)memcpy(ti64_gig + 8U, &b4_64, 8U); (void)memcpy(ti64_gig + 16U, &g3_64, 8U);
                (void)memcpy(ti64_gig + 208U, &g3_64, 8U); (void)memcpy(ti64_gig + 216U, &one_64, 8U); (void)memcpy(ti64_gig + 408U, &dm2_r, 4U);
                (void)memcpy(ti64_ghg, &rp_b, 8U); (void)memcpy(ti64_ghg + 8U, &b4_64, 8U); (void)memcpy(ti64_ghg + 16U, &g3_64, 8U);
                (void)memcpy(ti64_ghg + 208U, &g3_64, 8U); (void)memcpy(ti64_ghg + 216U, &one_64, 8U); (void)memcpy(ti64_ghg + 408U, &dm2_r, 4U);
                (void)memcpy(ti64_ghx, &rp_c, 8U); (void)memcpy(ti64_ghx + 8U, &b4_64, 8U); (void)memcpy(ti64_ghx + 16U, &h16_64, 8U);
                (void)memcpy(ti64_ghx + 208U, &h16_64, 8U); (void)memcpy(ti64_ghx + 216U, &one_64, 8U); (void)memcpy(ti64_ghx + 408U, &dm2_r, 4U);
                /* gru_bwd: [grad_ig, grad_hg, grad_hy, grad_hx, ws, hsz, tot] */
                void* pgb_r[7] = {ti64_gig, ti64_ghg, ti64_ghy, ti64_ghx, ti64_ws, &hsz64, &tot64};
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_lstm_f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, plf,
                                   (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[8].value == UINT64_C(64) &&
                        entries[9].value == ((UINT64_C(1) << 4U) | (UINT64_C(1) << 7U)) &&
                        entries[10].value == UINT64_C(4) && entries[11].value == UINT64_C(16) &&
                        entries[12].value == UINT64_C(64) && entries[15].value == UINT64_C(64) &&
                        (entries[0].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                        (entries[1].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                        (entries[2].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                        (entries[3].flags & MF_ARGUMENT_BUFFER_WRITE) == UINT32_C(0) &&
                        cuLaunchKernel(k_lstm_b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, plb_ok,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[9].value == ((UINT64_C(1) << 2U) | (UINT64_C(1) << 5U)) &&
                        cuLaunchKernel(k_gru_f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, pgf,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[9].value ==
                            (UINT64_C(2) | (UINT64_C(2) << 2U) | (UINT64_C(1) << 7U)) &&
                        entries[12].value == UINT64_C(48) && entries[15].value == UINT64_C(80) &&
                        cuLaunchKernel(k_gru_b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, pgb_r,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[9].value ==
                            (UINT64_C(1) | (UINT64_C(3) << 2U) | (UINT64_C(1) << 5U)) &&
                        entries[10].value == UINT64_C(4) && entries[11].value == UINT64_C(16),
                    427);
              }
            }

            /* 428..429: torch.kthvalue & torch.median / nanmedian -> general-topk (bits 9/10/11). */
            {
              CUfunction k_kth = (CUfunction)0, k_med = (CUfunction)0;
              uint8_t ti_in[216], ti_val[216], ti_idx[216];
              uint64_t p_in = (uint64_t)d_116_c, p_val = (uint64_t)d_116_a, p_idx = (uint64_t)d_116_b;
              uint32_t sz_in[2] = {4U, 1U}, st_in[2] = {16U, 1U};
              uint32_t sz_out[2] = {4U, 1U}, st_out[2] = {1U, 1U};
              int32_t dm2_k = 2;
              uint32_t ns4 = 4U, n16 = 16U, k5 = 5U, inn1 = 1U;
              uint8_t ign_nan = UINT8_C(1);
              void* pk[7] = {ti_in, &ns4, &n16, &k5, &inn1, ti_val, ti_idx};
              void* pm[7] = {ti_val, ti_idx, ti_in, &inn1, &ns4, &n16, &ign_nan};
              (void)memset(ti_in, 0, sizeof(ti_in));
              (void)memset(ti_val, 0, sizeof(ti_val));
              (void)memset(ti_idx, 0, sizeof(ti_idx));
              (void)memcpy(ti_in, &p_in, 8U); (void)memcpy(ti_in + 8U, sz_in, 8U);
              (void)memcpy(ti_in + 108U, st_in, 8U); (void)memcpy(ti_in + 208U, &dm2_k, 4U);
              (void)memcpy(ti_val, &p_val, 8U); (void)memcpy(ti_val + 8U, sz_out, 8U);
              (void)memcpy(ti_val + 108U, st_out, 8U); (void)memcpy(ti_val + 208U, &dm2_k, 4U);
              (void)memcpy(ti_idx, &p_idx, 8U); (void)memcpy(ti_idx + 8U, sz_out, 8U);
              (void)memcpy(ti_idx + 108U, st_out, 8U); (void)memcpy(ti_idx + 208U, &dm2_k, 4U);
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(
                      &k_kth, b112_mod,
                      "_ZN2at6native14gatherKthValueIfiLi2EEEvNS_4cuda6detail10TensorInfoIKfiEE"
                      "iiiiNS4_IfiEENS4_IliEE") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_med, b112_mod,
                          "_ZN2at6native12gatherMedianIfjLi2EEEvNS_4cuda6detail10TensorInfoIfjEE"
                          "NS4_IljEENS4_IKfjEEjjjb") == CUDA_SUCCESS &&
                      cuLaunchKernel(k_kth, 4U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, pk,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[3].value == UINT64_C(4) &&
                      entries[4].value == ((UINT64_C(1) << 5U) | (UINT64_C(1) << 9U)) &&
                      entries[5].value == UINT64_C(16) && entries[6].value == UINT64_C(5) &&
                      hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1) &&
                      cuLaunchKernel(k_med, 4U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, pm,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[4].value == ((UINT64_C(1) << 5U) | (UINT64_C(1) << 9U) |
                                           (UINT64_C(1) << 10U) | (UINT64_C(1) << 11U)) &&
                      entries[6].value == UINT64_C(8),
                  428);
            }

            /* 429: scatter_reduce_ (ReduceMultiply/ReduceMaximum) & index_reduce_ (ReduceMinimum). */
            {
              CUfunction k_sr_mul = (CUfunction)0, k_sr_max = (CUfunction)0, k_ir_min = (CUfunction)0;
              uint8_t sg_cl[704];
              int32_t n_sg = 12, d_sg = 2;
              uint32_t sz_s0 = 3U, sz_s1 = 4U;
              uint32_t st_s0[3] = {0U, 4U, 8U};
              uint32_t st_s1[3] = {16U, 12U, 24U};
              uint64_t idx_p = (uint64_t)d_116_c, dst_p = (uint64_t)d_116_a, src_p = (uint64_t)d_116_b;
              int64_t idx_sz = 4, idx_st = 1, self_n = 16;
              void* p_sg[2] = {&n_sg, sg_cl};
              (void)memset(sg_cl, 0, sizeof(sg_cl));
              (void)memcpy(sg_cl, &d_sg, 4U);
              (void)memcpy(sg_cl + 4U, &sz_s0, 4U);
              (void)memcpy(sg_cl + 16U, &sz_s1, 4U);
              (void)memcpy(sg_cl + 304U, st_s0, sizeof(st_s0));
              (void)memcpy(sg_cl + 316U, st_s1, sizeof(st_s1));
              (void)memcpy(sg_cl + 608U, &idx_p, 8U);
              (void)memcpy(sg_cl + 616U, &idx_sz, 8U);
              (void)memcpy(sg_cl + 632U, &dst_p, 8U);
              (void)memcpy(sg_cl + 640U, &idx_st, 8U);
              (void)memcpy(sg_cl + 648U, &self_n, 8U);
              (void)memcpy(sg_cl + 656U, &src_p, 8U);
              /* index_reduce_ ReduceMinimum (SmallIndex) */
              uint8_t ti_dst[216], ti_src[216], ti_ix[216];
              uint32_t ds2[2] = {4U, 4U}, ss2[2] = {2U, 4U}, is1 = 2U, st4 = 4U, st1 = 1U;
              int32_t dm1_ir = 1, dm2_ir = 2, add_dim = 0;
              uint32_t inner4 = 4U, dummy_i = 0U;
              int64_t dst_dim4 = 4;
              float alpha1 = 1.0f;
              uint8_t red_dummy = 0U;
              void* p_ir[10] = {ti_dst, ti_src, ti_ix, &add_dim, &add_dim, &inner4, &dst_dim4,
                                &dummy_i, &red_dummy, &alpha1};
              (void)memset(ti_dst, 0, sizeof(ti_dst));
              (void)memset(ti_src, 0, sizeof(ti_src));
              (void)memset(ti_ix, 0, sizeof(ti_ix));
              (void)memcpy(ti_dst, &dst_p, 8U); (void)memcpy(ti_dst + 8U, ds2, 8U);
              (void)memcpy(ti_dst + 108U, &st4, 4U); (void)memcpy(ti_dst + 112U, &st1, 4U); (void)memcpy(ti_dst + 208U, &dm2_ir, 4U);
              (void)memcpy(ti_src, &src_p, 8U); (void)memcpy(ti_src + 8U, ss2, 8U);
              (void)memcpy(ti_src + 108U, &st4, 4U); (void)memcpy(ti_src + 112U, &st1, 4U); (void)memcpy(ti_src + 208U, &dm2_ir, 4U);
              (void)memcpy(ti_ix, &idx_p, 8U); (void)memcpy(ti_ix + 8U, &is1, 4U);
              (void)memcpy(ti_ix + 108U, &st1, 4U); (void)memcpy(ti_ix + 208U, &dm1_ir, 4U);
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(
                      &k_sr_mul, b112_mod,
                      "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi4EZNS0_36_cuda_"
                      "scatter_gather_internal_kernelILb1EflEclI14ReduceMultiplyEEvRNS_14Tensor"
                      "IteratorElT_E_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_sr_max, b112_mod,
                          "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi4EZNS0_36_"
                          "cuda_scatter_gather_internal_kernelILb1EflEclI13ReduceMaximumEEvRNS_14"
                          "TensorIteratorElT_E_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_ir_min, b112_mod,
                          "_ZN2at6native20indexFuncSmallIndexIfljLi2ELi2ELi1E13ReduceMinimumEEvNS_"
                          "4cuda6detail10TensorInfoIfjEES6_NS5_IljEEiijlbS1_f") == CUDA_SUCCESS &&
                      cuLaunchKernel(k_sr_mul, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_sg,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      ((entries[5].value >> 9U) & UINT64_C(7)) == UINT64_C(1) &&
                      cuLaunchKernel(k_sr_max, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_sg,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      ((entries[5].value >> 9U) & UINT64_C(7)) == UINT64_C(2) &&
                      cuLaunchKernel(k_ir_min, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ir,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      ((entries[5].value >> 9U) & UINT64_C(7)) == UINT64_C(3),
                  429);
            }

            /* 430: torch.cdist (L2/L1/Linf/L0/general-p, f32 & f16) -> general-cdist (variant 38). */
            {
              CUfunction k_cd_l2 = (CUfunction)0, k_cd_p = (CUfunction)0, k_cd_h1 = (CUfunction)0;
              uint64_t p_out = (uint64_t)d_116_a, p_x1 = (uint64_t)d_116_b, p_x2 = (uint64_t)d_116_c;
              float pf3 = 3.0f, inv3 = 1.0f / 3.0f;
              uint32_t pf3_u = 0U, inv3_u = 0U;
              uint16_t p1_h = UINT16_C(0x3c00); /* 1.0f in f16 */
              int64_t r2 = 5, r1 = 4, m_d = 8, r_sz = 20, l_sz = 40; /* B=2, P=4, R=5, M=8 */
              void* p_cd[9] = {&p_out, &p_x1, &p_x2, &pf3, &r2, &r1, &m_d, &r_sz, &l_sz};
              void* p_cdh[9] = {&p_out, &p_x1, &p_x2, &p1_h, &r2, &r1, &m_d, &r_sz, &l_sz};
              (void)memcpy(&pf3_u, &pf3, 4U);
              (void)memcpy(&inv3_u, &inv3, 4U);
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(
                      &k_cd_l2, b112_mod,
                      "_ZN2at6native22cdist_kernel_cuda_implIfNS0_5distsIfE3twoEEEvPT_PKS4_S7_S4_"
                      "lllll") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_cd_p, b112_mod,
                          "_ZN2at6native22cdist_kernel_cuda_implIfNS0_5distsIfE1pEEEvPT_PKS4_S7_S4_"
                          "lllll") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_cd_h1, b112_mod,
                          "_ZN2at6native22cdist_kernel_cuda_implIN3c104HalfENS0_5distsIS3_E3oneEEEv"
                          "PT_PKS6_S9_S6_lllll") == CUDA_SUCCESS &&
                      cuLaunchKernel(k_cd_l2, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_cd,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[4].value == UINT64_C(40) && entries[5].value == UINT64_C(0) &&
                      entries[6].value == UINT64_C(4) && entries[7].value == UINT64_C(5) &&
                      entries[8].value == UINT64_C(8) &&
                      cuLaunchKernel(k_cd_p, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_cd,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[5].value == (UINT64_C(4) << 2U) &&
                      entries[9].value == (uint64_t)pf3_u &&
                      entries[10].value == (uint64_t)inv3_u &&
                      cuLaunchKernel(k_cd_h1, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_cdh,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[5].value == (UINT64_C(2) | (UINT64_C(1) << 2U)),
                  430);
            }

            /* 431: nn.EmbeddingBag (sum_mean with include_last_offset + padding_idx + 2D NULL offsets
               + per_sample_weights reject + max f16/i32) -> general-index mode 10. */
            {
              CUfunction k_eb_sm = (CUfunction)0, k_eb_max = (CUfunction)0;
              CUdeviceptr d_off_exact = (CUdeviceptr)0;
              MF_TEST_REQUIRE(
                  cuMemAlloc_v2(&d_off_exact, (size_t)40) == CUDA_SUCCESS && /* 5 * 8B = (B+1)*8B */
                      cuModuleGetFunction(
                          &k_eb_sm, b112_mod,
                          "_ZN2at6native40EmbeddingBag_updateOutputKernel_sum_meanIflEEvPKT0_S4_"
                          "PKT_PS5_PS2_llllliS7_S6_lT0_l") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_eb_max, b112_mod,
                          "_ZN2at6native35EmbeddingBag_updateOutputKernel_maxIN3c104HalfEiEEvPKT0_"
                          "S5_PKT_PS6_PS3_lllllS8_S8_T0_l") == CUDA_SUCCESS,
                  431);
              {
                uint64_t p_idx = (uint64_t)d_116_c, p_off = (uint64_t)d_off_exact;
                uint64_t p_w = (uint64_t)d_116_b, p_out = (uint64_t)d_116_a;
                uint64_t p_o2b = (uint64_t)d_116_d, p_bs = (uint64_t)d_116_e;
                uint64_t p_null = UINT64_C(0), p_psw_bad = (uint64_t)d_116_f;
                int64_t num_idx = 12, num_bags = 4, feat = 8, ws0 = 8, ws1 = 1;
                int64_t psw_st = 1, pad64 = 2, num_w = 16;
                int32_t m_mean = 1, pad32 = -1;
                void* p_sm[16] = {&p_idx, &p_off, &p_w, &p_out, &p_o2b, &num_idx, &num_bags,
                                  &feat, &ws0, &ws1, &m_mean, &p_bs, &p_null, &psw_st, &pad64,
                                  &num_w};
                void* p_sm_2d[16] = {&p_idx, &p_null, &p_w, &p_out, &p_o2b, &num_idx, &num_bags,
                                     &feat, &ws0, &ws1, &m_mean, &p_bs, &p_null, &psw_st, &pad64,
                                     &num_w};
                void* p_sm_bad[16] = {&p_idx, &p_off, &p_w, &p_out, &p_o2b, &num_idx, &num_bags,
                                      &feat, &ws0, &ws1, &m_mean, &p_bs, &p_psw_bad, &psw_st,
                                      &pad64, &num_w};
                uint64_t p_mi_null = UINT64_C(0);
                void* p_mx[14] = {&p_idx, &p_off, &p_w, &p_out, &p_o2b, &num_idx, &num_bags,
                                  &feat, &ws0, &ws1, &p_bs, &p_bs, &pad32, &num_w};
                void* p_mx_nomi[14] = {&p_idx, &p_off, &p_w, &p_out, &p_o2b, &num_idx, &num_bags,
                                       &feat, &ws0, &ws1, &p_bs, &p_mi_null, &pad32, &num_w};
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_eb_sm, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_sm,
                                   (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[4].value == UINT64_C(32) &&
                        entries[5].value == ((UINT64_C(2) << 2U) | (UINT64_C(1) << 8U) |
                                             (UINT64_C(1) << 9U) | (UINT64_C(1) << 12U)) &&
                        entries[10].value == UINT64_C(2) && entries[11].value == UINT64_C(0) &&
                        cuLaunchKernel(k_eb_sm, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_sm_2d,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[11].value == UINT64_C(1) && entries[12].value == UINT64_C(3) &&
                        cuLaunchKernel(k_eb_sm, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_sm_bad,
                                       (void**)0) == CUDA_ERROR_NOT_SUPPORTED &&
                        cuLaunchKernel(k_eb_max, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_mx_nomi,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(2) | (UINT64_C(2) << 2U) |
                                             (UINT64_C(1) << 5U) | (UINT64_C(1) << 8U) |
                                             (UINT64_C(2) << 9U)) &&
                        cuLaunchKernel(k_eb_max, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_mx,
                                       (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(2) | (UINT64_C(2) << 2U) |
                                             (UINT64_C(1) << 5U) | (UINT64_C(1) << 8U) |
                                             (UINT64_C(3) << 9U)) &&
                        cuMemFree_v2(d_off_exact) == CUDA_SUCCESS,
                    432);
              }
            }

            /* 433: F.interpolate(mode="bicubic") fwd/bwd (modes 15 & 16) + F.grid_sample (mode 17). */
            {
              CUfunction k_bc_f = (CUfunction)0, k_bc_b = (CUfunction)0, k_gs = (CUfunction)0;
              uint8_t pta_in[72], pta_out[72];
              uint64_t p_in = (uint64_t)d_116_b, p_out = (uint64_t)d_116_a, p_grid = (uint64_t)d_116_c;
              int32_t n_bc = 16;
              float rh = 0.5f, rw = 0.5f;
              uint8_t ac1 = UINT8_C(1);
              int64_t sz_in[4] = {1, 2, 4, 4}, st_in[4] = {32, 16, 4, 1};
              int64_t sz_out[4] = {1, 2, 8, 8}, st_out[4] = {128, 64, 8, 1};
              void* p_bc[6] = {&n_bc, &rh, &rw, &ac1, pta_in, pta_out};
              (void)memset(pta_in, 0, sizeof(pta_in));
              (void)memset(pta_out, 0, sizeof(pta_out));
              (void)memcpy(pta_in, &p_in, 8U); (void)memcpy(pta_in + 8U, sz_in, 32U); (void)memcpy(pta_in + 40U, st_in, 32U);
              (void)memcpy(pta_out, &p_out, 8U); (void)memcpy(pta_out + 8U, sz_out, 32U); (void)memcpy(pta_out + 40U, st_out, 32U);
              /* grid_sampler_2d_kernel: TensorInfo<f32, i32> */
              uint8_t ti_gin[216], ti_ggr[216], ti_gout[216];
              uint32_t gsz_in[4] = {1U, 2U, 4U, 4U}, gst_in[4] = {32U, 16U, 4U, 1U};
              uint32_t gsz_gr[4] = {1U, 6U, 6U, 2U}, gst_gr[4] = {72U, 12U, 2U, 1U};
              uint32_t gsz_out[4] = {1U, 2U, 6U, 6U}, gst_out[4] = {72U, 36U, 6U, 1U};
              int32_t d4 = 4, nth = 36, interp2 = 2, pad1 = 1;
              void* p_gs[7] = {&nth, ti_gin, ti_ggr, ti_gout, &interp2, &pad1, &ac1};
              (void)memset(ti_gin, 0, sizeof(ti_gin));
              (void)memset(ti_ggr, 0, sizeof(ti_ggr));
              (void)memset(ti_gout, 0, sizeof(ti_gout));
              (void)memcpy(ti_gin, &p_in, 8U); (void)memcpy(ti_gin + 8U, gsz_in, 16U); (void)memcpy(ti_gin + 108U, gst_in, 16U); (void)memcpy(ti_gin + 208U, &d4, 4U);
              (void)memcpy(ti_ggr, &p_grid, 8U); (void)memcpy(ti_ggr + 8U, gsz_gr, 16U); (void)memcpy(ti_ggr + 108U, gst_gr, 16U); (void)memcpy(ti_ggr + 208U, &d4, 4U);
              (void)memcpy(ti_gout, &p_out, 8U); (void)memcpy(ti_gout + 8U, gsz_out, 16U); (void)memcpy(ti_gout + 108U, gst_out, 16U); (void)memcpy(ti_gout + 208U, &d4, 4U);
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(
                      &k_bc_f, b112_mod,
                      "_ZN2at6native28upsample_bicubic2d_out_frameIfEEviffbNS_25PackedTensor"
                      "Accessor64IKfLm4ENS_19DefaultPtrTraitsElEENS2_IfLm4ES4_lEE") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_bc_b, b112_mod,
                          "_ZN2at6native37upsample_bicubic2d_backward_out_frameIN3c104HalfEEEviffb"
                          "NS_25PackedTensorAccessor64IS2_Lm4ENS_19DefaultPtrTraitsElEENS3_IKS2_Lm4E"
                          "S5_lEE") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_gs, b112_mod,
                          "_ZN2at6native22grid_sampler_2d_kernelIfiEEviNS_4cuda6detail10TensorInfo"
                          "IKfiEES5_NS4_IfiEEiib") == CUDA_SUCCESS &&
                      cuLaunchKernel(k_bc_f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bc,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[4].value == UINT64_C(128) &&
                      entries[5].value == ((UINT64_C(15) << 2U) | (UINT64_C(1) << 6U)) &&
                      cuLaunchKernel(k_bc_b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bc,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[4].value == UINT64_C(32) &&
                      entries[5].value ==
                          (UINT64_C(2) | (UINT64_C(1) << 10U) | (UINT64_C(1) << 6U)) &&
                      cuLaunchKernel(k_gs, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_gs,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[4].value == UINT64_C(72) &&
                      entries[5].value == ((UINT64_C(1) << 2U) | (UINT64_C(1) << 10U) |
                                           (UINT64_C(1) << 6U) | (UINT64_C(2) << 7U) |
                                           (UINT64_C(1) << 11U)) &&
                      entries[6].value == UINT64_C(1) && entries[7].value == UINT64_C(2) &&
                      entries[8].value == UINT64_C(4) && entries[10].value == UINT64_C(6),
                  433);
            }

            /* 434: torch.index_put_ (1-index f32 & 2-index f16/bf16 OpaqueType<2> with packed_sz)
               -> general-index mode 11 ((3<<2)|(1<<8)). */
            {
              CUfunction k_ip4 = (CUfunction)0, k_ip2 = (CUfunction)0;
              uint8_t ip_cl[1240];
              int64_t ip_n = INT64_C(16);
              int32_t dm2_ip = 2, nidx1 = 1, nidx2 = 2;
              uint32_t s0 = 4U, s1 = 4U;
              uint32_t st_0[3] = {4U, 4U, 0U};  /* inner col dim: 4B self, 4B vals, 0B idx */
              uint32_t st_1[3] = {0U, 16U, 8U}; /* outer idx dim: 0B self, 16B vals, 8B idx */
              uint64_t p_out = (uint64_t)d_116_a, p_in = (uint64_t)d_116_b;
              uint64_t p_i0 = (uint64_t)d_116_c, p_i1 = (uint64_t)d_116_d;
              int64_t isz0 = 8, isz1 = 6;
              int64_t ist0 = 16, ist1 = 2;
              void* p_ip[2] = {&ip_n, ip_cl};
              (void)memset(ip_cl, 0, sizeof(ip_cl));
              (void)memcpy(ip_cl, &dm2_ip, 4U);
              (void)memcpy(ip_cl + 4U, &s0, 4U);
              (void)memcpy(ip_cl + 16U, &s1, 4U);
              (void)memcpy(ip_cl + 304U, st_0, sizeof(st_0));
              (void)memcpy(ip_cl + 316U, st_1, sizeof(st_1));
              (void)memcpy(ip_cl + 608U, &p_out, 8U);
              (void)memcpy(ip_cl + 616U, &p_in, 8U);
              (void)memcpy(ip_cl + 624U, &nidx1, 4U);
              (void)memcpy(ip_cl + 632U, &p_i0, 8U);
              (void)memcpy(ip_cl + 832U, &isz0, 8U);
              (void)memcpy(ip_cl + 1032U, &ist0, 8U);
              MF_TEST_REQUIRE(
                  cuModuleGetFunction(
                      &k_ip4, b112_mod,
                      "_ZN2at6native24index_elementwise_kernelILi128ELi4EZNS0_21index_put_kernel_"
                      "implINS_6detail10OpaqueTypeILi4EEEEEvRNS_14TensorIteratorEN3c108ArrayRefIlE"
                      "SA_EUliE_EEvlT1_") == CUDA_SUCCESS &&
                      cuModuleGetFunction(
                          &k_ip2, b112_mod,
                          "_ZN2at6native24index_elementwise_kernelILi128ELi4EZNS0_21index_put_"
                          "kernel_implINS_6detail10OpaqueTypeILi2EEEEEvRNS_14TensorIteratorEN3c108"
                          "ArrayRefIlESA_EUliE_EEvlT1_") == CUDA_SUCCESS &&
                      cuLaunchKernel(k_ip4, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ip,
                                     (void**)0) == CUDA_SUCCESS &&
                      mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                      entries[4].value == UINT64_C(16) &&
                      entries[5].value == ((UINT64_C(3) << 2U) | (UINT64_C(1) << 8U)) &&
                      entries[6].value == UINT64_C(4) && entries[7].value == UINT64_C(2) &&
                      entries[8].value == UINT64_C(2) && entries[12].value == UINT64_C(1) &&
                      entries[13].value == UINT64_C(8) && entries[14].value == UINT64_C(8) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_READ) != UINT32_C(0) &&
                      (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
                  434);
              /* 2-index OpaqueType<2>: packed_sz (bit12) & num_idx_is_2 (bit9) */
              {
                int32_t d1 = 1;
                uint32_t n16 = 16U;
                uint32_t st2_0[3] = {0U, 2U, 8U};
                ist0 = 12; /* 6 * 2B = 12B -> 6 u16 */
                ist1 = 2;  /* 2B -> 1 u16 */
                (void)memcpy(ip_cl, &d1, 4U);
                (void)memcpy(ip_cl + 4U, &n16, 4U);
                (void)memcpy(ip_cl + 304U, st2_0, sizeof(st2_0));
                (void)memcpy(ip_cl + 624U, &nidx2, 4U);
                (void)memcpy(ip_cl + 640U, &p_i1, 8U);
                (void)memcpy(ip_cl + 840U, &isz1, 8U);
                (void)memcpy(ip_cl + 1032U, &ist0, 8U);
                (void)memcpy(ip_cl + 1040U, &ist1, 8U);
                MF_TEST_REQUIRE(
                    cuLaunchKernel(k_ip2, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ip,
                                   (void**)0) == CUDA_SUCCESS &&
                        mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                        entries[5].value == (UINT64_C(1) | (UINT64_C(3) << 2U) |
                                             (UINT64_C(1) << 8U) | (UINT64_C(1) << 9U) |
                                             (UINT64_C(1) << 12U)) &&
                        entries[13].value == (UINT64_C(8) | (UINT64_C(6) << 16U)) &&
                        entries[14].value == UINT64_C(6) && entries[15].value == UINT64_C(1),
                    435);
              }
            }

            MF_TEST_REQUIRE(
                cuMemFree_v2(d_116_h) == CUDA_SUCCESS && cuMemFree_v2(d_116_g) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_116_f) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_116_e) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_116_d) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_116_c) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_116_b) == CUDA_SUCCESS &&
                    cuMemFree_v2(d_116_a) == CUDA_SUCCESS,
                436);
          }
        }
      }
    }

    MF_TEST_REQUIRE(cuLibraryUnload(b112_lib) == CUDA_SUCCESS &&
                        cuMemFree_v2(b_buf3) == CUDA_SUCCESS &&
                        cuMemFree_v2(b_buf2) == CUDA_SUCCESS &&
                        cuMemFree_v2(b_buf1) == CUDA_SUCCESS &&
                        cuMemFree_v2(b_buf0) == CUDA_SUCCESS &&
                        cuCtxDestroy_v2(context) == CUDA_SUCCESS,
                    252);
    context = (CUcontext)0;
  }

  /* Batch 117: O(1) memory_addr_hash + argument_cache_hash + >128 function teardown,
     alignment-safe vec4/vec8 fast paths, F16/BF16 1x1xK GEMM, BatchNorm 0-stride backward,
     and Batch 117 PyTorch 2.11+cu126 ops (i64/i32 remainder/fmod, non-bool nonzero + write_indices,
     masked_select + masked_scatter_, i64 topk/sort/max/argmax, index_put_ accumulate/deterministic,
     index_copy_/index_fill_/take/put_, bincount, multinomial, linear1d interpolate, cross). */
  {
    CUlibrary b117_lib = (CUlibrary)0;
    CUmodule b117_mod = (CUmodule)0;
    CUdeviceptr d_a = (CUdeviceptr)0, d_b = (CUdeviceptr)0;
    CUdeviceptr d_c = (CUdeviceptr)0, d_d = (CUdeviceptr)0;
    CUdeviceptr d_idx0 = (CUdeviceptr)0, d_idx1 = (CUdeviceptr)0;
    mf_argument_block_header_v1 hdr = {0};
    mf_argument_entry_v1 entries[16];
    mf_argument_block_header_v1 prev_hdr = {0};
    mf_argument_entry_v1 prev_entries[16];
    MF_TEST_REQUIRE(
        cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_a, (size_t)8192) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_b, (size_t)8192) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_c, (size_t)8192) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_d, (size_t)8192) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_idx0, (size_t)8192) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_idx1, (size_t)8192) == CUDA_SUCCESS &&
            cuLibraryLoadData(&b117_lib, ".version 9.0\n", (CUjit_option*)0, (void**)0,
                              UINT32_C(0), (CUjit_option*)0, (void**)0, UINT32_C(0)) ==
                CUDA_SUCCESS &&
            cuLibraryGetModule(&b117_mod, b117_lib) == CUDA_SUCCESS,
        437);

    /* 437b: O(1) memory_addr_hash alloc/free/reuse, interior sub-slice fallback, argument_cache_hash
       warm hit, and >128 function registration + teardown. */
    {
      CUdeviceptr pool[160];
      CUfunction fn_pool[140];
      CUfunction fn_add_h = (CUfunction)0;
      uint32_t pi = UINT32_C(0);
      for (pi = UINT32_C(0); pi < UINT32_C(160); ++pi) {
        pool[pi] = (CUdeviceptr)0;
        MF_TEST_REQUIRE(cuMemAlloc_v2(&pool[pi], (size_t)256) == CUDA_SUCCESS, 437);
      }
      for (pi = UINT32_C(0); pi < UINT32_C(80); ++pi) {
        MF_TEST_REQUIRE(cuMemFree_v2(pool[pi * UINT32_C(2)]) == CUDA_SUCCESS, 437);
        pool[pi * UINT32_C(2)] = (CUdeviceptr)0;
      }
      for (pi = UINT32_C(0); pi < UINT32_C(80); ++pi) {
        MF_TEST_REQUIRE(cuMemAlloc_v2(&pool[pi * UINT32_C(2)], (size_t)256) == CUDA_SUCCESS, 437);
      }
      for (pi = UINT32_C(0); pi < UINT32_C(140); ++pi) {
        char fname[96];
        (void)snprintf(fname, sizeof(fname),
                       "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_15exp_kernel_cuda"
                       "_%uEEUlfE_St5arrayIPcLm2EEEEviT0_T1_",
                       (unsigned)pi);
        MF_TEST_REQUIRE(cuModuleGetFunction(&fn_pool[pi], b117_mod, fname) == CUDA_SUCCESS, 437);
      }
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_add_h, b117_mod,
              "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_15CUDAFunctor_addIfEESt5arrayIPcLm3EEEEviT0_T1_") ==
              CUDA_SUCCESS,
          437);
      uint32_t n16 = UINT32_C(16);
      float alpha1 = 1.0f;
      /* Base-pointer launch (memory_addr_hash hit) -> repeat hits argument_cache_hash! */
      void* p_base[3] = {(void*)(uintptr_t)pool[159], (void*)(uintptr_t)pool[158],
                         (void*)(uintptr_t)pool[157]};
      void* k_base[3] = {&n16, &alpha1, p_base};
      /* Interior sub-slice (+16B) exercises linear fallback after memory_addr_hash miss. */
      void* p_sub[3] = {(void*)(uintptr_t)(pool[159] + UINT64_C(16)),
                        (void*)(uintptr_t)(pool[158] + UINT64_C(16)),
                        (void*)(uintptr_t)(pool[157] + UINT64_C(16))};
      void* k_sub[3] = {&n16, &alpha1, p_sub};
      const uint32_t reg_before =
          atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_add_h, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, k_base,
                         (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_add_h, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, k_base,
                             (void**)0) == CUDA_SUCCESS &&
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                      reg_before ==
                  UINT32_C(1) &&
              cuLaunchKernel(fn_add_h, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, k_sub,
                             (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
          437);
      for (pi = UINT32_C(0); pi < UINT32_C(160); ++pi) {
        MF_TEST_REQUIRE(cuMemFree_v2(pool[pi]) == CUDA_SUCCESS, 437);
      }
    }

    /* 438: Alignment-safe vec4/vec8 fast paths across cast/strided-copy/elem-f16/bwd-elem/gelu
       + F16/BF16 1x1x16 GEMM (while keeping 3x3x3 rejected). */
    {
      CUfunction fn_cast_to16 = (CUfunction)0, fn_copy_u32 = (CUfunction)0;
      CUfunction fn_elem_f16 = (CUfunction)0, fn_gemm_f16 = (CUfunction)0;
      CUmodule gm_f16 = (CUmodule)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_cast_to16, b117_mod,
              "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_24float16_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlfE_St5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_copy_u32, b117_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastIZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEEUlfE_EEvS4_RKT_EUlvE_EEviT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_elem_f16, b117_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_15CUDAFunctor_addIN3c104HalfEEESt5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS,
          438);
      /* cast-f32-to-16b: 16B aligned n=16 -> bit 2 (0x4 vec8); dst +8B n=12 -> bit 1 (0x2 vec4);
         n=10 -> scalar. */
      uint32_t n16 = UINT32_C(16), n18 = UINT32_C(18), z0 = UINT32_C(0);
      uint32_t n12 = UINT32_C(12), n10 = UINT32_C(10);
      void* cp_al[2] = {(void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b};
      void* cp_8b[2] = {(void*)(uintptr_t)(d_a + UINT64_C(8)), (void*)(uintptr_t)d_b};
      void* p_cp_al[3] = {&n16, &z0, cp_al};
      void* p_cp_8b_12[3] = {&n12, &z0, cp_8b};
      void* p_cp_10[3] = {&n10, &z0, cp_al};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_cast_to16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cp_al,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[3].value & UINT64_C(0x6)) == UINT64_C(0x4) &&
              cuLaunchKernel(fn_cast_to16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cp_8b_12,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[3].value & UINT64_C(0x6)) == UINT64_C(0x2) &&
              cuLaunchKernel(fn_cast_to16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cp_10,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[3].value & UINT64_C(0x6)) == UINT64_C(0),
          438);
      /* strided-copy-u32 (1D contig OffsetCalculator<2>): 16B aligned n=16 -> bit 9 (0x200) set;
         unaligned +4B -> scalar; non-multiple of 4 (n=18) -> scalar. */
      uint8_t cl_cp_al[528], cl_cp_un[528], cl_cp_18[528];
      int32_t cp_d1 = INT32_C(1);
      uint32_t cp_bst[2] = {UINT32_C(4), UINT32_C(4)};
      uint64_t cp_p_al[2] = {(uint64_t)d_a, (uint64_t)d_b};
      uint64_t cp_p_un[2] = {(uint64_t)(d_a + UINT64_C(4)), (uint64_t)d_b};
      (void)memset(cl_cp_al, 0, sizeof(cl_cp_al));
      (void)memcpy(cl_cp_al, &cp_d1, 4U);
      (void)memcpy(cl_cp_al + 4U, &n16, 4U);
      (void)memcpy(cl_cp_al + 304U, cp_bst, sizeof(cp_bst));
      (void)memcpy(cl_cp_al + 504U, cp_p_al, sizeof(cp_p_al));
      (void)memcpy(cl_cp_un, cl_cp_al, sizeof(cl_cp_un));
      (void)memcpy(cl_cp_un + 504U, cp_p_un, sizeof(cp_p_un));
      (void)memcpy(cl_cp_18, cl_cp_al, sizeof(cl_cp_18));
      (void)memcpy(cl_cp_18 + 4U, &n18, 4U);
      void* kp_cp_al[2] = {&n16, cl_cp_al};
      void* kp_cp_un[2] = {&n16, cl_cp_un};
      void* kp_cp_18[2] = {&n18, cl_cp_18};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_copy_u32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, kp_cp_al,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[3].value & UINT64_C(0x200)) != UINT64_C(0) &&
              cuLaunchKernel(fn_copy_u32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, kp_cp_un,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[3].value & UINT64_C(0x200)) == UINT64_C(0) &&
              cuLaunchKernel(fn_copy_u32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, kp_cp_18,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[3].value & UINT64_C(0x200)) == UINT64_C(0),
          438);
      /* elem-f16: 16B aligned n=16 -> bit 9 (0x200 vec8); 8B aligned (+8B) n=12 -> bit 8 (0x100 vec4);
         n=10 -> scalar. */
      float h1_alpha = 1.0f;
      void* ef_al[3] = {(void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b, (void*)(uintptr_t)d_c};
      void* ef_8b[3] = {(void*)(uintptr_t)(d_a + UINT64_C(8)), (void*)(uintptr_t)d_b,
                        (void*)(uintptr_t)d_c};
      void* p_ef16[3] = {&n16, &h1_alpha, ef_al};
      void* p_ef12[3] = {&n12, &h1_alpha, ef_8b};
      void* p_ef10[3] = {&n10, &h1_alpha, ef_al};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_elem_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ef16,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[4].value & UINT64_C(0x200)) != UINT64_C(0) &&
              cuLaunchKernel(fn_elem_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ef12,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[4].value & UINT64_C(0x300)) == UINT64_C(0x100) &&
              cuLaunchKernel(fn_elem_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ef10,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[4].value & UINT64_C(0x300)) == UINT64_C(0),
          438);
      /* F16 GEMM 1x1x16 (M==1 || N==1) accepted while 3x3x3 stays rejected. */
      uint8_t gm_req_f16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U] = {0};
      mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)gm_req_f16,
                                       MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                       MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1,
                                       MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                       sizeof(gm_req_f16));
      gm_req_f16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
      uint32_t d11[11] = {1U, 0U, 1U, 1U, 1U, 16U, 1U, 1U, 1U, 0x3f800000U, 0U};
      uint32_t d33[11] = {9U, 0U, 0U, 3U, 3U, 3U, 3U, 3U, 3U, 0x3f800000U, 0U};
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b, pc = (uint64_t)d_c;
      void* gp11[14] = {&pc, &pa, &pb, &d11[0], &d11[1], &d11[2], &d11[3],
                        &d11[4], &d11[5], &d11[6], &d11[7], &d11[8], &d11[9], &d11[10]};
      void* gp33[14] = {&pc, &pa, &pb, &d33[0], &d33[1], &d33[2], &d33[3],
                        &d33[4], &d33[5], &d33[6], &d33[7], &d33[8], &d33[9], &d33[10]};
      MF_TEST_REQUIRE(
          cuModuleLoadData(&gm_f16, gm_req_f16) == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_gemm_f16, gm_f16, "metaflux_cublas_hgemm_f16") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_gemm_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp11,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_gemm_f16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(8),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, gp33,
                             (void**)0) == CUDA_ERROR_NOT_SUPPORTED &&
              cuModuleUnload(gm_f16) == CUDA_SUCCESS,
          438);
    }

    /* 439: BatchNorm1d / BatchNorm3d / InstanceNorm1d 0-stride grad_output backward. */
    {
      typedef struct {
        uint64_t data;
        int32_t sizes[3];
        int32_t strides[3];
      } mf_b117_pta3;
      typedef struct {
        uint64_t data;
        int32_t sizes[1];
        int32_t strides[1];
      } mf_b117_pta1;
      CUfunction fn_bn_red = (CUfunction)0, fn_bn_el = (CUfunction)0, fn_bn_bwd = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_bn_red, b117_mod,
              "_ZN2at6native33batch_norm_backward_reduce_kernelIfffiEEv") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bn_el, b117_mod,
                  "_ZN2at6native32batch_norm_backward_elemt_kernelIfffiEEv") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bn_bwd, b117_mod,
                  "_ZN2at6native26batch_norm_backward_kernelIfffiEEv") == CUDA_SUCCESS,
          439);
      mf_b117_pta3 p_in = {(uint64_t)d_a, {1, 8, 16}, {128, 16, 1}};
      mf_b117_pta3 p_dy0 = {(uint64_t)d_b, {1, 8, 16}, {0, 0, 0}}; /* 0-stride broadcast dy! */
      mf_b117_pta3 p_dx = {(uint64_t)d_c, {1, 8, 16}, {128, 16, 1}};
      mf_b117_pta1 p_st = {(uint64_t)d_d, {8}, {1}};
      mf_b117_pta1 p_empty = {UINT64_C(0), {0}, {0}};
      float eps = 1e-5f, nf = 1.0f / 16.0f;
      uint8_t tr = UINT8_C(1);
      void* args_red[8] = {&p_in, &p_dy0, &p_st, &p_st, &p_st, &p_st, &p_empty, &p_empty};
      void* args_el[9] = {&p_in, &p_dy0, &p_st, &p_st, &p_empty, &p_st, &p_st, &p_dx, &nf};
      void* args_bwd[12] = {&p_in, &p_dy0, &p_dx, &p_empty, &p_empty, &p_empty,
                            &p_empty, &p_empty, &p_st, &p_st, &tr, &eps};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_bn_red, UINT32_C(8), UINT32_C(1), UINT32_C(1), UINT32_C(64),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, args_red,
                         (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_bn_el, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, args_el,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_bn_bwd, UINT32_C(8), UINT32_C(1), UINT32_C(1), UINT32_C(64),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, args_bwd,
                             (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
          439);
    }

    /* 440: i64/i32 remainder & fmod -> general-mask-cond-u8 mode 9 sub=12, 13. */
    {
      CUfunction fn_rem_i64 = (CUfunction)0, fn_fmod_sc_i32 = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_rem_i64, b117_mod,
              "_ZN2at6native29vectorized_elementwise_kernelILi2EZZNS0_21remainder_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUlllE_St5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_fmod_sc_i32, b117_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BUnaryFunctorIiiiZZNS0_16fmod_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvEUliiE_EESt5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS,
          440);
      uint32_t n16 = UINT32_C(16);
      uint32_t bu_i32[2] = {UINT32_C(0), UINT32_C(5)};
      void* p3[3] = {(void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b, (void*)(uintptr_t)d_c};
      void* ka[3] = {&n16, bu_i32, p3};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_rem_i64, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, ka,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(9) | (UINT64_C(8) << 4U) | (UINT64_C(12) << 8U)) &&
              cuLaunchKernel(fn_fmod_sc_i32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, ka,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value ==
                  (UINT64_C(9) | (UINT64_C(4) << 4U) | (UINT64_C(13) << 8U) |
                   (UINT64_C(1) << 12U)) &&
              entries[13].value == UINT64_C(5),
          440);
    }

    /* 441: Non-bool nonzero (f32/i64) + 2D write_indices<int64_t> (2-step unravel + transpose). */
    {
      CUfunction fn_nz_red_f32 = (CUfunction)0, fn_nz_sel_f32 = (CUfunction)0;
      CUfunction fn_wi_i64 = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_nz_red_f32, b117_mod,
              "_ZN3cub28DeviceReduceSingleTileKernelINS_18DeviceReducePolicyIfllEENS_22TransformInputIteratorIlN2at6native12_GLOBAL__N_19NonZeroOpIfEEPKflEEPliNS_3SumElEEvT0_T1_T2_T3_T4_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_nz_sel_f32, b117_mod,
                  "_ZN3cub23DeviceSelectSweepKernelINS_18DeviceSelectPolicyIfEENS_21CountingInputIteratorIlEEN2at6native12_GLOBAL__N_19NonZeroOpIfEEPlPlNS_13ScanTileStateIiLb1EEENS_8NullTypeEiLb0EEEvT0_T1_T2_T3_T4_T5_T6_T7_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_wi_i64, b117_mod,
                  "_ZN2at6native12_GLOBAL__N_113write_indicesIlEEvPlNS1_10TensorDimsIlEEil") ==
                  CUDA_SUCCESS,
          441);
      uint64_t itr_in[2] = {(uint64_t)d_a, UINT64_C(0)};
      uint64_t out_cnt = (uint64_t)d_b, out_idx = (uint64_t)d_c;
      int32_t n32 = 16;
      int64_t base0 = 0;
      void* p_nzr[3] = {itr_in, &out_cnt, &n32};
      void* p_nzs[8] = {&base0, itr_in, &out_idx, &out_cnt, &n32, &n32, &n32, &n32};
      int64_t tdims[25];
      (void)memset(tdims, 0, sizeof(tdims));
      tdims[0] = INT64_C(4);
      tdims[1] = INT64_C(4);
      int32_t nd2 = 2;
      int64_t nnz6 = INT64_C(6);
      void* p_wi[4] = {&out_idx, tdims, &nd2, &nnz6};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_nz_red_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_nzr,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value ==
                  (UINT64_C(11) | (UINT64_C(4) << 4U) | (UINT64_C(1) << 8U) |
                   (UINT64_C(3) << 12U)) &&
              cuLaunchKernel(fn_nz_sel_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_nzs,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_wi_i64, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_wi,
                             (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
              mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
              prev_entries[5].value ==
                  (UINT64_C(11) | (UINT64_C(8) << 4U) | (UINT64_C(2) << 8U)) &&
              prev_entries[6].value == UINT64_C(2) &&
              prev_entries[7].value == UINT64_C(4) &&
              prev_entries[8].value == UINT64_C(4),
          441);
    }

    /* 442: masked_select (CUB Flagged) + masked_scatter_ (CountMaskOp + size_check + kernel). */
    {
      CUfunction fn_msel = (CUfunction)0, fn_cmo = (CUfunction)0;
      CUfunction fn_msc_chk = (CUfunction)0, fn_msc = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_msel, b117_mod,
              "_ZN3cub23DeviceSelectSweepKernelINS_18DeviceSelectPolicyIfEEPKfPKbPfPlNS_13ScanTileStateIiLb1EEENS_8NullTypeEiLb0EEEvT0_T1_T2_T3_T4_T5_T6_T7_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_cmo, b117_mod,
                  "_ZN3cub16DeviceScanKernelINS_16DeviceScanPolicyIlEENS_22TransformInputIteratorIlN2at6native12_GLOBAL__N_111CountMaskOpEPKblEEPlNS_13ScanTileStateIlLb1EEESt4plusIvENS_8NullTypeEiEEvT0_T1_T2_T3_T4_T5_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_msc_chk, b117_mod,
                  "_ZN2at6native25masked_scatter_size_checkEPKlPKbl") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_msc, b117_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_21masked_scatter_kernelERNS_18TensorIteratorBaseERKNS_10TensorBaseEENKUlvE_clEvEUlfblE_St5arrayIPcLm4EEEEviT0_T1_") ==
                  CUDA_SUCCESS,
          442);
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b, pc = (uint64_t)d_c, pd = (uint64_t)d_d;
      int32_t n16 = 16;
      void* p_msel[8] = {&pa, &pb, &pc, &pd, &n16, &n16, &n16, &n16};
      uint64_t itr_m[2] = {pb, UINT64_C(0)};
      void* p_cmo[7] = {itr_m, &pc, &n16, &n16, &n16, &n16, &n16};
      void* p_chk[3] = {&pc, &pb, &n16};
      uint32_t nu16 = UINT32_C(16);
      uint64_t fn_src[2] = {pd, UINT64_C(16)};
      void* msc_d[4] = {(void*)(uintptr_t)d_a, (void*)(uintptr_t)d_a,
                        (void*)(uintptr_t)d_b, (void*)(uintptr_t)d_c};
      void* p_msc[3] = {&nu16, fn_src, msc_d};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_msel, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_msel,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
              prev_entries[5].value == (UINT64_C(12) | (UINT64_C(4) << 4U)) &&
              cuLaunchKernel(fn_cmo, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cmo,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(12) | (UINT64_C(2) << 8U)) &&
              cuLaunchKernel(fn_msc_chk, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(1),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_chk,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_msc, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_msc,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value ==
                  (UINT64_C(12) | (UINT64_C(4) << 4U) | (UINT64_C(1) << 8U)),
          442);
    }

    /* 443: int64 topk, sort, and max/argmax (bit 12 = 0x1000). */
    {
      typedef struct {
        uint64_t data;
        uint32_t sizes[25];
        uint32_t strides[25];
        int32_t dims;
      } mf_b117_ti32;
      CUfunction fn_tk_i64 = (CUfunction)0, fn_rs_i64 = (CUfunction)0, fn_max_i64 = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_tk_i64, b117_mod,
              "_ZN2at6native6sbtopk10gatherTopKIljLi1ELb0EEEvNS_4cuda6detail10TensorInfoIljEEjjbjjS6_jNS5_IljEEj") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_rs_i64, b117_mod,
                  "_ZN2at6native18radixSortKVInPlaceILi2ELin1ELi32ELi4ElljEEvNS_4cuda6detail10TensorInfoIljEEjjjNS4_IljEEjb") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_max_i64, b117_mod,
                  "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIlNS0_10MaxFunctorIlEEjllLi4EEEEEvT1_") ==
                  CUDA_SUCCESS,
          443);
      mf_b117_ti32 ti_in = {0}, ti_out = {0}, ti_idx = {0};
      ti_in.data = (uint64_t)d_a;
      ti_in.dims = 1;
      ti_in.sizes[0] = 16U;
      ti_in.strides[0] = 1U;
      ti_out.data = (uint64_t)d_b;
      ti_out.dims = 1;
      ti_out.sizes[0] = 4U;
      ti_out.strides[0] = 1U;
      ti_idx.data = (uint64_t)d_idx0;
      ti_idx.dims = 1;
      ti_idx.sizes[0] = 4U;
      ti_idx.strides[0] = 1U;
      uint32_t dim_n = 16U, topk_k = 4U, rows1 = 1U, st1 = 1U;
      uint8_t largest1 = 1U;
      void* p_tk[10] = {&ti_in, &dim_n, &topk_k, &largest1, &rows1, &st1,
                        &ti_out, &st1, &ti_idx, &st1};
      mf_b117_ti32 ti_sk = {0}, ti_sv = {0};
      ti_sk.data = (uint64_t)d_a;
      ti_sk.dims = 1;
      ti_sk.sizes[0] = 16U;
      ti_sk.strides[0] = 1U;
      ti_sv.data = (uint64_t)d_idx0;
      ti_sv.dims = 1;
      ti_sv.sizes[0] = 16U;
      ti_sv.strides[0] = 1U;
      void* p_rs[7] = {&ti_sk, &rows1, &dim_n, &st1, &ti_sv, &st1, &largest1};
      uint8_t rop[1280];
      (void)memset(rop, 0, sizeof(rop));
      int32_t c_ev = 2, c_nin = 16, c_nout = 1;
      int32_t id1 = 1, od0 = 0;
      uint32_t isz = 16U, ist = 8U;
      uint64_t sp = (uint64_t)d_a, dp = (uint64_t)d_b;
      (void)memcpy(rop + 0U, &c_ev, 4U);
      (void)memcpy(rop + 4U, &c_nin, 4U);
      (void)memcpy(rop + 8U, &c_nout, 4U);
      (void)memcpy(rop + 68U, &id1, 4U);
      (void)memcpy(rop + 72U, &isz, 4U);
      (void)memcpy(rop + 372U, &ist, 4U);
      (void)memcpy(rop + 472U, &od0, 4U);
      (void)memcpy(rop + 980U, &sp, 8U);
      (void)memcpy(rop + 988U, &dp, 8U);
      void* p_rmax[1] = {rop};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_tk_i64, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_tk,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[4].value & UINT64_C(0x1003)) == UINT64_C(0x1003) &&
              cuLaunchKernel(fn_rs_i64, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rs,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_max_i64, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rmax,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[4].value & UINT64_C(0x1003)) == UINT64_C(0x1003),
          443);
    }

    /* 444: index_put_(accumulate=True), index_put_deterministic_kernel, index_copy_, index_fill_,
       take, put_. */
    {
      CUfunction fn_ip_acc = (CUfunction)0, fn_ip_det = (CUfunction)0, fn_icopy = (CUfunction)0;
      CUfunction fn_ifill = (CUfunction)0, fn_take = (CUfunction)0, fn_put = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_ip_acc, b117_mod,
              "_ZN2at6native24index_elementwise_kernelILi128ELi4EZZNS0_21index_put_kernel_implIfEEvRNS_14TensorIteratorEN3c108ArrayRefIlEES7_bENKUlvE_clEvEUliE_EEvlT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_ip_det, b117_mod,
                  "_ZN2at6native30index_put_deterministic_kernelIfEEvPKlS2_PKfPfllllb") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_icopy, b117_mod,
                  "_ZN2at6native24index_elementwise_kernelILi128ELi4EZZNS0_22index_copy_kernel_implINS0_10OpaqueTypeILi4EEEEEvRNS_14TensorIteratorEEUliE_EEvlT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_ifill, b117_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi4EZZNS0_22index_fill_kernel_implIfEEvRNS_14TensorIteratorElllfEUliE_EEviT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_take, b117_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_11take_kernelERNS_14TensorIteratorERKNS_10TensorBaseEENKUlvE_clEvEEFlE_St5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_put, b117_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi4EZZNS0_10put_kernelIfEEvRNS_14TensorIteratorERKNS_10TensorBaseEbEUliE_EEviT1_") ==
                  CUDA_SUCCESS,
          444);
      /* index_put_ accumulate=True (1D M=4 into N=16) */
      uint8_t cl_ip[1280];
      (void)memset(cl_ip, 0, sizeof(cl_ip));
      int32_t d1 = 1, nidx1 = 1;
      uint32_t sz4 = 4U, st_acc[3] = {0U, 4U, 8U};
      uint64_t p_out = (uint64_t)d_a, p_in = (uint64_t)d_b, p_i0 = (uint64_t)d_idx0;
      int64_t isz16 = 16, ist4 = 4, ist1 = 1, tot4 = 4;
      (void)memcpy(cl_ip + 0U, &d1, 4U);
      (void)memcpy(cl_ip + 4U, &sz4, 4U);
      (void)memcpy(cl_ip + 304U, st_acc, 12U);
      (void)memcpy(cl_ip + 608U, &p_out, 8U);
      (void)memcpy(cl_ip + 616U, &p_in, 8U);
      (void)memcpy(cl_ip + 624U, &nidx1, 4U);
      (void)memcpy(cl_ip + 632U, &p_i0, 8U);
      (void)memcpy(cl_ip + 832U, &isz16, 8U);
      (void)memcpy(cl_ip + 1032U, &ist4, 8U);
      void* p_ip[2] = {&tot4, cl_ip};
      /* index_copy_kernel_impl stock PyTorch closure: @608 out, @616 idx, @624 in, @632 dim_size, @640 stride_elems */
      uint8_t cl_ic[1280];
      uint32_t st_ic[3] = {0U, 8U, 4U};
      (void)memset(cl_ic, 0, sizeof(cl_ic));
      (void)memcpy(cl_ic + 0U, &d1, 4U);
      (void)memcpy(cl_ic + 4U, &sz4, 4U);
      (void)memcpy(cl_ic + 304U, st_ic, 12U);
      (void)memcpy(cl_ic + 608U, &p_out, 8U);
      (void)memcpy(cl_ic + 616U, &p_i0, 8U);
      (void)memcpy(cl_ic + 624U, &p_in, 8U);
      (void)memcpy(cl_ic + 632U, &isz16, 8U);
      (void)memcpy(cl_ic + 640U, &ist1, 8U);
      void* p_ic[2] = {&tot4, cl_ic};
      /* index_put_deterministic_kernel */
      uint64_t p_si = (uint64_t)d_idx0, p_pi = (uint64_t)d_idx1;
      int64_t det_m = 4, det_st = 2, det_sb = 16, det_out = 1;
      uint8_t det_acc = 1U;
      void* p_det[9] = {&p_si, &p_pi, &p_in, &p_out, &det_m, &det_st, &det_sb, &det_out, &det_acc};
      /* index_fill_ */
      uint8_t cl_if[560];
      (void)memset(cl_if, 0, sizeof(cl_if));
      uint32_t st_if[2] = {0U, 8U};
      int32_t t4_32 = 4;
      float fv3 = 3.0f;
      (void)memcpy(cl_if + 0U, &d1, 4U);
      (void)memcpy(cl_if + 4U, &sz4, 4U);
      (void)memcpy(cl_if + 304U, st_if, 8U);
      (void)memcpy(cl_if + 504U, &p_i0, 8U);
      (void)memcpy(cl_if + 512U, &isz16, 8U);
      (void)memcpy(cl_if + 520U, &p_out, 8U);
      (void)memcpy(cl_if + 528U, &ist4, 8U);
      (void)memcpy(cl_if + 536U, &fv3, 4U);
      void* p_if[2] = {&t4_32, cl_if};
      /* take_kernel */
      uint64_t tk_cap[2] = {p_in, UINT64_C(16)};
      void* tk_d[2] = {(void*)(uintptr_t)d_a, (void*)(uintptr_t)d_idx0};
      void* p_tk_k[3] = {&sz4, tk_cap, tk_d};
      /* put_kernel (elementwise_kernel closure: @504 idx, @512 self_numel, @520 self_ptr, @528 src_ptr) */
      uint8_t cl_put[560];
      (void)memset(cl_put, 0, sizeof(cl_put));
      (void)memcpy(cl_put + 0U, &d1, 4U);
      (void)memcpy(cl_put + 4U, &sz4, 4U);
      (void)memcpy(cl_put + 304U, st_if, 8U);
      (void)memcpy(cl_put + 504U, &p_i0, 8U);
      (void)memcpy(cl_put + 512U, &isz16, 8U);
      (void)memcpy(cl_put + 520U, &p_out, 8U);
      (void)memcpy(cl_put + 528U, &p_in, 8U);
      void* p_put_k[2] = {&t4_32, cl_put};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_ip_acc, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ip,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(16) &&
              (entries[5].value & UINT64_C(0x90c)) == UINT64_C(0x90c) &&
              cuLaunchKernel(fn_ip_det, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_det,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[5].value & UINT64_C(0x1710)) == UINT64_C(0x1710) &&
              cuLaunchKernel(fn_icopy, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ic,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_ifill, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_if,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_take, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_tk_k,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_put, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_put_k,
                             (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
          444);
    }

    /* 445: torch.bincount (unweighted & weighted) -> general-index mode 12. */
    {
      typedef struct {
        uint64_t data;
        uint32_t sizes[25];
        uint32_t strides[25];
        int32_t dims;
      } mf_b117_bc_ti;
      CUfunction fn_bc_unw = (CUfunction)0, fn_bc_wt = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_bc_unw, b117_mod,
              "_ZN2at6native17kernelHistogram1DIlljLi1ELi1ELi1ENS0_10getDummyOpIlEEEEvNS_4cuda6detail10TensorInfoIljEES6_S6_jjjjT5_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_bc_wt, b117_mod,
                  "_ZN2at6native17kernelHistogram1DIfljLi1ELi1ELi1ENS0_11getTensorOpIfEEEEvNS_4cuda6detail10TensorInfoIfjEES6_NS5_IljEEjjjjT5_") ==
                  CUDA_SUCCESS,
          445);
      mf_b117_bc_ti ti_o = {0}, ti_w0 = {0}, ti_w1 = {0}, ti_i = {0};
      ti_o.data = (uint64_t)d_a;
      ti_o.dims = 1;
      ti_o.sizes[0] = 8U;
      ti_o.strides[0] = 1U;
      ti_w1.data = (uint64_t)d_b;
      ti_w1.dims = 1;
      ti_w1.sizes[0] = 16U;
      ti_w1.strides[0] = 1U;
      ti_i.data = (uint64_t)d_idx0;
      ti_i.dims = 1;
      ti_i.sizes[0] = 16U;
      ti_i.strides[0] = 1U;
      uint32_t nbins8 = 8U, min0 = 0U, max0 = 0U, n16 = 16U, dummy = 0U;
      void* p_unw[8] = {&ti_o, &ti_w0, &ti_i, &nbins8, &min0, &max0, &n16, &dummy};
      void* p_wt[8] = {&ti_o, &ti_w0, &ti_i, &nbins8, &min0, &max0, &n16, &ti_w1};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_bc_unw, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(64), (CUstream)0, p_unw,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(8) &&
              entries[5].value == ((UINT64_C(4) << 2U) | (UINT64_C(1) << 8U)) &&
              entries[6].value == UINT64_C(16) &&
              cuLaunchKernel(fn_bc_wt, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(64), (CUstream)0, p_wt,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value ==
                  ((UINT64_C(4) << 2U) | (UINT64_C(1) << 8U) | (UINT64_C(1) << 9U)),
          445);
    }

    /* 446: torch.multinomial (_assert_async, renormRowsL1, sampleMultinomialOnce,
       WithReplacement, WithoutReplacement). */
    {
      CUfunction fn_assert = (CUfunction)0, fn_renorm = (CUfunction)0;
      CUfunction fn_once = (CUfunction)0, fn_rep = (CUfunction)0, fn_norep = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_assert, b117_mod, "_ZN2at6native24_assert_async_cuda_kernelEPKb") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_renorm, b117_mod, "_ZN2at6native12renormRowsL1IfEEvPfll") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_once, b117_mod,
                  "_ZN2at6native21sampleMultinomialOnceIffEEvPlliPKfS3_ii") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_rep, b117_mod,
                  "_ZN2at6native32sampleMultinomialWithReplacementIffEEvNS_15PhiloxCudaStateEiPllPKflll") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_norep, b117_mod,
                  "_ZN2at6native35sampleMultinomialWithoutReplacementIffEEvNS_15PhiloxCudaStateEiPllPKflll") ==
                  CUDA_SUCCESS,
          446);
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b, pi0 = (uint64_t)d_idx0;
      int64_t r4 = 4, c8 = 8, st8 = 8, st1 = 1;
      int32_t c8_32 = 8, sd8_32 = 8, sc1_32 = 1, ns3 = 3;
      uint8_t philox[32];
      (void)memset(philox, 0, sizeof(philox));
      uint64_t seed = UINT64_C(42), off = UINT64_C(7);
      (void)memcpy(philox, &seed, 8U);
      (void)memcpy(philox + 8U, &off, 8U);
      void* p_as[1] = {&pa};
      void* p_rn[3] = {&pa, &r4, &c8};
      void* p_on[7] = {&pi0, &r4, &c8_32, &pb, &pa, &sd8_32, &sc1_32};
      void* p_rp[8] = {philox, &ns3, &pi0, &r4, &pa, &c8, &st8, &st1};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_assert, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(1),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_as,
                         (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_renorm, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(32), (CUstream)0, p_rn,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_once, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(32), (CUstream)0, p_on,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == ((UINT64_C(7) << 2U) | (UINT64_C(1) << 6U)) &&
              cuLaunchKernel(fn_rep, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rp,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(12) &&
              entries[5].value == ((UINT64_C(7) << 2U) | (UINT64_C(1) << 6U)) &&
              entries[10].value == UINT64_C(8) && entries[11].value == UINT64_C(3) &&
              cuLaunchKernel(fn_norep, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rp,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
              prev_entries[5].value == (UINT64_C(7) << 2U) &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[3].value == UINT64_C(4) && entries[5].value == UINT64_C(8) &&
              entries[6].value == UINT64_C(3),
          446);
    }

    /* 447: F.interpolate(mode="linear") 1D fwd & bwd -> general-pool2d modes 10 & 12. */
    {
      typedef struct {
        uint64_t data;
        int64_t sizes[3];
        int64_t strides[3];
      } mf_b117_pta3_64;
      CUfunction fn_l1f = (CUfunction)0, fn_l1b = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_l1f, b117_mod,
              "_ZN2at6native27upsample_linear1d_out_frameIffEEvifbNS_27GenericPackedTensorAccessorIKfLm3ENS_16DefaultPtrTraitsElEENS2_IfLm3ES4_lEE") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_l1b, b117_mod,
                  "_ZN2at6native36upsample_linear1d_backward_out_frameIffEEvifbNS_27GenericPackedTensorAccessorIfLm3ENS_16DefaultPtrTraitsElEENS2_IKfLm3ES4_lEE") ==
                  CUDA_SUCCESS,
          447);
      int32_t ow16 = 16;
      float rw = 0.5f;
      uint8_t ac0 = 0U;
      mf_b117_pta3_64 p_in = {(uint64_t)d_a, {2, 3, 8}, {24, 8, 1}};
      mf_b117_pta3_64 p_out = {(uint64_t)d_b, {2, 3, 16}, {48, 16, 1}};
      void* args_l1[5] = {&ow16, &rw, &ac0, &p_in, &p_out};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_l1f, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, args_l1,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(96) &&
              entries[5].value == (UINT64_C(10) << 2U) &&
              entries[6].value == UINT64_C(1) && entries[7].value == UINT64_C(8) &&
              entries[8].value == UINT64_C(1) && entries[9].value == UINT64_C(16) &&
              cuLaunchKernel(fn_l1b, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, args_l1,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(48) &&
              entries[5].value == (UINT64_C(12) << 2U),
          447);
    }

    /* 448: torch.linalg.cross -> general-bwd-elem mode 106 (contiguous + broadcast). */
    {
      CUfunction fn_cross = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_cross, b117_mod,
              "_ZN2at6native12cross_kernelIf16OffsetCalculatorILi3EjLb0EEEEviPfPKfS5_lllT0_") ==
              CUDA_SUCCESS,
          448);
      int32_t nv8 = 8;
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b, pc = (uint64_t)d_c;
      int64_t cs1 = 1;
      uint8_t oc3[620];
      (void)memset(oc3, 0, sizeof(oc3));
      int32_t d1 = 1;
      uint32_t sz8 = 8U, st3[3] = {12U, 12U, 12U};
      (void)memcpy(oc3 + 0U, &d1, 4U);
      (void)memcpy(oc3 + 4U, &sz8, 4U);
      (void)memcpy(oc3 + 304U, st3, 12U);
      void* p_cr[8] = {&nv8, &pc, &pa, &pb, &cs1, &cs1, &cs1, oc3};
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_cross, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cr,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(8) &&
              entries[5].value == UINT64_C(106) &&
              entries[6].value == UINT64_C(1),
          448);
      /* Broadcast x2 (st3[2] == 0) -> 2 subphases (materialize + mode 106). */
      uint32_t st3_bc[3] = {12U, 12U, 0U};
      (void)memcpy(oc3 + 304U, st3_bc, 12U);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_cross, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cr,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(106) &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
          448);
    }

    MF_TEST_REQUIRE(cuLibraryUnload(b117_lib) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_idx1) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_idx0) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_d) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_c) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_b) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_a) == CUDA_SUCCESS &&
                        cuCtxDestroy_v2(context) == CUDA_SUCCESS,
                    449);
    context = (CUcontext)0;
  }

  /* Batch 118: 16K ArgCache / 24K Memory Cap, O(1) Kernel Route Cache, O(log N) Memory Range
     Lookup + 4-Slot MRU, ZeroFunctor DISCARD_V1, FP16 CoopMat FMHA bias+GQA, Stock PyTorch
     2.11 ops (adaptive_max_pool2d, grid_sample bwd, cdist bwd, histc, cummax/cummin, diag,
     unique/RLE/inverse, kl_div bwd mode 108, masked softmax fwd/bwd), & cuBLAS Level-1 hook. */
  {
    CUlibrary b118_lib = (CUlibrary)0;
    CUmodule b118_mod = (CUmodule)0;
    CUdeviceptr d_a = (CUdeviceptr)0;
    CUdeviceptr d_b = (CUdeviceptr)0;
    CUdeviceptr d_c = (CUdeviceptr)0;
    CUdeviceptr d_d = (CUdeviceptr)0;
    CUdeviceptr d_e = (CUdeviceptr)0;
    CUdeviceptr d_idx = (CUdeviceptr)0;
    mf_argument_block_header_v1 hdr;
    mf_argument_entry_v1 entries[16];
    mf_argument_block_header_v1 prev_hdr;
    mf_argument_entry_v1 prev_entries[16];

    mf_cuda_provider_test_reset_v1();
    MF_TEST_REQUIRE(mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
                        cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
                        cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                        cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_a, (size_t)65536U) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_b, (size_t)65536U) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_c, (size_t)65536U) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_d, (size_t)65536U) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_e, (size_t)65536U) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_idx, (size_t)65536U) == CUDA_SUCCESS &&
                        cuLibraryLoadData(&b118_lib, ".version 9.0\n", (CUjit_option*)0,
                                          (void**)0, UINT32_C(0), (CUjit_option*)0, (void**)0,
                                          UINT32_C(0)) == CUDA_SUCCESS &&
                        cuLibraryGetModule(&b118_mod, b118_lib) == CUDA_SUCCESS,
                    450);

    /* 1. O(log N) Memory Range Table + 4-Slot MRU sub-allocations, free/realloc, OOB reject. */
    {
      CUdeviceptr pool[64];
      for (uint32_t i = UINT32_C(0); i < UINT32_C(64); ++i) {
        pool[i] = (CUdeviceptr)0;
        MF_TEST_REQUIRE(cuMemAlloc_v2(&pool[i], (size_t)1024U + (size_t)i * (size_t)64U) ==
                            CUDA_SUCCESS,
                        451);
      }
      for (uint32_t i = UINT32_C(1); i < UINT32_C(64); i += UINT32_C(2)) {
        MF_TEST_REQUIRE(cuMemFree_v2(pool[i]) == CUDA_SUCCESS, 451);
      }
      /* Repeated offset > 0 accesses exercise both binary search and 4-slot MRU cache. */
      for (uint32_t round = UINT32_C(0); round < UINT32_C(3); ++round) {
        for (uint32_t i = UINT32_C(0); i < UINT32_C(64); i += UINT32_C(2)) {
          MF_TEST_REQUIRE(
              cuMemcpyDtoD_v2(pool[i] + UINT64_C(256), d_a + UINT64_C(128), (size_t)128U) ==
                  CUDA_SUCCESS,
              451);
        }
      }
      /* Freed slot & out-of-range offset must cleanly reject. */
      MF_TEST_REQUIRE(
          cuMemcpyDtoD_v2(pool[1] + UINT64_C(64), d_a, (size_t)64U) == CUDA_ERROR_INVALID_VALUE &&
              cuMemcpyDtoD_v2(pool[0] + UINT64_C(1024), d_a, (size_t)64U) ==
                  CUDA_ERROR_INVALID_VALUE,
          451);
      for (uint32_t i = UINT32_C(0); i < UINT32_C(64); i += UINT32_C(2)) {
        MF_TEST_REQUIRE(cuMemFree_v2(pool[i]) == CUDA_SUCCESS, 451);
      }
    }

    /* 2. ZeroFunctor DISCARD_V1: exact-size f32 (fill-i32), even bf16 (fill-i32), odd bf16 (mode 9 + non-aliasing dummy scratch). */
    {
      CUdeviceptr d_z_f32 = (CUdeviceptr)0;
      CUdeviceptr d_z_even = (CUdeviceptr)0;
      CUdeviceptr d_z_odd = (CUdeviceptr)0;
      CUfunction fn_z_f32 = (CUfunction)0;
      CUfunction fn_z_bf16 = (CUfunction)0;
      uint8_t mt_meta[4096];
      uint32_t max_t = UINT32_C(110);
      size_t numel_off = (size_t)max_t * (size_t)8;
      size_t b2t_off = numel_off + (size_t)max_t * (size_t)8;
      size_t b2c_off = b2t_off + (size_t)320;
      uint32_t dummy_f = UINT32_C(0);
      void* p_z[2] = {mt_meta, &dummy_f};
      MF_TEST_REQUIRE(
          cuMemAlloc_v2(&d_z_f32, (size_t)256U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&d_z_even, (size_t)128U) == CUDA_SUCCESS &&
              cuMemAlloc_v2(&d_z_odd, (size_t)126U) == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_z_f32, b118_mod,
                  "_ZN2at6native25multi_tensor_apply_kernelINS1_18TensorListMetadataILi1EEE"
                  "NS1_11ZeroFunctorIfLi1ELi1ELi0EEEJEEEvT_T0_DpT1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_z_bf16, b118_mod,
                  "_ZN2at6native25multi_tensor_apply_kernelINS1_18TensorListMetadataILi1EEE"
                  "NS1_11ZeroFunctorIN3c108BFloat16ELi1ELi1ELi0EEEJEEEvT_T0_DpT1_") == CUDA_SUCCESS,
          452);
      /* Exact-size 64 f32 -> fill-i32(64), DISCARD_V1 set! */
      (void)memset(mt_meta, 0, sizeof(mt_meta));
      {
        uint64_t p0 = (uint64_t)d_z_f32;
        int64_t n0 = INT64_C(64);
        (void)memcpy(mt_meta, &p0, 8U);
        (void)memcpy(mt_meta + numel_off, &n0, 8U);
        mt_meta[b2t_off] = UINT8_C(0);
      }
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_z_f32, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_z,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(4) &&
              entries[3].value == UINT64_C(64) &&
              (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
          452);
      /* Exact-size 64 bf16 (128 B) -> fill-i32(32), DISCARD_V1 set! */
      (void)memset(mt_meta, 0, sizeof(mt_meta));
      {
        uint64_t p0 = (uint64_t)d_z_even;
        int64_t n0 = INT64_C(64);
        (void)memcpy(mt_meta, &p0, 8U);
        (void)memcpy(mt_meta + numel_off, &n0, 8U);
        mt_meta[b2t_off] = UINT8_C(0);
      }
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_z_bf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_z,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(4) &&
              entries[3].value == UINT64_C(32) &&
              (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
          452);
      /* Exact-size odd 63 bf16 (126 B) -> general-bwd-elem-bf16 mode 9, non-aliasing dummy scratch, DISCARD_V1 set! */
      (void)memset(mt_meta, 0, sizeof(mt_meta));
      {
        uint64_t p0 = (uint64_t)d_z_odd;
        int64_t n0 = INT64_C(63);
        (void)memcpy(mt_meta, &p0, 8U);
        (void)memcpy(mt_meta + numel_off, &n0, 8U);
        mt_meta[b2t_off] = UINT8_C(0);
        (void)b2c_off;
      }
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_z_bf16, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(512),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_z,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(7) &&
              entries[4].value == UINT64_C(63) &&
              entries[5].value == UINT64_C(9) &&
              entries[1].object_id != entries[0].object_id &&
              (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
              cuMemFree_v2(d_z_odd) == CUDA_SUCCESS &&
              cuMemFree_v2(d_z_even) == CUDA_SUCCESS &&
              cuMemFree_v2(d_z_f32) == CUDA_SUCCESS,
          452);
    }

    /* 3. FP16 CoopMat FMHA with has_bias == 1 + zero-stride GQA/MQA (flags bits 13 & 14). */
    {
      CUfunction fn_fmha = (CUfunction)0;
      struct {
        uint64_t query_ptr;
        uint64_t key_ptr;
        uint64_t value_ptr;
        uint64_t attn_bias_ptr;
        uint64_t seqstart_q_ptr;
        uint64_t seqstart_k_ptr;
        uint64_t seqlen_k_ptr;
        uint32_t causal_diagonal_offset;
        uint32_t _pad0;
        uint64_t output_ptr;
        uint64_t output_accum_ptr;
        uint64_t logsumexp_ptr;
        int32_t window_size;
        float scale;
        int32_t head_dim;
        int32_t head_dim_value;
        int32_t num_queries;
        int32_t num_keys;
        int32_t num_keys_absolute;
        uint8_t custom_mask_type;
        uint8_t _pad1[3];
        int32_t q_strideM;
        int32_t k_strideM;
        int32_t v_strideM;
        int32_t bias_strideM;
        int32_t o_strideM;
        int32_t q_strideH;
        int32_t k_strideH;
        int32_t v_strideH;
        int64_t bias_strideH;
        int64_t q_strideB;
        int64_t k_strideB;
        int64_t v_strideB;
        int64_t bias_strideB;
        int32_t num_batches;
        int32_t num_heads;
        uint8_t use_dropout;
        uint8_t _pad2[7];
        uint64_t dropout_batch_head_rng_offset;
        float dropout_prob;
        uint32_t _pad3;
        uint8_t rng_engine_inputs[40];
      } fp;
      (void)memset(&fp, 0, sizeof(fp));
      fp.query_ptr = (uint64_t)d_a;
      fp.key_ptr = (uint64_t)d_b;
      fp.value_ptr = (uint64_t)d_c;
      fp.attn_bias_ptr = (uint64_t)d_d;
      fp.output_ptr = (uint64_t)d_e;
      fp.scale = 0.125f;
      fp.head_dim = 64;
      fp.head_dim_value = 64;
      fp.num_queries = 16;
      fp.num_keys = 16;
      fp.num_keys_absolute = 16;
      fp.num_batches = 2;
      fp.num_heads = 4;
      fp.q_strideM = 64;
      fp.q_strideH = 16 * 64;
      fp.q_strideB = 4 * 16 * 64;
      /* Zero-stride GQA/MQA K & V heads: strideH = 0, strideM = K, strideB = N*K. */
      fp.k_strideM = 64;
      fp.k_strideH = 0;
      fp.k_strideB = 16 * 64;
      fp.v_strideM = 64;
      fp.v_strideH = 0;
      fp.v_strideB = 16 * 64;
      fp.bias_strideM = 16;
      fp.bias_strideH = 16 * 16;
      fp.bias_strideB = 4 * 16 * 16;
      fp.o_strideM = 4 * 64;
      void* p_fmha[1] = {&fp};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_fmha, b118_mod, "fmha_cutlassF_f16_aligned_64x64_rf_sm80") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_fmha, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_fmha,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              /* CoopMat dispatch: total_wgs = B*H*ceil(M/64) = 2*4*1 = 8 (vs total_rows = 128). */
              entries[6].value == UINT64_C(8) &&
              (entries[7].value & (UINT64_C(1) << 4U)) != UINT64_C(0) &&
              (entries[7].value & (UINT64_C(1) << 13U)) != UINT64_C(0) &&
              (entries[7].value & (UINT64_C(1) << 14U)) != UINT64_C(0),
          453);
    }

    /* 4. F.adaptive_max_pool2d fwd (mode 18 / 0x408) & bwd (mode 19 / 0x40C). */
    {
      CUfunction fn_amp_f = (CUfunction)0;
      CUfunction fn_amp_b = (CUfunction)0;
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b, pidx = (uint64_t)d_idx;
      int32_t h = 4, w = 4, oh = 2, ow = 2;
      int64_t is_d = 16, is_h = 4, is_w = 1;
      void* p_f[10] = {&pa, &pb, &pidx, &h, &w, &oh, &ow, &is_d, &is_h, &is_w};
      void* p_b[7] = {&pa, &pb, &pidx, &h, &w, &oh, &ow};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_amp_f, b118_mod,
              "_ZN2at6native56_GLOBAL__N__ad960445_23_AdaptiveMaxPooling2d_cu_b5d80e8f"
              "15adaptivemaxpoolIfEEvPKT_PS3_Pliiiilll") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_amp_b, b118_mod,
                  "_ZN2at6native56_GLOBAL__N__ad960445_23_AdaptiveMaxPooling2d_cu_b5d80e8f"
                  "26atomicadaptivemaxgradinputIfEEvPT_PKS3_PKliiii") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_amp_f, UINT32_C(6), UINT32_C(1), UINT32_C(1), UINT32_C(32),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, p_f,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(24) &&
              entries[5].value == UINT64_C(0x408) &&
              (entries[0].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
              (entries[1].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
              cuLaunchKernel(fn_amp_b, UINT32_C(6), UINT32_C(1), UINT32_C(1), UINT32_C(32),
                             UINT32_C(8), UINT32_C(1), UINT32_C(0), (CUstream)0, p_b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(96) &&
              entries[5].value == UINT64_C(0x40c) &&
              (entries[0].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
              (entries[1].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0),
          454);
    }

    /* 5. F.grid_sample 2D backward (mode 20 / 0x410, write_mask=0x01, subphases 0 & 1). */
    {
      CUfunction fn_gsb = (CUfunction)0;
      uint8_t ti_go[256], ti_in[256], ti_gr[256], ti_gi[256], ti_gg[256];
      (void)memset(ti_go, 0, sizeof(ti_go));
      (void)memset(ti_in, 0, sizeof(ti_in));
      (void)memset(ti_gr, 0, sizeof(ti_gr));
      (void)memset(ti_gi, 0, sizeof(ti_gi));
      (void)memset(ti_gg, 0, sizeof(ti_gg));
      {
        /* TensorInfo<T, int32_t>: data@0, sizes@8 (25*i32), strides@108 (25*i32), dims@208. */
        uint64_t p_go = (uint64_t)d_a, p_in = (uint64_t)d_b, p_gr = (uint64_t)d_c;
        uint64_t p_gi = (uint64_t)d_d, p_gg = (uint64_t)d_e;
        int32_t d4 = 4;
        int32_t sz_io[4] = {1, 2, 4, 4}, st_io[4] = {32, 16, 4, 1};
        int32_t sz_gr[4] = {1, 4, 4, 2}, st_gr[4] = {32, 8, 2, 1};
        (void)memcpy(ti_go, &p_go, 8U); (void)memcpy(ti_go + 8U, sz_io, 16U);
        (void)memcpy(ti_go + 108U, st_io, 16U); (void)memcpy(ti_go + 208U, &d4, 4U);
        (void)memcpy(ti_in, &p_in, 8U); (void)memcpy(ti_in + 8U, sz_io, 16U);
        (void)memcpy(ti_in + 108U, st_io, 16U); (void)memcpy(ti_in + 208U, &d4, 4U);
        (void)memcpy(ti_gr, &p_gr, 8U); (void)memcpy(ti_gr + 8U, sz_gr, 16U);
        (void)memcpy(ti_gr + 108U, st_gr, 16U); (void)memcpy(ti_gr + 208U, &d4, 4U);
        (void)memcpy(ti_gi, &p_gi, 8U); (void)memcpy(ti_gi + 8U, sz_io, 16U);
        (void)memcpy(ti_gi + 108U, st_io, 16U); (void)memcpy(ti_gi + 208U, &d4, 4U);
        (void)memcpy(ti_gg, &p_gg, 8U); (void)memcpy(ti_gg + 8U, sz_gr, 16U);
        (void)memcpy(ti_gg + 108U, st_gr, 16U); (void)memcpy(ti_gg + 208U, &d4, 4U);
      }
      int32_t nth = 16, interp = 0, pad = 1, span = 32;
      uint8_t ac = UINT8_C(1), req_g = UINT8_C(1);
      void* p_gsb[11] = {&nth, ti_go, ti_in, ti_gr, ti_gi, ti_gg, &interp, &pad, &ac, &span, &req_g};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_gsb, b118_mod,
              "_ZN2at6native47_GLOBAL__N__6d16c0c9_14_GridSampler_cu_23dc5aa5"
              "31grid_sampler_2d_backward_kernelIfiEEvT0_NS_4cuda6detail10TensorInfoIKT_S3_EE") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_gsb, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(256),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_gsb,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              prev_entries[4].value == UINT64_C(16) &&
              prev_entries[5].value == (UINT64_C(0x410) | (UINT64_C(1) << 6U) | (UINT64_C(1) << 11U)) &&
              prev_entries[12].value == UINT64_C(0) &&
              (prev_entries[1].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
              entries[4].value == UINT64_C(32) &&
              entries[12].value == UINT64_C(1) &&
              (entries[1].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0),
          455);
    }

    /* 6. torch.cdist backward (dmode 5/6/7), torch.histc (mode 13), cummax/cummin (mode 14), diag (mode 15), kl_div bwd (mode 108). */
    {
      CUfunction fn_cd2 = (CUfunction)0, fn_cd1 = (CUfunction)0, fn_cdp = (CUfunction)0;
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b, pc = (uint64_t)d_c, pd = (uint64_t)d_d,
               pe = (uint64_t)d_e;
      float p2 = 2.0f, p1 = 1.0f, p3 = 3.0f;
      int64_t r1 = 4, r2 = 5, m = 3, cnt = 20, rsz = 20, l1 = 12, l2 = 15;
      void* p_cd2[13] = {&pa, &pd, &pb, &pc, &pe, &p2, &r1, &r2, &m, &cnt, &rsz, &l1, &l2};
      void* p_cd1[13] = {&pa, &pd, &pb, &pc, &pe, &p1, &r1, &r2, &m, &cnt, &rsz, &l1, &l2};
      void* p_cdp[13] = {&pa, &pd, &pb, &pc, &pe, &p3, &r1, &r2, &m, &cnt, &rsz, &l1, &l2};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_cd2, b118_mod,
              "_ZN2at6native56_GLOBAL__N__651dfe0c_17_DistanceKernel_cu_4c693f97_18518"
              "31cdist_backward_kernel_cuda_implIfNS1_5distsIfE3twoEEEvPT_PKS6_S9_S9_S9_S6_lllllll") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_cd1, b118_mod,
                  "_ZN2at6native56_GLOBAL__N__651dfe0c_17_DistanceKernel_cu_4c693f97_18518"
                  "31cdist_backward_kernel_cuda_implIfNS1_5distsIfE3oneEEEvPT_PKS6_S9_S9_S9_S6_lllllll") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_cdp, b118_mod,
                  "_ZN2at6native56_GLOBAL__N__651dfe0c_17_DistanceKernel_cu_4c693f97_18518"
                  "31cdist_backward_kernel_cuda_implIfNS1_5distsIfE1pEEEvPT_PKS6_S9_S9_S9_S6_lllllll") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_cd2, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(256),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cd2,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(12) &&
              entries[5].value == (UINT64_C(5) << 2U) &&
              cuLaunchKernel(fn_cd1, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(256),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cd1,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(6) << 2U) &&
              cuLaunchKernel(fn_cdp, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(256),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cdp,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(7) << 2U),
          456);

      /* torch.histc (float histogram, mode 13 / 0x114) with min == max normalization. */
      CUfunction fn_hc = (CUfunction)0;
      uint8_t ti_ho[432], ti_hw[432], ti_hi[432];
      (void)memset(ti_ho, 0, sizeof(ti_ho));
      (void)memset(ti_hw, 0, sizeof(ti_hw));
      (void)memset(ti_hi, 0, sizeof(ti_hi));
      {
        int64_t sz_o = 8, st1 = 1, sz_i = 16;
        int32_t d1 = 1;
        (void)memcpy(ti_ho, &pa, 8U); (void)memcpy(ti_ho + 8U, &sz_o, 8U);
        (void)memcpy(ti_ho + 208U, &st1, 8U); (void)memcpy(ti_ho + 408U, &d1, 4U);
        (void)memcpy(ti_hi, &pb, 8U); (void)memcpy(ti_hi + 8U, &sz_i, 8U);
        (void)memcpy(ti_hi + 208U, &st1, 8U); (void)memcpy(ti_hi + 408U, &d1, 4U);
      }
      int64_t nbins = 8, ntot = 16;
      float mn_f = 2.0f, mx_f = 2.0f;
      void* p_hc[7] = {ti_ho, ti_hw, ti_hi, &nbins, &mn_f, &mx_f, &ntot};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_hc, b118_mod,
              "_ZN2at4cuda17kernelHistogram1DIfflLi1ELi2ELin1ELNS0_23CUDAHistogramMemoryTypeE1E"
              "ZNS0_21CUDA_tensor_histogramIffLb0EEE") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_hc, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_hc,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(8) &&
              entries[5].value == UINT64_C(0x114) &&
              entries[6].value == UINT64_C(16) &&
              entries[11].value == UINT64_C(0x3fc00000) && /* 1.5f */
              entries[12].value == UINT64_C(0x40200000),   /* 2.5f */
          457);

      /* torch.cummax (innermost) & torch.cummin (outer) -> mode 14 / 0x118, write_mask=0x05. */
      CUfunction fn_cmax = (CUfunction)0, fn_cmin = (CUfunction)0;
      uint64_t pidx = (uint64_t)d_idx;
      int32_t nr = 3, rs = 8;
      uint32_t uo = 2U, ui = 3U, ud = 4U;
      void* p_cmax[5] = {&pb, &pa, &pidx, &nr, &rs};
      void* p_cmin[6] = {&pb, &pa, &pidx, &uo, &ui, &ud};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_cmax, b118_mod,
              "_ZN2at6native45tensor_kernel_scan_innermost_dim_with_indicesIfSt13greater_equalIfE"
              "EEvPKT_PS4_PliijjS4_T0_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_cmin, b118_mod,
                  "_ZN2at6native41tensor_kernel_scan_outer_dim_with_indicesIfSt10less_equalIfE"
                  "EEvPKT_PS4_PljjjS4_T0_") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_cmax, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cmax,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(3) &&
              entries[5].value == UINT64_C(0x118) &&
              (entries[0].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
              (entries[1].flags & MF_ARGUMENT_BUFFER_WRITE) == UINT32_C(0) &&
              (entries[2].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
              cuLaunchKernel(fn_cmin, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_cmin,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(6) &&
              entries[5].value == (UINT64_C(0x118) | (UINT64_C(1) << 9U)) &&
              entries[10].value == UINT64_C(3),
          458);

      /* torch.diag (1D->2D & 2D->1D) -> mode 15 / 0x11C + O(1) route cache hit on 2nd launch. */
      CUfunction fn_diag = (CUfunction)0;
      uint32_t d0 = 4U, d1 = 5U, sm0 = 0U, sm1 = 1U;
      int32_t dk = 1;
      void* p_dg0[6] = {&pa, &pb, &d0, &d1, &dk, &sm0};
      void* p_dg1[6] = {&pa, &pb, &d0, &d1, &dk, &sm1};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_diag, b118_mod, "diag_cuda_kernel_f32") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_diag, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_dg0,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(25) &&
              entries[5].value == UINT64_C(0x11c) &&
              entries[11].value == UINT64_C(1) &&
              /* Second launch hits O(1) route cache directly! */
              cuLaunchKernel(fn_diag, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_dg1,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(4) &&
              entries[5].value == (UINT64_C(0x11c) | (UINT64_C(1) << 9U)),
          459);

      /* F.kl_div backward -> general-bwd-elem-f32 MODE 108 (log_target=0 & log_target=1). */
      CUfunction fn_kl = (CUfunction)0;
      uint32_t kn = 16U;
      uint8_t lt0 = UINT8_C(0), lt1 = UINT8_C(1);
      void* p_kl0[6] = {&pa, &pb, &pc, &pd, &kn, &lt0};
      void* p_kl1[6] = {&pa, &pb, &pc, &pd, &kn, &lt1};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_kl, b118_mod, "kl_div_backward_kernel_f32") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_kl, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_kl0,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(16) &&
              (entries[5].value & UINT64_C(0xff)) == UINT64_C(108) &&
              entries[6].value == UINT64_C(0) &&
              cuLaunchKernel(fn_kl, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_kl1,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (entries[5].value & UINT64_C(0xff)) == UINT64_C(108) &&
              entries[6].value == UINT64_C(0x3f800000),
          460);
    }

    /* 7. torch.unique / unique_consecutive (general DeviceSelect, DeviceRadixSort f32,
          DeviceReduceByKey RLE, adjacent_difference, DeviceScan i32->i64, scatter, unique_inverse)
          + masked softmax_warp_forward & softmax_warp_backward + cached unsupported 0xFFFF. */
    {
      CUfunction fn_sel = (CUfunction)0, fn_rs = (CUfunction)0, fn_rle = (CUfunction)0;
      CUfunction fn_ad = (CUfunction)0, fn_sc = (CUfunction)0, fn_scat = (CUfunction)0;
      CUfunction fn_ui = (CUfunction)0, fn_msf = (CUfunction)0, fn_msb = (CUfunction)0;
      CUfunction fn_unk = (CUfunction)0;
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b, pc = (uint64_t)d_c, pd = (uint64_t)d_d,
               pe = (uint64_t)d_e, pidx = (uint64_t)d_idx;
      uint64_t zero64 = UINT64_C(0);
      int32_t n16 = 16;
      uint32_t u16 = 16U;
      int64_t n16_64 = 16;
      uint32_t dummy = 0U;
      void* p_sel[8] = {&pa, &dummy, &pb, &pc, &dummy, &dummy, &dummy, &n16};
      void* p_rs[5] = {&pa, &pb, &pc, &pd, &n16_64};
      void* p_rle[10] = {&pa, &pb, &dummy, &pc, &pd, &dummy, &dummy, &dummy, &dummy, &n16};
      void* p_ad[3] = {&n16_64, &pa, &pb};
      void* p_sc[7] = {&pb, &pc, &dummy, &dummy, &dummy, &dummy, &n16};
      void* p_scat[4] = {&n16_64, &pc, &pidx, &pd};
      void* p_ui0[4] = {&pd, &pa, &zero64, &u16};
      void* p_ui1[4] = {&pd, &pa, &pidx, &u16};
      int32_t sm_r = 4, sm_c = 8, sm_cs = 2;
      uint8_t sm_ut = UINT8_C(1);
      void* p_msf[8] = {&pa, &pb, &sm_r, &sm_c, &sm_c, &pe, &sm_cs, &sm_ut};
      void* p_msb[7] = {&pa, &pb, &pc, &sm_r, &sm_c, &sm_c, &pe};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_sel, b118_mod,
              "_ZN14at_cuda_detail3cub23DeviceSelectSweepKernelINS0_6detail"
              "24device_select_policy_hubIfNS0_8NullTypeEiLb0ELb0EE9Policy900E"
              "PKfPS4_PfPlNS0_13ScanTileStateIiLb1EEES4_N4cuda3std3__48equal_toIvEEiLb0EE") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_rs, b118_mod,
                  "_ZN14at_cuda_detail3cub31DeviceRadixSortSingleTileKernelINS0_21"
                  "DeviceRadixSortPolicyIfNS0_8NullTypeEyE9Policy900ELb0EfS3_yEE") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_rle, b118_mod,
                  "_ZN14at_cuda_detail3cub23DeviceReduceByKeyKernelINS0_6detail"
                  "35device_run_length_encode_policy_hubIlfE9Policy900EPKfPf"
                  "NS0_21ConstantInputIteratorIliEEPlSB_NS0_24ReduceByKeyScanTileStateIliLb1EEE"
                  "N4cuda3std3__48equal_toIvEENSG_4plusIvEEilEE") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_ad, b118_mod,
                  "_ZN2at6native8internal45_GLOBAL__N__8f8ab667_12_UniqueCub_cu_fdb07b41"
                  "26adjacent_difference_kernelIPKfEEvlT_Pi") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_sc, b118_mod,
                  "_ZN14at_cuda_detail3cub16DeviceScanKernelINS0_16DeviceScanPolicyIi"
                  "N4cuda3std3__44plusIvEEE9Policy900EPKiPlNS0_13ScanTileStateIiLb1EEES7_"
                  "NS0_8NullTypeEiiEE") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_scat, b118_mod,
                  "_ZN2at6native8internal45_GLOBAL__N__8f8ab667_12_UniqueCub_cu_fdb07b41"
                  "14scatter_kernelElPKlS4_Pl") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_ui, b118_mod, "unique_inverse_kernel_f32") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_msf, b118_mod,
                  "_ZN43_GLOBAL__N__b6de9c8c_10_SoftMax_cu_9f978f63"
                  "20softmax_warp_forwardIfffLi3ELb0ELb1EEEvPT0_PKT_iiiPKbib") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_msb, b118_mod,
                  "_ZN43_GLOBAL__N__b6de9c8c_10_SoftMax_cu_9f978f63"
                  "21softmax_warp_backwardIfffLi3ELb0ELb1EEEvPT0_PKT_S5_iiiPKb") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_unk, b118_mod, "unknown_batch118_kernel_xyz") == CUDA_SUCCESS,
          461);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_sel, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                         UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_sel,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              prev_entries[5].value == (UINT64_C(11) | (UINT64_C(4) << 4U) | (UINT64_C(6) << 8U) |
                                        (UINT64_C(2) << 12U)) &&
              entries[5].value == (UINT64_C(11) | (UINT64_C(4) << 4U) | (UINT64_C(5) << 8U) |
                                   (UINT64_C(2) << 12U)) &&
              cuLaunchKernel(fn_rs, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rs,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_rle, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_rle,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              prev_entries[5].value == (UINT64_C(11) | (UINT64_C(4) << 4U) | (UINT64_C(7) << 8U)) &&
              entries[5].value == (UINT64_C(11) | (UINT64_C(4) << 4U) | (UINT64_C(5) << 8U) |
                                   (UINT64_C(2) << 12U)) &&
              cuLaunchKernel(fn_ad, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ad,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_sc, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_sc,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_scat, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_scat,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_ui, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ui0,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(11) | (UINT64_C(4) << 4U) | (UINT64_C(8) << 8U)) &&
              cuLaunchKernel(fn_ui, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ui1,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(11) | (UINT64_C(4) << 4U) | (UINT64_C(8) << 8U) |
                                   (UINT64_C(4) << 12U)) &&
              cuLaunchKernel(fn_msf, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_msf,
                             (void**)0) == CUDA_SUCCESS &&
              cuLaunchKernel(fn_msb, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_msb,
                             (void**)0) == CUDA_SUCCESS &&
              /* Unsupported kernel caches 0xFFFF and rejects cleanly on both launches. */
              cuLaunchKernel(fn_unk, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ui0,
                             (void**)0) == CUDA_ERROR_NOT_SUPPORTED &&
              cuLaunchKernel(fn_unk, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_ui0,
                             (void**)0) == CUDA_ERROR_NOT_SUPPORTED,
          462);
    }

    /* 8. cuBLAS Level-1 BLAS driver hook (metaflux_cublas_level1_f32: op 0..4, contig & strided). */
    {
      static const char l1_ptx[] =
          ".version 9.0\n.target sm_70\n.address_size 64\n"
          ".visible .entry metaflux_cublas_level1_f32(\n"
          "  .param .u64 dst, .param .u64 src, .param .u32 op, .param .u32 n,\n"
          "  .param .u32 incx, .param .u32 incy, .param .u32 alpha_bits\n){ ret; }\n";
      uint8_t kreq[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + sizeof(l1_ptx) - 1U];
      CUmodule l1_mod = (CUmodule)0;
      CUfunction l1_fn = (CUfunction)0;
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b;
      uint32_t op = 0U, n = 16U, incx = 1U, incy = 1U, abits = UINT32_C(0x40000000);
      void* p_l1[7] = {&pa, &pb, &op, &n, &incx, &incy, &abits};
      mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)kreq,
                                       MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                       MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
                                       MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                       sizeof(kreq));
      (void)memcpy(kreq + MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1, l1_ptx, sizeof(l1_ptx) - 1U);
      MF_TEST_REQUIRE(
          cuModuleLoadData(&l1_mod, kreq) == CUDA_SUCCESS &&
              cuModuleGetFunction(&l1_fn, l1_mod, "metaflux_cublas_level1_f32") == CUDA_SUCCESS &&
              /* op=0 Saxpy contig & strided */
              cuLaunchKernel(l1_fn, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_l1, (void**)0) ==
                  CUDA_SUCCESS,
          463);
      incx = 2U;
      incy = 3U;
      MF_TEST_REQUIRE(
          cuLaunchKernel(l1_fn, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_l1, (void**)0) ==
              CUDA_SUCCESS,
          463);
      /* op=1 Scopy strided */
      op = 1U;
      MF_TEST_REQUIRE(
          cuLaunchKernel(l1_fn, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_l1, (void**)0) ==
              CUDA_SUCCESS,
          463);
      /* op=2 Sscal contig & strided */
      op = 2U;
      incx = 1U;
      MF_TEST_REQUIRE(
          cuLaunchKernel(l1_fn, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_l1, (void**)0) ==
              CUDA_SUCCESS,
          463);
      incx = 2U;
      MF_TEST_REQUIRE(
          cuLaunchKernel(l1_fn, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_l1, (void**)0) ==
              CUDA_SUCCESS,
          463);
      /* op=3 Snrm2 & op=4 Sasum */
      op = 3U;
      MF_TEST_REQUIRE(
          cuLaunchKernel(l1_fn, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_l1, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == ((UINT64_C(1) << 4U) | (UINT64_C(4) << 12U)),
          463);
      op = 4U;
      MF_TEST_REQUIRE(
          cuLaunchKernel(l1_fn, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_l1, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value ==
                  ((UINT64_C(1) << 4U) | (UINT64_C(4) << 12U) | (UINT64_C(1) << 16U)) &&
              cuModuleUnload(l1_mod) == CUDA_SUCCESS,
          463);
    }

    /* 9. O(1) route cache slot-reuse reset: unload library & reuse function slot with new kernel. */
    MF_TEST_REQUIRE(cuLibraryUnload(b118_lib) == CUDA_SUCCESS &&
                        cuLibraryLoadData(&b118_lib, ".version 9.0\n", (CUjit_option*)0,
                                          (void**)0, UINT32_C(0), (CUjit_option*)0, (void**)0,
                                          UINT32_C(0)) == CUDA_SUCCESS &&
                        cuLibraryGetModule(&b118_mod, b118_lib) == CUDA_SUCCESS,
                    464);
    {
      CUfunction fn_reused = (CUfunction)0;
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b, pc = (uint64_t)d_c, pd = (uint64_t)d_d;
      uint32_t kn = 8U;
      uint8_t lt0 = UINT8_C(0);
      void* p_kl[6] = {&pa, &pb, &pc, &pd, &kn, &lt0};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_reused, b118_mod, "kl_div_backward_kernel_f32") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_reused, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), (CUstream)0, p_kl,
                             (void**)0) == CUDA_SUCCESS &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
          464);
    }

    MF_TEST_REQUIRE(cuLibraryUnload(b118_lib) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_idx) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_e) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_d) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_c) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_b) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_a) == CUDA_SUCCESS &&
                        cuCtxDestroy_v2(context) == CUDA_SUCCESS,
                    465);
    context = (CUcontext)0;
  }

  /* Batch 119: #196 sum/mean legacy routing, fused_adam 16B align + cnt>>3 grid,
     F.silu(f32) -> general-gelu-f32 mode 2, fmha-bwd packed-QKV CoopMat, route/mat
     cache + pending_slot_hint wrap-around, Conv1d/col2im vec4/vec8, and all Batch 119
     PyTorch op closure routes. */
  {
    CUlibrary b119_lib = (CUlibrary)0;
    CUmodule b119_mod = (CUmodule)0;
    CUdeviceptr b_a = (CUdeviceptr)0, b_b = (CUdeviceptr)0, b_c = (CUdeviceptr)0;
    CUdeviceptr b_d = (CUdeviceptr)0, b_e = (CUdeviceptr)0, b_f = (CUdeviceptr)0;
    CUdeviceptr b_idx = (CUdeviceptr)0;
    mf_argument_block_header_v1 hdr, prev_hdr;
    mf_argument_entry_v1 entries[16], prev_entries[16];
    MF_TEST_REQUIRE(
        cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&b_a, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&b_b, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&b_c, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&b_d, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&b_e, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&b_f, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&b_idx, (size_t)262144) == CUDA_SUCCESS &&
            cuLibraryLoadData(&b119_lib, ".version 9.0\n", (CUjit_option*)0, (void**)0,
                              UINT32_C(0), (CUjit_option*)0, (void**)0, UINT32_C(0)) ==
                CUDA_SUCCESS &&
            cuLibraryGetModule(&b119_mod, b119_lib) == CUDA_SUCCESS,
        466);

    /* 1. #196 sum-f32/mean-f32 (4 -> legacy, 6 -> strided) vs sum-i32/i64 (6 -> legacy, 4 -> strided). */
    {
      CUfunction fn_sf = (CUfunction)0, fn_mf = (CUfunction)0;
      CUfunction fn_si = (CUfunction)0, fn_sl = (CUfunction)0;
      CUfunction fn_mm = (CUfunction)0, fn_ns = (CUfunction)0;
      uint8_t rcfg[1280];
      void* p_rcfg[1] = {rcfg};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_sf, b119_mod,
              "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_14func_wrapper_tIf"
              "ZNS0_11sum_functorIfffEclERNS_14TensorIteratorEEUlffE_EEjfLi4ELi4EEEEEvT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mf, b119_mod,
                  "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_7MeanOpsIfffEE"
                  "jfLi4ELi4EEEEEvT1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_si, b119_mod,
                  "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIiNS0_14func_wrapper_tIi"
                  "ZNS0_11sum_functorIiiiEclERNS_14TensorIteratorEEUliiE_EEjiLi4ELi4EEEEEvT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_sl, b119_mod,
                  "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIlNS0_14func_wrapper_tIl"
                  "ZNS0_11sum_functorIlllEclERNS_14TensorIteratorEEUlllE_EEjlLi4ELi4EEEEEvT1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mm, b119_mod,
                  "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_9MinMaxOpsIffiEE"
                  "jfLi4ELi4EEEEEvT1_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_ns, b119_mod,
                  "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_9NanSumOpsIffEE"
                  "jfLi4ELi4EEEEEvT1_") == CUDA_SUCCESS,
          466);
      /* Build synthetic ReduceOp buffer at roff=984, oco=476, ico=72, cfo=8 (num_inputs at +12). */
      (void)memset(rcfg, 0, sizeof(rcfg));
      {
        const uint32_t roff = UINT32_C(984);
        const uint32_t oco = roff - UINT32_C(508);
        const uint32_t ico = oco - UINT32_C(404);
        const uint32_t cfo = ico - UINT32_C(64);
        int32_t cv[3] = {4, 4, 1};
        int32_t in_dims = 1, out_dims = 1;
        uint32_t in_sz = 4U, in_st = 4U, out_sz = 1U;
        uint32_t out_st2[2] = {4U, 16U};
        uint64_t ps = (uint64_t)b_a, pd0 = (uint64_t)b_b, pd1 = (uint64_t)b_c;
        (void)memcpy(rcfg + cfo, cv, sizeof(cv));
        (void)memcpy(rcfg + ico, &in_dims, sizeof(in_dims));
        (void)memcpy(rcfg + ico + 4U, &in_sz, sizeof(in_sz));
        (void)memcpy(rcfg + ico + 304U, &in_st, sizeof(in_st));
        (void)memcpy(rcfg + oco, &out_dims, sizeof(out_dims));
        (void)memcpy(rcfg + oco + 4U, &out_sz, sizeof(out_sz));
        (void)memcpy(rcfg + oco + 304U, out_st2, sizeof(out_st2));
        (void)memcpy(rcfg + roff, &ps, sizeof(ps));
        (void)memcpy(rcfg + roff + 8U, &pd0, sizeof(pd0));
        /* f32 sum/mean with num_inputs=4 -> legacy 4-entry kernel */
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_sf, 1U, 1U, 1U, 64U, 1U, 1U, 0U, (CUstream)0, p_rcfg, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(4) &&
                cuLaunchKernel(fn_mf, 1U, 1U, 1U, 64U, 1U, 1U, 0U, (CUstream)0, p_rcfg,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(4),
            466);
        /* i32 sum with num_inputs=4 -> general-reduce-strided (16 entries) */
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_si, 1U, 1U, 1U, 64U, 1U, 1U, 0U, (CUstream)0, p_rcfg, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(16),
            466);
        /* Change num_inputs=6: f32 -> strided (16 entries), i32 -> legacy (4 entries) */
        cv[1] = 6;
        in_sz = 6U;
        (void)memcpy(rcfg + cfo, cv, sizeof(cv));
        (void)memcpy(rcfg + ico + 4U, &in_sz, sizeof(in_sz));
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_sf, 1U, 1U, 1U, 64U, 1U, 1U, 0U, (CUstream)0, p_rcfg, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(16) &&
                cuLaunchKernel(fn_mf, 1U, 1U, 1U, 64U, 1U, 1U, 0U, (CUstream)0, p_rcfg,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(16) &&
                cuLaunchKernel(fn_si, 1U, 1U, 1U, 64U, 1U, 1U, 0U, (CUstream)0, p_rcfg,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(4),
            466);
        /* i64 sum with num_inputs=6 -> legacy (4 entries; config starts at offset 16, count at 20) */
        (void)memset(rcfg, 0, sizeof(rcfg));
        cv[0] = 8;
        cv[1] = 6;
        cv[2] = 1;
        in_sz = 6U;
        in_st = 8U;
        out_st2[0] = 8U;
        out_st2[1] = 48U;
        (void)memcpy(rcfg + UINT32_C(16), cv, sizeof(cv));
        (void)memcpy(rcfg + UINT32_C(80), &in_dims, sizeof(in_dims));
        (void)memcpy(rcfg + UINT32_C(84), &in_sz, sizeof(in_sz));
        (void)memcpy(rcfg + UINT32_C(384), &in_st, sizeof(in_st));
        (void)memcpy(rcfg + UINT32_C(484), &out_dims, sizeof(out_dims));
        (void)memcpy(rcfg + UINT32_C(488), &out_sz, sizeof(out_sz));
        (void)memcpy(rcfg + UINT32_C(788), out_st2, sizeof(out_st2));
        (void)memcpy(rcfg + UINT32_C(992), &ps, sizeof(ps));
        (void)memcpy(rcfg + UINT32_C(1000), &pd0, sizeof(pd0));
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_sl, 1U, 1U, 1U, 64U, 1U, 1U, 0U, (CUstream)0, p_rcfg, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(4),
            466);
        /* MinMaxOps (aminmax -> 2 subphases: op=3 min, op=2 max) & NanSumOps (op_ext=6). */
        (void)memset(rcfg, 0, sizeof(rcfg));
        cv[0] = 4;
        cv[1] = 16;
        cv[2] = 4;
        in_sz = 16U;
        in_st = 4U;
        out_sz = 4U;
        out_st2[0] = 4U;
        out_st2[1] = 64U;
        (void)memcpy(rcfg + cfo, cv, sizeof(cv));
        (void)memcpy(rcfg + ico, &in_dims, sizeof(in_dims));
        (void)memcpy(rcfg + ico + 4U, &in_sz, sizeof(in_sz));
        (void)memcpy(rcfg + ico + 304U, &in_st, sizeof(in_st));
        (void)memcpy(rcfg + oco, &out_dims, sizeof(out_dims));
        (void)memcpy(rcfg + oco + 4U, &out_sz, sizeof(out_sz));
        (void)memcpy(rcfg + oco + 304U, out_st2, sizeof(out_st2));
        (void)memcpy(rcfg + roff, &ps, sizeof(ps));
        (void)memcpy(rcfg + roff + 8U, &pd0, sizeof(pd0));
        (void)memcpy(rcfg + roff + 16U, &pd1, sizeof(pd1));
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_mm, 1U, 1U, 1U, 64U, 1U, 1U, 0U, (CUstream)0, p_rcfg, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                ((prev_entries[4].value >> 2U) & UINT64_C(3)) == UINT64_C(3) &&
                ((entries[4].value >> 2U) & UINT64_C(3)) == UINT64_C(2) &&
                cuLaunchKernel(fn_ns, 1U, 1U, 1U, 64U, 1U, 1U, 0U, (CUstream)0, p_rcfg,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                ((entries[4].value >> 12U) & UINT64_C(0xF)) == UINT64_C(6),
            467);
      }
    }

    /* 2. fused_adam BF16 16B align + cnt>>3 grid + odd tail + unaligned 8B scalar fallback. */
    {
      CUfunction fn_adam_bf = (CUfunction)0;
      uint8_t meta[4096];
      uint64_t step_p = (uint64_t)b_f, lr_p = 0, gs_p = 0, fi_p = 0;
      uint8_t dummy_f = UINT8_C(0), a_max = UINT8_C(0);
      double lr = 1e-3, beta1 = 0.9, beta2 = 0.999, wd = 0.01, eps = 1e-8;
      void* p_adam[11] = {meta, &dummy_f, &lr_p, &lr,   &beta1, &beta2,
                          &wd,  &eps,     &a_max, &gs_p, &fi_p};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_adam_bf, b119_mod,
              "_ZN2at6native25multi_tensor_apply_kernelINS0_32FusedOptimizerTensorListMetadata"
              "ILi4EEENS0_17FusedAdamMathFunctorIN3c108BFloat16ELi4ELNS0_8ADAM_MODE1ELb0EEEJPKd"
              "dddddbfPKfS8_EEEEviT_T0_DpT1_") == CUDA_SUCCESS,
          468);
      /* depth=4, max_t=36 -> numel_off=1152, steps_off=1440, b2t_off=1728, b2c_off=2048 */
      (void)memset(meta, 0, sizeof(meta));
      {
        uint64_t addrs[4] = {(uint64_t)b_a, (uint64_t)b_b, (uint64_t)b_c, (uint64_t)b_d};
        int64_t numel_2048 = INT64_C(2048);
        int64_t numel_10 = INT64_C(10);
        int32_t chunk0 = 0;
        (void)memcpy(meta + 0U * 36U * 8U, &addrs[0], 8U);
        (void)memcpy(meta + 1U * 36U * 8U, &addrs[1], 8U);
        (void)memcpy(meta + 2U * 36U * 8U, &addrs[2], 8U);
        (void)memcpy(meta + 3U * 36U * 8U, &addrs[3], 8U);
        (void)memcpy(meta + 1152U, &numel_2048, 8U);
        (void)memcpy(meta + 1440U, &step_p, 8U);
        meta[1728] = UINT8_C(0);
        (void)memcpy(meta + 2048U, &chunk0, 4U);
        /* 16B aligned cnt=2048 -> vec8 bit (1<<8), grid_x = ((2048>>3)+127)/128 = 2 */
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_adam_bf, 1U, 1U, 1U, 512U, 1U, 1U, 0U, (CUstream)0, p_adam,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                (entries[10].value & (UINT64_C(1) << 8U)) != UINT64_C(0) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2),
            468);
        /* 16B aligned odd tail cnt=10 -> vec8 bit (1<<8), grid_x = 1 */
        (void)memcpy(meta + 1152U, &numel_10, 8U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_adam_bf, 1U, 1U, 1U, 512U, 1U, 1U, 0U, (CUstream)0, p_adam,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                (entries[10].value & (UINT64_C(1) << 8U)) != UINT64_C(0) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1),
            468);
        /* 8B aligned (not 16B!) cnt=2048 -> scalar fallback (vec bit 0, grid_x = 16) */
        addrs[0] = (uint64_t)b_a + UINT64_C(8);
        (void)memcpy(meta + 0U * 36U * 8U, &addrs[0], 8U);
        (void)memcpy(meta + 1152U, &numel_2048, 8U);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_adam_bf, 1U, 1U, 1U, 512U, 1U, 1U, 0U, (CUstream)0, p_adam,
                           (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                (entries[10].value & (UINT64_C(1) << 8U)) == UINT64_C(0) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16),
            468);
      }
    }

    /* 3. F.silu(f32) >= 64 -> general-gelu-f32 mode 2 (vec4), < 64 -> legacy silu-f32;
       plus route/mat cache warm launches & pending_slot_hint wrap-around (>128 launches). */
    {
      CUfunction fn_silu = (CUfunction)0;
      uint32_t cnt = UINT32_C(16);
      uint64_t dummy_f = UINT64_C(0);
      void* darr[2] = {(void*)(uintptr_t)b_a, (void*)(uintptr_t)b_b};
      void* p_silu[3] = {&cnt, &dummy_f, darr};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_silu, b119_mod,
              "_ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_11silu_kernelERNS_18"
              "TensorIteratorBaseEENKUlvE_clEvENKUlvE_clEvEUlfE_St5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_silu, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_silu,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(5) && entries[4].value == UINT64_C(16),
          469);
      cnt = UINT32_C(128);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_silu, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_silu, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[2].value == UINT64_C(128) &&
              entries[3].value == (UINT64_C(2) | UINT64_C(0x100)) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1),
          469);
      /* Exercise warm route/mat cache + pending_slot_hint wrap-around (>128 async launches). */
      for (uint32_t wi = UINT32_C(0); wi < UINT32_C(140); ++wi) {
        MF_TEST_REQUIRE(cuLaunchKernel(fn_silu, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_silu,
                                       (void**)0) == CUDA_SUCCESS,
                        469);
      }
      MF_TEST_REQUIRE(cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                          mf_cuda_provider_test_pending_count_v1() == UINT32_C(0),
                      469);
    }

    /* 4. Conv1d im2col & col2im 3x3 s=1 p=1 vec4/vec8 dispatch. */
    {
      CUfunction fn_im1d = (CUfunction)0, fn_c2i_bf = (CUfunction)0;
      int64_t n_im = 64, h1 = 1, w16 = 16, kh1 = 1, kw3 = 3, ph0 = 0, pw1 = 1, sh1 = 1, sw1 = 1;
      int64_t dh1 = 1, dw1 = 1, oh1 = 1, ow16 = 16;
      uint64_t p_src = (uint64_t)b_a, p_dst = (uint64_t)b_b;
      void* p_im1d[15] = {&n_im, &p_src, &h1, &w16, &kh1, &kw3, &ph0, &pw1,
                          &sh1,  &sw1,   &dh1, &dw1, &oh1, &ow16, &p_dst};
      int64_t n_c2i = 128, h4 = 4, k3 = 3, p1 = 1, s1 = 1, d1 = 1;
      void* p_c2i[15] = {&n_c2i, &p_src, &h4, &w16, &k3, &k3, &p1, &p1,
                         &s1,    &s1,    &d1, &d1,  &h4, &w16, &p_dst};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_im1d, b119_mod, "_ZN2at6native13im2col_kernelIfEEvlPKT_llllllllllllPT_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_im1d, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_im1d,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              ((entries[3].value >> 3U) & UINT64_C(3)) == UINT64_C(2) &&
              entries[2].value == UINT64_C(16),
          470);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_c2i_bf, b119_mod,
              "_ZN2at6native13col2im_kernelIN3c108BFloat16EfEEvlPKT_lllllllllllllPT_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_c2i_bf, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_c2i,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              ((entries[3].value >> 3U) & UINT64_C(3)) == UINT64_C(3) &&
              (entries[3].value & UINT64_C(4)) != UINT64_C(0) &&
              entries[2].value == UINT64_C(16) && entries[12].value == UINT64_C(16),
          470);
    }

    /* 5. Batch 119 Part C: Spatial Softmax fwd/bwd, NLLLoss2d, renorm, pdist, max_unpool2d,
       vol2col/vol2im, max_pool3d/avg_pool3d, upsample_nearest3d/trilinear3d, compute_mode,
       float32 -> int64 cast (torch.quantile). */
    {
      CUfunction fn_smf = (CUfunction)0, fn_smb = (CUfunction)0;
      CUfunction fn_nllf = (CUfunction)0, fn_nlls = (CUfunction)0, fn_nllb = (CUfunction)0;
      CUfunction fn_ren = (CUfunction)0, fn_pd = (CUfunction)0, fn_pdb = (CUfunction)0;
      CUfunction fn_unpf = (CUfunction)0, fn_unpb = (CUfunction)0;
      CUfunction fn_v2c = (CUfunction)0, fn_v2i = (CUfunction)0;
      CUfunction fn_m3f = (CUfunction)0, fn_m3b = (CUfunction)0, fn_a3f = (CUfunction)0;
      CUfunction fn_un3f = (CUfunction)0, fn_un3b = (CUfunction)0;
      CUfunction fn_ut3f = (CUfunction)0, fn_ut3b = (CUfunction)0;
      CUfunction fn_mode = (CUfunction)0, fn_f2i64 = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_smf, b119_mod,
              "_ZN2at6native26cunn_SpatialSoftMaxForwardIfffiNS0_25LogSoftMaxForwardEpilogueEEE"
              "vPT1_PKT_T2_S9_S9_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_smb, b119_mod,
                  "_ZN2at6native27cunn_SpatialSoftMaxBackwardIfffiNS0_26LogSoftMaxBackwardEpilogue"
                  "EEEvPT1_PKT_S7_T2_S9_S9_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_nllf, b119_mod,
                  "_ZN2at6native25nll_loss2d_forward_kernelIffiEEvPT_S4_PKS3_PKlS6_iiil") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_nlls, b119_mod,
                  "_ZN2at6native38nll_loss2d_forward_size_average_kernelIfEEvPT_PKS3_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_nllb, b119_mod,
                  "_ZN2at6native26nll_loss2d_backward_kernelIfEEvPT_PKS3_PKlS6_S6_biiil") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_ren, b119_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_24renorm_scale_factor_impl"
                  "IfEEvRNS_18TensorIteratorBaseEdENKUlvE_clEvEUlfE_St5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_pd, b119_mod,
                  "_ZN2at6native22pdist_kernel_cuda_implIfNS0_5distsIfE3twoEEEvPT_PKS4_lllT0_f") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_pdb, b119_mod,
                  "_ZN2at6native31pdist_backward_kernel_cuda_implIfNS0_5distsIfE3twoEEEvPT_PKS4_"
                  "S7_S7_fllllT0_") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_unpf, b119_mod,
                  "_ZN2at6native30max_unpooling2d_forward_kernelIfEEvlPKT_PKllllllPS2_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_unpb, b119_mod,
                  "_ZN2at6native31max_unpooling2d_backward_kernelIfEEvlPKT_PKllllllPS2_") ==
                  CUDA_SUCCESS,
          471);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_v2c, b119_mod,
                              "_ZN2at6native14vol2col_kernelIfEEvlPKT_llllllllllllllllPT_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_v2i, b119_mod,
                                  "_ZN2at6native13vol2im_kernelIffEEvlPKT_lllllllllllllllllPT_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_m3f, b119_mod,
                  "_ZN2at6native40max_pool3d_with_indices_single_out_frameIfEEvPKT_PS3_Pl"
                  "iiiiiiiiiiiiiiiiiiiiib") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_m3b, b119_mod,
                  "_ZN2at6native49max_pool3d_with_indices_backward_single_out_frameIfEEvPT_PKS3_"
                  "PKliiiiiiiiib") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_a3f, b119_mod,
                  "_ZN2at6native29avg_pool3d_cuda_update_outputILi2EffEEvPTA4PTA4iiiiiiiibii") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_un3f, b119_mod,
                  "_ZN2at6native28upsample_nearest3d_out_frameIfEEvPKT_mmmmmmmmPS3_fff") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_un3b, b119_mod,
                  "_ZN2at6native37upsample_nearest3d_backward_out_frameIfEEvPKT_mmmmmmmmPS3_fff") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_ut3f, b119_mod,
                  "_ZN2at6native30upsample_trilinear3d_out_frameIffEEviT0_S3_S3_bPTA5PTA5") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_ut3b, b119_mod,
                  "_ZN2at6native39upsample_trilinear3d_backward_out_frameIffEEviT0_S3_S3_bPTA5PTA5") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mode, b119_mod,
                  "_ZN2at6native12compute_modeIfmEEvPKT_NS_4cuda6detail10TensorInfoIS2_T0_EE"
                  "NS6_IlS7_EEll") == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_f2i64, b119_mod,
                  "_ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_copy_kernel_cuda"
                  "ERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE2_clEvEUllE_St5arrayIPcLm2EE"
                  "Li4E23TrivialOffsetCalculatorILi1EjESB_NS0_6memory12LoadWithCastILi1EEE"
                  "NSC_13StoreWithCastILi1EEEEEviT_T0_T2_T3_T4_T5_") == CUDA_SUCCESS,
          472);

      /* Spatial Softmax fwd (bit 31 | bit 29 | outer) & bwd */
      {
        uint64_t pa = (uint64_t)b_a, pb = (uint64_t)b_b, pc = (uint64_t)b_c;
        uint32_t outer = 2U, dim = 5U, inner = 16U;
        void* p_smf[5] = {&pa, &pb, &outer, &dim, &inner};
        void* p_smb[6] = {&pa, &pb, &pc, &outer, &dim, &inner};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_smf, 2U, 1U, 1U, 16U, 1U, 1U, 0U, (CUstream)0, p_smf, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[2].value == (UINT64_C(0x80000000) | (UINT64_C(1) << 29U) | UINT64_C(2)) &&
                entries[3].value == UINT64_C(5) && entries[4].value == UINT64_C(16) &&
                cuLaunchKernel(fn_smb, 2U, 1U, 1U, 16U, 1U, 1U, 0U, (CUstream)0, p_smb,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[3].value == (UINT64_C(0x80000000) | (UINT64_C(1) << 29U) | UINT64_C(2)) &&
                entries[4].value == UINT64_C(5) && entries[5].value == UINT64_C(16),
            473);
      }

      /* NLLLoss2d fwd / size_avg / bwd */
      {
        uint64_t po = (uint64_t)b_a, ptw = (uint64_t)b_b, pin = (uint64_t)b_c;
        uint64_t ptgt = (uint64_t)b_idx, pw = UINT64_C(0);
        int32_t nc = 5, ms = 16, bps = 1;
        int64_t ign = -100;
        uint8_t sa = 1;
        void* p_nf[9] = {&po, &ptw, &pin, &ptgt, &pw, &nc, &ms, &bps, &ign};
        void* p_ns[2] = {&po, &ptw};
        void* p_nb[10] = {&pin, &po, &ptgt, &pw, &ptw, &sa, &nc, &ms, &bps, &ign};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_nllf, 2U, 1U, 1U, 1024U, 1U, 1U, 0U, (CUstream)0, p_nf, (void**)0) ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_nlls, 1U, 1U, 1U, 1U, 1U, 1U, 0U, (CUstream)0, p_ns, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(84) &&
                cuLaunchKernel(fn_nllb, 2U, 1U, 1U, 1024U, 1U, 1U, 0U, (CUstream)0, p_nb,
                               (void**)0) == CUDA_SUCCESS,
            474);
      }

      /* renorm (mode 109) & pdist fwd/bwd (is_pdist bit 5) */
      {
        uint64_t pa = (uint64_t)b_a, pb = (uint64_t)b_b, pc = (uint64_t)b_c, pd = (uint64_t)b_d;
        uint32_t rcnt = 8U;
        void* r_darr[2] = {(void*)(uintptr_t)b_a, (void*)(uintptr_t)b_b};
        int64_t n6 = 6, m8 = 8, combs = 15, gs1 = 1;
        float maxn = 1.5f, pf = 2.0f;
        uint32_t maxn_bits = 0U;
        (void)memcpy(&maxn_bits, &maxn, sizeof(maxn_bits));
        void* p_ren[3] = {&rcnt, &maxn, r_darr};
        void* p_pd[5] = {&pa, &pb, &n6, &m8, &pf};
        void* p_pdb[9] = {&pa, &pb, &pc, &pd, &gs1, &n6, &m8, &combs, &pf};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_ren, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ren, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                (entries[5].value & UINT64_C(0xFF)) == UINT64_C(109) &&
                entries[6].value == (uint64_t)maxn_bits &&
                cuLaunchKernel(fn_pd, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pd, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                (entries[5].value & (UINT64_C(1) << 5U)) != UINT64_C(0) &&
                cuLaunchKernel(fn_pdb, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pdb,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                (entries[5].value & (UINT64_C(1) << 5U)) != UINT64_C(0),
            475);
      }

      /* max_unpool2d fwd/bwd (modes 21/22), vol2col/vol2im (bit 5) */
      {
        int64_t numel = 18, c3 = 3, ih3 = 3, iw3 = 3, oh6 = 6, ow6 = 6;
        uint64_t p_src = (uint64_t)b_a, p_idx = (uint64_t)b_idx, p_dst = (uint64_t)b_b;
        void* p_unp[9] = {&numel, &p_src, &p_idx, &c3, &ih3, &iw3, &oh6, &ow6, &p_dst};
        int64_t vn = 128;
        int32_t v32_d = 4, v32_k = 3, v32_p = 1, v32_s = 1, v32_dil = 1;
        uint32_t u32_d = 4U, u32_c = 2U, u32_k = 3U, u32_p = 1U, u32_s = 1U, u32_dil = 1U;
        void* p_v2c_full[21] = {&vn,     &p_src,  &v32_d, &v32_d, &v32_d, &v32_k,  &v32_k,
                                &v32_k,  &v32_p,  &v32_p, &v32_p, &v32_s, &v32_s,  &v32_s,
                                &v32_dil, &v32_dil, &v32_dil, &v32_d, &v32_d, &v32_d, &p_dst};
        void* p_v2i_full[22] = {&vn,     &p_src,  &u32_d,   &u32_d,   &u32_d,   &u32_c,
                                &u32_k,  &u32_k,  &u32_k,   &u32_p,   &u32_p,   &u32_p,
                                &u32_s,  &u32_s,  &u32_s,   &u32_dil, &u32_dil, &u32_dil,
                                &u32_d,  &u32_d,  &u32_d,   &p_dst};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_unpf, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_unp, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(0x414) &&
                cuLaunchKernel(fn_unpb, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_unp,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(0x418) &&
                cuLaunchKernel(fn_v2c, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_v2c_full,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[3].value == (UINT64_C(1) << 5U) &&
                cuLaunchKernel(fn_v2i, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_v2i_full,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[3].value == ((UINT64_C(1) << 5U) | (UINT64_C(1) << 2U)),
            476);
      }

      /* max_pool3d fwd/bwd (modes 23/24 with mf_pool3d_meta_cache), avg_pool3d fwd (mode 25),
         upsample_nearest3d fwd/bwd (modes 27/28), upsample_trilinear3d fwd/bwd (modes 29/30),
         compute_mode (topk + 2x index mode 16), float32 -> int64 cast (quantile). */
      {
        uint64_t p_in = (uint64_t)b_a, p_out = (uint64_t)b_b, p_idx = (uint64_t)b_idx;
        int32_t m3_iv[21] = {3, 4, 4, 4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, 0};
        uint8_t cl0 = UINT8_C(0);
        void* p_m3f[25];
        p_m3f[0] = &p_in;
        p_m3f[1] = &p_out;
        p_m3f[2] = &p_idx;
        for (uint32_t i = 0U; i < 21U; ++i) {
          p_m3f[3U + i] = &m3_iv[i];
        }
        p_m3f[24] = &cl0;
        int32_t m3b_iv[9] = {3, 4, 4, 4, 2, 2, 2, 2, 0};
        void* p_m3b[13] = {&p_in,      &p_out,     &p_idx,     &m3b_iv[0], &m3b_iv[1],
                           &m3b_iv[2], &m3b_iv[3], &m3b_iv[4], &m3b_iv[5], &m3b_iv[6],
                           &m3b_iv[7], &m3b_iv[8], &cl0};
        struct {
          uint64_t data;
          int64_t sizes[4];
          int64_t strides[4];
        } a3_in = {p_in, {2, 4, 4, 4}, {64, 16, 4, 1}},
          a3_out = {p_out, {2, 2, 2, 2}, {8, 4, 2, 1}};
        int32_t a3_i[8] = {3, 4, 1, 2, 2, 0, 1, 0};
        uint8_t cip1 = UINT8_C(1);
        int32_t offz0 = 0, div0 = 0;
        void* p_a3f[13] = {&a3_in,  &a3_out, &a3_i[0], &a3_i[1], &a3_i[2], &a3_i[3], &a3_i[4],
                           &a3_i[5], &a3_i[6], &a3_i[7], &cip1,   &offz0,   &div0};
        uint64_t u_n = 1, u_c = 2, u_d = 2, u_h = 2, u_w = 2, u_od = 4, u_oh = 4, u_ow = 4;
        float sc_f = 0.5f, sc_b = 2.0f;
        void* p_un3f[13] = {&p_in, &u_n, &u_c, &u_d, &u_h, &u_w, &u_od,
                            &u_oh, &u_ow, &p_out, &sc_f, &sc_f, &sc_f};
        void* p_un3b[13] = {&p_out, &u_n, &u_c, &u_od, &u_oh, &u_ow, &u_d,
                            &u_h,   &u_w, &p_in, &sc_b, &sc_b, &sc_b};
        struct {
          uint64_t data;
          int64_t sizes[5];
          int64_t strides[5];
        } pta5_a = {p_in, {1, 2, 2, 2, 2}, {16, 8, 4, 2, 1}},
          pta5_b = {p_out, {1, 2, 4, 4, 4}, {128, 64, 16, 4, 1}};
        int32_t t3_n = 128;
        uint8_t ac1 = UINT8_C(1);
        void* p_ut3f[7] = {&t3_n, &sc_f, &sc_f, &sc_f, &ac1, &pta5_a, &pta5_b};
        void* p_ut3b[7] = {&t3_n, &sc_f, &sc_f, &sc_f, &ac1, &pta5_a, &pta5_b};
        /* compute_mode: input_ptr, TensorInfo<f32,u64> vals, TensorInfo<i64,u64> idxs, slice_n, outer */
        uint8_t ti_val[416], ti_idx[416];
        int64_t sl_n = 4, out_n = 2;
        uint64_t sz2 = 2, st1 = 1;
        int32_t dims1 = 1;
        (void)memset(ti_val, 0, sizeof(ti_val));
        (void)memset(ti_idx, 0, sizeof(ti_idx));
        (void)memcpy(ti_val, &p_out, 8U);
        (void)memcpy(ti_val + 8U, &sz2, 8U);
        (void)memcpy(ti_val + 208U, &st1, 8U);
        (void)memcpy(ti_val + 408U, &dims1, 4U);
        (void)memcpy(ti_idx, &p_idx, 8U);
        (void)memcpy(ti_idx + 8U, &sz2, 8U);
        (void)memcpy(ti_idx + 208U, &st1, 8U);
        (void)memcpy(ti_idx + 408U, &dims1, 4U);
        void* p_mode[5] = {&p_in, ti_val, ti_idx, &sl_n, &out_n};
        /* float32 -> int64 cast (mf_route_32 src_dtype=6) */
        uint32_t cast_n = 8U;
        uint64_t cast_dummy = 0U;
        void* cast_darr[2] = {(void*)(uintptr_t)b_idx, (void*)(uintptr_t)b_a};
        uint8_t cast_dt6 = UINT8_C(6);
        void* p_f2i64[6] = {&cast_n, &cast_dummy, cast_darr, &cast_dummy, &cast_dummy, &cast_dt6};
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_m3f, 1U, 1U, 12U, 32U, 8U, 1U, 0U, (CUstream)0, p_m3f, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(0x41C) &&
                cuLaunchKernel(fn_m3b, 1U, 1U, 12U, 32U, 8U, 1U, 0U, (CUstream)0, p_m3b,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(0x420) &&
                entries[10].value == ((UINT64_C(2) << 20U) | (UINT64_C(2) << 10U) | UINT64_C(2)) &&
                cuLaunchKernel(fn_a3f, 1U, 1U, 4U, 32U, 8U, 1U, 0U, (CUstream)0, p_a3f,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == (UINT64_C(0x424) | (UINT64_C(1) << 6U)) &&
                entries[10].value == ((UINT64_C(3) << 20U) | (UINT64_C(4) << 10U) | UINT64_C(2)) &&
                cuLaunchKernel(fn_un3f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_un3f,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(0x42C) &&
                cuLaunchKernel(fn_un3b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_un3b,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(0x430) &&
                cuLaunchKernel(fn_ut3f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ut3f,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == (UINT64_C(0x434) | (UINT64_C(1) << 6U)) &&
                cuLaunchKernel(fn_ut3b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ut3b,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == (UINT64_C(0x438) | (UINT64_C(1) << 6U)) &&
                cuLaunchKernel(fn_mode, 2U, 1U, 1U, 64U, 1U, 1U, 0U, (CUstream)0, p_mode,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                prev_entries[5].value == (UINT64_C(1) << 13U) &&
                entries[5].value == ((UINT64_C(1) << 13U) | (UINT64_C(1) << 6U)) &&
                cuLaunchKernel(fn_f2i64, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_f2i64,
                               (void**)0) == CUDA_SUCCESS &&
                cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
            477);
      }
    }

    MF_TEST_REQUIRE(cuLibraryUnload(b119_lib) == CUDA_SUCCESS &&
                        cuMemFree_v2(b_idx) == CUDA_SUCCESS &&
                        cuMemFree_v2(b_f) == CUDA_SUCCESS &&
                        cuMemFree_v2(b_e) == CUDA_SUCCESS &&
                        cuMemFree_v2(b_d) == CUDA_SUCCESS &&
                        cuMemFree_v2(b_c) == CUDA_SUCCESS &&
                        cuMemFree_v2(b_b) == CUDA_SUCCESS &&
                        cuMemFree_v2(b_a) == CUDA_SUCCESS &&
                        cuCtxDestroy_v2(context) == CUDA_SUCCESS,
                    478);
    context = (CUcontext)0;
  }

  /* Batch 120: Decode GEMV (general-gemv-decode), FP16 64x64 small-N fast path,
     zero-strstr sub_kind cache (mf_route_1/2/3), and all 13 PyTorch 2.11 op routes. */
  {
    CUlibrary b120_lib = (CUlibrary)0;
    CUmodule b120_mod = (CUmodule)0;
    CUmodule mm_f32_mod = (CUmodule)0, mm_f16_mod = (CUmodule)0, mm_bf16_mod = (CUmodule)0;
    CUdeviceptr d_a = (CUdeviceptr)0, d_b = (CUdeviceptr)0, d_c = (CUdeviceptr)0;
    CUdeviceptr d_d = (CUdeviceptr)0, d_e = (CUdeviceptr)0, d_idx = (CUdeviceptr)0;
    uint8_t req_f32[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U];
    uint8_t req_f16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U];
    uint8_t req_bf16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U];
    mf_argument_block_header_v1 hdr, prev_hdr;
    mf_argument_entry_v1 entries[16], prev_entries[16];
    (void)memset(req_f32, 0, sizeof(req_f32));
    (void)memset(req_f16, 0, sizeof(req_f16));
    (void)memset(req_bf16, 0, sizeof(req_bf16));
    mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)req_f32,
                                     MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                     MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
                                     MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                     sizeof(req_f32));
    mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)req_f16,
                                     MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                     MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1,
                                     MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                     sizeof(req_f16));
    mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)req_bf16,
                                     MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                     MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1,
                                     MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                     sizeof(req_bf16));
    req_f32[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
    req_f16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
    req_bf16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);

    mf_cuda_provider_test_reset_v1();
    MF_TEST_REQUIRE(setenv("CUDA_VISIBLE_DEVICES", "0", 1) == 0 &&
                        mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
                        cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
                        cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                        cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_a, (size_t)262144) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_b, (size_t)262144) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_c, (size_t)262144) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_d, (size_t)262144) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_e, (size_t)262144) == CUDA_SUCCESS &&
                        cuMemAlloc_v2(&d_idx, (size_t)262144) == CUDA_SUCCESS &&
                        cuLibraryLoadData(&b120_lib, ".version 9.0\n", (CUjit_option*)0, (void**)0,
                                          0U, (CUjit_option*)0, (void**)0, 0U) == CUDA_SUCCESS &&
                        cuLibraryGetModule(&b120_mod, b120_lib) == CUDA_SUCCESS &&
                        cuModuleLoadData(&mm_f32_mod, req_f32) == CUDA_SUCCESS &&
                        cuModuleLoadData(&mm_f16_mod, req_f16) == CUDA_SUCCESS &&
                        cuModuleLoadData(&mm_bf16_mod, req_bf16) == CUDA_SUCCESS,
                    479);

    /* 1. general-gemv-decode (FP16/BF16/FP32 small-N, small-M, bias+ReLU/GELU) & FP16 64x64. */
    {
      CUfunction fn_sgemm = (CUfunction)0, fn_hgemm = (CUfunction)0, fn_bfgemm = (CUfunction)0;
      CUfunction fn_lt_f16 = (CUfunction)0;
      uint64_t pc = (uint64_t)d_c, pa = (uint64_t)d_a, pb = (uint64_t)d_b, pbias = (uint64_t)d_d;
      /* Small-N FP16 (M=128, N=4, K=64, ta=1, tb=0) -> general-gemv-decode flags=1|4=5, grid=32 */
      uint32_t d_sn[11] = {512U, 1U, 0U, 128U, 4U, 64U, 64U, 64U, 128U, 0x3f800000U, 0U};
      void* p_sn[14] = {&pc, &pa, &pb, &d_sn[0], &d_sn[1], &d_sn[2], &d_sn[3],
                        &d_sn[4], &d_sn[5], &d_sn[6], &d_sn[7], &d_sn[8], &d_sn[9], &d_sn[10]};
      /* Small-M FP32 (M=4, N=128, K=64, ta=0, tb=1) -> general-gemv-decode flags=0|8|16=24, grid=32 */
      uint32_t d_sm[11] = {512U, 0U, 1U, 4U, 128U, 64U, 4U, 128U, 4U, 0x3f800000U, 0x3f000000U};
      void* p_sm[14] = {&pc, &pa, &pb, &d_sm[0], &d_sm[1], &d_sm[2], &d_sm[3],
                        &d_sm[4], &d_sm[5], &d_sm[6], &d_sm[7], &d_sm[8], &d_sm[9], &d_sm[10]};
      /* Small-N BF16 (M=64, N=1, K=64) -> general-gemv-decode flags=2, grid=16 */
      uint32_t d_bf[11] = {64U, 0U, 0U, 64U, 1U, 64U, 64U, 64U, 64U, 0x3f800000U, 0U};
      void* p_bf[14] = {&pc, &pa, &pb, &d_bf[0], &d_bf[1], &d_bf[2], &d_bf[3],
                        &d_bf[4], &d_bf[5], &d_bf[6], &d_bf[7], &d_bf[8], &d_bf[9], &d_bf[10]};
      /* Small-N FP16 + GELU_BIAS (epilogue=36) -> flags=1|0x20|0x80=0xA1 */
      uint32_t d_lt[12] = {512U, 0U, 0U, 128U, 4U, 64U, 128U, 64U, 128U, 0x3f800000U, 0U, 36U};
      void* p_lt[16] = {&pc, &pa, &pb, &pbias, &d_lt[0], &d_lt[1], &d_lt[2], &d_lt[3],
                        &d_lt[4], &d_lt[5], &d_lt[6], &d_lt[7], &d_lt[8], &d_lt[9], &d_lt[10],
                        &d_lt[11]};
      /* FP16 17<=N<=64 (M=128, N=32, K=64) -> general-batched-gemm-f16 (64x64), grid_x = 2*1 = 2 */
      uint32_t d_64[11] = {4096U, 0U, 0U, 128U, 32U, 64U, 128U, 64U, 128U, 0x3f800000U, 0U};
      void* p_64[14] = {&pc, &pa, &pb, &d_64[0], &d_64[1], &d_64[2], &d_64[3],
                        &d_64[4], &d_64[5], &d_64[6], &d_64[7], &d_64[8], &d_64[9], &d_64[10]};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_sgemm, mm_f32_mod, "metaflux_cublas_sgemm_f32") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_hgemm, mm_f16_mod, "metaflux_cublas_hgemm_f16") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_bfgemm, mm_bf16_mod, "metaflux_cublas_hgemm_bf16") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_lt_f16, mm_f16_mod, "metaflux_cublas_lt_matmul_bias_f16") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_hgemm, 16U, 1U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, p_sn,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(16) && entries[4].value == UINT64_C(512) &&
              entries[5].value == UINT64_C(0x205) && entries[6].value == UINT64_C(128) &&
              entries[7].value == UINT64_C(4) && entries[8].value == UINT64_C(64) &&
              entries[3].object_id == entries[0].object_id &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(128) &&
              cuLaunchKernel(fn_sgemm, 1U, 16U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, p_sm,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x18) && entries[13].value == UINT64_C(0x3f000000) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(32) &&
              cuLaunchKernel(fn_bfgemm, 8U, 1U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, p_bf,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x02) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16) &&
              cuLaunchKernel(fn_lt_f16, 16U, 1U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, p_lt,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0xA1) && entries[3].object_id != entries[0].object_id &&
              cuLaunchKernel(fn_hgemm, 16U, 4U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, p_64,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(16) && entries[3].value == UINT64_C(4096) &&
              entries[15].value == UINT64_C(0x3f800000) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(128),
          480);
    }

    /* 2. Zero-strstr sub_kind cache (mf_route_1, mf_route_2 + CUDAFunctorOnOther_add, mf_route_3)
       & F.normalize(p=inf) backward (f32 * bool MulFunctorIf). */
    {
      CUfunction fn_addf = (CUfunction)0, fn_on_other = (CUfunction)0, fn_prelu_b = (CUfunction)0;
      CUfunction fn_mul_bool = (CUfunction)0;
      uint32_t n32 = 32U;
      float alpha1 = 1.0f;
      float on_other_fn[2] = {1.0f, -1.0f}; /* 1.0 + (-1.0) * x */
      void* add_arr[3] = {(void*)(uintptr_t)d_c, (void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b};
      void* p_add[3] = {&n32, &alpha1, add_arr};
      void* oo_arr[2] = {(void*)(uintptr_t)d_c, (void*)(uintptr_t)d_a};
      void* p_oo[3] = {&n32, on_other_fn, oo_arr};
      void* pb_arr[5] = {(void*)(uintptr_t)d_c, (void*)(uintptr_t)d_d, (void*)(uintptr_t)d_a,
                         (void*)(uintptr_t)d_b, (void*)(uintptr_t)d_e};
      uint32_t dummy0 = 0U;
      void* p_pb[3] = {&n32, &dummy0, pb_arr};
      /* Closure for MulFunctorIf f32 * bool (dims=2, 4x8, st=(6,6,11), empty byte at tail+0). */
      uint8_t mb_closure[640];
      int32_t dims2 = 2;
      uint32_t sz0 = 8U, sz1 = 4U;
      uint32_t st_d0[3] = {4U, 4U, 1U}, st_d1[3] = {32U, 32U, 8U};
      uint64_t mb_ptrs[3] = {(uint64_t)d_c, (uint64_t)d_a, (uint64_t)d_b};
      (void)memset(mb_closure, 0, sizeof(mb_closure));
      (void)memcpy(mb_closure, &dims2, 4U);
      (void)memcpy(mb_closure + 4U, &sz0, 4U);
      (void)memcpy(mb_closure + 16U, &sz1, 4U);
      (void)memcpy(mb_closure + 304U, st_d0, 12U);
      (void)memcpy(mb_closure + 316U, st_d1, 12U);
      (void)memcpy(mb_closure + 608U, mb_ptrs, 24U);
      mb_closure[632U] = UINT8_C(0x56);
      mb_closure[633U] = UINT8_C(6);
      mb_closure[634U] = UINT8_C(6);
      mb_closure[635U] = UINT8_C(11);
      void* p_mb[2] = {&n32, mb_closure};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_addf, b120_mod,
              "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_15CUDAFunctor_addIfEESt5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_on_other, b120_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_22CUDAFunctorOnOther_addIfEESt5arrayIPcLm2EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_prelu_b, b120_mod,
                  "_ZN2at6native45unrolled_elementwise_kernel_for_multi_outputsILi4EZNS0_21prelu_backward_kernelERNS_14TensorIteratorEEUlfffE_St5arrayIPcLm5EE23TrivialOffsetCalculatorILi3EjEEEviT0_T1_T2_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mul_bool, b120_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_15gpu_kernel_implINS0_13BinaryFunctorIfffNS0_15binary_internal10MulFunctorIfEEEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_") ==
                  CUDA_SUCCESS,
          481);
      /* Cold + warm cached launch for mf_route_1, mf_route_2, mf_route_3, mf_route_39. */
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_addf, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_add, (void**)0) ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_addf, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_add,
                             (void**)0) == CUDA_SUCCESS,
          481);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_on_other, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_oo,
                         (void**)0) == CUDA_SUCCESS,
          481);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_on_other, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_oo,
                         (void**)0) == CUDA_SUCCESS,
          481);
      MF_TEST_REQUIRE(
          mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              (prev_entries[5].value & UINT64_C(0xff)) == UINT64_C(8) &&
              prev_entries[6].value == UINT64_C(0xbf800000) &&
              (entries[5].value & UINT64_C(0xff)) == UINT64_C(1) &&
              entries[6].value == UINT64_C(0x3f800000),
          481);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_prelu_b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pb, (void**)0) ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_prelu_b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pb,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(83),
          481);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_mul_bool, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_mb,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              prev_entries[5].value == UINT64_C(7) && entries[4].value == UINT64_C(0x7fc0dead),
          481);
    }

    /* 3. Batch 120 3D pool/pad/grid_sample + avg_pool3d stride1 bwd + MaxUnpool3d. */
    {
      CUfunction fn_mu3f = (CUfunction)0, fn_mu3b = (CUfunction)0;
      CUfunction fn_aa3f = (CUfunction)0, fn_aa3b = (CUfunction)0, fn_aa3ba = (CUfunction)0;
      CUfunction fn_am3f = (CUfunction)0, fn_am3b = (CUfunction)0;
      CUfunction fn_gs3f = (CUfunction)0, fn_gs3b = (CUfunction)0;
      CUfunction fn_rp3f = (CUfunction)0, fn_rp3b = (CUfunction)0;
      CUfunction fn_rf3f = (CUfunction)0, fn_rf3b = (CUfunction)0;
      CUfunction fn_a3s1 = (CUfunction)0;
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b, pc = (uint64_t)d_c;
      uint64_t pd = (uint64_t)d_d, pe = (uint64_t)d_e, pidx = (uint64_t)d_idx;
      struct { uint64_t data; int64_t sizes[4]; int64_t strides[4]; }
          p4_in = {pa, {2, 2, 2, 2}, {8, 4, 2, 1}},
          p4_idx = {pidx, {2, 2, 2, 2}, {8, 4, 2, 1}},
          p4_gin = {pc, {2, 4, 4, 4}, {64, 16, 4, 1}},
          p4_gout = {pb, {2, 2, 4, 4}, {32, 16, 4, 1}};
      int64_t oT4 = 4, oH4 = 4, oW4 = 4, z64 = 0;
      int32_t z32 = 0, k3 = 3, k1 = 1;
      float nf_s1 = 1.0f / 3.0f;
      void* p_mu3f[7] = {&p4_in, &p4_idx, &pb, &oT4, &oH4, &oW4, &z64};
      void* p_mu3b[7] = {&pb, &oT4, &oH4, &oW4, &p4_idx, &p4_in, &z32};
      void* p_a3s1[7] = {&p4_gout, &p4_gin, &k3, &k1, &k1, &nf_s1, &z32};
      /* AdaptiveAvgPool3d & AdaptiveMaxPool3d */
      int32_t iD = 4, iH = 4, iW = 4, oD = 2, oH = 2, oW = 2;
      int64_t sD = 3, stB = 192, stD = 64, stT = 16, stH = 4, stW = 1;
      void* p_aa3f[15] = {&pa, &pb, &iD, &iH, &iW, &oD, &oH, &oW,
                          &sD, &stB, &stD, &stT, &stH, &stW, &z64};
      void* p_aa3b[9] = {&pc, &pb, &iD, &iH, &iW, &oD, &oH, &oW, &z64};
      void* p_am3f[14] = {&pa, &pb, &pidx, &iD, &iH, &iW, &oD, &oH, &oW,
                          &stD, &stT, &stH, &stW, &z64};
      void* p_am3b[10] = {&pc, &pb, &pidx, &iD, &iH, &iW, &oD, &oH, &oW, &z64};
      /* grid_sample 3D (TensorInfo<f32,i32> 5D) */
      uint8_t ti5_in[212], ti5_g[212], ti5_o[212], ti5_gi[212], ti5_gg[212];
      int32_t d5 = 5;
      int32_t s5_in[5] = {1, 2, 4, 4, 4}, st5_in[5] = {128, 64, 16, 4, 1};
      int32_t s5_g[5] = {1, 2, 2, 2, 3}, st5_g[5] = {24, 12, 6, 3, 1};
      int32_t s5_o[5] = {1, 2, 2, 2, 2}, st5_o[5] = {16, 8, 4, 2, 1};
      int32_t interp0 = 0, pad0 = 0;
      uint8_t ac1 = 1U, rg1 = 1U;
      int32_t gs_cnt = 16;
      (void)memset(ti5_in, 0, sizeof(ti5_in));
      (void)memset(ti5_g, 0, sizeof(ti5_g));
      (void)memset(ti5_o, 0, sizeof(ti5_o));
      (void)memset(ti5_gi, 0, sizeof(ti5_gi));
      (void)memset(ti5_gg, 0, sizeof(ti5_gg));
      (void)memcpy(ti5_in, &pa, 8U); (void)memcpy(ti5_in + 8U, s5_in, 20U);
      (void)memcpy(ti5_in + 108U, st5_in, 20U); (void)memcpy(ti5_in + 208U, &d5, 4U);
      (void)memcpy(ti5_g, &pb, 8U); (void)memcpy(ti5_g + 8U, s5_g, 20U);
      (void)memcpy(ti5_g + 108U, st5_g, 20U); (void)memcpy(ti5_g + 208U, &d5, 4U);
      (void)memcpy(ti5_o, &pc, 8U); (void)memcpy(ti5_o + 8U, s5_o, 20U);
      (void)memcpy(ti5_o + 108U, st5_o, 20U); (void)memcpy(ti5_o + 208U, &d5, 4U);
      (void)memcpy(ti5_gi, &pd, 8U); (void)memcpy(ti5_gi + 8U, s5_in, 20U);
      (void)memcpy(ti5_gi + 108U, st5_in, 20U); (void)memcpy(ti5_gi + 208U, &d5, 4U);
      (void)memcpy(ti5_gg, &pe, 8U); (void)memcpy(ti5_gg + 8U, s5_g, 20U);
      (void)memcpy(ti5_gg + 108U, st5_g, 20U); (void)memcpy(ti5_gg + 208U, &d5, 4U);
      void* p_gs3f[7] = {&gs_cnt, ti5_in, ti5_g, ti5_o, &interp0, &pad0, &ac1};
      void* p_gs3b[11] = {&gs_cnt, ti5_o, ti5_in, ti5_g, ti5_gi, ti5_gg,
                          &interp0, &pad0, &ac1, &gs_cnt, &rg1};
      /* F.pad 3D replicate & reflect */
      struct { uint64_t data; int64_t sizes[5]; int64_t strides[5]; }
          p5_in = {pa, {1, 2, 4, 5, 6}, {240, 120, 30, 6, 1}},
          p5_out = {pb, {1, 2, 8, 8, 9}, {1152, 576, 72, 9, 1}};
      int32_t rp_f = 3, rp_t = 2, rp_l = 1;
      int64_t rf_l = 1, rf_t = 2, rf_f = 3;
      void* p_rp3[7] = {&p5_in, &p5_out, &rp_f, &rp_t, &rp_l, &z32, &z32};
      void* p_rf3[7] = {&p5_in, &p5_out, &rf_l, &rf_t, &rf_f, &z64, &z64};
      const uint64_t exp_ppack = (UINT64_C(1) << 20U) | (UINT64_C(2) << 10U) | UINT64_C(3);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_mu3f, b120_mod,
                              "_ZN2at6native30max_unpooling3d_forward_kernelIfEEvPTA4") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_mu3b, b120_mod,
                                  "_ZN2at6native31max_unpooling3d_backward_kernelIfEEvPTA4") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_aa3f, b120_mod,
                  "_ZN2at6native60_GLOBAL__N__7c3d33bc_27_AdaptiveAveragePooling3d_cu_866e08f919adaptiveaveragepoolIffEEvPKT_PS3_iiiiiilllllll") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_aa3b, b120_mod,
                  "_ZN2at6native60_GLOBAL__N__7c3d33bc_27_AdaptiveAveragePooling3d_cu_866e08f924adaptiveaveragegradinputIffEEvPT_PKS3_iiiiiil") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_aa3ba, b120_mod,
                  "_ZN2at6native60_GLOBAL__N__7c3d33bc_27_AdaptiveAveragePooling3d_cu_866e08f930atomicadaptiveaveragegradinputIfEEvPT_PKS3_iiiiiil") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_am3f, b120_mod,
                  "_ZN2at6native56_GLOBAL__N__12345678_23_AdaptiveMaxPooling3d_cu_abcdef0115adaptivemaxpoolIfEEvPKT_PS3_Pliiiiiilllll") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_am3b, b120_mod,
                  "_ZN2at6native56_GLOBAL__N__12345678_23_AdaptiveMaxPooling3d_cu_abcdef0120adaptivemaxgradinputIfEEvPT_PKS3_PKliiiiiil") ==
                  CUDA_SUCCESS,
          482);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_gs3f, b120_mod,
                              "_ZN2at6native22grid_sampler_3d_kernelIfiEEv") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_gs3b, b120_mod,
                                  "_ZN2at6native31grid_sampler_3d_backward_kernelIfiEEv") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_rp3f, b120_mod,
                                  "_ZN2at6native32replication_pad_forward_kernel3dIfEEvLm5") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_rp3b, b120_mod,
                                  "_ZN2at6native31replication_pad_backward_kernelIfEEvLm5") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_rf3f, b120_mod,
                                  "_ZN2at6native27reflection_pad3d_out_kernelIfEEvLm5") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_rf3b, b120_mod,
                                  "_ZN2at6native36reflection_pad3d_backward_out_kernelIfEEvLm5") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_a3s1, b120_mod,
                  "_ZN2at6native44avg_pool3d_single_backward_out_frame_stride1IffEEv") ==
                  CUDA_SUCCESS,
          482);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_mu3f, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_mu3f, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x414) && entries[6].value == UINT64_C(8) &&
              entries[7].value == UINT64_C(64) &&
              cuLaunchKernel(fn_mu3b, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_mu3b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x418) &&
              cuLaunchKernel(fn_a3s1, 1U, 1U, 2U, 128U, 1U, 1U, 0U, (CUstream)0, p_a3s1,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(0x428) | (UINT64_C(1) << 6U)) &&
              cuLaunchKernel(fn_aa3f, 12U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_aa3f,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x043C) && entries[6].value == UINT64_C(6) &&
              cuLaunchKernel(fn_aa3b, 24U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_aa3b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x2000) && entries[6].value == UINT64_C(6) &&
              cuLaunchKernel(fn_aa3ba, 12U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_aa3b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x2000) && entries[6].value == UINT64_C(6) &&
              cuLaunchKernel(fn_am3f, 12U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_am3f,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x2004) && entries[6].value == UINT64_C(6) &&
              cuLaunchKernel(fn_am3b, 12U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_am3b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x2008) && entries[6].value == UINT64_C(6),
          482);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_gs3f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_gs3f, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == (UINT64_C(0x200C) | UINT64_C(0x40)) &&
              cuLaunchKernel(fn_gs3b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_gs3b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              prev_entries[5].value == (UINT64_C(0x2010) | UINT64_C(0x40)) &&
              entries[5].value == (UINT64_C(0x2010) | UINT64_C(0x40) | UINT64_C(0x800)) &&
              cuLaunchKernel(fn_rp3f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_rp3,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x2014) && entries[9].value == exp_ppack &&
              cuLaunchKernel(fn_rp3b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_rp3,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x2018) && entries[9].value == exp_ppack &&
              cuLaunchKernel(fn_rf3f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_rf3,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x2114) && entries[9].value == exp_ppack &&
              cuLaunchKernel(fn_rf3b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_rf3,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x2118) && entries[9].value == exp_ppack,
          482);
    }

    /* 4. Batch 120 general-index modes 17/18/19, MultiMarginLoss modes 39/40, rrelu mode 8 (0x80). */
    {
      CUfunction fn_ri = (CUfunction)0, fn_tril = (CUfunction)0, fn_triu = (CUfunction)0;
      CUfunction fn_lce = (CUfunction)0, fn_mmlf = (CUfunction)0, fn_mmlb = (CUfunction)0;
      CUfunction fn_rrelu = (CUfunction)0;
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b, pc = (uint64_t)d_c;
      uint64_t pd = (uint64_t)d_d, pidx = (uint64_t)d_idx;
      int64_t nrep = 4, tot_ri = 10;
      void* p_ri[5] = {&pa, &pidx, &pb, &nrep, &tot_ri};
      int64_t t_off = 1, t_mfr = 2, t_col = 5, t_tr = 6, t_tot = 12;
      void* p_tri[6] = {&pidx, &t_off, &t_mfr, &t_col, &t_tr, &t_tot};
      uint32_t lce_o = 4U, lce_n = 6U;
      void* p_lce[4] = {&pb, &pa, &lce_o, &lce_n};
      int32_t mm_n = 4, mm_c = 5;
      uint8_t sa1 = 1U, red1 = 1U;
      float margin1 = 1.0f;
      void* p_mmlf[8] = {&pb, &pa, &pidx, &pc, &mm_n, &mm_c, &sa1, &margin1};
      void* p_mmlb[10] = {&pd, &pb, &pa, &pidx, &pc, &mm_n, &mm_c, &sa1, &margin1, &red1};
      int32_t rr_n = 513;
      uint8_t philox[32];
      uint64_t seed_v = UINT64_C(0x123456789abcdef0), off_v = UINT64_C(42);
      double lo_d = 0.125, hi_d = 0.25;
      (void)memset(philox, 0, sizeof(philox));
      (void)memcpy(philox, &seed_v, 8U);
      (void)memcpy(philox + 8U, &off_v, 8U);
      void* p_rr[7] = {&rr_n, philox, &pb, &pa, &pc, &lo_d, &hi_d};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_ri, b120_mod, "_Z19compute_cuda_kernelIlEvPKT_PKlPS0_ll") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_tril, b120_mod,
                                  "_ZN2at6native19tril_indices_kernelIlEEvPT_lllll") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_triu, b120_mod,
                                  "_ZN2at6native19triu_indices_kernelIiEEvPT_lllll") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_lce, b120_mod,
                  "_ZN2at6native32tensor_kernel_scan_innermost_dimIf18launch_logcumsumexp_cuda_kernelEEv") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mmlf, b120_mod,
                  "_ZN2at6native30MultiMarginLoss_forward_kernelILi2EfEEvPT0_PKS3_PKlS6_iibS3_") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_mmlb, b120_mod,
                  "_ZN2at6native31MultiMarginLoss_backward_kernelILi2EfEEvPT0_PKS3_S6_PKlS6_iibS3_b") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_rrelu, b120_mod,
                  "_ZN2at6native28rrelu_with_noise_cuda_kernelIfLi4EEviNS_15PhiloxCudaStateEPT_") ==
                  CUDA_SUCCESS,
          483);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_ri, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ri, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(10) && entries[5].value == UINT64_C(0x2007) &&
              entries[6].value == UINT64_C(4) &&
              cuLaunchKernel(fn_tril, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_tri,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(12) && entries[5].value == UINT64_C(0x200B) &&
              entries[6].value == UINT64_C(1) && entries[7].value == UINT64_C(2) &&
              entries[8].value == UINT64_C(5) && entries[9].value == UINT64_C(6) &&
              cuLaunchKernel(fn_triu, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_tri,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x2048) &&
              cuLaunchKernel(fn_lce, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_lce,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x200C) && entries[6].value == UINT64_C(4) &&
              entries[7].value == UINT64_C(6) && entries[8].value == UINT64_C(1) &&
              entries[10].value == UINT64_C(1),
          483);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_mmlf, 4U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_mmlf, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_prev_arg_block(&fixture, &prev_hdr, prev_entries) != 0 &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              prev_entries[5].value == (UINT64_C(0x201C) | UINT64_C(0x40) | UINT64_C(0x80)) &&
              (entries[5].value & UINT64_C(0xff)) == UINT64_C(8) &&
              cuLaunchKernel(fn_mmlb, 4U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_mmlb,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(0x7fc0dead) &&
              cuLaunchKernel(fn_rrelu, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_rr,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(513) && entries[5].value == UINT64_C(0x80) &&
              entries[6].value == UINT64_C(0x9abcdef0) &&
              entries[7].value == UINT64_C(0x12345678) && entries[8].value == UINT64_C(42) &&
              entries[11].value == UINT64_C(0x3e000000) &&
              entries[12].value == UINT64_C(0x3e800000) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2) &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
          483);
    }

    MF_TEST_REQUIRE(cuModuleUnload(mm_bf16_mod) == CUDA_SUCCESS &&
                        cuModuleUnload(mm_f16_mod) == CUDA_SUCCESS &&
                        cuModuleUnload(mm_f32_mod) == CUDA_SUCCESS &&
                        cuLibraryUnload(b120_lib) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_idx) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_e) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_d) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_c) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_b) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_a) == CUDA_SUCCESS &&
                        cuCtxDestroy_v2(context) == CUDA_SUCCESS,
                    484);
    context = (CUcontext)0;
  }

  /* Batch 121: Async cuMemFree_v2, double-buffered 16 MiB pageable H2D staging,
     Decode GEMV M=2..8 & Small-N M=9..64 routing, metaflux_cublas_trsm_f32,
     and Batch 121 PyTorch 2.11+cu126 op routes. */
  {
    const uint64_t saved_caps = transport.negotiated_capabilities;
    CUlibrary b121_lib = (CUlibrary)0;
    CUmodule b121_mod = (CUmodule)0;
    CUmodule mm_f32_mod = (CUmodule)0;
    CUmodule mm_f16_mod = (CUmodule)0;
    CUmodule mm_bf16_mod = (CUmodule)0;
    CUstream st121 = (CUstream)0;
    CUdeviceptr d_a = (CUdeviceptr)0, d_b = (CUdeviceptr)0, d_c = (CUdeviceptr)0;
    CUdeviceptr d_d = (CUdeviceptr)0, d_e = (CUdeviceptr)0, d_f = (CUdeviceptr)0;
    CUdeviceptr d_free = (CUdeviceptr)0, d_h2d = (CUdeviceptr)0;
    uint8_t req_f32[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 16U];
    uint8_t req_f16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 16U];
    uint8_t req_bf16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 16U];
    mf_argument_block_header_v1 hdr;
    mf_argument_entry_v1 entries[16];
    (void)memset(req_f32, 0, sizeof(req_f32));
    (void)memset(req_f16, 0, sizeof(req_f16));
    (void)memset(req_bf16, 0, sizeof(req_bf16));
    mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)req_f32,
                                     MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                     MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
                                     MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                     sizeof(req_f32));
    mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)req_f16,
                                     MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                     MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1,
                                     MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                     sizeof(req_f16));
    mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)req_bf16,
                                     MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                     MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1,
                                     MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                     sizeof(req_bf16));
    req_f32[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
    req_f16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
    req_bf16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);

    mf_cuda_provider_test_reset_v1();
    transport.negotiated_capabilities =
        saved_caps | MF_CLIENT_CAP_DIRECT_HOST_COPY_V1 | MF_CLIENT_CAP_COPY_REGION_V1;
    MF_TEST_REQUIRE(
        setenv("CUDA_VISIBLE_DEVICES", "0", 1) == 0 &&
            mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
            mf_cuda_provider_test_set_direct_registration_v1(
                UINT32_C(0), MF_SHARED_SUCCESS, MF_CLIENT_CONTROL_OK) == 0 &&
            cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
            cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
            cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
            cuStreamCreate(&st121, CU_STREAM_DEFAULT) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_a, (size_t)2097152) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_b, (size_t)2097152) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_c, (size_t)2097152) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_d, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_e, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_f, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_free, (size_t)4096) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_h2d, (size_t)2097152) == CUDA_SUCCESS &&
            cuLibraryLoadData(&b121_lib, ".version 9.0\n", (CUjit_option*)0, (void**)0, 0U,
                              (CUjit_option*)0, (void**)0, 0U) == CUDA_SUCCESS &&
            cuLibraryGetModule(&b121_mod, b121_lib) == CUDA_SUCCESS &&
            cuModuleLoadData(&mm_f32_mod, req_f32) == CUDA_SUCCESS &&
            cuModuleLoadData(&mm_f16_mod, req_f16) == CUDA_SUCCESS &&
            cuModuleLoadData(&mm_bf16_mod, req_bf16) == CUDA_SUCCESS,
        485);

    /* 1. Async cuMemFree_v2 does not stall on completion and removes address immediately. */
    atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
    MF_TEST_REQUIRE(cuMemFree_v2(d_free) == CUDA_SUCCESS &&
                        mf_cuda_provider_test_pending_count_v1() == UINT32_C(1) &&
                        cuMemFree_v2(d_free) == CUDA_ERROR_INVALID_VALUE,
                    486);
    atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
    MF_TEST_REQUIRE(cuCtxSynchronize() == CUDA_SUCCESS &&
                        mf_cuda_provider_test_pending_count_v1() == UINT32_C(0),
                    487);
    d_free = (CUdeviceptr)0;

    /* 2. Double-buffered 16 MiB pageable async H2D staging ring: 2x 1 MiB in-flight,
       host_src mutated immediately after return, data integrity verified after sync. */
    {
      const size_t chunk = (size_t)1048576;
      uint8_t* h_src = (uint8_t*)malloc(chunk);
      uint8_t* h_dst = (uint8_t*)malloc(chunk * (size_t)2);
      MF_TEST_REQUIRE(h_src != (uint8_t*)0 && h_dst != (uint8_t*)0, 488);
      (void)memset(h_src, 0xA5, chunk);
      atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
      MF_TEST_REQUIRE(
          cuMemcpyHtoDAsync_v2(d_h2d, h_src, chunk, st121) == CUDA_SUCCESS &&
              mf_cuda_provider_test_pending_count_v1() == UINT32_C(1),
          489);
      /* Overwrite host_src immediately while slot 0 copy is still paused on daemon! */
      (void)memset(h_src, 0x3C, chunk);
      MF_TEST_REQUIRE(
          cuMemcpyHtoDAsync_v2(d_h2d + (CUdeviceptr)chunk, h_src, chunk, st121) == CUDA_SUCCESS &&
              mf_cuda_provider_test_pending_count_v1() == UINT32_C(2),
          490);
      (void)memset(h_src, 0xFF, chunk);
      atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
      MF_TEST_REQUIRE(cuStreamSynchronize(st121) == CUDA_SUCCESS &&
                          mf_cuda_provider_test_pending_count_v1() == UINT32_C(0) &&
                          cuMemcpyDtoH_v2(h_dst, d_h2d, chunk * (size_t)2) == CUDA_SUCCESS &&
                          h_dst[0] == UINT8_C(0xA5) && h_dst[chunk - 1U] == UINT8_C(0xA5) &&
                          h_dst[chunk] == UINT8_C(0x3C) &&
                          h_dst[chunk * (size_t)2 - 1U] == UINT8_C(0x3C),
                      491);
      free(h_dst);
      free(h_src);
    }

    /* 3. Decode GEMV M=1 (untouched), M=2..4 (0x200), M=5..8 (0x100), & Small-N M=9..64
       routing to general-batched-gemm-{f16,bf16,f32} even at M=5120 (beta!=0 stays gemv). */
    {
      CUfunction fn_sgemm = (CUfunction)0, fn_hgemm = (CUfunction)0, fn_bfgemm = (CUfunction)0;
      CUfunction fn_trsm = (CUfunction)0;
      uint64_t pc = (uint64_t)d_c, pa = (uint64_t)d_a, pb = (uint64_t)d_b;
      /* FP16 M=128, N=1, K=64, ta=1, tb=0 -> untouched flags=0x05, grid=32 */
      uint32_t g1[11] = {128U, 1U, 0U, 128U, 1U, 64U, 64U, 64U, 128U, 0x3f800000U, 0U};
      void* pg1[14] = {&pc, &pa, &pb, &g1[0], &g1[1], &g1[2], &g1[3], &g1[4], &g1[5],
                       &g1[6], &g1[7], &g1[8], &g1[9], &g1[10]};
      /* FP16 M=128, N=3, K=64, ta=1, tb=0 -> flags=0x205 (rpw=4), grid=8 */
      uint32_t g3[11] = {384U, 1U, 0U, 128U, 3U, 64U, 64U, 64U, 128U, 0x3f800000U, 0U};
      void* pg3[14] = {&pc, &pa, &pb, &g3[0], &g3[1], &g3[2], &g3[3], &g3[4], &g3[5],
                       &g3[6], &g3[7], &g3[8], &g3[9], &g3[10]};
      /* FP16 M=128, N=6, K=64, ta=1, tb=0 -> flags=0x105 (rpw=2), grid=16 */
      uint32_t g6[11] = {768U, 1U, 0U, 128U, 6U, 64U, 64U, 64U, 128U, 0x3f800000U, 0U};
      void* pg6[14] = {&pc, &pa, &pb, &g6[0], &g6[1], &g6[2], &g6[3], &g6[4], &g6[5],
                       &g6[6], &g6[7], &g6[8], &g6[9], &g6[10]};
      /* FP16 M=128, N=12, K=64, ta=1, tb=0, beta=0 -> general-batched-gemm-f16, grid=2 */
      uint32_t g12[11] = {1536U, 1U, 0U, 128U, 12U, 64U, 64U, 64U, 128U, 0x3f800000U, 0U};
      void* pg12[14] = {&pc, &pa, &pb, &g12[0], &g12[1], &g12[2], &g12[3], &g12[4], &g12[5],
                        &g12[6], &g12[7], &g12[8], &g12[9], &g12[10]};
      /* FP16 M=128, N=12, K=64, ta=1, tb=0, beta=1.0 -> stays general-gemv-decode, grid=32 */
      uint32_t g12b[11] = {1536U, 1U, 0U, 128U, 12U, 64U, 64U, 64U, 128U, 0x3f800000U, 0x3f800000U};
      void* pg12b[14] = {&pc, &pa, &pb, &g12b[0], &g12b[1], &g12b[2], &g12b[3], &g12b[4], &g12b[5],
                         &g12b[6], &g12b[7], &g12b[8], &g12b[9], &g12b[10]};
      /* BF16 M=5120, N=12, K=64, ta=0, tb=0, beta=0 -> general-batched-gemm-bf16, grid=80 */
      uint32_t gb12[11] = {61440U, 0U, 0U, 5120U, 12U, 64U, 5120U, 64U, 5120U, 0x3f800000U, 0U};
      void* pgb12[14] = {&pc, &pa, &pb, &gb12[0], &gb12[1], &gb12[2], &gb12[3], &gb12[4], &gb12[5],
                         &gb12[6], &gb12[7], &gb12[8], &gb12[9], &gb12[10]};
      /* FP32 M=5120, N=12, K=64, ta=0, tb=0, beta=0 -> general-batched-gemm-f32, grid=80 */
      uint32_t gf12[11] = {61440U, 0U, 0U, 5120U, 12U, 64U, 5120U, 64U, 5120U, 0x3f800000U, 0U};
      void* pgf12[14] = {&pc, &pa, &pb, &gf12[0], &gf12[1], &gf12[2], &gf12[3], &gf12[4], &gf12[5],
                         &gf12[6], &gf12[7], &gf12[8], &gf12[9], &gf12[10]};
      /* metaflux_cublas_trsm_f32: side=0, uplo=1, trans=1, diag=1 -> flags=0x0E, m=64, n=130 */
      uint32_t tr_fl = UINT32_C(0x0E), tr_m = 64U, tr_n = 130U, tr_lda = 64U, tr_ldb = 64U;
      uint32_t tr_alpha = UINT32_C(0x40000000);
      void* ptrsm[8] = {&pb, &pa, &tr_fl, &tr_m, &tr_n, &tr_lda, &tr_ldb, &tr_alpha};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_sgemm, mm_f32_mod, "metaflux_cublas_sgemm_f32") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_hgemm, mm_f16_mod, "metaflux_cublas_hgemm_f16") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_bfgemm, mm_bf16_mod, "metaflux_cublas_hgemm_bf16") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_trsm, mm_f32_mod, "metaflux_cublas_trsm_f32") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_hgemm, 16U, 1U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, pg1, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x05) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(32) &&
              cuLaunchKernel(fn_hgemm, 16U, 1U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, pg3, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x205) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8) &&
              cuLaunchKernel(fn_hgemm, 16U, 1U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, pg6, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x105) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16) &&
              cuLaunchKernel(fn_hgemm, 16U, 2U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, pg12, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[3].value == UINT64_C(1536) && entries[15].value == UINT64_C(0x3f800000) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2) &&
              cuLaunchKernel(fn_hgemm, 16U, 2U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, pg12b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(1536) && entries[5].value == UINT64_C(0x305) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(32) &&
              cuLaunchKernel(fn_bfgemm, 640U, 2U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, pgb12,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[3].value == UINT64_C(61440) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(80) &&
              cuLaunchKernel(fn_sgemm, 640U, 2U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, pgf12,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[3].value == UINT64_C(61440) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(80) &&
              cuLaunchKernel(fn_trsm, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, ptrsm,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(8) &&
              entries[0].flags == (MF_ARGUMENT_BUFFER_READ | MF_ARGUMENT_BUFFER_WRITE) &&
              entries[1].flags == MF_ARGUMENT_BUFFER_READ &&
              entries[2].value == UINT64_C(0x0E) && entries[3].value == UINT64_C(64) &&
              entries[4].value == UINT64_C(130) && entries[5].value == UINT64_C(64) &&
              entries[6].value == UINT64_C(64) && entries[7].value == UINT64_C(0x40000000) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(128),
          492);
    }

    /* 4. Batch 121 Jiterator special functions (lgamma, digamma, trigamma, polygamma, i0, erfcx,
       entr) & mf_route_2 elementwise ops (native special fns, xlog1py, clamp 3-tensor,
       logit_backward with & without eps). */
    {
      uint8_t cubin_j121[512];
      uint8_t cubin_pg121[512];
      CUmodule jm_j121 = (CUmodule)0, jm_pg121 = (CUmodule)0;
      CUfunction fn_lg = (CUfunction)0, fn_dg = (CUfunction)0, fn_tg = (CUfunction)0;
      CUfunction fn_pg = (CUfunction)0;
      CUfunction fn_i0 = (CUfunction)0, fn_i0e = (CUfunction)0, fn_ex = (CUfunction)0;
      CUfunction fn_en = (CUfunction)0, fn_nlg = (CUfunction)0, fn_xl = (CUfunction)0;
      CUfunction fn_cl = (CUfunction)0, fn_lb0 = (CUfunction)0, fn_lb1 = (CUfunction)0;
      uint32_t n32 = 32U;
      int64_t jn64 = INT64_C(32);
      int64_t pg_n2 = INT64_C(2);
      int64_t pg_n0 = INT64_C(0);
      uint32_t dummy0 = 0U;
      void* arr2[2] = {(void*)(uintptr_t)d_c, (void*)(uintptr_t)d_a};
      void* arr3[3] = {(void*)(uintptr_t)d_c, (void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b};
      void* arr4[4] = {(void*)(uintptr_t)d_c, (void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b,
                       (void*)(uintptr_t)d_d};
      void* p_jit[3] = {&jn64, arr2, (void*)0};
      void* p_pg2[4] = {&jn64, arr2, &dummy0, &pg_n2};
      void* p_pg0[4] = {&jn64, arr2, &dummy0, &pg_n0};
      void* p_r2_2[3] = {&n32, &dummy0, arr2};
      void* p_r2_3[3] = {&n32, &dummy0, arr3};
      void* p_r2_4[3] = {&n32, &dummy0, arr4};
      float eps_pair[2] = {0.01f, 0.99f};
      uint32_t eps_bits = UINT32_C(0);
      void* p_lb1[3] = {&n32, eps_pair, arr3};
      const uint32_t pg_size_hi = UINT32_C(8) << 18U;
      (void)memcpy(&eps_bits, &eps_pair[0], sizeof(eps_bits));
      mf_test_build_jiterator_cubin(cubin_j121, UINT32_C(0xd), 0, 0, 1);
      mf_test_build_jiterator_cubin(cubin_pg121, UINT32_C(0xd), 0, 0, 1);
      (void)memcpy(cubin_pg121 + 192U + 12U, &pg_size_hi, sizeof(pg_size_hi));
      MF_TEST_REQUIRE(
          cuModuleLoadData(&jm_j121, cubin_j121) == CUDA_SUCCESS &&
              cuModuleLoadData(&jm_pg121, cubin_pg121) == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_lg, jm_j121, "lgamma_kernel_vectorized4_kernel") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_dg, jm_j121, "digamma_vectorized4_kernel") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_tg, jm_j121, "trigamma_vectorized4_kernel") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_i0, jm_j121, "i0_vectorized4_kernel") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_i0e, jm_j121, "i0e_vectorized4_kernel") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_ex, jm_j121, "erfcx_vectorized4_kernel") == CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_en, jm_j121, "entr_vectorized4_kernel") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_lg, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_jit, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(116) &&
              cuLaunchKernel(fn_dg, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_jit, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(117) &&
              cuLaunchKernel(fn_tg, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_jit, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(123) && entries[6].value == UINT64_C(0x3f800000) &&
              cuLaunchKernel(fn_i0, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_jit, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(118) &&
              cuLaunchKernel(fn_i0e, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_jit, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(124) &&
              cuLaunchKernel(fn_ex, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_jit, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(120) &&
              cuLaunchKernel(fn_en, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_jit, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(121),
          493);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_pg, jm_pg121, "polygamma_vectorized4_kernel") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_pg, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pg2, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(123) && entries[6].value == UINT64_C(0x40000000) &&
              cuLaunchKernel(fn_pg, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pg0, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(117) &&
              cuModuleUnload(jm_pg121) == CUDA_SUCCESS &&
              cuModuleUnload(jm_j121) == CUDA_SUCCESS,
          496);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_nlg, b121_mod,
              "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_18lgamma_kernel_cudaERNS_14TensorIteratorBaseEENKUlvE_clEvEUlfE_St5arrayIPcLm2EEEEviT0_T1_") ==
              CUDA_SUCCESS &&
              cuLaunchKernel(fn_nlg, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_r2_2,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(116) &&
              cuModuleGetFunction(
                  &fn_xl, b121_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_19xlog1py_kernel_cudaERNS_14TensorIteratorBaseEENKUlvE_clEvEUlffE_St5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_xl, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_r2_3,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(122) &&
              cuModuleGetFunction(
                  &fn_cl, b121_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_17clamp_kernel_implERNS_14TensorIteratorBaseEENKUlvE_clEvEUlfffE_St5arrayIPcLm4EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_cl, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_r2_4,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(110) &&
              cuModuleGetFunction(
                  &fn_lb0, b121_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_26logit_backward_kernel_cudaERNS_14TensorIteratorBaseESt8optionalIdEENKUlvE_clEvEUlffE_St5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_lb0, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_r2_3,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(115) && entries[6].value == UINT64_C(0xbf800000) &&
              cuModuleGetFunction(
                  &fn_lb1, b121_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4EZZNS0_26logit_backward_kernel_cudaERNS_14TensorIteratorBaseESt8optionalIdEENKUlvE_clEvEUlffE0_St5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_lb1, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_lb1,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(115) && entries[6].value == (uint64_t)eps_bits,
          497);
    }

    /* 5. Batch 121 routes 163..166: EmbeddingBag_max bwd, MultiLabelMarginLoss fwd/bwd,
       FractionalMaxPool2d fwd/bwd, and CTCLoss fwd/bwd. */
    {
      CUfunction fn_ebm = (CUfunction)0, fn_mlf = (CUfunction)0, fn_mlb = (CUfunction)0;
      CUfunction fn_fpf = (CUfunction)0, fn_fpb = (CUfunction)0;
      CUfunction fn_ca = (CUfunction)0, fn_cb = (CUfunction)0, fn_cc = (CUfunction)0;
      /* EmbeddingBag_accGradParametersKernel_max: max_indices = {2, -1, 0, 2} -> eff_V=3, dst_dim=4 */
      int64_t h_maxidx[4] = {2, -1, 0, 2};
      int64_t eb_stride = 2, eb_bags = 2;
      uint64_t pa = (uint64_t)d_a, pb = (uint64_t)d_b, pc = (uint64_t)d_c;
      uint64_t pd = (uint64_t)d_d, pe = (uint64_t)d_e, pf = (uint64_t)d_f;
      void* p_ebm[5] = {&pd, &pa, &pc, &eb_stride, &eb_bags};
      /* MultiLabelMarginLoss fwd (nframe=4, dim=8, size_avg=1) & bwd (size_avg=0, reduce=1) */
      int32_t ml_nf = 4, ml_dim = 8;
      uint8_t ml_sa1 = 1U, ml_sa0 = 0U, ml_red1 = 1U;
      void* p_mlf[7] = {&pc, &pa, &pd, &pb, &ml_nf, &ml_dim, &ml_sa1};
      void* p_mlb[9] = {&pc, &pe, &pa, &pd, &pb, &ml_nf, &ml_dim, &ml_sa0, &ml_red1};
      /* FractionalMaxPool2d fwd (N=2,C=3,H=8,W=8,oH=4,oW=5,kW=3,kH=2) & bwd */
      struct {
        uint64_t data;
        int64_t sizes[4];
        int64_t strides[4];
      } pta_out = {pc, {2, 3, 4, 5}, {60, 20, 5, 1}},
        pta_idx = {pd, {2, 3, 4, 5}, {60, 20, 5, 1}},
        pta_in = {pa, {2, 3, 8, 8}, {192, 64, 8, 1}},
        pta_gi = {pb, {2, 3, 8, 8}, {192, 64, 8, 1}};
      struct {
        uint64_t data;
        int64_t sizes[3];
        int64_t strides[3];
      } pta_rs = {pe, {2, 3, 2}, {6, 2, 1}};
      int32_t pool_h = 2, pool_w = 3;
      void* p_fpf[6] = {&pta_out, &pta_idx, &pta_in, &pta_rs, &pool_h, &pool_w};
      void* p_fpb[3] = {&pta_gi, &pta_out, &pta_idx};
      /* CTCLoss fwd (mode 45) & bwd (log_beta noop + collect mode 46 bit12=0,1) */
      int64_t ctc_meta_host[6] = {5, 4, 2, 1, 0, 2}; /* in_len[2], tg_len[2], tg_off[2] */
      float ctc_go_nll[4] = {1.0f, 0.5f, 2.0f, 1.5f}; /* go[2], nll[2] */
      uint64_t in_len_p = pf, tg_len_p = pf + 16U, tg_off_p = pf + 32U;
      uint64_t go_p = pf + 64U, nll_p = pf + 72U;
      int64_t T_max = 5, max_S = 2, B_ctc = 2, C_ctc = 4, blank_ctc = 0;
      int64_t lp_is = 8, lp_bs = 4, lp_cs = 1, la_bs = 25, la_is = 5, la_ts = 1, tg_ts = 1, go_bs = 1;
      uint8_t zero_inf1 = 1U;
      void* p_ca[18] = {&pa,     &pb,     &in_len_p, &T_max,  &pd,     &tg_len_p,
                        &max_S,  &nll_p,  &lp_is,    &lp_bs,  &lp_cs,  &la_bs,
                        &la_is,  &la_ts,  &tg_off_p, &tg_ts,  &B_ctc,  &blank_ctc};
      void* p_cb[16] = {&pc,    &pb,    &in_len_p, &T_max,  &pd,    &tg_len_p,
                        &max_S, &lp_is, &lp_bs,    &lp_cs,  &la_bs, &la_is,
                        &tg_off_p, &tg_ts, &B_ctc, &blank_ctc};
      void* p_cc[30] = {&pe,     &go_p,   &go_bs,   &pa,     &pc,     &pb,       &in_len_p,
                        &T_max,  &pd,     &tg_len_p, &max_S, &nll_p,  &lp_is,    &lp_bs,
                        &lp_cs,  &lp_is,  &lp_bs,   &lp_cs,  &la_bs,  &la_is,    &la_ts,
                        &la_bs,  &la_is,  &la_ts,   &tg_off_p, &tg_ts, &B_ctc,   &C_ctc,
                        &blank_ctc, &zero_inf1};
      MF_TEST_REQUIRE(
          cuMemcpyHtoD_v2(d_d, h_maxidx, sizeof(h_maxidx)) == CUDA_SUCCESS &&
              cuMemcpyHtoD_v2(d_f, ctc_meta_host, sizeof(ctc_meta_host)) == CUDA_SUCCESS &&
              cuMemcpyHtoD_v2(d_f + UINT64_C(64), ctc_go_nll, sizeof(ctc_go_nll)) ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_ebm, b121_mod,
                  "_ZN2at6native40EmbeddingBag_accGradParametersKernel_maxIflEEvPKT0_PKT_PS4_ll") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_ebm, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ebm,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(6) && entries[5].value == UINT64_C(0x10) &&
              entries[8].value == UINT64_C(4) && entries[9].value == UINT64_C(2) &&
              entries[10].value == UINT64_C(2) &&
              cuModuleGetFunction(
                  &fn_mlf, b121_mod,
                  "_ZN2at6native37multilabel_margin_loss_forward_kernelIfEEvPT_PKS1_PKlS2_iib") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_mlf, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_mlf,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(4) && entries[5].value == UINT64_C(0x2024) &&
              entries[6].value == UINT64_C(8) && entries[7].value == UINT64_C(1) &&
              cuModuleGetFunction(
                  &fn_mlb, b121_mod,
                  "_ZN2at6native38multilabel_margin_loss_backward_kernelIfEEvPT_PKS1_S4_PKlS4_iibb") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_mlb, 4U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_mlb,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(32) && entries[5].value == UINT64_C(0x2028) &&
              entries[6].value == UINT64_C(8) && entries[7].value == UINT64_C(2) &&
              entries[8].value == UINT64_C(4),
          494);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_fpf, b121_mod,
              "_ZN2at6native36fractional_max_pool2d_out_cuda_frameIfEEvNS_27GenericPackedTensorAccessorIT_Lm4ENS_16DefaultPtrTraitsElEE") ==
              CUDA_SUCCESS &&
              cuLaunchKernel(fn_fpf, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_fpf,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(120) && entries[5].value == UINT64_C(0x202C) &&
              entries[6].value == UINT64_C(8) && entries[7].value == UINT64_C(8) &&
              entries[8].value == UINT64_C(4) && entries[9].value == UINT64_C(5) &&
              entries[10].value == UINT64_C(2) && entries[11].value == UINT64_C(3) &&
              entries[12].value == UINT64_C(3) && entries[13].value == UINT64_C(2) &&
              cuModuleGetFunction(
                  &fn_fpb, b121_mod,
                  "_ZN2at6native45fractional_max_pool2d_backward_out_cuda_frameIfEEvNS_27GenericPackedTensorAccessorIT_Lm4ENS_16DefaultPtrTraitsElEE") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_fpb, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_fpb,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(384) && entries[5].value == UINT64_C(0x2030) &&
              entries[6].value == UINT64_C(8) && entries[7].value == UINT64_C(8) &&
              entries[8].value == UINT64_C(4) && entries[9].value == UINT64_C(5) &&
              entries[12].value == UINT64_C(3) && entries[13].value == UINT64_C(2),
          498);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_ca, b121_mod,
              "_ZN2at6native29ctc_loss_log_alpha_gpu_kernelIfLN3c1010ScalarTypeE4EEEvPT_PKS3_") ==
              CUDA_SUCCESS &&
              cuLaunchKernel(fn_ca, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ca, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x2034) && entries[6].value == UINT64_C(5) &&
              entries[7].value == UINT64_C(2) && entries[8].value == UINT64_C(4) &&
              entries[9].value == UINT64_C(2) && entries[10].value == UINT64_C(0) &&
              entries[11].value == UINT64_C(4) && entries[12].value == UINT64_C(1) &&
              entries[13].value == UINT64_C(2) && entries[14].value == UINT64_C(1) &&
              entries[15].value == UINT64_C(4) &&
              cuModuleGetFunction(
                  &fn_cb, b121_mod,
                  "_ZN2at6native37ctc_loss_backward_log_beta_gpu_kernelIfLN3c1010ScalarTypeE4EEEvPT_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_cb, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_cb, (void**)0) ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_cc, b121_mod,
                  "_ZN2at6native36ctc_loss_backward_collect_gpu_kernelIfLN3c1010ScalarTypeE4EEEvPT_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_cc, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_cc, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(0x3f000000) && entries[5].value == UINT64_C(0x7038) &&
              entries[14].value == UINT64_C(1) && entries[15].value == UINT64_C(0x3fc00000) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1) &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
          499);
    }

    MF_TEST_REQUIRE(cuModuleUnload(mm_bf16_mod) == CUDA_SUCCESS &&
                        cuModuleUnload(mm_f16_mod) == CUDA_SUCCESS &&
                        cuModuleUnload(mm_f32_mod) == CUDA_SUCCESS &&
                        cuLibraryUnload(b121_lib) == CUDA_SUCCESS &&
                        cuStreamDestroy_v2(st121) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_h2d) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_f) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_e) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_d) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_c) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_b) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_a) == CUDA_SUCCESS &&
                        cuCtxDestroy_v2(context) == CUDA_SUCCESS,
                    495);
    transport.negotiated_capabilities = saved_caps;
    context = (CUcontext)0;
  }

  /* Batch 122 unit tests (requirements 500..514): O(1) refcounted cuMemFree_v2, 4-slot H2D
     staging ring + bump-offset packing + sync cuMemcpyHtoD_v2 staging + cuMemsetD8Async staging,
     multi-Jiterator capacity, ^sd16_ (0x300) BF16/FP32 decode GEMV, BF16 CoopMat FMHA fwd/bwd,
     and all live-audited Batch 122 PyTorch 2.11 routes + cuBLAS LU/QR driver launch dispatch. */
  {
    const uint64_t saved_caps122 = transport.negotiated_capabilities;
    CUlibrary b122_lib = (CUlibrary)0;
    CUmodule b122_mod = (CUmodule)0;
    CUmodule mm_f32_m122 = (CUmodule)0, mm_bf16_m122 = (CUmodule)0;
    CUstream st122 = (CUstream)0;
    CUdeviceptr d_a = (CUdeviceptr)0, d_b = (CUdeviceptr)0, d_c = (CUdeviceptr)0;
    CUdeviceptr d_d = (CUdeviceptr)0, d_e = (CUdeviceptr)0, d_f = (CUdeviceptr)0;
    CUdeviceptr d_stage = (CUdeviceptr)0;
    mf_argument_block_header_v1 hdr;
    mf_argument_entry_v1 entries[16];
    uint8_t kreq_f32[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 16U];
    uint8_t kreq_bf16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 16U];
    (void)memset(kreq_f32, 0, sizeof(kreq_f32));
    (void)memset(kreq_bf16, 0, sizeof(kreq_bf16));
    mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)kreq_f32,
                                     MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                     MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
                                     MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                     sizeof(kreq_f32));
    mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)kreq_bf16,
                                     MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                     MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1,
                                     MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                     sizeof(kreq_bf16));
    kreq_f32[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
    kreq_bf16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
    transport.negotiated_capabilities =
        saved_caps122 | MF_CLIENT_CAP_DIRECT_HOST_COPY_V1 | MF_CLIENT_CAP_COPY_REGION_V1;
    mf_cuda_provider_test_reset_v1();
    MF_TEST_REQUIRE(
        mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
            mf_cuda_provider_test_set_direct_registration_v1(
                UINT32_C(0), MF_SHARED_SUCCESS, MF_CLIENT_CONTROL_OK) == 0 &&
            cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
            cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
            cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
            cuStreamCreate(&st122, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_a, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_b, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_c, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_d, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_e, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_f, (size_t)262144) == CUDA_SUCCESS &&
            cuMemAlloc_v2(&d_stage, (size_t)(2U * 1024U * 1024U)) == CUDA_SUCCESS &&
            cuLibraryLoadData(&b122_lib, ".version 9.0\n", (CUjit_option*)0, (void**)0,
                              UINT32_C(0), (CUjit_option*)0, (void**)0, UINT32_C(0)) ==
                CUDA_SUCCESS &&
            cuLibraryGetModule(&b122_mod, b122_lib) == CUDA_SUCCESS &&
            cuModuleLoadData(&mm_f32_m122, kreq_f32) == CUDA_SUCCESS &&
            cuModuleLoadData(&mm_bf16_m122, kreq_bf16) == CUDA_SUCCESS,
        500);

    /* 1. O(1) refcounted cuMemFree_v2 (0-ref fastpath, arg-cache ref release, copy-cache ref
       release) + multi-Jiterator load stress (20 modules, 0 OOM). */
    {
      CUdeviceptr d_tmp0 = (CUdeviceptr)0, d_tmp1 = (CUdeviceptr)0;
      uint32_t pat4[4] = {0x11223344U, 0x55667788U, 0x99aabbccU, 0xddeeff00U};
      uint32_t out4[4] = {0};
      CUmodule jmods[20];
      uint8_t jcubin[512];
      mf_test_build_jiterator_cubin(jcubin, UINT32_C(0xd), 0, 0, 1);
      MF_TEST_REQUIRE(
          cuMemAlloc_v2(&d_tmp0, (size_t)4096) == CUDA_SUCCESS &&
              cuMemFree_v2(d_tmp0) == CUDA_SUCCESS && /* 0-ref O(1) skip */
              cuMemAlloc_v2(&d_tmp1, (size_t)4096) == CUDA_SUCCESS &&
              cuMemcpyHtoD_v2(d_tmp1, pat4, sizeof(pat4)) == CUDA_SUCCESS &&
              cuMemcpyDtoH_v2(out4, d_tmp1, sizeof(out4)) == CUDA_SUCCESS &&
              out4[0] == pat4[0] && out4[3] == pat4[3] &&
              cuMemFree_v2(d_tmp1) == CUDA_SUCCESS,
          501);
      for (uint32_t ji = UINT32_C(0); ji < UINT32_C(20); ++ji) {
        jmods[ji] = (CUmodule)0;
        MF_TEST_REQUIRE(cuModuleLoadData(&jmods[ji], jcubin) == CUDA_SUCCESS, 502);
      }
      for (uint32_t ji = UINT32_C(0); ji < UINT32_C(20); ++ji) {
        MF_TEST_REQUIRE(cuModuleUnload(jmods[ji]) == CUDA_SUCCESS, 502);
      }
    }

    /* 2. 4-slot H2D staging ring + 64B bump-offset packing + sync cuMemcpyHtoD_v2 staging
       (1..16 MiB) + cuMemsetD8Async staging + synchronous OOB error validation. */
    {
      const size_t sync_sz = (size_t)(1024U * 1024U);
      const size_t memset_sz = (size_t)(1536U * 1024U);
      uint8_t* h_buf = (uint8_t*)malloc(memset_sz);
      uint8_t* h_chk = (uint8_t*)malloc(memset_sz);
      uint8_t small_src[256];
      uint8_t small_chk[256];
      MF_TEST_REQUIRE(h_buf != (uint8_t*)0 && h_chk != (uint8_t*)0, 503);
      /* Bump-offset packing: 6 small async copies packed into active slot with immediate mutation. */
      {
        const size_t lens[6] = {13U, 100U, 7U, 64U, 19U, 53U};
        size_t off = (size_t)0;
        for (uint32_t si = UINT32_C(0); si < UINT32_C(6); ++si) {
          (void)memset(small_src, (int)(0x30U + si), lens[si]);
          MF_TEST_REQUIRE(cuMemcpyHtoDAsync_v2(d_stage + (uint64_t)off, small_src, lens[si],
                                               st122) == CUDA_SUCCESS,
                          503);
          (void)memset(small_src, 0xFF, lens[si]); /* Immediate host mutation must be safe! */
          off += lens[si];
        }
        MF_TEST_REQUIRE(cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                            cuMemcpyDtoH_v2(small_chk, d_stage, off) == CUDA_SUCCESS,
                        503);
        off = (size_t)0;
        for (uint32_t si = UINT32_C(0); si < UINT32_C(6); ++si) {
          MF_TEST_REQUIRE(small_chk[off] == (uint8_t)(0x30U + si) &&
                              small_chk[off + lens[si] - 1U] == (uint8_t)(0x30U + si),
                          503);
          off += lens[si];
        }
      }
      /* Sync cuMemcpyHtoD_v2 staging (1 MiB) + immediate host overwrite + OOB error check. */
      (void)memset(h_buf, 0x5A, sync_sz);
      h_buf[0] = UINT8_C(0xA1);
      h_buf[sync_sz - 1U] = UINT8_C(0xB2);
      MF_TEST_REQUIRE(cuMemcpyHtoD_v2(d_stage, h_buf, sync_sz) == CUDA_SUCCESS, 504);
      (void)memset(h_buf, 0x00, sync_sz); /* Immediate overwrite after sync H2D returns! */
      MF_TEST_REQUIRE(
          cuMemcpyDtoH_v2(h_chk, d_stage, sync_sz) == CUDA_SUCCESS &&
              h_chk[0] == UINT8_C(0xA1) && h_chk[sync_sz / 2U] == UINT8_C(0x5A) &&
              h_chk[sync_sz - 1U] == UINT8_C(0xB2) &&
              cuMemcpyHtoD_v2(d_stage + (uint64_t)(2U * 1024U * 1024U), h_buf, sync_sz) ==
                  CUDA_ERROR_INVALID_VALUE &&
              cuMemsetD8Async(d_stage, UINT8_C(0x7E), memset_sz, st122) == CUDA_SUCCESS &&
              cuStreamSynchronize(st122) == CUDA_SUCCESS &&
              cuMemcpyDtoH_v2(h_chk, d_stage, memset_sz) == CUDA_SUCCESS &&
              h_chk[0] == UINT8_C(0x7E) && h_chk[memset_sz / 2U] == UINT8_C(0x7E) &&
              h_chk[memset_sz - 1U] == UINT8_C(0x7E),
          504);
      free(h_chk);
      free(h_buf);
    }

    /* 3. Small-batch decode: BF16 aligned N=12 routes to general-batched-gemm-bf16-coopmat
       (64x64 WMMA, gemv_n_cutoff lowered 16->8); unaligned BF16 (K=80) & FP32 stay on ^sd16_
       (0x300) + BF16 CoopMat FMHA fwd (D=64 -> coopmat-d64) & bwd (fmha_dt == 1). */
    {
      CUfunction fn_sgemm = (CUfunction)0, fn_bfgemm = (CUfunction)0;
      CUfunction fn_fmha_bf_f = (CUfunction)0, fn_fmha_bf_b = (CUfunction)0;
      uint64_t pc = (uint64_t)d_c, pa = (uint64_t)d_a, pb = (uint64_t)d_b;
      uint32_t g_sd16[11] = {1536U, 1U, 0U, 128U, 12U, 64U, 64U, 64U, 128U, 0x3f800000U, 0U};
      uint32_t g_sd16_unaligned[11] = {1536U, 1U, 0U, 128U, 12U, 80U, 80U, 80U, 128U, 0x3f800000U, 0U};
      void* p_sd16[14] = {&pc,       &pa,       &pb,       &g_sd16[0], &g_sd16[1],
                          &g_sd16[2], &g_sd16[3], &g_sd16[4], &g_sd16[5], &g_sd16[6],
                          &g_sd16[7], &g_sd16[8], &g_sd16[9], &g_sd16[10]};
      void* p_sd16_unaligned[14] = {
          &pc, &pa, &pb, &g_sd16_unaligned[0], &g_sd16_unaligned[1], &g_sd16_unaligned[2],
          &g_sd16_unaligned[3], &g_sd16_unaligned[4], &g_sd16_unaligned[5], &g_sd16_unaligned[6],
          &g_sd16_unaligned[7], &g_sd16_unaligned[8], &g_sd16_unaligned[9], &g_sd16_unaligned[10]};
      struct {
        uint64_t query_ptr, key_ptr, value_ptr, attn_bias_ptr;
        uint64_t seqstart_q_ptr, seqstart_k_ptr, seqlen_k_ptr;
        uint32_t causal_diagonal_offset, _pad0;
        uint64_t output_ptr, output_accum_ptr, logsumexp_ptr;
        int32_t window_size;
        float scale;
        int32_t head_dim, head_dim_value, num_queries, num_keys, num_keys_absolute;
        uint8_t custom_mask_type, _pad1[3];
        int32_t q_strideM, k_strideM, v_strideM, bias_strideM, o_strideM;
        int32_t q_strideH, k_strideH, v_strideH;
        int64_t bias_strideH, q_strideB, k_strideB, v_strideB, bias_strideB;
        int32_t num_batches, num_heads;
        uint8_t use_dropout, _pad2[7];
        uint64_t dropout_batch_head_rng_offset;
        float dropout_prob;
        uint32_t _pad3;
        uint8_t rng_engine_inputs[40];
      } bf_fp;
      void* p_bf_f[1] = {&bf_fp};
      (void)memset(&bf_fp, 0, sizeof(bf_fp));
      bf_fp.query_ptr = (uint64_t)d_a;
      bf_fp.key_ptr = (uint64_t)d_b;
      bf_fp.value_ptr = (uint64_t)d_c;
      bf_fp.output_ptr = (uint64_t)d_d;
      bf_fp.scale = 0.125f;
      bf_fp.head_dim = 64;
      bf_fp.head_dim_value = 64;
      bf_fp.num_queries = 64;
      bf_fp.num_keys = 64;
      bf_fp.num_keys_absolute = 64;
      bf_fp.num_batches = 1;
      bf_fp.num_heads = 2;
      bf_fp.q_strideM = 64;
      bf_fp.q_strideH = 64 * 64;
      bf_fp.q_strideB = 2 * 64 * 64;
      bf_fp.k_strideM = 64;
      bf_fp.k_strideH = 64 * 64;
      bf_fp.k_strideB = 2 * 64 * 64;
      bf_fp.v_strideM = 64;
      bf_fp.v_strideH = 64 * 64;
      bf_fp.v_strideB = 2 * 64 * 64;
      bf_fp.o_strideM = 2 * 64;
      struct {
        uint64_t query_ptr, key_ptr, value_ptr, bias_ptr, logsumexp_ptr, output_ptr;
        uint64_t grad_output_ptr, delta_ptr, cu_seqlens_q_ptr, cu_seqlens_k_ptr;
        uint64_t grad_query_ptr, grad_key_ptr, grad_value_ptr, grad_bias_ptr;
        uint64_t workspace, workspace_gv, workspace_gq;
        int32_t window_size;
        float scale;
        int32_t head_dim, head_dim_value, num_queries, num_keys, num_heads;
        uint8_t custom_mask_type, _pad0[3];
        int64_t q_strideM, k_strideM, v_strideM, bias_strideM, gO_strideM, gB_strideM;
        int8_t gQKV_strideM_multiplier;
        uint8_t _pad1[7];
        uint64_t rng_engine_inputs[4];
        uint64_t dropout_batch_head_rng_offset;
        float dropout_prob;
        uint32_t _pad2;
        int64_t o_strideH;
        int32_t q_strideH, k_strideH, v_strideH;
        uint32_t _pad3;
        int64_t bias_strideH, o_strideB, q_strideB, k_strideB, v_strideB, bias_strideB;
        int64_t lse_strideB, lse_strideH, delta_strideB, delta_strideH;
        int32_t num_batches;
        int16_t num_splits_key;
        uint16_t _pad4;
        int64_t gO_strideB, gQ_strideB, gK_strideB, gV_strideB, gB_strideB;
        int64_t gO_strideH, gQ_strideH, gK_strideH, gV_strideH, gB_strideH;
      } bf_bp;
      void* p_bf_b[1] = {&bf_bp};
      (void)memset(&bf_bp, 0, sizeof(bf_bp));
      bf_bp.query_ptr = (uint64_t)d_a;
      bf_bp.key_ptr = (uint64_t)d_a;
      bf_bp.value_ptr = (uint64_t)d_a;
      bf_bp.output_ptr = (uint64_t)d_a;
      bf_bp.grad_output_ptr = (uint64_t)d_a;
      bf_bp.logsumexp_ptr = (uint64_t)d_b;
      bf_bp.delta_ptr = (uint64_t)d_b;
      bf_bp.grad_query_ptr = (uint64_t)d_c;
      bf_bp.grad_key_ptr = (uint64_t)d_c;
      bf_bp.grad_value_ptr = (uint64_t)d_c;
      bf_bp.scale = 0.125f;
      bf_bp.head_dim = 64;
      bf_bp.head_dim_value = 64;
      bf_bp.num_queries = 64;
      bf_bp.num_keys = 64;
      bf_bp.num_heads = 2;
      bf_bp.num_batches = 1;
      bf_bp.gQKV_strideM_multiplier = 1;
      bf_bp.q_strideM = 64;
      bf_bp.k_strideM = 64;
      bf_bp.v_strideM = 64;
      bf_bp.gO_strideM = 64;
      bf_bp.q_strideH = 4096;
      bf_bp.k_strideH = 4096;
      bf_bp.v_strideH = 4096;
      bf_bp.o_strideH = 4096;
      bf_bp.gO_strideH = 4096;
      bf_bp.gQ_strideH = 4096;
      bf_bp.gK_strideH = 4096;
      bf_bp.gV_strideH = 4096;
      bf_bp.lse_strideH = 64;
      bf_bp.delta_strideH = 64;
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_bfgemm, mm_bf16_m122, "metaflux_cublas_hgemm_bf16") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_sgemm, mm_f32_m122, "metaflux_cublas_sgemm_f32") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_bfgemm, 16U, 2U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, p_sd16,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(16) && entries[3].value == UINT64_C(1536) &&
              entries[6].value == UINT64_C(128) && entries[7].value == UINT64_C(12) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2) &&
              cuLaunchKernel(fn_bfgemm, 16U, 2U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, p_sd16_unaligned,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x306) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(32) &&
              cuLaunchKernel(fn_sgemm, 16U, 2U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, p_sd16,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x304) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(32) &&
              cuModuleGetFunction(&fn_fmha_bf_f, b122_mod,
                                  "fmha_cutlassF_bf16_aligned_64x64_rf_sm80") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_fmha_bf_f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bf_f,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[6].value == UINT64_C(2) && (entries[7].value & UINT64_C(3)) == UINT64_C(1) &&
              cuModuleGetFunction(&fn_fmha_bf_b, b122_mod,
                                  "_ZN7cutlass13fmha_cutlassB_bf16_aligned_64x64_rf_sm80Ev") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_fmha_bf_b, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bf_b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[8].value == UINT64_C(2) && (entries[9].value & UINT64_C(3)) == UINT64_C(1),
          505);
    }

    /* 4. grid_sampler_2d_backward Half & BFloat16 (with 0-stride broadcast grad_output). */
    {
      CUfunction fn_gsb_h = (CUfunction)0, fn_gsb_bf = (CUfunction)0;
      uint8_t ti_go[216], ti_in[216], ti_gr[216], ti_gi[216], ti_gg[216];
      uint64_t p_go = (uint64_t)d_a, p_in = (uint64_t)d_b, p_gr = (uint64_t)d_c;
      uint64_t p_gi = (uint64_t)d_d, p_gg = (uint64_t)d_e;
      uint32_t sz_in[4] = {1U, 2U, 4U, 4U}, st_in[4] = {32U, 16U, 4U, 1U};
      uint32_t sz_gr[4] = {1U, 4U, 4U, 2U}, st_gr[4] = {32U, 8U, 2U, 1U};
      uint32_t sz_go[4] = {1U, 2U, 4U, 4U}, st_go_bcast[4] = {0U, 0U, 0U, 0U};
      int32_t d4 = 4, nth = 16, interp0 = 0, pad0 = 0, span = 32;
      uint8_t ac0 = 0, req1 = 1;
      void* p_gsb[11] = {&nth, ti_go, ti_in, ti_gr, ti_gi, ti_gg,
                         &interp0, &pad0, &ac0, &span, &req1};
      (void)memset(ti_go, 0, sizeof(ti_go));
      (void)memset(ti_in, 0, sizeof(ti_in));
      (void)memset(ti_gr, 0, sizeof(ti_gr));
      (void)memset(ti_gi, 0, sizeof(ti_gi));
      (void)memset(ti_gg, 0, sizeof(ti_gg));
      (void)memcpy(ti_go, &p_go, 8U); (void)memcpy(ti_go + 8U, sz_go, 16U); (void)memcpy(ti_go + 108U, st_in, 16U); (void)memcpy(ti_go + 208U, &d4, 4U);
      (void)memcpy(ti_in, &p_in, 8U); (void)memcpy(ti_in + 8U, sz_in, 16U); (void)memcpy(ti_in + 108U, st_in, 16U); (void)memcpy(ti_in + 208U, &d4, 4U);
      (void)memcpy(ti_gr, &p_gr, 8U); (void)memcpy(ti_gr + 8U, sz_gr, 16U); (void)memcpy(ti_gr + 108U, st_gr, 16U); (void)memcpy(ti_gr + 208U, &d4, 4U);
      (void)memcpy(ti_gi, &p_gi, 8U); (void)memcpy(ti_gi + 8U, sz_in, 16U); (void)memcpy(ti_gi + 108U, st_in, 16U); (void)memcpy(ti_gi + 208U, &d4, 4U);
      (void)memcpy(ti_gg, &p_gg, 8U); (void)memcpy(ti_gg + 8U, sz_gr, 16U); (void)memcpy(ti_gg + 108U, st_gr, 16U); (void)memcpy(ti_gg + 208U, &d4, 4U);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_gsb_h, b122_mod,
              "_ZN2at6native31grid_sampler_2d_backward_kernelIN3c104HalfEiEEvT0_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_gsb_h, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_gsb,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x412),
          506);
      /* 0-stride broadcast grad_output for BFloat16 */
      (void)memcpy(ti_go + 108U, st_go_bcast, 16U);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_gsb_bf, b122_mod,
              "_ZN2at6native31grid_sampler_2d_backward_kernelIN3c108BFloat16EiEEvT0_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_gsb_bf, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_gsb,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x411),
          506);
    }

    /* 5. upsample_nearest1d + nearest-exact 1D/2D/3D fwd & bwd (flags |= 0x1000). */
    {
      CUfunction fn_n1f = (CUfunction)0, fn_n1b = (CUfunction)0;
      CUfunction fn_n2ef = (CUfunction)0, fn_n2eb = (CUfunction)0;
      CUfunction fn_n3ef = (CUfunction)0, fn_n3eb = (CUfunction)0;
      uint64_t p_src = (uint64_t)d_a, p_dst = (uint64_t)d_b;
      uint64_t u_n = 2U, u_c = 3U, u_nc = 6U, u_d = 4U, u_h = 4U, u_w = 4U, u_od = 8U, u_oh = 8U,
               u_ow = 8U;
      float sc_f = 0.5f, sc_b = 2.0f;
      void* p_n1f[9] = {&p_src, &u_n, &u_c, &u_w, &u_ow, &p_dst, &sc_f, &sc_f, &sc_f};
      void* p_n1b[9] = {&p_src, &u_n, &u_c, &u_ow, &u_w, &p_dst, &sc_b, &sc_b, &sc_b};
      void* p_n2f[9] = {&p_src, &p_dst, &u_nc, &u_h, &u_w, &u_oh, &u_ow, &sc_f, &sc_f};
      void* p_n2b[10] = {&p_src, &u_n, &u_c, &u_oh, &u_ow, &u_h, &u_w, &p_dst, &sc_b, &sc_b};
      void* p_n3f[13] = {&p_src, &u_n, &u_c, &u_d, &u_h, &u_w, &u_od,
                         &u_oh,  &u_ow, &p_dst, &sc_f, &sc_f, &sc_f};
      void* p_n3b[13] = {&p_src, &u_n, &u_c, &u_od, &u_oh, &u_ow, &u_d,
                         &u_h,   &u_w, &p_dst, &sc_b, &sc_b, &sc_b};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_n1f, b122_mod,
              "_ZN2at6native28upsample_nearest1d_out_frameIfXadL_ZNS0_17nearest_exact_idxEfiiEEEEv") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_n1f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_n1f, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x1024) && entries[6].value == UINT64_C(1) &&
              entries[7].value == UINT64_C(4) && entries[8].value == UINT64_C(1) &&
              entries[9].value == UINT64_C(8) &&
              cuModuleGetFunction(
                  &fn_n1b, b122_mod,
                  "_ZN2at6native37upsample_nearest1d_backward_out_frameIfXadL_ZNS0_17nearest_exact_idxEfiiEEEEv") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_n1b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_n1b, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x102C) &&
              cuModuleGetFunction(
                  &fn_n2ef, b122_mod,
                  "_ZN2at6native28upsample_nearest2d_out_frameIfXadL_ZNS0_17nearest_exact_idxEfiiEEEEv") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_n2ef, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_n2f,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x1024) &&
              cuModuleGetFunction(
                  &fn_n2eb, b122_mod,
                  "_ZN2at6native37upsample_nearest2d_backward_out_frameIfXadL_ZNS0_17nearest_exact_idxEfiiEEEEv") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_n2eb, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_n2b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x102C) &&
              cuModuleGetFunction(
                  &fn_n3ef, b122_mod,
                  "_ZN2at6native28upsample_nearest3d_out_frameIfXadL_ZNS0_17nearest_exact_idxEfiiEEEEv") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_n3ef, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_n3f,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x142C) &&
              cuModuleGetFunction(
                  &fn_n3eb, b122_mod,
                  "_ZN2at6native37upsample_nearest3d_backward_out_frameIfXadL_ZNS0_17nearest_exact_idxEfiiEEEEv") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_n3eb, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_n3b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x1430),
          507);
    }

    /* 6. Weighted EmbeddingBag (fwd op_mode=0, bwd_weight op_mode=1, bwd_psw op_mode=2)
       -> metaflux_general_embedding_bag_w (13 params). */
    {
      CUfunction fn_ebw_f = (CUfunction)0, fn_ebw_bw = (CUfunction)0, fn_ebw_bp = (CUfunction)0;
      uint64_t p_idx = (uint64_t)d_c, p_off = (uint64_t)d_d, p_w = (uint64_t)d_b;
      uint64_t p_out = (uint64_t)d_a, p_o2b = (uint64_t)d_e, p_psw = (uint64_t)d_f;
      int64_t num_idx = 5, num_bags = 4, feat = 8, ws0 = 8, ws1 = 1;
      int64_t psw_st = 1, pad64 = 1, num_w = 16;
      int32_t m_sum = 0;
      int64_t h_o2b[5] = {0, 0, 2, 2, 3};
      void* p_ebw[16] = {&p_idx, &p_off, &p_w, &p_out, &p_o2b, &num_idx, &num_bags, &feat,
                         &ws0,   &ws1,   &m_sum, &p_o2b, &p_psw, &psw_st,  &pad64,    &num_w};
      void* p_bp[12] = {&p_out, &ws0, &ws1, &p_w,     &ws0,  &ws1,
                        &p_idx, &p_o2b, &num_idx, &feat, &p_psw, &pad64};
      MF_TEST_REQUIRE(
          cuMemcpyHtoD_v2(d_e, h_o2b, sizeof(h_o2b)) == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_ebw_f, b122_mod,
                  "_ZN2at6native40EmbeddingBag_updateOutputKernel_sum_meanIflEEvPKT0_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_ebw_f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ebw,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(13) && entries[5].value == UINT64_C(32) &&
              entries[6].value == (UINT64_C(1) << 12U) && entries[7].value == UINT64_C(4) &&
              entries[8].value == UINT64_C(8) && entries[9].value == UINT64_C(5) &&
              entries[10].value == UINT64_C(16) && entries[11].value == UINT64_C(1) &&
              cuModuleGetFunction(
                  &fn_ebw_bw, b122_mod,
                  "_ZN2at6native44EmbeddingBag_accGradParametersKernel_sum_avgIflEEvPKT0_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_ebw_bw, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ebw,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(13) && entries[5].value == UINT64_C(128) &&
              entries[6].value == ((UINT64_C(1) << 2U) | (UINT64_C(1) << 12U)) &&
              cuModuleGetFunction(
                  &fn_ebw_bp, b122_mod,
                  "_ZN2at6native49_embedding_bag_per_sample_weights_backward_kernelIflEEvPKT_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_ebw_bp, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bp,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(13) && entries[5].value == UINT64_C(5) &&
              entries[6].value == ((UINT64_C(2) << 2U) | (UINT64_C(1) << 12U)) &&
              entries[7].value == UINT64_C(4),
          508);
    }

    /* 7. FractionalMaxPool3d fwd (mode 47 / 0x203C) & bwd (mode 48 / 0x2400) + max_unpool1d. */
    {
      CUfunction fn_fp3f = (CUfunction)0, fn_fp3b = (CUfunction)0;
      CUfunction fn_mu1f = (CUfunction)0, fn_mu1b = (CUfunction)0;
      uint64_t p_in = (uint64_t)d_a, p_out = (uint64_t)d_b, p_idx = (uint64_t)d_c;
      uint64_t p_rs = (uint64_t)d_d;
      int32_t nb = 2, nc = 3, iD = 4, iH = 5, iW = 6, oD = 2, oH = 3, oW = 4;
      int32_t pD = 2, pH = 2, pW = 2;
      void* p_fp3f[15] = {&p_in, &p_out, &p_idx, &p_rs, &nb, &nc, &iD, &iH,
                          &iW,   &oD,    &oH,    &oW,   &pD, &pH, &pW};
      void* p_fp3b[11] = {&p_out, &p_in, &p_idx, &nb, &nc, &iD, &iH, &iW, &oD, &oH, &oW};
      int64_t mu_n = 24, mu_c = 3, mu_iw = 4, mu_ow = 8;
      void* p_mu1[7] = {&mu_n, &p_in, &p_idx, &mu_c, &mu_iw, &mu_ow, &p_out};
      const uint64_t exp_in_pack = ((uint64_t)4 << 20U) | ((uint64_t)5 << 10U) | UINT64_C(6);
      const uint64_t exp_out_pack = ((uint64_t)2 << 20U) | ((uint64_t)3 << 10U) | UINT64_C(4);
      const uint64_t exp_pool_pack = ((uint64_t)2 << 20U) | ((uint64_t)2 << 10U) | UINT64_C(2);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_fp3f, b122_mod,
              "_ZN2at6native31fractional_max_pool3d_out_frameIffEEvPT_S2_PlS2_iiiiiiiiiii") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_fp3f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_fp3f,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(144) && entries[5].value == UINT64_C(0x203C) &&
              entries[6].value == UINT64_C(6) && entries[7].value == exp_in_pack &&
              entries[8].value == exp_out_pack && entries[9].value == exp_pool_pack &&
              cuModuleGetFunction(
                  &fn_fp3b, b122_mod,
                  "_ZN2at6native40fractional_max_pool3d_backward_out_frameIffEEvPT_S2_Pliiiiiiii") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_fp3b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_fp3b,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(720) && entries[5].value == UINT64_C(0x2400) &&
              entries[6].value == UINT64_C(6) && entries[7].value == exp_in_pack &&
              entries[8].value == exp_out_pack && entries[9].value == UINT64_C(0) &&
              cuModuleGetFunction(
                  &fn_mu1f, b122_mod,
                  "_ZN2at6native30max_unpooling1d_forward_kernelIfEEvlPKT_PKllllPS2_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_mu1f, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_mu1,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x414) && entries[6].value == UINT64_C(4) &&
              entries[7].value == UINT64_C(8) &&
              cuModuleGetFunction(
                  &fn_mu1b, b122_mod,
                  "_ZN2at6native31max_unpooling1d_backward_kernelIfEEvlPKT_PKllllPS2_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_mu1b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_mu1,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(0x418),
          509);
    }

    /* 8. Batch 122 Jiterator special ops (modes 124..134, incl. 2-input zeta with broadcast
       OffsetCalculator<2>, unknown Jiterator sentinel) + CalcIgamma/CalcIgammac (133/134). */
    {
      uint8_t cubin_v[512], cubin_u[512];
      CUmodule jm_v = (CUmodule)0, jm_u = (CUmodule)0;
      CUfunction fn_j = (CUfunction)0, fn_ig = (CUfunction)0, fn_igc = (CUfunction)0;
      int64_t jn = INT64_C(32);
      void* arr2[2] = {(void*)(uintptr_t)d_c, (void*)(uintptr_t)d_a};
      void* arr3[3] = {(void*)(uintptr_t)d_c, (void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b};
      void* pj2[3] = {&jn, arr2, (void*)0};
      void* pj3[3] = {&jn, arr3, (void*)0};
      uint8_t ic2[512], oc1[512];
      int32_t d1 = 1;
      uint32_t sz32 = 32U, st4 = 4U, st0 = 0U;
      void* pj_u[4] = {&jn, arr3, ic2, oc1};
      uint32_t n32 = 32U, dum0 = 0U;
      void* p_r1[3] = {&n32, &dum0, arr3};
      static const char* const jit_names[9] = {
          "i0e_vectorized4_kernel",      "i1_vectorized4_kernel",
          "i1e_vectorized4_kernel",      "ndtri_vectorized4_kernel",
          "log_ndtr_vectorized4_kernel", "bessel_j0_forward_vectorized4_kernel",
          "bessel_j1_forward_vectorized4_kernel", "spherical_bessel_j0_forward_vectorized4_kernel",
          "zeta_vectorized4_kernel"};
      const uint64_t jit_modes[9] = {124U, 125U, 126U, 127U, 128U, 129U, 130U, 131U, 132U};
      mf_test_build_jiterator_cubin(cubin_v, UINT32_C(0xd), 0, 1, 1); /* has_dfp=1 allowed! */
      mf_test_build_jiterator_cubin(cubin_u, UINT32_C(0x9), 0, 1, 0); /* 4B scalar, non-trivial */
      (void)memset(ic2, 0, sizeof(ic2));
      (void)memset(oc1, 0, sizeof(oc1));
      (void)memcpy(ic2, &d1, 4U); (void)memcpy(ic2 + 4U, &sz32, 4U);
      (void)memcpy(ic2 + 304U, &st4, 4U); (void)memcpy(ic2 + 308U, &st0, 4U); /* bcast src1 */
      (void)memcpy(oc1, &d1, 4U); (void)memcpy(oc1 + 4U, &sz32, 4U);
      (void)memcpy(oc1 + 304U, &st4, 4U);
      MF_TEST_REQUIRE(cuModuleLoadData(&jm_v, cubin_v) == CUDA_SUCCESS &&
                          cuModuleLoadData(&jm_u, cubin_u) == CUDA_SUCCESS,
                      510);
      for (uint32_t k = UINT32_C(0); k < UINT32_C(9); ++k) {
        void** pk = (k == UINT32_C(8)) ? pj3 : pj2;
        MF_TEST_REQUIRE(
            cuModuleGetFunction(&fn_j, jm_v, jit_names[k]) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_j, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, pk, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == jit_modes[k],
            510);
      }
      /* 2-input non-vectorized zeta with broadcast src1 (stride 0) + unknown Jiterator sentinel */
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_j, jm_u, "zeta_kernel") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_j, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, pj_u, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(132) &&
              cuModuleGetFunction(&fn_j, jm_v, "unknown_jiterator_op_vectorized4_kernel") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_j, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, pj2, (void**)0) ==
                  CUDA_ERROR_NOT_SUPPORTED &&
              cuModuleGetFunction(
                  &fn_ig, b122_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E10CalcIgammaIfESt5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_ig, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_r1, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(133) &&
              cuModuleGetFunction(
                  &fn_igc, b122_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi4E11CalcIgammacIfESt5arrayIPcLm3EEEEviT0_T1_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_igc, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_r1, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(134) &&
              cuModuleUnload(jm_u) == CUDA_SUCCESS && cuModuleUnload(jm_v) == CUDA_SUCCESS,
          511);
    }

    /* 9. int32 N-D cumsum/cumprod, searchsorted i32 + sorter (flags_ext |= 12), 3D
       index_elementwise_kernel (eff_n == 3 slice), and driver getrf/getrs/geqrf launch dispatch. */
    {
      CUfunction fn_cs_i32 = (CUfunction)0, fn_cp_i32 = (CUfunction)0;
      CUfunction fn_ss_i32 = (CUfunction)0, fn_idx3d = (CUfunction)0;
      CUfunction fn_getrf = (CUfunction)0, fn_geqrf = (CUfunction)0;
      uint64_t p_out = (uint64_t)d_a, p_in = (uint64_t)d_b, p_idx = (uint64_t)d_c;
      uint64_t p_aux = (uint64_t)d_d;
      uint32_t cs_rows = 4U, cs_cols = 8U, cs_inner = 4U;
      int32_t cs_init = 1;
      void* p_scan[8] = {&p_out,    &p_in,  &cs_rows, &cs_cols,
                         &cs_inner, &cs_rows, &cs_cols, &cs_init};
      /* searchsorted i32 values + sorter != NULL -> flags_ext = 4 | 8 = 12 */
      int64_t ss_idim_in = 8, ss_idim_bd = 8, ss_numel = 16;
      uint8_t ss_r0 = 0, ss_1d0 = 0;
      void* p_ss_i32[9] = {&p_out, &p_in, &p_idx, &p_aux, &ss_idim_in,
                           &ss_idim_bd, &ss_numel, &ss_r0, &ss_1d0};
      /* 3D index_elementwise_kernel (eff_n == 3: dims {4, 2, 3}) */
      uint8_t idx3d_cl[1100];
      int32_t idx3d_dims = 3, idx3d_nidx = 1;
      int64_t idx3d_tot = 24, idx3d_isz = 8, idx3d_ist = 32;
      uint32_t d_sz[3] = {4U, 2U, 3U};
      uint32_t d_st[3][3] = {
          {4U, 4U, 0U},
          {32U, 16U, 8U},
          {128U, 64U, 16U},
      };
      void* p_idx3d[2] = {&idx3d_tot, idx3d_cl};
      (void)memset(idx3d_cl, 0, sizeof(idx3d_cl));
      (void)memcpy(idx3d_cl, &idx3d_dims, 4U);
      for (uint32_t di = 0U; di < 3U; ++di) {
        (void)memcpy(idx3d_cl + 4U + di * 12U, &d_sz[di], 4U);
        (void)memcpy(idx3d_cl + 304U + di * 12U, d_st[di], 12U);
      }
      (void)memcpy(idx3d_cl + 608U, &p_out, 8U);
      (void)memcpy(idx3d_cl + 616U, &p_in, 8U);
      (void)memcpy(idx3d_cl + 624U, &idx3d_nidx, 4U);
      (void)memcpy(idx3d_cl + 632U, &p_idx, 8U);
      (void)memcpy(idx3d_cl + 832U, &idx3d_isz, 8U);
      (void)memcpy(idx3d_cl + 1032U, &idx3d_ist, 8U);
      /* Driver metaflux_cublas_getrf_getrs_f32 & metaflux_cublas_geqrf_f32 */
      uint32_t la_batch = 3U, la_fl0 = 0U, la_fl4 = 4U, la_n = 4U, la_nrhs = 1U, la_lda = 4U;
      uint32_t la_ldb = 4U, la_m = 6U, la_stau = 4U;
      void* p_getrf[10] = {&p_out, &p_out, &p_idx, &p_aux, &la_batch,
                           &la_fl0, &la_n, &la_nrhs, &la_lda, &la_ldb};
      void* p_isamax[10] = {&p_in, &p_in, &p_aux, &p_in, &la_nrhs,
                            &la_fl4, &la_n, &la_nrhs, &la_nrhs, &la_nrhs};
      void* p_geqrf[10] = {&p_out, &p_in, &p_idx, &p_aux, &la_batch,
                           &la_fl0, &la_m, &la_n, &la_m, &la_stau};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_cs_i32, b122_mod,
              "_ZN2at6native27tensor_kernel_scan_outer_dimIilNSt3__14plusIlEEEEvPT0_PKT_jjjjjjT1_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_cs_i32, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_scan,
                             (void**)0) == CUDA_SUCCESS &&
              cuModuleGetFunction(
                  &fn_cp_i32, b122_mod,
                  "_ZN2at6native27tensor_kernel_scan_outer_dimIilNSt3__110multipliesIlEEEEvPT0_PKT_jjjjjjT1_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_cp_i32, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_scan,
                             (void**)0) == CUDA_SUCCESS,
          512);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_ss_i32, b122_mod,
              "_ZN2at6native24searchsorted_cuda_kernelIilEEvPT0_PKT_S5_PKllllbb") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_ss_i32, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ss_i32,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[9].value == UINT64_C(12),
          528);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(
              &fn_idx3d, b122_mod,
              "_ZN2at6native24index_elementwise_kernelILi128ELi4EZNS0_17index_kernel_implINS0_10OpaqueTypeILi4EEEEEvRNS_14TensorIteratorBaseEN3c108ArrayRefIlEES9_E3$_0EEvlT1_") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_idx3d, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_idx3d,
                             (void**)0) == CUDA_SUCCESS,
          529);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_getrf, mm_f32_m122, "metaflux_cublas_getrf_getrs_f32") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_getrf, 3U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_getrf,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(10) && entries[4].value == UINT64_C(3) &&
              entries[5].value == UINT64_C(0) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(3) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(128),
          530);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_getrf, 1U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_isamax,
                         (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(4) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(1),
          531);
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_geqrf, mm_f32_m122, "metaflux_cublas_geqrf_f32") ==
                  CUDA_SUCCESS &&
              cuLaunchKernel(fn_geqrf, 3U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_geqrf,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(10) && entries[6].value == UINT64_C(6) &&
              entries[9].value == UINT64_C(4) &&
              cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS,
          532);
    }

    /* Batch 123: sm_80 compute capability + opt-in shmem 166912, pytorch_flash fwd/bwd +
       bit15 lse_unpadded_m + GQA + D=64 CoopMat, strided sqrt_kernel_cuda (corrcoef),
       20 remaining torch.special.* ops + sm_80 Jiterator FP16/BF16 ELF64 parsing,
       EmbeddingBag broadcast grad + EmbeddingBackwardKernel.cu sorted pipeline,
       and O(k) per-memory arg-cache release + O(1) host free/unregister. */
    {
      int attr_major = 0, attr_minor = -1, attr_sm_shmem = 0, attr_optin = 0;
      int func_ptx = 0, func_dyn = 0;
      CUfunction fn_probe = (CUfunction)0;
      MF_TEST_REQUIRE(
          cuDeviceGetAttribute(&attr_major, (CUdevice_attribute)75, device) == CUDA_SUCCESS &&
              attr_major == 8 &&
              cuDeviceGetAttribute(&attr_minor, (CUdevice_attribute)76, device) == CUDA_SUCCESS &&
              attr_minor == 0 &&
              cuDeviceGetAttribute(&attr_sm_shmem, (CUdevice_attribute)81, device) == CUDA_SUCCESS &&
              attr_sm_shmem == 167936 &&
              cuDeviceGetAttribute(&attr_optin, (CUdevice_attribute)97, device) == CUDA_SUCCESS &&
              attr_optin == 166912 &&
              cuModuleGetFunction(&fn_probe, b122_mod,
                                  "_ZN13pytorch_flash16flash_fwd_kernelI20Flash_fwd_kernel_tEEvNS_16Flash_fwd_paramsE") ==
                  CUDA_SUCCESS &&
              cuFuncGetAttribute(&func_ptx, (CUfunction_attribute)5, fn_probe) == CUDA_SUCCESS &&
              func_ptx == 80 &&
              cuFuncGetAttribute(&func_dyn, (CUfunction_attribute)8, fn_probe) == CUDA_SUCCESS &&
              func_dyn == 166912 &&
              cuFuncSetAttribute(fn_probe, (CUfunction_attribute)8, 147456) == CUDA_SUCCESS &&
              cuFuncSetAttribute(fn_probe, (CUfunction_attribute)8, 166912) == CUDA_SUCCESS &&
              cuFuncSetAttribute(fn_probe, (CUfunction_attribute)8, 166913) ==
                  CUDA_ERROR_INVALID_VALUE,
          514);

      /* pytorch_flash fwd (FP16 D=64 CoopMat, BF16 D=128 CoopMat, GQA h=4/hk=2, splitkv/combine)
         and bwd (dot_do_o, dq_dk_dv_loop_seqk_parallel, convert_dq no-op). */
      {
        uint8_t fp_buf[0x1d8];
        uint8_t bp_buf[0x288];
        CUfunction fn_pf_fwd = (CUfunction)0, fn_pf_split = (CUfunction)0,
                   fn_pf_comb = (CUfunction)0;
        CUfunction fn_pf_dot = (CUfunction)0, fn_pf_bwd = (CUfunction)0,
                   fn_pf_conv = (CUfunction)0;
        uint64_t u_q = (uint64_t)d_a, u_k = (uint64_t)d_b, u_v = (uint64_t)d_c;
        uint64_t u_o = (uint64_t)d_d, u_lse = (uint64_t)d_e, u_del = (uint64_t)d_f;
        int64_t sb = 2 * 64 * 64, sm = 2 * 64, sh = 64;
        int32_t b1 = 1, h2 = 2, hk2 = 2, h4 = 4, sq64 = 64, sk64 = 64, sqr128 = 128;
        int32_t d64 = 64, d128 = 128, wneg = -1, w0 = 0;
        float sc_f = 0.125f, keep1 = 1.0f;
        void* p_pf[1] = {fp_buf};
        void* p_pb[1] = {bp_buf};
        (void)memset(fp_buf, 0, sizeof(fp_buf));
        (void)memcpy(fp_buf + 0x000, &u_q, 8U);
        (void)memcpy(fp_buf + 0x008, &u_k, 8U);
        (void)memcpy(fp_buf + 0x010, &u_v, 8U);
        (void)memcpy(fp_buf + 0x018, &sb, 8U);
        (void)memcpy(fp_buf + 0x020, &sb, 8U);
        (void)memcpy(fp_buf + 0x028, &sb, 8U);
        (void)memcpy(fp_buf + 0x030, &sm, 8U);
        (void)memcpy(fp_buf + 0x038, &sm, 8U);
        (void)memcpy(fp_buf + 0x040, &sm, 8U);
        (void)memcpy(fp_buf + 0x048, &sh, 8U);
        (void)memcpy(fp_buf + 0x050, &sh, 8U);
        (void)memcpy(fp_buf + 0x058, &sh, 8U);
        (void)memcpy(fp_buf + 0x060, &h2, 4U);
        (void)memcpy(fp_buf + 0x064, &hk2, 4U);
        (void)memcpy(fp_buf + 0x070, &u_o, 8U);
        (void)memcpy(fp_buf + 0x080, &sb, 8U);
        (void)memcpy(fp_buf + 0x088, &sm, 8U);
        (void)memcpy(fp_buf + 0x090, &sh, 8U);
        (void)memcpy(fp_buf + 0x0a0, &u_lse, 8U);
        (void)memcpy(fp_buf + 0x0b0, &b1, 4U);
        (void)memcpy(fp_buf + 0x0b4, &sq64, 4U);
        (void)memcpy(fp_buf + 0x0b8, &sk64, 4U);
        (void)memcpy(fp_buf + 0x0c0, &d64, 4U);
        (void)memcpy(fp_buf + 0x0c4, &sqr128, 4U);
        (void)memcpy(fp_buf + 0x0d8, &sc_f, 4U);
        (void)memcpy(fp_buf + 0x174, &keep1, 4U);
        (void)memcpy(fp_buf + 0x184, &wneg, 4U);
        (void)memcpy(fp_buf + 0x188, &w0, 4U);
        fp_buf[0x1b8] = UINT8_C(0); /* FP16 */
        fp_buf[0x1b9] = UINT8_C(1); /* is_causal */
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_pf_fwd, b122_mod,
                "_ZN13pytorch_flash16flash_fwd_kernelI20Flash_fwd_kernel_tEEvNS_16Flash_fwd_paramsE") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_pf_split, b122_mod,
                    "_ZN13pytorch_flash24flash_fwd_splitkv_kernelI20Flash_fwd_kernel_tEEvNS_16Flash_fwd_paramsE") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_pf_comb, b122_mod,
                    "_ZN13pytorch_flash32flash_fwd_splitkv_combine_kernelI20Flash_fwd_kernel_tEEvNS_16Flash_fwd_paramsE") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_pf_fwd, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pf,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(16) && entries[6].value == UINT64_C(2) &&
                (entries[7].value & UINT64_C(3)) == UINT64_C(2) &&
                (entries[7].value & (UINT64_C(1) << 15U)) != UINT64_C(0) &&
                entries[12].value == UINT64_C(64) &&
                cuLaunchKernel(fn_pf_split, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pf,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_pf_comb, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pf,
                               (void**)0) == CUDA_SUCCESS,
            515);
        /* BF16 D=128 + GQA (h=4, hk=2, seqlen=16). */
        {
          int32_t sq16 = 16;
          int64_t sm_q = 4 * 128, sb_q = 16 * 4 * 128, sm_k = 2 * 128, sb_k = 16 * 2 * 128,
                  sh128 = 128;
          (void)memcpy(fp_buf + 0x018, &sb_q, 8U);
          (void)memcpy(fp_buf + 0x020, &sb_k, 8U);
          (void)memcpy(fp_buf + 0x028, &sb_k, 8U);
          (void)memcpy(fp_buf + 0x030, &sm_q, 8U);
          (void)memcpy(fp_buf + 0x038, &sm_k, 8U);
          (void)memcpy(fp_buf + 0x040, &sm_k, 8U);
          (void)memcpy(fp_buf + 0x048, &sh128, 8U);
          (void)memcpy(fp_buf + 0x050, &sh128, 8U);
          (void)memcpy(fp_buf + 0x058, &sh128, 8U);
          (void)memcpy(fp_buf + 0x060, &h4, 4U);
          (void)memcpy(fp_buf + 0x064, &hk2, 4U);
          (void)memcpy(fp_buf + 0x080, &sb_q, 8U);
          (void)memcpy(fp_buf + 0x088, &sm_q, 8U);
          (void)memcpy(fp_buf + 0x090, &sh128, 8U);
          (void)memcpy(fp_buf + 0x0b4, &sq16, 4U);
          (void)memcpy(fp_buf + 0x0b8, &sq16, 4U);
          (void)memcpy(fp_buf + 0x0c0, &d128, 4U);
          fp_buf[0x1b8] = UINT8_C(1); /* BF16 */
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_pf_fwd, 4U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pf,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (entries[7].value & UINT64_C(3)) == UINT64_C(1) &&
                  (entries[7].value & (UINT64_C(1) << 15U)) != UINT64_C(0) &&
                  entries[12].value == UINT64_C(128),
              516);
        }
        /* pytorch_flash bwd: dot_do_o + dq_dk_dv_loop_seqk_parallel + convert_dq. */
        (void)memset(bp_buf, 0, sizeof(bp_buf));
        (void)memcpy(bp_buf + 0x000, &u_q, 8U);
        (void)memcpy(bp_buf + 0x008, &u_k, 8U);
        (void)memcpy(bp_buf + 0x010, &u_v, 8U);
        (void)memcpy(bp_buf + 0x018, &sb, 8U);
        (void)memcpy(bp_buf + 0x020, &sb, 8U);
        (void)memcpy(bp_buf + 0x028, &sb, 8U);
        (void)memcpy(bp_buf + 0x030, &sm, 8U);
        (void)memcpy(bp_buf + 0x038, &sm, 8U);
        (void)memcpy(bp_buf + 0x040, &sm, 8U);
        (void)memcpy(bp_buf + 0x048, &sh, 8U);
        (void)memcpy(bp_buf + 0x050, &sh, 8U);
        (void)memcpy(bp_buf + 0x058, &sh, 8U);
        (void)memcpy(bp_buf + 0x060, &h2, 4U);
        (void)memcpy(bp_buf + 0x064, &hk2, 4U);
        (void)memcpy(bp_buf + 0x070, &u_o, 8U);
        (void)memcpy(bp_buf + 0x080, &sb, 8U);
        (void)memcpy(bp_buf + 0x088, &sm, 8U);
        (void)memcpy(bp_buf + 0x090, &sh, 8U);
        (void)memcpy(bp_buf + 0x0a0, &u_lse, 8U);
        (void)memcpy(bp_buf + 0x0b0, &b1, 4U);
        (void)memcpy(bp_buf + 0x0b4, &sq64, 4U);
        (void)memcpy(bp_buf + 0x0b8, &sk64, 4U);
        (void)memcpy(bp_buf + 0x0c0, &d64, 4U);
        (void)memcpy(bp_buf + 0x0c4, &sqr128, 4U);
        (void)memcpy(bp_buf + 0x0d8, &sc_f, 4U);
        (void)memcpy(bp_buf + 0x174, &keep1, 4U);
        (void)memcpy(bp_buf + 0x184, &wneg, 4U);
        (void)memcpy(bp_buf + 0x188, &w0, 4U);
        bp_buf[0x1b8] = UINT8_C(1); /* BF16 */
        bp_buf[0x1b9] = UINT8_C(1); /* causal */
        (void)memcpy(bp_buf + 0x1d8, &u_o, 8U);
        (void)memcpy(bp_buf + 0x1e0, &u_q, 8U);
        (void)memcpy(bp_buf + 0x1e8, &u_k, 8U);
        (void)memcpy(bp_buf + 0x1f0, &u_v, 8U);
        (void)memcpy(bp_buf + 0x210, &sb, 8U);
        (void)memcpy(bp_buf + 0x218, &sm, 8U);
        (void)memcpy(bp_buf + 0x220, &sh, 8U);
        (void)memcpy(bp_buf + 0x228, &sb, 8U);
        (void)memcpy(bp_buf + 0x230, &sb, 8U);
        (void)memcpy(bp_buf + 0x238, &sb, 8U);
        (void)memcpy(bp_buf + 0x240, &sm, 8U);
        (void)memcpy(bp_buf + 0x248, &sm, 8U);
        (void)memcpy(bp_buf + 0x250, &sm, 8U);
        (void)memcpy(bp_buf + 0x258, &sh, 8U);
        (void)memcpy(bp_buf + 0x260, &sh, 8U);
        (void)memcpy(bp_buf + 0x268, &sh, 8U);
        (void)memcpy(bp_buf + 0x270, &u_del, 8U);
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_pf_dot, b122_mod,
                "_ZN13pytorch_flash25flash_bwd_dot_do_o_kernelILi16E20Flash_bwd_kernel_tEEvNS_16Flash_bwd_paramsE") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_pf_bwd, b122_mod,
                    "_ZN13pytorch_flash44flash_bwd_dq_dk_dv_loop_seqk_parallel_kernelI20Flash_bwd_kernel_tEEvNS_16Flash_bwd_paramsE") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_pf_conv, b122_mod,
                    "_ZN13pytorch_flash27flash_bwd_convert_dq_kernelI20Flash_bwd_kernel_tEEvNS_16Flash_bwd_paramsEi") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_pf_dot, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pb,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[8].value == UINT64_C(128) && entries[14].value == UINT64_C(128) &&
                cuLaunchKernel(fn_pf_bwd, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pb,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[8].value == UINT64_C(2) &&
                (entries[9].value & UINT64_C(3)) == UINT64_C(1) &&
                entries[13].value == (UINT64_C(64) | (UINT64_C(64) << 16U)) &&
                entries[14].value == UINT64_C(128) &&
                cuLaunchKernel(fn_pf_conv, 2U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pb,
                               (void**)0) == CUDA_SUCCESS,
            517);
      }

      /* Non-contiguous strided sqrt_kernel_cuda (torch.corrcoef) -> general-bwd-elem mode 10. */
      {
        CUfunction fn_sqrt_nc = (CUfunction)0;
        uint32_t n_sq = 16U;
        uint8_t closure[2048];
        uint64_t p_dst = (uint64_t)d_c, p_src = (uint64_t)d_a;
        int32_t dims1 = 1;
        uint32_t sz16 = 16U, st_out = 4U, st_in = 16U; /* non-contiguous stride 4 floats */
        void* p_sq[2] = {&n_sq, closure};
        (void)memset(closure, 0, sizeof(closure));
        /* gpu_kernel_impl_nocast closure: [0]=OffsetCalculator<2>(dims=1, sizes[0]=16 @4,
           strides[0]={4, 16} @304), [504..519]=data[2]. */
        (void)memcpy(closure + 0U, &dims1, 4U);
        (void)memcpy(closure + 4U, &sz16, 4U);
        (void)memcpy(closure + 304U, &st_out, 4U);
        (void)memcpy(closure + 308U, &st_in, 4U);
        (void)memcpy(closure + 504U, &p_dst, 8U);
        (void)memcpy(closure + 512U, &p_src, 8U);
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_sqrt_nc, b122_mod,
                "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocastIZZZNS0_16sqrt_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE0_clEvENKUlvE0_clEvEUlfE_EEvS4_RKT_EUliE_EEviT1_") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_sqrt_nc, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_sq,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                (entries[5].value & UINT64_C(0xff)) == UINT64_C(10),
            518);
      }

      /* All 20 remaining torch.special.* ops in mf_route_117 + sm_80 F2FP/DFMA CUBIN parsing. */
      {
        uint8_t cubin_sm80_f32[512], cubin_sm80_f16[512], cubin_sm80_bf16[512];
        CUmodule jm_s32 = (CUmodule)0, jm_s16 = (CUmodule)0, jm_sbf = (CUmodule)0;
        CUfunction fn_sp = (CUfunction)0;
        int64_t jn = INT64_C(32);
        void* arr2[2] = {(void*)(uintptr_t)d_c, (void*)(uintptr_t)d_a};
        void* arr3[3] = {(void*)(uintptr_t)d_c, (void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b};
        void* pj2[3] = {&jn, arr2, (void*)0};
        void* pj3[3] = {&jn, arr3, (void*)0};
        static const char* const sp_unary[8] = {
            "modified_bessel_i0_forward_vectorized4_kernel",
            "modified_bessel_k0_forward_vectorized4_kernel",
            "modified_bessel_k1_forward_vectorized4_kernel",
            "scaled_modified_bessel_k0_forward_vectorized4_kernel",
            "scaled_modified_bessel_k1_forward_vectorized4_kernel",
            "bessel_y0_forward_vectorized4_kernel",
            "bessel_y1_forward_vectorized4_kernel",
            "airy_ai_forward_vectorized4_kernel",
        };
        static const uint64_t sp_umodes[8] = {118U, 135U, 136U, 137U, 138U, 139U, 140U, 141U};
        static const char* const sp_bin[12] = {
            "chebyshev_polynomial_t_forward_vectorized4_kernel",
            "chebyshev_polynomial_u_forward_vectorized4_kernel",
            "chebyshev_polynomial_v_forward_vectorized4_kernel",
            "chebyshev_polynomial_w_forward_vectorized4_kernel",
            "shifted_chebyshev_polynomial_t_forward_vectorized4_kernel",
            "shifted_chebyshev_polynomial_u_forward_vectorized4_kernel",
            "shifted_chebyshev_polynomial_v_forward_vectorized4_kernel",
            "shifted_chebyshev_polynomial_w_forward_vectorized4_kernel",
            "hermite_polynomial_h_forward_vectorized4_kernel",
            "hermite_polynomial_he_forward_vectorized4_kernel",
            "laguerre_polynomial_l_forward_vectorized4_kernel",
            "legendre_polynomial_p_forward_vectorized4_kernel",
        };
        static const uint64_t sp_bmodes[12] = {142U, 143U, 144U, 145U, 146U, 147U,
                                               148U, 149U, 150U, 151U, 152U, 153U};
        /* Build f32 with dfp=1, plus sm_80 FP16 (0x23e hi=0) & sm_80 BF16 (0x23e hi=0x1000). */
        mf_test_build_jiterator_cubin(cubin_sm80_f32, UINT32_C(0xd), 0, 1, 1);
        mf_test_build_jiterator_cubin(cubin_sm80_f16, UINT32_C(0xb), 0, 1, 1);
        mf_test_build_jiterator_cubin(cubin_sm80_bf16, UINT32_C(0xb), 0, 1, 1);
        {
          /* Patch instruction slot 1 (text_off=128 + 16 = 144) to sm_80 F2FP (op=0x23e). */
          const uint64_t f2fp_lo = UINT64_C(0x23e);
          const uint64_t f2fp_f16_hi = UINT64_C(0x0);
          const uint64_t f2fp_bf16_hi = UINT64_C(0x1000);
          (void)memcpy(cubin_sm80_f16 + 144U, &f2fp_lo, 8U);
          (void)memcpy(cubin_sm80_f16 + 152U, &f2fp_f16_hi, 8U);
          (void)memcpy(cubin_sm80_bf16 + 144U, &f2fp_lo, 8U);
          (void)memcpy(cubin_sm80_bf16 + 152U, &f2fp_bf16_hi, 8U);
        }
        MF_TEST_REQUIRE(cuModuleLoadData(&jm_s32, cubin_sm80_f32) == CUDA_SUCCESS &&
                            cuModuleLoadData(&jm_s16, cubin_sm80_f16) == CUDA_SUCCESS &&
                            cuModuleLoadData(&jm_sbf, cubin_sm80_bf16) == CUDA_SUCCESS,
                        519);
        for (uint32_t ui = UINT32_C(0); ui < UINT32_C(8); ++ui) {
          MF_TEST_REQUIRE(
              cuModuleGetFunction(&fn_sp, jm_s32, sp_unary[ui]) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_sp, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, pj2,
                                 (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (entries[5].value & UINT64_C(0xff)) == sp_umodes[ui],
              520);
        }
        for (uint32_t bi = UINT32_C(0); bi < UINT32_C(12); ++bi) {
          MF_TEST_REQUIRE(
              cuModuleGetFunction(&fn_sp, jm_s32, sp_bin[bi]) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_sp, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, pj3,
                                 (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (entries[5].value & UINT64_C(0xff)) == sp_bmodes[bi],
              521);
        }
        /* Verify sm_80 FP16 (dt=2) vs BF16 (dt=1) classification via 0x23e hi bit 12. */
        MF_TEST_REQUIRE(
            cuModuleGetFunction(&fn_sp, jm_s16, "airy_ai_forward_vectorized4_kernel") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_sp, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, pj2, (void**)0) ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(&fn_sp, jm_sbf, "airy_ai_forward_vectorized4_kernel") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_sp, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, pj2, (void**)0) ==
                    CUDA_SUCCESS &&
                cuModuleUnload(jm_sbf) == CUDA_SUCCESS &&
                cuModuleUnload(jm_s16) == CUDA_SUCCESS && cuModuleUnload(jm_s32) == CUDA_SUCCESS,
            522);
      }

      /* EmbeddingBag(per_sample_weights) broadcast grad (g_st0=0, g_st1=0) +
         EmbeddingBackwardKernel.cu sorted pipeline (m0, nump, m1, m2 bags/non-bags, m3). */
      {
        CUfunction fn_bp_bc = (CUfunction)0;
        CUfunction fn_m0 = (CUfunction)0, fn_np = (CUfunction)0, fn_m1 = (CUfunction)0;
        CUfunction fn_m2b = (CUfunction)0, fn_m2 = (CUfunction)0, fn_m3 = (CUfunction)0;
        uint64_t p_grad = (uint64_t)d_a, p_w = (uint64_t)d_b, p_idx = (uint64_t)d_c;
        uint64_t p_o2b = (uint64_t)d_e, p_out = (uint64_t)d_f;
        int64_t z0 = 0, ws0 = 8, ws1 = 1, l5 = 5, d8 = 8, padm1 = -1;
        int64_t h_o2b[5] = {0, 0, 1, 2, 3};
        void* p_bp_bc[12] = {&p_grad, &z0,    &z0, &p_w, &ws0,   &ws1,
                             &p_idx,  &p_o2b, &l5, &d8,  &p_out, &padm1};
        /* Sorted embedding bwd buffers: d_a=out/gw, d_b=grad/gw_seg, d_c=seg_off/orig,
           d_d=pps/pso/part_off, d_e=d_num_seg/d_num_part, d_f=sorted_idx. */
        int64_t h_nu = 2, h_pps[2] = {1, 2}, h_pso[2] = {0, 1}, h_po[3] = {0, 2, 4};
        int64_t h_np_read = -1;
        uint64_t p_dnum_s = (uint64_t)d_e, p_dnum_p = (uint64_t)d_e + 64U;
        uint64_t p_pps = (uint64_t)d_d, p_pso = (uint64_t)d_d + 64U, p_po = (uint64_t)d_d + 128U;
        uint64_t p_null = 0, p_sorted = (uint64_t)d_f;
        int32_t m_mean = 1;
        int64_t sw1 = 8;
        void* p_m0[4] = {&p_pps, &p_idx, &p_dnum_s, &l5};
        void* p_np[4] = {&p_pps, &p_pso, &p_dnum_s, &p_dnum_p};
        void* p_m1[5] = {&p_po, &p_pps, &p_pso, &p_idx, &p_dnum_s};
        void* p_m2b[14] = {&p_idx,  &p_w,  &p_o2b, &p_null, &l5,     &d8,       &m_mean,
                           &p_o2b,  &p_null, &ws1,  &p_po,  &p_dnum_p, &p_grad, &sw1};
        void* p_m2[9] = {&p_idx, &p_w, &p_null, &l5, &d8, &p_po, &p_dnum_p, &p_grad, &sw1};
        void* p_m3[10] = {&p_sorted, &p_w,  &d8,       &p_idx, &p_dnum_s,
                          &p_grad,   &p_pso, &p_dnum_p, &padm1, &sw1};
        MF_TEST_REQUIRE(
            cuMemcpyHtoD_v2(d_e, h_o2b, sizeof(h_o2b)) == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_bp_bc, b122_mod,
                    "_ZN2at6native49_embedding_bag_per_sample_weights_backward_kernelIflEEvPKT_") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_bp_bc, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_bp_bc,
                               (void**)0) == CUDA_SUCCESS &&
                cuMemcpyHtoD_v2((CUdeviceptr)p_dnum_s, &h_nu, sizeof(h_nu)) == CUDA_SUCCESS &&
                cuMemcpyHtoD_v2((CUdeviceptr)p_pps, h_pps, sizeof(h_pps)) == CUDA_SUCCESS &&
                cuMemcpyHtoD_v2((CUdeviceptr)p_pso, h_pso, sizeof(h_pso)) == CUDA_SUCCESS &&
                cuMemcpyHtoD_v2((CUdeviceptr)p_po, h_po, sizeof(h_po)) == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_m0, b122_mod,
                    "_ZN2at6native59_GLOBAL__N__126_EmbeddingBackwardKernel_cu24krn_partials_per_segmentIlEEvPT_PKS3_PKll") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_m0, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_m0, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(16) &&
                ((entries[9].value >> 2U) & UINT64_C(3)) == UINT64_C(0) &&
                cuModuleGetFunction(
                    &fn_np, b122_mod,
                    "_ZN2at6native59_GLOBAL__N__126_EmbeddingBackwardKernel_cu31compute_num_of_partial_segmentsIlEEvPKT_S5_PKlPl") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_np, 1U, 1U, 1U, 1U, 1U, 1U, 0U, (CUstream)0, p_np, (void**)0) ==
                    CUDA_SUCCESS &&
                cuMemcpyDtoH_v2(&h_np_read, (CUdeviceptr)p_dnum_p, sizeof(h_np_read)) ==
                    CUDA_SUCCESS &&
                h_np_read == 3 &&
                cuModuleGetFunction(
                    &fn_m1, b122_mod,
                    "_ZN2at6native59_GLOBAL__N__126_EmbeddingBackwardKernel_cu26krn_partial_segment_offsetIlEEvPT_PKS3_S6_S6_PKl") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_m1, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_m1, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                ((entries[9].value >> 2U) & UINT64_C(3)) == UINT64_C(1) &&
                entries[12].value == UINT64_C(3) &&
                cuModuleGetFunction(
                    &fn_m2b, b122_mod,
                    "_ZN2at6native59_GLOBAL__N__126_EmbeddingBackwardKernel_cu24compute_grad_weight_bagsIflEEvPKT0_") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_m2b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_m2b,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                ((entries[9].value >> 2U) & UINT64_C(3)) == UINT64_C(2) &&
                (entries[9].value & (UINT64_C(1) << 10U)) != UINT64_C(0) &&
                cuModuleGetFunction(
                    &fn_m2, b122_mod,
                    "_ZN2at6native59_GLOBAL__N__126_EmbeddingBackwardKernel_cu19compute_grad_weightIflEEvPKT0_") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_m2, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_m2, (void**)0) ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_m3, b122_mod,
                    "_ZN2at6native59_GLOBAL__N__126_EmbeddingBackwardKernel_cu15sum_and_scatterIflEEvPKT0_") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_m3, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_m3, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                ((entries[9].value >> 2U) & UINT64_C(3)) == UINT64_C(3) &&
                (entries[9].value & (UINT64_C(1) << 10U)) != UINT64_C(0),
            523);
      }

      /* O(k) per-memory arg-cache release + O(1) host free/unregister + queue-lock query/sync. */
      {
        CUdeviceptr dm_a = (CUdeviceptr)0, dm_b = (CUdeviceptr)0;
        void* h_pin = (void*)0;
        uint32_t h_reg[16] = {0};
        uint32_t before_blocks = 0U, after_launch = 0U, after_free = 0U;
        uint32_t n32_c = 16U, dum0_c = 0U;
        void* arr_a[3];
        void* arr_b[3];
        void* p_ca[3] = {&n32_c, &dum0_c, arr_a};
        void* p_cb[3] = {&n32_c, &dum0_c, arr_b};
        CUfunction fn_add_c = (CUfunction)0;
        MF_TEST_REQUIRE(
            cuMemAlloc_v2(&dm_a, (size_t)256) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&dm_b, (size_t)256) == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_add_c, b122_mod,
                    "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_15CUDAFunctor_addIfEESt5arrayIPcLm3EEEEviT0_T1_") ==
                    CUDA_SUCCESS,
            524);
        arr_a[0] = (void*)(uintptr_t)dm_a;
        arr_a[1] = (void*)(uintptr_t)dm_a;
        arr_a[2] = (void*)(uintptr_t)dm_a;
        arr_b[0] = (void*)(uintptr_t)dm_b;
        arr_b[1] = (void*)(uintptr_t)dm_b;
        arr_b[2] = (void*)(uintptr_t)dm_b;
        before_blocks = mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARGUMENT_BLOCK);
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_add_c, 1U, 1U, 1U, 128U, 1U, 1U, 0U, st122, p_ca, (void**)0) ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_add_c, 1U, 1U, 1U, 128U, 1U, 1U, 0U, st122, p_cb, (void**)0) ==
                    CUDA_SUCCESS &&
                cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                cuStreamQuery(st122) == CUDA_SUCCESS,
            525);
        after_launch = mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARGUMENT_BLOCK);
        /* Freeing dm_a releases ONLY dm_a's arg-cache block via O(k) intrusive list;
           dm_b's cached block stays alive! */
        MF_TEST_REQUIRE(cuMemFree_v2(dm_a) == CUDA_SUCCESS, 526);
        after_free = mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARGUMENT_BLOCK);
        MF_TEST_REQUIRE(
            after_launch == before_blocks + UINT32_C(2) &&
                after_free == before_blocks + UINT32_C(1) &&
                cuMemFree_v2(dm_b) == CUDA_SUCCESS &&
                mf_test_active_kind_count(&fixture, MF_TEST_OBJECT_ARGUMENT_BLOCK) ==
                    before_blocks &&
                cuMemHostAlloc(&h_pin, (size_t)4096, UINT32_C(0)) == CUDA_SUCCESS &&
                cuMemFreeHost(h_pin) == CUDA_SUCCESS &&
                cuMemHostRegister(h_reg, sizeof(h_reg), UINT32_C(0)) == CUDA_SUCCESS &&
                cuMemHostUnregister(h_reg) == CUDA_SUCCESS,
            527);
      }
    }

    /* Batch 124: W3.2 + W3.3 driver tests (metaflux_cusolver_dense_f32 modes 0..4,
       general-gemm[_bias]-bf16-coopmat, general-fmha-bwd-coopmat-d64, unrolled LoadWithoutCast,
       cartesian_prod small cat + sentinel preservation, matrix_exp linear_combination,
       flash_bwd_dot_do_o direct daemon_launch, and closure found_off cache in route 29/37/38/39). */
    {
      /* 1. metaflux_cusolver_dense_f32: all 5 modes + invalid mode rejection. */
      CUfunction fn_cs = (CUfunction)0;
      uint64_t b0 = (uint64_t)d_a, b1 = (uint64_t)d_b, b2 = (uint64_t)d_c, b3 = (uint64_t)d_d;
      uint32_t cs_batch = 2U, cs_flags = 0U, cs_m = 8U, cs_n = 8U, cs_k = 0U, cs_ld = 8U;
      void* p_cs[10] = {&b0, &b1, &b2, &b3, &cs_batch, &cs_flags, &cs_m, &cs_n, &cs_k, &cs_ld};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_cs, mm_f32_m122, "metaflux_cusolver_dense_f32") == CUDA_SUCCESS &&
              /* Mode 0: potrf (LOWER, batch=2, 8x8) */
              cuLaunchKernel(fn_cs, 2U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_cs, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(10) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(128) &&
              entries[4].value == UINT64_C(2) && entries[5].value == UINT64_C(0) &&
              entries[6].value == UINT64_C(8) && entries[9].value == UINT64_C(8),
          528);
      /* Mode 1: orgqr (m=8, n=4, k=4, lda=8, stride_tau=4) */
      cs_batch = 1U; cs_flags = 1U; cs_m = 8U; cs_n = 4U; cs_k = 4U; cs_ld = 8U | (4U << 16U);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_cs, 1U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_cs, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(1) && entries[6].value == UINT64_C(8) &&
              entries[7].value == UINT64_C(4) && entries[8].value == UINT64_C(4),
          528);
      /* Mode 2: ormqr (RIGHT=8, OP_T=16 -> flags=26, m=4, n=8, k=4, lda=8, ldc=4) */
      cs_flags = 26U; cs_m = 4U; cs_n = 8U; cs_k = 4U; cs_ld = 8U | (4U << 16U);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_cs, 1U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_cs, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[5].value == UINT64_C(26) && entries[9].value == (UINT64_C(8) | (UINT64_C(4) << 16)),
          528);
      /* Mode 3: syevj (UPPER=8 | JOBZ_V=16 -> flags=27, batch=3, n=6, sweeps=40) */
      cs_batch = 3U; cs_flags = 27U; cs_m = 6U; cs_n = 6U; cs_k = 40U; cs_ld = 6U;
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_cs, 3U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_cs, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(3) && entries[5].value == UINT64_C(27) &&
              entries[8].value == UINT64_C(40) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(3),
          528);
      /* Mode 4: gesvdj (U=8 | V=32 | VT=64 -> flags=108, batch=2, m=8, n=4, k=8, ld_pack) */
      cs_batch = 2U; cs_flags = 108U; cs_m = 8U; cs_n = 4U; cs_k = 8U;
      cs_ld = 8U | (8U << 10U) | (4U << 20U);
      MF_TEST_REQUIRE(
          cuLaunchKernel(fn_cs, 2U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_cs, (void**)0) ==
                  CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              entries[4].value == UINT64_C(2) && entries[5].value == UINT64_C(108) &&
              entries[8].value == UINT64_C(8) && entries[9].value == (uint64_t)cs_ld,
          528);
      /* Invalid mode=5 rejected cleanly. */
      cs_flags = 5U;
      MF_TEST_REQUIRE(cuLaunchKernel(fn_cs, 2U, 1U, 1U, 32U, 1U, 1U, 0U, (CUstream)0, p_cs,
                                     (void**)0) == CUDA_ERROR_INVALID_VALUE,
                      528);

      /* 2. general-gemm-bf16-coopmat & general-gemm-bias-bf16-coopmat + K<16 legacy fallback. */
      CUfunction fn_bf_mm = (CUfunction)0, fn_bf_bias = (CUfunction)0;
      uint64_t gc = (uint64_t)d_stage, ga = (uint64_t)d_a, gb = (uint64_t)d_b,
               gbias = (uint64_t)d_c;
      /* Large BF16 1024x1024x64 (wg128=64 >= 48) -> general-gemm-bf16-coopmat, grid=16*8=128 */
      uint32_t d_bfc[11] = {1048576U, 0U, 0U, 1024U, 1024U, 64U, 1024U, 64U, 1024U,
                            0x3f800000U, 0U};
      void* p_bfc[14] = {&gc, &ga, &gb, &d_bfc[0], &d_bfc[1], &d_bfc[2], &d_bfc[3],
                         &d_bfc[4], &d_bfc[5], &d_bfc[6], &d_bfc[7], &d_bfc[8], &d_bfc[9],
                         &d_bfc[10]};
      /* Large BF16 1024x1024x8 (K=8 < 16) -> legacy general-gemm-bf16, grid=8*8=64 */
      uint32_t d_bfl[11] = {1048576U, 0U, 0U, 1024U, 1024U, 8U, 1024U, 8U, 1024U,
                            0x3f800000U, 0U};
      void* p_bfl[14] = {&gc, &ga, &gb, &d_bfl[0], &d_bfl[1], &d_bfl[2], &d_bfl[3],
                         &d_bfl[4], &d_bfl[5], &d_bfl[6], &d_bfl[7], &d_bfl[8], &d_bfl[9],
                         &d_bfl[10]};
      /* BF16 bias epilogue 256x256x64 -> general-gemm-bias-bf16-coopmat, grid=4*2=8 */
      uint32_t d_bfb[12] = {65536U, 0U, 0U, 256U, 256U, 64U, 256U, 64U, 256U,
                            0x3f800000U, 0U, 4U};
      void* p_bfb[16] = {&gc, &ga, &gb, &gbias, &d_bfb[0], &d_bfb[1], &d_bfb[2], &d_bfb[3],
                         &d_bfb[4], &d_bfb[5], &d_bfb[6], &d_bfb[7], &d_bfb[8], &d_bfb[9],
                         &d_bfb[10], &d_bfb[11]};
      MF_TEST_REQUIRE(
          cuModuleGetFunction(&fn_bf_mm, mm_bf16_m122, "metaflux_cublas_hgemm_bf16") ==
                  CUDA_SUCCESS &&
              cuModuleGetFunction(&fn_bf_bias, mm_bf16_m122,
                                  "metaflux_cublas_lt_matmul_bias_bf16") == CUDA_SUCCESS &&
              cuLaunchKernel(fn_bf_mm, 128U, 128U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, p_bfc,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(14) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(128) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(128) &&
              cuLaunchKernel(fn_bf_mm, 128U, 128U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, p_bfl,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(14) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(64) &&
              cuLaunchKernel(fn_bf_bias, 32U, 32U, 1U, 8U, 8U, 1U, 0U, (CUstream)0, p_bfb,
                             (void**)0) == CUDA_SUCCESS &&
              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
              hdr.entry_count == UINT32_C(16) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(8) &&
              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(128),
          529);

      /* 3. general-fmha-bwd-coopmat-d64 (pytorch_flash D=64) + flash_bwd_dot_do_o direct launch. */
      {
        CUfunction fn_fdot = (CUfunction)0, fn_fbwd = (CUfunction)0;
        uint8_t fp_buf[648];
        uint64_t p_o = (uint64_t)d_a, p_do = (uint64_t)d_b, p_del = (uint64_t)d_c;
        uint64_t p_q = (uint64_t)d_a, p_k = (uint64_t)d_b, p_v = (uint64_t)d_d;
        uint64_t p_dq = (uint64_t)d_e, p_dk = (uint64_t)d_f, p_dv = (uint64_t)d_stage;
        uint64_t p_lse = (uint64_t)d_c + UINT64_C(4096);
        int64_t sb = 4096, sm = 64, sh = 4096;
        int32_t b32 = 1, h32 = 1, sq32 = 64, sk32 = 64, d32 = 64, sqr32 = 64, wneg = -1;
        float sc = 0.125f, kp = 1.0f;
        void* p_fp[1] = {fp_buf};
        (void)memset(fp_buf, 0, sizeof(fp_buf));
        /* Q/K/V/O/LSE/dO/dQ/dK/dV/delta layout matching PyTorch 2.11+cu126 Flash_bwd_params */
        (void)memcpy(fp_buf + 0x000U, &p_q, 8U);
        (void)memcpy(fp_buf + 0x008U, &p_k, 8U);
        (void)memcpy(fp_buf + 0x010U, &p_v, 8U);
        (void)memcpy(fp_buf + 0x018U, &sb, 8U); (void)memcpy(fp_buf + 0x020U, &sb, 8U);
        (void)memcpy(fp_buf + 0x028U, &sb, 8U);
        (void)memcpy(fp_buf + 0x030U, &sm, 8U); (void)memcpy(fp_buf + 0x038U, &sm, 8U);
        (void)memcpy(fp_buf + 0x040U, &sm, 8U);
        (void)memcpy(fp_buf + 0x048U, &sh, 8U); (void)memcpy(fp_buf + 0x050U, &sh, 8U);
        (void)memcpy(fp_buf + 0x058U, &sh, 8U);
        (void)memcpy(fp_buf + 0x060U, &h32, 4U); (void)memcpy(fp_buf + 0x064U, &h32, 4U);
        (void)memcpy(fp_buf + 0x070U, &p_o, 8U);
        (void)memcpy(fp_buf + 0x080U, &sb, 8U); (void)memcpy(fp_buf + 0x088U, &sm, 8U);
        (void)memcpy(fp_buf + 0x090U, &sh, 8U);
        (void)memcpy(fp_buf + 0x0a0U, &p_lse, 8U);
        (void)memcpy(fp_buf + 0x0b0U, &b32, 4U);
        (void)memcpy(fp_buf + 0x0b4U, &sq32, 4U); (void)memcpy(fp_buf + 0x0b8U, &sk32, 4U);
        (void)memcpy(fp_buf + 0x0c0U, &d32, 4U); (void)memcpy(fp_buf + 0x0c4U, &sqr32, 4U);
        (void)memcpy(fp_buf + 0x0d8U, &sc, 4U);
        (void)memcpy(fp_buf + 0x174U, &kp, 4U);
        (void)memcpy(fp_buf + 0x184U, &wneg, 4U); (void)memcpy(fp_buf + 0x188U, &wneg, 4U);
        (void)memcpy(fp_buf + 0x1d8U, &p_do, 8U);
        (void)memcpy(fp_buf + 0x1e0U, &p_dq, 8U); (void)memcpy(fp_buf + 0x1e8U, &p_dk, 8U);
        (void)memcpy(fp_buf + 0x1f0U, &p_dv, 8U);
        (void)memcpy(fp_buf + 0x210U, &sb, 8U); (void)memcpy(fp_buf + 0x218U, &sm, 8U);
        (void)memcpy(fp_buf + 0x220U, &sh, 8U);
        (void)memcpy(fp_buf + 0x228U, &sb, 8U); (void)memcpy(fp_buf + 0x230U, &sb, 8U);
        (void)memcpy(fp_buf + 0x238U, &sb, 8U);
        (void)memcpy(fp_buf + 0x240U, &sm, 8U); (void)memcpy(fp_buf + 0x248U, &sm, 8U);
        (void)memcpy(fp_buf + 0x250U, &sm, 8U);
        (void)memcpy(fp_buf + 0x258U, &sh, 8U); (void)memcpy(fp_buf + 0x260U, &sh, 8U);
        (void)memcpy(fp_buf + 0x268U, &sh, 8U);
        (void)memcpy(fp_buf + 0x270U, &p_del, 8U);
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_fdot, b122_mod,
                "_ZN13pytorch_flash25flash_bwd_dot_do_o_kernelILi8EN7cutlass6half_tEEE"
                "vNS_16Flash_bwd_paramsE") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_fdot, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_fp,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(16) && entries[8].value == UINT64_C(64) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16) &&
                cuModuleGetFunction(
                    &fn_fbwd, b122_mod,
                    "_ZN13pytorch_flash42flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel"
                    "IN7cutlass6half_tELb0EEE"
                    "vNS_16Flash_bwd_paramsE") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_fbwd, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_fp,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(16) && entries[8].value == UINT64_C(1) &&
                (entries[9].value & UINT64_C(3)) == UINT64_C(2),
            530);
        /* Batch 125: dot_do_o & flash_bwd_dq_dk_dv overwrite_all_mask discard flags. */
        {
          CUdeviceptr ex_del = (CUdeviceptr)0, ex_del_pad = (CUdeviceptr)0;
          CUdeviceptr ex_dq = (CUdeviceptr)0, ex_dq_pad = (CUdeviceptr)0;
          CUdeviceptr ex_dk = (CUdeviceptr)0, ex_dv = (CUdeviceptr)0;
          uint64_t p_ex_del = 0, p_ex_del_pad = 0, p_ex_dq = 0, p_ex_dq_pad = 0;
          uint64_t p_ex_dk = 0, p_ex_dv = 0;
          int32_t sqr_pad = 128;
          int64_t bad_sm = 128;
          mf_argument_block_header_v1 ph0_hdr;
          mf_argument_entry_v1 ph0_entries[16];
          MF_TEST_REQUIRE(
              cuMemAlloc_v2(&ex_del, (size_t)256) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&ex_del_pad, (size_t)512) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&ex_dq, (size_t)8192) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&ex_dq_pad, (size_t)16384) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&ex_dk, (size_t)8192) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&ex_dv, (size_t)8192) == CUDA_SUCCESS,
              536);
          p_ex_del = (uint64_t)ex_del;
          p_ex_del_pad = (uint64_t)ex_del_pad;
          p_ex_dq = (uint64_t)ex_dq;
          p_ex_dq_pad = (uint64_t)ex_dq_pad;
          p_ex_dk = (uint64_t)ex_dk;
          p_ex_dv = (uint64_t)ex_dv;
          (void)memcpy(fp_buf + 0x1e0U, &p_ex_dq, 8U);
          (void)memcpy(fp_buf + 0x1e8U, &p_ex_dk, 8U);
          (void)memcpy(fp_buf + 0x1f0U, &p_ex_dv, 8U);
          (void)memcpy(fp_buf + 0x270U, &p_ex_del, 8U);
          /* Exact del_sh == M (64 == 64): dot_do_o sets DISCARD on del_ptr (bit 0). */
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_fdot, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_fp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
              537);
          /* Padded del_sh > M (128 > 64): dot_do_o must NOT set DISCARD on del_ptr. */
          (void)memcpy(fp_buf + 0x0c4U, &sqr_pad, 4U);
          (void)memcpy(fp_buf + 0x270U, &p_ex_del_pad, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_fdot, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_fp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0),
              538);
          /* flash_bwd_dq_dk_dv (contiguous, fuse_dkdv=1, D=64):
             phase 0 (dQ): bit 0 DISCARD, bit 7 NOT DISCARD;
             phase 1 (dK+dV): bit 0 DISCARD AND bit 7 DISCARD. */
          (void)memcpy(fp_buf + 0x0c4U, &sqr32, 4U);
          (void)memcpy(fp_buf + 0x270U, &p_ex_del, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_fbwd, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_fp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_prev_arg_block(&fixture, &ph0_hdr, ph0_entries) != 0 &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (ph0_entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                  (ph0_entries[7].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0) &&
                  (entries[7].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != UINT32_C(0),
              539);
          /* Non-contiguous dQ (gq_scatter != 0): must NOT set DISCARD on output buffers. */
          (void)memcpy(fp_buf + 0x1e0U, &p_ex_dq_pad, 8U);
          (void)memcpy(fp_buf + 0x240U, &bad_sm, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_fbwd, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_fp,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_prev_arg_block(&fixture, &ph0_hdr, ph0_entries) != 0 &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  (ph0_entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                  (ph0_entries[7].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                  (entries[0].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                  (entries[7].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) == UINT32_C(0) &&
                  cuMemFree_v2(ex_del) == CUDA_SUCCESS &&
                  cuMemFree_v2(ex_del_pad) == CUDA_SUCCESS &&
                  cuMemFree_v2(ex_dq) == CUDA_SUCCESS &&
                  cuMemFree_v2(ex_dq_pad) == CUDA_SUCCESS &&
                  cuMemFree_v2(ex_dk) == CUDA_SUCCESS && cuMemFree_v2(ex_dv) == CUDA_SUCCESS,
              540);
        }
      }
      /* Batch 125: metaflux_cufft_f32 driver dispatch & validation tests. */
      {
        CUfunction fn_fft = (CUfunction)0;
        uint64_t f0 = (uint64_t)d_a, f1 = (uint64_t)d_b, f2 = (uint64_t)d_a, f3 = (uint64_t)d_a;
        uint32_t f_batch = 4U, f_flags = 0U, f_n = 256U, f_mh = 0U, f_str = 1U, f_in = 1U;
        void* p_fft[10] = {&f0, &f1, &f2, &f3, &f_batch, &f_flags, &f_n, &f_mh, &f_str, &f_in};
        MF_TEST_REQUIRE(
            cuModuleGetFunction(&fn_fft, mm_f32_m122, "metaflux_cufft_f32") == CUDA_SUCCESS &&
                /* stage_mode=0 C2C out-of-place: write_mask=0x0D, output_read=0, grid_x=batch */
                cuLaunchKernel(fn_fft, 4U, 1U, 1U, 256U, 1U, 1U, 0U, (CUstream)0, p_fft,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(10) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(4) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(128) &&
                (entries[0].flags & MF_ARGUMENT_BUFFER_WRITE) != UINT32_C(0) &&
                (entries[0].flags & MF_ARGUMENT_BUFFER_READ) == UINT32_C(0) &&
                entries[1].flags == MF_ARGUMENT_BUFFER_READ,
            541);
        /* In-place C2C: output_read=1 */
        f1 = f0;
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_fft, 4U, 1U, 1U, 256U, 1U, 1U, 0U, (CUstream)0, p_fft, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                (entries[0].flags & (MF_ARGUMENT_BUFFER_READ | MF_ARGUMENT_BUFFER_WRITE)) ==
                    (MF_ARGUMENT_BUFFER_READ | MF_ARGUMENT_BUFFER_WRITE),
            542);
        /* R2C & C2R & 2D outer axis */
        f1 = (uint64_t)d_b;
        f_batch = 3U; f_flags = 1U; f_n = 512U; f_mh = 0U; f_str = 1U; f_in = 1U;
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_fft, 3U, 1U, 1U, 256U, 1U, 1U, 0U, (CUstream)0, p_fft, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(1) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(3),
            543);
        f_flags = 6U;
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_fft, 3U, 1U, 1U, 256U, 1U, 1U, 0U, (CUstream)0, p_fft, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(6),
            544);
        f_batch = 16U; f_flags = 0U; f_n = 8U; f_str = 8U; f_in = 8U;
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_fft, 16U, 1U, 1U, 256U, 1U, 1U, 0U, (CUstream)0, p_fft, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[8].value == UINT64_C(8) && entries[9].value == UINT64_C(8) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(16),
            545);
        /* stage_mode=1 Stockham C2C (batch=2, n=8192, mh=64 -> grid_x = (2*4096+255)/256 = 32) */
        f_batch = 2U; f_flags = 0x10U; f_n = 8192U; f_mh = 64U; f_str = 1U; f_in = 1U;
        MF_TEST_REQUIRE(
            cuLaunchKernel(fn_fft, 32U, 1U, 1U, 256U, 1U, 1U, 0U, (CUstream)0, p_fft, (void**)0) ==
                    CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == UINT64_C(0x10) && entries[6].value == UINT64_C(8192) &&
                entries[7].value == UINT64_C(64) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(32) &&
                hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(128),
            546);
        /* Invalid rejections: non-pow2, stage_mode=0 n>4096, stage_mode=1 R2C, non-pow2 mh, in>str */
        f_flags = 0U; f_n = 300U; f_mh = 0U;
        MF_TEST_REQUIRE(cuLaunchKernel(fn_fft, 1U, 1U, 1U, 256U, 1U, 1U, 0U, (CUstream)0, p_fft,
                                       (void**)0) == CUDA_ERROR_INVALID_VALUE,
                        547);
        f_flags = 0U; f_n = 8192U; f_mh = 0U;
        MF_TEST_REQUIRE(cuLaunchKernel(fn_fft, 1U, 1U, 1U, 256U, 1U, 1U, 0U, (CUstream)0, p_fft,
                                       (void**)0) == CUDA_ERROR_INVALID_VALUE,
                        548);
        f_flags = 0x11U; f_n = 8192U; f_mh = 1U;
        MF_TEST_REQUIRE(cuLaunchKernel(fn_fft, 1U, 1U, 1U, 256U, 1U, 1U, 0U, (CUstream)0, p_fft,
                                       (void**)0) == CUDA_ERROR_INVALID_VALUE,
                        549);
        f_flags = 0x10U; f_n = 8192U; f_mh = 3U;
        MF_TEST_REQUIRE(cuLaunchKernel(fn_fft, 1U, 1U, 1U, 256U, 1U, 1U, 0U, (CUstream)0, p_fft,
                                       (void**)0) == CUDA_ERROR_INVALID_VALUE,
                        550);
        f_flags = 0U; f_n = 8U; f_mh = 0U; f_str = 4U; f_in = 8U;
        MF_TEST_REQUIRE(cuLaunchKernel(fn_fft, 1U, 1U, 1U, 256U, 1U, 1U, 0U, (CUstream)0, p_fft,
                                       (void**)0) == CUDA_ERROR_INVALID_VALUE,
                        551);
      }

      /* 4. unrolled_elementwise_kernel + LoadWithoutCast + StoreWithoutCast (add, mul, bool mul). */
      {
        CUfunction fn_uadd = (CUfunction)0, fn_umul = (CUfunction)0, fn_ubool = (CUfunction)0;
        uint32_t un = 16U;
        float ualpha = 1.0f;
        uint8_t uempty = 0U;
        void* uarr[3] = {(void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b, (void*)(uintptr_t)d_c};
        void* p_ua[3] = {&un, &ualpha, uarr};
        void* p_um[3] = {&un, &uempty, uarr};
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_uadd, b122_mod,
                "_ZN2at6native27unrolled_elementwise_kernelINS0_15CUDAFunctor_addIfEE"
                "St5arrayIPcLm3EE23TrivialOffsetCalculatorILi2EjE23TrivialOffsetCalculatorILi1EjE"
                "NS0_6memory15LoadWithoutCastENS8_16StoreWithoutCastEEEv"
                "iT_T0_T1_T2_T3_T4_") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_uadd, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_ua,
                               (void**)0) == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_umul, b122_mod,
                    "_ZN2at6native27unrolled_elementwise_kernelINS0_13BinaryFunctorIfffNS0_"
                    "15binary_internal10MulFunctorIfEEEESt5arrayIPcLm3EE"
                    "23TrivialOffsetCalculatorILi2EjE23TrivialOffsetCalculatorILi1EjE"
                    "NS0_6memory15LoadWithoutCastENS9_16StoreWithoutCastEEEviT_T0_") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_umul, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_um,
                               (void**)0) == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_ubool, b122_mod,
                    "_ZN2at6native27unrolled_elementwise_kernelINS0_13BinaryFunctorIbbbNS0_"
                    "15binary_internal10MulFunctorIbEEEESt5arrayIPcLm3EE"
                    "23TrivialOffsetCalculatorILi2EjE23TrivialOffsetCalculatorILi1EjE"
                    "NS0_6memory15LoadWithoutCastENS9_16StoreWithoutCastEEEviT_T0_") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_ubool, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_um,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(16) && entries[4].value == UINT64_C(16),
            531);
      }

      /* 5. CatArrayBatchedCopy: small cartesian_prod i64 (total=12) passes, sentinel stays rejected. */
      {
        CUfunction fn_cat8 = (CUfunction)0, fn_cat4 = (CUfunction)0;
        /* Batch size 64 metadata layout: ptrs[64] (0..512), offsets[64] (512..768),
           dims[64] (768..1024), elems[64] (1024..1280), contig[64] (1280..1344) */
        uint8_t cat_meta[1344];
        uint64_t cat_out = (uint64_t)d_a;
        uint64_t sp0 = (uint64_t)d_b, sp1 = (uint64_t)d_c;
        uint32_t os_arr[4] = {6U, 2U, 1U, 1U};
        uint32_t cat_dim1 = 1U, cat_dim0 = 0U, cat_tr1 = 1U, cat_sc2 = 2U;
        uint32_t off0 = 0U, off1 = 1U, d1 = 1U, e6 = 6U;
        uint8_t c1 = 1U;
        void* p_cat1[6] = {&cat_out, cat_meta, os_arr, &cat_dim1, &cat_tr1, &cat_sc2};
        (void)memset(cat_meta, 0, sizeof(cat_meta));
        (void)memcpy(cat_meta + 0U, &sp0, 8U); (void)memcpy(cat_meta + 8U, &sp1, 8U);
        (void)memcpy(cat_meta + 512U, &off0, 4U); (void)memcpy(cat_meta + 516U, &off1, 4U);
        (void)memcpy(cat_meta + 768U, &d1, 4U); (void)memcpy(cat_meta + 772U, &d1, 4U);
        (void)memcpy(cat_meta + 1024U, &e6, 4U); (void)memcpy(cat_meta + 1028U, &e6, 4U);
        cat_meta[1280U] = c1; cat_meta[1281U] = c1;
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_cat8, b122_mod,
                "_ZN2at6native26CatArrayBatchedCopy_contigINS0_10OpaqueTypeILj8EEEjLi64ELi64EEE"
                "vPT_NS0_20CatArrInputTensorMetadataIS4_T0_Li64EEE") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_cat8, 1U, 2U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_cat1,
                               (void**)0) == CUDA_SUCCESS,
            532);
        /* Negative sentinel: f32 (eb=4), dim=0, outer=1, dims=(4,4) -> CUDA_ERROR_NOT_SUPPORTED. */
        uint32_t os_sent[4] = {8U, 1U, 1U, 1U};
        uint32_t off4 = 4U, d4 = 4U, e4 = 4U;
        void* p_sent[6] = {&cat_out, cat_meta, os_sent, &cat_dim0, &cat_tr1, &cat_sc2};
        (void)memcpy(cat_meta + 516U, &off4, 4U);
        (void)memcpy(cat_meta + 768U, &d4, 4U); (void)memcpy(cat_meta + 772U, &d4, 4U);
        (void)memcpy(cat_meta + 1024U, &e4, 4U); (void)memcpy(cat_meta + 1028U, &e4, 4U);
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_cat4, b122_mod,
                "_ZN2at6native26CatArrayBatchedCopy_contigINS0_10OpaqueTypeILj4EEEjLi64ELi64EEE"
                "vPT_NS0_20CatArrInputTensorMetadataIS4_T0_Li64EEE") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_cat4, 1U, 2U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_sent,
                               (void**)0) == CUDA_ERROR_NOT_SUPPORTED,
            532);
      }

      /* 6. matrix_exp _compute_linear_combination_internal_kernel<float> -> general-gemm-f32. */
      {
        CUfunction fn_lc = (CUfunction)0;
        uint8_t lc_cl[656];
        int32_t lc_tot = 128, lc_dims = 2, lc_k = 7, lc_in_st = 64, lc_c_st = 1;
        uint32_t sz0 = 64U, sz1 = 2U;
        uint32_t st0[3] = {4U, 4U, 0U};
        uint32_t st1[3] = {256U, 0U, 28U};
        uint64_t p_out = (uint64_t)d_a, p_in = (uint64_t)d_b, p_cf = (uint64_t)d_c;
        void* p_lc[2] = {&lc_tot, lc_cl};
        (void)memset(lc_cl, 0, sizeof(lc_cl));
        (void)memcpy(lc_cl + 0U, &lc_dims, 4U);
        (void)memcpy(lc_cl + 4U, &sz0, 4U);
        (void)memcpy(lc_cl + 16U, &sz1, 4U);
        (void)memcpy(lc_cl + 304U, st0, 12U);
        (void)memcpy(lc_cl + 316U, st1, 12U);
        (void)memcpy(lc_cl + 608U, &p_out, 8U);
        (void)memcpy(lc_cl + 616U, &p_in, 8U);
        (void)memcpy(lc_cl + 624U, &p_cf, 8U);
        (void)memcpy(lc_cl + 632U, &lc_k, 4U);
        (void)memcpy(lc_cl + 636U, &lc_in_st, 4U);
        (void)memcpy(lc_cl + 640U, &lc_c_st, 4U);
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_lc, b122_mod,
                "_ZN2at6native15elemwise_kernelILi128ELi8EZNS0_"
                "43_compute_linear_combination_internal_kernelIfEEvRNS_14TensorIteratorEiiiEUliE_EE"
                "viT1_") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_lc, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_lc,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                hdr.entry_count == UINT32_C(14) && entries[6].value == UINT64_C(64) &&
                entries[7].value == UINT64_C(2) && entries[8].value == UINT64_C(7) &&
                entries[12].value == UINT64_C(0x3f800000) && entries[13].value == UINT64_C(0),
            533);
        /* pow_tensor_tensor_kernel (f32 ** i64 -> f32) used by matrix_exp scaling-and-squaring */
        CUfunction fn_pw = (CUfunction)0;
        uint32_t pwn = 8U;
        uint8_t pw_empty = 0U;
        void* pw_arr[3] = {(void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b, (void*)(uintptr_t)d_c};
        uint8_t pw_src_st[2] = {UINT8_C(6), UINT8_C(4)};
        uint8_t pw_dst_st[1] = {UINT8_C(6)};
        void* p_pw[7] = {&pwn, &pw_empty, pw_arr, &pw_empty, &pw_empty, pw_src_st, pw_dst_st};
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_pw, b122_mod,
                "_ZN2at6native27unrolled_elementwise_kernelIZZZNS0_24pow_tensor_tensor_kernel"
                "ERNS_18TensorIteratorBaseEENKUlvE_clEvENKUlvE5_clEvEUlffE_St5arrayIPcLm3EELi4E"
                "23TrivialOffsetCalculatorILi2EjESB_ILi1EjENS0_6memory12LoadWithCastILi2EE"
                "ENSE_13StoreWithCastILi1EEEEEviT_T0_") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_pw, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_pw,
                               (void**)0) == CUDA_SUCCESS,
            533);
        /* int64 launch_clamp_scalar (EUllE_, Min=0 & MinMax=2) */
        CUfunction fn_cl64 = (CUfunction)0;
        uint8_t cl64_buf[24];
        uint32_t cl_m0 = 0U, cl_m2 = 2U;
        int64_t cl_lo = 0, cl_hi = 10;
        void* cl_arr[2] = {(void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b};
        void* p_cl64[3] = {&pwn, cl64_buf, cl_arr};
        (void)memset(cl64_buf, 0, sizeof(cl64_buf));
        (void)memcpy(cl64_buf + 0U, &cl_m0, 4U);
        (void)memcpy(cl64_buf + 8U, &cl_lo, 8U);
        (void)memcpy(cl64_buf + 16U, &cl_hi, 8U);
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_cl64, b122_mod,
                "_ZN2at6native29vectorized_elementwise_kernelILi2EZZZNS0_19launch_clamp_scalar"
                "ERNS_18TensorIteratorBaseEN3c106ScalarES4_NS0_6detail11ClampLimitsEENKUlvE_clEv"
                "ENKUlvE2_clEvEUllE_St5arrayIPcLm2EEEEviT0_T1_") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_cl64, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_cl64,
                               (void**)0) == CUDA_SUCCESS,
            533);
        (void)memcpy(cl64_buf + 0U, &cl_m2, 4U);
        MF_TEST_REQUIRE(cuLaunchKernel(fn_cl64, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_cl64,
                                       (void**)0) == CUDA_SUCCESS,
                        533);
        /* CUDAFunctorOnSelf_add<int64_t> with alpha=-1 (x - 1 -> addend = -1 = 0xFFFFFFFFFFFFFFFF) */
        CUfunction fn_sub64 = (CUfunction)0;
        int64_t sub64_fn[2] = {INT64_C(1), INT64_C(-1)};
        void* p_sub64[3] = {&pwn, sub64_fn, cl_arr};
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_sub64, b122_mod,
                "_ZN2at6native29vectorized_elementwise_kernelILi2ENS0_21CUDAFunctorOnSelf_addIlEE"
                "St5arrayIPcLm2EEEEviT0_T1_") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_sub64, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_sub64,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[2].value == UINT64_C(0xFFFFFFFF) &&
                entries[4].value == UINT64_C(0xFFFFFFFF),
            533);
      }

      /* 7. Closure found_off cache across mf_route_29, mf_route_37, mf_route_38, mf_route_39
         (cold probe populates closure_ptr_off, warm second launch reuses cached offset). */
      {
        CUfunction fn_r29 = (CUfunction)0, fn_r37 = (CUfunction)0;
        CUfunction fn_r38 = (CUfunction)0, fn_r39 = (CUfunction)0;
        uint8_t cl2[560], cl3[660], clm[660];
        uint32_t cnt = 16U;
        int32_t d1 = 1;
        uint32_t sz16 = 16U, st2[2] = {4U, 4U}, st3[3] = {4U, 4U, 4U}, st2_cmp[2] = {1U, 4U};
        uint64_t p0 = (uint64_t)d_a, p1 = (uint64_t)d_b, p2 = (uint64_t)d_c;
        float f_one = 1.0f;
        int32_t eq0 = 0;
        void* p_c2[2] = {&cnt, cl2};
        void* p_c3[2] = {&cnt, cl3};
        void* p_cm[2] = {&cnt, clm};
        /* Route 29 (scalar cmp at non-default offset 508U to verify cache picks up 508U!) */
        (void)memset(cl2, 0, sizeof(cl2));
        (void)memcpy(cl2 + 0U, &d1, 4U); (void)memcpy(cl2 + 4U, &sz16, 4U);
        (void)memcpy(cl2 + 304U, st2_cmp, 8U);
        (void)memcpy(cl2 + 508U, &p0, 8U); (void)memcpy(cl2 + 516U, &p1, 8U);
        (void)memcpy(cl2 + 524U, &eq0, 4U); (void)memcpy(cl2 + 528U, &f_one, 4U);
        /* Route 37 (BUnaryFunctor Mul at offset 508U) */
        /* Route 38 (bcast add at non-default offset 616U) */
        (void)memset(cl3, 0, sizeof(cl3));
        (void)memcpy(cl3 + 0U, &d1, 4U); (void)memcpy(cl3 + 4U, &sz16, 4U);
        (void)memcpy(cl3 + 304U, st3, 12U);
        (void)memcpy(cl3 + 616U, &p0, 8U); (void)memcpy(cl3 + 624U, &p1, 8U);
        (void)memcpy(cl3 + 632U, &p2, 8U); (void)memcpy(cl3 + 640U, &f_one, 4U);
        /* Route 39 (mixed bcast add at offset 616U: f32 dst, f32 a, bf16 b) */
        (void)memset(clm, 0, sizeof(clm));
        uint32_t stm[3] = {4U, 4U, 2U};
        (void)memcpy(clm + 0U, &d1, 4U); (void)memcpy(clm + 4U, &sz16, 4U);
        (void)memcpy(clm + 304U, stm, 12U);
        (void)memcpy(clm + 616U, &p0, 8U); (void)memcpy(clm + 624U, &p1, 8U);
        (void)memcpy(clm + 632U, &p2, 8U); (void)memcpy(clm + 640U, &f_one, 4U);
        clm[644U] = UINT8_C(6); clm[645U] = UINT8_C(6); clm[646U] = UINT8_C(15);
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_r29, b122_mod,
                "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocast"
                "INS0_13BUnaryFunctorIffNS0_16CompareEqFunctorIfEEEEEEvRNS_14TensorIteratorERKT_"
                "EUliE_EEviT1_") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_r29, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_c2,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_r29, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_c2,
                               (void**)0) == CUDA_SUCCESS,
            534);
        /* Adjust cl2 strides for Route 37 (4B dst, 4B src) */
        (void)memcpy(cl2 + 304U, st2, 8U);
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_r37, b122_mod,
                "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocast"
                "INS0_13BUnaryFunctorIfffNS0_15binary_internal10MulFunctorIfEEEEEEv"
                "RNS_14TensorIteratorERKT_EUliE_EEviT1_") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_r37, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_c2,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_r37, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_c2,
                               (void**)0) == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_r38, b122_mod,
                    "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocast"
                    "INS0_15CUDAFunctor_addIfEEEEvRNS_14TensorIteratorERKT_EUliE_EEviT1_") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_r38, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_c3,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_r38, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_c3,
                               (void**)0) == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_r39, b122_mod,
                    "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_15gpu_kernel_impl"
                    "INS0_15CUDAFunctor_addIfEEEEvRNS_14TensorIteratorERKT_EUliE_EEviT1_") ==
                    CUDA_SUCCESS &&
                cuLaunchKernel(fn_r39, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_cm,
                               (void**)0) == CUDA_SUCCESS &&
                cuLaunchKernel(fn_r39, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_cm,
                               (void**)0) == CUDA_SUCCESS,
            535);
      }

      /* 8. Batch 124 linalg integration routes: numeric->bool cast (mf_route_31),
         col-major tril/triu + padded-src precopy (mf_route_67), f64 BinaryFunctorIddd
         mul & maximum (mf_route_39), reordered zero_dim=0 scatter_ (mf_route_97),
         and unpack_pivots_cuda_kernel (mf_route_172, write_mask=0x0F). */
      {
        /* (a) mf_route_31: i32 -> bool (info != 0) via general-mask-cond-u8 mode 6 */
        CUfunction fn_i2b = (CUfunction)0;
        uint32_t cnt1 = 1U, z0 = 0U;
        void* i2b_arr[2] = {(void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b};
        uint8_t st_i32 = UINT8_C(3);
        void* p_i2b[6] = {&cnt1, &z0, i2b_arr, &z0, &z0, &st_i32};
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_i2b, b122_mod,
                "_ZN2at6native27unrolled_elementwise_kernelIZNS0_23direct_copy_kernel_cudaEUlbE_"
                "12LoadWithCastILi1EE16StoreWithoutCastEEviT0_") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_i2b, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_i2b,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value ==
                    (UINT64_C(6) | (UINT64_C(3) << 4U) | (UINT64_C(1) << 8U) |
                     (UINT64_C(1) << 12U)),
            536);

        /* (b) mf_route_67: col-major tril (Lb0E ... Lb1E -> phys_upper=1) & padded-src triu */
        CUfunction fn_tril_cm = (CUfunction)0, fn_triu_pad = (CUfunction)0;
        uint8_t dti[216], sti[216];
        int32_t d2 = 2, r8 = 8, c8 = 8, r1 = 1, c_st8 = 8, c_st12 = 12;
        int64_t k0 = 0, tot64 = 64;
        uint64_t pd = (uint64_t)d_a, ps = (uint64_t)d_b;
        void* p_tt[4] = {dti, sti, &k0, &tot64};
        (void)memset(dti, 0, sizeof(dti)); (void)memset(sti, 0, sizeof(sti));
        (void)memcpy(dti, &pd, 8U); (void)memcpy(sti, &ps, 8U);
        (void)memcpy(dti + 8U, &r8, 4U); (void)memcpy(dti + 12U, &c8, 4U);
        (void)memcpy(sti + 8U, &r8, 4U); (void)memcpy(sti + 12U, &c8, 4U);
        (void)memcpy(dti + 108U, &r1, 4U); (void)memcpy(dti + 112U, &c_st8, 4U);
        (void)memcpy(sti + 108U, &r1, 4U); (void)memcpy(sti + 112U, &c_st8, 4U);
        (void)memcpy(dti + 208U, &d2, 4U); (void)memcpy(sti + 208U, &d2, 4U);
        MF_TEST_REQUIRE(
            cuModuleGetFunction(
                &fn_tril_cm, b122_mod,
                "_ZN2at6native16triu_tril_kernelIfiLb0ELi2ELb1EEEvNS_4cuda6detail10TensorInfoIT_"
                "T0_EENS4_IKS5_S6_EEllS6_") == CUDA_SUCCESS &&
                cuLaunchKernel(fn_tril_cm, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_tt,
                               (void**)0) == CUDA_SUCCESS &&
                mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                entries[5].value == (UINT64_C(1) | (UINT64_C(4) << 4U) | (UINT64_C(1) << 8U)),
            537);
        /* Padded col-major src (src_cst=12 > rows=8) triu (Lb1E -> phys_upper=0) = 2 subphases */
        (void)memcpy(sti + 112U, &c_st12, 4U);
        {
          uint32_t before_tt =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          MF_TEST_REQUIRE(
              cuModuleGetFunction(
                  &fn_triu_pad, b122_mod,
                  "_ZN2at6native16triu_tril_kernelIfiLb1ELi2ELb0EEEvNS_4cuda6detail10TensorInfoIT_"
                  "T0_EENS4_IKS5_S6_EEllS6_") == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_triu_pad, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_tt,
                                 (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                          before_tt ==
                      UINT32_C(2) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(1) | (UINT64_C(4) << 4U)),
              538);
        }

        /* (c) mf_route_39: BinaryFunctorIddd MulFunctorId (f64 = f64 * f32) + f64 maximum */
        {
          CUfunction fn_mul64 = (CUfunction)0, fn_max64 = (CUfunction)0;
          uint32_t n4 = 4U, z = 0U;
          void* arr3[3] = {(void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b, (void*)(uintptr_t)d_c};
          uint8_t src_st[2] = {UINT8_C(7), UINT8_C(6)};
          uint8_t dst_st[1] = {UINT8_C(7)};
          void* p_m64[7] = {&n4, &z, arr3, &z, &z, src_st, dst_st};
          void* p_x64[3] = {&n4, &z, arr3};
          uint32_t before_64 =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          MF_TEST_REQUIRE(
              cuModuleGetFunction(
                  &fn_mul64, b122_mod,
                  "_ZN2at6native27unrolled_elementwise_kernelINS0_13BinaryFunctorIdddNS0_"
                  "15binary_internal10MulFunctorIdEEEESt5arrayIPcLm3EELi4E23TrivialOffsetCalculator"
                  "ILi2EjESA_ILi1EjENS0_6memory12LoadWithCastILi2EEENSD_13StoreWithCastILi1EEEEE"
                  "viT_T0_T2_T3_T4_T5_") == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mul64, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_m64,
                                 (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                          before_64 ==
                      UINT32_C(3),
              539);
          uint32_t n8 = 8U;
          void* p_x64_8[3] = {&n8, &z, arr3};
          before_64 = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          MF_TEST_REQUIRE(
              cuModuleGetFunction(
                  &fn_max64, b122_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi2ENS0_13BinaryFunctorIdddZZZNS0_"
                  "19maximum_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE0_clEvENKUlvE_clEvEUlddE_"
                  "EESt5arrayIPcLm3EEEEviT0_T1_") == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_max64, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_x64_8,
                                 (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                          before_64 ==
                      UINT32_C(4),
              540);
          (void)p_x64;
        }

        /* (c2) mf_route_29: mixed f32 > f64 CompareFunctorId broadcast -> bool (pinv/matrix_rank) */
        {
          CUfunction fn_cmp64 = (CUfunction)0;
          uint32_t cmp_n = 6U;
          int32_t d1 = 1, op_gt = 1;
          uint32_t s6 = 6U;
          uint32_t st3[3] = {1U, 4U, 0U}; /* dst bool=1B, a f32=4B, b f64 scalar broadcast=0B */
          uint8_t cd_cl[660];
          uint64_t pt3[3] = {(uint64_t)d_a, (uint64_t)d_b, (uint64_t)d_c};
          void* p_cd[2] = {&cmp_n, cd_cl};
          uint32_t before_cd =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          (void)memset(cd_cl, 0, sizeof(cd_cl));
          (void)memcpy(cd_cl + 0U, &d1, 4U);
          (void)memcpy(cd_cl + 4U, &s6, 4U);
          (void)memcpy(cd_cl + 304U, st3, 12U);
          (void)memcpy(cd_cl + 608U, pt3, 24U);
          (void)memcpy(cd_cl + 632U, &op_gt, 4U);
          cd_cl[636U] = UINT8_C(11); cd_cl[637U] = UINT8_C(6); cd_cl[638U] = UINT8_C(7);
          MF_TEST_REQUIRE(
              cuModuleGetFunction(
                  &fn_cmp64, b122_mod,
                  "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_15gpu_kernel_implINS0_"
                  "50_GLOBAL__N__e50ef81d_17_CompareKernels_cu_8f1b29aa14CompareFunctorIdEEEEv"
                  "RNS_18TensorIteratorBaseERKT_EUliE_EEviT1_") == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_cmp64, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_cd,
                                 (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                          before_cd ==
                      UINT32_C(2) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(6) | (UINT64_C(4) << 8U)),
              543);
        }

        /* (c3) mf_route_13: FillFunctorIdE (8-byte float64 fill writes full 64-bit lo/hi) */
        {
          CUfunction fn_fd64 = (CUfunction)0;
          uint32_t fn1 = 2U;
          double fval = 0.5; /* 0x3FE0000000000000 -> lo=0, hi=0x3FE00000 */
          void* farr[1] = {(void*)(uintptr_t)d_a};
          void* p_fd[3] = {&fn1, &fval, farr};
          MF_TEST_REQUIRE(
              cuModuleGetFunction(
                  &fn_fd64, b122_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi2ENS0_11FillFunctorIdEE"
                  "St5arrayIPcLm1EEEEviT0_T1_") == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_fd64, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_fd,
                                 (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[13].value == UINT64_C(0) &&
                  entries[14].value == UINT64_C(0x3fe00000),
              544);
        }

        /* (d) mf_route_97: reordered zero_dim=0 col-major scatter_ (inv_32 pattern) */
        {
          CUfunction fn_sc_cm = (CUfunction)0;
          int32_t sc_n = 1024;
          uint8_t sg_cl[672];
          uint32_t d2_u = 2U, s32 = 32U;
          uint32_t st0[3] = {0U, 4U, 8U};
          uint32_t st1[3] = {4U, 128U, 0U};
          uint64_t p_idx = (uint64_t)d_c, p_dst = (uint64_t)d_a, p_src = (uint64_t)d_b;
          int64_t isz = 32, ist = 32, snu = 1024;
          void* p_sg[2] = {&sc_n, sg_cl};
          uint32_t before_sg =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          (void)memset(sg_cl, 0, sizeof(sg_cl));
          (void)memcpy(sg_cl + 0U, &d2_u, 4U);
          (void)memcpy(sg_cl + 4U, &s32, 4U); (void)memcpy(sg_cl + 16U, &s32, 4U);
          (void)memcpy(sg_cl + 304U, st0, 12U); (void)memcpy(sg_cl + 316U, st1, 12U);
          (void)memcpy(sg_cl + 608U, &p_idx, 8U); (void)memcpy(sg_cl + 616U, &isz, 8U);
          (void)memcpy(sg_cl + 632U, &p_dst, 8U); (void)memcpy(sg_cl + 640U, &ist, 8U);
          (void)memcpy(sg_cl + 648U, &snu, 8U); (void)memcpy(sg_cl + 656U, &p_src, 8U);
          MF_TEST_REQUIRE(
              cuModuleGetFunction(
                  &fn_sc_cm, b122_mod,
                  "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8EZNS0_"
                  "36_cuda_scatter_gather_internal_kernelILb1ENS0_10OpaqueTypeILi4EEElEclINS0_"
                  "12TensorAssignEEEvRNS_14TensorIteratorElllRKT_EUliE_EEviT1_") == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_sc_cm, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_sg,
                                 (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize((CUstream)0) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) -
                          before_sg ==
                      UINT32_C(2) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(0) | (UINT64_C(3) << 2U) | (UINT64_C(1) << 7U)),
              541);
        }

        /* (e) mf_route_172: unpack_pivots_cuda_kernel -> cublas-getrf-getrs-f32 mode 6 (wmask 0x0F, i64 perm) */
        {
          CUfunction fn_up = (CUfunction)0;
          int32_t up_b = 2, up_d = 1;
          uint32_t up_sz = 2U;
          uint32_t up_st[2] = {64U, 20U}; /* perm stride 8*8B=64B (i64), piv stride 5*4B=20B (i32) */
          uint8_t up_cl[536];
          uint64_t up_perm = (uint64_t)d_a, up_piv = (uint64_t)d_b;
          int64_t up_k = 5;
          void* p_up[2] = {&up_b, up_cl};
          (void)memset(up_cl, 0, sizeof(up_cl));
          (void)memcpy(up_cl + 0U, &up_d, 4U);
          (void)memcpy(up_cl + 4U, &up_sz, 4U);
          (void)memcpy(up_cl + 304U, up_st, 8U);
          (void)memcpy(up_cl + 504U, &up_perm, 8U);
          (void)memcpy(up_cl + 512U, &up_piv, 8U);
          (void)memcpy(up_cl + 520U, &up_k, 8U);
          MF_TEST_REQUIRE(
              cuModuleGetFunction(
                  &fn_up, b122_mod,
                  "_ZN2at6native15elemwise_kernelILi128ELi4EZNS0_25unpack_pivots_cuda_kernel"
                  "ERNS_14TensorIteratorElEUliE_EEviT1_") == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_up, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_up,
                                 (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(10) && entries[4].value == UINT64_C(2) &&
                  entries[5].value == UINT64_C(6) && entries[6].value == UINT64_C(8) &&
                  entries[7].value == UINT64_C(5) && entries[8].value == UINT64_C(8) &&
                  entries[9].value == UINT64_C(5),
              542);
        }

        /* (f) mf_route_20: complex64 * real scalar (ifft/irfft 1/N; alignas(8) -> re=+8, im=+12) */
        {
          CUfunction fn_c64m = (CUfunction)0;
          uint32_t c64_n = 8U;
          uint8_t c64_fn[16];
          float sc_re = 0.125f, sc_im0 = 0.0f, sc_im1 = 0.5f;
          uint32_t sc_re_bits = UINT32_C(0);
          void* c64_arr[2] = {(void*)(uintptr_t)d_a, (void*)(uintptr_t)d_b};
          void* p_c64[3] = {&c64_n, c64_fn, c64_arr};
          (void)memset(c64_fn, 0, sizeof(c64_fn));
          (void)memcpy(c64_fn + 8U, &sc_re, sizeof(sc_re));
          (void)memcpy(c64_fn + 12U, &sc_im0, sizeof(sc_im0));
          (void)memcpy(&sc_re_bits, &sc_re, sizeof(sc_re_bits));
          MF_TEST_REQUIRE(
              cuModuleGetFunction(
                  &fn_c64m, b122_mod,
                  "_ZN2at6native29vectorized_elementwise_kernelILi2ENS0_13AUnaryFunctorIN3c107complex"
                  "IfEES5_S5_NS0_15binary_internal10MulFunctorIS5_EEEESt5arrayIPcLm2EEEEviT0_T1_") ==
                      CUDA_SUCCESS &&
                  cuLaunchKernel(fn_c64m, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_c64,
                                 (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(4) && entries[2].value == (uint64_t)sc_re_bits &&
                  entries[3].value == UINT64_C(16),
              552);
          (void)memcpy(c64_fn + 12U, &sc_im1, sizeof(sc_im1));
          MF_TEST_REQUIRE(cuLaunchKernel(fn_c64m, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0, p_c64,
                                         (void**)0) == CUDA_ERROR_NOT_SUPPORTED,
                          553);
        }

        /* (g) Batch 126: BSHD pow2 H*D>=512 M>=1024 FMHA bwd forces BHSD materialize/scatter
           to avoid RDNA3 L1/L2 cache-set thrash. */
        {
          CUfunction fn_fbwd2 = (CUfunction)0;
          CUdeviceptr bq = (CUdeviceptr)0, bk = (CUdeviceptr)0, bv = (CUdeviceptr)0;
          CUdeviceptr bdo = (CUdeviceptr)0, bdq = (CUdeviceptr)0, bdk = (CUdeviceptr)0;
          CUdeviceptr bdv = (CUdeviceptr)0, blse = (CUdeviceptr)0, bdel = (CUdeviceptr)0;
          const size_t tsz = (size_t)(1U * 8U * 1024U * 64U * 2U);
          const size_t msz = (size_t)(1U * 8U * 1024U * 4U);
          uint8_t fp2[648];
          uint64_t pq = 0, pk = 0, pv = 0, pdo = 0, pdq = 0, pdk = 0, pdv = 0, plse = 0, pdel = 0;
          int64_t sb = 524288, sm = 512, sh = 64;
          int32_t b32 = 1, h32 = 8, sq32 = 1024, sk32 = 1024, d32 = 64, sqr32 = 1024, wneg = -1;
          float sc = 0.125f, kp = 1.0f;
          void* p_fp2[1] = {fp2};
          mf_argument_block_header_v1 b_hdr;
          mf_argument_entry_v1 b_ent[16];
          MF_TEST_REQUIRE(
              cuMemAlloc_v2(&bq, tsz) == CUDA_SUCCESS && cuMemAlloc_v2(&bk, tsz) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&bv, tsz) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&bdo, tsz) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&bdq, tsz) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&bdk, tsz) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&bdv, tsz) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&blse, msz) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&bdel, msz) == CUDA_SUCCESS &&
                  cuModuleGetFunction(
                      &fn_fbwd2, b122_mod,
                      "_ZN13pytorch_flash42flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel"
                      "IN7cutlass6half_tELb0EEE"
                      "vNS_16Flash_bwd_paramsE") == CUDA_SUCCESS,
              554);
          pq = (uint64_t)bq; pk = (uint64_t)bk; pv = (uint64_t)bv;
          pdo = (uint64_t)bdo; pdq = (uint64_t)bdq; pdk = (uint64_t)bdk; pdv = (uint64_t)bdv;
          plse = (uint64_t)blse; pdel = (uint64_t)bdel;
          (void)memset(fp2, 0, sizeof(fp2));
          (void)memcpy(fp2 + 0x000U, &pq, 8U); (void)memcpy(fp2 + 0x008U, &pk, 8U);
          (void)memcpy(fp2 + 0x010U, &pv, 8U);
          (void)memcpy(fp2 + 0x018U, &sb, 8U); (void)memcpy(fp2 + 0x020U, &sb, 8U);
          (void)memcpy(fp2 + 0x028U, &sb, 8U);
          (void)memcpy(fp2 + 0x030U, &sm, 8U); (void)memcpy(fp2 + 0x038U, &sm, 8U);
          (void)memcpy(fp2 + 0x040U, &sm, 8U);
          (void)memcpy(fp2 + 0x048U, &sh, 8U); (void)memcpy(fp2 + 0x050U, &sh, 8U);
          (void)memcpy(fp2 + 0x058U, &sh, 8U);
          (void)memcpy(fp2 + 0x060U, &h32, 4U); (void)memcpy(fp2 + 0x064U, &h32, 4U);
          (void)memcpy(fp2 + 0x0a0U, &plse, 8U);
          (void)memcpy(fp2 + 0x0b0U, &b32, 4U);
          (void)memcpy(fp2 + 0x0b4U, &sq32, 4U); (void)memcpy(fp2 + 0x0b8U, &sk32, 4U);
          (void)memcpy(fp2 + 0x0c0U, &d32, 4U); (void)memcpy(fp2 + 0x0c4U, &sqr32, 4U);
          (void)memcpy(fp2 + 0x0d8U, &sc, 4U);
          (void)memcpy(fp2 + 0x174U, &kp, 4U);
          (void)memcpy(fp2 + 0x184U, &wneg, 4U); (void)memcpy(fp2 + 0x188U, &wneg, 4U);
          (void)memcpy(fp2 + 0x1d8U, &pdo, 8U);
          (void)memcpy(fp2 + 0x1e0U, &pdq, 8U); (void)memcpy(fp2 + 0x1e8U, &pdk, 8U);
          (void)memcpy(fp2 + 0x1f0U, &pdv, 8U);
          (void)memcpy(fp2 + 0x210U, &sb, 8U); (void)memcpy(fp2 + 0x218U, &sm, 8U);
          (void)memcpy(fp2 + 0x220U, &sh, 8U);
          (void)memcpy(fp2 + 0x228U, &sb, 8U); (void)memcpy(fp2 + 0x230U, &sb, 8U);
          (void)memcpy(fp2 + 0x238U, &sb, 8U);
          (void)memcpy(fp2 + 0x240U, &sm, 8U); (void)memcpy(fp2 + 0x248U, &sm, 8U);
          (void)memcpy(fp2 + 0x250U, &sm, 8U);
          (void)memcpy(fp2 + 0x258U, &sh, 8U); (void)memcpy(fp2 + 0x260U, &sh, 8U);
          (void)memcpy(fp2 + 0x268U, &sh, 8U);
          (void)memcpy(fp2 + 0x270U, &pdel, 8U);
          MF_TEST_REQUIRE(cuLaunchKernel(fn_fbwd2, 1U, 1U, 1U, 128U, 1U, 1U, 0U, (CUstream)0,
                                         p_fp2, (void**)0) == CUDA_SUCCESS &&
                              mf_test_copy_latest_arg_block(&fixture, &b_hdr, b_ent) != 0 &&
                              b_hdr.entry_count == UINT32_C(16) &&
                              /* Latest subphase is dv scatter (dst=bdv BSHD, src=BHSD),
                                 packed 2x u16 -> u32 (strides halved). */
                              b_ent[0].object_id != UINT64_C(0) &&
                              b_ent[9].value == UINT64_C(32) &&
                              b_ent[10].value == UINT64_C(256) &&
                              b_ent[13].value == UINT64_C(32768) &&
                              b_ent[14].value == UINT64_C(32) &&
                              cuMemFree_v2(bq) == CUDA_SUCCESS &&
                              cuMemFree_v2(bk) == CUDA_SUCCESS &&
                              cuMemFree_v2(bv) == CUDA_SUCCESS &&
                              cuMemFree_v2(bdo) == CUDA_SUCCESS &&
                              cuMemFree_v2(bdq) == CUDA_SUCCESS &&
                              cuMemFree_v2(bdk) == CUDA_SUCCESS &&
                              cuMemFree_v2(bdv) == CUDA_SUCCESS &&
                              cuMemFree_v2(blse) == CUDA_SUCCESS &&
                              cuMemFree_v2(bdel) == CUDA_SUCCESS,
                          554);
        }

        /* (h) Batch 126: region copy_cache capacity 256 reuse + bounded LRU eviction +
           zero leaked argument blocks across cuMemFree_v2. */
        {
          CUdeviceptr cc_src = (CUdeviceptr)0, cc_dst = (CUdeviceptr)0;
          const uint32_t reg_before =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed);
          const uint32_t rel_before =
              atomic_load_explicit(&fixture.argument_release_calls, memory_order_relaxed);
          uint32_t reg_after_fill = UINT32_C(0), rel_after_evict = UINT32_C(0);
          uint32_t reg_after_repeat = UINT32_C(0);
          MF_TEST_REQUIRE(cuMemAlloc_v2(&cc_src, (size_t)65536) == CUDA_SUCCESS &&
                              cuMemAlloc_v2(&cc_dst, (size_t)65536) == CUDA_SUCCESS,
                          555);
          for (uint32_t oi = UINT32_C(1); oi <= UINT32_C(256); ++oi) {
            MF_TEST_REQUIRE(cuMemcpyDtoDAsync_v2(cc_dst + (uint64_t)oi * UINT64_C(64),
                                                 cc_src + (uint64_t)oi * UINT64_C(64),
                                                 (size_t)64, st122) == CUDA_SUCCESS,
                            555);
          }
          MF_TEST_REQUIRE(cuStreamSynchronize(st122) == CUDA_SUCCESS, 555);
          reg_after_fill =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed);
          /* Repeating all 256 distinct offsets hits copy_cache with 0 new registrations. */
          for (uint32_t oi = UINT32_C(1); oi <= UINT32_C(256); ++oi) {
            MF_TEST_REQUIRE(cuMemcpyDtoDAsync_v2(cc_dst + (uint64_t)oi * UINT64_C(64),
                                                 cc_src + (uint64_t)oi * UINT64_C(64),
                                                 (size_t)64, st122) == CUDA_SUCCESS,
                            555);
          }
          MF_TEST_REQUIRE(cuStreamSynchronize(st122) == CUDA_SUCCESS, 555);
          reg_after_repeat =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_relaxed);
          MF_TEST_REQUIRE(reg_after_fill == reg_before + UINT32_C(256) &&
                              reg_after_repeat == reg_after_fill,
                          555);
          /* 24 more offsets must evict 24 LRU entries cleanly (no uncached churn leak). */
          for (uint32_t oi = UINT32_C(257); oi <= UINT32_C(280); ++oi) {
            MF_TEST_REQUIRE(cuMemcpyDtoDAsync_v2(cc_dst + (uint64_t)oi * UINT64_C(64),
                                                 cc_src + (uint64_t)oi * UINT64_C(64),
                                                 (size_t)64, st122) == CUDA_SUCCESS,
                            555);
          }
          MF_TEST_REQUIRE(cuStreamSynchronize(st122) == CUDA_SUCCESS, 555);
          rel_after_evict =
              atomic_load_explicit(&fixture.argument_release_calls, memory_order_relaxed);
          MF_TEST_REQUIRE(rel_after_evict >= rel_before + UINT32_C(24) &&
                              cuMemFree_v2(cc_src) == CUDA_SUCCESS &&
                              cuMemFree_v2(cc_dst) == CUDA_SUCCESS &&
                              atomic_load_explicit(&fixture.argument_register_calls,
                                                   memory_order_relaxed) -
                                      reg_before ==
                                  atomic_load_explicit(&fixture.argument_release_calls,
                                                       memory_order_relaxed) -
                                      rel_before,
                          555);
        }

        /* (i) Batch 127: >= 1 MiB AVX2 non-temporal staged async H2D/memset (unaligned src &
           tail bytes) and direct_host_copy sync H2D byte-exact roundtrip. */
        {
          const size_t nt_bytes = (size_t)1048576U + (size_t)37U;
          const size_t alloc_bytes = nt_bytes + (size_t)64U;
          CUdeviceptr d_nt = (CUdeviceptr)0;
          uint8_t* h_in = (uint8_t*)malloc(nt_bytes + (size_t)16U);
          uint8_t* h_out = (uint8_t*)calloc(1U, nt_bytes);
          size_t bi = (size_t)0;
          int ok_copy = 1;
          int ok_fill = 1;
          MF_TEST_REQUIRE(h_in != (uint8_t*)0 && h_out != (uint8_t*)0 &&
                              cuMemAlloc_v2(&d_nt, alloc_bytes) == CUDA_SUCCESS,
                          556);
          for (bi = (size_t)0; bi < nt_bytes; ++bi) {
            h_in[bi + (size_t)3U] = (uint8_t)((bi * (size_t)37U + (size_t)11U) & (size_t)0xFFU);
          }
          MF_TEST_REQUIRE(cuMemcpyHtoDAsync_v2(d_nt, h_in + (size_t)3U, nt_bytes, st122) ==
                                  CUDA_SUCCESS &&
                              cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                              cuMemcpyDtoH_v2(h_out, d_nt, nt_bytes) == CUDA_SUCCESS,
                          556);
          for (bi = (size_t)0; bi < nt_bytes; ++bi) {
            if (h_out[bi] != h_in[bi + (size_t)3U]) {
              ok_copy = 0;
              break;
            }
          }
          (void)memset(h_out, 0, nt_bytes);
          MF_TEST_REQUIRE(ok_copy != 0 &&
                              cuMemcpyHtoD_v2(d_nt, h_in + (size_t)3U, nt_bytes) == CUDA_SUCCESS &&
                              cuMemcpyDtoH_v2(h_out, d_nt, nt_bytes) == CUDA_SUCCESS,
                          556);
          for (bi = (size_t)0; bi < nt_bytes; ++bi) {
            if (h_out[bi] != h_in[bi + (size_t)3U]) {
              ok_copy = 0;
              break;
            }
          }
          (void)memset(h_out, 0, nt_bytes);
          MF_TEST_REQUIRE(ok_copy != 0 &&
                              cuMemsetD8Async(d_nt + (CUdeviceptr)7U, 0xA7U, nt_bytes - (size_t)19U,
                                              st122) == CUDA_SUCCESS &&
                              cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                              cuMemcpyDtoH_v2(h_out, d_nt + (CUdeviceptr)7U,
                                              nt_bytes - (size_t)19U) == CUDA_SUCCESS,
                          556);
          for (bi = (size_t)0; bi < nt_bytes - (size_t)19U; ++bi) {
            if (h_out[bi] != (uint8_t)0xA7U) {
              ok_fill = 0;
              break;
            }
          }
          MF_TEST_REQUIRE(ok_fill != 0 && cuMemFree_v2(d_nt) == CUDA_SUCCESS, 556);
          free(h_in);
          free(h_out);
        }

        /* (j) Batch 128: memset temporal (< 8 MiB) vs AVX2 NT (>= 8 MiB) unaligned byte-exact. */
        {
          const size_t small_sz = (size_t)(4U * 1024U * 1024U + 19U);
          const size_t large_sz = (size_t)(8U * 1024U * 1024U + 37U);
          CUdeviceptr d_ms = (CUdeviceptr)0;
          uint8_t* h_chk = (uint8_t*)malloc(large_sz);
          size_t bi = (size_t)0;
          int ok_small = 1;
          int ok_large = 1;
          MF_TEST_REQUIRE(h_chk != (uint8_t*)0 &&
                              cuMemAlloc_v2(&d_ms, large_sz + (size_t)64U) == CUDA_SUCCESS,
                          557);
          (void)memset(h_chk, 0, large_sz);
          MF_TEST_REQUIRE(cuMemsetD8Async(d_ms + (CUdeviceptr)11U, 0x5CU, small_sz, st122) ==
                                  CUDA_SUCCESS &&
                              cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                              cuMemcpyDtoH_v2(h_chk, d_ms + (CUdeviceptr)11U, small_sz) ==
                                  CUDA_SUCCESS,
                          557);
          for (bi = (size_t)0; bi < small_sz; ++bi) {
            if (h_chk[bi] != (uint8_t)0x5CU) {
              ok_small = 0;
              break;
            }
          }
          (void)memset(h_chk, 0, large_sz);
          MF_TEST_REQUIRE(ok_small != 0 &&
                              cuMemsetD8Async(d_ms + (CUdeviceptr)13U, 0xC3U, large_sz, st122) ==
                                  CUDA_SUCCESS &&
                              cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                              cuMemcpyDtoH_v2(h_chk, d_ms + (CUdeviceptr)13U, large_sz) ==
                                  CUDA_SUCCESS,
                          557);
          for (bi = (size_t)0; bi < large_sz; ++bi) {
            if (h_chk[bi] != (uint8_t)0xC3U) {
              ok_large = 0;
              break;
            }
          }
          MF_TEST_REQUIRE(ok_large != 0 && cuMemFree_v2(d_ms) == CUDA_SUCCESS, 557);
          free(h_chk);
        }
      }
    }

    /* Batch 129 req 558: FP16/BF16 small-N pure-bias F.linear (M=9..64, ep=4, beta=0) splits
       into 64x64 CoopMat GEMM + in-place column-broadcast bias add; guards fall back cleanly. */
    {
      CUmodule mm_f16_b129 = (CUmodule)0;
      CUfunction fn_lt_f16_b129 = (CUfunction)0;
      CUfunction fn_lt_bf16_b129 = (CUfunction)0;
      CUdeviceptr d_b129_out = (CUdeviceptr)0, d_b129_a = (CUdeviceptr)0,
                  d_b129_b = (CUdeviceptr)0, d_b129_bias = (CUdeviceptr)0;
      uint8_t kreq_f16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + 1U];
      uint32_t m1024 = 1024U, m64 = 64U, n32 = 32U, n8 = 8U, k1024 = 1024U, k64 = 64U;
      uint32_t ta1 = 1U, tb0 = 0U;
      uint32_t cnt_big = 32768U, cnt_32 = 2048U, cnt_8 = 512U;
      uint32_t lda1024 = 1024U, ldb1024 = 1024U, ldc1024 = 1024U, ldc2048 = 2048U;
      uint32_t lda64 = 64U, ldb64 = 64U, ldc64 = 64U;
      uint32_t alpha1 = UINT32_C(0x3f800000), beta0 = UINT32_C(0);
      uint32_t ep_bias = UINT32_C(4), ep_relu_bias = UINT32_C(6);
      (void)memset(kreq_f16, 0, sizeof(kreq_f16));
      mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)kreq_f16,
                                       MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                       MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1,
                                       MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                       sizeof(kreq_f16));
      kreq_f16[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
      MF_TEST_REQUIRE(cuModuleLoadData(&mm_f16_b129, kreq_f16) == CUDA_SUCCESS &&
                          cuModuleGetFunction(&fn_lt_f16_b129, mm_f16_b129,
                                              "metaflux_cublas_lt_matmul_bias_f16") == CUDA_SUCCESS &&
                          cuModuleGetFunction(&fn_lt_bf16_b129, mm_bf16_m122,
                                              "metaflux_cublas_lt_matmul_bias_bf16") ==
                              CUDA_SUCCESS &&
                          cuMemAlloc_v2(&d_b129_out, 2048U * 32U * 2U) == CUDA_SUCCESS &&
                          cuMemAlloc_v2(&d_b129_a, 1024U * 1024U * 2U) == CUDA_SUCCESS &&
                          cuMemAlloc_v2(&d_b129_b, 1024U * 32U * 2U) == CUDA_SUCCESS &&
                          cuMemAlloc_v2(&d_b129_bias, 1024U * 2U) == CUDA_SUCCESS,
                      558);
      {
        void* p_split[16] = {&d_b129_out, &d_b129_a, &d_b129_b, &d_b129_bias,
                             &cnt_big,    &ta1,      &tb0,      &m1024,
                             &n32,        &k1024,    &lda1024,  &ldb1024,
                             &ldc1024,    &alpha1,   &beta0,    &ep_bias};
        void* p_small[16] = {&d_b129_out, &d_b129_a, &d_b129_b, &d_b129_bias,
                             &cnt_32,     &ta1,      &tb0,      &m64,
                             &n32,        &k64,      &lda64,    &ldb64,
                             &ldc64,      &alpha1,   &beta0,    &ep_bias};
        void* p_n8[16] = {&d_b129_out, &d_b129_a, &d_b129_b, &d_b129_bias,
                          &cnt_8,      &ta1,      &tb0,      &m64,
                          &n8,         &k64,      &lda64,    &ldb64,
                          &ldc64,      &alpha1,   &beta0,    &ep_bias};
        void* p_relu[16] = {&d_b129_out, &d_b129_a, &d_b129_b, &d_b129_bias,
                            &cnt_big,    &ta1,      &tb0,      &m1024,
                            &n32,        &k1024,    &lda1024,  &ldb1024,
                            &ldc1024,    &alpha1,   &beta0,    &ep_relu_bias};
        void* p_alias[16] = {&d_b129_out, &d_b129_a, &d_b129_b, &d_b129_out,
                             &cnt_big,    &ta1,      &tb0,      &m1024,
                             &n32,        &k1024,    &lda1024,  &ldb1024,
                             &ldc1024,    &alpha1,   &beta0,    &ep_bias};
        void* p_ldc[16] = {&d_b129_out, &d_b129_a, &d_b129_b, &d_b129_bias,
                           &cnt_big,    &ta1,      &tb0,      &m1024,
                           &n32,        &k1024,    &lda1024,  &ldb1024,
                           &ldc2048,    &alpha1,   &beta0,    &ep_bias};
        /* FP16 & BF16 split launches leave broadcast-add phase as latest arg block. */
        MF_TEST_REQUIRE(cuLaunchKernel(fn_lt_f16_b129, 128U, 4U, 1U, 8U, 8U, 1U, 0U, st122, p_split,
                                       (void**)0) == CUDA_SUCCESS &&
                            mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                            hdr.entry_count == UINT32_C(16) &&
                            entries[3].value == UINT64_C(32768) &&
                            entries[4].value == UINT64_C(0x3f800000) &&
                            entries[5].value == UINT64_C(1024) &&
                            entries[6].value == UINT64_C(32) &&
                            entries[7].value == UINT64_C(1) &&
                            entries[8].value == UINT64_C(1) &&
                            entries[9].value == UINT64_C(1024) &&
                            entries[12].value == UINT64_C(1) &&
                            hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] ==
                                UINT64_C(256) &&
                            hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] == UINT64_C(128),
                        558);
        MF_TEST_REQUIRE(cuLaunchKernel(fn_lt_bf16_b129, 128U, 4U, 1U, 8U, 8U, 1U, 0U, st122,
                                       p_split, (void**)0) == CUDA_SUCCESS &&
                            mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                            hdr.entry_count == UINT32_C(16) &&
                            entries[3].value == UINT64_C(32768) &&
                            entries[4].value == UINT64_C(0x3f800000) &&
                            entries[5].value == UINT64_C(1024) &&
                            entries[6].value == UINT64_C(32) &&
                            entries[12].value == UINT64_C(1) &&
                            hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(256),
                        558);
        /* Guards: n=8 hits gemv-decode (0x125), small/ep=6/alias/ldc!=m keep 4-buffer bias path. */
        MF_TEST_REQUIRE(cuLaunchKernel(fn_lt_f16_b129, 8U, 1U, 1U, 8U, 8U, 1U, 0U, st122, p_n8,
                                       (void**)0) == CUDA_SUCCESS &&
                            mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                            entries[5].value == UINT64_C(0x125) &&
                            cuLaunchKernel(fn_lt_f16_b129, 8U, 4U, 1U, 8U, 8U, 1U, 0U, st122,
                                           p_small, (void**)0) == CUDA_SUCCESS &&
                            mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                            entries[15].value == UINT64_C(4) &&
                            cuLaunchKernel(fn_lt_f16_b129, 128U, 4U, 1U, 8U, 8U, 1U, 0U, st122,
                                           p_relu, (void**)0) == CUDA_SUCCESS &&
                            mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                            entries[15].value == UINT64_C(6) &&
                            cuLaunchKernel(fn_lt_f16_b129, 128U, 4U, 1U, 8U, 8U, 1U, 0U, st122,
                                           p_alias, (void**)0) == CUDA_SUCCESS &&
                            mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                            entries[15].value == UINT64_C(4) &&
                            cuLaunchKernel(fn_lt_f16_b129, 128U, 4U, 1U, 8U, 8U, 1U, 0U, st122,
                                           p_ldc, (void**)0) == CUDA_SUCCESS &&
                            mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                            entries[15].value == UINT64_C(4) &&
                            cuMemFree_v2(d_b129_bias) == CUDA_SUCCESS &&
                            cuMemFree_v2(d_b129_b) == CUDA_SUCCESS &&
                            cuMemFree_v2(d_b129_a) == CUDA_SUCCESS &&
                            cuMemFree_v2(d_b129_out) == CUDA_SUCCESS &&
                            cuModuleUnload(mm_f16_b129) == CUDA_SUCCESS,
                        558);
      }
      /* Batch 130 (req 559): metaflux_cublas_badd_axpby routes f32/bf16/f16 to
         general-bwd-elem mode 0 with automatic vec4 vectorization. */
      {
        static const char k_badd_axpby_ptx[] =
            ".version 9.0\n"
            ".target sm_70\n"
            ".address_size 64\n"
            ".visible .entry metaflux_cublas_badd_axpby(\n"
            "  .param .u64 destination,\n"
            "  .param .u64 left,\n"
            "  .param .u64 right,\n"
            "  .param .u32 count,\n"
            "  .param .u32 dtype_id,\n"
            "  .param .u32 beta_bits\n"
            ") { ret; }\n";
        uint8_t kreq_b130[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + sizeof(k_badd_axpby_ptx) - 1U];
        CUmodule mod_b130 = (CUmodule)0;
        CUfunction fn_b130 = (CUfunction)0;
        CUdeviceptr d_b130_c = (CUdeviceptr)0;
        CUdeviceptr d_b130_tmp = (CUdeviceptr)0;
        uint32_t cnt_b130 = UINT32_C(2048);
        uint32_t cnt_zero = UINT32_C(0);
        uint32_t dt_b130 = UINT32_C(0);
        uint32_t dt_bad = UINT32_C(3);
        uint32_t beta_b130 = UINT32_C(0x3f000000);
        void* p_b130[6] = {&d_b130_c, &d_b130_tmp, &d_b130_c, &cnt_b130, &dt_b130, &beta_b130};
        void* p_bad_dt[6] = {&d_b130_c, &d_b130_tmp, &d_b130_c, &cnt_b130, &dt_bad, &beta_b130};
        void* p_zero[6] = {&d_b130_c, &d_b130_tmp, &d_b130_c, &cnt_zero, &dt_b130, &beta_b130};
        (void)memset(kreq_b130, 0, sizeof(kreq_b130));
        mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)kreq_b130,
                                         MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                         MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1,
                                         MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                         sizeof(kreq_b130));
        (void)memcpy(kreq_b130 + MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1, k_badd_axpby_ptx,
                     sizeof(k_badd_axpby_ptx) - 1U);
        MF_TEST_REQUIRE(cuModuleLoadData(&mod_b130, kreq_b130) == CUDA_SUCCESS &&
                            cuModuleGetFunction(&fn_b130, mod_b130, "metaflux_cublas_badd_axpby") ==
                                CUDA_SUCCESS &&
                            cuMemAlloc_v2(&d_b130_c, (size_t)2048U * 4U) == CUDA_SUCCESS &&
                            cuMemAlloc_v2(&d_b130_tmp, (size_t)2048U * 4U) == CUDA_SUCCESS,
                        559);
        for (dt_b130 = UINT32_C(0); dt_b130 <= UINT32_C(2); ++dt_b130) {
          MF_TEST_REQUIRE(cuLaunchKernel(fn_b130, 16U, 1U, 1U, 128U, 1U, 1U, 0U, st122, p_b130,
                                         (void**)0) == CUDA_SUCCESS &&
                              mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                              hdr.entry_count == UINT32_C(7) &&
                              entries[4].value == UINT64_C(2048) &&
                              entries[5].value ==
                                  (dt_b130 == UINT32_C(0) ? UINT64_C(0x01000000)
                                                          : UINT64_C(0x02000000)) &&
                              entries[6].value == UINT64_C(0x3f000000) &&
                              hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] ==
                                  (dt_b130 == UINT32_C(0) ? UINT64_C(4) : UINT64_C(2)),
                          559);
        }
        MF_TEST_REQUIRE(cuLaunchKernel(fn_b130, 16U, 1U, 1U, 128U, 1U, 1U, 0U, st122, p_bad_dt,
                                       (void**)0) == CUDA_ERROR_INVALID_VALUE &&
                            cuLaunchKernel(fn_b130, 1U, 1U, 1U, 128U, 1U, 1U, 0U, st122, p_zero,
                                           (void**)0) == CUDA_ERROR_INVALID_VALUE &&
                            cuMemFree_v2(d_b130_tmp) == CUDA_SUCCESS &&
                            cuMemFree_v2(d_b130_c) == CUDA_SUCCESS &&
                            cuModuleUnload(mod_b130) == CUDA_SUCCESS,
                        559);
      }
      /* Batch 131 (req 560):
         (1) Parallel tree reduction for scalar-output (num_outputs == 1) large reductions
             (fixes ~302 ms single-thread o.sum()/o.mean() after SDPA in fp16/bf16/f32).
         (2) Strided/broadcast float64 binary maximum/minimum via elementwise_kernel
             gpu_kernel_impl_nocast (fixes batched linalg.matrix_rank cudaErrorNotSupported). */
      {
        CUlibrary lib_b131 = (CUlibrary)0;
        CUmodule mod_b131 = (CUmodule)0;
        CUfunction fn_sum_f16_b131 = (CUfunction)0;
        CUfunction fn_mean_f32_b131 = (CUfunction)0;
        CUfunction fn_max_f64_b131 = (CUfunction)0;
        CUdeviceptr d_b131_in = (CUdeviceptr)0;
        CUdeviceptr d_b131_out = (CUdeviceptr)0;
        CUdeviceptr d_b131_b = (CUdeviceptr)0;
        MF_TEST_REQUIRE(
            cuLibraryLoadData(&lib_b131, ".version 9.0\n", (CUjit_option*)0, (void**)0,
                              UINT32_C(0), (CUjit_option*)0, (void**)0,
                              UINT32_C(0)) == CUDA_SUCCESS &&
                cuLibraryGetModule(&mod_b131, lib_b131) == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_sum_f16_b131, mod_b131,
                    "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIN3c104HalfENS0_14func_wrapper_tIS4_ZNS0_11sum_functorIS4_fS4_EclERNS_14TensorIteratorEEUlffE_EEjS4_Li4ELi8EEEEEvT1_") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_mean_f32_b131, mod_b131,
                    "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_7MeanOpsIfffEEjfLi4ELi4EEEEEvT1_") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_max_f64_b131, mod_b131,
                    "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocastINS0_13BinaryFunctorIdddZZZNS0_19maximum_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE0_clEvENKUlvE_clEvEUlddE_EEEEvS5_RKT_EUliE_EEviT1_") ==
                    CUDA_SUCCESS &&
                cuMemAlloc_v2(&d_b131_in, (size_t)4U * 1024U * 1024U) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&d_b131_out, (size_t)256U) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&d_b131_b, (size_t)256U) == CUDA_SUCCESS,
            560);
        {
          uint8_t rop[1120];
          void* p_rop[1] = {rop};
          uint64_t rsrc = (uint64_t)d_b131_in;
          uint64_t rdst = (uint64_t)d_b131_out;
          /* (1a) FP16 2M sum (num_outputs == 1, divisible by 4096): promotes to FP32 scratch,
             3-stage parallel reduce, ends with general-cast-f32-to-16b (count=1, is_bf16=0). */
          int32_t cfg_f16[3] = {4, 2097152, 1};
          int32_t d1 = 1, d0 = 0;
          uint32_t sz_2m = UINT32_C(2097152), st_in_2 = UINT32_C(2);
          (void)memset(rop, 0, sizeof(rop));
          (void)memcpy(rop + 24U, cfg_f16, sizeof(cfg_f16));
          (void)memcpy(rop + 88U, &d1, 4U);
          (void)memcpy(rop + 92U, &sz_2m, 4U);
          (void)memcpy(rop + 392U, &st_in_2, 4U);
          (void)memcpy(rop + 492U, &d0, 4U);
          (void)memcpy(rop + 1000U, &rsrc, 8U);
          (void)memcpy(rop + 1008U, &rdst, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_sum_f16_b131, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), st122, p_rop,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(4) &&
                  entries[2].value == UINT64_C(1) &&
                  entries[3].value == UINT64_C(0),
              560);
          /* (1b) FP32 prime-length 3001 mean (rem != 0): chunk1a+tail1b+stage2+scale(1/3001). */
          int32_t cfg_p[3] = {4, 3001, 1};
          uint32_t sz_p = UINT32_C(3001), st_in_4 = UINT32_C(4);
          float inv_3001 = 1.0f / 3001.0f;
          uint32_t inv_bits = UINT32_C(0);
          (void)memcpy(&inv_bits, &inv_3001, sizeof(inv_bits));
          (void)memset(rop, 0, sizeof(rop));
          (void)memcpy(rop + 24U, cfg_p, sizeof(cfg_p));
          (void)memcpy(rop + 88U, &d1, 4U);
          (void)memcpy(rop + 92U, &sz_p, 4U);
          (void)memcpy(rop + 392U, &st_in_4, 4U);
          (void)memcpy(rop + 492U, &d0, 4U);
          (void)memcpy(rop + 1000U, &rsrc, 8U);
          (void)memcpy(rop + 1008U, &rdst, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_mean_f32_b131, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), st122, p_rop,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(7) &&
                  entries[4].value == UINT64_C(1) &&
                  entries[5].value == UINT64_C(8) &&
                  entries[6].value == (uint64_t)inv_bits,
              560);
          /* (2) Strided/broadcast f64 maximum_kernel_cuda (dims=1, size=2, a_st=0, b_st=8). */
          uint8_t cls[640];
          uint32_t cnt2 = UINT32_C(2);
          uint32_t st3[3] = {UINT32_C(8), UINT32_C(0), UINT32_C(8)};
          uint64_t ptrs3[3] = {(uint64_t)d_b131_out, (uint64_t)d_b131_in, (uint64_t)d_b131_b};
          void* p_max[2] = {&cnt2, cls};
          (void)memset(cls, 0, sizeof(cls));
          (void)memcpy(cls + 0U, &d1, 4U);
          (void)memcpy(cls + 4U, &cnt2, 4U);
          (void)memcpy(cls + 304U, st3, sizeof(st3));
          (void)memcpy(cls + 608U, ptrs3, sizeof(ptrs3));
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_max_f64_b131, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), st122, p_max,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(9) &&
                  entries[3].value == UINT64_C(2) &&
                  entries[4].value == UINT64_C(2),
              560);
        }
        MF_TEST_REQUIRE(cuMemFree_v2(d_b131_b) == CUDA_SUCCESS &&
                            cuMemFree_v2(d_b131_out) == CUDA_SUCCESS &&
                            cuMemFree_v2(d_b131_in) == CUDA_SUCCESS &&
                            cuLibraryUnload(lib_b131) == CUDA_SUCCESS,
                        560);
      }
      /* Batch 132: general-norm-bwd-f16, small-output (2..63) parallel reduce,
         and default AdamW(foreach=True) peephole fusion + lazy temp soundness. */
      {
        CUlibrary lib_b132 = (CUlibrary)0;
        CUmodule mod_b132 = (CUmodule)0;
        CUfunction fn_nb_dx_ln = (CUfunction)0, fn_nb_dx_rms = (CUfunction)0;
        CUfunction fn_nb_gb_ln = (CUfunction)0, fn_nb_gb_rms = (CUfunction)0;
        CUfunction fn_sum_f32_b132 = (CUfunction)0, fn_mean_f16_b132 = (CUfunction)0;
        CUfunction fn_mt_mul = (CUfunction)0, fn_mt_lerp = (CUfunction)0;
        CUfunction fn_mt_addcmul = (CUfunction)0, fn_mt_sqrt = (CUfunction)0;
        CUfunction fn_mt_divsl = (CUfunction)0, fn_mt_add = (CUfunction)0;
        CUfunction fn_mt_addcdivsl = (CUfunction)0;
        CUdeviceptr dp = (CUdeviceptr)0, dg = (CUdeviceptr)0, dm = (CUdeviceptr)0;
        CUdeviceptr dv = (CUdeviceptr)0, dt = (CUdeviceptr)0, dr_in = (CUdeviceptr)0;
        CUdeviceptr dr_out = (CUdeviceptr)0, d_gam = (CUdeviceptr)0, d_bet = (CUdeviceptr)0;
        const size_t sz_adam = (size_t)4096U * (size_t)4U;
        MF_TEST_REQUIRE(
            cuLibraryLoadData(&lib_b132, ".version 9.0\n", (CUjit_option*)0, (void**)0,
                              UINT32_C(0), (CUjit_option*)0, (void**)0,
                              UINT32_C(0)) == CUDA_SUCCESS &&
                cuLibraryGetModule(&mod_b132, lib_b132) == CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_nb_dx_ln, mod_b132,
                    "_ZN2at6native39layer_norm_grad_input_kernel_vectorizedIN3c104HalfEfLb0EEEvPKT_S7_PKT0_SA_S7_PS5_i") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_nb_dx_rms, mod_b132,
                    "_ZN2at6native39layer_norm_grad_input_kernel_vectorizedIN3c104HalfEfLb1EEEvPKT_S7_PKT0_SA_S7_PS5_i") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_nb_gb_ln, mod_b132,
                    "_ZN2at6native34GammaBetaBackwardCUDAKernelTemplateIN3c104HalfEfLb0EEEvllPKT_S6_PKT0_S9_PS4_SA_") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_nb_gb_rms, mod_b132,
                    "_ZN2at6native34GammaBetaBackwardCUDAKernelTemplateIN3c104HalfEfLb1EEEvllPKT_S6_PKT0_S9_PS4_SA_") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_sum_f32_b132, mod_b132,
                    "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_14func_wrapper_tIfZNS0_11sum_functorIfffEclERNS_14TensorIteratorEEUlffE_EEjfLi4ELi4EEEEEvT1_") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_mean_f16_b132, mod_b132,
                    "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIN3c104HalfENS0_7MeanOpsIS4_fS4_EEjS4_Li4ELi8EEEEEvT1_") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_mt_mul, mod_b132,
                    "_ZN2at6native25multi_tensor_apply_kernelINS0_18TensorListMetadataILi1EEENS0_23BinaryOpScalarFunctorIfLi1ESt10multipliesIfEEEEEviT_T0_f") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_mt_lerp, mod_b132,
                    "_ZN2at6native25multi_tensor_apply_kernelINS0_18TensorListMetadataILi2EEENS0_24TernaryOpScalarFunctorIfLi2EEEEviT_T0_f") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_mt_addcmul, mod_b132,
                    "_ZN2at6native25multi_tensor_apply_kernelINS0_18TensorListMetadataILi3EEENS0_26PointwiseOpScalarFunctorIfLi3ESt10multipliesIfEEEEEviT_T0_f") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_mt_sqrt, mod_b132,
                    "_ZN2at6native25multi_tensor_apply_kernelINS0_18TensorListMetadataILi2EEENS0_14UnaryOpFunctorIfLi2ENS0_4SqrtIfEEEEEEviT_T0_") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_mt_divsl, mod_b132,
                    "_ZN2at6native25multi_tensor_apply_kernelINS0_30TensorListScalarListMetadataIfLi1EEENS0_27BinaryOpScalarListFunctorIfLi1ESt7dividesIfEEEEEviT_T0_") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_mt_add, mod_b132,
                    "_ZN2at6native25multi_tensor_apply_kernelINS0_18TensorListMetadataILi1EEENS0_23BinaryOpScalarFunctorIfLi1ESt4plusIfEEEEEviT_T0_f") ==
                    CUDA_SUCCESS &&
                cuModuleGetFunction(
                    &fn_mt_addcdivsl, mod_b132,
                    "_ZN2at6native25multi_tensor_apply_kernelINS0_30TensorListScalarListMetadataIfLi3EEENS0_30PointwiseOpScalarListFunctorIfLi3ESt7dividesIfEEEEEviT_T0_") ==
                    CUDA_SUCCESS &&
                cuMemAlloc_v2(&dp, sz_adam) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&dg, sz_adam) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&dm, sz_adam) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&dv, sz_adam) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&dt, sz_adam) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&d_gam, (size_t)256U) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&d_bet, (size_t)256U) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&dr_in, (size_t)8U * (size_t)65536U * (size_t)4U) == CUDA_SUCCESS &&
                cuMemAlloc_v2(&dr_out, (size_t)256U) == CUDA_SUCCESS,
            561);
        /* (1) general-norm-bwd-f16: dX LN (mode 0), dX RMS (mode 1), GB LN (4/6), GB RMS (5/7). */
        {
          int32_t n64 = 64;
          int64_t m4 = 4, n64_64 = 64;
          uint64_t null_p = 0;
          void* p_dx[7] = {&dp, &dg, &null_p, &null_p, &d_gam, &dm, &n64};
          void* p_gb[8] = {&m4, &n64_64, &dp, &dg, &null_p, &null_p, &d_gam, &d_bet};
          uint32_t reg_before = 0;
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_nb_dx_ln, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), st122, p_dx,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(10) &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(4) &&
                  entries[9].value == UINT64_C(0),
              561);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_nb_dx_rms, UINT32_C(4), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), st122, p_dx,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(10) && entries[9].value == UINT64_C(1),
              561);
          reg_before = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_nb_gb_ln, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), st122, p_gb,
                             (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) >=
                      reg_before + UINT32_C(2) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(10) && entries[9].value == UINT64_C(6) &&
                  entries[8].value == UINT64_C(3),
              561);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_nb_gb_rms, UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), st122, p_gb,
                             (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(10) && entries[9].value == UINT64_C(7) &&
                  entries[8].value == UINT64_C(1),
              561);
        }
        /* (2) small-output (2..63) parallel tree reduction: [8, 65536]->[8] f32 sum & [3, 20001]->[3] f16 mean. */
        {
          uint8_t rop[1120];
          void* p_rop[1] = {rop};
          uint64_t rsrc = (uint64_t)dr_in, rdst = (uint64_t)dr_out;
          int32_t d1 = 1;
          int32_t cfg8[3] = {4, 65536, 8};
          uint32_t sz_in = UINT32_C(65536), st_in = UINT32_C(4), sz_o = UINT32_C(8);
          uint32_t ost[2] = {UINT32_C(4), UINT32_C(65536) * UINT32_C(4)};
          uint32_t reg_b =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          (void)memset(rop, 0, sizeof(rop));
          (void)memcpy(rop + 24U, cfg8, sizeof(cfg8));
          (void)memcpy(rop + 88U, &d1, 4U);
          (void)memcpy(rop + 92U, &sz_in, 4U);
          (void)memcpy(rop + 392U, &st_in, 4U);
          (void)memcpy(rop + 492U, &d1, 4U);
          (void)memcpy(rop + 496U, &sz_o, 4U);
          (void)memcpy(rop + 796U, ost, sizeof(ost));
          (void)memcpy(rop + 1000U, &rsrc, 8U);
          (void)memcpy(rop + 1008U, &rdst, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_sum_f32_b132, UINT32_C(8), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), st122, p_rop,
                             (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) >=
                      reg_b + UINT32_C(3) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(16) && entries[2].value == UINT64_C(8),
              562);
          int32_t cfg3[3] = {2, 20001, 3};
          sz_in = UINT32_C(20001);
          st_in = UINT32_C(2);
          sz_o = UINT32_C(3);
          ost[0] = UINT32_C(2);
          ost[1] = UINT32_C(20001) * UINT32_C(2);
          reg_b = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          (void)memset(rop, 0, sizeof(rop));
          (void)memcpy(rop + 24U, cfg3, sizeof(cfg3));
          (void)memcpy(rop + 88U, &d1, 4U);
          (void)memcpy(rop + 92U, &sz_in, 4U);
          (void)memcpy(rop + 392U, &st_in, 4U);
          (void)memcpy(rop + 492U, &d1, 4U);
          (void)memcpy(rop + 496U, &sz_o, 4U);
          (void)memcpy(rop + 796U, ost, sizeof(ost));
          (void)memcpy(rop + 1000U, &rsrc, 8U);
          (void)memcpy(rop + 1008U, &rdst, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_mean_f16_b132, UINT32_C(3), UINT32_C(1), UINT32_C(1), UINT32_C(128),
                             UINT32_C(1), UINT32_C(1), UINT32_C(0), st122, p_rop,
                             (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) >=
                      reg_b + UINT32_C(5) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(4) && entries[2].value == UINT64_C(3) &&
                  entries[3].value == UINT64_C(0),
              562);
        }
        /* (3) Default AdamW(foreach=True) peephole -> fill-i32 + general-fused-adam + lazy tmp. */
        {
          uint8_t m1[4096], m2[4096], m3[4096], m1sl[4096], m3sl[4096];
          int64_t n_el = 4096;
          int32_t c0 = 0;
          uint64_t pp = (uint64_t)dp, gp = (uint64_t)dg, mp = (uint64_t)dm;
          uint64_t vp = (uint64_t)dv, tp = (uint64_t)dt, dummy = 0;
          float s1 = 1.0f - 1e-3f * 0.01f, s2 = 0.1f, s3 = 0.999f, s4 = 0.001f;
          float bc2s = 0.0316227766f, eps = 1e-8f, ss = -0.01f;
          uint32_t dummy_u = 0;
          void* pm1[4] = {m1, &dummy_u, &dummy, &s1};
          void* pm2[4] = {m2, &dummy_u, &dummy, &s2};
          void* pm3[4] = {m3, &dummy_u, &dummy, &s4};
          void* pms[2] = {m2, &dummy_u};
          void* pmd[2] = {m1sl, &dummy_u};
          void* pma[4] = {m1, &dummy_u, &dummy, &eps};
          void* pmc[2] = {m3sl, &dummy_u};
          /* Build TensorListMetadata<1,2,3> (max_t=110,64,48) & ScalarList<1,3> (max_t=96,48). */
          (void)memset(m1, 0, sizeof(m1));
          (void)memcpy(m1 + 0U, &pp, 8U);
          (void)memcpy(m1 + 110U * 8U, &n_el, 8U);
          (void)memcpy(m1 + 220U * 8U + 320U, &c0, 4U);
          (void)memset(m2, 0, sizeof(m2));
          (void)memcpy(m2 + 0U, &mp, 8U);
          (void)memcpy(m2 + 64U * 8U, &gp, 8U);
          (void)memcpy(m2 + 128U * 8U, &n_el, 8U);
          (void)memcpy(m2 + 192U * 8U + 320U, &c0, 4U);
          (void)memset(m3, 0, sizeof(m3));
          (void)memcpy(m3 + 0U, &vp, 8U);
          (void)memcpy(m3 + 48U * 8U, &gp, 8U);
          (void)memcpy(m3 + 96U * 8U, &gp, 8U);
          (void)memcpy(m3 + 144U * 8U, &n_el, 8U);
          (void)memcpy(m3 + 192U * 8U + 320U, &c0, 4U);
          (void)memset(m1sl, 0, sizeof(m1sl));
          (void)memcpy(m1sl + 0U, &tp, 8U);
          (void)memcpy(m1sl + 96U * 8U, &n_el, 8U);
          (void)memcpy(m1sl + 192U * 8U, &bc2s, 4U);
          (void)memcpy(m1sl + 192U * 8U + 96U * 4U + 320U, &c0, 4U);
          (void)memset(m3sl, 0, sizeof(m3sl));
          (void)memcpy(m3sl + 0U, &pp, 8U);
          (void)memcpy(m3sl + 48U * 8U, &mp, 8U);
          (void)memcpy(m3sl + 96U * 8U, &tp, 8U);
          (void)memcpy(m3sl + 144U * 8U, &n_el, 8U);
          (void)memcpy(m3sl + 192U * 8U, &ss, 4U);
          (void)memcpy(m3sl + 192U * 8U + 48U * 4U + 320U, &c0, 4U);
          uint32_t reg_b =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          /* Steps 1..7 must buffer (0 daemon launches!). */
          MF_TEST_REQUIRE(cuLaunchKernel(fn_mt_mul, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, pm1,
                                         (void**)0) == CUDA_SUCCESS &&
                              cuLaunchKernel(fn_mt_lerp, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, pm2,
                                             (void**)0) == CUDA_SUCCESS,
                          563);
          (void)memcpy(m1 + 0U, &vp, 8U);
          pm1[3] = &s3;
          MF_TEST_REQUIRE(cuLaunchKernel(fn_mt_mul, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, pm1,
                                         (void**)0) == CUDA_SUCCESS &&
                              cuLaunchKernel(fn_mt_addcmul, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122,
                                             pm3, (void**)0) == CUDA_SUCCESS,
                          563);
          (void)memcpy(m2 + 0U, &vp, 8U);
          (void)memcpy(m2 + 64U * 8U, &tp, 8U);
          MF_TEST_REQUIRE(cuLaunchKernel(fn_mt_sqrt, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, pms,
                                         (void**)0) == CUDA_SUCCESS &&
                              cuLaunchKernel(fn_mt_divsl, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, pmd,
                                             (void**)0) == CUDA_SUCCESS,
                          563);
          (void)memcpy(m1 + 0U, &tp, 8U);
          MF_TEST_REQUIRE(cuLaunchKernel(fn_mt_add, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, pma,
                                         (void**)0) == CUDA_SUCCESS &&
                              atomic_load_explicit(&fixture.argument_register_calls,
                                                   memory_order_acquire) == reg_b,
                          563);
          /* Step 8 emits fill-i32 + general-fused-adam (16 entries, AdamW flag bit 2 set). */
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_mt_addcdivsl, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, pmc,
                             (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) ==
                      reg_b + UINT32_C(2) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(16) && entries[9].value == UINT64_C(4096) &&
                  (entries[10].value & UINT64_C(4)) != UINT64_C(0),
              563);
          /* Reading dt via D2H must materialize lazy tmp (3 bwd_elem ops: sqrt, div, add). */
          uint8_t host_t[16];
          reg_b = atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          MF_TEST_REQUIRE(
              cuMemcpyDtoH_v2(host_t, dt, sizeof(host_t)) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) ==
                      reg_b + UINT32_C(3),
              563);
        }
        /* Batch 133 (check 564): vec8 on general-act-f16 & general-bwd-elem-f16
           (plus buf2 alignment check for mode 6), slaswp mode 7 validator, and
           multi-launch chunked AdamW(foreach=True) stitching. */
        {
          CUfunction fn_silu_f16 = (CUfunction)0, fn_gelu_bwd_f16 = (CUfunction)0;
          CUfunction fn_sw7 = (CUfunction)0;
          CUdeviceptr d_act_a = (CUdeviceptr)0, d_act_b = (CUdeviceptr)0, d_act_c = (CUdeviceptr)0;
          CUdeviceptr d_sw_a = (CUdeviceptr)0, d_sw_ip = (CUdeviceptr)0;
          CUdeviceptr dp2 = (CUdeviceptr)0, dg2 = (CUdeviceptr)0, dm2 = (CUdeviceptr)0;
          CUdeviceptr dv2 = (CUdeviceptr)0, dt2 = (CUdeviceptr)0;
          const size_t act_b = (size_t)4096U * (size_t)2U;
          const size_t sw_a_b = (size_t)576U * (size_t)300U * sizeof(float);
          const size_t sw_ip_b = (size_t)64U * sizeof(int32_t);
          const size_t t2_b = (size_t)131072U * sizeof(float);
          MF_TEST_REQUIRE(
              cuMemAlloc_v2(&d_act_a, act_b) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_act_b, act_b) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_act_c, act_b) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_sw_a, sw_a_b) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&d_sw_ip, sw_ip_b) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&dp2, t2_b) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&dg2, t2_b) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&dm2, t2_b) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&dv2, t2_b) == CUDA_SUCCESS &&
                  cuMemAlloc_v2(&dt2, t2_b) == CUDA_SUCCESS &&
                  cuModuleGetFunction(
                      &fn_silu_f16, lib_b132 != (CUlibrary)0 ? mod_b132 : mod_b132,
                      "_ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_11silu_kernelIN3c104HalfEEEvRNS_18"
                      "TensorIteratorBaseEENKUlvE_clEvENKUlvE_clEvEUlS3_E_St5arrayIPcLm2EEEEviT0_T1_") ==
                      CUDA_SUCCESS &&
                  cuModuleGetFunction(
                      &fn_gelu_bwd_f16, mod_b132,
                      "_ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_26GeluBackwardCUDAKernelImplIN3c104HalfEEEvRNS_18"
                      "TensorIteratorBaseEENKUlvE_clEvENKUlvE_clEvEUlS3_S3_E_St5arrayIPcLm3EEEEviT0_T1_") ==
                      CUDA_SUCCESS &&
                  cuModuleGetFunction(&fn_sw7, mm_f32_m122, "metaflux_cublas_getrf_getrs_f32") ==
                      CUDA_SUCCESS,
              564);
          /* (a) general-act-f16: 16B-aligned %8 -> vec8 (0x200), 8B-aligned %4 -> vec4 (0x100), odd -> scalar. */
          uint32_t cnt_a = UINT32_C(2048);
          uint64_t dummy_f = UINT64_C(0);
          void* darr2[2] = {(void*)(uintptr_t)d_act_a, (void*)(uintptr_t)d_act_b};
          void* p_act[3] = {&cnt_a, &dummy_f, darr2};
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_silu_f16, 16U, 1U, 1U, 128U, 1U, 1U, 0U, st122, p_act,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[3].value == (UINT64_C(2) | UINT64_C(0x200)) &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2),
              564);
          darr2[0] = (void*)(uintptr_t)(d_act_a + UINT64_C(8));
          darr2[1] = (void*)(uintptr_t)(d_act_b + UINT64_C(8));
          cnt_a = UINT32_C(1028);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_silu_f16, 9U, 1U, 1U, 128U, 1U, 1U, 0U, st122, p_act,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[3].value == (UINT64_C(2) | UINT64_C(0x100)),
              564);
          darr2[0] = (void*)(uintptr_t)d_act_a;
          darr2[1] = (void*)(uintptr_t)d_act_b;
          cnt_a = UINT32_C(13);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_silu_f16, 1U, 1U, 1U, 128U, 1U, 1U, 0U, st122, p_act,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[3].value == UINT64_C(2),
              564);
          /* (b) general-bwd-elem-f16 mode 6 (gelu_bwd_exact): vec8 + vec4 + buf2 misalignment guard. */
          uint32_t cnt_b = UINT32_C(2048);
          void* darr3[3] = {(void*)(uintptr_t)d_act_a, (void*)(uintptr_t)d_act_b,
                            (void*)(uintptr_t)d_act_c};
          void* p_gb[3] = {&cnt_b, &dummy_f, darr3};
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_gelu_bwd_f16, 16U, 1U, 1U, 128U, 1U, 1U, 0U, st122, p_gb,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(6) | UINT64_C(0x02000000)) &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2),
              564);
          darr3[2] = (void*)(uintptr_t)(d_act_c + UINT64_C(8));
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_gelu_bwd_f16, 16U, 1U, 1U, 128U, 1U, 1U, 0U, st122, p_gb,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == (UINT64_C(6) | UINT64_C(0x01000000)) &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(4),
              564);
          darr3[2] = (void*)(uintptr_t)(d_act_c + UINT64_C(2));
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_gelu_bwd_f16, 16U, 1U, 1U, 128U, 1U, 1U, 0U, st122, p_gb,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  entries[5].value == UINT64_C(6),
              564);
          /* (c) slaswp mode 7 validator: valid grid_x=(300+255)/256=2, wmask=0x0F + invalid rejects. */
          uint64_t sw_a_u = (uint64_t)d_sw_a, sw_ip_u = (uint64_t)d_sw_ip;
          uint32_t sw_b1 = 1U, sw_b2 = 2U, sw_f7 = 7U, sw_f15 = 15U;
          uint32_t sw_nc = 300U, sw_nc0 = 0U, sw_ks = 4U, sw_lda = 576U, sw_np = 60U, sw_npbad = 573U;
          void* p_sw_ok[10] = {&sw_a_u, &sw_a_u, &sw_ip_u, &sw_a_u, &sw_b1,
                               &sw_f7,  &sw_nc,  &sw_ks,   &sw_lda, &sw_np};
          void* p_sw_b2[10] = {&sw_a_u, &sw_a_u, &sw_ip_u, &sw_a_u, &sw_b2,
                               &sw_f7,  &sw_nc,  &sw_ks,   &sw_lda, &sw_np};
          void* p_sw_n0[10] = {&sw_a_u, &sw_a_u, &sw_ip_u, &sw_a_u, &sw_b1,
                               &sw_f7,  &sw_nc0, &sw_ks,   &sw_lda, &sw_np};
          void* p_sw_ov[10] = {&sw_a_u, &sw_a_u, &sw_ip_u, &sw_a_u, &sw_b1,
                               &sw_f7,  &sw_nc,  &sw_ks,   &sw_lda, &sw_npbad};
          void* p_sw_f[10] = {&sw_a_u, &sw_a_u, &sw_ip_u, &sw_a_u, &sw_b1,
                              &sw_f15, &sw_nc,  &sw_ks,   &sw_lda, &sw_np};
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_sw7, 2U, 1U, 1U, 32U, 1U, 1U, 0U, st122, p_sw_ok,
                             (void**)0) == CUDA_SUCCESS &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(10) && entries[5].value == UINT64_C(7) &&
                  hdr.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] == UINT64_C(2) &&
                  cuLaunchKernel(fn_sw7, 2U, 1U, 1U, 32U, 1U, 1U, 0U, st122, p_sw_b2,
                                 (void**)0) == CUDA_ERROR_INVALID_VALUE &&
                  cuLaunchKernel(fn_sw7, 1U, 1U, 1U, 32U, 1U, 1U, 0U, st122, p_sw_n0,
                                 (void**)0) == CUDA_ERROR_INVALID_VALUE &&
                  cuLaunchKernel(fn_sw7, 2U, 1U, 1U, 32U, 1U, 1U, 0U, st122, p_sw_ov,
                                 (void**)0) == CUDA_ERROR_INVALID_VALUE &&
                  cuLaunchKernel(fn_sw7, 2U, 1U, 1U, 32U, 1U, 1U, 0U, st122, p_sw_f,
                                 (void**)0) == CUDA_ERROR_INVALID_VALUE,
              564);
          /* (d) Multi-launch chunked AdamW(foreach=True) stitching (2 tensors, t1 split across 2 launches). */
          uint8_t m1a[4096], m1b[4096], m2a[4096], m2b[4096], m3a[4096], m3b[4096];
          uint8_t m1sla[4096], m1slb[4096], m3sla[4096], m3slb[4096];
          int64_t n0 = 4096, n1 = 131072;
          int32_t c0 = 0, c1 = 1;
          uint8_t b0 = 0, b1 = 1;
          uint64_t pp0 = (uint64_t)dp, gp0 = (uint64_t)dg, mp0 = (uint64_t)dm, vp0 = (uint64_t)dv, tp0 = (uint64_t)dt;
          uint64_t pp1 = (uint64_t)dp2, gp1 = (uint64_t)dg2, mp1 = (uint64_t)dm2, vp1 = (uint64_t)dv2, tp1 = (uint64_t)dt2;
          uint64_t z0 = 0;
          uint32_t du = 0;
          float s1 = 1.0f - 1e-3f * 0.01f, s2 = 0.1f, s3 = 0.999f, s4 = 0.001f;
          float bc2s = 0.0316227766f, eps = 1e-8f, ss = -0.01f;
          /* Helper layout: Launch A = [t0 chunk0, t1 chunk0]; Launch B = [t1 chunk1]. */
          (void)memset(m1a, 0, sizeof(m1a));
          (void)memcpy(m1a + 0U, &pp0, 8U); (void)memcpy(m1a + 8U, &pp1, 8U);
          (void)memcpy(m1a + 110U * 8U, &n0, 8U); (void)memcpy(m1a + 111U * 8U, &n1, 8U);
          m1a[220U * 8U + 0] = b0; m1a[220U * 8U + 1] = b1;
          (void)memcpy(m1a + 220U * 8U + 320U + 0U, &c0, 4U);
          (void)memcpy(m1a + 220U * 8U + 320U + 4U, &c0, 4U);
          (void)memset(m1b, 0, sizeof(m1b));
          (void)memcpy(m1b + 0U, &pp1, 8U);
          (void)memcpy(m1b + 110U * 8U, &n1, 8U);
          m1b[220U * 8U + 0] = b0;
          (void)memcpy(m1b + 220U * 8U + 320U + 0U, &c1, 4U);
          (void)memset(m2a, 0, sizeof(m2a));
          (void)memcpy(m2a + 0U, &mp0, 8U); (void)memcpy(m2a + 8U, &mp1, 8U);
          (void)memcpy(m2a + 64U * 8U, &gp0, 8U); (void)memcpy(m2a + 65U * 8U, &gp1, 8U);
          (void)memcpy(m2a + 128U * 8U, &n0, 8U); (void)memcpy(m2a + 129U * 8U, &n1, 8U);
          m2a[192U * 8U + 0] = b0; m2a[192U * 8U + 1] = b1;
          (void)memcpy(m2a + 192U * 8U + 320U + 0U, &c0, 4U);
          (void)memcpy(m2a + 192U * 8U + 320U + 4U, &c0, 4U);
          (void)memset(m2b, 0, sizeof(m2b));
          (void)memcpy(m2b + 0U, &mp1, 8U); (void)memcpy(m2b + 64U * 8U, &gp1, 8U);
          (void)memcpy(m2b + 128U * 8U, &n1, 8U);
          m2b[192U * 8U + 0] = b0;
          (void)memcpy(m2b + 192U * 8U + 320U + 0U, &c1, 4U);
          (void)memset(m3a, 0, sizeof(m3a));
          (void)memcpy(m3a + 0U, &vp0, 8U); (void)memcpy(m3a + 8U, &vp1, 8U);
          (void)memcpy(m3a + 48U * 8U, &gp0, 8U); (void)memcpy(m3a + 49U * 8U, &gp1, 8U);
          (void)memcpy(m3a + 96U * 8U, &gp0, 8U); (void)memcpy(m3a + 97U * 8U, &gp1, 8U);
          (void)memcpy(m3a + 144U * 8U, &n0, 8U); (void)memcpy(m3a + 145U * 8U, &n1, 8U);
          m3a[192U * 8U + 0] = b0; m3a[192U * 8U + 1] = b1;
          (void)memcpy(m3a + 192U * 8U + 320U + 0U, &c0, 4U);
          (void)memcpy(m3a + 192U * 8U + 320U + 4U, &c0, 4U);
          (void)memset(m3b, 0, sizeof(m3b));
          (void)memcpy(m3b + 0U, &vp1, 8U); (void)memcpy(m3b + 48U * 8U, &gp1, 8U);
          (void)memcpy(m3b + 96U * 8U, &gp1, 8U); (void)memcpy(m3b + 144U * 8U, &n1, 8U);
          m3b[192U * 8U + 0] = b0;
          (void)memcpy(m3b + 192U * 8U + 320U + 0U, &c1, 4U);
          (void)memset(m1sla, 0, sizeof(m1sla));
          (void)memcpy(m1sla + 0U, &tp0, 8U); (void)memcpy(m1sla + 8U, &tp1, 8U);
          (void)memcpy(m1sla + 96U * 8U, &n0, 8U); (void)memcpy(m1sla + 97U * 8U, &n1, 8U);
          (void)memcpy(m1sla + 192U * 8U + 0U, &bc2s, 4U); (void)memcpy(m1sla + 192U * 8U + 4U, &bc2s, 4U);
          m1sla[192U * 8U + 96U * 4U + 0] = b0; m1sla[192U * 8U + 96U * 4U + 1] = b1;
          (void)memcpy(m1sla + 192U * 8U + 96U * 4U + 320U + 0U, &c0, 4U);
          (void)memcpy(m1sla + 192U * 8U + 96U * 4U + 320U + 4U, &c0, 4U);
          (void)memset(m1slb, 0, sizeof(m1slb));
          (void)memcpy(m1slb + 0U, &tp1, 8U); (void)memcpy(m1slb + 96U * 8U, &n1, 8U);
          (void)memcpy(m1slb + 192U * 8U + 0U, &bc2s, 4U);
          m1slb[192U * 8U + 96U * 4U + 0] = b0;
          (void)memcpy(m1slb + 192U * 8U + 96U * 4U + 320U + 0U, &c1, 4U);
          (void)memset(m3sla, 0, sizeof(m3sla));
          (void)memcpy(m3sla + 0U, &pp0, 8U); (void)memcpy(m3sla + 8U, &pp1, 8U);
          (void)memcpy(m3sla + 48U * 8U, &mp0, 8U); (void)memcpy(m3sla + 49U * 8U, &mp1, 8U);
          (void)memcpy(m3sla + 96U * 8U, &tp0, 8U); (void)memcpy(m3sla + 97U * 8U, &tp1, 8U);
          (void)memcpy(m3sla + 144U * 8U, &n0, 8U); (void)memcpy(m3sla + 145U * 8U, &n1, 8U);
          (void)memcpy(m3sla + 192U * 8U + 0U, &ss, 4U); (void)memcpy(m3sla + 192U * 8U + 4U, &ss, 4U);
          m3sla[192U * 8U + 48U * 4U + 0] = b0; m3sla[192U * 8U + 48U * 4U + 1] = b1;
          (void)memcpy(m3sla + 192U * 8U + 48U * 4U + 320U + 0U, &c0, 4U);
          (void)memcpy(m3sla + 192U * 8U + 48U * 4U + 320U + 4U, &c0, 4U);
          (void)memset(m3slb, 0, sizeof(m3slb));
          (void)memcpy(m3slb + 0U, &pp1, 8U); (void)memcpy(m3slb + 48U * 8U, &mp1, 8U);
          (void)memcpy(m3slb + 96U * 8U, &tp1, 8U); (void)memcpy(m3slb + 144U * 8U, &n1, 8U);
          (void)memcpy(m3slb + 192U * 8U + 0U, &ss, 4U);
          m3slb[192U * 8U + 48U * 4U + 0] = b0;
          (void)memcpy(m3slb + 192U * 8U + 48U * 4U + 320U + 0U, &c1, 4U);
          void* qm1a[4] = {m1a, &du, &z0, &s1};
          void* qm1b[4] = {m1b, &du, &z0, &s1};
          void* qm2a[4] = {m2a, &du, &z0, &s2};
          void* qm2b[4] = {m2b, &du, &z0, &s2};
          void* qm3a[4] = {m3a, &du, &z0, &s4};
          void* qm3b[4] = {m3b, &du, &z0, &s4};
          void* qmsa[2] = {m2a, &du};
          void* qmsb[2] = {m2b, &du};
          void* qmda[2] = {m1sla, &du};
          void* qmdb[2] = {m1slb, &du};
          void* qmaa[4] = {m1a, &du, &z0, &eps};
          void* qmab[4] = {m1b, &du, &z0, &eps};
          void* qmca[2] = {m3sla, &du};
          void* qmcb[2] = {m3slb, &du};
          uint32_t rb =
              atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_mt_mul, 2U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qm1a, (void**)0) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mt_mul, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qm1b, (void**)0) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mt_lerp, 2U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qm2a, (void**)0) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mt_lerp, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qm2b, (void**)0) == CUDA_SUCCESS,
              564);
          (void)memcpy(m1a + 0U, &vp0, 8U); (void)memcpy(m1a + 8U, &vp1, 8U);
          (void)memcpy(m1b + 0U, &vp1, 8U);
          qm1a[3] = &s3; qm1b[3] = &s3;
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_mt_mul, 2U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qm1a, (void**)0) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mt_mul, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qm1b, (void**)0) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mt_addcmul, 2U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qm3a, (void**)0) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mt_addcmul, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qm3b, (void**)0) == CUDA_SUCCESS,
              564);
          (void)memcpy(m2a + 0U, &vp0, 8U); (void)memcpy(m2a + 8U, &vp1, 8U);
          (void)memcpy(m2a + 64U * 8U, &tp0, 8U); (void)memcpy(m2a + 65U * 8U, &tp1, 8U);
          (void)memcpy(m2b + 0U, &vp1, 8U); (void)memcpy(m2b + 64U * 8U, &tp1, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_mt_sqrt, 2U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qmsa, (void**)0) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mt_sqrt, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qmsb, (void**)0) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mt_divsl, 2U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qmda, (void**)0) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mt_divsl, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qmdb, (void**)0) == CUDA_SUCCESS,
              564);
          (void)memcpy(m1a + 0U, &tp0, 8U); (void)memcpy(m1a + 8U, &tp1, 8U);
          (void)memcpy(m1b + 0U, &tp1, 8U);
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_mt_add, 2U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qmaa, (void**)0) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mt_add, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qmab, (void**)0) == CUDA_SUCCESS &&
                  cuLaunchKernel(fn_mt_addcdivsl, 2U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qmca, (void**)0) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) == rb,
              564);
          /* Final continuation launch commits fill-i32 + 2 general-fused-adam (<= 3 new arg regs,
             >= 1; fill-i32/t0 may hit argument_cache from check 563). */
          MF_TEST_REQUIRE(
              cuLaunchKernel(fn_mt_addcdivsl, 1U, 1U, 1U, 512U, 1U, 1U, 0U, st122, qmcb, (void**)0) == CUDA_SUCCESS &&
                  cuStreamSynchronize(st122) == CUDA_SUCCESS &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) >=
                      rb + UINT32_C(1) &&
                  atomic_load_explicit(&fixture.argument_register_calls, memory_order_acquire) <=
                      rb + UINT32_C(3) &&
                  mf_test_copy_latest_arg_block(&fixture, &hdr, entries) != 0 &&
                  hdr.entry_count == UINT32_C(16) && entries[9].value == UINT64_C(131072) &&
                  (entries[10].value & UINT64_C(4)) != UINT64_C(0),
              564);
          MF_TEST_REQUIRE(cuMemFree_v2(dt2) == CUDA_SUCCESS &&
                              cuMemFree_v2(dv2) == CUDA_SUCCESS &&
                              cuMemFree_v2(dm2) == CUDA_SUCCESS &&
                              cuMemFree_v2(dg2) == CUDA_SUCCESS &&
                              cuMemFree_v2(dp2) == CUDA_SUCCESS &&
                              cuMemFree_v2(d_sw_ip) == CUDA_SUCCESS &&
                              cuMemFree_v2(d_sw_a) == CUDA_SUCCESS &&
                              cuMemFree_v2(d_act_c) == CUDA_SUCCESS &&
                              cuMemFree_v2(d_act_b) == CUDA_SUCCESS &&
                              cuMemFree_v2(d_act_a) == CUDA_SUCCESS,
                          564);
        }
        MF_TEST_REQUIRE(cuMemFree_v2(d_bet) == CUDA_SUCCESS &&
                            cuMemFree_v2(d_gam) == CUDA_SUCCESS &&
                            cuMemFree_v2(dr_out) == CUDA_SUCCESS &&
                            cuMemFree_v2(dr_in) == CUDA_SUCCESS &&
                            cuMemFree_v2(dt) == CUDA_SUCCESS &&
                            cuMemFree_v2(dv) == CUDA_SUCCESS &&
                            cuMemFree_v2(dm) == CUDA_SUCCESS &&
                            cuMemFree_v2(dg) == CUDA_SUCCESS &&
                            cuMemFree_v2(dp) == CUDA_SUCCESS &&
                            cuLibraryUnload(lib_b132) == CUDA_SUCCESS,
                        563);
      }
    }

    MF_TEST_REQUIRE(cuModuleUnload(mm_bf16_m122) == CUDA_SUCCESS &&
                        cuModuleUnload(mm_f32_m122) == CUDA_SUCCESS &&
                        cuLibraryUnload(b122_lib) == CUDA_SUCCESS &&
                        cuStreamDestroy_v2(st122) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_stage) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_f) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_e) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_d) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_c) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_b) == CUDA_SUCCESS &&
                        cuMemFree_v2(d_a) == CUDA_SUCCESS &&
                        cuCtxDestroy_v2(context) == CUDA_SUCCESS,
                    513);
    transport.negotiated_capabilities = saved_caps122;
    context = (CUcontext)0;
  }

  mf_cuda_provider_test_reset_v1();
  MF_TEST_REQUIRE(setenv("CUDA_VISIBLE_DEVICES", "", 1) == 0 &&
                      mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
                      cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
                      cuDeviceGetCount(&count) == CUDA_SUCCESS && count == 0 &&
                      cuDeviceGet(&device, 0) == CUDA_ERROR_INVALID_DEVICE,
                  85);
  mf_cuda_provider_test_reset_v1();
  MF_TEST_REQUIRE(setenv("CUDA_VISIBLE_DEVICES", "GPU-11121314", 1) == 0 &&
                      mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
                      cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
                      cuDeviceGetCount(&count) == CUDA_SUCCESS && count == 1 &&
                      cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                      cuDeviceGetName(name, (int)sizeof(name), device) == CUDA_SUCCESS &&
                      strcmp(name, "MetaFlux CUDA Test 1") == 0,
                  86);
  mf_cuda_provider_test_reset_v1();
  MF_TEST_REQUIRE(setenv("CUDA_VISIBLE_DEVICES", "9999999999999999999999999999999999999999", 1) ==
                          0 &&
                      mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
                      cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
                      cuDeviceGetCount(&count) == CUDA_SUCCESS && count == 0,
                  90);

  mf_cuda_provider_test_reset_v1();
  MF_TEST_REQUIRE(setenv("CUDA_VISIBLE_DEVICES", "0", 1) == 0 &&
                      mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
                      cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
                      cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                      cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_left, sizeof(left_values)) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_copy, sizeof(left_values)) == CUDA_SUCCESS &&
                      cuStreamCreate(&stream, CU_STREAM_DEFAULT) == CUDA_SUCCESS,
                  103);
  atomic_store_explicit(&fixture.mismatch_next_request, UINT32_C(1), memory_order_release);
  MF_TEST_REQUIRE(cuMemcpyDtoDAsync_v2(device_copy, device_left, sizeof(left_values), stream) ==
                          CUDA_SUCCESS &&
                      cuStreamSynchronize(stream) == CUDA_ERROR_UNKNOWN &&
                      mf_cuda_provider_test_pending_count_v1() == UINT32_C(0),
                  104);

  mf_cuda_provider_test_reset_v1();
  context = (CUcontext)0;
  stream = (CUstream)0;
  device_left = (CUdeviceptr)0;
  device_copy = (CUdeviceptr)0;
  MF_TEST_REQUIRE(mf_cuda_provider_test_install_transport_v1(&transport) == 0 &&
                      cuInit(UINT32_C(0)) == CUDA_SUCCESS &&
                      cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                      cuCtxCreate_v2(&context, UINT32_C(0), device) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_left, sizeof(left_values)) == CUDA_SUCCESS &&
                      cuMemAlloc_v2(&device_copy, sizeof(left_values)) == CUDA_SUCCESS &&
                      cuStreamCreate(&stream, CU_STREAM_DEFAULT) == CUDA_SUCCESS,
                  105);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(1), memory_order_release);
  MF_TEST_REQUIRE(cuMemcpyDtoDAsync_v2(device_copy, device_left, sizeof(left_values), stream) ==
                          CUDA_SUCCESS &&
                      mf_cuda_provider_test_pending_count_v1() == UINT32_C(1),
                  106);
  mf_cuda_provider_test_reset_v1();
  MF_TEST_REQUIRE(mf_cuda_provider_test_pending_count_v1() == UINT32_C(0), 107);
  atomic_store_explicit(&fixture.pause_completions, UINT32_C(0), memory_order_release);
  context = (CUcontext)0;
  stream = (CUstream)0;
  device_left = (CUdeviceptr)0;
  device_copy = (CUdeviceptr)0;

cleanup:
  mf_cuda_provider_test_reset_v1();
  (void)unsetenv("CUDA_VISIBLE_DEVICES");
  (void)unsetenv("METAFLUX_SOCKET");
  if (fixture_created != UINT32_C(0)) {
    mf_test_fixture_destroy(&fixture);
  }
  return (result != 0 && (result & 0xFF) == 0) ? 1 : result;
}
