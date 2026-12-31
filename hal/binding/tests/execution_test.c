#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/hal/binding/execution.h"
#include "metaflux/hal/binding/queue.h"
#include <assert.h>
#include <string.h>

static uint64_t generation=1;
static unsigned submissions,waits;
static int fail_submit,fail_wait,replace_during_wait;
static int output;
static struct arguments { int a,b; } pending;
static uint64_t current_generation(mf_backend_instance_v1 instance) {
  assert(instance==1);return generation;
}
static mf_backend_status_v1 submit(mf_backend_instance_v1 instance,mf_backend_queue_v1 queue,
    const mf_backend_launch_v1* launch,mf_backend_event_v1 event) {
  assert(instance==1 && queue==1 && event==7 && launch->kernel_id==9);
  ++submissions;
  if (fail_submit) return MF_BACKEND_BUSY;
  assert(launch->argument_size==sizeof(pending));
  memcpy(&pending,launch->argument_bytes,sizeof(pending));
  return MF_BACKEND_SUCCESS;
}
static mf_backend_status_v1 wait_event(mf_backend_instance_v1 instance,mf_backend_event_v1 event,
    uint64_t timeout_ns) {
  assert(instance==1 && (event==7 || event==8) && timeout_ns==100);
  ++waits;
  if (fail_wait) return MF_BACKEND_TIMEOUT;
  output=pending.a+pending.b;
  if (replace_during_wait) ++generation;
  return MF_BACKEND_SUCCESS;
}
int main(void) {
  assert(mf_queue_flush()); /* A graph containing only CPU/view nodes has no work. */
  mf_backend_api_v1 api={0};
  api.header=(mf_backend_api_header_v1){MF_BACKEND_ABI_VERSION_1,sizeof(api),
      MF_BACKEND_CAP_LAUNCH|MF_BACKEND_CAP_EVENTS,0};
  api.submit=submit;api.wait_event=wait_event;
  mf_backend_binding_v1 binding={sizeof(binding),MF_BACKEND_TARGET_CPU,&api,1,1,1,1,current_generation};
  mf_runtime_execution context;
  assert(mf_runtime_execution_bind(&context,&binding)==MF_BACKEND_SUCCESS);
  struct arguments input={17,25};
  mf_backend_launch_v1 launch={0};
  launch.struct_size=sizeof(launch);launch.module=1;launch.kernel_id=9;
  launch.argument_bytes=(const uint8_t*)&input;launch.argument_size=sizeof(input);
  for (unsigned i=0;i<3;++i) launch.grid[i]=launch.block[i]=1;
  assert(mf_runtime_submit(&context,&launch,7)==MF_BACKEND_SUCCESS);
  assert(context.submitted==1 && !context.completed && output==0);
  fail_wait=1;
  assert(mf_runtime_wait(&context,7,100)==MF_BACKEND_TIMEOUT && !context.completed);
  fail_wait=0;
  assert(mf_runtime_wait(&context,7,100)==MF_BACKEND_SUCCESS && context.completed==1 && output==42);
  assert(mf_runtime_wait(&context,8,100)==MF_BACKEND_SUCCESS && context.completed==1);
  fail_submit=1;
  assert(mf_runtime_submit(&context,&launch,7)==MF_BACKEND_BUSY && context.submitted==1);
  fail_submit=0;
  const unsigned before=submissions;
  launch.block[0]=UINT32_C(65536);
  assert(mf_runtime_submit(&context,&launch,7)==MF_BACKEND_INVALID_ARGUMENT && submissions==before);
  launch.block[0]=1;
  launch.flags=UINT32_C(0x80000000);
  assert(mf_runtime_submit(&context,&launch,7)==MF_BACKEND_INVALID_ARGUMENT);
  launch.flags=0;
  mf_runtime_resource resource={4,1};
  assert(mf_runtime_resource_validate(&context,&resource)==MF_BACKEND_SUCCESS);
  resource.generation=2;
  assert(mf_runtime_resource_validate(&context,&resource)==MF_BACKEND_DEVICE_LOST);
  ++generation;
  assert(mf_runtime_submit(&context,&launch,7)==MF_BACKEND_DEVICE_LOST && submissions==before);
  assert(mf_runtime_wait(&context,7,100)==MF_BACKEND_DEVICE_LOST);
  binding.generation=generation;
  assert(mf_runtime_execution_bind(&context,&binding)==MF_BACKEND_SUCCESS);
  assert(mf_runtime_submit(&context,&launch,7)==MF_BACKEND_SUCCESS);
  replace_during_wait=1;
  assert(mf_runtime_wait(&context,7,100)==MF_BACKEND_DEVICE_LOST && !context.completed);
  replace_during_wait=0;
  binding.generation=generation;
  assert(mf_runtime_execution_bind(&context,&binding)==MF_BACKEND_SUCCESS);
  mf_runtime_execution_invalidate(&context);
  assert(mf_runtime_submit(&context,&launch,7)==MF_BACKEND_DEVICE_LOST);
  assert(mf_queue_bind(&binding,1024));
  ++generation;
  assert(!mf_queue_flush());
  assert(!mf_queue_bind(&binding,1024));
  binding.target=0;
  assert(mf_runtime_execution_bind(&context,&binding)==MF_BACKEND_INVALID_ARGUMENT);
  assert(waits==4);
  return 0;
}
