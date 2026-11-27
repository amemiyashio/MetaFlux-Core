#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/execution/amd/kfd/core.h"
#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

static int fail_stage, destroyed_readers, destroyed_executables, wait_calls;
static hsa_signal_value_t observed=1, settled=0;
static hsa_status_t agent_info(hsa_agent_t agent,hsa_agent_info_t attribute,void *value) {
  assert(attribute==HSA_AGENT_INFO_DEVICE);
  *(hsa_device_type_t *)value=agent.handle==2 ? HSA_DEVICE_TYPE_GPU : HSA_DEVICE_TYPE_CPU;
  return HSA_STATUS_SUCCESS;
}
static hsa_status_t agents(hsa_status_t (*visit)(hsa_agent_t,void *),void *data) {
  hsa_status_t status=visit((hsa_agent_t){1},data);
  return status==HSA_STATUS_SUCCESS ? visit((hsa_agent_t){2},data) : status;
}
static hsa_status_t region_info(hsa_region_t region,hsa_region_info_t attribute,void *value) {
  if (attribute==HSA_REGION_INFO_SEGMENT) *(hsa_region_segment_t *)value=HSA_REGION_SEGMENT_GLOBAL;
  else if (attribute==HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED) *(bool *)value=true;
  else if (attribute==HSA_REGION_INFO_GLOBAL_FLAGS)
    *(uint32_t *)value=region.handle==12 ? HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED :
      HSA_REGION_GLOBAL_FLAG_FINE_GRAINED | (region.handle==11 ? HSA_REGION_GLOBAL_FLAG_KERNARG : 0U);
  else return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  return HSA_STATUS_SUCCESS;
}
static hsa_status_t regions(hsa_agent_t agent,hsa_status_t (*visit)(hsa_region_t,void *),void *data) {
  assert(agent.handle==2);
  for (uint64_t i=10;i<=12;++i) {
    hsa_status_t status=visit((hsa_region_t){i},data);
    if (status!=HSA_STATUS_SUCCESS) return status;
  }
  return HSA_STATUS_SUCCESS;
}
static hsa_status_t allocate(hsa_region_t region,size_t size,void **pointer) {
  assert(region.handle==10);
  *pointer=malloc(size);
  if (!*pointer) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  memset(*pointer,0xa5,size);
  return HSA_STATUS_SUCCESS;
}
static hsa_status_t release(void *pointer) { free(pointer); return HSA_STATUS_SUCCESS; }
static hsa_status_t reader_create(const void *data,size_t size,hsa_code_object_reader_t *reader) {
  assert(data && size==4);
  if (fail_stage==1) return HSA_STATUS_ERROR;
  reader->handle=7;return HSA_STATUS_SUCCESS;
}
static hsa_status_t reader_destroy(hsa_code_object_reader_t reader) {
  assert(reader.handle==7);++destroyed_readers;return HSA_STATUS_SUCCESS;
}
static hsa_status_t executable_create(hsa_profile_t profile,hsa_default_float_rounding_mode_t mode,
    const char *options,hsa_executable_t *executable) {
  (void)profile;(void)mode;(void)options;
  if (fail_stage==2) return HSA_STATUS_ERROR;
  executable->handle=8;return HSA_STATUS_SUCCESS;
}
static hsa_status_t executable_destroy(hsa_executable_t executable) {
  assert(executable.handle==8);++destroyed_executables;return HSA_STATUS_SUCCESS;
}
static hsa_status_t load(hsa_executable_t executable,hsa_agent_t agent,hsa_code_object_reader_t reader,
    const char *options,hsa_loaded_code_object_t *loaded) {
  (void)options;(void)loaded;assert(executable.handle==8 && agent.handle==2 && reader.handle==7);
  return fail_stage==3 ? HSA_STATUS_ERROR : HSA_STATUS_SUCCESS;
}
static hsa_status_t freeze(hsa_executable_t executable,const char *options) {
  (void)options;assert(executable.handle==8);
  return fail_stage==4 ? HSA_STATUS_ERROR : HSA_STATUS_SUCCESS;
}
static hsa_signal_value_t signal_load(hsa_signal_t signal) { assert(signal.handle==9);return observed; }
static hsa_signal_value_t signal_wait(hsa_signal_t signal,hsa_signal_condition_t condition,
    hsa_signal_value_t expected,uint64_t timeout,hsa_wait_state_t state) {
  (void)condition;(void)expected;(void)state;assert(signal.handle==9 && timeout==123);
  ++wait_calls;return settled;
}
static const mf_kfd_hsa_api api={agents,agent_info,regions,region_info,allocate,release,
  reader_create,reader_destroy,executable_create,executable_destroy,load,freeze,signal_load,signal_wait};

enum { PRODUCERS=4, PER_PRODUCER=1000 };
static volatile uint64_t write_id,read_id;
static uint64_t tickets[PRODUCERS][PER_PRODUCER];
static void *producer(void *argument) {
  size_t id=(size_t)(uintptr_t)argument;
  for (size_t i=0;i<PER_PRODUCER;++i)
    assert(mf_kfd_aql_reserve(&write_id,&read_id,8192,3,0,&tickets[id][i]));
  return NULL;
}
int main(void) {
  hsa_agent_t agent={0};assert(mf_kfd_find_gpu(&api,&agent)==HSA_STATUS_SUCCESS && agent.handle==2);
  mf_kfd_regions found;
  assert(mf_kfd_find_regions(&api,agent,&found)==HSA_STATUS_SUCCESS);
  assert(found.fine.handle==10 && found.coarse.handle==12 && found.kernarg.handle==11 && found.fine_kernarg.handle==11);
  void *pointer=NULL;
  assert(mf_kfd_allocate(&api,found.fine,128,1,&pointer)==HSA_STATUS_SUCCESS);
  for (size_t i=0;i<128;++i) assert(((unsigned char *)pointer)[i]==0);
  release(pointer);pointer=(void *)(uintptr_t)1;
  assert(mf_kfd_allocate(&api,found.fine,0,1,&pointer)!=HSA_STATUS_SUCCESS && pointer==NULL);
  for (fail_stage=1;fail_stage<=4;++fail_stage) {
    mf_kfd_code_object object;
    destroyed_executables=destroyed_readers=0;
    assert(mf_kfd_code_open(&api,agent,"ELF!",4,&object)!=HSA_STATUS_SUCCESS);
    assert(!object.reader.handle && !object.executable.handle);
    assert(destroyed_readers==(fail_stage>=2) && destroyed_executables==(fail_stage>=3));
    mf_kfd_code_close(&api,&object);
    assert(destroyed_readers==(fail_stage>=2) && destroyed_executables==(fail_stage>=3));
  }
  fail_stage=0;mf_kfd_code_object object;
  assert(mf_kfd_code_open(&api,agent,"ELF!",4,&object)==HSA_STATUS_SUCCESS);
  mf_kfd_code_close(&api,&object);assert(!object.reader.handle && !object.executable.handle);
  pthread_t threads[PRODUCERS];
  for (size_t i=0;i<PRODUCERS;++i) assert(!pthread_create(&threads[i],NULL,producer,(void *)(uintptr_t)i));
  bool seen[PRODUCERS*PER_PRODUCER]={false};
  for (size_t i=0;i<PRODUCERS;++i) {
    assert(!pthread_join(threads[i],NULL));
    for (size_t j=0;j<PER_PRODUCER;++j) {
      uint64_t index=tickets[i][j];assert(index<PRODUCERS*PER_PRODUCER && !seen[index]);seen[index]=true;
    }
  }
  for (size_t i=0;i<PRODUCERS*PER_PRODUCER;++i) assert(seen[i]);
  uint64_t index=999;write_id=64;read_id=0;
  assert(!mf_kfd_aql_reserve(&write_id,&read_id,64,3,0,&index) && write_id==64 && index==999);
  hsa_kernel_dispatch_packet_t packet;
  memset(&packet,0xa5,sizeof(packet));
  mf_kfd_dispatch dispatch={.kernel_object=37,.kernarg_address=64,.completion_signal=9,
      .grid={256,2,1},.block={256,1,1},.group_segment_size=2048};
  mf_kfd_aql_prepare(&packet,&dispatch);
  assert(packet.header==HSA_PACKET_TYPE_INVALID && packet.setup==2 && packet.kernel_object==37);
  assert(packet.group_segment_size==2048 && packet.private_segment_size==0 && packet.completion_signal.handle==9);
  mf_kfd_aql_publish(&packet,0x1512);assert(__atomic_load_n(&packet.header,__ATOMIC_ACQUIRE)==0x1512);
  observed=0;wait_calls=0;
  assert(mf_kfd_signal_wait(&api,(hsa_signal_t){9},HSA_SIGNAL_CONDITION_EQ,0,3,123,HSA_WAIT_STATE_BLOCKED)==0 && !wait_calls);
  observed=1;settled=0;
  assert(mf_kfd_signal_wait(&api,(hsa_signal_t){9},HSA_SIGNAL_CONDITION_EQ,0,3,123,HSA_WAIT_STATE_BLOCKED)==0 && wait_calls==1);
  settled=1;
  assert(mf_kfd_signal_wait(&api,(hsa_signal_t){9},HSA_SIGNAL_CONDITION_LT,1,3,123,HSA_WAIT_STATE_ACTIVE)==1 && wait_calls==2);
  return 0;
}
