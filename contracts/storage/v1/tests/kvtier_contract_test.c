#include "metaflux/contracts/storage/storage.h"

#undef NDEBUG
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  assert(sizeof(mf_kv_chunk_req_v1) == 32U);
  assert(sizeof(mf_kv_status_v1) == 64U);
  assert(alignof(mf_kv_status_v1) == 64U);
  assert(sizeof(mf_kv_key_v1) == 32U);

  mf_kv_status_v1 statuses[2];
  memset(statuses, 0, sizeof(statuses));
  assert(((uintptr_t)&statuses[0] & 63U) == 0U);
  assert(((uintptr_t)&statuses[1] - (uintptr_t)&statuses[0]) == 64U);

  mf_nvme_selfcheck_report_v1 report;
  memset(&report, 0, sizeof(report));
  report.struct_size = (uint32_t)sizeof(report);
  report.schema_version = MF_KVTIER_SCHEMA_VERSION;
  report.device.struct_size = (uint32_t)sizeof(report.device);
  report.metrics.struct_size = (uint32_t)sizeof(report.metrics);
  report.config.struct_size = (uint32_t)sizeof(report.config);
  assert(report.config.schema_version == 0U);
  assert(MF_KV_NS_MOE_EXPERT == 2U);

  printf("[PASS] metaflux.contract.kvtier.v1\n");
  return 0;
}
