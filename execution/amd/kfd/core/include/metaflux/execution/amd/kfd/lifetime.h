#ifndef METAFLUX_EXECUTION_AMD_KFD_LIFETIME_H
#define METAFLUX_EXECUTION_AMD_KFD_LIFETIME_H
#include <stdint.h>
/* Owners provide synchronized snapshots; these rules do not own locks/resources.
 * A generation is admitted only while live. A timeout is never completion proof.
 * Pending work retains mappings, code and argument memory until a valid fence. */
static inline int mf_kfd_owner_admits(uint64_t expected,uint64_t current,
    int active,int closing,int faulted) {
  return expected && expected==current && active && !closing && !faulted;
}
static inline int mf_kfd_completion_verified(int submitted,int completion_present,int64_t value) {
  return submitted && completion_present && value==0;
}
#endif
