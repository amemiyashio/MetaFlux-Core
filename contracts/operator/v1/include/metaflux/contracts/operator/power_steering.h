#ifndef METAFLUX_CONTRACTS_OPERATOR_POWER_STEERING_H
#define METAFLUX_CONTRACTS_OPERATOR_POWER_STEERING_H

#include "metaflux/contracts/operator/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mf_power_steering_mode {
  MF_POWER_STEERING_MODE_ACTIVE_POLL = 0,
  MF_POWER_STEERING_MODE_C6_INTERRUPT_WAIT = 1,
  MF_POWER_STEERING_MODE_SMU_BOOST = 2,
} mf_power_steering_mode_t;

typedef struct mf_power_steering_descriptor {
  uint32_t schema_version;
  uint32_t mode;
  float target_package_power_watts;
  uint32_t cpu_sleep_duration_us;
  uint32_t target_gpu_clock_mhz;
  float estimated_gpu_power_budget;

  uint64_t completion_event_handle;
  uint32_t reserved[4];
} mf_power_steering_descriptor_t;

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CONTRACTS_OPERATOR_POWER_STEERING_H */
