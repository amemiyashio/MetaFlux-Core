static uint64_t bridge_monotonic_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int bridge_signal_matches(hsa_signal_value_t val, hsa_signal_condition_t condition,
                                 hsa_signal_value_t expected) {
  switch (condition) {
    case HSA_SIGNAL_CONDITION_EQ: return val == expected;
    case HSA_SIGNAL_CONDITION_NE: return val != expected;
    case HSA_SIGNAL_CONDITION_LT: return val < expected;
    case HSA_SIGNAL_CONDITION_GTE: return val >= expected;
    default: return 0;
  }
}

static hsa_signal_value_t mf_kfd_bridge_shared_signal_wait(hsa_signal_t signal, hsa_signal_condition_t condition,
    hsa_signal_value_t expected, uint64_t timeout, hsa_wait_state_t state) {
  const mf_kfd_hsa_api api = mf_kfd_bridge_shared_api();
  const uint32_t spins = __atomic_load_n(&g_kfd.wait_spin_iters, __ATOMIC_RELAXED);
  hsa_signal_value_t val = mf_kfd_signal_wait(&api, signal, condition, expected, spins, timeout, state);
  if (state != HSA_WAIT_STATE_BLOCKED || timeout == 0 || bridge_signal_matches(val, condition, expected)) {
    return val;
  }
  const uint64_t start_ns = bridge_monotonic_ns();
  while (!bridge_signal_matches(val, condition, expected)) {
    const uint64_t now_ns = bridge_monotonic_ns();
    const uint64_t elapsed = now_ns > start_ns ? (now_ns - start_ns) : 0ULL;
    if (elapsed >= timeout) {
      break;
    }
    val = mf_kfd_signal_wait(&api, signal, condition, expected, 0, timeout - elapsed, state);
  }
  return val;
}

int mf_kfd_bridge_test_create_signal(uint32_t initial_value, uint64_t* out_signal_handle) {
  if (!g_kfd.fn.signal_create || !out_signal_handle) return -1;
  hsa_signal_t sig = {0};
  if (g_kfd.fn.signal_create((hsa_signal_value_t)initial_value, 0, NULL, &sig) != HSA_STATUS_SUCCESS) {
    return -1;
  }
  *out_signal_handle = sig.handle;
  return 0;
}

void mf_kfd_bridge_test_set_signal(uint64_t signal_handle, int64_t value) {
  if (!g_kfd.fn.signal_store_screlease || signal_handle == 0) return;
  hsa_signal_t sig = {signal_handle};
  g_kfd.fn.signal_store_screlease(sig, (hsa_signal_value_t)value);
}

int64_t mf_kfd_bridge_test_load_signal(uint64_t signal_handle) {
  if (!g_kfd.fn.signal_load_scacquire || signal_handle == 0) return -1;
  hsa_signal_t sig = {signal_handle};
  return (int64_t)g_kfd.fn.signal_load_scacquire(sig);
}

void mf_kfd_bridge_test_destroy_signal(uint64_t signal_handle) {
  if (!g_kfd.fn.signal_destroy || signal_handle == 0) return;
  hsa_signal_t sig = {signal_handle};
  g_kfd.fn.signal_destroy(sig);
}

int mf_kfd_bridge_test_submit_barrier_gate(uint64_t gate_signal_handle) {
  if (gate_signal_handle == 0) {
    return -1;
  }

  uint64_t my_session = __atomic_load_n(&g_kfd.session_id, __ATOMIC_ACQUIRE);
  if (my_session == 0 ||
      !__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE) ||
      g_kfd.hsa_queue == NULL || g_kfd.queue_hw == NULL || g_kfd.ring_packets == NULL) {
    return -1;
  }

  __atomic_fetch_add(&g_kfd.active_producers, 1U, __ATOMIC_ACQ_REL);

  if (__atomic_load_n(&g_kfd.session_id, __ATOMIC_ACQUIRE) != my_session ||
      !__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE) ||
      g_kfd.hsa_queue == NULL || g_kfd.queue_hw == NULL || g_kfd.ring_packets == NULL) {
    if (__atomic_sub_fetch(&g_kfd.active_producers, 1U, __ATOMIC_ACQ_REL) == 0) {
      pthread_mutex_lock(&g_kfd.producer_mutex);
      pthread_cond_broadcast(&g_kfd.producer_cond);
      pthread_mutex_unlock(&g_kfd.producer_mutex);
    }
    return -1;
  }

#define BARRIER_RETURN(ret_val) do { \
  int _b_ret = (ret_val); \
  if (__atomic_sub_fetch(&g_kfd.active_producers, 1U, __ATOMIC_ACQ_REL) == 0) { \
    pthread_mutex_lock(&g_kfd.producer_mutex); \
    pthread_cond_broadcast(&g_kfd.producer_cond); \
    pthread_mutex_unlock(&g_kfd.producer_mutex); \
  } \
  return _b_ret; \
} while (0)

  uint64_t current_write = __atomic_load_n(&g_kfd.queue_hw->write_dispatch_id, __ATOMIC_ACQUIRE);
  uint32_t ring_spins = 0;
  uint64_t index = 0;
  while (1) {
    uint64_t current_read = __atomic_load_n(&g_kfd.queue_hw->read_dispatch_id, __ATOMIC_ACQUIRE);
    if (current_write - current_read >= (uint64_t)g_kfd.ring_packet_count) {
      if (++ring_spins > 20000000) {
        __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
        BARRIER_RETURN(-1);
      }
      if ((ring_spins & 0x7F) == 0) {
        sched_yield();
      } else {
        __builtin_ia32_pause();
      }
      current_write = __atomic_load_n(&g_kfd.queue_hw->write_dispatch_id, __ATOMIC_ACQUIRE);
      continue;
    }
    if (__atomic_compare_exchange_n(&g_kfd.queue_hw->write_dispatch_id, &current_write,
                                    current_write + 1U, 0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
      index = current_write;
      break;
    }
  }
  const uint32_t ring_idx = (uint32_t)(index % g_kfd.ring_packet_count);
  AqlBarrierPacket* pkt = (AqlBarrierPacket*)&g_kfd.ring_packets[ring_idx];
  __atomic_store_n(&pkt->header, (uint16_t)AQL_PACKET_TYPE_INVALID, __ATOMIC_RELEASE);
  pkt->reserved0 = 0;
  pkt->reserved1 = 0;
  pkt->dep_signal[0] = gate_signal_handle;
  pkt->dep_signal[1] = 0;
  pkt->dep_signal[2] = 0;
  pkt->dep_signal[3] = 0;
  pkt->dep_signal[4] = 0;
  pkt->reserved2 = 0;
  pkt->completion_signal = 0;

  const uint16_t header = (uint16_t)((AQL_PACKET_TYPE_BARRIER_AND & 0x00FF) |
                                     AQL_HEADER_BARRIER_BIT |
                                     AQL_HEADER_SCACQUIRE_SYSTEM |
                                     AQL_HEADER_SCRELEASE_SYSTEM);
  mf_kfd_aql_publish(pkt, header);
  g_kfd.fn.signal_store_screlease(g_kfd.hsa_queue->doorbell_signal, (int64_t)index);

  const uint64_t barrier_ticket = index + 1U;
  if (g_kfd.signal_pool_count > 0) {
    const uint32_t slot = (uint32_t)((barrier_ticket - 1U) % g_kfd.signal_pool_count);
    __atomic_store_n(&g_kfd.signal_slots[slot].assigned_ticket, barrier_ticket, __ATOMIC_RELEASE);
    __atomic_store_n(&g_kfd.signal_slots[slot].completed_ticket, barrier_ticket, __ATOMIC_RELEASE);
  }
  uint64_t cur_sub = __atomic_load_n(&g_kfd.highest_submitted_ticket, __ATOMIC_ACQUIRE);
  while (barrier_ticket > cur_sub &&
         !__atomic_compare_exchange_n(&g_kfd.highest_submitted_ticket, &cur_sub, barrier_ticket,
                                      0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
  uint64_t cur_low = barrier_ticket;
  __atomic_compare_exchange_n(&g_kfd.lowest_uncompleted_ticket, &cur_low, barrier_ticket + 1U,
                              0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE);
  BARRIER_RETURN(0);
#undef BARRIER_RETURN
}


uint64_t mf_kfd_bridge_launch_kernel(uint64_t kernel,const void* args,size_t bytes,
    uint32_t gx,uint32_t gy,uint32_t gz,uint16_t bx,uint16_t by,uint16_t bz,
    uint32_t lds,int wait) {
  return mf_kfd_bridge_launch_bound(0,kernel,args,bytes,gx,gy,gz,bx,by,bz,lds,wait);
}

uint64_t mf_kfd_bridge_launch_bound(uint64_t expected_generation,
    uint64_t kernel_object,
    const void* kernarg_data, size_t kernarg_size,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint16_t block_x, uint16_t block_y, uint16_t block_z,
    uint32_t group_segment_size,
    int wait_completion) {
  return mf_kfd_bridge_launch_bound_flags(expected_generation, kernel_object,
      kernarg_data, kernarg_size, grid_x, grid_y, grid_z,
      block_x, block_y, block_z, group_segment_size, wait_completion, 0U);
}

uint64_t mf_kfd_bridge_launch_bound_flags(uint64_t expected_generation,
    uint64_t kernel_object,
    const void* kernarg_data, size_t kernarg_size,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint16_t block_x, uint16_t block_y, uint16_t block_z,
    uint32_t group_segment_size,
    int wait_completion, uint32_t launch_flags) {
  /* Fast sanity and bounds validation before admission or registration */
  if (kernel_object == 0) return 0;
  if ((kernarg_data == NULL && kernarg_size > 0) ||
      (kernarg_data != NULL && kernarg_size == 0)) {
    return 0;
  }
  if (kernarg_size > SIZE_MAX - 15U) {
    return 0;
  }
  const uint64_t max_usable_karg = KFD_KERNARG_RING_SIZE - 4096U;
  const size_t aligned_karg = (kernarg_size + 15U) & ~15U;
  if (kernarg_size > max_usable_karg || aligned_karg > max_usable_karg) {
    return 0;
  }

  /* Step 1: Initial admission check & capture session ID */
  uint64_t my_session = __atomic_load_n(&g_kfd.session_id, __ATOMIC_ACQUIRE);
  if ((expected_generation && expected_generation != my_session) || my_session == 0 ||
      !__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.initializing, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE) ||
      g_kfd.hsa_queue == NULL || g_kfd.queue_hw == NULL) {
    return 0;
  }

  /* Pre-admission pause hook: between initial admission pass and active producer registration */
  if (g_kfd.test_launch_pre_admission_pause_hook) {
    g_kfd.test_launch_pre_admission_pause_hook(g_kfd.test_launch_pre_admission_user_data);
  }

  /* Step 2: In-flight registration */
  __atomic_fetch_add(&g_kfd.active_producers, 1U, __ATOMIC_ACQ_REL);

#define LAUNCH_RETURN(ret_val) do { \
  if (__atomic_sub_fetch(&g_kfd.active_producers, 1U, __ATOMIC_SEQ_CST) == 0 && \
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_SEQ_CST)) { \
    pthread_mutex_lock(&g_kfd.producer_mutex); \
    pthread_cond_broadcast(&g_kfd.producer_cond); \
    pthread_mutex_unlock(&g_kfd.producer_mutex); \
  } \
  return (ret_val); \
} while (0)

  /* Step 3: Atomic re-verification of session identity & lifecycle under registration */
  if (__atomic_load_n(&g_kfd.session_id, __ATOMIC_ACQUIRE) != my_session ||
      !__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.initializing, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE) ||
      g_kfd.hsa_queue == NULL || g_kfd.queue_hw == NULL) {
    LAUNCH_RETURN(0);
  }

  if (g_kfd.test_producer_pause_hook) {
    g_kfd.test_producer_pause_hook(g_kfd.test_producer_pause_user_data);
  }

  /* Step 1: Allocate slot in kernarg ring BEFORE reserving queue slot.
   * This completely prevents circular wait / deadlock: a thread waiting on
   * kernarg wrap never holds an unwritten hardware queue slot. */
  uint64_t karg_gpu_va = 0;
  const int has_kernarg = (kernarg_data != NULL && kernarg_size > 0 && g_kfd.kernarg_cpu != NULL);
  if (has_kernarg) {
    const uint64_t max_off = max_usable_karg;

    pthread_mutex_lock(&g_kfd.kernarg_mutex);
    if (g_kfd.kernarg_offset + aligned_karg > max_off) {
      /* Kernarg ring full: wait for all prior allocated dispatches to ring their doorbells,
       * then synchronize with the GPU before wrapping to offset 0.
       * All concurrent producers are held by g_kfd.kernarg_mutex so none can overwrite
       * the wrapped region until sync succeeds. */
      uint32_t drain_spins = 0;
      while (__atomic_load_n(&g_kfd.kernarg_in_flight_allocations, __ATOMIC_ACQUIRE) > 0) {
        if (++drain_spins > 50000000) {
          __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
          pthread_mutex_unlock(&g_kfd.kernarg_mutex);
          LAUNCH_RETURN(0);
        }
        if ((drain_spins & 0x7F) == 0) {
          sched_yield();
        } else {
          __builtin_ia32_pause();
        }
      }
      if (mf_kfd_bridge_sync() != 0) {
        __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_kfd.kernarg_mutex);
        LAUNCH_RETURN(0);
      }
      g_kfd.kernarg_offset = 0;
      __atomic_fetch_add(&g_kfd.kernarg_wrap_events, 1U, __ATOMIC_RELEASE);
    }
    const uint64_t off = g_kfd.kernarg_offset;
    g_kfd.kernarg_offset += aligned_karg;
    __atomic_fetch_add(&g_kfd.kernarg_total_allocated_bytes, (uint64_t)aligned_karg, __ATOMIC_RELEASE);
    karg_gpu_va = g_kfd.kernarg_gpu_va + off;
    __atomic_fetch_add(&g_kfd.kernarg_in_flight_allocations, 1U, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_kfd.kernarg_mutex);
    memcpy((char*)g_kfd.kernarg_cpu + off, kernarg_data, kernarg_size);
  }

  uint64_t index = 0;
  if (!mf_kfd_aql_reserve(&g_kfd.queue_hw->write_dispatch_id, &g_kfd.queue_hw->read_dispatch_id,
                          g_kfd.ring_packet_count, 50000000, 128, &index)) {
    __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
    if (has_kernarg) __atomic_fetch_sub(&g_kfd.kernarg_in_flight_allocations, 1U, __ATOMIC_RELEASE);
    LAUNCH_RETURN(0);
  }
  const uint32_t slot = (uint32_t)(index % g_kfd.ring_packet_count);

  if (g_kfd.test_post_queue_reserve_hook) {
    g_kfd.test_post_queue_reserve_hook(index, g_kfd.test_post_queue_reserve_user_data);
  }

  /* Ticket is deterministically derived from index + 1U to guarantee
   * strict identical ordering between queue slots and signal tickets. */
  const uint64_t my_ticket = index + 1U;
  __atomic_store_n(&g_kfd.dispatch_ticket, my_ticket, __ATOMIC_RELEASE);

  const uint32_t wg_x = block_x > 0 ? (uint32_t)block_x : 1U;
  const uint32_t wg_y = block_y > 0 ? (uint32_t)block_y : 1U;
  const uint32_t wg_z = block_z > 0 ? (uint32_t)block_z : 1U;

  uint32_t aql_grid_x = grid_x > 0 ? grid_x : 1U;
  if (aql_grid_x < wg_x || (aql_grid_x % wg_x != 0)) {
    aql_grid_x *= wg_x;
  }
  uint32_t aql_grid_y = grid_y > 0 ? grid_y : 1U;
  if (block_y > 1 && (aql_grid_y < wg_y || (aql_grid_y % wg_y != 0))) {
    aql_grid_y *= wg_y;
  }
  uint32_t aql_grid_z = grid_z > 0 ? grid_z : 1U;
  if (block_z > 1 && (aql_grid_z < wg_z || (aql_grid_z % wg_z != 0))) {
    aql_grid_z *= wg_z;
  }

  AqlKernelDispatchPacket* pkt = &g_kfd.ring_packets[slot];
  mf_kfd_dispatch dispatch = {0};
  dispatch.kernel_object = kernel_object;
  dispatch.kernarg_address = karg_gpu_va;
  dispatch.grid[0] = aql_grid_x; dispatch.grid[1] = aql_grid_y; dispatch.grid[2] = aql_grid_z;
  dispatch.block[0] = (uint16_t)wg_x; dispatch.block[1] = (uint16_t)wg_y; dispatch.block[2] = (uint16_t)wg_z;
  dispatch.group_segment_size = group_segment_size;
  mf_kfd_aql_prepare(pkt, &dispatch);

  const uint32_t slot_idx = (uint32_t)((my_ticket - 1U) % g_kfd.signal_pool_count);
  const hsa_signal_t completion = g_kfd.signal_slots[slot_idx].signal;
  const int no_completion = (launch_flags & MF_BACKEND_LAUNCH_NO_COMPLETION) != 0 &&
                            !wait_completion &&
                            !g_kfd.test_pre_assign_hook &&
                            !g_kfd.test_slot_wait_hook &&
                            !g_kfd.test_gpu_gate_hook;

  if (my_ticket > g_kfd.signal_pool_count) {
    const uint64_t prev_ticket = my_ticket - g_kfd.signal_pool_count;
    if (__atomic_load_n(&g_kfd.signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE) < prev_ticket) {
      const uint64_t db_now = __atomic_load_n(&g_kfd.last_doorbell_ticket, __ATOMIC_ACQUIRE);
      if (prev_ticket > db_now) {
        g_kfd.fn.signal_store_screlease(g_kfd.hsa_queue->doorbell_signal, (int64_t)(prev_ticket - 1U));
        uint64_t cur_db = db_now;
        while (prev_ticket > cur_db &&
               !__atomic_compare_exchange_n(&g_kfd.last_doorbell_ticket, &cur_db, prev_ticket,
                                            0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
      }

      if (g_kfd.test_slot_wait_hook) {
        g_kfd.test_slot_wait_hook(my_ticket, prev_ticket, g_kfd.test_slot_wait_user_data);
      }

      /* Step 1: Wait until prev_ticket is genuinely assigned to this slot.
       * Prevents observing an unreset signal (value 0 from a 2-generations-prior dispatch)
       * as proof of prev_ticket completion. */
      uint32_t assign_spins = 0;
      while (__atomic_load_n(&g_kfd.signal_slots[slot_idx].assigned_ticket, __ATOMIC_ACQUIRE) < prev_ticket) {
        if (__atomic_load_n(&g_kfd.signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE) >= prev_ticket) {
          break;
        }
        if (++assign_spins > 20000000) {
          __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
          if (has_kernarg) {
            __atomic_fetch_sub(&g_kfd.kernarg_in_flight_allocations, 1U, __ATOMIC_RELEASE);
          }
          LAUNCH_RETURN(0);
        }
        if ((assign_spins & 0x7F) == 0) {
          sched_yield();
        } else {
          __builtin_ia32_pause();
        }
      }

      if (__atomic_load_n(&g_kfd.signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE) < prev_ticket &&
          __atomic_load_n(&g_kfd.signal_slots[slot_idx].no_completion_ticket, __ATOMIC_ACQUIRE) >= prev_ticket) {
        if (mf_kfd_bridge_internal_sync_ticket_locked(prev_ticket) != 0) {
          __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
          if (has_kernarg) {
            __atomic_fetch_sub(&g_kfd.kernarg_in_flight_allocations, 1U, __ATOMIC_RELEASE);
          }
          LAUNCH_RETURN(0);
        }
      }

      /* Step 2: Now that prev_ticket has reset the signal to 1 and assigned the slot,
       * wait for prev_ticket to genuinely finish execution on GPU. */
      uint32_t sig_spins = 0;
      while (__atomic_load_n(&g_kfd.signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE) < prev_ticket) {
        if (mf_kfd_bridge_completion_ok(1,completion.handle!=0,g_kfd.fn.signal_load_scacquire(completion))) {
          uint64_t cur_c = __atomic_load_n(&g_kfd.signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE);
          while (prev_ticket > cur_c &&
                 !__atomic_compare_exchange_n(&g_kfd.signal_slots[slot_idx].completed_ticket, &cur_c, prev_ticket,
                                              0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
          break;
        }
        if (++sig_spins > 100000) {
          const hsa_wait_state_t wrap_wait =
              (__atomic_load_n(&g_kfd.wait_active_poll, __ATOMIC_RELAXED) != 0U)
                  ? HSA_WAIT_STATE_ACTIVE
                  : HSA_WAIT_STATE_BLOCKED;
          const hsa_signal_value_t settled = mf_kfd_bridge_shared_signal_wait(
              completion, HSA_SIGNAL_CONDITION_LT, 1, 5000000000ULL, wrap_wait);
          if (!mf_kfd_bridge_completion_ok(1,completion.handle!=0,settled)) {
            __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
            if (has_kernarg) {
              __atomic_fetch_sub(&g_kfd.kernarg_in_flight_allocations, 1U, __ATOMIC_RELEASE);
            }
            LAUNCH_RETURN(0);
          }
          uint64_t cur_c = __atomic_load_n(&g_kfd.signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE);
          while (prev_ticket > cur_c &&
                 !__atomic_compare_exchange_n(&g_kfd.signal_slots[slot_idx].completed_ticket, &cur_c, prev_ticket,
                                              0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
          break;
        }
        if ((sig_spins & 0x7F) == 0) {
          sched_yield();
        } else {
          __builtin_ia32_pause();
        }
      }
    }
  }

  if (launch_flags & MF_BACKEND_LAUNCH_NO_BARRIER) {
    __atomic_store_n(&g_kfd.signal_slots[slot_idx].no_barrier_ticket, my_ticket, __ATOMIC_RELEASE);
  }
  if (no_completion) {
    pkt->completion_signal = 0ULL;
    __atomic_store_n(&g_kfd.signal_slots[slot_idx].no_completion_ticket, my_ticket, __ATOMIC_RELEASE);
    __atomic_store_n(&g_kfd.signal_slots[slot_idx].assigned_ticket, my_ticket, __ATOMIC_RELEASE);
  } else {
    pkt->completion_signal = completion.handle;
    if (g_kfd.test_pre_assign_hook) {
      g_kfd.test_pre_assign_hook(my_ticket, g_kfd.test_pre_assign_user_data);
    }
    /* Reset the signal while the packet is still invalid, before publication. */
    g_kfd.fn.signal_store_screlease(completion, 1);
    /* Mark slot as assigned to my_ticket AFTER resetting the signal */
    __atomic_store_n(&g_kfd.signal_slots[slot_idx].assigned_ticket, my_ticket, __ATOMIC_RELEASE);
  }

  uint16_t scope_bits = (launch_flags & MF_BACKEND_LAUNCH_AGENT_COHERENCE)
      ? (uint16_t)(AQL_HEADER_SCACQUIRE_AGENT | AQL_HEADER_SCRELEASE_AGENT)
      : (uint16_t)(AQL_HEADER_SCACQUIRE_SYSTEM | AQL_HEADER_SCRELEASE_SYSTEM);
  if (__atomic_load_n(&g_kfd.need_system_acquire, __ATOMIC_ACQUIRE) &&
      __atomic_exchange_n(&g_kfd.need_system_acquire, 0, __ATOMIC_ACQ_REL)) {
    scope_bits = (uint16_t)((scope_bits & ~(uint16_t)(3U << 9)) | AQL_HEADER_SCACQUIRE_SYSTEM);
  }
  const uint16_t barrier_bit = (launch_flags & MF_BACKEND_LAUNCH_NO_BARRIER)
      ? (uint16_t)0U
      : (uint16_t)AQL_HEADER_BARRIER_BIT;
  const uint16_t header = (uint16_t)((AQL_PACKET_TYPE_KERNEL_DISPATCH & 0x00FF) |
                                     barrier_bit |
                                     scope_bits);

  mf_kfd_aql_publish(pkt, header);

  /* Record highest submitted ticket BEFORE doorbell / releasing kernarg reservation. */
  uint64_t cur_sub = __atomic_load_n(&g_kfd.highest_submitted_ticket, __ATOMIC_ACQUIRE);
  while (my_ticket > cur_sub &&
         !__atomic_compare_exchange_n(&g_kfd.highest_submitted_ticket, &cur_sub, my_ticket,
                                      0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}

  const uint64_t last_db = __atomic_load_n(&g_kfd.last_doorbell_ticket, __ATOMIC_ACQUIRE);
  const uint32_t defer_lim = __atomic_load_n(&g_kfd.defer_doorbell_limit, __ATOMIC_RELAXED);
  const uint32_t eff_defer_lim = defer_lim > 0U ? defer_lim : 16U;
  const int defer_db = (launch_flags & MF_BACKEND_LAUNCH_DEFER_DOORBELL) != 0 &&
                       !wait_completion &&
                       last_db > 0 &&
                       (my_ticket > last_db) &&
                       ((my_ticket - last_db) < (uint64_t)eff_defer_lim);
  if (!defer_db) {
    /* Trigger MMIO doorbell write (0 syscalls). */
    g_kfd.fn.signal_store_screlease(g_kfd.hsa_queue->doorbell_signal, (int64_t)index);
    uint64_t cur_db = last_db;
    while (my_ticket > cur_db &&
           !__atomic_compare_exchange_n(&g_kfd.last_doorbell_ticket, &cur_db, my_ticket,
                                        0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
  }

  /* This dispatch has recorded its ticket: release kernarg in-flight reservation */
  if (has_kernarg) {
    __atomic_fetch_sub(&g_kfd.kernarg_in_flight_allocations, 1U, __ATOMIC_RELEASE);
  }

  if (wait_completion) {
    if (mf_kfd_bridge_sync_ticket(my_ticket) != 0) {
      LAUNCH_RETURN(0);
    }
  }

  LAUNCH_RETURN(index + 1U);
#undef LAUNCH_RETURN
}

static int mf_kfd_bridge_sync_barrier_locked(uint64_t wait_timeout, hsa_wait_state_t wait_state) {
  if (g_kfd.hsa_queue == NULL || g_kfd.queue_hw == NULL || g_kfd.ring_packets == NULL ||
      g_kfd.completion_signal.handle == 0 || g_kfd.signal_pool_count == 0) {
    return -1;
  }
  uint64_t index = 0;
  if (!mf_kfd_aql_reserve(&g_kfd.queue_hw->write_dispatch_id, &g_kfd.queue_hw->read_dispatch_id,
                          g_kfd.ring_packet_count, 50000000, 128, &index)) {
    __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
    return -1;
  }
  const uint32_t ring_idx = (uint32_t)(index % g_kfd.ring_packet_count);
  AqlBarrierPacket* pkt = (AqlBarrierPacket*)&g_kfd.ring_packets[ring_idx];
  __atomic_store_n(&pkt->header, (uint16_t)AQL_PACKET_TYPE_INVALID, __ATOMIC_RELEASE);
  pkt->reserved0 = 0;
  pkt->reserved1 = 0;
  pkt->dep_signal[0] = 0;
  pkt->dep_signal[1] = 0;
  pkt->dep_signal[2] = 0;
  pkt->dep_signal[3] = 0;
  pkt->dep_signal[4] = 0;
  pkt->reserved2 = 0;
  pkt->completion_signal = g_kfd.completion_signal.handle;
  g_kfd.fn.signal_store_screlease(g_kfd.completion_signal, 1);

  const uint16_t header = (uint16_t)((AQL_PACKET_TYPE_BARRIER_AND & 0x00FF) |
                                     AQL_HEADER_BARRIER_BIT |
                                     AQL_HEADER_SCACQUIRE_SYSTEM |
                                     AQL_HEADER_SCRELEASE_SYSTEM);
  mf_kfd_aql_publish(pkt, header);
  const uint64_t barrier_ticket = index + 1U;
  const uint32_t b_slot = (uint32_t)((barrier_ticket - 1U) % g_kfd.signal_pool_count);
  __atomic_store_n(&g_kfd.signal_slots[b_slot].no_completion_ticket, barrier_ticket, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.signal_slots[b_slot].assigned_ticket, barrier_ticket, __ATOMIC_RELEASE);
  uint64_t cur_sub = __atomic_load_n(&g_kfd.highest_submitted_ticket, __ATOMIC_ACQUIRE);
  while (barrier_ticket > cur_sub &&
         !__atomic_compare_exchange_n(&g_kfd.highest_submitted_ticket, &cur_sub, barrier_ticket,
                                      0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
  g_kfd.fn.signal_store_screlease(g_kfd.hsa_queue->doorbell_signal, (int64_t)index);
  uint64_t cur_db = __atomic_load_n(&g_kfd.last_doorbell_ticket, __ATOMIC_ACQUIRE);
  while (barrier_ticket > cur_db &&
         !__atomic_compare_exchange_n(&g_kfd.last_doorbell_ticket, &cur_db, barrier_ticket,
                                      0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}

  __atomic_store_n(&g_kfd.sync_at_device_wait, 1, __ATOMIC_RELEASE);
  hsa_signal_value_t val = mf_kfd_bridge_shared_signal_wait(
      g_kfd.completion_signal, HSA_SIGNAL_CONDITION_LT, 1, wait_timeout, wait_state);
  __atomic_store_n(&g_kfd.sync_at_device_wait, 0, __ATOMIC_RELEASE);
  if (!mf_kfd_bridge_completion_ok(1, 1, val)) {
    __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
    return -1;
  }
  uint64_t cur_c = __atomic_load_n(&g_kfd.signal_slots[b_slot].completed_ticket, __ATOMIC_ACQUIRE);
  while (barrier_ticket > cur_c &&
         !__atomic_compare_exchange_n(&g_kfd.signal_slots[b_slot].completed_ticket, &cur_c, barrier_ticket,
                                      0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
  return 0;
}

/* Internal ticket synchronization under g_kfd.sync_mutex.
 * Correctly increments g_kfd.total_completed_dispatches by newly completed dispatches. */
static int mf_kfd_bridge_internal_sync_ticket_locked(uint64_t target) {
  return mf_kfd_bridge_internal_sync_ticket_with_timeout(target,UINT64_MAX);
}
static int mf_kfd_bridge_internal_sync_ticket_with_timeout(uint64_t target,uint64_t requested_timeout_ns) {
  if (__atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE)) {
    return -1;
  }
  if (target == 0) {
    return 0;
  }
  pthread_mutex_lock(&g_kfd.sync_mutex);
  if (!__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE) ||
      g_kfd.signal_pool_count == 0) {
    pthread_mutex_unlock(&g_kfd.sync_mutex);
    return -1;
  }
  uint64_t start = __atomic_load_n(&g_kfd.lowest_uncompleted_ticket, __ATOMIC_ACQUIRE);
  if (target < start) {
    pthread_mutex_unlock(&g_kfd.sync_mutex);
    return 0;
  }
  {
    const uint64_t sub_now = __atomic_load_n(&g_kfd.highest_submitted_ticket, __ATOMIC_ACQUIRE);
    const uint64_t db_now = __atomic_load_n(&g_kfd.last_doorbell_ticket, __ATOMIC_ACQUIRE);
    const uint64_t flush_target = sub_now > target ? sub_now : target;
    if (flush_target > db_now) {
      g_kfd.fn.signal_store_screlease(g_kfd.hsa_queue->doorbell_signal, (int64_t)(flush_target - 1U));
      uint64_t cur_db = db_now;
      while (flush_target > cur_db &&
             !__atomic_compare_exchange_n(&g_kfd.last_doorbell_ticket, &cur_db, flush_target,
                                          0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
    }
  }
  const uint32_t active_poll = __atomic_load_n(&g_kfd.wait_active_poll, __ATOMIC_RELAXED);
  const hsa_wait_state_t wait_state =
      (active_poll == 0U && !g_kfd.test_sync_device_wait_hook)
          ? HSA_WAIT_STATE_BLOCKED : HSA_WAIT_STATE_ACTIVE;
  int all_settled = 0;
  if (target >= start && !g_kfd.test_gpu_gate_hook && !g_kfd.test_sync_device_wait_hook &&
      g_kfd.signal_pool_count > 0) {
    const uint32_t tail_slot = (uint32_t)((target - 1U) % g_kfd.signal_pool_count);
    if (__atomic_load_n(&g_kfd.signal_slots[tail_slot].completed_ticket, __ATOMIC_ACQUIRE) < target) {
      uint32_t tail_assign_spins = 0;
      while (__atomic_load_n(&g_kfd.signal_slots[tail_slot].assigned_ticket, __ATOMIC_ACQUIRE) < target) {
        if (++tail_assign_spins > 20000000) {
          __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
          pthread_mutex_unlock(&g_kfd.sync_mutex);
          return -1;
        }
        if ((tail_assign_spins & 0x7F) == 0) {
          sched_yield();
        } else {
          __builtin_ia32_pause();
        }
      }
      if (__atomic_load_n(&g_kfd.signal_slots[tail_slot].completed_ticket, __ATOMIC_ACQUIRE) < target) {
        uint64_t wait_timeout = __atomic_load_n(&g_kfd.sync_timeout_ns, __ATOMIC_ACQUIRE);
        if (requested_timeout_ns < wait_timeout) wait_timeout = requested_timeout_ns;
        if (wait_timeout == 0) wait_timeout = 5000000000ULL;
        if (__atomic_load_n(&g_kfd.signal_slots[tail_slot].no_completion_ticket, __ATOMIC_ACQUIRE) >= target) {
          if (mf_kfd_bridge_sync_barrier_locked(wait_timeout, wait_state) != 0) {
            pthread_mutex_unlock(&g_kfd.sync_mutex);
            return -1;
          }
          all_settled = 1;
        } else {
          const hsa_signal_t tail_sig = g_kfd.signal_slots[tail_slot].signal;
          if (tail_sig.handle != 0) {
            if (!mf_kfd_bridge_completion_ok(1, 1, g_kfd.fn.signal_load_scacquire(tail_sig))) {
              __atomic_store_n(&g_kfd.sync_at_device_wait, 1, __ATOMIC_RELEASE);
              hsa_signal_value_t val = mf_kfd_bridge_shared_signal_wait(
                  tail_sig, HSA_SIGNAL_CONDITION_LT, 1, wait_timeout, wait_state);
              __atomic_store_n(&g_kfd.sync_at_device_wait, 0, __ATOMIC_RELEASE);
              if (!mf_kfd_bridge_completion_ok(1, 1, val)) {
                __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
                pthread_mutex_unlock(&g_kfd.sync_mutex);
                return -1;
              }
            }
            if (__atomic_load_n(&g_kfd.signal_slots[tail_slot].no_barrier_ticket, __ATOMIC_ACQUIRE) < target) {
              all_settled = 1;
            }
          }
        }
      }
    }
  }
  uint64_t newly_completed = 0;
  uint64_t lowest_cursor = start;
  for (uint64_t t = start; t <= target; ++t) {
    if (g_kfd.signal_pool_count == 0) {
      if (lowest_cursor > start) {
        __atomic_store_n(&g_kfd.lowest_uncompleted_ticket, lowest_cursor, __ATOMIC_RELEASE);
      }
      if (newly_completed > 0) {
        __atomic_fetch_add(&g_kfd.total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
      }
      pthread_mutex_unlock(&g_kfd.sync_mutex);
      return -1;
    }
    const uint32_t slot_idx = (uint32_t)((t - 1U) % g_kfd.signal_pool_count);
    if (__atomic_load_n(&g_kfd.signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE) >= t) {
      if (t == lowest_cursor) lowest_cursor = t + 1U;
      continue;
    }
    /* Wait until the thread owning ticket t has actually claimed the slot and reset the signal.
     * If this times out, ticket t is stalled/wedged; we MUST NOT fall through to inspect an old signal! */
    uint32_t wait_spins = 0;
    while (__atomic_load_n(&g_kfd.signal_slots[slot_idx].assigned_ticket, __ATOMIC_ACQUIRE) < t) {
      if (++wait_spins > 20000000) {
        __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
        if (lowest_cursor > start) {
          __atomic_store_n(&g_kfd.lowest_uncompleted_ticket, lowest_cursor, __ATOMIC_RELEASE);
        }
        if (newly_completed > 0) {
          __atomic_fetch_add(&g_kfd.total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&g_kfd.sync_mutex);
        return -1;
      }
      if ((wait_spins & 0x7F) == 0) {
        sched_yield();
      } else {
        __builtin_ia32_pause();
      }
    }
    if (__atomic_load_n(&g_kfd.signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE) >= t) {
      if (t == lowest_cursor) lowest_cursor = t + 1U;
      continue;
    }
    if (__atomic_load_n(&g_kfd.signal_slots[slot_idx].no_completion_ticket, __ATOMIC_ACQUIRE) >= t) {
      if (!all_settled) {
        uint64_t wait_timeout = __atomic_load_n(&g_kfd.sync_timeout_ns, __ATOMIC_ACQUIRE);
        if (requested_timeout_ns < wait_timeout) wait_timeout = requested_timeout_ns;
        if (wait_timeout == 0) wait_timeout = 5000000000ULL;
        if (mf_kfd_bridge_sync_barrier_locked(wait_timeout, wait_state) != 0) {
          if (lowest_cursor > start) {
            __atomic_store_n(&g_kfd.lowest_uncompleted_ticket, lowest_cursor, __ATOMIC_RELEASE);
          }
          if (newly_completed > 0) {
            __atomic_fetch_add(&g_kfd.total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
          }
          pthread_mutex_unlock(&g_kfd.sync_mutex);
          return -1;
        }
        all_settled = 1;
      }
      uint64_t cur_c = __atomic_load_n(&g_kfd.signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE);
      while (t > cur_c &&
             !__atomic_compare_exchange_n(&g_kfd.signal_slots[slot_idx].completed_ticket, &cur_c, t,
                                          0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
      if (t == lowest_cursor) lowest_cursor = t + 1U;
      ++newly_completed;
      continue;
    }
    const hsa_signal_t sig = g_kfd.signal_slots[slot_idx].signal;
    if (sig.handle == 0) {
      if (lowest_cursor > start) {
        __atomic_store_n(&g_kfd.lowest_uncompleted_ticket, lowest_cursor, __ATOMIC_RELEASE);
      }
      if (newly_completed > 0) {
        __atomic_fetch_add(&g_kfd.total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
      }
      pthread_mutex_unlock(&g_kfd.sync_mutex);
      return -1;
    }

    if (g_kfd.test_gpu_gate_hook) {
      if (g_kfd.test_gpu_gate_hook(t, g_kfd.test_gpu_gate_user_data) != 0) {
        if (lowest_cursor > start) {
          __atomic_store_n(&g_kfd.lowest_uncompleted_ticket, lowest_cursor, __ATOMIC_RELEASE);
        }
        if (newly_completed > 0) {
          __atomic_fetch_add(&g_kfd.total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&g_kfd.sync_mutex);
        return -1;
      }
    }

    if (!all_settled && !mf_kfd_bridge_completion_ok(1,sig.handle!=0,g_kfd.fn.signal_load_scacquire(sig))) {
      uint64_t wait_timeout = __atomic_load_n(&g_kfd.sync_timeout_ns, __ATOMIC_ACQUIRE);
      if (requested_timeout_ns<wait_timeout) wait_timeout=requested_timeout_ns;
      if (wait_timeout == 0) wait_timeout = 5000000000ULL;
      __atomic_store_n(&g_kfd.sync_at_device_wait, 1, __ATOMIC_RELEASE);
      if (g_kfd.test_sync_device_wait_hook) {
        g_kfd.test_sync_device_wait_hook(t, g_kfd.test_sync_device_wait_user_data);
      }
      hsa_signal_value_t val = mf_kfd_bridge_shared_signal_wait(
          sig, HSA_SIGNAL_CONDITION_LT, 1, wait_timeout, wait_state);
      __atomic_store_n(&g_kfd.sync_at_device_wait, 0, __ATOMIC_RELEASE);
      if (!mf_kfd_bridge_completion_ok(1,sig.handle!=0,val)) {
        __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
        if (lowest_cursor > start) {
          __atomic_store_n(&g_kfd.lowest_uncompleted_ticket, lowest_cursor, __ATOMIC_RELEASE);
        }
        if (newly_completed > 0) {
          __atomic_fetch_add(&g_kfd.total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&g_kfd.sync_mutex);
        return -1;
      }
    }
    uint64_t cur_c = __atomic_load_n(&g_kfd.signal_slots[slot_idx].completed_ticket, __ATOMIC_ACQUIRE);
    while (t > cur_c &&
           !__atomic_compare_exchange_n(&g_kfd.signal_slots[slot_idx].completed_ticket, &cur_c, t,
                                        0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}

    if (t == lowest_cursor) lowest_cursor = t + 1U;
    ++newly_completed;
  }
  if (lowest_cursor > start) {
    uint64_t cur_low = __atomic_load_n(&g_kfd.lowest_uncompleted_ticket, __ATOMIC_ACQUIRE);
    while (lowest_cursor > cur_low &&
           !__atomic_compare_exchange_n(&g_kfd.lowest_uncompleted_ticket, &cur_low, lowest_cursor,
                                        0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
  }
  if (newly_completed > 0) {
    __atomic_fetch_add(&g_kfd.total_completed_dispatches, newly_completed, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&g_kfd.sync_mutex);
  return 0;
}

/* Public entry point: synchronizes dispatches up to target ticket with in-flight sync tracking */
int mf_kfd_bridge_sync_ticket(uint64_t target) {
  if (target == 0) {
    if (!__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE) ||
        g_kfd.signal_pool_count == 0) {
      return -1;
    }
    return 0;
  }

  /* Step 1: Initial admission check & capture session ID */
  uint64_t my_session = __atomic_load_n(&g_kfd.session_id, __ATOMIC_ACQUIRE);
  if (my_session == 0 ||
      !__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE) ||
      g_kfd.signal_pool_count == 0) {
    return -1;
  }

  /* Pre-admission pause hook */
  if (g_kfd.test_sync_pre_admission_pause_hook) {
    g_kfd.test_sync_pre_admission_pause_hook(g_kfd.test_sync_pre_admission_user_data);
  }

  /* Step 2: In-flight registration */
  __atomic_fetch_add(&g_kfd.active_syncs, 1U, __ATOMIC_ACQ_REL);

  /* Step 3: Re-verify session identity & lifecycle state under registration */
  if (__atomic_load_n(&g_kfd.session_id, __ATOMIC_ACQUIRE) != my_session ||
      !__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE) ||
      g_kfd.signal_pool_count == 0) {
    if (__atomic_sub_fetch(&g_kfd.active_syncs, 1U, __ATOMIC_ACQ_REL) == 0) {
      pthread_mutex_lock(&g_kfd.sync_drain_mutex);
      pthread_cond_broadcast(&g_kfd.sync_cond);
      pthread_mutex_unlock(&g_kfd.sync_drain_mutex);
    }
    return -1;
  }

  if (g_kfd.test_sync_pause_hook) {
    g_kfd.test_sync_pause_hook(g_kfd.test_sync_pause_user_data);
  }

  int rc = mf_kfd_bridge_internal_sync_ticket_locked(target);

  if (__atomic_sub_fetch(&g_kfd.active_syncs, 1U, __ATOMIC_SEQ_CST) == 0 &&
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_SEQ_CST)) {
    pthread_mutex_lock(&g_kfd.sync_drain_mutex);
    pthread_cond_broadcast(&g_kfd.sync_cond);
    pthread_mutex_unlock(&g_kfd.sync_drain_mutex);
  }

  return rc;
}

/* Waits for all submitted dispatches across all threads up to the latest submitted ticket.
 * Covers the full calling convention without premature return from out-of-order completions. */
int mf_kfd_bridge_sync(void) { return mf_kfd_bridge_sync_bound(0,UINT64_MAX); }
int mf_kfd_bridge_sync_bound(uint64_t expected_generation,uint64_t timeout_ns) {
  /* Step 1: Pre-admission check and capture session ID & target ticket */
  uint64_t my_session = __atomic_load_n(&g_kfd.session_id, __ATOMIC_ACQUIRE);
  if ((expected_generation && expected_generation != my_session) || my_session == 0 ||
      !__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE) ||
      g_kfd.signal_pool_count == 0) {
    return -1;
  }
  const uint64_t target = __atomic_load_n(&g_kfd.highest_submitted_ticket, __ATOMIC_ACQUIRE);
  if (target == 0) {
    return 0;
  }

  /* Pre-admission pause hook for deterministic testing of pause before registration */
  if (g_kfd.test_sync_outer_pre_admission_pause_hook) {
    g_kfd.test_sync_outer_pre_admission_pause_hook(g_kfd.test_sync_outer_pre_admission_user_data);
  }

  /* Step 2: In-flight registration */
  __atomic_fetch_add(&g_kfd.active_syncs, 1U, __ATOMIC_ACQ_REL);

  /* Step 3: Re-verify session identity & lifecycle state under registration */
  if (__atomic_load_n(&g_kfd.session_id, __ATOMIC_ACQUIRE) != my_session ||
      !__atomic_load_n(&g_kfd.active, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_ACQUIRE) ||
      __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE) ||
      g_kfd.signal_pool_count == 0) {
    if (__atomic_sub_fetch(&g_kfd.active_syncs, 1U, __ATOMIC_ACQ_REL) == 0) {
      pthread_mutex_lock(&g_kfd.sync_drain_mutex);
      pthread_cond_broadcast(&g_kfd.sync_cond);
      pthread_mutex_unlock(&g_kfd.sync_drain_mutex);
    }
    return -1;
  }

  if (g_kfd.test_sync_pause_hook) {
    g_kfd.test_sync_pause_hook(g_kfd.test_sync_pause_user_data);
  }

  int rc = mf_kfd_bridge_internal_sync_ticket_with_timeout(target,timeout_ns);

  if (__atomic_sub_fetch(&g_kfd.active_syncs, 1U, __ATOMIC_SEQ_CST) == 0 &&
      __atomic_load_n(&g_kfd.shutting_down, __ATOMIC_SEQ_CST)) {
    pthread_mutex_lock(&g_kfd.sync_drain_mutex);
    pthread_cond_broadcast(&g_kfd.sync_cond);
    pthread_mutex_unlock(&g_kfd.sync_drain_mutex);
  }

  return rc;
}

/* Whether a dispatch has timed out and the queue is no longer usable. A caller
 * that sees this stops dispatching; the process can still exit cleanly, which
 * keeps one failed inference from wedging the driver for everyone after it. */
int mf_kfd_bridge_is_wedged(void) {
  return __atomic_load_n(&g_kfd.queue_wedged, __ATOMIC_ACQUIRE);
}

/* How many dispatches may be queued before their signals would wrap. A caller
 * that queues more than this must synchronize in between. */
uint32_t mf_kfd_bridge_queue_depth(void) {
  return g_kfd.signal_pool_count > 0 ? g_kfd.signal_pool_count : 1;
}

void mf_kfd_bridge_reset_wedged(void) {
  __atomic_store_n(&g_kfd.queue_wedged, 0, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_inject_wedged_for_test(void) {
  __atomic_store_n(&g_kfd.queue_wedged, 1, __ATOMIC_RELEASE);
}

void mf_kfd_bridge_set_test_pre_assign_hook(mf_kfd_pre_assign_hook_t hook, void* user_data) {
  g_kfd.test_pre_assign_hook = hook;
  g_kfd.test_pre_assign_user_data = user_data;
}

void mf_kfd_bridge_set_test_slot_wait_hook(mf_kfd_slot_wait_hook_t hook, void* user_data) {
  g_kfd.test_slot_wait_hook = hook;
  g_kfd.test_slot_wait_user_data = user_data;
}

uint32_t mf_kfd_bridge_aql_queue_capacity(void) {
  return g_kfd.ring_packet_count;
}

uint32_t mf_kfd_bridge_signal_pool_capacity(void) {
  return g_kfd.signal_pool_count;
}

uint64_t mf_kfd_bridge_kernarg_allocated_bytes(void) {
  return __atomic_load_n(&g_kfd.kernarg_total_allocated_bytes, __ATOMIC_ACQUIRE);
}

uint64_t mf_kfd_bridge_kernarg_wrap_events(void) {
  return __atomic_load_n(&g_kfd.kernarg_wrap_events, __ATOMIC_ACQUIRE);
}

uint64_t mf_kfd_bridge_completed_dispatches(void) {
  return __atomic_load_n(&g_kfd.total_completed_dispatches, __ATOMIC_ACQUIRE);
}

void mf_kfd_bridge_reset_metrics(void) {
  __atomic_store_n(&g_kfd.kernarg_total_allocated_bytes, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.kernarg_wrap_events, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&g_kfd.total_completed_dispatches, 0, __ATOMIC_RELEASE);
}
