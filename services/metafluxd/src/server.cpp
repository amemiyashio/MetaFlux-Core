#include "server_internal.hpp"
#include "server_nvme.hpp"
#include "vulkan_spirv_cache.hpp"

namespace metaflux::service::detail {

Session::Session(UniqueFd peer, ucred credentials, std::shared_ptr<CpuExecutionEngine> execution,
                 std::shared_ptr<RegistryAuthority> registry_authority,
                 std::shared_ptr<ProcessAuthority> process_authority,
                 std::shared_ptr<ResourceAuthority> resource_authority,
                 std::shared_ptr<CopyPathStatistics> copy_path_statistics,
                 SessionLease session_lease, bool observer,
                 NvmeTierSupervisor* nvme_supervisor,
                 std::shared_ptr<SharedVulkanRuntime> shared_vulkan_runtime) noexcept
    : peer_(std::move(peer)), credentials_(credentials), view_id_(registry_authority->view_id()),
      execution_(std::move(execution)),
      runtime_session_(make_daemon_runtime_registry(std::move(shared_vulkan_runtime))),
      registry_authority_(std::move(registry_authority)),
      process_authority_(std::move(process_authority)),
      resource_authority_(std::move(resource_authority)),
      copy_path_statistics_(std::move(copy_path_statistics)),
      session_lease_(std::move(session_lease)), observer_(observer),
      nvme_supervisor_(nvme_supervisor) {
  submission_.owned_fd = -1;
  completion_.owned_fd = -1;
  const char* trace = std::getenv("METAFLUX_TRACE_EXECUTION");
  trace_execution_ = trace != nullptr && std::string_view(trace) == "1";
  const char* sync_launch = std::getenv("METAFLUX_DAEMON_SYNC_LAUNCH");
  daemon_async_launch_ = !(sync_launch != nullptr && std::string_view(sync_launch) == "1");
  if (nvme_supervisor_ != nullptr && nvme_supervisor_->active()) {
    nvme_tier_enabled_ = true;
    nvme_policy_ = nvme_supervisor_->policy();
    nvme_async_spill_enabled_ = true;
    if (const char* asp = std::getenv("METAFLUX_NVME_ASYNC_SPILL");
        asp != nullptr && std::string_view(asp) == "0") {
      nvme_async_spill_enabled_ = false;
    }
    const std::uint64_t oct_l2 =
        (nvme_policy_.l2_budget_bytes >
         std::numeric_limits<std::uint64_t>::max() / UINT64_C(8))
            ? std::numeric_limits<std::uint64_t>::max()
            : (nvme_policy_.l2_budget_bytes * UINT64_C(8));
    // Co-scale L2SlabPool with NvmeSpiller (spill cap + 512 MiB L2 headroom) so draining a full
    // async spill burst never trims and re-imports slabs (prevents l2_pool_misses spikes).
    const std::uint64_t default_spill_cap = NvmeSpiller::default_max_queued_spill_bytes();
    const std::uint64_t pool_floor =
        (nvme_async_spill_enabled_ &&
         nvme_policy_.l2_budget_bytes >= UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024))
            ? (default_spill_cap + UINT64_C(512) * UINT64_C(1024) * UINT64_C(1024))
            : UINT64_C(0);
    const std::uint64_t pool_cap = std::clamp<std::uint64_t>(
        std::max<std::uint64_t>(oct_l2, pool_floor),
        UINT64_C(128) * UINT64_C(1024) * UINT64_C(1024),
        UINT64_C(4608) * UINT64_C(1024) * UINT64_C(1024));
    const std::size_t pool_entries =
        (pool_cap > UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024)) ? std::size_t{1024U}
                                                                      : std::size_t{256U};
    // Keep up to l2_budget_bytes + 64 MiB of persistent registered VK_EXT_external_memory_host
    // (AMDGPU_GEM_USERPTR) slabs warm in L2SlabPool so GPU launches recycle registered BOs
    // with minimal live USERPTR footprint in amdgpu_cs_parser_bos, while NvmeSpiller detaches
    // registered slabs right after Stage-1 compression and unreg_buckets_ retains up to pool_cap.
    const std::uint64_t reg_cap = std::clamp<std::uint64_t>(
        nvme_policy_.l2_budget_bytes + UINT64_C(128) * UINT64_C(1024) * UINT64_C(1024),
        UINT64_C(32) * UINT64_C(1024) * UINT64_C(1024),
        UINT64_C(384) * UINT64_C(1024) * UINT64_C(1024));
    l2_slab_pool_.configure(pool_cap, pool_entries, reg_cap, std::size_t{128U});
    l1_resident_objects_.reserve(64U);
    l2_resident_objects_.reserve(64U);
    pending_post_launch_prefetch_.deferred_refs.reserve(8U);
    constexpr std::uint64_t kSmallL2ThresholdBytes =
        UINT64_C(64) * UINT64_C(1024) * UINT64_C(1024);
    constexpr std::uint64_t kPrefetchSlotUnitBytes =
        UINT64_C(20) * UINT64_C(1024) * UINT64_C(1024);
    nvme_prefetch_slots_ =
        (nvme_policy_.l2_budget_bytes <= kSmallL2ThresholdBytes)
            ? std::size_t{2U}
            : std::clamp<std::size_t>(
                  static_cast<std::size_t>(nvme_policy_.l2_budget_bytes / kPrefetchSlotUnitBytes),
                  std::size_t{6U}, NvmePrefetcher::kMaxSlots);
    if (const char* pf = std::getenv("METAFLUX_NVME_PREFETCH_SLOTS");
        pf != nullptr && pf[0] >= '0' && pf[0] <= '9') {
      char* end = nullptr;
      const unsigned long parsed = std::strtoul(pf, &end, 10);
      if (end != pf && end != nullptr && *end == '\0') {
        nvme_prefetch_slots_ =
            std::min<std::size_t>(static_cast<std::size_t>(parsed), NvmePrefetcher::kMaxSlots);
      }
    }
  }
}

mf_shared_status_v1 Session::process_launch(const mf_ring_descriptor_v1& command,
                                            bool& memory_active,
                                            std::uint64_t& out_async_ticket,
                                            SmallPinIds& out_pinned_ids,
                                            Object* pre_module,
                                            Object* pre_argument_block) {
  out_async_ticket = 0U;
  out_pinned_ids.clear();
  last_launch_writes_host_memory_ = false;
  consecutive_cold_tier_allocs_ = 0U;
  consecutive_cold_h2d_copies_ = 0U;
  if (__builtin_expect(pending_post_launch_prefetch_.valid ||
                           pending_post_launch_prefetch_.cur_target_count != 0U ||
                           !pending_post_launch_prefetch_.deferred_refs.empty(),
                       0)) {
    pending_post_launch_prefetch_.valid = false;
    pending_post_launch_prefetch_.cur_target_count = 0U;
    pending_post_launch_prefetch_.prev_anchor = 0U;
    pending_post_launch_prefetch_.cur_anchor = 0U;
    pending_post_launch_prefetch_.group_sig = 0U;
    pending_post_launch_prefetch_.deferred_refs.clear();
  }
  Object* module = pre_module;
  Object* argument_block = pre_argument_block;
  if (__builtin_expect(module == nullptr, 0)) {
    if (resolve(command.target_id, command.arguments[0], ObjectKind::kModule, module) !=
        MF_SHARED_SUCCESS) {
      return MF_SHARED_STALE_HANDLE;
    }
  }
  if (__builtin_expect(argument_block == nullptr, 0)) {
    if (resolve(command.arguments[2], command.arguments[3], ObjectKind::kArgumentBlock,
                argument_block) != MF_SHARED_SUCCESS) {
      return MF_SHARED_STALE_HANDLE;
    }
  }
  const mf_bda_table_header_v1* bda_header = nullptr;
  const mf_bda_table_entry_v1* bda_entries = nullptr;
  if (__builtin_expect(command.arguments[1] != MF_KERNEL_PRIMARY_ENTRY_ID, 0)) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  if (__builtin_expect(daemon_async_launch_ && argument_block->cached_launch != nullptr, 1)) {
    CachedLaunchPlan& plan = *argument_block->cached_launch;
    if (__builtin_expect(plan.mutation_epoch == objects_mutation_epoch_ &&
                             plan.module == module &&
                             plan.module_generation == command.arguments[0] &&
                             (!nvme_tier_enabled_ || plan.all_untiered || plan.l1_fast_eligible) &&
                             module->runtime_kernel != nullptr,
                         1)) {
      if (nvme_tier_enabled_ && plan.l1_count > 0U) {
        for (std::uint8_t i = 0U; i < plan.l1_count; ++i) {
          Object* obj = plan.l1_objects[i];
          const bool writable = (plan.l1_write_mask & (UINT16_C(1) << i)) != 0U;
          ++tier_clock_;
          obj->tier_lru_tick = writable ? (tier_clock_ + UINT64_C(8)) : tier_clock_;
          obj->tier_last_touch_tick = tier_clock_;
          if (writable) {
            obj->nvme_dirty = true;
          }
          ++tier_stats_.l1_hits;
          if (obj->tier_touch_count < std::numeric_limits<std::uint32_t>::max()) {
            ++obj->tier_touch_count;
          }
        }
      }
      if (__builtin_expect(cached_stop_token_.stop_requested(), 0)) {
        return MF_SHARED_STALE_HANDLE;
      }
      last_launch_writes_host_memory_ = plan.writes_host_memory;
      for (std::uint8_t i = 0U; i < plan.pin_count; ++i) {
        ++plan.pin_objects[i]->tier_pin_count;
        out_pinned_ids.push_back(plan.pin_objects[i]);
      }
#if METAFLUX_DAEMON_VULKAN_EXECUTION
      if (__builtin_expect(plan.vk_direct_ready && plan.vk_route != nullptr &&
                               plan.vk_module != nullptr,
                           1)) {
        backend::vulkan::VulkanAsyncTicket ticket{};
        if (__builtin_expect(plan.vk_prepared.valid &&
                                 plan.vk_route->submit_prepared_async(plan.vk_prepared, ticket),
                             1)) {
          memory_active = true;
          out_async_ticket = ticket.event_handle;
          gpu_batch_dirty_ = true;
          ++tier_stats_.async_launches;
          ++unflushed_async_launches_;
          if (__builtin_expect(trace_execution_, 0)) {
            emit_execution_trace(runtime::BackendKind::Vulkan, "vulkan-native", command,
                                 module->kernel_operation);
          }
          return MF_SHARED_SUCCESS;
        }
        const auto view_span = std::span<const backend::vulkan::VulkanLaunchBuffer>(
            plan.vk_views.data(), plan.vk_view_count);
        if (plan.vk_prepared.valid || !plan.vk_prepared_attempted) {
          plan.vk_prepared_attempted = true;
          if (plan.vk_route->prepare_fast_dispatch(*plan.vk_module, view_span,
                                                   plan.vk_dispatch_threads, 0U, plan.vk_prepared,
                                                   plan.dimensions.grid_y, plan.grid_z) &&
              plan.vk_route->submit_prepared_async(plan.vk_prepared, ticket)) {
            memory_active = true;
            out_async_ticket = ticket.event_handle;
            gpu_batch_dirty_ = true;
            ++tier_stats_.async_launches;
            ++unflushed_async_launches_;
            if (__builtin_expect(trace_execution_, 0)) {
              emit_execution_trace(runtime::BackendKind::Vulkan, "vulkan-native", command,
                                   module->kernel_operation);
            }
            return MF_SHARED_SUCCESS;
          }
        }
        std::string vk_diag;
        if (__builtin_expect(
                plan.vk_route->submit_async(*plan.vk_module, view_span, plan.vk_dispatch_threads,
                                            0U, ticket, vk_diag, plan.dimensions.grid_y,
                                            plan.grid_z),
                1)) {
          memory_active = true;
          out_async_ticket = ticket.event_handle;
          gpu_batch_dirty_ = true;
          ++tier_stats_.async_launches;
          ++unflushed_async_launches_;
          if (__builtin_expect(trace_execution_, 0)) {
            emit_execution_trace(runtime::BackendKind::Vulkan, "vulkan-native", command,
                                 module->kernel_operation);
          }
          return MF_SHARED_SUCCESS;
        }
      }
#endif
      const ScopedVulkanLaunchDimZ dim_z_scope(plan.grid_z, plan.block_z);
      const auto result = runtime_session_.launch_async(
          *module->runtime_kernel, plan.arguments, plan.dimensions, std::stop_token{},
          backend::LaunchMode::Async);
      memory_active = result.memory_active;
      if (__builtin_expect(result.ok() && result.async_ticket != 0U, 1)) {
        out_async_ticket = result.async_ticket;
        gpu_batch_dirty_ = true;
        ++tier_stats_.async_launches;
        ++unflushed_async_launches_;
        if (__builtin_expect(trace_execution_, 0)) {
          emit_execution_trace(result.backend, result.executor_name, command,
                               module->kernel_operation);
        }
        return MF_SHARED_SUCCESS;
      }
      unpin_launch_objects(out_pinned_ids);
      out_pinned_ids.clear();
      if (!result.ok() && !result.diagnostic.empty()) {
        std::cerr << "metafluxd: runtime launch failed diagnostic=" << result.diagnostic << '\n';
      }
      return result.status;
    }
  }
  if (argument_block->arg_block_validated) {
    if (argument_block->arg_block_has_bda) {
      const std::uint8_t* base = argument_block->data();
      bda_header =
          reinterpret_cast<const mf_bda_table_header_v1*>(base + argument_block->arg_block_bda_offset);
      bda_entries = reinterpret_cast<const mf_bda_table_entry_v1*>(
          base + argument_block->arg_block_bda_offset + sizeof(mf_bda_table_header_v1));
    }
  } else {
    const mf_shared_status_v1 arg_status = validate_argument_block_v1(
        argument_block->data(), argument_block->byte_size(), &bda_header, &bda_entries);
    if (arg_status != MF_SHARED_SUCCESS) {
      return arg_status;
    }
  }

  const auto* header = reinterpret_cast<const mf_argument_block_header_v1*>(argument_block->data());
  const auto* entries = reinterpret_cast<const mf_argument_entry_v1*>(
      argument_block->data() + sizeof(mf_argument_block_header_v1));
  if (header->flags == MF_ARGUMENT_BLOCK_FLAG_COPY_REGION_V1) {
    return MF_SHARED_INVALID_ARGUMENT;
  }

  // RAII guard ensures any objects pinned for 3-tier residency are unpinned on
  // early return or synchronous launch; disarmed only when transferred to async queue.
  struct PinGuard final {
    Session* self;
    SmallPinIds* ids;
    bool active = true;
    ~PinGuard() {
      if (active && self != nullptr && ids != nullptr && !ids->empty()) {
        self->unpin_launch_objects(*ids);
        ids->clear();
      }
    }
  } pin_guard{this, &out_pinned_ids, true};

  bool uses_l2_tier = false;
  bool nvme_fast_l1_only = false;
  std::array<Object*, 16> fast_resolved_objects{};
  std::uint64_t launch_l2_pinned_bytes = 0U;
  std::uint32_t launch_group_write_mask = 0U;
  if (nvme_tier_enabled_) {
    if (bda_header == nullptr && header->entry_count <= fast_resolved_objects.size()) {
      const std::uint64_t markov_min_bytes =
          std::max<std::uint64_t>(nvme_policy_.min_tier_bytes,
                                  nvme_policy_.l2_budget_bytes / UINT64_C(16));
      bool can_fast = true;
      for (std::uint32_t index = 0; index < header->entry_count; ++index) {
        const mf_argument_entry_v1& entry = entries[index];
        if (entry.kind != MF_ARGUMENT_KIND_BUFFER) {
          fast_resolved_objects[index] = nullptr;
          continue;
        }
        Object* memory = nullptr;
        const bool writable = (entry.flags & MF_ARGUMENT_BUFFER_WRITE) != 0U;
        const bool readable = (entry.flags & MF_ARGUMENT_BUFFER_READ) != 0U;
        mf_shared_status_v1 status =
            resolve_memory(entry.object_id, entry.object_generation, writable, memory);
        if (status == MF_SHARED_SUCCESS && readable &&
            memory->kind == ObjectKind::kHostMemory &&
            (memory->access_flags & MF_CLIENT_CONTROL_FLAG_READ) == 0U) {
          status = MF_SHARED_INVALID_ARGUMENT;
        }
        if (status != MF_SHARED_SUCCESS) {
          return status;
        }
        fast_resolved_objects[index] = memory;
        if (memory->kind == ObjectKind::kDeviceMemory &&
            memory->memory_tier != MemoryTier::kNone) {
          if (memory->memory_tier != MemoryTier::kL1Gpu || memory->nvme_spilled ||
              memory->nvme_spill_in_flight || memory->nvme_zero_backed ||
              memory->nvme_lazy_alloc || memory->logical_byte_size >= markov_min_bytes) {
            can_fast = false;
            break;
          }
        }
      }
      if (can_fast) {
        nvme_fast_l1_only = true;
        for (std::uint32_t index = 0; index < header->entry_count; ++index) {
          Object* memory = fast_resolved_objects[index];
          if (memory == nullptr || memory->kind != ObjectKind::kDeviceMemory ||
              memory->memory_tier == MemoryTier::kNone) {
            continue;
          }
          const bool writable = (entries[index].flags & MF_ARGUMENT_BUFFER_WRITE) != 0U;
          bool duplicate = false;
          for (std::uint32_t prev = 0; prev < index; ++prev) {
            if (fast_resolved_objects[prev] == memory) {
              duplicate = true;
              break;
            }
          }
          if (duplicate) {
            if (writable) {
              memory->tier_lru_tick = std::max(memory->tier_lru_tick, tier_clock_ + UINT64_C(8));
              memory->nvme_dirty = true;
            }
            continue;
          }
          ++tier_clock_;
          memory->tier_lru_tick = writable ? (tier_clock_ + UINT64_C(8)) : tier_clock_;
          memory->tier_last_touch_tick = tier_clock_;
          if (writable) {
            memory->nvme_dirty = true;
          }
          ++tier_stats_.l1_hits;
          if (memory->tier_touch_count < std::numeric_limits<std::uint32_t>::max()) {
            ++memory->tier_touch_count;
          }
        }
      }
    }
  }
  if (nvme_tier_enabled_ && !nvme_fast_l1_only) {
    auto& unique_refs = launch_unique_refs_;
    unique_refs.clear();
    unique_refs.reserve(header->entry_count +
                        (bda_header != nullptr ? bda_header->entry_count : 0U));
    auto merge_unique_ref = [&](Object* memory, bool writable, bool readable, bool discard_ok) {
      for (auto& ref : unique_refs) {
        if (ref.object == memory) {
          ref.writable = ref.writable || writable;
          ref.readable = ref.readable || readable;
          ref.discard_ok = false;
          return;
        }
      }
      const auto slot_tag =
          static_cast<std::uint8_t>(std::min<std::size_t>(unique_refs.size(), 254U));
      unique_refs.push_back(
          UniqueBufRef{memory, writable, readable, discard_ok, false, slot_tag, {}});
    };
    for (std::uint32_t index = 0; index < header->entry_count; ++index) {
      const mf_argument_entry_v1& entry = entries[index];
      if (entry.kind != MF_ARGUMENT_KIND_BUFFER) {
        continue;
      }
      Object* memory = nullptr;
      const bool writable = (entry.flags & MF_ARGUMENT_BUFFER_WRITE) != 0U;
      const bool readable = (entry.flags & MF_ARGUMENT_BUFFER_READ) != 0U;
      const bool discard_ok = ((entry.flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != 0U) && writable &&
                              !readable && entry.value == UINT64_C(0);
      mf_shared_status_v1 status =
          resolve_memory(entry.object_id, entry.object_generation, writable, memory);
      if (status == MF_SHARED_SUCCESS && readable &&
          memory->kind == ObjectKind::kHostMemory &&
          (memory->access_flags & MF_CLIENT_CONTROL_FLAG_READ) == 0U) {
        status = MF_SHARED_INVALID_ARGUMENT;
      }
      if (status != MF_SHARED_SUCCESS) {
        return status;
      }
      if (memory->kind != ObjectKind::kDeviceMemory) {
        continue;
      }
      merge_unique_ref(memory, writable, readable, discard_ok);
    }
    if (bda_header != nullptr && bda_entries != nullptr) {
      for (std::uint32_t index = 0U; index < bda_header->entry_count; ++index) {
        const mf_bda_table_entry_v1& bda = bda_entries[index];
        Object* memory = nullptr;
        const bool writable = (bda.access_flags & MF_BDA_TABLE_ACCESS_WRITE_V1) != 0U;
        const bool readable = (bda.access_flags & MF_BDA_TABLE_ACCESS_READ_V1) != 0U;
        mf_shared_status_v1 status =
            resolve_memory(bda.object_id, bda.object_generation, writable, memory);
        if (status == MF_SHARED_SUCCESS && readable &&
            memory->kind == ObjectKind::kHostMemory &&
            (memory->access_flags & MF_CLIENT_CONTROL_FLAG_READ) == 0U) {
          status = MF_SHARED_INVALID_ARGUMENT;
        }
        if (status != MF_SHARED_SUCCESS) {
          return status;
        }
        const std::uint64_t target_size = memory->byte_size();
        if (bda.byte_len == 0U || bda.byte_off > target_size ||
            bda.byte_len > target_size - bda.byte_off) {
          return MF_SHARED_INVALID_ARGUMENT;
        }
        if (memory->kind != ObjectKind::kDeviceMemory) {
          continue;
        }
        const bool discard_ok = ((bda.access_flags & MF_BDA_TABLE_ACCESS_DISCARD_V1) != 0U) &&
                                writable && !readable && bda.byte_off == UINT64_C(0) &&
                                bda.byte_len == target_size;
        merge_unique_ref(memory, writable, readable, discard_ok);
      }
    }
    std::size_t tiered_non_discard_count = 0U;
    const std::uint64_t markov_min_bytes =
        std::max<std::uint64_t>(nvme_policy_.min_tier_bytes,
                                nvme_policy_.l2_budget_bytes / UINT64_C(16));
    bool has_large_markov_ref = has_large_tiered_objects_;
    if (!has_large_markov_ref) {
      for (const auto& ref : unique_refs) {
        if (!ref.discard_ok && ref.object->memory_tier != MemoryTier::kNone &&
            ref.object->logical_byte_size >= markov_min_bytes) {
          has_large_markov_ref = true;
          break;
        }
      }
    }
    auto& markov_cands = launch_markov_cands_;
    markov_cands.clear();
    markov_cands.reserve(unique_refs.size());
    for (const auto& ref : unique_refs) {
      if (!ref.discard_ok && ref.object->memory_tier != MemoryTier::kNone &&
          ref.object->logical_byte_size >= nvme_policy_.min_tier_bytes) {
        ++tiered_non_discard_count;
        if (has_large_markov_ref && ref.object->logical_byte_size < markov_min_bytes) {
          continue;
        }
        const bool l2_or_l3_candidate =
            ((ref.object->memory_tier != MemoryTier::kL1Gpu) || ref.object->nvme_spilled) &&
            (ref.object->memory_tier == MemoryTier::kL3Nvme || ref.object->nvme_spilled ||
             ref.object->logical_byte_size >= markov_min_bytes);
        if (l2_or_l3_candidate) {
          markov_cands.push_back(MarkovTargetCand{
              .id = ref.object->id,
              .logical_bytes = ref.object->logical_byte_size,
              .arg_slot = ref.arg_slot,
              .writable = ref.writable,
              .was_l3 = (ref.object->memory_tier == MemoryTier::kL3Nvme),
              .was_spilled = ref.object->nvme_spilled,
          });
        }
      }
    }
    if (markov_cands.size() > 1U) {
      std::size_t large_cand_count = 0U;
      for (const auto& c : markov_cands) {
        if (c.logical_bytes >= markov_min_bytes) {
          ++large_cand_count;
        }
      }
      if (large_cand_count >= 3U) {
        std::stable_sort(markov_cands.begin(), markov_cands.end(),
                         [](const MarkovTargetCand& a, const MarkovTargetCand& b) {
                           return a.logical_bytes > b.logical_bytes;
                         });
      } else {
        std::stable_sort(markov_cands.begin(), markov_cands.end(),
                         [](const MarkovTargetCand& a, const MarkovTargetCand& b) {
                           if (a.was_l3 != b.was_l3) {
                             return a.was_l3;
                           }
                           if (a.was_spilled != b.was_spilled) {
                             return a.was_spilled;
                           }
                           return a.logical_bytes > b.logical_bytes;
                         });
      }
    }
    // Oversized BDA_TABLE_V1 launches (> kMaxTargets tiered objects, e.g., batched AdamW)
    // cannot be represented in LaunchGroupMarkov and would poison its history and the
    // 8-entry stride_streams_ table with per-tensor arg_slots. Keep predictors untouched
    // and stream Phase 1c L3 reads in parallel strictly inside l2_budget_bytes.
    const bool oversized_bda_batch =
        (bda_header != nullptr && tiered_non_discard_count > LaunchGroupMarkov::kMaxTargets);
    if (oversized_bda_batch) {
      pending_post_launch_prefetch_.cur_target_count = 0U;
    } else {
      const std::size_t target_n =
          std::min<std::size_t>(markov_cands.size(), LaunchGroupMarkov::kMaxTargets);
      for (std::size_t tidx = 0U; tidx < target_n; ++tidx) {
        if (markov_cands[tidx].writable) {
          launch_group_write_mask |= (UINT32_C(1) << tidx);
        }
        pending_post_launch_prefetch_.cur_targets[tidx] = markov_cands[tidx].id;
        pending_post_launch_prefetch_.cur_target_arg_slots[tidx] = markov_cands[tidx].arg_slot;
      }
      pending_post_launch_prefetch_.cur_target_count = target_n;
    }
    const bool multi_tensor_launch = (tiered_non_discard_count > 1U);
    auto resolve_ref_phase1 = [&](UniqueBufRef& ref) -> mf_shared_status_v1 {
      const std::uint8_t eff_arg_slot = oversized_bda_batch ? UINT8_C(255) : ref.arg_slot;
      const mf_shared_status_v1 res = ensure_object_resident(
          *ref.object, ref.writable, ref.discard_ok, &ref.deferred_prefetch, eff_arg_slot,
          multi_tensor_launch);
      if (res != MF_SHARED_SUCCESS) {
        return res;
      }
      if (ref.writable && ref.readable && !ref.discard_ok) {
        ref.object->nvme_gpu_transient = false;
        ref.object->nvme_in_place_updated = true;
      } else if (ref.writable && (!ref.readable || ref.discard_ok)) {
        ref.object->nvme_gpu_transient = true;
        ref.object->nvme_in_place_updated = false;
        ref.object->nvme_seen_readonly_gpu = false;
      } else if (ref.readable && !ref.writable) {
        ref.object->nvme_seen_readonly_gpu = true;
      }
      if (ref.object->memory_tier == MemoryTier::kL2ZeroCopy) {
        uses_l2_tier = true;
        if (ref.object->tier_pin_count == 0U) {
          launch_l2_pinned_bytes += ref.object->logical_byte_size;
        }
      }
      ++ref.object->tier_pin_count;
      out_pinned_ids.push_back(ref.object);
      ref.resolved = true;
      return MF_SHARED_SUCCESS;
    };
    auto enqueue_phase1c_lookahead = [&](std::size_t start_idx,
                                         std::uint64_t self_reserve) noexcept {
      if (observer_ || nvme_supervisor_ == nullptr ||
          nvme_prefetch_slots_ == 0U || unique_refs.size() <= 1U) {
        return;
      }
      const std::size_t max_pf_slots =
          std::min<std::size_t>(nvme_prefetch_slots_, NvmePrefetcher::kMaxSlots);
      if (nvme_prefetcher_.active_slot_count() >= max_pf_slots) {
        return;
      }
      const std::size_t scan_limit =
          std::min<std::size_t>(unique_refs.size(), start_idx + max_pf_slots * 2U);
      for (std::size_t j = start_idx; j < scan_limit; ++j) {
        if (nvme_prefetcher_.enabled() && nvme_prefetcher_.active_slot_count() >= max_pf_slots) {
          break;
        }
        const UniqueBufRef& ahead = unique_refs[j];
        if (ahead.resolved || ahead.discard_ok || ahead.object == nullptr ||
            !ahead.object->alive || ahead.object->kind != ObjectKind::kDeviceMemory ||
            ahead.object->memory_tier != MemoryTier::kL3Nvme ||
            ahead.object->nvme_zero_backed || ahead.object->tier_pin_count != 0U ||
            ahead.object->logical_byte_size < nvme_policy_.min_tier_bytes ||
            ahead.object->logical_byte_size > nvme_policy_.l2_budget_bytes) {
          continue;
        }
        const auto gen = static_cast<std::uint32_t>(ahead.object->generation);
        const bool spill_comp_ready =
            ahead.object->nvme_spill_in_flight &&
            nvme_spiller_.can_prefetch_queued_comp(ahead.object->id, gen);
        const bool disk_l3_ready =
            !ahead.object->nvme_spill_in_flight && ahead.object->nvme_spilled &&
            !ahead.object->nvme_dirty;
        if (!spill_comp_ready && !disk_l3_ready) {
          continue;
        }
        if (nvme_prefetcher_.has_object(ahead.object->id, gen)) {
          continue;
        }
        if (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + self_reserve +
                ahead.object->logical_byte_size >
            nvme_policy_.l2_budget_bytes) {
          break;
        }
        if (!nvme_prefetcher_.enabled()) {
          nvme_prefetcher_.start(nvme_supervisor_, view_id_.daemon_incarnation, process_session_id_,
                                 nvme_prefetch_slots_, &Session::notify_spiller_demand_zero,
                                 &nvme_spiller_);
          if (!nvme_prefetcher_.enabled()) {
            break;
          }
        }
        L2SlabPool::Entry pf_entry;
        if (!acquire_l2_entry(ahead.object->logical_byte_size, pf_entry,
                              /*prefer_registered=*/true, /*register_now=*/false)) {
          break;
        }
        bool enqueued = false;
        if (spill_comp_ready) {
          const void* comp_ptr = nullptr;
          std::uint32_t comp_bytes = 0U;
          std::uint64_t comp_logical = 0U;
          bool comp_precomp_ready = false;
          std::size_t comp_slot_idx = NvmeSpiller::kMaxSlots;
          if (nvme_spiller_.pin_comp_for_prefetch(ahead.object->id, gen, comp_ptr, comp_bytes,
                                                  comp_logical, comp_precomp_ready,
                                                  comp_slot_idx) &&
              comp_logical == ahead.object->logical_byte_size) {
            enqueued = nvme_prefetcher_.enqueue_spiller_comp(
                ahead.object->id, gen, ahead.object->logical_byte_size, pf_entry, &nvme_spiller_,
                comp_slot_idx, comp_ptr, comp_bytes, comp_precomp_ready);
            if (!enqueued) {
              nvme_spiller_.unpin_borrowed_comp(comp_slot_idx);
            }
          } else {
            reap_completed_spills();
            if (ahead.object->alive && ahead.object->memory_tier == MemoryTier::kL3Nvme &&
                !ahead.object->nvme_spill_in_flight && ahead.object->nvme_spilled &&
                !ahead.object->nvme_zero_backed && !ahead.object->nvme_dirty) {
              enqueued = nvme_prefetcher_.enqueue(ahead.object->id, gen,
                                                  ahead.object->logical_byte_size, pf_entry,
                                                  ahead.object->nvme_stored_bytes);
            }
          }
        } else {
          enqueued = nvme_prefetcher_.enqueue(ahead.object->id, gen,
                                              ahead.object->logical_byte_size, pf_entry,
                                              ahead.object->nvme_stored_bytes);
        }
        if (enqueued) {
          ++tier_stats_.l3_prefetch_enqueued;
        } else {
          recycle_l2_entry(std::move(pf_entry));
        }
      }
    };
    // Phase 1a: Pin already-resident (L1/L2) refs first so L3 loads in the same launch
    // never evict a sibling buffer needed by this launch.
    for (auto& ref : unique_refs) {
      if (ref.object->memory_tier != MemoryTier::kL3Nvme) {
        const mf_shared_status_v1 res = resolve_ref_phase1(ref);
        if (res != MF_SHARED_SUCCESS) {
          return res;
        }
      }
    }
    // Phase 1b: Claim prefetched L3 refs before non-prefetched L3 refs so a demand miss
    // cannot evict an already-prefetched sibling ref of the same multi-tensor launch.
    if (nvme_prefetcher_.active_slot_count() > 0U && unique_refs.size() > 1U) {
      for (auto& ref : unique_refs) {
        if (!ref.resolved && !ref.discard_ok &&
            nvme_prefetcher_.has_object(ref.object->id,
                                        static_cast<std::uint32_t>(ref.object->generation))) {
          const mf_shared_status_v1 res = resolve_ref_phase1(ref);
          if (res != MF_SHARED_SUCCESS) {
            return res;
          }
        }
      }
    }
    // Phase 1c: Bring remaining L3 refs resident & pinned.
    for (std::size_t idx = 0U; idx < unique_refs.size(); ++idx) {
      auto& ref = unique_refs[idx];
      if (!ref.resolved) {
        const auto ref_gen = static_cast<std::uint32_t>(ref.object->generation);
        const std::uint64_t self_reserve =
            (ref.object->memory_tier == MemoryTier::kL3Nvme &&
             !nvme_prefetcher_.has_object(ref.object->id, ref_gen))
                ? ref.object->logical_byte_size
                : UINT64_C(0);
        enqueue_phase1c_lookahead(idx + 1U, self_reserve);
        const mf_shared_status_v1 res = resolve_ref_phase1(ref);
        if (res != MF_SHARED_SUCCESS) {
          return res;
        }
      }
    }
    // Stash deferred prefetch refs; Phase 2 executes AFTER launch_async pushes
    // PendingGpuLaunch and flushes so GPU Launch i overlaps CPU retirement + prefetch i+1.
    // Push large refs (>= markov_min_bytes) first; allow < markov_min_bytes objects that
    // actually reloaded from L3 into deferred_refs with allow_markov = false (1-ahead stride
    // prefetch only, keeping markov_cands strictly filtered to >= markov_min_bytes).
    if (!oversized_bda_batch) {
      for (const auto& ref : unique_refs) {
        if (ref.deferred_prefetch.valid &&
            (!has_large_markov_ref || ref.object->logical_byte_size >= markov_min_bytes)) {
          pending_post_launch_prefetch_.deferred_refs.push_back(ref.deferred_prefetch);
        }
      }
      if (has_large_markov_ref) {
        for (const auto& ref : unique_refs) {
          if (ref.deferred_prefetch.valid && ref.object->logical_byte_size < markov_min_bytes) {
            DeferredPrefetch small_dp = ref.deferred_prefetch;
            small_dp.allow_markov = false;
            pending_post_launch_prefetch_.deferred_refs.push_back(small_dp);
          }
        }
      }
    }
  }

  if (!module->runtime_kernel) return MF_SHARED_MALFORMED;
  const runtime::BackendKind preferred_backend = module->runtime_kernel->preferred_backend();
  const bool is_plugin_backend = (preferred_backend == runtime::BackendKind::Plugin);
  auto& arguments = launch_arguments_;
  arguments.clear();
  arguments.reserve(header->entry_count);
  auto& extra_pin_objects = launch_extra_pin_objects_;
  extra_pin_objects.clear();
  extra_pin_objects.reserve(header->entry_count + 1U);
  std::uint32_t launch_count = 1U;
  bool all_untiered_buffers = true;
  for (std::uint32_t index = 0; index < header->entry_count; ++index) {
    const mf_argument_entry_v1& entry = entries[index];
    if (entry.kind == MF_ARGUMENT_KIND_U32 || entry.kind == MF_ARGUMENT_KIND_F32 ||
        entry.kind == MF_ARGUMENT_KIND_F64) {
      if (entry.kind == MF_ARGUMENT_KIND_F64) {
        arguments.emplace_back(backend::cpu::Float64Argument{.bits = entry.value});
      } else if (entry.kind == MF_ARGUMENT_KIND_F32) {
        const auto value = static_cast<std::uint32_t>(entry.value);
        arguments.emplace_back(backend::cpu::Float32Argument{.bits = value});
      } else {
        const auto value = static_cast<std::uint32_t>(entry.value);
        arguments.emplace_back(value);
        launch_count = value;
      }
      continue;
    }
    if (entry.kind != MF_ARGUMENT_KIND_BUFFER) {
      return MF_SHARED_INVALID_ARGUMENT;
    }

    Object* memory = nullptr;
    const bool writable = (entry.flags & MF_ARGUMENT_BUFFER_WRITE) != 0U;
    if (nvme_fast_l1_only) {
      memory = fast_resolved_objects[index];
    } else {
      mf_shared_status_v1 status =
          resolve_memory(entry.object_id, entry.object_generation, writable, memory);
      if (status == MF_SHARED_SUCCESS && (entry.flags & MF_ARGUMENT_BUFFER_READ) != 0U &&
          memory->kind == ObjectKind::kHostMemory &&
          (memory->access_flags & MF_CLIENT_CONTROL_FLAG_READ) == 0U) {
        status = MF_SHARED_INVALID_ARGUMENT;
      }
      if (status != MF_SHARED_SUCCESS) {
        return status;
      }
    }
    if (entry.value > memory->byte_size()) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (memory->kind == ObjectKind::kDeviceMemory && memory->memory_tier != MemoryTier::kNone) {
      all_untiered_buffers = false;
    }
    if (!nvme_tier_enabled_ || nvme_fast_l1_only || memory->kind != ObjectKind::kDeviceMemory) {
      extra_pin_objects.push_back(memory);
    }
    if (writable && memory->kind == ObjectKind::kHostMemory) {
      last_launch_writes_host_memory_ = true;
    }
    if (memory->memory_tier == MemoryTier::kL2ZeroCopy && memory->l2_host_slab.valid() &&
        !memory->has_device_buffer()) {
      (void)ensure_l2_gpu_registered(*memory);
    }
    if (memory->has_device_buffer() && is_plugin_backend) {
      if ((entry.value % alignof(std::uint32_t)) != 0U) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      arguments.emplace_back(memory->device_buffer.arg(writable, entry.value));
      continue;
    }
    if (memory->data() == nullptr) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    auto* start = const_cast<std::uint8_t*>(memory->data()) + entry.value;
    if (reinterpret_cast<std::uintptr_t>(start) % alignof(std::uint32_t) != 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    const auto word_count =
        static_cast<std::size_t>((memory->byte_size() - entry.value) / sizeof(std::uint32_t));
    arguments.emplace_back(backend::cpu::BufferArgument{
        .words = std::span<std::uint32_t>(reinterpret_cast<std::uint32_t*>(start), word_count),
        .writable = writable,
    });
  }
  bool has_writable_patched_table = false;
  bool has_bda_table = false;
  bool ro_tables_fit_async = true;
  launch_bda_patches_.clear();
  patched_tables_.clear();
  if (bda_header != nullptr && bda_entries != nullptr) {
    has_bda_table = true;
    // Matches kMaxBdaSlotBytes in execution/vulkan/worker/src/worker.cpp.
    static constexpr std::uint64_t kMaxBdaTableBytes =
        UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024);
    std::uint64_t combined_ro_table_bytes = 0U;
    launch_bda_patches_.reserve(bda_header->entry_count);
    auto register_table_slot = [&](std::uint32_t arg_idx, PatchedTableSlot*& out_slot)
        -> mf_shared_status_v1 {
      for (auto& slot : patched_tables_) {
        if (slot.arg_index == arg_idx) {
          out_slot = &slot;
          return MF_SHARED_SUCCESS;
        }
      }
      const mf_argument_entry_v1& table_entry = entries[arg_idx];
      Object* table_memory = nullptr;
      const bool table_writable = (table_entry.flags & MF_ARGUMENT_BUFFER_WRITE) != 0U;
      const mf_shared_status_v1 res = resolve_memory(
          table_entry.object_id, table_entry.object_generation, table_writable, table_memory);
      if (res != MF_SHARED_SUCCESS) {
        return res;
      }
      if (table_memory->data() == nullptr ||
          (table_memory->kind == ObjectKind::kHostMemory &&
           (table_memory->access_flags & MF_CLIENT_CONTROL_FLAG_READ) == 0U) ||
          table_entry.value > table_memory->byte_size() ||
          (table_entry.value % alignof(std::uint32_t)) != 0U) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      const std::uint64_t slice_bytes = table_memory->byte_size() - table_entry.value;
      if (slice_bytes == 0U || slice_bytes > kMaxBdaTableBytes ||
          (slice_bytes % sizeof(std::uint32_t)) != 0U) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      if (table_writable) {
        has_writable_patched_table = true;
        ro_tables_fit_async = false;
      } else {
        const std::uint64_t aligned_bytes = (slice_bytes + UINT64_C(255)) & ~UINT64_C(255);
        if (aligned_bytes > kMaxBdaTableBytes - combined_ro_table_bytes) {
          ro_tables_fit_async = false;
        } else {
          combined_ro_table_bytes += aligned_bytes;
        }
      }
      PatchedTableSlot slot{};
      slot.arg_index = arg_idx;
      slot.table_memory = table_memory;
      slot.table_slice_offset = table_entry.value;
      slot.slice_size = static_cast<std::size_t>(slice_bytes);
      slot.writable = table_writable;
      patched_tables_.push_back(std::move(slot));
      out_slot = &patched_tables_.back();
      return MF_SHARED_SUCCESS;
    };

    for (std::uint32_t index = 0U; index < bda_header->entry_count; ++index) {
      const mf_bda_table_entry_v1& bda = bda_entries[index];
      Object* target = nullptr;
      const bool writable = (bda.access_flags & MF_BDA_TABLE_ACCESS_WRITE_V1) != 0U;
      const bool readable = (bda.access_flags & MF_BDA_TABLE_ACCESS_READ_V1) != 0U;
      mf_shared_status_v1 status =
          resolve_memory(bda.object_id, bda.object_generation, writable, target);
      if (status == MF_SHARED_SUCCESS && readable &&
          target->kind == ObjectKind::kHostMemory &&
          (target->access_flags & MF_CLIENT_CONTROL_FLAG_READ) == 0U) {
        status = MF_SHARED_INVALID_ARGUMENT;
      }
      if (status != MF_SHARED_SUCCESS) {
        return status;
      }
      const std::uint64_t target_size = target->byte_size();
      if (bda.byte_len == 0U || bda.byte_off > target_size ||
          bda.byte_len > target_size - bda.byte_off) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      if (!nvme_tier_enabled_ || target->kind != ObjectKind::kDeviceMemory) {
        extra_pin_objects.push_back(target);
      }
      if (writable && target->kind == ObjectKind::kHostMemory) {
        last_launch_writes_host_memory_ = true;
      }
      if (target->memory_tier == MemoryTier::kL2ZeroCopy && target->l2_host_slab.valid() &&
          (!target->has_device_buffer() || target->device_buffer.device_address() == 0U)) {
        (void)ensure_l2_gpu_registered(*target);
      }
      const std::uint64_t base_bda =
          target->has_device_buffer() ? target->device_buffer.device_address() : UINT64_C(0);
      if (base_bda == UINT64_C(0) ||
          bda.byte_off > std::numeric_limits<std::uint64_t>::max() - base_bda) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      const std::uint64_t live_bda = base_bda + bda.byte_off;
      PatchedTableSlot* slot = nullptr;
      status = register_table_slot(bda.table_arg_index, slot);
      if (status != MF_SHARED_SUCCESS) {
        return status;
      }
      if (bda.table_byte_off > slot->slice_size ||
          8U > slot->slice_size - bda.table_byte_off) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      launch_bda_patches_.push_back(
          runtime::BdaTablePatch{bda.table_arg_index, bda.table_byte_off, live_bda});
    }
  }
  backend::cpu::LaunchDimensions dimensions{};
  std::uint32_t grid_z = 1U;
  std::uint32_t block_z = 1U;
  if ((header->flags & MF_ARGUMENT_BLOCK_FLAG_LAUNCH_DIMENSIONS_XY_V1) != 0U) {
    const std::uint64_t gx_word = header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1];
    const std::uint64_t bx_word = header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1];
    if ((header->flags & MF_ARGUMENT_BLOCK_FLAG_LAUNCH_DIMENSIONS_Z_V1) != 0U) {
      dimensions.grid_x = mf_client_unpack_dim_x_v1(gx_word);
      grid_z = mf_client_unpack_dim_z_v1(gx_word);
      dimensions.block_x = mf_client_unpack_dim_x_v1(bx_word);
      block_z = mf_client_unpack_dim_z_v1(bx_word);
    } else {
      dimensions.grid_x = static_cast<std::uint32_t>(gx_word);
      dimensions.block_x = static_cast<std::uint32_t>(bx_word);
    }
    dimensions.grid_y =
        static_cast<std::uint32_t>(header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_Y_INDEX_V1]);
    dimensions.block_y =
        static_cast<std::uint32_t>(header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_Y_INDEX_V1]);
  } else {
    constexpr std::uint32_t block_size = 64U;
    dimensions.grid_x = static_cast<std::uint32_t>(std::max<std::uint64_t>(
        1U, (static_cast<std::uint64_t>(launch_count) + block_size - 1U) / block_size));
    dimensions.block_x = block_size;
  }
  if (module->prepared_module == nullptr) {
    return MF_SHARED_MALFORMED;
  }
  if (!module->runtime_kernel) return MF_SHARED_MALFORMED;
  if ((grid_z > 1U || block_z > 1U) &&
      (block_z != 1U || preferred_backend != runtime::BackendKind::Vulkan)) {
    return MF_SHARED_NOT_SUPPORTED;
  }
  const bool try_async =
      daemon_async_launch_ && !has_writable_patched_table &&
      (!has_bda_table || ro_tables_fit_async) &&
      preferred_backend == runtime::BackendKind::Vulkan;
  if (has_bda_table && !try_async) {
    for (auto& slot : patched_tables_) {
      slot.bytes.resize(slot.slice_size);
      std::memcpy(slot.bytes.data(), slot.table_memory->data() + slot.table_slice_offset,
                  slot.slice_size);
    }
    for (const auto& patch : launch_bda_patches_) {
      for (auto& slot : patched_tables_) {
        if (slot.arg_index != patch.arg_index) {
          continue;
        }
        const auto lo = static_cast<std::uint32_t>(patch.device_address & UINT64_C(0xffffffff));
        const auto hi = static_cast<std::uint32_t>(patch.device_address >> 32U);
        std::memcpy(slot.bytes.data() + patch.byte_offset, &lo, sizeof(lo));
        std::memcpy(slot.bytes.data() + patch.byte_offset + 4U, &hi, sizeof(hi));
        if (slot.writable) {
          slot.patched_offsets.push_back(patch.byte_offset);
        }
        break;
      }
    }
    for (auto& slot : patched_tables_) {
      const std::size_t word_count = slot.slice_size / sizeof(std::uint32_t);
      arguments[slot.arg_index] = backend::cpu::BufferArgument{
          .words = std::span<std::uint32_t>(reinterpret_cast<std::uint32_t*>(slot.bytes.data()),
                                            word_count),
          .writable = slot.writable,
      };
    }
  }
  std::array<Object*, CachedLaunchPlan::kMaxPins> cache_pin_objects{};
  std::uint8_t cache_pin_count = 0U;
  bool cache_pin_overflow = false;
  if (try_async) {
    if (++pin_dedup_clock_ == 0U) {
      pin_dedup_clock_ = 1U;
      objects_.for_each([](std::uint64_t, std::unique_ptr<Object>& obj) {
        if (obj != nullptr) {
          obj->pin_dedup_epoch = 0U;
        }
      });
    }
    const std::uint64_t epoch = pin_dedup_clock_;
    if (nvme_tier_enabled_ && !nvme_fast_l1_only) {
      out_pinned_ids.for_each([&](Object* existing) noexcept {
        if (existing != nullptr) {
          existing->pin_dedup_epoch = epoch;
        }
      });
    }
    extra_pin_objects.push_back(module);
    for (Object* pin_obj : extra_pin_objects) {
      if (pin_obj->pin_dedup_epoch != epoch) {
        pin_obj->pin_dedup_epoch = epoch;
        ++pin_obj->tier_pin_count;
        out_pinned_ids.push_back(pin_obj);
        if (cache_pin_count < CachedLaunchPlan::kMaxPins) {
          cache_pin_objects[cache_pin_count] = pin_obj;
          ++cache_pin_count;
        } else {
          cache_pin_overflow = true;
        }
      }
    }
  }
  // Async BDA launches use BARRIER_ALL so UniQueue emits intra-batch barriers before
  // and after indirect PhysicalStorageBuffer64 accesses without splitting the cmdbuf.
  const backend::LaunchMode async_mode =
      has_bda_table ? backend::LaunchMode::AsyncBarrierAll : backend::LaunchMode::Async;
  if (try_async && __builtin_expect(cached_stop_token_.stop_requested(), 0)) {
    return MF_SHARED_STALE_HANDLE;
  }
  const ScopedVulkanLaunchDimZ dim_z_scope(grid_z, block_z);
#if METAFLUX_DAEMON_VULKAN_EXECUTION
  ScopedVulkanAsyncLaunchCapture vk_capture;
#endif
  const auto result =
      try_async
          ? (launch_bda_patches_.empty()
                 ? runtime_session_.launch_async(*module->runtime_kernel, arguments, dimensions,
                                                 std::stop_token{}, async_mode)
                 : runtime_session_.launch_async_with_bda_table(
                       *module->runtime_kernel, arguments, dimensions, std::stop_token{},
                       launch_bda_patches_, async_mode))
          : runtime_session_.launch(*module->runtime_kernel, arguments, dimensions,
                                    process_stop_token());
#if METAFLUX_DAEMON_VULKAN_EXECUTION
  if (vk_capture.info.captured && vk_capture.info.route != nullptr &&
      vulkan_host_fence_ptr_ == nullptr) {
    vulkan_route_ref_ = vk_capture.info.route;
    vulkan_host_fence_ptr_ = vk_capture.info.route->host_fence_ptr();
  }
#endif
  if ((grid_z > 1U || block_z > 1U) && result.ok() &&
      result.backend != runtime::BackendKind::Vulkan) {
    return MF_SHARED_NOT_SUPPORTED;
  }
  if (result.ok() && has_writable_patched_table) {
    for (auto& slot : patched_tables_) {
      if (!slot.writable || slot.table_memory == nullptr ||
          slot.table_memory->mutable_data() == nullptr) {
        continue;
      }
      std::sort(slot.patched_offsets.begin(), slot.patched_offsets.end());
      std::uint8_t* dst_base = slot.table_memory->mutable_data() + slot.table_slice_offset;
      const std::size_t total = slot.bytes.size();
      std::size_t cursor = 0U;
      for (std::uint32_t off : slot.patched_offsets) {
        const std::size_t p_start = static_cast<std::size_t>(off);
        const std::size_t p_end = std::min<std::size_t>(p_start + 8U, total);
        if (p_start > cursor) {
          std::memcpy(dst_base + cursor, slot.bytes.data() + cursor, p_start - cursor);
        }
        if (p_end > cursor) {
          cursor = p_end;
        }
      }
      if (cursor < total) {
        std::memcpy(dst_base + cursor, slot.bytes.data() + cursor, total - cursor);
      }
    }
  }
  memory_active = result.memory_active;
  if (result.ok() && nvme_tier_enabled_) {
    if (pending_post_launch_prefetch_.cur_target_count > 0U) {
      const std::uint32_t cur_anchor =
          LaunchGroupMarkov::encode_anchor(pending_post_launch_prefetch_.cur_targets[0]);
      const std::uint32_t group_sig =
          static_cast<std::uint32_t>(pending_post_launch_prefetch_.cur_target_count) |
          (launch_group_write_mask << 8U);
      if (last_launch_anchor_id_ != 0U &&
          (cur_anchor != last_launch_anchor_id_ || group_sig != last_launch_group_sig_)) {
        bool skip_discard_suppressed = false;
        for (std::size_t ti = 0U; ti < pending_post_launch_prefetch_.cur_target_count; ++ti) {
          if (const Object* tobj = find(pending_post_launch_prefetch_.cur_targets[ti]);
              tobj != nullptr && tobj->nvme_discard_suppressed) {
            skip_discard_suppressed = true;
            break;
          }
        }
        const std::span<const std::uint64_t> cur_span(
            pending_post_launch_prefetch_.cur_targets.data(),
            pending_post_launch_prefetch_.cur_target_count);
        if (!skip_discard_suppressed) {
          if (prev_launch_anchor_id_ != 0U) {
            launch_group_markov_.record(
                LaunchGroupKey{prev_launch_anchor_id_, last_launch_anchor_id_,
                               last_launch_group_sig_},
                cur_span, group_sig);
          }
          if (group_sig == last_launch_group_sig_ ||
              !launch_group_markov_.has_order1(last_launch_anchor_id_, last_launch_group_sig_)) {
            launch_group_markov_.record(
                LaunchGroupKey{0U, last_launch_anchor_id_, last_launch_group_sig_}, cur_span,
                group_sig);
          } else {
            launch_group_markov_.observe_order1(last_launch_anchor_id_, last_launch_group_sig_,
                                                cur_span, group_sig);
          }
        }
        prev_launch_anchor_id_ = last_launch_anchor_id_;
        last_launch_anchor_id_ = cur_anchor;
        last_launch_group_sig_ = group_sig;
      } else if (last_launch_anchor_id_ == 0U) {
        last_launch_anchor_id_ = cur_anchor;
        last_launch_group_sig_ = group_sig;
      }
      pending_post_launch_prefetch_.prev_anchor = prev_launch_anchor_id_;
      pending_post_launch_prefetch_.cur_anchor = cur_anchor;
      pending_post_launch_prefetch_.group_sig = group_sig;
    }
    pending_post_launch_prefetch_.valid =
        (pending_post_launch_prefetch_.cur_target_count > 0U ||
         !pending_post_launch_prefetch_.deferred_refs.empty());
  }
  if (result.ok() && result.async_ticket != 0U) {
    out_async_ticket = result.async_ticket;
    gpu_batch_dirty_ = true;
    ++tier_stats_.async_launches;
    ++unflushed_async_launches_;
    pin_guard.active = false;
    if (try_async && bda_header == nullptr && argument_block->arg_block_validated &&
        !cache_pin_overflow &&
        (!nvme_tier_enabled_ || all_untiered_buffers || nvme_fast_l1_only)) {
      std::array<Object*, CachedLaunchPlan::kMaxPins> l1_objs{};
      std::uint16_t l1_wmask = 0U;
      std::uint8_t l1_cnt = 0U;
      bool l1_overflow = false;
      if (nvme_tier_enabled_ && !all_untiered_buffers && nvme_fast_l1_only) {
        for (std::uint32_t index = 0U; index < header->entry_count; ++index) {
          Object* mem = fast_resolved_objects[index];
          if (mem == nullptr || mem->kind != ObjectKind::kDeviceMemory ||
              mem->memory_tier == MemoryTier::kNone) {
            continue;
          }
          const bool writable = (entries[index].flags & MF_ARGUMENT_BUFFER_WRITE) != 0U;
          std::uint8_t existing = l1_cnt;
          for (std::uint8_t j = 0U; j < l1_cnt; ++j) {
            if (l1_objs[j] == mem) {
              existing = j;
              break;
            }
          }
          if (existing < l1_cnt) {
            if (writable) {
              l1_wmask |= static_cast<std::uint16_t>(UINT16_C(1) << existing);
            }
          } else if (l1_cnt < CachedLaunchPlan::kMaxPins) {
            l1_objs[l1_cnt] = mem;
            if (writable) {
              l1_wmask |= static_cast<std::uint16_t>(UINT16_C(1) << l1_cnt);
            }
            ++l1_cnt;
          } else {
            l1_overflow = true;
            break;
          }
        }
      }
      if (!l1_overflow) {
        if (argument_block->cached_launch == nullptr) {
          argument_block->cached_launch = std::make_unique<CachedLaunchPlan>();
        }
        CachedLaunchPlan& plan = *argument_block->cached_launch;
        plan.mutation_epoch = objects_mutation_epoch_;
        plan.module_generation = command.arguments[0];
        plan.module = module;
        plan.dimensions = dimensions;
        plan.grid_z = grid_z;
        plan.block_z = block_z;
        plan.arguments = arguments;
        plan.pin_objects = cache_pin_objects;
        plan.pin_count = cache_pin_count;
        plan.l1_objects = l1_objs;
        plan.l1_write_mask = l1_wmask;
        plan.l1_count = l1_cnt;
        plan.writes_host_memory = last_launch_writes_host_memory_;
        plan.all_untiered = all_untiered_buffers;
        plan.l1_fast_eligible = (!nvme_tier_enabled_ || all_untiered_buffers || nvme_fast_l1_only);
#if METAFLUX_DAEMON_VULKAN_EXECUTION
        plan.vk_direct_ready = false;
        plan.vk_prepared.valid = false;
        plan.vk_prepared_attempted = false;
        plan.vk_route.reset();
        plan.vk_module.reset();
        plan.vk_dispatch_threads = 0U;
        plan.vk_view_count = 0U;
        if (vk_capture.info.captured && vk_capture.info.route != nullptr &&
            vk_capture.info.module != nullptr &&
            plan.arguments.size() <= CachedLaunchPlan::kMaxDirectViews) {
          bool all_direct = true;
          for (std::size_t vi = 0U; vi < plan.arguments.size(); ++vi) {
            const auto& arg = plan.arguments[vi];
            if (const auto* buf = std::get_if<backend::cpu::BufferArgument>(&arg)) {
              plan.vk_views[vi] = backend::vulkan::VulkanLaunchBuffer{
                  reinterpret_cast<std::byte*>(buf->words.data()),
                  buf->words.size_bytes(),
                  buf->writable,
                  0,
              };
            } else if (const auto* u32v = std::get_if<std::uint32_t>(&arg)) {
              plan.vk_scalar_storage[vi] = static_cast<std::uint64_t>(*u32v);
              plan.vk_views[vi] = backend::vulkan::VulkanLaunchBuffer{
                  reinterpret_cast<std::byte*>(&plan.vk_scalar_storage[vi]),
                  sizeof(std::uint32_t),
                  false,
                  0,
              };
            } else if (const auto* f32v = std::get_if<backend::cpu::Float32Argument>(&arg)) {
              plan.vk_scalar_storage[vi] = static_cast<std::uint64_t>(f32v->bits);
              plan.vk_views[vi] = backend::vulkan::VulkanLaunchBuffer{
                  reinterpret_cast<std::byte*>(&plan.vk_scalar_storage[vi]),
                  sizeof(std::uint32_t),
                  false,
                  0,
              };
            } else if (const auto* f64v = std::get_if<backend::cpu::Float64Argument>(&arg)) {
              plan.vk_scalar_storage[vi] = f64v->bits;
              plan.vk_views[vi] = backend::vulkan::VulkanLaunchBuffer{
                  reinterpret_cast<std::byte*>(&plan.vk_scalar_storage[vi]),
                  sizeof(std::uint64_t),
                  false,
                  0,
              };
            } else {
              all_direct = false;
              break;
            }
          }
          if (all_direct) {
            plan.vk_route = vk_capture.info.route;
            plan.vk_module = vk_capture.info.module;
            plan.vk_dispatch_threads = vk_capture.info.dispatch_threads;
            plan.vk_view_count = static_cast<std::uint8_t>(plan.arguments.size());
            plan.vk_direct_ready = true;
            // Defer prepare_fast_dispatch() until launch #2 so 1-shot argument blocks pay zero
            // extra route lock / buffer lookup cost.
            plan.vk_prepared_attempted = false;
          }
        }
#endif
      }
    }
    if (!launch_bda_patches_.empty()) {
      ++unflushed_bda_launches_;
      if (unflushed_bda_launches_ >= kMaxUnflushedBdaLaunches) {
        pending_l2_flush_ = true;
      }
    }
    if (uses_l2_tier) {
      ++unflushed_l2_launches_;
      unflushed_l2_pinned_bytes_ += launch_l2_pinned_bytes;
      constexpr std::uint64_t kLargeL2ThresholdBytes =
          UINT64_C(128) * UINT64_C(1024) * UINT64_C(1024);
      const bool pure_ro_128m =
          (nvme_policy_.l2_budget_bytes >= kLargeL2ThresholdBytes) &&
          (nvme_policy_.l2_budget_bytes < UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024)) &&
          (unflushed_l2_launches_ >= UINT32_C(2)) &&
          is_pure_ro_l2_streaming(last_launch_writes_host_memory_);
      const std::uint32_t l2_launch_limit = l2_flush_launch_limit(pure_ro_128m);
      const std::uint64_t l2_byte_limit =
          (nvme_policy_.l2_budget_bytes >= UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024))
              ? ((nvme_policy_.l2_budget_bytes / UINT64_C(4)) * UINT64_C(3))
              : (nvme_policy_.l2_budget_bytes / UINT64_C(2));
      if (unflushed_l2_launches_ >= l2_launch_limit ||
          unflushed_l2_pinned_bytes_ >= l2_byte_limit) {
        pending_l2_flush_ = true;
      }
    }
  }
  if (result.ok() && trace_execution_) {
    emit_execution_trace(result.backend, result.executor_name, command, module->kernel_operation);
  }
  if (!result.ok() && !result.diagnostic.empty()) {
    if (trace_execution_) {
      flush_trace_buffer();
    }
    std::cerr<<"metafluxd: runtime launch failed diagnostic="<<result.diagnostic<<'\n';
  }
  return result.status;
}

} // namespace metaflux::service::detail

namespace metaflux::service {
namespace {
using namespace detail;

class Listener final {
public:
  Listener() = default;
  Listener(UniqueFd fd, std::string owned_path) noexcept
      : fd_(std::move(fd)), owned_path_(std::move(owned_path)) {}
  ~Listener() {
    fd_.reset();
    if (!owned_path_.empty()) {
      (void)unlink(owned_path_.c_str());
    }
  }
  Listener(const Listener&) = delete;
  Listener& operator=(const Listener&) = delete;
  Listener(Listener&& other) noexcept
      : fd_(std::move(other.fd_)), owned_path_(std::exchange(other.owned_path_, {})) {}
  Listener& operator=(Listener&& other) noexcept {
    if (this != &other) {
      fd_ = std::move(other.fd_);
      if (!owned_path_.empty()) {
        (void)unlink(owned_path_.c_str());
      }
      owned_path_ = std::exchange(other.owned_path_, {});
    }
    return *this;
  }

  [[nodiscard]] int fd() const noexcept { return fd_.get(); }
  [[nodiscard]] bool valid() const noexcept { return fd_.valid(); }

private:
  UniqueFd fd_;
  std::string owned_path_;
};

[[nodiscard]] bool parse_decimal(std::string_view text, std::uint64_t& out_value) noexcept {
  if (text.empty()) {
    return false;
  }
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto [position, error] = std::from_chars(begin, end, out_value);
  return error == std::errc{} && position == end;
}

[[nodiscard]] bool validate_listener(int fd) noexcept {
  int socket_type = 0;
  int accepting = 0;
  socklen_t size = sizeof(socket_type);
  if (fd < 0 || getsockopt(fd, SOL_SOCKET, SO_TYPE, &socket_type, &size) != 0 ||
      size != sizeof(socket_type) || socket_type != SOCK_SEQPACKET) {
    return false;
  }
  size = sizeof(accepting);
  if (getsockopt(fd, SOL_SOCKET, SO_ACCEPTCONN, &accepting, &size) != 0 || accepting == 0) {
    return false;
  }
  const int descriptor_flags = fcntl(fd, F_GETFD);
  const int status_flags = fcntl(fd, F_GETFL);
  return descriptor_flags >= 0 && status_flags >= 0 &&
         fcntl(fd, F_SETFD, descriptor_flags | FD_CLOEXEC) == 0 &&
         fcntl(fd, F_SETFL, status_flags | O_NONBLOCK) == 0;
}

struct ActivationResult final {
  bool configured = false;
  std::optional<Listener> listener;
};

[[nodiscard]] ActivationResult systemd_listener() {
  const char* listen_pid = std::getenv("LISTEN_PID");
  const char* listen_fds = std::getenv("LISTEN_FDS");
  ActivationResult result{};
  if (listen_pid == nullptr && listen_fds == nullptr) {
    return result;
  }
  result.configured = true;
  std::uint64_t pid = 0;
  std::uint64_t count = 0;
  if (listen_pid == nullptr || listen_fds == nullptr || !parse_decimal(listen_pid, pid) ||
      !parse_decimal(listen_fds, count) || pid != static_cast<std::uint64_t>(getpid()) ||
      count != 1U || !validate_listener(3)) {
    return result;
  }
  (void)unsetenv("LISTEN_PID");
  (void)unsetenv("LISTEN_FDS");
  (void)unsetenv("LISTEN_FDNAMES");
  result.listener.emplace(UniqueFd(3), std::string{});
  return result;
}

[[nodiscard]] std::optional<Listener> standalone_listener(std::string_view path) {
  if (path.empty() || path.size() >= sizeof(sockaddr_un::sun_path) || path.front() != '/') {
    return std::nullopt;
  }
  struct stat existing{};
  const std::string owned_path(path);
  if (lstat(owned_path.c_str(), &existing) == 0 || errno != ENOENT) {
    return std::nullopt;
  }
  UniqueFd listener(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
  if (!listener.valid()) {
    return std::nullopt;
  }
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  std::memcpy(address.sun_path, path.data(), path.size());
  address.sun_path[path.size()] = '\0';
  const auto address_size =
      static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path.size() + 1U);
  if (bind(listener.get(), reinterpret_cast<const sockaddr*>(&address), address_size) != 0) {
    return std::nullopt;
  }
  if (chmod(owned_path.c_str(), S_IRUSR | S_IWUSR) != 0 || listen(listener.get(), 32) != 0) {
    (void)unlink(owned_path.c_str());
    return std::nullopt;
  }
  return Listener(std::move(listener), owned_path);
}

[[nodiscard]] std::optional<std::uint64_t> daemon_incarnation() noexcept {
  std::uint64_t value = 0;
  std::size_t filled = 0;
  while (filled < sizeof(value)) {
    const long result = syscall(SYS_getrandom, reinterpret_cast<std::uint8_t*>(&value) + filled,
                                sizeof(value) - filled, 0);
    if (result < 0 && errno == EINTR) {
      continue;
    }
    if (result <= 0) {
      return std::nullopt;
    }
    filled += static_cast<std::size_t>(result);
  }
  if (value == 0U) {
    return std::nullopt;
  }
  return value;
}

struct ActiveSession final {
  std::shared_ptr<std::atomic_bool> finished;
  std::jthread thread;
};

void serve_peer(UniqueFd peer, ucred credentials, std::shared_ptr<CpuExecutionEngine> execution,
                std::shared_ptr<RegistryAuthority> registry_authority,
                std::shared_ptr<ProcessAuthority> process_authority,
                std::shared_ptr<ResourceAuthority> resource_authority,
                std::shared_ptr<CopyPathStatistics> copy_path_statistics,
                SessionLease session_lease, NvmeTierSupervisor* nvme_supervisor,
                std::shared_ptr<SharedVulkanRuntime> shared_vulkan_runtime,
                const std::shared_ptr<std::atomic_bool>& finished,
                std::stop_token stop_token) noexcept {
  try {
    const std::uint64_t started = monotonic_time_ns_coarse();
    const std::uint64_t handshake_deadline =
        started > std::numeric_limits<std::uint64_t>::max() - kHandshakeTimeoutNs
            ? std::numeric_limits<std::uint64_t>::max()
            : started + kHandshakeTimeoutNs;
    pollfd descriptor{.fd = peer.get(), .events = POLLIN, .revents = 0};
    while (shutdown_requested == 0 && !stop_token.stop_requested()) {
      const std::uint64_t now = monotonic_time_ns_coarse();
      if (now >= handshake_deadline) {
        finished->store(true, std::memory_order_release);
        return;
      }
      constexpr std::uint64_t nanoseconds_per_millisecond = UINT64_C(1000000);
      const std::uint64_t remaining = handshake_deadline - now;
      const std::uint64_t rounded =
          remaining / nanoseconds_per_millisecond +
          (remaining % nanoseconds_per_millisecond != UINT64_C(0) ? 1U : 0U);
      const int poll_timeout =
          static_cast<int>(std::min<std::uint64_t>(rounded, kAcceptPollMilliseconds));
      int result = -1;
      do {
        result = poll(&descriptor, 1U, poll_timeout);
      } while (result < 0 && errno == EINTR && shutdown_requested == 0);
      if (result < 0 || (descriptor.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        finished->store(true, std::memory_order_release);
        return;
      }
      if (result == 0) {
        continue;
      }
      if (monotonic_time_ns_coarse() >= handshake_deadline) {
        finished->store(true, std::memory_order_release);
        return;
      }
      ReceivedPacket packet;
      if (receive_packet(peer.get(), 0U, packet) != PacketStatus::kOk) {
        finished->store(true, std::memory_order_release);
        return;
      }
      mf_client_negotiation_request_v1 request{};
      std::memcpy(request.bytes, packet.bytes.data(), sizeof(request.bytes));
      if (mf_client_negotiation_request_validate_v1(&request) != MF_CLIENT_NEGOTIATION_OK) {
        mf_client_negotiation_response_v1 response{};
        mf_client_negotiation_response_init_v1(&response, MF_CLIENT_NEGOTIATION_MALFORMED, 0U, 0U,
                                               0U, 0U, 0U, 0U);
        (void)send_packet(peer.get(), response.bytes, {});
        finished->store(true, std::memory_order_release);
        return;
      }
      const std::uint64_t requested_capabilities =
          mf_client_load_le64_v1(request.bytes + 16) | mf_client_load_le64_v1(request.bytes + 24);
      const bool observer =
          (requested_capabilities & MF_CLIENT_CAP_PROCESS_SNAPSHOT_V1) != UINT64_C(0);
      Session session(std::move(peer), credentials, std::move(execution),
                      std::move(registry_authority), std::move(process_authority),
                      std::move(resource_authority), std::move(copy_path_statistics),
                      std::move(session_lease), observer, nvme_supervisor,
                      std::move(shared_vulkan_runtime));
      if (session.initialize() == MF_SHARED_SUCCESS) {
        session.serve(request, stop_token);
      }
      finished->store(true, std::memory_order_release);
      return;
    }
  } catch (...) {
  }
  finished->store(true, std::memory_order_release);
}

[[nodiscard]] bool install_signal_handlers() noexcept {
  struct sigaction action{};
  action.sa_handler = signal_handler;
  if (sigemptyset(&action.sa_mask) != 0 || sigaction(SIGINT, &action, nullptr) != 0 ||
      sigaction(SIGTERM, &action, nullptr) != 0) {
    return false;
  }
  struct sigaction ignore{};
  ignore.sa_handler = SIG_IGN;
  return sigemptyset(&ignore.sa_mask) == 0 && sigaction(SIGPIPE, &ignore, nullptr) == 0;
}

} // namespace

using namespace detail;

int run(std::string_view socket_path) {
  shutdown_requested = 0;
  CpuExecutionConfigurationResult execution_configuration;
  try {
    execution_configuration = cpu_execution_configuration_from_environment();
  } catch (const std::exception& error) {
    std::cerr << "metafluxd: CPU execution configuration failed: " << error.what() << '\n';
    return 64;
  }
  if (!execution_configuration.ok()) {
    std::cerr << "metafluxd: CPU execution configuration failed: "
              << execution_configuration.diagnostic << '\n';
    return 64;
  }
  std::shared_ptr<CpuExecutionEngine> execution;
  try {
    execution =
        std::make_shared<CpuExecutionEngine>(std::move(*execution_configuration.configuration));
  } catch (const std::bad_alloc&) {
    std::cerr << "metafluxd: CPU execution engine allocation failed\n";
    return 1;
  }
  std::string execution_diagnostic;
  if (!execution->initialize(execution_diagnostic)) {
    std::cerr << "metafluxd: CPU execution initialization failed: " << execution_diagnostic << '\n';
    return 1;
  }
  if (!install_signal_handlers()) {
    std::cerr << "metafluxd: signal setup failed\n";
    return 1;
  }
  const std::optional<std::uint64_t> incarnation = daemon_incarnation();
  if (!incarnation.has_value()) {
    std::cerr << "metafluxd: daemon incarnation allocation failed\n";
    return 1;
  }

  ActivationResult activation = systemd_listener();
  std::optional<Listener> listener;
  if (activation.configured) {
    listener = std::move(activation.listener);
  } else {
    listener = standalone_listener(socket_path);
  }
  if (!listener.has_value() || !listener->valid()) {
    std::cerr << "metafluxd: listener setup failed\n";
    return 1;
  }

  std::vector<ActiveSession> sessions;
  std::shared_ptr<SharedVulkanRuntime> shared_vulkan_runtime;
#if METAFLUX_DAEMON_VULKAN_EXECUTION
  if (shared_vulkan_route_env_enabled()) {
    try {
      shared_vulkan_runtime = std::make_shared<SharedVulkanRuntime>();
    } catch (const std::bad_alloc&) {
      shared_vulkan_runtime.reset();
    }
  }
#endif
  std::shared_ptr<RegistryAuthority> registry_authority;
  std::shared_ptr<ProcessAuthority> process_authority;
  std::shared_ptr<ResourceAuthority> resource_authority;
  std::shared_ptr<CopyPathStatistics> copy_path_statistics;
  try {
    registry_authority = std::make_shared<RegistryAuthority>();
    process_authority = std::make_shared<ProcessAuthority>(registry_authority);
    resource_authority = std::make_shared<ResourceAuthority>();
    copy_path_statistics = std::make_shared<CopyPathStatistics>();
  } catch (const std::bad_alloc&) {
    std::cerr << "metafluxd: registry authority allocation failed\n";
    return 1;
  }
  NvmeTierSupervisor nvme_supervisor;
  (void)nvme_supervisor.start_from_environment();
  const std::uint64_t virtual_memory_capacity =
      nvme_supervisor.virtual_memory_capacity_bytes(kMemoryCapacity);
  const mf_registry_view_id_v1 canonical_view_id{*incarnation, 1U};
  if (registry_authority->initialize(canonical_view_id, virtual_memory_capacity) !=
      MF_SHARED_SUCCESS) {
    std::cerr << "metafluxd: registry authority initialization failed\n";
    return 1;
  }
  while (shutdown_requested == 0) {
    std::erase_if(sessions, [](const ActiveSession& session) {
      return session.finished->load(std::memory_order_acquire);
    });
    pollfd descriptor{.fd = listener->fd(), .events = POLLIN, .revents = 0};
    int poll_result = -1;
    do {
      poll_result = poll(&descriptor, 1U, kAcceptPollMilliseconds);
    } while (poll_result < 0 && errno == EINTR && shutdown_requested == 0);
    if (poll_result < 0) {
      if (shutdown_requested != 0) {
        break;
      }
      std::cerr << "metafluxd: listener poll failed\n";
      return 1;
    }
    if (registry_authority->refresh_telemetry() != MF_SHARED_SUCCESS) {
      std::cerr << "metafluxd: telemetry refresh failed\n";
      return 1;
    }
    if (poll_result == 0) {
      continue;
    }
    if ((descriptor.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
      std::cerr << "metafluxd: listener became unusable\n";
      return 1;
    }
    if ((descriptor.revents & POLLIN) == 0) {
      continue;
    }

    for (;;) {
      std::erase_if(sessions, [](const ActiveSession& session) {
        return session.finished->load(std::memory_order_acquire);
      });
      UniqueFd peer(accept4(listener->fd(), nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK));
      if (!peer.valid()) {
        if (errno == EINTR) {
          continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;
        }
        std::cerr << "metafluxd: accept failed\n";
        return 1;
      }
      ucred credentials{};
      socklen_t credentials_size = sizeof(credentials);
      if (getsockopt(peer.get(), SOL_SOCKET, SO_PEERCRED, &credentials, &credentials_size) != 0 ||
          credentials_size != sizeof(credentials) || credentials.pid <= 0 ||
          static_cast<std::uint64_t>(credentials.uid) > std::numeric_limits<std::uint32_t>::max()) {
        continue;
      }
      auto session_lease =
          SessionLease::acquire(resource_authority, static_cast<std::uint32_t>(credentials.uid));
      if (!session_lease.has_value()) {
        continue;
      }
      auto finished = std::make_shared<std::atomic_bool>(false);
      sessions.push_back(ActiveSession{
          .finished = finished,
          .thread = std::jthread([peer = std::move(peer), credentials, execution,
                                  registry_authority, process_authority, resource_authority,
                                  copy_path_statistics, session_lease = std::move(*session_lease),
                                  nvme_ptr = &nvme_supervisor, shared_vulkan_runtime,
                                  finished](std::stop_token stop_token) mutable {
            serve_peer(std::move(peer), credentials, std::move(execution),
                       std::move(registry_authority), std::move(process_authority),
                       std::move(resource_authority), std::move(copy_path_statistics),
                       std::move(session_lease), nvme_ptr, std::move(shared_vulkan_runtime),
                       finished, stop_token);
          }),
      });
    }
  }

  sessions.clear();
  nvme_supervisor.stop();
#if METAFLUX_DAEMON_VULKAN_EXECUTION
  if (shared_vulkan_runtime) {
    shared_vulkan_runtime->reset();
    shared_vulkan_runtime.reset();
  }
#endif
#if METAFLUX_DAEMON_VULKAN_EXECUTION
  {
    const auto spv_stats = shared_vulkan_spirv_cache().stats();
    if (spv_stats.memory_hits + spv_stats.disk_hits + spv_stats.misses > 0U) {
      std::cerr << "metafluxd: vulkan-spirv-cache mem_hits=" << spv_stats.memory_hits
                << " disk_hits=" << spv_stats.disk_hits << " misses=" << spv_stats.misses
                << " writes=" << spv_stats.disk_writes
                << " corrupt=" << spv_stats.corrupt_rejections
                << " evictions=" << spv_stats.evictions << '\n';
    }
  }
#endif
  const auto statistics = execution->statistics();
  std::cerr
      << "metafluxd: cpu-execution mode=" << cpu_execution_mode_name(execution->mode())
      << " compiler-requests=" << statistics.compiler_requests
      << " cache-hits=" << statistics.cache_hits << " cache-misses=" << statistics.cache_misses
      << " loaded-modules=" << statistics.loaded_modules << " host-address-space-registrations="
      << copy_path_statistics->address_space_registrations.load(std::memory_order_relaxed)
      << " direct-host-source-operations="
      << copy_path_statistics->direct_host_source_operations.load(std::memory_order_relaxed)
      << " direct-host-source-bytes="
      << copy_path_statistics->direct_host_source_bytes.load(std::memory_order_relaxed)
      << " direct-host-destination-operations="
      << copy_path_statistics->direct_host_destination_operations.load(std::memory_order_relaxed)
      << " direct-host-destination-bytes="
      << copy_path_statistics->direct_host_destination_bytes.load(std::memory_order_relaxed)
      << " staged-host-source-operations="
      << copy_path_statistics->staged_host_source_operations.load(std::memory_order_relaxed)
      << " staged-host-source-bytes="
      << copy_path_statistics->staged_host_source_bytes.load(std::memory_order_relaxed)
      << " staged-host-destination-operations="
      << copy_path_statistics->staged_host_destination_operations.load(std::memory_order_relaxed)
      << " staged-host-destination-bytes="
      << copy_path_statistics->staged_host_destination_bytes.load(std::memory_order_relaxed)
      << '\n';
  return 0;
}

} // namespace metaflux::service
