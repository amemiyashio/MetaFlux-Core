#include "server_internal.hpp"

namespace metaflux::service::detail {

Session::~Session() {
  synchronize_in_flight_launches();
  if (process_registered_) {
    process_authority_->unregister_session(process_session_id_);
    process_registered_ = false;
    process_admission_.reset();
  }
#if METAFLUX_DAEMON_CDEV_BACKEND
  if (cdev_worker_ != nullptr && cdev_lifecycle_attached_) {
    (void)registry_authority_->detach_cdev_worker(*cdev_worker_);
    cdev_lifecycle_attached_ = false;
  }
  cdev_worker_.reset();
#endif
  mf_client_ring_close_v1(&completion_);
  mf_client_ring_close_v1(&submission_);
  objects_.for_each([this](std::uint64_t, std::unique_ptr<Object>& object) {
    if (object != nullptr && object->alive) {
      if (object->nvme_spilled) {
        erase_object_nvme(*object);
      }
      if (object->mapped_bytes.size() != 0U) {
        resource_authority_->release_mapping(static_cast<std::uint32_t>(credentials_.uid),
                                             object->mapped_bytes.size());
      }
    }
  });
#if METAFLUX_DAEMON_CDEV_BACKEND
  objects_.for_each([this](std::uint64_t, std::unique_ptr<Object>& object) {
    if (object != nullptr && object->cdev_backend_memory != 0U) {
      retire_cdev_object_memory(*object);
    }
  });
  objects_.for_each([this](std::uint64_t, std::unique_ptr<Object>& object) {
    if (object != nullptr) {
      retire_cdev_module(*object);
    }
  });
  release_cdev_payload_memory();
  destroy_cdev_backend();
  cdev_worker_session_.close();
#endif
  if (nvme_tier_enabled_) {
    std::cerr << "metafluxd: cuda-nvme-tier session=" << process_session_id_
              << " l1_hits=" << tier_stats_.l1_hits << " l2_hits=" << tier_stats_.l2_hits
              << " l3_loads=" << tier_stats_.l3_loads << " l3_spills=" << tier_stats_.l3_spills
              << " l3_clean_evicts=" << tier_stats_.l3_clean_evicts
              << " l1_promotions=" << tier_stats_.l1_promotions
              << " l2_zc_imports=" << tier_stats_.l2_zc_imports
              << " host_zc=" << tier_stats_.host_zc_registrations
              << " async_launches=" << tier_stats_.async_launches
              << " async_flushes=" << tier_stats_.async_flushes << '\n';
  }
  objects_.clear();
  device_memory_bytes_ = 0U;
  mapped_memory_bytes_ = 0U;
  l1_used_bytes_ = 0U;
  l2_used_bytes_ = 0U;
  l3_used_bytes_ = 0U;
}

void Session::unpin_launch_objects(const std::vector<std::uint64_t>& ids) noexcept {
  for (std::uint64_t id : ids) {
    Object* obj = find(id);
    if (obj != nullptr && obj->tier_pin_count > 0U) {
      --obj->tier_pin_count;
    }
  }
}

void Session::flush_gpu_batch_if_dirty() noexcept {
  if (gpu_batch_dirty_) {
    (void)runtime_session_.flush();
    gpu_batch_dirty_ = false;
    ++tier_stats_.async_flushes;
  }
}

mf_shared_status_v1 Session::retire_completed_gpu_launches(bool wait_all) noexcept {
  if (pending_completion_.has_value()) {
    const mf_shared_status_v1 st =
        mf_client_ring_try_submit_v1(&completion_, &*pending_completion_);
    if (st == MF_SHARED_SUCCESS) {
      pending_completion_.reset();
      if (terminate_after_response_) {
        return MF_SHARED_STALE_HANDLE;
      }
    } else {
      return st;
    }
  }
  if (in_flight_launches_.empty()) {
    return MF_SHARED_SUCCESS;
  }
  if (wait_all) {
    flush_gpu_batch_if_dirty();
  }
  while (!in_flight_launches_.empty()) {
    auto& front = in_flight_launches_.front();
    if (front.async_ticket != 0U) {
      if (wait_all) {
        const mf_shared_status_v1 wst = runtime_session_.wait_launch(front.async_ticket);
        if (wst != MF_SHARED_SUCCESS) {
          front.completion.arguments[0] = static_cast<std::uint32_t>(wst);
        }
        front.async_ticket = 0U;
      } else {
        if (gpu_batch_dirty_) {
          break;
        }
        bool done = false;
        const mf_shared_status_v1 pst = runtime_session_.poll_launch(front.async_ticket, done);
        if (pst != MF_SHARED_SUCCESS) {
          front.completion.arguments[0] = static_cast<std::uint32_t>(pst);
          front.async_ticket = 0U;
        } else if (!done) {
          break;
        } else {
          front.async_ticket = 0U;
        }
      }
    }
    unpin_launch_objects(front.pinned_ids);
    front.pinned_ids.clear();
    (void)registry_authority_->record_work(front.work_start_ns, monotonic_time_ns(),
                                           front.memory_active);
    if (!process_admitted()) {
      front.completion.arguments[0] = static_cast<std::uint32_t>(MF_SHARED_STALE_HANDLE);
      terminate_after_response_ = true;
    }
    const mf_ring_descriptor_v1 comp = front.completion;
    in_flight_launches_.pop_front();
    const mf_shared_status_v1 sub = mf_client_ring_try_submit_v1(&completion_, &comp);
    if (sub == MF_SHARED_WOULD_BLOCK) {
      pending_completion_ = comp;
      return MF_SHARED_WOULD_BLOCK;
    }
    if (sub != MF_SHARED_SUCCESS) {
      return sub;
    }
    if (terminate_after_response_) {
      return MF_SHARED_STALE_HANDLE;
    }
  }
  return MF_SHARED_SUCCESS;
}

void Session::synchronize_in_flight_launches() noexcept {
  if (in_flight_launches_.empty() && !gpu_batch_dirty_) {
    return;
  }
  flush_gpu_batch_if_dirty();
  for (auto& entry : in_flight_launches_) {
    if (entry.async_ticket != 0U) {
      const mf_shared_status_v1 wst = runtime_session_.wait_launch(entry.async_ticket);
      if (wst != MF_SHARED_SUCCESS) {
        entry.completion.arguments[0] = static_cast<std::uint32_t>(wst);
      }
      entry.async_ticket = 0U;
    }
    if (!entry.pinned_ids.empty()) {
      unpin_launch_objects(entry.pinned_ids);
      entry.pinned_ids.clear();
    }
  }
  (void)retire_completed_gpu_launches(false);
}

void Session::erase_object_nvme(Object& object) noexcept {
  if (!object.nvme_spilled || nvme_supervisor_ == nullptr) {
    return;
  }
  nvme_supervisor_->erase_tensor(view_id_.daemon_incarnation, process_session_id_, object.id,
                                 static_cast<std::uint32_t>(object.generation),
                                 object.logical_byte_size);
  object.nvme_spilled = false;
  object.nvme_dirty = false;
}

void Session::account_tier_release(const Object& object) noexcept {
  const std::uint64_t sz = object.logical_byte_size;
  if (sz == 0U) {
    return;
  }
  if (object.memory_tier == MemoryTier::kL1Gpu) {
    l1_used_bytes_ = (l1_used_bytes_ >= sz) ? (l1_used_bytes_ - sz) : 0U;
  } else if (object.memory_tier == MemoryTier::kL2ZeroCopy) {
    l2_used_bytes_ = (l2_used_bytes_ >= sz) ? (l2_used_bytes_ - sz) : 0U;
  } else if (object.memory_tier == MemoryTier::kL3Nvme) {
    l3_used_bytes_ = (l3_used_bytes_ >= sz) ? (l3_used_bytes_ - sz) : 0U;
  }
}

void Session::evict_l1_to_l2(std::uint64_t needed_bytes, std::uint64_t exclude_id) noexcept {
  if (!nvme_tier_enabled_) {
    return;
  }
  const std::uint64_t l1_budget = nvme_policy_.l1_budget_bytes;
  if (needed_bytes > l1_budget) {
    return;
  }
  const std::uint64_t target_used = l1_budget - needed_bytes;
  if (l1_used_bytes_ <= target_used) {
    return;
  }
  synchronize_in_flight_launches();
  while (l1_used_bytes_ > target_used) {
    Object* victim = nullptr;
    objects_.for_each([&](std::uint64_t, std::unique_ptr<Object>& obj) {
      if (obj == nullptr || !obj->alive || obj->kind != ObjectKind::kDeviceMemory ||
          obj->id == exclude_id || obj->memory_tier != MemoryTier::kL1Gpu ||
          obj->tier_pin_count != 0U || obj->logical_byte_size < nvme_policy_.min_tier_bytes ||
          !obj->device_buffer.valid() || obj->device_buffer.mapped_ptr() == nullptr) {
        return;
      }
      if (victim == nullptr || obj->tier_lru_tick < victim->tier_lru_tick) {
        victim = obj.get();
      }
    });
    if (victim == nullptr) {
      break;
    }
    const std::uint64_t sz = victim->logical_byte_size;
    evict_l2_to_l3(sz, exclude_id);
    AnonymousHostSlab slab;
    if (!slab.allocate(sz)) {
      break;
    }
    std::memcpy(slab.data(), victim->device_buffer.mapped_ptr(), static_cast<std::size_t>(sz));
    runtime::DeviceBuffer zc =
        runtime_session_.register_host_buffer(slab.data(), slab.mapped_size());
    if (zc.valid()) {
      ++tier_stats_.l2_zc_imports;
    }
    victim->device_buffer.reset();
    victim->l2_host_slab = std::move(slab);
    victim->device_buffer = std::move(zc);
    victim->memory_tier = MemoryTier::kL2ZeroCopy;
    victim->tier_touch_count = 0U;
    l1_used_bytes_ = (l1_used_bytes_ >= sz) ? (l1_used_bytes_ - sz) : 0U;
    l2_used_bytes_ += sz;
  }
}

void Session::evict_l2_to_l3(std::uint64_t needed_bytes, std::uint64_t exclude_id) noexcept {
  if (!nvme_tier_enabled_ || nvme_supervisor_ == nullptr) {
    return;
  }
  const std::uint64_t l2_budget = nvme_policy_.l2_budget_bytes;
  const std::uint64_t target_used = (needed_bytes < l2_budget) ? (l2_budget - needed_bytes) : 0U;
  if (l2_used_bytes_ <= target_used) {
    return;
  }
  synchronize_in_flight_launches();
  while (l2_used_bytes_ > target_used) {
    Object* victim = nullptr;
    objects_.for_each([&](std::uint64_t, std::unique_ptr<Object>& obj) {
      if (obj == nullptr || !obj->alive || obj->kind != ObjectKind::kDeviceMemory ||
          obj->id == exclude_id || obj->memory_tier != MemoryTier::kL2ZeroCopy ||
          obj->tier_pin_count != 0U || obj->logical_byte_size < nvme_policy_.min_tier_bytes ||
          !obj->l2_host_slab.valid()) {
        return;
      }
      if (victim == nullptr || obj->tier_lru_tick < victim->tier_lru_tick) {
        victim = obj.get();
      }
    });
    if (victim == nullptr) {
      break;
    }
    const std::uint64_t sz = victim->logical_byte_size;
    if (!victim->nvme_spilled || victim->nvme_dirty) {
      if (!nvme_supervisor_->put_tensor(view_id_.daemon_incarnation, process_session_id_,
                                        victim->id,
                                        static_cast<std::uint32_t>(victim->generation),
                                        victim->l2_host_slab.data(), sz)) {
        break;
      }
      victim->nvme_spilled = true;
      victim->nvme_dirty = false;
      ++tier_stats_.l3_spills;
    } else {
      ++tier_stats_.l3_clean_evicts;
    }
    // Unregister VK_EXT_external_memory_host BEFORE munmap() of l2_host_slab!
    victim->device_buffer.reset();
    victim->l2_host_slab.reset();
    victim->memory_tier = MemoryTier::kL3Nvme;
    l2_used_bytes_ = (l2_used_bytes_ >= sz) ? (l2_used_bytes_ - sz) : 0U;
    l3_used_bytes_ += sz;
  }
}

mf_shared_status_v1 Session::ensure_object_resident(Object& object, bool for_write) noexcept {
  if (!nvme_tier_enabled_ || object.kind != ObjectKind::kDeviceMemory ||
      object.memory_tier == MemoryTier::kNone) {
    return MF_SHARED_SUCCESS;
  }
  object.tier_lru_tick = ++tier_clock_;
  if (for_write) {
    object.nvme_dirty = true;
  }
  if (object.memory_tier == MemoryTier::kL1Gpu) {
    ++tier_stats_.l1_hits;
    return MF_SHARED_SUCCESS;
  }
  const std::uint64_t sz = object.logical_byte_size;
  if (object.memory_tier == MemoryTier::kL2ZeroCopy) {
    ++tier_stats_.l2_hits;
    ++object.tier_touch_count;
    // Zipfian promotion: frequently reused tensors migrate from L2 Zero-Copy into L1 HostCached BO.
    if (object.tier_touch_count >= 2U && object.tier_pin_count == 0U &&
        sz >= nvme_policy_.min_tier_bytes && sz <= nvme_policy_.l1_budget_bytes &&
        object.l2_host_slab.valid()) {
      evict_l1_to_l2(sz, object.id);
      if (l1_used_bytes_ + sz <= nvme_policy_.l1_budget_bytes) {
        runtime::DeviceBuffer l1_buf = runtime_session_.allocate_buffer(sz);
        if (l1_buf.valid() && l1_buf.mapped_ptr() != nullptr) {
          synchronize_in_flight_launches();
          std::memcpy(l1_buf.mapped_ptr(), object.l2_host_slab.data(),
                      static_cast<std::size_t>(sz));
          object.device_buffer = std::move(l1_buf);
          object.l2_host_slab.reset();
          object.memory_tier = MemoryTier::kL1Gpu;
          l2_used_bytes_ = (l2_used_bytes_ >= sz) ? (l2_used_bytes_ - sz) : 0U;
          l1_used_bytes_ += sz;
          ++tier_stats_.l1_promotions;
        }
      }
    }
    return MF_SHARED_SUCCESS;
  }
  if (object.memory_tier == MemoryTier::kL3Nvme) {
    if (nvme_supervisor_ == nullptr || !object.nvme_spilled) {
      return MF_SHARED_SYSTEM_ERROR;
    }
    evict_l2_to_l3(sz, object.id);
    AnonymousHostSlab slab;
    if (!slab.allocate(sz)) {
      return MF_SHARED_RESOURCE_EXHAUSTED;
    }
    if (!nvme_supervisor_->get_tensor(view_id_.daemon_incarnation, process_session_id_, object.id,
                                      static_cast<std::uint32_t>(object.generation), slab.data(),
                                      sz)) {
      return MF_SHARED_SYSTEM_ERROR;
    }
    runtime::DeviceBuffer zc =
        runtime_session_.register_host_buffer(slab.data(), slab.mapped_size());
    if (zc.valid()) {
      ++tier_stats_.l2_zc_imports;
    }
    object.l2_host_slab = std::move(slab);
    object.device_buffer = std::move(zc);
    object.memory_tier = MemoryTier::kL2ZeroCopy;
    object.tier_touch_count = 1U;
    object.nvme_dirty = for_write;
    l3_used_bytes_ = (l3_used_bytes_ >= sz) ? (l3_used_bytes_ - sz) : 0U;
    l2_used_bytes_ += sz;
    ++tier_stats_.l3_loads;
    return MF_SHARED_SUCCESS;
  }
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 Session::initialize() noexcept {
  if (credentials_.pid <= 0 || registry_authority_->borrow_fd() < 0 ||
      !session_lease_.valid_for(static_cast<std::uint32_t>(credentials_.uid))) {
    return MF_SHARED_SYSTEM_ERROR;
  }
#if METAFLUX_DAEMON_CDEV_BACKEND
  if (initialize_cdev_backend() != MF_SHARED_SUCCESS) {
    return MF_SHARED_SYSTEM_ERROR;
  }
#endif
  if (mf_client_ring_create_v1(kRingCapacity, view_id_, MF_CLIENT_SUBMISSION_QUEUE_ID_V1,
                               MF_CLIENT_QUEUE_GENERATION_V1, &submission_) != MF_SHARED_SUCCESS ||
      mf_client_ring_create_v1(kRingCapacity, view_id_, MF_CLIENT_COMPLETION_QUEUE_ID_V1,
                               MF_CLIENT_QUEUE_GENERATION_V1, &completion_) != MF_SHARED_SUCCESS) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  return MF_SHARED_SUCCESS;
}

Object* Session::find(std::uint64_t id) noexcept {
  auto* slot = objects_.find(id);
  return slot != nullptr ? slot->get() : nullptr;
}

mf_shared_status_v1 Session::resolve(std::uint64_t id, std::uint64_t generation, ObjectKind kind,
                                     Object*& out_object) noexcept {
  Object* object = find(id);
  if (object == nullptr || !object->alive || object->generation != generation) {
    return MF_SHARED_STALE_HANDLE;
  }
  if (object->kind != kind) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  out_object = object;
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 Session::resolve_memory(std::uint64_t id, std::uint64_t generation,
                                            bool for_write, Object*& out_object) noexcept {
  Object* object = find(id);
  if (object == nullptr || !object->alive || object->generation != generation) {
    return MF_SHARED_STALE_HANDLE;
  }
  if (object->kind != ObjectKind::kDeviceMemory && object->kind != ObjectKind::kHostMemory) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  if (object->kind == ObjectKind::kHostMemory) {
    const std::uint32_t required =
        for_write ? MF_CLIENT_CONTROL_FLAG_WRITE : MF_CLIENT_CONTROL_FLAG_READ;
    if ((object->access_flags & required) == 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
  }
  out_object = object;
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 Session::add_owned_object(ObjectKind kind, std::uint64_t byte_count,
                                              std::uint64_t& out_id,
                                              std::uint64_t& out_generation) noexcept {
  if (byte_count == 0U || byte_count > kMaximumObjectSize ||
      byte_count > std::numeric_limits<std::size_t>::max() ||
      objects_.live_count() >= kMaximumObjects) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  const std::uint64_t memory_capacity = registry_authority_->memory_capacity();
  if (kind == ObjectKind::kDeviceMemory &&
      (device_memory_bytes_ > memory_capacity ||
       byte_count > memory_capacity - device_memory_bytes_)) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  bool process_accounted = false;
  try {
    auto object = std::make_unique<Object>();
    object->kind = kind;
    object->alive = true;
    object->logical_byte_size = byte_count;
    if (kind == ObjectKind::kDeviceMemory) {
      const bool tier_eligible = nvme_tier_enabled_ && byte_count >= nvme_policy_.min_tier_bytes;
      bool allocated_l1 = false;
      bool allocated_l2 = false;
      if (!tier_eligible) {
        runtime::DeviceBuffer dev_buf = runtime_session_.allocate_buffer(byte_count);
        if (dev_buf.valid()) {
          object->device_buffer = std::move(dev_buf);
          allocated_l1 = true;
        } else {
          object->owned_bytes.resize(static_cast<std::size_t>(byte_count));
        }
      } else {
        if (byte_count <= nvme_policy_.l1_budget_bytes) {
          evict_l1_to_l2(byte_count);
          if (l1_used_bytes_ + byte_count <= nvme_policy_.l1_budget_bytes) {
            runtime::DeviceBuffer dev_buf = runtime_session_.allocate_buffer(byte_count);
            if (dev_buf.valid()) {
              object->device_buffer = std::move(dev_buf);
              object->memory_tier = MemoryTier::kL1Gpu;
              object->tier_lru_tick = ++tier_clock_;
              object->nvme_dirty = true;
              allocated_l1 = true;
            }
          }
        }
        if (!allocated_l1) {
          evict_l2_to_l3(byte_count);
          AnonymousHostSlab slab;
          if (!slab.allocate(byte_count)) {
            return MF_SHARED_RESOURCE_EXHAUSTED;
          }
          runtime::DeviceBuffer zc =
              runtime_session_.register_host_buffer(slab.data(), slab.mapped_size());
          if (zc.valid()) {
            ++tier_stats_.l2_zc_imports;
          }
          object->l2_host_slab = std::move(slab);
          object->device_buffer = std::move(zc);
          object->memory_tier = MemoryTier::kL2ZeroCopy;
          object->tier_lru_tick = ++tier_clock_;
          object->nvme_dirty = true;
          allocated_l2 = true;
        }
      }
      const mf_shared_status_v1 account_status =
          process_authority_->allocate(process_session_id_, byte_count);
      if (account_status != MF_SHARED_SUCCESS) {
        return account_status;
      }
      process_accounted = true;
      if (tier_eligible) {
        if (allocated_l1) {
          l1_used_bytes_ += byte_count;
        } else if (allocated_l2) {
          l2_used_bytes_ += byte_count;
        }
      }
    } else {
      object->owned_bytes.resize(static_cast<std::size_t>(byte_count));
    }
    const std::uint64_t handle = objects_.emplace(std::move(object));
    Object* stored = objects_.find(handle)->get();
    stored->id = handle;
    stored->generation =
        static_cast<std::uint64_t>(metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_generation(handle));
    if (kind == ObjectKind::kDeviceMemory) {
      device_memory_bytes_ += byte_count;
    }
    out_id = stored->id;
    out_generation = stored->generation;
    return MF_SHARED_SUCCESS;
  } catch (const std::bad_alloc&) {
    if (process_accounted) {
      (void)process_authority_->release(process_session_id_, byte_count);
    }
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
}

mf_shared_status_v1 Session::add_mapped_object(ObjectKind kind, std::uint32_t access_flags,
                                               PayloadMapping mapping,
                                               ArtifactSourceRange artifact_source,
                                               std::uint64_t& out_id,
                                               std::uint64_t& out_generation) noexcept {
  if (mapping.size() == 0U) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  if ((kind == ObjectKind::kArtifact &&
       (artifact_source.size == 0U || artifact_source.offset > mapping.size() ||
        artifact_source.size > mapping.size() - artifact_source.offset)) ||
      (kind != ObjectKind::kArtifact &&
       (artifact_source.offset != 0U || artifact_source.size != 0U))) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  if (objects_.live_count() >= kMaximumObjects || mapped_memory_bytes_ > kMaximumMappedBytes ||
      mapping.size() > kMaximumMappedBytes - mapped_memory_bytes_) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  const std::uint64_t mapping_size = mapping.size();
  const mf_shared_status_v1 reserve_status = resource_authority_->reserve_mapping(
      static_cast<std::uint32_t>(credentials_.uid), mapping_size);
  if (reserve_status != MF_SHARED_SUCCESS) {
    return reserve_status;
  }
  try {
    auto object = std::make_unique<Object>();
    object->kind = kind;
    object->alive = true;
    object->access_flags = access_flags;
    object->artifact_source = artifact_source;
    object->mapped_bytes = std::move(mapping);
    if (kind == ObjectKind::kHostMemory && object->mapped_bytes.mutable_data() != nullptr &&
        object->mapped_bytes.size() >= UINT64_C(4096) &&
        (object->mapped_bytes.size() % UINT64_C(4096)) == 0U) {
      runtime::DeviceBuffer zc = runtime_session_.register_host_buffer(
          object->mapped_bytes.mutable_data(), object->mapped_bytes.size());
      if (zc.valid()) {
        object->device_buffer = std::move(zc);
        ++tier_stats_.host_zc_registrations;
      }
    }
    const std::uint64_t handle = objects_.emplace(std::move(object));
    Object* stored = objects_.find(handle)->get();
    stored->id = handle;
    stored->generation =
        static_cast<std::uint64_t>(metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_generation(handle));
    mapped_memory_bytes_ += mapping_size;
    out_id = stored->id;
    out_generation = stored->generation;
    return MF_SHARED_SUCCESS;
  } catch (const std::bad_alloc&) {
    resource_authority_->release_mapping(static_cast<std::uint32_t>(credentials_.uid),
                                         mapping_size);
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
}

mf_shared_status_v1 Session::add_module(std::unique_ptr<PreparedModule> module,
                                        std::uint64_t& out_id,
                                        std::uint64_t& out_generation) noexcept {
  if (module == nullptr) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  if (objects_.live_count() >= kMaximumObjects) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  mf_backend_module_v1 cdev_module = 0U;
#if METAFLUX_DAEMON_CDEV_BACKEND
  if (cdev_backend_api_ == nullptr || cdev_backend_api_->load_module == nullptr ||
      cdev_backend_api_->unload_module == nullptr || module->canonical_kernel_ir().empty()) {
    return MF_SHARED_NOT_SUPPORTED;
  }
  const std::string_view canonical_kernel_ir = module->canonical_kernel_ir();
  const mf_backend_status_v1 load_status = cdev_backend_api_->load_module(
      cdev_backend_instance_, 0U,
      reinterpret_cast<const std::uint8_t*>(canonical_kernel_ir.data()),
      static_cast<std::uint64_t>(canonical_kernel_ir.size()), &cdev_module);
  if (load_status != MF_BACKEND_SUCCESS) {
    return cdev_backend_status(load_status);
  }
  if (cdev_module == 0U) {
    return MF_SHARED_SYSTEM_ERROR;
  }
#endif
  try {
    auto object = std::make_unique<Object>();
    object->kind = ObjectKind::kModule;
    object->alive = true;
    object->prepared_module = std::move(module);
#if METAFLUX_DAEMON_CDEV_BACKEND
    object->cdev_backend_module = cdev_module;
#endif
    const std::uint64_t handle = objects_.emplace(std::move(object));
    Object* stored = objects_.find(handle)->get();
    stored->id = handle;
    stored->generation =
        static_cast<std::uint64_t>(metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_generation(handle));
    out_id = stored->id;
    out_generation = stored->generation;
    return MF_SHARED_SUCCESS;
  } catch (const std::bad_alloc&) {
#if METAFLUX_DAEMON_CDEV_BACKEND
    cdev_backend_api_->unload_module(cdev_backend_instance_, cdev_module);
#endif
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
}

mf_shared_status_v1 Session::release_object(std::uint64_t id, std::uint64_t generation,
                                            ObjectKind kind) noexcept {
  synchronize_in_flight_launches();
  Object* object = nullptr;
  const mf_shared_status_v1 status = resolve(id, generation, kind, object);
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  const std::uint64_t obj_bytes = object->byte_size();
  const std::uint64_t map_bytes = object->mapped_bytes.size();
  if (kind == ObjectKind::kDeviceMemory) {
    const mf_shared_status_v1 account_status =
        process_authority_->release(process_session_id_, obj_bytes);
    if (account_status != MF_SHARED_SUCCESS) {
      return account_status;
    }
    if (device_memory_bytes_ >= obj_bytes) {
      device_memory_bytes_ -= obj_bytes;
    } else {
      device_memory_bytes_ = 0U;
    }
    erase_object_nvme(*object);
    account_tier_release(*object);
  }
  if (map_bytes != 0U) {
    resource_authority_->release_mapping(static_cast<std::uint32_t>(credentials_.uid), map_bytes);
    if (mapped_memory_bytes_ >= map_bytes) {
      mapped_memory_bytes_ -= map_bytes;
    } else {
      mapped_memory_bytes_ = 0U;
    }
  }
#if METAFLUX_DAEMON_CDEV_BACKEND
  retire_cdev_object_memory(*object);
  retire_cdev_module(*object);
#endif
  (void)objects_.erase(id);
  return MF_SHARED_SUCCESS;
}

[[nodiscard]] std::uint32_t shared_to_control_status(mf_shared_status_v1 status) noexcept {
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
  case MF_SHARED_PERMISSION_DENIED:
    return MF_CLIENT_CONTROL_NO_PERMISSION;
  case MF_SHARED_MALFORMED:
    return MF_CLIENT_CONTROL_MALFORMED;
  default:
    return MF_CLIENT_CONTROL_INTERNAL_ERROR;
  }
}

[[nodiscard]] mf_shared_status_v1 module_preparation_status(ModulePreparationError error) noexcept {
  switch (error) {
  case ModulePreparationError::None:
    return MF_SHARED_SUCCESS;
  case ModulePreparationError::CacheMiss:
  case ModulePreparationError::NotSupported:
    return MF_SHARED_NOT_SUPPORTED;
  case ModulePreparationError::Malformed:
    return MF_SHARED_MALFORMED;
  case ModulePreparationError::ResourceExhausted:
    return MF_SHARED_RESOURCE_EXHAUSTED;
  case ModulePreparationError::System:
    return MF_SHARED_SYSTEM_ERROR;
  }
  return MF_SHARED_SYSTEM_ERROR;
}

ControlReply Session::control(const mf_client_control_request_v1& request, UniqueFd payload,
                              bool process_was_admitted) noexcept {
  const std::uint16_t opcode = mf_client_load_le16_v1(request.bytes + 12);
  const std::uint16_t flags = mf_client_load_le16_v1(request.bytes + 14);
  const std::uint64_t request_id = mf_client_load_le64_v1(request.bytes + 24);
  const mf_registry_view_id_v1 requested_view{
      mf_client_load_le64_v1(request.bytes + 32),
      mf_client_load_le64_v1(request.bytes + 40),
  };
  const std::uint64_t object_id = mf_client_load_le64_v1(request.bytes + 48);
  const std::uint64_t argument = mf_client_load_le64_v1(request.bytes + 56);
  const std::uint64_t generation = device_generation();
  ControlReply reply{};
  std::uint64_t response_id = object_id;
  std::uint64_t response_generation = argument;
  std::uint32_t response_flags = 0;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;

  if (!observer_ && !process_was_admitted) {
    status = MF_SHARED_STALE_HANDLE;
    terminate_after_response_ = true;
  } else if (mf_registry_view_id_equal_v1(requested_view, view_id_) == 0) {
    status = MF_SHARED_STALE_HANDLE;
  } else if ((observer_ && opcode != MF_CLIENT_CONTROL_PROCESS_SNAPSHOT_V1 &&
              opcode != MF_CLIENT_CONTROL_DEVICE_SET_PERSISTENCE_MODE_V1 &&
              opcode != MF_CLIENT_CONTROL_DEVICE_SET_COMPUTE_MODE_V1) ||
             (!observer_ && (opcode == MF_CLIENT_CONTROL_PROCESS_SNAPSHOT_V1 ||
                             opcode == MF_CLIENT_CONTROL_DEVICE_SET_PERSISTENCE_MODE_V1 ||
                             opcode == MF_CLIENT_CONTROL_DEVICE_SET_COMPUTE_MODE_V1))) {
    status = MF_SHARED_NOT_SUPPORTED;
  } else {
    switch (opcode) {
    case MF_CLIENT_CONTROL_CDEV_BIND_V1:
#if METAFLUX_DAEMON_CDEV_BACKEND
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_CDEV_BINDING_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
      } else if (flags != 0U || payload.valid() ||
                 object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || argument != generation) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else {
        status = bind_cdev_worker();
      }
#else
      status = MF_SHARED_NOT_SUPPORTED;
#endif
      break;
    case MF_CLIENT_CONTROL_HOST_ADDRESS_SPACE_REGISTER_V1:
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_DIRECT_HOST_COPY_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
      } else if (flags != (MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ |
                           MF_CLIENT_CONTROL_FLAG_WRITE) ||
                 object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || argument != 0U ||
                 !payload.valid() || host_address_space_.valid() ||
                 !is_peer_memory_descriptor(payload.get(), credentials_.pid)) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else {
        host_address_space_ = std::move(payload);
        (void)copy_path_statistics_->address_space_registrations.fetch_add(
            1U, std::memory_order_relaxed);
        response_id = object_id;
        response_generation = kObjectGeneration;
      }
      break;
    case MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1:
      if (flags != 0U || payload.valid() || object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 ||
          argument == 0U) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else {
        status =
            add_owned_object(ObjectKind::kDeviceMemory, argument, response_id, response_generation);
      }
      break;
    case MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1:
      status = flags == 0U && !payload.valid()
                   ? release_object(object_id, argument, ObjectKind::kDeviceMemory)
                   : MF_SHARED_INVALID_ARGUMENT;
      break;
    case MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1: {
      const bool writable = (flags & MF_CLIENT_CONTROL_FLAG_WRITE) != 0U;
      const std::uint16_t access =
          flags & (MF_CLIENT_CONTROL_FLAG_READ | MF_CLIENT_CONTROL_FLAG_WRITE);
      if ((flags & MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD) == 0U || access == 0U ||
          (flags & MF_CLIENT_CONTROL_FLAG_PTX) != 0U ||
          object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || !payload.valid()) {
        status = MF_SHARED_INVALID_ARGUMENT;
        break;
      }
      PayloadMapping mapping;
      status = PayloadMapping::map(std::move(payload), argument, writable, !writable, mapping);
      if (status == MF_SHARED_SUCCESS) {
        status = add_mapped_object(ObjectKind::kHostMemory, access, std::move(mapping),
                                   ArtifactSourceRange{}, response_id, response_generation);
      }
      break;
    }
    case MF_CLIENT_CONTROL_HOST_MEMORY_RELEASE_V1:
      status = flags == 0U && !payload.valid()
                   ? release_object(object_id, argument, ObjectKind::kHostMemory)
                   : MF_SHARED_INVALID_ARGUMENT;
      break;
    case MF_CLIENT_CONTROL_ARTIFACT_REGISTER_V1: {
      if (flags != (MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_PTX) ||
          object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || !payload.valid()) {
        status = MF_SHARED_INVALID_ARGUMENT;
        break;
      }
      PayloadMapping mapping;
      status = PayloadMapping::map(std::move(payload), argument, false, true, mapping);
      if (status == MF_SHARED_SUCCESS) {
        const ArtifactSourceRange artifact_source{0U, mapping.size()};
        status = add_mapped_object(ObjectKind::kArtifact, 0U, std::move(mapping), artifact_source,
                                   response_id, response_generation);
      }
      break;
    }
    case MF_CLIENT_CONTROL_KERNEL_REQUEST_REGISTER_V1: {
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_KERNEL_REQUEST_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
        break;
      }
      if (flags != MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD ||
          object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || !payload.valid()) {
        status = MF_SHARED_INVALID_ARGUMENT;
        break;
      }
      PayloadMapping mapping;
      status = PayloadMapping::map(std::move(payload), argument, false, true, mapping);
      if (status == MF_SHARED_SUCCESS &&
          mf_client_kernel_request_validate_v1(mapping.data(), mapping.size()) !=
              MF_CLIENT_CONTROL_OK) {
        status = MF_SHARED_INVALID_ARGUMENT;
      }
      if (status == MF_SHARED_SUCCESS) {
        const auto* kernel_request =
            reinterpret_cast<const mf_client_kernel_request_v1*>(mapping.data());
        const uint32_t kernel_operation =
            mf_client_load_le32_v1(kernel_request->bytes + 20);
        status = add_mapped_object(
            ObjectKind::kArtifact, 0U, std::move(mapping),
            ArtifactSourceRange{mf_client_kernel_request_payload_offset_v1(kernel_request),
                                mf_client_kernel_request_payload_size_v1(kernel_request)},
            response_id, response_generation);
        if (status == MF_SHARED_SUCCESS) {
          Object* stored_artifact = nullptr;
          if (resolve(response_id, response_generation, ObjectKind::kArtifact,
                      stored_artifact) == MF_SHARED_SUCCESS) {
            stored_artifact->kernel_operation = kernel_operation;
          }
        }
      }
      break;
    }
    case MF_CLIENT_CONTROL_ARTIFACT_RESOLVE_V1: {
      Object* artifact = nullptr;
      status = flags == 0U && !payload.valid()
                   ? resolve(object_id, argument, ObjectKind::kArtifact, artifact)
                   : MF_SHARED_INVALID_ARGUMENT;
      if (status == MF_SHARED_SUCCESS) {
        reply.payload_fd = artifact->mapped_bytes.fd();
        response_flags = MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD;
      }
      break;
    }
    case MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1:
      status = flags == 0U && !payload.valid()
                   ? release_object(object_id, argument, ObjectKind::kArtifact)
                   : MF_SHARED_INVALID_ARGUMENT;
      break;
    case MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1: {
      if (flags != MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD ||
          object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || !payload.valid()) {
        status = MF_SHARED_INVALID_ARGUMENT;
        break;
      }
      PayloadMapping mapping;
      status = PayloadMapping::map(std::move(payload), argument, false, true, mapping);
      if (status == MF_SHARED_SUCCESS && mapping.size() >= sizeof(mf_argument_block_header_v1)) {
        const auto* header = reinterpret_cast<const mf_argument_block_header_v1*>(mapping.data());
        if (header->flags == MF_ARGUMENT_BLOCK_FLAG_COPY_REGION_V1 &&
            (negotiated_capabilities_ & MF_CLIENT_CAP_COPY_REGION_V1) == 0U) {
          status = MF_SHARED_NOT_SUPPORTED;
        }
      }
      if (status == MF_SHARED_SUCCESS) {
        status = mf_client_argument_block_validate_v1(mapping.data(), mapping.size());
      }
      if (status == MF_SHARED_SUCCESS) {
        status = add_mapped_object(ObjectKind::kArgumentBlock, 0U, std::move(mapping),
                                   ArtifactSourceRange{}, response_id, response_generation);
      }
      break;
    }
    case MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1:
      status = flags == 0U && !payload.valid()
                   ? release_object(object_id, argument, ObjectKind::kArgumentBlock)
                   : MF_SHARED_INVALID_ARGUMENT;
      break;
    case MF_CLIENT_CONTROL_CONTEXT_ACQUIRE_V1:
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_LIVE_CONTEXT_ACCOUNTING_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
      } else {
        status = flags == 0U && !payload.valid() && process_registered_ &&
                         object_id == MF_CLIENT_RUNTIME_CONTEXT_ID_V1 &&
                         argument == generation
                     ? process_authority_->context_acquire(process_session_id_)
                     : MF_SHARED_INVALID_ARGUMENT;
      }
      break;
    case MF_CLIENT_CONTROL_CONTEXT_RELEASE_V1:
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_LIVE_CONTEXT_ACCOUNTING_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
      } else {
        status = flags == 0U && !payload.valid() && process_registered_ &&
                         object_id == MF_CLIENT_RUNTIME_CONTEXT_ID_V1 &&
                         argument == generation
                     ? process_authority_->context_release(process_session_id_)
                     : MF_SHARED_INVALID_ARGUMENT;
      }
      break;
    case MF_CLIENT_CONTROL_PROCESS_SNAPSHOT_V1: {
      ProcessSnapshotPayload snapshot;
      if (flags != 0U || payload.valid() || object_id != MF_CLIENT_PROCESS_SNAPSHOT_VERSION_V1 ||
          argument != MF_CLIENT_PROCESS_SNAPSHOT_CAPACITY_V1) {
        status = MF_SHARED_INVALID_ARGUMENT;
        break;
      }
      status = process_authority_->snapshot(snapshot);
      if (status == MF_SHARED_SUCCESS) {
        response_id = snapshot.revision;
        response_generation = snapshot.size;
        response_flags = MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD;
        reply.owned_payload = std::move(snapshot.fd);
        reply.payload_fd = reply.owned_payload.get();
      }
      break;
    }
    case MF_CLIENT_CONTROL_DEVICE_SET_PERSISTENCE_MODE_V1:
    case MF_CLIENT_CONTROL_DEVICE_SET_COMPUTE_MODE_V1: {
      const bool persistence = opcode == MF_CLIENT_CONTROL_DEVICE_SET_PERSISTENCE_MODE_V1;
      const std::uint64_t maximum_value =
          persistence ? UINT64_C(1) : MF_DEVICE_POLICY_COMPUTE_MODE_EXCLUSIVE_PROCESS_V1;
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_POLICY_SETTERS_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
      } else if (flags != 0U || payload.valid() || object_id != kIdentityRecordId ||
                 argument > maximum_value) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else if (credentials_.uid != 0U && credentials_.uid != static_cast<uid_t>(geteuid())) {
        status = MF_SHARED_PERMISSION_DENIED;
      } else {
        const std::uint64_t policy_mask = persistence ? MF_DEVICE_POLICY_PERSISTENCE_ENABLED_V1
                                                      : MF_DEVICE_POLICY_COMPUTE_MODE_MASK_V1;
        const std::uint64_t policy_value =
            persistence ? argument : argument << MF_DEVICE_POLICY_COMPUTE_MODE_SHIFT_V1;
        status = registry_authority_->update_policy(object_id, policy_mask, policy_value,
                                                    response_generation);
      }
      break;
    }
    default:
      status = MF_SHARED_NOT_SUPPORTED;
      break;
    }
  }

  if (!observer_ && !process_admitted()) {
    status = MF_SHARED_STALE_HANDLE;
    response_flags = 0U;
    reply.payload_fd = -1;
    terminate_after_response_ = true;
  }

  mf_client_control_response_init_v1(&reply.response, shared_to_control_status(status),
                                     response_flags, request_id, view_id_.daemon_incarnation,
                                     view_id_.view_serial,
                                     status == MF_SHARED_SUCCESS ? response_id : 0U,
                                     status == MF_SHARED_SUCCESS ? response_generation : 0U);
  return reply;
}

bool Session::handle_control_packet(ReceivedPacket packet) noexcept {
  mf_client_control_request_v1 request{};
  std::memcpy(request.bytes, packet.bytes.data(), sizeof(request.bytes));
  if (mf_client_control_request_validate_v1(&request) != MF_CLIENT_CONTROL_OK) {
    return false;
  }
  const std::uint16_t flags = mf_client_load_le16_v1(request.bytes + 14);
  const bool expects_payload = (flags & MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD) != 0U;
  if (packet.descriptor_count != (expects_payload ? 1U : 0U)) {
    return false;
  }
  const bool process_was_admitted = observer_ || process_admitted();
  if (!observer_ && !process_was_admitted && pending_completion_.has_value()) {
    if (deferred_control_.has_value()) {
      return false;
    }
    deferred_control_.emplace(std::move(packet));
    return true;
  }
  UniqueFd payload;
  if (expects_payload) {
    payload = std::move(packet.descriptors[0]);
  }
  const ControlReply reply = control(request, std::move(payload), process_was_admitted);
  const std::array<int, 1> response_fd{reply.payload_fd};
  const bool sent = send_packet(peer_.get(), reply.response.bytes,
                                reply.payload_fd >= 0 ? std::span<const int>(response_fd)
                                                      : std::span<const int>{});
  return sent && !terminate_after_response_;
}

mf_shared_status_v1 launch_cpu_artifact(void* owner,std::span<const backend::Argument> arguments,
    backend::LaunchDimensions dimensions,std::stop_token cancellation) {
  const auto result=static_cast<PreparedModule*>(owner)->launch(arguments,dimensions,cancellation);
  if (result.ok()) return MF_SHARED_SUCCESS;
  if (result.diagnostic->error == backend::cpu::ExecutionError::UnsupportedOperation) {
    return MF_SHARED_NOT_SUPPORTED;
  }
  if (result.diagnostic->error == backend::cpu::ExecutionError::InvalidArtifact ||
      result.diagnostic->error == backend::cpu::ExecutionError::SchemaMismatch) {
    return MF_SHARED_MALFORMED;
  }
  if (result.diagnostic->error == backend::cpu::ExecutionError::PlacementUnavailable ||
      result.diagnostic->error == backend::cpu::ExecutionError::PlacementPinLost) {
    return MF_SHARED_DEVICE_LOST;
  }
  if (result.diagnostic->error == backend::cpu::ExecutionError::Cancelled) {
    return MF_SHARED_STALE_HANDLE;
  }
  if (result.diagnostic->error == backend::cpu::ExecutionError::System) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  return MF_SHARED_INVALID_ARGUMENT;
}

mf_shared_status_v1 Session::process_command(const mf_ring_descriptor_v1& command,
                                             std::uint64_t& result_id,
                                             std::uint64_t& result_generation,
                                             std::uint64_t& timeline, std::uint64_t& detail,
                                             bool& memory_active,
                                             std::uint64_t& async_ticket,
                                             std::vector<std::uint64_t>& pinned_ids) {
  result_id = command.target_id;
  result_generation = 0U;
  timeline = 0U;
  detail = 0U;
  memory_active = false;
  async_ticket = 0U;
  pinned_ids.clear();
  if (observer_) {
    return MF_SHARED_NOT_SUPPORTED;
  }
  if (command.request_id == 0U || command.target_id == 0U) {
    return MF_SHARED_MALFORMED;
  }

  switch (command.opcode) {
  case MF_RING_OPCODE_NOOP:
    result_generation = 1U;
    return MF_SHARED_SUCCESS;
  case MF_RING_OPCODE_MEMORY_ALLOC:
    if (command.target_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || command.arguments[0] == 0U ||
        command.arguments[1] == 0U || (command.arguments[1] & (command.arguments[1] - 1U)) != 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    return add_owned_object(ObjectKind::kDeviceMemory, command.arguments[0], result_id,
                            result_generation);
  case MF_RING_OPCODE_MEMORY_FREE:
    result_generation = command.arguments[0];
    return release_object(command.target_id, command.arguments[0], ObjectKind::kDeviceMemory);
  case MF_RING_OPCODE_MODULE_LOAD: {
    Object* artifact = nullptr;
    if (resolve(command.target_id, command.arguments[0], ObjectKind::kArtifact, artifact) !=
        MF_SHARED_SUCCESS) {
      return MF_SHARED_STALE_HANDLE;
    }
    if (artifact->artifact_source.size == 0U ||
        artifact->artifact_source.offset > artifact->byte_size() ||
        artifact->artifact_source.size > artifact->byte_size() - artifact->artifact_source.offset) {
      return MF_SHARED_MALFORMED;
    }
    const std::string_view ptx(
        reinterpret_cast<const char*>(artifact->data() + artifact->artifact_source.offset),
        static_cast<std::size_t>(artifact->artifact_source.size));
    const compiler::ptx::ParseResult parsed = compiler::ptx::parse(ptx);
    if (!parsed.ok()) {
      return MF_SHARED_MALFORMED;
    }
    compiler::SerializationResult serialized = compiler::serialize_kernel(*parsed.kernel);
    if (!serialized.ok()) {
      return MF_SHARED_MALFORMED;
    }
    const std::stop_token cancellation = process_stop_token();
    auto prepared = execution_->prepare(static_cast<std::uint32_t>(credentials_.uid),
                                        *parsed.kernel, std::move(serialized.text), cancellation);
    if (cancellation.stop_requested()) {
      return MF_SHARED_STALE_HANDLE;
    }
    if (!prepared.ok()) {
      std::cerr << "metafluxd: module preparation failed mode="
                << cpu_execution_mode_name(execution_->mode()) << " peer-uid=" << credentials_.uid
                << " diagnostic=" << prepared.diagnostic << '\n';
      return module_preparation_status(prepared.error);
    }
    const mf_shared_status_v1 added =
        add_module(std::move(prepared.module), result_id, result_generation);
    if (added != MF_SHARED_SUCCESS) {
      return added;
    }
    Object* module_object=nullptr;
    if (resolve(result_id,result_generation,ObjectKind::kModule,module_object)!=MF_SHARED_SUCCESS)
      return MF_SHARED_STALE_HANDLE;
    module_object->kernel_operation=artifact->kernel_operation;
    runtime::CpuKernel cpu{module_object->prepared_module.get(),launch_cpu_artifact,
        module_object->prepared_module->executor_name(),
        module_object->prepared_module->accesses_global_memory(),module_object->prepared_module};
    module_object->runtime_kernel=runtime_session_.prepare(*parsed.kernel,module_object->kernel_operation,cpu);
    if (!module_object->runtime_kernel) return MF_SHARED_SYSTEM_ERROR;
    backend_kind_=module_object->runtime_kernel->preferred_backend();
    return MF_SHARED_SUCCESS;
  }
  case MF_RING_OPCODE_MODULE_UNLOAD:
    result_generation = command.arguments[0];
    return release_object(command.target_id, command.arguments[0], ObjectKind::kModule);
  case MF_RING_OPCODE_COPY: {
    Object* destination = nullptr;
    Object* source = nullptr;
    std::uint64_t destination_offset = 0U;
    std::uint64_t source_offset = 0U;
    std::uint64_t byte_count = 0U;
    result_generation = command.arguments[0];
    mf_shared_status_v1 destination_status = MF_SHARED_SUCCESS;
    mf_shared_status_v1 source_status = MF_SHARED_SUCCESS;
    if (command.flags == MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1 ||
        command.flags == MF_RING_COPY_FLAG_DIRECT_HOST_DESTINATION_V1) {
      Object* device_memory = nullptr;
      const bool host_is_source = command.flags == MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1;
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_DIRECT_HOST_COPY_V1) == 0U) {
        return MF_SHARED_NOT_SUPPORTED;
      }
      if (!host_address_space_.valid()) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      const mf_shared_status_v1 resolve_status =
          resolve_memory(command.target_id, command.arguments[0], host_is_source, device_memory);
      if (resolve_status != MF_SHARED_SUCCESS) {
        return resolve_status;
      }
      const std::uint64_t host_address = command.arguments[1];
      const std::uint64_t device_offset = command.arguments[2];
      byte_count = command.arguments[3];
      if (device_memory->kind != ObjectKind::kDeviceMemory || byte_count == 0U ||
          device_offset > device_memory->byte_size() ||
          byte_count > device_memory->byte_size() - device_offset) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      const mf_shared_status_v1 res_status =
          ensure_object_resident(*device_memory, host_is_source);
      if (res_status != MF_SHARED_SUCCESS) {
        return res_status;
      }
      if (host_is_source && !device_memory->has_device_buffer() &&
          device_memory->mutable_data() == nullptr) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      mf_shared_status_v1 copy_status = MF_SHARED_SUCCESS;
      if (device_memory->has_device_buffer() && device_memory->mutable_data() == nullptr) {
        constexpr std::size_t kBounceBytes = 65536U;
        std::vector<std::uint8_t> bounce(
            static_cast<std::size_t>(std::min<std::uint64_t>(byte_count, kBounceBytes)));
        std::uint64_t copied = 0U;
        while (copied < byte_count && copy_status == MF_SHARED_SUCCESS) {
          const std::uint64_t chunk =
              std::min<std::uint64_t>(byte_count - copied, bounce.size());
          if (host_is_source) {
            copy_status = copy_peer_memory(host_address_space_.get(), host_address + copied,
                                           bounce.data(), chunk, true);
            if (copy_status == MF_SHARED_SUCCESS) {
              copy_status =
                  device_memory->device_buffer.upload(bounce.data(), chunk, device_offset + copied);
            }
          } else {
            copy_status = device_memory->device_buffer.download(bounce.data(), chunk,
                                                                device_offset + copied);
            if (copy_status == MF_SHARED_SUCCESS) {
              copy_status = copy_peer_memory(host_address_space_.get(), host_address + copied,
                                             bounce.data(), chunk, false);
            }
          }
          copied += chunk;
        }
      } else {
        std::uint8_t* device_bytes =
            host_is_source ? device_memory->mutable_data() + static_cast<std::size_t>(device_offset)
                           : const_cast<std::uint8_t*>(device_memory->data()) +
                                 static_cast<std::size_t>(device_offset);
        copy_status = copy_peer_memory(host_address_space_.get(), host_address, device_bytes,
                                       byte_count, host_is_source);
      }
      if (copy_status == MF_SHARED_SUCCESS) {
        if (host_is_source) {
          (void)copy_path_statistics_->direct_host_source_operations.fetch_add(
              1U, std::memory_order_relaxed);
          (void)copy_path_statistics_->direct_host_source_bytes.fetch_add(
              byte_count, std::memory_order_relaxed);
        } else {
          (void)copy_path_statistics_->direct_host_destination_operations.fetch_add(
              1U, std::memory_order_relaxed);
          (void)copy_path_statistics_->direct_host_destination_bytes.fetch_add(
              byte_count, std::memory_order_relaxed);
        }
        memory_active = true;
      }
      return copy_status;
    }
    if (command.flags == MF_RING_COPY_FLAG_REGION_ARGUMENT_BLOCK_V1) {
      Object* argument_block = nullptr;
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_COPY_REGION_V1) == 0U) {
        return MF_SHARED_NOT_SUPPORTED;
      }
      if (command.arguments[1] != 0U || command.arguments[2] != 0U || command.arguments[3] != 0U) {
        return MF_SHARED_MALFORMED;
      }
      const mf_shared_status_v1 argument_status = resolve(
          command.target_id, command.arguments[0], ObjectKind::kArgumentBlock, argument_block);
      if (argument_status != MF_SHARED_SUCCESS) {
        return argument_status;
      }
      const mf_shared_status_v1 validation_status =
          mf_client_copy_region_argument_block_validate_v1(argument_block->data(),
                                                           argument_block->byte_size());
      if (validation_status != MF_SHARED_SUCCESS) {
        return validation_status;
      }
      const auto* entries = reinterpret_cast<const mf_argument_entry_v1*>(
          argument_block->data() + sizeof(mf_argument_block_header_v1));
      const mf_argument_entry_v1& destination_entry = entries[MF_COPY_REGION_DESTINATION_INDEX_V1];
      const mf_argument_entry_v1& source_entry = entries[MF_COPY_REGION_SOURCE_INDEX_V1];
#if METAFLUX_DAEMON_CDEV_BACKEND
      if (cdev_worker_ != nullptr) {
      metaflux::transport::cdev::CdevObjectTableResolver resolver(
          this, &Session::cdev_object_lookup, this, &Session::cdev_memory_import,
          cdev_backend_instance_, cdev_backend_context_);
      metaflux::transport::cdev::CdevCopyResolution resolution{};
      const mf_shared_status_v1 resolve_status = resolver.resolve_copy(&command, &resolution);
      if (resolve_status != MF_SHARED_SUCCESS) {
        return resolve_status;
      }
      mf_backend_copy_v1 backend_copy{};
      backend_copy.struct_size = sizeof(backend_copy);
      backend_copy.destination = resolution.destination;
      backend_copy.destination_offset = resolution.destination_offset;
      backend_copy.source = resolution.source;
      backend_copy.source_offset = resolution.source_offset;
      backend_copy.byte_count = resolution.byte_count;
      const mf_shared_status_v1 destination_retain =
          cdev_retain_reference(resolution.destination_reference);
      const mf_shared_status_v1 source_retain =
          destination_retain == MF_SHARED_SUCCESS
              ? cdev_retain_reference(resolution.source_reference)
              : destination_retain;
      if (destination_retain != MF_SHARED_SUCCESS || source_retain != MF_SHARED_SUCCESS) {
        cdev_release_reference(resolution.destination_reference);
        cdev_release_reference(resolution.source_reference);
        return source_retain;
      }
      const mf_shared_status_v1 copy_status = cdev_backend_status(
          cdev_backend_api_->copy(cdev_backend_instance_, cdev_backend_queue_, &backend_copy, 0U));
      cdev_release_reference(resolution.destination_reference);
      cdev_release_reference(resolution.source_reference);
      if (copy_status != MF_SHARED_SUCCESS) {
        return copy_status;
      }
      metaflux::transport::cdev::CdevObjectTableView destination_view{};
      metaflux::transport::cdev::CdevObjectTableView source_view{};
      const mf_shared_status_v1 destination_view_status =
          cdev_object_lookup(this, destination_entry.object_id, destination_entry.object_generation,
                             0U, true, &destination_view);
      const mf_shared_status_v1 source_view_status = cdev_object_lookup(
          this, source_entry.object_id, source_entry.object_generation, 0U, false, &source_view);
      byte_count = resolution.byte_count;
      if (destination_view_status == MF_SHARED_SUCCESS &&
          destination_view.object_kind == MF_OBJECT_TYPE_HOST_MEMORY) {
        (void)copy_path_statistics_->staged_host_destination_operations.fetch_add(
            1U, std::memory_order_relaxed);
        (void)copy_path_statistics_->staged_host_destination_bytes.fetch_add(
            byte_count, std::memory_order_relaxed);
      }
      if (source_view_status == MF_SHARED_SUCCESS &&
          source_view.object_kind == MF_OBJECT_TYPE_HOST_MEMORY) {
        (void)copy_path_statistics_->staged_host_source_operations.fetch_add(
            1U, std::memory_order_relaxed);
        (void)copy_path_statistics_->staged_host_source_bytes.fetch_add(byte_count,
                                                                        std::memory_order_relaxed);
      }
      memory_active = true;
      return MF_SHARED_SUCCESS;
      }
#endif
      destination_status = resolve_memory(destination_entry.object_id,
                                          destination_entry.object_generation, true, destination);
      source_status =
          resolve_memory(source_entry.object_id, source_entry.object_generation, false, source);
      destination_offset = destination_entry.value;
      source_offset = source_entry.value;
      byte_count = entries[MF_COPY_REGION_BYTE_COUNT_INDEX_V1].value;
    } else if (command.flags == 0U) {
      destination_status =
          resolve_memory(command.target_id, command.arguments[0], true, destination);
      source_status = resolve_memory(command.arguments[1], command.arguments[2], false, source);
      byte_count = command.arguments[3];
    } else {
      return MF_SHARED_MALFORMED;
    }
    if (destination_status != MF_SHARED_SUCCESS) {
      return destination_status;
    }
    if (source_status != MF_SHARED_SUCCESS) {
      return source_status;
    }
    if (byte_count == 0U || destination_offset > destination->byte_size() ||
        source_offset > source->byte_size() ||
        byte_count > destination->byte_size() - destination_offset ||
        byte_count > source->byte_size() - source_offset) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (nvme_tier_enabled_) {
      const mf_shared_status_v1 dst_res = ensure_object_resident(*destination, true);
      if (dst_res != MF_SHARED_SUCCESS) {
        return dst_res;
      }
      ++destination->tier_pin_count;
      const mf_shared_status_v1 src_res =
          (source == destination) ? MF_SHARED_SUCCESS : ensure_object_resident(*source, false);
      if (destination->tier_pin_count > 0U) {
        --destination->tier_pin_count;
      }
      if (src_res != MF_SHARED_SUCCESS) {
        return src_res;
      }
    }
    if ((!destination->has_device_buffer() && destination->mutable_data() == nullptr) ||
        (!source->has_device_buffer() && source->data() == nullptr)) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (destination->mutable_data() != nullptr && source->data() != nullptr) {
      std::memmove(destination->mutable_data() + static_cast<std::size_t>(destination_offset),
                   source->data() + static_cast<std::size_t>(source_offset),
                   static_cast<std::size_t>(byte_count));
    } else if (destination->has_device_buffer() && source->data() != nullptr) {
      const mf_shared_status_v1 st = destination->device_buffer.upload(
          source->data() + static_cast<std::size_t>(source_offset), byte_count, destination_offset);
      if (st != MF_SHARED_SUCCESS) {
        return st;
      }
    } else if (source->has_device_buffer() && destination->mutable_data() != nullptr) {
      const mf_shared_status_v1 st = source->device_buffer.download(
          destination->mutable_data() + static_cast<std::size_t>(destination_offset), byte_count,
          source_offset);
      if (st != MF_SHARED_SUCCESS) {
        return st;
      }
    } else if (destination->has_device_buffer() && source->has_device_buffer()) {
      constexpr std::size_t kBounceBytes = 65536U;
      std::vector<std::uint8_t> bounce(
          static_cast<std::size_t>(std::min<std::uint64_t>(byte_count, kBounceBytes)));
      std::uint64_t copied = 0U;
      while (copied < byte_count) {
        const std::uint64_t chunk = std::min<std::uint64_t>(byte_count - copied, bounce.size());
        mf_shared_status_v1 st =
            source->device_buffer.download(bounce.data(), chunk, source_offset + copied);
        if (st == MF_SHARED_SUCCESS) {
          st = destination->device_buffer.upload(bounce.data(), chunk, destination_offset + copied);
        }
        if (st != MF_SHARED_SUCCESS) {
          return st;
        }
        copied += chunk;
      }
    } else {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (source->kind == ObjectKind::kHostMemory) {
      (void)copy_path_statistics_->staged_host_source_operations.fetch_add(
          1U, std::memory_order_relaxed);
      (void)copy_path_statistics_->staged_host_source_bytes.fetch_add(byte_count,
                                                                      std::memory_order_relaxed);
    }
    if (destination->kind == ObjectKind::kHostMemory) {
      (void)copy_path_statistics_->staged_host_destination_operations.fetch_add(
          1U, std::memory_order_relaxed);
      (void)copy_path_statistics_->staged_host_destination_bytes.fetch_add(
          byte_count, std::memory_order_relaxed);
    }
    memory_active = true;
    return MF_SHARED_SUCCESS;
  }
  case MF_RING_OPCODE_LAUNCH:
    result_generation = command.arguments[0];
    return process_launch(command, memory_active, async_ticket, pinned_ids);
  case MF_RING_OPCODE_EVENT_RECORD:
    result_generation = command.arguments[0];
    if (command.target_id != MF_CLIENT_RUNTIME_EVENT_ID_V1 ||
        command.arguments[0] != MF_CLIENT_RUNTIME_EVENT_GENERATION_V1 ||
        command.arguments[1] == 0U) {
      return MF_SHARED_STALE_HANDLE;
    }
    event_timeline_ = command.arguments[1];
    timeline = event_timeline_;
    return MF_SHARED_SUCCESS;
  case MF_RING_OPCODE_EVENT_WAIT:
    result_generation = command.arguments[0];
    if (command.target_id != MF_CLIENT_RUNTIME_EVENT_ID_V1 ||
        command.arguments[0] != MF_CLIENT_RUNTIME_EVENT_GENERATION_V1) {
      return MF_SHARED_STALE_HANDLE;
    }
    if (event_timeline_ < command.arguments[1]) {
      return MF_SHARED_WOULD_BLOCK;
    }
    timeline = event_timeline_;
    return MF_SHARED_SUCCESS;
  case MF_RING_OPCODE_QUEUE_SYNCHRONIZE:
  case MF_RING_OPCODE_QUEUE_CANCEL:
    result_generation = MF_CLIENT_QUEUE_GENERATION_V1;
    return command.target_id == MF_CLIENT_SUBMISSION_QUEUE_ID_V1 ? MF_SHARED_SUCCESS
                                                                 : MF_SHARED_STALE_HANDLE;
  default:
    return MF_SHARED_NOT_SUPPORTED;
  }
}

mf_shared_status_v1 Session::pump_once() noexcept {
  if (pending_completion_.has_value()) {
    const mf_shared_status_v1 status =
        mf_client_ring_try_submit_v1(&completion_, &*pending_completion_);
    if (status == MF_SHARED_SUCCESS) {
      pending_completion_.reset();
      if (terminate_after_response_) {
        return MF_SHARED_STALE_HANDLE;
      }
    }
    return status;
  }

  if (!in_flight_launches_.empty()) {
    const mf_shared_status_v1 retire_st = retire_completed_gpu_launches(false);
    if (retire_st != MF_SHARED_SUCCESS) {
      return retire_st;
    }
    if (in_flight_launches_.size() >= kMaxInFlightGpuLaunches) {
      const mf_shared_status_v1 drain_st = retire_completed_gpu_launches(true);
      if (drain_st != MF_SHARED_SUCCESS) {
        return drain_st;
      }
    }
  }

  mf_ring_descriptor_v1 command{};
  if (deferred_ring_command_.has_value()) {
    command = *deferred_ring_command_;
    deferred_ring_command_.reset();
  } else {
    const mf_shared_status_v1 consume_status =
        mf_client_ring_try_consume_v1(&submission_, &command);
    if (consume_status != MF_SHARED_SUCCESS) {
      return consume_status;
    }
  }

  // Drain in-flight GPU batches before any non-launch command to maintain strict
  // FIFO completion order and memory visibility (copies, frees, syncs, events).
  if (command.opcode != MF_RING_OPCODE_LAUNCH && !in_flight_launches_.empty()) {
    const mf_shared_status_v1 drain_st = retire_completed_gpu_launches(true);
    if (drain_st != MF_SHARED_SUCCESS) {
      deferred_ring_command_ = command;
      return drain_st;
    }
  }

  std::uint64_t result_id = command.target_id;
  std::uint64_t result_generation = 0U;
  std::uint64_t timeline = 0U;
  std::uint64_t detail = 0U;
  std::uint64_t async_ticket = 0U;
  std::vector<std::uint64_t> pinned_ids;
  mf_shared_status_v1 command_status = MF_SHARED_SYSTEM_ERROR;
  const std::uint64_t work_start_ns = monotonic_time_ns();
  bool memory_active = false;
  if (!process_admitted()) {
    if (!in_flight_launches_.empty()) {
      (void)retire_completed_gpu_launches(true);
    }
    command_status = MF_SHARED_STALE_HANDLE;
    terminate_after_response_ = true;
  } else {
    try {
      command_status = process_command(command, result_id, result_generation, timeline, detail,
                                       memory_active, async_ticket, pinned_ids);
    } catch (const std::bad_alloc&) {
      command_status = MF_SHARED_RESOURCE_EXHAUSTED;
    } catch (...) {
      command_status = MF_SHARED_SYSTEM_ERROR;
    }
    if (async_ticket != 0U && command_status == MF_SHARED_SUCCESS) {
      mf_ring_descriptor_v1 completion{};
      completion.opcode = MF_RING_OPCODE_COMPLETION;
      completion.flags = command.flags;
      completion.request_id = command.request_id;
      completion.target_id = result_id;
      completion.arguments[0] = static_cast<std::uint32_t>(MF_SHARED_SUCCESS);
      completion.arguments[1] = result_generation;
      completion.arguments[2] = timeline;
      completion.arguments[3] = detail;
      in_flight_launches_.push_back(PendingGpuLaunch{
          .completion = completion,
          .async_ticket = async_ticket,
          .work_start_ns = work_start_ns,
          .memory_active = memory_active,
          .pinned_ids = std::move(pinned_ids),
      });
      if (in_flight_launches_.size() >= kMaxInFlightGpuLaunches) {
        flush_gpu_batch_if_dirty();
      }
      return MF_SHARED_SUCCESS;
    }
    // Synchronous launch or non-launch: ensure any earlier async completions post first.
    if (!in_flight_launches_.empty()) {
      const mf_shared_status_v1 drain_st = retire_completed_gpu_launches(true);
      if (drain_st != MF_SHARED_SUCCESS && drain_st != MF_SHARED_WOULD_BLOCK) {
        return drain_st;
      }
    }
    (void)registry_authority_->record_work(work_start_ns, monotonic_time_ns(), memory_active);
    if (!process_admitted()) {
      command_status = MF_SHARED_STALE_HANDLE;
      terminate_after_response_ = true;
    }
  }

  mf_ring_descriptor_v1 completion{};
  completion.opcode = MF_RING_OPCODE_COMPLETION;
  completion.flags = command.flags;
  completion.request_id = command.request_id;
  completion.target_id = result_id;
  completion.arguments[0] = static_cast<std::uint32_t>(command_status);
  completion.arguments[1] = result_generation;
  completion.arguments[2] = timeline;
  completion.arguments[3] = detail;
  if (pending_completion_.has_value()) {
    // Queue behind pending completion by reusing in_flight_launches_ with ticket 0.
    in_flight_launches_.push_back(PendingGpuLaunch{
        .completion = completion,
        .async_ticket = 0U,
        .work_start_ns = work_start_ns,
        .memory_active = memory_active,
        .pinned_ids = {},
    });
    return MF_SHARED_WOULD_BLOCK;
  }
  const mf_shared_status_v1 submit_status = mf_client_ring_try_submit_v1(&completion_, &completion);
  if (submit_status == MF_SHARED_WOULD_BLOCK) {
    pending_completion_ = completion;
  }
  if (submit_status == MF_SHARED_SUCCESS && terminate_after_response_) {
    return MF_SHARED_STALE_HANDLE;
  }
  return submit_status;
}

mf_shared_status_v1 EmbeddedCpuWorker::pump_once() noexcept { return session_.pump_once(); }

void Session::serve(const mf_client_negotiation_request_v1& request,
                    std::stop_token stop_token) noexcept {
  mf_client_negotiation_response_v1 response{};
  const std::uint32_t negotiation = mf_client_negotiate_v1(
      &request, 1U, 1U, kRuntimeCapabilities, MF_SHARED_DEVICE_ABI_VERSION_1,
      MF_SHARED_DEVICE_ABI_VERSION_1, view_id_.daemon_incarnation, view_id_.view_serial, &response);
  if (negotiation != MF_CLIENT_NEGOTIATION_OK) {
    (void)send_packet(peer_.get(), response.bytes, {});
    return;
  }
  negotiated_capabilities_ = mf_client_load_le64_v1(response.bytes + 24);
  if (!observer_) {
    const mf_shared_status_v1 register_status = process_authority_->register_session(
        static_cast<std::uint32_t>(credentials_.pid),
        (negotiated_capabilities_ & MF_CLIENT_CAP_LIVE_CONTEXT_ACCOUNTING_V1) != 0U,
        process_session_id_, process_admission_);
    if (register_status != MF_SHARED_SUCCESS) {
      mf_client_negotiation_response_init_v1(&response, MF_CLIENT_NEGOTIATION_MALFORMED, 0U, 0U, 0U,
                                             0U, 0U, 0U);
      (void)send_packet(peer_.get(), response.bytes, {});
      return;
    }
    process_registered_ = true;
  }
  const std::array<int, 3> descriptors{
      registry_authority_->borrow_fd(),
      mf_client_ring_borrow_fd_v1(&submission_),
      mf_client_ring_borrow_fd_v1(&completion_),
  };
  if (!send_packet(peer_.get(), response.bytes, descriptors)) {
    return;
  }

  EmbeddedCpuWorker embedded_worker(*this);
#if METAFLUX_DAEMON_CDEV_BACKEND
  CdevDataPlaneWorker cdev_worker(*this);
#endif
  std::uint32_t hot_ring_streak = 0U;
  while (shutdown_requested == 0 && !stop_token.stop_requested()) {
    if (tombstone_deadline_expired()) {
      return;
    }
    bool did_work = false;
    for (std::uint32_t count = 0; count < kRingCapacity; ++count) {
      bool round_work = false;
      const mf_shared_status_v1 unix_status = embedded_worker.pump_once();
      if (unix_status == MF_SHARED_SUCCESS) {
        round_work = true;
      } else if (unix_status != MF_SHARED_WOULD_BLOCK && unix_status != MF_SHARED_RETRY) {
        return;
      }
#if METAFLUX_DAEMON_CDEV_BACKEND
      if (cdev_worker_ != nullptr) {
        const mf_shared_status_v1 cdev_status = cdev_worker.pump_once();
        if (cdev_status == MF_SHARED_SUCCESS) {
          round_work = true;
        } else if (cdev_status != MF_SHARED_WOULD_BLOCK && cdev_status != MF_SHARED_RETRY) {
          return;
        }
      }
#endif
      if (round_work) {
        did_work = true;
        continue;
      }
      break;
    }

    // Flush any accumulated async GPU command batch as soon as the submission
    // ring burst empties, and non-blockingly retire completed GPU tickets.
    if (gpu_batch_dirty_) {
      flush_gpu_batch_if_dirty();
    }
    if (!in_flight_launches_.empty()) {
      const mf_shared_status_v1 retire_st = retire_completed_gpu_launches(false);
      if (retire_st == MF_SHARED_SUCCESS) {
        did_work = true;
      } else if (retire_st != MF_SHARED_WOULD_BLOCK && retire_st != MF_SHARED_RETRY) {
        return;
      }
    }

    if (tombstone_deadline_expired()) {
      return;
    }
    const bool tombstoned = process_tombstoned();
    if (tombstoned && !pending_completion_.has_value() && in_flight_launches_.empty() &&
        deferred_control_.has_value()) {
      ReceivedPacket packet = std::move(*deferred_control_);
      deferred_control_.reset();
      if (!handle_control_packet(std::move(packet))) {
        return;
      }
      continue;
    }

    const bool has_in_flight = !in_flight_launches_.empty();
    const bool can_ring_wait = !observer_ && !pending_completion_.has_value() && !tombstoned
#if METAFLUX_DAEMON_CDEV_BACKEND
                               && !cdev_worker_
#endif
                               ;
    if (can_ring_wait && (did_work || has_in_flight) && hot_ring_streak < 32U) {
      ++hot_ring_streak;
      const std::uint64_t hot_wait_ns = has_in_flight ? UINT64_C(20000) : UINT64_C(50000);
      if (mf_client_ring_wait_readable_v1(&submission_, hot_wait_ns) == MF_SHARED_SUCCESS ||
          has_in_flight) {
        continue;
      }
    }
    hot_ring_streak = 0U;

    const bool draining_completion = tombstoned && (pending_completion_.has_value() || has_in_flight);
    pollfd descriptor{.fd = peer_.get(),
                      .events = static_cast<short>(draining_completion ? 0 : POLLIN),
                      .revents = 0};
    int poll_result = -1;
    const int poll_timeout =
        draining_completion
            ? tombstone_poll_timeout_ms()
            : ((tombstoned || can_ring_wait || has_in_flight) ? 0 : kSessionPollMilliseconds);
    do {
      poll_result = poll(&descriptor, 1U, poll_timeout);
    } while (poll_result < 0 && errno == EINTR && shutdown_requested == 0);
    if (poll_result < 0) {
      return;
    }
    if ((descriptor.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
      return;
    }
    if (draining_completion) {
      continue;
    }
    if (poll_result == 0) {
      if (tombstoned) {
        return;
      }
      // Wait on the submission ring so both hot bursts and cold-idle requests
      // wake directly on producer publication without a 2 ms poll blindspot.
      if (can_ring_wait) {
        const std::uint64_t wait_ns =
            has_in_flight ? UINT64_C(20000) : (did_work ? UINT64_C(50000) : UINT64_C(500000));
        (void)mf_client_ring_wait_readable_v1(&submission_, wait_ns);
      }
      continue;
    }
    if ((descriptor.revents & POLLIN) != 0) {
      ReceivedPacket packet;
      const PacketStatus packet_status = receive_packet(peer_.get(), 1U, packet);
      if (packet_status != PacketStatus::kOk || !handle_control_packet(std::move(packet))) {
        return;
      }
    }
    if (tombstoned) {
      return;
    }
  }
}

} // namespace metaflux::service::detail
