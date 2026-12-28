#include "server_internal.hpp"

namespace metaflux::service::detail {

RegistryAuthority::~RegistryAuthority() {
  const std::scoped_lock lock(mutex_);
  if (initialized_) {
    (void)view_.close();
    initialized_ = false;
  }
  if (mapping_ != nullptr && mapping_size_ <= std::numeric_limits<std::size_t>::max()) {
    (void)munmap(mapping_, static_cast<std::size_t>(mapping_size_));
  }
  mapping_ = nullptr;
  fd_.reset();
}

mf_shared_status_v1 RegistryAuthority::initialize(mf_registry_view_id_v1 view_id,
                                                  std::uint64_t memory_capacity) noexcept {
  const std::scoped_lock lock(mutex_);
  memory_capacity_ = memory_capacity != 0U ? memory_capacity : kMemoryCapacity;
  if (initialized_ ||
      runtime::RegistryView::required_recovery_mapping_size(1U, mapping_size_) !=
          MF_SHARED_SUCCESS ||
      mapping_size_ > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  const long created =
      syscall(SYS_memfd_create, "metaflux-registry-v1", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  if (created < 0 || created > std::numeric_limits<int>::max()) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  fd_.reset(static_cast<int>(created));
  if (ftruncate(fd_.get(), static_cast<off_t>(mapping_size_)) != 0) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  mapping_ = mmap(nullptr, static_cast<std::size_t>(mapping_size_), PROT_READ | PROT_WRITE,
                  MAP_SHARED, fd_.get(), 0);
  if (mapping_ == MAP_FAILED) {
    mapping_ = nullptr;
    return MF_SHARED_SYSTEM_ERROR;
  }

  std::array<mf_virtual_device_identity_v1, 1> identities{};
  identities[0].identity_record_id = kIdentityRecordId;
  constexpr std::array<std::uint8_t, 16> logical_id{
      0x4d, 0x46, 0x58, 0x2d, 0x43, 0x50, 0x55, 0x2d,
      0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x31,
  };
  constexpr std::array<std::uint8_t, 16> gpu_uuid{
      0x4d, 0x46, 0x58, 0x43, 0x50, 0x55, 0x00, 0x01,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
  };
  std::copy(logical_id.begin(), logical_id.end(), identities[0].logical_device_id);
  std::copy(gpu_uuid.begin(), gpu_uuid.end(), identities[0].gpu_uuid);
  constexpr char display_name[] = "MetaFlux Virtual Compute Device";
  std::memcpy(identities[0].display_name, display_name, sizeof(display_name));
  identities[0].committed_generation = kDeviceGeneration;
  identities[0].capability_bits = 1U;
  identities[0].backend_id = 1U;
  identities[0].virtual_compute_capability = 70U;
  identities[0].pci_domain = 0U;
  identities[0].pci_bus = 0U;
  identities[0].pci_device = 1U;
  identities[0].pci_function = 0U;
  const std::array<runtime::FenceSnapshot, 1> fences{{
      {kIdentityRecordId, 1U, 1U, memory_capacity_, 0U, MF_DEVICE_STATE_ONLINE},
  }};
  if (runtime::RegistryView::initialize(mapping_, mapping_size_, view_id, view_id.view_serial,
                                        identities, fences, view_) != MF_SHARED_SUCCESS ||
      fcntl(fd_.get(), F_ADD_SEALS,
            F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_FUTURE_WRITE | F_SEAL_SEAL) != 0) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  view_id_ = view_id;
  initialized_ = true;
  runtime::lifecycle::Config lifecycle_config{};
  lifecycle_config.logical_device_id = kIdentityRecordId;
  lifecycle_config.daemon_incarnation = view_id.daemon_incarnation;
  lifecycle_config.initial_identity_record_id = kIdentityRecordId;
  lifecycle_config.initial_generation = kDeviceGeneration;
  lifecycle_config.initial_epoch = 1U;
  lifecycle_.emplace(lifecycle_config);
  if (!lifecycle_->valid()) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  lifecycle_ingress_.emplace(*lifecycle_);
  return publish_locked(monotonic_time_ns_coarse());
}

std::uint64_t RegistryAuthority::device_generation() const noexcept {
  const std::scoped_lock lock(mutex_);
  return lifecycle_.has_value() ? lifecycle_->snapshot().generation : kDeviceGeneration;
}

#if METAFLUX_DAEMON_CDEV_BACKEND
bool RegistryAuthority::attach_cdev_worker(
    metaflux::transport::cdev::CdevWorker& worker) noexcept {
  const std::scoped_lock lock(mutex_);
  return initialized_ && lifecycle_.has_value() && worker.attach_lifecycle(*lifecycle_);
}

bool RegistryAuthority::detach_cdev_worker(
    metaflux::transport::cdev::CdevWorker& worker) noexcept {
  const std::scoped_lock lock(mutex_);
  return lifecycle_.has_value() && lifecycle_->unregister_mirror(
                                      metaflux::runtime::lifecycle::MirrorKind::Cdev, &worker);
}

mf_shared_status_v1 RegistryAuthority::report_cdev_loss() noexcept {
  const std::scoped_lock lock(mutex_);
  if (!initialized_ || !lifecycle_.has_value() || !lifecycle_ingress_.has_value()) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  metaflux::runtime::lifecycle::ResultDetails details{};
  if (lifecycle_ingress_->submit_immediate(
          metaflux::runtime::lifecycle::ExternalEventKind::CdevDisconnect, 0U, details) !=
      metaflux::runtime::lifecycle::NormalizationResult::Accepted) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  switch (details.result) {
  case metaflux::runtime::lifecycle::Result::Accepted:
  case metaflux::runtime::lifecycle::Result::Duplicate:
    return MF_SHARED_SUCCESS;
  case metaflux::runtime::lifecycle::Result::DeviceLost:
    return MF_SHARED_DEVICE_LOST;
  case metaflux::runtime::lifecycle::Result::Stale:
    return MF_SHARED_STALE_HANDLE;
  case metaflux::runtime::lifecycle::Result::Timeout:
    return MF_SHARED_TIMEOUT;
  case metaflux::runtime::lifecycle::Result::ResourceExhausted:
    return MF_SHARED_RESOURCE_EXHAUSTED;
  default:
    return MF_SHARED_SYSTEM_ERROR;
  }
}
#endif

void RegistryAuthority::insert_interval_locked(IntervalWindow& window, WorkInterval interval) {
  auto& intervals = window.intervals;
  if (intervals.empty()) {
    intervals.push_back(interval);
    window.total_ns = interval.end_ns - interval.start_ns;
    return;
  }
  if (interval.start_ns >= intervals.back().start_ns) {
    if (intervals.back().end_ns >= interval.start_ns) {
      if (interval.end_ns > intervals.back().end_ns) {
        window.total_ns += interval.end_ns - intervals.back().end_ns;
        intervals.back().end_ns = interval.end_ns;
      }
      return;
    }
    intervals.push_back(interval);
    window.total_ns += interval.end_ns - interval.start_ns;
    return;
  }
  auto position = std::lower_bound(intervals.begin(), intervals.end(), interval.start_ns,
                                   [](const WorkInterval& existing, std::uint64_t start_ns) {
                                     return existing.start_ns < start_ns;
                                   });
  if (position != intervals.begin() && std::prev(position)->end_ns >= interval.start_ns) {
    --position;
    interval.start_ns = std::min(interval.start_ns, position->start_ns);
    interval.end_ns = std::max(interval.end_ns, position->end_ns);
    window.total_ns -= position->end_ns - position->start_ns;
    position = intervals.erase(position);
  }
  while (position != intervals.end() && position->start_ns <= interval.end_ns) {
    interval.end_ns = std::max(interval.end_ns, position->end_ns);
    window.total_ns -= position->end_ns - position->start_ns;
    position = intervals.erase(position);
  }
  intervals.insert(position, interval);
  window.total_ns += interval.end_ns - interval.start_ns;
}

std::uint64_t RegistryAuthority::window_active_time_locked(IntervalWindow& window,
                                                           std::uint64_t window_start,
                                                           std::uint64_t now_ns) noexcept {
  auto& intervals = window.intervals;
  while (!intervals.empty() && intervals.front().end_ns <= window_start) {
    window.total_ns -= intervals.front().end_ns - intervals.front().start_ns;
    intervals.pop_front();
  }
  std::uint64_t active_time_ns = window.total_ns;
  if (!intervals.empty() && intervals.front().start_ns < window_start) {
    active_time_ns -= window_start - intervals.front().start_ns;
  }
  for (auto it = intervals.rbegin(); it != intervals.rend() && it->end_ns > now_ns; ++it) {
    const std::uint64_t clamped_start = std::max(it->start_ns, window_start);
    if (now_ns < clamped_start) {
      active_time_ns -= it->end_ns - clamped_start;
    } else {
      active_time_ns -= it->end_ns - now_ns;
    }
  }
  return std::min(active_time_ns, kUtilizationWindowNs);
}

mf_shared_status_v1 RegistryAuthority::publish_locked(std::uint64_t now_ns) noexcept {
  if (!initialized_ || memory_used_ > memory_capacity_ || now_ns == 0U) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  const std::uint64_t window_start =
      now_ns > kUtilizationWindowNs ? now_ns - kUtilizationWindowNs : 0U;
  const std::uint64_t active_time_ns =
      window_active_time_locked(compute_intervals_, window_start, now_ns);
  const std::uint64_t memory_active_time_ns =
      window_active_time_locked(memory_intervals_, window_start, now_ns);
  mf_virtual_device_telemetry_v1 row{};
  row.identity_record_id = kIdentityRecordId;
  row.observed_lifecycle_sequence = lifecycle_sequence_;
  row.committed_work_items = committed_work_items_;
  row.completed_work_items = completed_work_items_;
  row.active_time_ns = active_time_ns;
  row.memory_active_time_ns = memory_active_time_ns;
  row.memory_used_bytes = memory_used_;
  row.memory_capacity_bytes = memory_capacity_;
  row.sample_time_ns = now_ns;
  return view_.publish_telemetry(std::span<const mf_virtual_device_telemetry_v1>(&row, 1U));
}

mf_shared_status_v1 RegistryAuthority::adjust_memory(std::uint64_t byte_count,
                                                     bool allocate) noexcept {
  if (byte_count == 0U) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  const std::scoped_lock lock(mutex_);
  if ((allocate && byte_count > memory_capacity_ - memory_used_) ||
      (!allocate && byte_count > memory_used_)) {
    return MF_SHARED_OVERFLOW;
  }
  const std::uint64_t previous = memory_used_;
  memory_used_ = allocate ? memory_used_ + byte_count : memory_used_ - byte_count;
  const mf_shared_status_v1 status = publish_locked(monotonic_time_ns_coarse());
  if (status != MF_SHARED_SUCCESS) {
    memory_used_ = previous;
  }
  return status;
}

mf_shared_status_v1 RegistryAuthority::record_work(std::uint64_t start_ns, std::uint64_t end_ns,
                                                   bool memory_active) noexcept {
  return record_work_batch(1U, start_ns, end_ns, memory_active ? start_ns : UINT64_C(0),
                           memory_active);
}

mf_shared_status_v1 RegistryAuthority::record_work_batch(std::uint64_t count,
                                                         std::uint64_t min_start_ns,
                                                         std::uint64_t end_ns,
                                                         std::uint64_t mem_min_start_ns,
                                                         bool any_memory_active) noexcept {
  if (count == 0U) {
    return MF_SHARED_SUCCESS;
  }
  if (min_start_ns == 0U || end_ns < min_start_ns ||
      (any_memory_active && (mem_min_start_ns == 0U || end_ns < mem_min_start_ns))) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  const std::scoped_lock lock(mutex_);
  if (committed_work_items_ > UINT64_MAX - count || completed_work_items_ > UINT64_MAX - count) {
    return MF_SHARED_OVERFLOW;
  }
  if (end_ns == min_start_ns || (any_memory_active && end_ns == mem_min_start_ns)) {
    if (end_ns == UINT64_MAX) {
      return MF_SHARED_OVERFLOW;
    }
    ++end_ns;
  }
  try {
    insert_interval_locked(compute_intervals_, {min_start_ns, end_ns});
    if (any_memory_active) {
      insert_interval_locked(memory_intervals_, {mem_min_start_ns, end_ns});
    }
  } catch (const std::bad_alloc&) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  committed_work_items_ += count;
  completed_work_items_ += count;
  return publish_locked(end_ns);
}

mf_shared_status_v1 RegistryAuthority::refresh_telemetry() noexcept {
  const std::scoped_lock lock(mutex_);
  return publish_locked(monotonic_time_ns_coarse());
}

mf_shared_status_v1
RegistryAuthority::update_policy(std::uint64_t identity_record_id, std::uint64_t policy_mask,
                                 std::uint64_t policy_value,
                                 std::uint64_t& out_lifecycle_sequence) noexcept {
  const std::scoped_lock lock(mutex_);
  if (!initialized_ || identity_record_id != kIdentityRecordId || policy_mask == 0U ||
      (policy_mask & ~MF_DEVICE_POLICY_KNOWN_BITS_V1) != 0U ||
      (policy_value & ~policy_mask) != 0U) {
    return MF_SHARED_INVALID_ARGUMENT;
  }

  const std::uint64_t generation =
      lifecycle_.has_value() ? lifecycle_->snapshot().generation : kDeviceGeneration;
  if (generation == 0U) {
    return MF_SHARED_DEVICE_LOST;
  }
  mf_generation_handle_v1 handle{};
  runtime::FenceSnapshot observed{};
  mf_shared_status_v1 status =
      view_.make_handle(0U, kIdentityRecordId, generation, MF_OBJECT_TYPE_CONTEXT, handle);
  if (status == MF_SHARED_SUCCESS) {
    status = view_.validate_device(handle, observed);
  }
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  lifecycle_sequence_ = observed.lifecycle_sequence;
  if ((observed.policy_bits & policy_mask) == policy_value) {
    out_lifecycle_sequence = observed.lifecycle_sequence;
    return MF_SHARED_SUCCESS;
  }
  if (observed.lifecycle_sequence == std::numeric_limits<std::uint64_t>::max()) {
    return MF_SHARED_OVERFLOW;
  }

  const auto* header = static_cast<const mf_shared_registry_header_v1*>(mapping_);
  const auto* device_admission = reinterpret_cast<const mf_device_admission_control_v1*>(
      static_cast<const std::uint8_t*>(mapping_) + header->device_admission_offset);
  const std::uint64_t admission =
      mf_atomic_load_u64_acquire(&device_admission[0].state_generation_tag);
  if (mf_device_admission_state_v1(admission) != MF_DEVICE_ADMISSION_OPEN) {
    return mf_device_admission_state_v1(admission) == MF_DEVICE_ADMISSION_UPDATING
               ? MF_SHARED_RETRY
               : MF_SHARED_DEVICE_LOST;
  }

  runtime::FenceSnapshot intended = observed;
  intended.lifecycle_sequence = observed.lifecycle_sequence + 1U;
  intended.policy_bits = (observed.policy_bits & ~policy_mask) | policy_value;
  std::uint32_t next_validation_generation = 0U;
  status = view_.publish_fence(0U, mf_device_admission_generation_v1(admission), intended,
                               next_validation_generation);
  if (status != MF_SHARED_SUCCESS || next_validation_generation == 0U) {
    return status == MF_SHARED_SUCCESS ? MF_SHARED_SYSTEM_ERROR : status;
  }
  lifecycle_sequence_ = intended.lifecycle_sequence;
  (void)publish_locked(monotonic_time_ns_coarse());

  status =
      view_.make_handle(0U, kIdentityRecordId, generation, MF_OBJECT_TYPE_CONTEXT, handle);
  if (status == MF_SHARED_SUCCESS) {
    status = view_.validate_device(handle, observed);
  }
  if (status != MF_SHARED_SUCCESS || observed.lifecycle_sequence < intended.lifecycle_sequence ||
      (observed.policy_bits & policy_mask) != policy_value) {
    return status == MF_SHARED_SUCCESS ? MF_SHARED_SYSTEM_ERROR : status;
  }
  out_lifecycle_sequence = observed.lifecycle_sequence;
  return MF_SHARED_SUCCESS;
}


mf_shared_status_v1 ResourceAuthority::reserve_session(std::uint32_t uid) noexcept {
  const std::scoped_lock lock(mutex_);
  auto found = std::find_if(by_uid_.begin(), by_uid_.end(),
                            [uid](const UidUsage& usage) { return usage.uid == uid; });
  if (global_sessions_ >= kMaximumSessions ||
      (found != by_uid_.end() && found->sessions >= kMaximumUidSessions)) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  if (found == by_uid_.end()) {
    try {
      by_uid_.push_back(UidUsage{.uid = uid});
    } catch (const std::bad_alloc&) {
      return MF_SHARED_RESOURCE_EXHAUSTED;
    }
    found = std::prev(by_uid_.end());
  }
  ++found->sessions;
  ++global_sessions_;
  return MF_SHARED_SUCCESS;
}

void ResourceAuthority::release_session(std::uint32_t uid) noexcept {
  const std::scoped_lock lock(mutex_);
  const auto found = std::find_if(by_uid_.begin(), by_uid_.end(),
                                  [uid](const UidUsage& usage) { return usage.uid == uid; });
  if (found != by_uid_.end() && found->sessions != 0U && global_sessions_ != 0U) {
    --found->sessions;
    --global_sessions_;
    erase_empty_locked();
  }
}

mf_shared_status_v1 ResourceAuthority::reserve_mapping(std::uint32_t uid,
                                                       std::uint64_t byte_count) noexcept {
  if (byte_count == 0U || byte_count > kMaximumMappedBytes) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  const std::scoped_lock lock(mutex_);
  auto found = std::find_if(by_uid_.begin(), by_uid_.end(),
                            [uid](const UidUsage& usage) { return usage.uid == uid; });
  const std::uint64_t uid_bytes = found == by_uid_.end() ? 0U : found->mapped_bytes;
  const std::size_t uid_objects = found == by_uid_.end() ? 0U : found->mapped_objects;
  if (byte_count > kMaximumMappedBytes - uid_bytes ||
      byte_count > kMaximumGlobalMappedBytes - global_mapped_bytes_ ||
      uid_objects >= kMaximumObjects || global_mapped_objects_ >= kMaximumGlobalMappedObjects) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  if (found == by_uid_.end()) {
    try {
      by_uid_.push_back(UidUsage{.uid = uid});
    } catch (const std::bad_alloc&) {
      return MF_SHARED_RESOURCE_EXHAUSTED;
    }
    found = std::prev(by_uid_.end());
  }
  found->mapped_bytes += byte_count;
  ++found->mapped_objects;
  global_mapped_bytes_ += byte_count;
  ++global_mapped_objects_;
  return MF_SHARED_SUCCESS;
}

void ResourceAuthority::release_mapping(std::uint32_t uid, std::uint64_t byte_count) noexcept {
  if (byte_count == 0U) {
    return;
  }
  const std::scoped_lock lock(mutex_);
  const auto found = std::find_if(by_uid_.begin(), by_uid_.end(),
                                  [uid](const UidUsage& usage) { return usage.uid == uid; });
  if (found != by_uid_.end() && byte_count <= found->mapped_bytes && found->mapped_objects != 0U &&
      byte_count <= global_mapped_bytes_ && global_mapped_objects_ != 0U) {
    found->mapped_bytes -= byte_count;
    --found->mapped_objects;
    global_mapped_bytes_ -= byte_count;
    --global_mapped_objects_;
    erase_empty_locked();
  }
}


mf_shared_status_v1
ProcessAuthority::register_session(std::uint32_t pid, bool live_context_accounting,
                                   std::uint64_t& out_session_id,
                                   std::shared_ptr<ProcessAdmission>& out_admission) noexcept {
  const std::optional<std::uint64_t> start = process_start_time(pid);
  ProcessSessionRecord record{};
  if (pid == 0U || !start.has_value() || !process_name(pid, record.name, record.name_length)) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  record.pid = pid;
  record.start_time_ticks = *start;
  record.live_contexts = live_context_accounting ? 0U : 1U;
  try {
    record.admission = std::make_shared<ProcessAdmission>();
    const std::scoped_lock lock(mutex_);
    prune_dead_locked();
    const std::optional<std::uint64_t> current = process_start_time(pid);
    if (!current.has_value() || *current != *start) {
      return MF_SHARED_STALE_HANDLE;
    }
    if (sessions_.size() >= kMaximumSessions ||
        next_session_id_ == std::numeric_limits<std::uint64_t>::max() ||
        revision_ == std::numeric_limits<std::uint64_t>::max()) {
      return MF_SHARED_RESOURCE_EXHAUSTED;
    }
    record.session_id = next_session_id_;
    sessions_.push_back(record);
    out_session_id = next_session_id_++;
    out_admission = std::move(record.admission);
    advance_revision_locked();
    return MF_SHARED_SUCCESS;
  } catch (const std::bad_alloc&) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
}

void ProcessAuthority::unregister_session(std::uint64_t session_id) noexcept {
  const std::scoped_lock lock(mutex_);
  const auto found = std::find_if(sessions_.begin(), sessions_.end(),
                                  [&](const auto& row) { return row.session_id == session_id; });
  if (found != sessions_.end()) {
    (void)found->admission->tombstone();
    if (found->used_memory_bytes != 0U) {
      (void)registry_authority_->adjust_memory(found->used_memory_bytes, false);
    }
    sessions_.erase(found);
    advance_revision_locked();
  }
}

mf_shared_status_v1 ProcessAuthority::allocate(std::uint64_t session_id,
                                               std::uint64_t byte_count) noexcept {
  if (byte_count == 0U) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  const std::scoped_lock lock(mutex_);
  const auto found = std::find_if(sessions_.begin(), sessions_.end(),
                                  [&](const auto& row) { return row.session_id == session_id; });
  if (found == sessions_.end() || !found->admission->admitted.load(std::memory_order_acquire)) {
    return MF_SHARED_STALE_HANDLE;
  }
  std::uint64_t aggregate = 0;
  for (const auto& row : sessions_) {
    if (row.pid == found->pid && row.start_time_ticks == found->start_time_ticks) {
      if (row.used_memory_bytes > std::numeric_limits<std::uint64_t>::max() - aggregate) {
        return MF_SHARED_OVERFLOW;
      }
      aggregate += row.used_memory_bytes;
    }
  }
  if (byte_count > std::numeric_limits<std::uint64_t>::max() - aggregate ||
      byte_count > std::numeric_limits<std::uint64_t>::max() - found->used_memory_bytes ||
      revision_ == std::numeric_limits<std::uint64_t>::max()) {
    return MF_SHARED_OVERFLOW;
  }
  const mf_shared_status_v1 telemetry_status = registry_authority_->adjust_memory(byte_count, true);
  if (telemetry_status != MF_SHARED_SUCCESS) {
    return telemetry_status;
  }
  found->used_memory_bytes += byte_count;
  advance_revision_locked();
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 ProcessAuthority::release(std::uint64_t session_id,
                                              std::uint64_t byte_count) noexcept {
  if (byte_count == 0U) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  const std::scoped_lock lock(mutex_);
  const auto found = std::find_if(sessions_.begin(), sessions_.end(),
                                  [&](const auto& row) { return row.session_id == session_id; });
  if (found == sessions_.end() || !found->admission->admitted.load(std::memory_order_acquire)) {
    return MF_SHARED_STALE_HANDLE;
  }
  if (byte_count > found->used_memory_bytes ||
      revision_ == std::numeric_limits<std::uint64_t>::max()) {
    return MF_SHARED_OVERFLOW;
  }
  const mf_shared_status_v1 telemetry_status =
      registry_authority_->adjust_memory(byte_count, false);
  if (telemetry_status != MF_SHARED_SUCCESS) {
    return telemetry_status;
  }
  found->used_memory_bytes -= byte_count;
  advance_revision_locked();
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 ProcessAuthority::context_acquire(std::uint64_t session_id) noexcept {
  const std::scoped_lock lock(mutex_);
  const auto found = std::find_if(sessions_.begin(), sessions_.end(),
                                  [&](const auto& row) { return row.session_id == session_id; });
  if (found == sessions_.end() || !found->admission->admitted.load(std::memory_order_acquire)) {
    return MF_SHARED_STALE_HANDLE;
  }
  if (found->live_contexts == std::numeric_limits<std::uint32_t>::max() ||
      revision_ == std::numeric_limits<std::uint64_t>::max()) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  ++found->live_contexts;
  advance_revision_locked();
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 ProcessAuthority::context_release(std::uint64_t session_id) noexcept {
  const std::scoped_lock lock(mutex_);
  const auto found = std::find_if(sessions_.begin(), sessions_.end(),
                                  [&](const auto& row) { return row.session_id == session_id; });
  if (found == sessions_.end() || !found->admission->admitted.load(std::memory_order_acquire)) {
    return MF_SHARED_STALE_HANDLE;
  }
  if (found->live_contexts == 0U) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  if (revision_ == std::numeric_limits<std::uint64_t>::max()) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  --found->live_contexts;
  advance_revision_locked();
  return MF_SHARED_SUCCESS;
}

void ProcessAuthority::prune_dead_locked() noexcept {
  bool changed = false;
  for (auto& row : sessions_) {
    const std::optional<std::uint64_t> current = process_start_time(row.pid);
    if (current.has_value() && *current == row.start_time_ticks) {
      continue;
    }
    changed = row.admission->tombstone() || changed;
  }
  if (changed) {
    advance_revision_locked();
  }
}

mf_shared_status_v1 ProcessAuthority::snapshot(ProcessSnapshotPayload& out_payload) noexcept {
  struct Aggregate final {
    std::uint32_t pid = 0;
    std::uint64_t start_time_ticks = 0;
    std::uint64_t used_memory_bytes = 0;
    bool has_live_context = false;
    std::uint32_t name_length = 0;
    std::array<std::uint8_t, MF_CLIENT_PROCESS_NAME_SIZE_V1> name{};
  };
  std::vector<Aggregate> aggregates;
  std::uint64_t revision = 0;
  try {
    const std::scoped_lock lock(mutex_);
    prune_dead_locked();
    for (const auto& session : sessions_) {
      if (!session.admission->admitted.load(std::memory_order_acquire)) {
        continue;
      }
      auto found = std::find_if(aggregates.begin(), aggregates.end(), [&](const auto& row) {
        return row.pid == session.pid && row.start_time_ticks == session.start_time_ticks;
      });
      if (found == aggregates.end()) {
        aggregates.push_back(Aggregate{session.pid, session.start_time_ticks,
                                       session.used_memory_bytes, session.live_contexts != 0U,
                                       session.name_length, session.name});
      } else {
        if (session.used_memory_bytes >
            std::numeric_limits<std::uint64_t>::max() - found->used_memory_bytes) {
          return MF_SHARED_OVERFLOW;
        }
        found->used_memory_bytes += session.used_memory_bytes;
        found->has_live_context = found->has_live_context || session.live_contexts != 0U;
      }
    }
    std::erase_if(aggregates, [](const auto& row) { return !row.has_live_context; });
    if (aggregates.size() > MF_CLIENT_PROCESS_SNAPSHOT_CAPACITY_V1) {
      return MF_SHARED_RESOURCE_EXHAUSTED;
    }
    revision = revision_;
  } catch (const std::bad_alloc&) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  std::sort(aggregates.begin(), aggregates.end(),
            [](const auto& left, const auto& right) { return left.pid < right.pid; });
  std::uint64_t byte_count = 0;
  if (mf_client_process_snapshot_size_v1(static_cast<std::uint32_t>(aggregates.size()),
                                         &byte_count) != MF_CLIENT_CONTROL_OK ||
      byte_count > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
    return MF_SHARED_OVERFLOW;
  }
  const long created =
      syscall(SYS_memfd_create, "metaflux-process-snapshot-v1", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  if (created < 0 || created > std::numeric_limits<int>::max()) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  UniqueFd fd(static_cast<int>(created));
  if (ftruncate(fd.get(), static_cast<off_t>(byte_count)) != 0) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  void* mapping = mmap(nullptr, static_cast<std::size_t>(byte_count), PROT_READ | PROT_WRITE,
                       MAP_SHARED, fd.get(), 0);
  if (mapping == MAP_FAILED) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  auto* bytes = static_cast<std::uint8_t*>(mapping);
  const std::uint64_t generation = registry_authority_->device_generation();
  if (generation == 0U) {
    (void)munmap(mapping, static_cast<std::size_t>(byte_count));
    return MF_SHARED_DEVICE_LOST;
  }
  mf_client_process_snapshot_header_init_v1(
      reinterpret_cast<mf_client_process_snapshot_header_v1*>(bytes), revision,
      static_cast<std::uint32_t>(aggregates.size()));
  for (std::uint32_t index = 0; index < aggregates.size(); ++index) {
    const Aggregate& source = aggregates[index];
    mf_client_process_snapshot_row_init_v1(
        mf_client_process_snapshot_mutable_row_v1_at(bytes, index), source.pid,
        MF_CLIENT_PROCESS_KIND_COMPUTE_V1, source.start_time_ticks, kIdentityRecordId,
        generation, source.used_memory_bytes, source.name.data(), source.name_length);
  }
  const bool valid =
      mf_client_process_snapshot_validate_v1(bytes, byte_count) == MF_CLIENT_CONTROL_OK;
  if (munmap(mapping, static_cast<std::size_t>(byte_count)) != 0 || !valid ||
      fcntl(fd.get(), F_ADD_SEALS, F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_WRITE | F_SEAL_SEAL) != 0) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  out_payload.fd = std::move(fd);
  out_payload.revision = revision;
  out_payload.size = byte_count;
  return MF_SHARED_SUCCESS;
}

} // namespace metaflux::service::detail
