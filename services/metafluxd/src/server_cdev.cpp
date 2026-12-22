#include "server_internal.hpp"

#if METAFLUX_DAEMON_CDEV_BACKEND

namespace metaflux::service::detail {

mf_shared_status_v1
Session::cdev_object_lookup(void* context, std::uint64_t object_id, std::uint64_t object_generation,
                            std::uint32_t expected_kind, bool for_write,
                            metaflux::transport::cdev::CdevObjectTableView* out) noexcept {
  if (context == nullptr || out == nullptr || object_id == 0U || object_generation == 0U) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  auto* session = static_cast<Session*>(context);
  Object* object = nullptr;
  mf_shared_status_v1 status = MF_SHARED_INVALID_ARGUMENT;
  if (expected_kind == 0U) {
    status = session->resolve_memory(object_id, object_generation, for_write, object);
  } else {
    ObjectKind kind = ObjectKind::kDeviceMemory;
    switch (expected_kind) {
    case MF_OBJECT_TYPE_DEVICE_MEMORY:
      kind = ObjectKind::kDeviceMemory;
      break;
    case MF_OBJECT_TYPE_HOST_MEMORY:
      kind = ObjectKind::kHostMemory;
      break;
    case MF_OBJECT_TYPE_ARTIFACT:
      kind = ObjectKind::kArtifact;
      break;
    case MF_OBJECT_TYPE_ARGUMENT_BLOCK:
      kind = ObjectKind::kArgumentBlock;
      break;
    case MF_OBJECT_TYPE_MODULE:
      kind = ObjectKind::kModule;
      break;
    default:
      return MF_SHARED_INVALID_ARGUMENT;
    }
    status = session->resolve(object_id, object_generation, kind, object);
  }
  if (status != MF_SHARED_SUCCESS || object == nullptr || object->data() == nullptr ||
      object->byte_size() == 0U) {
    return status == MF_SHARED_SUCCESS ? MF_SHARED_MALFORMED : status;
  }
  if (for_write && object->mutable_data() == nullptr) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  *out = {};
  out->object_id = object->id;
  out->object_generation = object->generation;
  out->object_kind = static_cast<std::uint32_t>(object->kind);
  if ((object->access_flags & MF_CLIENT_CONTROL_FLAG_READ) != 0U) {
    out->access_flags |= MF_ARGUMENT_BUFFER_READ;
  }
  if ((object->access_flags & MF_CLIENT_CONTROL_FLAG_WRITE) != 0U) {
    out->access_flags |= MF_ARGUMENT_BUFFER_WRITE;
  }
  out->data = object->data();
  out->address = for_write ? object->mutable_data() : const_cast<std::uint8_t*>(object->data());
  out->byte_size = object->byte_size();
  if (object->kind == ObjectKind::kDeviceMemory || object->kind == ObjectKind::kHostMemory) {
    const mf_shared_status_v1 memory_status =
        session->ensure_cdev_object_memory(*object, &out->backend_reference);
    if (memory_status != MF_SHARED_SUCCESS) {
      return memory_status;
    }
  }
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1
Session::cdev_memory_import(void* context, mf_backend_instance_v1 instance,
                            mf_backend_context_v1 backend_context, void* address,
                            std::uint64_t byte_count,
                            metaflux::transport::cdev::CdevBackendMemoryReference* out) noexcept {
  if (context == nullptr || out == nullptr || address == nullptr || byte_count == 0U) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  auto* session = static_cast<Session*>(context);
  if (session->cdev_backend_api_ == nullptr || instance != session->cdev_backend_instance_ ||
      backend_context != session->cdev_backend_context_) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  metaflux::transport::cdev::CdevRegisteredMemory registered{};
  const mf_shared_status_v1 register_status = session->cdev_worker_session_.register_memory(
      address, byte_count,
      MF_UAPI_MEMORY_REGISTER_FLAG_READ_V0 | MF_UAPI_MEMORY_REGISTER_FLAG_WRITE_V0, registered);
  if (register_status != MF_SHARED_SUCCESS) {
    return register_status;
  }
  mf_backend_memory_v1 handle = 0U;
  const mf_backend_status_v1 status =
      mf_cpu_backend_import_host_memory_v1(instance, backend_context, address, byte_count, &handle);
  if (status != MF_BACKEND_SUCCESS) {
    session->cdev_worker_session_.close_registered_memory(registered);
    return cdev_backend_status(status);
  }
  if (handle == 0U) {
    session->cdev_worker_session_.close_registered_memory(registered);
    return MF_SHARED_SYSTEM_ERROR;
  }
  try {
    const auto [entry, inserted] = session->cdev_memories_.try_emplace(
        handle, CdevMemoryEntry{.persistent = false,
                                 .retired = false,
                                 .active_references = 0U,
                                 .registered = registered});
    if (!inserted || entry->second.persistent) {
      if (session->cdev_backend_api_->free_memory != nullptr) {
        session->cdev_backend_api_->free_memory(instance, handle);
      }
      session->cdev_worker_session_.close_registered_memory(registered);
      return MF_SHARED_SYSTEM_ERROR;
    }
  } catch (const std::bad_alloc&) {
    if (session->cdev_backend_api_->free_memory != nullptr) {
      session->cdev_backend_api_->free_memory(instance, handle);
    }
    session->cdev_worker_session_.close_registered_memory(registered);
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  *out = {
      .handle = handle,
      .retain = &Session::cdev_memory_retain,
      .release = &Session::cdev_memory_release,
      .context = session,
  };
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 Session::cdev_memory_retain(void* context,
                                                mf_backend_memory_v1 memory) noexcept {
  if (context == nullptr || memory == 0U) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  auto* session = static_cast<Session*>(context);
  if (session->cdev_backend_api_ == nullptr || session->cdev_backend_instance_ == 0U) {
    return MF_SHARED_STALE_HANDLE;
  }
  const auto found = session->cdev_memories_.find(memory);
  if (found == session->cdev_memories_.end() || found->second.retired ||
      found->second.active_references == std::numeric_limits<std::uint64_t>::max()) {
    return MF_SHARED_STALE_HANDLE;
  }
  ++found->second.active_references;
  return MF_SHARED_SUCCESS;
}

void Session::cdev_memory_release(void* context, mf_backend_memory_v1 memory) noexcept {
  if (context == nullptr || memory == 0U) {
    return;
  }
  auto* session = static_cast<Session*>(context);
  const auto found = session->cdev_memories_.find(memory);
  if (found == session->cdev_memories_.end()) {
    return;
  }
  if (found->second.active_references != 0U) {
    --found->second.active_references;
  }
  const bool reclaim = !found->second.persistent ||
                       (found->second.retired && found->second.active_references == 0U);
  if (!reclaim) {
    return;
  }
  if (session->cdev_backend_api_ != nullptr && session->cdev_backend_instance_ != 0U &&
      session->cdev_backend_api_->free_memory != nullptr) {
    session->cdev_backend_api_->free_memory(session->cdev_backend_instance_, memory);
  }
  session->cdev_worker_session_.close_registered_memory(found->second.registered);
  session->cdev_memories_.erase(found);
}

mf_shared_status_v1 Session::cdev_launch_resolve(
    void* context, const mf_ring_descriptor_v1* request,
    metaflux::transport::cdev::CdevLaunchResolution* out) noexcept {
  constexpr std::uint64_t kLaunchPayloadOffset = 0U;
  constexpr std::uint32_t kDefaultBlockSize = 64U;
  auto* session = static_cast<Session*>(context);
  if (session == nullptr || request == nullptr || out == nullptr ||
      request->opcode != MF_RING_OPCODE_LAUNCH || request->flags != 0U ||
      request->target_id != session->device_generation() || request->arguments[0] == 0U ||
      request->arguments[1] == 0U || request->arguments[2] == 0U || request->arguments[3] == 0U) {
    return MF_SHARED_MALFORMED;
  }
  Object* module = nullptr;
  Object* argument_block = nullptr;
  if (session->resolve(request->arguments[0], request->arguments[1], ObjectKind::kModule, module) !=
          MF_SHARED_SUCCESS ||
      session->resolve(request->arguments[2], request->arguments[3], ObjectKind::kArgumentBlock,
                       argument_block) != MF_SHARED_SUCCESS) {
    return MF_SHARED_STALE_HANDLE;
  }
  if (module == nullptr || module->cdev_backend_module == 0U || argument_block == nullptr ||
      argument_block->data() == nullptr || argument_block->byte_size() == 0U) {
    return MF_SHARED_NOT_SUPPORTED;
  }
  const mf_shared_status_v1 argument_status = mf_client_argument_block_validate_v1(
      argument_block->data(), argument_block->byte_size());
  if (argument_status != MF_SHARED_SUCCESS) {
    return argument_status;
  }
  const auto* source_header =
      reinterpret_cast<const mf_argument_block_header_v1*>(argument_block->data());
  if (source_header->entry_count == 0U ||
      source_header->entry_count > MF_CPU_BACKEND_MAX_ARGUMENTS_V1 ||
      source_header->flags == MF_ARGUMENT_BLOCK_FLAG_COPY_REGION_V1 ||
      (source_header->flags & ~MF_ARGUMENT_BLOCK_FLAG_LAUNCH_DIMENSIONS_XY_V1) != 0U) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  const std::uint64_t argument_size =
      sizeof(mf_cpu_backend_argument_block_header_v1) +
      static_cast<std::uint64_t>(source_header->entry_count) *
          sizeof(mf_cpu_backend_argument_v1);
  if (argument_size > session->cdev_worker_session_.payload_mapping_size() ||
      kLaunchPayloadOffset >
          session->cdev_worker_session_.payload_mapping_size() - argument_size ||
      argument_size > SIZE_MAX || session->cdev_worker_session_.payload_mapping() == nullptr) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  *out = {};
  auto* destination = session->cdev_worker_session_.payload_mapping() + kLaunchPayloadOffset;
  auto* destination_header =
      reinterpret_cast<mf_cpu_backend_argument_block_header_v1*>(destination);
  destination_header->magic = MF_CPU_BACKEND_ARGUMENT_BLOCK_MAGIC_V1;
  destination_header->version = MF_CPU_BACKEND_ARGUMENT_BLOCK_VERSION_V1;
  destination_header->header_size = sizeof(*destination_header);
  destination_header->entry_size = sizeof(mf_cpu_backend_argument_v1);
  destination_header->entry_count = source_header->entry_count;
  destination_header->reserved_word = 0U;
  destination_header->total_size = argument_size;
  std::memset(destination_header->reserved, 0, sizeof(destination_header->reserved));

  const auto* source_entries = reinterpret_cast<const mf_argument_entry_v1*>(
      argument_block->data() + sizeof(mf_argument_block_header_v1));
  auto* destination_entries = reinterpret_cast<mf_cpu_backend_argument_v1*>(
      destination + sizeof(mf_cpu_backend_argument_block_header_v1));
  std::uint32_t launch_count = 1U;
  std::uint32_t memory_reference_count = 0U;
  for (std::uint32_t index = 0U; index < source_header->entry_count; ++index) {
    const mf_argument_entry_v1& source_entry = source_entries[index];
    mf_cpu_backend_argument_v1& destination_entry = destination_entries[index];
    destination_entry = {};
    if (source_entry.kind == MF_ARGUMENT_KIND_U32 || source_entry.kind == MF_ARGUMENT_KIND_F32 ||
        source_entry.kind == MF_ARGUMENT_KIND_F64) {
      if (source_entry.flags != 0U || source_entry.object_id != 0U ||
          source_entry.object_generation != 0U ||
          (source_entry.kind != MF_ARGUMENT_KIND_F64 && source_entry.value > UINT32_MAX)) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      destination_entry.kind = source_entry.kind == MF_ARGUMENT_KIND_F64
                                   ? MF_CPU_BACKEND_ARGUMENT_KIND_F64_V1
                                   : (source_entry.kind == MF_ARGUMENT_KIND_F32
                                          ? MF_CPU_BACKEND_ARGUMENT_KIND_F32_V1
                                          : MF_CPU_BACKEND_ARGUMENT_KIND_U32_V1);
      destination_entry.value = source_entry.value;
      if (source_entry.kind == MF_ARGUMENT_KIND_U32) {
        launch_count = static_cast<std::uint32_t>(source_entry.value);
      }
      continue;
    }
    if (source_entry.kind != MF_ARGUMENT_KIND_BUFFER ||
        (source_entry.flags & ~MF_ARGUMENT_BUFFER_KNOWN_FLAGS) != 0U ||
        (source_entry.flags & (MF_ARGUMENT_BUFFER_READ | MF_ARGUMENT_BUFFER_WRITE)) == 0U ||
        ((source_entry.flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != 0U &&
         ((source_entry.flags & MF_ARGUMENT_BUFFER_WRITE) == 0U ||
          (source_entry.flags & MF_ARGUMENT_BUFFER_READ) != 0U || source_entry.value != 0U)) ||
        memory_reference_count >=
            metaflux::transport::cdev::kCdevLaunchMemoryReferenceCapacity) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    const bool writable = (source_entry.flags & MF_ARGUMENT_BUFFER_WRITE) != 0U;
    metaflux::transport::cdev::CdevObjectTableView view{};
    const mf_shared_status_v1 view_status = cdev_object_lookup(
        session, source_entry.object_id, source_entry.object_generation, 0U, writable, &view);
    if (view_status != MF_SHARED_SUCCESS) {
      return view_status;
    }
    if ((source_entry.flags & MF_ARGUMENT_BUFFER_READ) != 0U &&
        view.object_kind == MF_OBJECT_TYPE_HOST_MEMORY &&
        (view.access_flags & MF_CLIENT_CONTROL_FLAG_READ) == 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (view.address == nullptr || source_entry.value >= view.byte_size ||
        (view.byte_size - source_entry.value) % sizeof(std::uint32_t) != 0U ||
        reinterpret_cast<std::uintptr_t>(view.address) >
            std::numeric_limits<std::uintptr_t>::max() - source_entry.value ||
        (reinterpret_cast<std::uintptr_t>(view.address) + source_entry.value) %
                alignof(std::uint32_t) != 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    const auto& reference = view.backend_reference;
    if (reference.handle == 0U || reference.retain == nullptr || reference.release == nullptr) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    destination_entry.kind = MF_CPU_BACKEND_ARGUMENT_KIND_BUFFER_V1;
    destination_entry.flags = writable ? MF_CPU_BACKEND_ARGUMENT_BUFFER_WRITE_V1
                                       : MF_CPU_BACKEND_ARGUMENT_BUFFER_READ_V1;
    destination_entry.memory = reference.handle;
    destination_entry.offset = source_entry.value;
    destination_entry.byte_count = view.byte_size - source_entry.value;
    out->memory_references[memory_reference_count] = reference;
    ++memory_reference_count;
  }

  out->module = module->cdev_backend_module;
  out->kernel_id = MF_KERNEL_PRIMARY_ENTRY_ID;
  out->argument_offset = kLaunchPayloadOffset;
  out->argument_size = argument_size;
  out->grid[0] = 1U;
  out->grid[1] = 1U;
  out->grid[2] = 1U;
  out->block[0] = kDefaultBlockSize;
  out->block[1] = 1U;
  out->block[2] = 1U;
  if ((source_header->flags & MF_ARGUMENT_BLOCK_FLAG_LAUNCH_DIMENSIONS_XY_V1) != 0U) {
    if (source_header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] > UINT32_MAX ||
        source_header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_Y_INDEX_V1] > UINT32_MAX ||
        source_header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] > UINT32_MAX ||
        source_header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_Y_INDEX_V1] > UINT32_MAX) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    out->grid[0] = static_cast<std::uint32_t>(
        source_header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1]);
    out->grid[1] = static_cast<std::uint32_t>(
        source_header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_Y_INDEX_V1]);
    out->block[0] = static_cast<std::uint32_t>(
        source_header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1]);
    out->block[1] = static_cast<std::uint32_t>(
        source_header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_Y_INDEX_V1]);
  } else {
    out->grid[0] = static_cast<std::uint32_t>(std::max<std::uint64_t>(
        1U, (static_cast<std::uint64_t>(launch_count) + kDefaultBlockSize - 1U) /
                kDefaultBlockSize));
  }
  if (out->grid[0] == 0U || out->grid[1] == 0U || out->block[0] == 0U || out->block[1] == 0U) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  out->memory_reference_count = memory_reference_count;
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 Session::cdev_worker_lease_acquire(void* context) noexcept {
  auto* session = static_cast<Session*>(context);
  return session != nullptr && session->cdev_worker_ != nullptr ? MF_SHARED_SUCCESS
                                                                  : MF_SHARED_STALE_HANDLE;
}

void Session::cdev_worker_lease_release(void* context) noexcept { (void)context; }

bool Session::cdev_worker_rebind(void* context, std::uint64_t generation,
                                  metaflux::transport::cdev::WorkerQueueView* out_view,
                                  metaflux::transport::cdev::CdevBackendBinding* out_backend) noexcept {
  auto* session = static_cast<Session*>(context);
  if (session == nullptr || out_view == nullptr || out_backend == nullptr || generation == 0U) {
    return false;
  }
  // Re-open the live kernel cdev lease. The static module still owns a single
  // generation; discover its current view rather than requiring the daemon
  // registry incarnation to match.
  metaflux::transport::cdev::CdevWorkerSession new_session{};
  const mf_shared_status_v1 open_status =
      metaflux::transport::cdev::CdevWorkerSession::open_current(nullptr, new_session);
  if (open_status != MF_SHARED_SUCCESS) {
    return false;
  }
  (void)generation;
  const mf_shared_status_v1 map_status = new_session.ensure_payload(64U * 1024U);
  if (map_status != MF_SHARED_SUCCESS) {
    new_session.close();
    return false;
  }
  // Import payload into the backend.
  mf_backend_memory_v1 payload_memory = 0U;
  const mf_backend_status_v1 import_status = mf_cpu_backend_import_host_memory_v1(
      session->cdev_backend_instance_, session->cdev_backend_context_,
      new_session.payload_mapping(), new_session.payload_mapping_size(), &payload_memory);
  if (import_status != MF_BACKEND_SUCCESS || payload_memory == 0U) {
    new_session.close();
    return false;
  }
  // Swap the new session into the persistent field so out_view pointers remain valid.
  session->cdev_worker_session_ = std::move(new_session);
  // Track the new payload memory in the ownership map.
  try {
    const auto [entry, inserted] = session->cdev_memories_.try_emplace(
        payload_memory, CdevMemoryEntry{.persistent = true, .retired = false, .active_references = 0U});
    if (!inserted || !entry->second.persistent) {
      if (session->cdev_backend_api_->free_memory != nullptr) {
        session->cdev_backend_api_->free_memory(session->cdev_backend_instance_, payload_memory);
      }
      return false;
    }
  } catch (const std::bad_alloc&) {
    if (session->cdev_backend_api_->free_memory != nullptr) {
      session->cdev_backend_api_->free_memory(session->cdev_backend_instance_, payload_memory);
    }
    return false;
  }
  session->cdev_payload_backend_memory_ = payload_memory;
  // Populate the complete backend binding (matching bind_cdev_worker).
  *out_view = session->cdev_worker_session_.queue_view();
  *out_backend = {};
  out_backend->api = session->cdev_backend_api_;
  out_backend->instance = session->cdev_backend_instance_;
  out_backend->queue = session->cdev_backend_queue_;
  out_backend->memory = payload_memory;
  out_backend->memory_reference = {
      .handle = payload_memory,
      .retain = &Session::cdev_memory_retain,
      .release = &Session::cdev_memory_release,
      .context = session,
  };
  out_backend->copy_resolver = &metaflux::transport::cdev::CdevObjectTableResolver::callback;
  out_backend->copy_context = &session->cdev_resolver_;
  out_backend->launch_resolver = &Session::cdev_launch_resolve;
  out_backend->launch_context = session;
  out_backend->lease_acquire = &Session::cdev_worker_lease_acquire;
  out_backend->lease_release = &Session::cdev_worker_lease_release;
  out_backend->lease_context = session;
  out_backend->rebind = &Session::cdev_worker_rebind;
  out_backend->rebind_context = session;
  out_backend->retire = &Session::cdev_worker_retire;
  out_backend->retire_context = session;
  out_backend->generation = session->cdev_worker_session_.lease().generation;
  // Clear stale generation-bound object memory handles; the resolver will
  // re-import them through the new session on next use.
  session->objects_.for_each([](std::uint64_t, std::unique_ptr<Object>& object) {
    if (object != nullptr && object->cdev_backend_memory != 0U) {
      object->cdev_backend_memory = 0U;
    }
  });
  session->cdev_resolver_.configure(session, &Session::cdev_object_lookup, session,
                                    &Session::cdev_memory_import, session->cdev_backend_instance_,
                                    session->cdev_backend_context_);
  // Retire and release the old payload memory.
  const mf_backend_memory_v1 old_payload = session->cdev_payload_backend_memory_;
  if (old_payload != 0U && old_payload != payload_memory) {
    const auto found = session->cdev_memories_.find(old_payload);
    if (found != session->cdev_memories_.end()) {
      found->second.retired = true;
    }
    session->cdev_memory_release(session, old_payload);
  }
  return true;
}

void Session::cdev_worker_retire(void* context) noexcept {
  auto* session = static_cast<Session*>(context);
  if (session == nullptr) {
    return;
  }
  // Release the retired payload memory.
  session->release_cdev_payload_memory();
}

mf_shared_status_v1 Session::initialize_cdev_backend() noexcept {
  if (cdev_backend_api_ != nullptr) {
    return MF_SHARED_SUCCESS;
  }
  const auto* api = mf_cpu_backend_get_api_v1();
  constexpr std::uint32_t required_copy_size = static_cast<std::uint32_t>(
      offsetof(mf_backend_api_v1, copy) + sizeof(((mf_backend_api_v1*)nullptr)->copy));
  constexpr std::uint32_t required_launch_size = static_cast<std::uint32_t>(
      offsetof(mf_backend_api_v1, submit) + sizeof(((mf_backend_api_v1*)nullptr)->submit));
  if (api == nullptr ||
      mf_backend_api_validate_v1(api, required_copy_size, MF_BACKEND_CAP_COPY) !=
          MF_BACKEND_SUCCESS ||
      mf_backend_api_validate_v1(api, required_launch_size, MF_BACKEND_CAP_LAUNCH) !=
          MF_BACKEND_SUCCESS ||
      api->create_instance == nullptr || api->destroy_instance == nullptr ||
      api->create_context == nullptr || api->destroy_context == nullptr ||
      api->create_queue == nullptr || api->destroy_queue == nullptr || api->copy == nullptr ||
      api->load_module == nullptr || api->unload_module == nullptr || api->submit == nullptr) {
    return MF_SHARED_NOT_SUPPORTED;
  }
  mf_backend_instance_v1 instance = 0U;
  mf_backend_context_v1 backend_context = 0U;
  mf_backend_queue_v1 queue = 0U;
  mf_backend_status_v1 status = api->create_instance(nullptr, &instance);
  if (status != MF_BACKEND_SUCCESS) {
    return cdev_backend_status(status);
  }
  if (instance == 0U) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  status = api->create_context(instance, 0U, &backend_context);
  if (status != MF_BACKEND_SUCCESS) {
    api->destroy_instance(instance);
    return cdev_backend_status(status);
  }
  if (backend_context == 0U) {
    api->destroy_instance(instance);
    return MF_SHARED_SYSTEM_ERROR;
  }
  status = api->create_queue(instance, backend_context, &queue);
  if (status != MF_BACKEND_SUCCESS) {
    api->destroy_context(instance, backend_context);
    api->destroy_instance(instance);
    return cdev_backend_status(status);
  }
  if (queue == 0U) {
    api->destroy_context(instance, backend_context);
    api->destroy_instance(instance);
    return MF_SHARED_SYSTEM_ERROR;
  }
  cdev_backend_api_ = api;
  cdev_backend_instance_ = instance;
  cdev_backend_context_ = backend_context;
  cdev_backend_queue_ = queue;
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 Session::bind_cdev_worker() noexcept {
  if (cdev_worker_ != nullptr) {
    return MF_SHARED_SUCCESS;
  }
  const std::uint64_t generation = device_generation();
  if (generation == 0U) {
    return MF_SHARED_DEVICE_LOST;
  }
  mf_shared_status_v1 status = initialize_cdev_backend();
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  // The static kernel cdev publishes a fixed view/generation independent of the
  // daemon's random incarnation. Discover the live lease instead of requiring
  // the daemon registry view to match the kernel fixture.
  status = metaflux::transport::cdev::CdevWorkerSession::open_current(nullptr,
                                                                      cdev_worker_session_);
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  status = cdev_worker_session_.ensure_payload(64U * 1024U);
  if (status != MF_SHARED_SUCCESS) {
    cdev_worker_session_.close();
    return status;
  }

  mf_backend_memory_v1 payload_memory = 0U;
  const mf_backend_status_v1 import_status = mf_cpu_backend_import_host_memory_v1(
      cdev_backend_instance_, cdev_backend_context_, cdev_worker_session_.payload_mapping(),
      cdev_worker_session_.payload_mapping_size(), &payload_memory);
  if (import_status != MF_BACKEND_SUCCESS || payload_memory == 0U) {
    cdev_worker_session_.close();
    return import_status == MF_BACKEND_SUCCESS ? MF_SHARED_SYSTEM_ERROR
                                               : cdev_backend_status(import_status);
  }
  try {
    const auto [entry, inserted] = cdev_memories_.try_emplace(
        payload_memory, CdevMemoryEntry{.persistent = true, .retired = false, .active_references = 0U});
    if (!inserted || !entry->second.persistent) {
      if (cdev_backend_api_->free_memory != nullptr) {
        cdev_backend_api_->free_memory(cdev_backend_instance_, payload_memory);
      }
      cdev_worker_session_.close();
      return MF_SHARED_SYSTEM_ERROR;
    }
  } catch (const std::bad_alloc&) {
    if (cdev_backend_api_->free_memory != nullptr) {
      cdev_backend_api_->free_memory(cdev_backend_instance_, payload_memory);
    }
    cdev_worker_session_.close();
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  cdev_payload_backend_memory_ = payload_memory;
  cdev_resolver_.configure(this, &Session::cdev_object_lookup, this,
                           &Session::cdev_memory_import, cdev_backend_instance_,
                           cdev_backend_context_);

  metaflux::transport::cdev::CdevBackendBinding binding{};
  binding.api = cdev_backend_api_;
  binding.instance = cdev_backend_instance_;
  binding.queue = cdev_backend_queue_;
  binding.memory = cdev_payload_backend_memory_;
  binding.memory_reference = {
      .handle = cdev_payload_backend_memory_,
      .retain = &Session::cdev_memory_retain,
      .release = &Session::cdev_memory_release,
      .context = this,
  };
  binding.copy_resolver = &metaflux::transport::cdev::CdevObjectTableResolver::callback;
  binding.copy_context = &cdev_resolver_;
  binding.launch_resolver = &Session::cdev_launch_resolve;
  binding.launch_context = this;
  binding.lease_acquire = &Session::cdev_worker_lease_acquire;
  binding.lease_release = &Session::cdev_worker_lease_release;
  binding.lease_context = this;
  binding.rebind = &Session::cdev_worker_rebind;
  binding.rebind_context = this;
  binding.retire = &Session::cdev_worker_retire;
  binding.retire_context = this;
  binding.generation = cdev_worker_session_.lease().generation;
  try {
    cdev_worker_ = std::make_unique<metaflux::transport::cdev::CdevWorker>(
        cdev_worker_session_.queue_view(), binding);
  } catch (const std::bad_alloc&) {
    release_cdev_payload_memory();
    cdev_worker_session_.close();
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  if (!cdev_worker_->backend_bound()) {
    cdev_worker_.reset();
    release_cdev_payload_memory();
    cdev_worker_session_.close();
    return MF_SHARED_NOT_SUPPORTED;
  }
  if (!registry_authority_->attach_cdev_worker(*cdev_worker_)) {
    cdev_worker_.reset();
    release_cdev_payload_memory();
    cdev_worker_session_.close();
    return MF_SHARED_WOULD_BLOCK;
  }
  cdev_lifecycle_attached_ = true;
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 Session::report_cdev_loss() noexcept {
  return registry_authority_->report_cdev_loss();
}

void Session::release_cdev_payload_memory() noexcept {
  const mf_backend_memory_v1 handle = cdev_payload_backend_memory_;
  cdev_payload_backend_memory_ = 0U;
  if (handle == 0U) {
    return;
  }
  const auto found = cdev_memories_.find(handle);
  if (found != cdev_memories_.end()) {
    found->second.retired = true;
  }
  cdev_memory_release(this, handle);
}

mf_shared_status_v1 Session::ensure_cdev_object_memory(
    Object& object, metaflux::transport::cdev::CdevBackendMemoryReference* out) noexcept {
  if (out == nullptr || object.data() == nullptr || object.byte_size() == 0U ||
      cdev_backend_api_ == nullptr || cdev_backend_instance_ == 0U ||
      cdev_backend_context_ == 0U) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  if (object.cdev_backend_memory == 0U) {
    std::uint32_t registration_flags =
        MF_UAPI_MEMORY_REGISTER_FLAG_READ_V0 | MF_UAPI_MEMORY_REGISTER_FLAG_WRITE_V0;
    if (object.kind == ObjectKind::kHostMemory) {
      registration_flags = 0U;
      if ((object.access_flags & MF_CLIENT_CONTROL_FLAG_READ) != 0U) {
        registration_flags |= MF_UAPI_MEMORY_REGISTER_FLAG_READ_V0;
      }
      if ((object.access_flags & MF_CLIENT_CONTROL_FLAG_WRITE) != 0U) {
        registration_flags |= MF_UAPI_MEMORY_REGISTER_FLAG_WRITE_V0;
      }
    }
    metaflux::transport::cdev::CdevRegisteredMemory registered{};
    const mf_shared_status_v1 register_status = cdev_worker_session_.register_memory(
        const_cast<std::uint8_t*>(object.data()), object.byte_size(), registration_flags,
        registered);
    if (register_status != MF_SHARED_SUCCESS) {
      return register_status;
    }
    mf_backend_memory_v1 handle = 0U;
    const mf_backend_status_v1 status = mf_cpu_backend_import_host_memory_v1(
        cdev_backend_instance_, cdev_backend_context_, const_cast<std::uint8_t*>(object.data()),
        object.byte_size(), &handle);
    if (status != MF_BACKEND_SUCCESS) {
      cdev_worker_session_.close_registered_memory(registered);
      return cdev_backend_status(status);
    }
    if (handle == 0U) {
      cdev_worker_session_.close_registered_memory(registered);
      return MF_SHARED_SYSTEM_ERROR;
    }
    try {
      const auto [entry, inserted] = cdev_memories_.try_emplace(
          handle, CdevMemoryEntry{.persistent = true,
                                  .retired = false,
                                  .active_references = 0U,
                                  .registered = registered});
      if (!inserted || !entry->second.persistent) {
        if (cdev_backend_api_->free_memory != nullptr) {
          cdev_backend_api_->free_memory(cdev_backend_instance_, handle);
        }
        cdev_worker_session_.close_registered_memory(registered);
        return MF_SHARED_SYSTEM_ERROR;
      }
      object.cdev_backend_memory = handle;
    } catch (const std::bad_alloc&) {
      if (cdev_backend_api_->free_memory != nullptr) {
        cdev_backend_api_->free_memory(cdev_backend_instance_, handle);
      }
      cdev_worker_session_.close_registered_memory(registered);
      return MF_SHARED_RESOURCE_EXHAUSTED;
    }
  }
  if (cdev_memories_.find(object.cdev_backend_memory) == cdev_memories_.end()) {
    object.cdev_backend_memory = 0U;
    return MF_SHARED_STALE_HANDLE;
  }
  *out = {
      .handle = object.cdev_backend_memory,
      .retain = &Session::cdev_memory_retain,
      .release = &Session::cdev_memory_release,
      .context = this,
  };
  return MF_SHARED_SUCCESS;
}

void Session::retire_cdev_object_memory(Object& object) noexcept {
  const mf_backend_memory_v1 handle = object.cdev_backend_memory;
  object.cdev_backend_memory = 0U;
  if (handle == 0U) {
    return;
  }
  const auto found = cdev_memories_.find(handle);
  if (found == cdev_memories_.end()) {
    return;
  }
  found->second.retired = true;
  if (found->second.active_references != 0U) {
    return;
  }
  cdev_memory_release(this, handle);
}

void Session::retire_cdev_module(Object& object) noexcept {
  const mf_backend_module_v1 module = object.cdev_backend_module;
  object.cdev_backend_module = 0U;
  if (module == 0U || cdev_backend_api_ == nullptr || cdev_backend_instance_ == 0U ||
      cdev_backend_api_->unload_module == nullptr) {
    return;
  }
  cdev_backend_api_->unload_module(cdev_backend_instance_, module);
}

void Session::release_all_cdev_memories() noexcept {
  if (cdev_backend_api_ != nullptr && cdev_backend_api_->free_memory != nullptr) {
    for (auto& [handle, entry] : cdev_memories_) {
      cdev_backend_api_->free_memory(cdev_backend_instance_, handle);
      cdev_worker_session_.close_registered_memory(entry.registered);
    }
  } else {
    for (auto& [handle, entry] : cdev_memories_) {
      (void)handle;
      cdev_worker_session_.close_registered_memory(entry.registered);
    }
  }
  cdev_memories_.clear();
}

void Session::destroy_cdev_backend() noexcept {
  if (cdev_backend_api_ == nullptr) {
    return;
  }
  release_all_cdev_memories();
  if (cdev_backend_queue_ != 0U && cdev_backend_api_->destroy_queue != nullptr) {
    cdev_backend_api_->destroy_queue(cdev_backend_instance_, cdev_backend_queue_);
  }
  if (cdev_backend_context_ != 0U && cdev_backend_api_->destroy_context != nullptr) {
    cdev_backend_api_->destroy_context(cdev_backend_instance_, cdev_backend_context_);
  }
  if (cdev_backend_instance_ != 0U && cdev_backend_api_->destroy_instance != nullptr) {
    cdev_backend_api_->destroy_instance(cdev_backend_instance_);
  }
  cdev_backend_queue_ = 0U;
  cdev_backend_context_ = 0U;
  cdev_backend_instance_ = 0U;
  cdev_backend_api_ = nullptr;
}

mf_shared_status_v1 CdevDataPlaneWorker::pump_once() noexcept {
  const auto result = session_.cdev_worker_ == nullptr
                          ? metaflux::transport::cdev::WorkerResult::Idle
                          : session_.cdev_worker_->consume_once();
  switch (result) {
  case metaflux::transport::cdev::WorkerResult::Completed:
    return MF_SHARED_SUCCESS;
  case metaflux::transport::cdev::WorkerResult::Idle:
  case metaflux::transport::cdev::WorkerResult::Backpressure:
    return MF_SHARED_WOULD_BLOCK;
  case metaflux::transport::cdev::WorkerResult::Malformed:
    (void)session_.report_cdev_loss();
    return MF_SHARED_DEVICE_LOST;
  }
  return MF_SHARED_SYSTEM_ERROR;
}

} // namespace metaflux::service::detail

#endif
