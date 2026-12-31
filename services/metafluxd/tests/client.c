#define _GNU_SOURCE

#include "metaflux/runtime/client/fastpath.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef struct object_ref {
  uint64_t id;
  uint64_t generation;
} object_ref;

typedef struct add_argument_block {
  mf_argument_block_header_v1 header;
  mf_argument_entry_v1 entries[4];
} add_argument_block;

typedef struct cdist_3d_argument_block {
  mf_argument_block_header_v1 header;
  mf_argument_entry_v1 entries[9];
} cdist_3d_argument_block;

typedef struct copy_argument_block {
  mf_argument_block_header_v1 header;
  mf_argument_entry_v1 entries[4];
} copy_argument_block;

#define MF_TEST_COPY_ARGUMENT_SIZE                                                                 \
  (sizeof(mf_argument_block_header_v1) +                                                           \
   ((size_t)MF_COPY_REGION_ARGUMENT_ENTRY_COUNT_V1 * sizeof(mf_argument_entry_v1)))

static void initialize_copy_argument_block(copy_argument_block* arguments, object_ref destination,
                                           uint64_t destination_offset, object_ref source,
                                           uint64_t source_offset, uint64_t byte_count) {
  (void)memset(arguments, 0, sizeof(*arguments));
  arguments->header.magic = MF_SHARED_ARGUMENT_BLOCK_MAGIC;
  arguments->header.abi_version = MF_SHARED_DEVICE_ABI_VERSION_1;
  arguments->header.header_size = (uint32_t)sizeof(arguments->header);
  arguments->header.entry_size = (uint32_t)sizeof(arguments->entries[0]);
  arguments->header.entry_count = MF_COPY_REGION_ARGUMENT_ENTRY_COUNT_V1;
  arguments->header.flags = MF_ARGUMENT_BLOCK_FLAG_COPY_REGION_V1;
  arguments->header.total_size = MF_TEST_COPY_ARGUMENT_SIZE;
  arguments->entries[MF_COPY_REGION_DESTINATION_INDEX_V1].kind = MF_ARGUMENT_KIND_BUFFER;
  arguments->entries[MF_COPY_REGION_DESTINATION_INDEX_V1].flags = MF_ARGUMENT_BUFFER_WRITE;
  arguments->entries[MF_COPY_REGION_DESTINATION_INDEX_V1].object_id = destination.id;
  arguments->entries[MF_COPY_REGION_DESTINATION_INDEX_V1].object_generation =
      destination.generation;
  arguments->entries[MF_COPY_REGION_DESTINATION_INDEX_V1].value = destination_offset;
  arguments->entries[MF_COPY_REGION_SOURCE_INDEX_V1].kind = MF_ARGUMENT_KIND_BUFFER;
  arguments->entries[MF_COPY_REGION_SOURCE_INDEX_V1].flags = MF_ARGUMENT_BUFFER_READ;
  arguments->entries[MF_COPY_REGION_SOURCE_INDEX_V1].object_id = source.id;
  arguments->entries[MF_COPY_REGION_SOURCE_INDEX_V1].object_generation = source.generation;
  arguments->entries[MF_COPY_REGION_SOURCE_INDEX_V1].value = source_offset;
  arguments->entries[MF_COPY_REGION_BYTE_COUNT_INDEX_V1].kind = MF_ARGUMENT_KIND_U64;
  arguments->entries[MF_COPY_REGION_BYTE_COUNT_INDEX_V1].value = byte_count;
}

static const char add_ptx[] = ".version 9.0\n"
                              ".target sm_70\n"
                              ".address_size 64\n"
                              ".visible .entry add_u32(\n"
                              "  .param .u64 destination,\n"
                              "  .param .u64 left,\n"
                              "  .param .u64 right,\n"
                              "  .param .u32 count\n"
                              ")\n"
                              "{\n"
                              "  .reg .pred %p;\n"
                              "  .reg .b32 %r<10>;\n"
                              "  .reg .b64 %rd<10>;\n"
                              "  ld.param.u64 %rd0, [destination];\n"
                              "  ld.param.u64 %rd1, [left];\n"
                              "  ld.param.u64 %rd2, [right];\n"
                              "  ld.param.u32 %r0, [count];\n"
                              "  mov.u32 %r1, %tid.x;\n"
                              "  mov.u32 %r2, %ctaid.x;\n"
                              "  mov.u32 %r3, %ntid.x;\n"
                              "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
                              "  setp.ge.u32 %p, %r4, %r0;\n"
                              "  @%p bra done;\n"
                              "  mul.wide.u32 %rd3, %r4, 4;\n"
                              "  add.u64 %rd4, %rd0, %rd3;\n"
                              "  add.u64 %rd5, %rd1, %rd3;\n"
                              "  add.u64 %rd6, %rd2, %rd3;\n"
                              "  ld.global.u32 %r5, [%rd5];\n"
                              "  ld.global.u32 %r6, [%rd6];\n"
                              "  add.u32 %r7, %r5, %r6;\n"
                              "  st.global.u32 [%rd4], %r7;\n"
                              "done:\n"
                              "  ret;\n"
                              "}\n";

static const char mul_f32_ptx[] = ".version 9.0\n"
                                  ".target sm_70\n"
                                  ".address_size 64\n"
                                  ".visible .entry mul_f32(\n"
                                  "  .param .u64 destination,\n"
                                  "  .param .u64 left,\n"
                                  "  .param .u64 right,\n"
                                  "  .param .u32 count\n"
                                  ")\n"
                                  "{\n"
                                  "  .reg .pred %p;\n"
                                  "  .reg .b32 %r<10>;\n"
                                  "  .reg .f32 %f<10>;\n"
                                  "  .reg .b64 %rd<10>;\n"
                                  "  ld.param.u64 %rd0, [destination];\n"
                                  "  ld.param.u64 %rd1, [left];\n"
                                  "  ld.param.u64 %rd2, [right];\n"
                                  "  ld.param.u32 %r0, [count];\n"
                                  "  mov.u32 %r1, %tid.x;\n"
                                  "  mov.u32 %r2, %ctaid.x;\n"
                                  "  mov.u32 %r3, %ntid.x;\n"
                                  "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
                                  "  setp.ge.u32 %p, %r4, %r0;\n"
                                  "  @%p bra done;\n"
                                  "  mul.wide.u32 %rd3, %r4, 4;\n"
                                  "  add.u64 %rd4, %rd0, %rd3;\n"
                                  "  add.u64 %rd5, %rd1, %rd3;\n"
                                  "  add.u64 %rd6, %rd2, %rd3;\n"
                                  "  ld.global.f32 %f1, [%rd5];\n"
                                  "  ld.global.f32 %f2, [%rd6];\n"
                                  "  mul.rn.f32 %f3, %f1, %f2;\n"
                                  "  st.global.f32 [%rd4], %f3;\n"
                                  "done:\n"
                                  "  ret;\n"
                                  "}\n";

static const char div_f32_ptx[] = ".version 9.0\n"
                                  ".target sm_70\n"
                                  ".address_size 64\n"
                                  ".visible .entry div_f32(\n"
                                  "  .param .u64 destination,\n"
                                  "  .param .u64 left,\n"
                                  "  .param .u64 right,\n"
                                  "  .param .u32 count\n"
                                  ")\n"
                                  "{\n"
                                  "  .reg .pred %p;\n"
                                  "  .reg .b32 %r<10>;\n"
                                  "  .reg .f32 %f<10>;\n"
                                  "  .reg .b64 %rd<10>;\n"
                                  "  ld.param.u64 %rd0, [destination];\n"
                                  "  ld.param.u64 %rd1, [left];\n"
                                  "  ld.param.u64 %rd2, [right];\n"
                                  "  ld.param.u32 %r0, [count];\n"
                                  "  mov.u32 %r1, %tid.x;\n"
                                  "  mov.u32 %r2, %ctaid.x;\n"
                                  "  mov.u32 %r3, %ntid.x;\n"
                                  "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
                                  "  setp.ge.u32 %p, %r4, %r0;\n"
                                  "  @%p bra done;\n"
                                  "  mul.wide.u32 %rd3, %r4, 4;\n"
                                  "  add.u64 %rd4, %rd0, %rd3;\n"
                                  "  add.u64 %rd5, %rd1, %rd3;\n"
                                  "  add.u64 %rd6, %rd2, %rd3;\n"
                                  "  ld.global.f32 %f1, [%rd5];\n"
                                  "  ld.global.f32 %f2, [%rd6];\n"
                                  "  div.rn.f32 %f3, %f1, %f2;\n"
                                  "  st.global.f32 [%rd4], %f3;\n"
                                  "done:\n"
                                  "  ret;\n"
                                  "}\n";

static void short_pause(void) {
  const struct timespec duration = {.tv_sec = 0, .tv_nsec = 10000000};
  (void)nanosleep(&duration, (struct timespec*)0);
}

static int wait_for_child(pid_t child) {
  uint32_t attempt = 0;
  for (attempt = 0; attempt < UINT32_C(500); ++attempt) {
    int status = 0;
    const pid_t result = waitpid(child, &status, WNOHANG);
    if (result == child) {
      return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    if (result < 0) {
      return 0;
    }
    short_pause();
  }
  (void)kill(child, SIGKILL);
  (void)waitpid(child, (int*)0, 0);
  return 0;
}

static int connect_with_retry(const char* path, mf_client_session_v1* session) {
  uint32_t attempt = 0;
  for (attempt = 0; attempt < UINT32_C(500); ++attempt) {
    if (mf_client_session_connect_v1(path, session) == MF_SHARED_SUCCESS) {
      return 1;
    }
    short_pause();
  }
  return 0;
}

static int connect_default_with_retry(const char* path, mf_client_session_v1* session) {
  const uint64_t required_capabilities =
      MF_CLIENT_CAP_SHARED_DEVICE_V1 | MF_CLIENT_CAP_MEMFD_RING_V1 |
      MF_CLIENT_CAP_FUTEX_DOORBELL_V1 | MF_CLIENT_CAP_LIVE_CONTEXT_ACCOUNTING_V1 |
      MF_CLIENT_CAP_KERNEL_REQUEST_V1;
  const uint64_t optional_capabilities = MF_CLIENT_CAP_TIMELINE_V1 | MF_CLIENT_CAP_TELEMETRY_V1 |
                                         MF_CLIENT_CAP_COPY_REGION_V1 |
                                         MF_CLIENT_CAP_DIRECT_HOST_COPY_V1;
  uint32_t attempt = 0;
  int connected = 0;
  if (setenv("METAFLUX_SOCKET", path, 1) != 0) {
    return 0;
  }
  for (attempt = 0; attempt < UINT32_C(500); ++attempt) {
    if (mf_client_session_connect_default_capabilities_v1(
            required_capabilities, optional_capabilities, session) == MF_SHARED_SUCCESS) {
      connected = 1;
      break;
    }
    short_pause();
  }
  (void)unsetenv("METAFLUX_SOCKET");
  return connected;
}

static void close_descriptors(int32_t* descriptors, uint32_t count) {
  uint32_t index = 0;
  for (index = 0; index < count; ++index) {
    if (descriptors[index] >= 0) {
      (void)close(descriptors[index]);
      descriptors[index] = -1;
    }
  }
}

static int receive_negotiation(int socket_fd, mf_client_negotiation_response_v1* response) {
  union {
    struct cmsghdr alignment;
    uint8_t bytes[CMSG_SPACE(sizeof(int32_t) * 3U)];
  } ancillary;
  struct iovec vector = {.iov_base = response->bytes, .iov_len = sizeof(response->bytes)};
  struct msghdr message;
  struct cmsghdr* control = (struct cmsghdr*)0;
  int32_t descriptors[3] = {-1, -1, -1};
  uint32_t descriptor_count = 0;
  ssize_t received = 0;
  (void)memset(&message, 0, sizeof(message));
  (void)memset(&ancillary, 0, sizeof(ancillary));
  message.msg_iov = &vector;
  message.msg_iovlen = 1;
  message.msg_control = ancillary.bytes;
  message.msg_controllen = sizeof(ancillary.bytes);
  do {
    received = recvmsg(socket_fd, &message, MSG_CMSG_CLOEXEC | MSG_TRUNC);
  } while (received < 0 && errno == EINTR);
  if (received != (ssize_t)sizeof(response->bytes) ||
      (message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) != 0) {
    return 0;
  }
  for (control = CMSG_FIRSTHDR(&message); control != (struct cmsghdr*)0;
       control = CMSG_NXTHDR(&message, control)) {
    size_t payload_size = 0;
    uint32_t current_count = 0;
    if (control->cmsg_level != SOL_SOCKET || control->cmsg_type != SCM_RIGHTS ||
        control->cmsg_len < CMSG_LEN(0)) {
      close_descriptors(descriptors, descriptor_count);
      return 0;
    }
    payload_size = control->cmsg_len - CMSG_LEN(0);
    if (payload_size % sizeof(int32_t) != 0U ||
        payload_size / sizeof(int32_t) > 3U - descriptor_count) {
      close_descriptors(descriptors, descriptor_count);
      return 0;
    }
    current_count = (uint32_t)(payload_size / sizeof(int32_t));
    (void)memcpy(descriptors + descriptor_count, CMSG_DATA(control), payload_size);
    descriptor_count += current_count;
  }
  close_descriptors(descriptors, descriptor_count);
  return descriptor_count == UINT32_C(3);
}

static int connect_without_copy_region(const char* path, mf_client_session_v1* session) {
  const uint64_t required = MF_CLIENT_CAP_SHARED_DEVICE_V1 | MF_CLIENT_CAP_MEMFD_RING_V1 |
                            MF_CLIENT_CAP_FUTEX_DOORBELL_V1 |
                            MF_CLIENT_CAP_LIVE_CONTEXT_ACCOUNTING_V1;
  const uint64_t optional = MF_CLIENT_CAP_TIMELINE_V1 | MF_CLIENT_CAP_TELEMETRY_V1;
  mf_client_negotiation_request_v1 request;
  mf_client_negotiation_response_v1 response;
  struct sockaddr_un address;
  const size_t path_length = strlen(path);
  const socklen_t address_length =
      (socklen_t)(offsetof(struct sockaddr_un, sun_path) + path_length + (size_t)1);
  uint32_t attempt = 0;
  (void)memset(session, 0, sizeof(*session));
  session->socket_fd = -1;
  session->registry.owned_fd = -1;
  session->submission.owned_fd = -1;
  session->completion.owned_fd = -1;
  if (path_length == (size_t)0 || path_length >= sizeof(address.sun_path)) {
    return 0;
  }
  (void)memset(&address, 0, sizeof(address));
  address.sun_family = AF_UNIX;
  (void)memcpy(address.sun_path, path, path_length + (size_t)1);
  for (attempt = 0; attempt < UINT32_C(500); ++attempt) {
    session->socket_fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (session->socket_fd >= 0 &&
        connect(session->socket_fd, (const struct sockaddr*)&address, address_length) == 0) {
      break;
    }
    mf_client_session_close_v1(session);
    short_pause();
  }
  if (session->socket_fd < 0) {
    return 0;
  }
  mf_client_negotiation_request_init_v1(&request, UINT16_C(1), UINT16_C(1), required, optional,
                                        MF_CLIENT_FLAG_JOIN_EXISTING_VIEW_V1);
  if (send(session->socket_fd, request.bytes, sizeof(request.bytes), MSG_NOSIGNAL) !=
          (ssize_t)sizeof(request.bytes) ||
      !receive_negotiation(session->socket_fd, &response) ||
      mf_client_negotiation_response_validate_v1(&response) != MF_CLIENT_NEGOTIATION_OK ||
      mf_client_load_le32_v1(response.bytes + 12) != MF_CLIENT_NEGOTIATION_OK ||
      (mf_client_load_le64_v1(response.bytes + 24) & required) != required ||
      (mf_client_load_le64_v1(response.bytes + 24) & MF_CLIENT_CAP_COPY_REGION_V1) != UINT64_C(0)) {
    mf_client_session_close_v1(session);
    return 0;
  }
  session->negotiated_version = mf_client_load_le32_v1(response.bytes + 16);
  session->negotiated_capabilities = mf_client_load_le64_v1(response.bytes + 24);
  session->registry_view_id.daemon_incarnation = mf_client_load_le64_v1(response.bytes + 40);
  session->registry_view_id.view_serial = mf_client_load_le64_v1(response.bytes + 48);
  session->next_control_request_id = UINT64_C(1);
  return 1;
}

static int control_object(mf_client_session_v1* session, uint16_t opcode, uint16_t flags,
                          uint64_t object_id, uint64_t argument, int32_t payload_fd,
                          uint32_t expected_status, object_ref* out_object,
                          int32_t* out_received_fd) {
  mf_client_control_response_v1 response;
  int32_t received_fd = -1;
  if (mf_client_session_control_v1(session, opcode, flags, object_id, argument, payload_fd,
                                   &response, &received_fd) != MF_SHARED_SUCCESS ||
      mf_client_load_le32_v1(response.bytes + 12) != expected_status) {
    if (received_fd >= 0) {
      (void)close(received_fd);
    }
    return 0;
  }
  if (out_object != (object_ref*)0) {
    out_object->id = mf_client_load_le64_v1(response.bytes + 48);
    out_object->generation = mf_client_load_le64_v1(response.bytes + 56);
  }
  if (out_received_fd != (int32_t*)0) {
    *out_received_fd = received_fd;
  } else if (received_fd >= 0) {
    (void)close(received_fd);
  }
  return expected_status != MF_CLIENT_CONTROL_OK ||
         (mf_client_load_le64_v1(response.bytes + 48) != UINT64_C(0) &&
          mf_client_load_le64_v1(response.bytes + 56) != UINT64_C(0));
}

static int copy_region_register_requires_capability(const char* socket_path) {
  mf_client_session_v1 session;
  mf_client_payload_v1 payload = {.owned_fd = -1};
  mf_client_payload_v1 kernel_payload = {.owned_fd = -1};
  object_ref returned = {UINT64_MAX, UINT64_MAX};
  const object_ref destination = {UINT64_C(1), UINT64_C(1)};
  const object_ref source = {UINT64_C(2), UINT64_C(1)};
  _Alignas(64) copy_argument_block arguments;
  uint8_t kernel_request_bytes[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + UINT32_C(1)];
  mf_client_kernel_request_v1* kernel_request = (mf_client_kernel_request_v1*)kernel_request_bytes;
  int connected = 0;
  int result = 0;
  initialize_copy_argument_block(&arguments, destination, UINT64_C(1), source, UINT64_C(0),
                                 UINT64_C(1));
  if (!connect_without_copy_region(socket_path, &session)) {
    result = 1;
    goto cleanup;
  }
  connected = 1;
  if (mf_client_copy_region_argument_block_validate_v1(
          (const uint8_t*)&arguments, MF_TEST_COPY_ARGUMENT_SIZE) != MF_SHARED_SUCCESS ||
      mf_client_payload_create_v1((const uint8_t*)&arguments, MF_TEST_COPY_ARGUMENT_SIZE, 0U,
                                  &payload) != MF_SHARED_SUCCESS ||
      !control_object(&session, MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1,
                      MF_TEST_COPY_ARGUMENT_SIZE, payload.owned_fd, MF_CLIENT_CONTROL_UNSUPPORTED,
                      &returned, (int32_t*)0) ||
      returned.id != UINT64_C(0) || returned.generation != UINT64_C(0)) {
    result = 2;
  }
  mf_client_kernel_request_init_v1(kernel_request, MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                   MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_I32_V1,
                                   MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                   sizeof(kernel_request_bytes));
  kernel_request_bytes[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1] = UINT8_C(0x7f);
  if (result == 0 &&
      (mf_client_payload_create_v1(kernel_request_bytes, sizeof(kernel_request_bytes), 0U,
                                   &kernel_payload) != MF_SHARED_SUCCESS ||
       !control_object(&session, MF_CLIENT_CONTROL_KERNEL_REQUEST_REGISTER_V1,
                       MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1,
                       sizeof(kernel_request_bytes), kernel_payload.owned_fd,
                       MF_CLIENT_CONTROL_UNSUPPORTED, &returned, (int32_t*)0) ||
       returned.id != UINT64_C(0) || returned.generation != UINT64_C(0))) {
    result = 3;
  }

cleanup:
  mf_client_payload_close_v1(&kernel_payload);
  mf_client_payload_close_v1(&payload);
  if (connected) {
    mf_client_session_close_v1(&session);
  }
  return result == 0;
}

static int wait_completion(mf_client_session_v1* session, uint64_t request_id,
                           mf_shared_status_v1 expected_status,
                           mf_client_completion_v1* out_completion) {
  uint32_t attempt = 0;
  for (attempt = 0; attempt < UINT32_C(500); ++attempt) {
    const mf_shared_status_v1 status =
        mf_client_try_consume_completion_v1(&session->completion, out_completion);
    if (status == MF_SHARED_SUCCESS) {
      return out_completion->request_id == request_id && out_completion->status == expected_status;
    }
    if (status != MF_SHARED_WOULD_BLOCK) {
      return 0;
    }
    (void)mf_client_ring_wait_readable_v1(&session->completion, UINT64_C(10000000));
  }
  return 0;
}

static int submit_direct_copy(mf_client_session_v1* session, uint64_t request_id, uint32_t flags,
                              object_ref device_memory, uint64_t host_address,
                              uint64_t device_offset, uint64_t byte_count,
                              mf_shared_status_v1 expected_status) {
  mf_ring_descriptor_v1 command;
  mf_client_completion_v1 completion;
  (void)memset(&command, 0, sizeof(command));
  command.opcode = MF_RING_OPCODE_COPY;
  command.flags = flags;
  command.request_id = request_id;
  command.target_id = device_memory.id;
  command.arguments[0] = device_memory.generation;
  command.arguments[1] = host_address;
  command.arguments[2] = device_offset;
  command.arguments[3] = byte_count;
  return mf_client_ring_try_submit_v1(&session->submission, &command) == MF_SHARED_SUCCESS &&
         wait_completion(session, request_id, expected_status, &completion);
}

static int run_direct_host_copy(mf_client_session_v1* session, uint64_t* next_request_id) {
  uint8_t source[64];
  uint8_t destination[64];
  object_ref device_memory = {0, 0};
  object_ref ignored = {0, 0};
  char foreign_memory_path[64];
  int child_release_pipe[2] = {-1, -1};
  int null_fd = -1;
  int readonly_memory_fd = -1;
  int foreign_memory_fd = -1;
  int memory_fd = -1;
  int duplicate_memory_fd = -1;
  pid_t foreign_memory_child = -1;
  uint64_t request_id = *next_request_id;
  uint32_t index = 0;
  int result = 0;

  for (index = 0; index < (uint32_t)sizeof(source); ++index) {
    source[index] = (uint8_t)(index * UINT32_C(3) + UINT32_C(1));
  }
  (void)memset(destination, 0, sizeof(destination));
  if ((session->negotiated_capabilities & MF_CLIENT_CAP_DIRECT_HOST_COPY_V1) == UINT64_C(0) ||
      !control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1, 0U,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, sizeof(source), -1, MF_CLIENT_CONTROL_OK,
                      &device_memory, (int32_t*)0)) {
    result = 1;
    goto cleanup;
  }
  if (!submit_direct_copy(session, request_id++, MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1,
                          device_memory, (uint64_t)(uintptr_t)source, UINT64_C(0), UINT64_C(8),
                          MF_SHARED_INVALID_ARGUMENT)) {
    result = 2;
    goto cleanup;
  }

  if (pipe2(child_release_pipe, O_CLOEXEC) != 0) {
    result = 3;
    goto cleanup;
  }
  foreign_memory_child = fork();
  if (foreign_memory_child == 0) {
    char release = '\0';
    ssize_t received = -1;
    (void)close(child_release_pipe[1]);
    do {
      received = read(child_release_pipe[0], &release, sizeof(release));
    } while (received < 0 && errno == EINTR);
    (void)close(child_release_pipe[0]);
    _exit(received == (ssize_t)sizeof(release) ? 0 : 1);
  }
  (void)close(child_release_pipe[0]);
  child_release_pipe[0] = -1;
  if (foreign_memory_child < 0 || snprintf(foreign_memory_path, sizeof(foreign_memory_path),
                                           "/proc/%ld/mem", (long)foreign_memory_child) <= 0) {
    result = 3;
    goto cleanup;
  }
  foreign_memory_fd = open(foreign_memory_path, O_RDWR | O_CLOEXEC);
  null_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
  readonly_memory_fd = open("/proc/self/mem", O_RDONLY | O_CLOEXEC);
  if (foreign_memory_fd < 0 || null_fd < 0 || readonly_memory_fd < 0 ||
      !control_object(session, MF_CLIENT_CONTROL_HOST_ADDRESS_SPACE_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ |
                          MF_CLIENT_CONTROL_FLAG_WRITE,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, UINT64_C(0), foreign_memory_fd,
                      MF_CLIENT_CONTROL_INVALID_ARGUMENT, &ignored, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_HOST_ADDRESS_SPACE_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ |
                          MF_CLIENT_CONTROL_FLAG_WRITE,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, UINT64_C(0), null_fd,
                      MF_CLIENT_CONTROL_INVALID_ARGUMENT, &ignored, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_HOST_ADDRESS_SPACE_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ |
                          MF_CLIENT_CONTROL_FLAG_WRITE,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, UINT64_C(0), readonly_memory_fd,
                      MF_CLIENT_CONTROL_INVALID_ARGUMENT, &ignored, (int32_t*)0)) {
    result = 3;
    goto cleanup;
  }
  (void)close(foreign_memory_fd);
  foreign_memory_fd = -1;
  (void)close(null_fd);
  null_fd = -1;
  (void)close(readonly_memory_fd);
  readonly_memory_fd = -1;
  {
    const char release = 'x';
    if (write(child_release_pipe[1], &release, sizeof(release)) != (ssize_t)sizeof(release)) {
      result = 3;
      goto cleanup;
    }
  }
  (void)close(child_release_pipe[1]);
  child_release_pipe[1] = -1;
  if (!wait_for_child(foreign_memory_child)) {
    result = 3;
    goto cleanup;
  }
  foreign_memory_child = -1;

  memory_fd = open("/proc/self/mem", O_RDWR | O_CLOEXEC);
  if (memory_fd < 0 ||
      !control_object(session, MF_CLIENT_CONTROL_HOST_ADDRESS_SPACE_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ |
                          MF_CLIENT_CONTROL_FLAG_WRITE,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, UINT64_C(0), memory_fd, MF_CLIENT_CONTROL_OK,
                      &ignored, (int32_t*)0)) {
    result = 4;
    goto cleanup;
  }
  (void)close(memory_fd);
  memory_fd = -1;

  duplicate_memory_fd = open("/proc/self/mem", O_RDWR | O_CLOEXEC);
  if (duplicate_memory_fd < 0 ||
      !control_object(session, MF_CLIENT_CONTROL_HOST_ADDRESS_SPACE_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ |
                          MF_CLIENT_CONTROL_FLAG_WRITE,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, UINT64_C(0), duplicate_memory_fd,
                      MF_CLIENT_CONTROL_INVALID_ARGUMENT, &ignored, (int32_t*)0)) {
    result = 5;
    goto cleanup;
  }
  (void)close(duplicate_memory_fd);
  duplicate_memory_fd = -1;

  if (!submit_direct_copy(session, request_id++, MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1,
                          device_memory, (uint64_t)(uintptr_t)(source + 5), UINT64_C(7),
                          UINT64_C(16), MF_SHARED_SUCCESS) ||
      !submit_direct_copy(session, request_id++, MF_RING_COPY_FLAG_DIRECT_HOST_DESTINATION_V1,
                          device_memory, (uint64_t)(uintptr_t)(destination + 9), UINT64_C(7),
                          UINT64_C(16), MF_SHARED_SUCCESS) ||
      memcmp(destination + 9, source + 5, (size_t)16) != 0) {
    result = 6;
    goto cleanup;
  }
  for (index = 0; index < (uint32_t)sizeof(destination); ++index) {
    if ((index < UINT32_C(9) || index >= UINT32_C(25)) && destination[index] != UINT8_C(0)) {
      result = 7;
      goto cleanup;
    }
  }
  if (!submit_direct_copy(session, request_id++, MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1,
                          device_memory, (uint64_t)(uintptr_t)source, UINT64_C(60), UINT64_C(8),
                          MF_SHARED_INVALID_ARGUMENT) ||
      !submit_direct_copy(session, request_id++, MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1,
                          device_memory, UINT64_MAX - UINT64_C(3), UINT64_C(0), UINT64_C(8),
                          MF_SHARED_INVALID_ARGUMENT) ||
      !submit_direct_copy(session, request_id++,
                          MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1 |
                              MF_RING_COPY_FLAG_DIRECT_HOST_DESTINATION_V1,
                          device_memory, (uint64_t)(uintptr_t)source, UINT64_C(0), UINT64_C(8),
                          MF_SHARED_MALFORMED)) {
    result = 8;
    goto cleanup;
  }
  if (!control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1, 0U, device_memory.id,
                      device_memory.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0)) {
    result = 9;
    goto cleanup;
  }
  device_memory.id = 0U;
  device_memory.generation = 0U;

cleanup:
  if (foreign_memory_fd >= 0) {
    (void)close(foreign_memory_fd);
  }
  if (child_release_pipe[0] >= 0) {
    (void)close(child_release_pipe[0]);
  }
  if (child_release_pipe[1] >= 0) {
    const char release = 'x';
    if (foreign_memory_child > 0) {
      (void)write(child_release_pipe[1], &release, sizeof(release));
    }
    (void)close(child_release_pipe[1]);
  }
  if (foreign_memory_child > 0) {
    (void)wait_for_child(foreign_memory_child);
  }
  if (duplicate_memory_fd >= 0) {
    (void)close(duplicate_memory_fd);
  }
  if (memory_fd >= 0) {
    (void)close(memory_fd);
  }
  if (readonly_memory_fd >= 0) {
    (void)close(readonly_memory_fd);
  }
  if (null_fd >= 0) {
    (void)close(null_fd);
  }
  if (device_memory.id != 0U) {
    (void)control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1, 0U, device_memory.id,
                         device_memory.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0);
  }
  *next_request_id = request_id;
  return result;
}

static pid_t spawn_standalone(const char* daemon_path, const char* socket_path) {
  const pid_t child = fork();
  if (child == 0) {
    execl(daemon_path, daemon_path, "--socket", socket_path, (char*)0);
    _exit(127);
  }
  return child;
}

static int create_listener(const char* socket_path) {
  const size_t path_length = strlen(socket_path);
  struct sockaddr_un address;
  int listener = -1;
  socklen_t address_size = 0;
  if (path_length == (size_t)0 || path_length >= sizeof(address.sun_path)) {
    return -1;
  }
  listener = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (listener < 0) {
    return -1;
  }
  (void)memset(&address, 0, sizeof(address));
  address.sun_family = AF_UNIX;
  (void)memcpy(address.sun_path, socket_path, path_length + (size_t)1);
  address_size = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + path_length + (size_t)1);
  if (bind(listener, (const struct sockaddr*)&address, address_size) != 0 ||
      listen(listener, 16) != 0) {
    (void)close(listener);
    return -1;
  }
  return listener;
}

static pid_t spawn_activated(const char* daemon_path, int listener) {
  const pid_t child = fork();
  if (child == 0) {
    char pid_text[32];
    int descriptor_flags = 0;
    if (listener != 3 && dup2(listener, 3) != 3) {
      _exit(126);
    }
    if (listener != 3) {
      (void)close(listener);
    }
    descriptor_flags = fcntl(3, F_GETFD);
    if (descriptor_flags < 0 || fcntl(3, F_SETFD, descriptor_flags & ~FD_CLOEXEC) != 0 ||
        snprintf(pid_text, sizeof(pid_text), "%ld", (long)getpid()) <= 0 ||
        setenv("LISTEN_PID", pid_text, 1) != 0 || setenv("LISTEN_FDS", "1", 1) != 0) {
      _exit(126);
    }
    execl(daemon_path, daemon_path, (char*)0);
    _exit(127);
  }
  return child;
}

static int wait_for_terminal_registry(mf_client_registry_v1* registry,
                                      const mf_generation_handle_v1* handle) {
  uint32_t attempt = 0;
  for (attempt = 0; attempt < UINT32_C(500); ++attempt) {
    mf_client_fence_snapshot_v1 fence;
    const mf_shared_status_v1 status =
        mf_client_registry_validate_device_v1(registry, handle, &fence);
    if (status == MF_SHARED_TERMINAL_VIEW) {
      return 1;
    }
    short_pause();
  }
  return 0;
}

static int registry_remains_live(mf_client_registry_v1* registry,
                                 const mf_generation_handle_v1* handle) {
  uint32_t attempt = 0;
  for (attempt = 0; attempt < UINT32_C(500); ++attempt) {
    mf_client_fence_snapshot_v1 fence;
    const mf_shared_status_v1 status =
        mf_client_registry_validate_device_v1(registry, handle, &fence);
    if (status == MF_SHARED_SUCCESS) {
      return 1;
    }
    if (status != MF_SHARED_RETRY) {
      return 0;
    }
    short_pause();
  }
  return 0;
}

static int run_execution_session(mf_client_session_v1* session,
                                 mf_client_registry_v1* stale_registry,
                                 mf_generation_handle_v1* stale_handle) {
  static const uint32_t left_values[9] = {0x11111111U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
  static const uint32_t right_values[9] = {0x22222222U, 8U, 7U, 6U, 5U, 4U, 3U, 2U, 1U};
  static const uint32_t zero_values[9] = {0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
  mf_client_payload_v1 host_left = {.owned_fd = -1};
  mf_client_payload_v1 host_right = {.owned_fd = -1};
  mf_client_payload_v1 host_output = {.owned_fd = -1};
  mf_client_payload_v1 invalid_kernel_request_payload = {.owned_fd = -1};
  mf_client_payload_v1 artifact_payload = {.owned_fd = -1};
  mf_client_payload_v1 argument_payload = {.owned_fd = -1};
  mf_client_payload_v1 invalid_argument_payload = {.owned_fd = -1};
  mf_client_payload_v1 copy_argument_payload = {.owned_fd = -1};
  mf_client_payload_v1 invalid_copy_argument_payload = {.owned_fd = -1};
  object_ref left_host = {0, 0};
  object_ref right_host = {0, 0};
  object_ref output_host = {0, 0};
  object_ref left_device = {0, 0};
  object_ref right_device = {0, 0};
  object_ref output_device = {0, 0};
  object_ref artifact = {0, 0};
  object_ref argument_block = {0, 0};
  object_ref invalid_argument_block = {0, 0};
  object_ref copy_argument = {0, 0};
  object_ref invalid_copy_argument = {0, 0};
  object_ref ignored = {0, 0};
  object_ref module = {0, 0};
  mf_client_completion_v1 completion;
  mf_client_telemetry_snapshot_v1 telemetry;
  add_argument_block arguments;
  _Alignas(64) copy_argument_block copy_arguments;
  _Alignas(64) copy_argument_block invalid_copy_arguments;
  uint8_t kernel_request_bytes[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + sizeof(add_ptx) - 1U];
  mf_client_kernel_request_v1* kernel_request = (mf_client_kernel_request_v1*)kernel_request_bytes;
  uint64_t request_id = UINT64_C(100);
  int32_t resolved_artifact = -1;
  int result = 0;

  if (mf_client_registry_make_handle_v1(&session->registry, 0U, MF_CLIENT_RUNTIME_CONTEXT_ID_V1,
                                        UINT64_C(1), MF_OBJECT_TYPE_CONTEXT,
                                        stale_handle) != MF_SHARED_SUCCESS ||
      mf_client_registry_attach_v1(mf_client_registry_borrow_fd_v1(&session->registry),
                                   session->registry_view_id,
                                   stale_registry) != MF_SHARED_SUCCESS) {
    result = 1;
    goto cleanup;
  }
  result = run_direct_host_copy(session, &request_id);
  if (result != 0) {
    result += 100;
    goto cleanup;
  }
  if (mf_client_payload_create_v1((const uint8_t*)left_values, sizeof(left_values), 0U,
                                  &host_left) != MF_SHARED_SUCCESS ||
      mf_client_payload_create_v1((const uint8_t*)right_values, sizeof(right_values), 0U,
                                  &host_right) != MF_SHARED_SUCCESS ||
      mf_client_payload_create_v1((const uint8_t*)zero_values, sizeof(zero_values),
                                  MF_CLIENT_PAYLOAD_WRITABLE_V1,
                                  &host_output) != MF_SHARED_SUCCESS) {
    result = 2;
    goto cleanup;
  }
  if (!control_object(session, MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, sizeof(left_values), host_left.owned_fd,
                      MF_CLIENT_CONTROL_OK, &left_host, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, sizeof(right_values), host_right.owned_fd,
                      MF_CLIENT_CONTROL_OK, &right_host, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_WRITE,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, sizeof(zero_values), host_output.owned_fd,
                      MF_CLIENT_CONTROL_OK, &output_host, (int32_t*)0)) {
    result = 3;
    goto cleanup;
  }
  if (!control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1, 0U,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, sizeof(left_values) + (size_t)1, -1,
                      MF_CLIENT_CONTROL_OK, &left_device, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1, 0U,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, sizeof(right_values) + (size_t)1, -1,
                      MF_CLIENT_CONTROL_OK, &right_device, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1, 0U,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, sizeof(zero_values) + (size_t)1, -1,
                      MF_CLIENT_CONTROL_OK, &output_device, (int32_t*)0)) {
    result = 4;
    goto cleanup;
  }
  if (mf_client_submit_copy_v1(&session->submission, request_id, left_device.id,
                               left_device.generation, left_host.id, left_host.generation,
                               sizeof(left_values), 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, request_id++, MF_SHARED_SUCCESS, &completion) ||
      mf_client_submit_copy_v1(&session->submission, request_id, right_device.id,
                               right_device.generation, right_host.id, right_host.generation,
                               sizeof(right_values), 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, request_id++, MF_SHARED_SUCCESS, &completion)) {
    result = 5;
    goto cleanup;
  }
  if ((session->negotiated_capabilities & MF_CLIENT_CAP_COPY_REGION_V1) == UINT64_C(0) ||
      (session->negotiated_capabilities & MF_CLIENT_CAP_KERNEL_REQUEST_V1) == UINT64_C(0)) {
    result = 14;
    goto cleanup;
  }
  initialize_copy_argument_block(&copy_arguments, output_device, UINT64_C(33), left_device,
                                 UINT64_C(1), UINT64_C(3));
  initialize_copy_argument_block(&invalid_copy_arguments, output_device, UINT64_C(36), left_device,
                                 UINT64_C(0), UINT64_C(2));
  if (mf_client_copy_region_argument_block_validate_v1(
          (const uint8_t*)&copy_arguments, MF_TEST_COPY_ARGUMENT_SIZE) != MF_SHARED_SUCCESS ||
      mf_client_copy_region_argument_block_validate_v1((const uint8_t*)&invalid_copy_arguments,
                                                       MF_TEST_COPY_ARGUMENT_SIZE) !=
          MF_SHARED_SUCCESS ||
      mf_client_payload_create_v1((const uint8_t*)&copy_arguments, MF_TEST_COPY_ARGUMENT_SIZE, 0U,
                                  &copy_argument_payload) != MF_SHARED_SUCCESS ||
      mf_client_payload_create_v1((const uint8_t*)&invalid_copy_arguments,
                                  MF_TEST_COPY_ARGUMENT_SIZE, 0U,
                                  &invalid_copy_argument_payload) != MF_SHARED_SUCCESS ||
      !control_object(session, MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1,
                      MF_TEST_COPY_ARGUMENT_SIZE, copy_argument_payload.owned_fd,
                      MF_CLIENT_CONTROL_OK, &copy_argument, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1,
                      MF_TEST_COPY_ARGUMENT_SIZE, invalid_copy_argument_payload.owned_fd,
                      MF_CLIENT_CONTROL_OK, &invalid_copy_argument, (int32_t*)0)) {
    result = 15;
    goto cleanup;
  }
  if (mf_client_submit_copy_region_v1(&session->submission, request_id, copy_argument.id,
                                      copy_argument.generation) != MF_SHARED_SUCCESS ||
      !wait_completion(session, request_id++, MF_SHARED_SUCCESS, &completion)) {
    result = 16;
    goto cleanup;
  }
  if (mf_client_submit_copy_v1(&session->submission, request_id, output_host.id,
                               output_host.generation, output_device.id, output_device.generation,
                               sizeof(zero_values), 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, request_id++, MF_SHARED_SUCCESS, &completion) ||
      memcmp((const uint8_t*)host_output.mapping + (size_t)33,
             (const uint8_t*)left_values + (size_t)1, (size_t)3) != 0) {
    result = 17;
    goto cleanup;
  }
  if (mf_client_submit_copy_region_v1(&session->submission, request_id, invalid_copy_argument.id,
                                      invalid_copy_argument.generation) != MF_SHARED_SUCCESS ||
      !wait_completion(session, request_id++, MF_SHARED_INVALID_ARGUMENT, &completion)) {
    result = 18;
    goto cleanup;
  }

  if (mf_client_payload_create_v1((const uint8_t*)add_ptx, sizeof(add_ptx) - (size_t)1, 0U,
                                  &invalid_kernel_request_payload) != MF_SHARED_SUCCESS ||
      !control_object(session, MF_CLIENT_CONTROL_KERNEL_REQUEST_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1,
                      sizeof(add_ptx) - (size_t)1, invalid_kernel_request_payload.owned_fd,
                      MF_CLIENT_CONTROL_INVALID_ARGUMENT, &ignored, (int32_t*)0)) {
    result = 6;
    goto cleanup;
  }
  mf_client_kernel_request_init_v1(kernel_request, MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                   MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_I32_V1,
                                   MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                   sizeof(kernel_request_bytes));
  (void)memcpy(kernel_request_bytes + MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1, add_ptx,
               sizeof(add_ptx) - (size_t)1);
  if (mf_client_kernel_request_validate_v1(kernel_request_bytes, sizeof(kernel_request_bytes)) !=
          MF_CLIENT_CONTROL_OK ||
      mf_client_payload_create_v1(kernel_request_bytes, sizeof(kernel_request_bytes), 0U,
                                  &artifact_payload) != MF_SHARED_SUCCESS ||
      !control_object(session, MF_CLIENT_CONTROL_KERNEL_REQUEST_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1,
                      sizeof(kernel_request_bytes), artifact_payload.owned_fd, MF_CLIENT_CONTROL_OK,
                      &artifact, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1, 0U, artifact.id,
                      artifact.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0) ||
      mf_client_submit_module_load_v1(&session->submission, request_id, artifact.id,
                                      artifact.generation, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, request_id++, MF_SHARED_STALE_HANDLE, &completion) ||
      !control_object(session, MF_CLIENT_CONTROL_KERNEL_REQUEST_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1,
                      sizeof(kernel_request_bytes), artifact_payload.owned_fd, MF_CLIENT_CONTROL_OK,
                      &artifact, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_ARTIFACT_RESOLVE_V1, 0U, artifact.id,
                      artifact.generation, -1, MF_CLIENT_CONTROL_OK, &ignored,
                      &resolved_artifact) ||
      resolved_artifact < 0) {
    result = 6;
    goto cleanup;
  }
  (void)close(resolved_artifact);
  resolved_artifact = -1;
  if (mf_client_submit_module_load_v1(&session->submission, request_id, artifact.id,
                                      artifact.generation, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, request_id++, MF_SHARED_SUCCESS, &completion)) {
    result = 7;
    goto cleanup;
  }
  module.id = completion.result_id;
  module.generation = completion.result_generation;
  if (!control_object(session, MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1, 0U, artifact.id,
                      artifact.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0)) {
    result = 7;
    goto cleanup;
  }
  artifact.id = 0U;
  artifact.generation = 0U;

  (void)memset(&arguments, 0, sizeof(arguments));
  arguments.header.magic = MF_SHARED_ARGUMENT_BLOCK_MAGIC;
  arguments.header.abi_version = MF_SHARED_DEVICE_ABI_VERSION_1;
  arguments.header.header_size = (uint32_t)sizeof(arguments.header);
  arguments.header.entry_size = (uint32_t)sizeof(arguments.entries[0]);
  arguments.header.entry_count = UINT32_C(4);
  arguments.header.total_size = sizeof(arguments);
  arguments.entries[0].kind = MF_ARGUMENT_KIND_BUFFER;
  arguments.entries[0].flags = MF_ARGUMENT_BUFFER_WRITE;
  arguments.entries[0].object_id = output_device.id;
  arguments.entries[0].object_generation = output_device.generation;
  arguments.entries[0].value = sizeof(uint32_t);
  arguments.entries[1].kind = MF_ARGUMENT_KIND_BUFFER;
  arguments.entries[1].flags = MF_ARGUMENT_BUFFER_READ;
  arguments.entries[1].object_id = left_device.id;
  arguments.entries[1].object_generation = left_device.generation;
  arguments.entries[1].value = sizeof(uint32_t);
  arguments.entries[2].kind = MF_ARGUMENT_KIND_BUFFER;
  arguments.entries[2].flags = MF_ARGUMENT_BUFFER_READ;
  arguments.entries[2].object_id = right_device.id;
  arguments.entries[2].object_generation = right_device.generation;
  arguments.entries[2].value = sizeof(uint32_t);
  arguments.entries[3].kind = MF_ARGUMENT_KIND_U32;
  arguments.entries[3].value = UINT64_C(8);
  if (mf_client_argument_block_validate_v1((const uint8_t*)&arguments, sizeof(arguments)) !=
          MF_SHARED_SUCCESS ||
      mf_client_payload_create_v1((const uint8_t*)&arguments, sizeof(arguments), 0U,
                                  &argument_payload) != MF_SHARED_SUCCESS ||
      !control_object(session, MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1,
                      sizeof(arguments), argument_payload.owned_fd, MF_CLIENT_CONTROL_OK,
                      &argument_block, (int32_t*)0) ||
      mf_client_submit_launch_v1(&session->submission, request_id, module.id, module.generation,
                                 MF_KERNEL_PRIMARY_ENTRY_ID, argument_block.id,
                                 argument_block.generation, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, request_id++, MF_SHARED_SUCCESS, &completion)) {
    result = 8;
    goto cleanup;
  }
  if (mf_client_submit_copy_v1(&session->submission, request_id, output_host.id,
                               output_host.generation, output_device.id, output_device.generation,
                               sizeof(zero_values), 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, request_id++, MF_SHARED_SUCCESS, &completion)) {
    result = 9;
    goto cleanup;
  }
  {
    const uint32_t* output = (const uint32_t*)host_output.mapping;
    uint32_t index = 0;
    if (output[0] != UINT32_C(0)) {
      result = 10;
      goto cleanup;
    }
    for (index = UINT32_C(1); index < UINT32_C(9); ++index) {
      if (output[index] != left_values[index] + right_values[index]) {
        result = 10;
        goto cleanup;
      }
    }
  }
  arguments.entries[0].value = sizeof(zero_values) + sizeof(uint32_t);
  if (mf_client_payload_create_v1((const uint8_t*)&arguments, sizeof(arguments), 0U,
                                  &invalid_argument_payload) != MF_SHARED_SUCCESS ||
      !control_object(session, MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1,
                      sizeof(arguments), invalid_argument_payload.owned_fd, MF_CLIENT_CONTROL_OK,
                      &invalid_argument_block, (int32_t*)0) ||
      mf_client_submit_launch_v1(&session->submission, request_id, module.id, module.generation,
                                 MF_KERNEL_PRIMARY_ENTRY_ID, invalid_argument_block.id,
                                 invalid_argument_block.generation, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, request_id++, MF_SHARED_INVALID_ARGUMENT, &completion)) {
    result = 11;
    goto cleanup;
  }
  if (mf_client_registry_read_telemetry_v1(&session->registry, stale_handle, &telemetry) !=
          MF_SHARED_SUCCESS ||
      telemetry.completed_work_items < UINT64_C(4) ||
      telemetry.memory_active_time_ns == UINT64_C(0) ||
      telemetry.memory_used_bytes == UINT64_C(0)) {
    result = 12;
    goto cleanup;
  }
  if (!control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1, 0U, output_device.id,
                      output_device.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1, 0U, output_device.id,
                      output_device.generation, -1, MF_CLIENT_CONTROL_STALE_GENERATION, &ignored,
                      (int32_t*)0)) {
    result = 13;
    goto cleanup;
  }
  if (!control_object(session, MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, 0U, copy_argument.id,
                      copy_argument.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, 0U,
                      invalid_copy_argument.id, invalid_copy_argument.generation, -1,
                      MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0)) {
    result = 19;
    goto cleanup;
  }
  if (mf_client_submit_module_unload_v1(&session->submission, request_id, module.id,
                                        module.generation) != MF_SHARED_SUCCESS ||
      !wait_completion(session, request_id++, MF_SHARED_SUCCESS, &completion)) {
    result = 20;
    goto cleanup;
  }
  module.id = 0U;
  module.generation = 0U;

cleanup:
  if (resolved_artifact >= 0) {
    (void)close(resolved_artifact);
  }
  mf_client_payload_close_v1(&invalid_argument_payload);
  mf_client_payload_close_v1(&argument_payload);
  mf_client_payload_close_v1(&invalid_kernel_request_payload);
  mf_client_payload_close_v1(&invalid_copy_argument_payload);
  mf_client_payload_close_v1(&copy_argument_payload);
  mf_client_payload_close_v1(&artifact_payload);
  mf_client_payload_close_v1(&host_output);
  mf_client_payload_close_v1(&host_right);
  mf_client_payload_close_v1(&host_left);
  return result;
}

static int run_standalone(const char* daemon_path, const char* socket_path) {
  mf_client_session_v1 first_session;
  mf_client_session_v1 second_session;
  mf_client_registry_v1 first_stale_registry = {.owned_fd = -1};
  mf_client_registry_v1 second_stale_registry = {.owned_fd = -1};
  mf_generation_handle_v1 first_handle;
  mf_generation_handle_v1 second_handle;
  mf_registry_view_id_v1 first_view;
  pid_t child = spawn_standalone(daemon_path, socket_path);
  int result = 0;
  int first_connected = 0;
  int second_connected = 0;
  if (child <= 0 || !connect_default_with_retry(socket_path, &first_session)) {
    result = 1;
    goto cleanup;
  }
  first_connected = 1;
  first_view = first_session.registry_view_id;
  result = run_execution_session(&first_session, &first_stale_registry, &first_handle);
  if (result != 0) {
    result += 10;
    goto cleanup;
  }
  if (!copy_region_register_requires_capability(socket_path)) {
    result = 29;
    goto cleanup;
  }
  mf_client_session_close_v1(&first_session);
  first_connected = 0;
  if (!registry_remains_live(&first_stale_registry, &first_handle) ||
      !connect_default_with_retry(socket_path, &second_session)) {
    result = 30;
    goto cleanup;
  }
  second_connected = 1;
  if (mf_registry_view_id_equal_v1(first_view, second_session.registry_view_id) == 0 ||
      mf_client_registry_make_handle_v1(
          &second_session.registry, 0U, MF_CLIENT_RUNTIME_CONTEXT_ID_V1, UINT64_C(1),
          MF_OBJECT_TYPE_CONTEXT, &second_handle) != MF_SHARED_SUCCESS ||
      mf_client_registry_attach_v1(mf_client_registry_borrow_fd_v1(&second_session.registry),
                                   second_session.registry_view_id,
                                   &second_stale_registry) != MF_SHARED_SUCCESS ||
      kill(child, SIGTERM) != 0 || !wait_for_child(child)) {
    result = 31;
    goto cleanup;
  }
  child = -1;
  if (!wait_for_terminal_registry(&first_stale_registry, &first_handle) ||
      !wait_for_terminal_registry(&second_stale_registry, &second_handle)) {
    result = 32;
    goto cleanup;
  }
  {
    struct stat attributes;
    if (lstat(socket_path, &attributes) == 0 || errno != ENOENT) {
      result = 33;
    }
  }

cleanup:
  if (first_connected) {
    mf_client_session_close_v1(&first_session);
  }
  if (second_connected) {
    mf_client_session_close_v1(&second_session);
  }
  mf_client_registry_close_v1(&second_stale_registry);
  mf_client_registry_close_v1(&first_stale_registry);
  if (child > 0) {
    (void)kill(child, SIGKILL);
    (void)waitpid(child, (int*)0, 0);
  }
  return result;
}

static int run_activation(const char* daemon_path, const char* socket_path) {
  mf_client_session_v1 session;
  int listener = create_listener(socket_path);
  pid_t child = -1;
  int connected = 0;
  int result = 0;
  if (listener < 0) {
    return 1;
  }
  child = spawn_activated(daemon_path, listener);
  (void)close(listener);
  if (child <= 0 || !connect_with_retry(socket_path, &session)) {
    result = 2;
    goto cleanup;
  }
  connected = 1;
  if (session.registry_view_id.daemon_incarnation == UINT64_C(0) || kill(child, SIGTERM) != 0 ||
      !wait_for_child(child)) {
    result = 3;
    goto cleanup;
  }
  child = -1;

cleanup:
  if (connected) {
    mf_client_session_close_v1(&session);
  }
  if (child > 0) {
    (void)kill(child, SIGKILL);
    (void)waitpid(child, (int*)0, 0);
  }
  (void)unlink(socket_path);
  return result;
}

static float abs_f32_local(float value) {
  return value < 0.0f ? -value : value;
}

static pid_t spawn_standalone_vulkan_traced(const char* daemon_path, const char* socket_path,
                                            int stderr_write_fd) {
  const pid_t child = fork();
  if (child == 0) {
    if (stderr_write_fd >= 0) {
      if (dup2(stderr_write_fd, STDERR_FILENO) < 0) {
        _exit(125);
      }
      if (stderr_write_fd != STDERR_FILENO) {
        (void)close(stderr_write_fd);
      }
    }
    if (setenv("METAFLUX_AMDGPU_NATIVE_EXECUTION", "0", 1) != 0 ||
        setenv("METAFLUX_VULKAN_EXECUTION", "1", 1) != 0 ||
        setenv("METAFLUX_TRACE_EXECUTION", "1", 1) != 0) {
      _exit(126);
    }
    execl(daemon_path, daemon_path, "--socket", socket_path, (char*)0);
    _exit(127);
  }
  return child;
}

static int run_vulkan_ptx_kernel(mf_client_session_v1* session, uint64_t* next_request_id,
                                 uint32_t operation, const char* ptx_source,
                                 const uint32_t* left_words, const uint32_t* right_words,
                                 const uint32_t* init_out_words, uint32_t total_words,
                                 uint32_t active_count, uint32_t* result_out_words) {
  const size_t ptx_len = strlen(ptx_source);
  const size_t req_len = MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + ptx_len;
  const size_t buf_bytes = (size_t)total_words * sizeof(uint32_t);
  uint8_t* req_bytes = (uint8_t*)malloc(req_len);
  mf_client_payload_v1 host_left = {.owned_fd = -1};
  mf_client_payload_v1 host_right = {.owned_fd = -1};
  mf_client_payload_v1 host_out = {.owned_fd = -1};
  mf_client_payload_v1 artifact_payload = {.owned_fd = -1};
  mf_client_payload_v1 arg_payload = {.owned_fd = -1};
  object_ref left_h = {0, 0}, right_h = {0, 0}, out_h = {0, 0};
  object_ref left_d = {0, 0}, right_d = {0, 0}, out_d = {0, 0};
  object_ref artifact = {0, 0}, module = {0, 0}, arg_block = {0, 0}, ignored = {0, 0};
  add_argument_block args;
  mf_client_completion_v1 completion;
  int rc = 0;

  if (req_bytes == (uint8_t*)0) {
    return 1;
  }
  if (mf_client_payload_create_v1((const uint8_t*)left_words, buf_bytes, 0U, &host_left) !=
          MF_SHARED_SUCCESS ||
      mf_client_payload_create_v1((const uint8_t*)right_words, buf_bytes, 0U, &host_right) !=
          MF_SHARED_SUCCESS ||
      mf_client_payload_create_v1((const uint8_t*)init_out_words, buf_bytes,
                                  MF_CLIENT_PAYLOAD_WRITABLE_V1, &host_out) != MF_SHARED_SUCCESS) {
    rc = 2;
    goto cleanup;
  }
  if (!control_object(session, MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, buf_bytes, host_left.owned_fd,
                      MF_CLIENT_CONTROL_OK, &left_h, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, buf_bytes, host_right.owned_fd,
                      MF_CLIENT_CONTROL_OK, &right_h, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ |
                          MF_CLIENT_CONTROL_FLAG_WRITE,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, buf_bytes, host_out.owned_fd,
                      MF_CLIENT_CONTROL_OK, &out_h, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1, 0U,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, buf_bytes, -1, MF_CLIENT_CONTROL_OK,
                      &left_d, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1, 0U,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, buf_bytes, -1, MF_CLIENT_CONTROL_OK,
                      &right_d, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1, 0U,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, buf_bytes, -1, MF_CLIENT_CONTROL_OK,
                      &out_d, (int32_t*)0)) {
    rc = 3;
    goto cleanup;
  }
  if (mf_client_submit_copy_v1(&session->submission, *next_request_id, left_d.id, left_d.generation,
                               left_h.id, left_h.generation, buf_bytes, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion) ||
      mf_client_submit_copy_v1(&session->submission, *next_request_id, right_d.id,
                               right_d.generation, right_h.id, right_h.generation, buf_bytes,
                               0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion) ||
      mf_client_submit_copy_v1(&session->submission, *next_request_id, out_d.id, out_d.generation,
                               out_h.id, out_h.generation, buf_bytes, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion)) {
    rc = 4;
    goto cleanup;
  }
  mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)req_bytes,
                                   MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1, operation,
                                   MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1, req_len);
  (void)memcpy(req_bytes + MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1, ptx_source, ptx_len);
  if (mf_client_kernel_request_validate_v1(req_bytes, req_len) != MF_CLIENT_CONTROL_OK ||
      mf_client_payload_create_v1(req_bytes, req_len, 0U, &artifact_payload) != MF_SHARED_SUCCESS ||
      !control_object(session, MF_CLIENT_CONTROL_KERNEL_REQUEST_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1, req_len,
                      artifact_payload.owned_fd, MF_CLIENT_CONTROL_OK, &artifact, (int32_t*)0) ||
      mf_client_submit_module_load_v1(&session->submission, *next_request_id, artifact.id,
                                      artifact.generation, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion)) {
    rc = 5;
    goto cleanup;
  }
  module.id = completion.result_id;
  module.generation = completion.result_generation;
  (void)control_object(session, MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1, 0U, artifact.id,
                       artifact.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0);

  (void)memset(&args, 0, sizeof(args));
  args.header.magic = MF_SHARED_ARGUMENT_BLOCK_MAGIC;
  args.header.abi_version = MF_SHARED_DEVICE_ABI_VERSION_1;
  args.header.header_size = (uint32_t)sizeof(args.header);
  args.header.entry_size = (uint32_t)sizeof(args.entries[0]);
  args.header.entry_count = UINT32_C(4);
  args.header.total_size = sizeof(args);
  args.entries[0].kind = MF_ARGUMENT_KIND_BUFFER;
  args.entries[0].flags = MF_ARGUMENT_BUFFER_WRITE;
  args.entries[0].object_id = out_d.id;
  args.entries[0].object_generation = out_d.generation;
  args.entries[0].value = UINT64_C(0);
  args.entries[1].kind = MF_ARGUMENT_KIND_BUFFER;
  args.entries[1].flags = MF_ARGUMENT_BUFFER_READ;
  args.entries[1].object_id = left_d.id;
  args.entries[1].object_generation = left_d.generation;
  args.entries[1].value = UINT64_C(0);
  args.entries[2].kind = MF_ARGUMENT_KIND_BUFFER;
  args.entries[2].flags = MF_ARGUMENT_BUFFER_READ;
  args.entries[2].object_id = right_d.id;
  args.entries[2].object_generation = right_d.generation;
  args.entries[2].value = UINT64_C(0);
  args.entries[3].kind = MF_ARGUMENT_KIND_U32;
  args.entries[3].value = (uint64_t)active_count;
  if (mf_client_argument_block_validate_v1((const uint8_t*)&args, sizeof(args)) !=
          MF_SHARED_SUCCESS ||
      mf_client_payload_create_v1((const uint8_t*)&args, sizeof(args), 0U, &arg_payload) !=
          MF_SHARED_SUCCESS ||
      !control_object(session, MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1,
                      sizeof(args), arg_payload.owned_fd, MF_CLIENT_CONTROL_OK, &arg_block,
                      (int32_t*)0) ||
      mf_client_submit_launch_v1(&session->submission, *next_request_id, module.id,
                                 module.generation, MF_KERNEL_PRIMARY_ENTRY_ID, arg_block.id,
                                 arg_block.generation, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion) ||
      mf_client_submit_copy_v1(&session->submission, *next_request_id, out_h.id, out_h.generation,
                               out_d.id, out_d.generation, buf_bytes, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion)) {
    rc = 6;
    goto cleanup;
  }
  (void)memcpy(result_out_words, host_out.mapping, buf_bytes);
  (void)control_object(session, MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, 0U, arg_block.id,
                       arg_block.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0);
  if (mf_client_submit_module_unload_v1(&session->submission, *next_request_id, module.id,
                                        module.generation) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion)) {
    rc = 7;
    goto cleanup;
  }

cleanup:
  if (rc != 0) {
    fprintf(stderr, "run_vulkan_ptx_kernel(op=%u) failed at step rc=%d\n", operation, rc);
  }
  if (out_d.id != 0U) {
    (void)control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1, 0U, out_d.id,
                         out_d.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0);
  }
  if (right_d.id != 0U) {
    (void)control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1, 0U, right_d.id,
                         right_d.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0);
  }
  if (left_d.id != 0U) {
    (void)control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1, 0U, left_d.id,
                         left_d.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0);
  }
  mf_client_payload_close_v1(&arg_payload);
  mf_client_payload_close_v1(&artifact_payload);
  mf_client_payload_close_v1(&host_out);
  mf_client_payload_close_v1(&host_right);
  mf_client_payload_close_v1(&host_left);
  free(req_bytes);
  return rc;
}

static const char cdist_lds_ptx[] = ".version 9.0\n"
                                    ".target sm_70\n"
                                    ".address_size 64\n"
                                    ".visible .entry metaflux_general_cdist_lds(\n"
                                    "  .param .u64 out,\n"
                                    "  .param .u64 x1,\n"
                                    "  .param .u64 x2,\n"
                                    "  .param .u32 flags,\n"
                                    "  .param .u32 p_rows,\n"
                                    "  .param .u32 r_rows,\n"
                                    "  .param .u32 m_cols,\n"
                                    "  .param .u32 p_bits,\n"
                                    "  .param .u32 inv_p_bits\n"
                                    ")\n"
                                    "{\n"
                                    "  .reg .u32 %r0;\n"
                                    "  .reg .u64 %rd<3>;\n"
                                    "  ld.param.u64 %rd0, [out];\n"
                                    "  ld.param.u64 %rd1, [x1];\n"
                                    "  ld.param.u64 %rd2, [x2];\n"
                                    "  ld.global.u32 %r0, [%rd1];\n"
                                    "  st.global.u32 [%rd0], %r0;\n"
                                    "  ret;\n"
                                    "}\n";

static int run_vulkan_cdist_3d_kernel(mf_client_session_v1* session, uint64_t* next_request_id) {
  enum { kB = 2U, kP = 64U, kR = 128U, kM = 32U };
  const size_t x1_count = (size_t)kB * kP * kM;
  const size_t x2_count = (size_t)kB * kR * kM;
  const size_t out_count = (size_t)kB * kP * kR;
  const size_t x1_bytes = x1_count * sizeof(float);
  const size_t x2_bytes = x2_count * sizeof(float);
  const size_t out_bytes = out_count * sizeof(float);
  const size_t ptx_len = strlen(cdist_lds_ptx);
  const size_t req_len = MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + ptx_len;
  uint8_t* req_bytes = (uint8_t*)malloc(req_len);
  float* x1_host_arr = (float*)malloc(x1_bytes);
  float* x2_host_arr = (float*)malloc(x2_bytes);
  float* out_host_arr = (float*)malloc(out_bytes);
  mf_client_payload_v1 host_x1 = {.owned_fd = -1};
  mf_client_payload_v1 host_x2 = {.owned_fd = -1};
  mf_client_payload_v1 host_out = {.owned_fd = -1};
  mf_client_payload_v1 artifact_payload = {.owned_fd = -1};
  mf_client_payload_v1 arg_payload = {.owned_fd = -1};
  object_ref x1_h = {0, 0}, x2_h = {0, 0}, out_h = {0, 0};
  object_ref x1_d = {0, 0}, x2_d = {0, 0}, out_d = {0, 0};
  object_ref artifact = {0, 0}, module = {0, 0}, arg_block = {0, 0}, ignored = {0, 0};
  cdist_3d_argument_block args;
  mf_client_completion_v1 completion;
  int rc = 0;

  if (req_bytes == (uint8_t*)0 || x1_host_arr == (float*)0 || x2_host_arr == (float*)0 ||
      out_host_arr == (float*)0) {
    rc = 1;
    goto cleanup;
  }
  for (size_t i = 0U; i < x1_count; ++i) {
    x1_host_arr[i] = (float)((int)((i * 7U + 3U) % 29U) - 14) * 0.125f;
  }
  for (size_t i = 0U; i < x2_count; ++i) {
    x2_host_arr[i] = (float)((int)((i * 11U + 5U) % 31U) - 15) * 0.125f;
  }
  for (size_t i = 0U; i < out_count; ++i) {
    out_host_arr[i] = -777.0f;
  }
  if (mf_client_payload_create_v1((const uint8_t*)x1_host_arr, x1_bytes, 0U, &host_x1) !=
          MF_SHARED_SUCCESS ||
      mf_client_payload_create_v1((const uint8_t*)x2_host_arr, x2_bytes, 0U, &host_x2) !=
          MF_SHARED_SUCCESS ||
      mf_client_payload_create_v1((const uint8_t*)out_host_arr, out_bytes,
                                  MF_CLIENT_PAYLOAD_WRITABLE_V1, &host_out) != MF_SHARED_SUCCESS) {
    rc = 2;
    goto cleanup;
  }
  if (!control_object(session, MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, x1_bytes, host_x1.owned_fd,
                      MF_CLIENT_CONTROL_OK, &x1_h, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, x2_bytes, host_x2.owned_fd,
                      MF_CLIENT_CONTROL_OK, &x2_h, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ |
                          MF_CLIENT_CONTROL_FLAG_WRITE,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, out_bytes, host_out.owned_fd,
                      MF_CLIENT_CONTROL_OK, &out_h, (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1, 0U,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, x1_bytes, -1, MF_CLIENT_CONTROL_OK, &x1_d,
                      (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1, 0U,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, x2_bytes, -1, MF_CLIENT_CONTROL_OK, &x2_d,
                      (int32_t*)0) ||
      !control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1, 0U,
                      MF_CLIENT_RUNTIME_CONTEXT_ID_V1, out_bytes, -1, MF_CLIENT_CONTROL_OK, &out_d,
                      (int32_t*)0)) {
    rc = 3;
    goto cleanup;
  }
  if (mf_client_submit_copy_v1(&session->submission, *next_request_id, x1_d.id, x1_d.generation,
                               x1_h.id, x1_h.generation, x1_bytes, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion) ||
      mf_client_submit_copy_v1(&session->submission, *next_request_id, x2_d.id, x2_d.generation,
                               x2_h.id, x2_h.generation, x2_bytes, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion)) {
    rc = 4;
    goto cleanup;
  }
  mf_client_kernel_request_init_v1((mf_client_kernel_request_v1*)req_bytes,
                                   MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                   MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
                                   MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1, req_len);
  (void)memcpy(req_bytes + MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1, cdist_lds_ptx, ptx_len);
  if (mf_client_kernel_request_validate_v1(req_bytes, req_len) != MF_CLIENT_CONTROL_OK ||
      mf_client_payload_create_v1(req_bytes, req_len, 0U, &artifact_payload) != MF_SHARED_SUCCESS ||
      !control_object(session, MF_CLIENT_CONTROL_KERNEL_REQUEST_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1, req_len,
                      artifact_payload.owned_fd, MF_CLIENT_CONTROL_OK, &artifact, (int32_t*)0) ||
      mf_client_submit_module_load_v1(&session->submission, *next_request_id, artifact.id,
                                      artifact.generation, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion)) {
    rc = 5;
    goto cleanup;
  }
  module.id = completion.result_id;
  module.generation = completion.result_generation;
  (void)control_object(session, MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1, 0U, artifact.id,
                       artifact.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0);

  const size_t arg_bytes =
      sizeof(mf_argument_block_header_v1) + (UINT32_C(9) * sizeof(mf_argument_entry_v1));
  (void)memset(&args, 0, sizeof(args));
  args.header.magic = MF_SHARED_ARGUMENT_BLOCK_MAGIC;
  args.header.abi_version = MF_SHARED_DEVICE_ABI_VERSION_1;
  args.header.header_size = (uint32_t)sizeof(args.header);
  args.header.entry_size = (uint32_t)sizeof(args.entries[0]);
  args.header.entry_count = UINT32_C(9);
  args.header.flags = MF_ARGUMENT_BLOCK_FLAG_LAUNCH_DIMENSIONS_XYZ_V1;
  args.header.total_size = arg_bytes;
  args.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] =
      mf_client_pack_dim_xz_v1((kR + 63U) / 64U, kB);
  args.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_Y_INDEX_V1] = (uint64_t)((kP + 31U) / 32U);
  args.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] =
      mf_client_pack_dim_xz_v1(UINT32_C(128), UINT32_C(1));
  args.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_Y_INDEX_V1] = UINT64_C(1);

  args.entries[0].kind = MF_ARGUMENT_KIND_BUFFER;
  args.entries[0].flags = MF_ARGUMENT_BUFFER_WRITE;
  args.entries[0].object_id = out_d.id;
  args.entries[0].object_generation = out_d.generation;
  args.entries[1].kind = MF_ARGUMENT_KIND_BUFFER;
  args.entries[1].flags = MF_ARGUMENT_BUFFER_READ;
  args.entries[1].object_id = x1_d.id;
  args.entries[1].object_generation = x1_d.generation;
  args.entries[2].kind = MF_ARGUMENT_KIND_BUFFER;
  args.entries[2].flags = MF_ARGUMENT_BUFFER_READ;
  args.entries[2].object_id = x2_d.id;
  args.entries[2].object_generation = x2_d.generation;
  args.entries[3].kind = MF_ARGUMENT_KIND_U32;
  args.entries[3].value = UINT64_C(4); /* f32 L1 cdist (dmode=1, bit2) */
  args.entries[4].kind = MF_ARGUMENT_KIND_U32;
  args.entries[4].value = (uint64_t)kP;
  args.entries[5].kind = MF_ARGUMENT_KIND_U32;
  args.entries[5].value = (uint64_t)kR;
  args.entries[6].kind = MF_ARGUMENT_KIND_U32;
  args.entries[6].value = (uint64_t)kM;
  args.entries[7].kind = MF_ARGUMENT_KIND_U32;
  args.entries[7].value = UINT64_C(0x3f800000); /* 1.0f */
  args.entries[8].kind = MF_ARGUMENT_KIND_U32;
  args.entries[8].value = UINT64_C(0x3f800000); /* 1.0f */

  if (mf_client_argument_block_validate_v1((const uint8_t*)&args, arg_bytes) != MF_SHARED_SUCCESS) {
    rc = 60;
    goto cleanup;
  }
  if (mf_client_payload_create_v1((const uint8_t*)&args, arg_bytes, 0U, &arg_payload) !=
      MF_SHARED_SUCCESS) {
    rc = 61;
    goto cleanup;
  }
  if (!control_object(session, MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1,
                      MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD, MF_CLIENT_RUNTIME_CONTEXT_ID_V1, arg_bytes,
                      arg_payload.owned_fd, MF_CLIENT_CONTROL_OK, &arg_block, (int32_t*)0)) {
    rc = 62;
    goto cleanup;
  }
  if (mf_client_submit_launch_v1(&session->submission, *next_request_id, module.id,
                                 module.generation, MF_KERNEL_PRIMARY_ENTRY_ID, arg_block.id,
                                 arg_block.generation, 0U) != MF_SHARED_SUCCESS) {
    rc = 63;
    goto cleanup;
  }
  if (!wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion)) {
    fprintf(stderr, "cdist_3d launch completion status=%u\n", (unsigned)completion.status);
    rc = 64;
    goto cleanup;
  }
  if (mf_client_submit_copy_v1(&session->submission, *next_request_id, out_h.id, out_h.generation,
                               out_d.id, out_d.generation, out_bytes, 0U) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion)) {
    rc = 65;
    goto cleanup;
  }
  (void)memcpy(out_host_arr, host_out.mapping, out_bytes);
  for (uint32_t b = 0U; b < kB; ++b) {
    for (uint32_t pi = 0U; pi < kP; ++pi) {
      for (uint32_t rj = 0U; rj < kR; ++rj) {
        float want = 0.0f;
        for (uint32_t k = 0U; k < kM; ++k) {
          want += abs_f32_local(x1_host_arr[(b * kP + pi) * kM + k] -
                                x2_host_arr[(b * kR + rj) * kM + k]);
        }
        const float got = out_host_arr[(b * kP + pi) * kR + rj];
        if (abs_f32_local(got - want) > 1e-4f) {
          fprintf(stderr, "cdist_3d mismatch at (%u,%u,%u): got=%f want=%f\n", b, pi, rj,
                  (double)got, (double)want);
          rc = 7;
          goto cleanup;
        }
      }
    }
  }
  (void)control_object(session, MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, 0U, arg_block.id,
                       arg_block.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0);
  if (mf_client_submit_module_unload_v1(&session->submission, *next_request_id, module.id,
                                        module.generation) != MF_SHARED_SUCCESS ||
      !wait_completion(session, (*next_request_id)++, MF_SHARED_SUCCESS, &completion)) {
    rc = 8;
    goto cleanup;
  }

cleanup:
  if (rc != 0) {
    fprintf(stderr, "run_vulkan_cdist_3d_kernel failed at step rc=%d\n", rc);
  }
  if (out_d.id != 0U) {
    (void)control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1, 0U, out_d.id,
                         out_d.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0);
  }
  if (x2_d.id != 0U) {
    (void)control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1, 0U, x2_d.id,
                         x2_d.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0);
  }
  if (x1_d.id != 0U) {
    (void)control_object(session, MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1, 0U, x1_d.id,
                         x1_d.generation, -1, MF_CLIENT_CONTROL_OK, &ignored, (int32_t*)0);
  }
  mf_client_payload_close_v1(&arg_payload);
  mf_client_payload_close_v1(&artifact_payload);
  mf_client_payload_close_v1(&host_out);
  mf_client_payload_close_v1(&host_x2);
  mf_client_payload_close_v1(&host_x1);
  free(out_host_arr);
  free(x2_host_arr);
  free(x1_host_arr);
  free(req_bytes);
  return rc;
}

static int run_standalone_vulkan(const char* daemon_path, const char* socket_path) {
  enum { kTotal = 64U, kActive = 63U };
  int trace_pipe[2] = {-1, -1};
  pid_t child = -1;
  mf_client_session_v1 session;
  int connected = 0;
  uint64_t request_id = UINT64_C(500);
  uint32_t lhs_u[kTotal], rhs_u[kTotal], init_u[kTotal], out_u[kTotal];
  uint32_t i = 0U;
  int rc = 0;

  if (pipe(trace_pipe) != 0) {
    return 1;
  }
  child = spawn_standalone_vulkan_traced(daemon_path, socket_path, trace_pipe[1]);
  (void)close(trace_pipe[1]);
  trace_pipe[1] = -1;
  if (child <= 0 || !connect_default_with_retry(socket_path, &session)) {
    rc = 2;
    goto cleanup;
  }
  connected = 1;

  /* 1. add_u32 (integer template MLIR-to-SPIR-V) */
  for (i = 0U; i < kTotal; ++i) {
    lhs_u[i] = 100U + i * 3U;
    rhs_u[i] = 50U + i * 7U;
    init_u[i] = UINT32_C(0xDEADBEEF);
    out_u[i] = 0U;
  }
  if (run_vulkan_ptx_kernel(&session, &request_id,
                            MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_I32_V1, add_ptx,
                            lhs_u, rhs_u, init_u, kTotal, kActive, out_u) != 0) {
    rc = 10;
    goto cleanup;
  }
  for (i = 0U; i < kActive; ++i) {
    if (out_u[i] != lhs_u[i] + rhs_u[i]) {
      rc = 11;
      goto cleanup;
    }
  }
  if (out_u[kActive] != UINT32_C(0xDEADBEEF)) {
    rc = 12;
    goto cleanup;
  }

  /* 2. mul_f32 (float template MLIR-to-SPIR-V) */
  for (i = 0U; i < kTotal; ++i) {
    const float a = 0.25f * (float)(i + 1U);
    const float b = -0.125f * (float)(i % 11U) + 1.5f;
    const float sentinel = -999.25f;
    (void)memcpy(&lhs_u[i], &a, sizeof(float));
    (void)memcpy(&rhs_u[i], &b, sizeof(float));
    (void)memcpy(&init_u[i], &sentinel, sizeof(float));
    out_u[i] = 0U;
  }
  if (run_vulkan_ptx_kernel(&session, &request_id,
                            MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_F32_V1, mul_f32_ptx,
                            lhs_u, rhs_u, init_u, kTotal, kActive, out_u) != 0) {
    rc = 20;
    goto cleanup;
  }
  for (i = 0U; i < kActive; ++i) {
    float a = 0.0f, b = 0.0f, got = 0.0f;
    (void)memcpy(&a, &lhs_u[i], sizeof(float));
    (void)memcpy(&b, &rhs_u[i], sizeof(float));
    (void)memcpy(&got, &out_u[i], sizeof(float));
    if (abs_f32_local(got - (a * b)) > 1e-5f) {
      rc = 21;
      goto cleanup;
    }
  }
  {
    float tail = 0.0f;
    (void)memcpy(&tail, &out_u[kActive], sizeof(float));
    if (tail != -999.25f) {
      rc = 22;
      goto cleanup;
    }
  }

  /* 3. div_f32 (GeneralEmitter Float64 IEEE-754 div.rn.f32 -> SPIR-V) */
  for (i = 0U; i < kTotal; ++i) {
    const float a = 1.5f * (float)(i + 1U);
    const float b = 1.0f + 0.75f * (float)(i + 1U);
    const float sentinel = -777.5f;
    (void)memcpy(&lhs_u[i], &a, sizeof(float));
    (void)memcpy(&rhs_u[i], &b, sizeof(float));
    (void)memcpy(&init_u[i], &sentinel, sizeof(float));
    out_u[i] = 0U;
  }
  if (run_vulkan_ptx_kernel(&session, &request_id,
                            MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_DIV_F32_V1, div_f32_ptx,
                            lhs_u, rhs_u, init_u, kTotal, kActive, out_u) != 0) {
    rc = 30;
    goto cleanup;
  }
  for (i = 0U; i < kActive; ++i) {
    float a = 0.0f, b = 0.0f, got = 0.0f;
    (void)memcpy(&a, &lhs_u[i], sizeof(float));
    (void)memcpy(&b, &rhs_u[i], sizeof(float));
    (void)memcpy(&got, &out_u[i], sizeof(float));
    const float want = a / b;
    if (abs_f32_local(got - want) > 1e-6f * (1.0f + abs_f32_local(want))) {
      rc = 31;
      goto cleanup;
    }
  }
  {
    float tail = 0.0f;
    (void)memcpy(&tail, &out_u[kActive], sizeof(float));
    if (tail != -777.5f) {
      rc = 32;
      goto cleanup;
    }
  }

  /* 4. Native 1-dispatch 3D metaflux_general_cdist_lds (grid=(2,2,2), block=(128,1,1)) */
  if (run_vulkan_cdist_3d_kernel(&session, &request_id) != 0) {
    rc = 35;
    goto cleanup;
  }

  mf_client_session_close_v1(&session);
  connected = 0;
  if (kill(child, SIGTERM) != 0 || !wait_for_child(child)) {
    rc = 40;
    goto cleanup;
  }
  child = -1;

  {
    char trace_buf[16384];
    size_t used = 0U;
    for (;;) {
      ssize_t got = read(trace_pipe[0], trace_buf + used, sizeof(trace_buf) - 1U - used);
      if (got <= 0) {
        break;
      }
      used += (size_t)got;
      if (used + 1U >= sizeof(trace_buf)) {
        break;
      }
    }
    trace_buf[used] = '\0';
    if (strstr(trace_buf, "MF_CPU_EXECUTION") != (char*)0) {
      fprintf(stderr, "daemon-cross-process-vulkan: unexpected CPU fallback:\n%s\n", trace_buf);
      rc = 41;
      goto cleanup;
    }
    uint32_t vk_hits = 0U;
    const char* cursor = trace_buf;
    while ((cursor = strstr(cursor, "MF_VULKAN_EXECUTION")) != (const char*)0) {
      vk_hits++;
      cursor += 19;
    }
    if (vk_hits < 4U) {
      fprintf(stderr, "daemon-cross-process-vulkan: expected >=4 MF_VULKAN_EXECUTION, got %u:\n%s\n",
              vk_hits, trace_buf);
      rc = 42;
      goto cleanup;
    }
    printf("Cross-process metafluxd Vulkan GPU qualification passed "
           "(add_u32 + mul_f32 + div_f32 + cdist_lds_3d, MF_VULKAN_EXECUTION=%u, 0 CPU fallbacks)\n",
           vk_hits);
  }

cleanup:
  if (connected) {
    mf_client_session_close_v1(&session);
  }
  if (trace_pipe[0] >= 0) {
    (void)close(trace_pipe[0]);
  }
  if (trace_pipe[1] >= 0) {
    (void)close(trace_pipe[1]);
  }
  if (child > 0) {
    (void)kill(child, SIGKILL);
    (void)waitpid(child, (int*)0, 0);
  }
  return rc;
}

int main(int argc, char** argv) {
  char directory_template[] = "/tmp/metafluxd-e2e-XXXXXX";
  char standalone_path[PATH_MAX];
  char activation_path[PATH_MAX];
  char* directory = (char*)0;
  int result = 0;
  int verify_vulkan = 0;
  if (argc == 3 && strcmp(argv[2], "--verify-vulkan") == 0) {
    verify_vulkan = 1;
  } else if (argc != 2) {
    return 64;
  }
  directory = mkdtemp(directory_template);
  if (directory == (char*)0 ||
      snprintf(standalone_path, sizeof(standalone_path), "%s/standalone.sock", directory) <= 0 ||
      snprintf(activation_path, sizeof(activation_path), "%s/activated.sock", directory) <= 0) {
    return 1;
  }
  if (verify_vulkan) {
    result = run_standalone_vulkan(argv[1], standalone_path);
  } else {
    result = run_standalone(argv[1], standalone_path);
    if (result == 0) {
      result = run_activation(argv[1], activation_path);
      if (result != 0) {
        result += 100;
      }
    }
  }
  (void)unlink(standalone_path);
  (void)unlink(activation_path);
  (void)rmdir(directory);
  return result;
}
