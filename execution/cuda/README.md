# CUDA Execution Engine (`execution/cuda`)

**State: bounded C ABI v1 execution plugin (`MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS`); not added to the default native Provider registry.**

`METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH` builds both the static library
`metaflux_execution_passthrough` and the dynamically loadable plugin
`libmetaflux_exec_cuda.so` (`backend_id = "nvidia-cuda"`, `GPU / NVIDIA_CUDA`)
exporting `mf_backend_get_api_v1`.

## Implemented semantics

- Per-instance driver probing (`METAFLUX_GPU_PASSTHROUGH_DRIVER` or
  `libcuda.so.1`) and owned handle tables for contexts, queues (streams),
  device allocations, modules/functions, and events.
- When no usable driver is present, `enumerate_devices` returns zero devices
  and every device/execution entry point returns `MF_BACKEND_UNSUPPORTED`.
- `load_module` loads the image via `cuModuleLoadData` and resolves `.entry`
  functions via `cuModuleGetFunction`.
- `submit` validates queue/module/event/grid/block ownership, translates
  48-byte packed argument records (mapping owned buffer handles to device
  pointers), invokes `cuLaunchKernel` with full error propagation, and records
  optional completion events.
- `copy` performs bounds-checked H2D, D2H, and D2D copies via async/sync CUDA
  Driver memcpy entry points and propagates driver errors.
- `create_event` / `destroy_event` / `query_event` / `wait_event` and
  `synchronize_queue` forward to real driver events and streams with timeout
  handling (`MF_BACKEND_TIMEOUT`).
- `destroy_instance` tears down any remaining child resources in strict
  dependency order (events → queues → modules → memories → contexts) before
  closing the driver handle.

## Verification boundary

- `metaflux.execution.passthrough` validates the C ABI contract, no-driver
  rejection, mock-driver numerical execution (`vec_add`), H2D/D2D/D2H bounds
  checks, injected launch/sync/timeout error propagation, and teardown order.
- Physical NVIDIA hardware qualification remains separate from mock-driver unit
  tests. This component is independent of the C17
  [CUDA/NVML vendor helper](../../adapters/cuda/passthrough/README.md).
