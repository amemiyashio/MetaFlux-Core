# CUDA Compatibility Layer

Current support is profile-bounded. Driver/NVML typed stubs remain; exported
symbols are distinct from functional compatibility. PTX parsing belongs to
[compiler/frontends/ptx](../../compiler/frontends/ptx/README.md). See the
[capability scan](../../docs/architecture/module-capabilities.md) for remaining
work, symbol classifications and completion criteria.

This compatibility-layer plugin lets unmodified applications use the CUDA
Driver API and NVML while MetaFlux owns managed execution. It is not an NVIDIA
hardware emulator and does not implement the private RM/UVM ABI.

Implementation is organized by responsibility:

- `driver/`: CUDA Driver API provider and exported ABI.
- `nvml/`: NVML provider used by stock `nvidia-smi`.
- `cublas/`: bounded cuBLAS/cuBLASLt ABI translation into daemon-owned
  execution through the Driver provider.
- `passthrough/`: recursion-safe dispatch to vendor libraries.

CUDA-visible behavior, ABI manifests, and component tests live with their owning
provider or frontend. Configure-time export maps and embedded profile headers
belong in the build tree; cross-component qualification lives under the
repository's `tests/`.

The provider and client fast path stay C17 and avoid LLVM/MLIR and the C++
runtime in the application process. Compiler-side code may use C++20 but remains
an independently buildable target and Nix derivation.
