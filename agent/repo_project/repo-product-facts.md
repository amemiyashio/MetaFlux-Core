# MetaFlux Product Facts

MetaFlux is a compatibility and execution substrate for unmodified accelerator
applications. Compatibility providers present CUDA, cuBLAS, NVML, and PTX
interfaces; runtime and backend components execute neutral requests on CPU,
Vulkan, and AMD RDNA3 paths.

The current product objective is authoritative in `../repo-goal.json`. The harness
uses this file only for stable project context: contracts own cross-boundary
layouts, runtime owns session and registry behavior, compiler owns Kernel IR and
artifact identity, backends own target execution, transports own device and
process movement, and lifecycle owns generation, reset, and loss behavior.

Provider code stays independent of concrete backends. Application-side code is
C17; services, compiler components, and execution backends use C++20. Product
verification must exercise the actual route and must record correctness,
fallback behavior, and relevant performance evidence.
