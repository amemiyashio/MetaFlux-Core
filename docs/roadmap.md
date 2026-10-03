# Roadmap Homes

The current objective and plan in `agent/repo-goal.json` are canonical. The goal
separates the product release gate, product initiative, executable work items, and
epoch/batch/task execution state. Concise roadmap views live under
`agent/repo_project/repo_roadmap/`, and owner cards under
`agent/repo_project/repo_owners/` identify source homes. No second progress ledger is
maintained here.

The active initiative is `initiative-high-throughput-serving`. Its work item is
`work-item-high-throughput-serving-0001`; it targets deferred release `v0.1.8` but
does not enter that release gate automatically.

## Active v0.2 Route

milestone-0.2.0.0 reuses the established component boundaries while making the
stock client the observable goal. This diagram is the target qualification
path; the compatibility and backend owner cards in
[`agent/repo_project/repo_owners/`](../agent/repo_project/repo_owners/) own current implementation
and remaining qualification:

```text
references/catalog/pytorch/pytorch-v2.11.0.json
  -> exact on-demand PyTorch v2.11.0 gitlink readiness
  -> lane-stock-pytorch-cuda-baseline

stock PyTorch 2.11.0+cu126 normal torch.cuda path
  -> import -> driver enumeration -> runtime copy -> artifact intake -> eager add
  -> plugins/compat/cuda provider and profile translation
  -> versioned ecosystem-neutral client request
  -> services/metafluxd private compiler-worker mode
  -> compiler/core canonical Kernel IR
       |-> plugins/backend/cpu/compiler MLIR -> LLVM -> PIC ELF
       `-> plugins/backend/vulkan/compiler MLIR -> SPIR-V
```

The first lane must correlate eager add with daemon submission and CPU-backend
completion; provider-local tensor arithmetic is not acceptance evidence. The
reference entry is an on-demand research prerequisite only and is not
a product, build, qualification, or release input. The
two target branches are independent after canonical Kernel IR, and Vulkan never
routes through LLVM IR. MLIR remains inside compiler-worker and backend compiler
components, and no MLIR, CUDA, PyTorch, LLVM, or Vulkan type crosses the neutral
protocol or backend C ABI. A general cubin/SASS compiler, framework-specific
backend, or separate compiler service is not implied by this route. New
component homes are added only after a milestone allocates work that cannot fit
an existing owner.

## Kernel Compatibility Shims

`linux-kernel-drivers/compat/` is a future source home, created when a supported target kernel
requires a real API shim. Until then, keep the requirement in the transport
owner card in [`agent/repo_project/repo_owners/repo-transport.json`](../agent/repo_project/repo_owners/repo-transport.json)
without a placeholder directory or a claim of implemented shim coverage.
