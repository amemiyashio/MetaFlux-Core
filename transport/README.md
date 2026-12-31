# Transports

Local client execution, lifecycle fixtures, injected guest doorbells and physical
deployment qualification are separate evidence levels. See [memfd](memfd/README.md),
[cdev](cdev/README.md), [vfio-user](vfio-user/README.md) and the
[capability scan](../docs/architecture/module-capabilities.md).

Transports connect providers, services, kernel components, guests, and execution
backends without owning compute semantics. Implemented stages include local
memfd, character-device, and vfio-user paths.

Control-plane negotiation and lifecycle are separated from steady-state command,
completion, and data movement. All transports carry the same generation-bound
handles and fixed descriptor contracts; transport choice must not leak CUDA or
backend-specific types into the core.

The target deployment has metafluxd authorize generation and exclusive worker
leases. A local worker consumes memfd/cdev queues; a fully assembled guest worker
would own vfio-user execution. Today metaflux-vfio-userd hosts the control-protocol
server. The intended active queue path does not insert a control RPC.

MetaFlux protocol records are little-endian. A transport whose framing is
host-native, including vfio-user, adapts framing at its boundary and then uses
explicit MetaFlux encoders/decoders. Native transport structs are never cast to
device descriptors or shared records.

## Halves

Every transport owns exactly one directory and exactly two load images, never a
shared one (decision-0010):

- `client/`: the provider-side half. C17, statically linked into the
  application-side closure, registered with the component role
  `transport-client`, and therefore subject to the C-only directory rule.
- `worker/`: the leased-worker half. C++20, linked into the daemon or worker
  process, registered with the component role `transport-worker`.

The vfio-user pair uses `guest/` for its C17 message encoder and `server/` for
the C++20 host adapter. Its socket carries negotiation and DMA lifecycle only;
shared guest memory and BAR notification are the intended steady-state path.

The two halves never include each other's headers. They communicate only
through the encoded contracts (`contracts/protocol/`, `contracts/shared/`) and,
for cdev, the kernel UAPI in `contracts/uapi/linux/`. This single-directory
two-image split mirrors how Wine keeps a DLL's PE side and its `unix/` side
together while compiling them into separate load images, and it lets
CMake select only the required half for each load image. Component roles are
enforced by `tools/check-component-graph.py`; the transport role rows freeze the
rules the first implementation must satisfy.
