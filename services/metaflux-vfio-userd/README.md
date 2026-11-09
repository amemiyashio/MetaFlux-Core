# metaflux-vfio-userd

Current state: bounded control-protocol service; production guest execution
still needs assembly and qualification. [main.cpp](main.cpp) owns a local
SOCK_SEQPACKET listener and calls VfioUserServer::process_once.
[CMake](CMakeLists.txt) links TransportVfioUserServer, without native Session/
Assembly or a GPU execution owner.

The transport supplies static profile negotiation and a generation-bound DMA
ledger. This process does not yet assemble the authority/worker lease channel,
backend instance and guest execution route in the proposed
[control/data-plane design](../../docs/architecture/control-and-data-plane.md).

[Service tests](tests/service_test.cpp) cover socket/protocol behavior. Separate
live libvfio-user and QMP fixtures do not qualify this daemon as a QEMU-to-GPU
worker. Completion requires owner/lease wiring, real ring/doorbell submission,
DMA-reference drain, interrupts/completion and guest/host lifecycle evidence.
See [transport details](../../transports/vfio-user/README.md) and the
[capability scan](../../docs/architecture/module-capabilities.md).
