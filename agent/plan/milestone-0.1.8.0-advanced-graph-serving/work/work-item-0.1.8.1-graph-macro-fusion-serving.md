---
id: work-item-0.1.8.1
delivery: 0.1.8.1
milestone: milestone-0.1.8.0
status: Active
area: release.stable
depends_on: [milestone-0.1.1.0, milestone-0.1.2.0, milestone-0.1.3.0, milestone-0.1.4.0, milestone-0.1.7.0]
updated: 2026-09-24
---

# Stable Compatibility and Release

## Outcome

Define the exact public compatibility commitment represented by `v0.1.8` and
ship one reproducible release after the v0.2 compatibility foundation closes.

## Work

- [x] Close and publish the exact stable public API, ABI, CLI, configuration,
  package, and persisted-state surface plus its upgrade and deprecation policy.
- [x] Bind every PyTorch claim to exact client and workload/input identities,
  inference/training modes, dtype/shape/layout and compilation/library paths,
  correctness oracle and measured resource/performance criteria. Carry forward
  decision-0055 and decision-0067; finite corpus qualification grants no unlisted model support.
- [x] Close the released device identity/VID/DID, supported
  kernel/distribution, namespace alias, module-signing, and Secure Boot
  policies inherited from completed experimental milestones.
- [x] Prove that unlisted provider internals, third-party version namespaces,
  experimental transports, and private vendor behavior are not implied stable.
- [x] Run cumulative milestone-0.1.0.0 through milestone-0.1.4.0 regression and
  the approved generic release,
  installation, upgrade, coexistence, removal, ABI, and provenance matrices.
- [x] Exercise the installed process activation entry, explicit CPU/GPU
  selection, daemon/socket/render-node access, error reporting and environment
  restoration with the declared stock PyTorch workload. Release socket fixtures
  and test-owned daemon orchestration do not substitute for this user journey.
- [x] Reproduce DEB, RPM, and tar artifacts byte-for-byte from one clean Git
  revision and declared tool identities.
- [x] Bind the release notes, manifests, package versions, and Git tag to the
  accepted compatibility and provenance evidence. Intel and physical NVIDIA
  qualification remain milestone-0.1.9.0 scope.

## Exit Gate

The stable compatibility manifest is explicit, every declared prior-release
upgrade path passes, milestone-0.1.4.0 is complete, and one verified Git
revision reproduces the signed `v0.1.8` artifacts without Nix runtime
dependencies or vendor-file replacement.
