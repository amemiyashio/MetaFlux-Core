# Architecture Records

Architecture records define cross-component behavior that is broader than one
source owner. Their frontmatter status determines maturity; current source and
passing tests remain stronger evidence than prose.

- [`repo-layout.md`](repo-layout.md): current repository ownership, language walls,
  execution paths and dependency boundaries.
- [`module-layout.md`](module-layout.md): responsibility modules, current
  session/assembly boundaries, ownership and deployment diagrams.
- [`module-capabilities.md`](module-capabilities.md): source-based capability boundaries,
  unfinished modules, evidence limits and completion criteria.
- [`plugin-architecture.md`](plugin-architecture.md): build-time providers,
  versioned backend loading, SDK installation and plugin lifetime.
- [`control-and-data-plane.md`](control-and-data-plane.md): proposed registry
  authority, leased workers and guest lifecycle ownership; maturity remains
  separate from implemented local execution.
- [`agent-execution.md`](agent-execution.md): decision-0033 Epoch/Batch/Iteration
  execution and destructive governance.
- [`agent-tool-detection.md`](agent-tool-detection.md): decision-0034
  conversation-emitted harness name and dynamic commit identity.
- [`host-privilege-escalation.md`](host-privilege-escalation.md): bounded,
  non-secret host privilege and driver-debug helpers.

Product-specific behavior remains in source, tests, contracts, approved
milestone/work-item plans, and executable task graphs rather than being duplicated here.
