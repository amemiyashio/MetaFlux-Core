# 3-Tier Roast Protocol: Winner Interrogation & Quality Refinement

## Purpose

The **3-Tier Roast Protocol** is MetaFlux's mandatory post-competition critique and hardening mechanism. Winning code in a saturation competition is never accepted blindly or treated as flawless. Before any winner's implementation can be integrated into the product mainline via `main.py slice`, it must endure a graded, multi-perspective interrogation across three progressive depths: **Light Roast**, **Medium Roast**, and **Dark Roast**.

This protocol enforces the repository's foundational principle: passing tests alone does not establish product readiness, and unexamined solutions harbor hidden technical debt.

---

## The Three Roast Depths

```
+------------------------------------------------------------------+
|                           DARK ROAST                             |
|       Physical Hardware Limits & Axiomatic Interrogation         |
|  (DRAM saturation, L2 punch-through, debt & pessimistic bounds)  |
+------------------------------------------------------------------+
                                 ^
                                 |
+------------------------------------------------------------------+
|                          MEDIUM ROAST                            |
|        Architecture, Boundary Handling & Hidden Compromises      |
|    (Edge cases, LDS bank hazards, occupancy, abstraction leaks)  |
+------------------------------------------------------------------+
                                 ^
                                 |
+------------------------------------------------------------------+
|                           LIGHT ROAST                            |
|             Code Taste, Naming & Engineering Polish              |
|        (Style, dead code, redundant scaffolding, comments)       |
+------------------------------------------------------------------+
```

---

### 1. Light Roast (轻度烘焙 - 风格与工程品味)

**Focus**: Readability, semantic naming, comment hygiene, and surface cleanliness.

- **Objective**: Ensure the code meets professional production standards and possesses high maintainability.
- **Evaluation Criteria**:
  - **Variable & Function Naming**: Are kernel and host variable names clear, precise, and expressive? (e.g., avoid single-letter counters or ambiguous abbreviations like `t1`, `tmp`).
  - **Dead Code & Scaffolding**: Are all leftover debug printfs, commented-out dead code blocks, and scratch scaffolding removed?
  - **Comment Integrity**: Do comments explain the non-obvious *rationale* (e.g., bit-shift layout, vector lane permutation formula) rather than simply narrating what the syntax does?
  - **Header & File Cleanliness**: Are includes minimal, self-contained, and free of extraneous system or CUDA headers?

---

### 2. Medium Roast (中度烘焙 - 架构边界与隐蔽妥协)

**Focus**: Architectural boundaries, edge-case bounds, hardware occupancy, and structural compromises.

- **Objective**: Expose and rectify subtle engineering shortcuts that could fail in production environments or limit scaling.
- **Evaluation Criteria**:
  - **Dimension & Alignment Bounds**: Does the kernel handle non-multiple-of-wavefront dimensions gracefully? Are tail iterations or out-of-bound memory reads safely masked?
  - **LDS Shared Memory Hazards**: Are shared memory strides and memory structures padded to eliminate bank conflicts during concurrent workgroup reads?
  - **Register Pressure & Occupancy**: What is the Vector General Purpose Register (VGPR) footprint? Does high register usage reduce the number of active wavefronts per Compute Unit (CU), hurting latency hiding?
  - **Host-Device Synchronization**: Does the host dispatch loop introduce unneeded blocking flushes, or does it properly chain AQL queue packets with asynchronous event barriers?
  - **Error & Teardown Handling**: On initialization or kernel launch failure, are all allocated KFD/memfd resources released without leaking file descriptors or mapped memory?

---

### 3. Dark Roast (重度烘焙 - 物理法则与极限拷问)

**Focus**: Strict alignment with physical hardware limits, ruthless interrogation of hidden assumptions, and rejection of premature optimization ceilings.

- **Objective**: Prevent premature celebration of local optima and ensure the implementation genuinely exploits the verified capabilities of the hardware.
- **Evaluation Criteria**:
  - **Physical Law Verification**: Does the implementation hit or approach the verified hardware breakthroughs documented in root `README.md` (1.14 TB/s L2 crossbar punch-through, 98.3 GB/s DRAM saturation, 13 TFLOP/s compute density)? If it only achieves a fraction of this throughput, what is the exact physical bottleneck?
  - **Zero CPU Bypass**: Is there *any* silent fallback to host CPU execution disguised as a GPU success? Any hidden CPU calculation is treated as a critical correctness defect.
  - **Pessimistic Assumptions**: Did the winning agent assume artificial limitations (e.g., "17.8 tokens/s is good enough for this APU") rather than striving for memory bus saturation (>50 tokens/s)?
  - **Hardware Specificity vs. Generality**: Did the winner hard-code matrix dimensions or wave configurations to overfit a specific benchmark fixture, at the expense of general model execution?
  - **Technical Debt Interrogation**: What compromises were made to get this candidate across the finish line, and what must be addressed before this code becomes part of the permanent compatibility substrate?

---

## Roast Report Format

Every tournament concludes with a formal Roast Report structured as follows:

```markdown
# Tournament Roast Report: <Lane Name>

## Winner Declaration & True Victory Confirmation
- **Winning Agent**: <Agent Identifier / Hypothesis>
- **Objective Breakthrough**: <Summary of verified performance and correctness>
- **Verification Proof**: <Receipt Digest / Test Log Reference>

## Winner Attribution Analysis (Why It Succeeded)
<Deep dive into algorithmic choices, micro-optimizations, and architectural decisions>

## 3-Tier Roast

### Light Roast
- **Observation 1**: <Critique> -> **Remediation**: <Action>
- **Observation 2**: <Critique> -> **Remediation**: <Action>

### Medium Roast
- **Observation 1**: <Critique> -> **Remediation**: <Action>
- **Observation 2**: <Critique> -> **Remediation**: <Action>

### Dark Roast
- **Observation 1**: <Interrogation> -> **Remediation**: <Action>

## Remediation Checklist
- [ ] Action item 1
- [ ] Action item 2
```

The remediation items are applied prior to final candidate staging and atomic delivery via `main.py slice`.
