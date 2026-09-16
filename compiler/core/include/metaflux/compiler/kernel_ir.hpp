#ifndef METAFLUX_COMPILER_KERNEL_IR_HPP
#define METAFLUX_COMPILER_KERNEL_IR_HPP

#include <array>
#include <cstdint>

#include <stdexcept>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace metaflux::compiler {

inline constexpr std::uint32_t kKernelIrSchemaVersion = 2;
inline constexpr std::uint32_t kNoValue = std::numeric_limits<std::uint32_t>::max();

struct SourceLocation {
  std::uint32_t line = 1;
  std::uint32_t column = 1;

  friend constexpr bool operator==(const SourceLocation&, const SourceLocation&) = default;
};

enum class DiagnosticCode : std::uint32_t {
  PtxSyntax,
  PtxUnsupportedVersion,
  PtxUnsupportedTarget,
  PtxUnsupportedInstruction,
  PtxDuplicateSymbol,
  PtxUnknownSymbol,
  PtxTypeMismatch,
  KernelIrSchemaMismatch,
  KernelIrInvalidKernel,
  KernelIrInvalidParameter,
  KernelIrInvalidRegister,
  KernelIrInvalidOperation,
  KernelIrOperandCount,
  KernelIrIndexOutOfRange,
  KernelIrTypeMismatch,
  KernelIrUseBeforeDefinition,
  KernelIrDuplicateDefinition,
  KernelIrInvalidControlFlow,
  KernelIrMissingReturn,
};

[[nodiscard]] std::string_view diagnostic_code_name(DiagnosticCode code) noexcept;

struct Diagnostic {
  DiagnosticCode code = DiagnosticCode::PtxSyntax;
  SourceLocation location{};
  std::string message;
  std::string form;
  // Programmatic-IR context: the operation index this diagnostic is scoped
  // to (kNoValue when the diagnostic is not operation-scoped).
  std::uint32_t operation_index = kNoValue;
};

enum class ParameterKind : std::uint32_t {
  BufferU32,
  ScalarU32,
  ScalarF32,
  ScalarF64,
};

enum class ValueKind : std::uint32_t {
  Predicate,
  U32,
  U64,
  F32,
  F64,
  GlobalAddress,
  SharedAddress,
};

enum class SpecialRegister : std::uint32_t {
  ThreadIdX,
  ThreadIdY,
  BlockIdX,
  BlockIdY,
  BlockDimX,
  BlockDimY,
  GridDimX,
  GridDimY,
};

enum class Opcode : std::uint32_t {
  LoadParameterAddress,
  LoadParameterU32,
  LoadParameterF32,
  LoadSharedAddress,
  MoveSpecialU32,
  MoveImmediateU32,
  AbsS32,
  AbsF32,
  SqrtRnF32,
  AddU32,
  SubU32,
  MultiplyLoU32,
  MadLoU32,
  MultiplyWideU32,
  MultiplyHiU32,
  AddGlobalAddress,
  AddSharedAddress,
  AddRnF32,
  SubRnF32,
  DivRnF32,
  AddRnF64,
  SubRnF64,
  DivRnF64,
  MultiplyRnF64,
  ConvertRnF64U32,
  MultiplyRnF32,
  MadRnF32,
  FmaRnF32,
  ConvertRnF32U32,
  ConvertRziU32F32,
  SetPredicateGeU32,
  SetPredicateEqU32,
  SetPredicateLtF32,
  SetPredicateGtS32,
  SelectU32,
  SelectF32,
  SelectF64,
  BranchIf,
  LoadGlobalU32,
  StoreGlobalU32,
  LoadGlobalF32,
  StoreGlobalF32,
  LoadGlobalF64,
  StoreGlobalF64,
  StoreGlobalU8,
  StoreGlobalU64,
  LoadSharedU32,
  StoreSharedU32,
  BarrierSync,
  Return,
  ConvertRnF32S32,
  // Unary natural exponential, binary32 RNE/no-FTZ. Finite nonzero results
  // have at most 2 ULP error against a correctly rounded reference. +/-0 map
  // to 1, +infinity to +infinity, -infinity to +0, and NaN to NaN (payload free).
  // Overflow/underflow classifications follow binary32 RNE. Unlike *RnF32,
  // this does not promise correctly rounded finite results. CPU modes sharing
  // one math-helper identity additionally agree bit-for-bit on the corpus.
  ExpF32,
  // Unary natural exponential over binary64: identical contract applied to
  // IEEE-754 binary64 RNE (2 ULP finite-result bound, classified specials,
  // bit-exact CPU mode agreement under one math-helper identity).
  ExpF64,
  LoadParameterF64,
  SqrtRnF64,
  LoadGlobalU16,
  StoreGlobalU16,
  ConvertRnF32U16,
  ConvertRnU16F32,
  ConvertRnF32Bf16,
  ConvertRnBf16F32,
  // Loop-program structure for the Vulkan general lowering: LoopBegin defines
  // an induction register (result) ranging [0, count) with the count taken
  // from the input register, and LoopEnd closes the innermost open loop. The
  // general lowering emits a real scf.for region for the enclosed range;
  // accumulation across iterations flows through memory (read-modify-write),
  // so no loop-carried SSA values are required. CPU modes do not yet execute
  // loop programs.
  LoopBegin,
  LoopEnd,
  // Indexed global access: the effective address is the base address register
  // plus the index register times the byte stride carried in the operation
  // attribute.
  LoadGlobalF32Indexed,
  StoreGlobalF32Indexed,
};

// Encoded consumers use the same operation vocabulary as the core verifier.
[[nodiscard]] bool is_valid_opcode(Opcode opcode) noexcept;
[[nodiscard]] std::string_view parameter_kind_name(ParameterKind kind) noexcept;
[[nodiscard]] std::string_view value_kind_name(ValueKind kind) noexcept;
[[nodiscard]] std::string_view opcode_name(Opcode opcode) noexcept;

struct Parameter {
  ParameterKind kind = ParameterKind::ScalarU32;
  SourceLocation location{};
};

struct Register {
  ValueKind kind = ValueKind::U32;
  SourceLocation location{};
};

struct SharedAllocation {
  std::uint32_t words = 0;
  SourceLocation location{};
};

struct Operation {
  Opcode opcode = Opcode::Return;
  std::uint32_t result = kNoValue;
  std::array<std::uint32_t, 3> inputs{kNoValue, kNoValue, kNoValue};
  std::uint32_t input_count = 0;
  std::uint32_t attribute = 0;
  bool flag = false;
  std::uint32_t predicate = kNoValue;
  bool predicate_negated = false;
  SourceLocation location{};
};

struct Kernel {
  std::uint32_t schema_version = kKernelIrSchemaVersion;
  std::uint32_t ptx_major = 9;
  std::uint32_t ptx_minor = 0;
  std::string name;
  std::vector<Parameter> parameters;
  std::vector<SharedAllocation> shared_allocations;
  std::vector<Register> registers;
  std::vector<Operation> operations;
};

// Lifecycle phase of a Kernel IR diagnostic: where in the compilation the
// condition was detected.
enum class KernelIrPhase : std::uint32_t {
  Construct,
  Verify,
  Lower,
};

[[nodiscard]] std::string_view kernel_ir_phase_name(KernelIrPhase phase) noexcept;

// Structured Kernel IR diagnostic: one condition with its full context. The
// canonical rendering (render) is the single formatting authority for the
// phase, code, operation index, opcode, detail, and expected/actual pair.
struct KernelIrDiagnostic final {
  KernelIrPhase phase = KernelIrPhase::Construct;
  DiagnosticCode code = DiagnosticCode::KernelIrInvalidOperation;
  std::uint32_t operation_index = kNoValue;
  std::string opcode;
  std::string detail;
  std::string expected;
  std::string actual;

  [[nodiscard]] std::string render() const;
};

// Exception carrying one structured Kernel IR diagnostic; derives from
// std::invalid_argument so construction-site failures remain catchable
// through the existing contract-violation handling.
class KernelIrError final : public std::invalid_argument {
 public:
  explicit KernelIrError(KernelIrDiagnostic diagnostic)
      : std::invalid_argument(diagnostic.render()), diagnostic_(std::move(diagnostic)) {}

  [[nodiscard]] const KernelIrDiagnostic& diagnostic() const noexcept {
    return diagnostic_;
  }

 private:
  KernelIrDiagnostic diagnostic_;
};

[[nodiscard]] std::vector<Diagnostic> verify_kernel(const Kernel& kernel);

// Construction-time validated builder for programmatic Kernel IR. Every
// append is checked against the operation contract immediately -- opcode
// validity, operand count, input register kinds, result kind, duplicate
// definition, and use-before-definition -- and violations throw
// std::invalid_argument carrying the construction index, the opcode name,
// and the expected vs actual details. Diagnostics therefore surface at the
// construction site instead of at lowering time, and the built kernel
// carries per-operation locations naming the construction index.
class KernelBuilder final {
 public:
  explicit KernelBuilder(std::string name);
  [[nodiscard]] std::uint32_t add_parameter(ParameterKind kind);
  [[nodiscard]] std::uint32_t add_register(ValueKind kind);
  void add_shared_allocation(std::uint32_t words);
  void append(Operation operation);
  [[nodiscard]] const Kernel& kernel() const noexcept;
  [[nodiscard]] Kernel take_kernel();

 private:
  Kernel kernel_;
  std::vector<bool> defined_;
  std::uint32_t constructed_ = 0;
};

// Canonical indexed dump for troubleshooting: one line per operation with
// the construction index, opcode name, result and operand registers, and
// the attribute.
[[nodiscard]] std::string dump_kernel(const Kernel& kernel);

struct SerializationResult {
  std::string text;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] bool ok() const noexcept { return diagnostics.empty(); }
};

// Locations are intentionally omitted so formatting-only PTX changes retain one
// semantic cache identity. Register names have already been resolved to indices.
[[nodiscard]] SerializationResult serialize_kernel(const Kernel& kernel);

} // namespace metaflux::compiler

#endif
