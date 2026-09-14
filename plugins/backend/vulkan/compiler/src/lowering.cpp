#include "metaflux/backend/vulkan_lowering.hpp"

#include "mlir/Conversion/GPUToSPIRV/GPUToSPIRVPass.h"
#include "mlir/Conversion/MathToSPIRV/MathToSPIRVPass.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVAttributes.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/SPIRV/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/SPIRV/Serialization.h"
#include "mlir/Target/SPIRV/Target.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <limits>
#include <sstream>
#include <utility>

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

namespace metaflux::backend::vulkan {
namespace {

using compiler::Opcode;
using compiler::ParameterKind;
using compiler::SpecialRegister;
using compiler::ValueKind;

LoweringStatus map_target_status(TargetStatus status) noexcept {
  switch (status) {
  case TargetStatus::success:
    return LoweringStatus::success;
  case TargetStatus::unsupported_features:
  case TargetStatus::limit_exceeded:
  case TargetStatus::target_mismatch:
  case TargetStatus::invalid_profile:
  case TargetStatus::invalid_module:
    return LoweringStatus::invalid_target;
  case TargetStatus::unsupported_semantics:
    return LoweringStatus::unsupported_semantics;
  }
  return LoweringStatus::invalid_target;
}

std::string first_kernel_diagnostic(const std::vector<compiler::Diagnostic>& diagnostics) {
  if (diagnostics.empty()) {
    return {};
  }
  const auto& diagnostic = diagnostics.front();
  std::ostringstream output;
  output << compiler::diagnostic_code_name(diagnostic.code) << " at "
         << diagnostic.location.line << ':' << diagnostic.location.column << ": "
         << diagnostic.message;
  if (!diagnostic.form.empty()) {
    output << " [" << diagnostic.form << ']';
  }
  return output.str();
}

SpirvSemanticOpcode map_opcode(Opcode opcode) noexcept {
  using enum Opcode;
  switch (opcode) {
  case LoadParameterAddress:
    return SpirvSemanticOpcode::parameter_device_address;
  case LoadParameterU32:
  case LoadParameterF32:
    return SpirvSemanticOpcode::parameter_scalar;
  case LoadSharedAddress:
    return SpirvSemanticOpcode::parameter_device_address;
  case MoveSpecialU32:
    return SpirvSemanticOpcode::builtin_local_invocation_id;
  case AddU32:
    return SpirvSemanticOpcode::add_u32;
  case SubU32:
    return SpirvSemanticOpcode::subtract_u32;
  case MultiplyLoU32:
    return SpirvSemanticOpcode::multiply_low_u32;
  case MadLoU32:
    return SpirvSemanticOpcode::multiply_add_low_u32;
  case MultiplyWideU32:
    return SpirvSemanticOpcode::multiply_wide_u32;
  case AddGlobalAddress:
  case AddSharedAddress:
    return SpirvSemanticOpcode::add_address;
  case AddRnF32:
    return SpirvSemanticOpcode::add_f32;
  case SubRnF32:
    return SpirvSemanticOpcode::subtract_f32;
  case MultiplyRnF32:
    return SpirvSemanticOpcode::multiply_f32;
  case MadRnF32:
    return SpirvSemanticOpcode::multiply_add_f32;
  case FmaRnF32:
    return SpirvSemanticOpcode::fused_multiply_add_f32;
  case ConvertRnF32U32:
    return SpirvSemanticOpcode::convert_f32_u32;
  case ConvertRziU32F32:
    return SpirvSemanticOpcode::convert_u32_f32;
  case SetPredicateGeU32:
  case SetPredicateEqU32:
    return SpirvSemanticOpcode::compare_u32;
  case SetPredicateLtF32:
    return SpirvSemanticOpcode::compare_f32;
  case BranchIf:
    return SpirvSemanticOpcode::branch_conditional;
  case LoadGlobalU32:
    return SpirvSemanticOpcode::load_global_u32;
  case StoreGlobalU32:
    return SpirvSemanticOpcode::store_global_u32;
  case LoadGlobalF32:
    return SpirvSemanticOpcode::load_global_f32;
  case StoreGlobalF32:
    return SpirvSemanticOpcode::store_global_f32;
  case StoreGlobalU64:
    return SpirvSemanticOpcode::store_global_u64;
  case LoadSharedU32:
    return SpirvSemanticOpcode::load_workgroup_u32;
  case StoreSharedU32:
    return SpirvSemanticOpcode::store_workgroup_u32;
  case BarrierSync:
    return SpirvSemanticOpcode::control_barrier;
  case Return:
    return SpirvSemanticOpcode::return_value;
  case MoveImmediateU32:
    return SpirvSemanticOpcode::move_immediate_u32;
  case AbsS32:
    return SpirvSemanticOpcode::abs_s32;
  case AbsF32:
    return SpirvSemanticOpcode::abs_f32;
  case SqrtRnF32:
    return SpirvSemanticOpcode::sqrt_rn_f32;
  case DivRnF32:
    return SpirvSemanticOpcode::divide_rn_f32;
  case SetPredicateGtS32:
    return SpirvSemanticOpcode::set_predicate_gt_s32;
  case SelectU32:
    return SpirvSemanticOpcode::select_u32;
  case StoreGlobalU8:
    return SpirvSemanticOpcode::store_global_u8;
  case LoadGlobalU16:
    return SpirvSemanticOpcode::load_global_u16;
  case StoreGlobalU16:
    return SpirvSemanticOpcode::store_global_u16;
  case ConvertRnF32U16:
    return SpirvSemanticOpcode::convert_f32_u16;
  case ConvertRnU16F32:
    return SpirvSemanticOpcode::convert_u16_f32;
  case MultiplyHiU32:
  case AddRnF64:
  case SubRnF64:
  case DivRnF64:
  case MultiplyRnF64:
  case ConvertRnF64U32:
  case LoadGlobalF64:
  case StoreGlobalF64:
  case ConvertRnF32S32:
  case ExpF32:
  case ExpF64:
  default:
    return SpirvSemanticOpcode::return_value;
  }
  return SpirvSemanticOpcode::return_value;
}

SpirvSemanticOpcode map_operation(const compiler::Operation& operation) noexcept {
  if (operation.opcode != Opcode::MoveSpecialU32) {
    return map_opcode(operation.opcode);
  }
  switch (static_cast<SpecialRegister>(operation.attribute)) {
  case SpecialRegister::ThreadIdX:
  case SpecialRegister::ThreadIdY:
    return SpirvSemanticOpcode::builtin_local_invocation_id;
  case SpecialRegister::BlockIdX:
  case SpecialRegister::BlockIdY:
    return SpirvSemanticOpcode::builtin_workgroup_id;
  case SpecialRegister::BlockDimX:
  case SpecialRegister::BlockDimY:
    return SpirvSemanticOpcode::builtin_workgroup_size;
  case SpecialRegister::GridDimX:
  case SpecialRegister::GridDimY:
    return SpirvSemanticOpcode::builtin_num_workgroups;
  }
  return SpirvSemanticOpcode::return_value;
}

bool has_global_address(const compiler::Kernel& kernel) noexcept {
  return std::any_of(kernel.parameters.begin(), kernel.parameters.end(), [](const auto& parameter) {
           return parameter.kind == compiler::ParameterKind::BufferU32;
         }) ||
         std::any_of(kernel.registers.begin(), kernel.registers.end(), [](const auto& reg) {
           return reg.kind == ValueKind::GlobalAddress;
         });
}

void add_builtin_for_special(SpecialRegister special, std::uint32_t* flags) noexcept {
  if (flags == nullptr) {
    return;
  }
  switch (special) {
  case SpecialRegister::ThreadIdX:
  case SpecialRegister::ThreadIdY:
    *flags |= kReflectionBuiltinLocalInvocationId;
    break;
  case SpecialRegister::BlockIdX:
  case SpecialRegister::BlockIdY:
    *flags |= kReflectionBuiltinWorkgroupId;
    break;
  case SpecialRegister::BlockDimX:
  case SpecialRegister::BlockDimY:
    *flags |= kReflectionBuiltinWorkgroupSize;
    break;
  case SpecialRegister::GridDimX:
  case SpecialRegister::GridDimY:
    *flags |= kReflectionBuiltinNumWorkgroups;
    break;
  }
}

std::string text_for(const SpirvLoweredModule& module) {
  std::ostringstream output;
  output << "spirv.module @" << module.entry_point << " {\n";
  output << "  spirv.target_env = \"" << module.target_environment << "\"\n";
  output << "  spirv.execution_model = GLCompute\n";
  output << "  spirv.workgroup_size = " << module.workgroup_size[0] << ','
         << module.workgroup_size[1] << ',' << module.workgroup_size[2] << "\n";
  output << "  spirv.argument_abi = 1; size = " << module.reflection.argument_block_size << "\n";
  for (const auto& instruction : module.instructions) {
    output << "  spirv." << spirv_semantic_opcode_string(instruction.opcode) << " result=";
    if (instruction.result == compiler::kNoValue) {
      output << '-';
    } else {
      output << instruction.result;
    }
    output << " inputs=" << instruction.input_count;
    for (std::uint32_t index = 0U; index < instruction.input_count; ++index) {
      output << ',' << instruction.inputs[index];
    }
    if (instruction.opcode == SpirvSemanticOpcode::builtin_local_invocation_id ||
        instruction.opcode == SpirvSemanticOpcode::builtin_workgroup_id ||
        instruction.opcode == SpirvSemanticOpcode::builtin_workgroup_size ||
        instruction.opcode == SpirvSemanticOpcode::builtin_num_workgroups) {
      output << " builtin=" << instruction.attribute;
    }
    if (instruction.predicate != compiler::kNoValue) {
      output << " predicate=" << instruction.predicate
             << (instruction.predicate_negated ? ":negated" : ":positive");
    }
    output << '\n';
  }
  output << "}\n";
  return output.str();
}

bool has_elementwise_shape(const compiler::Kernel& kernel) noexcept {
  using enum Opcode;
  constexpr std::array<Opcode, 19> kOperations{
      LoadParameterAddress, LoadParameterAddress, LoadParameterAddress, LoadParameterU32,
      MoveSpecialU32,       MoveSpecialU32,       MoveSpecialU32,       MadLoU32,
      SetPredicateGeU32,    BranchIf,             MultiplyWideU32,      AddGlobalAddress,
      AddGlobalAddress,     AddGlobalAddress,     LoadGlobalU32,        LoadGlobalU32,
      AddU32,               StoreGlobalU32,        Return,
  };
  if (kernel.parameters.size() != 4U || kernel.parameters[0].kind != ParameterKind::BufferU32 ||
      kernel.parameters[1].kind != ParameterKind::BufferU32 ||
      kernel.parameters[2].kind != ParameterKind::BufferU32 ||
      kernel.parameters[3].kind != ParameterKind::ScalarU32 ||
      kernel.operations.size() != kOperations.size()) {
    return false;
  }
  for (std::size_t index = 0U; index < kOperations.size(); ++index) {
    if (index >= 14U && index <= 17U) {
      continue;
    }
    if (kernel.operations[index].opcode != kOperations[index]) {
      return false;
    }
  }
  return kernel.operations[4].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::ThreadIdX) &&
         kernel.operations[5].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::BlockIdX) &&
         kernel.operations[6].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::BlockDimX);
}

bool is_elementwise_u32_kernel(const compiler::Kernel& kernel, Opcode arithmetic) noexcept {
  if (!has_elementwise_shape(kernel) || kernel.operations[14].opcode != Opcode::LoadGlobalU32 ||
      kernel.operations[15].opcode != Opcode::LoadGlobalU32 ||
      kernel.operations[16].opcode != arithmetic ||
      kernel.operations[17].opcode != Opcode::StoreGlobalU32) {
    return false;
  }
  const auto& arithmetic_operation = kernel.operations[16];
  const auto& store = kernel.operations[17];
  const auto left = kernel.operations[14].result;
  const auto right = kernel.operations[15].result;
  const auto count = kernel.operations[3].result;
  const auto product = arithmetic_operation.result;
  const bool operands = arithmetic == Opcode::MadLoU32
                            ? arithmetic_operation.input_count == 3U &&
                                  arithmetic_operation.inputs[0] == left &&
                                  arithmetic_operation.inputs[1] == right &&
                                  arithmetic_operation.inputs[2] == count
                            : arithmetic_operation.input_count == 2U &&
                                  arithmetic_operation.inputs[0] == left &&
                                  arithmetic_operation.inputs[1] == right;
  return operands && store.input_count == 2U && store.inputs[0] == kernel.operations[11].result &&
         store.inputs[1] == product && kernel.registers[left].kind == ValueKind::U32 &&
         kernel.registers[right].kind == ValueKind::U32 &&
         kernel.registers[product].kind == ValueKind::U32;
}

bool is_add_u32_kernel(const compiler::Kernel& kernel) noexcept {
  return is_elementwise_u32_kernel(kernel, Opcode::AddU32);
}

bool is_multiply_wide_u32_kernel(const compiler::Kernel& kernel) noexcept {
  using enum Opcode;
  // Standalone wide-integer form: load u32, multiply by an immediate to u64, store u64.
  constexpr std::array<Opcode, 17> kOperations{
      LoadParameterAddress, LoadParameterAddress, LoadParameterU32, MoveSpecialU32,
      MoveSpecialU32,       MoveSpecialU32,       MadLoU32,          SetPredicateGeU32,
      BranchIf,             MultiplyWideU32,      AddGlobalAddress,  LoadGlobalU32,
      MultiplyWideU32,      MultiplyWideU32,      AddGlobalAddress,  StoreGlobalU64,
      Return,
  };
  if (kernel.parameters.size() != 3U || kernel.parameters[0].kind != ParameterKind::BufferU32 ||
      kernel.parameters[1].kind != ParameterKind::BufferU32 ||
      kernel.parameters[2].kind != ParameterKind::ScalarU32 ||
      kernel.operations.size() != kOperations.size() || kernel.registers.size() <= 13U) {
    return false;
  }
  for (std::size_t index = 0U; index < kOperations.size(); ++index) {
    if (kernel.operations[index].opcode != kOperations[index]) {
      return false;
    }
  }
  const auto& primary = kernel.operations[12];
  return kernel.operations[3].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::ThreadIdX) &&
         kernel.operations[4].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::BlockIdX) &&
         kernel.operations[5].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::BlockDimX) &&
         kernel.operations[8].attribute == 16U && kernel.operations[9].inputs[0] == 6U &&
         kernel.operations[9].attribute == 4U && kernel.operations[10].inputs[0] == 1U &&
         kernel.operations[10].inputs[1] == 8U && kernel.operations[11].inputs[0] == 9U &&
         primary.input_count == 1U && primary.inputs[0] == 10U && primary.attribute != 0U &&
         kernel.operations[13].inputs[0] == 6U && kernel.operations[13].attribute == 8U &&
         kernel.operations[14].inputs[0] == 0U && kernel.operations[14].inputs[1] == 12U &&
         kernel.operations[15].inputs[0] == 13U && kernel.operations[15].inputs[1] == 11U &&
         kernel.registers[8].kind == ValueKind::U64 && kernel.registers[10].kind == ValueKind::U32 &&
         kernel.registers[11].kind == ValueKind::U64 && kernel.registers[12].kind == ValueKind::U64 &&
         kernel.registers[13].kind == ValueKind::GlobalAddress;
}

bool is_elementwise_f32_kernel(const compiler::Kernel& kernel, Opcode arithmetic) noexcept {
  if (!has_elementwise_shape(kernel) || kernel.operations[14].opcode != Opcode::LoadGlobalF32 ||
      kernel.operations[15].opcode != Opcode::LoadGlobalF32 ||
      kernel.operations[16].opcode != arithmetic ||
      kernel.operations[17].opcode != Opcode::StoreGlobalF32) {
    return false;
  }
  const auto& arithmetic_operation = kernel.operations[16];
  const auto& store = kernel.operations[17];
  const auto left = kernel.operations[14].result;
  const auto right = kernel.operations[15].result;
  const auto product = arithmetic_operation.result;
  if (arithmetic == Opcode::MadRnF32 || arithmetic == Opcode::FmaRnF32) {
    // The emitted shader folds the addend into the left operand, so only the
    // addend==left spelling has verified semantics.
    if (!(arithmetic_operation.input_count == 3U && arithmetic_operation.inputs[0] == left &&
          arithmetic_operation.inputs[1] == right && arithmetic_operation.inputs[2] == left)) {
      return false;
    }
  } else if (!(arithmetic_operation.input_count == 2U &&
               arithmetic_operation.inputs[0] == left &&
               arithmetic_operation.inputs[1] == right)) {
    return false;
  }
  return store.input_count == 2U && store.inputs[0] == kernel.operations[11].result &&
         store.inputs[1] == product && kernel.registers[left].kind == ValueKind::F32 &&
         kernel.registers[right].kind == ValueKind::F32 &&
         kernel.registers[product].kind == ValueKind::F32;
}

bool is_elementwise_conversion_kernel(const compiler::Kernel& kernel, Opcode conversion) noexcept {
  if (!has_elementwise_shape(kernel) || kernel.operations[16].opcode != conversion ||
      kernel.operations[16].input_count != 1U ||
      kernel.operations[16].inputs[0] != kernel.operations[14].result ||
      kernel.operations[17].inputs[1] != kernel.operations[16].result) {
    return false;
  }
  const bool f32_from_u32 = conversion == Opcode::ConvertRnF32U32;
  const bool u32_from_f32 = conversion == Opcode::ConvertRziU32F32;
  const bool f32_from_u16 = conversion == Opcode::ConvertRnF32U16;
  const bool u16_from_f32 = conversion == Opcode::ConvertRnU16F32;
  if (!f32_from_u32 && !u32_from_f32 && !f32_from_u16 && !u16_from_f32) {
    return false;
  }
  const auto expected_load = f32_from_u32 ? Opcode::LoadGlobalU32
                           : f32_from_u16 ? Opcode::LoadGlobalU16
                           : Opcode::LoadGlobalF32;
  const auto expected_store = (f32_from_u32 || f32_from_u16) ? Opcode::StoreGlobalF32
                            : u16_from_f32 ? Opcode::StoreGlobalU16
                            : Opcode::StoreGlobalU32;
  return kernel.operations[14].opcode == expected_load &&
         kernel.operations[15].opcode == expected_load &&
         kernel.operations[17].opcode == expected_store;
}

bool is_predicate_f32_kernel(const compiler::Kernel& kernel) noexcept {
  using enum Opcode;
  constexpr std::array<Opcode, 12> kOperations{
      LoadParameterAddress, LoadParameterAddress, LoadParameterF32, MoveSpecialU32,
      MultiplyWideU32,      AddGlobalAddress,     AddGlobalAddress, LoadGlobalF32,
      SetPredicateLtF32,    BranchIf,             StoreGlobalF32,   Return,
  };
  if (kernel.parameters.size() != 3U || kernel.parameters[0].kind != ParameterKind::BufferU32 ||
      kernel.parameters[1].kind != ParameterKind::BufferU32 ||
      kernel.parameters[2].kind != ParameterKind::ScalarF32 ||
      kernel.operations.size() != kOperations.size() || kernel.registers.size() <= 8U) {
    return false;
  }
  for (std::size_t index = 0U; index < kOperations.size(); ++index) {
    if (kernel.operations[index].opcode != kOperations[index]) {
      return false;
    }
  }
  return kernel.operations[2].attribute == 2U &&
         kernel.operations[3].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::ThreadIdX) &&
         kernel.operations[8].inputs[0] == 7U && kernel.operations[8].inputs[1] == 2U &&
         kernel.operations[9].inputs[0] == 8U && kernel.operations[9].attribute == 11U &&
         kernel.operations[9].flag && kernel.operations[10].inputs[0] == 6U &&
         kernel.operations[10].inputs[1] == 7U && kernel.registers[2].kind == ValueKind::F32 &&
         kernel.registers[7].kind == ValueKind::F32 && kernel.registers[8].kind == ValueKind::Predicate;
}

bool is_predicate_ge_u32_kernel(const compiler::Kernel& kernel) noexcept {
  using enum Opcode;
  constexpr std::array<Opcode, 12> kOperations{
      LoadParameterAddress, LoadParameterAddress, LoadParameterU32, MoveSpecialU32,
      MultiplyWideU32,      AddGlobalAddress,     AddGlobalAddress, LoadGlobalU32,
      SetPredicateGeU32,    BranchIf,             StoreGlobalU32,   Return,
  };
  if (kernel.parameters.size() != 3U || kernel.parameters[0].kind != ParameterKind::BufferU32 ||
      kernel.parameters[1].kind != ParameterKind::BufferU32 ||
      kernel.parameters[2].kind != ParameterKind::ScalarU32 ||
      kernel.operations.size() != kOperations.size() || kernel.registers.size() <= 8U) {
    return false;
  }
  for (std::size_t index = 0U; index < kOperations.size(); ++index) {
    if (kernel.operations[index].opcode != kOperations[index]) {
      return false;
    }
  }
  return kernel.operations[2].attribute == 2U &&
         kernel.operations[3].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::ThreadIdX) &&
         kernel.operations[8].inputs[0] == 7U && kernel.operations[8].inputs[1] == 2U &&
         kernel.operations[9].inputs[0] == 8U && kernel.operations[9].attribute == 11U &&
         kernel.operations[9].flag && kernel.operations[10].inputs[0] == 6U &&
         kernel.operations[10].inputs[1] == 7U && kernel.registers[2].kind == ValueKind::U32 &&
         kernel.registers[7].kind == ValueKind::U32 && kernel.registers[8].kind == ValueKind::Predicate;
}

bool is_predicate_eq_u32_kernel(const compiler::Kernel& kernel) noexcept {
  using enum Opcode;
  constexpr std::array<Opcode, 12> kOperations{
      LoadParameterAddress, LoadParameterAddress, LoadParameterU32, MoveSpecialU32,
      MultiplyWideU32,      AddGlobalAddress,     AddGlobalAddress, LoadGlobalU32,
      SetPredicateEqU32,    BranchIf,             StoreGlobalU32,   Return,
  };
  if (kernel.parameters.size() != 3U || kernel.parameters[0].kind != ParameterKind::BufferU32 ||
      kernel.parameters[1].kind != ParameterKind::BufferU32 ||
      kernel.parameters[2].kind != ParameterKind::ScalarU32 ||
      kernel.operations.size() != kOperations.size() || kernel.registers.size() <= 8U) {
    return false;
  }
  for (std::size_t index = 0U; index < kOperations.size(); ++index) {
    if (kernel.operations[index].opcode != kOperations[index]) {
      return false;
    }
  }
  return kernel.operations[2].attribute == 2U &&
         kernel.operations[3].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::ThreadIdX) &&
         kernel.operations[8].inputs[0] == 7U && kernel.operations[8].inputs[1] == 2U &&
         kernel.operations[9].inputs[0] == 8U && kernel.operations[9].attribute == 11U &&
         kernel.operations[9].flag && kernel.operations[10].inputs[0] == 6U &&
         kernel.operations[10].inputs[1] == 7U && kernel.registers[2].kind == ValueKind::U32 &&
         kernel.registers[7].kind == ValueKind::U32 && kernel.registers[8].kind == ValueKind::Predicate;
}

bool is_copy_u32_kernel(const compiler::Kernel& kernel) noexcept {
  using enum Opcode;
  constexpr std::array<Opcode, 15> kOperations{
      LoadParameterAddress, LoadParameterAddress, LoadParameterU32, MoveSpecialU32,
      MoveSpecialU32,       MoveSpecialU32,       MadLoU32,          SetPredicateGeU32,
      BranchIf,             MultiplyWideU32,      AddGlobalAddress,  AddGlobalAddress,
      LoadGlobalU32,        StoreGlobalU32,       Return,
  };
  if (kernel.parameters.size() != 3U || kernel.parameters[0].kind != ParameterKind::BufferU32 ||
      kernel.parameters[1].kind != ParameterKind::BufferU32 ||
      kernel.parameters[2].kind != ParameterKind::ScalarU32 ||
      kernel.operations.size() != kOperations.size()) {
    return false;
  }
  for (std::size_t index = 0U; index < kOperations.size(); ++index) {
    if (kernel.operations[index].opcode != kOperations[index]) {
      return false;
    }
  }
  return kernel.operations[3].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::ThreadIdX) &&
         kernel.operations[4].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::BlockIdX) &&
         kernel.operations[5].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::BlockDimX);
}

bool is_static_shared_barrier_kernel(const compiler::Kernel& kernel) noexcept {
  using enum Opcode;
  constexpr std::array<Opcode, 21> kOperations{
      LoadParameterAddress, LoadParameterU32,  LoadParameterU32, MoveSpecialU32,
      LoadSharedAddress,    AddU32,             AddU32,           MultiplyLoU32,
      AddSharedAddress,     AddU32,             SetPredicateEqU32, StoreSharedU32,
      BarrierSync,          SubU32,             MultiplyLoU32,    AddSharedAddress,
      LoadSharedU32,         MultiplyWideU32,   AddGlobalAddress, StoreGlobalU32,
      Return,
  };
  if (kernel.parameters.size() != 3U ||
      kernel.parameters[0].kind != ParameterKind::BufferU32 ||
      kernel.parameters[1].kind != ParameterKind::ScalarU32 ||
      kernel.parameters[2].kind != ParameterKind::ScalarU32 ||
      kernel.shared_allocations.size() != 1U || kernel.shared_allocations[0].words != 4U ||
      kernel.operations.size() != kOperations.size()) {
    return false;
  }
  for (std::size_t index = 0U; index < kOperations.size(); ++index) {
    if (kernel.operations[index].opcode != kOperations[index]) {
      return false;
    }
  }
  return kernel.operations[3].attribute ==
             static_cast<std::uint32_t>(SpecialRegister::ThreadIdX) &&
         kernel.operations[10].inputs[0] == kernel.operations[10].inputs[1] &&
         kernel.operations[11].predicate != compiler::kNoValue;
}

std::string mlir_symbol(std::string_view name) {
  std::string result = "@\"";
  result.reserve(name.size() + 3U);
  for (const char character : name) {
    if (character == '\\' || character == '\"') {
      result.push_back('\\');
    }
    result.push_back(character);
  }
  result.push_back('"');
  return result;
}

std::string actual_mlir_source(const compiler::Kernel& kernel,
                               const std::array<std::uint32_t, 3>& workgroup_size,
                               bool copy_form, bool static_shared_barrier_form,
                               bool multiply_wide_form, Opcode elementwise_operation,
                               bool elementwise_f32, bool convert_f32_u32, bool convert_u32_f32,
                               bool convert_f32_u16, bool convert_u16_f32,
                               bool predicate_f32_form, bool predicate_ge_u32_form,
                               bool predicate_eq_u32_form) {
  const bool any_predicate = predicate_f32_form || predicate_ge_u32_form || predicate_eq_u32_form;
  const char* const input_element =
      (elementwise_f32 || convert_u32_f32 || convert_u16_f32 || predicate_f32_form) ? "f32"
      : (convert_f32_u16 ? "i16" : "i32");
  const char* const output_element =
      multiply_wide_form
          ? "i64"
          : (elementwise_f32 || convert_f32_u32 || convert_f32_u16 || predicate_f32_form) ? "f32"
          : (convert_u16_f32 ? "i16" : "i32");
  const char* const buffer_element = input_element;
  const char* const arithmetic_operation =
      elementwise_f32
          ? (elementwise_operation == Opcode::SubRnF32
                 ? "subf"
                 : elementwise_operation == Opcode::MultiplyRnF32 ? "mulf" : "addf")
          : (elementwise_operation == Opcode::SubU32
                 ? "subi"
                 : elementwise_operation == Opcode::MultiplyLoU32 ? "muli" : "addi");
  const char* const spirv_capabilities =
      multiply_wide_form ? "[Shader, Int64]"
      : (convert_f32_u16 || convert_u16_f32) ? "[Shader, Float16, Int16, StorageBuffer16BitAccess]"
      : "[Shader]";
  const char* const spirv_extensions =
      (convert_f32_u16 || convert_u16_f32)
          ? "[SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage]"
          : "[SPV_KHR_storage_buffer_storage_class]";
  std::ostringstream output;
  output << "module attributes {\n"
         << "  gpu.container_module,\n"
         << "  spirv.target_env = #spirv.target_env<"
         << "#spirv.vce<v1.0, " << spirv_capabilities
         << ", " << spirv_extensions << ">, "
         << "#spirv.resource_limits<>>\n"
         << "} {\n"
         << "  gpu.module @kernels {\n"
         << "    gpu.func " << mlir_symbol(kernel.name)
         << "(%arg0: memref<?x"
         << (static_shared_barrier_form ? "i32" : (multiply_wide_form ? "i64" : input_element))
         << ", #spirv.storage_class<StorageBuffer>>, ";
  if (static_shared_barrier_form) {
    output << "%arg1: i32, %arg2: i32) kernel ";
  } else if (predicate_f32_form) {
    output << "%arg1: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg2: f32) kernel ";
  } else if (predicate_ge_u32_form || predicate_eq_u32_form) {
    output << "%arg1: memref<?xi32, #spirv.storage_class<StorageBuffer>>, %arg2: i32) kernel ";
  } else if (copy_form || multiply_wide_form) {
    output << "%arg1: memref<?x" << input_element
             << ", #spirv.storage_class<StorageBuffer>>, "
             << "%arg2: i32) kernel ";
  } else {
    output << "%arg1: memref<?x" << input_element
             << ", #spirv.storage_class<StorageBuffer>>, "
             << "%arg2: memref<?x" << output_element
             << ", #spirv.storage_class<StorageBuffer>>, %arg3: i32) kernel ";
  }
  output
         << "attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = ["
         << workgroup_size[0] << ", " << workgroup_size[1] << ", " << workgroup_size[2]
         << "]>} {\n"
         << "      %tid = gpu.thread_id x\n";
  if (predicate_f32_form) {
    output << "      %value = memref.load %arg1[%tid] : memref<?xf32, "
               "#spirv.storage_class<StorageBuffer>>\n"
            << "      %pred = arith.cmpf olt, %value, %arg2 : f32\n"
            << "      scf.if %pred {\n"
            << "        memref.store %value, %arg0[%tid] : memref<?xf32, "
               "#spirv.storage_class<StorageBuffer>>\n"
            << "      }\n";
  } else if (predicate_ge_u32_form) {
    output << "      %value = memref.load %arg1[%tid] : memref<?xi32, "
               "#spirv.storage_class<StorageBuffer>>\n"
            << "      %pred = arith.cmpi uge, %value, %arg2 : i32\n"
            << "      scf.if %pred {\n"
            << "        memref.store %value, %arg0[%tid] : memref<?xi32, "
               "#spirv.storage_class<StorageBuffer>>\n"
            << "      }\n";
  } else if (predicate_eq_u32_form) {
    output << "      %value = memref.load %arg1[%tid] : memref<?xi32, "
               "#spirv.storage_class<StorageBuffer>>\n"
            << "      %pred = arith.cmpi eq, %value, %arg2 : i32\n"
            << "      scf.if %pred {\n"
            << "        memref.store %value, %arg0[%tid] : memref<?xi32, "
               "#spirv.storage_class<StorageBuffer>>\n"
            << "      }\n";
  } else if (static_shared_barrier_form) {
    output << "      %shared = memref.alloc() : memref<4xi32, #spirv.storage_class<Workgroup>>\n"
           << "      %one_index = arith.index_cast %arg2 : i32 to index\n"
           << "      %last_index = arith.index_cast %arg1 : i32 to index\n"
           << "      %slot = arith.muli %tid, %one_index : index\n"
           << "      %tid_value = arith.index_cast %tid : index to i32\n"
           << "      %write_value = arith.addi %tid_value, %arg2 : i32\n"
           << "      memref.store %write_value, %shared[%slot] : memref<4xi32, "
              "#spirv.storage_class<Workgroup>>\n"
           << "      gpu.barrier\n"
           << "      %reverse = arith.subi %last_index, %tid : index\n"
           << "      %reverse_slot = arith.muli %reverse, %one_index : index\n"
           << "      %value = memref.load %shared[%reverse_slot] : memref<4xi32, "
              "#spirv.storage_class<Workgroup>>\n"
           << "      memref.store %value, %arg0[%tid] : memref<?xi32, "
              "#spirv.storage_class<StorageBuffer>>\n";
  } else {
    output << "      %bid = gpu.block_id x\n"
           << "      %bdim = gpu.block_dim x\n"
           << "      %idx0 = arith.muli %bid, %bdim : index\n"
           << "      %idx = arith.addi %idx0, %tid : index\n"
           << "      %n = arith.index_cast %arg" << (copy_form || multiply_wide_form ? 2 : 3)
           << " : i32 to index\n"
           << "      %pred = arith.cmpi uge, %idx, %n : index\n"
           << "      scf.if %pred {\n"
           << "      } else {\n";
  }
  if (!static_shared_barrier_form && !any_predicate) {
    if (multiply_wide_form) {
      const auto multiplier = kernel.operations[12].attribute;
      output << "        %value = memref.load %arg1[%idx] : memref<?xi32, "
                 "#spirv.storage_class<StorageBuffer>>\n"
              << "        %wide = arith.extui %value : i32 to i64\n"
              << "        %factor = arith.constant " << multiplier << " : i64\n"
              << "        %product = arith.muli %wide, %factor : i64\n"
              << "        memref.store %product, %arg0[%idx] : memref<?xi64, "
                 "#spirv.storage_class<StorageBuffer>>\n";
    } else if (copy_form) {
      output << "        %value = memref.load %arg1[%idx] : memref<?x" << input_element << ", "
                 "#spirv.storage_class<StorageBuffer>>\n"
                 << "        memref.store %value, %arg0[%idx] : memref<?x" << output_element << ", "
                 "#spirv.storage_class<StorageBuffer>>\n";
    } else if (convert_f32_u32 || convert_u32_f32 || convert_f32_u16 || convert_u16_f32) {
      output << "        %a = memref.load %arg0[%idx] : memref<?x" << input_element << ", "
                 "#spirv.storage_class<StorageBuffer>>\n";
      if (convert_f32_u32) {
        output << "        %sum = arith.uitofp %a : i32 to f32\n";
      } else if (convert_u32_f32) {
        output << "        %sum = arith.fptoui %a : f32 to i32\n";
      } else if (convert_f32_u16) {
        output << "        %f16 = arith.bitcast %a : i16 to f16\n"
               << "        %sum = arith.extf %f16 : f16 to f32\n";
      } else if (convert_u16_f32) {
        output << "        %f16 = arith.truncf %a : f32 to f16\n"
               << "        %sum = arith.bitcast %f16 : f16 to i16\n";
      }
      output << "        memref.store %sum, %arg2[%idx] : memref<?x" << output_element << ", "
                 "#spirv.storage_class<StorageBuffer>>\n";
    } else {
      output << "        %a = memref.load %arg0[%idx] : memref<?x" << input_element << ", "
                 "#spirv.storage_class<StorageBuffer>>\n"
              << "        %b = memref.load %arg1[%idx] : memref<?x" << input_element << ", "
                 "#spirv.storage_class<StorageBuffer>>\n"
              << (elementwise_operation == Opcode::MadLoU32
                      ? "        %product = arith.muli %a, %b : i32\n"
                        "        %sum = arith.addi %product, %arg3 : i32\n"
                      : elementwise_operation == Opcode::MadRnF32
                          ? "        %product = arith.mulf %a, %b : f32\n"
                            "        %sum = arith.addf %product, %a : f32\n"
                      : elementwise_operation == Opcode::FmaRnF32
                          ? "        %sum = math.fma %a, %b, %a : f32\n"
                      : "        %sum = arith."
                        + std::string(arithmetic_operation) + " %a, %b : " + buffer_element + "\n")
              << "        memref.store %sum, %arg2[%idx] : memref<?x" << output_element << ", "
                 "#spirv.storage_class<StorageBuffer>>\n";
    }
  }
  if (!static_shared_barrier_form && !any_predicate) {
    output << "      }\n";
  }
  output << "      gpu.return\n"
         << "    }\n"
         << "  }\n"
         << "}\n";
  return output.str();
}

std::string diagnostic_text(mlir::Diagnostic& diagnostic) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  diagnostic.print(stream);
  stream.flush();
  return text;
}

// The emitted shader binds kernel parameters in the template's order, which
// differs from the Kernel IR parameter order for some forms. Record each
// binding's role and its feeding Kernel IR parameter index so launchers can
// map launch arguments without depending on the template layout.
void apply_binding_roles(SpirvLoweredModule& module) {
  auto& roles = module.reflection.argument_roles;
  auto& sources = module.reflection.argument_sources;
  roles.fill(kBindingRoleRead);
  sources.fill(0U);
  // The canonical elementwise binary convention is {left, right, out, count}
  // over Kernel IR parameters {out, left, right, count}.
  const bool elementwise =
      module.canonical_text.find("spirv.store_global") != std::string::npos &&
      module.reflection.argument_count == 4U;
  if (elementwise) {
    roles[0] = kBindingRoleRead;
    sources[0] = 1U;
    roles[1] = kBindingRoleRead;
    sources[1] = 2U;
    roles[2] = kBindingRoleWrite;
    sources[2] = 0U;
    roles[3] = kBindingRoleScalar;
    sources[3] = 3U;
  }
}

LoweringResult emit_actual_spirv(const compiler::Kernel& kernel,
                                 const std::array<std::uint32_t, 3>& workgroup_size,
                                 SpirvLoweredModule* module) {
  const bool add_form = is_add_u32_kernel(kernel);
  const bool subtract_form = is_elementwise_u32_kernel(kernel, Opcode::SubU32);
  const bool multiply_form = is_elementwise_u32_kernel(kernel, Opcode::MultiplyLoU32);
  const bool multiply_add_form = is_elementwise_u32_kernel(kernel, Opcode::MadLoU32);
  const bool add_f32_form = is_elementwise_f32_kernel(kernel, Opcode::AddRnF32);
  const bool subtract_f32_form = is_elementwise_f32_kernel(kernel, Opcode::SubRnF32);
  const bool multiply_f32_form = is_elementwise_f32_kernel(kernel, Opcode::MultiplyRnF32);
  const bool mad_f32_form = is_elementwise_f32_kernel(kernel, Opcode::MadRnF32);
  const bool fma_f32_form = is_elementwise_f32_kernel(kernel, Opcode::FmaRnF32);
  const bool convert_f32_u32_form =
      is_elementwise_conversion_kernel(kernel, Opcode::ConvertRnF32U32);
  const bool convert_u32_f32_form =
      is_elementwise_conversion_kernel(kernel, Opcode::ConvertRziU32F32);
  const bool convert_f32_u16_form =
      is_elementwise_conversion_kernel(kernel, Opcode::ConvertRnF32U16);
  const bool convert_u16_f32_form =
      is_elementwise_conversion_kernel(kernel, Opcode::ConvertRnU16F32);
  const bool predicate_f32_form = is_predicate_f32_kernel(kernel);
  const bool predicate_ge_u32_form = is_predicate_ge_u32_kernel(kernel);
  const bool predicate_eq_u32_form = is_predicate_eq_u32_kernel(kernel);
  const bool copy_form = is_copy_u32_kernel(kernel);
  const bool static_shared_barrier_form = is_static_shared_barrier_kernel(kernel);
  const bool multiply_wide_form = is_multiply_wide_u32_kernel(kernel);
  if (!add_form && !subtract_form && !multiply_form && !multiply_add_form && !add_f32_form &&
      !subtract_f32_form && !multiply_f32_form && !mad_f32_form && !fma_f32_form &&
      !convert_f32_u32_form && !convert_u32_f32_form && !convert_f32_u16_form &&
      !convert_u16_f32_form && !predicate_f32_form &&
      !predicate_ge_u32_form && !predicate_eq_u32_form && !copy_form &&
      !static_shared_barrier_form && !multiply_wide_form) {
    return {.status = LoweringStatus::unsupported_semantics,
            .diagnostic =
                "actual MLIR/SPIR-V emission currently supports verified u32 Add/Sub/Multiply/MadLo/MultiplyWide, f32 Add/Sub/Multiply/Mad/Fma, u32<->f32 and u16<->f32 conversions, f32/u32 predicates, and Copy forms"};
  }

  try {
    const auto source = actual_mlir_source(
        kernel, workgroup_size, copy_form, static_shared_barrier_form, multiply_wide_form,
        add_form       ? Opcode::AddU32
        : subtract_form ? Opcode::SubU32
        : multiply_form ? Opcode::MultiplyLoU32
        : multiply_add_form ? Opcode::MadLoU32
        : add_f32_form  ? Opcode::AddRnF32
        : subtract_f32_form ? Opcode::SubRnF32
        : multiply_f32_form ? Opcode::MultiplyRnF32
        : mad_f32_form ? Opcode::MadRnF32
        : fma_f32_form ? Opcode::FmaRnF32
        : convert_f32_u32_form ? Opcode::ConvertRnF32U32
        : convert_u32_f32_form ? Opcode::ConvertRziU32F32
        : convert_f32_u16_form ? Opcode::ConvertRnF32U16
        : convert_u16_f32_form ? Opcode::ConvertRnU16F32
                            : Opcode::Return,
        add_f32_form || subtract_f32_form || multiply_f32_form || mad_f32_form || fma_f32_form,
        convert_f32_u32_form, convert_u32_f32_form, convert_f32_u16_form, convert_u16_f32_form,
        predicate_f32_form, predicate_ge_u32_form, predicate_eq_u32_form);
    mlir::DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect, mlir::gpu::GPUDialect,
                    mlir::math::MathDialect,
                    mlir::memref::MemRefDialect, mlir::scf::SCFDialect,
                    mlir::spirv::SPIRVDialect>();
    mlir::spirv::registerSPIRVTargetInterfaceExternalModels(registry);
    mlir::MLIRContext context(registry);
    std::string diagnostics;
    const auto handler = context.getDiagEngine().registerHandler(
        [&diagnostics](mlir::Diagnostic& diagnostic) {
          diagnostics += diagnostic_text(diagnostic);
          diagnostics.push_back('\n');
          return mlir::success();
        });
    mlir::ParserConfig parser_config(&context);
    auto parsed =
        mlir::parseSourceString<mlir::ModuleOp>(source, parser_config, "metaflux-kernel");
    if (!parsed) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::invalid_kernel,
              .diagnostic = "MLIR parse failed: " + diagnostics};
    }

    mlir::PassManager pass_manager(&context);
    pass_manager.enableVerifier(true);
    pass_manager.addPass(mlir::createConvertMathToSPIRVPass());
    pass_manager.addPass(mlir::createConvertGPUToSPIRVPass());
    pass_manager.addNestedPass<mlir::spirv::ModuleOp>(
        mlir::spirv::createSPIRVLowerABIAttributesPass());
    if (mlir::failed(pass_manager.run(*parsed))) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::unsupported_semantics,
              .diagnostic = "MLIR GPU-to-SPIR-V conversion failed: " + diagnostics};
    }

    mlir::Operation* spirv_operation = nullptr;
    parsed->walk([&spirv_operation](mlir::spirv::ModuleOp candidate) {
      if (spirv_operation == nullptr) {
        spirv_operation = candidate.getOperation();
      }
    });
    auto spirv_module =
        llvm::dyn_cast_or_null<mlir::spirv::ModuleOp>(spirv_operation);
    if (!spirv_module) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::unsupported_semantics,
              .diagnostic = "MLIR conversion produced no SPIR-V module"};
    }

    const auto target_environment =
        parsed->getOperation()->getAttrOfType<mlir::spirv::TargetEnvAttr>("spirv.target_env");
    if (!target_environment) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::unsupported_semantics,
              .diagnostic = "SPIR-V serialization target environment is missing"};
    }
    // The conversion pass consumes the target environment but does not retain
    // its triple on the generated module in this embedding API. Serialization
    // requires that property to be explicit, so restore the exact parsed
    // target triple before emitting the binary.
    spirv_module.setVceTripleAttr(target_environment.getTripleAttr());

    llvm::SmallVector<std::uint32_t, 0> binary;
    if (mlir::failed(mlir::spirv::serialize(spirv_module, binary))) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::unsupported_semantics,
              .diagnostic = "SPIR-V serialization failed: " + diagnostics};
    }
    std::string lowered_text;
    llvm::raw_string_ostream text_stream(lowered_text);
    parsed->print(text_stream);
    text_stream.flush();
    context.getDiagEngine().eraseHandler(handler);
    module->mlir_text = std::move(lowered_text);
    module->spirv_binary.assign(binary.begin(), binary.end());
    apply_binding_roles(*module);
    return {.status = LoweringStatus::success, .diagnostic = {}};
  } catch (const std::exception& error) {
    return {.status = LoweringStatus::resource_exhausted,
            .diagnostic = std::string("MLIR/SPIR-V emission failed: ") + error.what()};
  } catch (...) {
    return {.status = LoweringStatus::resource_exhausted,
            .diagnostic = "MLIR/SPIR-V emission failed with an unknown exception"};
  }
}

} // namespace

LoweringResult lower_kernel(const compiler::Kernel& kernel,
                            const mf_vulkan_capability_profile_v1& profile,
                            const std::array<std::uint32_t, 3>& workgroup_size,
                            SpirvLoweredModule* out_module) {
  if (out_module == nullptr || workgroup_size[0] == 0U || workgroup_size[1] == 0U ||
      workgroup_size[2] == 0U) {
    return {.status = LoweringStatus::invalid_argument,
            .diagnostic = "lowering output and workgroup dimensions are required"};
  }
  const auto diagnostics = compiler::verify_kernel(kernel);
  if (!diagnostics.empty()) {
    return {.status = LoweringStatus::invalid_kernel,
            .diagnostic = first_kernel_diagnostic(diagnostics)};
  }

  SpirvModuleRequirements requirements{};
  std::memcpy(requirements.target_digest.data(), profile.target_digest,
              requirements.target_digest.size());
  requirements.workgroup_size = workgroup_size;
  if (has_global_address(kernel)) {
    requirements.address_space_flags |= kAddressStorageBuffer;
    requirements.required_features |= MF_VULKAN_FEATURE_BUFFER_DEVICE_ADDRESS;
    requirements.requires_buffer_device_address = true;
  }
  if (std::any_of(kernel.parameters.begin(), kernel.parameters.end(), [](const auto& parameter) {
        return parameter.kind != compiler::ParameterKind::BufferU32;
      })) {
    requirements.address_space_flags |= kAddressUniform;
  }
  if (!kernel.shared_allocations.empty()) {
    requirements.address_space_flags |= kAddressWorkgroup;
  }
  if (requirements.address_space_flags == 0U) {
    return {.status = LoweringStatus::unsupported_semantics,
            .diagnostic = "Kernel IR has no representable SPIR-V address space"};
  }
  const auto target_status = validate_spirv_module(profile, requirements);
  if (target_status != TargetStatus::success) {
    return {.status = map_target_status(target_status),
            .diagnostic = std::string("target preflight: ") + target_status_string(target_status)};
  }

  SpirvReflection reflection{};
  reflection.entry_point = kernel.name;
  reflection.execution_model = kSpirvExecutionModelGlCompute;
  reflection.workgroup_size = workgroup_size;
  reflection.required_features = requirements.required_features;
  reflection.address_space_flags = requirements.address_space_flags;
  reflection.builtin_flags = kReflectionBuiltinLocalInvocationId;
  reflection.argument_count = static_cast<std::uint32_t>(kernel.parameters.size());
  std::uint64_t argument_size = 0U;
  if (mf_vulkan_argument_block_size_v1(reflection.argument_count, &argument_size) !=
          MF_VULKAN_ARGUMENT_VALID ||
      argument_size > std::numeric_limits<std::uint32_t>::max()) {
    return {.status = LoweringStatus::resource_exhausted,
            .diagnostic = "packed argument block exceeds the ABI bound"};
  }
  reflection.argument_block_size = static_cast<std::uint32_t>(argument_size);
  std::memcpy(reflection.argument_target_digest.data(), profile.target_digest,
              reflection.argument_target_digest.size());
  reflection.has_workgroup_storage = !kernel.shared_allocations.empty();
  for (const auto& operation : kernel.operations) {
    if (operation.opcode == Opcode::MoveSpecialU32) {
      add_builtin_for_special(static_cast<SpecialRegister>(operation.attribute),
                              &reflection.builtin_flags);
    }
  }
  const auto reflection_status = validate_spirv_reflection(profile, requirements, reflection);
  if (reflection_status != TargetStatus::success) {
    return {.status = map_target_status(reflection_status),
            .diagnostic = std::string("reflection validation: ") +
                          target_status_string(reflection_status)};
  }

  SpirvLoweredModule module{};
  module.entry_point = kernel.name;
  module.target_environment = profile.target_environment;
  module.workgroup_size = workgroup_size;
  module.requirements = requirements;
  module.reflection = reflection;
  try {
    module.instructions.reserve(kernel.operations.size());
    for (const auto& operation : kernel.operations) {
      module.instructions.push_back(SpirvLoweredInstruction{
          .opcode = map_operation(operation),
          .result = operation.result,
          .inputs = operation.inputs,
          .input_count = operation.input_count,
          .attribute = operation.attribute,
          .predicate = operation.predicate,
          .predicate_negated = operation.predicate_negated,
      });
    }
    module.canonical_text = text_for(module);
    const auto actual = emit_actual_spirv(kernel, workgroup_size, &module);
    if (actual.status != LoweringStatus::success) {
      return actual;
    }
  } catch (...) {
    return {.status = LoweringStatus::resource_exhausted,
            .diagnostic = "SPIR-V dialect projection allocation failed"};
  }
  *out_module = std::move(module);
  return {.status = LoweringStatus::success, .diagnostic = {}};
}

const char* lowering_status_string(LoweringStatus status) noexcept {
  switch (status) {
  case LoweringStatus::success:
    return "success";
  case LoweringStatus::invalid_argument:
    return "invalid-argument";
  case LoweringStatus::invalid_kernel:
    return "invalid-kernel";
  case LoweringStatus::invalid_target:
    return "invalid-target";
  case LoweringStatus::unsupported_semantics:
    return "unsupported-semantics";
  case LoweringStatus::resource_exhausted:
    return "resource-exhausted";
  }
  return "unknown";
}

const char* spirv_semantic_opcode_string(SpirvSemanticOpcode opcode) noexcept {
  switch (opcode) {
  case SpirvSemanticOpcode::parameter_device_address:
    return "load_parameter_address";
  case SpirvSemanticOpcode::parameter_scalar:
    return "load_parameter_scalar";
  case SpirvSemanticOpcode::builtin_local_invocation_id:
    return "builtin_local_invocation_id";
  case SpirvSemanticOpcode::builtin_workgroup_id:
    return "builtin_workgroup_id";
  case SpirvSemanticOpcode::builtin_workgroup_size:
    return "builtin_workgroup_size";
  case SpirvSemanticOpcode::builtin_num_workgroups:
    return "builtin_num_workgroups";
  case SpirvSemanticOpcode::add_u32:
    return "iadd";
  case SpirvSemanticOpcode::subtract_u32:
    return "isub";
  case SpirvSemanticOpcode::multiply_low_u32:
    return "imul";
  case SpirvSemanticOpcode::multiply_wide_u32:
    return "umul_extended";
  case SpirvSemanticOpcode::multiply_add_low_u32:
    return "mad_u32";
  case SpirvSemanticOpcode::add_address:
    return "access_chain";
  case SpirvSemanticOpcode::add_f32:
    return "fadd";
  case SpirvSemanticOpcode::subtract_f32:
    return "fsub";
  case SpirvSemanticOpcode::multiply_f32:
    return "fmul";
  case SpirvSemanticOpcode::multiply_add_f32:
    return "fma";
  case SpirvSemanticOpcode::fused_multiply_add_f32:
    return "fma_fused";
  case SpirvSemanticOpcode::convert_f32_u32:
    return "convert_f32_u32";
  case SpirvSemanticOpcode::convert_u32_f32:
    return "convert_u32_f32";
  case SpirvSemanticOpcode::compare_u32:
    return "compare_u32";
  case SpirvSemanticOpcode::compare_f32:
    return "compare_f32";
  case SpirvSemanticOpcode::branch_conditional:
    return "branch_conditional";
  case SpirvSemanticOpcode::load_global_u32:
    return "load_global_u32";
  case SpirvSemanticOpcode::store_global_u32:
    return "store_global_u32";
  case SpirvSemanticOpcode::load_global_f32:
    return "load_global_f32";
  case SpirvSemanticOpcode::store_global_f32:
    return "store_global_f32";
  case SpirvSemanticOpcode::store_global_u64:
    return "store_global_u64";
  case SpirvSemanticOpcode::load_workgroup_u32:
    return "load_workgroup_u32";
  case SpirvSemanticOpcode::store_workgroup_u32:
    return "store_workgroup_u32";
  case SpirvSemanticOpcode::control_barrier:
    return "control_barrier";
  case SpirvSemanticOpcode::move_immediate_u32:
    return "move_immediate_u32";
  case SpirvSemanticOpcode::abs_s32:
    return "abs_s32";
  case SpirvSemanticOpcode::abs_f32:
    return "abs_f32";
  case SpirvSemanticOpcode::sqrt_rn_f32:
    return "sqrt_rn_f32";
  case SpirvSemanticOpcode::divide_rn_f32:
    return "divide_rn_f32";
  case SpirvSemanticOpcode::set_predicate_gt_s32:
    return "set_predicate_gt_s32";
  case SpirvSemanticOpcode::select_u32:
    return "select_u32";
  case SpirvSemanticOpcode::store_global_u8:
    return "store_global_u8";
  case SpirvSemanticOpcode::load_global_u16:
    return "load_global_u16";
  case SpirvSemanticOpcode::store_global_u16:
    return "store_global_u16";
  case SpirvSemanticOpcode::convert_f32_u16:
    return "convert_f32_u16";
  case SpirvSemanticOpcode::convert_u16_f32:
    return "convert_u16_f32";
  case SpirvSemanticOpcode::return_value:
    return "return";
  }
  return "unknown";
}

} // namespace metaflux::backend::vulkan
