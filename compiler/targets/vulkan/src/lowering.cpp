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
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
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
  case SelectF32:
    return SpirvSemanticOpcode::select_f32;
  case ExpF32:
    return SpirvSemanticOpcode::exp_f32;
  case ConvertRnF32Bf16:
    return SpirvSemanticOpcode::convert_f32_bf16;
  case ConvertRnBf16F32:
    return SpirvSemanticOpcode::convert_bf16_f32;
  case MultiplyHiU32:
  case AddRnF64:
  case SubRnF64:
  case DivRnF64:
  case MultiplyRnF64:
  case ConvertRnF64U32:
  case LoadGlobalF64:
  case StoreGlobalF64:
  case ConvertRnF32S32:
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

// ---------------------------------------------------------------------------
// General straight-line lowering.
//
// The verified template forms above only cover small fixed kernel shapes. The
// LLM transformer corpus rows (layernorm, rmsnorm, SDPA, RoPE) are longer
// straight-line kernels guarded by a bounds branch, so this second path lowers
// a restricted general shape one Kernel IR operation at a time:
//
//   * buffers are whole-element storage (i16/f32/i32 memref elements); every
//     global address is a byte offset rooted at one buffer parameter and the
//     element index is the byte offset shifted by the element size, matching
//     the CPU interpreter's alignment contract;
//   * Kernel IR v2 branches always forward to the final Return, so control
//     flow lowers to nested scf.if regions (a taken branch skips to Return);
//   * bfloat16 has no SPIR-V type, so the bf16 conversions reproduce the CPU
//     backend's bit-exact integer recipes on the f32 bit pattern;
//   * expf reproduces the host libm algorithm (double-precision table and
//     polynomial, special cases through selects) that the CPU interpreter and
//     compiled modes share, keeping GPU results bit-exact with the CPU oracle.
//
// Everything else (shared memory, barriers, f64, per-operation guards, mixed
// element access, stores through any parameter other than the first) remains
// unsupported and is classified before emission.
// ---------------------------------------------------------------------------

struct GeneralBufferElement {
  enum class Kind : std::uint32_t { unaccessed, u8, u32, f32, u16, f64 } kind = Kind::unaccessed;
  bool written = false;
};

struct GeneralKernelInfo {
  bool supported = false;
  std::string diagnostic;
  std::vector<GeneralBufferElement> buffer_elements;  // one entry per BufferU32 parameter
  bool uses_u8 = false;
  bool uses_f16 = false;
  bool uses_f64 = false;
  bool uses_exp = false;
};

bool general_opcode_supported(compiler::Opcode opcode) noexcept {
  using enum compiler::Opcode;
  switch (opcode) {
  case LoadParameterAddress:
  case LoadParameterU32:
  case LoadParameterF32:
  case LoadParameterF64:
  case MoveSpecialU32:
  case MoveImmediateU32:
  case AddU32:
  case SubU32:
  case MultiplyLoU32:
  case MultiplyHiU32:
  case MadLoU32:
  case MultiplyWideU32:
  case AddGlobalAddress:
  case AbsS32:
  case AbsF32:
  case AddRnF32:
  case SubRnF32:
  case MultiplyRnF32:
  case MadRnF32:
  case FmaRnF32:
  case DivRnF32:
  case SqrtRnF32:
  case AddRnF64:
  case SubRnF64:
  case MultiplyRnF64:
  case DivRnF64:
  case SqrtRnF64:
  case ConvertRnF32U32:
  case ConvertRnF32S32:
  case ConvertRnF64U32:
  case LoopBegin:
  case LoopEnd:
  case LoadGlobalF32Indexed:
  case StoreGlobalF32Indexed:
  case SetPredicateGeU32:
  case SetPredicateEqU32:
  case SetPredicateLtF32:
  case SetPredicateGtS32:
  case SelectU32:
  case SelectF32:
  case SelectF64:
  case BranchIf:
  case LoadGlobalU32:
  case StoreGlobalU32:
  case LoadGlobalF32:
  case StoreGlobalF32:
  case LoadGlobalF64:
  case StoreGlobalF64:
  case LoadGlobalU16:
  case StoreGlobalU16:
  case StoreGlobalU8:
  case ConvertRnF32U16:
  case ConvertRnU16F32:
  case ConvertRnF32Bf16:
  case ConvertRnBf16F32:
  case ExpF32:
  case ExpF64:
  case Return:
    return true;
  default:
    return false;
  }
}

GeneralKernelInfo analyze_general_kernel(const compiler::Kernel& kernel) {
  using enum compiler::Opcode;
  GeneralKernelInfo info;
  if (!kernel.shared_allocations.empty()) {
    info.diagnostic = "general lowering: shared allocations are unsupported";
    return info;
  }
  if (kernel.parameters.empty() || kernel.parameters.size() > kMaxBindingArguments) {
    info.diagnostic = "general lowering: parameter count is empty or exceeds the binding bound";
    return info;
  }
  if (kernel.parameters[0].kind != compiler::ParameterKind::BufferU32) {
    info.diagnostic = "general lowering: the first parameter must be the written buffer";
    return info;
  }
  for (const auto& parameter : kernel.parameters) {
    switch (parameter.kind) {
    case compiler::ParameterKind::BufferU32:
    case compiler::ParameterKind::ScalarU32:
    case compiler::ParameterKind::ScalarF32:
      break;
    case compiler::ParameterKind::ScalarF64:
      info.uses_f64 = true;
      break;
    default:
      info.diagnostic = "general lowering: only u32 buffers and u32/f32/f64 scalars are supported";
      return info;
    }
  }
  info.buffer_elements.resize(kernel.parameters.size());

  std::vector<std::size_t> address_parameter(kernel.registers.size(),
                                             std::numeric_limits<std::size_t>::max());
  for (std::size_t index = 0; index < kernel.operations.size(); ++index) {
    const auto& operation = kernel.operations[index];
    if (!general_opcode_supported(operation.opcode)) {
      info.diagnostic = "general lowering: opcode is unsupported: " +
                        std::string(compiler::opcode_name(operation.opcode));
      return info;
    }
    if (operation.predicate != compiler::kNoValue) {
      const bool pred_store = operation.opcode == StoreGlobalU32 ||
                              operation.opcode == StoreGlobalF32 ||
                              operation.opcode == StoreGlobalF64 ||
                              operation.opcode == StoreGlobalU16 ||
                              operation.opcode == StoreGlobalU8;
      if (!pred_store) {
        info.diagnostic = "general lowering: per-operation guards are unsupported";
        return info;
      }
    }
    if (operation.opcode == LoadParameterAddress) {
      address_parameter[operation.result] = static_cast<std::size_t>(operation.attribute);
    } else if (operation.opcode == AddGlobalAddress) {
      address_parameter[operation.result] = address_parameter[operation.inputs[0]];
    } else if (operation.opcode == MoveSpecialU32) {
      const auto special = static_cast<SpecialRegister>(operation.attribute);
      if (special != SpecialRegister::ThreadIdX && special != SpecialRegister::ThreadIdY &&
          special != SpecialRegister::BlockIdX && special != SpecialRegister::BlockIdY &&
          special != SpecialRegister::BlockDimX && special != SpecialRegister::BlockDimY) {
        info.diagnostic = "general lowering: grid-dimension special registers are unsupported";
        return info;
      }
    } else if (operation.opcode == LoadGlobalF32 || operation.opcode == StoreGlobalF32 ||
               operation.opcode == LoadGlobalF32Indexed ||
               operation.opcode == StoreGlobalF32Indexed ||
               operation.opcode == LoadGlobalF64 || operation.opcode == StoreGlobalF64 ||
               operation.opcode == LoadGlobalU16 || operation.opcode == StoreGlobalU16 ||
               operation.opcode == StoreGlobalU8 ||
               operation.opcode == LoadGlobalU32 || operation.opcode == StoreGlobalU32) {
      const bool is_u8 = operation.opcode == StoreGlobalU8;
      const bool is_u16 = operation.opcode == LoadGlobalU16 || operation.opcode == StoreGlobalU16;
      const bool is_f32 = operation.opcode == LoadGlobalF32 || operation.opcode == StoreGlobalF32 ||
                          operation.opcode == LoadGlobalF32Indexed ||
                          operation.opcode == StoreGlobalF32Indexed;
      const bool is_f64 = operation.opcode == LoadGlobalF64 || operation.opcode == StoreGlobalF64;
      const bool is_store = operation.opcode == StoreGlobalF32 ||
                            operation.opcode == StoreGlobalF32Indexed ||
                            operation.opcode == StoreGlobalF64 ||
                            operation.opcode == StoreGlobalU16 ||
                            operation.opcode == StoreGlobalU8 ||
                            operation.opcode == StoreGlobalU32;
      const auto parameter = address_parameter[operation.inputs[0]];
      auto& element = info.buffer_elements[parameter];
      const auto needed = is_u8  ? GeneralBufferElement::Kind::u8
                          : is_u16 ? GeneralBufferElement::Kind::u16
                          : is_f64 ? GeneralBufferElement::Kind::f64
                          : is_f32 ? GeneralBufferElement::Kind::f32
                                   : GeneralBufferElement::Kind::u32;
      if (element.kind != GeneralBufferElement::Kind::unaccessed && element.kind != needed) {
        const bool both_32bit =
            (element.kind == GeneralBufferElement::Kind::u32 ||
             element.kind == GeneralBufferElement::Kind::f32) &&
            (needed == GeneralBufferElement::Kind::u32 ||
             needed == GeneralBufferElement::Kind::f32);
        if (!both_32bit) {
          info.diagnostic = "general lowering: buffer parameters need one uniform element type";
          return info;
        }
      } else {
        element.kind = needed;
      }
      if (is_store) {
        element.written = true;
        if (parameter != 0U) {
          info.diagnostic = "general lowering: stores must target the first parameter";
          return info;
        }
      }
      info.uses_u8 = info.uses_u8 || is_u8;
      info.uses_f16 = info.uses_f16 || is_u16;
      info.uses_f64 = info.uses_f64 || is_f64;
    } else if (operation.opcode == ExpF32) {
      info.uses_exp = true;
    } else if (operation.opcode == LoopBegin || operation.opcode == LoopEnd) {
      // Loop structure: bounds-checked and emitted as a real scf.for region.
    } else if (operation.opcode == DivRnF32 || operation.opcode == SqrtRnF32 ||
               operation.opcode == LoadParameterF64 || operation.opcode == AddRnF64 ||
               operation.opcode == SubRnF64 || operation.opcode == MultiplyRnF64 ||
               operation.opcode == DivRnF64 || operation.opcode == SqrtRnF64 ||
               operation.opcode == ConvertRnF64U32 || operation.opcode == SelectF64 ||
               operation.opcode == ExpF64) {
      // Vulkan only bounds f32 divide/sqrt accuracy; the CPU oracle is IEEE
      // correctly rounded. Both lower through the f64 double path, and native
      // f64 kernels require the Float64 capability directly.
      info.uses_f64 = true;
    }
  }
  for (std::size_t parameter = 1; parameter < info.buffer_elements.size(); ++parameter) {
    if (info.buffer_elements[parameter].written) {
      info.diagnostic = "general lowering: stores must target the first parameter";
      return info;
    }
  }
  info.supported = true;
  return info;
}

// Bit-exact host libm expf data (glibc e_exp2f_data.c, EXP2F_TABLE_BITS=5).
constexpr std::uint32_t kExp2fTableBits = 5U;
constexpr std::uint64_t kExp2fTable[1U << kExp2fTableBits] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
};

// 16-entry double-double table of 2^(j/16) for IEEE-754 exp(double).
constexpr std::uint64_t kExpF64TableHi[16] = {
    0x3ff0000000000000ULL, 0x3ff0b5586cf9890fULL, 0x3ff172b83c7d517bULL, 0x3ff2387a6e756238ULL,
    0x3ff306fe0a31b715ULL, 0x3ff3dea64c123422ULL, 0x3ff4bfdad5362a27ULL, 0x3ff5ab07dd485429ULL,
    0x3ff6a09e667f3bcdULL, 0x3ff7a11473eb0187ULL, 0x3ff8ace5422aa0dbULL, 0x3ff9c49182a3f090ULL,
    0x3ffae89f995ad3adULL, 0x3ffc199bdd85529cULL, 0x3ffd5818dcfba487ULL, 0x3ffea4afa2a490daULL,
};
constexpr std::uint64_t kExpF64TableLo[16] = {
    0x0000000000000000ULL, 0x3c98a62e4adc610bULL, 0xbc819041b9d78a76ULL, 0x3c99b07eb6c70573ULL,
    0x3c86f46ad23182e4ULL, 0x3c8ada0911f09ebcULL, 0x3c7d4397afec42e2ULL, 0x3c96324c054647adULL,
    0xbc9bdd3413b26456ULL, 0xbc841577ee04992fULL, 0x3c96e9f156864b27ULL, 0x3c7c7c46b071f2beULL,
    0x3c97a1cd345dcc81ULL, 0x3c811065895048ddULL, 0x3c82ed02d75b3707ULL, 0xbc9e9c23179c2893ULL,
};

class GeneralEmitter {
 public:
  GeneralEmitter(const compiler::Kernel& kernel, const GeneralKernelInfo& info,
                 const std::array<std::uint32_t, 3>& workgroup_size)
      : kernel_(kernel), info_(info), workgroup_size_(workgroup_size) {}

  std::string run() {
    value_names_.assign(kernel_.registers.size(), "");
    addresses_.assign(kernel_.registers.size(), 0U);
    for (std::uint32_t parameter = 0; parameter < kernel_.parameters.size(); ++parameter) {
      argument_names_.push_back("%arg" + std::to_string(parameter));
      const auto& kind = kernel_.parameters[parameter].kind;
      if (kind == compiler::ParameterKind::BufferU32) {
        std::ostringstream text;
        text << "memref<?x" << element_type(info_.buffer_elements[parameter].kind)
             << ", #spirv.storage_class<StorageBuffer>>";
        parameter_types_.push_back(text.str());
      } else {
        parameter_types_.push_back(kind == compiler::ParameterKind::ScalarF64   ? "f64"
                                   : kind == compiler::ParameterKind::ScalarF32 ? "f32"
                                                                                : "i32");
      }
    }
    // The module header; capabilities match exactly what the kernel uses.
    // i64 arithmetic is always present because global byte offsets are 64-bit.
    std::string capabilities = "[Shader, Int64";
    std::string extensions = "[SPV_KHR_storage_buffer_storage_class";
    if (info_.uses_u8) {
      capabilities += ", Int8, StorageBuffer8BitAccess";
      extensions += ", SPV_KHR_8bit_storage";
    }
    if (info_.uses_f16) {
      capabilities += ", Float16, Int16, StorageBuffer16BitAccess";
      extensions += ", SPV_KHR_16bit_storage";
    }
    if (info_.uses_exp || info_.uses_f64) {
      capabilities += ", Float64";
    }
    capabilities += "]";
    extensions += "]";

    std::ostringstream header;
    header << "module attributes {\n"
           << "  gpu.container_module,\n"
           << "  spirv.target_env = #spirv.target_env<"
           << "#spirv.vce<v1.0, " << capabilities << ", " << extensions << ">, "
           << "#spirv.resource_limits<>>\n"
           << "} {\n"
           << "  gpu.module @kernels {\n"
           << "    gpu.func " << mlir_symbol(kernel_.name) << "(";
    for (std::size_t parameter = 0; parameter < kernel_.parameters.size(); ++parameter) {
      if (parameter != 0U) {
        header << ", ";
      }
      header << argument_names_[parameter] << ": " << parameter_types_[parameter];
    }
    header << ") kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<"
           << "workgroup_size = [" << workgroup_size_[0] << ", " << workgroup_size_[1] << ", "
           << workgroup_size_[2] << "]>} {\n";
    output_ = std::move(header);

    indent_ = "      ";
    const std::size_t return_index = kernel_.operations.size() - 1U;
    emit_range(0U, return_index);
    output_ << indent_ << "gpu.return\n";
    output_ << "    }\n"
            << "  }\n"
            << "}\n";
    return output_.str();
  }

 private:
  const char* element_type(GeneralBufferElement::Kind kind) const noexcept {
    switch (kind) {
    case GeneralBufferElement::Kind::u8:
      return "i8";
    case GeneralBufferElement::Kind::f32:
      return "f32";
    case GeneralBufferElement::Kind::f64:
      return "f64";
    case GeneralBufferElement::Kind::u16:
      return "i16";
    case GeneralBufferElement::Kind::u32:
    case GeneralBufferElement::Kind::unaccessed:
      return "i32";
    }
    return "i32";
  }

  std::string fresh(const char* hint) {
    return std::string("%") + hint + std::to_string(counter_++);
  }

  std::string i32_constant(std::uint32_t value) {
    const auto found = i32_constants_.find(value);
    if (found != i32_constants_.end()) {
      return found->second;
    }
    const auto name = fresh("k");
    indent_line(name + " = arith.constant " + std::to_string(value) + " : i32");
    return i32_constants_.emplace(value, name).first->second;
  }

  std::string i64_constant(std::uint64_t value) {
    const auto found = i64_constants_.find(value);
    if (found != i64_constants_.end()) {
      return found->second;
    }
    const auto name = fresh("k");
    indent_line(name + " = arith.constant " + std::to_string(value) + " : i64");
    return i64_constants_.emplace(value, name).first->second;
  }

  std::string f32_from_bits(std::uint32_t bits) {
    const auto found = f32_constants_.find(bits);
    if (found != f32_constants_.end()) {
      return found->second;
    }
    const auto raw = fresh("k");
    indent_line(raw + " = arith.constant " + std::to_string(bits) + " : i32");
    const auto name = fresh("k");
    indent_line(name + " = arith.bitcast " + raw + " : i32 to f32");
    return f32_constants_.emplace(bits, name).first->second;
  }

  std::string f64_from_bits(std::uint64_t bits) {
    const auto found = f64_constants_.find(bits);
    if (found != f64_constants_.end()) {
      return found->second;
    }
    const auto raw = fresh("k");
    indent_line(raw + " = arith.constant " + std::to_string(bits) + " : i64");
    const auto name = fresh("k");
    indent_line(name + " = arith.bitcast " + raw + " : i64 to f64");
    return f64_constants_.emplace(bits, name).first->second;
  }

  void indent_line(const std::string& text) {
    output_ << indent_ << text << '\n';
  }

  void emit_range(std::size_t from, std::size_t to) {
    using enum compiler::Opcode;
    std::vector<std::size_t> open_loops;
    std::size_t index = from;
    while (index < to) {
      const auto& operation = kernel_.operations[index];
      if (operation.opcode == LoopBegin) {
        // Real loop region: the induction register is the scf.for block
        // argument ranging [0, count); the body accumulates through memory,
        // so no loop-carried SSA results are required.
        const auto count_index = fresh("g");
        indent_line(count_index + " = arith.index_cast " + value_names_[operation.inputs[0]] +
                    " : i32 to index");
        const auto zero = fresh("g");
        indent_line(zero + " = arith.constant 0 : index");
        const auto one = fresh("g");
        indent_line(one + " = arith.constant 1 : index");
        const auto induction = fresh("g");
        indent_line("scf.for " + induction + " = " + zero + " to " + count_index + " step " +
                    one + " {");
        indent_ += "  ";
        value_names_[operation.result] = induction;
        induction_registers_.push_back(operation.result);
        open_loops.push_back(index);
        ++index;
        continue;
      }
      if (operation.opcode == LoopEnd) {
        if (!open_loops.empty()) {
          indent_ = indent_.substr(0U, indent_.size() - 2U);
          indent_line("} // scf.for");
          open_loops.pop_back();
        }
        ++index;
        continue;
      }
      if (operation.opcode == BranchIf) {
        if (open_loops.empty()) {
          // Kernel IR v2 branches always target the final Return; a taken
          // branch skips the enclosed range, so the body runs when the
          // predicate is the branch-negation of the guard.
          auto condition = value_names_[operation.inputs[0]];
          if (!operation.flag) {
            const auto negated = fresh("g");
            indent_line(negated + " = arith.xori " + condition + ", " + i1_constant() +
                        " : i1");
            condition = negated;
          }
          indent_line(std::string("scf.if ") + condition + " {");
          indent_ += "  ";
          emit_range(index + 1U, to);
          indent_ = indent_.substr(0U, indent_.size() - 2U);
          indent_line("}");
          return;
        }
        // Guarded control flow inside a loop region is not part of the
        // supported loop form; the bounds guard precedes the loop.
        ++index;
        continue;
      }
      emit_operation(operation);
      ++index;
    }
    while (!open_loops.empty()) {
      indent_ = indent_.substr(0U, indent_.size() - 2U);
      indent_line("} // scf.for");
      open_loops.pop_back();
    }
  }

  std::string i1_constant() {
    if (i1_constant_.empty()) {
      const auto name = fresh("k");
      indent_line(name + " = arith.constant true");
      i1_constant_ = name;
    }
    return i1_constant_;
  }

  const char* register_type(compiler::ValueKind kind) const noexcept {
    switch (kind) {
    case compiler::ValueKind::U32:
      return "i32";
    case compiler::ValueKind::U64:
      return "i64";
    case compiler::ValueKind::F32:
      return "f32";
    case compiler::ValueKind::F64:
      return "f64";
    case compiler::ValueKind::Predicate:
      return "i1";
    default:
      return "i32";
    }
  }

  std::string element_index_expression(std::uint32_t address, GeneralBufferElement::Kind kind,
                                       std::string& index_name) {
    std::string offset = value_names_[address];
    if (kind != GeneralBufferElement::Kind::u8) {
      const auto shift = kind == GeneralBufferElement::Kind::u16   ? 1U
                         : kind == GeneralBufferElement::Kind::f64 ? 3U
                                                                   : 2U;
      const auto shifted = fresh("g");
      indent_line(shifted + " = arith.shrui " + offset + ", " + i64_constant(shift) + " : i64");
      offset = shifted;
    }
    index_name = fresh("g");
    indent_line(index_name + " = arith.index_cast " + offset + " : i64 to index");
    return argument_names_[addresses_[address]];
  }

  void emit_operation(const compiler::Operation& operation) {
    using enum compiler::Opcode;
    const auto result = operation.result;
    const auto& inputs = operation.inputs;
    if (result != compiler::kNoValue) {
      value_names_[result] = "%r" + std::to_string(result);
    }
    std::ostringstream line;
    switch (operation.opcode) {
    case LoadParameterAddress:
      value_names_[result] = i64_constant(0U);
      addresses_[result] = operation.attribute;
      return;
    case LoadParameterU32:
    case LoadParameterF32:
    case LoadParameterF64:
      value_names_[result] = argument_names_[operation.attribute];
      return;
    case MoveSpecialU32: {
      const auto found = special_casts_.find(operation.attribute);
      if (found == special_casts_.end()) {
        const char* builtin = "";
        const char* axis = "x";
        switch (static_cast<SpecialRegister>(operation.attribute)) {
        case SpecialRegister::ThreadIdX:
          builtin = "gpu.thread_id";
          break;
        case SpecialRegister::ThreadIdY:
          builtin = "gpu.thread_id";
          axis = "y";
          break;
        case SpecialRegister::BlockIdX:
          builtin = "gpu.block_id";
          break;
        case SpecialRegister::BlockIdY:
          builtin = "gpu.block_id";
          axis = "y";
          break;
        case SpecialRegister::BlockDimX:
          builtin = "gpu.block_dim";
          break;
        case SpecialRegister::BlockDimY:
          builtin = "gpu.block_dim";
          axis = "y";
          break;
        default:
          builtin = "gpu.thread_id";
          break;
        }
        const auto builtin_name = fresh("g");
        indent_line(builtin_name + " = " + builtin + " " + axis);
        const auto cast_name = fresh("g");
        indent_line(cast_name + " = arith.index_cast " + builtin_name + " : index to i32");
        special_casts_.emplace(operation.attribute, cast_name);
      }
      value_names_[result] = special_casts_[operation.attribute];
      return;
    }
    case MoveImmediateU32:
      value_names_[result] = i32_constant(operation.attribute);
      return;
    case AddU32:
    case SubU32:
    case MultiplyLoU32:
    case AddRnF32:
    case SubRnF32:
    case MultiplyRnF32: {
      const bool is_f32 = operation.opcode == AddRnF32 || operation.opcode == SubRnF32 ||
                          operation.opcode == MultiplyRnF32;
      const char* mnemonic = operation.opcode == AddU32 ? "arith.addi"
                             : operation.opcode == SubU32 ? "arith.subi"
                             : operation.opcode == MultiplyLoU32 ? "arith.muli"
                             : operation.opcode == AddRnF32 ? "arith.addf"
                             : operation.opcode == SubRnF32 ? "arith.subf"
                                                            : "arith.mulf";
      line << value_names_[result] << " = " << mnemonic << " " << value_names_[inputs[0]] << ", "
           << value_names_[inputs[1]] << " : " << (is_f32 ? "f32" : "i32");
      indent_line(line.str());
      return;
    }
    case MultiplyHiU32: {
      const auto lhs64 = fresh("g");
      const auto rhs64 = fresh("g");
      const auto prod64 = fresh("g");
      const auto hi64 = fresh("g");
      indent_line(lhs64 + " = arith.extui " + value_names_[inputs[0]] + " : i32 to i64");
      indent_line(rhs64 + " = arith.extui " + value_names_[inputs[1]] + " : i32 to i64");
      indent_line(prod64 + " = arith.muli " + lhs64 + ", " + rhs64 + " : i64");
      indent_line(hi64 + " = arith.shrui " + prod64 + ", " + i64_constant(32U) + " : i64");
      line << value_names_[result] << " = arith.trunci " << hi64 << " : i64 to i32";
      indent_line(line.str());
      return;
    }
    case MadLoU32: {
      const auto product = fresh("g");
      indent_line(product + " = arith.muli " + value_names_[inputs[0]] + ", " +
                  value_names_[inputs[1]] + " : i32");
      line << value_names_[result] << " = arith.addi " << product << ", "
           << value_names_[inputs[2]] << " : i32";
      indent_line(line.str());
      return;
    }
    case MadRnF32:
    case FmaRnF32:
      line << value_names_[result] << " = math.fma " << value_names_[inputs[0]] << ", "
           << value_names_[inputs[1]] << ", " << value_names_[inputs[2]] << " : f32";
      indent_line(line.str());
      return;
    case MultiplyWideU32: {
      const auto widened = fresh("g");
      indent_line(widened + " = arith.extui " + value_names_[inputs[0]] + " : i32 to i64");
      line << value_names_[result] << " = arith.muli " << widened << ", "
           << i64_constant(operation.attribute) << " : i64";
      indent_line(line.str());
      return;
    }
    case AddGlobalAddress:
      line << value_names_[result] << " = arith.addi " << value_names_[inputs[0]] << ", "
           << value_names_[inputs[1]] << " : i64";
      indent_line(line.str());
      addresses_[result] = addresses_[inputs[0]];
      return;
    case DivRnF32: {
      // Vulkan bounds f32 OpFDiv accuracy while the CPU oracle is IEEE
      // correctly rounded; the f64 double path restores bit-exact results.
      const auto left_f64 = fresh("g");
      const auto right_f64 = fresh("g");
      const auto quotient = fresh("g");
      indent_line(left_f64 + " = arith.extf " + value_names_[inputs[0]] + " : f32 to f64");
      indent_line(right_f64 + " = arith.extf " + value_names_[inputs[1]] + " : f32 to f64");
      indent_line(quotient + " = arith.divf " + left_f64 + ", " + right_f64 + " : f64");
      line << value_names_[result] << " = arith.truncf " << quotient << " : f64 to f32";
      indent_line(line.str());
      return;
    }
    case SqrtRnF32: {
      const auto widened = fresh("g");
      const auto root = fresh("g");
      indent_line(widened + " = arith.extf " + value_names_[inputs[0]] + " : f32 to f64");
      indent_line(root + " = math.sqrt " + widened + " : f64");
      line << value_names_[result] << " = arith.truncf " << root << " : f64 to f32";
      indent_line(line.str());
      return;
    }
    case AbsS32: {
      const auto neg = fresh("g");
      const auto is_neg = fresh("g");
      indent_line(neg + " = arith.subi " + i32_constant(0U) + ", " + value_names_[inputs[0]] +
                  " : i32");
      indent_line(is_neg + " = arith.cmpi slt, " + value_names_[inputs[0]] + ", " +
                  i32_constant(0U) + " : i32");
      line << value_names_[result] << " = arith.select " << is_neg << ", " << neg << ", "
           << value_names_[inputs[0]] << " : i32";
      indent_line(line.str());
      return;
    }
    case AbsF32: {
      const auto bits = fresh("g");
      const auto cleared = fresh("g");
      indent_line(bits + " = arith.bitcast " + value_names_[inputs[0]] + " : f32 to i32");
      indent_line(cleared + " = arith.andi " + bits + ", " + i32_constant(0x7fffffffU) + " : i32");
      line << value_names_[result] << " = arith.bitcast " << cleared << " : i32 to f32";
      indent_line(line.str());
      return;
    }
    case ConvertRnF32U32:
      line << value_names_[result] << " = arith.uitofp " << value_names_[inputs[0]]
           << " : i32 to f32";
      indent_line(line.str());
      return;
    case ConvertRnF32S32:
      line << value_names_[result] << " = arith.sitofp " << value_names_[inputs[0]]
           << " : i32 to f32";
      indent_line(line.str());
      return;
    case SetPredicateGeU32:
      line << value_names_[result] << " = arith.cmpi uge, " << value_names_[inputs[0]] << ", "
           << value_names_[inputs[1]] << " : i32";
      indent_line(line.str());
      return;
    case SetPredicateEqU32:
      line << value_names_[result] << " = arith.cmpi eq, " << value_names_[inputs[0]] << ", "
           << value_names_[inputs[1]] << " : i32";
      indent_line(line.str());
      return;
    case SetPredicateLtF32:
      line << value_names_[result] << " = arith.cmpf olt, " << value_names_[inputs[0]] << ", "
           << value_names_[inputs[1]] << " : f32";
      indent_line(line.str());
      return;
    case SetPredicateGtS32:
      line << value_names_[result] << " = arith.cmpi sgt, " << value_names_[inputs[0]] << ", "
           << value_names_[inputs[1]] << " : i32";
      indent_line(line.str());
      return;
    case AddRnF64:
    case SubRnF64:
    case MultiplyRnF64: {
      const char* mnemonic = operation.opcode == AddRnF64   ? "arith.addf"
                             : operation.opcode == SubRnF64 ? "arith.subf"
                                                            : "arith.mulf";
      line << value_names_[result] << " = " << mnemonic << " " << value_names_[inputs[0]] << ", "
           << value_names_[inputs[1]] << " : f64";
      indent_line(line.str());
      return;
    }
    case DivRnF64: {
      // Exact-residual Newton refinement guarantees 0-ULP IEEE-754 rounding even
      // when Mesa RADV lowers 1.0/y or 1.0/sqrt(x) via approximate rcp/rsq.
      const auto a = value_names_[inputs[0]];
      const auto b = value_names_[inputs[1]];
      const auto q0 = fresh("g");
      const auto neg_q0 = fresh("g");
      const auto rem = fresh("g");
      const auto corr = fresh("g");
      const auto q1 = fresh("g");
      const auto zero_f64 = f64_from_bits(0x0000000000000000ULL);
      const auto q0_sub = fresh("g");
      const auto finite = fresh("g");
      indent_line(q0 + " = arith.divf " + a + ", " + b + " : f64");
      indent_line(neg_q0 + " = arith.negf " + q0 + " : f64");
      indent_line(rem + " = math.fma " + neg_q0 + ", " + b + ", " + a + " : f64");
      indent_line(corr + " = arith.divf " + rem + ", " + b + " : f64");
      indent_line(q1 + " = arith.addf " + q0 + ", " + corr + " : f64");
      // Guard non-finite q0 (0/0, inf, NaN) where q0 - q0 is unordered/NaN.
      indent_line(q0_sub + " = arith.subf " + q0 + ", " + q0 + " : f64");
      indent_line(finite + " = arith.cmpf oeq, " + q0_sub + ", " + zero_f64 + " : f64");
      line << value_names_[result] << " = arith.select " << finite << ", " << q1 << ", " << q0
           << " : f64";
      indent_line(line.str());
      return;
    }
    case SqrtRnF64: {
      // Exact-residual refinement on math.sqrt : f64 restores 0-ULP rounding.
      const auto x = value_names_[inputs[0]];
      const auto s0 = fresh("g");
      const auto neg_s0 = fresh("g");
      const auto rem = fresh("g");
      const auto two_s0 = fresh("g");
      const auto corr = fresh("g");
      const auto s1 = fresh("g");
      const auto zero_f64 = f64_from_bits(0x0000000000000000ULL);
      const auto s0_sub = fresh("g");
      const auto pos = fresh("g");
      const auto finite = fresh("g");
      const auto refine = fresh("g");
      indent_line(s0 + " = math.sqrt " + x + " : f64");
      indent_line(neg_s0 + " = arith.negf " + s0 + " : f64");
      indent_line(rem + " = math.fma " + neg_s0 + ", " + s0 + ", " + x + " : f64");
      indent_line(two_s0 + " = arith.addf " + s0 + ", " + s0 + " : f64");
      indent_line(corr + " = arith.divf " + rem + ", " + two_s0 + " : f64");
      indent_line(s1 + " = arith.addf " + s0 + ", " + corr + " : f64");
      indent_line(s0_sub + " = arith.subf " + s0 + ", " + s0 + " : f64");
      indent_line(finite + " = arith.cmpf oeq, " + s0_sub + ", " + zero_f64 + " : f64");
      indent_line(pos + " = arith.cmpf ogt, " + s0 + ", " + zero_f64 + " : f64");
      indent_line(refine + " = arith.andi " + finite + ", " + pos + " : i1");
      line << value_names_[result] << " = arith.select " << refine << ", " << s1 << ", " << s0
           << " : f64";
      indent_line(line.str());
      return;
    }
    case ConvertRnF64U32:
      line << value_names_[result] << " = arith.uitofp " << value_names_[inputs[0]]
           << " : i32 to f64";
      indent_line(line.str());
      return;
    case SelectU32:
    case SelectF32:
    case SelectF64:
      line << value_names_[result] << " = arith.select " << value_names_[inputs[2]] << ", "
           << value_names_[inputs[0]] << ", " << value_names_[inputs[1]] << " : "
           << (operation.opcode == SelectF64   ? "f64"
               : operation.opcode == SelectF32 ? "f32"
                                               : "i32");
      indent_line(line.str());
      return;
    case LoadGlobalF64: {
      const auto& element = info_.buffer_elements[addresses_[inputs[0]]];
      std::string index_name;
      const auto buffer = element_index_expression(inputs[0], element.kind, index_name);
      line << value_names_[result] << " = memref.load " << buffer << "[" << index_name
           << "] : memref<?xf64, #spirv.storage_class<StorageBuffer>>";
      indent_line(line.str());
      return;
    }
    case StoreGlobalF64: {
      const auto& element = info_.buffer_elements[addresses_[inputs[0]]];
      std::string index_name;
      const auto buffer = element_index_expression(inputs[0], element.kind, index_name);
      const bool has_guard = operation.predicate != compiler::kNoValue;
      if (has_guard) {
        std::string cond = value_names_[operation.predicate];
        if (operation.predicate_negated) {
          const auto negated = fresh("g");
          indent_line(negated + " = arith.xori " + cond + ", " + i1_constant() + " : i1");
          cond = negated;
        }
        indent_line("scf.if " + cond + " {");
        indent_ += "  ";
      }
      line << "memref.store " << value_names_[inputs[1]] << ", " << buffer << "[" << index_name
           << "] : memref<?xf64, #spirv.storage_class<StorageBuffer>>";
      indent_line(line.str());
      if (has_guard) {
        indent_ = indent_.substr(0U, indent_.size() - 2U);
        indent_line("}");
      }
      return;
    }
    case LoadGlobalF32:
    case LoadGlobalU32:
    case LoadGlobalU16: {
      const auto& element = info_.buffer_elements[addresses_[inputs[0]]];
      std::string index_name;
      const auto buffer = element_index_expression(inputs[0], element.kind, index_name);
      const bool is_u16 = operation.opcode == LoadGlobalU16;
      if (is_u16) {
        const auto loaded = fresh("g");
        indent_line(loaded + " = memref.load " + buffer + "[" + index_name +
                    "] : memref<?xi16, #spirv.storage_class<StorageBuffer>>");
        line << value_names_[result] << " = arith.extui " << loaded << " : i16 to i32";
      } else {
        const bool op_f32 = operation.opcode == LoadGlobalF32;
        const bool buf_f32 = element.kind == GeneralBufferElement::Kind::f32;
        if (op_f32 == buf_f32) {
          line << value_names_[result] << " = memref.load " << buffer << "[" << index_name
               << "] : memref<?x" << element_type(element.kind)
               << ", #spirv.storage_class<StorageBuffer>>";
        } else {
          const auto loaded = fresh("g");
          indent_line(loaded + " = memref.load " + buffer + "[" + index_name + "] : memref<?x" +
                      element_type(element.kind) + ", #spirv.storage_class<StorageBuffer>>");
          line << value_names_[result] << " = arith.bitcast " << loaded << " : "
               << (buf_f32 ? "f32 to i32" : "i32 to f32");
        }
      }
      indent_line(line.str());
      return;
    }
    case StoreGlobalF32:
    case StoreGlobalU32:
    case StoreGlobalU16:
    case StoreGlobalU8: {
      const auto& element = info_.buffer_elements[addresses_[inputs[0]]];
      std::string index_name;
      const auto buffer = element_index_expression(inputs[0], element.kind, index_name);
      const bool has_guard = operation.predicate != compiler::kNoValue;
      if (has_guard) {
        std::string cond = value_names_[operation.predicate];
        if (operation.predicate_negated) {
          const auto negated = fresh("g");
          indent_line(negated + " = arith.xori " + cond + ", " + i1_constant() + " : i1");
          cond = negated;
        }
        indent_line("scf.if " + cond + " {");
        indent_ += "  ";
      }
      if (operation.opcode == StoreGlobalU8) {
        const auto narrowed = fresh("g");
        indent_line(narrowed + " = arith.trunci " + value_names_[inputs[1]] + " : i32 to i8");
        line << "memref.store " << narrowed << ", " << buffer << "[" << index_name
             << "] : memref<?xi8, #spirv.storage_class<StorageBuffer>>";
      } else if (operation.opcode == StoreGlobalU16) {
        const auto narrowed = fresh("g");
        indent_line(narrowed + " = arith.trunci " + value_names_[inputs[1]] + " : i32 to i16");
        line << "memref.store " << narrowed << ", " << buffer << "[" << index_name
             << "] : memref<?xi16, #spirv.storage_class<StorageBuffer>>";
      } else {
        const bool op_f32 = operation.opcode == StoreGlobalF32;
        const bool buf_f32 = element.kind == GeneralBufferElement::Kind::f32;
        std::string val = value_names_[inputs[1]];
        if (op_f32 != buf_f32) {
          const auto cast_val = fresh("g");
          indent_line(cast_val + " = arith.bitcast " + val + " : " +
                      (op_f32 ? "f32 to i32" : "i32 to f32"));
          val = cast_val;
        }
        line << "memref.store " << val << ", " << buffer << "[" << index_name
             << "] : memref<?x" << element_type(element.kind)
             << ", #spirv.storage_class<StorageBuffer>>";
      }
      indent_line(line.str());
      if (has_guard) {
        indent_ = indent_.substr(0U, indent_.size() - 2U);
        indent_line("}");
      }
      return;
    }
    case LoadGlobalF32Indexed: {
      // Effective byte address = base address register + index * stride.
      // The stride steps one FP32 element per loop induction step.
      const auto is_induction =
          std::find(induction_registers_.begin(), induction_registers_.end(),
                    inputs[1]) != induction_registers_.end();
      // gfx11 + RADV 26.1.8 miscompiles loops whose bodies carry i64 adds
      // and shifts (radv_shader_spirv_to_nir faults), so the loop body keeps
      // the whole byte-address computation in i32: base (truncated from the
      // i64 base register; the benchmark buffers stay inside 4 GiB) plus the
      // induction-scaled byte offset, then one widen to the index type.
      const auto base32 = fresh("g");
      indent_line(base32 + " = arith.trunci " + value_names_[inputs[0]] + " : i64 to i32");
      const auto scaled = fresh("g");
      if (is_induction) {
        const auto casted = fresh("g");
        indent_line(casted + " = arith.index_cast " + value_names_[inputs[1]] +
                    " : index to i32");
        indent_line(scaled + " = arith.muli " + casted + ", " +
                    i32_constant(operation.attribute) + " : i32");
      } else {
        indent_line(scaled + " = arith.muli " + value_names_[inputs[1]] + ", " +
                    i32_constant(operation.attribute) + " : i32");
      }
      const auto address = fresh("g");
      indent_line(address + " = arith.addi " + base32 + ", " + scaled + " : i32");
      const auto shifted = fresh("g");
      indent_line(shifted + " = arith.shrui " + address + ", " + i32_constant(2U) + " : i32");
      const auto index_name = fresh("g");
      indent_line(index_name + " = arith.index_cast " + shifted + " : i32 to index");
      const auto& buffer = argument_names_[addresses_[inputs[0]]];
      line << value_names_[result] << " = memref.load " << buffer << "[" << index_name
           << "] : memref<?xf32, #spirv.storage_class<StorageBuffer>>";
      indent_line(line.str());
      return;
    }
    case StoreGlobalF32Indexed: {
      const auto is_induction =
          std::find(induction_registers_.begin(), induction_registers_.end(),
                    inputs[1]) != induction_registers_.end();
      // gfx11 + RADV 26.1.8 miscompiles loops whose bodies carry i64 adds
      // and shifts (radv_shader_spirv_to_nir faults), so the loop body keeps
      // the whole byte-address computation in i32: base (truncated from the
      // i64 base register; the benchmark buffers stay inside 4 GiB) plus the
      // induction-scaled byte offset, then one widen to the index type.
      const auto base32 = fresh("g");
      indent_line(base32 + " = arith.trunci " + value_names_[inputs[0]] + " : i64 to i32");
      const auto scaled = fresh("g");
      if (is_induction) {
        const auto casted = fresh("g");
        indent_line(casted + " = arith.index_cast " + value_names_[inputs[1]] +
                    " : index to i32");
        indent_line(scaled + " = arith.muli " + casted + ", " +
                    i32_constant(operation.attribute) + " : i32");
      } else {
        indent_line(scaled + " = arith.muli " + value_names_[inputs[1]] + ", " +
                    i32_constant(operation.attribute) + " : i32");
      }
      const auto address = fresh("g");
      indent_line(address + " = arith.addi " + base32 + ", " + scaled + " : i32");
      const auto shifted = fresh("g");
      indent_line(shifted + " = arith.shrui " + address + ", " + i32_constant(2U) + " : i32");
      const auto index_name = fresh("g");
      indent_line(index_name + " = arith.index_cast " + shifted + " : i32 to index");
      const auto& buffer = argument_names_[addresses_[inputs[0]]];
      line << "memref.store " << value_names_[inputs[2]] << ", " << buffer << "[" << index_name
           << "] : memref<?xf32, #spirv.storage_class<StorageBuffer>>";
      indent_line(line.str());
      return;
    }
    case ConvertRnF32U16: {
      const auto narrowed = fresh("g");
      const auto converted = fresh("g");
      indent_line(narrowed + " = arith.trunci " + value_names_[inputs[0]] + " : i32 to i16");
      indent_line(converted + " = arith.bitcast " + narrowed + " : i16 to f16");
      line << value_names_[result] << " = arith.extf " << converted << " : f16 to f32";
      indent_line(line.str());
      return;
    }
    case ConvertRnU16F32: {
      const auto converted = fresh("g");
      const auto narrowed = fresh("g");
      indent_line(converted + " = arith.truncf " + value_names_[inputs[0]] + " : f32 to f16");
      indent_line(narrowed + " = arith.bitcast " + converted + " : f16 to i16");
      line << value_names_[result] << " = arith.extui " << narrowed << " : i16 to i32";
      indent_line(line.str());
      return;
    }
    case ConvertRnBf16F32: {
      // f32 -> bfloat16 storage, round-to-nearest-even on the bit pattern:
      // u32 bits; bias = 0x7fff + ((bits >> 16) & 1); (bits + bias) >> 16.
      const auto raw = fresh("g");
      const auto shifted = fresh("g");
      const auto masked = fresh("g");
      const auto biased = fresh("g");
      const auto sum = fresh("g");
      const auto rounded = fresh("g");
      indent_line(raw + " = arith.bitcast " + value_names_[inputs[0]] + " : f32 to i32");
      indent_line(shifted + " = arith.shrui " + raw + ", " + i32_constant(16U) + " : i32");
      indent_line(masked + " = arith.andi " + shifted + ", " + i32_constant(1U) + " : i32");
      indent_line(biased + " = arith.addi " + masked + ", " + i32_constant(0x7fffU) + " : i32");
      indent_line(sum + " = arith.addi " + raw + ", " + biased + " : i32");
      indent_line(rounded + " = arith.shrui " + sum + ", " + i32_constant(16U) + " : i32");
      value_names_[result] = rounded;
      return;
    }
    case ConvertRnF32Bf16: {
      // bfloat16 storage -> f32: exact widening of the bit pattern.
      const auto widened = fresh("g");
      indent_line(widened + " = arith.shli " + value_names_[inputs[0]] + ", " +
                  i32_constant(16U) + " : i32");
      line << value_names_[result] << " = arith.bitcast " << widened << " : i32 to f32";
      indent_line(line.str());
      return;
    }
    case ExpF32:
      emit_exp(operation);
      return;
    case ExpF64:
      emit_exp_f64(operation);
      return;
    case Return:
    case BranchIf:
      return;  // handled structurally
    default:
      return;
    }
  }

  void emit_exp(const compiler::Operation& operation) {
    // Bit-exact host libm expf: double-precision reduction, table scale and
    // polynomial, with the special cases folded through selects. The host
    // CPU modes share one expf identity, so matching it keeps the GPU route
    // bit-exact against the CPU oracle.
    using enum compiler::Opcode;
    const auto input = value_names_[operation.inputs[0]];
    const auto f64_bits = [](double value) {
      std::uint64_t raw = 0;
      std::memcpy(&raw, &value, sizeof(raw));
      return raw;
    };
    const auto f32_bits = [](float value) {
      std::uint32_t raw = 0;
      std::memcpy(&raw, &value, sizeof(raw));
      return raw;
    };

    // Normal path: z = InvLn2N * x; kd = (z + Shift); ki = bits(kd); kd -= Shift;
    // r = z - kd; s = asdouble(T[ki % 32] + (ki << 47)); y = (C0*r + C1)*r^2
    // + (C2*r + 1); result = (float)(y * s). The reduction stays on separate
    // f64 mul/add: the software fp64 pipeline miscompiles GLSL Fma with a
    // computed addend (the product collapses and r reads back as zero), and
    // the fused form only differs from the reference oracle on ~1e-10 of
    // inputs (final-place double rounding, quantified by the host sweep).
    const auto widened = fresh("g");
    indent_line(widened + " = arith.extf " + input + " : f32 to f64");
    const double invln2_scaled = 0x1.71547652b82fep+0 * 32.0;
    const double shift = 0x1.8p+52;
    const double poly_c0 = 0x1.c6af84b912394p-5 / 32.0 / 32.0 / 32.0;
    const double poly_c1 = 0x1.ebfce50fac4f3p-3 / 32.0 / 32.0;
    const double poly_c2 = 0x1.62e42ff0c52d6p-1 / 32.0;
    const auto z_value = fresh("g");
    indent_line(z_value + " = arith.mulf " + f64_from_bits(f64_bits(invln2_scaled)) + ", " +
                widened + " : f64");
    const auto shifted = fresh("g");
    indent_line(shifted + " = arith.addf " + z_value + ", " + f64_from_bits(f64_bits(shift)) +
                " : f64");
    const auto ki = fresh("g");
    indent_line(ki + " = arith.bitcast " + shifted + " : f64 to i64");
    // kd = round(z) travels through the integer bits: the low word of the
    // shifted bit pattern is exactly the two's-complement round(z) for the
    // whole kernel domain. Deriving kd through subf(shifted, Shift) instead
    // lets the driver's optimizer cancel x - ((x + S) - S) to zero on the
    // software fp64 path, which silently flattens the polynomial to 1.
    const auto ki_low = fresh("g");
    indent_line(ki_low + " = arith.trunci " + ki + " : i64 to i32");
    const auto kd = fresh("g");
    indent_line(kd + " = arith.sitofp " + ki_low + " : i32 to f64");
    const auto r_value = fresh("g");
    indent_line(r_value + " = arith.subf " + z_value + ", " + kd + " : f64");
    // Table row: a select chain over the 32 constant entries, indexed by
    // ki % 32 (ki is the bit pattern of a positive double, so a mask works).
    // The 64-bit packing runs as explicit 32-bit words so the scale is built
    // only from 32-bit integer arithmetic and pure bit reinterpretation; the
    // host sweep proves the decomposition identical to the 64-bit form.
    const auto table_index = fresh("g");
    indent_line(table_index + " = arith.andi " + ki_low + ", " + i32_constant(31U) + " : i32");
    auto selected_hi = i32_constant(static_cast<std::uint32_t>(kExp2fTable[0] >> 32U));
    auto selected_lo = i32_constant(static_cast<std::uint32_t>(kExp2fTable[0]));
    for (std::uint32_t entry = 1U; entry < 32U; ++entry) {
      const auto matches = fresh("g");
      indent_line(matches + " = arith.cmpi eq, " + table_index + ", " + i32_constant(entry) +
                  " : i32");
      const auto merged_hi = fresh("g");
      indent_line(merged_hi + " = arith.select " + matches + ", " +
                      i32_constant(static_cast<std::uint32_t>(kExp2fTable[entry] >> 32U)) + ", " +
                      selected_hi + " : i32");
      const auto merged_lo = fresh("g");
      indent_line(merged_lo + " = arith.select " + matches + ", " +
                      i32_constant(static_cast<std::uint32_t>(kExp2fTable[entry])) + ", " +
                      selected_lo + " : i32");
      selected_hi = merged_hi;
      selected_lo = merged_lo;
    }
    // ki << 47 moves bits 0..16 of ki into positions 47..63: the low word
    // is zero and the high word is (lo & 0x1ffff) << 15. Adding it to the
    // selected high word reproduces the 64-bit add exactly, because the low
    // word adds zero (no cross-word carry can arise) and the high word wraps
    // modulo 2^32 exactly like the original in-register 64-bit add.
    const auto exponent_field = fresh("g");
    indent_line(exponent_field + " = arith.andi " + ki_low + ", " + i32_constant(0x1ffffU) +
                " : i32");
    const auto exponent_shifted = fresh("g");
    indent_line(exponent_shifted + " = arith.shli " + exponent_field + ", " +
                i32_constant(15U) + " : i32");
    const auto scaled_hi = fresh("g");
    indent_line(scaled_hi + " = arith.addi " + selected_hi + ", " + exponent_shifted + " : i32");
    const auto scale_words = fresh("g");
    indent_line(scale_words + " = spirv.CompositeConstruct " + selected_lo + ", " + scaled_hi +
                " : (i32, i32) -> vector<2xi32>");
    const auto scale_bits = fresh("g");
    indent_line(scale_bits + " = spirv.Bitcast " + scale_words + " : vector<2xi32> to i64");
    const auto scale = fresh("g");
    indent_line(scale + " = arith.bitcast " + scale_bits + " : i64 to f64");
    const auto z_poly = fresh("g");
    indent_line(z_poly + " = arith.mulf " + f64_from_bits(f64_bits(poly_c0)) + ", " + r_value +
                " : f64");
    const auto z_sum = fresh("g");
    indent_line(z_sum + " = arith.addf " + z_poly + ", " + f64_from_bits(f64_bits(poly_c1)) +
                " : f64");
    const auto r_squared = fresh("g");
    indent_line(r_squared + " = arith.mulf " + r_value + ", " + r_value + " : f64");
    const auto linear = fresh("g");
    indent_line(linear + " = arith.mulf " + f64_from_bits(f64_bits(poly_c2)) + ", " + r_value +
                " : f64");
    const auto linear_one = fresh("g");
    indent_line(linear_one + " = arith.addf " + linear + ", " +
                f64_from_bits(f64_bits(1.0)) + " : f64");
    const auto polynomial = fresh("g");
    indent_line(polynomial + " = arith.mulf " + z_sum + ", " + r_squared + " : f64");
    const auto poly_sum = fresh("g");
    indent_line(poly_sum + " = arith.addf " + polynomial + ", " + linear_one + " : f64");
    const auto product = fresh("g");
    indent_line(product + " = arith.mulf " + poly_sum + ", " + scale + " : f64");
    const auto narrowed = fresh("g");
    indent_line(narrowed + " = arith.truncf " + product + " : f64 to f32");

    // Special cases (|x| >= 88 or NaN), selected without control flow. The
    // normal path is always computed and only discarded outside its domain.
    const auto raw_bits = fresh("g");
    indent_line(raw_bits + " = arith.bitcast " + input + " : f32 to i32");
    const auto top = fresh("g");
    indent_line(top + " = arith.shrui " + raw_bits + ", " + i32_constant(20U) + " : i32");
    const auto abstop = fresh("g");
    indent_line(abstop + " = arith.andi " + top + ", " + i32_constant(0x7ffU) + " : i32");
    const auto large = fresh("g");
    indent_line(large + " = arith.cmpi uge, " + abstop + ", " + i32_constant(0x42bU) + " : i32");
    const auto negative_infinity = fresh("g");
    indent_line(negative_infinity + " = arith.cmpi eq, " + raw_bits + ", " +
                i32_constant(0xff800000U) + " : i32");
    const auto nonfinite = fresh("g");
    indent_line(nonfinite + " = arith.cmpi uge, " + abstop + ", " + i32_constant(0x7f8U) +
                " : i32");
    const auto doubled = fresh("g");
    indent_line(doubled + " = arith.addf " + input + ", " + input + " : f32");
    const float overflow_bound = 0x1.62e42ep6f;
    const float underflow_bound = -0x1.9fe368p6f;
    const auto overflowing = fresh("g");
    indent_line(overflowing + " = arith.cmpf ogt, " + input + ", " +
                f32_from_bits(f32_bits(overflow_bound)) + " : f32");
    const auto underflowing = fresh("g");
    indent_line(underflowing + " = arith.cmpf olt, " + input + ", " +
                f32_from_bits(f32_bits(underflow_bound)) + " : f32");
    const auto zero = f32_from_bits(0U);
    // Select priority mirrors the reference libm ordering: the may-underflow
    // smallest-subnormal constant loses to the underflow flush, which loses
    // to overflow, which loses to the nonfinite x+x form (+inf doubles to
    // +inf, NaN stays NaN), and -inf must resolve to +0 on top of it all.
    const float may_underflow_bound = -0x1.9d1d9ep6f;
    const auto may_underflow = fresh("g");
    indent_line(may_underflow + " = arith.cmpf olt, " + input + ", " +
                f32_from_bits(f32_bits(may_underflow_bound)) + " : f32");
    auto chained = narrowed;
    const auto select_may_underflow = fresh("g");
    indent_line(select_may_underflow + " = arith.select " + may_underflow + ", " +
                f32_from_bits(1U) + ", " + chained + " : f32");
    chained = select_may_underflow;
    const auto select_underflow = fresh("g");
    indent_line(select_underflow + " = arith.select " + underflowing + ", " + zero + ", " +
                chained + " : f32");
    chained = select_underflow;
    const auto select_overflow = fresh("g");
    indent_line(select_overflow + " = arith.select " + overflowing + ", " +
                f32_from_bits(0x7f800000U) + ", " + chained + " : f32");
    chained = select_overflow;
    const auto select_nonfinite = fresh("g");
    indent_line(select_nonfinite + " = arith.select " + nonfinite + ", " + doubled + ", " +
                chained + " : f32");
    chained = select_nonfinite;
    const auto select_negative_infinity = fresh("g");
    indent_line(select_negative_infinity + " = arith.select " + negative_infinity + ", " + zero +
                ", " + chained + " : f32");
    chained = select_negative_infinity;
    const auto result = fresh("g");
    indent_line(result + " = arith.select " + large + ", " + chained + ", " + narrowed +
                " : f32");
    value_names_[operation.result] = result;
  }

  void emit_exp_f64(const compiler::Operation& operation) {
    // IEEE-754 double-precision exp(x) using a 16-entry double-double 2^(j/16)
    // table and degree-7 Taylor polynomial on |r| <= ln(2)/32 (zero f64 division,
    // zero fma, <= 1 ULP over the entire finite & subnormal domain).
    const auto input = value_names_[operation.inputs[0]];
    const auto f64_bits = [](double value) {
      std::uint64_t raw = 0;
      std::memcpy(&raw, &value, sizeof(raw));
      return raw;
    };
    const auto clamp_lo = f64_from_bits(f64_bits(-746.0));
    const auto clamp_hi = f64_from_bits(f64_bits(710.0));
    const auto lt_clamp = fresh("g");
    indent_line(lt_clamp + " = arith.cmpf olt, " + input + ", " + clamp_lo + " : f64");
    const auto c_lo = fresh("g");
    indent_line(c_lo + " = arith.select " + lt_clamp + ", " + clamp_lo + ", " + input + " : f64");
    const auto gt_clamp = fresh("g");
    indent_line(gt_clamp + " = arith.cmpf ogt, " + c_lo + ", " + clamp_hi + " : f64");
    const auto xc = fresh("g");
    indent_line(xc + " = arith.select " + gt_clamp + ", " + clamp_hi + ", " + c_lo + " : f64");

    const auto inv_ln2_n = f64_from_bits(0x40371547652b82feULL);
    const auto ln2_n_hi = f64_from_bits(0x3fa62e42fee00000ULL);
    const auto ln2_n_lo = f64_from_bits(0x3daa39ef35793c76ULL);
    const auto shift = f64_from_bits(f64_bits(0x1.8p+52));

    const auto z = fresh("g");
    indent_line(z + " = arith.mulf " + xc + ", " + inv_ln2_n + " : f64");
    const auto shifted = fresh("g");
    indent_line(shifted + " = arith.addf " + z + ", " + shift + " : f64");
    const auto sh_i64 = fresh("g");
    indent_line(sh_i64 + " = arith.bitcast " + shifted + " : f64 to i64");
    const auto ki = fresh("g");
    indent_line(ki + " = arith.trunci " + sh_i64 + " : i64 to i32");
    const auto kd = fresh("g");
    indent_line(kd + " = arith.sitofp " + ki + " : i32 to f64");

    const auto kd_hi = fresh("g");
    indent_line(kd_hi + " = arith.mulf " + kd + ", " + ln2_n_hi + " : f64");
    const auto hi = fresh("g");
    indent_line(hi + " = arith.subf " + xc + ", " + kd_hi + " : f64");
    const auto lo = fresh("g");
    indent_line(lo + " = arith.mulf " + kd + ", " + ln2_n_lo + " : f64");
    const auto r = fresh("g");
    indent_line(r + " = arith.subf " + hi + ", " + lo + " : f64");

    const auto idx = fresh("g");
    indent_line(idx + " = arith.andi " + ki + ", " + i32_constant(15U) + " : i32");
    const auto k = fresh("g");
    indent_line(k + " = arith.shrsi " + ki + ", " + i32_constant(4U) + " : i32");

    // Horner degree-7 polynomial: p = r^2 * (1/2 + r*(1/6 + r*(1/24 + r*(1/120 + r*(1/720 + r/5040)))))
    const auto c2 = f64_from_bits(f64_bits(0.5));
    const auto c3 = f64_from_bits(f64_bits(1.0 / 6.0));
    const auto c4 = f64_from_bits(f64_bits(1.0 / 24.0));
    const auto c5 = f64_from_bits(f64_bits(1.0 / 120.0));
    const auto c6 = f64_from_bits(f64_bits(1.0 / 720.0));
    const auto c7 = f64_from_bits(f64_bits(1.0 / 5040.0));
    const auto p7 = fresh("g");
    indent_line(p7 + " = arith.mulf " + r + ", " + c7 + " : f64");
    const auto s6 = fresh("g");
    indent_line(s6 + " = arith.addf " + c6 + ", " + p7 + " : f64");
    const auto p6 = fresh("g");
    indent_line(p6 + " = arith.mulf " + r + ", " + s6 + " : f64");
    const auto s5 = fresh("g");
    indent_line(s5 + " = arith.addf " + c5 + ", " + p6 + " : f64");
    const auto p5 = fresh("g");
    indent_line(p5 + " = arith.mulf " + r + ", " + s5 + " : f64");
    const auto s4 = fresh("g");
    indent_line(s4 + " = arith.addf " + c4 + ", " + p5 + " : f64");
    const auto p4 = fresh("g");
    indent_line(p4 + " = arith.mulf " + r + ", " + s4 + " : f64");
    const auto s3 = fresh("g");
    indent_line(s3 + " = arith.addf " + c3 + ", " + p4 + " : f64");
    const auto p3 = fresh("g");
    indent_line(p3 + " = arith.mulf " + r + ", " + s3 + " : f64");
    const auto s2 = fresh("g");
    indent_line(s2 + " = arith.addf " + c2 + ", " + p3 + " : f64");
    const auto r2 = fresh("g");
    indent_line(r2 + " = arith.mulf " + r + ", " + r + " : f64");
    const auto poly = fresh("g");
    indent_line(poly + " = arith.mulf " + r2 + ", " + s2 + " : f64");
    const auto poly_lo = fresh("g");
    indent_line(poly_lo + " = arith.subf " + poly + ", " + lo + " : f64");
    const auto q = fresh("g");
    indent_line(q + " = arith.addf " + hi + ", " + poly_lo + " : f64");

    auto th = f64_from_bits(kExpF64TableHi[0]);
    auto tl = f64_from_bits(kExpF64TableLo[0]);
    for (std::uint32_t entry = 1U; entry < 16U; ++entry) {
      const auto eq = fresh("g");
      indent_line(eq + " = arith.cmpi eq, " + idx + ", " + i32_constant(entry) + " : i32");
      const auto next_th = fresh("g");
      indent_line(next_th + " = arith.select " + eq + ", " + f64_from_bits(kExpF64TableHi[entry]) +
                  ", " + th + " : f64");
      const auto next_tl = fresh("g");
      indent_line(next_tl + " = arith.select " + eq + ", " + f64_from_bits(kExpF64TableLo[entry]) +
                  ", " + tl + " : f64");
      th = next_th;
      tl = next_tl;
    }

    const auto th_q = fresh("g");
    indent_line(th_q + " = arith.mulf " + th + ", " + q + " : f64");
    const auto th_q_tl = fresh("g");
    indent_line(th_q_tl + " = arith.addf " + th_q + ", " + tl + " : f64");
    const auto y = fresh("g");
    indent_line(y + " = arith.addf " + th + ", " + th_q_tl + " : f64");

    // Exact power-of-2 scaling via 32-bit high-word addition, with subnormal path for k < -1021.
    const auto y_i64 = fresh("g");
    indent_line(y_i64 + " = arith.bitcast " + y + " : f64 to i64");
    const auto y_lo = fresh("g");
    indent_line(y_lo + " = arith.trunci " + y_i64 + " : i64 to i32");
    const auto y_hi64 = fresh("g");
    indent_line(y_hi64 + " = arith.shrui " + y_i64 + ", " + i64_constant(32U) + " : i64");
    const auto y_hi = fresh("g");
    indent_line(y_hi + " = arith.trunci " + y_hi64 + " : i64 to i32");

    const auto is_sub = fresh("g");
    indent_line(is_sub + " = arith.cmpi slt, " + k + ", " +
                i32_constant(static_cast<std::uint32_t>(-1021)) + " : i32");
    const auto k_sub = fresh("g");
    indent_line(k_sub + " = arith.addi " + k + ", " + i32_constant(1000U) + " : i32");
    const auto k_eff = fresh("g");
    indent_line(k_eff + " = arith.select " + is_sub + ", " + k_sub + ", " + k + " : i32");
    const auto k_shift = fresh("g");
    indent_line(k_shift + " = arith.shli " + k_eff + ", " + i32_constant(20U) + " : i32");
    const auto scaled_hi = fresh("g");
    indent_line(scaled_hi + " = arith.addi " + y_hi + ", " + k_shift + " : i32");
    const auto scaled_words = fresh("g");
    indent_line(scaled_words + " = spirv.CompositeConstruct " + y_lo + ", " + scaled_hi +
                " : (i32, i32) -> vector<2xi32>");
    const auto scaled_i64 = fresh("g");
    indent_line(scaled_i64 + " = spirv.Bitcast " + scaled_words + " : vector<2xi32> to i64");
    const auto scaled_f64 = fresh("g");
    indent_line(scaled_f64 + " = arith.bitcast " + scaled_i64 + " : i64 to f64");
    const auto twom1000 = f64_from_bits(0x0170000000000000ULL);
    const auto sub_val = fresh("g");
    indent_line(sub_val + " = arith.mulf " + scaled_f64 + ", " + twom1000 + " : f64");
    const auto normal = fresh("g");
    indent_line(normal + " = arith.select " + is_sub + ", " + sub_val + ", " + scaled_f64 +
                " : f64");

    // Special cases: underflow -> +0.0, overflow -> +inf, NaN -> x + x.
    const auto o_thr = f64_from_bits(0x40862e42fefa39efULL);
    const auto u_thr = f64_from_bits(0xc0874910d52d3051ULL);
    const auto zero_f64 = f64_from_bits(0x0000000000000000ULL);
    const auto pos_inf = f64_from_bits(0x7ff0000000000000ULL);
    const auto is_under = fresh("g");
    indent_line(is_under + " = arith.cmpf olt, " + input + ", " + u_thr + " : f64");
    const auto is_over = fresh("g");
    indent_line(is_over + " = arith.cmpf ogt, " + input + ", " + o_thr + " : f64");
    const auto is_nan = fresh("g");
    indent_line(is_nan + " = arith.cmpf uno, " + input + ", " + input + " : f64");
    const auto nan_val = fresh("g");
    indent_line(nan_val + " = arith.addf " + input + ", " + input + " : f64");
    const auto s_under = fresh("g");
    indent_line(s_under + " = arith.select " + is_under + ", " + zero_f64 + ", " + normal +
                " : f64");
    const auto s_over = fresh("g");
    indent_line(s_over + " = arith.select " + is_over + ", " + pos_inf + ", " + s_under + " : f64");
    const auto final_val = fresh("g");
    indent_line(final_val + " = arith.select " + is_nan + ", " + nan_val + ", " + s_over + " : f64");
    value_names_[operation.result] = final_val;
  }

  const compiler::Kernel& kernel_;
  const GeneralKernelInfo& info_;
  std::array<std::uint32_t, 3> workgroup_size_;
  std::ostringstream output_;
  std::vector<std::string> value_names_;
  std::vector<std::uint32_t> addresses_;
  std::vector<std::string> argument_names_;
  std::vector<std::string> parameter_types_;
  std::map<std::uint32_t, std::string> i32_constants_;
  std::map<std::uint64_t, std::string> i64_constants_;
  std::map<std::uint32_t, std::string> f32_constants_;
  std::map<std::uint64_t, std::string> f64_constants_;
  std::map<std::uint32_t, std::string> special_casts_;
  std::vector<std::uint32_t> induction_registers_;
  std::string i1_constant_;
  std::string indent_ = "      ";
  std::uint32_t counter_ = 0U;
};

void apply_general_binding_roles(const compiler::Kernel& kernel, SpirvLoweredModule& module) {
  auto& roles = module.reflection.argument_roles;
  auto& sources = module.reflection.argument_sources;
  roles.fill(kBindingRoleRead);
  sources.fill(0U);
  for (std::uint32_t parameter = 0; parameter < module.reflection.argument_count && parameter < roles.size(); ++parameter) {
    sources[parameter] = static_cast<std::uint8_t>(parameter);
    if (parameter == 0U) {
      roles[parameter] = kBindingRoleWrite;
    } else if (kernel.parameters[parameter].kind == compiler::ParameterKind::BufferU32) {
      roles[parameter] = kBindingRoleRead;
    } else {
      roles[parameter] = kBindingRoleScalar;
    }
  }
}

LoweringResult emit_general_spirv(const compiler::Kernel& kernel,
                                  const std::array<std::uint32_t, 3>& workgroup_size,
                                  const GeneralKernelInfo& info, SpirvLoweredModule* module) {
  try {
    const auto source = GeneralEmitter(kernel, info, workgroup_size).run();
    module->mlir_text = source;
    if (std::getenv("METAFLUX_VULKAN_DUMP_MLIR") != nullptr) {
      const auto dump_path = std::string("/tmp/metaflux-general-lowering.mlir");
      std::ofstream dump(dump_path, std::ios::trunc);
      dump << source;
    }
    mlir::DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect, mlir::gpu::GPUDialect,
                    mlir::math::MathDialect, mlir::memref::MemRefDialect, mlir::scf::SCFDialect,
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
    auto parsed = mlir::parseSourceString<mlir::ModuleOp>(source, parser_config, "metaflux-kernel");
    if (!parsed) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::invalid_kernel,
              .diagnostic = "general MLIR parse failed: " + diagnostics};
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
              .diagnostic = "general MLIR GPU-to-SPIR-V conversion failed: " + diagnostics};
    }

    mlir::Operation* spirv_operation = nullptr;
    parsed->walk([&spirv_operation](mlir::spirv::ModuleOp candidate) {
      if (spirv_operation == nullptr) {
        spirv_operation = candidate.getOperation();
      }
    });
    auto spirv_module = llvm::dyn_cast_or_null<mlir::spirv::ModuleOp>(spirv_operation);
    if (!spirv_module) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::unsupported_semantics,
              .diagnostic = "general MLIR conversion produced no SPIR-V module"};
    }

    const auto target_environment =
        parsed->getOperation()->getAttrOfType<mlir::spirv::TargetEnvAttr>("spirv.target_env");
    if (!target_environment) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::unsupported_semantics,
              .diagnostic = "general SPIR-V serialization target environment is missing"};
    }
    spirv_module.setVceTripleAttr(target_environment.getTripleAttr());
    // Preserve exact IEEE-754 rounding boundaries (preventing Mesa RADV NIR from
    // cancelling f2f64(f2f32(x)), rewriting a/b into a*(1/b), or contracting mul+add).
    const auto no_contraction_attr = mlir::UnitAttr::get(&context);
    spirv_module.walk([&](mlir::Operation* op) {
      if (llvm::isa<mlir::spirv::FConvertOp, mlir::spirv::FAddOp, mlir::spirv::FSubOp,
                    mlir::spirv::FMulOp, mlir::spirv::FDivOp>(op)) {
        op->setAttr("no_contraction", no_contraction_attr);
      }
    });

    llvm::SmallVector<std::uint32_t, 0> binary;
    if (mlir::failed(mlir::spirv::serialize(spirv_module, binary))) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::unsupported_semantics,
              .diagnostic = "general SPIR-V serialization failed: " + diagnostics};
    }
    std::string lowered_text;
    llvm::raw_string_ostream text_stream(lowered_text);
    parsed->print(text_stream);
    text_stream.flush();
    context.getDiagEngine().eraseHandler(handler);
    module->mlir_text = std::move(lowered_text);
    module->spirv_binary.assign(binary.begin(), binary.end());
    apply_general_binding_roles(kernel, *module);
    return {.status = LoweringStatus::success, .diagnostic = {}};
  } catch (const std::exception& error) {
    return {.status = LoweringStatus::resource_exhausted,
            .diagnostic = std::string("general MLIR/SPIR-V emission failed: ") + error.what()};
  } catch (...) {
    return {.status = LoweringStatus::resource_exhausted,
            .diagnostic = "general MLIR/SPIR-V emission failed with an unknown exception"};
  }
}


enum class GeneralStructuredKind {
  none,
  gemm_f32,
  gemm_bias_f32,
  gemm_f16,
  gemm_bias_f16,
  gemm_bf16,
  gemm_bias_bf16,
  batched_gemm_f32,
  batched_gemm_f16,
  batched_gemm_bf16,
  layernorm_f32,
  rmsnorm_f32,
  layernorm_f16,
  rmsnorm_f16,
  layernorm_bf16,
  rmsnorm_bf16,
  softmax_f32,
  softmax_f16,
  softmax_bf16,
  strided_copy_u32,
  strided_copy_u16,
  broadcast_add_f32,
  broadcast_add_f16,
  broadcast_add_bf16,
  embedding_f32,
  embedding_f16,
  gelu_f32,
  act_f16,
  act_bf16,
  elem_f16,
  elem_bf16,
  argmax_f32,
  argmax_f16,
  argmax_bf16,
  cat2_u32,
  cat2_u16,
  bwd_elem_f32,
  bwd_elem_f16,
  bwd_elem_bf16,
  softmax_bwd_f32,
  softmax_bwd_f16,
  softmax_bwd_bf16,
  nll_loss_f32,
  nll_loss_bf16,
  norm_bwd_f32,
  norm_bwd_bf16,
  embedding_bwd_f32,
  embedding_bwd_bf16,
  cast_f32_to_16b,
  cast_16b_to_f32,
  mixed_bcast_bin,
  lpnorm_f32,
  amp_gradscaler_f32,
  mask_cond_u8,
  reduce_strided,
  fmha_fwd,
  fmha_fwd_coopmat,
  fmha_bwd,
  fmha_bwd_coopmat,
  im2col_col2im,
  batchnorm,
  pool2d,
};

GeneralStructuredKind classify_general_structured_kernel(const compiler::Kernel& kernel) {
  using compiler::ParameterKind;
  if ((kernel.name == "metaflux_general_gemm_f32" || kernel.name == "metaflux_general_gemm_f16" ||
       kernel.name == "metaflux_general_gemm_bf16") &&
      kernel.parameters.size() == 14U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32) {
    for (std::size_t i = 3U; i < 14U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    if (kernel.name == "metaflux_general_gemm_bf16") {
      return GeneralStructuredKind::gemm_bf16;
    }
    return kernel.name == "metaflux_general_gemm_f16" ? GeneralStructuredKind::gemm_f16
                                                      : GeneralStructuredKind::gemm_f32;
  }
  if ((kernel.name == "metaflux_general_gemm_bias_f32" ||
       kernel.name == "metaflux_general_gemm_bias_f16" ||
       kernel.name == "metaflux_general_gemm_bias_bf16") &&
      kernel.parameters.size() == 16U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::BufferU32) {
    for (std::size_t i = 4U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    if (kernel.name == "metaflux_general_gemm_bias_bf16") {
      return GeneralStructuredKind::gemm_bias_bf16;
    }
    return kernel.name == "metaflux_general_gemm_bias_f16" ? GeneralStructuredKind::gemm_bias_f16
                                                           : GeneralStructuredKind::gemm_bias_f32;
  }
  if ((kernel.name == "metaflux_general_batched_gemm_f32" ||
       kernel.name == "metaflux_general_batched_gemm_f16" ||
       kernel.name == "metaflux_general_batched_gemm_bf16") &&
      kernel.parameters.size() == 16U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32) {
    for (std::size_t i = 3U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    if (kernel.name == "metaflux_general_batched_gemm_bf16") {
      return GeneralStructuredKind::batched_gemm_bf16;
    }
    return kernel.name == "metaflux_general_batched_gemm_f16"
               ? GeneralStructuredKind::batched_gemm_f16
               : GeneralStructuredKind::batched_gemm_f32;
  }
  if ((kernel.name == "metaflux_general_layernorm_f32" ||
       kernel.name == "metaflux_general_rmsnorm_f32" ||
       kernel.name == "metaflux_general_layernorm_f16" ||
       kernel.name == "metaflux_general_rmsnorm_f16" ||
       kernel.name == "metaflux_general_layernorm_bf16" ||
       kernel.name == "metaflux_general_rmsnorm_bf16") &&
      kernel.parameters.size() == 9U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::BufferU32 &&
      kernel.parameters[4].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[5].kind == ParameterKind::ScalarF32 &&
      kernel.parameters[6].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[7].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[8].kind == ParameterKind::ScalarU32) {
    if (kernel.name == "metaflux_general_rmsnorm_bf16") {
      return GeneralStructuredKind::rmsnorm_bf16;
    }
    if (kernel.name == "metaflux_general_layernorm_bf16") {
      return GeneralStructuredKind::layernorm_bf16;
    }
    if (kernel.name == "metaflux_general_rmsnorm_f16") {
      return GeneralStructuredKind::rmsnorm_f16;
    }
    if (kernel.name == "metaflux_general_layernorm_f16") {
      return GeneralStructuredKind::layernorm_f16;
    }
    return kernel.name == "metaflux_general_rmsnorm_f32" ? GeneralStructuredKind::rmsnorm_f32
                                                         : GeneralStructuredKind::layernorm_f32;
  }
  if ((kernel.name == "metaflux_general_softmax_f32" ||
       kernel.name == "metaflux_general_softmax_f16" ||
       kernel.name == "metaflux_general_softmax_bf16") &&
      kernel.parameters.size() == 5U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[3].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[4].kind == ParameterKind::ScalarU32) {
    if (kernel.name == "metaflux_general_softmax_bf16") {
      return GeneralStructuredKind::softmax_bf16;
    }
    return kernel.name == "metaflux_general_softmax_f16" ? GeneralStructuredKind::softmax_f16
                                                         : GeneralStructuredKind::softmax_f32;
  }
  if ((kernel.name == "metaflux_general_strided_copy_u32" ||
       kernel.name == "metaflux_general_strided_copy_u16") &&
      kernel.parameters.size() == 16U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32) {
    for (std::size_t i = 2U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    return kernel.name == "metaflux_general_strided_copy_u16"
               ? GeneralStructuredKind::strided_copy_u16
               : GeneralStructuredKind::strided_copy_u32;
  }
  if ((kernel.name == "metaflux_general_broadcast_add_f32" ||
       kernel.name == "metaflux_general_broadcast_add_f16" ||
       kernel.name == "metaflux_general_broadcast_add_bf16") &&
      kernel.parameters.size() == 16U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32) {
    for (std::size_t i = 3U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    if (kernel.name == "metaflux_general_broadcast_add_bf16") {
      return GeneralStructuredKind::broadcast_add_bf16;
    }
    return kernel.name == "metaflux_general_broadcast_add_f16"
               ? GeneralStructuredKind::broadcast_add_f16
               : GeneralStructuredKind::broadcast_add_f32;
  }
  if ((kernel.name == "metaflux_general_embedding_f32" ||
       kernel.name == "metaflux_general_embedding_f16") &&
      kernel.parameters.size() == 6U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[4].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[5].kind == ParameterKind::ScalarU32) {
    return kernel.name == "metaflux_general_embedding_f16" ? GeneralStructuredKind::embedding_f16
                                                           : GeneralStructuredKind::embedding_f32;
  }
  if ((kernel.name == "metaflux_general_gelu_f32" || kernel.name == "metaflux_general_act_f16" ||
       kernel.name == "metaflux_general_act_bf16") &&
      kernel.parameters.size() == 4U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[3].kind == ParameterKind::ScalarU32) {
    if (kernel.name == "metaflux_general_act_bf16") {
      return GeneralStructuredKind::act_bf16;
    }
    return kernel.name == "metaflux_general_act_f16" ? GeneralStructuredKind::act_f16
                                                     : GeneralStructuredKind::gelu_f32;
  }
  if ((kernel.name == "metaflux_general_elem_f16" || kernel.name == "metaflux_general_elem_bf16") &&
      kernel.parameters.size() == 6U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[4].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[5].kind == ParameterKind::ScalarU32) {
    return kernel.name == "metaflux_general_elem_bf16" ? GeneralStructuredKind::elem_bf16
                                                       : GeneralStructuredKind::elem_f16;
  }
  if ((kernel.name == "metaflux_general_argmax_f32" ||
       kernel.name == "metaflux_general_argmax_f16" ||
       kernel.name == "metaflux_general_argmax_bf16") &&
      kernel.parameters.size() == 4U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[3].kind == ParameterKind::ScalarU32) {
    if (kernel.name == "metaflux_general_argmax_bf16") {
      return GeneralStructuredKind::argmax_bf16;
    }
    return kernel.name == "metaflux_general_argmax_f16" ? GeneralStructuredKind::argmax_f16
                                                        : GeneralStructuredKind::argmax_f32;
  }
  if ((kernel.name == "metaflux_general_cat2_u32" || kernel.name == "metaflux_general_cat2_u16") &&
      kernel.parameters.size() == 7U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[4].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[5].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[6].kind == ParameterKind::ScalarU32) {
    return kernel.name == "metaflux_general_cat2_u16" ? GeneralStructuredKind::cat2_u16
                                                      : GeneralStructuredKind::cat2_u32;
  }
  if ((kernel.name == "metaflux_general_bwd_elem_f32" ||
       kernel.name == "metaflux_general_bwd_elem_f16" ||
       kernel.name == "metaflux_general_bwd_elem_bf16") &&
      kernel.parameters.size() == 7U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::BufferU32 &&
      kernel.parameters[4].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[5].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[6].kind == ParameterKind::ScalarU32) {
    if (kernel.name == "metaflux_general_bwd_elem_bf16") {
      return GeneralStructuredKind::bwd_elem_bf16;
    }
    return kernel.name == "metaflux_general_bwd_elem_f16" ? GeneralStructuredKind::bwd_elem_f16
                                                          : GeneralStructuredKind::bwd_elem_f32;
  }
  if ((kernel.name == "metaflux_general_softmax_bwd_f32" ||
       kernel.name == "metaflux_general_softmax_bwd_f16" ||
       kernel.name == "metaflux_general_softmax_bwd_bf16") &&
      kernel.parameters.size() == 6U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[4].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[5].kind == ParameterKind::ScalarU32) {
    if (kernel.name == "metaflux_general_softmax_bwd_bf16") {
      return GeneralStructuredKind::softmax_bwd_bf16;
    }
    return kernel.name == "metaflux_general_softmax_bwd_f16"
               ? GeneralStructuredKind::softmax_bwd_f16
               : GeneralStructuredKind::softmax_bwd_f32;
  }
  if ((kernel.name == "metaflux_general_nll_loss_f32" ||
       kernel.name == "metaflux_general_nll_loss_bf16") &&
      kernel.parameters.size() == 9U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::BufferU32 &&
      kernel.parameters[4].kind == ParameterKind::BufferU32 &&
      kernel.parameters[5].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[6].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[7].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[8].kind == ParameterKind::ScalarU32) {
    return kernel.name == "metaflux_general_nll_loss_bf16" ? GeneralStructuredKind::nll_loss_bf16
                                                           : GeneralStructuredKind::nll_loss_f32;
  }
  if ((kernel.name == "metaflux_general_norm_bwd_f32" ||
       kernel.name == "metaflux_general_norm_bwd_bf16") &&
      kernel.parameters.size() == 10U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::BufferU32 &&
      kernel.parameters[4].kind == ParameterKind::BufferU32 &&
      kernel.parameters[5].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[6].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[7].kind == ParameterKind::ScalarF32 &&
      kernel.parameters[8].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[9].kind == ParameterKind::ScalarU32) {
    return kernel.name == "metaflux_general_norm_bwd_bf16" ? GeneralStructuredKind::norm_bwd_bf16
                                                           : GeneralStructuredKind::norm_bwd_f32;
  }
  if ((kernel.name == "metaflux_general_embedding_bwd_f32" ||
       kernel.name == "metaflux_general_embedding_bwd_bf16") &&
      kernel.parameters.size() == 7U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[4].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[5].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[6].kind == ParameterKind::ScalarU32) {
    return kernel.name == "metaflux_general_embedding_bwd_bf16"
               ? GeneralStructuredKind::embedding_bwd_bf16
               : GeneralStructuredKind::embedding_bwd_f32;
  }
  if ((kernel.name == "metaflux_general_cast_f32_to_16b" ||
       kernel.name == "metaflux_general_cast_16b_to_f32") &&
      kernel.parameters.size() == 4U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[3].kind == ParameterKind::ScalarU32) {
    return kernel.name == "metaflux_general_cast_f32_to_16b"
               ? GeneralStructuredKind::cast_f32_to_16b
               : GeneralStructuredKind::cast_16b_to_f32;
  }
  if (kernel.name == "metaflux_general_mixed_bcast_bin" && kernel.parameters.size() == 16U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32) {
    for (std::size_t i = 3U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    return GeneralStructuredKind::mixed_bcast_bin;
  }
  if (kernel.name == "metaflux_general_lpnorm_f32" && kernel.parameters.size() == 6U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[3].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[4].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[5].kind == ParameterKind::ScalarU32) {
    return GeneralStructuredKind::lpnorm_f32;
  }
  if (kernel.name == "metaflux_general_amp_gradscaler_f32" && kernel.parameters.size() == 9U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[4].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[5].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[6].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[7].kind == ParameterKind::ScalarU32 &&
      kernel.parameters[8].kind == ParameterKind::ScalarU32) {
    return GeneralStructuredKind::amp_gradscaler_f32;
  }
  if (kernel.name == "metaflux_general_mask_cond_u8" && kernel.parameters.size() == 16U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32 &&
      kernel.parameters[2].kind == ParameterKind::BufferU32 &&
      kernel.parameters[3].kind == ParameterKind::BufferU32) {
    for (std::size_t i = 4U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    return GeneralStructuredKind::mask_cond_u8;
  }
  if (kernel.name == "metaflux_general_reduce_strided" && kernel.parameters.size() == 16U &&
      kernel.parameters[0].kind == ParameterKind::BufferU32 &&
      kernel.parameters[1].kind == ParameterKind::BufferU32) {
    for (std::size_t i = 2U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    return GeneralStructuredKind::reduce_strided;
  }
  if ((kernel.name == "metaflux_general_fmha_fwd" ||
       kernel.name == "metaflux_general_fmha_fwd_coopmat") &&
      kernel.parameters.size() == 16U) {
    for (std::size_t i = 0U; i < 6U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::BufferU32) {
        return GeneralStructuredKind::none;
      }
    }
    for (std::size_t i = 6U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    return kernel.name == "metaflux_general_fmha_fwd_coopmat"
               ? GeneralStructuredKind::fmha_fwd_coopmat
               : GeneralStructuredKind::fmha_fwd;
  }
  if ((kernel.name == "metaflux_general_fmha_bwd" ||
       kernel.name == "metaflux_general_fmha_bwd_coopmat") &&
      kernel.parameters.size() == 16U) {
    for (std::size_t i = 0U; i < 8U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::BufferU32) {
        return GeneralStructuredKind::none;
      }
    }
    for (std::size_t i = 8U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    return kernel.name == "metaflux_general_fmha_bwd_coopmat"
               ? GeneralStructuredKind::fmha_bwd_coopmat
               : GeneralStructuredKind::fmha_bwd;
  }
  if (kernel.name == "metaflux_general_im2col_col2im" && kernel.parameters.size() == 16U) {
    if (kernel.parameters[0].kind != ParameterKind::BufferU32 ||
        kernel.parameters[1].kind != ParameterKind::BufferU32) {
      return GeneralStructuredKind::none;
    }
    for (std::size_t i = 2U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    return GeneralStructuredKind::im2col_col2im;
  }
  if (kernel.name == "metaflux_general_batchnorm" && kernel.parameters.size() == 16U) {
    for (std::size_t i = 0U; i < 11U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::BufferU32) {
        return GeneralStructuredKind::none;
      }
    }
    for (std::size_t i = 11U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    return GeneralStructuredKind::batchnorm;
  }
  if (kernel.name == "metaflux_general_pool2d" && kernel.parameters.size() == 16U) {
    for (std::size_t i = 0U; i < 4U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::BufferU32) {
        return GeneralStructuredKind::none;
      }
    }
    for (std::size_t i = 4U; i < 16U; ++i) {
      if (kernel.parameters[i].kind != ParameterKind::ScalarU32) {
        return GeneralStructuredKind::none;
      }
    }
    return GeneralStructuredKind::pool2d;
  }
  return GeneralStructuredKind::none;
}

std::string build_general_structured_mlir(const compiler::Kernel& kernel,
                                          GeneralStructuredKind kind,
                                          const std::array<std::uint32_t, 3>& workgroup_size) {
  const bool is_f16 =
      kind == GeneralStructuredKind::gemm_f16 || kind == GeneralStructuredKind::gemm_bias_f16 ||
      kind == GeneralStructuredKind::batched_gemm_f16 ||
      kind == GeneralStructuredKind::layernorm_f16 || kind == GeneralStructuredKind::rmsnorm_f16 ||
      kind == GeneralStructuredKind::softmax_f16 ||
      kind == GeneralStructuredKind::strided_copy_u16 ||
      kind == GeneralStructuredKind::broadcast_add_f16 ||
      kind == GeneralStructuredKind::embedding_f16 || kind == GeneralStructuredKind::act_f16 ||
      kind == GeneralStructuredKind::elem_f16 || kind == GeneralStructuredKind::argmax_f16 ||
      kind == GeneralStructuredKind::cat2_u16 || kind == GeneralStructuredKind::bwd_elem_f16 ||
      kind == GeneralStructuredKind::softmax_bwd_f16 ||
      kind == GeneralStructuredKind::cast_f32_to_16b ||
      kind == GeneralStructuredKind::cast_16b_to_f32 ||
      kind == GeneralStructuredKind::mixed_bcast_bin ||
      kind == GeneralStructuredKind::reduce_strided ||
      kind == GeneralStructuredKind::fmha_fwd ||
      kind == GeneralStructuredKind::fmha_bwd;
  const bool is_bf16 =
      kind == GeneralStructuredKind::gemm_bf16 || kind == GeneralStructuredKind::gemm_bias_bf16 ||
      kind == GeneralStructuredKind::batched_gemm_bf16 ||
      kind == GeneralStructuredKind::layernorm_bf16 ||
      kind == GeneralStructuredKind::rmsnorm_bf16 || kind == GeneralStructuredKind::softmax_bf16 ||
      kind == GeneralStructuredKind::broadcast_add_bf16 ||
      kind == GeneralStructuredKind::act_bf16 || kind == GeneralStructuredKind::elem_bf16 ||
      kind == GeneralStructuredKind::argmax_bf16 || kind == GeneralStructuredKind::bwd_elem_bf16 ||
      kind == GeneralStructuredKind::softmax_bwd_bf16 ||
      kind == GeneralStructuredKind::nll_loss_bf16 ||
      kind == GeneralStructuredKind::norm_bwd_bf16 ||
      kind == GeneralStructuredKind::embedding_bwd_bf16;
  const bool is_16bit = is_f16 || is_bf16;
  const bool needs_i8 = (kind == GeneralStructuredKind::mask_cond_u8);
  const bool needs_f64 =
      kind == GeneralStructuredKind::layernorm_f32 || kind == GeneralStructuredKind::rmsnorm_f32 ||
      kind == GeneralStructuredKind::layernorm_f16 || kind == GeneralStructuredKind::rmsnorm_f16 ||
      kind == GeneralStructuredKind::layernorm_bf16 ||
      kind == GeneralStructuredKind::rmsnorm_bf16 || kind == GeneralStructuredKind::softmax_f32 ||
      kind == GeneralStructuredKind::softmax_f16 || kind == GeneralStructuredKind::softmax_bf16 ||
      kind == GeneralStructuredKind::gelu_f32 || kind == GeneralStructuredKind::act_f16 ||
      kind == GeneralStructuredKind::act_bf16 || kind == GeneralStructuredKind::bwd_elem_f32 ||
      kind == GeneralStructuredKind::bwd_elem_f16 ||
      kind == GeneralStructuredKind::bwd_elem_bf16 ||
      kind == GeneralStructuredKind::softmax_bwd_f32 ||
      kind == GeneralStructuredKind::softmax_bwd_f16 ||
      kind == GeneralStructuredKind::softmax_bwd_bf16 ||
      kind == GeneralStructuredKind::nll_loss_f32 || kind == GeneralStructuredKind::nll_loss_bf16 ||
      kind == GeneralStructuredKind::norm_bwd_f32 || kind == GeneralStructuredKind::norm_bwd_bf16 ||
      kind == GeneralStructuredKind::embedding_bwd_f32 ||
      kind == GeneralStructuredKind::embedding_bwd_bf16 ||
      kind == GeneralStructuredKind::lpnorm_f32 ||
      kind == GeneralStructuredKind::amp_gradscaler_f32 ||
      kind == GeneralStructuredKind::reduce_strided ||
      kind == GeneralStructuredKind::fmha_fwd ||
      kind == GeneralStructuredKind::fmha_bwd;
  const char* const fbuf_ty =
      is_bf16 ? "memref<?xi16, #spirv.storage_class<StorageBuffer>>"
              : (is_f16 ? "memref<?xf16, #spirv.storage_class<StorageBuffer>>"
                        : "memref<?xf32, #spirv.storage_class<StorageBuffer>>");
  std::ostringstream out;
  out << "module attributes {\n"
      << "  gpu.container_module,\n"
      << "  spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Shader, Int64"
      << (needs_i8 ? ", Int8, StorageBuffer8BitAccess" : "")
      << (is_f16 ? ", Float16" : "")
      << (is_16bit ? ", Int16, StorageBuffer16BitAccess" : "")
      << (needs_f64 ? ", Float64" : "")
      << "], [SPV_KHR_storage_buffer_storage_class"
      << (needs_i8 ? ", SPV_KHR_8bit_storage" : "")
      << (is_16bit ? ", SPV_KHR_16bit_storage" : "")
      << "]>, #spirv.resource_limits<>>\n"
      << "} {\n"
      << "  gpu.module @kernels {\n"
      << "    gpu.func " << mlir_symbol(kernel.name) << "(";
  for (std::size_t i = 0U; i < kernel.parameters.size(); ++i) {
    if (i != 0U) {
      out << ", ";
    }
    out << "%arg" << i << ": ";
    if (kernel.parameters[i].kind == compiler::ParameterKind::BufferU32) {
      const bool i32_buf =
          (kind == GeneralStructuredKind::strided_copy_u32) ||
          (kind == GeneralStructuredKind::cat2_u32) ||
          ((kind == GeneralStructuredKind::embedding_f32 ||
            kind == GeneralStructuredKind::embedding_f16 ||
            kind == GeneralStructuredKind::embedding_bwd_f32 ||
            kind == GeneralStructuredKind::embedding_bwd_bf16) &&
           i == 2U) ||
          ((kind == GeneralStructuredKind::nll_loss_f32 ||
            kind == GeneralStructuredKind::nll_loss_bf16) &&
           i == 3U) ||
          ((kind == GeneralStructuredKind::argmax_f32 ||
            kind == GeneralStructuredKind::argmax_f16 ||
            kind == GeneralStructuredKind::argmax_bf16) &&
           i == 0U);
      const bool i16_buf =
          (kind == GeneralStructuredKind::strided_copy_u16) ||
          (kind == GeneralStructuredKind::cat2_u16) ||
          (kind == GeneralStructuredKind::embedding_f16 && i != 2U) ||
          (kind == GeneralStructuredKind::cast_f32_to_16b && i == 0U) ||
          (kind == GeneralStructuredKind::cast_16b_to_f32 && i == 1U) ||
          (kind == GeneralStructuredKind::mixed_bcast_bin) ||
          (kind == GeneralStructuredKind::reduce_strided) ||
          (kind == GeneralStructuredKind::fmha_fwd) ||
          (kind == GeneralStructuredKind::fmha_bwd);
      const bool f32_buf =
          (kind == GeneralStructuredKind::cast_f32_to_16b && i == 1U) ||
          (kind == GeneralStructuredKind::cast_16b_to_f32 && i == 0U);
      const bool i8_buf = (kind == GeneralStructuredKind::mask_cond_u8);
      if (i8_buf) {
        out << "memref<?xi8, #spirv.storage_class<StorageBuffer>>";
      } else if (i32_buf) {
        out << "memref<?xi32, #spirv.storage_class<StorageBuffer>>";
      } else if (i16_buf) {
        out << "memref<?xi16, #spirv.storage_class<StorageBuffer>>";
      } else if (f32_buf) {
        out << "memref<?xf32, #spirv.storage_class<StorageBuffer>>";
      } else {
        out << fbuf_ty;
      }
    } else if (kernel.parameters[i].kind == compiler::ParameterKind::ScalarF32) {
      out << "f32";
    } else {
      out << "i32";
    }
  }
  out << ") kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = ["
      << workgroup_size[0] << ", " << workgroup_size[1] << ", " << workgroup_size[2] << "]>} {\n";
  out << "      %bid = gpu.block_id x\n"
      << "      %bdim = gpu.block_dim x\n"
      << "      %tid = gpu.thread_id x\n"
      << "      %bid32 = arith.index_cast %bid : index to i32\n"
      << "      %bdim32 = arith.index_cast %bdim : index to i32\n"
      << "      %tid32 = arith.index_cast %tid : index to i32\n"
      << "      %gmul = arith.muli %bid32, %bdim32 : i32\n"
      << "      %gid = arith.addi %gmul, %tid32 : i32\n";

  auto emit_load_f32 = [&](const std::string& dst, const std::string& buf, const std::string& idx,
                           const std::string& ind) {
    if (is_bf16) {
      out << ind << dst << "_b16 = memref.load " << buf << "[" << idx << "] : " << fbuf_ty << "\n"
          << ind << dst << "_u32 = arith.extui " << dst << "_b16 : i16 to i32\n"
          << ind << dst << "_c16 = arith.constant 16 : i32\n"
          << ind << dst << "_sh = arith.shli " << dst << "_u32, " << dst << "_c16 : i32\n"
          << ind << dst << " = arith.bitcast " << dst << "_sh : i32 to f32\n";
    } else if (is_f16) {
      out << ind << dst << "_h = memref.load " << buf << "[" << idx << "] : " << fbuf_ty << "\n"
          << ind << dst << " = arith.extf " << dst << "_h : f16 to f32\n";
    } else {
      out << ind << dst << " = memref.load " << buf << "[" << idx << "] : " << fbuf_ty << "\n";
    }
  };
  auto emit_store_f32 = [&](const std::string& val, const std::string& buf, const std::string& idx,
                            const std::string& ind) {
    if (is_bf16) {
      out << ind << val << "_raw = arith.bitcast " << val << " : f32 to i32\n"
          << ind << val << "_c16 = arith.constant 16 : i32\n"
          << ind << val << "_c1 = arith.constant 1 : i32\n"
          << ind << val << "_c7fff = arith.constant 32767 : i32\n"
          << ind << val << "_sh = arith.shrui " << val << "_raw, " << val << "_c16 : i32\n"
          << ind << val << "_lsb = arith.andi " << val << "_sh, " << val << "_c1 : i32\n"
          << ind << val << "_bias = arith.addi " << val << "_lsb, " << val << "_c7fff : i32\n"
          << ind << val << "_sum = arith.addi " << val << "_raw, " << val << "_bias : i32\n"
          << ind << val << "_rnd = arith.shrui " << val << "_sum, " << val << "_c16 : i32\n"
          << ind << val << "_b16 = arith.trunci " << val << "_rnd : i32 to i16\n"
          << ind << "memref.store " << val << "_b16, " << buf << "[" << idx << "] : " << fbuf_ty
          << "\n";
    } else if (is_f16) {
      out << ind << val << "_h = arith.truncf " << val << " : f32 to f16\n"
          << ind << "memref.store " << val << "_h, " << buf << "[" << idx << "] : " << fbuf_ty
          << "\n";
    } else {
      out << ind << "memref.store " << val << ", " << buf << "[" << idx << "] : " << fbuf_ty
          << "\n";
    }
  };

  if (kind == GeneralStructuredKind::gemm_f32 || kind == GeneralStructuredKind::gemm_bias_f32 ||
      kind == GeneralStructuredKind::gemm_f16 || kind == GeneralStructuredKind::gemm_bias_f16 ||
      kind == GeneralStructuredKind::gemm_bf16 || kind == GeneralStructuredKind::gemm_bias_bf16) {
    const bool with_bias = kind == GeneralStructuredKind::gemm_bias_f32 ||
                           kind == GeneralStructuredKind::gemm_bias_f16 ||
                           kind == GeneralStructuredKind::gemm_bias_bf16;
    const std::size_t b = with_bias ? 4U : 3U;
    // 32x32x16 Workgroup shared-memory register-tiled GEMM (128 threads/WG, 2x4 outputs/thread,
    // hoisted zero-bank-conflict cooperative loads, 4x unrolled inner K-loop).
    // Scalar args: b+0=elem_count, b+1=trans_a, b+2=trans_b, b+3=m, b+4=n, b+5=k,
    // b+6=lda, b+7=ldb, b+8=ldc, b+9=alpha_bits(f32), b+10=beta_bits(f32)
    out << "      %smA = memref.alloc() : memref<512xf32, #spirv.storage_class<Workgroup>>\n"
        << "      %smB = memref.alloc() : memref<512xf32, #spirv.storage_class<Workgroup>>\n"
        << "      %c0_i32 = arith.constant 0 : i32\n"
        << "      %c2_i32 = arith.constant 2 : i32\n"
        << "      %c4_i32 = arith.constant 4 : i32\n"
        << "      %c5_i32 = arith.constant 5 : i32\n"
        << "      %c8_i32 = arith.constant 8 : i32\n"
        << "      %c15_i32 = arith.constant 15 : i32\n"
        << "      %c16_i32 = arith.constant 16 : i32\n"
        << "      %c24_i32 = arith.constant 24 : i32\n"
        << "      %c31_i32 = arith.constant 31 : i32\n"
        << "      %c0_idx = arith.constant 0 : index\n"
        << "      %c1_idx = arith.constant 1 : index\n"
        << "      %c4_idx = arith.constant 4 : index\n"
        << "      %c16_idx = arith.constant 16 : index\n"
        << "      %zero_f32 = arith.constant 0.000000e+00 : f32\n"
        << "      %m_plus = arith.addi %arg" << (b + 3U) << ", %c31_i32 : i32\n"
        << "      %m_tiles = arith.shrui %m_plus, %c5_i32 : i32\n"
        << "      %tile_m = arith.remui %bid32, %m_tiles : i32\n"
        << "      %tile_n = arith.divui %bid32, %m_tiles : i32\n"
        << "      %row0 = arith.shli %tile_m, %c5_i32 : i32\n"
        << "      %col0 = arith.shli %tile_n, %c5_i32 : i32\n"
        << "      %tx = arith.andi %tid32, %c15_i32 : i32\n"
        << "      %ty = arith.shrui %tid32, %c4_i32 : i32\n"
        << "      %ld_rc = arith.andi %tid32, %c31_i32 : i32\n"
        << "      %ld_p0 = arith.shrui %tid32, %c5_i32 : i32\n"
        << "      %ta = arith.cmpi ne, %arg" << (b + 1U) << ", %c0_i32 : i32\n"
        << "      %tb = arith.cmpi ne, %arg" << (b + 2U) << ", %c0_i32 : i32\n"
        << "      %row_a = arith.addi %row0, %ld_rc : i32\n"
        << "      %row_a_ok = arith.cmpi ult, %row_a, %arg" << (b + 3U) << " : i32\n"
        << "      %row_a_lda = arith.muli %row_a, %arg" << (b + 6U) << " : i32\n"
        << "      %col_b = arith.addi %col0, %ld_rc : i32\n"
        << "      %col_b_ok = arith.cmpi ult, %col_b, %arg" << (b + 4U) << " : i32\n"
        << "      %col_b_ldb = arith.muli %col_b, %arg" << (b + 7U) << " : i32\n"
        << "      %tx_hi = arith.addi %tx, %c16_i32 : i32\n"
        << "      %ty1 = arith.addi %ty, %c8_i32 : i32\n"
        << "      %ty2 = arith.addi %ty, %c16_i32 : i32\n"
        << "      %ty3 = arith.addi %ty, %c24_i32 : i32\n"
        << "      %k_idx = arith.index_cast %arg" << (b + 5U) << " : i32 to index\n"
        << "      %acc:8 = scf.for %kt_idx = %c0_idx to %k_idx step %c16_idx "
           "iter_args(%c00 = %zero_f32, %c01 = %zero_f32, %c02 = %zero_f32, %c03 = %zero_f32, "
           "%c10 = %zero_f32, %c11 = %zero_f32, %c12 = %zero_f32, %c13 = %zero_f32) -> "
           "(f32, f32, f32, f32, f32, f32, f32, f32) {\n"
        << "        %kt = arith.index_cast %kt_idx : index to i32\n"
        << "        scf.for %s_idx = %c0_idx to %c4_idx step %c1_idx {\n"
        << "          %s32 = arith.index_cast %s_idx : index to i32\n"
        << "          %s4 = arith.shli %s32, %c2_i32 : i32\n"
        << "          %p_loc = arith.addi %ld_p0, %s4 : i32\n"
        << "          %k_pos = arith.addi %kt, %p_loc : i32\n"
        << "          %k_ok = arith.cmpi ult, %k_pos, %arg" << (b + 5U) << " : i32\n"
        << "          %p_sh5 = arith.shli %p_loc, %c5_i32 : i32\n"
        << "          %sm_off_i32 = arith.addi %p_sh5, %ld_rc : i32\n"
        << "          %sm_off = arith.index_cast %sm_off_i32 : i32 to index\n"
        << "          %a_ok = arith.andi %row_a_ok, %k_ok : i1\n"
        << "          %av = scf.if %a_ok -> (f32) {\n"
        << "            %k_lda = arith.muli %k_pos, %arg" << (b + 6U) << " : i32\n"
        << "            %a_n = arith.addi %row_a, %k_lda : i32\n"
        << "            %a_t = arith.addi %k_pos, %row_a_lda : i32\n"
        << "            %a_i32 = arith.select %ta, %a_t, %a_n : i32\n"
        << "            %a_pos = arith.index_cast %a_i32 : i32 to index\n";
    emit_load_f32("%al", "%arg1", "%a_pos", "            ");
    out << "            scf.yield %al : f32\n"
        << "          } else {\n"
        << "            scf.yield %zero_f32 : f32\n"
        << "          }\n"
        << "          memref.store %av, %smA[%sm_off] : memref<512xf32, #spirv.storage_class<Workgroup>>\n"
        << "          %b_ok = arith.andi %col_b_ok, %k_ok : i1\n"
        << "          %bv = scf.if %b_ok -> (f32) {\n"
        << "            %k_ldb = arith.muli %k_pos, %arg" << (b + 7U) << " : i32\n"
        << "            %b_n = arith.addi %k_pos, %col_b_ldb : i32\n"
        << "            %b_t = arith.addi %col_b, %k_ldb : i32\n"
        << "            %b_i32 = arith.select %tb, %b_t, %b_n : i32\n"
        << "            %b_pos = arith.index_cast %b_i32 : i32 to index\n";
    emit_load_f32("%bl", "%arg2", "%b_pos", "            ");
    out << "            scf.yield %bl : f32\n"
        << "          } else {\n"
        << "            scf.yield %zero_f32 : f32\n"
        << "          }\n"
        << "          memref.store %bv, %smB[%sm_off] : memref<512xf32, #spirv.storage_class<Workgroup>>\n"
        << "        }\n"
        << "        gpu.barrier\n"
        << "        %ic:8 = scf.for %p_idx = %c0_idx to %c16_idx step %c4_idx "
           "iter_args(%a00 = %c00, %a01 = %c01, %a02 = %c02, %a03 = %c03, "
           "%a10 = %c10, %a11 = %c11, %a12 = %c12, %a13 = %c13) -> "
           "(f32, f32, f32, f32, f32, f32, f32, f32) {\n"
        << "          %p32 = arith.index_cast %p_idx : index to i32\n"
        << "          %p_b0 = arith.shli %p32, %c5_i32 : i32\n"
        << "          %pa_u0 = arith.addi %p_b0, %tx : i32\n"
        << "          %pb_u0 = arith.addi %p_b0, %ty : i32\n";
    for (int u = 0; u < 4; ++u) {
      const std::string us = std::to_string(u);
      const std::string prev = (u == 0) ? "%a" : ("%u" + std::to_string(u - 1) + "_");
      const std::string next = "%u" + us + "_";
      if (u != 0) {
        out << "          %cu_" << us << " = arith.constant " << (u * 32) << " : i32\n"
            << "          %pa_u" << us << " = arith.addi %pa_u0, %cu_" << us << " : i32\n"
            << "          %pb_u" << us << " = arith.addi %pb_u0, %cu_" << us << " : i32\n";
      }
      out << "          %ia0_" << us << " = arith.index_cast %pa_u" << us << " : i32 to index\n"
          << "          %pa1_" << us << " = arith.addi %pa_u" << us << ", %c16_i32 : i32\n"
          << "          %ia1_" << us << " = arith.index_cast %pa1_" << us << " : i32 to index\n"
          << "          %ib0_" << us << " = arith.index_cast %pb_u" << us << " : i32 to index\n"
          << "          %pb1_" << us << " = arith.addi %pb_u" << us << ", %c8_i32 : i32\n"
          << "          %pb2_" << us << " = arith.addi %pb_u" << us << ", %c16_i32 : i32\n"
          << "          %pb3_" << us << " = arith.addi %pb_u" << us << ", %c24_i32 : i32\n"
          << "          %ib1_" << us << " = arith.index_cast %pb1_" << us << " : i32 to index\n"
          << "          %ib2_" << us << " = arith.index_cast %pb2_" << us << " : i32 to index\n"
          << "          %ib3_" << us << " = arith.index_cast %pb3_" << us << " : i32 to index\n"
          << "          %va0_" << us << " = memref.load %smA[%ia0_" << us << "] : memref<512xf32, #spirv.storage_class<Workgroup>>\n"
          << "          %va1_" << us << " = memref.load %smA[%ia1_" << us << "] : memref<512xf32, #spirv.storage_class<Workgroup>>\n"
          << "          %vb0_" << us << " = memref.load %smB[%ib0_" << us << "] : memref<512xf32, #spirv.storage_class<Workgroup>>\n"
          << "          %vb1_" << us << " = memref.load %smB[%ib1_" << us << "] : memref<512xf32, #spirv.storage_class<Workgroup>>\n"
          << "          %vb2_" << us << " = memref.load %smB[%ib2_" << us << "] : memref<512xf32, #spirv.storage_class<Workgroup>>\n"
          << "          %vb3_" << us << " = memref.load %smB[%ib3_" << us << "] : memref<512xf32, #spirv.storage_class<Workgroup>>\n";
      for (int rm = 0; rm < 2; ++rm) {
        for (int cn = 0; cn < 4; ++cn) {
          out << "          " << next << rm << cn << " = math.fma %va" << rm << "_" << us
              << ", %vb" << cn << "_" << us << ", " << prev << rm << cn << " : f32\n";
        }
      }
    }
    out << "          scf.yield %u3_00, %u3_01, %u3_02, %u3_03, "
           "%u3_10, %u3_11, %u3_12, %u3_13 : f32, f32, f32, f32, f32, f32, f32, f32\n"
        << "        }\n"
        << "        gpu.barrier\n"
        << "        scf.yield %ic#0, %ic#1, %ic#2, %ic#3, %ic#4, %ic#5, %ic#6, %ic#7 : f32, f32, f32, f32, f32, f32, f32, f32\n"
        << "      }\n"
        << "      %alpha = arith.bitcast %arg" << (b + 9U) << " : i32 to f32\n"
        << "      %has_beta = arith.cmpi ne, %arg" << (b + 10U) << ", %c0_i32 : i32\n"
        << "      %beta = arith.bitcast %arg" << (b + 10U) << " : i32 to f32\n"
        << "      %r0 = arith.addi %row0, %tx : i32\n"
        << "      %r1 = arith.addi %row0, %tx_hi : i32\n"
        << "      %r0_ok = arith.cmpi ult, %r0, %arg" << (b + 3U) << " : i32\n"
        << "      %r1_ok = arith.cmpi ult, %r1, %arg" << (b + 3U) << " : i32\n"
        << "      %k0 = arith.addi %col0, %ty : i32\n"
        << "      %k1 = arith.addi %col0, %ty1 : i32\n"
        << "      %k2 = arith.addi %col0, %ty2 : i32\n"
        << "      %k3 = arith.addi %col0, %ty3 : i32\n"
        << "      %k0_ok = arith.cmpi ult, %k0, %arg" << (b + 4U) << " : i32\n"
        << "      %k1_ok = arith.cmpi ult, %k1, %arg" << (b + 4U) << " : i32\n"
        << "      %k2_ok = arith.cmpi ult, %k2, %arg" << (b + 4U) << " : i32\n"
        << "      %k3_ok = arith.cmpi ult, %k3, %arg" << (b + 4U) << " : i32\n";
    const char* const r_names[2] = {"%r0", "%r1"};
    const char* const r_oks[2] = {"%r0_ok", "%r1_ok"};
    const char* const k_names[4] = {"%k0", "%k1", "%k2", "%k3"};
    const char* const k_oks[4] = {"%k0_ok", "%k1_ok", "%k2_ok", "%k3_ok"};
    for (int rm = 0; rm < 2; ++rm) {
      for (int cn = 0; cn < 4; ++cn) {
        const int idx = rm * 4 + cn;
        const std::string tag = std::to_string(idx);
        out << "      %ok_" << tag << " = arith.andi " << r_oks[rm] << ", " << k_oks[cn] << " : i1\n"
            << "      scf.if %ok_" << tag << " {\n"
            << "        %sc_" << tag << " = arith.mulf %alpha, %acc#" << idx << " : f32\n"
            << "        %cldc_" << tag << " = arith.muli " << k_names[cn] << ", %arg" << (b + 8U)
            << " : i32\n"
            << "        %ci_" << tag << " = arith.addi " << r_names[rm] << ", %cldc_" << tag
            << " : i32\n"
            << "        %cp_" << tag << " = arith.index_cast %ci_" << tag << " : i32 to index\n"
            << "        %wb_" << tag << " = scf.if %has_beta -> (f32) {\n";
        emit_load_f32("%co_" + tag, "%arg0", "%cp_" + tag, "          ");
        out << "          %bc_" << tag << " = arith.mulf %beta, %co_" << tag << " : f32\n"
            << "          %sm_" << tag << " = arith.addf %sc_" << tag << ", %bc_" << tag << " : f32\n"
            << "          scf.yield %sm_" << tag << " : f32\n"
            << "        } else {\n"
            << "          scf.yield %sc_" << tag << " : f32\n"
            << "        }\n";
        if (with_bias) {
          out << "        %rp_" << tag << " = arith.index_cast " << r_names[rm]
              << " : i32 to index\n";
          emit_load_f32("%bv_" + tag, "%arg3", "%rp_" + tag, "        ");
          out << "        %fv_" << tag << " = arith.addf %wb_" << tag << ", %bv_" << tag
              << " : f32\n";
          emit_store_f32("%fv_" + tag, "%arg0", "%cp_" + tag, "        ");
        } else {
          emit_store_f32("%wb_" + tag, "%arg0", "%cp_" + tag, "        ");
        }
        out << "      }\n";
      }
    }
    out << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::batched_gemm_f32 ||
      kind == GeneralStructuredKind::batched_gemm_f16 ||
      kind == GeneralStructuredKind::batched_gemm_bf16) {
    // Args: 0=dst, 1=a, 2=b, 3=total(batch*m*n), 4=trans_a, 5=trans_b, 6=m, 7=n, 8=k,
    // 9=lda, 10=ldb, 11=ldc, 12=stride_a, 13=stride_b, 14=stride_c, 15=alpha_bits(f32)
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg3 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0_i32 = arith.constant 0 : i32\n"
        << "        %c0_idx = arith.constant 0 : index\n"
        << "        %c1_idx = arith.constant 1 : index\n"
        << "        %zero_f32 = arith.constant 0.000000e+00 : f32\n"
        << "        %mn = arith.muli %arg6, %arg7 : i32\n"
        << "        %batch = arith.divui %gid, %mn : i32\n"
        << "        %rem = arith.remui %gid, %mn : i32\n"
        << "        %row = arith.remui %rem, %arg6 : i32\n"
        << "        %col = arith.divui %rem, %arg6 : i32\n"
        << "        %a_base = arith.muli %batch, %arg12 : i32\n"
        << "        %b_base = arith.muli %batch, %arg13 : i32\n"
        << "        %c_base = arith.muli %batch, %arg14 : i32\n"
        << "        %ta = arith.cmpi ne, %arg4, %c0_i32 : i32\n"
        << "        %tb = arith.cmpi ne, %arg5, %c0_i32 : i32\n"
        << "        %k_idx = arith.index_cast %arg8 : i32 to index\n"
        << "        %row_lda = arith.muli %row, %arg9 : i32\n"
        << "        %col_ldb = arith.muli %col, %arg10 : i32\n"
        << "        %acc_final = scf.for %p_idx = %c0_idx to %k_idx step %c1_idx iter_args(%acc = %zero_f32) -> (f32) {\n"
        << "          %p = arith.index_cast %p_idx : index to i32\n"
        << "          %p_lda = arith.muli %p, %arg9 : i32\n"
        << "          %a_n = arith.addi %row, %p_lda : i32\n"
        << "          %a_t = arith.addi %p, %row_lda : i32\n"
        << "          %a_loc = arith.select %ta, %a_t, %a_n : i32\n"
        << "          %a_i32 = arith.addi %a_base, %a_loc : i32\n"
        << "          %a_pos = arith.index_cast %a_i32 : i32 to index\n"
        << "          %p_ldb = arith.muli %p, %arg10 : i32\n"
        << "          %b_n = arith.addi %p, %col_ldb : i32\n"
        << "          %b_t = arith.addi %col, %p_ldb : i32\n"
        << "          %b_loc = arith.select %tb, %b_t, %b_n : i32\n"
        << "          %b_i32 = arith.addi %b_base, %b_loc : i32\n"
        << "          %b_pos = arith.index_cast %b_i32 : i32 to index\n";
    emit_load_f32("%aval", "%arg1", "%a_pos", "          ");
    emit_load_f32("%bval", "%arg2", "%b_pos", "          ");
    out << "          %acc_next = math.fma %aval, %bval, %acc : f32\n"
        << "          scf.yield %acc_next : f32\n"
        << "        }\n"
        << "        %alpha = arith.bitcast %arg15 : i32 to f32\n"
        << "        %scaled = arith.mulf %alpha, %acc_final : f32\n"
        << "        %col_ldc = arith.muli %col, %arg11 : i32\n"
        << "        %c_loc = arith.addi %row, %col_ldc : i32\n"
        << "        %c_i32 = arith.addi %c_base, %c_loc : i32\n"
        << "        %c_pos = arith.index_cast %c_i32 : i32 to index\n";
    emit_store_f32("%scaled", "%arg0", "%c_pos", "        ");
    out << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::layernorm_f32 || kind == GeneralStructuredKind::rmsnorm_f32 ||
      kind == GeneralStructuredKind::layernorm_f16 || kind == GeneralStructuredKind::rmsnorm_f16 ||
      kind == GeneralStructuredKind::layernorm_bf16 ||
      kind == GeneralStructuredKind::rmsnorm_bf16) {
    const bool rms_only = kind == GeneralStructuredKind::rmsnorm_f32 ||
                          kind == GeneralStructuredKind::rmsnorm_f16 ||
                          kind == GeneralStructuredKind::rmsnorm_bf16;
    // Args: 0=dst, 1=input, 2=gamma, 3=beta, 4=N, 5=eps(f32), 6=has_gamma, 7=has_beta, 8=M
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg8 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0_i32 = arith.constant 0 : i32\n"
        << "        %c0_idx = arith.constant 0 : index\n"
        << "        %c1_idx = arith.constant 1 : index\n"
        << "        %zero64 = arith.constant 0.000000e+00 : f64\n"
        << "        %one64 = arith.constant 1.000000e+00 : f64\n"
        << "        %n_idx = arith.index_cast %arg4 : i32 to index\n"
        << "        %n_f64 = arith.uitofp %arg4 : i32 to f64\n"
        << "        %eps_f64 = arith.extf %arg5 : f32 to f64\n"
        << "        %row_base = arith.muli %gid, %arg4 : i32\n"
        << "        %has_g = arith.cmpi ne, %arg6, %c0_i32 : i32\n"
        << "        %has_b = arith.cmpi ne, %arg7, %c0_i32 : i32\n";
    if (!rms_only) {
      out << "        %sum = scf.for %j = %c0_idx to %n_idx step %c1_idx iter_args(%s = %zero64) -> (f64) {\n"
          << "          %j32 = arith.index_cast %j : index to i32\n"
          << "          %off32 = arith.addi %row_base, %j32 : i32\n"
          << "          %off = arith.index_cast %off32 : i32 to index\n";
      emit_load_f32("%xv", "%arg1", "%off", "          ");
      out << "          %xv64 = arith.extf %xv : f32 to f64\n"
          << "          %sn = arith.addf %s, %xv64 : f64\n"
          << "          scf.yield %sn : f64\n"
          << "        }\n"
          << "        %mean = arith.divf %sum, %n_f64 : f64\n"
          << "        %vsum = scf.for %j = %c0_idx to %n_idx step %c1_idx iter_args(%vs = %zero64) -> (f64) {\n"
          << "          %j32 = arith.index_cast %j : index to i32\n"
          << "          %off32 = arith.addi %row_base, %j32 : i32\n"
          << "          %off = arith.index_cast %off32 : i32 to index\n";
      emit_load_f32("%xv", "%arg1", "%off", "          ");
      out << "          %xv64 = arith.extf %xv : f32 to f64\n"
          << "          %diff = arith.subf %xv64, %mean : f64\n"
          << "          %sq = arith.mulf %diff, %diff : f64\n"
          << "          %vn = arith.addf %vs, %sq : f64\n"
          << "          scf.yield %vn : f64\n"
          << "        }\n"
          << "        %var = arith.divf %vsum, %n_f64 : f64\n"
          << "        %veps = arith.addf %var, %eps_f64 : f64\n"
          << "        %std = math.sqrt %veps : f64\n"
          << "        %inv_std = arith.divf %one64, %std : f64\n"
          << "        scf.for %j = %c0_idx to %n_idx step %c1_idx {\n"
          << "          %j32 = arith.index_cast %j : index to i32\n"
          << "          %off32 = arith.addi %row_base, %j32 : i32\n"
          << "          %off = arith.index_cast %off32 : i32 to index\n";
      emit_load_f32("%xv", "%arg1", "%off", "          ");
      out << "          %xv64 = arith.extf %xv : f32 to f64\n"
          << "          %diff = arith.subf %xv64, %mean : f64\n"
          << "          %nrm = arith.mulf %diff, %inv_std : f64\n";
      emit_load_f32("%gv", "%arg2", "%j", "          ");
      out << "          %gv64 = arith.extf %gv : f32 to f64\n"
          << "          %gsel = arith.select %has_g, %gv64, %one64 : f64\n"
          << "          %scaled = arith.mulf %nrm, %gsel : f64\n";
      emit_load_f32("%bv", "%arg3", "%j", "          ");
      out << "          %bv64 = arith.extf %bv : f32 to f64\n"
          << "          %bsel = arith.select %has_b, %bv64, %zero64 : f64\n"
          << "          %res64 = arith.addf %scaled, %bsel : f64\n"
          << "          %res32 = arith.truncf %res64 : f64 to f32\n";
      emit_store_f32("%res32", "%arg0", "%off", "          ");
      out << "        }\n";
    } else {
      out << "        %sqsum = scf.for %j = %c0_idx to %n_idx step %c1_idx iter_args(%ss = %zero64) -> (f64) {\n"
          << "          %j32 = arith.index_cast %j : index to i32\n"
          << "          %off32 = arith.addi %row_base, %j32 : i32\n"
          << "          %off = arith.index_cast %off32 : i32 to index\n";
      emit_load_f32("%xv", "%arg1", "%off", "          ");
      out << "          %xv64 = arith.extf %xv : f32 to f64\n"
          << "          %sq = arith.mulf %xv64, %xv64 : f64\n"
          << "          %sn = arith.addf %ss, %sq : f64\n"
          << "          scf.yield %sn : f64\n"
          << "        }\n"
          << "        %msq = arith.divf %sqsum, %n_f64 : f64\n"
          << "        %meps = arith.addf %msq, %eps_f64 : f64\n"
          << "        %rms = math.sqrt %meps : f64\n"
          << "        %inv_rms = arith.divf %one64, %rms : f64\n"
          << "        scf.for %j = %c0_idx to %n_idx step %c1_idx {\n"
          << "          %j32 = arith.index_cast %j : index to i32\n"
          << "          %off32 = arith.addi %row_base, %j32 : i32\n"
          << "          %off = arith.index_cast %off32 : i32 to index\n";
      emit_load_f32("%xv", "%arg1", "%off", "          ");
      out << "          %xv64 = arith.extf %xv : f32 to f64\n"
          << "          %nrm = arith.mulf %xv64, %inv_rms : f64\n";
      emit_load_f32("%gv", "%arg2", "%j", "          ");
      out << "          %gv64 = arith.extf %gv : f32 to f64\n"
          << "          %gsel = arith.select %has_g, %gv64, %one64 : f64\n"
          << "          %scaled = arith.mulf %nrm, %gsel : f64\n";
      emit_load_f32("%bv", "%arg3", "%j", "          ");
      out << "          %bv64 = arith.extf %bv : f32 to f64\n"
          << "          %bsel = arith.select %has_b, %bv64, %zero64 : f64\n"
          << "          %res64 = arith.addf %scaled, %bsel : f64\n"
          << "          %res32 = arith.truncf %res64 : f64 to f32\n";
      emit_store_f32("%res32", "%arg0", "%off", "          ");
      out << "        }\n";
    }
    out << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::strided_copy_u32 ||
      kind == GeneralStructuredKind::strided_copy_u16) {
    const char* const cty =
        kind == GeneralStructuredKind::strided_copy_u16
            ? "memref<?xi16, #spirv.storage_class<StorageBuffer>>"
            : "memref<?xi32, #spirv.storage_class<StorageBuffer>>";
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg2 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0 = arith.remui %gid, %arg4 : i32\n"
        << "        %q0 = arith.divui %gid, %arg4 : i32\n"
        << "        %c1 = arith.remui %q0, %arg5 : i32\n"
        << "        %q1 = arith.divui %q0, %arg5 : i32\n"
        << "        %c2 = arith.remui %q1, %arg6 : i32\n"
        << "        %c3 = arith.divui %q1, %arg6 : i32\n"
        << "        %d0 = arith.muli %c0, %arg8 : i32\n"
        << "        %d1 = arith.muli %c1, %arg9 : i32\n"
        << "        %d2 = arith.muli %c2, %arg10 : i32\n"
        << "        %d3 = arith.muli %c3, %arg11 : i32\n"
        << "        %da = arith.addi %d0, %d1 : i32\n"
        << "        %db = arith.addi %d2, %d3 : i32\n"
        << "        %d_i32 = arith.addi %da, %db : i32\n"
        << "        %r0 = arith.muli %c0, %arg12 : i32\n"
        << "        %r1 = arith.muli %c1, %arg13 : i32\n"
        << "        %r2 = arith.muli %c2, %arg14 : i32\n"
        << "        %r3 = arith.muli %c3, %arg15 : i32\n"
        << "        %ra = arith.addi %r0, %r1 : i32\n"
        << "        %rb = arith.addi %r2, %r3 : i32\n"
        << "        %r_i32 = arith.addi %ra, %rb : i32\n"
        << "        %d_idx = arith.index_cast %d_i32 : i32 to index\n"
        << "        %r_idx = arith.index_cast %r_i32 : i32 to index\n"
        << "        %val = memref.load %arg1[%r_idx] : " << cty << "\n"
        << "        memref.store %val, %arg0[%d_idx] : " << cty << "\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::broadcast_add_f32 ||
      kind == GeneralStructuredKind::broadcast_add_f16 ||
      kind == GeneralStructuredKind::broadcast_add_bf16) {
    // Args: 0=dst, 1=a, 2=b, 3=count, 4=alpha_bits(f32), 5..7=s0..2, 8..11=a0..3, 12..15=b0..3
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg3 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0 = arith.remui %gid, %arg5 : i32\n"
        << "        %q0 = arith.divui %gid, %arg5 : i32\n"
        << "        %c1 = arith.remui %q0, %arg6 : i32\n"
        << "        %q1 = arith.divui %q0, %arg6 : i32\n"
        << "        %c2 = arith.remui %q1, %arg7 : i32\n"
        << "        %c3 = arith.divui %q1, %arg7 : i32\n"
        << "        %a0 = arith.muli %c0, %arg8 : i32\n"
        << "        %a1 = arith.muli %c1, %arg9 : i32\n"
        << "        %a2 = arith.muli %c2, %arg10 : i32\n"
        << "        %a3 = arith.muli %c3, %arg11 : i32\n"
        << "        %aa = arith.addi %a0, %a1 : i32\n"
        << "        %ab = arith.addi %a2, %a3 : i32\n"
        << "        %a_i32 = arith.addi %aa, %ab : i32\n"
        << "        %b0 = arith.muli %c0, %arg12 : i32\n"
        << "        %b1 = arith.muli %c1, %arg13 : i32\n"
        << "        %b2 = arith.muli %c2, %arg14 : i32\n"
        << "        %b3 = arith.muli %c3, %arg15 : i32\n"
        << "        %ba = arith.addi %b0, %b1 : i32\n"
        << "        %bb = arith.addi %b2, %b3 : i32\n"
        << "        %b_i32 = arith.addi %ba, %bb : i32\n"
        << "        %d_idx = arith.index_cast %gid : i32 to index\n"
        << "        %a_idx = arith.index_cast %a_i32 : i32 to index\n"
        << "        %b_idx = arith.index_cast %b_i32 : i32 to index\n";
    emit_load_f32("%av", "%arg1", "%a_idx", "        ");
    emit_load_f32("%bv", "%arg2", "%b_idx", "        ");
    out << "        %c_mul_tag = arith.constant 2143346349 : i32\n"
        << "        %c_neg_tag = arith.constant 2143338223 : i32\n"
        << "        %is_mul = arith.cmpi eq, %arg4, %c_mul_tag : i32\n"
        << "        %sum = scf.if %is_mul -> (f32) {\n"
        << "          %prod = arith.mulf %av, %bv : f32\n"
        << "          scf.yield %prod : f32\n"
        << "        } else {\n"
        << "          %is_neg = arith.cmpi eq, %arg4, %c_neg_tag : i32\n"
        << "          %r2 = scf.if %is_neg -> (f32) {\n"
        << "            %nv = arith.negf %av : f32\n"
        << "            scf.yield %nv : f32\n"
        << "          } else {\n"
        << "            %alpha = arith.bitcast %arg4 : i32 to f32\n"
        << "            %sb = arith.mulf %alpha, %bv : f32\n"
        << "            %avsb = arith.addf %av, %sb : f32\n"
        << "            scf.yield %avsb : f32\n"
        << "          }\n"
        << "          scf.yield %r2 : f32\n"
        << "        }\n";
    emit_store_f32("%sum", "%arg0", "%d_idx", "        ");
    out << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::embedding_f32 ||
      kind == GeneralStructuredKind::embedding_f16) {
    const bool emb_i16 = kind == GeneralStructuredKind::embedding_f16;
    const char* const ety = emb_i16 ? "i16" : "f32";
    const char* const ebuf =
        emb_i16 ? "memref<?xi16, #spirv.storage_class<StorageBuffer>>"
                : "memref<?xf32, #spirv.storage_class<StorageBuffer>>";
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg3 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c2_i32 = arith.constant 2 : i32\n"
        << (emb_i16 ? "        %zero_e = arith.constant 0 : i16\n"
                    : "        %zero_e = arith.constant 0.000000e+00 : f32\n")
        << "        %row = arith.divui %gid, %arg4 : i32\n"
        << "        %col = arith.remui %gid, %arg4 : i32\n"
        << "        %idx_lo = arith.muli %row, %c2_i32 : i32\n"
        << "        %idx_pos = arith.index_cast %idx_lo : i32 to index\n"
        << "        %tok = memref.load %arg2[%idx_pos] : memref<?xi32, #spirv.storage_class<StorageBuffer>>\n"
        << "        %is_pad = arith.cmpi eq, %tok, %arg5 : i32\n"
        << "        %val = scf.if %is_pad -> (" << ety << ") {\n"
        << "          scf.yield %zero_e : " << ety << "\n"
        << "        } else {\n"
        << "          %w_row = arith.muli %tok, %arg4 : i32\n"
        << "          %w_off = arith.addi %w_row, %col : i32\n"
        << "          %w_idx = arith.index_cast %w_off : i32 to index\n"
        << "          %wv = memref.load %arg1[%w_idx] : " << ebuf << "\n"
        << "          scf.yield %wv : " << ety << "\n"
        << "        }\n"
        << "        %dst_idx = arith.index_cast %gid : i32 to index\n"
        << "        memref.store %val, %arg0[%dst_idx] : " << ebuf << "\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::elem_f16 || kind == GeneralStructuredKind::elem_bf16) {
    // Args: 0=dst(f16), 1=a(f16), 2=b(f16), 3=count, 4=op(0=add,1=mul,2=scmul), 5=scalar_f32_bits
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg3 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c1_i32 = arith.constant 1 : i32\n"
        << "        %c2_i32 = arith.constant 2 : i32\n"
        << "        %idx = arith.index_cast %gid : i32 to index\n";
    emit_load_f32("%av", "%arg1", "%idx", "        ");
    out << "        %sc = arith.bitcast %arg5 : i32 to f32\n"
        << "        %is_scmul = arith.cmpi eq, %arg4, %c2_i32 : i32\n"
        << "        %res = scf.if %is_scmul -> (f32) {\n"
        << "          %sm = arith.mulf %av, %sc : f32\n"
        << "          scf.yield %sm : f32\n"
        << "        } else {\n";
    emit_load_f32("%bv", "%arg2", "%idx", "          ");
    out << "          %is_mul = arith.cmpi eq, %arg4, %c1_i32 : i32\n"
        << "          %bm = scf.if %is_mul -> (f32) {\n"
        << "            %prod = arith.mulf %av, %bv : f32\n"
        << "            scf.yield %prod : f32\n"
        << "          } else {\n"
        << "            %sb = arith.mulf %sc, %bv : f32\n"
        << "            %sum = arith.addf %av, %sb : f32\n"
        << "            scf.yield %sum : f32\n"
        << "          }\n"
        << "          scf.yield %bm : f32\n"
        << "        }\n";
    emit_store_f32("%res", "%arg0", "%idx", "        ");
    out << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::cat2_u32 || kind == GeneralStructuredKind::cat2_u16) {
    // Args: 0=dst, 1=src0, 2=src1, 3=total_elems, 4=dim0, 5=dim1, 6=inner
    const bool cat_i16 = kind == GeneralStructuredKind::cat2_u16;
    const char* const cty = cat_i16 ? "i16" : "i32";
    const char* const cbuf =
        cat_i16 ? "memref<?xi16, #spirv.storage_class<StorageBuffer>>"
                : "memref<?xi32, #spirv.storage_class<StorageBuffer>>";
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg3 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %dim_sum = arith.addi %arg4, %arg5 : i32\n"
        << "        %inner_i = arith.remui %gid, %arg6 : i32\n"
        << "        %q = arith.divui %gid, %arg6 : i32\n"
        << "        %cat_i = arith.remui %q, %dim_sum : i32\n"
        << "        %outer_i = arith.divui %q, %dim_sum : i32\n"
        << "        %in_first = arith.cmpi ult, %cat_i, %arg4 : i32\n"
        << "        %val = scf.if %in_first -> (" << cty << ") {\n"
        << "          %o0 = arith.muli %outer_i, %arg4 : i32\n"
        << "          %c0 = arith.addi %o0, %cat_i : i32\n"
        << "          %s0 = arith.muli %c0, %arg6 : i32\n"
        << "          %p0 = arith.addi %s0, %inner_i : i32\n"
        << "          %i0 = arith.index_cast %p0 : i32 to index\n"
        << "          %v0 = memref.load %arg1[%i0] : " << cbuf << "\n"
        << "          scf.yield %v0 : " << cty << "\n"
        << "        } else {\n"
        << "          %cat1 = arith.subi %cat_i, %arg4 : i32\n"
        << "          %o1 = arith.muli %outer_i, %arg5 : i32\n"
        << "          %c1 = arith.addi %o1, %cat1 : i32\n"
        << "          %s1 = arith.muli %c1, %arg6 : i32\n"
        << "          %p1 = arith.addi %s1, %inner_i : i32\n"
        << "          %i1 = arith.index_cast %p1 : i32 to index\n"
        << "          %v1 = memref.load %arg2[%i1] : " << cbuf << "\n"
        << "          scf.yield %v1 : " << cty << "\n"
        << "        }\n"
        << "        %d_idx = arith.index_cast %gid : i32 to index\n"
        << "        memref.store %val, %arg0[%d_idx] : " << cbuf << "\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::gelu_f32 || kind == GeneralStructuredKind::act_f16 ||
      kind == GeneralStructuredKind::act_bf16) {
    // Args: 0=dst, 1=src, 2=count, 3=mode (0=gelu_exact, 1=gelu_tanh, 2=silu, 3=neg, 4=cos, 5=sin)
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg2 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0_i32 = arith.constant 0 : i32\n"
        << "        %c2_i32 = arith.constant 2 : i32\n"
        << "        %c3_i32 = arith.constant 3 : i32\n"
        << "        %c4_i32 = arith.constant 4 : i32\n"
        << "        %idx = arith.index_cast %gid : i32 to index\n";
    emit_load_f32("%x32", "%arg1", "%idx", "        ");
    out << "        %is_ge3 = arith.cmpi uge, %arg3, %c3_i32 : i32\n"
        << "        %y32 = scf.if %is_ge3 -> (f32) {\n"
        << "          %is_neg = arith.cmpi eq, %arg3, %c3_i32 : i32\n"
        << "          %v3 = scf.if %is_neg -> (f32) {\n"
        << "            %nv = arith.negf %x32 : f32\n"
        << "            scf.yield %nv : f32\n"
        << "          } else {\n"
        << "            %is_cos = arith.cmpi eq, %arg3, %c4_i32 : i32\n"
        << "            %v4 = scf.if %is_cos -> (f32) {\n"
        << "              %cv = math.cos %x32 : f32\n"
        << "              scf.yield %cv : f32\n"
        << "            } else {\n"
        << "              %sv = math.sin %x32 : f32\n"
        << "              scf.yield %sv : f32\n"
        << "            }\n"
        << "            scf.yield %v4 : f32\n"
        << "          }\n"
        << "          scf.yield %v3 : f32\n"
        << "        } else {\n"
        << "        %half64 = arith.constant 5.000000e-01 : f64\n"
        << "        %one64 = arith.constant 1.000000e+00 : f64\n"
        << "        %zero64 = arith.constant 0.000000e+00 : f64\n"
        << "        %two64 = arith.constant 2.000000e+00 : f64\n"
        << "        %x = arith.extf %x32 : f32 to f64\n"
        << "        %is_silu = arith.cmpi eq, %arg3, %c2_i32 : i32\n"
        << "        %y64 = scf.if %is_silu -> (f64) {\n"
        << "          %k_smax = arith.constant 80.0 : f64\n"
        << "          %k_smin = arith.constant -80.0 : f64\n"
        << "          %nx = arith.negf %x : f64\n"
        << "          %s_hi = arith.cmpf ogt, %nx, %k_smax : f64\n"
        << "          %nx1 = arith.select %s_hi, %k_smax, %nx : f64\n"
        << "          %s_lo = arith.cmpf olt, %nx1, %k_smin : f64\n"
        << "          %nxc = arith.select %s_lo, %k_smin, %nx1 : f64\n"
        << "          %nx32 = arith.truncf %nxc : f64 to f32\n"
        << "          %se32 = math.exp %nx32 : f32\n"
        << "          %se64 = arith.extf %se32 : f32 to f64\n"
        << "          %sden = arith.addf %one64, %se64 : f64\n"
        << "          %ys = arith.divf %x, %sden : f64\n"
        << "          scf.yield %ys : f64\n"
        << "        } else {\n"
        << "          %use_tanh = arith.cmpi ne, %arg3, %c0_i32 : i32\n"
        << "          %yg = scf.if %use_tanh -> (f64) {\n"
        << "            %k_s2pi = arith.constant 0.7978845608028654 : f64\n"
        << "            %k_c3 = arith.constant 0.044715 : f64\n"
        << "            %k_hi = arith.constant 9.0 : f64\n"
        << "            %k_lo = arith.constant -9.0 : f64\n"
        << "            %x2 = arith.mulf %x, %x : f64\n"
        << "            %x3 = arith.mulf %x2, %x : f64\n"
        << "            %cx3 = arith.mulf %k_c3, %x3 : f64\n"
        << "            %inner = arith.addf %x, %cx3 : f64\n"
        << "            %u = arith.mulf %k_s2pi, %inner : f64\n"
        << "            %gt_hi = arith.cmpf ogt, %u, %k_hi : f64\n"
        << "            %u1 = arith.select %gt_hi, %k_hi, %u : f64\n"
        << "            %lt_lo = arith.cmpf olt, %u1, %k_lo : f64\n"
        << "            %uc = arith.select %lt_lo, %k_lo, %u1 : f64\n"
        << "            %u2_64 = arith.mulf %two64, %uc : f64\n"
        << "            %u2_32 = arith.truncf %u2_64 : f64 to f32\n"
        << "            %e32 = math.exp %u2_32 : f32\n"
        << "            %e64 = arith.extf %e32 : f32 to f64\n"
        << "            %num = arith.subf %e64, %one64 : f64\n"
        << "            %den = arith.addf %e64, %one64 : f64\n"
        << "            %th = arith.divf %num, %den : f64\n"
        << "            %one_p = arith.addf %one64, %th : f64\n"
        << "            %hx = arith.mulf %half64, %x : f64\n"
        << "            %yt = arith.mulf %hx, %one_p : f64\n"
        << "            scf.yield %yt : f64\n"
        << "          } else {\n"
        << "            %k_inv_s2 = arith.constant 0.7071067811865475 : f64\n"
        << "            %k_p = arith.constant 0.3275911 : f64\n"
        << "            %k_a1 = arith.constant 0.254829592 : f64\n"
        << "            %k_a2 = arith.constant -0.284496736 : f64\n"
        << "            %k_a3 = arith.constant 1.421413741 : f64\n"
        << "            %k_a4 = arith.constant -1.453152027 : f64\n"
        << "            %k_a5 = arith.constant 1.061405429 : f64\n"
        << "            %k_zmax = arith.constant 4.5 : f64\n"
        << "            %is_neg = arith.cmpf olt, %x, %zero64 : f64\n"
        << "            %neg_x = arith.negf %x : f64\n"
        << "            %ax = arith.select %is_neg, %neg_x, %x : f64\n"
        << "            %z_raw = arith.mulf %ax, %k_inv_s2 : f64\n"
        << "            %z_gt = arith.cmpf ogt, %z_raw, %k_zmax : f64\n"
        << "            %z = arith.select %z_gt, %k_zmax, %z_raw : f64\n"
        << "            %pz = arith.mulf %k_p, %z : f64\n"
        << "            %one_pz = arith.addf %one64, %pz : f64\n"
        << "            %t = arith.divf %one64, %one_pz : f64\n"
        << "            %p4 = arith.mulf %k_a5, %t : f64\n"
        << "            %s4 = arith.addf %p4, %k_a4 : f64\n"
        << "            %p3 = arith.mulf %s4, %t : f64\n"
        << "            %s3 = arith.addf %p3, %k_a3 : f64\n"
        << "            %p2 = arith.mulf %s3, %t : f64\n"
        << "            %s2 = arith.addf %p2, %k_a2 : f64\n"
        << "            %p1 = arith.mulf %s2, %t : f64\n"
        << "            %s1 = arith.addf %p1, %k_a1 : f64\n"
        << "            %poly = arith.mulf %s1, %t : f64\n"
        << "            %z2 = arith.mulf %z, %z : f64\n"
        << "            %nz2 = arith.negf %z2 : f64\n"
        << "            %nz2_32 = arith.truncf %nz2 : f64 to f32\n"
        << "            %ez32 = math.exp %nz2_32 : f32\n"
        << "            %ez64 = arith.extf %ez32 : f32 to f64\n"
        << "            %rem = arith.mulf %poly, %ez64 : f64\n"
        << "            %erf_pos = arith.subf %one64, %rem : f64\n"
        << "            %erf_neg = arith.negf %erf_pos : f64\n"
        << "            %erf_v = arith.select %is_neg, %erf_neg, %erf_pos : f64\n"
        << "            %one_e = arith.addf %one64, %erf_v : f64\n"
        << "            %hx = arith.mulf %half64, %x : f64\n"
        << "            %ye = arith.mulf %hx, %one_e : f64\n"
        << "            scf.yield %ye : f64\n"
        << "          }\n"
        << "          scf.yield %yg : f64\n"
        << "        }\n"
        << "        %y32_a = arith.truncf %y64 : f64 to f32\n"
        << "        scf.yield %y32_a : f32\n"
        << "        }\n";
    emit_store_f32("%y32", "%arg0", "%idx", "        ");
    out << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::argmax_f32 || kind == GeneralStructuredKind::argmax_f16 ||
      kind == GeneralStructuredKind::argmax_bf16) {
    // Args: 0=dst(i32 pairs for i64), 1=src(f32/f16), 2=row_count, 3=col_count
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg2 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0_i32 = arith.constant 0 : i32\n"
        << "        %c1_i32 = arith.constant 1 : i32\n"
        << "        %c2_i32 = arith.constant 2 : i32\n"
        << "        %c1_idx = arith.constant 1 : index\n"
        << "        %cols_idx = arith.index_cast %arg3 : i32 to index\n"
        << "        %row_base = arith.muli %gid, %arg3 : i32\n"
        << "        %base_idx = arith.index_cast %row_base : i32 to index\n";
    emit_load_f32("%first", "%arg1", "%base_idx", "        ");
    out << "        %best_v, %best_i = scf.for %j = %c1_idx to %cols_idx step %c1_idx iter_args(%mv = %first, %mi = %c0_i32) -> (f32, i32) {\n"
        << "          %j32 = arith.index_cast %j : index to i32\n"
        << "          %off32 = arith.addi %row_base, %j32 : i32\n"
        << "          %off = arith.index_cast %off32 : i32 to index\n";
    emit_load_f32("%xv", "%arg1", "%off", "          ");
    out << "          %gt = arith.cmpf ogt, %xv, %mv : f32\n"
        << "          %nv = arith.select %gt, %xv, %mv : f32\n"
        << "          %ni = arith.select %gt, %j32, %mi : i32\n"
        << "          scf.yield %nv, %ni : f32, i32\n"
        << "        }\n"
        << "        %out_lo = arith.muli %gid, %c2_i32 : i32\n"
        << "        %out_hi = arith.addi %out_lo, %c1_i32 : i32\n"
        << "        %lo_idx = arith.index_cast %out_lo : i32 to index\n"
        << "        %hi_idx = arith.index_cast %out_hi : i32 to index\n"
        << "        memref.store %best_i, %arg0[%lo_idx] : memref<?xi32, #spirv.storage_class<StorageBuffer>>\n"
        << "        memref.store %c0_i32, %arg0[%hi_idx] : memref<?xi32, #spirv.storage_class<StorageBuffer>>\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::bwd_elem_f32 ||
      kind == GeneralStructuredKind::bwd_elem_f16 ||
      kind == GeneralStructuredKind::bwd_elem_bf16) {
    // Args: 0=dst, 1=a, 2=b, 3=c, 4=count, 5=mode, 6=scalar_bits
    // mode: 0=add_alpha(a+s*b), 1=add_scalar(a+s), 2=lerp(a+s*(b-a)),
    //       3=addcmul(a+s*b*c), 4=addcdiv(a+s*b/c), 5=silu_bwd(a=dy,b=x),
    //       6=gelu_bwd_exact(a=dy,b=x), 7=mse_fwd((a-b)^2), 8=mul_scalar(a*s),
    //       9=fill(s), 10=sqrt(a), 11=mul_0d_tensor(a*b[0]*s), 12=max(a,b),
    //       13=clamp_max(min(a,s)), 14=clamp_min(max(a,s)), 15=div_scalar(a/s),
    //       16=reciprocal(1/a), 17=scalar_div(s/a), 18=pow(a, s)
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg4 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0_idx = arith.constant 0 : index\n"
        << "        %idx = arith.index_cast %gid : i32 to index\n";
    emit_load_f32("%av", "%arg1", "%idx", "        ");
    out << "        %sv = arith.bitcast %arg6 : i32 to f32\n"
        << "        %c11 = arith.constant 11 : i32\n"
        << "        %is_m11 = arith.cmpi eq, %arg5, %c11 : i32\n"
        << "        %out_v = scf.if %is_m11 -> (f32) {\n";
    emit_load_f32("%b0v", "%arg2", "%c0_idx", "          ");
    out << "          %b0s = arith.mulf %b0v, %sv : f32\n"
        << "          %v11 = arith.mulf %av, %b0s : f32\n"
        << "          scf.yield %v11 : f32\n"
        << "        } else {\n";
    emit_load_f32("%bv", "%arg2", "%idx", "        ");
    emit_load_f32("%cv", "%arg3", "%idx", "        ");
    out << "        %c0 = arith.constant 0 : i32\n"
        << "        %c1 = arith.constant 1 : i32\n"
        << "        %c2 = arith.constant 2 : i32\n"
        << "        %c3 = arith.constant 3 : i32\n"
        << "        %c4 = arith.constant 4 : i32\n"
        << "        %c5 = arith.constant 5 : i32\n"
        << "        %c6 = arith.constant 6 : i32\n"
        << "        %c7 = arith.constant 7 : i32\n"
        << "        %c8 = arith.constant 8 : i32\n"
        << "        %c9 = arith.constant 9 : i32\n"
        << "        %c10 = arith.constant 10 : i32\n"
        << "        %c12 = arith.constant 12 : i32\n"
        << "        %c13 = arith.constant 13 : i32\n"
        << "        %c14 = arith.constant 14 : i32\n"
        << "        %c15 = arith.constant 15 : i32\n"
        << "        %c16 = arith.constant 16 : i32\n"
        << "        %c17 = arith.constant 17 : i32\n"
        << "        %m0 = arith.cmpi eq, %arg5, %c0 : i32\n"
        << "        %out_rest = scf.if %m0 -> (f32) {\n"
        << "          %r0 = math.fma %sv, %bv, %av : f32\n"
        << "          scf.yield %r0 : f32\n"
        << "        } else {\n"
        << "          %m1 = arith.cmpi eq, %arg5, %c1 : i32\n"
        << "          %r1 = scf.if %m1 -> (f32) {\n"
        << "            %v1 = arith.addf %av, %sv : f32\n"
        << "            scf.yield %v1 : f32\n"
        << "          } else {\n"
        << "            %m2 = arith.cmpi eq, %arg5, %c2 : i32\n"
        << "            %r2 = scf.if %m2 -> (f32) {\n"
        << "              %diff = arith.subf %bv, %av : f32\n"
        << "              %v2 = math.fma %sv, %diff, %av : f32\n"
        << "              scf.yield %v2 : f32\n"
        << "            } else {\n"
        << "              %m3 = arith.cmpi eq, %arg5, %c3 : i32\n"
        << "              %r3 = scf.if %m3 -> (f32) {\n"
        << "                %bc = arith.mulf %bv, %cv : f32\n"
        << "                %v3 = math.fma %sv, %bc, %av : f32\n"
        << "                scf.yield %v3 : f32\n"
        << "              } else {\n"
        << "                %m4 = arith.cmpi eq, %arg5, %c4 : i32\n"
        << "                %r4 = scf.if %m4 -> (f32) {\n"
        << "                  %q = arith.divf %bv, %cv : f32\n"
        << "                  %v4 = math.fma %sv, %q, %av : f32\n"
        << "                  scf.yield %v4 : f32\n"
        << "                } else {\n"
        << "                  %m5 = arith.cmpi eq, %arg5, %c5 : i32\n"
        << "                  %r5 = scf.if %m5 -> (f32) {\n"
        << "                    %one64 = arith.constant 1.000000e+00 : f64\n"
        << "                    %k_hi = arith.constant 80.0 : f64\n"
        << "                    %k_lo = arith.constant -80.0 : f64\n"
        << "                    %dy64 = arith.extf %av : f32 to f64\n"
        << "                    %x64 = arith.extf %bv : f32 to f64\n"
        << "                    %nx = arith.negf %x64 : f64\n"
        << "                    %hi = arith.cmpf ogt, %nx, %k_hi : f64\n"
        << "                    %nx1 = arith.select %hi, %k_hi, %nx : f64\n"
        << "                    %lo = arith.cmpf olt, %nx1, %k_lo : f64\n"
        << "                    %nxc = arith.select %lo, %k_lo, %nx1 : f64\n"
        << "                    %nxc32 = arith.truncf %nxc : f64 to f32\n"
        << "                    %ex32 = math.exp %nxc32 : f32\n"
        << "                    %ex64 = arith.extf %ex32 : f32 to f64\n"
        << "                    %den = arith.addf %one64, %ex64 : f64\n"
        << "                    %sig = arith.divf %one64, %den : f64\n"
        << "                    %oms = arith.subf %one64, %sig : f64\n"
        << "                    %xoms = arith.mulf %x64, %oms : f64\n"
        << "                    %fac = arith.addf %one64, %xoms : f64\n"
        << "                    %ds = arith.mulf %sig, %fac : f64\n"
        << "                    %dx64 = arith.mulf %dy64, %ds : f64\n"
        << "                    %v5 = arith.truncf %dx64 : f64 to f32\n"
        << "                    scf.yield %v5 : f32\n"
        << "                  } else {\n"
        << "                    %m6 = arith.cmpi eq, %arg5, %c6 : i32\n"
        << "                    %r6 = scf.if %m6 -> (f32) {\n"
        << "                      %zero64 = arith.constant 0.000000e+00 : f64\n"
        << "                      %half64 = arith.constant 5.000000e-01 : f64\n"
        << "                      %one64 = arith.constant 1.000000e+00 : f64\n"
        << "                      %inv_sqrt2 = arith.constant 0.7071067811865475244 : f64\n"
        << "                      %inv_sqrt2pi = arith.constant 0.3989422804014326779 : f64\n"
        << "                      %k_p = arith.constant 0.3275911 : f64\n"
        << "                      %k_a1 = arith.constant 0.254829592 : f64\n"
        << "                      %k_a2 = arith.constant -0.284496736 : f64\n"
        << "                      %k_a3 = arith.constant 1.421413741 : f64\n"
        << "                      %k_a4 = arith.constant -1.453152027 : f64\n"
        << "                      %k_a5 = arith.constant 1.061405429 : f64\n"
        << "                      %dy64 = arith.extf %av : f32 to f64\n"
        << "                      %x64 = arith.extf %bv : f32 to f64\n"
        << "                      %is_neg = arith.cmpf olt, %x64, %zero64 : f64\n"
        << "                      %ax = arith.negf %x64 : f64\n"
        << "                      %abs_x = arith.select %is_neg, %ax, %x64 : f64\n"
        << "                      %z = arith.mulf %abs_x, %inv_sqrt2 : f64\n"
        << "                      %pz = arith.mulf %k_p, %z : f64\n"
        << "                      %tden = arith.addf %one64, %pz : f64\n"
        << "                      %t = arith.divf %one64, %tden : f64\n"
        << "                      %p4 = arith.mulf %k_a5, %t : f64\n"
        << "                      %s4 = arith.addf %p4, %k_a4 : f64\n"
        << "                      %p3 = arith.mulf %s4, %t : f64\n"
        << "                      %s3 = arith.addf %p3, %k_a3 : f64\n"
        << "                      %p2 = arith.mulf %s3, %t : f64\n"
        << "                      %s2 = arith.addf %p2, %k_a2 : f64\n"
        << "                      %p1 = arith.mulf %s2, %t : f64\n"
        << "                      %s1 = arith.addf %p1, %k_a1 : f64\n"
        << "                      %poly = arith.mulf %s1, %t : f64\n"
        << "                      %z2 = arith.mulf %z, %z : f64\n"
        << "                      %nz2 = arith.negf %z2 : f64\n"
        << "                      %nz2_32 = arith.truncf %nz2 : f64 to f32\n"
        << "                      %ez32 = math.exp %nz2_32 : f32\n"
        << "                      %ez64 = arith.extf %ez32 : f32 to f64\n"
        << "                      %rem = arith.mulf %poly, %ez64 : f64\n"
        << "                      %erf_p = arith.subf %one64, %rem : f64\n"
        << "                      %erf_n = arith.negf %erf_p : f64\n"
        << "                      %erf_v = arith.select %is_neg, %erf_n, %erf_p : f64\n"
        << "                      %one_e = arith.addf %one64, %erf_v : f64\n"
        << "                      %cdf = arith.mulf %half64, %one_e : f64\n"
        << "                      %pdf = arith.mulf %inv_sqrt2pi, %ez64 : f64\n"
        << "                      %xpdf = arith.mulf %x64, %pdf : f64\n"
        << "                      %dg = arith.addf %cdf, %xpdf : f64\n"
        << "                      %dx64 = arith.mulf %dy64, %dg : f64\n"
        << "                      %v6 = arith.truncf %dx64 : f64 to f32\n"
        << "                      scf.yield %v6 : f32\n"
        << "                    } else {\n"
        << "                      %m7 = arith.cmpi eq, %arg5, %c7 : i32\n"
        << "                      %r7 = scf.if %m7 -> (f32) {\n"
        << "                        %dm = arith.subf %av, %bv : f32\n"
        << "                        %v7 = arith.mulf %dm, %dm : f32\n"
        << "                        scf.yield %v7 : f32\n"
        << "                      } else {\n"
        << "                        %m8 = arith.cmpi eq, %arg5, %c8 : i32\n"
        << "                        %r8 = scf.if %m8 -> (f32) {\n"
        << "                          %v8 = arith.mulf %av, %sv : f32\n"
        << "                          scf.yield %v8 : f32\n"
        << "                        } else {\n"
        << "                          %m9 = arith.cmpi eq, %arg5, %c9 : i32\n"
        << "                          %r9 = scf.if %m9 -> (f32) {\n"
        << "                            scf.yield %sv : f32\n"
        << "                          } else {\n"
        << "                            %m10 = arith.cmpi eq, %arg5, %c10 : i32\n"
        << "                            %r10 = scf.if %m10 -> (f32) {\n"
        << "                              %v10 = math.sqrt %av : f32\n"
        << "                              scf.yield %v10 : f32\n"
        << "                            } else {\n"
        << "                              %m12 = arith.cmpi eq, %arg5, %c12 : i32\n"
        << "                              %r12 = scf.if %m12 -> (f32) {\n"
        << "                                %gt12 = arith.cmpf ogt, %av, %bv : f32\n"
        << "                                %v12 = arith.select %gt12, %av, %bv : f32\n"
        << "                                scf.yield %v12 : f32\n"
        << "                              } else {\n"
        << "                                %m13 = arith.cmpi eq, %arg5, %c13 : i32\n"
        << "                                %r13 = scf.if %m13 -> (f32) {\n"
        << "                                  %lt13 = arith.cmpf olt, %av, %sv : f32\n"
        << "                                  %v13 = arith.select %lt13, %av, %sv : f32\n"
        << "                                  scf.yield %v13 : f32\n"
        << "                                } else {\n"
        << "                                  %m14 = arith.cmpi eq, %arg5, %c14 : i32\n"
        << "                                  %r14 = scf.if %m14 -> (f32) {\n"
        << "                                    %gt14 = arith.cmpf ogt, %av, %sv : f32\n"
        << "                                    %v14 = arith.select %gt14, %av, %sv : f32\n"
        << "                                    scf.yield %v14 : f32\n"
        << "                                  } else {\n"
        << "                                    %m15 = arith.cmpi eq, %arg5, %c15 : i32\n"
        << "                                    %r15 = scf.if %m15 -> (f32) {\n"
        << "                                      %v15 = arith.divf %av, %sv : f32\n"
        << "                                      scf.yield %v15 : f32\n"
        << "                                    } else {\n"
        << "                                      %m16 = arith.cmpi eq, %arg5, %c16 : i32\n"
        << "                                      %r16 = scf.if %m16 -> (f32) {\n"
        << "                                        %one32 = arith.constant 1.000000e+00 : f32\n"
        << "                                        %v16 = arith.divf %one32, %av : f32\n"
        << "                                        scf.yield %v16 : f32\n"
        << "                                      } else {\n"
        << "                                        %m17 = arith.cmpi eq, %arg5, %c17 : i32\n"
        << "                                        %r17 = scf.if %m17 -> (f32) {\n"
        << "                                          %v17 = arith.divf %sv, %av : f32\n"
        << "                                          scf.yield %v17 : f32\n"
        << "                                        } else {\n"
        << "                                          %k_one = arith.constant 1.000000e+00 : f32\n"
        << "                                          %k_m1 = arith.constant -1.000000e+00 : f32\n"
        << "                                          %k_m2 = arith.constant -2.000000e+00 : f32\n"
        << "                                          %k_mhalf = arith.constant -5.000000e-01 : f32\n"
        << "                                          %k_2 = arith.constant 2.000000e+00 : f32\n"
        << "                                          %k_3 = arith.constant 3.000000e+00 : f32\n"
        << "                                          %k_half = arith.constant 5.000000e-01 : f32\n"
        << "                                          %is_m1 = arith.cmpf oeq, %sv, %k_m1 : f32\n"
        << "                                          %p0 = scf.if %is_m1 -> (f32) {\n"
        << "                                            %inv = arith.divf %k_one, %av : f32\n"
        << "                                            scf.yield %inv : f32\n"
        << "                                          } else {\n"
        << "                                            %is_sq = arith.cmpf oeq, %sv, %k_2 : f32\n"
        << "                                            %p1 = scf.if %is_sq -> (f32) {\n"
        << "                                              %sq = arith.mulf %av, %av : f32\n"
        << "                                              scf.yield %sq : f32\n"
        << "                                            } else {\n"
        << "                                              %is_cb = arith.cmpf oeq, %sv, %k_3 : f32\n"
        << "                                              %p1b = scf.if %is_cb -> (f32) {\n"
        << "                                                %sq3 = arith.mulf %av, %av : f32\n"
        << "                                                %cb3 = arith.mulf %sq3, %av : f32\n"
        << "                                                scf.yield %cb3 : f32\n"
        << "                                              } else {\n"
        << "                                                %is_m2 = arith.cmpf oeq, %sv, %k_m2 : f32\n"
        << "                                                %p1c = scf.if %is_m2 -> (f32) {\n"
        << "                                                  %sq2 = arith.mulf %av, %av : f32\n"
        << "                                                  %inv2 = arith.divf %k_one, %sq2 : f32\n"
        << "                                                  scf.yield %inv2 : f32\n"
        << "                                                } else {\n"
        << "                                                  %is_mh = arith.cmpf oeq, %sv, %k_mhalf : f32\n"
        << "                                                  %p1d = scf.if %is_mh -> (f32) {\n"
        << "                                                    %rtm = math.sqrt %av : f32\n"
        << "                                                    %rsq = arith.divf %k_one, %rtm : f32\n"
        << "                                                    scf.yield %rsq : f32\n"
        << "                                                  } else {\n"
        << "                                                    %is_rt = arith.cmpf oeq, %sv, %k_half : f32\n"
        << "                                                    %p2 = scf.if %is_rt -> (f32) {\n"
        << "                                                      %rt = math.sqrt %av : f32\n"
        << "                                                      scf.yield %rt : f32\n"
        << "                                                    } else {\n"
        << "                                                      %pw = math.powf %av, %sv : f32\n"
        << "                                                      scf.yield %pw : f32\n"
        << "                                                    }\n"
        << "                                                    scf.yield %p2 : f32\n"
        << "                                                  }\n"
        << "                                                  scf.yield %p1d : f32\n"
        << "                                                }\n"
        << "                                                scf.yield %p1c : f32\n"
        << "                                              }\n"
        << "                                              scf.yield %p1b : f32\n"
        << "                                            }\n"
        << "                                            scf.yield %p1 : f32\n"
        << "                                          }\n"
        << "                                          scf.yield %p0 : f32\n"
        << "                                        }\n"
        << "                                        scf.yield %r17 : f32\n"
        << "                                      }\n"
        << "                                      scf.yield %r16 : f32\n"
        << "                                    }\n"
        << "                                    scf.yield %r15 : f32\n"
        << "                                  }\n"
        << "                                  scf.yield %r14 : f32\n"
        << "                                }\n"
        << "                                scf.yield %r13 : f32\n"
        << "                              }\n"
        << "                              scf.yield %r12 : f32\n"
        << "                            }\n"
        << "                            scf.yield %r10 : f32\n"
        << "                          }\n"
        << "                          scf.yield %r9 : f32\n"
        << "                        }\n"
        << "                        scf.yield %r8 : f32\n"
        << "                      }\n"
        << "                      scf.yield %r7 : f32\n"
        << "                    }\n"
        << "                    scf.yield %r6 : f32\n"
        << "                  }\n"
        << "                  scf.yield %r5 : f32\n"
        << "                }\n"
        << "                scf.yield %r4 : f32\n"
        << "              }\n"
        << "              scf.yield %r3 : f32\n"
        << "            }\n"
        << "            scf.yield %r2 : f32\n"
        << "          }\n"
        << "          scf.yield %r1 : f32\n"
        << "        }\n"
        << "        scf.yield %out_rest : f32\n"
        << "        }\n";
    emit_store_f32("%out_v", "%arg0", "%idx", "        ");
    out << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::softmax_bwd_f32 ||
      kind == GeneralStructuredKind::softmax_bwd_f16 ||
      kind == GeneralStructuredKind::softmax_bwd_bf16) {
    // Args: 0=dst(dx), 1=grad(dy), 2=y(out), 3=rows, 4=cols, 5=is_log
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg3 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0_i32 = arith.constant 0 : i32\n"
        << "        %c0_idx = arith.constant 0 : index\n"
        << "        %c1_idx = arith.constant 1 : index\n"
        << "        %zero64 = arith.constant 0.000000e+00 : f64\n"
        << "        %cols_idx = arith.index_cast %arg4 : i32 to index\n"
        << "        %row_base = arith.muli %gid, %arg4 : i32\n"
        << "        %is_log = arith.cmpi ne, %arg5, %c0_i32 : i32\n"
        << "        %acc = scf.for %j = %c0_idx to %cols_idx step %c1_idx iter_args(%s = %zero64) -> (f64) {\n"
        << "          %j32 = arith.index_cast %j : index to i32\n"
        << "          %off32 = arith.addi %row_base, %j32 : i32\n"
        << "          %off = arith.index_cast %off32 : i32 to index\n";
    emit_load_f32("%dy", "%arg1", "%off", "          ");
    out << "          %dy64 = arith.extf %dy : f32 to f64\n"
        << "          %sn = arith.addf %s, %dy64 : f64\n"
        << "          scf.yield %sn : f64\n"
        << "        }\n"
        << "        scf.for %j = %c0_idx to %cols_idx step %c1_idx {\n"
        << "          %j32 = arith.index_cast %j : index to i32\n"
        << "          %off32 = arith.addi %row_base, %j32 : i32\n"
        << "          %off = arith.index_cast %off32 : i32 to index\n";
    emit_load_f32("%dy", "%arg1", "%off", "          ");
    emit_load_f32("%yv", "%arg2", "%off", "          ");
    out << "          %dy64 = arith.extf %dy : f32 to f64\n"
        << "          %scale64 = scf.if %is_log -> (f64) {\n"
        << "            %ey32 = math.exp %yv : f32\n"
        << "            %ey64 = arith.extf %ey32 : f32 to f64\n"
        << "            scf.yield %ey64 : f64\n"
        << "          } else {\n"
        << "            %yv64 = arith.extf %yv : f32 to f64\n"
        << "            scf.yield %yv64 : f64\n"
        << "          }\n"
        << "          %sub_t = arith.mulf %scale64, %acc : f64\n"
        << "          %dx64 = arith.subf %dy64, %sub_t : f64\n"
        << "          %dx32 = arith.truncf %dx64 : f64 to f32\n";
    emit_store_f32("%dx32", "%arg0", "%off", "          ");
    out << "        }\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::nll_loss_f32 ||
      kind == GeneralStructuredKind::nll_loss_bf16) {
    // Args: 0=out0, 1=out1, 2=logp_or_gradout, 3=target_i64(i32 pairs), 4=aux_tw,
    //       5=nframe, 6=nclasses, 7=ignore_idx, 8=flags (bit0=is_bwd, bit1=size_average)
    out << "      %c0_i32 = arith.constant 0 : i32\n"
        << "      %c1_i32 = arith.constant 1 : i32\n"
        << "      %c2_i32 = arith.constant 2 : i32\n"
        << "      %c0_idx = arith.constant 0 : index\n"
        << "      %c1_idx = arith.constant 1 : index\n"
        << "      %zero_f32 = arith.constant 0.000000e+00 : f32\n"
        << "      %zero64 = arith.constant 0.000000e+00 : f64\n"
        << "      %one64 = arith.constant 1.000000e+00 : f64\n"
        << "      %bwd_bit = arith.andi %arg8, %c1_i32 : i32\n"
        << "      %is_bwd = arith.cmpi ne, %bwd_bit, %c0_i32 : i32\n"
        << "      %avg_bit = arith.andi %arg8, %c2_i32 : i32\n"
        << "      %is_avg = arith.cmpi ne, %avg_bit, %c0_i32 : i32\n"
        << "      scf.if %is_bwd {\n"
        << "        %total = arith.muli %arg5, %arg6 : i32\n"
        << "        %ok = arith.cmpi ult, %gid, %total : i32\n"
        << "        scf.if %ok {\n"
        << "          %r = arith.divui %gid, %arg6 : i32\n"
        << "          %c = arith.remui %gid, %arg6 : i32\n"
        << "          %t_lo = arith.muli %r, %c2_i32 : i32\n"
        << "          %t_idx = arith.index_cast %t_lo : i32 to index\n"
        << "          %tgt = memref.load %arg3[%t_idx] : memref<?xi32, #spirv.storage_class<StorageBuffer>>\n"
        << "          %not_ign = arith.cmpi ne, %tgt, %arg7 : i32\n"
        << "          %hit_c = arith.cmpi eq, %tgt, %c : i32\n"
        << "          %hit = arith.andi %not_ign, %hit_c : i1\n"
        << "          %gval = scf.if %hit -> (f32) {\n";
    emit_load_f32("%go", "%arg2", "%c0_idx", "            ");
    emit_load_f32("%tw", "%arg4", "%c0_idx", "            ");
    out << "            %go64 = arith.extf %go : f32 to f64\n"
        << "            %tw64 = arith.extf %tw : f32 to f64\n"
        << "            %ngo = arith.negf %go64 : f64\n"
        << "            %tw_pos = arith.cmpf ogt, %tw64, %zero64 : f64\n"
        << "            %do_div = arith.andi %is_avg, %tw_pos : i1\n"
        << "            %den = arith.select %do_div, %tw64, %one64 : f64\n"
        << "            %q = arith.divf %ngo, %den : f64\n"
        << "            %q32 = arith.truncf %q : f64 to f32\n"
        << "            scf.yield %q32 : f32\n"
        << "          } else {\n"
        << "            scf.yield %zero_f32 : f32\n"
        << "          }\n"
        << "          %g_idx = arith.index_cast %gid : i32 to index\n";
    emit_store_f32("%gval", "%arg0", "%g_idx", "          ");
    out << "        }\n"
        << "      } else {\n"
        << "        %is_t0 = arith.cmpi eq, %gid, %c0_i32 : i32\n"
        << "        scf.if %is_t0 {\n"
        << "          %nf_idx = arith.index_cast %arg5 : i32 to index\n"
        << "          %lsum, %wsum = scf.for %ri = %c0_idx to %nf_idx step %c1_idx iter_args(%ls = %zero64, %ws = %zero64) -> (f64, f64) {\n"
        << "            %r32 = arith.index_cast %ri : index to i32\n"
        << "            %t_lo = arith.muli %r32, %c2_i32 : i32\n"
        << "            %t_idx = arith.index_cast %t_lo : i32 to index\n"
        << "            %tgt = memref.load %arg3[%t_idx] : memref<?xi32, #spirv.storage_class<StorageBuffer>>\n"
        << "            %not_ign = arith.cmpi ne, %tgt, %arg7 : i32\n"
        << "            %in_rng = arith.cmpi ult, %tgt, %arg6 : i32\n"
        << "            %valid = arith.andi %not_ign, %in_rng : i1\n"
        << "            %nls, %nws = scf.if %valid -> (f64, f64) {\n"
        << "              %rb = arith.muli %r32, %arg6 : i32\n"
        << "              %off32 = arith.addi %rb, %tgt : i32\n"
        << "              %off = arith.index_cast %off32 : i32 to index\n";
    emit_load_f32("%lp", "%arg2", "%off", "              ");
    out << "              %lp64 = arith.extf %lp : f32 to f64\n"
        << "              %nlp = arith.negf %lp64 : f64\n"
        << "              %ls2 = arith.addf %ls, %nlp : f64\n"
        << "              %ws2 = arith.addf %ws, %one64 : f64\n"
        << "              scf.yield %ls2, %ws2 : f64, f64\n"
        << "            } else {\n"
        << "              scf.yield %ls, %ws : f64, f64\n"
        << "            }\n"
        << "            scf.yield %nls, %nws : f64, f64\n"
        << "          }\n"
        << "          %tw_pos = arith.cmpf ogt, %wsum, %zero64 : f64\n"
        << "          %do_div = arith.andi %is_avg, %tw_pos : i1\n"
        << "          %den = arith.select %do_div, %wsum, %one64 : f64\n"
        << "          %out_l = arith.divf %lsum, %den : f64\n"
        << "          %out_l32 = arith.truncf %out_l : f64 to f32\n"
        << "          %wsum32 = arith.truncf %wsum : f64 to f32\n";
    emit_store_f32("%out_l32", "%arg0", "%c0_idx", "          ");
    emit_store_f32("%wsum32", "%arg1", "%c0_idx", "          ");
    out << "        }\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::norm_bwd_f32 ||
      kind == GeneralStructuredKind::norm_bwd_bf16) {
    // Args: 0=dst0, 1=dst1, 2=dy, 3=x, 4=gamma, 5=rows(M), 6=cols(N), 7=eps(f32), 8=has_gamma_mask, 9=mode
    // mode: 0=LayerNorm dX, 1=RMSNorm dX, 2=LayerNorm dgamma/dbeta, 3=RMSNorm dgamma
    out << "      %c0_i32 = arith.constant 0 : i32\n"
        << "      %c1_i32 = arith.constant 1 : i32\n"
        << "      %c2_i32 = arith.constant 2 : i32\n"
        << "      %c0_idx = arith.constant 0 : index\n"
        << "      %c1_idx = arith.constant 1 : index\n"
        << "      %zero64 = arith.constant 0.000000e+00 : f64\n"
        << "      %one64 = arith.constant 1.000000e+00 : f64\n"
        << "      %n_idx = arith.index_cast %arg6 : i32 to index\n"
        << "      %m_idx = arith.index_cast %arg5 : i32 to index\n"
        << "      %n_f64 = arith.uitofp %arg6 : i32 to f64\n"
        << "      %eps64 = arith.extf %arg7 : f32 to f64\n"
        << "      %is_rms_bit = arith.andi %arg9, %c1_i32 : i32\n"
        << "      %is_rms = arith.cmpi ne, %is_rms_bit, %c0_i32 : i32\n"
        << "      %is_gb_bit = arith.andi %arg9, %c2_i32 : i32\n"
        << "      %is_gb = arith.cmpi ne, %is_gb_bit, %c0_i32 : i32\n"
        << "      scf.if %is_gb {\n"
        << "        %col_ok = arith.cmpi ult, %gid, %arg6 : i32\n"
        << "        scf.if %col_ok {\n"
        << "          %dg, %db = scf.for %ri = %c0_idx to %m_idx step %c1_idx iter_args(%ag = %zero64, %ab = %zero64) -> (f64, f64) {\n"
        << "            %r32 = arith.index_cast %ri : index to i32\n"
        << "            %rb = arith.muli %r32, %arg6 : i32\n"
        << "            %mean = scf.if %is_rms -> (f64) {\n"
        << "              scf.yield %zero64 : f64\n"
        << "            } else {\n"
        << "              %s = scf.for %j = %c0_idx to %n_idx step %c1_idx iter_args(%as = %zero64) -> (f64) {\n"
        << "                %j32 = arith.index_cast %j : index to i32\n"
        << "                %o32 = arith.addi %rb, %j32 : i32\n"
        << "                %oi = arith.index_cast %o32 : i32 to index\n";
    emit_load_f32("%xv", "%arg3", "%oi", "                ");
    out << "                %x64 = arith.extf %xv : f32 to f64\n"
        << "                %ns = arith.addf %as, %x64 : f64\n"
        << "                scf.yield %ns : f64\n"
        << "              }\n"
        << "              %mn = arith.divf %s, %n_f64 : f64\n"
        << "              scf.yield %mn : f64\n"
        << "            }\n"
        << "            %sqsum = scf.for %j = %c0_idx to %n_idx step %c1_idx iter_args(%aq = %zero64) -> (f64) {\n"
        << "              %j32 = arith.index_cast %j : index to i32\n"
        << "              %o32 = arith.addi %rb, %j32 : i32\n"
        << "              %oi = arith.index_cast %o32 : i32 to index\n";
    emit_load_f32("%xv", "%arg3", "%oi", "              ");
    out << "              %x64 = arith.extf %xv : f32 to f64\n"
        << "              %df = arith.subf %x64, %mean : f64\n"
        << "              %sq = arith.mulf %df, %df : f64\n"
        << "              %nq = arith.addf %aq, %sq : f64\n"
        << "              scf.yield %nq : f64\n"
        << "            }\n"
        << "            %var = arith.divf %sqsum, %n_f64 : f64\n"
        << "            %ve = arith.addf %var, %eps64 : f64\n"
        << "            %sd = math.sqrt %ve : f64\n"
        << "            %rstd = arith.divf %one64, %sd : f64\n"
        << "            %co32 = arith.addi %rb, %gid : i32\n"
        << "            %coi = arith.index_cast %co32 : i32 to index\n";
    emit_load_f32("%dyv", "%arg2", "%coi", "            ");
    emit_load_f32("%xcv", "%arg3", "%coi", "            ");
    out << "            %dy64 = arith.extf %dyv : f32 to f64\n"
        << "            %xc64 = arith.extf %xcv : f32 to f64\n"
        << "            %xc_m = arith.subf %xc64, %mean : f64\n"
        << "            %xhat = arith.mulf %xc_m, %rstd : f64\n"
        << "            %t_g = arith.mulf %dy64, %xhat : f64\n"
        << "            %ng = arith.addf %ag, %t_g : f64\n"
        << "            %nb = arith.addf %ab, %dy64 : f64\n"
        << "            scf.yield %ng, %nb : f64, f64\n"
        << "          }\n"
        << "          %col_idx = arith.index_cast %gid : i32 to index\n"
        << "          %wg_bit = arith.andi %arg8, %c1_i32 : i32\n"
        << "          %wg = arith.cmpi ne, %wg_bit, %c0_i32 : i32\n"
        << "          scf.if %wg {\n"
        << "            %dg32 = arith.truncf %dg : f64 to f32\n";
    emit_store_f32("%dg32", "%arg0", "%col_idx", "            ");
    out << "          }\n"
        << "          %wb_bit = arith.andi %arg8, %c2_i32 : i32\n"
        << "          %wb = arith.cmpi ne, %wb_bit, %c0_i32 : i32\n"
        << "          scf.if %wb {\n"
        << "            %db32 = arith.truncf %db : f64 to f32\n";
    emit_store_f32("%db32", "%arg1", "%col_idx", "            ");
    out << "          }\n"
        << "        }\n"
        << "      } else {\n"
        << "        %row_ok = arith.cmpi ult, %gid, %arg5 : i32\n"
        << "        scf.if %row_ok {\n"
        << "          %rb = arith.muli %gid, %arg6 : i32\n"
        << "          %has_g = arith.cmpi ne, %arg8, %c0_i32 : i32\n"
        << "          %mean = scf.if %is_rms -> (f64) {\n"
        << "            scf.yield %zero64 : f64\n"
        << "          } else {\n"
        << "            %s = scf.for %j = %c0_idx to %n_idx step %c1_idx iter_args(%as = %zero64) -> (f64) {\n"
        << "              %j32 = arith.index_cast %j : index to i32\n"
        << "              %o32 = arith.addi %rb, %j32 : i32\n"
        << "              %oi = arith.index_cast %o32 : i32 to index\n";
    emit_load_f32("%xv", "%arg3", "%oi", "              ");
    out << "              %x64 = arith.extf %xv : f32 to f64\n"
        << "              %ns = arith.addf %as, %x64 : f64\n"
        << "              scf.yield %ns : f64\n"
        << "            }\n"
        << "            %mn = arith.divf %s, %n_f64 : f64\n"
        << "            scf.yield %mn : f64\n"
        << "          }\n"
        << "          %sqsum = scf.for %j = %c0_idx to %n_idx step %c1_idx iter_args(%aq = %zero64) -> (f64) {\n"
        << "            %j32 = arith.index_cast %j : index to i32\n"
        << "            %o32 = arith.addi %rb, %j32 : i32\n"
        << "            %oi = arith.index_cast %o32 : i32 to index\n";
    emit_load_f32("%xv", "%arg3", "%oi", "            ");
    out << "            %x64 = arith.extf %xv : f32 to f64\n"
        << "            %df = arith.subf %x64, %mean : f64\n"
        << "            %sq = arith.mulf %df, %df : f64\n"
        << "            %nq = arith.addf %aq, %sq : f64\n"
        << "            scf.yield %nq : f64\n"
        << "          }\n"
        << "          %var = arith.divf %sqsum, %n_f64 : f64\n"
        << "          %ve = arith.addf %var, %eps64 : f64\n"
        << "          %sd = math.sqrt %ve : f64\n"
        << "          %rstd = arith.divf %one64, %sd : f64\n"
        << "          %ds, %db = scf.for %j = %c0_idx to %n_idx step %c1_idx iter_args(%ads = %zero64, %adb = %zero64) -> (f64, f64) {\n"
        << "            %j32 = arith.index_cast %j : index to i32\n"
        << "            %o32 = arith.addi %rb, %j32 : i32\n"
        << "            %oi = arith.index_cast %o32 : i32 to index\n";
    emit_load_f32("%dyv", "%arg2", "%oi", "            ");
    emit_load_f32("%xv", "%arg3", "%oi", "            ");
    emit_load_f32("%gv", "%arg4", "%j", "            ");
    out << "            %dy64 = arith.extf %dyv : f32 to f64\n"
        << "            %x64 = arith.extf %xv : f32 to f64\n"
        << "            %g64 = arith.extf %gv : f32 to f64\n"
        << "            %gsel = arith.select %has_g, %g64, %one64 : f64\n"
        << "            %dyg = arith.mulf %dy64, %gsel : f64\n"
        << "            %xm = arith.subf %x64, %mean : f64\n"
        << "            %xhat = arith.mulf %xm, %rstd : f64\n"
        << "            %p = arith.mulf %dyg, %xhat : f64\n"
        << "            %nds = arith.addf %ads, %p : f64\n"
        << "            %ndb = arith.addf %adb, %dyg : f64\n"
        << "            scf.yield %nds, %ndb : f64, f64\n"
        << "          }\n"
        << "          %ds_n = arith.divf %ds, %n_f64 : f64\n"
        << "          %db_n_raw = arith.divf %db, %n_f64 : f64\n"
        << "          %db_n = arith.select %is_rms, %zero64, %db_n_raw : f64\n"
        << "          scf.for %j = %c0_idx to %n_idx step %c1_idx {\n"
        << "            %j32 = arith.index_cast %j : index to i32\n"
        << "            %o32 = arith.addi %rb, %j32 : i32\n"
        << "            %oi = arith.index_cast %o32 : i32 to index\n";
    emit_load_f32("%dyv", "%arg2", "%oi", "            ");
    emit_load_f32("%xv", "%arg3", "%oi", "            ");
    emit_load_f32("%gv", "%arg4", "%j", "            ");
    out << "            %dy64 = arith.extf %dyv : f32 to f64\n"
        << "            %x64 = arith.extf %xv : f32 to f64\n"
        << "            %g64 = arith.extf %gv : f32 to f64\n"
        << "            %gsel = arith.select %has_g, %g64, %one64 : f64\n"
        << "            %dyg = arith.mulf %dy64, %gsel : f64\n"
        << "            %xm = arith.subf %x64, %mean : f64\n"
        << "            %xhat = arith.mulf %xm, %rstd : f64\n"
        << "            %t1 = arith.mulf %xhat, %ds_n : f64\n"
        << "            %t2 = arith.addf %db_n, %t1 : f64\n"
        << "            %inner = arith.subf %dyg, %t2 : f64\n"
        << "            %dx64 = arith.mulf %rstd, %inner : f64\n"
        << "            %dx32 = arith.truncf %dx64 : f64 to f32\n";
    emit_store_f32("%dx32", "%arg0", "%oi", "            ");
    out << "          }\n"
        << "        }\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::embedding_bwd_f32 ||
      kind == GeneralStructuredKind::embedding_bwd_bf16) {
    // Args: 0=grad_weight, 1=grad_out, 2=indices_i64(i32 pairs), 3=num_indices, 4=unused, 5=dim, 6=pad_idx
    // Dispatch over num_indices * dim: only the first occurrence of each unique token writes its row
    // (PyTorch pre-zeros grad_weight), guaranteeing race-free O(num_indices * dim) execution that
    // never touches memory outside the active token rows.
    out << "      %total = arith.muli %arg3, %arg5 : i32\n"
        << "      %in_bounds = arith.cmpi ult, %gid, %total : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0_i32 = arith.constant 0 : i32\n"
        << "        %c1_i32 = arith.constant 1 : i32\n"
        << "        %c2_i32 = arith.constant 2 : i32\n"
        << "        %c0_idx = arith.constant 0 : index\n"
        << "        %c1_idx = arith.constant 1 : index\n"
        << "        %zero64 = arith.constant 0.000000e+00 : f64\n"
        << "        %idx_i = arith.divui %gid, %arg5 : i32\n"
        << "        %col = arith.remui %gid, %arg5 : i32\n"
        << "        %ilo0 = arith.muli %idx_i, %c2_i32 : i32\n"
        << "        %ip0 = arith.index_cast %ilo0 : i32 to index\n"
        << "        %tok = memref.load %arg2[%ip0] : memref<?xi32, #spirv.storage_class<StorageBuffer>>\n"
        << "        %not_pad = arith.cmpi ne, %tok, %arg6 : i32\n"
        << "        scf.if %not_pad {\n"
        << "          %i_idx = arith.index_cast %idx_i : i32 to index\n"
        << "          %has_prev = arith.cmpi ugt, %idx_i, %c0_i32 : i32\n"
        << "          %seen = scf.if %has_prev -> (i32) {\n"
        << "            %s0 = scf.for %j = %c0_idx to %i_idx step %c1_idx iter_args(%f = %c0_i32) -> (i32) {\n"
        << "              %j32 = arith.index_cast %j : index to i32\n"
        << "              %jlo = arith.muli %j32, %c2_i32 : i32\n"
        << "              %jp = arith.index_cast %jlo : i32 to index\n"
        << "              %prev_tok = memref.load %arg2[%jp] : memref<?xi32, #spirv.storage_class<StorageBuffer>>\n"
        << "              %dup = arith.cmpi eq, %prev_tok, %tok : i32\n"
        << "              %nf = arith.select %dup, %c1_i32, %f : i32\n"
        << "              scf.yield %nf : i32\n"
        << "            }\n"
        << "            scf.yield %s0 : i32\n"
        << "          } else {\n"
        << "            scf.yield %c0_i32 : i32\n"
        << "          }\n"
        << "          %is_first = arith.cmpi eq, %seen, %c0_i32 : i32\n"
        << "          scf.if %is_first {\n"
        << "            %ni_idx = arith.index_cast %arg3 : i32 to index\n"
        << "            %sum = scf.for %k = %i_idx to %ni_idx step %c1_idx iter_args(%s = %zero64) -> (f64) {\n"
        << "              %k32 = arith.index_cast %k : index to i32\n"
        << "              %klo = arith.muli %k32, %c2_i32 : i32\n"
        << "              %kp = arith.index_cast %klo : i32 to index\n"
        << "              %ktok = memref.load %arg2[%kp] : memref<?xi32, #spirv.storage_class<StorageBuffer>>\n"
        << "              %hit = arith.cmpi eq, %ktok, %tok : i32\n"
        << "              %ns = scf.if %hit -> (f64) {\n"
        << "                %gb = arith.muli %k32, %arg5 : i32\n"
        << "                %goff = arith.addi %gb, %col : i32\n"
        << "                %gi = arith.index_cast %goff : i32 to index\n";
    emit_load_f32("%gv", "%arg1", "%gi", "                ");
    out << "                %g64 = arith.extf %gv : f32 to f64\n"
        << "                %s2 = arith.addf %s, %g64 : f64\n"
        << "                scf.yield %s2 : f64\n"
        << "              } else {\n"
        << "                scf.yield %s : f64\n"
        << "              }\n"
        << "              scf.yield %ns : f64\n"
        << "            }\n"
        << "            %acc32 = arith.truncf %sum : f64 to f32\n"
        << "            %wb = arith.muli %tok, %arg5 : i32\n"
        << "            %woff = arith.addi %wb, %col : i32\n"
        << "            %dst_idx = arith.index_cast %woff : i32 to index\n";
    emit_store_f32("%acc32", "%arg0", "%dst_idx", "            ");
    out << "          }\n"
        << "        }\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::cast_f32_to_16b) {
    // Args: 0=dst(i16*), 1=src(f32*), 2=count, 3=is_bf16 (0=f16, 1=bf16 RNE)
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg2 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0 = arith.constant 0 : i32\n"
        << "        %idx = arith.index_cast %gid : i32 to index\n"
        << "        %fv = memref.load %arg1[%idx] : memref<?xf32, #spirv.storage_class<StorageBuffer>>\n"
        << "        %is_bf = arith.cmpi ne, %arg3, %c0 : i32\n"
        << "        %out16 = scf.if %is_bf -> (i16) {\n"
        << "          %raw = arith.bitcast %fv : f32 to i32\n"
        << "          %c16 = arith.constant 16 : i32\n"
        << "          %c1 = arith.constant 1 : i32\n"
        << "          %c7fff = arith.constant 32767 : i32\n"
        << "          %sh = arith.shrui %raw, %c16 : i32\n"
        << "          %lsb = arith.andi %sh, %c1 : i32\n"
        << "          %bias = arith.addi %lsb, %c7fff : i32\n"
        << "          %sum = arith.addi %raw, %bias : i32\n"
        << "          %rnd = arith.shrui %sum, %c16 : i32\n"
        << "          %b16 = arith.trunci %rnd : i32 to i16\n"
        << "          scf.yield %b16 : i16\n"
        << "        } else {\n"
        << "          %h16 = arith.truncf %fv : f32 to f16\n"
        << "          %u16 = arith.bitcast %h16 : f16 to i16\n"
        << "          scf.yield %u16 : i16\n"
        << "        }\n"
        << "        memref.store %out16, %arg0[%idx] : memref<?xi16, #spirv.storage_class<StorageBuffer>>\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::cast_16b_to_f32) {
    // Args: 0=dst(f32*), 1=src(i16*), 2=count, 3=is_bf16 (0=f16, 1=bf16)
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg2 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0 = arith.constant 0 : i32\n"
        << "        %idx = arith.index_cast %gid : i32 to index\n"
        << "        %v16 = memref.load %arg1[%idx] : memref<?xi16, #spirv.storage_class<StorageBuffer>>\n"
        << "        %is_bf = arith.cmpi ne, %arg3, %c0 : i32\n"
        << "        %fv = scf.if %is_bf -> (f32) {\n"
        << "          %c16 = arith.constant 16 : i32\n"
        << "          %u32 = arith.extui %v16 : i16 to i32\n"
        << "          %sh = arith.shli %u32, %c16 : i32\n"
        << "          %bf = arith.bitcast %sh : i32 to f32\n"
        << "          scf.yield %bf : f32\n"
        << "        } else {\n"
        << "          %h16 = arith.bitcast %v16 : i16 to f16\n"
        << "          %hf = arith.extf %h16 : f16 to f32\n"
        << "          scf.yield %hf : f32\n"
        << "        }\n"
        << "        memref.store %fv, %arg0[%idx] : memref<?xf32, #spirv.storage_class<StorageBuffer>>\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::mixed_bcast_bin) {
    // Args: 0=dst(i16*), 1=a(i16*), 2=b(i16*), 3=count, 4=alpha_bits(or 0x7fc0dead for mul),
    //       5=s0 | (dst_dt<<26) | (a_dt<<28) | (b_dt<<30) (0=f32, 1=bf16, 2=f16),
    //       6..7=s1..2, 8..11=a0..3, 12..15=b0..3
    const char* const i16b = "memref<?xi16, #spirv.storage_class<StorageBuffer>>";
    auto emit_mixed_load = [&](const std::string& pfx, const std::string& buf,
                               const std::string& eidx, const std::string& dt) {
      out << "        " << pfx << "_is_f32 = arith.cmpi eq, " << dt << ", %c0 : i32\n"
          << "        " << pfx << " = scf.if " << pfx << "_is_f32 -> (f32) {\n"
          << "          " << pfx << "_p0 = arith.shli " << eidx << ", %c1 : i32\n"
          << "          " << pfx << "_p1 = arith.addi " << pfx << "_p0, %c1 : i32\n"
          << "          " << pfx << "_i0 = arith.index_cast " << pfx << "_p0 : i32 to index\n"
          << "          " << pfx << "_i1 = arith.index_cast " << pfx << "_p1 : i32 to index\n"
          << "          " << pfx << "_l16 = memref.load " << buf << "[" << pfx << "_i0] : " << i16b << "\n"
          << "          " << pfx << "_h16 = memref.load " << buf << "[" << pfx << "_i1] : " << i16b << "\n"
          << "          " << pfx << "_l32 = arith.extui " << pfx << "_l16 : i16 to i32\n"
          << "          " << pfx << "_h32 = arith.extui " << pfx << "_h16 : i16 to i32\n"
          << "          " << pfx << "_hsh = arith.shli " << pfx << "_h32, %c16 : i32\n"
          << "          " << pfx << "_bits = arith.ori " << pfx << "_hsh, " << pfx << "_l32 : i32\n"
          << "          " << pfx << "_fv = arith.bitcast " << pfx << "_bits : i32 to f32\n"
          << "          scf.yield " << pfx << "_fv : f32\n"
          << "        } else {\n"
          << "          " << pfx << "_ix = arith.index_cast " << eidx << " : i32 to index\n"
          << "          " << pfx << "_v16 = memref.load " << buf << "[" << pfx << "_ix] : " << i16b << "\n"
          << "          " << pfx << "_is_bf = arith.cmpi eq, " << dt << ", %c1 : i32\n"
          << "          " << pfx << "_16f = scf.if " << pfx << "_is_bf -> (f32) {\n"
          << "            " << pfx << "_u32 = arith.extui " << pfx << "_v16 : i16 to i32\n"
          << "            " << pfx << "_sh = arith.shli " << pfx << "_u32, %c16 : i32\n"
          << "            " << pfx << "_bf = arith.bitcast " << pfx << "_sh : i32 to f32\n"
          << "            scf.yield " << pfx << "_bf : f32\n"
          << "          } else {\n"
          << "            " << pfx << "_hf16 = arith.bitcast " << pfx << "_v16 : i16 to f16\n"
          << "            " << pfx << "_hf = arith.extf " << pfx << "_hf16 : f16 to f32\n"
          << "            scf.yield " << pfx << "_hf : f32\n"
          << "          }\n"
          << "          scf.yield " << pfx << "_16f : f32\n"
          << "        }\n";
    };
    out << "      %in_bounds = arith.cmpi ult, %gid, %arg3 : i32\n"
        << "      scf.if %in_bounds {\n"
        << "        %c0 = arith.constant 0 : i32\n"
        << "        %c1 = arith.constant 1 : i32\n"
        << "        %c3 = arith.constant 3 : i32\n"
        << "        %c16 = arith.constant 16 : i32\n"
        << "        %c26 = arith.constant 26 : i32\n"
        << "        %c28 = arith.constant 28 : i32\n"
        << "        %c30 = arith.constant 30 : i32\n"
        << "        %mask26 = arith.constant 67108863 : i32\n"
        << "        %c7fff = arith.constant 32767 : i32\n"
        << "        %c_mul_tag = arith.constant 2143346349 : i32\n"
        << "        %s0 = arith.andi %arg5, %mask26 : i32\n"
        << "        %dt_d_sh = arith.shrui %arg5, %c26 : i32\n"
        << "        %dt_d = arith.andi %dt_d_sh, %c3 : i32\n"
        << "        %dt_a_sh = arith.shrui %arg5, %c28 : i32\n"
        << "        %dt_a = arith.andi %dt_a_sh, %c3 : i32\n"
        << "        %dt_b = arith.shrui %arg5, %c30 : i32\n"
        << "        %coord0 = arith.remui %gid, %s0 : i32\n"
        << "        %q0 = arith.divui %gid, %s0 : i32\n"
        << "        %coord1 = arith.remui %q0, %arg6 : i32\n"
        << "        %q1 = arith.divui %q0, %arg6 : i32\n"
        << "        %coord2 = arith.remui %q1, %arg7 : i32\n"
        << "        %coord3 = arith.divui %q1, %arg7 : i32\n"
        << "        %a0 = arith.muli %coord0, %arg8 : i32\n"
        << "        %a1 = arith.muli %coord1, %arg9 : i32\n"
        << "        %a2 = arith.muli %coord2, %arg10 : i32\n"
        << "        %a3 = arith.muli %coord3, %arg11 : i32\n"
        << "        %aa = arith.addi %a0, %a1 : i32\n"
        << "        %ab = arith.addi %a2, %a3 : i32\n"
        << "        %a_i32 = arith.addi %aa, %ab : i32\n"
        << "        %b0 = arith.muli %coord0, %arg12 : i32\n"
        << "        %b1 = arith.muli %coord1, %arg13 : i32\n"
        << "        %b2 = arith.muli %coord2, %arg14 : i32\n"
        << "        %b3 = arith.muli %coord3, %arg15 : i32\n"
        << "        %ba = arith.addi %b0, %b1 : i32\n"
        << "        %bb = arith.addi %b2, %b3 : i32\n"
        << "        %b_i32 = arith.addi %ba, %bb : i32\n";
    emit_mixed_load("%av", "%arg1", "%a_i32", "%dt_a");
    emit_mixed_load("%bv", "%arg2", "%b_i32", "%dt_b");
    out << "        %is_mul = arith.cmpi eq, %arg4, %c_mul_tag : i32\n"
        << "        %res = scf.if %is_mul -> (f32) {\n"
        << "          %prod = arith.mulf %av, %bv : f32\n"
        << "          scf.yield %prod : f32\n"
        << "        } else {\n"
        << "          %alpha = arith.bitcast %arg4 : i32 to f32\n"
        << "          %sb = arith.mulf %alpha, %bv : f32\n"
        << "          %avsb = arith.addf %av, %sb : f32\n"
        << "          scf.yield %avsb : f32\n"
        << "        }\n"
        << "        %d_is_f32 = arith.cmpi eq, %dt_d, %c0 : i32\n"
        << "        scf.if %d_is_f32 {\n"
        << "          %rbits = arith.bitcast %res : f32 to i32\n"
        << "          %rlo = arith.trunci %rbits : i32 to i16\n"
        << "          %rhi32 = arith.shrui %rbits, %c16 : i32\n"
        << "          %rhi = arith.trunci %rhi32 : i32 to i16\n"
        << "          %dp0 = arith.shli %gid, %c1 : i32\n"
        << "          %dp1 = arith.addi %dp0, %c1 : i32\n"
        << "          %di0 = arith.index_cast %dp0 : i32 to index\n"
        << "          %di1 = arith.index_cast %dp1 : i32 to index\n"
        << "          memref.store %rlo, %arg0[%di0] : " << i16b << "\n"
        << "          memref.store %rhi, %arg0[%di1] : " << i16b << "\n"
        << "        } else {\n"
        << "          %d_is_bf = arith.cmpi eq, %dt_d, %c1 : i32\n"
        << "          %out16 = scf.if %d_is_bf -> (i16) {\n"
        << "            %raw = arith.bitcast %res : f32 to i32\n"
        << "            %sh = arith.shrui %raw, %c16 : i32\n"
        << "            %lsb = arith.andi %sh, %c1 : i32\n"
        << "            %bias = arith.addi %lsb, %c7fff : i32\n"
        << "            %sum = arith.addi %raw, %bias : i32\n"
        << "            %rnd = arith.shrui %sum, %c16 : i32\n"
        << "            %b16 = arith.trunci %rnd : i32 to i16\n"
        << "            scf.yield %b16 : i16\n"
        << "          } else {\n"
        << "            %h16 = arith.truncf %res : f32 to f16\n"
        << "            %u16 = arith.bitcast %h16 : f16 to i16\n"
        << "            scf.yield %u16 : i16\n"
        << "          }\n"
        << "          %dix = arith.index_cast %gid : i32 to index\n"
        << "          memref.store %out16, %arg0[%dix] : " << i16b << "\n"
        << "        }\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::lpnorm_f32) {
    // Args: 0=dst(f32*), 1=src(f32*), 2=count, 3=dst_offset,
    //       4=mode(0=L2_sq, 1=L2, 2=L1, 3=Linf, 4=L2_cleanup_sqrt_sum), 5=aux
    out << "      %c0 = arith.constant 0 : i32\n"
        << "      %is_t0 = arith.cmpi eq, %gid, %c0 : i32\n"
        << "      scf.if %is_t0 {\n"
        << "        %c1 = arith.constant 1 : i32\n"
        << "        %c2 = arith.constant 2 : i32\n"
        << "        %c3 = arith.constant 3 : i32\n"
        << "        %c4 = arith.constant 4 : i32\n"
        << "        %c0_idx = arith.constant 0 : index\n"
        << "        %c1_idx = arith.constant 1 : index\n"
        << "        %zero64 = arith.constant 0.000000e+00 : f64\n"
        << "        %cnt_idx = arith.index_cast %arg2 : i32 to index\n"
        << "        %is_l2 = arith.cmpi ule, %arg4, %c1 : i32\n"
        << "        %is_l1 = arith.cmpi eq, %arg4, %c2 : i32\n"
        << "        %is_linf = arith.cmpi eq, %arg4, %c3 : i32\n"
        << "        %is_sqrt_out = arith.cmpi eq, %arg4, %c1 : i32\n"
        << "        %is_cleanup = arith.cmpi eq, %arg4, %c4 : i32\n"
        << "        %acc = scf.for %i = %c0_idx to %cnt_idx step %c1_idx iter_args(%s = %zero64) -> (f64) {\n"
        << "          %xv = memref.load %arg1[%i] : memref<?xf32, #spirv.storage_class<StorageBuffer>>\n"
        << "          %x64 = arith.extf %xv : f32 to f64\n"
        << "          %ax = math.absf %x64 : f64\n"
        << "          %ns = scf.if %is_l2 -> (f64) {\n"
        << "            %sq = arith.mulf %x64, %x64 : f64\n"
        << "            %s2 = arith.addf %s, %sq : f64\n"
        << "            scf.yield %s2 : f64\n"
        << "          } else {\n"
        << "            %r_nonl2 = scf.if %is_linf -> (f64) {\n"
        << "              %gt = arith.cmpf ogt, %ax, %s : f64\n"
        << "              %mx = arith.select %gt, %ax, %s : f64\n"
        << "              scf.yield %mx : f64\n"
        << "            } else {\n"
        << "              %v_add = arith.select %is_l1, %ax, %x64 : f64\n"
        << "              %s3 = arith.addf %s, %v_add : f64\n"
        << "              scf.yield %s3 : f64\n"
        << "            }\n"
        << "            scf.yield %r_nonl2 : f64\n"
        << "          }\n"
        << "          scf.yield %ns : f64\n"
        << "        }\n"
        << "        %need_sqrt = arith.ori %is_sqrt_out, %is_cleanup : i1\n"
        << "        %final64 = scf.if %need_sqrt -> (f64) {\n"
        << "          %rt = math.sqrt %acc : f64\n"
        << "          scf.yield %rt : f64\n"
        << "        } else {\n"
        << "          scf.yield %acc : f64\n"
        << "        }\n"
        << "        %final32 = arith.truncf %final64 : f64 to f32\n"
        << "        %d_idx = arith.index_cast %arg3 : i32 to index\n"
        << "        memref.store %final32, %arg0[%d_idx] : memref<?xf32, #spirv.storage_class<StorageBuffer>>\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::amp_gradscaler_f32) {
    // Args: 0=buf0(f32* grad/scale/dst), 1=buf1(f32* found_inf/tracker/src),
    //       2=buf2(f32* inv_scale/found_inf), 3=count,
    //       4=mode(0=unscale_check_inf, 1=update_scale, 2=cast_f32_to_f64, 3=cast_f64_to_f32, 4=recip_f64),
    //       5=growth_factor_bits, 6=backoff_factor_bits, 7=growth_interval, 8=aux
    const char* const f32b = "memref<?xf32, #spirv.storage_class<StorageBuffer>>";
    out << "      %c0 = arith.constant 0 : i32\n"
        << "      %c1 = arith.constant 1 : i32\n"
        << "      %c2 = arith.constant 2 : i32\n"
        << "      %c3 = arith.constant 3 : i32\n"
        << "      %c32_64 = arith.constant 32 : i64\n"
        << "      %c0_idx = arith.constant 0 : index\n"
        << "      %exp_mask = arith.constant 2139095040 : i32\n"
        << "      %one_f = arith.constant 1.000000e+00 : f32\n"
        << "      %zero_f = arith.constant 0.000000e+00 : f32\n"
        << "      %one_d = arith.constant 1.000000e+00 : f64\n"
        << "      %is_ge2 = arith.cmpi uge, %arg4, %c2 : i32\n"
        << "      scf.if %is_ge2 {\n"
        << "        %ok2 = arith.cmpi ult, %gid, %arg3 : i32\n"
        << "        scf.if %ok2 {\n"
        << "          %idx = arith.index_cast %gid : i32 to index\n"
        << "          %p0_32 = arith.shli %gid, %c1 : i32\n"
        << "          %p1_32 = arith.addi %p0_32, %c1 : i32\n"
        << "          %i0 = arith.index_cast %p0_32 : i32 to index\n"
        << "          %i1 = arith.index_cast %p1_32 : i32 to index\n"
        << "          %is_m2 = arith.cmpi eq, %arg4, %c2 : i32\n"
        << "          scf.if %is_m2 {\n"
        << "            %fv = memref.load %arg2[%idx] : " << f32b << "\n"
        << "            %dv = arith.extf %fv : f32 to f64\n"
        << "            %db = arith.bitcast %dv : f64 to i64\n"
        << "            %lo32 = arith.trunci %db : i64 to i32\n"
        << "            %hi64 = arith.shrui %db, %c32_64 : i64\n"
        << "            %hi32 = arith.trunci %hi64 : i64 to i32\n"
        << "            %lof = arith.bitcast %lo32 : i32 to f32\n"
        << "            %hif = arith.bitcast %hi32 : i32 to f32\n"
        << "            memref.store %lof, %arg0[%i0] : " << f32b << "\n"
        << "            memref.store %hif, %arg0[%i1] : " << f32b << "\n"
        << "          } else {\n"
        << "            %lof = memref.load %arg2[%i0] : " << f32b << "\n"
        << "            %hif = memref.load %arg2[%i1] : " << f32b << "\n"
        << "            %lo32 = arith.bitcast %lof : f32 to i32\n"
        << "            %hi32 = arith.bitcast %hif : f32 to i32\n"
        << "            %lo64 = arith.extui %lo32 : i32 to i64\n"
        << "            %hi64 = arith.extui %hi32 : i32 to i64\n"
        << "            %hish = arith.shli %hi64, %c32_64 : i64\n"
        << "            %db = arith.ori %hish, %lo64 : i64\n"
        << "            %dv = arith.bitcast %db : i64 to f64\n"
        << "            %is_m3 = arith.cmpi eq, %arg4, %c3 : i32\n"
        << "            scf.if %is_m3 {\n"
        << "              %fv = arith.truncf %dv : f64 to f32\n"
        << "              memref.store %fv, %arg0[%idx] : " << f32b << "\n"
        << "            } else {\n"
        << "              %rv = arith.divf %one_d, %dv : f64\n"
        << "              %rb = arith.bitcast %rv : f64 to i64\n"
        << "              %rlo32 = arith.trunci %rb : i64 to i32\n"
        << "              %rhi64 = arith.shrui %rb, %c32_64 : i64\n"
        << "              %rhi32 = arith.trunci %rhi64 : i64 to i32\n"
        << "              %rlof = arith.bitcast %rlo32 : i32 to f32\n"
        << "              %rhif = arith.bitcast %rhi32 : i32 to f32\n"
        << "              memref.store %rlof, %arg0[%i0] : " << f32b << "\n"
        << "              memref.store %rhif, %arg0[%i1] : " << f32b << "\n"
        << "            }\n"
        << "          }\n"
        << "        }\n"
        << "      } else {\n"
        << "      %is_update = arith.cmpi ne, %arg4, %c0 : i32\n"
        << "      scf.if %is_update {\n"
        << "        %is_t0 = arith.cmpi eq, %gid, %c0 : i32\n"
        << "        scf.if %is_t0 {\n"
        << "          %sc = memref.load %arg0[%c0_idx] : " << f32b << "\n"
        << "          %gt_f = memref.load %arg1[%c0_idx] : " << f32b << "\n"
        << "          %gt = arith.bitcast %gt_f : f32 to i32\n"
        << "          %fi = memref.load %arg2[%c0_idx] : " << f32b << "\n"
        << "          %gf = arith.bitcast %arg5 : i32 to f32\n"
        << "          %bf = arith.bitcast %arg6 : i32 to f32\n"
        << "          %has_inf = arith.cmpf une, %fi, %zero_f : f32\n"
        << "          %nsc, %ngt = scf.if %has_inf -> (f32, i32) {\n"
        << "            %bs = arith.mulf %sc, %bf : f32\n"
        << "            scf.yield %bs, %c0 : f32, i32\n"
        << "          } else {\n"
        << "            %gt1 = arith.addi %gt, %c1 : i32\n"
        << "            %hit = arith.cmpi eq, %gt1, %arg7 : i32\n"
        << "            %s2, %g2 = scf.if %hit -> (f32, i32) {\n"
        << "              %cand = arith.mulf %sc, %gf : f32\n"
        << "              %cbits = arith.bitcast %cand : f32 to i32\n"
        << "              %cexp = arith.andi %cbits, %exp_mask : i32\n"
        << "              %cfin = arith.cmpi ne, %cexp, %exp_mask : i32\n"
        << "              %s3 = arith.select %cfin, %cand, %sc : f32\n"
        << "              %g3 = arith.select %cfin, %c0, %gt1 : i32\n"
        << "              scf.yield %s3, %g3 : f32, i32\n"
        << "            } else {\n"
        << "              scf.yield %sc, %gt1 : f32, i32\n"
        << "            }\n"
        << "            scf.yield %s2, %g2 : f32, i32\n"
        << "          }\n"
        << "          %ngt_f = arith.bitcast %ngt : i32 to f32\n"
        << "          memref.store %nsc, %arg0[%c0_idx] : " << f32b << "\n"
        << "          memref.store %ngt_f, %arg1[%c0_idx] : " << f32b << "\n"
        << "        }\n"
        << "      } else {\n"
        << "        %ok = arith.cmpi ult, %gid, %arg3 : i32\n"
        << "        scf.if %ok {\n"
        << "          %idx = arith.index_cast %gid : i32 to index\n"
        << "          %gv = memref.load %arg0[%idx] : " << f32b << "\n"
        << "          %invs = memref.load %arg2[%c0_idx] : " << f32b << "\n"
        << "          %is_one = arith.cmpf oeq, %invs, %one_f : f32\n"
        << "          %prod = arith.mulf %gv, %invs : f32\n"
        << "          %outv = arith.select %is_one, %gv, %prod : f32\n"
        << "          memref.store %outv, %arg0[%idx] : " << f32b << "\n"
        << "          %gb = arith.bitcast %gv : f32 to i32\n"
        << "          %ge = arith.andi %gb, %exp_mask : i32\n"
        << "          %gnf = arith.cmpi eq, %ge, %exp_mask : i32\n"
        << "          %ob = arith.bitcast %outv : f32 to i32\n"
        << "          %oe = arith.andi %ob, %exp_mask : i32\n"
        << "          %onf = arith.cmpi eq, %oe, %exp_mask : i32\n"
        << "          %any_nf = arith.ori %gnf, %onf : i1\n"
        << "          scf.if %any_nf {\n"
        << "            memref.store %one_f, %arg1[%c0_idx] : " << f32b << "\n"
        << "          }\n"
        << "        }\n"
        << "      }\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::mask_cond_u8) {
    // 16-arg i8-addressed conditional/mask kernel covering:
    //   mode 0: where(cond_u8, a, b) with 1D/2D/3D broadcast (elem_bytes in {1,2,4,8})
    //   mode 1: triu/tril batched over [B, rows, cols] (elem_bytes in {1,2,4,8}, sub_op=is_upper)
    //   mode 2: unary float/bool pred -> u8 (sub_op=dtype_tag[0..1], pred_op=(arg5>>12)&7:
    //           0=isneginf, 1=isposinf, 2=isinf, 3=isnan, 4=isfinite, 5=logical_not, 6=fill_u8)
    //   mode 3: row-wise bool reduction all(sub_op=0) / any(sub_op=1) ([rows, cols] -> [rows])
    //   mode 4: strided arbitrary-byte copy (1D/2D/3D using c_st0..2)
    // Args: 0=dst, 1=cond_or_src, 2=a, 3=b, 4=total, 5=mode_flags, 6..15=p0..p9
    const char* const i8b = "memref<?xi8, #spirv.storage_class<StorageBuffer>>";
    out << "      %ok = arith.cmpi ult, %gid, %arg4 : i32\n"
        << "      scf.if %ok {\n"
        << "        %c0 = arith.constant 0 : i32\n"
        << "        %c1 = arith.constant 1 : i32\n"
        << "        %c2 = arith.constant 2 : i32\n"
        << "        %c3 = arith.constant 3 : i32\n"
        << "        %c4 = arith.constant 4 : i32\n"
        << "        %c5 = arith.constant 5 : i32\n"
        << "        %c6 = arith.constant 6 : i32\n"
        << "        %c7 = arith.constant 7 : i32\n"
        << "        %c8 = arith.constant 8 : i32\n"
        << "        %c10 = arith.constant 10 : i32\n"
        << "        %c12 = arith.constant 12 : i32\n"
        << "        %c15 = arith.constant 15 : i32\n"
        << "        %c16 = arith.constant 16 : i32\n"
        << "        %c23 = arith.constant 23 : i32\n"
        << "        %c24 = arith.constant 24 : i32\n"
        << "        %c31 = arith.constant 31 : i32\n"
        << "        %c127 = arith.constant 127 : i32\n"
        << "        %c255 = arith.constant 255 : i32\n"
        << "        %c1023 = arith.constant 1023 : i32\n"
        << "        %c65535 = arith.constant 65535 : i32\n"
        << "        %cm23 = arith.constant 8388607 : i32\n"
        << "        %true_i1 = arith.constant true\n"
        << "        %false_i1 = arith.constant false\n"
        << "        %c0_i8 = arith.constant 0 : i8\n"
        << "        %c1_i8 = arith.constant 1 : i8\n"
        << "        %c0_idx = arith.constant 0 : index\n"
        << "        %c1_idx = arith.constant 1 : index\n"
        << "        %mode = arith.andi %arg5, %c15 : i32\n"
        << "        %eb_sh = arith.shrui %arg5, %c4 : i32\n"
        << "        %eb = arith.andi %eb_sh, %c15 : i32\n"
        << "        %sub_sh = arith.shrui %arg5, %c8 : i32\n"
        << "        %sub = arith.andi %sub_sh, %c15 : i32\n"
        << "        %pred_sh = arith.shrui %arg5, %c12 : i32\n"
        << "        %pred_op = arith.andi %pred_sh, %c7 : i32\n"
        << "        %dm_sh = arith.shrui %arg5, %c16 : i32\n"
        << "        %dm = arith.andi %dm_sh, %c3 : i32\n"
        << "        %eb_idx = arith.index_cast %eb : i32 to index\n"
        << "        %is_m0 = arith.cmpi eq, %mode, %c0 : i32\n"
        << "        %is_m4 = arith.cmpi eq, %mode, %c4 : i32\n"
        << "        %is_bcast = arith.ori %is_m0, %is_m4 : i1\n"
        << "        scf.if %is_bcast {\n"
        << "          %dm0 = arith.cmpi eq, %dm, %c0 : i32\n"
        << "          %dm1 = arith.cmpi eq, %dm, %c1 : i32\n"
        << "          %k0, %k1, %k2 = scf.if %dm0 -> (i32, i32, i32) {\n"
        << "            scf.yield %gid, %c0, %c0 : i32, i32, i32\n"
        << "          } else {\n"
        << "            %r0, %r1, %r2 = scf.if %dm1 -> (i32, i32, i32) {\n"
        << "              %d0 = arith.remui %gid, %arg6 : i32\n"
        << "              %d1 = arith.divui %gid, %arg6 : i32\n"
        << "              scf.yield %d0, %d1, %c0 : i32, i32, i32\n"
        << "            } else {\n"
        << "              %s0 = arith.andi %arg6, %c65535 : i32\n"
        << "              %s1 = arith.shrui %arg6, %c16 : i32\n"
        << "              %d0 = arith.remui %gid, %s0 : i32\n"
        << "              %q0 = arith.divui %gid, %s0 : i32\n"
        << "              %d1 = arith.remui %q0, %s1 : i32\n"
        << "              %d2 = arith.divui %q0, %s1 : i32\n"
        << "              scf.yield %d0, %d1, %d2 : i32, i32, i32\n"
        << "            }\n"
        << "            scf.yield %r0, %r1, %r2 : i32, i32, i32\n"
        << "          }\n"
        << "          %c0m = arith.muli %k0, %arg7 : i32\n"
        << "          %c1m = arith.muli %k1, %arg8 : i32\n"
        << "          %c2m = arith.muli %k2, %arg9 : i32\n"
        << "          %c01 = arith.addi %c0m, %c1m : i32\n"
        << "          %c_el = arith.addi %c01, %c2m : i32\n"
        << "          %dst_base = arith.muli %gid, %eb : i32\n"
        << "          scf.if %is_m4 {\n"
        << "            %src_base = arith.muli %c_el, %eb : i32\n"
        << "            scf.for %b = %c0_idx to %eb_idx step %c1_idx {\n"
        << "              %b32 = arith.index_cast %b : index to i32\n"
        << "              %si32 = arith.addi %src_base, %b32 : i32\n"
        << "              %di32 = arith.addi %dst_base, %b32 : i32\n"
        << "              %si = arith.index_cast %si32 : i32 to index\n"
        << "              %di = arith.index_cast %di32 : i32 to index\n"
        << "              %bv = memref.load %arg1[%si] : " << i8b << "\n"
        << "              memref.store %bv, %arg0[%di] : " << i8b << "\n"
        << "            }\n"
        << "          } else {\n"
        << "            %c_ix = arith.index_cast %c_el : i32 to index\n"
        << "            %cv = memref.load %arg1[%c_ix] : " << i8b << "\n"
        << "            %take_a = arith.cmpi ne, %cv, %c0_i8 : i8\n"
        << "            %a0m = arith.muli %k0, %arg10 : i32\n"
        << "            %a1m = arith.muli %k1, %arg11 : i32\n"
        << "            %a2m = arith.muli %k2, %arg12 : i32\n"
        << "            %a01 = arith.addi %a0m, %a1m : i32\n"
        << "            %a_el = arith.addi %a01, %a2m : i32\n"
        << "            %b0m = arith.muli %k0, %arg13 : i32\n"
        << "            %b1m = arith.muli %k1, %arg14 : i32\n"
        << "            %b2m = arith.muli %k2, %arg15 : i32\n"
        << "            %b01 = arith.addi %b0m, %b1m : i32\n"
        << "            %b_el = arith.addi %b01, %b2m : i32\n"
        << "            %a_base = arith.muli %a_el, %eb : i32\n"
        << "            %b_base = arith.muli %b_el, %eb : i32\n"
        << "            scf.for %b = %c0_idx to %eb_idx step %c1_idx {\n"
        << "              %b32 = arith.index_cast %b : index to i32\n"
        << "              %ai32 = arith.addi %a_base, %b32 : i32\n"
        << "              %bi32 = arith.addi %b_base, %b32 : i32\n"
        << "              %di32 = arith.addi %dst_base, %b32 : i32\n"
        << "              %ai = arith.index_cast %ai32 : i32 to index\n"
        << "              %bi = arith.index_cast %bi32 : i32 to index\n"
        << "              %di = arith.index_cast %di32 : i32 to index\n"
        << "              %av = memref.load %arg2[%ai] : " << i8b << "\n"
        << "              %bv = memref.load %arg3[%bi] : " << i8b << "\n"
        << "              %ov = arith.select %take_a, %av, %bv : i8\n"
        << "              memref.store %ov, %arg0[%di] : " << i8b << "\n"
        << "            }\n"
        << "          }\n"
        << "        } else {\n"
        << "          %is_m1 = arith.cmpi eq, %mode, %c1 : i32\n"
        << "          scf.if %is_m1 {\n"
        << "            %rc = arith.muli %arg6, %arg7 : i32\n"
        << "            %rem = arith.remui %gid, %rc : i32\n"
        << "            %row = arith.divui %rem, %arg7 : i32\n"
        << "            %col = arith.remui %rem, %arg7 : i32\n"
        << "            %diff = arith.subi %col, %row : i32\n"
        << "            %is_up = arith.cmpi ne, %sub, %c0 : i32\n"
        << "            %up_ok = arith.cmpi sge, %diff, %arg8 : i32\n"
        << "            %lo_ok = arith.cmpi sle, %diff, %arg8 : i32\n"
        << "            %keep = arith.select %is_up, %up_ok, %lo_ok : i1\n"
        << "            %base = arith.muli %gid, %eb : i32\n"
        << "            scf.for %b = %c0_idx to %eb_idx step %c1_idx {\n"
        << "              %b32 = arith.index_cast %b : index to i32\n"
        << "              %pi32 = arith.addi %base, %b32 : i32\n"
        << "              %pi = arith.index_cast %pi32 : i32 to index\n"
        << "              %sv = memref.load %arg1[%pi] : " << i8b << "\n"
        << "              %ov = arith.select %keep, %sv, %c0_i8 : i8\n"
        << "              memref.store %ov, %arg0[%pi] : " << i8b << "\n"
        << "            }\n"
        << "          } else {\n"
        << "            %is_m2 = arith.cmpi eq, %mode, %c2 : i32\n"
        << "            scf.if %is_m2 {\n"
        << "              %gi = arith.index_cast %gid : i32 to index\n"
        << "              %is_fill = arith.cmpi eq, %pred_op, %c6 : i32\n"
        << "              scf.if %is_fill {\n"
        << "                %fv = arith.trunci %arg6 : i32 to i8\n"
        << "                memref.store %fv, %arg0[%gi] : " << i8b << "\n"
        << "              } else {\n"
        << "                %is_not = arith.cmpi eq, %pred_op, %c5 : i32\n"
        << "                scf.if %is_not {\n"
        << "                  %sv = memref.load %arg1[%gi] : " << i8b << "\n"
        << "                  %iz = arith.cmpi eq, %sv, %c0_i8 : i8\n"
        << "                  %nv = arith.select %iz, %c1_i8, %c0_i8 : i8\n"
        << "                  memref.store %nv, %arg0[%gi] : " << i8b << "\n"
        << "                } else {\n"
        << "                  %dt_f32 = arith.cmpi eq, %sub, %c0 : i32\n"
        << "                  %dt_f16 = arith.cmpi eq, %sub, %c1 : i32\n"
        << "                  %sgn, %exp_all1, %man_zero = scf.if %dt_f32 -> (i1, i1, i1) {\n"
        << "                    %b0i = arith.shli %gid, %c2 : i32\n"
        << "                    %b1i = arith.addi %b0i, %c1 : i32\n"
        << "                    %b2i = arith.addi %b0i, %c2 : i32\n"
        << "                    %b3i = arith.addi %b0i, %c3 : i32\n"
        << "                    %x0 = arith.index_cast %b0i : i32 to index\n"
        << "                    %x1 = arith.index_cast %b1i : i32 to index\n"
        << "                    %x2 = arith.index_cast %b2i : i32 to index\n"
        << "                    %x3 = arith.index_cast %b3i : i32 to index\n"
        << "                    %v0 = memref.load %arg1[%x0] : " << i8b << "\n"
        << "                    %v1 = memref.load %arg1[%x1] : " << i8b << "\n"
        << "                    %v2 = memref.load %arg1[%x2] : " << i8b << "\n"
        << "                    %v3 = memref.load %arg1[%x3] : " << i8b << "\n"
        << "                    %u0 = arith.extui %v0 : i8 to i32\n"
        << "                    %u1 = arith.extui %v1 : i8 to i32\n"
        << "                    %u2 = arith.extui %v2 : i8 to i32\n"
        << "                    %u3 = arith.extui %v3 : i8 to i32\n"
        << "                    %s1 = arith.shli %u1, %c8 : i32\n"
        << "                    %s2 = arith.shli %u2, %c16 : i32\n"
        << "                    %s3 = arith.shli %u3, %c24 : i32\n"
        << "                    %w01 = arith.ori %u0, %s1 : i32\n"
        << "                    %w23 = arith.ori %s2, %s3 : i32\n"
        << "                    %bits = arith.ori %w01, %w23 : i32\n"
        << "                    %sb = arith.shrui %bits, %c31 : i32\n"
        << "                    %is_neg = arith.cmpi ne, %sb, %c0 : i32\n"
        << "                    %ebits0 = arith.shrui %bits, %c23 : i32\n"
        << "                    %ebits = arith.andi %ebits0, %c255 : i32\n"
        << "                    %e1 = arith.cmpi eq, %ebits, %c255 : i32\n"
        << "                    %mbits = arith.andi %bits, %cm23 : i32\n"
        << "                    %m0 = arith.cmpi eq, %mbits, %c0 : i32\n"
        << "                    scf.yield %is_neg, %e1, %m0 : i1, i1, i1\n"
        << "                  } else {\n"
        << "                    %b0i = arith.shli %gid, %c1 : i32\n"
        << "                    %b1i = arith.addi %b0i, %c1 : i32\n"
        << "                    %x0 = arith.index_cast %b0i : i32 to index\n"
        << "                    %x1 = arith.index_cast %b1i : i32 to index\n"
        << "                    %v0 = memref.load %arg1[%x0] : " << i8b << "\n"
        << "                    %v1 = memref.load %arg1[%x1] : " << i8b << "\n"
        << "                    %u0 = arith.extui %v0 : i8 to i32\n"
        << "                    %u1 = arith.extui %v1 : i8 to i32\n"
        << "                    %s1 = arith.shli %u1, %c8 : i32\n"
        << "                    %h16 = arith.ori %u0, %s1 : i32\n"
        << "                    %sb = arith.shrui %h16, %c15 : i32\n"
        << "                    %is_neg = arith.cmpi ne, %sb, %c0 : i32\n"
        << "                    %e1, %m0 = scf.if %dt_f16 -> (i1, i1) {\n"
        << "                      %eb0 = arith.shrui %h16, %c10 : i32\n"
        << "                      %ebv = arith.andi %eb0, %c31 : i32\n"
        << "                      %he1 = arith.cmpi eq, %ebv, %c31 : i32\n"
        << "                      %hmv = arith.andi %h16, %c1023 : i32\n"
        << "                      %hm0 = arith.cmpi eq, %hmv, %c0 : i32\n"
        << "                      scf.yield %he1, %hm0 : i1, i1\n"
        << "                    } else {\n"
        << "                      %eb0 = arith.shrui %h16, %c7 : i32\n"
        << "                      %ebv = arith.andi %eb0, %c255 : i32\n"
        << "                      %be1 = arith.cmpi eq, %ebv, %c255 : i32\n"
        << "                      %bmv = arith.andi %h16, %c127 : i32\n"
        << "                      %bm0 = arith.cmpi eq, %bmv, %c0 : i32\n"
        << "                      scf.yield %be1, %bm0 : i1, i1\n"
        << "                    }\n"
        << "                    scf.yield %is_neg, %e1, %m0 : i1, i1, i1\n"
        << "                  }\n"
        << "                  %is_inf = arith.andi %exp_all1, %man_zero : i1\n"
        << "                  %not_m0 = arith.xori %man_zero, %true_i1 : i1\n"
        << "                  %is_nan = arith.andi %exp_all1, %not_m0 : i1\n"
        << "                  %not_neg = arith.xori %sgn, %true_i1 : i1\n"
        << "                  %is_ninf = arith.andi %is_inf, %sgn : i1\n"
        << "                  %is_pinf = arith.andi %is_inf, %not_neg : i1\n"
        << "                  %is_fin = arith.xori %exp_all1, %true_i1 : i1\n"
        << "                  %p0 = arith.cmpi eq, %pred_op, %c0 : i32\n"
        << "                  %p1 = arith.cmpi eq, %pred_op, %c1 : i32\n"
        << "                  %p2 = arith.cmpi eq, %pred_op, %c2 : i32\n"
        << "                  %p3 = arith.cmpi eq, %pred_op, %c3 : i32\n"
        << "                  %r3 = arith.select %p3, %is_nan, %is_fin : i1\n"
        << "                  %r2 = arith.select %p2, %is_inf, %r3 : i1\n"
        << "                  %r1 = arith.select %p1, %is_pinf, %r2 : i1\n"
        << "                  %res = arith.select %p0, %is_ninf, %r1 : i1\n"
        << "                  %ov = arith.select %res, %c1_i8, %c0_i8 : i8\n"
        << "                  memref.store %ov, %arg0[%gi] : " << i8b << "\n"
        << "                }\n"
        << "              }\n"
        << "            } else {\n"
        << "              %is_m3 = arith.cmpi eq, %mode, %c3 : i32\n"
        << "              scf.if %is_m3 {\n"
        << "                %is_any = arith.cmpi ne, %sub, %c0 : i32\n"
        << "                %cols_idx = arith.index_cast %arg6 : i32 to index\n"
        << "                %rbase = arith.muli %gid, %arg6 : i32\n"
        << "                %init_b = arith.select %is_any, %false_i1, %true_i1 : i1\n"
        << "                %acc = scf.for %j = %c0_idx to %cols_idx step %c1_idx iter_args(%a = %init_b) -> (i1) {\n"
        << "                  %j32 = arith.index_cast %j : index to i32\n"
        << "                  %oi32 = arith.addi %rbase, %j32 : i32\n"
        << "                  %oi = arith.index_cast %oi32 : i32 to index\n"
        << "                  %bv = memref.load %arg1[%oi] : " << i8b << "\n"
        << "                  %nz = arith.cmpi ne, %bv, %c0_i8 : i8\n"
        << "                  %na_any = arith.ori %a, %nz : i1\n"
        << "                  %na_all = arith.andi %a, %nz : i1\n"
        << "                  %na = arith.select %is_any, %na_any, %na_all : i1\n"
        << "                  scf.yield %na : i1\n"
        << "                }\n"
        << "                %gi = arith.index_cast %gid : i32 to index\n"
        << "                %ov = arith.select %acc, %c1_i8, %c0_i8 : i8\n"
        << "                memref.store %ov, %arg0[%gi] : " << i8b << "\n"
        << "              } else {\n"
        << "                %gi = arith.index_cast %gid : i32 to index\n"
        << "                %is_b3 = arith.cmpi eq, %sub, %c3 : i32\n"
        << "                %is_b4 = arith.cmpi eq, %sub, %c4 : i32\n"
        << "                %is_bool_bin = arith.ori %is_b3, %is_b4 : i1\n"
        << "                scf.if %is_bool_bin {\n"
        << "                  %av = memref.load %arg1[%gi] : " << i8b << "\n"
        << "                  %bv = memref.load %arg2[%gi] : " << i8b << "\n"
        << "                  %anz = arith.cmpi ne, %av, %c0_i8 : i8\n"
        << "                  %bnz = arith.cmpi ne, %bv, %c0_i8 : i8\n"
        << "                  %v_and = arith.andi %anz, %bnz : i1\n"
        << "                  %v_or = arith.ori %anz, %bnz : i1\n"
        << "                  %res = arith.select %is_b4, %v_or, %v_and : i1\n"
        << "                  %ov = arith.select %res, %c1_i8, %c0_i8 : i8\n"
        << "                  memref.store %ov, %arg0[%gi] : " << i8b << "\n"
        << "                } else {\n"
        << "                  %b0i = arith.shli %gid, %c2 : i32\n"
        << "                  %b1i = arith.addi %b0i, %c1 : i32\n"
        << "                  %b2i = arith.addi %b0i, %c2 : i32\n"
        << "                  %b3i = arith.addi %b0i, %c3 : i32\n"
        << "                  %x0 = arith.index_cast %b0i : i32 to index\n"
        << "                  %x1 = arith.index_cast %b1i : i32 to index\n"
        << "                  %x2 = arith.index_cast %b2i : i32 to index\n"
        << "                  %x3 = arith.index_cast %b3i : i32 to index\n"
        << "                  %a0 = memref.load %arg1[%x0] : " << i8b << "\n"
        << "                  %a1 = memref.load %arg1[%x1] : " << i8b << "\n"
        << "                  %a2 = memref.load %arg1[%x2] : " << i8b << "\n"
        << "                  %a3 = memref.load %arg1[%x3] : " << i8b << "\n"
        << "                  %au0 = arith.extui %a0 : i8 to i32\n"
        << "                  %au1 = arith.extui %a1 : i8 to i32\n"
        << "                  %au2 = arith.extui %a2 : i8 to i32\n"
        << "                  %au3 = arith.extui %a3 : i8 to i32\n"
        << "                  %as1 = arith.shli %au1, %c8 : i32\n"
        << "                  %as2 = arith.shli %au2, %c16 : i32\n"
        << "                  %as3 = arith.shli %au3, %c24 : i32\n"
        << "                  %aw01 = arith.ori %au0, %as1 : i32\n"
        << "                  %aw23 = arith.ori %as2, %as3 : i32\n"
        << "                  %abits = arith.ori %aw01, %aw23 : i32\n"
        << "                  %af = arith.bitcast %abits : i32 to f32\n"
        << "                  %is_s1 = arith.cmpi eq, %sub, %c1 : i32\n"
        << "                  %is_s5 = arith.cmpi eq, %sub, %c5 : i32\n"
        << "                  %is_sc = arith.ori %is_s1, %is_s5 : i1\n"
        << "                  %bf = scf.if %is_sc -> (f32) {\n"
        << "                    %sf = arith.bitcast %arg6 : i32 to f32\n"
        << "                    scf.yield %sf : f32\n"
        << "                  } else {\n"
        << "                    %b0 = memref.load %arg2[%x0] : " << i8b << "\n"
        << "                    %b1 = memref.load %arg2[%x1] : " << i8b << "\n"
        << "                    %b2 = memref.load %arg2[%x2] : " << i8b << "\n"
        << "                    %b3 = memref.load %arg2[%x3] : " << i8b << "\n"
        << "                    %bu0 = arith.extui %b0 : i8 to i32\n"
        << "                    %bu1 = arith.extui %b1 : i8 to i32\n"
        << "                    %bu2 = arith.extui %b2 : i8 to i32\n"
        << "                    %bu3 = arith.extui %b3 : i8 to i32\n"
        << "                    %bs1 = arith.shli %bu1, %c8 : i32\n"
        << "                    %bs2 = arith.shli %bu2, %c16 : i32\n"
        << "                    %bs3 = arith.shli %bu3, %c24 : i32\n"
        << "                    %bw01 = arith.ori %bu0, %bs1 : i32\n"
        << "                    %bw23 = arith.ori %bs2, %bs3 : i32\n"
        << "                    %bbits = arith.ori %bw01, %bw23 : i32\n"
        << "                    %bfv = arith.bitcast %bbits : i32 to f32\n"
        << "                    scf.yield %bfv : f32\n"
        << "                  }\n"
        << "                  %is_s2 = arith.cmpi eq, %sub, %c2 : i32\n"
        << "                  %is_ne = arith.ori %is_s2, %is_s5 : i1\n"
        << "                  %eqv = arith.cmpf oeq, %af, %bf : f32\n"
        << "                  %nev = arith.cmpf une, %af, %bf : f32\n"
        << "                  %res = arith.select %is_ne, %nev, %eqv : i1\n"
        << "                  %ov = arith.select %res, %c1_i8, %c0_i8 : i8\n"
        << "                  memref.store %ov, %arg0[%gi] : " << i8b << "\n"
        << "                }\n"
        << "              }\n"
        << "            }\n"
        << "          }\n"
        << "        }\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::reduce_strided) {
    // General multi-dim strided sum / mean reduction across FP32, BF16, FP16 in f64.
    // Args: 0=dst(i16), 1=src(i16), 2=num_outputs, 3=num_inputs,
    //       4=mode_flags (bits0..1=dtype: 0=f32,1=bf16,2=f16; bits2..3=op: 0=sum,1=mean;
    //                     bits4..7=in_dims; bits8..11=out_dims),
    //       5=in_s0, 6=in_st0, 7=in_st1,
    //       8=out_s0, 9=out_s1,
    //       10=out_dst_st0, 11=out_dst_st1, 12=out_dst_st2,
    //       13=out_src_st0, 14=out_src_st1, 15=out_src_st2
    const char* const i16b = "memref<?xi16, #spirv.storage_class<StorageBuffer>>";
    out << "      %ok = arith.cmpi ult, %gid, %arg2 : i32\n"
        << "      scf.if %ok {\n"
        << "        %c0 = arith.constant 0 : i32\n"
        << "        %c1 = arith.constant 1 : i32\n"
        << "        %c2 = arith.constant 2 : i32\n"
        << "        %c3 = arith.constant 3 : i32\n"
        << "        %c4 = arith.constant 4 : i32\n"
        << "        %c8 = arith.constant 8 : i32\n"
        << "        %c15 = arith.constant 15 : i32\n"
        << "        %c16 = arith.constant 16 : i32\n"
        << "        %c7fff = arith.constant 32767 : i32\n"
        << "        %c0_idx = arith.constant 0 : index\n"
        << "        %c1_idx = arith.constant 1 : index\n"
        << "        %zero64 = arith.constant 0.000000e+00 : f64\n"
        << "        %dt = arith.andi %arg4, %c3 : i32\n"
        << "        %op_sh = arith.shrui %arg4, %c2 : i32\n"
        << "        %op = arith.andi %op_sh, %c3 : i32\n"
        << "        %id_sh = arith.shrui %arg4, %c4 : i32\n"
        << "        %in_dims = arith.andi %id_sh, %c15 : i32\n"
        << "        %od_sh = arith.shrui %arg4, %c8 : i32\n"
        << "        %out_dims = arith.andi %od_sh, %c15 : i32\n"
        << "        %od_le1 = arith.cmpi ule, %out_dims, %c1 : i32\n"
        << "        %od_eq2 = arith.cmpi eq, %out_dims, %c2 : i32\n"
        << "        %ok0, %ok1, %ok2 = scf.if %od_le1 -> (i32, i32, i32) {\n"
        << "          scf.yield %gid, %c0, %c0 : i32, i32, i32\n"
        << "        } else {\n"
        << "          %r0, %r1, %r2 = scf.if %od_eq2 -> (i32, i32, i32) {\n"
        << "            %d0 = arith.remui %gid, %arg8 : i32\n"
        << "            %d1 = arith.divui %gid, %arg8 : i32\n"
        << "            scf.yield %d0, %d1, %c0 : i32, i32, i32\n"
        << "          } else {\n"
        << "            %d0 = arith.remui %gid, %arg8 : i32\n"
        << "            %q0 = arith.divui %gid, %arg8 : i32\n"
        << "            %d1 = arith.remui %q0, %arg9 : i32\n"
        << "            %d2 = arith.divui %q0, %arg9 : i32\n"
        << "            scf.yield %d0, %d1, %d2 : i32, i32, i32\n"
        << "          }\n"
        << "          scf.yield %r0, %r1, %r2 : i32, i32, i32\n"
        << "        }\n"
        << "        %ds0 = arith.muli %ok0, %arg10 : i32\n"
        << "        %ds1 = arith.muli %ok1, %arg11 : i32\n"
        << "        %ds2 = arith.muli %ok2, %arg12 : i32\n"
        << "        %ds01 = arith.addi %ds0, %ds1 : i32\n"
        << "        %dst_el = arith.addi %ds01, %ds2 : i32\n"
        << "        %ss0 = arith.muli %ok0, %arg13 : i32\n"
        << "        %ss1 = arith.muli %ok1, %arg14 : i32\n"
        << "        %ss2 = arith.muli %ok2, %arg15 : i32\n"
        << "        %ss01 = arith.addi %ss0, %ss1 : i32\n"
        << "        %src_base = arith.addi %ss01, %ss2 : i32\n"
        << "        %in_le1 = arith.cmpi ule, %in_dims, %c1 : i32\n"
        << "        %dt_f32 = arith.cmpi eq, %dt, %c0 : i32\n"
        << "        %dt_bf = arith.cmpi eq, %dt, %c1 : i32\n"
        << "        %nin_idx = arith.index_cast %arg3 : i32 to index\n"
        << "        %acc = scf.for %r = %c0_idx to %nin_idx step %c1_idx iter_args(%s = %zero64) -> (f64) {\n"
        << "          %r32 = arith.index_cast %r : index to i32\n"
        << "          %ik0, %ik1 = scf.if %in_le1 -> (i32, i32) {\n"
        << "            scf.yield %r32, %c0 : i32, i32\n"
        << "          } else {\n"
        << "            %d0 = arith.remui %r32, %arg5 : i32\n"
        << "            %d1 = arith.divui %r32, %arg5 : i32\n"
        << "            scf.yield %d0, %d1 : i32, i32\n"
        << "          }\n"
        << "          %is0 = arith.muli %ik0, %arg6 : i32\n"
        << "          %is1 = arith.muli %ik1, %arg7 : i32\n"
        << "          %ioff = arith.addi %is0, %is1 : i32\n"
        << "          %sel = arith.addi %src_base, %ioff : i32\n"
        << "          %fv = scf.if %dt_f32 -> (f32) {\n"
        << "            %p0 = arith.shli %sel, %c1 : i32\n"
        << "            %p1 = arith.addi %p0, %c1 : i32\n"
        << "            %i0 = arith.index_cast %p0 : i32 to index\n"
        << "            %i1 = arith.index_cast %p1 : i32 to index\n"
        << "            %lo = memref.load %arg1[%i0] : " << i16b << "\n"
        << "            %hi = memref.load %arg1[%i1] : " << i16b << "\n"
        << "            %lo32 = arith.extui %lo : i16 to i32\n"
        << "            %hi32 = arith.extui %hi : i16 to i32\n"
        << "            %hsh = arith.shli %hi32, %c16 : i32\n"
        << "            %bits = arith.ori %hsh, %lo32 : i32\n"
        << "            %f32v = arith.bitcast %bits : i32 to f32\n"
        << "            scf.yield %f32v : f32\n"
        << "          } else {\n"
        << "            %ix = arith.index_cast %sel : i32 to index\n"
        << "            %v16 = memref.load %arg1[%ix] : " << i16b << "\n"
        << "            %f16v = scf.if %dt_bf -> (f32) {\n"
        << "              %u32 = arith.extui %v16 : i16 to i32\n"
        << "              %sh = arith.shli %u32, %c16 : i32\n"
        << "              %bf = arith.bitcast %sh : i32 to f32\n"
        << "              scf.yield %bf : f32\n"
        << "            } else {\n"
        << "              %hf16 = arith.bitcast %v16 : i16 to f16\n"
        << "              %hf = arith.extf %hf16 : f16 to f32\n"
        << "              scf.yield %hf : f32\n"
        << "            }\n"
        << "            scf.yield %f16v : f32\n"
        << "          }\n"
        << "          %f64v = arith.extf %fv : f32 to f64\n"
        << "          %ns = arith.addf %s, %f64v : f64\n"
        << "          scf.yield %ns : f64\n"
        << "        }\n"
        << "        %is_mean = arith.cmpi eq, %op, %c1 : i32\n"
        << "        %nin_f64 = arith.uitofp %arg3 : i32 to f64\n"
        << "        %mean64 = arith.divf %acc, %nin_f64 : f64\n"
        << "        %fin64 = arith.select %is_mean, %mean64, %acc : f64\n"
        << "        %res = arith.truncf %fin64 : f64 to f32\n"
        << "        scf.if %dt_f32 {\n"
        << "          %rb = arith.bitcast %res : f32 to i32\n"
        << "          %rlo = arith.trunci %rb : i32 to i16\n"
        << "          %rh32 = arith.shrui %rb, %c16 : i32\n"
        << "          %rhi = arith.trunci %rh32 : i32 to i16\n"
        << "          %dp0 = arith.shli %dst_el, %c1 : i32\n"
        << "          %dp1 = arith.addi %dp0, %c1 : i32\n"
        << "          %di0 = arith.index_cast %dp0 : i32 to index\n"
        << "          %di1 = arith.index_cast %dp1 : i32 to index\n"
        << "          memref.store %rlo, %arg0[%di0] : " << i16b << "\n"
        << "          memref.store %rhi, %arg0[%di1] : " << i16b << "\n"
        << "        } else {\n"
        << "          %o16 = scf.if %dt_bf -> (i16) {\n"
        << "            %raw = arith.bitcast %res : f32 to i32\n"
        << "            %sh = arith.shrui %raw, %c16 : i32\n"
        << "            %lsb = arith.andi %sh, %c1 : i32\n"
        << "            %bias = arith.addi %lsb, %c7fff : i32\n"
        << "            %sum = arith.addi %raw, %bias : i32\n"
        << "            %rnd = arith.shrui %sum, %c16 : i32\n"
        << "            %b16 = arith.trunci %rnd : i32 to i16\n"
        << "            scf.yield %b16 : i16\n"
        << "          } else {\n"
        << "            %h16 = arith.truncf %res : f32 to f16\n"
        << "            %u16 = arith.bitcast %h16 : f16 to i16\n"
        << "            scf.yield %u16 : i16\n"
        << "          }\n"
        << "          %dix = arith.index_cast %dst_el : i32 to index\n"
        << "          memref.store %o16, %arg0[%dix] : " << i16b << "\n"
        << "        }\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::fmha_fwd) {
    // Single-dispatch fused FlashAttention forward (PyTorchMemEffAttention fmha_cutlassF).
    // Supports FP32/BF16/FP16, BHSD/BSHD Q/K/V layouts, NoMask/CausalTopLeft/CausalBottomRight,
    // optional broadcast attn_bias, exact f64 softmax + LSE output (kAlignLSE = 32), and
    // all-masked-row safety (out = 0, lse = 0).
    // Args: 0=dst_o(i16), 1=dst_lse(f32 as 2*i16), 2=Q, 3=K, 4=V, 5=bias,
    //       6=total_rows(B*H*M), 7=flags, 8=scale_bits, 9=H, 10=M, 11=N, 12=K, 13=Kv,
    //       14=o_strideM, 15=bias_strideM
    const char* const i16b = "memref<?xi16, #spirv.storage_class<StorageBuffer>>";
    auto emit_i16_load = [&](const std::string& pfx, const std::string& buf,
                             const std::string& elem_i32, const std::string& ind) {
      out << ind << pfx << " = scf.if %dt_f32 -> (f32) {\n"
          << ind << "  " << pfx << "_p0 = arith.shli " << elem_i32 << ", %c1 : i32\n"
          << ind << "  " << pfx << "_p1 = arith.addi " << pfx << "_p0, %c1 : i32\n"
          << ind << "  " << pfx << "_i0 = arith.index_cast " << pfx << "_p0 : i32 to index\n"
          << ind << "  " << pfx << "_i1 = arith.index_cast " << pfx << "_p1 : i32 to index\n"
          << ind << "  " << pfx << "_lo = memref.load " << buf << "[" << pfx << "_i0] : " << i16b << "\n"
          << ind << "  " << pfx << "_hi = memref.load " << buf << "[" << pfx << "_i1] : " << i16b << "\n"
          << ind << "  " << pfx << "_l32 = arith.extui " << pfx << "_lo : i16 to i32\n"
          << ind << "  " << pfx << "_h32 = arith.extui " << pfx << "_hi : i16 to i32\n"
          << ind << "  " << pfx << "_hsh = arith.shli " << pfx << "_h32, %c16 : i32\n"
          << ind << "  " << pfx << "_bits = arith.ori " << pfx << "_hsh, " << pfx << "_l32 : i32\n"
          << ind << "  " << pfx << "_fv = arith.bitcast " << pfx << "_bits : i32 to f32\n"
          << ind << "  scf.yield " << pfx << "_fv : f32\n"
          << ind << "} else {\n"
          << ind << "  " << pfx << "_ix = arith.index_cast " << elem_i32 << " : i32 to index\n"
          << ind << "  " << pfx << "_v16 = memref.load " << buf << "[" << pfx << "_ix] : " << i16b << "\n"
          << ind << "  " << pfx << "_16f = scf.if %dt_bf -> (f32) {\n"
          << ind << "    " << pfx << "_u32 = arith.extui " << pfx << "_v16 : i16 to i32\n"
          << ind << "    " << pfx << "_sh = arith.shli " << pfx << "_u32, %c16 : i32\n"
          << ind << "    " << pfx << "_bf = arith.bitcast " << pfx << "_sh : i32 to f32\n"
          << ind << "    scf.yield " << pfx << "_bf : f32\n"
          << ind << "  } else {\n"
          << ind << "    " << pfx << "_hf16 = arith.bitcast " << pfx << "_v16 : i16 to f16\n"
          << ind << "    " << pfx << "_hf = arith.extf " << pfx << "_hf16 : f16 to f32\n"
          << ind << "    scf.yield " << pfx << "_hf : f32\n"
          << ind << "  }\n"
          << ind << "  scf.yield " << pfx << "_16f : f32\n"
          << ind << "}\n";
    };
    out << "      %ok = arith.cmpi ult, %gid, %arg6 : i32\n"
        << "      scf.if %ok {\n"
        << "        %c0 = arith.constant 0 : i32\n"
        << "        %c1 = arith.constant 1 : i32\n"
        << "        %c2 = arith.constant 2 : i32\n"
        << "        %c3 = arith.constant 3 : i32\n"
        << "        %c4 = arith.constant 4 : i32\n"
        << "        %c5 = arith.constant 5 : i32\n"
        << "        %c6 = arith.constant 6 : i32\n"
        << "        %c7 = arith.constant 7 : i32\n"
        << "        %c8 = arith.constant 8 : i32\n"
        << "        %c9 = arith.constant 9 : i32\n"
        << "        %c10 = arith.constant 10 : i32\n"
        << "        %c11 = arith.constant 11 : i32\n"
        << "        %c16 = arith.constant 16 : i32\n"
        << "        %c31 = arith.constant 31 : i32\n"
        << "        %c32 = arith.constant 32 : i32\n"
        << "        %c7fff = arith.constant 32767 : i32\n"
        << "        %c0_idx = arith.constant 0 : index\n"
        << "        %c1_idx = arith.constant 1 : index\n"
        << "        %zero64 = arith.constant 0.000000e+00 : f64\n"
        << "        %one64 = arith.constant 1.000000e+00 : f64\n"
        << "        %neg_inf64 = arith.constant -1.000000e+300 : f64\n"
        << "        %neg_huge64 = arith.constant -1.000000e+38 : f64\n"
        << "        %dt = arith.andi %arg7, %c3 : i32\n"
        << "        %dt_f32 = arith.cmpi eq, %dt, %c0 : i32\n"
        << "        %dt_bf = arith.cmpi eq, %dt, %c1 : i32\n"
        << "        %mt_sh = arith.shrui %arg7, %c2 : i32\n"
        << "        %mt = arith.andi %mt_sh, %c3 : i32\n"
        << "        %hb_sh = arith.shrui %arg7, %c4 : i32\n"
        << "        %hb_b = arith.andi %hb_sh, %c1 : i32\n"
        << "        %has_bias = arith.cmpi ne, %hb_b, %c0 : i32\n"
        << "        %wl_sh = arith.shrui %arg7, %c5 : i32\n"
        << "        %wl_b = arith.andi %wl_sh, %c1 : i32\n"
        << "        %write_lse = arith.cmpi ne, %wl_b, %c0 : i32\n"
        << "        %qb_sh = arith.shrui %arg7, %c6 : i32\n"
        << "        %qb_b = arith.andi %qb_sh, %c1 : i32\n"
        << "        %q_bshd = arith.cmpi ne, %qb_b, %c0 : i32\n"
        << "        %kb_sh = arith.shrui %arg7, %c7 : i32\n"
        << "        %kb_b = arith.andi %kb_sh, %c1 : i32\n"
        << "        %k_bshd = arith.cmpi ne, %kb_b, %c0 : i32\n"
        << "        %vb_sh = arith.shrui %arg7, %c8 : i32\n"
        << "        %vb_b = arith.andi %vb_sh, %c1 : i32\n"
        << "        %v_bshd = arith.cmpi ne, %vb_b, %c0 : i32\n"
        << "        %bb_sh = arith.shrui %arg7, %c9 : i32\n"
        << "        %bb_b = arith.andi %bb_sh, %c1 : i32\n"
        << "        %bias_has_b = arith.cmpi ne, %bb_b, %c0 : i32\n"
        << "        %bh_sh = arith.shrui %arg7, %c10 : i32\n"
        << "        %bh_b = arith.andi %bh_sh, %c1 : i32\n"
        << "        %bias_has_h = arith.cmpi ne, %bh_b, %c0 : i32\n"
        << "        %bm_sh = arith.shrui %arg7, %c11 : i32\n"
        << "        %bm_b = arith.andi %bm_sh, %c1 : i32\n"
        << "        %bias_has_m = arith.cmpi ne, %bm_b, %c0 : i32\n"
        << "        %m_id = arith.remui %gid, %arg10 : i32\n"
        << "        %bh_id = arith.divui %gid, %arg10 : i32\n"
        << "        %h_id = arith.remui %bh_id, %arg9 : i32\n"
        << "        %b_id = arith.divui %bh_id, %arg9 : i32\n"
        << "        %hk = arith.muli %arg9, %arg12 : i32\n"
        << "        %hkv = arith.muli %arg9, %arg13 : i32\n"
        << "        %mk = arith.muli %arg10, %arg12 : i32\n"
        << "        %nk = arith.muli %arg11, %arg12 : i32\n"
        << "        %nkv = arith.muli %arg11, %arg13 : i32\n"
        << "        %q_sm = arith.select %q_bshd, %hk, %arg12 : i32\n"
        << "        %q_sh = arith.select %q_bshd, %arg12, %mk : i32\n"
        << "        %q_sb = arith.muli %arg9, %mk : i32\n"
        << "        %k_sm = arith.select %k_bshd, %hk, %arg12 : i32\n"
        << "        %k_sh = arith.select %k_bshd, %arg12, %nk : i32\n"
        << "        %k_sb = arith.muli %arg9, %nk : i32\n"
        << "        %v_sm = arith.select %v_bshd, %hkv, %arg13 : i32\n"
        << "        %v_sh = arith.select %v_bshd, %arg13, %nkv : i32\n"
        << "        %v_sb = arith.muli %arg9, %nkv : i32\n"
        << "        %qb0 = arith.muli %b_id, %q_sb : i32\n"
        << "        %qb1 = arith.muli %h_id, %q_sh : i32\n"
        << "        %qb2 = arith.muli %m_id, %q_sm : i32\n"
        << "        %qb01 = arith.addi %qb0, %qb1 : i32\n"
        << "        %q_base = arith.addi %qb01, %qb2 : i32\n"
        << "        %kb0 = arith.muli %b_id, %k_sb : i32\n"
        << "        %kb1 = arith.muli %h_id, %k_sh : i32\n"
        << "        %k_bh_base = arith.addi %kb0, %kb1 : i32\n"
        << "        %vb0 = arith.muli %b_id, %v_sb : i32\n"
        << "        %vb1 = arith.muli %h_id, %v_sh : i32\n"
        << "        %v_bh_base = arith.addi %vb0, %vb1 : i32\n"
        << "        %bm_step = arith.select %bias_has_m, %arg15, %c0 : i32\n"
        << "        %bh_stride_raw = arith.muli %arg10, %arg15 : i32\n"
        << "        %bh_step = arith.select %bias_has_h, %bh_stride_raw, %c0 : i32\n"
        << "        %bb_mult = arith.select %bias_has_h, %arg9, %c1 : i32\n"
        << "        %bb_stride_raw = arith.muli %bb_mult, %bh_stride_raw : i32\n"
        << "        %bb_step = arith.select %bias_has_b, %bb_stride_raw, %c0 : i32\n"
        << "        %bias_b0 = arith.muli %b_id, %bb_step : i32\n"
        << "        %bias_h0 = arith.muli %h_id, %bh_step : i32\n"
        << "        %bias_m0 = arith.muli %m_id, %bm_step : i32\n"
        << "        %bias_bh = arith.addi %bias_b0, %bias_h0 : i32\n"
        << "        %bias_row_base = arith.addi %bias_bh, %bias_m0 : i32\n"
        << "        %is_tl = arith.cmpi eq, %mt, %c1 : i32\n"
        << "        %is_br = arith.cmpi eq, %mt, %c2 : i32\n"
        << "        %n_minus_m = arith.subi %arg11, %arg10 : i32\n"
        << "        %tl_lim = arith.addi %m_id, %c1 : i32\n"
        << "        %br_lim_s = arith.addi %tl_lim, %n_minus_m : i32\n"
        << "        %br_neg = arith.cmpi slt, %br_lim_s, %c0 : i32\n"
        << "        %br_lim = arith.select %br_neg, %c0, %br_lim_s : i32\n"
        << "        %c_lim0 = arith.select %is_br, %br_lim, %arg11 : i32\n"
        << "        %c_lim1 = arith.select %is_tl, %tl_lim, %c_lim0 : i32\n"
        << "        %lim_gt_n = arith.cmpi ugt, %c_lim1, %arg11 : i32\n"
        << "        %n_eff = arith.select %lim_gt_n, %arg11, %c_lim1 : i32\n"
        << "        %scale32 = arith.bitcast %arg8 : i32 to f32\n"
        << "        %scale64 = arith.extf %scale32 : f32 to f64\n"
        << "        %n_eff_idx = arith.index_cast %n_eff : i32 to index\n"
        << "        %k_idx = arith.index_cast %arg12 : i32 to index\n"
        << "        %kv_idx = arith.index_cast %arg13 : i32 to index\n"
        << "        %rmax, %rsum = scf.for %j = %c0_idx to %n_eff_idx step %c1_idx iter_args(%mx = %neg_inf64, %sm = %zero64) -> (f64, f64) {\n"
        << "          %j32 = arith.index_cast %j : index to i32\n"
        << "          %kj_off = arith.muli %j32, %k_sm : i32\n"
        << "          %k_row = arith.addi %k_bh_base, %kj_off : i32\n"
        << "          %dot = scf.for %d = %c0_idx to %k_idx step %c1_idx iter_args(%acc = %zero64) -> (f64) {\n"
        << "            %d32 = arith.index_cast %d : index to i32\n"
        << "            %q_el = arith.addi %q_base, %d32 : i32\n"
        << "            %k_el = arith.addi %k_row, %d32 : i32\n";
    emit_i16_load("%qv", "%arg2", "%q_el", "            ");
    emit_i16_load("%kv", "%arg3", "%k_el", "            ");
    out << "            %q64 = arith.extf %qv : f32 to f64\n"
        << "            %k64 = arith.extf %kv : f32 to f64\n"
        << "            %pr = arith.mulf %q64, %k64 : f64\n"
        << "            %na = arith.addf %acc, %pr : f64\n"
        << "            scf.yield %na : f64\n"
        << "          }\n"
        << "          %sc0 = arith.mulf %dot, %scale64 : f64\n"
        << "          %sc = scf.if %has_bias -> (f64) {\n"
        << "            %b_el = arith.addi %bias_row_base, %j32 : i32\n";
    emit_i16_load("%bv", "%arg5", "%b_el", "            ");
    out << "            %b64 = arith.extf %bv : f32 to f64\n"
        << "            %scb = arith.addf %sc0, %b64 : f64\n"
        << "            scf.yield %scb : f64\n"
        << "          } else {\n"
        << "            scf.yield %sc0 : f64\n"
        << "          }\n"
        << "          %valid_sc = arith.cmpf ogt, %sc, %neg_huge64 : f64\n"
        << "          %nmx, %nsm = scf.if %valid_sc -> (f64, f64) {\n"
        << "            %gt = arith.cmpf ogt, %sc, %mx : f64\n"
        << "            %mx2 = arith.select %gt, %sc, %mx : f64\n"
        << "            %dm = arith.subf %mx, %mx2 : f64\n"
        << "            %dm32 = arith.truncf %dm : f64 to f32\n"
        << "            %es32 = math.exp %dm32 : f32\n"
        << "            %es64 = arith.extf %es32 : f32 to f64\n"
        << "            %had_prev = arith.cmpf ogt, %mx, %neg_huge64 : f64\n"
        << "            %sm_scaled = arith.mulf %sm, %es64 : f64\n"
        << "            %sm_prev = arith.select %had_prev, %sm_scaled, %zero64 : f64\n"
        << "            %ds = arith.subf %sc, %mx2 : f64\n"
        << "            %ds32 = arith.truncf %ds : f64 to f32\n"
        << "            %ew32 = math.exp %ds32 : f32\n"
        << "            %ew64 = arith.extf %ew32 : f32 to f64\n"
        << "            %sm2 = arith.addf %sm_prev, %ew64 : f64\n"
        << "            scf.yield %mx2, %sm2 : f64, f64\n"
        << "          } else {\n"
        << "            scf.yield %mx, %sm : f64, f64\n"
        << "          }\n"
        << "          scf.yield %nmx, %nsm : f64, f64\n"
        << "        }\n"
        << "        %row_valid = arith.cmpf ogt, %rsum, %zero64 : f64\n"
        << "        %inv_sum = arith.divf %one64, %rsum : f64\n"
        << "        %ob_m = arith.muli %arg10, %arg14 : i32\n"
        << "        %ob0 = arith.muli %b_id, %ob_m : i32\n"
        << "        %ob1 = arith.muli %m_id, %arg14 : i32\n"
        << "        %ob2 = arith.muli %h_id, %arg13 : i32\n"
        << "        %ob01 = arith.addi %ob0, %ob1 : i32\n"
        << "        %o_base = arith.addi %ob01, %ob2 : i32\n"
        << "        scf.for %dv = %c0_idx to %kv_idx step %c1_idx {\n"
        << "          %dv32 = arith.index_cast %dv : index to i32\n"
        << "          %ov64 = scf.if %row_valid -> (f64) {\n"
        << "            %num = scf.for %j = %c0_idx to %n_eff_idx step %c1_idx iter_args(%oa = %zero64) -> (f64) {\n"
        << "              %j32 = arith.index_cast %j : index to i32\n"
        << "              %kj_off = arith.muli %j32, %k_sm : i32\n"
        << "              %k_row = arith.addi %k_bh_base, %kj_off : i32\n"
        << "              %dot2 = scf.for %d = %c0_idx to %k_idx step %c1_idx iter_args(%acc2 = %zero64) -> (f64) {\n"
        << "                %d32 = arith.index_cast %d : index to i32\n"
        << "                %q_el = arith.addi %q_base, %d32 : i32\n"
        << "                %k_el = arith.addi %k_row, %d32 : i32\n";
    emit_i16_load("%qv2", "%arg2", "%q_el", "                ");
    emit_i16_load("%kv2", "%arg3", "%k_el", "                ");
    out << "                %q64 = arith.extf %qv2 : f32 to f64\n"
        << "                %k64 = arith.extf %kv2 : f32 to f64\n"
        << "                %pr = arith.mulf %q64, %k64 : f64\n"
        << "                %na = arith.addf %acc2, %pr : f64\n"
        << "                scf.yield %na : f64\n"
        << "              }\n"
        << "              %sc0 = arith.mulf %dot2, %scale64 : f64\n"
        << "              %sc = scf.if %has_bias -> (f64) {\n"
        << "                %b_el = arith.addi %bias_row_base, %j32 : i32\n";
    emit_i16_load("%bv2", "%arg5", "%b_el", "                ");
    out << "                %b64 = arith.extf %bv2 : f32 to f64\n"
        << "                %scb = arith.addf %sc0, %b64 : f64\n"
        << "                scf.yield %scb : f64\n"
        << "              } else {\n"
        << "                scf.yield %sc0 : f64\n"
        << "              }\n"
        << "              %vj_off = arith.muli %j32, %v_sm : i32\n"
        << "              %v_row = arith.addi %v_bh_base, %vj_off : i32\n"
        << "              %v_el = arith.addi %v_row, %dv32 : i32\n";
    emit_i16_load("%vv", "%arg4", "%v_el", "              ");
    out << "              %v64 = arith.extf %vv : f32 to f64\n"
        << "              %ok_j = arith.cmpf ogt, %sc, %neg_huge64 : f64\n"
        << "              %ds = arith.subf %sc, %rmax : f64\n"
        << "              %ds32 = arith.truncf %ds : f64 to f32\n"
        << "              %ew32 = math.exp %ds32 : f32\n"
        << "              %ew64 = arith.extf %ew32 : f32 to f64\n"
        << "              %w64 = arith.select %ok_j, %ew64, %zero64 : f64\n"
        << "              %term = arith.mulf %w64, %v64 : f64\n"
        << "              %noa = arith.addf %oa, %term : f64\n"
        << "              scf.yield %noa : f64\n"
        << "            }\n"
        << "            %res64 = arith.mulf %num, %inv_sum : f64\n"
        << "            scf.yield %res64 : f64\n"
        << "          } else {\n"
        << "            scf.yield %zero64 : f64\n"
        << "          }\n"
        << "          %out32 = arith.truncf %ov64 : f64 to f32\n"
        << "          %o_el = arith.addi %o_base, %dv32 : i32\n"
        << "          scf.if %dt_f32 {\n"
        << "            %rb = arith.bitcast %out32 : f32 to i32\n"
        << "            %rlo = arith.trunci %rb : i32 to i16\n"
        << "            %rh32 = arith.shrui %rb, %c16 : i32\n"
        << "            %rhi = arith.trunci %rh32 : i32 to i16\n"
        << "            %dp0 = arith.shli %o_el, %c1 : i32\n"
        << "            %dp1 = arith.addi %dp0, %c1 : i32\n"
        << "            %di0 = arith.index_cast %dp0 : i32 to index\n"
        << "            %di1 = arith.index_cast %dp1 : i32 to index\n"
        << "            memref.store %rlo, %arg0[%di0] : " << i16b << "\n"
        << "            memref.store %rhi, %arg0[%di1] : " << i16b << "\n"
        << "          } else {\n"
        << "            %o16 = scf.if %dt_bf -> (i16) {\n"
        << "              %raw = arith.bitcast %out32 : f32 to i32\n"
        << "              %sh = arith.shrui %raw, %c16 : i32\n"
        << "              %lsb = arith.andi %sh, %c1 : i32\n"
        << "              %bias = arith.addi %lsb, %c7fff : i32\n"
        << "              %sum = arith.addi %raw, %bias : i32\n"
        << "              %rnd = arith.shrui %sum, %c16 : i32\n"
        << "              %b16 = arith.trunci %rnd : i32 to i16\n"
        << "              scf.yield %b16 : i16\n"
        << "            } else {\n"
        << "              %h16 = arith.truncf %out32 : f32 to f16\n"
        << "              %u16 = arith.bitcast %h16 : f16 to i16\n"
        << "              scf.yield %u16 : i16\n"
        << "            }\n"
        << "            %dix = arith.index_cast %o_el : i32 to index\n"
        << "            memref.store %o16, %arg0[%dix] : " << i16b << "\n"
        << "          }\n"
        << "        }\n"
        << "        scf.if %write_lse {\n"
        << "          %mp31 = arith.addi %arg10, %c31 : i32\n"
        << "          %lse_q = arith.divui %mp31, %c32 : i32\n"
        << "          %lse_dim = arith.muli %lse_q, %c32 : i32\n"
        << "          %lse_bh = arith.muli %bh_id, %lse_dim : i32\n"
        << "          %lse_el = arith.addi %lse_bh, %m_id : i32\n"
        << "          %lse64 = scf.if %row_valid -> (f64) {\n"
        << "            %rsum32 = arith.truncf %rsum : f64 to f32\n"
        << "            %ls32 = math.log %rsum32 : f32\n"
        << "            %ls64 = arith.extf %ls32 : f32 to f64\n"
        << "            %lv = arith.addf %rmax, %ls64 : f64\n"
        << "            scf.yield %lv : f64\n"
        << "          } else {\n"
        << "            scf.yield %zero64 : f64\n"
        << "          }\n"
        << "          %lse32 = arith.truncf %lse64 : f64 to f32\n"
        << "          %lb = arith.bitcast %lse32 : f32 to i32\n"
        << "          %llo = arith.trunci %lb : i32 to i16\n"
        << "          %lh32 = arith.shrui %lb, %c16 : i32\n"
        << "          %lhi = arith.trunci %lh32 : i32 to i16\n"
        << "          %lp0 = arith.shli %lse_el, %c1 : i32\n"
        << "          %lp1 = arith.addi %lp0, %c1 : i32\n"
        << "          %li0 = arith.index_cast %lp0 : i32 to index\n"
        << "          %li1 = arith.index_cast %lp1 : i32 to index\n"
        << "          memref.store %llo, %arg1[%li0] : " << i16b << "\n"
        << "          memref.store %lhi, %arg1[%li1] : " << i16b << "\n"
        << "        }\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  if (kind == GeneralStructuredKind::fmha_bwd) {
    // Single-output-per-phase fused FlashAttention backward (PyTorchMemEffAttention fmha_cutlassB).
    // Supports FP32/BF16/FP16, BHSD/BSHD layouts, NoMask/CausalTopLeft/CausalBottomRight,
    // optional broadcast attn_bias, exact f64 dQ (mode 0), dK (mode 1), dV (mode 2).
    // Args: 0=dst(i16), 1=Q, 2=K, 3=V, 4=dO, 5=LSE(f32 as 2*i16), 6=delta(f32 as 2*i16), 7=bias,
    //       8=total_rows, 9=flags, 10=scale_bits, 11=pack_hm, 12=pack_nk, 13=pack_kv_lse,
    //       14=delta_strideH, 15=bias_strideM
    const char* const i16b = "memref<?xi16, #spirv.storage_class<StorageBuffer>>";
    auto emit_i16_load = [&](const std::string& pfx, const std::string& buf,
                             const std::string& elem_i32, const std::string& ind) {
      out << ind << pfx << " = scf.if %dt_f32 -> (f32) {\n"
          << ind << "  " << pfx << "_p0 = arith.shli " << elem_i32 << ", %c1 : i32\n"
          << ind << "  " << pfx << "_p1 = arith.addi " << pfx << "_p0, %c1 : i32\n"
          << ind << "  " << pfx << "_i0 = arith.index_cast " << pfx << "_p0 : i32 to index\n"
          << ind << "  " << pfx << "_i1 = arith.index_cast " << pfx << "_p1 : i32 to index\n"
          << ind << "  " << pfx << "_lo = memref.load " << buf << "[" << pfx << "_i0] : " << i16b << "\n"
          << ind << "  " << pfx << "_hi = memref.load " << buf << "[" << pfx << "_i1] : " << i16b << "\n"
          << ind << "  " << pfx << "_l32 = arith.extui " << pfx << "_lo : i16 to i32\n"
          << ind << "  " << pfx << "_h32 = arith.extui " << pfx << "_hi : i16 to i32\n"
          << ind << "  " << pfx << "_hsh = arith.shli " << pfx << "_h32, %c16 : i32\n"
          << ind << "  " << pfx << "_bits = arith.ori " << pfx << "_hsh, " << pfx << "_l32 : i32\n"
          << ind << "  " << pfx << "_fv = arith.bitcast " << pfx << "_bits : i32 to f32\n"
          << ind << "  scf.yield " << pfx << "_fv : f32\n"
          << ind << "} else {\n"
          << ind << "  " << pfx << "_ix = arith.index_cast " << elem_i32 << " : i32 to index\n"
          << ind << "  " << pfx << "_v16 = memref.load " << buf << "[" << pfx << "_ix] : " << i16b << "\n"
          << ind << "  " << pfx << "_16f = scf.if %dt_bf -> (f32) {\n"
          << ind << "    " << pfx << "_u32 = arith.extui " << pfx << "_v16 : i16 to i32\n"
          << ind << "    " << pfx << "_sh = arith.shli " << pfx << "_u32, %c16 : i32\n"
          << ind << "    " << pfx << "_bf = arith.bitcast " << pfx << "_sh : i32 to f32\n"
          << ind << "    scf.yield " << pfx << "_bf : f32\n"
          << ind << "  } else {\n"
          << ind << "    " << pfx << "_hf16 = arith.bitcast " << pfx << "_v16 : i16 to f16\n"
          << ind << "    " << pfx << "_hf = arith.extf " << pfx << "_hf16 : f16 to f32\n"
          << ind << "    scf.yield " << pfx << "_hf : f32\n"
          << ind << "  }\n"
          << ind << "  scf.yield " << pfx << "_16f : f32\n"
          << ind << "}\n";
    };
    auto emit_f32_load = [&](const std::string& pfx, const std::string& buf,
                             const std::string& elem_i32, const std::string& ind) {
      out << ind << pfx << "_p0 = arith.shli " << elem_i32 << ", %c1 : i32\n"
          << ind << pfx << "_p1 = arith.addi " << pfx << "_p0, %c1 : i32\n"
          << ind << pfx << "_i0 = arith.index_cast " << pfx << "_p0 : i32 to index\n"
          << ind << pfx << "_i1 = arith.index_cast " << pfx << "_p1 : i32 to index\n"
          << ind << pfx << "_lo = memref.load " << buf << "[" << pfx << "_i0] : " << i16b << "\n"
          << ind << pfx << "_hi = memref.load " << buf << "[" << pfx << "_i1] : " << i16b << "\n"
          << ind << pfx << "_l32 = arith.extui " << pfx << "_lo : i16 to i32\n"
          << ind << pfx << "_h32 = arith.extui " << pfx << "_hi : i16 to i32\n"
          << ind << pfx << "_hsh = arith.shli " << pfx << "_h32, %c16 : i32\n"
          << ind << pfx << "_bits = arith.ori " << pfx << "_hsh, " << pfx << "_l32 : i32\n"
          << ind << pfx << " = arith.bitcast " << pfx << "_bits : i32 to f32\n";
    };
    auto emit_i16_store = [&](const std::string& val_f32, const std::string& elem_i32,
                              const std::string& pfx, const std::string& ind) {
      out << ind << "scf.if %dt_f32 {\n"
          << ind << "  " << pfx << "_rb = arith.bitcast " << val_f32 << " : f32 to i32\n"
          << ind << "  " << pfx << "_rlo = arith.trunci " << pfx << "_rb : i32 to i16\n"
          << ind << "  " << pfx << "_rh32 = arith.shrui " << pfx << "_rb, %c16 : i32\n"
          << ind << "  " << pfx << "_rhi = arith.trunci " << pfx << "_rh32 : i32 to i16\n"
          << ind << "  " << pfx << "_dp0 = arith.shli " << elem_i32 << ", %c1 : i32\n"
          << ind << "  " << pfx << "_dp1 = arith.addi " << pfx << "_dp0, %c1 : i32\n"
          << ind << "  " << pfx << "_di0 = arith.index_cast " << pfx << "_dp0 : i32 to index\n"
          << ind << "  " << pfx << "_di1 = arith.index_cast " << pfx << "_dp1 : i32 to index\n"
          << ind << "  memref.store " << pfx << "_rlo, %arg0[" << pfx << "_di0] : " << i16b << "\n"
          << ind << "  memref.store " << pfx << "_rhi, %arg0[" << pfx << "_di1] : " << i16b << "\n"
          << ind << "} else {\n"
          << ind << "  " << pfx << "_o16 = scf.if %dt_bf -> (i16) {\n"
          << ind << "    " << pfx << "_raw = arith.bitcast " << val_f32 << " : f32 to i32\n"
          << ind << "    " << pfx << "_sh = arith.shrui " << pfx << "_raw, %c16 : i32\n"
          << ind << "    " << pfx << "_lsb = arith.andi " << pfx << "_sh, %c1 : i32\n"
          << ind << "    " << pfx << "_bias = arith.addi " << pfx << "_lsb, %c7fff : i32\n"
          << ind << "    " << pfx << "_sum = arith.addi " << pfx << "_raw, " << pfx << "_bias : i32\n"
          << ind << "    " << pfx << "_rnd = arith.shrui " << pfx << "_sum, %c16 : i32\n"
          << ind << "    " << pfx << "_b16 = arith.trunci " << pfx << "_rnd : i32 to i16\n"
          << ind << "    scf.yield " << pfx << "_b16 : i16\n"
          << ind << "  } else {\n"
          << ind << "    " << pfx << "_h16 = arith.truncf " << val_f32 << " : f32 to f16\n"
          << ind << "    " << pfx << "_u16 = arith.bitcast " << pfx << "_h16 : f16 to i16\n"
          << ind << "    scf.yield " << pfx << "_u16 : i16\n"
          << ind << "  }\n"
          << ind << "  " << pfx << "_dix = arith.index_cast " << elem_i32 << " : i32 to index\n"
          << ind << "  memref.store " << pfx << "_o16, %arg0[" << pfx << "_dix] : " << i16b << "\n"
          << ind << "}\n";
    };
    out << "      %ok = arith.cmpi ult, %gid, %arg8 : i32\n"
        << "      scf.if %ok {\n"
        << "        %c0 = arith.constant 0 : i32\n"
        << "        %c1 = arith.constant 1 : i32\n"
        << "        %c2 = arith.constant 2 : i32\n"
        << "        %c3 = arith.constant 3 : i32\n"
        << "        %c4 = arith.constant 4 : i32\n"
        << "        %c5 = arith.constant 5 : i32\n"
        << "        %c7 = arith.constant 7 : i32\n"
        << "        %c8 = arith.constant 8 : i32\n"
        << "        %c9 = arith.constant 9 : i32\n"
        << "        %c10 = arith.constant 10 : i32\n"
        << "        %c11 = arith.constant 11 : i32\n"
        << "        %c12 = arith.constant 12 : i32\n"
        << "        %c13 = arith.constant 13 : i32\n"
        << "        %c14 = arith.constant 14 : i32\n"
        << "        %c16 = arith.constant 16 : i32\n"
        << "        %c7fff = arith.constant 32767 : i32\n"
        << "        %cffff = arith.constant 65535 : i32\n"
        << "        %c0_idx = arith.constant 0 : index\n"
        << "        %c1_idx = arith.constant 1 : index\n"
        << "        %zero64 = arith.constant 0.000000e+00 : f64\n"
        << "        %neg_huge64 = arith.constant -1.000000e+38 : f64\n"
        << "        %dt = arith.andi %arg9, %c3 : i32\n"
        << "        %dt_f32 = arith.cmpi eq, %dt, %c0 : i32\n"
        << "        %dt_bf = arith.cmpi eq, %dt, %c1 : i32\n"
        << "        %mt_sh = arith.shrui %arg9, %c2 : i32\n"
        << "        %mt = arith.andi %mt_sh, %c3 : i32\n"
        << "        %hb_sh = arith.shrui %arg9, %c4 : i32\n"
        << "        %hb_b = arith.andi %hb_sh, %c1 : i32\n"
        << "        %has_bias = arith.cmpi ne, %hb_b, %c0 : i32\n"
        << "        %md_sh = arith.shrui %arg9, %c5 : i32\n"
        << "        %mode = arith.andi %md_sh, %c3 : i32\n"
        << "        %qb_sh = arith.shrui %arg9, %c7 : i32\n"
        << "        %qb_b = arith.andi %qb_sh, %c1 : i32\n"
        << "        %q_bshd = arith.cmpi ne, %qb_b, %c0 : i32\n"
        << "        %kb_sh = arith.shrui %arg9, %c8 : i32\n"
        << "        %kb_b = arith.andi %kb_sh, %c1 : i32\n"
        << "        %k_bshd = arith.cmpi ne, %kb_b, %c0 : i32\n"
        << "        %vb_sh = arith.shrui %arg9, %c9 : i32\n"
        << "        %vb_b = arith.andi %vb_sh, %c1 : i32\n"
        << "        %v_bshd = arith.cmpi ne, %vb_b, %c0 : i32\n"
        << "        %gb_sh = arith.shrui %arg9, %c10 : i32\n"
        << "        %gb_b = arith.andi %gb_sh, %c1 : i32\n"
        << "        %go_bshd = arith.cmpi ne, %gb_b, %c0 : i32\n"
        << "        %db_sh = arith.shrui %arg9, %c11 : i32\n"
        << "        %db_b = arith.andi %db_sh, %c1 : i32\n"
        << "        %dst_bshd = arith.cmpi ne, %db_b, %c0 : i32\n"
        << "        %bb_sh = arith.shrui %arg9, %c12 : i32\n"
        << "        %bb_b = arith.andi %bb_sh, %c1 : i32\n"
        << "        %bias_has_b = arith.cmpi ne, %bb_b, %c0 : i32\n"
        << "        %bh_sh = arith.shrui %arg9, %c13 : i32\n"
        << "        %bh_b = arith.andi %bh_sh, %c1 : i32\n"
        << "        %bias_has_h = arith.cmpi ne, %bh_b, %c0 : i32\n"
        << "        %bm_sh = arith.shrui %arg9, %c14 : i32\n"
        << "        %bm_b = arith.andi %bm_sh, %c1 : i32\n"
        << "        %bias_has_m = arith.cmpi ne, %bm_b, %c0 : i32\n"
        << "        %H = arith.andi %arg11, %cffff : i32\n"
        << "        %M = arith.shrui %arg11, %c16 : i32\n"
        << "        %N = arith.andi %arg12, %cffff : i32\n"
        << "        %K = arith.shrui %arg12, %c16 : i32\n"
        << "        %Kv = arith.andi %arg13, %cffff : i32\n"
        << "        %lse_sh = arith.shrui %arg13, %c16 : i32\n"
        << "        %scale32 = arith.bitcast %arg10 : i32 to f32\n"
        << "        %scale64 = arith.extf %scale32 : f32 to f64\n"
        << "        %hk = arith.muli %H, %K : i32\n"
        << "        %hkv = arith.muli %H, %Kv : i32\n"
        << "        %mk = arith.muli %M, %K : i32\n"
        << "        %mkv = arith.muli %M, %Kv : i32\n"
        << "        %nk = arith.muli %N, %K : i32\n"
        << "        %nkv = arith.muli %N, %Kv : i32\n"
        << "        %q_sm = arith.select %q_bshd, %hk, %K : i32\n"
        << "        %q_sh = arith.select %q_bshd, %K, %mk : i32\n"
        << "        %q_sb = arith.muli %H, %mk : i32\n"
        << "        %k_sm = arith.select %k_bshd, %hk, %K : i32\n"
        << "        %k_sh = arith.select %k_bshd, %K, %nk : i32\n"
        << "        %k_sb = arith.muli %H, %nk : i32\n"
        << "        %v_sm = arith.select %v_bshd, %hkv, %Kv : i32\n"
        << "        %v_sh = arith.select %v_bshd, %Kv, %nkv : i32\n"
        << "        %v_sb = arith.muli %H, %nkv : i32\n"
        << "        %go_sm = arith.select %go_bshd, %hkv, %Kv : i32\n"
        << "        %go_sh = arith.select %go_bshd, %Kv, %mkv : i32\n"
        << "        %go_sb = arith.muli %H, %mkv : i32\n"
        << "        %bm_step = arith.select %bias_has_m, %arg15, %c0 : i32\n"
        << "        %bh_stride_raw = arith.muli %M, %arg15 : i32\n"
        << "        %bh_step = arith.select %bias_has_h, %bh_stride_raw, %c0 : i32\n"
        << "        %bb_mult = arith.select %bias_has_h, %H, %c1 : i32\n"
        << "        %bb_stride_raw = arith.muli %bb_mult, %bh_stride_raw : i32\n"
        << "        %bb_step = arith.select %bias_has_b, %bb_stride_raw, %c0 : i32\n"
        << "        %is_tl = arith.cmpi eq, %mt, %c1 : i32\n"
        << "        %is_br = arith.cmpi eq, %mt, %c2 : i32\n"
        << "        %n_minus_m = arith.subi %N, %M : i32\n"
        << "        %k_idx = arith.index_cast %K : i32 to index\n"
        << "        %kv_idx = arith.index_cast %Kv : i32 to index\n"
        << "        %is_delta = arith.cmpi eq, %mode, %c3 : i32\n"
        << "        scf.if %is_delta {\n"
        << "          %m_id = arith.remui %gid, %M : i32\n"
        << "          %bh_id = arith.divui %gid, %M : i32\n"
        << "          %h_id = arith.remui %bh_id, %H : i32\n"
        << "          %b_id = arith.divui %bh_id, %H : i32\n"
        << "          %gob0 = arith.muli %b_id, %go_sb : i32\n"
        << "          %gob1 = arith.muli %h_id, %go_sh : i32\n"
        << "          %gob2 = arith.muli %m_id, %go_sm : i32\n"
        << "          %gob01 = arith.addi %gob0, %gob1 : i32\n"
        << "          %go_row = arith.addi %gob01, %gob2 : i32\n"
        << "          %o_sm = arith.select %dst_bshd, %hkv, %Kv : i32\n"
        << "          %o_sh = arith.select %dst_bshd, %Kv, %mkv : i32\n"
        << "          %o_sb = arith.muli %H, %mkv : i32\n"
        << "          %ob0 = arith.muli %b_id, %o_sb : i32\n"
        << "          %ob1 = arith.muli %h_id, %o_sh : i32\n"
        << "          %ob2 = arith.muli %m_id, %o_sm : i32\n"
        << "          %ob01 = arith.addi %ob0, %ob1 : i32\n"
        << "          %o_row = arith.addi %ob01, %ob2 : i32\n"
        << "          %dsum = scf.for %dv = %c0_idx to %kv_idx step %c1_idx iter_args(%da = %zero64) -> (f64) {\n"
        << "            %dv32 = arith.index_cast %dv : index to i32\n"
        << "            %goe = arith.addi %go_row, %dv32 : i32\n"
        << "            %oe = arith.addi %o_row, %dv32 : i32\n";
    emit_i16_load("%dgov", "%arg4", "%goe", "            ");
    emit_i16_load("%dov", "%arg6", "%oe", "            ");
    out << "            %dgo6 = arith.extf %dgov : f32 to f64\n"
        << "            %do6 = arith.extf %dov : f32 to f64\n"
        << "            %dp6 = arith.mulf %dgo6, %do6 : f64\n"
        << "            %nda = arith.addf %da, %dp6 : f64\n"
        << "            scf.yield %nda : f64\n"
        << "          }\n"
        << "          %d32 = arith.truncf %dsum : f64 to f32\n"
        << "          %del_bh = arith.muli %bh_id, %arg14 : i32\n"
        << "          %del_el = arith.addi %del_bh, %m_id : i32\n"
        << "          %drb = arith.bitcast %d32 : f32 to i32\n"
        << "          %drlo = arith.trunci %drb : i32 to i16\n"
        << "          %drh32 = arith.shrui %drb, %c16 : i32\n"
        << "          %drhi = arith.trunci %drh32 : i32 to i16\n"
        << "          %ddp0 = arith.shli %del_el, %c1 : i32\n"
        << "          %ddp1 = arith.addi %ddp0, %c1 : i32\n"
        << "          %ddi0 = arith.index_cast %ddp0 : i32 to index\n"
        << "          %ddi1 = arith.index_cast %ddp1 : i32 to index\n"
        << "          memref.store %drlo, %arg0[%ddi0] : " << i16b << "\n"
        << "          memref.store %drhi, %arg0[%ddi1] : " << i16b << "\n"
        << "        } else {\n"
        << "        %is_dq = arith.cmpi eq, %mode, %c0 : i32\n"
        << "        scf.if %is_dq {\n"
        << "          %m_id = arith.remui %gid, %M : i32\n"
        << "          %bh_id = arith.divui %gid, %M : i32\n"
        << "          %h_id = arith.remui %bh_id, %H : i32\n"
        << "          %b_id = arith.divui %bh_id, %H : i32\n"
        << "          %qb0 = arith.muli %b_id, %q_sb : i32\n"
        << "          %qb1 = arith.muli %h_id, %q_sh : i32\n"
        << "          %qb2 = arith.muli %m_id, %q_sm : i32\n"
        << "          %qb01 = arith.addi %qb0, %qb1 : i32\n"
        << "          %q_row = arith.addi %qb01, %qb2 : i32\n"
        << "          %gob0 = arith.muli %b_id, %go_sb : i32\n"
        << "          %gob1 = arith.muli %h_id, %go_sh : i32\n"
        << "          %gob2 = arith.muli %m_id, %go_sm : i32\n"
        << "          %gob01 = arith.addi %gob0, %gob1 : i32\n"
        << "          %go_row = arith.addi %gob01, %gob2 : i32\n"
        << "          %kb0 = arith.muli %b_id, %k_sb : i32\n"
        << "          %kb1 = arith.muli %h_id, %k_sh : i32\n"
        << "          %k_bh = arith.addi %kb0, %kb1 : i32\n"
        << "          %vb0 = arith.muli %b_id, %v_sb : i32\n"
        << "          %vb1 = arith.muli %h_id, %v_sh : i32\n"
        << "          %v_bh = arith.addi %vb0, %vb1 : i32\n"
        << "          %lse_bh = arith.muli %bh_id, %lse_sh : i32\n"
        << "          %lse_el = arith.addi %lse_bh, %m_id : i32\n";
    emit_f32_load("%lse_m32", "%arg5", "%lse_el", "          ");
    out << "          %lse_m = arith.extf %lse_m32 : f32 to f64\n"
        << "          %del_bh = arith.muli %bh_id, %arg14 : i32\n"
        << "          %del_el = arith.addi %del_bh, %m_id : i32\n";
    emit_f32_load("%del_m32", "%arg6", "%del_el", "          ");
    out << "          %del_m = arith.extf %del_m32 : f32 to f64\n"
        << "          %bb0 = arith.muli %b_id, %bb_step : i32\n"
        << "          %bh0 = arith.muli %h_id, %bh_step : i32\n"
        << "          %bm0 = arith.muli %m_id, %bm_step : i32\n"
        << "          %bbh = arith.addi %bb0, %bh0 : i32\n"
        << "          %bias_row = arith.addi %bbh, %bm0 : i32\n"
        << "          %tl_lim = arith.addi %m_id, %c1 : i32\n"
        << "          %br_s = arith.addi %tl_lim, %n_minus_m : i32\n"
        << "          %br_neg = arith.cmpi slt, %br_s, %c0 : i32\n"
        << "          %br_lim = arith.select %br_neg, %c0, %br_s : i32\n"
        << "          %c0_l = arith.select %is_br, %br_lim, %N : i32\n"
        << "          %c1_l = arith.select %is_tl, %tl_lim, %c0_l : i32\n"
        << "          %l_gt = arith.cmpi ugt, %c1_l, %N : i32\n"
        << "          %n_eff = arith.select %l_gt, %N, %c1_l : i32\n"
        << "          %n_eff_idx = arith.index_cast %n_eff : i32 to index\n"
        << "          %has_n = arith.cmpi ugt, %n_eff, %c0 : i32\n"
        << "          %dq_sm = arith.select %dst_bshd, %hk, %K : i32\n"
        << "          %dq_sh = arith.select %dst_bshd, %K, %mk : i32\n"
        << "          %dq_sb = arith.muli %H, %mk : i32\n"
        << "          %dq0 = arith.muli %b_id, %dq_sb : i32\n"
        << "          %dq1 = arith.muli %h_id, %dq_sh : i32\n"
        << "          %dq2 = arith.muli %m_id, %dq_sm : i32\n"
        << "          %dq01 = arith.addi %dq0, %dq1 : i32\n"
        << "          %dq_row = arith.addi %dq01, %dq2 : i32\n"
        << "          scf.for %d = %c0_idx to %k_idx step %c1_idx {\n"
        << "            %d32 = arith.index_cast %d : index to i32\n"
        << "            %dq_acc = scf.if %has_n -> (f64) {\n"
        << "              %dq_loop = scf.for %j = %c0_idx to %n_eff_idx step %c1_idx iter_args(%da = %zero64) -> (f64) {\n"
        << "              %j32 = arith.index_cast %j : index to i32\n"
        << "              %kj = arith.muli %j32, %k_sm : i32\n"
        << "              %k_row = arith.addi %k_bh, %kj : i32\n"
        << "              %vj = arith.muli %j32, %v_sm : i32\n"
        << "              %v_row = arith.addi %v_bh, %vj : i32\n"
        << "              %dot = scf.for %t = %c0_idx to %k_idx step %c1_idx iter_args(%ac = %zero64) -> (f64) {\n"
        << "                %t32 = arith.index_cast %t : index to i32\n"
        << "                %qe = arith.addi %q_row, %t32 : i32\n"
        << "                %ke = arith.addi %k_row, %t32 : i32\n";
    emit_i16_load("%qvt", "%arg1", "%qe", "                ");
    emit_i16_load("%kvt", "%arg2", "%ke", "                ");
    out << "                %q6 = arith.extf %qvt : f32 to f64\n"
        << "                %k6 = arith.extf %kvt : f32 to f64\n"
        << "                %p6 = arith.mulf %q6, %k6 : f64\n"
        << "                %na = arith.addf %ac, %p6 : f64\n"
        << "                scf.yield %na : f64\n"
        << "              }\n"
        << "              %sc0 = arith.mulf %dot, %scale64 : f64\n"
        << "              %sc = scf.if %has_bias -> (f64) {\n"
        << "                %be = arith.addi %bias_row, %j32 : i32\n";
    emit_i16_load("%bv", "%arg7", "%be", "                ");
    out << "                %b6 = arith.extf %bv : f32 to f64\n"
        << "                %sb = arith.addf %sc0, %b6 : f64\n"
        << "                scf.yield %sb : f64\n"
        << "              } else {\n"
        << "                scf.yield %sc0 : f64\n"
        << "              }\n"
        << "              %ok_sc = arith.cmpf ogt, %sc, %neg_huge64 : f64\n"
        << "              %nda = scf.if %ok_sc -> (f64) {\n"
        << "                %ds_exp = arith.subf %sc, %lse_m : f64\n"
        << "                %ds32 = arith.truncf %ds_exp : f64 to f32\n"
        << "                %p32 = math.exp %ds32 : f32\n"
        << "                %prob = arith.extf %p32 : f32 to f64\n"
        << "                %dp = scf.for %dv = %c0_idx to %kv_idx step %c1_idx iter_args(%pa = %zero64) -> (f64) {\n"
        << "                  %dv32 = arith.index_cast %dv : index to i32\n"
        << "                  %goe = arith.addi %go_row, %dv32 : i32\n"
        << "                  %ve = arith.addi %v_row, %dv32 : i32\n";
    emit_i16_load("%gov", "%arg4", "%goe", "                  ");
    emit_i16_load("%vv", "%arg3", "%ve", "                  ");
    out << "                  %go6 = arith.extf %gov : f32 to f64\n"
        << "                  %v6 = arith.extf %vv : f32 to f64\n"
        << "                  %gp = arith.mulf %go6, %v6 : f64\n"
        << "                  %npa = arith.addf %pa, %gp : f64\n"
        << "                  scf.yield %npa : f64\n"
        << "                }\n"
        << "                %dp_d = arith.subf %dp, %del_m : f64\n"
        << "                %ds = arith.mulf %prob, %dp_d : f64\n"
        << "                %kd_el = arith.addi %k_row, %d32 : i32\n";
    emit_i16_load("%kvd", "%arg2", "%kd_el", "                ");
    out << "                %kd6 = arith.extf %kvd : f32 to f64\n"
        << "                %term = arith.mulf %ds, %kd6 : f64\n"
        << "                %sum = arith.addf %da, %term : f64\n"
        << "                scf.yield %sum : f64\n"
        << "              } else {\n"
        << "                scf.yield %da : f64\n"
        << "              }\n"
        << "              scf.yield %nda : f64\n"
        << "              }\n"
        << "              scf.yield %dq_loop : f64\n"
        << "            } else {\n"
        << "              scf.yield %zero64 : f64\n"
        << "            }\n"
        << "            %dq_sc = arith.mulf %dq_acc, %scale64 : f64\n"
        << "            %dq32 = arith.truncf %dq_sc : f64 to f32\n"
        << "            %dq_el = arith.addi %dq_row, %d32 : i32\n";
    emit_i16_store("%dq32", "%dq_el", "%stq", "            ");
    out << "          }\n"
        << "        } else {\n"
        << "          %n_id = arith.remui %gid, %N : i32\n"
        << "          %bh_id = arith.divui %gid, %N : i32\n"
        << "          %h_id = arith.remui %bh_id, %H : i32\n"
        << "          %b_id = arith.divui %bh_id, %H : i32\n"
        << "          %kb0 = arith.muli %b_id, %k_sb : i32\n"
        << "          %kb1 = arith.muli %h_id, %k_sh : i32\n"
        << "          %kb2 = arith.muli %n_id, %k_sm : i32\n"
        << "          %kb01 = arith.addi %kb0, %kb1 : i32\n"
        << "          %k_row = arith.addi %kb01, %kb2 : i32\n"
        << "          %vb0 = arith.muli %b_id, %v_sb : i32\n"
        << "          %vb1 = arith.muli %h_id, %v_sh : i32\n"
        << "          %vb2 = arith.muli %n_id, %v_sm : i32\n"
        << "          %vb01 = arith.addi %vb0, %vb1 : i32\n"
        << "          %v_row = arith.addi %vb01, %vb2 : i32\n"
        << "          %qb0 = arith.muli %b_id, %q_sb : i32\n"
        << "          %qb1 = arith.muli %h_id, %q_sh : i32\n"
        << "          %q_bh = arith.addi %qb0, %qb1 : i32\n"
        << "          %gob0 = arith.muli %b_id, %go_sb : i32\n"
        << "          %gob1 = arith.muli %h_id, %go_sh : i32\n"
        << "          %go_bh = arith.addi %gob0, %gob1 : i32\n"
        << "          %lse_bh = arith.muli %bh_id, %lse_sh : i32\n"
        << "          %del_bh = arith.muli %bh_id, %arg14 : i32\n"
        << "          %bb0 = arith.muli %b_id, %bb_step : i32\n"
        << "          %bh0 = arith.muli %h_id, %bh_step : i32\n"
        << "          %bias_bh = arith.addi %bb0, %bh0 : i32\n"
        << "          %br_start_s = arith.subi %n_id, %n_minus_m : i32\n"
        << "          %br_sneg = arith.cmpi slt, %br_start_s, %c0 : i32\n"
        << "          %br_start = arith.select %br_sneg, %c0, %br_start_s : i32\n"
        << "          %m_st0 = arith.select %is_br, %br_start, %c0 : i32\n"
        << "          %m_st1 = arith.select %is_tl, %n_id, %m_st0 : i32\n"
        << "          %ms_gt = arith.cmpi ugt, %m_st1, %M : i32\n"
        << "          %m_start = arith.select %ms_gt, %M, %m_st1 : i32\n"
        << "          %m_start_idx = arith.index_cast %m_start : i32 to index\n"
        << "          %m_idx = arith.index_cast %M : i32 to index\n"
        << "          %has_m = arith.cmpi ult, %m_start, %M : i32\n"
        << "          %is_dk = arith.cmpi eq, %mode, %c1 : i32\n"
        << "          scf.if %is_dk {\n"
        << "            %dk_sm = arith.select %dst_bshd, %hk, %K : i32\n"
        << "            %dk_sh = arith.select %dst_bshd, %K, %nk : i32\n"
        << "            %dk_sb = arith.muli %H, %nk : i32\n"
        << "            %dk0 = arith.muli %b_id, %dk_sb : i32\n"
        << "            %dk1 = arith.muli %h_id, %dk_sh : i32\n"
        << "            %dk2 = arith.muli %n_id, %dk_sm : i32\n"
        << "            %dk01 = arith.addi %dk0, %dk1 : i32\n"
        << "            %dk_row = arith.addi %dk01, %dk2 : i32\n"
        << "            scf.for %d = %c0_idx to %k_idx step %c1_idx {\n"
        << "              %d32 = arith.index_cast %d : index to i32\n"
        << "              %dk_acc = scf.if %has_m -> (f64) {\n"
        << "                %dk_loop = scf.for %mi = %m_start_idx to %m_idx step %c1_idx iter_args(%da = %zero64) -> (f64) {\n"
        << "                %m32 = arith.index_cast %mi : index to i32\n"
        << "                %qm = arith.muli %m32, %q_sm : i32\n"
        << "                %q_row = arith.addi %q_bh, %qm : i32\n"
        << "                %gom = arith.muli %m32, %go_sm : i32\n"
        << "                %go_row = arith.addi %go_bh, %gom : i32\n"
        << "                %dot = scf.for %t = %c0_idx to %k_idx step %c1_idx iter_args(%ac = %zero64) -> (f64) {\n"
        << "                  %t32 = arith.index_cast %t : index to i32\n"
        << "                  %qe = arith.addi %q_row, %t32 : i32\n"
        << "                  %ke = arith.addi %k_row, %t32 : i32\n";
    emit_i16_load("%qvt", "%arg1", "%qe", "                  ");
    emit_i16_load("%kvt", "%arg2", "%ke", "                  ");
    out << "                  %q6 = arith.extf %qvt : f32 to f64\n"
        << "                  %k6 = arith.extf %kvt : f32 to f64\n"
        << "                  %p6 = arith.mulf %q6, %k6 : f64\n"
        << "                  %na = arith.addf %ac, %p6 : f64\n"
        << "                  scf.yield %na : f64\n"
        << "                }\n"
        << "                %sc0 = arith.mulf %dot, %scale64 : f64\n"
        << "                %sc = scf.if %has_bias -> (f64) {\n"
        << "                  %bm = arith.muli %m32, %bm_step : i32\n"
        << "                  %br = arith.addi %bias_bh, %bm : i32\n"
        << "                  %be = arith.addi %br, %n_id : i32\n";
    emit_i16_load("%bv", "%arg7", "%be", "                  ");
    out << "                  %b6 = arith.extf %bv : f32 to f64\n"
        << "                  %sb = arith.addf %sc0, %b6 : f64\n"
        << "                  scf.yield %sb : f64\n"
        << "                } else {\n"
        << "                  scf.yield %sc0 : f64\n"
        << "                }\n"
        << "                %ok_sc = arith.cmpf ogt, %sc, %neg_huge64 : f64\n"
        << "                %nda = scf.if %ok_sc -> (f64) {\n"
        << "                  %lse_el = arith.addi %lse_bh, %m32 : i32\n";
    emit_f32_load("%lse_m32", "%arg5", "%lse_el", "                  ");
    out << "                  %lse_m = arith.extf %lse_m32 : f32 to f64\n"
        << "                  %del_el = arith.addi %del_bh, %m32 : i32\n";
    emit_f32_load("%del_m32", "%arg6", "%del_el", "                  ");
    out << "                  %del_m = arith.extf %del_m32 : f32 to f64\n"
        << "                  %ds_exp = arith.subf %sc, %lse_m : f64\n"
        << "                  %ds32 = arith.truncf %ds_exp : f64 to f32\n"
        << "                  %p32 = math.exp %ds32 : f32\n"
        << "                  %prob = arith.extf %p32 : f32 to f64\n"
        << "                  %dp = scf.for %dv = %c0_idx to %kv_idx step %c1_idx iter_args(%pa = %zero64) -> (f64) {\n"
        << "                    %dv32 = arith.index_cast %dv : index to i32\n"
        << "                    %goe = arith.addi %go_row, %dv32 : i32\n"
        << "                    %ve = arith.addi %v_row, %dv32 : i32\n";
    emit_i16_load("%gov", "%arg4", "%goe", "                    ");
    emit_i16_load("%vv", "%arg3", "%ve", "                    ");
    out << "                    %go6 = arith.extf %gov : f32 to f64\n"
        << "                    %v6 = arith.extf %vv : f32 to f64\n"
        << "                    %gp = arith.mulf %go6, %v6 : f64\n"
        << "                    %npa = arith.addf %pa, %gp : f64\n"
        << "                    scf.yield %npa : f64\n"
        << "                  }\n"
        << "                  %dp_d = arith.subf %dp, %del_m : f64\n"
        << "                  %ds = arith.mulf %prob, %dp_d : f64\n"
        << "                  %qd_el = arith.addi %q_row, %d32 : i32\n";
    emit_i16_load("%qvd", "%arg1", "%qd_el", "                  ");
    out << "                  %qd6 = arith.extf %qvd : f32 to f64\n"
        << "                  %term = arith.mulf %ds, %qd6 : f64\n"
        << "                  %sum = arith.addf %da, %term : f64\n"
        << "                  scf.yield %sum : f64\n"
        << "                } else {\n"
        << "                  scf.yield %da : f64\n"
        << "                }\n"
        << "                scf.yield %nda : f64\n"
        << "                }\n"
        << "                scf.yield %dk_loop : f64\n"
        << "              } else {\n"
        << "                scf.yield %zero64 : f64\n"
        << "              }\n"
        << "              %dk_sc = arith.mulf %dk_acc, %scale64 : f64\n"
        << "              %dk32 = arith.truncf %dk_sc : f64 to f32\n"
        << "              %dk_el = arith.addi %dk_row, %d32 : i32\n";
    emit_i16_store("%dk32", "%dk_el", "%stk", "              ");
    out << "            }\n"
        << "          } else {\n"
        << "            %dv_sm = arith.select %dst_bshd, %hkv, %Kv : i32\n"
        << "            %dv_sh = arith.select %dst_bshd, %Kv, %nkv : i32\n"
        << "            %dv_sb = arith.muli %H, %nkv : i32\n"
        << "            %dv0 = arith.muli %b_id, %dv_sb : i32\n"
        << "            %dv1 = arith.muli %h_id, %dv_sh : i32\n"
        << "            %dv2 = arith.muli %n_id, %dv_sm : i32\n"
        << "            %dv01 = arith.addi %dv0, %dv1 : i32\n"
        << "            %dv_row = arith.addi %dv01, %dv2 : i32\n"
        << "            scf.for %dv = %c0_idx to %kv_idx step %c1_idx {\n"
        << "              %dv32 = arith.index_cast %dv : index to i32\n"
        << "              %dv_acc = scf.if %has_m -> (f64) {\n"
        << "                %dv_loop = scf.for %mi = %m_start_idx to %m_idx step %c1_idx iter_args(%da = %zero64) -> (f64) {\n"
        << "                %m32 = arith.index_cast %mi : index to i32\n"
        << "                %qm = arith.muli %m32, %q_sm : i32\n"
        << "                %q_row = arith.addi %q_bh, %qm : i32\n"
        << "                %gom = arith.muli %m32, %go_sm : i32\n"
        << "                %go_row = arith.addi %go_bh, %gom : i32\n"
        << "                %dot = scf.for %t = %c0_idx to %k_idx step %c1_idx iter_args(%ac = %zero64) -> (f64) {\n"
        << "                  %t32 = arith.index_cast %t : index to i32\n"
        << "                  %qe = arith.addi %q_row, %t32 : i32\n"
        << "                  %ke = arith.addi %k_row, %t32 : i32\n";
    emit_i16_load("%qvt", "%arg1", "%qe", "                  ");
    emit_i16_load("%kvt", "%arg2", "%ke", "                  ");
    out << "                  %q6 = arith.extf %qvt : f32 to f64\n"
        << "                  %k6 = arith.extf %kvt : f32 to f64\n"
        << "                  %p6 = arith.mulf %q6, %k6 : f64\n"
        << "                  %na = arith.addf %ac, %p6 : f64\n"
        << "                  scf.yield %na : f64\n"
        << "                }\n"
        << "                %sc0 = arith.mulf %dot, %scale64 : f64\n"
        << "                %sc = scf.if %has_bias -> (f64) {\n"
        << "                  %bm = arith.muli %m32, %bm_step : i32\n"
        << "                  %br = arith.addi %bias_bh, %bm : i32\n"
        << "                  %be = arith.addi %br, %n_id : i32\n";
    emit_i16_load("%bv", "%arg7", "%be", "                  ");
    out << "                  %b6 = arith.extf %bv : f32 to f64\n"
        << "                  %sb = arith.addf %sc0, %b6 : f64\n"
        << "                  scf.yield %sb : f64\n"
        << "                } else {\n"
        << "                  scf.yield %sc0 : f64\n"
        << "                }\n"
        << "                %ok_sc = arith.cmpf ogt, %sc, %neg_huge64 : f64\n"
        << "                %nda = scf.if %ok_sc -> (f64) {\n"
        << "                  %lse_el = arith.addi %lse_bh, %m32 : i32\n";
    emit_f32_load("%lse_m32", "%arg5", "%lse_el", "                  ");
    out << "                  %lse_m = arith.extf %lse_m32 : f32 to f64\n"
        << "                  %ds_exp = arith.subf %sc, %lse_m : f64\n"
        << "                  %ds32 = arith.truncf %ds_exp : f64 to f32\n"
        << "                  %p32 = math.exp %ds32 : f32\n"
        << "                  %prob = arith.extf %p32 : f32 to f64\n"
        << "                  %goe = arith.addi %go_row, %dv32 : i32\n";
    emit_i16_load("%gov", "%arg4", "%goe", "                  ");
    out << "                  %go6 = arith.extf %gov : f32 to f64\n"
        << "                  %term = arith.mulf %prob, %go6 : f64\n"
        << "                  %sum = arith.addf %da, %term : f64\n"
        << "                  scf.yield %sum : f64\n"
        << "                } else {\n"
        << "                  scf.yield %da : f64\n"
        << "                }\n"
        << "                scf.yield %nda : f64\n"
        << "                }\n"
        << "                scf.yield %dv_loop : f64\n"
        << "              } else {\n"
        << "                scf.yield %zero64 : f64\n"
        << "              }\n"
        << "              %dv32_o = arith.truncf %dv_acc : f64 to f32\n"
        << "              %dv_el = arith.addi %dv_row, %dv32 : i32\n";
    emit_i16_store("%dv32_o", "%dv_el", "%stv", "              ");
    out << "            }\n"
        << "          }\n"
        << "        }\n"
        << "        }\n"
        << "      }\n"
        << "      gpu.return\n"
        << "    }\n"
        << "  }\n"
        << "}\n";
    return out.str();
  }

  // General row-wise Softmax / LogSoftmax (FP32 / FP16 / BF16):
  // 0=dst, 1=src, 2=row_count | (is_log << 31), 3=col_count, 4=total
  out << "      %c0_i32 = arith.constant 0 : i32\n"
      << "      %c31_i32 = arith.constant 31 : i32\n"
      << "      %mask_rows = arith.constant 2147483647 : i32\n"
      << "      %rows_clean = arith.andi %arg2, %mask_rows : i32\n"
      << "      %log_bit = arith.shrui %arg2, %c31_i32 : i32\n"
      << "      %is_log = arith.cmpi ne, %log_bit, %c0_i32 : i32\n"
      << "      %in_bounds = arith.cmpi ult, %gid, %rows_clean : i32\n"
      << "      scf.if %in_bounds {\n"
      << "        %c0_idx = arith.constant 0 : index\n"
      << "        %c1_idx = arith.constant 1 : index\n"
      << "        %zero64 = arith.constant 0.000000e+00 : f64\n"
      << "        %cols_idx = arith.index_cast %arg3 : i32 to index\n"
      << "        %row_base = arith.muli %gid, %arg3 : i32\n"
      << "        %base_idx = arith.index_cast %row_base : i32 to index\n";
  emit_load_f32("%first", "%arg1", "%base_idx", "        ");
  out << "        %rmax = scf.for %j = %c1_idx to %cols_idx step %c1_idx iter_args(%mx = %first) -> (f32) {\n"
      << "          %j32 = arith.index_cast %j : index to i32\n"
      << "          %off32 = arith.addi %row_base, %j32 : i32\n"
      << "          %off = arith.index_cast %off32 : i32 to index\n";
  emit_load_f32("%xv", "%arg1", "%off", "          ");
  out << "          %gt = arith.cmpf ogt, %xv, %mx : f32\n"
      << "          %nmx = arith.select %gt, %xv, %mx : f32\n"
      << "          scf.yield %nmx : f32\n"
      << "        }\n"
      << "        %esum = scf.for %j = %c0_idx to %cols_idx step %c1_idx iter_args(%s = %zero64) -> (f64) {\n"
      << "          %j32 = arith.index_cast %j : index to i32\n"
      << "          %off32 = arith.addi %row_base, %j32 : i32\n"
      << "          %off = arith.index_cast %off32 : i32 to index\n";
  emit_load_f32("%xv", "%arg1", "%off", "          ");
  out << "          %shifted = arith.subf %xv, %rmax : f32\n"
      << "          %ev = math.exp %shifted : f32\n"
      << "          %ev64 = arith.extf %ev : f32 to f64\n"
      << "          %sn = arith.addf %s, %ev64 : f64\n"
      << "          scf.yield %sn : f64\n"
      << "        }\n"
      << "        %esum32 = arith.truncf %esum : f64 to f32\n"
      << "        %log_esum32 = math.log %esum32 : f32\n"
      << "        %log_esum64 = arith.extf %log_esum32 : f32 to f64\n"
      << "        scf.for %j = %c0_idx to %cols_idx step %c1_idx {\n"
      << "          %j32 = arith.index_cast %j : index to i32\n"
      << "          %off32 = arith.addi %row_base, %j32 : i32\n"
      << "          %off = arith.index_cast %off32 : i32 to index\n";
  emit_load_f32("%xv", "%arg1", "%off", "          ");
  out << "          %shifted = arith.subf %xv, %rmax : f32\n"
      << "          %out32 = scf.if %is_log -> (f32) {\n"
      << "            %sh64 = arith.extf %shifted : f32 to f64\n"
      << "            %lp64 = arith.subf %sh64, %log_esum64 : f64\n"
      << "            %lp32 = arith.truncf %lp64 : f64 to f32\n"
      << "            scf.yield %lp32 : f32\n"
      << "          } else {\n"
      << "            %ev = math.exp %shifted : f32\n"
      << "            %ev64 = arith.extf %ev : f32 to f64\n"
      << "            %prob64 = arith.divf %ev64, %esum : f64\n"
      << "            %prob32 = arith.truncf %prob64 : f64 to f32\n"
      << "            scf.yield %prob32 : f32\n"
      << "          }\n";
  emit_store_f32("%out32", "%arg0", "%off", "          ");
  out << "        }\n"
      << "      }\n"
      << "      gpu.return\n"
      << "    }\n"
      << "  }\n"
      << "}\n";
  return out.str();
}

std::string build_general_gemm_f16_coopmat_spirv_mlir(const compiler::Kernel& kernel,
                                                      bool with_bias) {
  // 64x128x32 Zero-Branch 2-Stage Ping-Pong 128-bit uvec4 Wave32 VK_KHR_cooperative_matrix GEMM:
  //   C[row, col] = alpha * (op(A) * op(B))[row, col] + (beta != 0 ? beta * C : 0) (+ bias[row])
  // Column-major cuBLAS layout (C[r,c]=arg0[r+c*ldc], A: ta=0 r+k*lda / ta=1 k+r*lda,
  // B: tb=0 k+c*ldb / tb=1 c+k*ldb, bias: arg3[r]).
  // 128 threads = 4 Wave32 subgroups (2x2), each owning 2x4 = 8 16x16 FP32 CoopMat accumulators
  // (32x64 output/subgroup, 64x128 output/WG, 64 hardware WMMAs = 262,144 FLOPs per K=32 step).
  // Conflict-free contiguous-K LDS layout (27.0 KiB total <= 32 KiB -> 2 full WGs/CU on RDNA3):
  //   shA[2 * 64 * 18 i32]  =  9.0 KiB (ALWAYS RowMajor along K, stride=18 i32 = 36 f16, 0 bank conflicts)
  //   shB[2 * 128 * 18 i32] = 18.0 KiB (ALWAYS ColMajor along K, stride=18 i32 = 36 f16, 0 bank conflicts;
  //                                     reused as 4x4x288 i32 = 18.0 KiB conflict-free epilogue staging)
  // Global 128-bit uvec4 loads transpose in-register via 2-op Wave32 GroupNonUniformShuffleXor when
  // ta==0 or tb==1, so ALL CooperativeMatrixLoad instructions use contiguous conflict-free ds_load_b64
  // (0 ds_load_u16!) and ALL 4 (ta,tb) fast paths run peeled zero-branch K-loops with 100% VMEM-behind-WMMA
  // overlap and 1 barrier per K=32 step.
  // Fast interior epilogue (!with_bias && full_m && full_n && !has_beta && ldc%8==0) uses direct
  // CoopMat FMul + FConvert(f32->f16) + CooperativeMatrixStore <ColumnMajor> (0 LDS, 0 barriers!).
  // Fallback / biased epilogue batches 4 tiles/subgroup in shB (stride=18 i32, 0 bank conflicts, 3 sg barriers).
  const std::size_t b = with_bias ? 4U : 3U;
  const std::size_t total_args = b + 11U;
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const cmA = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixA>";
  const char* const cmB = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixB>";
  const char* const cmC = "!spirv.coopmatrix<16x16xf32, Subgroup, MatrixAcc>";
  const char* const cmH = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixAcc>";
  const char* const sbF16 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>";
  const char* const sbV4 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
  const char* const wgA = "!spirv.ptr<!spirv.array<2304 x i32>, Workgroup>";
  const char* const wgB = "!spirv.ptr<!spirv.array<4608 x i32>, Workgroup>";
  const char* const pWgI32 = "!spirv.ptr<i32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope, CooperativeMatrixKHR], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model, SPV_KHR_cooperative_matrix]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shA : " << wgA << "\n"
      << "  spirv.GlobalVariable @shB : " << wgB << "\n";
  if (with_bias) {
    out << "  spirv.GlobalVariable @arg0_v4 bind(0, 0) : " << sbV4 << "\n";
  }
  out << "  spirv.GlobalVariable @arg1_v4 bind(0, 1) : " << sbV4 << "\n"
      << "  spirv.GlobalVariable @arg2_v4 bind(0, 2) : " << sbV4 << "\n";
  for (std::size_t i = 0U; i < b; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbF16 << "\n";
  }
  for (std::size_t i = b; i < total_args; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 4; ++c) {
      out << "    %v_c" << r << c << " = spirv.Variable : !spirv.ptr<" << cmC << ", Function>\n";
    }
  }
  out << "    %v_kt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kp = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_stage = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ga0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ga1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_gb0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_gb1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_gb2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_gb3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_epk = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_tmp16 = spirv.Variable : !spirv.ptr<f16, Function>\n"
      << "    %v_tmp32 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c18 = spirv.Constant 18 : i32\n"
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c36 = spirv.Constant 36 : i32\n"
      << "    %c54 = spirv.Constant 54 : i32\n"
      << "    %c63 = spirv.Constant 63 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c96 = spirv.Constant 96 : i32\n"
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c288 = spirv.Constant 288 : i32\n"
      << "    %c576 = spirv.Constant 576 : i32\n"
      << "    %c864 = spirv.Constant 864 : i32\n"
      << "    %c1152 = spirv.Constant 1152 : i32\n"
      << "    %c2304 = spirv.Constant 2304 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_f32_one = spirv.Constant 1065353216 : i32\n"
      << "    %c_hi16 = spirv.ShiftLeftLogical %c_ffff, %c16 : i32, i32\n"
      << "    %z_h = spirv.Constant 0.000000e+00 : f16\n"
      << "    %z_v4 = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %z_cm = spirv.Constant dense<0.000000e+00> : " << cmC << "\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 4; ++c) {
      out << "    spirv.Store \"Function\" %v_c" << r << c << ", %z_cm : " << cmC << "\n";
    }
  }
  out << "    spirv.Store \"Function\" %v_kt, %c0 : i32\n"
      << "    spirv.Store \"Function\" %v_stage, %c0 : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %bid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %shA_base = spirv.mlir.addressof @shA : " << wgA << "\n"
      << "    %shB_base = spirv.mlir.addressof @shB : " << wgB << "\n"
      << "    %pC_buf = spirv.mlir.addressof @arg0 : " << sbF16 << "\n"
      << "    %pA_buf = spirv.mlir.addressof @arg1 : " << sbF16 << "\n"
      << "    %pB_buf = spirv.mlir.addressof @arg2 : " << sbF16 << "\n";
  if (with_bias) {
    out << "    %pC_v4 = spirv.mlir.addressof @arg0_v4 : " << sbV4 << "\n";
  }
  out << "    %pA_v4 = spirv.mlir.addressof @arg1_v4 : " << sbV4 << "\n"
      << "    %pB_v4 = spirv.mlir.addressof @arg2_v4 : " << sbV4 << "\n";
  if (with_bias) {
    out << "    %pBias_buf = spirv.mlir.addressof @arg3 : " << sbF16 << "\n";
  }
  auto emit_load_scalar = [&](const char* name, std::size_t arg_idx) {
    out << "    %saddr_" << name << " = spirv.mlir.addressof @arg" << arg_idx << " : " << sbI32 << "\n"
        << "    %sptr_" << name << " = spirv.AccessChain %saddr_" << name << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << name << " = spirv.Load \"StorageBuffer\" %sptr_" << name << " : i32\n";
  };
  emit_load_scalar("ta_u", b + 1U);
  emit_load_scalar("tb_u", b + 2U);
  emit_load_scalar("M", b + 3U);
  emit_load_scalar("N", b + 4U);
  emit_load_scalar("K", b + 5U);
  emit_load_scalar("lda", b + 6U);
  emit_load_scalar("ldb", b + 7U);
  emit_load_scalar("ldc", b + 8U);
  emit_load_scalar("alpha_u", b + 9U);
  emit_load_scalar("beta_u", b + 10U);
  out << "    %ta = spirv.INotEqual %ta_u, %c0 : i32\n"
      << "    %tb = spirv.INotEqual %tb_u, %c0 : i32\n"
      << "    %alpha = spirv.Bitcast %alpha_u : i32 to f32\n";
  if (with_bias) {
    out << "    %alpha_v4 = spirv.CompositeConstruct %alpha, %alpha, %alpha, %alpha : (f32, f32, f32, f32) -> vector<4xf32>\n";
  }
  out << "    %has_beta = spirv.INotEqual %beta_u, %c0 : i32\n"
      << "    %beta = spirv.Bitcast %beta_u : i32 to f32\n"
      << "    %m_p63 = spirv.IAdd %M, %c63 : i32\n"
      << "    %m_tiles = spirv.ShiftRightLogical %m_p63, %c6 : i32, i32\n"
      << "    %n_p127 = spirv.IAdd %N, %c127 : i32\n"
      << "    %n_tiles = spirv.ShiftRightLogical %n_p127, %c7 : i32, i32\n"
      // 4-column L2 swizzle (1-to-1 bijection over [0, m_tiles * n_tiles)):
      << "    %wgs_band = spirv.IMul %m_tiles, %c4 : i32\n"
      << "    %band = spirv.UDiv %bid, %wgs_band : i32\n"
      << "    %band_base = spirv.IMul %band, %wgs_band : i32\n"
      << "    %band_rem = spirv.ISub %bid, %band_base : i32\n"
      << "    %band_c0 = spirv.IMul %band, %c4 : i32\n"
      << "    %cols_left = spirv.ISub %n_tiles, %band_c0 : i32\n"
      << "    %cols_lt4 = spirv.ULessThan %cols_left, %c4 : i32\n"
      << "    %cols_band = spirv.Select %cols_lt4, %cols_left, %c4 : i1, i32\n"
      << "    %in_col = spirv.UMod %band_rem, %cols_band : i32\n"
      << "    %tile_m = spirv.UDiv %band_rem, %cols_band : i32\n"
      << "    %tile_n = spirv.IAdd %band_c0, %in_col : i32\n"
      << "    %row0 = spirv.ShiftLeftLogical %tile_m, %c6 : i32, i32\n"
      << "    %col0 = spirv.ShiftLeftLogical %tile_n, %c7 : i32, i32\n"
      << "    %row0_v = spirv.ShiftRightLogical %row0, %c3 : i32, i32\n"
      << "    %col0_v = spirv.ShiftRightLogical %col0, %c3 : i32, i32\n"
      << "    %lda_v = spirv.ShiftRightLogical %lda, %c3 : i32, i32\n"
      << "    %ldb_v = spirv.ShiftRightLogical %ldb, %c3 : i32, i32\n";
  if (with_bias) {
    out << "    %ldc_v = spirv.ShiftRightLogical %ldc, %c3 : i32, i32\n";
  }
  out << "    %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %w_hi = spirv.ShiftRightLogical %warp, %c1 : i32, i32\n"
      << "    %w_lo = spirv.BitwiseAnd %warp, %c1 : i32\n"
      << "    %sg_r = spirv.ShiftLeftLogical %w_hi, %c5 : i32, i32\n"
      << "    %sg_c = spirv.ShiftLeftLogical %w_lo, %c6 : i32, i32\n"
      << "    %sgr_18 = spirv.IMul %sg_r, %c18 : i32\n"
      << "    %sgr1_18 = spirv.IAdd %sgr_18, %c288 : i32\n"
      << "    %sgc_18 = spirv.IMul %sg_c, %c18 : i32\n"
      << "    %sgc1_18 = spirv.IAdd %sgc_18, %c288 : i32\n"
      << "    %sgc2_18 = spirv.IAdd %sgc_18, %c576 : i32\n"
      << "    %sgc3_18 = spirv.IAdd %sgc_18, %c864 : i32\n"
      << "    %row0_p64 = spirv.IAdd %row0, %c64 : i32\n"
      << "    %full_m = spirv.ULessThanEqual %row0_p64, %M : i32\n"
      << "    %col0_p128 = spirv.IAdd %col0, %c128 : i32\n"
      << "    %full_n = spirv.ULessThanEqual %col0_p128, %N : i32\n"
      << "    %k_ge32 = spirv.UGreaterThanEqual %K, %c32 : i32\n"
      << "    %k_m31 = spirv.BitwiseAnd %K, %c31 : i32\n"
      << "    %k_a32 = spirv.IEqual %k_m31, %c0 : i32\n"
      << "    %lda_m7 = spirv.BitwiseAnd %lda, %c7 : i32\n"
      << "    %lda_a8 = spirv.IEqual %lda_m7, %c0 : i32\n"
      << "    %ldb_m7 = spirv.BitwiseAnd %ldb, %c7 : i32\n"
      << "    %ldb_a8 = spirv.IEqual %ldb_m7, %c0 : i32\n"
      << "    %int0 = spirv.LogicalAnd %full_m, %full_n : i1\n"
      << "    %int1 = spirv.LogicalAnd %k_ge32, %k_a32 : i1\n"
      << "    %int2 = spirv.LogicalAnd %lda_a8, %ldb_a8 : i1\n"
      << "    %int01 = spirv.LogicalAnd %int0, %int1 : i1\n"
      << "    %interior = spirv.LogicalAnd %int01, %int2 : i1\n";

  // Zero-branch, zero-bank-conflict, zero-ds_load_u16 16-WMMA compute helper!
  auto emit_wmma_direct = [&](const std::string& pfx, const std::string& a_base,
                              const std::string& b_base) {
    out << "          %lc00_" << pfx << " = spirv.Load \"Function\" %v_c00 : " << cmC << "\n"
        << "          %lc01_" << pfx << " = spirv.Load \"Function\" %v_c01 : " << cmC << "\n"
        << "          %lc02_" << pfx << " = spirv.Load \"Function\" %v_c02 : " << cmC << "\n"
        << "          %lc03_" << pfx << " = spirv.Load \"Function\" %v_c03 : " << cmC << "\n"
        << "          %lc10_" << pfx << " = spirv.Load \"Function\" %v_c10 : " << cmC << "\n"
        << "          %lc11_" << pfx << " = spirv.Load \"Function\" %v_c11 : " << cmC << "\n"
        << "          %lc12_" << pfx << " = spirv.Load \"Function\" %v_c12 : " << cmC << "\n"
        << "          %lc13_" << pfx << " = spirv.Load \"Function\" %v_c13 : " << cmC << "\n"
        << "          %wa0_" << pfx << " = spirv.IAdd " << a_base << ", %sgr_18 : i32\n"
        << "          %wa1_" << pfx << " = spirv.IAdd " << a_base << ", %sgr1_18 : i32\n"
        << "          %wb0_" << pfx << " = spirv.IAdd " << b_base << ", %sgc_18 : i32\n"
        << "          %wb1_" << pfx << " = spirv.IAdd " << b_base << ", %sgc1_18 : i32\n"
        << "          %wb2_" << pfx << " = spirv.IAdd " << b_base << ", %sgc2_18 : i32\n"
        << "          %wb3_" << pfx << " = spirv.IAdd " << b_base << ", %sgc3_18 : i32\n";
    for (int ks = 0; ks < 2; ++ks) {
      const std::string t = pfx + "_k" + std::to_string(ks);
      auto prev = [&](int r, int c) {
        if (ks == 0) {
          return std::string("%lc") + std::to_string(r) + std::to_string(c) + "_" + pfx;
        }
        return std::string("%m") + pfx + "_k0_" + std::to_string(r) + std::to_string(c);
      };
      if (ks == 0) {
        out << "          %pa0_" << t << " = spirv.AccessChain %shA_base[%wa0_" << pfx << "] : " << wgA << ", i32 -> " << pWgI32 << "\n"
            << "          %pa1_" << t << " = spirv.AccessChain %shA_base[%wa1_" << pfx << "] : " << wgA << ", i32 -> " << pWgI32 << "\n"
            << "          %pb0_" << t << " = spirv.AccessChain %shB_base[%wb0_" << pfx << "] : " << wgB << ", i32 -> " << pWgI32 << "\n"
            << "          %pb1_" << t << " = spirv.AccessChain %shB_base[%wb1_" << pfx << "] : " << wgB << ", i32 -> " << pWgI32 << "\n"
            << "          %pb2_" << t << " = spirv.AccessChain %shB_base[%wb2_" << pfx << "] : " << wgB << ", i32 -> " << pWgI32 << "\n"
            << "          %pb3_" << t << " = spirv.AccessChain %shB_base[%wb3_" << pfx << "] : " << wgB << ", i32 -> " << pWgI32 << "\n";
      } else {
        out << "          %ka0_" << t << " = spirv.IAdd %wa0_" << pfx << ", %c8 : i32\n"
            << "          %ka1_" << t << " = spirv.IAdd %wa1_" << pfx << ", %c8 : i32\n"
            << "          %kb0_" << t << " = spirv.IAdd %wb0_" << pfx << ", %c8 : i32\n"
            << "          %kb1_" << t << " = spirv.IAdd %wb1_" << pfx << ", %c8 : i32\n"
            << "          %kb2_" << t << " = spirv.IAdd %wb2_" << pfx << ", %c8 : i32\n"
            << "          %kb3_" << t << " = spirv.IAdd %wb3_" << pfx << ", %c8 : i32\n"
            << "          %pa0_" << t << " = spirv.AccessChain %shA_base[%ka0_" << t << "] : " << wgA << ", i32 -> " << pWgI32 << "\n"
            << "          %pa1_" << t << " = spirv.AccessChain %shA_base[%ka1_" << t << "] : " << wgA << ", i32 -> " << pWgI32 << "\n"
            << "          %pb0_" << t << " = spirv.AccessChain %shB_base[%kb0_" << t << "] : " << wgB << ", i32 -> " << pWgI32 << "\n"
            << "          %pb1_" << t << " = spirv.AccessChain %shB_base[%kb1_" << t << "] : " << wgB << ", i32 -> " << pWgI32 << "\n"
            << "          %pb2_" << t << " = spirv.AccessChain %shB_base[%kb2_" << t << "] : " << wgB << ", i32 -> " << pWgI32 << "\n"
            << "          %pb3_" << t << " = spirv.AccessChain %shB_base[%kb3_" << t << "] : " << wgB << ", i32 -> " << pWgI32 << "\n";
      }
      out << "          %a0_" << t << " = spirv.KHR.CooperativeMatrixLoad %pa0_" << t << ", %c18, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n"
          << "          %a1_" << t << " = spirv.KHR.CooperativeMatrixLoad %pa1_" << t << ", %c18, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n"
          << "          %b0_" << t << " = spirv.KHR.CooperativeMatrixLoad %pb0_" << t << ", %c18, <ColumnMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
          << "          %b1_" << t << " = spirv.KHR.CooperativeMatrixLoad %pb1_" << t << ", %c18, <ColumnMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
          << "          %b2_" << t << " = spirv.KHR.CooperativeMatrixLoad %pb2_" << t << ", %c18, <ColumnMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
          << "          %b3_" << t << " = spirv.KHR.CooperativeMatrixLoad %pb3_" << t << ", %c18, <ColumnMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
          << "          %m" << t << "_00 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << t << ", %b0_" << t << ", " << prev(0, 0) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "          %m" << t << "_01 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << t << ", %b1_" << t << ", " << prev(0, 1) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "          %m" << t << "_02 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << t << ", %b2_" << t << ", " << prev(0, 2) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "          %m" << t << "_03 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << t << ", %b3_" << t << ", " << prev(0, 3) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "          %m" << t << "_10 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << t << ", %b0_" << t << ", " << prev(1, 0) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "          %m" << t << "_11 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << t << ", %b1_" << t << ", " << prev(1, 1) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "          %m" << t << "_12 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << t << ", %b2_" << t << ", " << prev(1, 2) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "          %m" << t << "_13 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << t << ", %b3_" << t << ", " << prev(1, 3) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n";
    }
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 4; ++c) {
        out << "          spirv.Store \"Function\" %v_c" << r << c << ", %m" << pfx << "_k1_" << r << c
            << " : " << cmC << "\n";
      }
    }
  };

  auto emit_store_v4_contig = [&](const std::string& pfx, const std::string& v4_val,
                                  const char* sh_var, const char* sh_ty,
                                  const std::string& off_var) {
    const char* const offs[4] = {nullptr, "%c1", "%c2", "%c3"};
    for (int j = 0; j < 4; ++j) {
      const std::string jt = pfx + "_j" + std::to_string(j);
      out << "          %ex_" << jt << " = spirv.CompositeExtract " << v4_val << "[" << j
          << " : i32] : vector<4xi32>\n";
      if (j == 0) {
        out << "          %sp_" << jt << " = spirv.AccessChain " << sh_var << "[" << off_var
            << "] : " << sh_ty << ", i32 -> " << pWgI32 << "\n";
      } else {
        out << "          %so_" << jt << " = spirv.IAdd " << off_var << ", " << offs[j] << " : i32\n"
            << "          %sp_" << jt << " = spirv.AccessChain " << sh_var << "[%so_" << jt
            << "] : " << sh_ty << ", i32 -> " << pWgI32 << "\n";
      }
      out << "          spirv.Store \"Workgroup\" %sp_" << jt << ", %ex_" << jt << " : i32\n";
    }
  };

  // 2-op Wave32 ShuffleXor pair-transpose matching gemm_coopmat_fp16.comp (stride=18 i32):
  // Even lane owns elements 0..3 of the 8-f16 burst; odd lane owns elements 4..7.
  auto emit_store_v4_xpose = [&](const std::string& pfx, const std::string& v4_val,
                                 const char* xor_mask, const std::string& is_odd,
                                 const char* sh_var, const char* sh_ty,
                                 const std::string& off_var) {
    out << "          %vx0_" << pfx << " = spirv.CompositeExtract " << v4_val << "[0 : i32] : vector<4xi32>\n"
        << "          %vx1_" << pfx << " = spirv.CompositeExtract " << v4_val << "[1 : i32] : vector<4xi32>\n"
        << "          %vx2_" << pfx << " = spirv.CompositeExtract " << v4_val << "[2 : i32] : vector<4xi32>\n"
        << "          %vx3_" << pfx << " = spirv.CompositeExtract " << v4_val << "[3 : i32] : vector<4xi32>\n"
        << "          %tx0_" << pfx << " = spirv.Select " << is_odd << ", %vx0_" << pfx << ", %vx2_" << pfx << " : i1, i32\n"
        << "          %tx1_" << pfx << " = spirv.Select " << is_odd << ", %vx1_" << pfx << ", %vx3_" << pfx << " : i1, i32\n"
        << "          %s0_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> %tx0_" << pfx << ", " << xor_mask << " : i32, i32\n"
        << "          %s1_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> %tx1_" << pfx << ", " << xor_mask << " : i32, i32\n"
        << "          %lo0_" << pfx << " = spirv.Select " << is_odd << ", %s0_" << pfx << ", %vx0_" << pfx << " : i1, i32\n"
        << "          %hi0_" << pfx << " = spirv.Select " << is_odd << ", %vx2_" << pfx << ", %s0_" << pfx << " : i1, i32\n"
        << "          %lo1_" << pfx << " = spirv.Select " << is_odd << ", %s1_" << pfx << ", %vx1_" << pfx << " : i1, i32\n"
        << "          %hi1_" << pfx << " = spirv.Select " << is_odd << ", %vx3_" << pfx << ", %s1_" << pfx << " : i1, i32\n"
        << "          %l0l_" << pfx << " = spirv.BitwiseAnd %lo0_" << pfx << ", %c_ffff : i32\n"
        << "          %h0l_" << pfx << " = spirv.ShiftLeftLogical %hi0_" << pfx << ", %c16 : i32, i32\n"
        << "          %pk0_" << pfx << " = spirv.BitwiseOr %l0l_" << pfx << ", %h0l_" << pfx << " : i32\n"
        << "          %l0h_" << pfx << " = spirv.ShiftRightLogical %lo0_" << pfx << ", %c16 : i32, i32\n"
        << "          %h0h_" << pfx << " = spirv.BitwiseAnd %hi0_" << pfx << ", %c_hi16 : i32\n"
        << "          %pk1_" << pfx << " = spirv.BitwiseOr %l0h_" << pfx << ", %h0h_" << pfx << " : i32\n"
        << "          %l1l_" << pfx << " = spirv.BitwiseAnd %lo1_" << pfx << ", %c_ffff : i32\n"
        << "          %h1l_" << pfx << " = spirv.ShiftLeftLogical %hi1_" << pfx << ", %c16 : i32, i32\n"
        << "          %pk2_" << pfx << " = spirv.BitwiseOr %l1l_" << pfx << ", %h1l_" << pfx << " : i32\n"
        << "          %l1h_" << pfx << " = spirv.ShiftRightLogical %lo1_" << pfx << ", %c16 : i32, i32\n"
        << "          %h1h_" << pfx << " = spirv.BitwiseAnd %hi1_" << pfx << ", %c_hi16 : i32\n"
        << "          %pk3_" << pfx << " = spirv.BitwiseOr %l1h_" << pfx << ", %h1h_" << pfx << " : i32\n";
    const char* const roffs[4] = {nullptr, "%c18", "%c36", "%c54"};
    for (int j = 0; j < 4; ++j) {
      const std::string jt = pfx + "_x" + std::to_string(j);
      if (j == 0) {
        out << "          %xp_" << jt << " = spirv.AccessChain " << sh_var << "[" << off_var
            << "] : " << sh_ty << ", i32 -> " << pWgI32 << "\n";
      } else {
        out << "          %xo_" << jt << " = spirv.IAdd " << off_var << ", " << roffs[j] << " : i32\n"
            << "          %xp_" << jt << " = spirv.AccessChain " << sh_var << "[%xo_" << jt
            << "] : " << sh_ty << ", i32 -> " << pWgI32 << "\n";
      }
      out << "          spirv.Store \"Workgroup\" %xp_" << jt << ", %pk" << j << "_" << pfx << " : i32\n";
    }
  };

  auto emit_fast_loop = [&](const std::string& lp, bool is_ta, bool is_tb) {
    if (is_ta) {
      out << "        %" << lp << "_ar0 = spirv.ShiftRightLogical %tid, %c2 : i32, i32\n"
          << "        %" << lp << "_ar1 = spirv.IAdd %" << lp << "_ar0, %c32 : i32\n"
          << "        %" << lp << "_akv = spirv.BitwiseAnd %tid, %c3 : i32\n"
          << "        %" << lp << "_ak4 = spirv.ShiftLeftLogical %" << lp << "_akv, %c2 : i32, i32\n"
          << "        %" << lp << "_agr0 = spirv.IAdd %row0, %" << lp << "_ar0 : i32\n"
          << "        %" << lp << "_agr1 = spirv.IAdd %row0, %" << lp << "_ar1 : i32\n"
          << "        %" << lp << "_ago0 = spirv.IMul %" << lp << "_agr0, %lda_v : i32\n"
          << "        %" << lp << "_ago1 = spirv.IMul %" << lp << "_agr1, %lda_v : i32\n"
          << "        %" << lp << "_ga0 = spirv.IAdd %" << lp << "_ago0, %" << lp << "_akv : i32\n"
          << "        %" << lp << "_ga1 = spirv.IAdd %" << lp << "_ago1, %" << lp << "_akv : i32\n"
          << "        %" << lp << "_aso0 = spirv.IMul %" << lp << "_ar0, %c18 : i32\n"
          << "        %" << lp << "_aso1 = spirv.IMul %" << lp << "_ar1, %c18 : i32\n"
          << "        %" << lp << "_sa0 = spirv.IAdd %" << lp << "_aso0, %" << lp << "_ak4 : i32\n"
          << "        %" << lp << "_sa1 = spirv.IAdd %" << lp << "_aso1, %" << lp << "_ak4 : i32\n"
          << "        %" << lp << "_gastep = spirv.IAdd %c4, %c0 : i32\n";
    } else {
      // Wave32 ShuffleXor(16) (v_permlanex16_b32, zero LDS ds_swizzle_b32 contention):
      //   a_kpair = (warp << 1) | ((lane >> 3) & 1) in 0..7
      //   a_odd   = lane >> 4                       in 0..1 (XOR 16 swaps even/odd K)
      //   a_rblk  = lane & 7                        in 0..7 (128B coalesced uvec4 burst)
      out << "        %" << lp << "_aw1 = spirv.ShiftLeftLogical %warp, %c1 : i32, i32\n"
          << "        %" << lp << "_al3 = spirv.ShiftRightLogical %lane, %c3 : i32, i32\n"
          << "        %" << lp << "_al3b = spirv.BitwiseAnd %" << lp << "_al3, %c1 : i32\n"
          << "        %" << lp << "_akp0 = spirv.BitwiseOr %" << lp << "_aw1, %" << lp << "_al3b : i32\n"
          << "        %" << lp << "_aodd = spirv.ShiftRightLogical %lane, %c4 : i32, i32\n"
          << "        %" << lp << "_ais_odd = spirv.INotEqual %" << lp << "_aodd, %c0 : i32\n"
          << "        %" << lp << "_arblk = spirv.BitwiseAnd %lane, %c7 : i32\n"
          << "        %" << lp << "_akp2 = spirv.ShiftLeftLogical %" << lp << "_akp0, %c1 : i32, i32\n"
          << "        %" << lp << "_ak0 = spirv.BitwiseOr %" << lp << "_akp2, %" << lp << "_aodd : i32\n"
          << "        %" << lp << "_ak1 = spirv.IAdd %" << lp << "_ak0, %c16 : i32\n"
          << "        %" << lp << "_aodd4 = spirv.ShiftLeftLogical %" << lp << "_aodd, %c2 : i32, i32\n"
          << "        %" << lp << "_ar8 = spirv.ShiftLeftLogical %" << lp << "_arblk, %c3 : i32, i32\n"
          << "        %" << lp << "_arb = spirv.IAdd %" << lp << "_ar8, %" << lp << "_aodd4 : i32\n"
          << "        %" << lp << "_aso = spirv.IMul %" << lp << "_arb, %c18 : i32\n"
          << "        %" << lp << "_sa0 = spirv.IAdd %" << lp << "_aso, %" << lp << "_akp0 : i32\n"
          << "        %" << lp << "_sa1 = spirv.IAdd %" << lp << "_sa0, %c8 : i32\n"
          << "        %" << lp << "_agr = spirv.IAdd %row0_v, %" << lp << "_arblk : i32\n"
          << "        %" << lp << "_ago0 = spirv.IMul %" << lp << "_ak0, %lda_v : i32\n"
          << "        %" << lp << "_ago1 = spirv.IMul %" << lp << "_ak1, %lda_v : i32\n"
          << "        %" << lp << "_ga0 = spirv.IAdd %" << lp << "_ago0, %" << lp << "_agr : i32\n"
          << "        %" << lp << "_ga1 = spirv.IAdd %" << lp << "_ago1, %" << lp << "_agr : i32\n"
          << "        %" << lp << "_gastep = spirv.IMul %c32, %lda_v : i32\n";
    }
    if (!is_tb) {
      out << "        %" << lp << "_bc0 = spirv.ShiftRightLogical %tid, %c2 : i32, i32\n"
          << "        %" << lp << "_bc1 = spirv.IAdd %" << lp << "_bc0, %c32 : i32\n"
          << "        %" << lp << "_bc2 = spirv.IAdd %" << lp << "_bc0, %c64 : i32\n"
          << "        %" << lp << "_bc3 = spirv.IAdd %" << lp << "_bc0, %c96 : i32\n"
          << "        %" << lp << "_bkv = spirv.BitwiseAnd %tid, %c3 : i32\n"
          << "        %" << lp << "_bk4 = spirv.ShiftLeftLogical %" << lp << "_bkv, %c2 : i32, i32\n"
          << "        %" << lp << "_bgc0 = spirv.IAdd %col0, %" << lp << "_bc0 : i32\n"
          << "        %" << lp << "_bgc1 = spirv.IAdd %col0, %" << lp << "_bc1 : i32\n"
          << "        %" << lp << "_bgc2 = spirv.IAdd %col0, %" << lp << "_bc2 : i32\n"
          << "        %" << lp << "_bgc3 = spirv.IAdd %col0, %" << lp << "_bc3 : i32\n"
          << "        %" << lp << "_bgo0 = spirv.IMul %" << lp << "_bgc0, %ldb_v : i32\n"
          << "        %" << lp << "_bgo1 = spirv.IMul %" << lp << "_bgc1, %ldb_v : i32\n"
          << "        %" << lp << "_bgo2 = spirv.IMul %" << lp << "_bgc2, %ldb_v : i32\n"
          << "        %" << lp << "_bgo3 = spirv.IMul %" << lp << "_bgc3, %ldb_v : i32\n"
          << "        %" << lp << "_gb0 = spirv.IAdd %" << lp << "_bgo0, %" << lp << "_bkv : i32\n"
          << "        %" << lp << "_gb1 = spirv.IAdd %" << lp << "_bgo1, %" << lp << "_bkv : i32\n"
          << "        %" << lp << "_gb2 = spirv.IAdd %" << lp << "_bgo2, %" << lp << "_bkv : i32\n"
          << "        %" << lp << "_gb3 = spirv.IAdd %" << lp << "_bgo3, %" << lp << "_bkv : i32\n"
          << "        %" << lp << "_bso0 = spirv.IMul %" << lp << "_bc0, %c18 : i32\n"
          << "        %" << lp << "_bso1 = spirv.IMul %" << lp << "_bc1, %c18 : i32\n"
          << "        %" << lp << "_bso2 = spirv.IMul %" << lp << "_bc2, %c18 : i32\n"
          << "        %" << lp << "_bso3 = spirv.IMul %" << lp << "_bc3, %c18 : i32\n"
          << "        %" << lp << "_sb0 = spirv.IAdd %" << lp << "_bso0, %" << lp << "_bk4 : i32\n"
          << "        %" << lp << "_sb1 = spirv.IAdd %" << lp << "_bso1, %" << lp << "_bk4 : i32\n"
          << "        %" << lp << "_sb2 = spirv.IAdd %" << lp << "_bso2, %" << lp << "_bk4 : i32\n"
          << "        %" << lp << "_sb3 = spirv.IAdd %" << lp << "_bso3, %" << lp << "_bk4 : i32\n"
          << "        %" << lp << "_gbstep = spirv.IAdd %c4, %c0 : i32\n";
    } else {
      // K-pair locality matching gemm_coopmat_fp16.comp (each Wave32 owns 4 consecutive k-pairs):
      //   k_word_base = warp * 4, kr_p = (k_word_base + p) * 2 + bodd, sb_p = bso + k_word_base + p
      out << "        %" << lp << "_bodd = spirv.ShiftRightLogical %lane, %c4 : i32, i32\n"
          << "        %" << lp << "_bis_odd = spirv.INotEqual %" << lp << "_bodd, %c0 : i32\n"
          << "        %" << lp << "_bcblk = spirv.BitwiseAnd %lane, %c15 : i32\n"
          << "        %" << lp << "_bkw = spirv.ShiftLeftLogical %warp, %c2 : i32, i32\n"
          << "        %" << lp << "_bkr = spirv.ShiftLeftLogical %warp, %c3 : i32, i32\n"
          << "        %" << lp << "_bk0 = spirv.IAdd %" << lp << "_bkr, %" << lp << "_bodd : i32\n"
          << "        %" << lp << "_bk1 = spirv.IAdd %" << lp << "_bk0, %c2 : i32\n"
          << "        %" << lp << "_bk2 = spirv.IAdd %" << lp << "_bk0, %c4 : i32\n"
          << "        %" << lp << "_bk3 = spirv.IAdd %" << lp << "_bk0, %c6 : i32\n"
          << "        %" << lp << "_bodd4 = spirv.ShiftLeftLogical %" << lp << "_bodd, %c2 : i32, i32\n"
          << "        %" << lp << "_bc8 = spirv.ShiftLeftLogical %" << lp << "_bcblk, %c3 : i32, i32\n"
          << "        %" << lp << "_bcb = spirv.IAdd %" << lp << "_bc8, %" << lp << "_bodd4 : i32\n"
          << "        %" << lp << "_bso = spirv.IMul %" << lp << "_bcb, %c18 : i32\n"
          << "        %" << lp << "_sb0 = spirv.IAdd %" << lp << "_bso, %" << lp << "_bkw : i32\n"
          << "        %" << lp << "_sb1 = spirv.IAdd %" << lp << "_sb0, %c1 : i32\n"
          << "        %" << lp << "_sb2 = spirv.IAdd %" << lp << "_sb0, %c2 : i32\n"
          << "        %" << lp << "_sb3 = spirv.IAdd %" << lp << "_sb0, %c3 : i32\n"
          << "        %" << lp << "_bgc = spirv.IAdd %col0_v, %" << lp << "_bcblk : i32\n"
          << "        %" << lp << "_bgo0 = spirv.IMul %" << lp << "_bk0, %ldb_v : i32\n"
          << "        %" << lp << "_bgo1 = spirv.IMul %" << lp << "_bk1, %ldb_v : i32\n"
          << "        %" << lp << "_bgo2 = spirv.IMul %" << lp << "_bk2, %ldb_v : i32\n"
          << "        %" << lp << "_bgo3 = spirv.IMul %" << lp << "_bk3, %ldb_v : i32\n"
          << "        %" << lp << "_gb0 = spirv.IAdd %" << lp << "_bgo0, %" << lp << "_bgc : i32\n"
          << "        %" << lp << "_gb1 = spirv.IAdd %" << lp << "_bgo1, %" << lp << "_bgc : i32\n"
          << "        %" << lp << "_gb2 = spirv.IAdd %" << lp << "_bgo2, %" << lp << "_bgc : i32\n"
          << "        %" << lp << "_gb3 = spirv.IAdd %" << lp << "_bgo3, %" << lp << "_bgc : i32\n"
          << "        %" << lp << "_gbstep = spirv.IMul %c32, %ldb_v : i32\n";
    }
    out << "        spirv.Store \"Function\" %v_ga0, %" << lp << "_ga0 : i32\n"
        << "        spirv.Store \"Function\" %v_ga1, %" << lp << "_ga1 : i32\n"
        << "        spirv.Store \"Function\" %v_gb0, %" << lp << "_gb0 : i32\n"
        << "        spirv.Store \"Function\" %v_gb1, %" << lp << "_gb1 : i32\n"
        << "        spirv.Store \"Function\" %v_gb2, %" << lp << "_gb2 : i32\n"
        << "        spirv.Store \"Function\" %v_gb3, %" << lp << "_gb3 : i32\n"
        << "        %" << lp << "_p0_ap0 = spirv.AccessChain %pA_v4[%c0, %" << lp << "_ga0] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        %" << lp << "_p0_ap1 = spirv.AccessChain %pA_v4[%c0, %" << lp << "_ga1] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        %" << lp << "_p0_bp0 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_gb0] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        %" << lp << "_p0_bp1 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_gb1] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        %" << lp << "_p0_bp2 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_gb2] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        %" << lp << "_p0_bp3 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_gb3] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        %" << lp << "_p0_av0 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_ap0 : vector<4xi32>\n"
        << "        %" << lp << "_p0_av1 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_ap1 : vector<4xi32>\n"
        << "        %" << lp << "_p0_bv0 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_bp0 : vector<4xi32>\n"
        << "        %" << lp << "_p0_bv1 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_bp1 : vector<4xi32>\n"
        << "        %" << lp << "_p0_bv2 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_bp2 : vector<4xi32>\n"
        << "        %" << lp << "_p0_bv3 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_bp3 : vector<4xi32>\n";
    if (is_ta) {
      emit_store_v4_contig(lp + "_p0a0", "%" + lp + "_p0_av0", "%shA_base", wgA, "%" + lp + "_sa0");
      emit_store_v4_contig(lp + "_p0a1", "%" + lp + "_p0_av1", "%shA_base", wgA, "%" + lp + "_sa1");
    } else {
      emit_store_v4_xpose(lp + "_p0a0", "%" + lp + "_p0_av0", "%c16", "%" + lp + "_ais_odd", "%shA_base", wgA, "%" + lp + "_sa0");
      emit_store_v4_xpose(lp + "_p0a1", "%" + lp + "_p0_av1", "%c16", "%" + lp + "_ais_odd", "%shA_base", wgA, "%" + lp + "_sa1");
    }
    if (!is_tb) {
      emit_store_v4_contig(lp + "_p0b0", "%" + lp + "_p0_bv0", "%shB_base", wgB, "%" + lp + "_sb0");
      emit_store_v4_contig(lp + "_p0b1", "%" + lp + "_p0_bv1", "%shB_base", wgB, "%" + lp + "_sb1");
      emit_store_v4_contig(lp + "_p0b2", "%" + lp + "_p0_bv2", "%shB_base", wgB, "%" + lp + "_sb2");
      emit_store_v4_contig(lp + "_p0b3", "%" + lp + "_p0_bv3", "%shB_base", wgB, "%" + lp + "_sb3");
    } else {
      emit_store_v4_xpose(lp + "_p0b0", "%" + lp + "_p0_bv0", "%c16", "%" + lp + "_bis_odd", "%shB_base", wgB, "%" + lp + "_sb0");
      emit_store_v4_xpose(lp + "_p0b1", "%" + lp + "_p0_bv1", "%c16", "%" + lp + "_bis_odd", "%shB_base", wgB, "%" + lp + "_sb1");
      emit_store_v4_xpose(lp + "_p0b2", "%" + lp + "_p0_bv2", "%c16", "%" + lp + "_bis_odd", "%shB_base", wgB, "%" + lp + "_sb2");
      emit_store_v4_xpose(lp + "_p0b3", "%" + lp + "_p0_bv3", "%c16", "%" + lp + "_bis_odd", "%shB_base", wgB, "%" + lp + "_sb3");
    }
    out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "        spirv.Store \"Function\" %v_kt, %c32 : i32\n"
        << "        spirv.Store \"Function\" %v_stage, %c0 : i32\n"
        << "        spirv.mlir.loop {\n"
        << "          spirv.Branch ^" << lp << "_hdr\n"
        << "        ^" << lp << "_hdr:\n"
        << "          %" << lp << "_ktn = spirv.Load \"Function\" %v_kt : i32\n"
        << "          %" << lp << "_klt = spirv.ULessThan %" << lp << "_ktn, %K : i32\n"
        << "          spirv.BranchConditional %" << lp << "_klt, ^" << lp << "_body, ^" << lp << "_done\n"
        << "        ^" << lp << "_body:\n"
        << "          %" << lp << "_oga0 = spirv.Load \"Function\" %v_ga0 : i32\n"
        << "          %" << lp << "_oga1 = spirv.Load \"Function\" %v_ga1 : i32\n"
        << "          %" << lp << "_ogb0 = spirv.Load \"Function\" %v_gb0 : i32\n"
        << "          %" << lp << "_ogb1 = spirv.Load \"Function\" %v_gb1 : i32\n"
        << "          %" << lp << "_ogb2 = spirv.Load \"Function\" %v_gb2 : i32\n"
        << "          %" << lp << "_ogb3 = spirv.Load \"Function\" %v_gb3 : i32\n"
        << "          %" << lp << "_nga0 = spirv.IAdd %" << lp << "_oga0, %" << lp << "_gastep : i32\n"
        << "          %" << lp << "_nga1 = spirv.IAdd %" << lp << "_oga1, %" << lp << "_gastep : i32\n"
        << "          %" << lp << "_ngb0 = spirv.IAdd %" << lp << "_ogb0, %" << lp << "_gbstep : i32\n"
        << "          %" << lp << "_ngb1 = spirv.IAdd %" << lp << "_ogb1, %" << lp << "_gbstep : i32\n"
        << "          %" << lp << "_ngb2 = spirv.IAdd %" << lp << "_ogb2, %" << lp << "_gbstep : i32\n"
        << "          %" << lp << "_ngb3 = spirv.IAdd %" << lp << "_ogb3, %" << lp << "_gbstep : i32\n"
        << "          spirv.Store \"Function\" %v_ga0, %" << lp << "_nga0 : i32\n"
        << "          spirv.Store \"Function\" %v_ga1, %" << lp << "_nga1 : i32\n"
        << "          spirv.Store \"Function\" %v_gb0, %" << lp << "_ngb0 : i32\n"
        << "          spirv.Store \"Function\" %v_gb1, %" << lp << "_ngb1 : i32\n"
        << "          spirv.Store \"Function\" %v_gb2, %" << lp << "_ngb2 : i32\n"
        << "          spirv.Store \"Function\" %v_gb3, %" << lp << "_ngb3 : i32\n"
        << "          %" << lp << "_pap0 = spirv.AccessChain %pA_v4[%c0, %" << lp << "_nga0] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "          %" << lp << "_pap1 = spirv.AccessChain %pA_v4[%c0, %" << lp << "_nga1] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "          %" << lp << "_pbp0 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_ngb0] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "          %" << lp << "_pbp1 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_ngb1] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "          %" << lp << "_pbp2 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_ngb2] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "          %" << lp << "_pbp3 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_ngb3] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "          %" << lp << "_pa0 = spirv.Load \"StorageBuffer\" %" << lp << "_pap0 : vector<4xi32>\n"
        << "          %" << lp << "_pa1 = spirv.Load \"StorageBuffer\" %" << lp << "_pap1 : vector<4xi32>\n"
        << "          %" << lp << "_pb0 = spirv.Load \"StorageBuffer\" %" << lp << "_pbp0 : vector<4xi32>\n"
        << "          %" << lp << "_pb1 = spirv.Load \"StorageBuffer\" %" << lp << "_pbp1 : vector<4xi32>\n"
        << "          %" << lp << "_pb2 = spirv.Load \"StorageBuffer\" %" << lp << "_pbp2 : vector<4xi32>\n"
        << "          %" << lp << "_pb3 = spirv.Load \"StorageBuffer\" %" << lp << "_pbp3 : vector<4xi32>\n"
        << "          %" << lp << "_fst = spirv.Load \"Function\" %v_stage : i32\n"
        << "          %" << lp << "_fst_nz = spirv.INotEqual %" << lp << "_fst, %c0 : i32\n"
        << "          %" << lp << "_cab = spirv.Select %" << lp << "_fst_nz, %c1152, %c0 : i1, i32\n"
        << "          %" << lp << "_cbb = spirv.Select %" << lp << "_fst_nz, %c2304, %c0 : i1, i32\n";
    emit_wmma_direct(lp + "_m", "%" + lp + "_cab", "%" + lp + "_cbb");
    out << "          %" << lp << "_nst = spirv.BitwiseXor %" << lp << "_fst, %c1 : i32\n"
        << "          %" << lp << "_nab = spirv.Select %" << lp << "_fst_nz, %c0, %c1152 : i1, i32\n"
        << "          %" << lp << "_nbb = spirv.Select %" << lp << "_fst_nz, %c0, %c2304 : i1, i32\n"
        << "          %" << lp << "_nsa0 = spirv.IAdd %" << lp << "_nab, %" << lp << "_sa0 : i32\n"
        << "          %" << lp << "_nsa1 = spirv.IAdd %" << lp << "_nab, %" << lp << "_sa1 : i32\n"
        << "          %" << lp << "_nsb0 = spirv.IAdd %" << lp << "_nbb, %" << lp << "_sb0 : i32\n"
        << "          %" << lp << "_nsb1 = spirv.IAdd %" << lp << "_nbb, %" << lp << "_sb1 : i32\n"
        << "          %" << lp << "_nsb2 = spirv.IAdd %" << lp << "_nbb, %" << lp << "_sb2 : i32\n"
        << "          %" << lp << "_nsb3 = spirv.IAdd %" << lp << "_nbb, %" << lp << "_sb3 : i32\n";
    if (is_ta) {
      emit_store_v4_contig(lp + "_la0", "%" + lp + "_pa0", "%shA_base", wgA, "%" + lp + "_nsa0");
      emit_store_v4_contig(lp + "_la1", "%" + lp + "_pa1", "%shA_base", wgA, "%" + lp + "_nsa1");
    } else {
      emit_store_v4_xpose(lp + "_la0", "%" + lp + "_pa0", "%c16", "%" + lp + "_ais_odd", "%shA_base", wgA, "%" + lp + "_nsa0");
      emit_store_v4_xpose(lp + "_la1", "%" + lp + "_pa1", "%c16", "%" + lp + "_ais_odd", "%shA_base", wgA, "%" + lp + "_nsa1");
    }
    if (!is_tb) {
      emit_store_v4_contig(lp + "_lb0", "%" + lp + "_pb0", "%shB_base", wgB, "%" + lp + "_nsb0");
      emit_store_v4_contig(lp + "_lb1", "%" + lp + "_pb1", "%shB_base", wgB, "%" + lp + "_nsb1");
      emit_store_v4_contig(lp + "_lb2", "%" + lp + "_pb2", "%shB_base", wgB, "%" + lp + "_nsb2");
      emit_store_v4_contig(lp + "_lb3", "%" + lp + "_pb3", "%shB_base", wgB, "%" + lp + "_nsb3");
    } else {
      emit_store_v4_xpose(lp + "_lb0", "%" + lp + "_pb0", "%c16", "%" + lp + "_bis_odd", "%shB_base", wgB, "%" + lp + "_nsb0");
      emit_store_v4_xpose(lp + "_lb1", "%" + lp + "_pb1", "%c16", "%" + lp + "_bis_odd", "%shB_base", wgB, "%" + lp + "_nsb1");
      emit_store_v4_xpose(lp + "_lb2", "%" + lp + "_pb2", "%c16", "%" + lp + "_bis_odd", "%shB_base", wgB, "%" + lp + "_nsb2");
      emit_store_v4_xpose(lp + "_lb3", "%" + lp + "_pb3", "%c16", "%" + lp + "_bis_odd", "%shB_base", wgB, "%" + lp + "_nsb3");
    }
    out << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "          spirv.Store \"Function\" %v_stage, %" << lp << "_nst : i32\n"
        << "          %" << lp << "_kt_inc = spirv.IAdd %" << lp << "_ktn, %c32 : i32\n"
        << "          spirv.Branch ^" << lp << "_cont\n"
        << "        ^" << lp << "_cont:\n"
        << "          spirv.Store \"Function\" %v_kt, %" << lp << "_kt_inc : i32\n"
        << "          spirv.Branch ^" << lp << "_hdr\n"
        << "        ^" << lp << "_done:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %" << lp << "_est = spirv.Load \"Function\" %v_stage : i32\n"
        << "        %" << lp << "_est_nz = spirv.INotEqual %" << lp << "_est, %c0 : i32\n"
        << "        %" << lp << "_eab = spirv.Select %" << lp << "_est_nz, %c1152, %c0 : i1, i32\n"
        << "        %" << lp << "_ebb = spirv.Select %" << lp << "_est_nz, %c2304, %c0 : i1, i32\n";
    emit_wmma_direct(lp + "_e", "%" + lp + "_eab", "%" + lp + "_ebb");
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %interior, ^path_fast, ^path_edge\n"
      << "    ^path_fast:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %ta, ^pf_ta1, ^pf_ta0\n"
      << "      ^pf_ta1:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tb, ^pf_tt, ^pf_tn\n"
      << "        ^pf_tt:\n";
  emit_fast_loop("tt", true, true);
  out << "          spirv.Branch ^pf_ta1_d\n"
      << "        ^pf_tn:\n";
  emit_fast_loop("tn", true, false);
  out << "          spirv.Branch ^pf_ta1_d\n"
      << "        ^pf_ta1_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pf_d\n"
      << "      ^pf_ta0:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tb, ^pf_nt, ^pf_nn\n"
      << "        ^pf_nt:\n";
  emit_fast_loop("nt", false, true);
  out << "          spirv.Branch ^pf_ta0_d\n"
      << "        ^pf_nn:\n";
  emit_fast_loop("nn", false, false);
  out << "          spirv.Branch ^pf_ta0_d\n"
      << "        ^pf_ta0_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pf_d\n"
      << "      ^pf_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^path_done\n"
      << "    ^path_edge:\n"
      << "      %ea_r0 = spirv.ShiftRightLogical %tid, %c2 : i32, i32\n"
      << "      %ea_r1 = spirv.IAdd %ea_r0, %c32 : i32\n"
      << "      %ea_kv = spirv.BitwiseAnd %tid, %c3 : i32\n"
      << "      %ea_k8 = spirv.ShiftLeftLogical %ea_kv, %c3 : i32, i32\n"
      << "      %ea_k4 = spirv.ShiftLeftLogical %ea_kv, %c2 : i32, i32\n"
      << "      %ea_gr0 = spirv.IAdd %row0, %ea_r0 : i32\n"
      << "      %ea_gr1 = spirv.IAdd %row0, %ea_r1 : i32\n"
      << "      %ea_so0 = spirv.IMul %ea_r0, %c18 : i32\n"
      << "      %ea_so1 = spirv.IMul %ea_r1, %c18 : i32\n"
      << "      %ea_sa0 = spirv.IAdd %ea_so0, %ea_k4 : i32\n"
      << "      %ea_sa1 = spirv.IAdd %ea_so1, %ea_k4 : i32\n"
      << "      %eb_c0 = spirv.ShiftRightLogical %tid, %c2 : i32, i32\n"
      << "      %eb_c1 = spirv.IAdd %eb_c0, %c32 : i32\n"
      << "      %eb_c2 = spirv.IAdd %eb_c0, %c64 : i32\n"
      << "      %eb_c3 = spirv.IAdd %eb_c0, %c96 : i32\n"
      << "      %eb_gc0 = spirv.IAdd %col0, %eb_c0 : i32\n"
      << "      %eb_gc1 = spirv.IAdd %col0, %eb_c1 : i32\n"
      << "      %eb_gc2 = spirv.IAdd %col0, %eb_c2 : i32\n"
      << "      %eb_gc3 = spirv.IAdd %col0, %eb_c3 : i32\n"
      << "      %eb_so0 = spirv.IMul %eb_c0, %c18 : i32\n"
      << "      %eb_so1 = spirv.IMul %eb_c1, %c18 : i32\n"
      << "      %eb_so2 = spirv.IMul %eb_c2, %c18 : i32\n"
      << "      %eb_so3 = spirv.IMul %eb_c3, %c18 : i32\n"
      << "      %eb_sb0 = spirv.IAdd %eb_so0, %ea_k4 : i32\n"
      << "      %eb_sb1 = spirv.IAdd %eb_so1, %ea_k4 : i32\n"
      << "      %eb_sb2 = spirv.IAdd %eb_so2, %ea_k4 : i32\n"
      << "      %eb_sb3 = spirv.IAdd %eb_so3, %ea_k4 : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^ehdr\n"
      << "      ^ehdr:\n"
      << "        %ekt = spirv.Load \"Function\" %v_kt : i32\n"
      << "        %ekt_lt = spirv.ULessThan %ekt, %K : i32\n"
      << "        spirv.BranchConditional %ekt_lt, ^ebody, ^emerge\n"
      << "      ^ebody:\n"
      << "        %ekt_n = spirv.IAdd %ekt, %c32 : i32\n"
      << "        %ekb = spirv.IAdd %ekt, %ea_k8 : i32\n";

  auto emit_edge_pack8_k = [&](const char* pfx, const char* buf, const char* rc_v,
                               const char* rc_lim, const char* ld, const char* k_contig_flag,
                               bool invert_flag, const char* sh_var, const char* sh_ty,
                               const char* sh_off) {
    out << "          %e_rcok_" << pfx << " = spirv.ULessThan " << rc_v << ", " << rc_lim << " : i32\n"
        << "          spirv.Store \"Function\" %v_epk, %z_v4 : vector<4xi32>\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %e_rcok_" << pfx << ", ^ep_" << pfx << ", ^es_" << pfx << "\n"
        << "          ^ep_" << pfx << ":\n"
        << "            %e_rcld_" << pfx << " = spirv.IMul " << rc_v << ", " << ld << " : i32\n";
    for (int e = 0; e < 8; ++e) {
      const std::string et = std::string(pfx) + "_e" + std::to_string(e);
      out << "            %ec_" << et << " = spirv.Constant " << e << " : i32\n"
          << "            %ek_" << et << " = spirv.IAdd %ekb, %ec_" << et << " : i32\n"
          << "            %eok_" << et << " = spirv.ULessThan %ek_" << et << ", %K : i32\n"
          << "            spirv.Store \"Function\" %v_tmp16, %z_h : f16\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %eok_" << et << ", ^eld_" << et << ", ^esk_" << et << "\n"
          << "            ^eld_" << et << ":\n"
          << "              %ekld_" << et << " = spirv.IMul %ek_" << et << ", " << ld << " : i32\n"
          << "              %ea_kc_" << et << " = spirv.IAdd %e_rcld_" << pfx << ", %ek_" << et << " : i32\n"
          << "              %ea_ks_" << et << " = spirv.IAdd " << rc_v << ", %ekld_" << et << " : i32\n"
          << "              %ega_" << et << " = spirv.Select " << k_contig_flag << ", "
          << (invert_flag ? ("%ea_ks_" + et + ", %ea_kc_" + et) : ("%ea_kc_" + et + ", %ea_ks_" + et))
          << " : i1, i32\n"
          << "              %egp_" << et << " = spirv.AccessChain " << buf << "[%c0, %ega_" << et
          << "] : " << sbF16 << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
          << "              %egv_" << et << " = spirv.Load \"StorageBuffer\" %egp_" << et << " : f16\n"
          << "              spirv.Store \"Function\" %v_tmp16, %egv_" << et << " : f16\n"
          << "              spirv.Branch ^esk_" << et << "\n"
          << "            ^esk_" << et << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %eh_" << et << " = spirv.Load \"Function\" %v_tmp16 : f16\n";
    }
    for (int w = 0; w < 4; ++w) {
      const std::string wt = std::string(pfx) + "_w" + std::to_string(w);
      out << "            %ep2_" << wt << " = spirv.CompositeConstruct %eh_" << pfx << "_e"
          << (w * 2) << ", %eh_" << pfx << "_e" << (w * 2 + 1)
          << " : (f16, f16) -> vector<2xf16>\n"
          << "            %ew_" << wt << " = spirv.Bitcast %ep2_" << wt
          << " : vector<2xf16> to i32\n";
    }
    out << "            %ev4_" << pfx << " = spirv.CompositeConstruct %ew_" << pfx << "_w0, %ew_"
        << pfx << "_w1, %ew_" << pfx << "_w2, %ew_" << pfx
        << "_w3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "            spirv.Store \"Function\" %v_epk, %ev4_" << pfx << " : vector<4xi32>\n"
        << "            spirv.Branch ^es_" << pfx << "\n"
        << "          ^es_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %epk_" << pfx << " = spirv.Load \"Function\" %v_epk : vector<4xi32>\n";
    emit_store_v4_contig(std::string("es_") + pfx, std::string("%epk_") + pfx, sh_var, sh_ty, sh_off);
  };

  emit_edge_pack8_k("ea0", "%pA_buf", "%ea_gr0", "%M", "%lda", "%ta", false, "%shA_base", wgA, "%ea_sa0");
  emit_edge_pack8_k("ea1", "%pA_buf", "%ea_gr1", "%M", "%lda", "%ta", false, "%shA_base", wgA, "%ea_sa1");
  emit_edge_pack8_k("eb0", "%pB_buf", "%eb_gc0", "%N", "%ldb", "%tb", true, "%shB_base", wgB, "%eb_sb0");
  emit_edge_pack8_k("eb1", "%pB_buf", "%eb_gc1", "%N", "%ldb", "%tb", true, "%shB_base", wgB, "%eb_sb1");
  emit_edge_pack8_k("eb2", "%pB_buf", "%eb_gc2", "%N", "%ldb", "%tb", true, "%shB_base", wgB, "%eb_sb2");
  emit_edge_pack8_k("eb3", "%pB_buf", "%eb_gc3", "%N", "%ldb", "%tb", true, "%shB_base", wgB, "%eb_sb3");
  out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  emit_wmma_direct("edge", "%c0", "%c0");
  out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Branch ^econt\n"
      << "      ^econt:\n"
      << "        spirv.Store \"Function\" %v_kt, %ekt_n : i32\n"
      << "        spirv.Branch ^ehdr\n"
      << "      ^emerge:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^path_done\n"
      << "    ^path_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n";

  // Epilogue setup (workgroup-uniform %ep_fast):
  out << "    %ep_r_base = spirv.IAdd %row0, %sg_r : i32\n"
      << "    %ep_c_base = spirv.IAdd %col0, %sg_c : i32\n"
      << "    %ldc_m7 = spirv.BitwiseAnd %ldc, %c7 : i32\n"
      << "    %ldc_a8 = spirv.IEqual %ldc_m7, %c0 : i32\n"
      << "    %no_beta = spirv.IEqual %beta_u, %c0 : i32\n"
      << "    %ep_f0 = spirv.LogicalAnd %int0, %ldc_a8 : i1\n"
      << "    %ep_fast = spirv.LogicalAnd %ep_f0, %no_beta : i1\n";

  const char* const acc_vars[8] = {"%v_c00", "%v_c01", "%v_c02", "%v_c03",
                                   "%v_c10", "%v_c11", "%v_c12", "%v_c13"};
  const int sub_rs[8] = {0, 0, 0, 0, 16, 16, 16, 16};
  const int sub_cs[8] = {0, 16, 32, 48, 0, 16, 32, 48};

  auto emit_staged_epilogue = [&]() {
    // Reuse shB[warp * 1152 + t * 288] (4 subgroups x 4 tiles x 16 cols x stride 18 i32 = 4608 i32)
    // in 2 batches of 4 tiles: 0 LDS bank conflicts on CooperativeMatrixStore and ONLY 3 subgroup barriers!
    out << "      spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "      %ep_sh_base = spirv.IMul %warp, %c1152 : i32\n"
        << "      %ep_sh_b1 = spirv.IAdd %ep_sh_base, %c288 : i32\n"
        << "      %ep_sh_b2 = spirv.IAdd %ep_sh_base, %c576 : i32\n"
        << "      %ep_sh_b3 = spirv.IAdd %ep_sh_base, %c864 : i32\n"
        << "      %ep_sh_ptr0 = spirv.AccessChain %shB_base[%ep_sh_base] : " << wgB << ", i32 -> " << pWgI32 << "\n"
        << "      %ep_sh_ptr1 = spirv.AccessChain %shB_base[%ep_sh_b1] : " << wgB << ", i32 -> " << pWgI32 << "\n"
        << "      %ep_sh_ptr2 = spirv.AccessChain %shB_base[%ep_sh_b2] : " << wgB << ", i32 -> " << pWgI32 << "\n"
        << "      %ep_sh_ptr3 = spirv.AccessChain %shB_base[%ep_sh_b3] : " << wgB << ", i32 -> " << pWgI32 << "\n"
        << "      %l_col = spirv.ShiftRightLogical %lane, %c1 : i32, i32\n"
        << "      %l_half = spirv.BitwiseAnd %lane, %c1 : i32\n"
        << "      %l_r0 = spirv.ShiftLeftLogical %l_half, %c3 : i32, i32\n"
        << "      %l_c18 = spirv.IMul %l_col, %c18 : i32\n"
        << "      %l_sh_off = spirv.IAdd %l_c18, %l_r0 : i32\n";
    const char* const tile_bases[4] = {"%ep_sh_base", "%ep_sh_b1", "%ep_sh_b2", "%ep_sh_b3"};
    for (int t = 0; t < 4; ++t) {
      out << "      %l_tb" << t << " = spirv.IAdd " << tile_bases[t] << ", %l_sh_off : i32\n";
      for (int e = 0; e < 8; ++e) {
        if (e == 0) {
          out << "      %l_tp" << t << "_0 = spirv.AccessChain %shB_base[%l_tb" << t << "] : " << wgB << ", i32 -> " << pWgI32 << "\n";
        } else {
          out << "      %l_tc" << t << "_" << e << " = spirv.Constant " << e << " : i32\n"
              << "      %l_ti" << t << "_" << e << " = spirv.IAdd %l_tb" << t << ", %l_tc" << t << "_" << e << " : i32\n"
              << "      %l_tp" << t << "_" << e << " = spirv.AccessChain %shB_base[%l_ti" << t << "_" << e << "] : " << wgB << ", i32 -> " << pWgI32 << "\n";
        }
      }
    }
    for (int batch = 0; batch < 2; ++batch) {
      const std::string bs = std::to_string(batch);
      for (int t = 0; t < 4; ++t) {
        const int q = batch * 4 + t;
        const std::string qs = std::to_string(q);
        out << "      %fin_" << qs << " = spirv.Load \"Function\" " << acc_vars[q] << " : " << cmC << "\n"
            << "      spirv.KHR.CooperativeMatrixStore %ep_sh_ptr" << t << ", %fin_" << qs
            << ", %c18, <ColumnMajor> : " << pWgI32 << ", " << cmC << ", i32\n";
      }
      out << "      spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
      if (with_bias) {
        // Fast vectorized bias+store for interior tiles (loads bias[8] ONCE per 4-tile row batch!).
        out << "      %bsr_" << bs << " = spirv.Constant " << (batch * 16) << " : i32\n"
            << "      %bqr_" << bs << " = spirv.IAdd %ep_r_base, %bsr_" << bs << " : i32\n"
            << "      %bgr0_" << bs << " = spirv.IAdd %bqr_" << bs << ", %l_r0 : i32\n"
            << "      spirv.mlir.selection {\n"
            << "        spirv.BranchConditional %ep_fast, ^ebf_" << bs << ", ^ebg_" << bs << "\n"
            << "      ^ebf_" << bs << ":\n";
        for (int e = 0; e < 8; ++e) {
          const std::string be = bs + "_e" + std::to_string(e);
          out << "        %bec_" << be << " = spirv.Constant " << e << " : i32\n"
              << "        %bgr_" << be << " = spirv.IAdd %bgr0_" << bs << ", %bec_" << be << " : i32\n"
              << "        %bbp_" << be << " = spirv.AccessChain %pBias_buf[%c0, %bgr_" << be << "] : "
              << sbF16 << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
              << "        %bb16_" << be << " = spirv.Load \"StorageBuffer\" %bbp_" << be << " : f16\n"
              << "        %bb32_" << be << " = spirv.FConvert %bb16_" << be << " : f16 to f32\n";
        }
        out << "        %bv0_" << bs << " = spirv.CompositeConstruct %bb32_" << bs << "_e0, %bb32_" << bs
            << "_e1, %bb32_" << bs << "_e2, %bb32_" << bs << "_e3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "        %bv1_" << bs << " = spirv.CompositeConstruct %bb32_" << bs << "_e4, %bb32_" << bs
            << "_e5, %bb32_" << bs << "_e6, %bb32_" << bs << "_e7 : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "        %bgrv_" << bs << " = spirv.ShiftRightLogical %bgr0_" << bs << ", %c3 : i32, i32\n";
        for (int t = 0; t < 4; ++t) {
          const int q = batch * 4 + t;
          const std::string qs = std::to_string(q);
          for (int e = 0; e < 8; ++e) {
            out << "        %frw" << e << "_" << qs << " = spirv.Load \"Workgroup\" %l_tp" << t << "_" << e << " : i32\n"
                << "        %frf" << e << "_" << qs << " = spirv.Bitcast %frw" << e << "_" << qs << " : i32 to f32\n";
          }
          out << "        %ffv0_" << qs << " = spirv.CompositeConstruct %frf0_" << qs << ", %frf1_" << qs
              << ", %frf2_" << qs << ", %frf3_" << qs << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
              << "        %ffv1_" << qs << " = spirv.CompositeConstruct %frf4_" << qs << ", %frf5_" << qs
              << ", %frf6_" << qs << ", %frf7_" << qs << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
              << "        %fs0_" << qs << " = spirv.FMul %ffv0_" << qs << ", %alpha_v4 : vector<4xf32>\n"
              << "        %fs1_" << qs << " = spirv.FMul %ffv1_" << qs << ", %alpha_v4 : vector<4xf32>\n"
              << "        %fb0_" << qs << " = spirv.FAdd %fs0_" << qs << ", %bv0_" << bs << " : vector<4xf32>\n"
              << "        %fb1_" << qs << " = spirv.FAdd %fs1_" << qs << ", %bv1_" << bs << " : vector<4xf32>\n"
              << "        %fh0_" << qs << " = spirv.FConvert %fb0_" << qs << " : vector<4xf32> to vector<4xf16>\n"
              << "        %fh1_" << qs << " = spirv.FConvert %fb1_" << qs << " : vector<4xf32> to vector<4xf16>\n"
              << "        %fi0_" << qs << " = spirv.Bitcast %fh0_" << qs << " : vector<4xf16> to vector<2xi32>\n"
              << "        %fi1_" << qs << " = spirv.Bitcast %fh1_" << qs << " : vector<4xf16> to vector<2xi32>\n"
              << "        %fw0_" << qs << " = spirv.CompositeExtract %fi0_" << qs << "[0 : i32] : vector<2xi32>\n"
              << "        %fw1_" << qs << " = spirv.CompositeExtract %fi0_" << qs << "[1 : i32] : vector<2xi32>\n"
              << "        %fw2_" << qs << " = spirv.CompositeExtract %fi1_" << qs << "[0 : i32] : vector<2xi32>\n"
              << "        %fw3_" << qs << " = spirv.CompositeExtract %fi1_" << qs << "[1 : i32] : vector<2xi32>\n"
              << "        %fpk_" << qs << " = spirv.CompositeConstruct %fw0_" << qs << ", %fw1_" << qs
              << ", %fw2_" << qs << ", %fw3_" << qs << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
              << "        %fsc_" << qs << " = spirv.Constant " << sub_cs[q] << " : i32\n"
              << "        %fqc_" << qs << " = spirv.IAdd %ep_c_base, %fsc_" << qs << " : i32\n"
              << "        %fgc_" << qs << " = spirv.IAdd %fqc_" << qs << ", %l_col : i32\n"
              << "        %fgcv_" << qs << " = spirv.IMul %fgc_" << qs << ", %ldc_v : i32\n"
              << "        %fgv_" << qs << " = spirv.IAdd %fgcv_" << qs << ", %bgrv_" << bs << " : i32\n"
              << "        %fgvp_" << qs << " = spirv.AccessChain %pC_v4[%c0, %fgv_" << qs << "] : " << sbV4
              << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
              << "        spirv.Store \"StorageBuffer\" %fgvp_" << qs << ", %fpk_" << qs << " : vector<4xi32>\n";
        }
        out << "        spirv.Branch ^ebd_" << bs << "\n"
            << "      ^ebg_" << bs << ":\n";
      }
      for (int t = 0; t < 4; ++t) {
        const int q = batch * 4 + t;
        const std::string qs = std::to_string(q);
        out << "        %sr_c" << qs << " = spirv.Constant " << sub_rs[q] << " : i32\n"
            << "        %sc_c" << qs << " = spirv.Constant " << sub_cs[q] << " : i32\n"
            << "        %qr_" << qs << " = spirv.IAdd %ep_r_base, %sr_c" << qs << " : i32\n"
            << "        %qc_" << qs << " = spirv.IAdd %ep_c_base, %sc_c" << qs << " : i32\n";
        for (int e = 0; e < 8; ++e) {
          out << "        %rw" << e << "_" << qs << " = spirv.Load \"Workgroup\" %l_tp" << t << "_" << e << " : i32\n"
              << "        %rf" << e << "_" << qs << " = spirv.Bitcast %rw" << e << "_" << qs << " : i32 to f32\n";
        }
        out << "        %gc_" << qs << " = spirv.IAdd %qc_" << qs << ", %l_col : i32\n"
            << "        %gr0_" << qs << " = spirv.IAdd %qr_" << qs << ", %l_r0 : i32\n"
            << "        %cok_" << qs << " = spirv.ULessThan %gc_" << qs << ", %N : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %cok_" << qs << ", ^ecok_" << qs << ", ^ecsk_" << qs << "\n"
            << "        ^ecok_" << qs << ":\n"
            << "          %cldc_" << qs << " = spirv.IMul %gc_" << qs << ", %ldc : i32\n";
        for (int e = 0; e < 8; ++e) {
          const std::string ts = qs + "_" + std::to_string(e);
          out << "          %ec_" << ts << " = spirv.Constant " << e << " : i32\n"
              << "          %gr_" << ts << " = spirv.IAdd %gr0_" << qs << ", %ec_" << ts << " : i32\n"
              << "          %rok_" << ts << " = spirv.ULessThan %gr_" << ts << ", %M : i32\n"
              << "          spirv.mlir.selection {\n"
              << "            spirv.BranchConditional %rok_" << ts << ", ^wr_" << ts << ", ^wd_" << ts << "\n"
              << "          ^wr_" << ts << ":\n"
              << "            %sc_" << ts << " = spirv.FMul %alpha, %rf" << e << "_" << qs << " : f32\n"
              << "            %ci_" << ts << " = spirv.IAdd %gr_" << ts << ", %cldc_" << qs << " : i32\n"
              << "            %cp_" << ts << " = spirv.AccessChain %pC_buf[%c0, %ci_" << ts << "] : "
              << sbF16 << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
              << "            spirv.Store \"Function\" %v_tmp32, %sc_" << ts << " : f32\n"
              << "            spirv.mlir.selection {\n"
              << "              spirv.BranchConditional %has_beta, ^bt_" << ts << ", ^bd_" << ts << "\n"
              << "            ^bt_" << ts << ":\n"
              << "              %old16_" << ts << " = spirv.Load \"StorageBuffer\" %cp_" << ts << " : f16\n"
              << "              %old32_" << ts << " = spirv.FConvert %old16_" << ts << " : f16 to f32\n"
              << "              %bm_" << ts << " = spirv.FMul %beta, %old32_" << ts << " : f32\n"
              << "              %bs_" << ts << " = spirv.FAdd %sc_" << ts << ", %bm_" << ts << " : f32\n"
              << "              spirv.Store \"Function\" %v_tmp32, %bs_" << ts << " : f32\n"
              << "              spirv.Branch ^bd_" << ts << "\n"
              << "            ^bd_" << ts << ":\n"
              << "              spirv.mlir.merge\n"
              << "            }\n"
              << "            %wb_" << ts << " = spirv.Load \"Function\" %v_tmp32 : f32\n";
          if (with_bias) {
            out << "            %bp_" << ts << " = spirv.AccessChain %pBias_buf[%c0, %gr_" << ts << "] : "
                << sbF16 << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
                << "            %b16_" << ts << " = spirv.Load \"StorageBuffer\" %bp_" << ts << " : f16\n"
                << "            %b32_" << ts << " = spirv.FConvert %b16_" << ts << " : f16 to f32\n"
                << "            %fv_" << ts << " = spirv.FAdd %wb_" << ts << ", %b32_" << ts << " : f32\n"
                << "            %o16_" << ts << " = spirv.FConvert %fv_" << ts << " : f32 to f16\n";
          } else {
            out << "            %o16_" << ts << " = spirv.FConvert %wb_" << ts << " : f32 to f16\n";
          }
          out << "            spirv.Store \"StorageBuffer\" %cp_" << ts << ", %o16_" << ts << " : f16\n"
              << "            spirv.Branch ^wd_" << ts << "\n"
              << "          ^wd_" << ts << ":\n"
              << "            spirv.mlir.merge\n"
              << "          }\n";
        }
        out << "          spirv.Branch ^ecsk_" << qs << "\n"
            << "        ^ecsk_" << qs << ":\n"
            << "          spirv.mlir.merge\n"
            << "        }\n";
      }
      if (with_bias) {
        out << "        spirv.Branch ^ebd_" << bs << "\n"
            << "      ^ebd_" << bs << ":\n"
            << "        spirv.mlir.merge\n"
            << "      }\n";
      }
      if (batch == 0) {
        out << "      spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
      }
    }
  };

  if (!with_bias) {
    out << "    spirv.mlir.selection {\n"
        << "      spirv.BranchConditional %ep_fast, ^ep_direct, ^ep_staged\n"
        << "    ^ep_direct:\n"
        << "      %alpha_ne1 = spirv.INotEqual %alpha_u, %c_f32_one : i32\n"
        << "      %ep_r1 = spirv.IAdd %ep_r_base, %c16 : i32\n"
        << "      %ldc16 = spirv.ShiftLeftLogical %ldc, %c4 : i32, i32\n"
        << "      %dc_c0 = spirv.IMul %ep_c_base, %ldc : i32\n"
        << "      %dc_c1 = spirv.IAdd %dc_c0, %ldc16 : i32\n"
        << "      %dc_c2 = spirv.IAdd %dc_c1, %ldc16 : i32\n"
        << "      %dc_c3 = spirv.IAdd %dc_c2, %ldc16 : i32\n";
    const char* const r_bases[2] = {"%ep_r_base", "%ep_r1"};
    const char* const c_offs[4] = {"%dc_c0", "%dc_c1", "%dc_c2", "%dc_c3"};
    auto emit_direct_stores = [&](const char* tag, bool scale_alpha) {
      if (scale_alpha) {
        out << "        %alpha_cm = spirv.CompositeConstruct %alpha : (f32) -> " << cmC << "\n";
      }
      for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 4; ++c) {
          const std::string rc = std::string(tag) + "_" + std::to_string(r) + std::to_string(c);
          const std::string vrc = std::to_string(r) + std::to_string(c);
          out << "        %df_" << rc << " = spirv.Load \"Function\" %v_c" << vrc << " : " << cmC << "\n";
          if (scale_alpha) {
            out << "        %ds_" << rc << " = spirv.FMul %df_" << rc << ", %alpha_cm : " << cmC << "\n"
                << "        %dh_" << rc << " = spirv.FConvert %ds_" << rc << " : " << cmC << " to " << cmH << "\n";
          } else {
            out << "        %dh_" << rc << " = spirv.FConvert %df_" << rc << " : " << cmC << " to " << cmH << "\n";
          }
          out << "        %di_" << rc << " = spirv.IAdd " << r_bases[r] << ", " << c_offs[c] << " : i32\n"
              << "        %dp_" << rc << " = spirv.AccessChain %pC_buf[%c0, %di_" << rc << "] : " << sbF16
              << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
              << "        spirv.KHR.CooperativeMatrixStore %dp_" << rc << ", %dh_" << rc
              << ", %ldc, <ColumnMajor> : !spirv.ptr<f16, StorageBuffer>, " << cmH << ", i32\n";
        }
      }
    };
    out << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %alpha_ne1, ^ep_dir_as, ^ep_dir_a1\n"
        << "      ^ep_dir_as:\n";
    emit_direct_stores("as", true);
    out << "        spirv.Branch ^ep_dir_d\n"
        << "      ^ep_dir_a1:\n";
    emit_direct_stores("a1", false);
    out << "        spirv.Branch ^ep_dir_d\n"
        << "      ^ep_dir_d:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n"
        << "      spirv.Branch ^ep_done\n"
        << "    ^ep_staged:\n";
    emit_staged_epilogue();
    out << "      spirv.Branch ^ep_done\n"
        << "    ^ep_done:\n"
        << "      spirv.mlir.merge\n"
        << "    }\n";
  } else {
    emit_staged_epilogue();
  }
  out << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shA, @shB";
  if (with_bias) {
    out << ", @arg0_v4";
  }
  out << ", @arg1_v4, @arg2_v4";
  for (std::size_t i = 0U; i < total_args; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_general_gemm_f32_bf16_spirv_mlir(const compiler::Kernel& kernel, bool is_bf16,
                                                   bool with_bias, bool batched = false) {
  // 64x64x16 2-Stage Ping-Pong 128-bit vec4/uvec4 4x8 Register-Tiled FP32/BF16 GEMM (single & batched):
  //   C[row, col] = alpha * (op(A) * op(B))[row, col] + (beta != 0 ? beta * C : 0) (+ bias[row])
  // Column-major cuBLAS layout (C[r,c]=arg0[r+c*ldc], A: ta=0 r+k*lda / ta=1 k+r*lda,
  // B: tb=0 k+c*ldb / tb=1 c+k*ldb, bias: arg3[r]).
  // 128 threads (16x8): each thread computes 4 contiguous rows x 8 cols = 32 FP32 accumulators
  // (8 vector<4xf32> registers), fed by 3 ds_load_b128/k-step across fully unrolled K=0..15
  // (512 FMAs / 256 RDNA3 VOPD dual-issue cycles per K=16 step).
  // Total LDS = 17.0 KiB (2 * 16 * 17 vec4 for shA + shB -> 3 WGs/CU = 6 waves/SIMD).
  // Peeled zero-branch K-loops for all 4 (ta,tb) layouts overlap 128-bit global prefetches
  // behind 512 FMAs with 1 workgroup barrier per K=16 step + 4-column L2 tile swizzle.
  const std::size_t b = with_bias ? 4U : 3U;
  const std::size_t total_args = batched ? 16U : (b + 11U);
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbElem =
      is_bf16 ? "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>"
              : "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbInV4 =
      is_bf16
          ? "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>"
          : "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbOutVec =
      is_bf16
          ? "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>"
          : "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
  const char* const inV4Ty = is_bf16 ? "vector<4xi32>" : "vector<4xf32>";
  const char* const outVecTy = is_bf16 ? "vector<2xi32>" : "vector<4xf32>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
  const char* const wgArr = "!spirv.ptr<!spirv.array<544 x vector<4xf32>>, Workgroup>";
  const char* const pWgV4 = "!spirv.ptr<vector<4xf32>, Workgroup>";
  const char* const pWgF32 = "!spirv.ptr<f32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical GLSL450 requires #spirv.vce<v1.6, [Shader"
      << (is_bf16 ? ", Int16, StorageBuffer16BitAccess" : "")
      << "], [SPV_KHR_storage_buffer_storage_class"
      << (is_bf16 ? ", SPV_KHR_16bit_storage" : "") << "]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shA : " << wgArr << "\n"
      << "  spirv.GlobalVariable @shB : " << wgArr << "\n"
      << "  spirv.GlobalVariable @arg0_v bind(0, 0) : " << sbOutVec << "\n"
      << "  spirv.GlobalVariable @arg1_v bind(0, 1) : " << sbInV4 << "\n"
      << "  spirv.GlobalVariable @arg2_v bind(0, 2) : " << sbInV4 << "\n";
  for (std::size_t i = 0U; i < b; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbElem << "\n";
  }
  for (std::size_t i = b; i < total_args; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  for (int j = 0; j < 8; ++j) {
    out << "    %v_c" << j << " = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n";
  }
  out << "    %v_kt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kp = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_stage = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ga0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ga1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_gb0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_gb1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tmp = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c17 = spirv.Constant 17 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c63 = spirv.Constant 63 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c272 = spirv.Constant 272 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_f32_one = spirv.Constant 1065353216 : i32\n"
      << "    %c_hi16 = spirv.ShiftLeftLogical %c_ffff, %c16 : i32, i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n";
  for (int j = 0; j < 8; ++j) {
    out << "    spirv.Store \"Function\" %v_c" << j << ", %z_v4 : vector<4xf32>\n";
  }
  out << "    spirv.Store \"Function\" %v_kt, %c0 : i32\n"
      << "    spirv.Store \"Function\" %v_stage, %c0 : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %bid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %shA_base = spirv.mlir.addressof @shA : " << wgArr << "\n"
      << "    %shB_base = spirv.mlir.addressof @shB : " << wgArr << "\n"
      << "    %pC_buf = spirv.mlir.addressof @arg0 : " << sbElem << "\n"
      << "    %pA_buf = spirv.mlir.addressof @arg1 : " << sbElem << "\n"
      << "    %pB_buf = spirv.mlir.addressof @arg2 : " << sbElem << "\n"
      << "    %pC_v = spirv.mlir.addressof @arg0_v : " << sbOutVec << "\n"
      << "    %pA_v = spirv.mlir.addressof @arg1_v : " << sbInV4 << "\n"
      << "    %pB_v = spirv.mlir.addressof @arg2_v : " << sbInV4 << "\n";
  if (with_bias) {
    out << "    %pBias_buf = spirv.mlir.addressof @arg3 : " << sbElem << "\n";
  }
  auto emit_load_scalar = [&](const char* name, std::size_t arg_idx) {
    out << "    %saddr_" << name << " = spirv.mlir.addressof @arg" << arg_idx << " : " << sbI32 << "\n"
        << "    %sptr_" << name << " = spirv.AccessChain %saddr_" << name << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << name << " = spirv.Load \"StorageBuffer\" %sptr_" << name << " : i32\n";
  };
  emit_load_scalar("ta_u", b + 1U);
  emit_load_scalar("tb_u", b + 2U);
  emit_load_scalar("M", b + 3U);
  emit_load_scalar("N", b + 4U);
  emit_load_scalar("K", b + 5U);
  emit_load_scalar("lda", b + 6U);
  emit_load_scalar("ldb", b + 7U);
  emit_load_scalar("ldc", b + 8U);
  if (batched) {
    emit_load_scalar("stride_a", b + 9U);
    emit_load_scalar("stride_b", b + 10U);
    emit_load_scalar("stride_c", b + 11U);
    emit_load_scalar("alpha_u", b + 12U);
    out << "    %beta_u = spirv.IAdd %c0, %c0 : i32\n";
  } else {
    emit_load_scalar("alpha_u", b + 9U);
    emit_load_scalar("beta_u", b + 10U);
  }
  const char* const in_sh = is_bf16 ? "%c3" : "%c2";
  const char* const in_mask = is_bf16 ? "%c7" : "%c3";
  out << "    %ta = spirv.INotEqual %ta_u, %c0 : i32\n"
      << "    %tb = spirv.INotEqual %tb_u, %c0 : i32\n"
      << "    %alpha = spirv.Bitcast %alpha_u : i32 to f32\n"
      << "    %alpha_v4 = spirv.CompositeConstruct %alpha, %alpha, %alpha, %alpha : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "    %has_beta = spirv.INotEqual %beta_u, %c0 : i32\n"
      << "    %beta = spirv.Bitcast %beta_u : i32 to f32\n"
      << "    %m_p63 = spirv.IAdd %M, %c63 : i32\n"
      << "    %m_tiles = spirv.ShiftRightLogical %m_p63, %c6 : i32, i32\n"
      << "    %n_p63 = spirv.IAdd %N, %c63 : i32\n"
      << "    %n_tiles = spirv.ShiftRightLogical %n_p63, %c6 : i32, i32\n";
  if (batched) {
    out << "    %tiles_pb = spirv.IMul %m_tiles, %n_tiles : i32\n"
        << "    %batch_idx = spirv.UDiv %bid, %tiles_pb : i32\n"
        << "    %bid_swz = spirv.UMod %bid, %tiles_pb : i32\n"
        << "    %a_base = spirv.IMul %batch_idx, %stride_a : i32\n"
        << "    %b_base = spirv.IMul %batch_idx, %stride_b : i32\n"
        << "    %c_base = spirv.IMul %batch_idx, %stride_c : i32\n"
        << "    %a_base_iv = spirv.ShiftRightLogical %a_base, " << in_sh << " : i32, i32\n"
        << "    %b_base_iv = spirv.ShiftRightLogical %b_base, " << in_sh << " : i32, i32\n"
        << "    %c_base_v4 = spirv.ShiftRightLogical %c_base, %c2 : i32, i32\n";
  }
  const char* const bid_swz = batched ? "%bid_swz" : "%bid";
  out // 4-column L2 swizzle (1-to-1 bijection over [0, m_tiles * n_tiles)):
      << "    %wgs_band = spirv.IMul %m_tiles, %c4 : i32\n"
      << "    %band = spirv.UDiv " << bid_swz << ", %wgs_band : i32\n"
      << "    %band_base = spirv.IMul %band, %wgs_band : i32\n"
      << "    %band_rem = spirv.ISub " << bid_swz << ", %band_base : i32\n"
      << "    %band_c0 = spirv.IMul %band, %c4 : i32\n"
      << "    %cols_left = spirv.ISub %n_tiles, %band_c0 : i32\n"
      << "    %cols_lt4 = spirv.ULessThan %cols_left, %c4 : i32\n"
      << "    %cols_band = spirv.Select %cols_lt4, %cols_left, %c4 : i1, i32\n"
      << "    %in_col = spirv.UMod %band_rem, %cols_band : i32\n"
      << "    %tile_m = spirv.UDiv %band_rem, %cols_band : i32\n"
      << "    %tile_n = spirv.IAdd %band_c0, %in_col : i32\n"
      << "    %row0 = spirv.ShiftLeftLogical %tile_m, %c6 : i32, i32\n"
      << "    %col0 = spirv.ShiftLeftLogical %tile_n, %c6 : i32, i32\n"
      << "    %row0_iv = spirv.ShiftRightLogical %row0, " << in_sh << " : i32, i32\n"
      << "    %col0_iv = spirv.ShiftRightLogical %col0, " << in_sh << " : i32, i32\n"
      << "    %lda_iv = spirv.ShiftRightLogical %lda, " << in_sh << " : i32, i32\n"
      << "    %ldb_iv = spirv.ShiftRightLogical %ldb, " << in_sh << " : i32, i32\n"
      << "    %ldc_v4 = spirv.ShiftRightLogical %ldc, %c2 : i32, i32\n"
      << "    %tx = spirv.BitwiseAnd %tid, %c15 : i32\n"
      << "    %ty = spirv.ShiftRightLogical %tid, %c4 : i32, i32\n"
      << "    %ty_hi = spirv.IAdd %ty, %c8 : i32\n"
      << "    %row0_p64 = spirv.IAdd %row0, %c64 : i32\n"
      << "    %full_m = spirv.ULessThanEqual %row0_p64, %M : i32\n"
      << "    %col0_p64 = spirv.IAdd %col0, %c64 : i32\n"
      << "    %full_n = spirv.ULessThanEqual %col0_p64, %N : i32\n"
      << "    %k_ge16 = spirv.UGreaterThanEqual %K, %c16 : i32\n"
      << "    %k_m15 = spirv.BitwiseAnd %K, %c15 : i32\n"
      << "    %k_a16 = spirv.IEqual %k_m15, %c0 : i32\n"
      << "    %lda_m = spirv.BitwiseAnd %lda, " << in_mask << " : i32\n"
      << "    %lda_ok = spirv.IEqual %lda_m, %c0 : i32\n"
      << "    %ldb_m = spirv.BitwiseAnd %ldb, " << in_mask << " : i32\n"
      << "    %ldb_ok = spirv.IEqual %ldb_m, %c0 : i32\n"
      << "    %int0 = spirv.LogicalAnd %full_m, %full_n : i1\n"
      << "    %int1 = spirv.LogicalAnd %k_ge16, %k_a16 : i1\n"
      << "    %int2 = spirv.LogicalAnd %lda_ok, %ldb_ok : i1\n"
      << "    %int01 = spirv.LogicalAnd %int0, %int1 : i1\n";
  if (batched) {
    out << "    %sa_m = spirv.BitwiseAnd %stride_a, " << in_mask << " : i32\n"
        << "    %sa_ok = spirv.IEqual %sa_m, %c0 : i32\n"
        << "    %sb_m = spirv.BitwiseAnd %stride_b, " << in_mask << " : i32\n"
        << "    %sb_ok = spirv.IEqual %sb_m, %c0 : i32\n"
        << "    %sab_ok = spirv.LogicalAnd %sa_ok, %sb_ok : i1\n"
        << "    %int_b = spirv.LogicalAnd %int01, %int2 : i1\n"
        << "    %interior = spirv.LogicalAnd %int_b, %sab_ok : i1\n";
  } else {
    out << "    %interior = spirv.LogicalAnd %int01, %int2 : i1\n";
  }

  // 4x-unrolled K=0..15 4x8 outer-product micro-kernel (3 ds_load_b128 + 32 FMAs per k-step,
  // compact L0 I-cache footprint <= 12 KiB, Wave32 VOPD v_dual_fmac_f32 ready!)
  auto emit_compute_16 = [&](const std::string& pfx, const std::string& s_base) {
    out << "          %ca_" << pfx << " = spirv.IAdd " << s_base << ", %tx : i32\n"
        << "          %cb0_" << pfx << " = spirv.IAdd " << s_base << ", %ty : i32\n"
        << "          %cb1_" << pfx << " = spirv.IAdd " << s_base << ", %ty_hi : i32\n"
        << "          spirv.Store \"Function\" %v_kp, %c0 : i32\n"
        << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^kph_" << pfx << "\n"
        << "          ^kph_" << pfx << ":\n"
        << "            %kp_" << pfx << " = spirv.Load \"Function\" %v_kp : i32\n"
        << "            %kplt_" << pfx << " = spirv.ULessThan %kp_" << pfx << ", %c16 : i32\n"
        << "            spirv.BranchConditional %kplt_" << pfx << ", ^kpb_" << pfx << ", ^kpd_" << pfx << "\n"
        << "          ^kpb_" << pfx << ":\n"
        << "            %kp17_" << pfx << " = spirv.IMul %kp_" << pfx << ", %c17 : i32\n"
        << "            %kpa_" << pfx << " = spirv.IAdd %ca_" << pfx << ", %kp17_" << pfx << " : i32\n"
        << "            %kpb0_" << pfx << " = spirv.IAdd %cb0_" << pfx << ", %kp17_" << pfx << " : i32\n"
        << "            %kpb1_" << pfx << " = spirv.IAdd %cb1_" << pfx << ", %kp17_" << pfx << " : i32\n";
    for (int j = 0; j < 8; ++j) {
      out << "            %lc" << j << "_" << pfx << " = spirv.Load \"Function\" %v_c" << j
          << " : vector<4xf32>\n";
    }
    for (int p = 0; p < 4; ++p) {
      const std::string t = pfx + "_p" + std::to_string(p);
      auto prev = [&](int j) {
        if (p == 0) {
          return std::string("%lc") + std::to_string(j) + "_" + pfx;
        }
        return std::string("%f") + pfx + "_p" + std::to_string(p - 1) + "_" + std::to_string(j);
      };
      if (p == 0) {
        out << "            %pa_" << t << " = spirv.AccessChain %shA_base[%kpa_" << pfx << "] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
            << "            %pb0_" << t << " = spirv.AccessChain %shB_base[%kpb0_" << pfx << "] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
            << "            %pb1_" << t << " = spirv.AccessChain %shB_base[%kpb1_" << pfx << "] : " << wgArr << ", i32 -> " << pWgV4 << "\n";
      } else {
        out << "            %cp_" << t << " = spirv.Constant " << (p * 17) << " : i32\n"
            << "            %ia_" << t << " = spirv.IAdd %kpa_" << pfx << ", %cp_" << t << " : i32\n"
            << "            %ib0_" << t << " = spirv.IAdd %kpb0_" << pfx << ", %cp_" << t << " : i32\n"
            << "            %ib1_" << t << " = spirv.IAdd %kpb1_" << pfx << ", %cp_" << t << " : i32\n"
            << "            %pa_" << t << " = spirv.AccessChain %shA_base[%ia_" << t << "] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
            << "            %pb0_" << t << " = spirv.AccessChain %shB_base[%ib0_" << t << "] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
            << "            %pb1_" << t << " = spirv.AccessChain %shB_base[%ib1_" << t << "] : " << wgArr << ", i32 -> " << pWgV4 << "\n";
      }
      out << "            %av_" << t << " = spirv.Load \"Workgroup\" %pa_" << t << " : vector<4xf32>\n"
          << "            %bv0_" << t << " = spirv.Load \"Workgroup\" %pb0_" << t << " : vector<4xf32>\n"
          << "            %bv1_" << t << " = spirv.Load \"Workgroup\" %pb1_" << t << " : vector<4xf32>\n";
      for (int j = 0; j < 8; ++j) {
        const std::string bv = (j < 4) ? ("%bv0_" + t) : ("%bv1_" + t);
        const std::string bj = "%bs_" + t + "_" + std::to_string(j);
        const std::string bsplat = "%bsp_" + t + "_" + std::to_string(j);
        out << "            " << bj << " = spirv.CompositeExtract " << bv << "[" << (j & 3)
            << " : i32] : vector<4xf32>\n"
            << "            " << bsplat << " = spirv.CompositeConstruct " << bj << ", " << bj << ", "
            << bj << ", " << bj << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "            %f" << t << "_" << j << " = spirv.GL.Fma %av_" << t << ", " << bsplat
            << ", " << prev(j) << " : vector<4xf32>\n";
      }
    }
    for (int j = 0; j < 8; ++j) {
      out << "            spirv.Store \"Function\" %v_c" << j << ", %f" << pfx << "_p3_" << j
          << " : vector<4xf32>\n";
    }
    out << "            %kpn_" << pfx << " = spirv.IAdd %kp_" << pfx << ", %c4 : i32\n"
        << "            spirv.Branch ^kpc_" << pfx << "\n"
        << "          ^kpc_" << pfx << ":\n"
        << "            spirv.Store \"Function\" %v_kp, %kpn_" << pfx << " : i32\n"
        << "            spirv.Branch ^kph_" << pfx << "\n"
        << "          ^kpd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Store 1 prefetched tile (A or B) into shA/shB at dst_base (0 or 272)
  auto emit_store_mat = [&](const std::string& pfx, const std::string& lp, bool is_a,
                            bool k_contig, const std::string& dst_base, const std::string& v0,
                            const std::string& v1) {
    const char* const sh_var = is_a ? "%shA_base" : "%shB_base";
    const char* const s_pfx = is_a ? "sa" : "sb";
    if (!is_bf16) {
      if (!k_contig) {
        // Direct vec4 ds_store_b128 (zero transpose!)
        out << "          %o0_" << pfx << " = spirv.IAdd " << dst_base << ", %" << lp << "_" << s_pfx << "0 : i32\n"
            << "          %o1_" << pfx << " = spirv.IAdd " << dst_base << ", %" << lp << "_" << s_pfx << "1 : i32\n"
            << "          %p0_" << pfx << " = spirv.AccessChain " << sh_var << "[%o0_" << pfx << "] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
            << "          %p1_" << pfx << " = spirv.AccessChain " << sh_var << "[%o1_" << pfx << "] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
            << "          spirv.Store \"Workgroup\" %p0_" << pfx << ", " << v0 << " : vector<4xf32>\n"
            << "          spirv.Store \"Workgroup\" %p1_" << pfx << ", " << v1 << " : vector<4xf32>\n";
      } else {
        // Scatter 4 f32 along K (stride 17 vec4) into fixed component rc
        const std::string rc = "%" + lp + "_" + s_pfx + "_c";
        out << "          %o0_" << pfx << " = spirv.IAdd " << dst_base << ", %" << lp << "_" << s_pfx << "0 : i32\n"
            << "          %o1_" << pfx << " = spirv.IAdd " << dst_base << ", %" << lp << "_" << s_pfx << "1 : i32\n";
        for (int e = 0; e < 4; ++e) {
          const std::string et = pfx + "_e" + std::to_string(e);
          out << "          %e0_" << et << " = spirv.CompositeExtract " << v0 << "[" << e << " : i32] : vector<4xf32>\n"
              << "          %e1_" << et << " = spirv.CompositeExtract " << v1 << "[" << e << " : i32] : vector<4xf32>\n";
          if (e == 0) {
            out << "          %p0_" << et << " = spirv.AccessChain " << sh_var << "[%o0_" << pfx << ", " << rc << "] : " << wgArr << ", i32, i32 -> " << pWgF32 << "\n"
                << "          %p1_" << et << " = spirv.AccessChain " << sh_var << "[%o1_" << pfx << ", " << rc << "] : " << wgArr << ", i32, i32 -> " << pWgF32 << "\n";
          } else {
            out << "          %ce_" << et << " = spirv.Constant " << (e * 17) << " : i32\n"
                << "          %i0_" << et << " = spirv.IAdd %o0_" << pfx << ", %ce_" << et << " : i32\n"
                << "          %i1_" << et << " = spirv.IAdd %o1_" << pfx << ", %ce_" << et << " : i32\n"
                << "          %p0_" << et << " = spirv.AccessChain " << sh_var << "[%i0_" << et << ", " << rc << "] : " << wgArr << ", i32, i32 -> " << pWgF32 << "\n"
                << "          %p1_" << et << " = spirv.AccessChain " << sh_var << "[%i1_" << et << ", " << rc << "] : " << wgArr << ", i32, i32 -> " << pWgF32 << "\n";
          }
          out << "          spirv.Store \"Workgroup\" %p0_" << et << ", %e0_" << et << " : f32\n"
              << "          spirv.Store \"Workgroup\" %p1_" << et << ", %e1_" << et << " : f32\n";
        }
      }
    } else {
      // BF16: unpack 1 uvec4 (4 i32 = 8 bf16) -> 8 f32
      for (int q = 0; q < 4; ++q) {
        const std::string qt = pfx + "_q" + std::to_string(q);
        out << "          %w_" << qt << " = spirv.CompositeExtract " << v0 << "[" << q << " : i32] : vector<4xi32>\n"
            << "          %lo_" << qt << " = spirv.ShiftLeftLogical %w_" << qt << ", %c16 : i32, i32\n"
            << "          %hi_" << qt << " = spirv.BitwiseAnd %w_" << qt << ", %c_hi16 : i32\n"
            << "          %f_" << pfx << "_" << (q * 2) << " = spirv.Bitcast %lo_" << qt << " : i32 to f32\n"
            << "          %f_" << pfx << "_" << (q * 2 + 1) << " = spirv.Bitcast %hi_" << qt << " : i32 to f32\n";
      }
      if (!k_contig) {
        out << "          %fv0_" << pfx << " = spirv.CompositeConstruct %f_" << pfx << "_0, %f_" << pfx << "_1, %f_" << pfx << "_2, %f_" << pfx << "_3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "          %fv1_" << pfx << " = spirv.CompositeConstruct %f_" << pfx << "_4, %f_" << pfx << "_5, %f_" << pfx << "_6, %f_" << pfx << "_7 : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "          %o0_" << pfx << " = spirv.IAdd " << dst_base << ", %" << lp << "_" << s_pfx << "0 : i32\n"
            << "          %o1_" << pfx << " = spirv.IAdd %o0_" << pfx << ", %c1 : i32\n"
            << "          %p0_" << pfx << " = spirv.AccessChain " << sh_var << "[%o0_" << pfx << "] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
            << "          %p1_" << pfx << " = spirv.AccessChain " << sh_var << "[%o1_" << pfx << "] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
            << "          spirv.Store \"Workgroup\" %p0_" << pfx << ", %fv0_" << pfx << " : vector<4xf32>\n"
            << "          spirv.Store \"Workgroup\" %p1_" << pfx << ", %fv1_" << pfx << " : vector<4xf32>\n";
      } else {
        const std::string rc = "%" + lp + "_" + s_pfx + "_c";
        out << "          %o0_" << pfx << " = spirv.IAdd " << dst_base << ", %" << lp << "_" << s_pfx << "0 : i32\n";
        for (int e = 0; e < 8; ++e) {
          const std::string et = pfx + "_be" + std::to_string(e);
          if (e == 0) {
            out << "          %bp_" << et << " = spirv.AccessChain " << sh_var << "[%o0_" << pfx << ", " << rc << "] : " << wgArr << ", i32, i32 -> " << pWgF32 << "\n";
          } else {
            out << "          %bce_" << et << " = spirv.Constant " << (e * 17) << " : i32\n"
                << "          %bi_" << et << " = spirv.IAdd %o0_" << pfx << ", %bce_" << et << " : i32\n"
                << "          %bp_" << et << " = spirv.AccessChain " << sh_var << "[%bi_" << et << ", " << rc << "] : " << wgArr << ", i32, i32 -> " << pWgF32 << "\n";
          }
          out << "          spirv.Store \"Workgroup\" %bp_" << et << ", %f_" << pfx << "_" << e << " : f32\n";
        }
      }
    }
  };

  auto emit_fast_loop = [&](const std::string& lp, bool is_ta, bool is_tb) {
    // Setup A global & shared indices
    if (!is_bf16) {
      if (!is_ta) {
        out << "        %" << lp << "_arv = spirv.BitwiseAnd %tid, %c15 : i32\n"
            << "        %" << lp << "_ak0 = spirv.ShiftRightLogical %tid, %c4 : i32, i32\n"
            << "        %" << lp << "_ak1 = spirv.IAdd %" << lp << "_ak0, %c8 : i32\n"
            << "        %" << lp << "_agr = spirv.IAdd %row0_iv, %" << lp << "_arv : i32\n"
            << "        %" << lp << "_ago0 = spirv.IMul %" << lp << "_ak0, %lda_iv : i32\n"
            << "        %" << lp << "_ago1 = spirv.IMul %" << lp << "_ak1, %lda_iv : i32\n"
            << "        %" << lp << "_ga0 = spirv.IAdd %" << lp << "_ago0, %" << lp << "_agr : i32\n"
            << "        %" << lp << "_ga1 = spirv.IAdd %" << lp << "_ago1, %" << lp << "_agr : i32\n"
            << "        %" << lp << "_aso0 = spirv.IMul %" << lp << "_ak0, %c17 : i32\n"
            << "        %" << lp << "_aso1 = spirv.IMul %" << lp << "_ak1, %c17 : i32\n"
            << "        %" << lp << "_sa0 = spirv.IAdd %" << lp << "_aso0, %" << lp << "_arv : i32\n"
            << "        %" << lp << "_sa1 = spirv.IAdd %" << lp << "_aso1, %" << lp << "_arv : i32\n"
            << "        %" << lp << "_gastep = spirv.IMul %c16, %lda_iv : i32\n";
      } else {
        out << "        %" << lp << "_ar0 = spirv.ShiftRightLogical %tid, %c2 : i32, i32\n"
            << "        %" << lp << "_ar1 = spirv.IAdd %" << lp << "_ar0, %c32 : i32\n"
            << "        %" << lp << "_akv = spirv.BitwiseAnd %tid, %c3 : i32\n"
            << "        %" << lp << "_ak4 = spirv.ShiftLeftLogical %" << lp << "_akv, %c2 : i32, i32\n"
            << "        %" << lp << "_agr0 = spirv.IAdd %row0, %" << lp << "_ar0 : i32\n"
            << "        %" << lp << "_agr1 = spirv.IAdd %row0, %" << lp << "_ar1 : i32\n"
            << "        %" << lp << "_ago0 = spirv.IMul %" << lp << "_agr0, %lda_iv : i32\n"
            << "        %" << lp << "_ago1 = spirv.IMul %" << lp << "_agr1, %lda_iv : i32\n"
            << "        %" << lp << "_ga0 = spirv.IAdd %" << lp << "_ago0, %" << lp << "_akv : i32\n"
            << "        %" << lp << "_ga1 = spirv.IAdd %" << lp << "_ago1, %" << lp << "_akv : i32\n"
            << "        %" << lp << "_ar0v = spirv.ShiftRightLogical %" << lp << "_ar0, %c2 : i32, i32\n"
            << "        %" << lp << "_ar1v = spirv.IAdd %" << lp << "_ar0v, %c8 : i32\n"
            << "        %" << lp << "_sa_c = spirv.BitwiseAnd %" << lp << "_ar0, %c3 : i32\n"
            << "        %" << lp << "_ak17 = spirv.IMul %" << lp << "_ak4, %c17 : i32\n"
            << "        %" << lp << "_sa0 = spirv.IAdd %" << lp << "_ak17, %" << lp << "_ar0v : i32\n"
            << "        %" << lp << "_sa1 = spirv.IAdd %" << lp << "_ak17, %" << lp << "_ar1v : i32\n"
            << "        %" << lp << "_gastep = spirv.IAdd %c4, %c0 : i32\n";
      }
      if (!is_tb) {
        out << "        %" << lp << "_bc0 = spirv.ShiftRightLogical %tid, %c2 : i32, i32\n"
            << "        %" << lp << "_bc1 = spirv.IAdd %" << lp << "_bc0, %c32 : i32\n"
            << "        %" << lp << "_bkv = spirv.BitwiseAnd %tid, %c3 : i32\n"
            << "        %" << lp << "_bk4 = spirv.ShiftLeftLogical %" << lp << "_bkv, %c2 : i32, i32\n"
            << "        %" << lp << "_bgc0 = spirv.IAdd %col0, %" << lp << "_bc0 : i32\n"
            << "        %" << lp << "_bgc1 = spirv.IAdd %col0, %" << lp << "_bc1 : i32\n"
            << "        %" << lp << "_bgo0 = spirv.IMul %" << lp << "_bgc0, %ldb_iv : i32\n"
            << "        %" << lp << "_bgo1 = spirv.IMul %" << lp << "_bgc1, %ldb_iv : i32\n"
            << "        %" << lp << "_gb0 = spirv.IAdd %" << lp << "_bgo0, %" << lp << "_bkv : i32\n"
            << "        %" << lp << "_gb1 = spirv.IAdd %" << lp << "_bgo1, %" << lp << "_bkv : i32\n"
            << "        %" << lp << "_bc0v = spirv.ShiftRightLogical %" << lp << "_bc0, %c2 : i32, i32\n"
            << "        %" << lp << "_bc1v = spirv.IAdd %" << lp << "_bc0v, %c8 : i32\n"
            << "        %" << lp << "_sb_c = spirv.BitwiseAnd %" << lp << "_bc0, %c3 : i32\n"
            << "        %" << lp << "_bk17 = spirv.IMul %" << lp << "_bk4, %c17 : i32\n"
            << "        %" << lp << "_sb0 = spirv.IAdd %" << lp << "_bk17, %" << lp << "_bc0v : i32\n"
            << "        %" << lp << "_sb1 = spirv.IAdd %" << lp << "_bk17, %" << lp << "_bc1v : i32\n"
            << "        %" << lp << "_gbstep = spirv.IAdd %c4, %c0 : i32\n";
      } else {
        out << "        %" << lp << "_bcv = spirv.BitwiseAnd %tid, %c15 : i32\n"
            << "        %" << lp << "_bk0 = spirv.ShiftRightLogical %tid, %c4 : i32, i32\n"
            << "        %" << lp << "_bk1 = spirv.IAdd %" << lp << "_bk0, %c8 : i32\n"
            << "        %" << lp << "_bgc = spirv.IAdd %col0_iv, %" << lp << "_bcv : i32\n"
            << "        %" << lp << "_bgo0 = spirv.IMul %" << lp << "_bk0, %ldb_iv : i32\n"
            << "        %" << lp << "_bgo1 = spirv.IMul %" << lp << "_bk1, %ldb_iv : i32\n"
            << "        %" << lp << "_gb0 = spirv.IAdd %" << lp << "_bgo0, %" << lp << "_bgc : i32\n"
            << "        %" << lp << "_gb1 = spirv.IAdd %" << lp << "_bgo1, %" << lp << "_bgc : i32\n"
            << "        %" << lp << "_bso0 = spirv.IMul %" << lp << "_bk0, %c17 : i32\n"
            << "        %" << lp << "_bso1 = spirv.IMul %" << lp << "_bk1, %c17 : i32\n"
            << "        %" << lp << "_sb0 = spirv.IAdd %" << lp << "_bso0, %" << lp << "_bcv : i32\n"
            << "        %" << lp << "_sb1 = spirv.IAdd %" << lp << "_bso1, %" << lp << "_bcv : i32\n"
            << "        %" << lp << "_gbstep = spirv.IMul %c16, %ldb_iv : i32\n";
      }
    } else {
      // BF16: ONLY 1 uvec4 load per matrix per thread!
      if (!is_ta) {
        out << "        %" << lp << "_arv = spirv.BitwiseAnd %tid, %c7 : i32\n"
            << "        %" << lp << "_ak0 = spirv.ShiftRightLogical %tid, %c3 : i32, i32\n"
            << "        %" << lp << "_agr = spirv.IAdd %row0_iv, %" << lp << "_arv : i32\n"
            << "        %" << lp << "_ago0 = spirv.IMul %" << lp << "_ak0, %lda_iv : i32\n"
            << "        %" << lp << "_ga0 = spirv.IAdd %" << lp << "_ago0, %" << lp << "_agr : i32\n"
            << "        %" << lp << "_arv2 = spirv.ShiftLeftLogical %" << lp << "_arv, %c1 : i32, i32\n"
            << "        %" << lp << "_aso0 = spirv.IMul %" << lp << "_ak0, %c17 : i32\n"
            << "        %" << lp << "_sa0 = spirv.IAdd %" << lp << "_aso0, %" << lp << "_arv2 : i32\n"
            << "        %" << lp << "_gastep = spirv.IMul %c16, %lda_iv : i32\n";
      } else {
        out << "        %" << lp << "_ar0 = spirv.ShiftRightLogical %tid, %c1 : i32, i32\n"
            << "        %" << lp << "_akv = spirv.BitwiseAnd %tid, %c1 : i32\n"
            << "        %" << lp << "_ak8 = spirv.ShiftLeftLogical %" << lp << "_akv, %c3 : i32, i32\n"
            << "        %" << lp << "_agr0 = spirv.IAdd %row0, %" << lp << "_ar0 : i32\n"
            << "        %" << lp << "_ago0 = spirv.IMul %" << lp << "_agr0, %lda_iv : i32\n"
            << "        %" << lp << "_ga0 = spirv.IAdd %" << lp << "_ago0, %" << lp << "_akv : i32\n"
            << "        %" << lp << "_ar0v = spirv.ShiftRightLogical %" << lp << "_ar0, %c2 : i32, i32\n"
            << "        %" << lp << "_sa_c = spirv.BitwiseAnd %" << lp << "_ar0, %c3 : i32\n"
            << "        %" << lp << "_ak17 = spirv.IMul %" << lp << "_ak8, %c17 : i32\n"
            << "        %" << lp << "_sa0 = spirv.IAdd %" << lp << "_ak17, %" << lp << "_ar0v : i32\n"
            << "        %" << lp << "_gastep = spirv.IAdd %c2, %c0 : i32\n";
      }
      if (!is_tb) {
        out << "        %" << lp << "_bc0 = spirv.ShiftRightLogical %tid, %c1 : i32, i32\n"
            << "        %" << lp << "_bkv = spirv.BitwiseAnd %tid, %c1 : i32\n"
            << "        %" << lp << "_bk8 = spirv.ShiftLeftLogical %" << lp << "_bkv, %c3 : i32, i32\n"
            << "        %" << lp << "_bgc0 = spirv.IAdd %col0, %" << lp << "_bc0 : i32\n"
            << "        %" << lp << "_bgo0 = spirv.IMul %" << lp << "_bgc0, %ldb_iv : i32\n"
            << "        %" << lp << "_gb0 = spirv.IAdd %" << lp << "_bgo0, %" << lp << "_bkv : i32\n"
            << "        %" << lp << "_bc0v = spirv.ShiftRightLogical %" << lp << "_bc0, %c2 : i32, i32\n"
            << "        %" << lp << "_sb_c = spirv.BitwiseAnd %" << lp << "_bc0, %c3 : i32\n"
            << "        %" << lp << "_bk17 = spirv.IMul %" << lp << "_bk8, %c17 : i32\n"
            << "        %" << lp << "_sb0 = spirv.IAdd %" << lp << "_bk17, %" << lp << "_bc0v : i32\n"
            << "        %" << lp << "_gbstep = spirv.IAdd %c2, %c0 : i32\n";
      } else {
        out << "        %" << lp << "_bcv = spirv.BitwiseAnd %tid, %c7 : i32\n"
            << "        %" << lp << "_bk0 = spirv.ShiftRightLogical %tid, %c3 : i32, i32\n"
            << "        %" << lp << "_bgc = spirv.IAdd %col0_iv, %" << lp << "_bcv : i32\n"
            << "        %" << lp << "_bgo0 = spirv.IMul %" << lp << "_bk0, %ldb_iv : i32\n"
            << "        %" << lp << "_gb0 = spirv.IAdd %" << lp << "_bgo0, %" << lp << "_bgc : i32\n"
            << "        %" << lp << "_bcv2 = spirv.ShiftLeftLogical %" << lp << "_bcv, %c1 : i32, i32\n"
            << "        %" << lp << "_bso0 = spirv.IMul %" << lp << "_bk0, %c17 : i32\n"
            << "        %" << lp << "_sb0 = spirv.IAdd %" << lp << "_bso0, %" << lp << "_bcv2 : i32\n"
            << "        %" << lp << "_gbstep = spirv.IMul %c16, %ldb_iv : i32\n";
      }
    }
    // Prologue: load tile 0 into Stage 0 (with batch offset when batched)
    const std::string ga0_f = batched ? ("%" + lp + "_ga0_b") : ("%" + lp + "_ga0");
    const std::string gb0_f = batched ? ("%" + lp + "_gb0_b") : ("%" + lp + "_gb0");
    const std::string ga1_f = batched ? ("%" + lp + "_ga1_b") : ("%" + lp + "_ga1");
    const std::string gb1_f = batched ? ("%" + lp + "_gb1_b") : ("%" + lp + "_gb1");
    if (batched) {
      out << "        " << ga0_f << " = spirv.IAdd %a_base_iv, %" << lp << "_ga0 : i32\n"
          << "        " << gb0_f << " = spirv.IAdd %b_base_iv, %" << lp << "_gb0 : i32\n";
      if (!is_bf16) {
        out << "        " << ga1_f << " = spirv.IAdd %a_base_iv, %" << lp << "_ga1 : i32\n"
            << "        " << gb1_f << " = spirv.IAdd %b_base_iv, %" << lp << "_gb1 : i32\n";
      }
    }
    out << "        spirv.Store \"Function\" %v_ga0, " << ga0_f << " : i32\n"
        << "        spirv.Store \"Function\" %v_gb0, " << gb0_f << " : i32\n"
        << "        %" << lp << "_p0_ap0 = spirv.AccessChain %pA_v[%c0, " << ga0_f << "] : " << sbInV4 << ", i32, i32 -> !spirv.ptr<" << inV4Ty << ", StorageBuffer>\n"
        << "        %" << lp << "_p0_bp0 = spirv.AccessChain %pB_v[%c0, " << gb0_f << "] : " << sbInV4 << ", i32, i32 -> !spirv.ptr<" << inV4Ty << ", StorageBuffer>\n"
        << "        %" << lp << "_p0_av0 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_ap0 : " << inV4Ty << "\n"
        << "        %" << lp << "_p0_bv0 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_bp0 : " << inV4Ty << "\n";
    if (!is_bf16) {
      out << "        spirv.Store \"Function\" %v_ga1, " << ga1_f << " : i32\n"
          << "        spirv.Store \"Function\" %v_gb1, " << gb1_f << " : i32\n"
          << "        %" << lp << "_p0_ap1 = spirv.AccessChain %pA_v[%c0, " << ga1_f << "] : " << sbInV4 << ", i32, i32 -> !spirv.ptr<" << inV4Ty << ", StorageBuffer>\n"
          << "        %" << lp << "_p0_bp1 = spirv.AccessChain %pB_v[%c0, " << gb1_f << "] : " << sbInV4 << ", i32, i32 -> !spirv.ptr<" << inV4Ty << ", StorageBuffer>\n"
          << "        %" << lp << "_p0_av1 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_ap1 : " << inV4Ty << "\n"
          << "        %" << lp << "_p0_bv1 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_bp1 : " << inV4Ty << "\n";
    }
    emit_store_mat(lp + "_p0a", lp, true, is_ta, "%c0", "%" + lp + "_p0_av0", "%" + lp + "_p0_av1");
    emit_store_mat(lp + "_p0b", lp, false, !is_tb, "%c0", "%" + lp + "_p0_bv0", "%" + lp + "_p0_bv1");
    out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "        spirv.Store \"Function\" %v_kt, %c16 : i32\n"
        << "        spirv.Store \"Function\" %v_stage, %c0 : i32\n"
        // Peeled zero-branch main ping-pong K-loop: kt_next = 16, 32, ..., K-16
        << "        spirv.mlir.loop {\n"
        << "          spirv.Branch ^" << lp << "_hdr\n"
        << "        ^" << lp << "_hdr:\n"
        << "          %" << lp << "_ktn = spirv.Load \"Function\" %v_kt : i32\n"
        << "          %" << lp << "_klt = spirv.ULessThan %" << lp << "_ktn, %K : i32\n"
        << "          spirv.BranchConditional %" << lp << "_klt, ^" << lp << "_body, ^" << lp << "_done\n"
        << "        ^" << lp << "_body:\n"
        << "          %" << lp << "_oga0 = spirv.Load \"Function\" %v_ga0 : i32\n"
        << "          %" << lp << "_ogb0 = spirv.Load \"Function\" %v_gb0 : i32\n"
        << "          %" << lp << "_nga0 = spirv.IAdd %" << lp << "_oga0, %" << lp << "_gastep : i32\n"
        << "          %" << lp << "_ngb0 = spirv.IAdd %" << lp << "_ogb0, %" << lp << "_gbstep : i32\n"
        << "          spirv.Store \"Function\" %v_ga0, %" << lp << "_nga0 : i32\n"
        << "          spirv.Store \"Function\" %v_gb0, %" << lp << "_ngb0 : i32\n"
        << "          %" << lp << "_pap0 = spirv.AccessChain %pA_v[%c0, %" << lp << "_nga0] : " << sbInV4 << ", i32, i32 -> !spirv.ptr<" << inV4Ty << ", StorageBuffer>\n"
        << "          %" << lp << "_pbp0 = spirv.AccessChain %pB_v[%c0, %" << lp << "_ngb0] : " << sbInV4 << ", i32, i32 -> !spirv.ptr<" << inV4Ty << ", StorageBuffer>\n"
        << "          %" << lp << "_pa0 = spirv.Load \"StorageBuffer\" %" << lp << "_pap0 : " << inV4Ty << "\n"
        << "          %" << lp << "_pb0 = spirv.Load \"StorageBuffer\" %" << lp << "_pbp0 : " << inV4Ty << "\n";
    if (!is_bf16) {
      out << "          %" << lp << "_oga1 = spirv.Load \"Function\" %v_ga1 : i32\n"
          << "          %" << lp << "_ogb1 = spirv.Load \"Function\" %v_gb1 : i32\n"
          << "          %" << lp << "_nga1 = spirv.IAdd %" << lp << "_oga1, %" << lp << "_gastep : i32\n"
          << "          %" << lp << "_ngb1 = spirv.IAdd %" << lp << "_ogb1, %" << lp << "_gbstep : i32\n"
          << "          spirv.Store \"Function\" %v_ga1, %" << lp << "_nga1 : i32\n"
          << "          spirv.Store \"Function\" %v_gb1, %" << lp << "_ngb1 : i32\n"
          << "          %" << lp << "_pap1 = spirv.AccessChain %pA_v[%c0, %" << lp << "_nga1] : " << sbInV4 << ", i32, i32 -> !spirv.ptr<" << inV4Ty << ", StorageBuffer>\n"
          << "          %" << lp << "_pbp1 = spirv.AccessChain %pB_v[%c0, %" << lp << "_ngb1] : " << sbInV4 << ", i32, i32 -> !spirv.ptr<" << inV4Ty << ", StorageBuffer>\n"
          << "          %" << lp << "_pa1 = spirv.Load \"StorageBuffer\" %" << lp << "_pap1 : " << inV4Ty << "\n"
          << "          %" << lp << "_pb1 = spirv.Load \"StorageBuffer\" %" << lp << "_pbp1 : " << inV4Ty << "\n";
    }
    out << "          %" << lp << "_fst = spirv.Load \"Function\" %v_stage : i32\n"
        << "          %" << lp << "_cb = spirv.IMul %" << lp << "_fst, %c272 : i32\n";
    emit_compute_16(lp + "_m", "%" + lp + "_cb");
    out << "          %" << lp << "_nst = spirv.BitwiseXor %" << lp << "_fst, %c1 : i32\n"
        << "          %" << lp << "_nb = spirv.IMul %" << lp << "_nst, %c272 : i32\n";
    emit_store_mat(lp + "_la", lp, true, is_ta, "%" + lp + "_nb", "%" + lp + "_pa0", "%" + lp + "_pa1");
    emit_store_mat(lp + "_lb", lp, false, !is_tb, "%" + lp + "_nb", "%" + lp + "_pb0", "%" + lp + "_pb1");
    out << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "          spirv.Store \"Function\" %v_stage, %" << lp << "_nst : i32\n"
        << "          %" << lp << "_kt_inc = spirv.IAdd %" << lp << "_ktn, %c16 : i32\n"
        << "          spirv.Branch ^" << lp << "_cont\n"
        << "        ^" << lp << "_cont:\n"
        << "          spirv.Store \"Function\" %v_kt, %" << lp << "_kt_inc : i32\n"
        << "          spirv.Branch ^" << lp << "_hdr\n"
        << "        ^" << lp << "_done:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %" << lp << "_est = spirv.Load \"Function\" %v_stage : i32\n"
        << "        %" << lp << "_eb = spirv.IMul %" << lp << "_est, %c272 : i32\n";
    emit_compute_16(lp + "_e", "%" + lp + "_eb");
  };

  auto emit_load_elem_f32 = [&](const std::string& dst, const char* buf, const std::string& idx) {
    if (is_bf16) {
      out << "            " << dst << "_p = spirv.AccessChain " << buf << "[%c0, " << idx << "] : " << sbElem << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "            " << dst << "_16 = spirv.Load \"StorageBuffer\" " << dst << "_p : i16\n"
          << "            " << dst << "_u = spirv.UConvert " << dst << "_16 : i16 to i32\n"
          << "            " << dst << "_sh = spirv.ShiftLeftLogical " << dst << "_u, %c16 : i32, i32\n"
          << "            " << dst << " = spirv.Bitcast " << dst << "_sh : i32 to f32\n";
    } else {
      out << "            " << dst << "_p = spirv.AccessChain " << buf << "[%c0, " << idx << "] : " << sbElem << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "            " << dst << " = spirv.Load \"StorageBuffer\" " << dst << "_p : f32\n";
    }
  };
  auto emit_f32_to_bf16_u32 = [&](const std::string& dst, const std::string& val) {
    out << "          " << dst << "_raw = spirv.Bitcast " << val << " : f32 to i32\n"
        << "          " << dst << "_sh = spirv.ShiftRightLogical " << dst << "_raw, %c16 : i32, i32\n"
        << "          " << dst << "_lsb = spirv.BitwiseAnd " << dst << "_sh, %c1 : i32\n"
        << "          " << dst << "_bias = spirv.IAdd " << dst << "_lsb, %c_7fff : i32\n"
        << "          " << dst << "_sum = spirv.IAdd " << dst << "_raw, " << dst << "_bias : i32\n"
        << "          " << dst << " = spirv.ShiftRightLogical " << dst << "_sum, %c16 : i32, i32\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %interior, ^path_fast, ^path_edge\n"
      << "    ^path_fast:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %ta, ^pf_ta1, ^pf_ta0\n"
      << "      ^pf_ta1:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tb, ^pf_tt, ^pf_tn\n"
      << "        ^pf_tt:\n";
  emit_fast_loop("tt", true, true);
  out << "          spirv.Branch ^pf_ta1_d\n"
      << "        ^pf_tn:\n";
  emit_fast_loop("tn", true, false);
  out << "          spirv.Branch ^pf_ta1_d\n"
      << "        ^pf_ta1_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pf_d\n"
      << "      ^pf_ta0:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tb, ^pf_nt, ^pf_nn\n"
      << "        ^pf_nt:\n";
  emit_fast_loop("nt", false, true);
  out << "          spirv.Branch ^pf_ta0_d\n"
      << "        ^pf_nn:\n";
  emit_fast_loop("nn", false, false);
  out << "          spirv.Branch ^pf_ta0_d\n"
      << "        ^pf_ta0_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pf_d\n"
      << "      ^pf_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^path_done\n"
      // General edge/unaligned path: 128 threads load 64x16 A & 16x64 B into stage 0
      << "    ^path_edge:\n"
      << "      %er_blk = spirv.BitwiseAnd %tid, %c15 : i32\n"
      << "      %er4 = spirv.ShiftLeftLogical %er_blk, %c2 : i32, i32\n"
      << "      %ek0 = spirv.ShiftRightLogical %tid, %c4 : i32, i32\n"
      << "      %ek1 = spirv.IAdd %ek0, %c8 : i32\n"
      << "      %es0_b = spirv.IMul %ek0, %c17 : i32\n"
      << "      %es1_b = spirv.IMul %ek1, %c17 : i32\n"
      << "      %es0 = spirv.IAdd %es0_b, %er_blk : i32\n"
      << "      %es1 = spirv.IAdd %es1_b, %er_blk : i32\n"
      << "      %esa0 = spirv.AccessChain %shA_base[%es0] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
      << "      %esa1 = spirv.AccessChain %shA_base[%es1] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
      << "      %esb0 = spirv.AccessChain %shB_base[%es0] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
      << "      %esb1 = spirv.AccessChain %shB_base[%es1] : " << wgArr << ", i32 -> " << pWgV4 << "\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^ehdr\n"
      << "      ^ehdr:\n"
      << "        %ekt = spirv.Load \"Function\" %v_kt : i32\n"
      << "        %ekt_lt = spirv.ULessThan %ekt, %K : i32\n"
      << "        spirv.BranchConditional %ekt_lt, ^ebody, ^emerge\n"
      << "      ^ebody:\n"
      << "        %ekt_n = spirv.IAdd %ekt, %c16 : i32\n"
      << "        %egk0 = spirv.IAdd %ekt, %ek0 : i32\n"
      << "        %egk1 = spirv.IAdd %ekt, %ek1 : i32\n";

  auto emit_edge_load_v4 = [&](const char* pfx, const char* buf, const char* rc_base,
                               const char* rc_lim, const char* gk, const char* ld,
                               const char* k_contig_flag, bool invert_flag, const char* sh_ptr,
                               const char* batch_base) {
    out << "        %kok_" << pfx << " = spirv.ULessThan " << gk << ", %K : i32\n"
        << "        %gkld_" << pfx << " = spirv.IMul " << gk << ", " << ld << " : i32\n";
    for (int e = 0; e < 4; ++e) {
      const std::string et = std::string(pfx) + "_e" + std::to_string(e);
      out << "        %ce_" << et << " = spirv.Constant " << e << " : i32\n"
          << "        %rce_" << et << " = spirv.IAdd %er4, %ce_" << et << " : i32\n"
          << "        %grc_" << et << " = spirv.IAdd " << rc_base << ", %rce_" << et << " : i32\n"
          << "        %rok_" << et << " = spirv.ULessThan %grc_" << et << ", " << rc_lim << " : i32\n"
          << "        %ok_" << et << " = spirv.LogicalAnd %rok_" << et << ", %kok_" << pfx << " : i1\n"
          << "        spirv.Store \"Function\" %v_tmp, %z_f : f32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %ok_" << et << ", ^eld_" << et << ", ^esk_" << et << "\n"
          << "        ^eld_" << et << ":\n"
          << "          %rcld_" << et << " = spirv.IMul %grc_" << et << ", " << ld << " : i32\n"
          << "          %akc_" << et << " = spirv.IAdd %rcld_" << et << ", " << gk << " : i32\n"
          << "          %aks_" << et << " = spirv.IAdd %grc_" << et << ", %gkld_" << pfx << " : i32\n"
          << "          %ga_" << et << " = spirv.Select " << k_contig_flag << ", "
          << (invert_flag ? ("%aks_" + et + ", %akc_" + et) : ("%akc_" + et + ", %aks_" + et))
          << " : i1, i32\n";
      std::string ga_final = "%ga_" + et;
      if (batch_base != nullptr) {
        out << "          %gab_" << et << " = spirv.IAdd " << batch_base << ", %ga_" << et << " : i32\n";
        ga_final = "%gab_" + et;
      }
      emit_load_elem_f32("%ev_" + et, buf, ga_final);
      out << "          spirv.Store \"Function\" %v_tmp, %ev_" << et << " : f32\n"
          << "          spirv.Branch ^esk_" << et << "\n"
          << "        ^esk_" << et << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n"
          << "        %ef_" << et << " = spirv.Load \"Function\" %v_tmp : f32\n";
    }
    out << "        %ev4_" << pfx << " = spirv.CompositeConstruct %ef_" << pfx << "_e0, %ef_"
        << pfx << "_e1, %ef_" << pfx << "_e2, %ef_" << pfx
        << "_e3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "        spirv.Store \"Workgroup\" " << sh_ptr << ", %ev4_" << pfx << " : vector<4xf32>\n";
  };

  emit_edge_load_v4("ea0", "%pA_buf", "%row0", "%M", "%egk0", "%lda", "%ta", false, "%esa0",
                    batched ? "%a_base" : nullptr);
  emit_edge_load_v4("ea1", "%pA_buf", "%row0", "%M", "%egk1", "%lda", "%ta", false, "%esa1",
                    batched ? "%a_base" : nullptr);
  emit_edge_load_v4("eb0", "%pB_buf", "%col0", "%N", "%egk0", "%ldb", "%tb", true, "%esb0",
                    batched ? "%b_base" : nullptr);
  emit_edge_load_v4("eb1", "%pB_buf", "%col0", "%N", "%egk1", "%ldb", "%tb", true, "%esb1",
                    batched ? "%b_base" : nullptr);
  out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  emit_compute_16("edge", "%c0");
  out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Branch ^econt\n"
      << "      ^econt:\n"
      << "        spirv.Store \"Function\" %v_kt, %ekt_n : i32\n"
      << "        spirv.Branch ^ehdr\n"
      << "      ^emerge:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^path_done\n"
      << "    ^path_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n";

  // Epilogue: 8 columns per thread, each column holds 4 contiguous rows (tx*4 .. tx*4+3)
  out << "    %tx4 = spirv.ShiftLeftLogical %tx, %c2 : i32, i32\n"
      << "    %gr0 = spirv.IAdd %row0, %tx4 : i32\n"
      << "    %gr_v4 = spirv.ShiftRightLogical %gr0, %c2 : i32, i32\n"
      << "    %ty4 = spirv.ShiftLeftLogical %ty, %c2 : i32, i32\n"
      << "    %gc_b0 = spirv.IAdd %col0, %ty4 : i32\n"
      << "    %gc_b1 = spirv.IAdd %gc_b0, %c32 : i32\n"
      << "    %ldc_m3 = spirv.BitwiseAnd %ldc, %c3 : i32\n"
        << "    %ldc_a4 = spirv.IEqual %ldc_m3, %c0 : i32\n"
        << "    %no_beta = spirv.IEqual %beta_u, %c0 : i32\n"
        << "    %ep_f0 = spirv.LogicalAnd %int0, %ldc_a4 : i1\n";
  if (batched) {
    out << "    %sc_m3 = spirv.BitwiseAnd %stride_c, %c3 : i32\n"
        << "    %sc_a4 = spirv.IEqual %sc_m3, %c0 : i32\n"
        << "    %ep_f1 = spirv.LogicalAnd %ep_f0, %no_beta : i1\n"
        << "    %ep_fast = spirv.LogicalAnd %ep_f1, %sc_a4 : i1\n";
  } else {
    out << "    %ep_fast = spirv.LogicalAnd %ep_f0, %no_beta : i1\n";
  }

  for (int j = 0; j < 8; ++j) {
    const std::string js = std::to_string(j);
    const char* const gc_base = (j < 4) ? "%gc_b0" : "%gc_b1";
    out << "    %acc_" << js << " = spirv.Load \"Function\" %v_c" << js << " : vector<4xf32>\n"
        << "    %cj_" << js << " = spirv.Constant " << (j & 3) << " : i32\n"
        << "    %gc_" << js << " = spirv.IAdd " << gc_base << ", %cj_" << js << " : i32\n";
    if (!with_bias) {
      out << "    spirv.mlir.selection {\n"
          << "      spirv.BranchConditional %ep_fast, ^ef_" << js << ", ^eg_" << js << "\n"
          << "    ^ef_" << js << ":\n"
          << "      %scv_" << js << " = spirv.FMul %acc_" << js << ", %alpha_v4 : vector<4xf32>\n"
          << "      %gcv_" << js << " = spirv.IMul %gc_" << js << ", %ldc_v4 : i32\n";
      if (batched) {
        out << "      %gvl_" << js << " = spirv.IAdd %gcv_" << js << ", %gr_v4 : i32\n"
            << "      %gv_" << js << " = spirv.IAdd %c_base_v4, %gvl_" << js << " : i32\n";
      } else {
        out << "      %gv_" << js << " = spirv.IAdd %gcv_" << js << ", %gr_v4 : i32\n";
      }
      out << "      %gvp_" << js << " = spirv.AccessChain %pC_v[%c0, %gv_" << js << "] : " << sbOutVec
          << ", i32, i32 -> !spirv.ptr<" << outVecTy << ", StorageBuffer>\n";
      if (!is_bf16) {
        out << "      spirv.Store \"StorageBuffer\" %gvp_" << js << ", %scv_" << js << " : vector<4xf32>\n";
      } else {
        for (int e = 0; e < 4; ++e) {
          out << "      %fx_" << js << "_" << e << " = spirv.CompositeExtract %scv_" << js << "[" << e << " : i32] : vector<4xf32>\n";
          emit_f32_to_bf16_u32("%rb_" + js + "_" + std::to_string(e), "%fx_" + js + "_" + std::to_string(e));
        }
        out << "      %sh1_" << js << " = spirv.ShiftLeftLogical %rb_" << js << "_1, %c16 : i32, i32\n"
            << "      %pk0_" << js << " = spirv.BitwiseOr %rb_" << js << "_0, %sh1_" << js << " : i32\n"
            << "      %sh3_" << js << " = spirv.ShiftLeftLogical %rb_" << js << "_3, %c16 : i32, i32\n"
            << "      %pk1_" << js << " = spirv.BitwiseOr %rb_" << js << "_2, %sh3_" << js << " : i32\n"
            << "      %pkv_" << js << " = spirv.CompositeConstruct %pk0_" << js << ", %pk1_" << js << " : (i32, i32) -> vector<2xi32>\n"
            << "      spirv.Store \"StorageBuffer\" %gvp_" << js << ", %pkv_" << js << " : vector<2xi32>\n";
      }
      out << "      spirv.Branch ^ed_" << js << "\n"
          << "    ^eg_" << js << ":\n";
    }
    out << "      %cok_" << js << " = spirv.ULessThan %gc_" << js << ", %N : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %cok_" << js << ", ^ecok_" << js << ", ^ecsk_" << js << "\n"
        << "      ^ecok_" << js << ":\n";
    if (batched) {
      out << "        %cldc0_" << js << " = spirv.IMul %gc_" << js << ", %ldc : i32\n"
          << "        %cldc_" << js << " = spirv.IAdd %c_base, %cldc0_" << js << " : i32\n";
    } else {
      out << "        %cldc_" << js << " = spirv.IMul %gc_" << js << ", %ldc : i32\n";
    }
    for (int e = 0; e < 4; ++e) {
      const std::string ts = js + "_" + std::to_string(e);
      out << "        %ec_" << ts << " = spirv.Constant " << e << " : i32\n"
          << "        %gr_" << ts << " = spirv.IAdd %gr0, %ec_" << ts << " : i32\n"
          << "        %rok_" << ts << " = spirv.ULessThan %gr_" << ts << ", %M : i32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %rok_" << ts << ", ^wr_" << ts << ", ^wd_" << ts << "\n"
          << "        ^wr_" << ts << ":\n"
          << "          %av_" << ts << " = spirv.CompositeExtract %acc_" << js << "[" << e << " : i32] : vector<4xf32>\n"
          << "          %sc_" << ts << " = spirv.FMul %alpha, %av_" << ts << " : f32\n"
          << "          %ci_" << ts << " = spirv.IAdd %gr_" << ts << ", %cldc_" << js << " : i32\n"
          << "          spirv.Store \"Function\" %v_tmp, %sc_" << ts << " : f32\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %has_beta, ^bt_" << ts << ", ^bd_" << ts << "\n"
          << "          ^bt_" << ts << ":\n";
      emit_load_elem_f32("%old_" + ts, "%pC_buf", "%ci_" + ts);
      out << "            %bm_" << ts << " = spirv.FMul %beta, %old_" << ts << " : f32\n"
          << "            %bs_" << ts << " = spirv.FAdd %sc_" << ts << ", %bm_" << ts << " : f32\n"
          << "            spirv.Store \"Function\" %v_tmp, %bs_" << ts << " : f32\n"
          << "            spirv.Branch ^bd_" << ts << "\n"
          << "          ^bd_" << ts << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %wb_" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n";
      std::string final_val = "%wb_" + ts;
      if (with_bias) {
        emit_load_elem_f32("%bi_" + ts, "%pBias_buf", "%gr_" + ts);
        out << "          %fv_" << ts << " = spirv.FAdd %wb_" << ts << ", %bi_" << ts << " : f32\n";
        final_val = "%fv_" + ts;
      }
      if (is_bf16) {
        emit_f32_to_bf16_u32("%o32_" + ts, final_val);
        out << "          %o16_" << ts << " = spirv.UConvert %o32_" << ts << " : i32 to i16\n"
            << "          %cp_" << ts << " = spirv.AccessChain %pC_buf[%c0, %ci_" << ts << "] : " << sbElem << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "          spirv.Store \"StorageBuffer\" %cp_" << ts << ", %o16_" << ts << " : i16\n";
      } else {
        out << "          %cp_" << ts << " = spirv.AccessChain %pC_buf[%c0, %ci_" << ts << "] : " << sbElem << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
            << "          spirv.Store \"StorageBuffer\" %cp_" << ts << ", " << final_val << " : f32\n";
      }
      out << "          spirv.Branch ^wd_" << ts << "\n"
          << "        ^wd_" << ts << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n";
    }
    out << "        spirv.Branch ^ecsk_" << js << "\n"
        << "      ^ecsk_" << js << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
    if (!with_bias) {
      out << "      spirv.Branch ^ed_" << js << "\n"
          << "    ^ed_" << js << ":\n"
          << "      spirv.mlir.merge\n"
          << "    }\n";
    }
  }
  out << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shA, @shB, @arg0_v, @arg1_v, @arg2_v";
  for (std::size_t i = 0U; i < total_args; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_general_batched_gemm_f16_coopmat_spirv_mlir(const compiler::Kernel& kernel) {
  // 64x64x32 Zero-Branch 2-Stage Ping-Pong 128-bit uvec4 Wave32 VK_KHR_cooperative_matrix
  // Strided Batched FP16->FP32 GEMM:
  //   C[b, r, c] = alpha * (op(A[b]) * op(B[b]))[r, c]
  // Args: 0=C, 1=A, 2=B, 3=total, 4=ta, 5=tb, 6=M, 7=N, 8=K, 9=lda, 10=ldb, 11=ldc,
  //       12=stride_a, 13=stride_b, 14=stride_c, 15=alpha_bits(f32)
  // 128 threads = 4 Wave32 subgroups (2x2), each owning 2x2 = 4 16x16 FP32 CoopMat accumulators.
  // Unified contiguous-K LDS = 20.0 KiB (shA 10 KiB + shB 10 KiB -> 3 full WGs/CU = 6 waves/SIMD!).
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const cmA = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixA>";
  const char* const cmB = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixB>";
  const char* const cmC = "!spirv.coopmatrix<16x16xf32, Subgroup, MatrixAcc>";
  const char* const sbF16 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>";
  const char* const sbV4 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
  const char* const wgArr = "!spirv.ptr<!spirv.array<2560 x i32>, Workgroup>";
  const char* const pWgI32 = "!spirv.ptr<i32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope, CooperativeMatrixKHR], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model, SPV_KHR_cooperative_matrix]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shA : " << wgArr << "\n"
      << "  spirv.GlobalVariable @shB : " << wgArr << "\n"
      << "  spirv.GlobalVariable @arg0_v4 bind(0, 0) : " << sbV4 << "\n"
      << "  spirv.GlobalVariable @arg1_v4 bind(0, 1) : " << sbV4 << "\n"
      << "  spirv.GlobalVariable @arg2_v4 bind(0, 2) : " << sbV4 << "\n";
  for (std::size_t i = 0U; i < 3U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbF16 << "\n";
  }
  for (std::size_t i = 3U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      out << "    %v_c" << r << c << " = spirv.Variable : !spirv.ptr<" << cmC << ", Function>\n";
    }
  }
  out << "    %v_kt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_stage = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ga0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ga1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_gb0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_gb1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_epk = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_tmp16 = spirv.Variable : !spirv.ptr<f16, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c20 = spirv.Constant 20 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c40 = spirv.Constant 40 : i32\n"
      << "    %c63 = spirv.Constant 63 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c80 = spirv.Constant 80 : i32\n"
      << "    %c120 = spirv.Constant 120 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c320 = spirv.Constant 320 : i32\n"
      << "    %c1280 = spirv.Constant 1280 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_f32_one = spirv.Constant 1065353216 : i32\n"
      << "    %c_hi16 = spirv.ShiftLeftLogical %c_ffff, %c16 : i32, i32\n"
      << "    %z_h = spirv.Constant 0.000000e+00 : f16\n"
      << "    %z_v4 = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %z_cm = spirv.Constant dense<0.000000e+00> : " << cmC << "\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      out << "    spirv.Store \"Function\" %v_c" << r << c << ", %z_cm : " << cmC << "\n";
    }
  }
  out << "    spirv.Store \"Function\" %v_kt, %c0 : i32\n"
      << "    spirv.Store \"Function\" %v_stage, %c0 : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %bid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %shA_base = spirv.mlir.addressof @shA : " << wgArr << "\n"
      << "    %shB_base = spirv.mlir.addressof @shB : " << wgArr << "\n"
      << "    %pC_buf = spirv.mlir.addressof @arg0 : " << sbF16 << "\n"
      << "    %pA_buf = spirv.mlir.addressof @arg1 : " << sbF16 << "\n"
      << "    %pB_buf = spirv.mlir.addressof @arg2 : " << sbF16 << "\n"
      << "    %pC_v4 = spirv.mlir.addressof @arg0_v4 : " << sbV4 << "\n"
      << "    %pA_v4 = spirv.mlir.addressof @arg1_v4 : " << sbV4 << "\n"
      << "    %pB_v4 = spirv.mlir.addressof @arg2_v4 : " << sbV4 << "\n";
  auto emit_load_scalar = [&](const char* name, std::size_t arg_idx) {
    out << "    %saddr_" << name << " = spirv.mlir.addressof @arg" << arg_idx << " : " << sbI32 << "\n"
        << "    %sptr_" << name << " = spirv.AccessChain %saddr_" << name << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << name << " = spirv.Load \"StorageBuffer\" %sptr_" << name << " : i32\n";
  };
  emit_load_scalar("ta_u", 4U);
  emit_load_scalar("tb_u", 5U);
  emit_load_scalar("M", 6U);
  emit_load_scalar("N", 7U);
  emit_load_scalar("K", 8U);
  emit_load_scalar("lda", 9U);
  emit_load_scalar("ldb", 10U);
  emit_load_scalar("ldc", 11U);
  emit_load_scalar("stride_a", 12U);
  emit_load_scalar("stride_b", 13U);
  emit_load_scalar("stride_c", 14U);
  emit_load_scalar("alpha_u", 15U);
  out << "    %ta = spirv.INotEqual %ta_u, %c0 : i32\n"
      << "    %tb = spirv.INotEqual %tb_u, %c0 : i32\n"
      << "    %alpha = spirv.Bitcast %alpha_u : i32 to f32\n"
      << "    %alpha_v4 = spirv.CompositeConstruct %alpha, %alpha, %alpha, %alpha : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "    %m_p63 = spirv.IAdd %M, %c63 : i32\n"
      << "    %m_tiles = spirv.ShiftRightLogical %m_p63, %c6 : i32, i32\n"
      << "    %n_p63 = spirv.IAdd %N, %c63 : i32\n"
      << "    %n_tiles = spirv.ShiftRightLogical %n_p63, %c6 : i32, i32\n"
      << "    %tiles_per_b = spirv.IMul %m_tiles, %n_tiles : i32\n"
      << "    %batch = spirv.UDiv %bid, %tiles_per_b : i32\n"
      << "    %b_mul = spirv.IMul %batch, %tiles_per_b : i32\n"
      << "    %b_rem = spirv.ISub %bid, %b_mul : i32\n"
      << "    %tile_m = spirv.UMod %b_rem, %m_tiles : i32\n"
      << "    %tile_n = spirv.UDiv %b_rem, %m_tiles : i32\n"
      << "    %row0 = spirv.ShiftLeftLogical %tile_m, %c6 : i32, i32\n"
      << "    %col0 = spirv.ShiftLeftLogical %tile_n, %c6 : i32, i32\n"
      << "    %a_base = spirv.IMul %batch, %stride_a : i32\n"
      << "    %b_base = spirv.IMul %batch, %stride_b : i32\n"
      << "    %c_base = spirv.IMul %batch, %stride_c : i32\n"
      << "    %a_base_v = spirv.ShiftRightLogical %a_base, %c3 : i32, i32\n"
      << "    %b_base_v = spirv.ShiftRightLogical %b_base, %c3 : i32, i32\n"
      << "    %c_base_v = spirv.ShiftRightLogical %c_base, %c3 : i32, i32\n"
      << "    %row0_v = spirv.ShiftRightLogical %row0, %c3 : i32, i32\n"
      << "    %col0_v = spirv.ShiftRightLogical %col0, %c3 : i32, i32\n"
      << "    %lda_v = spirv.ShiftRightLogical %lda, %c3 : i32, i32\n"
      << "    %ldb_v = spirv.ShiftRightLogical %ldb, %c3 : i32, i32\n"
      << "    %ldc_v = spirv.ShiftRightLogical %ldc, %c3 : i32, i32\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %w_hi = spirv.ShiftRightLogical %warp, %c1 : i32, i32\n"
      << "    %w_lo = spirv.BitwiseAnd %warp, %c1 : i32\n"
      << "    %sg_r = spirv.ShiftLeftLogical %w_hi, %c5 : i32, i32\n"
      << "    %sg_c = spirv.ShiftLeftLogical %w_lo, %c5 : i32, i32\n"
      << "    %sgr_20 = spirv.IMul %sg_r, %c20 : i32\n"
      << "    %sgr1_20 = spirv.IAdd %sgr_20, %c320 : i32\n"
      << "    %sgc_20 = spirv.IMul %sg_c, %c20 : i32\n"
      << "    %sgc1_20 = spirv.IAdd %sgc_20, %c320 : i32\n"
      << "    %row0_p64 = spirv.IAdd %row0, %c64 : i32\n"
      << "    %full_m = spirv.ULessThanEqual %row0_p64, %M : i32\n"
      << "    %col0_p64 = spirv.IAdd %col0, %c64 : i32\n"
      << "    %full_n = spirv.ULessThanEqual %col0_p64, %N : i32\n"
      << "    %k_ge32 = spirv.UGreaterThanEqual %K, %c32 : i32\n"
      << "    %k_m31 = spirv.BitwiseAnd %K, %c31 : i32\n"
      << "    %k_a32 = spirv.IEqual %k_m31, %c0 : i32\n"
      << "    %lda_m7 = spirv.BitwiseAnd %lda, %c7 : i32\n"
      << "    %lda_a8 = spirv.IEqual %lda_m7, %c0 : i32\n"
      << "    %ldb_m7 = spirv.BitwiseAnd %ldb, %c7 : i32\n"
      << "    %ldb_a8 = spirv.IEqual %ldb_m7, %c0 : i32\n"
      << "    %sa_m7 = spirv.BitwiseAnd %stride_a, %c7 : i32\n"
      << "    %sa_a8 = spirv.IEqual %sa_m7, %c0 : i32\n"
      << "    %sb_m7 = spirv.BitwiseAnd %stride_b, %c7 : i32\n"
      << "    %sb_a8 = spirv.IEqual %sb_m7, %c0 : i32\n"
      << "    %int0 = spirv.LogicalAnd %full_m, %full_n : i1\n"
      << "    %int1 = spirv.LogicalAnd %k_ge32, %k_a32 : i1\n"
      << "    %int2 = spirv.LogicalAnd %lda_a8, %ldb_a8 : i1\n"
      << "    %int3 = spirv.LogicalAnd %sa_a8, %sb_a8 : i1\n"
      << "    %int01 = spirv.LogicalAnd %int0, %int1 : i1\n"
      << "    %int23 = spirv.LogicalAnd %int2, %int3 : i1\n"
      << "    %interior = spirv.LogicalAnd %int01, %int23 : i1\n";

  // Zero-branch 8-WMMA compute block (2x2 accumulators x 2 K-substeps)
  auto emit_wmma_direct = [&](const std::string& pfx, const std::string& s_base) {
    out << "          %lc00_" << pfx << " = spirv.Load \"Function\" %v_c00 : " << cmC << "\n"
        << "          %lc01_" << pfx << " = spirv.Load \"Function\" %v_c01 : " << cmC << "\n"
        << "          %lc10_" << pfx << " = spirv.Load \"Function\" %v_c10 : " << cmC << "\n"
        << "          %lc11_" << pfx << " = spirv.Load \"Function\" %v_c11 : " << cmC << "\n"
        << "          %wa0_" << pfx << " = spirv.IAdd " << s_base << ", %sgr_20 : i32\n"
        << "          %wa1_" << pfx << " = spirv.IAdd " << s_base << ", %sgr1_20 : i32\n"
        << "          %wb0_" << pfx << " = spirv.IAdd " << s_base << ", %sgc_20 : i32\n"
        << "          %wb1_" << pfx << " = spirv.IAdd " << s_base << ", %sgc1_20 : i32\n";
    for (int ks = 0; ks < 2; ++ks) {
      const std::string t = pfx + "_k" + std::to_string(ks);
      auto prev = [&](int r, int c) {
        if (ks == 0) {
          return std::string("%lc") + std::to_string(r) + std::to_string(c) + "_" + pfx;
        }
        return std::string("%m") + pfx + "_k0_" + std::to_string(r) + std::to_string(c);
      };
      if (ks == 0) {
        out << "          %pa0_" << t << " = spirv.AccessChain %shA_base[%wa0_" << pfx << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n"
            << "          %pa1_" << t << " = spirv.AccessChain %shA_base[%wa1_" << pfx << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n"
            << "          %pb0_" << t << " = spirv.AccessChain %shB_base[%wb0_" << pfx << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n"
            << "          %pb1_" << t << " = spirv.AccessChain %shB_base[%wb1_" << pfx << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n";
      } else {
        out << "          %ka0_" << t << " = spirv.IAdd %wa0_" << pfx << ", %c8 : i32\n"
            << "          %ka1_" << t << " = spirv.IAdd %wa1_" << pfx << ", %c8 : i32\n"
            << "          %kb0_" << t << " = spirv.IAdd %wb0_" << pfx << ", %c8 : i32\n"
            << "          %kb1_" << t << " = spirv.IAdd %wb1_" << pfx << ", %c8 : i32\n"
            << "          %pa0_" << t << " = spirv.AccessChain %shA_base[%ka0_" << t << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n"
            << "          %pa1_" << t << " = spirv.AccessChain %shA_base[%ka1_" << t << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n"
            << "          %pb0_" << t << " = spirv.AccessChain %shB_base[%kb0_" << t << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n"
            << "          %pb1_" << t << " = spirv.AccessChain %shB_base[%kb1_" << t << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n";
      }
      out << "          %a0_" << t << " = spirv.KHR.CooperativeMatrixLoad %pa0_" << t << ", %c20, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n"
          << "          %a1_" << t << " = spirv.KHR.CooperativeMatrixLoad %pa1_" << t << ", %c20, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n"
          << "          %b0_" << t << " = spirv.KHR.CooperativeMatrixLoad %pb0_" << t << ", %c20, <ColumnMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
          << "          %b1_" << t << " = spirv.KHR.CooperativeMatrixLoad %pb1_" << t << ", %c20, <ColumnMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
          << "          %m" << t << "_00 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << t << ", %b0_" << t << ", " << prev(0, 0) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "          %m" << t << "_10 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << t << ", %b0_" << t << ", " << prev(1, 0) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "          %m" << t << "_01 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << t << ", %b1_" << t << ", " << prev(0, 1) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "          %m" << t << "_11 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << t << ", %b1_" << t << ", " << prev(1, 1) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n";
    }
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 2; ++c) {
        out << "          spirv.Store \"Function\" %v_c" << r << c << ", %m" << pfx << "_k1_" << r << c
            << " : " << cmC << "\n";
      }
    }
  };

  auto emit_store_v4_contig = [&](const std::string& pfx, const std::string& v4_val,
                                  const char* sh_var, const std::string& off_var) {
    const char* const offs[4] = {nullptr, "%c1", "%c2", "%c3"};
    for (int j = 0; j < 4; ++j) {
      const std::string jt = pfx + "_j" + std::to_string(j);
      out << "          %ex_" << jt << " = spirv.CompositeExtract " << v4_val << "[" << j
          << " : i32] : vector<4xi32>\n";
      if (j == 0) {
        out << "          %sp_" << jt << " = spirv.AccessChain " << sh_var << "[" << off_var
            << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n";
      } else {
        out << "          %so_" << jt << " = spirv.IAdd " << off_var << ", " << offs[j] << " : i32\n"
            << "          %sp_" << jt << " = spirv.AccessChain " << sh_var << "[%so_" << jt
            << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n";
      }
      out << "          spirv.Store \"Workgroup\" %sp_" << jt << ", %ex_" << jt << " : i32\n";
    }
  };

  auto emit_store_v4_xpose = [&](const std::string& pfx, const std::string& v4_val,
                                 const std::string& is_odd, const char* sh_var,
                                 const std::string& off_var) {
    const char* const roffs[4] = {nullptr, "%c40", "%c80", "%c120"};
    for (int j = 0; j < 4; ++j) {
      const std::string jt = pfx + "_x" + std::to_string(j);
      out << "          %w_" << jt << " = spirv.CompositeExtract " << v4_val << "[" << j
          << " : i32] : vector<4xi32>\n"
          << "          %p_" << jt << " = spirv.GroupNonUniformShuffleXor <Subgroup> %w_" << jt
          << ", %c8 : i32, i32\n"
          << "          %wlo_" << jt << " = spirv.BitwiseAnd %w_" << jt << ", %c_ffff : i32\n"
          << "          %plo_" << jt << " = spirv.BitwiseAnd %p_" << jt << ", %c_ffff : i32\n"
          << "          %plh_" << jt << " = spirv.ShiftLeftLogical %plo_" << jt << ", %c16 : i32, i32\n"
          << "          %ev_" << jt << " = spirv.BitwiseOr %wlo_" << jt << ", %plh_" << jt << " : i32\n"
          << "          %phi_" << jt << " = spirv.ShiftRightLogical %p_" << jt << ", %c16 : i32, i32\n"
          << "          %whi_" << jt << " = spirv.BitwiseAnd %w_" << jt << ", %c_hi16 : i32\n"
          << "          %od_" << jt << " = spirv.BitwiseOr %phi_" << jt << ", %whi_" << jt << " : i32\n"
          << "          %pk_" << jt << " = spirv.Select " << is_odd << ", %od_" << jt << ", %ev_"
          << jt << " : i1, i32\n";
      if (j == 0) {
        out << "          %xp_" << jt << " = spirv.AccessChain " << sh_var << "[" << off_var
            << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n";
      } else {
        out << "          %xo_" << jt << " = spirv.IAdd " << off_var << ", " << roffs[j] << " : i32\n"
            << "          %xp_" << jt << " = spirv.AccessChain " << sh_var << "[%xo_" << jt
            << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n";
      }
      out << "          spirv.Store \"Workgroup\" %xp_" << jt << ", %pk_" << jt << " : i32\n";
    }
  };

  // Symmetric 64x32 setup for A (is_a=true) and B (is_a=false)
  auto emit_setup_64x32 = [&](const std::string& lp, bool is_a, bool k_contig) {
    const char* const p = is_a ? "a" : "b";
    const char* const rc0 = is_a ? "%row0" : "%col0";
    const char* const rc0_v = is_a ? "%row0_v" : "%col0_v";
    const char* const ld_v = is_a ? "%lda_v" : "%ldb_v";
    const char* const base_v = is_a ? "%a_base_v" : "%b_base_v";
    if (k_contig) {
      out << "        %" << lp << "_" << p << "r0 = spirv.ShiftRightLogical %tid, %c2 : i32, i32\n"
          << "        %" << lp << "_" << p << "r1 = spirv.IAdd %" << lp << "_" << p << "r0, %c32 : i32\n"
          << "        %" << lp << "_" << p << "kv = spirv.BitwiseAnd %tid, %c3 : i32\n"
          << "        %" << lp << "_" << p << "k4 = spirv.ShiftLeftLogical %" << lp << "_" << p << "kv, %c2 : i32, i32\n"
          << "        %" << lp << "_" << p << "gr0 = spirv.IAdd " << rc0 << ", %" << lp << "_" << p << "r0 : i32\n"
          << "        %" << lp << "_" << p << "gr1 = spirv.IAdd " << rc0 << ", %" << lp << "_" << p << "r1 : i32\n"
          << "        %" << lp << "_" << p << "go0 = spirv.IMul %" << lp << "_" << p << "gr0, " << ld_v << " : i32\n"
          << "        %" << lp << "_" << p << "go1 = spirv.IMul %" << lp << "_" << p << "gr1, " << ld_v << " : i32\n"
          << "        %" << lp << "_" << p << "gl0 = spirv.IAdd %" << lp << "_" << p << "go0, %" << lp << "_" << p << "kv : i32\n"
          << "        %" << lp << "_" << p << "gl1 = spirv.IAdd %" << lp << "_" << p << "go1, %" << lp << "_" << p << "kv : i32\n"
          << "        %" << lp << "_g" << p << "0 = spirv.IAdd " << base_v << ", %" << lp << "_" << p << "gl0 : i32\n"
          << "        %" << lp << "_g" << p << "1 = spirv.IAdd " << base_v << ", %" << lp << "_" << p << "gl1 : i32\n"
          << "        %" << lp << "_" << p << "so0 = spirv.IMul %" << lp << "_" << p << "r0, %c20 : i32\n"
          << "        %" << lp << "_" << p << "so1 = spirv.IMul %" << lp << "_" << p << "r1, %c20 : i32\n"
          << "        %" << lp << "_s" << p << "0 = spirv.IAdd %" << lp << "_" << p << "so0, %" << lp << "_" << p << "k4 : i32\n"
          << "        %" << lp << "_s" << p << "1 = spirv.IAdd %" << lp << "_" << p << "so1, %" << lp << "_" << p << "k4 : i32\n"
          << "        %" << lp << "_g" << p << "step = spirv.IAdd %c4, %c0 : i32\n";
    } else {
      out << "        %" << lp << "_" << p << "k0 = spirv.ShiftRightLogical %tid, %c3 : i32, i32\n"
          << "        %" << lp << "_" << p << "k1 = spirv.IAdd %" << lp << "_" << p << "k0, %c16 : i32\n"
          << "        %" << lp << "_" << p << "blk = spirv.BitwiseAnd %tid, %c7 : i32\n"
          << "        %" << lp << "_" << p << "odd = spirv.BitwiseAnd %" << lp << "_" << p << "k0, %c1 : i32\n"
          << "        %" << lp << "_" << p << "is_odd = spirv.INotEqual %" << lp << "_" << p << "odd, %c0 : i32\n"
          << "        %" << lp << "_" << p << "kp0 = spirv.ShiftRightLogical %" << lp << "_" << p << "k0, %c1 : i32, i32\n"
          << "        %" << lp << "_" << p << "r8 = spirv.ShiftLeftLogical %" << lp << "_" << p << "blk, %c3 : i32, i32\n"
          << "        %" << lp << "_" << p << "rb = spirv.IAdd %" << lp << "_" << p << "r8, %" << lp << "_" << p << "odd : i32\n"
          << "        %" << lp << "_" << p << "so = spirv.IMul %" << lp << "_" << p << "rb, %c20 : i32\n"
          << "        %" << lp << "_s" << p << "0 = spirv.IAdd %" << lp << "_" << p << "so, %" << lp << "_" << p << "kp0 : i32\n"
          << "        %" << lp << "_s" << p << "1 = spirv.IAdd %" << lp << "_s" << p << "0, %c8 : i32\n"
          << "        %" << lp << "_" << p << "gr = spirv.IAdd " << rc0_v << ", %" << lp << "_" << p << "blk : i32\n"
          << "        %" << lp << "_" << p << "gb = spirv.IAdd " << base_v << ", %" << lp << "_" << p << "gr : i32\n"
          << "        %" << lp << "_" << p << "go0 = spirv.IMul %" << lp << "_" << p << "k0, " << ld_v << " : i32\n"
          << "        %" << lp << "_" << p << "go1 = spirv.IMul %" << lp << "_" << p << "k1, " << ld_v << " : i32\n"
          << "        %" << lp << "_g" << p << "0 = spirv.IAdd %" << lp << "_" << p << "go0, %" << lp << "_" << p << "gb : i32\n"
          << "        %" << lp << "_g" << p << "1 = spirv.IAdd %" << lp << "_" << p << "go1, %" << lp << "_" << p << "gb : i32\n"
          << "        %" << lp << "_g" << p << "step = spirv.IMul %c32, " << ld_v << " : i32\n";
    }
  };

  auto emit_fast_loop = [&](const std::string& lp, bool is_ta, bool is_tb) {
    emit_setup_64x32(lp, true, is_ta);
    emit_setup_64x32(lp, false, !is_tb);
    out << "        spirv.Store \"Function\" %v_ga0, %" << lp << "_ga0 : i32\n"
        << "        spirv.Store \"Function\" %v_ga1, %" << lp << "_ga1 : i32\n"
        << "        spirv.Store \"Function\" %v_gb0, %" << lp << "_gb0 : i32\n"
        << "        spirv.Store \"Function\" %v_gb1, %" << lp << "_gb1 : i32\n"
        << "        %" << lp << "_p0_ap0 = spirv.AccessChain %pA_v4[%c0, %" << lp << "_ga0] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        %" << lp << "_p0_ap1 = spirv.AccessChain %pA_v4[%c0, %" << lp << "_ga1] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        %" << lp << "_p0_bp0 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_gb0] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        %" << lp << "_p0_bp1 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_gb1] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        %" << lp << "_p0_av0 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_ap0 : vector<4xi32>\n"
        << "        %" << lp << "_p0_av1 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_ap1 : vector<4xi32>\n"
        << "        %" << lp << "_p0_bv0 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_bp0 : vector<4xi32>\n"
        << "        %" << lp << "_p0_bv1 = spirv.Load \"StorageBuffer\" %" << lp << "_p0_bp1 : vector<4xi32>\n";
    if (is_ta) {
      emit_store_v4_contig(lp + "_p0a0", "%" + lp + "_p0_av0", "%shA_base", "%" + lp + "_sa0");
      emit_store_v4_contig(lp + "_p0a1", "%" + lp + "_p0_av1", "%shA_base", "%" + lp + "_sa1");
    } else {
      emit_store_v4_xpose(lp + "_p0a0", "%" + lp + "_p0_av0", "%" + lp + "_ais_odd", "%shA_base", "%" + lp + "_sa0");
      emit_store_v4_xpose(lp + "_p0a1", "%" + lp + "_p0_av1", "%" + lp + "_ais_odd", "%shA_base", "%" + lp + "_sa1");
    }
    if (!is_tb) {
      emit_store_v4_contig(lp + "_p0b0", "%" + lp + "_p0_bv0", "%shB_base", "%" + lp + "_sb0");
      emit_store_v4_contig(lp + "_p0b1", "%" + lp + "_p0_bv1", "%shB_base", "%" + lp + "_sb1");
    } else {
      emit_store_v4_xpose(lp + "_p0b0", "%" + lp + "_p0_bv0", "%" + lp + "_bis_odd", "%shB_base", "%" + lp + "_sb0");
      emit_store_v4_xpose(lp + "_p0b1", "%" + lp + "_p0_bv1", "%" + lp + "_bis_odd", "%shB_base", "%" + lp + "_sb1");
    }
    out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "        spirv.Store \"Function\" %v_kt, %c32 : i32\n"
        << "        spirv.Store \"Function\" %v_stage, %c0 : i32\n"
        << "        spirv.mlir.loop {\n"
        << "          spirv.Branch ^" << lp << "_hdr\n"
        << "        ^" << lp << "_hdr:\n"
        << "          %" << lp << "_ktn = spirv.Load \"Function\" %v_kt : i32\n"
        << "          %" << lp << "_klt = spirv.ULessThan %" << lp << "_ktn, %K : i32\n"
        << "          spirv.BranchConditional %" << lp << "_klt, ^" << lp << "_body, ^" << lp << "_done\n"
        << "        ^" << lp << "_body:\n"
        << "          %" << lp << "_oga0 = spirv.Load \"Function\" %v_ga0 : i32\n"
        << "          %" << lp << "_oga1 = spirv.Load \"Function\" %v_ga1 : i32\n"
        << "          %" << lp << "_ogb0 = spirv.Load \"Function\" %v_gb0 : i32\n"
        << "          %" << lp << "_ogb1 = spirv.Load \"Function\" %v_gb1 : i32\n"
        << "          %" << lp << "_nga0 = spirv.IAdd %" << lp << "_oga0, %" << lp << "_gastep : i32\n"
        << "          %" << lp << "_nga1 = spirv.IAdd %" << lp << "_oga1, %" << lp << "_gastep : i32\n"
        << "          %" << lp << "_ngb0 = spirv.IAdd %" << lp << "_ogb0, %" << lp << "_gbstep : i32\n"
        << "          %" << lp << "_ngb1 = spirv.IAdd %" << lp << "_ogb1, %" << lp << "_gbstep : i32\n"
        << "          spirv.Store \"Function\" %v_ga0, %" << lp << "_nga0 : i32\n"
        << "          spirv.Store \"Function\" %v_ga1, %" << lp << "_nga1 : i32\n"
        << "          spirv.Store \"Function\" %v_gb0, %" << lp << "_ngb0 : i32\n"
        << "          spirv.Store \"Function\" %v_gb1, %" << lp << "_ngb1 : i32\n"
        << "          %" << lp << "_pap0 = spirv.AccessChain %pA_v4[%c0, %" << lp << "_nga0] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "          %" << lp << "_pap1 = spirv.AccessChain %pA_v4[%c0, %" << lp << "_nga1] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "          %" << lp << "_pbp0 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_ngb0] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "          %" << lp << "_pbp1 = spirv.AccessChain %pB_v4[%c0, %" << lp << "_ngb1] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "          %" << lp << "_pa0 = spirv.Load \"StorageBuffer\" %" << lp << "_pap0 : vector<4xi32>\n"
        << "          %" << lp << "_pa1 = spirv.Load \"StorageBuffer\" %" << lp << "_pap1 : vector<4xi32>\n"
        << "          %" << lp << "_pb0 = spirv.Load \"StorageBuffer\" %" << lp << "_pbp0 : vector<4xi32>\n"
        << "          %" << lp << "_pb1 = spirv.Load \"StorageBuffer\" %" << lp << "_pbp1 : vector<4xi32>\n"
        << "          %" << lp << "_fst = spirv.Load \"Function\" %v_stage : i32\n"
        << "          %" << lp << "_cb = spirv.IMul %" << lp << "_fst, %c1280 : i32\n";
    emit_wmma_direct(lp + "_m", "%" + lp + "_cb");
    out << "          %" << lp << "_nst = spirv.BitwiseXor %" << lp << "_fst, %c1 : i32\n"
        << "          %" << lp << "_nb = spirv.IMul %" << lp << "_nst, %c1280 : i32\n"
        << "          %" << lp << "_nsa0 = spirv.IAdd %" << lp << "_nb, %" << lp << "_sa0 : i32\n"
        << "          %" << lp << "_nsa1 = spirv.IAdd %" << lp << "_nb, %" << lp << "_sa1 : i32\n"
        << "          %" << lp << "_nsb0 = spirv.IAdd %" << lp << "_nb, %" << lp << "_sb0 : i32\n"
        << "          %" << lp << "_nsb1 = spirv.IAdd %" << lp << "_nb, %" << lp << "_sb1 : i32\n";
    if (is_ta) {
      emit_store_v4_contig(lp + "_la0", "%" + lp + "_pa0", "%shA_base", "%" + lp + "_nsa0");
      emit_store_v4_contig(lp + "_la1", "%" + lp + "_pa1", "%shA_base", "%" + lp + "_nsa1");
    } else {
      emit_store_v4_xpose(lp + "_la0", "%" + lp + "_pa0", "%" + lp + "_ais_odd", "%shA_base", "%" + lp + "_nsa0");
      emit_store_v4_xpose(lp + "_la1", "%" + lp + "_pa1", "%" + lp + "_ais_odd", "%shA_base", "%" + lp + "_nsa1");
    }
    if (!is_tb) {
      emit_store_v4_contig(lp + "_lb0", "%" + lp + "_pb0", "%shB_base", "%" + lp + "_nsb0");
      emit_store_v4_contig(lp + "_lb1", "%" + lp + "_pb1", "%shB_base", "%" + lp + "_nsb1");
    } else {
      emit_store_v4_xpose(lp + "_lb0", "%" + lp + "_pb0", "%" + lp + "_bis_odd", "%shB_base", "%" + lp + "_nsb0");
      emit_store_v4_xpose(lp + "_lb1", "%" + lp + "_pb1", "%" + lp + "_bis_odd", "%shB_base", "%" + lp + "_nsb1");
    }
    out << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "          spirv.Store \"Function\" %v_stage, %" << lp << "_nst : i32\n"
        << "          %" << lp << "_kt_inc = spirv.IAdd %" << lp << "_ktn, %c32 : i32\n"
        << "          spirv.Branch ^" << lp << "_cont\n"
        << "        ^" << lp << "_cont:\n"
        << "          spirv.Store \"Function\" %v_kt, %" << lp << "_kt_inc : i32\n"
        << "          spirv.Branch ^" << lp << "_hdr\n"
        << "        ^" << lp << "_done:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %" << lp << "_est = spirv.Load \"Function\" %v_stage : i32\n"
        << "        %" << lp << "_eb = spirv.IMul %" << lp << "_est, %c1280 : i32\n";
    emit_wmma_direct(lp + "_e", "%" + lp + "_eb");
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %interior, ^path_fast, ^path_edge\n"
      << "    ^path_fast:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %ta, ^pf_ta1, ^pf_ta0\n"
      << "      ^pf_ta1:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tb, ^pf_tt, ^pf_tn\n"
      << "        ^pf_tt:\n";
  emit_fast_loop("tt", true, true);
  out << "          spirv.Branch ^pf_ta1_d\n"
      << "        ^pf_tn:\n";
  emit_fast_loop("tn", true, false);
  out << "          spirv.Branch ^pf_ta1_d\n"
      << "        ^pf_ta1_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pf_d\n"
      << "      ^pf_ta0:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tb, ^pf_nt, ^pf_nn\n"
      << "        ^pf_nt:\n";
  emit_fast_loop("nt", false, true);
  out << "          spirv.Branch ^pf_ta0_d\n"
      << "        ^pf_nn:\n";
  emit_fast_loop("nn", false, false);
  out << "          spirv.Branch ^pf_ta0_d\n"
      << "        ^pf_ta0_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pf_d\n"
      << "      ^pf_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^path_done\n"
      // General edge / small-matrix / unaligned-stride path
      << "    ^path_edge:\n"
      << "      %ea_r0 = spirv.ShiftRightLogical %tid, %c2 : i32, i32\n"
      << "      %ea_r1 = spirv.IAdd %ea_r0, %c32 : i32\n"
      << "      %ea_kv = spirv.BitwiseAnd %tid, %c3 : i32\n"
      << "      %ea_k8 = spirv.ShiftLeftLogical %ea_kv, %c3 : i32, i32\n"
      << "      %ea_k4 = spirv.ShiftLeftLogical %ea_kv, %c2 : i32, i32\n"
      << "      %ea_gr0 = spirv.IAdd %row0, %ea_r0 : i32\n"
      << "      %ea_gr1 = spirv.IAdd %row0, %ea_r1 : i32\n"
      << "      %eb_gc0 = spirv.IAdd %col0, %ea_r0 : i32\n"
      << "      %eb_gc1 = spirv.IAdd %col0, %ea_r1 : i32\n"
      << "      %ea_so0 = spirv.IMul %ea_r0, %c20 : i32\n"
      << "      %ea_so1 = spirv.IMul %ea_r1, %c20 : i32\n"
      << "      %ea_sa0 = spirv.IAdd %ea_so0, %ea_k4 : i32\n"
      << "      %ea_sa1 = spirv.IAdd %ea_so1, %ea_k4 : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^ehdr\n"
      << "      ^ehdr:\n"
      << "        %ekt = spirv.Load \"Function\" %v_kt : i32\n"
      << "        %ekt_lt = spirv.ULessThan %ekt, %K : i32\n"
      << "        spirv.BranchConditional %ekt_lt, ^ebody, ^emerge\n"
      << "      ^ebody:\n"
      << "        %ekt_n = spirv.IAdd %ekt, %c32 : i32\n"
      << "        %ekb = spirv.IAdd %ekt, %ea_k8 : i32\n";

  auto emit_edge_pack8_k = [&](const char* pfx, const char* buf, const char* b_off,
                               const char* rc_v, const char* rc_lim, const char* ld,
                               const char* k_contig_flag, bool invert_flag, const char* sh_var,
                               const char* sh_off) {
    out << "          %e_rcok_" << pfx << " = spirv.ULessThan " << rc_v << ", " << rc_lim << " : i32\n"
        << "          spirv.Store \"Function\" %v_epk, %z_v4 : vector<4xi32>\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %e_rcok_" << pfx << ", ^ep_" << pfx << ", ^es_" << pfx << "\n"
        << "          ^ep_" << pfx << ":\n"
        << "            %e_rcld_" << pfx << " = spirv.IMul " << rc_v << ", " << ld << " : i32\n";
    for (int e = 0; e < 8; ++e) {
      const std::string et = std::string(pfx) + "_e" + std::to_string(e);
      out << "            %ec_" << et << " = spirv.Constant " << e << " : i32\n"
          << "            %ek_" << et << " = spirv.IAdd %ekb, %ec_" << et << " : i32\n"
          << "            %eok_" << et << " = spirv.ULessThan %ek_" << et << ", %K : i32\n"
          << "            spirv.Store \"Function\" %v_tmp16, %z_h : f16\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %eok_" << et << ", ^eld_" << et << ", ^esk_" << et << "\n"
          << "            ^eld_" << et << ":\n"
          << "              %ekld_" << et << " = spirv.IMul %ek_" << et << ", " << ld << " : i32\n"
          << "              %ea_kc_" << et << " = spirv.IAdd %e_rcld_" << pfx << ", %ek_" << et << " : i32\n"
          << "              %ea_ks_" << et << " = spirv.IAdd " << rc_v << ", %ekld_" << et << " : i32\n"
          << "              %egal_" << et << " = spirv.Select " << k_contig_flag << ", "
          << (invert_flag ? ("%ea_ks_" + et + ", %ea_kc_" + et) : ("%ea_kc_" + et + ", %ea_ks_" + et))
          << " : i1, i32\n"
          << "              %ega_" << et << " = spirv.IAdd " << b_off << ", %egal_" << et << " : i32\n"
          << "              %egp_" << et << " = spirv.AccessChain " << buf << "[%c0, %ega_" << et
          << "] : " << sbF16 << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
          << "              %egv_" << et << " = spirv.Load \"StorageBuffer\" %egp_" << et << " : f16\n"
          << "              spirv.Store \"Function\" %v_tmp16, %egv_" << et << " : f16\n"
          << "              spirv.Branch ^esk_" << et << "\n"
          << "            ^esk_" << et << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %eh_" << et << " = spirv.Load \"Function\" %v_tmp16 : f16\n";
    }
    for (int w = 0; w < 4; ++w) {
      const std::string wt = std::string(pfx) + "_w" + std::to_string(w);
      out << "            %ep2_" << wt << " = spirv.CompositeConstruct %eh_" << pfx << "_e"
          << (w * 2) << ", %eh_" << pfx << "_e" << (w * 2 + 1)
          << " : (f16, f16) -> vector<2xf16>\n"
          << "            %ew_" << wt << " = spirv.Bitcast %ep2_" << wt
          << " : vector<2xf16> to i32\n";
    }
    out << "            %ev4_" << pfx << " = spirv.CompositeConstruct %ew_" << pfx << "_w0, %ew_"
        << pfx << "_w1, %ew_" << pfx << "_w2, %ew_" << pfx
        << "_w3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "            spirv.Store \"Function\" %v_epk, %ev4_" << pfx << " : vector<4xi32>\n"
        << "            spirv.Branch ^es_" << pfx << "\n"
        << "          ^es_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %epk_" << pfx << " = spirv.Load \"Function\" %v_epk : vector<4xi32>\n";
    emit_store_v4_contig(std::string("es_") + pfx, std::string("%epk_") + pfx, sh_var, sh_off);
  };

  emit_edge_pack8_k("ea0", "%pA_buf", "%a_base", "%ea_gr0", "%M", "%lda", "%ta", false, "%shA_base", "%ea_sa0");
  emit_edge_pack8_k("ea1", "%pA_buf", "%a_base", "%ea_gr1", "%M", "%lda", "%ta", false, "%shA_base", "%ea_sa1");
  emit_edge_pack8_k("eb0", "%pB_buf", "%b_base", "%eb_gc0", "%N", "%ldb", "%tb", true, "%shB_base", "%ea_sa0");
  emit_edge_pack8_k("eb1", "%pB_buf", "%b_base", "%eb_gc1", "%N", "%ldb", "%tb", true, "%shB_base", "%ea_sa1");
  out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  emit_wmma_direct("edge", "%c0");
  out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Branch ^econt\n"
      << "      ^econt:\n"
      << "        spirv.Store \"Function\" %v_kt, %ekt_n : i32\n"
      << "        spirv.Branch ^ehdr\n"
      << "      ^emerge:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^path_done\n"
      << "    ^path_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n";

  // Epilogue: reuse shA[warp * 256] (256 i32 = 256 f32 per subgroup)
  out << "    spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "    %ep_sh_base = spirv.IMul %warp, %c256 : i32\n"
      << "    %ep_sh_ptr = spirv.AccessChain %shA_base[%ep_sh_base] : " << wgArr << ", i32 -> " << pWgI32 << "\n"
      << "    %ep_r_base = spirv.IAdd %row0, %sg_r : i32\n"
      << "    %ep_c_base = spirv.IAdd %col0, %sg_c : i32\n"
      << "    %ldc_m7 = spirv.BitwiseAnd %ldc, %c7 : i32\n"
      << "    %ldc_a8 = spirv.IEqual %ldc_m7, %c0 : i32\n"
      << "    %sc_m7 = spirv.BitwiseAnd %stride_c, %c7 : i32\n"
      << "    %sc_a8 = spirv.IEqual %sc_m7, %c0 : i32\n"
      << "    %ep_f0 = spirv.LogicalAnd %int0, %ldc_a8 : i1\n"
      << "    %ep_fast = spirv.LogicalAnd %ep_f0, %sc_a8 : i1\n"
      << "    %l_col = spirv.ShiftRightLogical %lane, %c1 : i32, i32\n"
      << "    %l_half = spirv.BitwiseAnd %lane, %c1 : i32\n"
      << "    %l_r0 = spirv.ShiftLeftLogical %l_half, %c3 : i32, i32\n"
      << "    %l_sh_off = spirv.ShiftLeftLogical %lane, %c3 : i32, i32\n"
      << "    %l_sh_base = spirv.IAdd %ep_sh_base, %l_sh_off : i32\n";
  for (int e = 0; e < 8; ++e) {
    if (e == 0) {
      out << "    %l_sh_p0 = spirv.AccessChain %shA_base[%l_sh_base] : " << wgArr << ", i32 -> " << pWgI32 << "\n";
    } else {
      out << "    %l_sh_ce" << e << " = spirv.Constant " << e << " : i32\n"
          << "    %l_sh_i" << e << " = spirv.IAdd %l_sh_base, %l_sh_ce" << e << " : i32\n"
          << "    %l_sh_p" << e << " = spirv.AccessChain %shA_base[%l_sh_i" << e << "] : " << wgArr << ", i32 -> " << pWgI32 << "\n";
    }
  }
  const char* const acc_vars[4] = {"%v_c00", "%v_c01", "%v_c10", "%v_c11"};
  const int sub_rs[4] = {0, 0, 16, 16};
  const int sub_cs[4] = {0, 16, 0, 16};
  for (int q = 0; q < 4; ++q) {
    const std::string qs = std::to_string(q);
    out << "    %fin_" << qs << " = spirv.Load \"Function\" " << acc_vars[q] << " : " << cmC << "\n"
        << "    spirv.KHR.CooperativeMatrixStore %ep_sh_ptr, %fin_" << qs
        << ", %c16, <ColumnMajor> : " << pWgI32 << ", " << cmC << ", i32\n"
        << "    spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "    %sr_c" << qs << " = spirv.Constant " << sub_rs[q] << " : i32\n"
        << "    %sc_c" << qs << " = spirv.Constant " << sub_cs[q] << " : i32\n"
        << "    %qr_" << qs << " = spirv.IAdd %ep_r_base, %sr_c" << qs << " : i32\n"
        << "    %qc_" << qs << " = spirv.IAdd %ep_c_base, %sc_c" << qs << " : i32\n";
    for (int e = 0; e < 8; ++e) {
      out << "    %rw" << e << "_" << qs << " = spirv.Load \"Workgroup\" %l_sh_p" << e << " : i32\n"
          << "    %rf" << e << "_" << qs << " = spirv.Bitcast %rw" << e << "_" << qs << " : i32 to f32\n";
    }
    out << "    %fv0_" << qs << " = spirv.CompositeConstruct %rf0_" << qs << ", %rf1_" << qs
        << ", %rf2_" << qs << ", %rf3_" << qs << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "    %fv1_" << qs << " = spirv.CompositeConstruct %rf4_" << qs << ", %rf5_" << qs
        << ", %rf6_" << qs << ", %rf7_" << qs << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "    %gc_" << qs << " = spirv.IAdd %qc_" << qs << ", %l_col : i32\n"
        << "    %gr0_" << qs << " = spirv.IAdd %qr_" << qs << ", %l_r0 : i32\n"
        << "    spirv.mlir.selection {\n"
        << "      spirv.BranchConditional %ep_fast, ^ef_" << qs << ", ^eg_" << qs << "\n"
        << "    ^ef_" << qs << ":\n"
        << "      %s0_" << qs << " = spirv.FMul %fv0_" << qs << ", %alpha_v4 : vector<4xf32>\n"
        << "      %s1_" << qs << " = spirv.FMul %fv1_" << qs << ", %alpha_v4 : vector<4xf32>\n"
        << "      %h0_" << qs << " = spirv.FConvert %s0_" << qs << " : vector<4xf32> to vector<4xf16>\n"
        << "      %h1_" << qs << " = spirv.FConvert %s1_" << qs << " : vector<4xf32> to vector<4xf16>\n"
        << "      %i0_" << qs << " = spirv.Bitcast %h0_" << qs << " : vector<4xf16> to vector<2xi32>\n"
        << "      %i1_" << qs << " = spirv.Bitcast %h1_" << qs << " : vector<4xf16> to vector<2xi32>\n"
        << "      %w0_" << qs << " = spirv.CompositeExtract %i0_" << qs << "[0 : i32] : vector<2xi32>\n"
        << "      %w1_" << qs << " = spirv.CompositeExtract %i0_" << qs << "[1 : i32] : vector<2xi32>\n"
        << "      %w2_" << qs << " = spirv.CompositeExtract %i1_" << qs << "[0 : i32] : vector<2xi32>\n"
        << "      %w3_" << qs << " = spirv.CompositeExtract %i1_" << qs << "[1 : i32] : vector<2xi32>\n"
        << "      %pk_" << qs << " = spirv.CompositeConstruct %w0_" << qs << ", %w1_" << qs
        << ", %w2_" << qs << ", %w3_" << qs << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "      %grv_" << qs << " = spirv.ShiftRightLogical %gr0_" << qs << ", %c3 : i32, i32\n"
        << "      %gcv_" << qs << " = spirv.IMul %gc_" << qs << ", %ldc_v : i32\n"
        << "      %gvl_" << qs << " = spirv.IAdd %gcv_" << qs << ", %grv_" << qs << " : i32\n"
        << "      %gv_" << qs << " = spirv.IAdd %c_base_v, %gvl_" << qs << " : i32\n"
        << "      %gvp_" << qs << " = spirv.AccessChain %pC_v4[%c0, %gv_" << qs << "] : " << sbV4
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "      spirv.Store \"StorageBuffer\" %gvp_" << qs << ", %pk_" << qs << " : vector<4xi32>\n"
        << "      spirv.Branch ^ed_" << qs << "\n"
        << "    ^eg_" << qs << ":\n"
        << "      %cok_" << qs << " = spirv.ULessThan %gc_" << qs << ", %N : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %cok_" << qs << ", ^ecok_" << qs << ", ^ecsk_" << qs << "\n"
        << "      ^ecok_" << qs << ":\n"
        << "        %cldc_" << qs << " = spirv.IMul %gc_" << qs << ", %ldc : i32\n"
        << "        %cb_col_" << qs << " = spirv.IAdd %c_base, %cldc_" << qs << " : i32\n";
    for (int e = 0; e < 8; ++e) {
      const std::string ts = qs + "_" + std::to_string(e);
      out << "        %ec_" << ts << " = spirv.Constant " << e << " : i32\n"
          << "        %gr_" << ts << " = spirv.IAdd %gr0_" << qs << ", %ec_" << ts << " : i32\n"
          << "        %rok_" << ts << " = spirv.ULessThan %gr_" << ts << ", %M : i32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %rok_" << ts << ", ^wr_" << ts << ", ^wd_" << ts << "\n"
          << "        ^wr_" << ts << ":\n"
          << "          %sc_" << ts << " = spirv.FMul %alpha, %rf" << e << "_" << qs << " : f32\n"
          << "          %o16_" << ts << " = spirv.FConvert %sc_" << ts << " : f32 to f16\n"
          << "          %ci_" << ts << " = spirv.IAdd %cb_col_" << qs << ", %gr_" << ts << " : i32\n"
          << "          %cp_" << ts << " = spirv.AccessChain %pC_buf[%c0, %ci_" << ts << "] : "
          << sbF16 << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
          << "          spirv.Store \"StorageBuffer\" %cp_" << ts << ", %o16_" << ts << " : f16\n"
          << "          spirv.Branch ^wd_" << ts << "\n"
          << "        ^wd_" << ts << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n";
    }
    out << "        spirv.Branch ^ecsk_" << qs << "\n"
        << "      ^ecsk_" << qs << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n"
        << "      spirv.Branch ^ed_" << qs << "\n"
        << "    ^ed_" << qs << ":\n"
        << "      spirv.mlir.merge\n"
        << "    }\n";
    if (q < 3) {
      out << "    spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    }
  }
  out << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shA, @shB, @arg0_v4, @arg1_v4, @arg2_v4";
  for (std::size_t i = 0U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_general_fmha_fwd_wave32_spirv_mlir(const compiler::Kernel& kernel) {
  // Direct SPIR-V 1.6 Wave32 Cooperative Single-Pass Online-Softmax FlashAttention Forward:
  //   128 threads = 4 Wave32 subgroups, 1 Wave32 per query row (4 query rows / workgroup).
  //   Eliminates the O(M * N * K * Kv) Kv-times redundant Q@K^T recomputation & f64 math,
  //   holds Q[0..127] and O_acc[0..127] in Wave32 VGPRs (0 bytes LDS), performs 100% coalesced
  //   32-lane contiguous K/V loads with Wave32 butterfly reductions, and supports ALL dtypes
  //   (FP32/BF16/FP16), BHSD/BSHD layouts, NoMask/CausalTopLeft/CausalBottomRight, broadcast
  //   attn_bias, LSE output (kAlignLSE = 32), all-masked-row 0.0 safety, and arbitrary K/Kv.
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (std::size_t i = 0U; i < 6U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ") : " << sbF32 << "\n";
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI16 << "\n";
  }
  for (std::size_t i = 6U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_q0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_q1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_q2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_q3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_rmax = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_rsum = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_pdot = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_tmp = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_bias = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_dv = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dk = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c11 = spirv.Constant 11 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c96 = spirv.Constant 96 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %neg_inf = spirv.Constant -3.40282347e+38 : f32\n"
      << "    %neg_huge = spirv.Constant -1.000000e+37 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %lid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %sg_id = spirv.ShiftRightLogical %lid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %lid, %c31 : i32\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "    %row_id = spirv.IAdd %wbase, %sg_id : i32\n";

  for (std::size_t i = 0U; i < 6U; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << sbF32 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << " : " << sbI16 << "\n";
  }
  const char* const s_names[10] = {
      "total_rows", "flags", "scale_bits", "H", "M", "N", "K", "Kv", "o_sm", "bias_sm"};
  for (std::size_t si = 0U; si < 10U; ++si) {
    const std::size_t ai = 6U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << sbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << sbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  // Helper: guarded coalesced element load from buffer bidx (0..5) into %v_tmp (0.0f if !cond).
  auto emit_guarded_load = [&](const std::string& tag, int bidx, const std::string& cond_ssa,
                               const std::string& idx_ssa) {
    out << "        spirv.Store \"Function\" %v_tmp, %z_f : f32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional " << cond_ssa << ", ^ld_ok_" << tag << ", ^ld_end_" << tag << "\n"
        << "        ^ld_ok_" << tag << ":\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^ld_f32_" << tag << ", ^ld_16_" << tag << "\n"
        << "          ^ld_f32_" << tag << ":\n"
        << "            %lp32_" << tag << " = spirv.AccessChain %b" << bidx << "_f32[%c0, " << idx_ssa
        << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            %lv32_" << tag << " = spirv.Load \"StorageBuffer\" %lp32_" << tag << " : f32\n"
        << "            spirv.Store \"Function\" %v_tmp, %lv32_" << tag << " : f32\n"
        << "            spirv.Branch ^ld_dt_" << tag << "\n"
        << "          ^ld_16_" << tag << ":\n"
        << "            %lp16_" << tag << " = spirv.AccessChain %b" << bidx << "_i16[%c0, " << idx_ssa
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %lv16_" << tag << " = spirv.Load \"StorageBuffer\" %lp16_" << tag << " : i16\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^ld_bf_" << tag << ", ^ld_hf_" << tag << "\n"
        << "            ^ld_bf_" << tag << ":\n"
        << "              %lu_" << tag << " = spirv.UConvert %lv16_" << tag << " : i16 to i32\n"
        << "              %lsh_" << tag << " = spirv.ShiftLeftLogical %lu_" << tag << ", %c16 : i32, i32\n"
        << "              %lbf_" << tag << " = spirv.Bitcast %lsh_" << tag << " : i32 to f32\n"
        << "              spirv.Store \"Function\" %v_tmp, %lbf_" << tag << " : f32\n"
        << "              spirv.Branch ^ld_16d_" << tag << "\n"
        << "            ^ld_hf_" << tag << ":\n"
        << "              %lhf16_" << tag << " = spirv.Bitcast %lv16_" << tag << " : i16 to f16\n"
        << "              %lhf_" << tag << " = spirv.FConvert %lhf16_" << tag << " : f16 to f32\n"
        << "              spirv.Store \"Function\" %v_tmp, %lhf_" << tag << " : f32\n"
        << "              spirv.Branch ^ld_16d_" << tag << "\n"
        << "            ^ld_16d_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ld_dt_" << tag << "\n"
        << "          ^ld_dt_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^ld_end_" << tag << "\n"
        << "        ^ld_end_" << tag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  };

  out << "    %row_ok = spirv.ULessThan %row_id, %total_rows : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %row_ok, ^active, ^done_all\n"
      << "    ^active:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %mt_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %mt = spirv.BitwiseAnd %mt_sh, %c3 : i32\n"
      << "      %hb_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "      %hb_b = spirv.BitwiseAnd %hb_sh, %c1 : i32\n"
      << "      %has_bias = spirv.INotEqual %hb_b, %c0 : i32\n"
      << "      %wl_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %wl_b = spirv.BitwiseAnd %wl_sh, %c1 : i32\n"
      << "      %write_lse = spirv.INotEqual %wl_b, %c0 : i32\n"
      << "      %qb_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %qb_b = spirv.BitwiseAnd %qb_sh, %c1 : i32\n"
      << "      %q_bshd = spirv.INotEqual %qb_b, %c0 : i32\n"
      << "      %kb_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %kb_b = spirv.BitwiseAnd %kb_sh, %c1 : i32\n"
      << "      %k_bshd = spirv.INotEqual %kb_b, %c0 : i32\n"
      << "      %vb_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %vb_b = spirv.BitwiseAnd %vb_sh, %c1 : i32\n"
      << "      %v_bshd = spirv.INotEqual %vb_b, %c0 : i32\n"
      << "      %bb_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "      %bb_b = spirv.BitwiseAnd %bb_sh, %c1 : i32\n"
      << "      %bias_has_b = spirv.INotEqual %bb_b, %c0 : i32\n"
      << "      %bh_sh = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "      %bh_b = spirv.BitwiseAnd %bh_sh, %c1 : i32\n"
      << "      %bias_has_h = spirv.INotEqual %bh_b, %c0 : i32\n"
      << "      %bm_sh = spirv.ShiftRightLogical %flags, %c11 : i32, i32\n"
      << "      %bm_b = spirv.BitwiseAnd %bm_sh, %c1 : i32\n"
      << "      %bias_has_m = spirv.INotEqual %bm_b, %c0 : i32\n"
      << "      %m_id = spirv.UMod %row_id, %M : i32\n"
      << "      %bh_id = spirv.UDiv %row_id, %M : i32\n"
      << "      %h_id = spirv.UMod %bh_id, %H : i32\n"
      << "      %b_id = spirv.UDiv %bh_id, %H : i32\n"
      << "      %hk = spirv.IMul %H, %K : i32\n"
      << "      %hkv = spirv.IMul %H, %Kv : i32\n"
      << "      %mk = spirv.IMul %M, %K : i32\n"
      << "      %nk = spirv.IMul %N, %K : i32\n"
      << "      %nkv = spirv.IMul %N, %Kv : i32\n"
      << "      %q_sm = spirv.Select %q_bshd, %hk, %K : i1, i32\n"
      << "      %q_sh = spirv.Select %q_bshd, %K, %mk : i1, i32\n"
      << "      %q_sb = spirv.IMul %H, %mk : i32\n"
      << "      %k_sm = spirv.Select %k_bshd, %hk, %K : i1, i32\n"
      << "      %k_sh = spirv.Select %k_bshd, %K, %nk : i1, i32\n"
      << "      %k_sb = spirv.IMul %H, %nk : i32\n"
      << "      %v_sm = spirv.Select %v_bshd, %hkv, %Kv : i1, i32\n"
      << "      %v_sh = spirv.Select %v_bshd, %Kv, %nkv : i1, i32\n"
      << "      %v_sb = spirv.IMul %H, %nkv : i32\n"
      << "      %qb0 = spirv.IMul %b_id, %q_sb : i32\n"
      << "      %qb1 = spirv.IMul %h_id, %q_sh : i32\n"
      << "      %qb2 = spirv.IMul %m_id, %q_sm : i32\n"
      << "      %qb01 = spirv.IAdd %qb0, %qb1 : i32\n"
      << "      %q_base = spirv.IAdd %qb01, %qb2 : i32\n"
      << "      %kb0 = spirv.IMul %b_id, %k_sb : i32\n"
      << "      %kb1 = spirv.IMul %h_id, %k_sh : i32\n"
      << "      %k_bh_base = spirv.IAdd %kb0, %kb1 : i32\n"
      << "      %vb0 = spirv.IMul %b_id, %v_sb : i32\n"
      << "      %vb1 = spirv.IMul %h_id, %v_sh : i32\n"
      << "      %v_bh_base = spirv.IAdd %vb0, %vb1 : i32\n"
      << "      %bm_step = spirv.Select %bias_has_m, %bias_sm, %c0 : i1, i32\n"
      << "      %bh_stride_raw = spirv.IMul %M, %bias_sm : i32\n"
      << "      %bh_step = spirv.Select %bias_has_h, %bh_stride_raw, %c0 : i1, i32\n"
      << "      %bb_mult = spirv.Select %bias_has_h, %H, %c1 : i1, i32\n"
      << "      %bb_stride_raw = spirv.IMul %bb_mult, %bh_stride_raw : i32\n"
      << "      %bb_step = spirv.Select %bias_has_b, %bb_stride_raw, %c0 : i1, i32\n"
      << "      %bias_b0 = spirv.IMul %b_id, %bb_step : i32\n"
      << "      %bias_h0 = spirv.IMul %h_id, %bh_step : i32\n"
      << "      %bias_m0 = spirv.IMul %m_id, %bm_step : i32\n"
      << "      %bias_bh = spirv.IAdd %bias_b0, %bias_h0 : i32\n"
      << "      %bias_row_base = spirv.IAdd %bias_bh, %bias_m0 : i32\n"
      << "      %ob_m = spirv.IMul %M, %o_sm : i32\n"
      << "      %ob0 = spirv.IMul %b_id, %ob_m : i32\n"
      << "      %ob1 = spirv.IMul %m_id, %o_sm : i32\n"
      << "      %ob2 = spirv.IMul %h_id, %Kv : i32\n"
      << "      %ob01 = spirv.IAdd %ob0, %ob1 : i32\n"
      << "      %o_base = spirv.IAdd %ob01, %ob2 : i32\n"
      << "      %is_tl = spirv.IEqual %mt, %c1 : i32\n"
      << "      %is_br = spirv.IEqual %mt, %c2 : i32\n"
      << "      %n_minus_m = spirv.ISub %N, %M : i32\n"
      << "      %tl_lim = spirv.IAdd %m_id, %c1 : i32\n"
      << "      %br_lim_s = spirv.IAdd %tl_lim, %n_minus_m : i32\n"
      << "      %br_neg = spirv.SLessThan %br_lim_s, %c0 : i32\n"
      << "      %br_lim = spirv.Select %br_neg, %c0, %br_lim_s : i1, i32\n"
      << "      %c_lim0 = spirv.Select %is_br, %br_lim, %N : i1, i32\n"
      << "      %c_lim1 = spirv.Select %is_tl, %tl_lim, %c_lim0 : i1, i32\n"
      << "      %lim_gt_n = spirv.UGreaterThan %c_lim1, %N : i32\n"
      << "      %n_eff = spirv.Select %lim_gt_n, %N, %c_lim1 : i1, i32\n"
      << "      %scale = spirv.Bitcast %scale_bits : i32 to f32\n"
      << "      %k_gt128 = spirv.UGreaterThan %K, %c128 : i32\n"
      << "      %lane0 = spirv.IEqual %lane, %c0 : i32\n"
      << "      %qd0 = spirv.IAdd %lane, %c0 : i32\n"
      << "      %qd1 = spirv.IAdd %lane, %c32 : i32\n"
      << "      %qd2 = spirv.IAdd %lane, %c64 : i32\n"
      << "      %qd3 = spirv.IAdd %lane, %c96 : i32\n"
      << "      %qok0 = spirv.ULessThan %qd0, %K : i32\n"
      << "      %qok1 = spirv.ULessThan %qd1, %K : i32\n"
      << "      %qok2 = spirv.ULessThan %qd2, %K : i32\n"
      << "      %qok3 = spirv.ULessThan %qd3, %K : i32\n";

  // Preload Q[m, lane + 32*t] into Wave32 VGPRs %v_q0..%v_q3 once per row!
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "      %qel" << ts << " = spirv.IAdd %q_base, %qd" << ts << " : i32\n";
    emit_guarded_load("q" + ts, 2, "%qok" + ts, "%qel" + ts);
    out << "      %qlv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "      spirv.Store \"Function\" %v_q" << ts << ", %qlv" << ts << " : f32\n";
  }
  out << "      %qv0 = spirv.Load \"Function\" %v_q0 : f32\n"
      << "      %qv1 = spirv.Load \"Function\" %v_q1 : f32\n"
      << "      %qv2 = spirv.Load \"Function\" %v_q2 : f32\n"
      << "      %qv3 = spirv.Load \"Function\" %v_q3 : f32\n"
      << "      spirv.Store \"Function\" %v_dv, %c0 : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^dv_hdr\n"
      << "      ^dv_hdr:\n"
      << "        %dv_base = spirv.Load \"Function\" %v_dv : i32\n"
      << "        %dv_lt = spirv.ULessThan %dv_base, %Kv : i32\n"
      << "        spirv.BranchConditional %dv_lt, ^dv_body, ^dv_exit\n"
      << "      ^dv_body:\n"
      << "        %vd0 = spirv.IAdd %dv_base, %qd0 : i32\n"
      << "        %vd1 = spirv.IAdd %dv_base, %qd1 : i32\n"
      << "        %vd2 = spirv.IAdd %dv_base, %qd2 : i32\n"
      << "        %vd3 = spirv.IAdd %dv_base, %qd3 : i32\n"
      << "        %vok0 = spirv.ULessThan %vd0, %Kv : i32\n"
      << "        %vok1 = spirv.ULessThan %vd1, %Kv : i32\n"
      << "        %vok2 = spirv.ULessThan %vd2, %Kv : i32\n"
      << "        %vok3 = spirv.ULessThan %vd3, %Kv : i32\n"
      << "        spirv.Store \"Function\" %v_o0, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_o1, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_o2, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_o3, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_rmax, %neg_inf : f32\n"
      << "        spirv.Store \"Function\" %v_rsum, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^j_hdr\n"
      << "        ^j_hdr:\n"
      << "          %j = spirv.Load \"Function\" %v_j : i32\n"
      << "          %j_lt = spirv.ULessThan %j, %n_eff : i32\n"
      << "          spirv.BranchConditional %j_lt, ^j_body, ^j_exit\n"
      << "        ^j_body:\n"
      << "          %kj_off = spirv.IMul %j, %k_sm : i32\n"
      << "          %k_row = spirv.IAdd %k_bh_base, %kj_off : i32\n"
      << "          spirv.Store \"Function\" %v_pdot, %z_f : f32\n";

  // Coalesced 32-lane K load & dot for K[0..127].
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "          %kel" << ts << " = spirv.IAdd %k_row, %qd" << ts << " : i32\n";
    emit_guarded_load("k" + ts, 3, "%qok" + ts, "%kel" + ts);
    out << "          %kv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "          %pd_prev" << ts << " = spirv.Load \"Function\" %v_pdot : f32\n"
        << "          %pd_new" << ts << " = spirv.GL.Fma %qv" << ts << ", %kv" << ts << ", %pd_prev" << ts << " : f32\n"
        << "          spirv.Store \"Function\" %v_pdot, %pd_new" << ts << " : f32\n";
  }

  // Fallback tail loop only if K > 128 (uniformly skipped when K <= 128!).
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %k_gt128, ^ktail_on, ^ktail_end\n"
      << "          ^ktail_on:\n"
      << "            %dk0 = spirv.IAdd %c128, %lane : i32\n"
      << "            spirv.Store \"Function\" %v_dk, %dk0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^dk_hdr\n"
      << "            ^dk_hdr:\n"
      << "              %dk = spirv.Load \"Function\" %v_dk : i32\n"
      << "              %dk_lt = spirv.ULessThan %dk, %K : i32\n"
      << "              spirv.BranchConditional %dk_lt, ^dk_body, ^dk_exit\n"
      << "            ^dk_body:\n"
      << "              %qel_x = spirv.IAdd %q_base, %dk : i32\n";
  emit_guarded_load("qx", 2, "%dk_lt", "%qel_x");
  out << "              %qvx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "              %kel_x = spirv.IAdd %k_row, %dk : i32\n";
  emit_guarded_load("kx", 3, "%dk_lt", "%kel_x");
  out << "              %kvx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "              %pd_px = spirv.Load \"Function\" %v_pdot : f32\n"
      << "              %pd_nx = spirv.GL.Fma %qvx, %kvx, %pd_px : f32\n"
      << "              spirv.Store \"Function\" %v_pdot, %pd_nx : f32\n"
      << "              spirv.Branch ^dk_cont\n"
      << "            ^dk_cont:\n"
      << "              %dk_nxt = spirv.IAdd %dk, %c32 : i32\n"
      << "              spirv.Store \"Function\" %v_dk, %dk_nxt : i32\n"
      << "              spirv.Branch ^dk_hdr\n"
      << "            ^dk_exit:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ktail_end\n"
      << "          ^ktail_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // Wave32 butterfly reduction: exact dot(Q[m], K[j]) across all 32 lanes!
      << "          %pdot = spirv.Load \"Function\" %v_pdot : f32\n"
      << "          %sh16 = spirv.GroupNonUniformShuffleXor <Subgroup> %pdot, %c16 : f32, i32\n"
      << "          %rd16 = spirv.FAdd %pdot, %sh16 : f32\n"
      << "          %sh8 = spirv.GroupNonUniformShuffleXor <Subgroup> %rd16, %c8 : f32, i32\n"
      << "          %rd8 = spirv.FAdd %rd16, %sh8 : f32\n"
      << "          %sh4 = spirv.GroupNonUniformShuffleXor <Subgroup> %rd8, %c4 : f32, i32\n"
      << "          %rd4 = spirv.FAdd %rd8, %sh4 : f32\n"
      << "          %sh2 = spirv.GroupNonUniformShuffleXor <Subgroup> %rd4, %c2 : f32, i32\n"
      << "          %rd2 = spirv.FAdd %rd4, %sh2 : f32\n"
      << "          %sh1 = spirv.GroupNonUniformShuffleXor <Subgroup> %rd2, %c1 : f32, i32\n"
      << "          %dot = spirv.FAdd %rd2, %sh1 : f32\n"
      << "          %sc0 = spirv.FMul %dot, %scale : f32\n"
      << "          spirv.Store \"Function\" %v_bias, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_bias, ^bias_on, ^bias_end\n"
      << "          ^bias_on:\n"
      << "            %b_el = spirv.IAdd %bias_row_base, %j : i32\n";
  emit_guarded_load("bi", 5, "%has_bias", "%b_el");
  out << "            %bv = spirv.Load \"Function\" %v_tmp : f32\n"
      << "            spirv.Store \"Function\" %v_bias, %bv : f32\n"
      << "            spirv.Branch ^bias_end\n"
      << "          ^bias_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %bval = spirv.Load \"Function\" %v_bias : f32\n"
      << "          %sc = spirv.FAdd %sc0, %bval : f32\n"
      << "          %valid_sc = spirv.FOrdGreaterThan %sc, %neg_huge : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %valid_sc, ^sc_ok, ^sc_end\n"
      << "          ^sc_ok:\n"
      << "            %mx = spirv.Load \"Function\" %v_rmax : f32\n"
      << "            %sm = spirv.Load \"Function\" %v_rsum : f32\n"
      << "            %gt = spirv.FOrdGreaterThan %sc, %mx : f32\n"
      << "            %mx2 = spirv.Select %gt, %sc, %mx : i1, f32\n"
      << "            %had_prev = spirv.FOrdGreaterThan %mx, %neg_huge : f32\n"
      << "            %dm = spirv.FSub %mx, %mx2 : f32\n"
      << "            %alpha_raw = spirv.GL.Exp %dm : f32\n"
      << "            %alpha = spirv.Select %had_prev, %alpha_raw, %z_f : i1, f32\n"
      << "            %ds = spirv.FSub %sc, %mx2 : f32\n"
      << "            %w = spirv.GL.Exp %ds : f32\n"
      << "            %sm2 = spirv.GL.Fma %sm, %alpha, %w : f32\n"
      << "            spirv.Store \"Function\" %v_rmax, %mx2 : f32\n"
      << "            spirv.Store \"Function\" %v_rsum, %sm2 : f32\n"
      << "            %vj_off = spirv.IMul %j, %v_sm : i32\n"
      << "            %v_row = spirv.IAdd %v_bh_base, %vj_off : i32\n";

  // Coalesced 32-lane V load & online O update in the EXACT same single pass!
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "            %vel" << ts << " = spirv.IAdd %v_row, %vd" << ts << " : i32\n";
    emit_guarded_load("v" + ts, 4, "%vok" + ts, "%vel" + ts);
    out << "            %vv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "            %oo" << ts << " = spirv.Load \"Function\" %v_o" << ts << " : f32\n"
        << "            %os" << ts << " = spirv.FMul %oo" << ts << ", %alpha : f32\n"
        << "            %on" << ts << " = spirv.GL.Fma %w, %vv" << ts << ", %os" << ts << " : f32\n"
        << "            spirv.Store \"Function\" %v_o" << ts << ", %on" << ts << " : f32\n";
  }

  out << "            spirv.Branch ^sc_end\n"
      << "          ^sc_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^j_cont\n"
      << "        ^j_cont:\n"
      << "          %j_nxt = spirv.IAdd %j, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_j, %j_nxt : i32\n"
      << "          spirv.Branch ^j_hdr\n"
      << "        ^j_exit:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Final normalization + coalesced writeback for this dv_base chunk!
      << "        %f_rmax = spirv.Load \"Function\" %v_rmax : f32\n"
      << "        %f_rsum = spirv.Load \"Function\" %v_rsum : f32\n"
      << "        %row_valid = spirv.FOrdGreaterThan %f_rsum, %z_f : f32\n"
      << "        %safe_sum = spirv.Select %row_valid, %f_rsum, %one_f : i1, f32\n"
      << "        %inv_raw = spirv.FDiv %one_f, %safe_sum : f32\n"
      << "        %inv_sum = spirv.Select %row_valid, %inv_raw, %z_f : i1, f32\n";

  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %vok" << ts << ", ^st_ok_" << ts << ", ^st_end_" << ts << "\n"
        << "        ^st_ok_" << ts << ":\n"
        << "          %ov_raw" << ts << " = spirv.Load \"Function\" %v_o" << ts << " : f32\n"
        << "          %ov" << ts << " = spirv.FMul %ov_raw" << ts << ", %inv_sum : f32\n"
        << "          %o_el" << ts << " = spirv.IAdd %o_base, %vd" << ts << " : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^st_f32_" << ts << ", ^st_16_" << ts << "\n"
        << "          ^st_f32_" << ts << ":\n"
        << "            %op32_" << ts << " = spirv.AccessChain %b0_f32[%c0, %o_el" << ts
        << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %op32_" << ts << ", %ov" << ts << " : f32\n"
        << "            spirv.Branch ^st_dt_" << ts << "\n"
        << "          ^st_16_" << ts << ":\n"
        << "            %op16_" << ts << " = spirv.AccessChain %b0_i16[%c0, %o_el" << ts
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^st_bf_" << ts << ", ^st_hf_" << ts << "\n"
        << "            ^st_bf_" << ts << ":\n"
        << "              %rb_" << ts << " = spirv.Bitcast %ov" << ts << " : f32 to i32\n"
        << "              %rsh_" << ts << " = spirv.ShiftRightLogical %rb_" << ts << ", %c16 : i32, i32\n"
        << "              %rlsb_" << ts << " = spirv.BitwiseAnd %rsh_" << ts << ", %c1 : i32\n"
        << "              %rbias_" << ts << " = spirv.IAdd %rlsb_" << ts << ", %c_7fff : i32\n"
        << "              %rsum_" << ts << " = spirv.IAdd %rb_" << ts << ", %rbias_" << ts << " : i32\n"
        << "              %rrnd_" << ts << " = spirv.ShiftRightLogical %rsum_" << ts << ", %c16 : i32, i32\n"
        << "              %obf_" << ts << " = spirv.UConvert %rrnd_" << ts << " : i32 to i16\n"
        << "              spirv.Store \"StorageBuffer\" %op16_" << ts << ", %obf_" << ts << " : i16\n"
        << "              spirv.Branch ^st_16d_" << ts << "\n"
        << "            ^st_hf_" << ts << ":\n"
        << "              %ohf_" << ts << " = spirv.FConvert %ov" << ts << " : f32 to f16\n"
        << "              %ohu_" << ts << " = spirv.Bitcast %ohf_" << ts << " : f16 to i16\n"
        << "              spirv.Store \"StorageBuffer\" %op16_" << ts << ", %ohu_" << ts << " : i16\n"
        << "              spirv.Branch ^st_16d_" << ts << "\n"
        << "            ^st_16d_" << ts << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^st_dt_" << ts << "\n"
        << "          ^st_dt_" << ts << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^st_end_" << ts << "\n"
        << "        ^st_end_" << ts << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  }

  // Write LSE once on dv_base == 0, lane == 0 (when write_lse != 0).
  out << "        %dv_zero = spirv.IEqual %dv_base, %c0 : i32\n"
      << "        %lse_c0 = spirv.LogicalAnd %write_lse, %lane0 : i1\n"
      << "        %lse_do = spirv.LogicalAnd %lse_c0, %dv_zero : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %lse_do, ^lse_w, ^lse_end\n"
      << "        ^lse_w:\n"
      << "          %mp31 = spirv.IAdd %M, %c31 : i32\n"
      << "          %lse_q = spirv.UDiv %mp31, %c32 : i32\n"
      << "          %lse_dim = spirv.IMul %lse_q, %c32 : i32\n"
      << "          %lse_bh = spirv.IMul %bh_id, %lse_dim : i32\n"
      << "          %lse_el = spirv.IAdd %lse_bh, %m_id : i32\n"
      << "          %log_s = spirv.GL.Log %safe_sum : f32\n"
      << "          %lse_raw = spirv.FAdd %f_rmax, %log_s : f32\n"
      << "          %lse_val = spirv.Select %row_valid, %lse_raw, %z_f : i1, f32\n"
      << "          %lse_p = spirv.AccessChain %b1_f32[%c0, %lse_el] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %lse_p, %lse_val : f32\n"
      << "          spirv.Branch ^lse_end\n"
      << "        ^lse_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^dv_cont\n"
      << "      ^dv_cont:\n"
      << "        %dv_nxt = spirv.IAdd %dv_base, %c128 : i32\n"
      << "        spirv.Store \"Function\" %v_dv, %dv_nxt : i32\n"
      << "        spirv.Branch ^dv_hdr\n"
      << "      ^dv_exit:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done_all\n"
      << "    ^done_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__";
  for (std::size_t i = 0U; i < 6U; ++i) {
    out << ", @arg" << i << "_f32, @arg" << i;
  }
  for (std::size_t i = 6U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_general_fmha_bwd_wave32_spirv_mlir(const compiler::Kernel& kernel) {
  // Direct SPIR-V 1.6 Wave32 Cooperative Single-Pass FlashAttention Backward:
  //   128 threads = 4 Wave32 subgroups, 1 Wave32 per row (4 rows / workgroup), 0 bytes LDS.
  //   Replaces the O(M * N * K * (K + Kv)) scalar f64 fallback with coalesced 32-lane loads,
  //   VGPR-resident Q/K/V/dO caching (reusing loaded K[j] / Q[mi] with zero extra loads for
  //   D <= 128), and 5-op Wave32 butterfly reductions across all 4 backward phases:
  //     mode 3: delta[b, h, m] = dot(dO[m], O[m])
  //     mode 0: dQ[b, h, m, :] = scale * sum_j dS[m, j] * K[j, :]
  //     mode 1: dK[b, h, n, :] = scale * sum_m dS[m, n] * Q[m, :]
  //     mode 2: dV[b, h, n, :] = sum_m P[m, n] * dO[m, :]
  //   Supports FP32/BF16/FP16, independent BHSD/BSHD layouts, NoMask/CausalTopLeft/
  //   CausalBottomRight, broadcast attn_bias, arbitrary K/Kv, and zero-trip empty-row safety.
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ") : " << sbF32 << "\n";
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI16 << "\n";
  }
  for (std::size_t i = 8U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  for (int t = 0; t < 4; ++t) {
    out << "    %v_a" << t << " = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_b" << t << " = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_c" << t << " = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_acc" << t << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
  }
  out << "    %v_pdot = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_pdot2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_tmp = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_bias = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_dbase = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_iter = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tail = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c11 = spirv.Constant 11 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c13 = spirv.Constant 13 : i32\n"
      << "    %c14 = spirv.Constant 14 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c96 = spirv.Constant 96 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %neg_huge = spirv.Constant -1.000000e+37 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %lid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %sg_id = spirv.ShiftRightLogical %lid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %lid, %c31 : i32\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "    %row_id = spirv.IAdd %wbase, %sg_id : i32\n";

  for (std::size_t i = 0U; i < 8U; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << sbF32 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << " : " << sbI16 << "\n";
  }
  const char* const s_names[8] = {
      "total_rows", "flags", "scale_bits", "pack_hm", "pack_nk", "pack_kv_lse", "del_sh", "bias_sm"};
  for (std::size_t si = 0U; si < 8U; ++si) {
    const std::size_t ai = 8U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << sbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << sbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  auto emit_guarded_load = [&](const std::string& tag, int bidx, const std::string& cond_ssa,
                               const std::string& idx_ssa) {
    out << "          spirv.Store \"Function\" %v_tmp, %z_f : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional " << cond_ssa << ", ^ld_ok_" << tag << ", ^ld_end_" << tag << "\n"
        << "          ^ld_ok_" << tag << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^ld_f32_" << tag << ", ^ld_16_" << tag << "\n"
        << "            ^ld_f32_" << tag << ":\n"
        << "              %lp32_" << tag << " = spirv.AccessChain %b" << bidx << "_f32[%c0, " << idx_ssa
        << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << tag << " = spirv.Load \"StorageBuffer\" %lp32_" << tag << " : f32\n"
        << "              spirv.Store \"Function\" %v_tmp, %lv32_" << tag << " : f32\n"
        << "              spirv.Branch ^ld_dt_" << tag << "\n"
        << "            ^ld_16_" << tag << ":\n"
        << "              %lp16_" << tag << " = spirv.AccessChain %b" << bidx << "_i16[%c0, " << idx_ssa
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lv16_" << tag << " = spirv.Load \"StorageBuffer\" %lp16_" << tag << " : i16\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^ld_bf_" << tag << ", ^ld_hf_" << tag << "\n"
        << "              ^ld_bf_" << tag << ":\n"
        << "                %lu_" << tag << " = spirv.UConvert %lv16_" << tag << " : i16 to i32\n"
        << "                %lsh_" << tag << " = spirv.ShiftLeftLogical %lu_" << tag << ", %c16 : i32, i32\n"
        << "                %lbf_" << tag << " = spirv.Bitcast %lsh_" << tag << " : i32 to f32\n"
        << "                spirv.Store \"Function\" %v_tmp, %lbf_" << tag << " : f32\n"
        << "                spirv.Branch ^ld_16d_" << tag << "\n"
        << "              ^ld_hf_" << tag << ":\n"
        << "                %lhf16_" << tag << " = spirv.Bitcast %lv16_" << tag << " : i16 to f16\n"
        << "                %lhf_" << tag << " = spirv.FConvert %lhf16_" << tag << " : f16 to f32\n"
        << "                spirv.Store \"Function\" %v_tmp, %lhf_" << tag << " : f32\n"
        << "                spirv.Branch ^ld_16d_" << tag << "\n"
        << "              ^ld_16d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^ld_dt_" << tag << "\n"
        << "            ^ld_dt_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ld_end_" << tag << "\n"
        << "          ^ld_end_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  auto emit_guarded_store_dst = [&](const std::string& tag, const std::string& cond_ssa,
                                    const std::string& idx_ssa, const std::string& val_ssa) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional " << cond_ssa << ", ^st_ok_" << tag << ", ^st_end_" << tag << "\n"
        << "          ^st_ok_" << tag << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^st_f32_" << tag << ", ^st_16_" << tag << "\n"
        << "            ^st_f32_" << tag << ":\n"
        << "              %sp32_" << tag << " = spirv.AccessChain %b0_f32[%c0, " << idx_ssa
        << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp32_" << tag << ", " << val_ssa << " : f32\n"
        << "              spirv.Branch ^st_dt_" << tag << "\n"
        << "            ^st_16_" << tag << ":\n"
        << "              %sp16_" << tag << " = spirv.AccessChain %b0_i16[%c0, " << idx_ssa
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^st_bf_" << tag << ", ^st_hf_" << tag << "\n"
        << "              ^st_bf_" << tag << ":\n"
        << "                %sb_" << tag << " = spirv.Bitcast " << val_ssa << " : f32 to i32\n"
        << "                %ssh_" << tag << " = spirv.ShiftRightLogical %sb_" << tag << ", %c16 : i32, i32\n"
        << "                %slsb_" << tag << " = spirv.BitwiseAnd %ssh_" << tag << ", %c1 : i32\n"
        << "                %sbias_" << tag << " = spirv.IAdd %slsb_" << tag << ", %c_7fff : i32\n"
        << "                %ssum_" << tag << " = spirv.IAdd %sb_" << tag << ", %sbias_" << tag << " : i32\n"
        << "                %srnd_" << tag << " = spirv.ShiftRightLogical %ssum_" << tag << ", %c16 : i32, i32\n"
        << "                %sbf_" << tag << " = spirv.UConvert %srnd_" << tag << " : i32 to i16\n"
        << "                spirv.Store \"StorageBuffer\" %sp16_" << tag << ", %sbf_" << tag << " : i16\n"
        << "                spirv.Branch ^st_16d_" << tag << "\n"
        << "              ^st_hf_" << tag << ":\n"
        << "                %shf_" << tag << " = spirv.FConvert " << val_ssa << " : f32 to f16\n"
        << "                %shu_" << tag << " = spirv.Bitcast %shf_" << tag << " : f16 to i16\n"
        << "                spirv.Store \"StorageBuffer\" %sp16_" << tag << ", %shu_" << tag << " : i16\n"
        << "                spirv.Branch ^st_16d_" << tag << "\n"
        << "              ^st_16d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^st_dt_" << tag << "\n"
        << "            ^st_dt_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^st_end_" << tag << "\n"
        << "          ^st_end_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  auto emit_wave32_sum = [&](const std::string& tag, const std::string& in_ssa,
                             const std::string& out_ssa) {
    out << "          %sh16_" << tag << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_ssa << ", %c16 : f32, i32\n"
        << "          %rd16_" << tag << " = spirv.FAdd " << in_ssa << ", %sh16_" << tag << " : f32\n"
        << "          %sh8_" << tag << " = spirv.GroupNonUniformShuffleXor <Subgroup> %rd16_" << tag << ", %c8 : f32, i32\n"
        << "          %rd8_" << tag << " = spirv.FAdd %rd16_" << tag << ", %sh8_" << tag << " : f32\n"
        << "          %sh4_" << tag << " = spirv.GroupNonUniformShuffleXor <Subgroup> %rd8_" << tag << ", %c4 : f32, i32\n"
        << "          %rd4_" << tag << " = spirv.FAdd %rd8_" << tag << ", %sh4_" << tag << " : f32\n"
        << "          %sh2_" << tag << " = spirv.GroupNonUniformShuffleXor <Subgroup> %rd4_" << tag << ", %c2 : f32, i32\n"
        << "          %rd2_" << tag << " = spirv.FAdd %rd4_" << tag << ", %sh2_" << tag << " : f32\n"
        << "          %sh1_" << tag << " = spirv.GroupNonUniformShuffleXor <Subgroup> %rd2_" << tag << ", %c1 : f32, i32\n"
        << "          " << out_ssa << " = spirv.FAdd %rd2_" << tag << ", %sh1_" << tag << " : f32\n";
  };

  out << "    %row_ok = spirv.ULessThan %row_id, %total_rows : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %row_ok, ^active, ^done_all\n"
      << "    ^active:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %mt_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %mt = spirv.BitwiseAnd %mt_sh, %c3 : i32\n"
      << "      %hb_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "      %hb_b = spirv.BitwiseAnd %hb_sh, %c1 : i32\n"
      << "      %has_bias = spirv.INotEqual %hb_b, %c0 : i32\n"
      << "      %md_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %mode = spirv.BitwiseAnd %md_sh, %c3 : i32\n"
      << "      %qb_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %qb_b = spirv.BitwiseAnd %qb_sh, %c1 : i32\n"
      << "      %q_bshd = spirv.INotEqual %qb_b, %c0 : i32\n"
      << "      %kb_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %kb_b = spirv.BitwiseAnd %kb_sh, %c1 : i32\n"
      << "      %k_bshd = spirv.INotEqual %kb_b, %c0 : i32\n"
      << "      %vb_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "      %vb_b = spirv.BitwiseAnd %vb_sh, %c1 : i32\n"
      << "      %v_bshd = spirv.INotEqual %vb_b, %c0 : i32\n"
      << "      %gb_sh = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "      %gb_b = spirv.BitwiseAnd %gb_sh, %c1 : i32\n"
      << "      %go_bshd = spirv.INotEqual %gb_b, %c0 : i32\n"
      << "      %db_sh = spirv.ShiftRightLogical %flags, %c11 : i32, i32\n"
      << "      %db_b = spirv.BitwiseAnd %db_sh, %c1 : i32\n"
      << "      %dst_bshd = spirv.INotEqual %db_b, %c0 : i32\n"
      << "      %bb_sh = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "      %bb_b = spirv.BitwiseAnd %bb_sh, %c1 : i32\n"
      << "      %bias_has_b = spirv.INotEqual %bb_b, %c0 : i32\n"
      << "      %bh_sh = spirv.ShiftRightLogical %flags, %c13 : i32, i32\n"
      << "      %bh_b = spirv.BitwiseAnd %bh_sh, %c1 : i32\n"
      << "      %bias_has_h = spirv.INotEqual %bh_b, %c0 : i32\n"
      << "      %bm_sh = spirv.ShiftRightLogical %flags, %c14 : i32, i32\n"
      << "      %bm_b = spirv.BitwiseAnd %bm_sh, %c1 : i32\n"
      << "      %bias_has_m = spirv.INotEqual %bm_b, %c0 : i32\n"
      << "      %H = spirv.BitwiseAnd %pack_hm, %c_ffff : i32\n"
      << "      %M = spirv.ShiftRightLogical %pack_hm, %c16 : i32, i32\n"
      << "      %N = spirv.BitwiseAnd %pack_nk, %c_ffff : i32\n"
      << "      %K = spirv.ShiftRightLogical %pack_nk, %c16 : i32, i32\n"
      << "      %Kv = spirv.BitwiseAnd %pack_kv_lse, %c_ffff : i32\n"
      << "      %lse_sh = spirv.ShiftRightLogical %pack_kv_lse, %c16 : i32, i32\n"
      << "      %scale = spirv.Bitcast %scale_bits : i32 to f32\n"
      << "      %hk = spirv.IMul %H, %K : i32\n"
      << "      %hkv = spirv.IMul %H, %Kv : i32\n"
      << "      %mk = spirv.IMul %M, %K : i32\n"
      << "      %mkv = spirv.IMul %M, %Kv : i32\n"
      << "      %nk = spirv.IMul %N, %K : i32\n"
      << "      %nkv = spirv.IMul %N, %Kv : i32\n"
      << "      %q_sm = spirv.Select %q_bshd, %hk, %K : i1, i32\n"
      << "      %q_sh = spirv.Select %q_bshd, %K, %mk : i1, i32\n"
      << "      %q_sb = spirv.IMul %H, %mk : i32\n"
      << "      %k_sm = spirv.Select %k_bshd, %hk, %K : i1, i32\n"
      << "      %k_sh = spirv.Select %k_bshd, %K, %nk : i1, i32\n"
      << "      %k_sb = spirv.IMul %H, %nk : i32\n"
      << "      %v_sm = spirv.Select %v_bshd, %hkv, %Kv : i1, i32\n"
      << "      %v_sh = spirv.Select %v_bshd, %Kv, %nkv : i1, i32\n"
      << "      %v_sb = spirv.IMul %H, %nkv : i32\n"
      << "      %go_sm = spirv.Select %go_bshd, %hkv, %Kv : i1, i32\n"
      << "      %go_sh = spirv.Select %go_bshd, %Kv, %mkv : i1, i32\n"
      << "      %go_sb = spirv.IMul %H, %mkv : i32\n"
      << "      %bm_step = spirv.Select %bias_has_m, %bias_sm, %c0 : i1, i32\n"
      << "      %bh_stride_raw = spirv.IMul %M, %bias_sm : i32\n"
      << "      %bh_step = spirv.Select %bias_has_h, %bh_stride_raw, %c0 : i1, i32\n"
      << "      %bb_mult = spirv.Select %bias_has_h, %H, %c1 : i1, i32\n"
      << "      %bb_stride_raw = spirv.IMul %bb_mult, %bh_stride_raw : i32\n"
      << "      %bb_step = spirv.Select %bias_has_b, %bb_stride_raw, %c0 : i1, i32\n"
      << "      %is_tl = spirv.IEqual %mt, %c1 : i32\n"
      << "      %is_br = spirv.IEqual %mt, %c2 : i32\n"
      << "      %n_minus_m = spirv.ISub %N, %M : i32\n"
      << "      %k_gt128 = spirv.UGreaterThan %K, %c128 : i32\n"
      << "      %kv_gt128 = spirv.UGreaterThan %Kv, %c128 : i32\n"
      << "      %lane0 = spirv.IEqual %lane, %c0 : i32\n"
      << "      %ld0 = spirv.IAdd %lane, %c0 : i32\n"
      << "      %ld1 = spirv.IAdd %lane, %c32 : i32\n"
      << "      %ld2 = spirv.IAdd %lane, %c64 : i32\n"
      << "      %ld3 = spirv.IAdd %lane, %c96 : i32\n"
      << "      %kok0 = spirv.ULessThan %ld0, %K : i32\n"
      << "      %kok1 = spirv.ULessThan %ld1, %K : i32\n"
      << "      %kok2 = spirv.ULessThan %ld2, %K : i32\n"
      << "      %kok3 = spirv.ULessThan %ld3, %K : i32\n"
      << "      %kvok0 = spirv.ULessThan %ld0, %Kv : i32\n"
      << "      %kvok1 = spirv.ULessThan %ld1, %Kv : i32\n"
      << "      %kvok2 = spirv.ULessThan %ld2, %Kv : i32\n"
      << "      %kvok3 = spirv.ULessThan %ld3, %Kv : i32\n"
      << "      %is_delta = spirv.IEqual %mode, %c3 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_delta, ^mode_delta, ^mode_grad\n"
      // ==================== MODE 3: delta[b, h, m] = dot(dO[m], O[m]) ====================
      << "      ^mode_delta:\n"
      << "        %dm_id = spirv.UMod %row_id, %M : i32\n"
      << "        %dbh_id = spirv.UDiv %row_id, %M : i32\n"
      << "        %dh_id = spirv.UMod %dbh_id, %H : i32\n"
      << "        %db_id = spirv.UDiv %dbh_id, %H : i32\n"
      << "        %dgob0 = spirv.IMul %db_id, %go_sb : i32\n"
      << "        %dgob1 = spirv.IMul %dh_id, %go_sh : i32\n"
      << "        %dgob2 = spirv.IMul %dm_id, %go_sm : i32\n"
      << "        %dgob01 = spirv.IAdd %dgob0, %dgob1 : i32\n"
      << "        %dgo_row = spirv.IAdd %dgob01, %dgob2 : i32\n"
      << "        %do_sm = spirv.Select %dst_bshd, %hkv, %Kv : i1, i32\n"
      << "        %do_sh = spirv.Select %dst_bshd, %Kv, %mkv : i1, i32\n"
      << "        %do_sb = spirv.IMul %H, %mkv : i32\n"
      << "        %dob0 = spirv.IMul %db_id, %do_sb : i32\n"
      << "        %dob1 = spirv.IMul %dh_id, %do_sh : i32\n"
      << "        %dob2 = spirv.IMul %dm_id, %do_sm : i32\n"
      << "        %dob01 = spirv.IAdd %dob0, %dob1 : i32\n"
      << "        %do_row = spirv.IAdd %dob01, %dob2 : i32\n"
      << "        spirv.Store \"Function\" %v_pdot, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_tail, %lane : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^del_hdr\n"
      << "        ^del_hdr:\n"
      << "          %del_dv = spirv.Load \"Function\" %v_tail : i32\n"
      << "          %del_lt = spirv.ULessThan %del_dv, %Kv : i32\n"
      << "          spirv.BranchConditional %del_lt, ^del_body, ^del_exit\n"
      << "        ^del_body:\n"
      << "          %del_goe = spirv.IAdd %dgo_row, %del_dv : i32\n";
  emit_guarded_load("del_go", 4, "%del_lt", "%del_goe");
  out << "          %del_gov = spirv.Load \"Function\" %v_tmp : f32\n"
      << "          %del_oe = spirv.IAdd %do_row, %del_dv : i32\n";
  emit_guarded_load("del_o", 6, "%del_lt", "%del_oe");
  out << "          %del_ov = spirv.Load \"Function\" %v_tmp : f32\n"
      << "          %del_prev = spirv.Load \"Function\" %v_pdot : f32\n"
      << "          %del_next = spirv.GL.Fma %del_gov, %del_ov, %del_prev : f32\n"
      << "          spirv.Store \"Function\" %v_pdot, %del_next : f32\n"
      << "          spirv.Branch ^del_cont\n"
      << "        ^del_cont:\n"
      << "          %del_dvn = spirv.IAdd %del_dv, %c32 : i32\n"
      << "          spirv.Store \"Function\" %v_tail, %del_dvn : i32\n"
      << "          spirv.Branch ^del_hdr\n"
      << "        ^del_exit:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %del_part = spirv.Load \"Function\" %v_pdot : f32\n";
  emit_wave32_sum("del", "%del_part", "%del_total");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %lane0, ^del_st, ^del_st_end\n"
      << "        ^del_st:\n"
      << "          %del_bh0 = spirv.IMul %dbh_id, %del_sh : i32\n"
      << "          %del_el0 = spirv.IAdd %del_bh0, %dm_id : i32\n"
      << "          %del_p = spirv.AccessChain %b0_f32[%c0, %del_el0] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %del_p, %del_total : f32\n"
      << "          spirv.Branch ^del_st_end\n"
      << "        ^del_st_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^mode_done\n"
      << "      ^mode_grad:\n"
      << "        %is_dq = spirv.IEqual %mode, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_dq, ^mode_dq, ^mode_dkv\n"
      // ==================== MODE 0: dQ (1 Wave32 per query row m) ====================
      << "        ^mode_dq:\n"
      << "          %qm_id = spirv.UMod %row_id, %M : i32\n"
      << "          %qbh_id = spirv.UDiv %row_id, %M : i32\n"
      << "          %qh_id = spirv.UMod %qbh_id, %H : i32\n"
      << "          %qb_id = spirv.UDiv %qbh_id, %H : i32\n"
      << "          %qqb0 = spirv.IMul %qb_id, %q_sb : i32\n"
      << "          %qqb1 = spirv.IMul %qh_id, %q_sh : i32\n"
      << "          %qqb2 = spirv.IMul %qm_id, %q_sm : i32\n"
      << "          %qqb01 = spirv.IAdd %qqb0, %qqb1 : i32\n"
      << "          %dq_q_row = spirv.IAdd %qqb01, %qqb2 : i32\n"
      << "          %qgob0 = spirv.IMul %qb_id, %go_sb : i32\n"
      << "          %qgob1 = spirv.IMul %qh_id, %go_sh : i32\n"
      << "          %qgob2 = spirv.IMul %qm_id, %go_sm : i32\n"
      << "          %qgob01 = spirv.IAdd %qgob0, %qgob1 : i32\n"
      << "          %dq_go_row = spirv.IAdd %qgob01, %qgob2 : i32\n"
      << "          %qkb0 = spirv.IMul %qb_id, %k_sb : i32\n"
      << "          %qkb1 = spirv.IMul %qh_id, %k_sh : i32\n"
      << "          %dq_k_bh = spirv.IAdd %qkb0, %qkb1 : i32\n"
      << "          %qvb0 = spirv.IMul %qb_id, %v_sb : i32\n"
      << "          %qvb1 = spirv.IMul %qh_id, %v_sh : i32\n"
      << "          %dq_v_bh = spirv.IAdd %qvb0, %qvb1 : i32\n"
      << "          %qlse_bh = spirv.IMul %qbh_id, %lse_sh : i32\n"
      << "          %qlse_el = spirv.IAdd %qlse_bh, %qm_id : i32\n"
      << "          %qlse_p = spirv.AccessChain %b5_f32[%c0, %qlse_el] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %dq_lse = spirv.Load \"StorageBuffer\" %qlse_p : f32\n"
      << "          %qdel_bh = spirv.IMul %qbh_id, %del_sh : i32\n"
      << "          %qdel_el = spirv.IAdd %qdel_bh, %qm_id : i32\n"
      << "          %qdel_p = spirv.AccessChain %b6_f32[%c0, %qdel_el] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %dq_del = spirv.Load \"StorageBuffer\" %qdel_p : f32\n"
      << "          %qbb0 = spirv.IMul %qb_id, %bb_step : i32\n"
      << "          %qbh0 = spirv.IMul %qh_id, %bh_step : i32\n"
      << "          %qbm0 = spirv.IMul %qm_id, %bm_step : i32\n"
      << "          %qbbh = spirv.IAdd %qbb0, %qbh0 : i32\n"
      << "          %dq_bias_row = spirv.IAdd %qbbh, %qbm0 : i32\n"
      << "          %qtl_lim = spirv.IAdd %qm_id, %c1 : i32\n"
      << "          %qbr_s = spirv.IAdd %qtl_lim, %n_minus_m : i32\n"
      << "          %qbr_neg = spirv.SLessThan %qbr_s, %c0 : i32\n"
      << "          %qbr_lim = spirv.Select %qbr_neg, %c0, %qbr_s : i1, i32\n"
      << "          %qc_l0 = spirv.Select %is_br, %qbr_lim, %N : i1, i32\n"
      << "          %qc_l1 = spirv.Select %is_tl, %qtl_lim, %qc_l0 : i1, i32\n"
      << "          %ql_gt = spirv.UGreaterThan %qc_l1, %N : i32\n"
      << "          %dq_n_eff = spirv.Select %ql_gt, %N, %qc_l1 : i1, i32\n"
      << "          %dq_sm = spirv.Select %dst_bshd, %hk, %K : i1, i32\n"
      << "          %dq_sh = spirv.Select %dst_bshd, %K, %mk : i1, i32\n"
      << "          %dq_sb = spirv.IMul %H, %mk : i32\n"
      << "          %dqd0 = spirv.IMul %qb_id, %dq_sb : i32\n"
      << "          %dqd1 = spirv.IMul %qh_id, %dq_sh : i32\n"
      << "          %dqd2 = spirv.IMul %qm_id, %dq_sm : i32\n"
      << "          %dqd01 = spirv.IAdd %dqd0, %dqd1 : i32\n"
      << "          %dq_dst_row = spirv.IAdd %dqd01, %dqd2 : i32\n";
  // Preload Q[m, 0..127] into %v_a0..3 and dO[m, 0..127] into %v_b0..3.
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "          %dq_qel" << ts << " = spirv.IAdd %dq_q_row, %ld" << ts << " : i32\n";
    emit_guarded_load("dq_q" + ts, 1, "%kok" + ts, "%dq_qel" + ts);
    out << "          %dq_qv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "          spirv.Store \"Function\" %v_a" << ts << ", %dq_qv" << ts << " : f32\n"
        << "          %dq_goel" << ts << " = spirv.IAdd %dq_go_row, %ld" << ts << " : i32\n";
    emit_guarded_load("dq_go" + ts, 4, "%kvok" + ts, "%dq_goel" + ts);
    out << "          %dq_gov" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "          spirv.Store \"Function\" %v_b" << ts << ", %dq_gov" << ts << " : f32\n";
  }
  for (int t = 0; t < 4; ++t) {
    out << "          %dq_qa" << t << " = spirv.Load \"Function\" %v_a" << t << " : f32\n"
        << "          %dq_gob" << t << " = spirv.Load \"Function\" %v_b" << t << " : f32\n";
  }
  out << "          spirv.Store \"Function\" %v_dbase, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^dq_db_hdr\n"
      << "          ^dq_db_hdr:\n"
      << "            %dq_db = spirv.Load \"Function\" %v_dbase : i32\n"
      << "            %dq_db_lt = spirv.ULessThan %dq_db, %K : i32\n"
      << "            spirv.BranchConditional %dq_db_lt, ^dq_db_body, ^dq_db_exit\n"
      << "          ^dq_db_body:\n"
      << "            %dq_db0 = spirv.IEqual %dq_db, %c0 : i32\n";
  for (int t = 0; t < 4; ++t) {
    out << "            %dq_cd" << t << " = spirv.IAdd %dq_db, %ld" << t << " : i32\n"
        << "            %dq_cok" << t << " = spirv.ULessThan %dq_cd" << t << ", %K : i32\n"
        << "            spirv.Store \"Function\" %v_acc" << t << ", %z_f : f32\n";
  }
  out << "            spirv.Store \"Function\" %v_iter, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^dq_j_hdr\n"
      << "            ^dq_j_hdr:\n"
      << "              %dq_j = spirv.Load \"Function\" %v_iter : i32\n"
      << "              %dq_j_lt = spirv.ULessThan %dq_j, %dq_n_eff : i32\n"
      << "              spirv.BranchConditional %dq_j_lt, ^dq_j_body, ^dq_j_exit\n"
      << "            ^dq_j_body:\n"
      << "              %dq_kj = spirv.IMul %dq_j, %k_sm : i32\n"
      << "              %dq_k_row = spirv.IAdd %dq_k_bh, %dq_kj : i32\n"
      << "              %dq_vj = spirv.IMul %dq_j, %v_sm : i32\n"
      << "              %dq_v_row = spirv.IAdd %dq_v_bh, %dq_vj : i32\n"
      << "              spirv.Store \"Function\" %v_pdot, %z_f : f32\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "              %dq_kel" << ts << " = spirv.IAdd %dq_k_row, %ld" << ts << " : i32\n";
    emit_guarded_load("dq_k" + ts, 2, "%kok" + ts, "%dq_kel" + ts);
    out << "              %dq_kv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "              spirv.Store \"Function\" %v_c" << ts << ", %dq_kv" << ts << " : f32\n"
        << "              %dq_pdp" << ts << " = spirv.Load \"Function\" %v_pdot : f32\n"
        << "              %dq_pdn" << ts << " = spirv.GL.Fma %dq_qa" << ts << ", %dq_kv" << ts << ", %dq_pdp" << ts << " : f32\n"
        << "              spirv.Store \"Function\" %v_pdot, %dq_pdn" << ts << " : f32\n";
  }
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %k_gt128, ^dq_kt_on, ^dq_kt_end\n"
      << "              ^dq_kt_on:\n"
      << "                %dq_dk0 = spirv.IAdd %c128, %lane : i32\n"
      << "                spirv.Store \"Function\" %v_tail, %dq_dk0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^dq_dk_hdr\n"
      << "                ^dq_dk_hdr:\n"
      << "                  %dq_dk = spirv.Load \"Function\" %v_tail : i32\n"
      << "                  %dq_dk_lt = spirv.ULessThan %dq_dk, %K : i32\n"
      << "                  spirv.BranchConditional %dq_dk_lt, ^dq_dk_body, ^dq_dk_exit\n"
      << "                ^dq_dk_body:\n"
      << "                  %dq_qex = spirv.IAdd %dq_q_row, %dq_dk : i32\n";
  emit_guarded_load("dq_qx", 1, "%dq_dk_lt", "%dq_qex");
  out << "                  %dq_qvx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                  %dq_kex = spirv.IAdd %dq_k_row, %dq_dk : i32\n";
  emit_guarded_load("dq_kx", 2, "%dq_dk_lt", "%dq_kex");
  out << "                  %dq_kvx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                  %dq_ppx = spirv.Load \"Function\" %v_pdot : f32\n"
      << "                  %dq_pnx = spirv.GL.Fma %dq_qvx, %dq_kvx, %dq_ppx : f32\n"
      << "                  spirv.Store \"Function\" %v_pdot, %dq_pnx : f32\n"
      << "                  spirv.Branch ^dq_dk_cont\n"
      << "                ^dq_dk_cont:\n"
      << "                  %dq_dkn = spirv.IAdd %dq_dk, %c32 : i32\n"
      << "                  spirv.Store \"Function\" %v_tail, %dq_dkn : i32\n"
      << "                  spirv.Branch ^dq_dk_hdr\n"
      << "                ^dq_dk_exit:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^dq_kt_end\n"
      << "              ^dq_kt_end:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %dq_pd = spirv.Load \"Function\" %v_pdot : f32\n";
  emit_wave32_sum("dq_qk", "%dq_pd", "%dq_dot");
  out << "              %dq_sc0 = spirv.FMul %dq_dot, %scale : f32\n"
      << "              spirv.Store \"Function\" %v_bias, %z_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %has_bias, ^dq_b_on, ^dq_b_end\n"
      << "              ^dq_b_on:\n"
      << "                %dq_bel = spirv.IAdd %dq_bias_row, %dq_j : i32\n";
  emit_guarded_load("dq_bi", 7, "%has_bias", "%dq_bel");
  out << "                %dq_bv = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                spirv.Store \"Function\" %v_bias, %dq_bv : f32\n"
      << "                spirv.Branch ^dq_b_end\n"
      << "              ^dq_b_end:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %dq_bval = spirv.Load \"Function\" %v_bias : f32\n"
      << "              %dq_sc = spirv.FAdd %dq_sc0, %dq_bval : f32\n"
      << "              %dq_sc_ok = spirv.FOrdGreaterThan %dq_sc, %neg_huge : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dq_sc_ok, ^dq_do, ^dq_skip\n"
      << "              ^dq_do:\n"
      << "                %dq_ex = spirv.FSub %dq_sc, %dq_lse : f32\n"
      << "                %dq_prob = spirv.GL.Exp %dq_ex : f32\n"
      << "                spirv.Store \"Function\" %v_pdot2, %z_f : f32\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "                %dq_vel" << ts << " = spirv.IAdd %dq_v_row, %ld" << ts << " : i32\n";
    emit_guarded_load("dq_v" + ts, 3, "%kvok" + ts, "%dq_vel" + ts);
    out << "                %dq_vv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "                %dq_p2p" << ts << " = spirv.Load \"Function\" %v_pdot2 : f32\n"
        << "                %dq_p2n" << ts << " = spirv.GL.Fma %dq_gob" << ts << ", %dq_vv" << ts << ", %dq_p2p" << ts << " : f32\n"
        << "                spirv.Store \"Function\" %v_pdot2, %dq_p2n" << ts << " : f32\n";
  }
  out << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %kv_gt128, ^dq_vt_on, ^dq_vt_end\n"
      << "                ^dq_vt_on:\n"
      << "                  %dq_dv0 = spirv.IAdd %c128, %lane : i32\n"
      << "                  spirv.Store \"Function\" %v_tail, %dq_dv0 : i32\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^dq_dv_hdr\n"
      << "                  ^dq_dv_hdr:\n"
      << "                    %dq_dv = spirv.Load \"Function\" %v_tail : i32\n"
      << "                    %dq_dv_lt = spirv.ULessThan %dq_dv, %Kv : i32\n"
      << "                    spirv.BranchConditional %dq_dv_lt, ^dq_dv_body, ^dq_dv_exit\n"
      << "                  ^dq_dv_body:\n"
      << "                    %dq_goex = spirv.IAdd %dq_go_row, %dq_dv : i32\n";
  emit_guarded_load("dq_gox", 4, "%dq_dv_lt", "%dq_goex");
  out << "                    %dq_govx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                    %dq_vex = spirv.IAdd %dq_v_row, %dq_dv : i32\n";
  emit_guarded_load("dq_vx", 3, "%dq_dv_lt", "%dq_vex");
  out << "                    %dq_vvx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                    %dq_p2px = spirv.Load \"Function\" %v_pdot2 : f32\n"
      << "                    %dq_p2nx = spirv.GL.Fma %dq_govx, %dq_vvx, %dq_p2px : f32\n"
      << "                    spirv.Store \"Function\" %v_pdot2, %dq_p2nx : f32\n"
      << "                    spirv.Branch ^dq_dv_cont\n"
      << "                  ^dq_dv_cont:\n"
      << "                    %dq_dvn = spirv.IAdd %dq_dv, %c32 : i32\n"
      << "                    spirv.Store \"Function\" %v_tail, %dq_dvn : i32\n"
      << "                    spirv.Branch ^dq_dv_hdr\n"
      << "                  ^dq_dv_exit:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^dq_vt_end\n"
      << "                ^dq_vt_end:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %dq_pd2 = spirv.Load \"Function\" %v_pdot2 : f32\n";
  emit_wave32_sum("dq_dp", "%dq_pd2", "%dq_dp");
  out << "                %dq_dpd = spirv.FSub %dq_dp, %dq_del : f32\n"
      << "                %dq_ds = spirv.FMul %dq_prob, %dq_dpd : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dq_db0, ^dq_ac_fast, ^dq_ac_slow\n"
      << "                ^dq_ac_fast:\n";
  for (int t = 0; t < 4; ++t) {
    out << "                  %dq_kc" << t << " = spirv.Load \"Function\" %v_c" << t << " : f32\n"
        << "                  %dq_ap" << t << " = spirv.Load \"Function\" %v_acc" << t << " : f32\n"
        << "                  %dq_an" << t << " = spirv.GL.Fma %dq_ds, %dq_kc" << t << ", %dq_ap" << t << " : f32\n"
        << "                  spirv.Store \"Function\" %v_acc" << t << ", %dq_an" << t << " : f32\n";
  }
  out << "                  spirv.Branch ^dq_ac_done\n"
      << "                ^dq_ac_slow:\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "                  %dq_kts" << ts << " = spirv.IAdd %dq_k_row, %dq_cd" << ts << " : i32\n";
    emit_guarded_load("dq_kt" + ts, 2, "%dq_cok" + ts, "%dq_kts" + ts);
    out << "                  %dq_ksv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "                  %dq_aps" << ts << " = spirv.Load \"Function\" %v_acc" << ts << " : f32\n"
        << "                  %dq_ans" << ts << " = spirv.GL.Fma %dq_ds, %dq_ksv" << ts << ", %dq_aps" << ts << " : f32\n"
        << "                  spirv.Store \"Function\" %v_acc" << ts << ", %dq_ans" << ts << " : f32\n";
  }
  out << "                  spirv.Branch ^dq_ac_done\n"
      << "                ^dq_ac_done:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^dq_skip\n"
      << "              ^dq_skip:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^dq_j_cont\n"
      << "            ^dq_j_cont:\n"
      << "              %dq_jn = spirv.IAdd %dq_j, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_iter, %dq_jn : i32\n"
      << "              spirv.Branch ^dq_j_hdr\n"
      << "            ^dq_j_exit:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "            %dq_fin" << ts << " = spirv.Load \"Function\" %v_acc" << ts << " : f32\n"
        << "            %dq_out" << ts << " = spirv.FMul %dq_fin" << ts << ", %scale : f32\n"
        << "            %dq_dstel" << ts << " = spirv.IAdd %dq_dst_row, %dq_cd" << ts << " : i32\n";
    emit_guarded_store_dst("dq_st" + ts, "%dq_cok" + ts, "%dq_dstel" + ts, "%dq_out" + ts);
  }
  out << "            spirv.Branch ^dq_db_cont\n"
      << "          ^dq_db_cont:\n"
      << "            %dq_dbn = spirv.IAdd %dq_db, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_dbase, %dq_dbn : i32\n"
      << "            spirv.Branch ^dq_db_hdr\n"
      << "          ^dq_db_exit:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^grad_done\n"
      // ==================== MODE 1 (dK) & MODE 2 (dV): 1 Wave32 per KV row n ====================
      << "        ^mode_dkv:\n"
      << "          %kn_id = spirv.UMod %row_id, %N : i32\n"
      << "          %kbh_id = spirv.UDiv %row_id, %N : i32\n"
      << "          %kh_id = spirv.UMod %kbh_id, %H : i32\n"
      << "          %kb_id = spirv.UDiv %kbh_id, %H : i32\n"
      << "          %kkb0 = spirv.IMul %kb_id, %k_sb : i32\n"
      << "          %kkb1 = spirv.IMul %kh_id, %k_sh : i32\n"
      << "          %kkb2 = spirv.IMul %kn_id, %k_sm : i32\n"
      << "          %kkb01 = spirv.IAdd %kkb0, %kkb1 : i32\n"
      << "          %dkv_k_row = spirv.IAdd %kkb01, %kkb2 : i32\n"
      << "          %kvb0 = spirv.IMul %kb_id, %v_sb : i32\n"
      << "          %kvb1 = spirv.IMul %kh_id, %v_sh : i32\n"
      << "          %kvb2 = spirv.IMul %kn_id, %v_sm : i32\n"
      << "          %kvb01 = spirv.IAdd %kvb0, %kvb1 : i32\n"
      << "          %dkv_v_row = spirv.IAdd %kvb01, %kvb2 : i32\n"
      << "          %kqb0 = spirv.IMul %kb_id, %q_sb : i32\n"
      << "          %kqb1 = spirv.IMul %kh_id, %q_sh : i32\n"
      << "          %dkv_q_bh = spirv.IAdd %kqb0, %kqb1 : i32\n"
      << "          %kgob0 = spirv.IMul %kb_id, %go_sb : i32\n"
      << "          %kgob1 = spirv.IMul %kh_id, %go_sh : i32\n"
      << "          %dkv_go_bh = spirv.IAdd %kgob0, %kgob1 : i32\n"
      << "          %dkv_lse_bh = spirv.IMul %kbh_id, %lse_sh : i32\n"
      << "          %dkv_del_bh = spirv.IMul %kbh_id, %del_sh : i32\n"
      << "          %kbb0 = spirv.IMul %kb_id, %bb_step : i32\n"
      << "          %kbh0 = spirv.IMul %kh_id, %bh_step : i32\n"
      << "          %dkv_bias_bh = spirv.IAdd %kbb0, %kbh0 : i32\n"
      << "          %kbr_s = spirv.ISub %kn_id, %n_minus_m : i32\n"
      << "          %kbr_neg = spirv.SLessThan %kbr_s, %c0 : i32\n"
      << "          %kbr_st = spirv.Select %kbr_neg, %c0, %kbr_s : i1, i32\n"
      << "          %km_st0 = spirv.Select %is_br, %kbr_st, %c0 : i1, i32\n"
      << "          %km_st1 = spirv.Select %is_tl, %kn_id, %km_st0 : i1, i32\n"
      << "          %kms_gt = spirv.UGreaterThan %km_st1, %M : i32\n"
      << "          %dkv_m_start = spirv.Select %kms_gt, %M, %km_st1 : i1, i32\n";
  // Preload K[n, 0..127] into %v_a0..3 once for both dK and dV!
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "          %dkv_kel" << ts << " = spirv.IAdd %dkv_k_row, %ld" << ts << " : i32\n";
    emit_guarded_load("dkv_k" + ts, 2, "%kok" + ts, "%dkv_kel" + ts);
    out << "          %dkv_kv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "          spirv.Store \"Function\" %v_a" << ts << ", %dkv_kv" << ts << " : f32\n";
  }
  for (int t = 0; t < 4; ++t) {
    out << "          %dkv_ka" << t << " = spirv.Load \"Function\" %v_a" << t << " : f32\n";
  }
  out << "          %is_dk = spirv.IEqual %mode, %c1 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_dk, ^mode_dk, ^mode_dv\n"
      // -------------------- MODE 1: dK --------------------
      << "          ^mode_dk:\n"
      << "            %dk_sm = spirv.Select %dst_bshd, %hk, %K : i1, i32\n"
      << "            %dk_sh = spirv.Select %dst_bshd, %K, %nk : i1, i32\n"
      << "            %dk_sb = spirv.IMul %H, %nk : i32\n"
      << "            %dkd0 = spirv.IMul %kb_id, %dk_sb : i32\n"
      << "            %dkd1 = spirv.IMul %kh_id, %dk_sh : i32\n"
      << "            %dkd2 = spirv.IMul %kn_id, %dk_sm : i32\n"
      << "            %dkd01 = spirv.IAdd %dkd0, %dkd1 : i32\n"
      << "            %dk_dst_row = spirv.IAdd %dkd01, %dkd2 : i32\n";
  // Preload V[n, 0..127] into %v_b0..3 once for dK!
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "            %dk_vel" << ts << " = spirv.IAdd %dkv_v_row, %ld" << ts << " : i32\n";
    emit_guarded_load("dk_v" + ts, 3, "%kvok" + ts, "%dk_vel" + ts);
    out << "            %dk_vv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "            spirv.Store \"Function\" %v_b" << ts << ", %dk_vv" << ts << " : f32\n";
  }
  for (int t = 0; t < 4; ++t) {
    out << "            %dk_vb" << t << " = spirv.Load \"Function\" %v_b" << t << " : f32\n";
  }
  out << "            spirv.Store \"Function\" %v_dbase, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^dk_db_hdr\n"
      << "            ^dk_db_hdr:\n"
      << "              %dk_db = spirv.Load \"Function\" %v_dbase : i32\n"
      << "              %dk_db_lt = spirv.ULessThan %dk_db, %K : i32\n"
      << "              spirv.BranchConditional %dk_db_lt, ^dk_db_body, ^dk_db_exit\n"
      << "            ^dk_db_body:\n"
      << "              %dk_db0 = spirv.IEqual %dk_db, %c0 : i32\n";
  for (int t = 0; t < 4; ++t) {
    out << "              %dk_cd" << t << " = spirv.IAdd %dk_db, %ld" << t << " : i32\n"
        << "              %dk_cok" << t << " = spirv.ULessThan %dk_cd" << t << ", %K : i32\n"
        << "              spirv.Store \"Function\" %v_acc" << t << ", %z_f : f32\n";
  }
  out << "              spirv.Store \"Function\" %v_iter, %dkv_m_start : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^dk_m_hdr\n"
      << "              ^dk_m_hdr:\n"
      << "                %dk_mi = spirv.Load \"Function\" %v_iter : i32\n"
      << "                %dk_m_lt = spirv.ULessThan %dk_mi, %M : i32\n"
      << "                spirv.BranchConditional %dk_m_lt, ^dk_m_body, ^dk_m_exit\n"
      << "              ^dk_m_body:\n"
      << "                %dk_qm = spirv.IMul %dk_mi, %q_sm : i32\n"
      << "                %dk_q_row = spirv.IAdd %dkv_q_bh, %dk_qm : i32\n"
      << "                %dk_gom = spirv.IMul %dk_mi, %go_sm : i32\n"
      << "                %dk_go_row = spirv.IAdd %dkv_go_bh, %dk_gom : i32\n"
      << "                spirv.Store \"Function\" %v_pdot, %z_f : f32\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "                %dk_qel" << ts << " = spirv.IAdd %dk_q_row, %ld" << ts << " : i32\n";
    emit_guarded_load("dk_q" + ts, 1, "%kok" + ts, "%dk_qel" + ts);
    out << "                %dk_qv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "                spirv.Store \"Function\" %v_c" << ts << ", %dk_qv" << ts << " : f32\n"
        << "                %dk_pdp" << ts << " = spirv.Load \"Function\" %v_pdot : f32\n"
        << "                %dk_pdn" << ts << " = spirv.GL.Fma %dk_qv" << ts << ", %dkv_ka" << ts << ", %dk_pdp" << ts << " : f32\n"
        << "                spirv.Store \"Function\" %v_pdot, %dk_pdn" << ts << " : f32\n";
  }
  out << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %k_gt128, ^dk_kt_on, ^dk_kt_end\n"
      << "                ^dk_kt_on:\n"
      << "                  %dk_dk0 = spirv.IAdd %c128, %lane : i32\n"
      << "                  spirv.Store \"Function\" %v_tail, %dk_dk0 : i32\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^dk_dk_hdr\n"
      << "                  ^dk_dk_hdr:\n"
      << "                    %dk_dk = spirv.Load \"Function\" %v_tail : i32\n"
      << "                    %dk_dk_lt = spirv.ULessThan %dk_dk, %K : i32\n"
      << "                    spirv.BranchConditional %dk_dk_lt, ^dk_dk_body, ^dk_dk_exit\n"
      << "                  ^dk_dk_body:\n"
      << "                    %dk_qex = spirv.IAdd %dk_q_row, %dk_dk : i32\n";
  emit_guarded_load("dk_qx", 1, "%dk_dk_lt", "%dk_qex");
  out << "                    %dk_qvx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                    %dk_kex = spirv.IAdd %dkv_k_row, %dk_dk : i32\n";
  emit_guarded_load("dk_kx", 2, "%dk_dk_lt", "%dk_kex");
  out << "                    %dk_kvx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                    %dk_ppx = spirv.Load \"Function\" %v_pdot : f32\n"
      << "                    %dk_pnx = spirv.GL.Fma %dk_qvx, %dk_kvx, %dk_ppx : f32\n"
      << "                    spirv.Store \"Function\" %v_pdot, %dk_pnx : f32\n"
      << "                    spirv.Branch ^dk_dk_cont\n"
      << "                  ^dk_dk_cont:\n"
      << "                    %dk_dkn = spirv.IAdd %dk_dk, %c32 : i32\n"
      << "                    spirv.Store \"Function\" %v_tail, %dk_dkn : i32\n"
      << "                    spirv.Branch ^dk_dk_hdr\n"
      << "                  ^dk_dk_exit:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^dk_kt_end\n"
      << "                ^dk_kt_end:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %dk_pd = spirv.Load \"Function\" %v_pdot : f32\n";
  emit_wave32_sum("dk_qk", "%dk_pd", "%dk_dot");
  out << "                %dk_sc0 = spirv.FMul %dk_dot, %scale : f32\n"
      << "                spirv.Store \"Function\" %v_bias, %z_f : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %has_bias, ^dk_b_on, ^dk_b_end\n"
      << "                ^dk_b_on:\n"
      << "                  %dk_bm = spirv.IMul %dk_mi, %bm_step : i32\n"
      << "                  %dk_br = spirv.IAdd %dkv_bias_bh, %dk_bm : i32\n"
      << "                  %dk_bel = spirv.IAdd %dk_br, %kn_id : i32\n";
  emit_guarded_load("dk_bi", 7, "%has_bias", "%dk_bel");
  out << "                  %dk_bv = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                  spirv.Store \"Function\" %v_bias, %dk_bv : f32\n"
      << "                  spirv.Branch ^dk_b_end\n"
      << "                ^dk_b_end:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %dk_bval = spirv.Load \"Function\" %v_bias : f32\n"
      << "                %dk_sc = spirv.FAdd %dk_sc0, %dk_bval : f32\n"
      << "                %dk_sc_ok = spirv.FOrdGreaterThan %dk_sc, %neg_huge : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dk_sc_ok, ^dk_do, ^dk_skip\n"
      << "                ^dk_do:\n"
      << "                  %dk_lse_el = spirv.IAdd %dkv_lse_bh, %dk_mi : i32\n"
      << "                  %dk_lse_p = spirv.AccessChain %b5_f32[%c0, %dk_lse_el] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  %dk_lse = spirv.Load \"StorageBuffer\" %dk_lse_p : f32\n"
      << "                  %dk_del_el = spirv.IAdd %dkv_del_bh, %dk_mi : i32\n"
      << "                  %dk_del_p = spirv.AccessChain %b6_f32[%c0, %dk_del_el] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  %dk_del = spirv.Load \"StorageBuffer\" %dk_del_p : f32\n"
      << "                  %dk_ex = spirv.FSub %dk_sc, %dk_lse : f32\n"
      << "                  %dk_prob = spirv.GL.Exp %dk_ex : f32\n"
      << "                  spirv.Store \"Function\" %v_pdot2, %z_f : f32\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "                  %dk_goel" << ts << " = spirv.IAdd %dk_go_row, %ld" << ts << " : i32\n";
    emit_guarded_load("dk_go" + ts, 4, "%kvok" + ts, "%dk_goel" + ts);
    out << "                  %dk_gov" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "                  %dk_p2p" << ts << " = spirv.Load \"Function\" %v_pdot2 : f32\n"
        << "                  %dk_p2n" << ts << " = spirv.GL.Fma %dk_gov" << ts << ", %dk_vb" << ts << ", %dk_p2p" << ts << " : f32\n"
        << "                  spirv.Store \"Function\" %v_pdot2, %dk_p2n" << ts << " : f32\n";
  }
  out << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %kv_gt128, ^dk_vt_on, ^dk_vt_end\n"
      << "                  ^dk_vt_on:\n"
      << "                    %dk_dv0 = spirv.IAdd %c128, %lane : i32\n"
      << "                    spirv.Store \"Function\" %v_tail, %dk_dv0 : i32\n"
      << "                    spirv.mlir.loop {\n"
      << "                      spirv.Branch ^dk_dv_hdr\n"
      << "                    ^dk_dv_hdr:\n"
      << "                      %dk_dv = spirv.Load \"Function\" %v_tail : i32\n"
      << "                      %dk_dv_lt = spirv.ULessThan %dk_dv, %Kv : i32\n"
      << "                      spirv.BranchConditional %dk_dv_lt, ^dk_dv_body, ^dk_dv_exit\n"
      << "                    ^dk_dv_body:\n"
      << "                      %dk_goex = spirv.IAdd %dk_go_row, %dk_dv : i32\n";
  emit_guarded_load("dk_gox", 4, "%dk_dv_lt", "%dk_goex");
  out << "                      %dk_govx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                      %dk_vex = spirv.IAdd %dkv_v_row, %dk_dv : i32\n";
  emit_guarded_load("dk_vx", 3, "%dk_dv_lt", "%dk_vex");
  out << "                      %dk_vvx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                      %dk_p2px = spirv.Load \"Function\" %v_pdot2 : f32\n"
      << "                      %dk_p2nx = spirv.GL.Fma %dk_govx, %dk_vvx, %dk_p2px : f32\n"
      << "                      spirv.Store \"Function\" %v_pdot2, %dk_p2nx : f32\n"
      << "                      spirv.Branch ^dk_dv_cont\n"
      << "                    ^dk_dv_cont:\n"
      << "                      %dk_dvn = spirv.IAdd %dk_dv, %c32 : i32\n"
      << "                      spirv.Store \"Function\" %v_tail, %dk_dvn : i32\n"
      << "                      spirv.Branch ^dk_dv_hdr\n"
      << "                    ^dk_dv_exit:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^dk_vt_end\n"
      << "                  ^dk_vt_end:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %dk_pd2 = spirv.Load \"Function\" %v_pdot2 : f32\n";
  emit_wave32_sum("dk_dp", "%dk_pd2", "%dk_dp");
  out << "                  %dk_dpd = spirv.FSub %dk_dp, %dk_del : f32\n"
      << "                  %dk_ds = spirv.FMul %dk_prob, %dk_dpd : f32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %dk_db0, ^dk_ac_fast, ^dk_ac_slow\n"
      << "                  ^dk_ac_fast:\n";
  for (int t = 0; t < 4; ++t) {
    out << "                    %dk_qc" << t << " = spirv.Load \"Function\" %v_c" << t << " : f32\n"
        << "                    %dk_ap" << t << " = spirv.Load \"Function\" %v_acc" << t << " : f32\n"
        << "                    %dk_an" << t << " = spirv.GL.Fma %dk_ds, %dk_qc" << t << ", %dk_ap" << t << " : f32\n"
        << "                    spirv.Store \"Function\" %v_acc" << t << ", %dk_an" << t << " : f32\n";
  }
  out << "                    spirv.Branch ^dk_ac_done\n"
      << "                  ^dk_ac_slow:\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "                    %dk_qts" << ts << " = spirv.IAdd %dk_q_row, %dk_cd" << ts << " : i32\n";
    emit_guarded_load("dk_qt" + ts, 1, "%dk_cok" + ts, "%dk_qts" + ts);
    out << "                    %dk_qsv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "                    %dk_aps" << ts << " = spirv.Load \"Function\" %v_acc" << ts << " : f32\n"
        << "                    %dk_ans" << ts << " = spirv.GL.Fma %dk_ds, %dk_qsv" << ts << ", %dk_aps" << ts << " : f32\n"
        << "                    spirv.Store \"Function\" %v_acc" << ts << ", %dk_ans" << ts << " : f32\n";
  }
  out << "                    spirv.Branch ^dk_ac_done\n"
      << "                  ^dk_ac_done:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^dk_skip\n"
      << "                ^dk_skip:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^dk_m_cont\n"
      << "              ^dk_m_cont:\n"
      << "                %dk_mn = spirv.IAdd %dk_mi, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_iter, %dk_mn : i32\n"
      << "                spirv.Branch ^dk_m_hdr\n"
      << "              ^dk_m_exit:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "              %dk_fin" << ts << " = spirv.Load \"Function\" %v_acc" << ts << " : f32\n"
        << "              %dk_out" << ts << " = spirv.FMul %dk_fin" << ts << ", %scale : f32\n"
        << "              %dk_dstel" << ts << " = spirv.IAdd %dk_dst_row, %dk_cd" << ts << " : i32\n";
    emit_guarded_store_dst("dk_st" + ts, "%dk_cok" + ts, "%dk_dstel" + ts, "%dk_out" + ts);
  }
  out << "              spirv.Branch ^dk_db_cont\n"
      << "            ^dk_db_cont:\n"
      << "              %dk_dbn = spirv.IAdd %dk_db, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_dbase, %dk_dbn : i32\n"
      << "              spirv.Branch ^dk_db_hdr\n"
      << "            ^dk_db_exit:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^dkv_done\n"
      // -------------------- MODE 2: dV --------------------
      << "          ^mode_dv:\n"
      << "            %dv_sm = spirv.Select %dst_bshd, %hkv, %Kv : i1, i32\n"
      << "            %dv_sh = spirv.Select %dst_bshd, %Kv, %nkv : i1, i32\n"
      << "            %dv_sb = spirv.IMul %H, %nkv : i32\n"
      << "            %dvd0 = spirv.IMul %kb_id, %dv_sb : i32\n"
      << "            %dvd1 = spirv.IMul %kh_id, %dv_sh : i32\n"
      << "            %dvd2 = spirv.IMul %kn_id, %dv_sm : i32\n"
      << "            %dvd01 = spirv.IAdd %dvd0, %dvd1 : i32\n"
      << "            %dv_dst_row = spirv.IAdd %dvd01, %dvd2 : i32\n"
      << "            spirv.Store \"Function\" %v_dbase, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^dv_db_hdr\n"
      << "            ^dv_db_hdr:\n"
      << "              %dv_db = spirv.Load \"Function\" %v_dbase : i32\n"
      << "              %dv_db_lt = spirv.ULessThan %dv_db, %Kv : i32\n"
      << "              spirv.BranchConditional %dv_db_lt, ^dv_db_body, ^dv_db_exit\n"
      << "            ^dv_db_body:\n";
  for (int t = 0; t < 4; ++t) {
    out << "              %dv_cd" << t << " = spirv.IAdd %dv_db, %ld" << t << " : i32\n"
        << "              %dv_cok" << t << " = spirv.ULessThan %dv_cd" << t << ", %Kv : i32\n"
        << "              spirv.Store \"Function\" %v_acc" << t << ", %z_f : f32\n";
  }
  out << "              spirv.Store \"Function\" %v_iter, %dkv_m_start : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^dv_m_hdr\n"
      << "              ^dv_m_hdr:\n"
      << "                %dv_mi = spirv.Load \"Function\" %v_iter : i32\n"
      << "                %dv_m_lt = spirv.ULessThan %dv_mi, %M : i32\n"
      << "                spirv.BranchConditional %dv_m_lt, ^dv_m_body, ^dv_m_exit\n"
      << "              ^dv_m_body:\n"
      << "                %dv_qm = spirv.IMul %dv_mi, %q_sm : i32\n"
      << "                %dv_q_row = spirv.IAdd %dkv_q_bh, %dv_qm : i32\n"
      << "                %dv_gom = spirv.IMul %dv_mi, %go_sm : i32\n"
      << "                %dv_go_row = spirv.IAdd %dkv_go_bh, %dv_gom : i32\n"
      << "                spirv.Store \"Function\" %v_pdot, %z_f : f32\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "                %dv_qel" << ts << " = spirv.IAdd %dv_q_row, %ld" << ts << " : i32\n";
    emit_guarded_load("dv_q" + ts, 1, "%kok" + ts, "%dv_qel" + ts);
    out << "                %dv_qv" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "                %dv_pdp" << ts << " = spirv.Load \"Function\" %v_pdot : f32\n"
        << "                %dv_pdn" << ts << " = spirv.GL.Fma %dv_qv" << ts << ", %dkv_ka" << ts << ", %dv_pdp" << ts << " : f32\n"
        << "                spirv.Store \"Function\" %v_pdot, %dv_pdn" << ts << " : f32\n";
  }
  out << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %k_gt128, ^dv_kt_on, ^dv_kt_end\n"
      << "                ^dv_kt_on:\n"
      << "                  %dv_dk0 = spirv.IAdd %c128, %lane : i32\n"
      << "                  spirv.Store \"Function\" %v_tail, %dv_dk0 : i32\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^dv_dk_hdr\n"
      << "                  ^dv_dk_hdr:\n"
      << "                    %dv_dk = spirv.Load \"Function\" %v_tail : i32\n"
      << "                    %dv_dk_lt = spirv.ULessThan %dv_dk, %K : i32\n"
      << "                    spirv.BranchConditional %dv_dk_lt, ^dv_dk_body, ^dv_dk_exit\n"
      << "                  ^dv_dk_body:\n"
      << "                    %dv_qex = spirv.IAdd %dv_q_row, %dv_dk : i32\n";
  emit_guarded_load("dv_qx", 1, "%dv_dk_lt", "%dv_qex");
  out << "                    %dv_qvx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                    %dv_kex = spirv.IAdd %dkv_k_row, %dv_dk : i32\n";
  emit_guarded_load("dv_kx", 2, "%dv_dk_lt", "%dv_kex");
  out << "                    %dv_kvx = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                    %dv_ppx = spirv.Load \"Function\" %v_pdot : f32\n"
      << "                    %dv_pnx = spirv.GL.Fma %dv_qvx, %dv_kvx, %dv_ppx : f32\n"
      << "                    spirv.Store \"Function\" %v_pdot, %dv_pnx : f32\n"
      << "                    spirv.Branch ^dv_dk_cont\n"
      << "                  ^dv_dk_cont:\n"
      << "                    %dv_dkn = spirv.IAdd %dv_dk, %c32 : i32\n"
      << "                    spirv.Store \"Function\" %v_tail, %dv_dkn : i32\n"
      << "                    spirv.Branch ^dv_dk_hdr\n"
      << "                  ^dv_dk_exit:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^dv_kt_end\n"
      << "                ^dv_kt_end:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %dv_pd = spirv.Load \"Function\" %v_pdot : f32\n";
  emit_wave32_sum("dv_qk", "%dv_pd", "%dv_dot");
  out << "                %dv_sc0 = spirv.FMul %dv_dot, %scale : f32\n"
      << "                spirv.Store \"Function\" %v_bias, %z_f : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %has_bias, ^dv_b_on, ^dv_b_end\n"
      << "                ^dv_b_on:\n"
      << "                  %dv_bm = spirv.IMul %dv_mi, %bm_step : i32\n"
      << "                  %dv_br = spirv.IAdd %dkv_bias_bh, %dv_bm : i32\n"
      << "                  %dv_bel = spirv.IAdd %dv_br, %kn_id : i32\n";
  emit_guarded_load("dv_bi", 7, "%has_bias", "%dv_bel");
  out << "                  %dv_bv = spirv.Load \"Function\" %v_tmp : f32\n"
      << "                  spirv.Store \"Function\" %v_bias, %dv_bv : f32\n"
      << "                  spirv.Branch ^dv_b_end\n"
      << "                ^dv_b_end:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %dv_bval = spirv.Load \"Function\" %v_bias : f32\n"
      << "                %dv_sc = spirv.FAdd %dv_sc0, %dv_bval : f32\n"
      << "                %dv_sc_ok = spirv.FOrdGreaterThan %dv_sc, %neg_huge : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dv_sc_ok, ^dv_do, ^dv_skip\n"
      << "                ^dv_do:\n"
      << "                  %dv_lse_el = spirv.IAdd %dkv_lse_bh, %dv_mi : i32\n"
      << "                  %dv_lse_p = spirv.AccessChain %b5_f32[%c0, %dv_lse_el] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  %dv_lse = spirv.Load \"StorageBuffer\" %dv_lse_p : f32\n"
      << "                  %dv_ex = spirv.FSub %dv_sc, %dv_lse : f32\n"
      << "                  %dv_prob = spirv.GL.Exp %dv_ex : f32\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "                  %dv_goel" << ts << " = spirv.IAdd %dv_go_row, %dv_cd" << ts << " : i32\n";
    emit_guarded_load("dv_go" + ts, 4, "%dv_cok" + ts, "%dv_goel" + ts);
    out << "                  %dv_gov" << ts << " = spirv.Load \"Function\" %v_tmp : f32\n"
        << "                  %dv_ap" << ts << " = spirv.Load \"Function\" %v_acc" << ts << " : f32\n"
        << "                  %dv_an" << ts << " = spirv.GL.Fma %dv_prob, %dv_gov" << ts << ", %dv_ap" << ts << " : f32\n"
        << "                  spirv.Store \"Function\" %v_acc" << ts << ", %dv_an" << ts << " : f32\n";
  }
  out << "                  spirv.Branch ^dv_skip\n"
      << "                ^dv_skip:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^dv_m_cont\n"
      << "              ^dv_m_cont:\n"
      << "                %dv_mn = spirv.IAdd %dv_mi, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_iter, %dv_mn : i32\n"
      << "                spirv.Branch ^dv_m_hdr\n"
      << "              ^dv_m_exit:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "              %dv_fin" << ts << " = spirv.Load \"Function\" %v_acc" << ts << " : f32\n"
        << "              %dv_dstel" << ts << " = spirv.IAdd %dv_dst_row, %dv_cd" << ts << " : i32\n";
    emit_guarded_store_dst("dv_st" + ts, "%dv_cok" + ts, "%dv_dstel" + ts, "%dv_fin" + ts);
  }
  out << "              spirv.Branch ^dv_db_cont\n"
      << "            ^dv_db_cont:\n"
      << "              %dv_dbn = spirv.IAdd %dv_db, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_dbase, %dv_dbn : i32\n"
      << "              spirv.Branch ^dv_db_hdr\n"
      << "            ^dv_db_exit:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^dkv_done\n"
      << "          ^dkv_done:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^grad_done\n"
      << "        ^grad_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^mode_done\n"
      << "      ^mode_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done_all\n"
      << "    ^done_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << ", @arg" << i << "_f32, @arg" << i;
  }
  for (std::size_t i = 8U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_general_fmha_fwd_coopmat_spirv_mlir(const compiler::Kernel& kernel) {
  // Direct SPIR-V 1.6 Wave32 VK_KHR_cooperative_matrix (16x16x16 FP16->FP32) FlashAttention-2:
  //   Workgroup: 128 threads = 4 Wave32 subgroups, BR=64 query rows/WG (16 rows/wave), BC=32.
  //   Total On-Chip LDS = 30.25 KiB <= 32 KiB (2 full WGs/CU on RDNA3):
  //     @shKV       = 64 * 68 i32  = 17,408 B (Q[64,D] prologue -> K[32,D] + V[32,D] tiles)
  //     @shS        = 4 * 512 i32  =  8,192 B (S[16,32] f32 + portable O rescale/store scratch)
  //     @shP        = 4 * 320 i32  =  5,120 B (P[16,32] f16, bank-conflict-free stride 20 i32)
  //     @shRowScale = 64 f32       =    256 B (per-row lazy rescale / final inv_l)
  //   Zero vendor-specific fragment layout assumptions; supports D=64/128, BHSD/BSHD,
  //   NoMask/CausalTopLeft/CausalBottomRight, reverse-Q causal scheduling, FlashMLA 6.0-log2
  //   skip-scale lazy online softmax, coalesced 128-bit uvec4 loads/stores, and exact LSE output.
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const cmA = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixA>";
  const char* const cmB = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixB>";
  const char* const cmC = "!spirv.coopmatrix<16x16xf32, Subgroup, MatrixAcc>";
  const char* const sbI16 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV4 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
  const char* const wgKV = "!spirv.ptr<!spirv.array<4352 x i32>, Workgroup>";
  const char* const wgS = "!spirv.ptr<!spirv.array<2048 x i32>, Workgroup>";
  const char* const wgP = "!spirv.ptr<!spirv.array<1280 x i32>, Workgroup>";
  const char* const wgRS = "!spirv.ptr<!spirv.array<64 x f32>, Workgroup>";
  const char* const pWgI32 = "!spirv.ptr<i32, Workgroup>";
  const char* const pWgF32 = "!spirv.ptr<f32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope, CooperativeMatrixKHR], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model, SPV_KHR_cooperative_matrix]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shKV : " << wgKV << "\n"
      << "  spirv.GlobalVariable @shS : " << wgS << "\n"
      << "  spirv.GlobalVariable @shP : " << wgP << "\n"
      << "  spirv.GlobalVariable @shRowScale : " << wgRS << "\n"
      << "  spirv.GlobalVariable @arg0_v4 bind(0, 0) : " << sbV4 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4 bind(0, 2) : " << sbV4 << "\n"
      << "  spirv.GlobalVariable @arg3_v4 bind(0, 3) : " << sbV4 << "\n"
      << "  spirv.GlobalVariable @arg4_v4 bind(0, 4) : " << sbV4 << "\n";
  for (std::size_t i = 0U; i < 6U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI16 << "\n";
  }
  for (std::size_t i = 6U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  for (int t = 0; t < 8; ++t) {
    out << "    %v_q" << t << " = spirv.Variable : !spirv.ptr<" << cmA << ", Function>\n"
        << "    %v_o" << t << " = spirv.Variable : !spirv.ptr<" << cmC << ", Function>\n";
  }
  for (int c = 0; c < 16; ++c) {
    out << "    %v_sc" << c << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
  }
  out << "    %v_mmax = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_lsum = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_mhalf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_lhalf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %vs0 = spirv.Variable : !spirv.ptr<" << cmC << ", Function>\n"
      << "    %vs1 = spirv.Variable : !spirv.ptr<" << cmC << ", Function>\n"
      << "    %v_idx = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kv = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tmpv4 = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_tmpv4b = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c20 = spirv.Constant 20 : i32\n"
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c40 = spirv.Constant 40 : i32\n"
      << "    %c48 = spirv.Constant 48 : i32\n"
      << "    %c56 = spirv.Constant 56 : i32\n"
      << "    %c63 = spirv.Constant 63 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c68 = spirv.Constant 68 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c320 = spirv.Constant 320 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c1088 = spirv.Constant 1088 : i32\n"
      << "    %c2176 = spirv.Constant 2176 : i32\n"
      << "    %c3264 = spirv.Constant 3264 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %neg_inf = spirv.Constant -3.40282347e+38 : f32\n"
      << "    %neg_huge = spirv.Constant -1.000000e+37 : f32\n"
      << "    %log2e = spirv.Constant 1.44269504e+00 : f32\n"
      << "    %ln2 = spirv.Constant 6.93147182e-01 : f32\n"
      << "    %skip_thresh = spirv.Constant 6.000000e+00 : f32\n"
      << "    %z_v4 = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %z_cm = spirv.Constant dense<0.000000e+00> : " << cmC << "\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shKV = spirv.mlir.addressof @shKV : " << wgKV << "\n"
      << "    %shS = spirv.mlir.addressof @shS : " << wgS << "\n"
      << "    %shP = spirv.mlir.addressof @shP : " << wgP << "\n"
      << "    %shRS = spirv.mlir.addressof @shRowScale : " << wgRS << "\n"
      << "    %b0_v4 = spirv.mlir.addressof @arg0_v4 : " << sbV4 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
      << "    %b2_v4 = spirv.mlir.addressof @arg2_v4 : " << sbV4 << "\n"
      << "    %b3_v4 = spirv.mlir.addressof @arg3_v4 : " << sbV4 << "\n"
      << "    %b4_v4 = spirv.mlir.addressof @arg4_v4 : " << sbV4 << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %sg_id_raw = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %sg_id = spirv.GroupNonUniformShuffle <Subgroup> %sg_id_raw, %c0 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %row_local = spirv.ShiftRightLogical %lane, %c1 : i32, i32\n"
      << "    %half_id = spirv.BitwiseAnd %lane, %c1 : i32\n"
      << "    %is_half0 = spirv.IEqual %half_id, %c0 : i32\n"
      << "    %c_base = spirv.ShiftLeftLogical %half_id, %c4 : i32, i32\n";

  const char* const s_names[10] = {
      "total_wgs", "flags", "scale_bits", "H", "M", "N", "K", "Kv", "o_sm", "bias_sm"};
  for (std::size_t si = 0U; si < 10U; ++si) {
    const std::size_t ai = 6U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << sbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << sbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  auto emit_store_v4_shkv = [&](const std::string& pfx, const std::string& v4_ssa,
                                const std::string& off_ssa) {
    const char* const offs[4] = {nullptr, "%c1", "%c2", "%c3"};
    for (int j = 0; j < 4; ++j) {
      const std::string jt = pfx + "_" + std::to_string(j);
      out << "        %ex_" << jt << " = spirv.CompositeExtract " << v4_ssa << "[" << j
          << " : i32] : vector<4xi32>\n";
      if (j == 0) {
        out << "        %kp_" << jt << " = spirv.AccessChain %shKV[" << off_ssa << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n";
      } else {
        out << "        %ko_" << jt << " = spirv.IAdd " << off_ssa << ", " << offs[j] << " : i32\n"
            << "        %kp_" << jt << " = spirv.AccessChain %shKV[%ko_" << jt << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n";
      }
      out << "        spirv.Store \"Workgroup\" %kp_" << jt << ", %ex_" << jt << " : i32\n";
    }
  };

  auto emit_rescale_pair = [&](const std::string& pfx, int i0, int i1) {
    out << "          %rm0_" << pfx << " = spirv.Load \"Function\" %v_o" << i0 << " : " << cmC << "\n"
        << "          %rm1_" << pfx << " = spirv.Load \"Function\" %v_o" << i1 << " : " << cmC << "\n"
        << "          spirv.KHR.CooperativeMatrixStore %shS_p0, %rm0_" << pfx << ", %c32, <RowMajor> : " << pWgI32 << ", " << cmC << ", i32\n"
        << "          spirv.KHR.CooperativeMatrixStore %shS_p16, %rm1_" << pfx << ", %c32, <RowMajor> : " << pWgI32 << ", " << cmC << ", i32\n"
        << "          spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "          %rs_" << pfx << " = spirv.Load \"Workgroup\" %rs_ptr : f32\n";
    for (int c = 0; c < 16; ++c) {
      const std::string cs = pfx + "_c" + std::to_string(c);
      out << "          %rc_" << cs << " = spirv.Constant " << c << " : i32\n"
          << "          %ri_" << cs << " = spirv.IAdd %row_s_off, %rc_" << cs << " : i32\n"
          << "          %rp_" << cs << " = spirv.AccessChain %shS[%ri_" << cs << "] : " << wgS << ", i32 -> " << pWgI32 << "\n"
          << "          %rw_" << cs << " = spirv.Load \"Workgroup\" %rp_" << cs << " : i32\n"
          << "          %rf_" << cs << " = spirv.Bitcast %rw_" << cs << " : i32 to f32\n"
          << "          %rsf_" << cs << " = spirv.FMul %rf_" << cs << ", %rs_" << pfx << " : f32\n"
          << "          %rsw_" << cs << " = spirv.Bitcast %rsf_" << cs << " : f32 to i32\n"
          << "          spirv.Store \"Workgroup\" %rp_" << cs << ", %rsw_" << cs << " : i32\n";
    }
    out << "          spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "          %rn0_" << pfx << " = spirv.KHR.CooperativeMatrixLoad %shS_p0, %c32, <RowMajor> : " << pWgI32 << ", i32 -> " << cmC << "\n"
        << "          %rn1_" << pfx << " = spirv.KHR.CooperativeMatrixLoad %shS_p16, %c32, <RowMajor> : " << pWgI32 << ", i32 -> " << cmC << "\n"
        << "          spirv.Store \"Function\" %v_o" << i0 << ", %rn0_" << pfx << " : " << cmC << "\n"
        << "          spirv.Store \"Function\" %v_o" << i1 << ", %rn1_" << pfx << " : " << cmC << "\n"
        << "          spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  };

  auto emit_store_out_pair = [&](const std::string& pfx, int i0, int i1, int d_col_v4_off) {
    out << "      %om0_" << pfx << " = spirv.Load \"Function\" %v_o" << i0 << " : " << cmC << "\n"
        << "      %om1_" << pfx << " = spirv.Load \"Function\" %v_o" << i1 << " : " << cmC << "\n"
        << "      spirv.KHR.CooperativeMatrixStore %shS_p0, %om0_" << pfx << ", %c32, <RowMajor> : " << pWgI32 << ", " << cmC << ", i32\n"
        << "      spirv.KHR.CooperativeMatrixStore %shS_p16, %om1_" << pfx << ", %c32, <RowMajor> : " << pWgI32 << ", " << cmC << ", i32\n"
        << "      spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %my_q_ok, ^so_w_" << pfx << ", ^so_e_" << pfx << "\n"
        << "      ^so_w_" << pfx << ":\n"
        << "        %il_" << pfx << " = spirv.Load \"Workgroup\" %rs_ptr : f32\n"
        << "        %il4_" << pfx << " = spirv.CompositeConstruct %il_" << pfx << ", %il_" << pfx
        << ", %il_" << pfx << ", %il_" << pfx << " : (f32, f32, f32, f32) -> vector<4xf32>\n";
    for (int c = 0; c < 16; ++c) {
      const std::string cs = pfx + "_c" + std::to_string(c);
      out << "        %oc_" << cs << " = spirv.Constant " << c << " : i32\n"
          << "        %oi_" << cs << " = spirv.IAdd %row_s_off, %oc_" << cs << " : i32\n"
          << "        %op_" << cs << " = spirv.AccessChain %shS[%oi_" << cs << "] : " << wgS << ", i32 -> " << pWgI32 << "\n"
          << "        %ow_" << cs << " = spirv.Load \"Workgroup\" %op_" << cs << " : i32\n"
          << "        %of_" << cs << " = spirv.Bitcast %ow_" << cs << " : i32 to f32\n";
    }
    for (int g = 0; g < 2; ++g) {
      const int base = g * 8;
      const std::string gs = pfx + "_g" + std::to_string(g);
      out << "        %va_" << gs << " = spirv.CompositeConstruct %of_" << pfx << "_c" << (base + 0)
          << ", %of_" << pfx << "_c" << (base + 1) << ", %of_" << pfx << "_c" << (base + 2)
          << ", %of_" << pfx << "_c" << (base + 3) << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "        %vb_" << gs << " = spirv.CompositeConstruct %of_" << pfx << "_c" << (base + 4)
          << ", %of_" << pfx << "_c" << (base + 5) << ", %of_" << pfx << "_c" << (base + 6)
          << ", %of_" << pfx << "_c" << (base + 7) << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "        %sa_" << gs << " = spirv.FMul %va_" << gs << ", %il4_" << pfx << " : vector<4xf32>\n"
          << "        %sb_" << gs << " = spirv.FMul %vb_" << gs << ", %il4_" << pfx << " : vector<4xf32>\n"
          << "        %ha_" << gs << " = spirv.FConvert %sa_" << gs << " : vector<4xf32> to vector<4xf16>\n"
          << "        %hb_" << gs << " = spirv.FConvert %sb_" << gs << " : vector<4xf32> to vector<4xf16>\n"
          << "        %ia_" << gs << " = spirv.Bitcast %ha_" << gs << " : vector<4xf16> to vector<2xi32>\n"
          << "        %ib_" << gs << " = spirv.Bitcast %hb_" << gs << " : vector<4xf16> to vector<2xi32>\n"
          << "        %w0_" << gs << " = spirv.CompositeExtract %ia_" << gs << "[0 : i32] : vector<2xi32>\n"
          << "        %w1_" << gs << " = spirv.CompositeExtract %ia_" << gs << "[1 : i32] : vector<2xi32>\n"
          << "        %w2_" << gs << " = spirv.CompositeExtract %ib_" << gs << "[0 : i32] : vector<2xi32>\n"
          << "        %w3_" << gs << " = spirv.CompositeExtract %ib_" << gs << "[1 : i32] : vector<2xi32>\n"
          << "        %pk_" << gs << " = spirv.CompositeConstruct %w0_" << gs << ", %w1_" << gs
          << ", %w2_" << gs << ", %w3_" << gs << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "        %dv_" << gs << " = spirv.Constant " << (d_col_v4_off + g) << " : i32\n"
          << "        %gi_" << gs << " = spirv.IAdd %o_row_v4, %dv_" << gs << " : i32\n"
          << "        %gp_" << gs << " = spirv.AccessChain %b0_v4[%c0, %gi_" << gs << "] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "        spirv.Store \"StorageBuffer\" %gp_" << gs << ", %pk_" << gs << " : vector<4xi32>\n";
    }
    out << "        spirv.Branch ^so_e_" << pfx << "\n"
        << "      ^so_e_" << pfx << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n"
        << "      spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  };

  out << "    %wg_ok = spirv.ULessThan %wid, %total_wgs : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %wg_ok, ^active_wg, ^done_wg\n"
      << "    ^active_wg:\n"
      << "      %mt_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %mt = spirv.BitwiseAnd %mt_sh, %c3 : i32\n"
      << "      %is_tl = spirv.IEqual %mt, %c1 : i32\n"
      << "      %is_br = spirv.IEqual %mt, %c2 : i32\n"
      << "      %has_causal = spirv.INotEqual %mt, %c0 : i32\n"
      << "      %wl_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %wl_b = spirv.BitwiseAnd %wl_sh, %c1 : i32\n"
      << "      %write_lse = spirv.INotEqual %wl_b, %c0 : i32\n"
      << "      %qb_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %qb_b = spirv.BitwiseAnd %qb_sh, %c1 : i32\n"
      << "      %q_bshd = spirv.INotEqual %qb_b, %c0 : i32\n"
      << "      %kb_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %kb_b = spirv.BitwiseAnd %kb_sh, %c1 : i32\n"
      << "      %k_bshd = spirv.INotEqual %kb_b, %c0 : i32\n"
      << "      %vb_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %vb_b = spirv.BitwiseAnd %vb_sh, %c1 : i32\n"
      << "      %v_bshd = spirv.INotEqual %vb_b, %c0 : i32\n"
      << "      %d128 = spirv.IEqual %K, %c128 : i32\n"
      << "      %d_vec = spirv.ShiftRightLogical %K, %c3 : i32, i32\n"
      << "      %d_shift = spirv.Select %d128, %c4, %c3 : i1, i32\n"
      << "      %d_mask = spirv.ISub %d_vec, %c1 : i32\n"
      << "      %mp63 = spirv.IAdd %M, %c63 : i32\n"
      << "      %q_tiles = spirv.ShiftRightLogical %mp63, %c6 : i32, i32\n"
      << "      %qt_raw = spirv.UMod %wid, %q_tiles : i32\n"
      << "      %bh_id = spirv.UDiv %wid, %q_tiles : i32\n"
      << "      %h_id = spirv.UMod %bh_id, %H : i32\n"
      << "      %b_id = spirv.UDiv %bh_id, %H : i32\n"
      << "      %qt_m1 = spirv.ISub %q_tiles, %c1 : i32\n"
      << "      %qt_rev = spirv.ISub %qt_m1, %qt_raw : i32\n"
      << "      %q_tile = spirv.Select %has_causal, %qt_rev, %qt_raw : i1, i32\n"
      << "      %wg_q_base = spirv.ShiftLeftLogical %q_tile, %c6 : i32, i32\n"
      << "      %sg_q_off = spirv.ShiftLeftLogical %sg_id, %c4 : i32, i32\n"
      << "      %q_row_base = spirv.IAdd %wg_q_base, %sg_q_off : i32\n"
      << "      %my_q_row = spirv.IAdd %q_row_base, %row_local : i32\n"
      << "      %my_q_ok = spirv.ULessThan %my_q_row, %M : i32\n"
      // Vectorized (16-byte uvec4) strides for Q, K, V, and O.
      << "      %hd_v = spirv.IMul %H, %d_vec : i32\n"
      << "      %md_v = spirv.IMul %M, %d_vec : i32\n"
      << "      %nd_v = spirv.IMul %N, %d_vec : i32\n"
      << "      %q_sm_v = spirv.Select %q_bshd, %hd_v, %d_vec : i1, i32\n"
      << "      %q_sh_v = spirv.Select %q_bshd, %d_vec, %md_v : i1, i32\n"
      << "      %q_sb_v = spirv.IMul %H, %md_v : i32\n"
      << "      %k_sm_v = spirv.Select %k_bshd, %hd_v, %d_vec : i1, i32\n"
      << "      %k_sh_v = spirv.Select %k_bshd, %d_vec, %nd_v : i1, i32\n"
      << "      %k_sb_v = spirv.IMul %H, %nd_v : i32\n"
      << "      %v_sm_v = spirv.Select %v_bshd, %hd_v, %d_vec : i1, i32\n"
      << "      %v_sh_v = spirv.Select %v_bshd, %d_vec, %nd_v : i1, i32\n"
      << "      %v_sb_v = spirv.IMul %H, %nd_v : i32\n"
      << "      %qb0 = spirv.IMul %b_id, %q_sb_v : i32\n"
      << "      %qb1 = spirv.IMul %h_id, %q_sh_v : i32\n"
      << "      %q_bh_v = spirv.IAdd %qb0, %qb1 : i32\n"
      << "      %kb0 = spirv.IMul %b_id, %k_sb_v : i32\n"
      << "      %kb1 = spirv.IMul %h_id, %k_sh_v : i32\n"
      << "      %k_bh_v = spirv.IAdd %kb0, %kb1 : i32\n"
      << "      %vb0 = spirv.IMul %b_id, %v_sb_v : i32\n"
      << "      %vb1 = spirv.IMul %h_id, %v_sh_v : i32\n"
      << "      %v_bh_v = spirv.IAdd %vb0, %vb1 : i32\n"
      << "      %o_sm_v = spirv.ShiftRightLogical %o_sm, %c3 : i32, i32\n"
      << "      %ob_m = spirv.IMul %M, %o_sm_v : i32\n"
      << "      %ob0 = spirv.IMul %b_id, %ob_m : i32\n"
      << "      %ob1 = spirv.IMul %my_q_row, %o_sm_v : i32\n"
      << "      %ob2 = spirv.IMul %h_id, %d_vec : i32\n"
      << "      %ob01 = spirv.IAdd %ob0, %ob1 : i32\n"
      << "      %ob012 = spirv.IAdd %ob01, %ob2 : i32\n"
      << "      %half_v4 = spirv.ShiftLeftLogical %half_id, %c1 : i32, i32\n"
      << "      %o_row_v4 = spirv.IAdd %ob012, %half_v4 : i32\n"
      // Prologue: cooperatively load Q[64, D] into shKV (128-bit uvec4 loads).
      << "      %tot_q_v = spirv.ShiftLeftLogical %d_vec, %c6 : i32, i32\n"
      << "      spirv.Store \"Function\" %v_idx, %tid : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^ql_hdr\n"
      << "      ^ql_hdr:\n"
      << "        %qi = spirv.Load \"Function\" %v_idx : i32\n"
      << "        %ql_lt = spirv.ULessThan %qi, %tot_q_v : i32\n"
      << "        spirv.BranchConditional %ql_lt, ^ql_body, ^ql_exit\n"
      << "      ^ql_body:\n"
      << "        %qr = spirv.ShiftRightLogical %qi, %d_shift : i32, i32\n"
      << "        %qdv = spirv.BitwiseAnd %qi, %d_mask : i32\n"
      << "        %qgr = spirv.IAdd %wg_q_base, %qr : i32\n"
      << "        %q_in = spirv.ULessThan %qgr, %M : i32\n"
      << "        spirv.Store \"Function\" %v_tmpv4, %z_v4 : vector<4xi32>\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %q_in, ^qld_ok, ^qld_end\n"
      << "        ^qld_ok:\n"
      << "          %qgo0 = spirv.IMul %qgr, %q_sm_v : i32\n"
      << "          %qgo1 = spirv.IAdd %q_bh_v, %qgo0 : i32\n"
      << "          %qgo = spirv.IAdd %qgo1, %qdv : i32\n"
      << "          %qp = spirv.AccessChain %b2_v4[%c0, %qgo] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %qv4 = spirv.Load \"StorageBuffer\" %qp : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_tmpv4, %qv4 : vector<4xi32>\n"
      << "          spirv.Branch ^qld_end\n"
      << "        ^qld_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %qlv4 = spirv.Load \"Function\" %v_tmpv4 : vector<4xi32>\n"
      << "        %qsr = spirv.IMul %qr, %c68 : i32\n"
      << "        %qsc = spirv.ShiftLeftLogical %qdv, %c2 : i32, i32\n"
      << "        %qso = spirv.IAdd %qsr, %qsc : i32\n";
  emit_store_v4_shkv("ql", "%qlv4", "%qso");
  out << "        spirv.Branch ^ql_cont\n"
      << "      ^ql_cont:\n"
      << "        %qi_n = spirv.IAdd %qi, %c128 : i32\n"
      << "        spirv.Store \"Function\" %v_idx, %qi_n : i32\n"
      << "        spirv.Branch ^ql_hdr\n"
      << "      ^ql_exit:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // Load persistent Q CoopMat MatrixA fragments into subgroup VGPRs!
      << "      %q_sh_row = spirv.IMul %sg_id, %c1088 : i32\n";
  for (int t = 0; t < 4; ++t) {
    const std::string ts = std::to_string(t);
    out << "      %qc_" << ts << " = spirv.Constant " << (t * 8) << " : i32\n"
        << "      %qo_" << ts << " = spirv.IAdd %q_sh_row, %qc_" << ts << " : i32\n"
        << "      %qcp_" << ts << " = spirv.AccessChain %shKV[%qo_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
        << "      %qcm_" << ts << " = spirv.KHR.CooperativeMatrixLoad %qcp_" << ts << ", %c68, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n"
        << "      spirv.Store \"Function\" %v_q" << ts << ", %qcm_" << ts << " : " << cmA << "\n";
  }
  out << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %d128, ^q128_on, ^q128_end\n"
      << "      ^q128_on:\n";
  for (int t = 4; t < 8; ++t) {
    const std::string ts = std::to_string(t);
    out << "        %qc_" << ts << " = spirv.Constant " << (t * 8) << " : i32\n"
        << "        %qo_" << ts << " = spirv.IAdd %q_sh_row, %qc_" << ts << " : i32\n"
        << "        %qcp_" << ts << " = spirv.AccessChain %shKV[%qo_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
        << "        %qcm_" << ts << " = spirv.KHR.CooperativeMatrixLoad %qcp_" << ts << ", %c68, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n"
        << "        spirv.Store \"Function\" %v_q" << ts << ", %qcm_" << ts << " : " << cmA << "\n";
  }
  out << "        spirv.Branch ^q128_end\n"
      << "      ^q128_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";

  for (int t = 0; t < 8; ++t) {
    out << "      spirv.Store \"Function\" %v_o" << t << ", %z_cm : " << cmC << "\n";
  }
  // Helper: compute causal N-limit for any query row index r_ssa.
  auto emit_causal_lim = [&](const std::string& pfx, const std::string& r_ssa) {
    out << "      %tl_" << pfx << " = spirv.IAdd " << r_ssa << ", %c1 : i32\n"
        << "      %brs_" << pfx << " = spirv.IAdd %tl_" << pfx << ", %n_minus_m : i32\n"
        << "      %brn_" << pfx << " = spirv.SLessThan %brs_" << pfx << ", %c0 : i32\n"
        << "      %brl_" << pfx << " = spirv.Select %brn_" << pfx << ", %c0, %brs_" << pfx << " : i1, i32\n"
        << "      %cl0_" << pfx << " = spirv.Select %is_br, %brl_" << pfx << ", %N : i1, i32\n"
        << "      %cl1_" << pfx << " = spirv.Select %is_tl, %tl_" << pfx << ", %cl0_" << pfx << " : i1, i32\n"
        << "      %clg_" << pfx << " = spirv.UGreaterThan %cl1_" << pfx << ", %N : i32\n"
        << "      %" << pfx << " = spirv.Select %clg_" << pfx << ", %N, %cl1_" << pfx << " : i1, i32\n";
  };

  out << "      spirv.Store \"Function\" %v_mmax, %neg_inf : f32\n"
      << "      spirv.Store \"Function\" %v_lsum, %z_f : f32\n"
      << "      %scale = spirv.Bitcast %scale_bits : i32 to f32\n"
      << "      %scale_log2 = spirv.FMul %scale, %log2e : f32\n"
      << "      %n_minus_m = spirv.ISub %N, %M : i32\n"
      << "      %m_m1 = spirv.ISub %M, %c1 : i32\n"
      << "      %wg_q_end = spirv.IAdd %wg_q_base, %c63 : i32\n"
      << "      %wg_q_gt = spirv.UGreaterThan %wg_q_end, %m_m1 : i32\n"
      << "      %wg_max_q = spirv.Select %wg_q_gt, %m_m1, %wg_q_end : i1, i32\n"
      << "      %sg_q_end = spirv.IAdd %q_row_base, %c15 : i32\n"
      << "      %sg_q_gt = spirv.UGreaterThan %sg_q_end, %m_m1 : i32\n"
      << "      %sg_max_q = spirv.Select %sg_q_gt, %m_m1, %sg_q_end : i1, i32\n";
  emit_causal_lim("kv_limit", "%wg_max_q");
  emit_causal_lim("sg_kv_limit", "%sg_max_q");
  emit_causal_lim("row_n_eff", "%my_q_row");

  out << "      %sg_s_base = spirv.IMul %sg_id, %c512 : i32\n"
      << "      %sg_s_16 = spirv.IAdd %sg_s_base, %c16 : i32\n"
      << "      %shS_p0 = spirv.AccessChain %shS[%sg_s_base] : " << wgS << ", i32 -> " << pWgI32 << "\n"
      << "      %shS_p16 = spirv.AccessChain %shS[%sg_s_16] : " << wgS << ", i32 -> " << pWgI32 << "\n"
      << "      %rl_32 = spirv.ShiftLeftLogical %row_local, %c5 : i32, i32\n"
      << "      %rs_o0 = spirv.IAdd %sg_s_base, %rl_32 : i32\n"
      << "      %row_s_off = spirv.IAdd %rs_o0, %c_base : i32\n"
      << "      %sg_p_base = spirv.IMul %sg_id, %c320 : i32\n"
      << "      %sg_p_8 = spirv.IAdd %sg_p_base, %c8 : i32\n"
      << "      %shP_p0 = spirv.AccessChain %shP[%sg_p_base] : " << wgP << ", i32 -> " << pWgI32 << "\n"
      << "      %shP_p8 = spirv.AccessChain %shP[%sg_p_8] : " << wgP << ", i32 -> " << pWgI32 << "\n"
      << "      %rl_20 = spirv.IMul %row_local, %c20 : i32\n"
      << "      %hf_8 = spirv.ShiftLeftLogical %half_id, %c3 : i32, i32\n"
      << "      %rp_o0 = spirv.IAdd %sg_p_base, %rl_20 : i32\n"
      << "      %row_p_off = spirv.IAdd %rp_o0, %hf_8 : i32\n"
      << "      %rs_idx = spirv.IAdd %sg_q_off, %row_local : i32\n"
      << "      %rs_ptr = spirv.AccessChain %shRS[%rs_idx] : " << wgRS << ", i32 -> " << pWgF32 << "\n"
      << "      %tot_kv_v = spirv.ShiftLeftLogical %d_vec, %c5 : i32, i32\n"
      << "      %sg_q_valid = spirv.ULessThan %q_row_base, %M : i32\n"
      // Main KV loop: kv_start = 0, 32, 64, ... < kv_limit!
      << "      spirv.Store \"Function\" %v_kv, %c0 : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^kv_hdr\n"
      << "      ^kv_hdr:\n"
      << "        %kv_start = spirv.Load \"Function\" %v_kv : i32\n"
      << "        %kv_lt = spirv.ULessThan %kv_start, %kv_limit : i32\n"
      << "        spirv.BranchConditional %kv_lt, ^kv_body, ^kv_exit\n"
      << "      ^kv_body:\n"
      << "        %kv_rem = spirv.ISub %kv_limit, %kv_start : i32\n"
      << "        %rem_lt = spirv.ULessThan %kv_rem, %c32 : i32\n"
      << "        %tile_len = spirv.Select %rem_lt, %kv_rem, %c32 : i1, i32\n"
      // Cooperatively load K[32, D] into shKV[0..31] and V[32, D] into shKV[32..63].
      << "        spirv.Store \"Function\" %v_idx, %tid : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^kvl_hdr\n"
      << "        ^kvl_hdr:\n"
      << "          %kvi = spirv.Load \"Function\" %v_idx : i32\n"
      << "          %kvl_lt = spirv.ULessThan %kvi, %tot_kv_v : i32\n"
      << "          spirv.BranchConditional %kvl_lt, ^kvl_body, ^kvl_exit\n"
      << "        ^kvl_body:\n"
      << "          %kvj = spirv.ShiftRightLogical %kvi, %d_shift : i32, i32\n"
      << "          %kvdv = spirv.BitwiseAnd %kvi, %d_mask : i32\n"
      << "          %kv_in = spirv.ULessThan %kvj, %tile_len : i32\n"
      << "          spirv.Store \"Function\" %v_tmpv4, %z_v4 : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_tmpv4b, %z_v4 : vector<4xi32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %kv_in, ^kvld_ok, ^kvld_end\n"
      << "          ^kvld_ok:\n"
      << "            %gpos = spirv.IAdd %kv_start, %kvj : i32\n"
      << "            %kgo0 = spirv.IMul %gpos, %k_sm_v : i32\n"
      << "            %kgo1 = spirv.IAdd %k_bh_v, %kgo0 : i32\n"
      << "            %kgo = spirv.IAdd %kgo1, %kvdv : i32\n"
      << "            %kp = spirv.AccessChain %b3_v4[%c0, %kgo] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %kv4 = spirv.Load \"StorageBuffer\" %kp : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_tmpv4, %kv4 : vector<4xi32>\n"
      << "            %vgo0 = spirv.IMul %gpos, %v_sm_v : i32\n"
      << "            %vgo1 = spirv.IAdd %v_bh_v, %vgo0 : i32\n"
      << "            %vgo = spirv.IAdd %vgo1, %kvdv : i32\n"
      << "            %vp = spirv.AccessChain %b4_v4[%c0, %vgo] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %vv4 = spirv.Load \"StorageBuffer\" %vp : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_tmpv4b, %vv4 : vector<4xi32>\n"
      << "            spirv.Branch ^kvld_end\n"
      << "          ^kvld_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %klv4 = spirv.Load \"Function\" %v_tmpv4 : vector<4xi32>\n"
      << "          %vlv4 = spirv.Load \"Function\" %v_tmpv4b : vector<4xi32>\n"
      << "          %ksr = spirv.IMul %kvj, %c68 : i32\n"
      << "          %ksc = spirv.ShiftLeftLogical %kvdv, %c2 : i32, i32\n"
      << "          %kso = spirv.IAdd %ksr, %ksc : i32\n"
      << "          %vso = spirv.IAdd %kso, %c2176 : i32\n";
  emit_store_v4_shkv("kl", "%klv4", "%kso");
  emit_store_v4_shkv("vl", "%vlv4", "%vso");
  out << "          spirv.Branch ^kvl_cont\n"
      << "        ^kvl_cont:\n"
      << "          %kvi_n = spirv.IAdd %kvi, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_idx, %kvi_n : i32\n"
      << "          spirv.Branch ^kvl_hdr\n"
      << "        ^kvl_exit:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        %sg_kv_ok = spirv.ULessThan %kv_start, %sg_kv_limit : i32\n"
      << "        %sg_work = spirv.LogicalAnd %sg_q_valid, %sg_kv_ok : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %sg_work, ^sg_do, ^sg_end\n"
      << "        ^sg_do:\n"
      // 1. Hardware CoopMat S[16, 32] = Q[16, D] * K[32, D]^T (zero-transpose ColumnMajor K!).
      << "          spirv.Store \"Function\" %vs0, %z_cm : " << cmC << "\n"
      << "          spirv.Store \"Function\" %vs1, %z_cm : " << cmC << "\n";
  auto emit_qk_step = [&](int t) {
    const std::string ts = std::to_string(t);
    out << "          %qk_q" << ts << " = spirv.Load \"Function\" %v_q" << ts << " : " << cmA << "\n"
        << "          %qk_o0_" << ts << " = spirv.Constant " << (t * 8) << " : i32\n"
        << "          %qk_o1_" << ts << " = spirv.Constant " << (1088 + t * 8) << " : i32\n"
        << "          %qk_p0_" << ts << " = spirv.AccessChain %shKV[%qk_o0_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
        << "          %qk_p1_" << ts << " = spirv.AccessChain %shKV[%qk_o1_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
        << "          %qk_k0_" << ts << " = spirv.KHR.CooperativeMatrixLoad %qk_p0_" << ts << ", %c68, <ColumnMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
        << "          %qk_k1_" << ts << " = spirv.KHR.CooperativeMatrixLoad %qk_p1_" << ts << ", %c68, <ColumnMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
        << "          %qk_a0_" << ts << " = spirv.Load \"Function\" %vs0 : " << cmC << "\n"
        << "          %qk_a1_" << ts << " = spirv.Load \"Function\" %vs1 : " << cmC << "\n"
        << "          %qk_m0_" << ts << " = spirv.KHR.CooperativeMatrixMulAdd %qk_q" << ts << ", %qk_k0_" << ts << ", %qk_a0_" << ts << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
        << "          %qk_m1_" << ts << " = spirv.KHR.CooperativeMatrixMulAdd %qk_q" << ts << ", %qk_k1_" << ts << ", %qk_a1_" << ts << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
        << "          spirv.Store \"Function\" %vs0, %qk_m0_" << ts << " : " << cmC << "\n"
        << "          spirv.Store \"Function\" %vs1, %qk_m1_" << ts << " : " << cmC << "\n";
  };
  for (int t = 0; t < 4; ++t) emit_qk_step(t);
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %d128, ^qk128_on, ^qk128_end\n"
      << "          ^qk128_on:\n";
  for (int t = 4; t < 8; ++t) emit_qk_step(t);
  out << "            spirv.Branch ^qk128_end\n"
      << "          ^qk128_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %s0_fin = spirv.Load \"Function\" %vs0 : " << cmC << "\n"
      << "          %s1_fin = spirv.Load \"Function\" %vs1 : " << cmC << "\n"
      << "          spirv.KHR.CooperativeMatrixStore %shS_p0, %s0_fin, %c32, <RowMajor> : " << pWgI32 << ", " << cmC << ", i32\n"
      << "          spirv.KHR.CooperativeMatrixStore %shS_p16, %s1_fin, %c32, <RowMajor> : " << pWgI32 << ", " << cmC << ", i32\n"
      << "          spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";

  // 2. FP32 Lazy Skip-Scale Online Softmax (2 paired lanes per row -> 1-op ShuffleXor!).
  out << "          spirv.Store \"Function\" %v_mhalf, %neg_inf : f32\n";
  for (int c = 0; c < 16; ++c) {
    const std::string cs = std::to_string(c);
    out << "          %scc_" << cs << " = spirv.Constant " << c << " : i32\n"
        << "          %sc_col_" << cs << " = spirv.IAdd %c_base, %scc_" << cs << " : i32\n"
        << "          %sc_pos_" << cs << " = spirv.IAdd %kv_start, %sc_col_" << cs << " : i32\n"
        << "          %sc_in0_" << cs << " = spirv.ULessThan %sc_pos_" << cs << ", %row_n_eff : i32\n"
        << "          %sc_in_" << cs << " = spirv.LogicalAnd %sc_in0_" << cs << ", %my_q_ok : i1\n"
        << "          %sc_si_" << cs << " = spirv.IAdd %row_s_off, %scc_" << cs << " : i32\n"
        << "          %sc_sp_" << cs << " = spirv.AccessChain %shS[%sc_si_" << cs << "] : " << wgS << ", i32 -> " << pWgI32 << "\n"
        << "          %sc_sw_" << cs << " = spirv.Load \"Workgroup\" %sc_sp_" << cs << " : i32\n"
        << "          %sc_sf_" << cs << " = spirv.Bitcast %sc_sw_" << cs << " : i32 to f32\n"
        << "          %sc_sv_" << cs << " = spirv.FMul %sc_sf_" << cs << ", %scale_log2 : f32\n"
        << "          %sc_v_" << cs << " = spirv.Select %sc_in_" << cs << ", %sc_sv_" << cs << ", %neg_inf : i1, f32\n"
        << "          spirv.Store \"Function\" %v_sc" << cs << ", %sc_v_" << cs << " : f32\n"
        << "          %mh_p_" << cs << " = spirv.Load \"Function\" %v_mhalf : f32\n"
        << "          %mh_gt_" << cs << " = spirv.FOrdGreaterThan %sc_v_" << cs << ", %mh_p_" << cs << " : f32\n"
        << "          %mh_n_" << cs << " = spirv.Select %mh_gt_" << cs << ", %sc_v_" << cs << ", %mh_p_" << cs << " : i1, f32\n"
        << "          spirv.Store \"Function\" %v_mhalf, %mh_n_" << cs << " : f32\n";
  }
  out << "          %m_half = spirv.Load \"Function\" %v_mhalf : f32\n"
      << "          %m_peer = spirv.GroupNonUniformShuffleXor <Subgroup> %m_half, %c1 : f32, i32\n"
      << "          %m_gt = spirv.FOrdGreaterThan %m_peer, %m_half : f32\n"
      << "          %m_tile = spirv.Select %m_gt, %m_peer, %m_half : i1, f32\n"
      << "          %mt_ok = spirv.FOrdGreaterThan %m_tile, %neg_huge : f32\n"
      << "          %valid_row = spirv.LogicalAnd %mt_ok, %my_q_ok : i1\n"
      << "          %m_max = spirv.Load \"Function\" %v_mmax : f32\n"
      << "          %l_sum = spirv.Load \"Function\" %v_lsum : f32\n"
      << "          %l_is0 = spirv.FOrdEqual %l_sum, %z_f : f32\n"
      << "          %l_pos = spirv.FOrdGreaterThan %l_sum, %z_f : f32\n"
      << "          %first_act = spirv.LogicalAnd %valid_row, %l_is0 : i1\n"
      << "          %m_diff = spirv.FSub %m_tile, %m_max : f32\n"
      << "          %m_jump = spirv.FOrdGreaterThan %m_diff, %skip_thresh : f32\n"
      << "          %ex0 = spirv.LogicalAnd %valid_row, %l_pos : i1\n"
      << "          %ex_skip = spirv.LogicalAnd %ex0, %m_jump : i1\n"
      // Wave32 OR reduction for subgroupAny(exceeds_skip) using ShuffleXor!
      << "          %orb0 = spirv.Select %ex_skip, %c1, %c0 : i1, i32\n"
      << "          %or16 = spirv.GroupNonUniformShuffleXor <Subgroup> %orb0, %c16 : i32, i32\n"
      << "          %orr16 = spirv.BitwiseOr %orb0, %or16 : i32\n"
      << "          %or8 = spirv.GroupNonUniformShuffleXor <Subgroup> %orr16, %c8 : i32, i32\n"
      << "          %orr8 = spirv.BitwiseOr %orr16, %or8 : i32\n"
      << "          %or4 = spirv.GroupNonUniformShuffleXor <Subgroup> %orr8, %c4 : i32, i32\n"
      << "          %orr4 = spirv.BitwiseOr %orr8, %or4 : i32\n"
      << "          %or2 = spirv.GroupNonUniformShuffleXor <Subgroup> %orr4, %c2 : i32, i32\n"
      << "          %orr2 = spirv.BitwiseOr %orr4, %or2 : i32\n"
      << "          %or1 = spirv.GroupNonUniformShuffleXor <Subgroup> %orr2, %c1 : i32, i32\n"
      << "          %orr1 = spirv.BitwiseOr %orr2, %or1 : i32\n"
      << "          %do_rescale = spirv.INotEqual %orr1, %c0 : i32\n"
      << "          %mt_gt_mm = spirv.FOrdGreaterThan %m_tile, %m_max : f32\n"
      << "          %m_comb = spirv.Select %mt_gt_mm, %m_tile, %m_max : i1, f32\n"
      << "          %do_rs_v = spirv.LogicalAnd %do_rescale, %valid_row : i1\n"
      << "          %mn0 = spirv.Select %do_rs_v, %m_comb, %m_max : i1, f32\n"
      << "          %m_new = spirv.Select %first_act, %m_tile, %mn0 : i1, f32\n"
      << "          %dm_rs = spirv.FSub %m_max, %m_new : f32\n"
      << "          %rs_exp = spirv.GL.Exp2 %dm_rs : f32\n"
      << "          %rs_pos = spirv.Select %l_pos, %rs_exp, %one_f : i1, f32\n"
      << "          %rs0 = spirv.Select %do_rs_v, %rs_pos, %one_f : i1, f32\n"
      << "          %rescale = spirv.Select %first_act, %z_f, %rs0 : i1, f32\n"
      << "          %wr_rs = spirv.LogicalAnd %do_rescale, %is_half0 : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %wr_rs, ^wrs_on, ^wrs_end\n"
      << "          ^wrs_on:\n"
      << "            spirv.Store \"Workgroup\" %rs_ptr, %rescale : f32\n"
      << "            spirv.Branch ^wrs_end\n"
      << "          ^wrs_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Store \"Function\" %v_lhalf, %z_f : f32\n";
  for (int c = 0; c < 16; ++c) {
    const std::string cs = std::to_string(c);
    out << "          %psc_" << cs << " = spirv.Load \"Function\" %v_sc" << cs << " : f32\n"
        << "          %pok0_" << cs << " = spirv.FOrdGreaterThan %psc_" << cs << ", %neg_huge : f32\n"
        << "          %pok_" << cs << " = spirv.LogicalAnd %valid_row, %pok0_" << cs << " : i1\n"
        << "          %pds_" << cs << " = spirv.FSub %psc_" << cs << ", %m_new : f32\n"
        << "          %pex_" << cs << " = spirv.GL.Exp2 %pds_" << cs << " : f32\n"
        << "          %pv_" << cs << " = spirv.Select %pok_" << cs << ", %pex_" << cs << ", %z_f : i1, f32\n"
        << "          %lh_p_" << cs << " = spirv.Load \"Function\" %v_lhalf : f32\n"
        << "          %lh_n_" << cs << " = spirv.FAdd %lh_p_" << cs << ", %pv_" << cs << " : f32\n"
        << "          spirv.Store \"Function\" %v_lhalf, %lh_n_" << cs << " : f32\n";
  }
  out << "          %l_half = spirv.Load \"Function\" %v_lhalf : f32\n"
      << "          %l_peer = spirv.GroupNonUniformShuffleXor <Subgroup> %l_half, %c1 : f32, i32\n"
      << "          %l_tile = spirv.FAdd %l_half, %l_peer : f32\n"
      << "          %ls_new = spirv.GL.Fma %l_sum, %rescale, %l_tile : f32\n"
      << "          %ls_fin = spirv.Select %valid_row, %ls_new, %l_sum : i1, f32\n"
      << "          %mm_fin = spirv.Select %valid_row, %m_new, %m_max : i1, f32\n"
      << "          spirv.Store \"Function\" %v_lsum, %ls_fin : f32\n"
      << "          spirv.Store \"Function\" %v_mmax, %mm_fin : f32\n";
  // Pack P[16] f32 -> 8 x i32 (16 f16) into shP!
  for (int g = 0; g < 4; ++g) {
    const int base = g * 4;
    const std::string gs = std::to_string(g);
    out << "          %pf4_" << gs << " = spirv.CompositeConstruct %pv_" << (base + 0)
        << ", %pv_" << (base + 1) << ", %pv_" << (base + 2) << ", %pv_" << (base + 3)
        << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "          %ph4_" << gs << " = spirv.FConvert %pf4_" << gs << " : vector<4xf32> to vector<4xf16>\n"
        << "          %pi2_" << gs << " = spirv.Bitcast %ph4_" << gs << " : vector<4xf16> to vector<2xi32>\n"
        << "          %pw0_" << gs << " = spirv.CompositeExtract %pi2_" << gs << "[0 : i32] : vector<2xi32>\n"
        << "          %pw1_" << gs << " = spirv.CompositeExtract %pi2_" << gs << "[1 : i32] : vector<2xi32>\n"
        << "          %pc0_" << gs << " = spirv.Constant " << (g * 2 + 0) << " : i32\n"
        << "          %pc1_" << gs << " = spirv.Constant " << (g * 2 + 1) << " : i32\n"
        << "          %po0_" << gs << " = spirv.IAdd %row_p_off, %pc0_" << gs << " : i32\n"
        << "          %po1_" << gs << " = spirv.IAdd %row_p_off, %pc1_" << gs << " : i32\n"
        << "          %pp0_" << gs << " = spirv.AccessChain %shP[%po0_" << gs << "] : " << wgP << ", i32 -> " << pWgI32 << "\n"
        << "          %pp1_" << gs << " = spirv.AccessChain %shP[%po1_" << gs << "] : " << wgP << ", i32 -> " << pWgI32 << "\n"
        << "          spirv.Store \"Workgroup\" %pp0_" << gs << ", %pw0_" << gs << " : i32\n"
        << "          spirv.Store \"Workgroup\" %pp1_" << gs << ", %pw1_" << gs << " : i32\n";
  }
  out << "          spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // 3. Lazy per-row O rescale (skipped ~70-90% of tiles via 6.0-log2 threshold!).
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_rescale, ^rs_do, ^rs_end\n"
      << "          ^rs_do:\n";
  emit_rescale_pair("01", 0, 1);
  emit_rescale_pair("23", 2, 3);
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %d128, ^rs128_on, ^rs128_end\n"
      << "            ^rs128_on:\n";
  emit_rescale_pair("45", 4, 5);
  emit_rescale_pair("67", 6, 7);
  out << "              spirv.Branch ^rs128_end\n"
      << "            ^rs128_end:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^rs_end\n"
      << "          ^rs_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // 4. Hardware CoopMat O[16, D] += P[16, 32] * V[32, D]!
      << "          %p0_cm = spirv.KHR.CooperativeMatrixLoad %shP_p0, %c20, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n"
      << "          %p1_cm = spirv.KHR.CooperativeMatrixLoad %shP_p8, %c20, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n";
  auto emit_pv_step = [&](int t) {
    const std::string ts = std::to_string(t);
    out << "          %pv_o0_" << ts << " = spirv.Constant " << (2176 + t * 8) << " : i32\n"
        << "          %pv_o1_" << ts << " = spirv.Constant " << (3264 + t * 8) << " : i32\n"
        << "          %pv_p0_" << ts << " = spirv.AccessChain %shKV[%pv_o0_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
        << "          %pv_p1_" << ts << " = spirv.AccessChain %shKV[%pv_o1_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
        << "          %pv_v0_" << ts << " = spirv.KHR.CooperativeMatrixLoad %pv_p0_" << ts << ", %c68, <RowMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
        << "          %pv_v1_" << ts << " = spirv.KHR.CooperativeMatrixLoad %pv_p1_" << ts << ", %c68, <RowMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
        << "          %pv_a_" << ts << " = spirv.Load \"Function\" %v_o" << ts << " : " << cmC << "\n"
        << "          %pv_m0_" << ts << " = spirv.KHR.CooperativeMatrixMulAdd %p0_cm, %pv_v0_" << ts << ", %pv_a_" << ts << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
        << "          %pv_m1_" << ts << " = spirv.KHR.CooperativeMatrixMulAdd %p1_cm, %pv_v1_" << ts << ", %pv_m0_" << ts << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
        << "          spirv.Store \"Function\" %v_o" << ts << ", %pv_m1_" << ts << " : " << cmC << "\n";
  };
  for (int t = 0; t < 4; ++t) emit_pv_step(t);
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %d128, ^pv128_on, ^pv128_end\n"
      << "          ^pv128_on:\n";
  for (int t = 4; t < 8; ++t) emit_pv_step(t);
  out << "            spirv.Branch ^pv128_end\n"
      << "          ^pv128_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sg_end\n"
      << "        ^sg_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Branch ^kv_cont\n"
      << "      ^kv_cont:\n"
      << "        %kv_nxt = spirv.IAdd %kv_start, %c32 : i32\n"
      << "        spirv.Store \"Function\" %v_kv, %kv_nxt : i32\n"
      << "        spirv.Branch ^kv_hdr\n"
      << "      ^kv_exit:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Final normalization + coalesced 128-bit O writeback + optional exact LSE output!
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %sg_q_valid, ^ep_do, ^ep_end\n"
      << "      ^ep_do:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_half0, ^ep_rs, ^ep_rs_end\n"
      << "        ^ep_rs:\n"
      << "          %fin_l = spirv.Load \"Function\" %v_lsum : f32\n"
      << "          %fin_m = spirv.Load \"Function\" %v_mmax : f32\n"
      << "          %fin_pos = spirv.FOrdGreaterThan %fin_l, %z_f : f32\n"
      << "          %fin_ok = spirv.LogicalAnd %fin_pos, %my_q_ok : i1\n"
      << "          %fin_safe = spirv.Select %fin_ok, %fin_l, %one_f : i1, f32\n"
      << "          %inv_r = spirv.FDiv %one_f, %fin_safe : f32\n"
      << "          %inv_l = spirv.Select %fin_ok, %inv_r, %z_f : i1, f32\n"
      << "          spirv.Store \"Workgroup\" %rs_ptr, %inv_l : f32\n"
      << "          %do_lse = spirv.LogicalAnd %write_lse, %my_q_ok : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_lse, ^lse_do, ^lse_e\n"
      << "          ^lse_do:\n"
      << "            %mp31 = spirv.IAdd %M, %c31 : i32\n"
      << "            %lse_q = spirv.UDiv %mp31, %c32 : i32\n"
      << "            %lse_dim = spirv.IMul %lse_q, %c32 : i32\n"
      << "            %lse_bh = spirv.IMul %bh_id, %lse_dim : i32\n"
      << "            %lse_el = spirv.IAdd %lse_bh, %my_q_row : i32\n"
      << "            %m_nat = spirv.FMul %fin_m, %ln2 : f32\n"
      << "            %log_l = spirv.GL.Log %fin_safe : f32\n"
      << "            %lse_raw = spirv.FAdd %m_nat, %log_l : f32\n"
      << "            %lse_v = spirv.Select %fin_ok, %lse_raw, %z_f : i1, f32\n"
      << "            %lse_p = spirv.AccessChain %b1_f32[%c0, %lse_el] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %lse_p, %lse_v : f32\n"
      << "            spirv.Branch ^lse_e\n"
      << "          ^lse_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ep_rs_end\n"
      << "        ^ep_rs_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  emit_store_out_pair("01", 0, 1, 0);
  emit_store_out_pair("23", 2, 3, 4);
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %d128, ^so128_on, ^so128_end\n"
      << "        ^so128_on:\n";
  emit_store_out_pair("45", 4, 5, 8);
  emit_store_out_pair("67", 6, 7, 12);
  out << "          spirv.Branch ^so128_end\n"
      << "        ^so128_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^ep_end\n"
      << "      ^ep_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done_wg\n"
      << "    ^done_wg:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@shKV, @shS, @shP, @shRowScale, @arg0_v4, @arg1_f32, @arg2_v4, @arg3_v4, @arg4_v4";
  for (std::size_t i = 0U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_general_fmha_bwd_coopmat_spirv_mlir(const compiler::Kernel& kernel) {
  // Direct SPIR-V 1.6 Wave32 VK_KHR_cooperative_matrix (16x16x16 FP16->FP32) FlashAttention-2 Backward:
  //   Workgroup: 128 threads = 4 Wave32 subgroups, BR=64 rows/WG (16 rows/wave), BC=32.
  //   Total On-Chip LDS = 29.75 KiB <= 32 KiB (2 full WGs/CU on RDNA3, 0 bank conflicts):
  //     @shKV  = 64 * 66 i32  = 16,896 B (prologue A0/A1 -> streaming B0[32,D] + B1[32,D], stride 66)
  //     @shS   = 64 * 34 i32  =  8,704 B (S/dP[16,32] f32 + epilogue store scratch, stride 34)
  //     @shP   = 64 * 18 i32  =  4,608 B (P/dS[16,32] f16, stride 18 i32, zero bank conflicts)
  //     @shLse = 32 f32       =    128 B (per-Q-row -LSE*log2(e) tile for dK/dV)
  //     @shDel = 32 f32       =    128 B (per-Q-row delta tile for dK/dV)
  //   Unified 4-mode WMMA backward (FP16, D in {64, 128}, BHSD/BSHD, NoMask/CausalTL/CausalBR):
  //     mode 0 (dQ):    Q,dO resident in VGPRs -> stream K,V -> S=Q@K^T, dP=dO@V^T, dQ+=dS@K
  //     mode 1 (dK):    K,V  resident in VGPRs -> stream Q,dO -> S^T=K@Q^T, dP^T=V@dO^T, dK+=dS^T@Q
  //     mode 2 (dV):    K    resident in VGPRs -> stream Q,dO -> S^T=K@Q^T, dV+=P^T@dO
  //     mode 3 (dK+dV): single-pass fused dK (@arg0_v4) + dV (@arg7_v4), 0 extra LDS, 0 VGPR spills
  //                     (D=64: K,V resident; D=128: K resident, V streamed L0-cached via @arg3_f16)
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const cmA = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixA>";
  const char* const cmB = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixB>";
  const char* const cmC = "!spirv.coopmatrix<16x16xf32, Subgroup, MatrixAcc>";
  const char* const sbI16 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF16 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV4 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
  const char* const wgKV = "!spirv.ptr<!spirv.array<4224 x i32>, Workgroup>";
  const char* const wgS = "!spirv.ptr<!spirv.array<2176 x i32>, Workgroup>";
  const char* const wgP = "!spirv.ptr<!spirv.array<1152 x i32>, Workgroup>";
  const char* const wg32F = "!spirv.ptr<!spirv.array<32 x f32>, Workgroup>";
  const char* const pWgI32 = "!spirv.ptr<i32, Workgroup>";
  const char* const pWgF32 = "!spirv.ptr<f32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope, CooperativeMatrixKHR], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model, SPV_KHR_cooperative_matrix]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shKV : " << wgKV << "\n"
      << "  spirv.GlobalVariable @shS : " << wgS << "\n"
      << "  spirv.GlobalVariable @shP : " << wgP << "\n"
      << "  spirv.GlobalVariable @shLse : " << wg32F << "\n"
      << "  spirv.GlobalVariable @shDel : " << wg32F << "\n"
      << "  spirv.GlobalVariable @arg0_v4 bind(0, 0) : " << sbV4 << "\n"
      << "  spirv.GlobalVariable @arg1_v4 bind(0, 1) : " << sbV4 << "\n"
      << "  spirv.GlobalVariable @arg2_v4 bind(0, 2) : " << sbV4 << "\n"
      << "  spirv.GlobalVariable @arg3_v4 bind(0, 3) : " << sbV4 << "\n"
      << "  spirv.GlobalVariable @arg3_f16 bind(0, 3) : " << sbF16 << "\n"
      << "  spirv.GlobalVariable @arg4_v4 bind(0, 4) : " << sbV4 << "\n"
      << "  spirv.GlobalVariable @arg5_f32 bind(0, 5) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg6_f32 bind(0, 6) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg7_v4 bind(0, 7) : " << sbV4 << "\n";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI16 << "\n";
  }
  for (std::size_t i = 8U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  for (int t = 0; t < 8; ++t) {
    out << "    %v_a" << t << " = spirv.Variable : !spirv.ptr<" << cmA << ", Function>\n"
        << "    %v_b" << t << " = spirv.Variable : !spirv.ptr<" << cmA << ", Function>\n"
        << "    %v_acc" << t << " = spirv.Variable : !spirv.ptr<" << cmC << ", Function>\n"
        << "    %v_accv" << t << " = spirv.Variable : !spirv.ptr<" << cmC << ", Function>\n";
  }
  out << "    %vs0 = spirv.Variable : !spirv.ptr<" << cmC << ", Function>\n"
      << "    %v_mylse = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_mydel = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_lse_t = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_del_t = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_idx = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_t = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tmpv4 = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_tmpv4b = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c11 = spirv.Constant 11 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c18 = spirv.Constant 18 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c34 = spirv.Constant 34 : i32\n"
      << "    %c63 = spirv.Constant 63 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c66 = spirv.Constant 66 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c288 = spirv.Constant 288 : i32\n"
      << "    %c544 = spirv.Constant 544 : i32\n"
      << "    %c1056 = spirv.Constant 1056 : i32\n"
      << "    %c2112 = spirv.Constant 2112 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %log2e = spirv.Constant 1.44269504e+00 : f32\n"
      << "    %neg_log2e = spirv.Constant -1.44269504e+00 : f32\n"
      << "    %neg_safe = spirv.Constant -8.000000e+01 : f32\n"
      << "    %z_v4 = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %z_cm = spirv.Constant dense<0.000000e+00> : " << cmC << "\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shKV = spirv.mlir.addressof @shKV : " << wgKV << "\n"
      << "    %shS = spirv.mlir.addressof @shS : " << wgS << "\n"
      << "    %shP = spirv.mlir.addressof @shP : " << wgP << "\n"
      << "    %shLse = spirv.mlir.addressof @shLse : " << wg32F << "\n"
      << "    %shDel = spirv.mlir.addressof @shDel : " << wg32F << "\n"
      << "    %b0_v4 = spirv.mlir.addressof @arg0_v4 : " << sbV4 << "\n"
      << "    %b1_v4 = spirv.mlir.addressof @arg1_v4 : " << sbV4 << "\n"
      << "    %b2_v4 = spirv.mlir.addressof @arg2_v4 : " << sbV4 << "\n"
      << "    %b3_v4 = spirv.mlir.addressof @arg3_v4 : " << sbV4 << "\n"
      << "    %b3_f16 = spirv.mlir.addressof @arg3_f16 : " << sbF16 << "\n"
      << "    %b4_v4 = spirv.mlir.addressof @arg4_v4 : " << sbV4 << "\n"
      << "    %b5_f32 = spirv.mlir.addressof @arg5_f32 : " << sbF32 << "\n"
      << "    %b6_f32 = spirv.mlir.addressof @arg6_f32 : " << sbF32 << "\n"
      << "    %b7_v4 = spirv.mlir.addressof @arg7_v4 : " << sbV4 << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %sg_id_raw = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %sg_id = spirv.GroupNonUniformShuffle <Subgroup> %sg_id_raw, %c0 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %row_local = spirv.ShiftRightLogical %lane, %c1 : i32, i32\n"
      << "    %half_id = spirv.BitwiseAnd %lane, %c1 : i32\n"
      << "    %c_base = spirv.ShiftLeftLogical %half_id, %c4 : i32, i32\n";

  const char* const s_names[8] = {
      "total_wgs", "flags", "scale_bits", "pack_hm", "pack_nk", "pack_kv_lse", "del_sh", "bias_sm"};
  for (std::size_t si = 0U; si < 8U; ++si) {
    const std::size_t ai = 8U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << sbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << sbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  auto emit_store_v4_shkv = [&](const std::string& pfx, const std::string& v4_ssa,
                                const std::string& off_ssa) {
    const char* const offs[4] = {nullptr, "%c1", "%c2", "%c3"};
    for (int j = 0; j < 4; ++j) {
      const std::string jt = pfx + "_" + std::to_string(j);
      out << "        %ex_" << jt << " = spirv.CompositeExtract " << v4_ssa << "[" << j
          << " : i32] : vector<4xi32>\n";
      if (j == 0) {
        out << "        %kp_" << jt << " = spirv.AccessChain %shKV[" << off_ssa << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n";
      } else {
        out << "        %ko_" << jt << " = spirv.IAdd " << off_ssa << ", " << offs[j] << " : i32\n"
            << "        %kp_" << jt << " = spirv.AccessChain %shKV[%ko_" << jt << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n";
      }
      out << "        spirv.Store \"Workgroup\" %kp_" << jt << ", %ex_" << jt << " : i32\n";
    }
  };

  // Helper: CoopMat GEMM S[16, 32] = A_var[16, 16*num_tiles] * shKV[kv_base..]^T -> @shS
  // Computes cols 0..15 then cols 16..31 sequentially (16 temp VGPRs peak, zero spill!).
  auto emit_ab_t_gemm_fixed = [&](const std::string& pfx, const char* a_var_pfx, int kv_base,
                                  int num_tiles) {
    for (int half = 0; half < 2; ++half) {
      const std::string hp = pfx + "_h" + std::to_string(half);
      out << "          spirv.Store \"Function\" %vs0, %z_cm : " << cmC << "\n";
      for (int t = 0; t < num_tiles; ++t) {
        const std::string ts = hp + "_" + std::to_string(t);
        out << "          %ga_" << ts << " = spirv.Load \"Function\" " << a_var_pfx << t << " : " << cmA << "\n"
            << "          %go_" << ts << " = spirv.Constant " << (kv_base + half * 1056 + t * 8) << " : i32\n"
            << "          %gp_" << ts << " = spirv.AccessChain %shKV[%go_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
            << "          %gb_" << ts << " = spirv.KHR.CooperativeMatrixLoad %gp_" << ts << ", %c66, <ColumnMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
            << "          %gc_" << ts << " = spirv.Load \"Function\" %vs0 : " << cmC << "\n"
            << "          %gm_" << ts << " = spirv.KHR.CooperativeMatrixMulAdd %ga_" << ts << ", %gb_" << ts << ", %gc_" << ts << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
            << "          spirv.Store \"Function\" %vs0, %gm_" << ts << " : " << cmC << "\n";
      }
      out << "          %sf_" << hp << " = spirv.Load \"Function\" %vs0 : " << cmC << "\n"
          << "          spirv.KHR.CooperativeMatrixStore " << (half == 0 ? "%shS_p0" : "%shS_p16")
          << ", %sf_" << hp << ", %c34, <RowMajor> : " << pWgI32 << ", " << cmC << ", i32\n";
    }
  };

  // Helper: CoopMat GEMM dP^T[16, 32] = V_direct(@arg3_f16)[16, 128] * shKV[kv_base..]^T -> @shS,
  // zero-spill L0-cached streaming for mode=3 D=128 (sequential halves, 16 temp VGPRs peak).
  auto emit_ab_t_gemm_direct_v128 = [&](const std::string& pfx, int kv_base) {
    for (int half = 0; half < 2; ++half) {
      const std::string hp = pfx + "_h" + std::to_string(half);
      out << "          spirv.Store \"Function\" %vs0, %z_cm : " << cmC << "\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %v_rows_ok, ^" << hp << "_ok, ^" << hp << "_end\n"
          << "          ^" << hp << "_ok:\n";
      for (int t = 0; t < 8; ++t) {
        const std::string ts = hp + "_" + std::to_string(t);
        out << "            %vc_" << ts << " = spirv.Constant " << (t * 16) << " : i32\n"
            << "            %vo_" << ts << " = spirv.IAdd %v_sg_f16, %vc_" << ts << " : i32\n"
            << "            %vp_" << ts << " = spirv.AccessChain %b3_f16[%c0, %vo_" << ts << "] : " << sbF16
            << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
            << "            %ga_" << ts << " = spirv.KHR.CooperativeMatrixLoad %vp_" << ts << ", %v_sm_f16, <RowMajor> : !spirv.ptr<f16, StorageBuffer>, i32 -> " << cmA << "\n"
            << "            %go_" << ts << " = spirv.Constant " << (kv_base + half * 1056 + t * 8) << " : i32\n"
            << "            %gp_" << ts << " = spirv.AccessChain %shKV[%go_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
            << "            %gb_" << ts << " = spirv.KHR.CooperativeMatrixLoad %gp_" << ts << ", %c66, <ColumnMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
            << "            %gc_" << ts << " = spirv.Load \"Function\" %vs0 : " << cmC << "\n"
            << "            %gm_" << ts << " = spirv.KHR.CooperativeMatrixMulAdd %ga_" << ts << ", %gb_" << ts << ", %gc_" << ts << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
            << "            spirv.Store \"Function\" %vs0, %gm_" << ts << " : " << cmC << "\n";
      }
      out << "            spirv.Branch ^" << hp << "_end\n"
          << "          ^" << hp << "_end:\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %dv_" << hp << " = spirv.Load \"Function\" %vs0 : " << cmC << "\n"
          << "          spirv.KHR.CooperativeMatrixStore " << (half == 0 ? "%shS_p0" : "%shS_p16")
          << ", %dv_" << hp << ", %c34, <RowMajor> : " << pWgI32 << ", " << cmC << ", i32\n";
    }
  };

  // Helper: CoopMat GEMM S[16, 32] = A_var[16, D] * shKV[kv_base..]^T -> @shS (sequential halves, 16 temp VGPRs).
  auto emit_ab_t_gemm = [&](const std::string& pfx, const char* a_var_pfx, int kv_base) {
    for (int half = 0; half < 2; ++half) {
      const std::string hp = pfx + "_h" + std::to_string(half);
      out << "          spirv.Store \"Function\" %vs0, %z_cm : " << cmC << "\n";
      auto step = [&](int t) {
        const std::string ts = hp + "_" + std::to_string(t);
        out << "          %ga_" << ts << " = spirv.Load \"Function\" " << a_var_pfx << t << " : " << cmA << "\n"
            << "          %go_" << ts << " = spirv.Constant " << (kv_base + half * 1056 + t * 8) << " : i32\n"
            << "          %gp_" << ts << " = spirv.AccessChain %shKV[%go_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
            << "          %gb_" << ts << " = spirv.KHR.CooperativeMatrixLoad %gp_" << ts << ", %c66, <ColumnMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
            << "          %gc_" << ts << " = spirv.Load \"Function\" %vs0 : " << cmC << "\n"
            << "          %gm_" << ts << " = spirv.KHR.CooperativeMatrixMulAdd %ga_" << ts << ", %gb_" << ts << ", %gc_" << ts << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
            << "          spirv.Store \"Function\" %vs0, %gm_" << ts << " : " << cmC << "\n";
      };
      for (int t = 0; t < 4; ++t) step(t);
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %d128, ^" << hp << "_128_on, ^" << hp << "_128_end\n"
          << "          ^" << hp << "_128_on:\n";
      for (int t = 4; t < 8; ++t) step(t);
      out << "            spirv.Branch ^" << hp << "_128_end\n"
          << "          ^" << hp << "_128_end:\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %sf_" << hp << " = spirv.Load \"Function\" %vs0 : " << cmC << "\n"
          << "          spirv.KHR.CooperativeMatrixStore " << (half == 0 ? "%shS_p0" : "%shS_p16")
          << ", %sf_" << hp << ", %c34, <RowMajor> : " << pWgI32 << ", " << cmC << ", i32\n";
    }
  };

  // Helper: CoopMat GEMM acc_var_pfx[0..num_tiles-1] += shP[16, 32] (<RowMajor>) * shKV[kv_base..](<RowMajor>).
  // Two-pass k-split (w0 then w1): only 16 temp VGPRs peak instead of 32!
  auto emit_wb_acc_gemm_fixed = [&](const std::string& pfx, const char* acc_var_pfx, int kv_base,
                                    int num_tiles) {
    for (int kh = 0; kh < 2; ++kh) {
      const std::string kp = pfx + "_k" + std::to_string(kh);
      out << "          %w_" << kp << " = spirv.KHR.CooperativeMatrixLoad "
          << (kh == 0 ? "%shP_p0" : "%shP_p8") << ", %c18, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n";
      for (int t = 0; t < num_tiles; ++t) {
        const std::string ts = kp + "_" + std::to_string(t);
        out << "          %bo_" << ts << " = spirv.Constant " << (kv_base + kh * 1056 + t * 8) << " : i32\n"
            << "          %bp_" << ts << " = spirv.AccessChain %shKV[%bo_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
            << "          %bb_" << ts << " = spirv.KHR.CooperativeMatrixLoad %bp_" << ts << ", %c66, <RowMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
            << "          %ac0_" << ts << " = spirv.Load \"Function\" " << acc_var_pfx << t << " : " << cmC << "\n"
            << "          %ac1_" << ts << " = spirv.KHR.CooperativeMatrixMulAdd %w_" << kp << ", %bb_" << ts << ", %ac0_" << ts << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
            << "          spirv.Store \"Function\" " << acc_var_pfx << t << ", %ac1_" << ts << " : " << cmC << "\n";
      }
    }
  };

  // Helper: CoopMat GEMM %v_acc[0..D/16-1] += shP[16, 32] (<RowMajor>) * shKV[kv_base..](<RowMajor>).
  // Two-pass k-split (w0 then w1): only 16 temp VGPRs peak!
  auto emit_wb_acc_gemm = [&](const std::string& pfx, int kv_base) {
    for (int kh = 0; kh < 2; ++kh) {
      const std::string kp = pfx + "_k" + std::to_string(kh);
      out << "          %w_" << kp << " = spirv.KHR.CooperativeMatrixLoad "
          << (kh == 0 ? "%shP_p0" : "%shP_p8") << ", %c18, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n";
      auto step = [&](int t) {
        const std::string ts = kp + "_" + std::to_string(t);
        out << "          %bo_" << ts << " = spirv.Constant " << (kv_base + kh * 1056 + t * 8) << " : i32\n"
            << "          %bp_" << ts << " = spirv.AccessChain %shKV[%bo_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
            << "          %bb_" << ts << " = spirv.KHR.CooperativeMatrixLoad %bp_" << ts << ", %c66, <RowMajor> : " << pWgI32 << ", i32 -> " << cmB << "\n"
            << "          %ac0_" << ts << " = spirv.Load \"Function\" %v_acc" << t << " : " << cmC << "\n"
            << "          %ac1_" << ts << " = spirv.KHR.CooperativeMatrixMulAdd %w_" << kp << ", %bb_" << ts << ", %ac0_" << ts << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
            << "          spirv.Store \"Function\" %v_acc" << t << ", %ac1_" << ts << " : " << cmC << "\n";
      };
      for (int t = 0; t < 4; ++t) step(t);
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %d128, ^" << kp << "_128_on, ^" << kp << "_128_end\n"
          << "          ^" << kp << "_128_on:\n";
      for (int t = 4; t < 8; ++t) step(t);
      out << "            spirv.Branch ^" << kp << "_128_end\n"
          << "          ^" << kp << "_128_end:\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    }
  };

  auto emit_store_out_pair_ex = [&](const std::string& pfx, const char* acc_var_pfx, int i0, int i1,
                                    int d_col_v4_off, const char* dst_buf_ssa,
                                    const char* dst_row_v4_ssa, const char* scale4_ssa) {
    out << "      %om0_" << pfx << " = spirv.Load \"Function\" " << acc_var_pfx << i0 << " : " << cmC << "\n"
        << "      %om1_" << pfx << " = spirv.Load \"Function\" " << acc_var_pfx << i1 << " : " << cmC << "\n"
        << "      spirv.KHR.CooperativeMatrixStore %shS_p0, %om0_" << pfx << ", %c34, <RowMajor> : " << pWgI32 << ", " << cmC << ", i32\n"
        << "      spirv.KHR.CooperativeMatrixStore %shS_p16, %om1_" << pfx << ", %c34, <RowMajor> : " << pWgI32 << ", " << cmC << ", i32\n"
        << "      spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %my_r_ok, ^so_w_" << pfx << ", ^so_e_" << pfx << "\n"
        << "      ^so_w_" << pfx << ":\n";
    for (int g = 0; g < 2; ++g) {
      const int base = g * 8;
      const std::string gs = pfx + "_g" + std::to_string(g);
      for (int c = base; c < base + 8; ++c) {
        const std::string cs = pfx + "_c" + std::to_string(c);
        out << "        %oc_" << cs << " = spirv.Constant " << c << " : i32\n"
            << "        %oi_" << cs << " = spirv.IAdd %row_s_off, %oc_" << cs << " : i32\n"
            << "        %op_" << cs << " = spirv.AccessChain %shS[%oi_" << cs << "] : " << wgS << ", i32 -> " << pWgI32 << "\n"
            << "        %ow_" << cs << " = spirv.Load \"Workgroup\" %op_" << cs << " : i32\n"
            << "        %of_" << cs << " = spirv.Bitcast %ow_" << cs << " : i32 to f32\n";
      }
      out << "        %va_" << gs << " = spirv.CompositeConstruct %of_" << pfx << "_c" << (base + 0)
          << ", %of_" << pfx << "_c" << (base + 1) << ", %of_" << pfx << "_c" << (base + 2)
          << ", %of_" << pfx << "_c" << (base + 3) << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "        %vb_" << gs << " = spirv.CompositeConstruct %of_" << pfx << "_c" << (base + 4)
          << ", %of_" << pfx << "_c" << (base + 5) << ", %of_" << pfx << "_c" << (base + 6)
          << ", %of_" << pfx << "_c" << (base + 7) << " : (f32, f32, f32, f32) -> vector<4xf32>\n";
      if (scale4_ssa != nullptr) {
        out << "        %sa_" << gs << " = spirv.FMul %va_" << gs << ", " << scale4_ssa << " : vector<4xf32>\n"
            << "        %sb_" << gs << " = spirv.FMul %vb_" << gs << ", " << scale4_ssa << " : vector<4xf32>\n"
            << "        %ha_" << gs << " = spirv.FConvert %sa_" << gs << " : vector<4xf32> to vector<4xf16>\n"
            << "        %hb_" << gs << " = spirv.FConvert %sb_" << gs << " : vector<4xf32> to vector<4xf16>\n";
      } else {
        out << "        %ha_" << gs << " = spirv.FConvert %va_" << gs << " : vector<4xf32> to vector<4xf16>\n"
            << "        %hb_" << gs << " = spirv.FConvert %vb_" << gs << " : vector<4xf32> to vector<4xf16>\n";
      }
      out << "        %ia_" << gs << " = spirv.Bitcast %ha_" << gs << " : vector<4xf16> to vector<2xi32>\n"
          << "        %ib_" << gs << " = spirv.Bitcast %hb_" << gs << " : vector<4xf16> to vector<2xi32>\n"
          << "        %w0_" << gs << " = spirv.CompositeExtract %ia_" << gs << "[0 : i32] : vector<2xi32>\n"
          << "        %w1_" << gs << " = spirv.CompositeExtract %ia_" << gs << "[1 : i32] : vector<2xi32>\n"
          << "        %w2_" << gs << " = spirv.CompositeExtract %ib_" << gs << "[0 : i32] : vector<2xi32>\n"
          << "        %w3_" << gs << " = spirv.CompositeExtract %ib_" << gs << "[1 : i32] : vector<2xi32>\n"
          << "        %pk_" << gs << " = spirv.CompositeConstruct %w0_" << gs << ", %w1_" << gs
          << ", %w2_" << gs << ", %w3_" << gs << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "        %dv_" << gs << " = spirv.Constant " << (d_col_v4_off + g) << " : i32\n"
          << "        %gi_" << gs << " = spirv.IAdd " << dst_row_v4_ssa << ", %dv_" << gs << " : i32\n"
          << "        %gp_" << gs << " = spirv.AccessChain " << dst_buf_ssa << "[%c0, %gi_" << gs << "] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "        spirv.Store \"StorageBuffer\" %gp_" << gs << ", %pk_" << gs << " : vector<4xi32>\n";
    }
    out << "        spirv.Branch ^so_e_" << pfx << "\n"
        << "      ^so_e_" << pfx << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n"
        << "      spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  };

  // Helper: defer epilogue destination row uvec4 offset until after main tile loop (saves VGPRs).
  auto emit_epilogue_row_v4 = [&](const std::string& pfx, const char* bshd_ssa,
                                  const std::string& out_ssa) {
    out << "        %esmv_" << pfx << " = spirv.Select " << bshd_ssa << ", %hd_v, %d_vec : i1, i32\n"
        << "        %eshv_" << pfx << " = spirv.Select " << bshd_ssa << ", %d_vec, %rd_v : i1, i32\n"
        << "        %esbv_" << pfx << " = spirv.IMul %H, %rd_v : i32\n"
        << "        %e0_" << pfx << " = spirv.IMul %b_id, %esbv_" << pfx << " : i32\n"
        << "        %e1_" << pfx << " = spirv.IMul %h_id, %eshv_" << pfx << " : i32\n"
        << "        %e2_" << pfx << " = spirv.IMul %my_r_row, %esmv_" << pfx << " : i32\n"
        << "        %e01_" << pfx << " = spirv.IAdd %e0_" << pfx << ", %e1_" << pfx << " : i32\n"
        << "        %e012_" << pfx << " = spirv.IAdd %e01_" << pfx << ", %e2_" << pfx << " : i32\n"
        << "        %ehv4_" << pfx << " = spirv.ShiftLeftLogical %half_id, %c1 : i32, i32\n"
        << "        " << out_ssa << " = spirv.IAdd %e012_" << pfx << ", %ehv4_" << pfx << " : i32\n";
  };

  // Helper: cooperatively load A1[64, D] (V if v_only, else is_dq ? dO : V) -> %v_b0..(ntiles-1)
  // unconditionally inside the target branch (zero p_phi fragmentation in ACO!).
  auto emit_load_a1_to_vb = [&](const std::string& pfx, bool v_only, int ntiles) {
    out << "        spirv.Store \"Function\" %v_idx, %tid : i32\n"
        << "        spirv.mlir.loop {\n"
        << "          spirv.Branch ^" << pfx << "_hdr\n"
        << "        ^" << pfx << "_hdr:\n"
        << "          %i_" << pfx << " = spirv.Load \"Function\" %v_idx : i32\n"
        << "          %lt_" << pfx << " = spirv.ULessThan %i_" << pfx << ", %tot_r_v : i32\n"
        << "          spirv.BranchConditional %lt_" << pfx << ", ^" << pfx << "_body, ^" << pfx << "_exit\n"
        << "        ^" << pfx << "_body:\n"
        << "          %r_" << pfx << " = spirv.ShiftRightLogical %i_" << pfx << ", %d_shift : i32, i32\n"
        << "          %dv_" << pfx << " = spirv.BitwiseAnd %i_" << pfx << ", %d_mask : i32\n"
        << "          %gr_" << pfx << " = spirv.IAdd %wg_r_base, %r_" << pfx << " : i32\n"
        << "          %in_" << pfx << " = spirv.ULessThan %gr_" << pfx << ", %R_dim : i32\n"
        << "          spirv.Store \"Function\" %v_tmpv4, %z_v4 : vector<4xi32>\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %in_" << pfx << ", ^" << pfx << "_ld_ok, ^" << pfx << "_ld_end\n"
        << "          ^" << pfx << "_ld_ok:\n";
    if (v_only) {
      out << "            %v0_" << pfx << " = spirv.IMul %gr_" << pfx << ", %v_sm_v : i32\n"
          << "            %v1_" << pfx << " = spirv.IAdd %v_bh_v, %v0_" << pfx << " : i32\n"
          << "            %vo_" << pfx << " = spirv.IAdd %v1_" << pfx << ", %dv_" << pfx << " : i32\n"
          << "            %vp_" << pfx << " = spirv.AccessChain %b3_v4[%c0, %vo_" << pfx << "] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            %vv_" << pfx << " = spirv.Load \"StorageBuffer\" %vp_" << pfx << " : vector<4xi32>\n"
          << "            spirv.Store \"Function\" %v_tmpv4, %vv_" << pfx << " : vector<4xi32>\n";
    } else {
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %is_dq, ^" << pfx << "_go, ^" << pfx << "_v\n"
          << "            ^" << pfx << "_go:\n"
          << "              %g0_" << pfx << " = spirv.IMul %gr_" << pfx << ", %go_sm_v : i32\n"
          << "              %g1_" << pfx << " = spirv.IAdd %go_bh_v, %g0_" << pfx << " : i32\n"
          << "              %go_" << pfx << " = spirv.IAdd %g1_" << pfx << ", %dv_" << pfx << " : i32\n"
          << "              %gp_" << pfx << " = spirv.AccessChain %b4_v4[%c0, %go_" << pfx << "] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "              %gv_" << pfx << " = spirv.Load \"StorageBuffer\" %gp_" << pfx << " : vector<4xi32>\n"
          << "              spirv.Store \"Function\" %v_tmpv4, %gv_" << pfx << " : vector<4xi32>\n"
          << "              spirv.Branch ^" << pfx << "_sel_d\n"
          << "            ^" << pfx << "_v:\n"
          << "              %v0_" << pfx << " = spirv.IMul %gr_" << pfx << ", %v_sm_v : i32\n"
          << "              %v1_" << pfx << " = spirv.IAdd %v_bh_v, %v0_" << pfx << " : i32\n"
          << "              %vo_" << pfx << " = spirv.IAdd %v1_" << pfx << ", %dv_" << pfx << " : i32\n"
          << "              %vp_" << pfx << " = spirv.AccessChain %b3_v4[%c0, %vo_" << pfx << "] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "              %vv_" << pfx << " = spirv.Load \"StorageBuffer\" %vp_" << pfx << " : vector<4xi32>\n"
          << "              spirv.Store \"Function\" %v_tmpv4, %vv_" << pfx << " : vector<4xi32>\n"
          << "              spirv.Branch ^" << pfx << "_sel_d\n"
          << "            ^" << pfx << "_sel_d:\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    }
    out << "            spirv.Branch ^" << pfx << "_ld_end\n"
        << "          ^" << pfx << "_ld_end:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %lv_" << pfx << " = spirv.Load \"Function\" %v_tmpv4 : vector<4xi32>\n"
        << "          %sr_" << pfx << " = spirv.IMul %r_" << pfx << ", %c66 : i32\n"
        << "          %sc_" << pfx << " = spirv.ShiftLeftLogical %dv_" << pfx << ", %c2 : i32, i32\n"
        << "          %so_" << pfx << " = spirv.IAdd %sr_" << pfx << ", %sc_" << pfx << " : i32\n";
    emit_store_v4_shkv(pfx + "_s", "%lv_" + pfx, "%so_" + pfx);
    out << "          spirv.Branch ^" << pfx << "_cont\n"
        << "        ^" << pfx << "_cont:\n"
        << "          %inext_" << pfx << " = spirv.IAdd %i_" << pfx << ", %c128 : i32\n"
        << "          spirv.Store \"Function\" %v_idx, %inext_" << pfx << " : i32\n"
        << "          spirv.Branch ^" << pfx << "_hdr\n"
        << "        ^" << pfx << "_exit:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    for (int t = 0; t < ntiles; ++t) {
      const std::string ts = pfx + "_" + std::to_string(t);
      out << "        %c_" << ts << " = spirv.Constant " << (t * 8) << " : i32\n"
          << "        %o_" << ts << " = spirv.IAdd %q_sh_row, %c_" << ts << " : i32\n"
          << "        %p_" << ts << " = spirv.AccessChain %shKV[%o_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
          << "        %m_" << ts << " = spirv.KHR.CooperativeMatrixLoad %p_" << ts << ", %c66, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n"
          << "        spirv.Store \"Function\" %v_b" << t << ", %m_" << ts << " : " << cmA << "\n";
    }
    out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  };

  // Helper: compute causal N-limit (mode 0) for query row r_ssa.
  auto emit_n_eff = [&](const std::string& pfx, const std::string& r_ssa) {
    out << "      %tl_" << pfx << " = spirv.IAdd " << r_ssa << ", %c1 : i32\n"
        << "      %brs_" << pfx << " = spirv.IAdd %tl_" << pfx << ", %n_minus_m : i32\n"
        << "      %brn_" << pfx << " = spirv.SLessThan %brs_" << pfx << ", %c0 : i32\n"
        << "      %brl_" << pfx << " = spirv.Select %brn_" << pfx << ", %c0, %brs_" << pfx << " : i1, i32\n"
        << "      %cl0_" << pfx << " = spirv.Select %is_br, %brl_" << pfx << ", %N : i1, i32\n"
        << "      %cl1_" << pfx << " = spirv.Select %is_tl, %tl_" << pfx << ", %cl0_" << pfx << " : i1, i32\n"
        << "      %clg_" << pfx << " = spirv.UGreaterThan %cl1_" << pfx << ", %N : i32\n"
        << "      %" << pfx << " = spirv.Select %clg_" << pfx << ", %N, %cl1_" << pfx << " : i1, i32\n";
  };

  // Helper: compute causal M-start (modes 1/2) for key/value row r_ssa.
  auto emit_m_start = [&](const std::string& pfx, const std::string& r_ssa) {
    out << "      %brs_" << pfx << " = spirv.ISub " << r_ssa << ", %n_minus_m : i32\n"
        << "      %brn_" << pfx << " = spirv.SLessThan %brs_" << pfx << ", %c0 : i32\n"
        << "      %brl_" << pfx << " = spirv.Select %brn_" << pfx << ", %c0, %brs_" << pfx << " : i1, i32\n"
        << "      %ms0_" << pfx << " = spirv.Select %is_br, %brl_" << pfx << ", %c0 : i1, i32\n"
        << "      %ms1_" << pfx << " = spirv.Select %is_tl, " << r_ssa << ", %ms0_" << pfx << " : i1, i32\n"
        << "      %msg_" << pfx << " = spirv.UGreaterThan %ms1_" << pfx << ", %M : i32\n"
        << "      %" << pfx << " = spirv.Select %msg_" << pfx << ", %M, %ms1_" << pfx << " : i1, i32\n";
  };

  out << "    %wg_ok = spirv.ULessThan %wid, %total_wgs : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %wg_ok, ^active_wg, ^done_wg\n"
      << "    ^active_wg:\n"
      << "      %mt_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %mt = spirv.BitwiseAnd %mt_sh, %c3 : i32\n"
      << "      %is_tl = spirv.IEqual %mt, %c1 : i32\n"
      << "      %is_br = spirv.IEqual %mt, %c2 : i32\n"
      << "      %has_causal = spirv.INotEqual %mt, %c0 : i32\n"
      << "      %md_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %mode = spirv.BitwiseAnd %md_sh, %c3 : i32\n"
      << "      %is_dq = spirv.IEqual %mode, %c0 : i32\n"
      << "      %is_dv = spirv.IEqual %mode, %c2 : i32\n"
      << "      %is_dkv = spirv.IEqual %mode, %c3 : i32\n"
      << "      %qb_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %qb_b = spirv.BitwiseAnd %qb_sh, %c1 : i32\n"
      << "      %q_bshd = spirv.INotEqual %qb_b, %c0 : i32\n"
      << "      %kb_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %kb_b = spirv.BitwiseAnd %kb_sh, %c1 : i32\n"
      << "      %k_bshd = spirv.INotEqual %kb_b, %c0 : i32\n"
      << "      %vb_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "      %vb_b = spirv.BitwiseAnd %vb_sh, %c1 : i32\n"
      << "      %v_bshd = spirv.INotEqual %vb_b, %c0 : i32\n"
      << "      %gb_sh = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "      %gb_b = spirv.BitwiseAnd %gb_sh, %c1 : i32\n"
      << "      %go_bshd = spirv.INotEqual %gb_b, %c0 : i32\n"
      << "      %db_sh = spirv.ShiftRightLogical %flags, %c11 : i32, i32\n"
      << "      %db_b = spirv.BitwiseAnd %db_sh, %c1 : i32\n"
      << "      %dst_bshd = spirv.INotEqual %db_b, %c0 : i32\n"
      << "      %gvb_sh = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "      %gvb_b = spirv.BitwiseAnd %gvb_sh, %c1 : i32\n"
      << "      %gv_bshd = spirv.INotEqual %gvb_b, %c0 : i32\n"
      << "      %H = spirv.BitwiseAnd %pack_hm, %c_ffff : i32\n"
      << "      %M = spirv.ShiftRightLogical %pack_hm, %c16 : i32, i32\n"
      << "      %N = spirv.BitwiseAnd %pack_nk, %c_ffff : i32\n"
      << "      %K = spirv.ShiftRightLogical %pack_nk, %c16 : i32, i32\n"
      << "      %lse_sh = spirv.ShiftRightLogical %pack_kv_lse, %c16 : i32, i32\n"
      << "      %scale = spirv.Bitcast %scale_bits : i32 to f32\n"
      << "      %scale_log2 = spirv.FMul %scale, %log2e : f32\n"
      << "      %d128 = spirv.IEqual %K, %c128 : i32\n"
      << "      %d_vec = spirv.ShiftRightLogical %K, %c3 : i32, i32\n"
      << "      %d_shift = spirv.Select %d128, %c4, %c3 : i1, i32\n"
      << "      %d_mask = spirv.ISub %d_vec, %c1 : i32\n"
      << "      %R_dim = spirv.Select %is_dq, %M, %N : i1, i32\n"
      << "      %rp63 = spirv.IAdd %R_dim, %c63 : i32\n"
      << "      %r_tiles = spirv.ShiftRightLogical %rp63, %c6 : i32, i32\n"
      << "      %rt_raw = spirv.UMod %wid, %r_tiles : i32\n"
      << "      %bh_id = spirv.UDiv %wid, %r_tiles : i32\n"
      << "      %h_id = spirv.UMod %bh_id, %H : i32\n"
      << "      %b_id = spirv.UDiv %bh_id, %H : i32\n"
      << "      %rt_m1 = spirv.ISub %r_tiles, %c1 : i32\n"
      << "      %rt_rev = spirv.ISub %rt_m1, %rt_raw : i32\n"
      << "      %rev_sched = spirv.LogicalAnd %is_dq, %has_causal : i1\n"
      << "      %r_tile = spirv.Select %rev_sched, %rt_rev, %rt_raw : i1, i32\n"
      << "      %wg_r_base = spirv.ShiftLeftLogical %r_tile, %c6 : i32, i32\n"
      << "      %sg_r_off = spirv.ShiftLeftLogical %sg_id, %c4 : i32, i32\n"
      << "      %r_row_base = spirv.IAdd %wg_r_base, %sg_r_off : i32\n"
      << "      %my_r_row = spirv.IAdd %r_row_base, %row_local : i32\n"
      << "      %my_r_ok = spirv.ULessThan %my_r_row, %R_dim : i32\n"
      << "      %sg_r_valid = spirv.ULessThan %r_row_base, %R_dim : i32\n"
      // Vectorized (16-byte uvec4) strides for Q, K, V, dO, and dst.
      << "      %hd_v = spirv.IMul %H, %d_vec : i32\n"
      << "      %md_v = spirv.IMul %M, %d_vec : i32\n"
      << "      %nd_v = spirv.IMul %N, %d_vec : i32\n"
      << "      %rd_v = spirv.IMul %R_dim, %d_vec : i32\n"
      << "      %q_sm_v = spirv.Select %q_bshd, %hd_v, %d_vec : i1, i32\n"
      << "      %q_sh_v = spirv.Select %q_bshd, %d_vec, %md_v : i1, i32\n"
      << "      %q_sb_v = spirv.IMul %H, %md_v : i32\n"
      << "      %k_sm_v = spirv.Select %k_bshd, %hd_v, %d_vec : i1, i32\n"
      << "      %k_sh_v = spirv.Select %k_bshd, %d_vec, %nd_v : i1, i32\n"
      << "      %k_sb_v = spirv.IMul %H, %nd_v : i32\n"
      << "      %v_sm_v = spirv.Select %v_bshd, %hd_v, %d_vec : i1, i32\n"
      << "      %v_sh_v = spirv.Select %v_bshd, %d_vec, %nd_v : i1, i32\n"
      << "      %v_sb_v = spirv.IMul %H, %nd_v : i32\n"
      << "      %go_sm_v = spirv.Select %go_bshd, %hd_v, %d_vec : i1, i32\n"
      << "      %go_sh_v = spirv.Select %go_bshd, %d_vec, %md_v : i1, i32\n"
      << "      %go_sb_v = spirv.IMul %H, %md_v : i32\n"
      << "      %qb0 = spirv.IMul %b_id, %q_sb_v : i32\n"
      << "      %qb1 = spirv.IMul %h_id, %q_sh_v : i32\n"
      << "      %q_bh_v = spirv.IAdd %qb0, %qb1 : i32\n"
      << "      %kb0 = spirv.IMul %b_id, %k_sb_v : i32\n"
      << "      %kb1 = spirv.IMul %h_id, %k_sh_v : i32\n"
      << "      %k_bh_v = spirv.IAdd %kb0, %kb1 : i32\n"
      << "      %vb0 = spirv.IMul %b_id, %v_sb_v : i32\n"
      << "      %vb1 = spirv.IMul %h_id, %v_sh_v : i32\n"
      << "      %v_bh_v = spirv.IAdd %vb0, %vb1 : i32\n"
      << "      %gob0 = spirv.IMul %b_id, %go_sb_v : i32\n"
      << "      %gob1 = spirv.IMul %h_id, %go_sh_v : i32\n"
      << "      %go_bh_v = spirv.IAdd %gob0, %gob1 : i32\n"
      << "      %v_sm_f16 = spirv.ShiftLeftLogical %v_sm_v, %c3 : i32, i32\n"
      << "      %v_r_v = spirv.IMul %r_row_base, %v_sm_v : i32\n"
      << "      %v_sg_v = spirv.IAdd %v_bh_v, %v_r_v : i32\n"
      << "      %v_sg_f16 = spirv.ShiftLeftLogical %v_sg_v, %c3 : i32, i32\n"
      << "      %r_row_p16 = spirv.IAdd %r_row_base, %c16 : i32\n"
      << "      %v_rows_ok = spirv.ULessThanEqual %r_row_p16, %N : i32\n"
      << "      %lse_bh = spirv.IMul %bh_id, %lse_sh : i32\n"
      << "      %del_bh = spirv.IMul %bh_id, %del_sh : i32\n"
      << "      %q_sh_row = spirv.IMul %sg_id, %c1056 : i32\n"
      << "      %tot_r_v = spirv.ShiftLeftLogical %d_vec, %c6 : i32, i32\n"
      << "      %tot_c_v = spirv.ShiftLeftLogical %d_vec, %c5 : i32, i32\n"
      // Prologue 1: cooperatively load A0[64, D] (Q in mode 0, K in modes 1/2) -> %v_a0..7.
      << "      spirv.Store \"Function\" %v_idx, %tid : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^a0_hdr\n"
      << "      ^a0_hdr:\n"
      << "        %a0i = spirv.Load \"Function\" %v_idx : i32\n"
      << "        %a0_lt = spirv.ULessThan %a0i, %tot_r_v : i32\n"
      << "        spirv.BranchConditional %a0_lt, ^a0_body, ^a0_exit\n"
      << "      ^a0_body:\n"
      << "        %a0r = spirv.ShiftRightLogical %a0i, %d_shift : i32, i32\n"
      << "        %a0dv = spirv.BitwiseAnd %a0i, %d_mask : i32\n"
      << "        %a0gr = spirv.IAdd %wg_r_base, %a0r : i32\n"
      << "        %a0_in = spirv.ULessThan %a0gr, %R_dim : i32\n"
      << "        spirv.Store \"Function\" %v_tmpv4, %z_v4 : vector<4xi32>\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %a0_in, ^a0ld_ok, ^a0ld_end\n"
      << "        ^a0ld_ok:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_dq, ^a0_q, ^a0_k\n"
      << "          ^a0_q:\n"
      << "            %a0qo0 = spirv.IMul %a0gr, %q_sm_v : i32\n"
      << "            %a0qo1 = spirv.IAdd %q_bh_v, %a0qo0 : i32\n"
      << "            %a0qo = spirv.IAdd %a0qo1, %a0dv : i32\n"
      << "            %a0qp = spirv.AccessChain %b1_v4[%c0, %a0qo] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %a0qv = spirv.Load \"StorageBuffer\" %a0qp : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_tmpv4, %a0qv : vector<4xi32>\n"
      << "            spirv.Branch ^a0_sel_d\n"
      << "          ^a0_k:\n"
      << "            %a0ko0 = spirv.IMul %a0gr, %k_sm_v : i32\n"
      << "            %a0ko1 = spirv.IAdd %k_bh_v, %a0ko0 : i32\n"
      << "            %a0ko = spirv.IAdd %a0ko1, %a0dv : i32\n"
      << "            %a0kp = spirv.AccessChain %b2_v4[%c0, %a0ko] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %a0kv = spirv.Load \"StorageBuffer\" %a0kp : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_tmpv4, %a0kv : vector<4xi32>\n"
      << "            spirv.Branch ^a0_sel_d\n"
      << "          ^a0_sel_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^a0ld_end\n"
      << "        ^a0ld_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %a0lv = spirv.Load \"Function\" %v_tmpv4 : vector<4xi32>\n"
      << "        %a0sr = spirv.IMul %a0r, %c66 : i32\n"
      << "        %a0sc = spirv.ShiftLeftLogical %a0dv, %c2 : i32, i32\n"
      << "        %a0so = spirv.IAdd %a0sr, %a0sc : i32\n";
  emit_store_v4_shkv("a0l", "%a0lv", "%a0so");
  out << "        spirv.Branch ^a0_cont\n"
      << "      ^a0_cont:\n"
      << "        %a0i_n = spirv.IAdd %a0i, %c128 : i32\n"
      << "        spirv.Store \"Function\" %v_idx, %a0i_n : i32\n"
      << "        spirv.Branch ^a0_hdr\n"
      << "      ^a0_exit:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int t = 0; t < 8; ++t) {
    const std::string ts = std::to_string(t);
    out << "      %a0c_" << ts << " = spirv.Constant " << (t * 8) << " : i32\n"
        << "      %a0o_" << ts << " = spirv.IAdd %q_sh_row, %a0c_" << ts << " : i32\n"
        << "      %a0p_" << ts << " = spirv.AccessChain %shKV[%a0o_" << ts << "] : " << wgKV << ", i32 -> " << pWgI32 << "\n"
        << "      %a0m_" << ts << " = spirv.KHR.CooperativeMatrixLoad %a0p_" << ts << ", %c66, <RowMajor> : " << pWgI32 << ", i32 -> " << cmA << "\n"
        << "      spirv.Store \"Function\" %v_a" << ts << ", %a0m_" << ts << " : " << cmA << "\n";
  }
  out << "      spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";

  // Exact unified causal bounds: [loop_start, loop_end), [sg_c_min, sg_c_max), [row_c_min, row_c_max).
  out << "      %n_minus_m = spirv.ISub %N, %M : i32\n"
      << "      %m_m1 = spirv.ISub %M, %c1 : i32\n"
      << "      %wg_r_end = spirv.IAdd %wg_r_base, %c63 : i32\n"
      << "      %wg_r_gt = spirv.UGreaterThan %wg_r_end, %m_m1 : i32\n"
      << "      %wg_max_q = spirv.Select %wg_r_gt, %m_m1, %wg_r_end : i1, i32\n"
      << "      %sg_r_end = spirv.IAdd %r_row_base, %c15 : i32\n"
      << "      %sg_r_gt = spirv.UGreaterThan %sg_r_end, %m_m1 : i32\n"
      << "      %sg_max_q = spirv.Select %sg_r_gt, %m_m1, %sg_r_end : i1, i32\n";
  emit_n_eff("wg_n_eff", "%wg_max_q");
  emit_n_eff("sg_n_eff", "%sg_max_q");
  emit_n_eff("row_n_eff", "%my_r_row");
  emit_m_start("wg_m_min", "%wg_r_base");
  emit_m_start("sg_m_min", "%r_row_base");
  emit_m_start("row_m_min", "%my_r_row");

  out << "      %loop_start = spirv.Select %is_dq, %c0, %wg_m_min : i1, i32\n"
      << "      %loop_end = spirv.Select %is_dq, %wg_n_eff, %M : i1, i32\n"
      << "      %sg_c_min = spirv.Select %is_dq, %c0, %sg_m_min : i1, i32\n"
      << "      %sg_c_max = spirv.Select %is_dq, %sg_n_eff, %M : i1, i32\n"
      << "      %row_c_min = spirv.Select %is_dq, %c0, %row_m_min : i1, i32\n"
      << "      %row_c_max = spirv.Select %is_dq, %row_n_eff, %M : i1, i32\n"
      << "      %sg_s_base = spirv.IMul %sg_id, %c544 : i32\n"
      << "      %sg_s_16 = spirv.IAdd %sg_s_base, %c16 : i32\n"
      << "      %shS_p0 = spirv.AccessChain %shS[%sg_s_base] : " << wgS << ", i32 -> " << pWgI32 << "\n"
      << "      %shS_p16 = spirv.AccessChain %shS[%sg_s_16] : " << wgS << ", i32 -> " << pWgI32 << "\n"
      << "      %rl_34 = spirv.IMul %row_local, %c34 : i32\n"
      << "      %rs_o0 = spirv.IAdd %sg_s_base, %rl_34 : i32\n"
      << "      %row_s_off = spirv.IAdd %rs_o0, %c_base : i32\n"
      << "      %sg_p_base = spirv.IMul %sg_id, %c288 : i32\n"
      << "      %sg_p_8 = spirv.IAdd %sg_p_base, %c8 : i32\n"
      << "      %shP_p0 = spirv.AccessChain %shP[%sg_p_base] : " << wgP << ", i32 -> " << pWgI32 << "\n"
      << "      %shP_p8 = spirv.AccessChain %shP[%sg_p_8] : " << wgP << ", i32 -> " << pWgI32 << "\n"
      << "      %rl_18 = spirv.IMul %row_local, %c18 : i32\n"
      << "      %hf_8 = spirv.ShiftLeftLogical %half_id, %c3 : i32, i32\n"
      << "      %rp_o0 = spirv.IAdd %sg_p_base, %rl_18 : i32\n"
      << "      %row_p_off = spirv.IAdd %rp_o0, %hf_8 : i32\n"
      << "      %not_dq = spirv.INotEqual %mode, %c0 : i32\n"
      << "      %tid_lt32 = spirv.ULessThan %tid, %c32 : i32\n"
      << "      %load_tile_ld = spirv.LogicalAnd %not_dq, %tid_lt32 : i1\n";

  // Specialized zero-spill fused mode=3 (dK+dV) emitter:
  //   D=64:  K(%v_a0..3), V(%v_b0..3), dK(%v_acc0..3), dV(%v_accv0..3) = 128 resident VGPRs.
  //   D=128: K(%v_a0..7), dK(%v_acc0..7), dV(%v_accv0..7) = 192 resident VGPRs (%v_b is dead,
  //          V streamed L0-cached via @arg3_f16, P^T unpacked directly from @shP -> 0 VGPR spills!).
  auto emit_mode3_dkv = [&](const std::string& mp, bool is_d128) {
    const int ntiles = is_d128 ? 8 : 4;
    for (int t = 0; t < ntiles; ++t) {
      out << "        spirv.Store \"Function\" %v_acc" << t << ", %z_cm : " << cmC << "\n"
          << "        spirv.Store \"Function\" %v_accv" << t << ", %z_cm : " << cmC << "\n";
    }
    out << "        spirv.Store \"Function\" %v_t, %loop_start : i32\n"
        << "        spirv.mlir.loop {\n"
        << "          spirv.Branch ^" << mp << "_thdr\n"
        << "        ^" << mp << "_thdr:\n"
        << "          %ts_" << mp << " = spirv.Load \"Function\" %v_t : i32\n"
        << "          %tlt_" << mp << " = spirv.ULessThan %ts_" << mp << ", %loop_end : i32\n"
        << "          spirv.BranchConditional %tlt_" << mp << ", ^" << mp << "_tbody, ^" << mp << "_texit\n"
        << "        ^" << mp << "_tbody:\n"
        << "          %trem_" << mp << " = spirv.ISub %loop_end, %ts_" << mp << " : i32\n"
        << "          %rlt_" << mp << " = spirv.ULessThan %trem_" << mp << ", %c32 : i32\n"
        << "          %tlen_" << mp << " = spirv.Select %rlt_" << mp << ", %trem_" << mp << ", %c32 : i1, i32\n"
        // Load Q[32, D] -> shKV[0..] and dO[32, D] -> shKV[2112..].
        << "          spirv.Store \"Function\" %v_idx, %tid : i32\n"
        << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^" << mp << "_bhdr\n"
        << "          ^" << mp << "_bhdr:\n"
        << "            %bi_" << mp << " = spirv.Load \"Function\" %v_idx : i32\n"
        << "            %blt_" << mp << " = spirv.ULessThan %bi_" << mp << ", %tot_c_v : i32\n"
        << "            spirv.BranchConditional %blt_" << mp << ", ^" << mp << "_bbody, ^" << mp << "_bexit\n"
        << "          ^" << mp << "_bbody:\n"
        << "            %bj_" << mp << " = spirv.ShiftRightLogical %bi_" << mp << ", %d_shift : i32, i32\n"
        << "            %bdv_" << mp << " = spirv.BitwiseAnd %bi_" << mp << ", %d_mask : i32\n"
        << "            %bin_" << mp << " = spirv.ULessThan %bj_" << mp << ", %tlen_" << mp << " : i32\n"
        << "            spirv.Store \"Function\" %v_tmpv4, %z_v4 : vector<4xi32>\n"
        << "            spirv.Store \"Function\" %v_tmpv4b, %z_v4 : vector<4xi32>\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %bin_" << mp << ", ^" << mp << "_bld, ^" << mp << "_bend\n"
        << "            ^" << mp << "_bld:\n"
        << "              %gp_" << mp << " = spirv.IAdd %ts_" << mp << ", %bj_" << mp << " : i32\n"
        << "              %q0_" << mp << " = spirv.IMul %gp_" << mp << ", %q_sm_v : i32\n"
        << "              %q1_" << mp << " = spirv.IAdd %q_bh_v, %q0_" << mp << " : i32\n"
        << "              %qo_" << mp << " = spirv.IAdd %q1_" << mp << ", %bdv_" << mp << " : i32\n"
        << "              %qp_" << mp << " = spirv.AccessChain %b1_v4[%c0, %qo_" << mp << "] : " << sbV4
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              %qv_" << mp << " = spirv.Load \"StorageBuffer\" %qp_" << mp << " : vector<4xi32>\n"
        << "              spirv.Store \"Function\" %v_tmpv4, %qv_" << mp << " : vector<4xi32>\n"
        << "              %g0_" << mp << " = spirv.IMul %gp_" << mp << ", %go_sm_v : i32\n"
        << "              %g1_" << mp << " = spirv.IAdd %go_bh_v, %g0_" << mp << " : i32\n"
        << "              %go_" << mp << " = spirv.IAdd %g1_" << mp << ", %bdv_" << mp << " : i32\n"
        << "              %gop_" << mp << " = spirv.AccessChain %b4_v4[%c0, %go_" << mp << "] : " << sbV4
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              %gv_" << mp << " = spirv.Load \"StorageBuffer\" %gop_" << mp << " : vector<4xi32>\n"
        << "              spirv.Store \"Function\" %v_tmpv4b, %gv_" << mp << " : vector<4xi32>\n"
        << "              spirv.Branch ^" << mp << "_bend\n"
        << "            ^" << mp << "_bend:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %b0v_" << mp << " = spirv.Load \"Function\" %v_tmpv4 : vector<4xi32>\n"
        << "            %b1v_" << mp << " = spirv.Load \"Function\" %v_tmpv4b : vector<4xi32>\n"
        << "            %bsr_" << mp << " = spirv.IMul %bj_" << mp << ", %c66 : i32\n"
        << "            %bsc_" << mp << " = spirv.ShiftLeftLogical %bdv_" << mp << ", %c2 : i32, i32\n"
        << "            %b0s_" << mp << " = spirv.IAdd %bsr_" << mp << ", %bsc_" << mp << " : i32\n"
        << "            %b1s_" << mp << " = spirv.IAdd %b0s_" << mp << ", %c2112 : i32\n";
    emit_store_v4_shkv(mp + "_b0", "%b0v_" + mp, "%b0s_" + mp);
    emit_store_v4_shkv(mp + "_b1", "%b1v_" + mp, "%b1s_" + mp);
    out << "            spirv.Branch ^" << mp << "_bcont\n"
        << "          ^" << mp << "_bcont:\n"
        << "            %binx_" << mp << " = spirv.IAdd %bi_" << mp << ", %c128 : i32\n"
        << "            spirv.Store \"Function\" %v_idx, %binx_" << mp << " : i32\n"
        << "            spirv.Branch ^" << mp << "_bhdr\n"
        << "          ^" << mp << "_bexit:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        // Load LSE[0..31] & delta[0..31] for current Q tile.
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %tid_lt32, ^" << mp << "_ld_on, ^" << mp << "_ld_end\n"
        << "          ^" << mp << "_ld_on:\n"
        << "            %lin_" << mp << " = spirv.ULessThan %tid, %tlen_" << mp << " : i32\n"
        << "            spirv.Store \"Function\" %v_lse_t, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_del_t, %z_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lin_" << mp << ", ^" << mp << "_ldl, ^" << mp << "_lde\n"
        << "            ^" << mp << "_ldl:\n"
        << "              %lm_" << mp << " = spirv.IAdd %ts_" << mp << ", %tid : i32\n"
        << "              %lle_" << mp << " = spirv.IAdd %lse_bh, %lm_" << mp << " : i32\n"
        << "              %llp_" << mp << " = spirv.AccessChain %b5_f32[%c0, %lle_" << mp << "] : " << sbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %llv_" << mp << " = spirv.Load \"StorageBuffer\" %llp_" << mp << " : f32\n"
        << "              spirv.Store \"Function\" %v_lse_t, %llv_" << mp << " : f32\n"
        << "              %lde_" << mp << " = spirv.IAdd %del_bh, %lm_" << mp << " : i32\n"
        << "              %ldp_" << mp << " = spirv.AccessChain %b6_f32[%c0, %lde_" << mp << "] : " << sbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %ldv_" << mp << " = spirv.Load \"StorageBuffer\" %ldp_" << mp << " : f32\n"
        << "              spirv.Store \"Function\" %v_del_t, %ldv_" << mp << " : f32\n"
        << "              spirv.Branch ^" << mp << "_lde\n"
        << "            ^" << mp << "_lde:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %tl_" << mp << " = spirv.Load \"Function\" %v_lse_t : f32\n"
        << "            %tnl_" << mp << " = spirv.FMul %tl_" << mp << ", %neg_log2e : f32\n"
        << "            %td_" << mp << " = spirv.Load \"Function\" %v_del_t : f32\n"
        << "            %slp_" << mp << " = spirv.AccessChain %shLse[%tid] : " << wg32F << ", i32 -> " << pWgF32 << "\n"
        << "            %sdp_" << mp << " = spirv.AccessChain %shDel[%tid] : " << wg32F << ", i32 -> " << pWgF32 << "\n"
        << "            spirv.Store \"Workgroup\" %slp_" << mp << ", %tnl_" << mp << " : f32\n"
        << "            spirv.Store \"Workgroup\" %sdp_" << mp << ", %td_" << mp << " : f32\n"
        << "            spirv.Branch ^" << mp << "_ld_end\n"
        << "          ^" << mp << "_ld_end:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "          %te_" << mp << " = spirv.IAdd %ts_" << mp << ", %c32 : i32\n"
        << "          %ck0_" << mp << " = spirv.ULessThan %ts_" << mp << ", %sg_c_max : i32\n"
        << "          %ck1_" << mp << " = spirv.UGreaterThan %te_" << mp << ", %sg_c_min : i32\n"
        << "          %cko_" << mp << " = spirv.LogicalAnd %ck0_" << mp << ", %ck1_" << mp << " : i1\n"
        << "          %swk_" << mp << " = spirv.LogicalAnd %sg_r_valid, %cko_" << mp << " : i1\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %swk_" << mp << ", ^" << mp << "_sgdo, ^" << mp << "_sgend\n"
        << "          ^" << mp << "_sgdo:\n";
    // GEMM 1: S^T = K @ Q^T -> @shS.
    emit_ab_t_gemm_fixed(mp + "_g1", "%v_a", 0, ntiles);
    out << "            spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    // Compute P^T and pack directly into @shP (0 %v_sc live VGPRs!).
    for (int w = 0; w < 8; ++w) {
      const std::string ws = mp + "_p_w" + std::to_string(w);
      for (int sub = 0; sub < 2; ++sub) {
        const int c = 2 * w + sub;
        const std::string cs = mp + "_p_" + std::to_string(c);
        out << "            %cc_" << cs << " = spirv.Constant " << c << " : i32\n"
            << "            %col_" << cs << " = spirv.IAdd %c_base, %cc_" << cs << " : i32\n"
            << "            %pos_" << cs << " = spirv.IAdd %ts_" << mp << ", %col_" << cs << " : i32\n"
            << "            %ge_" << cs << " = spirv.UGreaterThanEqual %pos_" << cs << ", %row_c_min : i32\n"
            << "            %lt_" << cs << " = spirv.ULessThan %pos_" << cs << ", %row_c_max : i32\n"
            << "            %i0_" << cs << " = spirv.LogicalAnd %ge_" << cs << ", %lt_" << cs << " : i1\n"
            << "            %in_" << cs << " = spirv.LogicalAnd %i0_" << cs << ", %my_r_ok : i1\n"
            << "            %si_" << cs << " = spirv.IAdd %row_s_off, %cc_" << cs << " : i32\n"
            << "            %sp_" << cs << " = spirv.AccessChain %shS[%si_" << cs << "] : " << wgS << ", i32 -> " << pWgI32 << "\n"
            << "            %sw_" << cs << " = spirv.Load \"Workgroup\" %sp_" << cs << " : i32\n"
            << "            %sf_" << cs << " = spirv.Bitcast %sw_" << cs << " : i32 to f32\n"
            << "            %lp_" << cs << " = spirv.AccessChain %shLse[%col_" << cs << "] : " << wg32F << ", i32 -> " << pWgF32 << "\n"
            << "            %ls_" << cs << " = spirv.Load \"Workgroup\" %lp_" << cs << " : f32\n"
            << "            %e0_" << cs << " = spirv.GL.Fma %sf_" << cs << ", %scale_log2, %ls_" << cs << " : f32\n"
            << "            %ex_" << cs << " = spirv.Select %in_" << cs << ", %e0_" << cs << ", %neg_safe : i1, f32\n"
            << "            %pr_" << cs << " = spirv.GL.Exp2 %ex_" << cs << " : f32\n"
            << "            %pf_" << cs << " = spirv.Select %in_" << cs << ", %pr_" << cs << ", %z_f : i1, f32\n"
            << "            %ph_" << cs << " = spirv.FConvert %pf_" << cs << " : f32 to f16\n";
      }
      const std::string c0s = mp + "_p_" + std::to_string(2 * w);
      const std::string c1s = mp + "_p_" + std::to_string(2 * w + 1);
      out << "            %pv2_" << ws << " = spirv.CompositeConstruct %ph_" << c0s << ", %ph_" << c1s << " : (f16, f16) -> vector<2xf16>\n"
          << "            %pi_" << ws << " = spirv.Bitcast %pv2_" << ws << " : vector<2xf16> to i32\n"
          << "            %pwc_" << ws << " = spirv.Constant " << w << " : i32\n"
          << "            %pwi_" << ws << " = spirv.IAdd %row_p_off, %pwc_" << ws << " : i32\n"
          << "            %pwp_" << ws << " = spirv.AccessChain %shP[%pwi_" << ws << "] : " << wgP << ", i32 -> " << pWgI32 << "\n"
          << "            spirv.Store \"Workgroup\" %pwp_" << ws << ", %pi_" << ws << " : i32\n";
    }
    out << "            spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    // GEMM 2: dV += P^T @ dO (%v_accv, reading @shP and shKV[2112..]).
    emit_wb_acc_gemm_fixed(mp + "_dv", "%v_accv", 2112, ntiles);
    out << "            spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    // GEMM 3: dP^T = V @ dO^T -> @shS.
    if (is_d128) {
      emit_ab_t_gemm_direct_v128(mp + "_g3", 2112);
    } else {
      emit_ab_t_gemm_fixed(mp + "_g3", "%v_b", 2112, 4);
    }
    out << "            spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    // Elementwise dS^T = P^T * (dP^T - del): unpack P^T from @shP in-place, pack dS^T back to @shP!
    for (int w = 0; w < 8; ++w) {
      const std::string ws = mp + "_ds_w" + std::to_string(w);
      out << "            %dwc_" << ws << " = spirv.Constant " << w << " : i32\n"
          << "            %dwi_" << ws << " = spirv.IAdd %row_p_off, %dwc_" << ws << " : i32\n"
          << "            %dwp_" << ws << " = spirv.AccessChain %shP[%dwi_" << ws << "] : " << wgP << ", i32 -> " << pWgI32 << "\n"
          << "            %upw_" << ws << " = spirv.Load \"Workgroup\" %dwp_" << ws << " : i32\n"
          << "            %upv_" << ws << " = spirv.Bitcast %upw_" << ws << " : i32 to vector<2xf16>\n";
      for (int sub = 0; sub < 2; ++sub) {
        const int c = 2 * w + sub;
        const std::string cs = mp + "_ds_" + std::to_string(c);
        out << "            %uph_" << cs << " = spirv.CompositeExtract %upv_" << ws << "[" << sub << " : i32] : vector<2xf16>\n"
            << "            %upf_" << cs << " = spirv.FConvert %uph_" << cs << " : f16 to f32\n"
            << "            %dc_" << cs << " = spirv.Constant " << c << " : i32\n"
            << "            %dcol_" << cs << " = spirv.IAdd %c_base, %dc_" << cs << " : i32\n"
            << "            %dsi_" << cs << " = spirv.IAdd %row_s_off, %dc_" << cs << " : i32\n"
            << "            %dsp_" << cs << " = spirv.AccessChain %shS[%dsi_" << cs << "] : " << wgS << ", i32 -> " << pWgI32 << "\n"
            << "            %dsw_" << cs << " = spirv.Load \"Workgroup\" %dsp_" << cs << " : i32\n"
            << "            %dsf_" << cs << " = spirv.Bitcast %dsw_" << cs << " : i32 to f32\n"
            << "            %dlp_" << cs << " = spirv.AccessChain %shDel[%dcol_" << cs << "] : " << wg32F << ", i32 -> " << pWgF32 << "\n"
            << "            %dls_" << cs << " = spirv.Load \"Workgroup\" %dlp_" << cs << " : f32\n"
            << "            %ddf_" << cs << " = spirv.FSub %dsf_" << cs << ", %dls_" << cs << " : f32\n"
            << "            %dvf_" << cs << " = spirv.FMul %upf_" << cs << ", %ddf_" << cs << " : f32\n"
            << "            %dvh_" << cs << " = spirv.FConvert %dvf_" << cs << " : f32 to f16\n";
      }
      const std::string c0s = mp + "_ds_" + std::to_string(2 * w);
      const std::string c1s = mp + "_ds_" + std::to_string(2 * w + 1);
      out << "            %dv2_" << ws << " = spirv.CompositeConstruct %dvh_" << c0s << ", %dvh_" << c1s << " : (f16, f16) -> vector<2xf16>\n"
          << "            %dvi_" << ws << " = spirv.Bitcast %dv2_" << ws << " : vector<2xf16> to i32\n"
          << "            spirv.Store \"Workgroup\" %dwp_" << ws << ", %dvi_" << ws << " : i32\n";
    }
    out << "            spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    // GEMM 4: dK += dS^T @ Q (%v_acc, reading @shP and shKV[0..]).
    emit_wb_acc_gemm_fixed(mp + "_dk", "%v_acc", 0, ntiles);
    out << "            spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "            spirv.Branch ^" << mp << "_sgend\n"
        << "          ^" << mp << "_sgend:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "          spirv.Branch ^" << mp << "_tcont\n"
        << "        ^" << mp << "_tcont:\n"
        << "          %tnx_" << mp << " = spirv.IAdd %ts_" << mp << ", %c32 : i32\n"
        << "          spirv.Store \"Function\" %v_t, %tnx_" << mp << " : i32\n"
        << "          spirv.Branch ^" << mp << "_thdr\n"
        << "        ^" << mp << "_texit:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
    // Dual epilogue: store dK (%v_acc * scale -> @arg0_v4) then dV (%v_accv * 1.0 -> @arg7_v4).
    const std::string dk_row = "%dk_row_" + mp;
    const std::string dv_row = "%dv_row_" + mp;
    const std::string sc4 = "%sc4_" + mp;
    emit_epilogue_row_v4(mp + "_dk", "%dst_bshd", dk_row);
    out << "        " << sc4 << " = spirv.CompositeConstruct %scale, %scale, %scale, %scale : (f32, f32, f32, f32) -> vector<4xf32>\n";
    for (int pair = 0; pair < ntiles / 2; ++pair) {
      emit_store_out_pair_ex(mp + "_dk_p" + std::to_string(pair), "%v_acc", pair * 2, pair * 2 + 1,
                             pair * 4, "%b0_v4", dk_row.c_str(), sc4.c_str());
    }
    emit_epilogue_row_v4(mp + "_dv", "%gv_bshd", dv_row);
    for (int pair = 0; pair < ntiles / 2; ++pair) {
      emit_store_out_pair_ex(mp + "_dv_p" + std::to_string(pair), "%v_accv", pair * 2, pair * 2 + 1,
                             pair * 4, "%b7_v4", dv_row.c_str(), nullptr);
    }
  };

  out << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_dkv, ^path_dkv, ^path_single\n"
      << "      ^path_dkv:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %d128, ^path_dkv128, ^path_dkv64\n"
      << "        ^path_dkv128:\n";
  emit_mode3_dkv("dkv128", true);
  out << "          spirv.Branch ^path_dkv_d\n"
      << "        ^path_dkv64:\n";
  emit_load_a1_to_vb("a1_dkv64", true, 4);
  emit_mode3_dkv("dkv64", false);
  out << "          spirv.Branch ^path_dkv_d\n"
      << "        ^path_dkv_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^path_all_d\n"
      << "      ^path_single:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_dv, ^path_dv, ^path_dqk\n"
      // Mode 2 (dV): K resident in %v_a0..7, %v_b dead (zero spills, fast path).
      << "        ^path_dv:\n";
  for (int t = 0; t < 8; ++t) {
    out << "          spirv.Store \"Function\" %v_acc" << t << ", %z_cm : " << cmC << "\n";
  }
  out << "          spirv.Store \"Function\" %v_t, %loop_start : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^dv_thdr\n"
      << "          ^dv_thdr:\n"
      << "            %dv_ts = spirv.Load \"Function\" %v_t : i32\n"
      << "            %dv_tlt = spirv.ULessThan %dv_ts, %loop_end : i32\n"
      << "            spirv.BranchConditional %dv_tlt, ^dv_tbody, ^dv_texit\n"
      << "          ^dv_tbody:\n"
      << "            %dv_rem = spirv.ISub %loop_end, %dv_ts : i32\n"
      << "            %dv_rlt = spirv.ULessThan %dv_rem, %c32 : i32\n"
      << "            %dv_tlen = spirv.Select %dv_rlt, %dv_rem, %c32 : i1, i32\n"
      << "            spirv.Store \"Function\" %v_idx, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^dv_bhdr\n"
      << "            ^dv_bhdr:\n"
      << "              %dv_bi = spirv.Load \"Function\" %v_idx : i32\n"
      << "              %dv_blt = spirv.ULessThan %dv_bi, %tot_c_v : i32\n"
      << "              spirv.BranchConditional %dv_blt, ^dv_bbody, ^dv_bexit\n"
      << "            ^dv_bbody:\n"
      << "              %dv_bj = spirv.ShiftRightLogical %dv_bi, %d_shift : i32, i32\n"
      << "              %dv_bdv = spirv.BitwiseAnd %dv_bi, %d_mask : i32\n"
      << "              %dv_bin = spirv.ULessThan %dv_bj, %dv_tlen : i32\n"
      << "              spirv.Store \"Function\" %v_tmpv4, %z_v4 : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_tmpv4b, %z_v4 : vector<4xi32>\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dv_bin, ^dv_bld, ^dv_bend\n"
      << "              ^dv_bld:\n"
      << "                %dv_gp = spirv.IAdd %dv_ts, %dv_bj : i32\n"
      << "                %dv_q0 = spirv.IMul %dv_gp, %q_sm_v : i32\n"
      << "                %dv_q1 = spirv.IAdd %q_bh_v, %dv_q0 : i32\n"
      << "                %dv_qo = spirv.IAdd %dv_q1, %dv_bdv : i32\n"
      << "                %dv_qp = spirv.AccessChain %b1_v4[%c0, %dv_qo] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %dv_qv = spirv.Load \"StorageBuffer\" %dv_qp : vector<4xi32>\n"
      << "                spirv.Store \"Function\" %v_tmpv4, %dv_qv : vector<4xi32>\n"
      << "                %dv_g0 = spirv.IMul %dv_gp, %go_sm_v : i32\n"
      << "                %dv_g1 = spirv.IAdd %go_bh_v, %dv_g0 : i32\n"
      << "                %dv_go = spirv.IAdd %dv_g1, %dv_bdv : i32\n"
      << "                %dv_gop = spirv.AccessChain %b4_v4[%c0, %dv_go] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %dv_gv = spirv.Load \"StorageBuffer\" %dv_gop : vector<4xi32>\n"
      << "                spirv.Store \"Function\" %v_tmpv4b, %dv_gv : vector<4xi32>\n"
      << "                spirv.Branch ^dv_bend\n"
      << "              ^dv_bend:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %dv_b0v = spirv.Load \"Function\" %v_tmpv4 : vector<4xi32>\n"
      << "              %dv_b1v = spirv.Load \"Function\" %v_tmpv4b : vector<4xi32>\n"
      << "              %dv_bsr = spirv.IMul %dv_bj, %c66 : i32\n"
      << "              %dv_bsc = spirv.ShiftLeftLogical %dv_bdv, %c2 : i32, i32\n"
      << "              %dv_b0s = spirv.IAdd %dv_bsr, %dv_bsc : i32\n"
      << "              %dv_b1s = spirv.IAdd %dv_b0s, %c2112 : i32\n";
  emit_store_v4_shkv("dv_b0", "%dv_b0v", "%dv_b0s");
  emit_store_v4_shkv("dv_b1", "%dv_b1v", "%dv_b1s");
  out << "              spirv.Branch ^dv_bcont\n"
      << "            ^dv_bcont:\n"
      << "              %dv_binx = spirv.IAdd %dv_bi, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_idx, %dv_binx : i32\n"
      << "              spirv.Branch ^dv_bhdr\n"
      << "            ^dv_bexit:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %tid_lt32, ^dv_ld_on, ^dv_ld_end\n"
      << "            ^dv_ld_on:\n"
      << "              %dv_lin = spirv.ULessThan %tid, %dv_tlen : i32\n"
      << "              spirv.Store \"Function\" %v_lse_t, %z_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dv_lin, ^dv_ldl, ^dv_lde\n"
      << "              ^dv_ldl:\n"
      << "                %dv_lm = spirv.IAdd %dv_ts, %tid : i32\n"
      << "                %dv_le = spirv.IAdd %lse_bh, %dv_lm : i32\n"
      << "                %dv_lp = spirv.AccessChain %b5_f32[%c0, %dv_le] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                %dv_lv = spirv.Load \"StorageBuffer\" %dv_lp : f32\n"
      << "                spirv.Store \"Function\" %v_lse_t, %dv_lv : f32\n"
      << "                spirv.Branch ^dv_lde\n"
      << "              ^dv_lde:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %dv_tl = spirv.Load \"Function\" %v_lse_t : f32\n"
      << "              %dv_tnl = spirv.FMul %dv_tl, %neg_log2e : f32\n"
      << "              %dv_slp = spirv.AccessChain %shLse[%tid] : " << wg32F << ", i32 -> " << pWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %dv_slp, %dv_tnl : f32\n"
      << "              spirv.Branch ^dv_ld_end\n"
      << "            ^dv_ld_end:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            %dv_te = spirv.IAdd %dv_ts, %c32 : i32\n"
      << "            %dv_ck0 = spirv.ULessThan %dv_ts, %sg_c_max : i32\n"
      << "            %dv_ck1 = spirv.UGreaterThan %dv_te, %sg_c_min : i32\n"
      << "            %dv_cko = spirv.LogicalAnd %dv_ck0, %dv_ck1 : i1\n"
      << "            %dv_swk = spirv.LogicalAnd %sg_r_valid, %dv_cko : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dv_swk, ^dv_sgdo, ^dv_sgend\n"
      << "            ^dv_sgdo:\n";
  emit_ab_t_gemm("dv_g1", "%v_a", 0);
  out << "              spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 8; ++w) {
    const std::string ws = "dvp_w" + std::to_string(w);
    for (int sub = 0; sub < 2; ++sub) {
      const int c = 2 * w + sub;
      const std::string cs = "dvp_" + std::to_string(c);
      out << "              %cc_" << cs << " = spirv.Constant " << c << " : i32\n"
          << "              %col_" << cs << " = spirv.IAdd %c_base, %cc_" << cs << " : i32\n"
          << "              %pos_" << cs << " = spirv.IAdd %dv_ts, %col_" << cs << " : i32\n"
          << "              %ge_" << cs << " = spirv.UGreaterThanEqual %pos_" << cs << ", %row_c_min : i32\n"
          << "              %lt_" << cs << " = spirv.ULessThan %pos_" << cs << ", %row_c_max : i32\n"
          << "              %i0_" << cs << " = spirv.LogicalAnd %ge_" << cs << ", %lt_" << cs << " : i1\n"
          << "              %in_" << cs << " = spirv.LogicalAnd %i0_" << cs << ", %my_r_ok : i1\n"
          << "              %si_" << cs << " = spirv.IAdd %row_s_off, %cc_" << cs << " : i32\n"
          << "              %sp_" << cs << " = spirv.AccessChain %shS[%si_" << cs << "] : " << wgS << ", i32 -> " << pWgI32 << "\n"
          << "              %sw_" << cs << " = spirv.Load \"Workgroup\" %sp_" << cs << " : i32\n"
          << "              %sf_" << cs << " = spirv.Bitcast %sw_" << cs << " : i32 to f32\n"
          << "              %lp_" << cs << " = spirv.AccessChain %shLse[%col_" << cs << "] : " << wg32F << ", i32 -> " << pWgF32 << "\n"
          << "              %ls_" << cs << " = spirv.Load \"Workgroup\" %lp_" << cs << " : f32\n"
          << "              %e0_" << cs << " = spirv.GL.Fma %sf_" << cs << ", %scale_log2, %ls_" << cs << " : f32\n"
          << "              %ex_" << cs << " = spirv.Select %in_" << cs << ", %e0_" << cs << ", %neg_safe : i1, f32\n"
          << "              %pr_" << cs << " = spirv.GL.Exp2 %ex_" << cs << " : f32\n"
          << "              %pf_" << cs << " = spirv.Select %in_" << cs << ", %pr_" << cs << ", %z_f : i1, f32\n"
          << "              %ph_" << cs << " = spirv.FConvert %pf_" << cs << " : f32 to f16\n";
    }
    out << "              %v2_" << ws << " = spirv.CompositeConstruct %ph_dvp_" << (2 * w)
        << ", %ph_dvp_" << (2 * w + 1) << " : (f16, f16) -> vector<2xf16>\n"
        << "              %pi_" << ws << " = spirv.Bitcast %v2_" << ws << " : vector<2xf16> to i32\n"
        << "              %wc_" << ws << " = spirv.Constant " << w << " : i32\n"
        << "              %wi_" << ws << " = spirv.IAdd %row_p_off, %wc_" << ws << " : i32\n"
        << "              %wp_" << ws << " = spirv.AccessChain %shP[%wi_" << ws << "] : " << wgP << ", i32 -> " << pWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %wp_" << ws << ", %pi_" << ws << " : i32\n";
  }
  out << "              spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  emit_wb_acc_gemm("dv", 2112);
  out << "              spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "              spirv.Branch ^dv_sgend\n"
      << "            ^dv_sgend:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            spirv.Branch ^dv_tcont\n"
      << "          ^dv_tcont:\n"
      << "            %dv_tnx = spirv.IAdd %dv_ts, %c32 : i32\n"
      << "            spirv.Store \"Function\" %v_t, %dv_tnx : i32\n"
      << "            spirv.Branch ^dv_thdr\n"
      << "          ^dv_texit:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  emit_epilogue_row_v4("ep_dv", "%dst_bshd", "%ep_dv_row_v4");
  emit_store_out_pair_ex("dv_p01", "%v_acc", 0, 1, 0, "%b0_v4", "%ep_dv_row_v4", nullptr);
  emit_store_out_pair_ex("dv_p23", "%v_acc", 2, 3, 4, "%b0_v4", "%ep_dv_row_v4", nullptr);
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %d128, ^dv_ep128_on, ^dv_ep128_end\n"
      << "          ^dv_ep128_on:\n";
  emit_store_out_pair_ex("dv_p45", "%v_acc", 4, 5, 8, "%b0_v4", "%ep_dv_row_v4", nullptr);
  emit_store_out_pair_ex("dv_p67", "%v_acc", 6, 7, 12, "%b0_v4", "%ep_dv_row_v4", nullptr);
  out << "            spirv.Branch ^dv_ep128_end\n"
      << "          ^dv_ep128_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^path_single_d\n"
      // Modes 0 (dQ) & 1 (dK): A1 loaded unconditionally into %v_b0..7 (zero p_phi!).
      << "        ^path_dqk:\n";
  emit_load_a1_to_vb("a1_dqk", false, 8);
  out << "          spirv.Store \"Function\" %v_mylse, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_mydel, %z_f : f32\n"
      << "          %ld_my_ld = spirv.LogicalAnd %is_dq, %my_r_ok : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ld_my_ld, ^myld_on, ^myld_end\n"
      << "          ^myld_on:\n"
      << "            %ml_el = spirv.IAdd %lse_bh, %my_r_row : i32\n"
      << "            %ml_p = spirv.AccessChain %b5_f32[%c0, %ml_el] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %mylse_v = spirv.Load \"StorageBuffer\" %ml_p : f32\n"
      << "            spirv.Store \"Function\" %v_mylse, %mylse_v : f32\n"
      << "            %md_el = spirv.IAdd %del_bh, %my_r_row : i32\n"
      << "            %md_p = spirv.AccessChain %b6_f32[%c0, %md_el] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %mydel_v = spirv.Load \"StorageBuffer\" %md_p : f32\n"
      << "            spirv.Store \"Function\" %v_mydel, %mydel_v : f32\n"
      << "            spirv.Branch ^myld_end\n"
      << "          ^myld_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %my_lse = spirv.Load \"Function\" %v_mylse : f32\n"
      << "          %my_neg_lse_log2 = spirv.FMul %my_lse, %neg_log2e : f32\n"
      << "          %my_del = spirv.Load \"Function\" %v_mydel : f32\n";
  for (int t = 0; t < 8; ++t) {
    out << "          spirv.Store \"Function\" %v_acc" << t << ", %z_cm : " << cmC << "\n";
  }
  // Main tile loop (modes 0/1/2): t_start = loop_start, loop_start+32, ... < loop_end!
  out << "      spirv.Store \"Function\" %v_t, %loop_start : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^t_hdr\n"
      << "      ^t_hdr:\n"
      << "        %t_start = spirv.Load \"Function\" %v_t : i32\n"
      << "        %t_lt = spirv.ULessThan %t_start, %loop_end : i32\n"
      << "        spirv.BranchConditional %t_lt, ^t_body, ^t_exit\n"
      << "      ^t_body:\n"
      << "        %t_rem = spirv.ISub %loop_end, %t_start : i32\n"
      << "        %rem_lt = spirv.ULessThan %t_rem, %c32 : i32\n"
      << "        %tile_len = spirv.Select %rem_lt, %t_rem, %c32 : i1, i32\n"
      // Cooperatively load B0[32, D] into shKV[0..31] and B1[32, D] into shKV[32..63].
      << "        spirv.Store \"Function\" %v_idx, %tid : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^bl_hdr\n"
      << "        ^bl_hdr:\n"
      << "          %bi = spirv.Load \"Function\" %v_idx : i32\n"
      << "          %bl_lt = spirv.ULessThan %bi, %tot_c_v : i32\n"
      << "          spirv.BranchConditional %bl_lt, ^bl_body, ^bl_exit\n"
      << "        ^bl_body:\n"
      << "          %bj = spirv.ShiftRightLogical %bi, %d_shift : i32, i32\n"
      << "          %bdv = spirv.BitwiseAnd %bi, %d_mask : i32\n"
      << "          %b_in = spirv.ULessThan %bj, %tile_len : i32\n"
      << "          spirv.Store \"Function\" %v_tmpv4, %z_v4 : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_tmpv4b, %z_v4 : vector<4xi32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %b_in, ^bld_ok, ^bld_end\n"
      << "          ^bld_ok:\n"
      << "            %gpos = spirv.IAdd %t_start, %bj : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_dq, ^bld_kv, ^bld_qgo\n"
      << "            ^bld_kv:\n"
      << "              %kgo0 = spirv.IMul %gpos, %k_sm_v : i32\n"
      << "              %kgo1 = spirv.IAdd %k_bh_v, %kgo0 : i32\n"
      << "              %kgo = spirv.IAdd %kgo1, %bdv : i32\n"
      << "              %kp = spirv.AccessChain %b2_v4[%c0, %kgo] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %kv4 = spirv.Load \"StorageBuffer\" %kp : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_tmpv4, %kv4 : vector<4xi32>\n"
      << "              %vgo0 = spirv.IMul %gpos, %v_sm_v : i32\n"
      << "              %vgo1 = spirv.IAdd %v_bh_v, %vgo0 : i32\n"
      << "              %vgo = spirv.IAdd %vgo1, %bdv : i32\n"
      << "              %vp = spirv.AccessChain %b3_v4[%c0, %vgo] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %vv4 = spirv.Load \"StorageBuffer\" %vp : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_tmpv4b, %vv4 : vector<4xi32>\n"
      << "              spirv.Branch ^bld_sel_d\n"
      << "            ^bld_qgo:\n"
      << "              %qgo0 = spirv.IMul %gpos, %q_sm_v : i32\n"
      << "              %qgo1 = spirv.IAdd %q_bh_v, %qgo0 : i32\n"
      << "              %qgo = spirv.IAdd %qgo1, %bdv : i32\n"
      << "              %qp = spirv.AccessChain %b1_v4[%c0, %qgo] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %qv4 = spirv.Load \"StorageBuffer\" %qp : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_tmpv4, %qv4 : vector<4xi32>\n"
      << "              %ggo0 = spirv.IMul %gpos, %go_sm_v : i32\n"
      << "              %ggo1 = spirv.IAdd %go_bh_v, %ggo0 : i32\n"
      << "              %ggo = spirv.IAdd %ggo1, %bdv : i32\n"
      << "              %gp = spirv.AccessChain %b4_v4[%c0, %ggo] : " << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %gv4 = spirv.Load \"StorageBuffer\" %gp : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_tmpv4b, %gv4 : vector<4xi32>\n"
      << "              spirv.Branch ^bld_sel_d\n"
      << "            ^bld_sel_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^bld_end\n"
      << "          ^bld_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %b0lv = spirv.Load \"Function\" %v_tmpv4 : vector<4xi32>\n"
      << "          %b1lv = spirv.Load \"Function\" %v_tmpv4b : vector<4xi32>\n"
      << "          %bsr = spirv.IMul %bj, %c66 : i32\n"
      << "          %bsc = spirv.ShiftLeftLogical %bdv, %c2 : i32, i32\n"
      << "          %b0so = spirv.IAdd %bsr, %bsc : i32\n"
      << "          %b1so = spirv.IAdd %b0so, %c2112 : i32\n";
  emit_store_v4_shkv("b0l", "%b0lv", "%b0so");
  emit_store_v4_shkv("b1l", "%b1lv", "%b1so");
  out << "          spirv.Branch ^bl_cont\n"
      << "        ^bl_cont:\n"
      << "          %bi_n = spirv.IAdd %bi, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_idx, %bi_n : i32\n"
      << "          spirv.Branch ^bl_hdr\n"
      << "        ^bl_exit:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Cooperatively load LSE[0..31] & delta[0..31] for current Q tile in modes 1/2.
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %load_tile_ld, ^tld_on, ^tld_end\n"
      << "        ^tld_on:\n"
      << "          %tld_in = spirv.ULessThan %tid, %tile_len : i32\n"
      << "          spirv.Store \"Function\" %v_lse_t, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_del_t, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %tld_in, ^tld_ld, ^tld_ld_end\n"
      << "          ^tld_ld:\n"
      << "            %tld_m = spirv.IAdd %t_start, %tid : i32\n"
      << "            %tld_le = spirv.IAdd %lse_bh, %tld_m : i32\n"
      << "            %tld_lp = spirv.AccessChain %b5_f32[%c0, %tld_le] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %tld_lv = spirv.Load \"StorageBuffer\" %tld_lp : f32\n"
      << "            spirv.Store \"Function\" %v_lse_t, %tld_lv : f32\n"
      << "            %tld_de = spirv.IAdd %del_bh, %tld_m : i32\n"
      << "            %tld_dp = spirv.AccessChain %b6_f32[%c0, %tld_de] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %tld_dv = spirv.Load \"StorageBuffer\" %tld_dp : f32\n"
      << "            spirv.Store \"Function\" %v_del_t, %tld_dv : f32\n"
      << "            spirv.Branch ^tld_ld_end\n"
      << "          ^tld_ld_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %tld_l = spirv.Load \"Function\" %v_lse_t : f32\n"
      << "          %tld_nl_log2 = spirv.FMul %tld_l, %neg_log2e : f32\n"
      << "          %tld_d = spirv.Load \"Function\" %v_del_t : f32\n"
      << "          %shl_p = spirv.AccessChain %shLse[%tid] : " << wg32F << ", i32 -> " << pWgF32 << "\n"
      << "          %shd_p = spirv.AccessChain %shDel[%tid] : " << wg32F << ", i32 -> " << pWgF32 << "\n"
      << "          spirv.Store \"Workgroup\" %shl_p, %tld_nl_log2 : f32\n"
      << "          spirv.Store \"Workgroup\" %shd_p, %tld_d : f32\n"
      << "          spirv.Branch ^tld_end\n"
      << "        ^tld_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        %t_end = spirv.IAdd %t_start, %c32 : i32\n"
      << "        %sg_c_ok0 = spirv.ULessThan %t_start, %sg_c_max : i32\n"
      << "        %sg_c_ok1 = spirv.UGreaterThan %t_end, %sg_c_min : i32\n"
      << "        %sg_c_ok = spirv.LogicalAnd %sg_c_ok0, %sg_c_ok1 : i1\n"
      << "        %sg_work = spirv.LogicalAnd %sg_r_valid, %sg_c_ok : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %sg_work, ^sg_do, ^sg_end\n"
      << "        ^sg_do:\n";
  // GEMM 1: S[16, 32] = A0[16, D] * B0[32, D]^T -> @shS.
  emit_ab_t_gemm("g1", "%v_a", 0);
  out << "          spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  // Elementwise 1: P[16, 32] = mask ? exp2(fma(S, scale*log2e, -lse*log2e)) : 0.0f -> packed directly into @shP (0 %v_sc live VGPRs!).
  for (int w = 0; w < 8; ++w) {
    const std::string ws = "s1_w" + std::to_string(w);
    for (int sub = 0; sub < 2; ++sub) {
      const int c = 2 * w + sub;
      const std::string cs = std::to_string(c);
      out << "          %scc_" << cs << " = spirv.Constant " << c << " : i32\n"
          << "          %sc_col_" << cs << " = spirv.IAdd %c_base, %scc_" << cs << " : i32\n"
          << "          %sc_pos_" << cs << " = spirv.IAdd %t_start, %sc_col_" << cs << " : i32\n"
          << "          %sc_ge_" << cs << " = spirv.UGreaterThanEqual %sc_pos_" << cs << ", %row_c_min : i32\n"
          << "          %sc_lt_" << cs << " = spirv.ULessThan %sc_pos_" << cs << ", %row_c_max : i32\n"
          << "          %sc_in0_" << cs << " = spirv.LogicalAnd %sc_ge_" << cs << ", %sc_lt_" << cs << " : i1\n"
          << "          %sc_in_" << cs << " = spirv.LogicalAnd %sc_in0_" << cs << ", %my_r_ok : i1\n"
          << "          %sc_si_" << cs << " = spirv.IAdd %row_s_off, %scc_" << cs << " : i32\n"
          << "          %sc_sp_" << cs << " = spirv.AccessChain %shS[%sc_si_" << cs << "] : " << wgS << ", i32 -> " << pWgI32 << "\n"
          << "          %sc_sw_" << cs << " = spirv.Load \"Workgroup\" %sc_sp_" << cs << " : i32\n"
          << "          %sc_sf_" << cs << " = spirv.Bitcast %sc_sw_" << cs << " : i32 to f32\n"
          << "          %sc_lp_" << cs << " = spirv.AccessChain %shLse[%sc_col_" << cs << "] : " << wg32F << ", i32 -> " << pWgF32 << "\n"
          << "          %sc_ls_" << cs << " = spirv.Load \"Workgroup\" %sc_lp_" << cs << " : f32\n"
          << "          %sc_nlse_" << cs << " = spirv.Select %is_dq, %my_neg_lse_log2, %sc_ls_" << cs << " : i1, f32\n"
          << "          %sc_ex0_" << cs << " = spirv.GL.Fma %sc_sf_" << cs << ", %scale_log2, %sc_nlse_" << cs << " : f32\n"
          << "          %sc_ex_" << cs << " = spirv.Select %sc_in_" << cs << ", %sc_ex0_" << cs << ", %neg_safe : i1, f32\n"
          << "          %sc_pr_" << cs << " = spirv.GL.Exp2 %sc_ex_" << cs << " : f32\n"
          << "          %sc_p_" << cs << " = spirv.Select %sc_in_" << cs << ", %sc_pr_" << cs << ", %z_f : i1, f32\n"
          << "          %sc_ph_" << cs << " = spirv.FConvert %sc_p_" << cs << " : f32 to f16\n";
    }
    out << "          %sc_v2_" << ws << " = spirv.CompositeConstruct %sc_ph_" << (2 * w)
        << ", %sc_ph_" << (2 * w + 1) << " : (f16, f16) -> vector<2xf16>\n"
        << "          %sc_pi_" << ws << " = spirv.Bitcast %sc_v2_" << ws << " : vector<2xf16> to i32\n"
        << "          %sc_wc_" << ws << " = spirv.Constant " << w << " : i32\n"
        << "          %sc_wi_" << ws << " = spirv.IAdd %row_p_off, %sc_wc_" << ws << " : i32\n"
        << "          %sc_wp_" << ws << " = spirv.AccessChain %shP[%sc_wi_" << ws << "] : " << wgP << ", i32 -> " << pWgI32 << "\n"
        << "          spirv.Store \"Workgroup\" %sc_wp_" << ws << ", %sc_pi_" << ws << " : i32\n";
  }
  out << "          spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  // Modes 0 (dQ) & 1 (dK): dP = A1 @ B1^T -> dS = P(@shP)*(dP - delta) -> pack dS -> Acc += dS @ B0!
  emit_ab_t_gemm("g2", "%v_b", 2112);
  out << "          spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 8; ++w) {
    const std::string ws = "dp_w" + std::to_string(w);
    out << "          %dp_wc_" << ws << " = spirv.Constant " << w << " : i32\n"
        << "          %dp_wi_" << ws << " = spirv.IAdd %row_p_off, %dp_wc_" << ws << " : i32\n"
        << "          %dp_wp_" << ws << " = spirv.AccessChain %shP[%dp_wi_" << ws << "] : " << wgP << ", i32 -> " << pWgI32 << "\n"
        << "          %dp_pw_" << ws << " = spirv.Load \"Workgroup\" %dp_wp_" << ws << " : i32\n"
        << "          %dp_pv_" << ws << " = spirv.Bitcast %dp_pw_" << ws << " : i32 to vector<2xf16>\n";
    for (int sub = 0; sub < 2; ++sub) {
      const int c = 2 * w + sub;
      const std::string cs = std::to_string(c);
      out << "          %dp_ph_" << cs << " = spirv.CompositeExtract %dp_pv_" << ws << "[" << sub << " : i32] : vector<2xf16>\n"
          << "          %dp_p_" << cs << " = spirv.FConvert %dp_ph_" << cs << " : f16 to f32\n"
          << "          %dpc_" << cs << " = spirv.Constant " << c << " : i32\n"
          << "          %dp_col_" << cs << " = spirv.IAdd %c_base, %dpc_" << cs << " : i32\n"
          << "          %dp_si_" << cs << " = spirv.IAdd %row_s_off, %dpc_" << cs << " : i32\n"
          << "          %dp_sp_" << cs << " = spirv.AccessChain %shS[%dp_si_" << cs << "] : " << wgS << ", i32 -> " << pWgI32 << "\n"
          << "          %dp_sw_" << cs << " = spirv.Load \"Workgroup\" %dp_sp_" << cs << " : i32\n"
          << "          %dp_sf_" << cs << " = spirv.Bitcast %dp_sw_" << cs << " : i32 to f32\n"
          << "          %dp_dp_" << cs << " = spirv.AccessChain %shDel[%dp_col_" << cs << "] : " << wg32F << ", i32 -> " << pWgF32 << "\n"
          << "          %dp_ds_" << cs << " = spirv.Load \"Workgroup\" %dp_dp_" << cs << " : f32\n"
          << "          %dp_del_" << cs << " = spirv.Select %is_dq, %my_del, %dp_ds_" << cs << " : i1, f32\n"
          << "          %dp_dif_" << cs << " = spirv.FSub %dp_sf_" << cs << ", %dp_del_" << cs << " : f32\n"
          << "          %dp_val_" << cs << " = spirv.FMul %dp_p_" << cs << ", %dp_dif_" << cs << " : f32\n"
          << "          %dp_vh_" << cs << " = spirv.FConvert %dp_val_" << cs << " : f32 to f16\n";
    }
    out << "          %dp_v2_" << ws << " = spirv.CompositeConstruct %dp_vh_" << (2 * w)
        << ", %dp_vh_" << (2 * w + 1) << " : (f16, f16) -> vector<2xf16>\n"
        << "          %dp_oi_" << ws << " = spirv.Bitcast %dp_v2_" << ws << " : vector<2xf16> to i32\n"
        << "          spirv.Store \"Workgroup\" %dp_wp_" << ws << ", %dp_oi_" << ws << " : i32\n";
  }
  out << "          spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  emit_wb_acc_gemm("dqk", 0);
  out << "          spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.Branch ^sg_end\n"
      << "        ^sg_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Branch ^t_cont\n"
      << "      ^t_cont:\n"
      << "        %t_next = spirv.IAdd %t_start, %c32 : i32\n"
      << "        spirv.Store \"Function\" %v_t, %t_next : i32\n"
      << "        spirv.Branch ^t_hdr\n"
      << "      ^t_exit:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n";

  // Epilogue (modes 0/1): coalesced 128-bit uvec4 FP16 store of dQ / dK to @arg0_v4.
  emit_epilogue_row_v4("ep_dqk", "%dst_bshd", "%ep_dqk_row_v4");
  out << "        %dqk_scale4 = spirv.CompositeConstruct %scale, %scale, %scale, %scale : (f32, f32, f32, f32) -> vector<4xf32>\n";
  emit_store_out_pair_ex("p01", "%v_acc", 0, 1, 0, "%b0_v4", "%ep_dqk_row_v4", "%dqk_scale4");
  emit_store_out_pair_ex("p23", "%v_acc", 2, 3, 4, "%b0_v4", "%ep_dqk_row_v4", "%dqk_scale4");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %d128, ^ep128_on, ^ep128_end\n"
      << "        ^ep128_on:\n";
  emit_store_out_pair_ex("p45", "%v_acc", 4, 5, 8, "%b0_v4", "%ep_dqk_row_v4", "%dqk_scale4");
  emit_store_out_pair_ex("p67", "%v_acc", 6, 7, 12, "%b0_v4", "%ep_dqk_row_v4", "%dqk_scale4");
  out << "          spirv.Branch ^ep128_end\n"
      << "        ^ep128_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "          spirv.Branch ^path_single_d\n"
      << "        ^path_single_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^path_all_d\n"
      << "      ^path_all_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done_wg\n"
      << "    ^done_wg:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@shKV, @shS, @shP, @shLse, @shDel, "
      << "@arg0_v4, @arg1_v4, @arg2_v4, @arg3_v4, @arg3_f16, @arg4_v4, @arg5_f32, @arg6_f32, @arg7_v4";
  for (std::size_t i = 0U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_general_im2col_col2im_spirv_mlir(const compiler::Kernel& kernel) {
  // Direct SPIR-V 1.6 im2col / col2im / col2im_batched kernel for stock PyTorch
  // nn.Conv2d / nn.Conv1d / F.unfold / F.fold forward and backward:
  //   arg0: dst (data_col for im2col; data_im for col2im), aliased f32 + i16 SSBO
  //   arg1: src (data_im for im2col; data_col for col2im), aliased f32 + i16 SSBO
  //   arg2: total_items (im2col: C*outH*outW; col2im: nbatch*C*H*W)
  //   arg3: flags (bits[1:0]=dt: 0=f32, 1=bf16, 2=f16; bit 2=is_col2im)
  //   arg4..7: height, width, height_col, width_col
  //   arg8..11: pack_kernel, pack_pad, pack_stride, pack_dilation (lo16=H, hi16=W)
  //   arg12..14: slice_items, src_batch_stride, dst_batch_stride
  //   arg15: reserved (0)
  // Zero atomics, 100% deterministic, bit-exact im2col copy, full FP32 col2im accumulation
  // with RNE BF16 / IEEE FP16 writeback, 128 threads per workgroup.
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << sbI16 << "\n";
  for (std::size_t i = 2U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_ki = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kj = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_col_idx = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_hc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_f32 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_i16 = spirv.Variable : !spirv.ptr<i16, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %z_i16 = spirv.Constant 0 : i16\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %lid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %idx = spirv.IAdd %wbase, %lid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0 : " << sbI16 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1 : " << sbI16 << "\n";

  const char* const s_names[14] = {
      "total_items", "flags", "height", "width", "height_col", "width_col",
      "pack_kernel", "pack_pad", "pack_stride", "pack_dilation",
      "slice_items", "src_bstride", "dst_bstride", "reserved"};
  for (std::size_t si = 0U; si < 14U; ++si) {
    const std::size_t ai = 2U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << sbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %in_range = spirv.ULessThan %idx, %total_items : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_range, ^work, ^done\n"
      << "    ^work:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %mode_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %mode_b = spirv.BitwiseAnd %mode_sh, %c1 : i32\n"
      << "      %is_col2im = spirv.INotEqual %mode_b, %c0 : i32\n"
      << "      %kH = spirv.BitwiseAnd %pack_kernel, %c_ffff : i32\n"
      << "      %kW = spirv.ShiftRightLogical %pack_kernel, %c16 : i32, i32\n"
      << "      %padH = spirv.BitwiseAnd %pack_pad, %c_ffff : i32\n"
      << "      %padW = spirv.ShiftRightLogical %pack_pad, %c16 : i32, i32\n"
      << "      %strideH = spirv.BitwiseAnd %pack_stride, %c_ffff : i32\n"
      << "      %strideW = spirv.ShiftRightLogical %pack_stride, %c16 : i32, i32\n"
      << "      %dilH = spirv.BitwiseAnd %pack_dilation, %c_ffff : i32\n"
      << "      %dilW = spirv.ShiftRightLogical %pack_dilation, %c16 : i32, i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_col2im, ^do_col2im, ^do_im2col\n"
      // =========================================================================
      // Mode 0: im2col_kernel (bit-exact f32 / 16-bit copy with zero-padding,
      // hoisted dtype dispatch + unrolled 3x3 fast path)
      // =========================================================================
      << "      ^do_im2col:\n"
      << "        %w_out = spirv.UMod %idx, %width_col : i32\n"
      << "        %t_row = spirv.UDiv %idx, %width_col : i32\n"
      << "        %h_out = spirv.UMod %t_row, %height_col : i32\n"
      << "        %c_in = spirv.UDiv %t_row, %height_col : i32\n"
      << "        %k_area = spirv.IMul %kH, %kW : i32\n"
      << "        %c_out = spirv.IMul %c_in, %k_area : i32\n"
      << "        %h_st = spirv.IMul %h_out, %strideH : i32\n"
      << "        %h_in = spirv.ISub %h_st, %padH : i32\n"
      << "        %w_st = spirv.IMul %w_out, %strideW : i32\n"
      << "        %w_in = spirv.ISub %w_st, %padW : i32\n"
      << "        %col_plane = spirv.IMul %height_col, %width_col : i32\n"
      << "        %im_hw = spirv.IMul %height, %width : i32\n"
      << "        %im_c_base = spirv.IMul %c_in, %im_hw : i32\n"
      << "        %co_hc = spirv.IMul %c_out, %height_col : i32\n"
      << "        %co_h = spirv.IAdd %co_hc, %h_out : i32\n"
      << "        %co_hw = spirv.IMul %co_h, %width_col : i32\n"
      << "        %col0 = spirv.IAdd %co_hw, %w_out : i32\n"
      << "        %kh_eq3 = spirv.IEqual %kH, %c3 : i32\n"
      << "        %kw_eq3 = spirv.IEqual %kW, %c3 : i32\n"
      << "        %dh_eq1 = spirv.IEqual %dilH, %c1 : i32\n"
      << "        %dw_eq1 = spirv.IEqual %dilW, %c1 : i32\n"
      << "        %k33 = spirv.LogicalAnd %kh_eq3, %kw_eq3 : i1\n"
      << "        %d11 = spirv.LogicalAnd %dh_eq1, %dw_eq1 : i1\n"
      << "        %is_3x3 = spirv.LogicalAnd %k33, %d11 : i1\n";

  auto emit_im2col_dtype = [&](const std::string& dt, bool is_f32) {
    const char* const elem_ty = is_f32 ? "f32" : "i16";
    const char* const sb_ty = is_f32 ? sbF32 : sbI16;
    const char* const b0 = is_f32 ? "%b0_f32" : "%b0_i16";
    const char* const b1 = is_f32 ? "%b1_f32" : "%b1_i16";
    const char* const v_tmp = is_f32 ? "%v_f32" : "%v_i16";
    const char* const z_val = is_f32 ? "%z_f" : "%z_i16";

    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_3x3, ^im_3x3_" << dt << ", ^im_gen_" << dt << "\n"
        // Unrolled 3x3 (dilH==1 && dilW==1): 0 loop counters, 0 loop branches, 0 dtype branches!
        << "          ^im_3x3_" << dt << ":\n"
        << "            %h1_" << dt << " = spirv.IAdd %h_in, %c1 : i32\n"
        << "            %h2_" << dt << " = spirv.IAdd %h_in, %c2 : i32\n"
        << "            %h0ok_" << dt << " = spirv.ULessThan %h_in, %height : i32\n"
        << "            %h1ok_" << dt << " = spirv.ULessThan %h1_" << dt << ", %height : i32\n"
        << "            %h2ok_" << dt << " = spirv.ULessThan %h2_" << dt << ", %height : i32\n"
        << "            %w1_" << dt << " = spirv.IAdd %w_in, %c1 : i32\n"
        << "            %w2_" << dt << " = spirv.IAdd %w_in, %c2 : i32\n"
        << "            %w0ok_" << dt << " = spirv.ULessThan %w_in, %width : i32\n"
        << "            %w1ok_" << dt << " = spirv.ULessThan %w1_" << dt << ", %width : i32\n"
        << "            %w2ok_" << dt << " = spirv.ULessThan %w2_" << dt << ", %width : i32\n"
        << "            %rb0w_" << dt << " = spirv.IMul %h_in, %width : i32\n"
        << "            %rb0_" << dt << " = spirv.IAdd %im_c_base, %rb0w_" << dt << " : i32\n"
        << "            %rb1_" << dt << " = spirv.IAdd %rb0_" << dt << ", %width : i32\n"
        << "            %rb2_" << dt << " = spirv.IAdd %rb1_" << dt << ", %width : i32\n"
        << "            %co1_" << dt << " = spirv.IAdd %col0, %col_plane : i32\n"
        << "            %co2_" << dt << " = spirv.IAdd %co1_" << dt << ", %col_plane : i32\n"
        << "            %co3_" << dt << " = spirv.IAdd %co2_" << dt << ", %col_plane : i32\n"
        << "            %co4_" << dt << " = spirv.IAdd %co3_" << dt << ", %col_plane : i32\n"
        << "            %co5_" << dt << " = spirv.IAdd %co4_" << dt << ", %col_plane : i32\n"
        << "            %co6_" << dt << " = spirv.IAdd %co5_" << dt << ", %col_plane : i32\n"
        << "            %co7_" << dt << " = spirv.IAdd %co6_" << dt << ", %col_plane : i32\n"
        << "            %co8_" << dt << " = spirv.IAdd %co7_" << dt << ", %col_plane : i32\n"
        << "            %ha01_" << dt << " = spirv.LogicalAnd %h0ok_" << dt << ", %h1ok_" << dt << " : i1\n"
        << "            %ha_" << dt << " = spirv.LogicalAnd %ha01_" << dt << ", %h2ok_" << dt << " : i1\n"
        << "            %wa01_" << dt << " = spirv.LogicalAnd %w0ok_" << dt << ", %w1ok_" << dt << " : i1\n"
        << "            %wa_" << dt << " = spirv.LogicalAnd %wa01_" << dt << ", %w2ok_" << dt << " : i1\n"
        << "            %allin_" << dt << " = spirv.LogicalAnd %ha_" << dt << ", %wa_" << dt << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %allin_" << dt << ", ^im_3x3_in_" << dt << ", ^im_3x3_bd_" << dt << "\n"
        << "            ^im_3x3_in_" << dt << ":\n";
    const std::string rbs[3] = {"%rb0_" + dt, "%rb1_" + dt, "%rb2_" + dt};
    const std::string ws[3] = {"%w_in", "%w1_" + dt, "%w2_" + dt};
    const std::string hoks[3] = {"%h0ok_" + dt, "%h1ok_" + dt, "%h2ok_" + dt};
    const std::string woks[3] = {"%w0ok_" + dt, "%w1ok_" + dt, "%w2ok_" + dt};
    const std::string cos[9] = {"%col0",        "%co1_" + dt, "%co2_" + dt,
                                "%co3_" + dt,   "%co4_" + dt, "%co5_" + dt,
                                "%co6_" + dt,   "%co7_" + dt, "%co8_" + dt};
    for (int ki = 0; ki < 3; ++ki) {
      for (int kj = 0; kj < 3; ++kj) {
        const std::string tp = dt + "_" + std::to_string(ki * 3 + kj);
        out << "              %i3i_" << tp << " = spirv.IAdd " << rbs[ki] << ", " << ws[kj] << " : i32\n"
            << "              %i3p_" << tp << " = spirv.AccessChain " << b1 << "[%c0, %i3i_" << tp
            << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << elem_ty << ", StorageBuffer>\n"
            << "              %i3v_" << tp << " = spirv.Load \"StorageBuffer\" %i3p_" << tp << " : " << elem_ty << "\n";
      }
    }
    for (int tap = 0; tap < 9; ++tap) {
      const std::string tp = dt + "_" + std::to_string(tap);
      out << "              %o3p_" << tp << " = spirv.AccessChain " << b0 << "[%c0, " << cos[tap]
          << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << elem_ty << ", StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %o3p_" << tp << ", %i3v_" << tp << " : " << elem_ty << "\n";
    }
    out << "              spirv.Branch ^im_3x3_done_" << dt << "\n"
        << "            ^im_3x3_bd_" << dt << ":\n";
    for (int ki = 0; ki < 3; ++ki) {
      for (int kj = 0; kj < 3; ++kj) {
        const int tap = ki * 3 + kj;
        const std::string tp = dt + "_" + std::to_string(tap);
        out << "              %b3ok_" << tp << " = spirv.LogicalAnd " << hoks[ki] << ", " << woks[kj] << " : i1\n"
            << "              spirv.Store \"Function\" " << v_tmp << ", " << z_val << " : " << elem_ty << "\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %b3ok_" << tp << ", ^im_b3ld_" << tp << ", ^im_b3sk_" << tp << "\n"
            << "              ^im_b3ld_" << tp << ":\n"
            << "                %b3i_" << tp << " = spirv.IAdd " << rbs[ki] << ", " << ws[kj] << " : i32\n"
            << "                %b3p_" << tp << " = spirv.AccessChain " << b1 << "[%c0, %b3i_" << tp
            << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << elem_ty << ", StorageBuffer>\n"
            << "                %b3v_" << tp << " = spirv.Load \"StorageBuffer\" %b3p_" << tp << " : " << elem_ty << "\n"
            << "                spirv.Store \"Function\" " << v_tmp << ", %b3v_" << tp << " : " << elem_ty << "\n"
            << "                spirv.Branch ^im_b3sk_" << tp << "\n"
            << "              ^im_b3sk_" << tp << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              %b3o_" << tp << " = spirv.Load \"Function\" " << v_tmp << " : " << elem_ty << "\n"
            << "              %b3op_" << tp << " = spirv.AccessChain " << b0 << "[%c0, " << cos[tap]
            << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << elem_ty << ", StorageBuffer>\n"
            << "              spirv.Store \"StorageBuffer\" %b3op_" << tp << ", %b3o_" << tp << " : " << elem_ty << "\n";
      }
    }
    out << "              spirv.Branch ^im_3x3_done_" << dt << "\n"
        << "            ^im_3x3_done_" << dt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^im_shape_done_" << dt << "\n"
        // General (kH, kW, dilH, dilW) tight loop with 0 per-tap dtype branch:
        << "          ^im_gen_" << dt << ":\n"
        << "            spirv.Store \"Function\" %v_col_idx, %col0 : i32\n"
        << "            spirv.Store \"Function\" %v_ki, %c0 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^im_ihdr_" << dt << "\n"
        << "            ^im_ihdr_" << dt << ":\n"
        << "              %ki_" << dt << " = spirv.Load \"Function\" %v_ki : i32\n"
        << "              %ki_lt_" << dt << " = spirv.ULessThan %ki_" << dt << ", %kH : i32\n"
        << "              spirv.BranchConditional %ki_lt_" << dt << ", ^im_ibody_" << dt << ", ^im_iexit_" << dt << "\n"
        << "            ^im_ibody_" << dt << ":\n"
        << "              %kid_" << dt << " = spirv.IMul %ki_" << dt << ", %dilH : i32\n"
        << "              %h_cur_" << dt << " = spirv.IAdd %h_in, %kid_" << dt << " : i32\n"
        << "              %h_ok_" << dt << " = spirv.ULessThan %h_cur_" << dt << ", %height : i32\n"
        << "              %hw_off_" << dt << " = spirv.IMul %h_cur_" << dt << ", %width : i32\n"
        << "              %im_rbase_" << dt << " = spirv.IAdd %im_c_base, %hw_off_" << dt << " : i32\n"
        << "              spirv.Store \"Function\" %v_kj, %c0 : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^im_jhdr_" << dt << "\n"
        << "              ^im_jhdr_" << dt << ":\n"
        << "                %kj_" << dt << " = spirv.Load \"Function\" %v_kj : i32\n"
        << "                %kj_lt_" << dt << " = spirv.ULessThan %kj_" << dt << ", %kW : i32\n"
        << "                spirv.BranchConditional %kj_lt_" << dt << ", ^im_jbody_" << dt << ", ^im_jexit_" << dt << "\n"
        << "              ^im_jbody_" << dt << ":\n"
        << "                %kjd_" << dt << " = spirv.IMul %kj_" << dt << ", %dilW : i32\n"
        << "                %w_cur_" << dt << " = spirv.IAdd %w_in, %kjd_" << dt << " : i32\n"
        << "                %w_ok_" << dt << " = spirv.ULessThan %w_cur_" << dt << ", %width : i32\n"
        << "                %in_b_" << dt << " = spirv.LogicalAnd %h_ok_" << dt << ", %w_ok_" << dt << " : i1\n"
        << "                %cur_col_" << dt << " = spirv.Load \"Function\" %v_col_idx : i32\n"
        << "                spirv.Store \"Function\" " << v_tmp << ", " << z_val << " : " << elem_ty << "\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %in_b_" << dt << ", ^im_ld_" << dt << ", ^im_ld_end_" << dt << "\n"
        << "                ^im_ld_" << dt << ":\n"
        << "                  %im_i_" << dt << " = spirv.IAdd %im_rbase_" << dt << ", %w_cur_" << dt << " : i32\n"
        << "                  %p_in_" << dt << " = spirv.AccessChain " << b1 << "[%c0, %im_i_" << dt
        << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << elem_ty << ", StorageBuffer>\n"
        << "                  %v_in_" << dt << " = spirv.Load \"StorageBuffer\" %p_in_" << dt << " : " << elem_ty << "\n"
        << "                  spirv.Store \"Function\" " << v_tmp << ", %v_in_" << dt << " : " << elem_ty << "\n"
        << "                  spirv.Branch ^im_ld_end_" << dt << "\n"
        << "                ^im_ld_end_" << dt << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %v_out_" << dt << " = spirv.Load \"Function\" " << v_tmp << " : " << elem_ty << "\n"
        << "                %p_out_" << dt << " = spirv.AccessChain " << b0 << "[%c0, %cur_col_" << dt
        << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << elem_ty << ", StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %p_out_" << dt << ", %v_out_" << dt << " : " << elem_ty << "\n"
        << "                %next_col_" << dt << " = spirv.IAdd %cur_col_" << dt << ", %col_plane : i32\n"
        << "                spirv.Store \"Function\" %v_col_idx, %next_col_" << dt << " : i32\n"
        << "                spirv.Branch ^im_jcont_" << dt << "\n"
        << "              ^im_jcont_" << dt << ":\n"
        << "                %kjn_" << dt << " = spirv.IAdd %kj_" << dt << ", %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_kj, %kjn_" << dt << " : i32\n"
        << "                spirv.Branch ^im_jhdr_" << dt << "\n"
        << "              ^im_jexit_" << dt << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^im_icont_" << dt << "\n"
        << "            ^im_icont_" << dt << ":\n"
        << "              %kin_" << dt << " = spirv.IAdd %ki_" << dt << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_ki, %kin_" << dt << " : i32\n"
        << "              spirv.Branch ^im_ihdr_" << dt << "\n"
        << "            ^im_iexit_" << dt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^im_shape_done_" << dt << "\n"
        << "          ^im_shape_done_" << dt << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^im_path_f32, ^im_path_16\n"
      << "        ^im_path_f32:\n";
  emit_im2col_dtype("f32", true);
  out << "          spirv.Branch ^im_dt_done\n"
      << "        ^im_path_16:\n";
  emit_im2col_dtype("16", false);
  out << "          spirv.Branch ^im_dt_done\n"
      << "        ^im_dt_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^mode_end\n"
      // =========================================================================
      // Mode 1: col2im_kernel / col2im_batched_kernel (FP32 accumulation, 0 atomics,
      // hoisted dtype dispatch)
      // =========================================================================
      << "      ^do_col2im:\n"
      << "        %ibatch = spirv.UDiv %idx, %slice_items : i32\n"
      << "        %sidx = spirv.UMod %idx, %slice_items : i32\n"
      << "        %src_boff = spirv.IMul %ibatch, %src_bstride : i32\n"
      << "        %dst_boff = spirv.IMul %ibatch, %dst_bstride : i32\n"
      << "        %w_mod = spirv.UMod %sidx, %width : i32\n"
      << "        %w_im = spirv.IAdd %w_mod, %padW : i32\n"
      << "        %hw_div = spirv.UDiv %sidx, %width : i32\n"
      << "        %h_mod = spirv.UMod %hw_div, %height : i32\n"
      << "        %h_im = spirv.IAdd %h_mod, %padH : i32\n"
      << "        %c_im = spirv.UDiv %hw_div, %height : i32\n"
      << "        %kw_m1 = spirv.ISub %kW, %c1 : i32\n"
      << "        %kw_d = spirv.IMul %kw_m1, %dilW : i32\n"
      << "        %k_ext_w = spirv.IAdd %kw_d, %c1 : i32\n"
      << "        %kh_m1 = spirv.ISub %kH, %c1 : i32\n"
      << "        %kh_d = spirv.IMul %kh_m1, %dilH : i32\n"
      << "        %k_ext_h = spirv.IAdd %kh_d, %c1 : i32\n"
      << "        %w_lt = spirv.ULessThan %w_im, %k_ext_w : i32\n"
      << "        %w_sub = spirv.ISub %w_im, %k_ext_w : i32\n"
      << "        %w_sdiv = spirv.UDiv %w_sub, %strideW : i32\n"
      << "        %w_sraw = spirv.IAdd %w_sdiv, %c1 : i32\n"
      << "        %w_col_start = spirv.Select %w_lt, %c0, %w_sraw : i1, i32\n"
      << "        %w_ediv = spirv.UDiv %w_im, %strideW : i32\n"
      << "        %w_eraw = spirv.IAdd %w_ediv, %c1 : i32\n"
      << "        %w_elt = spirv.ULessThan %w_eraw, %width_col : i32\n"
      << "        %w_col_end = spirv.Select %w_elt, %w_eraw, %width_col : i1, i32\n"
      << "        %h_lt = spirv.ULessThan %h_im, %k_ext_h : i32\n"
      << "        %h_sub = spirv.ISub %h_im, %k_ext_h : i32\n"
      << "        %h_sdiv = spirv.UDiv %h_sub, %strideH : i32\n"
      << "        %h_sraw = spirv.IAdd %h_sdiv, %c1 : i32\n"
      << "        %h_col_start = spirv.Select %h_lt, %c0, %h_sraw : i1, i32\n"
      << "        %h_ediv = spirv.UDiv %h_im, %strideH : i32\n"
      << "        %h_eraw = spirv.IAdd %h_ediv, %c1 : i32\n"
      << "        %h_elt = spirv.ULessThan %h_eraw, %height_col : i32\n"
      << "        %h_col_end = spirv.Select %h_elt, %h_eraw, %height_col : i1, i32\n"
      << "        %cim_kh = spirv.IMul %c_im, %kH : i32\n"
      << "        %dst_el = spirv.IAdd %dst_boff, %sidx : i32\n";

  auto emit_col2im_dtype = [&](const std::string& dt, int dt_mode) {
    // dt_mode: 0 = f32, 1 = bf16, 2 = f16 (zero per-tap dtype branches!)
    out << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
        << "          spirv.Store \"Function\" %v_hc, %h_col_start : i32\n"
        << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^c2i_hhdr_" << dt << "\n"
        << "          ^c2i_hhdr_" << dt << ":\n"
        << "            %hc_" << dt << " = spirv.Load \"Function\" %v_hc : i32\n"
        << "            %hc_lt_" << dt << " = spirv.ULessThan %hc_" << dt << ", %h_col_end : i32\n"
        << "            spirv.BranchConditional %hc_lt_" << dt << ", ^c2i_hbody_" << dt << ", ^c2i_hexit_" << dt << "\n"
        << "          ^c2i_hbody_" << dt << ":\n"
        << "            %hc_s_" << dt << " = spirv.IMul %hc_" << dt << ", %strideH : i32\n"
        << "            %dh_" << dt << " = spirv.ISub %h_im, %hc_s_" << dt << " : i32\n"
        << "            %dh_rem_" << dt << " = spirv.UMod %dh_" << dt << ", %dilH : i32\n"
        << "            %dh_ok_" << dt << " = spirv.IEqual %dh_rem_" << dt << ", %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dh_ok_" << dt << ", ^c2i_dh_go_" << dt << ", ^c2i_dh_end_" << dt << "\n"
        << "            ^c2i_dh_go_" << dt << ":\n"
        << "              %h_k_" << dt << " = spirv.UDiv %dh_" << dt << ", %dilH : i32\n"
        << "              %c_hk_" << dt << " = spirv.IAdd %cim_kh, %h_k_" << dt << " : i32\n"
        << "              %c_hk_kw_" << dt << " = spirv.IMul %c_hk_" << dt << ", %kW : i32\n"
        << "              spirv.Store \"Function\" %v_wc, %w_col_start : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^c2i_whdr_" << dt << "\n"
        << "              ^c2i_whdr_" << dt << ":\n"
        << "                %wc_" << dt << " = spirv.Load \"Function\" %v_wc : i32\n"
        << "                %wc_lt_" << dt << " = spirv.ULessThan %wc_" << dt << ", %w_col_end : i32\n"
        << "                spirv.BranchConditional %wc_lt_" << dt << ", ^c2i_wbody_" << dt << ", ^c2i_wexit_" << dt << "\n"
        << "              ^c2i_wbody_" << dt << ":\n"
        << "                %wc_s_" << dt << " = spirv.IMul %wc_" << dt << ", %strideW : i32\n"
        << "                %dw_" << dt << " = spirv.ISub %w_im, %wc_s_" << dt << " : i32\n"
        << "                %dw_rem_" << dt << " = spirv.UMod %dw_" << dt << ", %dilW : i32\n"
        << "                %dw_ok_" << dt << " = spirv.IEqual %dw_rem_" << dt << ", %c0 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dw_ok_" << dt << ", ^c2i_dw_go_" << dt << ", ^c2i_dw_end_" << dt << "\n"
        << "                ^c2i_dw_go_" << dt << ":\n"
        << "                  %w_k_" << dt << " = spirv.UDiv %dw_" << dt << ", %dilW : i32\n"
        << "                  %ch_idx_" << dt << " = spirv.IAdd %c_hk_kw_" << dt << ", %w_k_" << dt << " : i32\n"
        << "                  %ch_h_" << dt << " = spirv.IMul %ch_idx_" << dt << ", %height_col : i32\n"
        << "                  %ch_hc_" << dt << " = spirv.IAdd %ch_h_" << dt << ", %hc_" << dt << " : i32\n"
        << "                  %ch_hw_" << dt << " = spirv.IMul %ch_hc_" << dt << ", %width_col : i32\n"
        << "                  %col_local_" << dt << " = spirv.IAdd %ch_hw_" << dt << ", %wc_" << dt << " : i32\n"
        << "                  %col_el_" << dt << " = spirv.IAdd %src_boff, %col_local_" << dt << " : i32\n";
    if (dt_mode == 0) {
      out << "                  %p_c_" << dt << " = spirv.AccessChain %b1_f32[%c0, %col_el_" << dt << "] : " << sbF32
          << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "                  %ld_v_" << dt << " = spirv.Load \"StorageBuffer\" %p_c_" << dt << " : f32\n";
    } else if (dt_mode == 1) {
      out << "                  %p_c_" << dt << " = spirv.AccessChain %b1_i16[%c0, %col_el_" << dt << "] : " << sbI16
          << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "                  %v_c16_" << dt << " = spirv.Load \"StorageBuffer\" %p_c_" << dt << " : i16\n"
          << "                  %cu32_" << dt << " = spirv.UConvert %v_c16_" << dt << " : i16 to i32\n"
          << "                  %csh_" << dt << " = spirv.ShiftLeftLogical %cu32_" << dt << ", %c16 : i32, i32\n"
          << "                  %ld_v_" << dt << " = spirv.Bitcast %csh_" << dt << " : i32 to f32\n";
    } else {
      out << "                  %p_c_" << dt << " = spirv.AccessChain %b1_i16[%c0, %col_el_" << dt << "] : " << sbI16
          << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "                  %v_c16_" << dt << " = spirv.Load \"StorageBuffer\" %p_c_" << dt << " : i16\n"
          << "                  %chf16_" << dt << " = spirv.Bitcast %v_c16_" << dt << " : i16 to f16\n"
          << "                  %ld_v_" << dt << " = spirv.FConvert %chf16_" << dt << " : f16 to f32\n";
    }
    out << "                  %acc_cur_" << dt << " = spirv.Load \"Function\" %v_acc : f32\n"
        << "                  %acc_nxt_" << dt << " = spirv.FAdd %acc_cur_" << dt << ", %ld_v_" << dt << " : f32\n"
        << "                  spirv.Store \"Function\" %v_acc, %acc_nxt_" << dt << " : f32\n"
        << "                  spirv.Branch ^c2i_dw_end_" << dt << "\n"
        << "                ^c2i_dw_end_" << dt << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^c2i_wcont_" << dt << "\n"
        << "              ^c2i_wcont_" << dt << ":\n"
        << "                %wcn_" << dt << " = spirv.IAdd %wc_" << dt << ", %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_wc, %wcn_" << dt << " : i32\n"
        << "                spirv.Branch ^c2i_whdr_" << dt << "\n"
        << "              ^c2i_wexit_" << dt << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^c2i_dh_end_" << dt << "\n"
        << "            ^c2i_dh_end_" << dt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^c2i_hcont_" << dt << "\n"
        << "          ^c2i_hcont_" << dt << ":\n"
        << "            %hcn_" << dt << " = spirv.IAdd %hc_" << dt << ", %c1 : i32\n"
        << "            spirv.Store \"Function\" %v_hc, %hcn_" << dt << " : i32\n"
        << "            spirv.Branch ^c2i_hhdr_" << dt << "\n"
        << "          ^c2i_hexit_" << dt << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %acc_fin_" << dt << " = spirv.Load \"Function\" %v_acc : f32\n";
    if (dt_mode == 0) {
      out << "          %pd32_" << dt << " = spirv.AccessChain %b0_f32[%c0, %dst_el] : " << sbF32
          << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "          spirv.Store \"StorageBuffer\" %pd32_" << dt << ", %acc_fin_" << dt << " : f32\n";
    } else if (dt_mode == 1) {
      out << "          %pd16_" << dt << " = spirv.AccessChain %b0_i16[%c0, %dst_el] : " << sbI16
          << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "          %sb_bits = spirv.Bitcast %acc_fin_" << dt << " : f32 to i32\n"
          << "          %sb_sh = spirv.ShiftRightLogical %sb_bits, %c16 : i32, i32\n"
          << "          %sb_lsb = spirv.BitwiseAnd %sb_sh, %c1 : i32\n"
          << "          %sb_bias = spirv.IAdd %sb_lsb, %c_7fff : i32\n"
          << "          %sb_sum = spirv.IAdd %sb_bits, %sb_bias : i32\n"
          << "          %sb_rnd = spirv.ShiftRightLogical %sb_sum, %c16 : i32, i32\n"
          << "          %sb_i16 = spirv.UConvert %sb_rnd : i32 to i16\n"
          << "          spirv.Store \"StorageBuffer\" %pd16_" << dt << ", %sb_i16 : i16\n";
    } else {
      out << "          %pd16_" << dt << " = spirv.AccessChain %b0_i16[%c0, %dst_el] : " << sbI16
          << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "          %shf = spirv.FConvert %acc_fin_" << dt << " : f32 to f16\n"
          << "          %sh_i16 = spirv.Bitcast %shf : f16 to i16\n"
          << "          spirv.Store \"StorageBuffer\" %pd16_" << dt << ", %sh_i16 : i16\n";
    }
  };

  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^c2i_f32, ^c2i_16\n"
      << "        ^c2i_f32:\n";
  emit_col2im_dtype("f32", 0);
  out << "          spirv.Branch ^c2i_dt_done\n"
      << "        ^c2i_16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^c2i_bf16, ^c2i_f16\n"
      << "          ^c2i_bf16:\n";
  emit_col2im_dtype("bf16", 1);
  out << "            spirv.Branch ^c2i_16_done\n"
      << "          ^c2i_f16:\n";
  emit_col2im_dtype("f16", 2);
  out << "            spirv.Branch ^c2i_16_done\n"
      << "          ^c2i_16_done:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^c2i_dt_done\n"
      << "        ^c2i_dt_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^mode_end\n"
      << "      ^mode_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg1_f32";
  for (std::size_t i = 0U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_general_batchnorm_spirv_mlir(const compiler::Kernel& kernel) {
  // Direct SPIR-V 1.6 Multi-Mode BatchNorm (NCHW / 2D NC) for f32 / bf16 / f16:
  //   LocalSize = (128, 1, 1), @shRed = 8 x f32 (32 B LDS).
  //   16-Param ABI (11 BufferU32 + 5 ScalarU32):
  //     arg0..arg3 (Write): dst0, dst1, dst2, dst3 (dst2/dst3 read-modify-write in mode 0)
  //     arg4..arg10 (Read): src_x, src_dy, src_mean, src_invstd_or_var, src_weight,
  //                         src_bias_or_sumdy, src_sumdy_xmu
  //     arg11..15 (ScalarU32): flags, pack_nc ((N<<16)|(C&0xFFFF)), S (H*W), eps_bits, momentum_bits
  //   Modes (flags bits[3:2]):
  //     0: collect_stats (grid_x=C, 2-pass FP32 mean/var, Wave32 + 32B LDS)
  //     1: transform_input (grid_x=ceil(N*C*S/128), 0 LDS)
  //     2: bwd_reduce (grid_x=C, Wave32 + 32B LDS)
  //     3: bwd_elemt (grid_x=ceil(N*C*S/128), 0 LDS)
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
  const char* const wgRed = "!spirv.ptr<!spirv.array<8 x f32>, Workgroup>";
  const char* const pWgF32 = "!spirv.ptr<f32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shRed : " << wgRed << "\n";
  for (std::size_t i = 0U; i < 11U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ") : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI16 << "\n";
  }
  for (std::size_t i = 11U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_acc0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_acc1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_gam = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_bet = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_dx = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %lane0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n";
  for (std::size_t i = 0U; i < 11U; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << sbF32 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << " : " << sbI16 << "\n";
  }
  const char* const s_names[5] = {"flags", "pack_nc", "S", "eps_bits", "momentum_bits"};
  for (std::size_t si = 0U; si < 5U; ++si) {
    const std::size_t ai = 11U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << sbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  auto emit_load_typed = [&](const std::string& pfx, const char* bf32, const char* bi16,
                             const std::string& idx_ssa, const char* use_f32_ssa,
                             const std::string& out_ssa) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional " << use_f32_ssa << ", ^ld32_" << pfx << ", ^ld16_" << pfx << "\n"
        << "          ^ld32_" << pfx << ":\n"
        << "            %lp32_" << pfx << " = spirv.AccessChain " << bf32 << "[%c0, " << idx_ssa
        << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            %lv32_" << pfx << " = spirv.Load \"StorageBuffer\" %lp32_" << pfx << " : f32\n"
        << "            spirv.Store \"Function\" %v_ld, %lv32_" << pfx << " : f32\n"
        << "            spirv.Branch ^ldd_" << pfx << "\n"
        << "          ^ld16_" << pfx << ":\n"
        << "            %lp16_" << pfx << " = spirv.AccessChain " << bi16 << "[%c0, " << idx_ssa
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %lr16_" << pfx << " = spirv.Load \"StorageBuffer\" %lp16_" << pfx << " : i16\n"
        << "            %lu32_" << pfx << " = spirv.UConvert %lr16_" << pfx << " : i16 to i32\n"
        << "            %lbfi_" << pfx << " = spirv.ShiftLeftLogical %lu32_" << pfx << ", %c16 : i32, i32\n"
        << "            %lbff_" << pfx << " = spirv.Bitcast %lbfi_" << pfx << " : i32 to f32\n"
        << "            %lf16_" << pfx << " = spirv.Bitcast %lr16_" << pfx << " : i16 to f16\n"
        << "            %lf32_" << pfx << " = spirv.FConvert %lf16_" << pfx << " : f16 to f32\n"
        << "            %lsel_" << pfx << " = spirv.Select %dt_bf, %lbff_" << pfx << ", %lf32_" << pfx << " : i1, f32\n"
        << "            spirv.Store \"Function\" %v_ld, %lsel_" << pfx << " : f32\n"
        << "            spirv.Branch ^ldd_" << pfx << "\n"
        << "          ^ldd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          " << out_ssa << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  auto emit_store_typed = [&](const std::string& pfx, const char* bf32, const char* bi16,
                              const std::string& idx_ssa, const std::string& val_ssa,
                              const char* use_f32_ssa) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional " << use_f32_ssa << ", ^st32_" << pfx << ", ^st16_" << pfx << "\n"
        << "          ^st32_" << pfx << ":\n"
        << "            %sp32_" << pfx << " = spirv.AccessChain " << bf32 << "[%c0, " << idx_ssa
        << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp32_" << pfx << ", " << val_ssa << " : f32\n"
        << "            spirv.Branch ^std_" << pfx << "\n"
        << "          ^st16_" << pfx << ":\n"
        << "            %sp16_" << pfx << " = spirv.AccessChain " << bi16 << "[%c0, " << idx_ssa
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %sbit_" << pfx << " = spirv.Bitcast " << val_ssa << " : f32 to i32\n"
        << "            %ssh_" << pfx << " = spirv.ShiftRightLogical %sbit_" << pfx << ", %c16 : i32, i32\n"
        << "            %slsb_" << pfx << " = spirv.BitwiseAnd %ssh_" << pfx << ", %c1 : i32\n"
        << "            %sbia_" << pfx << " = spirv.IAdd %slsb_" << pfx << ", %c_7fff : i32\n"
        << "            %ssum_" << pfx << " = spirv.IAdd %sbit_" << pfx << ", %sbia_" << pfx << " : i32\n"
        << "            %srnd_" << pfx << " = spirv.ShiftRightLogical %ssum_" << pfx << ", %c16 : i32, i32\n"
        << "            %sbf_" << pfx << " = spirv.UConvert %srnd_" << pfx << " : i32 to i16\n"
        << "            %sfh_" << pfx << " = spirv.FConvert " << val_ssa << " : f32 to f16\n"
        << "            %sf16_" << pfx << " = spirv.Bitcast %sfh_" << pfx << " : f16 to i16\n"
        << "            %so16_" << pfx << " = spirv.Select %dt_bf, %sbf_" << pfx << ", %sf16_" << pfx << " : i1, i16\n"
        << "            spirv.Store \"StorageBuffer\" %sp16_" << pfx << ", %so16_" << pfx << " : i16\n"
        << "            spirv.Branch ^std_" << pfx << "\n"
        << "          ^std_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  auto emit_wave_sum = [&](const std::string& pfx, const std::string& in_ssa,
                           const std::string& out_ssa) {
    out << "          %ws16_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_ssa << ", %c16 : f32, i32\n"
        << "          %wa16_" << pfx << " = spirv.FAdd " << in_ssa << ", %ws16_" << pfx << " : f32\n"
        << "          %ws8_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> %wa16_" << pfx << ", %c8 : f32, i32\n"
        << "          %wa8_" << pfx << " = spirv.FAdd %wa16_" << pfx << ", %ws8_" << pfx << " : f32\n"
        << "          %ws4_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> %wa8_" << pfx << ", %c4 : f32, i32\n"
        << "          %wa4_" << pfx << " = spirv.FAdd %wa8_" << pfx << ", %ws4_" << pfx << " : f32\n"
        << "          %ws2_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> %wa4_" << pfx << ", %c2 : f32, i32\n"
        << "          %wa2_" << pfx << " = spirv.FAdd %wa4_" << pfx << ", %ws2_" << pfx << " : f32\n"
        << "          %ws1_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> %wa2_" << pfx << ", %c1 : f32, i32\n"
        << "          " << out_ssa << " = spirv.FAdd %wa2_" << pfx << ", %ws1_" << pfx << " : f32\n";
  };

  auto emit_shred_sum4 = [&](const std::string& pfx, int base_slot, const std::string& out_ssa) {
    for (int i = 0; i < 4; ++i) {
      out << "          %rc_" << pfx << "_" << i << " = spirv.Constant " << (base_slot + i) << " : i32\n"
          << "          %rp_" << pfx << "_" << i << " = spirv.AccessChain %shRed[%rc_" << pfx << "_" << i << "] : "
          << wgRed << ", i32 -> " << pWgF32 << "\n"
          << "          %rv_" << pfx << "_" << i << " = spirv.Load \"Workgroup\" %rp_" << pfx << "_" << i << " : f32\n";
    }
    out << "          %rs01_" << pfx << " = spirv.FAdd %rv_" << pfx << "_0, %rv_" << pfx << "_1 : f32\n"
        << "          %rs23_" << pfx << " = spirv.FAdd %rv_" << pfx << "_2, %rv_" << pfx << "_3 : f32\n"
        << "          " << out_ssa << " = spirv.FAdd %rs01_" << pfx << ", %rs23_" << pfx << " : f32\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %md_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %mode = spirv.BitwiseAnd %md_sh, %c3 : i32\n"
      << "    %hw_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %hw_b = spirv.BitwiseAnd %hw_sh, %c1 : i32\n"
      << "    %has_weight = spirv.INotEqual %hw_b, %c0 : i32\n"
      << "    %hb_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %hb_b = spirv.BitwiseAnd %hb_sh, %c1 : i32\n"
      << "    %has_bias = spirv.INotEqual %hb_b, %c0 : i32\n"
      << "    %ev_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %ev_b = spirv.BitwiseAnd %ev_sh, %c1 : i32\n"
      << "    %is_eval_or_track = spirv.INotEqual %ev_b, %c0 : i32\n"
      << "    %af_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %af_b = spirv.BitwiseAnd %af_sh, %c1 : i32\n"
      << "    %affine_is_f32 = spirv.INotEqual %af_b, %c0 : i32\n"
      << "    %sv_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %sv_b = spirv.BitwiseAnd %sv_sh, %c1 : i32\n"
      << "    %has_save_or_train = spirv.INotEqual %sv_b, %c0 : i32\n"
      << "    %rn_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "    %rn_b = spirv.BitwiseAnd %rn_sh, %c1 : i32\n"
      << "    %running_is_f32 = spirv.INotEqual %rn_b, %c0 : i32\n"
      << "    %bs_sh = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "    %bs_b = spirv.BitwiseAnd %bs_sh, %c1 : i32\n"
      << "    %use_bessel = spirv.INotEqual %bs_b, %c0 : i32\n"
      << "    %aff_f32 = spirv.LogicalOr %dt_f32, %affine_is_f32 : i1\n"
      << "    %run_f32 = spirv.LogicalOr %dt_f32, %running_is_f32 : i1\n"
      << "    %not_eval = spirv.LogicalNot %is_eval_or_track : i1\n"
      << "    %m1_stat_f32 = spirv.LogicalOr %not_eval, %run_f32 : i1\n"
      << "    %N = spirv.ShiftRightLogical %pack_nc, %c16 : i32, i32\n"
      << "    %C = spirv.BitwiseAnd %pack_nc, %c_ffff : i32\n"
      << "    %M = spirv.IMul %N, %S : i32\n"
      << "    %cs = spirv.IMul %C, %S : i32\n"
      << "    %total_elems = spirv.IMul %N, %cs : i32\n"
      << "    %S_z = spirv.IEqual %S, %c0 : i32\n"
      << "    %S_safe = spirv.Select %S_z, %c1, %S : i1, i32\n"
      << "    %C_z = spirv.IEqual %C, %c0 : i32\n"
      << "    %C_safe = spirv.Select %C_z, %c1, %C : i1, i32\n"
      << "    %M_gt0 = spirv.UGreaterThan %M, %c0 : i32\n"
      << "    %M_safe = spirv.Select %M_gt0, %M, %c1 : i1, i32\n"
      << "    %Mf = spirv.ConvertUToF %M_safe : i32 to f32\n"
      << "    %M_gt1 = spirv.UGreaterThan %M, %c1 : i32\n"
      << "    %Mm1_raw = spirv.ISub %M, %c1 : i32\n"
      << "    %Mm1_safe = spirv.Select %M_gt1, %Mm1_raw, %c1 : i1, i32\n"
      << "    %Mm1f = spirv.ConvertUToF %Mm1_safe : i32 to f32\n"
      << "    %eps = spirv.Bitcast %eps_bits : i32 to f32\n"
      << "    %momentum = spirv.Bitcast %momentum_bits : i32 to f32\n"
      << "    %mode_lt2 = spirv.ULessThan %mode, %c2 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %mode_lt2, ^m01, ^m23\n"
      << "    ^m01:\n"
      << "      %is_m0 = spirv.IEqual %mode, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_m0, ^mode0, ^mode1\n"
      // =========================================================================
      // Mode 0: collect_stats (grid_x = C, c = wid, two-pass FP32 mean/variance)
      // =========================================================================
      << "      ^mode0:\n"
      << "        %m0_cok = spirv.ULessThan %wid, %C : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %m0_cok, ^m0_go, ^m0_end\n"
      << "        ^m0_go:\n"
      << "          %m0_cs = spirv.IMul %wid, %S : i32\n"
      << "          spirv.Store \"Function\" %v_acc0, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^m0_p1h\n"
      << "          ^m0_p1h:\n"
      << "            %m0k1 = spirv.Load \"Function\" %v_k : i32\n"
      << "            %m0l1 = spirv.ULessThan %m0k1, %M : i32\n"
      << "            spirv.BranchConditional %m0l1, ^m0_p1b, ^m0_p1e\n"
      << "          ^m0_p1b:\n"
      << "            %m0n1 = spirv.UDiv %m0k1, %S_safe : i32\n"
      << "            %m0ns1 = spirv.IMul %m0n1, %S : i32\n"
      << "            %m0s1 = spirv.ISub %m0k1, %m0ns1 : i32\n"
      << "            %m0nb1 = spirv.IMul %m0n1, %cs : i32\n"
      << "            %m0nc1 = spirv.IAdd %m0nb1, %m0_cs : i32\n"
      << "            %m0i1 = spirv.IAdd %m0nc1, %m0s1 : i32\n";
  emit_load_typed("m0p1", "%b4_f32", "%b4_i16", "%m0i1", "%dt_f32", "%m0x1");
  out << "            %m0a1 = spirv.Load \"Function\" %v_acc0 : f32\n"
      << "            %m0an1 = spirv.FAdd %m0a1, %m0x1 : f32\n"
      << "            spirv.Store \"Function\" %v_acc0, %m0an1 : f32\n"
      << "            spirv.Branch ^m0_p1c\n"
      << "          ^m0_p1c:\n"
      << "            %m0k1n = spirv.IAdd %m0k1, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %m0k1n : i32\n"
      << "            spirv.Branch ^m0_p1h\n"
      << "          ^m0_p1e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %m0_s0 = spirv.Load \"Function\" %v_acc0 : f32\n";
  emit_wave_sum("m0p1", "%m0_s0", "%m0_ws1");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %lane0, ^m0_w1, ^m0_w1e\n"
      << "          ^m0_w1:\n"
      << "            %m0_rp1 = spirv.AccessChain %shRed[%warp] : " << wgRed << ", i32 -> " << pWgF32 << "\n"
      << "            spirv.Store \"Workgroup\" %m0_rp1, %m0_ws1 : f32\n"
      << "            spirv.Branch ^m0_w1e\n"
      << "          ^m0_w1e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  emit_shred_sum4("m0p1", 0, "%m0_totsum");
  out << "          %m0_mraw = spirv.FDiv %m0_totsum, %Mf : f32\n"
      << "          %m0_mean = spirv.Select %M_gt0, %m0_mraw, %z_f : i1, f32\n"
      << "          spirv.Store \"Function\" %v_acc1, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^m0_p2h\n"
      << "          ^m0_p2h:\n"
      << "            %m0k2 = spirv.Load \"Function\" %v_k : i32\n"
      << "            %m0l2 = spirv.ULessThan %m0k2, %M : i32\n"
      << "            spirv.BranchConditional %m0l2, ^m0_p2b, ^m0_p2e\n"
      << "          ^m0_p2b:\n"
      << "            %m0n2 = spirv.UDiv %m0k2, %S_safe : i32\n"
      << "            %m0ns2 = spirv.IMul %m0n2, %S : i32\n"
      << "            %m0s2 = spirv.ISub %m0k2, %m0ns2 : i32\n"
      << "            %m0nb2 = spirv.IMul %m0n2, %cs : i32\n"
      << "            %m0nc2 = spirv.IAdd %m0nb2, %m0_cs : i32\n"
      << "            %m0i2 = spirv.IAdd %m0nc2, %m0s2 : i32\n";
  emit_load_typed("m0p2", "%b4_f32", "%b4_i16", "%m0i2", "%dt_f32", "%m0x2");
  out << "            %m0df = spirv.FSub %m0x2, %m0_mean : f32\n"
      << "            %m0sq = spirv.FMul %m0df, %m0df : f32\n"
      << "            %m0a2 = spirv.Load \"Function\" %v_acc1 : f32\n"
      << "            %m0an2 = spirv.FAdd %m0a2, %m0sq : f32\n"
      << "            spirv.Store \"Function\" %v_acc1, %m0an2 : f32\n"
      << "            spirv.Branch ^m0_p2c\n"
      << "          ^m0_p2c:\n"
      << "            %m0k2n = spirv.IAdd %m0k2, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %m0k2n : i32\n"
      << "            spirv.Branch ^m0_p2h\n"
      << "          ^m0_p2e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %m0_s1 = spirv.Load \"Function\" %v_acc1 : f32\n";
  emit_wave_sum("m0p2", "%m0_s1", "%m0_ws2");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %lane0, ^m0_w2, ^m0_w2e\n"
      << "          ^m0_w2:\n"
      << "            %m0_wslot = spirv.IAdd %warp, %c4 : i32\n"
      << "            %m0_rp2 = spirv.AccessChain %shRed[%m0_wslot] : " << wgRed << ", i32 -> " << pWgF32 << "\n"
      << "            spirv.Store \"Workgroup\" %m0_rp2, %m0_ws2 : f32\n"
      << "            spirv.Branch ^m0_w2e\n"
      << "          ^m0_w2e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %tid0, ^m0_fin, ^m0_fine\n"
      << "          ^m0_fin:\n";
  emit_shred_sum4("m0p2", 4, "%m0_totsq");
  out << "            %m0_vraw = spirv.FDiv %m0_totsq, %Mf : f32\n"
      << "            %m0_var = spirv.Select %M_gt0, %m0_vraw, %z_f : i1, f32\n"
      << "            %m0_veps = spirv.FAdd %m0_var, %eps : f32\n"
      << "            %m0_std = spirv.GL.Sqrt %m0_veps : f32\n"
      << "            %m0_invstd = spirv.FDiv %one_f, %m0_std : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %has_save_or_train, ^m0_sv, ^m0_sve\n"
      << "            ^m0_sv:\n"
      << "              %m0_p0 = spirv.AccessChain %b0_f32[%c0, %wid] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %m0_p0, %m0_mean : f32\n"
      << "              %m0_p1 = spirv.AccessChain %b1_f32[%c0, %wid] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %m0_p1, %m0_invstd : f32\n"
      << "              spirv.Branch ^m0_sve\n"
      << "            ^m0_sve:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_eval_or_track, ^m0_tr, ^m0_tre\n"
      << "            ^m0_tr:\n"
      << "              %m0_omm = spirv.FSub %one_f, %momentum : f32\n";
  emit_load_typed("m0rm", "%b2_f32", "%b2_i16", "%wid", "%run_f32", "%m0_rm_old");
  out << "              %m0_rm0 = spirv.FMul %m0_omm, %m0_rm_old : f32\n"
      << "              %m0_rm1 = spirv.FMul %momentum, %m0_mean : f32\n"
      << "              %m0_rm_new = spirv.FAdd %m0_rm0, %m0_rm1 : f32\n";
  emit_store_typed("m0rm", "%b2_f32", "%b2_i16", "%wid", "%m0_rm_new", "%run_f32");
  out << "              %m0_dob = spirv.LogicalAnd %use_bessel, %M_gt1 : i1\n"
      << "              %m0_vb = spirv.FDiv %m0_totsq, %Mm1f : f32\n"
      << "              %m0_vupd = spirv.Select %m0_dob, %m0_vb, %m0_var : i1, f32\n";
  emit_load_typed("m0rv", "%b3_f32", "%b3_i16", "%wid", "%run_f32", "%m0_rv_old");
  out << "              %m0_rv0 = spirv.FMul %m0_omm, %m0_rv_old : f32\n"
      << "              %m0_rv1 = spirv.FMul %momentum, %m0_vupd : f32\n"
      << "              %m0_rv_new = spirv.FAdd %m0_rv0, %m0_rv1 : f32\n";
  emit_store_typed("m0rv", "%b3_f32", "%b3_i16", "%wid", "%m0_rv_new", "%run_f32");
  out << "              spirv.Branch ^m0_tre\n"
      << "            ^m0_tre:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m0_fine\n"
      << "          ^m0_fine:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m0_end\n"
      << "        ^m0_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m01_d\n"
      // =========================================================================
      // Mode 1: transform_input (grid_x = ceil(N*C*S/128), 0 LDS)
      // =========================================================================
      << "      ^mode1:\n"
      << "        %m1_ok = spirv.ULessThan %gidx, %total_elems : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %m1_ok, ^m1_go, ^m1_end\n"
      << "        ^m1_go:\n"
      << "          %m1_q = spirv.UDiv %gidx, %S_safe : i32\n"
      << "          %m1_c = spirv.UMod %m1_q, %C_safe : i32\n";
  emit_load_typed("m1x", "%b4_f32", "%b4_i16", "%gidx", "%dt_f32", "%m1_x");
  emit_load_typed("m1m", "%b6_f32", "%b6_i16", "%m1_c", "%m1_stat_f32", "%m1_mean");
  emit_load_typed("m1s", "%b7_f32", "%b7_i16", "%m1_c", "%m1_stat_f32", "%m1_s7");
  out << "          %m1_veps = spirv.FAdd %m1_s7, %eps : f32\n"
      << "          %m1_std = spirv.GL.Sqrt %m1_veps : f32\n"
      << "          %m1_invev = spirv.FDiv %one_f, %m1_std : f32\n"
      << "          %m1_invstd = spirv.Select %is_eval_or_track, %m1_invev, %m1_s7 : i1, f32\n"
      << "          spirv.Store \"Function\" %v_gam, %one_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_weight, ^m1_gw, ^m1_gwe\n"
      << "          ^m1_gw:\n";
  emit_load_typed("m1w", "%b8_f32", "%b8_i16", "%m1_c", "%aff_f32", "%m1_wv");
  out << "            spirv.Store \"Function\" %v_gam, %m1_wv : f32\n"
      << "            spirv.Branch ^m1_gwe\n"
      << "          ^m1_gwe:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Store \"Function\" %v_bet, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_bias, ^m1_gb, ^m1_gbe\n"
      << "          ^m1_gb:\n";
  emit_load_typed("m1b", "%b9_f32", "%b9_i16", "%m1_c", "%aff_f32", "%m1_bv");
  out << "            spirv.Store \"Function\" %v_bet, %m1_bv : f32\n"
      << "            spirv.Branch ^m1_gbe\n"
      << "          ^m1_gbe:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %m1_gam = spirv.Load \"Function\" %v_gam : f32\n"
      << "          %m1_bet = spirv.Load \"Function\" %v_bet : f32\n"
      << "          %m1_xm = spirv.FSub %m1_x, %m1_mean : f32\n"
      << "          %m1_xn = spirv.FMul %m1_xm, %m1_invstd : f32\n"
      << "          %m1_xg = spirv.FMul %m1_xn, %m1_gam : f32\n"
      << "          %m1_y = spirv.FAdd %m1_xg, %m1_bet : f32\n";
  emit_store_typed("m1y", "%b0_f32", "%b0_i16", "%gidx", "%m1_y", "%dt_f32");
  out << "          spirv.Branch ^m1_end\n"
      << "        ^m1_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m01_d\n"
      << "      ^m01_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^m_all_d\n"
      << "    ^m23:\n"
      << "      %is_m2 = spirv.IEqual %mode, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_m2, ^mode2, ^mode3\n"
      // =========================================================================
      // Mode 2: bwd_reduce (grid_x = C, c = wid, Wave32 + 32 B LDS)
      // =========================================================================
      << "      ^mode2:\n"
      << "        %m2_cok = spirv.ULessThan %wid, %C : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %m2_cok, ^m2_go, ^m2_end\n"
      << "        ^m2_go:\n"
      << "          %m2_cs = spirv.IMul %wid, %S : i32\n"
      << "          %m2_mp = spirv.AccessChain %b6_f32[%c0, %wid] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %m2_mean = spirv.Load \"StorageBuffer\" %m2_mp : f32\n"
      << "          %m2_ip = spirv.AccessChain %b7_f32[%c0, %wid] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %m2_invstd = spirv.Load \"StorageBuffer\" %m2_ip : f32\n"
      << "          spirv.Store \"Function\" %v_acc0, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_acc1, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^m2_lh\n"
      << "          ^m2_lh:\n"
      << "            %m2k = spirv.Load \"Function\" %v_k : i32\n"
      << "            %m2lt = spirv.ULessThan %m2k, %M : i32\n"
      << "            spirv.BranchConditional %m2lt, ^m2_lb, ^m2_le\n"
      << "          ^m2_lb:\n"
      << "            %m2n = spirv.UDiv %m2k, %S_safe : i32\n"
      << "            %m2ns = spirv.IMul %m2n, %S : i32\n"
      << "            %m2s = spirv.ISub %m2k, %m2ns : i32\n"
      << "            %m2nb = spirv.IMul %m2n, %cs : i32\n"
      << "            %m2nc = spirv.IAdd %m2nb, %m2_cs : i32\n"
      << "            %m2i = spirv.IAdd %m2nc, %m2s : i32\n";
  emit_load_typed("m2x", "%b4_f32", "%b4_i16", "%m2i", "%dt_f32", "%m2_x");
  emit_load_typed("m2dy", "%b5_f32", "%b5_i16", "%m2i", "%dt_f32", "%m2_dy");
  out << "            %m2_xm = spirv.FSub %m2_x, %m2_mean : f32\n"
      << "            %m2_a0 = spirv.Load \"Function\" %v_acc0 : f32\n"
      << "            %m2_a0n = spirv.FAdd %m2_a0, %m2_dy : f32\n"
      << "            spirv.Store \"Function\" %v_acc0, %m2_a0n : f32\n"
      << "            %m2_a1 = spirv.Load \"Function\" %v_acc1 : f32\n"
      << "            %m2_a1n = spirv.GL.Fma %m2_dy, %m2_xm, %m2_a1 : f32\n"
      << "            spirv.Store \"Function\" %v_acc1, %m2_a1n : f32\n"
      << "            spirv.Branch ^m2_lc\n"
      << "          ^m2_lc:\n"
      << "            %m2kn = spirv.IAdd %m2k, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %m2kn : i32\n"
      << "            spirv.Branch ^m2_lh\n"
      << "          ^m2_le:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %m2_s0 = spirv.Load \"Function\" %v_acc0 : f32\n"
      << "          %m2_s1 = spirv.Load \"Function\" %v_acc1 : f32\n";
  emit_wave_sum("m2a0", "%m2_s0", "%m2_w0");
  emit_wave_sum("m2a1", "%m2_s1", "%m2_w1");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %lane0, ^m2_ws, ^m2_wse\n"
      << "          ^m2_ws:\n"
      << "            %m2_rp0 = spirv.AccessChain %shRed[%warp] : " << wgRed << ", i32 -> " << pWgF32 << "\n"
      << "            spirv.Store \"Workgroup\" %m2_rp0, %m2_w0 : f32\n"
      << "            %m2_sl1 = spirv.IAdd %warp, %c4 : i32\n"
      << "            %m2_rp1 = spirv.AccessChain %shRed[%m2_sl1] : " << wgRed << ", i32 -> " << pWgF32 << "\n"
      << "            spirv.Store \"Workgroup\" %m2_rp1, %m2_w1 : f32\n"
      << "            spirv.Branch ^m2_wse\n"
      << "          ^m2_wse:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %tid0, ^m2_fin, ^m2_fine\n"
      << "          ^m2_fin:\n";
  emit_shred_sum4("m2a0", 0, "%m2_sumdy");
  emit_shred_sum4("m2a1", 4, "%m2_sumdyx");
  out << "            %m2_p0 = spirv.AccessChain %b0_f32[%c0, %wid] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %m2_p0, %m2_sumdy : f32\n"
      << "            %m2_p1 = spirv.AccessChain %b1_f32[%c0, %wid] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %m2_p1, %m2_sumdyx : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %has_weight, ^m2_dw, ^m2_dwe\n"
      << "            ^m2_dw:\n"
      << "              %m2_dwv = spirv.FMul %m2_sumdyx, %m2_invstd : f32\n";
  emit_store_typed("m2dw", "%b2_f32", "%b2_i16", "%wid", "%m2_dwv", "%aff_f32");
  out << "              spirv.Branch ^m2_dwe\n"
      << "            ^m2_dwe:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %has_bias, ^m2_db, ^m2_dbe\n"
      << "            ^m2_db:\n";
  emit_store_typed("m2db", "%b3_f32", "%b3_i16", "%wid", "%m2_sumdy", "%aff_f32");
  out << "              spirv.Branch ^m2_dbe\n"
      << "            ^m2_dbe:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m2_fine\n"
      << "          ^m2_fine:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m2_end\n"
      << "        ^m2_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m23_d\n"
      // =========================================================================
      // Mode 3: bwd_elemt (grid_x = ceil(N*C*S/128), 0 LDS)
      // =========================================================================
      << "      ^mode3:\n"
      << "        %m3_ok = spirv.ULessThan %gidx, %total_elems : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %m3_ok, ^m3_go, ^m3_end\n"
      << "        ^m3_go:\n"
      << "          %m3_q = spirv.UDiv %gidx, %S_safe : i32\n"
      << "          %m3_c = spirv.UMod %m3_q, %C_safe : i32\n";
  emit_load_typed("m3x", "%b4_f32", "%b4_i16", "%gidx", "%dt_f32", "%m3_x");
  emit_load_typed("m3dy", "%b5_f32", "%b5_i16", "%gidx", "%dt_f32", "%m3_dy");
  out << "          %m3_mp = spirv.AccessChain %b6_f32[%c0, %m3_c] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %m3_mean = spirv.Load \"StorageBuffer\" %m3_mp : f32\n"
      << "          %m3_ip = spirv.AccessChain %b7_f32[%c0, %m3_c] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %m3_invstd = spirv.Load \"StorageBuffer\" %m3_ip : f32\n"
      << "          spirv.Store \"Function\" %v_gam, %one_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_weight, ^m3_gw, ^m3_gwe\n"
      << "          ^m3_gw:\n";
  emit_load_typed("m3w", "%b8_f32", "%b8_i16", "%m3_c", "%aff_f32", "%m3_wv");
  out << "            spirv.Store \"Function\" %v_gam, %m3_wv : f32\n"
      << "            spirv.Branch ^m3_gwe\n"
      << "          ^m3_gwe:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %m3_gam = spirv.Load \"Function\" %v_gam : f32\n"
      << "          %m3_sc = spirv.FMul %m3_gam, %m3_invstd : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_save_or_train, ^m3_tr, ^m3_fr\n"
      << "          ^m3_tr:\n"
      << "            %m3_s9p = spirv.AccessChain %b9_f32[%c0, %m3_c] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %m3_sdy = spirv.Load \"StorageBuffer\" %m3_s9p : f32\n"
      << "            %m3_s10p = spirv.AccessChain %b10_f32[%c0, %m3_c] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %m3_sdyx = spirv.Load \"StorageBuffer\" %m3_s10p : f32\n"
      << "            %m3_imr = spirv.FDiv %one_f, %Mf : f32\n"
      << "            %m3_invm = spirv.Select %M_gt0, %m3_imr, %z_f : i1, f32\n"
      << "            %m3_t1 = spirv.FMul %m3_sdy, %m3_invm : f32\n"
      << "            %m3_inv2 = spirv.FMul %m3_invstd, %m3_invstd : f32\n"
      << "            %m3_k0 = spirv.FMul %m3_sdyx, %m3_inv2 : f32\n"
      << "            %m3_k1 = spirv.FMul %m3_k0, %m3_invm : f32\n"
      << "            %m3_xm = spirv.FSub %m3_x, %m3_mean : f32\n"
      << "            %m3_t2 = spirv.FMul %m3_xm, %m3_k1 : f32\n"
      << "            %m3_d0 = spirv.FSub %m3_dy, %m3_t1 : f32\n"
      << "            %m3_d1 = spirv.FSub %m3_d0, %m3_t2 : f32\n"
      << "            %m3_dx_tr = spirv.FMul %m3_sc, %m3_d1 : f32\n"
      << "            spirv.Store \"Function\" %v_dx, %m3_dx_tr : f32\n"
      << "            spirv.Branch ^m3_dxe\n"
      << "          ^m3_fr:\n"
      << "            %m3_dx_fr = spirv.FMul %m3_dy, %m3_sc : f32\n"
      << "            spirv.Store \"Function\" %v_dx, %m3_dx_fr : f32\n"
      << "            spirv.Branch ^m3_dxe\n"
      << "          ^m3_dxe:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %m3_dx = spirv.Load \"Function\" %v_dx : f32\n";
  emit_store_typed("m3dx", "%b0_f32", "%b0_i16", "%gidx", "%m3_dx", "%dt_f32");
  out << "          spirv.Branch ^m3_end\n"
      << "        ^m3_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m23_d\n"
      << "      ^m23_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^m_all_d\n"
      << "    ^m_all_d:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shRed";
  for (std::size_t i = 0U; i < 11U; ++i) {
    out << ", @arg" << i << "_f32";
  }
  for (std::size_t i = 0U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_general_pool2d_spirv_mlir(const compiler::Kernel& kernel) {
  // Direct SPIR-V 1.6 Multi-Mode Pool2d & DepthwiseConv2d (0 B LDS, 0 atomics, LocalSize=128):
  //   16-Param ABI (4 BufferU32 + 12 ScalarU32):
  //     arg0 (Write): dst (f32 / bf16 / f16)
  //     arg1 (Write): indices_out (i32 array, int64 stored as [2*idx]=max_idx, [2*idx+1]=hi)
  //     arg2 (Read):  src (f32 / bf16 / f16)
  //     arg3 (Read):  aux (i32 array indices_in in mode 1; f32/bf16/f16 weight/grad_out in modes 6/7/8)
  //     arg4..15 (ScalarU32): total_items, flags, H, W, oH, oW, pack_kernel, pack_pad,
  //                           pack_stride, pack_dilation, divisor_or_cin, pack_nc_out
  //   Modes (flags bits[5:2]):
  //     0: MaxPool2d fwd            1: MaxPool2d bwd (0 atomics)
  //     2: AvgPool2d fwd            3: AvgPool2d bwd (0 atomics)
  //     4: AdaptiveAvgPool2d fwd    5: AdaptiveAvgPool2d bwd (0 atomics)
  //     6: DepthwiseConv2d fwd      7: DepthwiseConv2d bwd_in (0 atomics)
  //     8: DepthwiseConv2d bwd_wt (1 Wave32/item, ShuffleXor sum, 0 B LDS, 0 atomics)
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbI32Arr = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << sbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg3_f32 bind(0, 3) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg3_i32 bind(0, 3) : " << sbI32Arr << "\n";
  for (std::size_t i = 4U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_maxidx = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_neginf_bits = spirv.Constant -8388608 : i32\n"
      << "    %neginf_f = spirv.Bitcast %c_neginf_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %lane0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0 : " << sbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << sbI32Arr << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << sbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2 : " << sbI16 << "\n"
      << "    %b3_f32 = spirv.mlir.addressof @arg3_f32 : " << sbF32 << "\n"
      << "    %b3_i16 = spirv.mlir.addressof @arg3 : " << sbI16 << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3_i32 : " << sbI32Arr << "\n";
  const char* const s_names[12] = {
      "total_items", "flags", "H", "W", "oH", "oW",
      "pack_kernel", "pack_pad", "pack_stride", "pack_dilation",
      "divisor_or_cin", "pack_nc_out"};
  for (std::size_t si = 0U; si < 12U; ++si) {
    const std::size_t ai = 4U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << sbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  auto emit_safe_nz = [&](const char* name, const char* in_ssa) {
    out << "    %z_" << name << " = spirv.IEqual " << in_ssa << ", %c0 : i32\n"
        << "    %" << name << " = spirv.Select %z_" << name << ", %c1, " << in_ssa << " : i1, i32\n";
  };

  auto emit_load_dt = [&](const std::string& pfx, const char* bf32, const char* bi16,
                          const std::string& idx_ssa, const std::string& out_ssa) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^ld32_" << pfx << ", ^ld16_" << pfx << "\n"
        << "            ^ld32_" << pfx << ":\n"
        << "              %lp32_" << pfx << " = spirv.AccessChain " << bf32 << "[%c0, " << idx_ssa
        << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << pfx << " = spirv.Load \"StorageBuffer\" %lp32_" << pfx << " : f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lv32_" << pfx << " : f32\n"
        << "              spirv.Branch ^ldd_" << pfx << "\n"
        << "            ^ld16_" << pfx << ":\n"
        << "              %lp16_" << pfx << " = spirv.AccessChain " << bi16 << "[%c0, " << idx_ssa
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lr16_" << pfx << " = spirv.Load \"StorageBuffer\" %lp16_" << pfx << " : i16\n"
        << "              %lu32_" << pfx << " = spirv.UConvert %lr16_" << pfx << " : i16 to i32\n"
        << "              %lbfi_" << pfx << " = spirv.ShiftLeftLogical %lu32_" << pfx << ", %c16 : i32, i32\n"
        << "              %lbff_" << pfx << " = spirv.Bitcast %lbfi_" << pfx << " : i32 to f32\n"
        << "              %lf16_" << pfx << " = spirv.Bitcast %lr16_" << pfx << " : i16 to f16\n"
        << "              %lf32_" << pfx << " = spirv.FConvert %lf16_" << pfx << " : f16 to f32\n"
        << "              %lsel_" << pfx << " = spirv.Select %dt_bf, %lbff_" << pfx << ", %lf32_" << pfx << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lsel_" << pfx << " : f32\n"
        << "              spirv.Branch ^ldd_" << pfx << "\n"
        << "            ^ldd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_ssa << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  auto emit_store_dt = [&](const std::string& pfx, const std::string& idx_ssa,
                           const std::string& val_ssa) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^st32_" << pfx << ", ^st16_" << pfx << "\n"
        << "            ^st32_" << pfx << ":\n"
        << "              %sp32_" << pfx << " = spirv.AccessChain %b0_f32[%c0, " << idx_ssa
        << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp32_" << pfx << ", " << val_ssa << " : f32\n"
        << "              spirv.Branch ^std_" << pfx << "\n"
        << "            ^st16_" << pfx << ":\n"
        << "              %sp16_" << pfx << " = spirv.AccessChain %b0_i16[%c0, " << idx_ssa
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %sbit_" << pfx << " = spirv.Bitcast " << val_ssa << " : f32 to i32\n"
        << "              %ssh_" << pfx << " = spirv.ShiftRightLogical %sbit_" << pfx << ", %c16 : i32, i32\n"
        << "              %slsb_" << pfx << " = spirv.BitwiseAnd %ssh_" << pfx << ", %c1 : i32\n"
        << "              %sbia_" << pfx << " = spirv.IAdd %slsb_" << pfx << ", %c_7fff : i32\n"
        << "              %ssum_" << pfx << " = spirv.IAdd %sbit_" << pfx << ", %sbia_" << pfx << " : i32\n"
        << "              %srnd_" << pfx << " = spirv.ShiftRightLogical %ssum_" << pfx << ", %c16 : i32, i32\n"
        << "              %sbf_" << pfx << " = spirv.UConvert %srnd_" << pfx << " : i32 to i16\n"
        << "              %sfh_" << pfx << " = spirv.FConvert " << val_ssa << " : f32 to f16\n"
        << "              %sf16_" << pfx << " = spirv.Bitcast %sfh_" << pfx << " : f16 to i16\n"
        << "              %so16_" << pfx << " = spirv.Select %dt_bf, %sbf_" << pfx << ", %sf16_" << pfx << " : i1, i16\n"
        << "              spirv.Store \"StorageBuffer\" %sp16_" << pfx << ", %so16_" << pfx << " : i16\n"
        << "              spirv.Branch ^std_" << pfx << "\n"
        << "            ^std_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_avgpool_div = [&](const std::string& pfx, const std::string& oh_ssa,
                              const std::string& ow_ssa, const std::string& out_div_ssa) {
    out << "            %hs0_" << pfx << " = spirv.IMul " << oh_ssa << ", %sH : i32\n"
        << "            %hsr_" << pfx << " = spirv.ISub %hs0_" << pfx << ", %padH : i32\n"
        << "            %hpk_" << pfx << " = spirv.IAdd %hsr_" << pfx << ", %kH : i32\n"
        << "            %helt_" << pfx << " = spirv.SLessThan %hpk_" << pfx << ", %H_ppad : i32\n"
        << "            %hep_" << pfx << " = spirv.Select %helt_" << pfx << ", %hpk_" << pfx << ", %H_ppad : i1, i32\n"
        << "            %ph_" << pfx << " = spirv.ISub %hep_" << pfx << ", %hsr_" << pfx << " : i32\n"
        << "            %hsgt_" << pfx << " = spirv.SGreaterThan %hsr_" << pfx << ", %c0 : i32\n"
        << "            %hs_" << pfx << " = spirv.Select %hsgt_" << pfx << ", %hsr_" << pfx << ", %c0 : i1, i32\n"
        << "            %hecl_" << pfx << " = spirv.SLessThan %hep_" << pfx << ", %H : i32\n"
        << "            %he_" << pfx << " = spirv.Select %hecl_" << pfx << ", %hep_" << pfx << ", %H : i1, i32\n"
        << "            %vh0_" << pfx << " = spirv.ISub %he_" << pfx << ", %hs_" << pfx << " : i32\n"
        << "            %vhp_" << pfx << " = spirv.SGreaterThan %vh0_" << pfx << ", %c0 : i32\n"
        << "            %vh_" << pfx << " = spirv.Select %vhp_" << pfx << ", %vh0_" << pfx << ", %c0 : i1, i32\n"
        << "            %ws0_" << pfx << " = spirv.IMul " << ow_ssa << ", %sW : i32\n"
        << "            %wsr_" << pfx << " = spirv.ISub %ws0_" << pfx << ", %padW : i32\n"
        << "            %wpk_" << pfx << " = spirv.IAdd %wsr_" << pfx << ", %kW : i32\n"
        << "            %welt_" << pfx << " = spirv.SLessThan %wpk_" << pfx << ", %W_ppad : i32\n"
        << "            %wep_" << pfx << " = spirv.Select %welt_" << pfx << ", %wpk_" << pfx << ", %W_ppad : i1, i32\n"
        << "            %pw_" << pfx << " = spirv.ISub %wep_" << pfx << ", %wsr_" << pfx << " : i32\n"
        << "            %wsgt_" << pfx << " = spirv.SGreaterThan %wsr_" << pfx << ", %c0 : i32\n"
        << "            %ws_" << pfx << " = spirv.Select %wsgt_" << pfx << ", %wsr_" << pfx << ", %c0 : i1, i32\n"
        << "            %wecl_" << pfx << " = spirv.SLessThan %wep_" << pfx << ", %W : i32\n"
        << "            %we_" << pfx << " = spirv.Select %wecl_" << pfx << ", %wep_" << pfx << ", %W : i1, i32\n"
        << "            %vw0_" << pfx << " = spirv.ISub %we_" << pfx << ", %ws_" << pfx << " : i32\n"
        << "            %vwp_" << pfx << " = spirv.SGreaterThan %vw0_" << pfx << ", %c0 : i32\n"
        << "            %vw_" << pfx << " = spirv.Select %vwp_" << pfx << ", %vw0_" << pfx << ", %c0 : i1, i32\n"
        << "            %psz_" << pfx << " = spirv.IMul %ph_" << pfx << ", %pw_" << pfx << " : i32\n"
        << "            %vcnt_" << pfx << " = spirv.IMul %vh_" << pfx << ", %vw_" << pfx << " : i32\n"
        << "            %d0_" << pfx << " = spirv.Select %count_inc_pad, %psz_" << pfx << ", %vcnt_" << pfx << " : i1, i32\n"
        << "            " << out_div_ssa << " = spirv.Select %has_div_ovr, %divisor_or_cin, %d0_" << pfx << " : i1, i32\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %md_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %mode = spirv.BitwiseAnd %md_sh, %c15 : i32\n"
      << "    %cip_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %cip_b = spirv.BitwiseAnd %cip_sh, %c1 : i32\n"
      << "    %count_inc_pad = spirv.INotEqual %cip_b, %c0 : i32\n"
      << "    %has_div_ovr = spirv.INotEqual %divisor_or_cin, %c0 : i32\n"
      << "    %kH = spirv.BitwiseAnd %pack_kernel, %c_ffff : i32\n"
      << "    %kW = spirv.ShiftRightLogical %pack_kernel, %c16 : i32, i32\n"
      << "    %padH = spirv.BitwiseAnd %pack_pad, %c_ffff : i32\n"
      << "    %padW = spirv.ShiftRightLogical %pack_pad, %c16 : i32, i32\n"
      << "    %sH = spirv.BitwiseAnd %pack_stride, %c_ffff : i32\n"
      << "    %sW = spirv.ShiftRightLogical %pack_stride, %c16 : i32, i32\n"
      << "    %dH = spirv.BitwiseAnd %pack_dilation, %c_ffff : i32\n"
      << "    %dW = spirv.ShiftRightLogical %pack_dilation, %c16 : i32, i32\n"
      << "    %N = spirv.ShiftRightLogical %pack_nc_out, %c16 : i32, i32\n"
      << "    %C_out = spirv.BitwiseAnd %pack_nc_out, %c_ffff : i32\n"
      << "    %HW = spirv.IMul %H, %W : i32\n"
      << "    %oHW = spirv.IMul %oH, %oW : i32\n"
      << "    %kHW = spirv.IMul %kH, %kW : i32\n"
      << "    %H_ppad = spirv.IAdd %H, %padH : i32\n"
      << "    %W_ppad = spirv.IAdd %W, %padW : i32\n";
  emit_safe_nz("H_safe", "%H");
  emit_safe_nz("W_safe", "%W");
  emit_safe_nz("oH_safe", "%oH");
  emit_safe_nz("oW_safe", "%oW");
  emit_safe_nz("oHW_safe", "%oHW");
  emit_safe_nz("kH_safe", "%kH");
  emit_safe_nz("kW_safe", "%kW");
  emit_safe_nz("sH_safe", "%sH");
  emit_safe_nz("sW_safe", "%sW");
  emit_safe_nz("dH_safe", "%dH");
  emit_safe_nz("dW_safe", "%dW");
  emit_safe_nz("cin_safe", "%divisor_or_cin");
  emit_safe_nz("cout_safe", "%C_out");
  out << "    %dm_raw = spirv.UDiv %C_out, %cin_safe : i32\n";
  emit_safe_nz("dm_safe", "%dm_raw");
  out << "    %gidx_ok = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    %mode_lt4 = spirv.ULessThan %mode, %c4 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %mode_lt4, ^m03, ^m48\n"
      << "    ^m03:\n"
      << "      %mode_lt2 = spirv.ULessThan %mode, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %mode_lt2, ^m01, ^m23\n"
      << "      ^m01:\n"
      << "        %is_m0 = spirv.IEqual %mode, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_m0, ^mode0, ^mode1\n"
      // =========================================================================
      // Mode 0: MaxPool2d fwd (total_items = N*C*oH*oW)
      // =========================================================================
      << "        ^mode0:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %gidx_ok, ^m0_go, ^m0_end\n"
      << "          ^m0_go:\n"
      << "            %m0_ow = spirv.UMod %gidx, %oW_safe : i32\n"
      << "            %m0_t0 = spirv.UDiv %gidx, %oW_safe : i32\n"
      << "            %m0_oh = spirv.UMod %m0_t0, %oH_safe : i32\n"
      << "            %m0_nc = spirv.UDiv %m0_t0, %oH_safe : i32\n"
      << "            %m0_ip = spirv.IMul %m0_nc, %HW : i32\n"
      << "            %m0_hs0 = spirv.IMul %m0_oh, %sH : i32\n"
      << "            %m0_hb = spirv.ISub %m0_hs0, %padH : i32\n"
      << "            %m0_ws0 = spirv.IMul %m0_ow, %sW : i32\n"
      << "            %m0_wb = spirv.ISub %m0_ws0, %padW : i32\n"
      << "            spirv.Store \"Function\" %v_acc, %neginf_f : f32\n"
      << "            spirv.Store \"Function\" %v_maxidx, %c_m1 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^m0_ih\n"
      << "            ^m0_ih:\n"
      << "              %m0_kh = spirv.Load \"Function\" %v_i : i32\n"
      << "              %m0_ilt = spirv.ULessThan %m0_kh, %kH : i32\n"
      << "              spirv.BranchConditional %m0_ilt, ^m0_ib, ^m0_ie\n"
      << "            ^m0_ib:\n"
      << "              %m0_kd = spirv.IMul %m0_kh, %dH : i32\n"
      << "              %m0_hc = spirv.IAdd %m0_hb, %m0_kd : i32\n"
      << "              %m0_hok = spirv.ULessThan %m0_hc, %H : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %m0_hok, ^m0_hgo, ^m0_he\n"
      << "              ^m0_hgo:\n"
      << "                %m0_hw = spirv.IMul %m0_hc, %W : i32\n"
      << "                %m0_ir = spirv.IAdd %m0_ip, %m0_hw : i32\n"
      << "                spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^m0_jh\n"
      << "                ^m0_jh:\n"
      << "                  %m0_kw = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %m0_jlt = spirv.ULessThan %m0_kw, %kW : i32\n"
      << "                  spirv.BranchConditional %m0_jlt, ^m0_jb, ^m0_je\n"
      << "                ^m0_jb:\n"
      << "                  %m0_kwd = spirv.IMul %m0_kw, %dW : i32\n"
      << "                  %m0_wc = spirv.IAdd %m0_wb, %m0_kwd : i32\n"
      << "                  %m0_wok = spirv.ULessThan %m0_wc, %W : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %m0_wok, ^m0_wgo, ^m0_we\n"
      << "                  ^m0_wgo:\n"
      << "                    %m0_el = spirv.IAdd %m0_ir, %m0_wc : i32\n";
  emit_load_dt("m0", "%b2_f32", "%b2_i16", "%m0_el", "%m0_val");
  out << "                    %m0_cm = spirv.Load \"Function\" %v_acc : f32\n"
      << "                    %m0_ci = spirv.Load \"Function\" %v_maxidx : i32\n"
      << "                    %m0_fst = spirv.SLessThan %m0_ci, %c0 : i32\n"
      << "                    %m0_gt = spirv.FOrdGreaterThan %m0_val, %m0_cm : f32\n"
      << "                    %m0_vn = spirv.FUnordNotEqual %m0_val, %m0_val : f32\n"
      << "                    %m0_mo = spirv.FOrdEqual %m0_cm, %m0_cm : f32\n"
      << "                    %m0_fn = spirv.LogicalAnd %m0_vn, %m0_mo : i1\n"
      << "                    %m0_b0 = spirv.LogicalOr %m0_fst, %m0_gt : i1\n"
      << "                    %m0_bt = spirv.LogicalOr %m0_b0, %m0_fn : i1\n"
      << "                    %m0_idx = spirv.IAdd %m0_hw, %m0_wc : i32\n"
      << "                    %m0_nm = spirv.Select %m0_bt, %m0_val, %m0_cm : i1, f32\n"
      << "                    %m0_ni = spirv.Select %m0_bt, %m0_idx, %m0_ci : i1, i32\n"
      << "                    spirv.Store \"Function\" %v_acc, %m0_nm : f32\n"
      << "                    spirv.Store \"Function\" %v_maxidx, %m0_ni : i32\n"
      << "                    spirv.Branch ^m0_we\n"
      << "                  ^m0_we:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^m0_jc\n"
      << "                ^m0_jc:\n"
      << "                  %m0_kwn = spirv.IAdd %m0_kw, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %m0_kwn : i32\n"
      << "                  spirv.Branch ^m0_jh\n"
      << "                ^m0_je:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^m0_he\n"
      << "              ^m0_he:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m0_ic\n"
      << "            ^m0_ic:\n"
      << "              %m0_khn = spirv.IAdd %m0_kh, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %m0_khn : i32\n"
      << "              spirv.Branch ^m0_ih\n"
      << "            ^m0_ie:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %m0_fm = spirv.Load \"Function\" %v_acc : f32\n"
      << "            %m0_fi = spirv.Load \"Function\" %v_maxidx : i32\n";
  emit_store_dt("m0", "%gidx", "%m0_fm");
  out << "            %m0_ilo = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "            %m0_ihi = spirv.IAdd %m0_ilo, %c1 : i32\n"
      << "            %m0_fhi = spirv.ShiftRightArithmetic %m0_fi, %c31 : i32, i32\n"
      << "            %m0_plo = spirv.AccessChain %b1_i32[%c0, %m0_ilo] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %m0_phi = spirv.AccessChain %b1_i32[%c0, %m0_ihi] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %m0_plo, %m0_fi : i32\n"
      << "            spirv.Store \"StorageBuffer\" %m0_phi, %m0_fhi : i32\n"
      << "            spirv.Branch ^m0_end\n"
      << "          ^m0_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m01_d\n"
      // =========================================================================
      // Mode 1: MaxPool2d bwd (total_items = N*C*H*W, 0 atomics, inverse gather)
      // =========================================================================
      << "        ^mode1:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %gidx_ok, ^m1_go, ^m1_end\n"
      << "          ^m1_go:\n"
      << "            %m1_w = spirv.UMod %gidx, %W_safe : i32\n"
      << "            %m1_t0 = spirv.UDiv %gidx, %W_safe : i32\n"
      << "            %m1_h = spirv.UMod %m1_t0, %H_safe : i32\n"
      << "            %m1_nc = spirv.UDiv %m1_t0, %H_safe : i32\n"
      << "            %m1_hw0 = spirv.IMul %m1_h, %W : i32\n"
      << "            %m1_tgt = spirv.IAdd %m1_hw0, %m1_w : i32\n"
      << "            %m1_op = spirv.IMul %m1_nc, %oHW : i32\n"
      << "            %m1_him = spirv.IAdd %m1_h, %padH : i32\n"
      << "            %m1_wim = spirv.IAdd %m1_w, %padW : i32\n"
      << "            %m1_khm1 = spirv.ISub %kH, %c1 : i32\n"
      << "            %m1_khd = spirv.IMul %m1_khm1, %dH : i32\n"
      << "            %m1_keh = spirv.IAdd %m1_khd, %c1 : i32\n"
      << "            %m1_kwm1 = spirv.ISub %kW, %c1 : i32\n"
      << "            %m1_kwd = spirv.IMul %m1_kwm1, %dW : i32\n"
      << "            %m1_kew = spirv.IAdd %m1_kwd, %c1 : i32\n"
      << "            %m1_hlt = spirv.ULessThan %m1_him, %m1_keh : i32\n"
      << "            %m1_hsb = spirv.ISub %m1_him, %m1_keh : i32\n"
      << "            %m1_hsd = spirv.UDiv %m1_hsb, %sH_safe : i32\n"
      << "            %m1_hsr = spirv.IAdd %m1_hsd, %c1 : i32\n"
      << "            %m1_ohs = spirv.Select %m1_hlt, %c0, %m1_hsr : i1, i32\n"
      << "            %m1_hed = spirv.UDiv %m1_him, %sH_safe : i32\n"
      << "            %m1_her = spirv.IAdd %m1_hed, %c1 : i32\n"
      << "            %m1_hel = spirv.ULessThan %m1_her, %oH : i32\n"
      << "            %m1_ohe = spirv.Select %m1_hel, %m1_her, %oH : i1, i32\n"
      << "            %m1_wlt = spirv.ULessThan %m1_wim, %m1_kew : i32\n"
      << "            %m1_wsb = spirv.ISub %m1_wim, %m1_kew : i32\n"
      << "            %m1_wsd = spirv.UDiv %m1_wsb, %sW_safe : i32\n"
      << "            %m1_wsr = spirv.IAdd %m1_wsd, %c1 : i32\n"
      << "            %m1_ows = spirv.Select %m1_wlt, %c0, %m1_wsr : i1, i32\n"
      << "            %m1_wed = spirv.UDiv %m1_wim, %sW_safe : i32\n"
      << "            %m1_wer = spirv.IAdd %m1_wed, %c1 : i32\n"
      << "            %m1_wel = spirv.ULessThan %m1_wer, %oW : i32\n"
      << "            %m1_owe = spirv.Select %m1_wel, %m1_wer, %oW : i1, i32\n"
      << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_i, %m1_ohs : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^m1_ih\n"
      << "            ^m1_ih:\n"
      << "              %m1_oh = spirv.Load \"Function\" %v_i : i32\n"
      << "              %m1_ilt = spirv.ULessThan %m1_oh, %m1_ohe : i32\n"
      << "              spirv.BranchConditional %m1_ilt, ^m1_ib, ^m1_ie\n"
      << "            ^m1_ib:\n"
      << "              %m1_ohs0 = spirv.IMul %m1_oh, %sH : i32\n"
      << "              %m1_dh = spirv.ISub %m1_him, %m1_ohs0 : i32\n"
      << "              %m1_dhr = spirv.UMod %m1_dh, %dH_safe : i32\n"
      << "              %m1_dhok = spirv.IEqual %m1_dhr, %c0 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %m1_dhok, ^m1_hgo, ^m1_he\n"
      << "              ^m1_hgo:\n"
      << "                %m1_or0 = spirv.IMul %m1_oh, %oW : i32\n"
      << "                %m1_or = spirv.IAdd %m1_op, %m1_or0 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %m1_ows : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^m1_jh\n"
      << "                ^m1_jh:\n"
      << "                  %m1_ow = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %m1_jlt = spirv.ULessThan %m1_ow, %m1_owe : i32\n"
      << "                  spirv.BranchConditional %m1_jlt, ^m1_jb, ^m1_je\n"
      << "                ^m1_jb:\n"
      << "                  %m1_ows0 = spirv.IMul %m1_ow, %sW : i32\n"
      << "                  %m1_dw = spirv.ISub %m1_wim, %m1_ows0 : i32\n"
      << "                  %m1_dwr = spirv.UMod %m1_dw, %dW_safe : i32\n"
      << "                  %m1_dwok = spirv.IEqual %m1_dwr, %c0 : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %m1_dwok, ^m1_wgo, ^m1_we\n"
      << "                  ^m1_wgo:\n"
      << "                    %m1_oi = spirv.IAdd %m1_or, %m1_ow : i32\n"
      << "                    %m1_i2 = spirv.ShiftLeftLogical %m1_oi, %c1 : i32, i32\n"
      << "                    %m1_ip = spirv.AccessChain %b3_i32[%c0, %m1_i2] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    %m1_iv = spirv.Load \"StorageBuffer\" %m1_ip : i32\n"
      << "                    %m1_mt = spirv.IEqual %m1_iv, %m1_tgt : i32\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %m1_mt, ^m1_hit, ^m1_hite\n"
      << "                    ^m1_hit:\n";
  emit_load_dt("m1", "%b2_f32", "%b2_i16", "%m1_oi", "%m1_go");
  out << "                      %m1_a = spirv.Load \"Function\" %v_acc : f32\n"
      << "                      %m1_an = spirv.FAdd %m1_a, %m1_go : f32\n"
      << "                      spirv.Store \"Function\" %v_acc, %m1_an : f32\n"
      << "                      spirv.Branch ^m1_hite\n"
      << "                    ^m1_hite:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^m1_we\n"
      << "                  ^m1_we:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^m1_jc\n"
      << "                ^m1_jc:\n"
      << "                  %m1_own = spirv.IAdd %m1_ow, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %m1_own : i32\n"
      << "                  spirv.Branch ^m1_jh\n"
      << "                ^m1_je:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^m1_he\n"
      << "              ^m1_he:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m1_ic\n"
      << "            ^m1_ic:\n"
      << "              %m1_ohn = spirv.IAdd %m1_oh, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %m1_ohn : i32\n"
      << "              spirv.Branch ^m1_ih\n"
      << "            ^m1_ie:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %m1_fin = spirv.Load \"Function\" %v_acc : f32\n";
  emit_store_dt("m1", "%gidx", "%m1_fin");
  out << "            spirv.Branch ^m1_end\n"
      << "          ^m1_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m01_d\n"
      << "        ^m01_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m03_d\n"
      << "      ^m23:\n"
      << "        %is_m2 = spirv.IEqual %mode, %c2 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_m2, ^mode2, ^mode3\n"
      // =========================================================================
      // Mode 2: AvgPool2d fwd (total_items = N*C*oH*oW, exact PyTorch divisor)
      // =========================================================================
      << "        ^mode2:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %gidx_ok, ^m2_go, ^m2_end\n"
      << "          ^m2_go:\n"
      << "            %m2_ow = spirv.UMod %gidx, %oW_safe : i32\n"
      << "            %m2_t0 = spirv.UDiv %gidx, %oW_safe : i32\n"
      << "            %m2_oh = spirv.UMod %m2_t0, %oH_safe : i32\n"
      << "            %m2_nc = spirv.UDiv %m2_t0, %oH_safe : i32\n"
      << "            %m2_ip = spirv.IMul %m2_nc, %HW : i32\n";
  emit_avgpool_div("m2", "%m2_oh", "%m2_ow", "%m2_div");
  out << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_i, %hs_m2 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^m2_ih\n"
      << "            ^m2_ih:\n"
      << "              %m2_ih = spirv.Load \"Function\" %v_i : i32\n"
      << "              %m2_ilt = spirv.SLessThan %m2_ih, %he_m2 : i32\n"
      << "              spirv.BranchConditional %m2_ilt, ^m2_ib, ^m2_ie\n"
      << "            ^m2_ib:\n"
      << "              %m2_hw = spirv.IMul %m2_ih, %W : i32\n"
      << "              %m2_ir = spirv.IAdd %m2_ip, %m2_hw : i32\n"
      << "              spirv.Store \"Function\" %v_j, %ws_m2 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^m2_jh\n"
      << "              ^m2_jh:\n"
      << "                %m2_iw = spirv.Load \"Function\" %v_j : i32\n"
      << "                %m2_jlt = spirv.SLessThan %m2_iw, %we_m2 : i32\n"
      << "                spirv.BranchConditional %m2_jlt, ^m2_jb, ^m2_je\n"
      << "              ^m2_jb:\n"
      << "                %m2_el = spirv.IAdd %m2_ir, %m2_iw : i32\n";
  emit_load_dt("m2", "%b2_f32", "%b2_i16", "%m2_el", "%m2_val");
  out << "                %m2_a = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %m2_an = spirv.FAdd %m2_a, %m2_val : f32\n"
      << "                spirv.Store \"Function\" %v_acc, %m2_an : f32\n"
      << "                spirv.Branch ^m2_jc\n"
      << "              ^m2_jc:\n"
      << "                %m2_iwn = spirv.IAdd %m2_iw, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %m2_iwn : i32\n"
      << "                spirv.Branch ^m2_jh\n"
      << "              ^m2_je:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m2_ic\n"
      << "            ^m2_ic:\n"
      << "              %m2_ihn = spirv.IAdd %m2_ih, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %m2_ihn : i32\n"
      << "              spirv.Branch ^m2_ih\n"
      << "            ^m2_ie:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %m2_sum = spirv.Load \"Function\" %v_acc : f32\n"
      << "            %m2_dnz = spirv.INotEqual %m2_div, %c0 : i32\n"
      << "            %m2_dsf = spirv.Select %m2_dnz, %m2_div, %c1 : i1, i32\n"
      << "            %m2_df = spirv.ConvertSToF %m2_dsf : i32 to f32\n"
      << "            %m2_q = spirv.FDiv %m2_sum, %m2_df : f32\n"
      << "            %m2_fin = spirv.Select %m2_dnz, %m2_q, %z_f : i1, f32\n";
  emit_store_dt("m2", "%gidx", "%m2_fin");
  out << "            spirv.Branch ^m2_end\n"
      << "          ^m2_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m23_d\n"
      // =========================================================================
      // Mode 3: AvgPool2d bwd (total_items = N*C*H*W, 0 atomics, exact divisor)
      // =========================================================================
      << "        ^mode3:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %gidx_ok, ^m3_go, ^m3_end\n"
      << "          ^m3_go:\n"
      << "            %m3_w = spirv.UMod %gidx, %W_safe : i32\n"
      << "            %m3_t0 = spirv.UDiv %gidx, %W_safe : i32\n"
      << "            %m3_h = spirv.UMod %m3_t0, %H_safe : i32\n"
      << "            %m3_nc = spirv.UDiv %m3_t0, %H_safe : i32\n"
      << "            %m3_op = spirv.IMul %m3_nc, %oHW : i32\n"
      << "            %m3_him = spirv.IAdd %m3_h, %padH : i32\n"
      << "            %m3_wim = spirv.IAdd %m3_w, %padW : i32\n"
      << "            %m3_hlt = spirv.ULessThan %m3_him, %kH : i32\n"
      << "            %m3_hsb = spirv.ISub %m3_him, %kH : i32\n"
      << "            %m3_hsd = spirv.UDiv %m3_hsb, %sH_safe : i32\n"
      << "            %m3_hsr = spirv.IAdd %m3_hsd, %c1 : i32\n"
      << "            %m3_ohs = spirv.Select %m3_hlt, %c0, %m3_hsr : i1, i32\n"
      << "            %m3_hed = spirv.UDiv %m3_him, %sH_safe : i32\n"
      << "            %m3_her = spirv.IAdd %m3_hed, %c1 : i32\n"
      << "            %m3_hel = spirv.ULessThan %m3_her, %oH : i32\n"
      << "            %m3_ohe = spirv.Select %m3_hel, %m3_her, %oH : i1, i32\n"
      << "            %m3_wlt = spirv.ULessThan %m3_wim, %kW : i32\n"
      << "            %m3_wsb = spirv.ISub %m3_wim, %kW : i32\n"
      << "            %m3_wsd = spirv.UDiv %m3_wsb, %sW_safe : i32\n"
      << "            %m3_wsr = spirv.IAdd %m3_wsd, %c1 : i32\n"
      << "            %m3_ows = spirv.Select %m3_wlt, %c0, %m3_wsr : i1, i32\n"
      << "            %m3_wed = spirv.UDiv %m3_wim, %sW_safe : i32\n"
      << "            %m3_wer = spirv.IAdd %m3_wed, %c1 : i32\n"
      << "            %m3_wel = spirv.ULessThan %m3_wer, %oW : i32\n"
      << "            %m3_owe = spirv.Select %m3_wel, %m3_wer, %oW : i1, i32\n"
      << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_i, %m3_ohs : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^m3_ih\n"
      << "            ^m3_ih:\n"
      << "              %m3_oh = spirv.Load \"Function\" %v_i : i32\n"
      << "              %m3_ilt = spirv.ULessThan %m3_oh, %m3_ohe : i32\n"
      << "              spirv.BranchConditional %m3_ilt, ^m3_ib, ^m3_ie\n"
      << "            ^m3_ib:\n"
      << "              %m3_or0 = spirv.IMul %m3_oh, %oW : i32\n"
      << "              %m3_or = spirv.IAdd %m3_op, %m3_or0 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %m3_ows : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^m3_jh\n"
      << "              ^m3_jh:\n"
      << "                %m3_ow = spirv.Load \"Function\" %v_j : i32\n"
      << "                %m3_jlt = spirv.ULessThan %m3_ow, %m3_owe : i32\n"
      << "                spirv.BranchConditional %m3_jlt, ^m3_jb, ^m3_je\n"
      << "              ^m3_jb:\n";
  emit_avgpool_div("m3", "%m3_oh", "%m3_ow", "%m3_div");
  out << "                %m3_oi = spirv.IAdd %m3_or, %m3_ow : i32\n";
  emit_load_dt("m3", "%b2_f32", "%b2_i16", "%m3_oi", "%m3_go");
  out << "                %m3_dnz = spirv.INotEqual %m3_div, %c0 : i32\n"
      << "                %m3_dsf = spirv.Select %m3_dnz, %m3_div, %c1 : i1, i32\n"
      << "                %m3_df = spirv.ConvertSToF %m3_dsf : i32 to f32\n"
      << "                %m3_q = spirv.FDiv %m3_go, %m3_df : f32\n"
      << "                %m3_add = spirv.Select %m3_dnz, %m3_q, %z_f : i1, f32\n"
      << "                %m3_a = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %m3_an = spirv.FAdd %m3_a, %m3_add : f32\n"
      << "                spirv.Store \"Function\" %v_acc, %m3_an : f32\n"
      << "                spirv.Branch ^m3_jc\n"
      << "              ^m3_jc:\n"
      << "                %m3_own = spirv.IAdd %m3_ow, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %m3_own : i32\n"
      << "                spirv.Branch ^m3_jh\n"
      << "              ^m3_je:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m3_ic\n"
      << "            ^m3_ic:\n"
      << "              %m3_ohn = spirv.IAdd %m3_oh, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %m3_ohn : i32\n"
      << "              spirv.Branch ^m3_ih\n"
      << "            ^m3_ie:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %m3_fin = spirv.Load \"Function\" %v_acc : f32\n";
  emit_store_dt("m3", "%gidx", "%m3_fin");
  out << "            spirv.Branch ^m3_end\n"
      << "          ^m3_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m23_d\n"
      << "        ^m23_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m03_d\n"
      << "      ^m03_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^m_all_d\n"
      << "    ^m48:\n"
      << "      %mode_lt6 = spirv.ULessThan %mode, %c6 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %mode_lt6, ^m45, ^m68\n"
      << "      ^m45:\n"
      << "        %is_m4 = spirv.IEqual %mode, %c4 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_m4, ^mode4, ^mode5\n"
      // =========================================================================
      // Mode 4: AdaptiveAvgPool2d fwd (total_items = N*C*oH*oW)
      // =========================================================================
      << "        ^mode4:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %gidx_ok, ^m4_go, ^m4_end\n"
      << "          ^m4_go:\n"
      << "            %m4_ow = spirv.UMod %gidx, %oW_safe : i32\n"
      << "            %m4_t0 = spirv.UDiv %gidx, %oW_safe : i32\n"
      << "            %m4_oh = spirv.UMod %m4_t0, %oH_safe : i32\n"
      << "            %m4_nc = spirv.UDiv %m4_t0, %oH_safe : i32\n"
      << "            %m4_ip = spirv.IMul %m4_nc, %HW : i32\n"
      << "            %m4_hs0 = spirv.IMul %m4_oh, %H : i32\n"
      << "            %m4_hs = spirv.UDiv %m4_hs0, %oH_safe : i32\n"
      << "            %m4_ohp1 = spirv.IAdd %m4_oh, %c1 : i32\n"
      << "            %m4_he0 = spirv.IMul %m4_ohp1, %H : i32\n"
      << "            %m4_he1 = spirv.IAdd %m4_he0, %oH : i32\n"
      << "            %m4_he2 = spirv.ISub %m4_he1, %c1 : i32\n"
      << "            %m4_he = spirv.UDiv %m4_he2, %oH_safe : i32\n"
      << "            %m4_ws0 = spirv.IMul %m4_ow, %W : i32\n"
      << "            %m4_ws = spirv.UDiv %m4_ws0, %oW_safe : i32\n"
      << "            %m4_owp1 = spirv.IAdd %m4_ow, %c1 : i32\n"
      << "            %m4_we0 = spirv.IMul %m4_owp1, %W : i32\n"
      << "            %m4_we1 = spirv.IAdd %m4_we0, %oW : i32\n"
      << "            %m4_we2 = spirv.ISub %m4_we1, %c1 : i32\n"
      << "            %m4_we = spirv.UDiv %m4_we2, %oW_safe : i32\n"
      << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_i, %m4_hs : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^m4_ih\n"
      << "            ^m4_ih:\n"
      << "              %m4_ih = spirv.Load \"Function\" %v_i : i32\n"
      << "              %m4_ilt = spirv.ULessThan %m4_ih, %m4_he : i32\n"
      << "              spirv.BranchConditional %m4_ilt, ^m4_ib, ^m4_ie\n"
      << "            ^m4_ib:\n"
      << "              %m4_hw = spirv.IMul %m4_ih, %W : i32\n"
      << "              %m4_ir = spirv.IAdd %m4_ip, %m4_hw : i32\n"
      << "              spirv.Store \"Function\" %v_j, %m4_ws : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^m4_jh\n"
      << "              ^m4_jh:\n"
      << "                %m4_iw = spirv.Load \"Function\" %v_j : i32\n"
      << "                %m4_jlt = spirv.ULessThan %m4_iw, %m4_we : i32\n"
      << "                spirv.BranchConditional %m4_jlt, ^m4_jb, ^m4_je\n"
      << "              ^m4_jb:\n"
      << "                %m4_el = spirv.IAdd %m4_ir, %m4_iw : i32\n";
  emit_load_dt("m4", "%b2_f32", "%b2_i16", "%m4_el", "%m4_val");
  out << "                %m4_a = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %m4_an = spirv.FAdd %m4_a, %m4_val : f32\n"
      << "                spirv.Store \"Function\" %v_acc, %m4_an : f32\n"
      << "                spirv.Branch ^m4_jc\n"
      << "              ^m4_jc:\n"
      << "                %m4_iwn = spirv.IAdd %m4_iw, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %m4_iwn : i32\n"
      << "                spirv.Branch ^m4_jh\n"
      << "              ^m4_je:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m4_ic\n"
      << "            ^m4_ic:\n"
      << "              %m4_ihn = spirv.IAdd %m4_ih, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %m4_ihn : i32\n"
      << "              spirv.Branch ^m4_ih\n"
      << "            ^m4_ie:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %m4_sum = spirv.Load \"Function\" %v_acc : f32\n"
      << "            %m4_dh = spirv.ISub %m4_he, %m4_hs : i32\n"
      << "            %m4_dw = spirv.ISub %m4_we, %m4_ws : i32\n"
      << "            %m4_cnt = spirv.IMul %m4_dh, %m4_dw : i32\n"
      << "            %m4_cnz = spirv.UGreaterThan %m4_cnt, %c0 : i32\n"
      << "            %m4_csf = spirv.Select %m4_cnz, %m4_cnt, %c1 : i1, i32\n"
      << "            %m4_cf = spirv.ConvertUToF %m4_csf : i32 to f32\n"
      << "            %m4_q = spirv.FDiv %m4_sum, %m4_cf : f32\n"
      << "            %m4_fin = spirv.Select %m4_cnz, %m4_q, %z_f : i1, f32\n";
  emit_store_dt("m4", "%gidx", "%m4_fin");
  out << "            spirv.Branch ^m4_end\n"
      << "          ^m4_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m45_d\n"
      // =========================================================================
      // Mode 5: AdaptiveAvgPool2d bwd (total_items = N*C*H*W, 0 atomics)
      // =========================================================================
      << "        ^mode5:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %gidx_ok, ^m5_go, ^m5_end\n"
      << "          ^m5_go:\n"
      << "            %m5_iw = spirv.UMod %gidx, %W_safe : i32\n"
      << "            %m5_t0 = spirv.UDiv %gidx, %W_safe : i32\n"
      << "            %m5_ih = spirv.UMod %m5_t0, %H_safe : i32\n"
      << "            %m5_nc = spirv.UDiv %m5_t0, %H_safe : i32\n"
      << "            %m5_op = spirv.IMul %m5_nc, %oHW : i32\n"
      << "            %m5_ohs0 = spirv.IMul %m5_ih, %oH : i32\n"
      << "            %m5_ohs = spirv.UDiv %m5_ohs0, %H_safe : i32\n"
      << "            %m5_ihp1 = spirv.IAdd %m5_ih, %c1 : i32\n"
      << "            %m5_ohe0 = spirv.IMul %m5_ihp1, %oH : i32\n"
      << "            %m5_ohe1 = spirv.IAdd %m5_ohe0, %H : i32\n"
      << "            %m5_ohe2 = spirv.ISub %m5_ohe1, %c1 : i32\n"
      << "            %m5_oher = spirv.UDiv %m5_ohe2, %H_safe : i32\n"
      << "            %m5_ohel = spirv.ULessThan %m5_oher, %oH : i32\n"
      << "            %m5_ohe = spirv.Select %m5_ohel, %m5_oher, %oH : i1, i32\n"
      << "            %m5_ows0 = spirv.IMul %m5_iw, %oW : i32\n"
      << "            %m5_ows = spirv.UDiv %m5_ows0, %W_safe : i32\n"
      << "            %m5_iwp1 = spirv.IAdd %m5_iw, %c1 : i32\n"
      << "            %m5_owe0 = spirv.IMul %m5_iwp1, %oW : i32\n"
      << "            %m5_owe1 = spirv.IAdd %m5_owe0, %W : i32\n"
      << "            %m5_owe2 = spirv.ISub %m5_owe1, %c1 : i32\n"
      << "            %m5_ower = spirv.UDiv %m5_owe2, %W_safe : i32\n"
      << "            %m5_owel = spirv.ULessThan %m5_ower, %oW : i32\n"
      << "            %m5_owe = spirv.Select %m5_owel, %m5_ower, %oW : i1, i32\n"
      << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_i, %m5_ohs : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^m5_ih\n"
      << "            ^m5_ih:\n"
      << "              %m5_oh = spirv.Load \"Function\" %v_i : i32\n"
      << "              %m5_ilt = spirv.ULessThan %m5_oh, %m5_ohe : i32\n"
      << "              spirv.BranchConditional %m5_ilt, ^m5_ib, ^m5_ie\n"
      << "            ^m5_ib:\n"
      << "              %m5_hs0 = spirv.IMul %m5_oh, %H : i32\n"
      << "              %m5_hs = spirv.UDiv %m5_hs0, %oH_safe : i32\n"
      << "              %m5_ohp1 = spirv.IAdd %m5_oh, %c1 : i32\n"
      << "              %m5_he0 = spirv.IMul %m5_ohp1, %H : i32\n"
      << "              %m5_he1 = spirv.IAdd %m5_he0, %oH : i32\n"
      << "              %m5_he2 = spirv.ISub %m5_he1, %c1 : i32\n"
      << "              %m5_he = spirv.UDiv %m5_he2, %oH_safe : i32\n"
      << "              %m5_hge = spirv.UGreaterThanEqual %m5_ih, %m5_hs : i32\n"
      << "              %m5_hlt = spirv.ULessThan %m5_ih, %m5_he : i32\n"
      << "              %m5_hok = spirv.LogicalAnd %m5_hge, %m5_hlt : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %m5_hok, ^m5_hgo, ^m5_he\n"
      << "              ^m5_hgo:\n"
      << "                %m5_dh = spirv.ISub %m5_he, %m5_hs : i32\n"
      << "                %m5_or0 = spirv.IMul %m5_oh, %oW : i32\n"
      << "                %m5_or = spirv.IAdd %m5_op, %m5_or0 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %m5_ows : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^m5_jh\n"
      << "                ^m5_jh:\n"
      << "                  %m5_ow = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %m5_jlt = spirv.ULessThan %m5_ow, %m5_owe : i32\n"
      << "                  spirv.BranchConditional %m5_jlt, ^m5_jb, ^m5_je\n"
      << "                ^m5_jb:\n"
      << "                  %m5_ws0 = spirv.IMul %m5_ow, %W : i32\n"
      << "                  %m5_ws = spirv.UDiv %m5_ws0, %oW_safe : i32\n"
      << "                  %m5_owp1 = spirv.IAdd %m5_ow, %c1 : i32\n"
      << "                  %m5_we0 = spirv.IMul %m5_owp1, %W : i32\n"
      << "                  %m5_we1 = spirv.IAdd %m5_we0, %oW : i32\n"
      << "                  %m5_we2 = spirv.ISub %m5_we1, %c1 : i32\n"
      << "                  %m5_we = spirv.UDiv %m5_we2, %oW_safe : i32\n"
      << "                  %m5_wge = spirv.UGreaterThanEqual %m5_iw, %m5_ws : i32\n"
      << "                  %m5_wlt = spirv.ULessThan %m5_iw, %m5_we : i32\n"
      << "                  %m5_wok = spirv.LogicalAnd %m5_wge, %m5_wlt : i1\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %m5_wok, ^m5_wgo, ^m5_we\n"
      << "                  ^m5_wgo:\n"
      << "                    %m5_dw = spirv.ISub %m5_we, %m5_ws : i32\n"
      << "                    %m5_cnt = spirv.IMul %m5_dh, %m5_dw : i32\n"
      << "                    %m5_oi = spirv.IAdd %m5_or, %m5_ow : i32\n";
  emit_load_dt("m5", "%b2_f32", "%b2_i16", "%m5_oi", "%m5_go");
  out << "                    %m5_cf = spirv.ConvertUToF %m5_cnt : i32 to f32\n"
      << "                    %m5_q = spirv.FDiv %m5_go, %m5_cf : f32\n"
      << "                    %m5_a = spirv.Load \"Function\" %v_acc : f32\n"
      << "                    %m5_an = spirv.FAdd %m5_a, %m5_q : f32\n"
      << "                    spirv.Store \"Function\" %v_acc, %m5_an : f32\n"
      << "                    spirv.Branch ^m5_we\n"
      << "                  ^m5_we:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^m5_jc\n"
      << "                ^m5_jc:\n"
      << "                  %m5_own = spirv.IAdd %m5_ow, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %m5_own : i32\n"
      << "                  spirv.Branch ^m5_jh\n"
      << "                ^m5_je:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^m5_he\n"
      << "              ^m5_he:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m5_ic\n"
      << "            ^m5_ic:\n"
      << "              %m5_ohn = spirv.IAdd %m5_oh, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %m5_ohn : i32\n"
      << "              spirv.Branch ^m5_ih\n"
      << "            ^m5_ie:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %m5_fin = spirv.Load \"Function\" %v_acc : f32\n";
  emit_store_dt("m5", "%gidx", "%m5_fin");
  out << "            spirv.Branch ^m5_end\n"
      << "          ^m5_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m45_d\n"
      << "        ^m45_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m48_d\n"
      << "      ^m68:\n"
      << "        %is_m6 = spirv.IEqual %mode, %c6 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_m6, ^mode6, ^m78\n"
      // =========================================================================
      // Mode 6: DepthwiseConv2d fwd (total_items = N*C_out*oH*oW)
      // =========================================================================
      << "        ^mode6:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %gidx_ok, ^m6_go, ^m6_end\n"
      << "          ^m6_go:\n"
      << "            %m6_ow = spirv.UMod %gidx, %oW_safe : i32\n"
      << "            %m6_t0 = spirv.UDiv %gidx, %oW_safe : i32\n"
      << "            %m6_oh = spirv.UMod %m6_t0, %oH_safe : i32\n"
      << "            %m6_t1 = spirv.UDiv %m6_t0, %oH_safe : i32\n"
      << "            %m6_co = spirv.UMod %m6_t1, %cout_safe : i32\n"
      << "            %m6_n = spirv.UDiv %m6_t1, %cout_safe : i32\n"
      << "            %m6_ci = spirv.UDiv %m6_co, %dm_safe : i32\n"
      << "            %m6_nc0 = spirv.IMul %m6_n, %divisor_or_cin : i32\n"
      << "            %m6_nci = spirv.IAdd %m6_nc0, %m6_ci : i32\n"
      << "            %m6_ip = spirv.IMul %m6_nci, %HW : i32\n"
      << "            %m6_wb0 = spirv.IMul %m6_co, %kHW : i32\n"
      << "            %m6_hs0 = spirv.IMul %m6_oh, %sH : i32\n"
      << "            %m6_hb = spirv.ISub %m6_hs0, %padH : i32\n"
      << "            %m6_ws0 = spirv.IMul %m6_ow, %sW : i32\n"
      << "            %m6_wb = spirv.ISub %m6_ws0, %padW : i32\n"
      << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_i, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^m6_ih\n"
      << "            ^m6_ih:\n"
      << "              %m6_kh = spirv.Load \"Function\" %v_i : i32\n"
      << "              %m6_ilt = spirv.ULessThan %m6_kh, %kH : i32\n"
      << "              spirv.BranchConditional %m6_ilt, ^m6_ib, ^m6_ie\n"
      << "            ^m6_ib:\n"
      << "              %m6_kd = spirv.IMul %m6_kh, %dH : i32\n"
      << "              %m6_hc = spirv.IAdd %m6_hb, %m6_kd : i32\n"
      << "              %m6_hok = spirv.ULessThan %m6_hc, %H : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %m6_hok, ^m6_hgo, ^m6_he\n"
      << "              ^m6_hgo:\n"
      << "                %m6_hw = spirv.IMul %m6_hc, %W : i32\n"
      << "                %m6_ir = spirv.IAdd %m6_ip, %m6_hw : i32\n"
      << "                %m6_wkw = spirv.IMul %m6_kh, %kW : i32\n"
      << "                %m6_wr = spirv.IAdd %m6_wb0, %m6_wkw : i32\n"
      << "                spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^m6_jh\n"
      << "                ^m6_jh:\n"
      << "                  %m6_kw = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %m6_jlt = spirv.ULessThan %m6_kw, %kW : i32\n"
      << "                  spirv.BranchConditional %m6_jlt, ^m6_jb, ^m6_je\n"
      << "                ^m6_jb:\n"
      << "                  %m6_kwd = spirv.IMul %m6_kw, %dW : i32\n"
      << "                  %m6_wc = spirv.IAdd %m6_wb, %m6_kwd : i32\n"
      << "                  %m6_wok = spirv.ULessThan %m6_wc, %W : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %m6_wok, ^m6_wgo, ^m6_we\n"
      << "                  ^m6_wgo:\n"
      << "                    %m6_iel = spirv.IAdd %m6_ir, %m6_wc : i32\n"
      << "                    %m6_wel = spirv.IAdd %m6_wr, %m6_kw : i32\n";
  emit_load_dt("m6x", "%b2_f32", "%b2_i16", "%m6_iel", "%m6_x");
  emit_load_dt("m6w", "%b3_f32", "%b3_i16", "%m6_wel", "%m6_w");
  out << "                    %m6_a = spirv.Load \"Function\" %v_acc : f32\n"
      << "                    %m6_an = spirv.GL.Fma %m6_x, %m6_w, %m6_a : f32\n"
      << "                    spirv.Store \"Function\" %v_acc, %m6_an : f32\n"
      << "                    spirv.Branch ^m6_we\n"
      << "                  ^m6_we:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^m6_jc\n"
      << "                ^m6_jc:\n"
      << "                  %m6_kwn = spirv.IAdd %m6_kw, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %m6_kwn : i32\n"
      << "                  spirv.Branch ^m6_jh\n"
      << "                ^m6_je:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^m6_he\n"
      << "              ^m6_he:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m6_ic\n"
      << "            ^m6_ic:\n"
      << "              %m6_khn = spirv.IAdd %m6_kh, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %m6_khn : i32\n"
      << "              spirv.Branch ^m6_ih\n"
      << "            ^m6_ie:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %m6_fin = spirv.Load \"Function\" %v_acc : f32\n";
  emit_store_dt("m6", "%gidx", "%m6_fin");
  out << "            spirv.Branch ^m6_end\n"
      << "          ^m6_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m68_d\n"
      << "        ^m78:\n"
      << "          %is_m7 = spirv.IEqual %mode, %c7 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_m7, ^mode7, ^mode8\n"
      // =========================================================================
      // Mode 7: DepthwiseConv2d bwd_in (total_items = N*C_in*H*W, 0 atomics)
      // =========================================================================
      << "          ^mode7:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %gidx_ok, ^m7_go, ^m7_end\n"
      << "            ^m7_go:\n"
      << "              %m7_w = spirv.UMod %gidx, %W_safe : i32\n"
      << "              %m7_t0 = spirv.UDiv %gidx, %W_safe : i32\n"
      << "              %m7_h = spirv.UMod %m7_t0, %H_safe : i32\n"
      << "              %m7_t1 = spirv.UDiv %m7_t0, %H_safe : i32\n"
      << "              %m7_ci = spirv.UMod %m7_t1, %cin_safe : i32\n"
      << "              %m7_n = spirv.UDiv %m7_t1, %cin_safe : i32\n"
      << "              %m7_him = spirv.IAdd %m7_h, %padH : i32\n"
      << "              %m7_wim = spirv.IAdd %m7_w, %padW : i32\n"
      << "              %m7_khm1 = spirv.ISub %kH, %c1 : i32\n"
      << "              %m7_khd = spirv.IMul %m7_khm1, %dH : i32\n"
      << "              %m7_keh = spirv.IAdd %m7_khd, %c1 : i32\n"
      << "              %m7_kwm1 = spirv.ISub %kW, %c1 : i32\n"
      << "              %m7_kwd = spirv.IMul %m7_kwm1, %dW : i32\n"
      << "              %m7_kew = spirv.IAdd %m7_kwd, %c1 : i32\n"
      << "              %m7_hlt = spirv.ULessThan %m7_him, %m7_keh : i32\n"
      << "              %m7_hsb = spirv.ISub %m7_him, %m7_keh : i32\n"
      << "              %m7_hsd = spirv.UDiv %m7_hsb, %sH_safe : i32\n"
      << "              %m7_hsr = spirv.IAdd %m7_hsd, %c1 : i32\n"
      << "              %m7_ohs = spirv.Select %m7_hlt, %c0, %m7_hsr : i1, i32\n"
      << "              %m7_hed = spirv.UDiv %m7_him, %sH_safe : i32\n"
      << "              %m7_her = spirv.IAdd %m7_hed, %c1 : i32\n"
      << "              %m7_hel = spirv.ULessThan %m7_her, %oH : i32\n"
      << "              %m7_ohe = spirv.Select %m7_hel, %m7_her, %oH : i1, i32\n"
      << "              %m7_wlt = spirv.ULessThan %m7_wim, %m7_kew : i32\n"
      << "              %m7_wsb = spirv.ISub %m7_wim, %m7_kew : i32\n"
      << "              %m7_wsd = spirv.UDiv %m7_wsb, %sW_safe : i32\n"
      << "              %m7_wsr = spirv.IAdd %m7_wsd, %c1 : i32\n"
      << "              %m7_ows = spirv.Select %m7_wlt, %c0, %m7_wsr : i1, i32\n"
      << "              %m7_wed = spirv.UDiv %m7_wim, %sW_safe : i32\n"
      << "              %m7_wer = spirv.IAdd %m7_wed, %c1 : i32\n"
      << "              %m7_wel = spirv.ULessThan %m7_wer, %oW : i32\n"
      << "              %m7_owe = spirv.Select %m7_wel, %m7_wer, %oW : i1, i32\n"
      << "              %m7_co0 = spirv.IMul %m7_ci, %dm_raw : i32\n"
      << "              %m7_nco0 = spirv.IMul %m7_n, %C_out : i32\n"
      << "              spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_m, %c0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^m7_mh\n"
      << "              ^m7_mh:\n"
      << "                %m7_m = spirv.Load \"Function\" %v_m : i32\n"
      << "                %m7_mlt = spirv.ULessThan %m7_m, %dm_raw : i32\n"
      << "                spirv.BranchConditional %m7_mlt, ^m7_mb, ^m7_me\n"
      << "              ^m7_mb:\n"
      << "                %m7_co = spirv.IAdd %m7_co0, %m7_m : i32\n"
      << "                %m7_nco = spirv.IAdd %m7_nco0, %m7_co : i32\n"
      << "                %m7_gp = spirv.IMul %m7_nco, %oHW : i32\n"
      << "                %m7_wb0 = spirv.IMul %m7_co, %kHW : i32\n"
      << "                spirv.Store \"Function\" %v_i, %m7_ohs : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^m7_ih\n"
      << "                ^m7_ih:\n"
      << "                  %m7_oh = spirv.Load \"Function\" %v_i : i32\n"
      << "                  %m7_ilt = spirv.ULessThan %m7_oh, %m7_ohe : i32\n"
      << "                  spirv.BranchConditional %m7_ilt, ^m7_ib, ^m7_ie\n"
      << "                ^m7_ib:\n"
      << "                  %m7_ohs0 = spirv.IMul %m7_oh, %sH : i32\n"
      << "                  %m7_dh = spirv.ISub %m7_him, %m7_ohs0 : i32\n"
      << "                  %m7_dhr = spirv.UMod %m7_dh, %dH_safe : i32\n"
      << "                  %m7_dhok = spirv.IEqual %m7_dhr, %c0 : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %m7_dhok, ^m7_hgo, ^m7_he\n"
      << "                  ^m7_hgo:\n"
      << "                    %m7_kh = spirv.UDiv %m7_dh, %dH_safe : i32\n"
      << "                    %m7_wkw = spirv.IMul %m7_kh, %kW : i32\n"
      << "                    %m7_wr = spirv.IAdd %m7_wb0, %m7_wkw : i32\n"
      << "                    %m7_gr0 = spirv.IMul %m7_oh, %oW : i32\n"
      << "                    %m7_gr = spirv.IAdd %m7_gp, %m7_gr0 : i32\n"
      << "                    spirv.Store \"Function\" %v_j, %m7_ows : i32\n"
      << "                    spirv.mlir.loop {\n"
      << "                      spirv.Branch ^m7_jh\n"
      << "                    ^m7_jh:\n"
      << "                      %m7_ow = spirv.Load \"Function\" %v_j : i32\n"
      << "                      %m7_jlt = spirv.ULessThan %m7_ow, %m7_owe : i32\n"
      << "                      spirv.BranchConditional %m7_jlt, ^m7_jb, ^m7_je\n"
      << "                    ^m7_jb:\n"
      << "                      %m7_ows0 = spirv.IMul %m7_ow, %sW : i32\n"
      << "                      %m7_dw = spirv.ISub %m7_wim, %m7_ows0 : i32\n"
      << "                      %m7_dwr = spirv.UMod %m7_dw, %dW_safe : i32\n"
      << "                      %m7_dwok = spirv.IEqual %m7_dwr, %c0 : i32\n"
      << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %m7_dwok, ^m7_wgo, ^m7_we\n"
      << "                      ^m7_wgo:\n"
      << "                        %m7_kw = spirv.UDiv %m7_dw, %dW_safe : i32\n"
      << "                        %m7_gel = spirv.IAdd %m7_gr, %m7_ow : i32\n"
      << "                        %m7_wtel = spirv.IAdd %m7_wr, %m7_kw : i32\n";
  emit_load_dt("m7g", "%b2_f32", "%b2_i16", "%m7_gel", "%m7_go");
  emit_load_dt("m7w", "%b3_f32", "%b3_i16", "%m7_wtel", "%m7_wt");
  out << "                        %m7_a = spirv.Load \"Function\" %v_acc : f32\n"
      << "                        %m7_an = spirv.GL.Fma %m7_go, %m7_wt, %m7_a : f32\n"
      << "                        spirv.Store \"Function\" %v_acc, %m7_an : f32\n"
      << "                        spirv.Branch ^m7_we\n"
      << "                      ^m7_we:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      spirv.Branch ^m7_jc\n"
      << "                    ^m7_jc:\n"
      << "                      %m7_own = spirv.IAdd %m7_ow, %c1 : i32\n"
      << "                      spirv.Store \"Function\" %v_j, %m7_own : i32\n"
      << "                      spirv.Branch ^m7_jh\n"
      << "                    ^m7_je:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^m7_he\n"
      << "                  ^m7_he:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^m7_ic\n"
      << "                ^m7_ic:\n"
      << "                  %m7_ohn = spirv.IAdd %m7_oh, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_i, %m7_ohn : i32\n"
      << "                  spirv.Branch ^m7_ih\n"
      << "                ^m7_ie:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^m7_mc\n"
      << "              ^m7_mc:\n"
      << "                %m7_mn = spirv.IAdd %m7_m, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_m, %m7_mn : i32\n"
      << "                spirv.Branch ^m7_mh\n"
      << "              ^m7_me:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %m7_fin = spirv.Load \"Function\" %v_acc : f32\n";
  emit_store_dt("m7", "%gidx", "%m7_fin");
  out << "              spirv.Branch ^m7_end\n"
      << "            ^m7_end:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m78_d\n"
      // =========================================================================
      // Mode 8: DepthwiseConv2d bwd_wt (1 Wave32/item, grid_x = ceil(total_items/4),
      // 0 B LDS, 0 atomics, pure Wave32 ShuffleXor sum!)
      // =========================================================================
      << "          ^mode8:\n"
      << "            %m8_w4 = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "            %m8_item = spirv.IAdd %m8_w4, %warp : i32\n"
      << "            %m8_ok = spirv.ULessThan %m8_item, %total_items : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %m8_ok, ^m8_go, ^m8_end\n"
      << "            ^m8_go:\n"
      << "              %m8_kw = spirv.UMod %m8_item, %kW_safe : i32\n"
      << "              %m8_t0 = spirv.UDiv %m8_item, %kW_safe : i32\n"
      << "              %m8_kh = spirv.UMod %m8_t0, %kH_safe : i32\n"
      << "              %m8_co = spirv.UDiv %m8_t0, %kH_safe : i32\n"
      << "              %m8_ci = spirv.UDiv %m8_co, %dm_safe : i32\n"
      << "              %m8_R = spirv.IMul %N, %oHW : i32\n"
      << "              %m8_in_c = spirv.IMul %m8_ci, %HW : i32\n"
      << "              %m8_in_ns = spirv.IMul %divisor_or_cin, %HW : i32\n"
      << "              %m8_go_c = spirv.IMul %m8_co, %oHW : i32\n"
      << "              %m8_go_ns = spirv.IMul %C_out, %oHW : i32\n"
      << "              %m8_khd = spirv.IMul %m8_kh, %dH : i32\n"
      << "              %m8_ho = spirv.ISub %m8_khd, %padH : i32\n"
      << "              %m8_kwd = spirv.IMul %m8_kw, %dW : i32\n"
      << "              %m8_wo = spirv.ISub %m8_kwd, %padW : i32\n"
      << "              spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_i, %lane : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^m8_lh\n"
      << "              ^m8_lh:\n"
      << "                %m8_r = spirv.Load \"Function\" %v_i : i32\n"
      << "                %m8_lt = spirv.ULessThan %m8_r, %m8_R : i32\n"
      << "                spirv.BranchConditional %m8_lt, ^m8_lb, ^m8_le\n"
      << "              ^m8_lb:\n"
      << "                %m8_n = spirv.UDiv %m8_r, %oHW_safe : i32\n"
      << "                %m8_no = spirv.IMul %m8_n, %oHW : i32\n"
      << "                %m8_rem = spirv.ISub %m8_r, %m8_no : i32\n"
      << "                %m8_oh = spirv.UDiv %m8_rem, %oW_safe : i32\n"
      << "                %m8_ohw = spirv.IMul %m8_oh, %oW : i32\n"
      << "                %m8_ow = spirv.ISub %m8_rem, %m8_ohw : i32\n"
      << "                %m8_ohs = spirv.IMul %m8_oh, %sH : i32\n"
      << "                %m8_hc = spirv.IAdd %m8_ohs, %m8_ho : i32\n"
      << "                %m8_ows = spirv.IMul %m8_ow, %sW : i32\n"
      << "                %m8_wc = spirv.IAdd %m8_ows, %m8_wo : i32\n"
      << "                %m8_hok = spirv.ULessThan %m8_hc, %H : i32\n"
      << "                %m8_wok = spirv.ULessThan %m8_wc, %W : i32\n"
      << "                %m8_in = spirv.LogicalAnd %m8_hok, %m8_wok : i1\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %m8_in, ^m8_hit, ^m8_he\n"
      << "                ^m8_hit:\n"
      << "                  %m8_in0 = spirv.IMul %m8_n, %m8_in_ns : i32\n"
      << "                  %m8_in1 = spirv.IAdd %m8_in0, %m8_in_c : i32\n"
      << "                  %m8_hw = spirv.IMul %m8_hc, %W : i32\n"
      << "                  %m8_in2 = spirv.IAdd %m8_in1, %m8_hw : i32\n"
      << "                  %m8_iel = spirv.IAdd %m8_in2, %m8_wc : i32\n"
      << "                  %m8_go0 = spirv.IMul %m8_n, %m8_go_ns : i32\n"
      << "                  %m8_go1 = spirv.IAdd %m8_go0, %m8_go_c : i32\n"
      << "                  %m8_gel = spirv.IAdd %m8_go1, %m8_rem : i32\n";
  emit_load_dt("m8x", "%b2_f32", "%b2_i16", "%m8_iel", "%m8_x");
  emit_load_dt("m8g", "%b3_f32", "%b3_i16", "%m8_gel", "%m8_g");
  out << "                  %m8_a = spirv.Load \"Function\" %v_acc : f32\n"
      << "                  %m8_an = spirv.GL.Fma %m8_x, %m8_g, %m8_a : f32\n"
      << "                  spirv.Store \"Function\" %v_acc, %m8_an : f32\n"
      << "                  spirv.Branch ^m8_he\n"
      << "                ^m8_he:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^m8_lc\n"
      << "              ^m8_lc:\n"
      << "                %m8_rn = spirv.IAdd %m8_r, %c32 : i32\n"
      << "                spirv.Store \"Function\" %v_i, %m8_rn : i32\n"
      << "                spirv.Branch ^m8_lh\n"
      << "              ^m8_le:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %m8_s0 = spirv.Load \"Function\" %v_acc : f32\n"
      << "              %m8_sh16 = spirv.GroupNonUniformShuffleXor <Subgroup> %m8_s0, %c16 : f32, i32\n"
      << "              %m8_a16 = spirv.FAdd %m8_s0, %m8_sh16 : f32\n"
      << "              %m8_sh8 = spirv.GroupNonUniformShuffleXor <Subgroup> %m8_a16, %c8 : f32, i32\n"
      << "              %m8_a8 = spirv.FAdd %m8_a16, %m8_sh8 : f32\n"
      << "              %m8_sh4 = spirv.GroupNonUniformShuffleXor <Subgroup> %m8_a8, %c4 : f32, i32\n"
      << "              %m8_a4 = spirv.FAdd %m8_a8, %m8_sh4 : f32\n"
      << "              %m8_sh2 = spirv.GroupNonUniformShuffleXor <Subgroup> %m8_a4, %c2 : f32, i32\n"
      << "              %m8_a2 = spirv.FAdd %m8_a4, %m8_sh2 : f32\n"
      << "              %m8_sh1 = spirv.GroupNonUniformShuffleXor <Subgroup> %m8_a2, %c1 : f32, i32\n"
      << "              %m8_tot = spirv.FAdd %m8_a2, %m8_sh1 : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %lane0, ^m8_st, ^m8_ste\n"
      << "              ^m8_st:\n";
  emit_store_dt("m8", "%m8_item", "%m8_tot");
  out << "                spirv.Branch ^m8_ste\n"
      << "              ^m8_ste:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m8_end\n"
      << "            ^m8_end:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m78_d\n"
      << "          ^m78_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m68_d\n"
      << "        ^m68_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m48_d\n"
      << "      ^m48_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^m_all_d\n"
      << "    ^m_all_d:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg2_f32, @arg3_f32, @arg3_i32";
  for (std::size_t i = 0U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

LoweringResult emit_general_structured_spirv(const compiler::Kernel& kernel,
                                             GeneralStructuredKind kind,
                                             const std::array<std::uint32_t, 3>& workgroup_size,
                                             SpirvLoweredModule* module) {
  try {
    const bool direct_coopmat =
        (kind == GeneralStructuredKind::gemm_f16 || kind == GeneralStructuredKind::gemm_bias_f16) &&
        workgroup_size[0] == 128U && workgroup_size[1] == 1U && workgroup_size[2] == 1U;
    const bool direct_batched_coopmat =
        kind == GeneralStructuredKind::batched_gemm_f16 &&
        workgroup_size[0] == 128U && workgroup_size[1] == 1U && workgroup_size[2] == 1U;
    const bool direct_f32_bf16_gemm =
        (kind == GeneralStructuredKind::gemm_f32 || kind == GeneralStructuredKind::gemm_bias_f32 ||
         kind == GeneralStructuredKind::gemm_bf16 ||
         kind == GeneralStructuredKind::gemm_bias_bf16 ||
         kind == GeneralStructuredKind::batched_gemm_f32 ||
         kind == GeneralStructuredKind::batched_gemm_bf16) &&
        workgroup_size[0] == 128U && workgroup_size[1] == 1U && workgroup_size[2] == 1U;
    const bool direct_fmha_fwd =
        kind == GeneralStructuredKind::fmha_fwd &&
        workgroup_size[0] == 128U && workgroup_size[1] == 1U && workgroup_size[2] == 1U;
    const bool direct_fmha_fwd_coopmat =
        kind == GeneralStructuredKind::fmha_fwd_coopmat &&
        workgroup_size[0] == 128U && workgroup_size[1] == 1U && workgroup_size[2] == 1U;
    const bool direct_fmha_bwd =
        kind == GeneralStructuredKind::fmha_bwd &&
        workgroup_size[0] == 128U && workgroup_size[1] == 1U && workgroup_size[2] == 1U;
  const bool direct_fmha_bwd_coopmat =
      kind == GeneralStructuredKind::fmha_bwd_coopmat &&
      workgroup_size[0] == 128U && workgroup_size[1] == 1U && workgroup_size[2] == 1U;
  const bool direct_im2col_col2im =
      kind == GeneralStructuredKind::im2col_col2im &&
      workgroup_size[0] == 128U && workgroup_size[1] == 1U && workgroup_size[2] == 1U;
  const bool direct_batchnorm =
      kind == GeneralStructuredKind::batchnorm &&
      workgroup_size[0] == 128U && workgroup_size[1] == 1U && workgroup_size[2] == 1U;
  const bool direct_pool2d =
      kind == GeneralStructuredKind::pool2d &&
      workgroup_size[0] == 128U && workgroup_size[1] == 1U && workgroup_size[2] == 1U;
  if (direct_coopmat || direct_batched_coopmat || direct_f32_bf16_gemm || direct_fmha_fwd ||
      direct_fmha_fwd_coopmat || direct_fmha_bwd || direct_fmha_bwd_coopmat ||
      direct_im2col_col2im || direct_batchnorm || direct_pool2d) {
    const auto source =
        direct_batchnorm
            ? build_general_batchnorm_spirv_mlir(kernel)
            : (direct_pool2d
                   ? build_general_pool2d_spirv_mlir(kernel)
                   : (direct_im2col_col2im
                          ? build_general_im2col_col2im_spirv_mlir(kernel)
                          : (direct_fmha_fwd_coopmat
                                 ? build_general_fmha_fwd_coopmat_spirv_mlir(kernel)
                                 : (direct_fmha_fwd
                                        ? build_general_fmha_fwd_wave32_spirv_mlir(kernel)
                                        : (direct_fmha_bwd_coopmat
                                               ? build_general_fmha_bwd_coopmat_spirv_mlir(kernel)
                                               : (direct_fmha_bwd
                                                      ? build_general_fmha_bwd_wave32_spirv_mlir(kernel)
                                                      : (direct_coopmat
                                                             ? build_general_gemm_f16_coopmat_spirv_mlir(
                                                                   kernel,
                                                                   kind == GeneralStructuredKind::gemm_bias_f16)
                                                             : (direct_batched_coopmat
                                                                    ? build_general_batched_gemm_f16_coopmat_spirv_mlir(
                                                                          kernel)
                                                                    : build_general_gemm_f32_bf16_spirv_mlir(
                                                                          kernel,
                                                                          kind == GeneralStructuredKind::gemm_bf16 ||
                                                                              kind == GeneralStructuredKind::gemm_bias_bf16 ||
                                                                              kind == GeneralStructuredKind::batched_gemm_bf16,
                                                                          kind == GeneralStructuredKind::gemm_bias_f32 ||
                                                                              kind == GeneralStructuredKind::gemm_bias_bf16,
                                                                          kind == GeneralStructuredKind::batched_gemm_f32 ||
                                                                              kind == GeneralStructuredKind::batched_gemm_bf16)))))))));
      mlir::DialectRegistry registry;
      registry.insert<mlir::spirv::SPIRVDialect>();
      mlir::MLIRContext context(registry);
      std::string diagnostics;
      const auto handler = context.getDiagEngine().registerHandler(
          [&diagnostics](mlir::Diagnostic& diagnostic) {
            std::string loc;
            llvm::raw_string_ostream ls(loc);
            diagnostic.getLocation().print(ls);
            ls.flush();
            diagnostics += loc + ": " + diagnostic_text(diagnostic);
            diagnostics.push_back('\n');
            return mlir::success();
          });
      mlir::ParserConfig parser_config(&context);
      auto parsed = mlir::parseSourceString<mlir::spirv::ModuleOp>(source, parser_config,
                                                                   "metaflux-coopmat-kernel");
      if (!parsed) {
        context.getDiagEngine().eraseHandler(handler);
        return {.status = LoweringStatus::invalid_kernel,
                .diagnostic = "coopmat SPIR-V MLIR parse failed: " + diagnostics};
      }
      llvm::SmallVector<std::uint32_t, 0> binary;
      if (mlir::failed(mlir::spirv::serialize(*parsed, binary))) {
        context.getDiagEngine().eraseHandler(handler);
        return {.status = LoweringStatus::unsupported_semantics,
                .diagnostic = "coopmat SPIR-V serialization failed: " + diagnostics};
      }
      context.getDiagEngine().eraseHandler(handler);
      module->mlir_text = source;
      module->spirv_binary.assign(binary.begin(), binary.end());
      module->reflection.builtin_flags |= kReflectionBuiltinLocalInvocationId |
                                          kReflectionBuiltinWorkgroupId |
                                          kReflectionBuiltinWorkgroupSize;
      apply_general_binding_roles(kernel, *module);
      if (direct_fmha_fwd || direct_fmha_fwd_coopmat || direct_pool2d) {
        module->reflection.argument_roles[1] = kBindingRoleWrite;
      }
      if (direct_fmha_bwd_coopmat) {
        module->reflection.argument_roles[7] = kBindingRoleWrite;
      }
      if (direct_batchnorm) {
        module->reflection.argument_roles[1] = kBindingRoleWrite;
        module->reflection.argument_roles[2] = kBindingRoleWrite;
        module->reflection.argument_roles[3] = kBindingRoleWrite;
      }
      return {.status = LoweringStatus::success, .diagnostic = {}};
    }
    const auto source = build_general_structured_mlir(kernel, kind, workgroup_size);
    module->mlir_text = source;
    mlir::DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect, mlir::gpu::GPUDialect,
                    mlir::math::MathDialect, mlir::memref::MemRefDialect, mlir::scf::SCFDialect,
                    mlir::spirv::SPIRVDialect>();
    mlir::spirv::registerSPIRVTargetInterfaceExternalModels(registry);
    mlir::MLIRContext context(registry);
    std::string diagnostics;
    const auto handler = context.getDiagEngine().registerHandler(
        [&diagnostics](mlir::Diagnostic& diagnostic) {
          std::string loc;
          llvm::raw_string_ostream ls(loc);
          diagnostic.getLocation().print(ls);
          ls.flush();
          diagnostics += loc + ": " + diagnostic_text(diagnostic);
          diagnostics.push_back('\n');
          return mlir::success();
        });
    mlir::ParserConfig parser_config(&context);
    auto parsed = mlir::parseSourceString<mlir::ModuleOp>(source, parser_config, "metaflux-kernel");
    if (!parsed) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::invalid_kernel,
              .diagnostic = "general structured MLIR parse failed: " + diagnostics + "\n---MLIR---\n" + source};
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
              .diagnostic = "general structured MLIR GPU-to-SPIR-V conversion failed: " +
                            diagnostics};
    }

    mlir::Operation* spirv_operation = nullptr;
    parsed->walk([&spirv_operation](mlir::spirv::ModuleOp candidate) {
      if (spirv_operation == nullptr) {
        spirv_operation = candidate.getOperation();
      }
    });
    auto spirv_module = llvm::dyn_cast_or_null<mlir::spirv::ModuleOp>(spirv_operation);
    if (!spirv_module) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::unsupported_semantics,
              .diagnostic = "general structured MLIR conversion produced no SPIR-V module"};
    }

    const auto target_environment =
        parsed->getOperation()->getAttrOfType<mlir::spirv::TargetEnvAttr>("spirv.target_env");
    if (!target_environment) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::unsupported_semantics,
              .diagnostic = "general structured SPIR-V serialization target environment missing"};
    }
    spirv_module.setVceTripleAttr(target_environment.getTripleAttr());
    const auto no_contraction_attr = mlir::UnitAttr::get(&context);
    spirv_module.walk([&](mlir::Operation* op) {
      if (llvm::isa<mlir::spirv::FConvertOp, mlir::spirv::FAddOp, mlir::spirv::FSubOp,
                    mlir::spirv::FMulOp, mlir::spirv::FDivOp>(op)) {
        op->setAttr("no_contraction", no_contraction_attr);
      }
    });

    llvm::SmallVector<std::uint32_t, 0> binary;
    if (mlir::failed(mlir::spirv::serialize(spirv_module, binary))) {
      context.getDiagEngine().eraseHandler(handler);
      return {.status = LoweringStatus::unsupported_semantics,
              .diagnostic = "general structured SPIR-V serialization failed: " + diagnostics};
    }
    std::string lowered_text;
    llvm::raw_string_ostream text_stream(lowered_text);
    parsed->print(text_stream);
    text_stream.flush();
    context.getDiagEngine().eraseHandler(handler);
    module->mlir_text = std::move(lowered_text);
    module->spirv_binary.assign(binary.begin(), binary.end());
    module->reflection.builtin_flags |= kReflectionBuiltinLocalInvocationId |
                                        kReflectionBuiltinWorkgroupId |
                                        kReflectionBuiltinWorkgroupSize;
    apply_general_binding_roles(kernel, *module);
    if (kind == GeneralStructuredKind::nll_loss_f32 ||
        kind == GeneralStructuredKind::nll_loss_bf16 ||
        kind == GeneralStructuredKind::norm_bwd_f32 ||
        kind == GeneralStructuredKind::norm_bwd_bf16 ||
        kind == GeneralStructuredKind::amp_gradscaler_f32 ||
        kind == GeneralStructuredKind::fmha_fwd) {
      module->reflection.argument_roles[1] = kBindingRoleWrite;
    }
    return {.status = LoweringStatus::success, .diagnostic = {}};
  } catch (const std::exception& error) {
    return {.status = LoweringStatus::resource_exhausted,
            .diagnostic =
                std::string("general structured MLIR/SPIR-V emission failed: ") + error.what()};
  } catch (...) {
    return {.status = LoweringStatus::resource_exhausted,
            .diagnostic = "general structured MLIR/SPIR-V emission failed with unknown exception"};
  }
}

LoweringResult emit_actual_spirv(const compiler::Kernel& kernel,
                                 const std::array<std::uint32_t, 3>& workgroup_size,
                                 SpirvLoweredModule* module) {
  const auto structured_kind = classify_general_structured_kernel(kernel);
  if (structured_kind != GeneralStructuredKind::none) {
    return emit_general_structured_spirv(kernel, structured_kind, workgroup_size, module);
  }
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
    // No verified template form matches; try the restricted general
    // straight-line lowering before classifying the kernel unsupported.
    const auto general = analyze_general_kernel(kernel);
    if (!general.supported) {
      return {.status = LoweringStatus::unsupported_semantics,
              .diagnostic = "actual MLIR/SPIR-V emission currently supports verified u32 "
                            "Add/Sub/Multiply/MadLo/MultiplyWide, f32 Add/Sub/Multiply/Mad/Fma, "
                            "u32<->f32 and u16<->f32 conversions, f32/u32 predicates, and Copy "
                            "forms; " +
                            general.diagnostic};
    }
    return emit_general_spirv(kernel, workgroup_size, general, module);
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
    // Preserve exact IEEE-754 rounding boundaries (preventing Mesa RADV NIR from
    // cancelling f2f64(f2f32(x)), rewriting a/b into a*(1/b), or contracting mul+add).
    const auto no_contraction_attr = mlir::UnitAttr::get(&context);
    spirv_module.walk([&](mlir::Operation* op) {
      if (llvm::isa<mlir::spirv::FConvertOp, mlir::spirv::FAddOp, mlir::spirv::FSubOp,
                    mlir::spirv::FMulOp, mlir::spirv::FDivOp>(op)) {
        op->setAttr("no_contraction", no_contraction_attr);
      }
    });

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
  const auto structured_kind = classify_general_structured_kernel(kernel);
  const bool structured_uses_workgroup =
      structured_kind == GeneralStructuredKind::gemm_f32 ||
      structured_kind == GeneralStructuredKind::gemm_bias_f32 ||
      structured_kind == GeneralStructuredKind::gemm_f16 ||
      structured_kind == GeneralStructuredKind::gemm_bias_f16 ||
      structured_kind == GeneralStructuredKind::gemm_bf16 ||
      structured_kind == GeneralStructuredKind::gemm_bias_bf16 ||
      structured_kind == GeneralStructuredKind::batched_gemm_f32 ||
      structured_kind == GeneralStructuredKind::batched_gemm_f16 ||
      structured_kind == GeneralStructuredKind::batched_gemm_bf16 ||
      structured_kind == GeneralStructuredKind::fmha_fwd_coopmat ||
      structured_kind == GeneralStructuredKind::fmha_bwd_coopmat ||
      structured_kind == GeneralStructuredKind::batchnorm;
  if (!kernel.shared_allocations.empty() || structured_uses_workgroup) {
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
  reflection.has_workgroup_storage = !kernel.shared_allocations.empty() || structured_uses_workgroup;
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
  case SpirvSemanticOpcode::select_f32:
    return "select_f32";
  case SpirvSemanticOpcode::exp_f32:
    return "exp_f32";
  case SpirvSemanticOpcode::convert_f32_bf16:
    return "convert_f32_bf16";
  case SpirvSemanticOpcode::convert_bf16_f32:
    return "convert_bf16_f32";
  case SpirvSemanticOpcode::return_value:
    return "return";
  }
  return "unknown";
}

} // namespace metaflux::backend::vulkan
