#include "metaflux/backend/vulkan_lowering.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace {

using metaflux::backend::vulkan::LoweringStatus;
using metaflux::backend::vulkan::SpirvLoweredModule;
using metaflux::backend::vulkan::SpirvSemanticOpcode;
using metaflux::compiler::Kernel;
using metaflux::compiler::Opcode;
using metaflux::compiler::Operation;
using metaflux::compiler::Parameter;
using metaflux::compiler::ParameterKind;
using metaflux::compiler::Register;
using metaflux::compiler::SpecialRegister;
using metaflux::compiler::ValueKind;

Operation op(Opcode opcode, std::uint32_t result, std::initializer_list<std::uint32_t> inputs,
             std::uint32_t attribute = 0U, bool flag = false) {
  Operation result_operation{
      .opcode = opcode,
      .result = result,
      .inputs = {},
      .input_count = static_cast<std::uint32_t>(inputs.size()),
      .attribute = attribute,
      .flag = flag,
  };
  std::size_t index = 0U;
  for (const auto input : inputs) {
    result_operation.inputs[index++] = input;
  }
  return result_operation;
}

Kernel add_kernel() {
  Kernel kernel{
      .name = "add_u32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate},
                    Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterAddress, 2U, {}, 2U),
                     op(Opcode::LoadParameterU32, 3U, {}, 3U),
                     op(Opcode::MoveSpecialU32, 4U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MoveSpecialU32, 5U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockIdX)),
                     op(Opcode::MoveSpecialU32, 6U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockDimX)),
                     op(Opcode::MadLoU32, 7U, {5U, 6U, 4U}),
                     op(Opcode::SetPredicateGeU32, 8U, {7U, 3U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {8U}, 18U),
                     op(Opcode::MultiplyWideU32, 9U, {7U}, 4U),
                     op(Opcode::AddGlobalAddress, 10U, {0U, 9U}),
                     op(Opcode::AddGlobalAddress, 11U, {1U, 9U}),
                     op(Opcode::AddGlobalAddress, 12U, {2U, 9U}),
                     op(Opcode::LoadGlobalU32, 13U, {11U}),
                     op(Opcode::LoadGlobalU32, 14U, {12U}),
                     op(Opcode::AddU32, 15U, {13U, 14U}),
                     op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {10U, 15U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
  return kernel;
}

Kernel copy_kernel() {
  Kernel kernel{
      .name = "copy_u32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate},
                    Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterU32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MoveSpecialU32, 4U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockIdX)),
                     op(Opcode::MoveSpecialU32, 5U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockDimX)),
                     op(Opcode::MadLoU32, 6U, {4U, 5U, 3U}),
                     op(Opcode::SetPredicateGeU32, 7U, {6U, 2U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {7U}, 14U),
                     op(Opcode::MultiplyWideU32, 8U, {6U}, 4U),
                     op(Opcode::AddGlobalAddress, 9U, {0U, 8U}),
                     op(Opcode::AddGlobalAddress, 10U, {1U, 8U}),
                     op(Opcode::LoadGlobalU32, 11U, {10U}),
                     op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {9U, 11U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
  return kernel;
}

Kernel arithmetic_kernel(Opcode opcode, const char* name) {
  Kernel kernel = add_kernel();
  kernel.name = name;
  kernel.operations[16] = op(opcode, 15U, {13U, 14U});
  return kernel;
}

Kernel arithmetic_mad_kernel() {
  Kernel kernel = add_kernel();
  kernel.name = "mad_lo_u32";
  kernel.operations[16] = op(Opcode::MadLoU32, 15U, {13U, 14U, 3U});
  return kernel;
}

Kernel multiply_wide_kernel(std::uint32_t multiplier = 7U) {
  return Kernel{
      .name = "multiply_wide_u32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate},
                    Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::GlobalAddress}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterU32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MoveSpecialU32, 4U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockIdX)),
                     op(Opcode::MoveSpecialU32, 5U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockDimX)),
                     op(Opcode::MadLoU32, 6U, {4U, 5U, 3U}),
                     op(Opcode::SetPredicateGeU32, 7U, {6U, 2U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {7U}, 16U),
                     op(Opcode::MultiplyWideU32, 8U, {6U}, 4U),
                     op(Opcode::AddGlobalAddress, 9U, {1U, 8U}),
                     op(Opcode::LoadGlobalU32, 10U, {9U}),
                     op(Opcode::MultiplyWideU32, 11U, {10U}, multiplier),
                     op(Opcode::MultiplyWideU32, 12U, {6U}, 8U),
                     op(Opcode::AddGlobalAddress, 13U, {0U, 12U}),
                     op(Opcode::StoreGlobalU64, metaflux::compiler::kNoValue, {13U, 11U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
}

Kernel arithmetic_f32_kernel(Opcode opcode, const char* name) {
  Kernel kernel = arithmetic_kernel(opcode, name);
  kernel.registers[13].kind = ValueKind::F32;
  kernel.registers[14].kind = ValueKind::F32;
  kernel.registers[15].kind = ValueKind::F32;
  kernel.operations[14] = op(Opcode::LoadGlobalF32, 13U, {11U});
  kernel.operations[15] = op(Opcode::LoadGlobalF32, 14U, {12U});
  kernel.operations[16] = opcode == Opcode::MadRnF32 || opcode == Opcode::FmaRnF32
                              ? op(opcode, 15U, {13U, 14U, 13U})
                              : op(opcode, 15U, {13U, 14U});
  kernel.operations[17] = op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {10U, 15U});
  return kernel;
}

Kernel unsupported_semantics_kernel() {
  // GridDimX has no general-form lowering, so the kernel must be classified
  // unsupported before any MLIR/SPIR-V emission.
  Kernel kernel = arithmetic_kernel(Opcode::AddU32, "unsupported_grid_dim_x");
  kernel.operations[6] = op(Opcode::MoveSpecialU32, 6U, {},
                            static_cast<std::uint32_t>(SpecialRegister::GridDimX));
  return kernel;
}

Kernel general_exp_f64_kernel() {
  Kernel kernel = arithmetic_kernel(Opcode::ExpF64, "general_exp_f64");
  kernel.registers[13].kind = ValueKind::F64;
  kernel.registers[14].kind = ValueKind::F64;
  kernel.registers[15].kind = ValueKind::F64;
  kernel.operations[10].attribute = 8U;
  kernel.operations[14] = op(Opcode::LoadGlobalF64, 13U, {11U});
  kernel.operations[15] = op(Opcode::LoadGlobalF64, 14U, {12U});
  kernel.operations[16] = op(Opcode::ExpF64, 15U, {13U});
  kernel.operations[17] = op(Opcode::StoreGlobalF64, metaflux::compiler::kNoValue, {10U, 15U});
  return kernel;
}

Kernel general_f64_norm_kernel() {
  // Exercises ScalarF64, LoadParameterF64, LoadGlobalF64, StoreGlobalF64,
  // Add/Sub/Mul/Div/SqrtRnF64, ConvertRnF64U32, and SelectF64 under spirv-val.
  Kernel kernel = arithmetic_kernel(Opcode::AddRnF64, "general_f64_norm");
  kernel.parameters.push_back(Parameter{.kind = ParameterKind::ScalarF64});
  kernel.registers[13].kind = ValueKind::F64;
  kernel.registers[14].kind = ValueKind::F64;
  kernel.registers[15].kind = ValueKind::F64;
  kernel.registers.push_back({ValueKind::F64, {}});       // 16: eps
  kernel.registers.push_back({ValueKind::F64, {}});       // 17: cvt f64.u32
  kernel.registers.push_back({ValueKind::F64, {}});       // 18: sub
  kernel.registers.push_back({ValueKind::F64, {}});       // 19: mul
  kernel.registers.push_back({ValueKind::F64, {}});       // 20: add eps
  kernel.registers.push_back({ValueKind::F64, {}});       // 21: sqrt
  kernel.registers.push_back({ValueKind::F64, {}});       // 22: div
  kernel.registers.push_back({ValueKind::Predicate, {}}); // 23: eq
  kernel.registers.push_back({ValueKind::F64, {}});       // 24: select
  kernel.operations[10].attribute = 8U;
  kernel.operations.resize(14U);
  kernel.operations.push_back(op(Opcode::LoadParameterF64, 16U, {}, 4U));
  kernel.operations.push_back(op(Opcode::LoadGlobalF64, 13U, {11U}));
  kernel.operations.push_back(op(Opcode::LoadGlobalF64, 14U, {12U}));
  kernel.operations.push_back(op(Opcode::ConvertRnF64U32, 17U, {3U}));
  kernel.operations.push_back(op(Opcode::SubRnF64, 18U, {13U, 14U}));
  kernel.operations.push_back(op(Opcode::MultiplyRnF64, 19U, {18U, 18U}));
  kernel.operations.push_back(op(Opcode::AddRnF64, 20U, {19U, 16U}));
  kernel.operations.push_back(op(Opcode::SqrtRnF64, 21U, {20U}));
  kernel.operations.push_back(op(Opcode::DivRnF64, 22U, {17U, 21U}));
  kernel.operations.push_back(op(Opcode::SetPredicateEqU32, 23U, {3U, 3U}));
  kernel.operations.push_back(op(Opcode::SelectF64, 24U, {22U, 13U, 23U}));
  kernel.operations.push_back(
      op(Opcode::StoreGlobalF64, metaflux::compiler::kNoValue, {10U, 24U}));
  kernel.operations.push_back(op(Opcode::Return, metaflux::compiler::kNoValue, {}));
  kernel.operations[9].attribute = static_cast<std::uint32_t>(kernel.operations.size() - 1U);
  return kernel;
}

Kernel general_exp_f32_kernel() {
  // One f32 input through the bit-exact expf general lowering: no verified
  // template form matches, so the kernel exercises the general emitter with
  // the 32-bit word scale construction and the fused reduction.
  Kernel kernel = arithmetic_kernel(Opcode::ExpF32, "general_exp_f32");
  kernel.registers[13].kind = ValueKind::F32;
  kernel.registers[14].kind = ValueKind::F32;
  kernel.registers[15].kind = ValueKind::F32;
  kernel.operations[14] = op(Opcode::LoadGlobalF32, 13U, {11U});
  kernel.operations[15] = op(Opcode::LoadGlobalF32, 14U, {12U});
  kernel.operations[16] = op(Opcode::ExpF32, 15U, {13U});
  kernel.operations[17] = op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {10U, 15U});
  return kernel;
}

Kernel general_extended_ops_kernel() {
  // Exercises AbsS32, ConvertRnF32S32, AbsF32, SqrtRnF32 -> DivRnF32 (with
  // NoContraction on FConvert), mixed f32/u32 32-bit buffer access, and
  // per-operation predicated StoreGlobalU32 under Khronos spirv-val.
  Kernel kernel = arithmetic_kernel(Opcode::AbsS32, "general_extended_ops");
  kernel.registers.push_back({ValueKind::F32, {}});        // 16: cvt f32.s32
  kernel.registers.push_back({ValueKind::F32, {}});        // 17: abs.f32
  kernel.registers.push_back({ValueKind::F32, {}});        // 18: sqrt.rn.f32
  kernel.registers.push_back({ValueKind::F32, {}});        // 19: div.rn.f32
  kernel.registers.push_back({ValueKind::F32, {}});        // 20: ld.global.f32 (mixed view)
  kernel.registers.push_back({ValueKind::Predicate, {}});  // 21: setp.lt.f32
  kernel.operations.resize(14U);
  kernel.operations.push_back(op(Opcode::LoadGlobalU32, 13U, {11U}));
  kernel.operations.push_back(op(Opcode::LoadGlobalF32, 20U, {11U}));
  kernel.operations.push_back(op(Opcode::MultiplyHiU32, 15U, {13U, 13U}));
  kernel.operations.push_back(op(Opcode::AbsS32, 14U, {15U}));
  kernel.operations.push_back(op(Opcode::ConvertRnF32S32, 16U, {14U}));
  kernel.operations.push_back(op(Opcode::AbsF32, 17U, {16U}));
  kernel.operations.push_back(op(Opcode::SqrtRnF32, 18U, {17U}));
  kernel.operations.push_back(op(Opcode::DivRnF32, 19U, {20U, 18U}));
  kernel.operations.push_back(op(Opcode::SetPredicateLtF32, 21U, {20U, 19U}));
  kernel.operations.push_back(op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {10U, 19U}));
  Operation pred_store = op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {10U, 13U});
  pred_store.predicate = 21U;
  pred_store.predicate_negated = true;
  kernel.operations.push_back(pred_store);
  kernel.operations.push_back(op(Opcode::Return, metaflux::compiler::kNoValue, {}));
  for (auto& operation : kernel.operations) {
    if (operation.opcode == Opcode::BranchIf) {
      operation.attribute = static_cast<std::uint32_t>(kernel.operations.size() - 1U);
    }
  }
  return kernel;
}

Kernel general_store_u8_kernel() {
  // Exercises StoreGlobalU8 (eq-i32 / gt-i32 / lt-f32 boolean storage) under
  // SPV_KHR_8bit_storage + Khronos spirv-val.
  Kernel kernel = arithmetic_kernel(Opcode::AddU32, "general_store_u8");
  kernel.registers.push_back({ValueKind::Predicate, {}});  // 16
  kernel.operations.resize(14U);
  kernel.operations.push_back(op(Opcode::LoadGlobalU32, 13U, {11U}));
  kernel.operations.push_back(op(Opcode::LoadGlobalU32, 14U, {12U}));
  kernel.operations.push_back(op(Opcode::SetPredicateEqU32, 16U, {13U, 14U}));
  kernel.operations.push_back(op(Opcode::SelectU32, 15U, {13U, 14U, 16U}));
  kernel.operations.push_back(op(Opcode::StoreGlobalU8, metaflux::compiler::kNoValue, {10U, 15U}));
  kernel.operations.push_back(op(Opcode::Return, metaflux::compiler::kNoValue, {}));
  for (auto& operation : kernel.operations) {
    if (operation.opcode == Opcode::BranchIf) {
      operation.attribute = static_cast<std::uint32_t>(kernel.operations.size() - 1U);
    }
  }
  return kernel;
}

Kernel conversion_kernel(Opcode opcode, const char* name) {
  Kernel kernel = add_kernel();
  kernel.name = name;
  const bool f32_from_u32 = opcode == Opcode::ConvertRnF32U32;
  const bool f32_from_u16 = opcode == Opcode::ConvertRnF32U16;
  const bool u16_from_f32 = opcode == Opcode::ConvertRnU16F32;
  kernel.registers[13].kind = (f32_from_u32 || f32_from_u16) ? ValueKind::U32 : ValueKind::F32;
  kernel.registers[14].kind = (f32_from_u32 || f32_from_u16) ? ValueKind::U32 : ValueKind::F32;
  kernel.registers[15].kind = (f32_from_u32 || f32_from_u16) ? ValueKind::F32 : ValueKind::U32;
  const auto load = f32_from_u32 ? Opcode::LoadGlobalU32 : f32_from_u16 ? Opcode::LoadGlobalU16 : Opcode::LoadGlobalF32;
  const auto store = (f32_from_u32 || f32_from_u16) ? Opcode::StoreGlobalF32 : u16_from_f32 ? Opcode::StoreGlobalU16 : Opcode::StoreGlobalU32;
  kernel.operations[14] = op(load, 13U, {11U});
  kernel.operations[15] = op(load, 14U, {12U});
  kernel.operations[16] = op(opcode, 15U, {13U});
  kernel.operations[17] = op(store, metaflux::compiler::kNoValue, {10U, 15U});
  return kernel;
}

Kernel predicate_f32_kernel() {
  return Kernel{
      .name = "predicate_lt_f32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarF32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::F32}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U64}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::F32},
                    Register{.kind = ValueKind::Predicate}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterF32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MultiplyWideU32, 4U, {3U}, 4U),
                     op(Opcode::AddGlobalAddress, 5U, {1U, 4U}),
                     op(Opcode::AddGlobalAddress, 6U, {0U, 4U}),
                     op(Opcode::LoadGlobalF32, 7U, {5U}),
                     op(Opcode::SetPredicateLtF32, 8U, {7U, 2U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {8U}, 11U, true),
                     op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {6U, 7U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
}

Kernel predicate_ge_u32_kernel() {
  return Kernel{
      .name = "predicate_ge_u32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U64}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterU32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MultiplyWideU32, 4U, {3U}, 4U),
                     op(Opcode::AddGlobalAddress, 5U, {1U, 4U}),
                     op(Opcode::AddGlobalAddress, 6U, {0U, 4U}),
                     op(Opcode::LoadGlobalU32, 7U, {5U}),
                     op(Opcode::SetPredicateGeU32, 8U, {7U, 2U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {8U}, 11U, true),
                     op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {6U, 7U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
}

Kernel predicate_eq_u32_kernel() {
  return Kernel{
      .name = "predicate_eq_u32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U64}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterU32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MultiplyWideU32, 4U, {3U}, 4U),
                     op(Opcode::AddGlobalAddress, 5U, {1U, 4U}),
                     op(Opcode::AddGlobalAddress, 6U, {0U, 4U}),
                     op(Opcode::LoadGlobalU32, 7U, {5U}),
                     op(Opcode::SetPredicateEqU32, 8U, {7U, 2U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {8U}, 11U, true),
                     op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {6U, 7U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
}

Kernel shared_barrier_kernel() {
  Kernel kernel{
      .name = "shared_reverse",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {metaflux::compiler::SharedAllocation{.words = 4U}},
      .registers = {Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::SharedAddress}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::SharedAddress}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::SharedAddress},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::GlobalAddress}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterU32, 1U, {}, 1U),
                     op(Opcode::LoadParameterU32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::LoadSharedAddress, 4U, {}, 0U),
                     op(Opcode::AddU32, 5U, {2U, 2U}),
                     op(Opcode::AddU32, 6U, {5U, 5U}),
                     op(Opcode::MultiplyLoU32, 7U, {3U, 6U}),
                     op(Opcode::AddSharedAddress, 8U, {4U, 7U}),
                     op(Opcode::AddU32, 9U, {3U, 2U}),
                     op(Opcode::SetPredicateEqU32, 10U, {2U, 2U}),
                     op(Opcode::BarrierSync, metaflux::compiler::kNoValue, {}),
                     op(Opcode::SubU32, 11U, {1U, 3U}),
                     op(Opcode::MultiplyLoU32, 12U, {11U, 6U}),
                     op(Opcode::AddSharedAddress, 13U, {4U, 12U}),
                     op(Opcode::LoadSharedU32, 14U, {13U}),
                     op(Opcode::MultiplyWideU32, 15U, {3U}, 4U),
                     op(Opcode::AddGlobalAddress, 16U, {0U, 15U}),
                     op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {16U, 14U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
  kernel.operations.insert(kernel.operations.begin() + 11U,
                           op(Opcode::StoreSharedU32, metaflux::compiler::kNoValue, {8U, 9U}));
  kernel.operations[11].predicate = 10U;
  return kernel;
}

mf_vulkan_capability_profile_v1 target() {
  mf_vulkan_capability_profile_v1 result{};
  result.struct_size = sizeof(result);
  result.abi_version = MF_VULKAN_CAPABILITY_ABI_VERSION_1;
  result.status = MF_VULKAN_PROBE_SUCCESS;
  result.api_version = MF_VULKAN_API_VERSION_1_3;
  result.vendor_id = 1U;
  result.queue_family_index = 0U;
  result.queue_count = 1U;
  result.subgroup_size_min = 32U;
  result.subgroup_size_max = 64U;
  result.max_compute_workgroup_invocations = 1024U;
  result.max_compute_workgroup_size[0] = 1024U;
  result.max_compute_workgroup_size[1] = 1024U;
  result.max_compute_workgroup_size[2] = 64U;
  result.max_storage_buffer_range = 1U;
  result.max_uniform_buffer_range = 1U;
  result.feature_flags = MF_VULKAN_FEATURE_BUFFER_DEVICE_ADDRESS;
  result.memory_tier_flags = MF_VULKAN_MEMORY_TIER_STAGING;
  result.memory_heap_count = 1U;
  result.memory_type_count = 1U;
  result.device_local_heap_bytes = 1U;
  result.host_visible_heap_bytes = 1U;
  result.device_uuid[0] = 1U;
  result.driver_uuid[0] = 1U;
  result.pipeline_cache_uuid[0] = 1U;
  std::strcpy(result.target_environment, "schema=metaflux.vulkan.target.v1");
  std::fill(std::begin(result.target_digest), std::end(result.target_digest), 0x4aU);
  return result;
}

mf_vulkan_capability_profile_v1 nvidia_target() {
  mf_vulkan_capability_profile_v1 result{};
  result.struct_size = sizeof(result);
  result.abi_version = MF_VULKAN_CAPABILITY_ABI_VERSION_1;
  result.status = MF_VULKAN_PROBE_SUCCESS;
  result.api_version = MF_VULKAN_API_VERSION_1_3;
  result.vendor_id = 0x10DEU;
  result.queue_family_index = 0U;
  result.queue_count = 1U;
  result.subgroup_size_min = 32U;
  result.subgroup_size_max = 32U;
  result.max_compute_workgroup_invocations = 1024U;
  result.max_compute_workgroup_size[0] = 1024U;
  result.max_compute_workgroup_size[1] = 1024U;
  result.max_compute_workgroup_size[2] = 64U;
  result.max_storage_buffer_range = 1U;
  result.max_uniform_buffer_range = 1U;
  result.feature_flags = MF_VULKAN_FEATURE_BUFFER_DEVICE_ADDRESS;
  result.memory_tier_flags = MF_VULKAN_MEMORY_TIER_STAGING;
  result.memory_heap_count = 1U;
  result.memory_type_count = 1U;
  result.device_local_heap_bytes = 1U;
  result.host_visible_heap_bytes = 1U;
  result.device_uuid[0] = 0xDEU;
  result.driver_uuid[0] = 0xDEU;
  result.pipeline_cache_uuid[0] = 0xDEU;
  std::strcpy(result.target_environment, "schema=metaflux.vulkan.target.v1");
  std::fill(std::begin(result.target_digest), std::end(result.target_digest), 0xBDU);
  return result;
}

bool valid_add_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      add_kernel(), profile, {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success && module.entry_point == "add_u32" &&
         module.instructions.size() == 19U && module.reflection.argument_count == 4U &&
         module.instructions[4].opcode == SpirvSemanticOpcode::builtin_local_invocation_id &&
         module.instructions[5].opcode == SpirvSemanticOpcode::builtin_workgroup_id &&
         module.instructions[6].opcode == SpirvSemanticOpcode::builtin_workgroup_size &&
         !module.reflection.has_workgroup_storage &&
         (module.reflection.builtin_flags &
          metaflux::backend::vulkan::kReflectionBuiltinLocalInvocationId) != 0U &&
         (module.reflection.builtin_flags &
          metaflux::backend::vulkan::kReflectionBuiltinWorkgroupId) != 0U &&
         (module.reflection.builtin_flags &
          metaflux::backend::vulkan::kReflectionBuiltinWorkgroupSize) != 0U &&
         module.canonical_text.find("spirv.branch_conditional") != std::string::npos &&
         module.canonical_text.find("spirv.builtin_workgroup_id result=5") !=
             std::string::npos &&
         module.canonical_text.find("spirv.builtin_workgroup_size result=6") !=
             std::string::npos &&
         module.canonical_text.find("spirv.store_global_u32") != std::string::npos &&
         module.canonical_text.find("schema=metaflux.vulkan.target.v1") != std::string::npos &&
         module.mlir_text.find("spirv.func @add_u32") != std::string::npos &&
         module.spirv_binary.size() > 5U &&
         module.spirv_binary[0] == 0x07230203U && module.spirv_binary[1] != 0U;
  if (!valid) {
    std::cerr << "Vulkan lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_copy_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      copy_kernel(), profile, {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success && module.entry_point == "copy_u32" &&
         module.instructions.size() == 15U && module.reflection.argument_count == 3U &&
         module.instructions[12].opcode == SpirvSemanticOpcode::load_global_u32 &&
         module.instructions[13].opcode == SpirvSemanticOpcode::store_global_u32 &&
         module.canonical_text.find("spirv.load_global_u32") != std::string::npos &&
         module.canonical_text.find("spirv.store_global_u32") != std::string::npos &&
         module.canonical_text.find("spirv.add_u32") == std::string::npos &&
         module.mlir_text.find("spirv.Store") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U &&
         module.spirv_binary[1] != 0U;
  if (!valid) {
    std::cerr << "Vulkan Copy lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_elementwise_u32_lowering() {
  const auto profile = target();
  const auto validate = [&profile](Opcode opcode, SpirvSemanticOpcode semantic,
                                   const char* mlir_opcode, const char* name) {
    SpirvLoweredModule module{};
    const auto result = metaflux::backend::vulkan::lower_kernel(
        arithmetic_kernel(opcode, name), profile, {8U, 1U, 1U}, &module);
    return result.status == LoweringStatus::success && module.instructions.size() == 19U &&
           module.instructions[16].opcode == semantic &&
           module.mlir_text.find(mlir_opcode) != std::string::npos &&
           module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  };
  return validate(Opcode::SubU32, SpirvSemanticOpcode::subtract_u32, "arith.subi",
                  "subtract_u32") &&
         validate(Opcode::MultiplyLoU32, SpirvSemanticOpcode::multiply_low_u32, "arith.muli",
                  "multiply_u32");
}

bool valid_mad_lo_u32_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      arithmetic_mad_kernel(), profile, {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success && module.instructions.size() == 19U &&
         module.instructions[16].opcode == SpirvSemanticOpcode::multiply_add_low_u32 &&
         module.mlir_text.find("spirv.IMul") != std::string::npos &&
         module.mlir_text.find("spirv.IAdd") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan MadLo lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_multiply_wide_u32_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      multiply_wide_kernel(7U), profile, {8U, 1U, 1U}, &module);
  const bool valid =
      result.status == LoweringStatus::success && module.instructions.size() == 17U &&
      module.instructions[12].opcode == SpirvSemanticOpcode::multiply_wide_u32 &&
      module.instructions[15].opcode == SpirvSemanticOpcode::store_global_u64 &&
      module.mlir_text.find("arith.extui") != std::string::npos &&
      module.mlir_text.find("arith.muli") != std::string::npos &&
      module.mlir_text.find("memref<?xi64") != std::string::npos &&
      module.mlir_text.find("arith.constant 7 : i64") != std::string::npos &&
      module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan MultiplyWide lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic
              << " instructions=" << module.instructions.size()
              << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_elementwise_f32_lowering() {
  const auto profile = target();
  const auto validate = [&profile](Opcode opcode, SpirvSemanticOpcode semantic,
                                   const char* mlir_opcode, const char* name) {
    SpirvLoweredModule module{};
    const auto result = metaflux::backend::vulkan::lower_kernel(
        arithmetic_f32_kernel(opcode, name), profile, {8U, 1U, 1U}, &module);
    const bool valid = result.status == LoweringStatus::success && module.instructions.size() == 19U &&
           module.instructions[14].opcode == SpirvSemanticOpcode::load_global_f32 &&
           module.instructions[16].opcode == semantic &&
           module.instructions[17].opcode == SpirvSemanticOpcode::store_global_f32 &&
           module.mlir_text.find("memref<?xf32") != std::string::npos &&
           module.mlir_text.find(mlir_opcode) != std::string::npos &&
           module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
    if (!valid) {
      std::cerr << "Vulkan F32 lowering failure: " << name
                << " status=" << metaflux::backend::vulkan::lowering_status_string(result.status)
                << " diagnostic=" << result.diagnostic << " instructions="
                << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
                << " spirv-words=" << module.spirv_binary.size() << '\n';
      if (!module.mlir_text.empty()) {
        std::cerr << module.mlir_text << '\n';
      }
    }
    return valid;
  };
  return validate(Opcode::AddRnF32, SpirvSemanticOpcode::add_f32, "arith.addf", "add_f32") &&
         validate(Opcode::SubRnF32, SpirvSemanticOpcode::subtract_f32, "arith.subf",
                  "subtract_f32") &&
         validate(Opcode::MultiplyRnF32, SpirvSemanticOpcode::multiply_f32, "arith.mulf",
                  "multiply_f32") &&
         validate(Opcode::MadRnF32, SpirvSemanticOpcode::multiply_add_f32, "spirv.FAdd",
                  "mad_f32");
}

bool valid_fma_f32_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      arithmetic_f32_kernel(Opcode::FmaRnF32, "fma_f32"), profile, {8U, 1U, 1U}, &module);
  if (result.status != LoweringStatus::success) {
    std::cerr << "Vulkan FmaRnF32 lowering failed: "
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << '\n';
    return false;
  }
  const bool has_fma_opcode =
      std::any_of(module.instructions.begin(), module.instructions.end(),
                  [](const auto& i) { return i.opcode == SpirvSemanticOpcode::fused_multiply_add_f32; });
  const bool has_math_fma = module.mlir_text.find("math.fma") != std::string::npos;
  const bool has_spirv_fma = module.mlir_text.find("spirv.GL.Fma") != std::string::npos ||
                             module.mlir_text.find("OpExtInst") != std::string::npos ||
                             module.mlir_text.find("Fma") != std::string::npos;
  // Prefer the pre-conversion math.fma marker; after GPU-to-SPIR-V the dialect may
  // lower it to a SPIR-V extended instruction while the semantic opcode projection
  // still records fused_multiply_add_f32.
  const bool valid = has_fma_opcode && (has_math_fma || has_spirv_fma) &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan FmaRnF32 validation failed: instructions=" << module.instructions.size()
              << " has_fma_opcode=" << has_fma_opcode << " has_math_fma=" << has_math_fma
              << " has_spirv_fma=" << has_spirv_fma
              << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_elementwise_conversion_lowering() {
  const auto profile = target();
  const auto validate = [&profile](Opcode opcode, SpirvSemanticOpcode semantic,
                                   const char* source_type, const char* result_type,
                                   const char* mlir_opcode, const char* name) {
    SpirvLoweredModule module{};
    const auto result = metaflux::backend::vulkan::lower_kernel(
        conversion_kernel(opcode, name), profile, {8U, 1U, 1U}, &module);
    const bool valid = result.status == LoweringStatus::success && module.instructions.size() == 19U &&
           module.instructions[16].opcode == semantic &&
           module.mlir_text.find(std::string("memref<?x") + source_type) != std::string::npos &&
           module.mlir_text.find(std::string("memref<?x") + result_type) != std::string::npos &&
           module.mlir_text.find(mlir_opcode) != std::string::npos &&
           module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
    if (!valid) {
      std::cerr << "Vulkan conversion lowering failure: " << name
                << " status=" << metaflux::backend::vulkan::lowering_status_string(result.status)
                << " diagnostic=" << result.diagnostic << " instructions="
                << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
                << " spirv-words=" << module.spirv_binary.size() << '\n';
      if (!module.mlir_text.empty()) {
        std::cerr << module.mlir_text << '\n';
      }
    }
    return valid;
  };
  return validate(Opcode::ConvertRnF32U32, SpirvSemanticOpcode::convert_f32_u32, "i32", "f32",
                  "arith.uitofp", "convert_f32_u32") &&
         validate(Opcode::ConvertRziU32F32, SpirvSemanticOpcode::convert_u32_f32, "f32", "i32",
                  "arith.fptoui", "convert_u32_f32") &&
         validate(Opcode::ConvertRnF32U16, SpirvSemanticOpcode::convert_f32_u16, "i16", "f32",
                  "arith.extf", "convert_f32_u16") &&
         validate(Opcode::ConvertRnU16F32, SpirvSemanticOpcode::convert_u16_f32, "f32", "i16",
                  "arith.truncf", "convert_u16_f32");
}

bool valid_f32_predicate_lowering() {
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      predicate_f32_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success && module.instructions.size() == 12U &&
         module.instructions[8].opcode == SpirvSemanticOpcode::compare_f32 &&
         module.instructions[9].opcode == SpirvSemanticOpcode::branch_conditional &&
         module.mlir_text.find("arith.cmpf") != std::string::npos &&
         module.mlir_text.find("scf.if") != std::string::npos &&
         module.mlir_text.find("memref.store") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan predicate lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_ge_u32_predicate_lowering() {
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      predicate_ge_u32_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success &&
         module.mlir_text.find("arith.cmpi") != std::string::npos &&
         module.mlir_text.find("uge") != std::string::npos &&
         module.mlir_text.find("scf.if") != std::string::npos &&
         module.mlir_text.find("memref.store") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan ge_u32 predicate lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_eq_u32_predicate_lowering() {
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      predicate_eq_u32_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success &&
         module.mlir_text.find("arith.cmpi") != std::string::npos &&
         module.mlir_text.find("eq") != std::string::npos &&
         module.mlir_text.find("scf.if") != std::string::npos &&
         module.mlir_text.find("memref.store") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan eq_u32 predicate lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_shared_barrier_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      shared_barrier_kernel(), profile, {4U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success &&
         module.entry_point == "shared_reverse" && module.instructions.size() == 21U &&
         module.reflection.argument_count == 3U && module.reflection.has_workgroup_storage &&
         module.canonical_text.find("spirv.control_barrier") != std::string::npos &&
         module.canonical_text.find("spirv.load_workgroup_u32") != std::string::npos &&
         module.canonical_text.find("spirv.store_workgroup_u32") != std::string::npos &&
         module.mlir_text.find("%arg1") != std::string::npos &&
         module.mlir_text.find("%arg2") != std::string::npos &&
         module.mlir_text.find("arith.subi") != std::string::npos &&
         module.mlir_text.find("arith.muli") != std::string::npos &&
         module.mlir_text.find("spirv.ControlBarrier") != std::string::npos &&
         module.mlir_text.find("Workgroup") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U &&
         module.spirv_binary[1] != 0U;
  if (!valid) {
    std::cerr << "Vulkan shared barrier lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

Kernel general_loop_gemm_kernel() {
  // One FP32 output element per thread accumulated over an indexed k-loop
  // through LoopBegin/LoopEnd and the indexed global access vocabulary: the
  // accumulator lives in the output buffer (read-modify-write inside the
  // loop), so the loop carries no SSA values. Exercises the scf.for emission
  // end to end.
  Kernel kernel{
      .name = "general_loop_gemm",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::F32},
                    Register{.kind = ValueKind::F32},
                    Register{.kind = ValueKind::F32},
                    Register{.kind = ValueKind::F32}},
      .operations = {}};
  kernel.operations = {
      op(Opcode::LoadParameterAddress, 0U, {}, 0U),
      op(Opcode::LoadParameterAddress, 1U, {}, 1U),
      op(Opcode::LoadParameterAddress, 2U, {}, 2U),
      op(Opcode::LoadParameterU32, 3U, {}, 3U),
      op(Opcode::MoveSpecialU32, 4U, {}, 0U),
      op(Opcode::LoopBegin, 5U, {3U}),
      op(Opcode::LoadGlobalF32Indexed, 6U, {1U, 5U}, 16U),
      op(Opcode::LoadGlobalF32Indexed, 7U, {2U, 5U}, 16U),
      op(Opcode::LoadGlobalF32Indexed, 8U, {0U, 4U}, 4U),
      op(Opcode::FmaRnF32, 9U, {6U, 7U, 8U}),
      op(Opcode::StoreGlobalF32Indexed, metaflux::compiler::kNoValue, {0U, 4U, 9U}, 4U),
      op(Opcode::LoopEnd, metaflux::compiler::kNoValue, {}),
      op(Opcode::Return, metaflux::compiler::kNoValue, {}),
  };
  return kernel;
}

bool valid_general_loop_lowering() {
  // The loop form must lower through MLIR to a real scf.for region with the
  // packed-word memory accumulation, and the SPIR-V must validate.
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      general_loop_gemm_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid =
      result.status == LoweringStatus::success && module.spirv_binary.size() > 5U &&
      module.spirv_binary[0] == 0x07230203U &&
      module.mlir_text.find("scf.for") != std::string::npos &&
      module.mlir_text.find("memref.load") != std::string::npos &&
      module.mlir_text.find("memref.store") != std::string::npos &&
      module.mlir_text.find("arith.muli") != std::string::npos;
  if (!valid) {
    std::cerr << "Vulkan general loop lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}


bool kernel_builder_validates_at_construction() {
  // Construction-time validation: a wrong operand count throws immediately
  // with the construction index, the opcode name, and expected vs actual --
  // instead of surfacing as a bare lowering-time diagnostic.
  metaflux::compiler::KernelBuilder builder("builder_validation");
  const auto param_c = builder.add_parameter(metaflux::compiler::ParameterKind::BufferU32);
  const auto param_a = builder.add_parameter(metaflux::compiler::ParameterKind::BufferU32);
  const auto param_k = builder.add_parameter(metaflux::compiler::ParameterKind::ScalarU32);
  (void)param_c;
  (void)param_a;
  (void)param_k;
  const auto c_base = builder.add_register(metaflux::compiler::ValueKind::GlobalAddress);
  const auto k_count = builder.add_register(metaflux::compiler::ValueKind::U32);
  const auto induction = builder.add_register(metaflux::compiler::ValueKind::U32);
  const auto value = builder.add_register(metaflux::compiler::ValueKind::F32);
  const auto kNo = metaflux::compiler::kNoValue;
  builder.append({metaflux::compiler::Opcode::LoadParameterU32, k_count,
                  {kNo, kNo, kNo}, 0U, 2U});
  builder.append({metaflux::compiler::Opcode::LoadParameterAddress, c_base,
                  {kNo, kNo, kNo}, 0U, 0U});
  builder.append({metaflux::compiler::Opcode::LoopBegin, induction, {k_count}, 1U, 0U});
  bool threw = false;
  std::string message;
  try {
    builder.append({metaflux::compiler::Opcode::LoadGlobalF32Indexed, value,
                    {c_base}, 1U, 16U});
  } catch (const std::invalid_argument& error) {
    threw = true;
    message = error.what();
  }
  if (!threw || message.find("op 3") == std::string::npos ||
      message.find("load_global_f32_indexed") == std::string::npos ||
      message.find("expected 2 operands, got 1") == std::string::npos) {
    std::cerr << "kernel builder validation failure: threw=" << threw << " msg=" << message
              << '\n';
    return false;
  }
  // The corrected append passes, the loop closes, and the built kernel
  // carries the construction-index locations.
  builder.append({metaflux::compiler::Opcode::LoadGlobalF32Indexed, value,
                  {c_base, induction}, 2U, 16U});
  builder.append({metaflux::compiler::Opcode::LoopEnd, kNo, {}, 0U, 0U});
  builder.append({metaflux::compiler::Opcode::Return, kNo, {}, 0U, 0U});
  const auto kernel = builder.take_kernel();
  const auto diagnostics = verify_kernel(kernel);
  for (const auto& operation : kernel.operations) {
    if (operation.opcode == metaflux::compiler::Opcode::LoadParameterU32 ||
        operation.opcode == metaflux::compiler::Opcode::LoadParameterAddress) {
      std::cerr << "debug load: attr=" << operation.attribute << " kind=" << (kernel.parameters.size() > operation.attribute ? static_cast<unsigned>(kernel.parameters[operation.attribute].kind) : 255U)
                << " params=" << kernel.parameters.size() << '\n';
    }
  }
  if (!diagnostics.empty() || kernel.operations.size() != 6U) {
    for (const auto& diagnostic : diagnostics) {
      std::cerr << "verify: " << diagnostic.message << " at line " << diagnostic.location.line
                << '\n';
    }
    std::cerr << "builder kernel verify failed (ops=" << kernel.operations.size() << ")\n";
    return false;
  }
  const auto dump = dump_kernel(kernel);
  return dump.find("op 0: load_parameter_u32") != std::string::npos &&
         dump.find("op 4: loop_end") != std::string::npos;
}

bool independently_validates_spirv() {
#ifdef METAFLUX_VULKAN_SPIRV_VAL
  const auto validate = [](const Kernel& kernel) {
    const auto profile = target();
    SpirvLoweredModule module{};
    const auto result = metaflux::backend::vulkan::lower_kernel(
        kernel, profile, {8U, 1U, 1U}, &module);
    if (result.status != LoweringStatus::success || module.spirv_binary.empty()) {
      std::cerr << "SPIR-V validation setup failed for " << kernel.name
                << ": status="
                << metaflux::backend::vulkan::lowering_status_string(result.status)
                << " diagnostic=" << result.diagnostic << " words="
                << module.spirv_binary.size() << '\n';
      return false;
    }

    char path[] = "/tmp/metaflux-vulkan-lowering-XXXXXX";
    const int fd = ::mkstemp(path);
    if (fd < 0) {
      std::cerr << "SPIR-V validation temporary file creation failed for " << kernel.name << '\n';
      return false;
    }
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(module.spirv_binary.data());
    std::size_t remaining = module.spirv_binary.size() * sizeof(std::uint32_t);
    while (remaining != 0U) {
      const ssize_t written = ::write(fd, bytes, remaining);
      if (written <= 0) {
        std::cerr << "SPIR-V validation temporary file write failed for " << kernel.name << '\n';
        (void)::close(fd);
        (void)::unlink(path);
        return false;
      }
      bytes += written;
      remaining -= static_cast<std::size_t>(written);
    }
    (void)::close(fd);

    const pid_t child = ::fork();
    if (child == 0) {
      ::execl(METAFLUX_VULKAN_SPIRV_VAL, "spirv-val", "--target-env", "vulkan1.3", path,
              static_cast<char*>(nullptr));
      _exit(127);
    }
    if (child < 0) {
      std::cerr << "SPIR-V validation fork failed for " << kernel.name << '\n';
      (void)::unlink(path);
      return false;
    }
    int status = 0;
    const bool waited = ::waitpid(child, &status, 0) == child;
    (void)::unlink(path);
    const bool valid = waited && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (!valid) {
      std::cerr << "SPIR-V validation failed for " << kernel.name << "; converted MLIR:\n"
                << module.mlir_text << "exit-status=" << status << '\n';
    }
    return valid;
  };
  return validate(add_kernel()) && validate(copy_kernel()) && validate(shared_barrier_kernel()) &&
         validate(arithmetic_kernel(Opcode::SubU32, "subtract_u32")) &&
         validate(arithmetic_kernel(Opcode::MultiplyLoU32, "multiply_u32")) &&
         validate(arithmetic_mad_kernel()) &&
         validate(arithmetic_f32_kernel(Opcode::AddRnF32, "add_f32")) &&
         validate(arithmetic_f32_kernel(Opcode::SubRnF32, "subtract_f32")) &&
         validate(arithmetic_f32_kernel(Opcode::MultiplyRnF32, "multiply_f32")) &&
         validate(arithmetic_f32_kernel(Opcode::MadRnF32, "mad_f32")) &&
         validate(conversion_kernel(Opcode::ConvertRnF32U32, "convert_f32_u32")) &&
         validate(conversion_kernel(Opcode::ConvertRziU32F32, "convert_u32_f32")) &&
         validate(general_exp_f32_kernel()) &&
         validate(general_exp_f64_kernel()) &&
         validate(general_f64_norm_kernel()) &&
         validate(general_extended_ops_kernel()) &&
         validate(general_store_u8_kernel()) &&
         validate(predicate_f32_kernel()) && validate(predicate_ge_u32_kernel()) &&
         validate(predicate_eq_u32_kernel());
#else
  std::cout << "Vulkan lowering: spirv-val unavailable; independent validation skipped\n";
  return true;
#endif
}

bool valid_general_exp_lowering() {
  // The general expf lowering must compile through MLIR/SPIR-V and carry
  // the 32-bit word scale construction: the 64-bit integer packing it
  // replaces is corrupted by software-emulated i64 pipelines, so the
  // emitted module must reassemble the scale from i32 words only.
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      general_exp_f32_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid =
      result.status == LoweringStatus::success && module.instructions.size() == 19U &&
      module.instructions[14].opcode == SpirvSemanticOpcode::load_global_f32 &&
      module.instructions[16].opcode == SpirvSemanticOpcode::exp_f32 &&
      module.instructions[17].opcode == SpirvSemanticOpcode::store_global_f32 &&
      module.mlir_text.find("spirv.CompositeConstruct") != std::string::npos &&
      module.mlir_text.find("Fma") == std::string::npos &&
      module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan general exp lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " spirv-words=" << module.spirv_binary.size()
              << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  if (std::getenv("MF_DUMP_EXP_MLIR") != nullptr && !module.mlir_text.empty()) {
    std::cout << module.mlir_text << '\n';
  }
  return valid;
}

bool valid_general_extended_ops_lowering() {
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      general_extended_ops_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid =
      result.status == LoweringStatus::success &&
      module.mlir_text.find("no_contraction") != std::string::npos &&
      module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan general extended ops lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << '\n';
  }
  return valid;
}

bool unsupported_semantics_fail_before_emission() {
  auto kernel = unsupported_semantics_kernel();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      kernel, target(), {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::unsupported_semantics &&
         result.diagnostic.find("MultiplyWide") != std::string::npos &&
         result.diagnostic.find("Copy forms") != std::string::npos &&
         module.spirv_binary.empty() && module.mlir_text.empty();
  if (!valid) {
    std::cerr << "Vulkan unsupported semantics failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
  }
  return valid;
}

bool invalid_inputs() {
  auto profile = target();
  SpirvLoweredModule module{};
  auto invalid = add_kernel();
  invalid.operations.pop_back();
  const auto bad_kernel = metaflux::backend::vulkan::lower_kernel(
      invalid, profile, {8U, 1U, 1U}, &module);
  if (bad_kernel.status != LoweringStatus::invalid_kernel || bad_kernel.diagnostic.empty()) {
    return false;
  }
  profile.feature_flags = 0U;
  const auto bad_target = metaflux::backend::vulkan::lower_kernel(
      add_kernel(), profile, {8U, 1U, 1U}, &module);
  if (bad_target.status != LoweringStatus::invalid_target) {
    return false;
  }
  return metaflux::backend::vulkan::lower_kernel(add_kernel(), target(), {0U, 1U, 1U}, &module)
             .status == LoweringStatus::invalid_argument;
}

} // namespace

bool valid_dual_driver_lowering() {
  const auto nv = nvidia_target();
  SpirvLoweredModule module{};
  const bool add_ok =
      metaflux::backend::vulkan::lower_kernel(add_kernel(), nv, {8U, 1U, 1U}, &module).status ==
          LoweringStatus::success &&
      module.entry_point == "add_u32";
  const bool copy_ok =
      metaflux::backend::vulkan::lower_kernel(copy_kernel(), nv, {8U, 1U, 1U}, &module).status ==
          LoweringStatus::success;
  const bool f32_ok =
      metaflux::backend::vulkan::lower_kernel(
          arithmetic_f32_kernel(Opcode::FmaRnF32, "fma_f32"), nv, {8U, 1U, 1U}, &module)
              .status == LoweringStatus::success;
  const bool wide_ok =
      metaflux::backend::vulkan::lower_kernel(multiply_wide_kernel(), nv, {8U, 1U, 1U}, &module)
          .status == LoweringStatus::success;
  if (!add_ok || !copy_ok || !f32_ok || !wide_ok) {
    std::cerr << "Vulkan dual-driver lowering: add=" << add_ok << " copy=" << copy_ok
              << " f32=" << f32_ok << " wide=" << wide_ok << '\n';
    return false;
  }
  return true;
}

bool valid_general_structured_lowering() {
  const auto validate_one = [&](const Kernel& kernel) -> bool {
    SpirvLoweredModule module{};
    const auto result = metaflux::backend::vulkan::lower_kernel(
        kernel, target(), {128U, 1U, 1U}, &module);
    if (result.status != LoweringStatus::success || module.spirv_binary.size() <= 5U ||
        module.spirv_binary[0] != 0x07230203U) {
      std::cerr << "General structured lowering failed for " << kernel.name
                << ": " << result.diagnostic << '\n';
      return false;
    }
#ifdef METAFLUX_VULKAN_SPIRV_VAL
    char path[] = "/tmp/metaflux-vulkan-general-XXXXXX";
    const int fd = ::mkstemp(path);
    if (fd < 0) {
      std::cerr << "SPIR-V validation temporary file creation failed for " << kernel.name << '\n';
      return false;
    }
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(module.spirv_binary.data());
    std::size_t remaining = module.spirv_binary.size() * sizeof(std::uint32_t);
    while (remaining != 0U) {
      const ssize_t written = ::write(fd, bytes, remaining);
      if (written <= 0) {
        (void)::close(fd);
        (void)::unlink(path);
        return false;
      }
      bytes += written;
      remaining -= static_cast<std::size_t>(written);
    }
    (void)::close(fd);
    const pid_t child = ::fork();
    if (child == 0) {
      ::execl(METAFLUX_VULKAN_SPIRV_VAL, "spirv-val", "--target-env", "vulkan1.3", path,
              static_cast<char*>(nullptr));
      _exit(127);
    }
    if (child < 0) {
      (void)::unlink(path);
      return false;
    }
    int status = 0;
    const bool waited = ::waitpid(child, &status, 0) == child;
    (void)::unlink(path);
    if (!waited || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      std::cerr << "spirv-val failed for " << kernel.name << "; converted MLIR:\n"
                << module.mlir_text << "exit-status=" << status << '\n';
      return false;
    }
#endif
    return true;
  };
  auto make_stub = [](std::string name, std::vector<Parameter> params) {
    Kernel k{};
    k.name = std::move(name);
    k.parameters = std::move(params);
    k.registers = {Register{.kind = ValueKind::GlobalAddress},
                   Register{.kind = ValueKind::GlobalAddress},
                   Register{.kind = ValueKind::F32}};
    k.operations = {
        op(Opcode::LoadParameterAddress, 0U, {}, 0U),
        op(Opcode::LoadParameterAddress, 1U, {}, 1U),
        op(Opcode::LoadGlobalF32, 2U, {1U}),
        op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {0U, 2U}),
        op(Opcode::Return, metaflux::compiler::kNoValue, {}),
    };
    return k;
  };
  std::vector<Parameter> gemm_params(14U, Parameter{.kind = ParameterKind::ScalarU32});
  gemm_params[0].kind = ParameterKind::BufferU32;
  gemm_params[1].kind = ParameterKind::BufferU32;
  gemm_params[2].kind = ParameterKind::BufferU32;
  std::vector<Parameter> gemm_bias_params(16U, Parameter{.kind = ParameterKind::ScalarU32});
  gemm_bias_params[0].kind = ParameterKind::BufferU32;
  gemm_bias_params[1].kind = ParameterKind::BufferU32;
  gemm_bias_params[2].kind = ParameterKind::BufferU32;
  gemm_bias_params[3].kind = ParameterKind::BufferU32;
  std::vector<Parameter> norm_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarF32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> softmax_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> strided_copy_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32}};
  for (int i = 0; i < 14; ++i) {
    strided_copy_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> broadcast_add_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}};
  for (int i = 0; i < 13; ++i) {
    broadcast_add_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> embedding_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> gelu_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> argmax_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> cat2_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> bwd_elem_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> softmax_bwd_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> nll_loss_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> norm_bwd_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarF32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> lpnorm_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> amp_gs_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> mask_cond_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32}};
  for (int i = 0; i < 12; ++i) {
    mask_cond_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> fmha_fwd_params;
  for (int i = 0; i < 6; ++i) {
    fmha_fwd_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 10; ++i) {
    fmha_fwd_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> fmha_bwd_params;
  for (int i = 0; i < 8; ++i) {
    fmha_bwd_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 8; ++i) {
    fmha_bwd_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> im2col_col2im_params;
  im2col_col2im_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  im2col_col2im_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  for (int i = 0; i < 14; ++i) {
    im2col_col2im_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  return validate_one(make_stub("metaflux_general_gemm_f32", gemm_params)) &&
         validate_one(make_stub("metaflux_general_gemm_bias_f32", gemm_bias_params)) &&
         validate_one(make_stub("metaflux_general_gemm_f16", gemm_params)) &&
         validate_one(make_stub("metaflux_general_gemm_bias_f16", gemm_bias_params)) &&
         validate_one(make_stub("metaflux_general_gemm_bf16", gemm_params)) &&
         validate_one(make_stub("metaflux_general_gemm_bias_bf16", gemm_bias_params)) &&
         validate_one(make_stub("metaflux_general_batched_gemm_f32", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_batched_gemm_f16", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_batched_gemm_bf16", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_layernorm_f32", norm_params)) &&
         validate_one(make_stub("metaflux_general_rmsnorm_f32", norm_params)) &&
         validate_one(make_stub("metaflux_general_layernorm_f16", norm_params)) &&
         validate_one(make_stub("metaflux_general_rmsnorm_f16", norm_params)) &&
         validate_one(make_stub("metaflux_general_layernorm_bf16", norm_params)) &&
         validate_one(make_stub("metaflux_general_rmsnorm_bf16", norm_params)) &&
         validate_one(make_stub("metaflux_general_softmax_f32", softmax_params)) &&
         validate_one(make_stub("metaflux_general_softmax_f16", softmax_params)) &&
         validate_one(make_stub("metaflux_general_softmax_bf16", softmax_params)) &&
         validate_one(make_stub("metaflux_general_strided_copy_u32", strided_copy_params)) &&
         validate_one(make_stub("metaflux_general_strided_copy_u16", strided_copy_params)) &&
         validate_one(make_stub("metaflux_general_broadcast_add_f32", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_broadcast_add_f16", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_broadcast_add_bf16", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_embedding_f32", embedding_params)) &&
         validate_one(make_stub("metaflux_general_embedding_f16", embedding_params)) &&
         validate_one(make_stub("metaflux_general_gelu_f32", gelu_params)) &&
         validate_one(make_stub("metaflux_general_act_f16", gelu_params)) &&
         validate_one(make_stub("metaflux_general_act_bf16", gelu_params)) &&
         validate_one(make_stub("metaflux_general_elem_f16", embedding_params)) &&
         validate_one(make_stub("metaflux_general_elem_bf16", embedding_params)) &&
         validate_one(make_stub("metaflux_general_argmax_f32", argmax_params)) &&
         validate_one(make_stub("metaflux_general_argmax_f16", argmax_params)) &&
         validate_one(make_stub("metaflux_general_argmax_bf16", argmax_params)) &&
         validate_one(make_stub("metaflux_general_cat2_u32", cat2_params)) &&
         validate_one(make_stub("metaflux_general_cat2_u16", cat2_params)) &&
         validate_one(make_stub("metaflux_general_bwd_elem_f32", bwd_elem_params)) &&
         validate_one(make_stub("metaflux_general_bwd_elem_f16", bwd_elem_params)) &&
         validate_one(make_stub("metaflux_general_bwd_elem_bf16", bwd_elem_params)) &&
         validate_one(make_stub("metaflux_general_softmax_bwd_f32", softmax_bwd_params)) &&
         validate_one(make_stub("metaflux_general_softmax_bwd_f16", softmax_bwd_params)) &&
         validate_one(make_stub("metaflux_general_softmax_bwd_bf16", softmax_bwd_params)) &&
         validate_one(make_stub("metaflux_general_nll_loss_f32", nll_loss_params)) &&
         validate_one(make_stub("metaflux_general_nll_loss_bf16", nll_loss_params)) &&
         validate_one(make_stub("metaflux_general_norm_bwd_f32", norm_bwd_params)) &&
         validate_one(make_stub("metaflux_general_norm_bwd_bf16", norm_bwd_params)) &&
         validate_one(make_stub("metaflux_general_embedding_bwd_f32", cat2_params)) &&
         validate_one(make_stub("metaflux_general_embedding_bwd_bf16", cat2_params)) &&
         validate_one(make_stub("metaflux_general_cast_f32_to_16b", gelu_params)) &&
         validate_one(make_stub("metaflux_general_cast_16b_to_f32", gelu_params)) &&
         validate_one(make_stub("metaflux_general_mixed_bcast_bin", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_lpnorm_f32", lpnorm_params)) &&
         validate_one(make_stub("metaflux_general_amp_gradscaler_f32", amp_gs_params)) &&
         validate_one(make_stub("metaflux_general_mask_cond_u8", mask_cond_params)) &&
         validate_one(make_stub("metaflux_general_reduce_strided", strided_copy_params)) &&
         validate_one(make_stub("metaflux_general_fmha_fwd", fmha_fwd_params)) &&
         validate_one(make_stub("metaflux_general_fmha_fwd_coopmat", fmha_fwd_params)) &&
         validate_one(make_stub("metaflux_general_fmha_bwd", fmha_bwd_params)) &&
         validate_one(make_stub("metaflux_general_fmha_bwd_coopmat", fmha_bwd_params)) &&
         validate_one(make_stub("metaflux_general_im2col_col2im", im2col_col2im_params));
}

bool valid_spirv16_turbo_codegen() {
  auto make_stub = [](std::string name, std::vector<Parameter> params) {
    Kernel k{};
    k.name = std::move(name);
    k.parameters = std::move(params);
    k.registers = {Register{.kind = ValueKind::GlobalAddress},
                   Register{.kind = ValueKind::GlobalAddress},
                   Register{.kind = ValueKind::F32}};
    k.operations = {
        op(Opcode::LoadParameterAddress, 0U, {}, 0U),
        op(Opcode::LoadParameterAddress, 1U, {}, 1U),
        op(Opcode::LoadGlobalF32, 2U, {1U}),
        op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {0U, 2U}),
        op(Opcode::Return, metaflux::compiler::kNoValue, {}),
    };
    return k;
  };
  auto count_occurrences = [](const std::string& haystack, const std::string& needle) {
    std::size_t count = 0U;
    std::size_t pos = 0U;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += needle.size();
    }
    return count;
  };

  // 1. Conflict-free 27.0 KiB stride-18 GEMM + 2-shuffle transpose + direct FConvert CoopMatStore
  std::vector<Parameter> gemm_params(14U, Parameter{.kind = ParameterKind::ScalarU32});
  gemm_params[0].kind = ParameterKind::BufferU32;
  gemm_params[1].kind = ParameterKind::BufferU32;
  gemm_params[2].kind = ParameterKind::BufferU32;
  SpirvLoweredModule gemm_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_gemm_f16", gemm_params), target(), {128U, 1U, 1U},
          &gemm_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_gemm_f16\n";
    return false;
  }
  const std::size_t gemm_shuffles =
      count_occurrences(gemm_mod.mlir_text, "spirv.GroupNonUniformShuffleXor");
  const std::size_t gemm_sg_barriers =
      count_occurrences(gemm_mod.mlir_text, "spirv.ControlBarrier <Subgroup>");
  if (gemm_mod.mlir_text.find("!spirv.array<2304 x i32>") == std::string::npos ||
      gemm_mod.mlir_text.find("!spirv.array<4608 x i32>") == std::string::npos ||
      gemm_mod.mlir_text.find("!spirv.array<2560 x i32>") != std::string::npos ||
      gemm_mod.mlir_text.find("!spirv.array<5120 x i32>") != std::string::npos ||
      gemm_mod.mlir_text.find(
          "to !spirv.coopmatrix<16x16xf16, Subgroup, MatrixAcc>") == std::string::npos ||
      gemm_mod.mlir_text.find(
          "!spirv.ptr<f16, StorageBuffer>, !spirv.coopmatrix<16x16xf16, Subgroup, MatrixAcc>") ==
          std::string::npos ||
      gemm_shuffles != 48U || gemm_sg_barriers != 3U) {
    std::cerr << "Turbo check failed for metaflux_general_gemm_f16: shuffles=" << gemm_shuffles
              << " sg_barriers=" << gemm_sg_barriers << '\n';
    return false;
  }

  std::vector<Parameter> gemm_bias_params(16U, Parameter{.kind = ParameterKind::ScalarU32});
  gemm_bias_params[0].kind = ParameterKind::BufferU32;
  gemm_bias_params[1].kind = ParameterKind::BufferU32;
  gemm_bias_params[2].kind = ParameterKind::BufferU32;
  gemm_bias_params[3].kind = ParameterKind::BufferU32;
  SpirvLoweredModule gemm_bias_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_gemm_bias_f16", gemm_bias_params), target(), {128U, 1U, 1U},
          &gemm_bias_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_gemm_bias_f16\n";
    return false;
  }
  const std::size_t bias_sg_barriers =
      count_occurrences(gemm_bias_mod.mlir_text, "spirv.ControlBarrier <Subgroup>");
  if (gemm_bias_mod.mlir_text.find("!spirv.array<2304 x i32>") == std::string::npos ||
      gemm_bias_mod.mlir_text.find("!spirv.array<4608 x i32>") == std::string::npos ||
      bias_sg_barriers != 3U) {
    std::cerr << "Turbo check failed for metaflux_general_gemm_bias_f16: sg_barriers="
              << bias_sg_barriers << '\n';
    return false;
  }

  // 2. Hoisted dtype + unrolled 3x3 fast path in im2col / col2im
  std::vector<Parameter> im2col_params;
  im2col_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  im2col_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  for (int i = 0; i < 14; ++i) {
    im2col_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  SpirvLoweredModule im2col_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_im2col_col2im", im2col_params), target(), {128U, 1U, 1U},
          &im2col_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_im2col_col2im\n";
    return false;
  }
  if (im2col_mod.mlir_text.find("^im_path_f32:") == std::string::npos ||
      im2col_mod.mlir_text.find("^im_path_16:") == std::string::npos ||
      im2col_mod.mlir_text.find("^im_3x3_f32:") == std::string::npos ||
      im2col_mod.mlir_text.find("^im_3x3_in_f32:") == std::string::npos ||
      im2col_mod.mlir_text.find("^im_3x3_16:") == std::string::npos ||
      im2col_mod.mlir_text.find("^im_3x3_in_16:") == std::string::npos ||
      im2col_mod.mlir_text.find("^c2i_f32:") == std::string::npos ||
      im2col_mod.mlir_text.find("^c2i_bf16:") == std::string::npos ||
      im2col_mod.mlir_text.find("^c2i_f16:") == std::string::npos) {
    std::cerr << "Turbo check failed for metaflux_general_im2col_col2im\n";
    return false;
  }

  // 3. Conflict-free 29.75 KiB LDS (shKV stride 66, shS stride 34, shP stride 18) + Exp2/Fma FMHA bwd
  std::vector<Parameter> fmha_bwd_params;
  for (int i = 0; i < 8; ++i) {
    fmha_bwd_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 8; ++i) {
    fmha_bwd_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  SpirvLoweredModule fmha_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_fmha_bwd_coopmat", fmha_bwd_params), target(),
          {128U, 1U, 1U}, &fmha_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_fmha_bwd_coopmat\n";
    return false;
  }
  if (fmha_mod.mlir_text.find("!spirv.array<4224 x i32>") == std::string::npos ||
      fmha_mod.mlir_text.find("!spirv.array<2176 x i32>") == std::string::npos ||
      fmha_mod.mlir_text.find("!spirv.array<1152 x i32>") == std::string::npos ||
      fmha_mod.mlir_text.find("!spirv.array<4352 x i32>") != std::string::npos ||
      fmha_mod.mlir_text.find("!spirv.array<2048 x i32>") != std::string::npos ||
      fmha_mod.mlir_text.find("!spirv.array<1280 x i32>") != std::string::npos ||
      fmha_mod.mlir_text.find("spirv.GL.Exp2") == std::string::npos ||
      fmha_mod.mlir_text.find("spirv.GL.Fma") == std::string::npos ||
      fmha_mod.mlir_text.find("spirv.GL.Exp ") != std::string::npos) {
    std::cerr << "Turbo check failed for metaflux_general_fmha_bwd_coopmat\n";
    return false;
  }

  return true;
}

int main() {
  if (!valid_add_lowering()) {
    std::cerr << "Vulkan lowering stage failed: add\n";
    return 1;
  }
  if (!valid_copy_lowering()) {
    std::cerr << "Vulkan lowering stage failed: copy\n";
    return 1;
  }
  if (!valid_shared_barrier_lowering()) {
    std::cerr << "Vulkan lowering stage failed: shared-barrier\n";
    return 1;
  }
  if (!valid_elementwise_u32_lowering()) {
    std::cerr << "Vulkan lowering stage failed: u32-arithmetic\n";
    return 1;
  }
  if (!valid_mad_lo_u32_lowering()) {
    std::cerr << "Vulkan lowering stage failed: u32-mad\n";
    return 1;
  }
  if (!valid_multiply_wide_u32_lowering()) {
    std::cerr << "Vulkan lowering stage failed: u32-multiply-wide\n";
    return 1;
  }
  if (!valid_elementwise_f32_lowering()) {
    std::cerr << "Vulkan lowering stage failed: f32-arithmetic\n";
    return 1;
  }
  if (!valid_fma_f32_lowering()) {
    std::cerr << "Vulkan lowering stage failed: fma-f32\n";
    return 1;
  }
  if (!valid_elementwise_conversion_lowering()) {
    std::cerr << "Vulkan lowering stage failed: conversions\n";
    return 1;
  }
  if (!valid_f32_predicate_lowering()) {
    std::cerr << "Vulkan lowering stage failed: f32-predicate\n";
    return 1;
  }
  if (!valid_ge_u32_predicate_lowering()) {
    std::cerr << "Vulkan lowering stage failed: ge-u32-predicate\n";
    return 1;
  }
  if (!valid_eq_u32_predicate_lowering()) {
    std::cerr << "Vulkan lowering stage failed: eq-u32-predicate\n";
    return 1;
  }
  if (!valid_general_loop_lowering()) {
    return 1;
  }
  if (!kernel_builder_validates_at_construction()) {
    return 1;
  }
  if (!valid_general_exp_lowering()) {
    std::cerr << "Vulkan lowering stage failed: general-exp\n";
    return 1;
  }
  if (!valid_general_extended_ops_lowering()) {
    std::cerr << "Vulkan lowering stage failed: general-extended-ops\n";
    return 1;
  }
  if (!valid_general_structured_lowering()) {
    std::cerr << "Vulkan lowering stage failed: general-structured-ops\n";
    return 1;
  }
  if (!valid_spirv16_turbo_codegen()) {
    std::cerr << "Vulkan lowering stage failed: spirv16-turbo-codegen\n";
    return 1;
  }
  if (!independently_validates_spirv()) {
    std::cerr << "Vulkan lowering stage failed: independent-spirv-validation\n";
    return 1;
  }
  if (!unsupported_semantics_fail_before_emission()) {
    std::cerr << "Vulkan lowering stage failed: unsupported-semantics\n";
    return 1;
  }
  if (!invalid_inputs()) {
    std::cerr << "Vulkan lowering stage failed: invalid-inputs\n";
    return 1;
  }
  if (!valid_dual_driver_lowering()) {
    std::cerr << "Vulkan lowering stage failed: dual-driver\n";
    return 1;
  }
  return 0;
}
