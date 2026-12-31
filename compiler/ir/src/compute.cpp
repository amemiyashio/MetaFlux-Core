#include "metaflux/compiler/ir/compute.hpp"
#include <array>
namespace metaflux::compiler {
std::optional<mf_compute_semantic_v1> recognize_compute(const Kernel& kernel) {
  if (!verify_kernel(kernel).empty() || !kernel.shared_allocations.empty() ||
      kernel.parameters.size()!=4 || kernel.operations.size()!=19) return std::nullopt;
  for (std::size_t i=0;i<4;++i)
    if (kernel.parameters[i].kind!=(i==3 ? ParameterKind::ScalarU32 : ParameterKind::BufferU32))
      return std::nullopt;
  constexpr std::array<Opcode,19> pattern{
      Opcode::LoadParameterAddress,Opcode::LoadParameterAddress,Opcode::LoadParameterAddress,
      Opcode::LoadParameterU32,Opcode::MoveSpecialU32,Opcode::MoveSpecialU32,
      Opcode::MoveSpecialU32,Opcode::MadLoU32,Opcode::SetPredicateGeU32,Opcode::BranchIf,
      Opcode::MultiplyWideU32,Opcode::AddGlobalAddress,Opcode::AddGlobalAddress,
      Opcode::AddGlobalAddress,Opcode::LoadGlobalU32,Opcode::LoadGlobalU32,
      Opcode::AddU32,Opcode::StoreGlobalU32,Opcode::Return};
  constexpr std::array<std::uint32_t,19> attributes{
      0,1,2,3,static_cast<std::uint32_t>(SpecialRegister::ThreadIdX),
      static_cast<std::uint32_t>(SpecialRegister::BlockIdX),
      static_cast<std::uint32_t>(SpecialRegister::BlockDimX),0,0,18,4,0,0,0,0,0,0,0,0};
  constexpr std::array<std::array<int,3>,19> dependencies{{
      {-1,-1,-1},{-1,-1,-1},{-1,-1,-1},{-1,-1,-1},
      {-1,-1,-1},{-1,-1,-1},{-1,-1,-1},{5,6,4},{7,3,-1},
      {8,-1,-1},{7,-1,-1},{0,10,-1},{1,10,-1},{2,10,-1},
      {12,-1,-1},{13,-1,-1},{14,15,-1},{11,16,-1},{-1,-1,-1}}};
  for (std::size_t i=0;i<pattern.size();++i) {
    const auto& op=kernel.operations[i];
    if (op.opcode!=pattern[i] || op.attribute!=attributes[i] || op.flag ||
        op.predicate!=kNoValue || op.predicate_negated) return std::nullopt;
    std::uint32_t inputs=0;
    for (std::size_t j=0;j<3;++j) {
      const int source=dependencies[i][j];
      if (source<0) continue;
      ++inputs;
      if (op.inputs[j]!=kernel.operations[static_cast<std::size_t>(source)].result) return std::nullopt;
    }
    if (op.input_count!=inputs) return std::nullopt;
    // Reassignment changes the live data flow even if individual opcodes look
    // familiar. This pattern is straight-line SSA with one terminal branch.
    if (op.result!=kNoValue)
      for (std::size_t prior=0;prior<i;++prior)
        if (kernel.operations[prior].result==op.result) return std::nullopt;
  }
  return mf_compute_semantic_v1{sizeof(mf_compute_semantic_v1),
      MF_COMPUTE_SEMANTIC_VERSION_V1,MF_COMPUTE_SEMANTIC_ADD_U32,3,{0,1,2},0};
}
}
