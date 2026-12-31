#ifndef METAFLUX_COMPILER_COMPUTE_HPP
#define METAFLUX_COMPILER_COMPUTE_HPP
#include "metaflux/compiler/ir/kernel_ir.hpp"
#include "metaflux/contracts/operator/semantic.h"
#include <optional>
namespace metaflux::compiler {
// Recognize only a complete verified data-flow/control-flow pattern. Names,
// source locations and register numbering have no mathematical authority.
[[nodiscard]] std::optional<mf_compute_semantic_v1> recognize_compute(const Kernel&);
}
#endif
