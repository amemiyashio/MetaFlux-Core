#include "metaflux/compiler/frontends/ptx.hpp"

#include "metaflux/compiler/ir/core.hpp"

namespace metaflux::compiler::ptx {

std::uint32_t bootstrap_epoch() noexcept { return metaflux::compiler::bootstrap_epoch(); }

} // namespace metaflux::compiler::ptx
