#include "metaflux/storage/tiering/codec/isa_dispatch.hpp"

namespace metaflux::storage::tiering {

const char* active_codec_isa() noexcept {
  return METAFLUX_STORAGE_CODEC_ISA_NAME;
}

}  // namespace metaflux::storage::tiering
