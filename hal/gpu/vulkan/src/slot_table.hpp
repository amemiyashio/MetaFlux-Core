#pragma once

#include "metaflux/contracts/hal/slot_table.hpp"

namespace metaflux::platform::vulkan_uni {

template <typename T>
using SlotTable = metaflux::backend::SlotTable<T>;

} // namespace metaflux::platform::vulkan_uni
