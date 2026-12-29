//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_GLOBALCONFIG_H
#define NSHOGI_ENGINE_GLOBALCONFIG_H

#include "evaluate/preset.h"

namespace nshogi {
namespace engine {
namespace global_config {

using FeatureType = evaluate::preset::SimpleFeatures;
constexpr bool ChannelsFirstInput = true;
constexpr bool ChannelsFirstOutput = false;

} // namespace global_config
} // namespace engine
} // namespace nshogi

#endif // #ifndef NSHOGI_ENGINE_GLOBALCONFIG_H
