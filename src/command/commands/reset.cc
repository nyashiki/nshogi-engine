//
// Copyright (c) 2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "reset.h"

namespace nshogi::engine::command::commands {

CommandType Reset::type() const {
    return CommandType::CT_Reset;
}

} // namespace nshogi::engine::command::commands
