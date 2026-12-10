//
// Copyright (c) 2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_COMMAND_COMMANDS_RESET_H
#define NSHOGI_ENGINE_COMMAND_COMMANDS_RESET_H

#include "../command.h"

namespace nshogi::engine::command::commands {

class Reset : public ICommand {
 public:
    CommandType type() const override;
};

} // namespace nshogi::engine::command::commands

#endif // #ifndef NSHOGI_ENGINE_COMMAND_COMMANDS_RESET_H
