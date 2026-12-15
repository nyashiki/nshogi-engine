//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "executor.h"

#include "../allocator/allocator.h"
#include <nshogi/io/sfen.h>

namespace nshogi {
namespace engine {
namespace command {

Executor::Executor(std::shared_ptr<logger::Logger> Logger)
    : IsExiting(false)
    , PLogger(std::move(Logger)) {

    StateConfig = std::make_unique<core::StateConfig>();
    StateConfig->Rule = core::ER_Declare27;

    Worker = std::thread(&Executor::mainLoop, this);
}

Executor::~Executor() {
    {
        std::lock_guard<std::mutex> Lock(Mtx);
        IsExiting = true;
    }

    CV.notify_one();
    Worker.join();
}

void Executor::pushCommand(std::shared_ptr<ICommand> Command, bool Blocking) {
    {
        if (Blocking) {
            Command->blockingMode();
        }
        std::lock_guard<std::mutex> Lock(Mtx);
        CommandQueue.push_back(Command);
    }

    CV.notify_one();
    if (Blocking) {
        Command->wait();
    }
}

const Context* Executor::getContext() const {
    return CManager.getContext();
}

void Executor::mainLoop() {
    while (true) {
        std::shared_ptr<ICommand> Command;

        {
            std::unique_lock<std::mutex> Lock(Mtx);

            CV.wait(Lock,
                    [this]() { return !CommandQueue.empty() || IsExiting; });

            if (CommandQueue.empty() && IsExiting) {
                break;
            }

            Command = std::move(CommandQueue.front());
            CommandQueue.pop_front();
        }

        executeCommand(std::move(Command));
    }
}

void Executor::executeCommand(std::shared_ptr<ICommand> Command) {
    if (Command->type() == CommandType::CT_Noop) {
        // No operation.
        executeCommand(static_cast<commands::Noop*>(Command.get()));
    } else if (Command->type() == CommandType::CT_Config) {
        executeCommand(static_cast<commands::IConfig*>(Command.get()));
    } else if (Command->type() == CommandType::CT_GetReady) {
        executeCommand(static_cast<commands::GetReady*>(Command.get()));
    } else if (Command->type() == CommandType::CT_SetPosition) {
        executeCommand(static_cast<commands::SetPosition*>(Command.get()));
    } else if (Command->type() == CommandType::CT_Think) {
        executeCommand(static_cast<commands::Think*>(Command.get()));
    } else if (Command->type() == CommandType::CT_Stop) {
        executeCommand(static_cast<commands::Stop*>(Command.get()));
    } else if (Command->type() == CommandType::CT_Reset) {
        executeCommand(static_cast<commands::Reset*>(Command.get()));
    }

    Command->setDone();
}

void Executor::executeCommand(const commands::Noop*) {
}

void Executor::executeCommand(const commands::IConfig* Command) {
    if (Command->configType() == commands::ConfigType::Bool) {
        setConfig(static_cast<const commands::BoolConfig*>(Command));
    } else if (Command->configType() == commands::ConfigType::Integer) {
        setConfig(static_cast<const commands::IntegerConfig*>(Command));
    } else if (Command->configType() == commands::ConfigType::Double) {
        setConfig(static_cast<const commands::DoubleConfig*>(Command));
    } else if (Command->configType() == commands::ConfigType::String) {
        setConfig(static_cast<const commands::StringConfig*>(Command));
    }
}

void Executor::executeCommand(const commands::GetReady*) {
    Manager = std::make_unique<mcts::Manager>(CManager.getContext(), PLogger);
}

void Executor::executeCommand(const commands::SetPosition* Command) {
    try {
        State = std::make_unique<core::State>(
            nshogi::io::sfen::StateBuilder::newState(Command->sfen()));
    } catch (const std::exception& E) {
        PLogger->printLog(
            (std::string("ERROR: Failed to set position: ") + E.what())
                .c_str());
    }
}

void Executor::executeCommand(const commands::Think* Command) {
    if (State == nullptr) {
        PLogger->printLog("ERROR: State is null.");
        // Reply with a bestmove (resign) so that the GUI does not hang
        // waiting for a response.
        if (Command->callback() != nullptr) {
            Command->callback()(core::Move32::MoveNone());
        }
    } else if (StateConfig == nullptr) {
        PLogger->printLog("ERROR: StateConfig is null.");
        if (Command->callback() != nullptr) {
            Command->callback()(core::Move32::MoveNone());
        }
    } else {
        const Limit* MyLimit = State->getSideToMove() == core::Black
                                   ? &Command->limit()[0]
                                   : &Command->limit()[1];
        Manager->thinkNextMove(*State, *StateConfig, *MyLimit,
                               Command->callback());
    }
}

void Executor::executeCommand(const commands::Stop*) {
    if (Manager != nullptr) {
        Manager->interrupt();
    }
}

void Executor::executeCommand(const commands::Reset*) {
    if (Manager != nullptr) {
        Manager->reset();
    }
}

void Executor::setConfig(const commands::BoolConfig* Config) {
    if (Config->configurable() == commands::Configurable::PonderEnabled) {
        CManager.setIsPonderingEnabled(Config->value());
    } else if (Config->configurable() == commands::Configurable::ReuseTree) {
        CManager.setReuseTree(Config->value());
    } else if (Config->configurable() == commands::Configurable::BookEnabled) {
        CManager.setBookEnabled(Config->value());
    } else if (Config->configurable() ==
               commands::Configurable::SaveWeightCache) {
        CManager.setSaveWeightCache(Config->value());
    } else if (Config->configurable() ==
               commands::Configurable::RepetitionBookAllowed) {
        CManager.setRepetitionBookAllowed(Config->value());
    } else if (Config->configurable() ==
               commands::Configurable::NShogiExtensionLogEnabled) {
        CManager.setIsNShogiExtensionLogEnabled(Config->value());
    }
}

void Executor::setConfig(const commands::IntegerConfig* Config) {
    if (Config->configurable() == commands::Configurable::MinimumThinkingTime) {
        CManager.setMinimumThinkinTimeMilliSeconds((uint32_t)Config->value());
    } else if (Config->configurable() ==
               commands::Configurable::MaximumThinkingTime) {
        CManager.setMaximumThinkinTimeMilliSeconds((uint32_t)Config->value());
    } else if (Config->configurable() == commands::Configurable::MaxNodes) {
        const int64_t MaxNodes = Config->value();
        CManager.setMaxNodes(MaxNodes > 0 ? (uint64_t)MaxNodes : 0);
    } else if (Config->configurable() == commands::Configurable::MaxPly) {
        StateConfig->MaxPly = (uint16_t)Config->value();
    } else if (Config->configurable() == commands::Configurable::NumGPUs) {
        CManager.setNumGPUs((std::size_t)Config->value());
    } else if (Config->configurable() ==
               commands::Configurable::NumSearchThreadsPerGPU) {
        CManager.setNumSearchThreads((std::size_t)Config->value());
    } else if (Config->configurable() ==
               commands::Configurable::NumEvaluationThreadsPerGPU) {
        CManager.setNumEvaluationThreadsPerGPU((std::size_t)Config->value());
    } else if (Config->configurable() ==
               commands::Configurable::NumCheckmateSearchThreads) {
        CManager.setNumCheckmateSearchThreads((std::size_t)Config->value());
    } else if (Config->configurable() ==
               commands::Configurable::NumFeedThreads) {
        CManager.setNumFeedThreads((std::size_t)Config->value());
    } else if (Config->configurable() == commands::Configurable::BatchSize) {
        CManager.setBatchSize((std::size_t)Config->value());
    } else if (Config->configurable() == commands::Configurable::HashMemoryMB) {
        CManager.setAvailableMemoryMB((std::size_t)Config->value());
    } else if (Config->configurable() ==
               commands::Configurable::EvalCacheMemoryMB) {
        CManager.setEvalCacheMemoryMB((std::size_t)Config->value());
    } else if (Config->configurable() ==
               commands::Configurable::ThinkingTimeMargin) {
        CManager.setThinkingTimeMargin((uint32_t)Config->value());
    }
}

void Executor::setConfig(const commands::DoubleConfig* Config) {
    if (Config->configurable() == commands::Configurable::BlackDrawValue) {
        StateConfig->BlackDrawValue = (float)Config->value();
    } else if (Config->configurable() ==
               commands::Configurable::WhiteDrawValue) {
        StateConfig->WhiteDrawValue = (float)Config->value();
    }
}

void Executor::setConfig(const commands::StringConfig* Config) {
    if (Config->configurable() == commands::Configurable::WeightPath) {
        CManager.setWeightPath(Config->value());
    } else if (Config->configurable() == commands::Configurable::BookPath) {
        CManager.setBookPath(Config->value());
    }
}

} // namespace command
} // namespace engine
} // namespace nshogi
