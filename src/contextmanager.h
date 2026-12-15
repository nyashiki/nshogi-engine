//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_CONTEXTMANAGER_H
#define NSHOGI_ENGINE_CONTEXTMANAGER_H

#include "context.h"

#include <memory>

namespace nshogi {
namespace engine {

class ContextManager {
 public:
    ContextManager();

    const Context* getContext() const;

    void setIsPonderingEnabled(bool Value);

    void setReuseTree(bool Value);

    void setMinimumThinkinTimeMilliSeconds(uint32_t Value);

    void setMaximumThinkinTimeMilliSeconds(uint32_t Value);

    void setMaxNodes(uint64_t Value);

    void setNumGPUs(std::size_t GPUs);

    void setNumSearchThreads(std::size_t NumThreads);

    void setNumEvaluationThreadsPerGPU(std::size_t NumThreads);

    void setNumCheckmateSearchThreads(std::size_t NumCheckmateThreads);

    void setNumFeedThreads(std::size_t NumFeedThreads);

    void setBatchSize(std::size_t Size);

    void setThinkingTimeMargin(uint32_t Margin);

    void setLogMargin(uint32_t Margin);

    void setAvailableMemoryMB(std::size_t Memory);

    void setEvalCacheMemoryMB(std::size_t Memory);

    void setMemoryLimitFactor(double Factor);

    void setNumGarbageCollectorThreads(std::size_t Threads);

    void setWeightPath(const std::string& Path);

    void setSaveWeightCache(bool Value);

    void setBookEnabled(bool Value);

    void setRepetitionBookAllowed(bool Value);

    void setBookPath(const std::string& Path);

    void setIsNShogiExtensionLogEnabled(bool Value);

    void setPrintStatistics(bool Value);

 private:
    const std::unique_ptr<Context> Context_;
};

} // namespace engine
} // namespace nshogi

#endif // #ifndef NSHOGI_ENGINE_CONTEXTMANAGER_H
