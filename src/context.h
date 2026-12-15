//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_CONTEXT_H
#define NSHOGI_ENGINE_CONTEXT_H

#include <cinttypes>
#include <string>

namespace nshogi {
namespace engine {

class Context {
 public:
    bool isPonderingEnabled() const;

    bool reuseTree() const;

    uint32_t getMinimumThinkingTimeMilliseconds() const;

    uint32_t getMaximumThinkingTimeMilliseconds() const;

    uint64_t getMaxNodes() const;

    std::size_t getNumGPUs() const;

    std::size_t getNumSearchThreads() const;

    std::size_t getNumEvaluationThreadsPerGPU() const;

    std::size_t getNumCheckmateSearchThreads() const;

    std::size_t getNumFeedThreads() const;

    std::size_t getBatchSize() const;

    uint32_t getThinkingTimeMargin() const;

    uint32_t getLogMargin() const;

    const std::string& getWeightPath() const;

    bool saveWeightCache() const;

    bool isBookEnabled() const;

    const std::string& getBookPath() const;

    uint64_t getMaxBookPly() const;

    std::size_t getAvailableMemoryMB() const;

    std::size_t getEvalCacheMemoryMB() const;

    double getMemoryLimitFactor() const;

    std::size_t getNumGarbageCollectorThreads() const;

    bool isRepetitionBookAllowed() const;

    bool isNShogiExtensionLogEnabled() const;

    bool printStatistics() const;

    bool isNaNFallbackEnabled() const;

 private:
    bool IsPonderingEnabled = true;
    bool ReuseTree = true;

    uint32_t MinimumThinkingTimeMilliSeconds = 0;
    uint32_t MaximumThinkingTimeMilliSeconds = 60 * 60 * 1000; // one hour.
    uint64_t MaxNodes = 0;

    std::size_t NumGPUs = 1;
    std::size_t NumSearchThreads = 2;
    std::size_t NumEvaluationThreadsPerGPU = 2;
    std::size_t NumCheckmateSearchThreads = 2;
    std::size_t NumFeedThreads = 4;

    std::size_t BatchSize = 128;

    uint32_t ThinkingTimeMargin = 500;

    uint32_t LogMargin = 800;

    std::size_t AvailableMemoryMB = 8 * 1024;
    double MemoryLimitFactor = 0.8;
    std::size_t NumGarbageCollectorThreads = 2;

    std::size_t EvalCacheMemoryMB = 8 * 1024;

    bool IsRepetitionBookAllowed = true;

    std::string WeightPath = "./res/model.onnx";
    bool SaveWeightCache = true;

    bool IsBookEnabled = false;
    std::string Bookpath = "";
    uint64_t MaxBookPly = 0;

    bool IsNShogiExtensionLogEnabled = true;

    bool PrintStatistics = true;

    bool IsNaNFallbackEnabled = false;

    friend class ContextManager;
};

} // namespace engine
} // namespace nshogi

#endif // #ifndef NSHOGI_ENGINE_CONTEXT_H
