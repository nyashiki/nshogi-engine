//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_MCTS_EVALUATIONQUEUE_H
#define NSHOGI_ENGINE_MCTS_EVALUATIONQUEUE_H

#include "../globalconfig.h"
#include "node.h"

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <tuple>
#include <vector>

namespace nshogi {
namespace engine {
namespace mcts {

struct Batch;

class EvaluationQueue {
 public:
    // A nonzero threshold enables sharing when requests start to queue up.
    EvaluationQueue(std::size_t MaxSize, std::size_t ShareAtSize = 0);

    bool isOpen() const;
    void open();
    void close();
    bool add(const core::State&, const core::StateConfig&, Node*);
    // With sharing enabled the consumer owns the returned features until
    // finishBatch() detaches all nodes waiting for each inference result.
    auto get(std::size_t NumElements, bool* HasPending = nullptr)
        -> std::tuple<std::vector<core::Color>, std::vector<Node*>,
                      std::vector<global_config::FeatureType>,
                      std::vector<uint64_t>>;
    std::size_t finishBatch(Batch& Results);
    std::size_t count() const;

    // Blocks until the queue has at least one element, the queue gets
    // closed, or Timeout elapses. Returns true if an element is available.
    bool waitForElements(std::chrono::microseconds Timeout);

 private:
    struct PendingEvaluation {
        uint64_t Hash = 0;
        Node* First = nullptr;
        const ml::FeatureBitboard* Features = nullptr;
        std::vector<Node*> Followers;

        bool matches(uint64_t Key, const global_config::FeatureType& Input,
                     const Node* Other) const;
    };

    PendingEvaluation& pending(uint64_t Hash);

    const std::size_t MaxQueueSize;
    const std::size_t SharingThreshold;
    bool IsOpen;
    mutable std::mutex Mutex;
    std::condition_variable CV;
    // Tuple of (side to move, node address, feature vector, hash of the state).
    std::queue<
        std::tuple<core::Color, Node*, global_config::FeatureType, uint64_t>>
        Queue;
    // Direct-mapped hints under Mutex. A collision takes the normal path.
    std::vector<PendingEvaluation> Pending;
    std::size_t NumTracked = 0;
    std::size_t NumFollowers = 0;
};

} // namespace mcts
} // namespace engine
} // namespace nshogi

#endif // #ifndef NSHOGI_ENGINE_MCTS_EVALUATIONQUEUE_H
