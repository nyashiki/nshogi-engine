//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_MCTS_EVALUATIONWORKER_H
#define NSHOGI_ENGINE_MCTS_EVALUATIONWORKER_H

#include "../context.h"
#include "../evaluate/evaluator.h"
#include "../globalconfig.h"
#include "../infer/infer.h"
#include "../worker/worker.h"
#include "evalcache.h"
#include "evaluationqueue.h"
#include "feedqueue.h"
#include "node.h"
#include "statistics.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <nshogi/ml/common.h>
#include <nshogi/ml/featurebitboard.h>
#include <thread>
#include <vector>

namespace nshogi {
namespace engine {
namespace mcts {

class EvaluationWorker : public worker::Worker {
 public:
    EvaluationWorker(const Context*, std::size_t ThreadId, std::size_t GPUId,
                     std::size_t BatchSize, EvaluationQueue*, FeedQueue*,
                     Statistics* Stat);
    ~EvaluationWorker();

 private:
    static constexpr std::size_t SEQUENTIAL_SKIP_THRESHOLD = 3;

    // How long to sleep on an empty queue before re-checking; bounds the
    // reaction time to a stop request while the queue stays empty.
    static constexpr std::chrono::microseconds EmptyQueueWaitTimeout{200};

    void initializationTask() override;
    bool doTask() override;
    void getBatch();
    std::unique_ptr<Batch> doInference();
    void addToFeedQueue(std::unique_ptr<Batch>&& B);

    const Context* PContext;

    const std::size_t MyThreadId;

    const std::size_t BatchSizeMax;
    EvaluationQueue* const EQueue;
    FeedQueue* const FQueue;

    std::unique_ptr<infer::Infer> Infer;
    std::unique_ptr<evaluate::Evaluator> Evaluator;
    std::size_t GPUId_;

    std::size_t BatchCount;
    bool BatchHasPending = false;
    // Search threads can compare these features until finishBatch().
    std::vector<global_config::FeatureType> PendingFeatures;
    core::Color* PendingSideToMoves;
    Node** PendingNodes;
    uint64_t* PendingHashes;

    Statistics* PStat;
};

} // namespace mcts
} // namespace engine
} // namespace nshogi

#endif // #ifndef NSHOGI_ENGINE_MCTS_EVALUATIONWORKER_H
