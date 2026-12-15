//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_MCTS_SEARCHWORKER_H
#define NSHOGI_ENGINE_MCTS_SEARCHWORKER_H

#include "../context.h"
#include "../limit.h"
#include "../lock/spinlock.h"
#include "../logger/logger.h"
#include "../worker/worker.h"
#include "edge.h"
#include "evalcache.h"
#include "evaluationqueue.h"
#include "matesearch.h"
#include "node.h"
#include "statistics.h"

#include <nshogi/core/state.h>
#include <nshogi/core/stateconfig.h>

#include <chrono>
#include <functional>
#include <vector>

namespace nshogi {
namespace engine {
namespace mcts {

class SearchWorker : public worker::Worker {
 public:
    SearchWorker(MateSearch*, allocator::Allocator* NodeAllocator,
                 allocator::Allocator* EdgeAllocator, EvaluationQueue*,
                 EvalCache*, Statistics* Stat);
    ~SearchWorker();

    void updateRoot(const core::State&, const core::StateConfig&, Node*);

 protected:
    static constexpr int32_t CBase = 19652;
    static constexpr double CInit = 1.25;

    // Back off only after several bounded retries fail. A short pause
    // keeps workers responsive to new results while a long wait (e.g.
    // a single forced move pending) should release the core.
    static constexpr uint32_t NullLeafStreakToPause = 3;
    static constexpr uint32_t NullLeafStreakToSleep = 1024;
    static constexpr std::chrono::microseconds NullLeafRetryPause{2};
    static constexpr std::chrono::microseconds NullLeafSleep{50};

    bool doTask() override;

    Node* collectOneLeaf(Node** BlockedPath = nullptr);
    Node* collectWithRetries();
    Edge* computeUCBMaxEdge(Node*, uint16_t NumChildren, uint64_t PriorCounts,
                            bool regardNotVisitedWin,
                            const Edge* RetryEdge = nullptr);

    MateSearch* const Mates;

    std::unique_ptr<core::State> State;
    core::StateConfig Config;
    Node* RootNode;
    uint16_t RootPly;
    core::Color RootSideToMove;

    allocator::Allocator* NA;
    allocator::Allocator* EA;
    EvaluationQueue* EQueue;
    EvalCache* ECache;
    Statistics* PStat;
    uint32_t ConsecutiveNullLeaves;
    const Edge* LastBlockedEdge;

    EvalCache::EvalInfo CacheEvalInfo;
};

class SearchWorkerMaster : public SearchWorker {
 public:
    SearchWorkerMaster(const Context*, MateSearch*,
                       allocator::Allocator* NodeAllocator,
                       allocator::Allocator* EdgeAllocator, EvaluationQueue*,
                       EvalCache*, Statistics*,
                       std::function<void()> SearchStopCallback,
                       std::shared_ptr<logger::Logger>);
    ~SearchWorkerMaster() override;

    // Call only before start(), after any previous search has been awaited.
    void setLimit(const engine::Limit& L);

    void start() override;
    void start(uint64_t InitialVisits);
    // Wait for both the search loop and its asynchronous stop callback.
    void await() override;
    bool doTask() override;
    void issueStop();

    void enableImmediateLog();
    void disableImmediateLog();

 private:
    logger::PVLog getPVLog() const;
    void dumpPVLog(uint64_t Elapsed) const;

    bool isRootSolved() const;
    bool checkNodeLimit() const;
    bool checkMemoryBudget() const;
    bool checkThinkingTimeBudget(uint64_t Elapsed) const;
    bool hasMadeUpMind(uint64_t Elapsed);

    bool checkSearchToStop(uint64_t Elapsed);

    const Context* PContext;
    const std::function<void()> Callback;
    std::shared_ptr<logger::Logger> Logger;
    bool ImmediateLogEnabled;

    engine::Limit Limit;

    std::chrono::time_point<std::chrono::steady_clock> SearchStartTime;
    uint64_t NumNodesAtStart;
    uint64_t LogOutputPrevious;

    bool Exiting;
    std::mutex Mutex;
    std::atomic<bool> CallbackCalled;
    bool ToCallCallback;
    std::thread StopCallThread;
    std::condition_variable StopCV;
    std::condition_variable CallbackDoneCV;

    // Variables for checking if we make up the best move.
    uint64_t MadeUpCheckElapsedPrevious;
    const Edge* BestEdgePrevious;
    std::vector<double> VisitsPrevious;
};

} // namespace mcts
} // namespace engine
} // namespace nshogi

#endif // #ifndef NSHOGI_ENGINE_MCTS_SEARCHWORKER_H
