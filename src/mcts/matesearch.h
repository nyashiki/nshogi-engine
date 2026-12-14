//
// Copyright (c) 2026 @nyashiki
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_MCTS_MATESEARCH_H
#define NSHOGI_ENGINE_MCTS_MATESEARCH_H

#include "node.h"
#include "statistics.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace nshogi::engine::mcts {

// One pool per manager. Jobs borrow a node, but own their position including
// repetition history. The manager drains the pool before changing the tree.
class MateSearch {
 public:
    MateSearch(std::size_t NumThreads, Statistics*);
    ~MateSearch();

    void submit(Node*, const core::State&, uint16_t MaxPly, uint64_t Visits);
    void await();

 private:
    struct Job {
        Node* Target;
        core::State State;
        uint64_t MaxDepth;
    };

    void run();

    Statistics* const Stat;
    const std::size_t Width;
    std::vector<std::thread> Threads;
    std::mutex Mutex;
    std::condition_variable Ready;
    std::condition_variable Idle;
    std::deque<Job> Queue;
    std::atomic<std::size_t> Waiting{0};
    std::size_t Active = 0;
    bool Exiting = false;
};

} // namespace nshogi::engine::mcts
#endif
