//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_MCTS_FEEDWORKER_H_
#define NSHOGI_ENGINE_MCTS_FEEDWORKER_H_

#include "../context.h"
#include "../worker/worker.h"
#include "evalcache.h"
#include "feedqueue.h"

#include <memory>

namespace nshogi {
namespace engine {
namespace mcts {

class FeedWorker : public worker::Worker {
 public:
    FeedWorker(const Context*, FeedQueue*, EvalCache*);

    bool doTask() override;

 private:
    template <bool NaNFallbackEnabled>
    void feedResults(Batch&);

    template <bool NaNFallbackEnabled>
    bool feedResult(Node* First, std::span<Node* const> Followers,
                    float* LegalPolicy, float WinRate, float DrawRate);

    const Context* PContext;
    FeedQueue* Queue;
    EvalCache* ECache;
};

} // namespace mcts
} // namespace engine
} // namespace nshogi

#endif // #ifndef NSHOGI_ENGINE_MCTS_FEEDWORKER_H_
