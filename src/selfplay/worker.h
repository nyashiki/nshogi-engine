//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_SELFPLAY_WORKER_H
#define NSHOGI_ENGINE_SELFPLAY_WORKER_H

#include "../allocator/allocator.h"
#include "../mcts/evalcache.h"
#include "../worker/worker.h"
#include "framequeue.h"
#include "selfplayinfo.h"
#include "shogi816k.h"

#include <random>
#include <span>
#include <vector>

#include <nshogi/core/position.h>
#include <nshogi/solver/dfpn.h>

namespace nshogi {
namespace engine {
namespace selfplay {

class Worker : public worker::Worker {
 public:
    Worker(FrameQueue* QueueForSearch, FrameQueue* QueueForEvaluation,
           FrameQueue* QueueForSave, allocator::Allocator* NodeAllocator,
           allocator::Allocator* EdgeAllocator, mcts::EvalCache*,
           uint64_t NumPlayouts, uint16_t NumSamplingMoves,
           double FullSearchRatio,
           std::vector<core::Position>* InitialPositionsToPlay,
           bool UseShogi816k, std::vector<core::Position>* TabooPositions,
           SelfplayInfo*);

 private:
    bool doTask() override;

    SelfplayPhase initialize(Frame*);
    SelfplayPhase prepareRoot(Frame*) const;
    void configureRootSearch(Frame*, std::size_t NumMoves) const;
    SelfplayPhase selectLeaf(Frame*) const;
    SelfplayPhase checkTerminal(Frame*) const;
    SelfplayPhase backpropagate(Frame*) const;
    SelfplayPhase sequentialHalving(Frame*) const;
    SelfplayPhase judge(Frame*) const;
    SelfplayPhase transition(Frame*) const;

    double sampleNoise(Frame* F) const;
    double transformQ(double, uint64_t MaxN) const;
    template <bool IsRoot>
    mcts::Edge* pickUpEdgeToExplore(Frame*, core::Color SideToMove,
                                    mcts::Node*) const;
    mcts::Edge* pickUpEdgeToExplore(Frame*, core::Color SideToMove, mcts::Node*,
                                    int32_t Depth) const;
    double computeWinRate(Frame* F, core::Color SideToMove,
                          mcts::Node* Child) const;
    double computeWinRateOfChild(Frame* F, core::Color SideToMove,
                                 mcts::Node* Child) const;
    float computeQOfSelectedEdge(Frame* F, mcts::Edge* SelectedEdge) const;
    bool isCheckmated(Frame* F, std::span<const core::Move32> Moves) const;
    bool isTaboo(const core::State& State) const;
    int provenLossPlies(core::State& State, const core::StateConfig& Config,
                        int Remaining) const;
    std::size_t sampleTopMMoves(Frame*) const;
    uint16_t executeSequentialHalving(Frame*) const;
    void updateSequentialHalvingSchedule(Frame*, std::size_t NumActive,
                                         uint64_t Remaining) const;

    FrameQueue* FQueue;
    FrameQueue* EvaluationQueue;
    FrameQueue* SaveQueue;

    allocator::Allocator* NA;
    allocator::Allocator* EA;

    mcts::EvalCache* EvalCache;
    mutable mcts::EvalCache::EvalInfo CacheEvalInfo;

    mutable std::mt19937_64 MT;

    const uint64_t MyNumPlayouts;
    const uint16_t MyNumSamplingMoves;
    const double MyFullSearchRatio;

    std::vector<core::Position>* InitialPositions;
    std::vector<core::Position>* TabooPositions;

    const bool USE_SHOGI816K;
    PositionBuilderShogi816k PositionBuilder;

    mutable solver::dfpn::Solver Solver;

    SelfplayInfo* SInfo;
};

} // namespace selfplay
} // namespace engine
} // namespace nshogi

#endif // #ifndef NSHOGI_ENGINE_SELFPLAY_WORKER_H
