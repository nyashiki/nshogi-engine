//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_MCTS_NODE_H
#define NSHOGI_ENGINE_MCTS_NODE_H

#include "../allocator/allocator.h"
#include "../lock/spinlock.h"
#include "../math/fixedpoint.h"
#include "../math/score.h"
#include "edge.h"
#include "pointer.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <nshogi/core/movelist.h>
#include <nshogi/core/state.h>
#include <nshogi/core/types.h>
#include <span>
#include <utility>

namespace nshogi {
namespace engine {
namespace mcts {

struct Node {
 public:
    Node(Node* ParentNode)
        : Parent(ParentNode)
        , NumChildren(0)
        , ExpandedEnd(0)
        , VisitsAndVirtualLoss(0)
        , ExpectedScoreAccumulated(0)
        , DrawRateAccumulated(0)
        , PlyToTerminalSolved(0)
        , WinRatePredicted(0)
        , DrawRatePredicted(0)
        , SolverMove(0)
        , Repetition(core::RepetitionStatus::NoRepetition) {
    }

    static constexpr int VirtualLossShift = 40;
    static constexpr uint64_t VisitMask = (1ULL << VirtualLossShift) - 1;

    inline void resetParent(Node* P = nullptr) {
        // A promoted root is eligible for the larger root DFPN budget.
        // The old search and all its mate jobs have finished at reroot.
        if (P == nullptr && Parent != nullptr &&
            getSolverResult().isInvalid()) {
            setSolverResult(core::Move16::MoveNone());
        }
        Parent = P;
    }

    inline Node* getParent() {
        return Parent;
    }

    inline uint16_t getNumChildren() const {
        return NumChildren;
    }

    inline Pointer<Edge>& getEdge() {
        return Edges;
    }

    inline const Pointer<Edge>& getEdge() const {
        return Edges;
    }

    inline bool tryStartExpansion(Edge* E) {
        includeInExpandedRange(E);
        return !E->markExpanding();
    }

    inline void publishChild(Edge* E, Pointer<Node>&& Child) {
        assert(Child != nullptr);
        assert(Child->getParent() == this);
        includeInExpandedRange(E);
        E->setTarget(std::move(Child));
    }

    inline uint16_t getExpandedEnd() const {
        return ExpandedEnd.load(std::memory_order_acquire);
    }

    inline uint64_t incrementVirtualLoss() {
        constexpr uint64_t Value = 1ULL << VirtualLossShift;
        // The returned visit count gates reads of the expansion/evaluation.
        // Acquiring here also hands off a cancelled expansion when it is zero.
        return VisitsAndVirtualLoss.fetch_add(Value, std::memory_order_acq_rel);
    }

    inline void incrementVisits() {
        VisitsAndVirtualLoss.fetch_add(1, std::memory_order_release);
    }

    inline void incrementVisitsAndDecrementVirtualLoss() {
        constexpr uint64_t Value =
            (0xffffffffffffffffULL << VirtualLossShift) | 0b1ULL;
        VisitsAndVirtualLoss.fetch_add(Value, std::memory_order_release);
    }

    inline void decrementVirtualLoss() {
        constexpr uint64_t Value = 0xffffffffffffffffULL << VirtualLossShift;
        VisitsAndVirtualLoss.fetch_add(Value, std::memory_order_release);
    }

    inline uint64_t getVisitsAndVirtualLoss() const {
        return VisitsAndVirtualLoss.load(std::memory_order_acquire);
    }

    inline double getExpectedScoreAccumulated() const {
        return ExpectedScoreAccumulated.load(std::memory_order_acquire);
    }

    inline double getDrawRateAccumulated() const {
        return DrawRateAccumulated.load(std::memory_order_acquire);
    }

    // Score from this node's side to move, with draws worth DrawValue.
    inline double getScore(double DrawValue) const {
        const auto Stats = getSearchStats();
        assert(Stats.Visits > 0);
        return math::score::withDrawValue(Stats.ExpectedScoreSum, Stats.DrawSum,
                                          DrawValue) / (double)Stats.Visits;
    }

    struct SearchStats {
        uint64_t Visits;
        uint64_t VirtualLoss;
        double ExpectedScoreSum;
        double DrawSum;

        uint64_t virtualVisits() const {
            return Visits + VirtualLoss;
        }

        double scoreSumFromParent(double DrawValue) const {
            return math::score::withDrawValue((double)Visits - ExpectedScoreSum,
                                              DrawSum, DrawValue);
        }

        double scoreFromParent(double DrawValue) const {
            assert(Visits > 0);
            return scoreSumFromParent(DrawValue) / (double)virtualVisits();
        }
    };

    SearchStats getSearchStats() const {
        for (;;) {
            const uint64_t Counts = getVisitsAndVirtualLoss();
            const uint64_t Visits = Counts & VisitMask;
            const uint64_t VirtualLoss = Counts >> VirtualLossShift;
            if (Visits == 0) {
                return {0, VirtualLoss, 0.0, 0.0};
            }
            const double Score = getExpectedScoreAccumulated();
            const double Draw = getDrawRateAccumulated();
            // Seeing either new sum also acquires its writer's lock operation.
            // If that writer has unlocked, its visit increment is visible to
            // the final check. Reservations alone do not change the sums.
            if (!BackupLock.isLocked() &&
                (VisitsAndVirtualLoss.load(std::memory_order_relaxed) &
                 VisitMask) == Visits) {
                return {Visits, VirtualLoss, Score, Draw};
            }
        }
    }

    inline int16_t getPlyToTerminalSolved() const {
        return PlyToTerminalSolved.load(std::memory_order_acquire);
    }

    bool isSolved() const {
        return Solved.load(std::memory_order_acquire);
    }

    bool isSolvedDraw() const {
        return isSolved() && getPlyToTerminalSolved() == 0;
    }

    void setSolvedDraw() {
        if (Parent != nullptr) {
            Parent->SolvedMoves.fetch_or(DrawingMove,
                                         std::memory_order_relaxed);
        }
        PlyToTerminalSolved.store(0, std::memory_order_relaxed);
        Solved.store(true, std::memory_order_release);
    }

    inline void setPlyToTerminalSolved(int16_t Ply) {
        if (Ply > 0) {
            SolvedMoves.fetch_or(WinningMove, std::memory_order_relaxed);
        } else if (Ply < 0 && Parent != nullptr) {
            Parent->SolvedMoves.fetch_or(WinningMove,
                                         std::memory_order_relaxed);
        }
        PlyToTerminalSolved.store(Ply, std::memory_order_release);
        Solved.store(Ply != 0, std::memory_order_release);
    }

    // Set by the expansion owner before publishing the first visit.
    void setDrawValue(float Value) {
        SideDrawValue = Value;
    }

    inline float getWinRatePredicted() const {
        return WinRatePredicted;
    }

    inline float getDrawRatePredicted() const {
        return DrawRatePredicted;
    }

    inline int16_t expand(std::span<const core::Move32> MoveList,
                          allocator::Allocator* Allocator) {
        assert((VisitsAndVirtualLoss & VisitMask) == 0);
        assert(MoveList.size() > 0);
        assert(NumChildren == 0);
        assert(Edges == nullptr);

        Edges.mallocArray(Allocator, MoveList.size());
        if (Edges == nullptr) {
            // There is no available memory.
            return -1;
        }

        for (std::size_t I = 0; I < MoveList.size(); ++I) {
            Edges[I].setMove(core::Move16(MoveList[I]));
        }

        NumChildren = (uint16_t)MoveList.size();
        return (int16_t)NumChildren;
    }

    inline void setEvaluation(const float* Policy, float WinRate,
                              float DrawRate) {
        if (Policy != nullptr) {
            for (std::size_t I = 0; I < getNumChildren(); ++I) {
                Edges[I].setProbability(Policy[I]);
            }
        }

        WinRatePredicted = WinRate;
        DrawRatePredicted = DrawRate;
    }

    inline void sort() {
        // Published child indices must remain stable for ExpandedEnd.
        assert(getExpandedEnd() == 0);
        std::sort(Edges.get(), Edges.get() + getNumChildren(),
                  [](const Edge& E1, const Edge& E2) {
                      return E1.getProbability() > E2.getProbability();
                  });
    }

    template <bool DecrementVirtualLoss = true>
    inline void updateAncestors(float ConditionalWinRate, float DrawRate) {
        // Convert once at the leaf, before averaging. Keep the raw network
        // predictions in WinRatePredicted/DrawRatePredicted for later visits.
        double ExpectedScore =
            math::score::toExpectedScore(ConditionalWinRate, DrawRate);
        double OpponentScore = 1.0 - ExpectedScore;
        for (Node* N = this; N != nullptr; N = N->Parent) {
            const auto Moves = N->SolvedMoves.load(std::memory_order_relaxed);
            if (Moves != 0) {
                const bool Win = (Moves & WinningMove) != 0;
                const double SolvedQ = Win ? 1.0 : N->SideDrawValue;
                if (SolvedQ > math::score::withDrawValue(
                                  ExpectedScore, DrawRate, N->SideDrawValue)) {
                    ExpectedScore = Win ? 1.0 : 0.5;
                    OpponentScore = 1.0 - ExpectedScore;
                    DrawRate = Win ? 0.0f : 1.0f;
                }
            }
            N->recordVisit<DecrementVirtualLoss>(ExpectedScore, DrawRate);
            // Flipping twice by subtraction can round a small score to zero.
            std::swap(ExpectedScore, OpponentScore);
        }
    }

    void updateTerminal(float WinRate, float DrawRate, bool Proven) {
        setEvaluation(nullptr, WinRate, DrawRate);
        if (Proven) {
            if (DrawRate == 0.0f) {
                setPlyToTerminalSolved(WinRate == 1.0f ? 1 : -1);
            } else {
                setSolvedDraw();
            }
        }
        updateAncestors(WinRate, DrawRate);
    }

    inline core::RepetitionStatus getRepetitionStatus() const {
        return Repetition;
    }

    inline void setRepetitionStatus(core::RepetitionStatus Value) {
        Repetition = Value;
    }

    Edge* mostPromisingEdgeV1() {
        const uint16_t NumChildren_ = getNumChildren();

        if (NumChildren_ == 0) {
            return nullptr;
        }

        if (auto* SolverEdge = getSolverEdge()) {
            return SolverEdge;
        }

        uint64_t MostVisitedCount = 0;
        Edge* MostVisitedEdge = nullptr;
        Edge* DrawEdge = nullptr;

        for (uint16_t I = 0; I < NumChildren_; ++I) {
            Edge* E = &getEdge()[I];
            const Node* Child = E->getTarget();

            if (Child == nullptr) {
                // An unsearched move is still preferable to a proven loss.
                if (MostVisitedEdge == nullptr) {
                    MostVisitedEdge = E;
                }
                continue;
            }

            if (Child->isSolved()) {
                const auto Ply = Child->getPlyToTerminalSolved();
                if (Ply < 0) {
                    return E;
                }
                if (Ply == 0 && DrawEdge == nullptr) {
                    DrawEdge = E;
                }
                continue;
            }

            const uint64_t ChildVisits =
                Child->getVisitsAndVirtualLoss() & VisitMask;
            if (MostVisitedEdge == nullptr || ChildVisits > MostVisitedCount) {
                MostVisitedCount = ChildVisits;
                MostVisitedEdge = E;
            }
        }

        // Pruning a drawn move from PUCT must not cost us the draw at play.
        if (DrawEdge != nullptr) {
            if (MostVisitedCount == 0) {
                return DrawEdge;
            }
            const auto S = MostVisitedEdge->getTarget()->getSearchStats();
            if (S.scoreSumFromParent(SideDrawValue) <=
                (double)S.Visits * SideDrawValue) {
                return DrawEdge;
            }
        }

        return MostVisitedEdge != nullptr ? MostVisitedEdge : longestLossEdge();
    }

    Edge* mostPromisingEdgeV2() {
        const uint16_t NumChildren_ = getNumChildren();

        if (NumChildren_ == 0) {
            return nullptr;
        }

        if (auto* SolverEdge = getSolverEdge()) {
            return SolverEdge;
        }

        double ScoreMax = 0;
        Edge* ScoreMaxEdge = nullptr;

        for (uint16_t I = 0; I < NumChildren_; ++I) {
            Edge* E = &getEdge()[I];
            const Node* Child = E->getTarget();

            if (Child == nullptr) {
                if (ScoreMaxEdge == nullptr) {
                    ScoreMaxEdge = E;
                }
                continue;
            }

            const auto Ply = Child->getPlyToTerminalSolved();
            if (Ply < 0) {
                return E;
            }
            if (Ply > 0) {
                continue;
            }

            // Rank accumulated neutral scores from the parent's perspective.
            const auto Stats = Child->getSearchStats();
            const double ChildScore =
                (double)Stats.Visits - Stats.ExpectedScoreSum;

            if (ScoreMaxEdge == nullptr || ChildScore > ScoreMax) {
                ScoreMax = ChildScore;
                ScoreMaxEdge = E;
            }
        }

        return ScoreMaxEdge != nullptr ? ScoreMaxEdge : longestLossEdge();
    }

    Edge* mostPromisingEdge() {
        return mostPromisingEdgeV1();
    }

    bool needsMateSearch() const {
        return SolverMove.load(std::memory_order_relaxed) ==
               core::Move16::MoveNone().value();
    }

    bool tryStartMateSearch() {
        uint16_t Expected = core::Move16::MoveNone().value();
        // Revisited nodes usually have an owner or a result already. Keep
        // that path read-only to avoid contending for the cache line.
        return needsMateSearch() &&
               SolverMove.compare_exchange_strong(
                   Expected, core::Move16::MoveNull().value(),
                   std::memory_order_relaxed);
    }

    void setSolverResult(core::Move16 Move) {
        assert(!Move.isNull());
        SolverMove.store(Move.value(), std::memory_order_release);
    }

    core::Move16 getSolverResult() const {
        const auto Move = core::Move16::fromValue(
            SolverMove.load(std::memory_order_acquire));
        return Move.isNull() ? core::Move16::MoveNone() : Move;
    }

    void releaseEdges(allocator::Allocator* Allocator) {
        Edges.destroy(Allocator, NumChildren);
        NumChildren = 0;
        ExpandedEnd.store(0, std::memory_order_relaxed);
    }

 private:
    Edge* getSolverEdge() {
        const auto Move = getSolverResult();
        if (!Move.isNone() && !Move.isInvalid()) {
            // The solver's mating move can follow a tree win in prior order.
            for (uint16_t I = 0; I < NumChildren; ++I) {
                if (Edges[I].getMove() == Move) {
                    return &Edges[I];
                }
            }
        }
        return nullptr;
    }

    // Called only when every legal move gives the opponent a proven win.
    Edge* longestLossEdge() {
        Edge* Best = nullptr;
        int16_t Longest = 0;
        for (uint16_t I = 0; I < NumChildren; ++I) {
            const auto Ply = Edges[I].getTarget()->getPlyToTerminalSolved();
            if (Ply > Longest) {
                Longest = Ply;
                Best = &Edges[I];
            }
        }
        return Best;
    }

    template <bool DecrementVirtualLoss>
    void recordVisit(double Score, double Draw) {
        // Lock only this node, releasing it before moving to its parent.
        std::lock_guard Guard(BackupLock);
        ExpectedScoreAccumulated.store(
            ExpectedScoreAccumulated.load(std::memory_order_relaxed) + Score,
            std::memory_order_release);
        DrawRateAccumulated.store(
            DrawRateAccumulated.load(std::memory_order_relaxed) + Draw,
            std::memory_order_release);
        if constexpr (DecrementVirtualLoss) {
            incrementVisitsAndDecrementVirtualLoss();
        } else {
            incrementVisits();
        }
    }

    void includeInExpandedRange(Edge* E) {
        assert(E >= Edges.get() && E < Edges.get() + NumChildren);
        const uint16_t End = static_cast<uint16_t>(E - Edges.get() + 1);
        uint16_t Previous = ExpandedEnd.load(std::memory_order_relaxed);
        while (Previous < End && !ExpandedEnd.compare_exchange_weak(
                                     Previous, End, std::memory_order_release,
                                     std::memory_order_relaxed)) {
        }
    }

    // Parent changes only while search/evaluation workers are stopped.
    Node* Parent;
    // Expansion and evaluation have one owner until the first release visit
    // increment. Concurrent readers must acquire a nonzero visit count before
    // reading these fields, Edges, its moves/priors, or the raw predictions and
    // repetition below. Edge::Ready publishes construction, not evaluation.
    uint16_t NumChildren;
    // Exclusive upper bound of claimed or published child indices. A failed
    // allocation can leave a hole in this range.
    std::atomic<uint16_t> ExpandedEnd;
    float SideDrawValue = 0.5f;
    Pointer<Edge> Edges;

    // Variables updated in search iteration.
    std::atomic<uint64_t> VisitsAndVirtualLoss;
    // Sum of P(win) + P(draw) / 2, from this node's side to move.
    std::atomic<double> ExpectedScoreAccumulated;
    std::atomic<double> DrawRateAccumulated;
    std::atomic<int16_t> PlyToTerminalSolved;
    lock::SpinLock BackupLock;
    // Max over solved edges needs only the presence of a win or a draw.
    enum : uint8_t { DrawingMove = 1, WinningMove = 2 };
    std::atomic<uint8_t> SolvedMoves{0};

    // Raw outputs of the evaluation function. WinRatePredicted is
    // P(win | not draw), not the neutral expected score accumulated above.
    float WinRatePredicted;
    float DrawRatePredicted;

    // MoveNone is unsearched, MoveNull is claimed, and MoveInvalid means
    // the bounded search finished without a proof. A mating move is final.
    std::atomic<uint16_t> SolverMove;

    core::RepetitionStatus Repetition;
    // Once solved, a zero ply is a draw. Its sign gives the winner otherwise.
    std::atomic<bool> Solved{false};
};

static_assert(sizeof(Node) == 64, "Node must fit in one 64-byte cache line");

} // namespace mcts
} // namespace engine
} // namespace nshogi

#endif // #ifndef NSHOGI_ENGINE_MCTS_NODE_H
