//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "searchworker.h"
#include "../globalconfig.h"

#include <chrono>
#include <cmath>
#include <limits>
#include <thread>
#include <utility>

#include <nshogi/core/movegenerator.h>

namespace nshogi {
namespace engine {
namespace mcts {

namespace {

void cancelVirtualLoss(Node* N) {
    do {
        N->decrementVirtualLoss();
        N = N->getParent();
    } while (N != nullptr);
}

} // namespace

SearchWorker::SearchWorker(bool CheckmateSearchEnabled,
                           allocator::Allocator* NodeAllocator,
                           allocator::Allocator* EdgeAllocator,
                           EvaluationQueue* EQ, EvalCache* EC, Statistics* Stat)
    : worker::Worker(true)
    , MyCheckmateSearchEnabled(CheckmateSearchEnabled)
    , NA(NodeAllocator)
    , EA(EdgeAllocator)
    , EQueue(EQ)
    , ECache(EC)
    , DfPnSolver(CheckmateSearchEnabled ? 64 : 0)
    , PStat(Stat)
    , ConsecutiveNullLeaves(0)
    , LastBlockedEdge(nullptr) {

    spawnThread();
}

SearchWorker::~SearchWorker() {
}

void SearchWorker::updateRoot(const core::State& S,
                              const core::StateConfig& StateConfig,
                              Node* Root) {
    State = std::make_unique<core::State>(S.clone());
    Config = StateConfig;
    RootNode = Root;
    RootSideToMove = State->getSideToMove();

    RootPly = State->getPly();
    ConsecutiveNullLeaves = 0;
    LastBlockedEdge = nullptr;
    AllocationFailures.clear();
    RecheckingEdgeMemory = false;
}

void SearchWorker::recordAllocationFailure(Node* N) {
    if (AllocationFailures.empty()) {
        const auto Visits = RootNode->getVisitsAndVirtualLoss() & Node::VisitMask;
        const auto Availability = EA->getAvailabilityVersion();
        if (Visits != VisitsAtAllocationFailure ||
            Availability != EdgeAvailabilityAtFailure) {
            RecheckingEdgeMemory = false;
        }
        VisitsAtAllocationFailure = Visits;
        EdgeAvailabilityAtFailure = Availability;
    }
    AllocationFailures.insert(N);
}

bool SearchWorker::prepareAllocationRetry() {
    if ((RootNode->getVisitsAndVirtualLoss() & Node::VisitMask) !=
            VisitsAtAllocationFailure ||
        EA->getAvailabilityVersion() != EdgeAvailabilityAtFailure) {
        AllocationFailures.clear();
        RecheckingEdgeMemory = false;
    } else if (AllocationFailures.contains(RootNode)) {
        // The first failure may precede the availability snapshot. Confirm
        // it with a fresh pass before declaring the entire root exhausted.
        if (RecheckingEdgeMemory) {
            return false;
        }
        AllocationFailures.clear();
        RecheckingEdgeMemory = true;
    }
    return true;
}

bool SearchWorker::edgeMemoryExhausted() const {
    // Include virtual losses here: queued evaluations must be allowed to
    // finish before the master can stop for lack of an expandable path.
    return RecheckingEdgeMemory && AllocationFailures.contains(RootNode) &&
           RootNode->getVisitsAndVirtualLoss() == VisitsAtAllocationFailure &&
           EA->getAvailabilityVersion() == EdgeAvailabilityAtFailure;
}

Node* SearchWorker::collectOneLeaf() {
    Node* CurrentNode = RootNode;
    const Edge* RetryEdge = std::exchange(LastBlockedEdge, nullptr);
    if (!AllocationFailures.empty() && !prepareAllocationRetry()) {
        return nullptr;
    }

    while (true) {
        const uint64_t VisitsAndVirtualLossOld =
            CurrentNode->incrementVirtualLoss();
        const uint64_t Visits = VisitsAndVirtualLossOld & Node::VisitMask;

        if (Visits == 0) {
            if (VisitsAndVirtualLossOld == 0) {
                return CurrentNode;
            } else {
                // Another thread has collected this leaf node,
                // so there is nothing to do here.
                cancelVirtualLoss(CurrentNode);
                return nullptr;
            }
        }

        const uint16_t NumChildren = CurrentNode->getNumChildren();

        // If the number of visits of the node is larger than zero and
        // the number of children of it is zero, the state is a terminal state
        // and therefore the node is a leaf node.
        if (Visits > 0 && NumChildren == 0) {
            break;
        }

        // If the state is a repetition state, we regard the node as a leaf
        // node. But when the node is the root node, we don't so that the search
        // can proceed to have the children of the root in the tree.
        if (CurrentNode != RootNode &&
            CurrentNode->getRepetitionStatus() !=
                core::RepetitionStatus::NoRepetition) {
            break;
        }

        // If the ply of the state is equal to (or greater than) the max ply,
        // the game result is draw.
        if (State->getPly() >= Config.MaxPly) {
            break;
        }

        // If `getPlyToTerminalSolved()` returns a non-zero value,
        // it means the game theoretical value has already been solved and
        // therefore we don't have to search this node furthermore.
        if (CurrentNode->getPlyToTerminalSolved() != 0) {
            break;
        }

        Edge* E = computeUCBMaxEdge(CurrentNode, NumChildren,
                                    VisitsAndVirtualLossOld, false, RetryEdge);
        // computeUCBMaxEdge() can return nullptr if many threads reaches on the
        // same leaf node.
        if (E == nullptr) {
            PStat->incrementNumNullUCBMaxEdge();
            cancelVirtualLoss(CurrentNode);
            return nullptr;
        }

        State->doMove(State->getMove32FromMove16(E->getMove()));

        Node* Target = E->getTarget();
        // If `Target` is nullptr,
        // we have not extracted the child of this node.
        if (Target == nullptr) {
            if (!CurrentNode->tryStartExpansion(E)) {
                PStat->incrementNumConflictNodeAllocation();
                cancelVirtualLoss(CurrentNode);
                return nullptr;
            }

            // Malloc a new node first before getting the lock for speed.
            Pointer<Node> NewNode;
            NewNode.malloc(NA, CurrentNode);

            if (NewNode == nullptr) {
                // If there is no available memory, it has failed to allocate a
                // new node. Roll back the expanding mark so that this edge
                // does not remain in the "being expanded" state forever.
                E->unmarkExpanding();
                PStat->incrementNumFailedToAllocateNode();
                cancelVirtualLoss(CurrentNode);
                return nullptr;
            }

            auto* NewNodePtr = NewNode.get();
            NewNodePtr->incrementVirtualLoss();
            CurrentNode->publishChild(E, std::move(NewNode));

            return NewNodePtr;
        }

        CurrentNode = Target;
    }

    return CurrentNode;
}

int16_t SearchWorker::expandLeaf(Node* LeafNode) {
    const auto Moves = core::MoveGenerator::generateLegalMoves(*State);
    const uint16_t NumMoves = (uint16_t)Moves.size();

    if (NumMoves == 0) {
        return 0;
    }

    return LeafNode->expand(Moves, EA);
}

void SearchWorker::immediateUpdateByWin(Node* LeafNode) {
    LeafNode->setEvaluation(nullptr, 1.0f, 0.0f);
    LeafNode->setPlyToTerminalSolved(1);
    LeafNode->updateAncestors(1.0f, 0.0f);
}

void SearchWorker::immediateUpdateByLoss(Node* LeafNode) {
    LeafNode->setEvaluation(nullptr, 0.0f, 0.0f);
    LeafNode->setPlyToTerminalSolved(-1);
    LeafNode->updateAncestors(0.0f, 0.0f);
}

void SearchWorker::immediateUpdateByDraw(Node* LeafNode) {
    LeafNode->setEvaluation(nullptr, 0.5f, 1.0f);
    LeafNode->updateAncestors(0.5f, 1.0f);
}

void SearchWorker::immediateUpdate(Node* LeafNode) {
    float WinRate = LeafNode->getWinRatePredicted();
    float DrawRate = LeafNode->getDrawRatePredicted();

    const auto RS = LeafNode->getRepetitionStatus();
    if (RS == core::RepetitionStatus::NoRepetition) {
        const auto PlyToTerminal = LeafNode->getPlyToTerminalSolved();
        if (PlyToTerminal > 0) {
            WinRate = 1.0;
            DrawRate = 0.0;
        } else if (PlyToTerminal < 0) {
            WinRate = 0.0;
            DrawRate = 0.0;
        }
    }

    LeafNode->updateAncestors(WinRate, DrawRate);
}

void SearchWorker::searchForMate(Node* N) {
    const auto StartTime = std::chrono::steady_clock::now();
    const auto CheckmateSequence = DfPnSolver.solveWithPV(
        State.get(), 1000,
        static_cast<uint64_t>(std::min(64, Config.MaxPly - State->getPly())));
    const auto EndTime = std::chrono::steady_clock::now();
    const auto Elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        EndTime - StartTime);
    PStat->incrementNumSolverWorked();
    PStat->updateSolverElapsed(static_cast<uint64_t>(Elapsed.count()));

    if (CheckmateSequence.empty()) {
        N->setSolverResult(core::Move16::MoveInvalid());
    } else {
        // A reader can stop the search as soon as it sees the solved distance.
        N->setSolverResult(core::Move16(CheckmateSequence.front()));
        N->setPlyToTerminalSolved(
            static_cast<int16_t>(CheckmateSequence.size()));
    }
}

Edge* SearchWorker::computeUCBMaxEdge(Node* N, uint16_t NumChildren,
                                      uint64_t PriorCounts,
                                      bool regardNotVisitedWin,
                                      const Edge* RetryEdge) {
    if (AllocationFailures.empty()) {
        return selectEdge<false>(N, NumChildren, PriorCounts,
                                 regardNotVisitedWin, RetryEdge);
    }
    return selectEdge<true>(N, NumChildren, PriorCounts, regardNotVisitedWin,
                            RetryEdge);
}

template <bool SkipAllocationFailures>
Edge* SearchWorker::selectEdge(Node* N, uint16_t NumChildren,
                               uint64_t PriorCounts, bool regardNotVisitedWin,
                               const Edge* RetryEdge) {
    assert(NumChildren > 0);
    if (MyCheckmateSearchEnabled && N->tryStartMateSearch()) {
        searchForMate(N);
    }

    // The reservation RMW already returned a coherent N excluding ourselves.
    // Only the first-visit shortcut needs to check for intervening claims.
    assert((PriorCounts & Node::VisitMask) > 0);
    if (!SkipAllocationFailures && (PriorCounts & Node::VisitMask) == 1) {
        const uint64_t ArrivalRank = PriorCounts >> Node::VirtualLossShift;
        const auto End = N->getExpandedEnd();
        if (ArrivalRank == 0 && End == 0) {
            return &N->getEdge()[0];
        }
        PriorCounts = N->getVisitsAndVirtualLoss() -
                      (1ULL << Node::VirtualLossShift);
        const uint64_t Rank =
            std::min(ArrivalRank, PriorCounts >> Node::VirtualLossShift);
        // The next move in arrival order is still free if all existing
        // claims precede it. Otherwise inspect the individual edges.
        if ((PriorCounts & Node::VisitMask) == 1 &&
            (End == 0 ||
             (End <= Rank && Rank < NumChildren && RetryEdge == nullptr))) {
            if (Rank == 0) {
                return &N->getEdge()[0];
            }
            if (Rank >= NumChildren) {
                PStat->incrementNumTooManyVirtualLossEdge();
                return nullptr;
            }
            if (2.0 * N->getEdge()[Rank].getProbability() >
                N->getEdge()[0].getProbability()) {
                return &N->getEdge()[Rank];
            }
            LastBlockedEdge = &N->getEdge()[0];
            PStat->incrementNumSpeculativeFailedEdge();
            return nullptr;
        }
    }

    const uint64_t CurrentVirtualVisits =
        (PriorCounts & Node::VisitMask) + (PriorCounts >> Node::VirtualLossShift);
    const double DrawValue = State->getSideToMove() == core::Black
                                 ? Config.BlackDrawValue
                                 : Config.WhiteDrawValue;
    const double Const =
        (std::log((double)(CurrentVirtualVisits + CBase) / (double)CBase) +
         CInit) *
        std::sqrt((double)CurrentVirtualVisits);

    Edge* UCBMaxEdge = nullptr;
    const Edge* BlockedEdge = nullptr;
    double UCBMaxValue = std::numeric_limits<double>::lowest();
    bool IsAllTargetLoss = true;
    bool HasAllocationFailure = false;
    int32_t WinTargetPlyMin = 10000;
    int32_t LossTargetPlyMax = 0;

    Edge* ShortestWinEdge = nullptr;
    Edge* LongestLossEdge = nullptr;

    for (uint16_t I = 0; I < NumChildren; ++I) {
        auto* const Edge = &N->getEdge()[I];
        auto* const Child = Edge->getTarget();
        if constexpr (SkipAllocationFailures) {
            if (Child && AllocationFailures.contains(Child) &&
                Child->getPlyToTerminalSolved() == 0) {
                HasAllocationFailure = true;
                continue;
            }
        }

        const auto Stats =
            Child ? Child->getSearchStats() : Node::SearchStats{};
        if (Stats.Visits == 0) {
            // A claim without a published node represents one virtual visit.
            // Once published, the child's own count is authoritative, even
            // when an evaluation was cancelled and it is available again.
            const uint64_t Pending = Child ? Stats.VirtualLoss
                                           : (Edge->isExpanding() ? 1U : 0U);
            IsAllTargetLoss = false;
            double UCBValue = Const * Edge->getProbability();
            if (Pending != 0) {
                PStat->incrementNumBeingExtractedChildren();
                // If this worker just rolled back at this very edge, count
                // its demand once locally. Other moves retain their scores.
                const uint64_t RetryLoss = (Edge == RetryEdge) ? 1 : 0;
                UCBValue /= (double)(1 + Pending + RetryLoss);
            } else if (regardNotVisitedWin) {
                UCBValue += 1.0;
            }
            if (UCBValue > UCBMaxValue) {
                UCBMaxValue = UCBValue;
                // If the best move is pending, retry after rolling back this
                // descent instead of allocating a lower-scoring branch.
                UCBMaxEdge = Pending == 0 ? Edge : nullptr;
                BlockedEdge = Pending == 0 ? nullptr : Edge;
            }
            if (Pending == 0 && I + 1 >= N->getExpandedEnd()) {
                // The remaining moves are free and have no higher prior.
                break;
            }
            continue;
        }

        const int32_t PlyToTerminal =
            static_cast<int32_t>(Child->getPlyToTerminalSolved());
        if (PlyToTerminal > 0) {
            // If `PlyToTerminal` of a child is larger than zero,
            // it means the child is a win state from the perspective of
            // the side to move of the child state. Therefore, if we choose
            // this child, we will lose the game. When losing, one of the
            // best moves is a move that has longest sequence of moves to a
            // terminal.
            if (PlyToTerminal > LossTargetPlyMax) {
                LongestLossEdge = Edge;
                LossTargetPlyMax = PlyToTerminal;
            }
            continue;
        }

        IsAllTargetLoss = false;

        if (PlyToTerminal < 0) {
            const int32_t NegativePlyToTerminal = -PlyToTerminal;

            // If `PlyToTerminal` of a child is less than zero,
            // it means the child is a loss state from the perspective of
            // the side to move of the child state. Therefore, if we choose
            // this child, we will win the game. When winning, one of the
            // best moves is a move that has shortest sequence of moves to a
            // terminal.
            if (NegativePlyToTerminal < WinTargetPlyMin) {
                ShortestWinEdge = Edge;
                WinTargetPlyMin = NegativePlyToTerminal;
            }
            continue;
        }

        // Since we already have at least one winning edge,
        // if the current searching edge is not a winning edge, we don't have to
        // search it so `continue` here.
        if (ShortestWinEdge != nullptr) {
            continue;
        }

        const double UCBValue =
            Stats.scoreFromParent(DrawValue) +
            Const * Edge->getProbability() /
                (double)(1 + Stats.virtualVisits());

        if (UCBValue > UCBMaxValue) {
            UCBMaxValue = UCBValue;
            UCBMaxEdge = Edge;
        }
    }

    if (ShortestWinEdge != nullptr) {
        N->setPlyToTerminalSolved(static_cast<int16_t>(WinTargetPlyMin + 1));
        return ShortestWinEdge;
    }

    if (IsAllTargetLoss) {
        if constexpr (SkipAllocationFailures) {
            if (HasAllocationFailure) {
                // Every remaining move is a proven loss or could not be
                // expanded. One entry for this subtree replaces its children.
                for (uint16_t I = 0; I < NumChildren; ++I) {
                    AllocationFailures.erase(N->getEdge()[I].getTarget());
                }
                AllocationFailures.insert(N);
                return nullptr;
            }
        }
        N->setPlyToTerminalSolved(static_cast<int16_t>(-LossTargetPlyMax - 1));
        return LongestLossEdge;
    }

    if (UCBMaxEdge == nullptr) {
        LastBlockedEdge = BlockedEdge;
        PStat->incrementNumUCBSelectionFailedEdge();
    }
    return UCBMaxEdge;
}

bool SearchWorker::doTask() {
#ifdef SEARCH_WORKER_DELAY_NS
    // Busy-wait rather than sleep: a low-clocked CPU keeps the core occupied
    // while running slowly, whereas sleeping would release the core.
    const auto DelayStart = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - DelayStart <
           std::chrono::nanoseconds(SEARCH_WORKER_DELAY_NS)) {
    }
#endif

    // Go back to the root state.
    while (State->getPly() != RootPly) {
        State->undoMove();
    }

    Node* LeafNode = collectOneLeaf();

    if (LeafNode == nullptr) {
        PStat->incrementNumNullLeaf();
        // See the comment on the constants in the header for why short
        // streaks take a microsecond-scale pause and only long streaks
        // sleep.
        ++ConsecutiveNullLeaves;
        if (ConsecutiveNullLeaves >= NullLeafStreakToPause) {
            if (ConsecutiveNullLeaves >= NullLeafStreakToSleep) {
                std::this_thread::sleep_for(NullLeafSleep);
            } else {
                const auto PauseStart = std::chrono::steady_clock::now();
                while (std::chrono::steady_clock::now() - PauseStart <
                       NullLeafRetryPause) {
                }
            }
        }
        return false;
    }
    ConsecutiveNullLeaves = 0;

    const uint64_t NumVisitsAndVirtualLoss =
        LeafNode->getVisitsAndVirtualLoss();
    const uint64_t NumVisits = NumVisitsAndVirtualLoss & Node::VisitMask;

    // The collected leaf node has been already evaluated.
    // This occurs when another thread has evaluated the leaf node,
    // the solver has solved the leaf node, or the leaf node is
    // game's terminal node (e.g., repetition).
    if (NumVisits > 0) {
        immediateUpdate(LeafNode);
        PStat->incrementNumNonLeaf();
        return false;
    }

    // Check repetition.
    if (LeafNode != RootNode) {
        const auto RS = State->getRepetitionStatus();
        LeafNode->setRepetitionStatus(RS);
        if (RS == core::RepetitionStatus::WinRepetition ||
            RS == core::RepetitionStatus::SuperiorRepetition) {
            immediateUpdateByWin(LeafNode);
            PStat->incrementNumRepetition();
            return false;
        } else if (RS == core::RepetitionStatus::LossRepetition ||
                   RS == core::RepetitionStatus::InferiorRepetition) {
            immediateUpdateByLoss(LeafNode);
            PStat->incrementNumRepetition();
            return false;
        } else if (RS == core::RepetitionStatus::Repetition) {
            immediateUpdateByDraw(LeafNode);
            PStat->incrementNumRepetition();
            return false;
        }
    }

    const int16_t NumMoves = expandLeaf(LeafNode);
    if (NumMoves == 0) {
        PStat->incrementNumCheckmate();

        // A pawn drop that leaves no replies is a foul only if it gave check.
        if (State->isLastMoveDroppingAPawn() && State->isInCheck()) {
            immediateUpdateByWin(LeafNode);
        } else {
            immediateUpdateByLoss(LeafNode);
        }
        return false;
    }

    // This occurs when there is no available memory for edges.
    if (NumMoves == -1) {
        assert(LeafNode->getEdge() == nullptr);
        recordAllocationFailure(LeafNode);
        cancelVirtualLoss(LeafNode);
        PStat->incrementNumFailedToAllocateEdge();
        return false;
    }

    // Check delaration.
    if (State->canDeclare()) {
        immediateUpdateByWin(LeafNode);
        PStat->incrementNumCanDeclare();
        return false;
    }

    // Check the number of plies.
    if (State->getPly() >= Config.MaxPly) {
        immediateUpdateByDraw(LeafNode);
        PStat->incrementNumOverMaxPly();
        return false;
    }

    // Check cache.
    bool CacheFound = false;
    if (ECache != nullptr) {
        CacheFound = ECache->load(*State, &CacheEvalInfo);

        if (CacheFound) {
            if (CacheEvalInfo.NumMoves == NumMoves) {
                LeafNode->setEvaluation(CacheEvalInfo.Policy.data(),
                                        CacheEvalInfo.WinRate,
                                        CacheEvalInfo.DrawRate);
                LeafNode->sort();
                LeafNode->updateAncestors(CacheEvalInfo.WinRate,
                                          CacheEvalInfo.DrawRate);
                PStat->incrementNumCacheHit();
            } else {
                CacheFound = false;
            }
        }
    }

    // Evaluate the leaf node.
    if (!CacheFound) {
        const bool Succeeded = EQueue->add(*State, Config, LeafNode);

        if (Succeeded) {
            if (MyCheckmateSearchEnabled && LeafNode->tryStartMateSearch()) {
                searchForMate(LeafNode);
            }
        } else {
            // Our MCTS implementation marks a node as "in expansion" for speed:
            //     (VisitCount == 0 && VirtualLoss == 1)
            // Because the leaf was already expanded and a virtual loss was
            // propagated from the root to here, we have to roll both back.
            //
            // IMPORTANT: release the edges *before* cancelling the virtual
            // loss. If we cancelled the virtual loss first, the node would
            // momentarily have
            //     VisitCount == 0 && VirtualLoss == 0
            // while its edges were still present. Another thread could then
            // reach this leaf node and re-expand it, causing a data race.
            LeafNode->releaseEdges(EA);
            cancelVirtualLoss(LeafNode);
            PStat->incrementNumFailedToAddEvaluationQueue();
        }
    }

    return false;
}

SearchWorkerMaster::SearchWorkerMaster(
    const Context* C, bool CheckmateSearchEnabled,
    allocator::Allocator* NodeAllocator, allocator::Allocator* EdgeAllocator,
    EvaluationQueue* EQueue, EvalCache* ECache, Statistics* Stat,
    std::function<void()> SearchStopCallback, std::shared_ptr<logger::Logger> L)
    : SearchWorker(CheckmateSearchEnabled, NodeAllocator, EdgeAllocator, EQueue,
                   ECache, Stat)
    , PContext(C)
    , Callback(SearchStopCallback)
    , Logger(std::move(L))
    , ImmediateLogEnabled(true)
    , Exiting(false)
    , CallbackCalled(false)
    , ToCallCallback(false)
    , MadeUpCheckElapsedPrevious(0)
    , BestEdgePrevious(nullptr) {

    StopCallThread = std::thread([this]() {
        while (true) {
            std::unique_lock<std::mutex> Lock(Mutex);

            StopCV.wait(Lock, [&]() { return Exiting || ToCallCallback; });

            if (Exiting) {
                break;
            }

            Callback();
            ToCallCallback = false;
            CallbackDoneCV.notify_all();
        }
    });
}

SearchWorkerMaster::~SearchWorkerMaster() {
    {
        std::lock_guard<std::mutex> Lock(Mutex);
        Exiting = true;
    }

    StopCV.notify_one();
    StopCallThread.join();
}

void SearchWorkerMaster::setLimit(const engine::Limit& L) {
    assert(!isRunning());
    Limit = L;
}

void SearchWorkerMaster::start() {
    // The stop callback reads/resets ToCallCallback under this mutex too.
    std::lock_guard<std::mutex> Lock(Mutex);
    assert(!ToCallCallback);
    SearchStartTime = std::chrono::steady_clock::now();
    MadeUpCheckElapsedPrevious = 0;
    BestEdgePrevious = nullptr;
    VisitsPrevious.clear();
    NumNodesAtStart = RootNode->getVisitsAndVirtualLoss() & Node::VisitMask;
    LogOutputPrevious = 0;
    CallbackCalled.store(false, std::memory_order_release);

    SearchWorker::start();
}

void SearchWorkerMaster::await() {
    SearchWorker::await();
    // The loop can become idle while a stop callback is still pending or
    // executing (e.g. after a direct stop for a book move). Finish it before
    // the manager reopens the queue or starts any workers for the next search.
    std::unique_lock<std::mutex> Lock(Mutex);
    CallbackDoneCV.wait(Lock, [this]() { return !ToCallCallback; });
}

bool SearchWorkerMaster::doTask() {
    // Dump log.
    const auto CurrentTime = std::chrono::steady_clock::now();
    const uint64_t Elapsed = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(CurrentTime -
                                                              SearchStartTime)
            .count());
    if (Elapsed >= PContext->getLogMargin() + LogOutputPrevious) {
        dumpPVLog(Elapsed);
        LogOutputPrevious = Elapsed;
    }

    if (CallbackCalled.load(std::memory_order_acquire)) {
        return false;
    }

    if (checkSearchToStop(Elapsed)) {
        issueStop();
        if (ImmediateLogEnabled || Elapsed > PContext->getLogMargin()) {
            dumpPVLog(Elapsed);
        }
        return false;
    }

    return SearchWorker::doTask();
}

void SearchWorkerMaster::issueStop() {
    std::lock_guard<std::mutex> Lock(Mutex);
    if (!CallbackCalled.load(std::memory_order_relaxed) && isRunning()) {
        ToCallCallback = true;
        CallbackCalled.store(true, std::memory_order_release);
        StopCV.notify_one();
    }
}

void SearchWorkerMaster::enableImmediateLog() {
    ImmediateLogEnabled = true;
}

void SearchWorkerMaster::disableImmediateLog() {
    ImmediateLogEnabled = false;
}

logger::PVLog SearchWorkerMaster::getPVLog() const {
    logger::PVLog Log;

    Node* N = RootNode;

    const auto Stats = N->getSearchStats();
    Log.NumNodes = Stats.Visits;
    Log.CurrentSideToMove = RootSideToMove;
    Log.SolvedGameEndPly = N->getPlyToTerminalSolved();
    if (Log.SolvedGameEndPly > 0) {
        Log.ExpectedScore = 1.0;
        Log.DrawRate = 0.0;
    } else if (Log.SolvedGameEndPly < 0) {
        Log.ExpectedScore = 0.0;
        Log.DrawRate = 0.0;
    } else {
        if (Stats.Visits > 0) {
            Log.ExpectedScore = Stats.ExpectedScoreSum / (double)Stats.Visits;
            Log.DrawRate = std::clamp(Stats.DrawSum / (double)Stats.Visits,
                                      0.0, 1.0);
        } else {
            Log.ExpectedScore = 0.5;
            Log.DrawRate = 0.0;
        }
    }
    Log.DrawValue = (State->getSideToMove() == core::Black)
                        ? Config.BlackDrawValue
                        : Config.WhiteDrawValue;

    while (N != nullptr) {
        // A published child can still be expanding or awaiting evaluation.
        // Its edge array is immutable only after the first completed visit.
        if ((N->getVisitsAndVirtualLoss() & Node::VisitMask) == 0) {
            break;
        }
        Edge* E = N->mostPromisingEdge();

        if (E == nullptr) {
            break;
        }

        Log.PV.push_back(E->getMove());
        N = E->getTarget();
    }

    return Log;
}

void SearchWorkerMaster::dumpPVLog(uint64_t Elapsed) const {
    logger::PVLog Log = getPVLog();

    Log.ElapsedMilliSeconds = (uint32_t)Elapsed;
    if (Elapsed > 0) {
        Log.NodesPerSecond =
            (uint64_t)((double)(Log.NumNodes - NumNodesAtStart) * 1000ULL /
                       (double)Elapsed);
    }

    Logger->printPVLog(Log);
}

bool SearchWorkerMaster::isRootSolved() const {
    return RootNode->getPlyToTerminalSolved() != 0;
}

bool SearchWorkerMaster::checkNodeLimit() const {
    if (Limit.NumNodes == 0) {
        return false;
    }

    const uint64_t Visits =
        RootNode->getVisitsAndVirtualLoss() & Node::VisitMask;
    return Visits >= Limit.NumNodes;
}

bool SearchWorkerMaster::checkMemoryBudget() const {
    const double Factor = PContext->getMemoryLimitFactor();

    if (NA->getTotal() > 0 &&
        (double)NA->getUsed() >= (double)NA->getTotal() * Factor) {
        Logger->printLog("Memory limit (Node).");
        return true;
    }

    if (edgeMemoryExhausted() ||
        (EA->getTotal() > 0 &&
         (double)EA->getUsed() >= (double)EA->getTotal() * Factor)) {
        Logger->printLog("Memory limit (Edge).");
        return true;
    }

    return false;
}

bool SearchWorkerMaster::checkThinkingTimeBudget(uint64_t Elapsed) const {
    if (Elapsed >= PContext->getMaximumThinkingTimeMilliseconds()) {
        return true;
    }

    if (Elapsed < PContext->getMinimumThinkingTimeMilliseconds()) {
        return false;
    }

    if (Limit.isNoLimitAboutTime()) {
        return false;
    }

    const uint64_t Budget = Limit.TimeLimitMilliSeconds +
                            Limit.ByoyomiMilliSeconds +
                            Limit.IncreaseMilliSeconds;

    return Elapsed + PContext->getThinkingTimeMargin() >= Budget;
}

bool SearchWorkerMaster::hasMadeUpMind(uint64_t Elapsed) {
    if (Elapsed < MadeUpCheckElapsedPrevious + 470) {
        return false;
    }

    // The first root evaluation may still be pending even after 470 ms.
    if ((RootNode->getVisitsAndVirtualLoss() & Node::VisitMask) == 0) {
        return false;
    }
    const uint16_t NumChildren = RootNode->getNumChildren();

    uint64_t SumVisits = 0;
    std::vector<double> Visits(NumChildren, 0.0);
    for (uint16_t I = 0; I < NumChildren; ++I) {
        Edge* E = &RootNode->getEdge()[I];
        Node* Child = E->getTarget();

        if (Child != nullptr) {
            const uint64_t V =
                Child->getVisitsAndVirtualLoss() & Node::VisitMask;
            SumVisits += V;
            Visits[I] = (double)V;
        }
    }

    if (SumVisits == 0) {
        return false;
    }

    for (uint16_t I = 0; I < NumChildren; ++I) {
        Visits[I] /= (double)SumVisits;
    }

    const Edge* BestEdge = RootNode->mostPromisingEdge();
    if (BestEdge == BestEdgePrevious &&
        Visits.size() == VisitsPrevious.size()) {
        double KLDivergence = 0.0;
        double KLDivergenceToPredicted = 0.0;

        for (std::size_t I = 0; I < Visits.size(); ++I) {
            if (VisitsPrevious[I] == 0.0) {
                continue;
            } else if (Visits[I] == 0.0) {
                KLDivergence = std::numeric_limits<double>::max();
                break;
            }

            const double Predicted = RootNode->getEdge()[I].getProbability();
            const double KLD =
                VisitsPrevious[I] * std::log(VisitsPrevious[I] / Visits[I]);

            KLDivergence += KLD;

            if (Predicted > 0) {
                const double KLDToP =
                    Predicted * std::log(Predicted / Visits[I]);
                KLDivergenceToPredicted += KLDToP;
            }
        }

        const double KLDThreshold =
            (KLDivergenceToPredicted < 0.4) ? 1e-5 : 1e-6;

        if (KLDivergence < KLDThreshold) {
            return true;
        }
    }

    // Save the variables for the next time.
    MadeUpCheckElapsedPrevious = Elapsed;
    BestEdgePrevious = BestEdge;
    VisitsPrevious = std::move(Visits);
    return false;
}

bool SearchWorkerMaster::checkSearchToStop(uint64_t Elapsed) {
    if (isRootSolved()) {
        return true;
    }

    if (checkNodeLimit()) {
        return true;
    }

    if (checkMemoryBudget()) {
        return true;
    }

    if (checkThinkingTimeBudget(Elapsed)) {
        Logger->printLog("Time limit.");
        return true;
    }

    if (!Limit.isNoLimitAboutTime()) {
        if (hasMadeUpMind(Elapsed)) {
            Logger->printLog("Made up mind.");
            return true;
        }
    }

    return false;
}

} // namespace mcts
} // namespace engine
} // namespace nshogi
