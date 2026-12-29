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
#include "../movelegality.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <span>
#include <thread>
#include <utility>

#include <nshogi/core/movegenerator.h>
#include <nshogi/solver/mate1ply.h>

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

core::Move32 immediateMate(core::State& State,
                           std::span<const core::Move32> Moves) {
    const auto Move = solver::mate1ply::solve(State);
    if (Move.isNone() ||
        std::find(Moves.begin(), Moves.end(), Move) == Moves.end()) {
        return core::Move32::MoveNone();
    }
    State.doMove(Move);
    const bool Mate =
        State.isInCheck() &&
        core::MoveGenerator::generateLegalMoves<true>(State).size() == 0;
    State.undoMove();
    return Mate ? Move : core::Move32::MoveNone();
}

core::RepetitionStatus terminalRepetition(const core::State& State) {
    using Status = core::RepetitionStatus;
    const auto Strict = State.getRepetitionStatus(true);
    if (Strict != Status::WinRepetition && Strict != Status::LossRepetition) {
        return Strict == Status::Repetition ? Strict : Status::NoRepetition;
    }
    // The library's continuous-check shortcut can fire before the fourth
    // occurrence. Verify the repetitions and checks across the whole cycle.
    auto History = State.clone();
    bool AlwaysInCheck[2] = {true, true};
    unsigned Occurrences = 1;
    while (History.getPly(false) != 0) {
        AlwaysInCheck[History.getSideToMove()] &= History.isInCheck();
        History.undoMove();
        if (History.getHash() == State.getHash() &&
            History.getPosition().equals(State.getPosition()) &&
            ++Occurrences == 4) {
            if (AlwaysInCheck[State.getSideToMove()]) {
                return Status::WinRepetition;
            }
            return AlwaysInCheck[~State.getSideToMove()]
                       ? Status::LossRepetition
                       : Status::Repetition;
        }
    }
    return Status::NoRepetition;
}

} // namespace

SearchWorker::SearchWorker(MateSearch* MatePool,
                           allocator::Allocator* NodeAllocator,
                           allocator::Allocator* EdgeAllocator,
                           EvaluationQueue* EQ, EvalCache* EC, Statistics* Stat)
    : worker::Worker(true)
    , Mates(MatePool)
    , NA(NodeAllocator)
    , EA(EdgeAllocator)
    , EQueue(EQ)
    , ECache(EC)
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
}

Node* SearchWorker::collectOneLeaf(Node** BlockedPath) {
    if (PStat->hasAllocationFailure()) {
        return nullptr;
    }
    Node* CurrentNode = RootNode;
    const Edge* RetryEdge = std::exchange(LastBlockedEdge, nullptr);

    while (true) {
        const uint64_t VisitsAndVirtualLossOld =
            CurrentNode->incrementVirtualLoss();
        const uint64_t Visits = VisitsAndVirtualLossOld & Node::VisitMask;

        // The node may already be claimed or have been solved since selection.
        if ((Visits == 0 && VisitsAndVirtualLossOld != 0) ||
            CurrentNode->isSolved()) {
            cancelVirtualLoss(CurrentNode);
            return nullptr;
        }
        if (Visits == 0) {
            return CurrentNode;
        }

        const uint16_t NumChildren = CurrentNode->getNumChildren();

        // A heuristic repetition is evaluated without expanding any moves.
        if (NumChildren == 0) {
            return CurrentNode;
        }

        Edge* E = computeUCBMaxEdge(CurrentNode, NumChildren,
                                    VisitsAndVirtualLossOld, false, RetryEdge);
        // No descent is needed after a proof or while the best edge is pending.
        if (E == nullptr) {
            PStat->incrementNumNullUCBMaxEdge();
            if (BlockedPath && LastBlockedEdge && CurrentNode != RootNode) {
                *BlockedPath = CurrentNode;
            } else {
                cancelVirtualLoss(CurrentNode);
            }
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
                PStat->incrementNumFailedToAllocateNode();
                E->unmarkExpanding();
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
}

Edge* SearchWorker::computeUCBMaxEdge(Node* N, uint16_t NumChildren,
                                      uint64_t PriorCounts,
                                      bool regardNotVisitedWin,
                                      const Edge* RetryEdge) {
    assert(NumChildren > 0);
    if (Mates != nullptr) {
        Mates->submit(N, *State, Config.MaxPly, PriorCounts & Node::VisitMask);
        if (N->isSolved()) {
            return nullptr;
        }
    }

    // The reservation RMW already returned a coherent N excluding ourselves.
    // Only the first-visit shortcut needs to check for intervening claims.
    assert((PriorCounts & Node::VisitMask) > 0);
    if ((PriorCounts & Node::VisitMask) == 1) {
        const uint64_t ArrivalRank = PriorCounts >> Node::VirtualLossShift;
        const auto End = N->getExpandedEnd();
        if (ArrivalRank == 0 && End == 0) {
            return &N->getEdge()[0];
        }
        PriorCounts =
            N->getVisitsAndVirtualLoss() - (1ULL << Node::VirtualLossShift);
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
        (PriorCounts & Node::VisitMask) +
        (PriorCounts >> Node::VirtualLossShift);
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
    bool AllSolved = true;
    int32_t ShortestWin = std::numeric_limits<int32_t>::max();
    int32_t LongestLoss = 0;
    bool HasDraw = false;

    for (uint16_t I = 0; I < NumChildren; ++I) {
        auto* const Edge = &N->getEdge()[I];
        auto* const Child = Edge->getTarget();
        if (Child != nullptr && Child->isSolved()) {
            const int32_t Ply = Child->getPlyToTerminalSolved();
            if (Ply < 0) {
                ShortestWin = std::min(ShortestWin, -Ply);
            } else if (Ply > 0) {
                LongestLoss = std::max(LongestLoss, Ply);
            } else {
                HasDraw = true;
            }
            continue;
        }
        AllSolved = false;
        const auto Stats =
            Child ? Child->getSearchStats() : Node::SearchStats{};
        if (Stats.Visits == 0) {
            // A claim without a published node represents one virtual visit.
            // Once published, the child's own count is authoritative, even
            // when an evaluation was cancelled and it is available again.
            const uint64_t Pending =
                Child ? Stats.VirtualLoss : (Edge->isExpanding() ? 1U : 0U);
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

        const double UCBValue = Stats.scoreFromParent(DrawValue) +
                                Const * Edge->getProbability() /
                                    (double)(1 + Stats.virtualVisits());

        if (UCBValue > UCBMaxValue) {
            UCBMaxValue = UCBValue;
            UCBMaxEdge = Edge;
        }
    }

    if (ShortestWin != std::numeric_limits<int32_t>::max()) {
        N->setPlyToTerminalSolved(static_cast<int16_t>(std::min(
            ShortestWin + 1, (int32_t)std::numeric_limits<int16_t>::max())));
        return nullptr;
    }
    if (AllSolved) {
        if (HasDraw) {
            N->setSolvedDraw();
        } else {
            N->setPlyToTerminalSolved(static_cast<int16_t>(-LongestLoss - 1));
        }
        return nullptr;
    }

    if (UCBMaxEdge == nullptr) {
        LastBlockedEdge = BlockedEdge;
        PStat->incrementNumUCBSelectionFailedEdge();
    }
    return UCBMaxEdge;
}

Node* SearchWorker::collectWithRetries() {
    // A pending evaluation can win PUCT on every retry. Keep the path
    // to its parent reserved for a few alternative descents, so PUCT can
    // redirect work higher in the tree without forcing a low-prior sibling.
    // Release every temporary reservation before enqueueing or stopping.
    Node* Blocked[8];
    std::size_t Count = 0;
    Node* Leaf;
    do {
        while (State->getPly() != RootPly) {
            State->undoMove();
        }
        Node* Path = nullptr;
        Leaf = collectOneLeaf(&Path);
        if (Path == nullptr) {
            break;
        }
        Blocked[Count++] = Path;
    } while (Count < std::size(Blocked));
    while (Count != 0) {
        cancelVirtualLoss(Blocked[--Count]);
    }
    return Leaf;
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

    Node* LeafNode = collectWithRetries();

    if (LeafNode == nullptr) {
        PStat->incrementNumNullLeaf();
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

    if ((LeafNode->getVisitsAndVirtualLoss() & Node::VisitMask) != 0) {
        LeafNode->updateAncestors(LeafNode->getWinRatePredicted(),
                                  LeafNode->getDrawRatePredicted());
        PStat->incrementNumNonLeaf();
        return false;
    }

    LeafNode->setDrawValue(State->getSideToMove() == core::Black
                               ? Config.BlackDrawValue
                               : Config.WhiteDrawValue);

    // Solve ordinary draws on the first repeat. Tree::updateRoot discards
    // repetition leaves so the same position can be searched as the root.
    if (LeafNode != RootNode) {
        const auto RS = State->getRepetitionStatus();
        if (RS != core::RepetitionStatus::NoRepetition) {
            const auto Strict = terminalRepetition(*State);
            const bool Proven = Strict != core::RepetitionStatus::NoRepetition;
            if (Proven || State->getPly() < Config.MaxPly) {
                const auto Status = Proven ? Strict : RS;
                const bool Draw = Status == core::RepetitionStatus::Repetition;
                const bool Win =
                    Status == core::RepetitionStatus::WinRepetition ||
                    Status == core::RepetitionStatus::SuperiorRepetition;
                LeafNode->setRepetitionStatus(Status);
                LeafNode->updateTerminal(Draw ? 0.5f : (float)Win, (float)Draw,
                                         Proven || Draw);
                PStat->incrementNumRepetition();
                return false;
            }
        }
    }

    auto Generated = core::MoveGenerator::generateLegalMoves<true>(*State);
    const auto Moves = excludePawnDropMate(*State, Generated);
    if (Moves.empty()) {
        PStat->incrementNumCheckmate();

        // A pawn drop that leaves no replies is a foul only if it gave check.
        const bool PawnDropMate =
            State->isLastMoveDroppingAPawn() && State->isInCheck();
        LeafNode->updateTerminal(PawnDropMate ? 1.0f : 0.0f, 0.0f, true);
        return false;
    }

    // Check declaration.
    if ((Config.Rule & core::ER_Declare27) != 0 && State->canDeclare()) {
        LeafNode->updateTerminal(1.0f, 0.0f, true);
        PStat->incrementNumCanDeclare();
        return false;
    }

    // Check the number of plies.
    if (State->getPly() >= Config.MaxPly) {
        LeafNode->updateTerminal(0.5f, 1.0f, true);
        PStat->incrementNumOverMaxPly();
        return false;
    }

    const int16_t NumMoves = LeafNode->expand(Moves, EA);
    // This occurs when there is no available memory for edges.
    if (NumMoves == -1) {
        assert(LeafNode->getEdge() == nullptr);
        PStat->incrementNumFailedToAllocateEdge();
        cancelVirtualLoss(LeafNode);
        return false;
    }

    // Check immediate mates while we still own the expansion. This also
    // covers cache hits and leaves that never receive a second visit.
    if (Mates != nullptr && LeafNode != RootNode) {
        const auto Mate = immediateMate(*State, Moves);
        if (!Mate.isNone()) {
            LeafNode->setSolverResult(core::Move16(Mate));
            LeafNode->updateTerminal(1.0f, 0.0f, true);
            PStat->incrementNumCheckmate();
            return false;
        }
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
            if (Mates != nullptr) {
                Mates->submit(LeafNode, *State, Config.MaxPly, 0);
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

SearchWorkerMaster::SearchWorkerMaster(const Context* C, MateSearch* MatePool,
                                       allocator::Allocator* NodeAllocator,
                                       allocator::Allocator* EdgeAllocator,
                                       EvaluationQueue* EQueue,
                                       EvalCache* ECache, Statistics* Stat,
                                       std::function<void()> SearchStopCallback,
                                       std::shared_ptr<logger::Logger> L)
    : SearchWorker(MatePool, NodeAllocator, EdgeAllocator, EQueue, ECache, Stat)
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
    start(RootNode->getVisitsAndVirtualLoss() & Node::VisitMask);
}

void SearchWorkerMaster::start(uint64_t InitialVisits) {
    // The stop callback reads/resets ToCallCallback under this mutex too.
    std::lock_guard<std::mutex> Lock(Mutex);
    assert(!ToCallCallback);
    SearchStartTime = std::chrono::steady_clock::now();
    MadeUpCheckElapsedPrevious = 0;
    BestEdgePrevious = nullptr;
    VisitsPrevious.clear();
    NumNodesAtStart = InitialVisits;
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
    Log.NumNodes = Stats.Visits - NumNodesAtStart;
    Log.CurrentSideToMove = RootSideToMove;
    Log.SolvedGameEndPly = N->getPlyToTerminalSolved();
    if (Log.SolvedGameEndPly > 0) {
        Log.ExpectedScore = 1.0;
        Log.DrawRate = 0.0;
    } else if (Log.SolvedGameEndPly < 0) {
        Log.ExpectedScore = 0.0;
        Log.DrawRate = 0.0;
    } else if (N->isSolvedDraw()) {
        Log.ExpectedScore = 0.5;
        Log.DrawRate = 1.0;
    } else {
        if (Stats.Visits > 0) {
            Log.ExpectedScore = Stats.ExpectedScoreSum / (double)Stats.Visits;
            Log.DrawRate =
                std::clamp(Stats.DrawSum / (double)Stats.Visits, 0.0, 1.0);
        } else {
            Log.ExpectedScore = 0.5;
            Log.DrawRate = 0.0;
        }
    }
    Log.DrawValue = (RootSideToMove == core::Black) ? Config.BlackDrawValue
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
            (uint64_t)((double)Log.NumNodes * 1000ULL / (double)Elapsed);
    }

    Logger->printPVLog(Log);
}

bool SearchWorkerMaster::isRootSolved() const {
    return RootNode->isSolved();
}

bool SearchWorkerMaster::checkNodeLimit() const {
    const uint64_t MaxNodes = PContext->getMaxNodes();
    if (Limit.NumNodes == 0 && MaxNodes == 0) {
        return false;
    }

    const uint64_t Visits =
        RootNode->getVisitsAndVirtualLoss() & Node::VisitMask;
    // Limit.NumNodes targets the total root visits. MaxNodes gives each
    // search its own budget, even after pondering or promoting a child.
    return (Limit.NumNodes > 0 && Visits >= Limit.NumNodes) ||
           (MaxNodes > 0 && Visits - NumNodesAtStart >= MaxNodes);
}

bool SearchWorkerMaster::checkMemoryBudget() const {
    if (PStat->hasAllocationFailure()) {
        Logger->printLog("Search tree allocation failed.");
        return true;
    }
    const double Factor = PContext->getMemoryLimitFactor();

    if (NA->getTotal() > 0 &&
        (double)NA->getUsed() >= (double)NA->getTotal() * Factor) {
        Logger->printLog("Memory limit (Node).");
        return true;
    }

    if (EA->getTotal() > 0 &&
        (double)EA->getUsed() >= (double)EA->getTotal() * Factor) {
        Logger->printLog("Memory limit (Edge).");
        return true;
    }

    return false;
}

bool SearchWorkerMaster::checkThinkingTimeBudget(uint64_t Elapsed) const {
    const uint32_t Maximum = PContext->getMaximumThinkingTimeMilliseconds();
    if (Maximum > 0 && Elapsed >= Maximum) {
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
