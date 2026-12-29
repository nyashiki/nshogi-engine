//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "../allocator/default.h"
#include "../allocator/slab.h"
#include "../contextmanager.h"
#include "../mcts/searchworker.h"
#include "../mcts/tree.h"

#include <gtest/gtest.h>
#include <nshogi/core/movegenerator.h>
#include <nshogi/core/statebuilder.h>
#include <nshogi/io/sfen.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <future>
#include <initializer_list>
#include <limits>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace nshogi;
using namespace nshogi::engine;

class FailOnceAllocator : public allocator::DefaultAllocator {
 public:
    std::function<void()> BeforeFailure;

    void* malloc(std::size_t Size) override {
        if (BeforeFailure) {
            // The callback can perform another descent before this one fails.
            auto Callback = std::exchange(BeforeFailure, {});
            Callback();
            return nullptr;
        }
        return DefaultAllocator::malloc(Size);
    }
};

class SelectionProbe : public mcts::SearchWorker {
 public:
    using SearchWorker::SearchWorker;
    SelectionProbe(allocator::Allocator* Allocator, mcts::Statistics* Stat,
                   mcts::MateSearch* Mates = nullptr,
                   mcts::EvaluationQueue* Queue = nullptr)
        : SearchWorker(Mates, Allocator, Allocator, Queue, nullptr, Stat) {
    }

    using SearchWorker::collectOneLeaf;
    using SearchWorker::collectWithRetries;
    using SearchWorker::computeUCBMaxEdge;
    using SearchWorker::doTask;

    const core::State& state() const {
        return *State;
    }

    mcts::Edge* select(mcts::Node* N, bool RegardUnvisitedWin = false) {
        const uint64_t Previous = N->incrementVirtualLoss();
        auto* E = computeUCBMaxEdge(N, N->getNumChildren(), Previous,
                                    RegardUnvisitedWin);
        N->decrementVirtualLoss();
        return E;
    }
};

class UCBSelection : public testing::Test {
 protected:
    FailOnceAllocator Allocator;
    mcts::GarbageCollector GC{1, &Allocator, &Allocator};
    mcts::Tree Tree{&GC, &Allocator, nullptr};
    mcts::Statistics Stat;
    SelectionProbe Worker{&Allocator, &Stat};
    core::State Initial = core::StateBuilder::getInitialState();
    core::StateConfig Config;

    mcts::Node* makeRoot() {
        Config.BlackDrawValue = Config.WhiteDrawValue = 0.5f;
        auto* Root = Tree.updateRoot(Initial, false);
        Root->expand(core::MoveGenerator::generateLegalMoves(Initial),
                     &Allocator);
        for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
            Root->getEdge()[I].setProbability(I == 0 ? 0.4f
                                                     : (I < 3 ? 0.3f : 0.0f));
        }
        Root->setEvaluation(nullptr, 0.5f, 0.0f);
        Root->updateAncestors<false>(0.5f, 0.0f);
        Worker.updateRoot(Initial, Config, Root);
        return Root;
    }

    void finishLeaf(mcts::Node* Leaf, const core::State& State) {
        ASSERT_GT(Leaf->expand(core::MoveGenerator::generateLegalMoves(State),
                               &Allocator),
                  0);
        std::vector<float> Policy(Leaf->getNumChildren(),
                                  1.0f / Leaf->getNumChildren());
        Leaf->setEvaluation(Policy.data(), 0.1f, 0.0f);
        Leaf->sort();
        Leaf->updateAncestors(0.1f, 0.0f);
    }
};

class PausedUCBSelection : public UCBSelection,
                           public testing::WithParamInterface<bool> {};

TEST_F(UCBSelection, SideWithoutMovesWinsOnlyAfterCheckingPawnDrop) {
    const std::pair<const char*, bool> Cases[] = {
        // A quiet pawn drop leaves the defender with no moves.
        {"8k/6K2/9/9/9/9/9/9/9 b P 319 moves P*1c", false},
        // The same terminal position loaded without history.
        {"8k/6K2/8P/9/9/9/9/9/9 w - 320", false},
        // The checking pawn was dropped while blocking a rook check.
        {"4kr3/1sK2rg2/3S2B2/4+b4/9/9/9/9/9 b P3g2s4n4l17p 2 moves P*5b", true},
        // An on-board pawn can legally give mate.
        {"9/7B1/9/6K1k/9/7GP/9/9/9 b - 1 moves 1f1e", false},
    };
    for (const auto& [Sfen, SideToMoveWins] : Cases) {
        SCOPED_TRACE(Sfen);
        auto State = io::sfen::StateBuilder::newState(Sfen);
        ASSERT_EQ(core::MoveGenerator::generateLegalMoves<false>(State).size(),
                  0u);
        auto* Root = Tree.updateRoot(State, false);
        Config.MaxPly = State.getPly();
        Worker.updateRoot(State, Config, Root);
        Worker.doTask();
        EXPECT_EQ(Root->getPlyToTerminalSolved(), SideToMoveWins ? 1 : -1);
        EXPECT_FLOAT_EQ(Root->getWinRatePredicted(),
                        SideToMoveWins ? 1.0f : 0.0f);
        EXPECT_FLOAT_EQ(Root->getDrawRatePredicted(), 0.0f);
    }
}

TEST_F(UCBSelection, ProvenDrawsLeaveTheBudgetForTheOnlyWinningMove) {
    auto State = io::sfen::StateBuilder::newState(
        "1k1BnR2l/l1ps2+P2/p1gP1p3/1pn2g2p/P1K3GS1/3g4P/4+n1s2/4+p4/"
        "L4P2L w RBSN6Pp 316 moves 3g2f 2e3d 2f3g 3d2e");
    const core::Move16 Mate(
        io::sfen::sfenToMove32(State.getPosition(), "5a6c"));
    auto* Root = Tree.updateRoot(State, false);
    Config.MaxPly = State.getPly() + 1;
    Worker.updateRoot(State, Config, Root);
    Root->expand(core::MoveGenerator::generateLegalMoves<false>(State),
                 &Allocator);
    for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
        auto& E = Root->getEdge()[I];
        E.setProbability(E.getMove() == Mate ? 0.0001f : 0.015f);
    }
    Root->sort();
    Root->updateAncestors<false>(0.5f, 0.0f);
    for (int I = 1; I < 800 && !Root->isSolved(); ++I) {
        Worker.doTask();
    }
    EXPECT_GT(Root->getPlyToTerminalSolved(), 0);
    EXPECT_EQ(Root->mostPromisingEdge()->getMove(), Mate);
    for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
        auto& E = Root->getEdge()[I];
        const auto* Child = E.getTarget();
        ASSERT_NE(Child, nullptr);
        EXPECT_EQ(Child->getVisitsAndVirtualLoss(), 1U);
        EXPECT_EQ(Child->isSolvedDraw(), E.getMove() != Mate);
    }
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 1U + Root->getNumChildren());
}

TEST_F(UCBSelection, AllDrawsAreSolvedWithoutSpendingTheRemainingBudget) {
    auto* Root = makeRoot();
    Config.MaxPly = Initial.getPly() + 1;
    Worker.updateRoot(Initial, Config, Root);
    for (int I = 1; I < 800 && !Root->isSolved(); ++I) {
        Worker.doTask();
    }
    ASSERT_TRUE(Root->isSolvedDraw());
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 1U + Root->getNumChildren());
    EXPECT_EQ(Root->getDrawRateAccumulated(), Root->getNumChildren());
    EXPECT_TRUE(Root->mostPromisingEdge()->getTarget()->isSolvedDraw());
}

TEST_F(UCBSelection, PendingOrPredictedDrawIsStillSearchable) {
    auto State = io::sfen::StateBuilder::newState(
        "8k/9/9/8R/9/9/9/9/K8 w R2B4G4S4N4L18P 1");
    auto* Root = Tree.updateRoot(State, false);
    Worker.updateRoot(State, Config, Root);
    ASSERT_EQ(
        Root->expand(core::MoveGenerator::generateLegalMoves<false>(State),
                     &Allocator),
        2);
    const float Policy[] = {0.9f, 0.1f};
    Root->setEvaluation(Policy, 0.5f, 0.0f);
    Root->updateAncestors<false>(0.5f, 0.0f);
    auto* Draw = Worker.collectOneLeaf();
    ASSERT_NE(Draw, nullptr);
    Draw->updateTerminal(0.5f, 1.0f, true);
    Worker.updateRoot(State, Config, Root);
    auto* Pending = Worker.collectOneLeaf();
    ASSERT_EQ(Pending, Root->getEdge()[1].getTarget());
    ASSERT_NE(Pending, nullptr);
    Worker.updateRoot(State, Config, Root);
    EXPECT_EQ(Worker.select(Root), nullptr);
    EXPECT_FALSE(Root->isSolved());
    Pending->updateAncestors(0.5f, 1.0f);
    EXPECT_EQ(Worker.select(Root), &Root->getEdge()[1]);
    EXPECT_EQ(Draw->getVisitsAndVirtualLoss(), 1U);
}

TEST_F(UCBSelection, FirstRepeatSolvesDrawButChecksNeedFourOccurrences) {
    const std::string Cycle = " 5i6h 5a6b 6h5i 6b5a";
    const std::string Checks =
        "l1R3Rnk/4K1spl/2ngsg1P1/pp4P1p/3PB4/"
        "P4p2P/2N1P1s2/2+b2S3/L4+p2L w 2G2Pn4p 96 moves "
        "4c4b 5b6a 6c6b 6a5a 6b5b 5a6a 5b6b 6a5a 6b5b 5a6a 5b6b";
    for (const auto& [Sfen, Draw, Win] :
         std::vector<std::tuple<std::string, bool, bool>>{
             {"startpos moves" + Cycle, true, false},
             {"startpos moves" + Cycle + Cycle, true, false},
             {"startpos moves" + Cycle + Cycle + Cycle, true, false},
             {Checks, false, false},
             {Checks + " 6a5a 6b5b 5a6a 5b6b", false, true}}) {
        SCOPED_TRACE(Sfen);
        auto State = io::sfen::StateBuilder::newState(Sfen);
        const core::Move16 Last(State.getLastMove());
        State.undoMove();
        auto* Root = Tree.updateRoot(State, false);
        Worker.updateRoot(State, Config, Root);
        Root->expand(core::MoveGenerator::generateLegalMoves(State),
                     &Allocator);
        for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
            auto& E = Root->getEdge()[I];
            E.setProbability(E.getMove() == Last ? 1.0f : 0.0f);
        }
        Root->sort();
        Root->updateAncestors<false>(0.5f, 0.0f);
        Worker.doTask();
        const auto* Leaf = Root->getEdge()[0].getTarget();
        ASSERT_NE(Leaf, nullptr);
        EXPECT_EQ(Leaf->isSolvedDraw(), Draw);
        EXPECT_EQ(Leaf->getPlyToTerminalSolved(), Win ? 1 : 0);
        if (Draw) {
            // The draw remains playable but gets no more search visits.
            EXPECT_EQ(Leaf->getVisitsAndVirtualLoss(), 1U);
            EXPECT_EQ(Root->mostPromisingEdge(), &Root->getEdge()[0]);
            Worker.updateRoot(State, Config, Root);
            auto* Next = Worker.select(Root);
            ASSERT_NE(Next, nullptr);
            EXPECT_NE(Next, &Root->getEdge()[0]);
        } else if (!Win) {
            Worker.doTask();
            EXPECT_EQ(Leaf->getVisitsAndVirtualLoss(), 2U);
            EXPECT_DOUBLE_EQ(Leaf->getDrawRateAccumulated(),
                             2.0 * Leaf->getDrawRatePredicted());
        }
        const double Before = Root->getDrawRateAccumulated();
        mcts::Node Other(Root);
        Other.updateAncestors<false>(1.0f, 0.0f);
        EXPECT_DOUBLE_EQ(Root->getDrawRateAccumulated() - Before,
                         Draw ? 1.0 : 0.0);
    }
}

TEST_F(UCBSelection, DescentAcquiresConcurrentRootEvaluation) {
    auto* Root = Tree.updateRoot(Initial, false);
    Root->incrementVirtualLoss();
    Worker.updateRoot(Initial, Config, Root);
    const auto Moves = core::MoveGenerator::generateLegalMoves(Initial);
    const std::vector<float> Policy(Moves.size(), 1.0f / (float)Moves.size());
    std::atomic<bool> Start{false};
    mcts::Node* Leaf = nullptr;
    std::thread Writer([&]() {
        while (!Start.load(std::memory_order_relaxed)) {
            std::this_thread::yield();
        }
        Root->expand(Moves, &Allocator);
        Root->setEvaluation(Policy.data(), 0.5f, 0.0f);
        Root->sort();
        Root->updateAncestors(0.5f, 0.0f);
    });
    std::thread Reader([&]() {
        // No test mutex/acquire may hide collectOneLeaf's publication read.
        Start.store(true, std::memory_order_relaxed);
        while ((Leaf = Worker.collectOneLeaf()) == nullptr) {
            std::this_thread::yield();
        }
    });
    Writer.join();
    Reader.join();
    ASSERT_NE(Leaf, nullptr);
    EXPECT_NE(Leaf, Root);
    EXPECT_EQ(Leaf->getParent(), Root);
    EXPECT_EQ(Leaf, Root->getEdge()[0].getTarget());
    Leaf->decrementVirtualLoss();
    Root->decrementVirtualLoss();
}

class PVRecordingLogger : public logger::Logger {
 public:
    mutable std::vector<logger::PVLog> Logs;

    void printPVLog(const logger::PVLog& Log) const override {
        Logs.push_back(Log);
    }
    void printBestMove(core::Move32) const override {
    }
    void printLog(const char*) const override {
    }
    void printStatistics(const mcts::Statistics&) const override {
    }
    void setIsInverse(bool) override {
    }
};

TEST_F(UCBSelection, MasterStopsAtTheFirstActiveNodeLimit) {
    auto* Root = makeRoot();
    // Each descent finishes in one ply without an evaluation worker.
    Config.MaxPly = Initial.getPly() + 1;
    ContextManager Context;
    auto Logger = std::make_shared<PVRecordingLogger>();
    mcts::SearchWorkerMaster Master(
        Context.getContext(), nullptr, &Allocator, &Allocator, nullptr, nullptr,
        &Stat, [&]() { Master.stop(); }, Logger);
    auto Search = [&](uint64_t NumNodes) {
        Limit Lim;
        Lim.NumNodes = NumNodes;
        Master.updateRoot(Initial, Config, Root);
        Master.setLimit(Lim);
        Master.start();
        Master.await();
        return Root->getVisitsAndVirtualLoss();
    };

    EXPECT_EQ(Context.getContext()->getMaximumThinkingTimeMilliseconds(), 0U);
    EXPECT_EQ(Context.getContext()->getMaxNodes(), 0U);
    EXPECT_EQ(Search(2), 2U);
    Context.setMaxNodes(4);
    EXPECT_EQ(Search(3), 3U);
    EXPECT_EQ(Search(10), 7U);
    EXPECT_EQ(Search(0), 11U);
    ASSERT_FALSE(Logger->Logs.empty());
    EXPECT_EQ(Logger->Logs.back().NumNodes, 4U);
}

TEST_F(UCBSelection, ReusedRootCanReplaceThePreviousMoveWithMate) {
    auto State = io::sfen::StateBuilder::newState(
        "9/7B1/9/6K1k/9/7GP/9/9/9 b - 1");
    const auto Quiet = io::sfen::sfenToMove32(State.getPosition(), "3d4d");
    const auto Mate = io::sfen::sfenToMove32(State.getPosition(), "1f1e");
    auto* Root = Tree.updateRoot(State, false);
    Config.MaxPly = State.getPly() + 1;
    const std::array Moves{Quiet, Mate};
    ASSERT_EQ(Root->expand(Moves, &Allocator), 2);
    const float Policy[] = {0.6f, 0.4f};
    Root->setEvaluation(Policy, 0.5f, 0.0f);
    Root->updateAncestors<false>(0.5f, 0.0f);
    Worker.updateRoot(State, Config, Root);
    Worker.doTask();
    ASSERT_EQ(Root->mostPromisingEdge()->getMove(), core::Move16(Quiet));

    ContextManager Context;
    Context.setMaxNodes(1);
    mcts::SearchWorkerMaster Master(
        Context.getContext(), nullptr, &Allocator, &Allocator, nullptr, nullptr,
        &Stat, [&]() { Master.stop(); }, std::make_shared<PVRecordingLogger>());
    Master.updateRoot(State, Config, Tree.updateRoot(State));
    Master.setLimit(NoLimit);
    Master.start();
    Master.await();
    EXPECT_EQ(Root->mostPromisingEdge()->getMove(), core::Move16(Mate));
}

struct StopGate {
    std::mutex Mutex;
    std::condition_variable CV;
    bool Entered = false;
    bool Released = false;

    void block() {
        std::unique_lock<std::mutex> Lock(Mutex);
        Entered = true;
        CV.notify_all();
        EXPECT_TRUE(CV.wait_for(Lock, std::chrono::seconds(5),
                                [&]() { return Released; }));
    }

    bool awaitEntry() {
        std::unique_lock<std::mutex> Lock(Mutex);
        return CV.wait_for(Lock, std::chrono::seconds(5),
                           [&]() { return Entered; });
    }

    void release() {
        std::lock_guard<std::mutex> Lock(Mutex);
        Released = true;
        CV.notify_all();
    }
};

class PausingFinalPVLogger : public PVRecordingLogger {
 public:
    mutable StopGate Gate;
    mutable bool First = true;

    void printPVLog(const logger::PVLog& Log) const override {
        if (First) {
            First = false;
            Gate.block();
        }
        PVRecordingLogger::printPVLog(Log);
    }
};

TEST_F(UCBSelection, StopIsIssuedOnlyOncePerSearch) {
    auto* Root = makeRoot();
    ContextManager Context;
    Context.setThinkingTimeMargin(1);
    auto Logger = std::make_shared<PausingFinalPVLogger>();
    std::atomic<int> Calls{0};
    std::promise<void> FirstCallback, SecondCallback;
    auto FirstDone = FirstCallback.get_future();
    auto SecondDone = SecondCallback.get_future();
    mcts::SearchWorkerMaster* MasterPtr = nullptr;
    mcts::SearchWorkerMaster Master(
        Context.getContext(), nullptr, &Allocator, &Allocator, nullptr, nullptr,
        &Stat,
        [&]() {
            MasterPtr->stop();
            const int Count = ++Calls;
            if (Count == 1)
                FirstCallback.set_value();
            if (Count == 2)
                SecondCallback.set_value();
        },
        Logger);
    MasterPtr = &Master;
    Master.updateRoot(Initial, Config, Root);
    Master.setLimit(Limit{.ByoyomiMilliSeconds = 1});
    Master.start();
    ASSERT_TRUE(Logger->Gate.awaitEntry());
    ASSERT_EQ(FirstDone.wait_for(std::chrono::seconds(1)),
              std::future_status::ready);

    // Automatic stop has already run, but the master is still printing its
    // last PV. External stops must not enqueue another callback for this run.
    ASSERT_TRUE(Master.isRunning());
    for (int I = 0; I < 16; ++I) {
        Master.issueStop();
    }
    EXPECT_EQ(SecondDone.wait_for(std::chrono::milliseconds(100)),
              std::future_status::timeout);
    Logger->Gate.release();
    Master.await();
    EXPECT_EQ(Calls.load(), 1);

    // A new search must still accept its own stop notification.
    Master.start();
    Master.await();
    EXPECT_EQ(Calls.load(), 2);
}

TEST_F(UCBSelection, AwaitIncludesStopCallbackAfterLoopBecomesIdle) {
    auto* Root = makeRoot();
    ContextManager Context;
    Context.setThinkingTimeMargin(1);
    auto Logger = std::make_shared<PVRecordingLogger>();
    StopGate CallbackGate;
    std::atomic<bool> CallbackFinished{false};
    mcts::SearchWorkerMaster* MasterPtr = nullptr;
    mcts::SearchWorkerMaster Master(
        Context.getContext(), nullptr, &Allocator, &Allocator, nullptr, nullptr,
        &Stat,
        [&]() {
            MasterPtr->stop();
            CallbackGate.block();
            CallbackFinished.store(true);
        },
        Logger);
    MasterPtr = &Master;
    Master.updateRoot(Initial, Config, Root);
    Master.setLimit(Limit{.ByoyomiMilliSeconds = 1});
    Master.start();
    ASSERT_TRUE(CallbackGate.awaitEntry());
    // Deliberately await only the loop to establish that Idle alone is not
    // sufficient. The normal virtual await must still wait for the callback.
    Master.SearchWorker::await();
    worker::Worker& Base = Master;
    auto Done = std::async(std::launch::async, [&]() { Base.await(); });
    EXPECT_EQ(Done.wait_for(std::chrono::milliseconds(100)),
              std::future_status::timeout);
    EXPECT_FALSE(CallbackFinished.load());
    CallbackGate.release();
    Done.get();
    EXPECT_TRUE(CallbackFinished.load());
}

class PVPublication : public UCBSelection,
                      public testing::WithParamInterface<int> {};

TEST_P(PVPublication, ReadsOnlyEvaluatedNodes) {
    // 0: pending root; 1: evaluated root and pending child; 2: both evaluated.
    const int EvaluatedDepth = GetParam();
    auto* Root = Tree.updateRoot(Initial, false);
    Root->incrementVirtualLoss();
    const auto Moves = core::MoveGenerator::generateLegalMoves(Initial);
    std::vector<float> Policy(Moves.size(), 1.0f / (float)Moves.size());
    Root->expand(Moves, &Allocator);
    Root->setEvaluation(Policy.data(), 0.5f, 0.0f);
    mcts::Node* Pending = Root;
    if (EvaluatedDepth > 0) {
        Root->updateAncestors(0.5f, 0.0f);
        auto NextState = Initial.clone();
        NextState.doMove(Moves[0]);
        mcts::Pointer<mcts::Node> Child;
        Child.malloc(&Allocator, Root);
        Pending = Child.get();
        Root->incrementVirtualLoss();
        Pending->incrementVirtualLoss();
        Root->publishChild(&Root->getEdge()[0], std::move(Child));
        const auto ChildMoves =
            core::MoveGenerator::generateLegalMoves(NextState);
        Policy.assign(ChildMoves.size(), 1.0f / (float)ChildMoves.size());
        Pending->expand(ChildMoves, &Allocator);
        Pending->setEvaluation(Policy.data(), 0.5f, 0.0f);
        if (EvaluatedDepth == 2) {
            Pending->updateAncestors(0.5f, 0.0f);
        }
    }

    ContextManager Context;
    // Stop before a descent, but exercise the real master's final PV log.
    Context.setThinkingTimeMargin(1);
    auto Logger = std::make_shared<PVRecordingLogger>();
    mcts::SearchWorkerMaster* MasterPtr = nullptr;
    {
        mcts::SearchWorkerMaster Master(
            Context.getContext(), nullptr, &Allocator, &Allocator, nullptr,
            nullptr, &Stat, [&]() { MasterPtr->stop(); }, Logger);
        MasterPtr = &Master;
        Master.updateRoot(Initial, Config, Root);
        Master.setLimit(Limit{.ByoyomiMilliSeconds = 1});
        Master.start();
        Master.await();
    }
    ASSERT_FALSE(Logger->Logs.empty());
    for (const auto& Log : Logger->Logs) {
        EXPECT_EQ(Log.PV.size(), (std::size_t)EvaluatedDepth);
    }
    if (EvaluatedDepth < 2) {
        Pending->decrementVirtualLoss();
        if (Pending != Root) {
            Root->decrementVirtualLoss();
        }
    }
}

INSTANTIATE_TEST_SUITE_P(PendingEvaluation, PVPublication,
                         testing::Values(0, 1, 2));

TEST_F(UCBSelection, SlowRootEvaluationRemainsPrivateToItsOwner) {
    auto* Root = Tree.updateRoot(Initial, false);
    Root->incrementVirtualLoss();
    const auto Moves = core::MoveGenerator::generateLegalMoves(Initial);
    const std::vector<float> Policy(Moves.size(), 1.0f / (float)Moves.size());
    ContextManager Context;
    Context.setMinimumThinkinTimeMilliSeconds(0);
    Context.setMaximumThinkinTimeMilliSeconds(1000);
    auto Logger = std::make_shared<PVRecordingLogger>();
    mcts::SearchWorkerMaster* MasterPtr = nullptr;
    {
        mcts::SearchWorkerMaster Master(
            Context.getContext(), nullptr, &Allocator, &Allocator, nullptr,
            nullptr, &Stat, [&]() { MasterPtr->stop(); }, Logger);
        MasterPtr = &Master;
        Master.updateRoot(Initial, Config, Root);
        Limit Lim;
        Lim.ByoyomiMilliSeconds = 2000;
        Master.setLimit(Lim);
        Master.start();
        std::thread Writer([&]() {
            // Cross hasMadeUpMind's 470 ms threshold before expansion. Keep
            // the first evaluation pending throughout this timed search.
            std::this_thread::sleep_for(std::chrono::milliseconds(550));
            Root->expand(Moves, &Allocator);
            Root->setEvaluation(Policy.data(), 0.5f, 0.0f);
            Root->sort();
        });
        Master.await();
        Writer.join();
    }
    ASSERT_FALSE(Logger->Logs.empty());
    for (const auto& Log : Logger->Logs) {
        EXPECT_TRUE(Log.PV.empty());
        EXPECT_EQ(Log.NumNodes, 0U);
    }
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(),
              1ULL << mcts::Node::VirtualLossShift);
    Root->decrementVirtualLoss();
}

TEST_P(PausedUCBSelection, LaterEvaluatedChildIsConsidered) {
    auto* Root = makeRoot();
    const uint64_t BeforeA = Root->incrementVirtualLoss();
    auto* EdgeA =
        Worker.computeUCBMaxEdge(Root, Root->getNumChildren(), BeforeA, false);
    ASSERT_EQ(EdgeA, &Root->getEdge()[0]);
    // Pause descent A on either side of markExpanding(). Descent B can
    // complete in both schedules while A's virtual loss remains in place.
    if (GetParam()) {
        EXPECT_TRUE(Root->tryStartExpansion(EdgeA));
    }

    SelectionProbe B(&Allocator, &Stat);
    B.updateRoot(Initial, Config, Root);
    auto* LeafB = B.collectOneLeaf();
    ASSERT_NE(LeafB, nullptr);
    ASSERT_EQ(LeafB, Root->getEdge()[1].getTarget());
    finishLeaf(LeafB, B.state());
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(),
              2ULL | (1ULL << mcts::Node::VirtualLossShift));
    EXPECT_EQ(Worker.select(Root), &Root->getEdge()[1]);

    Root->decrementVirtualLoss();
    if (GetParam()) {
        EdgeA->unmarkExpanding();
    }
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 2U);
}

INSTANTIATE_TEST_SUITE_P(ExpansionBoundary, PausedUCBSelection, testing::Bool(),
                         [](const testing::TestParamInfo<bool>& Info) {
                             return Info.param ? "AfterClaim" : "BeforeClaim";
                         });

TEST_F(UCBSelection, AllocationFailureDoesNotHideLaterEvaluatedChild) {
    auto* Root = makeRoot();
    SelectionProbe B(&Allocator, &Stat);
    B.updateRoot(Initial, Config, Root);

    // A has marked edge 0 when its allocator runs this callback. Let B
    // publish and back up edge 1, then take the real allocation-failure path.
    Allocator.BeforeFailure = [&] {
        EXPECT_TRUE(Root->getEdge()[0].isExpanding());
        auto* LeafB = B.collectOneLeaf();
        ASSERT_NE(LeafB, nullptr);
        ASSERT_EQ(LeafB, Root->getEdge()[1].getTarget());
        finishLeaf(LeafB, B.state());
    };
    EXPECT_EQ(Worker.collectOneLeaf(), nullptr);
    EXPECT_EQ(Stat.numFailedToAllocateNode(), 1U);
    EXPECT_TRUE(Stat.hasAllocationFailure());
    EXPECT_EQ(B.collectOneLeaf(), nullptr);
    EXPECT_EQ(Root->getEdge()[0].getTarget(), nullptr);
    EXPECT_FALSE(Root->getEdge()[0].isExpanding());
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 2U);
    EXPECT_EQ(Root->getExpandedEnd(), 2);

    EXPECT_EQ(Root->mostPromisingEdge(), &Root->getEdge()[1]);
    Stat.reset();
    Worker.updateRoot(Initial, Config, Root);
    EXPECT_EQ(Worker.select(Root), &Root->getEdge()[1]);
}

TEST_F(UCBSelection, ProvenWinAfterAnUnvisitedMoveIsConsidered) {
    auto* Root = makeRoot();
    mcts::Pointer<mcts::Node> Child;
    auto* N = Child.malloc(&Allocator, Root);
    N->setPlyToTerminalSolved(-3);
    Root->publishChild(&Root->getEdge()[2], std::move(Child));
    N->updateAncestors<false>(0.0f, 0.0f);
    EXPECT_EQ(Worker.select(Root), nullptr);
    EXPECT_EQ(Root->getPlyToTerminalSolved(), 4);
    EXPECT_EQ(Root->mostPromisingEdge(), &Root->getEdge()[2]);
}

TEST_F(UCBSelection, PendingChildAfterAnUnvisitedMoveIsSkipped) {
    auto* Root = makeRoot();
    mcts::Pointer<mcts::Node> Child;
    auto* N = Child.malloc(&Allocator, Root);
    Root->publishChild(&Root->getEdge()[1], std::move(Child));
    N->updateAncestors<false>(0.1f, 0.0f);

    mcts::Pointer<mcts::Node> Pending;
    auto* P = Pending.malloc(&Allocator, Root);
    P->incrementVirtualLoss();
    Root->incrementVirtualLoss();
    Root->publishChild(&Root->getEdge()[2], std::move(Pending));
    EXPECT_EQ(Worker.select(Root), &Root->getEdge()[1]);
    P->decrementVirtualLoss();
    Root->decrementVirtualLoss();
}

TEST_F(UCBSelection, EveryExpansionPatternMatchesFullScan) {
    constexpr uint16_t Count = 8;
    // Exhaust all nonempty subsets, including holes before and between
    // evaluated children. Compare against PUCT over every move, with no
    // early-exit assumption and with virtual losses on evaluated children.
    for (uint16_t Mask = 1; Mask < (1U << Count); ++Mask) {
        SCOPED_TRACE(Mask);
        auto* Root = makeRoot();
        std::array<uint16_t, Count> Visits{};
        std::array<uint16_t, Count> VirtualLosses{};
        std::array<double, Count> ParentScores{};
        uint64_t TotalVisits = 1;
        uint64_t TotalVirtualLosses = 0;
        for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
            Root->getEdge()[I].setProbability(
                I < Count ? static_cast<float>(Count - I) / 36.0f : 0.0f);
        }
        // Publish in reverse order to exercise decreasing indices too.
        for (int I = Count - 1; I >= 0; --I) {
            const auto Index = static_cast<uint16_t>(I);
            if ((Mask & (1U << Index)) == 0) {
                continue;
            }
            Visits[Index] = static_cast<uint16_t>(1 + Index % 5);
            VirtualLosses[Index] = static_cast<uint16_t>(Index % 3);
            // A strong, low-prior child makes premature scan termination
            // observably wrong (e.g. Mask == 128), even with score tolerance.
            const float OwnWin =
                Index == Count - 1
                    ? 0.0f
                    : static_cast<float>((Index * 7) % 11) / 10.0f;
            ParentScores[Index] = 1.0 - static_cast<double>(OwnWin);
            mcts::Pointer<mcts::Node> Child;
            auto* N = Child.malloc(&Allocator, Root);
            Root->publishChild(&Root->getEdge()[Index], std::move(Child));
            for (uint16_t V = 0; V < Visits[Index]; ++V) {
                N->updateAncestors<false>(OwnWin, 0.0f);
            }
            for (uint16_t V = 0; V < VirtualLosses[Index]; ++V) {
                N->incrementVirtualLoss();
                Root->incrementVirtualLoss();
            }
            TotalVisits += Visits[Index];
            TotalVirtualLosses += VirtualLosses[Index];
        }

        const double ParentN =
            static_cast<double>(TotalVisits + TotalVirtualLosses);
        const double C = (std::log((ParentN + 19652.0) / 19652.0) + 1.25) *
                         std::sqrt(ParentN);
        for (bool Optimistic : {false, true}) {
            SCOPED_TRACE(Optimistic);
            std::vector<double> Values(Root->getNumChildren());
            double Best = std::numeric_limits<double>::lowest();
            uint16_t BestIndex = 0;
            for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
                const double P = Root->getEdge()[I].getProbability();
                double Value = (Optimistic ? 1.0 : 0.0) + C * P;
                if (I < Count && Visits[I] != 0) {
                    const double N = Visits[I] + VirtualLosses[I];
                    Value = ParentScores[I] * Visits[I] / N + C * P / (1.0 + N);
                }
                Values[I] = Value;
                if (Value > Best) {
                    Best = Value;
                    BestIndex = I;
                }
            }
            const auto* Selected = Worker.select(Root, Optimistic);
            ASSERT_NE(Selected, nullptr);
            const auto SelectedIndex =
                static_cast<std::size_t>(Selected - Root->getEdge().get());
            ASSERT_LT(SelectedIndex, Values.size());
            // Equivalent maxima can round differently with FMA or
            // reassociation. Mask 79, Optimistic=true ties edges 0 and 4:
            // 1 + C * P[0] / 2 == 1 + C * P[4]. Compare the selected
            // score, allowing only double-precision rounding error.
            const double Tolerance = 16.0 *
                                     std::numeric_limits<double>::epsilon() *
                                     std::max(1.0, std::abs(Best));
            EXPECT_NEAR(Values[SelectedIndex], Best, Tolerance)
                << "selected=" << SelectedIndex << " best=" << BestIndex;
        }

        for (uint16_t I = 0; I < Count; ++I) {
            for (uint16_t V = 0; V < VirtualLosses[I]; ++V) {
                Root->getEdge()[I].getTarget()->decrementVirtualLoss();
                Root->decrementVirtualLoss();
            }
        }
    }
}

class WorkerMateSearch : public UCBSelection {
 protected:
    mcts::EvaluationQueue Queue{1};
    mcts::MateSearch Mates{2, &Stat};
    SelectionProbe Solver{&Allocator, &Stat, &Mates, &Queue};

    void SetUp() override {
        Queue.open();
    }

    void feedQueuedNode(mcts::Node* N) {
        const auto Nodes = std::get<1>(Queue.get(1));
        ASSERT_EQ(Nodes.size(), 1U);
        ASSERT_EQ(Nodes.front(), N);
        ASSERT_GT(N->getNumChildren(), 0);
        const std::vector<float> Policy(N->getNumChildren(),
                                        1.0f / N->getNumChildren());
        N->setEvaluation(Policy.data(), 0.5f, 0.0f);
        N->sort();
        N->updateAncestors(0.5f, 0.0f);
    }
};

TEST_F(WorkerMateSearch, QuietRootDoesNotOccupySolverThread) {
    auto* Root = Tree.updateRoot(Initial, false);
    Solver.updateRoot(Initial, Config, Root);
    Solver.doTask();
    Mates.await();
    EXPECT_EQ(Stat.numSolverWorked(), 0U);
    EXPECT_TRUE(Root->getSolverResult().isInvalid());
    ASSERT_NO_FATAL_FAILURE(feedQueuedNode(Root));
}

TEST_F(WorkerMateSearch, FirstRepetitionIsExpandedWhenPromotedToRoot) {
    auto State =
        io::sfen::StateBuilder::newState("startpos moves 5i6h 5a6b 6h5i 6b5a");
    const auto Last = State.getLastMove();
    State.undoMove();
    auto* Root = Tree.updateRoot(State, false);
    ASSERT_EQ(Root->expand({&Last, 1}, &Allocator), 1);
    Root->getEdge()[0].setProbability(1.0f);
    Root->updateAncestors<false>(0.5f, 0.0f);
    Solver.updateRoot(State, Config, Root);
    Solver.doTask();
    const auto* Draw = Root->getEdge()[0].getTarget();
    ASSERT_NE(Draw, nullptr);
    ASSERT_TRUE(Draw->isSolvedDraw());
    EXPECT_EQ(Draw->getNumChildren(), 0U);

    State.doMove(Last);
    Root = Tree.updateRoot(State, true);
    ASSERT_FALSE(Root->isSolved());
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 0U);
    Solver.updateRoot(State, Config, Root);
    Solver.doTask();
    ASSERT_NO_FATAL_FAILURE(feedQueuedNode(Root));
    EXPECT_NE(Solver.select(Root), nullptr);
}

TEST_F(WorkerMateSearch, PendingRootAllowsSearchOfAnotherNode) {
    // After a king move, White can give check with a rook but cannot mate.
    const auto State =
        io::sfen::StateBuilder::newState("4k4/9/9/9/9/9/9/9/4K4 b r 1");
    auto* Root = Tree.updateRoot(State, false);
    Solver.updateRoot(State, Config, Root);
    // Pause the owner before it publishes a result. The other worker will
    // see the reservation first on enqueue, then on descent from the root.
    ASSERT_TRUE(Root->tryStartMateSearch());
    Solver.doTask();
    ASSERT_NO_FATAL_FAILURE(feedQueuedNode(Root));
    EXPECT_EQ(Stat.numSolverWorked(), 0U);

    Solver.doTask();
    auto* Child = Root->getEdge()[0].getTarget();
    ASSERT_NE(Child, nullptr);
    ASSERT_NO_FATAL_FAILURE(feedQueuedNode(Child));
    Mates.await();
    EXPECT_EQ(Stat.numSolverWorked(), 1U);
    EXPECT_TRUE(Child->getSolverResult().isInvalid());
    EXPECT_FALSE(Child->tryStartMateSearch());
    EXPECT_TRUE(Root->getSolverResult().isNone());
    EXPECT_EQ(Root->getPlyToTerminalSolved(), 0);
}

class MateSearchEntry : public WorkerMateSearch,
                        public testing::WithParamInterface<bool> {};

TEST_P(MateSearchEntry, PublishesMatingMoveAndDistanceOnce) {
    const auto State = io::sfen::StateBuilder::newState(
        "4k4/9/9/3N5/5R3/9/9/9/K8 b Gr2b3g4s3n4l18p 1");
    auto* Root = Tree.updateRoot(State, false);
    SelectionProbe NonSolver(&Allocator, &Stat, nullptr, &Queue);
    NonSolver.updateRoot(State, Config, Root);
    Solver.updateRoot(State, Config, Root);

    const bool SolveOnEnqueue = GetParam();
    (SolveOnEnqueue ? Solver : NonSolver).doTask();
    Mates.await();
    EXPECT_EQ(Stat.numSolverWorked(), SolveOnEnqueue ? 1U : 0U);
    ASSERT_NO_FATAL_FAILURE(feedQueuedNode(Root));
    if (!SolveOnEnqueue) {
        // The first revisit can continue while DFPN is pending.
        Solver.select(Root);
        Mates.await();
    }
    EXPECT_EQ(Solver.select(Root), nullptr);

    EXPECT_EQ(Stat.numSolverWorked(), 1U);
    const core::Move16 Mate(
        io::sfen::sfenToMove32(State.getPosition(), "G*5b"));
    EXPECT_EQ(Root->getSolverResult(), Mate);
    EXPECT_EQ(Root->getPlyToTerminalSolved(), 1);
    const auto* Best = Root->mostPromisingEdge();
    ASSERT_NE(Best, nullptr);
    EXPECT_EQ(Best->getMove(), Mate);
    EXPECT_FALSE(Root->tryStartMateSearch());
}

INSTANTIATE_TEST_SUITE_P(FirstSolver, MateSearchEntry, testing::Bool(),
                         [](const testing::TestParamInfo<bool>& Info) {
                             return Info.param ? "OnEnqueue" : "OnRevisit";
                         });

TEST_F(UCBSelection, EarlierReservationsCompletingDoNotInflateParentPUCT) {
    auto* Root = makeRoot();
    Root->getEdge()[0].setProbability(0.55f);
    Root->getEdge()[1].setProbability(0.45f);
    for (uint16_t I = 2; I < Root->getNumChildren(); ++I) {
        Root->getEdge()[I].setProbability(0.0f);
    }
    for (uint16_t I = 0; I < 2; ++I) {
        mcts::Pointer<mcts::Node> Child;
        auto* N = Child.malloc(&Allocator, Root);
        Root->publishChild(&Root->getEdge()[I], std::move(Child));
        N->updateAncestors<false>(I == 0 ? 1.0f : 0.3f, 0.0f);
    }
    auto* Second = Root->getEdge()[1].getTarget();
    for (int I = 0; I < 4; ++I) {
        Root->incrementVirtualLoss();
        Second->incrementVirtualLoss();
    }
    const uint64_t Before = Root->incrementVirtualLoss();
    for (int I = 0; I < 4; ++I) {
        Second->updateAncestors(0.3f, 0.0f);
    }
    // Excluding this descent, N was 3+4 and is now 7+0. Using 7+4
    // instead reverses the two moves' PUCT ranking.
    EXPECT_EQ(Worker.computeUCBMaxEdge(Root, Root->getNumChildren(), Before,
                                      false),
              &Root->getEdge()[1]);
    Root->decrementVirtualLoss();
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 7U);
}

TEST_F(UCBSelection, SynchronousDescentsMatchFullPUCTWithoutVirtualLoss) {
    mcts::EvaluationQueue Queue(1);
    Queue.open();
    SelectionProbe Serial(&Allocator, &Stat, nullptr, &Queue);
    auto* Root = Tree.updateRoot(Initial, false);
    Config.BlackDrawValue = 0.2f;
    Config.WhiteDrawValue = 0.8f;
    Serial.updateRoot(Initial, Config, Root);

    for (uint32_t Visit = 0; Visit < 512; ++Visit) {
        SCOPED_TRACE(Visit);
        auto Expected = Initial.clone();
        auto* N = Root;
        // Exhaustively rank all moves with just the completed visits. Feed
        // each leaf before the next descent so the reference has no losses.
        while (N && N->getVisitsAndVirtualLoss() > 0 &&
               N->getNumChildren() > 0 &&
               N->getRepetitionStatus() == core::RepetitionStatus::NoRepetition &&
               N->getPlyToTerminalSolved() == 0) {
            const double ParentN = (double)N->getVisitsAndVirtualLoss();
            const double C = (std::log((ParentN + 19652.0) / 19652.0) + 1.25) *
                             std::sqrt(ParentN);
            const double D = Expected.getSideToMove() == core::Black
                                 ? Config.BlackDrawValue
                                 : Config.WhiteDrawValue;
            mcts::Edge* Best = nullptr;
            double BestScore = -1.0;
            for (uint16_t I = 0; I < N->getNumChildren(); ++I) {
                auto* E = &N->getEdge()[I];
                const auto* Child = E->getTarget();
                if (Child && Child->isSolvedDraw()) {
                    continue;
                }
                const double Count =
                    Child ? (double)Child->getVisitsAndVirtualLoss() : 0.0;
                double Q = 0.0;
                if (Count > 0) {
                    ASSERT_EQ(Child->getPlyToTerminalSolved(), 0);
                    Q = (Count - Child->getExpectedScoreAccumulated() +
                         (D - 0.5) * Child->getDrawRateAccumulated()) / Count;
                }
                const double Score =
                    Q + C * E->getProbability() / (1.0 + Count);
                if (Score > BestScore) {
                    Best = E;
                    BestScore = Score;
                }
            }
            ASSERT_NE(Best, nullptr);
            Expected.doMove(Expected.getMove32FromMove16(Best->getMove()));
            N = Best->getTarget();
        }

        Serial.doTask();
        ASSERT_EQ(Serial.state().getPly(), Expected.getPly());
        for (uint16_t I = 0; I < Expected.getPly(false); ++I) {
            ASSERT_EQ(Serial.state().getHistoryMove(I),
                      Expected.getHistoryMove(I));
        }
        const auto Leaves = std::get<1>(Queue.get(1));
        if (Leaves.empty()) {
            // Repetitions and other terminal leaves back up immediately.
            ASSERT_EQ(Root->getVisitsAndVirtualLoss(), Visit + 1);
            continue;
        }
        ASSERT_EQ(Leaves.size(), 1U);
        auto* Leaf = Leaves.front();
        std::vector<float> Policy(Leaf->getNumChildren());
        float Sum = 0;
        for (std::size_t I = 0; I < Policy.size(); ++I) {
            Policy[I] = (float)(1 + Leaf->getEdge()[I].getMove().value() % 31);
            Sum += Policy[I];
        }
        for (float& P : Policy) {
            P /= Sum;
        }
        const float Win = (float)(Visit % 9) / 8.0f;
        const float Draw = (float)(Visit % 5) / 4.0f;
        Leaf->setEvaluation(Policy.data(), Win, Draw);
        Leaf->sort();
        Leaf->updateAncestors(Win, Draw);
        ASSERT_EQ(Root->getVisitsAndVirtualLoss(), Visit + 1);
    }
}

TEST_F(UCBSelection, PendingExpansionHasSameWeightBeforeAndAfterPublication) {
    for (bool Published : {false, true}) {
        for (bool HasVisitedChild : {false, true}) {
            for (float SecondPrior : {0.45f, 0.25f, 0.1f}) {
                SCOPED_TRACE(testing::Message() << Published << " "
                                               << HasVisitedChild << " "
                                               << SecondPrior);
                auto* Root = makeRoot();
                Root->getEdge()[0].setProbability(0.5f);
                Root->getEdge()[1].setProbability(SecondPrior);
                Root->getEdge()[2].setProbability(0.0f);
                if (HasVisitedChild) {
                    mcts::Pointer<mcts::Node> Child;
                    auto* N = Child.malloc(&Allocator, Root);
                    Root->publishChild(&Root->getEdge()[2], std::move(Child));
                    N->updateAncestors<false>(1.0f, 0.0f);
                }
                Root->incrementVirtualLoss();
                auto* Top = &Root->getEdge()[0];
                ASSERT_TRUE(Root->tryStartExpansion(Top));
                if (Published) {
                    mcts::Pointer<mcts::Node> Child;
                    Child.malloc(&Allocator, Root)->incrementVirtualLoss();
                    Root->publishChild(Top, std::move(Child));
                }

                // A tie retains the earlier move. A weaker alternate must
                // not grow a new branch just because the best move is busy.
                auto* Leaf = Worker.collectOneLeaf();
                if (SecondPrior > 0.25f) {
                    ASSERT_NE(Leaf, nullptr);
                    EXPECT_EQ(Leaf, Root->getEdge()[1].getTarget());
                    Leaf->decrementVirtualLoss();
                    Root->decrementVirtualLoss();
                } else {
                    EXPECT_EQ(Leaf, nullptr);
                    EXPECT_EQ(Root->getEdge()[1].getTarget(), nullptr);
                    if (SecondPrior == 0.1f) {
                        for (int Retry = 0; Retry < 8; ++Retry) {
                            EXPECT_EQ(Worker.collectOneLeaf(), nullptr);
                        }
                    }
                }
                EXPECT_EQ(Stat.numConflictNodeAllocation(), 0U);
                EXPECT_EQ(Root->getPlyToTerminalSolved(), 0);
                if (Published) {
                    Top->getTarget()->decrementVirtualLoss();
                } else {
                    Top->unmarkExpanding();
                }
                Root->decrementVirtualLoss();
                EXPECT_EQ(Root->getVisitsAndVirtualLoss(),
                          HasVisitedChild ? 2U : 1U);
                // A failed allocation or a cancelled evaluation frees the move.
                Worker.updateRoot(Initial, Config, Root);
                EXPECT_EQ(Worker.select(Root, true), Top);
            }
        }
    }
}

TEST_F(UCBSelection, RetryAtTheSamePendingEdgeUsesOneLocalVirtualLoss) {
    auto* Root = makeRoot();
    Root->getEdge()[0].setProbability(0.5f);
    Root->getEdge()[1].setProbability(0.2f);
    Root->getEdge()[2].setProbability(0.0f);
    Root->incrementVirtualLoss();
    auto* Top = &Root->getEdge()[0];
    ASSERT_TRUE(Root->tryStartExpansion(Top));

    ASSERT_EQ(Worker.collectOneLeaf(), nullptr); // 0.5 / 2 > 0.2
    SelectionProbe Other(&Allocator, &Stat);
    Other.updateRoot(Initial, Config, Root);
    EXPECT_EQ(Other.collectOneLeaf(), nullptr);
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(),
              1ULL | (1ULL << mcts::Node::VirtualLossShift));

    auto* Leaf = Worker.collectOneLeaf(); // 0.5 / 3 < 0.2
    ASSERT_NE(Leaf, nullptr);
    EXPECT_EQ(Leaf, Root->getEdge()[1].getTarget());
    Leaf->decrementVirtualLoss();
    Root->decrementVirtualLoss();
    Top->unmarkExpanding();
    Root->decrementVirtualLoss();
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 1U);
}

TEST_F(UCBSelection, RetryReservesBlockedPathOnlyUntilAlternativeFound) {
    auto* Root = makeRoot();
    auto* Top = Worker.collectOneLeaf();
    ASSERT_NE(Top, nullptr);
    finishLeaf(Top, Worker.state());
    for (uint16_t I = 0; I < Top->getNumChildren(); ++I) {
        Top->getEdge()[I].setProbability(I == 0 ? 1.0f : 0.0f);
    }
    // One pending continuation. The top branch still wins against the
    // second root move until its blocked descent is counted temporarily.
    Root->getEdge()[0].setProbability(0.5f);
    Root->getEdge()[1].setProbability(0.25f);
    Root->getEdge()[2].setProbability(0.25f);
    auto* Pending = Worker.collectWithRetries();
    ASSERT_NE(Pending, nullptr);
    ASSERT_EQ(Pending->getParent(), Top);
    auto* Other = Worker.collectWithRetries();
    ASSERT_NE(Other, nullptr);
    EXPECT_GT(Stat.numNullUCBMaxEdge(), 0U);
    EXPECT_EQ(Other, Root->getEdge()[1].getTarget());
    EXPECT_EQ(Top->getVisitsAndVirtualLoss() >> mcts::Node::VirtualLossShift,
              1U);
    EXPECT_EQ(Root->getVisitsAndVirtualLoss() >> mcts::Node::VirtualLossShift,
              2U);
    Pending->updateAncestors(0.5f, 0.0f);
    Other->updateAncestors(0.5f, 0.0f);
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 4U);
    EXPECT_EQ(Top->getVisitsAndVirtualLoss(), 2U);
}

TEST_F(UCBSelection, ExhaustedRetriesReleaseAllTemporaryReservations) {
    auto* Root = makeRoot();
    for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
        Root->getEdge()[I].setProbability(I == 0 ? 1.0f : 0.0f);
    }
    auto* Top = Worker.collectOneLeaf();
    ASSERT_NE(Top, nullptr);
    finishLeaf(Top, Worker.state());
    for (uint16_t I = 0; I < Top->getNumChildren(); ++I) {
        Top->getEdge()[I].setProbability(I == 0 ? 1.0f : 0.0f);
    }
    auto* Pending = Worker.collectWithRetries();
    ASSERT_NE(Pending, nullptr);
    EXPECT_EQ(Worker.collectWithRetries(), nullptr);
    Pending->updateAncestors(0.5f, 0.0f);
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 3U);
    EXPECT_EQ(Top->getVisitsAndVirtualLoss(), 2U);
}

TEST_F(UCBSelection, ParentReservationsDoNotHideAnAvailableEdge) {
    auto* Root = makeRoot();
    const auto Count = Root->getNumChildren();
    // All descents have reserved the parent, but just one has claimed an
    // edge. Edge 1 beats edge 0 with its one actual virtual loss.
    for (uint16_t I = 0; I < Count; ++I) {
        Root->incrementVirtualLoss();
    }
    ASSERT_TRUE(Root->tryStartExpansion(&Root->getEdge()[0]));
    EXPECT_EQ(Worker.select(Root), &Root->getEdge()[1]);
    Root->getEdge()[0].unmarkExpanding();
    for (uint16_t I = 0; I < Count; ++I) {
        Root->decrementVirtualLoss();
    }
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 1U);
}

class SlabExpansion : public testing::Test {
 protected:
    allocator::DefaultAllocator Nodes;
    allocator::SlabAllocator<> Edges;
    mcts::GarbageCollector GC{1, &Nodes, &Edges};
    mcts::Tree Tree{&GC, &Nodes, nullptr};
    mcts::Statistics Stat;
    mcts::EvaluationQueue Queue{8};
    SelectionProbe Worker{nullptr, &Nodes, &Edges, &Queue, nullptr, &Stat};
    mcts::Node* Root = nullptr;
    core::StateConfig Config;

    void start(const core::State& State, std::size_t Slabs,
               std::initializer_list<std::pair<const char*, float>> Priors) {
        Edges.setNumShards(1);
        Edges.resize(Slabs * 65536);
        Root = Tree.updateRoot(State, false);
        const auto Moves = core::MoveGenerator::generateLegalMoves(State);
        ASSERT_GT(Root->expand(Moves, &Edges), 0);
        std::vector<float> Policy(Moves.size(), 0.0f);
        for (const auto& [Move, Prior] : Priors) {
            const auto M = io::sfen::sfenToMove32(State.getPosition(), Move);
            const auto* It = std::find(Moves.begin(), Moves.end(), M);
            ASSERT_NE(It, Moves.end());
            Policy[(std::size_t)(It - Moves.begin())] = Prior;
        }
        Root->setEvaluation(Policy.data(), 0.5f, 0.0f);
        Root->sort();
        Root->updateAncestors<false>(0.5f, 0.0f);
        Worker.updateRoot(State, Config, Root);
        Queue.open();
    }

    void feed(mcts::Node* Expected) {
        const auto Leaves = std::get<1>(Queue.get(1));
        ASSERT_EQ(Leaves.size(), 1U);
        ASSERT_EQ(Leaves.front(), Expected);
        ASSERT_NE(Expected, nullptr);
        ASSERT_GT(Expected->getNumChildren(), 0);
        std::vector<float> Policy(Expected->getNumChildren(),
                                  1.0f / Expected->getNumChildren());
        Expected->setEvaluation(Policy.data(), 0.5f, 0.0f);
        Expected->sort();
        Expected->updateAncestors(0.5f, 0.0f);
    }
};

TEST_F(SlabExpansion, PreferredMoveUsesAnAvailableLargerSlot) {
    const auto State = io::sfen::StateBuilder::newState(
        "startpos moves 2g2f 3c3d 7g7f 4c4d 3i4h 9c9d 5i6h");
    start(State, 2, {{"1c1d", 0.51f}, {"4d4e", 0.49f}});
    ASSERT_EQ(Root->getNumChildren(), 34);
    void* Pin = Edges.malloc(sizeof(mcts::Edge));
    ASSERT_NE(Pin, nullptr);
    EXPECT_EQ(Edges.getUsed(), 560U);

    Worker.doTask();
    auto* Top = Root->getEdge()[0].getTarget();
    ASSERT_NE(Top, nullptr);
    ASSERT_EQ(Top->getNumChildren(), 33);
    ASSERT_NO_FATAL_FAILURE(feed(Top));
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 2U);
    EXPECT_EQ(Stat.numFailedToAllocateEdge(), 0U);
    EXPECT_EQ(Root->getEdge()[1].getTarget(), nullptr);
    Edges.free(Pin);
}

TEST_F(SlabExpansion, PendingEvaluationFinishesAfterEdgeAllocationFails) {
    const auto State = io::sfen::StateBuilder::newState("startpos moves 7g7f");
    start(State, 2, {{"4c4d", 0.51f}, {"3c3d", 0.49f}});
    void* Slot35 = Edges.malloc(35 * sizeof(mcts::Edge));
    ASSERT_NE(Slot35, nullptr);
    Worker.doTask(); // 4c4d fits the available slot and is queued.
    ASSERT_EQ(Queue.count(), 1U);
    Worker.doTask(); // 3c3d needs a larger slot.
    ASSERT_EQ(Stat.numFailedToAllocateEdge(), 1U);
    const auto* Failed = Root->getEdge()[1].getTarget();
    ASSERT_NE(Failed, nullptr);
    EXPECT_EQ(Failed->getVisitsAndVirtualLoss(), 0U);
    ASSERT_NO_FATAL_FAILURE(feed(Root->getEdge()[0].getTarget()));
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 2U);
    EXPECT_FALSE(Root->isSolved());
    EXPECT_EQ(Root->mostPromisingEdge(), &Root->getEdge()[0]);
    Edges.free(Slot35);
}

TEST_F(SlabExpansion, ADrawAndAnAllocationFailureDoNotProveADraw) {
    const auto State = io::sfen::StateBuilder::newState(
        "8k/9/9/8R/9/9/9/9/K8 w R2B4G4S4N4L18P 1");
    start(State, 1, {{"1a2a", 1.0f}});
    auto* Draw = Worker.collectOneLeaf();
    ASSERT_NE(Draw, nullptr);
    Draw->updateTerminal(0.5f, 1.0f, true);
    Worker.doTask();
    EXPECT_EQ(Stat.numFailedToAllocateEdge(), 1U);
    EXPECT_FALSE(Root->isSolved());
    EXPECT_EQ(Root->mostPromisingEdge()->getTarget(), Draw);
}

TEST_F(SlabExpansion, WorkerFailureStopsTheMasterUntilTheNextSearch) {
    const auto State = io::sfen::StateBuilder::newState("startpos moves 7g7f");
    start(State, 2, {{"3c3d", 0.7f}, {"4c4d", 0.3f}});
    void* Slot35 = Edges.malloc(35 * sizeof(mcts::Edge));
    ASSERT_NE(Slot35, nullptr);
    Worker.doTask();
    ASSERT_EQ(Stat.numFailedToAllocateEdge(), 1U);
    Edges.free(Slot35);
    Worker.doTask();
    EXPECT_EQ(Root->getEdge()[1].getTarget(), nullptr);
    ContextManager Context;
    auto Logger = std::make_shared<PVRecordingLogger>();
    std::promise<void> Stopped;
    mcts::SearchWorkerMaster Master(
        Context.getContext(), nullptr, &Nodes, &Edges, &Queue, nullptr, &Stat,
        [&]() {
            Master.stop();
            Stopped.set_value();
        },
        Logger);
    Master.updateRoot(State, Config, Root);
    Limit Lim;
    Lim.NumNodes = 100;
    Master.setLimit(Lim);
    Master.start();
    const auto Status = Stopped.get_future().wait_for(std::chrono::seconds(3));
    if (Status != std::future_status::ready) {
        Master.issueStop();
    }
    Master.await();
    ASSERT_EQ(Status, std::future_status::ready);
    EXPECT_EQ(Stat.numFailedToAllocateEdge(), 1U);
    EXPECT_FALSE(Root->isSolved());
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 1U);
    EXPECT_EQ(Queue.count(), 0U);

    Stat.reset();
    Worker.updateRoot(State, Config, Root);
    Worker.doTask();
    ASSERT_NO_FATAL_FAILURE(feed(Root->getEdge()[0].getTarget()));
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 2U);
    EXPECT_FALSE(Stat.hasAllocationFailure());
}

} // namespace
