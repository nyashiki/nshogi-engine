//
// Copyright (c) 2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include <gtest/gtest.h>

#include "../allocator/default.h"
#include "../contextmanager.h"
#include "../mcts/evaluationqueue.h"
#include "../mcts/feedworker.h"

#include <nshogi/core/movegenerator.h>
#include <nshogi/core/statebuilder.h>
#include <nshogi/io/sfen.h>

#include <chrono>
#include <future>
#include <memory>
#include <thread>
#include <vector>

namespace {

using namespace nshogi;
using namespace nshogi::engine;

class PendingEvaluation : public testing::Test {
 protected:
    mcts::Node* makeNode(const core::State& State, mcts::Node* Parent = nullptr) {
        auto& N = Nodes.emplace_back(std::make_unique<mcts::Node>(Parent));
        N->expand(core::MoveGenerator::generateLegalMoves(State), &Allocator);
        N->incrementVirtualLoss();
        if (Parent != nullptr) {
            Parent->incrementVirtualLoss();
        }
        return N.get();
    }

    std::unique_ptr<mcts::Batch> result(mcts::Node* First, uint64_t Hash) {
        const auto Count = First->getNumChildren();
        auto Leaves = std::make_unique<mcts::Node*[]>(1);
        auto Hashes = std::make_unique<uint64_t[]>(1);
        auto Offsets = std::make_unique<uint32_t[]>(2);
        auto Policy = std::make_unique<float[]>(Count);
        auto Win = std::make_unique<float[]>(1);
        auto Draw = std::make_unique<float[]>(1);
        Leaves[0] = First;
        Hashes[0] = Hash;
        Offsets[1] = Count;
        Policy[Count - 1] = 4.0f;
        Win[0] = 0.75f;
        Draw[0] = 0.125f;
        return std::make_unique<mcts::Batch>(
            1, std::move(Leaves), std::move(Hashes), std::move(Offsets),
            std::move(Policy), std::move(Win), std::move(Draw));
    }

    void TearDown() override {
        for (auto& N : Nodes) {
            N->releaseEdges(&Allocator);
        }
    }

    const core::State Initial = core::StateBuilder::getInitialState();
    core::StateConfig Config;
    allocator::DefaultAllocator Allocator;
    std::vector<std::unique_ptr<mcts::Node>> Nodes;
};

TEST_F(PendingEvaluation, SharesQueuedAndRunningInferenceAndBacksUpEveryPath) {
    mcts::EvaluationQueue Queue(16, 1);
    Queue.open();
    mcts::Node Parent(nullptr);
    auto* First = makeNode(Initial, &Parent);
    const auto Best = First->getEdge()[First->getNumChildren() - 1].getMove();
    ASSERT_TRUE(Queue.add(Initial, Config, First));
    ASSERT_TRUE(Queue.add(Initial, Config, makeNode(Initial, &Parent)));
    auto Inputs = Queue.get(8);
    ASSERT_EQ(std::get<1>(Inputs), std::vector<mcts::Node*>{First});

    // These arrive after the representative has left the queue.
    std::vector<std::thread> Threads;
    for (int I = 0; I < 6; ++I) {
        auto* N = makeNode(Initial, &Parent);
        Threads.emplace_back(
            [&, N]() { EXPECT_TRUE(Queue.add(Initial, Config, N)); });
    }
    for (auto& T : Threads) {
        T.join();
    }
    EXPECT_EQ(Queue.count(), 0U);
    auto B = result(First, Initial.getHash());
    EXPECT_EQ(Queue.finishBatch(*B), 7U);

    ContextManager Context;
    mcts::EvalCache Cache(1);
    mcts::FeedQueue Feed;
    mcts::FeedWorker Worker(Context.getContext(), &Feed, &Cache);
    Feed.notifyEvaluationStarts();
    Feed.add(std::move(B));
    EXPECT_TRUE(Worker.doTask());
    EXPECT_EQ(Parent.getVisitsAndVirtualLoss(), Nodes.size());
    for (const auto& N : Nodes) {
        EXPECT_EQ(N->getVisitsAndVirtualLoss(), 1U);
        EXPECT_EQ(N->getEdge()[0].getMove(), Best);
        EXPECT_EQ(N->getEdge()[0].getProbability(),
                  First->getEdge()[0].getProbability());
        EXPECT_EQ(N->getWinRatePredicted(), 0.75f);
        EXPECT_EQ(N->getDrawRatePredicted(), 0.125f);
    }
    mcts::EvalCache::EvalInfo EI;
    ASSERT_TRUE(Cache.load(Initial, &EI));
    EXPECT_EQ(EI.Policy[EI.NumMoves - 1], First->getEdge()[0].getProbability());
}

TEST_F(PendingEvaluation, SameBoardWithDifferentInputsOrMoveOrderIsIndependent) {
    mcts::EvaluationQueue Queue(8, 1);
    Queue.open();
    const auto Shifted = nshogi::io::sfen::StateBuilder::newState(
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 41");
    ASSERT_EQ(Shifted.getHash(), Initial.getHash());
    auto OtherDraw = Config;
    OtherDraw.BlackDrawValue = 0.125f;
    auto OtherHorizon = Config;
    ++OtherHorizon.MaxPly;
    ASSERT_TRUE(Queue.add(Initial, Config, makeNode(Initial)));
    ASSERT_TRUE(Queue.add(Initial, OtherDraw, makeNode(Initial)));
    ASSERT_TRUE(Queue.add(Initial, OtherHorizon, makeNode(Initial)));
    ASSERT_TRUE(Queue.add(Shifted, Config, makeNode(Shifted)));
    auto* Reordered = makeNode(Initial);
    auto* Edges = Reordered->getEdge().get();
    const auto Saved = Edges[0].getMove();
    Edges[0].setMove(Edges[1].getMove());
    Edges[1].setMove(Saved);
    ASSERT_TRUE(Queue.add(Initial, Config, Reordered));
    auto Inputs = Queue.get(8);
    ASSERT_EQ(std::get<1>(Inputs).size(), Nodes.size());
    for (const auto& N : Nodes) {
        auto B = result(N.get(), Initial.getHash());
        EXPECT_EQ(Queue.finishBatch(*B), 0U);
    }
}

TEST_F(PendingEvaluation, FullQueueAcceptsDuplicateAndCloseDrainsIt) {
    mcts::EvaluationQueue Queue(1, 1);
    Queue.open();
    auto* First = makeNode(Initial);
    auto* Second = makeNode(Initial);
    ASSERT_TRUE(Queue.add(Initial, Config, First));
    auto Joined = std::async(std::launch::async, [&]() {
        return Queue.add(Initial, Config, Second);
    });
    const auto Status = Joined.wait_for(std::chrono::seconds(1));
    Queue.close();
    EXPECT_EQ(Status, std::future_status::ready);
    EXPECT_TRUE(Joined.get());
    EXPECT_FALSE(Queue.add(Initial, Config, makeNode(Initial)));
    auto Inputs = Queue.get(1);
    ASSERT_EQ(std::get<1>(Inputs).size(), 1U);
    auto B = result(First, Initial.getHash());
    ASSERT_EQ(Queue.finishBatch(*B), 1U);
    EXPECT_EQ(B->followers(0).front(), Second);

    Queue.open();
    ASSERT_TRUE(Queue.add(Initial, Config, Second));
    auto Next = Queue.get(1);
    EXPECT_EQ(std::get<1>(Next).front(), Second);
    B = result(Second, Initial.getHash());
    EXPECT_EQ(Queue.finishBatch(*B), 0U);
}

TEST_F(PendingEvaluation, FreeingFollowerCapacityWakesAProducerOnAFullQueue) {
    mcts::EvaluationQueue Queue(2, 1);
    Queue.open();
    auto* First = makeNode(Initial);
    ASSERT_TRUE(Queue.add(Initial, Config, First));
    ASSERT_TRUE(Queue.add(Initial, Config, makeNode(Initial)));
    ASSERT_TRUE(Queue.add(Initial, Config, makeNode(Initial)));
    auto Running = Queue.get(1);
    ASSERT_EQ(std::get<1>(Running), std::vector<mcts::Node*>{First});

    // Select a distinct slot independently of the Zobrist seed.
    auto Other = Initial.clone();
    for (const auto Move : core::MoveGenerator::generateLegalMoves(Initial)) {
        Other.doMove(Move);
        const uint64_t Diff = Other.getHash() ^ Initial.getHash();
        if (((Diff ^ (Diff >> 32)) & 1) != 0) {
            break;
        }
        Other.undoMove();
    }
    ASSERT_NE(Other.getHash(), Initial.getHash());
    auto* Leader = makeNode(Other);
    auto* Overflow = makeNode(Other);
    auto* Waiting = makeNode(Other);
    ASSERT_TRUE(Queue.add(Other, Config, Leader));
    ASSERT_TRUE(Queue.add(Other, Config, Overflow));
    ASSERT_EQ(Queue.count(), 2U);
    std::promise<void> Started;
    auto Joined = std::async(std::launch::async, [&]() {
        Started.set_value();
        return Queue.add(Other, Config, Waiting);
    });
    Started.get_future().wait();
    EXPECT_EQ(Joined.wait_for(std::chrono::milliseconds(10)),
              std::future_status::timeout);
    EXPECT_EQ(Queue.finishBatch(*result(First, Initial.getHash())), 2U);
    const auto Status = Joined.wait_for(std::chrono::seconds(1));
    Queue.close();
    EXPECT_EQ(Status, std::future_status::ready);
    EXPECT_TRUE(Joined.get());

    auto Next = Queue.get(2);
    EXPECT_EQ(std::get<1>(Next), (std::vector<mcts::Node*>{Leader, Overflow}));
    auto Done = result(Leader, Other.getHash());
    ASSERT_EQ(Queue.finishBatch(*Done), 1U);
    EXPECT_EQ(Done->followers(0).front(), Waiting);
}

TEST_F(PendingEvaluation, OverlappingBatchesDoNotClearAnotherPositionsWaiters) {
    // A single tracking slot forces a collision between the two batches.
    mcts::EvaluationQueue Queue(1, 1);
    Queue.open();
    const auto Other =
        nshogi::io::sfen::StateBuilder::newState("startpos moves 7g7f");
    auto* Leader = makeNode(Initial);
    auto* Colliding = makeNode(Other);
    ASSERT_TRUE(Queue.add(Initial, Config, Leader));
    auto A = Queue.get(1);
    ASSERT_TRUE(Queue.add(Other, Config, Colliding));
    auto B = Queue.get(1);
    auto DoneB = result(Colliding, Other.getHash());
    ASSERT_EQ(Queue.finishBatch(*DoneB), 0U);
    auto* Follower = makeNode(Initial);
    ASSERT_TRUE(Queue.add(Initial, Config, Follower));
    EXPECT_EQ(Queue.count(), 0U);
    auto DoneA = result(Leader, Initial.getHash());
    ASSERT_EQ(Queue.finishBatch(*DoneA), 1U);
    EXPECT_EQ(DoneA->followers(0).front(), Follower);
}

TEST_F(PendingEvaluation, DisabledCacheEnqueuesBothRequests) {
    mcts::EvaluationQueue Queue(8);
    Queue.open();
    auto* A = makeNode(Initial);
    auto* B = makeNode(Initial);
    ASSERT_TRUE(Queue.add(Initial, Config, A));
    ASSERT_TRUE(Queue.add(Initial, Config, B));
    auto Inputs = Queue.get(8);
    EXPECT_EQ(std::get<1>(Inputs), (std::vector<mcts::Node*>{A, B}));
    EXPECT_EQ(Queue.finishBatch(*result(A, Initial.getHash())), 0U);
}

TEST_F(PendingEvaluation, TracksOnlyWhenRequestsBuildUp) {
    mcts::EvaluationQueue Queue(8, 3);
    Queue.open();
    auto* A = makeNode(Initial);
    auto* B = makeNode(Initial);
    auto* C = makeNode(Initial);
    auto* D = makeNode(Initial);
    ASSERT_TRUE(Queue.add(Initial, Config, A));
    ASSERT_TRUE(Queue.add(Initial, Config, B));
    ASSERT_TRUE(Queue.add(Initial, Config, C));
    ASSERT_TRUE(Queue.add(Initial, Config, D));
    bool Tracked = true;
    auto First = Queue.get(2, &Tracked);
    EXPECT_FALSE(Tracked);
    EXPECT_EQ(std::get<1>(First), (std::vector<mcts::Node*>{A, B}));
    auto Last = Queue.get(2, &Tracked);
    EXPECT_TRUE(Tracked);
    EXPECT_EQ(std::get<1>(Last), std::vector<mcts::Node*>{C});
    auto Done = result(C, Initial.getHash());
    ASSERT_EQ(Queue.finishBatch(*Done), 1U);
    EXPECT_EQ(Done->followers(0).front(), D);
}

} // namespace
