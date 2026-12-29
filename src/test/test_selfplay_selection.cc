//
// Copyright (c) 2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "../allocator/default.h"
#include "../globalconfig.h"
#include "../movelegality.h"
#include "../selfplay/worker.h"

#include <gtest/gtest.h>
#include <nshogi/core/movegenerator.h>
#include <nshogi/io/sfen.h>
#include <nshogi/ml/common.h>

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

namespace {

using namespace nshogi;
using namespace nshogi::engine;

constexpr char ThreePly[] =
    "ln1g1k1n1/3r5/p2pp1sgP/1p+S1lpp2/2+B5l/P1P2SP2/1PSPPPn2/2G1K4/LN3G1+r1"
    " w B3Pp 318";
constexpr char FivePly[] =
    "l3k2nl/4g1gb1/1+S1pspp+P1/p1p6/3n4p/2PPR1P2/P2bPP2P/5GS2/LN1K4L"
    " w R2Pgsn2p 318";
constexpr char PawnDrop[] = "9/9/9/9/8S/9/7kP/9/6LNK w 2R2B3G3S3N3L16Pgp 2";
constexpr char Countercheck[] = "4kr3/1sK2rg2/3S2B2/4+b4/9/9/9/9/9"
                                 " b P3g2s4n4l17p 2";
constexpr char OneReply[] = "g3kr3/1sK2rg2/3S2+B2/3P+b4/9/9/9/9/9"
                            " b P2g2s4n4l16p 2";

enum class Leaf { Evaluated, TerminalLoss };

class SelfplaySelection : public testing::Test {
 protected:
    allocator::DefaultAllocator Allocator;
    mcts::GarbageCollector GC{1, &Allocator, &Allocator};
    mcts::EvalCache Cache{1};
    selfplay::SelfplayInfo Info{1};
    selfplay::FrameQueue Input, Output;
    std::vector<core::Position> Taboo;
    selfplay::Worker Worker{&Input, &Output, &Output, &Allocator, &Allocator,
                            &Cache, 200, 16, 1.0, nullptr, false, &Taboo,
                            &Info};
    std::unique_ptr<selfplay::Frame> Frame;

    void SetUp() override {
        Worker.start();
    }

    void TearDown() override {
        Input.close();
        Worker.stop();
        Worker.await();
    }

    void setupFrame(const char* Sfen, int Remaining, bool Gumbel = false) {
        Frame = std::make_unique<selfplay::Frame>(Gumbel, &GC, &Allocator);
        Frame->setEvaluationCache(&Cache);
        Frame->setState(std::make_unique<core::State>(
            io::sfen::StateBuilder::newState(Sfen)));
        auto& State = *Frame->getState();
        auto Config = std::make_unique<core::StateConfig>();
        Config->MaxPly = static_cast<uint16_t>(State.getPly() + Remaining);
        Frame->setConfig(std::move(Config));
        Frame->setRootPly(State.getPly());
        Frame->setDeclared(false);
    }

    void setupRoot(const char* Sfen, int Remaining, bool Gumbel = false) {
        setupFrame(Sfen, Remaining, Gumbel);
        runToOutput(selfplay::SelfplayPhase::RootPreparation);
        ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Evaluation);
        auto* Root = Frame->getSearchTree()->getRoot();
        std::fill(Frame->getNoise().begin(), Frame->getNoise().end(), 0.0);
        for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
            Root->getEdge()[I].setProbability(0.0f);
        }
        Root->setEvaluation(nullptr, 0.375f, 0.0f);
        Root->updateAncestors<false>(0.375f, 0.0f);
    }

    void setEdge(const char* Name, unsigned Visits, float Prior, Leaf Type,
                 float NetworkWinRate = 0.5f) {
        auto& State = *Frame->getState();
        const auto Move = io::sfen::sfenToMove32(State.getPosition(), Name);
        auto* Root = Frame->getSearchTree()->getRoot();
        for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
            auto& Edge = Root->getEdge()[I];
            if (Edge.getMove() != core::Move16(Move)) {
                continue;
            }
            Edge.setProbability(Prior);
            if (Visits == 0) {
                return;
            }
            mcts::Pointer<mcts::Node> Child;
            Child.malloc(&Allocator, Root);
            const float Win = Type == Leaf::Evaluated ? NetworkWinRate : 0.0f;
            if (Type == Leaf::Evaluated) {
                State.doMove(Move);
                auto Generated = core::MoveGenerator::generateLegalMoves(State);
                const auto Replies = excludePawnDropMate(State, Generated);
                State.undoMove();
                ASSERT_GT(Child->expand(Replies, &Allocator), 0);
            }
            Child->setEvaluation(nullptr, Win, 0.0f);
            for (unsigned N = 0; N < Visits; ++N) {
                Child->updateAncestors<false>(Win, 0.0f);
            }
            Root->publishChild(&Edge, std::move(Child));
            return;
        }
        FAIL() << "Root edge missing for " << Name;
    }

    void runToOutput(selfplay::SelfplayPhase Phase) {
        Frame->setPhase(Phase);
        Input.add(std::move(Frame));
        auto Finished = Output.getAll();
        ASSERT_EQ(Finished.size(), 1u);
        Frame = std::move(Finished.front());
    }

    void expectExpansionWithout(const char* PawnDropMate) {
        const auto& State = *Frame->getState();
        const auto Foul =
            io::sfen::sfenToMove32(State.getPosition(), PawnDropMate);
        const auto Generated = core::MoveGenerator::generateLegalMoves(State);
        ASSERT_NE(Generated.find(Foul), Generated.end());
        const auto* Node = Frame->getNodeToEvaluate();
        ASSERT_EQ(Node->getNumChildren() + 1u, Generated.size());
        uint16_t I = 0;
        for (const auto Move : Generated) {
            if (Move != Foul) {
                EXPECT_EQ(Node->getEdge()[I++].getMove(), core::Move16(Move));
            }
        }
    }

    void expectMove(const char* Expected, float Q) {
        runToOutput(selfplay::SelfplayPhase::Transition);
        ASSERT_GT(Frame->getState()->getPly(false), 0);
        EXPECT_EQ(io::sfen::move32ToSfen(Frame->getState()->getHistoryMove(0)),
                  Expected);
        ASSERT_FALSE(Frame->getQValues().empty());
        ASSERT_FALSE(Frame->getVValues().empty());
        EXPECT_FLOAT_EQ(Frame->getQValues().front(), Q);
        EXPECT_FLOAT_EQ(Frame->getVValues().front(), 0.375f);
    }
};

TEST_F(SelfplaySelection, VisitedMateWinsOverMoreVisits) {
    setupRoot(PawnDrop, 1);
    setEdge("P*1a", 90, 0.9f, Leaf::Evaluated);
    setEdge("G*1h", 1, 0.1f, Leaf::TerminalLoss);
    expectMove("G*1h", 1.0f);
    EXPECT_FALSE(Frame->getState()->isLastMoveDroppingAPawn());
    EXPECT_TRUE(Frame->getState()->isInCheck());
    EXPECT_EQ(Frame->getWinner(), core::White);
}

TEST_F(SelfplaySelection, VerifiedWinsPreferShorterMateThenVisits) {
    setupRoot("5p1n1/lR3G1Sl/n6p1/p1p2+BL1p/7B1/P3Sk1PP/4P1n2/3PG1sSL/6G1K"
              " b N2Prg6p 99", 5);
    setEdge("P*4g", 128, 0.5f, Leaf::TerminalLoss); // Mate in three.
    setEdge("4d4e", 31, 0.3f, Leaf::TerminalLoss);  // Mate in one.
    setEdge("5f5e", 40, 0.2f, Leaf::TerminalLoss);  // Mate in one.
    expectMove("5f5e", 1.0f);
}

TEST_F(SelfplaySelection, ThreePlyWinExactlyAtLimit) {
    setupRoot(ThreePly, 3);
    setEdge("P*2e", 90, 0.6f, Leaf::Evaluated);
    setEdge("2i4i", 85, 0.4f, Leaf::TerminalLoss);
    expectMove("2i4i", 1.0f);
}

TEST_F(SelfplaySelection, MateBeyondLimitKeepsVisitRanking) {
    setupRoot(ThreePly, 2);
    setEdge("P*2e", 90, 0.6f, Leaf::Evaluated);
    setEdge("2i4i", 85, 0.4f, Leaf::TerminalLoss);
    expectMove("P*2e", 0.5f);
}

TEST_F(SelfplaySelection, FivePlyWinAgainstAllFourReplies) {
    setupRoot(FivePly, 5);
    setEdge("P*2d", 90, 0.6f, Leaf::Evaluated);
    setEdge("N*7g", 2, 0.4f, Leaf::TerminalLoss);
    expectMove("N*7g", 1.0f);
}

TEST_F(SelfplaySelection, OneReplyOutsideTheLimitRefutesTheWin) {
    setupRoot(FivePly, 3);
    setEdge("P*2d", 90, 0.6f, Leaf::Evaluated);
    setEdge("N*7g", 2, 0.4f, Leaf::TerminalLoss);
    expectMove("P*2d", 0.5f);
}

TEST_F(SelfplaySelection, DefenderCanForceAttackerIntoTabooPosition) {
    setupRoot(ThreePly, 3);
    auto Line = Frame->getState()->clone();
    for (const char* Reply : {"2i4i", "5h6h"}) {
        Line.doMove(io::sfen::sfenToMove32(Line.getPosition(), Reply));
    }
    Taboo.push_back(Line.getPosition());
    setEdge("P*2e", 90, 0.6f, Leaf::Evaluated);
    setEdge("2i4i", 85, 0.4f, Leaf::TerminalLoss);
    expectMove("P*2e", 0.5f);
}

TEST_F(SelfplaySelection, NetworkCertaintyAndUnvisitedMateKeepVisitRanking) {
    setupRoot(PawnDrop, 1);
    setEdge("G*1h", 0, 0.8f, Leaf::TerminalLoss);
    setEdge("P*2a", 1, 0.15f, Leaf::Evaluated, 0.0f);
    setEdge("P*1a", 10, 0.05f, Leaf::Evaluated);
    expectMove("P*1a", 0.5f);
}

TEST_F(SelfplaySelection, RootOnlySearchUsesPolicyAndRootValue) {
    setupRoot(PawnDrop, 1);
    setEdge("P*1a", 0, 0.7f, Leaf::Evaluated);
    setEdge("G*1h", 0, 0.3f, Leaf::Evaluated);
    expectMove("P*1a", 0.375f);
}

TEST_F(SelfplaySelection, AlphaZeroSpendsItsVisitsOnLegalReplies) {
    setupRoot(Countercheck, 1);
    expectExpansionWithout("P*5b");
    auto* Root = Frame->getSearchTree()->getRoot();
    setEdge("P*6b", 0, 1.0f, Leaf::Evaluated);
    Frame->setNumPlayouts(800);
    runToOutput(selfplay::SelfplayPhase::LeafSelection);
    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 800u);
    EXPECT_EQ(io::sfen::move32ToSfen(Frame->getState()->getLastMove()), "P*6b");
    ASSERT_EQ(Frame->getQValues().size(), 1u);
    EXPECT_FLOAT_EQ(Frame->getQValues().front(), 0.5f);
}

TEST_F(SelfplaySelection, PawnDropMateIsAlsoRemovedBelowTheRoot) {
    setupRoot("4kr3/1sK3g2/3S2B2/4+b4/9/9/9/9/9 w Pr3g2s4n4l17p 1", 8);
    setEdge("R*4b", 0, 1.0f, Leaf::Evaluated);
    runToOutput(selfplay::SelfplayPhase::LeafSelection);
    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Evaluation);
    ASSERT_NE(Frame->getNodeToEvaluate(), Frame->getSearchTree()->getRoot());
    EXPECT_EQ(io::sfen::move32ToSfen(Frame->getState()->getLastMove()), "R*4b");
    expectExpansionWithout("P*5b");
}

TEST_F(SelfplaySelection, CachedLogitsStayWithTheirLegalMoves) {
    setupFrame(Countercheck, 1, true);
    runToOutput(selfplay::SelfplayPhase::RootPreparation);
    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Evaluation);
    const auto& State = *Frame->getState();
    const auto MoveIndex = [&](const char* Name) {
        const auto Move = io::sfen::sfenToMove32(State.getPosition(), Name);
        return ml::getMoveIndex<global_config::ChannelsFirstOutput>(
            State.getSideToMove(), Move);
    };
    std::vector<float> Policy(ml::MoveIndexMax, 0.0f);
    Policy[MoveIndex("P*5b")] = 2000.0f;
    Policy[MoveIndex("P*6b")] = 1000.0f;
    Frame->setEvaluation<false>(Policy.data(), 0.75f, 0.0f);

    setupFrame(Countercheck, 1, true);
    runToOutput(selfplay::SelfplayPhase::RootPreparation);
    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
    const auto* Root = Frame->getSearchTree()->getRoot();
    for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
        const auto& Edge = Root->getEdge()[I];
        const auto Name = io::sfen::move16ToSfen(Edge.getMove());
        EXPECT_NE(Name, "P*5b");
        EXPECT_FLOAT_EQ(Edge.getProbability(), Name == "P*6b" ? 1000.0f : 0.0f);
    }
    EXPECT_EQ(io::sfen::move32ToSfen(Frame->getState()->getLastMove()), "P*6b");
    ASSERT_EQ(Frame->getVValues().size(), 1u);
    EXPECT_FLOAT_EQ(Frame->getVValues().front(), 0.75f);
}

TEST_F(SelfplaySelection, WhitePawnDropMateIsRemovedBeforeEvaluation) {
    setupRoot(PawnDrop, 1);
    expectExpansionWithout("P*1h");
    setEdge("P*1a", 0, 0.1f, Leaf::Evaluated);
    expectMove("P*1a", 0.375f);
}

TEST_F(SelfplaySelection, PawnCheckThatTheKingCanCaptureRemainsEligible) {
    setupRoot("8k/6K2/9/9/9/9/9/9/9 b P 1", 1);
    setEdge("P*1b", 10, 1.0f, Leaf::Evaluated);
    expectMove("P*1b", 0.5f);
}

TEST_F(SelfplaySelection, NoncheckingPawnDropWithNoRepliesWinsForTheMover) {
    setupRoot("8k/6K2/9/9/+P+P+P+P+P+P+P+P+P/N+P+P+P+P+P+P+P+P/GGGGSSSSN/"
              "NNLLLLBBR/R8 b P 319", 1);
    setEdge("P*1c", 0, 1.0f, Leaf::Evaluated);
    Frame->setNumPlayouts(2); // Evaluate the child, then play the move.
    runToOutput(selfplay::SelfplayPhase::LeafSelection);
    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
    const auto& State = *Frame->getState();
    EXPECT_EQ(io::sfen::move32ToSfen(State.getLastMove()), "P*1c");
    EXPECT_TRUE(State.isLastMoveDroppingAPawn());
    EXPECT_FALSE(State.isInCheck());
    EXPECT_EQ(core::MoveGenerator::generateLegalMoves<false>(State).size(), 0u);
    EXPECT_EQ(Frame->getWinner(), core::Black);
    ASSERT_EQ(Frame->getQValues().size(), 1u);
    EXPECT_FLOAT_EQ(Frame->getQValues().front(), 1.0f);
}

TEST_F(SelfplaySelection, CheckmatingPawnDropLosesForTheMover) {
    setupFrame(Countercheck, 1);
    auto& State = *Frame->getState();
    State.doMove(io::sfen::sfenToMove32(State.getPosition(), "P*5b"));
    ASSERT_TRUE(State.isInCheck());
    ASSERT_TRUE(State.isLastMoveDroppingAPawn());
    ASSERT_EQ(core::MoveGenerator::generateLegalMoves<false>(State).size(), 0u);
    runToOutput(selfplay::SelfplayPhase::Judging);
    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
    EXPECT_EQ(Frame->getWinner(), core::White);
}

TEST_F(SelfplaySelection, MovingAPawnOnTheBoardCanGiveMate) {
    setupRoot("9/7B1/9/6K1k/9/7GP/9/9/9 b - 1", 1);
    setEdge("1f1e", 1, 1.0f, Leaf::TerminalLoss);
    expectMove("1f1e", 1.0f);
    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
    EXPECT_FALSE(Frame->getState()->isLastMoveDroppingAPawn());
    EXPECT_TRUE(Frame->getState()->isInCheck());
    EXPECT_EQ(Frame->getWinner(), core::Black);
}

TEST_F(SelfplaySelection, TerminalPositionWithoutHistoryHasNoLastPawnDrop) {
    setupFrame("9/7B1/9/6K1k/8P/7G1/9/9/9 w - 320", 1);
    const auto& State = *Frame->getState();
    ASSERT_EQ(State.getPly(false), 0);
    ASSERT_FALSE(State.isLastMoveDroppingAPawn());
    ASSERT_TRUE(State.isInCheck());
    runToOutput(selfplay::SelfplayPhase::Judging);
    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
    EXPECT_EQ(Frame->getWinner(), core::Black);
}

class SelfplayGumbelBudget : public SelfplaySelection,
                             public testing::WithParamInterface<uint64_t> {};

TEST_P(SelfplayGumbelBudget, TwoMovesShareTheChildVisitBudget) {
    setupRoot("8k/9/9/8R/9/9/9/9/K8 w - 1", 1, true);
    auto* Root = Frame->getSearchTree()->getRoot();
    ASSERT_EQ(Root->getNumChildren(), 2);
    // Both moves draw at the ply limit. The second has the better policy.
    Root->getEdge()[1].setProbability(0.25f);
    Frame->setNodeToEvaluate(Root);
    Frame->setNumSamplingMoves(16);
    Frame->setNumPlayouts(GetParam());
    runToOutput(selfplay::SelfplayPhase::SequentialHalving);

    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 1 + GetParam());
    for (uint16_t I = 0; I < 2; ++I) {
        const auto* Child = Root->getEdge()[I].getTarget();
        const uint64_t Visits = Child ? Child->getVisitsAndVirtualLoss() : 0;
        EXPECT_GE(Visits, GetParam() / 2);
        EXPECT_LE(Visits, (GetParam() + 1) / 2);
    }
    EXPECT_EQ(core::Move16(Frame->getState()->getLastMove()),
              Root->getEdge()[1].getMove());
    ASSERT_EQ(Frame->getQValues().size(), 1u);
    EXPECT_FLOAT_EQ(Frame->getQValues().front(),
                    GetParam() == 0 ? 0.375f : 0.5f);
}

INSTANTIATE_TEST_SUITE_P(ChildVisits, SelfplayGumbelBudget,
                         testing::Values(0, 1, 2, 3, 16, 17, 33, 200));

TEST_F(SelfplaySelection, GumbelContinuesWhenAnIntermediateRoundRoundsToZero) {
    setupRoot("7k1/9/9/9/9/9/9/9/K8 w - 1", 1, true);
    auto* Root = Frame->getSearchTree()->getRoot();
    ASSERT_EQ(Root->getNumChildren(), 5);
    Frame->setNodeToEvaluate(Root);
    Frame->setNumSamplingMoves(16);
    Frame->setNumPlayouts(16);
    runToOutput(selfplay::SelfplayPhase::SequentialHalving);
    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
    EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 17u);
}

class SelfplayGumbelTargets : public SelfplaySelection,
                              public testing::WithParamInterface<uint16_t> {};

TEST_P(SelfplayGumbelTargets, SamplesFromTheLegalRootEdges) {
    setupRoot(Countercheck, 1, true);
    expectExpansionWithout("P*5b");
    setEdge("P*6b", 0, 10.0f, Leaf::Evaluated);
    setEdge("3c4b+", 0, 5.0f, Leaf::Evaluated);
    auto* Root = Frame->getSearchTree()->getRoot();
    Frame->setNodeToEvaluate(Root);
    Frame->setNumSamplingMoves(GetParam());
    Frame->setNumPlayouts(GetParam() == 2 ? 2 : 32);
    runToOutput(selfplay::SelfplayPhase::SequentialHalving);
    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
    ASSERT_EQ(Frame->getIsTarget().size(), Root->getNumChildren());
    for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
        auto& Edge = Root->getEdge()[I];
        const auto Move = io::sfen::move16ToSfen(Edge.getMove());
        if (Move == "P*6b" || Move == "3c4b+") {
            EXPECT_TRUE(Frame->getIsTarget()[I]);
            EXPECT_NE(Edge.getTarget(), nullptr);
        }
    }
    EXPECT_EQ(io::sfen::move32ToSfen(Frame->getState()->getLastMove()), "P*6b");
    ASSERT_EQ(Frame->getQValues().size(), 1u);
    EXPECT_FLOAT_EQ(Frame->getQValues().front(), 0.5f);
}

INSTANTIATE_TEST_SUITE_P(TopTwoAndAll, SelfplayGumbelTargets,
                         testing::Values(2, 16));

TEST_F(SelfplaySelection, SingleLegalReplyUsesTheForcedMoveBudget) {
    for (bool Gumbel : {false, true}) {
        SCOPED_TRACE(Gumbel);
        setupRoot(OneReply, 1, Gumbel);
        auto* Root = Frame->getSearchTree()->getRoot();
        ASSERT_EQ(Root->getNumChildren(), 1);
        ASSERT_EQ(Frame->getDidFullSearch().size(), 1u);
        EXPECT_FALSE(Frame->getDidFullSearch().back());
        runToOutput(selfplay::SelfplayPhase::SequentialHalving);
        ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
        EXPECT_EQ(Root->getVisitsAndVirtualLoss(), 1u);
        EXPECT_EQ(io::sfen::move32ToSfen(Frame->getState()->getLastMove()),
                  "3c4b");
        ASSERT_EQ(Frame->getQValues().size(), 1u);
        EXPECT_FLOAT_EQ(Frame->getQValues().front(), 0.375f);
    }
}

TEST_F(SelfplaySelection, TerminalRootDoesNotAppendATeacher) {
    setupFrame("9/7B1/9/6K1k/8P/7G1/9/9/9 w - 320", 1);
    runToOutput(selfplay::SelfplayPhase::RootPreparation);
    ASSERT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
    EXPECT_EQ(Frame->getWinner(), core::Black);
    EXPECT_EQ(Frame->getSearchTree()->getRoot()->getNumChildren(), 0);
    EXPECT_TRUE(Frame->getDidFullSearch().empty());
    EXPECT_TRUE(Frame->getQValues().empty());
    EXPECT_TRUE(Frame->getVValues().empty());
}

TEST_F(SelfplaySelection, EmptyGumbelTargetSetDoesNotAppendATeacher) {
    setupRoot(OneReply, 1, true);
    const auto* Root = Frame->getSearchTree()->getRoot();
    Frame->getIsTarget().assign(Root->getNumChildren(), false);
    runToOutput(selfplay::SelfplayPhase::Transition);
    EXPECT_EQ(Frame->getPhase(), selfplay::SelfplayPhase::Save);
    EXPECT_EQ(Frame->getWinner(), core::White);
    EXPECT_EQ(Frame->getState()->getPly(false), 0);
    EXPECT_TRUE(Frame->getDidFullSearch().empty());
    EXPECT_TRUE(Frame->getQValues().empty());
    EXPECT_TRUE(Frame->getVValues().empty());
}

} // namespace
