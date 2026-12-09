//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "feedworker.h"

#include "../math/math.h"
#include <nshogi/ml/math.h>

namespace nshogi {
namespace engine {
namespace mcts {

FeedWorker::FeedWorker(const Context* C, FeedQueue* FQueue, EvalCache* EC)
    : worker::Worker(true)
    , PContext(C)
    , Queue(FQueue)
    , ECache(EC) {

    spawnThread();
}

bool FeedWorker::doTask() {
    std::unique_ptr<Batch>&& B = Queue->get();

    if (B == nullptr) {
        return false;
    }

    if (PContext->isNaNFallbackEnabled()) {
        feedResults<true>(*B);
    } else {
        feedResults<false>(*B);
    }

    return true;
}

template <bool NaNFallbackEnabled>
void FeedWorker::feedResults(Batch& B) {
    // Release every search path in the completed inference batch before
    // spending time on cache allocations or evictions.
    for (std::size_t I = 0; I < B.size(); ++I) {
        const bool Cacheable = feedResult<NaNFallbackEnabled>(
            B.node(I), B.followers(I), B.legalPolicy(I), B.winRate(I),
            B.drawRate(I));
        if constexpr (NaNFallbackEnabled) {
            if (!Cacheable) {
                B.excludeFromCache(I);
            }
        }
    }
    if (ECache != nullptr) {
        for (std::size_t I = 0; I < B.size(); ++I) {
            if constexpr (NaNFallbackEnabled) {
                if (B.node(I) == nullptr) {
                    continue;
                }
            }
            ECache->store(B.hash(I), B.numLegalMoves(I), B.legalPolicy(I),
                          B.winRate(I), B.drawRate(I));
        }
    }
}

template <bool NaNFallbackEnabled>
bool FeedWorker::feedResult(Node* First, std::span<Node* const> Followers,
                            float* LegalPolicy, float WinRate, float DrawRate) {
    const bool InvalidWin = NaNFallbackEnabled && math::isnan_(WinRate);
    const bool InvalidDraw = NaNFallbackEnabled && math::isnan_(DrawRate);
    bool NaNFound = InvalidWin || InvalidDraw;
    const uint16_t NumChildren = First->getNumChildren();
    if (NumChildren == 1) {
        LegalPolicy[0] = 1.0f;
    } else {
        // LegalPolicy holds the logits of the legal moves in the edge
        // order, gathered by the evaluation worker; turn them into
        // probabilities in place.
        if constexpr (NaNFallbackEnabled) {
            for (uint16_t I = 0; I < NumChildren; ++I) {
                if (math::isnan_(LegalPolicy[I])) {
                    NaNFound = true;
                    for (uint16_t J = 0; J < NumChildren; ++J) {
                        LegalPolicy[J] = 1.0f;
                    }
                    break;
                }
            }
        }
        ml::math::softmax_(LegalPolicy, NumChildren, 1.0f);
    }

    const auto Publish = [&](Node* N, float Win, float Draw) {
        if constexpr (NaNFallbackEnabled) {
            if (InvalidWin || InvalidDraw) {
                double ParentExpectedScore = 0.5;
                double ParentDrawRate = 0.0;
                const Node* Parent = N->getParent();
                if (Parent != nullptr) {
                    const auto Stats = Parent->getSearchStats();
                    if (Stats.Visits > 0) {
                        ParentExpectedScore =
                            Stats.ExpectedScoreSum / (double)Stats.Visits;
                        ParentDrawRate = std::clamp(
                            Stats.DrawSum / (double)Stats.Visits, 0.0, 1.0);
                    }
                }
                if (InvalidWin) {
                    // updateAncestors() expects a conditional win rate and will
                    // convert it to a neutral score exactly once.
                    Win =
                        (float)(1.0 - math::score::toConditionalWinRate(
                                          ParentExpectedScore, ParentDrawRate));
                }
                if (InvalidDraw) {
                    Draw = (float)ParentDrawRate;
                }
            }
        }

#ifndef NDEBUG
        if (Win < 0.0f || Win > 1.0f) {
            std::cerr << "Warning: WinRate is out of range: " << Win
                      << std::endl;
            std::abort();
        }
        if (Draw < 0.0f || Draw > 1.0f) {
            std::cerr << "Warning: DrawRate is out of range: " << Draw
                      << std::endl;
            std::abort();
        }
#endif

        N->setEvaluation(LegalPolicy, Win, Draw);
        if (NumChildren > 1) {
            N->sort();
        }
        N->updateAncestors(Win, Draw);
    };
    Publish(First, WinRate, DrawRate);
    for (auto* N : Followers) {
        Publish(N, WinRate, DrawRate);
    }
    return !NaNFound;
}

} // namespace mcts
} // namespace engine
} // namespace nshogi
