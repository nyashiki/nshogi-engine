//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "frame.h"
#include "../globalconfig.h"

#include <nshogi/ml/common.h>
#include <nshogi/ml/math.h>

namespace nshogi {
namespace engine {
namespace selfplay {

Frame::Frame(bool IsGumbel, mcts::GarbageCollector* GC,
             allocator::Allocator* NodeAllocator)
    : IsGumbel_(IsGumbel)
    , Phase(SelfplayPhase::Initialization) {
    setSearchTree(std::make_unique<mcts::Tree>(GC, NodeAllocator, nullptr));
    allocatePolicyArray();
    Noise.resize(600);
}

SelfplayPhase Frame::getPhase() const {
    return Phase;
}

core::State* Frame::getState() {
    return State.get();
}

core::StateConfig* Frame::getStateConfig() {
    return StateConfig.get();
}

mcts::Tree* Frame::getSearchTree() {
    return SearchTree.get();
}

void Frame::setPhase(SelfplayPhase SP) {
    Phase = SP;
}

void Frame::setSearchTree(std::unique_ptr<mcts::Tree>&& Tree) {
    SearchTree = std::move(Tree);
}

void Frame::allocatePolicyArray() {
    LegalPolicyLogits = std::make_unique<float[]>(ml::MoveIndexMax);
}

core::Color Frame::getWinner() const {
    return Winner;
}

bool Frame::getDeclared() const {
    return Declared;
}

void Frame::setState(std::unique_ptr<core::State>&& S) {
    State = std::move(S);
}

void Frame::setConfig(std::unique_ptr<core::StateConfig>&& SC) {
    StateConfig = std::move(SC);
}

void Frame::setWinner(core::Color C) {
    Winner = C;
}

void Frame::setDeclared(bool D) {
    Declared = D;
}

mcts::Node* Frame::getNodeToEvaluate() {
    return NodeToEvaluate;
}

uint16_t Frame::getRootPly() const {
    return RootPly;
}

void Frame::setNodeToEvaluate(mcts::Node* N) {
    NodeToEvaluate = N;
}

void Frame::setRootPly(uint16_t Ply) {
    RootPly = Ply;
}

void Frame::setEvaluationCache(mcts::EvalCache* EC) {
    EvalCache = EC;
}

template <bool Aggregated>
void Frame::setEvaluation(const float* Policy, float WinRate, float DrawRate) {
    const uint16_t NumChildren = NodeToEvaluate->getNumChildren();
    assert(Policy != nullptr || NumChildren == 0);

    for (uint16_t I = 0; I < NumChildren; ++I) {
        if constexpr (Aggregated) {
            LegalPolicyLogits[I] = Policy[I];
        } else {
            const std::size_t MoveIndex =
                ml::getMoveIndex<global_config::ChannelsFirstOutput>(
                    State->getSideToMove(),
                    NodeToEvaluate->getEdge()[I].getMove());
            LegalPolicyLogits[I] = Policy[MoveIndex];
        }
    }

    if constexpr (!Aggregated) {
        if (EvalCache != nullptr && Policy != nullptr) {
            EvalCache->store(State->getHash(), NumChildren,
                             LegalPolicyLogits.get(), WinRate, DrawRate);
        }
    }

    if (!isGumbel() || NodeToEvaluate != SearchTree->getRoot()) {
        if (Policy != nullptr) {
            ml::math::softmax_(LegalPolicyLogits.get(), NumChildren, 1.0f);
        }
    }

    // Add dirichlet noise.
    if (!isGumbel() && NodeToEvaluate == SearchTree->getRoot()) {
        // Enable dirichlet noise addition only when the full search is
        // performed.
        assert(getDidFullSearch().size() > 0);
        if (getDidFullSearch().back()) {
            const double EPS = 0.25;
            // The noise values are raw gamma samples. Normalizing them
            // over the legal moves turns them into a Dirichlet sample.
            double NoiseSum = 0.0;
            for (std::size_t I = 0; I < NumChildren; ++I) {
                NoiseSum += Noise[I];
            }
            if (NoiseSum > 0.0) {
                for (std::size_t I = 0; I < NumChildren; ++I) {
                    LegalPolicyLogits[I] =
                        (float)((1 - EPS) * (double)LegalPolicyLogits[I] +
                                EPS * (Noise[I] / NoiseSum));
                }
            }
        }
    }

    NodeToEvaluate->setEvaluation(LegalPolicyLogits.get(), WinRate, DrawRate);
}

uint64_t Frame::getNumPlayouts() const {
    return NumPlayouts;
}

uint64_t Frame::getSequentialHalvingPlayouts() const {
    return SequentialHalvingPlayouts;
}

uint8_t Frame::getSequentialHalvingCount() const {
    return SequentialHalvingCount;
}

uint16_t Frame::getNumSamplingMoves() const {
    return NumSamplingMoves;
}

std::vector<double>& Frame::getNoise() {
    return Noise;
}

std::vector<bool>& Frame::getIsTarget() {
    return IsTarget;
}

void Frame::setNumPlayouts(uint64_t N) {
    NumPlayouts = N;
}

void Frame::setSequentialHalvingPlayouts(uint64_t N) {
    SequentialHalvingPlayouts = N;
}

void Frame::setSequentialHalvingCount(uint8_t C) {
    SequentialHalvingCount = C;
}

void Frame::setNumSamplingMoves(uint16_t M) {
    NumSamplingMoves = M;
}

void Frame::clearDidFullSearch() {
    DidFullSearch.clear();
}

void Frame::pushDidFullSearch(bool V) {
    DidFullSearch.emplace_back(V);
}

void Frame::popDidFullSearch() {
    DidFullSearch.pop_back();
}

const std::vector<bool>& Frame::getDidFullSearch() const {
    return DidFullSearch;
}

void Frame::clearQValues() {
    QValues.clear();
}

void Frame::pushQValue(float Q) {
    QValues.emplace_back(Q);
}

const std::vector<float>& Frame::getQValues() const {
    return QValues;
}

void Frame::clearVValues() {
    VValues.clear();
}

void Frame::pushVValue(float V) {
    VValues.emplace_back(V);
}

const std::vector<float>& Frame::getVValues() const {
    return VValues;
}

template void Frame::setEvaluation<false>(const float* Policy, float WinRate,
                                          float DrawRate);
template void Frame::setEvaluation<true>(const float* Policy, float WinRate,
                                         float DrawRate);

} // namespace selfplay
} // namespace engine
} // namespace nshogi
