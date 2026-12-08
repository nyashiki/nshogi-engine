//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "evaluationqueue.h"
#include "../globalconfig.h"
#include "feedqueue.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace nshogi {
namespace engine {
namespace mcts {

EvaluationQueue::EvaluationQueue(std::size_t MaxSize, std::size_t ShareAtSize)
    : MaxQueueSize(MaxSize)
    , SharingThreshold(ShareAtSize)
    , IsOpen(false)
    , Pending(ShareAtSize > 0
                  ? std::bit_ceil(std::clamp<std::size_t>(MaxSize, 1, 65536))
                  : 0) {
}

EvaluationQueue::PendingEvaluation& EvaluationQueue::pending(uint64_t Hash) {
    return Pending[(Hash ^ (Hash >> 32)) & (Pending.size() - 1)];
}

bool EvaluationQueue::PendingEvaluation::matches(
    uint64_t Key, const global_config::FeatureType& Input,
    const Node* Other) const {
    if (First == nullptr || Hash != Key ||
        First->getNumChildren() != Other->getNumChildren() ||
        std::memcmp(Features, Input.data(),
                    Input.size() * sizeof(ml::FeatureBitboard)) != 0) {
        return false;
    }
    // The shared policy is indexed in the first node's legal-move order.
    const auto* FirstEdges = First->getEdge().get();
    return First->getNumChildren() == 0 ||
           std::equal(FirstEdges, FirstEdges + First->getNumChildren(),
                      Other->getEdge().get(), [](const Edge& A, const Edge& B) {
                          return A.getMove() == B.getMove();
                      });
}

bool EvaluationQueue::isOpen() const {
    std::lock_guard<std::mutex> Lock(Mutex);
    return IsOpen;
}

void EvaluationQueue::open() {
    std::lock_guard<std::mutex> Lock(Mutex);
    IsOpen = true;
}

void EvaluationQueue::close() {
    {
        std::lock_guard<std::mutex> Lock(Mutex);
        IsOpen = false;
    }
    CV.notify_all();
}

std::size_t EvaluationQueue::count() const {
    std::lock_guard<std::mutex> Lock(Mutex);
    return Queue.size();
}

bool EvaluationQueue::add(const core::State& State,
                          const core::StateConfig& Config, Node* N) {
    global_config::FeatureType FSC(State, Config);
    const uint64_t Hash = State.getHash();

    {
        std::unique_lock<std::mutex> Lock(Mutex);

        PendingEvaluation* Slot = nullptr;
        while (IsOpen) {
            // A duplicate takes no space in the inference queue, including
            // when the next distinct request would have to wait for space.
            if (!Pending.empty() &&
                (NumTracked != 0 || Queue.size() + 1 >= SharingThreshold)) {
                Slot = &pending(Hash);
            }
            if (Slot != nullptr && NumFollowers < MaxQueueSize &&
                Slot->matches(Hash, FSC, N)) {
                Slot->Followers.push_back(N);
                ++NumFollowers;
                return true;
            }
            if (Queue.size() < MaxQueueSize) {
                break;
            }
            CV.wait(Lock);
        }
        if (!IsOpen) {
            return false;
        }
        Queue.emplace(State.getSideToMove(), N, std::move(FSC), Hash);
        if (Slot != nullptr && Slot->First == nullptr &&
            Queue.size() >= SharingThreshold) {
            Slot->Hash = Hash;
            Slot->First = N;
            Slot->Features = std::get<2>(Queue.back()).data();
            ++NumTracked;
        }
    }

    // Wake up an evaluation worker waiting on an empty queue. A waiter
    // blocked in add() (full queue) and a waiter blocked in
    // waitForElements() (empty queue) can never coexist, so notifying
    // just one waiter here cannot starve the other kind.
    CV.notify_one();
    return true;
}

bool EvaluationQueue::waitForElements(std::chrono::microseconds Timeout) {
    std::unique_lock<std::mutex> Lock(Mutex);
    CV.wait_for(Lock, Timeout, [this]() { return !Queue.empty() || !IsOpen; });
    return !Queue.empty();
}

auto EvaluationQueue::get(std::size_t NumElements, bool* HasPending)
    -> std::tuple<std::vector<core::Color>, std::vector<Node*>,
                  std::vector<global_config::FeatureType>,
                  std::vector<uint64_t>> {
    std::tuple<std::vector<core::Color>, std::vector<Node*>,
               std::vector<global_config::FeatureType>, std::vector<uint64_t>>
        T;

    std::get<0>(T).reserve(NumElements);
    std::get<1>(T).reserve(NumElements);
    std::get<2>(T).reserve(NumElements);
    std::get<3>(T).reserve(NumElements);

    bool Tracked = false;
    {
        std::lock_guard<std::mutex> Lock(Mutex);
        while (!Queue.empty() && NumElements--) {
            auto Element = std::move(Queue.front());
            Queue.pop();

            std::get<0>(T).emplace_back(std::get<0>(Element));
            std::get<1>(T).emplace_back(std::get<1>(Element));
            std::get<2>(T).emplace_back(std::move(std::get<2>(Element)));
            std::get<3>(T).emplace_back(std::get<3>(Element));
            if (NumTracked != 0) {
                auto& Slot = pending(std::get<3>(Element));
                if (Slot.First == std::get<1>(Element)) {
                    Slot.Features = std::get<2>(T).back().data();
                    Tracked = true;
                }
            }
        }
    }

    CV.notify_all();
    if (HasPending != nullptr) {
        *HasPending = Tracked;
    }
    return T;
}

std::size_t EvaluationQueue::finishBatch(Batch& Results) {
    if (Pending.empty()) {
        return 0;
    }
    std::lock_guard<std::mutex> Lock(Mutex);
    std::size_t Count = 0;
    for (std::size_t I = 0; I < Results.size(); ++I) {
        auto& Slot = pending(Results.hash(I));
        if (Slot.First != Results.node(I)) {
            continue;
        }
        if (!Slot.Followers.empty()) {
            Count += Slot.Followers.size();
            Results.takeFollowers(I, Slot.Followers);
        }
        Slot.First = nullptr;
        --NumTracked;
    }
    // Freeing follower capacity can unblock a producer waiting to join a
    // different result, even if no space opened in the inference queue.
    const bool FollowersWereFull = NumFollowers == MaxQueueSize;
    NumFollowers -= Count;
    if (Count != 0 && FollowersWereFull && Queue.size() == MaxQueueSize) {
        CV.notify_all();
    }
    return Count;
}

} // namespace mcts
} // namespace engine
} // namespace nshogi
