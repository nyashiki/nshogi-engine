//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "tree.h"
#include "garbagecollector.h"
#include <cstdint>
#include <memory>
#include <nshogi/io/sfen.h>

namespace nshogi {
namespace engine {
namespace mcts {

Tree::Tree(GarbageCollector* GCollector, allocator::Allocator* NodeAllocator,
           logger::Logger* Logger)
    : GC(GCollector)
    , NA(NodeAllocator)
    , PLogger(Logger) {
}

Tree::~Tree() {
    GC->addGarbage(std::move(Root));
}

Node* Tree::updateRoot(const nshogi::core::State& State, bool ReUse) {
    if (Root == nullptr || !ReUse) {
        return createNewRoot(State);
    }

    if (!RootState->getInitialPosition().equals(State.getInitialPosition())) {
        return createNewRoot(State);
    }

    // History indices are relative to the initial position, excluding the
    // SFEN ply offset. A shorter history cannot extend the current root.
    const uint16_t RootPly = RootState->getPly(false);
    const uint16_t StatePly = State.getPly(false);
    // The same board and history with a different SFEN offset has different
    // NN progress features and a different distance to the draw limit.
    if (StatePly < RootPly ||
        State.getPly() - StatePly != RootState->getPly() - RootPly) {
        return createNewRoot(State);
    }

    uint16_t Ply = 0;

    for (; Ply < RootPly; ++Ply) {
        if (RootState->getHistoryMove(Ply) != State.getHistoryMove(Ply)) {
            return createNewRoot(State);
        }
    }

    std::vector<Pointer<Node>> Garbages;
    for (; Ply < StatePly; ++Ply) {
        const auto Move = State.getHistoryMove(Ply);
        const auto Move16 = core::Move16(Move);

        bool IsFound = false;

        for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
            Edge* E = &Root->getEdge()[I];

            if (E->getMove() == Move16) {
                IsFound = true;
                Pointer<Node> NextRoot = std::move(E->getTargetWithOwner());

                if (NextRoot == nullptr) {
                    GC->addGarbages(std::move(Garbages));
                    return createNewRoot(State);
                }

                NextRoot->resetParent(nullptr);
                Garbages.emplace_back(std::move(Root));

                Root = std::move(NextRoot);
                RootState->doMove(Move);
                break;
            }
        }

        if (!IsFound || Root == nullptr) {
            GC->addGarbages(std::move(Garbages));
            return createNewRoot(State);
        }
    }

    if (PLogger != nullptr) {
        PLogger->printLog("Existing node has been found.");
    }

    if (Root->getRepetitionStatus() != core::RepetitionStatus::NoRepetition) {
        if (PLogger != nullptr) {
            PLogger->printLog("But it has repetition so create a new one.");
        }
        GC->addGarbages(std::move(Garbages));
        return createNewRoot(State);
    }

    assert(Root->getParent() == nullptr);
    GC->addGarbages(std::move(Garbages));
    return Root.get();
}

Node* Tree::getRoot() {
    return Root.get();
}

const core::State* Tree::getRootState() const {
    return RootState.get();
}

void Tree::reset() {
    GC->addGarbage(std::move(Root));
    RootState.reset();
}

Node* Tree::createNewRoot(const nshogi::core::State& State) {
    if (PLogger != nullptr) {
        PLogger->printLog("Creating a new root.");
    }

    Pointer<Node> NewRoot;
    if (NewRoot.malloc(NA, nullptr) != nullptr) {
        GC->addGarbage(std::move(Root));
        Root = std::move(NewRoot);
    } else if (Root != nullptr) {
        // The chosen move may have no child when the node pool is full.
        GC->recycleRoot(Root.get());
    } else {
        throw std::runtime_error("Failed to allocate a root node.");
    }

    if (PLogger != nullptr) {
        PLogger->printLog("New root is ready.");
    }

    RootState = std::make_unique<core::State>(State.clone());

    if (RootState == nullptr) {
        throw std::runtime_error("Failed to allocate a root state.");
    }

    if (PLogger != nullptr) {
        PLogger->printLog("RootState is set.");
    }

    return Root.get();
}

} // namespace mcts
} // namespace engine
} // namespace nshogi
