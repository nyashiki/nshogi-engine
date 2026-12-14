//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "garbagecollector.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>

namespace nshogi {
namespace engine {
namespace mcts {

GarbageCollector::GarbageCollector(std::size_t NumWorkers,
                                   allocator::Allocator* NodeAllocator,
                                   allocator::Allocator* EdgeAllocator)
    : NA(NodeAllocator)
    , EA(EdgeAllocator) {
    if (NumWorkers <= 0) {
        std::cerr << "NumWorkers must be greater or equal than 1." << std::endl;
        std::exit(1);
    }

    ToExit = false;

    std::lock_guard<std::mutex> Lock(Mtx);
    for (std::size_t I = 0; I < NumWorkers; ++I) {
        Workers.emplace_back(&GarbageCollector::mainLoop, this);
    }
}

GarbageCollector::~GarbageCollector() {
    {
        std::lock_guard<std::mutex> Lock(Mtx);
        ToExit = true;
    }
    Cv.notify_all();

    for (auto& Worker : Workers) {
        Worker.join();
    }
}

void GarbageCollector::addGarbage(Pointer<Node>&& Node) {
    {
        std::lock_guard<std::mutex> Lock(Mtx);
        Garbages.push(std::move(Node));
    }
    Cv.notify_one();
}

void GarbageCollector::addGarbages(std::vector<Pointer<Node>>&& Nodes) {
    {
        std::lock_guard<std::mutex> Lock(Mtx);
        for (auto&& Node : Nodes) {
            Garbages.push(std::move(Node));
        }
    }
    Cv.notify_all();
}

void GarbageCollector::recycleRoot(Node* Root) {
    std::vector<Pointer<Node>> Children;
    for (uint16_t I = 0; I < Root->getNumChildren(); ++I) {
        Children.emplace_back(Root->getEdge()[I].getTargetWithOwner());
    }
    addGarbages(std::move(Children));
    Root->releaseEdges(EA);
    std::destroy_at(Root);
    std::construct_at(Root, nullptr);
}

void GarbageCollector::await() {
    std::unique_lock<std::mutex> Lock(Mtx);
    IdleCv.wait(Lock, [this] { return Garbages.empty() && ActiveWorkers == 0; });
}

void GarbageCollector::mainLoop() {
    std::unique_lock<std::mutex> Lock(Mtx);
    while (true) {
        std::queue<Pointer<Node>> NodesToProcess;

        Cv.wait(Lock, [&] { return !Garbages.empty() || ToExit; });
        if (Garbages.empty() && ToExit) {
            break;
        }
        Garbages.swap(NodesToProcess);
        ++ActiveWorkers;
        Lock.unlock();

        while (!NodesToProcess.empty()) {
            auto NodeToProcess = std::move(NodesToProcess.front());
            NodesToProcess.pop();

            if (NodeToProcess == nullptr) {
                continue;
            }

            const uint16_t NumChildren = NodeToProcess->getNumChildren();
            // Most moves were never expanded. Only published children need
            // to be visited, even when there are holes in the expanded range.
            const auto End = NodeToProcess->getExpandedEnd();
            for (uint16_t I = 0; I < End; ++I) {
                auto& E = NodeToProcess->getEdge()[I];
                if (E.getTarget() != nullptr) {
                    NodesToProcess.push(E.getTargetWithOwner());
                }
            }

            NodeToProcess->getEdge().destroy(EA, NumChildren);
            NodeToProcess.destroy(NA, 1);
        }

        Lock.lock();
        if (--ActiveWorkers == 0 && Garbages.empty()) {
            IdleCv.notify_all();
        }
    }
}

} // namespace mcts
} // namespace engine
} // namespace nshogi
