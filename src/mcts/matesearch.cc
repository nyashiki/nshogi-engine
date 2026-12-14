//
// Copyright (c) 2026 @nyashiki
//
// SPDX-License-Identifier: MIT
//

#include "matesearch.h"

#include <chrono>
#include <nshogi/core/movegenerator.h>
#include <nshogi/solver/dfpn.h>

namespace nshogi::engine::mcts {

MateSearch::MateSearch(std::size_t NumThreads, Statistics* S)
    : Stat(S)
    , Width(NumThreads) {
    assert(Width > 0);
    for (std::size_t I = 0; I < Width; ++I) {
        Threads.emplace_back(&MateSearch::run, this);
    }
}

MateSearch::~MateSearch() {
    await();
    {
        std::lock_guard Lock(Mutex);
        Exiting = true;
    }
    Ready.notify_all();
    for (auto& T : Threads) {
        T.join();
    }
}

void MateSearch::submit(Node* N, const core::State& State, uint16_t MaxPly,
                        uint64_t Visits) {
    // Reserve capacity for revisits, then for popular lines. Under load an
    // unclaimed node can be offered again as it gains visits. FIFO bounds
    // the delay even if a low-priority leaf becomes the PV while waiting.
    if (!N->needsMateSearch()) {
        return;
    }
    const bool Root = N->getParent() == nullptr;
    const auto Limit = Width * (Visits >= 32 ? 3 : Visits >= 4 ? 2 : 1);
    if ((!Root && Waiting.load(std::memory_order_relaxed) >= Limit) ||
        State.getPly() >= MaxPly) {
        return;
    }
    if (!N->tryStartMateSearch()) {
        return;
    }
    // Quiet positions are common early in a game. Rule them out before
    // copying history or waking a solver. The generator matches DFPN.
    if (core::MoveGenerator::generateLegalCheckMoves<true>(State).size() == 0) {
        N->setSolverResult(core::Move16::MoveInvalid());
        return;
    }
    {
        std::lock_guard Lock(Mutex);
        if (!Root && Queue.size() >= Limit) {
            // A different producer filled the queue in the meantime.
            N->setSolverResult(core::Move16::MoveNone());
            return;
        }
        const auto Depth = std::min<uint64_t>(64, MaxPly - State.getPly());
        Queue.push_back({N, State.clone(), Depth});
        Waiting.store(Queue.size(), std::memory_order_relaxed);
    }
    Ready.notify_one();
}

void MateSearch::await() {
    std::unique_lock Lock(Mutex);
    Idle.wait(Lock, [&] { return Queue.empty() && Active == 0; });
}

void MateSearch::run() {
    solver::dfpn::Solver Solver(64);
    std::unique_lock Lock(Mutex);
    for (;;) {
        Ready.wait(Lock, [&] { return !Queue.empty() || Exiting; });
        if (Exiting) {
            return;
        }
        auto Task = std::move(Queue.front());
        Queue.pop_front();
        Waiting.store(Queue.size(), std::memory_order_relaxed);
        ++Active;
        Lock.unlock();

        const auto Start = std::chrono::steady_clock::now();
        auto* N = Task.Target;
        const auto Budget = N->getParent() == nullptr ? 10000U : 1000U;
        const auto PV = Solver.solveWithPV(&Task.State, Budget, Task.MaxDepth);
        const auto Elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - Start);
        Stat->incrementNumSolverWorked();
        Stat->updateSolverElapsed(static_cast<uint64_t>(Elapsed.count()));

        if (PV.empty()) {
            N->setSolverResult(core::Move16::MoveInvalid());
        } else {
            // Readers can stop immediately upon seeing the solved distance.
            N->setSolverResult(core::Move16(PV.front()));
            N->setPlyToTerminalSolved(static_cast<int16_t>(PV.size()));
        }

        Lock.lock();
        if (--Active == 0 && Queue.empty()) {
            Idle.notify_all();
        }
    }
}

} // namespace nshogi::engine::mcts
