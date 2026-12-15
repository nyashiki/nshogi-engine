//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "manager.h"
#include "../io/book.h"
#include "../movelegality.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>

#include <nshogi/core/movegenerator.h>

namespace nshogi {
namespace engine {
namespace mcts {

Manager::Manager(const Context* C, std::shared_ptr<logger::Logger> Logger)
    : PContext(C)
    , PLogger(std::move(Logger))
    , WakeUpSupervisor(false)
    , Status(ManagerStatus::Idle)
    , IsExiting(false) {
    std::thread AllocatorPrepareThread([&]() { setupAllocator(); });
    std::thread GarbageCollectorPrepareThread(
        [&]() { setupGarbageCollector(); });
    AllocatorPrepareThread.join();
    GarbageCollectorPrepareThread.join();

    setupSearchTree();
    setupFeedQueue();
    setupEvalCache(PContext->getEvalCacheMemoryMB());

    setupEvaluationQueue(PContext->getBatchSize(), PContext->getNumGPUs(),
                         PContext->getNumEvaluationThreadsPerGPU());
    setupEvaluationWorkers(PContext->getBatchSize(), PContext->getNumGPUs(),
                           PContext->getNumEvaluationThreadsPerGPU());
    setupFeedWorkers(PContext->getNumFeedThreads());
    setupSearchWorkers(PContext->getNumSearchThreads());
    setupSupervisor();
    setupBook();

    PLogger->setIsNShogiExtensionLogEnabled(
        PContext->isNShogiExtensionLogEnabled());
}

Manager::~Manager() {
    interruptInternal(true);
    {
        std::lock_guard<std::mutex> LockS(MutexSupervisor);
        IsExiting = true;
    }
    CVSupervisor.notify_all();

    Supervisor->join();

    for (auto& EvaluationWorker : EvaluationWorkers) {
        EvaluationWorker.reset(nullptr);
    }
    for (auto& SearchWorker : SearchWorkers) {
        SearchWorker.reset(nullptr);
    }
    for (auto& FeedWorker : FeedWorkers) {
        FeedWorker.reset(nullptr);
    }

    // SearchTree's destructor must be called before
    // GarbageCollector is released. Hence,
    // call the destructor explicitly here.
    SearchTree.reset(nullptr);
}

void Manager::thinkNextMove(const core::State& State,
                            const core::StateConfig& Config, engine::Limit Lim,
                            std::function<void(core::Move32)> Callback,
                            std::function<void(Tree*)> SearchTreeCallback) {

    interruptInternal(true);

    // interruptInternal() requests a stop but does not wait for the previous
    // supervisor task to finish. Its state, callbacks and final status must
    // remain intact until it releases MutexSupervisor.
    {
        std::lock_guard<std::mutex> Lock(MutexSupervisor);
        {
            // Keep the same lock order as doSupervisorWork(). Marking Busy
            // earlier would let the previous task overwrite it with Idle.
            std::lock_guard<std::mutex> StatusLock(MutexStatus);
            Status = ManagerStatus::Busy;
        }
        CurrentState = std::make_unique<core::State>(State.clone());
        ReuseTree = PContext->reuseTree() && StateConfig &&
                    StateConfig->MaxPly == Config.MaxPly &&
                    StateConfig->Rule == Config.Rule &&
                    StateConfig->BlackDrawValue == Config.BlackDrawValue &&
                    StateConfig->WhiteDrawValue == Config.WhiteDrawValue;
        StateConfig = std::make_unique<core::StateConfig>(Config);
        BestMoveCallback = Callback;
        STCallback = SearchTreeCallback;
        PendingLimit = Lim;
        assert(!WakeUpSupervisor);
        WakeUpSupervisor = true;
    }

    // Wake up the supervisor.
    CVSupervisor.notify_one();
}

void Manager::interrupt() {
    interruptInternal(false);
}

void Manager::interruptInternal(bool Internal) {
    std::unique_lock<std::mutex> Lock(MutexStatus);
    CVStatus.wait(Lock, [&]() { return Status != ManagerStatus::Busy; });

    if (Status != ManagerStatus::Idle && Status != ManagerStatus::Stopping) {
        Status = ManagerStatus::Stopping;
        SWorkerMaster->issueStop();
    }
}

void Manager::resetSearchTree() {
    SearchTree->reset();
}

void Manager::reset() {
    interrupt();
    std::lock_guard<std::mutex> Lock(MutexSupervisor);
    // Pondering can keep the workers running after the supervisor returns.
    awaitWorkers();
    resetSearchTree();
    if (ECache != nullptr) {
        ECache->clear();
    }
    // Reclaim the entire previous search budget before accepting the next go.
    GC->await();
    assert(NodeAllocator.getUsed() == 0 && EdgeAllocator.getUsed() == 0);
    std::lock_guard<std::mutex> StatusLock(MutexStatus);
    Status = ManagerStatus::Idle;
}

void Manager::setupAllocator() {
    std::thread NodeAllocatorPrepareThread([&]() {
        NodeAllocator.resize(
            (std::size_t)(0.1 * (double)(PContext->getAvailableMemoryMB() *
                                         1024UL * 1024UL)));
    });

    std::thread EdgeAllocatorPrepareThread([&]() {
        // One shard per allocating thread (search workers plus the
        // manager thread, which expands the root).
        EdgeAllocator.setNumShards(PContext->getNumSearchThreads() + 1);
        EdgeAllocator.resize(
            (std::size_t)(0.9 * (double)(PContext->getAvailableMemoryMB() *
                                         1024UL * 1024UL)));
    });

    NodeAllocatorPrepareThread.join();
    EdgeAllocatorPrepareThread.join();
}

void Manager::setupGarbageCollector() {
    GC = std::make_unique<GarbageCollector>(
        PContext->getNumGarbageCollectorThreads(), &NodeAllocator,
        &EdgeAllocator);
}

void Manager::setupSearchTree() {
    SearchTree =
        std::make_unique<Tree>(GC.get(), &NodeAllocator, PLogger.get());
}

void Manager::setupEvaluationQueue(std::size_t BatchSize, std::size_t NumGPUs,
                                   std::size_t NumEvaluationWorkersPerGPU) {
    // Bound speculative work to one waiting batch per evaluator. Every
    // queued leaf holds virtual losses along its path until the batch is
    // fed, and the queue must drain before bestmove can be sent.
    // Start sharing once two requests per search worker have accumulated.
    const auto ShareAtSize =
        std::min(BatchSize, 2 * PContext->getNumSearchThreads());
    EQueue = std::make_unique<EvaluationQueue>(
        BatchSize * NumGPUs * NumEvaluationWorkersPerGPU,
        ECache != nullptr ? ShareAtSize : 0);
}

void Manager::setupFeedQueue() {
    FQueue = std::make_unique<FeedQueue>();
}

void Manager::setupFeedWorkers(std::size_t NumFeedWorkers) {
    for (std::size_t I = 0; I < NumFeedWorkers; ++I) {
        FeedWorkers.emplace_back(
            std::make_unique<FeedWorker>(PContext, FQueue.get(), ECache.get()));
    }
}

void Manager::setupEvaluationWorkers(std::size_t BatchSize, std::size_t NumGPUs,
                                     std::size_t NumEvaluationWorkersPerGPU) {
    std::size_t ThreadId = 0;
    for (std::size_t I = 0; I < NumGPUs; ++I) {
        for (std::size_t J = 0; J < NumEvaluationWorkersPerGPU; ++J) {
            EvaluationWorkers.emplace_back(std::make_unique<EvaluationWorker>(
                PContext, ThreadId, I, BatchSize, EQueue.get(), FQueue.get(),
                &Stat));
            ++ThreadId;
        }
    }
}

void Manager::setupSearchWorkers(std::size_t NumSearchWorkers) {
    const auto NumSolvers = PContext->getNumCheckmateSearchThreads();
    if (NumSolvers > 0) {
        Mates = std::make_unique<MateSearch>(NumSolvers, &Stat);
    }
    for (std::size_t I = 1; I < NumSearchWorkers; ++I) {
        SearchWorkers.emplace_back(std::make_unique<SearchWorker>(
            Mates.get(), &NodeAllocator, &EdgeAllocator, EQueue.get(),
            ECache.get(), &Stat));
    }
    // IMPORTANT: add SearchWorkerMaster last in SearchWorkers because
    // the master controls when to stop all workers to search, stopWorkers(),
    // after its start(). stopWorkers() must be called after all
    // workers have started searching.
    // By adding the master as the last element
    // in `SearchWorkers`,
    //     for (auto& Worker : SearchWorkers) Worker->start()
    // naturally guarantees the master starts after the others start.
    SWorkerMaster = new SearchWorkerMaster(
        PContext, Mates.get(), &NodeAllocator, &EdgeAllocator, EQueue.get(),
        ECache.get(), &Stat, std::bind(&Manager::searchStopCallback, this),
        PLogger);
    SearchWorkers.emplace_back(SWorkerMaster);
}

void Manager::setupEvalCache(std::size_t EvalCacheMB) {
    if (EvalCacheMB > 0) {
        ECache = std::make_unique<EvalCache>(EvalCacheMB);
    }
}

void Manager::setupSupervisor() {
    Supervisor = std::make_unique<std::thread>([this]() {
        while (true) {
            {
                std::unique_lock<std::mutex> Lock(MutexSupervisor);

                CVSupervisor.wait(
                    Lock, [this]() { return WakeUpSupervisor || IsExiting; });

                if (IsExiting) {
                    break;
                }
            }

            {
                std::lock_guard<std::mutex> Lock(MutexSupervisor);
                doSupervisorWork(true);
                WakeUpSupervisor = false;
            }
        }

        SWorkerMaster->issueStop();

        // Wait for all workers if previous search is running.
        awaitWorkers();
        assert(checkAllVirtualLossIsZero(SearchTree->getRoot()));

        {
            std::lock_guard<std::mutex> Lock(MutexStatus);
            Status = ManagerStatus::Idle;
        }
        CVStatus.notify_all();
    });
}

void Manager::setupBook() {
    if (PContext->isBookEnabled()) {
        PBook = std::make_unique<book::Book>(io::book::load(
            PContext->getBookPath(), io::book::BookFormat::YaneuraOu));
        const std::string Message =
            "Book loaded (size: " + std::to_string(PBook->size()) + ").";
        PLogger->printLog(Message.c_str());
    }
}

void Manager::doSupervisorWork(bool CallCallback) {
    // Wait for all workers if previous search is running.
    awaitWorkers();
    assert(checkAllVirtualLossIsZero(SearchTree->getRoot()));

    // Pondering can outlive the previous supervisor task. Do not change the
    // master's active limit or log viewpoint until its last iteration has
    // finished.
    SWorkerMaster->setLimit(PendingLimit);
    PLogger->setIsInverse(false);

    // Reset statistics.
    Stat.reset();

    // Setup the state to think.
    Node* RootNode = SearchTree->updateRoot(*CurrentState, ReuseTree);

    core::Move32 BestMove = core::Move32::MoveNone();

    // Start thinking.
#ifndef NDEBUG
    assert(!EQueue->isOpen());
    if (EQueue->count() != 0) {
        std::cerr << "[ERROR] EQueue->count() != 0 before search starts ("
                  << EQueue->count() << ")." << std::endl;
    }
    assert(EQueue->count() == 0);
#endif
    EQueue->open();
    FQueue->notifyEvaluationStarts();
    for (const auto& FeedWorker : FeedWorkers) {
        FeedWorker->start();
    }
    for (const auto& EvaluationWorker : EvaluationWorkers) {
        EvaluationWorker->start();
    }
    SWorkerMaster->enableImmediateLog();
    startSearchWorkers(RootNode);

    {
        std::lock_guard<std::mutex> Lock(MutexStatus);
        Status = ManagerStatus::Thinking;
    }
    CVStatus.notify_all();

    core::Move32 BookMove = core::Move32::MoveNone();
    if (PContext->isBookEnabled()) {
        if (PContext->getMaxBookPly() == 0 ||
            CurrentState->getPly() < PContext->getMaxBookPly()) {
            if (PBook != nullptr) {
                const auto RepetitionStatus =
                    CurrentState->getRepetitionStatus();

                const bool UseBook =
                    (RepetitionStatus ==
                     core::RepetitionStatus::NoRepetition) ||
                    (RepetitionStatus == core::RepetitionStatus::Repetition &&
                     PContext->isRepetitionBookAllowed());
                if (UseBook) {
                    const auto BookMoves = PBook->nextMoves(*CurrentState);
                    if (!BookMoves.empty()) {
                        PLogger->printLog("Book move found.");

                        if (BookStrategy == BookStrategyType::Top) {
                            BookMove = CurrentState->getMove32FromMove16(
                                BookMoves.at(0));
                        } else if (BookStrategy == BookStrategyType::Random) {
                            static std::mt19937_64 RandomEngine(
                                std::random_device{}());
                            const auto SampledMove =
                                BookMoves.at(RandomEngine() % BookMoves.size());
                            BookMove =
                                CurrentState->getMove32FromMove16(SampledMove);
                        }

                        stopWorkers();
                    }
                }
            }
        }
    }

    // Await workers until the search stops.
    awaitWorkers();
    assert(checkAllVirtualLossIsZero(SearchTree->getRoot()));

#ifndef NDEBUG
    // Check the virtual loss of the root node is 0.
    if (SearchTree->getRoot() != nullptr) {
        const uint64_t RootVirtualLoss =
            SearchTree->getRoot()->getVisitsAndVirtualLoss() >>
            Node::VirtualLossShift;
        if (RootVirtualLoss != 0) {
            std::cerr << "[ERROR] Root's virtual loss after searching "
                         "check failed. Virtual loss: "
                      << RootVirtualLoss << std::endl;
        }
        assert(EQueue->count() == 0);
        assert(RootVirtualLoss == 0);
    }
#endif
    // Show statistics.
    if (PContext->printStatistics()) {
        PLogger->printStatistics(Stat);
    }

    if (STCallback != nullptr) {
        STCallback(SearchTree.get());
    }

    if (BookMove.isNone()) {
        BestMove = getBestmove(RootNode);
    } else {
        BestMove = BookMove;
    }

    // Update the root node here for the garbage collectors
    // to release the previous root node.
    if (!BestMove.isNone() && !BestMove.isWin()) {
        CurrentState->doMove(BestMove);
        SearchTree->updateRoot(*CurrentState, PContext->reuseTree());
    }

    if (CallCallback) {
        std::lock_guard<std::mutex> Lock(MutexStatus);

        // Start pondering before sending the bestmove
        // not to cause timing issue caused by pondering
        // and a given immediate next thinkNextMove() calling.
        if (Status == ManagerStatus::Thinking &&
            PContext->isPonderingEnabled() && !BestMove.isNone() &&
            !BestMove.isWin() && !checkMemoryBudgetForPondering()) {
            Node* RootNodePondering = SearchTree->getRoot();
            if (!RootNodePondering->isSolved()) {
                Status = ManagerStatus::Pondering;

                SWorkerMaster->setLimit(NoLimit);

                PLogger->setIsInverse(true);

                assert(!EQueue->isOpen());
                assert(EQueue->count() == 0);
                EQueue->open();
                FQueue->notifyEvaluationStarts();
                for (const auto& FeedWorker : FeedWorkers) {
                    FeedWorker->start();
                }
                for (const auto& EvaluationWorker : EvaluationWorkers) {
                    EvaluationWorker->start();
                }
                SWorkerMaster->disableImmediateLog();
                startSearchWorkers(RootNodePondering);
            }
        }

        if (Status != ManagerStatus::Pondering) {
            Status = ManagerStatus::Idle;
        }

        if (BestMoveCallback != nullptr) {
            BestMoveCallback(BestMove);
        }
    }
    CVStatus.notify_all();
}

void Manager::startSearchWorkers(Node* Root) {
    // The master starts last. Count visits made by the other workers while
    // it is starting, but exclude visits inherited from the previous search.
    const uint64_t InitialVisits =
        Root->getVisitsAndVirtualLoss() & Node::VisitMask;
    for (const auto& Worker : SearchWorkers) {
        Worker->updateRoot(*CurrentState, *StateConfig, Root);
        if (Worker.get() == SWorkerMaster) {
            SWorkerMaster->start(InitialVisits);
        } else {
            Worker->start();
        }
    }
}

void Manager::stopWorkers() {
    EQueue->close();
    for (const auto& SearchWorker : SearchWorkers) {
        SearchWorker->stop();
    }
    for (const auto& EvaluationWorker : EvaluationWorkers) {
        EvaluationWorker->stop();
    }
}

void Manager::awaitWorkers() {
    for (const auto& SearchWorker : SearchWorkers) {
        SearchWorker->await();
    }
    // No more submissions. Finish all borrowed nodes before reroot or GC.
    if (Mates != nullptr) {
        Mates->await();
    }
    for (const auto& EvaluationWorker : EvaluationWorkers) {
        EvaluationWorker->await();
    }
    FQueue->notifyEvaluationStops();
    for (const auto& FeedWorker : FeedWorkers) {
        FeedWorker->stop();
    }
    for (const auto& FeedWorker : FeedWorkers) {
        FeedWorker->await();
    }
}

core::Move32 Manager::getBestmove(Node* Root) {
    if ((StateConfig->Rule & core::ER_Declare27) != 0) {
        if (CurrentState->canDeclare()) {
            return core::Move32::MoveWin();
        }
    }

    const auto* BestEdge = Root->mostPromisingEdge();

    if (BestEdge == nullptr) {
        // An immediate stop can finish before the root has been expanded.
        // Return a legal move if one exists, rather than resigning merely
        // because no search result is available yet.
        auto Generated = core::MoveGenerator::generateLegalMoves(*CurrentState);
        const auto Moves = excludePawnDropMate(*CurrentState, Generated);
        return Moves.empty() ? core::Move32::MoveNone() : Moves.front();
    }

    return CurrentState->getMove32FromMove16(BestEdge->getMove());
}

bool Manager::checkMemoryBudgetForPondering() {
    if (Stat.hasAllocationFailure()) {
        PLogger->printLog("Pondering skipped after search allocation failure.");
        return true;
    }
    if (NodeAllocator.getTotal() > 0 &&
        (double)NodeAllocator.getUsed() >
            (double)NodeAllocator.getTotal() * 0.8) {
        PLogger->printLog(
            "Pondering has been skipped due to little memory budget (Node).");
        return true;
    }

    if (EdgeAllocator.getTotal() > 0 &&
        (double)EdgeAllocator.getUsed() >
            (double)EdgeAllocator.getTotal() * 0.8) {
        PLogger->printLog(
            "Pondering has been skipped due to little memory budget (Edge).");
        return true;
    }

    return false;
}

void Manager::searchStopCallback() {
    stopWorkers();
}

bool Manager::checkAllVirtualLossIsZero(Node* Root) const {
    std::queue<Node*> Queue;
    Queue.push(Root);

    while (!Queue.empty()) {
        Node* N = Queue.front();
        Queue.pop();

        if (N == nullptr) {
            continue;
        }

        const uint64_t VirtualLoss =
            N->getVisitsAndVirtualLoss() >> Node::VirtualLossShift;

        if (VirtualLoss != 0) {
            return false;
        }

        const uint16_t NumChildren = N->getNumChildren();

        for (uint16_t I = 0; I < NumChildren; ++I) {
            Edge* E = &N->getEdge()[I];
            Node* Child = E->getTarget();

            if (Child != nullptr) {
                Queue.push(Child);
            }
        }
    }

    return true;
}

} // namespace mcts
} // namespace engine
} // namespace nshogi
