//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "usilogger.h"
#include "../math/score.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <mutex>

#include <nshogi/io/sfen.h>

namespace nshogi {
namespace engine {
namespace protocol {
namespace usi {

USILogger::USILogger() {
    IsInverse = false;
}

void USILogger::printPVLog(const logger::PVLog& Log) const {
    std::lock_guard<std::mutex> Lock(Mtx);

    std::cout << "info depth " << Log.PV.size() << " time "
              << Log.ElapsedMilliSeconds;

    if (Log.SolvedGameEndPly != 0) {
        const int32_t Mate =
            IsInverse ? -Log.SolvedGameEndPly : Log.SolvedGameEndPly;
        std::cout << " score mate " << Mate;
    } else {
        int32_t Score = getScoreFromExpectedScore(Log.ExpectedScore,
                                                  Log.DrawRate, Log.DrawValue);
        if (IsInverse) {
            Score = -Score;
        }
        std::cout << " score cp " << Score;
    }

    std::cout << " nodes " << Log.NumNodes << " nps " << Log.NodesPerSecond
              << " hashfull " << Log.HashFullPerMille << " pv";

    for (const auto& Move : Log.PV) {
        std::cout << " " << io::sfen::move16ToSfen(Move);
    }

    std::cout << std::endl;

    if (IsNShogiExtensionEnabled) {
        const double WinRate = std::clamp(
            Log.ExpectedScore - 0.5 * Log.DrawRate, 0.0, 1.0 - Log.DrawRate);
        const double BlackWinRate = (Log.CurrentSideToMove == core::Black)
                                        ? WinRate
                                        : (1.0 - Log.DrawRate - WinRate);
        const double WhiteWinRate = 1.0 - Log.DrawRate - BlackWinRate;
        std::cout << "info nshogiext black_win_rate " << BlackWinRate
                  << " draw_rate " << Log.DrawRate << " white_win_rate "
                  << WhiteWinRate << std::endl;
    }
}

void USILogger::printBestMove(core::Move32 Move) const {
    std::lock_guard<std::mutex> Lock(Mtx);
    std::cout << "bestmove " << nshogi::io::sfen::move32ToSfen(Move)
              << std::endl;
}

void USILogger::printLog(const char* Message) const {
    std::lock_guard<std::mutex> Lock(Mtx);
    std::cout << "info string " << Message << std::endl;
}

void USILogger::printStatistics(const mcts::Statistics& Statistics) const {
    const double BatchSizeAveraged =
        (Statistics.evaluationCount() == 0)
            ? 0.0
            : ((double)Statistics.batchSizeAccumulated() /
               (double)Statistics.evaluationCount());

    const double SolverElapsedAveraged =
        (Statistics.numSolverWorked() == 0)
            ? 0.0
            : ((double)Statistics.solverElapsedAccumulated() /
               (double)Statistics.numSolverWorked());

    std::lock_guard<std::mutex> Lock(Mtx);
    std::cout << "==================== STATISTICS ===================="
              << std::endl;

    std::cout << "[SearchWorker]" << std::endl;
    std::printf("%-36s %" PRIu64 "\n",
                "numNullLeaf():", Statistics.numNullLeaf());
    std::printf("%-36s %" PRIu64 "\n",
                "numNonLeaf():", Statistics.numNonLeaf());
    std::printf("%-36s %" PRIu64 "\n",
                "numRepetition():", Statistics.numRepetition());
    std::printf("%-36s %" PRIu64 "\n",
                "numCheckmate():", Statistics.numCheckmate());
    std::printf("%-36s %" PRIu64 "\n", "numFailedToAllocateNode():",
                Statistics.numFailedToAllocateNode());
    std::printf("%-36s %" PRIu64 "\n", "numFailedToAllocateEdge():",
                Statistics.numFailedToAllocateEdge());
    std::printf("%-36s %" PRIu64 "\n", "numConflictNodeAllocation():",
                Statistics.numConflictNodeAllocation());
    std::printf("%-36s %" PRIu64 "\n", "numSpeculativeFailedEdge():",
                Statistics.numSpeculativeFailedEdge());
    std::printf("%-36s %" PRIu64 "\n", "numTooManyVirtualLossEdge():",
                Statistics.numTooManyVirtualLossEdge());
    std::printf("%-36s %" PRIu64 "\n", "numBeingExtractedChildren():",
                Statistics.numBeingExtractedChildren());
    std::printf("%-36s %" PRIu64 "\n", "numUCBSelectionFailedEdge():",
                Statistics.numUCBSelectionFailedEdge());
    std::printf("%-36s %" PRIu64 "\n",
                "numNullUCBMaxEdge():", Statistics.numNullUCBMaxEdge());
    std::printf("%-36s %" PRIu64 "\n",
                "numCanDeclare():", Statistics.numCanDeclare());
    std::printf("%-36s %" PRIu64 "\n",
                "numOverMaxPly():", Statistics.numOverMaxPly());
    std::printf("%-36s %" PRIu64 "\n", "numFailedToAddEvaluationQueue():",
                Statistics.numFailedToAddEvaluationQueue());
    std::printf("%-36s %" PRIu64 "\n",
                "numCacheHit():", Statistics.numCacheHit());
    std::printf("%-36s %" PRIu64 "\n",
                "numPendingCacheHit():", Statistics.numPendingCacheHit());

    std::cout << "[EvaluationWorker]" << std::endl;
    std::printf("%-36s %" PRIu64 "\n",
                "evaluationCount():", Statistics.evaluationCount());
    std::printf("%-36s %" PRIu64 "\n",
                "batchSizeAccumulated():", Statistics.batchSizeAccumulated());
    std::printf("%-36s %f\n", "batchSizeAveraged:", BatchSizeAveraged);

    std::cout << "[CheckmateWorker]" << std::endl;
    std::printf("%-36s %" PRIu64 "\n",
                "numSolverWorked():", Statistics.numSolverWorked());
    std::printf("%-36s %" PRIu64 "\n",
                "solverElapsedMax():", Statistics.solverElapsedMax());
    std::printf("%-36s %f\n", "SolverElapsedAveraged:", SolverElapsedAveraged);

    std::cout << "===================================================="
              << std::endl;
}

void USILogger::setIsInverse(bool Value) {
    std::lock_guard<std::mutex> Lock(Mtx);
    IsInverse = Value;
}

int32_t USILogger::getScoreFromExpectedScore(double ExpectedScore,
                                             double DrawRate,
                                             double DrawValue) const {
    const double PonanzaConstant = 600;

    const double WinRateConsideringDraw =
        math::score::withDrawValue(ExpectedScore, DrawRate, DrawValue);
    if (WinRateConsideringDraw <= 0.0) {
        return -9999;
    }
    if (WinRateConsideringDraw >= 1.0) {
        return 9999;
    }

    return (int32_t)(-PonanzaConstant *
                     std::log(1.0 / WinRateConsideringDraw - 1.0));
}

} // namespace usi
} // namespace protocol
} // namespace engine
} // namespace nshogi
