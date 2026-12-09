//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_MOVELEGALITY_H
#define NSHOGI_ENGINE_MOVELEGALITY_H

#include <algorithm>
#include <nshogi/core/movegenerator.h>
#include <span>

namespace nshogi::engine {

inline core::Square checkingPawnDropSquare(const core::State& State) {
    const auto Side = State.getSideToMove();
    return State.getKingSquare(~Side) +
           (Side == core::Black ? core::South : core::North);
}

inline bool isPawnDropMate(core::State& State, core::Move32 Move) {
    if (!Move.drop() || Move.pieceType() != core::PTK_Pawn ||
        Move.to() != checkingPawnDropSquare(State)) {
        return false;
    }
    State.doMove(Move);
    // An adjacent pawn check can only be evaded by a king move or a capture.
    const bool Mate =
        State.isInCheck() &&
        core::MoveGenerator::generateLegalMoves<false>(State).size() == 0;
    State.undoMove();
    return Mate;
}

// The move generator can include one illegal checking pawn drop. Keep the
// order of all other moves, since cached policies use that order.
inline std::span<const core::Move32>
excludePawnDropMate(core::State& State, core::MoveList& Moves) {
    const auto& Position = State.getPosition();
    if (Position.getStandCount(Position.sideToMove(), core::PTK_Pawn) == 0) {
        return Moves;
    }
    const auto Square = checkingPawnDropSquare(State);
    if (!core::checkRange(Square) ||
        Position.pieceOn(Square) != core::PK_Empty) {
        return Moves;
    }
    const auto It =
        std::find_if(Moves.begin(), Moves.end(), [Square](core::Move32 M) {
            return M.to() == Square && M.drop() &&
                   M.pieceType() == core::PTK_Pawn;
        });
    if (It == Moves.end() || !isPawnDropMate(State, *It)) {
        return Moves;
    }
    return {Moves.begin(), std::move(It + 1, Moves.end(), It)};
}

} // namespace nshogi::engine

#endif // #ifndef NSHOGI_ENGINE_MOVELEGALITY_H
