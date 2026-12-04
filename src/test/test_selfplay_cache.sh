#!/bin/sh
set -eu

selfplay=$1
positions=$(dirname "$0")/data/startpos-children.sfen
scratch=$(mktemp -d "${TMPDIR:-/tmp}/nshogi-selfplay-cache.XXXXXXXX")
trap 'rm -rf "$scratch"' EXIT

# Every opening move ends the game, so one frame repeatedly evaluates the
# initial position with no intervening positions to evict it from the cache.
"$selfplay" --evaluation-cache-memory-size 0 --memory-size 16 \
    --num-search-workers 1 --num-evaluation-workers-per-gpu 1 \
    --frame-pool-size 1 --batch-size 1 --num-playouts 1 \
    --num-selfplay-games 4 --full-search-ratio 1 \
    --taboo-positions "$positions" --out "$scratch/games.bin" > "$scratch/cli.log"
test -s "$scratch/games.bin"

awk '
    /Results:/ { getline; games = $1 + $3 + $5 }
    /Evaluation cache hit ratio:/ { ratio = $NF }
    END {
        if (games < 2 || ratio !~ /^0([.]0+)?%$/) {
            print "Expected repeated games with no cache hits, got " games " games and " ratio " hits"
            exit 1
        }
    }
' "$scratch/cli.log"
