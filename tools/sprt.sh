#!/bin/bash
# Is a new version of the engine stronger than the old one? Played with fastchess, which stops
# by itself as soon as the answer is statistically clear (SPRT) instead of after a fixed
# number of games.
#
#   tools/sprt.sh NEW BASE [--tc 8+0.08] [--elo1 5] [--max-games 20000] [--conc 16] [--name LABEL]
#                 [--hash 64] [--new-net FILE] [--base-net FILE]
#                 [--new-opts "option.x=1 ..."] [--base-opts "..."] [--each-opts "..."] [--adjudicate 1]
#
# NEW and BASE are engine binaries; they may be the same binary with different options
# (--new-opts / --base-opts), which is how a feature behind a switch is tested.
# Result: "LLR" reaching the upper bound = NEW is stronger; the lower bound = it is not
# (by --elo1 Elo). If the game limit comes first, read the Elo and LOS lines.
# --conc: games played at once; use about three quarters of your processor threads.
# --adjudicate 1 ends games early the way Stockfish's own testing does (both engines agree it
# is won by 6 pawns for 3 moves, or level within 0.2 for 8 moves after move 34).
# --new-net / --base-net need the engine to have an "EvalFile" option.
# NOTE: fastchess only passes options that the engine announces in its "uci" reply.
# Openings: the standard UHO set, each played twice with colours swapped.
# Full output: data/matches/LABEL.log, games: data/matches/LABEL.pgn.
cd "$(dirname "$0")/.." || exit 1
ENGINE_ARGS=${ENGINE_ARGS-uci}   # Kiwibirdie is started as "kiwibirdie uci"; set ENGINE_ARGS= (empty) for engines that need no argument
NEW=$1; BASE=$2; shift 2
TC=8+0.08; ELO1=5; MAX=20000; CONC=16; NAME=sprt; NEWNET=; BASENET=; HASH=64; NEWOPTS=; BASEOPTS=; EACHOPTS=; ADJ=
while [ $# -gt 0 ]; do
  case $1 in
    --new-net) NEWNET=$2;; --base-net) BASENET=$2;; --tc) TC=$2;; --elo1) ELO1=$2;;
    --max-games) MAX=$2;; --conc) CONC=$2;; --name) NAME=$2;; --hash) HASH=$2;;
    --new-opts) NEWOPTS=$2;; --base-opts) BASEOPTS=$2;; --each-opts) EACHOPTS=$2;; --adjudicate) ADJ=$2;;
    *) echo "unknown option $1"; exit 1;;
  esac
  shift 2
done
mkdir -p data/matches
ext/fastchess/fastchess \
  -engine cmd=$NEW ${ENGINE_ARGS:+args=$ENGINE_ARGS} name=new ${NEWNET:+option.EvalFile=$NEWNET} $NEWOPTS \
  -engine cmd=$BASE ${ENGINE_ARGS:+args=$ENGINE_ARGS} name=base ${BASENET:+option.EvalFile=$BASENET} $BASEOPTS \
  -each tc=$TC option.Threads=1 option.Hash=$HASH $EACHOPTS \
  $( [ "$ADJ" = 1 ] && echo -resign movecount=3 score=600 -draw movenumber=34 movecount=8 score=20) \
  -openings file=ext/books/UHO_Lichess_4852_v1.epd format=epd order=random \
  -rounds $((MAX / 2)) -repeat -concurrency $CONC -recover \
  -sprt elo0=0 elo1=$ELO1 alpha=0.05 beta=0.05 \
  -ratinginterval 100 -autosaveinterval 0 \
  -pgnout file=data/matches/$NAME.pgn min=true 2>&1 \
  | tee data/matches/$NAME.log | grep --line-buffered -v -E '^(Warning; Bestmove does not match|Info; |Position; |Moves; )'
