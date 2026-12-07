#!/bin/bash
# The outside yardstick: your engine(s) against Stockfish, strength-limited to its maximum
# setting (UCI_Elo 3190). Played with fastchess.
#
#   tools/sfmatch.sh [--st 0.2] [--games 400] [--conc 16] [--name LABEL] [--elo 3190] "label|engine binary|network file|extra options" ...
#
# Every engine listed plays Stockfish (they do not play each other), one thread a side,
# --st seconds a move, the same number of games each. So two versions of your engine can be
# compared by how each does against the same outside opponent. The network file may be left
# empty; extra options are optional, e.g. "New|./myengine||option.myswitch=1".
# A move may overrun --st by up to 0.1 s before it counts as a loss on time (Stockfish answers
# a millisecond or two after the limit, so without this margin it "loses on time").
# --elo: Stockfish's strength setting, 1320 to 3190. Start low for a young engine: the
# comparison is most informative when your engine scores between about 30% and 70%.
# Openings: the standard UHO set, each played twice with colours swapped.
# Full output: data/matches/LABEL.log, games: data/matches/LABEL.pgn.
cd "$(dirname "$0")/.." || exit 1
ENGINE_ARGS=${ENGINE_ARGS-uci}   # Kiwibirdie is started as "kiwibirdie uci"; set ENGINE_ARGS= (empty) for engines that need no argument
ST=0.2; GAMES=400; CONC=16; NAME=sfmatch; ELO=3190
while [ $# -gt 0 ]; do
  case $1 in
    --st) ST=$2; shift 2;; --games) GAMES=$2; shift 2;; --conc) CONC=$2; shift 2;; --name) NAME=$2; shift 2;; --elo) ELO=$2; shift 2;;
    *) break;;
  esac
done
[ $# -gt 0 ] || { echo "usage: sfmatch.sh [options] \"label|binary|net|extra options\" ..."; exit 1; }
ENGINES=()
for spec in "$@"; do
  IFS='|' read -r label bin net extra <<< "$spec"
  ENGINES+=(-engine cmd=$bin ${ENGINE_ARGS:+args=$ENGINE_ARGS} name=$label ${net:+option.EvalFile=$net} $extra)
done
mkdir -p data/matches
ext/fastchess/fastchess \
  -engine cmd=ext/stockfish/stockfish name=Stockfish$ELO option.UCI_LimitStrength=true option.UCI_Elo=$ELO \
  "${ENGINES[@]}" \
  -each st=$ST timemargin=100 option.Threads=1 option.Hash=64 \
  -tournament gauntlet -seeds 1 \
  -openings file=ext/books/UHO_Lichess_4852_v1.epd format=epd order=random \
  -rounds $((GAMES / 2)) -repeat -concurrency $CONC -recover \
  -ratinginterval 100 -autosaveinterval 0 \
  -pgnout file=data/matches/$NAME.pgn min=true 2>&1 \
  | tee data/matches/$NAME.log | grep --line-buffered -v -E '^(Warning; Bestmove does not match|Info; |Position; |Moves; )'
