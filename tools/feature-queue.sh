#!/bin/bash
# Tests several new features one after another, each behind its own on/off switch in the SAME
# engine binary: the binary with the switch on plays itself with the switch off (tools/sprt.sh,
# 8+0.08, at most 6000 games each).
#
#   tools/feature-queue.sh ENGINE "options already accepted" switch1 [switch2 ...]
#   e.g. tools/feature-queue.sh ./frozen/engine-v7 "" probcut tt_buckets
#
# A feature counts as passed when the test accepts it outright (LLR at the upper bound), or
# reaches the game limit with at least a 95% likelihood of being an improvement (LOS).
# Passed features are switched on for BOTH sides of every later test, so each new feature is
# measured on top of what has already been accepted.
# Use a frozen copy of the engine binary, not the one your build overwrites.
# Results and the running list: data/feature-queue.log.   CONC=24 tools/feature-queue.sh ... sets
# the number of games at once.
cd "$(dirname "$0")/.." || exit 1
BIN=$1; ACC=$2; shift 2
LOG=data/feature-queue.log; mkdir -p data/matches
verdict() {  # prints "pass" or "fail" for data/matches/feature_$1.log
  sed 's/\x1b\[[0-9;]*m//g' data/matches/feature_$1.log | awk '
    /^LLR:/ {llr=$2} /^LOS:/ {los=$2} /^Games:/ {g=$2; sub(",","",g)}
    END { if (llr+0 >= 2.9 || (g+0 >= 5990 && los+0 >= 95)) print "pass"; else print "fail" }'
}
for sw in "$@"; do
  echo "=== $sw: [option.$sw=1 $ACC] against [option.$sw=0 $ACC] started $(date '+%a %H:%M')" >> $LOG
  tools/sprt.sh $BIN $BIN --name feature_$sw --conc ${CONC:-16} --max-games 6000 --adjudicate 1 \
    --new-opts "option.$sw=1 $ACC" --base-opts "option.$sw=0 $ACC" > /dev/null 2>&1
  L=data/matches/feature_$sw.log
  { sed 's/\x1b\[[0-9;]*m//g' $L | grep -E "^(Elo|LOS|Games|Ptnml|LLR)" | tail -5
    echo "time losses: $(grep -c 'loses on time' $L) | crashes/illegal: $(grep -c -i -E 'disconnect|crash|stall|illegal' $L)"; } >> $LOG
  if grep -q -i "doesn't have option" $L; then echo "WARNING: the engine does not announce option $sw, so the switch was never set" >> $LOG; fi
  if [ "$(verdict $sw)" = pass ]; then ACC="$ACC option.$sw=1"; echo "PASSED $sw" >> $LOG; else echo "not passed: $sw" >> $LOG; fi
done
echo "QUEUE DONE $(date '+%a %H:%M') accepted:$ACC" >> $LOG
