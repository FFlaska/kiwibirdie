#!/bin/bash
# Downloads training data: positions from Leela Chess Zero's self-play games ("test80"), in the
# packed format Stockfish's own trainer uses, from the public collections at
# https://huggingface.co/linrock . Then mixes the months into one file with
# tools/interleave_binpacks.py (from the Stockfish project), so that training sees them shuffled.
#
#   tools/get-data.sh year1     July 2023 - June 2024      about 95 GB to download, 118 GB unpacked
#   tools/get-data.sh year2     July 2022 - June 2023      about 134 GB to download, 152 GB unpacked
#                               (without October 2022, which is only published unfiltered)
#   tools/get-data.sh both      both of the above, mixed into one file (about 270 GB)
#
# Result: data/binpack/year1.binpack, year2.binpack or twoyears.binpack. Needs zstd.
# Have twice the final size free while it runs. Finished months are skipped on a re-run.
cd "$(dirname "$0")/.." || exit 1
WHAT=${1:-year1}
Y1="test80-2023/test80-2023-07-jul-2tb7p.min-v2.v6.binpack.zst
test80-2023/test80-2023-08-aug-2tb7p.v6.min.binpack.zst
test80-2023/test80-2023-09-sep-2tb7p.min-v2.v6.binpack.zst
test80-2023/test80-2023-10-oct-2tb7p.min-v2.v6.binpack.zst
test80-2023/test80-2023-11-nov-2tb7p.min-v2.v6.binpack.zst
test80-2023/test80-2023-12-dec-2tb7p.min-v2.v6.binpack.zst
test80-2024/test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst
test80-2024/test80-2024-02-feb-2tb7p.min-v2.v6.binpack.zst
test80-2024/test80-2024-03-mar-2tb7p.min-v2.v6.binpack.zst
test80-2024/test80-2024-04-apr-2tb7p.min-v2.v6.binpack.zst
test80-2024/test80-2024-05-may-2tb7p.min-v2.v6.binpack.zst
test80-2024/test80-2024-06-jun-2tb7p.min-v2.v6.binpack.zst"
Y2="test80-2022/test80-2022-07-jul-16tb7p.v6-dd.min.binpack.zst
test80-2022/test80-2022-08-aug-16tb7p.v6-dd.min.binpack.zst
test80-2022/test80-2022-09-sep-16tb7p.v6-dd.min.binpack.zst
test80-2022/test80-2022-11-nov-16tb7p.v6-dd.min.binpack.zst
test80-2022/test80-2022-12-dec-16tb7p.v6-sk20.min.binpack.zst
test80-2023/test80-2023-01-jan-16tb7p.v6-sk20.min.binpack.zst
test80-2023/test80-2023-02-feb-16tb7p.v6-dd.min.binpack.zst
test80-2023/test80-2023-03-mar-2tb7p.v6-sk16.min.binpack.zst
test80-2023/test80-2023-04-apr-2tb7p.v6-sk16.min.binpack.zst
test80-2023/test80-2023-05-may-2tb7p.v6.min.binpack.zst
test80-2023/test80-2023-06-jun-2tb7p.min-v2.v6.binpack.zst"
one() {
  repo=${1%%/*}; f=${1##*/}; out=data/binpack/months/${f%.zst}
  [ -s "$out" ] && exit 0
  curl -sS -f -L -A curl --retry 8 --retry-delay 15 -C - -o "data/binpack/months/$f" "https://huggingface.co/datasets/linrock/$repo/resolve/main/$f" \
    || { echo "FAILED download $f"; exit 0; }
  zstd -d -q --rm "data/binpack/months/$f" -o "$out.part" && mv "$out.part" "$out" && echo "ready $(date '+%H:%M') $f" || echo "FAILED unpack $f"
}
export -f one
fetch() {  # list of files, name of the mixed result
  mkdir -p data/binpack/months
  echo "$1" | xargs -P 3 -I{} bash -c 'one {}'
  local have=() f
  for f in $1; do f=data/binpack/months/${f##*/}; f=${f%.zst}; [ -s "$f" ] || { echo "FAILED: missing $f"; exit 1; }; have+=("$f"); done
  echo "=== ${#have[@]} months ready $(date '+%a %H:%M'), mixing into data/binpack/$2.binpack"
  python3 -I tools/interleave_binpacks.py "${have[@]}" data/binpack/$2.tmp > /dev/null && mv data/binpack/$2.tmp data/binpack/$2.binpack \
    || { echo "FAILED: mixing"; exit 1; }
  echo "DATA DONE $(date '+%a %H:%M'): data/binpack/$2.binpack $(du -h data/binpack/$2.binpack | cut -f1)"
}
case $WHAT in
  year1) fetch "$Y1" year1;;
  year2) fetch "$Y2" year2;;
  both)  fetch "$Y1
$Y2" twoyears;;
  *) echo "usage: tools/get-data.sh year1|year2|both"; exit 1;;
esac
echo "The monthly files in data/binpack/months are no longer needed once the mixed file exists."
