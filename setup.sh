#!/bin/bash
# One-time setup on Linux (written for Ubuntu). Fetches the standard tools this workflow uses:
#   bullet      the network trainer            https://github.com/jw1912/bullet
#   fastchess   the match runner               https://github.com/Disservin/fastchess
#   Stockfish   the outside yardstick          https://github.com/official-stockfish/Stockfish
#   UHO book    the standard test openings     https://github.com/official-stockfish/books
# and the CUDA libraries bullet needs (into a Python virtual environment, no system-wide install).
# Needs: git, curl, tar, unzip, python3 with venv, a Rust toolchain (https://rustup.rs),
# and for training an NVIDIA graphics card with its driver installed.
# Safe to run again: finished steps are skipped.   ./setup.sh --no-cuda  skips the trainer's libraries.
set -e
cd "$(dirname "$0")"
mkdir -p ext/books ext/cuda/lib64 ext/cuda/include nets/checkpoints data/binpack data/matches

echo "== bullet (trainer)"
[ -d ext/bullet/.git ] || git clone https://github.com/jw1912/bullet.git ext/bullet
# the commit trainer/src/main.rs was written and tested against
git -C ext/bullet checkout -q d8a6bee2654fa47c2ac826a5562d72287d703016

echo "== fastchess (match runner)"
if [ ! -x ext/fastchess/fastchess ]; then
  curl -sS -f -L -o ext/fastchess.tar https://github.com/Disservin/fastchess/releases/download/v1.8.3-alpha/fastchess-linux-x86-64.tar
  mkdir -p ext/fastchess && tar -xf ext/fastchess.tar -C ext/fastchess --strip-components=1 && rm ext/fastchess.tar
  chmod +x ext/fastchess/fastchess
fi
ext/fastchess/fastchess --version | head -1

echo "== Stockfish (yardstick)"
if [ ! -x ext/stockfish/stockfish ]; then
  curl -sS -f -L -o ext/stockfish.tar.gz https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz
  mkdir -p ext/stockfish-unpacked && tar -xzf ext/stockfish.tar.gz -C ext/stockfish-unpacked && rm ext/stockfish.tar.gz
  mkdir -p ext/stockfish
  cp "$(find ext/stockfish-unpacked -type f -name 'stockfish*' ! -name '*.txt' ! -name '*.md' -size +1M | head -1)" ext/stockfish/stockfish
  chmod +x ext/stockfish/stockfish && rm -rf ext/stockfish-unpacked
fi
echo quit | ext/stockfish/stockfish | head -1

echo "== UHO openings"
if [ ! -f ext/books/UHO_Lichess_4852_v1.epd ]; then
  curl -sS -f -L -o ext/books/uho.zip https://github.com/official-stockfish/books/raw/master/UHO_Lichess_4852_v1.epd.zip
  unzip -q -o ext/books/uho.zip -d ext/books && rm ext/books/uho.zip
fi
echo "$(wc -l < ext/books/UHO_Lichess_4852_v1.epd) opening positions"

if [ "$1" != --no-cuda ]; then
  echo "== CUDA libraries for the trainer"
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/pip -q install --upgrade pip
  .venv/bin/pip -q install nvidia-cuda-runtime nvidia-cuda-nvrtc nvidia-cublas
  for lib in cudart nvrtc cublas; do
    f=$(find .venv -name "lib$lib.so.*" | sort | head -1)
    [ -n "$f" ] || { echo "could not find lib$lib in .venv"; exit 1; }
    ln -sf "$(realpath "$f")" ext/cuda/lib64/lib$lib.so
  done
  # libcuda comes with the graphics driver
  f=$(ls /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1 /usr/lib/libcuda.so.1 2>/dev/null | head -1)
  [ -n "$f" ] || { echo "libcuda.so.1 not found: is the NVIDIA driver installed?"; exit 1; }
  ln -sf "$(realpath "$f")" ext/cuda/lib64/libcuda.so
  dirname "$(realpath ext/cuda/lib64/libcublas.so)" > ext/cuda/libdir
  echo "== building the trainer (a few minutes the first time)"
  (cd trainer && CUDA_PATH="$PWD/../ext/cuda" cargo build --release 2>&1 | tail -2)
fi
echo "SETUP DONE"
