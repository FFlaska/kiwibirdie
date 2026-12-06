#!/bin/bash
# Trains a network with the bullet trainer, reading packed Stockfish-format data directly.
#
#   tools/train.sh --name NAME --hidden 1536 --layout 10 --superbatches 906 data/binpack/FILE.binpack
#
# One superbatch is 100 million positions. Checkpoints go to nets/checkpoints/NAME-N/; the file
# an engine loads is nets/checkpoints/NAME-N/quantised.bin (format: docs/3-network.md).
# Continue an interrupted run:  ... --resume nets/checkpoints/NAME-N --start N+1
# Everything after the script name is passed to the trainer; see trainer/src/main.rs for options.
cd "$(dirname "$0")/.." || exit 1
export CUDA_PATH=$PWD/ext/cuda
export LD_LIBRARY_PATH=$(cat ext/cuda/libdir 2>/dev/null)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
BIN=trainer/target/release/net-trainer
[ -x $BIN ] || (cd trainer && cargo build --release) || exit 1
exec $BIN "$@"
