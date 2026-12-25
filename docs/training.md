# 4. Training

## The trainer

**bullet** (https://github.com/jw1912/bullet), the trainer most current engines use. It runs
on an NVIDIA graphics card through CUDA. `setup.sh` fetches it at the commit this recipe was
written against and builds `trainer/`, which is a small program that describes the network
to bullet and starts the run.

## The data

Positions from Leela Chess Zero's self-play games (its "test80" run), each with Leela's score
and the game's result, in the packed "binpack" format of Stockfish's own trainer. They are
published by linrock on Hugging Face; `tools/get-data.sh` downloads them.

| | Months | Download | Unpacked | Positions used after filtering |
|---|---|---|---|---|
| `year1` | July 2023 - June 2024 | 95 GB | 118 GB | about 30 billion |
| `year2` | July 2022 - June 2023, without October 2022 | 134 GB | 152 GB | about as many again |

The months are mixed into one file so that training sees them shuffled together, with
`tools/interleave_binpacks.py` from the Stockfish project (a 270 GB mix takes about five minutes on an SSD).

The trainer skips positions where the side to move is in check or the move played was a
capture, and positions without a score. That filter is the function `keep` in `trainer/src/main.rs`.

## The settings

All in `trainer/src/main.rs`, changeable on the command line:

| Setting | Value | Meaning |
|---|---|---|
| batch size | 16,384 | positions per step |
| superbatch | 6,104 batches | 100 million positions; progress and checkpoints are counted in these |
| `--superbatches` | 906 for one year of data | three passes over the filtered data |
| learning rate | 0.001, cosine decay to 1/300 of that, 2,000 batches of warm-up | |
| optimiser | AdamW, bullet's defaults; layer-0 weights clipped to +-0.99 | |
| `--wdl` | 0.3 | the target is 30% game result, 70% Leela's score |
| `--eval-scale` | 300 | scores are divided by this before the sigmoid |
| loss | squared error of sigmoid(output) against the target | |
| `--threads` | 6 | data-loading threads |
| `--buffer-mb` | 8192 | shuffle buffer |
| `--save-rate` | 50 | checkpoint every 50 superbatches |

## How long it takes

Measured on a laptop RTX 4090 limited to 130 W. A desktop card should be clearly faster.

| Network | Speed | Time |
|---|---|---|
| hidden 1536, alone | 3.3 million positions a second | 8 hours for 906 superbatches |
| hidden 1536, with test matches loading the processor | 2.9 million | 9.3 hours for 906 superbatches |
| hidden 2048 (the network in use) | 2.0 million | 15 hours for 1200 superbatches |

If the trainer is slower than the graphics card can go, the data-loading threads are the
bottleneck: keep test matches off the cores they run on.

## Reading the result

The log prints a running loss per superbatch. Final values we saw (lower is better, and only
comparable between runs on the same data and settings):

| Network | Final loss |
|---|---|
| one wide layer, hidden 1536, 4 king zones, year 1 | 0.01379 |
| multi-layer, hidden 1536, 4 king zones, year 1 | 0.01243 |
| multi-layer, hidden 1536, 10 king zones, year 1 | 0.01221 |
| multi-layer, hidden 2048, 10 king zones, year 1, 1200 superbatches (in use) | 0.01196 |

A lower loss usually means a stronger network, but only matches decide (doc 5). A bigger
network is also slower in the engine, which costs depth.

## Commands

```
tools/get-data.sh year1
tools/train.sh --name mynet --hidden 2048 --layout 10 --superbatches 1200 data/binpack/year1.binpack
# interrupted? continue from the last checkpoint:
tools/train.sh --name mynet --hidden 2048 --layout 10 --superbatches 1200 --resume nets/checkpoints/mynet-600 --start 601 data/binpack/year1.binpack
# the network file for the engine:
nets/checkpoints/mynet-1200/quantised.bin
```

Training cannot be paused and resumed mid-superbatch; it restarts from the last saved checkpoint.
Do not start two trainings with the same `--name`: they would write to the same files.
