# Kiwibirdie

A UCI chess engine written in Rust: an alpha-beta search with a small neural network (NNUE)
for evaluation. Until December 2026 it was called Kiwi; it was renamed to avoid confusion
with Alessandro Scotti's engine [Kiwi](https://www.chessprogramming.org/Kiwi) of 2004.

It plays on Lichess as **[kiwibirdie](https://lichess.org/@/kiwibirdie)**, at about 2900-3000
(bot ratings).

## Download

Ready-made programs for Linux and Windows are on the
[releases page](https://github.com/FFlaska/kiwibirdie/releases). They need a 64-bit x86 processor
with AVX2 (most processors made since 2013). Each is a single file with the network built in;
point your chess GUI at it as a UCI engine. No arguments are needed.

## Strength

| Opponent | Conditions | Score |
|---|---|---|
| Stockfish 19 limited to its 3190 setting (`UCI_Elo=3190`) | 0.2 s a move, one thread each, 7800 games | 59.5 % |
| Stockfish 19 at full strength | 10 s + 0.1 s, eight threads each, 100 games (an earlier version) | 23 % |

Measured on a laptop (Intel i9-14900HX) with [fastchess](https://github.com/Disservin/fastchess)
and the UHO opening set. On Lichess the bot is rated about 2900-3000.

## Building

Needs a Rust toolchain (https://rustup.rs) and an x86-64 processor with AVX2.

```
cargo build --release
target/release/kiwibirdie bench        # searches six positions and prints the node count
```

The network (`nets/kiwi.nnue`) is built into the program, so the one file
`target/release/kiwibirdie` is the whole engine.

## Using it

Kiwibirdie speaks the UCI protocol whenever a chess program starts it (and always when started as
`kiwibirdie uci`); add `--threads N` to fix the number of search threads. Started by hand in a
terminal with no command, it is an interactive helper instead: you type the moves of a game
and it tells you the best reply. `tools/kiwibirdie-uci` is a ready-made wrapper for lichess-bot.

| Option | Default | Meaning |
|---|---|---|
| `Hash` | 64 | Memory for the search, in MB |
| `Threads` | 1 | Search threads (up to 8) |
| `EvalFile` | built in | Load a different network file |
| `Ponder` | false | The GUI may let Kiwibirdie think on the opponent's time |
| `contempt` | 10 | How much worse than level a draw counts for Kiwibirdie's own side, in centipawns |

The other options that `uci` lists are the search's internal constants and feature switches,
exposed so that match runners and tuners can set them. Leave them alone for normal play.

Other commands: `kiwibirdie bench`, `kiwibirdie perft`, `kiwibirdie eval --fen "..."`, `kiwibirdie checkacc` (self-test of
the network's incremental update), `kiwibirdie help`.

## What is inside

- **Search:** iterative deepening, aspiration windows, principal variation search, a hash table
  with four slots per position, null-move pruning, late move reductions, reverse futility,
  futility, late-move and SEE pruning, razoring, ProbCut, singular extensions, internal
  iterative reduction, killer / counter-move / butterfly / continuation / capture histories,
  quiescence search, Lazy SMP.
- **Evaluation:** a multi-layer NNUE with ten king zones:
  (768 x 10 -> 2048) x 2, pairwise multiplied, -> 16 -> 32 -> 1, in 8 output buckets by piece
  count. The file format and the arithmetic are in `docs/network.md`.
- **Opening book** (`book-polyglot.bin`, in the standard Polyglot format), built from Leela
  Chess Zero's games. Used on Lichess through lichess-bot only, never in tests.

## Training a network

The network is trained with [bullet](https://github.com/jw1912/bullet) on positions from Leela
Chess Zero's self-play games. See `docs/training.md`.

```
./setup.sh                       # fetches bullet, fastchess, Stockfish and the test openings
tools/get-data.sh year1          # about 95 GB to download
tools/train.sh --name mynet --hidden 2048 --layout 10 --superbatches 1200 data/binpack/year1.binpack
```

## Testing a change

Every change is played over thousands of games before it is kept. See `docs/testing.md`.

```
tools/sprt.sh target/release/kiwibirdie path/to/older/kiwibirdie          # new against old, stops when clear
tools/sfmatch.sh "Kiwibirdie|target/release/kiwibirdie|"                  # against Stockfish at its 3190 setting
```

## Running it on Lichess

Through [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot);
`lichess/config-template.yml` is a starting point. Keep the bot's API token out of the
repository and pass it in the `LICHESS_BOT_TOKEN` environment variable.

## Credits

- [bullet](https://github.com/jw1912/bullet), the network trainer
- [fastchess](https://github.com/Disservin/fastchess), the match runner
- [Stockfish](https://github.com/official-stockfish/Stockfish), the test opponent, and its
  project's `interleave_binpacks.py` (`tools/`, GPL-3.0) and packed data format
- Leela Chess Zero, whose self-play games are the training data (packaged by linrock). That
  data is made available by the Leela Chess Zero project under the Open Database License
  (ODbL); the network `nets/kiwi.nnue` and the opening book here were produced from it.
- The UHO opening set by Stefan Pohl
- The Chess Programming Wiki

## Licence

Copyright 2026 FFlaska. Written with Claude Code.

Kiwibirdie is free software: you can redistribute it and/or modify it under the terms of the GNU
General Public License as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version. It is
distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. The full text is in
the file `LICENSE`.
