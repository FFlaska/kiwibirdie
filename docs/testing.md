# 5. The testing workflow

Most ideas do not work, including standard ones that work in other engines. The only way to
know is to play thousands of games. Everything below exists to make that routine.

## The loop for an engine change

1. **Write it in a working copy** of the engine, never in the version you play with.
2. **Put it behind a switch**, default off, announced as a UCI option (doc 1).
3. **Bench with the switch off**: the node count must equal the installed engine's. That
   proves the change does nothing until it is switched on.
4. **Freeze the binary**: copy it to a new name. Tests run for hours; a rebuild must not swap
   the engine under a running match.
5. **Self-play test**: `tools/sprt.sh` or, for several features, `tools/feature-queue.sh`.
   The same binary plays itself with the switch on against off, 8 seconds + 0.08 a move, one
   thread, until the result is clear or 6,000 games have been played.
6. **Outside check**: `tools/sfmatch.sh`. The accepted features together, and the current
   engine, each play Stockfish at 0.2 s and at 1 s a move.
7. **Install** only what came through: make the switch's default "on", rebuild, check that the
   bench equals the tested binary's, keep the old binary and network to go back to.

For a new **network** steps 1-5 fall away: train it, then go straight to step 6 with the new
and the current network side by side (same engine binary, `EvalFile` option, or two binaries).

## Reading a self-play test

fastchess prints, every 100 games, something like:

```
Elo: 4.86 +/- 5.02, nElo: 8.53 +/- 8.79
LOS: 97.14 %, DrawRatio: 48.37 %, PairsRatio: 1.10
Games: 6000, Wins: 1513, Losses: 1429, Draws: 3058, Points: 3042.0 (50.70 %)
LLR: 1.50 (50.9%) (-2.94, 2.94) [0.00, 5.00]
```

- **LLR** reaching +2.94: the feature is accepted (it is better than "no gain", measured
  against "5 Elo gain"). Reaching -2.94: rejected. The match stops by itself at either.
- If the game limit comes first, we count a feature as passed when **LOS** (likelihood of
  superiority) is at least 95%. That is a judgement call; a stricter rule costs more games.
- A feature worth 5 Elo needs about 6,000 games to show. One worth 2 needs several times
  that. Expect most tests to end "not proven".

## Reading a Stockfish match

Each of your engines gets a score against the same opponent. With two or more engines listed,
fastchess prints a ranking table with one line per engine. With a single engine it prints
"Results of Stockfish... vs YourEngine" instead, and those numbers are from **Stockfish's**
side: its losses are your wins. Two caveats:

- **700 games per engine is accurate to about +-18 Elo.** It confirms a new network (which
  is typically worth 20 or more) and catches anything harmful. It cannot confirm a 5 Elo
  search feature; the self-play test is the evidence for those.
- **Use two speeds** (0.2 s and 1 s a move). Bigger networks tend to lose a little at the
  fast speed and gain at the slow one. When the speeds disagree, look at both and lean on
  the slower one, which is closer to real games.

Self-play results can also overstate gains. We once tuned search constants by self-play and
gained nothing at all against Stockfish. Hence the outside check.

## Practical points that cost us time

- fastchess with `st=` (fixed time per move) needs `timemargin=100`, or Stockfish loses on
  time by a millisecond or two. `tools/sfmatch.sh` sets it.
- fastchess passes only options the engine announces. A typo in a switch name gives a
  perfectly level match between two identical engines. `tools/feature-queue.sh` warns about it.
- Games at once (`--conc`): about three quarters of the processor's threads. Both sides of
  every game are slowed equally by a busy machine, so results stay fair, just noisier.
- Do not play on Lichess while a test runs on the same machine; both suffer.
- The openings (`UHO_Lichess_4852_v1.epd`) are deliberately unbalanced, about one pawn for
  White, and each is played twice with colours swapped. That keeps engine games from all being drawn.
- A pure speed-up (same node count in bench, more positions a second) is judged with a
  stopwatch, not with games: run the bench several times each way on a quiet machine and compare the best times.
- When a standard technique fails, add a counter to check that it does what it should before
  spending hours on variants. (Our correction history pointed the right way 77% of the time
  and still gained nothing in three tries.)
