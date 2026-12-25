# 3. The network

## Design

This is the multi-layer NNUE design from bullet's own examples, with king zones:

```
input:   which piece stands on which square, as seen by one side, in the zone its king is in
         768 x Z features per side   (Z king zones; 768 = 2 colours x 6 piece types x 64 squares)
layer 0: Z*768 -> H, shared weights, computed once from each side's point of view (H = "hidden size")
         clipped to 0..1, then the first half of the H values multiplied pairwise with the second half
layer 1: H -> 16      (H/2 products from the side to move, then H/2 from the other side)
layer 2: 16 -> 32
layer 3: 32 -> 1
layers 1-3 exist in 8 copies ("output buckets"), chosen by how many pieces are on the board;
their activation is the squared clipped value (SCReLU).
```

The network that is in use at the time of writing has H = 2048 and Z = 10. Its file is 31.7 MB.

## Input features

Squares are numbered a1 = 0, b1 = 1 ... h1 = 7, a2 = 8 ... h8 = 63. Piece types: pawn 0, knight
1, bishop 2, rook 3, queen 4, king 5. For the point of view of colour `p`, with that side's king on `ksq`:

```
rank_flip = 0 if p is White, 56 if p is Black
k         = ksq XOR rank_flip                       (the king's square seen from its own side)
file_flip = 7 if file(k) >= 4 else 0                (mirror so the king is always on files a-d)
zone      = LAYOUT[rank(k) * 4 + (file(k) if file(k) < 4 else 7 - file(k))]
feature(piece of colour c and type t on square sq)
          = zone * 768 + (0 if c == p else 384) + t * 64 + (sq XOR rank_flip XOR file_flip)
```

`LAYOUT` is the table in `trainer/src/main.rs` (`LAYOUT_4` or `LAYOUT_10`): 8 rows of 4, first row = rank 1.

The king's own square is a feature too. When a king move changes `zone` or `file_flip`, every
feature of that side changes and its accumulator has to be rebuilt; otherwise a move changes
two to four features.

## The file `quantised.bin`

Little-endian, no header. `H` = hidden size, `Z` = number of king zones.

| # | Content | Type | Count | Order | Scale |
|---|---|---|---|---|---|
| 1 | layer 0 weights | i16 | Z*768*H | for each feature, H values | x255 |
| 2 | layer 0 biases | i16 | H | | x255 |
| 3 | layer 1 weights | i8 | 8*16*H | for each bucket, for each of the 16 outputs, H inputs | x64 |
| 4 | layer 1 biases | f32 | 8*16 | bucket, output | |
| 5 | layer 2 weights | f32 | 8*32*16 | for each bucket, for each of the 32 outputs, 16 inputs | |
| 6 | layer 2 biases | f32 | 8*32 | bucket, output | |
| 7 | layer 3 weights | f32 | 8*32 | bucket, input | |
| 8 | layer 3 biases | f32 | 8 | | |

The file is padded with zero bytes to a multiple of 64. For H = 1536, Z = 10 that is 23,811,648 bytes; for H = 2048, Z = 10 it is 31,742,528 bytes.

## Evaluating a position

```
for each side p:   acc[p][i] = bias0[i] + sum over that side's features f of weight0[f][i]      (i16, kept per search ply)

us = side to move, them = the other
for i in 0 .. H/2:
    x[i]       = clamp(acc[us][i],   0, 255) * clamp(acc[us][i + H/2],   0, 255)
    x[H/2 + i] = clamp(acc[them][i], 0, 255) * clamp(acc[them][i + H/2], 0, 255)

b = (clamp(number of pieces on the board, 2, 32) - 2) / 4          (integer division: 0 .. 7)

for j in 0 .. 16:  h1[j] = screlu( bias1[b][j] + sum_i x[i] * weight1[b][j][i] / (255 * 255 * 64) )
for k in 0 .. 32:  h2[k] = screlu( bias2[b][k] + sum_j h1[j] * weight2[b][k][j] )
output = bias3[b] + sum_k h2[k] * weight3[b][k]

screlu(v) = clamp(v, 0, 1) squared
```

`output` is the trainer's raw number: its sigmoid is the expected score for the side to move.
Multiply by the training `eval_scale` (300 with the settings here) for a score in centipawns
on the scale of the training data. (Any constant works as long as your search margins are
tuned to it.)

A fast version keeps each product as a byte, `(a * b) >> 9` (0..127), and multiplies only the
non-zero bytes into layer 1; most of them are zero. That changes the result by rounding only.

## Check your implementation

```
tools/train.sh --layout 10 --hidden 2048 --resume nets/checkpoints/NAME-N --check positions.txt
```

prints the trainer's own raw output for every FEN in the file. Your engine's `output` for the
same positions should agree to within a few hundredths (rounding of the quantised weights). If it
does not, the feature indexing or the file order is wrong.
