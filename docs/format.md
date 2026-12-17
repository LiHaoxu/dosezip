# Stream format, version 1

All numbers are little endian. The NumPy backend (`dosezip/cpu`) is the reference: an encoder is correct if it writes the same
sections as that code. The encoder uses floating point in three places only (the quantization table, the fit of the prediction
weights, the rate bins); their results are stored in the stream or affect only the encoder, so decoders never have to repeat them.

## File

| field | type | |
|---|---|---|
| magic | 8 bytes | `DOSEZIP\0` |
| version | u16 | 1 |
| kind | u8 | 0 = lossy, 1 = lossless |
| reserved | u8 | 0 |
| gop | u32 | frames per prediction group, 0 = one group per chunk |
| frames | u64 | A |
| rows, columns | u32, u32 | R, C |
| chunk frames | u32 | frames per chunk, 1 .. 65535; the last chunk may be shorter |
| seed | u32 | dither seed of chunk 0; chunk c uses seed + c (mod 2^32) |
| k, g, p, r | 4 x f64 | step in noise sigmas; gain, pedestal, read-noise variance (0 for lossless) |

Then the chunks, one after another. Every chunk is decoded on its own:

| field | type | |
|---|---|---|
| method | u8 | see below |
| sections | u8 | S |
| reserved | u16 | 0 |
| frames | u32 | frames in this chunk |
| sizes | S x u64 | bytes per section |
| data | | the sections, without padding |

## Methods and their sections

| id | name | sections |
|---|---|---|
| 1 | `fast` | first (i32), then *bitpack* |
| 2 | `balanced` | first (i32), then *rANS*, Gaussian tables, 1024 steps |
| 3 | `smallest` | weights (60 x i32), then *rANS*, Gaussian tables, 1024 steps |
| 16 | `bitpack` | gap map, *bitpack* |
| 17 | `gauss` | gap map, *rANS*, Gaussian tables, 1024 steps |
| 18, 19, 20 | `poisson-1024`, `-4096`, `-16384` | gap map, *rANS*, Poisson tables, 1024 / 4096 / 16384 steps |
| 21, 22 | `rate-1024`, `rate-4096` | bin order (128 x u8), bin map as *rANS* (Gaussian tables, 1024 steps), counts as *rANS* (Poisson tables) |
| 23 | `offset-bitpack` | gap map, offset (u16), *bitpack* |
| 24 | `offset-gauss` | gap map, offset (u16), *rANS*, Gaussian tables, 1024 steps |

## Lossy methods

**Dither.** `U_i = lowbias32(lo(i) ^ lowbias32(hi(i) ^ seed)) >> 12`, with `i` the pixel number inside the chunk (64 bits, split into
two 32-bit words) and `lowbias32` the hash in `common.cuh`.

**Quantization.** `T[x] = floor(y(x) / k * 2^20)`, `y(x) = (2/g) sqrt(max(g (x - p) + r, 0))`. One unit of `y` is one noise sigma.
`n_i = (T[x_i] + U_i) >> 20`.

**Reconstruction** (float32, operations in this order, round to nearest, no fused multiply-add):
`u = U / 2^20 - 0.5`, `h = (n - u) k * 0.5`, `x' = (p + g (h h - k k / 48)) - r / g`.
The term `k^2/48` removes the bias of squaring a quantized value.

**Prediction** works on `V = n 2^20 - U + 2^19 + 2^20`, the dither-removed value plus one. The coded value is `n - prediction`, zig-zag
mapped to u16 (0, -1, 1, -2, ... -> 0, 1, 2, 3, ...).

- *prev*: frame 0 uses the constant `first`. Later frames: `m = floor((V_left + V + V_right) / 3)` of the previous frame (edge columns are
  repeated), prediction `((m + U) >> 20) - 1`.
- *interp*: five passes per frame on `W = V >> 8`, six features, weights in Q16 from the stream, stored as
  `[with history, first frame of a group][level 0..4][s, p, b, t, b2, 1]`. Passes, features and rounding: docstring and code of
  `cpu/predict.py`. Prediction: `P = (sum weight * feature) >> 16`, `clip((256 P + U - 2^20) >> 20, 0, 4095)`.

## Lossless methods

A detector gap is a pixel that is 65535 in frame 0 of the chunk. Gap pixels are XORed with 65535 in all frames, so a constant gap becomes zeros.

- *gap map*: zlib stream of the bit map (R x C bits, row by row, most significant bit first).
- *offset*: the coded value is `zigzag(int16(x - offset))` modulo 2^16, which is reversible for every input.
- *rate*: pixels are sorted by rate bin (stable), frames are cut into batches of 256, and each batch is stored pixel after pixel. `bin order` lists
  bin + 1 from the most to the least common; the bin map stores, for every pixel, the position of its bin in that list. Bin -1 marks a gap pixel.

## Entropy coders

**bitpack** — sections: nibbles (u8), counts (u32), payload (u16). Groups of 16 values, zero-padded at the end. A group stores `w` bit planes, `w` = bits of
its largest value (15 is raised to 16), each plane as one u16 whose bit `i` belongs to value `i`. Nibble = `min(w, 15)`, even groups in the low half of
the byte. `counts` holds the payload words of every 512 groups.

**rANS** — sections: table ids (u8 per block), word counts (u32 per block), states (32 x u32 per coded block), words (u16).

- A block is 32 x steps symbols, zero-padded at the end; symbol `i` belongs to lane `i % 32`, step `i / 32`.
- States are 32 bits with lower bound 2^15; frequencies sum to 4096; words have 16 bits.
- Symbol `s = min(z, 255)`. If `s` is 255 or has frequency 0 in the block's table, the decoder sees symbol 255 and then reads the high and the low byte of
  `z`, each coded with a uniform frequency of 16.
- At every refill the lanes that are below 2^15 take one word each, in lane order.
- After the last step every lane is back at 2^15; decoders can use this as a check (the NumPy backend does).
- Table id 255: the block is stored as plain u16 values and has no states.
- The 36 Gaussian and 64 Poisson tables are constants of the format (`dosezip/tables.npz`; `tables.build()` regenerates them).

Decoders check that section sizes are consistent. They are **not** hardened against deliberately malformed streams.
