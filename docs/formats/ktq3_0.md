# KTQ3_0 — two PTQ1_0 trit planes, one fp16 scale (bm-934)

Status: **draft spec, ggml type id provisional (151)**. Reference codec `omk_qad/ktq3_codec.py`, golden vectors
`omk_qad/tests/data/ktq3_0_golden.*`, CUDA prototype `omk_qad/kernels/ktq3/` + `omk_qad/ktq3_cuda.py`, exporter
`python -m omk_qad.train --phase export ... --grid-table r15 --ternary-type KTQ3_0`.

## 1. Values

Per group of 128 weights, one fp16 scale `d` and two trits per weight:

    w = d * (3 * t1 + 2 * t2),   t1, t2 in {-1, 0, +1}
      = d * q,                   q in {0, ±1, ±2, ±3, ±5}        (the "r15" table)

The 9 combinations map one-to-one onto the 9 levels (`q = 3 t1 + 2 t2`):

| q  | -5 | -3 | -2 | -1 | 0 | +1 | +2 | +3 | +5 |
|----|----|----|----|----|---|----|----|----|----|
| t1 | -1 | -1 |  0 | -1 | 0 | +1 |  0 | +1 | +1 |
| t2 | -1 |  0 | -1 | +1 | 0 | -1 | +1 |  0 | +1 |

Normalised, the levels are {0, .2, .4, .6, 1}: the Gaussian Lloyd-Max 9-level code the bm-934 screen learned on
every tensor (`omk_qad/recipes/ktq3/screen.py`, arm r15). `q * d` is exact in fp32 (|q| <= 5 needs 3 more bits than
fp16's 11).

The weights live in the same **Hadamard-folded basis** as PTQ1_0 (`prism.hadamard.*` KVs, the KTQ3_0 tensors are
listed in `prism.hadamard.weight_names`): the runtime rotates the activation exactly as it does for PTQ1_0.

## 2. Block layout (54 bytes per 128 weights = 3.375 bpw)

```c
#define QK_KTQ3_0 128
typedef struct {
    uint8_t   qs1[24];  // plane 1 (weight 3): elements 0..119, 5 trits / byte  -- == block_ptq1_0.qs
    uint8_t   qh1[2];   // plane 1: elements 120..127, 4 trits / byte          -- == block_ptq1_0.qh
    uint8_t   qs2[24];  // plane 2 (weight 2), same packing
    uint8_t   qh2[2];
    ggml_half d;        // shared scale, offset 52
} block_ktq3_0;
static_assert(sizeof(block_ktq3_0) == 54, "wrong ktq3_0 block size/padding");
```

Each plane is **byte-identical to the first 26 bytes of a `block_ptq1_0`** holding that plane's trits
(`omk_qad.ternary.pack("PTQ1_0")`, opencoti `quantize_row_ptq1_0_ref`, ggml-quants.c:2299). `plane bytes + d` is a
valid PTQ1_0 block (`ktq3_codec.to_ptq1_0_block`, tested against omk's PTQ1_0 reader and the line-by-line C port in
`tests/test_ternary.py`). Plane packing, with `u = t + 1 in {0, 1, 2}`:

- `qs[m]`, m = 0..15: elements `m + 16 n`, n = 0..4, first (n = 0) most significant: `v = Σ u · 3^(4-n)`
- `qs[16 + m]`, m = 0..7: elements `80 + m + 8 n`, same digit order
- `qh[h]`, h = 0..1: elements `120 + h + 2 m`, m = 0..3: `v = 3 · Σ u · 3^(3-m)`
- the byte stores `ceil(v · 256 / 243)`; digit n of byte b is `((b · 3^n) & 0xFF) · 3 >> 8`.

**Alignment.** 54 is even but not a multiple of 4: block starts are only 2-byte aligned (as Q4_0's 18 B), so a
kernel reads the planes with 16-bit loads (`get_int_b2`), not PTQ1_0's `get_int_b4`. The CUDA prototype measures
the cost (§6). A 56 B padded block (3.5 bpw) would restore 4-byte alignment; not proposed unless the port shows a
loss.

## 3. Encode

The encoder of record is the trainer's: `omk_qad.ternary.grid_quant(x, 0, ready, table="r15")`
(`ternary._table_quant`), so a KTQ3_0 GGUF holds exactly what a `--grid-table r15` student was served with:

1. `w` = the folded weights of one 128-group, `imp` = the clamped imatrix importance of its columns
   (`ternary.clamped_importance`, or 1).
2. For each start `s0 in (1.0, 0.9, 0.8)`: `d = max(amax · s0 / 5, tiny)`, then 5 times
   `q = nearest(w / d)`; `d = max(Σ imp·q·w / max(Σ imp·q·q, tiny), tiny)` (importance-weighted least squares).
   `nearest`: the level of the r15 table nearest to |w/d|, **ties to the smaller magnitude** (midpoints 0.5, 1.5,
   2.5, 4.0, `bucketize(right=False)`), with w/d's sign. Then `d = fp16(d)`, `q = 0` where `d == 0`,
   `err = Σ imp · (q·d − w)²`.
3. Keep the start with the smallest `err` (strict `<`: earlier start wins ties).
4. `(t1, t2)` from the table in §1; pack both planes and `d`.

`ktq3_codec.encode_given_d` is step 2's rounding for a known fp16 d (what a runtime `quantize_row_ktq3_0_ref`
needs if it brings its own scale search; llama-quantize from an F16 source is not the intended path — KTQ3_0 is
a QAD export format).

## 4. Decode

    y[j] = fp32(d) * (3 * (u1[j] - 1) + 2 * (u2[j] - 1))

Reference: `ktq3_codec.decode` (numpy, bit-exact). CPU port = two PTQ1_0 plane decodes (`dequantize_row_ptq1_0`'s
digit loop) combined as `3·t1 + 2·t2`, times d.

## 5. Integer dot product (q8_1 activations)

With raw digits `u = t + 1 ∈ {0,1,2}` (what PTQ1_0's `ptq1_0_trit_step` returns) and `q = 3t1 + 2t2`:

    q = 3(u1 − 1) + 2(u2 − 1) = (3 u1 + 2 u2) − 5
    Σ_j q_j a_j = Σ_j p_j a_j − 5 Σ_j a_j,       p = 3 u1 + 2 u2 ∈ {0..10}

- `p` is formed on four packed bytes at once, `p = u1_word * 3 + u2_word * 2` (bytes ≤ 2, so 3u1 ≤ 6, 2u2 ≤ 4,
  sum ≤ 10: no carry across bytes), and fits a signed dp4a operand: **one dp4a per 4 weights**, the same count as
  PTQ1_0 (plus one integer multiply-add per word for the combine).
- `Σ a_j` per 32-block is the activation's exact integer sum (opencoti's PT layout stores it in the q8_1 `s`
  slot; the stock `block_q8_1` stores `d·Σa` as fp16, which also works with `−5 · s` in float).
- Per 32-block: `sumi = dp4a-chain(p, a) − 5 · isum` (exact int32: |sumi| ≤ 5 · 127 · 32), then
  `acc += d_w · d_a · sumi` in fp32, in the order of the 32-blocks (the block_q8_1 kernels' epilogue).

The planes share the PTQ1_0 element order, so word i of plane 1 and word i of plane 2 hold the same 4 elements:
the existing PTQ1_0 decode loops run twice over the same activation words. PTQ1_0's offset algebra is the special
case `p = u1, offset 1`.

Golden vectors carry `sumi` [8, 16] (the exact integers every backend must reproduce) and `dot_ref` (the fp32
target, float64-accumulated).

## 6. CUDA prototype and measurements

See `omk_qad/ktq3_cuda.py` (`python -m omk_qad.ktq3_cuda bench`): KTQ3_0 vs PTQ1_0 vs 4 x Q4_0 mat-vec with one
shared thread geometry (lanes per row 8 / 16 / 32 by row length, 128 weights per lane step, shuffle reduce), a
streaming-read kernel for the measured roofline, and the benchmark-only `KTQ3A` re-layout (qs1, qs2, qh1, qh2, d,
2 pad = 56 B, every word 4-byte aligned) that measures the cost of the 2-byte alignment.

**Measurements (RTX 3090, idle card, 2026-12-20 03:1x CET, nvcc 12.6 sm_86, env omk-modelopt-q4).**
`tests/test_ktq3_cuda.py`: 9 passed (kernels == numpy codec on the golden vectors, fused rounding == torch bit
for bit incl. the 4B r15 seed latents). Raw JSON: `omk_qad/recipes/ktq3/bench/bench_3090_idle{,_large}_20261220.json`.
Measured read roofline (streaming kernel): 463.6 GB/s. Cells: time / GB/s read / % of roofline / G weights/s.

| shape (rows x k) | KTQ3_0 (3.375 bpw) | PTQ1_0 (1.625 bpw) | 4 x Q4_0 (4.5 bpw) | KTQ3A (56 B, aligned) |
|---|---|---|---|---|
| 16384 x 16384 | 276 us / 410 / 88 % / 971 | 172 us / 341 / 74 % / 1560 | 479 us / 315 / 68 % / 560 | 338 us / 348 / 75 % / 794 |
| 5120 x 17408 | 113 us / 334 / 72 % / 791 | 66 us / 298 / 64 % / 1360 | 159 us / 316 / 68 % / 562 | 113 us / 346 / 75 % / 791 |
| 17408 x 5120 | 98 us / 382 / 82 % / 907 | 56 us / 346 / 75 % / 1582 | 143 us / 350 / 75 % / 622 | 102 us / 381 / 82 % / 870 |
| 151936 x 5120 (lm head) | 749 us / 438 / 95 % / 1039 | 388 us / 438 / 95 % / 2004 | 1149 us / 381 / 82 % / 677 | 842 us / 404 / 87 % / 924 |

Small shapes (4096 x 4096, 2560 x 9728, 9728 x 2560: 29-45 us per call) are launch-latency bound (50-63 % of
roofline for every format) and are kept only in the JSON.

Reading:
- **Per byte read, KTQ3_0 is at least as fast as PTQ1_0 on every bandwidth-bound shape** (target was "within ~10 %"):
  the two-plane decode is hidden behind memory. Per weight it runs at 0.52-0.62 x PTQ1_0, i.e. it costs its byte
  ratio (1.625 / 3.375 = 0.48) and no more.
- **vs Q4_0 it is 1.45-1.73 x faster per weight** (fewer bytes and a higher fraction of roofline).
- **The 2-byte alignment costs nothing**: the 4-byte-aligned 56 B KTQ3A is equal or slower everywhere, so the
  54 B layout (planes byte-identical to PTQ1_0) stays.
- dequant to fp16 (2560 x 9728): 214 us, 282 GB/s (61 %).
- fused r15 training rounding (2560 x 9728, group 128): 101.0 ms torch -> 23.9 ms fused = **4.23 x**, bit-identical.

## 7. Training-side rounding

`ktq3_cuda.table_quant_r15` = `grid_quant(table="r15")` with the per-element step (division, nearest level, sign,
the two LS terms, the error term) fused into one kernel each; the float32 sums stay torch's (their order decides the
bits). Bit-identical to the torch path on random, edge, real-shaped and the 4B arm's own seed tensors
(`tests/test_ktq3_cuda.py`). Opt-in: `OMK_QAD_GRID_KERNEL=1`.

## 8. ggml type id

**151, provisional** (opencoti op-476 / roadmap row 57.150, 2026-12-20: "use 151 provisionally"). opencoti's
`GGML_TYPE_*` ids in use (ggml.h:398-477): 0-3, 6-30, 34, 35, 39-51, 142-150 (4, 5, 31-33, 36-38 retired;
52-141 unused; `GGML_TYPE_COUNT` = 151). Upstream llama.cpp ends at Q2_0 = 42 (COUNT 43). `general.file_type`
(`LLAMA_FTYPE_MOSTLY_KTQ3_0`): 151 provisional (opencoti uses 141-143). Both are constants in
`ktq3_codec.TYPE_ID_TBD` / `FILE_TYPE_TBD`; a final id is one edit there plus a re-export.
