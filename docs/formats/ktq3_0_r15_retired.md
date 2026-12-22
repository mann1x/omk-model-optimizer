# RETIRED: KTQ3_0 v1 "r15" — two PTQ1_0 trit planes, one fp16 scale per 128 (bm-934)

> **Retired 2026-12-22** (owner ruling 07:03 CET, "replace the old one"). KTQ3_0 is now the **r15s16** block,
> 112 B per 256 weights: [`ktq3_0.md`](ktq3_0.md). This 54 B layout has **no ggml type id** any more and no exporter
> writes it: the codec lives on as `omk_qad/ktq3_r15_codec.py` (no `TYPE_ID_TBD`), the golden set opencoti received
> in mail #3083 as `omk_qad/tests/data/ktq3_r15_retired/ktq3_r15_golden.*` (generator
> `omk_qad/recipes/ktq3/ktq3_r15_golden_retired.py`), and the CUDA mat-vec prototype / benchmark of sections 6-7
> labels it `KTQ3_R15` (`omk_qad/ktq3_cuda.py`). A `--grid-table r15` student exports only as served weights
> (`--phase export --mode qad --out-hf`); `--ternary-type KTQ3_0` with `--grid-table r15` is refused.
> The text below is the v1 spec as it stood, kept for the record (paths in it are the pre-retirement ones).

Status (as of 2026-12-21): draft spec, ggml type id provisional (151). Reference codec `omk_qad/ktq3_codec.py`,
golden vectors `omk_qad/tests/data/ktq3_0_golden.*`, CUDA prototype `omk_qad/kernels/ktq3/` + `omk_qad/ktq3_cuda.py`,
exporter `python -m omk_qad.train --phase export ... --grid-table r15 --ternary-type KTQ3_0`.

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
- fused r15 training rounding (2560 x 9728, group 128): 101.0 ms torch -> 23.9 ms fused = **4.23 x**, bit-identical
  (the earlier per-element kernel; superseded by the one-kernel search of section 7).

## 7. Training-side rounding

`ktq3_cuda.table_quant_r15` = `grid_quant(table="r15")` as **one kernel** (`r15_fused` in `kernels/ktq3/ktq3.cu`,
opt-in `OMK_QAD_GRID_KERNEL=1`; the torch path `ternary._table_quant_torch` stays the default and the reference).
8 lanes per 128-group, 16 weights per lane in registers: amax, then the whole search -- 3 `GRID_STARTS` x
(`iters` + 1) least-squares alternations, fp16 d, `q = 0` where `d == 0`, weighted error, the lowest-error start kept
(strict `<`, first wins) -- with no temporaries. A start's alternation stops early once d is a fixed point (`d' == d`
bit for bit) for every group of the warp: q depends on d alone, so the remaining passes would repeat it -- exact,
bit-identical to running them all (`r15-identity` below). The latent is read in its own dtype (fp32 / fp16 / bf16, no fp32
copy); outputs are the torch path's contract (`q` float32 `[rows, n/128, 128]` + `d` float32 holding fp16 values, or
the values `q * d` -- float32 by default, or any of fp32 / fp16 / bf16 for a fake-quant forward). `ready` is passed
as a `[M, 128]` tile (group g uses row g % M): `[ng, 128]` and the serve's batched `[rows, ng, 128]` without a copy.

**Contract (owner's ruling 2026-12-20: the format fixes decode, not encode).** The bits need not equal the torch
path's: the kernel sums per lane then over a fixed xor-butterfly (deterministic run to run, not torch's order) and
picks the level by `|w| <= m d` against the midpoints m instead of dividing. The trainer serves, and the exporter
writes, whatever the kernel returns, so an export decodes to exactly what training served. Acceptance
(`tests/test_ktq3_cuda.py`):
- validity: every q in {0, +-1, +-2, +-3, +-5}; `d == fp16(d)`; `d == 0` groups have `q == 0`; no NaN / inf;
- determinism: two runs bit-identical; values output `== q * d` in every out dtype;
- optimality vs torch (float64 error of the returned q, d per group): `e_fused <= e_torch (1 + 1e-5) + 1e-30` on
  >= 99.9 % of groups, and total fused error <= total torch error x (1 + 1e-6);
- export round trip: a tiny qwen35 student trained and exported on CUDA with the kernel on -> the GGUF's KTQ3_0
  bytes = `Latent.grid_payloads()` and decode + unfold to exactly `Latent.served()`.

Measured 2026-12-20, RTX 3090 (idle; training paused), all 176 tensors of the 4B r15 arm's K-FAC seed latents
(`ktq3_4b/seeds/r15`, fp16, 3.31 G weights, 25.9 M groups), `iters` = 4, weighted = a fixed heavy-tailed per-column
importance (`ktq3_cuda.seed_importance`); `python -m omk_qad.ktq3_cuda r15 --seeds DIR --json OUT`:

| | plain | weighted |
|---|---|---|
| torch path, s per full pass | 14.69 | 13.53 |
| fused (q, d), s per full pass | **0.061** | **0.072** |
| fused values (q * d in the latent dtype), s | 0.062 | 0.070 |
| groups whose (q, d) differ from torch | 1.0e-6 | 7.7e-4 |
| groups with e_fused <= e_torch (1 + 1e-5) | 99.99996 % | 99.99972 % |
| groups strictly better than torch | 4.2e-7 | 3.8e-4 |
| max / mean relative error gap (fused - torch) / torch | 7.0e-4 / 2.7e-11 | 0.218 / 1.4e-8 |
| total error torch / fused | 10490.7114257 / 10490.7114264 | 1959.41351 / 1959.41354 |
| total ratio fused / torch | 1 + 5.8e-11 | 1 + 1.4e-8 |

~210 x the torch path; 46-54 G weights/s, i.e. ~0.5-0.6 s per rounding pass of a 27 B student (27 G weights,
torch ~120 s). The kernel is ALU-bound (15 alternation passes x 16 weights per lane), not memory-bound: the memory
floor is ~4 B / weight (fp16 in, fp16 out: ~0.015 s for the 4B set), the measured pass ~4x that. The rare worse
groups are the alternation landing on a different fp16 d from a near-tie, both ways (as many groups come out better).

### 7.1 Refinement (2026-12-20, owner: "do the refinement")

- **Early exit at the d fixed point + branch-free level** (`(m > t1) + (m > t2) + (m > t3) + 2 (m > t4)`; a `?:` ladder
  compiled to branches once the levels stopped being stored, 1.7x slower). Proven bit-identical to the 0abb90122
  kernel (q, d and the values) on all 176 seed tensors, plain and weighted: `python -m omk_qad.ktq3_cuda
  r15-identity --seeds DIR --ref-src <0abb90122 ktq3 sources>`; `test_fused_r15_early_exit_is_exact` builds that
  reference from git. On the 3090 the exit itself buys ~nothing (a warp of 4 groups rarely converges before pass 5;
  a per-group exit split the warp and was slower); it is free and exact, and may matter where compute is the larger
  share (Blackwell, ~2x the bandwidth).
- **Which start wins** (`r15-starts`, 176 tensors, 25.9 M groups): plain 1.0 / 0.9 / 0.8 = 17.0 / 29.2 / 53.8 %,
  weighted 28.8 / 27.7 / 43.5 %. Every start wins a large share; no proper subset passes the acceptance (best,
  {0.9, 0.8}: 91.9 % plain / 89.4 % weighted of groups no worse than torch, total error +0.15 % / +0.50 %), so all three
  stay. 0.8, the smallest, winning most suggests a 0.7 start could find still better fits -- a result change, not
  taken (the owner's call).
- **Lanes per group** (`lpg` 4 / 8 / 16, a template; the sum order, so the bits, depend on it): 4 is ~5 % faster than
  8 on the 3090, 16 slower. 8 stays the default (the 0abb90122 bits); 4 passes the acceptance too (tests).

3090, idle, 176 seed tensors (3.31 G weights), iters 4, kernel time only (least of 5 per tensor), measured
streaming-read roofline 463.6 GB/s; floor = bytes moved (fp16 latent in, q float32 + d out / values fp16 out) / it
(`r15-bench --lpg 4,8,16 --ref-src ...`):

| | 0abb90122 | **lpg 8 (default)** | lpg 4 | floor |
|---|---|---|---|---|
| plain (q, d), s / Gw/s / % of floor speed | 0.0582 / 56.9 / 74 % | **0.0582 / 56.9 / 74 %** | 0.0554 / 59.8 / 78 % | 0.0431 |
| weighted (q, d) | 0.0699 / 47.4 / 62 % | **0.0610 / 54.3 / 71 %** | 0.0594 / 55.8 / 73 % | 0.0431 |
| plain values (fp16) | 0.0575 / 57.6 / 50 % | **0.0552 / 60.0 / 52 %** | 0.0526 / 63.0 / 54 % | 0.0286 |
| weighted values (fp16) | 0.0738 / 44.9 / 39 % | **0.0655 / 50.6 / 44 %** | 0.0626 / 52.9 / 46 % | 0.0286 |

So the (q, d) path is within 1.35-1.4x of the memory floor and the values path within 1.9-2.3x (fewer bytes, the
search costs the same): still ALU-bound on the 3090, 15 alternation passes x 16 weights per lane. bs2 (RTX PRO 6000
Blackwell, sm_120, CUDA 12.8; compiles clean): `omk_qad/recipes/ktq3/bs2_r15_bench.sh [GPU]` runs the tests, this
benchmark and the torch-vs-fused sweep in one command.

## 8. ggml type id

**151, provisional** (opencoti op-476 / roadmap row 57.150, 2026-12-20: "use 151 provisionally"). opencoti's
`GGML_TYPE_*` ids in use (ggml.h:398-477): 0-3, 6-30, 34, 35, 39-51, 142-150 (4, 5, 31-33, 36-38 retired;
52-141 unused; `GGML_TYPE_COUNT` = 151). Upstream llama.cpp ends at Q2_0 = 42 (COUNT 43). `general.file_type`
(`LLAMA_FTYPE_MOSTLY_KTQ3_0`): 151 provisional (opencoti uses 141-143). Both are constants in
`ktq3_codec.TYPE_ID_TBD` / `FILE_TYPE_TBD`; a final id is one edit there plus a re-export.

## 9. The same work on PTQ1_0 / PQ2_0 (bm-934, owner 2026-12-21)

"Make sure all the fixes and optimizations done for KTQ3 are implemented for PTQ1/PQ2 kernels and pipeline." The
ternary path already had CUDA kernels (bm-930, `omk_qad/tern_cuda.py`, default on: `tern_mask` = threshold + codes +
the TERMS of the scale sums, torch's own `sum` for the sums, torch ops for the fp16 scale and the block layout;
`tern_unfold` = decode + Hadamard unfold + signs + column gather in shared memory). Training encodes every trained
ternary latent once per step and unfolds it twice (forward + checkpoint recompute); the export re-reads the payloads
and repacks PQ2_0 -> PTQ1_0 on the CPU. `top:K` is the only ternarizer any run uses (`opt` stays torch-only).

| KTQ3_0 fix / optimisation | PTQ1_0 / PQ2_0 | done |
|---|---|---|
| whole encode in ONE kernel, no temporaries | applies: `tern_encode` = threshold, codes, both sums, division, fp16 d, the PQ2_0 block | yes |
| fixed-order (deterministic) reductions | applies, stronger: the sums run in **torch's own order** (lane l = elements 4l..4l+3 left to right, then the halving tree; `python -m omk_qad.tern_cuda order`), so the bytes are the torch path's | yes |
| reads the latent in its own dtype (fp16 / bf16 / fp32) | applies (exact conversion; no float32 copy) | yes |
| values out in the serve dtype | applies to the unfold: rounded once in the kernel, `== .to(dtype)` | yes |
| warp-uniform exact early exit | no alternation in `top:K`; the exact analogue: the radix select skips the float32 bits every fp16 / bf16 value has zero (18 / 15 steps instead of 31; th is always one of the values) | yes |
| branch-free level ladder | no levels (sign x keep); the threshold is a 31-step bitwise radix select by warp ballots (was a 128 x 4 compare-count loop) | yes |
| lanes per group 4 / 8 / 16 | no: the bit-identity pins torch's 32-lane order; the kernel is no longer the cost | no |
| acceptance: validity / error <= torch / determinism | stronger: **bit-identical** to `pack("PQ2_0", *ternarize(...))` | yes |
| export round trip | the fused export writes the same GGUF bytes as the default path (`test_fused_ptq1_export_is_the_default_paths_file`); the PTQ1_0 repack runs on the payload's GPU | yes |
| codec, golden vectors, spec | exist since T1 (`ternary.pack/unpack`, C-port and shipped-GGUF tests) | n/a |
| one-warp unfold (new here) | `tern_unfold` for Hadamard blocks 128..1024: lane l holds columns l + 32 j, stages 1..16 by `shfl_xor`, the rest in registers, coalesced I/O, no shared memory | yes |

Everything is behind **`OMK_QAD_TERNARY_FUSED=1`** (default off; `OMK_QAD_TERNARY_KERNEL_VERIFY=N` cross-checks the
first N calls of a run against torch as before). Acceptance: `tests/test_tern_cuda.py` (238 tests: every bm-930 case
also on the fused encode at fp32 / fp16 / bf16 input, every group count 1..80, both unfold kernels at every block
and out dtype, the 4B ptq1 arm's seed latents layers 0-1, the GPU repack, the CUDA PTQ1_0 export round trip) and
`tests/test_ternary_serve_batch_cpu.py` on CUDA (served fp32 / bf16 / fp16 == the default path). On real tensors:
`python -m omk_qad.tern_cuda identity --seeds DIR`, every serve call plain and weighted, fused == two-kernel == torch
byte for byte and both unfolds == `.to(dtype)`: the Qwen4-27B ternary v2 seeds (`seeds_seqa_full`, all 120 routed-
expert tensors, 24.16 G weights, 5760 calls, 377 M groups) and the 4B ptq1 seeds layers 0-1: **0 mismatches**.

Measured 2026-12-21, bs2 RTX PRO 6000 Blackwell (sm_120, CUDA 12.8, torch 2.10; host CPU busy with a build),
`python -m omk_qad.tern_cuda bench --seeds DIR` (raw JSON: `omk_qad/recipes/ktq3/bench/tern_fused_bs2_20261221_*.json`): seconds per full pass, the serve's batched calls (8 experts a call),
fp16 latents, bf16 out; torch extrapolated from 6 tensors (1.21 G weights, same per-weight rate on 4B layers 0-1):

| 27B routed experts, 24.16 G weights | torch | bm-930 two-kernel (default) | fused | fused vs default |
|---|---|---|---|---|
| encode plain / weighted, s | 2.54 / 2.36 | 0.544 / 0.587 | **0.092 / 0.100** | 5.9x |
| unfold to bf16, s | 1.64 | 0.273 / 0.266 | **0.058 / 0.058** | 4.6x |
| one training step (1 encode + 2 unfolds, weighted), s | 5.6 | 1.12 | **0.22** | 5.2x |

So the 27B ternary v2 run's ~26.5 s step spent ~1.1 s (~4 %) in ternary rounding + unfold per rank with the bm-930
kernels; fused it is ~0.2 s (~0.9 s, ~3.5 % of a step, saved). Rates: encode 242-262 G weights/s, unfold 415 G
weights/s (~0.95 TB/s moved). 4B ptq1 layers 0-1 (0.2 G weights, one call per tensor): encode 0.0056 -> 0.0007 s,
unfold 0.0022 -> 0.0004 s (weighted).

Not ported (report only): the inference mat-vec kernels (llama.cpp / opencoti own them); the KTQ3_0 grid serve
(`Latent._served_grid`) still unfolds with torch's `HadamardBasis.unfold` (~15 G weights/s here) -- the one-warp
unfold would take ~4x off it if r15 training ever matters at 27B (it needs a float-values entry, not a PQ2_0
payload).
