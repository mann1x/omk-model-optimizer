# KTQ3_0 (v2, r15s16) — two trit planes, fp16 D per 256 x 3-bit k per 16 (bm-934)

Status: **draft spec v2, ggml type id provisional (151)**. Owner ruling 2026-12-22 07:03 CET ("replace the old
one"): KTQ3_0 **is** this block; the v1 r15 block (54 B per 128, one fp16 d) is retired, see
[`ktq3_0_r15_retired.md`](ktq3_0_r15_retired.md). Layout agreed with opencoti (mail #3197 / #3198).

- Reference codec: `omk_qad/ktq3_codec.py` (numpy, bit-exact; `FORMAT_VERSION = 2`).
- Golden vectors: `omk_qad/tests/data/ktq3_0_golden.{npz,ktq3,f32,q8}` (generator `omk_qad/recipes/ktq3/ktq3_golden.py`).
- Exporter: `python -m omk_qad.train --phase export ... --grid-table r15s16 --ternary-type KTQ3_0 --gguf OUT`.
- Reference check: `omk_qad/recipes/ktq3/ktq3_ref_check.py` (KTQ3_0 GGUF vs the dense / F16 export of the student).

## 1. Values

Per super-block of 256 weights, one fp16 super-scale `D`; per sub-block of 16 weights a 3-bit `k_j ∈ 1..8`; per
weight two trits:

    w[i] = D * k_j / 8 * (3 * t1[i] + 2 * t2[i]),   j = i / 16,   t1, t2 ∈ {-1, 0, +1}
         = d_j * q[i],                              q ∈ {0, ±1, ±2, ±3, ±5}

The 9 trit pairs map one-to-one onto the 9 levels (`q = 3 t1 + 2 t2`, the r15 table, unchanged from v1):

| q  | -5 | -3 | -2 | -1 | 0 | +1 | +2 | +3 | +5 |
|----|----|----|----|----|---|----|----|----|----|
| t1 | -1 | -1 |  0 | -1 | 0 | +1 |  0 | +1 | +1 |
| t2 | -1 |  0 | -1 | +1 | 0 | -1 | +1 |  0 | +1 |

`d_j = D * k_j / 8` is exact in fp32 (an fp16 value times an integer ≤ 8, divided by 8), and so is `d_j * q` (|q| ≤ 5):
the decoded value is one exact fp32 number per weight, whatever the order of the products. The levels per sub-block
are {0, ±1, ±2, ±3, ±5} × d_j, so the 3-bit k gives every 16 weights its own scale in eighths of D.

Bits: 2 × 256 trits in 2 × 52 B (5 trits / byte, 3.25 bpw) + 6 B of k (0.1875 bpw) + 2 B of D (0.0625 bpw) =
**112 B per 256 weights = 3.5 bpw** (v1: 3.375).

The weights live in the same **Hadamard-folded basis** as PTQ1_0 (`prism.hadamard.*` KVs; the KTQ3_0 tensors are
listed in `prism.hadamard.weight_names`): the runtime rotates the activation exactly as it does for PTQ1_0.

## 2. Block layout (112 bytes per 256 weights)

```c
#define QK_KTQ3_0 256
typedef struct {
    uint8_t   qs1[48];  // plane 1 (weight 3): weights 0..127's PTQ1_0 qs[24], then weights 128..255's qs[24]
    uint8_t   qh1[4];   // plane 1: weights 0..127's PTQ1_0 qh[2], then weights 128..255's qh[2]
    uint8_t   qs2[48];  // plane 2 (weight 2), same packing
    uint8_t   qh2[4];
    uint8_t   sc[6];    // 16 x 3-bit c_j = k_j - 1, little-endian bit stream: c_j = bits 3j..3j+2,
                        // c_0 = bits 0..2 of sc[0]; sub-block j = weights 16j..16j+15
    ggml_half D;        // super-scale, offset 110
} block_ktq3_0;
static_assert(sizeof(block_ktq3_0) == 112, "wrong ktq3_0 block size/padding");
```

Offsets: qs1 0, qh1 48, qs2 52, qh2 100, sc 104, D 110. 112 is a multiple of 4 and of 16, so every block — and every
plane — starts 4-byte aligned (v1's 54 B block was only 2-byte aligned); `D` at offset 110 is 2-byte aligned.

**Plane packing.** Each 128-weight half `h ∈ {0, 1}` of a plane — `qs[24h .. 24h+23]` + `qh[2h .. 2h+1]` — is
**byte-identical to the first 26 bytes of a `block_ptq1_0`** holding those 128 trits (`omk_qad.ternary.pack("PTQ1_0")`,
opencoti `quantize_row_ptq1_0_ref`): `ktq3_codec.pack_plane128` is v1's `pack_plane` unchanged, and
`ktq3_codec.to_ptq1_0_block(raw, plane, half)` (those 26 bytes + D) is a valid PTQ1_0 block of trits × D (tested against
omk's PTQ1_0 reader and the C port in `tests/test_ternary.py`). With `u = t + 1 ∈ {0, 1, 2}`, within one half:

- `qs[m]`, m = 0..15: elements `m + 16 n`, n = 0..4, first (n = 0) most significant: `v = Σ u · 3^(4-n)`
- `qs[16 + m]`, m = 0..7: elements `80 + m + 8 n`, same digit order
- `qh[h']`, h' = 0..1: elements `120 + h' + 2 m`, m = 0..3: `v = 3 · Σ u · 3^(3-m)`
- the byte stores `ceil(v · 256 / 243)`; digit n of byte b is `((b · 3^n) & 0xFF) · 3 >> 8`.

(This reading of #3198 — the two halves' qs concatenated, then the two halves' qh — was sent to opencoti for
confirmation; if they read it otherwise only `pack_plane` / `unpack_plane` change.)

**Sub-scales.** `sc` is the 48-bit little-endian integer `Σ_j c_j << 3j` stored in 6 bytes: e.g. c_2 occupies bits 6..8,
straddling sc[0] (bits 6, 7) and sc[1] (bit 0). Decode: `c_j = (word >> 3j) & 7`, `k_j = c_j + 1`.

**All-zero super-block.** Stored D = 0, q = 0 (all trits 0, i.e. u = 1), c = 0 (sc all zero). Decodes to zeros.
The codec's `pack` refuses a D = 0 block with any non-zero code or k ≠ 1, so this is the only D = 0 encoding.

## 3. Encode

The encoder of record is the trainer's: `omk_qad.ternary.subscale_full(x, "r15s16", ready)` =
`ternary._subscale_quant` (or, with `OMK_QAD_GRID_KERNEL=1` on CUDA, the bit-exact kernel
`ktq3_cuda.table_quant_r15s16`, commit 757458bdf), whose `q * d` is what `grid_quant(table="r15s16")` serves. The
exporter stores that call's `(q, D, k)` (`ktq3_codec.from_trainer`), so a KTQ3_0 GGUF holds exactly what a
`--grid-table r15s16` student was served with. The search, per row of folded weights `w` with importance `imp`
(`ternary.clamped_importance` of the imatrix columns, or 1):

1. Per 16-sub-block: from each start `f0 ∈ (0.45, 0.6, 0.75, 0.9, 1.05)`, `s = amax · f0 / 5`, then `iters + 2` (= 6)
   times `q = nearest(w / s)`; `s' = Σ imp·q·w / max(Σ imp·q·q, tiny)`, kept if > 0; then `q = nearest(w / s)` and
   `err = Σ imp (q s − w)²`. The start with the smallest err wins (strict `<`, earlier start wins ties).
   `nearest`: the r15 level nearest to |w/s|, **ties to the smaller magnitude** (midpoints 0.5, 1.5, 2.5, 4.0,
   `bucketize(right=False)`), with w/s's sign.
2. Per 256-super-block, for each `f ∈ (1.0, 0.94, 0.88)`: `D = max(fp16(f · max_j s_j), tiny)`,
   `k_j = clamp(round(s_j / D · 8), 1, 8)`, `d_j = D k_j / 8`, `q = nearest(w / d_j)`, `err = Σ imp (q d_j − w)²`
   over the 256; the f with the smallest err wins (strict `<`).
3. A super-block whose D ≤ float32 `tiny` (all-zero or underflowing weights) serves q = 0 and is stored D = 0, k = 1.

`ktq3_codec.encode_given(x, D, k)` is step 2's last rounding for a known (D, k) — what a runtime
`quantize_row_ktq3_0_ref` needs if it brings its own scale search (llama-quantize from an F16 source is not the
intended path: KTQ3_0 is a QAD export format). `ktq3_codec.quantize(x, importance)` is the whole encoder.

**Signed zeros.** The trainer's level rounding is `level · sign(x)`, so a negative weight that rounds to level 0 is
served as `-0.0`; KTQ3_0 stores code 0 and decodes `+0.0`. The two are the same weight (equal as values, and every
product / sum with them is equal); bit-level comparisons in the tests treat ±0 as equal and every other bit exactly.

## 4. Decode

    y[i] = fp32(D) * k_j / 8 * (3 * (u1[i] - 1) + 2 * (u2[i] - 1))       (exact in fp32, any evaluation order)

Reference: `ktq3_codec.decode` (numpy). CPU port = four PTQ1_0 half-plane digit loops (`dequantize_row_ptq1_0`'s) per
block, combined as `3·t1 + 2·t2`, times `D · k_j / 8`. A dequant to fp16 rounds once (`fp16(y)`); note `|y|` can
exceed fp16's range only when D is near fp16's maximum (golden row 2: D = 65504, values to 327520 — inf in fp16).

## 5. Integer dot product (q8_1 activations)

With raw digits `u = t + 1 ∈ {0,1,2}` and `p = 3 u1 + 2 u2 ∈ {0..10}` (formed on four packed bytes at once,
`p_word = u1_word * 3 + u2_word * 2`, no carry: one dp4a per 4 weights, as v1 / PTQ1_0):

    Σ_{i ∈ sub-block j} q_i a_i = Σ p_i a_i − 5 Σ a_i            (exact int32: |sumi_j| ≤ 5 · 127 · 16)

A q8_1 block (32 activations, scale d_a) covers sub-blocks j = 2m, 2m+1, so its two integer sums combine with their
k exactly in int32 before any float:

    isum_m = k_{2m} · sumi_{2m} + k_{2m+1} · sumi_{2m+1}            (|isum_m| ≤ 2 · 8 · 10160)
    acc   += fp32(D) / 8 · d_a · isum_m                              (per 32-block, in block order)

`Σ a_i` over 16 is not in a stock q8_1 block (it stores d·Σ over 32): a kernel either sums the 16 bytes itself (one
dp4a against 0x01010101 per word) or uses a layout carrying per-16 sums. Golden vectors carry `sumi` [rows, 32]
per 16-sub-block (the integers every backend must reproduce) and `dot_ref` (float64-accumulated reference).

## 6. Golden vectors

`omk_qad/tests/data/ktq3_0_golden.*`, 10 rows × 512 weights (2 blocks, 224 B per row), same deliverable shape as v1's
(mail #3083): `.npz` (q, D, k, d, raw, values, x, xq, xd, xs, sumi, dot_ref), `.ktq3` (raw blocks), `.f32` (decoded
values), `.q8` (per 32: fp16 d, 2 zero bytes, 32 int8). Edge cases: every level and every k (row 0), the all-zero
super-block and a zero sub-block inside a non-zero super-block (rows 1, 5, 8), fp16 D extremes 2^-24, 2^-20, 2^-14,
65504 (rows 2, 3), d = 1 and d = 1/16 (row 4), and the trainer encoder on Gaussian / Laplace / sparse / weighted rows
(5..9). Details in the generator's docstring; `tests/test_ktq3_codec_cpu.py` rebuilds and checks them.

## 7. Reference export: Qwen3.5-4B r15s16 C2 step 800

Exported 2026-12-22 on the CPU (torch path, no GPU): `ktq3_4b/gguf/Qwen3.5-4B-r15s16-c2-step800-KTQ3_0.gguf`
(2 123 302 656 B, sha256 `481542e5f83fd81a001de86ae4d3e7883eb186f137ae5bce9b9ffe7d5a13beb6`; 152 KTQ3_0, 48 Q4_K, 48 Q8_0,
1 Q5_K, 177 F32 tensors; the exporter's own read-back verify: 426 / 426). Checked with
`ktq3_ref_check.py --hf <dense fp32 export> --ref-gguf Qwen3.5-4B-r15s16-c2-step800-F16.gguf --unfold-recip`
(report `ktq3_4b/ktq3_v2/r15s16-c2-step800/ref_check.json`) against the same checkpoint's F16 twin, which
`qad_rerun.sh select` produced on CUDA with `OMK_QAD_GRID_KERNEL=1`:

- **Every non-KTQ3_0 tensor (274: Q4_K / Q5_K / Q8_0 / F32) is bit-identical** to the F16 twin after its fp16 rounding.
- **KTQ3_0: 394 378 of 2 705 326 080 values (0.015 %) differ** after fp16 rounding (max |diff| 0.0051; 3 of 152
  tensors exact). They are NOT unfold round-off: with the plain CPU unfold (`x / sqrt(512)`) 10^7 values differed;
  unfolding with CUDA's `x * (1.0f / sqrt(512))` (torch's CUDA division by a scalar) leaves only whole 512-column
  Hadamard blocks of single rows, i.e. weights whose folded sub-block was ENCODED differently: 1 140 of 169 M
  sub-blocks differ from the folded dense export by more than 1 % of their scale (plus sub-blocks whose D / k choice
  differs by less).
- Cause: the export ran the encoder's torch path on the CPU, the F16 twin on CUDA (the bit-exact kernel = torch's CUDA
  reduction order). `_subscale_quant`'s 16- and 256-sums round differently in the two orders, and near-ties in the
  start / super-scale choice (strict `<`) then pick another (q, D, k). Both are valid fits of the same latent; the
  codec itself is exact (decode == the serve's q * d bit for bit, signed zeros aside, on every path tested).
- A bit-identical KTQ3_0 needs the export in the serve's order: `--device cuda` with `OMK_QAD_GRID_KERNEL=1` (as the
  F16 twin), or a CPU re-encode in CUDA's order (`omk_qad/recipes/ktq3/r15s16_cuda_order_check.py` emulates it; its run
  was deferred for a GPU measurement on the host).

## 8. ggml type id

**151, provisional** (opencoti op-476 / roadmap row 57.150, 2026-12-20: "use 151 provisionally"), kept for v2: the
v1 block never shipped beyond the opencoti gate. `general.file_type` (`LLAMA_FTYPE_MOSTLY_KTQ3_0`): 151 provisional.
Both are constants in `ktq3_codec.TYPE_ID_TBD` / `FILE_TYPE_TBD`; a final id is one edit there plus a re-export.
`ternary.register_gguf_types` registers gguf-py's size entry as (256, 112).

## 9. History

- v1 (2026-12-19 .. 12-22): r15, 54 B per 128, one fp16 d — [`ktq3_0_r15_retired.md`](ktq3_0_r15_retired.md), with
  its CUDA mat-vec prototype measurements (§6), the fused r15 training kernel (§7) and the PTQ1_0 / PQ2_0 port (§9).
- v2 (2026-12-22): r15s16 ("r15S256s16", owner 2026-12-21 20:37 CET: +1.24 dB median K-FAC over r15 on the 12 screen
  tensors), the trainer's grid since `qad_rerun.sh`; CUDA rounding kernel `ktq3_cuda.table_quant_r15s16`,
  bit-exact with the torch path (`tests/test_ktq3_r15s16_cuda.py`).
