# SPDX-License-Identifier: Apache-2.0
r"""Re-teach a QAD eval set with a GGUF: the same windows and scored positions, another model's top-K as the teacher.

``omk_qad.gguf_score`` scores a GGUF against the teacher whose top-K the eval set holds. A quant of ANOTHER model (the
unpruned base, a vendor's file) scored on that set mixes its quantization error with the distance between the two
models. This writes an eval set with the same tokens and roles whose teacher is a reference GGUF of that other model
(its BF16 / Q8_0 file, run by ``llama_topk``), so ``gguf_score --eval`` on the result reads quantization error only.

  python -m omk_qad.gguf_reteach --gguf REF.gguf --eval CACHE/eval.pt --bin llama_topk --n-vocab 248320 \
      --stride 10 --parts DIR --out eval.ref.s10.pt

The result holds only the chosen rows (``source_rows`` names them in the source set), ``idx`` / ``val`` are the
reference's top-K (K = the source set's) at the scored positions and zero elsewhere. Every finished row is kept in
``--parts`` (one file a row): a stopped run continues, and a later run at a smaller stride reuses them.
``--shard I/N`` runs N processes on one parts directory; a last run without ``--shard`` assembles the result.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from .gguf_teacher import GGUFTeacher


def chosen_rows(role: torch.Tensor, stride: int, order: str, max_rows: int) -> list[int]:
    """The rows ``gguf_score`` takes for the same ``--stride`` / ``--order`` / ``--max-rows``."""
    rows = list(range(0, role.shape[0], max(1, stride)))
    if order == "scored":
        per_row = (role[:, 1:] > 0).sum(1).tolist()
        rows.sort(key=lambda r: -per_row[r])
    return rows[:max_rows] if max_rows else rows


def _part(parts: Path, r: int) -> Path:
    return parts / f"row_{r:05d}.npz"


def reteach(gguf: str, eval_pt: str, out: str, parts: str, binary: str = "", n_vocab: int = 262144,
            device: str = "cuda:0", ngl: int = 999, threads: int = 16, stride: int = 1, order: str = "index",
            max_rows: int = 0, shard: tuple[int, int] = (0, 1), topk: int = 256, teacher=None, log=print) -> dict:
    """Write ``out`` (see the module docstring); ``teacher`` replaces the llama_topk process (tests)."""
    ev = torch.load(eval_pt, weights_only=False)
    x_all, role_all = ev["x"], ev["role"]
    k = ev["idx"].shape[-1]
    if topk < k:
        raise SystemExit(f"GGUF_RETEACH --topk {topk} < the eval set's K {k}")
    seq = x_all.shape[1]
    rows = chosen_rows(role_all, stride, order, max_rows)
    pdir = Path(parts)
    pdir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not _part(pdir, r).exists()]
    mine = todo[shard[0]::shard[1]]
    g = teacher
    try:
        for n, r in enumerate(mine):
            want = (role_all[r].long()[1:] > 0)[None]
            end = int(want[0].nonzero().max()) + 2 if want.any() else 0  # nothing is scored after it (causal model)
            idx = np.zeros((max(end - 1, 0), k), np.int32)
            val = np.zeros((max(end - 1, 0), k), np.float16)
            if end:
                if g is None:
                    g = GGUFTeacher(gguf, seq + 8, topk, n_vocab, binary, ngl=ngl, threads=threads, device=device)
                w = want[:, : end - 1]
                gi, gv, _ = g(x_all[r : r + 1, :end].long(), w)
                m = w[0].numpy()
                idx[m] = np.asarray(gi[0])[m][:, :k]
                val[m] = np.asarray(gv[0])[m][:, :k].astype(np.float16)
            tmp = _part(pdir, r).with_suffix(".tmp.npz")
            np.savez(tmp, idx=idx, val=val, end=np.int64(end))
            os.replace(tmp, _part(pdir, r))
            log(f"row {r + 1}/{x_all.shape[0]} ({n + 1}/{len(mine)}) scored positions {int(want.sum())} end {end}")
    finally:
        if g is not None and teacher is None:
            g.close()
    missing = [r for r in rows if not _part(pdir, r).exists()]
    res = {"gguf": gguf, "eval": eval_pt, "rows": len(rows), "missing": len(missing), "stride": stride,
           "order": order, "k": k, "out": ""}
    if missing:  # another shard's rows are still to come
        return res
    idx = torch.zeros((len(rows), seq - 1, k), dtype=ev["idx"].dtype)
    val = torch.zeros((len(rows), seq - 1, k), dtype=ev["val"].dtype)
    for i, r in enumerate(rows):
        with np.load(_part(pdir, r)) as p:
            e = int(p["end"])
            if e:
                idx[i, : e - 1] = torch.from_numpy(p["idx"]).to(idx.dtype)
                val[i, : e - 1] = torch.from_numpy(p["val"]).to(val.dtype)
    sel = torch.tensor(rows)
    new = {key: v for key, v in ev.items() if key not in ("x", "role", "idx", "val", "family")}
    new.update(x=x_all[sel].clone(), role=role_all[sel].clone(), idx=idx, val=val, family=ev["family"][sel].clone(),
               source_rows=rows, source_eval=eval_pt, teacher_gguf=gguf)
    tmp = out + ".tmp"
    torch.save(new, tmp)
    os.replace(tmp, out)
    res.update(out=out, scored=int((new["role"][:, 1:] > 0).sum()))
    return res


def main(argv: list[str] | None = None) -> None:
    """CLI: see the module docstring."""
    ap = argparse.ArgumentParser(prog="python -m omk_qad.gguf_reteach", description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True, help="the reference model's GGUF (a split file: its first part)")
    ap.add_argument("--eval", required=True, help="the source eval.pt (tokens, roles, K)")
    ap.add_argument("--out", required=True, help="the re-taught eval set")
    ap.add_argument("--parts", required=True, help="directory of the per-row results (resume, shards)")
    ap.add_argument("--bin", required=True, help="llama_topk binary")
    ap.add_argument("--n-vocab", type=int, default=262144)
    ap.add_argument("--topk", type=int, default=256, help="top-K asked of the engine (>= the eval set's K)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ngl", type=int, default=999)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--order", choices=("index", "scored"), default="index")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args(argv)
    res = reteach(a.gguf, a.eval, a.out, a.parts, a.bin, a.n_vocab, a.device, a.ngl, a.threads, a.stride, a.order,
                  a.max_rows, tuple(int(v) for v in a.shard.split("/")), a.topk, log=lambda m: print(m, flush=True))
    print(res, flush=True)
    print("GGUF_RETEACH " + ("OK" if res["out"] else f"PARTIAL missing {res['missing']}"), flush=True)


if __name__ == "__main__":
    main()
