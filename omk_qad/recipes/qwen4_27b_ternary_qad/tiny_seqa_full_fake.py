# SPDX-License-Identifier: Apache-2.0
"""Stand-in interpreter for tiny_seqa_full_runner_check.sh: bs2_seqa_full.sh runs it as SQF_PY.

``-m omk_qad.kfac_seqa collect``: a tiny MoE student through the REAL kfac_seqa pieces (SeqAcc, kfac's eager experts
loop, run_pass with its drain / snapshot / resume, _save_layer, DONE.json), one forward per window (sleep: a window
takes time). ``-m omk_qad.kfac_round``: a stub with kfac_round's control / drain / per-layer done-marker / report
behaviour (deterministic numbers: the sequential seeds are 0.93x the current ones under the student's A).
Everything else (``kfac_seqa merge``, seqa_full_util.py, ``-c``) runs on the real interpreter.
"""

import json
import os
import sys
import time
import types
from pathlib import Path

REAL = os.environ["FAKE_REAL_PY"]


def arg(argv, name, default=None):
    """Value of ``--name``."""
    return argv[argv.index(name) + 1] if name in argv else default


def fake_collect(argv):
    """kfac_seqa collect on a tiny student, real snapshot / resume machinery."""
    import torch
    import torch.nn.functional as F

    from omk_qad import kfac, kfac_seqa
    from omk_qad.runctl import atomic_json, open_run

    out, spec, windows = Path(arg(argv, "--out")), arg(argv, "--layers"), int(arg(argv, "--windows"))
    sel = kfac_seqa.parse_layers(spec, 10**6)
    out.mkdir(parents=True, exist_ok=True)
    _lock, ctl, state = open_run(out, "fake kfac_seqa", log=lambda m: print(m, flush=True))
    base = json.loads((Path(arg(argv, "--match-factors")) / "meta.json").read_text())
    want = {"keys": arg(argv, "--keys"), "windows": windows, "init_latents": arg(argv, "--init-latents")}
    if not (out / "meta.json").exists():
        (out / "meta.json").write_text(json.dumps({"args": want, "cache_identity": base["cache_identity"],
                                                   "rows": base["rows"]}))
    torch.manual_seed(0)
    n_layers, e, h, i = 4, 4, 8, 6
    routers = [torch.randn(e, h) for _ in range(n_layers)]
    experts = []
    for _ in range(n_layers):
        ex = types.SimpleNamespace(num_experts=e, hidden_dim=h, intermediate_dim=i, act_fn=F.silu,
                                   gate_up_proj=torch.randn(e, 2 * i, h).bfloat16(),
                                   down_proj=(torch.randn(e, h, i) * 0.1).bfloat16(), _kfac=None)
        ex.fwd = types.MethodType(kfac._experts_forward, ex)
        experts.append(ex)
    emb = torch.randn(50, h)
    todo = [j for j in sel if not (out / f"layer_{j:02d}.pt").exists()]
    if todo:
        accs = {j: kfac_seqa.SeqAcc(experts[j], torch.device("cpu"), ["gu_A", "dn_A"]) for j in todo}
        for j, acc in accs.items():
            experts[j]._kfac = acc

        def forward(w):
            g = torch.Generator().manual_seed(1000 + w)
            x = emb[torch.randint(0, 50, (32,), generator=g)].bfloat16()
            with torch.no_grad(), kfac_seqa.amp(torch.device("cpu")):
                for r, ex in zip(routers, experts):
                    lg = F.linear(x, r)
                    idx = lg.topk(2, -1).indices
                    x = x + ex.fwd(x, idx, lg.float().softmax(-1).gather(1, idx).to(x.dtype))
            time.sleep(float(os.environ.get("FAKE_WINDOW_S", "0.05")))
            return 32

        ident = {"layers": todo, "keys": ["gu_A", "dn_A"], "args": want}
        ok, pos = kfac_seqa.run_pass(forward, windows, accs, out / kfac_seqa.SNAPSHOT, ident, ctl,
                                     lambda m: print(m, flush=True), float(os.environ.get("FAKE_SNAP_S", "1.0")))
        if not ok:
            print("KSEQ_DRAINED (fake)", flush=True)
            sys.exit(75)
        for j, acc in accs.items():
            kfac._save_layer(acc, out / f"layer_{j:02d}.pt", {"layer": j, "positions": pos})
        snap = out / kfac_seqa.SNAPSHOT
        if snap.exists():
            import shutil

            shutil.rmtree(snap)
    atomic_json(out / "DONE.json", {"layers": sel, "files": {f"layer_{j:02d}.pt": (out / f"layer_{j:02d}.pt").stat()
                                                             .st_size for j in sel}, "args": want})
    state.update(status="done")
    print(f"KSEQ_DONE {out}", flush=True)


STEMS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def base_err(j, st):
    """A deterministic K-FAC error of layer j / stem."""
    return 0.001 * (j + 1) * (1 + STEMS.index(st))


def fake_round(argv):
    """kfac_round's contract: --control drain between layers (exit 75), per-layer done markers, the report."""
    import torch

    from omk_qad.runctl import Control

    layers = [int(x) for x in arg(argv, "--layers").replace("-", ",").split(",")]
    if "-" in arg(argv, "--layers"):
        layers = list(range(layers[0], layers[1] + 1))
    save, score = arg(argv, "--save-latents"), arg(argv, "--score-latents")
    merged = "seqa" in arg(argv, "--factors")
    ctl = Control(arg(argv, "--control"), name="fake kfac_round", log=lambda m: print(m, flush=True))
    rep = {"per_layer": {}, "score_latents": score} if score else {"per_layer": {}}
    for j in layers:
        mark = Path(save) / f"layer_{j:02d}.done.json" if save else None
        if mark is not None and mark.exists():
            rep["per_layer"][str(j)] = json.loads(mark.read_text())["per_layer"]
            continue
        if ctl.boundary() == "drain":
            print(f"KFACR_DRAINED before layer {j}", flush=True)
            sys.exit(75)
        time.sleep(float(os.environ.get("FAKE_LAYER_S", "0.3")))
        new = save is not None or (score and "seqa" in score)  # rounded on (or re-encoding) the student's A
        stems = {}
        for st in STEMS:
            b = base_err(j, st)
            final = b * (0.93 if new else 1.0) if merged else b * (1.05 if new else 1.0)
            under = b * (1.05 if new else 1.0) if merged else b * (0.93 if new else 1.0)
            stems[st] = {"final": {"kfac": final}, "under": {"final": {"kfac": under}}}
            if save:
                Path(save).mkdir(parents=True, exist_ok=True)
                torch.save({"stem": st, "layer": j, "qtype": "PTQ1_0", "method": "gptq", "basis": "folded",
                            "block": 512, "sign_tag": "s", "ternary_method": "top:86",
                            "latent": torch.full((2, 3, 4), float(j), dtype=torch.float16)},
                           Path(save) / f"layer_{j:02d}.{st}.pt")
        rep["per_layer"][str(j)] = {"stems": stems}
        if mark is not None:
            mark.write_text(json.dumps({"per_layer": {"stems": stems}}))
    rep["total"] = {"final": {"kfac": sum(s["final"]["kfac"] for v in rep["per_layer"].values()
                                          for s in v["stems"].values())}}
    rep["under"] = {"total": {}}
    Path(arg(argv, "--report")).write_text(json.dumps(rep))
    print(f"KFACR_DONE {layers}", flush=True)


def main():
    """Dispatch on the runner's command line."""
    argv = sys.argv[1:]
    mod = arg(argv, "-m")
    if mod == "omk_qad.kfac_seqa" and "collect" in argv:
        fake_collect(argv)
    elif mod == "omk_qad.kfac_round":
        fake_round(argv)
    else:
        os.execv(REAL, [REAL, *argv])


if __name__ == "__main__":
    main()
