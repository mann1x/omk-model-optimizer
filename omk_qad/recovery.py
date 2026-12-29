# SPDX-License-Identifier: Apache-2.0
"""bf16 recovery mode: train a model's own bf16 weights (no quantizer) against a different teacher.

The student's trained tensors are latents with no quantized segment: served as themselves, updated inside
backward by the same momentum-free Adafactor as QAD, written back to bf16 with stochastic rounding (no fp32
master copy: a 26B model fits one 96 GB GPU). Everything outside the training scope is frozen bf16.

Scopes (``--train-scope``):

  gemma4   the reviewed Gemma-4 MoE scope (omnimergekit gepo_brevity.lora_scope_for): every attention
           projection ``self_attn.{q,k,v,o}_proj`` and the per-layer dense MLP ``mlp.{gate,up,down}_proj``.
           The count is DERIVED from the loaded model (layers x 6 + the layers that carry a v_proj: Gemma-4's
           full-attention layers share K and V and have none), and nothing outside the regex may match:
           ``router.proj`` (opt-in, ``--train-router``), the routed experts, the embedding / head and the norms
           are not trained by accident.
  classes:<a,b,...>  census classes (attention, dense_mlp, router, routed_experts, shared_experts, ...).

Export writes the source checkpoint back with only the trained tensors replaced (every other tensor, the
vision tower included, byte for byte), under the source's own key names and shard layout.
"""

import json
import os
import re
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn

GEMMA4_SCOPE_RE = r"model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight"
GEMMA4_ROUTER_RE = r"model\.layers\.\d+\.router\.proj\.weight"


def softcap(logits: torch.Tensor, cap: float | None) -> torch.Tensor:
    """Final-logit soft capping (Gemma-4: cap * tanh(logits / cap)); identity when ``cap`` is falsy."""
    return torch.tanh(logits / cap) * cap if cap else logits


def softcap_of(model: nn.Module) -> float | None:
    """The model's final-logit soft cap (None when it has none)."""
    return getattr(model.config, "final_logit_softcapping", None) or None


def scope_params(model: nn.Module, scope: str, train_router: bool = False) -> list[str]:
    """Names of the parameters ``scope`` trains; refuses when the model does not match the scope exactly."""
    names = [n for n, _ in model.named_parameters()]
    if scope == "gemma4":
        hit = [n for n in names if re.fullmatch(GEMMA4_SCOPE_RE, n)]
        if not hit:
            raise SystemExit("REFUSE: --train-scope gemma4 matches no parameter of this model")
        layers = {int(re.search(r"layers\.(\d+)\.", n).group(1)) for n in hit}
        n_v = sum(n.endswith("self_attn.v_proj.weight") for n in hit)
        n_layers = getattr(model.config, "num_hidden_layers", len(layers))
        if len(layers) != n_layers or len(hit) != len(layers) * 6 + n_v:
            raise SystemExit(f"REFUSE: gemma4 scope matched {len(hit)} tensors over {len(layers)}/{n_layers} layers, "
                             f"expected {len(layers) * 6 + n_v} (layers x 6 + {n_v} v_proj)")
        if train_router:
            router = [n for n in names if re.fullmatch(GEMMA4_ROUTER_RE, n)]
            if len(router) != n_layers:
                raise SystemExit(f"REFUSE: --train-router matched {len(router)} router.proj, expected {n_layers}")
            hit += router
        bad = [n for n in hit if ".experts." in n or "embed" in n or "lm_head" in n or "vision" in n]
        if bad:
            raise SystemExit(f"REFUSE: gemma4 scope reached excluded tensors {bad[:4]}")
        return hit
    if scope.startswith("classes:"):
        from .census import classify_model

        want = {c for c in scope.split(":", 1)[1].split(",") if c}
        router_full = "router_full" in want  # not a census class: the whole Gemma-4 router block, see below
        want.discard("router_full")
        attn_norms = "attn_norms" in want  # not a census class either: the attention-side RMSNorm scales, see below
        want.discard("attn_norms")
        mods = {e.module for e in classify_model(model).entries if e.cls in want}
        if "vectors" in want:
            mods.add("<1-D vectors>")
        hit = [n for n, p in model.named_parameters()
               if n.rsplit(".", 1)[0] in mods or n in mods or ("<1-D vectors>" in mods and p.ndim < 2)]
        if router_full:
            hit = sorted(set(hit) | set(router_full_params(model)))
        if attn_norms:
            hit = sorted(set(hit) | set(attn_norm_params(model)))
        if not hit:
            raise SystemExit(f"REFUSE: classes {sorted(want)} match no parameter")
        return hit
    raise SystemExit(f"unknown --train-scope {scope!r} (gemma4 | classes:<a,b,...>)")


# ``classes:...,router_full``: the WHOLE router block of a Gemma-4 MoE layer (bm-898 sft11r, owner 2026-11-20 "target
# fully the router too"): the expert-score projection, the router's input gain (its RMSNorm carries no weight of its
# own), the per-expert output gain, and the five FFN-block RMSNorm scales that set what the experts see and how the
# dense and MoE branches mix. sft11 trained ``router.proj`` only: the census puts every 1-D tensor in ``vectors``,
# which also holds the attention norms, the final norm and the vision norms, so it is not a usable scope for this.
# Attention norms, ``layer_scalar`` (a buffer), embeddings / head and the vision tower stay out
# (backup_models/docs/plans/plan_bm898_sft11_router_full.md).
GEMMA4_ROUTER_FULL_RE = (r"model\.layers\.\d+\.(router\.(proj\.weight|scale|per_expert_scale)"
                         r"|(pre_feedforward_layernorm|post_feedforward_layernorm|pre_feedforward_layernorm_2"
                         r"|post_feedforward_layernorm_1|post_feedforward_layernorm_2)\.weight)")
ROUTER_FULL_PER_LAYER = 8
# ``classes:...,attn_norms``: the four attention-side RMSNorm scales of a layer (bm-898 follow-up arm, owner 2026-11-20
# "we should try with the attention": router_full moved the loss and the looping by almost nothing). q_norm / k_norm
# set how peaked the attention logits are (one known route into repetition loops); input_layernorm and
# post_attention_layernorm are the attention block's residual read and write gains. The attention MATRICES are already
# in the ``attention`` class. The final ``model.norm`` and the vision norms stay out.
GEMMA4_ATTN_NORMS_RE = (r"model\.layers\.\d+\.(self_attn\.(q_norm|k_norm)|input_layernorm|post_attention_layernorm)"
                        r"\.weight")
ATTN_NORMS_PER_LAYER = 4


def fp_param_groups(fp_params: list, fp_lr: float, scale: str = "none", offsets: list | None = None) -> list[dict]:
    """AdamW param groups of the fp (1-D) parameters; ``base`` is each group's peak lr (the schedule multiplies it).

    ``none``: one group at ``fp_lr``. ``rms``: one group per tensor at ``fp_lr x rms(tensor)``. Adam takes an ABSOLUTE
    step of about lr per element whatever the gradient scale, so one lr moves a gain of 32 (Gemma-4 ``router.scale``:
    30.5..33.75; the FFN norm scales have rms 4..33) thirty times less, in relative terms, than a gain of 1
    (``per_expert_scale``): 100 steps of sft11r at 1e-4 drifted them 0.002 % against 0.08 % (bm-898, 2026-11-20).
    With ``rms`` ``fp_lr`` is the RELATIVE step of every tensor. The rms is taken once, from the weights at build.
    ``offsets`` (one per parameter, default 0): the tensor's effective value is ``offset + w`` -- Qwen4's RMSNorm
    multiplies by ``1 + weight`` (weights init 0), so its gain scale is rms(1 + w), not rms(w) (bm-935: rms(w) gave
    some norms a peak lr of 1e-7).
    """
    if scale == "none":
        return [{"params": list(fp_params), "lr": fp_lr, "base": fp_lr}]
    if scale != "rms":
        raise ValueError(f"--fp-lr-scale {scale!r}: none | rms")
    groups = []
    for q, off in zip(fp_params, offsets or [0.0] * len(fp_params), strict=True):
        rms = float((q.detach().float() + off).pow(2).mean().sqrt())
        if not rms > 0:
            raise SystemExit(f"REFUSE --fp-lr-scale rms: an fp parameter of shape {tuple(q.shape)} has rms {rms}")
        groups.append({"params": [q], "lr": fp_lr * rms, "base": fp_lr * rms})
    return groups


def router_full_params(model: nn.Module) -> list[str]:
    """The ``router_full`` tensors: 8 per MoE layer (``GEMMA4_ROUTER_FULL_RE``); refuses on any other count."""
    names = [n for n, _ in model.named_parameters()]
    hit = [n for n in names if re.fullmatch(GEMMA4_ROUTER_FULL_RE, n)]
    layers = {int(re.search(r"layers\.(\d+)\.", n).group(1)) for n in hit}
    n_layers = getattr(model.config, "num_hidden_layers", len(layers))
    if not hit or len(layers) != n_layers or len(hit) != n_layers * ROUTER_FULL_PER_LAYER:
        raise SystemExit(f"REFUSE: router_full matched {len(hit)} tensors over {len(layers)}/{n_layers} layers, "
                         f"expected {n_layers * ROUTER_FULL_PER_LAYER} (layers x {ROUTER_FULL_PER_LAYER}: router proj "
                         "+ scale + per_expert_scale + 5 FFN-block norms); is this a Gemma-4 MoE model?")
    return hit


def attn_norm_params(model: nn.Module) -> list[str]:
    """The ``attn_norms`` tensors: 4 per layer (``GEMMA4_ATTN_NORMS_RE``); refuses on any other count."""
    hit = [n for n, _ in model.named_parameters() if re.fullmatch(GEMMA4_ATTN_NORMS_RE, n)]
    layers = {int(re.search(r"layers\.(\d+)\.", n).group(1)) for n in hit}
    n_layers = getattr(model.config, "num_hidden_layers", len(layers))
    if not hit or len(layers) != n_layers or len(hit) != n_layers * ATTN_NORMS_PER_LAYER:
        raise SystemExit(f"REFUSE: attn_norms matched {len(hit)} tensors over {len(layers)}/{n_layers} layers, "
                         f"expected {n_layers * ATTN_NORMS_PER_LAYER} (layers x {ATTN_NORMS_PER_LAYER}: q_norm, "
                         "k_norm, input_layernorm, post_attention_layernorm); is this a Gemma-4 text model?")
    return hit


class FrozenHead:
    """The output head when it is not trained (e.g. tied to a frozen embedding): the latent interface, inert."""

    frozen = True  # train_step computes no weight gradient for it

    def __init__(self, weight: torch.Tensor, ctl):
        """``weight`` is the head's parameter; ``ctl`` gives the compute dtype."""
        self.weight, self.ctl = weight, ctl

    def served(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """The weight, detached: a gradient on it is dropped, never accumulated on the frozen parameter."""
        return self.weight.detach().to(dtype or self.ctl.compute_dtype)

    def add_use(self) -> None:
        """No pending gradient is ever delivered."""

    def on_grad(self, g: torch.Tensor) -> None:
        """Discarded."""
        del g

    def flush(self) -> None:
        """Nothing pending."""


def build_student_bf16(a, load_fn, say):
    """Student for ``--mode bf16``: (model, latents, fp_params, ctl, head) with only ``--train-scope`` trainable."""
    from .fakequant import Control, Latent, install

    cuda = a.device != "cpu"
    student, _ = load_fn(a.model, a.device, torch.bfloat16 if cuda else torch.float32)
    trained = set(scope_params(student, a.train_scope, getattr(a, "train_router", False)))
    ctl = Control(compute_dtype=torch.bfloat16 if cuda else torch.float32, beta2=a.beta2, clip=a.clip,
                  dummy=torch.zeros((), requires_grad=True, device=a.device))
    # a step is far below the bf16 ulp: bf16 storage turns it into coin-flip whole-ulp jumps (bm-889). fp16 holds every
    # bf16 value at the same 2 bytes with an 8x finer ulp; the forward and the export still run bf16.
    storage = {"fp16": torch.float16, "bf16": torch.bfloat16}[a.bf16_latent]
    latents, fp_params = {}, []
    for n, p in student.named_parameters():
        if n not in trained:
            p.requires_grad_(False)
        elif p.ndim >= 2:
            latents[n] = Latent(n, p, [], ctl, None, storage)
        else:
            p.data = p.data.float()
            p.requires_grad_(True)
            fp_params.append(p)
    head_param = student.get_output_embeddings().weight
    head_name = next(n for n, p in student.named_parameters() if p is head_param)
    head = latents.get(head_name) or FrozenHead(head_param, ctl)
    install(student, latents)
    student.config.use_cache = False
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    a.softcap = softcap_of(student)
    n_frozen = sum(p.numel() for n, p in student.named_parameters() if n not in trained)
    say(f"student (bf16 mode, scope {a.train_scope}{' +router' if getattr(a, 'train_router', False) else ''}): "
        f"{len(latents)} latents {sum(lat.param.numel() for lat in latents.values()) / 1e9:.3f}B "
        f"stored {a.bf16_latent}, "
        f"fp params {sum(p.numel() for p in fp_params) / 1e6:.2f}M, frozen {n_frozen / 1e9:.3f}B, "
        f"head {head_name} ({'trained' if head_name in latents else 'frozen'}), softcap {a.softcap}")
    return student, latents, fp_params, ctl, head


# ===================================================================================================== export
def checkpoint_keys(model_dir: Path) -> dict[str, str]:
    """{checkpoint tensor key: shard file} of a safetensors checkpoint (the index, else every *.safetensors file)."""
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        return dict(json.loads(idx.read_text())["weight_map"])
    from safetensors import safe_open

    out = {}  # no index: every *.safetensors file (a tiny model keeps its MTP head in model-mtp.safetensors)
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(path, "pt") as f:
            for k in f.keys():  # noqa: SIM118 (safe_open handle, not a dict)
                if k in out:
                    raise SystemExit(f"{model_dir}: {k} in both {out[k]} and {path.name}")
                out[k] = path.name
    return out


def key_for(name: str, keys: dict[str, str]) -> str:
    """The checkpoint key of a text-model parameter (a multimodal checkpoint nests it under language_model)."""
    for k in (name, name.replace("model.", "model.language_model.", 1)):
        if k in keys:
            return k
    raise SystemExit(f"export: {name} has no checkpoint key in the source (tried model. and model.language_model.)")


def export_bf16(src: Path, ckpt: str, out: Path, say) -> dict:
    """Source checkpoint with the trained tensors of ``ckpt`` written in; every other tensor byte-identical."""
    t0 = time.time()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    trained = {**ck["latents"], **ck["fp"]}
    keys = checkpoint_keys(src)
    mapped = {key_for(n, keys): t for n, t in trained.items()}
    from .runctl import RunLock

    lock = RunLock(out.with_name(out.name + ".lock"), f"export {out}")
    try:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"export: {out} is not empty (an export is never overwritten)")
        return _export_bf16(src, ck, ckpt, keys, mapped, trained, out, say, t0)
    finally:
        lock.release()


def _export_bf16(src, ck, ckpt, keys, mapped, trained, out: Path, say, t0) -> dict:
    """The bf16 export: the trained tensors of ``ckpt`` into a copy of ``src`` (1-D fp params kept fp32)."""
    # The 1-D fp params (router and norm scales) are trained in fp32 and written in fp32: a scale near 32 has a bf16
    # spacing of 0.25, so a cast to the source dtype rounds a whole run of training back to the vendor value (2 of 30
    # router.scale tensors differed after 300 steps, 2026-11-20). The latents are bf16 or fp16 by construction and keep
    # the source dtype.
    fp32 = {key_for(n, keys) for n in ck["fp"]}
    rep = write_hf_with(src, out, {k: (lambda t=t: t) for k, t in mapped.items()},
                        lambda k, t: torch.float32 if k in fp32 else t.dtype, say)
    rep = {"source": str(src), "checkpoint": ckpt, "step": ck["step"], **rep, "seconds": round(time.time() - t0, 1),
           "fp32_keys": sorted(fp32)}
    return _finish_hf(out, rep, "omk_bf16_export.json", say,
                      f"EXPORT_BF16 {out}: {rep['replaced']} trained tensors written, {rep['unchanged_verified']} "
                      f"others verified identical ({rep['seconds']}s)")


def write_hf_with(src: Path, out: Path, mapped: dict, dtype_of, say) -> dict:
    """``src``'s HF checkpoint copied into ``<out>.partial/`` with ``mapped`` {key: () -> tensor} written in.

    Every non-safetensors file (configs, tokenizer, chat template, processor) is copied as is; a replaced tensor is
    cast to ``dtype_of(key, source tensor)`` and must keep the source shape; every other tensor is verified bit for
    bit. ``_finish_hf`` renames the dir into place once the report is written (a kill leaves no ``out``).
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    keys = checkpoint_keys(src)
    part = out.with_name(out.name + ".partial")
    if part.exists():  # a killed export: incomplete by construction (the report is written last, then renamed)
        say(f"export: removing {part}, left by an export that never finished")
        shutil.rmtree(part)
    part.mkdir(parents=True)
    for f in src.iterdir():  # configs, tokenizer, chat template, processor files: copied as they are
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy2(f, part / f.name)
    replaced, shards = [], sorted(set(keys.values()))
    for shard in shards:
        with safe_open(src / shard, "pt") as f:
            meta = f.metadata()
            tensors = {}
            for k in f.keys():  # noqa: SIM118 (safe_open handle, not a dict)
                t = f.get_tensor(k)
                if k in mapped:
                    new = mapped[k]().to(dtype_of(k, t))
                    if new.shape != t.shape:
                        raise SystemExit(f"export: {k} shape {tuple(new.shape)} != source {tuple(t.shape)}")
                    tensors[k] = new.contiguous()
                    replaced.append(k)
                else:
                    tensors[k] = t
        save_file(tensors, part / shard, metadata=meta)
        del tensors
    if len(replaced) != len(mapped):
        raise SystemExit(f"export: wrote {len(replaced)} of {len(mapped)} trained tensors")
    unchanged = verify_export(src, part, set(replaced))
    return {"replaced": len(replaced), "unchanged_verified": unchanged, "shards": shards,
            "replaced_keys": sorted(replaced)}


def _finish_hf(out: Path, rep: dict, report_name: str, say, line: str) -> dict:
    """Write the report into ``<out>.partial/`` and rename it to ``out`` (empty or absent: checked by the caller)."""
    from .runctl import atomic_json

    part = out.with_name(out.name + ".partial")
    atomic_json(part / report_name, rep)
    if out.exists():
        out.rmdir()
    os.replace(part, out)
    say(line)
    return rep


def verify_export(src: Path, out: Path, replaced: set[str]) -> int:
    """Every untouched tensor of ``out`` equals the source bit for bit; returns how many were checked."""
    from safetensors import safe_open

    keys, n = checkpoint_keys(src), 0
    for shard in sorted(set(keys.values())):
        with safe_open(src / shard, "pt") as a, safe_open(out / shard, "pt") as b:
            if set(a.keys()) != set(b.keys()):
                raise SystemExit(f"export verify: {shard} key sets differ")
            for k in a.keys():  # noqa: SIM118 (safe_open handle, not a dict)
                if k in replaced:
                    continue
                if not torch.equal(a.get_tensor(k).view(torch.uint8), b.get_tensor(k).view(torch.uint8)):
                    raise SystemExit(f"export verify: untouched tensor {k} changed")
                n += 1
    return n


def export_dense(student, latents: dict, layout: dict, src: Path, out: Path, ckpt: str, dtype: str, say) -> dict:
    """A QAD student as a plain HF checkpoint: every weight as the student serves it (bm-920).

    Each latent is written as ``Latent.served()``: its quantized segments encoded and decoded exactly as training
    served them, a ternary one unfolded to the model basis (trits x scale with the PrismML rotation undone), a frozen
    one included. Every other parameter of the student (trained or frozen fp params, e.g. the Bonsai norms / gates a
    ``--init-fp-from-gguf`` run seeded) is written as the student holds it. The 1-D ones stay fp32 (see _export_bf16);
    the rest in ``dtype`` (``source`` = the source tensor's dtype, or fp16 / fp32). Tensors the student does not hold
    (a vision tower) are copied bit for bit. A layout target that is quantized only at GGUF export (``--export-only``)
    is NOT quantized here: it is listed in the report as ``export_only_unquantized`` (the GGUF and this copy differ
    there; names are GGUF tensor names).
    """
    t0 = time.time()
    keys = checkpoint_keys(src)
    by_name = dict(student.named_parameters())
    unmapped = [n for n in by_name if not any(k in keys for k in (n, n.replace("model.", "model.language_model.", 1)))]
    if unmapped:
        raise SystemExit(f"export: {len(unmapped)} student parameters have no key in {src}, e.g. {unmapped[:4]}")
    lat_of = {n: lat for n, lat in latents.items() if n in by_name}
    mapped = {}
    for n, p in by_name.items():
        if n in lat_of:
            mapped[key_for(n, keys)] = lambda lat=lat_of[n]: lat.served(torch.float32).cpu()
        else:
            mapped[key_for(n, keys)] = lambda p=p: p.data.float().cpu()
    want = {"source": None, "fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
    fp1d = {key_for(n, keys) for n, p in by_name.items() if p.ndim == 1}

    def dtype_of(k, t):
        return torch.float32 if k in fp1d else (want or t.dtype)

    trained_q = {n for n, lat in latents.items() if lat.segments}
    served_g = {seg.gguf for lat in latents.values() for seg in lat.segments}  # GGUF tensors a latent segment serves
    plain = {"F32", "F16", "BF16"}
    export_only = sorted(g for g, t in (layout.get("targets") or {}).items()
                         if str(t.get("type", "")).upper() not in plain and g not in served_g)
    lock_name = out.with_name(out.name + ".lock")
    from .runctl import RunLock

    lock = RunLock(lock_name, f"export {out}")
    try:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"export: {out} is not empty (an export is never overwritten)")
        rep = write_hf_with(src, out, mapped, dtype_of, say)
        step = 0
        if ckpt:
            ck = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
            step = int(ck.get("step", 0))
            del ck
        rep = {"source": str(src), "checkpoint": ckpt, "step": step, "dtype": dtype, **rep,
               "latents_served": len(lat_of), "quantized_latents": len(trained_q & set(lat_of)),
               "ternary_latents": sum(1 for lat in lat_of.values() if lat.basis is not None),
               "export_only_unquantized": export_only, "fp32_keys": sorted(fp1d),
               "seconds": round(time.time() - t0, 1)}
        if export_only:
            say(f"EXPORT_DENSE warning: {len(export_only)} export-only targets written UNQUANTIZED, e.g. "
                f"{export_only[:4]}")
        return _finish_hf(out, rep, "omk_dense_export.json", say,
                          f"EXPORT_DENSE {out}: {rep['replaced']} tensors as served ({rep['latents_served']} latents, "
                          f"{rep['ternary_latents']} ternary), {rep['unchanged_verified']} others verified identical "
                          f"({rep['seconds']}s)")
    finally:
        lock.release()
