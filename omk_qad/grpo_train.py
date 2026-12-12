# SPDX-License-Identifier: Apache-2.0
"""GRPO against looping on a Gemma-4 MoE, one GPU, no vLLM (bm-898; plan_bm898_grpo_26b_gpu1.md in backup_models).

Adapted from omnimergekit ``scripts/train_grpo_efficiency.py`` (the Gemma-4 GRPO arm): dapo loss, token-level
importance sampling, truncated completions kept (they score 0), bf16 load, NaN probe. What differs, and why:

  * generation by the training model itself (``use_vllm=False``): a colocated vLLM needs a second 49 GB copy of the
    26B, and 49 + 49 GB does not fit one 96 GB card.
  * LoRA on attention + dense MLP + router (``nn.Linear``) AND the routed experts (``target_parameters`` on the fused
    ``experts.gate_up_proj`` / ``experts.down_proj``). PEFT applies expert LoRA through ``torch.nn.utils.parametrize``,
    which rebuilds the full expert delta (~1.5 GB per layer) on every forward: fine for the training passes, ruinous
    for thousands of decode steps. So generation runs MERGED: before it, every adapter is merged into its base weight;
    after it, the base weights are copied back from a pristine host-RAM snapshot (exact; subtracting the delta in bf16
    would drift the base a little every step) and the adapters marked unmerged.
  * Gemma-4 ends a turn with ``<turn|>`` (106), not ``<eos>`` (1): the tokenizer's eos is set to 106, so TRL's
    completion mask and the stop condition both use it.
  * prompts are raw text from ``omk_qad.grpo_prefixes`` (already rendered with the server's template, ``<bos>``
    included); the ``<bos>`` is stripped only if TRL's tokenizer call would add its own (Gemma-4's does not).
  * reward: ``omk_qad.grpo_reward`` (R1 with guards).

  python -m omk_qad.grpo_train --model M --prefixes P.jsonl --output O [--smoke 20] [--max-prompt-tokens 16384]
"""
import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

LORA_LINEAR = (r"model\.language_model\.layers\.\d+\."
               r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj)|router\.proj)")
LORA_PARAMS = ["experts.gate_up_proj", "experts.down_proj"]
TURN_END_ID = 106


def lora_layers(model):
    """(name, layer) of every PEFT LoRA layer in the model."""
    from peft.tuners.lora import LoraLayer
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoraLayer)]


def base_tensor(layer):
    """The frozen base tensor a LoRA layer adapts (nn.Linear weight, or the parametrized expert parameter)."""
    if hasattr(layer, "get_param"):  # ParamWrapper
        bl = layer.get_base_layer()
        return bl.parametrizations[layer.parameter_name].original if hasattr(bl, "parametrizations") else \
            getattr(bl, layer.parameter_name)
    return layer.get_base_layer().weight


class Pristine:
    """Host-RAM copy of every base tensor LoRA touches, to restore after a merged generation (exact)."""

    def __init__(self, model):
        """Snapshot every LoRA base tensor to pinned host memory."""
        import torch
        self.items = []
        for _, layer in lora_layers(model):
            t = base_tensor(layer)
            self.items.append((layer, t, t.detach().to("cpu", copy=True).pin_memory()))
        self.bytes = sum(c.numel() * c.element_size() for _, _, c in self.items)
        self.torch = torch

    @contextmanager
    def merged(self):
        """Merge every adapter for the block, then restore the base tensors from the snapshot."""
        torch = self.torch
        with torch.no_grad():
            for layer, _, _ in self.items:
                layer.merge(safe_merge=False)
        try:
            yield
        finally:
            with torch.no_grad():
                for layer, t, c in self.items:
                    t.copy_(c, non_blocking=True)
                    layer.merged_adapters = []
                torch.cuda.synchronize()

    def check(self) -> int:
        """Number of base tensors that differ from the snapshot (must be 0)."""
        return sum(int(not self.torch.equal(t.detach().cpu(), c)) for _, t, c in self.items)


def load_rows(path: str, split: str, max_tokens: int, strip_bos: bool) -> list:
    """Prefix rows of one split under the token cap; the leading <bos> stripped when the tokenizer adds its own."""
    rows = [json.loads(ln) for ln in open(path) if ln.strip()]
    rows = [r for r in rows if r["split"] == split and r["prompt_tokens"] <= max_tokens]
    for r in rows:
        if strip_bos:
            r["prompt"] = r["prompt"].removeprefix("<bos>")
        r["tools"] = json.dumps(r.get("tools") or [])
    return rows


def main(argv=None) -> int:
    """Train."""
    ap = argparse.ArgumentParser(prog="omk_qad.grpo_train")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefixes", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-prompt-tokens", type=int, default=16384)
    ap.add_argument("--max-completion-len", type=int, default=2048)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--micro-bs", type=int, default=1, help="completions per backward pass (48k-token rows: 1)")
    ap.add_argument("--gen-chunk", type=int, default=4, help="rows per HF generate call")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--smoke", type=int, default=0, help="run this many steps only")
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--save-total-limit", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--wandb-project", default="omk-grpo-26b-loop")
    ap.add_argument("--wandb-name", default="")
    ap.add_argument("--resume", default="",
                    help="a checkpoint-N dir, or 'auto' = the newest checkpoint-N of --output if there is one")
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args(argv)
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from .grpo_reward import make_reward

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    from .runctl import open_run

    # run.lock + control + state.json in OUT: python -m omk_qad.runctl {status|drain|pause|run} OUT (bm-921)
    _lock, ctl, state = open_run(out, "omk_qad.grpo_train", log=lambda m: print(m, flush=True))
    tok = AutoTokenizer.from_pretrained(a.model)
    adds_bos = tok(text=["x"])["input_ids"][0][0] == tok.bos_token_id
    rows = load_rows(a.prefixes, "train", a.max_prompt_tokens, strip_bos=adds_bos)
    if not rows:
        sys.exit("REFUSE: no train prefixes under --max-prompt-tokens")
    tok.eos_token = tok.convert_ids_to_tokens(TURN_END_ID)
    assert tok.eos_token_id == TURN_END_ID, tok.eos_token_id
    probe = tok(text=[rows[0]["prompt"]])["input_ids"][0]
    if probe[0] != tok.bos_token_id or probe[1] == tok.bos_token_id:
        sys.exit(f"REFUSE: prompt tokenization starts {probe[:3]}: want exactly one <bos>")
    ds = Dataset.from_list([{k: r[k] for k in ("prompt", "kind", "orig_end", "tools", "id")} for r in rows])
    steps = a.smoke or a.max_steps
    G, P = a.num_generations, a.prompts_per_step  # noqa: N806 (GRPO notation)
    if (G * P) % a.micro_bs:
        sys.exit("REFUSE: num_generations * prompts_per_step must be a multiple of --micro-bs")
    report = "none"
    if os.environ.get("WANDB_API_KEY"):
        report = "wandb"
        os.environ.setdefault("WANDB_PROJECT", a.wandb_project)
    cfg = GRPOConfig(
        output_dir=str(out), model_init_kwargs={"dtype": "bfloat16"},
        loss_type="dapo", importance_sampling_level="token", scale_rewards="group", epsilon=0.2, beta=a.beta,
        num_iterations=1, num_generations=G, max_completion_length=a.max_completion_len,
        temperature=a.temperature, top_k=a.top_k, top_p=a.top_p,
        generation_kwargs={"eos_token_id": [TURN_END_ID, 1]},
        mask_truncated_completions=False, use_vllm=False,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=a.warmup_steps, max_grad_norm=1.0,
        per_device_train_batch_size=a.micro_bs, gradient_accumulation_steps=G * P // a.micro_bs,
        generation_batch_size=G * P, max_steps=steps, gradient_checkpointing=True, bf16=True,
        optim="adamw_torch", logging_steps=1, save_strategy="steps", save_steps=a.save_steps,
        save_total_limit=a.save_total_limit, save_only_model=False, seed=a.seed, use_liger_kernel=False,
        report_to=report, run_name=a.wandb_name or out.name, log_completions=False)
    peft_cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                          target_modules=LORA_LINEAR, target_parameters=LORA_PARAMS)
    reward = make_reward()

    class MergedGenTrainer(GRPOTrainer):
        def _generate_single_turn(self, prompt_ids, images, multimodal_fields, *args, **kw):
            # Chunked: one HF generate over all G x P rows builds a dense attention mask of rows x L x L (126.7 GiB
            # for 64 rows of ~48k tokens on the first smoke). Chunks of --gen-chunk rows keep it to a few GiB.
            t0, comp = time.time(), []
            with self.pristine.merged():
                for i in range(0, len(prompt_ids), a.gen_chunk):
                    c, _ = super()._generate_single_turn(prompt_ids[i:i + a.gen_chunk], images, multimodal_fields,
                                                         *args, **kw)
                    comp.extend(c)
                    torch.cuda.empty_cache()
            self.gen_s = time.time() - t0
            self.gen_tokens = sum(len(c) for c in comp)
            return comp, None

    trainer = MergedGenTrainer(model=a.model, args=cfg, train_dataset=ds, reward_funcs=[reward], peft_config=peft_cfg,
                               processing_class=tok)
    model = trainer.model
    n_lin = sum(1 for _, m in lora_layers(model) if not hasattr(m, "get_param"))
    n_par = sum(1 for _, m in lora_layers(model) if hasattr(m, "get_param"))
    bad = [n for n, _ in lora_layers(model) if "vision" in n or "lm_head" in n]
    layers = model.base_model.model.config.get_text_config().num_hidden_layers
    n_v = sum(1 for n, _ in model.named_modules()  # by name: PEFT has wrapped them; global layers have none (k = v)
              if n.endswith("self_attn.v_proj") and "language_model.layers." in n)
    want_lin = layers * 7 + n_v  # q, k, o, gate, up, down, router.proj everywhere; v where it exists
    if bad or n_lin != want_lin or n_par != layers * 2:
        sys.exit(f"REFUSE: LoRA scope linear {n_lin} (want {want_lin}: {layers}x7 + {n_v} v_proj), expert params "
                 f"{n_par} (want {layers * 2}), forbidden {bad[:3]}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainer.pristine = Pristine(model)
    print(f"GRPO_SETUP rows {len(rows)} steps {steps} G {G} prompts/step {P} lora r{a.lora_r} linear {n_lin} "
          f"experts {n_par} trainable {trainable / 1e6:.1f}M pristine {trainer.pristine.bytes / 2**30:.1f} GiB "
          f"beta {a.beta} lr {a.lr}", flush=True)

    class Telemetry(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            res = reward.last or []
            if res and logs is not None:
                n = len(res)
                groups = [res[i:i + G] for i in range(0, n, G)]
                logs["loop/rate"] = sum(r["loop"] for r in res) / n
                logs["loop/malformed"] = sum(bool(r["malformed"]) for r in res) / n
                logs["loop/final_answers"] = sum(r["final"] for r in res) / n
                logs["loop/zero_var_groups"] = sum(len({r["reward"] for r in g}) == 1 for g in groups) / len(groups)
                logs["time/generate_s"] = getattr(trainer, "gen_s", 0.0)
                gs = max(getattr(trainer, "gen_s", 0.0), 1e-9)
                logs["time/generate_tok_s"] = getattr(trainer, "gen_tokens", 0) / gs
                logs["mem/max_gib"] = torch.cuda.max_memory_allocated() / 2**30
            print("GRPO_LOG", json.dumps({"step": state.global_step, **(logs or {})}), flush=True)

        def on_step_end(self, args, state, control, **kw):
            if state.global_step in (1, 5) or state.global_step % 50 == 0:
                d = trainer.pristine.check()
                print(f"GRPO_PRISTINE step {state.global_step} differing {d}", flush=True)
                if d:
                    control.should_training_stop = True
                    print("GRPO_FAIL base weights drifted from the snapshot", flush=True)

    drained = []

    class RunCtl(TrainerCallback):  # drain = save a checkpoint and stop at the step boundary; pause parks here
        def on_step_end(self, args, state_, control, **kw):
            state.update(step=state_.global_step)
            if ctl.boundary() == "drain":
                control.should_save = True
                control.should_training_stop = True
                drained.append(state_.global_step)

    trainer.add_callback(Telemetry())
    trainer.add_callback(RunCtl())
    resume = a.resume or None
    if resume == "auto":  # the same command resumes: from the newest checkpoint-N of OUT, if any
        resume = True if any(out.glob("checkpoint-*")) else None
    trainer.train(resume_from_checkpoint=resume)
    if drained:
        state.update(status="drained", step=drained[0])
        print(f"GRPO_DRAINED at step {drained[0]}; relaunch the same command (--resume auto) to continue", flush=True)
        return 0
    trainer.save_model(str(out / "final"))
    state.update(status="done")
    print("GRPO_DONE", out / "final", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
