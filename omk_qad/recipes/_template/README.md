# Recipe template

A recipe is one directory under `omk_qad/recipes/`:

| file | what |
|---|---|
| `run.sh` | a template of host paths, then the omk_qad command line per action. **No logic**: no checks, no inline code, no greps, no registries. Every check is omk_qad's (train identity + resume refusal, `run.lock` one process per run, export verification, `gguf_score --expect-scored`). |
| `README.md` | what the recipe makes, its inputs (path role, size, sha256, origin), the recipe in words, the segments of the run, the results |
| `history/` | each launched segment's exact command as it ran (verbatim, never edited), when it was not `run.sh` itself |

Use: copy `_template/` to `recipes/<name>/`, fill the template block of `run.sh` and the options of the actions the
recipe runs, delete the action lines it does not use. A different host = a different template block, nothing else.
Run from a clean git checkout of omk-model-optimizer at the recipe's commit (the run records `git rev-parse HEAD`
through its args / identity files; do not run from a copied tree).

Actions and the module behind each:

| action | module | run control |
|---|---|---|
| `layout`, `signs` | `omk_qad.layout`, `omk_qad.ternary attach-prism-signs` | short, none |
| `cache` | `omk_qad.train --phase cache` | train run dir |
| `kfac` | `omk_qad.kfac` | `FACTORS/{run.lock,control,state.json}` |
| `round` | `omk_qad.kfac_round --out T.gguf` | `T.gguf.{lock,control,state.json}` |
| `train` | `omk_qad.train --phase train` (QAD / ternary / BF16 recovery / SFT, `--dp N`), `omk_qad.loop.train`, `omk_qad.grpo_train` | the run dir |
| `drain` `pause` `continue` `snapshot` `status` | `python -m omk_qad.runctl <verb> RUN` | any of the above |
| `export` | `omk_qad.train --phase export` (`--export-device`, `--ternary-type`) | — |
| `score` | `omk_qad.gguf_score` (needs `llama_topk` built against the serving llama.cpp) | — |

Resume = the same `run.sh train` (or `kfac`, `round`) again. Stop = `run.sh drain`.
