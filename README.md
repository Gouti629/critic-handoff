# critic-handoff

Compares on-policy self-distillation (OPSD) with a PPO handoff on **Qwen3-1.7B** (thinking off everywhere).
In OPSD the teacher is the same model, given the reference solution in its prompt.

**Status: Phase 0 (inference only) is implemented.** It checks that the experiment is worth running, builds
the training set and records step-0 baselines. The training phases (A: OPSD, B: PPO handoff) are TODO stubs.

## Setup

Requirements: Python >= 3.10 (math-verify needs it) and Linux with one GPU for the Phase 0 stages. Tests run
anywhere on CPU.

```bash
pip install -e ".[dev]"            # add ",ifeval" for scripts/ifeval_step0.sh, ",wandb" if you want it
pytest -q                          # CPU only, no network needed (network-dependent tests skip themselves)
huggingface-cli login              # or export HF_TOKEN=...; needed for --hf_repo and gated downloads
```

**NVIDIA (CUDA) and AMD (ROCm) run the same code.** Attention is PyTorch SDPA, so there's no flash-attn and
nothing CUDA-only. PyTorch on ROCm reuses `torch.cuda` and the `"cuda"` device string.
`critic_handoff.platform` tells the two apart (`torch.version.hip`) and every stage records the result in
`run_meta.json` (`platform.backend` = `cuda` | `rocm`).

- CUDA: the command above installs torch and vLLM from PyPI.
- ROCm: start from an environment that already has ROCm builds of torch and vLLM (for example the
  `rocm/vllm` image), then run `pip install -e ".[dev]"`. The pins are loose (`torch>=2.4`, `vllm>=0.8.5`), so
  pip keeps the ROCm builds. If your pip still tries to replace them, use `pip install -e . --no-deps` and
  install the remaining dependencies listed in `pyproject.toml` by hand.

vLLM is only installed on Linux (`sys_platform == 'linux'`), so `pip install -e .` and `pytest` also work on
macOS and Windows dev machines.

## Phase 0: exact commands

### 20-prompt smoke test

```bash
pytest -q
python scripts/phase0.py all limit=20 run_dir=runs/smoke filter.shard_size=10 --ignore_gates
OVERRIDES="run_dir=runs/smoke" LIMIT=20 bash scripts/ifeval_step0.sh
python scripts/promote_phase0.py --run_dir runs/smoke --data_dir runs/smoke/promoted --allow_smoke
```

`limit=20` caps every stage: 20 teacher-check prompts, 20 examples per eval set and 20 filter prompts.
`filter.shard_size=10` makes the filter write two shards, which exercises the append/resume path.
`--ignore_gates` lets the smoke run reach eval and filter even when 20 prompts are too noisy to pass the gates.
Promotion goes to a scratch directory and needs `--allow_smoke`, so a smoke run can never overwrite `data/`.

### Full Phase 0

```bash
python scripts/phase0.py all --hf_repo <hf-user>/critic-handoff-runs
bash scripts/ifeval_step0.sh
python scripts/hub_sync.py push --repo <hf-user>/critic-handoff-runs --path runs/phase0   # adds the IFEval output
python scripts/promote_phase0.py
git add data && git commit -m "Phase 0 results"
```

`all` runs teacher, then kl, then **stops if any gate fails** (exit code 3; rerun with `--ignore_gates` to go
on), then eval, then filter. Each stage runs in its own process. With `--hf_repo`, each stage first checks
that the token works and that the repo is private (it creates the repo if needed), then pushes `runs/phase0`
after the stage and after every filter shard. If the machine disappears, recover with
`python scripts/hub_sync.py pull --repo <hf-user>/critic-handoff-runs --path phase0`.

Stages can also run one at a time with the same options and overrides, e.g.
`python scripts/phase0.py filter --hf_repo <hf-user>/critic-handoff-runs`. The filter is resumable: rerun it
after a crash and it skips every prompt already in `pass_rates.jsonl`. It also recovers pass rates for a
shard whose parquet was written just before a crash. `python scripts/phase0.py eval --with_code_evals` adds
MBPP (see below).

## What each stage does

| Stage | Phase 0 step | Outputs in `runs/phase0/` |
|---|---|---|
| `teacher` | 0a | 500 seeded train prompts x (8 student + 8 teacher samples), graded. `teacher_check.parquet` holds, per prompt: pass rates, truncation rates, all texts, the prompt token ids and the first student rollout's token ids and reward. `summary_teacher.json` holds student/teacher pass rate and gap by source (all/gsm8k/math) with a paired standard error, truncation rates and the gate. |
| `kl` | 0a | HF model (bf16, SDPA) scores each saved student rollout under the student prompt and the teacher prompt, over the *same* completion tokens. Per token: `D_t = sum_v p_T (log p_T - log p_S)`, `r_t = log p_T(y_t) - log p_S(y_t)`, and an answer mask (tokens at or after the final `\boxed`). Written long-format to `kl_tokens.parquet`. `summary_kl.json` holds token-mean D, p50/p90/p99/max, the answer-token and top-1% shares of D, mean D for correct vs wrong rollouts, mean r_t and the gates. |
| `eval` | step 0 | MATH-500 + GSM8K test, mean@4 (T=1.0, top_p=1.0, 2048 new tokens, seed 0), via eval-anything. Full results (every sample's text and score) go to `eval_step0/quick_eval_*.json`; `summary_eval_step0.json` holds score, standard error, truncation rate and throughput per eval. |
| `filter` | 0b | The whole train pool, shuffled with the seed, 8 samples each, in shards of 2000. After each shard: a line per prompt appended to `pass_rates.jsonl`, and `filter_rollouts/shard_XXX.parquet` written (prompt_id, sample_idx, completion_token_ids, text, reward, finish_reason, num_tokens). `summary_filter.json` holds the p_hat histogram, kept counts by source, p_hat==0/1 counts, truncation rate and `recommended_layout`. |

Every stage writes its entry in `run_meta.json`: git commit, resolved config and overrides, platform/GPU,
package versions, `PROMPT_VERSION` and grader identity. It also writes wall time and new tokens/s to
`timing.json` (the kl stage reports scored tokens/s instead). The stages that grade (teacher, eval, filter)
also record `grading_timeouts` in their summary: how many grading jobs were killed for running past
`grading.timeout_s` or lost to a worker crash. Those samples score 0. The teacher and filter outputs also
mark them per sample with `grade_status`.

**Gates** (configs/base.yaml): the teacher pass rate minus the student pass rate must be >= 10 points; the
token-mean forward KL D must be >= 0.01 nats; the share of total D that falls on answer tokens must be <= 0.5.
The first says the reference solution actually helps. The second says there is a distillation signal to learn
from. The third says that signal is mostly about the reasoning, not just copying the final answer.

**Filtered pool and layout:** keep prompts with 1/8 <= p_hat <= 7/8, plus a seeded random sample of p_hat == 0
prompts equal to 20% of the kept count. `recommended_layout` is picked from the final pool size:
>= 12800 gives 128x1, >= 6400 gives 64x2, otherwise 32x4 (prompts x rollouts; always 128 sequences per step).

**Promotion** (`scripts/promote_phase0.py`) copies the summaries, `timing.json`, `run_meta.json` and
`pass_rates.jsonl` into `data/phase0/`, then writes three things:
- `data/filtered_pool.jsonl`: the keep rule above.
- `data/heldout.json`: MATH-500 and GSM8K-test IDs, plus 200 seeded filtered-pool prompts held out for critic
  checks. Those 200 are removed from `filtered_pool.jsonl`.
- The provenance block of `data/README.md`.

It refuses to run if any stage used a different `PROMPT_VERSION`, grader or model/dataset revisions than the
current code and configs, if teacher/kl/filter are missing or unfinished, or if the run was a smoke run.
`heldout.json` and the provenance block record the revisions the IDs refer to.

## Data

| Source | Revision | IDs | Answer | Notes |
|---|---|---|---|---|
| `openai/gsm8k` (main) train/test | `740312ad` | `gsm8k-train-<i>`, `gsm8k-test-<i>` | text after `####`, commas removed | reference solution = reasoning without `<<...>>` + `\nThe final answer is \boxed{ANSWER}.` |
| `EleutherAI/hendrycks_math`, 7 subjects, train, levels 3-5 | `21a56338` | `math-train-<subject>-<i>` | last brace-matched `\boxed{...}` of the solution | skips `Level ?` (2 rows), rows without a box (2) and rows with an empty `\boxed{}` (2) |
| `HuggingFaceH4/MATH-500` test | `6e4ed1a2` | `math500-<i>` | `answer` field | eval only |
| `google-research-datasets/mbpp` test | `4bb6404f` | eval-anything's | test asserts | `--with_code_evals` only |

The model `Qwen/Qwen3-1.7B` is pinned too, at `70d244cc` (weights, tokenizer and chat template).

**Revisions are pinned** to full Hub commit hashes in `configs/base.yaml` (pinned 2026-12-02; the table shows
prefixes). `<i>` is a row index, so an ID only names the same question at a fixed commit. GSM8K and MATH-500
have both received new Hub commits since release (last ones 2026-03 and 2025-12). If a commit like that
changed the rows, an unpinned run would silently re-point the IDs in `filtered_pool.jsonl`. Enforcement:
- Config loading rejects a revision that is null, a branch name or a short hash.
- The loaders, vLLM (`revision` + `tokenizer_revision`), the HF scoring model and tokenizer, and lm-eval
  (`revision=`/`tokenizer_revision=` model args) all read the pins.
- eval-anything has no revision setting. `evaluation.pinned_eval_datasets` therefore wraps the `load_dataset`
  it calls so that every eval dataset loads at its pin. `eval_checkpoint` fails if any eval dataset was
  loaded without going through it.
- `promote_phase0.py` refuses a run made under different revisions than the current pins.

Bump a pin deliberately, then rerun Phase 0. Not pinned: the IFEval dataset (`google/IFEval`), which lm-eval's
task loads at its default branch. The lm-eval CLI has no dataset-revision switch; pinning it would need a
custom task YAML.

Checked against the pinned datasets, the train pool has **13,054 prompts** (GSM8K 7,473 + MATH 5,581;
fingerprint `b464c8590082bac0`). One question appears twice in MATH train; the second copy,
`math-train-algebra-959`, is dropped. The **contamination check** (normalized question text vs MATH-500 and
GSM8K test) finds **0** overlaps. It runs every time the pool is built and fails hard if the count is ever > 0.

## Reproducibility

- `configs/base.yaml` holds every fixed setting; `configs/phase0.yaml` inherits it via `base:`. Override on
  the command line with `key=value` (values parsed as YAML). Unknown keys are an error. Overrides are recorded
  in `run_meta.json`.
- Seeds: each random stream (teacher-check prompt choice, filter order, zero-sample, critic held-out) has its
  own seed derived from `sampling.seed`. Each prompt's samples use a seed derived from its ID, so results do
  not depend on batching or on resuming. vLLM gives the n samples of a request seeds `s, s+1, ...`.
  vLLM runs seeded requests through a per-request generator, which costs some throughput.
- Prompts live only in `src/critic_handoff/prompts.py`, under `PROMPT_VERSION`. A test pins the prompt
  fingerprint, so editing a prompt without bumping the version fails the tests. Another test checks, with the
  real Qwen3 tokenizer, that eval-anything's `GenericEval.format_prompt` renders exactly the same student
  prompt (`configs/evals.yaml` must repeat `SYSTEM_PROMPT`). Rollouts send token ids to vLLM, so the kl stage
  scores exactly the tokens that were sampled.
- Grading: `grading.grade` wraps eval-anything's `math_verify` scorer, the scorer `configs/evals.yaml` uses,
  so rewards, filtering and evals share one grader. The grader identity includes the eval-anything and
  math-verify versions. eval-anything is pinned to a commit in `pyproject.toml`; bump that commit on purpose.
- Grading never runs in the main process. eval-anything runs math-verify with its timeouts disabled, and some
  answers never come back: `\boxed{9^{9^{9^{9}}}}`, `\boxed{(x+1)^{100000}}`. sympy works on those huge
  powers inside C code, which no in-process limit (SIGALRM included) can interrupt.
  - Every grading job runs in a `grading.GradingPool` worker (pebble). Past `grading.timeout_s` (10 s,
    counted from when the worker starts the job), the worker is killed and replaced, and the job scores 0.
  - A worker crash or `MemoryError` also scores 0. Both are logged with the answer and the start of the
    completion, and counted. Any other error stops the stage.
  - Each stage keeps one pool alive across all its grading, because workers import eval-anything, and so
    torch, when they start (~0.3 GB each with CPU torch, more with CUDA/ROCm builds). The default
    `grading.num_workers` is 8; use 4 on small machines.

## Decisions

**Truncation: tracked, not penalised (settled 2026-12-02).** A completion that hits `max_new_tokens` (2048)
is graded like any other. The grader only looks for a correct final `\boxed{}`, so:
- a completion that boxed the right answer before being cut off scores 1;
- one that never reached a box scores 0.

The alternative, R = 0 for every truncated completion, was rejected because eval-anything cannot apply it,
and rewards, filtering and evals must use one rule. The code therefore keeps a single rule everywhere and
logs the truncation rate:

| Output | Truncation fields |
|---|---|
| `summary_teacher.json` | `student_trunc`, `teacher_trunc`, `student_trunc_correct`, `teacher_trunc_correct` (by source) |
| `summary_kl.json` | `truncated_rollouts`, `truncated_correct_rollouts` |
| `summary_eval_step0.json` | `truncation_rate`, `truncated_correct_rate` (per eval) |
| `summary_filter.json` / `pass_rates.jsonl` | `truncation_rate`, `truncated_correct_rate` / `n_truncated`, `n_truncated_correct` per prompt |

The `*_correct` fields are the share of samples that were truncated but still scored 1. That is exactly how
much a pass rate, p_hat or mean@4 score would drop under the rejected R = 0 rule. If it turns out large,
revisit the rule or `max_new_tokens` for all stages together, never in one stage only.

**`max_new_tokens` raised from 1024 to 2048 (2026-12-04).** Phase 0 ran at 1024, and 14.24% of its filter
samples hit the cap; the truncated completions were real reasoning. The 1024 run is kept for reference: its
promoted results are in git at commit `fb9b22b`.

## eval-anything 0.2: how it is called

`critic_handoff.evaluation.eval_checkpoint(cfg, adapter_path=None, llm=None, ...)` calls eval-anything's
`quick_eval` on a vLLM engine from `rollout.make_llm`, or on an engine the caller already has (the training
loop's, later). Evals therefore use the same engine settings as rollouts, and LoRA checkpoints can be evaluated
with `adapter_path=` without a second engine. Parameter names were checked in eval-anything's source:
`samples_per_prompt`, `seed`, `top_p`, `lora_path`, `batch_size="all"`, `think`, `max_new_tokens`, `limit`.
`quick_eval` defaults to `limit=50`, so `eval_checkpoint` always passes it explicitly (None = full set).
Eval configs have no revision key, so the eval datasets are pinned through `pinned_eval_datasets` (see Data).

Two other gaps in `quick_eval` are closed the same way:
- **Scoring runs in the killable pool.** `quick_eval` would score math evals in the calling process with no
  timeout. `pooled_math_verify` temporarily replaces eval-anything's `SCORERS["math_verify"]` with the
  same scorer running in a `GradingPool` worker. A timeout returns `(0.0, {"status": "timeout", ...})`.
  `eval_checkpoint` fails if any math eval was scored without it, and records timeouts per eval.
- **Swallowed failures are surfaced.** `quick_eval` prints a generation exception and scores that chunk as
  empty output, and only counts a scoring exception as `errored`. `eval_checkpoint` raises `EvalError`
  naming the eval and its counts when any eval has `n == 0`, `generated_tokens == 0` or `errored > 0`.
  With `batch_size="all"` each eval is a single chunk, so one generation failure always shows up as
  zero tokens.

**Code evals** (`--with_code_evals`, MBPP from `configs/evals_code.yaml`) execute model-generated code. They
run only with `--sandbox docker` (probed first) or with bubblewrap that passes eval-anything's probe.
eval-anything's own `auto` mode would silently fall back to unsandboxed execution, so it is never used.
eval-anything scores code evals from one sample per prompt (pass@1).

## IFEval and Qwen3 thinking mode

`scripts/ifeval_step0.sh` runs IFEval with lm-evaluation-harness, using the vLLM backend and
`--apply_chat_template`. Model (at its pinned revision), engine and sampling settings come from the config.
There is no system prompt, since `SYSTEM_PROMPT` asks for a `\boxed{}` answer.

How lm-eval passes `enable_thinking`, read in its vLLM backend on main (0.4.14.dev0,
`lm_eval/models/vllm_causallms.py`): `apply_chat_template` forwards `enable_thinking=self.enable_thinking`,
which is set **only from the direct model arg** `enable_thinking`. A value inside `chat_template_args` is
popped and then overwritten by that arg (default `None`), and Qwen3's template treats `None` as thinking ON.
The script therefore passes `enable_thinking=false` in `--model_args`. Before the full run it does a
2-prompt probe with `--log_samples` and checks that every rendered prompt ends with Qwen3's empty
`<think>\n\n</think>\n\n` block (`scripts/check_ifeval_prompts.py`). **If the installed lm-eval does not
render that, the script prints `SKIP` and exits without running IFEval** instead of guessing. lm-eval is not
installed in the environment this was written in, so the probe is the runtime check for whatever version you
install.

## Layout

```
configs/      base.yaml (fixed settings), phase0.yaml, evals.yaml + evals_code.yaml (eval-anything format)
src/critic_handoff/
  config.py      YAML inheritance (base:) + key=value overrides; derive_seed; `python -m critic_handoff.config --get`
  prompts.py     the only place prompts are defined; PROMPT_VERSION
  grading.py     grade(completion, example) -> 0/1 (eval-anything math_verify); grade_many (process pool)
  data.py        loaders with stable IDs, contamination check, keep rule, layout, held-out split
  rollout.py     make_llm (vLLM, LoRA-ready) and generate (one llm.generate call)
  scoring.py     completion_logits, per_token_fkl (fp32, chunked, differentiable), answer_token_mask
  evaluation.py  eval_checkpoint (eval-anything quick_eval), sandbox policy for code evals
  platform.py    cuda vs rocm, GPU name
  runmeta.py     run_meta.json and timing.json
  losses.py, critic.py, train_opsd.py, train_critic.py, train_ppo.py, checkpoint.py   TODO stubs
scripts/      phase0.py, promote_phase0.py, hub_sync.py, ifeval_step0.sh, check_ifeval_prompts.py
data/         committed, small Phase 0 outputs + provenance (data/README.md)
runs/         gitignored run outputs (synced to a private HF dataset repo)
tests/        CPU-only, offline
```

## Not implemented yet (Phase A/B)

Each stub's docstring states its job and the Phase 0 step it unlocks:
- `losses.py`: 0c, port check.
- `train_opsd.py`: 0c, port check; 0d, training-step timing.
- `checkpoint.py`: 0d, training-step timing.
- `critic.py`, `train_critic.py`: 0e, critic LR and G test.
- `train_ppo.py`: 0f, ramp constant C; 0g, policy LR check.

The Phase 0 pieces they will reuse are already shaped for it: `rollout.make_llm(enable_lora=True)` +
`generate(lora_path=...)`, `scoring.completion_logits` + `per_token_fkl` (whose gradient w.r.t. the student
logits is `p_S - p_T`, tested) and `evaluation.eval_checkpoint(adapter_path=..., llm=...)`.
