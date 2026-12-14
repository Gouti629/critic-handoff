# critic-handoff

Compares on-policy self-distillation (OPSD) with a PPO handoff on **Qwen3-1.7B** (thinking off everywhere, except
the teacher of one Phase A variant). In OPSD the teacher is the same model, given the reference solution in its prompt.

**Status.** Phase 0 (inference only) is done: it checked that the experiment is worth running, built the
training set and recorded step-0 baselines (`data/`). Phase A (OPSD training, arms van and sq; five runs) and
both critics (see "Critic") are finished. A Phase A variant with the teacher thinking (`configs/phaseA_tthink.yaml`)
is implemented and tested on CPU. Phase B (PPO handoff, see "Phase B") is implemented and tested on CPU; run its
GPU pilot first.

## Setup

Requirements: Python >= 3.10 (math-verify needs it) and Linux with one GPU for Phase 0 and Phase A. Tests run
anywhere on CPU.

```bash
pip install -e ".[dev]"            # add ",ifeval" for scripts/ifeval_step0.sh, ",wandb" if you want it
pytest -q                          # CPU only, no network needed (network-dependent tests skip themselves)
huggingface-cli login              # or export HF_TOKEN=...; needed for --hf_repo and gated downloads
```

**Exact versions.** The pins in `pyproject.toml` are loose (`>=`). `constraints/` holds the exact versions a set of
runs used; install with them on a training machine:

```bash
pip install -e ".[dev]" -c constraints/cuda-phaseA.txt    # what the Dec 8 Phase A runs and both critics recorded
python scripts/freeze_env.py constraints/rocm-phaseB.txt  # writes the same packages from the current environment
```

`scripts/freeze_env.py` writes torch, vllm, transformers, peft, datasets, pyarrow, numpy, math-verify and
huggingface_hub exactly as installed (eval-anything is pinned by commit in `pyproject.toml`). A resume refuses to
run in another environment than its run's first session (see Phase A's "Resume").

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

## Phase A: OPSD training

On-policy self-distillation of Qwen3-1.7B with a LoRA policy. Two arms, each run for 100 steps with seeds 0
and 1: **van** (forward-KL OPSD) and **sq** (squared-KL OPSD: the same per-token KL, weighted by its normalized
size). Every setting is in `configs/phaseA.yaml`; the loop is `src/critic_handoff/train_opsd.py`, the loss
`losses.py`.

One frozen bf16 base model on one GPU plays both roles:
- **student/policy** = base + LoRA adapter (r 64, alpha 128, dropout 0, the q/k/v/o and MLP projections, fp32
  LoRA weights), prompted with the question;
- **teacher** = the same model with the adapter disabled, prompted with the question and its reference solution.
  It never generates; it only scores the student's tokens, under `no_grad`;
- **rollouts** come from vLLM in the same process (`engine.gpu_memory_utilization: 0.40`), sampling with the
  adapter being trained.

Each step takes 32 prompts x 4 rollouts (T=1.0, top_p=1.0, up to 2048 new tokens, thinking off) from
`data/filtered_pool.jsonl` (5,117 prompts, selected by Phase 0 at the 2048-token cap) minus `train.exclude_ids`
(one prompt; see Decisions). That leaves 5,116 prompts, more than the 3,200 a 100-step run uses, so no prompt
repeats.
The rollouts are graded, then scored by the teacher and the student in micro-batches of at most 8192 padded
tokens, followed by one AdamW update on the LoRA weights (lr 5.0e-6, 10 warmup steps then constant, gradient
clip 1.0). The loss, per completion position t over the whole vocabulary:

```
D_t = KL(p_T(. | x, y*, y_<t) || p_S(. | x, y_<t))
van: L = sum_t D_t / N                          N = completion tokens in the step
sq:  L = sum_t c_t D_t / sum_t c_t              c_t = min(sg(D_t), tau); weights w_t = c_t / mean(c), mean 1
     uncapped (tau = null): c_t = sg(D_t), i.e. L = sum_t w_t D_t / N with w_t = sg(D_t) / mean(sg(D))
```

**Weight cap (sq only).** `train.sq_weight_cap_nats` is tau: null (uncapped, the default and the original sq
arm, bit for bit) or a cap in nats. The pre-registered fallback for an unstable sq arm caps the weights at 20x:
tau = 1.40 nats, 20 x Phase 0's mean token KL of 0.070. The gradient G_t = c_t (p_S - p_T) m_t is divided by
C = sum_t m_t c_t over the whole step (deferred normalization, exact under micro-batching). A capped run lives in
`runs/phaseA/sqcap-s<seed>` (Hub `phaseA/sqcap-s<seed>`), never in an uncapped run's folder; tau is in the config
hash, and a capped run never resumes an uncapped state, nor the reverse.

**Early stop.** `train.stop_on_probe_rise` (null = off, the default) stops a run at the first probe step >= 21
where probe_D exceeds its running minimum over all earlier probes by more than that fraction (the step completes
first), or at once on a non-finite loss or gradient norm (that update is not applied). The state is saved and
pushed, the reason goes into the metrics row (`early_stop`) and run_meta (status `stopped`), and
`train_opsd.py` exits with code 3. It is operational (not hashed): rerun with `train.stop_on_probe_rise=null` to
continue past a stop. Phase B refuses the key (it must be null there): it has no probe-rise rule, and its
non-finite guard is always on.

**Sampler-gap stop.** The gap (mean |vLLM log-prob - trainer log-prob| over the step's sampled tokens) is measured
before the step's update. Above `train.sampler_gap_stop` (0.05 nats; over the five Phase A runs, 381 steps, it
averaged about 0.010 and never exceeded 0.0154) the update is not applied: the state after the previous step is
saved, `early_stop = {reason: "sampler_gap", step, value, threshold}` goes into the metrics row and run_meta, the
run is pushed and exits with code 3. It is operational and independent of `train.stop_on_probe_rise`; null turns
it off. `train.sampler_gap_warn` (0.025) only logs.

**Teacher thinking (variant).** `configs/phaseA_tthink.yaml` sets `train.teacher_thinking: true`: the teacher's
prompt is rendered with Qwen3's thinking mode on while the student still samples with it off, the official OPSD
recipe's default (`--student_thinking False --teacher_thinking True`). The teacher prompt then ends with the bare
assistant header `<|im_start|>assistant\n` (no empty think block) and the student's sampled tokens follow it
directly, as the official code concatenates them: nothing is inserted or stripped and the loss covers every
completion position. A thinking-mode model expects `<think>` at position 0, so D is large there; these runs' metrics
rows add `D_t0_mean` (D at position 0), `D_rest_mean` and `think_tag_rate` (the share of rollouts whose text
contains `<think>`). Their probe set is all 128 rollouts of step 0, 32 prompts (`train.probe_rollouts: 128`;
phaseA.yaml's 16 is 4 prompts), and `kl_to_base` uses every rollout of a probe step. Prompt order and rollout seeds
are van's. Runs go to `runs/phaseA/<arm>-tthink-s<seed>`; the flag is hashed when true, so such a run never resumes
a plain run's state or writes into its folder, nor the reverse.

Prompt order and rollout seeds come from `train.seed` alone, so van and sq with the same seed see the same
prompts with the same random streams (common random numbers). Every metrics row records `prompt_ids_sha` and
`rollout_sha` (sha256 over the step's (prompt_id, sample_idx, completion token ids), sorted):
`python scripts/crn_check.py runs/phaseA/van-s0 runs/phaseA/sq-s0` reports the first step where two runs' prompts
or rollouts differ, recomputing the hashes from the rollout parquets for runs that predate them.

### Commands

The GPU pilot first: 5 steps, with a 50-example eval at step 5.

```bash
python scripts/train_opsd.py train.arm=van train.seed=0 train.steps=5 train.eval_steps=[5] train.eval_limit=50 run_dir=runs/pilot
python -c "import json; [print(r['step'], r['wall_seconds'], r['peak_gpu_mem_gb'], r['gpu_mem_used_gb'], r['sampler_gap'], r['n_micro_batches'], r['timings']) for r in map(json.loads, open('runs/pilot/metrics.jsonl'))]"
```

Read these from `runs/pilot/metrics.jsonl`:
- **Step time** (`wall_seconds`, split in `timings`). 100 x the step time plus 4 full evals estimates a run;
  `timings.eval` at step 5 is a 50-example eval.
- **Peak memory.** `peak_gpu_mem_gb` is training alone; `gpu_mem_used_gb` is the whole GPU, vLLM included. Near
  40 GB, lower `train.micro_batch_tokens`. Far below, raise it, or set `train.gradient_checkpointing=false` for
  speed.
- **`sampler_gap`**: mean |vLLM log-prob - trainer log-prob| over the sampled tokens. About 0.01 nat is bf16 noise.
  Above `train.sampler_gap_warn` (0.025) the log warns; above `train.sampler_gap_stop` (0.05) the run stops before
  the update (see "Sampler-gap stop"): vLLM is probably sampling with a stale or base adapter.
- **`n_micro_batches`** per step.

The full runs, each into its own run dir and Hub folder:

```bash
for arm in van sq; do for seed in 0 1; do
  python scripts/train_opsd.py train.arm=$arm train.seed=$seed --hf_repo <hf-user>/critic-handoff-runs
done; done
```

The teacher-thinking variant, into `runs/phaseA/van-tthink-s<seed>`:

```bash
for seed in 0 1; do
  python scripts/train_opsd.py --config configs/phaseA_tthink.yaml train.seed=$seed --hf_repo <hf-user>/critic-handoff-runs
done
```

The capped sq runs (the pre-registered fallback), into `runs/phaseA/sqcap-s<seed>`; exit code 3 means the
early-stop guard stopped the run (see above):

```bash
for seed in 0 1; do
  python scripts/train_opsd.py train.arm=sq train.seed=$seed train.sq_weight_cap_nats=1.40 \
    train.stop_on_probe_rise=0.10 --hf_repo <hf-user>/critic-handoff-runs
done
```

**Resume.** Rerun the same command. The run continues from `resume/`, which is written every 10 steps; steps
after it are redone and their metrics rows and parquet files replaced. It refuses to resume if the arm, seed,
pool or any setting that shapes the trajectory differs (a config hash). Settings that don't shape it may change,
e.g. more `train.steps`, `grading.num_workers`, or a smaller `train.micro_batch_tokens` after an out-of-memory
error (`train_opsd.OPERATIONAL_KEYS`, each with a comment saying why it cannot change numbers beyond
floating-point order). `grading.timeout_s` (which changes rewards) and `engine.extra_kwargs` are in the hash
since its `hash_version` 2; a resume state without `hash_version` (a5c1e99 or earlier) still resumes if its
old-formula hash matches and those two settings equal the ones in the run's `run_meta.json`. Resume states also
record the checkout (`git_commit`, `git_dirty`): one written from a tree with uncommitted changes is never
resumed, and none is resumed while the tree has uncommitted changes. Another commit never blocks a resume; it is
logged with the files it changed under `src/critic_handoff/`. States without these fields (2666a3e or earlier)
resume as before. Every (re)start appends `{start_step, commit, dirty, started_at, env}` to `resume_history` in
the stage's run_meta, `env` being the session's Python, packages (`runmeta.PACKAGES`, eval-anything's commit
included) and platform (GPU, backend, CUDA/HIP version, driver; read in a child process, so CUDA is not initialized
before vLLM starts). A resume compares its session with the run's first one on Python major.minor, torch, vllm,
transformers, peft, eval-anything's commit, math-verify, the GPU name and the backend, and refuses on any difference
unless `--allow_env_change` is passed; the entry then records the flag and the differences. Runs whose sessions
recorded no env yet are compared from their next session on. After losing the machine, run
`python scripts/hub_sync.py pull --repo <hf-user>/critic-handoff-runs --path phaseA/van-s0 --dest runs`, then
the same command.

**Clean tree.** `train_opsd.py` and `train_critic.py` refuse to start from uncommitted code (`git status
--porcelain` not empty), so every result maps to a commit. `--allow_dirty` overrides it, and run_meta.json then
records the porcelain status and `git diff HEAD --stat`; it only allows fresh starts, though: neither script
resumes a run or reuses an LR from a dirty tree, or one that started from a dirty tree. `*.log` is
git-ignored, so a log that `... | tee van-s0.log` creates in the repo root before the script starts does not
count.

**The step-0 eval row.** `evals.jsonl` copies its step-0 row from `train.step0_eval` (default
`data/phase0/summary_eval_step0.json`), but only if that eval used this run's model and revision, sampling (cap
included), samples per prompt, eval limit and dataset pins; otherwise the run warns and goes on without one.
The committed Phase 0 eval (2048-token cap, full sets) matches the full runs. The pilot's 50-example eval does
not, so the pilot has no step-0 row.

### Outputs

In `runs/phaseA/<arm>-s<seed>/`. With `--hf_repo`, it is pushed to `phaseA/<arm>-s<seed>/` in the Hub repo
every 10 steps:

| Path | Contents |
|---|---|
| `metrics.jsonl` | One row per step; the source of truth (`--wandb` mirrors it to W&B). `step` k is the policy after k updates; `rollout_step` (k-1) is the policy that sampled the row's rollouts. Fields: lr, loss, token_mean_D, D_p50/p90/p99/max, top1pct_share_of_D, answer_share_of_D, mean_r, sq_w_max, sq_eff_token_frac and sq_capped_frac (the sq weights as used, w = c / mean c with c = min(D, tau), logged for both arms; sq_capped_frac is the share of tokens with D > tau, null uncapped), early_stop (only on the step a guard stopped at), grad_norm_preclip, clipped, reward_mean, truncation_rate, n_truncated_output (completions that reached max_new_tokens), n_truncated_context (finish_reason "length" with a shorter completion), n_empty, finished_accuracy, mean_completion_len, sampler_gap(_signed), new_tokens_per_s, timings, peak_gpu_mem_gb, gpu_mem_used_gb, n_micro_batches, probe_D, kl_to_base, probe64_D, grading counts, prompt_ids_sha and rollout_sha (see "Prompt order"), by_group (gsm8k, math_L3, math_L4, math_L5: n_rollouts, reward_mean, reward_minus_p0 = mean of reward minus the prompt's Phase 0 p_hat, truncation_rate, mean_completion_len, token_mean_D), and for teacher-thinking runs D_t0_mean, D_rest_mean, think_tag_rate |
| `rollouts/step_XXXX.parquet` | Every rollout sampled by the policy after XXXX updates, for training a critic offline later: prompt and completion token ids, text, finish reason, truncated, reward, grade status, temperature, vLLM's sampled-token log-probs, the trainer's student and teacher log-probs of the same tokens, D per token, adapter sha256 |
| `top_tokens.jsonl` | Per step, the 20 tokens with the largest D, with w = D / mean D and decoded context |
| `probe_set.parquet` | The fixed probe set: the first `train.probe_rollouts` rollouts of step 0 (16; 128 for the teacher-thinking variant) |
| `evals.jsonl` | MATH-500 + GSM8K test mean@4 (and finished_accuracy) at steps 25, 50, 75 and 100, plus step 0 (see above). Full outputs in `eval/step_XXXX/` |
| `adapters/step_XXXX/` | PEFT adapters every 10 steps and at eval steps; vLLM and `evaluation.eval_checkpoint` load them |
| `fork_step0050/` | A permanent full state at K = 50 (adapter, optimizer, scheduler, RNG): Phase B forks from it |
| `resume/` | The latest full state. The optimizer state is ~0.9 GB, so the Hub gets it only every 20 steps, at K and at the end |
| `run_meta.json`, `timing.json` | Provenance (stage `phaseA`: git commit, resolved config, config hash, the pool's size, fingerprints (v1 and v2) and excluded ids, the shared probe file, platform, packages, resume_history with every session's env) and totals. The final status (done, stopped or failed) is pushed after it is written |

**Probes**, no grad, on the policies after 0, 10, 20, ... updates. They are logged in the metrics row whose
`rollout_step` is that policy, so the probe of the policy after 20 updates is in the `step` 21 row.
- `probe64_D` is probe_D on the shared probe `data/probe64.parquet` (`train.probe_file`): Phase 0's base-model
  sample 0 of 64 `critic_heldout` prompts (never trained on), the same for every run and seed. A run's own probe set
  is 4 prompts, other ones per seed, and probe_D on 4 random prompts moves by +-33% with the choice of prompts (+-8%
  with 64). It is measurement only: the early stop reads probe_D. `python scripts/build_probe.py --hf_repo
  <hf-user>/critic-handoff-runs` builds the file and its manifest `data/probe64.json` from Phase 0's stored filter
  rollouts (no generation; settings in phaseA.yaml's `probe64` section); commit both. A run refuses to start if the
  file is missing or its manifest names another model revision or prompt fingerprint (`train.probe_file=null` runs
  without it). A thinking-teacher run scores it with its own teacher prompt (thinking on).
  `python scripts/probe_report.py --run sqcap-s0 --steps 0 10 20 30 --hf_repo ...` recomputes `probe64_D` and the
  run's own `probe_D` for saved adapters of a finished run (step 0 is the base model; steps 0/10/20/30 are the probes
  of rows 1/11/21/31) into `<run>/probe_report.json`: whether sqcap-s0's stop at step 31 survives the larger probe.
- `probe_D` is the mean D between the teacher and the current student on the fixed probe set. It should fall
  over training; if it hasn't fallen by 5% at step 20, the log says the learning rate is probably too low for
  LoRA.
- `kl_to_base` is KL(pi_theta || pi_0), the adapter on vs off on the student prompt, over the step's first 16
  rollouts. It is exactly 0 at step 0.

### Eval robustness report

`python scripts/eval_report.py --run_dir runs/phaseA/van-s0` reads the run's `eval/step_XXXX/quick_eval_*.json`
and step 0 from Phase 0's samples: the file `data/phase0/summary_eval_step0.json` names, under the Phase 0
run_dir its `run_meta.json` records (`runs/phase0_2048/eval_step0/`; pull `phase0_2048` from the Hub, or pass
`--step0`). It changes nothing in training or eval. Per step, for MATH-500 and GSM8K: graded accuracy (mean@4),
multi-box and no-box rates, truncation, and a lenient accuracy that also counts a wrong-marked sample if (a) an
earlier `\boxed{}` is graded correct by the same grader (math_verify in the GradingPool), or (b) it has no
`\boxed{}` and the normalized reference answer appears in its last 300 characters, not inside a longer number
(an approximate string rule), with how many samples each rule adds; and MATH-500 accuracy by level (levels from
the pinned MATH-500 revision, matched to the eval's example ids). With only a summary for step 0, it reports what
the summary has and lists the metrics it lacks. Output: `eval_report/report.json` and `eval_report/report.md` in
the run dir.

`--extra LABEL=PATH` (repeatable) adds eval files outside `step_<n>` folders as rows, e.g.
`--extra "step0_a100=runs/phaseA/van-s0/eval/step_0000_a100/quick_eval_*.json"` (a glob takes its newest match).
Against `--baseline LABEL` (default: step 0), every other row gets its paired change in per-problem mean@k:
problems matched by example id (two files that cover different problems are refused), the mean change and a
2.5-97.5 percentile bootstrap CI over problems (10,000 replicates, seed 0, both recorded; `--replicates`,
`--seed`), overall and per MATH-500 level, and how many problems gained or lost at least 2 of their k correct
samples.

## Critic (Phase A -> critic -> Phase B)

A value model for a Phase A trunk's policy, trained offline on the trunk's logged rollouts, so that Phase B can
fork at K = 50 with a critic that already works. Every number is in `configs/critic.yaml`; the model is
`critic.ValueModel`, the pipeline `train_critic.py`, the statistics `stats.py`.

- **Model.** The frozen bf16 base (phaseA.yaml's revision) with LoRA adapter "v" (the policy's LoRA settings,
  fp32) and a linear value head (hidden_size -> 1, fp32) on the backbone's final-norm hidden state. Only the
  decoder stack runs, never the LM head or the 151k-vocab logits. V(s_t) for completion token t is read at the
  position before t, so V(s_0) is the last prompt token, aligned like `scoring.completion_logits`. Inputs are
  the student prompt and the completion; the critic never sees the teacher prompt.
- **Target and loss.** gamma = lambda = 1: every position's target is the rollout's reward R in {0, 1};
  truncated rollouts keep their graded reward (as in Phase B). The loss is the masked MSE over the optimizer
  minibatch's valid tokens, with OPSD's deferred normalization, so micro-batching is exact.
- **Start.** Head weight 0, bias 0.483 (the filtered pool's mean p_hat), LoRA B = 0: V = 0.483 everywhere.
- **Training.** AdamW (0.9, 0.999), weight decay 0, the head's LR 10x the adapter's, 10 warmup steps then
  constant, clip 1.0, gradient checkpointing, micro-batches of 16384 padded tokens (halved and retried on a CUDA
  OOM). Adapter LR grid {1e-5, 3e-5, 1e-4}; adapter init seeded with derive_seed(trunk seed, "critic", lr).
- **Data.** Rollout steps 0-49 of the trunk (50 x 128 = 6,400 rollouts; `--window` changes it). In each step 3
  of the 32 prompts, with all 4 rollouts, are validation (600 rollouts, LR selection only). None of the 200
  `critic_heldout` prompts may appear, and each prompt must be in exactly one rollout step of the window (so
  the per-step validation split is prompt-disjoint): the run refuses otherwise. A chronological replay: each
  step's 29 training prompts are shuffled into 4 minibatches of whole prompts (8, 7, 7 and 7 prompts, each
  with all 4 of its rollouts), 1 epoch, so 200 optimizer steps per LR.
- **Held-out targets.** A child process (vLLM's memory goes when it exits) samples 8 completions per
  critic_heldout prompt from the fork adapter `adapters/step_0050` (student prompt, T 1.0, top_p 1.0, 2048
  tokens, thinking off), grades them, and writes `heldout_p50.parquet`; p_hat_50 is each prompt's mean reward.
  `heldout_p50.json` records its manifest: the adapter sha256, model revision, prompt version and fingerprint,
  sampling, seed inputs (trunk seed, K), grader id and timeout, heldout.json's revisions and a sha256 of the
  ids, and the sizes. The file is reused only if that manifest matches and every prompt has exactly samples
  0..7; otherwise it is regenerated (~5 min) and the log names what changed.

**Logged per rollout step** (`online_pre_update_*`), from each minibatch's own forward pass before its update.
This is progressive validation: each prompt is scored before the critic has trained on it (a prompt's rollouts
share a minibatch, and no prompt repeats in a window), but on the training stream, which is not the held-out
set. Token MSE and EV against R, EV of V(s_0) against the prompt's mean reward, and two views of credit
agreement H5 with r_t = teacher - student log-prob of the sampled token: Spearman(r_t, delta_t) with the TD
error delta_t (V(s_{t+1}) - V(s_t), and R - V(s_{T-1}) last) (`td_*`), and Spearman(r_t, A_t) with
A_t = R - V(s_t), the sum of the remaining deltas (`adv_*`). Each is pooled over tokens and averaged per
sequence, over all rollouts and per source (gsm8k / math). **Every 10 rollout steps**: a checkpoint,
validation token MSE and EV (and, report-only, MSE/MAE split by R = 0 / 1 and the macro MSE: each rollout's
MSE, averaged over rollouts, empty ones counted apart), held-out EV of V(s_0) against p_hat_50 and against the
Phase 0 base p_hat, the report-only held-out numbers below, a resume state, a Hub push.

**Selection (pre-registered):** the lowest final validation token MSE; if several LRs are within 1% of it, the
smallest of them. Never the held-out prompts. **Final evaluation** of the selected critic on the 1,600 held-out
rollouts: EV_heldout = 1 - Var(p_hat_50 - V(s_0)) / Var(p_hat_50) over the 200 prompts (the gate number), the
binomial noise ceiling 1 - mean(p(1 - p) / (n - 1)) / Var(p) with n = 8 and EV / ceiling (reported only), EV
against the base p_hat, EV of V(s_t) against R by absolute position ([0], [1,16), [16,64), [64,256),
[256,1024), [1024,2048]) and by relative-position decile, calibration (10 equal-count bins of V(s_0)), and every
LR's final numbers. Report-only, with no gate or threshold (`heldout_v0_*_pK`, `heldout_token_by_reward`): the
bias mean V(s_0) - mean p_hat_50, the MAE, the OLS line p_hat_50 = intercept + slope x V(s_0), EV/MSE of V(s_0)
per source and per MATH level, token MSE/MAE split by R = 0 / 1, the macro rollout MSE next to the token MSE,
and prompt-level bootstrap CIs (2.5/97.5 percentiles; the 200 prompts resampled with replacement, 10,000
replicates, `critic.bootstrap_seed`; replicates with a constant p_hat_50 are dropped and counted) for EV_heldout
(`EV_heldout_bootstrap`) and the MSE against p_hat_50. `critic_eval_prompts.parquet` holds the per-prompt
arrays (prompt id, source, level, p_hat_50, base p_hat, V(s_0)), so all of these can be recomputed offline.
None of it feeds selection or the decision.

**Decision (pre-registered, printed with the exact next command, never run automatically):**
- EV_heldout >= 0.20: PASS, fork at K = 50 with this critic.
- Below: a fresh critic with the same LR on window 25-49 at K = 50, evaluated the same way; >= 0.20 there:
  PASS with that critic.
- Still below: K = 80, window 0-79, held-out targets from `adapters/step_0080`, same LR. Phase B then runs at
  K = 80 whatever the EV; below 0.10 the critic is reported as the bottleneck.

### Commands

```bash
python scripts/train_critic.py --run van-s0 --smoke --hf_repo <hf-user>/critic-handoff-runs  # ~10 min, no push
python scripts/train_critic.py --run van-s0 --hf_repo <hf-user>/critic-handoff-runs          # the LR grid
python scripts/train_critic.py --run van-s1 --lrs <selected lr> --hf_repo <hf-user>/critic-handoff-runs
python scripts/train_critic.py --run van-s2 --lrs <selected lr> --hf_repo <hf-user>/critic-handoff-runs  # v1.4: 3e-05
```

The smoke test runs everything end to end on 2 rollout steps, 1 LR and 20 held-out prompts x 2 samples, into
`runs/critic_smoke/` without pushing, and prints the measured tokens/s and the projected full-grid time. Every
run prints the same after its first 2 rollout steps. **Resume:** rerun the same command; each LR continues from
its `resume/` state, pulled from the Hub first if the machine was lost. Each LR directory's `manifest.json`
records what its results depend on: the config hash and the settings behind it, run, window, K, LR, the trunk
(arm, seed, git commit, Phase A config hash), a sha256 over the window's rollout files, the validation prompt
ids and the held-out file's sha256, and the critic code commit and whether the tree was clean; its
`resume_history` records every session's env, as Phase A's. A stopped LR resumes only in its first session's
environment unless `--allow_env_change`, which the new entry records. A finished LR is reused, or a stopped one
resumed, only if all of these match, it started from a clean tree, the tree is clean now, and none of the code
a replay or its resume runs (`train_critic.CRITIC_CODE`: `critic.py`,
`train_critic.py`, `losses.py`, `stats.py`, `scoring.py`, `batching.py`, `train_opsd.py`, `checkpoint.py`,
`config.py`, `platform.py`) changed between that commit and HEAD. A later commit touching any of them blocks
resuming the LR: check out the recorded commit (`manifest.json` -> `code.commit`) to continue it. A later
commit touching none of them is logged and recorded. Held-out generation code (`rollout.py`, `grading.py`,
`prompts.py`, `data.py`) is not on the list: the held-out file's sha256 covers its output. Anything else, a
missing manifest included, stops the run with the reason: delete that LR directory to redo it.

**A finished critic is never evaluated again (v1.5.3).** The window's `selection.json`, `critic_eval.json` and
`critic_eval_prompts.parquet` are pulled from the Hub when missing locally. If every LR of the command is done and
`critic_eval.json` exists, a rerun logs the recorded selection and decision (EV_heldout, PASS or not) and exits 0:
it evaluates, writes and pushes nothing, and pulls nothing from the trunk. Its record stays as the machine that
made it wrote it, which matters for `critic_eval_prompts.parquet`, Phase B's anchor-3 reference (the A100 values).
To redo the final evaluation, delete `critic_eval.json` here and on the Hub; with the LRs done and no
`critic_eval.json`, the run reuses the LRs (the checks above) and evaluates as before.

### Outputs

In `runs/critic/<run>/`, pushed to `critic/<run>/` in the Hub repo:

| Path | Contents |
|---|---|
| `heldout_p50.parquet`, `.json` | The held-out rollouts (rollout schema without the trainer/teacher columns); p_hat_50 per prompt and the manifest the file is checked against |
| `w0-49/lr_<lr>/manifest.json` | What the LR directory's results depend on (see Resume above) |
| `w0-49/lr_<lr>/metrics.jsonl` | One row per rollout step: the `online_pre_update_*` metrics (token MSE/EV, EV(V(s_0)), both H5 views, per source), grad norms, LRs, tokens/s, memory |
| `w0-49/lr_<lr>/evals.jsonl` | Every 10 rollout steps: validation MSE/EV (and by R), held-out EV vs p_hat_50 and vs base p_hat, the report-only held-out numbers |
| `w0-49/lr_<lr>/checkpoints/step_00NN/` | Adapter "v" (PEFT format) + value head after rollout steps < NN. The Hub keeps all of the selected LR's, and the final one of the others |
| `w0-49/lr_<lr>/resume/` | The latest full state (adapter, head, optimizer, scheduler, RNG, next step). Only the selected LR's stays on the Hub |
| `w0-49/selection.json`, `critic_eval.json` | The LR choice and its rule; the final evaluation and the decision |
| `w0-49/critic_eval_prompts.parquet` | The selected critic per held-out prompt: prompt id, source, level, p_hat_50, base p_hat, V(s_0) |
| `run_meta.json`, `timing.json` | Provenance (git commit and diff, config hash, packages, grader id) and timings with projections |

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

**Pool fingerprint v2.** `data.pool_fingerprint` hashes each example's id, answer and question; it is unchanged
(recorded runs and resume states depend on it). The reference solutions are the teacher's input, so
`data.pool_fingerprint_v2` hashes id, answer, question and solution. `data/pool_fingerprint_v2.json`
(`python scripts/pool_fingerprint.py`; `--check` recomputes and compares) holds both for the train pool (13,054
prompts), the filtered pool (5,117) and the Phase A pool (5,116), with the dataset revisions and the `datasets`
version it was made with. Phase A and the critic's held-out generation compute them whenever they load the pool,
record them in run_meta and refuse to start when one differs from the committed value (only pools that are the
same prompts are compared: the same ids, or the same pool file and excluded ids).

## Reproducibility

- `configs/base.yaml` holds every fixed setting; `configs/phase0.yaml` inherits it via `base:`. Override on
  the command line with `key=value` (values parsed as YAML). Unknown keys are an error. Overrides are recorded
  in `run_meta.json`.
- Seeds: each random stream (teacher-check prompt choice, filter order, zero-sample, critic held-out) has its
  own seed derived from `sampling.seed`. Each prompt's samples use a seed derived from its ID, so results do
  not depend on batching or on resuming. vLLM gives the n samples of a request seeds `s, s+1, ...`.
  vLLM runs seeded requests through a per-request generator, which costs some throughput. Phase A derives its
  streams (LoRA init, prompt order per epoch, per-step rollout seeds) from `train.seed`, never from the arm.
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

### Phase A

**EOS is in the loss.** When vLLM's token ids end with EOS, that EOS is a completion token like any other:
stopping is a decision the student makes. Truncated completions use all their positions.

**Closed-form gradient, deferred normalization.** Nothing autograds through log_softmax. The gradient of D_t
with respect to the student logits is exactly p_S - p_T, so each micro-batch computes, in fp32 chunks,
G_t = c_t (p_S - p_T) m_t (c_t = 1 for van, min(D_t, tau) for sq: D_t uncapped) and calls
`student_logits.backward(G)`. After the last micro-batch every LoRA gradient is divided by N (van) or
C = sum c (sq; S = sum D uncapped), then clipped. Micro-batching is then exact for both arms, although sq needs
the whole step's sum.

**The sq weight cap is the pre-registered fallback.** A-sq s0 (uncapped) was unstable: it clipped every step
(pre-clip gradient norm ~26 against 0.48 for van), probe_D rose after step 21 above its step-1 value, KL to the
base reached 0.21 (van ~0.03), and MATH-500 fell 12 points by step 50. The capped runs (tau = 1.40 nats, 20 x the
Phase 0 mean token KL) keep the uncapped arm's definition below tau. The cap is hashed only when set, so every
earlier config and resume state hashes as before. The early-stop guard is off by default for the same reason:
existing runs behave exactly as they did.

**vLLM colocated at 0.40, without sleep mode.** Generation and training share one 40 GB A100 in one process;
vLLM keeps 40% of the memory throughout.

**Evals at steps 25, 50, 75 and 100.** The spec evaluates every 10 steps; this is cut to four evals to save
compute.

**32 x 4, fixed.** 32 prompts x 4 rollouts = 128 sequences per step, set in the config instead of derived from
`summary_filter.json` (which recommends 32x4 for this pool anyway).

**The port check is CPU tests.** Instead of running the reference OPSD repo for 20 steps, `tests/test_losses.py`
checks D, both arms' gradients, exact micro-batching and masking against a float64 autograd version of the loss.

**LR 5.0e-6,** the official OPSD LoRA recipe. `probe_D` is the alarm for an LR too low for LoRA: if it is flat
by step 20, the log says so.

**One prompt excluded.** `train.exclude_ids` drops `math-train-intermediate_algebra-59` from the pool before
the prompt order is built. 6 of its 8 Phase 0 samples hit the grading timeout and scored 0, so its p_hat (0.0)
is unreliable. It is the only prompt in the pool with any grading timeout. Every listed id must be in the pool
file, so a misspelt id stops the run at start. The list is part of the config hash, and run_meta records it
under `phaseA.pool.excluded_ids`.

### Critic

**Common random numbers across LRs.** The validation split (per rollout step) and the minibatch shuffle come
from the trunk seed, not from the LR, so every LR trains and is selected on the same data in the same order.
Only the adapter init uses the spec's derive_seed(trunk seed, "critic", lr).

**The next rung keeps the selected LR, at K = 80 too.** The spec says so for window 25-49; for K = 80 it does
not say, and re-running the grid would cost about an hour.

**Adapter "v" is saved with an exact key mapping.** PEFT's `get_peft_model_state_dict` strips the adapter name
with `str.replace(".v", "")`, which also turns `.v_proj` into `_proj`: `save_pretrained` would write keys no
loader matches. `ValueModel.save` writes PEFT's key format itself (PEFT's own loaders read it; a test checks).

**Hub layout `critic/<run>/`,** like Phase A's `phaseA/<run>/`: a repo path is the local path below `runs/`, so
`hub_sync.py pull --path critic/van-s0 --dest runs` restores `runs/critic/van-s0`.

**Out-of-memory halving is the critic's.** On a CUDA OOM, the minibatch's partial gradient is discarded, the
micro-batch budget halved (logged, kept for the rest of the run) and the minibatch redone; exact, since the
normalization is deferred. Phase A has no automatic halving: a smaller `train.micro_batch_tokens` on resume.

**Start-up checks on the GPU.** Before training, each LR checks that only adapter "v" trains, that its weights
and the head are fp32 and that V = 0.483 exactly on real rollouts; after the first rollout step, that LoRA B has
moved (the gradient reaches the adapter, not just the head). They fail within a minute instead of hours later.

**K is in the manifest, not in the path.** An LR directory is `w<lo>-<hi>/lr_<lr>`: window 0-49 trained for K =
50 has the same path in a `--k 80 --window 0-49` run, whose evals rows would compare against other held-out
targets. The manifest's K and held-out sha256 refuse that reuse.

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
configs/      base.yaml (fixed settings), phase0.yaml, phaseA.yaml, phaseA_tthink.yaml (teacher thinking), critic.yaml,
              phaseB.yaml (the ramp), phaseB_switch.yaml (the switch), evals.yaml + evals_code.yaml
constraints/  exact package versions per platform (pip install -e . -c constraints/<file>)
src/critic_handoff/
  config.py      YAML inheritance (base:) + key=value overrides; derive_seed; `python -m critic_handoff.config --get`
  prompts.py     the only place prompts are defined; PROMPT_VERSION
  grading.py     GradingPool: eval-anything's math_verify in killable worker processes (grade_many, score)
  data.py        loaders with stable IDs, contamination check, keep rule, layout, held-out split
  rollout.py     make_llm (vLLM, LoRA), generate (one llm.generate call; optional sampled-token log-probs)
  scoring.py     completion_logits, per_token_fkl (fp32, chunked, differentiable), answer_token_mask
  batching.py    token-budget batches (Phase 0 kl stage, Phase A micro-batches)
  losses.py      opsd_backward (closed-form OPSD gradient, van | sq) + finalize_grads; value_loss
  ppo.py         Phase B math: ppo_policy_loss, gae, whiten, ramp_alpha, ramp_constant, blended_backward, check_rho,
                 token_entropy
  train_opsd.py  Phase A: LoRA policy, teacher = adapter off, the training loop, probes, evals, resume
  critic.py      ValueModel: adapter "v" + value head on the backbone (co-resident with the policy adapter)
  train_critic.py  the critic: train_on_items, replay, manifests, LR selection, final evaluation, decision, Hub
  stats.py       explained variance, MSE/MAE, OLS, Spearman, noise ceiling, TD deltas and advantages, bins
  checkpoint.py  PEFT adapters and atomic resume/fork states (optimizer, scheduler, RNG)
  evaluation.py  eval_checkpoint (eval-anything quick_eval), sandbox policy for code evals
  platform.py    cuda vs rocm, GPU name and driver (platform_info_isolated: without initializing CUDA)
  runmeta.py     run_meta.json and timing.json; the clean-tree guard; session environments and their check
  train_ppo.py   Phase B: the branches and variants, the anchors, H2, the PPO step, the ramp constant, B3's warm-up,
                 resume, the Hub's copy, the pilot and its projection
scripts/      phase0.py, promote_phase0.py, train_opsd.py, train_critic.py, eval_report.py, hub_sync.py,
              train_ppo.py, eval_final.py, phaseB_report.py, pool_fingerprint.py, build_probe.py, probe_report.py,
              crn_check.py, freeze_env.py, ...
data/         committed, small Phase 0 outputs + provenance (data/README.md)
runs/         gitignored run outputs (synced to a private HF dataset repo)
tests/        CPU-only, offline
```

## Phase B math

`src/critic_handoff/ppo.py` holds Phase B's math as pure functions; `tests/test_ppo.py` checks each against a
float64 reference. Per-token tensors are (B, T) over completion positions with a bool mask; masked positions are
selected away with `torch.where`, so a non-finite value there changes nothing.

| Function | What it computes |
|---|---|
| `ppo_policy_loss` | rho_t = exp(logp_new - logp_old), loss_t = -min(rho_t A_t, clip(rho_t, 1 - eps, 1 + eps) A_t): the un-normalized masked sum and the valid-token count (deferred normalization, as `value_loss`), plus the clip fraction (tokens where the clip binds), approx KL to pi_old (mean of (rho - 1) - log rho) and mean/max \|rho - 1\| |
| `gae` | Per sequence, R at the last valid token only and V = 0 after it (terminal, truncated completions too): delta_t = r_t + gamma V_{t+1} - V_t, A_t = delta_t + gamma lambda A_{t+1}; returns-to-go A_t + V_t. lambda = 1 gives exactly A_t = R - V_t and returns R (gamma = 1) |
| `whiten` | (A - mean) / sqrt(var + eps), mean and population variance over the batch's valid tokens; padding stays 0 |
| `ramp_alpha` | alpha = min(1, (step - K) / ramp_steps) for the update that produces policy `step` (> K) |
| `ramp_constant` | C = median(PPO gradient norms) / median(OPSD gradient norms), per minibatch |
| `blended_backward` | One micro-batch of (1 - alpha) C grad L_OPSD + alpha grad L_PPO: vanilla OPSD by `losses.opsd_backward` (closed form), PPO by autograd, combined on the logits in fp32 and backpropagated once; one normalization by the minibatch's valid tokens. alpha = 1 never reads the teacher logits |
| `check_rho` | Mean \|rho - 1\| on the first minibatch of a step's first epoch must be < tol (`RhoCheckError`) |
| `token_entropy` | H_t = -sum_v p log p of the policy at each valid position, fp32, chunked, no grad; padding selected away: the metrics' `entropy`, from the logits the reference pass already computes |

## Phase B: the PPO handoff

Each vanilla Phase A trunk (`van-s0`, `van-s1`, and `van-s2` if the hours allow: v1.4 below) forks at K = 50 into
four branches, each trained for N_B = 50 policy steps (rollout steps 50..99 make policy steps 51..100). Every
setting is in `configs/phaseB.yaml`, which inherits phaseA.yaml: the model, LoRA, sampling, pool, prompt order,
rollout seeds, grading and the policy's AdamW (lr 5.0e-6, 10 warmup updates then constant, clip 1.0) are Phase A's.
The loop is `src/critic_handoff/train_ppo.py`, the math `ppo.py` (see "Phase B math").

| Branch | Policy | Critic |
|---|---|---|
| b1 OPSD-continue | Phase A's vanilla OPSD step (train_opsd.Trainer's sample / OPSD pass / update), fresh AdamW | none |
| b2 PPO + sideways critic | PPO with the ramp, or the switch | the trunk's sideways critic: `runs/critic/van-s<seed>/w0-49/lr_<LR>/checkpoints/step_0050` (weights only) |
| b3 PPO + warm-up critic | PPO with the ramp | fresh, then 10 critic-only steps on frozen pi_K rollouts (the prompts and seeds of rollout steps 100..109) |
| b4 PPO + cold critic | PPO with the ramp, or the switch | fresh, no warm-up |

### v1.4 amendments

Decided before any Phase B data.

| # | Amendment | Why |
|---|---|---|
| 1 | **Two ramp variants.** The pre-registered 10-step ramp (`configs/phaseB.yaml`) stays the primary design for H1-H3: b1-b4. A second variant, the **switch at K** (`configs/phaseB_switch.yaml`: `phaseB.ramp_steps: 1`, alpha = 1 from the first update), runs **b2 and b4 only**. It measures the ramp's effect on b2 and whether the ramp masks the critic effect (b2 - b4). **H6:** b2-switch > b2-ramp on MATH-500 at K+20 and K+N_B. **H7** (report-only): b2 - b4 is larger with the switch than with the ramp. | Phase A showed that OPSD lowers MATH-500 here. During the ramp the PPO branches make 8 mostly-OPSD updates per batch, about 36 OPSD-weighted updates over K..K+10 against b1's 10, and the ramp down-weights the critic term in exactly the steps where the critics differ most. |
| 2 | **Third seed.** van-s2 gets Phase B too: its trunk already matches Phase B's Phase A config hash (1013129f5a6bb655). Its sideways critic is trained at the selected LR 3e-5, window 0-49. The primary analysis pools every seed with its mean@16 final evals; mean@4 only when no seed has them (v1.5.1). | Two seeds leave the branch contrasts thin. Seed 2 runs only if the pilot's projection says it fits, never because of results. |
| 3 | **Final evals.** MATH-500 at mean@16 for every Phase B run at K+20 and K+N_B, plus the base model and pi_K of each seed, all on the MI300X (`scripts/eval_final.py`). When they exist, the H1-H3 and H6 claims use them; otherwise mean@4. | Eval sampling noise is ~100% of a branch-vs-branch CI: +-1.3 points at mean@4 pooled over 2 seeds, +-0.7 at mean@16. |
| 4 | **H2 on the held-out set.** H2 is the critics' EV at the start of PPO, measured on the critic gate's held-out targets (200 prompts x 8 samples under pi_K), not on the first batch. | On one 32-prompt batch with 4-sample targets, the van-s0 critic's EV ranges -0.01 to 0.41 (95%); on the held-out set, 0.17 to 0.35. |
| 5 | **Run order on the MI300X**, each stage only if the pilot's projection fits the hours left (15% margin): 1. the pilot; 2. the base-model eval; 3. primary b1-b4 (ramp) x seeds 0, 1; 4. switch b2, b4 x seeds 0, 1; 5. final evals for what is done; 6. seed 2 (b2, b4, b2-switch, b4-switch, b3, b1); 7. its final evals. | The primary design comes first; everything after it only as the hours allow. |

### v1.5 amendments

Decided before any Phase B data, after reviewing PR #10 against the experiment's goal.

| # | Amendment | Why |
|---|---|---|
| 1 | **Stopped runs.** A stop for a non-finite loss, gradient norm, value or advantage is terminal: the run is *unstable* and never resumed (`resume_point` refuses it, exit 2, with the reason). It enters every comparison with its last policy carried forward: the state after its last completed step, saved by the stop as `adapters/step_<s>` with its sha256, evaluated like any target and marked. A stop for the sampler gap or the rho check is fixed (operational settings or code) and resumed: it never enters the analysis as stopped. The non-finite guard is on for every branch, b1 included (Phase A's guard, which Phase A turns on only with `train.stop_on_probe_rise`); Phase B refuses a non-null `train.stop_on_probe_rise`, since it has no probe-rise rule. A carried-forward entry shows the step it stands for and the step of the policy evaluated (`stopped_at`). | The pre-flight analysis silently dropped a run that stops; an unstable trajectory is a result, not missing data. |
| 2 | **Decision rules**, computed by `scripts/phaseB_report.py` (accuracies are fractions; `phaseB.analysis`). Superiority "A > B at P": the pooled 95% CI's lower bound > 0, and every seed that has the targets has an estimate > 0. Non-inferiority "A >= B within m": the pooled lower bound > -m, and every seed's estimate > -m. **Q** (the primary question): b2 > pi_K at K+N_B. **H1:** b2 > b4 at K+20 and at K+N_B. **H2:** EV(b2) >= EV(b3) within 0.05 on the held-out prompts, and b2 >= b3 within 0.01 (1 point) at K+20 and at K+N_B. **H3:** b2 > b1 at K+N_B, and b1 is not above pi_K at K+N_B (the pooled CI of b1 - pi_K does not lie entirely above 0). **H6:** b2-switch > b2-ramp at K+20 and at K+N_B. Report only: H7, pi_K - base, each branch - pi_K, b4-switch - b4-ramp, b2 - base. | The pre-flight analysis could not answer the headline question (nothing was compared with pi_K) and had no rule for H2 or for seeds that disagree. |
| 3 | **Environment anchors 4 and 5:** the prompts render, and the grader grades, as on the A100. | Nothing checked the prompt rendering and the grader on the new platform. |
| 4 | **KL to pi_K on probe steps only**, plus the final policy's KL after the last update. | The per-step pi_K forward costs about 2 A100-hours; Fig 3 needs only the probe steps and the end. |
| 5 | **A concurrency check** before the full runs: two pilots at once against one alone. | If two runs fit on the MI300X at once, the stages take less wall time. |

### v1.5.1 amendments

Decided before any Phase B data. Nothing a training step computes changes.

| # | Amendment | Why |
|---|---|---|
| 1 | **The concurrency verdict's comparison** has a tolerance: two at a time if the mean ratio <= 1.6 + 1e-9 (`RATIO_TOL`). | Python 3.12's compensated float sum makes the mean of twelve ratios of exactly 1.6 come out as 1.6000000000000003, which read as one at a time. |
| 2 | **The concurrency check compares steps that ran beside the other pilot's steps:** the other pilot's window is the span of its completed steps, not its run; a step is kept only if its whole interval lies inside that window; each concurrent pilot needs at least 3 kept steps (else exit 2); the kept and the dropped steps (with the reason) are listed. The pilots run 8 steps, the seed-1 concurrent pilot first. | The run includes the start-up (engine load, pulls, anchors, H2), which contends for almost nothing: steps beside it have ratios near 1 and biased the verdict toward two at a time. |
| 3 | **Seed 2 enters the pooled claims only with its mean@16 final evals.** A comparison uses mean@16 over the seeds that have all its targets at mean@16, the others noted ("seed 2: mean@4 only, left out"); mean@4 only when no seed has them. The projection plans each seed-2 run together with its two final evals (seed 2's pi_K with its first run); there is no separate seed-2 eval stage. | The all-or-nothing choice pulled every seed to mean@4 when seed 2 had only mean@4: sampling noise alone makes the pooled CI about 1.6x as wide over three seeds at mean@4 (1,500 prompt-seeds x 4 samples) as over two at mean@16 (1,000 x 16). |
| 4 | **One engine setting:** `engine.gpu_memory_utilization: 0.25` in `configs/phaseB.yaml` (operational) for the pilots, the runs and the evals. | At 0.25 (48 GB of 192) the KV cache (~40 GB) still holds a full batch of 128 x ~2,300 tokens (~34 GB at ~112 KB a token), so it need not change with the concurrency verdict. |

### v1.5.2 amendments

Decided before any Phase B data. Nothing a training step computes changes.

| # | Amendment | Why |
|---|---|---|
| 1 | **The concurrency verdict compares a step only with the same seed's solo step.** The three pilots must be one branch and variant (exit 2 otherwise). The verdict uses only the concurrent pilots with the solo pilot's seed (conc-s0, together at least 3 kept steps; exit 2 if there is none). Another seed's pilot (conc-s1) is the load: its window bounds the kept steps, and its ratios are listed as "another seed's steps: not in the verdict". | Two seeds' step times differ by their own workload. In Phase A (A100, van-s0/s1/s2), seed 1's step time differed from seed 0's by -13% to +19% per step, and its mean over any 8 steps between 41 and 100 ran 0.96-1.06x seed 0's (seed 2: 0.96-1.14x). Generated tokens do not explain it (correlation of the logs 0.04-0.16). Half the pooled ratios carried that offset, moving the mean by roughly 3-7%: enough to flip a verdict near 1.6. |
| 2 | **Seed 2 runs only as far as the projection says:** the first N runs in the pre-registered order (N from the pilot report's seed-2 stage), each followed by its final evals, and none started once the hours left no longer cover it with its evals. | The projection usually plans a prefix of seed 2 (`runs_that_fit`); a run cut off by the credits costs its hours and adds nothing to any claim. |

- **Names.** A run is `b1-<trunk>` for b1 and `<branch>-<variant>-<trunk>` for b2-b4, `<variant>` being
  `ramp<R>` (`phaseB.ramp_steps` = R > 1) or `switch` (R = 1) and `<trunk>` the Phase A run it forks:
  `b1-van-s0`, `b2-ramp10-van-s0`, `b2-switch-van-s0`, `b4-ramp10-van-tthink-s0`. Its directory is
  `runs/phaseB/<name>` (a pilot's `runs/phaseB_pilot/<name>`), its Hub path `phaseB/<name>`. b1 has no ramp: it
  runs only with `configs/phaseB.yaml` (`phaseB.ramp_steps` 10); any other value is refused.
- **Start.** The policy adapter is loaded from `runs/phaseA/van-s<seed>/fork_step0050/adapter/`. Fresh critics
  use `derive_seed(trunk seed, "critic", LR)` and head bias 0.483: exactly the initialization `train_critic` gave
  the sideways critic, so b2-b4 start from the same one. The critic's AdamW runs at `selected_lr` from
  `runs/critic/van-s0/w0-49/selection.json`, the same file for every seed; the run refuses to start without it.
  The head runs at 10x that LR, with 10 warmup updates then constant (B3's warm-up updates count) and clip 1.0.
  The trunk's recorded Phase A config hash must equal that of this config's Phase A settings, so a branch samples
  exactly the batches the trunk would have; the four branches of a seed share their first batch.
- **One model.** The frozen bf16 base holds the policy adapter "default", a frozen copy of the fork ("pi_K",
  for the KL to pi_K) and, for b2-b4, the critic's adapter "v" + value head.
  - vLLM, `adapters/` and `resume/policy` get "default" alone (`selected_adapters=["default"]`); the critic is
    saved with `ValueModel.save`.
  - Adapter switches (`ValueModel.activated`, `train_ppo.with_adapter`, and `train_opsd.adapters_disabled` for
    the teacher) put every adapter's requires_grad back: PEFT's `set_adapter` and `disable_adapter` freeze every
    adapter but the active one.
  - At the fork, KL(policy || pi_K) must be exactly 0 before any update: a start-up check.
- **The ramp.** The batch producing policy step K+j is trained with alpha = min(1, j / 10): 0.1 for the first
  batch, 1 from step K+10. The policy gradient is (1 - alpha) C_b grad L_OPSD + alpha grad L_PPO, and the teacher's
  logits are computed only while alpha < 1.
  - C_b is measured once, on the first batch (pi_K's rollouts), before any policy update (b3: after its
    warm-up): per minibatch of the first epoch, the norms of grad L_PPO and grad L_OPSD alone, with no update.
  - C_b = median / median. It is stored in the metrics row, run_meta and the resume state, so a resume reuses it.
- **The switch** (`configs/phaseB_switch.yaml`) is the ramp's PPO step with alpha = 1 from the first update: C_b is
  never measured, the teacher's logits and the two terms' norms are never computed, and `C_b` is null and `ramp`
  "switch" in run_meta, `state.json` and every metrics row. Everything else (fork, critics, prompts, seeds,
  optimizers, checks, outputs) is the ramp's.

**The anchors.** A fresh start, and the pilot, first checks that the platform (the MI300X) starts from what the
trunk and the critic pipeline measured on the A100, before any generation or update. All of them run; any failure
refuses the run (`TrunkError`, exit 2) with the measured and expected values; the results go into run_meta
(`phaseB.anchors`) and the pilot report. A resume skips them (its run_meta keeps the start's). Every branch, b1
included, locates (and pulls) the trunk's critic held-out targets for anchors 4 and 5.
1. *The policy is the trunk's pi_K:* its probe_D on the trunk's `probe_set.parquet` (`train_opsd.mean_kl`, the
   run's micro-batch and chunk settings) equals the probe_D the trunk recorded at rollout step K in its
   `metrics.jsonl` (pulled if missing) within `phaseB.anchors.probe_rel_tol` = 2% relative: van-s0 0.054832,
   van-s1 0.052679, van-s2 0.043054. The base model loaded by mistake shows up as ~60% (van-s0's step-0 probe_D
   is 0.087); numerics across platforms should stay well inside 2%. The tolerance is operational: a false
   refusal in the pilot can be investigated and the tolerance changed.
2. *vLLM gets exactly the fork:* the policy saved for vLLM (`adapter_current/`, the policy alone) holds the fork
   adapter's tensors: the same names, `torch.equal` on each (tensors, not the file's sha256: PEFT versions may
   write other metadata).
3. *b2's critic is the sideways critic:* its V(s_0) on the 200 held-out prompts (`critic/<trunk>/heldout_p50.parquet`,
   via `train_critic.predict_states`) matches the A100 values the critic pipeline recorded for it
   (`critic/<trunk>/w0-49/critic_eval_prompts.parquet`): max |difference| <= `phaseB.anchors.v0_abs_tol` = 0.02.
4. *The prompts render as on the A100:* re-rendered with this run's tokenizer and `prompts.encode`, thinking off,
   exactly as `train_critic.generate_heldout` and `scripts/build_probe.py` rendered them (questions and solutions
   looked up by id in `data.load_train_pool`), the student prompt of each held-out prompt and the student and teacher
   prompts of the shared probe file (`train.probe_file`; its `teacher_prompt_ids_thinking` too with
   `train.teacher_thinking`) must equal the stored ids exactly. A failure names the prompt id and the first differing
   position, with a decoded window around it.
5. *The grader grades as on the A100:* every completion of the held-out targets is regraded (its text against its
   prompt's answer, `train_opsd.grade_rollouts` in this run's grading pool) and must get its stored reward wherever
   both the stored and the new `grade_status` are "ok"; the first differences (prompt id, sample, stored vs new) and
   the counts compared and skipped are recorded.

**H2 at K.** Before the first policy update (b3: after its warm-up; b4: the fresh critic), b2-b4 evaluate their
critic on the critic pipeline's held-out targets: V(s_0) per prompt against p_hat_K, the mean reward of the
prompt's 8 samples under pi_K. EV, its percentile bootstrap CI over prompts (`phaseB.critic_heldout`: 10,000
replicates, seed 0, as critic.yaml), the bias mean V(s_0) - mean p_hat_K, the binomial noise ceiling, and the
prompt and sample counts go into `critic_heldout_K.json`, run_meta (`phaseB.critic_heldout_K`) and the first
metrics row; `critic_heldout_K.parquet` holds the per-prompt rows (prompt id, source, level, p_hat_k, v0).
Targets that are not pi_K's are refused before anything runs: every row's `adapter_id` must be one sha256, that of
the trunk's `adapters/step_0050/` weights file, whose tensors must equal the fork adapter's, and every prompt of
`critic_heldout` must have exactly samples 0..n-1. The batch-level `ev_v0` (V(s_0) against the batch's 4-sample
means) is still logged every step (Fig 4).

**One PPO step** (rollout step s, producing policy step s+1):
1. vLLM samples 32 prompts x 4 rollouts with the current policy (Phase A's prompts and seeds), which are graded;
   the probes run on Phase A's schedule (the trunk's `probe_set.parquet`, and `probe64_D`).
2. No grad, before any update:
   - the old log-probs, from the training model (never vLLM's), in the micro-batches the first epoch's updates
     use, so rho is exactly 1 on its first minibatch;
   - from the same logits, the policy's token-mean entropy (fp32, chunked), every step; and at K (the fork check)
     and on probe steps only, the pi_K forward and KL(policy || pi_K) (null on the other steps). b1's reference pass
     (KL to pi_K and entropy) runs only at K and on probe steps; V(s_t).
   A sampler gap above `train.sampler_gap_stop` stops here.
3. `ppo.gae` twice, with R at each rollout's last valid token (EOS-ended or truncated) and V = 0 after it:
   - lambda 0.95 (gamma 1) gives the advantages, whitened once over the whole batch's valid tokens;
   - lambda_critic 1 gives the value targets, which are R at every valid token (checked). The critic never trains
     on the advantages.
   A non-finite V or advantage at a valid token stops the run here (`non_finite_values`), before the check.
4. The first step of a ramp only: C_b.
5. 2 epochs x 4 prompt-grouped minibatches (`train_critic.prompt_minibatches`, seeded with (seed, "phaseB", step,
   epoch)). Per minibatch:
   - the blended policy update (`ppo.blended_backward` with alpha and C_b), clip, AdamW;
   - then a critic update on the same minibatch (masked MSE against R, deferred normalization), clip, AdamW.
   `ppo.check_rho` runs on the first minibatch of the first epoch, before its update: mean |rho - 1| must be
   < 1.0e-3. On ramp steps the two terms' gradient norms are also logged on that minibatch.
6. A non-finite V or advantage, a failed rho check, or a non-finite loss or gradient norm stops the run. The state
   from before the step's first update is saved (kept in CPU memory during the step), the reason goes into the
   metrics row and run_meta, and the run exits with code 3. A non-finite stop is terminal (v1.5): its policy is also
   saved as `adapters/step_<s>` (if missing), with the path and sha256 in the stop's `early_stop`, and the resume
   state records it, so a rerun is refused (exit 2). b1 stops the same way on a non-finite loss or gradient norm:
   Phase A's guard in `opsd_update`, which Phase A turns on only with `train.stop_on_probe_rise`, is always on in
   Phase B (run_meta: `phaseB.non_finite_guard: true`). It also stops a NaN loss whose gradients are finite, an
   update Phase A's default would apply. Phase B has no probe-rise rule: `train.stop_on_probe_rise` must be null.

After the last update of a run (not a pilot), KL(pi_final || pi_K) and kl_to_base of the final policy on the last
batch's rollouts go into the last metrics row (`final_kl_to_pi_K`, `final_kl_to_base`): Fig 3 needs the K+N_B
policy, which samples no batch.

### Commands

**The MI300X environment.** After installing the ROCm environment (see "Setup") and before
`scripts/freeze_env.py`, install Phase A's grader and run the tests there; with network, the real Qwen3 template
test runs too:

```bash
pip install math-verify==0.9.0    # Phase A's grader (constraints/cuda-phaseA.txt)
pytest -q
```

van-s2 needs its sideways critic first (see "Critic"). The GPU pilot: 8 steps of b2 with the ramp into
`runs/phaseB_pilot/b2-ramp10-van-s0`, no push. It needs the trunk's and the critic's files (pulled with
`--hf_repo`), and `data/probe64.parquet` (see Phase A's "Probes"; or `train.probe_file=null`). `--hours` is the
GPU time left once the pilot is done (`HOURS_LEFT` below). It is checked against nothing else, so a wrong value
plans stages that do not fit. Every pilot runs with `phaseB.pilot.steps=8` (operational), so the solo
pilot's projection uses 8 steps and the concurrency check below compares like with like. `engine.gpu_memory_utilization`
is 0.25 in `configs/phaseB.yaml` for the pilots, the runs and the evals alike (v1.5.1): no command overrides it.

```bash
HF=<hf-user>/critic-handoff-runs
# the van-s2 critic is done (PASS, 2026-12-12): train_ppo.py --hf_repo pulls what it needs
HOURS_LEFT=<the MI300X GPU-hours left once the pilot is done>
python scripts/train_ppo.py --branch b2 --seed 0 --pilot --pilot_eval full --hours $HOURS_LEFT --hf_repo $HF \
    phaseB.pilot.steps=8
```

It prints and writes `pilot_report.json`:
- the anchors and H2, as a real start measures them;
- the adapters it loaded: the policy (the fork's file and sha256, KL to pi_K = 0 at the fork, and whether vLLM's
  first adapter was exactly the fork's file) and the critic (sideways checkpoint and sha256, or fresh and its seed);
- per step: alpha, the sampler gap (vLLM's LoRA serving), |rho - 1| on the first minibatch, the entropy; C_b;
- a checkpoint round trip: `resume/` after the last step, loaded back through the resume path (identity checks,
  `restore`) and compared with the live state: every policy and critic tensor, both optimizers and schedulers, the
  RNG and C_b;
- `--pilot_eval full` (the default): after its steps, the production eval (`eval_checkpoint`, both sets, mean@4)
  on the last step's adapter, timed (t_eval), then MATH-500 alone, timed; `--pilot_eval N` makes both smoke evals
  of N examples per set, `none` skips them. They exercise the eval path on ROCm before the real runs;
- the mean time per phase and peak memory, and the projection of decision 5's stages, from the per-phase means of
  its completed steps:
  - t_gen = generate + grade + save + probe / probe_every; t_ref = old_logprobs, t_val = values,
    t_pol = policy_update, t_crit = critic_update, t_tea = teacher; t_cb = ramp_constant at the first step
    (measuring C_b), t_tn = ramp_constant on a later ramp step (the term norms);
  - PPO switch step: t_sw = t_gen + t_ref + t_val + t_pol + t_crit; switch run: N_B t_sw;
  - PPO ramp run: N_B t_sw + (R - 1)(t_tea + t_tn) + t_cb;
  - b1 step ~ t_gen + t_ref / probe_every + t_tea / E + t_pol / E (an estimate: b1's reference pass runs on probe
    steps only, and one pass where PPO makes E = 2; the PPO t_ref, its mean over the pilot's steps, slightly
    overestimates: the first is a probe step);
  - b3 extra: (hi - lo + 1)(t_gen + t_crit / E), the warm-up training one epoch per batch;
  - evals per run: len(eval_steps) x t_eval (5 at N_B = 50), plus b1's fork eval;
  - final evals of seeds 0 and 1: (2 per run + 1 per seed + 1 base) x t_eval16, t_eval16 = (16 / 4) x the
    MATH-500-alone eval (generating and grading 4x the samples);
  - a seed-2 run: the run + its two final evals (2 t_eval16), + seed 2's pi_K eval (t_eval16) on its first run. A
    seed-2 run is planned only with its evals, since the report pools seed 2 only at mean@16; there is no separate
    seed-2 eval stage (v1.5.1);
  - for each stage in order, its hours x 1.15 and the running total, marked by whether it fits `--hours`; a stage
    that does not fit is skipped and the final evals cover what was planned before them (seed 2 lists, in order,
    the runs that would fit with their evals). Then the largest N_B >= 30 for which the primary stage alone fits
    `--hours`.

  A switch pilot cannot estimate b1 or the ramp (no teacher, no C_b): it prints that instead of a projection, as
  does a b1 pilot. A pilot that stops early (the sampler gap, the rho check) or is refused (an anchor) still
  prints and writes what it measured. It keeps `train.sampler_gap_stop` at 0.05: if the MI300X's gap sits above
  that, the pilot stops at its first step with the gap in its report; rerun it with
  `train.sampler_gap_stop=null` to measure all its steps.

**The concurrency check.** After the solo pilot, two pilots at once (seeds 0 and 1), then the comparison. Start
the seed-1 pilot first: it pulls seed 1's trunk and critic files, which the solo pilot (seed 0) already pulled. Start
the seed-0 one 60 s later. The solo pilot has already written vLLM's compile cache, so no longer stagger is needed.

The verdict reads conc-s0 against the solo pilot: both are seed 0, so they sample the same batches step by step and
only the contention differs. A ratio across seeds would add the seeds' own workload difference: in Phase A, seed 1's
mean step time over 8 steps ran 0.96-1.06x seed 0's, which moves a pooled mean by roughly 3-7%, enough to flip a
verdict near 1.6. conc-s1 is the second run's load: started 60 s earlier, its steps drift in phase against seed 0's,
so they sample the overlaps the real runs will see.

```bash
python scripts/train_ppo.py --branch b2 --seed 1 --pilot --pilot_eval none --hf_repo $HF \
    run_dir=runs/phaseB_pilot/conc-s1 phaseB.pilot.steps=8 &
sleep 60
python scripts/train_ppo.py --branch b2 --seed 0 --pilot --pilot_eval none --hf_repo $HF \
    run_dir=runs/phaseB_pilot/conc-s0 phaseB.pilot.steps=8
wait
python scripts/concurrency_check.py runs/phaseB_pilot/b2-ramp10-van-s0 runs/phaseB_pilot/conc-s0 runs/phaseB_pilot/conc-s1
```

`scripts/concurrency_check.py` reads each pilot's seed, branch and variant from its `run_meta.json` and refuses
(exit 2) pilots that are not one branch and variant. It compares steps that ran beside the other pilot's steps, never
beside its start-up (the engine load, the pulls, anchors 1-5 and H2 contend for almost nothing, so a step beside them
has a ratio near 1):
- the other pilot's window is the span of its completed steps, from its first step's start
  (`finished_at - wall_seconds`) to its last step's end;
- a step is kept only if its whole interval lies inside that window (its edges included) and the solo pilot has the
  same step; every other step is listed as dropped, with its reason: "outside the other pilot's steps" or "no solo
  step to match";
- the verdict uses only the concurrent pilots with the solo pilot's seed (conc-s0), which together need at least 3
  kept steps; otherwise it exits 2 with the counts: rerun the pilots with more steps (`phaseB.pilot.steps`). With
  no concurrent pilot of the solo pilot's seed, it exits 2;
- a pilot of another seed (conc-s1) is the load: its window bounds conc-s0's kept steps, its ratios are listed as
  "another seed's steps: not in the verdict", and it needs no kept steps.

It prints each pilot's kept and dropped steps, the per-step time ratio concurrent / solo of the verdict's pilot (mean
and max), the implied throughput 2 / mean ratio, each pilot's peak GPU memory, and the verdict: **two at a time** if
the mean ratio is <= 1.6 (at least 1.25x the throughput; compared with a tolerance of 1e-9), else **one at a time**.
It writes `concurrency_check.json` next to the solo pilot, naming the pilots the verdict used (`verdict_pilots`) and
the load (`load_pilots`). If the verdict is two at a time:
- run two loops in parallel, one for seed 0's runs and one for seed 1's, splitting each stage's runs between them,
  and run the final evals beside a training run;
- divide the projection's stage hours by the measured throughput;
- check that the CPU count covers two grading pools (`grading.num_workers` is operational).

Commit two things before the runs:

```bash
# 1. configs/phaseB.yaml, train.sampler_gap_stop: the value the pilot prints, max(0.05, 4 x its mean sampler gap)
# 2. the environment, frozen; every machine of the runs installs from it
python scripts/freeze_env.py constraints/rocm-phaseB.txt
pip install -e ".[dev]" -c constraints/rocm-phaseB.txt
```

The pilot is an engineering check, not a result: nothing else is tuned from it. If the largest N_B it prints is below 50, run every stage with
`phaseB.steps=<that N_B>` (operational: eval_final.py reads each run's N_B from its run_meta; every run of a seed
needs the same N_B, or the report refuses to compare them). Then decision 5's stages, each only if the projection
said it fits.

**CRN on the platform.** Once the first real run has passed step K, check that it sampled the pilot's prompts and
rollouts at step K, and write the result into the run log:

```bash
python scripts/crn_check.py runs/phaseB_pilot/b2-ramp10-van-s0 runs/phaseB/<that run>
```

A mismatch invalidates nothing: it means C_b was measured on other batches than the pilot's, and the paired
comparisons lose some precision; note it in the report. The stages:

```bash
HF=<hf-user>/critic-handoff-runs
python scripts/eval_final.py --standard --hf_repo $HF                    # 2. the base model, both sets, mean@4
for seed in 0 1; do for branch in b1 b2 b3 b4; do                         # 3. primary: the ramp
  python scripts/train_ppo.py --branch $branch --seed $seed --hf_repo $HF
done; done
for seed in 0 1; do for branch in b2 b4; do                               # 4. the switch
  python scripts/train_ppo.py --config configs/phaseB_switch.yaml --branch $branch --seed $seed --hf_repo $HF
done; done
python scripts/eval_final.py --seeds 0 1 --hf_repo $HF                    # 5. final evals of what is done
N=<the number of seed-2 runs that fit: see below>                         # 6. seed 2: the first N, in order
runs=("--branch b2" "--branch b4" "--config configs/phaseB_switch.yaml --branch b2"
      "--config configs/phaseB_switch.yaml --branch b4" "--branch b3" "--branch b1")
for run in "${runs[@]:0:$N}"; do
  python scripts/train_ppo.py $run --seed 2 --hf_repo $HF
  python scripts/eval_final.py --seeds 2 --hf_repo $HF                    #    each run with its final evals
done
```

N comes from the solo pilot's `pilot_report.json` (`runs/phaseB_pilot/b2-ramp10-van-s0/`), the seed-2 stage of
`projection.stages`: 6 if it `fits`, else the length of its `runs_that_fit` (0 if it has none). If the verdict was
two at a time, count again with the stage hours divided by the measured throughput: walk the stage's `runs` (each
run's hours with its evals), in order, divided by the throughput, while they fit the hours left after stage 5.
Before each seed-2 run, compare the GPU hours left with that run's projected hours (with its evals, the stage's
`runs`), and stop when it no longer fits: a run cut off by the credits costs its hours and adds nothing to any claim.

Seed 2 enters the pooled claims only with its mean@16 final evals (v1.5.1), so each seed-2 run is followed by
`eval_final.py --seeds 2`: it evaluates the run just done (and seed 2's pi_K after the first) and skips what it
already holds. The projection counts each seed-2 run with these evals.

`scripts/eval_final.py` (settings in `phaseB.final_eval`: MATH-500, 16 samples) evaluates, with this config's
sampling and grader, the base model, each seed's pi_K (its fork adapter) and each done Phase B run's adapters at
K+20 and at its last step K+N_B (N_B read from the run's run_meta), pulling from the Hub what is not here. An
unstable run (a non-finite stop) is evaluated with its last policy carried forward: at each point it did not reach,
its stopped policy (`adapters/step_<s>`, checked against the sha256 its stop recorded); the rows carry
`carried_forward`, `stopped_at` and `stop_reason`, and `points` (the analysis points a target stands for). A run
stopped for anything else is noted, "fix and resume", and not evaluated. It refuses an adapter whose sha256 is not
the one recorded for it (a run's metrics row of that step, `adapter_sha256`; a stopped policy: its `early_stop`;
pi_K: the `fork_adapter_sha256` of the seed's runs, else the trunk's `adapter_id` at rollout step K), skips the
targets `evals_final.jsonl` already holds, and pushes to `phaseB_final/` after each target; `--dry_run` lists the
targets and the runs left out. Then the pre-registered analysis, written before the data:

```bash
python scripts/hub_sync.py pull --repo $HF --path phaseB_final --dest runs   # when they are not here
python scripts/hub_sync.py pull --repo $HF --path phaseB --dest runs --include "*/run_meta.json" \
    --include "*/critic_heldout_K.parquet" --include "*/metrics.jsonl"  # + "*/evals.jsonl" "*/eval/**": mean@4
python scripts/phaseB_report.py --seeds 0 1 2
```

`scripts/phaseB_report.py` writes `runs/phaseB_final/report/report.json` and `report.md`, the claims first:
- **Claims** (v1.5): Q, H1, H2 (both parts), H3 (both parts) and H6, each part with its rule, the numbers it used
  (the pooled estimate and CI, the per-seed estimates, the seeds) and `met` (true, false, or null when a target is
  missing), and each hypothesis's verdict, which needs every part at every point.
- **Accuracy:** at K+20 and K+N_B, each run's MATH-500 accuracy per seed and pooled (the per-problem mean over
  seeds); pi_K per seed (the same at every point: `pi_K/<trunk>` at mean@16, else b1's own eval at K) and the base.
- **Contrasts:** the paired bootstrap over problems (10,000 replicates, seed 0, 95%) of b2 - pi_K (Q), b2 - b4 (H1),
  b2 - b3 (H2), b2 - b1 and b1 - pi_K (H3), b2switch - b2ramp (H6), and report-only (b2 - b4)switch -
  (b2 - b4)ramp (H7), pi_K - base, b3/b4/b2switch/b4switch - pi_K, b4switch - b4ramp and b2 - base. Each entry keeps
  its per-seed estimates, their SD (`seed_sd`) and whether their signs agree (`signs_agree`), pools every seed with
  its mean@16 final evals (a seed that has its targets only at mean@4 is left out and noted, "seed 2: mean@4 only,
  left out"; mean@4 only when no seed has them at mean@16; the same for each accuracy), and marks a carried-forward
  target with
  the step it stands for and the step of the policy evaluated (`stopped_at`). Within a seed, a contrast's runs must
  stand for the same policy step at its point (the same N_B): otherwise ValueError.
- **H2:** the paired bootstrap over held-out prompts of EV(b2) - EV(b3) from the runs' `critic_heldout_K.parquet`,
  per seed and pooled.
- **Stops:** every stop per branch (run, step, reason): carried forward, or fix and resume.
- **CRN at K:** per seed, each run's and pilot's `rollout_sha` and `prompt_ids_sha` at rollout step K, identical or
  the groups that differ.

Rerunning a command resumes from `resume/`.
- **What must match:** a resume refuses another branch, variant (`ramp_steps`), seed, K, trunk, fork state (the
  sha256 of its adapter and `state.json`), critic (LR, source, weights), pool or config hash
  (`train_ppo.OPERATIONAL_KEYS` may change, e.g. more `phaseB.steps`). It also refuses an incomplete state: a file
  of it missing, or files without `state.json`. An interrupted write leaves the previous state in place
  (`checkpoint.write_dir_atomic`).
- **The Hub's copy:** with `--hf_repo`, a fresh start (no local `resume/state.json`) is refused (exit 2) when the
  Hub already holds `phaseB/<name>/resume/state.json` or `metrics.jsonl`; the message gives the
  `scripts/hub_sync.py pull` command that restores the run dir, so a rerun resumes. `--restart_from_k` starts over
  anyway, and its first push deletes the run's remote files (`--delete '**'`) so stale steps never mix with new
  ones; it is refused when a local resume state exists (delete `resume/` first).
- **Checkout and environment:** a dirty checkout or a changed environment is refused, as in Phase A.
- **Run directory:** a run directory never takes another branch, variant, seed or trunk.
- **Unstable runs:** a run stopped for a non-finite loss, gradient norm, value or advantage is never resumed (exit
  2): its stopped policy enters the analysis carried forward. A sampler-gap or rho stop is fixed and resumed.
- **Exit codes:** 2 for a refusal (an anchor or an unstable run included), 3 for an early stop.

### Outputs

| Path | Contents |
|---|---|
| `metrics.jsonl` | One row per step. Every branch: ramp (the variant; null for b1), lr, reward_mean, truncation_rate (and n_truncated_output, n_truncated_context, n_empty), finished_accuracy, mean_completion_len, n_tokens, sampler_gap, probe_D and kl_to_base (every probe_every steps, on the trunk's probe set), probe64_D, kl_to_pi_K (at K and on probe steps; null otherwise), entropy (the policy's token mean before the update; b1: at K and on probe steps), final_kl_to_pi_K and final_kl_to_base (the last row of a run, not of a pilot: the final policy on the last batch), the policy's pre-clip gradient norms, micro_batch_tokens, rollouts_total (the run's rollouts so far, B3's warm-up included), adapter_sha256 (of `adapters/step_XXXX/` when the step saved it), by_group, rollout_sha, prompt_ids_sha, timings, memory. PPO branches add alpha, C_b (on the first row also the measured norms), loss_ppo (per epoch), loss_opsd (alpha < 1), clip_frac and approx_kl (per epoch), rho_dev_mean/max (first minibatch), grad_norm_ppo_mb0 and grad_norm_opsd_mb0 (ramp steps), value_loss (per epoch), critic_grad_norms and lr_critic, online EV per minibatch and the critic's online_pre_update_* metrics, ev_v0 and ev_v0_reward (V(s_0) against R), critic_bias (mean V(s_0) - mean R, before the step's updates), advantage and value stats, critic_micro_batch_tokens and critic_oom_halvings; the first row also critic_heldout_K (H2). b1 rows carry Phase A's OPSD fields instead of the PPO ones. A stop's row carries early_stop (reason, step, state_step; a non-finite stop also the saved policy's path and sha256) |
| `rollouts/step_XXXX.parquet` | Phase A's rollout schema plus branch, alpha, old_logprob[t], value[t], advantage[t]; D[t] where computed (b1; alpha < 1) |
| `critic_heldout_K.parquet`, `.json` | b2-b4, H2: the critic's V(s_0) and p_hat_K per held-out prompt (prompt id, source, level), and EV, its CI, bias, noise ceiling and counts |
| `warmup/` | b3: the warm-up's rollouts (`step_0100.parquet` ...) and `metrics.jsonl` (train_on_items' rows, with rollout_sha, prompt_ids_sha and rollouts_total) |
| `adapters/step_XXXX/`, `critic/step_XXXX/` | Every 10 steps, at eval steps and at the end: the policy (vLLM format, the policy's tensors only) and the critic (`ValueModel.save`) |
| `evals.jsonl`, `eval/step_XXXX/` | `evaluation.eval_checkpoint` every 10 steps and at K+20 and K+N_B; b1 also evaluates pi_K at step K, once per seed |
| `resume/` | One atomic state: `policy/`, `policy_optimizer.pt`, `policy_scheduler.pt`, `critic/`, `critic_optimizer.pt`, `critic_scheduler.pt` (b2-b4), `rng.pt`, `state.json` (step, branch, ramp_steps and ramp, seed, K, trunk, the fork state's sha256s, the critic's source, LR and sha256, C_b and its norms, the run's rollout counts, config hash, commit and clean-tree flag; a non-finite stop as `unstable`, which no resume accepts; written last) |
| `run_meta.json`, `timing.json` | Provenance as Phase A's, plus the name, variant, trunk, the fork state's sha256, the critic's source, LR and sha256, the anchors, H2, C_b, the warm-up and what the Hub held at the start (`hub_copy`), `non_finite_guard: true` (the guard is always on), and a stop's `early_stop` (a non-finite one with its saved policy's path and sha256); `pilot_report.json` and `pilot_eval/` for a pilot. `timing.json`: this session's work (steps_done, rollouts), and the run's `warmup_rollouts` and `total_rollouts` (warm-up included, across sessions: the count Fig 2 charges a branch) |
| `runs/phaseB_final/` | `scripts/eval_final.py`: `evals_final.jsonl` (one row per target: run, step, points, carried_forward, stopped_at and stop_reason, adapter path and sha256, settings, summary), `<target>/quick_eval_*.json` (the per-problem results), `report/` (`scripts/phaseB_report.py`); Hub `phaseB_final/` |
| `runs/phaseB_pilot/<solo pilot>/concurrency_check.json` | `scripts/concurrency_check.py`: the pilots' branch, variant and seeds; each concurrent pilot's kept steps (with their ratios against the solo pilot's) and dropped steps (with the reason), whether it is in the verdict or the load; each pilot's step window; `verdict_pilots` and `load_pilots`; mean and max ratio, throughput, each pilot's peak memory, the verdict |
