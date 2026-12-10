# data/

Small, decision-making outputs of Phase 0, committed to git. `scripts/promote_phase0.py` writes everything
here from a finished run directory. Large artifacts (rollouts, full eval texts, per-token KL) stay in `runs/`
and in the private Hugging Face dataset repo (`scripts/hub_sync.py`).

| Path | Contents |
|---|---|
| `filtered_pool.jsonl` | Training pool, one `{id, source, level, p_hat}` per line, sorted by id: prompts with 1/8 <= p_hat <= 7/8 over 8 samples, plus a seeded sample of p_hat = 0 prompts (20% of the kept count), minus the critic held-out prompts |
| `heldout.json` | `math500` and `gsm8k_test` eval IDs, plus `critic_heldout`: 200 seeded filtered-pool prompts kept out of training for critic checks |
| `phase0/summary_teacher.json` | Step 0a: student vs teacher pass rates and gap by source, truncation, pass-gap gate |
| `phase0/summary_kl.json` | Step 0a: per-token forward KL(teacher \|\| student) statistics and gates |
| `phase0/summary_eval_step0.json` | Step-0 baseline: MATH-500 and GSM8K test, mean@4 |
| `phase0/summary_filter.json` | Step 0b: p_hat histogram, kept counts by source, truncation, recommended layout |
| `phase0/pass_rates.jsonl` | Step 0b: per-prompt `{id, source, level, n, k, p_hat, n_truncated, n_truncated_correct, n_grading_timeouts, n_grading_crashes, mean_tokens, shard}`. Truncated samples are graded like any other (see the README's "Decisions"). Grading timeouts and crashes scored 0 |
| `phase0/timing.json` | Wall time and new tokens/s per stage |
| `phase0/run_meta.json` | Per stage: git commit, resolved config, platform, package versions, PROMPT_VERSION, grader |
| `pool_fingerprint_v2.json` | `scripts/pool_fingerprint.py`: fingerprints v1 (id, answer, question) and v2 (with the reference solution) of the train pool, the filtered pool and the Phase A pool, the dataset revisions and the `datasets` version. Runs refuse a pool that differs from it |
| `probe64.parquet`, `probe64.json` | `scripts/build_probe.py` (not built yet: it needs Phase 0's filter rollouts from the Hub): the shared 64-prompt probe set (critic_heldout prompts, Phase 0's base-model sample 0) and its manifest (prompt ids, seed, model revision, prompt fingerprint, sha256) |

IDs are `gsm8k-train-<i>`, `gsm8k-test-<i>`, `math-train-<subject>-<i>`, `math500-<i>`, where `<i>` is the
row index in the source split (see `src/critic_handoff/data.py`). Row indices only name the same questions at
fixed dataset revisions. The revisions are pinned in `configs/base.yaml` and recorded in `heldout.json` and in
the provenance block below. `promote_phase0.py` refuses a run made under different revisions.

## Provenance

<!-- provenance:start -->
| | |
|---|---|
| Model | `Qwen/Qwen3-1.7B` @ `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Datasets | `openai/gsm8k` @ `740312add88f781978c0658806c59bc2815b9866`<br>`EleutherAI/hendrycks_math` @ `21a5633873b6a120296cce3e2df9d5550074f4a3`<br>`HuggingFaceH4/MATH-500` @ `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`<br>`google-research-datasets/mbpp` @ `4bb6404fdc6cacfda99d4ac4205087b89d32030c` |
| PROMPT_VERSION | `v1` (fingerprint `f534a01511952cdd`) |
| Grader | `eval_anything.rewards.scorers.math_verify|eval-anything==0.2.0|math-verify==0.9.0` |
| Git commit (run) | `1550e56987eac96718dffd97eed8dfa80d11ee49` |
| Git commit (promote) | `1550e56987eac96718dffd97eed8dfa80d11ee49` |
| Run finished | 2026-12-05T00:27:46+00:00 |
| Promoted | 2026-12-05T00:27:57+00:00 |
| Platform | cuda / NVIDIA A100-SXM4-40GB x1 / torch 2.14.0+cu130 |
| Sampling | T=1.0, top_p=1.0, max_new_tokens=2048, seed=0, thinking off |
| Train pool | 13054 prompts (fingerprint `b464c8590082bac0`) |
| Filtered pool | 4431 kept + 886 p_hat=0 = 5317; 200 held out for critic checks -> 5117 in filtered_pool.jsonl |
| Recommended layout | 32x4 (prompts x rollouts, from the 5317-prompt pool) |
| Truncation (filter) | 5.07% of samples hit max_new_tokens; 0.02% were truncated but scored 1 (kept as correct) |
| Gates | pass_gap_points = 17.12 (needs >= 10.0): PASS<br>mean_token_kl = 0.07038 (needs >= 0.01): PASS<br>answer_kl_share = 0.06874 (needs <= 0.5): PASS |
<!-- provenance:end -->
