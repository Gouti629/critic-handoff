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

IDs are `gsm8k-train-<i>`, `gsm8k-test-<i>`, `math-train-<subject>-<i>`, `math500-<i>`, where `<i>` is the
row index in the source split (see `src/critic_handoff/data.py`). Row indices only name the same questions at
fixed dataset revisions. The revisions are pinned in `configs/base.yaml` and recorded in `heldout.json` and in
the provenance block below. `promote_phase0.py` refuses a run made under different revisions.

## Provenance

<!-- provenance:start -->
_Not promoted yet. Run `python scripts/promote_phase0.py` after a full Phase 0 run._
<!-- provenance:end -->
