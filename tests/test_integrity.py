"""Integrity helpers shared by Phase A, the critic and Phase B: environment records, pool fingerprint v2, rollout
hashes and scripts/crn_check.py, per-group metrics, truncation counts and the context guard, the shared 64-prompt
probe (scripts/build_probe.py, train_opsd.load_probe_file), scripts/freeze_env.py and the constraints file. The
end-to-end Phase A tests are in test_train_opsd.py, the critic's environment check in test_critic.py."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pq = pytest.importorskip("pyarrow.parquet")

from conftest import StubChatTokenizer, load_script  # noqa: E402
from critic_handoff import data, prompts, rollout, runmeta, train_opsd  # noqa: E402
from critic_handoff.config import derive_seed, load_config, resolve_path  # noqa: E402

PHASE_A_PINS = {  # tests/test_config_pins.py's values (that file stays as it is)
    "van-s0": ([], "47e8ad15e91c2558", "b0f8d2a95d32691a"),
    "sqcap-s1": (["train.arm=sq", "train.seed=1", "train.sq_weight_cap_nats=1.40"], "4b27cf2e38665f37",
                 "f8e6ab43f6614be8"),
}
# keys added after the pins, with their defaults in configs/phaseA.yaml: none may move a pin
NEW_KEYS = {"train.teacher_thinking": False, "train.sampler_gap_stop": 0.05, "train.probe_file": "data/probe64.parquet",
            "probe64": None}


# ------------------------------------------------------------------------------------------ config hashes


@pytest.mark.parametrize("run", sorted(PHASE_A_PINS))
def test_the_new_keys_at_their_defaults_or_left_out_do_not_move_the_pins(run):
    overrides, chash, chash_v1 = PHASE_A_PINS[run]
    cfg = load_config("configs/phaseA.yaml", overrides)
    for dotted, default in NEW_KEYS.items():
        *parents, key = dotted.split(".")
        node = cfg
        for part in parents:
            node = node[part]
        if default is not None:
            assert node[key] == default, dotted  # shipped at its default
        del node[key]  # a config from before the key hashes the same
    assert (train_opsd.config_hash(cfg), train_opsd.config_hash_v1(cfg)) == (chash, chash_v1)
    changed = load_config("configs/phaseA.yaml", [*overrides, "train.sampler_gap_stop=null",
                                                  "train.sampler_gap_warn=0.1", "train.probe_file=null",
                                                  "probe64.n_prompts=16"])
    assert (train_opsd.config_hash(changed), train_opsd.config_hash_v1(changed)) == (chash, chash_v1)  # operational


@pytest.mark.parametrize("seed,chash,chash_v1", [(0, "b480a449c47f770c", "bd3ac2c1dc02acac"),
                                                 (1, "cc41e7b969f723af", "873f2aaf86d223fc")])
def test_the_teacher_thinking_config_hashes_are_pinned(seed, chash, chash_v1):
    cfg = load_config("configs/phaseA_tthink.yaml", [f"train.seed={seed}"])
    assert train_opsd.run_name(cfg) == f"van-tthink-s{seed}"
    assert (train_opsd.config_hash(cfg), train_opsd.config_hash_v1(cfg)) == (chash, chash_v1)


def test_the_phase_a_gap_thresholds():
    tc = load_config("configs/phaseA.yaml")["train"]
    # over the 381 Phase A steps the gap averaged ~0.010 and never exceeded 0.0154
    assert (tc["sampler_gap_warn"], tc["sampler_gap_stop"]) == (0.025, 0.05)
    for bad in (0, -0.1, "0.05", float("inf")):
        cfg = load_config("configs/phaseA.yaml")
        cfg["train"]["sampler_gap_stop"] = bad
        with pytest.raises(train_opsd.ConfigError, match="sampler_gap_stop"):
            train_opsd.validate_config(cfg)


# ------------------------------------------------------------------------------------------- environment


def env_record(**changes) -> dict:
    env = {"python": "3.12.4", "packages": {"torch": "2.14.0", "vllm": "0.33.0", "transformers": "5.20.2",
                                            "peft": "0.22.0", "eval-anything_commit": "abc", "math-verify": "0.9.0",
                                            "datasets": "5.0.1"},
           "platform": {"gpu_name": "NVIDIA A100-SXM4-40GB", "backend": "cuda", "driver": "580.1"}}
    for dotted, value in changes.items():
        section, _, key = dotted.partition("__")
        if key:
            env[section][key] = value
        else:
            env[section] = value
    return env


def test_env_differences_compare_what_can_change_numbers_only():
    first = env_record()
    assert runmeta.env_differences(first, env_record(python="3.12.9", packages__datasets="5.1.0",
                                                     platform__driver="590.2")) == []  # not compared
    assert runmeta.env_differences(first, env_record(packages__torch="2.15.0", platform__gpu_name="AMD MI300X",
                                                     python="3.11.2")) == [
        "python: 3.12 -> 3.11", "torch: 2.14.0 -> 2.15.0", "gpu_name: NVIDIA A100-SXM4-40GB -> AMD MI300X"]
    assert runmeta.env_differences(first, env_record(packages__vllm=None)) == ["vllm: 0.33.0 -> None"]


def test_check_session_env_compares_with_the_session_that_started_the_trajectory(caplog):
    e1, e2 = env_record(), env_record(packages__peft="0.23.0")
    history = [{"start_step": 0, "env": e2}, {"start_step": 0, "env": e1}, {"start_step": 40, "env": e2}]
    with pytest.raises(runmeta.EnvChangeError, match="peft: 0.22.0 -> 0.23.0"):  # against the last start at 0: e1
        runmeta.check_session_env(history, e2, allow=False, where="run")
    assert runmeta.check_session_env(history, e2, allow=True, where="run") == ["peft: 0.22.0 -> 0.23.0"]
    assert runmeta.check_session_env(history, e1, allow=False, where="run") == []
    legacy = [{"start_step": 0}, {"start_step": 30}]  # entries from before env records: nothing to compare yet
    assert runmeta.check_session_env(legacy, e2, allow=False, where="run") == []
    assert "no earlier session recorded its environment" in caplog.text
    assert runmeta.first_session_env([{"start_step": 0}, {"start_step": 30, "env": e1}]) == e1


def test_session_env_reads_the_platform_without_initializing_cuda_here(monkeypatch):
    from critic_handoff import platform as chplatform

    monkeypatch.setattr(chplatform, "platform_info_isolated", lambda: {"backend": "rocm", "gpu_name": "MI300X"})
    env = runmeta.session_env()
    assert env["platform"] == {"backend": "rocm", "gpu_name": "MI300X"}
    assert env["python"].count(".") == 2 and "torch" in env["packages"] and "eval-anything_commit" in env["packages"]


def test_the_cuda_constraints_pin_the_recorded_versions_and_freeze_env_writes_the_same_subset(tmp_path, monkeypatch):
    lines = [line for line in resolve_path("constraints/cuda-phaseA.txt").read_text(encoding="utf-8").splitlines()
             if line and not line.startswith("#")]
    pins = dict(line.split("==") for line in lines)
    assert tuple(pins) == runmeta.CONSTRAINED
    assert pins == {"torch": "2.14.0", "vllm": "0.33.0", "transformers": "5.20.2", "peft": "0.22.0",
                    "datasets": "5.0.1", "pyarrow": "23.0.1", "numpy": "2.4.6", "math-verify": "0.9.0",
                    "huggingface_hub": "1.33.0"}
    freeze_env = load_script("freeze_env")
    monkeypatch.setattr(freeze_env, "platform_info_isolated", lambda: {"backend": "rocm", "gpu_name": "MI300X"})
    versions = {name: f"1.{i}" for i, name in enumerate(runmeta.CONSTRAINED)}
    versions["vllm"] = None
    monkeypatch.setattr(runmeta, "package_versions", lambda names: dict(versions))
    out = tmp_path / "rocm.txt"
    assert freeze_env.main([str(out), "--note", "MI300X pilot"]) == 0
    text = out.read_text(encoding="utf-8")
    written = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert [line.split("==")[0] for line in written] == [n for n in runmeta.CONSTRAINED if n != "vllm"]
    assert "# vllm: not installed" in text and "# MI300X pilot" in text and "torch==1.0" in written


# ------------------------------------------------------------------------------------- pool fingerprint v2


def pool(n=4):
    return [{"id": f"gsm8k-train-{i}", "question": f"Q{i}?", "answer": str(i), "solution": f"S{i} \\boxed{{{i}}}",
             "source": "gsm8k", "level": None} for i in range(n)]


def test_v2_covers_the_solutions_and_v1_stays_as_it_was():
    a, b = pool(), pool()
    b[2] = {**b[2], "solution": b[2]["solution"] + " "}
    assert data.pool_fingerprint(a) == data.pool_fingerprint(b)  # v1 does not see the solution
    assert data.pool_fingerprint_v2(a) != data.pool_fingerprint_v2(b)
    c = pool()
    c[1] = {**c[1], "question": "Q1?\tS1", "solution": "\\boxed{1}"}  # fields cannot run into each other
    d = pool()
    d[1] = {**d[1], "question": "Q1?", "solution": "S1\t\\boxed{1}"}
    assert data.pool_fingerprint_v2(c) != data.pool_fingerprint_v2(d)
    # the v1 formula is untouched: the recorded Phase 0 train pool fingerprint is in the committed file
    committed = data.committed_pool_fingerprints()
    assert committed["pools"]["train_pool"]["fingerprint"] == "b464c8590082bac0"
    assert committed["pools"]["train_pool"]["n_prompts"] == 13054
    assert (committed["pools"]["filtered_pool"]["n_prompts"], committed["pools"]["phaseA_pool"]["n_prompts"]) == (
        5117, 5116)


def test_a_mismatched_pool_is_refused_and_only_comparable_pools_are_compared():
    revisions = {"openai/gsm8k": "r1"}
    now = {"train_pool": data.fingerprint_entry(pool(), data.ids_key(pool()))}
    committed = {"dataset_revisions": revisions, "pools": copy.deepcopy(now)}
    assert data.check_pool_fingerprints(now, committed, revisions=revisions) == ["train_pool"]
    altered = pool()
    altered[0] = {**altered[0], "solution": "other"}
    changed = {"train_pool": data.fingerprint_entry(altered, data.ids_key(altered))}
    assert changed["train_pool"]["key"] == now["train_pool"]["key"]  # the same prompts ...
    with pytest.raises(data.PoolFingerprintError, match="reference solutions"):  # ... with another solution
        data.check_pool_fingerprints(changed, committed, revisions=revisions)
    other = {"train_pool": data.fingerprint_entry(pool(3), data.ids_key(pool(3)))}  # another pool: not compared
    assert data.check_pool_fingerprints(other, committed, revisions=revisions) == []
    assert data.check_pool_fingerprints(changed, committed, revisions={"openai/gsm8k": "r2"}) == []  # other pins
    assert data.check_pool_fingerprints(changed, None, revisions=revisions) == []  # nothing committed


def test_load_pool_refuses_a_pool_that_differs_from_the_committed_file(tmp_path, monkeypatch, phase_a_cfg):
    examples = [{**ex, "p_hat": None} for ex in pool(6)]
    monkeypatch.setattr(data, "load_train_pool", lambda cfg: (copy.deepcopy(examples), {"fingerprint": "tp"}))
    pool_file = tmp_path / "pool.jsonl"
    pool_file.write_text("".join(json.dumps({"id": ex["id"], "source": "gsm8k", "level": None, "p_hat": 0.5}) + "\n"
                                 for ex in examples), encoding="utf-8")
    heldout = tmp_path / "heldout.json"
    heldout.write_text(json.dumps({"critic_heldout": []}), encoding="utf-8")
    cfg = copy.deepcopy(phase_a_cfg)
    cfg["train"].update(pool_file=str(pool_file), heldout_file=str(heldout), exclude_ids=["gsm8k-train-5"])
    _, stats = train_opsd.load_pool(cfg)
    assert stats["fingerprints_v2_checked"] == []  # data/pool_fingerprint_v2.json holds other pools
    assert stats["fingerprint_v2"] == data.pool_fingerprint_v2(examples[:5]) and stats["n_prompts"] == 5
    committed = {"dataset_revisions": train_opsd.dataset_revisions(cfg), "pools": stats["fingerprints_v2"]}
    monkeypatch.setattr(data, "committed_pool_fingerprints", lambda path=None: committed)
    _, again = train_opsd.load_pool(cfg)
    assert again["fingerprints_v2_checked"] == ["train_pool", "filtered_pool", "phaseA_pool"]
    examples[3]["solution"] = "a loader that now drops the last sentence"
    with pytest.raises(data.PoolFingerprintError, match="phaseA_pool"):
        train_opsd.load_pool(cfg)


# --------------------------------------------------------------------------------------- rollout identity


def rows_for(seed=0):
    rng = random.Random(seed)
    return [{"prompt_id": f"p{p}", "sample_idx": j, "completion_token_ids": [rng.randint(5, 99) for _ in range(5)]}
            for p in range(3) for j in range(2)]


def test_rollout_sha_is_order_free_and_sees_one_token():
    rows = rows_for()
    shuffled = rows[::-1]
    assert rollout.rollout_sha(rows) == rollout.rollout_sha(shuffled) and len(rollout.rollout_sha(rows)) == 16
    changed = copy.deepcopy(rows)
    changed[4]["completion_token_ids"][2] += 1
    assert rollout.rollout_sha(changed) != rollout.rollout_sha(rows)
    swapped = copy.deepcopy(rows)
    swapped[0]["sample_idx"], swapped[1]["sample_idx"] = 1, 0  # the same tokens under the other sample index
    assert rollout.rollout_sha(swapped) != rollout.rollout_sha(rows)
    assert rollout.prompt_ids_sha(["b", "a", "a"]) == rollout.prompt_ids_sha(["a", "b"])
    assert rollout.prompt_ids_sha(["a", "b"]) != rollout.prompt_ids_sha(["a"])


def write_run(run_dir: Path, steps, *, seed=0, with_hashes=True, change=None):
    """A run dir with rollouts/step_XXXX.parquet and metrics rows (with or without the hashes)."""
    rows_out = []
    for s in steps:
        rows = rows_for(seed + 100 * s)
        if change and change[0] == s:
            rows[0]["completion_token_ids"][0] += 1
        full = [{"arm": "van", "seed": seed, "step": s, "prompt_id": r["prompt_id"], "sample_idx": r["sample_idx"],
                 "source": "gsm8k", "level": None, "rollout_seed": 1, "student_prompt_ids": [1],
                 "completion_token_ids": r["completion_token_ids"], "completion_len": 5, "finish_reason": "stop",
                 "truncated": False, "reward": 0, "grade_status": "ok", "text": "", "temperature": 1.0,
                 "sampler_logprobs": [0.0] * 5, "student_logprob_sampled": [0.0] * 5,
                 "teacher_logprob_sampled": [0.0] * 5, "D": [0.0] * 5, "adapter_id": "a"} for r in rows]
        train_opsd._write_parquet(full, train_opsd.rollout_schema(), run_dir / "rollouts" / f"step_{s:04d}.parquet")
        row = {"step": s + 1, "rollout_step": s}
        if with_hashes:
            row.update(rollout_sha=rollout.rollout_sha(rows), prompt_ids_sha=rollout.prompt_ids_sha(
                r["prompt_id"] for r in rows))
        rows_out.append(row)
    data.append_jsonl(run_dir / "metrics.jsonl", rows_out)


def test_crn_check_finds_the_first_step_that_differs(tmp_path, capsys):
    crn = load_script("crn_check")
    write_run(tmp_path / "a", range(4))
    write_run(tmp_path / "b", range(3), with_hashes=False)  # an older run: recomputed from its parquets
    assert crn.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    out = capsys.readouterr().out
    assert "rollout steps compared: 3 (0..2)" in out and "rollouts: identical at every step" in out
    write_run(tmp_path / "c", range(4), change=(2, None))
    assert crn.main([str(tmp_path / "a"), str(tmp_path / "c")]) == 1
    out = capsys.readouterr().out
    assert "prompts: identical at every step" in out
    assert "rollouts: first differ at rollout step 2 (metrics row 3)" in out and "1 of 4 steps differ" in out
    hashes = crn.step_hashes(tmp_path / "b")
    assert {h["from"] for h in hashes.values()} == {"parquet"}
    assert hashes == {s: {**h, "from": "parquet"} for s, h in crn.step_hashes(tmp_path / "a").items() if s < 3}
    assert crn.main([str(tmp_path / "a"), str(tmp_path / "missing")]) == 2


# ------------------------------------------------------------------------- per-group, truncation, context


def test_by_group_on_a_toy_batch():
    def item(source, level, reward, p_hat, n, truncated=False, D=None):
        return {"source": source, "level": level, "reward": reward, "p_hat": p_hat, "truncated": truncated,
                "completion_token_ids": [7] * n, "D": D if D is not None else [0.5] * n}

    items = [item("gsm8k", None, 1, 0.25, 4, D=[1.0, 1.0, 1.0, 1.0]), item("gsm8k", None, 0, 0.75, 2, D=[0.0, 0.5]),
             item("math", 3, 1, 0.5, 10, truncated=True), item("math", 5, 0, None, 3), item("math", 2, 1, 0.5, 1)]
    out = train_opsd.group_metrics(items)
    assert list(out) == ["gsm8k", "math_L3", "math_L4", "math_L5"]
    g = out["gsm8k"]
    assert (g["n_rollouts"], g["reward_mean"], g["truncation_rate"], g["mean_completion_len"]) == (2, 0.5, 0.0, 3.0)
    assert g["reward_minus_p0"] == pytest.approx(((1 - 0.25) + (0 - 0.75)) / 2)  # 0.0: difficulty taken out
    assert g["token_mean_D"] == pytest.approx(4.5 / 6)
    assert out["math_L3"]["reward_minus_p0"] == pytest.approx(0.5) and out["math_L3"]["truncation_rate"] == 1.0
    assert out["math_L4"] == {"n_rollouts": 0, "reward_mean": None, "reward_minus_p0": None, "truncation_rate": None,
                              "mean_completion_len": None, "token_mean_D": None}
    assert out["math_L5"]["reward_minus_p0"] is None and out["math_L5"]["n_rollouts"] == 1  # no p_hat
    without_D = train_opsd.group_metrics([{**items[0], "D": None}])  # PPO steps at alpha = 1 have no D
    assert without_D["gsm8k"]["token_mean_D"] is None and without_D["gsm8k"]["reward_mean"] == 1.0


def test_truncation_counts_and_the_context_guard():
    items = [{"completion_token_ids": [1] * 8, "finish_reason": "length"},  # hit max_new_tokens = 8
             {"completion_token_ids": [1] * 5, "finish_reason": "length"},  # cut by the context
             {"completion_token_ids": [1] * 5, "finish_reason": "stop"},
             {"completion_token_ids": [], "finish_reason": "stop"}]
    assert train_opsd.truncation_counts(items, 8) == {"n_truncated_output": 1, "n_truncated_context": 1, "n_empty": 1}
    assert rollout.check_prompts_fit([[1] * 10, [1] * 12], ["a", "b"], 4, 16) == 12
    with pytest.raises(rollout.ContextLengthError, match=r"\('b', 13\)"):
        rollout.check_prompts_fit([[1] * 10, [1] * 13], ["a", "b"], 4, 16)


# ----------------------------------------------------------------------------------- the shared probe


def test_the_probe_prompts_are_a_seeded_choice_of_critic_heldout_prompts():
    build_probe = load_script("build_probe")
    heldout = json.loads(resolve_path("data/heldout.json").read_text(encoding="utf-8"))
    ids = train_opsd.heldout_ids(heldout["critic_heldout"])
    pc = load_config("configs/phaseA.yaml")["probe64"]
    chosen = build_probe.choose(ids, pc["n_prompts"], pc["seed"])
    assert len(chosen) == len(set(chosen)) == 64 and set(chosen) <= set(ids) and chosen == sorted(chosen)
    assert build_probe.choose(list(reversed(ids)), 64, pc["seed"]) == chosen  # the order of the ids plays no part
    assert chosen == sorted(random.Random(derive_seed(pc["seed"], "probe64")).sample(sorted(ids), 64))
    assert build_probe.choose(ids, 64, pc["seed"] + 1) != chosen
    trained = {r["id"] for r in train_opsd.read_rows(resolve_path("data/filtered_pool.jsonl"))}
    assert not set(chosen) & trained  # never trained on
    with pytest.raises(ValueError, match="critic_heldout"):
        build_probe.choose(ids[:10], 64, 0)


def make_probe(tmp_path, phase_a_cfg, n_heldout=6, n_prompts=3):
    """A probe file built by scripts/build_probe.py from a fake heldout file, train pool and Phase 0 shards."""
    build_probe = load_script("build_probe")
    ids = [f"gsm8k-train-{900 + i}" for i in range(n_heldout)]
    examples = [{"id": pid, "source": "gsm8k" if i % 2 else "math", "level": None if i % 2 else 4,
                 "question": f"Q{i}: what is {i}?", "solution": f"Reasoning {i}. \\boxed{{{i}}}", "answer": str(i)}
                for i, pid in enumerate(ids)]
    (tmp_path / "heldout.json").write_text(json.dumps({"critic_heldout": [{"id": i, "p_hat": 0.5} for i in ids]}),
                                           encoding="utf-8")
    (tmp_path / "pool.jsonl").write_text(json.dumps({"id": "gsm8k-train-1", "p_hat": 0.5}) + "\n", encoding="utf-8")
    phase0 = tmp_path / "phase0"
    rows = [{"prompt_id": pid, "sample_idx": j, "completion_token_ids": [40 + i + j, 41, 42 + j][: 2 + j % 2],
             "text": "t", "reward": j % 2, "finish_reason": "stop", "num_tokens": 3, "grade_status": "ok"}
            for i, pid in enumerate(ids) for j in range(2)]
    phase0_schema = load_script("phase0")._rollout_schema()
    half = len(rows) // 2
    for k, part in enumerate((rows[:half], rows[half:])):
        train_opsd._write_parquet(part, phase0_schema, phase0 / "filter_rollouts" / f"shard_{k:03d}.parquet")
    cfg = copy.deepcopy(phase_a_cfg)
    cfg["train"].update(heldout_file=str(tmp_path / "heldout.json"), pool_file=str(tmp_path / "pool.jsonl"),
                        probe_file=str(tmp_path / "probe.parquet"))
    cfg["probe64"].update(n_prompts=n_prompts, phase0_run_dir=str(phase0))
    rows_out, manifest = build_probe.build(cfg, tokenizer=StubChatTokenizer(), train_pool=examples, phase0_dir=phase0)
    full = build_probe.write(rows_out, manifest, tmp_path / "probe.parquet")
    return cfg, full, examples


def test_build_probe_writes_the_rows_and_a_manifest_that_load_probe_file_checks(tmp_path, phase_a_cfg):
    cfg, manifest, examples = make_probe(tmp_path, phase_a_cfg)
    rows, info = train_opsd.load_probe_file(cfg)
    assert [r["prompt_id"] for r in rows] == manifest["prompt_ids"] and len(rows) == 3
    assert pq.read_schema(tmp_path / "probe.parquet").names == train_opsd.probe_file_schema().names
    by_id = {ex["id"]: ex for ex in examples}
    decode = StubChatTokenizer().decode
    for r in rows:
        ex = by_id[r["prompt_id"]]
        assert r["sample_idx"] == 0 and r["completion_token_ids"] == [40 + int(ex["answer"]), 41]  # Phase 0's sample 0
        assert decode(r["student_prompt_ids"]).startswith("<|im_start|>system") and ex["question"] in decode(
            r["student_prompt_ids"])
        prompts.check_thinking_off(decode(r["teacher_prompt_ids"]))
        assert decode(r["teacher_prompt_ids"]) == decode(r["teacher_prompt_ids_thinking"]) + "<think>\n\n</think>\n\n"
        assert (r["source"], r["level"]) == (ex["source"], ex["level"])
    assert (info["n_prompts"], info["sha256"], info["model_revision"]) == (3, manifest["sha256"],
                                                                           cfg["model"]["revision"])
    assert manifest["prompt_fingerprint"] == prompts.prompt_fingerprint() and manifest["seed"] == 0
    thinking = train_opsd.probe_items(rows, teacher_thinking=True)
    assert [t["teacher_prompt_ids"] for t in thinking] == [r["teacher_prompt_ids_thinking"] for r in rows]

    manifest_path = train_opsd.probe_manifest_path(tmp_path / "probe.parquet")
    for field, value, match in (("model_revision", "0" * 40, "model revision"),
                                ("prompt_fingerprint", "ffff", "prompt fingerprint"), ("sha256", "00", "sha256")):
        tampered = {**manifest, field: value}
        manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(train_opsd.ProbeFileError, match=match):
            train_opsd.load_probe_file(cfg)
    manifest_path.unlink()
    with pytest.raises(train_opsd.ProbeFileError, match="missing"):
        train_opsd.load_probe_file(cfg)
    cfg["train"]["probe_file"] = None
    assert train_opsd.load_probe_file(cfg) == (None, None)


def test_build_probe_refuses_missing_samples_and_training_prompts(tmp_path, phase_a_cfg):
    build_probe = load_script("build_probe")
    cfg, manifest, examples = make_probe(tmp_path, phase_a_cfg, n_prompts=6)  # every held-out prompt
    (tmp_path / "pool.jsonl").write_text(json.dumps({"id": manifest["prompt_ids"][0], "p_hat": 0.5}) + "\n",
                                         encoding="utf-8")
    with pytest.raises(ValueError, match="in the training pool"):
        build_probe.build(cfg, tokenizer=StubChatTokenizer(), train_pool=examples, phase0_dir=tmp_path / "phase0")
    (tmp_path / "pool.jsonl").write_text("", encoding="utf-8")
    cfg["probe64"]["sample_idx"] = 5
    with pytest.raises(ValueError, match="no Phase 0 sample 5"):
        build_probe.build(cfg, tokenizer=StubChatTokenizer(), train_pool=examples, phase0_dir=tmp_path / "phase0")


def test_probe_report_computes_both_probes_for_saved_adapters(tmp_path, phase_a_cfg, monkeypatch):
    pytest.importorskip("peft")
    from conftest import make_tiny_qwen3
    from critic_handoff import checkpoint, scoring

    monkeypatch.setattr(scoring, "load_model", lambda cfg, device: make_tiny_qwen3(vocab_size=256,
                                                                                    max_position_embeddings=1024))
    cfg, _, examples = make_probe(tmp_path, phase_a_cfg)
    cfg["lora"].update(r=4, alpha=8)
    cfg["train"].update(micro_batch_tokens=700, chunk_size=4)
    run_dir = tmp_path / "phaseA" / "van-s0"
    probe_rows, _ = train_opsd.load_probe_file(cfg)
    own = [{k: r[k] for k in train_opsd.probe_schema().names} for r in probe_rows[:2]]  # the run's own probe set
    train_opsd._write_parquet(own, train_opsd.probe_schema(), run_dir / "probe_set.parquet")
    model = train_opsd.build_policy(cfg, "cpu")
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    checkpoint.save_adapter(model, run_dir / "adapters" / "step_0002")
    data.append_jsonl(run_dir / "metrics.jsonl", [{"step": 1, "rollout_step": 0, "probe_D": 0.5},
                                                  {"step": 3, "rollout_step": 2, "probe_D": 0.4}])
    runmeta.write_stage_meta(run_dir, {"stage": "phaseA", "config": cfg})

    probe_report = load_script("probe_report")
    assert probe_report.main(["--run", "van-s0", "--trunk_root", str(tmp_path / "phaseA"), "--steps", "2", "0",
                              "--probe_file", cfg["train"]["probe_file"]]) == 0
    out = json.loads((run_dir / "probe_report.json").read_text(encoding="utf-8"))
    assert [(r["step"], r["metrics_step"], r["probe_D_recorded"]) for r in out["rows"]] == [(0, 1, 0.5), (2, 3, 0.4)]
    kl = {"micro_batch_tokens": 700, "chunk_size": 4}
    fresh = train_opsd.build_policy(cfg, "cpu")  # step 0: the base model (B = 0)
    shared = train_opsd.probe_items(probe_rows, False)
    assert out["rows"][0]["probe64_D"] == pytest.approx(train_opsd.mean_kl(fresh, shared, "probe_D", **kl), rel=1e-6)
    assert out["rows"][0]["probe_D"] == pytest.approx(train_opsd.mean_kl(fresh, own, "probe_D", **kl), rel=1e-6)
    assert out["rows"][1]["probe64_D"] == pytest.approx(train_opsd.mean_kl(model, shared, "probe_D", **kl), rel=1e-6)
    assert out["rows"][1]["adapter"] == "adapters/step_0002" and out["rows"][0]["adapter"] is None
    assert out["rows"][0]["probe64_D"] != pytest.approx(out["rows"][1]["probe64_D"])
    assert probe_report.needed_files(run_dir, [0, 2, 4]) == ["adapters/step_0004/**"]
