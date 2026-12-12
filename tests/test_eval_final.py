"""scripts/eval_final.py on CPU: Phase B runs and trunk adapters on disk, a recording eval_checkpoint, no GPU."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from conftest import ROOT, FakeGradingPool, load_script  # noqa: E402
from critic_handoff import data, evaluation, grading, rollout, runmeta, train_opsd, train_ppo  # noqa: E402
from critic_handoff.config import load_config  # noqa: E402

eval_final = load_script("eval_final")
K = 50


def write_adapter(path: Path, value: float) -> str:
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    save_file({"base_model.model.layers.0.q_proj.lora_A.weight": torch.full((2, 2), float(value))},
              str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text("{}", encoding="utf-8")
    return rollout.adapter_sha256(path)


def write_run(out_root: Path, name: str, *, branch: str, ramp: int, n_b: int, fork_sha: str,
              status: str = "done", stop: tuple[str, int] | None = None) -> Path:
    """A Phase B run as eval_final reads it: run_meta (status, K, N_B, the fork adapter's sha256), metrics rows with
    the sha256 of each adapter saved, and the adapters at K+20 and K+N_B that it reached. ``stop`` (reason, state_step):
    a stopped run, its stop recorded as train_ppo records it (a non-finite one with its saved policy)."""
    run = out_root / name
    run.mkdir(parents=True, exist_ok=True)
    rows = [{"step": K + 1, "adapter_sha256": None}]
    for step in sorted({K + 20, K + n_b}):
        if stop is None or step <= stop[1]:
            rows.append({"step": step, "adapter_sha256": write_adapter(run / "adapters" / f"step_{step:04d}",
                                                                       step + len(name))})
    data.append_jsonl(run / "metrics.jsonl", rows)
    meta = {"stage": "phaseB", "status": status, "phaseB": {
        "branch": branch, "ramp_steps": ramp, "fork_step": K, "steps": n_b, "pilot": False,
        "fork_adapter_sha256": fork_sha}}
    if stop is not None:
        reason, state_step = stop
        meta.update(status="stopped", early_stop={"reason": reason, "step": state_step + 1, "state_step": state_step,
                                                  "update_applied": False})
        if reason in train_ppo.NON_FINITE_REASONS:
            path = f"adapters/step_{state_step:04d}"
            sha = (rollout.adapter_sha256(run / path) if (run / path / "adapter_model.safetensors").is_file()
                   else write_adapter(run / path, 1000.0 + state_step))
            meta["early_stop"]["policy"] = {"path": path, "step": state_step, "sha256": sha}
    runmeta.write_stage_meta(run, meta)
    return run


@pytest.fixture
def world(tmp_path, monkeypatch, git_checkout):
    runs = tmp_path / "runs"
    cfg = load_config("configs/phaseB.yaml")
    cfg["phaseB"].update(out_root=str(runs / "phaseB"), trunk_root=str(runs / "phaseA"))
    cfg["phaseB"]["final_eval"]["out_root"] = str(runs / "phaseB_final")
    fork_sha = write_adapter(runs / "phaseA" / "van-s0" / "fork_step0050" / "adapter", 0.5)
    out = runs / "phaseB"
    write_run(out, "b1-van-s0", branch="b1", ramp=10, n_b=50, fork_sha=fork_sha)
    write_run(out, "b2-ramp10-van-s0", branch="b2", ramp=10, n_b=40, fork_sha=fork_sha)  # the budget gate: N_B 40
    write_run(out, "b4-switch-van-s0", branch="b4", ramp=1, n_b=50, fork_sha=fork_sha)
    write_run(out, "b3-ramp10-van-s0", branch="b3", ramp=10, n_b=50, fork_sha=fork_sha, status="running")
    calls = []

    def eval_checkpoint(cfg, adapter_path=None, *, llm=None, eval_configs=None, output_dir=None, limit=None,
                        grader=None):
        names, k = [c["name"] for c in eval_configs], cfg["eval"]["samples_per_prompt"]
        calls.append({"adapter": Path(adapter_path) if adapter_path is not None else None, "samples": k,
                      "sets": names, "output_dir": Path(output_dir), "limit": limit, "llm": llm, "grader": grader})
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        results = Path(output_dir) / "quick_eval_1.json"
        results.write_text(json.dumps({"examples": {n: [] for n in names}}), encoding="utf-8")
        return {"results_path": str(results), "wall_seconds": 2.0, "dataset_revisions": {}, "grading": {},
                "summary": {n: {"metric": f"mean@{k}", "score": 0.5} for n in names}}

    monkeypatch.setattr(evaluation, "eval_checkpoint", eval_checkpoint)
    monkeypatch.setattr(evaluation, "load_eval_configs",
                        lambda cfg, with_code=False: [{"name": "math500"}, {"name": "gsm8k"}])
    monkeypatch.setattr(rollout, "make_llm", lambda cfg, enable_lora=False: SimpleNamespace(enable_lora=enable_lora))
    monkeypatch.setattr(grading, "GradingPool", FakeGradingPool)
    return SimpleNamespace(cfg=cfg, runs=runs, out=out, calls=calls, fork_sha=fork_sha, final=runs / "phaseB_final")


EXPECTED = ["base", "pi_K/van-s0", "b1-van-s0/step_0070", "b1-van-s0/step_0100", "b2-ramp10-van-s0/step_0070",
            "b2-ramp10-van-s0/step_0090", "b4-switch-van-s0/step_0070", "b4-switch-van-s0/step_0100"]


def test_the_targets_are_the_base_pi_k_and_each_done_runs_adapters_at_k_plus_20_and_its_last_step(world, capsys):
    plan = eval_final.run(world.cfg, seeds=[0], dry_run=True)
    assert [t["target"] for t in plan["targets"]] == EXPECTED and world.calls == []
    targets = {t["target"]: t for t in plan["targets"]}
    b2 = targets["b2-ramp10-van-s0/step_0090"]  # N_B from the run's run_meta: 40, not phaseB.steps
    assert (b2["points"], b2["n_b"], b2["variant"], b2["branch"], b2["seed"]) == ({"K+N_B": 90}, 40, "ramp10", "b2", 0)
    assert targets["b4-switch-van-s0/step_0070"]["points"] == {"K+20": 70}
    assert not any(t["carried_forward"] for t in targets.values())
    assert targets["b1-van-s0/step_0100"]["variant"] is None
    assert Path(targets["pi_K/van-s0"]["adapter"]).as_posix().endswith("van-s0/fork_step0050/adapter")
    assert targets["pi_K/van-s0"]["expected_sha256"] == world.fork_sha and targets["base"]["adapter"] is None
    assert targets["pi_K/van-s0"]["points"] == {"K": 50}
    assert sorted(plan["left_out"]) == ["b2-switch-van-s0: not found", "b3-ramp10-van-s0: not done (status 'running')",
                                        "b3-switch-van-s0: not found", "b4-ramp10-van-s0: not found"]
    assert "b2-ramp10-van-s0/step_0090" in capsys.readouterr().out


def test_each_target_is_evaluated_once_at_mean_16_on_math500_only_then_skipped(world):
    eval_final.run(world.cfg, seeds=[0])
    assert [c["output_dir"] for c in world.calls] == [world.final / t for t in EXPECTED]
    assert {(c["samples"], tuple(c["sets"]), c["limit"]) for c in world.calls} == {(16, ("math500",), None)}
    assert world.calls[0]["adapter"] is None  # the base model
    assert world.calls[1]["adapter"] == world.runs / "phaseA" / "van-s0" / "fork_step0050" / "adapter"
    assert world.calls[5]["adapter"] == world.out / "b2-ramp10-van-s0" / "adapters" / "step_0090"
    assert len({id(c["llm"]) for c in world.calls}) == 1 and world.calls[0]["llm"].enable_lora  # one engine
    rows = train_opsd.read_rows(world.final / "evals_final.jsonl")
    assert [r["target"] for r in rows] == EXPECTED
    for row in rows:
        assert row["settings"]["samples_per_prompt"] == 16 and row["settings"]["sets"] == ["math500"]
        assert row["results_file"] == f"{row['target']}/quick_eval_1.json"
        assert (world.final / row["results_file"]).is_file() and row["summary"]["math500"]["metric"] == "mean@16"
        adapter = world.runs.parent / row["adapter"] if row["adapter"] else None
        assert row["adapter_sha256"] == (rollout.adapter_sha256(adapter) if adapter else None)
    assert runmeta.read_run_meta(world.final)["stages"]["phaseB_final"]["status"] == "done"
    eval_final.run(world.cfg, seeds=[0])  # everything done: skipped
    assert len(world.calls) == len(EXPECTED) and len(train_opsd.read_rows(world.final / "evals_final.jsonl")) == 8
    write_run(world.out, "b4-ramp10-van-s0", branch="b4", ramp=10, n_b=50, fork_sha=world.fork_sha)
    eval_final.run(world.cfg, seeds=[0])  # a run done since: only its two targets
    assert [c["output_dir"].relative_to(world.final).as_posix() for c in world.calls[8:]] == [
        "b4-ramp10-van-s0/step_0070", "b4-ramp10-van-s0/step_0100"]


def test_an_adapter_that_is_not_the_one_its_run_recorded_is_refused_before_any_eval(world, tmp_path):
    write_adapter(world.out / "b2-ramp10-van-s0" / "adapters" / "step_0090", 123.0)  # other weights
    with pytest.raises(eval_final.FinalEvalError, match="b2-ramp10-van-s0/step_0090: .* recorded"):
        eval_final.run(world.cfg, seeds=[0])
    assert world.calls == [] and not (world.final / "evals_final.jsonl").exists()
    config = tmp_path / "phaseB_test.yaml"  # the command line: exit 2
    config.write_text(f"base: {(ROOT / 'configs' / 'phaseB.yaml').as_posix()}\nphaseB:\n  out_root: "
                      f"{world.out.as_posix()}\n  trunk_root: {(world.runs / 'phaseA').as_posix()}\n  final_eval:\n"
                      f"    out_root: {world.final.as_posix()}\n", encoding="utf-8")
    assert eval_final.main(["--config", str(config), "--seeds", "0", "--allow_dirty"]) == 2
    write_run(world.out, "b2-ramp10-van-s0", branch="b2", ramp=10, n_b=40, fork_sha=world.fork_sha)
    rows = train_opsd.read_rows(world.out / "b2-ramp10-van-s0" / "metrics.jsonl")
    train_opsd._rewrite_rows(world.out / "b2-ramp10-van-s0" / "metrics.jsonl",
                             [{**r, "adapter_sha256": None} for r in rows])  # nothing records the sha256
    with pytest.raises(eval_final.FinalEvalError, match="nothing records the sha256"):
        eval_final.run(world.cfg, seeds=[0])
    assert world.calls == []


def test_pi_k_is_checked_against_the_phase_b_runs_else_the_trunk(world):
    meta = runmeta.read_run_meta(world.out / "b1-van-s0")["stages"]["phaseB"]
    meta["phaseB"]["fork_adapter_sha256"] = "0" * 64  # the seed's runs disagree on the fork
    runmeta.write_stage_meta(world.out / "b1-van-s0", meta)
    with pytest.raises(eval_final.FinalEvalError, match="2 different fork adapters"):
        eval_final.run(world.cfg, seeds=[0], dry_run=True)
    # seed 1: no Phase B run yet, so the trunk's own record (its adapter_id at rollout step K)
    sha = write_adapter(world.runs / "phaseA" / "van-s1" / "fork_step0050" / "adapter", 1.5)
    targets = {t["target"]: t for t in eval_final.run(world.cfg, seeds=[1], dry_run=True)["targets"]}
    assert targets["pi_K/van-s1"]["expected_sha256"] is None
    data.append_jsonl(world.runs / "phaseA" / "van-s1" / "metrics.jsonl", [{"rollout_step": K, "adapter_id": sha}])
    targets = {t["target"]: t for t in eval_final.run(world.cfg, seeds=[1], dry_run=True)["targets"]}
    assert targets["pi_K/van-s1"]["expected_sha256"] == sha and "adapter_id" in targets["pi_K/van-s1"]["recorded_in"]
    eval_final.run(world.cfg, seeds=[1])
    assert [c["output_dir"].relative_to(world.final).as_posix() for c in world.calls] == ["base", "pi_K/van-s1"]


def test_standard_evaluates_the_base_model_with_the_production_eval(world):
    eval_final.run(world.cfg, seeds=[0, 1], standard=True)
    assert len(world.calls) == 1
    call = world.calls[0]
    assert (call["adapter"], call["samples"], call["sets"]) == (None, 4, ["math500", "gsm8k"])
    (row,) = train_opsd.read_rows(world.final / "evals_final.jsonl")
    assert row["target"] == "base@standard" and row["settings"]["standard"] is True
    assert row["settings"]["samples_per_prompt"] == 4 and row["settings"]["sets"] is None
    eval_final.run(world.cfg, seeds=[0], standard=False, dry_run=True)  # base@standard does not stand for base
    eval_final.run(world.cfg, seeds=[0])
    assert world.calls[1]["output_dir"] == world.final / "base" and world.calls[1]["samples"] == 16


def test_an_unstable_run_is_evaluated_with_its_stopped_policy_carried_forward(world, capsys):
    """b3 stopped for a non-finite value at policy step 65 (before K+20): its stopped policy stands for both points.
    b4 stopped for one at step 80: K+20 is its own adapter, K+N_B the stopped policy. b2-switch stopped for the sampler
    gap: fixed and resumed, so it is noted and not evaluated."""
    write_run(world.out, "b3-ramp10-van-s0", branch="b3", ramp=10, n_b=50, fork_sha=world.fork_sha,
              stop=("non_finite_values", 65))
    write_run(world.out, "b4-ramp10-van-s0", branch="b4", ramp=10, n_b=50, fork_sha=world.fork_sha,
              stop=("non_finite", 80))
    write_run(world.out, "b2-switch-van-s0", branch="b2", ramp=1, n_b=50, fork_sha=world.fork_sha,
              stop=("sampler_gap", 57))
    plan = eval_final.run(world.cfg, seeds=[0], dry_run=True)
    targets = {t["target"]: t for t in plan["targets"]}
    b3 = targets["b3-ramp10-van-s0/step_0065"]
    assert (b3["points"], b3["carried_forward"], b3["stopped_at"], b3["stop_reason"]) == (
        {"K+20": 70, "K+N_B": 100}, True, 65, "non_finite_values")
    assert b3["adapter"].endswith("step_0065") and "early_stop.policy.sha256" in b3["recorded_in"]
    b4_70, b4_80 = targets["b4-ramp10-van-s0/step_0070"], targets["b4-ramp10-van-s0/step_0080"]
    assert (b4_70["points"], b4_70["carried_forward"]) == ({"K+20": 70}, False)  # it reached K+20
    assert (b4_80["points"], b4_80["carried_forward"], b4_80["stopped_at"]) == ({"K+N_B": 100}, True, 80)
    assert not any(t.startswith("b2-switch") for t in targets)
    assert "b2-switch-van-s0: stopped for sampler_gap at policy step 58: fix and resume" in plan["left_out"]
    out = capsys.readouterr().out  # --dry_run lists both
    assert "b3-ramp10-van-s0/step_0065" in out and "carried forward: stopped at policy step 65" in out
    assert "left out\tb2-switch-van-s0: stopped for sampler_gap" in out
    eval_final.run(world.cfg, seeds=[0])
    rows = {r["target"]: r for r in train_opsd.read_rows(world.final / "evals_final.jsonl")}
    row = rows["b3-ramp10-van-s0/step_0065"]
    assert (row["carried_forward"], row["stopped_at"], row["stop_reason"], row["points"]) == (
        True, 65, "non_finite_values", {"K+20": 70, "K+N_B": 100})
    assert row["adapter_sha256"] == rollout.adapter_sha256(world.out / "b3-ramp10-van-s0" / "adapters" / "step_0065")
    assert rows["b4-ramp10-van-s0/step_0070"]["carried_forward"] is False


def test_a_stopped_policy_that_is_not_the_one_its_stop_recorded_is_refused(world):
    run = write_run(world.out, "b3-ramp10-van-s0", branch="b3", ramp=10, n_b=50, fork_sha=world.fork_sha,
                    stop=("non_finite_values", 65))
    write_adapter(run / "adapters" / "step_0065", -7.0)  # other weights than the stop saved
    with pytest.raises(eval_final.FinalEvalError, match="b3-ramp10-van-s0/step_0065: .*early_stop.policy.sha256"):
        eval_final.run(world.cfg, seeds=[0])
    assert world.calls == []
