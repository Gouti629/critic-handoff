"""scripts/phaseB_report.py on synthetic evals with known answers: per-problem scores written as eval_final and the
runs write them, the critics' held-out files, run_meta and metrics rows, and every number checked against a hand
computation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from conftest import load_script  # noqa: E402
from critic_handoff import data, runmeta, stats, train_opsd, train_ppo  # noqa: E402
from critic_handoff.config import load_config  # noqa: E402

report_script = load_script("phaseB_report")
K, N_B, P, R = 50, 50, 12, 400  # fork step, run length, problems, bootstrap replicates (one chunk: see draws())
PROBLEMS = [f"math500_{i:02d}_abc" for i in range(P)]  # in sorted order: the report aligns problems by id
LABELS = ("b1", "b2", "b3", "b4", "b2switch", "b4switch")
PI_K, BASE = "pi_K", "base"
POINTS = {"K+20": K + 20, "K+N_B": K + N_B}


def write_quick_eval(folder: Path, counts, k: int) -> Path:
    """A quick_eval_*.json whose MATH-500 problem i has counts[i] of its k samples graded correct."""
    folder.mkdir(parents=True, exist_ok=True)
    examples = [{"example_id": pid, "samples": [{"score": 1.0 if j < c else 0.0} for j in range(k)]}
                for pid, c in zip(PROBLEMS, counts)]
    path = folder / "quick_eval_1.json"
    path.write_text(json.dumps({"examples": {"math500": examples}}), encoding="utf-8")
    return path


class Synthetic:
    """A finished Phase B as the report reads it: evals_final.jsonl (mean@16) with its per-problem files, each run's
    run_meta and its own mean@4 evals, b1's own eval of pi_K at K, and the base model's production eval."""

    def __init__(self, tmp_path: Path):
        self.cfg = load_config("configs/phaseB.yaml")
        self.cfg["phaseB"].update(out_root=str(tmp_path / "phaseB"), pilot_root=str(tmp_path / "phaseB_pilot"))
        self.cfg["phaseB"]["final_eval"]["out_root"] = str(tmp_path / "phaseB_final")
        self.final, self.out = tmp_path / "phaseB_final", tmp_path / "phaseB"
        self.s16, self.s4 = {}, {}  # (label, seed, point) -> per-problem score

    def name(self, label: str, seed: int) -> str:
        return report_script.run_name(self.cfg, label, seed)

    def final_row(self, target: str, counts, k: int = 16, **fields) -> None:
        path = write_quick_eval(self.final / target, counts, k)
        data.append_jsonl(self.final / "evals_final.jsonl", [{
            "target": target, "settings": {"samples_per_prompt": k, "sets": ["math500"] if k == 16 else None},
            "results_file": path.relative_to(self.final).as_posix(), **fields}])

    def own_eval(self, label: str, seed: int, step: int, counts) -> None:
        run_dir = self.out / self.name(label, seed)
        path = write_quick_eval(run_dir / "eval" / f"step_{step:04d}", counts, 4)
        data.append_jsonl(run_dir / "evals.jsonl", [{"step": step, "results_file": path.relative_to(run_dir).as_posix(),
                                                     "evals": {"math500": {"metric": "mean@4"}}}])

    def run_meta(self, label: str, seed: int, status: str = "done", stop: Mapping | None = None) -> None:
        meta = {"stage": "phaseB", "status": status, "phaseB": {"fork_step": K, "steps": N_B, "pilot": False,
                                                                "seed": seed, "trunk": f"van-s{seed}"}}
        if stop is not None:
            meta["early_stop"] = dict(stop)
        runmeta.write_stage_meta(self.out / self.name(label, seed), meta)

    def build(self, counts16, counts4, seeds=(0, 1)) -> Synthetic:
        """counts16 / counts4: (label, seed, point) -> per-problem correct counts (of 16 / of 4), or None to leave the
        target out. Label base: seed and point None; pi_K: point None."""
        base = counts16(BASE, None, None)
        if base is not None:
            self.final_row("base", base)
            self.s16[(BASE, None, None)] = base / 16
        standard = counts4(BASE, None, None)
        if standard is not None:
            self.final_row("base@standard", standard, k=4)
            self.s4[(BASE, None, None)] = standard / 4
        for seed in seeds:
            pi16, pi4 = counts16(PI_K, seed, None), counts4(PI_K, seed, None)
            if pi16 is not None:
                self.final_row(f"pi_K/van-s{seed}", pi16, kind="pi_K", seed=seed, step=K, points={"K": K})
                self.s16[(PI_K, seed, None)] = pi16 / 16
            if pi4 is not None:  # b1's own eval of pi_K at step K
                self.own_eval("b1", seed, K, pi4)
                self.s4[(PI_K, seed, None)] = pi4 / 4
            for label in LABELS:
                name = self.name(label, seed)
                self.run_meta(label, seed)
                for point, step in POINTS.items():
                    c16, c4 = counts16(label, seed, point), counts4(label, seed, point)
                    if c16 is not None:
                        self.final_row(f"{name}/step_{step:04d}", c16, kind="run", run=name, seed=seed, step=step,
                                       points={point: step}, fork_step=K, n_b=N_B, carried_forward=False)
                        self.s16[(label, seed, point)] = c16 / 16
                    if c4 is not None:
                        self.own_eval(label, seed, step, c4)
                        self.s4[(label, seed, point)] = c4 / 4
        return self

    def report(self, seeds=(0, 1)) -> dict:
        return report_script.build_report(self.cfg, list(seeds), replicates=R, seed=0)


def random_world(tmp_path: Path) -> Synthetic:
    rng16, rng4 = np.random.default_rng(7), np.random.default_rng(8)
    cache16, cache4 = {}, {}

    def c16(label, seed, point):
        return cache16.setdefault((label, seed, point), rng16.integers(0, 17, P))

    def c4(label, seed, point):
        return cache4.setdefault((label, seed, point), rng4.integers(0, 5, P))

    return Synthetic(tmp_path).build(c16, c4)


@pytest.fixture
def world(tmp_path):
    return random_world(tmp_path)


TERMS = {name: terms for name, (_, terms) in report_script.CONTRASTS.items()}


def score(scores, label, seed, point):
    if label == BASE:
        return scores[(BASE, None, None)]
    return scores[(PI_K, seed, None)] if label == PI_K else scores[(label, seed, point)]


def difference(scores, name, seed, point):
    """A contrast's per-problem difference, by hand, from the generated scores."""
    return sum(weight * score(scores, label, seed, point) for weight, label in TERMS[name])


def ci_of_mean(d):
    ci = stats.bootstrap_ci(stats.mean_rows, (d,), R, 0)
    return [ci["low"], ci["high"]]


# ------------------------------------------------------------------------------------- numbers by hand


def test_accuracies_and_every_contrast_match_a_hand_computation(world):
    report = world.report()
    assert report["points"] == ["K+20", "K+N_B"]
    assert report["base"] == {"metric": "mean@16", "accuracy": pytest.approx(world.s16[(BASE, None, None)].mean()),
                              "n_problems": P}
    pi_k = report["accuracy"][PI_K]  # the same at every point
    assert pi_k["metric"] == "mean@16" and pi_k["per_seed"] == pytest.approx(
        {str(s): world.s16[(PI_K, s, None)].mean() for s in (0, 1)})
    for label in LABELS:
        for point in POINTS:
            a = report["accuracy"][label][point]
            per_seed = [world.s16[(label, s, point)] for s in (0, 1)]
            assert a["metric"] == "mean@16" and a["seeds"] == [0, 1]
            assert a["per_seed"] == pytest.approx({"0": per_seed[0].mean(), "1": per_seed[1].mean()})
            assert a["pooled"] == pytest.approx(np.mean(per_seed, axis=0).mean())
    assert {"b2 - pi_K", "b1 - pi_K", "pi_K - base", "b3 - pi_K", "b4 - pi_K", "b2switch - pi_K",
            "b4switch - pi_K"} <= set(report["contrasts"])  # the pi_K contrasts
    for name in TERMS:
        for point in POINTS:
            c = report["contrasts"][name][point]
            assert c["metric"] == "mean@16" and c["carried_forward"] == []
            d = {s: difference(world.s16, name, s, point) for s in (0, 1)}
            for s in (0, 1):
                e = c["per_seed"][str(s)]
                assert e["estimate"] == pytest.approx(d[s].mean()) and e["n_problems"] == P
                assert e["ci"] == pytest.approx(ci_of_mean(d[s]))
            pooled = (d[0] + d[1]) / 2  # per problem, the mean over seeds
            assert c["pooled"]["estimate"] == pytest.approx(pooled.mean()) and c["pooled"]["seeds"] == [0, 1]
            assert c["pooled"]["ci"] == pytest.approx(ci_of_mean(pooled))
            estimates = [d[0].mean(), d[1].mean()]
            assert c["seed_sd"] == pytest.approx(np.std(estimates, ddof=1))
            assert c["signs_agree"] is (all(e > 0 for e in estimates) or all(e < 0 for e in estimates))
    groups = {name: c["group"] for name, c in report["contrasts"].items()}
    assert (groups["b2 - pi_K"], groups["b2 - b4"], groups["b2 - b3"], groups["b1 - pi_K"], groups["b2 - base"],
            groups["b4switch - b4ramp"]) == ("Q", "H1", "H2", "H3", "report-only", "report-only")
    md = report_script.markdown(report)
    assert md.index("## Claims") < md.index("## Accuracy") < md.index("## Paired contrasts")  # the claims first
    for text in ("| Q | b2 - pi_K > 0 at K+N_B", "| pi_K | every | mean@16 |", "## H2", "## Stops", "## CRN at K"):
        assert text in md, text


def test_seed_sd_and_signs_agree_are_null_with_one_seed(world):
    c = world.report(seeds=[0])["contrasts"]["b2 - b4"]["K+20"]
    assert (c["seed_sd"], c["signs_agree"], c["pooled"]["seeds"]) == (None, None, [0])


def test_a_seed_with_a_target_at_mean_4_only_is_left_out_while_another_has_mean_16(world):
    """v1.5.1: mean@16 over the seeds that have every target at mean@16; a seed with one only at mean@4 is left out and
    noted, never pulling the whole comparison down to mean@4."""
    rows = train_opsd.read_rows(world.final / "evals_final.jsonl")
    gone = f"{world.name('b4switch', 1)}/step_{K + N_B:04d}"
    train_opsd._rewrite_rows(world.final / "evals_final.jsonl", [r for r in rows if r["target"] != gone])
    report = world.report()
    switch = report["contrasts"]["b4switch - b4ramp"]
    assert switch["K+20"]["metric"] == "mean@16" and "note" not in switch["K+20"]  # untouched
    c = switch["K+N_B"]  # seed 1 has b4switch at K+N_B at mean@4 only: left out, seed 0 at mean@16
    assert (c["metric"], c["pooled"]["seeds"], c["note"]) == ("mean@16", [0], "seed 1: mean@4 only, left out")
    assert list(c["per_seed"]) == ["0"]
    d = difference(world.s16, "b4switch - b4ramp", 0, "K+N_B")
    assert c["pooled"]["estimate"] == pytest.approx(d.mean()) and c["pooled"]["ci"] == pytest.approx(ci_of_mean(d))
    acc = report["accuracy"]["b4switch"]["K+N_B"]
    assert (acc["metric"], acc["seeds"], acc["note"]) == ("mean@16", [0], "seed 1: mean@4 only, left out")
    assert "- b4switch - b4ramp at K+N_B: seed 1: mean@4 only, left out" in report_script.markdown(report)
    # no seed has pi_K or the base at mean@16: mean@4 over all (pi_K: b1's own eval at K; the base: base@standard)
    keep = [r for r in rows if r["target"] not in ("base", "pi_K/van-s0", "pi_K/van-s1")]
    train_opsd._rewrite_rows(world.final / "evals_final.jsonl", keep)
    report = world.report()
    assert report["base"]["metric"] == "mean@4" and report["accuracy"][PI_K]["metric"] == "mean@4"
    for name in ("b2 - base", "b2 - pi_K"):
        c = report["contrasts"][name]["K+20"]
        assert c["metric"] == "mean@4" and c["pooled"]["seeds"] == [0, 1] and "note" not in c
        assert c["per_seed"]["0"]["estimate"] == pytest.approx(difference(world.s4, name, 0, "K+20").mean())


def three_seeds(tmp_path: Path, *, seed2_at_16: bool = False, any_at_16: bool = True) -> Synthetic:
    """Seeds 0, 1 and 2, every target at mean@4; at mean@16 seeds 0 and 1 (and 2 with seed2_at_16), or none of them
    (any_at_16 false; the base model keeps its mean@16 eval)."""
    rng16, rng4 = np.random.default_rng(17), np.random.default_rng(18)
    cache16, cache4 = {}, {}

    def c16(label, seed, point):
        if label != BASE and (not any_at_16 or (seed == 2 and not seed2_at_16)):
            return None
        return cache16.setdefault((label, seed, point), rng16.integers(0, 17, P))

    def c4(label, seed, point):
        return cache4.setdefault((label, seed, point), rng4.integers(0, 5, P))

    return Synthetic(tmp_path).build(c16, c4, seeds=(0, 1, 2))


def test_seed_2_enters_only_with_its_mean_16_final_evals(tmp_path):
    """Seeds 0 and 1 at mean@16, seed 2 at mean@4 only: every comparison, accuracy and claim is mean@16 over seeds 0 and
    1, seed 2 noted. Once seed 2 has its final evals, all three are pooled."""
    world = three_seeds(tmp_path / "without")
    report = world.report(seeds=[0, 1, 2])
    for name in TERMS:
        for point in POINTS:
            c = report["contrasts"][name][point]
            assert (c["metric"], c["pooled"]["seeds"], list(c["per_seed"])) == ("mean@16", [0, 1], ["0", "1"]), name
            assert c["note"] == "seed 2: mean@4 only, left out"
            d = np.mean([difference(world.s16, name, s, point) for s in (0, 1)], axis=0)
            assert c["pooled"]["estimate"] == pytest.approx(d.mean())
            assert c["pooled"]["ci"] == pytest.approx(ci_of_mean(d))
    for label in ("b2", "b1"):
        acc = report["accuracy"][label]["K+N_B"]
        assert (acc["metric"], acc["seeds"], acc["note"]) == ("mean@16", [0, 1], "seed 2: mean@4 only, left out")
        assert acc["pooled"] == pytest.approx(np.mean([world.s16[(label, s, "K+N_B")] for s in (0, 1)]))
    assert report["accuracy"][PI_K]["seeds"] == [0, 1]
    q = report["claims"]["Q"]["parts"][0]  # the claims read the same seeds
    assert (q["metric"], q["seeds"], list(q["per_seed"]), q["note"]) == (
        "mean@16", [0, 1], ["0", "1"], "seed 2: mean@4 only, left out")
    for part in report["claims"]["H1"]["parts"]:
        assert part["seeds"] == [0, 1] and list(part["per_seed"]) == ["0", "1"]
    md = report_script.markdown(report)
    assert "- Q, b2 - pi_K at K+N_B: seed 2: mean@4 only, left out" in md
    assert "- b2 at K+N_B: seed 2: mean@4 only, left out" in md
    full = three_seeds(tmp_path / "with", seed2_at_16=True).report(seeds=[0, 1, 2])
    c = full["contrasts"]["b2 - pi_K"]["K+N_B"]
    assert (c["metric"], c["pooled"]["seeds"], "note" in c) == ("mean@16", [0, 1, 2], False)
    assert full["claims"]["Q"]["parts"][0]["seeds"] == [0, 1, 2]


def test_without_any_mean_16_eval_every_seed_is_pooled_at_mean_4(tmp_path):
    world = three_seeds(tmp_path, any_at_16=False)
    report = world.report(seeds=[0, 1, 2])
    for name in ("b2 - b4", "b2 - pi_K", "b2 - b1"):
        c = report["contrasts"][name]["K+N_B"]
        assert (c["metric"], c["pooled"]["seeds"], "note" in c) == ("mean@4", [0, 1, 2], False)
        d = np.mean([difference(world.s4, name, s, "K+N_B") for s in (0, 1, 2)], axis=0)
        assert c["pooled"]["estimate"] == pytest.approx(d.mean())
    acc = report["accuracy"]["b2"]["K+20"]
    assert (acc["metric"], acc["seeds"]) == ("mean@4", [0, 1, 2])
    q = report["claims"]["Q"]["parts"][0]
    assert (q["metric"], q["seeds"], list(q["per_seed"])) == ("mean@4", [0, 1, 2], ["0", "1", "2"])


def test_a_seed_without_the_targets_is_left_out_and_other_problems_are_refused(world):
    report = world.report(seeds=[0, 1, 2])  # seed 2 never ran
    c = report["contrasts"]["b2 - b4"]["K+20"]
    assert c["pooled"]["seeds"] == [0, 1] and "2" not in c["per_seed"]
    target = world.final / f"{world.name('b2', 0)}/step_{K + 20:04d}"
    write_quick_eval(target, np.ones(P - 1, dtype=int), 16)  # a file that covers other problems
    with pytest.raises(ValueError, match="different problems"):
        world.report()


def test_runs_that_stand_for_different_steps_are_never_compared(world):
    """Seed 0's b4 ran N_B 40: its K+N_B is step 90, b2's is step 100. Comparing them raises."""
    rows = train_opsd.read_rows(world.final / "evals_final.jsonl")
    b4 = world.name("b4", 0)
    for r in rows:
        if r.get("run") == b4:
            r.update(n_b=40, points={p: (K + 40 if p == "K+N_B" else s) for p, s in r["points"].items()})
    train_opsd._rewrite_rows(world.final / "evals_final.jsonl", rows)
    with pytest.raises(ValueError, match=rf"seed 0, K\+N_B: .*{world.name('b2', 0)} at step 100, {b4} at step 90"):
        world.report()


# ------------------------------------------------------------------------------------------------ claims


def test_the_claim_rules_at_their_edges():
    assert report_script.met_superiority(1e-9, [0.01, 0.02], True)
    assert not report_script.met_superiority(0.0, [0.01, 0.02], True)  # the lower bound must be > 0
    assert not report_script.met_superiority(0.01, [0.03, -0.001], True)  # every seed > 0
    assert report_script.met_superiority(0.01, [0.03, -0.001], False)  # require_sign_agreement false
    m = 1.0e-2  # non-inferiority within the margin: strictly above -m
    assert report_script.met_non_inferiority(-0.0099, [0.0, -0.0099], m, True)
    assert not report_script.met_non_inferiority(-0.01, [0.0, 0.0], m, True)  # at the margin's edge: not met
    assert not report_script.met_non_inferiority(-0.005, [0.0, -0.01], m, True)  # a seed at the edge
    assert report_script.met_non_inferiority(-0.005, [0.0, -0.01], m, False)
    assert report_script.met_not_above(0.0) and report_script.met_not_above(-0.2)
    assert not report_script.met_not_above(1e-9)  # the CI lies entirely above 0
    assert report_script.verdict([True, True]) is True
    assert report_script.verdict([True, None]) is None and report_script.verdict([None, False]) is False


def designed_world(tmp_path: Path, *, b2_seed1_shift: int = 4) -> Synthetic:
    """Scores built so each claim's answer is known: per problem i, c = 1 + i % 8 (of 16); pi_K = b1 = c; b2 = c + 4
    (seed 1: c + b2_seed1_shift); b3 = b2 - 1; b4 = b2; b4switch = b2; no b2switch (H6 cannot be decided). The H2 EV
    files: b2's V(s_0) is p_hat_K itself (EV 1), b3's a constant (EV 0)."""
    c = 1 + np.arange(P) % 8

    def counts16(label, seed, point):
        b2 = c + (4 if seed == 0 else b2_seed1_shift)
        return {BASE: c, PI_K: c, "b1": c, "b2": b2, "b3": b2 - 1, "b4": b2, "b4switch": b2}.get(label)

    world = Synthetic(tmp_path).build(counts16, lambda *a: None)
    ids = [f"prompt-{i:02d}" for i in range(20)]
    p_hat = (np.arange(20) % 9) / 8
    for seed in (0, 1):
        for label, v0 in (("b2", p_hat), ("b3", np.full(20, 0.483))):
            write_heldout(world.out / world.name(label, seed), ids, p_hat, v0)
    return world


def test_each_claim_is_met_not_met_or_null_by_its_rule(tmp_path):
    claims = designed_world(tmp_path).report()["claims"]
    q, h1, h2, h3, h6 = (claims[h] for h in ("Q", "H1", "H2", "H3", "H6"))
    part = q["parts"][0]  # b2 - pi_K = 0.25 on every problem and seed
    assert part["met"] is True and q["verdict"] is True
    assert (part["pooled_estimate"], part["pooled_ci"], part["per_seed"], part["seeds"]) == (
        pytest.approx(0.25), pytest.approx([0.25, 0.25]), pytest.approx({"0": 0.25, "1": 0.25}), [0, 1])
    assert part["text"] == ("b2 - pi_K > 0 at K+N_B: the pooled 95% CI's lower bound > 0, and every seed's estimate "
                            "> 0")
    assert [p["met"] for p in h1["parts"]] == [False, False] and h1["verdict"] is False  # b2 - b4 = 0: CI [0, 0]
    assert [p["met"] for p in h2["parts"]] == [True, True, True] and h2["verdict"] is True
    assert h2["parts"][0]["comparison"] == "EV(b2) - EV(b3)" and h2["parts"][0]["pooled_estimate"] == pytest.approx(1)
    assert h2["parts"][1]["margin"] == 1.0e-2 and h2["parts"][0]["margin"] == 5.0e-2
    assert [p["met"] for p in h3["parts"]] == [True, True] and h3["verdict"] is True  # b1 - pi_K = 0: not above
    assert [p["met"] for p in h6["parts"]] == [None, None] and h6["verdict"] is None  # no b2switch: null
    assert h6["parts"][0]["pooled_ci"] is None


def test_a_superiority_claim_needs_every_seed_unless_sign_agreement_is_off(tmp_path):
    """Seed 0: b2 - pi_K = +0.25 on every problem; seed 1: -0.0625. Pooled: +0.094, its CI [0.094, 0.094]."""
    world = designed_world(tmp_path, b2_seed1_shift=-1)
    q = world.report()["claims"]["Q"]["parts"][0]
    assert q["pooled_ci"][0] > 0 and q["per_seed"]["1"] < 0 and q["met"] is False
    world.cfg["phaseB"]["analysis"]["require_sign_agreement"] = False
    assert world.report()["claims"]["Q"]["parts"][0]["met"] is True


# ------------------------------------------------------------------------------------ stops, carried forward


def test_an_unstable_runs_carried_forward_policy_is_used_marked_and_listed(world):
    """Seed 1's b4 stopped for a non-finite value at policy step 66 (state_step 65): eval_final evaluated its stopped
    policy once for both points. Seed 1's b3 stopped for the sampler gap: not evaluated, to be fixed."""
    rows = train_opsd.read_rows(world.final / "evals_final.jsonl")
    b4, b3 = world.name("b4", 1), world.name("b3", 1)
    train_opsd._rewrite_rows(world.final / "evals_final.jsonl", [r for r in rows if r.get("run") not in (b4, b3)])
    stopped = np.random.default_rng(9).integers(0, 17, P)
    world.final_row(f"{b4}/step_0065", stopped, kind="run", run=b4, seed=1, step=65, points=dict(POINTS),
                    fork_step=K, n_b=N_B, carried_forward=True, stopped_at=65, stop_reason="non_finite_values")
    world.run_meta("b4", 1, status="stopped", stop={"reason": "non_finite_values", "step": 66, "state_step": 65,
                                                    "policy": {"path": "adapters/step_0065", "step": 65}})
    world.run_meta("b3", 1, status="stopped", stop={"reason": "sampler_gap", "step": 58, "state_step": 57})
    for point in POINTS:
        world.s16[("b4", 1, point)] = stopped / 16
    report = world.report()
    for point, step in POINTS.items():
        c = report["contrasts"]["b2 - b4"][point]  # the carried-forward policy enters the comparison, marked
        entry = {"seed": 1, "run": b4, "stands_for": step, "stopped_at": 65}  # both steps
        assert c["carried_forward"] == [entry] and c["per_seed"]["1"]["carried_forward"] == [entry]
        assert c["per_seed"]["1"]["estimate"] == pytest.approx(difference(world.s16, "b2 - b4", 1, point).mean())
        assert "carried_forward" not in c["per_seed"]["0"]
        assert report["accuracy"]["b4"][point]["carried_forward"] == [entry]
        b3c = report["contrasts"]["b2 - b3"][point]  # the sampler-gap stop was not evaluated: seed 1 left out
        assert b3c["pooled"]["seeds"] == [0] and b3c["carried_forward"] == []
    h1 = report["claims"]["H1"]["parts"]  # the claim shows it used one, with both steps
    assert [p["carried_forward"] for p in h1] == [[{"seed": 1, "run": b4, "stands_for": s, "stopped_at": 65}]
                                                  for s in POINTS.values()]
    assert report["stops"] == {
        "b3": [{"run": b3, "seed": 1, "step": 58, "state_step": 57, "reason": "sampler_gap", "carried_forward": False,
                "action": "fix and resume"}],
        "b4": [{"run": b4, "seed": 1, "step": 66, "state_step": 65, "reason": "non_finite_values",
                "carried_forward": True, "action": "carried forward"}]}
    md = report_script.markdown(report)
    assert "| H1 | b2 - b4 > 0 at K+20: the pooled 95% CI's lower bound > 0, and every seed's estimate > 0* |" in md
    assert "| b4* | K+20 |" in md
    k20, knb = POINTS["K+20"], POINTS["K+N_B"]
    evaluated = "the policy evaluated is the stopped one, step 65"
    assert f"- H1, b2 - b4 at K+N_B: carried forward: seed 1, {b4}: stands for step {knb}; {evaluated}" in md
    assert f"- b4 at K+20: carried forward: seed 1, {b4}: stands for step {k20}; {evaluated}" in md
    assert f"- b2 - b4 at K+N_B: carried forward: seed 1, {b4}: stands for step {knb}; {evaluated}" in md
    assert f"- b4: {b4} stopped at policy step 66 for non_finite_values: carried forward" in md
    assert f"- b3: {b3} stopped at policy step 58 for sampler_gap: fix and resume" in md


def write_metrics(run_dir: Path, prompt_sha: str, rollout_sha: str, seed: int | None = None) -> None:
    rows = [{"step": K + 1, "rollout_step": K, "prompt_ids_sha": prompt_sha, "rollout_sha": rollout_sha},
            {"step": K + 2, "rollout_step": K + 1, "prompt_ids_sha": "later", "rollout_sha": "later"}]
    run_dir.mkdir(parents=True, exist_ok=True)
    data.append_jsonl(run_dir / "metrics.jsonl", rows)
    if seed is not None:  # a pilot: its run_meta names its seed and trunk
        runmeta.write_stage_meta(run_dir, {"stage": "phaseB", "phaseB": {"seed": seed, "trunk": f"van-s{seed}"}})


def test_crn_at_k_lists_every_run_and_pilot_and_the_groups_that_differ(world):
    for label in LABELS:
        write_metrics(world.out / world.name(label, 0), "p0", "r0")
        write_metrics(world.out / world.name(label, 1), "p1", "r1" if label != "b3" else "r1-other")
    pilots = Path(world.cfg["phaseB"]["pilot_root"])
    write_metrics(pilots / "b2-ramp10-van-s0", "p0", "r0", seed=0)  # the solo pilot
    write_metrics(pilots / "conc-s1", "p1", "r1", seed=1)  # a concurrency pilot (its own run_dir)
    report = world.report()
    seed0, seed1 = report["crn_at_k"]["0"], report["crn_at_k"]["1"]
    assert seed0["rollout_step"] == K and seed0["identical"] is True
    assert {e["run"] for e in seed0["runs"]} == {world.name(label, 0) for label in LABELS} | {
        "pilot:b2-ramp10-van-s0"}
    assert seed1["identical"] is False and len(seed1["groups"]) == 2
    groups = {g["rollout_sha"]: g["runs"] for g in seed1["groups"]}
    assert groups["r1-other"] == [world.name("b3", 1)] and "pilot:conc-s1" in groups["r1"]
    md = report_script.markdown(report)
    assert "- seed 0: identical (" in md and "- seed 1: DIFFER: " in md


# ---------------------------------------------------------------------------------------------------- H2


def write_heldout(run_dir: Path, ids, p_hat, v0) -> None:
    train_opsd._write_parquet([{"prompt_id": i, "source": "math", "level": 3, "p_hat_k": float(p), "v0": float(v)}
                               for i, p, v in zip(ids, p_hat, v0)], train_ppo.heldout_k_schema(),
                              run_dir / "critic_heldout_K.parquet")


def draws(n: int) -> np.ndarray:
    """The prompt indices stats.bootstrap_ci draws for R <= 1000 replicates (one chunk), seed 0."""
    return np.random.default_rng(0).integers(0, n, size=(R, n))


def percentiles(values) -> list:
    kept = np.array([v for v in values if v is not None and np.isfinite(v)])
    return [float(x) for x in np.percentile(kept, [2.5, 97.5])]


def test_h2_is_the_paired_bootstrap_of_ev_b2_minus_ev_b3_over_held_out_prompts(world):
    ids = [f"prompt-{i:02d}" for i in range(20)]  # in sorted order: the report aligns prompts by id
    data_ = {}
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        p = rng.integers(0, 9, len(ids)) / 8  # p_hat_K over 8 samples
        a, b = p + rng.normal(0, 0.15, len(ids)), np.full(len(ids), 0.483) + rng.normal(0, 0.05, len(ids))
        for label, v in (("b2", a), ("b3", b)):
            write_heldout(world.out / world.name(label, seed), ids, p, v)
        data_[seed] = (p, a, b)
    h2 = world.report()["h2"]
    idx = draws(len(ids))  # by hand: the same resampled prompts for both critics (and for both seeds when pooled)

    def ev(p, v):
        return stats.explained_variance(p, v)

    for seed, (p, a, b) in data_.items():
        e = h2["per_seed"][str(seed)]
        assert (e["ev_b2"], e["ev_b3"]) == pytest.approx((ev(p, a), ev(p, b)))
        assert e["difference"] == e["estimate"] == pytest.approx(ev(p, a) - ev(p, b)) and e["n_prompts"] == len(ids)
        assert e["ci"] == pytest.approx(percentiles([
            (ev(p[r], a[r]) - ev(p[r], b[r])) if ev(p[r], a[r]) is not None else None for r in idx]))
    assert h2["pooled"]["seeds"] == [0, 1]
    differences = [h2["per_seed"][s]["difference"] for s in "01"]
    assert h2["pooled"]["difference"] == pytest.approx(np.mean(differences))
    assert h2["seed_sd"] == pytest.approx(np.std(differences, ddof=1))
    assert h2["pooled"]["ci"] == pytest.approx(percentiles([
        np.mean([ev(p[r], a[r]) - ev(p[r], b[r]) for p, a, b in data_.values()]) for r in idx]))
    p, a, b = data_[0]  # other p_hat_K for b3 than for b2: not the same targets
    write_heldout(world.out / world.name("b3", 0), ids, p[::-1], b)
    with pytest.raises(ValueError, match="p_hat_K differ"):
        world.report()


def test_the_command_line_writes_the_json_and_the_markdown(world, tmp_path):
    config = tmp_path / "phaseB_report.yaml"
    config.write_text(f"base: {(Path(__file__).resolve().parents[1] / 'configs' / 'phaseB.yaml').as_posix()}\n"
                      f"phaseB:\n  out_root: {world.out.as_posix()}\n  pilot_root: "
                      f"{Path(world.cfg['phaseB']['pilot_root']).as_posix()}\n  final_eval:\n    out_root: "
                      f"{world.final.as_posix()}\n", encoding="utf-8")
    out = tmp_path / "report"
    assert report_script.main(["--config", str(config), "--seeds", "0", "1", "--replicates", str(R),
                               "--out", str(out)]) == 0
    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved["contrasts"]["b2 - b1"]["K+N_B"]["metric"] == "mean@16" and saved["replicates"] == R
    assert set(saved["claims"]) == {"Q", "H1", "H2", "H3", "H6"}
    assert (out / "report.md").read_text(encoding="utf-8") == report_script.markdown(saved)
