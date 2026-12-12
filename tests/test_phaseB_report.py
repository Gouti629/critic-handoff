"""scripts/phaseB_report.py on synthetic evals with known answers: per-problem scores written as eval_final and the
runs write them, the critics' held-out files, and every number checked against a hand computation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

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


def write_quick_eval(folder: Path, counts: np.ndarray, k: int) -> Path:
    """A quick_eval_*.json whose MATH-500 problem i has counts[i] of its k samples graded correct."""
    folder.mkdir(parents=True, exist_ok=True)
    examples = [{"example_id": pid, "samples": [{"score": 1.0 if j < c else 0.0} for j in range(k)]}
                for pid, c in zip(PROBLEMS, counts)]
    path = folder / "quick_eval_1.json"
    path.write_text(json.dumps({"examples": {"math500": examples}}), encoding="utf-8")
    return path


@pytest.fixture
def world(tmp_path):
    cfg = load_config("configs/phaseB.yaml")
    cfg["phaseB"]["out_root"] = str(tmp_path / "phaseB")
    cfg["phaseB"]["final_eval"]["out_root"] = str(tmp_path / "phaseB_final")
    final, out = tmp_path / "phaseB_final", tmp_path / "phaseB"
    rng = np.random.default_rng(7)
    scores16, scores4 = {}, {}  # (label, seed, point) -> per-problem score

    def final_row(target, counts, k=16, **fields):
        path = write_quick_eval(final / target, counts, k)
        data.append_jsonl(final / "evals_final.jsonl", [{
            "target": target, "settings": {"samples_per_prompt": k, "sets": ["math500"] if k == 16 else None},
            "results_file": path.relative_to(final).as_posix(), **fields}])

    base = rng.integers(0, 17, P)
    final_row("base", base)
    scores16[("base", None, None)] = base / 16
    for seed in (0, 1):
        for label in LABELS:
            name = report_script.run_name(cfg, label, seed)
            run_dir = out / name
            runmeta.write_stage_meta(run_dir, {"stage": "phaseB", "status": "done", "phaseB": {
                "fork_step": K, "steps": N_B, "pilot": False}})
            for point, step in (("K+20", K + 20), ("K+N_B", K + N_B)):
                counts = rng.integers(0, 17, P)
                final_row(f"{name}/step_{step:04d}", counts, run=name, point=point, step=step, fork_step=K, n_b=N_B)
                scores16[(label, seed, point)] = counts / 16
                own = rng.integers(0, 5, P)  # the run's own eval at mean@4
                path = write_quick_eval(run_dir / "eval" / f"step_{step:04d}", own, 4)
                data.append_jsonl(run_dir / "evals.jsonl", [{
                    "step": step, "results_file": path.relative_to(run_dir).as_posix(),
                    "evals": {"math500": {"metric": "mean@4"}}}])
                scores4[(label, seed, point)] = own / 4
    standard = rng.integers(0, 5, P)
    final_row("base@standard", standard, k=4)
    scores4[("base", None, None)] = standard / 4
    return SimpleNamespace(cfg=cfg, final=final, out=out, s16=scores16, s4=scores4, rng=rng)


TERMS = {name: terms for name, (_, terms) in report_script.CONTRASTS.items()}


def difference(scores, name, seed, point):
    """A contrast's per-problem difference, by hand, from the generated scores."""
    total = np.zeros(P)
    for weight, label in TERMS[name]:
        key = ("base", None, None) if label == "base" else (label, seed, point)
        total += weight * scores[key]
    return total


def ci_of_mean(d):
    ci = stats.bootstrap_ci(stats.mean_rows, (d,), R, 0)
    return [ci["low"], ci["high"]]


def test_accuracies_and_every_contrast_match_a_hand_computation(world):
    report = report_script.build_report(world.cfg, [0, 1], replicates=R, seed=0)
    assert report["points"] == ["K+20", "K+N_B"]
    assert report["base"] == {"metric": "mean@16", "accuracy": pytest.approx(world.s16[("base", None, None)].mean()),
                              "n_problems": P}
    for label in LABELS:
        for point in ("K+20", "K+N_B"):
            a = report["accuracy"][label][point]
            per_seed = [world.s16[(label, s, point)] for s in (0, 1)]
            assert a["metric"] == "mean@16" and a["seeds"] == [0, 1]
            assert a["per_seed"] == pytest.approx({"0": per_seed[0].mean(), "1": per_seed[1].mean()})
            assert a["pooled"] == pytest.approx(np.mean(per_seed, axis=0).mean())
    for name in TERMS:
        for point in ("K+20", "K+N_B"):
            c = report["contrasts"][name][point]
            assert c["metric"] == "mean@16"
            d = {s: difference(world.s16, name, s, point) for s in (0, 1)}
            for s in (0, 1):
                e = c["per_seed"][str(s)]
                assert e["estimate"] == pytest.approx(d[s].mean()) and e["n_problems"] == P
                assert e["ci"] == pytest.approx(ci_of_mean(d[s]))
            pooled = (d[0] + d[1]) / 2  # per problem, the mean over seeds
            assert c["pooled"]["estimate"] == pytest.approx(pooled.mean()) and c["pooled"]["seeds"] == [0, 1]
            assert c["pooled"]["ci"] == pytest.approx(ci_of_mean(pooled))
    h7 = report["contrasts"]["(b2 - b4)switch - (b2 - b4)ramp"]
    assert h7["group"] == "H7 (report-only)" and report["contrasts"]["b2switch - b2ramp"]["group"] == "H6"
    by_hand = (world.s16[("b2switch", 0, "K+N_B")] - world.s16[("b4switch", 0, "K+N_B")]) - (
        world.s16[("b2", 0, "K+N_B")] - world.s16[("b4", 0, "K+N_B")])
    assert h7["K+N_B"]["per_seed"]["0"]["estimate"] == pytest.approx(by_hand.mean())
    md = report_script.markdown(report)
    for text in ("## Accuracy", "## Paired contrasts", "| H1-H3 (primary, ramp) | b2 - b4 | K+20 | mean@16 |",
                 "## H2"):
        assert text in md, text


def test_a_comparison_falls_back_to_mean_4_when_a_completed_seed_lacks_mean_16(world):
    rows = train_opsd.read_rows(world.final / "evals_final.jsonl")
    gone = f"{report_script.run_name(world.cfg, 'b4switch', 1)}/step_{K + N_B:04d}"
    train_opsd._rewrite_rows(world.final / "evals_final.jsonl", [r for r in rows if r["target"] != gone])
    report = report_script.build_report(world.cfg, [0, 1], replicates=R, seed=0)
    switch = report["contrasts"]["b4switch - b4ramp"]
    assert switch["K+20"]["metric"] == "mean@16"  # untouched
    c = switch["K+N_B"]  # seed 1 has b4switch at K+N_B at mean@4 only: the whole comparison is at mean@4
    assert c["metric"] == "mean@4" and c["pooled"]["seeds"] == [0, 1]
    d = [difference(world.s4, "b4switch - b4ramp", s, "K+N_B") for s in (0, 1)]
    assert c["pooled"]["estimate"] == pytest.approx(np.mean(d, axis=0).mean())
    assert report["contrasts"]["b2 - b4"]["K+N_B"]["metric"] == "mean@16"
    acc = report["accuracy"]["b4switch"]["K+N_B"]
    assert acc["metric"] == "mean@4"
    assert acc["per_seed"]["1"] == pytest.approx(world.s4[("b4switch", 1, "K+N_B")].mean())
    # the base model at mean@4 is the production eval, base@standard
    train_opsd._rewrite_rows(world.final / "evals_final.jsonl", [r for r in rows if r["target"] != "base"])
    report = report_script.build_report(world.cfg, [0, 1], replicates=R, seed=0)
    assert report["base"]["metric"] == "mean@4"
    c = report["contrasts"]["b2 - base"]["K+20"]
    assert c["metric"] == "mean@4"
    assert c["per_seed"]["0"]["estimate"] == pytest.approx(difference(world.s4, "b2 - base", 0, "K+20").mean())


def test_a_seed_without_the_targets_is_left_out_and_other_problems_are_refused(world):
    report = report_script.build_report(world.cfg, [0, 1, 2], replicates=R, seed=0)  # seed 2 never ran
    c = report["contrasts"]["b2 - b4"]["K+20"]
    assert c["pooled"]["seeds"] == [0, 1] and "2" not in c["per_seed"]
    target = world.final / f"{report_script.run_name(world.cfg, 'b2', 0)}/step_{K + 20:04d}"
    write_quick_eval(target, np.ones(P - 1, dtype=int), 16)  # a file that covers other problems
    with pytest.raises(ValueError, match="different problems"):
        report_script.build_report(world.cfg, [0, 1], replicates=R, seed=0)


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
            write_heldout(world.out / report_script.run_name(world.cfg, label, seed), ids, p, v)
        data_[seed] = (p, a, b)
    h2 = report_script.build_report(world.cfg, [0, 1], replicates=R, seed=0)["h2"]
    idx = draws(len(ids))  # by hand: the same resampled prompts for both critics (and for both seeds when pooled)

    def ev(p, v):
        return stats.explained_variance(p, v)

    for seed, (p, a, b) in data_.items():
        e = h2["per_seed"][str(seed)]
        assert (e["ev_b2"], e["ev_b3"]) == pytest.approx((ev(p, a), ev(p, b)))
        assert e["difference"] == pytest.approx(ev(p, a) - ev(p, b)) and e["n_prompts"] == len(ids)
        assert e["ci"] == pytest.approx(percentiles([
            (ev(p[r], a[r]) - ev(p[r], b[r])) if ev(p[r], a[r]) is not None else None for r in idx]))
    assert h2["pooled"]["seeds"] == [0, 1]
    assert h2["pooled"]["difference"] == pytest.approx(np.mean([h2["per_seed"][s]["difference"] for s in "01"]))
    assert h2["pooled"]["ci"] == pytest.approx(percentiles([
        np.mean([ev(p[r], a[r]) - ev(p[r], b[r]) for p, a, b in data_.values()]) for r in idx]))
    p, a, b = data_[0]  # other p_hat_K for b3 than for b2: not the same targets
    write_heldout(world.out / report_script.run_name(world.cfg, "b3", 0), ids, p[::-1], b)
    with pytest.raises(ValueError, match="p_hat_K differ"):
        report_script.build_report(world.cfg, [0, 1], replicates=R, seed=0)


def test_the_command_line_writes_the_json_and_the_markdown(world, tmp_path):
    config = tmp_path / "phaseB_report.yaml"
    config.write_text(f"base: {(Path(__file__).resolve().parents[1] / 'configs' / 'phaseB.yaml').as_posix()}\n"
                      f"phaseB:\n  out_root: {world.out.as_posix()}\n  final_eval:\n    out_root: "
                      f"{world.final.as_posix()}\n", encoding="utf-8")
    out = tmp_path / "report"
    assert report_script.main(["--config", str(config), "--seeds", "0", "1", "--replicates", str(R),
                               "--out", str(out)]) == 0
    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved["contrasts"]["b2 - b1"]["K+N_B"]["metric"] == "mean@16" and saved["replicates"] == R
    assert (out / "report.md").read_text(encoding="utf-8") == report_script.markdown(saved)
