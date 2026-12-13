"""scripts/concurrency_check.py on synthetic pilots: which concurrent steps ran inside the other pilot's steps (never
beside its start-up), the dropped ones and why, their time ratio against the same seed's solo steps (another seed's
pilot is only the load), the implied throughput, the verdict on both sides of 1.6, the minimum of 3 kept steps, and the
refusals (no same-seed pilot; another branch or variant)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import load_script
from critic_handoff import data, runmeta

check = load_script("concurrency_check")
T0 = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
STEPS = range(51, 59)  # up to an 8-step pilot at K = 50 (phaseB.pilot.steps=8)


def iso(t: datetime) -> str:
    return t.isoformat(timespec="seconds")


def write_pilot(run_dir: Path, start: datetime, step_seconds, *, load_s: float = 60.0, peak: float = 40.0,
                used: float = 90.0, seed: int = 0, branch: str = "b2",
                ramp_steps: int = 10) -> tuple[datetime, datetime]:
    """A pilot of ``branch`` (ramp_steps: its variant) and ``seed`` that starts up for load_s (the engine, pulls,
    anchors, H2), then runs its steps back to back (as many as step_seconds, from step 51); returns its run's interval
    (run_meta's, which the check does not read). Its run_meta names its seed, branch and variant as train_ppo's does."""
    run_dir.mkdir(parents=True)
    t, rows = start + timedelta(seconds=load_s), []
    for step, seconds in zip(STEPS, step_seconds):
        t += timedelta(seconds=seconds)
        rows.append({"step": step, "rollout_step": step - 1, "wall_seconds": seconds, "finished_at": iso(t),
                     "peak_gpu_mem_gb": peak, "gpu_mem_used_gb": used})
    data.append_jsonl(run_dir / "metrics.jsonl", rows)
    end = t + timedelta(seconds=30)  # the round trip and the report
    variant = None if branch == "b1" else "switch" if ramp_steps == 1 else f"ramp{ramp_steps}"
    runmeta.write_stage_meta(run_dir, {
        "stage": "phaseB", "started_at": iso(start), "finished_at": iso(end),
        "config": {"train": {"seed": seed}, "phaseB": {"branch": branch, "ramp_steps": ramp_steps}},
        "phaseB": {"seed": seed, "branch": branch, "ramp_steps": ramp_steps, "ramp": variant, "pilot": True}})
    return start, end


def test_steps_beside_the_other_pilots_start_up_are_dropped_and_the_rest_give_the_verdict(tmp_path):
    solo = tmp_path / "solo"
    write_pilot(solo, T0, [100.0] * 7, peak=30.0, used=60.0)  # 7 steps: step 58 has no solo step to match
    # A (seed 0, the verdict's) starts at 11:00 and runs 8 steps from 11:01, its step 56 176 s, the others 160 s (to
    # 11:22:36). B (seed 1, the load) starts at 11:05 and starts up for 6 min (to 11:11); its steps run from 11:11 to
    # 11:32:36. B's steps span [11:11, 11:32:36]: A's steps 52 and 53 overlap only B's start-up, and 54 (11:09-11:11:40)
    # mostly; all three are dropped (the run-based window kept them). A's 55 to 57 lie inside; 58 too, but the solo
    # pilot has no step 58. A's steps span [11:01, 11:22:36]: B's 51 to 54 lie inside (54 ends 11:21:56), 55 to 58 end
    # after it.
    write_pilot(tmp_path / "a", T0 + timedelta(hours=1), [160.0] * 5 + [176.0] + [160.0] * 2, peak=41.0, used=100.0)
    write_pilot(tmp_path / "b", T0 + timedelta(hours=1, minutes=5), [160.0, 160.0, 176.0] + [160.0] * 5, load_s=360.0,
                peak=42.0, used=101.0, seed=1)
    result = check.check(solo, tmp_path / "a", tmp_path / "b")
    a, b = result["steps"][str(tmp_path / "a")], result["steps"][str(tmp_path / "b")]
    assert [k["step"] for k in a["kept"]] == [55, 56, 57] and [k["step"] for k in b["kept"]] == [51, 52, 53, 54]
    outside, no_solo = "outside the other pilot's steps", "no solo step to match"
    assert a["dropped"] == [*({"step": s, "reason": outside} for s in (51, 52, 53, 54)),
                            {"step": 58, "reason": no_solo}]
    assert b["dropped"] == [{"step": s, "reason": outside} for s in (55, 56, 57, 58)]
    # the verdict: A's steps alone (seed 0, as the solo pilot); B's ratios are listed, not used
    assert result["verdict_pilots"] == [str(tmp_path / "a")] and result["load_pilots"] == [str(tmp_path / "b")]
    assert (a["seed"], a["in_verdict"], b["seed"], b["in_verdict"]) == (0, True, 1, False)
    assert b["note"] == "another seed's steps: not in the verdict" and "note" not in a
    assert [k["ratio"] for k in b["kept"]] == pytest.approx([1.6, 1.6, 1.76, 1.6])
    ratios = [1.6, 1.76, 1.6]
    assert result["n_steps"] == 3 and result["mean_ratio"] == pytest.approx(sum(ratios) / 3)
    assert result["max_ratio"] == pytest.approx(1.76) and result["throughput"] == pytest.approx(2 / (sum(ratios) / 3))
    assert result["verdict"] == "one at a time"  # mean 1.653 > 1.6
    assert (result["seed"], result["branch"], result["variant"]) == (0, "b2", "ramp10")
    assert {Path(d).name: v for d, v in result["seeds"].items()} == {"solo": 0, "a": 0, "b": 1}
    assert {Path(d).name: v for d, v in result["peak_gpu_mem_gb"].items()} == {"solo": 30.0, "a": 41.0, "b": 42.0}
    assert {Path(d).name: v for d, v in result["gpu_mem_used_gb"].items()} == {"solo": 60.0, "a": 100.0, "b": 101.0}
    lines = check.report_lines(result)
    assert f"  {tmp_path / 'a'} (seed 0, in the verdict): kept steps [55, 56, 57], ratios [1.6, 1.76, 1.6]" in lines
    assert (f"  {tmp_path / 'b'} (seed 1, the load): kept steps [51, 52, 53, 54], ratios [1.6, 1.6, 1.76, 1.6]: "
            "another seed's steps: not in the verdict") in lines
    assert "    dropped step 53: outside the other pilot's steps" in lines
    assert "    dropped step 58: no solo step to match" in lines


def test_a_slower_seed_1_load_does_not_change_the_verdict(tmp_path):
    """conc-s1's steps take 1.3x conc-s0's (its own workload, not contention). The verdict reads conc-s0 against the
    solo pilot (both seed 0) and comes out the same as with a seed-1 load as fast as conc-s0; pooling both seeds'
    ratios, as v1.5.1 did, would have flipped it."""
    solo = tmp_path / "solo"
    write_pilot(solo, T0, [100.0] * 8)
    # README order: seed 1 first (steps from 11:01), seed 0 60 s later (steps from 11:02 to 11:17); the load's steps
    # span [11:01, 11:27] (or [11:01, 11:21]) either way, so conc-s0's 6 steps are all kept
    write_pilot(tmp_path / "conc-s1", T0 + timedelta(hours=1), [195.0] * 8, seed=1)  # 1.3 x 150
    write_pilot(tmp_path / "conc-s0", T0 + timedelta(hours=1, seconds=60), [150.0] * 6)
    write_pilot(tmp_path / "even-s1", T0 + timedelta(hours=1), [150.0] * 8, seed=1)
    slow = check.check(solo, tmp_path / "conc-s0", tmp_path / "conc-s1")
    even = check.check(solo, tmp_path / "conc-s0", tmp_path / "even-s1")
    assert slow["verdict_pilots"] == even["verdict_pilots"] == [str(tmp_path / "conc-s0")]
    for key in ("n_steps", "mean_ratio", "max_ratio", "throughput", "verdict"):
        assert slow[key] == even[key], key
    assert (slow["n_steps"], slow["mean_ratio"], slow["verdict"]) == (6, pytest.approx(1.5), "two at a time")
    load = slow["steps"][str(tmp_path / "conc-s1")]
    # the load's steps 52-54 lie inside conc-s0's [11:02, 11:17]: listed, not used
    assert [k["step"] for k in load["kept"]] == [52, 53, 54]
    assert [k["ratio"] for k in load["kept"]] == pytest.approx([1.95] * 3)
    pooled = [k["ratio"] for st in slow["steps"].values() for k in st["kept"]]
    assert sum(pooled) / len(pooled) > 1.6  # what pooling the seeds would have read: one at a time


def test_containment_is_checked_at_the_windows_edges(tmp_path):
    t0, t1 = T0, T0 + timedelta(seconds=100)
    assert check.inside((t0, t1), (t0, t1))  # both edges included
    assert not check.inside((t0 - timedelta(seconds=1), t1), (t0, t1))
    assert not check.inside((t0, t1 + timedelta(seconds=1)), (t0, t1))
    solo = tmp_path / "solo"
    write_pilot(solo, T0, [100.0] * 5)
    # A and C start together and run the same steps: each one's first step starts at the other's window start and its
    # last ends at its end; all kept
    write_pilot(tmp_path / "a", T0 + timedelta(hours=1), [150.0] * 5)
    write_pilot(tmp_path / "c", T0 + timedelta(hours=1), [150.0] * 5)
    same = check.check(solo, tmp_path / "a", tmp_path / "c")
    assert same["n_steps"] == 10 and all(not v["dropped"] for v in same["steps"].values())
    # B starts 1 s later: A's first step starts 1 s before B's window, B's last ends 1 s after A's
    write_pilot(tmp_path / "b", T0 + timedelta(hours=1, seconds=1), [150.0] * 5)
    late = check.check(solo, tmp_path / "a", tmp_path / "b")
    a, b = late["steps"][str(tmp_path / "a")], late["steps"][str(tmp_path / "b")]
    assert [k["step"] for k in a["kept"]] == [52, 53, 54, 55] and [d["step"] for d in a["dropped"]] == [51]
    assert [k["step"] for k in b["kept"]] == [51, 52, 53, 54] and [d["step"] for d in b["dropped"]] == [55]


def test_two_at_a_time_up_to_a_mean_ratio_of_1_6_and_the_command_line(tmp_path, capsys):
    solo = tmp_path / "solo"
    write_pilot(solo, T0, [100.0] * 6)
    write_pilot(tmp_path / "a", T0 + timedelta(hours=1), [160.0] * 6)  # both start together: every step overlaps
    write_pilot(tmp_path / "b", T0 + timedelta(hours=1), [150.0] * 6)
    assert check.main([str(solo), str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    saved = json.loads((solo / "concurrency_check.json").read_text(encoding="utf-8"))  # next to the solo pilot
    # v1.5.1: a's last step (to 11:17) ends after b's steps (to 11:16), so it is dropped: 5 of a's at 1.6, 6 of b's
    # at 1.5
    assert saved["n_steps"] == 11 and saved["mean_ratio"] == pytest.approx(17 / 11)
    assert saved["throughput"] == pytest.approx(2 / (17 / 11)) and saved["verdict"] == "two at a time"
    out = capsys.readouterr().out
    assert "verdict: TWO AT A TIME" in out and "implied throughput: 1.29x" in out
    write_pilot(tmp_path / "c", T0 + timedelta(hours=1), [160.0] * 6)
    edge = check.check(solo, tmp_path / "a", tmp_path / "c")  # a mean of exactly 1.6: still two at a time
    assert edge["mean_ratio"] == pytest.approx(1.6) and edge["verdict"] == "two at a time"
    with pytest.raises(ValueError, match="three different pilot folders"):
        check.check(solo, tmp_path / "a", tmp_path / "a")


def test_fewer_than_3_kept_steps_is_an_error(tmp_path, capsys):
    solo = tmp_path / "solo"
    write_pilot(solo, T0, [100.0] * 6)
    write_pilot(tmp_path / "a", T0 + timedelta(hours=1), [160.0] * 6)
    write_pilot(tmp_path / "b", T0 + timedelta(hours=3), [160.0] * 6)  # after A ended: never concurrent
    assert check.main([str(solo), str(tmp_path / "a"), str(tmp_path / "b")]) == 2
    err = capsys.readouterr().err
    assert "at least 3 steps" in err and f"{tmp_path / 'a'}: 0 kept of 6 steps" in err  # both seed 0: both listed
    assert "Rerun the pilots with more steps (phaseB.pilot.steps)" in err
    assert not (solo / "concurrency_check.json").exists()
    # C (seed 1, the load) starts 640 s into A's steps: A's last two steps lie inside C's, too few for the verdict
    # (C's own kept steps never count: it needs none)
    write_pilot(tmp_path / "c", T0 + timedelta(hours=1, seconds=640), [160.0] * 6, seed=1)
    assert check.main([str(solo), str(tmp_path / "a"), str(tmp_path / "c")]) == 2
    err = capsys.readouterr().err
    assert "the verdict needs at least 3 steps of the pilots with the solo pilot's seed 0" in err and "2 kept" in err
    assert f"{tmp_path / 'a'}: 2 kept of 6 steps (dropped: 51 outside the other pilot's steps" in err
    assert f"{tmp_path / 'c'}:" not in err and not (solo / "concurrency_check.json").exists()


def test_no_concurrent_pilot_with_the_solo_pilots_seed_is_an_error(tmp_path, capsys):
    solo = tmp_path / "solo"
    write_pilot(solo, T0, [100.0] * 6)
    write_pilot(tmp_path / "s1", T0 + timedelta(hours=1), [160.0] * 6, seed=1)
    write_pilot(tmp_path / "s2", T0 + timedelta(hours=1), [160.0] * 6, seed=2)
    assert check.main([str(solo), str(tmp_path / "s1"), str(tmp_path / "s2")]) == 2
    err = capsys.readouterr().err
    assert "no concurrent pilot shares the solo pilot's seed 0 (they are seeds [1, 2])" in err
    assert not (solo / "concurrency_check.json").exists()


@pytest.mark.parametrize("other", [{"branch": "b4"}, {"ramp_steps": 1}], ids=["branch", "variant"])
def test_pilots_of_another_branch_or_variant_are_an_error(tmp_path, capsys, other):
    solo = tmp_path / "solo"
    write_pilot(solo, T0, [100.0] * 6)
    write_pilot(tmp_path / "s0", T0 + timedelta(hours=1), [160.0] * 6)
    write_pilot(tmp_path / "s1", T0 + timedelta(hours=1), [160.0] * 6, seed=1, **other)
    assert check.main([str(solo), str(tmp_path / "s0"), str(tmp_path / "s1")]) == 2
    err = capsys.readouterr().err
    assert "the three pilots must be one branch and variant" in err
    assert (f"{tmp_path / 's1'} b4 ramp10" if "branch" in other else f"{tmp_path / 's1'} b2 switch") in err
    assert not (solo / "concurrency_check.json").exists()


def test_identity_reads_the_config_else_the_phase_b_section(tmp_path):
    run = tmp_path / "p"
    runmeta.write_stage_meta(run, {"stage": "phaseB", "config": {"train": {"seed": 1},
                                                                 "phaseB": {"branch": "b2", "ramp_steps": 1}}})
    assert check.identity(run) == {"seed": 1, "branch": "b2", "variant": "switch"}
    runmeta.write_stage_meta(run, {"stage": "phaseB", "phaseB": {"seed": 2, "branch": "b1", "ramp_steps": 10}})
    assert check.identity(run) == {"seed": 2, "branch": "b1", "variant": None}
    with pytest.raises(ValueError, match="does not name the pilot's seed, branch and variant"):
        check.identity(tmp_path / "missing")
