"""scripts/concurrency_check.py on synthetic pilots: which concurrent steps overlap the other pilot's run, their time
ratio against the solo pilot's, the implied throughput and the verdict on both sides of 1.6."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import load_script
from critic_handoff import data, runmeta

check = load_script("concurrency_check")
T0 = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
STEPS = range(51, 57)  # a 6-step pilot at K = 50


def iso(t: datetime) -> str:
    return t.isoformat(timespec="seconds")


def write_pilot(run_dir: Path, start: datetime, step_seconds, *, load_s: float = 60.0, peak: float = 40.0,
                used: float = 90.0) -> tuple[datetime, datetime]:
    """A pilot that loads for load_s, then runs its steps back to back; returns its run's interval."""
    run_dir.mkdir(parents=True)
    t, rows = start + timedelta(seconds=load_s), []
    for step, seconds in zip(STEPS, step_seconds):
        t += timedelta(seconds=seconds)
        rows.append({"step": step, "rollout_step": step - 1, "wall_seconds": seconds, "finished_at": iso(t),
                     "peak_gpu_mem_gb": peak, "gpu_mem_used_gb": used})
    data.append_jsonl(run_dir / "metrics.jsonl", rows)
    end = t + timedelta(seconds=30)  # the round trip and the report
    runmeta.write_stage_meta(run_dir, {"stage": "phaseB", "started_at": iso(start), "finished_at": iso(end)})
    return start, end


def test_overlapping_steps_their_ratio_and_the_verdict(tmp_path):
    solo = tmp_path / "solo"
    write_pilot(solo, T0, [100.0] * 6, peak=30.0, used=60.0)
    # A starts at 11:00 and runs 6 steps of 160 s from 11:01 (to 11:17); B starts 600 s later (11:10) and runs 6 steps
    # of 160 s from 11:11 (to 11:27). A's steps ending after 11:10 overlap B's run: its last 3 (ending 11:09:00 is
    # before; 11:11:40, 11:14:20, 11:17:00). B's steps starting before A's end (11:17:30) overlap A's run: its first 3
    # (starting 11:11, 11:13:40, 11:16:20).
    a_start, b_start = T0 + timedelta(hours=1), T0 + timedelta(hours=1, seconds=600)
    write_pilot(tmp_path / "a", a_start, [160.0] * 6, peak=41.0, used=100.0)
    write_pilot(tmp_path / "b", b_start, [160.0, 160.0, 176.0, 160.0, 160.0, 160.0], peak=42.0, used=101.0)
    result = check.check(solo, tmp_path / "a", tmp_path / "b")
    steps = {Path(d).name: [k["step"] for k in kept] for d, kept in result["steps"].items()}
    assert steps == {"a": [54, 55, 56], "b": [51, 52, 53]}
    ratios = [1.6] * 3 + [1.6, 1.6, 1.76]
    assert result["n_steps"] == 6 and result["mean_ratio"] == pytest.approx(sum(ratios) / 6)
    assert result["max_ratio"] == pytest.approx(1.76) and result["throughput"] == pytest.approx(2 / (sum(ratios) / 6))
    assert result["verdict"] == "one at a time"  # mean 1.627 > 1.6
    assert {Path(d).name: v for d, v in result["peak_gpu_mem_gb"].items()} == {"solo": 30.0, "a": 41.0, "b": 42.0}
    assert {Path(d).name: v for d, v in result["gpu_mem_used_gb"].items()} == {"solo": 60.0, "a": 100.0, "b": 101.0}


def test_two_at_a_time_up_to_a_mean_ratio_of_1_6_and_the_command_line(tmp_path, capsys):
    solo = tmp_path / "solo"
    write_pilot(solo, T0, [100.0] * 6)
    write_pilot(tmp_path / "a", T0 + timedelta(hours=1), [160.0] * 6)  # both start together: every step overlaps
    write_pilot(tmp_path / "b", T0 + timedelta(hours=1), [150.0] * 6)
    assert check.main([str(solo), str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    saved = json.loads((solo / "concurrency_check.json").read_text(encoding="utf-8"))  # next to the solo pilot
    assert saved["n_steps"] == 12 and saved["mean_ratio"] == pytest.approx(1.55)
    assert saved["throughput"] == pytest.approx(2 / 1.55) and saved["verdict"] == "two at a time"
    out = capsys.readouterr().out
    assert "verdict: TWO AT A TIME" in out and "implied throughput: 1.29x" in out
    write_pilot(tmp_path / "c", T0 + timedelta(hours=1), [160.0] * 6)
    edge = check.check(solo, tmp_path / "a", tmp_path / "c")  # a mean of exactly 1.6: still two at a time
    assert edge["mean_ratio"] == pytest.approx(1.6) and edge["verdict"] == "two at a time"
    with pytest.raises(ValueError, match="three different pilot folders"):
        check.check(solo, tmp_path / "a", tmp_path / "a")


def test_no_overlap_or_no_solo_match_is_an_error(tmp_path, capsys):
    solo = tmp_path / "solo"
    write_pilot(solo, T0, [100.0] * 6)
    write_pilot(tmp_path / "a", T0 + timedelta(hours=1), [160.0] * 6)
    write_pilot(tmp_path / "b", T0 + timedelta(hours=3), [160.0] * 6)  # after A ended: never concurrent
    assert check.main([str(solo), str(tmp_path / "a"), str(tmp_path / "b")]) == 2
    assert "no concurrent step overlaps" in capsys.readouterr().err
    assert not (solo / "concurrency_check.json").exists()
