"""Pins the config hash of every existing config. Phase B must not change how Phase A and the critic hash their
settings: Phase A resume states and critic manifests are matched against these hashes, so a change would refuse to
resume or reuse runs that are already on disk.

The values are what the code computes at 126869a. They agree with the hashes the real runs recorded:
runs/phaseA/van-s0/run_meta.json holds b0f8d2a95d32691a (config_hash_v1: written at cffd0a1, before hash_version 2)
and runs/phaseA/sq-s0/run_meta.json holds 184a19de1f3e4c1a (config_hash, hash_version 2, written at 323a7de).
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from critic_handoff import train_critic, train_opsd  # noqa: E402
from critic_handoff.config import load_config  # noqa: E402

# run name -> (overrides of configs/phaseA.yaml, train_opsd.config_hash, train_opsd.config_hash_v1)
PHASE_A = {
    "van-s0": ([], "47e8ad15e91c2558", "b0f8d2a95d32691a"),
    "van-s1": (["train.seed=1"], "d68a9a815c0894cd", "08548021d091e2ba"),
    "sq-s0": (["train.arm=sq"], "184a19de1f3e4c1a", "f43d8f001f9ffd6f"),
    "sq-s1": (["train.arm=sq", "train.seed=1"], "ec2653f25c705c07", "678fec934385e340"),
    "sqcap-s0": (["train.arm=sq", "train.sq_weight_cap_nats=1.40"], "03e14f83919a774d", "ae78b78603b22b44"),
    "sqcap-s1": (["train.arm=sq", "train.seed=1", "train.sq_weight_cap_nats=1.40"], "4b27cf2e38665f37",
                 "f8e6ab43f6614be8"),
}
CRITIC = "b49e81d5efaf8abb"  # train_critic.config_hash of configs/critic.yaml


@pytest.mark.parametrize("run", sorted(PHASE_A))
def test_phase_a_config_hashes_are_pinned(run):
    overrides, chash, chash_v1 = PHASE_A[run]
    cfg = load_config("configs/phaseA.yaml", overrides)
    assert train_opsd.run_name(cfg) == run
    assert (train_opsd.config_hash(cfg), train_opsd.config_hash_v1(cfg)) == (chash, chash_v1)


def test_operational_settings_do_not_move_the_phase_a_pins():
    """van-s0 and sq-s0 ran with train.probe_every=5; the capped runs use train.stop_on_probe_rise=0.10."""
    cfg = load_config("configs/phaseA.yaml", ["train.probe_every=5", "train.stop_on_probe_rise=0.10",
                                              "train.steps=120", "engine.gpu_memory_utilization=0.5"])
    assert train_opsd.config_hash(cfg) == PHASE_A["van-s0"][1]


def test_the_critic_config_hash_is_pinned():
    assert train_critic.config_hash(load_config("configs/critic.yaml")) == CRITIC
    # what the command line changes (--lrs, --window) is operational
    cfg = load_config("configs/critic.yaml", ["critic.lrs=[3.0e-5]", "critic.window=[25, 49]"])
    assert train_critic.config_hash(cfg) == CRITIC
