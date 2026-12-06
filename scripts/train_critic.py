#!/usr/bin/env python
"""The sideways critic for a Phase A trunk (README, "Critic"). Logic: src/critic_handoff/train_critic.py.

usage: python scripts/train_critic.py --run RUN [key=value ...] [--window LO-HI] [--k K] [--lrs LR,LR,...]
                                      [--hf_repo USER/REPO] [--smoke] [--allow_dirty] [--config configs/critic.yaml]
  e.g. python scripts/train_critic.py --run van-s0 --smoke --hf_repo USER/critic-handoff-runs   (A100 smoke test)
       python scripts/train_critic.py --run van-s0 --hf_repo USER/critic-handoff-runs           (LR grid + decision)
       python scripts/train_critic.py --run van-s1 --lrs 3e-05 --hf_repo USER/critic-handoff-runs
Rerunning the same command resumes every LR from its last resume/ state (pulled from the Hub if missing locally).
"""

from __future__ import annotations

from critic_handoff.train_critic import main

if __name__ == "__main__":  # vLLM may start its engine with spawn, which re-imports this file
    raise SystemExit(main())
