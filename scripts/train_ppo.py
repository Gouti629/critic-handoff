#!/usr/bin/env python
"""Phase B: the PPO handoff from Phase A's OPSD fork at K (README, "Phase B"). Logic: src/critic_handoff/train_ppo.py.

usage: python scripts/train_ppo.py --branch {b1,b2,b3,b4} --seed SEED [key=value ...] [--hf_repo USER/REPO]
                                   [--pilot [--hours H] [--pilot_eval_limit N]] [--config configs/phaseB.yaml]
  e.g. python scripts/train_ppo.py --branch b2 --seed 0 --pilot --hours 60              (the GPU pilot, README)
       python scripts/train_ppo.py --branch b2 --seed 0 --hf_repo USER/critic-handoff-runs
Rerunning the same command resumes from <run_dir>/resume/ (the last checkpoint).
"""

from __future__ import annotations

from critic_handoff.train_ppo import main

if __name__ == "__main__":  # vLLM may start its engine with spawn, which re-imports this file
    raise SystemExit(main())
