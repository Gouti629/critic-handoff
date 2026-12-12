#!/usr/bin/env python
"""Phase B: the PPO handoff from Phase A's OPSD fork at K (README, "Phase B"). Logic: src/critic_handoff/train_ppo.py.

usage: python scripts/train_ppo.py --branch {b1,b2,b3,b4} --seed SEED [key=value ...] [--hf_repo USER/REPO]
                                   [--config configs/phaseB.yaml | configs/phaseB_switch.yaml] [--restart_from_k]
                                   [--pilot [--hours H] [--pilot_eval {none,full,N}]]
  e.g. python scripts/train_ppo.py --branch b2 --seed 0 --pilot --pilot_eval full --hours 60    (the GPU pilot)
       python scripts/train_ppo.py --branch b2 --seed 0 --hf_repo USER/critic-handoff-runs     (the ramp, primary)
       python scripts/train_ppo.py --config configs/phaseB_switch.yaml --branch b4 --seed 0 --hf_repo USER/...
Rerunning the same command resumes from <run_dir>/resume/ (the last checkpoint). With --hf_repo, a fresh start over
a run the Hub already holds is refused with the command that restores it; --restart_from_k starts over anyway.
"""

from __future__ import annotations

from critic_handoff.train_ppo import main

if __name__ == "__main__":  # vLLM may start its engine with spawn, which re-imports this file
    raise SystemExit(main())
