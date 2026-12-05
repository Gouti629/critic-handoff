#!/usr/bin/env python
"""Phase A: OPSD training of Qwen3-1.7B with a LoRA policy (arms van | sq). Logic: src/critic_handoff/train_opsd.py.

usage: python scripts/train_opsd.py [key=value ...] [--config configs/phaseA.yaml] [--hf_repo USER/REPO] [--wandb]
  e.g. python scripts/train_opsd.py train.arm=sq train.seed=1 --hf_repo USER/critic-handoff-runs
       python scripts/train_opsd.py train.arm=van train.seed=0 train.steps=5 train.eval_steps=[5] \\
           train.eval_limit=50 run_dir=runs/pilot                                  (the GPU pilot, README)
Rerunning the same command resumes from <run_dir>/resume/ (the last checkpoint).
"""

from __future__ import annotations

from critic_handoff.train_opsd import main

if __name__ == "__main__":  # vLLM may start its engine with spawn, which re-imports this file
    raise SystemExit(main())
