"""critic-handoff: on-policy self-distillation (OPSD) vs. a PPO handoff on Qwen3-1.7B.

Phase 0 (inference only) is implemented: prompts, grading, data, vLLM rollouts, per-token KL scoring and
checkpoint evaluation. Training modules (losses, critic, train_*, checkpoint) are TODO stubs.
"""

__version__ = "0.1.0"
