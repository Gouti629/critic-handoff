#!/usr/bin/env bash
# Step-0 IFEval baseline with lm-evaluation-harness: vLLM backend, chat template applied, Qwen3 thinking OFF.
#
# Thinking off is verified, not assumed. In lm-eval's vLLM backend (read on main, 0.4.14.dev0:
# lm_eval/models/vllm_causallms.py), apply_chat_template() calls
#     tokenizer.apply_chat_template(..., enable_thinking=self.enable_thinking, **self.chat_template_args)
# and self.enable_thinking comes only from the *direct* model arg `enable_thinking`. A value given inside
# chat_template_args is popped and then overwritten by that arg (default None), and Qwen3's template treats
# None as thinking ON. So this script passes enable_thinking=false in --model_args, runs a 2-prompt probe with
# --log_samples, and checks that every rendered prompt ends with Qwen3's empty think block
# (scripts/check_ifeval_prompts.py). If the installed lm-eval does not render it, the script prints SKIP and
# exits 0 without running the eval.
#
# No system prompt: SYSTEM_PROMPT asks for a \boxed{} answer, which does not belong in instruction following.
# Model (at its pinned revision), engine and sampling settings (temperature, top_p, max_new_tokens, seed) come
# from the config, like every other eval. One sample per prompt at temperature 1.0, so expect a few points of
# sampling noise. The IFEval dataset itself (google/IFEval) is NOT pinned: lm-eval's task loads its default
# branch, and the CLI has no dataset-revision switch (--metadata only reaches custom-dataset tasks); pinning
# it would need a custom task YAML with dataset_kwargs: {revision: ...}.
#
# usage: bash scripts/ifeval_step0.sh
# env:   CONFIG=configs/phase0.yaml   OVERRIDES="run_dir=runs/smoke"   OUT=<output dir>   LIMIT=<n prompts>
#        ADAPTER=<LoRA adapter dir, for later checkpoints>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CONFIG="${CONFIG:-configs/phase0.yaml}"
read -r -a OVR <<< "${OVERRIDES:-}"
cfg() { python -m critic_handoff.config "$CONFIG" ${OVR[@]+"${OVR[@]}"} --get "$1"; }

MODEL="$(cfg model.name)"
REVISION="$(cfg model.revision)"
DTYPE="$(cfg model.dtype)"
THINK="$(cfg model.enable_thinking)"
MAX_MODEL_LEN="$(cfg engine.max_model_len)"
GPU_UTIL="$(cfg engine.gpu_memory_utilization)"
MAX_LORA_RANK="$(cfg engine.max_lora_rank)"
TEMP="$(cfg sampling.temperature)"
TOP_P="$(cfg sampling.top_p)"
MAX_NEW="$(cfg sampling.max_new_tokens)"
SEED="$(cfg sampling.seed)"
OUT="${OUT:-$(cfg run_dir)/ifeval_step0}"
PROBE="${OUT}_probe"

if [[ "$THINK" != "false" ]]; then
  echo "model.enable_thinking must be false (got $THINK)" >&2
  exit 1
fi
if ! python -c "import lm_eval" 2>/dev/null; then
  echo "SKIP: lm-eval is not installed (pip install -e '.[ifeval]'); IFEval not run."
  exit 0
fi

MODEL_ARGS="pretrained=${MODEL},revision=${REVISION},tokenizer_revision=${REVISION},dtype=${DTYPE}"
MODEL_ARGS+=",enable_thinking=${THINK},max_model_len=${MAX_MODEL_LEN},gpu_memory_utilization=${GPU_UTIL},seed=${SEED}"
if [[ -n "${ADAPTER:-}" ]]; then
  MODEL_ARGS+=",lora_local_path=${ADAPTER},max_lora_rank=${MAX_LORA_RANK}"
fi
GEN_KWARGS="do_sample=True,temperature=${TEMP},top_p=${TOP_P},max_gen_toks=${MAX_NEW},seed=${SEED}"
LIMIT_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_ARGS=(--limit "$LIMIT")
fi

run_lm_eval() {  # $1 = output dir; remaining args are passed through
  local out="$1"
  shift
  lm_eval --model vllm --model_args "$MODEL_ARGS" --tasks ifeval --apply_chat_template \
    --gen_kwargs "$GEN_KWARGS" --batch_size auto --seed "$SEED" --log_samples --output_path "$out" "$@"
}

echo "== probe: 2 IFEval prompts, checking that thinking is off"
rm -rf "$PROBE"
run_lm_eval "$PROBE" --limit 2
if ! python scripts/check_ifeval_prompts.py "$PROBE"; then
  version="$(python -c 'import importlib.metadata as m; print(m.version("lm_eval"))')"
  echo "SKIP: lm-eval ${version} did not render Qwen3 prompts with thinking off; IFEval not run (see README)." >&2
  exit 0
fi

echo "== IFEval -> ${OUT}"
run_lm_eval "$OUT" ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
python scripts/check_ifeval_prompts.py "$OUT"
echo "IFEval step-0 results are in ${OUT}"
