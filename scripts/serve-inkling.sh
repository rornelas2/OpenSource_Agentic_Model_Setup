#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/inkling-common.sh"
source "$inkling_scripts/gpu-memory.sh"
gpu_select "${1:-inkling}" "${INKLING_GPU_UTIL:-0.90}"
default_context=32768
if (( agent_gpu_count == 2 || agent_gpu_total >= 78000 )); then
  default_context=262144
fi
context=${INKLING_CONTEXT:-$default_context}
profile=inkling
if [[ $context == 262144 ]]; then profile=inkling-262k; fi
printf 'Using %s GPU(s), %s-token context. OpenCode config: config/opencode-%s.json\n' \
  "$agent_gpu_count" "$context" "$profile"
if [[ $context != 32768 && $context != 262144 ]]; then
  printf 'Set the OpenCode model context limit to %s tokens.\n' "$context"
fi
inkling_runtime_check
if [[ ! -f $inkling_model/.local-agent-revision ||
      $(cat "$inkling_model/.local-agent-revision") != "$INKLING_REVISION" ]]; then
  echo 'Complete scripts/download-inkling.sh before starting the server.' >&2
  exit 1
fi

export HF_HUB_OFFLINE=1
export TMPDIR="$agent_scratch/inkling/tmp"
export TRITON_CACHE_DIR="$agent_scratch/inkling/triton"
export VLLM_CACHE_ROOT="$agent_scratch/inkling/vllm"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
exec "$inkling_env/bin/vllm" serve "$inkling_model" \
  --served-model-name "$INKLING_ALIAS" --host 127.0.0.1 --port "${INKLING_PORT:-8000}" \
  --tensor-parallel-size "$agent_gpu_count" --max-model-len "$context" \
  --max-num-seqs "${INKLING_PARALLEL:-1}" --gpu-memory-utilization "${INKLING_GPU_UTIL:-0.90}" \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling \
  --limit-mm-per-prompt '{"image":0}'
