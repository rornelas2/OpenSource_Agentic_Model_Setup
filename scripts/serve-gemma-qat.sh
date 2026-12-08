#!/usr/bin/env bash
# Foreground single-user server for Gemma QAT.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/gemma-qat-common.sh"
source "$(dirname -- "${BASH_SOURCE[0]}")/gpu-memory.sh"
gemma_allocation
gpu_select "${1:-single}" "${GEMMA_GPU_UTIL:-0.90}"
profile=gemma-qat
if [[ ${1:-single} != single ]] && (( agent_gpu_count == 2 || agent_gpu_total >= 78000 )); then
  gemma_multigpu_limits
  if [[ ${GEMMA_CONTEXT} == 131072 ]]; then
    profile=gemma-qat-128k
  fi
else
  if [[ ${1:-} == adaptive ]]; then gpu_limit_short_context GEMMA_CONTEXT GEMMA_OUTPUT; fi
  gemma_limits
fi
printf 'Using %s GPU(s), %s-token context. OpenCode config: config/opencode-%s.json\n' \
  "$agent_gpu_count" "$GEMMA_CONTEXT" "$profile"
if [[ $GEMMA_CONTEXT != 32768 && $GEMMA_CONTEXT != 131072 || $GEMMA_OUTPUT != 8192 ]]; then
  printf 'Set the OpenCode model limits to %s context and %s output tokens.\n' \
    "$GEMMA_CONTEXT" "$GEMMA_OUTPUT"
fi
gemma_checkpoint
gemma_runtime_check
gemma_port_free

export HF_HOME="$gemma_root/huggingface"
export HF_HUB_OFFLINE=1
export TMPDIR="$gemma_scratch/tmp"
export TRITON_CACHE_DIR="$gemma_scratch/triton"
export VLLM_CACHE_ROOT="$gemma_scratch/vllm"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"

utilization="${GEMMA_GPU_UTIL:-0.90}"

exec "$gemma_env/bin/vllm" serve "$gemma_model" \
  --served-model-name "$GEMMA_QAT_ALIAS" \
  --host 127.0.0.1 --port "$GEMMA_PORT" \
  --tensor-parallel-size "$agent_gpu_count" --dtype bfloat16 \
  --max-model-len "$GEMMA_CONTEXT" --max-num-seqs "$GEMMA_PARALLEL" \
  --gpu-memory-utilization "$utilization" \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
  --chat-template "$gemma_root/tools/tool_chat_template_gemma4.jinja" \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --limit-mm-per-prompt '{"image":0,"video":0}'
