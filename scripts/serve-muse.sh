#!/usr/bin/env bash
# Foreground server: run inside an allocation with one 80 GB or larger GPU.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/gpu-memory.sh"
gpu_select bf16 "${MUSE_GPU_UTIL:-0.88}"
default_context=32768
(( agent_gpu_total < 115000 )) || default_context=131072
client_profile=muse
if (( default_context == 32768 )); then client_profile=muse-a100; fi
printf 'OpenCode config: config/opencode-%s.json\n' "$client_profile"
source "$(dirname -- "${BASH_SOURCE[0]}")/local-agent-paths.sh"
root="$agent_root"
scratch="$agent_scratch"
if [[ -n ${MUSE_MODEL_DIR:-} ]]; then
  model="$MUSE_MODEL_DIR"
elif [[ -f "$root/models/Muse-Glimmer-30B/.local-agent-revision" ]]; then
  model="$root/models/Muse-Glimmer-30B"
elif [[ -f "$agent_scratch/models/Muse-Glimmer-30B/.local-agent-revision" ]]; then
  model="$agent_scratch/models/Muse-Glimmer-30B"
else
  model="$root/models/Muse-Glimmer-30B"
fi
if [[ ! -f $model/.local-agent-revision ]] || \
   [[ $(cat "$model/.local-agent-revision") != a4e59da52a7bc87ae7251dd5545c0dd437c44b68 ]]; then
  echo 'Complete scripts/download-muse.sh before starting the server.' >&2
  exit 1
fi
export HF_HOME="$root/huggingface"
export HF_HUB_OFFLINE=1
export TMPDIR="$scratch/tmp"
export TRITON_CACHE_DIR="$scratch/muse/triton"
export VLLM_CACHE_ROOT="$scratch/muse/vllm"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
exec "$root/envs/muse-vllm/bin/vllm" serve "$model" \
  --served-model-name muse-glimmer-30b \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len "${MUSE_CONTEXT:-$default_context}" --max-num-seqs 1 \
  --gpu-memory-utilization "${MUSE_GPU_UTIL:-0.88}" \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --default-chat-template-kwargs '{"reasoning_strength":"high"}' \
  --limit-mm-per-prompt '{"image":0,"video":0}'
