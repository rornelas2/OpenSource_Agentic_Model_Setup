# Source this helper to set the CUDA UUID mask before launching the backend.
gpu_select() {
  if [[ ! ${SLURM_JOB_ID:-} =~ ^[0-9]+$ || -z ${CUDA_VISIBLE_DEVICES:-} ]]; then
    echo 'Run inside a Slurm GPU job step with CUDA_VISIBLE_DEVICES set.' >&2
    return 1
  fi
  printf 'Slurm job %s on %s\n' "$SLURM_JOB_ID" "$(hostname)" >&2
  local selection
  selection=$(python3 "$(dirname -- "${BASH_SOURCE[0]}")/gpu_memory.py" "$@") || return
  read -r CUDA_VISIBLE_DEVICES agent_gpu_count agent_gpu_total <<< "$selection"
  export CUDA_VISIBLE_DEVICES
}

gpu_limit_short_context() {
  local context_name=$1 output_name=$2
  local context=${!context_name:-32768} output=${!output_name:-8192}
  if [[ $context == 65536 || $context == 131072 ]]; then
    printf -v "$context_name" '%s' 32768
  fi
  if [[ $output =~ ^[1-9][0-9]{3,4}$ ]] && (( output > 8192 && output <= 16384 )); then
    printf -v "$output_name" '%s' 8192
  fi
}
