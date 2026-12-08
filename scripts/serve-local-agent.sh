#!/usr/bin/env bash
# Request a single-node Slurm allocation or use the current job step.
set -euo pipefail

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=inkling
if (( $# )) && [[ $1 != -* ]]; then
  model=$1
  shift
fi
case $model in
  muse) server="$scripts/serve-muse-gguf-multigpu.sh" ;;
  gemma) server="$scripts/serve-gemma-qat-multigpu.sh" ;;
  inkling) server="$scripts/serve-inkling.sh" ;;
  *) echo 'Usage: bash scripts/serve-local-agent.sh [muse|gemma|inkling] [Slurm options...]' >&2; exit 2 ;;
esac
if [[ -n ${SLURM_JOB_ID:-} ]]; then
  (( $# == 0 )) || { echo 'Slurm options apply when requesting a new allocation.' >&2; exit 2; }
  exec bash "$server"
fi

requested_partition=${LOCAL_AGENT_GPU_PARTITION:-}
options=(--cpus-per-task=8 --mem=64G --time=01:00:00)
while (( $# )); do
  case $1 in
    --partition=*|-p?*) requested_partition=${1#--partition=}; requested_partition=${requested_partition#-p} ;;
    --partition|-p)
      (( $# >= 2 )) || { echo "$1 requires a partition name." >&2; exit 2; }
      requested_partition=$2
      shift
      ;;
    *) options+=("$1") ;;
  esac
  shift
done
options+=(--nodes=1 --ntasks=1)

small_gres=gpu
if [[ -n ${LOCAL_AGENT_GPU_TYPE:-} ]]; then small_gres+=":$LOCAL_AGENT_GPU_TYPE"; fi
inventory=$(sinfo -h -o '%P|%G|%f') || inventory=
gpu_partitions=$(awk -F'|' '
  $2 ~ /(^|,)gpu:/ {
    sub(/\*$/, "", $1)
    if (!seen[$1]++) print $1
  }
' <<< "$inventory" | paste -sd, -)
partition=()
serving_partitions=${requested_partition:-$gpu_partitions}
if [[ -n $serving_partitions ]]; then partition=(--partition="$serving_partitions"); fi

large_scope=${LOCAL_AGENT_LARGE_GPU_PARTITION:-$requested_partition}
large_candidates=()
if [[ -n ${LOCAL_AGENT_LARGE_GPU_TYPE:-} ]]; then
  large_candidates=("${large_scope:-$gpu_partitions}|$LOCAL_AGENT_LARGE_GPU_TYPE|${LOCAL_AGENT_LARGE_GPU_CONSTRAINT:-}")
else
  # Sites can advertise memory in either the GRES type or the node features.
  mapfile -t large_candidates < <(
    awk -F'|' -v scope="$large_scope" '
      {
        sub(/\*$/, "", $1)
        if (scope != "" && !index("," scope ",", "," $1 ",")) next
        feature = ""
        count = split($3, features, ",")
        for (i = 1; i <= count; i++)
          if (tolower(features[i]) ~ /a100.*80(gb)?/) feature = features[i]
        gres = $2
        while (match(gres, /gpu:[[:alnum:]_-]+:[0-9]+/)) {
          split(substr(gres, RSTART, RLENGTH), fields, ":")
          gpu = tolower(fields[2])
          if (gpu ~ /(^|[_-])(h100|h200|b200|b300|gb200|gb300|hopper|blackwell)([_-]|$)|a100.*80(gb)?/)
            print $1 "|" fields[2] "|"
          else if (gpu == "a100" && feature != "")
            print $1 "|" fields[2] "|" feature
          gres = substr(gres, RSTART + RLENGTH)
        }
        if (feature != "" && $2 ~ /(^|,)gpu:[0-9]+/) print $1 "||" feature
      }
    ' <<< "$inventory" | awk '!seen[$0]++'
  )
fi

started=$(mktemp)
trap 'rm -f -- "$started"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
try_allocation() {
  local layout=$1
  shift
  echo "Checking immediate availability for $*." >&2
  # salloc runs the wrapper on this host. Once it starts, propagate server or
  # job-step errors instead of hiding them behind another allocation request.
  local status=0
  : > "$started"
  salloc --immediate=5 "${options[@]}" "$@" bash -c '
    printf "started\n" > "$1"
    exec srun --nodes=1 --ntasks=1 bash "$2" "$3"
  ' bash "$started" "$server" "$layout" || status=$?
  if [[ -s $started && $status == 79 ]]; then
    echo 'The allocated GPUs did not fit this profile. Checking the next allocation.' >&2
    return
  fi
  if [[ -s $started || $status -ge 128 ]]; then
    exit "$status"
  fi
}
for candidate in "${large_candidates[@]}"; do
  IFS='|' read -r candidate_partition large_type constraint <<< "$candidate"
  gpu_options=()
  if [[ -n $candidate_partition ]]; then gpu_options+=(--partition="$candidate_partition"); fi
  large_gres=gpu
  if [[ -n $large_type ]]; then large_gres+=":$large_type"; fi
  gpu_options+=(--gres="$large_gres:1")
  if [[ -n $constraint ]]; then gpu_options+=(--constraint="$constraint"); fi
  try_allocation large "${gpu_options[@]}"
done
try_allocation pair "${partition[@]}" --gres="$small_gres:2"
echo 'Requesting one GPU with the shorter-context profile.' >&2
srun "${options[@]}" "${partition[@]}" --gres="$small_gres:1" bash "$server"
