#!/usr/bin/env bash
# Download the official checkpoint into storage shared with the GPU nodes.
set -euo pipefail
umask 077
source "$(dirname -- "${BASH_SOURCE[0]}")/inkling-common.sh"
inkling_runtime_check
mkdir -p "$inkling_model"
exec 9>"$inkling_model/.download.lock"
flock 9
"$inkling_env/bin/hf" download "$INKLING_REPO" --revision "$INKLING_REVISION" \
  --include '*.json' --include '*.jinja' --include '*.safetensors' --include 'tiktoken/*' \
  --local-dir "$inkling_model"
main_weight=$(stat -c %s -- "$inkling_model/model-00001-of-00001.safetensors")
draft_weight=$(stat -c %s -- "$inkling_model/mtp.safetensors")
if (( main_weight + draft_weight != INKLING_WEIGHT_BYTES )); then
  echo 'The downloaded Inkling weights do not match the pinned size.' >&2
  exit 1
fi
stamp=$(mktemp "$inkling_model/.revision.XXXXXX")
trap 'rm -f -- "$stamp"' EXIT
printf '%s\n' "$INKLING_REVISION" > "$stamp"
mv -f -- "$stamp" "$inkling_model/.local-agent-revision"
