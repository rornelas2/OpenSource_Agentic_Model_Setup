#!/usr/bin/env bash
# Foreground single-user server for Muse GGUF.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/muse-gguf-common.sh"
source "$(dirname -- "${BASH_SOURCE[0]}")/gpu-memory.sh"
muse_allocation
gpu_select "${1:-single}"
profile=muse-gguf
if [[ ${1:-single} != single ]] && (( agent_gpu_count == 2 || agent_gpu_total >= 78000 )); then
  muse_multigpu_limits
  if [[ ${MUSE_CONTEXT} == 131072 ]]; then
    profile=muse-gguf-128k
  fi
else
  if [[ ${1:-} == adaptive ]]; then gpu_limit_short_context MUSE_CONTEXT MUSE_OUTPUT; fi
  muse_limits
fi
printf 'Using %s GPU(s), %s-token context. OpenCode config: config/opencode-%s.json\n' \
  "$agent_gpu_count" "$MUSE_CONTEXT" "$profile"
if [[ $MUSE_CONTEXT != 32768 && $MUSE_CONTEXT != 131072 || $MUSE_OUTPUT != 8192 ]]; then
  printf 'Set the OpenCode model limits to %s context and %s output tokens.\n' \
    "$MUSE_CONTEXT" "$MUSE_OUTPUT"
fi
muse_checkpoint
muse_runtime_check
muse_port_free
version=$("$muse_runtime/bin/llama-server" --version 2>&1)
[[ $version == *"${MUSE_LLAMA_COMMIT:0:7}"* ]] || muse_fail 'Binary reports an unexpected runtime commit.'
printf '%s\n' "$version"
# Prevent inherited llama.cpp environment defaults from changing the profile.
while IFS= read -r name; do unset "$name"; done < <(compgen -v LLAMA_ARG_)
unset LLAMA_API_KEY
args=(-m "$muse_model/$MUSE_GGUF_FILE" -a "$MUSE_ALIAS"
  # llama.cpp divides total context among slots; MUSE_CONTEXT is per request.
  -ngl 99 -c "$((MUSE_CONTEXT * MUSE_PARALLEL))" -np "$MUSE_PARALLEL" -n "$MUSE_OUTPUT" --jinja
  --host 127.0.0.1 --port "$MUSE_PORT" --temp 1.0 --top-p 0.95 --top-k 64
  --chat-template-kwargs '{"reasoning_strength":"high"}'
  --fit off --no-context-shift --no-webui --log-verbosity 4)
if [[ ${1:-single} != single ]] && (( agent_gpu_count == 2 || agent_gpu_total >= 78000 )); then
  args+=(--flash-attn on)
  if (( agent_gpu_count == 2 )); then
    args+=(-sm layer -ts 1,1)
  fi
fi
exec "$muse_runtime/bin/llama-server" "${args[@]}"
