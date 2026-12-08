# Internal helpers for the isolated Muse GGUF profile; source from its scripts.
muse_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$muse_repo/env/muse-gguf-pins.sh"
source "$(dirname -- "${BASH_SOURCE[0]}")/local-agent-paths.sh"
muse_root="$agent_root"
muse_scratch="$agent_scratch/muse-gguf"
muse_runtime="$muse_root/tools/llama.cpp-$MUSE_LLAMA_COMMIT"
muse_model="$muse_root/models/Muse-Glimmer-30B-GGUF-$MUSE_GGUF_REVISION"
muse_fail() { echo "Muse GGUF: $*" >&2; exit 1; }

muse_allocation() {
  [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]] || muse_fail 'Run inside a Slurm allocation.'
  # A copied job ID or login shell is insufficient: this process must belong
  # to that job's compute-node cgroup.
  grep -Eq "/job_${SLURM_JOB_ID}(/|$)" /proc/self/cgroup ||
    muse_fail 'This process is not in the allocated Slurm compute-node cgroup.'
  local job
  job=$(scontrol show job "$SLURM_JOB_ID" -o) || muse_fail 'Cannot verify Slurm job.'
  [[ " $job " == *' JobState=RUNNING '* && " $job " == *" UserId=$USER($(id -u)) "* ]] ||
    muse_fail 'The allocation must be running and owned by the current user.'
}

muse_uint() {
  # Length bound avoids shell arithmetic overflow; reject signs/expressions.
  [[ $2 =~ ^[1-9][0-9]{0,5}$ ]] || muse_fail "$1 must be a positive decimal integer."
  (( $2 >= $3 && $2 <= $4 )) || muse_fail "$1 must be in $3..$4."
}

muse_limits() {
  MUSE_CONTEXT=${MUSE_CONTEXT:-32768}
  MUSE_OUTPUT=${MUSE_OUTPUT:-8192}
  MUSE_PORT=${MUSE_PORT:-8000}
  MUSE_PARALLEL=${MUSE_PARALLEL:-1}
  muse_uint MUSE_CONTEXT "$MUSE_CONTEXT" 1 32768
  [[ $MUSE_CONTEXT == 16384 || $MUSE_CONTEXT == 32768 ]] ||
    muse_fail 'MUSE_CONTEXT must be 16384 or 32768 (experimental until validated).'
  muse_uint MUSE_OUTPUT "$MUSE_OUTPUT" 1 8192
  (( MUSE_OUTPUT <= MUSE_CONTEXT )) || muse_fail 'Output must be less than or equal to context.'
  muse_uint MUSE_PORT "$MUSE_PORT" 1024 65535
  muse_uint MUSE_PARALLEL "$MUSE_PARALLEL" 1 4
  export MUSE_CONTEXT MUSE_OUTPUT MUSE_PORT MUSE_PARALLEL
}

muse_checkpoint() {
  python3 - "$muse_model" "$MUSE_GGUF_REVISION" "$MUSE_GGUF_FILE" "$MUSE_GGUF_BYTES" "$MUSE_GGUF_SHA256" <<'PY'
import json, pathlib, sys
root, revision, name, size, digest = sys.argv[1:]
try:
    path = pathlib.Path(root) / name
    stamp = path.stat()
    marker = json.loads((path.parent / '.local-agent-complete.json').read_text())
    expected = dict(revision=revision, file=name, bytes=int(size), sha256=digest,
                    mtime_ns=stamp.st_mtime_ns)
    if marker != expected or stamp.st_size != int(size):
        raise ValueError('checkpoint identity/size/mtime mismatch')
except (OSError, ValueError) as exc:
    sys.exit(f'Muse GGUF: run download-muse-gguf.sh in a CPU allocation: {exc}')
PY
}

muse_runtime_check() {
  [[ -f $muse_runtime/.local-agent-build-profile &&
     $(cat "$muse_runtime/.local-agent-build-profile") == cuda13-sm80-sm89-no-ui-v1 ]] ||
    muse_fail 'Runtime build profile differs; expected CUDA 13, SM80/89, no downloaded UI.'
  [[ -f $muse_runtime/.local-agent-commit &&
     $(cat "$muse_runtime/.local-agent-commit") == "$MUSE_LLAMA_COMMIT" ]] ||
    muse_fail 'Run setup-muse-gguf.sh to install the pinned CUDA runtime.'
  (cd "$muse_runtime" && sha256sum --check --status runtime.sha256) ||
    muse_fail 'Runtime checksum failed; do not use this installation.'
}

muse_port_free() {
  python3 - "$MUSE_PORT" <<'PY'
import socket, sys
try:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', int(sys.argv[1])))
except OSError as exc:
    sys.exit(f'Muse GGUF: port is unavailable: {exc}')
PY
}

muse_multigpu_limits() {
  MUSE_CONTEXT=${MUSE_CONTEXT:-131072}
  MUSE_OUTPUT=${MUSE_OUTPUT:-8192}
  MUSE_PORT=${MUSE_PORT:-8000}
  MUSE_PARALLEL=${MUSE_PARALLEL:-1}
  muse_uint MUSE_CONTEXT "$MUSE_CONTEXT" 1 131072
  case $MUSE_CONTEXT in
    16384|32768|65536|131072) ;;
    *) muse_fail 'MUSE_CONTEXT must be 16384, 32768, 65536, or 131072.' ;;
  esac
  muse_uint MUSE_OUTPUT "$MUSE_OUTPUT" 1 16384
  (( MUSE_OUTPUT <= MUSE_CONTEXT )) || muse_fail 'Output must be less than or equal to context.'
  muse_uint MUSE_PORT "$MUSE_PORT" 1024 65535
  muse_uint MUSE_PARALLEL "$MUSE_PARALLEL" 1 4
  export MUSE_CONTEXT MUSE_OUTPUT MUSE_PORT MUSE_PARALLEL
}
