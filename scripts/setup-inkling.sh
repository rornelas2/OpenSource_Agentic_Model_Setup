#!/usr/bin/env bash
# Install Inkling's CUDA 13.2 vLLM build in a separate environment.
set -euo pipefail
umask 077
source "$(dirname -- "${BASH_SOURCE[0]}")/inkling-common.sh"
mkdir -p "$agent_root/envs" "$agent_scratch/uv-cache"
export UV_CACHE_DIR="$agent_scratch/uv-cache"
exec 9>"$agent_root/envs/.inkling-install.lock"
flock 9
if [[ ! -x $inkling_env/bin/python ]]; then
  python3 -m venv "$inkling_env"
fi
"$inkling_env/bin/python" -m pip install 'uv==0.12.13'
arch=$(uname -m)
case $arch in
  x86_64|aarch64) ;;
  *) echo "The upstream vLLM wheel is unavailable for $arch." >&2; exit 1 ;;
esac
wheel="vllm-${INKLING_VLLM_VERSION/+/%2B}-cp38-abi3-manylinux_2_28_$arch.whl"
"$inkling_env/bin/uv" pip install --python "$inkling_env/bin/python" --torch-backend=cu132 \
  "https://wheels.vllm.ai/$INKLING_VLLM_COMMIT/$wheel"
"$inkling_env/bin/uv" pip check --python "$inkling_env/bin/python"
inkling_runtime_check
