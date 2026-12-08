inkling_scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$inkling_scripts/local-agent-paths.sh"
source "$inkling_scripts/../env/inkling-pins.sh"
inkling_env="$agent_root/envs/inkling-vllm"
inkling_model="$agent_root/models/Inkling-2-Mini-$INKLING_REVISION"
export HF_HOME="$agent_root/huggingface"

inkling_runtime_check() {
  [[ -x $inkling_env/bin/vllm ]] && "$inkling_env/bin/python" -c '
from importlib.metadata import version
import sys
sys.exit(version("vllm") != sys.argv[1])
' "$INKLING_VLLM_VERSION" || {
    echo 'Run scripts/setup-inkling.sh to install the pinned Inkling runtime.' >&2
    return 1
  }
}
