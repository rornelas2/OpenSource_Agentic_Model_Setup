#!/usr/bin/env bash
# Install the OpenCode release used by the tutorial.
set -euo pipefail
umask 077
source "$(dirname -- "${BASH_SOURCE[0]}")/local-agent-paths.sh"

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || {
  echo 'This pinned OpenCode installer requires Linux x86-64. Use an OpenCode build for your platform.' >&2
  exit 1
}

version=1.18.30
destination="$agent_root/tools/opencode-v$version"
mkdir -p "$agent_root/tools"
exec 9>"$agent_root/tools/.opencode-install.lock"
flock 9
if [[ ! -d $destination ]]; then
  stage=$(mktemp -d "$agent_root/tools/.opencode-install.XXXXXX")
  trap 'rm -rf -- "$stage"' EXIT
  curl --fail --location --retry 3 --connect-timeout 30 --max-time 600 \
    "https://github.com/anomalyco/opencode/releases/download/v$version/opencode-linux-x64.tar.gz" \
    --output "$stage/opencode-linux-x64.tar.gz"
  (cd "$stage" && echo '55007246858165496ff85ba1c2b648f7421e8e2013bf4189a680c9ff8e699d17  opencode-linux-x64.tar.gz' | sha256sum --check)
  tar -xzf "$stage/opencode-linux-x64.tar.gz" -C "$stage" opencode
  [[ $("$stage/opencode" --version) == "$version" ]]
  rm -- "$stage/opencode-linux-x64.tar.gz"
  mv -T -- "$stage" "$destination" || [[ -x $destination/opencode ]]
fi
[[ $("$destination/opencode" --version) == "$version" ]] || {
  echo "Expected OpenCode $version at $destination/opencode." >&2
  exit 1
}
echo "OpenCode ready: $destination/opencode"
