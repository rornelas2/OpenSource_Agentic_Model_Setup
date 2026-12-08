#!/usr/bin/env bash
# Prefer one large GPU or two matching GPUs, with a one-GPU fallback.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/serve-gemma-qat.sh" "${1:-adaptive}"
