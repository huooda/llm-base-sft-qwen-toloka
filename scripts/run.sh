#!/usr/bin/env bash
set -euo pipefail

# Resolve repo root (one level above this script directory)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "Starting LLaMA-Factory Web UI..."
echo "Working directory: $ROOT_DIR"
echo "You can pass extra args to python if needed: $*"

python src/webui.py "$@"