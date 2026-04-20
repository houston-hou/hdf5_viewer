#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-/data/vla/hdy/RoboTwin-main/policy/pi05/.venv/bin/python}"
#PYTHON_BIN="${PYTHON_BIN:-/home/hdy/anaconda3/bin/python}"
export HDF5_VIEWER_PORT="${HDF5_VIEWER_PORT:-8082}"

"${PYTHON_BIN}" generate_datasets.py
echo "Open http://127.0.0.1:${HDF5_VIEWER_PORT}/hdf5_viewer/"
"${PYTHON_BIN}" server.py
