#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${1:-python3}"
VENV_DIR="${2:-.venv}"
GET_PIP_URL="https://bootstrap.pypa.io/get-pip.py"
GET_PIP_PATH="${VENV_DIR}/get-pip.py"

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv --without-pip "${VENV_DIR}"
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "Expected venv python at ${VENV_DIR}/bin/python" >&2
  exit 1
fi

if [[ ! -x "${VENV_DIR}/bin/pip" ]]; then
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "${GET_PIP_URL}" -o "${GET_PIP_PATH}"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "${GET_PIP_PATH}" "${GET_PIP_URL}"
  else
    echo "Either curl or wget is required to download get-pip.py" >&2
    exit 1
  fi

  "${VENV_DIR}/bin/python" "${GET_PIP_PATH}"
fi

"${VENV_DIR}/bin/pip" --version >/dev/null
