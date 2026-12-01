#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "=================================================="
echo " Fastener Inspector - Environment Setup and Launch"
echo "=================================================="

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 was not found in PATH. Please install Python 3.10 - 3.12."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[1/3] Creating virtual environment in .venv ..."
  python3 -m venv .venv
else
  echo "[1/3] Existing .venv detected."
fi

echo "[2/3] Installing dependencies from requirements.txt ..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

echo "[3/3] Starting Fastener Inspector at http://127.0.0.1:8000"
.venv/bin/python app.py
