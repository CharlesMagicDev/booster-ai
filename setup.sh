#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install -q numpy
.venv/bin/python make_demo.py
echo
echo "Garage prêt : .venv/bin/python booster.py  ->  http://localhost:${BOOSTER_PORT:-8787}"
