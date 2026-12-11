#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "speculative (tokenwise baseline)"
python3 eval_speculative_decoding_llm.py --speculative "$@"
