#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "speculative multidraft (tokenwise RRS baseline)"
python3 eval_speculative_decoding_llm.py --speculative --multidraft 11 --parallel "$@"
