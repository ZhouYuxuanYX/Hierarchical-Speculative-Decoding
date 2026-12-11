#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "speculative HSD (lossless default; pass --fast for uncapped fast mode)"
python3 eval_speculative_decoding_llm.py --backward --speculative --clever "$@"
