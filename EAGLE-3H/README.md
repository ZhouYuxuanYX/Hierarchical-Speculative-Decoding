# EAGLE-3H (Legacy): EAGLE-3 with Top-k Tree HSD

EAGLE-3 drafts its tree deterministically by top-k (every drafted token has draft probability 1), so no lossless verifier can accept more tokens than token-wise verification in expectation. Earlier versions of this directory reported results from a lossy implementation that carried the accepted prefix's joint ratio across tree paths; those results and logs have been removed, and the verifier here now matches EAGLE-3's expected block efficiency losslessly.

For lossless HSD on EAGLE-3 with sampled draft trees (+9.0% decoding speed over EAGLE-3's default tree, +2.9% over RRSw on the same tree shape), see [`../tree-hsd/`](../tree-hsd/README.md).

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Usage

### Running Evaluations

The `eagle_eval.sh` script provides two evaluation modes (EAGLE-3 with and without HSD on top-k trees):

```bash
# 1. EAGLE-3 with HSD (lossless; matches EAGLE-3 expected block efficiency on top-k trees)
CUDA_VISIBLE_DEVICES=0 python -m eagle.evaluation.gen_ea_answer_llama3chat \
  --ea-model-path yuhuili/EAGLE3-LLaMA3.1-Instruct-8B \
  --base-model-path meta-llama/Llama-3.1-8B-Instruct \
  --use_eagle3 \
  --bench-name gsm8k \
  --hsd

# 2. EAGLE-3 (token-wise baseline)
CUDA_VISIBLE_DEVICES=0 python -m eagle.evaluation.gen_ea_answer_llama3chat \
  --ea-model-path yuhuili/EAGLE3-LLaMA3.1-Instruct-8B \
  --base-model-path meta-llama/Llama-3.1-8B-Instruct \
  --use_eagle3 \
  --bench-name gsm8k
```

### Performance Evaluation

After running the evaluation, edit `jsonl_files` in `compute_speculative_stats_1.py` to point to your output `*_info.jsonl` file and run:

```bash
python compute_speculative_stats_1.py
```

## Dataset

The evaluation uses the GSM8K test set from EAGLE-3 default settings (80 samples). See [`../tree-hsd/README.md`](../tree-hsd/README.md) for the six-task sampled-tree benchmark.

