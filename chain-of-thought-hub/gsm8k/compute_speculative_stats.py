import mmap
import os
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import orjson

# orjson is much faster than stdlib json for large total_counts dumps.
models = "Qwen_72B_0.5B_"
gamma = 10


def safe_orjson_load(mm_bytes: bytes):
    """Try orjson.loads, fall back to sanitizing NaN/Infinity if needed."""
    try:
        return orjson.loads(mm_bytes)
    except orjson.JSONDecodeError:
        text = mm_bytes.decode("utf-8", errors="replace")
        text = re.sub(r"\bNaN\b", "null", text)
        text = re.sub(r"\bInfinity\b", "1e9999", text)
        text = re.sub(r"\b-Infinity\b", "-1e9999", text)
        return orjson.loads(text.encode("utf-8"))


candidates = [
    ("Tokenwise", f"{models}naive_gamma_{gamma}_total_counts.json"),
    ("HSD (lossless)", f"{models}backward_clever_gamma_{gamma}_total_counts.json"),
    ("HSD (fast)", f"{models}backward_clever_fast_gamma_{gamma}_total_counts.json"),
    ("Blockwise", f"{models}blockwise_gamma_{gamma}_total_counts.json"),
]

start = time.time()
labels = []
counts = []
for label, path in candidates:
    if not os.path.exists(path):
        continue
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        counts.append(safe_orjson_load(mm[:]))
        mm.close()
    labels.append(label)

if not counts:
    raise FileNotFoundError(
        "No total_counts JSON files found. Expected one or more of: "
        + ", ".join(p for _, p in candidates)
    )

print(f"Loaded {len(counts)} result files in {time.time() - start:.2f}s")

draft_eval = []
target_eval = []
total_step = []
sample_length = []
decoding_speed = []

for label, count in zip(labels, counts):
    draft = 0.0
    target = 0.0
    step = 0.0
    sample = 0.0
    time_ = 0.0
    len_ = 0

    for n in range(len(count["draft_eval"])):
        # exclude steps with draft length < gamma for a fair comparison
        draft_list = np.array(count["draft_eval"][n])
        target_list = np.array(count["target_eval"][n])
        step_list = np.array(count["total_step"][n])
        sample_list = np.array(count["sample_length"][n])

        mask = draft_list == gamma
        if not mask.any():
            continue

        draft += draft_list[mask].sum()
        target += target_list[mask].sum()
        step += step_list[mask].sum()
        full_tokens = sample_list[mask].sum()
        sample += full_tokens
        len_ += int(mask.sum())

        # abs() handles older dumps recorded as (start - end) as well as positive (end - start)
        elapsed = abs(float(count["time"][n]))
        total_tokens = sample_list.sum()
        if total_tokens > 0:
            time_ += elapsed * full_tokens / total_tokens

    be = sample / len_ if len_ > 0 else 0.0
    ds = sample / time_ if time_ > 0 else 0.0
    draft_eval.append(draft / len_ if len_ > 0 else 0.0)
    target_eval.append(target / len_ if len_ > 0 else 0.0)
    total_step.append(step / len_ if len_ > 0 else 0.0)
    sample_length.append(be)
    decoding_speed.append(ds)
    print(f"{label:<16} | Block Efficiency: {be:.3f} tok/step | Decoding Speed: {ds:.2f} tok/s")

x = np.arange(len(counts))
width = 0.35

fig, ax = plt.subplots()
bar2 = ax.bar(x - width / 2, decoding_speed, width, label="Decoding Speed (tok/s)")
bar3 = ax.bar(x + width / 2, sample_length, width, label="Block Efficiency (tok/step)")

ax.set_ylabel("Score")
ax.set_title(f"{models}gamma_{gamma} Speculative Decoding Comparison")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend()

ax.bar_label(bar2, fmt="%.2f", padding=3)
ax.bar_label(bar3, fmt="%.2f", padding=3)

plt.tight_layout()
plt.savefig(f"{models}compare_efficiency_gamma_{gamma}.png")
