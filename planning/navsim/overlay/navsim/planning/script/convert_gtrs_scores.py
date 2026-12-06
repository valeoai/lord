"""GTRS's real-PDM vocabulary scores (navtrain_16384.pkl, {token: {metric: [vocab]}}) -> a score store.

The pickle is ~30 GB: GTRSAgent loads it whole in every DDP rank, which on a 4-GPU node (plus forked
dataloader workers touching it) does not fit. tok_gtrs_agent.ScoreStore memory-maps this store instead:
shard_XXX/{tokens.json, meta.json, <metric>.bin, done}, rows in tokens.json order, float16 (exact on the
0 / 0.5 / 1 values GTRS's three_to_two_classes compares against; ego progress to ~1e-3).

    python drivor/navsim/planning/script/convert_gtrs_scores.py <navtrain_16384.pkl> <out_dir> [--shard 20000]
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pickle")
    ap.add_argument("out")
    ap.add_argument("--shard", type=int, default=20000)
    args = ap.parse_args()

    t0 = time.time()
    with open(args.pickle, "rb") as f:
        scores = pickle.load(f)
    tokens = sorted(scores)
    first = scores[tokens[0]]
    metrics = sorted(first)
    vocab = int(np.asarray(first[metrics[0]]).shape[-1])
    print(f"loaded {len(tokens)} tokens in {time.time() - t0:.0f} s; metrics {metrics}; vocab {vocab}; "
          f"dtype {np.asarray(first[metrics[0]]).dtype}", flush=True)
    for m in metrics:
        v = np.unique(np.asarray(first[m]))
        print(f"  {m}: {len(v)} distinct values, e.g. {v[:5]}", flush=True)

    out = Path(args.out)
    for s, start in enumerate(range(0, len(tokens), args.shard)):
        shard = out / f"shard_{s:03d}"
        if (shard / "done").exists():
            continue
        shard.mkdir(parents=True, exist_ok=True)
        rows = tokens[start:start + args.shard]
        for m in metrics:
            arr = np.memmap(shard / f"{m}.bin", dtype=np.float16, mode="w+", shape=(len(rows), vocab))
            for i, t in enumerate(rows):
                arr[i] = np.asarray(scores[t][m], dtype=np.float32).reshape(-1)
            arr.flush()
            del arr
        (shard / "tokens.json").write_text(json.dumps(rows))
        (shard / "meta.json").write_text(json.dumps({"vocab_size": vocab, "metrics": metrics, "dtype": "float16"}))
        (shard / "done").write_text("")
        print(f"shard {s}: {len(rows)} tokens ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
