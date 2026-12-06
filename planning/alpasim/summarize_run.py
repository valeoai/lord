#!/usr/bin/env python
"""Scores of a run_rig.sh run (<run dir>/shard_*/aggregate/results-summary.json).

    python summarize_run.py <run dir> [scene list .yaml, to check that every scene ran]

Prints the AlpaSim challenge metrics (scene score, km per infraction) and their sub-metrics (at-fault collision,
off-road, corridor exit, progress), the failure reasons and the driver's counters (fallbacks, inference errors).
Saves them to <run dir>/metrics.json and metrics.txt, and every rollout to <run dir>/merged-results-summary.json
in the schema of AlpaSim's results-summary.json. The number of the paper is the scene score.
"""
import collections
import glob
import json
import math
import os
import re
import statistics
import sys

import yaml

run_dir = os.path.abspath(sys.argv[1])
parts = sorted(glob.glob(os.path.join(run_dir, "shard_*/")))

rollouts, missing = [], []
counters = collections.Counter()
for part in parts:
    summary = os.path.join(part, "aggregate", "results-summary.json")
    if not os.path.exists(summary):
        missing.append(os.path.basename(part.rstrip("/")))
        continue
    with open(summary) as f:
        rollouts += json.load(f)["rollouts"]
    # driver counters: the last "session=<id> key=value ..." line of each session
    last = {}
    with open(os.path.join(part, "driver.log"), errors="replace") as f:
        for line in f:
            m = re.search(r"session=(\S+) (.*)", line)
            if m:
                last[m.group(1)] = m.group(2)
    for values in last.values():
        for key, value in re.findall(r"(\w+)=(\d+)", values):
            counters[key] += int(value)

with open(os.path.join(run_dir, "merged-results-summary.json"), "w") as f:
    json.dump({"schema_version": 1, "rollouts": rollouts}, f)

out_lines = []


def emit(line=""):
    print(line)
    out_lines.append(line)


emit(f"shards:    {len(parts) - len(missing)}/{len(parts)} finished" + (f"  (missing: {', '.join(missing)})" if missing else ""))
scenes = {r["clipgt_id"] for r in rollouts}
line = f"scenes:    {len(scenes)}"
if len(sys.argv) > 2:
    with open(sys.argv[2]) as f:
        line += f"/{len(yaml.safe_load(f)['scenes']['scene_ids'])}"
emit(line)
if not rollouts:
    raise SystemExit(1)

# rollouts that crashed (e.g. route errors) have no metrics: they score 0 and are left out of the sub-metrics
ok = [r for r in rollouts if r["metrics"] and r["metrics"].get("dist_traveled_m") is not None]
km = sum(r["metrics"]["dist_traveled_m"] for r in ok) / 1000
infractions = sum(1 for r in ok if r["metrics"]["collision_at_fault"] or r["metrics"]["offroad"])


def pct(metric):
    return 100 * statistics.mean(float(r["metrics"][metric] > 0) for r in ok) if ok else math.nan


metrics = {
    "scene_score": 100 * statistics.mean(r["score"] or 0.0 for r in rollouts),
    "km_per_infraction": km / infractions if infractions else math.inf,
    "collision_at_fault": pct("collision_at_fault"),
    "offroad": pct("offroad"),
    "corridor_exit": pct("left_corridor_laterally"),
    "progress": 100 * statistics.mean(min(max(r["metrics"]["progress_clipped_rel"], 0.0), 1.0) for r in ok) if ok else math.nan,
    "pass_rate": 100 * statistics.mean(r["status"] == "pass" for r in rollouts),
    "collision_rear": pct("collision_rear"),
}
LABELS = {
    "scene_score": "Scene score (%) ↑", "km_per_infraction": "km / infr. ↑", "collision_at_fault": "Coll. at-fault (%) ↓",
    "offroad": "Off-road (%) ↓", "corridor_exit": "Corridor (%) ↓", "progress": "Progress (%) ↑", "pass_rate": "Pass (%) ↑",
    "collision_rear": "Rear-ended (%) ·",
}
emit()
for name, label in LABELS.items():
    emit(f"{label:22}{metrics[name]:9.{3 if name == 'km_per_infraction' else 2}f}")

# crashed rollouts carry the error text as failure_reason; group them by its first clause
failures = collections.Counter(re.sub(r"\d+", "N", (r["failure_reason"] or "none").split(":")[0]) for r in rollouts)
emit()
emit("failures:  " + ", ".join(f"{k}={v}" for k, v in failures.most_common()))
if len(ok) < len(rollouts):
    emit(f"crashed:   {len(rollouts) - len(ok)} rollouts without metrics")
emit("driver:    " + ", ".join(f"{k}={v}" for k, v in sorted(counters.items())))

result = {
    "run_dir": run_dir, "scenes": len(scenes), "rollouts": len(rollouts), "crashed_rollouts": len(rollouts) - len(ok),
    # inf (no infraction) and nan (no rollout ran) become null
    "metrics": {k: v if math.isfinite(v) else None for k, v in metrics.items()},
    "failures": dict(failures.most_common()), "driver_counters": dict(sorted(counters.items())),
}
with open(os.path.join(run_dir, "metrics.json"), "w") as f:
    json.dump(result, f, indent=1)
with open(os.path.join(run_dir, "metrics.txt"), "w") as f:
    f.write("\n".join(out_lines) + "\n")
