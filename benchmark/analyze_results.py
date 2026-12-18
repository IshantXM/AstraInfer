"""Compute full competition metrics and trial-to-trial statistics from results/practice.json."""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def nearest_rank_p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = math.ceil(0.95 * len(s)) - 1
    return float(s[max(0, min(len(s) - 1, idx))])


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = math.ceil(q * len(s)) - 1
    return float(s[max(0, min(len(s) - 1, idx))])


def summarize(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"environment": data["environment"], "workloads": {}}

    for wname in ("burst", "pressure"):
        base_t0 = data["workloads"][wname]["baseline"]["trials"][0]
        rids = [k for k in base_t0 if k != "peak_allocated_mib"]
        steady_rids = [r for r in rids if r.startswith("s")] if wname == "pressure" else []
        out["workloads"][wname] = {}

        for variant in ("baseline", "optimized", "ablation"):
            trials = data["workloads"][wname][variant]["trials"]
            per_trial = []
            for t in trials:
                exact_count = sum(1 for r in rids if t[r]["token_ids"] == base_t0[r]["token_ids"])
                ttfts = [t[r]["commit_ms"][0] - t[r]["scheduled_arrival_ms"] for r in rids]
                all_itls = [
                    t[r]["commit_ms"][i] - t[r]["commit_ms"][i - 1]
                    for r in rids
                    for i in range(1, len(t[r]["commit_ms"]))
                ]
                makespan = max(t[r]["commit_ms"][-1] for r in rids) - min(
                    t[r]["scheduled_arrival_ms"] for r in rids
                )
                rec = {
                    "exact_frac": exact_count / len(rids),
                    "p50_ttft_ms": percentile(ttfts, 0.50),
                    "p95_ttft_ms": nearest_rank_p95(ttfts),
                    "p50_itl_ms": percentile(all_itls, 0.50),
                    "p95_itl_ms": nearest_rank_p95(all_itls),
                    "makespan_ms": makespan,
                    "peak_mib": float(t["peak_allocated_mib"]),
                }
                if wname == "pressure":
                    steady_itls = [
                        t[r]["commit_ms"][i] - t[r]["commit_ms"][i - 1]
                        for r in steady_rids
                        for i in range(1, len(t[r]["commit_ms"]))
                    ]
                    worst_gaps = [
                        max(t[r]["commit_ms"][i] - t[r]["commit_ms"][i - 1] for i in range(1, len(t[r]["commit_ms"])))
                        for r in steady_rids
                    ]
                    rec["steady_p50_itl_ms"] = percentile(steady_itls, 0.50)
                    rec["steady_p95_itl_ms"] = nearest_rank_p95(steady_itls)
                    rec["p95_worst_gap_ms"] = nearest_rank_p95(worst_gaps)
                per_trial.append(rec)

            agg: dict[str, Any] = {}
            for key in per_trial[0]:
                vals = [x[key] for x in per_trial]
                agg[key] = {
                    "median": statistics.median(vals),
                    "min": min(vals),
                    "max": max(vals),
                    "stdev": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                }
            out["workloads"][wname][variant] = agg

    return out


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "practice.json"
    summary = summarize(p)
    print(json.dumps(summary, indent=2))
