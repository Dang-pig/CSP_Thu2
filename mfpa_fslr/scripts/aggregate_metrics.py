#!/usr/bin/env python3
"""Summarize scalar metrics from each run's metrics.jsonl file."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_NAME = "metrics_summary.json"


def summarize_metrics(metrics_path):
    records = []
    for line_number, line in enumerate(metrics_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {metrics_path}:{line_number}: {error}") from error
        if not isinstance(record, dict):
            raise ValueError(f"Expected a JSON object in {metrics_path}:{line_number}")
        records.append(record)

    values_by_metric = defaultdict(list)
    for record in records:
        for name, value in record.items():
            if name == "epoch" or isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if math.isfinite(value):
                values_by_metric[name].append(float(value))

    metrics = {}
    for name, values in sorted(values_by_metric.items()):
        metrics[name] = {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
            "count": len(values),
        }
    return {
        "source": metrics_path.name,
        "record_count": len(records),
        "metrics": metrics,
    }


def aggregate_roots(roots):
    written = []
    for root in roots:
        for metrics_path in sorted(root.rglob("metrics.jsonl")):
            summary_path = metrics_path.parent / SUMMARY_NAME
            summary_path.write_text(json.dumps(summarize_metrics(metrics_path), indent=2) + "\n")
            written.append(summary_path)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=Path, nargs="+", default=None,
                        help="Output roots to scan (default: repository outputs/ and outputs_wlasl/)")
    args = parser.parse_args(argv)
    roots = args.roots or [ROOT / "outputs", ROOT / "outputs_wlasl"]
    roots = [root.resolve() for root in roots if root.is_dir()]
    if not roots:
        parser.error("No valid output roots found")
    summaries = aggregate_roots(roots)
    print(f"Wrote {len(summaries)} summaries")
    for path in summaries:
        print(path)


if __name__ == "__main__":
    main()
