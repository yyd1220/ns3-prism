#!/usr/bin/env python3
"""Append calibrated empirical prediction fields to a PRISM NS-3 trace."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from empirical_predictor import EmpiricalConfig, EmpiricalPredictor, predictor_from_checkpoint
from predictor_model import load_feature_rows


def load_config(path: Path) -> EmpiricalConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "lingjun_empirical_v1":
        raise RuntimeError(f"{path} is not a lingjun_empirical_v1 checkpoint")
    config = payload.get("config")
    if not isinstance(config, dict):
        raise RuntimeError(f"{path} has invalid empirical config")
    return EmpiricalConfig(
        strategy=str(config["strategy"]),
        min_count=int(config["min_count"]),
        recent_window=int(config["recent_window"]),
        smoothing=float(config["smoothing"]),
    )


def add_predictions(args: argparse.Namespace) -> None:
    payload = json.loads(args.model.read_text(encoding="utf-8"))
    if payload.get("format") != "lingjun_empirical_v1":
        raise RuntimeError(f"{args.model} is not a lingjun_empirical_v1 checkpoint")
    config = load_config(args.model)
    fallback_predictor = predictor_from_checkpoint(payload)
    rows_by_time = load_feature_rows(args.dataset, gpu_only=args.gpu_only)
    id_to_index = {str(row["id"]): idx for idx, row in enumerate(rows_by_time)}

    with args.input.open(newline="", encoding="utf-8") as handle:
        trace_rows = list(csv.DictReader(handle))
        fieldnames = list(trace_rows[0].keys()) if trace_rows else []

    extra_fields = [
        "predicted_delta_sec",
        "predicted_gpu_bucket",
        "predicted_total_gpu",
        "predicted_model",
        "sigma_delta_sec",
        "ci_low_sec",
        "ci_high_sec",
        "confidence",
        "predicted_source",
    ]
    for field in extra_fields:
        if field not in fieldnames:
            fieldnames.append(field)

    for row in trace_rows:
        idx = id_to_index.get(str(row["job_id"]))
        if idx is None or idx <= 0:
            pred = fallback_predictor.predict(rows_by_time[:1])
        elif args.causal_prefix:
            predictor = EmpiricalPredictor(config)
            predictor.fit(rows_by_time, idx)
            pred = predictor.predict(rows_by_time[:idx])
        else:
            pred = fallback_predictor.predict(rows_by_time[:idx])
        row.update(
            {
                "predicted_delta_sec": f"{pred.predicted_delta_min * 60.0:.6f}",
                "predicted_gpu_bucket": str(pred.demand_bucket),
                "predicted_total_gpu": str(pred.predicted_total_gpu),
                "predicted_model": "0",
                "sigma_delta_sec": f"{pred.sigma_delta_min * 60.0:.6f}",
                "ci_low_sec": f"{pred.ci_low_min * 60.0:.6f}",
                "ci_high_sec": f"{pred.ci_high_min * 60.0:.6f}",
                "confidence": f"{pred.confidence:.6f}",
                "predicted_source": "empirical",
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trace_rows)
    print(f"WROTE {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("E:/Prism/alibaba-lingjun-dataset-2023"))
    parser.add_argument("--model", type=Path, default=Path("E:/Prism/ns3-prism/models/lingjun_empirical_predictor.json"))
    parser.add_argument("--input", type=Path, default=Path("E:/Prism/ns3-prism/traces/lingjun_busiest_80.csv"))
    parser.add_argument("--output", type=Path, default=Path("E:/Prism/ns3-prism/traces/lingjun_busiest_80_empirical_predictive.csv"))
    parser.add_argument("--causal-prefix", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gpu-only", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    add_predictions(args)


if __name__ == "__main__":
    main()
