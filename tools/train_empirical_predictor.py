#!/usr/bin/env python3
"""Train a calibrated empirical predictor for Alibaba Lingjun traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from empirical_predictor import EmpiricalConfig, checkpoint_payload, evaluate_online
from predictor_model import load_feature_rows


def score(metrics: dict[str, float]) -> float:
    return (
        metrics["demand_bucket_accuracy"]
        - 0.001 * metrics["total_gpu_mae"]
        - 0.002 * metrics["arrival_mae_min"]
        + 0.05 * metrics["large_gpu_f1"]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("E:/Prism/alibaba-lingjun-dataset-2023"))
    parser.add_argument("--out", type=Path, default=Path("E:/Prism/ns3-prism/models/lingjun_empirical_predictor.json"))
    parser.add_argument("--metrics-out", type=Path, default=Path("E:/Prism/ns3-prism/models/lingjun_empirical_predictor_metrics.json"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--smoothing", type=float, default=0.5)
    parser.add_argument("--gpu-only", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    rows = load_feature_rows(args.dataset, gpu_only=args.gpu_only)
    if len(rows) < 100:
        raise RuntimeError(f"not enough rows: {len(rows)}")
    split = int(len(rows) * (1.0 - args.val_fraction))

    configs: list[EmpiricalConfig] = []
    for strategy in ("global", "gpu_level", "model", "model_level", "gpu_level_hour", "bucket", "bucket_hour"):
        for min_count in (1, 3, 5, 10, 20, 40):
            configs.append(EmpiricalConfig(strategy=strategy, min_count=min_count, recent_window=64, smoothing=args.smoothing))
    for window in (8, 16, 32, 64, 128, 256, 512):
        configs.append(EmpiricalConfig(strategy="recent_mode", min_count=1, recent_window=window, smoothing=args.smoothing))

    evaluated: list[dict[str, object]] = []
    for config in configs:
        metrics = evaluate_online(rows, config, split)
        evaluated.append(
            {
                "config": {
                    "strategy": config.strategy,
                    "min_count": config.min_count,
                    "recent_window": config.recent_window,
                    "smoothing": config.smoothing,
                },
                "score": score(metrics),
                "metrics": metrics,
            }
        )
    best = max(evaluated, key=lambda item: float(item["score"]))
    best_cfg_raw = best["config"]
    if not isinstance(best_cfg_raw, dict):
        raise RuntimeError("invalid selected config")
    best_config = EmpiricalConfig(
        strategy=str(best_cfg_raw["strategy"]),
        min_count=int(best_cfg_raw["min_count"]),
        recent_window=int(best_cfg_raw["recent_window"]),
        smoothing=float(best_cfg_raw["smoothing"]),
    )

    global_baseline = evaluate_online(
        rows,
        EmpiricalConfig(strategy="global", min_count=1, recent_window=64, smoothing=args.smoothing),
        split,
    )
    metrics_payload = {
        "validation": best["metrics"],
        "global_baseline": global_baseline,
        "selected_config": best["config"],
        "candidate_results": sorted(evaluated, key=lambda item: float(item["score"]), reverse=True)[:12],
        "rows": len(rows),
        "split": split,
        "gpu_only": args.gpu_only,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(checkpoint_payload(best_config, rows, metrics_payload), indent=2), encoding="utf-8")
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"WROTE {args.out}")
    print(f"WROTE {args.metrics_out}")
    print(json.dumps(metrics_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
