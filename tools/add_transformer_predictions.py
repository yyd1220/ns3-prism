#!/usr/bin/env python3
"""Append trained Transformer prediction/confidence fields to a PRISM NS-3 trace."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import torch

from predictor_model import (
    CONTINUOUS_KEYS,
    Encoders,
    LingjunTransformerPredictor,
    Normalization,
    demand_from_bucket,
    load_feature_rows,
)


def _normalized_cont(row: dict[str, object], norm: Normalization) -> list[float]:
    return [
        (float(row[key]) - norm.mean[idx]) / norm.std[idx]
        for idx, key in enumerate(CONTINUOUS_KEYS)
    ]


def entropy_confidence(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
    max_entropy = math.log(max(2, logits.size(-1)))
    return torch.clamp(1.0 - entropy / max_entropy, 0.0, 1.0)


def confidence_from_outputs(
    logvar_arrival: torch.Tensor,
    demand_logits: torch.Tensor,
    large_logits: torch.Tensor,
    model_logits: torch.Tensor,
    arrival_weight: float,
    demand_weight: float,
    model_weight: float,
) -> torch.Tensor:
    sigma = torch.sqrt(torch.exp(logvar_arrival).clamp_min(1e-6))
    conf_arrival = torch.sigmoid(1.0 / (sigma + 1e-6))
    probs = torch.softmax(demand_logits, dim=-1)
    conf_demand = torch.max(probs, dim=-1).values * entropy_confidence(demand_logits)
    conf_large = torch.abs(torch.sigmoid(large_logits) - 0.5) * 2.0
    conf_model = entropy_confidence(model_logits)
    total = arrival_weight + demand_weight + model_weight
    return torch.clamp(
        (
            arrival_weight * conf_arrival
            + demand_weight * (0.65 * conf_demand + 0.35 * conf_large)
            + model_weight * conf_model
        )
        / total,
        0.0,
        1.0,
    )


def load_checkpoint(path: Path, device: str) -> tuple[LingjunTransformerPredictor, Encoders, Normalization, int]:
    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != "lingjun_transformer_v2":
        raise RuntimeError(f"{path} is not a lingjun_transformer_v2 checkpoint; retrain with tools/train_predictor.py")
    encoders = Encoders(
        model_to_id={str(k): int(v) for k, v in checkpoint["model_to_id"].items()},
        gpu_level_to_id={str(k): int(v) for k, v in checkpoint["gpu_level_to_id"].items()},
    )
    norm = Normalization(
        mean=tuple(float(x) for x in checkpoint["normalization_mean"]),
        std=tuple(float(x) for x in checkpoint["normalization_std"]),
    )
    model = LingjunTransformerPredictor(
        num_gpu_levels=len(encoders.gpu_level_to_id),
        num_models=len(encoders.model_to_id),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, encoders, norm, int(checkpoint["seq_len"])


def add_predictions(args: argparse.Namespace) -> None:
    model, encoders, norm, checkpoint_seq_len = load_checkpoint(args.model, args.device)
    seq_len = args.seq_len or checkpoint_seq_len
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
    ]
    for field in extra_fields:
        if field not in fieldnames:
            fieldnames.append(field)

    for row in trace_rows:
        idx = id_to_index.get(str(row["job_id"]))
        if idx is None or idx < seq_len:
            row.update(
                {
                    "predicted_delta_sec": "0.000000",
                    "predicted_gpu_bucket": "0",
                    "predicted_total_gpu": "0",
                    "predicted_model": "0",
                    "sigma_delta_sec": "0.000000",
                    "ci_low_sec": "0.000000",
                    "ci_high_sec": "0.000000",
                    "confidence": "0.000000",
                }
            )
            continue

        window = rows_by_time[idx - seq_len : idx]
        x_cont = torch.tensor([_normalized_cont(item, norm) for item in window], dtype=torch.float32).unsqueeze(0).to(args.device)
        x_gpu = torch.tensor(
            [encoders.gpu_level_to_id.get(str(item["gpu_level"]), 0) for item in window],
            dtype=torch.long,
        ).unsqueeze(0).to(args.device)
        x_model = torch.tensor(
            [encoders.model_to_id.get(str(item["model"]), 0) for item in window],
            dtype=torch.long,
        ).unsqueeze(0).to(args.device)

        with torch.no_grad():
            mu, logvar, demand_logits, large_logits, model_logits = model(x_cont, x_gpu, x_model)
            conf = confidence_from_outputs(
                logvar,
                demand_logits,
                large_logits,
                model_logits,
                args.arrival_weight,
                args.demand_weight,
                args.model_weight,
            )

        mu_log_min = float(mu.item())
        sigma_log_min = math.sqrt(max(0.0, math.exp(float(logvar.item()))))
        pred_delta_min = max(0.0, math.expm1(mu_log_min))
        ci_low_min = max(0.0, math.expm1(mu_log_min - args.interval_z * sigma_log_min))
        ci_high_min = max(0.0, math.expm1(mu_log_min + args.interval_z * sigma_log_min))
        demand_bucket = int(torch.argmax(demand_logits, dim=-1).item())
        large_prob = float(torch.sigmoid(large_logits).item())
        if large_prob >= args.large_threshold and demand_bucket < 9:
            demand_bucket = 10
        predicted_total_gpu = demand_from_bucket(demand_bucket)
        predicted_model = int(torch.argmax(model_logits, dim=-1).item())

        row.update(
            {
                "predicted_delta_sec": f"{pred_delta_min * 60.0:.6f}",
                "predicted_gpu_bucket": str(demand_bucket),
                "predicted_total_gpu": str(predicted_total_gpu),
                "predicted_model": str(predicted_model),
                "sigma_delta_sec": f"{sigma_log_min * 60.0:.6f}",
                "ci_low_sec": f"{ci_low_min * 60.0:.6f}",
                "ci_high_sec": f"{ci_high_min * 60.0:.6f}",
                "confidence": f"{float(conf.item()):.6f}",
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
    parser.add_argument("--model", type=Path, default=Path("E:/Prism/ns3-prism/models/lingjun_predictor.pt"))
    parser.add_argument("--input", type=Path, default=Path("E:/Prism/ns3-prism/traces/lingjun_busiest_80.csv"))
    parser.add_argument("--output", type=Path, default=Path("E:/Prism/ns3-prism/traces/lingjun_busiest_80_predictive.csv"))
    parser.add_argument("--seq-len", type=int, default=0)
    parser.add_argument("--interval-z", type=float, default=1.96)
    parser.add_argument("--arrival-weight", type=float, default=0.25)
    parser.add_argument("--demand-weight", type=float, default=0.60)
    parser.add_argument("--model-weight", type=float, default=0.15)
    parser.add_argument("--large-threshold", type=float, default=0.45)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-only", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    add_predictions(args)


if __name__ == "__main__":
    main()
