#!/usr/bin/env python3
"""Append Transformer prediction/confidence fields to a PRISM NS-3 trace."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train_transformer import JobSequenceDataset, ProbabilisticTransformer  # noqa: E402


def confidence_from_outputs(
    logvar_arrival: torch.Tensor,
    logits_gpu: torch.Tensor,
    logits_model: torch.Tensor,
    arrival_weight: float,
    gpu_weight: float,
    model_weight: float,
) -> torch.Tensor:
    var = torch.exp(logvar_arrival)
    conf_arrival = torch.sigmoid(1.0 / (var + 1e-6))

    probs_gpu = torch.softmax(logits_gpu, dim=-1)
    entropy_gpu = -torch.sum(probs_gpu * torch.log(probs_gpu + 1e-6), dim=-1)
    max_entropy_gpu = math.log(max(logits_gpu.size(-1), 2))
    conf_gpu = 1.0 - (entropy_gpu / max_entropy_gpu)

    probs_model = torch.softmax(logits_model, dim=-1)
    entropy_model = -torch.sum(probs_model * torch.log(probs_model + 1e-6), dim=-1)
    max_entropy_model = math.log(max(logits_model.size(-1), 2))
    conf_model = 1.0 - (entropy_model / max_entropy_model)

    total = arrival_weight + gpu_weight + model_weight
    combined = (arrival_weight * conf_arrival + gpu_weight * conf_gpu + model_weight * conf_model) / total
    return torch.clamp(combined, 0.0, 1.0)


def load_training_frame(dataset: Path) -> pd.DataFrame:
    df = pd.read_csv(dataset / "data" / "job_features.csv")
    df = df.sort_values("submit_ts").reset_index(drop=True)
    df["model"] = df["model"].fillna("unknown")
    df["gpu_level"] = df["gpu_level"].fillna(0)
    df["gpu_level_code"] = df["gpu_level"].astype("category").cat.codes
    df["model_code"] = df["model"].astype("category").cat.codes
    df["needs_ina_code"] = df["needs_ina"].fillna(0.0).astype(int)
    if "total_gpu" in df.columns:
        df["calc_total_gpu"] = df["total_gpu"].fillna(0.0)
    else:
        df["calc_total_gpu"] = 0.0
    return df


def add_predictions(args: argparse.Namespace) -> None:
    df = load_training_frame(args.dataset)
    train_dataset = JobSequenceDataset(df.copy(), seq_len=args.seq_len, is_train=True)

    num_gpu_levels = int(df["gpu_level_code"].nunique())
    num_models = int(df["model_code"].nunique())
    model = ProbabilisticTransformer(6, num_gpu_levels, num_models).to(args.device)
    state = torch.load(args.model, map_location=args.device)
    model.load_state_dict(state)
    model.eval()

    id_to_index = {str(int(row.id)): idx for idx, row in df.iterrows() if not pd.isna(row.id)}
    gpu_code_to_median = (
        df.groupby("gpu_level_code")["calc_total_gpu"].median().fillna(0.0).to_dict()
    )

    with args.input.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = list(rows[0].keys()) if rows else []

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

    for row in rows:
        idx = id_to_index.get(str(row["job_id"]))
        if idx is None or idx < args.seq_len:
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

        start = idx - args.seq_len
        x_cont = torch.tensor(train_dataset.continuous_features[start:idx], dtype=torch.float32).unsqueeze(0).to(args.device)
        x_gpu = torch.tensor(train_dataset.gpu_levels[start:idx], dtype=torch.long).unsqueeze(0).to(args.device)
        x_model = torch.tensor(train_dataset.models[start:idx], dtype=torch.long).unsqueeze(0).to(args.device)
        x_ina = torch.tensor(train_dataset.needs_ina[start:idx], dtype=torch.long).unsqueeze(0).to(args.device)

        with torch.no_grad():
            mu, logvar, logits_gpu, logits_model = model(x_cont, x_gpu, x_model, x_ina)
            conf = confidence_from_outputs(
                logvar,
                logits_gpu,
                logits_model,
                args.arrival_weight,
                args.gpu_weight,
                args.model_weight,
            )

        mu_log_min = float(mu.item())
        sigma_log_min = math.sqrt(max(0.0, math.exp(float(logvar.item()))))
        z = args.interval_z
        pred_delta_min = max(0.0, math.expm1(mu_log_min))
        ci_low_min = max(0.0, math.expm1(mu_log_min - z * sigma_log_min))
        ci_high_min = max(0.0, math.expm1(mu_log_min + z * sigma_log_min))
        gpu_bucket = int(torch.argmax(logits_gpu, dim=-1).item())
        model_code = int(torch.argmax(logits_model, dim=-1).item())
        predicted_total_gpu = int(round(float(gpu_code_to_median.get(gpu_bucket, 0.0))))

        row.update(
            {
                "predicted_delta_sec": f"{pred_delta_min * 60.0:.6f}",
                "predicted_gpu_bucket": str(gpu_bucket),
                "predicted_total_gpu": str(predicted_total_gpu),
                "predicted_model": str(model_code),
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
        writer.writerows(rows)
    print(f"WROTE {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("E:/Prism/alibaba-lingjun-dataset-2023"))
    parser.add_argument("--model", type=Path, default=Path("E:/Prism/transformer_predictor.pth"))
    parser.add_argument("--input", type=Path, default=Path("E:/Prism/ns3-prism/traces/lingjun_busiest_80.csv"))
    parser.add_argument("--output", type=Path, default=Path("E:/Prism/ns3-prism/traces/lingjun_busiest_80_predictive.csv"))
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--interval-z", type=float, default=1.96)
    parser.add_argument("--arrival-weight", type=float, default=0.4)
    parser.add_argument("--gpu-weight", type=float, default=0.3)
    parser.add_argument("--model-weight", type=float, default=0.3)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    add_predictions(args)


if __name__ == "__main__":
    main()
