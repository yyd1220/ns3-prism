#!/usr/bin/env python3
"""Torch predictor utilities for Alibaba Lingjun PRISM traces."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from torch.utils.data import Dataset


GPU_DEMAND_BUCKETS = (0, 1, 2, 4, 8, 16, 32, 48, 64, 128, 256, 512, 1024)


@dataclass(frozen=True)
class Encoders:
    model_to_id: dict[str, int]
    gpu_level_to_id: dict[str, int]


@dataclass(frozen=True)
class Normalization:
    mean: tuple[float, ...]
    std: tuple[float, ...]


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key, "")
        if value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def load_feature_rows(dataset: Path, gpu_only: bool = False) -> list[dict[str, object]]:
    path = dataset / "data" / "job_features.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    raw_rows.sort(key=lambda row: (_float(row, "submit_ts"), _float(row, "id")))

    rows: list[dict[str, object]] = []
    prev_submit = None
    for raw in raw_rows:
        total_gpu = max(0.0, _float(raw, "total_gpu", 0.0))
        worker_count = max(0.0, _float(raw, "worker_count", 0.0))
        run_time = max(0.0, _float(raw, "run_time_min", 0.0))
        if gpu_only and (
            raw.get("has_gpu") != "True" or total_gpu <= 0.0 or worker_count <= 0.0 or run_time <= 0.0
        ):
            continue
        submit_ts = _float(raw, "submit_ts")
        inter_arrival = _float(raw, "inter_arrival_min", 0.0)
        if prev_submit is not None and inter_arrival <= 0.0:
            inter_arrival = max(0.0, (submit_ts - prev_submit) / 60.0)
        prev_submit = submit_ts

        hour = int(_float(raw, "hour_of_day", 0.0)) % 24
        day = int(_float(raw, "day_of_week", 0.0)) % 7
        model = str(raw.get("model") or "unknown")
        gpu_level = str(raw.get("gpu_level") or "unknown")
        rows.append(
            {
                "id": str(int(_float(raw, "id", 0.0))),
                "arrival_min": inter_arrival,
                "arrival_log": math.log1p(inter_arrival),
                "total_gpu": total_gpu,
                "total_gpu_log": math.log1p(total_gpu),
                "worker_count": worker_count,
                "worker_log": math.log1p(worker_count),
                "run_time_log": math.log1p(run_time),
                "hour": hour,
                "day": day,
                "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
                "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
                "day_sin": math.sin(2.0 * math.pi * day / 7.0),
                "day_cos": math.cos(2.0 * math.pi * day / 7.0),
                "needs_ina": 1.0 if _float(raw, "needs_ina", 0.0) > 0 else 0.0,
                "is_business_hr": 1.0 if _float(raw, "is_business_hr", 0.0) > 0 else 0.0,
                "model": model,
                "gpu_level": gpu_level,
            }
        )
    return rows


def build_encoders(rows: Iterable[dict[str, object]]) -> Encoders:
    models = sorted({str(row["model"]) for row in rows})
    gpu_levels = sorted({str(row["gpu_level"]) for row in rows})
    return Encoders(
        model_to_id={name: idx for idx, name in enumerate(models)},
        gpu_level_to_id={name: idx for idx, name in enumerate(gpu_levels)},
    )


def demand_bucket_id(total_gpu: float) -> int:
    for idx, bound in enumerate(GPU_DEMAND_BUCKETS):
        if total_gpu <= bound:
            return idx
    return len(GPU_DEMAND_BUCKETS) - 1


def demand_from_bucket(bucket_id: int) -> int:
    bucket_id = max(0, min(bucket_id, len(GPU_DEMAND_BUCKETS) - 1))
    return int(GPU_DEMAND_BUCKETS[bucket_id])


CONTINUOUS_KEYS = (
    "arrival_log",
    "total_gpu_log",
    "worker_log",
    "run_time_log",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "needs_ina",
    "is_business_hr",
)


def compute_normalization(rows: list[dict[str, object]]) -> Normalization:
    values = [[float(row[key]) for key in CONTINUOUS_KEYS] for row in rows]
    cols = list(zip(*values))
    mean = []
    std = []
    for col in cols:
        m = sum(col) / max(1, len(col))
        var = sum((x - m) ** 2 for x in col) / max(1, len(col))
        mean.append(m)
        std.append(math.sqrt(var) + 1e-6)
    return Normalization(tuple(mean), tuple(std))


class LingjunSequenceDataset(Dataset):
    def __init__(self, rows: list[dict[str, object]], seq_len: int, encoders: Encoders, norm: Normalization):
        self.rows = rows
        self.seq_len = seq_len
        self.encoders = encoders
        self.norm = norm

    def __len__(self) -> int:
        return max(0, len(self.rows) - self.seq_len)

    def _cont(self, row: dict[str, object]) -> list[float]:
        return [
            (float(row[key]) - self.norm.mean[idx]) / self.norm.std[idx]
            for idx, key in enumerate(CONTINUOUS_KEYS)
        ]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        window = self.rows[idx : idx + self.seq_len]
        target = self.rows[idx + self.seq_len]
        x_cont = [self._cont(row) for row in window]
        x_gpu_level = [self.encoders.gpu_level_to_id[str(row["gpu_level"])] for row in window]
        x_model = [self.encoders.model_to_id[str(row["model"])] for row in window]
        return {
            "x_cont": torch.tensor(x_cont, dtype=torch.float32),
            "x_gpu_level": torch.tensor(x_gpu_level, dtype=torch.long),
            "x_model": torch.tensor(x_model, dtype=torch.long),
            "y_arrival": torch.tensor(float(target["arrival_log"]), dtype=torch.float32),
            "y_demand_bucket": torch.tensor(demand_bucket_id(float(target["total_gpu"])), dtype=torch.long),
            "y_large_gpu": torch.tensor(1.0 if float(target["total_gpu"]) >= 128.0 else 0.0, dtype=torch.float32),
            "y_model": torch.tensor(self.encoders.model_to_id[str(target["model"])], dtype=torch.long),
            "y_total_gpu": torch.tensor(float(target["total_gpu"]), dtype=torch.float32),
        }


class LingjunTransformerPredictor(nn.Module):
    def __init__(
        self,
        num_gpu_levels: int,
        num_models: int,
        num_cont_features: int = len(CONTINUOUS_KEYS),
        num_demand_buckets: int = len(GPU_DEMAND_BUCKETS),
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.cont_proj = nn.Linear(num_cont_features, d_model // 2)
        self.gpu_level_emb = nn.Embedding(num_gpu_levels, d_model // 4)
        self.model_emb = nn.Embedding(num_models, d_model // 4)
        self.input_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.arrival_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model // 2, 2))
        self.demand_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model // 2, num_demand_buckets))
        self.large_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model // 2, 1))
        self.model_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model // 2, num_models))

    def forward(self, x_cont: torch.Tensor, x_gpu_level: torch.Tensor, x_model: torch.Tensor):
        x = torch.cat(
            [
                self.cont_proj(x_cont),
                self.gpu_level_emb(x_gpu_level),
                self.model_emb(x_model),
            ],
            dim=-1,
        )
        x = self.input_proj(x)
        out = self.encoder(x)
        pooled = 0.65 * out[:, -1, :] + 0.35 * out.mean(dim=1)
        arrival = self.arrival_head(pooled)
        mu = arrival[:, 0]
        logvar = torch.clamp(arrival[:, 1], min=-5.0, max=5.0)
        return mu, logvar, self.demand_head(pooled), self.large_head(pooled).squeeze(-1), self.model_head(pooled)


def checkpoint_payload(model: LingjunTransformerPredictor, encoders: Encoders, norm: Normalization, seq_len: int, metrics: dict[str, object]) -> dict[str, object]:
    return {
        "format": "lingjun_transformer_v2",
        "seq_len": seq_len,
        "state_dict": model.state_dict(),
        "model_to_id": encoders.model_to_id,
        "gpu_level_to_id": encoders.gpu_level_to_id,
        "normalization_mean": list(norm.mean),
        "normalization_std": list(norm.std),
        "gpu_demand_buckets": list(GPU_DEMAND_BUCKETS),
        "metrics": metrics,
    }
