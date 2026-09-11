#!/usr/bin/env python3
"""Calibrated empirical predictor for Alibaba Lingjun traces."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from predictor_model import GPU_DEMAND_BUCKETS, demand_bucket_id, demand_from_bucket


Strategy = str
Key = tuple[object, ...]


@dataclass(frozen=True)
class EmpiricalConfig:
    strategy: Strategy
    min_count: int
    recent_window: int
    smoothing: float


@dataclass(frozen=True)
class Prediction:
    demand_bucket: int
    predicted_total_gpu: int
    predicted_delta_min: float
    sigma_delta_min: float
    ci_low_min: float
    ci_high_min: float
    confidence: float


def row_float(row: dict[str, object], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key, "")
        if value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def row_int(row: dict[str, object], key: str, default: int = 0) -> int:
    return int(row_float(row, key, float(default)))


def median(values: Iterable[float], fallback: float = 0.0) -> float:
    ordered = sorted(values)
    if not ordered:
        return fallback
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def percentile(values: Iterable[float], pct: float, fallback: float = 0.0) -> float:
    ordered = sorted(values)
    if not ordered:
        return fallback
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    lower = int(rank)
    upper = min(len(ordered) - 1, lower + 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def gpu_bucket(row: dict[str, object]) -> int:
    return demand_bucket_id(row_float(row, "total_gpu", 0.0))


def context_key(row: dict[str, object], strategy: Strategy) -> Key:
    if strategy == "global":
        return ()
    if strategy == "gpu_level":
        return (str(row.get("gpu_level", "unknown")),)
    if strategy == "model":
        return (str(row.get("model", "unknown")),)
    if strategy == "model_level":
        return (str(row.get("model", "unknown")), str(row.get("gpu_level", "unknown")))
    if strategy == "gpu_level_hour":
        return (str(row.get("gpu_level", "unknown")), row_int(row, "hour", 0))
    if strategy == "bucket":
        return (gpu_bucket(row),)
    if strategy == "bucket_hour":
        return (gpu_bucket(row), row_int(row, "hour", 0))
    raise ValueError(f"unknown empirical strategy: {strategy}")


class EmpiricalPredictor:
    def __init__(self, config: EmpiricalConfig):
        self.config = config
        self.global_counts: Counter[int] = Counter()
        self.context_counts: dict[Key, Counter[int]] = defaultdict(Counter)
        self.global_arrivals: list[float] = []
        self.context_arrivals: dict[Key, list[float]] = defaultdict(list)

    def clone(self) -> "EmpiricalPredictor":
        other = EmpiricalPredictor(self.config)
        other.global_counts = Counter(self.global_counts)
        other.context_counts = defaultdict(Counter, {key: Counter(value) for key, value in self.context_counts.items()})
        other.global_arrivals = list(self.global_arrivals)
        other.context_arrivals = defaultdict(list, {key: list(value) for key, value in self.context_arrivals.items()})
        return other

    def observe_transition(self, previous: dict[str, object], target: dict[str, object]) -> None:
        bucket = gpu_bucket(target)
        arrival = max(0.0, row_float(target, "arrival_min", 0.0))
        key = context_key(previous, self.config.strategy) if self.config.strategy != "recent_mode" else ()
        self.global_counts[bucket] += 1
        self.context_counts[key][bucket] += 1
        self.global_arrivals.append(arrival)
        self.context_arrivals[key].append(arrival)

    def fit(self, rows: list[dict[str, object]], stop: int | None = None) -> None:
        limit = len(rows) if stop is None else min(stop, len(rows))
        for idx in range(1, limit):
            self.observe_transition(rows[idx - 1], rows[idx])

    def _counts_for(self, history: list[dict[str, object]]) -> Counter[int]:
        if self.config.strategy == "recent_mode":
            counts: Counter[int] = Counter()
            for row in history[-self.config.recent_window :]:
                counts[gpu_bucket(row)] += 1
            return counts if sum(counts.values()) >= self.config.min_count else self.global_counts
        if not history:
            return self.global_counts
        key = context_key(history[-1], self.config.strategy)
        counts = self.context_counts.get(key, Counter())
        return counts if sum(counts.values()) >= self.config.min_count else self.global_counts

    def _arrivals_for(self, history: list[dict[str, object]]) -> list[float]:
        if self.config.strategy == "recent_mode":
            values = [max(0.0, row_float(row, "arrival_min", 0.0)) for row in history[-self.config.recent_window :]]
            return values if len(values) >= self.config.min_count else self.global_arrivals
        if not history:
            return self.global_arrivals
        key = context_key(history[-1], self.config.strategy)
        values = self.context_arrivals.get(key, [])
        return values if len(values) >= self.config.min_count else self.global_arrivals

    def predict(self, history: list[dict[str, object]]) -> Prediction:
        counts = self._counts_for(history)
        if not counts:
            bucket = 0
            confidence = 0.0
        else:
            smoothed = {
                bucket: counts.get(bucket, 0.0) + self.config.smoothing
                for bucket in range(len(GPU_DEMAND_BUCKETS))
            }
            total = sum(smoothed.values())
            bucket = max(smoothed, key=smoothed.get)
            confidence = smoothed[bucket] / max(total, 1e-9)
        arrivals = self._arrivals_for(history)
        pred_delta = median(arrivals, fallback=1.0)
        low = percentile(arrivals, 0.05, fallback=pred_delta)
        high = percentile(arrivals, 0.95, fallback=pred_delta)
        sigma = max(0.0, (high - low) / 3.92)
        return Prediction(
            demand_bucket=bucket,
            predicted_total_gpu=demand_from_bucket(bucket),
            predicted_delta_min=pred_delta,
            sigma_delta_min=sigma,
            ci_low_min=max(0.0, low),
            ci_high_min=max(low, high),
            confidence=max(0.0, min(0.99, confidence)),
        )


def metrics_for(predictions: list[Prediction], targets: list[dict[str, object]]) -> dict[str, float]:
    total = len(targets)
    correct_bucket = 0
    total_gpu_abs_err = 0.0
    arrival_abs_err = 0.0
    large_correct = 0
    large_total = 0
    large_pred_total = 0
    for pred, row in zip(predictions, targets):
        actual_gpu = row_float(row, "total_gpu", 0.0)
        actual_bucket = demand_bucket_id(actual_gpu)
        correct_bucket += int(pred.demand_bucket == actual_bucket)
        total_gpu_abs_err += abs(pred.predicted_total_gpu - actual_gpu)
        arrival_abs_err += abs(pred.predicted_delta_min - max(0.0, row_float(row, "arrival_min", 0.0)))
        actual_large = actual_gpu >= 128.0
        pred_large = pred.predicted_total_gpu >= 128
        large_correct += int(actual_large and pred_large)
        large_total += int(actual_large)
        large_pred_total += int(pred_large)
    return {
        "samples": float(total),
        "demand_bucket_accuracy": correct_bucket / max(1, total),
        "total_gpu_mae": total_gpu_abs_err / max(1, total),
        "arrival_mae_min": arrival_abs_err / max(1, total),
        "large_gpu_recall": large_correct / max(1, large_total),
        "large_gpu_precision": large_correct / max(1, large_pred_total),
        "large_gpu_f1": (2.0 * large_correct) / max(1, large_total + large_pred_total),
        "large_gpu_samples": float(large_total),
        "large_gpu_predictions": float(large_pred_total),
    }


def evaluate_online(rows: list[dict[str, object]], config: EmpiricalConfig, split: int) -> dict[str, float]:
    predictor = EmpiricalPredictor(config)
    predictor.fit(rows, split)
    history = rows[:split]
    predictions: list[Prediction] = []
    targets: list[dict[str, object]] = []
    for idx in range(split, len(rows)):
        pred = predictor.predict(history)
        predictions.append(pred)
        target = rows[idx]
        targets.append(target)
        predictor.observe_transition(history[-1], target)
        history.append(target)
    return metrics_for(predictions, targets)


def checkpoint_payload(config: EmpiricalConfig, rows: list[dict[str, object]], metrics: dict[str, object]) -> dict[str, object]:
    predictor = EmpiricalPredictor(config)
    predictor.fit(rows)
    return {
        "format": "lingjun_empirical_v1",
        "config": {
            "strategy": config.strategy,
            "min_count": config.min_count,
            "recent_window": config.recent_window,
            "smoothing": config.smoothing,
        },
        "metrics": metrics,
        "global_counts": {str(key): value for key, value in sorted(predictor.global_counts.items())},
        "context_counts": {
            json.dumps(key): {str(bucket): count for bucket, count in sorted(counts.items())}
            for key, counts in predictor.context_counts.items()
        },
        "global_arrivals": predictor.global_arrivals,
        "context_arrivals": {json.dumps(key): values for key, values in predictor.context_arrivals.items()},
        "demand_buckets": list(GPU_DEMAND_BUCKETS),
    }


def predictor_from_checkpoint(payload: dict[str, object]) -> EmpiricalPredictor:
    cfg = payload["config"]
    if not isinstance(cfg, dict):
        raise ValueError("empirical checkpoint config is invalid")
    predictor = EmpiricalPredictor(
        EmpiricalConfig(
            strategy=str(cfg["strategy"]),
            min_count=int(cfg["min_count"]),
            recent_window=int(cfg["recent_window"]),
            smoothing=float(cfg["smoothing"]),
        )
    )
    predictor.global_counts = Counter({int(key): int(value) for key, value in dict(payload["global_counts"]).items()})
    predictor.context_counts = defaultdict(
        Counter,
        {
            tuple(json.loads(key)): Counter({int(bucket): int(count) for bucket, count in dict(value).items()})
            for key, value in dict(payload["context_counts"]).items()
        },
    )
    predictor.global_arrivals = [float(value) for value in list(payload["global_arrivals"])]
    predictor.context_arrivals = defaultdict(
        list,
        {tuple(json.loads(key)): [float(item) for item in list(value)] for key, value in dict(payload["context_arrivals"]).items()},
    )
    return predictor
