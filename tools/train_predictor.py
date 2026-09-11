#!/usr/bin/env python3
"""Train the Alibaba Lingjun prediction model used by PRISM traces."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from predictor_model import (
    GPU_DEMAND_BUCKETS,
    LingjunSequenceDataset,
    LingjunTransformerPredictor,
    build_encoders,
    checkpoint_payload,
    compute_normalization,
    demand_from_bucket,
    load_feature_rows,
)


def gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    var = torch.exp(logvar)
    return (0.5 * logvar + 0.5 * ((target - mu) ** 2) / (var + 1e-6)).mean()


def demand_class_weights(dataset: LingjunSequenceDataset, indices: list[int]) -> torch.Tensor:
    counts = [1 for _ in GPU_DEMAND_BUCKETS]
    for idx in indices:
        bucket = int(dataset[idx]["y_demand_bucket"].item())
        counts[bucket] += 1
    total = sum(counts)
    weights = [math.sqrt(total / (len(counts) * count)) for count in counts]
    return torch.tensor(weights, dtype=torch.float32)


def sampler_weights(dataset: LingjunSequenceDataset, indices: list[int]) -> list[float]:
    counts = [1 for _ in GPU_DEMAND_BUCKETS]
    for idx in indices:
        bucket = int(dataset[idx]["y_demand_bucket"].item())
        counts[bucket] += 1
    weights: list[float] = []
    for idx in indices:
        sample = dataset[idx]
        bucket = int(sample["y_demand_bucket"].item())
        weight = 1.0 / math.sqrt(counts[bucket])
        if float(sample["y_large_gpu"].item()) > 0.5:
            weight *= 2.0
        weights.append(weight)
    return weights


def evaluate(
    model: LingjunTransformerPredictor,
    loader: DataLoader,
    device: torch.device,
    large_threshold: float = 0.80,
) -> dict[str, float]:
    model.eval()
    total = 0
    correct_bucket = 0
    correct_fused_bucket = 0
    correct_large = 0
    large_total = 0
    large_pred_total = 0
    total_gpu_abs_err = 0.0
    arrival_abs_err = 0.0
    with torch.no_grad():
        for batch in loader:
            x_cont = batch["x_cont"].to(device)
            x_gpu = batch["x_gpu_level"].to(device)
            x_model = batch["x_model"].to(device)
            y_arrival = batch["y_arrival"].to(device)
            y_bucket = batch["y_demand_bucket"].to(device)
            y_total_gpu = batch["y_total_gpu"].to(device)

            mu, _logvar, demand_logits, large_logits, _model_logits = model(x_cont, x_gpu, x_model)
            raw_bucket = torch.argmax(demand_logits, dim=-1)
            pred_large_head = torch.sigmoid(large_logits) >= large_threshold
            fused_bucket = torch.where(
                pred_large_head & (raw_bucket < 9),
                torch.full_like(raw_bucket, 10),
                raw_bucket,
            )
            correct_bucket += (raw_bucket == y_bucket).sum().item()
            correct_fused_bucket += (fused_bucket == y_bucket).sum().item()
            total += y_bucket.numel()

            pred_gpu = torch.tensor(
                [demand_from_bucket(int(value)) for value in raw_bucket.cpu()],
                dtype=torch.float32,
                device=device,
            )
            fused_gpu = torch.tensor(
                [demand_from_bucket(int(value)) for value in fused_bucket.cpu()],
                dtype=torch.float32,
                device=device,
            )
            total_gpu_abs_err += torch.abs(pred_gpu - y_total_gpu).sum().item()
            arrival_abs_err += torch.abs(torch.expm1(mu) - torch.expm1(y_arrival)).sum().item()

            actual_large = y_total_gpu >= 128.0
            pred_large = pred_gpu >= 128.0
            correct_large += (actual_large & pred_large).sum().item()
            large_total += actual_large.sum().item()
            large_pred_total += pred_large.sum().item()

    return {
        "samples": float(total),
        "demand_bucket_accuracy": correct_bucket / max(1, total),
        "fused_bucket_accuracy": correct_fused_bucket / max(1, total),
        "total_gpu_mae": total_gpu_abs_err / max(1, total),
        "arrival_mae_min": arrival_abs_err / max(1, total),
        "large_gpu_recall": correct_large / max(1, large_total),
        "large_gpu_precision": correct_large / max(1, large_pred_total),
        "large_gpu_f1": (2.0 * correct_large) / max(1, large_total + large_pred_total),
        "large_gpu_samples": float(large_total),
    }


def train_epoch(
    model: LingjunTransformerPredictor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    ce_demand: nn.Module,
    bce_large: nn.Module,
    ce_model: nn.Module,
    device: torch.device,
    arrival_weight: float,
    demand_weight: float,
    large_weight: float,
    model_weight: float,
) -> float:
    model.train()
    total_loss = 0.0
    batches = 0
    for batch in loader:
        x_cont = batch["x_cont"].to(device)
        x_gpu = batch["x_gpu_level"].to(device)
        x_model = batch["x_model"].to(device)
        y_arrival = batch["y_arrival"].to(device)
        y_bucket = batch["y_demand_bucket"].to(device)
        y_large = batch["y_large_gpu"].to(device)
        y_model = batch["y_model"].to(device)

        optimizer.zero_grad()
        mu, logvar, demand_logits, large_logits, model_logits = model(x_cont, x_gpu, x_model)
        loss = (
            arrival_weight * gaussian_nll(mu, logvar, y_arrival)
            + demand_weight * ce_demand(demand_logits, y_bucket)
            + large_weight * bce_large(large_logits, y_large)
            + model_weight * ce_model(model_logits, y_model)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += float(loss.item())
        batches += 1
    return total_loss / max(1, batches)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("E:/Prism/alibaba-lingjun-dataset-2023"))
    parser.add_argument("--out", type=Path, default=Path("E:/Prism/ns3-prism/models/lingjun_predictor.pt"))
    parser.add_argument("--metrics-out", type=Path, default=Path("E:/Prism/ns3-prism/models/lingjun_predictor_metrics.json"))
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--final-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--arrival-weight", type=float, default=0.08)
    parser.add_argument("--demand-weight", type=float, default=1.4)
    parser.add_argument("--large-weight", type=float, default=0.5)
    parser.add_argument("--model-weight", type=float, default=0.15)
    parser.add_argument("--balanced", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--large-threshold", type=float, default=0.80)
    parser.add_argument("--gpu-only", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = torch.device(args.device)

    rows = load_feature_rows(args.dataset, gpu_only=args.gpu_only)
    encoders = build_encoders(rows)
    norm = compute_normalization(rows)
    dataset = LingjunSequenceDataset(rows, args.seq_len, encoders, norm)
    if len(dataset) < 100:
        raise RuntimeError(f"not enough training samples: {len(dataset)}")

    split = int(len(dataset) * (1.0 - args.val_fraction))
    train_indices = list(range(split))
    val_indices = list(range(split, len(dataset)))
    if args.balanced:
        train_sampler = WeightedRandomSampler(
            sampler_weights(dataset, train_indices),
            num_samples=len(train_indices),
            replacement=True,
        )
        train_loader = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size, sampler=train_sampler)
    else:
        train_loader = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size, shuffle=False)
    all_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = LingjunTransformerPredictor(
        num_gpu_levels=len(encoders.gpu_level_to_id),
        num_models=len(encoders.model_to_id),
    ).to(device)
    ce_demand = nn.CrossEntropyLoss(
        weight=demand_class_weights(dataset, train_indices).to(device) if args.balanced else None
    )
    large_count = sum(float(dataset[idx]["y_large_gpu"].item()) > 0.5 for idx in train_indices)
    non_large_count = max(1, len(train_indices) - large_count)
    pos_weight = torch.tensor([non_large_count / max(1, large_count)], dtype=torch.float32, device=device)
    bce_large = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ce_model = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score = -1.0
    best_state = None
    best_metrics: dict[str, float] = {}
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(
            model,
            train_loader,
            optimizer,
            ce_demand,
            bce_large,
            ce_model,
            device,
            args.arrival_weight,
            args.demand_weight,
            args.large_weight,
            args.model_weight,
        )
        metrics = evaluate(model, val_loader, device, args.large_threshold)
        score = (
            metrics["demand_bucket_accuracy"]
            + 0.25 * metrics["large_gpu_f1"]
            - 0.003 * metrics["total_gpu_mae"]
        )
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_metrics = metrics
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                "epoch={:03d} loss={:.4f} bucket_acc={:.4f} gpu_mae={:.2f} "
                "large_recall={:.4f} large_precision={:.4f} arrival_mae_min={:.2f}".format(
                    epoch,
                    loss,
                    metrics["demand_bucket_accuracy"],
                    metrics["total_gpu_mae"],
                    metrics["large_gpu_recall"],
                    metrics["large_gpu_precision"],
                    metrics["arrival_mae_min"],
                ),
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    if args.final_epochs > 0:
        final_optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.35, weight_decay=args.weight_decay)
        for epoch in range(1, args.final_epochs + 1):
            loss = train_epoch(
                model,
                all_loader,
                final_optimizer,
                ce_demand,
                bce_large,
                ce_model,
                device,
                args.arrival_weight,
                args.demand_weight,
                args.large_weight,
                args.model_weight,
            )
            if epoch == 1 or epoch == args.final_epochs:
                print(f"final_epoch={epoch:03d} loss={loss:.4f}", flush=True)

    all_eval_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    final_metrics = evaluate(model, all_eval_loader, device, args.large_threshold)
    metrics_payload = {
        "validation": best_metrics,
        "all_data_after_final_tune": final_metrics,
        "seq_len": args.seq_len,
        "epochs": args.epochs,
        "final_epochs": args.final_epochs,
        "balanced_training": args.balanced,
        "large_threshold": args.large_threshold,
        "gpu_only": args.gpu_only,
        "demand_buckets": list(GPU_DEMAND_BUCKETS),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_payload(model, encoders, norm, args.seq_len, metrics_payload), args.out)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"WROTE {args.out}")
    print(f"WROTE {args.metrics_out}")
    print(json.dumps(metrics_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
