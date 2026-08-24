#!/usr/bin/env python3
"""Build a PRISM NS-3 trace from the Alibaba Lingjun 2023 dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path


def parse_float(value: str | None, fallback: float = 0.0) -> float:
    if value in (None, ""):
        return fallback
    try:
        return float(value)
    except ValueError:
        return fallback


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    return None


def numeric_suffix(value: str) -> int:
    digits = "".join(ch for ch in value if ch.isdigit())
    return int(digits) if digits else 0


def load_topology(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["ip"]: row for row in csv.DictReader(handle)}


def load_workers(path: Path) -> tuple[dict[str, list[dict[str, str]]], dict[str, str]]:
    by_job: dict[str, list[dict[str, str]]] = defaultdict(list)
    master_host: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            job_name = row["job_name"]
            if row["replica_type"] == "worker":
                by_job[job_name].append(row)
            elif row["replica_type"] in {"master", "chief", "ps"} and job_name not in master_host:
                master_host[job_name] = row["host_ip"]
    return by_job, master_host


def load_feature_jobs(path: Path) -> list[dict[str, str]]:
    jobs: list[dict[str, str]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("has_gpu") != "True":
                continue
            if parse_float(row.get("run_time_min")) <= 0:
                continue
            if parse_float(row.get("worker_count")) <= 0 or parse_float(row.get("total_gpu")) <= 0:
                continue
            submit = parse_time(row.get("t_running")) or parse_time(row.get("t_submitted"))
            if submit is None:
                continue
            row["_event_time"] = submit.isoformat(sep=" ")
            jobs.append(row)
    return jobs


def choose_busiest_window(jobs: list[dict[str, str]], hours: float) -> tuple[datetime, datetime]:
    events = sorted(parse_time(row["_event_time"]) for row in jobs)
    events = [event for event in events if event is not None]
    if not events:
        raise RuntimeError("no timestamped GPU jobs found")
    best_start = events[0]
    best_count = -1
    right = 0
    window = timedelta(hours=hours)
    for left, start in enumerate(events):
        while right < len(events) and events[right] <= start + window:
            right += 1
        count = right - left
        if count > best_count:
            best_count = count
            best_start = start
    return best_start, best_start + window


def make_host_mapper(
    selected_jobs: list[dict[str, str]],
    workers_by_job: dict[str, list[dict[str, str]]],
    master_host: dict[str, str],
    topology: dict[str, dict[str, str]],
    host_count: int,
    leaf_count: int,
):
    hosts_per_leaf = host_count // leaf_count
    asw_values = sorted({row["ASW"] for row in topology.values()}, key=numeric_suffix)
    asw_to_leaf = {asw: idx % leaf_count for idx, asw in enumerate(asw_values)}
    next_slot = defaultdict(int)
    host_to_node: dict[str, int] = {}

    def map_host(host_ip: str) -> int:
        if host_ip in host_to_node:
            return host_to_node[host_ip]
        topo = topology.get(host_ip)
        if topo is None:
            node = len(host_to_node) % host_count
        else:
            leaf = asw_to_leaf[topo["ASW"]]
            slot = next_slot[leaf] % hosts_per_leaf
            next_slot[leaf] += 1
            node = leaf * hosts_per_leaf + slot
        host_to_node[host_ip] = node
        return node

    for job in selected_jobs:
        for worker in workers_by_job.get(job["job_name"], []):
            if worker["host_ip"] in topology:
                map_host(worker["host_ip"])
        if master_host.get(job["job_name"]) in topology:
            map_host(master_host[job["job_name"]])
    return map_host, host_to_node


def communication_rate_gbps(total_gpu: float, worker_count: float, model: str) -> float:
    model_l = (model or "").lower()
    model_factor = 1.0
    if any(name in model_l for name in ("gpt", "llama", "bert", "transformer")):
        model_factor = 1.35
    elif any(name in model_l for name in ("resnet", "vit", "cnn")):
        model_factor = 0.85
    gpu_term = math.sqrt(max(total_gpu, 1.0)) * 0.75
    fanout_term = math.log2(max(worker_count, 1.0) + 1.0) * 0.35
    return max(0.25, min(25.0, (gpu_term + fanout_term) * model_factor))


def priority_tos(priority: float, total_gpu: float, worker_count: float) -> int:
    if priority >= 8 or total_gpu <= 32 or worker_count <= 4:
        return 0xB8
    return 0


def build_trace(args: argparse.Namespace) -> None:
    data = args.dataset / "data"
    topology = load_topology(data / "topo.csv")
    workers_by_job, master_host = load_workers(data / "worker.csv")
    jobs = load_feature_jobs(data / "job_features.csv")

    usable = []
    for job in jobs:
        workers = [w for w in workers_by_job.get(job["job_name"], []) if w["host_ip"] in topology]
        if workers:
            usable.append(job)

    if args.window_start:
        window_start = parse_time(args.window_start)
        if window_start is None:
            raise RuntimeError(f"invalid --window-start: {args.window_start}")
        window_end = window_start + timedelta(hours=args.window_hours)
    else:
        window_start, window_end = choose_busiest_window(usable, args.window_hours)

    selected = []
    for job in sorted(usable, key=lambda row: parse_time(row["_event_time"])):
        event_time = parse_time(job["_event_time"])
        if event_time is None or not (window_start <= event_time <= window_end):
            continue
        selected.append(job)
        if args.max_jobs and len(selected) >= args.max_jobs:
            break

    if not selected:
        raise RuntimeError("no jobs selected for the requested window")

    map_host, host_to_node = make_host_mapper(
        selected, workers_by_job, master_host, topology, args.hosts, args.leafs
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    base_time = min(parse_time(job["_event_time"]) for job in selected)
    rows = []
    for job in selected:
        workers = [w for w in workers_by_job[job["job_name"]] if w["host_ip"] in topology]
        worker_nodes = [map_host(w["host_ip"]) for w in workers]
        dst_ip = master_host.get(job["job_name"])
        dst_node = map_host(dst_ip) if dst_ip in topology else worker_nodes[0]
        event_time = parse_time(job["_event_time"])
        run_min = parse_float(job.get("run_time_min"), 1.0)
        total_gpu = parse_float(job.get("total_gpu"), 1.0)
        worker_count = max(1, int(round(parse_float(job.get("worker_count"), len(worker_nodes)))))
        rate = communication_rate_gbps(total_gpu, worker_count, job.get("model", ""))
        intensity = max(1.0, total_gpu / max(rate, 0.1))
        rows.append(
            {
                "job_id": job["id"],
                "submit_sec": int((event_time - base_time).total_seconds()),
                "run_sec": max(1, int(run_min * 60)),
                "rate_gbps": f"{rate:.6f}",
                "tos": priority_tos(parse_float(job.get("priority"), 1.0), total_gpu, worker_count),
                "src_node": worker_nodes[0],
                "dst_node": dst_node,
                "num_workers": worker_count,
                "total_gpu": int(round(total_gpu)),
                "intensity": f"{intensity:.6f}",
                "worker_nodes": ";".join(str(node) for node in worker_nodes[:worker_count]),
                "model": job.get("model", "unknown"),
                "status": job.get("status", ""),
                "priority": job.get("priority", ""),
                "real_submit": event_time.isoformat(sep=" "),
                "real_run_min": f"{run_min:.3f}",
                "n_distinct_asw": job.get("n_distinct_asw", ""),
            }
        )

    fieldnames = [
        "job_id",
        "submit_sec",
        "run_sec",
        "rate_gbps",
        "tos",
        "src_node",
        "dst_node",
        "num_workers",
        "total_gpu",
        "intensity",
        "worker_nodes",
        "model",
        "status",
        "priority",
        "real_submit",
        "real_run_min",
        "n_distinct_asw",
    ]
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "dataset": str(args.dataset),
        "output": str(args.out),
        "jobs": len(rows),
        "host_count": args.hosts,
        "leaf_count": args.leafs,
        "window_start": window_start.isoformat(sep=" "),
        "window_end": window_end.isoformat(sep=" "),
        "mapped_hosts": len(host_to_node),
        "total_gpu": sum(int(row["total_gpu"]) for row in rows),
        "mean_rate_gbps": sum(float(row["rate_gbps"]) for row in rows) / len(rows),
        "max_submit_sec": max(int(row["submit_sec"]) for row in rows),
        "max_run_sec": max(int(row["run_sec"]) for row in rows),
    }
    with args.out.with_suffix(".meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    print(json.dumps(meta, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("E:/Prism/alibaba-lingjun-dataset-2023"))
    parser.add_argument("--out", type=Path, default=Path("E:/Prism/ns3-prism/traces/lingjun_busiest_80.csv"))
    parser.add_argument("--hosts", type=int, default=128)
    parser.add_argument("--leafs", type=int, default=16)
    parser.add_argument("--window-hours", type=float, default=6.0)
    parser.add_argument("--window-start", default="")
    parser.add_argument("--max-jobs", type=int, default=80)
    args = parser.parse_args()
    if args.hosts <= 0 or args.leafs <= 0 or args.hosts % args.leafs != 0:
        raise SystemExit("--hosts must be positive and divisible by --leafs")
    build_trace(args)


if __name__ == "__main__":
    main()
