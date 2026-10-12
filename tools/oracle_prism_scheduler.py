#!/usr/bin/env python3
"""Generate a clairvoyant PRISM-style schedule using real future jobs.

OraclePRISM is a background experiment: it keeps PRISM's candidate-reduced
placement/root/priority optimization, but replaces predicted synthetic jobs
with real future jobs from the trace. It is not a globally optimal MILP oracle;
only the current real arrival is committed at each event.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from rolling_horizon_scheduler import fallback_entry, schedule_end, solve_visible
from schedule_common import (
    Job,
    ScheduleEntry,
    SchedulerConfig,
    clone_entry,
    load_jobs,
    validate_schedule,
    write_schedule,
    write_solver_metadata,
)


def oracle_future_jobs(
    jobs: list[Job],
    current_index: int,
    current_time: float,
    config: SchedulerConfig,
    max_future_jobs: int,
    full_future: bool,
) -> list[Job]:
    horizon = current_time + config.proactive_lookahead_sec
    selected: list[Job] = []
    for future in jobs[current_index + 1 :]:
        if not full_future and future.submit_sec > horizon:
            break
        selected.append(
            replace(
                future,
                job_id=-(current_index + 1_000_000 + len(selected)),
                confidence=1.0,
                predicted_delta_sec=0.0,
                predicted_total_gpu=future.total_gpu,
                predicted_gpu_bucket=0,
            )
        )
        if max_future_jobs > 0 and len(selected) >= max_future_jobs:
            break
    return selected


def generate_schedule(args: argparse.Namespace, gp: object) -> tuple[list[ScheduleEntry], list[dict[str, object]], SchedulerConfig, list[Job]]:
    mode_name = "FullOraclePRISM" if args.full_future else "OraclePRISM"
    decision_label = "FULL_ORACLE_PRISM" if args.full_future else "ORACLE_PRISM"
    config = SchedulerConfig(
        hosts=args.hosts,
        leafs=args.leafs,
        spines=args.spines,
        gpus_per_host=args.gpus_per_host,
        priority_levels=args.priority_levels,
        confidence_threshold=0.0,
        proactive_lookahead_sec=args.horizon_sec * args.time_scale,
        alpha_placement=args.alpha_placement,
        beta_routing=args.beta_routing,
        gamma_ina=args.gamma_ina,
        epsilon_link=args.epsilon_link,
        aggregation_delay_sec=args.aggregation_delay_sec,
        aggregation_ratio=args.aggregation_ratio,
        host_rate_gbps=args.host_rate_gbps,
        spine_rate_gbps=args.spine_rate_gbps,
        time_scale=args.time_scale,
        rate_scale=args.rate_scale,
    )
    jobs = load_jobs(args.trace, args.max_jobs, config)
    waiting: list[Job] = []
    active_entries: list[ScheduleEntry] = []
    active_jobs: list[Job] = []
    committed: list[ScheduleEntry] = []
    metadata_rows: list[dict[str, object]] = []

    for index, job in enumerate(jobs):
        current_time = job.submit_sec
        active_jobs_by_id = {active.job_id: active for active in active_jobs}
        active_entries = [
            entry
            for entry in active_entries
            if entry.job_id in active_jobs_by_id and schedule_end(entry, active_jobs_by_id[entry.job_id], config) > current_time
        ]
        active_ids = {entry.job_id for entry in active_entries}
        active_jobs = [active for active in active_jobs if active.job_id in active_ids]
        waiting.append(job)

        future_jobs = oracle_future_jobs(jobs, index, current_time, config, args.max_future_jobs, args.full_future)
        visible_jobs = list(waiting)
        solve_jobs = visible_jobs + future_jobs
        future_ids = {future.job_id for future in future_jobs}

        selected, meta = solve_visible(
            gp,
            solve_jobs,
            future_ids,
            active_entries,
            active_jobs,
            current_time,
            config,
            args.time_limit_sec,
            args.mip_gap,
            args.delay_penalty,
            args.verbose,
        )
        if not selected and future_jobs:
            selected, meta = solve_visible(
                gp,
                visible_jobs,
                set(),
                active_entries,
                active_jobs,
                current_time,
                config,
                args.time_limit_sec,
                args.mip_gap,
                args.delay_penalty,
                args.verbose,
            )
            meta["retry_without_oracle_future"] = "true"

        selected_by_id = {entry.job_id: entry for entry in selected}
        if job.job_id not in selected_by_id:
            selected_by_id[job.job_id] = fallback_entry(job, active_entries, active_jobs, current_time, config)
            meta["fallback_used"] = "true"

        entry = selected_by_id[job.job_id]
        committed_entry = clone_entry(
            entry,
            decision=decision_label,
            confidence=1.0,
            admission_delay_sec=max(0.0, entry.effective_start_sec - job.submit_sec),
        )
        committed.append(committed_entry)
        active_entries.append(committed_entry)
        active_jobs.append(job)
        waiting.remove(job)

        metadata_rows.append(
            {
                "mode": mode_name,
                "event_time_sec": f"{current_time:.6f}",
                "visible_waiting_jobs": len(visible_jobs),
                "oracle_future_jobs": len(future_jobs),
                "full_future": "true" if args.full_future else "false",
                "used_future_real_jobs": "true",
                "committed_jobs": 1,
                **meta,
            }
        )

    committed.sort(key=lambda entry: (entry.effective_start_sec, entry.job_id))
    validate_schedule(committed, jobs, config)
    return committed, metadata_rows, config, jobs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--schedule-out", type=Path, required=True)
    parser.add_argument("--metadata-out", type=Path, required=True)
    parser.add_argument("--hosts", type=int, default=128)
    parser.add_argument("--leafs", type=int, default=16)
    parser.add_argument("--spines", type=int, default=4)
    parser.add_argument("--gpus-per-host", type=int, default=8)
    parser.add_argument("--priority-levels", type=int, default=4)
    parser.add_argument("--confidence-threshold", type=float, default=0.0)
    parser.add_argument("--horizon-sec", type=float, default=60.0)
    parser.add_argument("--max-future-jobs", type=int, default=0)
    parser.add_argument("--full-future", action="store_true")
    parser.add_argument("--alpha-placement", type=float, default=1.0)
    parser.add_argument("--beta-routing", type=float, default=1.0)
    parser.add_argument("--gamma-ina", type=float, default=0.5)
    parser.add_argument("--epsilon-link", type=float, default=0.001)
    parser.add_argument("--aggregation-delay-sec", type=float, default=0.0005)
    parser.add_argument("--aggregation-ratio", type=float, default=0.1)
    parser.add_argument("--host-rate-gbps", type=float, default=100.0)
    parser.add_argument("--spine-rate-gbps", type=float, default=100.0)
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--rate-scale", type=float, default=1.0)
    parser.add_argument("--max-jobs", type=int, default=0)
    parser.add_argument("--time-limit-sec", type=float, default=5.0)
    parser.add_argument("--mip-gap", type=float, default=0.05)
    parser.add_argument("--delay-penalty", type=float, default=10.0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    try:
        import gurobipy as gp
    except Exception as exc:
        print(f"ERROR: gurobipy is not importable: {exc}", file=sys.stderr)
        return 2

    try:
        entries, metadata_rows, _config, _jobs = generate_schedule(args, gp)
    except Exception as exc:
        print(f"ERROR: OraclePRISM scheduler failed: {exc}", file=sys.stderr)
        return 1

    write_schedule(args.schedule_out, entries)
    write_solver_metadata(args.metadata_out, metadata_rows)
    print(f"WROTE {args.schedule_out}")
    print(f"WROTE {args.metadata_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
