#!/usr/bin/env python3
"""Build a full-trace clairvoyant GlobalOraclePRISM schedule.

GlobalOraclePRISM is an offline upper-bound approximation for the PRISM
candidate family.  Unlike OraclePRISM and FullOraclePRISM, it does not commit
one arrival at a time.  It loads the complete trace slice, builds a reduced set
of PRISM-style placement/root/start-time candidates for every job, and solves a
single global MILP before NS-3 replays the resulting schedule.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from schedule_common import (
    Job,
    ScheduleEntry,
    SchedulerConfig,
    SchedulerState,
    clone_entry,
    generate_candidates,
    gpu_per_worker,
    leaf_of_host,
    load_jobs,
    priority_tos,
    validate_schedule,
    write_schedule,
    write_solver_metadata,
)


@dataclass(frozen=True)
class Candidate:
    index: int
    job: Job
    entry: ScheduleEntry


def entry_end(entry: ScheduleEntry, job: Job, config: SchedulerConfig) -> float:
    return entry.effective_start_sec + job.run_sec + config.aggregation_delay_sec + job.run_sec * max(0.0, config.aggregation_ratio)


def status_name(gp: object, status: int) -> str:
    for name in ("OPTIMAL", "TIME_LIMIT", "INFEASIBLE", "INF_OR_UNBD", "SUBOPTIMAL"):
        if getattr(gp.GRB, name, None) == status:
            return name
    return str(status)


def base_entries(job: Job, config: SchedulerConfig, max_base_candidates: int) -> list[ScheduleEntry]:
    state = SchedulerState(current_time_sec=job.submit_sec, active_entries=(), active_jobs=())
    entries = generate_candidates(job, state, config)
    if not entries:
        entries = generate_candidates(job, SchedulerState(current_time_sec=0.0), config)
    return entries[:max_base_candidates]


def active_aware_base_entries(jobs: list[Job], config: SchedulerConfig, max_base_candidates: int) -> dict[int, list[ScheduleEntry]]:
    active_entries: list[ScheduleEntry] = []
    active_jobs: list[Job] = []
    result: dict[int, list[ScheduleEntry]] = {}
    for job in jobs:
        jobs_by_id = {active.job_id: active for active in active_jobs}
        active_entries = [
            entry
            for entry in active_entries
            if entry.job_id in jobs_by_id and entry_end(entry, jobs_by_id[entry.job_id], config) > job.submit_sec
        ]
        active_ids = {entry.job_id for entry in active_entries}
        active_jobs = [active for active in active_jobs if active.job_id in active_ids]
        state = SchedulerState(current_time_sec=job.submit_sec, active_entries=tuple(active_entries), active_jobs=tuple(active_jobs))
        entries = generate_candidates(job, state, config)[:max_base_candidates]
        result[job.job_id] = entries
        if entries:
            active_entries.append(entries[0])
            active_jobs.append(job)
    return result


def start_options(job: Job, jobs: list[Job], config: SchedulerConfig, max_delay_sec: float, max_start_options: int) -> list[float]:
    horizon = job.submit_sec + max_delay_sec
    options = {job.submit_sec}
    for other in jobs:
        if job.submit_sec <= other.submit_sec <= horizon:
            options.add(other.submit_sec)
        finish = other.submit_sec + other.run_sec + config.aggregation_delay_sec + other.run_sec * max(0.0, config.aggregation_ratio)
        if job.submit_sec <= finish <= horizon:
            options.add(finish)
    ordered = sorted(options)
    if max_start_options > 0 and len(ordered) > max_start_options:
        sampled = {ordered[0], ordered[-1]}
        if max_start_options > 2:
            span = len(ordered) - 1
            for idx in range(max_start_options - 2):
                sampled.add(ordered[round((idx + 1) * span / (max_start_options - 1))])
        ordered = sorted(sampled)
    return ordered


def build_candidates(jobs: list[Job], config: SchedulerConfig, args: argparse.Namespace) -> list[Candidate]:
    candidates: list[Candidate] = []
    idx = 0
    priority = max(0, config.priority_levels - 1)
    active_bases = active_aware_base_entries(jobs, config, args.global_oracle_max_base_candidates)
    for job in jobs:
        bases: list[ScheduleEntry] = []
        seen_bases: set[tuple[tuple[int, ...], str, int]] = set()
        for entry in [*active_bases.get(job.job_id, []), *base_entries(job, config, args.global_oracle_max_base_candidates)]:
            key = (entry.worker_nodes, entry.ina_root_type, entry.ina_root_id)
            if key in seen_bases:
                continue
            seen_bases.add(key)
            bases.append(entry)
        for base in bases[: args.global_oracle_max_base_candidates]:
            for start in start_options(job, jobs, config, args.global_oracle_max_delay_sec, args.global_oracle_max_start_options):
                delay = max(0.0, start - job.submit_sec)
                entry = clone_entry(
                    base,
                    effective_start_sec=start,
                    priority_level=priority,
                    tos=priority_tos(priority, config),
                    decision="GLOBAL_ORACLE_PRISM",
                    confidence=1.0,
                    admission_delay_sec=delay,
                    total_cost=base.total_cost + delay,
                )
                candidates.append(Candidate(idx, job, entry))
                idx += 1
    return candidates


def link_loads(candidate: Candidate, config: SchedulerConfig) -> dict[str, float]:
    workers = candidate.entry.worker_nodes
    per_worker = candidate.job.rate_gbps / max(1, len(workers))
    by_leaf: dict[int, int] = {}
    for worker in workers:
        leaf = leaf_of_host(worker, config)
        by_leaf[leaf] = by_leaf.get(leaf, 0) + 1
    loads: dict[str, float] = {}
    for leaf, count in by_leaf.items():
        loads[f"hostleaf:{leaf}"] = loads.get(f"hostleaf:{leaf}", 0.0) + per_worker * count
        if candidate.entry.ina_root_type == "spine":
            link = f"leafspine:{leaf}:{candidate.entry.ina_root_id}"
            loads[link] = loads.get(link, 0.0) + per_worker * count
    return loads


def solve_global_oracle(args: argparse.Namespace, gp: object) -> tuple[list[ScheduleEntry], dict[str, object]]:
    config = SchedulerConfig(
        hosts=args.hosts,
        leafs=args.leafs,
        spines=args.spines,
        gpus_per_host=args.gpus_per_host,
        priority_levels=args.priority_levels,
        confidence_threshold=0.0,
        proactive_lookahead_sec=args.proactive_lookahead_sec,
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
    candidates = build_candidates(jobs, config, args)
    if not candidates:
        raise RuntimeError("no GlobalOraclePRISM candidates generated")

    candidates_by_job: dict[int, list[Candidate]] = {}
    for cand in candidates:
        candidates_by_job.setdefault(cand.job.job_id, []).append(cand)
    missing = [job.job_id for job in jobs if job.job_id not in candidates_by_job]
    if missing:
        raise RuntimeError(f"no candidates for job ids: {missing[:8]}")

    model = gp.Model("global_oracle_prism")
    model.Params.TimeLimit = args.global_oracle_time_limit_sec
    model.Params.MIPGap = args.global_oracle_mip_gap
    model.Params.OutputFlag = 1 if args.verbose else 0

    z = {cand.index: model.addVar(vtype=gp.GRB.BINARY, name=f"z_{cand.job.job_id}_{cand.index}") for cand in candidates}
    for job in jobs:
        model.addConstr(gp.quicksum(z[cand.index] for cand in candidates_by_job[job.job_id]) == 1, name=f"assign_{job.job_id}")

    times = sorted(
        {cand.entry.effective_start_sec for cand in candidates}
        | {entry_end(cand.entry, cand.job, config) for cand in candidates}
    )
    for now in times:
        terms_by_host: dict[int, list[object]] = {}
        for cand in candidates:
            if not (cand.entry.effective_start_sec <= now < entry_end(cand.entry, cand.job, config)):
                continue
            gpw = gpu_per_worker(cand.job, config)
            worker_counts: dict[int, int] = {}
            for worker in cand.entry.worker_nodes:
                worker_counts[worker] = worker_counts.get(worker, 0) + 1
            for worker, count in worker_counts.items():
                terms_by_host.setdefault(worker, []).append(count * gpw * z[cand.index])
        for host, terms in terms_by_host.items():
            model.addConstr(gp.quicksum(terms) <= config.gpus_per_host, name=f"gpu_{host}_{now:.6f}")

    link_capacity: dict[str, float] = {}
    hosts_per_leaf = max(1, config.hosts // config.leafs)
    for leaf in range(config.leafs):
        link_capacity[f"hostleaf:{leaf}"] = config.host_rate_gbps * hosts_per_leaf
        for spine in range(config.spines):
            link_capacity[f"leafspine:{leaf}:{spine}"] = config.spine_rate_gbps
    candidate_link_loads = {cand.index: link_loads(cand, config) for cand in candidates}
    if args.global_oracle_hard_link_capacity:
        for now in times:
            for link, cap in link_capacity.items():
                terms = [
                    candidate_link_loads[cand.index][link] * z[cand.index]
                    for cand in candidates
                    if link in candidate_link_loads[cand.index]
                    and cand.entry.effective_start_sec <= now < entry_end(cand.entry, cand.job, config)
                ]
                if terms:
                    model.addConstr(gp.quicksum(terms) <= cap, name=f"link_{link}_{now:.6f}")

    objective_terms = []
    for cand in candidates:
        delay = cand.entry.admission_delay_sec
        completion = cand.entry.effective_start_sec + cand.job.run_sec
        weighted_completion = cand.job.intensity * completion
        link_pressure = sum(load / max(1e-9, link_capacity[link]) for link, load in candidate_link_loads[cand.index].items())
        penalty = (
            cand.entry.total_cost
            + args.global_oracle_delay_penalty * delay
            + args.global_oracle_completion_penalty * weighted_completion
            + args.global_oracle_link_pressure_penalty * link_pressure
        )
        objective_terms.append(-penalty * z[cand.index])
    model.setObjective(gp.quicksum(objective_terms), gp.GRB.MAXIMIZE)
    model.optimize()

    if model.SolCount == 0:
        raise RuntimeError(f"Gurobi produced no feasible GlobalOraclePRISM solution, status={status_name(gp, model.Status)}")

    selected = [cand.entry for cand in candidates if z[cand.index].X > 0.5]
    selected.sort(key=lambda entry: (entry.effective_start_sec, entry.job_id))
    validate_schedule(selected, jobs, config)
    metadata = {
        "mode": "GlobalOraclePRISM",
        "status": status_name(gp, model.Status),
        "runtime_sec": f"{model.Runtime:.6f}",
        "objective": f"{model.ObjVal:.6f}",
        "mip_gap": f"{model.MIPGap:.6f}" if model.SolCount else "",
        "jobs": len(jobs),
        "candidates": len(candidates),
        "time_points": len(times),
        "clairvoyant": "true",
        "global_joint_schedule": "true",
        "max_delay_sec": args.global_oracle_max_delay_sec,
        "max_base_candidates": args.global_oracle_max_base_candidates,
        "max_start_options": args.global_oracle_max_start_options,
        "hard_link_capacity": "true" if args.global_oracle_hard_link_capacity else "false",
    }
    return selected, metadata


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
    parser.add_argument("--proactive-lookahead-sec", type=float, default=60.0)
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
    parser.add_argument("--global-oracle-time-limit-sec", type=float, default=120.0)
    parser.add_argument("--global-oracle-mip-gap", type=float, default=0.05)
    parser.add_argument("--global-oracle-max-delay-sec", type=float, default=1.0)
    parser.add_argument("--global-oracle-max-base-candidates", type=int, default=10)
    parser.add_argument("--global-oracle-max-start-options", type=int, default=16)
    parser.add_argument("--global-oracle-delay-penalty", type=float, default=20.0)
    parser.add_argument("--global-oracle-completion-penalty", type=float, default=0.01)
    parser.add_argument("--global-oracle-link-pressure-penalty", type=float, default=1.0)
    parser.add_argument("--global-oracle-hard-link-capacity", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    try:
        import gurobipy as gp
    except Exception as exc:
        print(f"ERROR: gurobipy is not importable: {exc}", file=sys.stderr)
        return 2

    try:
        entries, metadata = solve_global_oracle(args, gp)
    except Exception as exc:
        print(f"ERROR: GlobalOraclePRISM failed: {exc}", file=sys.stderr)
        return 1

    write_schedule(args.schedule_out, entries)
    write_solver_metadata(args.metadata_out, [metadata])
    print(f"WROTE {args.schedule_out}")
    print(f"WROTE {args.metadata_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
