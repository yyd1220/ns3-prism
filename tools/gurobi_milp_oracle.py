#!/usr/bin/env python3
"""Build a small-scale clairvoyant MILP oracle schedule for PRISM."""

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
    leaf_of_host,
    load_jobs,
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


def future_start_options(job: Job, jobs: list[Job], config: SchedulerConfig, max_delay_sec: float) -> list[float]:
    options = {job.submit_sec}
    horizon = job.submit_sec + max_delay_sec
    for other in jobs:
        if job.submit_sec <= other.submit_sec <= horizon:
            options.add(other.submit_sec)
        finish = other.submit_sec + other.run_sec + config.aggregation_delay_sec + other.run_sec * max(0.0, config.aggregation_ratio)
        if job.submit_sec <= finish <= horizon:
            options.add(finish)
    return sorted(options)


def build_candidates(jobs: list[Job], config: SchedulerConfig, max_delay_sec: float) -> list[Candidate]:
    candidates: list[Candidate] = []
    idx = 0
    empty_state = SchedulerState(current_time_sec=0.0)
    for job in jobs:
        state = SchedulerState(current_time_sec=job.submit_sec, active_entries=(), active_jobs=())
        base_entries = generate_candidates(job, state, config)
        if not base_entries:
            base_entries = generate_candidates(job, empty_state, config)
        for base in base_entries[:12]:
            for start in future_start_options(job, jobs, config, max_delay_sec):
                delay = max(0.0, start - job.submit_sec)
                entry = clone_entry(
                    base,
                    effective_start_sec=start,
                    decision="MILP_ORACLE",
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


def status_name(gp: object, status: int) -> str:
    for name in ("OPTIMAL", "TIME_LIMIT", "INFEASIBLE", "INF_OR_UNBD", "SUBOPTIMAL"):
        if getattr(gp.GRB, name, None) == status:
            return name
    return str(status)


def solve_oracle(args: argparse.Namespace, gp: object) -> tuple[list[ScheduleEntry], dict[str, object]]:
    config = SchedulerConfig(
        hosts=args.hosts,
        leafs=args.leafs,
        spines=args.spines,
        gpus_per_host=args.gpus_per_host,
        priority_levels=args.priority_levels,
        confidence_threshold=args.confidence_threshold,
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
    candidates = build_candidates(jobs, config, args.max_delay_sec)
    if not candidates:
        raise RuntimeError("no candidates generated")

    model = gp.Model("prism_milp_oracle")
    model.Params.TimeLimit = args.time_limit_sec
    model.Params.MIPGap = args.mip_gap
    model.Params.OutputFlag = 1 if args.verbose else 0

    z = {cand.index: model.addVar(vtype=gp.GRB.BINARY, name=f"z_{cand.job.job_id}_{cand.index}") for cand in candidates}
    candidates_by_job: dict[int, list[Candidate]] = {}
    for cand in candidates:
        candidates_by_job.setdefault(cand.job.job_id, []).append(cand)
    for job in jobs:
        model.addConstr(gp.quicksum(z[cand.index] for cand in candidates_by_job[job.job_id]) == 1, name=f"assign_{job.job_id}")

    times = sorted(
        {cand.entry.effective_start_sec for cand in candidates}
        | {entry_end(cand.entry, cand.job, config) for cand in candidates}
    )
    hosts = range(config.hosts)
    for now in times:
        for host in hosts:
            terms = []
            for cand in candidates:
                if cand.entry.effective_start_sec <= now < entry_end(cand.entry, cand.job, config):
                    count = sum(1 for worker in cand.entry.worker_nodes if worker == host)
                    if count:
                        gpw = max(1, min(config.gpus_per_host, -(-cand.job.total_gpu // max(1, cand.job.num_workers))))
                        terms.append(count * gpw * z[cand.index])
            if terms:
                model.addConstr(gp.quicksum(terms) <= config.gpus_per_host, name=f"gpu_{host}_{now:.6f}")

    link_capacity: dict[str, float] = {}
    hosts_per_leaf = max(1, config.hosts // config.leafs)
    for leaf in range(config.leafs):
        link_capacity[f"hostleaf:{leaf}"] = config.host_rate_gbps * hosts_per_leaf
        for spine in range(config.spines):
            link_capacity[f"leafspine:{leaf}:{spine}"] = config.spine_rate_gbps
    candidate_link_loads = {cand.index: link_loads(cand, config) for cand in candidates}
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
        benefit = cand.job.intensity * cand.job.rate_gbps * cand.job.run_sec
        penalty = cand.entry.total_cost + args.delay_penalty * cand.entry.admission_delay_sec
        objective_terms.append((benefit - penalty) * z[cand.index])
    model.setObjective(gp.quicksum(objective_terms), gp.GRB.MAXIMIZE)
    model.optimize()

    if model.SolCount == 0:
        raise RuntimeError(f"Gurobi produced no feasible oracle solution, status={status_name(gp, model.Status)}")

    selected: list[ScheduleEntry] = []
    for cand in candidates:
        if z[cand.index].X > 0.5:
            selected.append(cand.entry)
    selected.sort(key=lambda entry: (entry.effective_start_sec, entry.job_id))
    validate_schedule(selected, jobs, config)
    metadata = {
        "mode": "MILPOracle",
        "status": status_name(gp, model.Status),
        "runtime_sec": f"{model.Runtime:.6f}",
        "objective": f"{model.ObjVal:.6f}",
        "mip_gap": f"{model.MIPGap:.6f}" if model.SolCount else "",
        "jobs": len(jobs),
        "candidates": len(candidates),
        "clairvoyant": "true",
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
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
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
    parser.add_argument("--max-delay-sec", type=float, default=600.0)
    parser.add_argument("--delay-penalty", type=float, default=0.05)
    parser.add_argument("--time-limit-sec", type=float, default=30.0)
    parser.add_argument("--mip-gap", type=float, default=0.02)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    try:
        import gurobipy as gp
    except Exception as exc:
        print(f"ERROR: gurobipy is not importable: {exc}", file=sys.stderr)
        return 2

    try:
        entries, metadata = solve_oracle(args, gp)
    except Exception as exc:
        print(f"ERROR: MILP oracle failed: {exc}", file=sys.stderr)
        return 1

    write_schedule(args.schedule_out, entries)
    write_solver_metadata(args.metadata_out, [metadata])
    print(f"WROTE {args.schedule_out}")
    print(f"WROTE {args.metadata_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
