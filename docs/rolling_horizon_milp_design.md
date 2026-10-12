# PRISM Rolling-Horizon MILP Design

## Objective

`RollingHorizonPRISM` is the deployable offline control path for the current
NS-3 simulator. It generates a causal schedule from visible trace events and
prediction fields, then NS-3 replays the committed decisions through
`ScheduleReplay`.

`MILPOracle` remains a small-scale clairvoyant upper bound. It may inspect the
full real trace slice and must not be described as an online scheduler.

`OraclePRISM` is a background experiment between these two points. It keeps the
PRISM rolling-horizon candidate and objective structure, but replaces predicted
synthetic jobs with real future jobs from the trace inside the configured
lookahead window. It is used to quantify the gap between learned predictions
and perfect future-arrival information under the same PRISM-style scheduler.

`FullOraclePRISM` keeps the same PRISM-style scheduler, but removes the
lookahead-window cutoff: at each arrival event, every later real trace job is
visible as an optional soft reservation. It is a stronger information-boundary
ablation than `OraclePRISM`, but it still commits only the current real arrival
and therefore is not a global offline optimum.

`GlobalOraclePRISM` is the offline upper-bound approximation for the current
PRISM candidate family. It loads the complete trace slice, builds PRISM-style
placement/root/start-time candidates for every job, and solves one joint MILP
before replay. The implementation uses GPU capacity as a hard constraint and
link pressure as a soft objective term, because the NS-3 replay models
oversubscription through packet-level contention rather than through MILP
infeasibility.

## Information Boundary

At each scheduling event, `RollingHorizonPRISM` may use:

- arrived real jobs and the waiting queue
- active GPU reservations and estimated link load
- current INA root usage estimates
- prediction fields already present in the trace

It must not inspect future real jobs directly. Prediction-derived synthetic jobs
are allowed only when the prediction has enough confidence and a valid positive
GPU-demand estimate.

`OraclePRISM` intentionally relaxes this boundary for a background experiment:
future real jobs inside the lookahead window are visible to the scheduler, but
they remain optional soft reservations and are not written to the final
schedule before their own arrival.

`FullOraclePRISM` relaxes the boundary further by making all later real jobs
visible, independent of the configured lookahead window. These jobs remain
optional soft reservations; the final schedule still contains one committed
real-job decision per arrival event.

`GlobalOraclePRISM` fully relaxes the causal boundary for an upper-bound study:
all loaded jobs are visible at once and all committed schedule rows are chosen
jointly. It is not deployable and should not be compared as an online policy.

## Prediction Handling

Predictions are soft guidance, not ground truth.

- Ignore predictions with missing or invalid GPU demand.
- Filter predictions by `confidence >= tau` and lookahead horizon.
- Model accepted predictions as optional synthetic jobs in the MILP.
- Synthetic jobs use `<= 1` assignment constraints, so the solver may skip them.
- Synthetic jobs are never written to the final schedule.

This prevents a poorly trained or uncalibrated predictor from forcing real jobs
to wait for phantom future demand.

## Objective

The candidate-reduced MILP maximizes confidence-weighted benefit minus costs:

```text
benefit(job, candidate)
- placement_cost
- routing_cost
- ina_cost
- delay_penalty * admission_delay
```

Real visible jobs are committed with equality assignment constraints. Synthetic
predicted jobs are optional soft reservations. The `--delay-penalty` parameter
controls how strongly the scheduler avoids delaying currently visible jobs.

The implementation commits only the current real arrival at each rolling
horizon event. Other visible jobs are re-optimized when their own event is
processed, so stale future decisions cannot reserve capacity after later
arrivals change the active state.

Candidate generation checks GPU feasibility over the whole candidate interval,
not only at the candidate start time. The checked points include the candidate
start and all overlapping active job start/end boundaries. This prevents a
candidate from starting on an apparently free host and later colliding with an
already committed delayed job.

## Replay Path

The workflow is:

```text
predictive trace
  -> rolling_horizon_scheduler.py
  -> schedule.csv
  -> prism-macrobenchmark --mode=ScheduleReplay --schedule=<path>
  -> summary.csv / jobs.csv / REPORT.md
```

`ScheduleReplay` enforces worker placement, INA root, priority/TOS, effective
start time, and recorded decision labels. It does not re-optimize policy
decisions during NS-3 replay.

## Current Modeling Boundaries

- INA root slot/SRAM capacity is represented as a cost term, not a hard
  per-switch slot constraint.
- Routing is root-directed using NS-3 global routing, not explicit per-flow
  static route installation.
- INA is modeled with root packet sinks plus synthetic downlink broadcast, not a
  custom packet-level aggregation application.
- `CruxLite` is intentionally non-predictive in the NS-3 baseline path. It uses
  intensity-aware priority and least-loaded spine/leaf root selection, but it
  does not enter PRISM's prediction-aware candidate optimization branch.
