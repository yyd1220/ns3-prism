# PRISM Offline Schedule Schema

The offline schedulers write a committed decision log consumed by
`prism-macrobenchmark --mode=ScheduleReplay --schedule=<path>`.

For `RollingHorizonPRISM`, this file is generated causally by simulating job
arrivals and resource releases. It is not a clairvoyant global plan. Future
real jobs may not affect a row before their submit time except through
prediction-derived synthetic jobs.

## Columns

| Column | Type | Meaning |
|---|---|---|
| `job_id` | integer | Real trace job identifier. |
| `action` | string | `DEPLOY` or `DELAY`; current NS-3 replay executes deployed rows. |
| `effective_start_sec` | float | Scaled simulation time at which traffic starts. |
| `worker_nodes` | string | Semicolon-separated host IDs, length must equal the job worker count. |
| `ina_root_type` | string | `leaf`, `spine`, or `host`. |
| `ina_root_id` | integer | ID within the root type namespace. |
| `priority_level` | integer | Compressed priority class in `[0, priorityLevels)`. |
| `tos` | integer | IPv4 TOS/DSCP byte used by NS-3 traffic generators. |
| `decision` | string | Decision label such as `RH_PROACTIVE`, `RH_REACTIVE_FALLBACK`, `RH_FALLBACK`, `ORACLE_PRISM`, `FULL_ORACLE_PRISM`, `GLOBAL_ORACLE_PRISM`, or `MILP_ORACLE`. |
| `confidence` | float | Prediction confidence visible when the decision was made. |
| `placement_cost` | float | Placement fragmentation cost used by the scheduler. |
| `routing_cost` | float | Link contention cost used by the scheduler. |
| `ina_cost` | float | INA root scarcity cost used by the scheduler. |
| `total_cost` | float | Weighted total cost. |
| `admission_delay_sec` | float | `effective_start_sec - submit_sec`, after time scaling. |

## Mode Semantics

- `RollingHorizonPRISM`: causal offline decision log generated event by event.
- `OraclePRISM`: clairvoyant PRISM-style background experiment.  It uses real
  future jobs inside the configured lookahead window as optional soft
  reservations, but commits only the current real arrival at each event.
- `FullOraclePRISM`: full-future PRISM-style background experiment.  It uses
  every later real trace job as an optional soft reservation, without the
  configured lookahead-window cutoff, but still commits only the current real
  arrival at each event.
- `GlobalOraclePRISM`: full-trace offline PRISM-style upper-bound
  approximation. It jointly schedules all loaded jobs with a candidate-reduced
  MILP before replay.
- `MILPOracle`: small-scale clairvoyant upper bound; may use the full real
  trace slice and must not be presented as a deployable online scheduler.
- `ScheduleReplay`: NS-3 enforcement mode. It does not optimize; it only
  replays decisions from this schema.
