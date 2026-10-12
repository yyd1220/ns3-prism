# PRISM NS-3 Simulator

This directory contains the NS-3 implementation scaffold for PRISM.  It is
designed to be used with the `simmoe_retrans-master` NS-3 tree in this
workspace, but the core simulation file is a normal NS-3 scratch program and
can be copied into any compatible NS-3 tree.

## What Is Implemented

- Trace-driven DLT job replay using PRISM's CSV schema:
  `job_id,submit_sec,run_sec,rate_gbps,tos,src_node,dst_node`.
- A three-layer PRISM data-plane abstraction with hosts, leaf switches, and
  spine switches.
- Baseline mode:
  workers send UDP gradient traffic to a parameter-server host, with default
  best-effort TOS.
- PRISM mode:
  the controller derives a locality-aware worker placement, chooses an INA root
  on a leaf or spine switch, sets TOS/DSCP priority, and sends worker traffic to
  the selected root switch.
- Confidence-aware predictive scheduling:
  Transformer-derived `confidence`, predicted arrival interval, predicted GPU
  demand, and confidence-interval fields are consumed by PRISM/CruxLite. High
  confidence jobs use proactive placement/routing/priority decisions; low
  confidence jobs fall back to reactive greedy placement.
- GPU-capacity-aware admission:
  each host has `--gpusPerHost` GPUs, active jobs reserve GPUs until the
  simulated all-reduce exchange completes, and infeasible arrivals are delayed
  to the next bounded resource-release event.
- INA behavior:
  worker gradients are sent to the selected aggregation root, an aggregation
  processing delay is modeled, and an aggregated downlink phase broadcasts the
  reduced result back to the workers.
- Strict-priority approximation through NS-3 `PfifoFastQueueDisc`, which uses
  the IPv4 TOS field.
- Priority compression from continuous GPU-intensity/confidence scores into a
  bounded number of DSCP/TOS levels.
- Per-job packet sinks on INA root switches or parameter-server hosts, plus
  downlink sinks on workers when INA downlink is enabled.
- FlowMonitor output, per-job delivery/JCT/downlink statistics, DSCP counts,
  and queue-disc drop statistics.
- Bounded simulation time via `--simLimit` and `--maxJobs`, so failed
  configurations do not wait forever.

The implementation intentionally follows the style of
`simmoe_retrans-master`: a C++ NS-3 simulation entry point with command-line
arguments and text logs, rather than a Python script pretending to run NS-3.

## Files

- `scratch/prism-macrobenchmark.cc`: self-contained NS-3 scratch program.
- `traces/sample_prism_trace.csv`: small smoke-test trace.
- `tools/install_into_ns3.py`: copies the scratch program into an NS-3 tree.
- `tools/build_lingjun_trace.py`: derives PRISM NS-3 traces from the Alibaba
  Lingjun 2023 dataset.
- `tools/add_transformer_predictions.py`: appends Transformer prediction,
  confidence, and confidence-interval fields to an NS-3 trace.
- `tools/schedule_common.py`: shared trace, topology, candidate, and schedule
  validation utilities for offline schedulers.
- `tools/rolling_horizon_scheduler.py`: causally generates a
  `RollingHorizonPRISM` schedule event by event using Gurobi.
- `tools/oracle_prism_scheduler.py`: generates an `OraclePRISM` background
  schedule using real future jobs inside the PRISM lookahead window instead of
  prediction-derived jobs.
- `tools/global_oracle_prism_scheduler.py`: generates a full-trace
  `GlobalOraclePRISM` upper-bound approximation by jointly scheduling all
  loaded jobs with a candidate-reduced MILP.
- `tools/gurobi_milp_oracle.py`: generates a small-scale clairvoyant
  `MILPOracle` schedule for optimality-gap studies.
- `tools/schedule_schema.md`: documents the schedule CSV consumed by
  `ScheduleReplay`.
- `tools/run_experiments.py`: runs multiple PRISM/baseline policies and writes
  CSV plus Markdown reports.
- `run_prism.sh`: Linux/WSL helper for configure, build, and run.
- `AGENT_LOCAL_RUN_GUIDE.md`: local build and debugging notes.

## Quick Start In WSL/Linux

From the PRISM root:

```bash
cd /mnt/e/Prism/ns3-prism
python3 tools/install_into_ns3.py --ns3-root ../simmoe_retrans-master
cd ../simmoe_retrans-master
./ns3 configure --enable-examples --enable-tests
./ns3 build prism-macrobenchmark
./ns3 run "prism-macrobenchmark --trace=/mnt/e/Prism/ns3-prism/traces/sample_prism_trace.csv --mode=PRISM --maxJobs=8"
```

To replay the generated PRISM trace:

```bash
./ns3 run "prism-macrobenchmark --trace=/mnt/e/Prism/trace_prism.csv --mode=PRISM --maxJobs=50 --timeScale=0.001 --rateScale=0.01"
```

For baseline:

```bash
./ns3 run "prism-macrobenchmark --trace=/mnt/e/Prism/trace_baseline.csv --mode=Baseline --maxJobs=50 --timeScale=0.001 --rateScale=0.01"
```

## Quick Start In Native PowerShell

The simulator was also smoke-tested in the native Windows tree with the bundled
NS-3 wrapper:

```powershell
cd E:\Prism\ns3-prism
python tools\install_into_ns3.py --ns3-root ..\simmoe_retrans-master
cd ..\simmoe_retrans-master
python ns3 configure --enable-python-bindings --enable-examples --enable-tests --enable-modules "core;network;internet;point-to-point;applications;traffic-control;flow-monitor"
python ns3 build prism-macrobenchmark
python ns3 run "prism-macrobenchmark --trace=E:/Prism/ns3-prism/traces/sample_prism_trace.csv --mode=PRISM --maxJobs=6 --verbosePlan=true --simLimit=2"
python ns3 run "prism-macrobenchmark --trace=E:/Prism/ns3-prism/traces/sample_prism_trace.csv --mode=Baseline --maxJobs=6 --simLimit=2"
```

Do not insert a standalone `--` between the program name and arguments when
using this reference NS-3 wrapper; it is forwarded to the scratch program.

## Command-Line Arguments

- `--trace`: CSV trace path.
- `--mode`: `Baseline`, `FirstFit`, `Greedy`, `ECMP`, `RandomRouting`,
  `CruxLite`, `PRISM`, or `Trace`.
- `--hosts`: host count, default `64`.
- `--leafs`: leaf switch count, default `8`.
- `--spines`: spine switch count, default `4`.
- `--gpusPerHost`: GPU capacity per host, default `8`.
- `--hostRate`: host-leaf link rate, default `100Gbps`.
- `--spineRate`: leaf-spine link rate, default `10Gbps`.
- `--hostDelay`: host-leaf delay, default `1us`.
- `--spineDelay`: leaf-spine delay, default `1us`.
- `--queueDisc`: queue disc type, default `ns3::PfifoFastQueueDisc`.
- `--queueSize`: root queue size, default `10000p`.
- `--packetSize`: UDP payload size, default `1200` bytes.
- `--maxJobs`: maximum jobs loaded from the trace. `0` means all jobs.
- `--timeScale`: multiply submit and run time by this value.
- `--rateScale`: multiply traffic rates by this value.
- `--simLimit`: hard stop time in simulated seconds. `0` means derive from trace.
- `--stopSlack`: extra drain time after the final job stop.
- `--honorTraceTos`: in PRISM/Trace mode, use the trace TOS when nonzero.
- `--verbosePlan`: print PRISM placement/root decisions.
- `--confidenceThreshold`: confidence threshold `tau` for proactive PRISM
  decisions.
- `--proactiveLookaheadSec`: prediction horizon for trusting upcoming arrivals.
- `--alphaPlacement`, `--betaRouting`, `--gammaIna`: cost weights in
  `TotalCost = alpha * Cost_placement + beta * Cost_routing + gamma * Cost_INA`.
- `--epsilonLink`: base epsilon in
  `Weight(e) = epsilon + sum(I_k * f_k,e)`.
- `--enableDownlink`: enable the INA root-to-worker aggregated-result
  broadcast phase, default `true`.
- `--aggregationDelaySec`: simulated INA processing delay before downlink,
  default `0.0005`.
- `--aggregationRatio`: downlink duration ratio relative to uplink duration,
  default `0.1`.
- `--priorityLevels`: number of compressed priority levels, default `4`.

## Alibaba Lingjun Experiments

Build a trace from the busiest six-hour GPU-job window:

```powershell
python E:\Prism\ns3-prism\tools\build_lingjun_trace.py --dataset E:\Prism\alibaba-lingjun-dataset-2023 --out E:\Prism\ns3-prism\traces\lingjun_busiest_80.csv --hosts 128 --leafs 16 --window-hours 6 --max-jobs 80
```

Train the recommended GPU-only empirical predictor and append calibrated
prediction fields:

```powershell
python E:\Prism\ns3-prism\tools\train_empirical_predictor.py --dataset E:\Prism\alibaba-lingjun-dataset-2023 --out E:\Prism\ns3-prism\models\lingjun_empirical_predictor.json --metrics-out E:\Prism\ns3-prism\models\lingjun_empirical_predictor_metrics.json --gpu-only
python E:\Prism\ns3-prism\tools\add_empirical_predictions.py --dataset E:\Prism\alibaba-lingjun-dataset-2023 --model E:\Prism\ns3-prism\models\lingjun_empirical_predictor.json --input E:\Prism\ns3-prism\traces\lingjun_busiest_80.csv --output E:\Prism\ns3-prism\traces\lingjun_busiest_80_empirical_predictive.csv --causal-prefix --gpu-only
```

Prediction training must use the same GPU-only job stream as
`build_lingjun_trace.py`. The empirical predictor currently outperforms the
Transformer checkpoint on validation and on the selected 80-job trace. Details
are recorded in `docs/prediction_optimization.md`.

Run the standard policy comparison:

```powershell
python E:\Prism\ns3-prism\tools\run_experiments.py --skip-build --trace E:\Prism\ns3-prism\traces\lingjun_busiest_80_predictive.csv --out-dir E:\Prism\ns3-prism\results\lingjun_busiest_80_predictive --modes PRISM FirstFit Greedy ECMP RandomRouting CruxLite --hosts 128 --leafs 16 --spines 4 --host-rate 25Gbps --spine-rate 2Gbps --queue-size 2000p --packet-size 4096 --time-scale 0.0001 --rate-scale 0.08 --sim-limit 40 --stop-slack 0.5 --max-jobs 80 --timeout 240 --confidence-threshold 0.5 --proactive-lookahead-sec 60
```

Generate a causal rolling-horizon schedule and replay it:

```powershell
python E:\Prism\ns3-prism\tools\rolling_horizon_scheduler.py --trace E:\Prism\ns3-prism\traces\lingjun_busiest_80_predictive.csv --schedule-out E:\Prism\ns3-prism\results\rh_example\schedule.csv --metadata-out E:\Prism\ns3-prism\results\rh_example\solver_metadata.csv --hosts 128 --leafs 16 --spines 4 --max-jobs 10 --time-scale 0.0001 --rate-scale 0.08 --host-rate-gbps 25 --spine-rate-gbps 2 --horizon-sec 60 --time-limit-sec 5
cd E:\Prism\simmoe_retrans-master
python ns3 run "prism-macrobenchmark --trace=E:/Prism/ns3-prism/traces/lingjun_busiest_80_predictive.csv --mode=ScheduleReplay --schedule=E:/Prism/ns3-prism/results/rh_example/schedule.csv --hosts=128 --leafs=16 --spines=4 --maxJobs=10 --timeScale=0.0001 --rateScale=0.08 --simLimit=5 --hostRate=25Gbps --spineRate=2Gbps"
```

Generate a small-scale Gurobi oracle:

```powershell
python E:\Prism\ns3-prism\tools\gurobi_milp_oracle.py --trace E:\Prism\ns3-prism\traces\lingjun_busiest_80_predictive.csv --schedule-out E:\Prism\ns3-prism\results\oracle_example\schedule.csv --metadata-out E:\Prism\ns3-prism\results\oracle_example\solver_metadata.csv --hosts 128 --leafs 16 --spines 4 --max-jobs 10 --time-scale 0.0001 --rate-scale 0.08 --host-rate-gbps 25 --spine-rate-gbps 2 --time-limit-sec 30 --max-delay-sec 1
```

Run a mixed comparison including scheduler-generated schedules:

```powershell
python E:\Prism\ns3-prism\tools\run_experiments.py --skip-build --trace E:\Prism\ns3-prism\traces\lingjun_busiest_80_predictive.csv --out-dir E:\Prism\ns3-prism\results\rh_oracle_comparison --modes RollingHorizonPRISM MILPOracle PRISM FirstFit Greedy ECMP RandomRouting CruxLite --hosts 128 --leafs 16 --spines 4 --host-rate 25Gbps --spine-rate 2Gbps --queue-size 2000p --packet-size 4096 --time-scale 0.0001 --rate-scale 0.08 --sim-limit 10 --stop-slack 0.5 --max-jobs 10 --timeout 240 --confidence-threshold 0.5 --proactive-lookahead-sec 60 --scheduler-time-limit-sec 5 --oracle-time-limit-sec 30 --oracle-max-delay-sec 1
```

Run the OraclePRISM background comparison. `OraclePRISM` keeps the PRISM
lookahead window at 60 seconds but replaces prediction-derived synthetic jobs
with real future jobs from the trace. `FullOraclePRISM` removes that lookahead
cutoff and exposes every later real trace job as an optional soft reservation:

```powershell
python E:\Prism\ns3-prism\tools\run_experiments.py --skip-build --trace E:\Prism\ns3-prism\traces\lingjun_busiest_80_empirical_predictive.csv --out-dir E:\Prism\ns3-prism\results\lingjun_empirical_225m_80_tuned_with_full_oracle --modes FullOraclePRISM OraclePRISM RollingHorizonPRISM PRISM FirstFit Greedy ECMP RandomRouting CruxLite --hosts 128 --leafs 16 --spines 4 --host-rate 10Gbps --spine-rate 225Mbps --queue-size 100p --packet-size 32768 --time-scale 0.00005 --rate-scale 0.15 --sim-limit 20 --stop-slack 0.5 --max-jobs 80 --timeout 1200 --confidence-threshold 0.2 --proactive-lookahead-sec 60 --oracle-prism-lookahead-sec 60 --scheduler-time-limit-sec 5 --scheduler-delay-penalty 20
```

Oracle background full comparison result:

| Mode | Weighted Goodput | Improvement vs Best Baseline |
|---|---:|---:|
| GlobalOraclePRISM | 567.939687 | 12.91% |
| RollingHorizonPRISM | 562.494205 | 11.82% |
| OraclePRISM | 558.578255 | 11.05% |
| FullOraclePRISM | 557.732910 | 10.88% |
| PRISM | 539.684677 | 7.29% |
| CruxLite | 503.015784 | 0.00% |
| RandomRouting | 473.642282 | -5.84% |
| ECMP | 459.222528 | -8.71% |
| Greedy | 312.469946 | -37.88% |
| FirstFit | 197.154873 | -60.81% |

`GlobalOraclePRISM` is run separately because it only adds a new upper-bound
approximation and does not require rerunning unchanged baselines:

```powershell
python E:\Prism\ns3-prism\tools\run_experiments.py --skip-build --trace E:\Prism\ns3-prism\traces\lingjun_busiest_80_empirical_predictive.csv --out-dir E:\Prism\ns3-prism\results\lingjun_empirical_225m_80_global_oracle_active --modes GlobalOraclePRISM --hosts 128 --leafs 16 --spines 4 --host-rate 10Gbps --spine-rate 225Mbps --queue-size 100p --packet-size 32768 --time-scale 0.00005 --rate-scale 0.15 --sim-limit 20 --stop-slack 0.5 --max-jobs 80 --timeout 900 --confidence-threshold 0.2 --proactive-lookahead-sec 60 --global-oracle-time-limit-sec 120 --global-oracle-mip-gap 0.05 --global-oracle-max-delay-sec 20 --global-oracle-max-base-candidates 8 --global-oracle-max-start-options 16 --global-oracle-delay-penalty 20 --global-oracle-completion-penalty 0.01 --global-oracle-link-pressure-penalty 1
```

Run the constrained stress comparison with the recommended empirical
predictive trace:

```powershell
python E:\Prism\ns3-prism\tools\run_experiments.py --skip-build --trace E:\Prism\ns3-prism\traces\lingjun_busiest_80_empirical_predictive.csv --out-dir E:\Prism\ns3-prism\results\lingjun_empirical_225m_80_tuned --modes RollingHorizonPRISM PRISM FirstFit Greedy ECMP RandomRouting CruxLite --hosts 128 --leafs 16 --spines 4 --host-rate 10Gbps --spine-rate 225Mbps --queue-size 100p --packet-size 32768 --time-scale 0.00005 --rate-scale 0.15 --sim-limit 20 --stop-slack 0.5 --max-jobs 80 --timeout 600 --confidence-threshold 0.2 --proactive-lookahead-sec 60 --scheduler-time-limit-sec 5 --scheduler-delay-penalty 20
```

Final Lingjun 225Mbps / 80-job empirical-predictor weighted-goodput result:

| Mode | Weighted Goodput | Improvement vs Best Baseline |
|---|---:|---:|
| RollingHorizonPRISM | 562.494205 | 11.82% |
| OraclePRISM | 558.578255 | 11.05% |
| PRISM | 539.684677 | 7.29% |
| FirstFit | 197.154873 | -60.81% |
| Greedy | 312.469946 | -37.88% |
| ECMP | 459.222528 | -8.71% |
| RandomRouting | 473.642282 | -5.84% |
| CruxLite | 503.015784 | 0.00% |

The best baseline in this run is `CruxLite`.

The earlier predictive-trace checkpoint remains tagged as
`baseline-lingjun-225m-80-final` for historical comparison.

Each run writes raw logs, `summary.csv`, `jobs.csv`, and `REPORT.md` under its
result directory.

## Notes On Fidelity

This is a packet-level NS-3 data-plane implementation, but it remains a
behavioral PRISM simulator:

- INA is modeled by terminating worker gradient traffic at a switch-hosted
  `PacketSink`, representing the aggregation root, followed by a synthetic
  downlink broadcast of the aggregated result.
- Explicit routing is represented by selecting the destination interface of the
  chosen root switch, forcing traffic toward the selected leaf or spine root.
- The current implementation embeds the PRISM planning logic inside the NS-3
  scratch program for deterministic offline replay. The JSON/ZMQ schema in the
  root design documents remains the target online split-control-plane
  interface and can replace the embedded planner later.
