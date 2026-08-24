# PRISM NS-3 Local Run Guide

## 1. Project Shape

`ns3-prism` is not a standalone Python simulator.  It is a PRISM-specific NS-3
scratch simulation package.  The main implementation is:

- `scratch/prism-macrobenchmark.cc`

It should be copied into an NS-3 tree, then run with that tree's `./ns3` helper.
This mirrors the workflow used by `simmoe_retrans-master`.

## 2. Recommended Environment

Use WSL2 or Linux.  NS-3 is much more reliable there than in native
PowerShell/CMD.  From WSL, the workspace path is typically:

```bash
cd /mnt/e/Prism
```

## 3. Install Into The Reference NS-3 Tree

```bash
cd /mnt/e/Prism/ns3-prism
python3 tools/install_into_ns3.py --ns3-root ../simmoe_retrans-master
```

This copies:

```text
ns3-prism/scratch/prism-macrobenchmark.cc
```

to:

```text
simmoe_retrans-master/scratch/prism-macrobenchmark.cc
```

The source of truth remains under `ns3-prism`.

## 4. Build

```bash
cd /mnt/e/Prism/simmoe_retrans-master
./ns3 configure --enable-examples --enable-tests
./ns3 build prism-macrobenchmark
```

If `./ns3` is not executable, run:

```bash
chmod +x ./ns3
```

## 5. Smoke Test

Use the tiny bundled trace first:

```bash
./ns3 run "prism-macrobenchmark --trace=/mnt/e/Prism/ns3-prism/traces/sample_prism_trace.csv --mode=PRISM --maxJobs=8 --verbosePlan=true"
```

Expected output includes:

- `PRISM_PLAN ...`
- `PRISM_JOB_RESULT ...`
- `PRISM_FLOW ...`
- `PRISM_SUMMARY ...`

## 6. Run PRISM And Baseline Traces

Full trace replay can be heavy because packet-level Gbps traffic creates many
events.  Start with bounded/scaled runs:

```bash
./ns3 run "prism-macrobenchmark --trace=/mnt/e/Prism/trace_prism.csv --mode=PRISM --maxJobs=50 --timeScale=0.001 --rateScale=0.01"
```

```bash
./ns3 run "prism-macrobenchmark --trace=/mnt/e/Prism/trace_baseline.csv --mode=Baseline --maxJobs=50 --timeScale=0.001 --rateScale=0.01"
```

## 7. Dead-Loop Protection

The simulator has three safeguards:

- `--maxJobs` limits the number of trace jobs.
- `--simLimit` sets a hard simulated-time stop.
- `--stopSlack` drains late packets briefly after the last job.

For uncertain traces, use all three:

```bash
./ns3 run "prism-macrobenchmark --trace=/mnt/e/Prism/trace_prism.csv --mode=PRISM --maxJobs=20 --timeScale=0.001 --rateScale=0.01 --simLimit=30"
```

## 8. Native PowerShell Smoke Test

This repository was verified in native PowerShell with:

```powershell
cd E:\Prism\ns3-prism
python tools\install_into_ns3.py --ns3-root ..\simmoe_retrans-master
cd ..\simmoe_retrans-master
python ns3 configure --enable-python-bindings --enable-examples --enable-tests --enable-modules "core;network;internet;point-to-point;applications;traffic-control;flow-monitor"
python ns3 build prism-macrobenchmark
python ns3 run "prism-macrobenchmark --trace=E:/Prism/ns3-prism/traces/sample_prism_trace.csv --mode=PRISM --maxJobs=6 --verbosePlan=true --simLimit=2"
python ns3 run "prism-macrobenchmark --trace=E:/Prism/ns3-prism/traces/sample_prism_trace.csv --mode=Baseline --maxJobs=6 --simLimit=2"
```

For this `simmoe_retrans-master` wrapper, pass scratch-program arguments inside
the quoted run string.  A standalone `--` is forwarded to the C++ program and is
therefore rejected as an invalid argument.

## 9. PRISM Semantics In This Simulator

- Worker traffic represents gradient traffic.
- `PacketSink` on a leaf/spine switch represents an INA aggregation root.
- `Tos` on `OnOffApplication` represents PRISM DSCP/priority.
- `PfifoFastQueueDisc` approximates strict priority queueing.
- PRISM mode chooses leaf roots for rack-local jobs and the least-loaded spine
  root for cross-leaf jobs.
- Baseline mode sends to a parameter-server host with best-effort TOS.

## 10. What To Extend Next

- Add a ZMQ REQ client that sends `JOB_ARRIVAL` and `JOB_COMPLETION` events to
  `scheduler.py`.
- Add downlink broadcast after INA aggregation.
- Add richer per-job schedule traces containing explicit placement and routing
  tree fields from Python.
- Add queue-depth time series output for bottleneck links.
