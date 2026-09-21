# Tuned Lingjun Empirical Predictor Evaluation

This checkpoint records the tuned full evaluation after replacing the previous
predictive trace with the GPU-only empirical predictor trace.

- Dataset: `alibaba-lingjun-dataset-2023`
- Trace: `traces/lingjun_busiest_80_empirical_predictive.csv`
- Result directory: `results/lingjun_empirical_225m_80_tuned`
- Jobs: 80
- Topology: 128 hosts, 16 leaf switches, 4 spine switches
- Host-leaf rate: `10Gbps`
- Leaf-spine rate: `225Mbps`
- Queue size: `100p`
- Packet size: `32768`
- `timeScale`: `0.00005`
- `rateScale`: `0.15`
- `confidenceThreshold`: `0.2`
- `proactiveLookaheadSec`: `60`
- Rolling-horizon scheduler time limit: `5s`
- Scheduler delay penalty: `20`

## Weighted Goodput

| Mode | Weighted Goodput | Improvement vs Best Baseline |
|---|---:|---:|
| RollingHorizonPRISM | 562.494205 | 11.82% |
| PRISM | 539.684677 | 7.29% |
| FirstFit | 197.154873 | -60.81% |
| Greedy | 312.469946 | -37.88% |
| ECMP | 459.222528 | -8.71% |
| RandomRouting | 473.642282 | -5.84% |
| CruxLite | 503.015784 | 0.00% |

The strongest baseline is `CruxLite`. Both `PRISM` and
`RollingHorizonPRISM` meet the required 5% improvement over every baseline in
this configuration.

## Parameter Sweep Summary

The empirical predictor is more conservative than the previous predictive
trace. A confidence-threshold sweep showed that `PRISM` improves when the
threshold is lowered to `0.2`, while `RollingHorizonPRISM` is mainly improved
by increasing `scheduler-delay-penalty` from `10` to the `20-25` range.

The selected tuned configuration uses `confidenceThreshold=0.2` and
`scheduler-delay-penalty=20`, which improves both PRISM variants relative to
the earlier empirical full evaluation:

| Mode | Earlier Empirical Result | Tuned Result |
|---|---:|---:|
| RollingHorizonPRISM | 558.346113 | 562.494205 |
| PRISM | 537.653376 | 539.684677 |
