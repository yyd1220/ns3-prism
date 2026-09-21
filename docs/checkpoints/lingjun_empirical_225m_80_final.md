# Validated Lingjun Empirical Predictor Evaluation

This checkpoint records the full evaluation after replacing the previous
predictive trace with the GPU-only empirical predictor trace.

- Dataset: `alibaba-lingjun-dataset-2023`
- Trace: `traces/lingjun_busiest_80_empirical_predictive.csv`
- Result directory: `results/lingjun_empirical_225m_80_final`
- Jobs: 80
- Topology: 128 hosts, 16 leaf switches, 4 spine switches
- Host-leaf rate: `10Gbps`
- Leaf-spine rate: `225Mbps`
- Queue size: `100p`
- Packet size: `32768`
- `timeScale`: `0.00005`
- `rateScale`: `0.15`
- `confidenceThreshold`: `0.3`
- `proactiveLookaheadSec`: `60`
- Rolling-horizon scheduler time limit: `5s`
- Scheduler delay penalty: `10`

## Weighted Goodput

| Mode | Weighted Goodput | Improvement vs Best Baseline |
|---|---:|---:|
| RollingHorizonPRISM | 558.346113 | 11.00% |
| PRISM | 537.653376 | 6.89% |
| FirstFit | 197.154873 | -60.81% |
| Greedy | 312.469946 | -37.88% |
| ECMP | 459.222528 | -8.71% |
| RandomRouting | 473.642282 | -5.84% |
| CruxLite | 503.015784 | 0.00% |

The strongest baseline is `CruxLite`. Both `PRISM` and
`RollingHorizonPRISM` meet the required 5% improvement over every baseline in
this configuration.

## Notes

This run supersedes the earlier empirical predictor probe because it includes
all baseline policies, not only `RollingHorizonPRISM` and `PRISM`.

Compared with the previous validated predictive-trace checkpoint,
`RollingHorizonPRISM` changes from `562.191561` to `558.346113`, while `PRISM`
changes from `531.948351` to `537.653376`.
