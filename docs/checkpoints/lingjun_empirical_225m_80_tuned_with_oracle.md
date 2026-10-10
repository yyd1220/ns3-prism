# Tuned Lingjun Evaluation With OraclePRISM

This checkpoint records the complete tuned 80-job comparison with `OraclePRISM`
included in the same table as PRISM, RollingHorizonPRISM, and all baseline
policies.

- Dataset: `alibaba-lingjun-dataset-2023`
- Trace: `traces/lingjun_busiest_80_empirical_predictive.csv`
- Result directory: `results/lingjun_empirical_225m_80_tuned_with_oracle`
- Jobs: 80
- Topology: 128 hosts, 16 leaf switches, 4 spine switches
- Host-leaf rate: `10Gbps`
- Leaf-spine rate: `225Mbps`
- Queue size: `100p`
- Packet size: `32768`
- `timeScale`: `0.00005`
- `rateScale`: `0.15`
- PRISM `confidenceThreshold`: `0.2`
- PRISM `proactiveLookaheadSec`: `60`
- OraclePRISM lookahead: `60`
- Scheduler delay penalty: `20`

## Weighted Goodput

| Mode | Weighted Goodput | Improvement vs Best Baseline | Relative To PRISM |
|---|---:|---:|---:|
| RollingHorizonPRISM | 562.494205 | 11.82% | 1.042262 |
| OraclePRISM | 558.578255 | 11.05% | 1.035007 |
| PRISM | 539.684677 | 7.29% | 1.000000 |
| CruxLite | 503.015784 | 0.00% | 0.932055 |
| RandomRouting | 473.642282 | -5.84% | 0.877616 |
| ECMP | 459.222528 | -8.71% | 0.850895 |
| Greedy | 312.469946 | -37.88% | 0.579000 |
| FirstFit | 197.154873 | -60.81% | 0.365300 |

`CruxLite` remains the strongest baseline. `OraclePRISM` improves over PRISM
by 3.50%, but remains slightly below `RollingHorizonPRISM`. This places the
oracle-future background experiment between the deployable PRISM path and the
rolling-horizon scheduler in this stress configuration.
