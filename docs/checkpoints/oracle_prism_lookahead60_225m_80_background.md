# OraclePRISM Lookahead Background Experiment

This checkpoint records a background experiment that replaces PRISM's learned
prediction inputs with true future jobs from the trace.

`OraclePRISM` is not the same as `MILPOracle`. It does not compute a global
offline optimum. Instead, it keeps the PRISM rolling-horizon candidate
generation and objective structure, uses real future jobs inside the configured
lookahead window as optional soft reservations, and commits only the current
real job at each event.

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

## Full Comparison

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

OraclePRISM improves over PRISM by 3.50% in this background comparison.  It is
also 11.05% above the strongest baseline from the tuned empirical evaluation,
`CruxLite = 503.015784`.

## Interpretation

This result suggests that perfect future-arrival information inside PRISM's
lookahead window can improve PRISM's placement/root decisions over learned
prediction fields, but the gain is smaller than the gap between PRISM and the
best baseline. The result should be presented as a background study of
prediction quality, not as a deployable scheduler.

An unbounded full-future OraclePRISM run is supported by setting
`--oracle-prism-lookahead-sec` very large and leaving
`--oracle-prism-max-future-jobs=0`, but it is significantly more expensive on
the 80-job stress trace because each arrival can introduce many optional
future-job candidates.
