# Validated Lingjun Baseline

This checkpoint records the experiment result that was accepted as the
current PRISM baseline before predictor optimization.

- Git commit: `aaf1def Improve Lingjun PRISM stress scheduling`
- Git tag: `baseline-lingjun-225m-80-final`
- Dataset: `alibaba-lingjun-dataset-2023`
- Trace: `traces/lingjun_busiest_80_predictive.csv`
- Jobs: 80
- Topology: 128 hosts, 16 leaf switches, 4 spine switches
- Host-leaf rate: `10Gbps`
- Leaf-spine rate: `225Mbps`
- Queue size: `100p`
- Packet size: `32768`
- `timeScale`: `0.00005`
- `rateScale`: `0.15`

## Weighted Goodput

| Mode | Weighted Goodput | Improvement vs Best Baseline |
|---|---:|---:|
| RollingHorizonPRISM | 562.191561 | 11.76% |
| PRISM | 531.948351 | 5.75% |
| FirstFit | 197.154873 | -60.81% |
| Greedy | 312.469946 | -37.88% |
| ECMP | 459.222528 | -8.71% |
| RandomRouting | 473.642282 | -5.84% |
| CruxLite | 503.015784 | 0.00% |

The strongest baseline is `CruxLite`. Both `PRISM` and
`RollingHorizonPRISM` meet the required 5% improvement over every baseline in
this configuration.

The raw result directory is intentionally ignored by Git, but remains at:

`results/lingjun_225m_80_final`
