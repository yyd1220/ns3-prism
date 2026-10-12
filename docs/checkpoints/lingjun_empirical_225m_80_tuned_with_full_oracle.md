# Tuned Lingjun Evaluation With FullOraclePRISM

This checkpoint records the complete tuned 80-job comparison with both
`OraclePRISM` and `FullOraclePRISM` included in the same table as PRISM,
RollingHorizonPRISM, and all baseline policies.

- Dataset: `alibaba-lingjun-dataset-2023`
- Trace: `traces/lingjun_busiest_80_empirical_predictive.csv`
- Result directory: `results/lingjun_empirical_225m_80_tuned_with_full_oracle`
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
- FullOraclePRISM lookahead: unbounded over the loaded 80-job trace slice
- Scheduler delay penalty: `20`

## Result

The strongest baseline remains `CruxLite`.

| Mode | Weighted Goodput | Improvement vs Best Baseline | Relative To PRISM |
|---|---:|---:|---:|
| RollingHorizonPRISM | 562.494205 | 11.82% | 1.042265 |
| OraclePRISM | 558.578255 | 11.05% | 1.035009 |
| FullOraclePRISM | 557.732910 | 10.88% | 1.033442 |
| PRISM | 539.684677 | 7.29% | 1.000000 |
| CruxLite | 503.015784 | 0.00% | 0.932055 |
| RandomRouting | 473.642282 | -5.84% | 0.877616 |
| ECMP | 459.222528 | -8.71% | 0.850895 |
| Greedy | 312.469946 | -37.88% | 0.579000 |
| FirstFit | 197.154873 | -60.81% | 0.365315 |

## Interpretation

`FullOraclePRISM` is a PRISM-style full-future background experiment, not a
global offline optimum. At each real job arrival, it can see every later real
job in the loaded trace slice, but those future jobs are still optional soft
reservations and only the current real arrival is committed to the final
schedule.

In this run, `FullOraclePRISM` improves over PRISM by 3.34% and over the best
baseline by 10.88%, but it is slightly below the 60-second-window
`OraclePRISM`. This is not a contradiction: adding all future jobs changes the
local soft-reservation objective and can steer the current job toward a
placement that is less favorable for the packet-level replay, even though the
information boundary is strictly more relaxed. The result should therefore be
reported as an information-ablation result inside the current PRISM scheduler,
not as an upper bound on achievable performance.

`RollingHorizonPRISM` remains the best policy in this tuned 80-job stress
configuration.

## Command

```powershell
python E:\Prism\ns3-prism\tools\run_experiments.py --skip-build --trace E:\Prism\ns3-prism\traces\lingjun_busiest_80_empirical_predictive.csv --out-dir E:\Prism\ns3-prism\results\lingjun_empirical_225m_80_tuned_with_full_oracle --modes FullOraclePRISM OraclePRISM RollingHorizonPRISM PRISM FirstFit Greedy ECMP RandomRouting CruxLite --hosts 128 --leafs 16 --spines 4 --host-rate 10Gbps --spine-rate 225Mbps --queue-size 100p --packet-size 32768 --time-scale 0.00005 --rate-scale 0.15 --sim-limit 20 --stop-slack 0.5 --max-jobs 80 --timeout 1200 --confidence-threshold 0.2 --proactive-lookahead-sec 60 --oracle-prism-lookahead-sec 60 --scheduler-time-limit-sec 5 --scheduler-delay-penalty 20
```
