# Tuned Lingjun Evaluation With GlobalOraclePRISM

This checkpoint records the full-trace offline `GlobalOraclePRISM` upper-bound
approximation. Baseline policies were not rerun because their implementations
and experiment configuration were unchanged; the comparison table reuses the
existing tuned results from
`results/lingjun_empirical_225m_80_tuned_with_full_oracle`.

- Dataset: `alibaba-lingjun-dataset-2023`
- Trace: `traces/lingjun_busiest_80_empirical_predictive.csv`
- GlobalOraclePRISM result directory: `results/lingjun_empirical_225m_80_global_oracle_active`
- Reused baseline/result directory: `results/lingjun_empirical_225m_80_tuned_with_full_oracle`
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
- GlobalOraclePRISM max delay: `20`
- GlobalOraclePRISM max base candidates: `8`
- GlobalOraclePRISM max start options: `16`
- GlobalOraclePRISM solver time limit: `120`

## Semantics

`GlobalOraclePRISM` is not a deployable online policy. It loads the complete
80-job trace slice, builds active-aware PRISM-style placement/root/start-time
candidates for every job, and solves one joint MILP before NS-3 replay.

The implementation treats GPU capacity as a hard constraint and link pressure
as a soft objective penalty. This matches the replay path better than hard
leaf-spine capacity constraints, because NS-3 represents oversubscription
through packet-level queueing and contention. The result should be presented as
a PRISM-style upper-bound approximation over the implemented candidate set, not
as an unconstrained mathematical optimum.

## Result

The strongest baseline remains `CruxLite`.

| Mode | Weighted Goodput | Improvement vs Best Baseline | Relative To PRISM |
|---|---:|---:|---:|
| GlobalOraclePRISM | 567.939687 | 12.91% | 1.052357 |
| RollingHorizonPRISM | 562.494205 | 11.82% | 1.042265 |
| OraclePRISM | 558.578255 | 11.05% | 1.035009 |
| FullOraclePRISM | 557.732910 | 10.88% | 1.033442 |
| PRISM | 539.684677 | 7.29% | 1.000000 |
| CruxLite | 503.015784 | 0.00% | 0.932055 |
| RandomRouting | 473.642282 | -5.84% | 0.877616 |
| ECMP | 459.222528 | -8.71% | 0.850895 |
| Greedy | 312.469946 | -37.88% | 0.579000 |
| FirstFit | 197.154873 | -60.81% | 0.365315 |

`GlobalOraclePRISM` is 5.24% above PRISM and 0.97% above
`RollingHorizonPRISM` in this tuned 80-job stress configuration.

## Command

```powershell
python E:\Prism\ns3-prism\tools\run_experiments.py --skip-build --trace E:\Prism\ns3-prism\traces\lingjun_busiest_80_empirical_predictive.csv --out-dir E:\Prism\ns3-prism\results\lingjun_empirical_225m_80_global_oracle_active --modes GlobalOraclePRISM --hosts 128 --leafs 16 --spines 4 --host-rate 10Gbps --spine-rate 225Mbps --queue-size 100p --packet-size 32768 --time-scale 0.00005 --rate-scale 0.15 --sim-limit 20 --stop-slack 0.5 --max-jobs 80 --timeout 900 --confidence-threshold 0.2 --proactive-lookahead-sec 60 --global-oracle-time-limit-sec 120 --global-oracle-mip-gap 0.05 --global-oracle-max-delay-sec 20 --global-oracle-max-base-candidates 8 --global-oracle-max-start-options 16 --global-oracle-delay-penalty 20 --global-oracle-completion-penalty 0.01 --global-oracle-link-pressure-penalty 1
```
