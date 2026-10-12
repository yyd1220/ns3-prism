# Lingjun Prediction Optimization

The simulator trace is built from GPU jobs only. Predictor training must use
the same GPU-only event stream; otherwise the model learns the full dataset's
dominant `total_gpu=0` class and produces poor predictions for PRISM
experiments.

## Current Recommended Predictor

`tools/train_empirical_predictor.py` trains a calibrated empirical predictor
over the GPU-only Lingjun job stream. It searches several causal context
strategies and selects the best validation score.

Current selected strategy:

- Strategy: `recent_mode`
- Recent window: `16`
- Smoothing: `0.5`
- Training stream: GPU-only Lingjun jobs

Validation metrics:

| Metric | Empirical Predictor | Global Baseline |
|---|---:|---:|
| Demand bucket accuracy | 0.410926 | 0.368171 |
| Total GPU MAE | 32.104513 | 32.337292 |
| Arrival MAE (min) | 5.899287 | 6.020546 |
| Large-GPU F1 | 0.000000 | 0.000000 |

The empirical predictor is intentionally conservative for rare 128+ GPU jobs.
Validation sweeps showed that aggressive burst detection improves large-GPU
recall but causes many false positives and significantly increases GPU MAE.

## Trace-Level Check

On `traces/lingjun_busiest_80.csv`, the empirical predictive trace improves
the prediction fields over the previous predictive trace:

| Trace | Bucket Accuracy | Total GPU MAE | Trusted Predictions |
|---|---:|---:|---:|
| `lingjun_busiest_80_predictive.csv` | 0.337500 | 46.100000 | 80 |
| `lingjun_busiest_80_empirical_predictive.csv` | 0.637500 | 33.100000 | 13 at tau=0.5 |

## Full Simulator Evaluation

Using the empirical predictive trace, the full 225Mbps / 80-job stress
evaluation was rerun across all policies in
`results/lingjun_empirical_225m_80_tuned_with_full_oracle`. The tuned control
parameters are `confidenceThreshold=0.2` and `scheduler-delay-penalty=20`.

| Mode | Weighted Goodput | Improvement vs Best Baseline |
|---|---:|---:|
| GlobalOraclePRISM | 567.939687 | 12.91% |
| RollingHorizonPRISM | 562.494205 | 11.82% |
| OraclePRISM | 558.578255 | 11.05% |
| FullOraclePRISM | 557.732910 | 10.88% |
| PRISM | 539.684677 | 7.29% |
| FirstFit | 197.154873 | -60.81% |
| Greedy | 312.469946 | -37.88% |
| ECMP | 459.222528 | -8.71% |
| RandomRouting | 473.642282 | -5.84% |
| CruxLite | 503.015784 | 0.00% |

The strongest baseline remains `CruxLite` at `503.015784`. Both PRISM variants
still beat every baseline by more than 5%. Compared with the previous
predictive trace checkpoint, PRISM improves from `531.948351` to `539.684677`;
RollingHorizonPRISM improves from `562.191561` to `562.494205` after tuning
the empirical-trace confidence threshold and rolling-horizon delay penalty.
`OraclePRISM` sits between these two variants: it improves over PRISM by 3.50%
when learned predictions are replaced by real future jobs inside the 60-second
lookahead window, but remains slightly below RollingHorizonPRISM.
`FullOraclePRISM` removes the lookahead-window cutoff and uses every later real
job in the loaded trace slice as an optional soft reservation. It reaches
557.732910 weighted goodput, slightly below the 60-second-window
`OraclePRISM`; therefore it should be interpreted as an information-boundary
ablation inside PRISM's soft-reservation objective, not as a global upper bound.
`GlobalOraclePRISM` is the full-trace offline PRISM-style upper-bound
approximation. It jointly schedules all 80 loaded jobs and reaches 567.939687
weighted goodput without rerunning unchanged baselines.

## Commands

```powershell
python E:\Prism\ns3-prism\tools\train_empirical_predictor.py --dataset E:\Prism\alibaba-lingjun-dataset-2023 --out E:\Prism\ns3-prism\models\lingjun_empirical_predictor.json --metrics-out E:\Prism\ns3-prism\models\lingjun_empirical_predictor_metrics.json --gpu-only

python E:\Prism\ns3-prism\tools\add_empirical_predictions.py --dataset E:\Prism\alibaba-lingjun-dataset-2023 --model E:\Prism\ns3-prism\models\lingjun_empirical_predictor.json --input E:\Prism\ns3-prism\traces\lingjun_busiest_80.csv --output E:\Prism\ns3-prism\traces\lingjun_busiest_80_empirical_predictive.csv --causal-prefix --gpu-only
```
