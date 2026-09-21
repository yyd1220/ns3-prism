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

Using the empirical predictive trace with `confidenceThreshold=0.3`, the full
225Mbps / 80-job stress evaluation was rerun across all policies in
`results/lingjun_empirical_225m_80_final`.

| Mode | Weighted Goodput | Improvement vs Best Baseline |
|---|---:|---:|
| RollingHorizonPRISM | 558.346113 | 11.00% |
| PRISM | 537.653376 | 6.89% |
| FirstFit | 197.154873 | -60.81% |
| Greedy | 312.469946 | -37.88% |
| ECMP | 459.222528 | -8.71% |
| RandomRouting | 473.642282 | -5.84% |
| CruxLite | 503.015784 | 0.00% |

The strongest baseline remains `CruxLite` at `503.015784`. Both PRISM variants
still beat every baseline by more than 5%. Compared with the previous
predictive trace checkpoint, PRISM improves from `531.948351` to `537.653376`;
RollingHorizonPRISM decreases from `562.191561` to `558.346113` because the
empirical predictor trusts fewer future synthetic jobs, but it remains 11.00%
above the best baseline.

## Commands

```powershell
python E:\Prism\ns3-prism\tools\train_empirical_predictor.py --dataset E:\Prism\alibaba-lingjun-dataset-2023 --out E:\Prism\ns3-prism\models\lingjun_empirical_predictor.json --metrics-out E:\Prism\ns3-prism\models\lingjun_empirical_predictor_metrics.json --gpu-only

python E:\Prism\ns3-prism\tools\add_empirical_predictions.py --dataset E:\Prism\alibaba-lingjun-dataset-2023 --model E:\Prism\ns3-prism\models\lingjun_empirical_predictor.json --input E:\Prism\ns3-prism\traces\lingjun_busiest_80.csv --output E:\Prism\ns3-prism\traces\lingjun_busiest_80_empirical_predictive.csv --causal-prefix --gpu-only
```
