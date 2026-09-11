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

## Simulator Probe

Using the empirical predictive trace with `confidenceThreshold=0.3` on the
validated 225Mbps / 80-job stress configuration:

| Mode | Weighted Goodput |
|---|---:|
| RollingHorizonPRISM | 558.346113 |
| PRISM | 537.653376 |

The strongest baseline from the validated checkpoint remains `CruxLite` at
`503.015784`, so both PRISM variants still beat every baseline. PRISM improves
slightly over the previous predictive trace; RollingHorizonPRISM remains
strong but is slightly below the previous run because the empirical predictor
trusts fewer future synthetic jobs.

## Commands

```powershell
python E:\Prism\ns3-prism\tools\train_empirical_predictor.py --dataset E:\Prism\alibaba-lingjun-dataset-2023 --out E:\Prism\ns3-prism\models\lingjun_empirical_predictor.json --metrics-out E:\Prism\ns3-prism\models\lingjun_empirical_predictor_metrics.json --gpu-only

python E:\Prism\ns3-prism\tools\add_empirical_predictions.py --dataset E:\Prism\alibaba-lingjun-dataset-2023 --model E:\Prism\ns3-prism\models\lingjun_empirical_predictor.json --input E:\Prism\ns3-prism\traces\lingjun_busiest_80.csv --output E:\Prism\ns3-prism\traces\lingjun_busiest_80_empirical_predictive.csv --causal-prefix --gpu-only
```
