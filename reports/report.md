# Evaluation report

Generated 2026-12-06 12:48 UTC from `Epileptic Seizure Recognition.csv` (11500 segments, 500 recordings, 2300 seizure segments).
Scores are out-of-fold over 5 stratified folds by recording, one second per segment, no smoothing.

| Model | ROC AUC | Avg. precision | Accuracy | Sensitivity | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.998 | 0.992 | 98.2% | 95.0% | 99.0% | 95.5% |
| Majority Voting [SVM, LR, DT] | 0.986 | 0.957 | 98.1% | 95.5% | 98.8% | 95.3% |
| Bagging (SVM) | 0.993 | 0.972 | 98.1% | 96.5% | 98.5% | 95.2% |
| AdaBoost | 0.995 | 0.984 | 96.8% | 96.8% | 96.8% | 92.4% |
| Gradient Boosting | 0.996 | 0.991 | 98.4% | 96.3% | 98.9% | 95.9% |

![ROC and precision-recall curves](curves.png)

![Confusion matrices](confusion.png)

## Feature importance (Gradient Boosting)

Drop in held-out F1 when one feature is shuffled. Correlated features share credit, so a low value does not mean a feature is useless.

| Feature | Drop in F1 |
|---|---:|
| mobility | 0.085 ± 0.003 |
| rel_power_gamma_high | 0.069 ± 0.005 |
| std | 0.028 ± 0.004 |
| zero_crossings | 0.021 ± 0.003 |
| rel_power_gamma_low | 0.017 ± 0.002 |
| rel_power_alpha | 0.010 ± 0.002 |
| rel_power_delta | 0.010 ± 0.002 |
| log_power_theta | 0.009 ± 0.002 |
| kurtosis | 0.008 ± 0.002 |
| line_length | 0.006 ± 0.003 |

![Feature importance](importance.png)

## Robustness (Gradient Boosting)

Held-out recordings rescaled, or with white noise added. Large drops mean the model depends on this dataset's amplitude calibration or noise level and needs retraining before use on other equipment.

| Amplitude scale | Sensitivity | Specificity | F1 |
|---:|---:|---:|---:|
| ×0.25 | 79.8% | 100.0% | 88.7% |
| ×0.5 | 96.9% | 99.6% | 97.5% |
| ×0.75 | 99.0% | 99.2% | 97.9% |
| ×1 | 100.0% | 98.7% | 97.5% |
| ×1.5 | 100.0% | 97.3% | 94.9% |
| ×2 | 100.0% | 93.8% | 88.9% |
| ×4 | 100.0% | 63.1% | 57.6% |

| Noise (× typical SD) | Sensitivity | Specificity | F1 |
|---:|---:|---:|---:|
| 0 | 100.0% | 98.7% | 97.5% |
| 0.25 | 91.1% | 99.6% | 94.5% |
| 0.5 | 85.4% | 99.5% | 91.2% |
| 1 | 94.8% | 98.0% | 93.6% |
| 2 | 100.0% | 48.7% | 49.3% |

![Robustness](robustness.png)
