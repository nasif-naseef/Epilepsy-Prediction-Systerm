# Evaluation report

Generated 2026-12-07 08:37 UTC from `Epileptic Seizure Recognition.csv` (11500 segments, 500 recordings, 2300 seizure segments).
Scores are out-of-fold over 5 stratified folds by recording, one second per segment, no smoothing.

| Model | ROC AUC | Avg. precision | Accuracy | Sensitivity | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.998 | 0.992 | 98.3% | 96.9% | 98.6% | 95.7% |
| Majority Voting [SVM, LR, DT] | 0.986 | 0.957 | 98.1% | 95.5% | 98.8% | 95.3% |
| Bagging (SVM) | 0.993 | 0.972 | 98.1% | 96.5% | 98.5% | 95.2% |
| AdaBoost | 0.995 | 0.984 | 96.8% | 96.8% | 96.8% | 92.4% |
| Gradient Boosting | 0.996 | 0.991 | 98.4% | 96.3% | 98.9% | 95.9% |

![ROC and precision-recall curves](curves.png)

![Confusion matrices](confusion.png)

## Seizure-level results

Held-out recordings joined in random order into one stream (3.2 hours), threshold 0.5, 3-second smoothing. *Offline* uses a centred window, as for recorded files; *live* uses the last 3 seconds only, as the monitor must. A false alarm is a detected episode with no seizure second in it. The joins between 23-second recordings are artificial, so compare models and settings with these numbers rather than reading them as clinical performance. Seizure recordings here are seizure from their first second, so the delay only shows how quickly each detector reacts after an abrupt onset.

| Model | Seizures caught | False alarms / hour | Median delay | Live: caught | Live: false alarms / hour | Live: delay |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 100.0% | 11.0 | 0 s | 100.0% | 11.0 | 1 s |
| Majority Voting [SVM, LR, DT] | 100.0% | 11.0 | 0 s | 100.0% | 11.0 | 1 s |
| Bagging (SVM) | 100.0% | 11.0 | 0 s | 100.0% | 11.0 | 1 s |
| AdaBoost | 100.0% | 15.3 | 0 s | 100.0% | 15.3 | 1 s |
| Gradient Boosting | 100.0% | 10.2 | 0 s | 100.0% | 10.2 | 1 s |

### Alert threshold (Gradient Boosting)

Lower thresholds catch more seizure seconds and raise more false alarms. Set it with `--threshold` (CLI, monitor) or *Alert threshold* in the app.

| Threshold | Sensitivity | Specificity | Seizures caught | False alarms / hour | Median delay | Live: false alarms / hour |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 97.3% | 98.2% | 100.0% | 15.7 | 0 s | 15.7 |
| 0.3 | 97.1% | 98.6% | 100.0% | 12.9 | 0 s | 12.9 |
| 0.4 | 96.7% | 98.8% | 100.0% | 11.3 | 0 s | 11.3 |
| 0.5 | 96.3% | 98.9% | 100.0% | 10.2 | 0 s | 10.2 |
| 0.6 | 95.5% | 99.0% | 100.0% | 9.0 | 0 s | 9.0 |
| 0.7 | 94.7% | 99.2% | 100.0% | 7.4 | 0 s | 7.4 |
| 0.8 | 93.5% | 99.3% | 98.8% | 6.3 | 0 s | 6.3 |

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
