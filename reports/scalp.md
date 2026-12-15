# Scalp EEG evaluation (CHB-MIT)

141 recordings (190 hours) from 23 patients, 197 seizures marked by experts. Four folds **by patient**: every recording is scored by a model that never saw that patient. Results are pooled over all held-out recordings. A false alarm is a detected episode with no seizure second in it; delay is from the marked onset to the first detected second.

| Model | AUC |
|---|---:|
| Scalp model (this project, all 18 channels) | 0.898 |
| UCI/Bonn Gradient Boosting (median over channels) | 0.631 |

## Scalp model (this project, all 18 channels)

Offline analysis of recorded files (centred smoothing):

| Smoothing | Threshold | Seizures caught | False alarms / hour | Median delay | Sensitivity | Specificity |
|---:|---:|---:|---:|---:|---:|---:|
| 1 s | 0.3 | 180/197 (91%) | 49.81 | 3 s | 66.1% | 95.95% |
| 1 s | 0.5 | 177/197 (90%) | 31.31 | 4 s | 59.9% | 97.49% |
| 1 s | 0.7 | 171/197 (87%) | 19.75 | 5 s | 53.4% | 98.42% |
| 1 s | 0.8 | 166/197 (84%) | 15.04 | 5 s | 49.1% | 98.81% |
| 1 s | 0.9 | 156/197 (79%) | 9.91 | 6 s | 42.0% | 99.26% |
| 5 s | 0.3 | 176/197 (89%) | 15.41 | 3 s | 66.4% | 96.67% |
| 5 s | 0.5 | 169/197 (86%) | 10.05 | 4 s | 59.9% | 97.94% |
| 5 s | 0.7 | 161/197 (82%) | 6.42 | 5 s | 53.4% | 98.72% |
| 5 s | 0.8 | 152/197 (77%) | 4.88 | 6 s | 48.9% | 99.04% |
| 5 s | 0.9 | 135/197 (69%) | 3.16 | 8 s | 41.5% | 99.42% |
| 9 s | 0.3 | 171/197 (87%) | 9.27 | 3 s | 66.4% | 97.05% |
| 9 s | 0.5 | 161/197 (82%) | 5.91 | 4 s | 59.9% | 98.23% |
| 9 s | 0.7 | 152/197 (77%) | 3.85 | 5 s | 53.2% | 98.91% |
| 9 s | 0.8 | 142/197 (72%) | 2.82 | 6 s | 48.4% | 99.20% |
| 9 s | 0.9 | 124/197 (63%) | 1.76 | 8 s | 41.1% | 99.53% |
| 15 s | 0.3 | 160/197 (81%) | 5.27 | 3 s | 66.0% | 97.53% |
| 15 s | 0.5 | 154/197 (78%) | 3.13 | 5 s | 59.5% | 98.58% |
| 15 s | 0.7 | 137/197 (70%) | 1.94 | 6 s | 52.2% | 99.15% |
| 15 s | 0.8 | 125/197 (63%) | 1.51 | 7 s | 47.5% | 99.39% |
| 15 s | 0.9 | 99/197 (50%) | 0.96 | 9 s | 39.6% | 99.64% |

## UCI/Bonn Gradient Boosting (median over channels)

Offline analysis of recorded files (centred smoothing):

| Smoothing | Threshold | Seizures caught | False alarms / hour | Median delay | Sensitivity | Specificity |
|---:|---:|---:|---:|---:|---:|---:|
| 1 s | 0.3 | 57/197 (29%) | 45.07 | 13 s | 12.5% | 95.13% |
| 1 s | 0.5 | 48/197 (24%) | 31.07 | 12 s | 11.2% | 95.96% |
| 1 s | 0.7 | 44/197 (22%) | 21.62 | 12 s | 9.9% | 96.45% |
| 1 s | 0.8 | 43/197 (22%) | 17.83 | 13 s | 9.1% | 96.69% |
| 1 s | 0.9 | 40/197 (20%) | 15.73 | 12 s | 7.7% | 97.14% |
| 5 s | 0.3 | 42/197 (21%) | 8.19 | 12 s | 12.3% | 96.06% |
| 5 s | 0.5 | 40/197 (20%) | 4.16 | 13 s | 11.0% | 96.69% |
| 5 s | 0.7 | 36/197 (18%) | 2.23 | 9 s | 9.8% | 96.94% |
| 5 s | 0.8 | 36/197 (18%) | 1.69 | 11 s | 8.9% | 97.04% |
| 5 s | 0.9 | 33/197 (17%) | 2.33 | 11 s | 7.4% | 97.32% |
| 9 s | 0.3 | 38/197 (19%) | 3.49 | 10 s | 12.2% | 96.35% |
| 9 s | 0.5 | 38/197 (19%) | 1.47 | 11 s | 11.0% | 96.87% |
| 9 s | 0.7 | 36/197 (18%) | 0.63 | 9 s | 9.9% | 97.03% |
| 9 s | 0.8 | 36/197 (18%) | 0.54 | 11 s | 8.9% | 97.08% |
| 9 s | 0.9 | 33/197 (17%) | 1.30 | 11 s | 7.2% | 97.31% |
| 15 s | 0.3 | 37/197 (19%) | 1.60 | 8 s | 12.0% | 96.51% |
| 15 s | 0.5 | 37/197 (19%) | 0.55 | 13 s | 11.0% | 96.94% |
| 15 s | 0.7 | 36/197 (18%) | 0.25 | 10 s | 9.7% | 97.06% |
| 15 s | 0.8 | 33/197 (17%) | 0.19 | 15 s | 8.7% | 97.09% |
| 15 s | 0.9 | 24/197 (12%) | 0.80 | 18 s | 7.0% | 97.28% |

## Per patient (scalp model, smoothing 9 s, threshold 0.7)

| Patient | Recordings | Seizures caught | False alarms / hour | Median delay |
|---|---:|---:|---:|---:|
| chb01 | 11 | 9/11 | 0.49 | 3 s |
| chb02 | 3 | 3/3 | 1.35 | 7 s |
| chb03 | 7 | 7/7 | 4.65 | 1 s |
| chb04 | 3 | 3/4 | 1.14 | 5 s |
| chb05 | 5 | 5/5 | 4.13 | 5 s |
| chb06 | 7 | 3/10 | 12.77 | 7 s |
| chb07 | 3 | 2/2 | 10.20 | 2 s |
| chb08 | 5 | 5/5 | 0.00 | 4 s |
| chb09 | 3 | 4/4 | 2.42 | 4 s |
| chb10 | 7 | 7/7 | 0.00 | 7 s |
| chb11 | 3 | 3/3 | 3.11 | 2 s |
| chb12 | 13 | 39/40 | 0.90 | 16 s |
| chb13 | 8 | 1/12 | 1.66 | 5 s |
| chb14 | 7 | 2/8 | 0.00 | 6 s |
| chb15 | 14 | 9/20 | 0.37 | 32 s |
| chb16 | 6 | 6/10 | 8.87 | 2 s |
| chb17 | 3 | 3/3 | 2.05 | 2 s |
| chb18 | 6 | 5/6 | 6.49 | 3 s |
| chb19 | 3 | 3/3 | 1.75 | 17 s |
| chb20 | 6 | 8/8 | 0.00 | 17 s |
| chb22 | 3 | 3/3 | 3.06 | 4 s |
| chb23 | 3 | 7/7 | 5.88 | 1 s |
| chb24 | 12 | 15/16 | 0.84 | 6 s |

## Notes

- The scalp model's defaults (smoothing 9 s, threshold 0.7) catch 77% of seizures in patients it has not seen, with 3.8 false alarms per hour of EEG.
- Each recording is normalised against its own median, so the model needs a few minutes of EEG for a stable baseline and is meant for recorded files, not the live monitor.
- CHB-MIT patients are children and adolescents with drug-resistant epilepsy, recorded in one hospital. Results on other people and equipment will differ.
- Only recordings that contain seizures are used (about 140 hours); recordings without seizures would refine the false-alarm estimate.
