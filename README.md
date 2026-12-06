# Epilepsy-Prediction-System

Classifies one-second, single-channel EEG segments as **seizure** or
**non-seizure** using ensemble machine-learning models, with a desktop GUI and
optional status LEDs on a Raspberry Pi.

> **Research prototype, not a medical device.** It detects seizure-like
> activity in segments that are already recorded; it does not forecast future
> seizures and must not be used for diagnosis or treatment decisions.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"        # or: pip install -r requirements.txt
# The GUI also needs Tk: e.g. `sudo apt install python3-tk` on Debian/Raspberry Pi OS
```

## Use

**GUI:** `python main.py`

1. **Train Model** (pick a method) or **Choose Trained Model** (load a `.joblib` file from `Classifier/`; its saved scores are shown).
2. For a single-column recording, set its sampling rate.
3. **Select Patient Record**: pick a CSV from `Input/`. Every second is classified, and a chart shows
   the EEG with seizure seconds shaded and the model's seizure score per second.

**Command line:**

```bash
python -m seizure train rf                                 # rf, gb, mv, bag, ada, ensemble
python -m seizure evaluate rf                              # 5-fold cross-validation, saves nothing
python -m seizure predict Input/Patient1.csv --model ensemble
python -m seizure predict Input/Continuous_example.csv --model gb --plot chart.png
python -m seizure predict my_recording.csv --sampling-rate 256    # resampled to 178 Hz
```

After `pip install -e .`, `seizure` works in place of `python -m seizure`.
Predictions report seizure intervals as m:ss–m:ss with a 0–1 score: the
model's probability, or the share of member models voting "seizure" for the
majority-vote models. `--all` lists every second.

**Tests:** `python -m pytest`

## Models

Every model works on 20 signal features per segment (amplitude statistics,
line length, Hjorth mobility, zero crossings, and absolute and relative power
in the delta to gamma bands; see `seizure/features.py`), not on the raw
samples. Scores come from 5-fold cross-validation by recording
(`python -m seizure evaluate <id>`), shown as mean ± standard deviation across folds:

| id | Model | Accuracy | Sensitivity | Specificity | F1 |
|----|-------|---------:|------------:|------------:|---:|
| `rf` | Random Forest (300 trees) | 98.3% ± 0.6 | 95.8% ± 3.8 | 99.0% ± 0.2 | 95.8% ± 1.6 |
| `gb` | Gradient Boosting | 98.3% ± 0.4 | 96.0% ± 3.5 | 98.8% ± 0.4 | 95.6% ± 1.2 |
| `mv` | Majority vote of SVM, logistic regression, decision tree | 98.1% ± 0.4 | 96.0% ± 2.6 | 98.7% ± 0.5 | 95.4% ± 1.1 |
| `ensemble` | Majority vote of `ada`, `bag`, `rf` | 97.9% ± 0.4 | 96.8% ± 3.5 | 98.1% ± 0.5 | 94.8% ± 1.1 |
| `bag` | Bagging of RBF-SVMs | 97.8% ± 0.4 | 96.7% ± 3.2 | 98.1% ± 0.5 | 94.7% ± 1.2 |
| `ada` | AdaBoost on decision stumps | 96.0% ± 0.5 | 97.5% ± 2.9 | 95.6% ± 1.2 | 90.7% ± 1.0 |

Sensitivity is the share of seizure segments detected, and specificity is the
share of non-seizure segments correctly cleared. Under the same test, the
earlier raw-sample models scored F1 81.0% (AdaBoost), 92.7% (Random Forest)
and 85.5% (Majority Voting); AdaBoost missed 28% of seizures.

`python -m seizure train <id>` trains on three quarters of the recordings and
saves the model together with its scores on the remaining quarter. The GUI
shows those scores when you load a saved model.

### How models are evaluated

The dataset holds 500 recordings, each cut into 23 segments. Segments from one
recording look alike, so the data is split **by recording**: no recording
appears in both training and test data. Folds are also **stratified**, so
each fold has the same share of seizure recordings. The minority (seizure)
class is oversampled in the **training data only**. Earlier versions
oversampled before splitting and reported accuracy on the training data. That
showed 100%, which said nothing about performance on new patients.

## Input format

Two CSV layouts are accepted:

- **Segments:** one row per one-second segment of 178 samples (178 Hz),
  either in columns `X1`…`X178` (extra columns are ignored) or as exactly 178
  unnamed columns. Examples: `Input/Patient1.csv` to `Patient4.csv`.
- **Continuous signal:** a single column of samples of any length, with or
  without a header. It is resampled from the given sampling rate to 178 Hz
  and cut into one-second segments; a trailing partial second is dropped.
  `Input/Continuous_example.csv` is 69 seconds: two non-seizure recordings
  with a seizure recording between them (0:23–0:46), all from the quarter of
  recordings the saved models were not trained on.

Files with missing, non-numeric or infinite values are rejected with the
position of the first bad value.

The models were trained on this one dataset, recorded with one setup. On
EEG from other equipment, montages or amplitude scales they may be
unreliable, and a wrong sampling rate shifts every timestamp.

## Dataset

`Dataset/Epileptic Seizure Recognition.csv` is the UCI *Epileptic Seizure
Recognition* dataset, derived from Andrzejak et al. (2001), *Physical Review E*
64, 061907. Label 1 is seizure activity; labels 2–5 are non-seizure classes and
are merged into one class here.

## Project layout

```
main.py            Tkinter GUI
seizure/           data loading, features, models, training, prediction, charts, CLI
tests/             pytest suite (also run by GitHub Actions)
Classifier/        trained models (.joblib)
Input/             example patient records
```

## Raspberry Pi LEDs

If `RPi.GPIO` is installed, the GUI lights a red LED on GPIO 24 when a record
contains seizure activity and a green LED on GPIO 23 otherwise.
