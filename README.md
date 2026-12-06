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
pip install -r requirements.txt
# The GUI also needs Tk: e.g. `sudo apt install python3-tk` on Debian/Raspberry Pi OS
```

## Use

**GUI:** `python main.py`

1. **Train Model** (pick a method) or **Choose Trained Model** (load a `.joblib` file from `Classifier/`).
2. **Select Patient Record**: pick a CSV from `Input/`. Every segment in the file is classified and plotted.

**Command line:**

```bash
python -m seizure train rf                                 # rf, mv, bag, ada, ensemble
python -m seizure predict Input/Patient1.csv --model ensemble
```

**Tests:** `python -m pytest`

## Models

Scores on recordings held out from training (30% of recordings), from
`python -m seizure train <id>`:

| id | Model | Accuracy | Sensitivity | Specificity | F1 |
|----|-------|---------:|------------:|------------:|---:|
| `bag` | Bagging of PCA + RBF-SVM | 98.6% | 95.4% | 99.5% | 96.6% |
| `rf` | Random Forest (300 trees) | 98.5% | 93.6% | 99.7% | 96.1% |
| `ensemble` | Majority vote of `ada`, `bag`, `rf` | 98.2% | 92.5% | 99.7% | 95.4% |
| `mv` | Majority vote of SVM, logistic regression, decision tree | 95.5% | 82.3% | 98.8% | 88.1% |
| `ada` | AdaBoost on decision stumps | 93.5% | 70.0% | 99.4% | 81.2% |

Sensitivity is the share of seizure segments detected, and specificity is the
share of non-seizure segments correctly cleared.

### How models are evaluated

The dataset holds 500 recordings, each cut into 23 segments. Segments from one
recording look alike, so the data is split **by recording**: no recording
appears in both training and test data. The minority (seizure) class is
oversampled in the **training set only**. Earlier versions oversampled before
splitting and reported accuracy on the training data. That showed 100%, which
said nothing about performance on new patients.

## Input format

CSV with one row per one-second segment and 178 EEG samples per row, either
in columns `X1`…`X178` (extra columns are ignored) or as exactly 178 unnamed
columns. See `Input/` for examples.

## Dataset

`Dataset/Epileptic Seizure Recognition.csv` is the UCI *Epileptic Seizure
Recognition* dataset, derived from Andrzejak et al. (2001), *Physical Review E*
64, 061907. Label 1 is seizure activity; labels 2–5 are non-seizure classes and
are merged into one class here.

## Project layout

```
main.py            Tkinter GUI
seizure/           data loading, models, training and prediction (also a CLI)
tests/             pytest suite
Classifier/        trained models (.joblib)
Input/             example patient records
```

## Raspberry Pi LEDs

If `RPi.GPIO` is installed, the GUI lights a red LED on GPIO 24 when a record
contains seizure activity and a green LED on GPIO 23 otherwise.
