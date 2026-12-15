# Epilepsy-Prediction-System

Detects seizure-like activity in EEG, one second at a time, using
machine-learning models. It works on single-channel signals and on
multichannel scalp EEG (EDF), on recorded files or a live stream, through a
desktop GUI or the command line, and can drive status LEDs on a Raspberry Pi.

> **Research prototype, not a medical device.** It detects seizure-like
> activity in EEG as it is recorded; it does not forecast future seizures and
> must not be used for diagnosis or treatment decisions.

![Main window: a 69-second recording with one seizure-like episode detected](docs/screenshots/gui_result.png)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"        # dependencies are listed in pyproject.toml
# The GUI also needs Tk: e.g. `sudo apt install python3-tk` on Debian/Raspberry Pi OS
```

## Use

### GUI

`python main.py` opens a single window:

1. **Model** (left, top): pick a model. Its scores on held-out recordings are
   shown. Untrained models can be trained in the background, with a progress
   indicator; **Load model file…** opens other saved models.
2. **Recording** (left, bottom): **Open recording…** (Ctrl+O) opens a CSV or
   EDF file, or use **Try the example recording**. For single-column CSV
   recordings, set the sampling rate; EDF files state their own, and a
   **Channel** choice appears when they hold several signals. Changing the
   rate, smoothing, threshold or channel re-runs the analysis.
3. **Results** (right): a verdict banner, duration and seizure-time totals,
   and an interactive chart: EEG with seizure-like seconds shaded, the score
   per second below it, and zoom and pan in the toolbar. The **episode table**
   lists each seizure-like episode with its start, end, duration and scores;
   click one to zoom the chart to it.

The app remembers the model, smoothing, threshold and last folder between
runs (in `~/.config/epilepsy-prediction-system/`, or `%APPDATA%` on Windows).

Export per-second results with **Export CSV…** (Ctrl+E), or save the chart
with Ctrl+S. **Help → Reading the results** explains the scores. Analysis
runs in the background, so long recordings don't freeze the window: an hour
of EEG takes about a second.

| Before opening a recording | Episode selected (chart zoomed) | No seizure-like activity |
|---|---|---|
| ![Empty state](docs/screenshots/gui_empty.png) | ![Zoomed to an episode](docs/screenshots/gui_zoom.png) | ![Clear result](docs/screenshots/gui_clear.png) |

### Command line

```bash
python -m seizure train rf                 # train and save: rf, gb, mv, bag, ada, ensemble
python -m seizure evaluate rf              # 5-fold cross-validation, saves nothing
python -m seizure report                   # charts + reports/report.md comparing all models

python -m seizure predict Input/Patient1.csv --model ensemble
python -m seizure predict Input/Continuous_example.csv --model gb --plot chart.png
python -m seizure predict my_recording.csv --sampling-rate 256    # resampled to 178 Hz
python -m seizure predict night.edf --channel T3-T5               # EDF: pick a channel
python -m seizure predict Input/*.csv --summary summary.csv       # several files, one row each
python -m seizure predict Input/Scalp_example.edf --model scalp   # multichannel scalp EEG
```

After `pip install -e .`, `seizure` works in place of `python -m seizure`.
Predictions report seizure intervals as m:ss–m:ss with a 0–1 score: the
model's probability, or the share of member models voting "seizure" for the
majority-vote models. `--all` lists every second.

**Smoothing.** For continuous recordings each second's result is the majority
over a 3-second window around it (`--smoothing 1` turns this off; files of
separate segments are never smoothed). In cross-validation over joined
held-out recordings this cut false alarm episodes by about 40% and slightly
raised both sensitivity and specificity. It also hides seizure activity
lasting less than 2 seconds.

**Alert threshold.** A second counts as seizure when its score is above 0.5
(`--threshold`, or *Alert threshold* in the app). Lower values catch more
seizure seconds and raise more false alarms. For Gradient Boosting over the
joined held-out recordings:

| Threshold | Sensitivity | Specificity | False alarms / hour |
|---:|---:|---:|---:|
| 0.3 | 97.1% | 98.6% | 12.9 |
| 0.5 | 96.3% | 98.9% | 10.2 |
| 0.7 | 94.7% | 99.2% | 7.4 |

False alarms count detected episodes, after 3-second smoothing, that contain
no seizure second. The recordings are only 23 seconds long and are joined
artificially, so use these figures to compare settings, not as an estimate
for a real patient.

### Live monitoring

`monitor` reads samples as they arrive, one per line (or comma-separated),
from standard input or a file, and reports when seizure-like activity starts
and ends:

```bash
my_eeg_reader | python -m seizure monitor --sampling-rate 256 --leds
python -m seizure monitor --source Input/Continuous_example.csv --realtime
```

```
[0:25] ALERT: seizure-like activity started (score 1.00)
[0:48] seizure-like activity ended
```

Live smoothing can only look back (a majority of the last 3 seconds), so
alerts come about 2 seconds after onset: 1 second to complete the window, plus
1 second of smoothing. `--verbose` prints every second, and `--leds` drives
the Raspberry Pi LEDs.

## Scalp EEG model

The single-channel models below learned from the UCI dataset. Its seizure
recordings are **intracranial** (electrodes inside the skull) and cut into
23-second pieces. Tested on real hospital **scalp** EEG from patients they never
saw, they catch only about 18% of seizures (AUC 0.63).

The `scalp` model is trained on the open [CHB-MIT Scalp EEG
Database](https://physionet.org/content/chbmit/1.0.0/): 141 hour-long
recordings from 23 children and adolescents with 197 seizures marked by
experts. It reads all 18 channels of the standard bipolar montage at once,
looks at the preceding 5 seconds, and measures each recording against its
own baseline, so that differences between people and electrodes matter less.

Evaluated **by patient** (every recording scored by a model that never saw
that patient; full report in [reports/scalp.md](reports/scalp.md)):

| Model | AUC | Seizures caught | False alarms / hour | Median delay |
|---|---:|---:|---:|---:|
| `scalp`, defaults (9 s smoothing, threshold 0.7) | 0.90 | 77% (152/197) | 3.9 | 5 s |
| `scalp`, threshold 0.9 | | 63% | 1.8 | 8 s |
| UCI-trained Gradient Boosting, applied to each channel | 0.63 | 18% | 0.6 | 9 s |

Results vary a lot between patients: every seizure was caught in 13 of the
23, but most were missed in three (chb06, chb13, chb14). The model needs EDF
files with the standard 10-20 bipolar channels (FP1-F7, F7-T7, …), or
referential channels from which they can be derived, and a few minutes of
recording for a stable baseline. It is not used by the live monitor.
`Input/Scalp_example.edf` is a 6-minute excerpt from patient chb10 (seizure
at 2:30–4:00). The shipped model was trained without that patient.

![Scalp model on the CHB-MIT excerpt: detected 2:38–4:00, marked 2:30–4:00](docs/screenshots/gui_scalp.png)

To retrain or re-evaluate it, download the data (about 6 GB, from
physionet.org) and run:

```bash
python -m seizure scalp download   # recordings with seizures + feature cache (Dataset/chbmit)
python -m seizure scalp evaluate   # patient-held-out evaluation -> reports/scalp.md
python -m seizure scalp train      # saves Classifier/scalp.joblib
```

## Models

Every model works on 20 signal features per segment, not on the raw samples:
amplitude statistics, line length, Hjorth mobility, zero crossings, and
absolute and relative power in the delta to gamma bands (`seizure/features.py`).
Scores come from 5-fold cross-validation by recording
(`python -m seizure evaluate <id>`), as mean ± standard deviation across folds:

| id | Model | Accuracy | Sensitivity | Specificity | F1 |
|----|-------|---------:|------------:|------------:|---:|
| `gb` | Gradient Boosting | 98.4% ± 0.6 | 96.3% ± 3.0 | 98.9% ± 0.7 | 95.9% ± 1.4 |
| `rf` | Random Forest (150 trees) | 98.3% ± 0.5 | 96.9% ± 3.2 | 98.6% ± 0.8 | 95.7% ± 1.2 |
| `ensemble` | Majority vote of `ada`, `bag`, `rf` | 98.1% ± 0.4 | 97.1% ± 3.0 | 98.4% ± 0.8 | 95.4% ± 1.0 |
| `mv` | Majority vote of SVM, logistic regression, decision tree | 98.1% ± 0.6 | 95.5% ± 2.6 | 98.8% ± 0.6 | 95.3% ± 1.5 |
| `bag` | Bagging of RBF-SVMs | 98.1% ± 0.5 | 96.5% ± 2.7 | 98.5% ± 0.5 | 95.2% ± 1.3 |
| `ada` | AdaBoost on decision stumps | 96.8% ± 0.3 | 96.8% ± 3.1 | 96.8% ± 0.9 | 92.4% ± 0.5 |

Sensitivity is the share of seizure seconds detected, and specificity is the
share of non-seizure seconds correctly cleared. These scores are per second,
without smoothing. Under the same test, the earlier raw-sample models scored
F1 81.0% (AdaBoost), 92.7% (Random Forest) and 85.5% (Majority Voting).

`python -m seizure train <id>` trains on three quarters of the recordings and
saves the model together with its scores on the remaining quarter. The GUI
shows those scores when you load a saved model.

**[Evaluation report](reports/report.md)** (`python -m seizure report`):
ROC and precision-recall curves, confusion matrices, seizure-level results
(seizures caught, false alarms per hour, alert delay, live and offline), the
threshold trade-off, feature importance and robustness checks.

### How models are evaluated

The dataset holds 500 recordings, each cut into 23 segments. Segments from one
recording look alike, so the data is split **by recording**: no recording
appears in both training and test data. Folds are also **stratified**, so
each fold has the same share of seizure recordings. The minority (seizure)
class is oversampled in the **training data only**. Earlier versions
oversampled before splitting and reported accuracy on the training data. That
showed 100%, which said nothing about performance on new patients.

### Robustness to other equipment

Different EEG amplifiers record at different gains. Models trained only on
this dataset leaned on absolute amplitude: when held-out recordings were
twice as loud, specificity fell from 99% to 83%. Training now adds copies of
each segment rescaled by random factors between ×0.5 and ×2. This keeps the
scores above and makes the models depend more on signal shape (Gradient
Boosting, held-out recordings):

| Amplitude | ×0.25 | ×0.5 | ×1 | ×2 | ×4 |
|---|---:|---:|---:|---:|---:|
| Sensitivity (before → now) | 50% → 80% | 89% → 97% | 100% | 100% | 100% |
| Specificity (before → now) | 100% | 100% | 99% | 83% → 94% | 41% → 63% |

Beyond about ×2, or with heavy noise, scores still fall (see the report).
Before using the models on another system, check them on data recorded with
it, and retrain if needed.

## Input format

Three layouts are accepted:

- **Segments:** one row per one-second segment of 178 samples (178 Hz),
  either in columns `X1`…`X178` (extra columns are ignored) or as exactly 178
  unnamed columns. Examples: `Input/Patient1.csv` to `Patient4.csv`, five
  consecutive seconds each (1 and 4 seizure, 2 and 3 non-seizure).
- **Continuous signal:** a single column of samples of any length, with or
  without a header. It is resampled from the given sampling rate to 178 Hz
  and cut into one-second segments; a trailing partial second is dropped.
  `Input/Continuous_example.csv` is 69 seconds: two non-seizure recordings
  with a seizure recording between them (0:23–0:46).
- **EDF / EDF+:** the standard export format of EEG systems. The sampling
  rate comes from the file; `--channel` (or the app's *Channel* box) picks
  one signal by name or number, by default the first. Annotations are
  ignored, and discontinuous EDF+ files are refused.
  `Input/Continuous_example.edf` is the continuous example at 256 Hz.
  Opening clinical EEG does not make the models suitable for it: they were
  trained on one research dataset (see *Robustness to other equipment*).

All examples come from the quarter of recordings the saved models were not
trained on, so their results are a fair demonstration.
`scripts/make_examples.py` regenerates them, and a test checks that they stay
out of the training data.

Files with missing, non-numeric or infinite values are rejected with the
position of the first bad value. A wrong sampling rate shifts every timestamp
and makes results unreliable.

## Dataset

`Dataset/Epileptic Seizure Recognition.csv` is the UCI *Epileptic Seizure
Recognition* dataset, derived from Andrzejak et al. (2001), *Physical Review E*
64, 061907. Label 1 is seizure activity; labels 2–5 are non-seizure classes and
are merged into one class here.

The scalp model uses the CHB-MIT Scalp EEG Database: Shoeb, A. (2009), PhD
thesis, MIT; Goldberger, A. et al. (2000), PhysioNet, *Circulation* 101(23).
Open Data Commons Attribution License v1.0. It is downloaded on demand, not
stored in this repository, apart from the excerpt `Input/Scalp_example.edf`.

## Development

```bash
python -m pytest              # all tests; GUI tests are skipped without Tk or a display
xvfb-run -a python -m pytest  # include the GUI tests on a headless machine
ruff check . && ruff format --check .
```

GitHub Actions runs lint and the full test suite, GUI included, on Linux, and the non-GUI tests on Windows and macOS, on every push. The saved models need scikit-learn 1.9 (pinned in `pyproject.toml`); with another version, retrain them with `python -m seizure train <id>`.

```
main.py            Tkinter GUI
seizure/           data, features, models, training, prediction, analysis, EDF, scalp (CHB-MIT), report, monitor, CLI
tests/             pytest suite (test_gui.py drives the real GUI)
Classifier/        trained models (.joblib)
Input/             example recordings (CSV, EDF, scalp EEG excerpt)
reports/           evaluation reports (`python -m seizure report`, `python -m seizure scalp evaluate`)
docs/screenshots/  GUI screenshots
```

## Raspberry Pi LEDs

If `RPi.GPIO` is installed, the GUI and `monitor --leds` light a red LED on
GPIO 24 for seizure-like activity and a green LED on GPIO 23 otherwise (BCM
numbering, each LED through a resistor to ground).
