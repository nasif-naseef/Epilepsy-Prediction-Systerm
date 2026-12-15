"""Regenerate the example recordings in Input/ from held-out recordings.

Every example comes from the quarter of recordings that ``python -m seizure
train`` holds out, so the saved models never saw them in training and their
results are a fair demonstration.

    python scripts/make_examples.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from seizure import scalp  # noqa: E402
from seizure.data import (  # noqa: E402
    DEFAULT_DATASET,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    load_dataset,
    train_test_split_by_recording,
)
from seizure.edf import Channel, write_edf  # noqa: E402

INPUT = PROJECT_ROOT / "Input"
SEGMENTS_PER_PATIENT = 5


def held_out_recordings():
    """Held-out recordings as ``{recording id: (label, segments in time order)}``."""
    X, y, groups = load_dataset()
    _, X_test, _, y_test = train_test_split_by_recording(X, y, groups)
    raw = pd.read_csv(DEFAULT_DATASET, usecols=["Unnamed"])
    order = raw["Unnamed"].str.split(".").str[0].str[1:].astype(int)  # segment number 1-23
    recordings = {}
    for rec in sorted(groups[X_test.index].unique()):
        rows = X_test.index[groups[X_test.index] == rec]
        rows = rows[np.argsort(order[rows].to_numpy())]
        recordings[rec] = (int(y_test[rows[0]]), X_test.loc[rows, FEATURE_COLUMNS])
    return recordings


def main():
    recordings = held_out_recordings()
    seizure = [r for r, (label, _) in recordings.items() if label == 1]
    normal = [r for r, (label, _) in recordings.items() if label == 0]

    # Segment files: five consecutive seconds each, two seizure and two not.
    picks = {1: seizure[1], 2: normal[2], 3: normal[3], 4: seizure[2]}
    for n, rec in picks.items():
        segments = recordings[rec][1].head(SEGMENTS_PER_PATIENT)
        segments.to_csv(INPUT / f"Patient{n}.csv", index=False)
        print(f"Patient{n}.csv: recording {rec}, {'seizure' if recordings[rec][0] else 'non-seizure'}")

    # Continuous signal: normal, seizure, normal (23 s each).
    parts = [normal[0], seizure[0], normal[1]]
    signal = np.concatenate([recordings[r][1].to_numpy().ravel() for r in parts])
    pd.DataFrame({"eeg": signal.astype(int)}).to_csv(INPUT / "Continuous_example.csv", index=False)
    print(f"Continuous_example.csv: recordings {', '.join(parts)} ({len(signal) // 178} s)")

    # The same signal as an EDF file at 256 Hz, a common EEG export rate.
    resampled = resample_poly(signal.astype(float), 256, 178)
    write_edf(INPUT / "Continuous_example.edf", [Channel("EEG", 256, "uV", resampled)])
    print("Continuous_example.edf: the same signal at 256 Hz")

    # Scalp EEG: 6 minutes of CHB-MIT patient chb10 (left out of the scalp model),
    # seizure at 2:30-4:00. Needs `python -m seizure scalp download`.
    case, name = scalp.EXAMPLE
    if (scalp.DEFAULT_ROOT / case / name).exists():
        scalp.write_example(scalp.DEFAULT_ROOT, case, name, 4468, 360, INPUT / "Scalp_example.edf")
        print(f"Scalp_example.edf: {name}, 6 minutes, seizure at 2:30-4:00")
    else:
        print("Scalp_example.edf: skipped (CHB-MIT not downloaded)")


if __name__ == "__main__":
    main()
