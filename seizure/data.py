"""Loading and splitting the Epileptic Seizure Recognition dataset.

Each row of the dataset is a one-second EEG segment of 178 samples. The rows
come from 500 recordings, each cut into 23 segments; the ``Unnamed`` column
holds ``X<segment>.<recording id>`` (e.g. ``X21.V1.791``). Label 1 means
seizure activity, labels 2-5 are non-seizure conditions.

Segments of one recording are highly correlated, so train and test sets are
split by recording: otherwise the test score measures memorisation of
recordings the model has already seen.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "Dataset" / "Epileptic Seizure Recognition.csv"

N_FEATURES = 178
FEATURE_COLUMNS = [f"X{i}" for i in range(1, N_FEATURES + 1)]
SEIZURE_LABEL = 1


def load_dataset(path=DEFAULT_DATASET):
    """Return ``(X, y, groups)``.

    ``X`` holds the 178 EEG samples per segment, ``y`` is 1 for seizure and 0
    otherwise, and ``groups`` is the recording each segment came from.
    """
    data = pd.read_csv(path)
    missing = [c for c in FEATURE_COLUMNS + ["y"] if c not in data.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing[:5]}")

    X = data[FEATURE_COLUMNS]
    y = (data["y"] == SEIZURE_LABEL).astype(int)
    if "Unnamed" in data.columns:
        groups = data["Unnamed"].astype(str).str.split(".", n=1).str[1]
    else:
        # Without recording ids every row is its own group.
        groups = pd.Series(np.arange(len(data)), index=data.index)
    return X, y, groups


def recording_folds(X, y, groups, n_splits=5, random_state=42):
    """Yield ``(train_idx, test_idx)`` folds that keep each recording whole.

    Folds are also stratified: every fold gets about the same share of
    seizure recordings. Without that, seizure recordings bunch up in one fold
    and the scores swing wildly between folds.
    """
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return folds.split(X, y, groups)


def train_test_split_by_recording(X, y, groups, n_splits=4, random_state=42):
    """Hold out one of ``n_splits`` stratified recording folds (25% by default)."""
    train_idx, test_idx = next(recording_folds(X, y, groups, n_splits, random_state))
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
