"""Reading patient recordings and classifying them."""

import pandas as pd

from .data import FEATURE_COLUMNS, N_FEATURES


def load_patient_csv(path):
    """Read a CSV of EEG segments: one row per segment, 178 samples each.

    Columns named X1..X178 are used if present (extra columns such as
    ``Unnamed`` or ``y`` are ignored); otherwise the file must have exactly
    178 numeric columns.
    """
    data = pd.read_csv(path)
    if data.empty:
        raise ValueError(f"{path} has no rows")
    if all(c in data.columns for c in FEATURE_COLUMNS):
        data = data[FEATURE_COLUMNS]
    elif data.shape[1] == N_FEATURES:
        data.columns = FEATURE_COLUMNS
    else:
        raise ValueError(
            f"{path} has {data.shape[1]} columns; expected {N_FEATURES} EEG samples (X1..X{N_FEATURES})"
        )
    try:
        return data.astype(float)
    except ValueError as exc:
        raise ValueError(f"{path} contains non-numeric values") from exc


def predict(model, segments):
    """Return one 0/1 prediction per segment (1 = seizure activity)."""
    return [int(p) for p in model.predict(segments)]
