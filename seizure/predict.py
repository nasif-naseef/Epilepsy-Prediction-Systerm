"""Reading patient recordings and classifying them."""

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

from .data import FEATURE_COLUMNS, N_FEATURES
from .features import SAMPLING_RATE

DISCLAIMER = "Research prototype: not a medical device. Do not use for diagnosis."


def load_patient_csv(path, sampling_rate=SAMPLING_RATE):
    """Read EEG from a CSV and return one-second segments of 178 samples.

    Two layouts are accepted:

    * **Segments:** one row per segment, in columns ``X1``..``X178`` (other
      columns such as ``Unnamed`` or ``y`` are ignored) or in exactly 178
      unnamed columns. Must already be at 178 Hz.
    * **Continuous signal:** a single column of samples, any length, with or
      without a header. It is resampled from ``sampling_rate`` to 178 Hz and
      cut into one-second segments; a trailing partial second is dropped.
    """
    data = pd.read_csv(path)
    if data.shape[1] == 1:
        signal = _single_column(path, data)
        return segment_signal(signal, sampling_rate)

    if data.empty:
        raise ValueError(f"{path} has no rows")
    if sampling_rate != SAMPLING_RATE:
        raise ValueError(
            "Segment files must already be at 178 Hz; resampling only applies to single-column signals"
        )
    if all(c in data.columns for c in FEATURE_COLUMNS):
        data = data[FEATURE_COLUMNS]
    elif data.shape[1] == N_FEATURES:
        data.columns = FEATURE_COLUMNS
    else:
        raise ValueError(
            f"{path} has {data.shape[1]} columns; expected {N_FEATURES} EEG samples "
            f"(X1..X{N_FEATURES}) or a single column holding a continuous signal"
        )
    return _validated(data, path)


def is_edf(path):
    return Path(path).suffix.lower() in (".edf", ".edf+")


def load_recording(path, sampling_rate=SAMPLING_RATE, channel=None):
    """One-second segments from a CSV (see :func:`load_patient_csv`) or an EDF file.

    For EDF the sampling rate comes from the file and ``channel`` picks the
    signal by name or number (default: the first). The segments' ``attrs``
    record the ``sampling_rate`` used and, for EDF, the ``channel`` label.
    """
    if is_edf(path):
        from .edf import pick_channel, read_edf

        picked = pick_channel(read_edf(path), channel)
        segments = segment_signal(picked.samples, picked.sampling_rate)
        segments.attrs.update(sampling_rate=picked.sampling_rate, channel=picked.label)
        return segments
    if channel not in (None, ""):
        raise ValueError("Channels can only be chosen in EDF files; a CSV holds a single signal")
    if pd.read_csv(path, nrows=1).shape[1] != 1:
        sampling_rate = SAMPLING_RATE  # segment files are always 178 Hz
    segments = load_patient_csv(path, sampling_rate)
    segments.attrs["sampling_rate"] = sampling_rate
    return segments


def _single_column(path, data):
    """Values of a one-column CSV, whether or not its first line is a header."""
    column = data.columns[0]
    try:
        first = [float(column)]  # no header: pandas used the first sample as a name
    except ValueError:
        first = []
    values = pd.to_numeric(data.iloc[:, 0], errors="coerce")
    if values.isna().any():
        bad = int(values.isna().idxmax()) + 2
        raise ValueError(f"{path} has a missing or non-numeric value on line {bad}")
    return np.concatenate([first, values.to_numpy(dtype=float)])


def segment_signal(signal, sampling_rate=SAMPLING_RATE):
    """Resample a 1-D signal to 178 Hz and cut it into one-second segments."""
    signal = np.asarray(signal, dtype=float)
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive")
    if sampling_rate != SAMPLING_RATE:
        rate = int(round(sampling_rate))
        if not math.isclose(rate, sampling_rate):
            raise ValueError("sampling_rate must be a whole number of Hz")
        g = math.gcd(SAMPLING_RATE, rate)
        signal = resample_poly(signal, SAMPLING_RATE // g, rate // g)
    n_segments = len(signal) // N_FEATURES
    if n_segments == 0:
        raise ValueError(f"The signal is shorter than one second ({len(signal)} samples at 178 Hz)")
    leftover = len(signal) - n_segments * N_FEATURES
    if leftover:
        warnings.warn(f"Dropped the last {leftover} samples (an incomplete second)", stacklevel=2)
    segments = signal[: n_segments * N_FEATURES].reshape(n_segments, N_FEATURES)
    segments = _validated(pd.DataFrame(segments, columns=FEATURE_COLUMNS), "signal")
    # Consecutive rows are neighbouring seconds, so smoothing over time is valid.
    segments.attrs["continuous"] = True
    return segments


def _validated(data, source):
    try:
        data = data.astype(float)
    except ValueError as exc:
        raise ValueError(f"{source} contains non-numeric values") from exc
    bad = ~np.isfinite(data.to_numpy())
    if bad.any():
        row, col = np.argwhere(bad)[0]
        raise ValueError(
            f"{source} has a missing or infinite value in segment {row + 1}, column {data.columns[col]}"
        )
    return data


DEFAULT_SMOOTHING = 3
DEFAULT_THRESHOLD = 0.5


def classify(scores, threshold=DEFAULT_THRESHOLD):
    """0/1 per score: 1 when the seizure score is above ``threshold``.

    At the default 0.5 this equals each model's own ``predict()``. A lower
    threshold catches more seizures at the cost of more false alarms (see the
    threshold table in the evaluation report).
    """
    if not 0 < threshold < 1:
        raise ValueError("The threshold must be between 0 and 1")
    return [int(s > threshold) for s in scores]


def predict(model, segments, smoothing=DEFAULT_SMOOTHING, threshold=DEFAULT_THRESHOLD):
    """Return one 0/1 prediction per segment (1 = seizure activity).

    A segment counts as seizure when its score (:func:`seizure_scores`) is
    above ``threshold``. For continuous recordings (from a single-column
    signal) each prediction is then the majority over a ``smoothing``-second
    window centred on it. That removes isolated one-second blips: in
    cross-validation over joined held-out recordings, a 3-second window cut
    false alarm episodes by about 40% and slightly raised both sensitivity
    and specificity. It also removes seizure activity shorter than
    ``smoothing // 2 + 1`` seconds. ``smoothing=1`` turns it off. Separate
    segments are never smoothed.
    """
    return decide(seizure_scores(model, segments), segments, smoothing, threshold)


def decide(scores, segments, smoothing=DEFAULT_SMOOTHING, threshold=DEFAULT_THRESHOLD):
    """Predictions from already computed scores (see :func:`predict`)."""
    raw = classify(scores, threshold)
    if segments.attrs.get("continuous"):
        return smooth(raw, smoothing)
    return raw


def smooth(results, window=DEFAULT_SMOOTHING):
    """Majority vote over a centred window of ``window`` (odd) predictions."""
    if window < 1 or window % 2 == 0:
        raise ValueError("The smoothing window must be an odd number of seconds")
    if window == 1 or not results:
        return list(results)
    return median_filter(np.asarray(results, dtype=int), size=window, mode="nearest").tolist()


def seizure_scores(model, segments):
    """Return a 0-1 seizure score per segment.

    The model's probability where it has one; for majority-vote models, the
    share of member models voting "seizure".
    """
    if getattr(model, "multichannel", False):
        raise ValueError(f"{model.label} scores whole multichannel EDF recordings; use analyze()")
    if hasattr(model, "predict_proba"):
        return model.predict_proba(segments)[:, 1].tolist()
    if hasattr(model, "vote_share"):
        return model.vote_share(segments).tolist()
    # A hard VotingClassifier, possibly at the end of a Pipeline: transform()
    # returns each member's predicted class.
    steps = [step for _, step in model.steps] if hasattr(model, "steps") else [model]
    features = segments
    for step in steps[:-1]:
        features = step.transform(features)
    return steps[-1].transform(features).astype(float).mean(axis=1).tolist()


def seizure_intervals(results):
    """Merge consecutive seizure segments into ``(start_s, end_s)`` intervals.

    Segments are one second long, so segment ``i`` (0-based) spans seconds
    ``i`` to ``i + 1``.
    """
    intervals = []
    for i, r in enumerate(results):
        if not r:
            continue
        if intervals and intervals[-1][1] == i:
            intervals[-1] = (intervals[-1][0], i + 1)
        else:
            intervals.append((i, i + 1))
    return intervals


def format_clock(seconds):
    """Seconds as m:ss."""
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"
