"""Seizure-level (event) evaluation.

Per-second scores say little about how a monitor behaves. What matters is
how many seizures it catches, how quickly, and how often it raises a false
alarm. Recordings in this dataset are only 23 seconds long, so held-out
recordings are joined in random order into one long stream (each recording's
segments kept in time order) and the detector is run over it.

The joins between recordings are artificial: a real seizure starts and ends
within one recording. Treat these numbers as a comparison between models and
settings, not as clinical performance.
"""

import numpy as np
import pandas as pd

from .data import DEFAULT_DATASET
from .predict import classify, seizure_intervals, smooth


def segment_numbers(dataset=DEFAULT_DATASET):
    """Position (1-23) of each row's segment within its recording.

    Files without the ``Unnamed`` column (``X<segment>.<recording>``) have no
    recording structure; every row is then its own one-segment recording.
    """
    data = pd.read_csv(dataset, usecols=lambda c: c == "Unnamed")
    if "Unnamed" not in data.columns:
        return pd.Series(1, index=range(len(data)))
    names = data["Unnamed"].astype(str)
    return names.str.split(".").str[0].str[1:].astype(int)


def stream_order(groups, positions, random_state=0):
    """Row positions forming one stream: recordings shuffled, segments in order."""
    rng = np.random.default_rng(random_state)
    recordings = np.array(groups.unique(), dtype=object)
    rng.shuffle(recordings)
    frame = pd.DataFrame({"g": groups.to_numpy(), "pos": positions.to_numpy()})
    rank = {rec: i for i, rec in enumerate(recordings)}
    frame["rank"] = frame["g"].map(rank)
    return frame.sort_values(["rank", "pos"]).index.to_numpy()


def event_metrics(y_true, scores, threshold=0.5, smoothing=3, causal=False):
    """Seizure-level results of thresholding and smoothing ``scores`` along a stream.

    ``causal=True`` smooths over the last ``smoothing`` seconds only, as the
    live monitor must; otherwise over a centred window, as for recorded files.
    Returns a dict with the number of true seizures, the share detected
    (any overlap), false alarms per hour of non-seizure EEG, and the median
    delay in seconds from seizure onset to the first detected second.
    """
    y_true = np.asarray(y_true, dtype=int)
    raw = classify(scores, threshold)
    pred = _trailing_majority(raw, smoothing) if causal else smooth(raw, smoothing)
    pred = np.asarray(pred, dtype=int)

    true_events = seizure_intervals(y_true.tolist())
    detected_events = seizure_intervals(pred.tolist())
    caught, delays = 0, []
    for start, end in true_events:
        hits = np.flatnonzero(pred[start:end])
        if hits.size:
            caught += 1
            delays.append(int(hits[0]))
    false_alarms = sum(1 for start, end in detected_events if not y_true[start:end].any())
    normal_hours = (y_true == 0).sum() / 3600
    return {
        "seizures": len(true_events),
        "detected": caught / len(true_events) if true_events else float("nan"),
        "false_alarms_per_hour": false_alarms / normal_hours if normal_hours else float("nan"),
        "median_delay_s": float(np.median(delays)) if delays else float("nan"),
    }


def _trailing_majority(raw, window):
    """Seizure while more than half of the last ``window`` seconds say so."""
    out, recent = [], []
    for r in raw:
        recent = (recent + [r])[-window:]
        out.append(int(sum(recent) * 2 > len(recent)))
    return out
