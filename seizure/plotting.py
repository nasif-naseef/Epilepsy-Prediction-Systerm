"""Charts of classified recordings (no GUI toolkit needed)."""

import numpy as np
from matplotlib.figure import Figure

from .predict import seizure_intervals


def plot_recording(segments, results, scores):
    """EEG over time with seizure seconds shaded, and the score per second."""
    signal = segments.to_numpy().ravel()
    seconds = np.arange(len(signal)) / segments.shape[1]
    fig = Figure(figsize=(8, 4), dpi=100)
    eeg, score = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    eeg.plot(seconds, signal, color="#333", linewidth=0.6)
    for start, end in seizure_intervals(results):
        eeg.axvspan(start, end, color="tab:red", alpha=0.2, linewidth=0)
    eeg.set_ylabel("EEG amplitude")
    eeg.set_title("Shaded: seizure-like activity", fontsize=9, loc="left")
    score.step(np.arange(len(scores) + 1), scores + scores[-1:], where="post", color="tab:red")
    score.axhline(0.5, color="#999", linestyle="--", linewidth=0.8)
    score.set_ylim(-0.05, 1.05)
    score.set_ylabel("Score")
    score.set_xlabel("Time (s)")
    score.set_xlim(0, len(results))
    fig.tight_layout()
    return fig

