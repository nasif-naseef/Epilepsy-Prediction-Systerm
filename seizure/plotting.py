"""Charts of classified recordings (no GUI toolkit needed)."""

import numpy as np
from matplotlib.figure import Figure

from .predict import seizure_intervals

SEIZURE_COLOUR = "#c62828"
SIGNAL_COLOUR = "#37474f"
MAX_POINTS = 60_000  # longer signals are drawn as a min/max envelope


def plot_recording(segments, results, scores, fig=None):
    """EEG over time with seizure seconds shaded, and the score per second.

    Draws into ``fig`` (cleared first) when given, otherwise a new figure.
    """
    if fig is None:
        fig = Figure(figsize=(8, 4), dpi=100)
    fig.clear()
    fig.set_layout_engine("constrained")  # keeps axis labels visible at any size
    signal = segments.to_numpy().ravel()
    rate = segments.shape[1]
    continuous = bool(segments.attrs.get("continuous"))

    eeg, score = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    times, low, high = _envelope(signal, rate)
    if low is None:
        eeg.plot(times, signal, color=SIGNAL_COLOUR, linewidth=0.6)
    else:
        eeg.fill_between(times, low, high, color=SIGNAL_COLOUR, linewidth=0)
    for start, end in seizure_intervals(results):
        eeg.axvspan(start, end, color=SEIZURE_COLOUR, alpha=0.15, linewidth=0)
    if not continuous:
        # Rows of a segment file are unrelated recordings: mark the joins.
        for boundary in range(1, len(results)):
            eeg.axvline(boundary, color="#b0bec5", linewidth=0.6)
    eeg.set_ylabel("EEG amplitude")

    score.fill_between(
        np.arange(len(scores) + 1), scores + scores[-1:], step="post", color=SEIZURE_COLOUR, alpha=0.25
    )
    score.step(np.arange(len(scores) + 1), scores + scores[-1:], where="post", color=SEIZURE_COLOUR)
    score.axhline(0.5, color="#90a4ae", linestyle="--", linewidth=0.8)
    score.set_ylim(0, 1.05)
    score.set_yticks([0, 0.5, 1])
    score.set_ylabel("Seizure\nscore")
    score.set_xlabel("Time (s)" if continuous else "Segment (1 s each)")
    score.set_xlim(0, len(results))

    for ax in (eeg, score):
        ax.tick_params(labelsize=8)
        ax.xaxis.label.set_size(9)
        ax.yaxis.label.set_size(9)
        ax.grid(alpha=0.25, linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return fig


def _envelope(signal, rate):
    """Times plus min/max per bin for long signals, else ``(times, None, None)``."""
    if len(signal) <= MAX_POINTS:
        return np.arange(len(signal)) / rate, None, None
    bins = MAX_POINTS // 2
    size = int(np.ceil(len(signal) / bins))
    padded = np.pad(signal, (0, size * bins - len(signal)), mode="edge").reshape(bins, size)
    return np.arange(bins) * size / rate, padded.min(axis=1), padded.max(axis=1)
