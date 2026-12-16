"""One call from a recording file to everything the GUI and exports show."""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .features import SAMPLING_RATE
from .predict import (
    DEFAULT_SMOOTHING,
    DEFAULT_THRESHOLD,
    decide,
    load_recording,
    seizure_intervals,
    seizure_scores,
)


@dataclass
class Episode:
    start: int  # second, inclusive
    end: int  # second, exclusive
    peak_score: float
    mean_score: float

    @property
    def duration(self):
        return self.end - self.start


@dataclass
class Analysis:
    source: str
    segments: pd.DataFrame
    results: list  # 0/1 per second, after smoothing
    scores: list  # raw 0-1 seizure score per second
    sampling_rate: float
    smoothing: int
    threshold: float = DEFAULT_THRESHOLD
    episodes: list = field(default_factory=list)

    @property
    def continuous(self):
        """True for a single-column signal (rows are consecutive seconds)."""
        return bool(self.segments.attrs.get("continuous"))

    @property
    def channel(self):
        """The EDF channel analysed, or None for CSV files."""
        return self.segments.attrs.get("channel")

    @property
    def channels_used(self):
        """How many channels a multichannel model combined (None for single-channel models)."""
        return self.segments.attrs.get("channels_used")

    @property
    def seconds(self):
        return len(self.results)

    @property
    def seizure_seconds(self):
        return sum(self.results)

    @property
    def peak_score(self):
        return max(self.scores) if self.scores else 0.0

    def table(self):
        """Per-second results, for CSV export."""
        return pd.DataFrame(
            {
                "start_s": range(self.seconds),
                "end_s": range(1, self.seconds + 1),
                "seizure": self.results,
                "score": [round(s, 4) for s in self.scores],
            }
        )


def analyze(
    model,
    path,
    sampling_rate=SAMPLING_RATE,
    smoothing=DEFAULT_SMOOTHING,
    threshold=DEFAULT_THRESHOLD,
    channel=None,
):
    """Load ``path``, classify every second and group seizure seconds into episodes.

    ``sampling_rate`` applies to single-column CSV signals only: files of
    178-sample segments are always 178 Hz, and EDF files state their own
    rate. ``channel`` picks the EDF signal (name or number, default first).
    """
    if getattr(model, "multichannel", False):
        segments, scores = _multichannel(model, path, channel)
    else:
        segments = load_recording(path, sampling_rate, channel)
        scores = seizure_scores(model, segments)
    results = decide(scores, segments, smoothing, threshold)
    episodes = [
        Episode(a, b, max(scores[a:b]), sum(scores[a:b]) / (b - a)) for a, b in seizure_intervals(results)
    ]
    return Analysis(
        str(Path(path)),
        segments,
        results,
        scores,
        segments.attrs["sampling_rate"],
        smoothing,
        threshold,
        episodes,
    )


def _multichannel(model, path, channel):
    """Scores from every channel of an EDF; segments of one channel for display."""
    from .edf import read_edf
    from .predict import is_edf, segment_signal

    if not is_edf(path):
        raise ValueError(f"{model.label} needs a multichannel EDF recording, not a CSV file")
    channels = read_edf(path)
    features, used = model.recording_features(channels)
    scores = model.score_features(features).tolist()
    from .edf import pick_channel

    shown = pick_channel(channels, channel)
    segments = segment_signal(shown.samples, shown.sampling_rate).iloc[: len(scores)]
    scores = scores[: len(segments)]
    segments.attrs.update(
        sampling_rate=shown.sampling_rate, channel=shown.label, channels_used=used, continuous=True
    )
    return segments, scores
