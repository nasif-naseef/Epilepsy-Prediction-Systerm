"""One call from a recording file to everything the GUI and exports show."""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .features import SAMPLING_RATE
from .predict import (
    DEFAULT_SMOOTHING,
    DEFAULT_THRESHOLD,
    decide,
    load_patient_csv,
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
    model, path, sampling_rate=SAMPLING_RATE, smoothing=DEFAULT_SMOOTHING, threshold=DEFAULT_THRESHOLD
):
    """Load ``path``, classify every second and group seizure seconds into episodes.

    ``sampling_rate`` applies to single-column signals only; files of
    178-sample segments are always read at 178 Hz.
    """
    if pd.read_csv(path, nrows=1).shape[1] != 1:
        sampling_rate = SAMPLING_RATE
    segments = load_patient_csv(path, sampling_rate)
    scores = seizure_scores(model, segments)
    results = decide(scores, segments, smoothing, threshold)
    episodes = [
        Episode(a, b, max(scores[a:b]), sum(scores[a:b]) / (b - a)) for a, b in seizure_intervals(results)
    ]
    return Analysis(str(Path(path)), segments, results, scores, sampling_rate, smoothing, threshold, episodes)
