"""Live monitoring: classify an EEG stream second by second.

``python -m seizure monitor`` reads one sample per line (or comma-separated
samples) from standard input or a file. Pipe an acquisition program into it,
or replay a recording with ``--realtime``::

    my_eeg_reader | python -m seizure monitor --sampling-rate 256
    python -m seizure monitor --source Input/Continuous_example.csv --realtime

Each second is classified as it completes. Because future seconds are not
known yet, smoothing is a majority over the *last* few seconds rather than a
centred window, so alerts lag the signal by about ``smoothing // 2`` seconds.
"""

import math
import sys
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from .data import FEATURE_COLUMNS, N_FEATURES
from .features import SAMPLING_RATE
from .predict import DEFAULT_SMOOTHING, DEFAULT_THRESHOLD, classify, format_clock, seizure_scores


@dataclass
class Event:
    second: int  # index of the second just classified (0-based)
    seizure: bool  # smoothed state after this second
    score: float  # raw seizure score of this second
    changed: bool  # state differs from the previous second


class Monitor:
    """Turns a stream of samples into one :class:`Event` per completed second."""

    def __init__(
        self, model, sampling_rate=SAMPLING_RATE, smoothing=DEFAULT_SMOOTHING, threshold=DEFAULT_THRESHOLD
    ):
        classify([], threshold)  # validates the threshold
        self.threshold = threshold
        if smoothing < 1:
            raise ValueError("smoothing must be at least 1 second")
        rate = int(round(sampling_rate))
        if rate <= 0 or not math.isclose(rate, sampling_rate):
            raise ValueError("sampling_rate must be a positive whole number of Hz")
        self.model = model
        self.rate = rate
        g = math.gcd(SAMPLING_RATE, rate)
        self._up, self._down = SAMPLING_RATE // g, rate // g
        self._buffer = []
        self._recent = deque(maxlen=smoothing)
        self.second = 0
        self.seizure = False

    def feed(self, samples):
        """Add samples; return the events for every second they complete."""
        self._buffer.extend(float(s) for s in samples)
        windows = []
        while len(self._buffer) >= self.rate:
            window = np.asarray(self._buffer[: self.rate])
            del self._buffer[: self.rate]
            if self.rate != SAMPLING_RATE:
                window = resample_poly(window, self._up, self._down)[:N_FEATURES]
            if not np.isfinite(window).all():
                raise ValueError(f"Missing or infinite sample in second {self.second + len(windows) + 1}")
            windows.append(window)
        if not windows:
            return []

        segments = pd.DataFrame(np.vstack(windows), columns=FEATURE_COLUMNS)
        events = []
        scores = seizure_scores(self.model, segments)
        raw_predictions = classify(scores, self.threshold)
        for raw, score in zip(raw_predictions, scores, strict=True):
            self._recent.append(int(raw))
            # Seizure while more than half of the last seconds say so.
            state = sum(self._recent) * 2 > len(self._recent)
            events.append(Event(self.second, state, float(score), state != self.seizure))
            self.seizure = state
            self.second += 1
        return events


def read_samples(stream):
    """Yield floats from lines of one or more comma-separated numbers.

    A first line that is not numeric (a header) is skipped.
    """
    for line_no, line in enumerate(stream, 1):
        parts = [p for p in line.strip().split(",") if p.strip()]
        try:
            values = [float(p) for p in parts]
        except ValueError:
            if line_no == 1:
                continue
            raise ValueError(f"Line {line_no} is not numeric: {line.strip()[:40]!r}") from None
        yield from values


def run(
    model,
    source,
    sampling_rate=SAMPLING_RATE,
    smoothing=DEFAULT_SMOOTHING,
    realtime=False,
    verbose=False,
    on_change=None,
    out=None,
    threshold=DEFAULT_THRESHOLD,
):
    """Monitor ``source`` (an iterable of text lines) until it ends.

    ``on_change(seizure)`` is called whenever the state flips, e.g. to drive
    LEDs. Returns the number of seconds classified.
    """
    out = out or sys.stdout
    monitor = Monitor(model, sampling_rate, smoothing, threshold)
    batch = []
    started = time.monotonic()

    def flush():
        for event in monitor.feed(batch):
            stamp = format_clock(event.second + 1)
            if event.changed:
                if event.seizure:
                    print(
                        f"[{stamp}] ALERT: seizure-like activity started (score {event.score:.2f})",
                        file=out,
                        flush=True,
                    )
                else:
                    print(f"[{stamp}] seizure-like activity ended", file=out, flush=True)
                if on_change:
                    on_change(event.seizure)
            elif verbose:
                state = "seizure" if event.seizure else "normal"
                print(f"[{stamp}] {state} (score {event.score:.2f})", file=out, flush=True)
        batch.clear()

    for sample in read_samples(source):
        batch.append(sample)
        if len(batch) >= monitor.rate:
            if realtime:
                due = started + (monitor.second + 1) * 1.0
                time.sleep(max(0.0, due - time.monotonic()))
            flush()
    flush()
    return monitor.second
