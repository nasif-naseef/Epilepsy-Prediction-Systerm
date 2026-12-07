"""Minimal reader for EDF and EDF+ files, the usual export format of EEG systems.

Only what seizure detection needs: each signal's label, sampling rate and
samples in physical units (usually µV). Annotation channels are skipped.
Discontinuous EDF+ files (``EDF+D``) are refused, because their records
cannot be joined into one signal without gaps.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ANNOTATIONS = "EDF Annotations"


@dataclass
class Channel:
    label: str
    sampling_rate: float  # Hz
    unit: str
    samples: np.ndarray  # physical values


def _fields(raw, count, width):
    return [raw[i * width : (i + 1) * width].decode("latin-1").strip() for i in range(count)]


def read_edf(path):
    """Return the signal channels of an EDF/EDF+ file as :class:`Channel` objects."""
    data = Path(path).read_bytes()
    if len(data) < 256:
        raise ValueError(f"{path} is too short to be an EDF file")
    try:
        header_bytes = int(data[184:192])
        n_records = int(data[236:244])
        duration = float(data[244:252])
        n_signals = int(data[252:256])
    except ValueError:
        raise ValueError(f"{path} is not a valid EDF file (unreadable header)") from None
    if data[192:197] == b"EDF+D":
        raise ValueError(f"{path} is a discontinuous EDF+ file; export it as continuous (EDF+C)")
    if n_signals <= 0 or header_bytes != 256 * (n_signals + 1):
        raise ValueError(f"{path} is not a valid EDF file (inconsistent header)")

    pos = 256
    columns = {}
    for name, width in [
        ("label", 16),
        ("transducer", 80),
        ("unit", 8),
        ("phys_min", 8),
        ("phys_max", 8),
        ("dig_min", 8),
        ("dig_max", 8),
        ("prefilter", 80),
        ("samples", 8),
        ("reserved", 32),
    ]:
        columns[name] = _fields(data[pos : pos + n_signals * width], n_signals, width)
        pos += n_signals * width
    try:
        per_record = [int(s) for s in columns["samples"]]
        phys_min, phys_max, dig_min, dig_max = (
            np.array([float(v) for v in columns[k]]) for k in ("phys_min", "phys_max", "dig_min", "dig_max")
        )
    except ValueError:
        raise ValueError(f"{path} is not a valid EDF file (unreadable signal header)") from None

    record_size = sum(per_record)
    available = (len(data) - header_bytes) // (2 * record_size)
    if n_records < 0:  # -1: unknown, still being recorded
        n_records = available
    if available < n_records:
        raise ValueError(f"{path} is truncated: {available} of {n_records} data records present")
    if duration <= 0:
        raise ValueError(f"{path} has a record duration of {duration:g} s")

    raw = np.frombuffer(data, dtype="<i2", count=n_records * record_size, offset=header_bytes)
    records = raw.reshape(n_records, record_size)
    channels, start = [], 0
    for i, n in enumerate(per_record):
        block, start = records[:, start : start + n], start + n
        if columns["label"][i] == ANNOTATIONS:
            continue
        scale = (phys_max[i] - phys_min[i]) / ((dig_max[i] - dig_min[i]) or 1)
        samples = (block.reshape(-1).astype(float) - dig_min[i]) * scale + phys_min[i]
        channels.append(Channel(columns["label"][i], n / duration, columns["unit"][i], samples))
    if not channels:
        raise ValueError(f"{path} holds no signals, only annotations")
    return channels


def channel_labels(path):
    """Labels of the signal channels, read from the header only."""
    with open(path, "rb") as f:
        head = f.read(256)
        try:
            n = int(head[252:256])
        except ValueError:
            raise ValueError(f"{path} is not a valid EDF file (unreadable header)") from None
        labels = _fields(f.read(16 * n), n, 16)
    return [label for label in labels if label != ANNOTATIONS]


def pick_channel(channels, channel=None):
    """The channel named ``channel`` (case-insensitive) or numbered (from 1); default the first."""
    if channel is None or channel == "":
        return channels[0]
    text = str(channel).strip()
    for c in channels:
        if c.label.lower() == text.lower():
            return c
    if text.isdigit() and 1 <= int(text) <= len(channels):
        return channels[int(text) - 1]
    names = ", ".join(c.label for c in channels)
    raise ValueError(f"No channel {text!r}; this file has: {names}")


def write_edf(path, channels, record_seconds=1):
    """Write :class:`Channel` objects as a 16-bit EDF file (for tests and conversions).

    Each channel's sampling rate times ``record_seconds`` must be a whole number.
    """
    per_record = [int(round(c.sampling_rate * record_seconds)) for c in channels]
    n_records = min(len(c.samples) // n for c, n in zip(channels, per_record, strict=True))
    n = len(channels)

    def field(values, width):
        return "".join(str(v)[:width].ljust(width) for v in values).encode("latin-1")

    lows = [float(np.min(c.samples)) for c in channels]
    highs = [float(np.max(c.samples)) if np.ptp(c.samples) else lows[i] + 1 for i, c in enumerate(channels)]
    header = (
        field(["0"], 8)
        + field(["X X X X"], 80)
        + field(["Startdate X X X X"], 80)
        + field(["01.01.00", "00.00.00"], 8)
        + field([256 * (n + 1)], 8)
        + field([""], 44)
        + field([n_records], 8)
        + field([f"{record_seconds:g}"], 8)
        + field([n], 4)
        + field([c.label for c in channels], 16)
        + field([""] * n, 80)
        + field([c.unit for c in channels], 8)
        + field([f"{v:.6g}" for v in lows], 8)
        + field([f"{v:.6g}" for v in highs], 8)
        + field([-32768] * n, 8)
        + field([32767] * n, 8)
        + field([""] * n, 80)
        + field(per_record, 8)
        + field([""] * n, 32)
    )
    blocks = []
    for c, k, lo, hi in zip(channels, per_record, lows, highs, strict=True):
        lo, hi = float(f"{lo:.6g}"), float(f"{hi:.6g}")
        x = np.asarray(c.samples[: n_records * k], dtype=float)
        digital = np.clip(np.round((x - lo) / (hi - lo) * 65535 - 32768), -32768, 32767)
        blocks.append(digital.astype("<i2").reshape(n_records, k))
    Path(path).write_bytes(header + np.hstack(blocks).tobytes())
