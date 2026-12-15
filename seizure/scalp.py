"""Scalp EEG from the CHB-MIT database (PhysioNet), for training and evaluation.

The UCI dataset the original models use comes from the Bonn database, whose
seizure recordings are intracranial and cut into isolated 23-second pieces.
CHB-MIT is scalp EEG as clinics record it: hour-long continuous EDF files
from 23 cases (22 children and adolescents), 256 Hz, with every seizure's
start and end marked by experts. It lets the models be trained on scalp EEG
and tested the way a monitor is used: on whole recordings of patients the
model has never seen.

Data: Shoeb A. (2009), PhD thesis, MIT; Goldberger A. et al. (2000),
PhysioNet, Circulation 101(23). Open Data Commons Attribution License v1.0.
https://physionet.org/content/chbmit/1.0.0/

``python -m seizure scalp download`` fetches the recordings that contain
seizures (about 6 GB); ``python -m seizure scalp evaluate`` and
``python -m seizure scalp train`` use them.
"""

import concurrent.futures
import math
import re
import urllib.request
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .data import PROJECT_ROOT
from .edf import Channel, read_edf
from .features import SAMPLING_RATE, EEGFeatures

BASE_URL = "https://physionet.org/files/chbmit/1.0.0"
DEFAULT_ROOT = PROJECT_ROOT / "Dataset" / "chbmit"
# The 18 bipolar "double banana" channels recorded in (almost) every file.
CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]  # fmt: skip
# chb21 is the same patient as chb01, recorded 1.5 years later.
SAME_PATIENT = {"chb21": "chb01"}


def patient(case):
    """Patient id of a case such as ``chb21`` (cases of one patient share it)."""
    return SAME_PATIENT.get(case, case)


def parse_summary(text):
    """``{file name: [(start_s, end_s), ...]}`` from a ``chbNN-summary.txt``."""
    seizures, current = {}, None
    starts = []
    for line in text.splitlines():
        if m := re.match(r"\s*File Name:\s*(\S+)", line):
            current = m.group(1)
            seizures[current] = []
        elif current and (m := re.match(r"\s*Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)", line)):
            starts.append(int(m.group(1)))
        elif current and (m := re.match(r"\s*Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)", line)):
            seizures[current].append((starts.pop(0), int(m.group(1))))
    return seizures


def seizure_table(root=DEFAULT_ROOT):
    """``{(case, file): [(start_s, end_s), ...]}`` for every downloaded EDF file."""
    table = {}
    for summary in sorted(Path(root).glob("chb*/chb*-summary.txt")):
        case = summary.parent.name
        for name, intervals in parse_summary(summary.read_text(errors="replace")).items():
            if (summary.parent / name).exists():
                table[(case, name)] = intervals
    return table


def download(root=DEFAULT_ROOT, cases=None, workers=6, log=print):
    """Fetch the summaries and every recording with a seizure; skips files already present."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    records = _fetch(f"{BASE_URL}/RECORDS-WITH-SEIZURES").decode().split()
    wanted = [r for r in records if cases is None or r.split("/")[0] in cases]
    for case in sorted({r.split("/")[0] for r in wanted}):
        path = root / case / f"{case}-summary.txt"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(_fetch(f"{BASE_URL}/{case}/{case}-summary.txt"))

    def get(record):
        path = root / record
        if not path.exists():
            partial = path.with_suffix(".part")
            partial.write_bytes(_fetch(f"{BASE_URL}/{record}"))
            partial.rename(path)
        return record

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for i, record in enumerate(pool.map(get, wanted), 1):
            log(f"{i}/{len(wanted)} {record}")
    return root


def _fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 (fixed https URL)
        return response.read()


def labels_per_second(n_seconds, intervals):
    """1 for each second at least half inside a marked seizure."""
    labels = np.zeros(n_seconds, dtype=np.int8)
    for start, end in intervals:
        labels[start : min(end, n_seconds)] = 1
    return labels


def bipolar(channels, name):
    """The bipolar channel ``name`` (e.g. ``F7-T7``), recorded or derived.

    A few recordings use a referential montage (each electrode against one
    reference, e.g. ``F7-CS2`` or just ``F7``); there ``F7-T7`` is ``F7``
    minus ``T7``. Returns None when neither form is present.
    """
    by_label = {}
    for c in channels:
        by_label.setdefault(c.label.upper(), c)
    if name in by_label:
        return by_label[name]
    electrodes = {}
    for label, c in by_label.items():
        parts = label.split("-")
        if len(parts) == 1 or (len(parts) == 2 and parts[1] in ("CS2", "REF", "AVG")):
            electrodes.setdefault(parts[0].replace("01", "O1"), c)  # "01" is a typo for O1
    a, b = name.split("-")
    if a in electrodes and b in electrodes and electrodes[a].sampling_rate == electrodes[b].sampling_rate:
        n = min(len(electrodes[a].samples), len(electrodes[b].samples))
        x = electrodes[a].samples[:n] - electrodes[b].samples[:n]
        return Channel(name, electrodes[a].sampling_rate, electrodes[a].unit, x)
    return None


def channel_windows(samples, rate):
    """Resample one channel to 178 Hz and cut it into one-second windows."""
    rate_int = int(round(rate))
    g = math.gcd(SAMPLING_RATE, rate_int)
    x = resample_poly(np.asarray(samples, dtype=float), SAMPLING_RATE // g, rate_int // g)
    n = len(x) // SAMPLING_RATE
    return x[: n * SAMPLING_RATE].reshape(n, SAMPLING_RATE)


def file_features(path, intervals):
    """Features of every second and channel of one file.

    Returns ``(features, labels)``: ``features`` is seconds x 18 channels x
    20 features (NaN for channels the file lacks), ``labels`` 0/1 per second.
    """
    channels = read_edf(path)
    n_seconds = None
    blocks = []
    extractor = EEGFeatures()
    for name in CHANNELS:
        c = bipolar(channels, name)
        if c is None:
            blocks.append(None)
            continue
        windows = channel_windows(c.samples, c.sampling_rate)
        n_seconds = len(windows) if n_seconds is None else min(n_seconds, len(windows))
        blocks.append(extractor.transform(windows).astype(np.float32))
    if n_seconds is None:
        raise ValueError(f"{path} has none of the standard channels")
    features = np.full((n_seconds, len(CHANNELS), 20), np.nan, dtype=np.float32)
    for i, block in enumerate(blocks):
        if block is not None:
            features[:, i] = block[:n_seconds]
    return features, labels_per_second(n_seconds, intervals)


def build_cache(root=DEFAULT_ROOT, workers=4, log=print):
    """Compute and store features for every downloaded file; returns the cache folder."""
    root = Path(root)
    cache = root / "features"
    cache.mkdir(exist_ok=True)
    todo = [(c, f, iv) for (c, f), iv in seizure_table(root).items() if not (cache / f"{f}.npz").exists()]
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        jobs = {pool.submit(file_features, root / c / f, iv): f for c, f, iv in todo}
        for i, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            name = jobs[job]
            try:
                features, labels = job.result()
            except (OSError, ValueError) as exc:
                log(f"skipped {name}: {exc}")
                continue
            np.savez(cache / f"{name}.npz", features=features, labels=labels)
            log(f"features {i}/{len(todo)} {name}")
    return cache


def load_cache(root=DEFAULT_ROOT):
    """``[(case, file, features, labels), ...]`` for every cached file, in name order."""
    root = Path(root)
    out = []
    for (case, name), _ in sorted(seizure_table(root).items()):
        path = root / "features" / f"{name}.npz"
        if path.exists():
            with np.load(path) as data:
                out.append((case, name, data["features"], data["labels"]))
    return out
