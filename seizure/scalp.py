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
import json
import math
import re
import urllib.request
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .data import PROJECT_ROOT
from .edf import Channel, read_edf
from .features import SAMPLING_RATE, EEGFeatures
from .predict import seizure_intervals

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


# Detector ------------------------------------------------------------------

MIN_CHANNELS = 6  # fewer standard channels than this: not the montage the model knows


def normalise(features):
    """Subtract each channel's median feature over the recording.

    Amplitude and background rhythm differ a lot between people and
    electrodes; measured against the recording's own baseline, seizures look
    much more alike across patients (leave-patients-out AUC 0.74 -> 0.90).
    """
    with np.errstate(all="ignore"):
        return features - np.nanmedian(features, axis=0, keepdims=True)


def aggregate(features, contexts=(5,)):
    """Per second: the median, maximum and spread over channels of each feature,
    plus their mean over the previous ``contexts`` seconds and the change from it."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # seconds where every channel is missing
        now = np.concatenate(
            [np.nanmedian(features, 1), np.nanmax(features, 1), np.nanstd(features, 1)], axis=1
        )
    now = np.nan_to_num(now)
    cumulative = np.vstack([np.zeros((1, now.shape[1])), np.cumsum(now, axis=0)])
    seconds = np.arange(len(now))
    parts = [now]
    for k in contexts:
        start = np.maximum(0, seconds - k)
        past = (cumulative[seconds] - cumulative[start]) / np.maximum(1, seconds - start)[:, None]
        past[0] = now[0]
        parts += [past, now - past]
    return np.hstack(parts).astype(np.float32)


class ScalpDetector:
    """Seizure detector for multichannel scalp EEG in the 18-channel bipolar montage.

    Unlike the single-channel models it looks at all channels at once and at
    the preceding seconds. Scores are per second, between 0 and 1.
    """

    multichannel = True
    label = "Scalp EEG, 18 channels (CHB-MIT)"

    def __init__(
        self,
        contexts=(5,),
        negatives_per_file=1500,
        smoothing=9,
        threshold=0.7,
        max_iter=300,
        class_weight="balanced",
        random_state=0,
    ):
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.contexts = tuple(contexts)
        self.negatives_per_file = negatives_per_file
        self.smoothing = smoothing  # recommended defaults, from leave-patients-out evaluation
        self.threshold = threshold
        self.random_state = random_state

    def _rows(self, features):
        return aggregate(normalise(features), self.contexts)

    def fit(self, files):
        """Fit on ``[(features, labels), ...]`` from :func:`file_features`."""
        from sklearn.ensemble import HistGradientBoostingClassifier

        rng = np.random.default_rng(self.random_state)
        X, y = [], []
        for features, labels in files:
            rows = self._rows(features)
            negatives = np.flatnonzero(labels == 0)
            keep = np.concatenate(
                [
                    np.flatnonzero(labels == 1),
                    rng.choice(negatives, min(self.negatives_per_file, len(negatives)), replace=False),
                ]
            )
            X.append(rows[keep])
            y.append(labels[keep])
        classifier = HistGradientBoostingClassifier(
            max_iter=self.max_iter, class_weight=self.class_weight, random_state=self.random_state
        )
        self.classifier_ = classifier.fit(np.vstack(X), np.concatenate(y))
        return self

    def score_features(self, features):
        """Seizure score per second from ``seconds x 18 x 20`` features."""
        return self.classifier_.predict_proba(self._rows(features))[:, 1]

    def recording_features(self, channels):
        """Features of an EDF's channels (from :func:`read_edf`), and how many were usable."""
        extractor = EEGFeatures()
        blocks = {}
        for i, name in enumerate(CHANNELS):
            c = bipolar(channels, name)
            if c is not None:
                blocks[i] = extractor.transform(channel_windows(c.samples, c.sampling_rate))
        if len(blocks) < MIN_CHANNELS:
            found = ", ".join(c.label for c in channels[:8])
            raise ValueError(
                f"The scalp model needs EEG in the standard bipolar montage (FP1-F7, F7-T7, …); "
                f"only {len(blocks)} of its 18 channels were found ({found}…)"
            )
        n_seconds = min(len(b) for b in blocks.values())
        features = np.full((n_seconds, len(CHANNELS), 20), np.nan, dtype=np.float32)
        for i, block in blocks.items():
            features[:, i] = block[:n_seconds]
        return features, len(blocks)


def leave_patients_out(files, detector_factory, n_splits=4, log=print):
    """Score every file with a detector trained on other patients only.

    ``files`` is ``[(case, name, features, labels), ...]``. Returns
    ``[(case, name, labels, scores), ...]``.
    """
    from sklearn.model_selection import GroupKFold

    groups = [patient(case) for case, *_ in files]
    out = []
    for i, (train_idx, test_idx) in enumerate(GroupKFold(n_splits).split(files, groups=groups), 1):
        held_out = sorted({groups[j] for j in test_idx})
        log(f"fold {i}/{n_splits}: testing on {', '.join(held_out)}")
        detector = detector_factory().fit([(files[j][2], files[j][3]) for j in train_idx])
        for j in test_idx:
            case, name, features, labels = files[j]
            out.append((case, name, labels, detector.score_features(features)))
    return out


def summarise(scored, threshold, smoothing, causal=False):
    """Pooled results over separate recordings at one setting.

    Returns seizures, seizures caught, false alarms per hour, median delay in
    seconds, and per-second sensitivity and specificity.
    """
    from .events import event_metrics
    from .predict import classify, smooth

    seizures = caught = 0
    false_alarms = normal_hours = 0.0
    delays = []
    tp = fn = tn = fp = 0
    for _, _, labels, scores in scored:
        m = event_metrics(labels, scores, threshold, smoothing, causal=causal)
        seizures += m["seizures"]
        caught += round(m["detected"] * m["seizures"]) if m["seizures"] else 0
        hours = (labels == 0).sum() / 3600
        normal_hours += hours
        false_alarms += m["false_alarms_per_hour"] * hours
        if not np.isnan(m["median_delay_s"]):
            delays.append(m["median_delay_s"])
        predicted = np.asarray(smooth(classify(scores, threshold), smoothing))
        tp += int(((predicted == 1) & (labels == 1)).sum())
        fn += int(((predicted == 0) & (labels == 1)).sum())
        tn += int(((predicted == 0) & (labels == 0)).sum())
        fp += int(((predicted == 1) & (labels == 0)).sum())
    return {
        "seizures": seizures,
        "caught": caught,
        "detected": caught / seizures if seizures else float("nan"),
        "false_alarms_per_hour": false_alarms / normal_hours if normal_hours else float("nan"),
        "median_delay_s": float(np.median(delays)) if delays else float("nan"),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
    }


# Commands ------------------------------------------------------------------

THRESHOLDS = (0.3, 0.5, 0.7, 0.8, 0.9)
SMOOTHINGS = (1, 5, 9, 15)


def evaluate_report(root=DEFAULT_ROOT, out="reports/scalp.md", log=print, baseline=None):
    """Leave-patients-out evaluation on CHB-MIT; writes a Markdown report.

    ``baseline`` is an optional single-channel model (e.g. the UCI Gradient
    Boosting model) scored on the same recordings for comparison: its score
    per second is the median over channels.
    """
    from sklearn.metrics import roc_auc_score

    files = load_cache(root)
    if not files:
        raise FileNotFoundError(
            f"No cached CHB-MIT features in {root}; run `python -m seizure scalp download`"
        )
    scored = leave_patients_out(files, ScalpDetector, log=log)
    hours = sum(len(labels) for *_, labels in files) / 3600
    lines = [
        "# Scalp EEG evaluation (CHB-MIT)",
        "",
        f"{len(files)} recordings ({hours:.0f} hours) from {len({patient(c) for c, *_ in files})} patients, "
        f"{sum(len(seizure_intervals(labels.tolist())) for *_, labels in files)} seizures marked by experts. "
        "Four folds **by patient**: every recording is scored by a model that never saw that patient. "
        "Results are pooled over all held-out recordings. A false alarm is a detected episode with no "
        "seizure second in it; delay is from the marked onset to the first detected second.",
        "",
    ]
    rows = [("Scalp model (this project, all 18 channels)", scored)]
    if baseline is not None:
        rows.append(("UCI/Bonn Gradient Boosting (median over channels)", _baseline_scores(baseline, files)))
    lines += ["| Model | AUC |", "|---|---:|"]
    for name, s in rows:
        y = np.concatenate([labels for _, _, labels, _ in s])
        lines.append(f"| {name} | {roc_auc_score(y, np.concatenate([x for *_, x in s])):.3f} |")
    for name, s in rows:
        lines += [
            "",
            f"## {name}",
            "",
            "Offline analysis of recorded files (centred smoothing):",
            "",
            "| Smoothing | Threshold | Seizures caught | False alarms / hour | Median delay | "
            "Sensitivity | Specificity |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for w in SMOOTHINGS:
            for t in THRESHOLDS:
                m = summarise(s, t, w)
                lines.append(
                    f"| {w} s | {t:.1f} | {m['caught']}/{m['seizures']} ({m['detected']:.0%}) | "
                    f"{m['false_alarms_per_hour']:.2f} | {m['median_delay_s']:.0f} s | "
                    f"{m['sensitivity']:.1%} | {m['specificity']:.2%} |"
                )
    detector = ScalpDetector()
    m = summarise(scored, detector.threshold, detector.smoothing)
    lines += [
        "",
        f"## Per patient (scalp model, smoothing {detector.smoothing} s, threshold {detector.threshold})",
        "",
        "| Patient | Recordings | Seizures caught | False alarms / hour | Median delay |",
        "|---|---:|---:|---:|---:|",
    ]
    for pid in sorted({patient(c) for c, *_ in scored}):
        mine = [s for s in scored if patient(s[0]) == pid]
        r = summarise(mine, detector.threshold, detector.smoothing)
        delay = "–" if np.isnan(r["median_delay_s"]) else f"{r['median_delay_s']:.0f} s"
        lines.append(
            f"| {pid} | {len(mine)} | {r['caught']}/{r['seizures']} | "
            f"{r['false_alarms_per_hour']:.2f} | {delay} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        f"- The scalp model's defaults (smoothing {detector.smoothing} s, threshold "
        f"{detector.threshold}) catch {m['detected']:.0%} of seizures in patients it has not seen, "
        f"with {m['false_alarms_per_hour']:.1f} false alarms per hour of EEG.",
        "- Each recording is normalised against its own median, so the model needs a few minutes "
        "of EEG for a stable baseline and is meant for recorded files, not the live monitor.",
        "- CHB-MIT patients are children and adolescents with drug-resistant epilepsy, recorded "
        "in one hospital. Results on other people and equipment will differ.",
        "- Only recordings that contain seizures are used (about 140 hours); recordings without "
        "seizures would refine the false-alarm estimate.",
        "",
    ]
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    # The summary at the default settings is saved with the trained model.
    path.with_suffix(".json").write_text(json.dumps(m, indent=2))
    log(f"Report written to {path}")
    return scored, path


def _baseline_scores(model, files):
    classifier = model.steps[-1][1]  # features are already computed
    out = []
    for case, name, features, labels in files:
        T, C, F = features.shape
        flat = features.reshape(T * C, F)
        ok = ~np.isnan(flat).any(axis=1)
        scores = np.full(T * C, np.nan)
        scores[ok] = classifier.predict_proba(flat[ok])[:, 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out.append((case, name, labels, np.nan_to_num(np.nanmedian(scores.reshape(T, C), axis=1))))
    return out


# Patients left out of the shipped model: Input/Scalp_example.edf comes from them.
EXAMPLE_PATIENTS = ("chb10",)
EXAMPLE = ("chb10", "chb10_38.edf")


def train_detector(root=DEFAULT_ROOT, exclude=(), metrics=None, log=print, report="reports/scalp.json"):
    """Fit the scalp detector on every cached recording except ``exclude`` patients and save it.

    ``metrics`` default to the patient-held-out results saved by :func:`evaluate_report`.
    """
    from .training import save_model

    if metrics is None and Path(report).exists():
        metrics = json.loads(Path(report).read_text())

    files = [f for f in load_cache(root) if patient(f[0]) not in exclude]
    log(f"Training on {len(files)} recordings from {len({patient(f[0]) for f in files})} patients")
    detector = ScalpDetector().fit([(features, labels) for _, _, features, labels in files])
    path = save_model(detector, "scalp", metrics)
    log(f"Saved to {path}")
    return detector, path


def write_example(root, case, name, start_s, seconds, out):
    """Write an excerpt of a CHB-MIT recording (the 18 standard channels) as EDF."""
    from .edf import write_edf

    channels = read_edf(Path(root) / case / name)
    excerpt = []
    for label in CHANNELS:
        c = bipolar(channels, label)
        if c is not None:
            r = int(c.sampling_rate)
            excerpt.append(
                Channel(label, c.sampling_rate, c.unit, c.samples[start_s * r : (start_s + seconds) * r])
            )
    write_edf(out, excerpt)
    return out
