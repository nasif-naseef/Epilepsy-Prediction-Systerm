"""Signal features computed from each one-second EEG segment.

Seizures show up as large, rhythmic, high-energy activity. Summarising each
segment by amplitude statistics, line length, zero crossings and power in the
classic EEG frequency bands lets the classifiers find that pattern much more
easily than from 178 raw samples (cross-validated F1 for AdaBoost rises from
about 0.49 to 0.92), and makes training several times faster.
"""

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew
from sklearn.base import BaseEstimator, TransformerMixin

SAMPLING_RATE = 178  # Hz: each segment is 178 samples, one second
BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma_low": (30, 60),
    "gamma_high": (60, SAMPLING_RATE / 2),
}
_EPS = 1e-12


class EEGFeatures(TransformerMixin, BaseEstimator):
    """Turn raw segments (n_segments x 178) into 20 features per segment."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        freqs, power = welch(X, fs=SAMPLING_RATE, nperseg=SAMPLING_RATE // 2, axis=1)
        band_power = np.column_stack(
            [power[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) for lo, hi in BANDS.values()]
        )
        total_power = power.sum(axis=1, keepdims=True) + _EPS

        std = X.std(axis=1)
        diff = np.diff(X, axis=1)
        centred = X - X.mean(axis=1, keepdims=True)
        zero_crossings = (np.diff(np.sign(centred), axis=1) != 0).sum(axis=1)

        return np.column_stack(
            [
                std,
                np.abs(X).max(axis=1),
                np.ptp(X, axis=1),
                skew(X, axis=1),
                kurtosis(X, axis=1),
                np.abs(diff).sum(axis=1),  # line length
                diff.std(axis=1) / (std + _EPS),  # Hjorth mobility
                zero_crossings,
                np.log(band_power + _EPS),
                band_power / total_power,
            ]
        )

    def get_feature_names_out(self, input_features=None):
        names = [
            "std",
            "max_abs",
            "peak_to_peak",
            "skew",
            "kurtosis",
            "line_length",
            "mobility",
            "zero_crossings",
        ]
        names += [f"log_power_{b}" for b in BANDS] + [f"rel_power_{b}" for b in BANDS]
        return np.array(names, dtype=object)
