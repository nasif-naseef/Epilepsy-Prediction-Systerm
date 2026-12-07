"""Seizure detection from single-channel EEG segments.

The GUI (``main.py``) and the command line (``python -m seizure``) both use
this package, so training and prediction behave the same everywhere.
"""

from .analysis import Analysis, Episode, analyze
from .data import N_FEATURES, load_dataset, train_test_split_by_recording
from .models import MODELS
from .plotting import plot_recording
from .predict import (
    DISCLAIMER,
    format_clock,
    load_patient_csv,
    load_recording,
    predict,
    segment_signal,
    seizure_intervals,
    seizure_scores,
)
from .training import evaluate, load_model, save_model, train

__all__ = [
    "Analysis",
    "Episode",
    "analyze",
    "N_FEATURES",
    "MODELS",
    "load_dataset",
    "train_test_split_by_recording",
    "load_patient_csv",
    "load_recording",
    "predict",
    "seizure_scores",
    "seizure_intervals",
    "DISCLAIMER",
    "format_clock",
    "plot_recording",
    "segment_signal",
    "train",
    "evaluate",
    "save_model",
    "load_model",
]
