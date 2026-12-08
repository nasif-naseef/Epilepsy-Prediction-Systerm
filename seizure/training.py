"""Training, evaluating and saving models."""

import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data import (
    DEFAULT_DATASET,
    PROJECT_ROOT,
    load_dataset,
    recording_folds,
    train_test_split_by_recording,
)
from .models import MODELS, RANDOM_STATE, PrefitMajorityVote

MODEL_DIR = PROJECT_ROOT / "Classifier"


def model_path(model_id, model_dir=MODEL_DIR):
    return Path(model_dir) / f"{model_id}.joblib"


def save_model(model, model_id, metrics=None, model_dir=MODEL_DIR):
    path = model_path(model_id, model_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_id": model_id,
            "model": model,
            "metrics": metrics or {},
            "sklearn_version": sklearn.__version__,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        path,
        compress=3,
    )
    return path


def load_model_info(path):
    """Load a file saved by :func:`save_model` and return its contents as a dict.

    Only load files you trust: loading runs code stored in the file.
    """
    saved = joblib.load(path)
    if not isinstance(saved, dict) or "model" not in saved:
        raise ValueError(f"{path} was not saved by this app")
    trained_with = saved.get("sklearn_version")
    if trained_with and trained_with.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        warnings.warn(
            f"{Path(path).name} was trained with scikit-learn {trained_with} but "
            f"{sklearn.__version__} is installed; retrain it if predictions look wrong.",
            stacklevel=2,
        )
    return saved


def load_model(path):
    """Return ``(model_id, model)`` from a file saved by :func:`save_model`."""
    saved = load_model_info(path)
    return saved["model_id"], saved["model"]


def evaluate(model, X, y):
    """Scores on held-out data. Sensitivity is the share of seizures caught."""
    return score_predictions(y, model.predict(X))


def score_predictions(y, y_pred):
    """Accuracy, sensitivity, specificity and F1 of 0/1 predictions."""
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, y_pred),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "f1": f1_score(y, y_pred, zero_division=0),
    }


def augment_amplitude(X, y, copies=2, low=0.5, high=2.0, random_state=RANDOM_STATE):
    """Append ``copies`` of the data, each segment rescaled by a random factor.

    Factors are log-uniform in ``[low, high]``. Different EEG equipment
    records at different gains; without this, doubling the amplitude of
    held-out recordings dropped Gradient Boosting's specificity from 99% to
    83%. With it, the same test keeps 94%, and cross-validated scores at the
    original amplitude stay the same or rise slightly.
    """
    rng = np.random.default_rng(random_state)
    Xs, ys = [X], [y]
    for _ in range(copies):
        factors = np.exp(rng.uniform(np.log(low), np.log(high), len(X)))
        Xs.append(X.mul(factors, axis=0))
        ys.append(y)
    return pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True)


def fit_balanced(model, X, y):
    """Fit on a class-balanced, amplitude-augmented copy of the training data.

    Oversampling and augmentation are applied to training data only, so
    evaluation data keeps the real class mix and never contains copies of
    training rows.
    """
    X_bal, y_bal = RandomOverSampler(random_state=RANDOM_STATE).fit_resample(X, y)
    return model.fit(*augment_amplitude(X_bal, y_bal))


def _fit_spec(model_id, X, y):
    """Fit a fresh ``model_id`` (and, for ensembles, fresh members)."""
    spec = MODELS[model_id]
    if spec.members:
        members = [(m, _fit_spec(m, X, y)) for m in spec.members]
        return PrefitMajorityVote(members).fit(X, y)
    return fit_balanced(spec.build(), X, y)


def train(model_id, dataset=DEFAULT_DATASET, model_dir=MODEL_DIR, log=print):
    """Train ``model_id``, save it and return ``(model, test_metrics, path)``.

    One stratified quarter of the recordings is held out to score the model.
    An ensemble reuses its members' saved models, training missing ones first.
    """
    spec = MODELS[model_id]
    X, y, groups = load_dataset(dataset)
    X_train, X_test, y_train, y_test = train_test_split_by_recording(X, y, groups)

    if spec.members:
        members = []
        for member_id in spec.members:
            path = model_path(member_id, model_dir)
            if not path.exists():
                log(f"{MODELS[member_id].label} is not trained yet; training it first.")
                train(member_id, dataset, model_dir, log)
            members.append((member_id, load_model(path)[1]))
        model = PrefitMajorityVote(members).fit(X_train, y_train)
    else:
        log(f"Training {spec.label} on {len(X_train)} segments (plus balanced, rescaled copies)...")
        model = fit_balanced(spec.build(), X_train, y_train)

    metrics = evaluate(model, X_test, y_test)
    path = save_model(model, model_id, metrics, model_dir)
    log(f"{spec.label}: " + format_metrics(metrics))
    return model, metrics, path


def cross_validate(model_id, dataset=DEFAULT_DATASET, n_splits=5, log=print):
    """Score ``model_id`` over ``n_splits`` recording folds; nothing is saved.

    Returns ``{metric: (mean, std)}``. More reliable than the single hold-out
    score from :func:`train`, at ``n_splits`` times the cost.
    """
    X, y, groups = load_dataset(dataset)
    scores = []
    for i, (tr, te) in enumerate(recording_folds(X, y, groups, n_splits), 1):
        model = _fit_spec(model_id, X.iloc[tr], y.iloc[tr])
        scores.append(evaluate(model, X.iloc[te], y.iloc[te]))
        log(f"fold {i}/{n_splits}: " + format_metrics(scores[-1]))
    summary = {
        k: (float(np.mean([s[k] for s in scores])), float(np.std([s[k] for s in scores]))) for k in scores[0]
    }
    log(f"{MODELS[model_id].label}: " + ", ".join(f"{k} {m:.1%} ± {s:.1%}" for k, (m, s) in summary.items()))
    return summary


def format_metrics(metrics):
    return ", ".join(f"{name} {value:.1%}" for name, value in metrics.items())
