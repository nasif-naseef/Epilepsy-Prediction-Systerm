"""Training, evaluating and saving models."""

from pathlib import Path

import joblib
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data import DEFAULT_DATASET, PROJECT_ROOT, load_dataset, train_test_split_by_recording
from .models import MODELS, RANDOM_STATE, PrefitMajorityVote

MODEL_DIR = PROJECT_ROOT / "Classifier"


def model_path(model_id, model_dir=MODEL_DIR):
    return Path(model_dir) / f"{model_id}.joblib"


def save_model(model, model_id, model_dir=MODEL_DIR):
    path = model_path(model_id, model_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model_id": model_id, "model": model}, path, compress=3)
    return path


def load_model(path):
    """Load a model saved by :func:`save_model`; returns ``(model_id, model)``.

    Only load files you trust: loading runs code stored in the file.
    """
    saved = joblib.load(path)
    if not isinstance(saved, dict) or "model" not in saved:
        raise ValueError(f"{path} was not saved by this app")
    return saved["model_id"], saved["model"]


def evaluate(model, X, y):
    """Scores on held-out data. Sensitivity is the share of seizures caught."""
    y_pred = model.predict(X)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, y_pred),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "f1": f1_score(y, y_pred, zero_division=0),
    }


def train(model_id, dataset=DEFAULT_DATASET, model_dir=MODEL_DIR, log=print):
    """Train ``model_id``, save it and return ``(model, test_metrics, path)``."""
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
        # Balance classes on the training set only, so the test set keeps
        # the real class mix and contains no copies of training rows.
        sampler = RandomOverSampler(random_state=RANDOM_STATE)
        X_bal, y_bal = sampler.fit_resample(X_train, y_train)
        log(f"Training {spec.label} on {len(X_bal)} segments...")
        model = spec.build().fit(X_bal, y_bal)

    metrics = evaluate(model, X_test, y_test)
    path = save_model(model, model_id, model_dir)
    log(f"{spec.label}: " + format_metrics(metrics))
    return model, metrics, path


def format_metrics(metrics):
    return ", ".join(f"{name} {value:.1%}" for name, value in metrics.items())
