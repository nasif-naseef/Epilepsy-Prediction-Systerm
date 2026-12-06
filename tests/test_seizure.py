import numpy as np
import pandas as pd
import pytest

from seizure import load_dataset, load_patient_csv, predict, train, train_test_split_by_recording
from seizure.__main__ import main as cli
from seizure.data import FEATURE_COLUMNS
from seizure.models import PrefitMajorityVote
from seizure.training import load_model, model_path

INPUT_FILES = ["Patient1.csv", "Patient2.csv", "Patient3.csv", "Patient4.csv"]


@pytest.fixture
def small_dataset(tmp_path):
    """40 recordings x 5 segments; seizure recordings have large amplitude."""
    rng = np.random.default_rng(0)
    rows = []
    for rec in range(40):
        label = 1 if rec % 4 == 0 else 3
        for seg in range(1, 6):
            signal = rng.normal(0, 300 if label == 1 else 30, len(FEATURE_COLUMNS))
            rows.append([f"X{seg}.V1.{rec}", *signal, label])
    path = tmp_path / "data.csv"
    pd.DataFrame(rows, columns=["Unnamed", *FEATURE_COLUMNS, "y"]).to_csv(path, index=False)
    return path


def test_load_dataset_binarises_labels_and_extracts_recordings(small_dataset):
    X, y, groups = load_dataset(small_dataset)
    assert X.shape == (200, 178)
    assert set(y) == {0, 1}
    assert y.sum() == 50
    assert groups.nunique() == 40


def test_split_keeps_recordings_apart(small_dataset):
    X, y, groups = load_dataset(small_dataset)
    X_train, X_test, _, _ = train_test_split_by_recording(X, y, groups)
    assert set(groups[X_train.index]).isdisjoint(groups[X_test.index])
    assert len(X_train) + len(X_test) == len(X)


@pytest.mark.parametrize("name", INPUT_FILES)
def test_sample_inputs_load(name):
    segments = load_patient_csv(f"Input/{name}")
    assert segments.shape[1] == 178 and len(segments) >= 1


def test_load_patient_csv_rejects_wrong_width(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame([[1, 2, 3]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="expected 178"):
        load_patient_csv(path)


def test_load_patient_csv_ignores_extra_columns(tmp_path):
    path = tmp_path / "extra.csv"
    pd.DataFrame([["X1.V1.1", *range(178), 4]], columns=["Unnamed", *FEATURE_COLUMNS, "y"]).to_csv(
        path, index=False)
    assert list(load_patient_csv(path).columns) == FEATURE_COLUMNS


def test_prefit_majority_vote():
    class Const:
        def __init__(self, v):
            self.v = v

        def predict(self, X):
            return np.full(len(X), self.v)

    X = np.zeros((3, 2))
    assert list(PrefitMajorityVote([("a", Const(1)), ("b", Const(1)), ("c", Const(0))]).predict(X)) == [1, 1, 1]
    assert list(PrefitMajorityVote([("a", Const(0)), ("b", Const(1)), ("c", Const(0))]).predict(X)) == [0, 0, 0]


@pytest.mark.parametrize("model_id", ["ada", "rf", "mv"])
def test_train_save_load_predict(small_dataset, tmp_path, model_id):
    model, metrics, path = train(model_id, small_dataset, tmp_path, log=lambda _: None)
    assert metrics["accuracy"] > 0.9
    loaded_id, loaded = load_model(path)
    assert loaded_id == model_id
    X, _, _ = load_dataset(small_dataset)
    assert predict(loaded, X.head(3)) == predict(model, X.head(3))


def test_ensemble_trains_missing_members(small_dataset, tmp_path):
    _, metrics, _ = train("ensemble", small_dataset, tmp_path, log=lambda _: None)
    for member in ("ada", "bag", "rf", "ensemble"):
        assert model_path(member, tmp_path).exists()
    assert metrics["accuracy"] > 0.9


def test_cli_reports_missing_model(capsys, tmp_path):
    assert cli(["predict", "Input/Patient1.csv", "--model", str(tmp_path / "none.joblib")]) == 1
