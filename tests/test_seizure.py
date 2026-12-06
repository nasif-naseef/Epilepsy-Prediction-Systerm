import joblib
import numpy as np
import pandas as pd
import pytest

from seizure import (
    load_dataset,
    load_patient_csv,
    plot_recording,
    predict,
    seizure_intervals,
    seizure_scores,
    segment_signal,
    train,
    train_test_split_by_recording,
)
from seizure.__main__ import main as cli
from seizure.data import FEATURE_COLUMNS
from seizure.features import EEGFeatures
from seizure.models import PrefitMajorityVote
from seizure.training import cross_validate, load_model, load_model_info, model_path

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


def test_split_keeps_recordings_apart_and_stratifies(small_dataset):
    X, y, groups = load_dataset(small_dataset)
    X_train, X_test, y_train, y_test = train_test_split_by_recording(X, y, groups)
    assert set(groups[X_train.index]).isdisjoint(groups[X_test.index])
    assert len(X_train) + len(X_test) == len(X)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.1)


def test_features_shape_and_names():
    X = np.random.default_rng(0).normal(size=(4, 178))
    f = EEGFeatures()
    out = f.fit_transform(X)
    assert out.shape == (4, len(f.get_feature_names_out()))
    assert np.isfinite(out).all()


def test_features_separate_high_amplitude_rhythm():
    t = np.arange(178) / 178
    calm = 20 * np.random.default_rng(0).normal(size=178)
    seizure = 400 * np.sin(2 * np.pi * 3 * t) + calm
    calm_f, seizure_f = EEGFeatures().transform([calm, seizure])
    names = list(EEGFeatures().get_feature_names_out())
    assert seizure_f[names.index("log_power_delta")] > calm_f[names.index("log_power_delta")]
    assert seizure_f[names.index("line_length")] > calm_f[names.index("line_length")]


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


@pytest.mark.parametrize("model_id", ["ada", "rf", "mv", "gb"])
def test_train_save_load_predict(small_dataset, tmp_path, model_id):
    model, metrics, path = train(model_id, small_dataset, tmp_path, log=lambda _: None)
    assert metrics["accuracy"] > 0.9
    loaded_id, loaded = load_model(path)
    assert loaded_id == model_id
    info = load_model_info(path)
    assert info["metrics"] == metrics and info["sklearn_version"] and info["trained_at"]
    X, _, _ = load_dataset(small_dataset)
    assert predict(loaded, X.head(3)) == predict(model, X.head(3))


def test_ensemble_trains_missing_members(small_dataset, tmp_path):
    _, metrics, _ = train("ensemble", small_dataset, tmp_path, log=lambda _: None)
    for member in ("ada", "bag", "rf", "ensemble"):
        assert model_path(member, tmp_path).exists()
    assert metrics["accuracy"] > 0.9


def test_cli_reports_missing_model(capsys, tmp_path):
    assert cli(["predict", "Input/Patient1.csv", "--model", str(tmp_path / "none.joblib")]) == 1


def test_cross_validate(small_dataset):
    summary = cross_validate("rf", small_dataset, n_splits=3, log=lambda _: None)
    mean, std = summary["accuracy"]
    assert mean > 0.9 and std >= 0


def test_load_model_warns_on_version_mismatch(tmp_path):
    path = tmp_path / "old.joblib"
    joblib.dump({"model_id": "rf", "model": object(), "sklearn_version": "0.1.0"}, path)
    with pytest.warns(UserWarning, match="retrain"):
        load_model(path)


def test_cli_evaluate(small_dataset, capsys):
    assert cli(["evaluate", "ada", "--folds", "3", "--dataset", str(small_dataset)]) == 0
    assert "fold 3/3" in capsys.readouterr().out


# Continuous recordings, validation and scores ------------------------------

@pytest.mark.parametrize("header", [True, False])
def test_single_column_signal_is_segmented(tmp_path, header):
    path = tmp_path / "signal.csv"
    pd.DataFrame({"eeg": np.arange(178 * 3 + 10)}).to_csv(path, index=False, header=header)
    with pytest.warns(UserWarning, match="Dropped the last 10"):
        segments = load_patient_csv(path)
    assert segments.shape == (3, 178)
    assert segments.iloc[1, 0] == 178  # no sample lost or duplicated at the header


def test_segment_signal_resamples():
    t = np.arange(256 * 4) / 256
    segments = segment_signal(np.sin(2 * np.pi * 5 * t), sampling_rate=256)
    assert segments.shape == (4, 178)


def test_segment_signal_rejects_too_short():
    with pytest.raises(ValueError, match="shorter than one second"):
        segment_signal(np.zeros(100))


@pytest.mark.parametrize("bad", ["", "inf"])
def test_missing_or_infinite_values_are_rejected(tmp_path, bad):
    row = [str(v) for v in range(178)]
    row[5] = bad
    path = tmp_path / "bad.csv"
    path.write_text(",".join(FEATURE_COLUMNS) + "\n" + ",".join(row) + "\n")
    with pytest.raises(ValueError, match="segment 1, column X6"):
        load_patient_csv(path)


def test_seizure_intervals():
    assert seizure_intervals([0, 1, 1, 0, 1, 0, 0, 1]) == [(1, 3), (4, 5), (7, 8)]
    assert seizure_intervals([0, 0]) == []


@pytest.mark.parametrize("model_id", ["rf", "mv", "ensemble"])
def test_seizure_scores_agree_with_predictions(small_dataset, tmp_path, model_id):
    model, _, _ = train(model_id, small_dataset, tmp_path, log=lambda _: None)
    X, _, _ = load_dataset(small_dataset)
    scores = seizure_scores(model, X)
    assert all(0 <= s <= 1 for s in scores)
    assert [int(s > 0.5) for s in scores] == predict(model, X)


def test_plot_recording():
    segments = segment_signal(np.zeros(178 * 4))
    fig = plot_recording(segments, [0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
    assert len(fig.axes) == 2


def test_cli_predict_continuous(small_dataset, tmp_path, capsys):
    train("rf", small_dataset, tmp_path, log=lambda _: None)
    png = tmp_path / "chart.png"
    code = cli(["predict", "Input/Continuous_example.csv", "--model",
                str(model_path("rf", tmp_path)), "--plot", str(png)])
    out = capsys.readouterr().out
    assert code == 0 and "of 69 one-second segments" in out and png.exists()


def test_cli_predict_unreadable_file(capsys):
    assert cli(["predict", "README.md", "--model", "Classifier/rf.joblib"]) == 1
    assert "Cannot read" in capsys.readouterr().err
