import io

import joblib
import numpy as np
import pandas as pd
import pytest

from seizure import (
    analyze,
    load_dataset,
    load_patient_csv,
    plot_recording,
    predict,
    segment_signal,
    seizure_intervals,
    seizure_scores,
    train,
    train_test_split_by_recording,
)
from seizure.__main__ import main as cli
from seizure.data import FEATURE_COLUMNS
from seizure.edf import Channel, channel_labels, pick_channel, read_edf, write_edf
from seizure.events import event_metrics, segment_numbers, stream_order
from seizure.features import EEGFeatures
from seizure.models import PrefitMajorityVote
from seizure.monitor import Monitor, read_samples, run
from seizure.plotting import MAX_POINTS
from seizure.predict import smooth
from seizure.report import build_report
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
        path, index=False
    )
    assert list(load_patient_csv(path).columns) == FEATURE_COLUMNS


def test_prefit_majority_vote():
    class Const:
        def __init__(self, v):
            self.v = v

        def predict(self, X):
            return np.full(len(X), self.v)

    def vote(*values):
        members = [(str(i), Const(v)) for i, v in enumerate(values)]
        return list(PrefitMajorityVote(members).predict(np.zeros((3, 2))))

    assert vote(1, 1, 0) == [1, 1, 1]
    assert vote(0, 1, 0) == [0, 0, 0]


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
    code = cli(
        [
            "predict",
            "Input/Continuous_example.csv",
            "--model",
            str(model_path("rf", tmp_path)),
            "--plot",
            str(png),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0 and "of 69 seconds show seizure activity" in out and png.exists()


def test_cli_predict_unreadable_file(capsys):
    assert cli(["predict", "README.md", "--model", "Classifier/rf.joblib"]) == 1
    assert "Cannot analyse" in capsys.readouterr().err


# Smoothing, live monitoring and the evaluation report ---------------------


class Threshold:
    """Stand-in model: seizure when a segment's first sample is above 0."""

    def predict(self, X):
        return (np.asarray(X)[:, 0] > 0).astype(int)

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])


def test_smooth_removes_isolated_seconds():
    assert smooth([0, 1, 0, 0, 1, 1, 1, 0, 1, 0]) == [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    assert smooth([0, 1, 0], 1) == [0, 1, 0]
    with pytest.raises(ValueError, match="odd"):
        smooth([0, 1], 2)


def test_predict_smooths_only_continuous_signals():
    seconds = [-1, 1, -1, -1, 1, 1, 1, -1]
    continuous = segment_signal(np.repeat(seconds, 178).astype(float))
    assert predict(Threshold(), continuous) == [0, 0, 0, 0, 1, 1, 1, 0]
    assert predict(Threshold(), continuous, smoothing=1) == [0, 1, 0, 0, 1, 1, 1, 0]
    separate = pd.DataFrame(continuous.to_numpy(), columns=FEATURE_COLUMNS)
    assert predict(Threshold(), separate) == [0, 1, 0, 0, 1, 1, 1, 0]


def test_monitor_reports_state_changes_with_trailing_majority():
    monitor = Monitor(Threshold(), smoothing=3)
    signal = np.repeat([-1, -1, 1, 1, 1, -1, -1, -1], 178).astype(float)
    events = []
    for chunk in np.array_split(signal, 13):  # arbitrary chunk sizes
        events += monitor.feed(chunk)
    assert [e.second for e in events] == list(range(8))
    assert [e.seizure for e in events] == [False, False, False, True, True, True, False, False]
    assert [e.second for e in events if e.changed] == [3, 6]


def test_monitor_resamples():
    monitor = Monitor(Threshold(), sampling_rate=256, smoothing=1)
    events = monitor.feed(np.ones(256 * 2))
    assert len(events) == 2 and all(e.seizure for e in events)


def test_read_samples_skips_header_and_splits_commas():
    assert list(read_samples(["eeg\n", "1\n", "2,3\n", "\n"])) == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="Line 3"):
        list(read_samples(["1\n", "2\n", "x\n"]))


def test_run_prints_alerts_and_calls_back():
    lines = [f"{v}\n" for v in np.repeat([-1, 1, 1, 1, -1, -1], 178)]
    out, changes = io.StringIO(), []
    seconds = run(Threshold(), lines, smoothing=1, on_change=changes.append, out=out)
    assert seconds == 6 and changes == [True, False]
    assert "[0:02] ALERT" in out.getvalue() and "[0:05] seizure-like activity ended" in out.getvalue()


def test_cli_monitor(capsys):
    assert cli(["monitor", "--source", "Input/Continuous_example.csv"]) == 0
    out = capsys.readouterr().out
    assert "ALERT" in out and "ended" in out


def test_build_report(small_dataset, tmp_path):
    path = build_report(
        tmp_path / "rep", ["rf", "ada"], focus="rf", dataset=small_dataset, n_splits=3, log=lambda _: None
    )
    text = path.read_text()
    assert "| Random Forest |" in text and "Amplitude scale" in text
    assert "## Seizure-level results" in text and "### Alert threshold (Random Forest)" in text
    for png in ("curves", "confusion", "importance", "robustness"):
        assert (tmp_path / "rep" / f"{png}.png").exists()


def test_event_metrics_counts_seizures_false_alarms_and_delay():
    y = [0] * 10 + [1] * 5 + [0] * 10 + [1] * 3 + [0] * 3572  # one hour of non-seizure EEG
    scores = np.zeros(len(y))
    scores[12:15] = 0.9  # first seizure caught 2 s after onset
    scores[40:43] = 0.9  # false alarm
    scores[100] = 0.9  # one-second blip, removed by smoothing
    m = event_metrics(y, scores, smoothing=3)
    assert m["seizures"] == 2 and m["detected"] == 0.5
    assert m["false_alarms_per_hour"] == pytest.approx(1.0, abs=0.01)
    assert m["median_delay_s"] == 2
    live = event_metrics(y, scores, smoothing=3, causal=True)
    assert live["detected"] == 0.5 and live["median_delay_s"] == 3  # the trailing window lags a second
    assert event_metrics(y, scores, threshold=0.95)["detected"] == 0


def test_stream_order_keeps_segments_in_time_order():
    groups = pd.Series(["a", "b", "a", "b", "a"])
    positions = pd.Series([3, 2, 1, 1, 2])
    order = stream_order(groups, positions, random_state=1)
    assert sorted(order) == list(range(5))
    for rec in "ab":
        rows = [i for i in order if groups[i] == rec]
        assert list(positions[rows]) == sorted(positions[rows])
        assert np.ptp([list(order).index(i) for i in rows]) == len(rows) - 1  # contiguous


def test_segment_numbers(small_dataset, tmp_path):
    numbers = segment_numbers(small_dataset)
    assert numbers.between(1, 23).all()
    plain = tmp_path / "plain.csv"
    pd.read_csv(small_dataset).drop(columns="Unnamed").to_csv(plain, index=False)
    assert (segment_numbers(plain) == 1).all()


# EDF files ------------------------------------------------------------------


@pytest.fixture
def two_channel_edf(tmp_path):
    rng = np.random.default_rng(1)
    eeg = rng.normal(0, 40, 256 * 10)
    ecg = np.sin(np.arange(100 * 10) / 5) * 800
    path = tmp_path / "two.edf"
    write_edf(path, [Channel("Fp1-F7", 256, "uV", eeg), Channel("ECG", 100, "uV", ecg)])
    return path, eeg, ecg


def test_edf_round_trip(two_channel_edf):
    path, eeg, ecg = two_channel_edf
    channels = read_edf(path)
    assert [(c.label, c.sampling_rate, c.unit) for c in channels] == [
        ("Fp1-F7", 256, "uV"),
        ("ECG", 100, "uV"),
    ]
    resolution = np.ptp(eeg) / 65535
    assert np.abs(channels[0].samples - eeg).max() <= resolution
    assert np.abs(channels[1].samples - ecg).max() <= np.ptp(ecg) / 65535
    assert channel_labels(path) == ["Fp1-F7", "ECG"]


def test_pick_channel(two_channel_edf):
    channels = read_edf(two_channel_edf[0])
    assert pick_channel(channels).label == "Fp1-F7"
    assert pick_channel(channels, "ecg").label == "ECG"
    assert pick_channel(channels, "2").label == "ECG"
    with pytest.raises(ValueError, match="this file has: Fp1-F7, ECG"):
        pick_channel(channels, "Cz")


def test_bad_edf_files_are_rejected(two_channel_edf, tmp_path):
    data = two_channel_edf[0].read_bytes()
    cases = {
        "short.edf": data[:100],
        "truncated.edf": data[:-1000],
        "discontinuous.edf": data[:192] + b"EDF+D" + data[197:],
        "garbage.edf": b"x" * 1000,
    }
    for name, content in cases.items():
        (tmp_path / name).write_bytes(content)
        with pytest.raises(ValueError):
            read_edf(tmp_path / name)


def test_analyze_edf_matches_csv(small_dataset, tmp_path):
    model, _, _ = train("rf", small_dataset, tmp_path, log=lambda _: None)
    csv = analyze(model, "Input/Continuous_example.csv")
    edf = analyze(model, "Input/Continuous_example.edf", sampling_rate=999)  # rate comes from the file
    assert edf.channel == "EEG" and edf.sampling_rate == 256 and edf.continuous
    assert edf.seconds == csv.seconds == 69
    assert edf.results == csv.results
    assert csv.channel is None
    with pytest.raises(ValueError, match="only be chosen in EDF"):
        analyze(model, "Input/Continuous_example.csv", channel="EEG")


def test_cli_predicts_several_files_with_summary(capsys, tmp_path, two_channel_edf):
    summary = tmp_path / "summary.csv"
    files = ["Input/Patient1.csv", "Input/Continuous_example.edf", "missing.csv"]
    assert cli(["predict", *files, "--model", "gb", "--summary", str(summary)]) == 1
    out = capsys.readouterr()
    assert "== Input/Patient1.csv ==" in out.out and "Channel EEG at 256 Hz" in out.out
    assert "2 of 3 recordings show seizure activity; 1 could not be analysed." in out.out
    table = pd.read_csv(summary)
    assert list(table.file) == files
    assert list(table.seconds[:2]) == [5, 69] and list(table.first_onset_s[:2]) == [0, 23]
    assert table.error.isna().tolist() == [True, True, False]

    assert cli(["predict", str(two_channel_edf[0]), "--model", "gb", "--channel", "ECG"]) == 0
    assert "Channel ECG at 100 Hz" in capsys.readouterr().out
    assert cli(["predict", str(two_channel_edf[0]), "--model", "gb", "--channel", "Cz"]) == 1
    assert "this file has: Fp1-F7, ECG" in capsys.readouterr().err


# Analysis (shared by the GUI and exports) ----------------------------------


def test_analyze_example(small_dataset, tmp_path):
    model, _, _ = train("rf", small_dataset, tmp_path, log=lambda _: None)
    a = analyze(model, "Input/Continuous_example.csv")
    assert a.continuous and a.seconds == 69
    assert a.seizure_seconds == sum(e.duration for e in a.episodes)
    table = a.table()
    assert list(table.columns) == ["start_s", "end_s", "seizure", "score"]
    assert table.end_s.iloc[-1] == 69 and table.seizure.sum() == a.seizure_seconds


def test_analyze_ignores_sampling_rate_for_segment_files():
    a = analyze(Threshold(), "Input/Patient1.csv", sampling_rate=256)
    assert not a.continuous and a.sampling_rate == 178 and a.seconds == 5


def test_episodes_have_scores(tmp_path):
    signal = np.repeat([-1, 1, 1, 1, -1], 178).astype(float)
    path = tmp_path / "s.csv"
    pd.DataFrame({"eeg": signal}).to_csv(path, index=False)
    a = analyze(Threshold(), path, smoothing=1)
    assert [(e.start, e.end, e.peak_score) for e in a.episodes] == [(1, 4, 1.0)]


def test_long_recordings_are_drawn_as_envelope():
    segments = segment_signal(np.sin(np.arange(178 * 600) / 5.0))  # 10 minutes
    fig = plot_recording(segments, [0] * 600, [0.0] * 600)
    eeg = fig.axes[0]
    assert not eeg.lines  # no full-resolution line
    assert eeg.collections and len(eeg.collections[0].get_paths()[0].vertices) <= 2 * MAX_POINTS


# LEDs ----------------------------------------------------------------------


class FakeGPIO:
    BCM, OUT, LOW = "BCM", "OUT", 0

    def __init__(self):
        self.levels, self.cleaned = {}, None

    def setmode(self, mode):
        pass

    def setwarnings(self, flag):
        pass

    def setup(self, pin, mode, initial):
        self.levels[pin] = initial

    def output(self, pin, level):
        self.levels[pin] = int(level)

    def cleanup(self, pins):
        self.cleaned = pins


def test_leds_show_and_release(monkeypatch):
    import sys
    import types

    from seizure.leds import Leds

    gpio = FakeGPIO()
    monkeypatch.setitem(sys.modules, "RPi", types.SimpleNamespace(GPIO=gpio))
    monkeypatch.setitem(sys.modules, "RPi.GPIO", gpio)
    with Leds() as leds:
        leds.show(True)
        assert gpio.levels == {Leds.GREEN: 0, Leds.RED: 1}
    assert gpio.levels == {Leds.GREEN: 0, Leds.RED: 0}
    assert gpio.cleaned == (Leds.GREEN, Leds.RED)
    leds.close()  # second close is harmless


def test_leds_do_nothing_without_gpio(monkeypatch):
    import sys

    from seizure.leds import Leds

    monkeypatch.setitem(sys.modules, "RPi", None)
    leds = Leds()
    leds.show(True)
    leds.close()


def test_example_recordings_are_held_out():
    """The examples must come from recordings the saved models never trained on."""
    X, y, groups = load_dataset()
    X_train, _, _, _ = train_test_split_by_recording(X, y, groups)
    train_rows = {tuple(row) for row in X_train.to_numpy()}
    for name in INPUT_FILES:
        for row in load_patient_csv(f"Input/{name}").to_numpy():
            assert tuple(row) not in train_rows, name
    continuous = load_patient_csv("Input/Continuous_example.csv").to_numpy()
    assert not any(tuple(row) in train_rows for row in continuous)


# Decision threshold ----------------------------------------------------------


def test_threshold_changes_decisions():
    from seizure.predict import classify

    assert classify([0.2, 0.5, 0.7]) == [0, 0, 1]
    assert classify([0.2, 0.5, 0.7], threshold=0.1) == [1, 1, 1]
    with pytest.raises(ValueError, match="between 0 and 1"):
        classify([0.5], threshold=1)


def test_threshold_reaches_analysis_and_monitor(tmp_path):
    class Half(Threshold):
        def predict_proba(self, X):
            return np.tile([0.4, 0.6], (len(X), 1))  # every second scores 0.6

    path = tmp_path / "s.csv"
    pd.DataFrame({"eeg": np.zeros(178 * 4)}).to_csv(path, index=False)
    assert analyze(Half(), path).seizure_seconds == 4  # scores are 0.6
    assert analyze(Half(), path, threshold=0.7).seizure_seconds == 0
    assert all(e.seizure for e in Monitor(Half(), smoothing=1).feed(np.zeros(178 * 2)))
    assert not any(e.seizure for e in Monitor(Half(), smoothing=1, threshold=0.7).feed(np.zeros(178 * 2)))


def test_cli_predict_threshold_and_rate_note(capsys):
    assert (
        cli(["predict", "Input/Patient2.csv", "--model", "Classifier/gb.joblib", "--threshold", "0.01"]) == 0
    )
    assert (
        cli(["predict", "Input/Patient1.csv", "--model", "Classifier/gb.joblib", "--sampling-rate", "256"])
        == 0
    )
    assert "only applies to single-column" in capsys.readouterr().err
