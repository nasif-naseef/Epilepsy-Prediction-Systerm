"""Tests that drive the real Tkinter GUI. Skipped without Tk or a display.

On a headless machine run them under a virtual display: ``xvfb-run python -m pytest``.
"""

import gc
import os
import shutil
import time

import numpy as np
import pandas as pd
import pytest

tk = pytest.importorskip("tkinter")
if os.name != "nt" and not os.environ.get("DISPLAY"):
    pytest.skip("no display (try xvfb-run)", allow_module_level=True)

import main  # noqa: E402
from seizure.edf import Channel, write_edf  # noqa: E402
from seizure.training import model_path  # noqa: E402

EXAMPLE = "Input/Continuous_example.csv"


@pytest.fixture(autouse=True)
def collect_tk_objects():
    """Free each test's Tk objects on the main thread.

    Otherwise a later test's background thread may garbage-collect them, and
    Tk calls from another thread can hang.
    """
    yield
    gc.collect()


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("SEIZURE_SETTINGS", str(tmp_path / "settings.json"))
    shown = []

    def record(kind):
        return lambda title, message: shown.append((kind, title, message))

    for kind in ("showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(main.messagebox, kind, record(kind))

    def ask(title, message, **_):
        shown.append(("askyesno", title, message))
        return application.answer

    monkeypatch.setattr(main.messagebox, "askyesno", ask)
    root = tk.Tk()
    application = main.App(root)
    application.shown = shown
    application.answer = True
    wait(application)
    yield application
    root.destroy()


def wait(app, timeout=60):
    """Process Tk events until background work has finished."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.root.update()
        if not app.busy and not app._settings_after:
            app.root.update()
            return
        time.sleep(0.02)
    raise TimeoutError("GUI stayed busy")


def choose(monkeypatch, path):
    monkeypatch.setattr(main.filedialog, "askopenfilename", lambda **_: str(path))


def save_as(monkeypatch, path):
    monkeypatch.setattr(main.filedialog, "asksaveasfilename", lambda **_: str(path))


def errors(app):
    return [title for kind, title, _ in app.shown if kind == "showerror"]


def test_starts_with_default_model_and_empty_state(app):
    assert app.model is not None and app.model_id == "gb"
    assert app.metric_values["f1"].cget("text").endswith("%")
    assert app.train_button.cget("text") == "Retrain"
    assert app.empty.winfo_ismapped() and not app.view.winfo_ismapped()


def test_example_shows_verdict_stats_chart_and_episodes(app):
    app.open_example()
    wait(app)
    assert app.view.winfo_ismapped()
    assert app.verdict.cget("text") == "Seizure-like activity detected"
    assert app.stat_values["duration"].cget("text") == "1:09"
    assert app.stat_values["episodes"].cget("text") == "1"
    rows = [app.table.item(i, "values") for i in app.table.get_children()]
    assert [r[1:3] for r in rows] == [("0:23", "0:46")]
    assert len(app.figure.axes) == 2


def test_selecting_an_episode_zooms_and_show_all_resets(app):
    app.open_example()
    wait(app)
    app.table.selection_set("0")
    app.root.update()
    start, end = app.figure.axes[0].get_xlim()
    assert 15 < start < 23 and 46 < end < 55
    app.show_all()
    assert app.figure.axes[0].get_xlim() == (0, 69)


def test_segment_file_and_clear_verdict(app, monkeypatch):
    app.sampling_rate.set("256")  # ignored for segment files
    choose(monkeypatch, "Input/Patient2.csv")
    app.open_recording()
    wait(app)
    assert app.verdict.cget("text") == "No seizure-like activity detected"
    assert "separate segment" in app.file_info.cget("text")
    assert not errors(app)


def test_switching_model_reanalyses(app):
    app.open_example()
    wait(app)
    app.model_choice.set(main.MODELS["mv"].label)
    app._on_model_choice()
    wait(app)
    assert app.model_id == "mv"
    assert "Majority Voting [SVM, LR, DT]" in app.verdict_detail.cget("text")


def test_settings_change_reanalyses(app):
    app.open_example()
    wait(app)
    first = app.analysis
    app.smoothing.set("1")
    app._settings_changed()
    wait(app)
    assert app.analysis is not first and app.analysis.smoothing == 1


def test_untrained_model_offers_training(app, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "model_path", lambda model_id: tmp_path / f"{model_id}.joblib")
    app.select_model("rf")
    wait(app)
    assert app.model is None
    assert app.train_button.cget("text") == "Train"
    assert "Not trained" in app.model_state.cget("text")
    app.open_example()
    wait(app)
    assert "Train or load a model" in app.file_info.cget("text")


def test_training_runs_in_background(app, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "model_path", lambda model_id: tmp_path / f"{model_id}.joblib")

    def fake_train(model_id, log=print):
        log("Training…")
        time.sleep(0.2)
        shutil.copy(model_path(model_id), tmp_path / f"{model_id}.joblib")

    monkeypatch.setattr(main, "train", fake_train)
    app.select_model("gb")
    wait(app)
    assert app.model is None
    app.start_training()
    app.root.update()
    assert app.training and app.progress.winfo_ismapped()
    assert "disabled" in app.train_button.state()
    wait(app)
    assert not app.training and not app.progress.winfo_ismapped()
    assert app.model is not None and app.train_button.cget("text") == "Retrain"


def test_load_model_file(app, monkeypatch):
    choose(monkeypatch, model_path("rf"))
    app.load_model_file()
    wait(app)
    assert app.model_choice.get() == "File: rf.joblib"
    assert "File: rf.joblib" in app.model_box.cget("values")
    assert "disabled" in app.train_button.state()  # only built-in models can be retrained


def test_exports(app, monkeypatch, tmp_path):
    app.export_csv()  # nothing yet: no dialog, no crash
    app.open_example()
    wait(app)
    save_as(monkeypatch, tmp_path / "results.csv")
    app.export_csv()
    table = pd.read_csv(tmp_path / "results.csv")
    assert list(table.columns) == ["start_s", "end_s", "seizure", "score"]
    assert len(table) == 69 and table.seizure.sum() == 23
    save_as(monkeypatch, tmp_path / "chart.png")
    app.save_chart()
    assert (tmp_path / "chart.png").stat().st_size > 10_000


def test_errors_are_reported(app, monkeypatch, tmp_path):
    choose(monkeypatch, "README.md")
    app.open_recording()
    wait(app)
    assert errors(app) == ["Could not analyse recording"]

    app.sampling_rate.set("abc")
    app.open_example()  # resets the rate to 178, so this works
    wait(app)
    app.sampling_rate.set("-5")
    app.reanalyze()
    assert errors(app)[-1] == "Invalid sampling rate"

    bad = tmp_path / "bad.joblib"
    bad.write_text("not a model")
    choose(monkeypatch, bad)
    app.load_model_file()
    wait(app)
    assert errors(app)[-1] == "Could not load model"


def test_outside_model_files_need_confirmation(app, monkeypatch, tmp_path):
    outside = tmp_path / "downloaded.joblib"
    outside.write_bytes(model_path("rf").read_bytes())
    choose(monkeypatch, outside)
    app.answer = False
    app.load_model_file()
    wait(app)
    assert [t for k, t, _ in app.shown if k == "askyesno"] == ["Load model file?"]
    assert app.model_id == "gb" and "File: downloaded.joblib" not in app.model_box.cget("values")

    app.answer = True
    app.load_model_file()
    wait(app)
    assert app.model_choice.get() == "File: downloaded.joblib"

    app.shown.clear()
    choose(monkeypatch, model_path("ada"))  # the program's own models load without asking
    app.load_model_file()
    wait(app)
    assert not app.shown and app.model_choice.get() == "File: ada.joblib"


def test_cancelled_dialogs_change_nothing(app, monkeypatch):
    choose(monkeypatch, "")
    app.open_recording()
    app.load_model_file()
    wait(app)
    assert app.recording is None and app.model_id == "gb" and not app.shown


def test_help_and_about(app):
    app.show_help()
    app.show_about()
    assert [title for _, title, _ in app.shown] == ["Reading the results", "About"]


def test_failing_callback_does_not_stop_later_results(app):
    def boom(_):
        raise RuntimeError("callback bug")

    app._background(lambda: 1, boom, "x")
    wait(app)
    assert errors(app)[-1] == "Unexpected error"
    app.open_example()  # results must still arrive afterwards
    wait(app)
    assert app.view.winfo_ismapped()


def test_close_releases_leds_and_saves_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("SEIZURE_SETTINGS", str(tmp_path / "settings.json"))
    closed = []
    root = tk.Tk()
    application = main.App(root)
    wait(application)
    monkeypatch.setattr(application.leds, "close", lambda: closed.append(True))
    application.close()
    assert closed == [True]
    assert '"model": "gb"' in (tmp_path / "settings.json").read_text()


def test_threshold_setting_reanalyses(app):
    app.open_example()
    wait(app)
    assert app.analysis.threshold == 0.5
    app.threshold.set("0.90")
    app._settings_changed()
    wait(app)
    assert app.analysis.threshold == 0.9


def test_edf_recording_with_channel_choice(app, monkeypatch, tmp_path):
    eeg = pd.read_csv(EXAMPLE).eeg.to_numpy(dtype=float)
    path = tmp_path / "two.edf"
    write_edf(path, [Channel("ECG", 178, "uV", np.zeros_like(eeg) + 5), Channel("Fp1", 178, "uV", eeg)])
    choose(monkeypatch, path)
    app.open_recording()
    wait(app)
    assert app.channel_box.winfo_ismapped() and app.channel.get() == "ECG"
    assert "disabled" in app.rate_box.state()  # EDF files state their own rate
    assert "EDF channel ECG, 178 Hz" in app.file_info.cget("text")
    assert app.analysis.seizure_seconds == 0

    app.channel.set("Fp1")
    app.channel_box.event_generate("<<ComboboxSelected>>")
    wait(app)
    assert app.analysis.channel == "Fp1" and app.analysis.seizure_seconds == 23

    app.open_example()  # back to a CSV: no channel choice, rate editable again
    wait(app)
    assert not app.channel_box.winfo_ismapped() and "disabled" not in app.rate_box.state()
    assert app.analysis.channel is None


def test_settings_are_remembered(app, tmp_path):
    app.threshold.set("0.30")
    app.smoothing.set("5")
    app.recording_dir = str(tmp_path)
    app.select_model("rf")
    wait(app)
    app.save_settings()

    root = tk.Tk()
    try:
        again = main.App(root)
        wait(again)
        assert again.model_id == "rf" and again.threshold.get() == "0.30"
        assert again.smoothing.get() == "5" and again.recording_dir == str(tmp_path)
    finally:
        root.destroy()

    (tmp_path / "settings.json").write_text("{not json")
    assert main.load_settings() == {}
    bad = '{"model": "nope", "threshold": "7", "recording_dir": "/no/such"}'
    (tmp_path / "settings.json").write_text(bad)
    root = tk.Tk()
    try:
        fallback = main.App(root)
        wait(fallback)
        assert fallback.model_id == "gb" and fallback.threshold.get() == "0.50"
        assert fallback.recording_dir.endswith("Input")
    finally:
        root.destroy()


def test_scalp_model_on_scalp_example(app, monkeypatch):
    app.select_model("scalp")
    wait(app)
    assert app.model_id == "scalp" and getattr(app.model, "multichannel", False)
    names = [caption.cget("text") for _, caption in app.metric_names]
    assert names[:2] == ["Seizures caught", "False alarms/h"]
    assert app.smoothing.get() == "9" and app.threshold.get() == "0.70"
    assert "disabled" in app.train_button.state()  # needs the CHB-MIT download

    choose(monkeypatch, "Input/Scalp_example.edf")
    app.open_recording()
    wait(app)
    assert app.analysis.channels_used == 18
    assert "18 channels combined" in app.file_info.cget("text")
    assert any(120 <= ep.start <= 180 for ep in app.analysis.episodes)

    app.channel.set("T8-P8")  # only changes the channel shown in the chart
    app.channel_box.event_generate("<<ComboboxSelected>>")
    wait(app)
    assert app.analysis.channel == "T8-P8"

    app.open_example()  # with the scalp model, the example is the scalp recording
    wait(app)
    assert app.recording.endswith("Scalp_example.edf") and app.analysis.channels_used == 18

    choose(monkeypatch, EXAMPLE)  # a single-column CSV cannot be read by the scalp model
    app.open_recording()
    wait(app)
    assert errors(app)[-1] == "Could not analyse recording"

    app.select_model("gb")  # back to the default settings of single-channel models
    wait(app)
    assert app.smoothing.get() == "3" and app.threshold.get() == "0.50"
