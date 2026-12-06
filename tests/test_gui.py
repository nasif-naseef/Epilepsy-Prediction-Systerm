"""Smoke tests for the Tkinter GUI. Skipped without Tk or a display.

On a headless machine run them under a virtual display: ``xvfb-run python -m pytest``.
"""

import os
import shutil
import time

import pytest

tk = pytest.importorskip("tkinter")
if os.name != "nt" and not os.environ.get("DISPLAY"):
    pytest.skip("no display (try xvfb-run)", allow_module_level=True)

import main  # noqa: E402
from seizure.training import model_path  # noqa: E402


@pytest.fixture
def app(monkeypatch):
    root = tk.Tk()
    shown = []
    info = lambda title, msg: shown.append((title, msg))  # noqa: E731
    error = lambda title, msg: shown.append(("ERROR " + title, msg))  # noqa: E731
    monkeypatch.setattr(main.messagebox, "showinfo", info)
    monkeypatch.setattr(main.messagebox, "showerror", error)
    application = main.App(root)
    application.shown = shown
    yield application
    root.destroy()


def toplevels(app):
    return [w for w in app.root.winfo_children() if isinstance(w, tk.Toplevel)]


def labels(widget):
    found = []
    for child in widget.winfo_children():
        if isinstance(child, tk.Label):
            found.append(child.cget("text"))
        found += labels(child)
    return found


def choose(monkeypatch, path):
    monkeypatch.setattr(main.filedialog, "askopenfilename", lambda **_: str(path))


def test_starts_without_model(app):
    assert app.predict_button.cget("state") == "disabled"
    assert "No model" in app.status.cget("text")


def test_load_model_and_classify_continuous_recording(app, monkeypatch):
    choose(monkeypatch, model_path("gb"))
    app.choose_model()
    assert app.predict_button.cget("state") == "normal"
    assert app.shown[-1][0] == "Model loaded" and "sensitivity" in app.shown[-1][1]

    choose(monkeypatch, "Input/Continuous_example.csv")
    app.predict_file()
    result = toplevels(app)[-1]
    text = " ".join(labels(result))
    assert "0:23-0:46" in text and "Gradient Boosting" in text


def test_classify_segment_file(app, monkeypatch):
    choose(monkeypatch, model_path("ensemble"))
    app.choose_model()
    choose(monkeypatch, "Input/Patient2.csv")
    app.predict_file()
    assert "No seizure-like activity" in " ".join(labels(toplevels(app)[-1]))


def test_bad_inputs_show_errors(app, monkeypatch, tmp_path):
    bad_model = tmp_path / "bad.joblib"
    bad_model.write_text("not a model")
    choose(monkeypatch, bad_model)
    app.choose_model()
    assert app.shown[-1][0].startswith("ERROR")

    choose(monkeypatch, model_path("rf"))
    app.choose_model()
    choose(monkeypatch, "README.md")
    app.predict_file()
    assert app.shown[-1][0] == "ERROR Could not classify record"

    app.sampling_rate.set("abc")
    choose(monkeypatch, "Input/Continuous_example.csv")
    app.predict_file()
    assert app.shown[-1][0] == "ERROR Could not classify record"


def test_cancelled_dialogs_do_nothing(app, monkeypatch):
    choose(monkeypatch, "")
    app.choose_model()
    assert app.model is None and not app.shown


def test_training_window_and_background_training(app, monkeypatch, tmp_path):
    app.open_training()
    window = toplevels(app)[-1]
    buttons = [w.cget("text") for w in window.winfo_children() if isinstance(w, tk.Button)]
    assert "Gradient Boosting" in buttons and "Close" in buttons

    # Train into a temporary folder so the committed models stay untouched.
    shutil.copy(model_path("gb"), tmp_path / "gb.joblib")
    monkeypatch.setattr(main, "train", _fake_train(tmp_path))
    app.start_training("gb")
    deadline = time.monotonic() + 30
    while app.busy and time.monotonic() < deadline:
        app.root.update()
        time.sleep(0.05)
    assert not app.busy
    assert app.shown[-1][0] == "Training done"
    assert app.predict_button.cget("state") == "normal"


def _fake_train(model_dir):
    from seizure.training import load_model_info

    def train(model_id, log=print):
        log("training...")
        info = load_model_info(model_dir / f"{model_id}.joblib")
        return info["model"], info["metrics"], model_dir / f"{model_id}.joblib"

    return train
