"""Epilepsy Prediction System: desktop GUI.

One window: choose or train a model on the left, open a recording, and read
the verdict, chart and seizure episodes on the right. Training and analysis
run in the background so the window stays responsive. On a Raspberry Pi with
RPi.GPIO installed, a red LED (GPIO 24) lights for seizure-like activity and a
green LED (GPIO 23) otherwise.
"""

import contextlib
import json
import os
import queue
import threading
import tkinter as tk
import warnings
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from seizure import DISCLAIMER, MODELS, analyze, format_clock, plot_recording, train
from seizure.data import PROJECT_ROOT
from seizure.edf import channel_labels
from seizure.leds import Leds
from seizure.predict import DEFAULT_SMOOTHING, DEFAULT_THRESHOLD, is_edf
from seizure.scalp import ScalpDetector
from seizure.training import MODEL_DIR, load_model_info, model_path

EXAMPLE = PROJECT_ROOT / "Input" / "Continuous_example.csv"
SCALP_EXAMPLE = PROJECT_ROOT / "Input" / "Scalp_example.edf"
DEFAULT_MODEL = "gb"
SCALP_ID = "scalp"
MODEL_IDS = [*MODELS, SCALP_ID]
SEGMENT_TILES = [
    ("accuracy", "Accuracy", "{:.1%}"),
    ("sensitivity", "Sensitivity", "{:.1%}"),
    ("specificity", "Specificity", "{:.1%}"),
    ("f1", "F1", "{:.1%}"),
]
SCALP_TILES = [
    ("detected", "Seizures caught", "{:.0%}"),
    ("false_alarms_per_hour", "False alarms/h", "{:.1f}"),
    ("sensitivity", "Sensitivity", "{:.1%}"),
    ("specificity", "Specificity", "{:.1%}"),
]


def model_label(model_id):
    return ScalpDetector.label if model_id == SCALP_ID else MODELS[model_id].label


SMOOTHING_CHOICES = ("1", "3", "5", "7", "9")
THRESHOLD_CHOICES = tuple(f"{t / 100:.2f}" for t in range(10, 95, 5))
SIDEBAR_TEXT_WIDTH = 280

C = {
    "bg": "#f3f5f7",
    "card": "#ffffff",
    "border": "#dbe1e6",
    "text": "#1f2a33",
    "muted": "#5f6d7a",
    "accent": "#1565c0",
    "accent_active": "#0d47a1",
    "danger": "#b71c1c",
    "danger_bg": "#fdecea",
    "ok": "#1b5e20",
    "ok_bg": "#e8f5e9",
    "neutral_bg": "#eceff1",
}


def settings_path():
    """Where the app remembers its settings between runs."""
    if os.environ.get("SEIZURE_SETTINGS"):
        return Path(os.environ["SEIZURE_SETTINGS"])
    base = os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "epilepsy-prediction-system" / "settings.json"


def load_settings():
    try:
        settings = json.loads(settings_path().read_text())
    except (OSError, ValueError):
        return {}
    return settings if isinstance(settings, dict) else {}


class App:
    def __init__(self, root):
        self.root = root
        self.settings = load_settings()
        self.recording_dir = self.settings.get("recording_dir")
        if not (isinstance(self.recording_dir, str) and Path(self.recording_dir).is_dir()):
            self.recording_dir = str(PROJECT_ROOT / "Input")
        self.events = queue.Queue()
        self.leds = Leds()
        self.model = None
        self.model_id = None
        self.model_name = None
        self.model_info = None
        self.custom_models = {}  # combobox label -> path
        self.recording = None  # path of the open recording
        self.analysis = None
        self.jobs = 0  # background jobs running
        self.training = False
        self._settings_after = None
        self._multichannel_settings = False

        root.title("Epilepsy Prediction System")
        root.geometry("1200x800")
        root.minsize(1000, 720)
        root.configure(bg=C["bg"])
        self._style()
        self._menu()
        self._layout()
        self._bind_keys()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(50, self._poll)
        if self.settings.get("smoothing") in SMOOTHING_CHOICES:
            self.smoothing.set(self.settings["smoothing"])
        if self.settings.get("threshold") in THRESHOLD_CHOICES:
            self.threshold.set(self.settings["threshold"])
        model_id = self.settings.get("model")
        self.select_model(model_id if model_id in MODEL_IDS else DEFAULT_MODEL)

    # ------------------------------------------------------------------ look

    def _style(self):
        base = font.nametofont("TkDefaultFont")
        base.configure(size=10)
        family = base.actual("family")
        self.fonts = {
            "title": (family, 16, "bold"),
            "section": (family, 11, "bold"),
            "verdict": (family, 15, "bold"),
            "stat": (family, 15, "bold"),
            "metric": (family, 12, "bold"),
            "small": (family, 9),
            "body": (family, 10),
            "bold": (family, 10, "bold"),
        }
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".", background=C["bg"], foreground=C["text"], font=self.fonts["body"])
        s.configure(
            "Card.TFrame", background=C["card"], bordercolor=C["border"], relief="solid", borderwidth=1
        )
        s.configure("Inner.TFrame", background=C["card"])
        labels = {
            "Card.TLabel": {"background": C["card"]},
            "Title.TLabel": {"font": self.fonts["title"]},
            "Section.TLabel": {"background": C["card"], "font": self.fonts["section"]},
            "Muted.TLabel": {"background": C["card"], "foreground": C["muted"], "font": self.fonts["small"]},
            "MutedBg.TLabel": {"foreground": C["muted"], "font": self.fonts["small"]},
            "StatValue.TLabel": {"background": C["card"], "font": self.fonts["stat"]},
            "Metric.TLabel": {"background": C["card"], "font": self.fonts["metric"]},
            "StatName.TLabel": {
                "background": C["card"],
                "foreground": C["muted"],
                "font": self.fonts["small"],
            },
            "Status.TLabel": {
                "background": C["neutral_bg"],
                "foreground": C["muted"],
                "font": self.fonts["small"],
            },
        }
        for name, opts in labels.items():
            s.configure(name, **opts)
        s.configure("TButton", padding=(10, 5), background="#e9edf0", bordercolor=C["border"])
        s.map("TButton", background=[("active", "#dde3e8"), ("disabled", "#f1f3f5")])
        s.configure(
            "Accent.TButton",
            background=C["accent"],
            foreground="white",
            bordercolor=C["accent"],
            font=self.fonts["bold"],
        )
        s.map(
            "Accent.TButton",
            background=[("active", C["accent_active"]), ("disabled", "#9fb7d6")],
            foreground=[("disabled", "#eef3f9")],
        )
        s.configure(
            "Link.TButton", background=C["card"], foreground=C["accent"], borderwidth=0, padding=(0, 2)
        )
        s.map("Link.TButton", background=[("active", C["card"])], foreground=[("active", C["accent_active"])])
        s.configure("TCombobox", padding=4, arrowsize=14)
        s.map(
            "TCombobox",
            fieldbackground=[("readonly", C["card"])],
            selectbackground=[("readonly", C["card"])],
            selectforeground=[("readonly", C["text"])],
        )
        s.configure("TSpinbox", padding=3)
        s.configure("Treeview", rowheight=24, background=C["card"], fieldbackground=C["card"])
        s.configure("Treeview.Heading", font=(self.fonts["body"][0], 9, "bold"), background=C["neutral_bg"])
        s.configure("TProgressbar", background=C["accent"], troughcolor=C["neutral_bg"])

    def _menu(self):
        bar = tk.Menu(self.root)
        file = tk.Menu(bar, tearoff=False)
        file.add_command(label="Open recording…", accelerator="Ctrl+O", command=self.open_recording)
        file.add_command(label="Open example recording", command=self.open_example)
        file.add_command(label="Load model file…", command=self.load_model_file)
        file.add_separator()
        file.add_command(label="Export results (CSV)…", accelerator="Ctrl+E", command=self.export_csv)
        file.add_command(label="Save chart (PNG)…", accelerator="Ctrl+S", command=self.save_chart)
        file.add_separator()
        file.add_command(label="Quit", accelerator="Ctrl+Q", command=self.close)
        bar.add_cascade(label="File", menu=file)
        help_menu = tk.Menu(bar, tearoff=False)
        help_menu.add_command(label="Reading the results", command=self.show_help)
        help_menu.add_command(label="About", command=self.show_about)
        bar.add_cascade(label="Help", menu=help_menu)
        self.root.config(menu=bar)

    def _bind_keys(self):
        keys = {
            "<Control-o>": self.open_recording,
            "<Control-e>": self.export_csv,
            "<Control-s>": self.save_chart,
            "<Control-q>": self.close,
            "<F5>": self.reanalyze,
        }
        for key, action in keys.items():
            self.root.bind_all(key, lambda _e, a=action: a())

    # --------------------------------------------------------------- layout

    def _layout(self):
        header = ttk.Frame(self.root, padding=(18, 12, 18, 6))
        header.pack(fill="x")
        ttk.Label(header, text="Epilepsy Prediction System", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text=DISCLAIMER, style="MutedBg.TLabel").pack(side="right")

        self.status = ttk.Label(self.root, text="Ready", style="Status.TLabel", padding=(18, 4))
        self.status.pack(fill="x", side="bottom")

        body = ttk.Frame(self.root, padding=(18, 6, 18, 12))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        sidebar = ttk.Frame(body)
        sidebar.grid(row=0, column=0, sticky="ns", padx=(0, 14))
        self._model_card(sidebar)
        self._recording_card(sidebar)

        self.results_area = ttk.Frame(body)
        self.results_area.grid(row=0, column=1, sticky="nsew")
        self._empty_state()
        self._results_view()

    def _card(self, parent, title):
        card = ttk.Frame(parent, style="Card.TFrame", padding=14)
        card.pack(fill="x", pady=(0, 12))
        ttk.Label(card, text=title, style="Section.TLabel").pack(anchor="w", pady=(0, 8))
        return card

    def _muted(self, parent, text=""):
        return ttk.Label(
            parent, text=text, style="Muted.TLabel", wraplength=SIDEBAR_TEXT_WIDTH, justify="left"
        )

    def _model_card(self, parent):
        card = self._card(parent, "1  Model")
        self.model_choice = tk.StringVar()
        self.model_labels = {model_label(mid): mid for mid in MODEL_IDS}
        self.model_box = ttk.Combobox(
            card, textvariable=self.model_choice, values=list(self.model_labels), state="readonly", width=36
        )
        self.model_box.pack(fill="x")
        self.model_box.bind("<<ComboboxSelected>>", lambda _e: self._on_model_choice())
        self.model_state = self._muted(card)
        self.model_state.pack(anchor="w", pady=(6, 8))

        tiles = ttk.Frame(card, style="Inner.TFrame")
        tiles.pack(fill="x")
        self.metric_values = {}
        self.metric_names = []
        metrics = [
            ("accuracy", "Accuracy"),
            ("sensitivity", "Sensitivity"),
            ("specificity", "Specificity"),
            ("f1", "F1"),
        ]
        for i, (key, name) in enumerate(metrics):
            tile = ttk.Frame(tiles, style="Inner.TFrame")
            tile.grid(row=0, column=i, sticky="w", padx=(0, 14))
            value = ttk.Label(tile, text="–", style="Metric.TLabel")
            value.pack(anchor="w")
            caption = ttk.Label(tile, text=name, style="StatName.TLabel")
            caption.pack(anchor="w")
            self.metric_values[key] = value
            self.metric_names.append((value, caption))
        tiles.pack_configure(pady=(0, 12))

        buttons = ttk.Frame(card, style="Inner.TFrame")
        buttons.pack(fill="x")
        self.train_button = ttk.Button(buttons, text="Train", command=self.start_training)
        self.train_button.pack(side="left")
        ttk.Button(buttons, text="Load model file…", command=self.load_model_file).pack(side="left", padx=6)
        self.progress = ttk.Progressbar(card, mode="indeterminate")
        self.train_note = self._muted(card)

    def _recording_card(self, parent):
        card = self._card(parent, "2  Recording")
        self.open_button = ttk.Button(
            card, text="Open recording…", style="Accent.TButton", command=self.open_recording
        )
        self.open_button.pack(fill="x")
        ttk.Button(
            card, text="Try the example recording", style="Link.TButton", command=self.open_example
        ).pack(anchor="w", pady=(6, 4))
        self.file_info = self._muted(card, "No recording open.")
        self.file_info.pack(anchor="w", pady=(0, 10))

        grid = ttk.Frame(card, style="Inner.TFrame")
        grid.pack(fill="x")
        grid.columnconfigure(0, weight=1)
        ttk.Label(grid, text="Sampling rate (Hz)", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.sampling_rate = tk.StringVar(value="178")
        rate = self.rate_box = ttk.Spinbox(grid, from_=1, to=20000, textvariable=self.sampling_rate, width=8)
        rate.configure(command=self._settings_changed)
        rate.grid(row=0, column=1, sticky="e", pady=2)
        rate.bind("<Return>", lambda _e: self._settings_changed())
        rate.bind("<FocusOut>", lambda _e: self._settings_changed())
        ttk.Label(grid, text="Smoothing (s)", style="Card.TLabel").grid(row=1, column=0, sticky="w")
        self.smoothing = tk.StringVar(value=str(DEFAULT_SMOOTHING))
        smoothing = ttk.Spinbox(grid, values=SMOOTHING_CHOICES, textvariable=self.smoothing, width=8)
        smoothing.configure(state="readonly", wrap=False, command=self._settings_changed)
        smoothing.grid(row=1, column=1, sticky="e", pady=2)
        ttk.Label(grid, text="Alert threshold", style="Card.TLabel").grid(row=2, column=0, sticky="w")
        self.threshold = tk.StringVar(value=f"{DEFAULT_THRESHOLD:.2f}")
        threshold = ttk.Spinbox(grid, values=THRESHOLD_CHOICES, textvariable=self.threshold, width=8)
        threshold.configure(state="readonly", wrap=False, command=self._settings_changed)
        threshold.grid(row=2, column=1, sticky="e", pady=2)
        # Only shown for EDF files, which can hold several signals.
        self.channel_label = ttk.Label(grid, text="Channel", style="Card.TLabel")
        self.channel_label.grid(row=3, column=0, sticky="w")
        self.channel = tk.StringVar()
        self.channel_box = ttk.Combobox(grid, textvariable=self.channel, state="readonly", width=12)
        self.channel_box.grid(row=3, column=1, sticky="e", pady=2)
        self.channel_box.bind("<<ComboboxSelected>>", lambda _e: self._settings_changed())
        self.channel_label.grid_remove()
        self.channel_box.grid_remove()
        self._muted(
            card,
            "Rate and smoothing apply to continuous recordings (EDF files give their own rate); "
            "smoothing hides one-second "
            "blips (1 = off). A lower threshold catches more seizures but raises more false alarms.",
        ).pack(anchor="w", pady=(8, 0))

    def _empty_state(self):
        self.empty = ttk.Frame(self.results_area, style="Card.TFrame", padding=40)
        inner = ttk.Frame(self.empty, style="Inner.TFrame")
        inner.place(relx=0.5, rely=0.45, anchor="center")
        ttk.Label(inner, text="No recording analysed yet", style="Section.TLabel").pack()
        ttk.Label(
            inner,
            text="Choose a trained model, then open an EEG recording (CSV or EDF).\n"
            "Every second is classified, and seizure-like episodes are listed here.",
            style="Muted.TLabel",
            justify="center",
        ).pack(pady=(6, 14))
        ttk.Button(
            inner, text="Try the example recording", style="Accent.TButton", command=self.open_example
        ).pack()
        self.empty.pack(fill="both", expand=True)

    def _results_view(self):
        self.view = ttk.Frame(self.results_area)
        self.banner = tk.Frame(self.view, bg=C["neutral_bg"], padx=16, pady=12)
        self.banner.pack(fill="x")
        self.verdict = tk.Label(self.banner, font=self.fonts["verdict"], bg=C["neutral_bg"], anchor="w")
        self.verdict.pack(fill="x")
        self.verdict_detail = tk.Label(
            self.banner,
            font=self.fonts["body"],
            bg=C["neutral_bg"],
            fg=C["muted"],
            anchor="w",
            justify="left",
        )
        self.verdict_detail.pack(fill="x")

        stats = ttk.Frame(self.view, style="Card.TFrame", padding=(16, 10))
        stats.pack(fill="x", pady=10)
        self.stat_values = {}
        for key, name in [
            ("duration", "Duration"),
            ("seizure", "Seizure-like time"),
            ("episodes", "Episodes"),
            ("peak", "Peak score"),
        ]:
            tile = ttk.Frame(stats, style="Inner.TFrame")
            tile.pack(side="left", expand=True, fill="x")
            value = ttk.Label(tile, text="–", style="StatValue.TLabel")
            value.pack(anchor="w")
            ttk.Label(tile, text=name, style="StatName.TLabel").pack(anchor="w")
            self.stat_values[key] = value

        episodes = ttk.Frame(self.view, style="Card.TFrame", padding=10)
        episodes.pack(fill="x", side="bottom", pady=(10, 0))
        head = ttk.Frame(episodes, style="Inner.TFrame")
        head.pack(fill="x", pady=(0, 6))
        ttk.Label(head, text="Seizure-like episodes", style="Section.TLabel").pack(side="left")
        ttk.Button(head, text="Export CSV…", command=self.export_csv).pack(side="right")
        ttk.Button(head, text="Show all", command=self.show_all).pack(side="right", padx=6)
        self.table_note = ttk.Label(head, text="", style="Muted.TLabel")
        self.table_note.pack(side="left", padx=10)
        columns = ("n", "start", "end", "duration", "peak", "mean")
        titles = ("#", "Start", "End", "Duration", "Peak score", "Mean score")
        self.table = ttk.Treeview(episodes, columns=columns, show="headings", height=3, selectmode="browse")
        for col, title in zip(columns, titles, strict=True):
            self.table.heading(col, text=title)
            self.table.column(col, width=40 if col == "n" else 100, anchor="center")
        scroll = ttk.Scrollbar(episodes, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(fill="x")
        self.table.bind("<<TreeviewSelect>>", lambda _e: self._zoom_to_selection())

        chart = ttk.Frame(self.view, style="Card.TFrame", padding=6)
        chart.pack(fill="both", expand=True)
        self.figure = Figure(figsize=(8, 3.4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart)
        toolbar = NavigationToolbar2Tk(self.canvas, chart, pack_toolbar=False)
        toolbar.update()
        toolbar.configure(background=C["card"])
        for child in toolbar.winfo_children():
            with contextlib.suppress(tk.TclError):  # not every child takes a background
                child.configure(background=C["card"])
        toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    # ---------------------------------------------------------------- models

    def _on_model_choice(self):
        label = self.model_choice.get()
        if label in self.custom_models:
            self._load_model(self.custom_models[label], label)
        else:
            self.select_model(self.model_labels[label])

    def select_model(self, model_id):
        """Switch to a built-in model, loading its saved file if there is one."""
        self.model_choice.set(model_label(model_id))
        path = model_path(model_id)
        if path.exists():
            self._load_model(path, model_label(model_id), model_id)
        else:
            self._set_model(None, model_id, model_label(model_id), None)

    def _load_model(self, path, name, model_id=None):
        self._set_status(f"Loading {name}…")

        def work():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                info = load_model_info(path)
            return info, [str(w.message) for w in caught if "retrain" in str(w.message)]

        def done(result):
            info, notes = result
            self._set_model(info["model"], model_id, name, info)
            if notes:
                messagebox.showwarning("Model version", "\n\n".join(notes))

        self._background(work, done, "Could not load model")

    def _set_model(self, model, model_id, name, info):
        self.model, self.model_id, self.model_name, self.model_info = model, model_id, name, info
        metrics = (info or {}).get("metrics") or {}
        # Seizure-level results for the scalp model, per-second scores for the others.
        tiles = SCALP_TILES if "detected" in metrics else SEGMENT_TILES
        for (value, caption), (key, name, fmt) in zip(self.metric_names, tiles, strict=True):
            caption.config(text=name)
            value.config(text=fmt.format(metrics[key]) if key in metrics else "–")
        multichannel = getattr(model, "multichannel", False) or model_id == SCALP_ID
        if multichannel:  # its recommended settings, from patient-held-out evaluation
            self.smoothing.set(str(getattr(model, "smoothing", 9)))
            self.threshold.set(f"{getattr(model, 'threshold', 0.7):.2f}")
        elif self._multichannel_settings:
            self.smoothing.set(str(DEFAULT_SMOOTHING))
            self.threshold.set(f"{DEFAULT_THRESHOLD:.2f}")
        self._multichannel_settings = multichannel
        if model is None and model_id == SCALP_ID:
            self.model_state.config(
                text="Not trained yet. It needs the CHB-MIT recordings (about 6 GB): run "
                "python -m seizure scalp download, then python -m seizure scalp train."
            )
            self.train_button.config(text="Train", style="TButton")
        elif model is None:
            self.model_state.config(
                text="Not trained yet. Train it to use it; Bagging and the combined ensemble "
                "take a few minutes."
            )
            self.train_button.config(text="Train", style="Accent.TButton")
        else:
            trained = (info or {}).get("trained_at", "")[:10]
            state = f"Trained {trained}" if trained else "Loaded from file"
            if metrics:
                held_out = "patients" if multichannel else "recordings"
                state += f" · scores on {held_out} held out from training"
            if multichannel:
                state += ". Needs multichannel scalp EEG (EDF)"
            self.model_state.config(text=state + ".")
            self.train_button.config(text="Retrain", style="TButton")
        can_train = model_id in MODELS and not self.training
        self.train_button.state(["!disabled"] if can_train else ["disabled"])
        self._set_status(f"Model: {name}" if model is not None else f"{name} is not trained yet")
        self.reanalyze()

    def load_model_file(self):
        path = filedialog.askopenfilename(
            title="Load trained model",
            initialdir=MODEL_DIR,
            filetypes=[("Trained models", "*.joblib"), ("All files", "*.*")],
        )
        if not path:
            return
        if Path(MODEL_DIR).resolve() not in Path(path).resolve().parents and not messagebox.askyesno(
            "Load model file?",
            f"{Path(path).name} is not one of this program's models.\n\n"
            "Loading a model file runs code stored in it, so a file from an unknown "
            "source could harm this computer. Only load model files you trained or trust.\n\n"
            "Load it anyway?",
            icon="warning",
            default="no",
        ):
            return
        label = f"File: {Path(path).name}"
        self.custom_models[label] = path
        self.model_box.config(values=list(self.model_labels) + list(self.custom_models))
        self.model_choice.set(label)
        self._load_model(path, label)

    def start_training(self):
        if self.training or self.model_id not in MODELS:
            return
        model_id = self.model_id
        self.training = True
        self.train_button.state(["disabled"])
        self.model_box.state(["disabled"])
        self.progress.pack(fill="x", pady=(10, 4))
        self.progress.start(12)
        self.train_note.config(text=f"Training {MODELS[model_id].label}…")
        self.train_note.pack(anchor="w")

        def work():
            train(model_id, log=lambda msg: self.events.put(("note", msg)))
            return model_id

        def finish():
            self.training = False
            self.progress.stop()
            self.progress.pack_forget()
            self.train_note.pack_forget()
            self.model_box.state(["!disabled", "readonly"])

        def done(trained_id):
            finish()
            if self.model_id == trained_id:
                self.select_model(trained_id)
            self._set_status(f"{MODELS[trained_id].label} trained")

        def failed(message):
            finish()
            self.train_button.state(["!disabled"])
            messagebox.showerror("Training failed", message)

        self._background(work, done, "Training failed", on_error=failed)

    # ------------------------------------------------------------ recordings

    def open_recording(self):
        path = filedialog.askopenfilename(
            title="Open EEG recording",
            initialdir=self.recording_dir,
            filetypes=[
                ("EEG recordings", "*.csv *.edf"),
                ("CSV files", "*.csv"),
                ("EDF files", "*.edf"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.recording_dir = str(Path(path).parent)
            self._set_recording(path)

    def open_example(self):
        """The example that suits the current model: multichannel EDF or a single-column CSV."""
        if getattr(self.model, "multichannel", False) or self.model_id == SCALP_ID:
            self._set_recording(str(SCALP_EXAMPLE))
        else:
            self.sampling_rate.set("178")
            self._set_recording(str(EXAMPLE))

    def _set_recording(self, path):
        """Open ``path``; for EDF files, offer its channels and use its own sampling rate."""
        labels = []
        if is_edf(path):
            try:
                labels = channel_labels(path)
            except (OSError, ValueError) as exc:
                self._set_status("Could not open recording")
                messagebox.showerror("Could not analyse recording", str(exc))
                return
        self.recording = path
        self.channel_box.config(values=labels)
        self.channel.set(labels[0] if labels else "")
        for widget in (self.channel_label, self.channel_box):
            widget.grid() if len(labels) > 1 else widget.grid_remove()
        self.rate_box.state(["disabled"] if labels else ["!disabled"])
        self.reanalyze()

    def _settings_changed(self):
        if self._settings_after:
            self.root.after_cancel(self._settings_after)
        self._settings_after = self.root.after(300, self.reanalyze)

    def reanalyze(self):
        """Analyse the open recording with the current model and settings."""
        self._settings_after = None
        if not self.recording:
            return
        name = Path(self.recording).name
        if self.model is None:
            self.file_info.config(text=f"{name}\nTrain or load a model to analyse it.")
            return
        try:
            rate = float(self.sampling_rate.get())
            if rate <= 0:
                raise ValueError
        except ValueError:
            self._set_status("Enter a positive sampling rate")
            messagebox.showerror(
                "Invalid sampling rate", "Enter the sampling rate as a positive number of Hz."
            )
            return
        model, path, model_name = self.model, self.recording, self.model_name
        smoothing = int(self.smoothing.get())
        threshold = float(self.threshold.get())
        channel = self.channel.get() or None
        self._set_status(f"Analysing {name}…")

        def work():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return analyze(model, path, rate, smoothing, threshold, channel)

        def done(analysis):
            if path == self.recording and model is self.model:  # else superseded
                self.analysis = analysis
                self._show(analysis, model_name)

        def failed(message):
            self.file_info.config(text=f"{name}\nCould not be analysed.")
            self._set_status("Analysis failed")
            messagebox.showerror("Could not analyse recording", message)

        self._background(work, done, "Could not analyse recording", on_error=failed)

    def _show(self, a, model_name):
        name = Path(a.source).name
        if a.channels_used:
            layout = f"{a.channels_used} channels combined · chart: {a.channel}"
        elif a.channel is not None:
            layout = f"EDF channel {a.channel}, {a.sampling_rate:g} Hz"
        elif a.continuous:
            layout = f"continuous signal, {a.sampling_rate:g} Hz"
        else:
            layout = f"{a.seconds} separate segment{'s' * (a.seconds != 1)}"
        self.file_info.config(text=f"{name}\n{format_clock(a.seconds)} · {layout}")
        self.empty.pack_forget()
        self.view.pack(fill="both", expand=True)

        unit = "second" if a.continuous else "segment"
        if a.seizure_seconds:
            bg, fg, text = C["danger_bg"], C["danger"], "Seizure-like activity detected"
            n = len(a.episodes)
            detail = (
                f"{n} episode{'s' * (n != 1)} · {a.seizure_seconds} of {a.seconds} {unit}s · {model_name}\n"
                "Have a clinician review this recording."
            )
        else:
            bg, fg, text = C["ok_bg"], C["ok"], "No seizure-like activity detected"
            scope = f"All {a.seconds} {unit}s were" if a.seconds > 1 else f"The {unit} was"
            detail = f"{scope} classified as non-seizure · {model_name}"
        for widget in (self.banner, self.verdict, self.verdict_detail):
            widget.config(bg=bg)
        self.verdict.config(text=text, fg=fg)
        self.verdict_detail.config(text=detail)

        self.stat_values["duration"].config(text=format_clock(a.seconds))
        self.stat_values["seizure"].config(text=format_clock(a.seizure_seconds))
        self.stat_values["episodes"].config(text=str(len(a.episodes)))
        self.stat_values["peak"].config(text=f"{a.peak_score:.2f}")

        self.table.delete(*self.table.get_children())
        for i, ep in enumerate(a.episodes):
            values = (
                i + 1,
                format_clock(ep.start),
                format_clock(ep.end),
                f"{ep.duration} s",
                f"{ep.peak_score:.2f}",
                f"{ep.mean_score:.2f}",
            )
            self.table.insert("", "end", iid=str(i), values=values)
        if a.episodes:
            note = "Click one to zoom."
        else:
            note = f"None: no {unit} scored above {a.threshold:.2f}" + (
                " after smoothing." if a.continuous else "."
            )
        self.table_note.config(text=note)

        plot_recording(a.segments, a.results, a.scores, fig=self.figure)
        self.canvas.draw_idle()
        self.leds.show(bool(a.seizure_seconds))
        self._set_status(f"Analysed {name} with {model_name}")

    def _zoom_to_selection(self):
        selected = self.table.selection()
        if not selected or self.analysis is None:
            return
        ep = self.analysis.episodes[int(selected[0])]
        pad = max(3, ep.duration / 4)
        self.figure.axes[0].set_xlim(max(0, ep.start - pad), min(self.analysis.seconds, ep.end + pad))
        self.canvas.draw_idle()

    def show_all(self):
        if self.analysis is None:
            return
        self.table.selection_remove(self.table.selection())
        self.figure.axes[0].set_xlim(0, self.analysis.seconds)
        self.canvas.draw_idle()

    # --------------------------------------------------------------- exports

    def export_csv(self):
        if self.analysis is None:
            self._set_status("Nothing to export yet")
            return
        path = filedialog.asksaveasfilename(
            title="Export per-second results",
            defaultextension=".csv",
            initialfile=f"{Path(self.analysis.source).stem}_results.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if path:
            self.analysis.table().to_csv(path, index=False)
            self._set_status(f"Results saved to {path}")

    def save_chart(self):
        if self.analysis is None:
            self._set_status("Nothing to save yet")
            return
        path = filedialog.asksaveasfilename(
            title="Save chart",
            defaultextension=".png",
            initialfile=f"{Path(self.analysis.source).stem}_chart.png",
            filetypes=[("PNG image", "*.png")],
        )
        if path:
            self.figure.savefig(path, dpi=150)
            self._set_status(f"Chart saved to {path}")

    # ------------------------------------------------------------------ help

    def show_help(self):
        messagebox.showinfo(
            "Reading the results",
            "Each second of EEG gets a seizure score from 0 to 1: the model's probability, or, for "
            "majority-vote models, the share of member models voting 'seizure'. Seconds scoring "
            "above the alert threshold (default 0.5) count as seizure-like; with smoothing, the "
            "majority of neighbouring seconds decides. Lowering the threshold catches more "
            "seizures but raises more false alarms.\n\n"
            "Shaded areas on the chart and the episode list show those seconds. Use the chart "
            "toolbar to zoom and pan, or select an episode to jump to it.\n\n"
            "Model scores on the left were measured on recordings the model never saw in "
            "training. Results on EEG from other equipment can be less accurate.\n\n" + DISCLAIMER,
        )

    def show_about(self):
        messagebox.showinfo(
            "About",
            "Epilepsy Prediction System\n\nDetects seizure-like activity in single-channel EEG with "
            "ensemble machine-learning models trained on the UCI Epileptic Seizure Recognition "
            "dataset.\n\n" + DISCLAIMER,
        )

    # -------------------------------------------------------------- plumbing

    def close(self):
        """Switch the LEDs off, release the GPIO pins and close the window."""
        self.save_settings()
        self.leds.close()
        self.root.destroy()

    def save_settings(self):
        """Remember the model and settings for next time; failure to save is not an error."""
        settings = {
            "model": self.model_id if self.model_id in MODEL_IDS else self.settings.get("model"),
            "smoothing": self.smoothing.get(),
            "threshold": self.threshold.get(),
            "recording_dir": self.recording_dir,
        }
        path = settings_path()
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(settings, indent=2))

    def _set_status(self, text):
        self.status.config(text=text)

    def _background(self, work, on_done, error_title, on_error=None):
        """Run ``work`` in a thread and hand its result to ``on_done`` on the Tk thread."""
        self.jobs += 1
        self.root.config(cursor="watch")
        on_error = on_error or (lambda message: messagebox.showerror(error_title, message))

        def run():
            try:
                self.events.put(("done", (on_done, work())))
            except Exception as exc:  # reported in the GUI
                self.events.put(("done", (on_error, str(exc) or type(exc).__name__)))

        threading.Thread(target=run, daemon=True).start()

    @property
    def busy(self):
        return self.jobs > 0

    def _poll(self):
        """Apply results from background threads (Tk is not thread-safe)."""
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "note":
                self.train_note.config(text=payload)
                self._set_status(payload)
                continue
            self.jobs -= 1
            if not self.jobs:
                self.root.config(cursor="")
            callback, value = payload
            try:
                callback(value)
            except Exception as exc:  # keep polling whatever a callback does
                self._set_status("Something went wrong")
                messagebox.showerror("Unexpected error", f"{type(exc).__name__}: {exc}")
        self.root.after(50, self._poll)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
