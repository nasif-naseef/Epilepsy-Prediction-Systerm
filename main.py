"""Epilepsy Prediction System: desktop GUI.

Train a model (or load a saved one), then pick a patient CSV to classify each
of its EEG segments. Training runs in the background so the window stays
responsive. On a Raspberry Pi with RPi.GPIO installed, a red LED (GPIO 24)
lights for seizure activity and a green LED (GPIO 23) otherwise.
"""

import queue
import threading
import tkinter as tk
import warnings
from tkinter import filedialog, messagebox

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from seizure import (
    DISCLAIMER,
    MODELS,
    load_patient_csv,
    format_clock,
    plot_recording,
    predict,
    seizure_intervals,
    seizure_scores,
    train,
)
from seizure.data import PROJECT_ROOT
from seizure.training import MODEL_DIR, format_metrics, load_model_info

BG = "lightgrey"
BUTTON = {"bg": "brown", "fg": "white", "font": ("Helvetica", 10, "bold"), "width": 30}


class Leds:
    """Status LEDs on a Raspberry Pi; does nothing elsewhere."""

    GREEN, RED = 23, 24

    def __init__(self):
        try:
            import RPi.GPIO as GPIO
        except ImportError:
            self.gpio = None
            return
        self.gpio = GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        for pin in (self.GREEN, self.RED):
            GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)

    def show(self, seizure):
        if self.gpio:
            self.gpio.output(self.RED, seizure)
            self.gpio.output(self.GREEN, not seizure)


class App:
    def __init__(self, root):
        self.root = root
        self.model = None
        self.model_label = None
        self.busy = False
        self.events = queue.Queue()
        self.leds = Leds()

        root.title("Epilepsy Prediction System")
        root.configure(bg=BG, padx=20, pady=15)
        root.resizable(False, False)

        tk.Label(root, text="Epilepsy Prediction System", bg=BG,
                 font=("Helvetica", 14, "bold")).pack(pady=(0, 10))
        self.status = tk.Label(root, text="No model loaded", bg=BG, width=45,
                               wraplength=380, justify="center")
        self.status.pack(pady=(0, 10))

        tk.Button(root, text="Train Model", command=self.open_training, **BUTTON).pack(pady=3)
        tk.Button(root, text="Choose Trained Model", command=self.choose_model, **BUTTON).pack(pady=3)
        self.predict_button = tk.Button(root, text="Select Patient Record",
                                        command=self.predict_file, state="disabled", **BUTTON)
        self.predict_button.pack(pady=3)

        rate_row = tk.Frame(root, bg=BG)
        rate_row.pack(pady=(6, 0))
        tk.Label(rate_row, text="Sampling rate of single-column recordings (Hz):",
                 bg=BG, font=("Helvetica", 9)).pack(side="left")
        self.sampling_rate = tk.StringVar(value="178")
        tk.Entry(rate_row, textvariable=self.sampling_rate, width=6).pack(side="left", padx=4)

        tk.Label(root, text=DISCLAIMER, bg=BG, fg="#444", font=("Helvetica", 8),
                 wraplength=380).pack(pady=(12, 0))
        root.after(100, self.poll_events)

    # Models -------------------------------------------------------------

    def set_model(self, model_id, model):
        self.model = model
        self.model_label = MODELS[model_id].label if model_id in MODELS else model_id
        self.status.config(text=f"Model: {self.model_label}")
        self.predict_button.config(state="normal")

    def open_training(self):
        win = tk.Toplevel(self.root, bg=BG, padx=20, pady=15)
        win.title("Select Ensemble Method")
        win.resizable(False, False)
        tk.Label(win, text="Select Ensemble Method:", bg=BG,
                 font=("Helvetica", 14, "bold")).pack(pady=(0, 10))
        for model_id, spec in MODELS.items():
            tk.Button(win, text=spec.label, command=lambda m=model_id: self.start_training(m),
                      **BUTTON).pack(pady=3)
        tk.Label(win, text="Bagging and the combined ensemble can take several minutes.",
                 bg=BG, font=("Helvetica", 8)).pack(pady=(8, 4))
        tk.Button(win, text="Close", bg="black", fg="white", command=win.destroy).pack()

    def start_training(self, model_id):
        if self.busy:
            messagebox.showinfo("Busy", "A model is already training.")
            return
        self.busy = True
        self.status.config(text=f"Training {MODELS[model_id].label}...")

        def work():
            try:
                model, metrics, _ = train(model_id, log=lambda msg: self.events.put(("log", msg)))
                self.events.put(("trained", (model_id, model, metrics)))
            except Exception as exc:  # report any failure in the GUI
                self.events.put(("error", f"Training failed: {exc}"))

        threading.Thread(target=work, daemon=True).start()

    def poll_events(self):
        """Apply results from the training thread (Tk is not thread-safe)."""
        while not self.events.empty():
            kind, payload = self.events.get()
            if kind == "log":
                print(payload)
                self.status.config(text=payload)
            elif kind == "trained":
                self.busy = False
                model_id, model, metrics = payload
                self.set_model(model_id, model)
                messagebox.showinfo(
                    "Training done",
                    f"{MODELS[model_id].label}\n\nScores on recordings held out from training:\n"
                    + format_metrics(metrics).replace(", ", "\n"),
                )
            elif kind == "error":
                self.busy = False
                self.status.config(text=payload)
                messagebox.showerror("Error", payload)
        self.root.after(100, self.poll_events)

    def choose_model(self):
        path = filedialog.askopenfilename(
            title="Select Trained Model", initialdir=MODEL_DIR,
            filetypes=[("Trained models", "*.joblib"), ("All files", "*.*")])
        if not path:
            return
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                info = load_model_info(path)
        except Exception as exc:
            messagebox.showerror("Could not load model", str(exc))
            return
        self.set_model(info["model_id"], info["model"])
        details = [f"Model: {self.model_label}"]
        if info.get("trained_at"):
            details.append(f"Trained: {info['trained_at'][:10]}")
        if info.get("metrics"):
            details.append("Held-out scores:\n" + format_metrics(info["metrics"]).replace(", ", "\n"))
        details += [f"Warning: {w.message}" for w in caught]
        messagebox.showinfo("Model loaded", "\n\n".join(details))

    # Prediction ---------------------------------------------------------

    def predict_file(self):
        path = filedialog.askopenfilename(
            title="Select Patient Record", initialdir=PROJECT_ROOT / "Input",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            rate = float(self.sampling_rate.get())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                segments = load_patient_csv(path, rate)
            results = predict(self.model, segments)
            scores = seizure_scores(self.model, segments)
        except Exception as exc:
            messagebox.showerror("Could not classify record", str(exc))
            return
        self.leds.show(any(results))
        self.show_results(segments, results, scores)

    def show_results(self, segments, results, scores):
        n_seizure = sum(results)
        win = tk.Toplevel(self.root, bg=BG, padx=10, pady=10)
        win.title("Result")

        if n_seizure:
            intervals = seizure_intervals(results)
            spans = ", ".join(f"{format_clock(a)}-{format_clock(b)}" for a, b in intervals[:5])
            more = " ..." if len(intervals) > 5 else ""
            summary = (f"Seizure-like activity in {n_seizure} of {len(results)} second(s): "
                       f"{spans}{more}. Please consult a clinician.")
            colour = "#a00000"
        else:
            summary = f"No seizure-like activity detected in {len(results)} second(s)."
            colour = "#006000"
        tk.Label(win, text=summary, bg=BG, fg=colour, font=("Helvetica", 11, "bold"),
                 wraplength=650).pack()
        tk.Label(win, text=f"Model: {self.model_label}", bg=BG).pack()

        fig = plot_recording(segments, results, scores)
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack()
        tk.Label(win, text=DISCLAIMER, bg=BG, font=("Helvetica", 8)).pack()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
