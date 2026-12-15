"""Command line.

python -m seizure train rf            train, save and score on held-out recordings
python -m seizure evaluate rf         5-fold cross-validation by recording
python -m seizure report              charts and report.md comparing all models
python -m seizure predict FILE...    classify each second of CSV or EDF recordings
python -m seizure monitor             classify a live sample stream second by second
"""

import argparse
import contextlib
import csv
import sys

from .data import DEFAULT_DATASET
from .models import MODELS
from .predict import DEFAULT_SMOOTHING, DEFAULT_THRESHOLD, DISCLAIMER, format_clock
from .training import cross_validate, load_model, model_path, train

SUMMARY_COLUMNS = [
    "file",
    "channel",
    "seconds",
    "seizure_seconds",
    "episodes",
    "first_onset_s",
    "peak_score",
    "error",
]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m seizure", description=DISCLAIMER)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train a model and report held-out scores")
    p_train.add_argument("model", choices=list(MODELS), help="model id")
    p_train.add_argument("--dataset", default=DEFAULT_DATASET, help="training CSV")

    p_eval = sub.add_parser("evaluate", help="cross-validate a model by recording (nothing is saved)")
    p_eval.add_argument("model", choices=list(MODELS), help="model id")
    p_eval.add_argument("--folds", type=int, default=5)
    p_eval.add_argument("--dataset", default=DEFAULT_DATASET, help="training CSV")

    p_rep = sub.add_parser("report", help="write evaluation charts and report.md to a folder")
    p_rep.add_argument("--out", default="reports", help="output folder (default: reports)")
    p_rep.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        help="models to compare (default: all except the combined ensemble)",
    )
    p_rep.add_argument(
        "--focus",
        default="gb",
        choices=list(MODELS),
        help="model for feature importance and robustness (default: gb)",
    )
    p_rep.add_argument("--dataset", default=DEFAULT_DATASET, help="training CSV")

    p_pred = sub.add_parser("predict", help="classify each second of one or more recordings")
    p_pred.add_argument(
        "files",
        nargs="+",
        metavar="FILE",
        help="CSV (178-column segments or a single-column signal) or EDF recording",
    )
    p_pred.add_argument("--channel", help="EDF channel to analyse, by name or number (default: the first)")
    p_pred.add_argument("--summary", metavar="CSV", help="write one row per file to this CSV")
    p_pred.add_argument(
        "--model",
        default="rf",
        help="model id (rf, gb, ..., or scalp for multichannel scalp EEG in EDF) or a .joblib file",
    )
    p_pred.add_argument(
        "--sampling-rate", type=float, default=178, help="Hz, for single-column CSV signals (default 178)"
    )
    p_pred.add_argument(
        "--smoothing",
        type=int,
        default=None,
        metavar="SECONDS",
        help="majority window for continuous recordings, odd; 1 = off "
        "(default 3, or the model's own: 9 for scalp)",
    )
    p_pred.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="seizure score above which a second counts as seizure (default 0.5, 0.7 for scalp; "
        "lower catches more seizures but raises more false alarms)",
    )
    p_pred.add_argument("--all", action="store_true", help="list every segment, not only seizure intervals")
    p_pred.add_argument("--plot", metavar="PNG", help="save a chart of the recording")

    p_mon = sub.add_parser("monitor", help="classify a live EEG stream (one sample per line)")
    p_mon.add_argument("--source", default="-", help="file to read, or - for standard input (default)")
    p_mon.add_argument("--model", default="gb", help="model id or path to a .joblib file")
    p_mon.add_argument("--sampling-rate", type=float, default=178, help="Hz (default 178)")
    p_mon.add_argument(
        "--smoothing",
        type=int,
        default=DEFAULT_SMOOTHING,
        metavar="SECONDS",
        help="majority over the last N seconds; 1 = off (default 3)",
    )
    p_mon.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="seizure score above which a second counts as seizure (default 0.5; lower catches "
        "more seizures but raises more false alarms)",
    )
    p_mon.add_argument(
        "--realtime",
        action="store_true",
        help="replay a file at recording speed instead of as fast as possible",
    )
    p_mon.add_argument("--verbose", action="store_true", help="print every second, not only changes")
    p_mon.add_argument("--leds", action="store_true", help="drive Raspberry Pi status LEDs")

    p_scalp = sub.add_parser("scalp", help="CHB-MIT scalp EEG: download, evaluate, train the scalp model")
    p_scalp.add_argument("action", choices=["download", "evaluate", "train"])
    p_scalp.add_argument("--data", default=None, help="CHB-MIT folder (default: Dataset/chbmit)")
    p_scalp.add_argument("--cases", nargs="+", help="download only these cases, e.g. chb01 chb02")
    p_scalp.add_argument("--out", default="reports/scalp.md", help="evaluation report (evaluate)")

    args = parser.parse_args(argv)

    if args.command == "train":
        train(args.model, args.dataset)
        return 0
    if args.command == "evaluate":
        cross_validate(args.model, args.dataset, n_splits=args.folds)
        return 0
    if args.command == "report":
        from .report import build_report

        if MODELS[args.focus].members:
            parser.error("--focus must be a single model, not a combined ensemble")
        build_report(args.out, args.models, args.focus, args.dataset)
        return 0

    if args.command == "scalp":
        return _scalp(args)

    model = _load(args.model)
    if model is None:
        return 1
    if args.smoothing is None:
        args.smoothing = getattr(model, "smoothing", DEFAULT_SMOOTHING)
    if args.threshold is None:
        args.threshold = getattr(model, "threshold", DEFAULT_THRESHOLD)
    if args.command == "monitor":
        if getattr(model, "multichannel", False):
            print("The scalp model needs whole multichannel recordings; use predict with an EDF file.",
                  file=sys.stderr)  # fmt: skip
            return 1
        return _monitor(model, args)

    if args.plot and len(args.files) > 1:
        parser.error("--plot works with a single file")
    rows, failed = [], 0
    for i, path in enumerate(args.files):
        if len(args.files) > 1:
            print(("\n" if i else "") + f"== {path} ==")
        a, error = _predict_one(model, path, args)
        if a is None:
            failed += 1
            rows.append(dict.fromkeys(SUMMARY_COLUMNS, "") | {"file": path, "error": error})
            continue
        rows.append(
            {
                "file": path,
                "channel": a.channel or "",
                "seconds": a.seconds,
                "seizure_seconds": a.seizure_seconds,
                "episodes": len(a.episodes),
                "first_onset_s": a.episodes[0].start if a.episodes else "",
                "peak_score": round(a.peak_score, 4),
                "error": "",
            }
        )
    if args.summary:
        with open(args.summary, "w", newline="") as f:
            writer = csv.DictWriter(f, SUMMARY_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Summary saved to {args.summary}")
    if len(args.files) > 1:
        flagged = sum(1 for r in rows if r.get("episodes"))
        print(f"\n{flagged} of {len(args.files)} recordings show seizure activity" +
              (f"; {failed} could not be analysed." if failed else "."))  # fmt: skip
    print(DISCLAIMER)
    return 1 if failed else 0


def _predict_one(model, path, args):
    from .analysis import analyze

    try:
        a = analyze(model, path, args.sampling_rate, args.smoothing, args.threshold, args.channel)
    except (OSError, ValueError) as exc:
        print(f"Cannot analyse {path}: {exc}", file=sys.stderr)
        return None, str(exc)
    if a.channels_used:
        print(f"{a.channels_used} channels combined; chart shows {a.channel} at {a.sampling_rate:g} Hz")
    elif a.channel is not None:
        print(f"Channel {a.channel} at {a.sampling_rate:g} Hz")
        if args.sampling_rate != 178:
            print("Note: EDF files state their own sampling rate; --sampling-rate is ignored.",
                  file=sys.stderr)  # fmt: skip
    elif not a.continuous and args.sampling_rate != a.sampling_rate:
        print("Note: --sampling-rate only applies to single-column signals; segment files are 178 Hz.",
              file=sys.stderr)  # fmt: skip

    unit = "second" if a.continuous else "segment"
    if args.all or a.seconds <= 10:
        for i, (r, score) in enumerate(zip(a.results, a.scores, strict=True), 1):
            label = "seizure activity" if r else "no seizure activity"
            print(f"{unit} {i}: {label} (seizure score {score:.2f})")
    print(f"{a.seizure_seconds} of {a.seconds} {unit}s show seizure activity.")
    for ep in a.episodes:
        print(
            f"  seizure activity {format_clock(ep.start)}-{format_clock(ep.end)} "
            f"(peak score {ep.peak_score:.2f})"
        )
    if args.plot:
        from .plotting import plot_recording

        plot_recording(a.segments, a.results, a.scores).savefig(args.plot, dpi=150)
        print(f"Chart saved to {args.plot}")
    return a, ""


def _load(model):
    path = model_path(model) if model in MODELS or model == "scalp" else model
    try:
        return load_model(path)[1]
    except FileNotFoundError:
        how = "scalp train" if model == "scalp" else f"train {model}"
        print(f"No trained model at {path}. Train it first: python -m seizure {how}", file=sys.stderr)
        return None


def _scalp(args):
    from . import scalp

    root = args.data or scalp.DEFAULT_ROOT
    try:
        if args.action == "download":
            scalp.download(root, args.cases)
            scalp.build_cache(root)
        elif args.action == "evaluate":
            baseline = _load("gb")
            scalp.evaluate_report(root, args.out, baseline=baseline)
        else:
            scalp.train_detector(root, exclude=scalp.EXAMPLE_PATIENTS)
    except (OSError, ValueError) as exc:
        print(f"Scalp {args.action} failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _monitor(model, args):
    from .leds import Leds
    from .monitor import run

    leds = Leds() if args.leds else None
    if leds:
        leds.show(False)  # green until seizure-like activity is detected
    print(
        f"Monitoring {'standard input' if args.source == '-' else args.source} "
        f"at {args.sampling_rate:g} Hz. {DISCLAIMER}",
        file=sys.stderr,
    )
    try:
        stdin = args.source == "-"
        with contextlib.nullcontext(sys.stdin) if stdin else open(args.source) as source:
            seconds = run(
                model,
                source,
                args.sampling_rate,
                args.smoothing,
                args.realtime,
                args.verbose,
                on_change=leds.show if leds else None,
                threshold=args.threshold,
            )
    except (OSError, ValueError) as exc:
        print(f"Monitoring stopped: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if leds:
            leds.close()
    print(f"Stream ended after {format_clock(seconds)}.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
