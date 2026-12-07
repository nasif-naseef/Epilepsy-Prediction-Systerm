"""Command line.

python -m seizure train rf            train, save and score on held-out recordings
python -m seizure evaluate rf         5-fold cross-validation by recording
python -m seizure report              charts and report.md comparing all models
python -m seizure predict FILE.csv    classify each segment of a patient record
python -m seizure monitor             classify a live sample stream second by second
"""

import argparse
import contextlib
import sys

from .data import DEFAULT_DATASET
from .models import MODELS
from .predict import DEFAULT_SMOOTHING, DEFAULT_THRESHOLD, DISCLAIMER, format_clock
from .training import cross_validate, load_model, model_path, train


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

    p_pred = sub.add_parser("predict", help="classify each second of a patient CSV")
    p_pred.add_argument("csv", help="178-column segments, or a single-column continuous signal")
    p_pred.add_argument("--model", default="rf", help="model id or path to a .joblib file")
    p_pred.add_argument(
        "--sampling-rate", type=float, default=178, help="Hz, for single-column signals (default 178)"
    )
    p_pred.add_argument(
        "--smoothing",
        type=int,
        default=DEFAULT_SMOOTHING,
        metavar="SECONDS",
        help="majority window for single-column signals, odd; 1 = off (default 3)",
    )
    p_pred.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="seizure score above which a second counts as seizure (default 0.5; lower catches "
        "more seizures but raises more false alarms)",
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

    model = _load(args.model)
    if model is None:
        return 1
    if args.command == "monitor":
        return _monitor(model, args)

    from .analysis import analyze

    try:
        a = analyze(model, args.csv, args.sampling_rate, args.smoothing, args.threshold)
    except (OSError, ValueError) as exc:
        print(f"Cannot analyse {args.csv}: {exc}", file=sys.stderr)
        return 1
    if not a.continuous and args.sampling_rate != a.sampling_rate:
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
    print(DISCLAIMER)
    return 0


def _load(model):
    path = model_path(model) if model in MODELS else model
    try:
        return load_model(path)[1]
    except FileNotFoundError:
        print(f"No trained model at {path}. Train it first: python -m seizure train {model}", file=sys.stderr)
        return None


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
