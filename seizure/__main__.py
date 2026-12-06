"""Command line.

    python -m seizure train rf            train, save and score on held-out recordings
    python -m seizure evaluate rf         5-fold cross-validation by recording
    python -m seizure predict FILE.csv    classify each segment of a patient record
"""

import argparse
import sys

from .data import DEFAULT_DATASET
from .models import MODELS
from .predict import (
    DISCLAIMER,
    format_clock,
    load_patient_csv,
    predict,
    seizure_intervals,
    seizure_scores,
)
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

    p_pred = sub.add_parser("predict", help="classify each second of a patient CSV")
    p_pred.add_argument("csv", help="178-column segments, or a single-column continuous signal")
    p_pred.add_argument("--model", default="rf", help="model id or path to a .joblib file")
    p_pred.add_argument("--sampling-rate", type=float, default=178,
                        help="Hz, for single-column signals (default 178)")
    p_pred.add_argument("--all", action="store_true",
                        help="list every segment, not only seizure intervals")
    p_pred.add_argument("--plot", metavar="PNG", help="save a chart of the recording")

    args = parser.parse_args(argv)

    if args.command == "train":
        train(args.model, args.dataset)
        return 0
    if args.command == "evaluate":
        cross_validate(args.model, args.dataset, n_splits=args.folds)
        return 0

    path = model_path(args.model) if args.model in MODELS else args.model
    try:
        _, model = load_model(path)
    except FileNotFoundError:
        print(f"No trained model at {path}. Train it first: python -m seizure train {args.model}",
              file=sys.stderr)
        return 1
    try:
        segments = load_patient_csv(args.csv, args.sampling_rate)
    except (OSError, ValueError) as exc:
        print(f"Cannot read {args.csv}: {exc}", file=sys.stderr)
        return 1
    results = predict(model, segments)
    scores = seizure_scores(model, segments)

    if args.all or len(results) <= 10:
        for i, (r, score) in enumerate(zip(results, scores), 1):
            label = "seizure activity" if r else "no seizure activity"
            print(f"segment {i}: {label} (seizure score {score:.2f})")
    intervals = seizure_intervals(results)
    print(f"{sum(results)} of {len(results)} one-second segments show seizure activity.")
    for start, end in intervals:
        peak = max(scores[start:end])
        print(f"  seizure activity {format_clock(start)}-{format_clock(end)} (peak score {peak:.2f})")
    if args.plot:
        from .plotting import plot_recording
        plot_recording(segments, results, scores).savefig(args.plot, dpi=150)
        print(f"Chart saved to {args.plot}")
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
