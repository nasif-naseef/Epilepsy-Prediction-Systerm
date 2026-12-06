"""Command line.

    python -m seizure train rf            train, save and score on held-out recordings
    python -m seizure evaluate rf         5-fold cross-validation by recording
    python -m seizure predict FILE.csv    classify each segment of a patient record
"""

import argparse
import sys

from .data import DEFAULT_DATASET
from .models import MODELS
from .predict import load_patient_csv, predict
from .training import cross_validate, load_model, model_path, train

DISCLAIMER = "Research prototype: not a medical device. Do not use for diagnosis."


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

    p_pred = sub.add_parser("predict", help="classify each segment in a patient CSV")
    p_pred.add_argument("csv")
    p_pred.add_argument("--model", default="rf", help="model id or path to a .joblib file")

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
    results = predict(model, load_patient_csv(args.csv))
    for i, r in enumerate(results, 1):
        print(f"segment {i}: {'seizure activity' if r else 'no seizure activity'}")
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
