"""Evaluation report: ``python -m seizure report``.

Writes charts and a Markdown summary to a folder:

* ``curves.png``      ROC and precision-recall curves of every model, from
                      out-of-fold scores (5-fold cross-validation by recording)
* ``confusion.png``   out-of-fold confusion matrices
* ``importance.png``  which features matter, by permutation importance
* ``robustness.png``  how scores change when the EEG is rescaled or noisy,
                      a rough stand-in for other recording equipment
* ``report.md``       the numbers behind the charts, including seizure-level
                      results (seizures caught, false alarms per hour) and
                      how they change with the alert threshold
"""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .data import DEFAULT_DATASET, load_dataset, recording_folds, train_test_split_by_recording
from .events import event_metrics, segment_numbers, stream_order
from .features import EEGFeatures
from .models import MODELS, RANDOM_STATE
from .predict import seizure_scores
from .training import _fit_spec, evaluate, score_predictions

AMPLITUDE_SCALES = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
NOISE_LEVELS = [0.0, 0.25, 0.5, 1.0, 2.0]  # noise sd as a multiple of typical non-seizure sd
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def _event_row(metrics):
    delay = metrics["median_delay_s"]
    return f"{metrics['detected']:.1%} | {metrics['false_alarms_per_hour']:.1f} | " + (
        "–" if np.isnan(delay) else f"{delay:g} s"
    )


def seizure_level_lines(results, y, order, focus, smoothing=3):
    """Markdown for the seizure-level section, from out-of-fold scores."""
    y_stream = np.asarray(y)[order]
    lines = [
        "## Seizure-level results",
        "",
        "Held-out recordings joined in random order into one stream "
        f"({len(order) / 3600:.1f} hours), threshold 0.5, {smoothing}-second smoothing. "
        "*Offline* uses a centred window, as for recorded files; *live* uses the last "
        f"{smoothing} seconds only, as the monitor must. A false alarm is a detected episode "
        "with no seizure second in it. The joins between 23-second recordings are artificial, "
        "so compare models and settings with these numbers rather than reading them as "
        "clinical performance. Seizure recordings here are seizure from their first second, "
        "so the delay only shows how quickly each detector reacts after an abrupt onset.",
        "",
        "| Model | Seizures caught | False alarms / hour | Median delay | "
        "Live: caught | Live: false alarms / hour | Live: delay |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m, r in results.items():
        s = r["scores"][order]
        offline = event_metrics(y_stream, s, 0.5, smoothing)
        live = event_metrics(y_stream, s, 0.5, smoothing, causal=True)
        lines.append(f"| {MODELS[m].label} | {_event_row(offline)} | {_event_row(live)} |")

    if focus in results:
        s = results[focus]["scores"][order]
        lines += [
            "",
            f"### Alert threshold ({MODELS[focus].label})",
            "",
            "Lower thresholds catch more seizure seconds and raise more false alarms. "
            "Set it with `--threshold` (CLI, monitor) or *Alert threshold* in the app.",
            "",
            "| Threshold | Sensitivity | Specificity | Seizures caught | False alarms / hour | "
            "Median delay | Live: false alarms / hour |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for t in THRESHOLDS:
            per_second = score_predictions(y, (results[focus]["scores"] > t).astype(int))
            offline = event_metrics(y_stream, s, t, smoothing)
            live = event_metrics(y_stream, s, t, smoothing, causal=True)
            lines.append(
                f"| {t:.1f} | {per_second['sensitivity']:.1%} | {per_second['specificity']:.1%} | "
                f"{_event_row(offline)} | {live['false_alarms_per_hour']:.1f} |"
            )
    return lines + [""]


def out_of_fold(model_ids, X, y, groups, n_splits=5, log=print):
    """Out-of-fold seizure scores and predictions for each model."""
    results = {m: {"scores": np.zeros(len(y)), "preds": np.zeros(len(y), dtype=int)} for m in model_ids}
    for i, (tr, te) in enumerate(recording_folds(X, y, groups, n_splits), 1):
        log(f"fold {i}/{n_splits}")
        for m in model_ids:
            model = _fit_spec(m, X.iloc[tr], y.iloc[tr])
            results[m]["scores"][te] = seizure_scores(model, X.iloc[te])
            results[m]["preds"][te] = model.predict(X.iloc[te])
    return results


def plot_curves(results, y):
    fig = Figure(figsize=(10, 4.2), dpi=100)
    roc_ax, pr_ax = fig.subplots(1, 2)
    for m, r in results.items():
        fpr, tpr, _ = roc_curve(y, r["scores"])
        roc_ax.plot(fpr, tpr, label=f"{m} (AUC {auc(fpr, tpr):.3f})")
        prec, rec, _ = precision_recall_curve(y, r["scores"])
        pr_ax.plot(rec, prec, label=f"{m} (AP {average_precision_score(y, r['scores']):.3f})")
    roc_ax.plot([0, 1], [0, 1], color="#bbb", linestyle="--", linewidth=0.8)
    roc_ax.set(xlabel="False positive rate (1 - specificity)", ylabel="Sensitivity", title="ROC")
    pr_ax.set(xlabel="Sensitivity (recall)", ylabel="Precision", title="Precision-recall")
    for ax in (roc_ax, pr_ax):
        ax.legend(fontsize=8, loc="lower right" if ax is roc_ax else "lower left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_confusion(results, y):
    fig = Figure(figsize=(3 * len(results), 3), dpi=100)
    axes = np.atleast_1d(fig.subplots(1, len(results)))
    for ax, (m, r) in zip(axes, results.items(), strict=True):
        cm = confusion_matrix(y, r["preds"], labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set(
            title=m,
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["normal", "seizure"],
            yticklabels=["normal", "seizure"],
        )
        ax.set_xlabel("Predicted")
        if ax is axes[0]:
            ax.set_ylabel("Actual")
    fig.tight_layout()
    return fig


def feature_importance(model_id, X_train, y_train, X_test, y_test):
    """Permutation importance (drop in F1) of each feature on held-out data."""
    model = _fit_spec(model_id, X_train, y_train)
    extractor = EEGFeatures()
    classifier = model.steps[-1][1]
    result = permutation_importance(
        classifier,
        extractor.transform(X_test),
        y_test,
        scoring="f1",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    names = extractor.get_feature_names_out()
    order = np.argsort(result.importances_mean)[::-1]
    return [(names[i], result.importances_mean[i], result.importances_std[i]) for i in order]


def plot_importance(importance, model_id):
    names, means, stds = zip(*importance[::-1], strict=True)
    fig = Figure(figsize=(6, 6), dpi=100)
    ax = fig.subplots()
    ax.barh(names, means, xerr=stds, color="tab:blue")
    ax.set(
        xlabel="Drop in F1 when the feature is shuffled",
        title=f"Feature importance ({MODELS[model_id].label})",
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def robustness(model_id, X_train, y_train, X_test, y_test):
    """Held-out scores under amplitude rescaling and added white noise."""
    model = _fit_spec(model_id, X_train, y_train)
    rng = np.random.default_rng(RANDOM_STATE)
    typical_sd = float(np.median(X_test[y_test == 0].std(axis=1)))
    scale = {s: evaluate(model, X_test * s, y_test) for s in AMPLITUDE_SCALES}
    noise = {
        n: evaluate(model, X_test + rng.normal(0, n * typical_sd, X_test.shape), y_test) for n in NOISE_LEVELS
    }
    return scale, noise


def plot_robustness(scale, noise, model_id):
    fig = Figure(figsize=(10, 3.8), dpi=100)
    a, b = fig.subplots(1, 2)
    for ax, data, xlabel in (
        (a, scale, "Amplitude scale factor"),
        (b, noise, "Added noise (x typical non-seizure SD)"),
    ):
        xs = list(data)
        for metric in ("sensitivity", "specificity", "f1"):
            ax.plot(xs, [data[x][metric] for x in xs], marker="o", label=metric)
        ax.set(xlabel=xlabel, ylim=(0, 1.02))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    a.set_xscale("log", base=2)
    a.set_xticks(AMPLITUDE_SCALES, [f"×{x:g}" for x in AMPLITUDE_SCALES])
    a.minorticks_off()
    a.set_title(f"Rescaled EEG ({MODELS[model_id].label})", fontsize=10)
    b.set_title("Noisy EEG", fontsize=10)
    fig.tight_layout()
    return fig


def build_report(out_dir, model_ids=None, focus="gb", dataset=DEFAULT_DATASET, n_splits=5, log=print):
    """Write the charts and ``report.md`` to ``out_dir``; returns the report path."""
    model_ids = list(model_ids or [m for m in MODELS if not MODELS[m].members])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    X, y, groups = load_dataset(dataset)

    log("Cross-validating " + ", ".join(model_ids))
    results = out_of_fold(model_ids, X, y, groups, n_splits, log)
    plot_curves(results, y).savefig(out / "curves.png")
    plot_confusion(results, y).savefig(out / "confusion.png")
    order = stream_order(groups, segment_numbers(dataset))

    log(f"Feature importance and robustness for {focus}")
    X_train, X_test, y_train, y_test = train_test_split_by_recording(X, y, groups)
    importance = feature_importance(focus, X_train, y_train, X_test, y_test)
    plot_importance(importance, focus).savefig(out / "importance.png")
    scale, noise = robustness(focus, X_train, y_train, X_test, y_test)
    plot_robustness(scale, noise, focus).savefig(out / "robustness.png")

    lines = [
        "# Evaluation report",
        "",
        f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC from `{Path(dataset).name}` "
        f"({len(y)} segments, {groups.nunique()} recordings, {int(y.sum())} seizure segments).",
        f"Scores are out-of-fold over {n_splits} stratified folds by recording, one second "
        "per segment, no smoothing.",
        "",
        "| Model | ROC AUC | Avg. precision | Accuracy | Sensitivity | Specificity | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m, r in results.items():
        metrics = score_predictions(y, r["preds"])
        lines.append(
            f"| {MODELS[m].label} | {roc_auc_score(y, r['scores']):.3f} | "
            f"{average_precision_score(y, r['scores']):.3f} | "
            + " | ".join(f"{metrics[k]:.1%}" for k in ("accuracy", "sensitivity", "specificity", "f1"))
            + " |"
        )
    lines += [
        "",
        "![ROC and precision-recall curves](curves.png)",
        "",
        "![Confusion matrices](confusion.png)",
        "",
        *seizure_level_lines(results, y, order, focus),
        f"## Feature importance ({MODELS[focus].label})",
        "",
        "Drop in held-out F1 when one feature is shuffled. Correlated features share "
        "credit, so a low value does not mean a feature is useless.",
        "",
        "| Feature | Drop in F1 |",
        "|---|---:|",
    ]
    lines += [f"| {n} | {mean:.3f} ± {sd:.3f} |" for n, mean, sd in importance[:10]]
    lines += [
        "",
        "![Feature importance](importance.png)",
        "",
        f"## Robustness ({MODELS[focus].label})",
        "",
        "Held-out recordings rescaled, or with white noise added. Large drops mean the "
        "model depends on this dataset's amplitude calibration or noise level and needs "
        "retraining before use on other equipment.",
        "",
        "| Amplitude scale | Sensitivity | Specificity | F1 |",
        "|---:|---:|---:|---:|",
    ]
    lines += [
        f"| ×{s:g} | {v['sensitivity']:.1%} | {v['specificity']:.1%} | {v['f1']:.1%} |"
        for s, v in scale.items()
    ]
    lines += ["", "| Noise (× typical SD) | Sensitivity | Specificity | F1 |", "|---:|---:|---:|---:|"]
    lines += [
        f"| {n:g} | {v['sensitivity']:.1%} | {v['specificity']:.1%} | {v['f1']:.1%} |"
        for n, v in noise.items()
    ]
    lines += ["", "![Robustness](robustness.png)", ""]
    path = out / "report.md"
    path.write_text("\n".join(lines))
    log(f"Report written to {path}")
    return path
