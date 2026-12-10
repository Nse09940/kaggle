import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .baseline import fit_baseline
from .data import LABELS, digest, read_split, read_train, write_json
from .submission import aligned_scores


PROBS = [f"p_{label}" for label in LABELS]


def assess(predictions):
    observed = predictions["model"]
    predicted = predictions["prediction"]
    matrix = confusion_matrix(observed, predicted, labels=LABELS)
    support = matrix.sum(axis=1)
    recall = np.divide(matrix.diagonal(), support, out=np.zeros(len(LABELS)), where=support > 0)
    errors = [
        {
            "models": [LABELS[i], LABELS[j]],
            "wrong_each_way": [int(matrix[i, j]), int(matrix[j, i])],
            "possible_ba_gain": (matrix[i, j] / support[i] + matrix[j, i] / support[j]) / len(LABELS),
        }
        for i in range(len(LABELS))
        for j in range(i + 1, len(LABELS))
        if support[i] and support[j] and matrix[i, j] + matrix[j, i]
    ]
    bins = pd.cut(predictions["words"], [0, 60, 120, 180, 250, np.inf], include_lowest=True)
    length_results = {}
    for band, group in predictions.groupby(bins, observed=True):
        band_matrix = confusion_matrix(group["model"], group["prediction"], labels=LABELS)
        band_support = band_matrix.sum(axis=1)
        present = band_support > 0
        length_results[str(band)] = {
            "rows": len(group),
            "classes": int(present.sum()),
            "balanced_accuracy_present_classes": float((band_matrix.diagonal()[present] / band_support[present]).mean()),
        }
    return {
        "balanced_accuracy": float(recall[support > 0].mean()),
        "recall": {label: float(value) for label, value, count in zip(LABELS, recall, support) if count},
        "support": dict(zip(LABELS, map(int, support))),
        "confusion_matrix": matrix.tolist(),
        "length_bands": length_results,
        "pair_opportunities": sorted(errors, key=lambda pair: pair["possible_ba_gain"], reverse=True),
    }


def score_frame(frame, estimator):
    scores = aligned_scores(estimator, frame["text"], LABELS)
    scored = frame[["id", "prompt_id", "prompt_group", "model", "fold"]].reset_index(drop=True)
    scored["words"] = frame["text"].str.split().str.len().to_numpy()
    scored["prediction"] = np.asarray(LABELS)[scores.argmax(axis=1)]
    return pd.concat([scored, pd.DataFrame(scores, columns=PROBS)], axis=1)


def run_key(raw, config):
    manifest = json.loads((raw.parent / "manifest.json").read_text(encoding="utf-8"))
    inputs = {
        "train": manifest["files_sha256"]["train.csv"],
        "split": manifest["split_sha256"],
        "config": config,
        "source": {path.name: digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:14]


def save_predictions(path, predictions):
    temporary = path.with_suffix(".tmp")
    predictions.to_csv(temporary, index=False)
    temporary.replace(path)


def append_summary(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run_cv(raw, config, runs):
    train = read_split(raw, read_train(raw))
    dev = train[train["split"] == "dev"]
    key = run_key(raw, config)
    experiment = runs / f'{config["variant"]}-{key}'
    report_path = experiment / "metrics.json"
    if report_path.exists():
        return report_path
    experiment.mkdir(parents=True, exist_ok=True)
    predictions = []
    fold_times = {}
    for fold in sorted(dev["fold"].unique()):
        subset = dev[dev["fold"] == fold]
        cache = experiment / f"fold-{fold}.csv"
        timer = perf_counter()
        if cache.exists():
            scored = pd.read_csv(cache, dtype={"id": str, "prompt_id": str, "prompt_group": str})
        else:
            fit = dev[dev["fold"] != fold]
            estimator = fit_baseline(fit["text"], fit["model"], config)
            scored = score_frame(subset, estimator)
            save_predictions(cache, scored)
        if scored["id"].duplicated().any() or set(scored["id"]) != set(subset["id"]):
            raise ValueError(f"Incomplete or invalid cache for fold {fold}")
        fold_times[str(fold)] = perf_counter() - timer
        predictions.append(scored)
    oof = pd.concat(predictions, ignore_index=True)
    save_predictions(experiment / "oof.csv", oof)
    results = assess(oof)
    results["fold_scores"] = {str(fold): assess(subset)["balanced_accuracy"] for fold, subset in oof.groupby("fold")}
    results["fit_and_cache_read_seconds_by_fold"] = fold_times
    results["config"] = config
    results["train_sha256"] = digest(raw / "train.csv")
    write_json(report_path, results)
    append_summary(runs / "experiments.csv", {
        "run_key": key, "variant": config["variant"], "score_type": "grouped_oof",
        "balanced_accuracy": results["balanced_accuracy"], "train_sha256": results["train_sha256"],
        "seed": config.get("seed", 42), "elapsed_seconds": sum(fold_times.values()),
    })
    return report_path


def run_holdout(raw, config, runs):
    train = read_split(raw, read_train(raw))
    dev = train[train["split"] == "dev"]
    holdout = train[train["split"] == "holdout"]
    key = run_key(raw, config)
    experiment = runs / f'{config["variant"]}-{key}'
    report_path = experiment / "holdout_metrics.json"
    if report_path.exists():
        return report_path
    experiment.mkdir(parents=True, exist_ok=True)
    estimator = fit_baseline(dev["text"], dev["model"], config)
    predictions = score_frame(holdout, estimator)
    save_predictions(experiment / "holdout.csv", predictions)
    results = assess(predictions)
    results["config"] = config
    results["train_sha256"] = digest(raw / "train.csv")
    write_json(report_path, results)
    return report_path


def compare_predictions(control, candidate, samples=1000, seed=42):
    columns = ["id", "prompt_group", "model", "fold", "prediction"]
    pairs = control[columns].merge(candidate[columns], on=columns[:-1], suffixes=("_control", "_candidate"), validate="one_to_one")
    if len(pairs) != len(control) or len(pairs) != len(candidate):
        raise ValueError("Both runs must use the same IDs, labels and folds")
    groups, classes = pd.factorize(pairs["prompt_group"], sort=True)[0], pd.Categorical(pairs["model"], categories=LABELS).codes
    shape = (max(groups) + 1, len(LABELS))
    correct_delta = (pairs["prediction_candidate"] == pairs["model"]).astype(int) - (pairs["prediction_control"] == pairs["model"]).astype(int)
    support, delta = np.zeros(shape), np.zeros(shape)
    np.add.at(support, (groups, classes), 1)
    np.add.at(delta, (groups, classes), correct_delta)
    rng = np.random.default_rng(seed)
    totals = support.sum(axis=0)
    if (totals == 0).any():
        raise ValueError("Comparison requires every model to be represented")
    distribution = []
    for _ in range(samples):
        chosen = rng.integers(shape[0], size=shape[0])
        sampled_support = support[chosen].sum(axis=0)
        if (sampled_support > 0).all():
            distribution.append((delta[chosen].sum(axis=0) / sampled_support).mean())
    if not distribution:
        raise ValueError("No bootstrap resample contains every model")
    return {
        "candidate_minus_control": float((delta.sum(axis=0) / totals).mean()),
        "prompt_bootstrap_95": np.quantile(distribution, [0.025, 0.975]).tolist(),
        "valid_bootstrap_samples": len(distribution),
    }
