"""Four-fold ablation that adds provenance-checked v9 rows to the CPU baseline."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from threadpoolctl import threadpool_limits

from ntl.baseline import fit_baseline
from ntl.data import LABELS, digest, read_split, read_train, write_json
from ntl.evaluate import assess, compare_predictions, save_predictions, score_frame


ID_TYPES = {"id": str, "prompt_id": str, "prompt_group": str}
PROMPT_LIMIT = 250
EXTERNAL_WEIGHT_RATIO = 0.25


def fixed_external_prompts(checked):
    prompt_ids = sorted(
        checked["prompt_id"].unique(),
        key=lambda prompt: hashlib.sha256(prompt.encode()).hexdigest(),
    )
    return checked.loc[checked["prompt_id"].isin(prompt_ids[:PROMPT_LIMIT])]


def training_weights(official, extra):
    official_counts = official.value_counts()
    extra_counts = extra.value_counts().reindex(official_counts.index, fill_value=0)
    class_mass = len(official) / len(LABELS)
    ratios = EXTERNAL_WEIGHT_RATIO * extra_counts.gt(0)
    official_masses = class_mass / (1 + ratios)
    extra_masses = ratios * official_masses
    return np.concatenate([
        official.map(official_masses / official_counts).to_numpy(),
        extra.map(extra_masses / extra_counts.replace(0, np.nan)).to_numpy(),
    ])


def refit_with_external(estimator, fit, external, configuration):
    feature_pipeline = estimator.named_steps["features"]
    classifier = estimator.named_steps["classifier"]
    # Freeze all feature fitting to the official training portion of this fold.
    # Preserve the baseline prior and overall loss scale while mixing the extra examples.
    combined_labels = pd.concat([fit["model"], external["model"]], ignore_index=True)
    aligned_rows = vstack([
        feature_pipeline.transform(fit["text"]),
        feature_pipeline.transform(external["text"]),
    ], format="csr")
    weights = training_weights(fit["model"], external["model"])
    classifier.set_params(class_weight=None, warm_start=True)
    with threadpool_limits(limits=configuration.get("threads", 1)):
        classifier.fit(aligned_rows, combined_labels, sample_weight=weights)
    return estimator


def run_fold(fold, dev, external, control, configuration, out):
    start = perf_counter()
    validation = dev.loc[dev["fold"].eq(fold)]
    fit = dev.loc[dev["fold"].ne(fold)]
    estimator = fit_baseline(fit["text"], fit["model"], configuration)
    recovered = score_frame(validation, estimator).set_index("id")["prediction"]
    expected = control.loc[control["fold"].eq(fold)].set_index("id")["prediction"]
    if not recovered.sort_index().equals(expected.sort_index()):
        raise ValueError(f"Existing baseline predictions did not reproduce on fold {fold}")
    refit_with_external(estimator, fit, external, configuration)
    scored = score_frame(validation, estimator)
    save_predictions(out / f"fold-{fold}.csv", scored)
    score = assess(scored)["balanced_accuracy"]
    elapsed = perf_counter() - start
    write_json(out / f"fold-{fold}.json", {"elapsed_seconds": elapsed})
    print(f"Fold {fold}: BA={score:.6f}, {elapsed:.1f} s", flush=True)
    return scored, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fold", type=int, help="Run just one fold and save its OOF predictions")
    modes.add_argument("--summarize", action="store_true", help="Summarize previously completed folds")
    args = parser.parse_args()
    root = Path("data")
    ext_path = root / "external/audited_prvsiyan_v9.csv"
    control_dir = Path("runs/char_word_style-5ff8b9c29111ca")
    output = Path("runs/external_v9")
    output.mkdir(parents=True, exist_ok=True)
    train = read_split(root / "raw", read_train(root / "raw"))
    dev = train.loc[train["split"].eq("dev")].copy()
    control = pd.read_csv(control_dir / "oof.csv", dtype=ID_TYPES)
    control_config = json.loads((control_dir / "metrics.json").read_text(encoding="utf-8"))["config"]
    valid_schema = set(LABELS)
    checked = pd.read_csv(ext_path, dtype=str, keep_default_na=False)
    if (
        checked.empty
        or checked["id"].duplicated().any()
        or not checked["model"].isin(valid_schema).all()
        or set(checked["prompt_id"]) & set(train["prompt_id"])
    ):
        raise ValueError("Invalid audited external data")
    external = fixed_external_prompts(checked)
    folds = sorted(dev["fold"].unique())
    print(f"Audited external rows used: {len(external)}, prompts: {external['prompt_id'].nunique()}", flush=True)
    if args.fold is not None:
        if args.fold not in folds:
            parser.error(f"--fold must be one of {folds}")
        run_fold(args.fold, dev, external, control, control_config, output)
        return
    if args.summarize:
        fitted = [
            (
                pd.read_csv(output / f"fold-{fold}.csv", dtype=ID_TYPES),
                json.loads((output / f"fold-{fold}.json").read_text(encoding="utf-8"))["elapsed_seconds"],
            )
            for fold in folds
        ]
    else:
        fitted = [run_fold(fold, dev, external, control, control_config, output) for fold in folds]
    oof = pd.concat([prediction for prediction, _ in fitted], ignore_index=True)
    save_predictions(output / "oof.csv", oof)
    metrics = assess(oof)
    metrics.update(compare_predictions(control, oof))
    metrics["control_balanced_accuracy"] = assess(control)["balanced_accuracy"]
    metrics["fold_scores"] = {str(fold): assess(prediction)["balanced_accuracy"] for fold, (prediction, _) in zip(folds, fitted)}
    metrics["fold_runtime_seconds"] = {str(fold): elapsed for fold, (_, elapsed) in zip(folds, fitted)}
    metrics["external_rows"] = len(external)
    metrics["external_prompts"] = external["prompt_id"].nunique()
    metrics["external_weight_ratio"] = EXTERNAL_WEIGHT_RATIO
    metrics["external_sha256"] = digest(ext_path)
    metrics["control_sha256"] = digest(control_dir / "oof.csv")
    metrics["development_caveat"] = "Source used full official train length statistics. This is exploratory grouped OOF."
    write_json(output / "metrics.json", metrics)
    print(f"Overall BA={metrics['balanced_accuracy']:.6f}; delta={metrics['candidate_minus_control']:+.6f}", flush=True)


if __name__ == "__main__":
    main()
