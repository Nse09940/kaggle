"""Export an offline Kaggle notebook for prompt-grouped CatBoost validation."""

import base64
import bz2
import inspect
from pathlib import Path

import numpy as np
import pandas as pd

from build_external_notebook import code_cell
from build_stylometry_notebook import style_source
from experiments_cpu import extended_style_features
from ntl.data import LABELS, digest, read_split, read_train, write_json
from ntl.evaluate import PROBS
from ntl.submission import aligned_scores


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "notebooks/ntl_catboost_validation.ipynb"
BASELINE = ROOT / "runs/external_v9/oof.csv"
PRIMARY_BLEND = 0.20


def build_catboost():
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        loss_function="MultiClass", iterations=400, depth=5, learning_rate=0.07,
        border_count=32, l2_leaf_reg=6.0, leaf_estimation_iterations=3, rsm=0.7,
        auto_class_weights="Balanced", thread_count=3, random_seed=42,
        verbose=False, allow_writing_files=False,
    )


def grouped_catboost(dev, labels):
    features = extended_style_features(dev["text"].tolist())
    prediction = np.empty((len(dev), len(labels)), dtype=np.float64)
    for fold in sorted(dev["fold"].unique()):
        test = dev["fold"].to_numpy() == fold
        model = build_catboost()
        model.fit(features[~test], dev.loc[~test, "model"])
        prediction[test] = aligned_scores(model, features[test], labels)
        print(f"Finished CatBoost fold {fold}", flush=True)
    return prediction


def measure(dev, baseline, catboost, labels, primary_blend):
    from sklearn.metrics import balanced_accuracy_score

    y = dev["model"].to_numpy()
    folds = dev["fold"].to_numpy()
    labels = np.asarray(labels)

    def scores(probabilities):
        prediction = labels[np.argmax(probabilities, axis=1)]
        return {
            "overall": float(balanced_accuracy_score(y, prediction)),
            "folds": {
                str(fold): float(balanced_accuracy_score(y[folds == fold], prediction[folds == fold]))
                for fold in sorted(set(folds))
            },
        }

    primary = (1 - primary_blend) * baseline + primary_blend * catboost
    names = pd.Categorical(dev["model"], categories=labels).codes
    groups = pd.factorize(dev["prompt_group"], sort=True)[0]
    correct_delta = (labels[primary.argmax(axis=1)] == y).astype(int) - (labels[baseline.argmax(axis=1)] == y)
    n_groups = groups.max() + 1
    count = np.zeros((n_groups, len(labels)))
    delta = np.zeros_like(count)
    np.add.at(count, (groups, names), 1)
    np.add.at(delta, (groups, names), correct_delta)
    sampled = np.random.default_rng(42).integers(n_groups, size=(1000, n_groups))
    denominator = count[sampled].sum(axis=1)
    valid = (denominator > 0).all(axis=1)
    paired = (delta[sampled[valid]].sum(axis=1) / denominator[valid]).mean(axis=1)
    return {
        "baseline": scores(baseline),
        "catboost": scores(catboost),
        "primary_catboost_weight": primary_blend,
        "primary_blend": scores(primary),
        "primary_delta_95": np.quantile(paired, [0.025, 0.975]).tolist(),
        "other_blends_exploratory": {
            str(w): scores((1 - w) * baseline + w * catboost) for w in (0.10, 0.30, 0.50)
        },
    }


RUN = """from importlib.metadata import version
import base64
import bz2
import hashlib
import io
import json

raw = Path('/kaggle/input/competitions/name-that-llm/train.csv')
if hashlib.sha256(raw.read_bytes()).hexdigest() != TRAIN_SHA256:
    raise ValueError('The mounted training file differs from the official validation input')
train = pd.read_csv(raw, dtype=str, keep_default_na=False)
control = pd.read_csv(io.BytesIO(bz2.decompress(base64.b85decode(CONTROL_B85))), dtype={'id': str, 'prompt_group': str})
dev = control.merge(train[['id', 'text', 'model']], on=['id', 'model'], validate='one_to_one')
if len(dev) != len(control) or set(dev['fold']) != {0, 1, 2, 3}:
    raise ValueError('Validation must contain exactly the four fixed development folds')
if dev.groupby('prompt_group')['fold'].nunique().gt(1).any():
    raise ValueError('Related prompts must stay in the same fold')
pred = grouped_catboost(dev, LABELS)
result = measure(dev, dev[PROBS].to_numpy(), pred, LABELS, PRIMARY_BLEND)
result['catboost_version'] = version('catboost')
result['dev_rows'] = len(dev)
Path('/kaggle/working/catboost_metrics.json').write_text(json.dumps(result, indent=2))
print('CATBOOST_RESULT=' + json.dumps(result), flush=True)
"""


def main():
    raw = ROOT / "data/raw"
    dev = read_split(raw, read_train(raw)).query("split == 'dev'")
    control = pd.read_csv(BASELINE, dtype={"id": str, "prompt_group": str})
    keys = ["id", "model", "prompt_group", "fold"]
    if len(dev) != len(control) or len(dev[keys].merge(control[keys], on=keys, validate="one_to_one")) != len(dev):
        raise ValueError("Baseline predictions don't match the fixed development folds")
    compact = control[keys + PROBS].to_csv(index=False, float_format="%.9g").encode()
    block = base64.b85encode(bz2.compress(compact)).decode("ascii")
    settings = (
        f"LABELS = {LABELS!r}\nPROBS = {PROBS!r}\nPRIMARY_BLEND = {PRIMARY_BLEND!r}\n"
        f"TRAIN_SHA256 = {digest(raw / 'train.csv')!r}\nCONTROL_B85 = {block!r}\n"
    )
    cells = [{
        "id": "intro", "cell_type": "markdown", "metadata": {},
        "source": [
            "# Name That LLM · CatBoost grouped validation\n",
            "Four frozen development folds. The primary comparison gives stylistic CatBoost ",
            "a 20% weight against the existing external-data control.\n",
        ],
    }]
    sources = {
        "baseline-style-helpers": (ROOT / "ntl/baseline.py").read_text(encoding="utf-8"),
        "probability-helpers": (ROOT / "ntl/submission.py").read_text(encoding="utf-8"),
        "extended-style": style_source(),
        "settings": settings,
        "catboost-model": "\n\n".join(inspect.getsource(f) for f in (build_catboost, grouped_catboost, measure)),
        "validate": RUN,
    }
    for name, source in sources.items():
        compile(source, f"{NOTEBOOK.name}:{name}", "exec")
        cells.append(code_cell(name, source))
    write_json(NOTEBOOK, {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    })
    if NOTEBOOK.stat().st_size >= 1_000_000:
        raise ValueError("Validation notebook exceeds the Kaggle source-size limit")
    print(f"{NOTEBOOK.name}: {NOTEBOOK.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
