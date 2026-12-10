"""Re-rank closely related models using answers to matched prompts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments_cpu import extended_style_features, make_frame, shape_texts
from ntl.data import LABELS, read_split, read_train, write_json
from ntl.evaluate import PROBS, assess, compare_predictions, save_predictions


ROOT = Path(__file__).resolve().parent
PAIRS = (
    ("gemini-3.7-flash", "gemini-3.8-flash"),
    ("glm-5.3", "glm-5.3-flash"),
    ("gpt-5.6-luna", "gpt-5.6-sol"),
)
PRIMARY_WEIGHT = 0.35


def unscaled_features(texts):
    shape = shape_texts(texts)
    lexical = HashingVectorizer(
        analyzer="char", ngram_range=(3, 5), lowercase=False, n_features=2**16,
        alternate_sign=False, dtype=np.float64,
    )
    syntax = HashingVectorizer(
        tokenizer=str.split, token_pattern=None, ngram_range=(2, 4), lowercase=False,
        n_features=2**15, alternate_sign=False, dtype=np.float64,
    )
    return lexical.transform(texts), syntax.transform(shape), extended_style_features(texts)


def combine_features(raw, scaler):
    lexical, syntax, style = raw
    numeric = sparse.csr_matrix(np.clip(scaler.transform(style), -5.0, 5.0) * 0.05)
    return sparse.hstack([lexical, syntax * 0.7, numeric], format="csr")


def fit_experts(x, rows, official):
    estimators = []
    for pair in PAIRS:
        eligible = rows["model"].isin(pair).to_numpy()
        positions = np.flatnonzero(eligible)
        positions_table = rows.iloc[positions][["model", "prompt_id", "source"]].assign(position=positions)
        matched = positions_table.pivot_table(
            index=["source", "prompt_id"], columns="model", values="position", aggfunc="first",
        ).reindex(columns=list(pair)).dropna()
        left, right = matched.to_numpy().astype(int).T
        # Training on both orientations removes any ordering signal from the input table.
        contrast = x[right] - x[left]
        pair_labels = rows.iloc[positions]["model"].eq(pair[1]).to_numpy(dtype=int)
        weights = np.where(official[positions], 1.0, 0.3)
        if len(left):
            contrast_weight = np.where(official[left], 0.8, 0.35)
            fit_x = sparse.vstack([x[positions], contrast, -contrast], format="csr")
            fit_y = np.concatenate([pair_labels, np.ones(len(left)), np.zeros(len(left))])
            weights = np.concatenate([weights, contrast_weight, contrast_weight])
        else:
            fit_x, fit_y = x[positions], pair_labels
        if set(fit_y) != {0, 1}:
            raise ValueError(f"Missing one model of the expert pair {pair}")
        model = LogisticRegression(solver="liblinear", C=1.0, max_iter=150, random_state=42)
        with threadpool_limits(1):
            model.fit(fit_x, fit_y, sample_weight=weights)
        estimators.append(model)
    return estimators


def re_rank(probabilities, expert_logits, labels, weight, *, strict=True):
    """Keep family mass, updating only the odds of eligible sibling alternatives."""
    blended = probabilities.copy()
    order = np.argsort(probabilities, axis=1)
    winner, runner_up = order[:, -1], order[:, -2]
    changed = {}
    for pair, expert in zip(PAIRS, expert_logits):
        left, right = (labels.index(member) for member in pair)
        eligible = ((winner == left) & (runner_up == right)) | ((winner == right) & (runner_up == left))
        if not strict:
            in_top_three = (order[:, -3:] == left).any(axis=1) & (order[:, -3:] == right).any(axis=1)
            eligible = in_top_three & ((winner == left) | (winner == right))
        prior = probabilities[eligible][:, [left, right]]
        mass = prior.sum(axis=1)
        old_odds = np.log(np.maximum(prior[:, 1], 1e-12)) - np.log(np.maximum(prior[:, 0], 1e-12))
        right_share = expit((1 - weight) * old_odds + weight * expert[eligible])
        blended[eligible, left] = mass * (1 - right_share)
        blended[eligible, right] = mass * right_share
        changed[" vs ".join(pair)] = int(eligible.sum())
    return blended, changed


def select_raw(raw, indices):
    return tuple(part[indices] for part in raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/sibling_odds")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw_path = ROOT / "data/raw"
    dev = read_split(raw_path, read_train(raw_path)).query("split == 'dev'").reset_index(drop=True)
    baseline = pd.read_csv(
        ROOT / "runs/external_v9/oof.csv", dtype={"id": str, "prompt_group": str},
    ).set_index("id").loc[dev["id"]].reset_index()
    if not baseline[["id", "model", "fold"]].equals(dev[["id", "model", "fold"]].astype(baseline[["id", "model", "fold"]].dtypes)):
        raise ValueError("Current baseline OOF does not match the fixed development folds")

    covered = {label for pair in PAIRS for label in pair}
    external = pd.read_csv(ROOT / "data/external/audited_prvsiyan_v9.csv", dtype=str, keep_default_na=False)
    external = external.loc[external["model"].isin(covered), ["text", "model", "prompt_id"]]
    if set(external["prompt_id"]) & set(dev["prompt_id"]):
        raise ValueError("External prompt IDs overlap the development split")
    all_rows = pd.concat([dev.assign(source="official"), external.assign(source="external")], ignore_index=True)
    raw = unscaled_features(all_rows["text"].tolist())
    official = all_rows["source"].eq("official").to_numpy()
    pairs = np.empty((len(PAIRS), len(dev)), dtype=np.float64)
    for fold in sorted(dev["fold"].unique()):
        test = all_rows["fold"].eq(fold).to_numpy()
        fit = (~test) & all_rows["model"].isin(covered).to_numpy()
        scale = StandardScaler().fit(raw[-1][fit & official])
        x_fit = combine_features(select_raw(raw, fit), scale)
        models = fit_experts(x_fit, all_rows.loc[fit], official[fit])
        x_test = combine_features(select_raw(raw, test), scale)
        pairs[:, test[:len(dev)]] = [model.decision_function(x_test) for model in models]
        print(f"Finished sibling experts for fold {fold}", flush=True)

    control = baseline[PROBS].to_numpy()
    meta = baseline[["id", "prompt_id", "prompt_group", "model", "fold", "words"]]
    candidates = {}
    for mode, weight in (("primary", PRIMARY_WEIGHT), ("strict_20", .20), ("strict_60", .60), ("top3_35", .35)):
        probs, coverage = re_rank(control, pairs, LABELS, weight, strict=mode != "top3_35")
        scored = make_frame(meta, probs)
        candidates[mode] = {
            "overall": assess(scored)["balanced_accuracy"],
            "folds": {str(fold): assess(part)["balanced_accuracy"] for fold, part in scored.groupby("fold")},
            "covered_by_pair": coverage,
            "net_gain": compare_predictions(baseline, scored, samples=1000),
        }
        if mode == "primary":
            save_predictions(args.out / "oof.csv", scored)
    result = {
        "baseline": assess(baseline)["balanced_accuracy"],
        "primary_weight": PRIMARY_WEIGHT,
        "pairs": PAIRS,
        "external_rows": len(external),
        "candidates": candidates,
    }
    write_json(args.out / "metrics.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
