"""Classify style and its deviation from semantically related answers."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments_cpu import extended_style_features, make_frame, shape_texts
from experiments_external import fixed_external_prompts
from ntl.data import LABELS, read_split, read_train, write_json
from ntl.evaluate import PROBS, assess, compare_predictions, save_predictions


ROOT = Path(__file__).resolve().parent
MAIN_WEIGHT = 0.55


def topic_vectorizer():
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=40000, dtype=np.float32,
        stop_words="english", sublinear_tf=True,
    )


def infer_neighbors(topics, limit=9):
    n = topics.shape[0]
    if n < 2:
        return sparse.csr_matrix((n, n), dtype=np.float32)
    similarity = (topics @ topics.T).toarray()
    np.fill_diagonal(similarity, 0)
    k = min(n - 1, limit)
    nearest = np.argpartition(similarity, -k, axis=1)[:, -k:]
    rows = np.broadcast_to(np.arange(n)[:, None], nearest.shape)
    strength = similarity[rows, nearest]
    threshold = np.maximum(0.13, strength.max(axis=1, keepdims=True) * 0.57)
    values = np.where(strength >= threshold, strength ** 1.5, 0)
    # Shrink evidence from weak or isolated neighborhoods without forcing a group size.
    values /= 0.08 + values.sum(axis=1, keepdims=True)
    result = sparse.csr_matrix((values.ravel(), (rows.ravel(), nearest.ravel())), shape=(n, n))
    result.eliminate_zeros()
    return result


def matched_neighbors(keys):
    codes = pd.factorize(keys, sort=True)[0]
    positions = np.arange(len(keys))
    groups = sparse.csr_matrix(
        (np.ones(len(keys), dtype=np.float32), (positions, codes)),
        shape=(len(keys), codes.max() + 1),
    )
    neighbors = (groups @ groups.T).tocsr()
    neighbors.setdiag(0)
    neighbors.eliminate_zeros()
    count = np.asarray(neighbors.sum(axis=1)).ravel()
    return sparse.diags(1.0 / np.maximum(count, 1)) @ neighbors


def feature_views():
    return (
        TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=42000,
                        lowercase=False, min_df=2, sublinear_tf=True, dtype=np.float32),
        TfidfVectorizer(ngram_range=(1, 2), max_features=23000, min_df=2,
                        sublinear_tf=True, dtype=np.float32),
        TfidfVectorizer(tokenizer=str.split, token_pattern=None, ngram_range=(2, 4),
                        lowercase=False, max_features=17000, min_df=2, sublinear_tf=True,
                        dtype=np.float32),
    )


def top_features(x, limit):
    trimmed = x.tocsr(copy=True)
    for start, end in zip(trimmed.indptr[:-1], trimmed.indptr[1:]):
        if end - start > limit:
            values = trimmed.data[start:end]
            drop = np.argpartition(np.abs(values), -limit)[:-limit]
            values[drop] = 0
    trimmed.eliminate_zeros()
    return trimmed


def assemble(views, style, affinity):
    char, word, syntactic = views
    numeric = sparse.csr_matrix(style.astype(np.float32))
    residuals = [top_features(x - affinity @ x, 180) for x in (char, word, syntactic)]
    relative_style = numeric - affinity @ numeric
    return sparse.hstack([
        0.60 * char, 0.40 * word, 0.55 * syntactic, 0.08 * numeric,
        1.00 * residuals[0], 0.75 * residuals[1],
        0.65 * residuals[2], 0.13 * relative_style,
    ], format="csr", dtype=np.float32)


def fit_predict(fit, query):
    official = fit["source"].eq("official").to_numpy()
    fit_text, query_text = fit["text"].tolist(), query["text"].tolist()
    fitter = topic_vectorizer().fit(fit.loc[official, "text"])
    topic_fit, topic_query = fitter.transform(fit_text), fitter.transform(query_text)
    fit_graph = 0.65 * matched_neighbors(fit[["source", "prompt_id"]].apply(tuple, axis=1)) + 0.35 * infer_neighbors(topic_fit)
    query_graph = infer_neighbors(topic_query)
    inputs_fit = (fit_text, fit_text, shape_texts(fit_text))
    inputs_query = (query_text, query_text, shape_texts(query_text))
    matrices_fit, matrices_query = [], []
    for vectorizer, left, right in zip(feature_views(), inputs_fit, inputs_query):
        vectorizer.fit(left)
        matrices_fit.append(top_features(vectorizer.transform(left), 230))
        matrices_query.append(top_features(vectorizer.transform(right), 230))
    style_fit = extended_style_features(fit_text)
    scale = StandardScaler().fit(style_fit[official])
    style_query = np.clip(scale.transform(extended_style_features(query_text)), -5, 5)
    x_fit = assemble(matrices_fit, np.clip(scale.transform(style_fit), -5, 5), fit_graph)
    x_query = assemble(matrices_query, style_query, query_graph)
    labels = fit["model"].reset_index(drop=True)
    weight = pd.Series(np.where(official, 1.0, 0.32))
    weight *= len(weight) / (len(LABELS) * weight.groupby(labels).transform("sum"))
    model = SGDClassifier(
        loss="log_loss", alpha=0.00006, max_iter=35, tol=None,
        average=True, random_state=42, n_jobs=1,
    )
    with threadpool_limits(2):
        model.fit(x_fit, labels, sample_weight=weight.to_numpy())
    order = [list(model.classes_).index(label) for label in LABELS]
    return softmax(model.decision_function(x_query)[:, order] / 1.5, axis=1), query_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/prompt_residual")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = ROOT / "data/raw"
    dev = read_split(raw, read_train(raw)).query("split == 'dev'").reset_index(drop=True)
    control = pd.read_csv(
        ROOT / "runs/external_v9/oof.csv", dtype={"id": str, "prompt_group": str},
    ).set_index("id").loc[dev["id"]].reset_index()
    keys = ["id", "model", "fold"]
    if not control[keys].equals(dev[keys].astype(control[keys].dtypes)):
        raise ValueError("Current baseline OOF does not match the fixed development folds")
    external = pd.read_csv(ROOT / "data/external/audited_prvsiyan_v9.csv", dtype=str, keep_default_na=False)
    external = fixed_external_prompts(external).assign(source="external")
    if set(external["prompt_id"]) & set(dev["prompt_id"]):
        raise ValueError("External prompt IDs overlap development prompts")
    prediction = np.empty((len(dev), len(LABELS)))
    diagnostics = {}
    for fold in sorted(dev["fold"].unique()):
        test = dev["fold"].eq(fold)
        query = dev.loc[test]
        fit = pd.concat([dev.loc[~test].assign(source="official"), external], ignore_index=True)
        prediction[test], graph = fit_predict(fit, query)
        u, v = graph.nonzero()
        truth = query["prompt_id"].to_numpy()
        diagnostics[str(fold)] = {
            "nonempty_neighborhood": float((np.diff(graph.indptr) > 0).mean()),
            "same_prompt_edge_share": float((truth[u] == truth[v]).mean()) if len(u) else None,
        }
        fold_score = (np.asarray(LABELS)[prediction[test].argmax(axis=1)] == query["model"]).mean()
        print(f"Fold {fold}: accuracy {fold_score:.4f}, {diagnostics[str(fold)]}", flush=True)
    meta = control[["id", "prompt_id", "prompt_group", "model", "fold", "words"]]
    p = control[PROBS].to_numpy()
    results = {}
    for weight in (0.25, MAIN_WEIGHT, 0.75, 1.0):
        scored = make_frame(meta, (1 - weight) * p + weight * prediction)
        results[str(weight)] = {
            "overall": assess(scored)["balanced_accuracy"],
            "folds": {str(fold): assess(part)["balanced_accuracy"] for fold, part in scored.groupby("fold")},
            "net_gain": compare_predictions(control, scored, samples=1000),
        }
        if weight == MAIN_WEIGHT:
            save_predictions(args.out / "oof.csv", scored)
    summary = {
        "baseline": assess(control)["balanced_accuracy"],
        "primary_weight": MAIN_WEIGHT,
        "results": results,
        "diagnostics": diagnostics,
    }
    write_json(args.out / "metrics.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
