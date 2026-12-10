"""One-fold stress test of the frozen prompt-residual predictor's test batching."""

import json
from time import perf_counter
from types import FunctionType

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax

import experiments_prompt_residual as frozen
from ntl.data import LABELS, read_split, read_train
from ntl.evaluate import PROBS, assess, compare_predictions


def capture_frozen_fit(fit, query):
    # Wrap only this invocation's dependency bindings. No mutation of the model module.
    matrices, features, models = [], [], []

    def capture_infer(topics, *args, **kwargs):
        matrices.append(topics)
        return frozen.infer_neighbors(topics, *args, **kwargs)

    def capture_assemble(views, style, affinity):
        features.append((views, style))
        return frozen.assemble(views, style, affinity)

    def capture_classifier(*args, **kwargs):
        model = frozen.SGDClassifier(*args, **kwargs)
        models.append(model)
        return model

    environment = dict(frozen.fit_predict.__globals__, infer_neighbors=capture_infer,
                       assemble=capture_assemble, SGDClassifier=capture_classifier)
    fit_predict = FunctionType(frozen.fit_predict.__code__, environment)
    full_scores, full_graph = fit_predict(fit, query[["text"]])
    if len(models) != 1 or len(matrices) != 2 or len(features) != 2:
        raise RuntimeError("The frozen model's fit/predict sequence has changed")
    return full_scores, full_graph, models[0], matrices[-1], features[-1]


def batch_ids(prompt_ids, width, seed):
    """Use prompt IDs only to control how many related rows are co-visible."""
    groups = pd.Series(prompt_ids).groupby(prompt_ids, sort=True).indices
    n_batches = max((len(idx) + width - 1) // width for idx in groups.values())
    rng = np.random.default_rng(seed)
    batch = np.full(len(prompt_ids), -1, dtype=int)
    for positions in groups.values():
        batch[rng.permutation(positions)] = np.repeat(rng.permutation(n_batches), width)[:len(positions)]
    if (batch < 0).any() or pd.Series(batch).groupby([prompt_ids, batch]).size().max() > width:
        raise ValueError("Invalid simulated batching")
    return batch


def shard_graph(topics, batch):
    rows, cols, weights = [], [], []
    for key in np.unique(batch):
        idx = np.flatnonzero(batch == key)
        block = frozen.infer_neighbors(topics[idx]).tocoo()
        rows.append(idx[block.row])
        cols.append(idx[block.col])
        weights.append(block.data)
    return sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(batch), len(batch)), dtype=np.float32)


def summarize(control, probs, graph, prompt_ids):
    # The frozen OOF loop stores each fold's residual scores in a float64 buffer.
    mixed = (1 - frozen.MAIN_WEIGHT) * control[PROBS].to_numpy() + frozen.MAIN_WEIGHT * probs.astype(np.float64)
    scored = frozen.make_frame(control[["id", "prompt_id", "prompt_group", "model", "fold", "words"]], mixed)
    row, col = graph.nonzero()
    return scored, {
        "balanced_accuracy": assess(scored)["balanced_accuracy"],
        "gain": compare_predictions(control, scored),
        "mean_neighbors": float(graph.nnz / len(prompt_ids)),
        "nonempty_neighborhood": float((np.diff(graph.indptr) > 0).mean()),
        "same_prompt_edge_share": float((prompt_ids[row] == prompt_ids[col]).mean()) if len(row) else None,
    }


def main():
    start = perf_counter()
    root = frozen.ROOT
    raw = root / "data/raw"
    dev = read_split(raw, read_train(raw)).query("split == 'dev'").reset_index(drop=True)
    test = dev["fold"].eq(0)
    query = dev.loc[test].reset_index(drop=True)
    external = pd.read_csv(root / "data/external/audited_prvsiyan_v9.csv", dtype=str, keep_default_na=False)
    external = frozen.fixed_external_prompts(external).assign(source="external")
    if set(external["prompt_id"]) & set(dev["prompt_id"]):
        raise ValueError("Unexpected overlap between external and development prompt IDs")
    fit = pd.concat([dev.loc[~test].assign(source="official"), external], ignore_index=True)
    id_types = {"id": str, "prompt_id": str, "prompt_group": str}
    control = pd.read_csv(root / "runs/external_v9/oof.csv", dtype=id_types)
    control = control.set_index("id").loc[query["id"]].reset_index()
    keys = ["id", "model", "fold"]
    if not control[keys].equals(query[keys].astype(control[keys].dtypes)):
        raise ValueError("Baseline rows do not match the fixed development fold")
    print(f"Fitting fold 0 once: {len(fit)} train rows, {len(query)} scored rows", flush=True)
    full, full_graph, model, topics, (views, style) = capture_frozen_fit(fit, query)
    prompts = query["prompt_id"].to_numpy()
    scored, full_summary = summarize(control, full, full_graph, prompts)
    reference = pd.read_csv(root / "runs/prompt_residual/oof.csv", dtype=id_types)
    reference = reference.set_index("id").loc[query["id"]].reset_index()
    max_difference = float(np.abs(scored[PROBS].to_numpy() - reference[PROBS].to_numpy()).max())
    matching_labels = int(scored["prediction"].eq(reference["prediction"]).sum())

    order = [list(model.classes_).index(label) for label in LABELS]
    scenarios = {"full": full_summary}
    sparse_graph = shard_graph(topics, batch_ids(prompts, width=3, seed=42))
    empty_graph = sparse.csr_matrix(full_graph.shape, dtype=np.float32)
    for name, graph in (("max_three_same_prompt", sparse_graph), ("isolated", empty_graph)):
        test_matrix = frozen.assemble(views, style, graph)
        probabilities = softmax(model.decision_function(test_matrix)[:, order] / 1.5, axis=1)
        _, scenarios[name] = summarize(control, probabilities, graph, prompts)
    print(json.dumps({
        "fold": 0, "rows": len(query), "prompts": int(query["prompt_id"].nunique()),
        "control_balanced_accuracy": assess(control)["balanced_accuracy"],
        "ensemble_residual_weight": frozen.MAIN_WEIGHT,
        "full_label_matches_with_saved_oof": matching_labels,
        "max_probability_difference_with_saved_oof": max_difference,
        "scenarios": scenarios, "seconds": round(perf_counter() - start, 1),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
