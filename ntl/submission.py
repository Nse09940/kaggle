from pathlib import Path

import numpy as np
import pandas as pd


def aligned_scores(model, texts, labels):
    columns = {label: index for index, label in enumerate(model.classes_)}
    if set(columns) != set(labels):
        raise ValueError("Model classes do not match label manifest")
    scores = np.asarray(model.predict_proba(texts))[:, [columns[label] for label in labels]]
    if scores.shape != (len(texts), len(labels)) or not np.isfinite(scores).all():
        raise ValueError("Model returned invalid probabilities")
    return scores


def make_submission(test, model, labels):
    scores = aligned_scores(model, test["text"], labels)
    return pd.DataFrame({"id": test["id"].tolist(), "model": np.asarray(labels)[scores.argmax(axis=1)]})


def verify_submission(test, submission, labels):
    if list(submission.columns) != ["id", "model"]:
        raise ValueError("Expected id and model in submission")
    if test.empty or test["id"].isna().any() or test["id"].duplicated().any():
        raise ValueError("Test must contain unique non-null ids")
    if len(test) != len(submission) or submission.isna().any().any():
        raise ValueError("Invalid submission length or null values")
    if submission["id"].duplicated().any() or set(test["id"]) != set(submission["id"]):
        raise ValueError("Submission ids do not match test ids")
    if not submission["model"].isin(labels).all():
        raise ValueError("Submission contains an invalid model label")


def write_submission(test, model, labels, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    submission = make_submission(test, model, labels)
    verify_submission(test, submission, labels)
    temporary = output.with_suffix(output.suffix + ".tmp")
    submission.to_parquet(temporary, index=False)
    verify_submission(test, pd.read_parquet(temporary), labels)
    temporary.replace(output)
