import json
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import joblib
import pandas as pd
import pytest

from ntl.baseline import fit_baseline
from ntl.data import LABELS, prepare, read_split, split_by_prompt
from ntl.evaluate import assess, compare_predictions, run_cv, run_holdout
from ntl.notebook import build_notebook
from ntl.submission import make_submission, verify_submission, write_submission


@pytest.fixture
def work_path():
    path = Path.cwd() / f".ntl-test-{uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        rmtree(path)


@pytest.fixture
def train():
    return pd.DataFrame([
        {
            "id": f"{prompt:02}-{index:02}",
            "prompt_id": f"{prompt:02}",
            "text": f"Prompt topic {prompt + 50}. Style {label} repeats: {label} — «ending»!",
            "model": label,
        }
        for prompt in range(10)
        for index, label in enumerate(LABELS)
    ])


def test_splits_keep_identical_text_together(train):
    train.loc[train.index[len(LABELS)], "text"] = train.at[0, "text"]
    split = split_by_prompt(train)
    assert split.groupby("prompt_id")["fold"].nunique().max() == 1
    assert split.set_index("id").at["00-00", "fold"] == split.set_index("id").at["01-00", "fold"]
    by_id = split.set_index("id")["fold"].sort_index()
    reshuffled = split_by_prompt(train.sample(frac=1, random_state=23)).set_index("id")["fold"].sort_index()
    pd.testing.assert_series_equal(by_id, reshuffled)


def test_length_band_counts_predictions_for_classes_absent_from_band():
    predictions = pd.DataFrame({
        "model": [LABELS[0], LABELS[0], LABELS[1]],
        "prediction": [LABELS[0], LABELS[1], LABELS[1]],
        "words": [45, 50, 100],
    })
    by_length = list(assess(predictions)["length_bands"].values())
    assert by_length[0]["classes"] == 1
    assert by_length[0]["balanced_accuracy_present_classes"] == 0.5


def test_cpu_cv_and_submission_on_synthetic_data(train, work_path):
    tmp_path = work_path
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    train.to_csv(raw / "train.csv", index=False)
    text = train["text"].iloc[:4].to_numpy()
    test = pd.DataFrame({"id": ["0001", "0002", "0003", "0004"], "text": text})
    test.to_csv(raw / "test.csv", index=False)
    artifacts = tmp_path / "artifacts"
    prepare(raw, artifacts, csv_splits=True)
    dev = read_split(raw, train).query("split == 'dev'")
    config = {"variant": "char_word_style", "seed": 42, "threads": 1}
    report = run_cv(raw, config, tmp_path / "runs")
    assert run_cv(raw, config, tmp_path / "runs") == report
    result = json.loads(report.read_text(encoding="utf-8"))
    oof = pd.read_csv(report.parent / "oof.csv")
    assert oof["id"].is_unique and set(oof["id"]) == set(dev["id"])
    assert len(result["fold_scores"]) == 4 and len(result["recall"]) == 18
    assert compare_predictions(oof, oof, samples=20)["prompt_bootstrap_95"] == [0.0, 0.0]
    holdout = run_holdout(raw, config, tmp_path / "runs")
    holdout_predictions = pd.read_csv(holdout.parent / "holdout.csv")
    assert set(holdout_predictions["id"]) == set(train["id"]) - set(oof["id"])
    fitted = fit_baseline(dev["text"], dev["model"], config)
    joblib.dump(fitted, tmp_path / "model.joblib")
    fitted = joblib.load(tmp_path / "model.joblib")
    expected = make_submission(test, fitted, LABELS)
    verify_submission(test, expected, LABELS)
    permuted = make_submission(test.iloc[::-1], fitted, LABELS)
    pd.testing.assert_frame_equal(expected, permuted.iloc[::-1].reset_index(drop=True))
    assert make_submission(test.iloc[:1], fitted, LABELS).equals(expected.iloc[:1])
    with pytest.raises(ValueError, match="invalid model"):
        verify_submission(test, expected.assign(model="unknown"), LABELS)


def test_parquet_round_trip_when_engine_installed(train, work_path):
    pytest.importorskip("pyarrow")
    tmp_path = work_path
    model = fit_baseline(train["text"], train["model"], {"variant": "char"})
    test = pd.DataFrame({"id": ["001"], "text": train["text"].iloc[:1]})
    write_submission(test, model, LABELS, tmp_path / "submission.parquet")
    verify_submission(test, pd.read_parquet(tmp_path / "submission.parquet"), LABELS)


def test_notebook_compiles(work_path):
    notebook = build_notebook(work_path / "cpu.ipynb", {"variant": "char"})
    payload = json.loads(notebook.read_text(encoding="utf-8"))
    namespace = {}
    for cell in payload["cells"]:
        if cell["cell_type"] == "code":
            program = compile("".join(cell["source"]), notebook.name, "exec")
            if cell["id"] != "run-pipeline":
                exec(program, namespace)
    assert namespace["config"] == {"variant": "char"}
    assert namespace["labels"] == list(LABELS)
