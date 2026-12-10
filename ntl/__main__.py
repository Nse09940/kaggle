import argparse
import json
from pathlib import Path

import joblib
import numpy
import pandas
import sklearn

from .baseline import fit_baseline
from .data import LABELS, digest, load_csv, prepare, read_train, write_json
from .evaluate import compare_predictions, run_cv, run_holdout
from .notebook import build_notebook
from .submission import verify_submission, write_submission


DEFAULT_CONFIG = {"variant": "char_word_style", "seed": 42}


def load_config(path):
    if path is None:
        return DEFAULT_CONFIG.copy()
    text = path.read_text(encoding="utf-8")
    try:
        config = json.loads(text)
    except json.JSONDecodeError:
        from yaml import safe_load
        config = safe_load(text)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    return DEFAULT_CONFIG | config


def main():
    parser = argparse.ArgumentParser(description="Name That LLM · competition workflow")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_args = commands.add_parser("prepare")
    prepare_args.add_argument("--archive", type=Path)
    prepare_args.add_argument("--csv-splits", action="store_true", help="Use CSV fold manifest without local PyArrow.")
    for mode in ("cv", "holdout", "fit", "notebook"):
        command = commands.add_parser(mode)
        command.add_argument("--config", type=Path)
        if mode == "notebook":
            command.add_argument("--output", type=Path, default=Path("notebooks/name_that_llm_cpu.ipynb"))
    predict = commands.add_parser("predict")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, default=Path("submission.parquet"))
    verify = commands.add_parser("verify")
    verify.add_argument("--input", type=Path, required=True)
    verify.add_argument("--submission", type=Path, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("control", type=Path)
    compare.add_argument("candidate", type=Path)
    args = parser.parse_args()
    model_path = args.artifacts / "baseline.joblib"

    match args.command:
        case "prepare":
            print(prepare(args.raw, args.artifacts, args.archive, args.csv_splits))
        case "cv":
            print(run_cv(args.raw, load_config(args.config), args.runs))
        case "holdout":
            print(run_holdout(args.raw, load_config(args.config), args.runs))
        case "fit":
            config = load_config(args.config)
            train = read_train(args.raw)
            model = fit_baseline(train["text"], train["model"], config)
            args.artifacts.mkdir(parents=True, exist_ok=True)
            temporary = model_path.with_suffix(".tmp")
            joblib.dump(model, temporary)
            temporary.replace(model_path)
            write_json(args.artifacts / "baseline.json", {
                "labels": list(LABELS),
                "config": config,
                "train_sha256": digest(args.raw / "train.csv"),
                "versions": {"numpy": numpy.__version__, "pandas": pandas.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__},
            })
            print(model_path)
        case "predict":
            test = load_csv(args.input, ("id", "text"))
            write_submission(test, joblib.load(model_path), LABELS, args.output)
            print(args.output)
        case "verify":
            test = load_csv(args.input, ("id", "text"))
            verify_submission(test, pandas.read_parquet(args.submission), LABELS)
            print(f"Verified {len(test)} predictions")
        case "compare":
            dtypes = {"id": str, "prompt_group": str}
            control = pandas.read_csv(args.control, dtype=dtypes)
            candidate = pandas.read_csv(args.candidate, dtype=dtypes)
            print(json.dumps(compare_predictions(control, candidate), indent=2))
        case "notebook":
            print(build_notebook(args.output, load_config(args.config)))


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
