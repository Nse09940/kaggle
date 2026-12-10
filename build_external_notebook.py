"""Reproduce the audited v9 CPU notebook for an offline Kaggle commit."""

import argparse
import base64
import bz2
import hashlib
import inspect
import json
from pathlib import Path
import textwrap

import pandas as pd

from experiments_external import (
    EXTERNAL_WEIGHT_RATIO,
    fixed_external_prompts,
    refit_with_external,
    training_weights,
)
from ntl.data import LABELS, digest
from ntl.external import AUDIT, SOURCE, V9_HASHES


ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "runs/external_v9/metrics.json"
CONTROL = ROOT / "runs/char_word_style-5ff8b9c29111ca/metrics.json"
EXTERNAL = ROOT / "data/external/audited_prvsiyan_v9.csv"
OUTPUT = ROOT / "notebooks/ntl_weighted_v9.ipynb"


def code_cell(name, source):
    return {
        "id": name, "cell_type": "code", "metadata": {},
        "source": source.splitlines(keepends=True),
        "execution_count": None, "outputs": [],
    }


def build_notebook(output):
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    configuration = json.loads(CONTROL.read_text(encoding="utf-8"))["config"]
    if digest(EXTERNAL) != metrics["external_sha256"]:
        raise ValueError("The audited external CSV changed since grouped validation")
    if metrics["external_weight_ratio"] != EXTERNAL_WEIGHT_RATIO:
        raise ValueError("The external training weight differs from grouped validation")
    checked = pd.read_csv(EXTERNAL, dtype=str, keep_default_na=False)
    selected = fixed_external_prompts(checked)[["text", "model"]]
    if len(selected) != metrics["external_rows"]:
        raise ValueError("The external row count differs from grouped validation")
    blob = selected.to_csv(index=False, lineterminator="\n").encode("utf-8")
    payload_hash = hashlib.sha256(blob).hexdigest()
    compressed = base64.b85encode(bz2.compress(blob, compresslevel=9)).decode("ascii")
    payload_parts = textwrap.wrap(compressed, 256)
    payload = "CORPUS_B85 = (\n" + "".join(f'    "{part}"\n' for part in payload_parts) + ")\n"

    intro = (
        "# Name That LLM · audited external-data CPU model\n\n"
        "Train and submit this notebook offline using the competition input.\n\n"
        "External training text comes from prvsiyan's Extended Name That LLM Dataset v9, "
        "licensed CC BY 4.0. This notebook redistributes a selected subset of the audited "
        f"independent new rows as bzip2-compressed CSV. [Dataset source]({SOURCE}) "
        f"· [Independent provenance audit]({AUDIT}).\n\n"
        f"Original passages.csv SHA-256 {V9_HASHES['passages.csv']}. "
        f"Decoded subset SHA-256 {payload_hash}.\n\n"
        "The source design used official training length statistics. The grouped local "
        "validation results are exploratory. Token and style features are fitted on the "
        "official training portion and held fixed during the weighted refit.\n"
    )
    settings = f"""import base64
import bz2
import hashlib
import io
from time import perf_counter

from scipy.sparse import vstack

LABELS = {LABELS!r}
CONFIG = {configuration!r}
EXTERNAL_WEIGHT_RATIO = {EXTERNAL_WEIGHT_RATIO!r}
EXPECTED_EXTERNAL_ROWS = {len(selected)}
CORPUS_SHA256 = {payload_hash!r}
"""
    run = """def decode_corpus():
    raw = bz2.decompress(base64.b85decode(CORPUS_B85))
    if hashlib.sha256(raw).hexdigest() != CORPUS_SHA256:
        raise ValueError("Embedded external corpus did not match its approved digest")
    frame = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    if len(frame) != EXPECTED_EXTERNAL_ROWS or not frame["model"].isin(LABELS).all():
        raise ValueError("Embedded external corpus has an invalid shape or labels")
    return frame


def train_candidate(train, external):
    if set(train["model"]) != set(LABELS):
        raise ValueError("Training labels differ from the 18 competition labels")
    model = fit_baseline(train["text"], train["model"], CONFIG)
    return refit_with_external(model, train, external, CONFIG)


def run_submission(input_path, output_path):
    started = perf_counter()
    train = pd.read_csv(input_path / "train.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(input_path / "test.csv", dtype=str, keep_default_na=False)
    model = train_candidate(train, decode_corpus())
    write_submission(test, model, LABELS, output_path)
    print(f"Verified {len(test):,} predictions in {perf_counter() - started:.1f} seconds.")
"""
    notebook = {
        "cells": [
            {"id": "intro", "cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)},
            code_cell("baseline", (ROOT / "ntl/baseline.py").read_text(encoding="utf-8")),
            code_cell("submission", (ROOT / "ntl/submission.py").read_text(encoding="utf-8")),
            code_cell("settings", settings),
            code_cell("weighted-refit", inspect.getsource(training_weights) + "\n\n" + inspect.getsource(refit_with_external)),
            code_cell("corpus", payload),
            code_cell("runner", run),
            code_cell(
                "write-submission",
                'run_submission(Path("/kaggle/input/competitions/name-that-llm"), Path("/kaggle/working/submission.parquet"))\n',
            ),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    encoded = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    if len(encoded) >= 1_000_000:
        raise ValueError("Notebook reaches Kaggle's 1 MB limit for kernel source")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_bytes(encoded)
    temporary.replace(output)
    return len(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(f"{args.output}: {build_notebook(args.output):,} bytes")
