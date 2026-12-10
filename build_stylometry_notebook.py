"""Export the best fixed four-fold stylometry blend as an offline Kaggle notebook."""

import argparse
import ast
from pathlib import Path

from ntl.data import LABELS, write_json


ROOT = Path(__file__).parent
STYLE_DEFINITIONS = {
    "_TOKEN", "_WORD", "_SENTENCE", "_CLAUSE", "_NUMBER", "_FUNCTIONS",
    "_PHRASES", "_MARK_GROUPS", "_KEPT_WORDS", "_distribution",
    "extended_style_features", "shape_texts", "_make_extra", "_make_rbf", "_make_shape",
}

ENSEMBLE = """class StylometryEnsemble:
    def __init__(self, labels):
        self.classes_ = np.asarray(labels)

    def fit(self, texts, labels):
        texts = list(texts)
        config = {"variant": "char_word_style", "threads": 2, "seed": 42}
        self.baseline = fit_baseline(texts, labels, config)
        style = extended_style_features(texts)
        shape = shape_texts(texts)
        with threadpool_limits(1):
            self.extra = _make_extra(42).fit(style, labels)
            self.rbf = _make_rbf(42).fit(style, labels)
            self.shape = _make_shape(42).fit(shape, labels)
        return self

    def predict_proba(self, texts):
        texts = list(texts)
        style = extended_style_features(texts)
        shape = shape_texts(texts)
        return (
            0.70 * aligned_scores(self.baseline, texts, self.classes_)
            + 0.15 * aligned_scores(self.extra, style, self.classes_)
            + 0.10 * aligned_scores(self.rbf, style, self.classes_)
            + 0.05 * aligned_scores(self.shape, shape, self.classes_)
        )
"""

RUN = """from time import perf_counter

INPUT = Path("/kaggle/input/competitions/name-that-llm")
OUTPUT = Path("/kaggle/working/submission.parquet")

started = perf_counter()
train = pd.read_csv(INPUT / "train.csv", dtype=str, keep_default_na=False)
test = pd.read_csv(INPUT / "test.csv", dtype=str, keep_default_na=False)
if set(train["model"]) != set(LABELS):
    raise ValueError("Training labels differ from the 18 competition labels.")

model = StylometryEnsemble(LABELS).fit(train["text"], train["model"])
print(f"Training completed in {perf_counter() - started:.1f} seconds.", flush=True)
write_submission(test, model, LABELS, OUTPUT)
print(f"Verified {len(test):,} predictions in {perf_counter() - started:.1f} seconds.")
"""


def style_source():
    source = (ROOT / "experiments_cpu.py").read_text(encoding="utf-8")
    definitions = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        if name in STYLE_DEFINITIONS:
            definitions[name] = ast.get_source_segment(source, node)
    if set(definitions) != STYLE_DEFINITIONS:
        raise ValueError(f"Missing style definitions: {sorted(STYLE_DEFINITIONS - definitions.keys())}")
    imports = (
        "import unicodedata\n"
        "from sklearn.ensemble import ExtraTreesClassifier\n"
        "from sklearn.pipeline import make_pipeline\n"
        "from sklearn.preprocessing import QuantileTransformer\n"
        "from sklearn.svm import SVC\n"
    )
    return imports + "\n\n" + "\n\n".join(definitions.values()) + "\n"


def export_notebook(output):
    cells = [{
        "cell_type": "markdown",
        "id": "intro",
        "metadata": {},
        "source": [
            "# Name That LLM · Stylometry ensemble\n",
            "\n",
            "The blend combines the original TF-IDF model with ExtraTrees, a stylistic SVM, "
            "and topic-masked syntax n-grams based on four prompt-grouped validation folds.\n",
            "\n",
            "Run with the official competition input on CPU, with Internet disabled.\n",
        ],
    }]
    sources = {
        "baseline-model": (ROOT / "ntl" / "baseline.py").read_text(encoding="utf-8"),
        "submission-helpers": (ROOT / "ntl" / "submission.py").read_text(encoding="utf-8"),
        "style-models": style_source(),
        "ensemble": f"LABELS = {LABELS!r}\n\n{ENSEMBLE}",
        "train-submit": RUN,
    }
    for name, source in sources.items():
        compile(source, f"{output.name}:{name}", "exec")
        cells.append({
            "cell_type": "code",
            "id": name,
            "metadata": {},
            "source": source.splitlines(keepends=True),
            "execution_count": None,
            "outputs": [],
        })
    write_json(output, {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "notebooks" / "ntl_stylometry_ensemble.ipynb")
    args = parser.parse_args()
    export_notebook(args.output)
    print(args.output)
