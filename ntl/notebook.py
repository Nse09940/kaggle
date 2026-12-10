"""Build a self-contained, offline Kaggle notebook for the CPU baseline."""

import json
from pathlib import Path

from .data import LABELS


MODULES = ("baseline", "submission")


def build_notebook(output: Path, config: dict) -> Path:
    """Embed the current baseline and submission modules in an IPython notebook."""
    package_dir = Path(__file__).parent
    sources = {
        name: (package_dir / f"{name}.py").read_text(encoding="utf-8")
        for name in MODULES
    }

    settings = f"""import json
from pathlib import Path
from time import perf_counter

import pandas as pd

config = json.loads({json.dumps(config, allow_nan=False)!r})
labels = json.loads({json.dumps(list(LABELS))!r})
"""

    run = """INPUT = Path("/kaggle/input/competitions/name-that-llm")
OUTPUT = Path("/kaggle/working/submission.parquet")

started = perf_counter()
train = pd.read_csv(INPUT / "train.csv", dtype=str, keep_default_na=False)
test = pd.read_csv(INPUT / "test.csv", dtype=str, keep_default_na=False)
if set(train["model"]) != set(labels):
    raise ValueError("Training labels differ from the 18 competition labels.")

model = fit_baseline(train["text"], train["model"], config)
write_submission(test, model, labels, OUTPUT)
print(f"Verified {len(test):,} predictions in {perf_counter() - started:.1f} seconds.")
"""

    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "id": "intro",
                "metadata": {},
                "source": [
                    "# Name That LLM · CPU baseline\n",
                    "\n",
                    "This notebook uses the official competition input and trains offline. "
                    "Run it with Internet disabled, then submit its submission.parquet output.\n",
                ],
            },
            *(
                {
                    "cell_type": "code",
                    "id": cell_id,
                    "metadata": {},
                    "source": code.splitlines(keepends=True),
                    "execution_count": None,
                    "outputs": [],
                }
                for cell_id, code in (
                    ("baseline", sources["baseline"]),
                    ("submission", sources["submission"]),
                    ("settings", settings),
                    ("run-pipeline", run),
                )
            ),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return output
