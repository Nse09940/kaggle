"""Package the frozen prompt-relative candidate as an offline Kaggle notebook."""

import base64
import bz2
import hashlib
import inspect
import json
from pathlib import Path
import re
import textwrap

import pandas as pd

from build_external_notebook import EXTERNAL, METRICS, build_notebook, code_cell
from build_stylometry_notebook import style_source
from experiments_external import fixed_external_prompts
import experiments_prompt_residual as residual
from ntl.data import digest


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "notebooks/ntl_prompt_residual.ipynb"


def build(output=OUTPUT):
    verified = json.loads(METRICS.read_text(encoding="utf-8"))
    if digest(EXTERNAL) != verified["external_sha256"]:
        raise ValueError("External input differs from the verified corpus")
    selected = fixed_external_prompts(pd.read_csv(EXTERNAL, dtype=str, keep_default_na=False))
    if len(selected) != verified["external_rows"] or selected["prompt_id"].eq("").any():
        raise ValueError("Selected external corpus does not match the validation input")
    blob = selected[["text", "model", "prompt_id"]].to_csv(index=False, lineterminator="\n").encode("utf-8")
    payload_hash = hashlib.sha256(blob).hexdigest()
    parts = textwrap.wrap(base64.b85encode(bz2.compress(blob, compresslevel=9)).decode("ascii"), 512)
    payload = "CORPUS_B85 = (\n" + "".join(f'"{s}"\n' for s in parts) + ")\n"
    output.parent.mkdir(exist_ok=True, parents=True)
    intermediate = output.with_name("_residual_template.ipynb")
    try:
        build_notebook(intermediate)
        notebook = json.loads(intermediate.read_text(encoding="utf-8"))
    finally:
        intermediate.unlink(missing_ok=True)
    cells = {c["id"]: c for c in notebook["cells"]}
    intro = "".join(cells["intro"]["source"])
    intro = intro.replace("audited external-data CPU model", "prompt-relative CPU ensemble")
    intro = re.sub(r"Decoded subset SHA-256 [a-f0-9]{64}", f"Decoded subset SHA-256 {payload_hash}", intro)
    intro += ("\nThe added branch estimates same-topic neighbors from unlabeled texts. "
              "It uses no competition test labels, quotas or prompt IDs.\n")
    cells["intro"]["source"] = intro.splitlines(keepends=True)
    residual_code = """from scipy import sparse
from scipy.special import softmax
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
""" + "\n".join(inspect.getsource(getattr(residual, name)) for name in (
        "topic_vectorizer", "infer_neighbors", "matched_neighbors", "feature_views",
        "top_features", "assemble", "fit_predict",
    ))
    runner = "".join(cells["runner"]["source"]).split("def run_submission(")[0] + f"""
CORPUS_SHA256 = {payload_hash!r}
MAIN_WEIGHT = {residual.MAIN_WEIGHT!r}


def run_submission(input_path, output_path):
    started = perf_counter()
    train = pd.read_csv(input_path / 'train.csv', dtype=str, keep_default_na=False)
    test = pd.read_csv(input_path / 'test.csv', dtype=str, keep_default_na=False)
    external = decode_corpus()
    if set(train['prompt_id']) & set(external['prompt_id']):
        raise ValueError('External and official prompt IDs overlap')
    control = aligned_scores(train_candidate(train, external), test['text'], LABELS)
    both = pd.concat([train.assign(source='official'), external.assign(source='external')], ignore_index=True)
    prompt_residual, graph = fit_predict(both, test)
    scores = (1 - MAIN_WEIGHT) * control + MAIN_WEIGHT * prompt_residual
    if scores.shape != (len(test), len(LABELS)) or not np.isfinite(scores).all():
        raise ValueError('Invalid ensemble score matrix')
    submission = pd.DataFrame({{'id': test['id'], 'model': np.asarray(LABELS)[scores.argmax(axis=1)]}})
    verify_submission(test, submission, LABELS)
    submission.to_parquet(output_path, index=False)
    verify_submission(test, pd.read_parquet(output_path), LABELS)
    print(f'Verified {{len(test):,}} rows, {{graph.nnz:,}} links in {{perf_counter() - started:.1f}}s.')
"""
    notebook["cells"] = [cells[name] for name in ("intro", "baseline", "submission", "settings", "weighted-refit")] + [
        code_cell("style", style_source()), code_cell("prompt-residual", residual_code),
        code_cell("corpus", payload), code_cell("runner", runner), cells["write-submission"],
    ]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    encoded = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) >= 1_000_000:
        raise ValueError(f"Kaggle's notebook size limit exceeded: {len(encoded):,} bytes")
    output.write_bytes(encoded)
    return len(encoded)


if __name__ == "__main__":
    print(f"{OUTPUT.name}: {build():,} bytes")
