"""Build a CPU-only grouped evaluation notebook for Kaggle Name That LLM."""

import argparse
import base64
import bz2
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_external_notebook import code_cell
from build_stylometry_notebook import style_source
from ntl.data import LABELS


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "notebooks/ntl_clean_pool_validation.ipynb"

BODY = r'''
from time import perf_counter
from scipy import sparse
from scipy.special import softmax
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

BLOCK_FLAGS = (
    'flag_train_prompt_regen', 'flag_near_train_prompt',
    'flag_gemini37_routing_risk', 'flag_kb_proxy', 'flag_kb_proxy_after_ruling',
)
POOL_COLUMNS = [
    'id', 'text', 'model', 'source_dataset', 'source_license', 'prompt_group',
    'match_weight', 'gen_route', 'gen_served_model', *BLOCK_FLAGS,
]
POOL_VERSION = 20  # Pin version 20 in the Kaggle notebook input picker.
MAX_SOURCE_PER_LABEL = 500
MAX_PER_LABEL = 1400
MIX_WEIGHT = 0.75
EXTERNAL_LOSS_RATIO = 1.0
SOURCE_ALIASES = {
    'prvsiyans-extended-name-that-llm-dataset': 'prvsiyan',
    'prvsiyans-extended-name-that-llm-dataset-v9': 'prvsiyan',
    'prvsiyan': 'prvsiyan',
    'name-that-llm-openrouter-openai-generations': 'maniceet',
    'maniceet': 'maniceet',
    'ntl-gemini-37-38-flash-matched-pairs': 'vertexpairs',
    'c0nn1e': 'vertexpairs',
    'ntl-vertex-gemini-gen': 'davidpiln',
    'ntl-google-gen-v1': 'harshitkmr',
    'ntl-own-exact-route-generations': 'zeminglii',
    'ntl-exact-gens-v3': 'elliotthankinson',
    'ntl-claude-gen-v1': 'arxitekton-v1',
    'ntl-claude-gen-v2': 'arxitekton-v2',
    'ntl-claude-family-passages': 'kilupy-claude',
    'ntl-claude-fable-5-generations': 'tadeuhayashida',
}
ROUTES = {
    'claude-': r'anthropic',
    'gemini-': r'vertex|google',
    'gpt-': r'openai|^own$',
    'glm-': r'z[.-]?ai|openrouter',
    'kimi-': r'moonshot|openrouter',
}
SERVED_NAMES = {label: {label} for label in LABELS if label != 'qwen3.8-max'}
SERVED_NAMES['gpt-5.5'].add('gpt-5.5-2026-04-23')
for _label, _vendor in (
    ('glm-5.3', 'z-ai'), ('glm-5.3-flash', 'z-ai'), ('kimi-k3', 'moonshotai'),
    *[(name, 'google') for name in LABELS if name.startswith('gemini-')],
    *[(name, 'anthropic') for name in LABELS if name.startswith('claude-')],
):
    SERVED_NAMES[_label].add(f'{_vendor}/{_label}')


def input_file(filename, parent=None):
    mounts = Path('/kaggle/input')
    found = sorted(p for p in mounts.rglob(filename) if not parent or parent in p.parts)
    if len(found) != 1:
        raise ValueError(f'Expected exactly one mounted {filename}, got {found}')
    return found[0]


def key(text):
    return ' '.join(unicodedata.normalize('NFKC', str(text)).casefold().split())


def flag(series):
    values = series.astype('string').str.strip().str.lower()
    # Unknown nonblank formats are conservatively excluded. The pool uses booleans.
    return ~values.fillna('').isin(['', 'false', '0', '0.0', 'f', 'no'])


def source_names(series):
    slug = (series.fillna('').astype(str).str.strip().str.lower().str.rstrip('/')
            .str.replace(r'/versions/\d+$', '', regex=True).str.rsplit('/', n=1).str[-1])
    return slug.map(SOURCE_ALIASES).fillna('')


def clean_pool(pool, official):
    assert set(POOL_COLUMNS).issubset(pool.columns), sorted(set(POOL_COLUMNS) - set(pool.columns))
    prompt = pool['prompt_group'].fillna('').astype(str)
    flagged = pd.concat([flag(pool[column]) for column in BLOCK_FLAGS], axis=1).any(axis=1)
    contaminated_groups = set(prompt[flagged & prompt.ne('')])
    allowed = ~flagged & ~prompt.isin(contaminated_groups)
    source = source_names(pool['source_dataset'])
    license_text = pool['source_license'].fillna('').astype(str).str.lower()
    allowed &= source.ne('') & license_text.str.contains(r'cc.?by|creative commons attribution', regex=True)
    print('Pool rows by source_dataset:', pool['source_dataset'].value_counts().head(100).to_dict(), flush=True)
    subset = pool.loc[allowed].copy()
    subset['source'] = source[allowed]
    subset['model'] = subset['model'].astype(str).str.strip().str.lower()
    served = subset['gen_served_model'].fillna('').astype(str).str.strip().str.lower()
    route = subset['gen_route'].fillna('').astype(str).str.lower()
    print('Candidate routes:', subset['gen_route'].value_counts().head(80).to_dict(), flush=True)
    checked = np.zeros(len(subset), dtype=bool)
    for label, served_names in SERVED_NAMES.items():
        label_mask = subset['model'].eq(label) & served.isin(served_names)
        provider_pattern = next(pattern for prefix, pattern in ROUTES.items() if label.startswith(prefix))
        route_ok = route.str.contains(provider_pattern, regex=True)
        if label == 'gemini-3.7-flash':
            route_ok &= route.str.contains('vertex') | (subset['source'].isin(['prvsiyan', 'vertexpairs', 'davidpiln']) & route.eq('google'))
        # This source's direct OpenAI and explicitly pinned Z.AI batches are distinct
        # from unpinned cheaper OpenRouter traffic.
        maniceet_allowed = ((label.startswith('gpt-') & route.str.contains(r'openai|^own$', regex=True)) |
                            (label.startswith('glm-') & route.str.contains(r'z[.-]?ai|zaiglm', regex=True)))
        if label.startswith('glm-'):
            route_ok |= subset['source'].eq('maniceet') & route.str.contains('zaiglm')
            route_ok &= subset['source'].isin(['prvsiyan', 'maniceet']) | route.str.contains(r'z[.-]?ai', regex=True)
        if label.startswith('kimi-'):
            route_ok &= subset['source'].eq('prvsiyan') | route.str.contains('moonshot')
        route_ok &= subset['source'].ne('maniceet') | maniceet_allowed
        route_ok &= subset['source'].ne('vertexpairs') | (label in {'gemini-3.7-flash', 'gemini-3.8-flash'})
        route_ok &= ~subset['source'].isin(['davidpiln', 'harshitkmr']) | label.startswith('gemini-')
        route_ok &= ~subset['source'].isin(['arxitekton-v1', 'arxitekton-v2', 'kilupy-claude', 'tadeuhayashida']) | label.startswith('claude-')
        checked |= (label_mask & route_ok).to_numpy()
    subset = subset.iloc[checked].copy()
    subset['text'] = subset['text'].fillna('').astype(str)
    subset['text_key'] = subset['text'].map(key)
    overlap = subset['text_key'].isin(official['text'].map(key))
    bad_groups = set(subset.loc[overlap, 'prompt_group'].dropna()) - {''}
    subset = subset.loc[~overlap & ~subset['prompt_group'].isin(bad_groups) & subset['text_key'].ne('')].copy()
    agrees = subset.groupby('text_key', sort=False)['model'].transform('nunique') == 1
    subset = subset.loc[agrees].copy()
    subset['fit_weight'] = pd.to_numeric(subset['match_weight'], errors='coerce')
    subset = subset.loc[np.isfinite(subset['fit_weight']) & subset['fit_weight'].gt(0)].copy()
    subset['fit_weight'] = subset['fit_weight'].clip(0.10, 2.0)
    subset['n_words'] = subset['text_key'].str.count(' ') + 1
    subset = subset.query('40 <= n_words <= 1000').copy()
    subset['tie_break'] = subset['id'].astype(str).map(lambda value: hashlib.blake2b(value.encode(), digest_size=8).hexdigest())
    subset = subset.sort_values(['fit_weight', 'tie_break'], ascending=[False, True])
    subset = subset.drop_duplicates('text_key')
    subset['source_rank'] = subset.groupby(['model', 'source'], sort=False).cumcount()
    subset = subset.loc[subset['source_rank'].lt(MAX_SOURCE_PER_LABEL)]
    subset = subset.sort_values(['source_rank', 'fit_weight', 'tie_break'], ascending=[True, False, True])
    subset = subset.groupby('model', sort=False).head(MAX_PER_LABEL).reset_index(drop=True)
    if len(subset) < 500 or subset['model'].nunique() < 5:
        raise ValueError(f'Too few corroborated pool rows for a credible comparison: {len(subset)}; {subset.model.value_counts().to_dict()}')
    print('CLEAN POOL class/source:', subset.groupby(['model', 'source']).size().unstack(fill_value=0).to_string(), flush=True)
    return subset


def model_input(texts):
    texts = list(texts)
    def hashed(values, **kwargs):
        return HashingVectorizer(n_features=2**17, dtype=np.float32, alternate_sign=False,
                                 norm='l2', **kwargs).transform(values)
    char = hashed(texts, analyzer='char', ngram_range=(3, 5), lowercase=False)
    word = hashed(texts, analyzer='word', ngram_range=(1, 2))
    shape = hashed(shape_texts(texts), tokenizer=str.split, token_pattern=None,
                   lowercase=False, ngram_range=(2, 5))
    raw = sparse.hstack([char * np.float32(0.85), word * np.float32(0.52)], format='csr')
    style = extended_style_features(texts).astype(np.float32)
    return raw, shape, style


def fixed_weight(frame, official):
    y = frame['model'].to_numpy()
    result = np.zeros(len(frame), dtype=np.float64)
    per_class = int(official.sum()) / len(LABELS)
    for label in LABELS:
        own, pool = (y == label) & official, (y == label) & ~official
        extra_ratio = EXTERNAL_LOSS_RATIO if pool.any() else 0.0
        result[own] = per_class / ((1 + extra_ratio) * own.sum())
        if pool.any():
            sources = frame.loc[pool, 'source'].to_numpy()
            extra = frame.loc[pool, 'fit_weight'].to_numpy(dtype=np.float64, copy=True)
            for source in set(sources):
                choose = sources == source
                extra[choose] /= np.sqrt(extra[choose].sum())
            result[pool] = per_class * extra_ratio * extra / ((1 + extra_ratio) * extra.sum())
    # Standardize aggregate loss scale across different retained corpus sizes.
    assert np.isfinite(result).all() and (result > 0).all()
    return result


def predict_cpu(combined, features, fit_indices, valid_indices, train_cutoff, blend=(0.56, 0.44)):
    raw, syntax, style = features
    fit = combined.iloc[fit_indices].reset_index(drop=True)
    official = fit_indices < train_cutoff
    weight = fixed_weight(fit, official)
    scale = StandardScaler().fit(style[fit_indices[official]])
    fit_style, val_style = [sparse.csr_matrix(np.clip(scale.transform(style[index]), -5, 5))
                           for index in (fit_indices, valid_indices)]
    label = fit['model'].to_numpy()
    probabilities = np.zeros((len(valid_indices), len(LABELS)), dtype=np.float64)
    for portion, view in zip(blend, ('lexical', 'fingerprint')):
        def part(ix, dense):
            if view == 'lexical':
                cols = [raw[ix], syntax[ix] * np.float32(0.35), dense * np.float32(0.045)]
            else:
                cols = [syntax[ix], dense * np.float32(0.15)]
            return sparse.hstack(cols, format='csr', dtype=np.float32)
        model = LinearSVC(C=1.6 if view == 'lexical' else 1.1, dual=True, random_state=42,
                          tol=0.001, max_iter=2300)
        with threadpool_limits(2):
            model.fit(part(fit_indices, fit_style), label, sample_weight=weight)
        aligned = [list(model.classes_).index(label) for label in LABELS]
        margin = model.decision_function(part(valid_indices, val_style))[:, aligned]
        probabilities += portion * softmax(margin * 2.7, axis=1)
    return probabilities


def unpack(payload, expected_hash):
    raw = bz2.decompress(base64.b85decode(payload))
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError('Embedded validation data failed its integrity check')
    return pd.read_csv(io.BytesIO(raw), dtype={'id': str, 'prompt_id': str, 'prompt_group': str})


def validate_run():
    started = perf_counter()
    output = Path('/kaggle/working')
    train = pd.read_csv(input_file('train.csv', 'name-that-llm'), dtype=str, keep_default_na=False)
    splits = unpack(SPLIT_B85, SPLIT_SHA)
    ctrl = unpack(CONTROL_B85, CONTROL_SHA)
    dev = train.merge(splits, on=['id', 'prompt_id'], validate='one_to_one').reset_index(drop=True)
    assert len(dev) == len(splits) == len(ctrl) and set(dev['model']) == set(LABELS)
    assert dev.groupby('prompt_group')['fold'].nunique().max() == 1
    ctrl = ctrl.set_index('id').loc[dev['id']].reset_index()
    assert ctrl[['id', 'model', 'fold']].equals(dev[['id', 'model', 'fold']])
    raw_pool = pd.read_parquet(input_file('ntl_open_pool.parquet'), columns=POOL_COLUMNS)
    pool = clean_pool(raw_pool, train)
    del raw_pool
    mix = pd.concat([dev.assign(source='official', fit_weight=1.), pool], ignore_index=True)
    features = model_input(mix['text'])
    ext_indices = np.arange(len(dev), len(mix))
    pred = np.zeros((len(dev), len(LABELS)))
    nms = np.asarray(LABELS)
    for fold in sorted(dev['fold'].unique()):
        good = dev['fold'].ne(fold).to_numpy()
        fit_indices = np.r_[np.flatnonzero(good), ext_indices]
        valid = np.flatnonzero(~good)
        pred[valid] = predict_cpu(mix, features, fit_indices, valid, len(dev))
        print(f'FOLD {fold}: BA={balanced_accuracy_score(dev.loc[~good,"model"], nms[pred[valid].argmax(axis=1)]):.6f} t={perf_counter()-started:.1f}s', flush=True)
    score = lambda probs: float(balanced_accuracy_score(dev['model'], nms[probs.argmax(axis=1)]))
    columns = ['p_' + label for label in LABELS]
    baseline = ctrl[columns].to_numpy(dtype=np.float64)
    blend = (1 - MIX_WEIGHT) * baseline + MIX_WEIGHT * pred
    scores = {'control_ba': score(baseline), 'pool_ba': score(pred),
              'primary_blend_ba': score(blend), 'primary_pool_weight': MIX_WEIGHT,
              'exploratory_half_pool_ba': score((baseline + pred) * 0.5),
              'delta': score(blend) - score(baseline), 'pool_rows': len(pool),
              'pool_unique_prompt_groups': int(pool['prompt_group'].nunique()),
              'pool_rows_by_model': pool['model'].value_counts().to_dict(),
              'fold_deltas': {}, 'runtime_seconds': perf_counter()-started}
    for fold, part in dev.groupby('fold'):
        ix = part.index.to_numpy()
        truth = part['model']
        scores['fold_deltas'][str(fold)] = float(balanced_accuracy_score(truth, nms[blend[ix].argmax(axis=1)])
                                                - balanced_accuracy_score(truth, nms[baseline[ix].argmax(axis=1)]))
    np.savez_compressed(output / 'clean_pool_oof.npz', id=dev['id'].to_numpy(dtype=str),
                        labels=nms, probabilities=pred, blend=blend, control=baseline)
    (output / 'clean_pool_metrics.json').write_text(json.dumps(scores, indent=2), encoding='utf-8')
    print('CLEAN POOL RESULT:', json.dumps(scores, sort_keys=True), flush=True)
'''


def pack(name, frame):
    payload = frame.to_csv(index=False, float_format="%.8g", lineterminator="\n").encode("utf-8")
    data = base64.b85encode(bz2.compress(payload)).decode("ascii")
    parts = [data[i:i + 240] for i in range(0, len(data), 240)]
    return f'{name}_SHA = {hashlib.sha256(payload).hexdigest()!r}\n{name}_B85 = (\n' + '\n'.join(map(repr, parts)) + '\n)\n'


def build(output=OUTPUT):
    keys = ["id", "prompt_id", "prompt_group", "fold"]
    splits = pd.read_csv(ROOT / "data/splits.csv", dtype={"id": str}).query("split == 'dev'")[keys]
    ctrl = pd.read_csv(ROOT / "runs/external_v9/oof.csv", dtype={"id": str})
    cols = [f"p_{label}" for label in LABELS]
    ctrl = ctrl[["id", "model", "fold", *cols]]
    assert (len(splits), len(ctrl)) == (2159, 2159) and set(splits.id) == set(ctrl.id)
    intro = """# Clean Open Pool CPU challenger

Attach official Name That LLM and `crtproduction/name-that-llm-open-pool` **Version 20**. Use CPU with Internet off.

Four fixed prompt-grouped development folds. No holdout labels or competition test rows are used. Unlabeled official text is used solely to exclude exact external duplicates across the complete train file. The control is the saved audited v9 CPU prediction on the same fold and ID. Open Pool sources are filtered to licensed, separately identified direct or pinned API sources with matching reported model version. Published flags and exact answer overlaps are removed. A reported served model is provenance evidence, not proof of hidden test distribution identity. No optimizer uses output scores from the public leaderboard.

[Open Pool v20 · CC BY-SA 4.0](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool/versions/20)
"""
    code = [
        ("baseline-definitions", (ROOT / "ntl/baseline.py").read_text(encoding="utf-8")),
        ("style-definitions", style_source()),
        ("validation-definitions", "import base64\nimport bz2\nimport hashlib\nimport io\nimport json\nfrom pathlib import Path\n\nimport pandas as pd\n"
         + f"LABELS = {LABELS!r}\n" + BODY),
        ("validation-payload", pack("SPLIT", splits) + pack("CONTROL", ctrl)),
        ("validate", "validate_run()\n"),
    ]
    for name, source in code:
        compile(source, f"{output.name}:{name}", "exec")
    notebook = {
        "cells": [{"id": "intro", "cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)},
                  *[code_cell(name, source) for name, source in code]],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    encoded = (json.dumps(notebook, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    assert len(encoded) < 1_000_000
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_bytes(encoded)
    temporary.replace(output)
    return len(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(f"{args.output}: {build(args.output):,} bytes")
