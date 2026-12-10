"""Grouped OOF experiments for nonlinear classifiers on stylometry."""

import argparse
from collections import Counter
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from ntl.baseline import _FUNCTION_WORDS, _style_features
from ntl.data import LABELS, read_split, read_train, write_json
from ntl.evaluate import PROBS, assess, compare_predictions, save_predictions


_TOKEN = re.compile(r"[^\W_]+(?:[’'-][^\W_]+)*|[^\w\s]+", re.UNICODE)
_WORD = re.compile(r"[^\W_]+(?:[’'-][^\W_]+)*", re.UNICODE)
_SENTENCE = re.compile(r'''(?<=[.!?])["”'’)]*\s+''')
_CLAUSE = re.compile(r"[,;:]|--|[–—]")
_NUMBER = re.compile(r"(?<!\w)\d+(?:[,.]\d+)*")
_FUNCTIONS = tuple(
    ("above across again all also always another anyhow anyone any anything around "
     "away behind below between both certainly clear clearly despite down each either "
     "enough especially every exactly first furthermore generally hence here indeed "
     "just later less like likewise little many meanwhile more moreover most much "
     "neither never next nonetheless nor now once only otherwise out over own perhaps "
     "quite really still such then thereby therefore though through throughout together "
     "too toward under until up upon usually very well whatever whereas within without "
     "worth after before beyond sense since whose why how what where yet").split()
)
_PHRASES = tuple(
    ("for example|in other words|in contrast|in practice|in fact|the key|the point|"
     "the difference|the idea|rather than|not just|more than|as well|as if|as though|"
     "at the same|at first|of course|in which|this means|which means|you can|you could|"
     "we can|which is|instead of|such as|so that|on the other|at the end|one way|does not|"
     "can be|would be|might be|is that|that's|it's|doesn't|don't|isn't|aren't|you're|"
     "we're|there's|can't|won't|couldn't|wouldn't|the same").split("|")
)
_MARK_GROUPS = (
    "—", "–", "-", "\u2212", "“", "”", "'", "‘", "’", '"', "…", "...",
    "— ", " —", " — ", " – ", " - ", " -- ", "– ", " –", " (", "),", '), ',
    ", and ", ", or ", ", but ", ", yet ", ", which ", "; ", ": ", ".  ", "()",
    "\n\n", "**", chr(96), chr(96) * 3, "\\(", "$", "\\[", "\\frac", "—and ", "—but ",
)
_KEPT_WORDS = frozenset(_FUNCTIONS + _FUNCTION_WORDS)


def _distribution(values):
    a = np.asarray(values if len(values) else [0], dtype=np.float64)
    return [a.mean(), a.std(), a.min(), a.max(), *np.quantile(a, [0.25, 0.5, 0.75])]


def extended_style_features(texts):
    """Measure form and closed-class wording without using prompt identifiers."""
    rows = []
    for text in texts:
        words = _WORD.findall(text)
        lower_words = [word.lower() for word in words]
        counts = Counter(lower_words)
        nwords = max(1, len(words))
        clean = text.lower().replace("’", "'")
        tokens = _TOKEN.findall(text)
        sentences = [sentence.strip() for sentence in _SENTENCE.split(text) if sentence.strip()] or [text]
        clause_lengths = [len(_WORD.findall(clause)) for clause in _CLAUSE.split(text)]
        sentence_lengths = [len(_WORD.findall(sentence)) for sentence in sentences]
        sentence_start = [sentence.split()[0].lower().strip(",.!?'\"") for sentence in sentences if sentence.split()]
        sentence_end = [sentence.split()[-1].lower().strip(",.!?'\"") for sentence in sentences if sentence.split()]
        lengths = Counter(map(len, words))
        categories = Counter(unicodedata.category(char) for char in text)
        normalized = max(1, len(text))
        marks = [text.count(mark) / nwords for mark in _MARK_GROUPS]
        shapes = []
        for token in tokens:
            if token.isalpha():
                shapes.append("U" if token.isupper() else "T" if token.istitle() else "w")
            elif any(char.isdigit() for char in token):
                shapes.append("N")
            else:
                shapes.append("P")
        shape_pairs = Counter(zip(shapes, shapes[1:]))
        row = [
            len(words) / max(1, len(sentences)),
            len(sentences) / nwords,
            sum(word.islower() for word in words) / nwords,
            sum(word.isupper() for word in words) / nwords,
            sum(word.istitle() for word in words) / nwords,
            sum("-" in word for word in words) / nwords,
            sum("'" in word or "’" in word for word in words) / nwords,
            sum(value == 1 for value in counts.values()) / nwords,
            sum(value == 2 for value in counts.values()) / nwords,
            max(counts.values(), default=0) / nwords,
            len(_NUMBER.findall(text)) / nwords,
            len(set(sentence_start)) / max(1, len(sentences)),
            len(set(sentence_end)) / max(1, len(sentences)),
        ]
        row.extend(_distribution(list(map(len, words))))
        row.extend(_distribution(sentence_lengths))
        row.extend(_distribution(clause_lengths))
        row.extend(lengths[length] / nwords for length in range(1, 16))
        row.extend(sum(lengths[length] for length in range(cut, 55)) / nwords for cut in (8, 12, 16))
        row.extend(categories[c] / normalized for c in ("Po", "Pd", "Pi", "Pf", "Ps", "Pe", "Sm", "Nd", "Lu", "Ll", "So", "Zs"))
        row.extend(shape_pairs[(a, b)] / max(1, len(shapes)) for a in "UTwNP" for b in "UTwNP")
        row.extend(counts[word] / nwords for word in _FUNCTIONS)
        row.extend(clean.count(phrase) / nwords for phrase in _PHRASES)
        row.extend(marks)
        rows.append(row)
    return np.column_stack((_style_features(texts), np.asarray(rows, dtype=np.float64)))


def shape_texts(texts):
    """Keep punctuation and short grammatical words while masking topic vocabulary."""
    masked = []
    for text in texts:
        shapes = []
        for token in _TOKEN.findall(text):
            normalized = token.lower().replace("’", "'")
            if normalized in _KEPT_WORDS or not any(c.isalnum() for c in token):
                shapes.append(normalized)
            elif any(c.isdigit() for c in token):
                shapes.append("_number")
            else:
                bucket = min(9, len(token))
                case = "upper" if token.isupper() else "title" if token.istitle() else "word"
                shapes.append(f"_{case}{bucket}")
        masked.append(" ".join(shapes))
    return np.asarray(masked, dtype=object)


def _make_extra(seed):
    return ExtraTreesClassifier(
        n_estimators=360, min_samples_leaf=2, max_features=0.65,
        n_jobs=1, random_state=seed, class_weight="balanced",
    )


def _make_hist(seed):
    return HistGradientBoostingClassifier(
        max_iter=80, max_leaf_nodes=15, min_samples_leaf=13,
        l2_regularization=1.5, learning_rate=0.13, max_bins=63,
        random_state=seed, early_stopping=False, class_weight="balanced",
    )


def _make_rbf(seed):
    return make_pipeline(
        QuantileTransformer(n_quantiles=101, output_distribution="normal", random_state=seed),
        SVC(C=12, gamma="scale", probability=True, class_weight="balanced", random_state=seed),
    )


def _make_shape(seed):
    return make_pipeline(
        TfidfVectorizer(
            tokenizer=str.split, token_pattern=None, lowercase=False,
            ngram_range=(2, 5), max_features=32000, min_df=2, sublinear_tf=True,
        ),
        LogisticRegression(C=8, class_weight="balanced", max_iter=160, random_state=seed),
    )


def build_style_estimator(kind, seed=42):
    return {"extra": _make_extra, "hist": _make_hist, "rbf": _make_rbf, "shape": _make_shape}[kind](seed)


def grouped_model(train, x, kind, output):
    probabilities = np.empty((len(train), len(LABELS)), dtype=np.float64)
    for fold in sorted(train["fold"].unique()):
        selected = train["fold"] == fold
        estimator = build_style_estimator(kind)
        with threadpool_limits(1):
            estimator.fit(x[~selected], train.loc[~selected, "model"])
            columns = [list(estimator.classes_).index(label) for label in LABELS]
            probabilities[selected] = estimator.predict_proba(x[selected])[:, columns]
        predictions = np.asarray(LABELS)[probabilities[selected].argmax(axis=1)]
        print(f"{kind} fold {fold}: {balanced_accuracy_score(train.loc[selected, 'model'], predictions):.4f}", flush=True)
    meta = train[["id", "prompt_id", "prompt_group", "model", "fold", "words"]].copy()
    scored = make_frame(meta, probabilities)
    save_predictions(output / f"{kind}.csv", scored)
    return probabilities


def make_frame(meta, probabilities):
    return meta.assign(prediction=np.asarray(LABELS)[probabilities.argmax(axis=1)], **dict(zip(PROBS, probabilities.T)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/char_word_style-5ff8b9c29111ca/oof.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("runs/cpu_sweep"))
    kinds = ("extra", "hist", "rbf", "shape")
    parser.add_argument("--models", nargs="+", choices=kinds, default=kinds)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dev = read_split(args.raw, read_train(args.raw)).query("split == 'dev'").reset_index(drop=True)
    baseline = pd.read_csv(args.baseline, dtype={"id": str, "prompt_group": str})
    baseline = baseline.set_index("id").loc[dev["id"]].reset_index()
    columns = ["id", "model", "fold"]
    if not baseline[columns].equals(dev[columns].astype(baseline[columns].dtypes)):
        raise ValueError("Baseline predictions don't align with the fixed dev folds")
    meta = baseline[["id", "prompt_id", "prompt_group", "model", "fold", "words"]]
    original = baseline[PROBS].to_numpy()
    dev["words"] = baseline["words"]
    texts = dev["text"].tolist()
    feature_inputs = {}
    if "shape" in args.models:
        feature_inputs["shape"] = shape_texts(texts)
    if any(kind != "shape" for kind in args.models):
        x = extended_style_features(texts)
        feature_inputs.update({kind: x for kind in args.models if kind != "shape"})
    alternatives = {kind: grouped_model(dev, feature_inputs[kind], kind, args.output) for kind in args.models}
    if len(alternatives) > 1:
        alternatives["average"] = np.mean(list(alternatives.values()), axis=0)
    reports = {"baseline": {"overall": assess(baseline)["balanced_accuracy"]}}
    for name, probabilities in alternatives.items():
        for weight in (0.25, 0.50, 0.75, 1.0):
            blended = (1 - weight) * original + weight * probabilities
            result = make_frame(meta, blended)
            key = f"{name}-{weight:g}"
            reports[key] = {
                "overall": assess(result)["balanced_accuracy"],
                "folds": {int(fold): balanced_accuracy_score(part["model"], part["prediction"])
                          for fold, part in result.groupby("fold")},
            }
    best = max(reports, key=lambda key: reports[key]["overall"])
    if best != "baseline":
        name, weight = best.split("-")
        weight = float(weight)
        result = make_frame(meta, (1 - weight) * original + weight * alternatives[name])
        reports[best]["paired_bootstrap"] = compare_predictions(baseline, result, samples=1000)
        save_predictions(args.output / "best.csv", result)
    write_json(args.output / "results.json", {"best": best, "candidates": reports})
    for name in sorted(reports, key=lambda name: reports[name]["overall"], reverse=True):
        print(name, f'{reports[name]["overall"]:.6f}', flush=True)


if __name__ == "__main__":
    main()
