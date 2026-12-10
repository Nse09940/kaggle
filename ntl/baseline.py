"""Sparse text classifiers for the CPU baseline and its ablations."""

import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits


_STYLE_PUNCTUATION = (
    ".", ",", ":", ";", "!", "?", "(", ")", "[", "]", "/", "%",
    "-", "–", "—", "−", "'", "’", '"', "“", "”", "`", "*", "$",
    "\\", "\n", "…", " - ", " — ", " —", "— ", "**", "...",
)
_FUNCTION_WORDS = (
    "a", "an", "the", "of", "to", "in", "on", "for", "as", "by", "with",
    "from", "at", "into", "about", "than", "and", "or", "but", "yet",
    "if", "while", "when", "which", "who", "that", "this", "these",
    "is", "are", "was", "have", "can", "may", "might", "must", "would",
    "could", "we", "you", "they", "it", "its", "however", "rather",
    "thus", "instead", "although", "whether", "because", "often", "even",
)
_WORD_PATTERN = re.compile(r"\b\w+\b")
_SENTENCE_BOUNDARY = re.compile(r"""[.!?…]+["'”’)]*\s+""")
_MARKDOWN_PATTERNS = (
    re.compile(r"(?m)^[ \t]*(?:[-*+] |\d+[.)] )"),
    re.compile(r"(?m)^[ \t]*#{1,6}\s"),
    re.compile(r"`[^`\n]+`"),
    re.compile(r"\$[^$\n]+\$"),
)


def _style_features(texts):
    """Keep punctuation and typography from the input exactly as supplied."""
    rows = []
    for text in texts:
        words = _WORD_PATTERN.findall(text)
        word_counts = Counter(word.lower() for word in words)
        char_counts = Counter(text)
        word_count = max(1, len(words))
        char_count = max(1, len(text))
        sentences = [sentence for sentence in _SENTENCE_BOUNDARY.split(text) if sentence.strip()]
        sentence_lengths = [len(_WORD_PATTERN.findall(sentence)) for sentence in sentences] or [0]
        terminal = text.rstrip()
        features = [
            np.log1p(len(words)),
            np.log1p(len(text)),
            np.log1p(len(sentences)),
            sum(map(len, words)) / word_count,
            len(word_counts) / word_count,
            np.mean(sentence_lengths),
            np.std(sentence_lengths),
            sentence_lengths[0],
            sentence_lengths[-1],
            sum(count for char, count in char_counts.items() if char.isupper()) / char_count,
            sum(count for char, count in char_counts.items() if char.isdigit()) / char_count,
            sum(count for char, count in char_counts.items() if ord(char) > 127) / char_count,
            sum(count for char, count in char_counts.items() if char.isspace()) / char_count,
            float(terminal.endswith(".")),
            float(terminal.endswith(("'", '"', "’", "”"))),
            float(terminal.endswith(("?", "!", "…"))),
        ]
        features.extend(
            (char_counts[mark] if len(mark) == 1 else text.count(mark)) / word_count
            for mark in _STYLE_PUNCTUATION
        )
        features.extend(word_counts[word] / word_count for word in _FUNCTION_WORDS)
        features.extend(len(pattern.findall(text)) / word_count for pattern in _MARKDOWN_PATTERNS)
        rows.append(features)
    return np.asarray(rows, dtype=np.float64)


def fit_baseline(texts, labels, config):
    """Fit a model exposing predict_proba and classes_ in sklearn order."""
    options = dict(config)
    variant = options.get("variant", "char_word_style")
    if variant not in {"char", "char_word", "char_word_style"}:
        raise ValueError(f"Unknown CPU baseline variant: {variant}")

    branches = [
        ("char", TfidfVectorizer(
            analyzer="char",
            lowercase=False,
            ngram_range=tuple(options.get("char_ngram_range", (3, 5))),
            min_df=options.get("min_df", 2),
            max_features=options.get("char_max_features", 60000),
            sublinear_tf=True,
        )),
    ]
    if variant in {"char_word", "char_word_style"}:
        branches.append(("word", TfidfVectorizer(
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=tuple(options.get("word_ngram_range", (1, 2))),
            min_df=options.get("min_df", 2),
            max_features=options.get("word_max_features", 30000),
            sublinear_tf=True,
        )))
    if variant == "char_word_style":
        branches.append(("style", Pipeline([
            ("extract", FunctionTransformer(_style_features, validate=False)),
            ("scale", StandardScaler()),
        ])))

    default_weights = {
        "word": options.get("word_weight", 0.7),
        "style": options.get("style_weight", 0.07),
    }
    feature_weights = {name: default_weights[name] for name, _ in branches if name in default_weights}
    classifier = Pipeline([
        ("features", FeatureUnion(branches, transformer_weights=feature_weights)),
        ("classifier", LogisticRegression(
            C=options.get("c", 6.0),
            class_weight="balanced",
            max_iter=options.get("max_iter", 300),
            random_state=options.get("seed", 42),
        )),
    ])
    with threadpool_limits(limits=options.get("threads", 1)):
        return classifier.fit(texts, labels)
