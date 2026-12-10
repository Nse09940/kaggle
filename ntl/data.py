import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


LABELS = tuple(sorted((
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash",
    "gemini-3.8-flash", "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8",
    "claude-opus-5", "claude-sonnet-5", "qwen3.8-max", "glm-5.3",
    "glm-5.3-flash", "kimi-k3",
)))
INPUT_NAMES = ("train.csv", "test.csv", "sample_submission.parquet")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_csv(path, columns):
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(columns) - set(table.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    table = table[list(columns)].copy()
    if table.empty or (table.apply(lambda col: col.str.strip()) == "").any().any():
        raise ValueError(f"{path}: empty data or blank values")
    if table["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids")
    return table


def read_train(raw):
    train = load_csv(raw / "train.csv", ("id", "prompt_id", "text", "model"))
    if set(train["model"]) != set(LABELS):
        raise ValueError("train.csv does not contain exactly the 18 competition labels")
    return train


def import_archive(archive, raw):
    raw.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        members = {}
        for item in source.infolist():
            filename = Path(item.filename).name
            if filename in INPUT_NAMES:
                if filename in members:
                    raise ValueError(f"Archive contains multiple {filename} entries")
                members[filename] = item
        if set(members) != set(INPUT_NAMES):
            raise ValueError("Archive must contain train.csv, test.csv and sample_submission.parquet")
        # Select by known names and never extract archive-supplied paths.
        payloads = {name: source.read(members[name]) for name in INPUT_NAMES}
    for name in INPUT_NAMES:
        path = raw / name
        if path.exists() and path.read_bytes() != payloads[name]:
            raise ValueError(f"{path} already holds different data")
    for name in INPUT_NAMES:
        path = raw / name
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(payloads[name])
            temporary.replace(path)


def prompt_components(train):
    parents = {prompt: prompt for prompt in train["prompt_id"]}

    def representative(prompt):
        while parents[prompt] != prompt:
            prompt = parents[prompt]
        return prompt

    first_by_text = {}
    for prompt, source_text in zip(train["prompt_id"], train["text"]):
        key = " ".join(source_text.split())
        first_prompt = first_by_text.setdefault(key, prompt)
        first_root, other_root = sorted((representative(first_prompt), representative(prompt)))
        parents[other_root] = first_root
    return train["prompt_id"].map(representative)


def split_by_prompt(train, seed=42):
    groups = prompt_components(train)
    components = (
        pd.DataFrame({"group": groups, "prompt_id": train["prompt_id"]})
        .drop_duplicates()
        .groupby("group", sort=True)["prompt_id"].size()
    )
    if len(components) < 5:
        raise ValueError("At least five independent prompt groups are needed")
    sizes = {group: int(size) for group, size in components.items()}
    random = np.random.default_rng(seed)
    order = random.permutation(components.index.to_numpy())
    # Assign larger linked components first, balancing original prompt counts.
    counts = [0] * 5
    assigned = {}
    for group in sorted(order, key=lambda group: sizes[group], reverse=True):
        fold = min(range(5), key=counts.__getitem__)
        assigned[group] = fold
        counts[fold] += sizes[group]
    split = train[["id", "prompt_id"]].copy()
    split["prompt_group"] = groups
    split["fold"] = groups.map(assigned) - 1
    split["split"] = np.where(split["fold"] == -1, "holdout", "dev")
    for fold in range(-1, 4):
        if set(train.loc[split["fold"] == fold, "model"]) != set(LABELS):
            raise ValueError(f"Fold {fold} does not cover all 18 classes")
    return split


def prepare(raw, artifacts, archive=None, csv_splits=False):
    if archive is not None:
        import_archive(archive, raw)
    for filename in INPUT_NAMES[:2]:
        if not (raw / filename).is_file():
            raise FileNotFoundError(f"Missing {raw / filename}. Use prepare --archive <Kaggle ZIP>.")
    train = read_train(raw)
    test = load_csv(raw / "test.csv", ("id", "text"))
    if set(train["id"]) & set(test["id"]):
        raise ValueError("Train and test ids overlap")
    split = split_by_prompt(train)
    split_path = raw.parent / ("splits.csv" if csv_splits else "splits.parquet")
    if csv_splits:
        temporary = split_path.with_suffix(".tmp")
        split.to_csv(temporary, index=False)
    else:
        temporary = split_path.with_suffix(".tmp")
        split.to_parquet(temporary, index=False)
    temporary.replace(split_path)
    write_json(raw.parent / "manifest.json", {
        "files_sha256": {name: digest(raw / name) for name in INPUT_NAMES if (raw / name).is_file()},
        "train_rows": len(train),
        "test_rows": len(test),
        "prompts": train["prompt_id"].nunique(),
        "prompt_model_counts": train.groupby("prompt_id")["model"].value_counts().unstack(fill_value=0).to_dict(),
        "split_sha256": digest(split_path),
        "split_file": split_path.name,
    })
    write_json(artifacts / "labels.json", list(LABELS))
    return split_path


def read_split(raw, train):
    metadata = json.loads((raw.parent / "manifest.json").read_text(encoding="utf-8"))
    path = raw.parent / metadata["split_file"]
    if digest(path) != metadata["split_sha256"] or digest(raw / "train.csv") != metadata["files_sha256"]["train.csv"]:
        raise ValueError("Train data or split changed. Run prepare again.")
    if path.suffix == ".csv":
        split = pd.read_csv(path, dtype={"id": str, "prompt_id": str, "prompt_group": str})
    else:
        split = pd.read_parquet(path)
    merged = train.merge(split, on=["id", "prompt_id"], validate="one_to_one")
    if len(merged) != len(train) or len(split) != len(train):
        raise ValueError("Stored split does not match the train data")
    return merged
