"""Verify the prvsiyan v9 source before using its independent new prompts.

The source used official training length statistics when generating passages.
Grouped CV with this corpus is an exploratory transfer experiment.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import unicodedata
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import LABELS, read_split, write_json


SOURCE = "https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset"
AUDIT = "https://github.com/tannxin/name-that-llm-open/blob/main/docs/e24_prvsiyan_source_audit.md"
V9_HASHES = {
    "passages.csv": "393f300c7b521507a55f5a8793bd2256519ed6324da97153f8cd2b3503f01ce0",
    "prompts.csv": "d1424468ca172e3e589a996c8a2f9a0ee5339dc3443104ba05e27bd1cde3be48",
    "provenance.jsonl": "a7e78ff29ba2510fc9180cfcf864e0a1ecc1c36ee1bbd059785b2ad95b2a94de",
}
VERIFIED_FIELDS = {
    "model": "label",
    "prompt_id": "prompt_id",
    "provider_route": "route",
    "requested_model_id": "requested_model_id",
    "served_model_id": "served_model_id",
    "served_provider": "served_provider",
    "text": "text",
    "response_id": "response_id",
    "finish_reason_norm": "finish_reason_norm",
    "split": "published_split",
}


def _read_pinned_v9(source, stack):
    streams = {}
    if source.is_file():
        archive = stack.enter_context(ZipFile(source))
        names = [name for name in archive.namelist() if not name.endswith("/")]
        for filename in V9_HASHES:
            matches = [name for name in names if Path(name).name == filename]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {filename} in the v9 archive")
            streams[filename] = stack.enter_context(archive.open(matches[0]))
    else:
        for filename in V9_HASHES:
            streams[filename] = stack.enter_context((source / filename).open("rb"))
    for filename, stream in streams.items():
        if hashlib.file_digest(stream, "sha256").hexdigest() != V9_HASHES[filename]:
            raise ValueError(f"Wrong version or modified v9 file: {filename}")
        stream.seek(0)
    options = {"dtype": str, "keep_default_na": False}
    passages = pd.read_csv(streams["passages.csv"], **options)
    prompts = pd.read_csv(streams["prompts.csv"], **options)
    return passages, prompts, streams["provenance.jsonl"]


def _expected_backend(row):
    label = row.model
    backend = row.provider_route
    provider = row.served_provider
    served = row.served_model_id
    if label.startswith("claude-"):
        return (backend, provider, served) == ("anthropic", "Anthropic (first-party API)", label)
    if label.startswith("gemini-"):
        return backend == "google" and provider.startswith("Google Vertex AI") and served == label
    if label.startswith("gpt-"):
        version = "gpt-5.5-2026-04-23" if label == "gpt-5.5" else label
        return (backend, provider, served) == ("openai", "OpenAI (first-party API)", version)
    if label.startswith("glm-"):
        return (backend, provider, served) == ("openrouter", "Z.AI", f"z-ai/{label}")
    if label == "kimi-k3":
        return (backend, provider, served) == ("openrouter", "Moonshot AI", "moonshotai/kimi-k3")
    # The competition did not identify which Qwen checkpoint was used.
    return False


def _verify_calls(rows, provenance):
    calls = {row.call_id: row for row in rows.itertuples(index=False)}
    matched = set()
    for line in provenance:
        envelope = json.loads(line)
        call_id = envelope.get("call_id")
        if call_id not in calls:
            continue
        if call_id in matched:
            raise ValueError(f"Duplicate provenance for {call_id}")
        row = calls[call_id]
        if any(getattr(row, column) != envelope.get(field) for column, field in VERIFIED_FIELDS.items()):
            raise ValueError(f"Passage and API record disagree for {row.id}")
        if (
            envelope.get("status") != "ok"
            or envelope.get("identity", {}).get("ok") is not True
            or envelope["response"]["http_status"] != 200
        ):
            raise ValueError(f"API identity or status could not be verified for {row.id}")
        request = envelope["request"]["body"]
        response = envelope["response"]["json"]
        if row.provider_route == "google":
            actual_prompt = request["contents"]
            actual_model = response["model_version"]
        else:
            actual_prompt = request["messages"][0]["content"]
            actual_model = response["model"]
        if (request["model"], actual_prompt, actual_model) != (
            row.requested_model_id, row.prompt_sent, row.served_model_id,
        ):
            raise ValueError(f"Raw model or prompt disagrees for {row.id}")
        if row.provider_route == "openrouter":
            pin = request["provider"]
            if (
                response["provider"] != row.served_provider
                or pin["allow_fallbacks"] is not False
                or len(pin["order"]) != 1
                or pin["order"] != pin["only"]
            ):
                raise ValueError(f"Provider route was not pinned for {row.id}")
        matched.add(call_id)
    if matched != calls.keys():
        raise ValueError("Selected passages are missing unique raw API records")


def _text_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _nearest_similarity(candidates, reference, vectorizer):
    if not len(candidates) or not len(reference):
        return np.zeros(len(candidates), dtype=np.float32)
    vectorizer.fit(candidates)
    reference_matrix = vectorizer.transform(reference)
    maxima = []
    for start in range(0, len(candidates), 128):
        block = vectorizer.transform(candidates[start:start + 128])
        maxima.extend((block @ reference_matrix.T).max(axis=1).toarray().ravel())
    return np.asarray(maxima)


def _exclude_shared_groups(rows, bank, dev, official_ids):
    body = rows["prompt_id"].map(bank["prompt_body"]).map(_text_key)
    answer = rows["text"].map(_text_key)
    source_link = rows["prompt_id"].isin(official_ids) | rows["source_prompt_id"].ne("")
    exact_overlap = answer.isin(dev["text"].map(_text_key)) | answer.duplicated(keep=False)
    nearby_answers = _nearest_similarity(
        answer.tolist(), dev["text"].map(_text_key).tolist(),
        TfidfVectorizer(analyzer="char", ngram_range=(4, 4), dtype=np.float32),
    ) >= 0.90
    reconstruct = bank.loc[bank.index.isin("tr_" + dev["prompt_id"]), "prompt_body"].map(_text_key)
    candidate_bodies = body.unique()
    nearby_prompts = _nearest_similarity(
        candidate_bodies, reconstruct.tolist(),
        TfidfVectorizer(ngram_range=(1, 2), stop_words="english", dtype=np.float32),
    ) >= 0.80
    bad_body = body.isin(candidate_bodies[nearby_prompts])
    bad_rows = source_link | exact_overlap | nearby_answers | bad_body
    blocked_ids = set(rows.loc[bad_rows, "prompt_id"])
    blocked_bodies = set(body[bad_rows])
    return rows.loc[~rows["prompt_id"].isin(blocked_ids) & ~body.isin(blocked_bodies)]


def audit_prvsiyan(source: Path, raw: Path):
    """Return provenance-checked training rows and a report. Never reads test.csv."""
    official = pd.read_csv(
        raw / "train.csv", usecols=["id", "prompt_id", "text"], dtype=str, keep_default_na=False,
    )
    official_ids = set(official["prompt_id"])
    dev = read_split(raw, official).query("split == 'dev'")
    if set(dev["split"]) != {"dev"}:
        raise ValueError("No official development prompts are available")

    with ExitStack() as stack:
        passages, prompts, provenance = _read_pinned_v9(source, stack)
        independent = passages.loc[passages["split"].eq("new")].copy()
        if independent.empty or any(independent[column].duplicated().any() for column in ("id", "call_id")):
            raise ValueError("Expected distinct v9 new passage and call IDs")
        if independent.duplicated(subset=["prompt_id", "model"]).any():
            raise ValueError("Expected one passage per prompt and model")
        if not independent["model"].isin(LABELS).all():
            raise ValueError("Unknown competition label in v9")
        bank = prompts.set_index("prompt_id")
        if not bank.index.is_unique:
            raise ValueError("Expected distinct prompt IDs in the v9 bank")
        for row in independent.itertuples(index=False):
            prompt = bank.loc[row.prompt_id]
            if prompt["split"] != "new" or prompt["prompt_licence"] != "CC BY 4.0":
                raise ValueError(f"Unexpected prompt provenance for {row.id}")
            if prompt["prompt"].replace("{N}", str(int(float(row.target_words)))) != row.prompt_sent:
                raise ValueError(f"Template and API prompt disagree for {row.id}")
        viable = independent.loc[
            independent["finish_reason_norm"].eq("stop")
            & independent[["is_refusal", "is_truncated", "is_empty"]].eq("False").all(axis=1)
            & independent["text"].str.strip().ne("")
        ]
        allowed_groups = _exclude_shared_groups(independent, bank, dev, official_ids)
        deduplicated = viable.loc[viable.index.isin(allowed_groups.index)]
        selected = deduplicated.loc[[bool(_expected_backend(row)) for row in deduplicated.itertuples(index=False)]]
        _verify_calls(selected, provenance)
    if selected.empty:
        raise ValueError("No rows passed the v9 provenance and prompt checks")
    accepted = selected[[
        "id", "prompt_id", "text", "model", "call_id", "provider_route", "served_model_id", "served_provider",
    ]].copy()
    for column in ("id", "prompt_id"):
        accepted[column] = "prvsiyan-v9:" + accepted[column]
    return accepted, {
        "source": SOURCE, "version": 9, "license": "CC BY 4.0", "independent_source_audit": AUDIT,
        "file_sha256": V9_HASHES,
        "raw_new_rows": len(independent),
        "excluded_non_passage_rows": len(independent) - len(viable),
        "excluded_shared_group_rows": len(viable) - len(deduplicated),
        "excluded_unconfirmed_version_rows": len(deduplicated) - len(accepted),
        "accepted_rows": len(accepted),
        "accepted_prompts": accepted["prompt_id"].nunique(),
        "accepted_by_class": {label: int(count) for label, count in accepted["model"].value_counts().items()},
        "development_caveat": "The source used official training length statistics. Grouped CV is exploratory.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned Kaggle v9 zip or extracted directory")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"), help="Official train.csv directory")
    parser.add_argument("--output", type=Path, default=Path("data/external/audited_prvsiyan_v9.csv"))
    args = parser.parse_args()
    rows, report = audit_prvsiyan(args.source, args.raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    rows.to_csv(temporary, index=False)
    temporary.replace(args.output)
    write_json(args.output.with_suffix(".json"), report)
    print(f"Accepted {len(rows)} checked passages from {report['accepted_prompts']} prompts")


if __name__ == "__main__":
    main()
