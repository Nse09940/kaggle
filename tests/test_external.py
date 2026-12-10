import hashlib
import json
from pathlib import Path
from shutil import rmtree
from uuid import uuid4
from zipfile import ZipFile

import pandas as pd
import pytest

from ntl import external


@pytest.fixture
def work_path():
    path = Path.cwd() / f".ntl-external-test-{uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        rmtree(path)


def _passage(row_id, prompt_id, label, text):
    return {
        "id": row_id,
        "call_id": f"call-{row_id}",
        "response_id": f"response-{row_id}",
        "prompt_id": prompt_id,
        "source_prompt_id": "",
        "target_words": "100",
        "prompt_sent": "Write about the rainforest in 100 words.",
        "model": label,
        "text": text,
        "split": "new",
        "provider_route": "google",
        "requested_model_id": label,
        "served_model_id": label,
        "served_provider": "Google Vertex AI",
        "finish_reason_norm": "stop",
        "is_refusal": "False",
        "is_truncated": "False",
        "is_empty": "False",
    }


def _record(passage):
    envelope = {field: passage[column] for column, field in external.VERIFIED_FIELDS.items()}
    return envelope | {
        "call_id": passage["call_id"],
        "status": "ok",
        "identity": {"ok": True},
        "request": {"body": {"model": passage["requested_model_id"], "contents": passage["prompt_sent"]}},
        "response": {"http_status": 200, "json": {"model_version": passage["served_model_id"]}},
    }


def _fixture(source, tmp_path, monkeypatch, change_backend=False):
    passages = [
        _passage("one", "ext", "gemini-3.7-flash", "A tiny seedling reaches into a shift of canopy light."),
        _passage("two", "ext", "qwen3.8-max", "The trees and animals together make a living mosaic."),
        _passage("three", "matched", "gemini-3.7-flash", "The bay was home to a school of bright fish."),
        _passage("four", "matched", "gemini-3.8-flash", "A figurative comparison goes on here."),
        _passage("five", "matched-alias", "gemini-3.7-flash", "The lush ferns survived despite a storm."),
        _passage("six", "linked", "gemini-3.7-flash", "Savannah plants adapt to infrequent heavy rain."),
        _passage("seven", "linked", "gemini-3.8-flash", "Fire is a useful ecological disturbance."),
    ]
    passages[5]["source_prompt_id"] = "held-out"
    passages[5]["is_empty"] = "True"
    prompts = pd.DataFrame([
        {
            "prompt_id": prompt_id,
            "prompt_body": body,
            "split": "new",
            "prompt": "Write about the rainforest in {N} words.",
            "prompt_licence": "CC BY 4.0",
        }
        for prompt_id, body in (
            ("ext", "Rainforest ecology"),
            ("matched", "Ancient Rome and its culture"),
            ("matched-alias", "Ancient   Rome and its culture "),
            ("linked", "Savannah fire dynamics"),
        )
    ])
    envelopes = [_record(row) for row in passages]
    if change_backend:
        envelopes[0]["response"]["json"]["model_version"] = "gemini-3.8-flash"
    files = {
        "passages.csv": pd.DataFrame(passages).to_csv(index=False).encode(),
        "prompts.csv": prompts.to_csv(index=False).encode(),
        "provenance.jsonl": "\n".join(map(json.dumps, envelopes)).encode(),
    }
    monkeypatch.setattr(external, "V9_HASHES", {
        filename: hashlib.sha256(content).hexdigest()
        for filename, content in files.items()
    })
    with ZipFile(source, "w") as archive:
        for filename, content in files.items():
            archive.writestr(filename, content)
    official = pd.DataFrame([
        {"id": "d", "prompt_id": "dev", "text": "The bay was home to a school of bright fish."},
        {"id": "h", "prompt_id": "held-out", "text": "A tiny seedling reaches into a shift of canopy light."},
    ])
    raw = tmp_path / "raw"
    raw.mkdir()
    official.to_csv(raw / "train.csv", index=False)
    monkeypatch.setattr(external, "read_split", lambda raw, train: train.assign(split=["dev", "holdout"]))
    return raw


def test_v9_audit_filters_whole_prompt_groups(work_path, monkeypatch):
    source = work_path / "dataset.zip"
    raw = _fixture(source, work_path, monkeypatch)
    accepted, report = external.audit_prvsiyan(source, raw)
    # Entire matching prompt groups and aliases are excluded. The known held-out
    # answer is not used for matching, and the unknown Qwen snapshot is rejected.
    assert accepted["id"].tolist() == ["prvsiyan-v9:one"]
    assert accepted["prompt_id"].tolist() == ["prvsiyan-v9:ext"]
    assert report["accepted_by_class"] == {"gemini-3.7-flash": 1}
    assert report["excluded_non_passage_rows"] == 1
    assert report["excluded_shared_group_rows"] == 4
    assert report["excluded_unconfirmed_version_rows"] == 1


def test_v9_audit_rejects_mismatched_response_model(work_path, monkeypatch):
    source = work_path / "dataset.zip"
    raw = _fixture(source, work_path, monkeypatch, change_backend=True)
    with pytest.raises(ValueError, match="Raw model or prompt disagrees"):
        external.audit_prvsiyan(source, raw)


def test_v9_audit_rejects_wrong_hash(work_path, monkeypatch):
    source = work_path / "dataset.zip"
    raw = _fixture(source, work_path, monkeypatch)
    monkeypatch.setitem(external.V9_HASHES, "passages.csv", "0" * 64)
    with pytest.raises(ValueError, match="Wrong version.*passages.csv"):
        external.audit_prvsiyan(source, raw)
