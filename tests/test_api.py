import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.credit import decide

client = TestClient(app)
SAMPLES = json.loads((Path(__file__).parent / "sample_rows.json").read_text())


def test_health():
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("sample", SAMPLES)
def test_api_score_matches_notebook(sample):
    """The API turns raw fields into the same score the notebook computed for the same applicant."""
    r = client.post("/score", json={"features": sample["features"]})
    assert r.status_code == 200
    assert r.json()["score"] == pytest.approx(sample["expected_score"], abs=1e-3)


def test_missing_features_are_allowed():
    r = client.post("/score", json={"features": {"EXT_SOURCE_2": 0.3, "AMT_CREDIT": 450000}})
    assert r.status_code == 200
    assert r.json()["decision"] in {"approve", "review", "reject"}
    assert 0 <= r.json()["score"] <= 1


def test_unknown_field_is_rejected():
    assert client.post("/score", json={"features": {"NOT_A_COLUMN": 1}}).status_code == 422


def test_thresholds_can_be_changed_without_retraining(monkeypatch):
    body = {"features": SAMPLES[0]["features"]}
    monkeypatch.setenv("T1", "0.999")
    monkeypatch.setenv("T2", "1")
    assert client.post("/score", json=body).json()["decision"] == "approve"
    monkeypatch.setenv("T1", "0")
    monkeypatch.setenv("T2", "0")
    assert client.post("/score", json=body).json()["decision"] == "reject"


def test_decision_rule():
    assert decide(0.05, 0.1, 0.2) == "approve"
    assert decide(0.1, 0.1, 0.2) == "review"  # t1 itself is already review
    assert decide(0.15, 0.1, 0.2) == "review"
    assert decide(0.2, 0.1, 0.2) == "reject"  # t2 itself is already reject
