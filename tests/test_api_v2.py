from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "weights" in body


def test_studies():
    r = client.get("/api/studies")
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list) and len(data) >= 4
    assert {"id", "patient_label", "modality", "qc_passed"}.issubset(data[0].keys())


def test_models():
    r = client.get("/api/models")
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list) and len(data) == 4
    assert all("weights_present" in m and "limitations" in m for m in data)


def test_signal_analyze():
    r = client.post(
        "/api/signal/analyze",
        json={
            "fs": 250,
            "duration_s": 5,
            "hr_bpm": 145,
            "noise_amp": 0.25,
            "cutoff_hz": 12,
            "low_bpm": 50,
            "high_bpm": 120,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["alarm_status"] == "ALARM_HIGH"
    assert 130 <= body["estimated_bpm"] <= 160


def test_report_markdown():
    r = client.post(
        "/api/report/markdown",
        json={
            "study_id": "STU-001",
            "reviewer_notes": "Smoke test note.",
            "sign_off_status": "acknowledged_prototype",
        },
    )
    assert r.status_code == 200
    assert "STU-001" in r.text
    assert "Smoke test note." in r.text
