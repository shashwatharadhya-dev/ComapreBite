"""Unit tests for Phase 7: Flask Server & UI Integration."""

from app import app, extract_restaurant_pair


def test_health_endpoint() -> None:
    client = app.test_client()
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "ok"


def test_index_serves_ui() -> None:
    client = app.test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"CompareBite" in resp.data


def test_compare_rejects_off_topic() -> None:
    client = app.test_client()
    resp = client.post("/api/compare", json={"question": "Write a Java program to sort an array."})
    assert resp.status_code == 400
    assert resp.get_json()["ok"] is False


def test_extract_restaurant_pair() -> None:
    assert extract_restaurant_pair("Compare Mane Thindi and Bengaluru Coffee House for breakfast.") == (
        "Mane Thindi",
        "Bengaluru Coffee House",
    )
