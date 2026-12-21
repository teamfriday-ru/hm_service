"""Pytest-тесты сервиса  (Часть 2, п.2 «не менее 6 тестов»).

Покрыто:
  1. test_health                     — GET /health;
  2. test_predict_ok                 — POST /predict (корректный ввод);
  3. test_predict_empty_text         — пустой текст не роняет сервис;
  4. test_predict_missing_fields     — запрос без полей (пустой ввод) не падает;
  5. test_predict_invalid_input      — некорректный ввод -> 422;
  6. test_predict_parametrized       — параметризованный тест (несколько текстов);
  7. test_probabilities_sum_to_one   — вероятности суммируются в ~1;
  8. test_predictor_function         — прямая проверка функции предсказания.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app import app
from config import MODELS_DIR
from predictor import Predictor


# ---------- фикстуры ----------
@pytest.fixture(scope="session")
def labels(ensure_model_artifacts):
    """Список классов из сохранённой модели."""
    return json.loads((MODELS_DIR / "best_model.json").read_text(encoding="utf-8"))["labels"]


@pytest.fixture(scope="session")
def client(ensure_model_artifacts):
    """TestClient для FastAPI-приложения."""
    return TestClient(app)


VALID = {"prod_name": "Strap top", "detail_desc": "Jersey top with narrow shoulder straps."}


# ---------- 1. /health ----------
def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


# ---------- 2. /predict: корректный ввод ----------
def test_predict_ok(client, labels):
    resp = client.post("/predict", json=VALID)
    assert resp.status_code == 200
    data = resp.json()
    assert set(data) == {"group", "probabilities"}
    assert data["group"] in labels
    assert set(data["probabilities"].keys()) == set(labels)


# ---------- 3. /predict: пустой текст не роняет сервис ----------
def test_predict_empty_text(client):
    resp = client.post("/predict", json={"prod_name": "", "detail_desc": ""})
    assert resp.status_code == 200
    data = resp.json()
    assert "group" in data and "probabilities" in data


# ---------- 4. /predict: запрос без полей (пустой ввод) ----------
def test_predict_missing_fields(client):
    resp = client.post("/predict", json={})
    assert resp.status_code == 200
    assert "group" in resp.json()


# ---------- 5. /predict: некорректный ввод -> 422 ----------
def test_predict_invalid_input(client):
    resp = client.post("/predict", json={"prod_name": {"bad": "type"}, "detail_desc": 123})
    assert resp.status_code == 422


# ---------- 6. Параметризованный тест ----------
@pytest.mark.parametrize("text", [
    "Cotton t-shirt short sleeve",
    "Wool coat long sleeve",
    "Running shoes for training",
    "Leather belt",
    "  ",  # только пробелы
])
def test_predict_parametrized(client, labels, text):
    resp = client.post("/predict", json={"prod_name": text, "detail_desc": ""})
    assert resp.status_code == 200
    assert resp.json()["group"] in labels


# ---------- 7. Вероятности суммируются в ~1 ----------
def test_probabilities_sum_to_one(client):
    data = client.post("/predict", json=VALID).json()
    total = sum(data["probabilities"].values())
    assert abs(total - 1.0) < 0.05, total


# ---------- 8. Прямая проверка функции предсказания ----------
def test_predictor_function():
    predictor = Predictor()
    out = predictor.predict("Strap top", "Jersey top with narrow shoulder straps.")
    assert isinstance(out, dict)
    assert "group" in out and "probabilities" in out
    assert all(0.0 <= p <= 1.0 for p in out["probabilities"].values())
