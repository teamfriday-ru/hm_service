"""Конфигурация pytest.

1) Добавляет папку проекта в sys.path, чтобы тесты видели модули (app, predictor, ...).
2) Гарантирует наличие артефактов модели: если их нет — обучает быструю модель
   (bootstrap), чтобы тесты и API работали сразу после установки зависимостей.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Корень проекта (папка, где лежит этот conftest.py) — в начало sys.path.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def ensure_model_artifacts():
    """Перед тестами проверяем, что модель обучена; если нет — быстрый bootstrap."""
    from config import MODELS_DIR
    if not (MODELS_DIR / "best_model.json").exists():
        from bootstrap import quick_bootstrap
        quick_bootstrap()
    yield
