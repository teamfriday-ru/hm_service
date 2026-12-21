"""Классические модели  (Часть 1, п.2 «Данные и модели»).

ТЗ: построить базовую модель DummyClassifier и классическую
TF-IDF + LogisticRegression.
"""
from __future__ import annotations

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import MODELS_DIR, SEED


def build_dummy() -> DummyClassifier:
    """Базовая модель: всегда предсказывает самый частый класс.

    Нужна как точка отсчёта — показывает, «побеждает» ли реальная модель
    тривиальную.
    """
    return DummyClassifier(strategy="most_frequent")


def build_logreg() -> Pipeline:
    """Классическая модель: TF-IDF (биграммы) + логистическая регрессия.

    Обёрнуто в Pipeline, чтобы векторизатор обучался только на train и
    сохранялся вместе с моделью (при предсказании не нужно отдельно
    вспоминать параметры TF-IDF).
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20000,
            min_df=2,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])


def train_logreg(texts, labels) -> Pipeline:
    """Обучает TF-IDF + LogisticRegression."""
    model = build_logreg()
    model.fit(texts, labels)
    return model


def save_logreg(model: Pipeline, path=None):
    """Сохраняет пайплайн (векторизатор + модель) на диск (п.5 «сохранить лучшую модель»)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (MODELS_DIR / "logreg_pipeline.joblib")
    joblib.dump(model, path)
    return path
