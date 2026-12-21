"""Загрузка лучшей модели и предсказание  (Часть 1, п.5 + основа Части 2).

Модель и объекты предобработки читаются с диска, поэтому предсказание
выполняется БЕЗ повторного обучения.

Ленивая загрузка: файлы моделей подтягиваются при первом predict() —
так приложение можно импортировать, даже если модели ещё не обучены.
"""
from __future__ import annotations

import json

import joblib

from config import MODELS_DIR
from data_prep import combine_text


class Predictor:
    """Единый интерфейс предсказания поверх LogReg или LSTM."""

    def __init__(self, models_dir=MODELS_DIR):
        self.models_dir = models_dir
        self._loaded = False
        self.model_type = None
        self.labels = None
        self._model = None
        self._vocab = None

    def _ensure_loaded(self) -> None:
        """Загружает best_model.json и соответствующую модель (однократно)."""
        if self._loaded:
            return
        info = json.loads((self.models_dir / "best_model.json").read_text(encoding="utf-8"))
        self.model_type = info["model_type"]
        self.labels = info["labels"]
        self.default_label = info.get("majority_label", self.labels[0])

        if self.model_type == "logreg":
            self._model = joblib.load(self.models_dir / "logreg_pipeline.joblib")
        elif self.model_type == "lstm":
            from train_lstm import load_lstm  # torch импортируется только для LSTM
            self._model, self._vocab, _ = load_lstm(self.models_dir / "lstm_model.pt")
        else:
            raise ValueError(f"Неизвестный тип модели: {self.model_type}")
        self._loaded = True

    def predict(self, prod_name: str, detail_desc: str) -> dict:
        """Возвращает {'group': <класс>, 'probabilities': {класс: вероятность}}.

        Пустой текст НЕ приводит к аварийному завершению — возвращаем
        равномерные вероятности и самый частый класс.
        """
        self._ensure_loaded()
        text = combine_text(prod_name, detail_desc)

        # --- Обработка пустого текста (требование ТЗ по тестам) ---
        if not text.strip():
            n = len(self.labels)
            uniform = {lab: round(1.0 / n, 4) for lab in self.labels}
            return {"group": self.default_label, "probabilities": uniform}

        # --- Вероятности по классам ---
        if self.model_type == "logreg":
            probs = self._model.predict_proba([text])[0].tolist()
        else:
            from train_lstm import predict_proba_lstm  # ленивый импорт torch
            probs = predict_proba_lstm(self._model, self._vocab, text)

        idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        return {
            "group": self.labels[idx],
            "probabilities": {lab: round(float(p), 4) for lab, p in zip(self.labels, probs)},
        }
