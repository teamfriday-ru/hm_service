"""FastAPI-сервис  (Часть 2 «FastAPI и автотесты»).

Эндпоинты:
  GET  /health  — проверка живости сервиса;
  POST /predict — предсказание группы товара по названию и описанию.

Модель подгружается лениво (при первом запросе к /predict) через Predictor,
поэтому сервис стартует даже до обучения (главное — артефакты в models/).
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from predictor import Predictor

app = FastAPI(title="H&M Product Group Classifier", version="1.0.0")

# Один общий предиктор на всё приложение (ленивая загрузка модели).
predictor = Predictor()


class PredictRequest(BaseModel):
    """Тело запроса /predict.

    Поля необязательные (по умолчанию пустые строки), чтобы пустой ввод
    не приводил к ошибке 422 — он обрабатывается в Predictor.predict().
    """
    prod_name: str = ""
    detail_desc: str = ""


@app.get("/health")
def health() -> dict:
    """Проверка живости сервиса."""
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    """Предсказывает группу товара и вероятности классов.

    Возвращает: {"group": str, "probabilities": {класс: вероятность}}.
    """
    return predictor.predict(req.prod_name, req.detail_desc)
