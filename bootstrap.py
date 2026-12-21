"""Быстрая подготовка минимальных артефактов модели.

Нужна, чтобы `pytest` и API работали сразу после установки зависимостей,
даже если полный пайплайн (run_pipeline.py) ещё не запускали.
Обучает TF-IDF + LogReg на небольшой подвыборке — этого достаточно,
чтобы сервис и тесты функционировали (качество не финальное).

Полный, качественный вариант обучается через `python run_pipeline.py`.
"""
from __future__ import annotations

import json

from config import MODELS_DIR, SEED
from data_prep import prepare_dataset
from train_classic import save_logreg, train_logreg


def quick_bootstrap(n: int = 1500) -> None:
    """Обучает быструю модель и сохраняет артефакты, если их ещё нет."""
    if (MODELS_DIR / "best_model.json").exists():
        return

    train_df, _, labels = prepare_dataset()
    sub = train_df.sample(n=min(n, len(train_df)), random_state=SEED)

    model = train_logreg(sub["text"].tolist(), sub["garment_group_name"].tolist())
    save_logreg(model)

    majority = train_df["garment_group_name"].value_counts().index[0]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "best_model.json").write_text(
        json.dumps({
            "model_type": "logreg",
            "labels": labels,
            "majority_label": majority,
            "metrics": {},
            "note": "quick bootstrap (для тестов/API до запуска полного пайплайна)",
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    quick_bootstrap()
    print("Быстрая модель сохранена в", MODELS_DIR)
