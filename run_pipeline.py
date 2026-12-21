"""Полный пайплайн части 1: EDA → классические модели → LSTM → оценка → сохранение.

Запуск:  python run_pipeline.py
После него в models/ появятся сохранённые модели, в reports/ — графики.

Этот скрипт последовательно закрывает все пункты «Части 1» ТЗ.
"""
from __future__ import annotations

import json

import pandas as pd

from config import MODELS_DIR, SEED
from data_prep import load_raw, prepare_dataset
from eda import run_eda
from eda_overview import build_overview
from evaluate import (
    metrics, plot_comparison, plot_confusion, plot_loss_curve, show_errors,
)
from train_classic import build_dummy, save_logreg, train_logreg
from train_lstm import predict_lstm, save_lstm, train_lstm


def main() -> None:
    print("=" * 70)
    print("ПРОЕКТ: классификация товаров H&M — Часть 1 (данные и модели)")
    print("=" * 70)

    # ---------- (п.1) Данные и EDA ----------
    raw_df = load_raw()
    train_df, test_df, labels = prepare_dataset()
    print(f"train={len(train_df)}  test={len(test_df)}  classes={len(labels)}")
    # EDA запускаем на объединённых (train+test) данных, чтобы показать всю выборку.
    run_eda(raw_df, pd.concat([train_df, test_df], ignore_index=True))
    # сводная картинка EDA: общая информация + 2 визуализации + описания
    build_overview()

    label2idx = {lab: i for i, lab in enumerate(labels)}
    X_train, y_train = train_df["text"].tolist(), train_df["garment_group_name"].tolist()
    X_test, y_test = test_df["text"].tolist(), test_df["garment_group_name"].tolist()

    results = {}

    # ---------- (п.2) Базовая модель DummyClassifier ----------
    print("\n=== DummyClassifier (baseline) ===")
    dummy = build_dummy().fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    results["Dummy"] = metrics(y_test, dummy_pred)
    print(results["Dummy"])

    # ---------- (п.2) TF-IDF + LogisticRegression ----------
    print("\n=== TF-IDF + LogisticRegression ===")
    logreg = train_logreg(X_train, y_train)
    logreg_pred = logreg.predict(X_test)
    results["LogReg"] = metrics(y_test, logreg_pred)
    print(results["LogReg"])

    # ---------- (п.3) Нейросеть LSTM ----------
    print("\n=== LSTM (PyTorch) ===")
    y_train_idx = [label2idx[l] for l in y_train]
    lstm, vocab, history = train_lstm(X_train, y_train_idx, len(labels))
    lstm_pred_idx = predict_lstm(lstm, vocab, X_test)
    lstm_pred = [labels[i] for i in lstm_pred_idx]
    results["LSTM"] = metrics(y_test, lstm_pred)
    print(results["LSTM"])

    # ---------- (п.4) Оценка: матрицы ошибок, ошибки, loss, сравнение ----------
    print("\n=== Матрицы ошибок и ошибочные предсказания ===")
    plot_confusion(y_test, logreg_pred, labels, "LogisticRegression", "cm_logreg.png")
    plot_confusion(y_test, lstm_pred, labels, "LSTM", "cm_lstm.png")
    print("Ошибочные предсказания LogisticRegression:")
    show_errors(X_test, y_test, logreg_pred, n=5)
    print("Ошибочные предсказания LSTM:")
    show_errors(X_test, y_test, lstm_pred, n=5)

    print("\nГрафик функции потерь LSTM по эпохам сохранён: reports/lstm_loss.png")
    plot_loss_curve(history)
    plot_comparison({k: results[k] for k in ("Dummy", "LogReg", "LSTM")})

    print("\n=== Итоговое сравнение (accuracy / macro-F1) ===")
    for name, m in results.items():
        print(f"  {name:8s}: acc={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}")

    # ---------- (п.5) Сохраняем модели + лучшую ----------
    # Обе модели сохраняем (для воспроизводимости), а «лучшую» фиксируем в best_model.json.
    save_logreg(logreg)
    save_lstm(lstm, vocab, labels)

    # Лучшая — по macro-F1 (учитывает все классы, а не только частые).
    best_type = "logreg" if results["LogReg"]["macro_f1"] >= results["LSTM"]["macro_f1"] else "lstm"
    majority_label = pd.Series(y_train).value_counts().index[0]
    best_info = {
        "model_type": best_type,
        "labels": labels,
        "majority_label": majority_label,
        "metrics": {k: results[k] for k in ("Dummy", "LogReg", "LSTM")},
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "best_model.json").write_text(
        json.dumps(best_info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nЛучшая модель по macro-F1: {best_type}")
    print("Сохранено: models/logreg_pipeline.joblib, models/lstm_model.pt, models/best_model.json")
    print("Готово. Дальше: uvicorn app:app --port 8000  и  pytest -q")


if __name__ == "__main__":
    main()
