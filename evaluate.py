"""Оценка и сравнение моделей  (Часть 1, п.4).

ТЗ: для LogisticRegression и LSTM посчитать accuracy и macro-F1 на одной
тестовой выборке, построить матрицу ошибок, сравнить результаты и показать
минимум 3 ошибочных предсказания. Для LSTM — график функции потерь по эпохам.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from config import REPORTS_DIR


def metrics(y_true, y_pred) -> dict:
    """Accuracy и macro-F1 (усреднение по классам, важно при дисбалансе)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def plot_confusion(y_true, y_pred, labels, title: str, filename: str) -> None:
    """Матрица ошибок (сохраняется в reports/)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истинно")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="black" if cm[i, j] < cm.max() / 2 else "white", fontsize=8)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / filename, dpi=120)
    plt.close(fig)


def show_errors(texts, y_true, y_pred, n: int = 5) -> list:
    """Печатает и возвращает до n ошибочных предсказаний (ТЗ: минимум 3)."""
    errors = [(t, a, b) for t, a, b in zip(texts, y_true, y_pred) if a != b]
    print(f"  всего ошибок: {len(errors)}; показываем {min(n, len(errors))}:")
    for i, (text, true_lbl, pred_lbl) in enumerate(errors[:n], 1):
        print(f"   {i}. TRUE={true_lbl!r} | PRED={pred_lbl!r} | {str(text)[:80]}...")
    return errors[:n]


def plot_loss_curve(history, filename: str = "lstm_loss.png") -> None:
    """График функции потерь LSTM по эпохам (ТЗ)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(history) + 1), history, marker="o", color="crimson")
    ax.set_title("LSTM: функция потерь по эпохам")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("CrossEntropy loss")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / filename, dpi=120)
    plt.close(fig)


def plot_comparison(results: dict, filename: str = "model_comparison.png") -> None:
    """Столбчатое сравнение accuracy/macro-F1 моделей."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    names = list(results.keys())
    accs = [results[n]["accuracy"] for n in names]
    f1s = [results[n]["macro_f1"] for n in names]
    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, accs, width, label="accuracy", color="steelblue")
    ax.bar(x + width / 2, f1s, width, label="macro-F1", color="darkorange")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1)
    ax.set_title("Сравнение моделей на тестовой выборке")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / filename, dpi=120)
    plt.close(fig)
