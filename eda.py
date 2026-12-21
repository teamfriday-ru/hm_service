"""Краткий анализ данных + визуализации  (Часть 1, п.1).

ТЗ: «размер выборки, распределение классов, пропуски и минимум 2
содержательные визуализации».

Здесь печатаем статистику и сохраняем 3 графика в reports/:
  - class_distribution.png       — распределение классов (top-5);
  - text_length_distribution.png — распределение длины текста (в словах);
  - top_words.png                — самые частые слова.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # без интерактивного окна (сервер/ноутбук)
import matplotlib.pyplot as plt
import pandas as pd

from config import REPORTS_DIR


def run_eda(raw_df: pd.DataFrame, df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== Анализ данных ===")
    print("Размер исходной выборки:", raw_df.shape)
    print("Размер после фильтрации (top-5, <=10000):", df.shape)

    # Пропуски в исходных ключевых полях.
    print("\nПропуски в исходных данных:")
    print(raw_df[["prod_name", "detail_desc", "garment_group_name"]].isna().sum().to_string())

    # Распределение классов.
    counts = df["garment_group_name"].value_counts()
    print("\nРаспределение классов:")
    print(counts.to_string())

    # --- Визуализация 1: распределение классов --------------------------
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", ax=ax, color="steelblue")
    ax.set_title("Распределение классов (top-5 групп)")
    ax.set_xlabel("garment_group_name")
    ax.set_ylabel("Количество товаров")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "class_distribution.png", dpi=120)
    plt.close(fig)

    # --- Визуализация 2: длина текста (в словах) ------------------------
    lengths = df["text"].str.split().str.len()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(lengths, bins=40, color="darkorange")
    ax.set_title("Распределение длины текста (в словах)")
    ax.set_xlabel("Число слов в prod_name + detail_desc")
    ax.set_ylabel("Количество товаров")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "text_length_distribution.png", dpi=120)
    plt.close(fig)

    # --- Визуализация 3: самые частые слова ----------------------------
    from collections import Counter
    import re
    counter = Counter()
    for t in df["text"]:
        counter.update(re.findall(r"[a-zа-я0-9]+", str(t).lower()))
    top = counter.most_common(20)
    words = [w for w, _ in top][::-1]
    freqs = [c for _, c in top][::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(words, freqs, color="seagreen")
    ax.set_title("Топ-20 слов по частоте")
    ax.set_xlabel("Частота")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "top_words.png", dpi=120)
    plt.close(fig)

    print("\nСохранены графики в", REPORTS_DIR)
    print("  class_distribution.png, text_length_distribution.png, top_words.png")
