"""Сводная картинка содержательного анализа данных (EDA).

Одна фигура reports/eda_overview.png:
  • панель «Общая информация» — всего записей, размер выборки, train/test,
    пропуски, распределение классов (числами);
  • визуализация 1 — распределение классов (столбики) + описание;
  • визуализация 2 — распределение длины текста (гистограмма) + описание.

Запуск:  python eda_overview.py
"""
from __future__ import annotations

import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

from config import REPORTS_DIR
from data_prep import REQUIRED_COLS, load_raw, prepare_dataset


def _fmt(n: int) -> str:
    """105542 -> '105 542'."""
    return f"{n:,}".replace(",", " ")


def build_overview() -> None:
    raw = load_raw()
    train_df, test_df, labels = prepare_dataset()
    full = pd.concat([train_df, test_df], ignore_index=True)

    total_raw = len(raw)
    after_filter = int(raw.dropna(subset=REQUIRED_COLS).shape[0])
    sample, n_train, n_test = len(full), len(train_df), len(test_df)
    miss = raw[REQUIRED_COLS].isna().sum()
    counts = full["garment_group_name"].value_counts()
    lengths = full["text"].str.split().str.len()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16, 10.5))
    fig.suptitle("Содержательный анализ данных — H&M", fontsize=22, fontweight="bold", y=0.98)
    gs = GridSpec(3, 2, height_ratios=[2.0, 3.4, 1.5], hspace=0.45, wspace=0.28,
                  left=0.05, right=0.96, top=0.90, bottom=0.04)

    # ---------- Панель «Общая информация» ----------
    ax_info = fig.add_subplot(gs[0, :])
    ax_info.axis("off")
    cls_lines = "   ".join(f"{c}: {n}" for c, n in counts.items())
    info = "\n".join([
        "ОБЩАЯ ИНФОРМАЦИЯ",
        f"  Всего записей в articles.csv: {_fmt(total_raw)}",
        f"  После фильтра (3 поля заполнены): {_fmt(after_filter)}",
        f"  Итоговая выборка (5 групп, ≤ 10 000): {_fmt(sample)}   [train {n_train} / test {n_test}]",
        f"  Пропуски: prod_name {int(miss['prod_name'])}, "
        f"detail_desc {int(miss['detail_desc'])}, garment_group_name {int(miss['garment_group_name'])}",
        f"  Классов (garment_group_name): {len(labels)}",
        f"  Распределение классов: {cls_lines}",
    ])
    ax_info.text(0.01, 0.95, info, va="top", ha="left", fontsize=13, family="monospace",
                 bbox=dict(boxstyle="round,pad=0.7", fc="#eef3fb", ec="#2563eb", lw=1.5))

    # ---------- Визуализация 1: распределение классов ----------
    ax1 = fig.add_subplot(gs[1, 0])
    order = counts.sort_values()
    colors = ["#2563eb"] * len(order)
    colors[-1] = "#dc2626"
    bars = ax1.barh(order.index, order.values, color=colors)
    total = int(order.values.sum())
    for b, v in zip(bars, order.values):
        ax1.text(v + total * 0.006, b.get_y() + b.get_height() / 2,
                 f"{v}  ({v / total * 100:.1f}%)", va="center", fontsize=11)
    ax1.set_title("Визуализация 1. Распределение классов", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Количество товаров")
    ax1.set_xlim(0, order.values.max() * 1.28)
    ax1.grid(axis="x", alpha=0.3)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    # ---------- Визуализация 2: длина текста ----------
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.hist(lengths, bins=40, color="#0ea5e9", edgecolor="white")
    med, mean = float(np.median(lengths)), float(np.mean(lengths))
    ax2.axvline(med, color="#dc2626", ls="--", lw=1.8, label=f"медиана {med:.0f}")
    ax2.axvline(mean, color="#16a34a", ls=":", lw=1.8, label=f"среднее {mean:.0f}")
    ax2.set_title("Визуализация 2. Длина текста (в словах)", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Число слов в prod_name + detail_desc")
    ax2.set_ylabel("Количество товаров")
    ax2.legend()
    ax2.grid(alpha=0.3)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    # ---------- Описания ----------
    ax_d1 = fig.add_subplot(gs[2, 0])
    ax_d1.axis("off")
    top_share = order.values.max() / total * 100
    d1 = textwrap.fill(
        f"Описание. Виден дисбаланс классов: самая частая группа даёт {top_share:.0f}% "
        f"выборки, остальные — заметно меньше. Поэтому качество сравниваем по macro-F1, "
        f"а не только по accuracy: accuracy при таком дисбалансе завышена и обманчива.",
        width=78)
    ax_d1.text(0.0, 0.95, d1, va="top", ha="left", fontsize=12,
               bbox=dict(boxstyle="round,pad=0.5", fc="#fff7ed", ec="#f59e0b", lw=1.2))

    ax_d2 = fig.add_subplot(gs[2, 1])
    ax_d2.axis("off")
    d2 = textwrap.fill(
        f"Описание. Большинство текстов — {int(lengths.quantile(0.25))}–"
        f"{int(lengths.quantile(0.75))} слов, медиана {med:.0f}. Это обосновывает "
        f"MAX_LEN = 64 для LSTM: почти все тексты помещаются без обрезки, а очень "
        f"длинные — усекаются.",
        width=78)
    ax_d2.text(0.0, 0.95, d2, va="top", ha="left", fontsize=12,
               bbox=dict(boxstyle="round,pad=0.5", fc="#ecfdf5", ec="#16a34a", lw=1.2))

    out = REPORTS_DIR / "eda_overview.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    build_overview()
