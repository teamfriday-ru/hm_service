"""Загрузка и подготовка данных  (Часть 1, п.1 «Данные»).

Реализует требования ТЗ по данным:
  1. оставить записи с заполненными prod_name, detail_desc и garment_group_name;
  2. выбрать 5 наиболее частых групп;
  3. взять не более 10 000 товаров (стратифицированно — чтобы сохранить баланс);
  4. объединить prod_name и detail_desc в единый текстовый признак;
  5. разбить на train/test с фиксированным random_state.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA_PATH, MAX_SAMPLES, N_CLASSES, SEED, TEST_SIZE

# Поля, которые обязаны быть заполнены (по ТЗ).
REQUIRED_COLS = ["prod_name", "detail_desc", "garment_group_name"]


def combine_text(prod_name, detail_desc) -> str:
    """Склеивает название и описание в одну строку.

    Одна и та же функция используется и при обучении, и при предсказании,
    чтобы признаки совпадали.
    """
    return f"{str(prod_name)} {str(detail_desc)}".strip()


def load_raw() -> pd.DataFrame:
    """Читает исходный CSV (articles.csv)."""
    return pd.read_csv(DATA_PATH)


def prepare_dataset():
    """Готовит train/test.

    Возвращает:
        train_df, test_df : DataFrame с колонками prod_name, detail_desc,
                            garment_group_name, text
        labels            : список из 5 названий групп (порядок фиксирован)
    """
    df = load_raw()

    # (1) Оставляем только записи с заполненными ключевыми полями.
    df = df.dropna(subset=REQUIRED_COLS).copy()

    # (2) Определяем 5 самых частых групп и оставляем только их.
    labels = df["garment_group_name"].value_counts().head(N_CLASSES).index.tolist()
    df = df[df["garment_group_name"].isin(labels)].copy()

    # (3) Ограничиваем размер выборки <= MAX_SAMPLES.
    #     train_test_split со stratify даёт стратифицированную подвыборку
    #     нужного размера (классы сохраняют пропорции).
    if len(df) > MAX_SAMPLES:
        df, _ = train_test_split(
            df, train_size=MAX_SAMPLES,
            stratify=df["garment_group_name"], random_state=SEED,
        )

    # (4) Единый текстовый признак = название + описание.
    df["text"] = [combine_text(a, b) for a, b in zip(df["prod_name"], df["detail_desc"])]

    # (5) Train/test с фиксированным random_state и стратификацией.
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=SEED,
        stratify=df["garment_group_name"],
    )
    return train_df, test_df, labels


if __name__ == "__main__":
    # Небольшая самопроверка при прямом запуске.
    tr, te, labels = prepare_dataset()
    print("labels:", labels)
    print("train:", tr.shape, "| test:", te.shape)
    print(tr["garment_group_name"].value_counts())
