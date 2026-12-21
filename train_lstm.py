"""Нейросеть LSTM на PyTorch  (Часть 1, п.3 «Нейросеть»).

ТЗ: токенизация текста → Embedding → LSTM → полносвязный слой на 5 классов.

Реализация:
  - tokenize   — простая токенизация (нижний регистр, слова/цифры);
  - build_vocab — словарь по обучающим текстам (min_freq);
  - encode      — тексты в матрицу id (усечение/паддинг до MAX_LEN);
  - LSTMClassifier — сама сеть;
  - train_lstm  — обучение нескольких эпох, история loss;
  - predict_lstm — предсказание классов;
  - save_lstm   — сохранение весов + словаря + меток.
"""
from __future__ import annotations

import re
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    BATCH_SIZE, EMB_DIM, EPOCHS, HIDDEN_DIM, LR, MAX_LEN, MIN_FREQ,
    MODELS_DIR, SEED,
)

PAD_ID, UNK_ID = 0, 1  # служебные индексы в словаре


def tokenize(text) -> list[str]:
    """Разбивает текст на токены (буквы/цифры, нижний регистр)."""
    return re.findall(r"[a-zа-я0-9]+", str(text).lower())


def build_vocab(texts, min_freq: int = MIN_FREQ) -> dict:
    """Строит словарь слово→id по обучающим текстам."""
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for word, freq in counter.most_common():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode(texts, vocab: dict, max_len: int = MAX_LEN) -> torch.Tensor:
    """Тексты → LongTensor формы (N, max_len) с паддингом нулями."""
    ids = torch.zeros(len(texts), max_len, dtype=torch.long)
    for i, t in enumerate(texts):
        for j, tok in enumerate(tokenize(t)[:max_len]):
            ids[i, j] = vocab.get(tok, UNK_ID)
    return ids


class LSTMClassifier(nn.Module):
    """Embedding → LSTM → Linear(num_classes).

    Над выходами LSTM делаем masked mean-pooling (усредняем только по
    реальным токенам, игнорируя PAD). Это устойчивее, чем «последнее скрытое
    состояние», которое для коротких текстов соответствует позиции после PAD.
    """

    def __init__(self, vocab_size: int, n_classes: int,
                 emb_dim: int = EMB_DIM, hidden: int = HIDDEN_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x):
        mask = (x != PAD_ID).float()                 # (N, L): 1 для реальных токенов
        out, _ = self.lstm(self.embedding(x))         # (N, L, H)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (out * mask.unsqueeze(-1)).sum(dim=1) / denom  # (N, H)
        return self.fc(pooled)                        # (N, C) — логиты


def train_lstm(train_texts, train_labels_idx, n_classes,
               epochs: int = EPOCHS, lr: float = LR):
    """Обучает LSTM. Возвращает (model, vocab, history_loss_by_epoch)."""
    torch.manual_seed(SEED)
    vocab = build_vocab(train_texts)
    X = encode(train_texts, vocab)
    y = torch.tensor(train_labels_idx, dtype=torch.long)

    model = LSTMClassifier(len(vocab), n_classes)
    loader = DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    for epoch in range(epochs):
        model.train()
        total_loss, total_n = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            total_n += len(xb)
        history.append(total_loss / total_n)
        print(f"  [LSTM] эпоха {epoch + 1}/{epochs}: loss = {history[-1]:.4f}")
    return model, vocab, history


@torch.no_grad()
def predict_lstm(model, vocab: dict, texts) -> list[int]:
    """Предсказывает индексы классов для списка текстов."""
    model.eval()
    logits = model(encode(texts, vocab))
    return logits.argmax(dim=1).tolist()


@torch.no_grad()
def predict_proba_lstm(model, vocab: dict, text: str) -> list[float]:
    """Вероятности классов (softmax) для одного текста — используется в API."""
    model.eval()
    logits = model(encode([text], vocab))
    return torch.softmax(logits, dim=1)[0].tolist()


def save_lstm(model, vocab: dict, labels: list[str], path=None):
    """Сохраняет веса сети + словарь + метки в один файл (п.5 «сохранить модель»)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (MODELS_DIR / "lstm_model.pt")
    torch.save({"state_dict": model.state_dict(),
                "vocab": vocab,
                "labels": labels}, path)
    return path


def load_lstm(path=None):
    """Загружает LSTM из файла (без переобучения). Возвращает (model, vocab, labels)."""
    path = path or (MODELS_DIR / "lstm_model.pt")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    vocab = ckpt["vocab"]
    labels = ckpt["labels"]
    model = LSTMClassifier(len(vocab), len(labels))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab, labels
