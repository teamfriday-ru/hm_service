# H&M Product Group Classifier

Сервис классификации товаров H&M: по **названию** и **описанию** товара определяет его
группу (`garment_group_name`). Сравниваются классический ML (TF-IDF + LogisticRegression)
и нейросеть (LSTM на PyTorch); лучшая модель отдаётся через **FastAPI**.


---

## Структура проекта

```
hm_service/
├── config.py            # пути, константы, гиперпараметры
├── data_prep.py         # загрузка/фильтрация/выборка/сплит (Часть 1, п.1)
├── eda.py               # анализ данных + визуализации (Часть 1, п.1)
├── eda_overview.py      # сводная картинка EDA (инфо + 2 визуализации + описания)
├── train_classic.py     # DummyClassifier + TF-IDF/LogReg (Часть 1, п.2)
├── train_lstm.py        # нейросеть LSTM (Часть 1, п.3)
├── evaluate.py          # метрики, матрицы ошибок, ошибки, loss-кривая (Часть 1, п.4)
├── run_pipeline.py      # полный пайплайн части 1 (EDA→модели→оценка→сохранение)
├── predictor.py         # загрузка лучшей модели + predict() (Часть 1, п.5 / API)
├── bootstrap.py         # быстрая модель, если полный пайплайн не запускали
├── app.py               # FastAPI: GET /health, POST /predict (Часть 2)
├── conftest.py          # настройка pytest (sys.path + гарантия артефактов)
├── tests/
│   └── test_app.py      # 8 тестов pytest
├── models/              # создаётся при обучении (модели + best_model.json)
├── reports/             # создаётся при обучении (графики)
├── requirements.txt
└── README.md
```

Данные ожидаются в `../data/articles.csv`.

---

## Установка

```bash
cd hm_service
python -m venv .venv && . .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Обучение (Часть 1)

```bash
python run_pipeline.py
```

Скрипт последовательно выполняет:

1. **Данные**: оставляет записи с заполненными `prod_name`, `detail_desc`,
   `garment_group_name`; берёт 5 самых частых групп; выборку ≤ 10 000 товаров;
   объединяет название+описание в один текст; делит на train/test (`random_state=42`,
   стратификация).
2. **EDA**: размеры выборок, распределение классов, пропуски; сохраняет графики
   `reports/class_distribution.png`, `reports/text_length_distribution.png`,
   `reports/top_words.png`, а также сводную картинку `reports/eda_overview.png`
   (общая информация + 2 визуализации + описания).
3. **Модели**: `DummyClassifier` (baseline), `TF-IDF + LogisticRegression`,
   нейросеть `Embedding → LSTM → Linear`.
4. **Оценка**: accuracy и macro-F1 на одной тестовой выборке, матрицы ошибок
   (`reports/cm_logreg.png`, `reports/cm_lstm.png`), ≥3 ошибочных предсказания,
   кривая потерь LSTM (`reports/lstm_loss.png`), сравнение моделей
   (`reports/model_comparison.png`).
5. **Сохранение**: `models/logreg_pipeline.joblib`, `models/lstm_model.pt`,
   `models/best_model.json` (какая модель лучшая + метрики + метки).

> Если полный пайплайн не запускали, при первом `pytest`/запросе автоматически
> обучается быстрая модель (`bootstrap.py`), чтобы сервис работал сразу.

---

## Запуск сервиса (Часть 2)

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Эндпоинты

**GET /health** — проверка живости:

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

**POST /predict** — предсказание группы и вероятностей:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"prod_name":"Strap top","detail_desc":"Jersey top with narrow shoulder straps."}'
```

Пример ответа:

```json
{
  "group": "Jersey Basic",
  "probabilities": {
    "Jersey Fancy": 0.21,
    "Accessories": 0.05,
    "Jersey Basic": 0.58,
    "Knitwear": 0.10,
    "Under-, Nightwear": 0.06
  }
}
```

Пустой текст (`prod_name`/`detail_desc` пустые или отсутствуют) **не приводит к ошибке** —
возвращается самый частый класс и равномерные вероятности.

---

## Docker

Сервис собирается в образ и запускается одной командой. Образ «lean»: сервис
отдаёт лучшую модель (LogReg), поэтому ставится только sklearn-стек
(`requirements-serve.txt`, без torch/matplotlib) — образ лёгкий.

```bash
# сборка (из папки hm_service)
docker build -t hm-service .

# запуск на порту 8087 (внутри контейнера uvicorn слушает 8000)
docker run -d --name hm_service -p 8087:8000 hm-service

# проверка
curl http://localhost:8087/health
curl -X POST http://localhost:8087/predict \
  -H "Content-Type: application/json" \
  -d '{"prod_name":"Strap top","detail_desc":"Jersey top with narrow shoulder straps."}'
```

Базовый образ — `ubuntu:24.04` (glibc, Python 3.12). Модели (`models/`)
копируются в образ, поэтому предсказание работает без переобучения.

> Если лучшей моделью окажется LSTM — нужен torch; тогда соберите образ на
> `requirements.txt` вместо `requirements-serve.txt` (в Dockerfile замените файл).

## Тесты

```bash
pytest -q
```

8 тестов (12 проверок с учётом параметризации) покрывают: `/health`, `/predict`
(корректный ввод), пустой текст, запрос без полей, некорректный ввод (422),
параметризованный тест на нескольких текстах, сумму вероятностей и прямую
проверку функции `Predictor.predict`.

---

## Какая модель используется в сервисе и почему

Сервис использует **лучшую по macro-F1** модель; выбор фиксируется в
`models/best_model.json` (`model_type`), а `Predictor` загружает её автоматически.

- **TF-IDF + LogisticRegression** — лёгкая, быстрая, интерпретируемая, отдаёт
  калиброванные вероятности; для текстов на bag-of-words это очень сильный baseline.
- **LSTM** — учитывает порядок слов, но тяжелее и требует больше данных/времени
  на CPU.

На практике на этой задаче TF-IDF + LogisticRegression обычно не уступает LSTM по
macro-F1 при существенно меньшей стоимости инференса и обучения, поэтому по умолчанию
сервис выбирает её (если LSTM по macro-F1 окажется лучше — выбор автоматически
переключится на неё).

---