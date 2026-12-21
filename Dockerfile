# ============================================================
#  Docker-образ сервиса классификации товаров H&M (FastAPI)
#  База ubuntu:24.04 (glibc) — python:*-slim в этом окружении
#  оказался с повреждёнными слоями.
#  Образ «lean»: сервис отдаёт лучшую модель (LogReg), поэтому torch
#  не нужен — ставим только requirements-serve.txt.
#  Сборка:  docker build -t hm-service .
#  Запуск:  docker run -p 8087:8000 hm-service
# ============================================================
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# Python 3.12 + pip (в ubuntu:24.04 python3 = 3.12)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- Python-зависимости сервиса (кэшируемый слой) ---
COPY requirements-serve.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements-serve.txt

# --- Код и сохранённые модели (сервис работает без переобучения) ---
COPY . .

EXPOSE 8000

CMD ["python3", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
