FROM python:3.14.4-slim

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src ./src
COPY config ./config
COPY data/processed/15_bitext_support.parquet ./data/processed/15_bitext_support.parquet
RUN python -m pip install --no-cache-dir --no-deps .

RUN support-train

EXPOSE 8888
CMD ["uvicorn", "support_copilot.api:app", "--host", "0.0.0.0", "--port", "8888"]