FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV OPENBLAS_NUM_THREADS=1
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1

COPY requirements-lock.txt .

RUN pip install --no-cache-dir -r requirements-lock.txt

COPY app.py charts.py prediction.py insights.py ./
COPY assets/ ./assets/
COPY data/processed/ ./data/processed/
COPY models/ ./models/

EXPOSE 8080

CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 4 --timeout 120 app:server"]
