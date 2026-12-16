FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app

# Dependencies first: this layer is rebuilt only when the requirements change.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY configs configs
COPY src src

RUN useradd --no-create-home --uid 10001 nids
USER nids

EXPOSE 8000
HEALTHCHECK --start-period=20s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

# The model is not in the image. Mount it: -v "$(pwd)/models:/app/models:ro"
CMD ["uvicorn", "nids.api:app", "--host", "0.0.0.0", "--port", "8000"]
