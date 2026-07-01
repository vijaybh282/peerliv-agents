FROM python:3.12-slim

WORKDIR /app

# Install shared package first
COPY shared /shared
COPY config /config
RUN pip install --no-cache-dir -e /shared

# Install agent dependencies
COPY health-nav/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/requirements.txt
RUN python -c "import importlib; importlib.import_module('datasets'); importlib.import_module('ragas'); importlib.import_module('langchain_community.chat_models.vertexai')"

# Copy agent source
COPY health-nav /app

# Non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
