# Imagem leve para inferencia em producao (CPU-first)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Dependencia minima para healthcheck HTTP
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Instala PyTorch CPU-only e dependencias estritas da API (sem peso de treino/CUDA)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir fastapi uvicorn pydantic

# Copia apenas codigo de inferencia, checkpoint congelado e metricas para exibicao
COPY app.py modelo.py tokenizador.py ./
COPY models/minigpt_biblico.pt ./models/minigpt_biblico.pt
COPY models/metricas_baseline.json ./models/metricas_baseline.json
COPY models/metricas_treino.json ./models/metricas_treino.json
COPY graficos/curva_loss.png ./graficos/curva_loss.png

# Usuario nao-root para seguranca em producao
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
