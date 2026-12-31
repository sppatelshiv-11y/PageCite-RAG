FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/model-cache OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false
WORKDIR /srv/pdfqa
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 pdfqa && useradd --uid 10001 --gid 10001 --create-home pdfqa \
    && mkdir -p /opt/model-cache /var/lib/pdfqa \
    && touch /var/lib/pdfqa/.keep \
    && chown -R pdfqa:pdfqa /opt/model-cache /var/lib/pdfqa /srv/pdfqa
COPY requirements.txt .
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu' \
    && python -m pip install -r requirements.txt
COPY --chown=pdfqa:pdfqa app app
COPY --chown=pdfqa:pdfqa alembic alembic
COPY --chown=pdfqa:pdfqa alembic.ini .
COPY --chown=pdfqa:pdfqa eval eval
COPY --chown=pdfqa:pdfqa tests tests
COPY --chown=pdfqa:pdfqa requirements-dev.txt .
USER pdfqa
ARG PRELOAD_MODELS=1
# The first build downloads the multilingual embedding and one translation model.
RUN if [ "$PRELOAD_MODELS" = "1" ]; then python -c "from app.services.embeddings import get_embedder; from app.services.translation import load_translator; print(len(get_embedder().embed(['warmup'])[0])); load_translator()"; fi
EXPOSE 8000
CMD ["sh", "-c", "python -m app.startup && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
