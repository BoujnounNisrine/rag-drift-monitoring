# Image de serving du RAG (chapitre 5). Construire APRÈS `python run_all.py`
# (le registre des versions de l'index doit exister) :
#   docker build -t rag-support:2.0.0 .
#   docker run --rm -p 8000:8000 rag-support:2.0.0
FROM python:3.11-slim

WORKDIR /app

# 1) Dépendances d'abord : cette couche reste en cache tant que requirements-api.txt ne change pas
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2) Code et configuration (changent plus souvent)
COPY params.yaml .
COPY data/raw/ ./data/raw/
COPY prompts/ ./prompts/
COPY src/ ./src/
COPY app/ ./app/

# 3) Artefacts : registre des versions de l'index (l'alias choisit la version servie)
COPY outputs/registre_index.json outputs/dashboard.html outputs/hebdo_revue_humaine.csv ./outputs/

ENV PYTHONPATH=/app/src \
    INDEX_ALIAS=champion \
    TRACES_PATH=/app/outputs/traces_api.jsonl

# Exécution sans droits administrateur
RUN useradd --create-home appuser && chown -R appuser /app/outputs
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
