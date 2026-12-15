"""
API de serving du RAG (chapitre 5 / TP chapitre 5) : FastAPI + Uvicorn.

    GET  /health              le processus répond-il ? (liveness)
    GET  /ready               l'index est-il chargé ? 503 sinon (readiness)
    GET  /version             quelle version de l'index est servie ?
    POST /rag                 poser une question au RAG (réponse + sources + trace)
    GET  /monitoring/hebdo    indicateurs hebdomadaires calculés par run_all.py
    GET  /dashboard           tableau de bord HTML
    GET  /docs                documentation interactive (générée par FastAPI)

Lancement local (après `python run_all.py`, qui crée outputs/registre_index.json) :
    PYTHONPATH=src uvicorn app.main:app --host 0.0.0.0 --port 8000

Configuration par variables d'environnement (jamais en dur dans le code) :
    REGISTRE_PATH   chemin du registre des versions de l'index
    INDEX_ALIAS     alias de la version à servir (champion par défaut, candidate pour un test)
    TRACES_PATH     fichier JSONL où sont écrites les traces (questions anonymisées)
"""
from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag_monitoring.config import load_params
from rag_monitoring.rag import MiniRAG
from rag_monitoring.registre import RegistreIndex
from rag_monitoring.traces import masquer_donnees_personnelles

ROOT = Path(__file__).resolve().parents[1]
REGISTRE_PATH = Path(os.getenv("REGISTRE_PATH", ROOT / "outputs" / "registre_index.json"))
INDEX_ALIAS = os.getenv("INDEX_ALIAS", "champion")
TRACES_PATH = Path(os.getenv("TRACES_PATH", ROOT / "outputs" / "traces_api.jsonl"))
OUTPUTS = ROOT / "outputs"


def charger_index(registre_path: Path, alias: str):
    """Charge la version de l'index désignée par l'alias (comme models:/nom@alias dans MLflow)."""
    params = load_params(ROOT / "params.yaml")
    registre = RegistreIndex.charger(registre_path)
    version = registre.get_by_alias(alias)
    rag = MiniRAG.from_params(version["documents"], params, top_k=version["top_k"])
    return rag, version["version"], version["top_k"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- démarrage : l'index est chargé UNE fois, pas à chaque requête
    app.state.rag, app.state.index_version, app.state.top_k = charger_index(REGISTRE_PATH, INDEX_ALIAS)
    yield
    # --- arrêt
    app.state.rag = None


app = FastAPI(title="RAG support client — serving et monitoring", version="2.0.0", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["Comment suivre mon colis ?"])


class Reponse(BaseModel):
    id: str
    reponse: str
    sources: list[str]
    documents_recuperes: list[str]
    scores: list[float]
    transfert_humain: bool
    index_version: int
    latence_ms: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request, response: Response):
    rag = getattr(request.app.state, "rag", None)
    if rag is None:
        response.status_code = 503   # une sonde HTTP ne lit que le code, pas le contenu
    return {"ready": rag is not None}


@app.get("/version")
def version(request: Request):
    return {"index_version": getattr(request.app.state, "index_version", None),
            "alias": INDEX_ALIAS, "top_k": getattr(request.app.state, "top_k", None)}


def ecrire_trace(trace: dict) -> None:
    """Trace JSONL : la question est anonymisée AVANT écriture (RGPD)."""
    TRACES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TRACES_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")


@app.post("/rag", response_model=Reponse)
def rag_endpoint(q: Question, request: Request):   # def (calcul) et non async def
    rag = getattr(request.app.state, "rag", None)
    if rag is None:
        raise HTTPException(status_code=503, detail="Index non chargé")
    t0 = time.perf_counter()
    out = rag.answer(q.question)
    latence = (time.perf_counter() - t0) * 1000
    rid = uuid.uuid4().hex[:12]
    ecrire_trace({
        "id": rid, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "index_version": request.app.state.index_version, "top_k": rag.k,
        "question": masquer_donnees_personnelles(q.question),
        "tokens_question": out.tokens_question, "tokens_contexte": out.tokens_contexte,
        "tokens_reponse": out.tokens_reponse, "latence_ms": round(latence, 2),
        "transfert_humain": int(not out.has_source), "top1_doc": out.top1_id, "top1_score": out.top1_score,
        "sources": "|".join(out.sources),
    })
    return Reponse(id=rid, reponse=out.answer, sources=out.sources, documents_recuperes=out.retrieved_ids,
                   scores=out.retrieved_scores, transfert_humain=not out.has_source,
                   index_version=request.app.state.index_version, latence_ms=round(latence, 2))


@app.get("/monitoring/hebdo")
def monitoring_hebdo():
    path = OUTPUTS / "hebdo_revue_humaine.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Lancez d'abord python run_all.py")
    cols = ["week", "label", "index_version", "latence_p95_ms", "taux_transfert_humain",
            "part_reponses_obsoletes", "psi_themes", "taux_nouveaute", "exactitude", "recommandation"]
    df = pd.read_csv(path)[cols]
    return json.loads(df.to_json(orient="records"))


@app.get("/dashboard")
def dashboard():
    path = OUTPUTS / "dashboard.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Lancez d'abord python run_all.py")
    return FileResponse(path, media_type="text/html")
