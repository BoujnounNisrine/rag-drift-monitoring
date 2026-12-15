"""
Journalisation (logs / traces) du RAG — chapitre 7 « Collecte des données ».

Chaque question produit UNE ligne de trace, au même format que traces.csv du TP7 :
    id unique, horodatage, jour, versions (index, corpus, top_k),
    tokens_question, tokens_contexte, tokens_reponse, latence_ms, transfert_humain,
    + signaux propres au RAG : documents récupérés, scores, sources citées, document obsolète cité.

Bonnes pratiques appliquées :
    - anonymisation : e-mails et numéros de téléphone masqués AVANT écriture (RGPD) ;
    - versions du système dans chaque ligne : on peut relier un écart à un changement ;
    - la vérité terrain (colonnes vt_*) n'existe que dans la simulation : le monitoring ne la lit
      jamais, sauf via l'échantillon annoté (voir monitoring.echantillon_annote).
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from .rag import MiniRAG
from .traffic import theme_of

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
TEL_RE = re.compile(r"(?:\+33\s?|0)[1-9](?:[\s.-]?\d{2}){4}")


def masquer_donnees_personnelles(texte: str) -> str:
    """Remplace les e-mails et numéros de téléphone par des jetons (minimisation RGPD)."""
    return TEL_RE.sub("[TEL]", EMAIL_RE.sub("[EMAIL]", texte))


def simuler_latence(tokens_contexte: int, tokens_reponse: int, params: dict, rng) -> float:
    """
    Latence perçue par le client (chapitre 5) :
        base (embedding + recherche) + prefill (∝ tokens du contexte) + decode (∝ tokens générés),
    avec un bruit log-normal. Un contexte plus long allonge donc le délai avant la réponse.
    """
    lat = params["latence"]
    t = (lat["base_ms"] + lat["prefill_ms_par_token"] * tokens_contexte
         + lat["decode_ms_par_token"] * tokens_reponse)
    return float(t * rng.lognormal(0.0, lat["bruit_sigma"]))


def horodatage(date_debut: str, week: int, rng) -> datetime:
    """Instant aléatoire dans la semaine `week` (S0 commence à date_debut)."""
    start = datetime.combine(date.fromisoformat(date_debut), datetime.min.time())
    return start + timedelta(days=7 * week, seconds=int(rng.integers(0, 7 * 24 * 3600)))


def journaliser_semaine(rag: MiniRAG, requetes: pd.DataFrame, params: dict, index_version: int,
                        obsoletes: set[str], seed: int) -> pd.DataFrame:
    """Fait passer les requêtes dans le RAG et renvoie les traces de la semaine."""
    rng = np.random.default_rng(seed)
    debut = params["simulation"]["date_debut"]
    rows = []
    for rec in requetes.itertuples(index=False):
        out = rag.answer(rec.query)
        ts = horodatage(debut, rec.week, rng)
        cite_obsolete = any(s in obsoletes for s in out.sources)
        rows.append({
            # --- identification et versions
            "id": rec.query_id, "timestamp": ts.isoformat(timespec="seconds"),
            "jour": (ts.date() - date.fromisoformat(debut)).days, "semaine": rec.week,
            "index_version": index_version, "top_k": rag.k,
            # --- entrée (anonymisée) et tailles (comme traces.csv du TP7)
            "question": masquer_donnees_personnelles(rec.query),
            "tokens_question": out.tokens_question, "tokens_contexte": out.tokens_contexte,
            "tokens_reponse": out.tokens_reponse,
            "latence_ms": round(simuler_latence(out.tokens_contexte, out.tokens_reponse, params, rng), 1),
            "transfert_humain": int(not out.has_source),
            # --- signaux propres au RAG
            "top1_doc": out.top1_id, "top1_score": out.top1_score,
            "docs_recuperes": "|".join(out.retrieved_ids),
            "sources": "|".join(out.sources), "cite_obsolete": cite_obsolete,
            "theme_observe": theme_of(out.top1_id) if out.has_source else "sans_reponse",
            "reponse": out.answer,
            # --- vérité terrain (simulation uniquement)
            "vt_theme": rec.true_theme, "vt_doc": rec.true_doc,
            "vt_correct": bool(out.has_source and out.top1_id == rec.true_doc and not cite_obsolete),
            "vt_rang": (out.retrieved_ids.index(rec.true_doc) + 1) if rec.true_doc in out.retrieved_ids else 0,
        })
    return pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)
