"""
Base documentaire du support client (corpus du mini-RAG).

Chaque document est un dictionnaire :
    id      : identifiant unique (ex. "LIV-01")
    theme   : thème métier (livraison, retours, paiement, compte, garantie, abonnement, produit)
    title   : titre lisible, cité dans les réponses
    text    : contenu du document
    version : numéro de version (une politique peut être mise à jour)

Trois ensembles sont définis :
    BASE_DOCUMENTS        : corpus indexé au lancement (semaine 0)
    POLICY_UPDATE_DOCS    : nouvelle version d'une politique, publiée en cours de simulation
    NEW_PRODUCT_DOCS      : documentation du nouveau produit (VoltaWatch), rédigée par
                            l'équipe documentation uniquement APRÈS l'alerte (action corrective)

Les documents sont stockés dans data/raw/*.yaml : ce sont des DONNÉES, versionnées avec DVC
(TP2 / TP3), et non du code. hash_documents() donne leur empreinte, enregistrée dans le registre
et dans MLflow pour savoir « quels documents ont produit cette réponse ».
"""
import hashlib
import json
from pathlib import Path

import yaml

DATA_RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def charger_documents(nom: str) -> list[dict]:
    """Charge un fichier de documents de data/raw (versionné avec DVC, comme au TP3)."""
    with open(DATA_RAW / nom, encoding="utf-8") as f:
        return yaml.safe_load(f)


BASE_DOCUMENTS = charger_documents("corpus_base.yaml")
# Nouvelle version de la politique de retour (publiée en semaine 3). Elle REMPLACE RET-01.
POLICY_UPDATE_DOCS = charger_documents("politique_retour_v2.yaml")
# Documentation du nouveau produit, absente du corpus au lancement.
NEW_PRODUCT_DOCS = charger_documents("fiches_voltawatch.yaml")

THEMES = ["livraison", "retours", "paiement", "compte", "garantie", "abonnement"]


def all_known_documents():
    """Tous les documents existants (utile pour retrouver un titre ou un thème par id)."""
    return {d["id"]: d for d in BASE_DOCUMENTS + POLICY_UPDATE_DOCS + NEW_PRODUCT_DOCS}


def brouillon_documentation_voltawatch():
    """Première version des fiches VoltaWatch soumise par l'équipe documentation, avec deux
    défauts que la Quality Gate G1 doit bloquer : une fiche sans numéro de version et une fiche vide."""
    docs = [dict(d) for d in NEW_PRODUCT_DOCS]
    docs[2].pop("version")          # VW-03 : métadonnée manquante
    docs[3]["text"] = "  "          # VW-04 : contenu vide (export raté)
    return docs


def hash_documents(documents: list[dict]) -> str:
    """Empreinte MD5 d'un ensemble de documents (indépendante de l'ordre)."""
    contenu = json.dumps(sorted(documents, key=lambda d: d.get("id", "")), ensure_ascii=False, sort_keys=True)
    return hashlib.md5(contenu.encode("utf-8"), usedforsecurity=False).hexdigest()
