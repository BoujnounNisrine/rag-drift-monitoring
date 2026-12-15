"""
Stage « validate » du pipeline DVC (comme src/data/validate.py du TP2).

Vérifie, avant toute simulation, que les données versionnées sont utilisables :
    - data/raw/*.yaml : schéma des documents, identifiants uniques, textes non vides,
      la nouvelle politique remplace bien un document existant ;
    - data/evaluation/questions.yaml : chaque réponse attendue existe dans le corpus ;
    - prompts/assistant_support.txt : contient les variables {contexte} et {question}.

    python -m rag_monitoring.valider_donnees      (code de sortie 1 en cas d'erreur)
"""
from __future__ import annotations

import sys

import yaml

from .config import PROMPT_PATH, charger_prompt
from .corpus import BASE_DOCUMENTS, NEW_PRODUCT_DOCS, POLICY_UPDATE_DOCS
from .quality_gates import QUESTIONS_PATH, valider_corpus


def valider() -> list[str]:
    erreurs = []
    for nom, docs in [("corpus_base", BASE_DOCUMENTS), ("politique_retour_v2", POLICY_UPDATE_DOCS),
                      ("fiches_voltawatch", NEW_PRODUCT_DOCS)]:
        erreurs += [f"{nom} : {p}" for p in valider_corpus(docs)]
    ids = {d["id"] for d in BASE_DOCUMENTS + POLICY_UPDATE_DOCS + NEW_PRODUCT_DOCS}
    for d in POLICY_UPDATE_DOCS:
        if d.get("replaces") not in ids:
            erreurs.append(f"{d['id']} remplace un document inconnu : {d.get('replaces')}")
    if len(BASE_DOCUMENTS) < 10:
        erreurs.append("corpus trop petit")

    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = yaml.safe_load(f)
    for q in questions:
        if q["attendu"] is not None and q["attendu"] not in ids:
            erreurs.append(f"questions.yaml : réponse attendue inconnue {q['attendu']} ({q['question']})")
        if q["politique"] not in {"toutes", "v1", "v2"}:
            erreurs.append(f"questions.yaml : politique invalide {q['politique']}")
    if not any(q["attendu"] is None for q in questions):
        erreurs.append("questions.yaml : aucun cas d'abstention (question hors périmètre)")

    prompt = charger_prompt()
    for var in ("{contexte}", "{question}"):
        if var not in prompt:
            erreurs.append(f"{PROMPT_PATH.name} : variable {var} absente")
    return erreurs


def main() -> int:
    erreurs = valider()
    if erreurs:
        print("ERREUR de validation des données :")
        for e in erreurs:
            print(" -", e)
        return 1
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        n_q = len(yaml.safe_load(f))
    print(f"Validation OK - {len(BASE_DOCUMENTS)} documents initiaux, {len(POLICY_UPDATE_DOCS)} mise(s) à jour, "
          f"{len(NEW_PRODUCT_DOCS)} fiches produit, {n_q} questions annotées")
    return 0


if __name__ == "__main__":
    sys.exit(main())
