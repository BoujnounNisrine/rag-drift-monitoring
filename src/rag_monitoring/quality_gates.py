"""
Quality Gates d'une nouvelle version de l'index (chapitre 4 / TP4).

Une Quality Gate transforme une mesure en décision : Mesure + Seuil + Décision + Action.
Les seuils sont définis dans params.yaml AVANT d'évaluer le candidat.

    G1  Validation du corpus (data)   documents vides, métadonnées manquantes, doublons, versions
                                      remplacées encore présentes (« documents obsolètes »)
    G2  Seuils absolus                Recall@3 (retrieval), exactitude et faithfulness (génération) sur le
                                      jeu de référence annoté : retrieval et génération évalués séparément (TP3)
    G3  Non-régression                métrique_candidat ≥ métrique_champion − δ
    G4  Par thème                     exactitude minimale dans CHAQUE thème (pas seulement la moyenne)
    G5  Nouveaux cas                  exactitude sur les cas ajoutés au jeu de référence (ex. nouveau produit)
    G6  Latence estimée               p95 estimé sur le jeu de référence ≤ SLO

Un échec bloque la version (validation_status = failed). Une réussite ne suffit pas pour la
production : l'approbation humaine reste nécessaire (registre.promouvoir).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .rag import MiniRAG, clean_text
from .traces import simuler_latence

CHAMPS_OBLIGATOIRES = ("id", "theme", "title", "text", "version")


# ======================================================================= jeu de référence
QUESTIONS_PATH = Path(__file__).resolve().parents[2] / "data" / "evaluation" / "questions.yaml"


def jeu_de_reference(politique_v2: bool = False, avec_nouveau_produit: bool = False) -> list[dict]:
    """
    Jeu de non-régression annoté (« golden set »), lu dans data/evaluation/questions.yaml
    (versionné avec le corpus, comme questions.yaml du TP3) : 3 formulations par document et des
    questions hors périmètre (réponse attendue : abstention).
    Quand la politique de retour change, la RÉPONSE ATTENDUE change aussi (concept drift) :
    les cas « v1 » sont remplacés par les cas « v2 ».
    """
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = yaml.safe_load(f)
    garder = {"toutes", "v2" if politique_v2 else "v1"}
    return [{"question": q["question"], "attendu": q["attendu"], "theme": q["theme"], "nouveau": q["nouveau_produit"]}
            for q in questions
            if q["politique"] in garder and (avec_nouveau_produit or not q["nouveau_produit"])]


def faithfulness(reponse: str, contexte: str) -> float:
    """Faithfulness simplifiée (comme le TP3) : part des mots de la réponse présents dans le contexte
    récupéré. En production : RAGAS, DeepEval ou un juge LLM calibré sur des annotations humaines."""
    mots = set(clean_text(reponse.split("(Source")[0]).split())
    return len(mots & set(clean_text(contexte).split())) / len(mots) if mots else 1.0


def evaluer(rag: MiniRAG, cas: list[dict], params: dict, obsoletes: set[str]) -> dict:
    """Retrieval (Recall@3) et génération (exactitude, faithfulness, abstention) évalués séparément."""
    rng = np.random.default_rng(0)
    rows = []
    for c in cas:
        out = rag.answer(c["question"])
        contexte = " ".join(rag.get_document(i)["text"] for i in out.retrieved_ids)
        fid = faithfulness(out.answer, contexte) if out.has_source else None
        if c["attendu"] is None:
            correct, rappel = not out.has_source, True
        else:
            correct = out.has_source and out.top1_id == c["attendu"] and not (set(out.sources) & obsoletes)
            rappel = c["attendu"] in out.retrieved_ids[:3]
        lat = simuler_latence(out.tokens_contexte, out.tokens_reponse, params, rng)
        rows.append({**c, "correct": correct, "rappel": rappel, "latence": lat, "fidelite": fid})
    dans_perimetre = [r for r in rows if r["attendu"] is not None]
    par_theme = {}
    for r in dans_perimetre:
        par_theme.setdefault(r["theme"], []).append(r["correct"])
    nouveaux = [r["correct"] for r in rows if r["nouveau"]]
    anciens = [r for r in rows if not r["nouveau"]]
    return {
        "recall_at_3": float(np.mean([r["rappel"] for r in dans_perimetre if not r["nouveau"]])),
        "exactitude": float(np.mean([r["correct"] for r in anciens])),
        "faithfulness": float(np.mean([r["fidelite"] for r in rows if r["fidelite"] is not None])),
        "abstention_correcte": float(np.mean([r["correct"] for r in rows if r["attendu"] is None])),
        "exactitude_par_theme": {t: float(np.mean(v)) for t, v in sorted(par_theme.items())},
        "exactitude_nouveaux_cas": float(np.mean(nouveaux)) if nouveaux else None,
        "latence_p95_estimee": float(np.quantile([r["latence"] for r in rows], 0.95)),
        "n_cas": len(rows),
    }


# ======================================================================= gates
def valider_corpus(documents: list[dict]) -> list[str]:
    """G1 — validation structurelle du corpus. Renvoie la liste des problèmes bloquants."""
    problemes = []
    ids = [d.get("id") for d in documents]
    for d in documents:
        manquants = [c for c in CHAMPS_OBLIGATOIRES if not str(d.get(c, "")).strip()]
        if manquants:
            problemes.append(f"{d.get('id', '?')} : champ(s) manquant(s) ou vide(s) {manquants}")
    doublons = sorted({i for i in ids if ids.count(i) > 1})
    if doublons:
        problemes.append(f"identifiants en double : {doublons}")
    textes = [d.get("text", "").strip().lower() for d in documents if d.get("text", "").strip()]
    if len(textes) != len(set(textes)):
        problemes.append("textes en double")
    remplaces = {d["replaces"] for d in documents if d.get("replaces")}
    encore_la = sorted(remplaces & set(ids))
    if encore_la:
        problemes.append(f"versions remplacées encore indexées (obsolètes) : {encore_la}")
    return problemes


def executer_gates(documents: list[dict], top_k: int, params: dict, cas: list[dict],
                   metriques_champion: dict | None) -> dict:
    """Exécute G1 à G6 sur un index candidat. Renvoie {"passed": bool, "gates": [...], "metriques": {...}}."""
    q = params["quality_gates"]
    gates = []
    pb = valider_corpus(documents)
    gates.append({"gate": "G1 validation du corpus", "seuil": "0 problème bloquant",
                  "valeur": "; ".join(pb) or "OK", "ok": not pb})
    if any("champ" in x for x in pb):  # documents inutilisables : on n'évalue pas plus loin
        return {"passed": False, "gates": gates, "metriques": {}, "exactitude_par_theme": {}}

    rag = MiniRAG.from_params(documents, params, top_k=top_k)
    obsoletes = {d["replaces"] for d in documents if d.get("replaces")}
    m = evaluer(rag, cas, params, obsoletes)
    gates.append({"gate": "G2 Recall@3 minimal", "seuil": f"≥ {q['recall3_min']}",
                  "valeur": round(m["recall_at_3"], 3), "ok": m["recall_at_3"] >= q["recall3_min"]})
    gates.append({"gate": "G2 exactitude minimale", "seuil": f"≥ {q['exactitude_min']}",
                  "valeur": round(m["exactitude"], 3), "ok": m["exactitude"] >= q["exactitude_min"]})
    gates.append({"gate": "G2 faithfulness minimale", "seuil": f"≥ {q['faithfulness_min']}",
                  "valeur": round(m["faithfulness"], 3), "ok": m["faithfulness"] >= q["faithfulness_min"]})
    if metriques_champion:
        for k in ("recall_at_3", "exactitude"):
            seuil = metriques_champion[k] - q["non_regression_delta"]
            gates.append({"gate": f"G3 non-régression {k}", "seuil": f"≥ {seuil:.3f} (champion − δ)",
                          "valeur": round(m[k], 3), "ok": m[k] >= seuil})
    pire = min(m["exactitude_par_theme"], key=m["exactitude_par_theme"].get)
    gates.append({"gate": "G4 exactitude par thème", "seuil": f"≥ {q['exactitude_min_par_theme']} partout",
                  "valeur": f"min = {m['exactitude_par_theme'][pire]:.2f} ({pire})",
                  "ok": m["exactitude_par_theme"][pire] >= q["exactitude_min_par_theme"]})
    if m["exactitude_nouveaux_cas"] is not None:
        gates.append({"gate": "G5 nouveaux cas", "seuil": f"≥ {q['exactitude_min_nouveaux_cas']}",
                      "valeur": round(m["exactitude_nouveaux_cas"], 3),
                      "ok": m["exactitude_nouveaux_cas"] >= q["exactitude_min_nouveaux_cas"]})
    gates.append({"gate": "G6 latence p95 estimée", "seuil": f"≤ {params['slo']['latence_p95_ms']} ms",
                  "valeur": round(m["latence_p95_estimee"]),
                  "ok": m["latence_p95_estimee"] <= params["slo"]["latence_p95_ms"]})
    metriques = {"recall_at_3": m["recall_at_3"], "exactitude": m["exactitude"], "faithfulness": m["faithfulness"],
                 "abstention_correcte": m["abstention_correcte"],
                 "latence_p95_estimee": m["latence_p95_estimee"]}
    return {"passed": all(g["ok"] for g in gates), "gates": gates, "metriques": metriques,
            "exactitude_par_theme": m["exactitude_par_theme"]}
