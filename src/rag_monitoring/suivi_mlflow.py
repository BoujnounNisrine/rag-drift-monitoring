"""
Traçabilité MLflow (TP1 à TP4) : lier paramètres, données, prompt, métriques et artefacts à un run.

    python run_all.py --mlflow        (serveur : mlflow server --host 127.0.0.1 --port 5000)

Ce qui est journalisé :
    - un run par politique simulée : tous les paramètres de params.yaml, l'empreinte des données
      (dvc_data_hash, comme au TP2), l'empreinte du prompt, les métriques hebdomadaires
      (step = numéro de semaine), et les artefacts (params.yaml, prompt, tableau de bord, rapports) ;
    - un run par version de l'index : paramètres, métriques des Quality Gates, tags
      (validation_status, approval_status), liste des documents.

Pourquoi logger params.yaml et le prompt alors qu'ils sont déjà dans Git (question du TP3) ?
Parce que le run MLflow doit être auto-suffisant : on retrouve la configuration exacte d'un
résultat sans avoir à identifier puis relire le bon commit.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from .config import PARAMS_PATH, PROMPT_PATH, ROOT, hash_fichier

METRIQUES_HEBDO = ["latence_p95_ms", "taux_transfert_humain", "part_reponses_obsoletes", "score_top1_moyen",
                   "taux_sans_doc_pertinent", "psi_themes", "distance_cosinus", "auc_classifieur", "taux_nouveaute",
                   "exactitude", "recall_at_3", "cout_par_tache_reussie_proxy_eur", "vt_exactitude"]


def dvc_data_hash(dvc_path: Path = ROOT / "data" / "raw.dvc") -> str:
    """Empreinte des données enregistrée par `dvc add data/raw` (comme get_dvc_hash du TP2).
    Sans DVC, on calcule l'empreinte des fichiers nous-mêmes."""
    try:
        meta = yaml.safe_load(Path(dvc_path).read_text())
        return meta["outs"][0].get("md5") or meta["outs"][0].get("hash")
    except Exception:
        import hashlib
        h = hashlib.md5(usedforsecurity=False)
        for f in sorted((ROOT / "data").rglob("*.yaml")):
            h.update(f.read_bytes())
        return "local-" + h.hexdigest()


def _aplatir(d: dict, prefixe: str = "") -> dict:
    out = {}
    for k, v in d.items():
        cle = f"{prefixe}{k}"
        out.update(_aplatir(v, cle + ".") if isinstance(v, dict) else {cle: v})
    return out


def journaliser(results: dict, artefacts: list[Path]) -> bool:  # pragma: no cover (MLflow facultatif)
    try:
        import mlflow
    except ImportError:
        return False
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("projet2-rag-monitoring")
    params = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))
    data_hash, prompt_hash = dvc_data_hash(), hash_fichier(PROMPT_PATH)

    for politique, res in results.items():
        with mlflow.start_run(run_name=f"simulation-{politique}"):
            mlflow.log_params({k: str(v)[:250] for k, v in _aplatir(params).items()})
            mlflow.log_params({"politique": politique, "dvc_data_hash": data_hash, "prompt_hash": prompt_hash})
            for row in res.hebdo.itertuples():
                mlflow.log_metrics({m: float(getattr(row, m)) for m in METRIQUES_HEBDO
                                    if getattr(row, m) == getattr(row, m)}, step=int(row.week))
            mlflow.set_tags({"recommandations": " ".join(res.hebdo["recommandation"]),
                             "index_champion_final": str(res.registre.aliases["champion"])})
            mlflow.log_artifact(str(PARAMS_PATH))
            mlflow.log_artifact(str(PROMPT_PATH), artifact_path="prompts")
            for a in artefacts:
                if Path(a).exists():
                    mlflow.log_artifact(str(a), artifact_path="rapports")

    reg = results["revue_humaine"].registre
    for v in reg.versions:
        with mlflow.start_run(run_name=f"index-v{v['version']}"):
            mlflow.log_params({"top_k": v["top_k"], "n_docs": v["n_docs"], "motif": v["motif"][:250],
                               "hash_documents": v["hash_documents"], "hash_prompt": v["hash_prompt"],
                               "retriever": v["retriever"]})
            mlflow.log_metrics({k: float(x) for k, x in (v["gates"] or {}).get("metriques", {}).items()})
            mlflow.set_tags({k: str(x) for k, x in v["tags"].items()})
            mlflow.log_dict({"doc_ids": v["doc_ids"]}, "documents.json")
    return True
