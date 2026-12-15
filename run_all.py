"""
Point d'entrée unique : relance toute l'expérience et régénère tous les résultats.

    python run_all.py            # simulation + monitoring + revues + tableau de bord
    python run_all.py --mlflow   # idem + traçabilité MLflow (TP3) : paramètres, empreintes, métriques, artefacts
    python run_all.py --valider  # valider seulement les données (stage « validate » du pipeline DVC)
    dvc repro                    # tout le pipeline DVC (dvc.yaml), comme aux TP2 / TP3

Sorties (dossier outputs/) :
    traces_<politique>.csv         une ligne par question (format traces.csv du TP7, données personnelles masquées)
    hebdo_<politique>.csv          indicateurs hebdomadaires (SLI, santé, drift, évaluation, coûts, diagnostic)
    historique_index_<politique>.csv   versions de l'index (comme historique_index.csv du TP7)
    metrics.json                   métriques de synthèse (lues par `dvc metrics show` / `dvc exp show`)
    incidents_revue_humaine.json   revues : détecter, classer, limiter, analyser, corriger, documenter
    registre_index.json            registre des versions (alias champion utilisé par l'API)
    evaluation_alertes.csv         alertes vs dégradation réelle (validation du monitoring)
    rejeu_S4.csv                   même trafic, index avant / après correction
    fig_*.png, dashboard.html      graphiques et tableau de bord
Et docs/incidents/INC-*.md : un rapport par incident.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import pandas as pd  # noqa: E402

from rag_monitoring import config as C  # noqa: E402
from rag_monitoring.dashboard import make_figures, write_html  # noqa: E402
from rag_monitoring.monitoring import indicateurs_sante, indicateurs_systeme, qualite_reelle  # noqa: E402
from rag_monitoring.pipeline import (  # noqa: E402
    POLITIQUES,
    evaluer_alertes,
    generer_trafic,
    rejouer_semaine,
    run_simulation,
)
from rag_monitoring.suivi_mlflow import dvc_data_hash, journaliser  # noqa: E402

OUT = ROOT / "outputs"
DOCS_INC = ROOT / "docs" / "incidents"


def resume_semaine(t: pd.DataFrame) -> dict:
    return {**indicateurs_systeme(t, C.P), **indicateurs_sante(t), **qualite_reelle(t)}


def rapport_incident(inc: dict, reg) -> str:
    etapes = "\n".join(
        f"| v{e['version']} | {e['motif']} | {'oui' if e['gates_ok'] else 'non'} | "
        f"{'; '.join(e['gates_en_echec']) or '—'} | {e['decision']} |" for e in inc["corriger"])
    gates = ""
    for e in inc["corriger"]:
        g = reg.get(e["version"])["gates"]
        gates += f"\n**Quality Gates de la version v{e['version']}**\n\n| Gate | Seuil | Valeur | Résultat |\n|---|---|---|---|\n"
        gates += "\n".join(f"| {x['gate']} | {x['seuil']} | {x['valeur']} | {'✓' if x['ok'] else '✗'} |" for x in g["gates"]) + "\n"
    r = inc.get("resultat", {})
    signaux = "\n".join(f"| {k} | {v} |" for k, v in inc["signaux"].items())
    return f"""# {inc['id']} — {inc['recommandation']}

_Rapport généré automatiquement par `run_all.py` à partir du journal de revue._

| Étape | Contenu |
|---|---|
| **Détecter** | semaine S{inc['semaine_detection']} · alertes : {', '.join(inc['alertes'])} |
| **Classer** | {inc['nature']} · gravité {inc['gravite']} |
| **Limiter** | {inc['limiter']} |
| **Analyser** | {inc['analyse']} |
| **Corriger** | voir tableau ci-dessous |
| **Résultat** | S{r.get('semaine', '?')} : transferts {r.get('taux_transfert_humain', float('nan')):.0%}, latence p95 {r.get('latence_p95_ms', '?')} ms, réponses obsolètes {r.get('part_reponses_obsoletes', float('nan')):.0%}, recommandation {r.get('recommandation', '?')} |

## Signaux au moment de l'alerte

| Signal | Valeur |
|---|---|
{signaux}

## Corrections proposées

| Version | Motif | Gates OK | Gates en échec | Décision |
|---|---|---|---|---|
{etapes}
{gates}
## Décision humaine

L'alerte n'a déclenché aucune action automatique. L'astreinte a mené l'analyse ; la version corrigée
n'a été promue `champion` qu'après passage des Quality Gates et approbation du responsable support.
Retour arrière possible vers la version précédente approuvée (`RegistreIndex.rollback`).
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow", action="store_true", help="journaliser la simulation et l'index dans MLflow")
    parser.add_argument("--valider", action="store_true", help="valider uniquement les données (stage DVC validate)")
    args = parser.parse_args()
    if args.valider:
        from rag_monitoring.valider_donnees import main as valider
        sys.exit(valider())
    OUT.mkdir(exist_ok=True)
    DOCS_INC.mkdir(parents=True, exist_ok=True)

    trafic = generer_trafic(C.P)
    results = {pol: run_simulation(pol, trafic, C.P, verbose=True) for pol in POLITIQUES}

    for pol, res in results.items():
        res.traces.to_csv(OUT / f"traces_{pol}.csv", index=False)
        res.hebdo.to_csv(OUT / f"hebdo_{pol}.csv", index=False)
        res.registre.historique_index().to_csv(OUT / f"historique_index_{pol}.csv", index=False)
    rh = results["revue_humaine"]
    rh.registre.sauvegarder(OUT / "registre_index.json")
    (OUT / "incidents_revue_humaine.json").write_text(json.dumps(rh.incidents, ensure_ascii=False, indent=1,
                                                                 default=str), encoding="utf-8")
    for inc in rh.incidents:
        (DOCS_INC / f"{inc['id']}.md").write_text(rapport_incident(inc, rh.registre), encoding="utf-8")

    evaluation = pd.concat([evaluer_alertes(r) for r in results.values()])
    evaluation.to_csv(OUT / "evaluation_alertes.csv", index=False)

    # Rejeu : trafic de S4 servi par l'index en production (v3), puis par l'index corrigé (champion final)
    v_avant = int(rh.hebdo.loc[rh.hebdo.week == 4, "index_version"].iloc[0])
    v_apres = rh.registre.aliases["champion"]
    avant = resume_semaine(rejouer_semaine(rh, trafic, 4, v_avant))
    apres = resume_semaine(rejouer_semaine(rh, trafic, 4, v_apres))
    pd.DataFrame({"avant": avant, "apres": apres}).to_csv(OUT / "rejeu_S4.csv")
    rejeu = {"avant": avant, "apres": apres,
             "titre": f"Rejeu du trafic de S4 : index v{v_avant} (en service) puis v{v_apres} (corrigé, approuvé)"}

    figs = make_figures(results, rejeu, OUT)
    page = write_html(results, figs, rejeu, OUT / "dashboard.html")

    # Métriques de synthèse pour DVC (dvc metrics show / dvc exp show)
    h, sr = rh.hebdo, results["sans_revue"].hebdo
    metrics = {
        "dvc_data_hash": dvc_data_hash(),
        "revue_humaine": {"vraies_alertes": int((evaluation.query("politique == 'revue_humaine'").verdict == "vraie alerte").sum()),
                          "fausses_alertes": int((evaluation.query("politique == 'revue_humaine'").verdict == "fausse alerte").sum()),
                          "degradations_manquees": int((evaluation.query("politique == 'revue_humaine'").verdict == "dégradation manquée").sum()),
                          "exactitude_reelle_S7": round(float(h.iloc[-1].vt_exactitude), 4),
                          "taux_transfert_S7": round(float(h.iloc[-1].taux_transfert_humain), 4),
                          "latence_p95_S7_ms": round(float(h.iloc[-1].latence_p95_ms), 1),
                          "index_champion": int(rh.registre.aliases["champion"])},
        "sans_revue": {"exactitude_reelle_S7": round(float(sr.iloc[-1].vt_exactitude), 4),
                       "taux_transfert_S7": round(float(sr.iloc[-1].taux_transfert_humain), 4)},
        "rejeu_S4": {"exactitude_avant": round(avant["vt_exactitude"], 4), "exactitude_apres": round(apres["vt_exactitude"], 4)},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.mlflow:
        artefacts = [page, OUT / "hebdo_revue_humaine.csv", OUT / "registre_index.json", OUT / "metrics.json",
                     *sorted(DOCS_INC.glob("INC-*.md"))]
        print("MLflow :", "runs journalisés" if journaliser(results, artefacts) else "mlflow non installé")

    pd.set_option("display.width", 200)
    print("\n=== Évaluation des alertes ===")
    print(evaluation[["politique", "label", "recommandation", "verdict"]].to_string(index=False))
    print(f"\n=== Rejeu S4 : v{v_avant} -> v{v_apres} ===")
    for k in ["taux_transfert_humain", "taux_sans_doc_pertinent", "vt_exactitude"]:
        print(f"{k:<26} {avant[k]:6.1%} -> {apres[k]:6.1%}")
    print(f"\nTableau de bord : {page}")


if __name__ == "__main__":
    main()
