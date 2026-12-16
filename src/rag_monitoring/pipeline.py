"""
Boucle de simulation hebdomadaire et processus d'incident.

Chaque semaine :
    1. événements (changement fait par l'équipe, lancement d'un produit)
    2. déploiement des versions approuvées la semaine précédente
    3. trafic -> RAG -> traces (logs anonymisés)
    4. monitoring : SLI/SLO, santé, drift, échantillon annoté, coûts
    5. diagnostic : diagnose(signaux) -> alertes -> decide(alertes) -> recommandation
    6. REVUE HUMAINE (jamais d'action automatique) selon le processus du chapitre 8 :
         DÉTECTER -> CLASSER -> LIMITER -> ANALYSER -> CORRIGER -> DOCUMENTER
       La correction passe par le registre : version candidate -> Quality Gates -> approbation
       humaine -> alias champion (déployé la semaine suivante), retour arrière possible.

Deux politiques sont comparées sur le même trafic :
    "sans_revue"     : les alertes sont émises mais personne ne les traite ;
    "revue_humaine"  : chaque recommandation de revue est traitée par l'astreinte.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import config as C
from . import diagnostic as DG
from . import monitoring as M
from .corpus import BASE_DOCUMENTS, NEW_PRODUCT_DOCS, POLICY_UPDATE_DOCS, brouillon_documentation_voltawatch
from .quality_gates import executer_gates, jeu_de_reference
from .rag import MiniRAG, clean_text
from .registre import RegistreIndex
from .traces import journaliser_semaine
from .traffic import TrafficSimulator

POLITIQUES = ("revue_humaine", "sans_revue")


@dataclass
class Resultat:
    politique: str
    traces: pd.DataFrame
    hebdo: pd.DataFrame
    alertes: pd.DataFrame
    incidents: list[dict]
    registre: RegistreIndex
    reference: M.Reference = field(repr=False, default=None)


def generer_trafic(params: dict = C.P) -> dict[int, pd.DataFrame]:
    """Trafic généré UNE fois et rejoué à l'identique pour chaque politique."""
    s = params["simulation"]
    sim = TrafficSimulator(s["seed"], s["part_questions_avec_donnees_perso"])
    trafic, v2 = {}, False
    for spec in C.SCENARIO:
        v2 |= "reindexation_politique_v2" in spec["events"]
        trafic[spec["week"]] = sim.generate_week(spec["week"], s["requetes_par_semaine"], spec["mix"],
                                                 policy_v2_live=v2)
    return trafic


def _date_semaine(params: dict, week: int, jour: int = 0) -> str:
    return (date.fromisoformat(params["simulation"]["date_debut"]) + timedelta(days=7 * week + jour)).isoformat()


def _rag(version: dict, params: dict) -> MiniRAG:
    return MiniRAG.from_params(version["documents"], params, top_k=version["top_k"])


# =========================================================================== revue humaine
def _revue_changement(reg: RegistreIndex, week: int, params: dict) -> dict:
    """REVUE_CHANGEMENT : on compare la version en service à la précédente (« qu'est-ce qui a changé ? »)."""
    champ = reg.get_by_alias("champion")
    precedente = reg.get(champ["version"] - 1)
    ajoutes = sorted(set(champ["doc_ids"]) - set(precedente["doc_ids"]))
    remplaces = sorted({d["replaces"] for d in champ["documents"] if d.get("replaces")} & set(champ["doc_ids"]))
    analyse = (f"Index v{champ['version']} construit le {champ['date']} ({champ['motif']}). Écarts avec "
               f"v{precedente['version']} : top_k {precedente['top_k']} → {champ['top_k']} ; documents ajoutés "
               f"{ajoutes} ; versions remplacées toujours indexées {remplaces}. Le saut de latence et de "
               f"tokens_contexte commence à cette date ; les questions des clients n'ont pas changé.")
    docs = [d for d in champ["documents"] if d["id"] not in remplaces]
    v = reg.enregistrer(docs, precedente["top_k"], _date_semaine(params, week, 6), "astreinte",
                        f"Correctif INC-S{week} : retrait de {remplaces}, top_k remis à {precedente['top_k']}")
    return {"analyse": analyse, "candidats": [v],
            "limiter": ("Retour arrière vers v1 écarté : v1 ne contient que l'ancienne politique (réponse "
                        "fausse pour toutes les questions de retour). On prépare un correctif."),
            "reference_gates": precedente}


def _revue_donnees(reg: RegistreIndex, week: int, params: dict, termes: list, signaux: dict) -> dict:
    """REVUE_DONNEES : les clients parlent d'un sujet absent du corpus ; on le documente."""
    champ = reg.get_by_alias("champion")
    mots = [t for t, _ in termes]
    analyse = (f"Motifs de transfert renseignés par les conseillers : {signaux['part_hors_perimetre']:.0%} des "
               f"questions sont hors périmètre (comme d'habitude), {signaux['part_sujet_non_couvert']:.0%} portent sur "
               f"un sujet du domaine non couvert. Termes émergents dans les questions sans réponse : {', '.join(mots[:5])}. "
               "Aucun changement de configuration n'explique la hausse des transferts : drift exogène "
               "(nouveau sujet). Demande de documentation envoyée à l'équipe produit.")
    candidats = []
    # 1re soumission (brouillon défectueux), puis 2e soumission corrigée
    for brouillon, motif in [(brouillon_documentation_voltawatch(), "fiches VoltaWatch (1re soumission)"),
                             (NEW_PRODUCT_DOCS, "fiches VoltaWatch (2e soumission corrigée)")]:
        if not set(mots) & set(clean_text(" ".join(d["title"] + " " + d["text"] for d in NEW_PRODUCT_DOCS)).split()):
            break   # le diagnostic ne pointe pas vers ce sujet
        candidats.append(reg.enregistrer(champ["documents"] + brouillon, champ["top_k"],
                                         _date_semaine(params, week, 6), "equipe-doc", motif))
    return {"analyse": analyse, "candidats": candidats,
            "limiter": ("Mode dégradé : les questions sans réponse sont déjà transférées à un conseiller ; "
                        "message d'attente spécifique pour la VoltaWatch."),
            "reference_gates": champ}


def _traiter_revue(reg, week, reco, alertes, signaux, termes, params, metriques_par_version):
    """Processus d'incident complet. Renvoie (incident, version à déployer ou None)."""
    incident = {"id": f"INC-S{week}", "semaine_detection": week, "alertes": alertes,
                "recommandation": reco, "nature": DG.nature(reco),
                "gravite": "élevée" if (DG.TRANSFERTS_HAUTS in alertes or DG.DOCS_OBSOLETES in alertes) else "moyenne",
                "signaux": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in signaux.items()}}
    if reco == DG.REVUE_CHANGEMENT:
        cas = jeu_de_reference(politique_v2=week >= 3)
        r = _revue_changement(reg, week, params)
    elif reco == DG.REVUE_DONNEES:
        cas = jeu_de_reference(politique_v2=week >= 3, avec_nouveau_produit=True)
        r = _revue_donnees(reg, week, params, termes, signaux)
    else:
        incident.update({"analyse": "Revue sans action corrective identifiée.", "limiter": "—", "corriger": []})
        return incident, None
    incident.update({"analyse": r["analyse"], "limiter": r["limiter"], "corriger": []})
    deployer = None
    ref_metrics = metriques_par_version.get(r["reference_gates"]["version"])
    for v in r["candidats"]:
        reg.set_alias("candidate", v)
        res = executer_gates(reg.get(v)["documents"], reg.get(v)["top_k"], params, cas, ref_metrics)
        reg.get(v)["gates"] = res
        reg.set_tag(v, "validation_status", "passed" if res["passed"] else "failed")
        etape = {"version": v, "motif": reg.get(v)["motif"], "gates_ok": res["passed"],
                 "gates_en_echec": [g["gate"] + " : " + str(g["valeur"]) for g in res["gates"] if not g["ok"]]}
        if res["passed"]:
            reg.promouvoir(approuve_par="responsable-support")   # approbation humaine (simulée)
            metriques_par_version[v] = res["metriques"]
            etape["decision"] = f"approuvée -> champion, déployée en S{week + params['processus']['delai_correction_semaines']}"
            deployer = v
            incident["corriger"].append(etape)
            break
        etape["decision"] = "rejetée par les Quality Gates (renvoyée à l'auteur)"
        incident["corriger"].append(etape)
    return incident, deployer


# =========================================================================== simulation
def run_simulation(politique: str = "revue_humaine", trafic=None, params: dict = C.P,
                   verbose: bool = False) -> Resultat:
    if politique not in POLITIQUES:
        raise ValueError(f"politique inconnue : {politique}")
    trafic = trafic or generer_trafic(params)
    reg = RegistreIndex()
    v1 = reg.enregistrer(BASE_DOCUMENTS, params["rag"]["top_k"], _date_semaine(params, 0), "equipe-rag",
                         "Index initial")
    res_v1 = executer_gates(BASE_DOCUMENTS, params["rag"]["top_k"], params, jeu_de_reference(), None)
    reg.get(v1)["gates"] = res_v1
    reg.set_tag(v1, "validation_status", "passed" if res_v1["passed"] else "failed")
    reg.set_alias("candidate", v1)
    reg.promouvoir("responsable-support")
    metriques_par_version = {v1: res_v1["metriques"]}

    rag = _rag(reg.get_by_alias("champion"), params)
    obsoletes: set[str] = set()
    a_deployer: dict[int, int] = {}          # semaine -> version
    toutes_traces, hebdo, journal_alertes, incidents = [], [], [], []
    reference, burn_hist = None, []

    for spec in C.SCENARIO:
        week = spec["week"]
        changement = False

        # 1) Événements ---------------------------------------------------------
        if "reindexation_politique_v2" in spec["events"]:
            # Anti-pattern « promotion directe » (chapitre 4) : l'équipe reconstruit l'index et le met
            # en service sans Quality Gates ni approbation. La v1 de la politique n'est pas retirée.
            champ = reg.get_by_alias("champion")
            v = reg.enregistrer(champ["documents"] + POLICY_UPDATE_DOCS, C.TOP_K_APRES_REINDEXATION_S3,
                                _date_semaine(params, week), "equipe-rag",
                                "Publication politique de retour v2 + top_k 3→6")
            reg.set_tag(v, "validation_status", "non évaluée")
            reg.set_tag(v, "approval_status", "promotion directe (sans revue)")
            reg.set_alias("champion", v)
            rag, changement = _rag(reg.get(v), params), True
            obsoletes |= {d["replaces"] for d in POLICY_UPDATE_DOCS}

        # 2) Déploiement des versions approuvées --------------------------------
        if week in a_deployer:
            rag, changement = _rag(reg.get(a_deployer[week]), params), True

        # 3) Trafic -> RAG -> traces ---------------------------------------------
        t = journaliser_semaine(rag, trafic[week], params, reg.aliases["champion"], obsoletes,
                                seed=params["simulation"]["seed"] + 100 * week)
        t["label"] = spec["label"]
        toutes_traces.append(t)
        if reference is None:
            reference = M.Reference(t, params, week)

        # 4) Monitoring -----------------------------------------------------------
        sys_ = M.indicateurs_systeme(t, params)
        perim = M.indicateurs_perimetre(t)
        sante = M.indicateurs_sante(t)
        ech = M.echantillon_annote(t, params["simulation"]["taille_echantillon_annote"], seed=week)
        ev = M.indicateurs_evaluation(ech)
        fin = M.indicateurs_finops(t, params, ev["exactitude"])
        termes = M.termes_emergents(reference.traces, t)
        burn_hist.append(sys_["burn_rate_transfert"])
        burn_lent = float(np.mean(burn_hist[-2:]))

        # 5) Diagnostic -------------------------------------------------------------
        if week == reference.semaine:
            drift = {k: float("nan") for k in M.indicateurs_drift(reference, t, params)}
            alertes, reco, signaux = [], DG.AUCUNE_ACTION, {}
        else:
            drift = M.indicateurs_drift(reference, t, params)
            signaux = DG.construire_signaux(drift, sys_, sante, reference.sante, changement, params)
            signaux.update({k: perim[k] for k in ("part_hors_perimetre", "part_sujet_non_couvert")})
            alertes = DG.diagnose(signaux, params)
            reco = DG.decide(alertes)

        # 6) Revue humaine -----------------------------------------------------------
        incident = None
        if politique == "revue_humaine" and reco not in (DG.AUCUNE_ACTION, DG.SURVEILLER):
            incident, deployer = _traiter_revue(reg, week, reco, alertes, signaux, termes, params,
                                                metriques_par_version)
            if deployer:
                a_deployer[week + params["processus"]["delai_correction_semaines"]] = deployer
            incidents.append(incident)

        hebdo.append({
            "week": week, "label": spec["label"], "reference_week": reference.semaine,
            "index_version": int(t["index_version"].iloc[0]),
            "top_k": rag.k, "n_docs_index": len(rag.documents), "changement_recent": changement,
            **sys_, "burn_rate_transfert_2sem": burn_lent, **perim, **sante, **drift, **ev, **fin,
            **M.qualite_reelle(t),
            "alertes": ", ".join(alertes), "recommandation": reco, "nature": DG.nature(reco),
            "termes_emergents": ", ".join(w for w, _ in termes[:3]),
            "incident": incident["id"] if incident else "",
        })
        journal_alertes += [{"week": week, "alerte": a, "recommandation": reco} for a in alertes]

        # 7) Nouvelle référence après une correction validée ---------------------------
        if (politique == "revue_humaine" and params["processus"]["nouvelle_reference_apres_correction"]
                and week in a_deployer and reco in (DG.AUCUNE_ACTION, DG.SURVEILLER)):
            reference = M.Reference(t, params, week)
            hebdo[-1]["nouvelle_reference"] = True

        if verbose:
            print(f"[{politique}] {spec['label']:<32} {reco:<16} {alertes}")

    for inc in incidents:   # résultat mesuré après correction
        dep = [e for e in inc.get("corriger", []) if e["gates_ok"]]
        if dep:
            w_dep = inc["semaine_detection"] + params["processus"]["delai_correction_semaines"]
            row = next(h for h in hebdo if h["week"] == w_dep)
            inc["resultat"] = {"semaine": w_dep, "recommandation": row["recommandation"],
                               "taux_transfert_humain": round(row["taux_transfert_humain"], 3),
                               "latence_p95_ms": round(row["latence_p95_ms"]),
                               "part_reponses_obsoletes": round(row["part_reponses_obsoletes"], 3)}

    return Resultat(politique, pd.concat(toutes_traces, ignore_index=True), pd.DataFrame(hebdo),
                    pd.DataFrame(journal_alertes), incidents, reg, reference)


# =========================================================================== analyses
def rejouer_semaine(res: Resultat, trafic: dict, week: int, version: int, params: dict = C.P) -> pd.DataFrame:
    """Rejoue exactement le trafic d'une semaine avec une autre version de l'index (avant / après)."""
    obsoletes = {d["replaces"] for d in POLICY_UPDATE_DOCS}
    return journaliser_semaine(_rag(res.registre.get(version), params), trafic[week], params, version,
                               obsoletes, seed=params["simulation"]["seed"] + 100 * week)


def evaluer_alertes(res: Resultat, tolerance: float = 0.05) -> pd.DataFrame:
    """
    Validation du monitoring avec la vérité terrain complète (possible seulement en simulation).
    Dégradation réelle = exactitude < référence − 5 points, OU > 2 % de réponses obsolètes,
    OU SLO de latence violé.
    """
    h = res.hebdo
    ref_q = h.iloc[0]["vt_exactitude"]
    w = h[h["week"] > 0].copy()
    w["degradation_reelle"] = ((w["vt_exactitude"] < ref_q - tolerance) | (w["part_reponses_obsoletes"] > 0.02)
                               | (w["latence_p95_ms"] > C.P["slo"]["latence_p95_ms"]))
    w["revue_demandee"] = ~w["recommandation"].isin([DG.AUCUNE_ACTION, DG.SURVEILLER])
    w["verdict"] = np.select(
        [w.revue_demandee & w.degradation_reelle, w.revue_demandee, w.degradation_reelle],
        ["vraie alerte", "fausse alerte", "dégradation manquée"], "RAS (correct)")
    w.insert(0, "politique", res.politique)
    return w[["politique", "week", "label", "vt_exactitude", "part_reponses_obsoletes", "latence_p95_ms",
              "degradation_reelle", "recommandation", "verdict"]]
