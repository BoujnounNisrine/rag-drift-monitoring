"""
Diagnostic automatique (TP7 « Drift ou changement ? », partie 4.2).

    signaux  --diagnose-->  alertes  --decide-->  recommandation  -->  REVUE HUMAINE

Règles du cours :
    - un drift (exogène : les clients changent) ne se répare pas comme un changement
      (endogène : l'équipe a modifié le système) ; on commence par « qu'est-ce qui a changé ? » ;
    - CHANGEMENT_RECENT avec LATENCE_HAUTE ⇒ REVUE_CHANGEMENT (règle imposée du TP7) ;
    - drift ≠ dégradation : un drift sans dégradation se surveille, il ne se corrige pas ;
    - une alerte ne lance JAMAIS d'action automatique : elle déclenche une revue par un humain.
"""
from __future__ import annotations

# Alertes possibles
DRIFT_DONNEES = "DRIFT_DONNEES"            # statistiques simples des questions (PSI, KS)
DRIFT_EMBEDDINGS = "DRIFT_EMBEDDINGS"      # sujets des questions (distance, AUC, nouveauté)
CHANGEMENT_RECENT = "CHANGEMENT_RECENT"    # l'index ou sa configuration a été modifié cette semaine
LATENCE_HAUTE = "LATENCE_HAUTE"            # SLO de latence violé
TRANSFERTS_HAUTS = "TRANSFERTS_HAUTS"      # SLO de transfert vers un humain violé
RECUPERATION_DEGRADEE = "RECUPERATION_DEGRADEE"  # score top-1 en baisse, documents peu pertinents
DOCS_OBSOLETES = "DOCS_OBSOLETES"          # des réponses citent une version remplacée

# Recommandations possibles
AUCUNE_ACTION = "AUCUNE_ACTION"
SURVEILLER = "SURVEILLER"                  # drift sans dégradation
REVUE_CHANGEMENT = "REVUE_CHANGEMENT"      # regarder d'abord ce qui a changé (rollback possible)
REVUE_DONNEES = "REVUE_DONNEES"            # les clients ont changé : compléter le corpus
REVUE_CORPUS = "REVUE_CORPUS"              # contenu du corpus à corriger (versions)
REVUE_SERVICE = "REVUE_SERVICE"            # problème de service sans cause identifiée


def construire_signaux(drift: dict, systeme: dict, sante: dict, ref_sante: dict,
                       changement_recent: bool, params: dict) -> dict:
    """Rassemble les mesures de la semaine dont le diagnostic a besoin."""
    return {
        "psi_tokens_question": drift["psi_tokens_question"], "psi_themes": drift["psi_themes"],
        "distance_cosinus": drift["distance_cosinus"], "bruit_distance_p99": drift["bruit_distance_p99"],
        "auc_classifieur": drift["auc_classifieur"], "taux_nouveaute": drift["taux_nouveaute"],
        "psi_tokens_contexte": drift["psi_tokens_contexte"],
        "changement_recent": changement_recent,
        "latence_p95_ms": systeme["latence_p95_ms"],
        "taux_transfert_humain": systeme["taux_transfert_humain"],
        "baisse_score_top1": 1 - sante["score_top1_moyen"] / ref_sante["score_top1_moyen"],
        "taux_sans_doc_pertinent": sante["taux_sans_doc_pertinent"],
        "part_reponses_obsoletes": sante["part_reponses_obsoletes"],
    }


def diagnose(signaux: dict, params: dict) -> list[str]:
    """Retourne la liste des alertes de la semaine."""
    d, slo, s = params["drift"], params["slo"], params["sante"]
    alertes = []
    if signaux["psi_tokens_question"] > d["psi_drift"] or signaux["psi_themes"] > d["psi_drift"]:
        alertes.append(DRIFT_DONNEES)
    if (signaux["distance_cosinus"] > signaux["bruit_distance_p99"]
            and (signaux["auc_classifieur"] > d["auc_drift"] or signaux["taux_nouveaute"] > d["taux_nouveaute_max"])):
        alertes.append(DRIFT_EMBEDDINGS)
    if signaux["changement_recent"]:
        alertes.append(CHANGEMENT_RECENT)
    if signaux["latence_p95_ms"] > slo["latence_p95_ms"]:
        alertes.append(LATENCE_HAUTE)
    if signaux["taux_transfert_humain"] > slo["taux_transfert_max"]:
        alertes.append(TRANSFERTS_HAUTS)
    if (signaux["baisse_score_top1"] > s["baisse_score_top1_max"]
            or signaux["taux_sans_doc_pertinent"] > s["taux_sans_doc_pertinent_max"]):
        alertes.append(RECUPERATION_DEGRADEE)
    if signaux["part_reponses_obsoletes"] > s["part_reponses_obsoletes_max"]:
        alertes.append(DOCS_OBSOLETES)
    return alertes


def decide(alertes: list[str]) -> str:
    """Une seule recommandation, par ordre de priorité. Elle déclenche une REVUE humaine."""
    a = set(alertes)
    drift = bool(a & {DRIFT_DONNEES, DRIFT_EMBEDDINGS})
    degradation = bool(a & {TRANSFERTS_HAUTS, RECUPERATION_DEGRADEE})
    if CHANGEMENT_RECENT in a and LATENCE_HAUTE in a:          # règle imposée du TP7
        return REVUE_CHANGEMENT
    if CHANGEMENT_RECENT in a and (DOCS_OBSOLETES in a or degradation) and not drift:
        return REVUE_CHANGEMENT
    if drift and degradation:
        return REVUE_DONNEES
    if DOCS_OBSOLETES in a:
        return REVUE_CORPUS
    if LATENCE_HAUTE in a or degradation:
        return REVUE_SERVICE
    if drift:
        return SURVEILLER
    return AUCUNE_ACTION


def nature(recommandation: str) -> str:
    """Classement de l'incident : drift (exogène) ou changement (endogène)."""
    return {REVUE_CHANGEMENT: "changement (endogène)", REVUE_CORPUS: "changement (endogène)",
            REVUE_DONNEES: "drift (exogène)", SURVEILLER: "drift (exogène), sans dégradation",
            REVUE_SERVICE: "à déterminer", AUCUNE_ACTION: "—"}[recommandation]
