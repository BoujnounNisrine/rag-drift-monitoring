"""
Monitoring hebdomadaire du RAG (chapitre 7).

Trois activités complémentaires, calculées chaque semaine sur les traces :
    MONITORING      SLI (latence, transferts, coût), santé du RAG, drift   -> « que se passe-t-il ? »
    OBSERVABILITÉ   diagnostic : historique de l'index, termes émergents  -> « pourquoi ? » (diagnostic.py)
    ÉVALUATION      échantillon annoté par un humain (exactitude, Recall@3, MRR) -> « est-ce bon ? »

Les indicateurs sont rangés selon les niveaux du chapitre 7 :
    0. Data quality / requêtes   drift des questions (PSI, KS, Wasserstein, JS, embeddings)
    2. API / serving             latence p50/p95/p99, burn rate du SLO de latence
    4. LLM / GenAI (RAG)         scores de récupération, sans source, obsolètes, exactitude
    5. Métier                    transferts vers un conseiller, coût par tâche réussie
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from . import outils_drift as OD
from .rag import clean_text

THEMES_OBSERVES = ["livraison", "retours", "paiement", "compte", "garantie", "abonnement",
                   "produit", "sans_reponse"]


# ====================================================================== référence
class Reference:
    """Baseline : une semaine stable, avec ses seuils de bruit calibrés par test A/A."""

    def __init__(self, traces: pd.DataFrame, params: dict, semaine: int):
        d = params["drift"]
        self.traces = traces
        self.semaine = semaine
        self.emb = OD.embeddings_requetes(traces["question"])
        n_aa = d["repetitions_test_aa"]
        # Test A/A : distance « normale » entre deux échantillons de la référence elle-même
        self.bruit_distance = OD.seuil_bruit(self.emb, OD.distance_cosinus, n_aa)
        self.bruit_psi_question = OD.seuil_bruit(traces["tokens_question"].to_numpy(), OD.psi, n_aa)
        self.bruit_ks_question = OD.seuil_bruit(traces["tokens_question"].to_numpy(), OD.ecart_ks, n_aa)
        self.seuil_nouveaute = OD.seuil_nouveaute(self.emb, d["quantile_nouveaute"])
        self.sante = indicateurs_sante(traces)


# ====================================================================== indicateurs
def indicateurs_systeme(t: pd.DataFrame, params: dict) -> dict:
    """SLI de service : latence et transferts (niveaux 2 et 5)."""
    slo = params["slo"]
    part_lentes = float((t["latence_ms"] > slo["latence_p95_ms"]).mean())
    taux_transfert = float(t["transfert_humain"].mean())
    return {
        "latence_p50_ms": float(t["latence_ms"].quantile(0.50)),
        "latence_p95_ms": float(t["latence_ms"].quantile(0.95)),
        "latence_p99_ms": float(t["latence_ms"].quantile(0.99)),
        "part_requetes_lentes": part_lentes,
        "taux_transfert_humain": taux_transfert,
        # burn rate = taux d'erreur observé / budget d'erreur (chapitre 7)
        "burn_rate_latence": part_lentes / slo["part_requetes_lentes_max"],
        "burn_rate_transfert": taux_transfert / slo["taux_transfert_max"],
    }


def indicateurs_perimetre(t: pd.DataFrame) -> dict:
    """
    Part de questions hors périmètre (demandée par le sujet du projet 2).

    Le RAG ne sait pas, à lui seul, distinguer une question hors sujet (« quel temps fera-t-il ? »)
    d'une question du domaine que le corpus ne couvre pas (« ma VoltaWatch ne charge pas ») : dans les
    deux cas il s'abstient et transfère. Le signal vient du conseiller qui reprend la conversation :
    il renseigne le MOTIF du transfert (feedback humain, chapitre 7). Dans la simulation, ce motif est
    la vérité terrain de la question transférée.
        part_hors_perimetre        questions hors sujet / toutes les questions
        part_sujet_non_couvert     questions du domaine transférées faute de réponse / toutes les questions
    """
    transfert = t["transfert_humain"] == 1
    hors = t["vt_theme"] == "hors_perimetre"
    n_transferts = max(int(transfert.sum()), 1)
    return {
        "part_hors_perimetre": float((transfert & hors).mean()),
        "part_sujet_non_couvert": float((transfert & ~hors).mean()),
        "part_transferts_hors_perimetre": float((transfert & hors).sum() / n_transferts),
    }


def indicateurs_sante(t: pd.DataFrame) -> dict:
    """Santé du RAG, calculable en production sans vérité terrain (niveau 4)."""
    answered = t["transfert_humain"] == 0
    return {
        "score_top1_moyen": float(t["top1_score"].mean()),
        "taux_sans_source": float(t["transfert_humain"].mean()),
        "taux_sans_doc_pertinent": float((t["top1_score"] < 0.30).mean()),
        "part_reponses_obsoletes": float(t.loc[answered, "cite_obsolete"].mean()) if answered.any() else 0.0,
    }


def indicateurs_drift(ref: Reference, t: pd.DataFrame, params: dict) -> dict:
    """Drift des requêtes (ce que les clients écrivent) et du système (ce que le RAG récupère)."""
    emb = OD.embeddings_requetes(t["question"])
    rq, rt = ref.traces, t
    return {
        # --- requêtes : statistiques simples
        "psi_tokens_question": OD.psi(rq["tokens_question"], rt["tokens_question"]),
        "ks_tokens_question": OD.ecart_ks(rq["tokens_question"], rt["tokens_question"]),
        "wasserstein_tokens_question": OD.wasserstein(rq["tokens_question"], rt["tokens_question"]),
        "psi_themes": OD.psi_categoriel(rq["theme_observe"], rt["theme_observe"], THEMES_OBSERVES),
        "js_themes": OD.jensen_shannon(rq["theme_observe"], rt["theme_observe"], THEMES_OBSERVES),
        # --- requêtes : embeddings
        "distance_cosinus": OD.distance_cosinus(ref.emb, emb),
        "bruit_distance_p99": ref.bruit_distance[1],
        "auc_classifieur": OD.auc_classifieur(ref.emb, emb),
        "taux_nouveaute": OD.taux_nouveaute(ref.emb, emb, ref.seuil_nouveaute),
        # --- système / corpus : ce que le RAG récupère
        "psi_tokens_contexte": OD.psi(rq["tokens_contexte"], rt["tokens_contexte"]),
        "ks_score_top1": OD.ecart_ks(rq["top1_score"], rt["top1_score"]),
        "psi_score_top1": OD.psi(rq["top1_score"], rt["top1_score"]),
    }


# ====================================================================== évaluation
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance à 95 % d'une proportion (Wilson)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return float(c - h), float(c + h)


def echantillon_annote(t: pd.DataFrame, taille: int, seed: int) -> pd.DataFrame:
    """Échantillon aléatoire de la semaine, annoté par un humain (ici : la vérité terrain)."""
    return t.sample(n=min(taille, len(t)), random_state=seed)


def indicateurs_evaluation(echantillon: pd.DataFrame) -> dict:
    """Exactitude, Recall@3 et MRR sur l'échantillon annoté (questions dans le périmètre)."""
    e = echantillon[echantillon["vt_theme"] != "hors_perimetre"]
    k = int(e["vt_correct"].sum())
    lo, hi = wilson(k, len(e))
    rang = e["vt_rang"]
    return {
        "n_annotes": len(e),
        "exactitude": k / len(e) if len(e) else float("nan"),
        "exactitude_ic_bas": lo, "exactitude_ic_haut": hi,
        "recall_at_3": float(((rang > 0) & (rang <= 3)).mean()),
        "mrr": float(np.where(rang > 0, 1 / rang.replace(0, 1), 0).mean()),
    }


def qualite_reelle(t: pd.DataFrame) -> dict:
    """Qualité sur TOUTES les requêtes (vérité terrain). Indisponible en production :
    sert uniquement à valider le monitoring dans la simulation."""
    in_scope = t["vt_theme"] != "hors_perimetre"
    return {"vt_exactitude": float(t.loc[in_scope, "vt_correct"].mean()),
            "vt_reponses_a_cote": float(((t["transfert_humain"] == 0) & ~t["vt_correct"]).mean())}


# ====================================================================== FinOps
def indicateurs_finops(t: pd.DataFrame, params: dict, exactitude_estimee: float) -> dict:
    """
    Coût par tâche réussie = coût total / nombre de tâches réussies (chapitre 7).
    Deux définitions de « tâche réussie » sont comparées :
      - proxy de production : conversation NON transférée à un conseiller ;
      - estimation corrigée : nombre de requêtes × exactitude mesurée sur l'échantillon annoté.
    """
    f = params["finops"]
    cout_llm = float((t["tokens_question"] + t["tokens_contexte"]).sum() * f["prix_entree_eur_par_million_tokens"]
                     + t["tokens_reponse"].sum() * f["prix_sortie_eur_par_million_tokens"]) / 1e6
    cout_humain = float(t["transfert_humain"].sum() * f["cout_transfert_humain_eur"])
    total = cout_llm + cout_humain
    reussies_proxy = int((t["transfert_humain"] == 0).sum())
    reussies_estimees = len(t) * exactitude_estimee
    return {
        "cout_llm_eur": cout_llm, "cout_transferts_eur": cout_humain, "cout_total_eur": total,
        "cout_par_requete_eur": total / len(t),
        "cout_par_tache_reussie_proxy_eur": total / max(reussies_proxy, 1),
        "cout_par_tache_reussie_estime_eur": total / max(reussies_estimees, 1),
    }


# ====================================================================== diagnostic
def termes_emergents(ref_traces: pd.DataFrame, t: pd.DataFrame, top_n: int = 5) -> list[tuple[str, float]]:
    """Termes sur-représentés dans les questions SANS réponse par rapport à la référence :
    ils indiquent le sujet qui manque dans le corpus."""
    def compte(textes):
        c = Counter()
        for x in textes:
            c.update(set(clean_text(x).split()) - {"email", "tel"})
        return c
    sans_rep = t.loc[t["transfert_humain"] == 1, "question"]
    if len(sans_rep) == 0:
        return []
    cur, ref = compte(sans_rep), compte(ref_traces["question"])
    scores = {w: (cur[w] / len(sans_rep)) / ((ref[w] + 1) / len(ref_traces)) for w in cur if cur[w] >= 5}
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]  # ex aequo : ordre alphabétique


def score_par_theme(t: pd.DataFrame) -> pd.Series:
    """Score de récupération moyen par thème observé : la moyenne globale peut masquer un thème
    faible (chapitre 4 : « tester n'est pas seulement mesurer la moyenne »)."""
    return t[t["transfert_humain"] == 0].groupby("theme_observe")["top1_score"].mean()
