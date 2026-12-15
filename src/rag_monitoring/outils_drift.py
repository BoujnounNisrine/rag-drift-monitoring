"""
Outils de mesure du drift (chapitre 7 et TP7 « Drift ou changement ? »).

Mêmes noms et mêmes lectures que dans le TP7 :

    psi(avant, apres)              < 0,10 stable ; 0,10 à 0,25 à surveiller ; > 0,25 drift important
    ecart_ks(avant, apres)         statistique D de Kolmogorov-Smirnov, entre 0 et 1
    distance_cosinus(ref, prod)    distance entre les centroïdes de deux jeux d'embeddings
    seuil_bruit(ref)               (p95, p99) : la distance « normale » due au hasard seul (test A/A)
    auc_classifieur(ref, prod)     0,5 = indiscernables ; > 0,9 = distributions séparées

Compléments du chapitre 7 :
    wasserstein(avant, apres)      écart dans l'unité de la variable (ex. « +12 tokens »)
    jensen_shannon(avant, apres)   divergence symétrique et bornée (≤ ln 2) entre proportions
    taux_nouveaute(ref, prod)      part des requêtes sans voisin proche dans la référence
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.sparse import issparse, vstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .rag import clean_text

EPS = 1e-4   # remplace une classe vide (piège n°1 du PSI, chapitre 7)


# ============================================================ variables numériques
def psi_proportions(p, q) -> float:
    """PSI = Σ (p_i − q_i) × ln(p_i / q_i) à partir de deux vecteurs de proportions."""
    p = np.clip(np.asarray(p, float), EPS, None)
    q = np.clip(np.asarray(q, float), EPS, None)
    return float(np.sum((p - q) * np.log(p / q)))


def psi(avant, apres, n_classes: int = 10) -> float:
    """PSI d'une variable numérique ; classes = quantiles de la période « avant »."""
    avant, apres = np.asarray(avant, float), np.asarray(apres, float)
    bords = np.unique(np.quantile(avant, np.linspace(0, 1, n_classes + 1)))
    bords[0], bords[-1] = -np.inf, np.inf
    p = np.histogram(avant, bords)[0] / len(avant)
    q = np.histogram(apres, bords)[0] / len(apres)
    return psi_proportions(p, q)


def psi_categoriel(avant, apres, categories=None) -> float:
    """PSI par modalité pour une variable catégorielle (ex. thème de la question)."""
    avant, apres = list(avant), list(apres)
    categories = categories or sorted(set(avant) | set(apres))
    p = [avant.count(c) / len(avant) for c in categories]
    q = [apres.count(c) / len(apres) for c in categories]
    return psi_proportions(p, q)


def lecture_psi(valeur: float, surveiller: float = 0.10, drift: float = 0.25) -> str:
    if np.isnan(valeur):
        return "—"
    return "stable" if valeur < surveiller else ("à surveiller" if valeur <= drift else "drift important")


def ecart_ks(avant, apres) -> float:
    """Statistique D : le plus grand écart entre les deux fonctions de répartition.
    On lit D (taille d'effet) et pas seulement la p-value, trop sensible aux gros volumes."""
    return float(stats.ks_2samp(np.asarray(avant, float), np.asarray(apres, float), method="asymp").statistic)


def ks_pvalue(avant, apres) -> float:
    return float(stats.ks_2samp(np.asarray(avant, float), np.asarray(apres, float), method="asymp").pvalue)


def wasserstein(avant, apres) -> float:
    """Distance de Wasserstein (W1), dans l'unité de la variable."""
    return float(stats.wasserstein_distance(np.asarray(avant, float), np.asarray(apres, float)))


def jensen_shannon(avant, apres, categories=None) -> float:
    """Divergence de Jensen-Shannon entre deux distributions catégorielles (bornée par ln 2)."""
    avant, apres = list(avant), list(apres)
    categories = categories or sorted(set(avant) | set(apres))
    p = np.array([avant.count(c) for c in categories], float) / len(avant)
    q = np.array([apres.count(c) for c in categories], float) / len(apres)
    m = (p + q) / 2

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# ============================================================ embeddings (texte)
def embeddings_requetes(questions):
    """
    Représentation vectorielle des questions, INDÉPENDANTE du corpus : hachage des n-grammes de
    caractères (2^14 dimensions, normalisées). Un mot jamais vu (ex. « VoltaWatch ») modifie bien
    le vecteur. En production, on utiliserait le modèle d'embedding du RAG.
    """
    vec = HashingVectorizer(preprocessor=clean_text, analyzer="char_wb", ngram_range=(3, 5),
                            n_features=2 ** 14, alternate_sign=False, norm="l2")
    return vec.transform(list(questions))


def _centroide(emb) -> np.ndarray:
    return np.asarray(emb.mean(axis=0)).ravel()


def distance_cosinus(ref, prod) -> float:
    """Distance cosinus entre les centroïdes des deux jeux d'embeddings (1 − similarité)."""
    a, b = _centroide(ref), _centroide(prod)
    return float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def seuil_bruit(ref, statistique=distance_cosinus, n_repetitions: int = 200, taille: int | None = None,
                seed: int = 0) -> tuple[float, float]:
    """
    Test A/A : on tire deux échantillons de la MÊME référence et on mesure leur écart, plusieurs
    fois. Même sans drift, l'écart n'est jamais nul. Renvoie (p95, p99) de cet écart « normal ».
    Fonctionne pour une matrice d'embeddings ou pour un vecteur de valeurs numériques.
    """
    rng = np.random.default_rng(seed)
    n = ref.shape[0] if hasattr(ref, "shape") else len(ref)
    taille = taille or n
    arr = ref if (issparse(ref) or isinstance(ref, np.ndarray)) else np.asarray(ref)
    valeurs = []
    for _ in range(n_repetitions):
        i, j = rng.integers(0, n, taille), rng.integers(0, n, taille)
        valeurs.append(statistique(arr[i], arr[j]))
    return float(np.quantile(valeurs, 0.95)), float(np.quantile(valeurs, 0.99))


def auc_classifieur(ref, prod, seed: int = 0) -> float:
    """Validation adversariale : AUC (validation croisée 5 plis) d'un classifieur
    qui devine si une question vient de la référence (0) ou de la production (1)."""
    X = vstack([ref, prod]) if issparse(ref) else np.vstack([ref, prod])
    y = np.r_[np.zeros(ref.shape[0]), np.ones(prod.shape[0])]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    proba = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba))


def similarite_plus_proche(ref, prod, exclure_soi: bool = False) -> np.ndarray:
    sims = (prod @ ref.T)
    sims = sims.toarray() if issparse(sims) else np.asarray(sims)
    if exclure_soi:
        np.fill_diagonal(sims, -1.0)
    return sims.max(axis=1)


def seuil_nouveaute(ref, quantile: float = 0.02) -> float:
    """Seuil calibré sur la référence : quantile bas de la similarité au plus proche voisin."""
    return float(np.quantile(similarite_plus_proche(ref, ref, exclure_soi=True), quantile))


def taux_nouveaute(ref, prod, seuil: float) -> float:
    """Part des requêtes de production qui n'ont aucun voisin proche dans la référence."""
    return float(np.mean(similarite_plus_proche(ref, prod) < seuil))
