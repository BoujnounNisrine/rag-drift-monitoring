"""Tests unitaires : outils de drift (vérifiés sur les exemples chiffrés du chapitre 7),
anonymisation, diagnostic (scénarios du TP7), registre."""
import numpy as np
import pytest

from rag_monitoring import diagnostic as DG
from rag_monitoring import outils_drift as OD
from rag_monitoring.config import P
from rag_monitoring.corpus import BASE_DOCUMENTS, NEW_PRODUCT_DOCS
from rag_monitoring.rag import MiniRAG
from rag_monitoring.registre import RegistreIndex
from rag_monitoring.traces import masquer_donnees_personnelles


# ------------------------------------------------------------------ exemples du chapitre 7
def test_psi_exemple_du_cours():
    # Longueur des questions : réf (10,20,40,20,10 %) vs prod (5,15,35,25,20 %) -> PSI = 0,136
    assert OD.psi_proportions([.1, .2, .4, .2, .1], [.05, .15, .35, .25, .2]) == pytest.approx(0.136, abs=1e-3)


def test_psi_classe_vide_explose():
    # Piège n°1 : une classe vide fait monter le PSI vers 2
    assert OD.psi_proportions([.25, .75], [0, 1]) > 1.9


def test_wasserstein_exemple_du_cours():
    assert OD.wasserstein([10, 20, 30, 40, 50], [15, 25, 40, 50, 70]) == pytest.approx(10.0)


def test_distance_cosinus_exemple_du_cours():
    ref = np.array([[.9, .1], [.8, .3], [.7, .2]])
    prod = np.array([[.5, .6], [.4, .8], [.6, .7]])
    assert OD.distance_cosinus(ref, prod) == pytest.approx(0.24, abs=0.01)


def test_jensen_shannon_exemple_du_cours_et_borne():
    a = list("a" * 10 + "b" * 20 + "c" * 40 + "d" * 20 + "e" * 10)
    b = list("a" * 5 + "b" * 15 + "c" * 35 + "d" * 25 + "e" * 20)
    assert OD.jensen_shannon(a, b) == pytest.approx(0.017, abs=1e-3)
    assert OD.jensen_shannon(["x"] * 10, ["y"] * 10) == pytest.approx(np.log(2))


def test_lecture_psi():
    assert OD.lecture_psi(0.05) == "stable"
    assert OD.lecture_psi(0.15) == "à surveiller"
    assert OD.lecture_psi(0.40) == "drift important"


def test_ks_et_seuil_bruit():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 500)
    p95, p99 = OD.seuil_bruit(x, OD.ecart_ks, n_repetitions=100)
    assert 0 < p95 <= p99 < 0.2                       # A/A : écart « normal » faible mais non nul
    assert OD.ecart_ks(x, rng.normal(1, 1, 500)) > p99  # vrai décalage : au-delà du bruit


def test_auc_classifieur_aa_et_drift():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, (300, 8)), rng.normal(0, 1, (300, 8))
    c = rng.normal(1.5, 1, (300, 8))
    assert OD.auc_classifieur(a, b) < 0.6
    assert OD.auc_classifieur(a, c) > 0.9


# ------------------------------------------------------------------ RGPD
def test_masquage_donnees_personnelles():
    q = "Mon colis ? Mon e-mail : sarah.benali@gmail.com, rappelez-moi au 06 12 34 56 78"
    m = masquer_donnees_personnelles(q)
    assert "@" not in m and "06 12" not in m
    assert "[EMAIL]" in m and "[TEL]" in m


# ------------------------------------------------------------------ RAG
def test_rag_deterministe_et_tokens():
    rag = MiniRAG(BASE_DOCUMENTS)
    a, b = rag.answer("Comment suivre mon colis ?"), rag.answer("Comment suivre mon colis ?")
    assert a == b and a.top1_id == "LIV-03"
    assert MiniRAG(BASE_DOCUMENTS, k=6).answer("Comment suivre mon colis ?").tokens_contexte > a.tokens_contexte


def test_rag_refuse_hors_perimetre():
    assert not MiniRAG(BASE_DOCUMENTS).answer("Qui a gagné le match hier soir ?").has_source


# ------------------------------------------------------------------ diagnostic (TP7, partie 4.2)
def _signaux(**k):
    base = dict(psi_tokens_question=0.02, psi_themes=0.05, distance_cosinus=0.05, bruit_distance_p99=0.08,
                auc_classifieur=0.52, taux_nouveaute=0.02, psi_tokens_contexte=0.05, changement_recent=False,
                latence_p95_ms=1700, taux_transfert_humain=0.08, baisse_score_top1=0.0,
                taux_sans_doc_pertinent=0.12, part_reponses_obsoletes=0.0)
    base.update(k)
    return base


@pytest.mark.parametrize("signaux,attendu", [
    (_signaux(), DG.AUCUNE_ACTION),                                                   # a) rien
    (_signaux(psi_themes=0.5), DG.SURVEILLER),                                        # b) drift sans dégradation
    (_signaux(distance_cosinus=0.3, taux_nouveaute=0.3, taux_transfert_humain=0.3), DG.REVUE_DONNEES),  # c) nouveau sujet
    (_signaux(changement_recent=True, latence_p95_ms=2400), DG.REVUE_CHANGEMENT),     # d) règle imposée du TP7
])
def test_decide_scenarios(signaux, attendu):
    assert DG.decide(DG.diagnose(signaux, P)) == attendu


def test_regle_imposee_prioritaire_meme_avec_drift():
    s = _signaux(changement_recent=True, latence_p95_ms=2400, psi_themes=0.6)
    assert DG.decide(DG.diagnose(s, P)) == DG.REVUE_CHANGEMENT


# ------------------------------------------------------------------ registre
def test_registre_promotion_et_rollback():
    reg = RegistreIndex()
    v1 = reg.enregistrer(BASE_DOCUMENTS, 3, "2026-10-05", "t", "init")
    reg.set_tag(v1, "validation_status", "passed")
    reg.set_alias("candidate", v1)
    reg.promouvoir("resp")
    v2 = reg.enregistrer(BASE_DOCUMENTS + NEW_PRODUCT_DOCS, 3, "2026-11-01", "t", "ajout")
    reg.set_alias("candidate", v2)
    with pytest.raises(RuntimeError):            # gates non passées
        reg.promouvoir("resp")
    reg.set_tag(v2, "validation_status", "passed")
    with pytest.raises(RuntimeError):            # pas d'approbation humaine
        reg.promouvoir(None)
    assert reg.promouvoir("resp") == v2 and reg.aliases["champion"] == v2
    assert reg.rollback() == v1


# ------------------------------------------------------------------ TP3 : faithfulness et traçabilité
def test_faithfulness_simplifiee():
    from rag_monitoring.quality_gates import faithfulness
    ctx = "La livraison standard prend 3 à 5 jours ouvrés."
    assert faithfulness("La livraison standard prend 3 à 5 jours. (Source : « x »)", ctx) == 1.0
    assert faithfulness("Le remboursement arrive demain par virement.", ctx) < 0.5


def test_registre_garde_empreinte_documents_et_prompt():
    reg = RegistreIndex()
    v1 = reg.enregistrer(BASE_DOCUMENTS, 3, "2026-10-05", "t", "init")
    v2 = reg.enregistrer(BASE_DOCUMENTS + NEW_PRODUCT_DOCS, 3, "2026-11-01", "t", "ajout")
    assert reg.get(v1)["hash_documents"] != reg.get(v2)["hash_documents"]
    assert reg.get(v1)["hash_prompt"] == reg.get(v2)["hash_prompt"]
