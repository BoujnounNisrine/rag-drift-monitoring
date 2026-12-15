"""Tests système : simulation complète, diagnostic semaine par semaine, Quality Gates, correction."""
import pytest

from rag_monitoring import diagnostic as DG
from rag_monitoring.config import P
from rag_monitoring.corpus import BASE_DOCUMENTS, NEW_PRODUCT_DOCS, POLICY_UPDATE_DOCS
from rag_monitoring.pipeline import POLITIQUES, evaluer_alertes, generer_trafic, run_simulation
from rag_monitoring.quality_gates import executer_gates, jeu_de_reference


@pytest.fixture(scope="module")
def results():
    trafic = generer_trafic(P)
    return {pol: run_simulation(pol, trafic, P) for pol in POLITIQUES}


def reco(res, week):
    return res.hebdo.set_index("week").loc[week, "recommandation"]


def test_pas_de_fausse_alerte(results):
    r = results["revue_humaine"]
    assert reco(r, 1) == DG.AUCUNE_ACTION
    assert reco(r, 2) == DG.SURVEILLER          # Black Friday : drift, pas de dégradation


def test_S3_est_un_changement(results):
    r = results["revue_humaine"]
    h = r.hebdo.set_index("week")
    assert reco(r, 3) == DG.REVUE_CHANGEMENT
    assert h.loc[3, "psi_tokens_question"] < P["drift"]["psi_surveiller"]   # les clients n'ont pas changé
    assert h.loc[3, "psi_tokens_contexte"] > P["drift"]["psi_drift"]        # le système, si


def test_S4_est_un_drift(results):
    r = results["revue_humaine"]
    assert reco(r, 4) == DG.REVUE_DONNEES
    assert "voltawatch" in r.hebdo.set_index("week").loc[4, "termes_emergents"]


def test_les_gates_bloquent_le_brouillon_puis_acceptent_la_correction(results):
    inc = next(i for i in results["revue_humaine"].incidents if i["id"] == "INC-S4")
    assert [e["gates_ok"] for e in inc["corriger"]] == [False, True]


def test_la_revue_humaine_retablit_les_slo(results):
    h = results["revue_humaine"].hebdo.set_index("week")
    for w in (5, 6, 7):
        assert h.loc[w, "latence_p95_ms"] < P["slo"]["latence_p95_ms"]
        assert h.loc[w, "taux_transfert_humain"] < P["slo"]["taux_transfert_max"]
        assert h.loc[w, "part_reponses_obsoletes"] == 0
    sr = results["sans_revue"].hebdo.set_index("week")
    assert h.loc[7, "vt_exactitude"] > sr.loc[7, "vt_exactitude"] + 0.2


def test_aucune_action_automatique_sans_revue(results):
    r = results["sans_revue"]
    assert r.incidents == []
    assert r.registre.aliases["champion"] == 2          # la version défectueuse reste en service


def test_monitoring_sans_fausse_alerte_ni_rate(results):
    ev = evaluer_alertes(results["revue_humaine"])
    assert set(ev["verdict"]) <= {"vraie alerte", "RAS (correct)"}


def test_gates_auraient_bloque_la_reindexation_de_S3():
    base = executer_gates(BASE_DOCUMENTS, 3, P, jeu_de_reference(), None)
    s3 = executer_gates(BASE_DOCUMENTS + POLICY_UPDATE_DOCS, 6, P, jeu_de_reference(True), base["metriques"])
    echecs = {g["gate"] for g in s3["gates"] if not g["ok"]}
    assert not s3["passed"]
    assert "G1 validation du corpus" in echecs and "G6 latence p95 estimée" in echecs


def test_gates_acceptent_l_index_corrige():
    docs = [d for d in BASE_DOCUMENTS if d["id"] != "RET-01"] + POLICY_UPDATE_DOCS + NEW_PRODUCT_DOCS
    assert executer_gates(docs, 3, P, jeu_de_reference(True, True), None)["passed"]


def test_reproductibilite():
    t1, t2 = generer_trafic(P), generer_trafic(P)
    assert all(t1[w].equals(t2[w]) for w in t1)


def test_part_hors_perimetre_distingue_hors_sujet_et_sujet_manquant(results):
    h = results["sans_revue"].hebdo.set_index("week")
    # le hors-sujet reste stable ; c'est le sujet non couvert (VoltaWatch) qui explose en S4
    assert h["part_hors_perimetre"].max() < 0.06
    assert h.loc[4, "part_sujet_non_couvert"] > 4 * h.loc[0, "part_sujet_non_couvert"]
    inc = next(i for i in results["revue_humaine"].incidents if i["id"] == "INC-S4")
    assert "hors périmètre" in inc["analyse"]
