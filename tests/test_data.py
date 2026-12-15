"""Tests de qualité des données : corpus, jeu de référence annoté, traces (chapitre 4, validation des données)."""
from rag_monitoring.config import SCENARIO, P
from rag_monitoring.corpus import (
    BASE_DOCUMENTS,
    NEW_PRODUCT_DOCS,
    POLICY_UPDATE_DOCS,
    brouillon_documentation_voltawatch,
)
from rag_monitoring.quality_gates import jeu_de_reference, valider_corpus
from rag_monitoring.rag import MiniRAG
from rag_monitoring.traces import journaliser_semaine
from rag_monitoring.traffic import TrafficSimulator


def test_corpus_initial_valide():
    assert valider_corpus(BASE_DOCUMENTS) == []


def test_corpus_detecte_version_obsolete():
    pb = valider_corpus(BASE_DOCUMENTS + POLICY_UPDATE_DOCS)
    assert any("RET-01" in p for p in pb)


def test_corpus_detecte_metadonnees_et_textes_vides():
    pb = " ".join(valider_corpus(BASE_DOCUMENTS + brouillon_documentation_voltawatch()))
    assert "VW-03" in pb and "version" in pb
    assert "VW-04" in pb and "text" in pb


def test_corpus_detecte_doublons():
    assert valider_corpus(BASE_DOCUMENTS + BASE_DOCUMENTS[:1])


def test_jeu_de_reference_couvre_tous_les_documents():
    cas = jeu_de_reference(politique_v2=True, avec_nouveau_produit=True)
    attendus = {c["attendu"] for c in cas}
    ids = {d["id"] for d in BASE_DOCUMENTS if d["id"] != "RET-01"} | {"RET-01-v2"} | {d["id"] for d in NEW_PRODUCT_DOCS}
    assert ids <= attendus and None in attendus


def test_schema_et_anonymisation_des_traces():
    q = TrafficSimulator(42, pii_share=0.5).generate_week(0, 80, SCENARIO[0]["mix"])
    t = journaliser_semaine(MiniRAG.from_params(BASE_DOCUMENTS, P), q, P, 1, set(), seed=0)
    colonnes = {"id", "timestamp", "index_version", "top_k", "question", "tokens_question", "tokens_contexte",
                "tokens_reponse", "latence_ms", "transfert_humain", "top1_score", "sources", "cite_obsolete"}
    assert colonnes <= set(t.columns)
    assert t["id"].is_unique and t.isnull().sum()[list(colonnes)].sum() == 0
    assert not t["question"].str.contains("@").any()             # aucune adresse e-mail en clair
    assert t["question"].str.contains(r"\[EMAIL\]|\[TEL\]").any()
    assert (t["latence_ms"] > 0).all() and t["transfert_humain"].isin([0, 1]).all()


def test_validation_des_donnees_versionnees():
    # stage « validate » du pipeline DVC : corpus, jeu annoté et prompt cohérents
    from rag_monitoring.valider_donnees import valider
    assert valider() == []


def test_jeu_de_reference_change_avec_la_politique():
    v1, v2 = jeu_de_reference(politique_v2=False), jeu_de_reference(politique_v2=True)
    assert len(v1) == len(v2) == 70
    assert {c["attendu"] for c in v1} - {c["attendu"] for c in v2} == {"RET-01"}
    assert {c["attendu"] for c in v2} - {c["attendu"] for c in v1} == {"RET-01-v2"}
