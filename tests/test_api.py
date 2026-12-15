"""Tests de l'API FastAPI (ignorés si fastapi/httpx ne sont pas installés)."""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from rag_monitoring.config import P  # noqa: E402
from rag_monitoring.corpus import BASE_DOCUMENTS  # noqa: E402
from rag_monitoring.quality_gates import executer_gates, jeu_de_reference  # noqa: E402
from rag_monitoring.registre import RegistreIndex  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    reg = RegistreIndex()
    v = reg.enregistrer(BASE_DOCUMENTS, 3, "2026-10-05", "test", "init")
    reg.get(v)["gates"] = executer_gates(BASE_DOCUMENTS, 3, P, jeu_de_reference(), None)
    reg.set_tag(v, "validation_status", "passed")
    reg.set_alias("candidate", v)
    reg.promouvoir("test")
    reg.sauvegarder(tmp_path / "registre.json")
    import app.main as main
    monkeypatch.setattr(main, "REGISTRE_PATH", tmp_path / "registre.json")
    monkeypatch.setattr(main, "TRACES_PATH", tmp_path / "traces.jsonl")
    with TestClient(main.app) as c:
        yield c, tmp_path


def test_health_ready_version(client):
    c, _ = client
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/ready").status_code == 200
    assert c.get("/version").json()["index_version"] == 1


def test_rag_repond_et_trace_anonymisee(client):
    c, tmp = client
    r = c.post("/rag", json={"question": "Comment suivre mon colis ? mon mail : a.b@gmail.com"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"] == ["LIV-03"] and body["transfert_humain"] is False
    trace = json.loads((tmp / "traces.jsonl").read_text().splitlines()[-1])
    assert "@" not in trace["question"] and "[EMAIL]" in trace["question"]


def test_rag_entree_invalide_422(client):
    c, _ = client
    assert c.post("/rag", json={"question": 12}).status_code == 422
    assert c.post("/rag", json={"question": "a"}).status_code == 422
