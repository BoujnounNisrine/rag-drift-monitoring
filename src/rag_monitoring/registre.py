"""
Registre des versions de l'index RAG (chapitre 4 : versions + tags + aliases).

Le Model Registry de MLflow ne versionne pas tout un RAG : il faut versionner aussi les documents,
l'index et ses paramètres, puis relier leurs identifiants (chapitre 4, « Versionner les composants
d'un système RAG »). Ce registre minimal le fait dans un fichier JSON :

    version   = quel artefact ?        (liste des documents + paramètres de l'index)
    tag       = quel état ?            validation_status = passed/failed, approval_status = approved
    alias     = quelle version sert ?  candidate, champion
    historique_index()                 équivalent de historique_index.csv du TP7

Chaque version garde l'empreinte de ses documents et du prompt : à partir de `index_version` d'une
trace, on retrouve « quels documents, quel découpage, quel prompt et quel modèle » ont produit la
réponse (question de synthèse du TP3). Journalisation MLflow : voir suivi_mlflow.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import PROMPT_PATH, hash_fichier
from .corpus import hash_documents


class RegistreIndex:
    def __init__(self):
        self.versions: list[dict] = []
        self.aliases: dict[str, int] = {}

    # ----------------------------------------------------------- versions
    def enregistrer(self, documents: list[dict], top_k: int, date: str, auteur: str, motif: str) -> int:
        version = len(self.versions) + 1
        self.versions.append({
            "version": version, "date": date, "auteur": auteur, "motif": motif, "top_k": top_k,
            "documents": [dict(d) for d in documents], "n_docs": len(documents),
            "doc_ids": [d["id"] for d in documents],
            # Traçabilité (TP3) : quels documents, quel prompt, quel retriever ?
            "hash_documents": hash_documents(documents), "hash_prompt": hash_fichier(PROMPT_PATH),
            "retriever": "tfidf char_wb 3-5 + cosinus",
            "tags": {"validation_status": "pending"}, "gates": {},
        })
        return version

    def get(self, version: int) -> dict:
        return self.versions[version - 1]

    def set_tag(self, version: int, key: str, value) -> None:
        self.get(version)["tags"][key] = value

    # ----------------------------------------------------------- aliases
    def set_alias(self, alias: str, version: int) -> None:
        self.aliases[alias] = version

    def get_by_alias(self, alias: str) -> dict:
        return self.get(self.aliases[alias])

    def promouvoir(self, approuve_par: str | None) -> int:
        """candidate -> champion, uniquement si les gates sont passées ET si un humain approuve."""
        cand = self.get_by_alias("candidate")
        if cand["tags"].get("validation_status") != "passed":
            raise RuntimeError(f"La version {cand['version']} n'a pas passé les Quality Gates.")
        if not approuve_par:
            raise RuntimeError("Aucune approbation humaine : la version reste candidate.")
        if "champion" in self.aliases:
            self.set_tag(self.aliases["champion"], "remplacee_par", cand["version"])
        self.set_tag(cand["version"], "approval_status", f"approved ({approuve_par})")
        self.set_alias("champion", cand["version"])
        return cand["version"]

    def rollback(self) -> int:
        """Revient à la dernière version champion précédente (version connue et approuvée)."""
        current = self.aliases["champion"]
        previous = [v["version"] for v in self.versions
                    if v["version"] < current and str(v["tags"].get("approval_status", "")).startswith("approved")]
        if not previous:
            raise RuntimeError("Aucune version précédente approuvée.")
        self.set_alias("champion", previous[-1])
        return previous[-1]

    # ----------------------------------------------------------- export
    def historique_index(self) -> pd.DataFrame:
        """Dates de construction de l'index avec leurs paramètres (comme historique_index.csv du TP7)."""
        return pd.DataFrame([{
            "version": v["version"], "date_construction": v["date"], "auteur": v["auteur"],
            "motif": v["motif"], "top_k": v["top_k"], "n_docs": v["n_docs"],
            "hash_documents": v.get("hash_documents", "")[:8], "hash_prompt": v.get("hash_prompt", "")[:8],
            "validation_status": v["tags"].get("validation_status"),
            "approval_status": v["tags"].get("approval_status", ""),
            "alias": ", ".join(a for a, n in self.aliases.items() if n == v["version"]),
        } for v in self.versions])

    def sauvegarder(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"versions": self.versions, "aliases": self.aliases},
                                         ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def charger(cls, path: Path) -> "RegistreIndex":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        reg = cls()
        reg.versions, reg.aliases = data["versions"], {k: int(v) for k, v in data["aliases"].items()}
        return reg
