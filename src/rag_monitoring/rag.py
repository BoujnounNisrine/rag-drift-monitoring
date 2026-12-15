"""
Mini-RAG simulé et déterministe (aucun LLM, aucun accès réseau).

    question --> [Retriever TF-IDF n-grammes de caractères + cosinus] --> top-k passages
             --> [Générateur extractif déterministe]     --> réponse + sources citées

Ce module remplace le mini-RAG fourni par l'enseignant. Pour utiliser celui de l'enseignant,
il suffit d'écrire un petit adaptateur qui expose la même méthode `answer(question)` et
renvoie le même format (voir `RAGAnswer`). Le reste du projet (traces, monitoring, diagnostic,
registre, API) ne dépend que de ce format de sortie.

Chaîne d'indexation (hors ligne) : documents -> vectorisation -> index   (reindex)
Chaîne de requête (en ligne)     : question -> recherche top-k -> contexte -> réponse   (answer)
Comme dans un vrai RAG (chapitre 5), le même « modèle d'embedding » (ici le vectoriseur) doit
servir à l'indexation et à la requête : toute modification du corpus impose une réindexation.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def normalize(text: str) -> str:
    """Normalisation : minuscules, apostrophes typographiques, suppression des accents."""
    text = text.lower().replace("’", "'")
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


# Petite liste de mots vides français (sklearn n'en fournit pas pour le français),
# normalisée de la même façon que les textes.
FRENCH_STOPWORDS = frozenset(normalize(w) for w in """
a à au aux avec ce ces cet cette c d de des du dans elle en est et eux il ils je j la le les leur
leurs l lui ma mais me même mes moi mon ne nos notre nous on ou où par pas pour qu que qui sa se
ses son sur ta te tes toi ton tu un une vos votre vous y s n m t suis es sont été être ai as
avons avez ont avoir fait faire peut peux puis comment quel quelle quels quelles quoi combien
svp merci bonjour salut question urgent avance hello si plus très bien aussi ça cela
""".split())


def clean_text(text: str) -> str:
    """Normalise puis retire les mots vides (formules de politesse incluses)."""
    tokens = re.findall(r"\w+", normalize(text))
    return " ".join(t for t in tokens if t not in FRENCH_STOPWORDS and len(t) > 1)


def count_tokens(text: str) -> int:
    """Estimation du nombre de tokens (≈ 1,3 token par mot en français)."""
    return math.ceil(len(text.split()) * 1.3)


@dataclass
class RAGAnswer:
    """Sortie standardisée du RAG (c'est ce format qui est journalisé et surveillé)."""
    question: str
    retrieved_ids: list[str]
    retrieved_scores: list[float]
    answer: str
    sources: list[str] = field(default_factory=list)
    tokens_question: int = 0
    tokens_contexte: int = 0      # passages donnés au générateur (+ prompt système)
    tokens_reponse: int = 0

    @property
    def top1_id(self) -> str | None:
        return self.retrieved_ids[0] if self.retrieved_ids else None

    @property
    def top1_score(self) -> float:
        return self.retrieved_scores[0] if self.retrieved_scores else 0.0

    @property
    def has_source(self) -> bool:
        return len(self.sources) > 0


class MiniRAG:
    """
    Paramètres
    ----------
    documents : liste de dictionnaires (voir corpus.py)
    k : nombre de passages récupérés
    answer_threshold : en dessous de ce score top-1, le générateur refuse de répondre
                       (« je ne trouve pas l'information ») et ne cite aucune source.
    citation_ratio : un passage est cité s'il a un score >= citation_ratio * score top-1.
    """

    REFUSAL = ("Je suis désolé, je ne trouve pas d'information fiable sur ce sujet dans notre base. "
               "Un conseiller va reprendre votre demande.")

    def __init__(self, documents, k: int = 3, answer_threshold: float = 0.22,
                 citation_ratio: float = 0.85, max_sources: int = 2, system_prompt_tokens: int = 150):
        self.k = k
        self.system_prompt_tokens = system_prompt_tokens
        self.answer_threshold = answer_threshold
        self.citation_ratio = citation_ratio
        self.max_sources = max_sources
        self.documents: list[dict] = [dict(d) for d in documents]
        self.index_version = 0
        self.reindex()

    @classmethod
    def from_params(cls, documents, params: dict, top_k: int | None = None, prompt: str | None = None) -> "MiniRAG":
        """Construit le RAG à partir de params.yaml et du prompt versionné (prompts/)."""
        from .config import charger_prompt
        r = params["rag"]
        prompt = prompt if prompt is not None else charger_prompt()
        return cls(documents, k=top_k or r["top_k"], answer_threshold=r["seuil_reponse"],
                   citation_ratio=r["citation_ratio"], max_sources=r["max_sources"],
                   system_prompt_tokens=count_tokens(prompt))

    # ------------------------------------------------------------------ index
    def reindex(self) -> None:
        """(Re)construit l'index TF-IDF sur le corpus courant."""
        # n-grammes de caractères (3 à 5) : robustes aux variations morphologiques
        # (« livraison » / « livrée ») et aux fautes de frappe, sans modèle d'embedding externe.
        self.vectorizer = TfidfVectorizer(
            preprocessor=clean_text, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
        )
        corpus_texts = [f"{d['title']}. {d['text']}" for d in self.documents]
        self.doc_matrix = self.vectorizer.fit_transform(corpus_texts)
        self.doc_ids = [d["id"] for d in self.documents]
        self.index_version += 1

    def add_documents(self, docs, reindex: bool = True) -> None:
        existing = set(self.doc_ids)
        self.documents += [dict(d) for d in docs if d["id"] not in existing]
        if reindex:
            self.reindex()

    def remove_documents(self, ids, reindex: bool = True) -> None:
        ids = set(ids)
        self.documents = [d for d in self.documents if d["id"] not in ids]
        if reindex:
            self.reindex()

    def get_document(self, doc_id: str) -> dict | None:
        return next((d for d in self.documents if d["id"] == doc_id), None)

    # -------------------------------------------------------------- retrieval
    def retrieve(self, question: str):
        """Renvoie les k meilleurs (id, score). Tri stable => résultat déterministe."""
        q_vec = self.vectorizer.transform([question])
        scores = (self.doc_matrix @ q_vec.T).toarray().ravel()  # vecteurs L2-normés => cosinus
        order = np.argsort(-scores, kind="stable")[: self.k]
        return [(self.doc_ids[i], float(round(scores[i], 6))) for i in order]

    # ------------------------------------------------------------- génération
    @staticmethod
    def _first_sentences(text: str, n: int = 2) -> str:
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return " ".join(sentences[:n])

    def generate(self, question: str, retrieved) -> tuple[str, list[str]]:
        """Générateur extractif déterministe : reformule le meilleur passage et cite ses sources."""
        if not retrieved or retrieved[0][1] < self.answer_threshold:
            return self.REFUSAL, []
        top_score = retrieved[0][1]
        sources = [doc_id for doc_id, s in retrieved
                   if s >= max(self.answer_threshold, self.citation_ratio * top_score)][: self.max_sources]
        best = self.get_document(sources[0])
        answer = f"{self._first_sentences(best['text'])} (Source : « {best['title']} »)"
        return answer, sources

    # ------------------------------------------------------------------- API
    def answer(self, question: str) -> RAGAnswer:
        retrieved = self.retrieve(question)
        text, sources = self.generate(question, retrieved)
        ctx = self.system_prompt_tokens + sum(count_tokens(self.get_document(i)["text"]) for i, _ in retrieved)
        return RAGAnswer(question=question,
                         retrieved_ids=[r[0] for r in retrieved],
                         retrieved_scores=[r[1] for r in retrieved],
                         answer=text, sources=sources,
                         tokens_question=count_tokens(question), tokens_contexte=ctx,
                         tokens_reponse=count_tokens(text))
