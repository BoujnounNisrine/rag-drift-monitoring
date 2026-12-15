# Projet 2 — Surveillance du drift d'un RAG de support client

Mini-système MLOps qui **surveille** un assistant RAG de support client, **diagnostique** si une dégradation
vient d'un drift (les clients changent) ou d'un changement (l'équipe a modifié le système), **déclenche une revue
humaine**, puis **corrige** via un registre de versions de l'index, des Quality Gates et une approbation.

Cours *MLOps — Monitoring, Drift et IA responsable*, ISDIA3, 2026/2027. Le projet reprend les outils et méthodes
des chapitres 4, 5, 7, 8 et des TP2 (DVC), TP3 (RAG versionné), TP4, TP chap. 5, TP7 et TP8 (correspondances dans
le notebook, section 0).

## Démarrage rapide

```bash
python -m venv .venv
source .venv/bin/activate              # Windows : .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py                      # simulation + monitoring + revues + tableau de bord (~10 s)
pytest -v                              # tests unitaires, données, système, API
ruff check .                           # lint
```

Ouvrez **`outputs/dashboard.html`** dans un navigateur.

Notebook commenté (déjà exécuté) : `pip install jupyter` puis `jupyter notebook notebooks/projet2_rag_drift.ipynb`.
Le régénérer sans Jupyter : `python tools/build_notebook.py` (~30 s).

## Versionnement et traçabilité (TP2 / TP3)

| Outil | Rôle dans ce projet |
|---|---|
| **Git** | code, `params.yaml`, prompt (`prompts/`), jeu annoté (`data/evaluation/questions.yaml`), `dvc.yaml`, `dvc.lock`, fichiers `.dvc` |
| **DVC** | documents sources (`data/raw/`), pipeline `validate` → `monitor`, sorties et métriques |
| **MLflow** | paramètres, empreinte des données (`dvc_data_hash`) et du prompt, métriques hebdomadaires, artefacts ; un run par version de l'index |

```bash
git init && dvc init
dvc add data/raw                         # les documents sont suivis par DVC, data/raw.dvc par Git
git add data/raw.dvc .gitignore dvc.yaml params.yaml prompts data/evaluation
git commit -m "data: corpus support client v1"

dvc repro                                # validate -> monitor ; seules les étapes modifiées sont rejouées
dvc metrics show                         # outputs/metrics.json
git add dvc.lock && git commit -m "pipeline: first dvc repro"

dvc exp run -n slo10 -S slo.taux_transfert_max=0.10   # expérience isolée sur un seuil
dvc exp show

export MLFLOW_TRACKING_URI=http://127.0.0.1:5000      # mlflow server --host 127.0.0.1 --port 5000
python run_all.py --mlflow
```

Chaque version de l'index enregistre l'empreinte de ses documents (`hash_documents`) et du prompt
(`hash_prompt`) ; chaque trace porte `index_version`. On peut donc répondre à la question du TP3 :
« quels documents, quel découpage, quel prompt et quel modèle ont produit cette réponse ? ».
Les fiches font 25 à 45 mots : une fiche = un passage indexé (pas de découpage supplémentaire).

**CI et DVC** : sans remote DVC, le runner GitHub ne peut pas récupérer `data/raw` après `dvc add`.
Configurez un remote (`dvc remote add`, puis `dvc pull` dans le workflow) ou laissez ces petits fichiers
YAML dans Git.

## API (chapitre 5)

```bash
python run_all.py                                        # crée outputs/registre_index.json
PYTHONPATH=src uvicorn app.main:app --host 0.0.0.0 --port 8000
```

| Endpoint | Rôle |
|---|---|
| `GET /health` | le processus répond-il ? (liveness) |
| `GET /ready` | l'index est-il chargé ? 503 sinon (readiness) |
| `GET /version` | version de l'index servie (alias `champion` du registre) |
| `POST /rag` | `{"question": "Comment suivre mon colis ?"}` → réponse, sources, scores, trace anonymisée |
| `GET /monitoring/hebdo` | indicateurs hebdomadaires |
| `GET /dashboard` | tableau de bord |
| `GET /docs` | documentation interactive |

```bash
curl -X POST http://localhost:8000/rag -H "Content-Type: application/json" \
     -d '{"question": "Comment connecter la VoltaWatch à mon téléphone ?"}'
```

Docker (après `python run_all.py`) :

```bash
docker build -t rag-support:2.0.0 .
docker run --rm -p 8000:8000 rag-support:2.0.0
docker run --rm -p 8000:8000 -e INDEX_ALIAS=candidate rag-support:2.0.0   # servir la version candidate
```

## Structure

```
.
├── params.yaml                    # TOUS les paramètres et seuils (SLO, drift, gates), fixés avant l'expérience
├── dvc.yaml                       # pipeline DVC : validate -> monitor (TP2 / TP3)
├── run_all.py                     # point d'entrée : relance tout ; --valider ; --mlflow
├── data/raw/                      # documents sources (corpus_base, politique_retour_v2, fiches_voltawatch) - DVC
├── data/evaluation/questions.yaml # jeu de référence annoté (golden set), versionné avec le corpus
├── prompts/assistant_support.txt  # prompt du générateur, versionné (TP3)
├── RAPPORT.md                     # rapport (protocole, résultats chiffrés, décision, limites)
├── src/rag_monitoring/
│   ├── corpus.py                  # base documentaire versionnée (+ politique v2, + fiches VoltaWatch)
│   ├── rag.py                     # mini-RAG simulé et déterministe (comptage des tokens)
│   ├── traffic.py                 # questions clients simulées (avec données personnelles à masquer)
│   ├── traces.py                  # logs au format du TP7 + latence simulée + anonymisation RGPD
│   ├── outils_drift.py            # psi, ecart_ks, wasserstein, jensen_shannon, distance_cosinus,
│   │                              #   seuil_bruit (test A/A), auc_classifieur, taux_nouveaute
│   ├── monitoring.py              # SLI/SLO, burn rate, santé, drift, échantillon annoté, FinOps
│   ├── diagnostic.py              # diagnose(signaux) -> alertes ; decide(alertes) -> recommandation
│   ├── quality_gates.py           # G1 corpus, G2 seuils (Recall@3, exactitude, faithfulness), G3 à G6
│   ├── registre.py                # versions de l'index (+ empreintes documents/prompt), alias, rollback
│   ├── suivi_mlflow.py            # traçabilité MLflow (paramètres, dvc_data_hash, métriques, artefacts)
│   ├── valider_donnees.py         # stage « validate » du pipeline DVC
│   ├── pipeline.py                # boucle hebdomadaire, revue humaine, processus d'incident
│   ├── dashboard.py               # graphiques + tableau de bord HTML
│   └── config.py                  # lecture de params.yaml + scénario sur 8 semaines
├── app/main.py                    # API FastAPI
├── Dockerfile, requirements-api.txt
├── .github/workflows/mlops-ci.yml # CI : ruff, pytest, bandit, run_all, image Docker
├── tests/                         # test_unit, test_data, test_system, test_api
├── docs/
│   ├── risk-assessment.md         # risques -> contrôle -> test -> gate -> monitor (NIST AI RMF)
│   ├── system-card.md             # fiche système (usage, performances, limites, surveillance)
│   ├── slo-runbook.md             # SLO et procédure d'astreinte
│   └── incidents/INC-S3.md, INC-S4.md   # rapports d'incident (générés)
├── notebooks/projet2_rag_drift.ipynb
└── tools/build_notebook.py
```

## Scénario

| Semaine | Événement | Diagnostic attendu |
|---|---|---|
| S0 | référence | — |
| S1 | semaine normale | AUCUNE_ACTION |
| S2 | Black Friday | SURVEILLER (drift sans dégradation) |
| S3 | l'équipe réindexe (politique v2 sans retirer v1, `top_k` 3 → 6) | REVUE_CHANGEMENT |
| S4–S7 | lancement de la VoltaWatch, absente du corpus | REVUE_DONNEES |

## Résultats principaux

- Aucune fausse alerte ni dégradation manquée sur le scénario principal.
- La part de questions hors périmètre reste stable (2 à 5 %) ; la hausse des transferts de S4 vient d'un sujet du
  domaine non couvert (5 % → 27 %), identifié grâce au motif de transfert renseigné par les conseillers.
- S3 est diagnostiqué comme un **changement** : `tokens_contexte` et la latence sautent à la date de l'index v2,
  alors que `tokens_question` ne bouge pas (règle du TP7 : CHANGEMENT_RECENT + LATENCE_HAUTE ⇒ REVUE_CHANGEMENT).
- Les Quality Gates rejettent la 1re soumission de documentation (fiche sans version, fiche vide) et auraient
  bloqué la réindexation de S3.
- Rejeu du trafic de S4 avec l'index corrigé : exactitude **58 % → 88 %**, transferts **29 % → 7 %**.

## Utiliser le mini-RAG de l'enseignant

Le projet ne dépend que de `answer(question)` et de son format de sortie (`RAGAnswer` : documents récupérés,
scores, réponse, sources, tokens). Écrivez un adaptateur qui expose cette méthode et le constructeur
`from_params(documents, params, top_k)`, puis remplacez `MiniRAG` dans `pipeline.py` et `app/main.py`.
Recalibrez ensuite les seuils de score (`seuil_reponse`, `seuil_pertinence`) et de latence dans `params.yaml`.

## Reproductibilité

Graine fixe (`params.yaml`), RAG déterministe, aucun accès réseau ni LLM : les résultats sont identiques à chaque
exécution. Versions des bibliothèques : `requirements.txt`.
