"""
Construit ET exécute le notebook notebooks/projet2_rag_drift.ipynb (sans dépendre de Jupyter).
Les sorties (texte, tableaux, figures) sont enregistrées dans le notebook.

    python tools/build_notebook.py

Dans Jupyter, on peut aussi ouvrir le notebook et faire « Restart & Run All ».
"""
import ast
import base64
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "projet2_rag_drift.ipynb"

M, X = "markdown", "code"
CELLS = [
(M, """# Projet 2 — Surveillance du drift d'un RAG de support client

**MLOps — Monitoring, Drift et IA responsable (ISDIA3, 2026/2027)**

Un assistant RAG répond aux clients à partir d'une base documentaire. Deux choses évoluent : **les questions**
(saisonnalité, nouveau produit) et **le système lui-même** (l'équipe republie une politique et réindexe).
Le RAG peut alors répondre à côté ou citer un document obsolète **sans aucune erreur technique**.

Ce notebook reprend les notions et les outils du cours :

| Notion | Chapitre / TP | Où dans ce projet |
|---|---|---|
| Traces (tokens, latence, transfert humain), drift ou changement ?, `diagnose` / `decide` | TP7 | sections 2, 4, 5 |
| PSI (lecture à 3 niveaux, pièges), KS (statistique D), Wasserstein, Jensen-Shannon, distance cosinus, test A/A, classifieur | Chapitre 7 | section 4 |
| SLI / SLO, budget d'erreur, burn rate, évaluation sur échantillon, coût par tâche réussie | Chapitre 7 | sections 6, 7, 9 |
| Quality Gates, non-régression, registre (versions, tags, alias `candidate` / `champion`), approbation humaine, rollback | Chapitre 4 / TP4 | section 8 |
| RAG en production : index avec état, réindexation, prefill / decode, API FastAPI | Chapitre 5 / TP | sections 1, 2 + `app/main.py` |
| Git + DVC + MLflow : documents dans `data/raw`, prompt versionné, `dvc.yaml`, `dvc_data_hash`, faithfulness | TP2 / TP3 | sections 1, 8 + `dvc.yaml`, `suivi_mlflow.py` |
| Risques → contrôle → test → gate → monitor, RGPD, supervision humaine, processus d'incident | Chapitre 8 / TP8 | sections 2, 8, 11 + `docs/` |

**Scénario (8 semaines × 300 questions)** : S0 référence · S1 normale · S2 *Black Friday* · **S3 l'équipe
réindexe** (politique de retour v2 ajoutée sans retirer la v1, `top_k` 3 → 6) · **S4–S7 lancement de la
VoltaWatch**, absente du corpus."""),
(X, """import sys
sys.path.insert(0, "../src")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 90)

from rag_monitoring import config as C, outils_drift as OD, diagnostic as DG
from rag_monitoring import dashboard as DB, monitoring as M
from rag_monitoring.corpus import BASE_DOCUMENTS
from rag_monitoring.rag import MiniRAG
from rag_monitoring.pipeline import generer_trafic, run_simulation, rejouer_semaine, evaluer_alertes
P = C.P"""),
(M, """## 1. Le mini-RAG simulé

Le sujet prévoit un mini-RAG **simulé et déterministe** fourni par l'enseignant ; ce projet en contient une
version équivalente (`src/rag_monitoring/rag.py`) avec la même interface `answer(question)`.

* **Chaîne d'indexation** (hors ligne) : documents → vectorisation TF-IDF sur n-grammes de caractères → index.
* **Chaîne de requête** (en ligne) : question → top-k passages (cosinus) → générateur extractif → réponse + sources.
* Si le score top-1 est inférieur à 0,22, le RAG **refuse** et la conversation est **transférée à un conseiller**.
* Comme au chapitre 5 : le même « modèle d'embedding » sert à l'index et à la requête, donc toute modification
  du corpus impose une **réindexation**."""),
(X, """rag = MiniRAG.from_params(BASE_DOCUMENTS, P)
for q in ["Comment suivre mon colis ?", "Combien de jours ai-je pour retourner un article ?",
          "Comment connecter la VoltaWatch à mon téléphone ?", "Qui a gagné le match hier soir ?"]:
    r = rag.answer(q)
    print(f"Q : {q}\\n   top-3 : {list(zip(r.retrieved_ids, [round(s, 2) for s in r.retrieved_scores]))}")
    print(f"   tokens question / contexte / réponse : {r.tokens_question} / {r.tokens_contexte} / {r.tokens_reponse}")
    print(f"   R : {r.answer}\\n")"""),
(M, """La question VoltaWatch reçoit la fiche « Créer un compte » (à cause du mot *connecter*) : une réponse
**à côté**, sans aucune erreur technique. Seul le monitoring peut la voir."""),
(M, """## 2. Les traces (format du TP7)

Chaque question produit une ligne de trace : identifiant, horodatage, **versions** (index, `top_k`),
`tokens_question`, `tokens_contexte`, `tokens_reponse`, `latence_ms`, `transfert_humain`, plus les signaux
propres au RAG (documents récupérés, scores, sources, document obsolète cité).

* **Latence simulée** comme au chapitre 5 : base + *prefill* (∝ tokens du contexte) + *decode* (∝ tokens générés).
* **RGPD** : 6 % des clients écrivent leur e-mail ou leur téléphone ; ils sont **masqués avant écriture**.
* Les colonnes `vt_*` (vérité terrain) n'existent que dans la simulation ; le monitoring ne les lit jamais,
  sauf à travers l'**échantillon annoté** chaque semaine (section 7)."""),
(X, """trafic = generer_trafic(P)
results = {pol: run_simulation(pol, trafic, P, verbose=True) for pol in ["revue_humaine", "sans_revue"]}
traces = results["sans_revue"].traces
traces[["id", "timestamp", "index_version", "top_k", "question", "tokens_question", "tokens_contexte",
        "tokens_reponse", "latence_ms", "transfert_humain", "sources"]].head(6)"""),
(X, """traces.loc[traces["question"].str.contains(r"\\[EMAIL\\]|\\[TEL\\]"), "question"].head(4).to_frame()"""),
(M, """Deux politiques sont rejouées sur **exactement le même trafic** :
* `sans_revue` : les alertes sont émises mais personne ne les traite ;
* `revue_humaine` : chaque recommandation de revue est traitée par l'astreinte (section 8).

## 3. Découvrir les données (comme la partie 1 du TP7)

Avant = jours 0 à 20 (S0–S2) ; après = jours 21 à 27 (S3)."""),
(X, """cols = ["tokens_question", "tokens_contexte", "tokens_reponse", "latence_ms", "transfert_humain"]
avant, apres = traces[traces["jour"] <= 20], traces[(traces["jour"] >= 21) & (traces["jour"] <= 27)]
print("p95 latence avant :", round(avant["latence_ms"].quantile(0.95)), "ms  — après :",
      round(apres["latence_ms"].quantile(0.95)), "ms")
pd.DataFrame({"avant": avant[cols].mean(), "après (S3)": apres[cols].mean()}).round(2)"""),
(X, """DB.fig_drift_ou_changement(results["sans_revue"]);"""),
(M, """**Lecture** : `tokens_contexte` et la latence sautent **le jour 21**, exactement à la date de construction de
l'index v2, alors que `tokens_question` (ce que les clients écrivent) ne bouge pas. C'est la signature d'un
**changement** (endogène), pas d'un drift."""),
(M, """## 4. Mesurer le drift

### 4.1 Variables simples (PSI, KS, Wasserstein)

Lecture du PSI du cours : < 0,10 stable ; 0,10 à 0,25 à surveiller ; > 0,25 drift important. Pour KS, on lit
la **statistique D** (taille d'effet) et non la seule p-value, trop sensible aux gros volumes."""),
(X, """ref = traces[traces["semaine"] == 0]
lignes = []
for v in ["tokens_question", "tokens_reponse", "tokens_contexte"]:
    for w in [3, 4]:
        cur = traces[traces["semaine"] == w]
        p = OD.psi(ref[v], cur[v])
        lignes.append({"variable": v, "semaine": f"S{w}", "PSI": round(p, 3), "écart KS (D)": round(OD.ecart_ks(ref[v], cur[v]), 3),
                       "Wasserstein": round(OD.wasserstein(ref[v], cur[v]), 1), "lecture": OD.lecture_psi(p)})
pd.DataFrame(lignes)"""),
(M, """Le PSI de `tokens_contexte` vaut 8,3 en S3 : c'est le **piège n°1 du PSI** (classes vides). La variable est
presque discrète et toute la distribution change de classe. Le PSI dit « drift » sans mesurer son ampleur.
Wasserstein, lui, donne un écart lisible : **+114 tokens de contexte** par question. Les clients, eux,
n'ont pas changé : PSI de `tokens_question` < 0,10.

### 4.2 Le bruit d'échantillonnage : test A/A

Même sans drift, deux échantillons ne donnent jamais une distance nulle. `seuil_bruit` tire deux échantillons
de la référence elle-même, 200 fois, et donne le p95 et le p99 de cet écart « normal »."""),
(X, """emb_ref = OD.embeddings_requetes(ref["question"])
p95, p99 = OD.seuil_bruit(emb_ref)
print(f"Bruit A/A de la distance cosinus : p95 = {p95:.3f}, p99 = {p99:.3f}")
p95, p99 = OD.seuil_bruit(ref["tokens_question"].to_numpy(), OD.psi)
print(f"Bruit A/A du PSI de tokens_question (n = 300) : p95 = {p95:.3f}, p99 = {p99:.3f}")"""),
(M, """Avec 300 requêtes, un PSI de 0,09 sur `tokens_question` peut être du **pur bruit** (p95 du test A/A : 0,084 ;
p99 : 0,110). Le seuil « à surveiller » de 0,10 tombe entre les deux : un dépassement isolé ne suffit pas,
c'est la répétition ou un dépassement de 0,25 qui compte. Le seuil se calibre sur un test A/A, pas sur une valeur recopiée.

### 4.3 Les sujets des questions ont-ils changé ? (embeddings)"""),
(X, """sr = results["sans_revue"].hebdo
sr[["label", "psi_themes", "js_themes", "distance_cosinus", "bruit_distance_p99", "auc_classifieur",
    "taux_nouveaute"]].round(3)"""),
(X, """DB.fig_drift(results);"""),
(M, """**Lecture**

* **S2 (Black Friday)** : la répartition des thèmes change fortement (PSI 0,59), mais le taux de nouveauté
  reste à 4 % : ce sont les **mêmes** questions, en proportions différentes. La distance (0,16) dépasse le
  bruit p99 (0,08). En revanche, l'AUC (0,67) et la nouveauté restent sous leurs seuils : pas de nouveau sujet.
* **S3** : aucun indicateur de requête ne bouge (distance 0,086 ≈ bruit p99) : les clients n'ont pas changé.
* **S4–S7 (VoltaWatch)** : distance 0,28 à 0,44 (3 à 5 fois le bruit), nouveauté 28 à 36 %.
* **L'AUC réagit peu** (0,64 en S4) : seule une fraction *p* ≈ 30 % des requêtes est nouvelle, donc
  AUC ≲ 0,5 + *p*/2 ≈ 0,65 (le cours parle de « 30 % de nouveautés repérées » pour une AUC de 0,65).
  Pour un nouveau sujet minoritaire, le **taux de nouveauté** est plus sensible.
* Erreur à éviter (question Q4 du TP7) : conclure au drift parce que la distance est « différente de 0 ».
  Elle ne l'est jamais : il faut la comparer au bruit A/A."""),
(X, """DB.fig_themes(traces);"""),
(M, """**Part de questions hors périmètre** (demandée par le sujet). Le RAG s'abstient de la même façon pour une
question hors sujet (« quel temps fera-t-il ? ») et pour une question du domaine que le corpus ne couvre pas
(« ma VoltaWatch ne charge pas »). Le conseiller qui reprend la conversation renseigne le **motif du transfert**
(feedback humain, chapitre 7) : on sépare ainsi les deux cas."""),
(X, """DB.fig_perimetre(results);"""),
(X, """sr[["label", "taux_transfert_humain", "part_hors_perimetre", "part_sujet_non_couvert"]].round(3)"""),
(M, """La part hors périmètre reste **stable** (2 à 5 % des questions) : les clients ne posent pas plus de questions hors
sujet. En S4, la hausse des transferts vient **entièrement** de questions du domaine non couvertes (5 % → 27 %),
ce qui oriente la revue vers l'enrichissement du corpus et non vers un filtrage des questions."""),
(M, """## 5. Drift ou changement ? Le détecteur automatique (TP7, partie 4.2)

`diagnose(signaux)` renvoie les alertes, `decide(alertes)` une recommandation. Règle imposée :
**CHANGEMENT_RECENT avec LATENCE_HAUTE ⇒ REVUE_CHANGEMENT** (on regarde d'abord ce qui a changé).
Une alerte ne lance **jamais** d'action automatique : elle déclenche une revue par un humain."""),
(X, """results["revue_humaine"].registre.historique_index()"""),
(X, """sr[["label", "changement_recent", "alertes", "recommandation", "nature"]]"""),
(M, """* **S3** : CHANGEMENT_RECENT + LATENCE_HAUTE + DOCS_OBSOLETES → **REVUE_CHANGEMENT** (changement endogène).
* **S4** : DRIFT_DONNEES + DRIFT_EMBEDDINGS + TRANSFERTS_HAUTS + RECUPERATION_DEGRADEE → **REVUE_DONNEES**
  (drift exogène : les clients parlent d'un sujet que le corpus ignore).
* **S2** : drift seul, sans dégradation → **SURVEILLER**. Un drift n'est pas une panne.

Exemple sur les 4 scénarios types (comme dans le notebook du TP7) :"""),
(X, """base = dict(psi_tokens_question=0.02, psi_themes=0.05, distance_cosinus=0.05, bruit_distance_p99=0.08,
            auc_classifieur=0.52, taux_nouveaute=0.02, psi_tokens_contexte=0.05, changement_recent=False,
            latence_p95_ms=1700, taux_transfert_humain=0.08, baisse_score_top1=0.0,
            taux_sans_doc_pertinent=0.12, part_reponses_obsoletes=0.0)
scenarios = {"a) rien": {}, "b) drift sans dégradation": {"psi_themes": 0.5},
             "c) nouveau sujet + transferts": {"distance_cosinus": 0.3, "taux_nouveaute": 0.3, "taux_transfert_humain": 0.3},
             "d) changement + latence (l'histoire)": {"changement_recent": True, "latence_p95_ms": 2400}}
pd.DataFrame([{"scénario": k, "alertes": DG.diagnose({**base, **v}, P),
               "recommandation": DG.decide(DG.diagnose({**base, **v}, P))} for k, v in scenarios.items()])"""),
(M, """## 6. Santé du RAG et SLO

| SLI | SLO |
|---|---|
| Latence p95 | < 2 s (budget : 5 % des requêtes > 2 s) |
| Conversations transférées à un humain | ≤ 15 % |
| Exactitude sur l'échantillon annoté | ≥ 75 % |

**Burn rate** = taux d'erreur observé / budget d'erreur (> 2 sur une semaine : alerte rapide)."""),
(X, """DB.fig_sli(results);"""),
(X, """sr[["label", "latence_p95_ms", "burn_rate_latence", "taux_transfert_humain", "burn_rate_transfert",
    "burn_rate_transfert_2sem"]].round(2)"""),
(X, """DB.fig_sante(results);"""),
(M, """En S3, le score de similarité **ne baisse pas** (il monte même, 0,47) alors que 5,6 % des réponses citent la
politique obsolète : la v1 correspond parfaitement à la question. **Sans métadonnée de version, cette erreur
est invisible.** C'est un cas proche du *concept drift* : les questions restent identiques, mais la bonne
réponse a changé."""),
(M, """## 7. Évaluation : l'échantillon annoté

En production il n'y a pas de labels en continu. Chaque semaine, 60 questions tirées au hasard sont annotées
par un humain (ici : la vérité terrain). On en déduit l'exactitude (avec un intervalle de confiance à 95 %),
Recall@3 et MRR. La ligne « vérité terrain complète » n'existe que dans la simulation : elle sert à vérifier
que l'échantillon suffit."""),
(X, """DB.fig_qualite(results);"""),
(X, """results["revue_humaine"].hebdo[["label", "n_annotes", "exactitude", "exactitude_ic_bas", "exactitude_ic_haut",
                                 "recall_at_3", "mrr", "vt_exactitude"]].round(3)"""),
(M, """Avec 60 questions, l'intervalle de confiance fait environ ± 10 points : suffisant pour voir la chute de S4
(échantillon : 0,64 à 0,70 selon la politique ; réalité : 0,56 à 0,58), insuffisant pour des écarts de 3 à 4 points.

## 8. Revue humaine, Quality Gates et registre (chapitre 4 / TP4, chapitre 8)

Processus d'incident : **détecter → classer → limiter → analyser → corriger → documenter**.
Toute correction devient une **version candidate** de l'index, qui doit passer les Quality Gates (G1 corpus,
G2 seuils, G3 non-régression, G4 par thème, G5 nouveaux cas, G6 latence) **puis** une approbation humaine
avant de devenir `champion`."""),
(X, """for inc in results["revue_humaine"].incidents:
    print(f"=== {inc['id']} : {inc['recommandation']} — {inc['nature']} (gravité {inc['gravite']})")
    print("Limiter  :", inc["limiter"])
    print("Analyser :", inc["analyse"])
    for e in inc["corriger"]:
        print(f"Corriger : v{e['version']} ({e['motif']}) -> {e['decision']}")
        for g in e["gates_en_echec"]:
            print("           gate en échec :", g)
    print("Résultat :", inc["resultat"], "\\n")"""),
(X, """reg = results["revue_humaine"].registre
pd.DataFrame(reg.get(5)["gates"]["gates"])"""),
(M, """**Traçabilité (TP3)** : chaque version de l'index garde l'empreinte de ses documents et du prompt ;
chaque trace porte `index_version`. On sait donc quels documents, quel prompt et quels paramètres ont produit
une réponse. Les documents sont dans `data/raw/` (suivis par DVC), le prompt dans `prompts/`, le jeu annoté
dans `data/evaluation/questions.yaml` ; `python run_all.py --mlflow` journalise tout dans MLflow."""),
(X, """reg.historique_index()[["version", "date_construction", "motif", "top_k", "hash_documents", "hash_prompt",
                         "validation_status", "alias"]]"""),
(M, """La 1re soumission de l'équipe documentation (v4) est **rejetée par G1** : une fiche sans numéro de version et
une fiche vide. La 2e (v5) passe toutes les gates et est approuvée.

**Les gates auraient bloqué la réindexation de S3** : l'équipe l'a mise en production directement
(anti-pattern « promotion directe » du chapitre 4)."""),
(X, """from rag_monitoring.quality_gates import executer_gates, jeu_de_reference
from rag_monitoring.corpus import POLICY_UPDATE_DOCS
v1 = reg.get(1)["gates"]["metriques"]
s3 = executer_gates(BASE_DOCUMENTS + POLICY_UPDATE_DOCS, 6, P, jeu_de_reference(politique_v2=True), v1)
pd.DataFrame(s3["gates"])"""),
(M, """**Test de la correction** : on rejoue exactement le trafic de S4 avec l'index en service (v3) puis avec
l'index corrigé et approuvé (v5)."""),
(X, """rh = results["revue_humaine"]
avant, apres = rejouer_semaine(rh, trafic, 4, 3), rejouer_semaine(rh, trafic, 4, 5)
res = lambda t: {**M.indicateurs_systeme(t, P), **M.indicateurs_sante(t), **M.qualite_reelle(t)}
pd.DataFrame({"S4 avec v3": res(avant), "S4 avec v5": res(apres)}).loc[
    ["taux_transfert_humain", "taux_sans_doc_pertinent", "score_top1_moyen", "vt_reponses_a_cote", "vt_exactitude",
     "latence_p95_ms"]].round(3)"""),
(M, """## 9. FinOps : coût par tâche réussie

Coût total = coût des tokens (prix fictifs) + coût des conversations reprises par un conseiller (2,50 €).
**Coût par tâche réussie** = coût total / tâches réussies. Deux définitions de « tâche réussie » : proxy de
production (pas de transfert) et estimation corrigée (exactitude de l'échantillon annoté)."""),
(X, """sr[["label", "cout_llm_eur", "cout_transferts_eur", "cout_par_requete_eur",
    "cout_par_tache_reussie_proxy_eur", "cout_par_tache_reussie_estime_eur"]].round(3)"""),
(M, """* **S3** : le coût des tokens augmente de 30 % (`top_k` 6 → contexte plus long), mais le coût par tâche réussie
  *baisse* (0,10 €), car il y a moins de transferts. Pourtant, 5,6 % des réponses sont obsolètes. C'est la
  **circularité** signalée au chapitre 7 : la définition du succès (« pas d'escalade ») ne voit pas la réponse fausse.
* **S4** : le coût par tâche réussie est multiplié par 4,6 (0,22 € → 1,01 €), surtout à cause des transferts humains.

## 10. Le monitoring est-il fiable ?

Avec la vérité terrain complète (disponible uniquement dans la simulation), on définit une dégradation
réelle : exactitude inférieure de 5 points à la référence, OU plus de 2 % de réponses obsolètes, OU SLO de
latence violé. On compare ensuite aux revues demandées."""),
(X, """evaluation = pd.concat([evaluer_alertes(r) for r in results.values()])
evaluation.groupby("politique")["verdict"].value_counts().unstack(fill_value=0)"""),
(M, """**Robustesse** : on rejoue tout avec 5 autres graines (trafic différent)."""),
(X, """import copy
rows, hebdos, traces_graine2 = [], [], None
for seed in range(1, 6):
    p = copy.deepcopy(P); p["simulation"]["seed"] = seed
    tr = generer_trafic(p)
    for pol in ["revue_humaine", "sans_revue"]:
        r = run_simulation(pol, tr, p)
        hebdos.append(r.hebdo.assign(graine=seed, politique=pol))
        if seed == 2 and pol == "sans_revue":
            traces_graine2 = r.traces
        rows.append({"graine": seed, "politique": pol,
                     "recommandations S1→S7": " ".join(x[:9] for x in r.hebdo["recommandation"][1:]),
                     **evaluer_alertes(r)["verdict"].value_counts().to_dict(),
                     "exactitude réelle S7": round(r.hebdo.iloc[-1]["vt_exactitude"], 3)})
pd.DataFrame(rows).fillna(0)"""),
(M, """Sur les 5 graines, le diagnostic est **toujours** REVUE_CHANGEMENT en S3 et REVUE_DONNEES en S4. Avec la revue,
l'exactitude réelle finale est de 87 à 91 %, contre 61 à 67 % sans revue.

Deux graines (2 et 5) montrent une **dégradation manquée en S2** : la qualité réelle baisse de plus de 5 points
sans revue demandée.
Ce n'est pas le RAG qui se dégrade, c'est un **effet de composition** : la livraison est le thème le moins bien
couvert et sa part double. Les indicateurs globaux masquent ce cas (chapitre 4 : « ne pas regarder que la
moyenne ») : il faut décliner les indicateurs **par thème**."""),
(X, """# graine 2 : exactitude réelle par thème en S0 et en S2
log = traces_graine2
log = log[(log["semaine"].isin([0, 2])) & (log["vt_theme"] != "hors_perimetre")]
log.groupby(["vt_theme", "semaine"])["vt_correct"].mean().unstack().round(2).rename(
    columns={0: "exactitude S0", 2: "exactitude S2"})"""),
(M, """**Sensibilité du SLO de transfert** (5 graines, politique sans revue) : fausses alertes sur les semaines
normales (S1–S2) et dégradations manquées (S4–S7) selon le seuil."""),
(X, """h = pd.concat(hebdos)
h = h[h["politique"] == "sans_revue"]
normal, degrade = h[h["week"].isin([1, 2])], h[h["week"].isin([4, 5, 6, 7])]
pd.DataFrame([{"seuil": s, "fausses alertes (/10)": int((normal["taux_transfert_humain"] > s).sum()),
               "ratés (/20)": int((degrade["taux_transfert_humain"] <= s).sum())}
              for s in np.round(np.arange(0.06, 0.32, 0.02), 2)])"""),
(M, """Un seuil trop bas (≤ 8 %) déclenche des fausses alertes sur des semaines normales (le taux de base varie de
6 à 9 % selon la graine) ; un seuil trop haut (≥ 20 %) manque des semaines dégradées. La zone **10 à 18 %**
ne commet aucune erreur sur ces simulations : le SLO retenu (15 %) s'y trouve, avec une marge dans les deux sens."""),
(M, """## 11. IA responsable et conclusion

**Contrôles responsables intégrés** (détail dans `docs/risk-assessment.md`, cadre NIST AI RMF) :
* **RGPD** : e-mails et téléphones masqués avant journalisation (minimisation), testés en CI.
* **Supervision humaine significative** : aucune action automatique ; l'approbateur dispose des gates, de
  l'analyse et du rapport d'incident, et peut rejeter (v4 rejetée).
* **AI Act** : chatbot à risque limité → obligation de transparence (art. 50) ; journalisation et versionnage
  assurent la traçabilité.
* **Équité entre types de demandes** : gate G4 par thème ; l'effet de composition de S2 montre ses limites.

**Décision**
1. Surveiller chaque semaine les SLI (latence, transferts), la santé du RAG, le drift des requêtes (avec seuils
   calibrés par test A/A) et un échantillon annoté.
2. Sur alerte : **revue humaine**, en commençant par « qu'est-ce qui a changé ? » (historique de l'index).
3. Toute nouvelle version de l'index passe par le registre, les Quality Gates et une approbation : la
   réindexation de S3 aurait été bloquée par G1 (version obsolète) et G6 (latence).
4. Après une correction validée, la semaine corrigée devient la nouvelle référence.

**Limites** : RAG simulé (pas de génération libre, donc pas d'hallucination à mesurer ; un vrai LLM demanderait
un suivi de la faithfulness avec un juge LLM calibré) ; embeddings simplifiés (n-grammes hachés) ; latence et
coûts simulés ; seuils calibrés sur la simulation ; échantillon annoté de 60 questions (± 10 points)."""),
]


def _run_cell(code, ns):
    outputs = []
    buf = io.StringIO()
    tree = ast.parse(code)
    last_expr = None
    if tree.body and isinstance(tree.body[-1], ast.Expr) and not code.rstrip().endswith(";"):
        last_expr = ast.Expression(tree.body.pop().value)
    with contextlib.redirect_stdout(buf):
        exec(compile(tree, "<cell>", "exec"), ns)
        value = eval(compile(last_expr, "<cell>", "eval"), ns) if last_expr else None
    if buf.getvalue():
        outputs.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue()})
    for num in plt.get_fignums():
        png = io.BytesIO()
        plt.figure(num).savefig(png, format="png", dpi=100, facecolor="white", bbox_inches="tight")
        outputs.append({"output_type": "display_data", "metadata": {},
                        "data": {"image/png": base64.b64encode(png.getvalue()).decode(), "text/plain": "<Figure>"}})
    plt.close("all")
    if value is not None and not hasattr(value, "savefig"):
        data = {"text/plain": repr(value)}
        if hasattr(value, "_repr_html_"):
            data["text/html"] = value._repr_html_()
        outputs.append({"output_type": "execute_result", "metadata": {}, "data": data})
    return outputs


def build():
    os.chdir(ROOT / "notebooks")
    ns = {"__name__": "__main__"}
    cells, count = [], 0
    for kind, src in CELLS:
        lines = src.splitlines(keepends=True)
        if kind == M:
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
            continue
        count += 1
        print(f"Exécution cellule {count}...", file=sys.stderr)
        outs = _run_cell(src, ns)
        cells.append({"cell_type": "code", "execution_count": count, "metadata": {},
                      "outputs": [dict(o, execution_count=count) if o["output_type"] == "execute_result" else o
                                  for o in outs], "source": lines})
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": sys.version.split()[0]}}}
    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Notebook écrit : {NB_PATH}", file=sys.stderr)


if __name__ == "__main__":
    build()
