# Projet 2 — Surveillance du drift d'un RAG de support client

**Cours :** MLOps — Monitoring, Drift et IA responsable (ISDIA3, 2026/2027)
**Groupe :** _(noms des membres)_
**Reproduire :** `python run_all.py` régénère tous les chiffres, graphiques, rapports d'incident et le tableau de bord.

---

## 1. Problème et objectif

Un assistant RAG répond aux clients à partir d'une base documentaire. Une fois en production, il est exposé à
deux types d'évolution, que le chapitre 7 et le TP7 distinguent :

- un **drift** (exogène) : les clients changent (saisonnalité, nouveau produit) ;
- un **changement** (endogène) : l'équipe modifie le système (corpus, index, paramètres).

Dans les deux cas, le service reste disponible et ne lève aucune erreur, mais il peut **répondre à côté** ou
**citer un document obsolète**. On ne répare pas un drift comme un changement : le monitoring doit donc
détecter, **puis aider à diagnostiquer**, avant qu'un humain décide de l'action.

Objectifs (sujet du projet 2) : mesurer le drift des requêtes et du corpus, suivre 3 à 5 indicateurs de santé
dans un tableau de bord, rejouer le lancement d'un produit absent du corpus et tester l'action corrective
(mise à jour et réindexation).

## 2. Système et protocole

### 2.1 Le mini-RAG
Version équivalente au mini-RAG fourni (`src/rag_monitoring/rag.py`), simulée et déterministe :
retriever TF-IDF sur n-grammes de caractères (cosinus, `top_k` = 3), générateur extractif qui cite ses sources.
Si le score top-1 est inférieur à 0,22, il refuse et **transfère la conversation à un conseiller**.
Corpus : 22 fiches sur 6 thèmes, chacune avec une **métadonnée de version**.

### 2.2 Traces (format du TP7)
Une ligne par question : identifiant, horodatage, **version de l'index**, `top_k`, `tokens_question`,
`tokens_contexte`, `tokens_reponse`, `latence_ms`, `transfert_humain`, plus les signaux du RAG (documents,
scores, sources, document obsolète cité). La latence est simulée comme au chapitre 5 :
base + *prefill* (4 ms par token de contexte) + *decode* (6 ms par token généré) + bruit log-normal.
**RGPD** : 6 % des clients écrivent un e-mail ou un téléphone ; ils sont masqués **avant** écriture.

### 2.3 Scénario (8 semaines × 300 questions)

| Semaine | Événement | Nature attendue |
|---|---|---|
| S0 | référence | — |
| S1 | semaine normale | rien (contrôle des fausses alertes) |
| S2 | *Black Friday* : la livraison passe de 25 % à 48 % des questions | drift sans dégradation |
| S3 | l'équipe publie la politique de retour v2 et **réindexe** : v2 ajoutée, v1 non retirée, `top_k` 3 → 6, mise en production directe | **changement** |
| S4–S7 | lancement de la montre **VoltaWatch**, absente du corpus (25 à 35 % des questions) | **drift** + dégradation |

Deux politiques sont rejouées sur **le même trafic** : *alertes non traitées* et *revue humaine + correction*.
La vérité terrain (colonnes `vt_*`) n'est utilisée que (a) sur un **échantillon annoté** de 60 questions par
semaine, comme en production, et (b) pour valider le monitoring a posteriori.

## 3. Indicateurs (chapitres 7 et 4)

| Niveau (chap. 7) | Indicateur | Seuil / SLO |
|---|---|---|
| API / serving | Latence p95 | SLO < 2 s (budget : 5 % des requêtes > 2 s) |
| Métier | Conversations transférées à un humain | SLO ≤ 15 % ; burn rate |
| Métier / FinOps | Coût par tâche réussie | suivi |
| LLM / RAG | Score moyen de récupération top-1 | baisse > 15 % |
| LLM / RAG | Questions sans document pertinent (top-1 < 0,30) | > 25 % |
| LLM / RAG | Réponses citant un document obsolète | > 2 % |
| Évaluation | Exactitude, Recall@3, MRR sur l'échantillon annoté (IC 95 % de Wilson) | SLO exactitude ≥ 75 % |
| Données (requêtes) | PSI, écart KS (D), Wasserstein sur `tokens_question` ; PSI et Jensen-Shannon sur les thèmes | PSI : < 0,10 stable ; 0,10–0,25 à surveiller ; > 0,25 drift |
| Données (embeddings) | Distance cosinus des centroïdes vs **bruit A/A** (p99) ; AUC du classifieur ; taux de requêtes nouvelles | distance > p99 ET (AUC > 0,70 OU nouveauté > 10 %) |
| Système / corpus | PSI de `tokens_contexte` ; écart KS du score top-1 | — |

Les seuils sont fixés dans `params.yaml` **avant** l'expérience. Les seuils de bruit sont **calibrés par test
A/A** (`seuil_bruit`), pas recopiés : avec 300 requêtes, le p99 du PSI de `tokens_question` entre deux
échantillons de la même semaine vaut 0,11, et celui de la distance cosinus 0,082.

## 4. Résultats

### 4.1 Tableau hebdomadaire (alertes non traitées)

| Sem. | Index | p95 | Transferts | Obsolètes | PSI thèmes | Distance (bruit p99 = 0,082) | Nouveauté | Exactitude échantillon | Exactitude réelle* |
|---|---|---|---|---|---|---|---|---|---|
| S0 | v1 | 1,76 s | 8 % | 0 % | — | — | — | 90 % | 86 % |
| S1 | v1 | 1,78 s | 9 % | 0 % | 0,09 | 0,075 | 2 % | 81 % | 86 % |
| S2 | v1 | 1,76 s | 9 % | 0 % | **0,59** | **0,161** | 4 % | 83 % | 84 % |
| S3 | v2 | **2,32 s** | 4 % | **5,6 %** | 0,15 | 0,086 | 0 % | 88 % | 84 % |
| S4 | v2 | **2,28 s** | **29 %** | **4,7 %** | **0,34** | **0,347** | **31 %** | 64 % | 56 % |
| S5 | v2 | **2,28 s** | **31 %** | **2,4 %** | **0,46** | **0,439** | **36 %** | 54 % | 55 % |
| S6 | v2 | **2,27 s** | **26 %** | **2,7 %** | **0,30** | **0,331** | **32 %** | 62 % | 57 % |
| S7 | v2 | **2,26 s** | **22 %** | **5,5 %** | **0,27** | **0,282** | **28 %** | 61 % | 61 % |

_En gras : seuil ou SLO franchi. * Vérité terrain complète, disponible uniquement dans la simulation._

![SLI / SLO](outputs/fig_sli.png)

### 4.2 Drift ou changement ? (S3)

![Drift ou changement](outputs/fig_drift_ou_changement.png)

| Variable | Avant (j. 0–20) | Après (S3) | PSI | écart KS (D) | Wasserstein | Lecture |
|---|---|---|---|---|---|---|
| `tokens_question` (clients) | 11,0 | 11,0 | 0,045 | 0,08 | 0,3 token | stable |
| `tokens_contexte` (système) | 259 | 373 | 8,3 | 1,00 | **+114 tokens** | drift important |
| Latence p95 | 1,76 s | 2,32 s | | | | SLO violé |

Le saut de `tokens_contexte` et de la latence commence **le jour 21**, date exacte de construction de l'index v2
dans `historique_index`, alors que les questions des clients n'ont pas changé (PSI 0,045 ; distance 0,086 ≈ bruit).
Le diagnostic est donc un **changement** : `diagnose` émet CHANGEMENT_RECENT + LATENCE_HAUTE + DOCS_OBSOLETES et
`decide` applique la règle imposée du TP7 → **REVUE_CHANGEMENT**.

Deux remarques :
- le PSI de `tokens_contexte` (8,3) illustre le **piège des classes vides** du chapitre 7 : il signale un drift
  mais n'en mesure pas l'ampleur ; Wasserstein donne un écart lisible dans l'unité de la variable ;
- les citations obsolètes (5,6 % des réponses ; 89 % des questions sur la politique de retour citent la v1
  parmi leurs sources, et un tiers reçoivent « 14 jours » comme réponse principale)
  sont **invisibles dans le score de similarité**, qui monte même (0,47). Les questions n'ont pas changé, mais la
  bonne réponse, si : c'est un cas proche du *concept drift*, détectable seulement grâce au **versionnage** des documents.

### 4.3 Drift des requêtes (S2, S4)

![Drift](outputs/fig_drift.png)

- **S2 (Black Friday)** : PSI des thèmes 0,59 et distance 0,16 (2 fois le bruit), mais nouveauté de 4 % et
  AUC de 0,67 : les mêmes questions, dans d'autres proportions. Aucun indicateur de santé n'est touché →
  **SURVEILLER**. Un drift n'est pas une dégradation.
- **S4 (VoltaWatch)** : distance 0,35 (4 fois le bruit), 31 % de requêtes nouvelles, transferts 29 %, score
  top-1 en baisse de 17 % → **REVUE_DONNEES** (drift exogène + dégradation).
- **L'AUC du classifieur réagit peu** (0,64 en S4) : seules ~30 % des requêtes sont nouvelles, donc
  AUC ≲ 0,5 + 0,30/2 ≈ 0,65, comme dans l'exemple du cours (« AUC 0,65 : 30 % de nouveautés »). Pour un nouveau
  sujet minoritaire, le taux de nouveauté est plus sensible.

**Part de questions hors périmètre.** Le RAG s'abstient de la même façon pour une question hors sujet et pour une
question du domaine que le corpus ne couvre pas. Le conseiller qui reprend la conversation renseigne le motif du
transfert (feedback humain), ce qui sépare les deux cas :

| Semaine | Transferts | dont hors périmètre | dont sujet du domaine non couvert |
|---|---|---|---|
| S0 | 8,0 % | 3,0 % | 5,0 % |
| S2 | 9,3 % | 2,7 % | 6,7 % |
| S4 | 28,7 % | 2,3 % | **26,3 %** |
| S7 (sans revue) | 21,7 % | 2,0 % | 19,7 % |

La part hors périmètre reste stable (2 à 5 %) : la hausse de S4 vient entièrement du sujet manquant, ce qui
oriente la revue vers l'enrichissement du corpus.

![Motifs de transfert](outputs/fig_perimetre.png)

### 4.4 Santé et évaluation

![Santé](outputs/fig_sante.png)

![Évaluation](outputs/fig_qualite.png)

L'échantillon annoté (60 questions, IC 95 % d'environ ± 10 points) suffit à détecter la chute de S4
(64 à 70 % sur l'échantillon, 56 à 58 % en réalité selon la politique). Il ne suffit pas pour des écarts de 3 à 4 points.

### 4.5 FinOps

| Semaine | Coût tokens | Coût transferts | Coût par tâche réussie (proxy « pas de transfert ») | Coût par tâche réussie (estimé avec l'échantillon) |
|---|---|---|---|---|
| S0 | 0,071 € | 60,0 € | 0,22 € | 0,22 € |
| S3 | **0,092 € (+30 %)** | 30,0 € | **0,10 €** | 0,11 € |
| S4 | 0,089 € | 215,0 € | **1,01 €** | 1,11 € |

En S3, l'indicateur s'améliore alors que des clients reçoivent un délai de retour faux : c'est la **circularité**
signalée au chapitre 7 (la définition du succès, « pas d'escalade », ne voit pas une réponse fausse). En S4, le
coût par tâche réussie est multiplié par 4,6, surtout à cause des conversations reprises par un conseiller.

## 5. Revue humaine, Quality Gates et correction (chapitres 4 et 8)

Aucune alerte ne déclenche d'action automatique. Chaque recommandation de revue ouvre un incident traité selon
le processus du chapitre 8 (**détecter → classer → limiter → analyser → corriger → documenter**). Toute
correction devient une **version candidate** de l'index dans le registre, qui doit passer les Quality Gates puis
une **approbation humaine** avant de prendre l'alias `champion`.

| Gate | Mesure | Seuil |
|---|---|---|
| G1 | Validation du corpus : champs obligatoires, doublons, **versions remplacées encore indexées** | 0 problème |
| G2 | Retrieval (Recall@3) et génération (exactitude, faithfulness) évalués séparément sur le jeu de référence annoté `data/evaluation/questions.yaml` (70 cas, dont 4 d'abstention) | ≥ 0,85 ; ≥ 0,80 ; ≥ 0,90 |
| G3 | Non-régression : métrique du candidat ≥ métrique du champion − 0,05 | — |
| G4 | Exactitude dans **chaque** thème | ≥ 0,60 |
| G5 | Exactitude sur les nouveaux cas (VoltaWatch, 12 cas) | ≥ 0,80 |
| G6 | Latence p95 estimée | ≤ 2 s |

| Incident | Classement | Limiter | Analyser | Corriger | Résultat |
|---|---|---|---|---|---|
| **INC-S3** | changement (endogène), gravité élevée | Retour arrière vers v1 **écarté** : v1 ne contient que l'ancienne politique | Comparaison v2 / v1 dans `historique_index` : `top_k` 3 → 6, RET-01 non retiré | v3 (RET-01 retiré, `top_k` = 3) : toutes les gates passent → approuvée | S4 : p95 1,77 s ; 0 % d'obsolètes |
| **INC-S4** | drift (exogène), gravité élevée | Transfert vers un conseiller déjà actif | Termes émergents : `voltawatch`, `montre`, `charge`, `appairage`, `bluetooth` | v4 (1re soumission) **rejetée par G1** (fiche sans version, fiche vide) ; v5 corrigée : toutes les gates passent (G5 = 0,92) → approuvée | S5 : transferts 4 % ; exactitude réelle 91 % |

**Les gates auraient bloqué la réindexation de S3** : rejouée sur le candidat v2, G1 échoue (RET-01 remplacé mais
toujours indexé) et G6 aussi (latence p95 estimée > 2 s). L'incident vient d'une **promotion directe**, l'anti-pattern
du chapitre 4. Après une correction validée (S5 : aucune alerte de santé), la semaine devient la **nouvelle référence**
de drift : le nouveau produit fait désormais partie du « normal ».

**Test de la correction** : on rejoue exactement le trafic de S4 avec l'index en service (v3), puis avec l'index corrigé (v5).

| S4 rejoué | v3 | v5 |
|---|---|---|
| Transferts à un humain | 29,0 % | 6,7 % |
| Sans document pertinent | 38,0 % | 15,0 % |
| Réponses « à côté » | 14,0 % | 7,7 % |
| **Exactitude réelle** | **58,4 %** | **87,7 %** |

![Rejeu](outputs/fig_rejeu.png)

## 6. Le monitoring est-il fiable ?

Dégradation réelle (vérité terrain) : exactitude inférieure de plus de 5 points à S0, OU plus de 2 % de réponses
obsolètes, OU SLO de latence violé.

| Politique | Vraies alertes | Fausses alertes | Dégradations manquées | RAS correct |
|---|---|---|---|---|
| Alertes non traitées | 5 (S3–S7) | 0 | 0 | 2 |
| Revue humaine + correction | 2 (S3, S4) | 0 | 0 | 5 |

**Robustesse (5 autres graines)** : le diagnostic est toujours REVUE_CHANGEMENT en S3 et REVUE_DONNEES en S4.
Exactitude réelle finale (S7) : 87 à 91 % avec revue, 61 à 67 % sans. Deux graines révèlent une **dégradation
manquée en S2** : la qualité baisse de plus de 5 points sans revue demandée. C'est un **effet de composition** :
la livraison est le thème le moins bien couvert (exactitude d'environ 0,70) et sa part double. Les indicateurs
globaux le masquent (chapitre 4 : « ne pas regarder que la moyenne ») ; il faut les décliner **par thème**.

**Sensibilité du SLO de transfert** (5 graines) : aucune erreur pour un seuil entre 10 et 18 % ; ≤ 8 % donne
des fausses alertes (le taux normal varie de 6 à 9 %), ≥ 20 % manque des semaines dégradées. Le SLO de 15 % est au
milieu de cette zone.

## 7. IA responsable (chapitre 8)

Analyse complète dans `docs/risk-assessment.md` (NIST AI RMF : risque → contrôle → test → gate → monitor).

- **RGPD** : masquage des e-mails et téléphones avant journalisation (minimisation), testé en CI.
- **Supervision humaine significative** : l'approbateur dispose des gates, de l'analyse et du rapport d'incident, et
  peut rejeter (v4 rejetée). Les rôles sont définis (astreinte, équipe documentation, responsable support).
- **AI Act** : un chatbot de support est à risque limité (obligation de transparence, art. 50) ; la journalisation
  et le versionnage assurent la traçabilité.
- **Documentation** : fiche système (`docs/system-card.md`), SLO et procédure d'astreinte (`docs/slo-runbook.md`),
  rapports d'incident générés (`docs/incidents/`).

## 8. Versionnement, traçabilité et mise en production (TP2, TP3, chapitres 4 et 5)

- **Git + DVC + MLflow, comme au TP3** : documents sources dans `data/raw/` (suivis par DVC), prompt du
  générateur dans `prompts/`, jeu annoté dans `data/evaluation/questions.yaml`, paramètres dans `params.yaml`.
  Le pipeline `dvc.yaml` enchaîne `validate` (schéma du corpus, réponses attendues existantes, variables du
  prompt) puis `monitor` (simulation complète) ; `dvc exp run -S slo.taux_transfert_max=0.10` teste un seuil
  sans modifier `params.yaml`. `python run_all.py --mlflow` journalise un run par politique (paramètres,
  `dvc_data_hash`, empreinte du prompt, métriques par semaine, artefacts) et un run par version de l'index.
- **Traçabilité d'une réponse** : chaque trace porte `index_version` ; chaque version du registre garde
  l'empreinte de ses documents et du prompt. On sait donc quels documents, quel prompt et quels paramètres ont
  produit une réponse donnée (question de synthèse du TP3).
- **Faithfulness** (TP3) : part des mots de la réponse présents dans le contexte récupéré. Elle vaut 1,0 ici,
  car le générateur est extractif ; avec un vrai LLM, c'est elle qui détecterait les hallucinations.

- **API FastAPI** (`app/main.py`) : `/health`, `/ready` (503 tant que l'index n'est pas chargé), `/version`, `/rag`,
  `/monitoring/hebdo`, `/dashboard`. L'index est chargé une fois dans `lifespan`, depuis le registre, par son alias
  (`INDEX_ALIAS=champion`). Chaque appel écrit une trace anonymisée.
- **Dockerfile** : dépendances avant le code (cache des couches), utilisateur non root, configuration par variables
  d'environnement.
- **CI GitHub Actions** : ruff, tests unitaires, données, système et API, bandit, exécution complète, artefacts.
- **Registre** : versions + tags (`validation_status`, `approval_status`) + alias (`candidate`, `champion`) ;
  rollback ; journalisation MLflow facultative (`python run_all.py --mlflow`).

## 9. Décision finale

1. **Surveiller chaque semaine** les SLI (latence, transferts), la santé du RAG, le drift des requêtes (seuils
   calibrés par test A/A) et un échantillon annoté.
2. **Sur alerte : revue humaine**, en commençant par « qu'est-ce qui a changé ? » (historique de l'index). Un drift
   seul (Black Friday) se surveille, il ne se corrige pas.
3. **Aucune version d'index sans registre, Quality Gates et approbation.** La promotion directe de S3 a coûté une
   semaine de réponses obsolètes et de latence hors SLO ; G1 et G6 l'auraient bloquée.
4. **Versionner le corpus** et retirer automatiquement les versions remplacées ; mettre à jour le **jeu de
   référence** en même temps que le corpus (la bonne réponse change avec la politique).
5. **Décliner les indicateurs par thème** pour repérer un déplacement du trafic vers un sujet mal couvert.

## 10. Limites

- RAG simulé : pas de génération libre, donc pas d'hallucination à mesurer. Un vrai LLM demanderait un suivi de la
  *faithfulness* (juge LLM calibré sur des annotations humaines, accord mesuré par le κ de Cohen).
- Représentations vectorielles simplifiées (n-grammes hachés) ; un modèle d'embedding capterait mieux les
  paraphrases, mais il faudrait recalibrer les seuils (et réindexer à chaque changement de modèle).
- Latence et coûts simulés ; seuils calibrés sur la simulation.
- Échantillon annoté de 60 questions : ± 10 points.
- Revue humaine et équipe documentation simulées : les fiches VoltaWatch sont pré-écrites.
- API non testée en charge (p50/p95/p99, nombre de réplicas : voir le TP du chapitre 5).
