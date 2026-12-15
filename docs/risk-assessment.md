# Analyse de risques — RAG de support client

_Cadre : NIST AI RMF 1.0 (Govern, Map, Measure, Manage). Chaque risque est relié à un contrôle, un test,
une gate et un indicateur de monitoring (chapitre 8 : « de l'éthique à l'ingénierie »)._

## 1. Contexte (MAP)

| Élément | Description |
|---|---|
| Système | Assistant RAG qui répond aux clients à partir de la base documentaire (FAQ, conditions, procédures) |
| Décision automatisée | Aucune décision juridique : le système informe. En cas de doute (score < 0,22), il transfère à un conseiller humain |
| Classification AI Act | Risque limité : obligation de transparence (art. 50) — informer le client qu'il échange avec une IA. Pas de système à haut risque (Annexe III non concernée) |
| Données personnelles | Les clients écrivent parfois leur e-mail ou leur téléphone dans la question → masqués avant journalisation (RGPD : minimisation) |

### Parties prenantes et dommages possibles

| Partie prenante | Dommage possible |
|---|---|
| Client | Reçoit une information fausse ou obsolète (ex. délai de retour de 14 jours au lieu de 30) et perd un droit |
| Conseiller support | Surcharge si le taux de transfert explose (S4 : 29 % au lieu de 8 %) |
| Entreprise | Litiges, perte de confiance, coût par tâche réussie multiplié par 4 à 5 (S4) |
| Équipe documentation | Doit réagir vite à un nouveau produit sans visibilité sur les questions |

## 2. Risques → contrôles → tests → gates → monitoring (MEASURE / MANAGE)

| # | Niveau | Risque | Gravité | Proba. | Détectabilité | Contrôle | Test | Gate | Monitor |
|---|---|---|---|---|---|---|---|---|---|
| R1 | Données | Une version obsolète d'une politique reste indexée | forte | moyenne | **faible** sans versionnage | Métadonnée `version` / `replaces` sur chaque document | `valider_corpus` détecte une version remplacée encore indexée | G1 bloquante | Part de réponses citant un document obsolète > 2 % |
| R2 | Données | Nouveau sujet absent du corpus (lancement produit) | forte | forte | moyenne | Revue des termes émergents des questions sans réponse | `termes_emergents` sur les traces | G5 : exactitude ≥ 0,80 sur les nouveaux cas | Taux de transfert (SLO 15 %), taux de nouveauté, AUC |
| R3 | Modèle / système | Changement de configuration non évalué (top_k, chunking) | moyenne | moyenne | forte si on regarde l'historique de l'index | Toute version d'index passe par le registre | Comparaison des dates de `historique_index` avec la date du saut | G3 non-régression, G6 latence p95 | Latence p95 (SLO 2 s), PSI tokens_contexte |
| R4 | Modèle / système | Qualité moyenne correcte mais un thème mal servi | moyenne | forte | faible (masqué par la moyenne) | Mesure par thème | Exactitude par thème sur le jeu de référence | G4 : ≥ 0,60 dans chaque thème | Score de récupération par thème |
| R5 | Données | Fuite de données personnelles dans les logs | forte | forte (6 % des questions) | forte | Masquage e-mail / téléphone avant écriture | `test_masquage_donnees_personnelles`, `test_schema_et_anonymisation_des_traces` | Test CI bloquant | Contrôle périodique : aucune « @ » dans les traces |
| R6 | Organisation | Action automatique erronée sur une fausse alerte | moyenne | faible | — | Une alerte déclenche une revue humaine, jamais une action | `test_aucune_action_automatique_sans_revue` | Approbation humaine pour passer `champion` | Journal des revues (docs/incidents) |
| R7 | Organisation | Promotion directe sans contrôle (anti-pattern) | forte | moyenne | forte a posteriori | Seul l'alias `champion` du registre est servi par l'API | `test_gates_auraient_bloque_la_reindexation_de_S3` | G1 à G6 + approbation | CHANGEMENT_RECENT dans le diagnostic |
| R8 | Organisation | Indicateur de succès trompeur (circularité) | moyenne | moyenne | faible | Deux définitions de « tâche réussie » | Comparaison proxy / échantillon annoté | — | Coût par tâche réussie (proxy et estimé) |

## 3. Gouvernance (GOVERN)

| Rôle | Responsabilité |
|---|---|
| Astreinte MLOps | Lit les alertes, mène le diagnostic (drift ou changement ?), propose une correction |
| Équipe documentation | Rédige les fiches manquantes ; ses soumissions passent les Quality Gates |
| Responsable support (approbateur) | Approuve le passage `candidate` → `champion` ; peut demander un retour arrière |
| Comité (cas critiques) | Saisi si un incident touche des droits des clients (ex. information erronée sur un délai légal) |

**Supervision humaine significative** : l'approbateur dispose des métriques des gates, de l'analyse et du
rapport d'incident ; il peut rejeter. **Mode dégradé** prévu : transfert systématique vers un conseiller
(`seuil_reponse` relevé) ou retour à la dernière version approuvée (`RegistreIndex.rollback`).

## 4. Risques résiduels

- La vérité terrain n'existe que sur l'échantillon annoté (60 questions par semaine, IC 95 % d'environ ± 10 points).
- Le générateur est extractif : en production, un vrai LLM ajouterait un risque d'hallucination à surveiller
  (faithfulness, juge LLM calibré sur annotations humaines).
- Les seuils sont calibrés sur la simulation ; ils doivent être réévalués sur un historique réel.
