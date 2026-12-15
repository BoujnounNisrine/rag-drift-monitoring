# SLO et procédure d'astreinte (runbook)

## SLI / SLO
| SLI (mesuré) | SLO (objectif) | Budget d'erreur | Source |
|---|---|---|---|
| Latence p95 de l'attente du client | < 2 s | 5 % des requêtes > 2 s | traces `latence_ms` |
| Conversations transférées à un conseiller | ≤ 15 % | 15 % des conversations | traces `transfert_humain` |
| Exactitude (échantillon annoté, 60 questions/semaine) | ≥ 75 % | — | annotation humaine |

**Burn rate** = taux d'erreur observé / budget d'erreur. Alerte rapide si burn rate > 2 sur une semaine ;
alerte lente si burn rate moyen > 1 sur deux semaines. Exemple : S4, transferts 29 % pour un budget de 15 %
→ burn rate 1,9 ; sur S3-S4 → 1,1 (le budget de la période est déjà dépassé).

## Lecture des indicateurs de drift
| Indicateur | Stable | À surveiller | Drift |
|---|---|---|---|
| PSI (tokens, thèmes) | < 0,10 | 0,10 à 0,25 | > 0,25 |
| Distance cosinus des embeddings | ≤ bruit A/A p99 | — | > bruit A/A p99 |
| AUC du classifieur | ≈ 0,5 | 0,6 à 0,7 | > 0,7 |
| Taux de requêtes nouvelles | ≤ 10 % | — | > 10 % |

Un drift seul ne justifie aucune action (S2, Black Friday) : on croise drift, santé et impact métier.

## Procédure (une alerte déclenche une revue humaine, jamais une action automatique)
1. **Détecter** : lire les alertes de `diagnose()` et la recommandation de `decide()` dans le tableau de bord.
2. **Classer** : drift (les clients ont changé) ou changement (l'équipe a modifié le système) ?
   Comparer la date du saut avec `historique_index` ; vérifier si `tokens_question` a bougé.
3. **Limiter** : mode dégradé si nécessaire (retour arrière vers la dernière version approuvée,
   ou transfert systématique vers un conseiller).
4. **Analyser** : REVUE_CHANGEMENT → différences entre la version en service et la précédente ;
   REVUE_DONNEES → termes émergents des questions sans réponse.
5. **Corriger** : enregistrer une version candidate dans le registre → Quality Gates G1 à G6 →
   approbation du responsable support → alias `champion` → déploiement.
6. **Documenter** : rapport `docs/incidents/INC-*.md` (généré par `run_all.py`), puis vérifier le résultat
   la semaine suivante et, si la correction est validée, faire de cette semaine la nouvelle référence.

## Retour arrière
`RegistreIndex.rollback()` remet l'alias `champion` sur la dernière version approuvée. Avant de l'utiliser,
vérifier que cette version n'est pas elle-même incorrecte (S3 : la v1 contenait l'ancienne politique).
