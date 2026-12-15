# INC-S3 — REVUE_CHANGEMENT

_Rapport généré automatiquement par `run_all.py` à partir du journal de revue._

| Étape | Contenu |
|---|---|
| **Détecter** | semaine S3 · alertes : CHANGEMENT_RECENT, LATENCE_HAUTE, DOCS_OBSOLETES |
| **Classer** | changement (endogène) · gravité élevée |
| **Limiter** | Retour arrière vers v1 écarté : v1 ne contient que l'ancienne politique (réponse fausse pour toutes les questions de retour). On prépare un correctif. |
| **Analyser** | Index v2 construit le 2026-10-26 (Publication politique de retour v2 + top_k 3→6). Écarts avec v1 : top_k 3 → 6 ; documents ajoutés ['RET-01-v2'] ; versions remplacées toujours indexées ['RET-01']. Le saut de latence et de tokens_contexte commence à cette date ; les questions des clients n'ont pas changé. |
| **Corriger** | voir tableau ci-dessous |
| **Résultat** | S4 : transferts 29%, latence p95 1772 ms, réponses obsolètes 0%, recommandation REVUE_DONNEES |

## Signaux au moment de l'alerte

| Signal | Valeur |
|---|---|
| psi_tokens_question | 0.045 |
| psi_themes | 0.145 |
| distance_cosinus | 0.086 |
| bruit_distance_p99 | 0.082 |
| auc_classifieur | 0.561 |
| taux_nouveaute | 0.003 |
| psi_tokens_contexte | 8.336 |
| changement_recent | True |
| latence_p95_ms | 2318.015 |
| taux_transfert_humain | 0.04 |
| baisse_score_top1 | -0.064 |
| taux_sans_doc_pertinent | 0.103 |
| part_reponses_obsoletes | 0.056 |
| part_hors_perimetre | 0.013 |
| part_sujet_non_couvert | 0.027 |

## Corrections proposées

| Version | Motif | Gates OK | Gates en échec | Décision |
|---|---|---|---|---|
| v3 | Correctif INC-S3 : retrait de ['RET-01'], top_k remis à 3 | oui | — | approuvée -> champion, déployée en S4 |

**Quality Gates de la version v3**

| Gate | Seuil | Valeur | Résultat |
|---|---|---|---|
| G1 validation du corpus | 0 problème bloquant | OK | ✓ |
| G2 Recall@3 minimal | ≥ 0.85 | 0.955 | ✓ |
| G2 exactitude minimale | ≥ 0.8 | 0.843 | ✓ |
| G2 faithfulness minimale | ≥ 0.9 | 1.0 | ✓ |
| G3 non-régression recall_at_3 | ≥ 0.905 (champion − δ) | 0.955 | ✓ |
| G3 non-régression exactitude | ≥ 0.807 (champion − δ) | 0.843 | ✓ |
| G4 exactitude par thème | ≥ 0.6 partout | min = 0.67 (livraison) | ✓ |
| G6 latence p95 estimée | ≤ 2000 ms | 1757 | ✓ |

## Décision humaine

L'alerte n'a déclenché aucune action automatique. L'astreinte a mené l'analyse ; la version corrigée
n'a été promue `champion` qu'après passage des Quality Gates et approbation du responsable support.
Retour arrière possible vers la version précédente approuvée (`RegistreIndex.rollback`).
