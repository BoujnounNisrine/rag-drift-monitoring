# INC-S4 — REVUE_DONNEES

_Rapport généré automatiquement par `run_all.py` à partir du journal de revue._

| Étape | Contenu |
|---|---|
| **Détecter** | semaine S4 · alertes : DRIFT_DONNEES, DRIFT_EMBEDDINGS, CHANGEMENT_RECENT, TRANSFERTS_HAUTS, RECUPERATION_DEGRADEE |
| **Classer** | drift (exogène) · gravité élevée |
| **Limiter** | Mode dégradé : les questions sans réponse sont déjà transférées à un conseiller ; message d'attente spécifique pour la VoltaWatch. |
| **Analyser** | Motifs de transfert renseignés par les conseillers : 2% des questions sont hors périmètre (comme d'habitude), 27% portent sur un sujet du domaine non couvert. Termes émergents dans les questions sans réponse : voltawatch, montre, charge, appairage, bluetooth. Aucun changement de configuration n'explique la hausse des transferts : drift exogène (nouveau sujet). Demande de documentation envoyée à l'équipe produit. |
| **Corriger** | voir tableau ci-dessous |
| **Résultat** | S5 : transferts 4%, latence p95 1751 ms, réponses obsolètes 0%, recommandation SURVEILLER |

## Signaux au moment de l'alerte

| Signal | Valeur |
|---|---|
| psi_tokens_question | 0.059 |
| psi_themes | 0.353 |
| distance_cosinus | 0.347 |
| bruit_distance_p99 | 0.082 |
| auc_classifieur | 0.644 |
| taux_nouveaute | 0.31 |
| psi_tokens_contexte | 0.218 |
| changement_recent | True |
| latence_p95_ms | 1772.165 |
| taux_transfert_humain | 0.29 |
| baisse_score_top1 | 0.176 |
| taux_sans_doc_pertinent | 0.38 |
| part_reponses_obsoletes | 0.0 |
| part_hors_perimetre | 0.023 |
| part_sujet_non_couvert | 0.267 |

## Corrections proposées

| Version | Motif | Gates OK | Gates en échec | Décision |
|---|---|---|---|---|
| v4 | fiches VoltaWatch (1re soumission) | non | G1 validation du corpus : VW-03 : champ(s) manquant(s) ou vide(s) ['version']; VW-04 : champ(s) manquant(s) ou vide(s) ['text'] | rejetée par les Quality Gates (renvoyée à l'auteur) |
| v5 | fiches VoltaWatch (2e soumission corrigée) | oui | — | approuvée -> champion, déployée en S5 |

**Quality Gates de la version v4**

| Gate | Seuil | Valeur | Résultat |
|---|---|---|---|
| G1 validation du corpus | 0 problème bloquant | VW-03 : champ(s) manquant(s) ou vide(s) ['version']; VW-04 : champ(s) manquant(s) ou vide(s) ['text'] | ✗ |

**Quality Gates de la version v5**

| Gate | Seuil | Valeur | Résultat |
|---|---|---|---|
| G1 validation du corpus | 0 problème bloquant | OK | ✓ |
| G2 Recall@3 minimal | ≥ 0.85 | 0.955 | ✓ |
| G2 exactitude minimale | ≥ 0.8 | 0.871 | ✓ |
| G2 faithfulness minimale | ≥ 0.9 | 1.0 | ✓ |
| G3 non-régression recall_at_3 | ≥ 0.905 (champion − δ) | 0.955 | ✓ |
| G3 non-régression exactitude | ≥ 0.793 (champion − δ) | 0.871 | ✓ |
| G4 exactitude par thème | ≥ 0.6 partout | min = 0.73 (livraison) | ✓ |
| G5 nouveaux cas | ≥ 0.8 | 0.917 | ✓ |
| G6 latence p95 estimée | ≤ 2000 ms | 1785 | ✓ |

## Décision humaine

L'alerte n'a déclenché aucune action automatique. L'astreinte a mené l'analyse ; la version corrigée
n'a été promue `champion` qu'après passage des Quality Gates et approbation du responsable support.
Retour arrière possible vers la version précédente approuvée (`RegistreIndex.rollback`).
