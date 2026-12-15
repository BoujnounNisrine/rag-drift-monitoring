# Fiche système (model card) — RAG de support client

## Usage prévu
Répondre aux questions fréquentes des clients (livraison, retours, paiement, compte, garantie, abonnement,
produits) en citant la fiche documentaire utilisée. Hors périmètre ou en cas de doute, la conversation
est transférée à un conseiller humain.

**Usages interdits** : conseil juridique ou médical, décision sur un litige, toute réponse sans source.

## Version servie
Alias `champion` du registre (`outputs/registre_index.json`). Fin de simulation : **index v5**
(26 documents, top_k = 3), validé par les Quality Gates et approuvé par le responsable support.

| Composant | Version / paramètre |
|---|---|
| Corpus | 22 fiches + politique de retour v2 + 4 fiches VoltaWatch (v1 de la politique retirée) |
| Retriever | TF-IDF n-grammes de caractères (3-5), cosinus, top_k = 3 |
| Générateur | Extractif déterministe ; refus si score top-1 < 0,22 |
| Jeu de référence | `data/evaluation/questions.yaml` : 70 cas (dont 4 hors périmètre) + 12 cas VoltaWatch |
| Prompt | `prompts/assistant_support.txt` (empreinte enregistrée dans le registre) |
| Données | `data/raw/` suivi par DVC ; empreinte `hash_documents` par version de l'index |

## Performances (jeu de référence, index v5)
| Métrique | Valeur | Gate |
|---|---|---|
| Recall@3 | 0,95 | ≥ 0,85 |
| Exactitude | 0,87 | ≥ 0,80 |
| Faithfulness (simplifiée, TP3) | 1,00 (générateur extractif) | ≥ 0,90 |
| Abstention correcte (hors périmètre) | 1,00 | — |
| Exactitude par thème (min) | 0,73 (livraison) | ≥ 0,60 |
| Exactitude nouveaux cas (VoltaWatch) | 0,92 | ≥ 0,80 |
| Latence p95 estimée | 1,75 s | ≤ 2 s |

En production (S5 à S7) : exactitude de 88 à 91 % (vérité terrain), 4 % de transferts, latence p95 de 1,75 s.

## Limites connues
- Le thème **livraison** est le moins bien couvert (exactitude 0,67 à 0,73) : une hausse de ce thème
  (Black Friday) fait baisser la qualité moyenne sans alerte (effet de composition).
- Pas de compréhension sémantique profonde : « connecter » peut être confondu avec « se connecter au compte ».
- Le générateur ne reformule pas : pas d'hallucination, mais des réponses peu personnalisées.

## Conditions de surveillance
Voir `docs/slo-runbook.md` : SLO de latence, de transfert et de qualité ; drift hebdomadaire des requêtes
et du corpus ; échantillon annoté de 60 questions par semaine ; revue humaine obligatoire sur alerte.

## Données personnelles
E-mails et numéros de téléphone masqués avant écriture des traces. Aucune donnée personnelle dans l'index.
