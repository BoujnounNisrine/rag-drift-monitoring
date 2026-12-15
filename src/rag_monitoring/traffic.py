"""
Simulateur de trafic client : génère, semaine après semaine, des questions réalistes
avec leur « vérité terrain » (document qui devrait répondre).

La vérité terrain n'est PAS utilisée par le monitoring (en production, on ne la connaît pas) :
elle sert uniquement à vérifier a posteriori que les alertes correspondent à une vraie
dégradation de la qualité (taux de bonnes réponses).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Intentions client : pour chaque document, plusieurs formulations possibles.
INTENTS = {
    # livraison
    "LIV-01": ["Quel est le délai de livraison ?", "En combien de jours je reçois ma commande ?",
               "Quand ma commande sera-t-elle livrée ?", "Combien de temps prend la livraison standard ?",
               "ma commande arrive quand", "Vous expédiez le jour même ?"],
    "LIV-02": ["Est-ce que vous proposez la livraison express ?", "Combien coûte la livraison en 24h ?",
               "Je peux être livré demain ?", "Quel est le prix de l'express ?"],
    "LIV-03": ["Comment suivre mon colis ?", "Où trouver mon numéro de suivi ?",
               "Je veux savoir où est mon colis", "suivi de commande svp"],
    "LIV-04": ["Mon colis est perdu, que faire ?", "J'ai reçu un colis endommagé",
               "Le colis est arrivé abîmé", "Je n'ai jamais reçu mon colis, réclamation"],
    "LIV-05": ["Livrez-vous en Suisse ?", "Vous livrez à l'international ?",
               "Combien de jours pour une livraison en Allemagne ?", "Y a-t-il des frais de douane ?"],
    # retours
    "RET-01": ["Combien de jours ai-je pour retourner un article ?", "Quel est le délai de retour ?",
               "Je peux encore retourner mon article ?", "Quelle est votre politique de retour ?",
               "Combien de temps pour être remboursé après un retour ?"],
    "RET-02": ["Comment obtenir une étiquette de retour ?", "Comment renvoyer un article ?",
               "Où déposer mon colis de retour ?", "le retour est-il gratuit ?"],
    "RET-03": ["Je veux échanger la taille", "Comment faire un échange contre une autre couleur ?",
               "Puis-je échanger mon article ?"],
    "RET-04": ["Quand vais-je recevoir mon remboursement ?", "Je n'ai pas reçu mon remboursement",
               "Sur quelle carte est fait le remboursement ?"],
    # paiement
    "PAY-01": ["Quels moyens de paiement acceptez-vous ?", "Je peux payer avec PayPal ?",
               "Acceptez-vous Apple Pay ?", "Est-ce que l'American Express est acceptée ?"],
    "PAY-02": ["Peut-on payer en plusieurs fois ?", "Paiement en 3 fois sans frais possible ?",
               "Je voudrais payer en 4 fois"],
    "PAY-03": ["Où trouver ma facture ?", "J'ai besoin d'une facture PDF", "Comment télécharger ma facture ?"],
    "PAY-04": ["Mon paiement est refusé", "Pourquoi ma carte est refusée ?", "Paiement refusé, que faire ?"],
    "PAY-05": ["Où saisir mon code promo ?", "Mon code promo ne marche pas",
               "Peut-on cumuler deux codes promo ?"],
    # compte
    "CPT-01": ["Comment créer un compte ?", "Je veux ouvrir un compte client", "inscription sur le site"],
    "CPT-02": ["J'ai oublié mon mot de passe", "Comment réinitialiser mon mot de passe ?",
               "Je n'arrive plus à me connecter, mot de passe perdu"],
    "CPT-03": ["Comment modifier mon adresse de livraison ?", "Je me suis trompé d'adresse",
               "Changer l'adresse de ma commande"],
    "CPT-04": ["Comment supprimer mon compte ?", "Je veux effacer mes données personnelles",
               "Suppression de compte et RGPD"],
    # garantie
    "GAR-01": ["Quelle est la durée de la garantie ?", "Mon produit est en panne, est-il garanti ?",
               "Garantie de 2 ans ?"],
    "GAR-02": ["Comment faire réparer mon produit ?", "Ouvrir un ticket SAV",
               "Mon appareil ne fonctionne plus, réparation possible ?"],
    # abonnement
    "ABO-01": ["Combien coûte l'abonnement Premium ?", "Quels sont les avantages Premium ?",
               "C'est quoi l'abonnement Premium ?"],
    "ABO-02": ["Comment résilier mon abonnement ?", "Je veux arrêter Premium", "Résiliation de l'abonnement Premium"],
}

# Questions spécifiques à la nouvelle politique de retour (après sa publication).
POLICY_V2_INTENTS = [
    "C'est vrai que vous acceptez les retours sous 30 jours maintenant ?",
    "Votre nouvelle politique de retour, c'est combien de jours ?",
    "Le délai de retour a changé ?",
    "Combien de jours ai-je pour retourner un article ?",
    "Quel est le délai de retour ?",
    "Quelle est votre politique de retour ?",
]

# Questions sur le nouveau produit (VoltaWatch), lancé en cours de simulation.
NEW_PRODUCT_INTENTS = {
    "VW-01": ["C'est quoi la VoltaWatch ?", "La VoltaWatch mesure le sommeil ?",
              "Quelle autonomie pour la VoltaWatch ?", "Votre nouvelle montre connectée fait quoi ?"],
    "VW-02": ["Comment connecter la VoltaWatch à mon téléphone ?", "Ma VoltaWatch ne s'appaire pas",
              "Appairage VoltaWatch Bluetooth", "Quelle application pour la montre Volta ?"],
    "VW-03": ["Ma VoltaWatch ne charge pas", "Combien de temps pour charger la VoltaWatch ?",
              "La batterie de ma montre se vide vite"],
    "VW-04": ["Combien coûte la VoltaWatch ?", "Quand sera livrée ma précommande VoltaWatch ?",
              "La VoltaWatch existe en quelles couleurs ?"],
}

OUT_OF_SCOPE = [
    "Quel temps fera-t-il demain à Lyon ?", "Pouvez-vous me conseiller un bon restaurant ?",
    "Qui a gagné le match hier soir ?", "Comment cuisiner des pâtes carbonara ?",
    "Quelle est la capitale de l'Australie ?", "Raconte-moi une blague",
    "Quel est le cours de l'action Apple ?", "Comment apprendre le Python ?",
]

# Données personnelles que certains clients écrivent spontanément dans leur question.
# Elles NE doivent PAS se retrouver en clair dans les logs (RGPD : minimisation, anonymisation).
PRENOMS = ["camille", "yanis", "sarah", "lucas", "ines", "mehdi", "lea", "hugo"]
NOMS = ["martin", "benali", "durand", "moreau", "elidrissi", "petit", "lambert", "bernard"]
PII_TEMPLATES = [" Mon e-mail : {email}", " Rappelez-moi au {tel}", " ({email})"]

PREFIXES = ["", "", "", "Bonjour, ", "Bonjour, ", "Svp ", "Question : ", "Salut, "]
SUFFIXES = ["", "", "", " Merci.", " Merci d'avance !", " C'est urgent."]

PREFIX_TO_THEME = {"LIV": "livraison", "RET": "retours", "PAY": "paiement", "CPT": "compte",
                   "GAR": "garantie", "ABO": "abonnement", "VW": "produit"}


def theme_of(doc_id: str | None) -> str:
    if doc_id is None:
        return "hors_perimetre"
    return PREFIX_TO_THEME[doc_id.split("-")[0]]


class TrafficSimulator:
    """Génère les questions d'une semaine selon un mélange de thèmes donné (reproductible)."""

    def __init__(self, seed: int = 42, pii_share: float = 0.06):
        self.seed = seed
        self.pii_share = pii_share

    def _pii(self, rng) -> str:
        email = f"{rng.choice(PRENOMS)}.{rng.choice(NOMS)}@{rng.choice(['gmail.com', 'outlook.fr', 'yahoo.fr'])}"
        tel = "0" + str(rng.choice([6, 7])) + "".join(f" {rng.integers(10, 99)}" for _ in range(4))
        return rng.choice(PII_TEMPLATES).format(email=email, tel=tel)

    def _decorate(self, rng, q: str) -> str:
        q = rng.choice(PREFIXES) + q + rng.choice(SUFFIXES)
        if rng.random() < 0.15:  # une partie des clients écrit tout en minuscules
            q = q.lower()
        return q

    def generate_week(self, week: int, n_queries: int, theme_mix: dict[str, float],
                      policy_v2_live: bool = False) -> pd.DataFrame:
        """
        theme_mix : proportions par thème, ex. {"livraison": .25, ..., "produit": .30, "hors_perimetre": .03}
        policy_v2_live : si True, les questions sur la politique de retour visent la version 2.
        """
        rng = np.random.default_rng(self.seed * 1000 + week)
        themes = list(theme_mix)
        probs = np.array([theme_mix[t] for t in themes], dtype=float)
        probs /= probs.sum()

        rows = []
        for i in range(n_queries):
            theme = rng.choice(themes, p=probs)
            if theme == "hors_perimetre":
                true_doc, text = None, rng.choice(OUT_OF_SCOPE)
            elif theme == "produit":
                true_doc = rng.choice(sorted(NEW_PRODUCT_INTENTS))
                text = rng.choice(NEW_PRODUCT_INTENTS[true_doc])
            else:
                docs = sorted(d for d in INTENTS if theme_of(d) == theme)
                true_doc = rng.choice(docs)
                if true_doc == "RET-01" and policy_v2_live:
                    true_doc, text = "RET-01-v2", rng.choice(POLICY_V2_INTENTS)
                else:
                    text = rng.choice(INTENTS[true_doc])
            query = self._decorate(rng, text)
            if rng.random() < self.pii_share:
                query += self._pii(rng)
            rows.append({
                "week": week, "query_id": f"S{week}-{i:04d}", "query": query,
                "true_theme": theme, "true_doc": true_doc,
            })
        return pd.DataFrame(rows)
