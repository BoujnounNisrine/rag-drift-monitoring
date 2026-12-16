"""
Configuration : lit params.yaml et définit le scénario simulé sur 8 semaines.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "params.yaml"
PROMPT_PATH = ROOT / "prompts" / "assistant_support.txt"


def charger_prompt(path: Path | str = PROMPT_PATH) -> str:
    """Prompt du générateur, versionné dans Git comme au TP3 (prompts/)."""
    return Path(path).read_text(encoding="utf-8")


def hash_fichier(path: Path | str) -> str:
    return hashlib.md5(Path(path).read_bytes(), usedforsecurity=False).hexdigest()


def load_params(path: Path | str = PARAMS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


P = load_params()
SEED = P["simulation"]["seed"]
N_QUERIES_PER_WEEK = P["simulation"]["requetes_par_semaine"]

# Mélanges de thèmes -------------------------------------------------------------
BASE_MIX = {"livraison": .25, "retours": .18, "paiement": .20, "compte": .17,
            "garantie": .10, "abonnement": .07, "hors_perimetre": .03}
BLACK_FRIDAY_MIX = {"livraison": .48, "retours": .10, "paiement": .20, "compte": .10,
                    "garantie": .05, "abonnement": .04, "hors_perimetre": .03}
POLICY_WEEK_MIX = {"livraison": .23, "retours": .26, "paiement": .18, "compte": .15,
                   "garantie": .09, "abonnement": .06, "hors_perimetre": .03}


def with_new_product(share: float, base=BASE_MIX) -> dict:
    """Mélange où une part `share` des questions porte sur le nouveau produit."""
    mix = {k: v * (1 - share) for k, v in base.items()}
    mix["produit"] = share
    return mix


# Scénario --------------------------------------------------------------------------
# type d'événement : "drift" = exogène (les clients changent) ;
#                    "changement" = endogène (l'équipe modifie le système).
SCENARIO = [
    {"week": 0, "label": "S0 Référence", "mix": BASE_MIX, "events": []},
    {"week": 1, "label": "S1 Semaine normale", "mix": BASE_MIX, "events": []},
    {"week": 2, "label": "S2 Black Friday", "mix": BLACK_FRIDAY_MIX, "events": []},
    {"week": 3, "label": "S3 Réindexation (politique v2)", "mix": POLICY_WEEK_MIX,
     "events": ["reindexation_politique_v2"]},
    {"week": 4, "label": "S4 Lancement VoltaWatch", "mix": with_new_product(.30), "events": ["lancement_voltawatch"]},
    {"week": 5, "label": "S5 VoltaWatch", "mix": with_new_product(.35), "events": []},
    {"week": 6, "label": "S6 VoltaWatch", "mix": with_new_product(.30), "events": []},
    {"week": 7, "label": "S7 VoltaWatch", "mix": with_new_product(.25), "events": []},
]

EVENT_DESCRIPTIONS = {
    "reindexation_politique_v2": ("changement",
                                  "L'équipe publie la politique de retour v2 et reconstruit l'index : la v2 est "
                                  "ajoutée mais la v1 n'est pas retirée, et top_k passe de 3 à 6 « pour améliorer "
                                  "le rappel »."),
    "lancement_voltawatch": ("drift", "Lancement de la montre VoltaWatch, absente de la base documentaire."),
}
# Réglage modifié par l'équipe lors de la réindexation de S3
TOP_K_APRES_REINDEXATION_S3 = 6
