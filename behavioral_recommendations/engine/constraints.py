"""Constraint handling: allergies, intolerances, dietary choices, dislikes and practical barriers.

Constraints never generate advice. They detect messages that would not fit the family:
* hard conflicts (allergies, intolerances, dietary choices, disliked foods): the message must be
  adapted by the LLM or it is removed;
* soft conflicts (practical barriers): the message is adapted by the LLM when possible, otherwise
  kept but ranked lower.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List

from .schemas import Constraints

_DAIRY = ["dairy", "yogurt", "yoghurt", "milk", "cream", "butter", "cheese"]
_GLUTEN = ["bread", "pasta", "sandwich", "wholegrain"]
_FISH = ["fish", "canned fish"]
_MEAT = ["meat", "processed meat", "cold cuts", "sausages"]
_LEGUMES = ["legume", "lentil", "chickpea"]

FOOD_ALIASES: Dict[str, List[str]] = {
    "nut": ["nut"], "nuts": ["nut"], "tree nuts": ["nut"], "peanut": ["nut", "peanut"], "peanuts": ["nut", "peanut"],
    "dairy": _DAIRY, "milk": _DAIRY, "cow's milk": _DAIRY, "lactose": _DAIRY, "cmpa": _DAIRY,
    "fish": _FISH, "seafood": _FISH, "shellfish": ["shellfish", "seafood"],
    "egg": ["egg"], "eggs": ["egg"],
    "gluten": _GLUTEN, "wheat": _GLUTEN, "celiac": _GLUTEN, "coeliac": _GLUTEN,
    "legumes": _LEGUMES, "pulses": _LEGUMES, "lentils": ["lentil"], "chickpeas": ["chickpea"],
    "chocolate": ["chocolate"], "fruit": ["fruit"],
}

DIETARY_CHOICES: Dict[str, List[str]] = {
    "vegetarian": _MEAT + _FISH,
    "vegan": _MEAT + _FISH + _DAIRY + ["egg"],
    "pescatarian": _MEAT,
    "no red meat": ["red meat"],
    "halal": [],   # nothing in the KB conflicts; wording adapted by the LLM via cultural notes
    "kosher": [],
}

BARRIER_KEYWORDS: Dict[str, List[str]] = {
    "time": ["cook 2 dishes", "weekend cooking session", "cooking session"],
    "equipment": ["cook", "cooking", "dressing"],
    "access": ["market", "sports club", "club", "esplai"],
    "budget": ["sports club", "club", "market"],
    "cultural_practices": [],
    "eats_at_school": [],
}

# Equivalents of the hard-constraint keywords in the other output languages, used to verify that
# the LLM really removed a restricted food after translating. Keywords missing here (e.g. arbitrary
# disliked foods) cannot be verified in translation, so such rewrites are rejected (fail closed).
FOOD_TRANSLATIONS: Dict[str, Dict[str, List[str]]] = {
    "nut": {"es": ["nuez", "nueces", "fruto seco", "frutos secos"], "ca": ["nou", "nous", "fruit sec", "fruits secs", "fruita seca"], "da": ["nød", "nødder"]},
    "peanut": {"es": ["cacahuete", "maní"], "ca": ["cacauet"], "da": ["jordnød", "jordnødder"]},
    "dairy": {"es": ["lácteo", "lácteos"], "ca": ["lacti", "lactis", "làctic", "làctics"], "da": ["mejeriprodukt", "mejeriprodukter"]},
    "yogurt": {"es": ["yogur", "yogures", "yogurt"], "ca": ["iogurt"], "da": ["yoghurt"]},
    "yoghurt": {"es": ["yogur", "yogures", "yogurt"], "ca": ["iogurt"], "da": ["yoghurt"]},
    "milk": {"es": ["leche"], "ca": ["llet"], "da": ["mælk"]},
    "cream": {"es": ["nata", "crema"], "ca": ["nata", "crema"], "da": ["fløde"]},
    "butter": {"es": ["mantequilla"], "ca": ["mantega"], "da": ["smør"]},
    "cheese": {"es": ["queso"], "ca": ["formatge"], "da": ["ost"]},
    "fish": {"es": ["pescado", "pez", "atún", "sardina"], "ca": ["peix", "tonyina", "sardina"], "da": ["fisk"]},
    "canned fish": {"es": ["pescado", "atún", "sardina"], "ca": ["peix", "tonyina", "sardina"], "da": ["fisk"]},
    "shellfish": {"es": ["marisco"], "ca": ["marisc"], "da": ["skaldyr"]},
    "seafood": {"es": ["marisco"], "ca": ["marisc"], "da": ["skaldyr"]},
    "egg": {"es": ["huevo"], "ca": ["ou", "ous"], "da": ["æg"]},
    "bread": {"es": ["pan", "panes"], "ca": ["pa"], "da": ["brød"]},
    "pasta": {"es": ["pasta", "macarrones", "espaguetis"], "ca": ["pasta", "macarrons"], "da": ["pasta"]},
    "sandwich": {"es": ["bocadillo", "sándwich"], "ca": ["entrepà", "entrepans"], "da": ["sandwich", "madpakke"]},
    "wholegrain": {"es": ["integral", "integrales"], "ca": ["integral", "integrals"], "da": ["fuldkorn"]},
    "meat": {"es": ["carne"], "ca": ["carn"], "da": ["kød"]},
    "processed meat": {"es": ["carne procesada"], "ca": ["carn processada"], "da": ["forarbejdet kød"]},
    "red meat": {"es": ["carne roja"], "ca": ["carn vermella"], "da": ["rødt kød"]},
    "cold cuts": {"es": ["embutido", "fiambre"], "ca": ["embotit"], "da": ["pålæg"]},
    "sausages": {"es": ["salchicha"], "ca": ["salsitxa", "botifarra"], "da": ["pølse"]},
    "legume": {"es": ["legumbre"], "ca": ["llegum"], "da": ["bælgfrugt"]},
    "lentil": {"es": ["lenteja"], "ca": ["llentia", "llenties"], "da": ["linse", "linser"]},
    "chickpea": {"es": ["garbanzo"], "ca": ["cigró", "cigrons"], "da": ["kikært", "kikærter"]},
    "chocolate": {"es": ["chocolate"], "ca": ["xocolata"], "da": ["chokolade"]},
    "fruit": {"es": ["fruta"], "ca": ["fruita"], "da": ["frugt"]},
}


def remaining_restricted(text: str, keywords: List[str], lang: str) -> List[str]:
    """Restricted keywords still present in ``text`` (any language), or marked unverifiable."""
    found = []
    for kw in keywords:
        variants = [kw] + (FOOD_TRANSLATIONS.get(kw, {}).get(lang, []) if lang != "en" else [])
        if any(mentions(text, v) for v in variants):
            found.append(kw)
        elif lang != "en" and kw not in FOOD_TRANSLATIONS:
            found.append(f"{kw}(unverifiable in {lang})")
    return found

VEGETABLE_WORDS = {
    "vegetable", "vegetables", "veg", "veggies", "broccoli", "spinach", "carrot", "carrots", "courgette", "zucchini",
    "tomato", "tomatoes", "lettuce", "cabbage", "cauliflower", "peas", "green beans", "pepper", "peppers",
    "aubergine", "eggplant", "onion", "cucumber", "leek", "chard", "artichoke", "asparagus", "beetroot", "kale",
    "mushroom", "mushrooms", "pumpkin", "squash", "celery", "brussels sprouts", "salad",
    # es / ca / da
    "verdura", "verduras", "brócoli", "espinacas", "zanahoria", "calabacín", "acelgas", "bròquil", "espinacs",
    "pastanaga", "carbassó", "bledes", "grønsager", "gulerod", "spinat", "squash", "kål",
}


@lru_cache(maxsize=512)
def _pattern(keyword: str) -> re.Pattern:
    words = [re.escape(w) for w in keyword.lower().split()]
    return re.compile(r"\b" + r"\s+".join(words) + r"(?:e?s)?\b", re.IGNORECASE)


def mentions(text: str, keyword: str) -> bool:
    return bool(text) and bool(_pattern(keyword).search(text))


def _norm(term: str) -> str:
    return term.strip().lower()


def hard_keywords(c: Constraints) -> Dict[str, str]:
    """keyword -> human readable reason."""
    out: Dict[str, str] = {}
    for kind, terms in (("allergy", c.allergies), ("intolerance", c.intolerances), ("disliked", c.disliked_foods)):
        for term in terms:
            for kw in FOOD_ALIASES.get(_norm(term), [_norm(term)]):
                out.setdefault(kw, f"{kind}: {term}")
    for choice in c.dietary_choices:
        for kw in DIETARY_CHOICES.get(_norm(choice), []):
            out.setdefault(kw, f"dietary choice: {choice}")
    return out


def soft_keywords(c: Constraints) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for barrier in c.barriers:
        for kw in BARRIER_KEYWORDS.get(barrier, []):
            out.setdefault(kw, f"barrier: {barrier}")
    return out


def find_conflicts(text: str, keywords: Dict[str, str]) -> List[str]:
    return sorted({reason for kw, reason in keywords.items() if mentions(text, kw)})


def conflicting_keywords(text: str, keywords: Dict[str, str]) -> List[str]:
    return [kw for kw in keywords if mentions(text, kw)]


def dislikes_vegetables(c: Constraints) -> bool:
    return any(_norm(f) in VEGETABLE_WORDS for f in c.disliked_foods)


def has_any(c: Constraints) -> bool:
    return any([c.allergies, c.intolerances, c.dietary_choices, c.disliked_foods, c.barriers, c.cultural_notes])
