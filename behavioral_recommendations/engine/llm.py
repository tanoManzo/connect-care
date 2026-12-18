"""vLLM (OpenAI-compatible) personalisation layer.

The LLM never decides *what* to recommend: the rule engine selects the messages. The LLM only
rephrases / translates / adapts them (age, language, constraints). Every output is validated and
falls back to the clinical template when it fails.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

from . import constraints as cons

log = logging.getLogger(__name__)

LANGUAGE_NAMES = {"en": "English", "ca": "Catalan", "es": "Spanish (Spain)", "da": "Danish"}
AUDIENCES = ("parent", "child", "family")

# Concepts that must never be *introduced* by the LLM (weight-neutral, no food-as-reward, never
# "eat less/more"). If the clinical template already contains the concept (e.g. "never use food as
# reward"), its translations are allowed.
FORBIDDEN_CONCEPTS: Dict[str, Dict[str, str]] = {
    "weight": {"en": r"\bweigh\w*|\boverweight\b", "es": r"\bpeso\b|\bsobrepeso\b", "ca": r"\bpes\b|\bsobrep[eè]s\b", "da": r"v[æa]gt"},
    "obesity": {"en": r"\bobes\w*", "es": r"\bobes\w*", "ca": r"\bobes\w*", "da": r"\boverv[æa]gt\w*|\bfedme\b"},
    "body": {"en": r"\bbod(y|ies)\b", "es": r"\bcuerpo\b", "ca": r"\bcos\b", "da": r"\bkrop\w*"},
    "body_shape": {"en": r"\bfat\b|\bchubby\b|\bslim\w*|\bthin(ner)?\b", "es": r"\bgord[oa]s?\b|\bdelgad\w*|\badelgaz\w*",
                   "ca": r"\bgras(sa|sos|ses)?\b|\bprim(a|s|es)?\b|\baprim\w*", "da": r"\bfed\b|\bslank\w*|\btynd\w*"},
    "calories": {"en": r"\bcalori\w*", "es": r"\bcalor[ií]a\w*", "ca": r"\bcalori\w*", "da": r"\bkalori\w*"},
    "dieting": {"en": r"\bdiet(s|ing)?\b", "es": r"\bdieta\w*", "ca": r"\bdieta\w*", "da": r"\bdi[æa]t\w*"},
    "bmi": {"en": r"\bBMI\b", "es": r"\bIMC\b", "ca": r"\bIMC\b", "da": r"\bBMI\b"},
    "portion_size": {"en": r"\beat (less|more)\b|\b(smaller|bigger|larger) portions?\b", "es": r"\bcome[r]? (menos|m[aá]s)\b",
                     "ca": r"\bmenja[r]? (menys|m[eé]s)\b", "da": r"\bspis[e]? (mindre|mere)\b"},
    "reward_punish": {"en": r"\breward\w*|\bpunish\w*", "es": r"\bpremi\w*|\bcastig\w*", "ca": r"\bpremi\w*|\bc[àa]stig\w*",
                      "da": r"\bbel[øo]nn\w*|\bstraf\w*"},
}

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "messages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "parent": {"type": ["string", "null"]},
                    "child": {"type": ["string", "null"]},
                    "family": {"type": ["string", "null"]},
                },
                "required": ["id", "parent", "child", "family"],
            },
        }
    },
    "required": ["messages"],
}

SYSTEM_PROMPT = """You are the message writer of ConnectCare, a paediatric primary-care programme that coaches families of children aged 6-14 on healthy habits.
You receive recommendations that clinicians have already selected. Your ONLY job is to rewrite each message so it is natural, warm and fitting for this family, in the requested language.

Strict rules:
1. Keep the same action and meaning. Do NOT add new advice, facts, numbers, foods, products, apps or medical claims. Keep every number exactly as in the original and write it with digits (e.g. "2", "60").
2. Weight-neutral language: never mention weight, body shape, BMI, calories, dieting or appearance. Never tell the child to eat less or more. Never present food as a reward or punishment (you may keep it only if the original says to avoid it).
3. If an audience message is null in the input, return null for it.
4. Child messages: speak directly to the child ("you"), simple words for a {age}-year-old, positive, max 30 words, no blame.
5. Parent messages: respectful, practical, non-judgemental, max 45 words.
6. Family messages: something to do together, max 30 words.
7. If "must_avoid" is given for an item, rewrite the message so it no longer mentions those foods/things, replacing them with a suitable equivalent from the same food group or a simpler option that keeps the same goal. Never mention the allergy or restriction itself.
8. Write ONLY in {language}. Do not include names, greetings or emojis.
Return JSON: {{"messages": [{{"id": ..., "parent": ..., "child": ..., "family": ...}}]}} with exactly the same ids."""


def _compile(lang: str) -> Dict[str, re.Pattern]:
    out = {}
    for concept, by_lang in FORBIDDEN_CONCEPTS.items():
        pats = {by_lang["en"], by_lang.get(lang, by_lang["en"])}
        out[concept] = re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE)
    return out


def forbidden_introduced(template: str, candidate: str, lang: str) -> List[str]:
    """Concepts present in ``candidate`` but absent from the English ``template``."""
    template_concepts = {c for c, p in _compile("en").items() if p.search(template or "")}
    return [c for c, p in _compile(lang).items() if c not in template_concepts and p.search(candidate)]


NEGATIONS = {
    "en": r"\b(never|not|no|avoid\w*|don't|do not|without)\b",
    "es": r"\b(nunca|no|evit\w*|sin|jam[aá]s)\b",
    "ca": r"\b(mai|no|evit\w*|sense)\b",
    "da": r"\b(aldrig|ikke|undg[åa]\w*|uden)\b",
}
SENSITIVE_CONCEPTS = set(FORBIDDEN_CONCEPTS)  # if the template mentions one, it is always to say "don't"
WORD_LIMITS = {"parent": 70, "child": 45, "family": 45}
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def _numbers(text: str) -> List[str]:
    return sorted(n.replace(",", ".") for n in _NUMBER.findall(text or ""))


def validate_message(template: Optional[str], candidate: Optional[str], lang: str, avoid_keywords: List[str],
                     audience: str = "parent") -> Tuple[Optional[str], Optional[str]]:
    """Return (accepted_text_or_None, rejection_reason_or_None). Anything doubtful is rejected."""
    if not template:
        return None, None
    if not candidate or not str(candidate).strip():
        return None, "empty"
    text = re.sub(r"\s+", " ", str(candidate)).strip()
    limit = max(WORD_LIMITS.get(audience, 70), int(len(template.split()) * 1.5))
    if len(text) > max(320, int(len(template) * 2.5)) or len(text.split()) > limit:
        return None, "too_long"
    if _numbers(text) != _numbers(template):
        return None, "numbers_changed"
    bad = forbidden_introduced(template, text, lang)
    if bad:
        return None, "forbidden:" + ",".join(bad)
    template_sensitive = [c for c, p in _compile("en").items() if c in SENSITIVE_CONCEPTS and p.search(template)]
    if template_sensitive:
        present = [c for c, p in _compile(lang).items() if c in template_sensitive and p.search(text)]
        if present and not re.search(NEGATIONS.get(lang, NEGATIONS["en"]), text, re.IGNORECASE):
            return None, "negation_lost:" + ",".join(present)
    still = cons.remaining_restricted(text, avoid_keywords, lang)
    if still:
        return None, "constraint_not_removed:" + ",".join(still)
    return text, None


class LLMPersonalizer:
    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        temperature: Optional[float] = None,
        structured_output: Optional[str] = None,
        client=None,
    ):
        self.base_url = base_url or os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
        self.model = model or os.getenv("VLLM_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
        self.api_key = api_key or os.getenv("VLLM_API_KEY", "EMPTY")
        self.timeout = float(timeout or os.getenv("LLM_TIMEOUT", "60"))
        self.temperature = float(temperature if temperature is not None else os.getenv("LLM_TEMPERATURE", "0.3"))
        # "json_schema" (vLLM >= 0.6 response_format), "guided_json" (older vLLM extra_body) or "none"
        self.structured_output = structured_output or os.getenv("LLM_STRUCTURED_OUTPUT", "json_schema")
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout, max_retries=1)
        return self._client

    def health(self) -> dict:
        try:
            models = [m.id for m in self.client.models.list().data]
            return {"reachable": True, "base_url": self.base_url, "model": self.model, "model_served": self.model in models, "served_models": models}
        except Exception as exc:  # noqa: BLE001
            return {"reachable": False, "base_url": self.base_url, "model": self.model, "error": str(exc)}

    def _call(self, system: str, user: str) -> str:
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.temperature,
            max_tokens=2048,
        )
        if self.structured_output == "json_schema":
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "messages", "schema": OUTPUT_SCHEMA}}
        elif self.structured_output == "guided_json":
            kwargs["extra_body"] = {"guided_json": OUTPUT_SCHEMA}
        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""

    @staticmethod
    def _parse(raw: str) -> Dict[str, dict]:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                raise
            data = json.loads(match.group(0))
        return {str(m.get("id")): m for m in data.get("messages", []) if isinstance(m, dict)}

    def personalize(self, recs: List[dict], ctx: dict) -> Tuple[Dict[str, Dict[str, Optional[str]]], dict]:
        """Rewrite ``recs`` messages.

        Returns ({rec_id: {audience: text_or_None}}, meta). Missing/invalid audiences are omitted
        from the result so the caller keeps (or drops) the template.
        """
        lang = ctx.get("language", "en")
        meta = {"used": False, "model": self.model, "rejected": []}
        if not recs:
            return {}, meta
        items = []
        for r in recs:
            item = {"id": r["id"], "topic": r["title"]}
            item.update({a: r["template_messages"].get(a) for a in AUDIENCES})
            if r.get("must_avoid"):
                item["must_avoid"] = r["must_avoid"]
            if r.get("fit_notes"):
                item["practical_barriers"] = r["fit_notes"]
            items.append(item)

        context_lines = [f"Child age: {ctx['age']}", f"Language: {LANGUAGE_NAMES[lang]}"]
        if ctx.get("adolescent_alone"):
            context_lines.append("The adolescent is using the app without a parent: let them choose; support without taking over.")
        if ctx.get("strict_neutral"):
            context_lines.append("The child is not happy with the way they are: be extra careful, no comments on body, looks or food amounts.")
        if ctx.get("cultural_notes"):
            context_lines.append(f"Cultural context to respect: {ctx['cultural_notes']}")
        user = "Family context:\n- " + "\n- ".join(context_lines) + "\n\nRecommendations to rewrite (JSON):\n" + json.dumps({"messages": items}, ensure_ascii=False, indent=1)
        system = SYSTEM_PROMPT.format(age=ctx["age"], language=LANGUAGE_NAMES[lang])

        try:
            parsed = self._parse(self._call(system, user))
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM personalisation failed: %s", exc)
            meta["error"] = f"{type(exc).__name__}: {exc}"
            return {}, meta

        meta["used"] = True
        result: Dict[str, Dict[str, Optional[str]]] = {}
        for r in recs:
            out = parsed.get(r["id"], {})
            accepted = {}
            for a in AUDIENCES:
                template = r["template_messages"].get(a)
                if not template:
                    continue
                text, reason = validate_message(template, out.get(a), lang, r.get("avoid_keywords", []), audience=a)
                if text:
                    accepted[a] = text
                else:
                    meta["rejected"].append({"id": r["id"], "audience": a, "reason": reason})
            result[r["id"]] = accepted
        return result, meta
