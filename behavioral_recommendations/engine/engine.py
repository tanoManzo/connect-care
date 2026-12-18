"""Behavioral recommendation engine (rules from the ConnectCare clinical workbook)."""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union

from . import constraints as cons
from .grading import THRESHOLDS, WEEK_THRESHOLDS, Grade, grade
from .llm import AUDIENCES, LLMPersonalizer
from .schemas import RecommendationRequest, RiskMarkers

DEFAULT_KB = Path(__file__).resolve().parent.parent / "knowledge_base" / "behavioral_kb.json"
LEVEL_RANK = {"green": 0, "amber": 1, "red": 2}
PA_ITEMS = ("active_time", "effort", "paq_score", "school_activity", "after_school_weekend", "activity_by_day")
SLEEP_ITEMS = ("sleep_hours", "sleep_quality", "restedness")
CHILD_FLAG_ITEMS = ("who5_child", "kidscreen_psychological", "kidscreen_school", "family_support")
SCORE = {"pattern": 300, "red": 200, "amber": 100}
RECENTLY_SENT_PENALTY = 150
SOFT_CONFLICT_PENALTY = 20


class BehavioralEngine:
    def __init__(self, kb_path: Union[str, Path, None] = None, llm: Optional[LLMPersonalizer] = None):
        path = Path(kb_path or os.getenv("KB_PATH", DEFAULT_KB))
        self.kb = json.loads(path.read_text(encoding="utf-8"))
        self.items = self.kb["items"]
        self.patterns = {p["id"]: p for p in self.kb["patterns"]}
        self.graded_items = {k for k, v in self.items.items() if v["graded"]}
        self.llm = llm if llm is not None else LLMPersonalizer()

    # ------------------------------------------------------------------ risk level
    def compute_risk(self, m: Union[RiskMarkers, dict]) -> dict:
        if isinstance(m, dict):
            m = RiskMarkers.model_validate(m)
        early = ["rapid_infant_weight_gain", "preterm_birth", "abnormal_birth_weight", "maternal_diabetes",
                 "maternal_smoking", "caesarean_birth", "not_breastfed", "early_complementary_foods"]
        socio = ["low_parental_education", "parental_unemployment", "single_parent_household", "deprived_area"]
        markers = [f for f in early + socio if getattr(m, f)]
        obese_parents = [p for p, bmi in (("mother", m.mother_bmi), ("father", m.father_bmi)) if bmi is not None and bmi >= 30]
        markers += [f"{p}_bmi_30_or_above" for p in obese_parents]
        n = len(markers)

        if m.baseline_risk:
            level, reason = m.baseline_risk, "provided by caller"
        elif m.rapid_infant_weight_gain or len(obese_parents) == 2 or n >= 4:
            level = "high"
            reason = "rapid infant weight gain" if m.rapid_infant_weight_gain else "both parents BMI >= 30" if len(obese_parents) == 2 else f"{n} markers"
        elif 2 <= n <= 3 or obese_parents:
            level, reason = "medium", f"{n} markers" + (" incl. one parent BMI >= 30" if obese_parents else "")
        else:
            level, reason = "low", f"{n} markers"
        return {
            "level": level,
            "reason": reason,
            "markers": markers,
            "marker_count": n,
            "messages_per_week": 1 if level == "low" else 2,
            "app_behaviour": self.kb["risk"]["baseline_levels"][level]["app_behaviour"],
        }

    # ------------------------------------------------------------------ helpers
    def _level_entry(self, item: str, level: str) -> dict:
        return self.items[item]["levels"].get(level, {})

    def _sources(self, shorts: List[str]) -> List[dict]:
        return [{"short": s, **self.kb["sources"].get(s, {})} for s in shorts]

    def _item_rec(self, g: Grade) -> Optional[dict]:
        entry = self._level_entry(g.item, g.level)
        msgs = entry.get("messages", {})
        if not any(msgs.values()):
            return None
        it = self.items[g.item]
        return {
            "id": f"item:{g.item}:{g.level}",
            "kind": "item",
            "item": g.item,
            "title": it["item"],
            "areas": [it["area"]],
            "level": g.level,
            "criterion": entry.get("criterion"),
            "evidence": g.evidence,
            "template_messages": dict(msgs),
            "sources": self._sources(entry.get("sources", [])),
        }

    def _pattern_rec(self, pid: str, why: str) -> dict:
        p = self.patterns[pid]
        return {
            "id": f"pattern:{pid}",
            "kind": "pattern",
            "pattern": pid,
            "title": p["name"],
            "areas": list(p["areas"]),
            "level": "pattern",
            "criterion": p["when"],
            "evidence": why,
            "template_messages": dict(p["messages"]),
            "sources": self._sources(p["sources"]),
        }

    # ------------------------------------------------------------------ patterns
    def detect_patterns(self, req: RecommendationRequest, lv: Dict[str, str], flags: List[dict]) -> Dict[str, str]:
        def at_least(item, level):
            return item in lv and LEVEL_RANK[lv[item]] >= LEVEL_RANK[level]

        wb = req.answers.well_being
        low = THRESHOLDS["who5_item_low_max"]
        pa_low = [i for i in PA_ITEMS if at_least(i, "amber")]
        pa_red = [i for i in PA_ITEMS if at_least(i, "red")]
        sleep_red = [i for i in SLEEP_ITEMS if at_least(i, "red")]
        screens_high = at_least("screen_time", "amber")
        found: Dict[str, str] = {}

        if screens_high and pa_low:
            found["P1"] = f"screen_time={lv['screen_time']}; activity amber/red: {pa_low}"
        if screens_high and (at_least("sleep_hours", "red") or at_least("restedness", "red")):
            found["P2"] = f"screen_time={lv['screen_time']}; sleep hours/restedness red"
        if sleep_red and pa_red and wb.who5_child_item3 is not None and wb.who5_child_item4 is not None \
                and wb.who5_child_item3 <= low and wb.who5_child_item4 <= low:
            found["P3"] = f"sleep red {sleep_red}; activity red {pa_red}; WHO-5 items 3/4 low"
        if (at_least("meal_preparation", "red") or at_least("main_meal_preparer", "red")) and at_least("vegetables", "amber"):
            found["P4"] = f"convenience meals often; vegetables={lv['vegetables']}"
        if at_least("eating_company", "red") and screens_high:
            found["P5"] = "eats alone in most meals; screens high"
        if at_least("vegetables", "red") and cons.dislikes_vegetables(req.constraints):
            found["P6"] = "vegetables red; vegetables in disliked foods"
        if pa_red and (at_least("peer_support", "amber") or at_least("kidscreen_social_peers", "amber")):
            found["P7"] = f"activity red {pa_red}; peer support low"
        if flags:
            found["P8"] = "well-being flag: " + ", ".join(f["item"] for f in flags)
        school = req.answers.diet.school_meal_fraction
        if (school is not None and school >= 0.5) or "eats_at_school" in req.constraints.barriers:
            found["P9"] = "eats mainly at school"
        if 12 <= req.profile.age <= 14 and req.profile.answering_without_parent:
            found["P10"] = "adolescent answering without a parent"
        return found

    # ------------------------------------------------------------------ professional alerts
    def professional_alerts(self, req: RecommendationRequest, lv: Dict[str, str], risk: dict) -> List[dict]:
        wk = WEEK_THRESHOLDS["high" if risk["level"] == "high" else "standard"]
        h, wb = req.history, req.answers.well_being
        alerts = []

        def add(kind, item, reason, when="next_visit"):
            alerts.append({"type": kind, "item": item, "reason": reason, "when": when})

        if lv.get("sleep_quality") == "red" and h.weeks_poor_sleep_quality >= wk["sleep_quality_alert"]:
            add("persistent_poor_sleep", "sleep_quality", f"poor sleep quality for {h.weeks_poor_sleep_quality} weeks", "notify_now")
        if lv.get("restedness") == "red" and h.weeks_not_rested_despite_enough_sleep >= wk["not_rested_alert"]:
            add("not_rested_despite_sleep", "restedness", f"not rested despite enough hours for {h.weeks_not_rested_despite_enough_sleep} weeks", "notify_now")
        for item in ("kidscreen_autonomy_parents", "kidscreen_social_peers", "peer_support"):
            if lv.get(item) == "red":
                add("discuss_at_visit", item, self._level_entry(item, "red").get("criterion"))
        if wb.who5_child_item4 is not None and "restedness" in lv:
            low, high = wb.who5_child_item4 <= THRESHOLDS["who5_item_low_max"], wb.who5_child_item4 >= 4
            if (low and lv["restedness"] == "green") or (high and lv["restedness"] == "red"):
                add("who5_sleep_crosscheck", "who5_item4_crosscheck",
                    f"WHO-5 item 4 = {wb.who5_child_item4} disagrees with weekly restedness ({lv['restedness']})")
        if lv.get("paq_score") in ("amber", "red"):
            add("agree_goal_at_visit", "paq_score", "PAQ below cut-off: agree an activity goal at the visit")
        if wk["areas_red_review"]:
            stuck = [a for a, n in h.consecutive_red_weeks_by_area.items() if n >= wk["areas_red_review"]]
            if len(stuck) >= 2:
                add("early_review", ",".join(sorted(stuck)), f"high baseline risk and {len(stuck)} areas red for >= {wk['areas_red_review']} weeks", "notify_now")
        return alerts

    # ------------------------------------------------------------------ constraints
    def _apply_constraints(self, rec: dict, hard: Dict[str, str], soft: Dict[str, str]) -> None:
        avoid, reasons, fit = set(), set(), set()
        for a in AUDIENCES:
            text = rec["template_messages"].get(a)
            if not text:
                continue
            kws = cons.conflicting_keywords(text, hard)
            avoid.update(kws)
            reasons.update(hard[k] for k in kws)
            fit.update(soft[k] for k in cons.conflicting_keywords(text, soft))
        if avoid:
            rec["avoid_keywords"] = sorted(avoid)
            rec["must_avoid"] = sorted(reasons)
        if fit:
            rec["fit_notes"] = sorted(fit)

    # ------------------------------------------------------------------ main entry
    def recommend(self, payload: Union[dict, RecommendationRequest]) -> dict:
        req = payload if isinstance(payload, RecommendationRequest) else RecommendationRequest.model_validate(payload)
        risk = self.compute_risk(req.risk_markers)
        grades = grade(req, self.graded_items)
        lv = {k: g.level for k, g in grades.items()}

        flags = []
        for g in grades.values():
            entry = self._level_entry(g.item, g.level)
            if entry.get("flag"):
                flags.append({"item": g.item, "level": g.level, "criterion": entry.get("criterion"), "evidence": g.evidence,
                              "messages": entry.get("messages"), "action": "health_team_contacts_family"})
        paused = bool(flags)
        patterns = self.detect_patterns(req, lv, flags)
        alerts = self.professional_alerts(req, lv, risk)

        area_summary: Dict[str, Optional[str]] = {a: None for a in self.kb["areas"]}
        for item, level in lv.items():
            area = self.items[item]["area"]
            if area_summary[area] is None or LEVEL_RANK[level] > LEVEL_RANK[area_summary[area]]:
                area_summary[area] = level

        hard, soft = cons.hard_keywords(req.constraints), cons.soft_keywords(req.constraints)
        recs, reinforcements = [], []
        for g in grades.values():
            rec = self._item_rec(g)
            if not rec:
                continue
            (reinforcements if g.level == "green" else recs).append(rec)
        for pid, why in patterns.items():
            recs.append(self._pattern_rec(pid, why))
        for rec in recs + reinforcements:
            self._apply_constraints(rec, hard, soft)

        recently = set(req.history.recently_sent)
        for rec in recs:
            score = SCORE[rec["level"]] - (RECENTLY_SENT_PENALTY if rec["id"] in recently else 0)
            score -= SOFT_CONFLICT_PENALTY if rec.get("fit_notes") else 0
            if rec["kind"] == "pattern":
                # More red areas behind a pattern -> more urgent; P10 frames the week (adolescent picks the goal).
                score += 10 * sum(area_summary.get(a) == "red" for a in rec["areas"])
                score += 100 if rec["pattern"] == "P10" else 0
            rec["priority"] = score
        order = {k: i for i, k in enumerate(self.items)}
        pattern_no = lambda r: int(r["pattern"][1:]) if r["kind"] == "pattern" else 0  # noqa: E731
        recs.sort(key=lambda r: (-r["priority"], pattern_no(r), order.get(r.get("item"), -1)))

        # Weekly cadence
        n_plan = req.options.max_messages or risk["messages_per_week"]
        notes = []
        if lv.get("who5_parent") == "amber" and not req.options.max_messages:
            n_plan = 1
            notes.append("Parent WHO-5 low: goals kept very small (1 message this week).")

        if paused:
            child_flagged = any(f["item"] in CHILD_FLAG_ITEMS for f in flags)
            p8 = next(r for r in recs if r["id"] == "pattern:P8")
            if not child_flagged:
                p8["template_messages"]["child"] = None
            plan = [p8]
            withheld = len([r for r in recs if r["id"] != "pattern:P8"])
            recs, reinforcements = [p8], []
            notes.append("Coaching paused because of a well-being flag; the health team contacts the family.")
        else:
            plan = self._select_plan(recs, n_plan)
            withheld = 0
            if not req.options.include_reinforcements:
                reinforcements = []

        # Personalisation (LLM) + constraint enforcement
        ctx = {
            "language": req.profile.language,
            "age": req.profile.age,
            "adolescent_alone": "P10" in patterns,
            "strict_neutral": bool(req.answers.well_being.happy_with_self_low),
            "cultural_notes": req.constraints.cultural_notes,
        }
        llm_meta = {"used": False, "requested": req.options.use_llm}
        if req.options.use_llm:
            target = plan + reinforcements[:2] if req.options.llm_scope == "plan" else recs + reinforcements
            rewritten, llm_meta = self.llm.personalize(target, ctx)
            llm_meta["requested"] = True
        else:
            rewritten = {}

        adaptations = []
        for rec in recs + reinforcements:
            final = {}
            new = rewritten.get(rec["id"], {})
            for a in AUDIENCES:
                template = rec["template_messages"].get(a)
                if not template:
                    final[a] = None
                    continue
                if a in new:
                    final[a] = new[a]
                elif rec.get("avoid_keywords") and cons.conflicting_keywords(template, {k: "" for k in rec["avoid_keywords"]}):
                    final[a] = None
                    adaptations.append({"id": rec["id"], "audience": a, "action": "removed", "reason": rec["must_avoid"]})
                else:
                    final[a] = template
            rec["messages"] = final
            rec["personalized"] = bool(new)
            rec["language"] = req.profile.language if new else "en"
            if new and rec.get("must_avoid"):
                adaptations.append({"id": rec["id"], "action": "adapted_by_llm", "reason": rec["must_avoid"]})
            if rec.get("fit_notes") and not new:
                adaptations.append({"id": rec["id"], "action": "kept_with_barrier_note", "reason": rec["fit_notes"]})

        # Drop recommendations that lost every message because of hard constraints, then refill the plan.
        empty = {r["id"] for r in recs if not any(r["messages"].values())}
        if empty and not paused:
            recs = [r for r in recs if r["id"] not in empty]
            plan = self._select_plan(recs, n_plan)
        reinforcements = [r for r in reinforcements if any(r["messages"].values())]

        if req.profile.language != "en" and not any(r.get("personalized") for r in plan):
            notes.append(f"LLM unavailable or disabled: messages returned in English (requested '{req.profile.language}').")

        return {
            "request_id": str(uuid.uuid4()),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "kb": {"version": self.kb["version"], "source_file": self.kb["source_file"]},
            "child": {"child_id": req.profile.child_id, "age": req.profile.age, "language": req.profile.language,
                      "audience_mode": "adolescent_alone" if "P10" in patterns else "family"},
            "risk": risk,
            "status": "paused" if paused else "coaching",
            "flags": flags,
            "professional_alerts": alerts,
            "area_summary": area_summary,
            "grades": [g.to_dict() for g in grades.values()],
            "patterns": [{"id": pid, "name": self.patterns[pid]["name"], "evidence": why} for pid, why in patterns.items()],
            "weekly_plan": [self._public(r) for r in plan],
            "recommendations": [self._public(r) for r in recs],
            "reinforcements": [self._public(r) for r in reinforcements],
            "withheld_recommendations": withheld,
            "adaptations": adaptations,
            "safety": {"weight_neutral": True, "strict_body_neutral": ctx["strict_neutral"],
                       "portion_guidance": "never tells the child to eat less or more"},
            "llm": llm_meta,
            "notes": notes,
        }

    @staticmethod
    def _select_plan(recs: List[dict], n: int) -> List[dict]:
        """Pick the top ``n`` recommendations, preferring areas not yet covered."""
        plan, covered = [], set()
        for r in recs:
            if len(plan) >= n:
                break
            if not set(r["areas"]) <= covered:
                plan.append(r)
                covered.update(r["areas"])
        for r in recs:
            if len(plan) >= n:
                break
            if r not in plan:
                plan.append(r)
        return plan

    @staticmethod
    def _public(rec: dict) -> dict:
        keys = ("id", "kind", "item", "pattern", "title", "areas", "level", "criterion", "evidence", "messages",
                "template_messages", "personalized", "language", "must_avoid", "fit_notes", "priority", "sources")
        return {k: rec[k] for k in keys if k in rec}
