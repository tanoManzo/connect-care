"""Grade raw questionnaire / app answers into green / amber / red per KB item.

Numeric cut-offs that the Excel describes only in words ("most", "some", "about half")
are centralised in ``THRESHOLDS`` so the clinical team can review and tune them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

from .schemas import RecommendationRequest

THRESHOLDS = {
    # Fractions of photographed meals / days
    "vegetables_green_min": 0.60,   # "in most lunches and dinners"
    "vegetables_red_below": 0.25,   # "fewer than 1 in 4 main meals"
    "fruit_green_min": 0.60,        # "fruit on most days"
    "fruit_red_below": 0.20,        # "rarely or never"
    "fats_amber_min": 0.10,         # butter/cream/mayo "in some meals"
    "fats_red_min": 0.50,           # "in most meals"
    "alone_amber_min": 0.35,        # "alone in about half of meals"
    "alone_red_min": 0.65,          # "alone in most meals"
    "meat_amber_above": 4,          # "more than 3-4 times a week"
    # Physical activity
    "active_green_min": 60,
    "active_amber_min": 30,
    "paq_c_cutoff": 2.9,
    "paq_a_cutoff": 2.75,
    "paq_red_below": 2.0,
    # Screens (hours of recreational screen time)
    "screen_green_max": 2.0,
    "screen_amber_max": 4.0,
    # Sleep
    "sleep_green_min": 9.0,
    "sleep_red_below": 7.0,
    # Well-being
    "who5_green_above": 50,
    "who5_red_max": 28,
    "kidscreen_t_cutoff": 40,
    "kidscreen_very_low_t": 30,
    "who5_item_low_max": 2,         # WHO-5 item (0-5) considered "low"
}

# Item criteria in weeks (fixed: "not at all for 3+ weeks").
SUPPORT_RED_WEEKS = 3

# Multi-week professional-alert rules. High baseline risk -> lower threshold for alerts only
# (Excel, "Risk level"); it never changes how items are graded.
WEEK_THRESHOLDS = {
    "standard": {"sleep_quality_alert": 4, "not_rested_alert": 3, "areas_red_review": None},
    "high": {"sleep_quality_alert": 3, "not_rested_alert": 2, "areas_red_review": 2},
}

LEVELS = ("green", "amber", "red")


@dataclass
class Grade:
    item: str
    level: str
    source: str  # "answers" or "levels"
    evidence: str

    def to_dict(self):
        return asdict(self)


def who5_percent(raw: Optional[int]) -> Optional[int]:
    return None if raw is None else raw * 4


def _band(value, green_min, red_below):
    if value >= green_min:
        return "green"
    return "red" if value < red_below else "amber"


def grade_answers(req: RecommendationRequest) -> Dict[str, Grade]:
    """Grade every item for which raw answers are available."""
    t = THRESHOLDS
    a = req.answers
    d, pa, sd, sl, wb = a.diet, a.physical_activity, a.sedentary, a.sleep, a.well_being
    age = req.profile.age
    out: Dict[str, Grade] = {}

    def put(item, level, evidence):
        out[item] = Grade(item, level, "answers", evidence)

    # ---- Diet ---------------------------------------------------------------------
    if d.eating_healthy:
        lvl = {"very_healthy": "green", "somewhat_healthy": "green", "neither": "amber"}.get(d.eating_healthy, "red")
        put("eating_healthy", lvl, f"eating_healthy={d.eating_healthy}")
    if d.precooked_or_takeaway_per_week is not None:
        n = d.precooked_or_takeaway_per_week
        put("meal_preparation", "green" if n == 0 else "amber" if n <= 2 else "red", f"pre-cooked/takeaway {n}x/week")
    if d.main_meal_preparer:
        lvl = {"family_or_school": "green", "ready_made_sometimes": "amber", "mainly_ready_made": "red"}[d.main_meal_preparer]
        put("main_meal_preparer", lvl, f"main_meal_preparer={d.main_meal_preparer}")
    if d.vegetable_meal_fraction is not None or d.vegetables_only_hidden:
        f = d.vegetable_meal_fraction
        if f is not None and f < t["vegetables_red_below"]:
            lvl = "red"
        elif d.vegetables_only_hidden or (f is not None and f < t["vegetables_green_min"]):
            lvl = "amber"
        else:
            lvl = "green"
        put("vegetables", lvl, f"vegetables in {f if f is not None else '?'} of meals, only_hidden={bool(d.vegetables_only_hidden)}")
    if d.fruit_day_fraction is not None:
        put("fruit", _band(d.fruit_day_fraction, t["fruit_green_min"], t["fruit_red_below"]), f"fruit on {d.fruit_day_fraction:.0%} of days")
    # A "no" to a red-only question rules out red but cannot prove green: grade only with supporting data.
    if d.red_or_processed_meat_most_meals or d.meat_meals_per_week is not None:
        if d.red_or_processed_meat_most_meals:
            lvl = "red"
        elif d.meat_meals_per_week > t["meat_amber_above"]:
            lvl = "amber"
        else:
            lvl = "green"
        put("protein", lvl, f"meat {d.meat_meals_per_week}x/week, red/processed most meals={bool(d.red_or_processed_meat_most_meals)}")
    if d.plate_balance:
        lvl = {"balanced": "green", "starch_and_protein_no_vegetables": "amber", "mostly_starch": "red"}[d.plate_balance]
        put("plate_balance", lvl, f"plate_balance={d.plate_balance}")
    if d.butter_cream_mayo_meal_fraction is not None:
        f = d.butter_cream_mayo_meal_fraction
        lvl = "red" if f >= t["fats_red_min"] else "amber" if f >= t["fats_amber_min"] else "green"
        put("fats_oils", lvl, f"butter/cream/mayo in {f:.0%} of meals")
    if d.alone_meal_fraction is not None:
        f = d.alone_meal_fraction
        lvl = "red" if f >= t["alone_red_min"] else "amber" if f >= t["alone_amber_min"] else "green"
        put("eating_company", lvl, f"eats alone in {f:.0%} of meals")
    if d.child_involvement:
        lvl = {"regularly": "green", "sometimes": "amber", "never": "red"}[d.child_involvement]
        put("child_involvement", lvl, f"child_involvement={d.child_involvement}")

    # ---- Physical activity -----------------------------------------------------------
    if pa.active_minutes_today is not None:
        m = pa.active_minutes_today
        put("active_time", "green" if m >= t["active_green_min"] else "amber" if m >= t["active_amber_min"] else "red", f"{m} active minutes")
    if pa.effort:
        if pa.effort in ("moderate", "vigorous"):
            lvl = "green"
        elif pa.active_minutes_today is not None and pa.active_minutes_today < t["active_amber_min"]:
            lvl = "red"  # Excel: graded through active time (light and < 30 min)
        else:
            lvl = "amber"
        put("effort", lvl, f"effort={pa.effort}")
    if pa.paq_score is not None:
        version = pa.paq_version or ("A" if age >= 14 else "C")
        cutoff = t["paq_a_cutoff"] if version == "A" else t["paq_c_cutoff"]
        put("paq_score", _band(pa.paq_score, cutoff, t["paq_red_below"]), f"PAQ-{version} score {pa.paq_score} (cut-off {cutoff})")
    if pa.school_activity:
        lvl = {"plays_a_lot": "green", "plays_a_little": "amber", "sits_or_stands": "red"}[pa.school_activity]
        put("school_activity", lvl, f"school_activity={pa.school_activity}")
    times = [pa.after_school_active_times, pa.evening_active_times, pa.weekend_active_times]
    if all(x is not None for x in times):  # criterion is "in each" period
        n = min(times)
        put("after_school_weekend", "green" if n >= 3 else "amber" if n >= 1 else "red", f"min active times after school/evening/weekend = {n}")
    if pa.inactive_days_per_week is not None:
        n = pa.inactive_days_per_week
        put("activity_by_day", "green" if n <= 2 else "amber" if n <= 4 else "red", f"{n} inactive days/week")

    # ---- Sedentary behaviour and screens ------------------------------------------------
    if sd.screen_hours_today is not None:
        h = sd.screen_hours_today
        lvl = "green" if h <= t["screen_green_max"] else "amber" if h <= t["screen_amber_max"] else "red"
        put("screen_time", lvl, f"{h} h recreational screens")
    if sd.free_time_physical_times_per_week is not None:
        n = sd.free_time_physical_times_per_week
        put("free_time_paq8", "green" if n >= 3 else "amber" if n >= 1 else "red", f"physical free-time {n}x/week")

    # ---- Sleep ----------------------------------------------------------------------------
    if sl.sleep_hours is not None:
        h = sl.sleep_hours
        if h >= t["sleep_green_min"]:
            lvl = "green"
        elif h < t["sleep_red_below"] or age <= 11:
            lvl = "red"  # 7-8 h is red at ages 6-11
        else:
            lvl = "amber"
        put("sleep_hours", lvl, f"{h} h sleep at age {age}")
    if sl.sleep_quality:
        lvl = {"very_good": "green", "good": "green", "fair": "amber"}.get(sl.sleep_quality, "red")
        put("sleep_quality", lvl, f"sleep_quality={sl.sleep_quality}")
    if sl.restedness:
        lvl = {"not_at_all": "red", "slightly": "amber"}.get(sl.restedness, "green")
        put("restedness", lvl, f"restedness={sl.restedness}")

    # ---- Well-being -------------------------------------------------------------------------
    for item, raw in (("who5_child", wb.who5_child_raw), ("who5_parent", wb.who5_parent_raw)):
        if raw is not None:
            pct = who5_percent(raw)
            lvl = "green" if pct > t["who5_green_above"] else "red" if pct <= t["who5_red_max"] else "amber"
            put(item, lvl, f"WHO-5 {pct}/100")
    cut = t["kidscreen_t_cutoff"]
    psych_low = (wb.kidscreen_psychological_t is not None and wb.kidscreen_psychological_t < cut) or bool(wb.kidscreen_distress_often)
    if wb.kidscreen_psychological_t is not None or wb.kidscreen_distress_often:
        lvl = "red" if wb.kidscreen_distress_often else "amber" if psych_low else "green"
        put("kidscreen_psychological", lvl, f"T={wb.kidscreen_psychological_t}, distress_often={bool(wb.kidscreen_distress_often)}")
    for item, score, red_flag in (
        ("kidscreen_autonomy_parents", wb.kidscreen_autonomy_parents_t, wb.parents_never_have_time),
        ("kidscreen_social_peers", wb.kidscreen_social_peers_t, wb.never_with_friends),
    ):
        if score is not None or red_flag:
            lvl = "red" if red_flag else "amber" if (score is not None and score < cut) else "green"
            put(item, lvl, f"T={score}, red_criterion={bool(red_flag)}")
    if wb.kidscreen_school_t is not None:
        s = wb.kidscreen_school_t
        lvl = "red" if (s < t["kidscreen_very_low_t"] and psych_low) else "amber" if s < cut else "green"
        put("kidscreen_school", lvl, f"T={s}, low psychological well-being={psych_low}")

    who5_low = any(p is not None and p <= t["who5_green_above"] for p in (who5_percent(wb.who5_child_raw), who5_percent(wb.who5_parent_raw)))
    weeks = req.history
    if wb.family_support:
        if wb.family_support == "not_at_all" and (weeks.weeks_no_family_support >= SUPPORT_RED_WEEKS or who5_low):
            lvl = "red"
        elif wb.family_support in ("not_at_all", "a_little"):
            lvl = "amber"
        else:
            lvl = "green"
        put("family_support", lvl, f"family_support={wb.family_support}, weeks_none={weeks.weeks_no_family_support}, who5_low={who5_low}")
    if wb.peer_support:
        if wb.peer_support == "not_at_all" and weeks.weeks_no_peer_support >= SUPPORT_RED_WEEKS:
            lvl = "red"
        elif wb.peer_support in ("not_at_all", "a_little"):
            lvl = "amber"
        else:
            lvl = "green"
        put("peer_support", lvl, f"peer_support={wb.peer_support}, weeks_none={weeks.weeks_no_peer_support}")

    return out


def grade(req: RecommendationRequest, graded_items) -> Dict[str, Grade]:
    """Grade answers, then apply pre-graded ``levels`` (which take precedence)."""
    grades = grade_answers(req)
    for item, level in req.levels.items():
        if item not in graded_items:
            raise ValueError(f"Unknown or non-graded item in 'levels': {item!r}. Valid: {sorted(graded_items)}")
        grades[item] = Grade(item, level, "levels", "pre-graded")
    return grades
