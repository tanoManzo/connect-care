"""Build the behavioral knowledge base (JSON) from the clinical Excel workbook.

The Excel file stays the single source of truth that the clinical team edits.
Run this script after every change to regenerate ``behavioral_kb.json``:

    python knowledge_base/build_kb.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import openpyxl

HERE = Path(__file__).resolve().parent
DEFAULT_EXCEL = HERE / "Obesity_risk_recommendations.xlsx"
DEFAULT_OUT = HERE / "behavioral_kb.json"

AREA_KEYS = {
    "Diet and food intake patterns": "diet",
    "Physical activity": "physical_activity",
    "Sedentary behaviour and screens": "sedentary_screens",
    "Sleep and rest": "sleep",
    "Well-being": "well_being",
}

# Excel "Item" text -> stable item key used by the API.
ITEM_KEYS = {
    "How healthy was your eating today?": "eating_healthy",
    "How was the meal prepared?": "meal_preparation",
    "Who usually prepares the main meals?": "main_meal_preparer",
    "Vegetables in the meal (cooked, raw, hidden)": "vegetables",
    "Fresh fruit (in the dish or as dessert)": "fruit",
    "Protein type (legumes, fish, egg, white meat, red or processed meat)": "protein",
    "Plate balance (starchy foods with the rest of the meal)": "plate_balance",
    "Fats and oils": "fats_oils",
    "Eating alone or with family/friends": "eating_company",
    "Child involvement in shopping and cooking": "child_involvement",
    "Portion eaten": "portion_eaten",
    "Active time today": "active_time",
    "Effort during active time": "effort",
    "PAQ summary score (1-5)": "paq_score",
    "Activity at school (PE, recess, lunch)": "school_activity",
    "After school, evenings and weekend activity": "after_school_weekend",
    "Activity by day of the week": "activity_by_day",
    "Recreational screen time today": "screen_time",
    "Free time described best (PAQ item 8)": "free_time_paq8",
    "Hours slept last night": "sleep_hours",
    "Sleep quality last night": "sleep_quality",
    "How rested on waking": "restedness",
    "Item 4: woke up feeling fresh and rested": "who5_item4_crosscheck",
    "WHO-5 total, child (raw score x4 = 0-100)": "who5_child",
    "WHO-5 total, parent": "who5_parent",
    "Psychological well-being (7 items)": "kidscreen_psychological",
    "Autonomy and relationship with parents (7 items)": "kidscreen_autonomy_parents",
    "Social support and peers (4 items)": "kidscreen_social_peers",
    "School environment (4 items)": "kidscreen_school",
    "Support from family last week": "family_support",
    "Support from friends or classmates last week": "peer_support",
    "Happy with the way you are": "happy_with_self",
}

PATTERN_AREAS_SPLIT = re.compile(r"\s*,\s*")


def _clean(value):
    """Normalise empty cells and the '—' placeholder to None."""
    if value is None:
        return None
    text = str(value).strip()
    return None if text in {"", "—", "-"} else text


def _sources(value):
    text = _clean(value)
    return [s.strip() for s in text.split(";")] if text else []


def build(excel_path: Path) -> dict:
    wb = openpyxl.load_workbook(excel_path, data_only=True)

    # --- Rules and recommendations -------------------------------------------------
    items: dict[str, dict] = {}
    ws = wb["Rules and recommendations"]
    for row in list(ws.iter_rows(values_only=True))[1:]:
        if not any(row):
            continue
        area, item, questionnaire, when, level, criterion, parent, child, family, source, flag = row[:11]
        if item not in ITEM_KEYS:
            raise ValueError(f"Unknown item in Excel (add it to ITEM_KEYS): {item!r}")
        key = ITEM_KEYS[item]
        entry = items.setdefault(
            key,
            {
                "key": key,
                "area": AREA_KEYS[area],
                "area_label": area,
                "item": item,
                "questionnaire": questionnaire,
                "when_collected": when,
                "graded": True,
                "levels": {},
            },
        )
        level_key = str(level).strip().lower().replace(" ", "_")
        if level_key == "not_graded":
            entry["graded"] = False
            entry["note"] = _clean(criterion)
            continue
        entry["levels"][level_key] = {
            "criterion": _clean(criterion),
            "messages": {"parent": _clean(parent), "child": _clean(child), "family": _clean(family)},
            "sources": _sources(source),
            "flag": bool(_clean(flag)),
        }

    # --- Combined patterns ---------------------------------------------------------
    patterns = []
    ws = wb["Combined patterns"]
    for row in list(ws.iter_rows(values_only=True))[1:]:
        if not any(row):
            continue
        pid, name, when, parent, child, family, areas, source = row[:8]
        patterns.append(
            {
                "id": pid,
                "name": name,
                "when": when,
                "messages": {"parent": _clean(parent), "child": _clean(child), "family": _clean(family)},
                "areas": [AREA_KEYS[a] for a in PATTERN_AREAS_SPLIT.split(areas.strip())],
                "sources": _sources(source),
            }
        )

    # --- Risk level ----------------------------------------------------------------
    ws = wb["Risk level"]
    rows = [r for r in ws.iter_rows(values_only=True) if any(r)]
    risk = {"factor_groups": [], "baseline_levels": {}, "constraints_policy": None}
    section = "factors"
    for row in rows:
        first = _clean(row[0])
        if first in {"Group"}:
            continue
        if first == "Baseline risk":
            section = "levels"
            continue
        if first == "Constraints":
            risk["constraints_policy"] = {"description": _clean(row[1]), "use": _clean(row[2])}
            continue
        if section == "factors":
            risk["factor_groups"].append({"group": first, "factors": _clean(row[1]), "use": _clean(row[2])})
        else:
            risk["baseline_levels"][first.lower()] = {"when": _clean(row[1]), "app_behaviour": _clean(row[2])}

    # --- Sources -------------------------------------------------------------------
    sources = {}
    ws = wb["Sources"]
    for row in list(ws.iter_rows(values_only=True))[1:]:
        if not any(row):
            continue
        short, title, org, link = row[:4]
        sources[short] = {"title": title, "organisation": org, "link": link}

    return {
        "version": 1,
        "source_file": excel_path.name,
        "areas": {v: k for k, v in AREA_KEYS.items()},
        "items": items,
        "patterns": patterns,
        "risk": risk,
        "sources": sources,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--excel", type=Path, default=DEFAULT_EXCEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    kb = build(args.excel)
    args.out.write_text(json.dumps(kb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(kb['items'])} items, {len(kb['patterns'])} patterns, {len(kb['sources'])} sources)")


if __name__ == "__main__":
    main()
