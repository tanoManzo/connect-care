import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from engine import BehavioralEngine
from engine.llm import LLMPersonalizer, forbidden_introduced, validate_message

HERE = Path(__file__).resolve().parent.parent
EXAMPLES = {p.stem: json.loads(p.read_text()) for p in (HERE / "examples").glob("*.json")}


class FakeClient:
    """Minimal stand-in for the OpenAI client used against vLLM."""

    def __init__(self, transform):
        self.transform = transform
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="fake")]))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        items = json.loads(kwargs["messages"][1]["content"].split("(JSON):\n", 1)[1])["messages"]
        out = {"messages": [{"id": i["id"], **{a: (self.transform(i[a]) if i.get(a) else None) for a in ("parent", "child", "family")}} for i in items]}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(out)))])


class DownClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._fail))

    def _fail(self, **_):
        raise ConnectionError("vLLM down")


@pytest.fixture
def engine():
    return BehavioralEngine(llm=LLMPersonalizer(client=DownClient()))


def req(age=10, **sections):
    payload = {"profile": {"age": age}, "answers": {}, "options": {"use_llm": False}}
    for key, value in sections.items():
        if key in ("diet", "physical_activity", "sedentary", "sleep", "well_being"):
            payload["answers"][key] = value
        else:
            payload[key] = value
    return payload


def grades(out):
    return {g["item"]: g["level"] for g in out["grades"]}


# ------------------------------------------------------------------ grading
@pytest.mark.parametrize("minutes,level", [(75, "green"), (60, "green"), (59, "amber"), (30, "amber"), (29, "red")])
def test_active_time(engine, minutes, level):
    assert grades(engine.recommend(req(physical_activity={"active_minutes_today": minutes})))["active_time"] == level


@pytest.mark.parametrize("hours,level", [(1, "green"), (2, "green"), (3, "amber"), (4, "amber"), (4.5, "red")])
def test_screen_time(engine, hours, level):
    assert grades(engine.recommend(req(sedentary={"screen_hours_today": hours})))["screen_time"] == level


@pytest.mark.parametrize("age,hours,level", [(8, 9.5, "green"), (8, 8, "red"), (8, 6.5, "red"), (13, 8, "amber"), (13, 6.5, "red"), (13, 9, "green")])
def test_sleep_hours_by_age(engine, age, hours, level):
    assert grades(engine.recommend(req(age=age, sleep={"sleep_hours": hours})))["sleep_hours"] == level


@pytest.mark.parametrize("age,score,level", [(10, 2.9, "green"), (10, 2.8, "amber"), (14, 2.8, "green"), (10, 1.9, "red")])
def test_paq_cutoffs(engine, age, score, level):
    assert grades(engine.recommend(req(age=age, physical_activity={"paq_score": score})))["paq_score"] == level


@pytest.mark.parametrize("raw,level", [(13, "green"), (12, "amber"), (8, "amber"), (7, "red")])
def test_who5(engine, raw, level):
    assert grades(engine.recommend(req(well_being={"who5_child_raw": raw})))["who5_child"] == level


def test_effort_light_and_short_is_red(engine):
    g = grades(engine.recommend(req(physical_activity={"active_minutes_today": 20, "effort": "light"})))
    assert g["effort"] == "red" and g["active_time"] == "red"


def test_pre_graded_levels_override_answers(engine):
    out = engine.recommend(req(sedentary={"screen_hours_today": 1}, levels={"screen_time": "red"}))
    assert grades(out)["screen_time"] == "red"
    assert next(g for g in out["grades"] if g["item"] == "screen_time")["source"] == "levels"


def test_unknown_level_item_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.recommend(req(levels={"portion_eaten": "red"}))


# ------------------------------------------------------------------ risk
@pytest.mark.parametrize("markers,level,per_week", [
    ({}, "low", 1),
    ({"maternal_smoking": True}, "low", 1),
    ({"maternal_smoking": True, "caesarean_birth": True}, "medium", 2),
    ({"mother_bmi": 31}, "medium", 2),
    ({"mother_bmi": 31, "father_bmi": 30}, "high", 2),
    ({"rapid_infant_weight_gain": True}, "high", 2),
    ({"preterm_birth": True, "not_breastfed": True, "deprived_area": True, "single_parent_household": True}, "high", 2),
    ({"baseline_risk": "medium", "rapid_infant_weight_gain": True}, "medium", 2),
])
def test_risk_levels(engine, markers, level, per_week):
    r = engine.compute_risk(markers)
    assert (r["level"], r["messages_per_week"]) == (level, per_week)


def test_plan_size_follows_cadence(engine):
    many_reds = {"screen_time": "red", "fruit": "red", "sleep_hours": "red", "active_time": "red"}
    assert len(engine.recommend(req(levels=many_reds))["weekly_plan"]) == 1
    assert len(engine.recommend(req(levels=many_reds, risk_markers={"mother_bmi": 32}))["weekly_plan"]) == 2


# ------------------------------------------------------------------ patterns & flags
def pattern_ids(out):
    return {p["id"] for p in out["patterns"]}


def test_p1_screens_instead_of_play(engine):
    out = engine.recommend(req(levels={"screen_time": "amber", "active_time": "red"}))
    assert "P1" in pattern_ids(out) and out["weekly_plan"][0]["id"] == "pattern:P1"


def test_p3_requires_who5_items(engine):
    lv = {"sleep_quality": "red", "active_time": "red"}
    assert "P3" not in pattern_ids(engine.recommend(req(levels=lv)))
    out = engine.recommend(req(levels=lv, well_being={"who5_child_item3": 1, "who5_child_item4": 2}))
    assert "P3" in pattern_ids(out)


def test_p6_picky_eater_needs_disliked_vegetable(engine):
    assert "P6" not in pattern_ids(engine.recommend(req(levels={"vegetables": "red"})))
    out = engine.recommend(req(levels={"vegetables": "red"}, constraints={"disliked_foods": ["Broccoli"]}))
    assert "P6" in pattern_ids(out)


def test_p9_and_p10(engine):
    out = engine.recommend(req(age=13, profile={"age": 13, "answering_without_parent": True}, constraints={"barriers": ["eats_at_school"]}))
    assert {"P9", "P10"} <= pattern_ids(out)
    assert out["weekly_plan"][0]["id"] == "pattern:P10"
    assert out["child"]["audience_mode"] == "adolescent_alone"


def test_wellbeing_flag_pauses_coaching(engine):
    out = engine.recommend(EXAMPLES["low_mood_flag"] | {"options": {"use_llm": False}})
    assert out["status"] == "paused"
    assert [r["id"] for r in out["weekly_plan"]] == ["pattern:P8"]
    assert out["reinforcements"] == [] and out["withheld_recommendations"] > 0
    assert {f["item"] for f in out["flags"]} == {"who5_child", "kidscreen_psychological"}
    assert out["weekly_plan"][0]["messages"]["child"]


def test_parent_only_flag_has_no_child_message(engine):
    out = engine.recommend(req(well_being={"who5_parent_raw": 5}, levels={"screen_time": "red"}))
    assert out["status"] == "paused"
    assert out["weekly_plan"][0]["messages"]["child"] is None


def test_parent_low_wellbeing_keeps_goals_small(engine):
    out = engine.recommend(req(well_being={"who5_parent_raw": 10}, risk_markers={"mother_bmi": 32},
                               levels={"screen_time": "red", "fruit": "red"}))
    assert out["status"] == "coaching" and len(out["weekly_plan"]) == 1


def test_family_support_red_needs_weeks_or_low_who5(engine):
    assert grades(engine.recommend(req(well_being={"family_support": "not_at_all"})))["family_support"] == "amber"
    out = engine.recommend(req(well_being={"family_support": "not_at_all"}, history={"weeks_no_family_support": 3}))
    assert grades(out)["family_support"] == "red" and out["status"] == "paused"


def test_professional_alerts_lower_threshold_for_high_risk(engine):
    base = req(sleep={"sleep_quality": "poor"}, history={"weeks_poor_sleep_quality": 3})
    assert not engine.recommend(base)["professional_alerts"]
    high = engine.recommend(base | {"risk_markers": {"baseline_risk": "high"}})
    assert high["professional_alerts"][0]["type"] == "persistent_poor_sleep"


def test_high_risk_early_review(engine):
    out = engine.recommend(EXAMPLES["pre_graded_levels"] | {"options": {"use_llm": False}})
    assert any(a["type"] == "early_review" for a in out["professional_alerts"])


def test_recently_sent_is_rotated_down(engine):
    lv = {"screen_time": "red", "fruit": "amber"}
    first = engine.recommend(req(levels=lv))["weekly_plan"][0]["id"]
    second = engine.recommend(req(levels=lv, history={"recently_sent": [first]}))["weekly_plan"][0]["id"]
    assert first != second


# ------------------------------------------------------------------ constraints
def test_hard_constraint_removes_conflicting_message_without_llm(engine):
    out = engine.recommend(req(levels={"eating_healthy": "red"}, constraints={"intolerances": ["lactose"]}))
    rec = next(r for r in out["recommendations"] if r["id"] == "item:eating_healthy:red")
    assert rec["messages"]["parent"] is None and rec["messages"]["child"] is None  # both mention dairy/yogurt
    assert rec["messages"]["family"]
    assert any(a["action"] == "removed" for a in out["adaptations"])


def test_vegetarian_protein_red_drops_fish_messages(engine):
    out = engine.recommend(req(levels={"protein": "red"}, constraints={"dietary_choices": ["vegetarian"]}))
    rec = next(r for r in out["recommendations"] if r["id"] == "item:protein:red")
    assert all("fish" not in (m or "") for m in rec["messages"].values())


def test_constraint_free_request_has_no_adaptations(engine):
    assert engine.recommend(EXAMPLES["healthy_week"])["adaptations"] == []


# ------------------------------------------------------------------ LLM layer
def test_llm_rewrites_and_is_validated():
    client = FakeClient(lambda t: "Personalised: " + t)
    eng = BehavioralEngine(llm=LLMPersonalizer(client=client))
    out = eng.recommend(req(levels={"screen_time": "red"}, profile={"age": 9, "language": "ca"}, options={"use_llm": True}))
    plan = out["weekly_plan"][0]
    assert out["llm"]["used"] and plan["personalized"] and plan["language"] == "ca"
    assert plan["messages"]["parent"].startswith("Personalised: ")
    assert "Catalan" in client.calls[0]["messages"][0]["content"]
    assert "response_format" in client.calls[0]


def test_llm_output_with_weight_talk_falls_back_to_template():
    eng = BehavioralEngine(llm=LLMPersonalizer(client=FakeClient(lambda t: t + " This helps you lose weight.")))
    out = eng.recommend(req(levels={"screen_time": "red"}, options={"use_llm": True}))
    plan = out["weekly_plan"][0]
    assert plan["messages"] == plan["template_messages"]
    assert all(r["reason"].startswith("forbidden") for r in out["llm"]["rejected"])


def test_llm_must_remove_conflicting_food():
    eng = BehavioralEngine(llm=LLMPersonalizer(client=FakeClient(lambda t: t.replace("yogurt", "plant-based drink"))))
    out = eng.recommend(req(levels={"eating_healthy": "red"}, constraints={"intolerances": ["lactose"]}, options={"use_llm": True}))
    rec = out["weekly_plan"][0]
    assert "yogurt" not in rec["messages"]["child"] and rec["personalized"]


def test_llm_down_falls_back(engine):
    out = engine.recommend(req(levels={"screen_time": "red"}, profile={"age": 10, "language": "es"}, options={"use_llm": True}))
    assert not out["llm"]["used"] and "error" in out["llm"]
    assert out["weekly_plan"][0]["messages"] == out["weekly_plan"][0]["template_messages"]
    assert any("English" in n for n in out["notes"])


@pytest.mark.parametrize("template,candidate,lang,bad", [
    ("Go to bed early.", "Ve a dormir pronto para bajar de peso.", "es", True),
    ("Go to bed early.", "Gå tidligt i seng, så du ikke bliver fed.", "da", True),
    ("Go to bed early.", "Vés a dormir aviat.", "ca", False),
    ("Never use food as reward or punishment.", "No facis servir el menjar com a premi ni càstig.", "ca", False),
    ("Avoid comments about body or weight.", "Evita comentarios sobre el cuerpo o el peso.", "es", False),
])
def test_forbidden_terms_multilingual(template, candidate, lang, bad):
    assert bool(forbidden_introduced(template, candidate, lang)) is bad


def test_validate_message_rules():
    assert validate_message(None, "anything", "en", []) == (None, None)
    assert validate_message("Eat fruit.", "", "en", [])[1] == "empty"
    assert validate_message("Eat fruit.", "x" * 400, "en", [])[1] == "too_long"
    assert validate_message("Have a yogurt.", "Have a yogurt today.", "en", ["yogurt"])[1].startswith("constraint_not_removed")


# ------------------------------------------------------------------ review regressions
@pytest.mark.parametrize("lang,candidate", [("es", "Toma un yogur."), ("ca", "Pren un iogurt."), ("da", "Spis en yoghurt.")])
def test_translated_restricted_food_is_rejected(lang, candidate):
    assert validate_message("Have a yogurt.", candidate, lang, ["yogurt"])[1].startswith("constraint_not_removed")


def test_untranslatable_restriction_fails_closed():
    reason = validate_message("Try broccoli.", "Prova una fruita.", "ca", ["broccoli"])[1]
    assert reason and "unverifiable" in reason
    assert validate_message("Try broccoli.", "Try a carrot.", "en", ["broccoli"]) == ("Try a carrot.", None)


def test_numbers_must_be_preserved():
    assert validate_message("Play for 60 minutes.", "Play for 600 minutes.", "en", [])[1] == "numbers_changed"
    assert validate_message("Play for 60 minutes.", "Juga 60 minuts.", "ca", [])[1] is None


def test_negation_of_sensitive_concept_must_be_kept():
    template = "Never use food as reward or punishment."
    assert validate_message(template, "Use food as a reward.", "en", [])[1].startswith("negation_lost")
    assert validate_message(template, "Nunca uses la comida como premio o castigo.", "es", [])[1] is None


def test_word_limit_per_audience():
    assert validate_message("Eat fruit.", " ".join(["fruit"] * 50), "en", [], audience="child")[1] == "too_long"


def test_high_risk_does_not_change_support_grading(engine):
    out = engine.recommend(req(well_being={"family_support": "not_at_all"}, history={"weeks_no_family_support": 2},
                               risk_markers={"baseline_risk": "high"}))
    assert grades(out)["family_support"] == "amber" and out["status"] == "coaching"


def test_red_only_no_answers_do_not_prove_green(engine):
    g = grades(engine.recommend(req(diet={"red_or_processed_meat_most_meals": False},
                                    well_being={"kidscreen_distress_often": False, "parents_never_have_time": False,
                                                "never_with_friends": False})))
    assert not {"protein", "kidscreen_psychological", "kidscreen_autonomy_parents", "kidscreen_social_peers"} & set(g)


def test_after_school_needs_all_three_periods(engine):
    assert "after_school_weekend" not in grades(engine.recommend(req(physical_activity={"after_school_active_times": 3})))
    full = {"after_school_active_times": 3, "evening_active_times": 3, "weekend_active_times": 1}
    assert grades(engine.recommend(req(physical_activity=full)))["after_school_weekend"] == "amber"


def test_p10_only_ages_12_to_14(engine):
    assert "P10" not in pattern_ids(engine.recommend(req(profile={"age": 15, "answering_without_parent": True})))


def test_responses_do_not_mutate_kb(engine):
    out = engine.recommend(req(levels={"screen_time": "amber", "active_time": "red"}))
    out["weekly_plan"][0]["areas"].append("x")
    out["recommendations"][0]["areas"].append("y")
    assert engine.patterns["P1"]["areas"] == ["sedentary_screens", "physical_activity"]


def test_form_rejects_decimal_for_integer_fields():
    import app

    with pytest.raises(ValueError):
        app._build_payload([("answers.physical_activity.active_minutes_today", "int")], ["2.9"], [], [])
    assert app.risk("{not json")["error"] == "bad_request"


# ------------------------------------------------------------------ examples & app
@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_examples_run(engine, name):
    out = engine.recommend(EXAMPLES[name])
    assert out["weekly_plan"], name
    json.dumps(out)  # serialisable


def test_form_payload_blank_means_not_answered():
    import app

    specs = [("profile.age", "int"), ("answers.physical_activity.active_minutes_today", "int"),
             ("answers.sedentary.screen_hours_today", "float"), ("answers.sleep.sleep_hours", "float"),
             ("answers.well_being.never_with_friends", "optbool"), ("risk_markers.maternal_smoking", "bool"),
             ("constraints.allergies", "list"), ("options.use_llm", "bool")]
    payload = app._build_payload(specs, [10, "0", " 4.5 ", "", "no", False, "nuts, fish", False], ["fruit"], ["red"])
    assert payload == {
        "profile": {"age": 10},
        "answers": {"physical_activity": {"active_minutes_today": 0}, "sedentary": {"screen_hours_today": 4.5},
                    "well_being": {"never_with_friends": False}},
        "constraints": {"allergies": ["nuts", "fish"]},
        "options": {"use_llm": False},
        "levels": {"fruit": "red"},
    }


def test_app_endpoints():
    import app

    assert app.recommend({"profile": {"age": 3}})["error"] == "validation_error"
    assert app.recommend("{not json")["error"] == "bad_request"
    a = app.assess(EXAMPLES["screens_and_inactivity"])
    assert set(a) >= {"grades", "patterns", "risk"} and "weekly_plan" not in a
    assert app.risk({"mother_bmi": 31})["level"] == "medium"
    assert "properties" in app.request_schema()
    md = app.render_markdown(app.recommend(EXAMPLES["low_mood_flag"] | {"options": {"use_llm": False}}))
    assert "PAUSED" in md and "FLAG" in md
