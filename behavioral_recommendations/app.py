"""ConnectCare - Behavioral recommendations API (Gradio Blocks).

UI for testing + named API endpoints usable with ``gradio_client``:
    /recommend       full recommendation (rule engine + optional vLLM personalisation)
    /assess          grading, risk, patterns, flags and alerts only (no messages, no LLM)
    /risk            baseline risk level from onboarding markers
    /knowledge_base  rules, patterns, risk policy and sources
    /request_schema  JSON schema of the /recommend payload
    /health          engine + vLLM status
"""
from __future__ import annotations

import copy
import json
import logging
import os
import typing
from pathlib import Path

import gradio as gr
from pydantic import BaseModel, ValidationError

from engine import BehavioralEngine
from engine.schemas import (
    Constraints, DietAnswers, History, Options, PhysicalActivityAnswers, Profile, RecommendationRequest, RiskMarkers,
    SedentaryAnswers, SleepAnswers, WellBeingAnswers,
)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
HERE = Path(__file__).resolve().parent
GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6
# UI-only events are hidden from the API docs (keyword renamed in Gradio 6).
HIDDEN = {"api_visibility": "undocumented"} if GRADIO_6 else {"show_api": False}
THEME = gr.themes.Soft()
EXAMPLES = {p.stem: json.loads(p.read_text()) for p in sorted((HERE / "examples").glob("*.json"))}
engine = BehavioralEngine()

LEVEL_ICON = {"green": "🟢", "amber": "🟠", "red": "🔴", None: "⚪", "pattern": "🧩"}
AUDIENCE_LABEL = {"parent": "👪 **Parent**", "child": "🧒 **Child**", "family": "🤝 **Together**"}


# ============================================================================ API functions
def _validation_error(exc: ValidationError) -> dict:
    return {"error": "validation_error", "details": json.loads(exc.json(include_url=False))}


def _as_dict(request) -> dict:
    return json.loads(request) if isinstance(request, str) else request


def recommend(request: dict) -> dict:
    """Generate behavioral recommendations for the child, the parents and the family."""
    try:
        return engine.recommend(_as_dict(request))
    except ValidationError as exc:
        return _validation_error(exc)
    except (ValueError, json.JSONDecodeError) as exc:
        return {"error": "bad_request", "details": str(exc)}


def assess(request: dict) -> dict:
    """Grades, area summary, patterns, flags, professional alerts and risk (no messages, no LLM)."""
    try:
        payload = _as_dict(request)
        payload = {**payload, "options": {**payload.get("options", {}), "use_llm": False}}
        out = engine.recommend(payload)
    except ValidationError as exc:
        return _validation_error(exc)
    except (ValueError, json.JSONDecodeError) as exc:
        return {"error": "bad_request", "details": str(exc)}
    keys = ("child", "risk", "status", "flags", "professional_alerts", "area_summary", "grades", "patterns")
    return {k: out[k] for k in keys}


def risk(risk_markers: dict) -> dict:
    """Baseline risk level (low/medium/high) and weekly message cadence from onboarding markers."""
    try:
        return engine.compute_risk(_as_dict(risk_markers))
    except ValidationError as exc:
        return _validation_error(exc)
    except ValueError as exc:
        return {"error": "bad_request", "details": str(exc)}


def knowledge_base() -> dict:
    """The clinical knowledge base (built from Obesity_risk_recommendations.xlsx)."""
    return copy.deepcopy(engine.kb)


def request_schema() -> dict:
    """JSON schema of the /recommend request payload."""
    return RecommendationRequest.model_json_schema()


def health() -> dict:
    """Engine and vLLM status."""
    return {"engine": "ok", "kb_items": len(engine.items), "kb_patterns": len(engine.patterns), "llm": engine.llm.health()}


# ============================================================================ rendering
def render_markdown(out: dict) -> str:
    if "error" in out:
        return f"### ❌ {out['error']}\n```json\n{json.dumps(out.get('details'), indent=2, ensure_ascii=False)}\n```"
    r = out["risk"]
    lines = [
        f"## Weekly plan · status **{out['status'].upper()}** · risk **{r['level']}** ({r['reason']}) · "
        f"{r['messages_per_week']} message(s)/week",
    ]
    llm = out["llm"]
    if llm.get("used"):
        lines.append(f"_Personalised by `{llm.get('model')}` ({len(llm.get('rejected', []))} message(s) rejected by safety checks → template)._")
    elif llm.get("requested"):
        lines.append(f"_LLM not used ({llm.get('error', 'n/a')}); clinical templates shown._")
    for note in out["notes"]:
        lines.append(f"> ℹ️ {note}")
    for f in out["flags"]:
        lines.append(f"> 🚩 **FLAG {f['item']}**: {f['criterion']} → health team contacts the family.")

    def card(i, rec):
        head = f"### {i}. {LEVEL_ICON.get(rec['level'])} {rec['title']}"
        tag = f"pattern {rec['pattern']}" if rec["kind"] == "pattern" else f"{rec['level']}"
        body = [head, f"<sub>{tag} · areas: {', '.join(rec['areas'])} · `{rec['id']}`</sub>", ""]
        for a, label in AUDIENCE_LABEL.items():
            if rec["messages"].get(a):
                body.append(f"- {label}: {rec['messages'][a]}")
        body.append(f"\n<sub>Why: {rec.get('evidence') or rec.get('criterion')}</sub>")
        if rec.get("must_avoid") or rec.get("fit_notes"):
            body.append(f"<sub>Adapted for: {', '.join((rec.get('must_avoid') or []) + (rec.get('fit_notes') or []))}</sub>")
        if rec.get("sources"):
            body.append("<sub>Sources: " + "; ".join(f"[{s['short']}]({s['link']})" if str(s.get("link", "")).startswith("http") else s["short"] for s in rec["sources"]) + "</sub>")
        return "\n".join(body)

    for i, rec in enumerate(out["weekly_plan"], 1):
        lines.append(card(i, rec))

    lines.append("\n---\n#### Area summary\n| Area | Level |\n|---|---|")
    for area, level in out["area_summary"].items():
        lines.append(f"| {engine.kb['areas'][area]} | {LEVEL_ICON[level]} {level or 'no data'} |")
    if out["patterns"]:
        lines.append("\n#### Combined patterns\n" + "\n".join(f"- **{p['id']} {p['name']}**: {p['evidence']}" for p in out["patterns"]))
    if out["professional_alerts"]:
        lines.append("\n#### Professional alerts\n" + "\n".join(f"- `{a['when']}` **{a['type']}** ({a['item']}): {a['reason']}" for a in out["professional_alerts"]))
    others = [r for r in out["recommendations"] if r["id"] not in {p["id"] for p in out["weekly_plan"]}]
    if others:
        lines.append("\n#### Other candidate recommendations (next weeks)\n" + "\n".join(
            f"- {LEVEL_ICON.get(r['level'])} {r['title']} — _{r['messages'].get('parent') or r['messages'].get('child')}_" for r in others))
    if out["reinforcements"]:
        lines.append("\n#### Positive reinforcement\n" + "\n".join(
            f"- 🟢 {r['messages'].get('child') or r['messages'].get('parent')}" for r in out["reinforcements"]))
    if out["withheld_recommendations"]:
        lines.append(f"\n_{out['withheld_recommendations']} coaching recommendation(s) withheld while coaching is paused._")
    if out["adaptations"]:
        lines.append("\n#### Constraint adaptations\n" + "\n".join(f"- `{a['id']}` {a.get('audience', '')} → {a['action']} ({', '.join(a['reason'])})" for a in out["adaptations"]))
    return "\n".join(lines)


# ============================================================================ schema-driven form
FORM_SECTIONS = [
    ("Profile", "profile", Profile),
    ("Risk markers (onboarding)", "risk_markers", RiskMarkers),
    ("Constraints", "constraints", Constraints),
    ("Diet and food intake", "answers.diet", DietAnswers),
    ("Physical activity", "answers.physical_activity", PhysicalActivityAnswers),
    ("Sedentary behaviour and screens", "answers.sedentary", SedentaryAnswers),
    ("Sleep and rest", "answers.sleep", SleepAnswers),
    ("Well-being", "answers.well_being", WellBeingAnswers),
    ("History (multi-week)", "history", History),
    ("Options", "options", Options),
]
FORM_DEFAULTS = {"profile.age": 10}


def _unwrap(annotation):
    args = typing.get_args(annotation)
    if typing.get_origin(annotation) is typing.Union:
        non_none = [a for a in args if a is not type(None)]
        return non_none[0], True
    return annotation, False


def _component(path: str, name: str, field):
    ann, optional = _unwrap(field.annotation)
    origin, label, info = typing.get_origin(ann), name.replace("_", " "), field.description
    default = FORM_DEFAULTS.get(path, None if field.is_required() or field.default_factory else field.default)
    if origin is typing.Literal:
        choices = list(typing.get_args(ann))
        return "choice", gr.Dropdown(choices, value=default, label=label, info=info, allow_custom_value=False)
    if ann is bool:
        if optional:
            return "optbool", gr.Dropdown(["yes", "no"], value=None, label=label, info=info)
        return "bool", gr.Checkbox(value=bool(default), label=label, info=info)
    if ann in (int, float):
        kind = "int" if ann is int else "float"
        if optional or default is None:
            # gr.Number cannot be blank (sends 0), and 0 is a meaningful answer here: blank = not answered.
            return kind, gr.Textbox(label=label, info=info, placeholder="blank = n/a")
        return kind, gr.Number(value=default, label=label, info=info, precision=0 if ann is int else None)
    if origin in (list, typing.List):
        inner = typing.get_args(ann)[0]
        if typing.get_origin(inner) is typing.Literal:
            return "multichoice", gr.CheckboxGroup(list(typing.get_args(inner)), label=label, info=info)
        return "list", gr.Textbox(label=label, info=(info or "") + " (comma-separated)", placeholder="e.g. nuts, fish")
    if origin in (dict, typing.Dict):
        return "json", gr.Textbox(label=label, info=(info or "") + " (JSON object)", placeholder='{"diet": 2}')
    return "text", gr.Textbox(value=default, label=label, info=info)


def _set(d: dict, path: str, value):
    *parents, leaf = path.split(".")
    for p in parents:
        d = d.setdefault(p, {})
    d[leaf] = value


def _build_payload(specs, values, level_items, level_values) -> dict:
    payload: dict = {}
    for (path, kind), v in zip(specs, values):
        if isinstance(v, str):
            v = v.strip()
        if v is None or v == "" or v == []:
            continue
        if kind == "optbool":
            v = v == "yes"
        elif kind == "bool" and not v and not path.startswith("options."):
            continue
        elif kind == "int":
            f = float(v)
            if not f.is_integer():
                raise ValueError(f"{path} must be a whole number (got {v!r})")
            v = int(f)
        elif kind == "float":
            v = float(v)
        elif kind == "list":
            v = [s.strip() for s in v.split(",") if s.strip()]
            if not v:
                continue
        elif kind == "json":
            v = json.loads(v)
        _set(payload, path, v)
    levels = {item: lvl for item, lvl in zip(level_items, level_values) if lvl}
    if levels:
        payload["levels"] = levels
    return payload


# ============================================================================ UI
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="ConnectCare · Behavioral recommendations", **({} if GRADIO_6 else {"theme": THEME})) as demo:
        gr.Markdown("# 🧒👪 ConnectCare · Behavioral recommendations API\n"
                    "Rule engine from the clinical workbook (`Obesity_risk_recommendations.xlsx`) + optional vLLM personalisation. "
                    "Use the form, the pre-graded levels or raw JSON. API docs: *Use via API* link at the bottom.")
        with gr.Row():
            status_md = gr.Markdown()
            refresh = gr.Button("🔄 Check vLLM", size="sm", scale=0)

        specs, comps = [], []
        level_items, level_comps = [], []
        with gr.Tabs():
            with gr.Tab("📝 Questionnaire form"):
                with gr.Row():
                    with gr.Column(scale=2):
                        for title, prefix, model in FORM_SECTIONS:
                            with gr.Accordion(title, open=title in ("Profile", "Options")):
                                with gr.Row(equal_height=False):
                                    for name, field in model.model_fields.items():
                                        path = f"{prefix}.{name}"
                                        kind, comp = _component(path, name, field)
                                        specs.append((path, kind))
                                        comps.append(comp)
                        with gr.Accordion("Pre-graded levels (override answers)", open=False):
                            gr.Markdown("Leave empty to grade from the answers above.")
                            for area_key, area_label in engine.kb["areas"].items():
                                gr.Markdown(f"**{area_label}**")
                                with gr.Row():
                                    for key, item in engine.items.items():
                                        if item["area"] == area_key and item["graded"]:
                                            level_items.append(key)
                                            level_comps.append(gr.Dropdown(["green", "amber", "red"], value=None, label=key, info=item["item"]))
                        form_btn = gr.Button("Generate recommendations", variant="primary")
                    with gr.Column(scale=3):
                        form_md = gr.Markdown()
                        with gr.Accordion("Request JSON built from the form", open=False):
                            form_req = gr.Code(language="json")
                        with gr.Accordion("Response JSON", open=False):
                            form_json = gr.JSON()

            with gr.Tab("🧾 JSON request"):
                with gr.Row():
                    with gr.Column():
                        example_dd = gr.Dropdown(list(EXAMPLES), value=next(iter(EXAMPLES), None), label="Load example")
                        req_code = gr.Code(value=json.dumps(next(iter(EXAMPLES.values()), {}), indent=2), language="json", label="Request", lines=28)
                        json_btn = gr.Button("Run /recommend", variant="primary")
                    with gr.Column():
                        json_md = gr.Markdown()
                        json_out = gr.JSON(label="Response")

            with gr.Tab("📚 Knowledge base"):
                rows = []
                for key, it in engine.items.items():
                    for lvl, e in it["levels"].items():
                        m = e["messages"]
                        rows.append([it["area_label"], key, lvl, e["criterion"], m["parent"], m["child"], m["family"], "🚩" if e["flag"] else ""])
                gr.Dataframe(rows, headers=["Area", "Item", "Level", "Criterion", "Parent", "Child", "Family", "Flag"], wrap=True, interactive=False)
                gr.Dataframe([[p["id"], p["name"], p["when"], p["messages"]["parent"], p["messages"]["child"], p["messages"]["family"]] for p in engine.kb["patterns"]],
                             headers=["ID", "Pattern", "When", "Parent", "Child", "Family"], wrap=True, interactive=False)

        # ---- events (UI-only, hidden from the API)
        def run_form(*values):
            n = len(specs)
            try:
                payload = _build_payload(specs, values[:n], level_items, values[n:])
            except ValueError as exc:  # bad number or JSON in a text field
                out = {"error": "bad_request", "details": f"invalid value in a field: {exc}"}
                return render_markdown(out), "{}", out
            out = recommend(payload)
            return render_markdown(out), json.dumps(payload, indent=2, ensure_ascii=False), out

        def run_json(text):
            out = recommend(text)
            return render_markdown(out), out

        def llm_status():
            h = engine.llm.health()
            if h.get("reachable"):
                ok = "✅" if h.get("model_served") else "⚠️ model not served"
                return f"**vLLM** {ok} `{h['model']}` at `{h['base_url']}`"
            return f"**vLLM** ❌ unreachable at `{h['base_url']}` → clinical templates (English) are returned."

        form_btn.click(run_form, comps + level_comps, [form_md, form_req, form_json], **HIDDEN)
        json_btn.click(run_json, req_code, [json_md, json_out], **HIDDEN)
        example_dd.change(lambda k: json.dumps(EXAMPLES[k], indent=2, ensure_ascii=False), example_dd, req_code, **HIDDEN)
        refresh.click(llm_status, None, status_md, **HIDDEN)
        demo.load(llm_status, None, status_md, **HIDDEN)

        # ---- public API endpoints
        gr.api(recommend, api_name="recommend")
        gr.api(assess, api_name="assess")
        gr.api(risk, api_name="risk")
        gr.api(knowledge_base, api_name="knowledge_base")
        gr.api(request_schema, api_name="request_schema")
        gr.api(health, api_name="health")
    return demo


demo = build_ui()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=int(os.getenv("GRADIO_CONCURRENCY", "8"))).launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        auth=(os.environ["GRADIO_USER"], os.environ["GRADIO_PASSWORD"]) if os.getenv("GRADIO_USER") else None,
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
        **({"theme": THEME} if GRADIO_6 else {}),
    )
