# ConnectCare · Behavioral Recommendations API

Behavioral recommendations for **children at risk of obesity, their parents and the family together**, generated from the clinical workbook [`Obesity_risk_recommendations.xlsx`](knowledge_base/Obesity_risk_recommendations.xlsx).

* **Rule engine (deterministic, auditable)** — grades answers green / amber / red, selects the clinical messages for *parent*, *child* and *family*, detects the combined patterns P1–P10, applies well-being flags (coaching pause), baseline risk cadence and family constraints.
* **vLLM personalisation (optional)** — `meta-llama/Llama-3.1-8B-Instruct` only *rephrases / translates / adapts* the messages the engine selected (English, Catalan, Spanish, Danish). Every LLM output is safety-checked; anything that fails falls back to the clinical template.
* **Gradio** — test UI + named API endpoints (`gradio_client`).

```
 answers (raw)  ─┐
 levels (graded) ┼─► grading ─► flags / alerts ─► patterns ─► constraints ─► ranking + weekly plan ─► vLLM rewrite ─► safety check ─► response
 risk markers  ──┘                                                                                          (optional)        (fallback = template)
```

## Layout

| Path | Purpose |
|---|---|
| `knowledge_base/Obesity_risk_recommendations.xlsx` | Clinical workbook (source of truth, edited by the clinical team). |
| `knowledge_base/build_kb.py` | Converts the Excel workbook into `behavioral_kb.json` (re-run after every clinical edit). |
| `knowledge_base/behavioral_kb.json` | Rules, messages, patterns, risk policy, sources (generated). |
| `engine/schemas.py` | Request schema (pydantic). |
| `engine/grading.py` | Raw answers → levels. All numeric cut-offs in `THRESHOLDS` / `WEEK_THRESHOLDS`. |
| `engine/constraints.py` | Allergies, intolerances, dietary choices, dislikes, practical barriers. |
| `engine/engine.py` | Risk level, flags, professional alerts, patterns, ranking, weekly plan. |
| `engine/llm.py` | vLLM client, prompt, multilingual safety validation. |
| `app.py` | Gradio Blocks UI + API endpoints. |
| `examples/*.json` | Example requests (also used by tests and the UI). |
| `scripts/` | `serve_vllm.sh`, `run_app.sh`, `example_client.py`. |

## Quick start

Inside the `connect-care` repo, `uv sync` at the root already provides every dependency (Gradio, openai, pydantic, openpyxl, vLLM):
`uv run python behavioral_recommendations/app.py`. Standalone:

```bash
cd behavioral_recommendations
python -m venv .venv && source .venv/bin/activate      # Python >= 3.10 (tested on 3.12 / Gradio 5 and 3.13 / Gradio 6)
pip install -r requirements.txt

# 1) GPU host: start vLLM (OpenAI-compatible server)
pip install "vllm>=0.6.3"; export HF_TOKEN=...          # Llama 3.1 is a gated model
./scripts/serve_vllm.sh                                 # http://<gpu-host>:8000/v1

# 2) Start the Gradio UI + API
VLLM_BASE_URL=http://<gpu-host>:8000/v1 ./scripts/run_app.sh   # http://localhost:7860

# 3) Call it
python scripts/example_client.py --url http://localhost:7860 --example screens_and_inactivity
```

The app works without vLLM: the clinical templates (English) are returned and `llm.error` explains why.

### Persistent tmux session and public tunnel

For the GPU setup used with Gemma, install vLLM 0.20 in a separate environment,
and install Node.js/npm and tmux. The GPU must have enough memory for the model;
the first model download may take time. From `behavioral_recommendations`, create
the app environment as above, then start `tmux new -s behavioral`. Run the
following in the first window, replacing the executable path with the vLLM
environment's absolute path:

```bash
/path/to/vllm-env/bin/vllm serve cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit \
  --host 127.0.0.1 --port 3960 --max-model-len 32768 \
  --kv-cache-dtype fp8 --language-model-only --max-num-seqs 4 \
  --gpu-memory-utilization 0.95
```

Create another window with `Ctrl-b c` and start the app (use an absolute path
for the checkout if the window did not start in `behavioral_recommendations`):

```bash
source .venv/bin/activate
VLLM_BASE_URL=http://127.0.0.1:3960/v1 \
VLLM_MODEL=cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit \
GRADIO_SERVER_NAME=127.0.0.1 GRADIO_SERVER_PORT=7863 ./scripts/run_app.sh
```

For public access, create a third window in the same directory and run:

```bash
TUNNEL_SUBDOMAIN=your-preferred-name ./scripts/run_public_tunnel.sh
```

The script prints the public URL and retries 45 seconds after the tunnel exits.
`TUNNEL_SUBDOMAIN` is optional and is only a request: localtunnel may assign a
different URL, including after a retry. Check the tunnel window for the current
URL. First-time visitors may see a localtunnel password page.

**Public access exposes the app and its API.** The localtunnel reminder is not
authentication. Configure `GRADIO_USER` and `GRADIO_PASSWORD` before starting
the app, and do not enter sensitive information into an unprotected instance.
Do not commit passwords or tokens.

Detach with `Ctrl-b d` and reconnect with `tmux attach -t behavioral`. tmux
normally survives a client disconnect, subject to the host's session policy; it
does not restart services after a reboot. To stop everything, run
`tmux kill-session -t behavioral`.

### Local development on a Mac (Apple Silicon, no vLLM)

vLLM needs an NVIDIA GPU. On a Mac, serve the same model (4-bit MLX build) with an OpenAI-compatible server:

```bash
pip install mlx-lm
./scripts/serve_mlx.sh        # first run downloads ~4.5 GB to ~/.cache/huggingface
VLLM_BASE_URL=http://127.0.0.1:8000/v1 VLLM_MODEL=mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
LLM_STRUCTURED_OUTPUT=none LLM_TIMEOUT=180 ./scripts/run_app.sh
```

`mlx_lm.server` ignores `response_format`, hence `LLM_STRUCTURED_OUTPUT=none` (the JSON is parsed from the text). Expect ~15–25 s per request on an M-series laptop.

### Configuration (env vars)

| Variable | Default | |
|---|---|---|
| `VLLM_BASE_URL` | `http://localhost:8000/v1` | vLLM OpenAI-compatible endpoint |
| `VLLM_MODEL` | `meta-llama/Llama-3.1-8B-Instruct` | served model name |
| `VLLM_API_KEY` | `EMPTY` | must match `vllm serve --api-key` if set |
| `LLM_TEMPERATURE` | `0.3` | |
| `LLM_TIMEOUT` | `60` | seconds |
| `LLM_STRUCTURED_OUTPUT` | `json_schema` | `json_schema` (vLLM ≥ 0.6 `response_format`), `guided_json` (older vLLM) or `none` |
| `KB_PATH` | `knowledge_base/behavioral_kb.json` | |
| `GRADIO_SERVER_NAME` / `GRADIO_SERVER_PORT` | `0.0.0.0` / `7860` | |
| `GRADIO_USER` / `GRADIO_PASSWORD` | – | enables basic auth |
| `GRADIO_SHARE` | `false` | |

## API (Gradio named endpoints)

| Endpoint | Input | Output |
|---|---|---|
| `/recommend` | request (below) | full response |
| `/assess` | request | grades, area summary, patterns, flags, alerts, risk (no messages, no LLM) |
| `/risk` | `risk_markers` object | baseline risk + cadence |
| `/knowledge_base` | – | KB JSON |
| `/request_schema` | – | JSON schema of the request |
| `/health` | – | engine + vLLM status |

```python
from gradio_client import Client
client = Client("http://localhost:7860")
out = client.predict({"profile": {"age": 10, "language": "ca"},
                      "answers": {"sedentary": {"screen_hours_today": 4.5},
                                  "physical_activity": {"active_minutes_today": 20}}},
                     api_name="/recommend")
```

Plain HTTP also works (`POST /gradio_api/call/recommend` with `{"data": [<request>]}` then `GET /gradio_api/call/recommend/<event_id>`); see *Use via API* at the bottom of the UI.

### Request

```jsonc
{
  "profile": {"child_id": "pseudo-id", "age": 10, "sex": "female", "language": "en|ca|es|da", "answering_without_parent": false},
  "risk_markers": {"rapid_infant_weight_gain": false, "mother_bmi": 31.0, "maternal_smoking": true, "...": "...", "baseline_risk": null},
  "constraints": {"allergies": ["nuts"], "intolerances": ["lactose"], "dietary_choices": ["vegetarian"],
                  "disliked_foods": ["broccoli"], "barriers": ["time","equipment","access","budget","cultural_practices","eats_at_school"],
                  "cultural_notes": "free text for the LLM"},
  "answers": {                       // raw data -> graded by the engine (any subset)
    "diet": {...}, "physical_activity": {...}, "sedentary": {...}, "sleep": {...}, "well_being": {...}
  },
  "levels": {"screen_time": "red"},  // pre-graded levels by item key; override answers
  "history": {"weeks_poor_sleep_quality": 0, "weeks_not_rested_despite_enough_sleep": 0, "weeks_no_family_support": 0,
              "weeks_no_peer_support": 0, "consecutive_red_weeks_by_area": {"diet": 2}, "recently_sent": ["pattern:P1"]},
  "options": {"use_llm": true, "llm_scope": "plan|all", "include_reinforcements": true, "max_messages": null}
}
```

Full field list: `/request_schema` or [`engine/schemas.py`](engine/schemas.py). Item keys for `levels`:
`eating_healthy, meal_preparation, main_meal_preparer, vegetables, fruit, protein, plate_balance, fats_oils, eating_company, child_involvement, active_time, effort, paq_score, school_activity, after_school_weekend, activity_by_day, screen_time, free_time_paq8, sleep_hours, sleep_quality, restedness, who5_child, who5_parent, kidscreen_psychological, kidscreen_autonomy_parents, kidscreen_social_peers, kidscreen_school, family_support, peer_support`.

**Connecting the other ConnectCare APIs:** the dish/ingredient detection API can feed `answers.diet` (vegetable/fruit/meat fractions, plate balance, butter/cream/mayo, home-made vs pre-cooked, school meals); the trajectory API can feed `history` (consecutive red weeks, persistence counters) and activity/sleep aggregates.

### Response (main fields)

| Field | Meaning |
|---|---|
| `status` | `coaching` or `paused` (any well-being FLAG) |
| `weekly_plan` | the 1–2 recommendations to send this week (cadence from risk level), each with `messages.parent/child/family`, `template_messages`, `sources`, `evidence` |
| `recommendations` | all ranked candidates (patterns > red > amber; recently sent rotated down) |
| `reinforcements` | positive messages for green items |
| `flags` | well-being flags → health team contacts the family |
| `professional_alerts` | `notify_now` / `next_visit` items for the clinician |
| `area_summary`, `grades`, `patterns` | explanation of the decision |
| `adaptations` | messages adapted or removed because of constraints |
| `risk` | baseline risk, markers, `messages_per_week` |
| `llm` | whether vLLM was used, rejected outputs and reasons |

## Clinical logic implemented

* **Risk level** (onboarding): *high* = rapid infant weight gain, both parents BMI ≥ 30, or ≥ 4 markers; *medium* = 2–3 markers or one parent BMI ≥ 30; else *low*. Low → 1 message/week; medium/high → 2. High risk also lowers the multi-week **professional-alert** thresholds and triggers an early review when ≥ 2 areas stay red (it never changes how items are graded). Risk factors are **never** the topic of a message.
* **Flags** (WHO-5 ≤ 28 child/parent, KIDSCREEN distress, very low school + low psychological well-being, no family support 3+ weeks or with low WHO-5) → coaching paused (P8), other recommendations withheld. If only the parent is flagged, the child gets no message.
* **Parent WHO-5 29–50** → goals kept very small (1 message).
* **Professional alerts**: poor sleep quality ≥ 4 weeks, not rested despite enough sleep ≥ 3 weeks (3 and 2 for high risk), WHO-5 item 4 vs weekly restedness disagreement, PAQ below cut-off, KIDSCREEN/peer items "discussed at next visit".
* **Patterns P1–P10** as in the "Combined patterns" sheet; P10 (adolescent aged 12–14 answering alone) leads the plan so the adolescent chooses the goal.
* A "no" to a red-only question (e.g. `never_with_friends: false`) rules out red but does not prove green: the item stays ungraded unless a score is provided.
* **Constraints** never create advice: hard conflicts (allergy, intolerance, dietary choice, dislikes) → adapted by the LLM or the message is removed; practical barriers → adapted or kept with a lower rank.
* **Weight-neutral and fail-closed LLM**: portion eaten is never graded. An LLM rewrite is rejected (→ clinical template) if it introduces weight, body, shape, BMI, calories, dieting, eat less/more or food-as-reward wording (checked in en/ca/es/da), drops the negation of a sensitive template ("never use food as reward"), changes any number, exceeds the audience word limit, or still mentions a restricted food in any of the 4 languages. Restrictions that cannot be verified after translation (e.g. an arbitrary disliked food) are rejected too.

### Assumptions to validate with the clinical team

The Excel describes some criteria in words; the numeric cut-offs chosen are in `engine/grading.py → THRESHOLDS`:

| Criterion | Implemented as |
|---|---|
| Vegetables "in most meals" / "fewer than 1 in 4" | ≥ 60 % green, < 25 % red, hidden-only → amber |
| Fruit "most days" / "rarely or never" | ≥ 60 % green, < 20 % red |
| Butter/cream/mayo "some" / "most meals" | ≥ 10 % amber, ≥ 50 % red |
| Eating alone "about half" / "most" | ≥ 35 % amber, ≥ 65 % red |
| Pre-cooked "often" (P4) | red level of meal preparation or main-meal preparer |
| Screens "high" (P2, P5) | screen time amber or red (> 2 h) |
| "Low" WHO-5 items 3/4 (P3) | ≤ 2 on the 0–5 scale |
| KIDSCREEN school "very low" | T < 30 |
| After-school/evening/weekend | graded only when all three counts are given; level from the minimum |
| PAQ version | PAQ-A at age ≥ 14 unless `paq_version` is given |
| No family / peer support for 1–2 weeks | amber (red from week 3, or with low WHO-5 for family) |

## Updating the knowledge base

Edit the Excel, then:

```bash
python knowledge_base/build_kb.py      # reads knowledge_base/Obesity_risk_recommendations.xlsx
pytest
```

New items must be added to `ITEM_KEYS` in `build_kb.py` (the build fails loudly otherwise) and graded in `engine/grading.py`.

## Tests

```bash
pytest            # 80 tests: grading cut-offs, risk, patterns, flags, constraints, LLM safety (fake client), app endpoints
```

## Known limitations

* Constraint detection on templates is English keyword-based; translated outputs are re-checked with the es/ca/da food equivalents in `engine/constraints.py → FOOD_TRANSLATIONS` (extend it when new foods/allergens appear). Non-English rewrites of messages with unlisted restricted foods are rejected, so those messages are removed rather than risked.
* Negation and meaning checks are heuristic; they block the obvious failure modes but clinical review of LLM samples is still recommended.
* When vLLM is unavailable, messages are returned in English with a note.
* Llama-3.1-8B quality in Catalan/Danish should be reviewed by native speakers before production; the safety checks block forbidden concepts but not awkward phrasing.
