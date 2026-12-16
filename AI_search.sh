#!/usr/bin/env bash

SEARCH_API_ADDRESS="${SEARCH_API_ADDRESS:-http://127.0.0.1:7860}"
API_TOKEN="${API_TOKEN:-connect-care}"
QUERY="${QUERY:-apple dessert for 2 people, no honey}"
TOP_K="${TOP_K:-3}"
LANGUAGE="${LANGUAGE:-en}"
OUTPUT_LANGUAGE="${OUTPUT_LANGUAGE:-en}"
LLM_API_ADDRESS="${LLM_API_ADDRESS:-http://127.0.0.1:3960}"
MODEL="${MODEL:-cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit}"
# Trajectory lookup removed for speed: default to 0 unless provided via env.
LATEST_CALORIES="${LATEST_CALORIES:-0}"

LATEST_CALORIES=$(jq -en --arg value "$LATEST_CALORIES" '$value | tonumber | select(. >= 0)') || {
  echo "LATEST_CALORIES must be a non-negative number." >&2
  exit 1
}

# Step 2: Search for a recipe
EVENT_ID=$(
  curl --silent --show-error --fail --connect-timeout 3 --max-time 30 -X POST "$SEARCH_API_ADDRESS/gradio_api/call/v2/search" \
    -H "Content-Type: application/json" \
    -H "X-Api-Token: $API_TOKEN" \
    -d "$(jq -n \
      --arg query "$QUERY" \
      --arg language "$LANGUAGE" \
      --argjson top_k "$TOP_K" \
      '{query: $query, top_k: $top_k, language: $language}')" \
  | jq -r '.event_id // .[0]'
)

if [ -z "$EVENT_ID" ] || [ "$EVENT_ID" = "null" ]; then
  echo "Search request did not return an event ID." >&2
  exit 1
fi

RECIPES=$(
  curl --silent --show-error --fail --connect-timeout 3 --max-time 30 -N "$SEARCH_API_ADDRESS/gradio_api/call/v2/search/$EVENT_ID" \
  | grep '^data:' \
  | sed 's/^data: //' \
  | jq -c '.[0] | if (type == "array") and (length > 0) and (.[0] | type == "array") then .[0] else . end'
)

if [ -z "$RECIPES" ] || [ "$RECIPES" = "null" ] || [ "$(echo "$RECIPES" | jq 'length')" = "0" ]; then
  echo "Search did not return any recipes." >&2
  exit 1
fi

# Step 3: Ask vLLM to personalize each recipe and return JSON with the same schema.
# Language-specific output rules (kept short; only added when relevant).
LANGUAGE_RULES=""
if [ "$OUTPUT_LANGUAGE" = "ca" ]; then
  LANGUAGE_RULES=" Write all Catalan text in normative Catalan (IEC) with correct diacritics; avoid Spanish calques (castellanismes), e.g. use 'mantega' not 'mantequilla', 'farina' not 'harina', 'safata' not 'bandeja'; use Catalan culinary measures such as 'cullerada', 'culleradeta' and 'un polsim'."
fi
# Single batched request: one-recipe-per-request fan-out proved unstable (the
# model degenerates under the grammar on short single-recipe prompts), while the
# batched prompt is reliable. Speed comes from ngram speculative decoding.
run_llm() { # $1: recipes JSON array, $2: temperature; prints the parsed array
  curl --silent --show-error --fail --connect-timeout 3 --max-time 165 "$LLM_API_ADDRESS/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "$(build_llm_payload "$1" "$2")" \
  | jq -ce '.choices[0].message.content | fromjson | select(type == "array")' 2>/dev/null
}

build_llm_payload() {
  jq -n \
    --arg recipes "$1" \
    --arg temperature "$2" \
    --arg query "$QUERY" \
    --arg latest_calories "$LATEST_CALORIES" \
    --arg output_language "$OUTPUT_LANGUAGE" \
    --arg language_rules "$LANGUAGE_RULES" \
    --arg model "$MODEL" \
    '{
      model: $model,
      temperature: ($temperature | tonumber),
      max_tokens: 2000,
      response_format: {
        type: "json_schema",
        json_schema: {
          name: "updated_recipes",
          schema: {
            type: "array",
            minItems: ($recipes | fromjson | length),
            maxItems: ($recipes | fromjson | length),
            items: {
              type: "object",
              properties: {
                title: {type: "string"},
                servings: {type: ["string", "null"]},
                ingredient_sections: {
                  type: "array",
                  items: {
                    type: "object",
                    properties: {
                      section_name: {type: "string"},
                      ingredients: {
                        type: "array",
                        items: {
                          type: "object",
                          properties: {
                            name: {type: "string"},
                            quantity: {type: ["string", "null"]}
                          },
                          required: ["name", "quantity"]
                        }
                      }
                    },
                    required: ["section_name", "ingredients"]
                  }
                },
                preparation: {type: ["string", "null"]},
                preparation_time: {type: ["string", "null"]},
                notes: {type: ["string", "null"]},
                source_language: {type: "string"},
                target_language: {type: "string"},
                id: {type: "string"}
              },
              required: ["title", "servings", "ingredient_sections", "preparation", "preparation_time", "notes", "source_language", "target_language", "id"]
            }
          }
        }
      },
      messages: [
        {
          role: "system",
          content: ("You personalize recipes using the user request and the latest calorie intake. The input is a JSON array of recipes. Return only a valid JSON array with the same length and order, one personalized recipe object per input recipe, each keeping the same fields: title, servings, ingredient_sections, preparation, preparation_time, notes, source_language, target_language, and id. Preserve the original source_language of each recipe and set target_language to \"" + $output_language + "\" for the updated recipe output only. Respect explicit user requests first. Use the calorie value only as a general personalization signal; do not diagnose medical conditions or invent facts. Put explanations of substitutions in notes. Do not use Markdown or code fences." + $language_rules)
        },
        {
          role: "user",
          content: ("User request:\n" + $query + "\n\nLatest calorie intake: " + $latest_calories + " kcal\n\nUpdated recipe target language: " + $output_language + "\n\nRecipes JSON array:\n" + $recipes)
        }
      ]
    }'
}

validate_updated() { # stdin: candidate array
  jq -e --argjson recipes "$RECIPES" \
    '(type == "array") and (length == ($recipes | length)) and
     ([.[].id] == [$recipes[].id]) and
     ([.. | strings | test("[`{}]")] | any | not)' >/dev/null 2>&1
}

UPDATED_RECIPE=$(run_llm "$RECIPES" 0.1) || UPDATED_RECIPE=""
if [ -z "$UPDATED_RECIPE" ] || ! validate_updated <<< "$UPDATED_RECIPE"; then
  # Retry once at a higher temperature to escape deterministic degeneration.
  UPDATED_RECIPE=$(run_llm "$RECIPES" 0.7) || UPDATED_RECIPE=""
  if [ -z "$UPDATED_RECIPE" ] || ! validate_updated <<< "$UPDATED_RECIPE"; then
    echo "vLLM did not return a valid response." >&2
    exit 1
  fi
fi

if ! jq -en --argjson recipes "$RECIPES" --argjson updated "$UPDATED_RECIPE" '
  ($updated | type == "array") and
  ($updated | length == ($recipes | length)) and
  ([$updated[] | .id] == [$recipes[] | .id])
' >/dev/null; then
  echo "vLLM returned recipes with an unexpected count or order." >&2
  echo "$UPDATED_RECIPE" >&2
  exit 1
fi

jq -n \
  --argjson recipes "$RECIPES" \
  --argjson latest_calories "$LATEST_CALORIES" \
  --argjson updated_recipes "$UPDATED_RECIPE" \
  '{recipes: $recipes, latest_calories_in: $latest_calories, updated_recipes: $updated_recipes}'