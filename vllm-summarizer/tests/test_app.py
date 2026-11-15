import base64
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

import app
import food_app


def test_summarize_rejects_empty_text() -> None:
    with pytest.raises(Exception, match="Enter some text"):
        app.summarize("   ", "Medium", 0.2)


def test_summarize_handles_structured_content(monkeypatch) -> None:
    class FakeMessage:
        content = [{"type": "text", "text": "The key point is to keep the summary concise."}]

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices = [FakeChoice()]

    class FakeCompletions:
        @staticmethod
        def create(*args, **kwargs):
            return FakeResponse()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self.chat = FakeChat()

    monkeypatch.setattr(app, "OpenAI", FakeClient)

    assert (
        app.summarize("The full report explains a slow rollout and a new hiring plan.", "Medium", 0.2)
        == "The key point is to keep the summary concise."
    )


def mock_food_response(monkeypatch, content):
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr(
        food_app,
        "OpenAI",
        lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
    )
    return requests


def test_food_rejects_missing_image() -> None:
    with pytest.raises(Exception, match="Upload a dish photo"):
        food_app.analyze_food(None)


@pytest.mark.parametrize("fenced", [False, True])
def test_food_sends_image_and_parses_analysis(monkeypatch, fenced) -> None:
    analysis = {
        "dish": "Tomato salad",
        "category": "Salad",
        "diet": "Appears plant-based",
        "ingredients": [{"name": "Tomato", "group": "Vegetables", "certainty": "Likely"}],
        "notes": "Dressing ingredients are uncertain.",
    }
    content = json.dumps(analysis)
    requests = mock_food_response(monkeypatch, f"```json\n{content}\n```" if fenced else content)
    image = Image.new("RGBA", (1600, 800), "red")

    assert food_app.analyze_food(image) == (
        "Tomato salad", "Salad", "Appears plant-based",
        [["Tomato", "Vegetables", "Likely"]], "Dressing ingredients are uncertain.",
    )
    request = requests[0]
    assert request["model"] == food_app.MODEL_NAME
    response_format = request["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"]["properties"]["diet"]["enum"] == [
        "Appears plant-based", "Contains visible animal products", "Uncertain", "Unknown",
    ]
    ingredient_schema = response_format["json_schema"]["schema"]["properties"]["ingredients"]["items"]
    assert ingredient_schema["required"] == ["name", "group", "certainty"]
    assert ingredient_schema["properties"]["certainty"]["enum"] == ["Likely", "Uncertain"]
    assert request["messages"][0]["content"][0]["type"] == "text"
    image_block = request["messages"][0]["content"][1]
    assert image_block["type"] == "image_url"
    prefix, encoded = image_block["image_url"]["url"].split(",", 1)
    assert prefix == "data:image/png;base64"
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as sent_image:
        assert sent_image.size == (1280, 640)
        assert sent_image.mode == "RGB"
    assert image.size == (1600, 800)


@pytest.mark.parametrize("content", [
    "not json", "[]", "{}", None,
    '{"dish":"Salad","category":"Salad","diet":"Uncertain","notes":"Unknown","ingredients":[{}]}',
])
def test_food_rejects_invalid_response(monkeypatch, content) -> None:
    mock_food_response(monkeypatch, content)
    with pytest.raises(Exception, match="incomplete or invalid analysis"):
        food_app.analyze_food(Image.new("RGB", (16, 16)))


def test_food_reports_backend_error(monkeypatch) -> None:
    def create(**kwargs):
        raise RuntimeError("Server unavailable")

    monkeypatch.setattr(
        food_app, "OpenAI",
        lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
    )
    with pytest.raises(Exception, match="Food analysis failed"):
        food_app.analyze_food(Image.new("RGB", (16, 16)))


def test_food_handles_no_recognizable_food(monkeypatch) -> None:
    mock_food_response(monkeypatch, json.dumps({
        "dish": "Unknown", "category": "Unknown", "diet": "Unknown",
        "ingredients": [], "notes": "No recognizable food is visible.",
    }))
    assert food_app.analyze_food(Image.new("RGB", (16, 16))) == (
        "Unknown", "Unknown", "Unknown", [], "No recognizable food is visible.",
    )


@pytest.mark.parametrize("image_path", food_app.EXAMPLE_IMAGES)
def test_food_examples_are_valid_images(image_path) -> None:
    with Image.open(image_path) as image:
        assert image.format == "JPEG"
        assert min(image.size) >= 300
        image.verify()
