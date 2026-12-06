"""Small Gemini and Groq REST clients with transient retries."""

import json
import os
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()
BASE = "https://generativelanguage.googleapis.com/v1beta"
GROQ_BASE = "https://api.groq.com/openai/v1"


def generate(
    prompt: str,
    schema: dict | None = None,
    temperature: float = 0.2,
    retries: int = 6,
    model: str | None = None,
    provider: str = "gemini",
):
    """Generate plain text or schema-guided JSON with Gemini or Groq."""
    if retries < 1:
        raise ValueError("retries must be at least 1")
    if provider == "groq":
        return _generate_groq(prompt, schema, temperature, retries, model)
    if provider != "gemini":
        raise ValueError(f"Unsupported generation provider: {provider}")

    key = os.getenv("GEMINI_API_KEY")
    model = model or os.getenv("GEMINI_MODEL")
    if not key or not model:
        raise RuntimeError("Set GEMINI_API_KEY and GEMINI_MODEL in .env")

    config = {
        "temperature": temperature,
        "thinkingConfig": {"thinkingBudget": 0},
    }
    if schema:
        config.update(
            {"responseMimeType": "application/json", "responseSchema": schema}
        )
    thinking_config_enabled = True

    for attempt in range(retries):
        request_config = config.copy()
        if not thinking_config_enabled:
            request_config.pop("thinkingConfig", None)
        body = json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": request_config,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{BASE}/models/{model}:generateContent",
            data=body,
            headers={
                "x-goog-api-key": key,
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                result = json.load(response)
            text = result["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text) if schema else text
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")[:300]
            if (
                thinking_config_enabled
                and error.code in (400, 422)
                and "thinking" in details.lower()
            ):
                thinking_config_enabled = False
                continue
            if error.code in (429, 500, 503) and attempt < retries - 1:
                time.sleep(min(15 * 2**attempt, 120))
                continue
            raise RuntimeError(f"Gemini HTTP {error.code}: {details}") from error
        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            IndexError,
            TypeError,
            json.JSONDecodeError,
        ):
            if attempt == retries - 1:
                raise
            time.sleep(3)

    raise RuntimeError("Gemini request retries exhausted")


def _generate_groq(
    prompt: str,
    schema: dict | None,
    temperature: float,
    retries: int,
    model: str | None,
):
    key = os.getenv("GROQ_API_KEY")
    model = model or os.getenv("GROQ_MODEL")
    if not key or not model:
        raise RuntimeError("Set GROQ_API_KEY and GROQ_MODEL in .env")

    messages = [{"role": "user", "content": prompt}]
    request_body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if schema:
        request_body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_response",
                "strict": True,
                "schema": _openai_schema(schema),
            },
        }

    for attempt in range(retries):
        request = urllib.request.Request(
            f"{GROQ_BASE}/chat/completions",
            data=json.dumps(request_body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "groq-python/0.11.0",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                result = json.load(response)
            text = result["choices"][0]["message"]["content"]
            return json.loads(text) if schema else text
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")[:500]
            if error.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                retry_after = error.headers.get("Retry-After")
                try:
                    delay = (
                        min(float(retry_after), 120)
                        if retry_after
                        else min(5 * 2**attempt, 60)
                    )
                except ValueError:
                    delay = min(5 * 2**attempt, 60)
                time.sleep(delay)
                continue
            raise RuntimeError(f"Groq HTTP {error.code}: {details}") from error
        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            IndexError,
            TypeError,
            json.JSONDecodeError,
        ):
            if attempt == retries - 1:
                raise
            time.sleep(min(2**attempt, 30))

    raise RuntimeError("Groq request retries exhausted")


def _openai_schema(schema: dict) -> dict:
    type_names = {
        "OBJECT": "object",
        "ARRAY": "array",
        "STRING": "string",
        "INTEGER": "integer",
        "NUMBER": "number",
        "BOOLEAN": "boolean",
    }

    def convert(value):
        if isinstance(value, dict):
            converted = {
                key: convert(item)
                for key, item in value.items()
                if key != "type"
            }
            if "type" in value:
                converted["type"] = type_names.get(value["type"], value["type"])
            if converted.get("type") == "object":
                converted.setdefault("additionalProperties", False)
                properties = converted.get("properties", {})
                converted["required"] = list(properties)
            return converted
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    return convert(schema)
