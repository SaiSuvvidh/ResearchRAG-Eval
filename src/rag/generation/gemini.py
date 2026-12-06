"""Small Gemini REST client with structured-output support and transient retries."""

import json
import os
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()
BASE = "https://generativelanguage.googleapis.com/v1beta"


def generate(
    prompt: str,
    schema: dict | None = None,
    temperature: float = 0.2,
    retries: int = 6,
):
    """Return parsed JSON with a schema, or plain text without one."""
    if retries < 1:
        raise ValueError("retries must be at least 1")
    key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL")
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
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": config,
        }
    ).encode("utf-8")

    for attempt in range(retries):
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
            if error.code in (429, 500, 503) and attempt < retries - 1:
                time.sleep(min(15 * 2**attempt, 120))
                continue
            details = error.read().decode("utf-8", errors="replace")[:300]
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
