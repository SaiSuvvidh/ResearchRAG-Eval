"""List Gemini models available to a key and optionally test content generation."""

import json
import os
import sys
import urllib.error
import urllib.request

from dotenv import load_dotenv

BASE = "https://generativelanguage.googleapis.com/v1beta"
KEY_ENV = "GEMINI_API_KEY"
MODEL_ENV = "GEMINI_MODEL"


def call(path: str, key: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(
        f"{BASE}/{path}",
        data=data,
        headers={
            "x-goog-api-key": key,
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")[:300]
        raise SystemExit(f"HTTP {error.code}: {details}") from error
    except urllib.error.URLError as error:
        raise SystemExit(f"Gemini API request failed: {error.reason}") from error


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv()

    key = os.getenv(KEY_ENV, "").strip()
    model = os.getenv(MODEL_ENV, "").strip()
    if not key:
        raise SystemExit(f"{KEY_ENV} is empty: add a valid key to .env")

    response = call("models?pageSize=200", key)
    models = response.get("models", [])
    names = sorted(
        item["name"].removeprefix("models/")
        for item in models
        if "generateContent" in item.get("supportedGenerationMethods", [])
        and "gemini" in item.get("name", "").lower()
    )
    if names:
        print("Models your key can call:\n  " + "\n  ".join(names))
    else:
        print("No Gemini models supporting generateContent were returned.")

    if not model:
        raise SystemExit(
            f"\nSet {MODEL_ENV} in .env to one of the model names above, "
            "then re-run."
        )

    model = model.removeprefix("models/")
    result = call(
        f"models/{model}:generateContent",
        key,
        {"contents": [{"parts": [{"text": "Reply with exactly: OK"}]}]},
    )
    try:
        text = result["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError, TypeError) as error:
        raise SystemExit(
            f"The Gemini API returned no text candidate: "
            f"{json.dumps(result, ensure_ascii=False)[:500]}"
        ) from error
    print(f"\n{model} replied: {text}")


if __name__ == "__main__":
    main()
