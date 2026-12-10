"""Minimal Vertex AI smoke test for Gemini 2.5 Flash via google-genai."""

import argparse
import json
import os
import sys
from google import genai

_EXPECTED = {"pred": "yes", "score": 5}
_PROMPT = 'Reply ONLY with this exact JSON and nothing else: {"pred": "yes", "score": 5}'
_FALLBACK_LOCATIONS = ("us-central1", "global")


def _is_not_found(exc: Exception) -> bool:
    """Return True if `exc` indicates a 404 / NOT_FOUND region or model error."""
    code = getattr(exc, "code", None)
    msg = str(exc).upper()
    return code == 404 or "404" in msg or "NOT_FOUND" in msg


def _is_expected_json(raw: str) -> bool:
    """Validate that `raw` parses to the exact expected dict with int score."""
    try:
        data = json.loads((raw or "").strip())
    except json.JSONDecodeError:
        return False
    return (
        isinstance(data, dict)
        and data == _EXPECTED
        and type(data.get("score")) is int
    )


def test_vertex_gemini(
    project_id: str,
    location: str = "europe-west1",
    model: str = "gemini-2.5-flash",
) -> dict:
    """Call Gemini on Vertex AI with region fallback on 404/NOT_FOUND and validate JSON.

    Returns:
        Dict with keys `ok` (bool), `location` (str), `raw` (str), `error` (str).
    """
    candidates = list(dict.fromkeys([location, *_FALLBACK_LOCATIONS]))
    last_exc: Exception | None = None

    for loc in candidates:
        try:
            client = genai.Client(vertexai=True, project=project_id, location=loc)
            resp = client.models.generate_content(
                model=model,
                contents=_PROMPT,
                config={"response_mime_type": "application/json"},
            )
            raw = (resp.text or "").strip()
            ok = _is_expected_json(raw)
            err = "" if ok else f"Unexpected JSON payload: {raw!r}"
            return {"ok": ok, "location": loc, "raw": raw, "error": err}
        except Exception as exc:
            last_exc = exc
            if not _is_not_found(exc):
                return {"ok": False, "location": loc, "raw": "", "error": str(exc)}

    return {"ok": False, "location": candidates[-1], "raw": "", "error": str(last_exc)}


def main() -> None:
    """CLI entrypoint: exits 0 iff Gemini returns the exact expected JSON."""
    parser = argparse.ArgumentParser(description="Smoke test Vertex AI Gemini API.")
    parser.add_argument("--project_id", default=os.environ.get("GCP_PROJECT_ID", "egoblind-mva"))
    parser.add_argument("--location", default="europe-west1")
    parser.add_argument("--model", default="gemini-2.5-flash")
    args = parser.parse_args()

    res = test_vertex_gemini(args.project_id, location=args.location, model=args.model)
    status = "PASS" if res["ok"] else "FAIL"
    print(f"Location: {res['location']}")
    print(f"Raw:      {res['raw']}")
    if res["error"]:
        print(f"Error:    {res['error']}")
    print(f"Status:   {status}")
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
