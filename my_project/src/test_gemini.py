"""Minimal Vertex AI smoke test for Gemini 2.5 Flash via google-genai."""

import argparse
import os
import sys
from google import genai


def test_vertex_gemini(project_id: str, location: str = "europe-west1", model: str = "gemini-2.5-flash") -> str:
    """Send a minimal JSON-only prompt to Gemini on Vertex AI.

    Args:
        project_id: GCP project ID billed for Vertex AI calls.
        location: Vertex AI region (default: "europe-west1").
        model: Gemini model identifier (default: "gemini-2.5-flash").

    Returns:
        Raw text response returned by the model.
    """
    client = genai.Client(vertexai=True, project=project_id, location=location)
    prompt = 'Reply ONLY with this exact JSON and nothing else: {"pred": "yes", "score": 5}'
    return client.models.generate_content(model=model, contents=prompt).text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke test Vertex AI Gemini API.")
    parser.add_argument("--project_id", default=os.environ.get("GCP_PROJECT_ID"))
    args = parser.parse_args()

    if not args.project_id:
        sys.exit("Error: pass --project_id or set GCP_PROJECT_ID.")

    print(test_vertex_gemini(args.project_id))
