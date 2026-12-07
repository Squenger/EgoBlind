"""Minimal smoke test for the google-genai SDK in Vertex AI mode."""

from __future__ import annotations

import argparse
import os
import sys

from google import genai


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test Vertex AI Gemini API connectivity using google-genai."
    )
    parser.add_argument(
        "--project_id",
        type=str,
        default=os.environ.get("GCP_PROJECT_ID"),
        help="GCP project ID (defaults to GCP_PROJECT_ID environment variable).",
    )
    parser.add_argument(
        "--location",
        type=str,
        default="europe-west1",
        help="Vertex AI region (default: europe-west1).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash",
        help="Gemini model name (default: gemini-2.5-flash).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.project_id:
        print(
            "Error: provide --project_id or set the GCP_PROJECT_ID environment variable.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = genai.Client(
        vertexai=True,
        project=args.project_id,
        location=args.location,
    )

    prompt = (
        'Reply ONLY with this exact JSON object and nothing else: '
        '{"pred": "yes", "score": 5}'
    )

    response = client.models.generate_content(
        model=args.model,
        contents=prompt,
    )

    print(response.text)


if __name__ == "__main__":
    main()
