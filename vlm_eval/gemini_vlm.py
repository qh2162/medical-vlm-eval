"""Gemini VLM client: text + inline PNG image(s), JSON-mode answers.

The API key is read from $GEMINI_API_KEY. Responses are cached to
disk by the caller; this module makes one call.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

HOST = "generativelanguage.googleapis.com"
DEFAULT_MODEL = "gemini-3.5-flash-lite"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused, verify the endpoint")


class QuotaError(RuntimeError):
    """Raised when the API returns HTTP 429 after all retries."""


def _authorize(request: urllib.request.Request) -> None:
    env_key = os.environ.get("GEMINI_API_KEY")
    if not env_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set")
    request.add_header("x-goog-api-key", env_key)


def generate(prompt: str, image_png: Path | None = None,
             model: str = DEFAULT_MODEL, temperature: float = 0.0,
             json_mode: bool = True, max_retries: int = 3,
             image_pngs: list[Path] | None = None,
             image_labels: list[str] | None = None) -> str:
    """One generateContent call. ``image_pngs`` sends several images in
    order, each optionally preceded by its label as a text part."""
    parts: list[dict] = [{"text": prompt}]
    images = list(image_pngs) if image_pngs else (
        [image_png] if image_png is not None else [])
    labels = image_labels or [None] * len(images)
    if len(labels) != len(images):
        raise ValueError("image_labels must match image_pngs in length")
    for label, png in zip(labels, images, strict=True):
        if label:
            parts.append({"text": label})
        b64 = base64.b64encode(Path(png).read_bytes()).decode()
        parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})
    gen_cfg: dict = {"temperature": temperature}
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"
    body = json.dumps({"contents": [{"parts": parts}],
                       "generationConfig": gen_cfg}).encode()
    url = f"https://{HOST}/v1beta/models/{model}:generateContent"
    delay = 20
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        _authorize(request)
        try:
            with urllib.request.build_opener(_NoRedirect()).open(request, timeout=120) as r:
                data = json.loads(r.read().decode())
            return "".join(p.get("text", "")
                           for p in data["candidates"][0]["content"]["parts"])
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:400]
            if e.code in (429, 500, 503) and attempt < max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            if e.code == 429:
                raise QuotaError(f"Gemini HTTP 429 after retries: {detail}") from e
            raise RuntimeError(f"Gemini HTTP {e.code}: {detail}") from e
    raise QuotaError("unreachable")
