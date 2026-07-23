"""AI-generated, human-readable incident summaries for alerts.

By default this produces a clear, deterministic template-based summary (no
external dependency, no API key, works fully offline — this is what ships
into emails/SMS out of the box). If an LLM API key is present in the
environment, it upgrades the summary to a natural-language incident report
written by the model, then falls back to the template on any error (missing
package, no network, invalid key, timeout) so a flaky API can never break
the alerting pipeline.

Supported backends (auto-detected from environment variables):

* ``OPENAI_API_KEY``      -> OpenAI-compatible Chat Completions API
* ``ANTHROPIC_API_KEY``   -> Anthropic Messages API
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Iterable, Optional

from .detector import Detection

logger = logging.getLogger(__name__)

_SEVERITY_LEVELS = (
    (0.85, "CRITICAL"),
    (0.65, "HIGH"),
    (0.0, "MODERATE"),
)


def severity_for(confidence: float) -> str:
    for threshold, label in _SEVERITY_LEVELS:
        if confidence >= threshold:
            return label
    return "MODERATE"


def _template_summary(
    camera_name: str, detections: Iterable[Detection], timestamp: datetime, incident_type: str
) -> str:
    detections = list(detections)
    top = max(detections, key=lambda d: d.confidence)
    labels = sorted({d.label for d in detections})
    plural = "s" if len(detections) != 1 else ""
    noun = "object" if incident_type != "Weapon Detected" else "weapon"

    return (
        f"[{severity_for(top.confidence)}] {incident_type}: {len(detections)} {noun}{plural} "
        f"detected on camera '{camera_name}' at {timestamp.strftime('%Y-%m-%d %H:%M:%S')}. "
        f"Type(s): {', '.join(labels)}. Highest confidence: {top.confidence * 100:.0f}%. "
        "Please review the attached snapshot and verify with live footage before "
        "dispatching a response."
    )


def _llm_prompt(
    camera_name: str, detections: Iterable[Detection], timestamp: datetime, incident_type: str
) -> str:
    detections = list(detections)
    details = "; ".join(f"{d.label} at {d.confidence * 100:.0f}% confidence" for d in detections)
    return (
        "You are a security operations assistant. Write a concise (2-3 sentence), "
        "calm, professional incident alert for a human security guard based on this "
        f"automated CCTV event of type '{incident_type}'. Camera: '{camera_name}'. Time: "
        f"{timestamp.isoformat()}. Detections: {details}. Do not speculate beyond the "
        "data given, and end with a reminder to visually verify before acting."
    )


def _try_openai(prompt: str) -> Optional[str]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=180,
            timeout=6,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:  # pragma: no cover - depends on network/credentials
        logger.debug("OpenAI incident summary unavailable (%s); using template.", exc)
        return None


def _try_anthropic(prompt: str) -> Optional[str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key, timeout=6)
        response = client.messages.create(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
            max_tokens=180,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()
    except Exception as exc:  # pragma: no cover - depends on network/credentials
        logger.debug("Anthropic incident summary unavailable (%s); using template.", exc)
        return None


def generate_incident_summary(
    camera_name: str,
    detections: Iterable[Detection],
    timestamp: Optional[datetime] = None,
    use_ai: bool = True,
    incident_type: str = "Weapon Detected",
) -> str:
    """Return a human-readable summary of a detection event for alerts.

    ``incident_type`` labels *what kind* of incident this is (e.g. "Weapon
    Detected", "Illegal Parking", "Restricted Area Intrusion",
    "Overcrowding") so the same alerting pipeline can carry any use case, not
    just weapon detection.

    Tries an LLM first (if configured and ``use_ai`` is true), always falling
    back to the deterministic template so notifications never fail or go out
    empty because of an AI provider hiccup.
    """
    detections = list(detections)
    timestamp = timestamp or datetime.now()
    if not detections:
        return ""

    template = _template_summary(camera_name, detections, timestamp, incident_type)
    if not use_ai:
        return template

    prompt = _llm_prompt(camera_name, detections, timestamp, incident_type)
    for backend in (_try_openai, _try_anthropic):
        summary = backend(prompt)
        if summary:
            return summary

    return template
