import json
import os
import re
from typing import Optional

import anthropic

MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-4-6")
_client: Optional[anthropic.Anthropic] = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Set it in your environment / "
                "hosting platform's secrets before serving traffic."
            )
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


def call_llm(system: str, user: str, max_tokens: int = 600, temperature: float = 0.2) -> str:
    client = _get_client()
    resp = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
    return "".join(parts).strip()


def call_llm_json(system: str, user: str, max_tokens: int = 600) -> dict:
    """Calls the LLM and parses a JSON object out of the response, tolerating
    stray markdown fences or preamble text."""
    raw = call_llm(system, user, max_tokens=max_tokens, temperature=0.0)
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        raw = match.group(0)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}
