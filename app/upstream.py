import json
import logging
import os
from typing import AsyncGenerator, List, Tuple

import httpx

logger = logging.getLogger("upstream")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1/chat/completions")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")


class UpstreamError(Exception):
    def __init__(self, provider: str, status_code: int, message: str):
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"{provider} failed ({status_code}): {message}")


async def _call_openai_compat(
    url: str,
    model: str,
    messages: List[dict],
    headers: dict,
    provider_name: str,
    timeout_s: float = 45.0,
) -> Tuple[str, int, int]:
    """Calls an OpenAI-compatible chat completions endpoint.
    Returns (response_text, prompt_tokens, completion_tokens).
    """
    payload = {"model": model, "messages": messages, "stream": False}
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code == 429 or resp.status_code >= 500:
            raise UpstreamError(provider_name, resp.status_code, resp.text[:200])
        resp.raise_for_status()
        data = resp.json()

    text = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", max(1, len(messages[-1]["content"].split())))
    completion_tokens = usage.get("completion_tokens", max(1, len(text.split())))
    return text, prompt_tokens, completion_tokens


async def generate_with_failover(
    messages: List[dict],
    force_fail_primary: bool = False,
) -> Tuple[str, str, int, int, bool]:
    """Tries Primary (Groq) -> Fallback (Ollama) -> Local Mock.
    Returns (text, provider_used, prompt_tokens, completion_tokens, failover_used).
    """
    prompt_text = messages[-1]["content"] if messages else ""
    failover_used = False

    # 1. Try Primary: Groq
    if force_fail_primary:
        logger.warning("Simulating 429 on primary provider (groq) -> failing over")
        failover_used = True
    elif GROQ_API_KEY:
        try:
            text, p_tok, c_tok = await _call_openai_compat(
                url="https://api.groq.com/openai/v1/chat/completions",
                model=GROQ_MODEL,
                messages=messages,
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                provider_name="groq",
                timeout_s=8.0,
            )
            return text, "groq", p_tok, c_tok, False
        except (UpstreamError, httpx.TimeoutException, httpx.RequestError) as exc:
            logger.warning("Primary (groq) failed, failing over to ollama: %s", exc)
            failover_used = True

    # 2. Try Fallback: Local Ollama
    try:
        text, p_tok, c_tok = await _call_openai_compat(
            url=OLLAMA_URL,
            model=OLLAMA_MODEL,
            messages=messages,
            headers={"Content-Type": "application/json"},
            provider_name="ollama",
            timeout_s=20.0,
        )
        return text, "ollama", p_tok, c_tok, failover_used
    except (UpstreamError, httpx.TimeoutException, httpx.RequestError) as exc:
        logger.warning("Fallback (ollama) unavailable, using local mock: %s", exc)
        failover_used = True

    # 3. Safe local mock fallback (so testing always succeeds)
    mock_text = (
        f"Fallback mock response for: '{prompt_text}'. "
        "Served locally because upstream providers were unavailable or rate-limited."
    )
    return (
        mock_text,
        "mock",
        max(1, len(prompt_text.split())),
        max(1, len(mock_text.split())),
        failover_used,
    )
