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


async def _stream_openai_compat(
    url: str,
    model: str,
    messages: List[dict],
    headers: dict,
    provider_name: str,
    timeout_s: float = 45.0,
) -> AsyncGenerator[str, None]:
    """Yields real token deltas from an OpenAI-compatible SSE stream."""
    payload = {"model": model, "messages": messages, "stream": True}
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0)) as client:
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            if resp.status_code == 429 or resp.status_code >= 500:
                body = await resp.aread()
                raise UpstreamError(provider_name, resp.status_code, body.decode("utf-8", "ignore")[:200])
            resp.raise_for_status()

            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0].get("delta", {}).get("content", "")
                    if delta:
                        yield delta
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue


async def open_stream_with_failover(
    messages: List[dict],
    force_fail_primary: bool = False,
) -> Tuple[AsyncGenerator[str, None], str, bool]:
    """Establishes a live streaming connection with automatic pre-token failover.
    Returns (token_stream, provider_used, failover_used) after peeking the first chunk
    so failover happens transparently before any bytes are sent to the client.
    """
    prompt_text = messages[-1]["content"] if messages else ""
    failover_used = False

    candidates = []
    if force_fail_primary:
        logger.warning("Simulating 429 on primary provider (groq) -> failing over")
        failover_used = True
    elif GROQ_API_KEY:
        candidates.append((
            "groq",
            "https://api.groq.com/openai/v1/chat/completions",
            GROQ_MODEL,
            {"Authorization": f"Bearer {GROQ_API_KEY}"},
            10.0,
        ))

    candidates.append((
        "ollama",
        OLLAMA_URL,
        OLLAMA_MODEL,
        {"Content-Type": "application/json"},
        45.0,
    ))

    for provider_name, url, model, headers, timeout_s in candidates:
        gen = _stream_openai_compat(url, model, messages, headers, provider_name, timeout_s)
        try:
            # Peek the very first token to confirm the upstream is alive & not 429'd
            first_token = await gen.__anext__()

            async def _chained_stream(first=first_token, rest=gen) -> AsyncGenerator[str, None]:
                yield first
                async for tok in rest:
                    yield tok

            return _chained_stream(), provider_name, failover_used
        except StopAsyncIteration:
            logger.warning("Provider (%s) returned empty stream, trying next", provider_name)
            failover_used = True
        except (UpstreamError, httpx.TimeoutException, httpx.RequestError) as exc:
            logger.warning("Provider (%s) failed before first token, failing over: %s", provider_name, exc)
            failover_used = True

    # Safe local mock stream fallback
    async def _mock_stream() -> AsyncGenerator[str, None]:
        mock_text = (
            f"Fallback mock response for: '{prompt_text}'. "
            "Served locally because upstream providers were unavailable or rate-limited."
        )
        words = mock_text.split()
        for i, word in enumerate(words):
            yield (word + " ") if i < len(words) - 1 else word

    return _mock_stream(), "mock", True
