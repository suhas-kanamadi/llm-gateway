import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import redis
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel

from app.cache import SemanticCache
from app.rate_limit import TokenBucketRateLimiter
from app.telemetry import TelemetryProducer
from app.upstream import open_stream_with_failover

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)

cache = SemanticCache(redis_client=redis_client, threshold=0.85, hnsw_m=32, ef_search=64)
rate_limiter = TokenBucketRateLimiter(redis_client=redis_client, capacity=20, refill_rate=10.0)
telemetry = TelemetryProducer()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await telemetry.start()
    yield
    await telemetry.stop()


app = FastAPI(title="LLM Gateway v3", lifespan=lifespan)

# Metrics
REQUESTS_TOTAL = Counter(
    "gateway_requests_total",
    "Total LLM gateway requests",
    ["cache_status"],
)
TTFT_SECONDS = Histogram(
    "gateway_ttft_seconds",
    "Time to first token in seconds",
    ["cache_status"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
RATE_LIMITED_TOTAL = Counter(
    "gateway_rate_limited_total",
    "Total requests rejected by token-bucket rate limiter",
    ["tenant"],
)
CACHE_LOOKUP_SECONDS = Histogram(
    "gateway_cache_lookup_seconds",
    "Semantic cache lookup latency (FAISS HNSW) in seconds",
    buckets=[0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25],
)
UPSTREAM_FAILOVERS_TOTAL = Counter(
    "gateway_upstream_failovers_total",
    "Total upstream failover events",
    ["from_provider", "to_provider"],
)


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "gpt-3.5-turbo"
    messages: List[Message]
    stream: bool = True


async def stream_sse_response(
    text: str,
    delay_first: float = 0.0,
    delay_token: float = 0.0,
    cache_status: str = "hit",
    req_start: float = 0.0,
):
    words = text.split()
    first = True
    for i, word in enumerate(words):
        if first:
            if delay_first > 0:
                await asyncio.sleep(delay_first)
            ttft = time.perf_counter() - req_start
            TTFT_SECONDS.labels(cache_status=cache_status).observe(ttft)
            first = False
        elif delay_token > 0:
            await asyncio.sleep(delay_token)

        chunk = {
            "id": "chatcmpl-gateway",
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": (word + " ") if i < len(words) - 1 else word},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(chunk)}\n\n"

    yield "data: [DONE]\n\n"


@app.get("/health")
def health():
    return {"status": "ok", "version": "v3", "indexed_vectors": cache.index.ntotal}


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat/completions")
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    x_api_key: Optional[str] = Header(default="default-tenant"),
    x_simulate_primary_429: Optional[str] = Header(default="false"),
):
    tenant = x_api_key or (request.client.host if request.client else "anonymous")
    force_fail = (x_simulate_primary_429 or "").lower() == "true"

    # 1. Atomic Redis Lua token-bucket rate limit check
    allowed, remaining, retry_after = rate_limiter.check(tenant, cost=1)
    if not allowed:
        RATE_LIMITED_TOTAL.labels(tenant=tenant).inc()
        return JSONResponse(
            status_code=429,
            content={"error": "Rate limit exceeded", "retry_after_seconds": round(retry_after, 3)},
            headers={
                "Retry-After": str(max(1, int(retry_after) + 1)),
                "X-RateLimit-Remaining": "0",
            },
        )

    req_start = time.perf_counter()
    prompt = payload.messages[-1].content if payload.messages else ""

    # 2. FAISS HNSW semantic cache lookup
    lookup_start = time.perf_counter()
    hit_data, score, vec = cache.lookup(prompt)
    CACHE_LOOKUP_SECONDS.observe(time.perf_counter() - lookup_start)

    if hit_data:
        REQUESTS_TOTAL.labels(cache_status="hit").inc()
        ttft_ms = (time.perf_counter() - req_start) * 1000.0
        asyncio.create_task(
            telemetry.emit(
                tenant=tenant,
                provider="cache",
                cache_status="hit",
                ttft_ms=ttft_ms,
                prompt_tokens=len(prompt.split()),
                completion_tokens=len(hit_data["response"].split()),
                failover_used=False,
            )
        )
        return StreamingResponse(
            stream_sse_response(
                text=hit_data["response"],
                delay_first=0.0,
                delay_token=0.0,
                cache_status="hit",
                req_start=req_start,
            ),
            media_type="text/event-stream",
            headers={
                "X-Cache-Status": "HIT",
                "X-Cache-Similarity": f"{score:.4f}",
                "X-Provider-Used": "cache",
                "X-RateLimit-Remaining": f"{int(remaining)}",
            },
        )

    # 3. Cache miss -> Live upstream streaming with pre-token failover
    REQUESTS_TOTAL.labels(cache_status="miss").inc()
    messages_dict = [m.model_dump() for m in payload.messages]
    token_stream, provider_used, failover_used = await open_stream_with_failover(
        messages_dict, force_fail_primary=force_fail
    )

    if failover_used:
        UPSTREAM_FAILOVERS_TOTAL.labels(from_provider="groq", to_provider=provider_used).inc()

    async def live_sse_generator():
        assembled_chunks = []
        ttft_ms = 0.0
        first = True

        async for token_delta in token_stream:
            if first:
                ttft = time.perf_counter() - req_start
                ttft_ms = ttft * 1000.0
                TTFT_SECONDS.labels(cache_status="miss").observe(ttft)
                first = False

            assembled_chunks.append(token_delta)
            chunk = {
                "id": "chatcmpl-gateway",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": token_delta},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(chunk)}\n\n"

        yield "data: [DONE]\n\n"

        # Store full response in FAISS + Redis & emit Redpanda telemetry off the hot path
        full_reply = "".join(assembled_chunks)
        if full_reply.strip():
            cache.store(prompt, full_reply, vec)
        asyncio.create_task(
            telemetry.emit(
                tenant=tenant,
                provider=provider_used,
                cache_status="miss",
                ttft_ms=ttft_ms,
                prompt_tokens=max(1, len(prompt.split())),
                completion_tokens=max(1, len(full_reply.split())),
                failover_used=failover_used,
            )
        )

    return StreamingResponse(
        live_sse_generator(),
        media_type="text/event-stream",
        headers={
            "X-Cache-Status": "MISS",
            "X-Cache-Similarity": f"{score:.4f}",
            "X-Provider-Used": provider_used,
            "X-Failover-Used": str(failover_used).lower(),
            "X-RateLimit-Remaining": f"{int(remaining)}",
        },
    )
