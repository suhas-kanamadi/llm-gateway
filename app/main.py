import asyncio
import json
import time
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from app.cache import SemanticCache

app = FastAPI(title="LLM Gateway v1")
cache = SemanticCache(threshold=0.85)

REQUEST_COUNT = Counter(
    "gateway_requests_total", "Total chat completion requests", ["cache_status"]
)
TTFT_HISTOGRAM = Histogram(
    "gateway_ttft_seconds",
    "Time to First Token (TTFT) in seconds",
    ["cache_status"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)

async def stream_text(text: str, start_time: float, cache_status: str, simulated_delay: float = 0.0):
    if simulated_delay > 0:
        await asyncio.sleep(simulated_delay)

    first_token = True
    for word in text.split():
        if first_token:
            TTFT_HISTOGRAM.labels(cache_status=cache_status).observe(time.perf_counter() - start_time)
            first_token = False

        chunk = {
            "id": f"chatcmpl-{cache_status}",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": word + " "}}],
        }
        yield f"data: {json.dumps(chunk)}\n\n"
        if cache_status == "miss":
            await asyncio.sleep(0.05)

    yield "data: [DONE]\n\n"

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    start_time = time.perf_counter()
    body = await request.json()
    messages = body.get("messages", [])
    prompt = messages[-1]["content"] if messages else ""

    cached_response, score = cache.lookup(prompt)
    if cached_response:
        REQUEST_COUNT.labels(cache_status="hit").inc()
        print(f"[CACHE HIT] score={score:.3f} prompt='{prompt}'")
        return StreamingResponse(
            stream_text(cached_response, start_time, cache_status="hit"),
            media_type="text/event-stream",
        )

    REQUEST_COUNT.labels(cache_status="miss").inc()
    print(f"[CACHE MISS] best_score={score:.3f} prompt='{prompt}'")
    full_response = f"Simulated response for: {prompt}. Streaming chunk by chunk."
    cache.store(prompt, full_response)

    return StreamingResponse(
        stream_text(full_response, start_time, cache_status="miss", simulated_delay=0.4),
        media_type="text/event-stream",
    )

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/health")
def health():
    return {"status": "ok"}
