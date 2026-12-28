# LLM Gateway (v3)

A lightweight, OpenAI-compatible **true streaming LLM Gateway** featuring **semantic caching with a polarity/negation guard** (FAISS HNSW + Redis + `sentence-transformers`), **atomic per-tenant rate limiting** (Redis Lua token bucket), **automatic pre-token upstream failover** (Groq → local Ollama → mock fallback), **non-blocking async telemetry** (Redpanda/Kafka + decoupled worker), and **Prometheus/Grafana observability**.

Instead of relying on exact-string cache keys, fragile single-provider APIs, or buffered fake-streaming responses, the gateway embeds incoming prompts locally using `all-MiniLM-L6-v2` (CPU), performs fast approximate nearest-neighbor search in **FAISS HNSW**, guards against opposite-intent collisions (`disable` vs `enable`, `create` vs `delete`, negation mismatches), streams real upstream tokens chunk-by-chunk, and emits usage/cost metadata asynchronously to Redpanda off the hot path.

## Architecture

```text
Client (curl / k6 / Streamlit demo)
   │  POST /v1/chat/completions (SSE)  [Header: X-API-Key]
   ▼
FastAPI Gateway (Uvicorn, :8000)
   ├──► Token-Bucket Rate Limiter (Redis Atomic Lua Script: capacity=20, refill=10/s)
   │       └── EXHAUSTED ──► HTTP 429 Too Many Requests (+ Retry-After)
   ├──► Two-Stage Semantic Cache (all-MiniLM-L6-v2 + FAISS HNSW M=32, efSearch=64)
   │       ├── Stage 1: Fast cosine similarity lookup (threshold=0.78)
   │       ├── Stage 2: Zero-latency Polarity & Negation Guard (has_polarity_conflict)
   │       ├── HIT  ──► Fetch payload from Redis & stream instant SSE response
   │       └── MISS ──► Live Streaming Failover Router (app/upstream.py)
   │                    ├── 1. Primary: Groq (OpenAI-compatible SSE stream)
   │                    ├── 2. Fallback: Local Ollama (llama3.2:1b, 45s timeout)
   │                    └── 3. Local Mock Fallback (if both upstreams fail)
   │                    ──► Peek first token for pre-token failover, stream live deltas
   │                    ──► Cache assembled response in FAISS + Redis on completion
   ├──► Async Telemetry Producer (aiokafka, non-blocking)
   │       └──► Redpanda Topic: llm-gateway-telemetry (:19092)
   │               └──► Standalone Worker (app/worker.py, :8001/metrics)
   └──► GET /metrics (Prometheus counters & histograms)
           │
           ▼
      Prometheus (5s scrape on :8000 & :8001) ──► Grafana Dashboard (:3000)
```

## Key Features (v3)

- **True Token-by-Token SSE Streaming (`app/upstream.py`):** Uses `httpx` async streaming (`"stream": True`) via `open_stream_with_failover()` to yield real upstream deltas the instant they arrive. A first-token peek (`__anext__()`) verifies the upstream is healthy before returning `200 OK`, enabling transparent **pre-token failover** if the primary provider returns `429`, `5xx`, or times out.
- **Polarity & Negation Guard (`app/cache.py`):** Eliminates classic bi-encoder false positives where opposite intents share high cosine similarity (e.g., *"how do I create a gmail account?"* vs. *"how do I delete a gmail account?"*, or *"disable X"* vs. *"enable X"*). A zero-latency regex Stage-2 check rejects hits with conflicting antonym pairs, multi-word phrasal opposites (`turn on`/`turn off`, `scale up`/`scale down`), or negation mismatches.
- **Atomic Rate Limiting (`app/rate_limit.py`):** Redis Lua token-bucket script (`capacity=20`, `refill_rate=10/s`) enforcing per-tenant burst limits atomically and returning `429 Too Many Requests` with `Retry-After`.
- **Automatic Upstream Failover:** Prioritized chain of **Groq** (primary) → **local Ollama (`llama3.2:1b`, `45s` timeout)** (fallback) → **local mock** (safe fallback). Supports `X-Simulate-Primary-429: true` to test failover on demand without burning API quota.
- **Decoupled Async Telemetry (`app/telemetry.py` + `app/worker.py`):** Non-blocking `aiokafka` producer pushes JSON usage/cost events (`tenant`, `provider`, `cache_status`, `ttft_ms`, `prompt_tokens`, `completion_tokens`, `estimated_cost_usd`, `failover_used`) to **Redpanda** (`llm-gateway-telemetry`) via `asyncio.create_task(...)`. A standalone consumer worker (`telemetry-metrics-worker`) exposes metrics on port **`8001`**.

## Tech Stack

- **Gateway:** Python 3.12, FastAPI, Uvicorn, `httpx` (async SSE streaming & upstream routing)
- **Semantic Cache:** `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu` (HNSW), NumPy, Redis
- **Rate Limiting:** Redis + Atomic Lua Scripting
- **Async Telemetry:** Redpanda (`v24.2.11`), `aiokafka`
- **Local Fallback LLM:** Ollama (`llama3.2:1b`)
- **Observability:** `prometheus-client`, Prometheus, Grafana
- **Load Testing:** `k6`
- **Infrastructure:** Docker Compose (Redis, Redpanda, Prometheus, Grafana)

## Benchmarks & Verified Results

### 1. True Streaming TTFT vs. Buffered SSE & Semantic Cache (v3)

Measured end-to-end with `X-Simulate-Primary-429: true` forcing failover to local **Ollama (`llama3.2:1b`)**, comparing the old buffered mode (full completion time) against real token-by-token streaming (true Time to First Token):

| Scenario | Provider | Cache Status | TTFT | Tokens | Failover |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Buffered (Before)** — Cold Bloom filter prompt | `ollama` | `miss` | 6,341.80 ms | 108 | `True` |
| **Buffered (Before)** — Cold Raft prompt | `ollama` | `miss` | 11,307.61 ms | 124 | `True` |
| **True Streaming (After)** — Cold start (model load) | `ollama` | `miss` | 9,929.24 ms | 74 | `True` |
| **True Streaming (After)** — Warm miss #1 | `ollama` | `miss` | **249.15 ms** | 69 | `True` |
| **True Streaming (After)** — Warm miss #2 | `ollama` | `miss` | **283.99 ms** | 214 | `True` |
| **True Streaming (After)** — Warm miss #3 | `ollama` | `miss` | **269.84 ms** | 270 | `True` |
| **Semantic Cache Hit** (paraphrased Bloom filter) | `cache` | `hit` | **74.80 ms** | 76 | `False` |
| **Semantic Cache Hit** (warm Redis/FAISS) | `cache` | `hit` | **13.74–20.57 ms** | 26 | `False` |

*Key takeaways:*
- With real streaming enabled, warm Ollama **TTFT stays virtually flat (~249–284 ms)** even as output length grows from 69 to 270 tokens.
- Semantic cache hits (**~14–75 ms**) remain roughly **5×–15× faster** than warm upstream misses (**~270 ms**) and avoid cold-start penalties (**~10–15 s**).

### 2. Polarity Guard Verification (`create` vs. `delete`)

Tested sequentially against live Ollama failover:

| Prompt | Provider | Cache Status | TTFT | Tokens | Failover |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `"how do i create a gmail account?"` | `ollama` | `miss` | 14,723.13 ms (cold) | 371 | `True` |
| `"how do i delete a gmail account?"` | `ollama` | **`miss`** (rejected by polarity guard) | **327.62 ms** (warm) | 225 | `True` |

### 3. Vector Search Scaling Benchmark (`benchmarks/bench_cache_scale.py`)

Measured across 200 queries on 384-dim L2-normalized synthetic embeddings (matching `all-MiniLM-L6-v2`):

| Dataset Size | Linear Scan Avg (v1 style) | FAISS HNSW Avg (v2/v3) | Speedup | HNSW Build Time |
| :--- | :--- | :--- | :--- | :--- |
| **10,000 vectors** | **0.100 ms/query** | 0.366 ms/query | 0.27x | 0.624 s |
| **1,000,000 vectors** | 52.765 ms/query | **0.886 ms/query** | **59.55x** | 302.814 s |

### 4. Gateway Load Tests (v3 vs. v1 Baseline — `benchmarks/load_test.js`)

Tested locally with `k6` ramping up to **25 concurrent virtual users** over 50 seconds:

| Metric | v1 Baseline | v3 (Per-VU Tenants, `USE_MOCK_ONLY=true`) | v3 (Single Shared Tenant — Rate-Limit Test) |
| :--- | :--- | :--- | :--- |
| **Total Requests** | 2,170 | **2,398** | 3,238 |
| **Throughput** | 43.25 req/s | **47.90 req/s** | 64.53 req/s |
| **HTTP 200 / 429** | 2,170 / 0 | **2,398 / 0** (100% checks passed) | 510 / 2,728 (exact `20 + 10/s` token bucket) |
| **Min / Median Latency** | 11.26 ms / 91.61 ms | **10.53 ms / 71.89 ms** | 0.90 ms / 13.30 ms |
| **p90 / p95 Latency** | 262.17 ms / 375.57 ms | **187.14 ms / 235.86 ms** | 26.70 ms / 30.99 ms |


## Observability Dashboards

### v3 — Async Worker Tokens & Upstream Failovers (Groq → Fallback)
![Grafana v3 Dashboard](docs/grafana-v3.png)

### v2 — Rate Limiting (429s/s) & FAISS HNSW Lookup Latency (p95)
![Grafana v2 Dashboard](docs/grafana-v2.png)

### v1 — Cache Hit Ratio (%) & p95 TTFT (Hit vs. Miss)
![Grafana v1 Dashboard](docs/grafana-dashboard.png)

### PromQL Queries Used

- **Cache Hit Ratio (%):**
  ```promql
  sum(rate(gateway_requests_total{cache_status="hit"}[1m])) / sum(rate(gateway_requests_total[1m])) * 100
  ```
- **p95 TTFT — Hit / Miss:**
  ```promql
  histogram_quantile(0.95, sum(rate(gateway_ttft_seconds_bucket{cache_status="hit"}[5m])) by (le))
  histogram_quantile(0.95, sum(rate(gateway_ttft_seconds_bucket{cache_status="miss"}[5m])) by (le))
  ```
- **Rate-Limited Requests (429s/s):**
  ```promql
  sum(rate(gateway_rate_limited_total[1m])) by (tenant)
  ```
- **FAISS HNSW Lookup Latency (p95, ms):**
  ```promql
  histogram_quantile(0.95, sum(rate(gateway_cache_lookup_seconds_bucket[5m])) by (le)) * 1000
  ```
- **Tokens Processed by Provider (async via Redpanda):**
  ```promql
  sum(increase(gateway_worker_tokens_total[1m])) by (provider, cache_status)
  ```
- **Upstream Failovers (total by provider pair):**
  ```promql
  sum(gateway_upstream_failovers_total) by (from_provider, to_provider)
  ```

## Project Structure

```text
llm-gateway/
├── app/
│   ├── main.py              # FastAPI streaming proxy, lifespan telemetry hook & metrics
│   ├── cache.py             # FAISS HNSW + Redis cache with Stage-2 polarity/negation guard
│   ├── rate_limit.py        # Atomic Redis Lua token-bucket rate limiter
│   ├── upstream.py          # True SSE streaming Groq -> Ollama -> Mock failover router
│   ├── telemetry.py         # Non-blocking aiokafka producer (Redpanda)
│   └── worker.py            # Decoupled Redpanda consumer + Prometheus exporter (:8001)
├── benchmarks/
│   ├── load_test.js         # k6 load-testing script
│   └── bench_cache_scale.py # 10K vs 1M vector linear scan vs FAISS HNSW benchmark
├── docs/
│   ├── grafana-dashboard.png
│   ├── grafana-v2.png
│   └── grafana-v3.png
├── docker-compose.yml       # Redis, Redpanda, Prometheus, and Grafana stack
├── prometheus.yml           # Scrape config targeting gateway (:8000) & worker (:8001)
└── README.md
```

## Quick Start

### 1. Start infrastructure (Redis, Redpanda, Prometheus, Grafana)
```bash
docker compose up -d
docker exec gateway-redpanda rpk topic create llm-gateway-telemetry
```

### 2. Pull local fallback model (Ollama)
```bash
ollama pull llama3.2:1b
```

### 3. Install Python dependencies and start the worker (Terminal 1)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn redis prometheus-client sentence-transformers numpy faiss-cpu aiokafka httpx
python -m app.worker
```

### 4. Start the FastAPI gateway (Terminal 2)
```bash
source .venv/bin/activate
export GROQ_API_KEY="gsk_your_key_here"   # Optional: omit to test direct Ollama/mock fallback
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Health check:** `http://localhost:8000/health`
- **Gateway metrics:** `http://localhost:8000/metrics`
- **Worker metrics:** `http://localhost:8001/metrics`
- **Prometheus targets:** `http://localhost:9090/targets`
- **Grafana:** `http://localhost:3000` (default `admin` / `admin`)

### 5. Test True Streaming Failover + Semantic Cache + Polarity Guard
```bash
# 1. Cold failover miss -> live streaming from local Ollama
curl -i -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-v3" \
  -H "X-Simulate-Primary-429: true" \
  -d '{"messages":[{"role":"user","content":"How do I create a gmail account?"}]}'

# 2. Opposite-intent query -> MUST be X-Cache-Status: MISS (polarity guard)
curl -i -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-v3" \
  -H "X-Simulate-Primary-429: true" \
  -d '{"messages":[{"role":"user","content":"How do I delete a gmail account?"}]}'

# 3. Paraphrased query -> instant FAISS semantic cache HIT
curl -i -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-v3" \
  -d '{"messages":[{"role":"user","content":"Explain how to create a gmail account."}]}'
```

### 6. Test Token-Bucket Rate Limiting (`429 Too Many Requests`)
```bash
for i in {1..30}; do
  curl -s -o /dev/null -w "req $i -> HTTP %{http_code}\n" -X POST http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -H "X-API-Key: tenant-a" \
    -d '{"messages":[{"role":"user","content":"Explain consistent hashing"}]}' &
done
wait
```

### 7. Run the scaling & load benchmarks
```bash
python benchmarks/bench_cache_scale.py
cd benchmarks && k6 run load_test.js
```

## Roadmap (Future Ideas)

- **Persistent Vector Index:** Snapshot and reload the FAISS HNSW index from disk on startup so cache survives restarts
- **Token-Aware Rate Limiting:** Upgrade the Redis Lua bucket from request counts to actual prompt/completion token budgets per minute
- **Stronger Embedding Option:** Support swapping `all-MiniLM-L6-v2` for `BAAI/bge-small-en-v1.5` or `BAAI/bge-base-en-v1.5` to improve recall on heavily rephrased prompts
