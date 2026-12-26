# LLM Gateway (v3)

A lightweight, OpenAI-compatible streaming **LLM Gateway** featuring **semantic caching** (FAISS HNSW + Redis + `sentence-transformers`), **atomic per-tenant rate limiting** (Redis Lua token bucket), **automatic upstream failover** (Groq → local Ollama → mock fallback), **non-blocking async telemetry** (Redpanda/Kafka + decoupled worker), and **Prometheus/Grafana observability**.

Instead of relying on exact-string cache keys or fragile single-provider APIs, the gateway embeds incoming prompts locally using `all-MiniLM-L6-v2` (CPU), performs fast approximate nearest-neighbor search in **FAISS HNSW**, routes cache misses through a failover chain, and pushes usage/cost metadata asynchronously to Redpanda so logging never blocks the user's SSE stream.

## Architecture

```text
Client (curl / k6)
   │  POST /v1/chat/completions (SSE)  [Header: X-API-Key]
   ▼
FastAPI Gateway (Uvicorn, :8000)
   ├──► Token-Bucket Rate Limiter (Redis Atomic Lua Script: capacity=20, refill=10/s)
   │       └── EXHAUSTED ──► HTTP 429 Too Many Requests (+ Retry-After)
   ├──► Semantic Cache (all-MiniLM-L6-v2 + FAISS HNSW M=32, efSearch=64)
   │       ├── HIT  ──► Fetch payload from Redis & stream instant SSE response
   │       └── MISS ──► Upstream Failover Router (app/upstream.py)
   │                    ├── 1. Primary: Groq (OpenAI-compatible API)
   │                    ├── 2. Fallback: Local Ollama (llama3.2:1b, 45s timeout)
   │                    └── 3. Local Mock Fallback (if both upstreams fail)
   │                    ──► Index vector in FAISS & store payload in Redis
   ├──► Async Telemetry Producer (aiokafka, non-blocking)
   │       └──► Redpanda Topic: llm-gateway-telemetry (:19092)
   │               └──► Standalone Worker (app/worker.py, :8001/metrics)
   └──► GET /metrics (Prometheus counters & histograms)
           │
           ▼
      Prometheus (5s scrape on :8000 & :8001) ──► Grafana Dashboard (:3000)
```

## What's New in v3

- **Automatic Upstream Failover (`app/upstream.py`):** Routes cache misses through a prioritized provider chain: **Groq** (primary) → **local Ollama (`llama3.2:1b`)** (fallback, `45s` timeout) → **local mock** (safe fallback). Triggers automatic failover on `429`, `5xx`, or timeouts, and supports `X-Simulate-Primary-429: true` to test failover on demand without burning API quota.
- **Async Telemetry Producer (`app/telemetry.py`):** Non-blocking `aiokafka` producer that pushes structured JSON events (`tenant`, `provider`, `cache_status`, `ttft_ms`, `prompt_tokens`, `completion_tokens`, `estimated_cost_usd`, `failover_used`) to a local **Redpanda** broker (`llm-gateway-telemetry`) via `asyncio.create_task(...)` without adding latency to the user's response.
- **Decoupled Telemetry Worker (`app/worker.py`):** Standalone consumer group (`telemetry-metrics-worker`) that reads from Redpanda, logs structured usage/cost lines, and exposes Prometheus metrics on port **`8001`** (`gateway_worker_tokens_total`, `gateway_worker_cost_usd_total`, `gateway_worker_events_total`).
- **Failover Observability:** Added `gateway_upstream_failovers_total{from_provider, to_provider}` to track failover events per provider pair in Grafana.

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

### 1. Live Failover vs. Semantic Cache (v3)

Measured end-to-end with `X-Simulate-Primary-429: true` forcing failover to local **Ollama (`llama3.2:1b`)**, followed by a paraphrased request hitting the **FAISS HNSW** cache:

| Scenario | Provider | Cache Status | TTFT | Tokens | Failover |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Cold prompt (`"What is a Bloom filter in two sentences?"`) | `ollama` | `miss` | **6,341.80 ms** | 108 | `True` |
| Paraphrased (`"Explain what a Bloom filter is in two sentences."`) | `cache` | `hit` | **74.80 ms** | 76 | `False` |
| Cold Raft prompt (post-restart, `timeout_s=45.0`) | `ollama` | `miss` | **11,307.61 ms** | 124 | `True` |
| Timeout fallback (mock) vs. cached hit | `mock` → `cache` | `miss` → `hit` | **20,473.11 ms → 20.57 ms** | 25 → 26 | `True` → `False` |

*Key takeaway:* Semantic cache hits bypass cold local inference entirely, cutting TTFT from **~6.34s down to ~74.8ms** (~85× faster) on the Bloom filter prompt while emitting async telemetry to Redpanda.

### 2. Vector Search Scaling Benchmark (`benchmarks/bench_cache_scale.py`)

Measured across 200 queries on 384-dim L2-normalized synthetic embeddings (matching `all-MiniLM-L6-v2`):

| Dataset Size | Linear Scan Avg (v1 style) | FAISS HNSW Avg (v2/v3) | Speedup | HNSW Build Time |
| :--- | :--- | :--- | :--- | :--- |
| **10,000 vectors** | **0.100 ms/query** | 0.366 ms/query | 0.27x | 0.624 s |
| **1,000,000 vectors** | 52.765 ms/query | **0.886 ms/query** | **59.55x** | 302.814 s |

*Key takeaway:* At 10K vectors (~15 MB), the contiguous matrix fits inside CPU cache, so BLAS-accelerated linear scanning outperforms HNSW's graph-traversal overhead. At 1M vectors, linear scan degrades to 52.765 ms/query while FAISS HNSW remains sub-millisecond (**0.886 ms/query**) — a **59.55x speedup** at the cost of a one-time index build.

### 3. Gateway Load Test (v1 Baseline — `benchmarks/load_test.js`)

Tested locally with `k6` ramping up to **25 concurrent virtual users** over 50 seconds:

| Metric | Result |
| :--- | :--- |
| **Total Requests** | 2,170 |
| **Throughput** | 43.25 req/s |
| **Success Rate** | 100.00% (0 failed out of 2,170) |
| **Checks Passed** | 4,340 / 4,340 (`status is 200`, `contains [DONE]`) |
| **Min Latency (Cache Hit)** | 11.26 ms |
| **Median Latency** | 91.61 ms |
| **p90 Latency** | 262.17 ms |
| **p95 Latency** | 375.57 ms |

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
- **p95 TTFT — Hit:**
  ```promql
  histogram_quantile(0.95, sum(rate(gateway_ttft_seconds_bucket{cache_status="hit"}[5m])) by (le))
  ```
- **p95 TTFT — Miss:**
  ```promql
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
│   ├── cache.py             # FAISS HNSW + Redis + sentence-transformers semantic cache
│   ├── rate_limit.py        # Atomic Redis Lua token-bucket rate limiter
│   ├── upstream.py          # Groq -> Ollama -> Mock failover router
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

### 5. Test Failover + Async Telemetry + Semantic Cache
```bash
# 1. Simulate primary Groq 429 -> automatic failover to local Ollama
curl -i -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-v3" \
  -H "X-Simulate-Primary-429: true" \
  -d '{"messages":[{"role":"user","content":"What is a Bloom filter in two sentences?"}]}'

# 2. Paraphrased query -> instant FAISS semantic cache HIT
curl -i -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-v3" \
  -d '{"messages":[{"role":"user","content":"Explain what a Bloom filter is in two sentences."}]}'
```

### 6. Test Token-Bucket Rate Limiting (`429 Too Many Requests`)
Fire 30 parallel requests to exhaust the 20-token burst bucket for `tenant-a`:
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
# FAISS HNSW vs Linear Scan (1M vectors)
python benchmarks/bench_cache_scale.py

# k6 load test
cd benchmarks && k6 run load_test.js
```

## Roadmap (Future Ideas)

- **Persistent Vector Index:** Snapshot and reload the FAISS HNSW index from disk on startup so cache survives restarts
- **Token-Aware Rate Limiting:** Upgrade the Redis Lua bucket from request counts to actual prompt/completion token budgets per minute
- **Streaming Upstream Responses:** Stream tokens directly from Groq/Ollama chunk-by-chunk instead of waiting for full completion before emitting SSE chunks
