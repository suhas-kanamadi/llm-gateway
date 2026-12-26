# LLM Gateway (v2)

A lightweight, OpenAI-compatible streaming **LLM Gateway** featuring **semantic caching** (FAISS HNSW + Redis + `sentence-transformers`), **atomic per-tenant rate limiting** (Redis Lua token bucket), **Prometheus metrics**, **Grafana dashboards**, and **scaling & load-testing benchmarks**.

Instead of relying on exact-string cache keys, the gateway embeds incoming prompts locally using `all-MiniLM-L6-v2` (CPU) and performs fast approximate nearest-neighbor search in **FAISS HNSW**. Paraphrased prompts exceeding the cosine similarity threshold (`0.85`) bypass upstream LLM latency and stream back immediately.

## Architecture

```text
Client (curl / k6)
   │  POST /v1/chat/completions (SSE)  [Header: X-API-Key]
   ▼
FastAPI Gateway (Uvicorn)
   ├──► Token-Bucket Rate Limiter (Redis Atomic Lua Script: capacity=20, refill=10/s)
   │       └── EXHAUSTED ──► HTTP 429 Too Many Requests (+ Retry-After)
   ├──► Semantic Cache (all-MiniLM-L6-v2 + FAISS HNSW M=32, efSearch=64 >= 0.85)
   │       ├── HIT  ──► Fetch payload from Redis & stream instant SSE response
   │       └── MISS ──► Simulated upstream LLM stream (400ms TTFT + 50ms/token)
   │                    ──► Index vector in FAISS & store payload in Redis
   └──► GET /metrics (Prometheus counters & histograms)
           │
           ▼
      Prometheus (5s scrape) ──► Grafana Dashboard
```

## What's New in v2

- **Atomic Token-Bucket Rate Limiting (`app/rate_limit.py`):** Per-tenant (`X-API-Key`) rate limiting implemented via an atomic Redis Lua script (`capacity=20`, `refill_rate=10.0/s`). Exhausted buckets return `HTTP 429 Too Many Requests` with `Retry-After` and `X-RateLimit-Remaining: 0`, incrementing `gateway_rate_limited_total{tenant=...}`.
- **FAISS HNSW Vector Index (`app/cache.py`):** Replaced linear Redis `HGETALL` scanning with `faiss.IndexHNSWFlat` (`M=32`, `efSearch=64`, inner product over L2-normalized 384-dim embeddings). Redis remains the durable key-value store for prompt/response payloads.
- **Fine-Grained Lookup Metrics:** Added `gateway_cache_lookup_seconds` histogram with sub-millisecond buckets (`0.0005s` to `0.25s`) to isolate semantic cache lookup latency.

## Tech Stack

- **Gateway:** Python 3.12, FastAPI, Uvicorn (Server-Sent Events streaming)
- **Semantic Cache:** `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu` (HNSW), NumPy, Redis
- **Rate Limiting:** Redis + Atomic Lua Scripting
- **Observability:** `prometheus-client`, Prometheus, Grafana
- **Load Testing:** `k6`
- **Infrastructure:** Docker Compose (Redis, Prometheus, Grafana)

## Benchmarks

### 1. Vector Search Scaling Benchmark (`benchmarks/bench_cache_scale.py`)

Measured across 200 queries on 384-dim L2-normalized synthetic embeddings (matching `all-MiniLM-L6-v2`):

| Dataset Size | Linear Scan Avg (v1 style) | FAISS HNSW Avg (v2) | Speedup | HNSW Build Time |
| :--- | :--- | :--- | :--- | :--- |
| **10,000 vectors** | **0.100 ms/query** | 0.366 ms/query | 0.27x | 0.624 s |
| **1,000,000 vectors** | 52.765 ms/query | **0.886 ms/query** | **59.55x** | 302.814 s |

*Key takeaway:* At 10K vectors (~15 MB), the contiguous matrix fits inside CPU cache, so BLAS-accelerated linear scanning outperforms HNSW's graph-traversal overhead. At 1M vectors, linear scan degrades to 52.765 ms/query while FAISS HNSW remains sub-millisecond (**0.886 ms/query**) — a **59.55x speedup** at the cost of a one-time index build.

### 2. Gateway Load Test (v1 Baseline — `benchmarks/load_test.js`)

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

### Observed Semantic Cache Behavior (Grafana)

- **Cold Burst (5 unrelated prompts):** Cache Hit Ratio dropped to **0%**, with `Miss (p95)` TTFT around **~0.88–0.90s** (embedding, lookup, simulated 400ms upstream delay, and store).
- **Warm Paraphrased Burst (5 rephrased prompts):** Cosine similarity exceeded the `0.85` threshold (e.g., `"How does consistent hashing work?"` matched `"Explain consistent hashing"` at **`0.954`**). Cache Hit Ratio jumped to **100%**, dropping `Hit (p95)` TTFT to **~0.02s**.

## Observability Dashboards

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

## Project Structure

```text
llm-gateway/
├── app/
│   ├── main.py              # FastAPI streaming proxy, rate-limit hook & Prometheus metrics
│   ├── cache.py             # FAISS HNSW + Redis + sentence-transformers semantic cache
│   └── rate_limit.py        # Atomic Redis Lua token-bucket rate limiter
├── benchmarks/
│   ├── load_test.js         # k6 load-testing script
│   └── bench_cache_scale.py # 10K vs 1M vector linear scan vs FAISS HNSW benchmark
├── docs/
│   ├── grafana-dashboard.png
│   └── grafana-v2.png
├── docker-compose.yml       # Redis, Prometheus, and Grafana stack
├── prometheus.yml           # Scrape config targeting the FastAPI gateway
└── README.md
```

## Quick Start

### 1. Start infrastructure (Redis, Prometheus, Grafana)
```bash
docker compose up -d
```

### 2. Install Python dependencies and run the gateway
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn redis prometheus-client sentence-transformers numpy faiss-cpu
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Health check:** `http://localhost:8000/health`
- **Raw metrics:** `http://localhost:8000/metrics`
- **Swagger UI:** `http://localhost:8000/docs`
- **Grafana:** `http://localhost:3000` (default `admin` / `admin`, Prometheus URL: `http://prometheus:9090`)

### 3. Test semantic cache hit/miss
```bash
# Cache MISS
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-a" \
  -d '{"messages":[{"role":"user","content":"Explain consistent hashing"}]}'

# Semantic Cache HIT (paraphrased)
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-a" \
  -d '{"messages":[{"role":"user","content":"How does consistent hashing work?"}]}'
```

### 4. Test Token-Bucket Rate Limiting (`429 Too Many Requests`)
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

### 5. Run the scaling & load benchmarks
```bash
# FAISS HNSW vs Linear Scan (1M vectors)
python benchmarks/bench_cache_scale.py

# k6 load test
cd benchmarks && k6 run load_test.js
```

## Roadmap (v3 Ideas)

- **Async Telemetry:** Offload request/token logging to Redpanda/Kafka
- **Live Upstream Routing:** Wire real OpenAI/Gemini/local Ollama endpoints behind the proxy with fallback routing
- **Persistent Vector Index:** Snapshot and reload the FAISS HNSW index from disk on startup
