# LLM Gateway (v1)

A lightweight, OpenAI-compatible streaming **LLM Gateway** featuring **semantic caching** (Redis + `sentence-transformers`), **Prometheus metrics**, **Grafana dashboards**, and **`k6` load-testing benchmarks**.

Instead of relying on exact-string cache keys, the gateway embeds incoming prompts locally using `all-MiniLM-L6-v2` (CPU) and computes cosine similarity against cached entries in Redis. Paraphrased prompts that exceed the similarity threshold (`0.85`) bypass the upstream LLM latency and stream back immediately.

## Architecture

```text
Client (curl / k6)
   │  POST /v1/chat/completions (SSE)
   ▼
FastAPI Gateway (Uvicorn)
   ├──► Semantic Cache (all-MiniLM-L6-v2 + Redis cosine similarity >= 0.85)
   │       ├── HIT  ──► Instant SSE stream from cache
   │       └── MISS ──► Simulated upstream LLM stream (400ms TTFT + 50ms/token)
   │                    ──► Store prompt, embedding & response in Redis
   └──► GET /metrics (Prometheus counters & histograms)
           │
           ▼
      Prometheus (5s scrape) ──► Grafana Dashboard
```

## Tech Stack

- **Gateway:** Python 3.12, FastAPI, Uvicorn (Server-Sent Events streaming)
- **Semantic Cache:** `sentence-transformers` (`all-MiniLM-L6-v2`), NumPy, Redis
- **Observability:** `prometheus-client`, Prometheus, Grafana
- **Load Testing:** `k6`
- **Infrastructure:** Docker Compose (Redis, Prometheus, Grafana)

## Benchmark Results (v1)

Tested locally with `k6` ramping up to **25 concurrent virtual users** over 50 seconds (`benchmarks/load_test.js`):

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

- **Cold Burst (5 unrelated prompts):** Cache Hit Ratio dropped to **0%**, with `Miss (p95)` TTFT around **~0.88–0.90s** (including embedding, Redis scan, simulated 400ms upstream delay, and store).
- **Warm Paraphrased Burst (5 rephrased prompts):** Cosine similarity exceeded the `0.85` threshold (e.g., `"How does consistent hashing work?"` matched `"Explain consistent hashing"` at **`0.954`**). Cache Hit Ratio jumped to **100%**, dropping `Hit (p95)` TTFT to **~0.02s**.

## Observability Dashboard

![Grafana Dashboard — Cache Hit Ratio and p95 TTFT Hit vs Miss](docs/grafana-dashboard.png)

*Save your Grafana screenshot to `docs/grafana-dashboard.png` to render it here.*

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

## Project Structure

```text
llm-gateway/
├── app/
│   ├── main.py            # FastAPI streaming proxy + Prometheus instrumentation
│   └── cache.py           # Redis + sentence-transformers semantic cache
├── benchmarks/
│   └── load_test.js       # k6 load-testing script (mixed unique + paraphrased prompts)
├── docker-compose.yml     # Redis, Prometheus, and Grafana stack
├── prometheus.yml         # Scrape config targeting the FastAPI gateway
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
pip install fastapi uvicorn redis prometheus-client sentence-transformers numpy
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
  -d '{"messages":[{"role":"user","content":"Explain consistent hashing"}]}'

# Semantic Cache HIT (paraphrased)
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"How does consistent hashing work?"}]}'
```

### 4. Run the `k6` load test
```bash
cd benchmarks
k6 run load_test.js
```

To benchmark from a cold cache, flush Redis first:
```bash
docker exec gateway-redis redis-cli FLUSHALL
```

## Roadmap (v2 Ideas)

- **Rate Limiting:** Redis-backed token-bucket rate limiting per API key / tenant
- **Vector Indexing:** Replace linear Redis hash scan (`hgetall`) with RediSearch / HNSW or FAISS for $O(\log N)$ lookup at large cache sizes
- **Async Telemetry:** Offload request/token logging to Redpanda/Kafka
- **Live Upstream Routing:** Wire real OpenAI/Gemini/local Ollama endpoints behind the proxy with fallback routing
