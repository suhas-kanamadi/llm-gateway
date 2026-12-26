import asyncio
import json
import logging
import os

from aiokafka import AIOKafkaConsumer
from prometheus_client import Counter, start_http_server

logging.basicConfig(level=logging.INFO, format="%(asctime)s [worker] %(message)s")
logger = logging.getLogger("worker")

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:19092")
TOPIC = os.getenv("TELEMETRY_TOPIC", "llm-gateway-telemetry")
METRICS_PORT = int(os.getenv("WORKER_METRICS_PORT", "8001"))

TOKENS_TOTAL = Counter(
    "gateway_worker_tokens_total",
    "Total tokens processed asynchronously via Redpanda",
    ["tenant", "provider", "cache_status"],
)
COST_USD_TOTAL = Counter(
    "gateway_worker_cost_usd_total",
    "Estimated upstream cost in USD processed asynchronously",
    ["tenant", "provider"],
)
EVENTS_TOTAL = Counter(
    "gateway_worker_events_total",
    "Total telemetry events consumed from Redpanda",
    ["provider", "cache_status"],
)


async def consume():
    start_http_server(METRICS_PORT)
    logger.info("Worker Prometheus metrics exposed on :%d/metrics", METRICS_PORT)

    consumer = AIOKafkaConsumer(
        TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP,
        group_id="telemetry-metrics-worker",
        auto_offset_reset="earliest",
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
    )
    await consumer.start()
    logger.info("Consuming from %s on %s", TOPIC, KAFKA_BOOTSTRAP)

    try:
        async for msg in consumer:
            ev = msg.value
            tenant = ev.get("tenant", "unknown")
            provider = ev.get("provider", "unknown")
            cache_status = ev.get("cache_status", "unknown")
            tokens = ev.get("total_tokens", 0)
            cost = ev.get("estimated_cost_usd", 0.0)

            TOKENS_TOTAL.labels(tenant=tenant, provider=provider, cache_status=cache_status).inc(tokens)
            COST_USD_TOTAL.labels(tenant=tenant, provider=provider).inc(cost)
            EVENTS_TOTAL.labels(provider=provider, cache_status=cache_status).inc()

            logger.info(
                "tenant=%s provider=%s cache=%s ttft=%.2fms tokens=%d cost=$%.6f failover=%s",
                tenant,
                provider,
                cache_status,
                ev.get("ttft_ms", 0.0),
                tokens,
                cost,
                ev.get("failover_used", False),
            )
    finally:
        await consumer.stop()


if __name__ == "__main__":
    asyncio.run(consume())
