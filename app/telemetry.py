import json
import logging
import os
import time
from typing import Optional

from aiokafka import AIOKafkaProducer

logger = logging.getLogger("telemetry")

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:19092")
TOPIC = os.getenv("TELEMETRY_TOPIC", "llm-gateway-telemetry")

# Hypothetical production pricing ($ per 1K tokens) for cost-savings dashboards
PRICE_PER_1K_TOKENS = {
    "groq": 0.0002,
    "gemini": 0.00015,
    "ollama": 0.0,
    "cache": 0.0,
}


class TelemetryProducer:
    def __init__(self, bootstrap_servers: str = KAFKA_BOOTSTRAP, topic: str = TOPIC):
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self._producer: Optional[AIOKafkaProducer] = None

    async def start(self):
        self._producer = AIOKafkaProducer(
            bootstrap_servers=self.bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
        await self._producer.start()
        logger.info("Telemetry producer connected to %s (topic=%s)", self.bootstrap_servers, self.topic)

    async def stop(self):
        if self._producer:
            await self._producer.stop()

    async def emit(
        self,
        tenant: str,
        provider: str,
        cache_status: str,
        ttft_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        failover_used: bool = False,
    ):
        if not self._producer:
            return

        total_tokens = prompt_tokens + completion_tokens
        price_rate = PRICE_PER_1K_TOKENS.get(provider, 0.0)
        estimated_cost_usd = round((total_tokens / 1000.0) * price_rate, 6)

        event = {
            "timestamp": time.time(),
            "tenant": tenant,
            "provider": provider,
            "cache_status": cache_status,
            "ttft_ms": round(ttft_ms, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": estimated_cost_usd,
            "failover_used": failover_used,
        }

        try:
            # send() puts it in the async buffer and returns immediately without waiting for broker ack
            await self._producer.send(self.topic, value=event)
        except Exception as exc:
            logger.warning("Failed to emit telemetry event: %s", exc)
