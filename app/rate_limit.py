import time
from typing import Tuple
import redis

# Atomic token-bucket Lua script
# KEYS[1] = bucket key (e.g., "rate_limit:api_key_123")
# ARGV[1] = capacity (max burst tokens)
# ARGV[2] = refill_rate (tokens per second)
# ARGV[3] = now (current unix timestamp in seconds)
# ARGV[4] = requested (tokens to consume, usually 1)
TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])

local bucket = redis.call('HMGET', key, 'tokens', 'last_refill')
local tokens = tonumber(bucket[1])
local last_refill = tonumber(bucket[2])

if tokens == nil then
    tokens = capacity
    last_refill = now
end

local elapsed = math.max(0, now - last_refill)
local refilled = elapsed * refill_rate
tokens = math.min(capacity, tokens + refilled)

local allowed = 0
local retry_after = 0

if tokens >= requested then
    tokens = tokens - requested
    allowed = 1
else
    retry_after = (requested - tokens) / refill_rate
end

redis.call('HMSET', key, 'tokens', tokens, 'last_refill', now)
redis.call('EXPIRE', key, math.ceil(capacity / refill_rate) * 2)

return {allowed, tokens, retry_after}
"""


class TokenBucketRateLimiter:
    def __init__(
        self,
        redis_client: redis.Redis,
        capacity: int = 20,
        refill_rate: float = 10.0,
    ):
        self.redis = redis_client
        self.capacity = capacity
        self.refill_rate = refill_rate
        self._script = self.redis.register_script(TOKEN_BUCKET_LUA)

    def check(self, key: str, cost: int = 1) -> Tuple[bool, float, float]:
        """Returns (allowed, remaining_tokens, retry_after_seconds)."""
        now = time.time()
        allowed, remaining, retry_after = self._script(
            keys=[f"rate_limit:{key}"],
            args=[self.capacity, self.refill_rate, now, cost],
        )
        return bool(allowed), float(remaining), float(retry_after)
