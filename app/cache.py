import json
import numpy as np
import redis
from sentence_transformers import SentenceTransformer

class SemanticCache:
    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379, threshold: float = 0.85):
        self.redis = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.threshold = threshold
        self.cache_key = "semantic_cache:entries"

    def _embed(self, text: str) -> np.ndarray:
        vec = self.model.encode(text, normalize_embeddings=True)
        return np.array(vec, dtype=np.float32)

    def lookup(self, prompt: str) -> tuple[str | None, float]:
        query_vec = self._embed(prompt)
        entries = self.redis.hgetall(self.cache_key)
        if not entries:
            return None, 0.0

        best_score = -1.0
        best_response = None

        for raw in entries.values():
            item = json.loads(raw)
            cached_vec = np.array(item["embedding"], dtype=np.float32)
            # Vectors are normalized, so dot product == cosine similarity
            score = float(np.dot(query_vec, cached_vec))
            if score > best_score:
                best_score = score
                best_response = item["response"]

        if best_score >= self.threshold:
            return best_response, best_score
        return None, best_score

    def store(self, prompt: str, response: str):
        vec = self._embed(prompt)
        payload = json.dumps({
            "prompt": prompt,
            "embedding": vec.tolist(),
            "response": response,
        })
        self.redis.hset(self.cache_key, prompt, payload)
