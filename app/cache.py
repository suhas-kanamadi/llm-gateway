import json
import faiss
import numpy as np
import redis
from sentence_transformers import SentenceTransformer

class SemanticCache:
    def __init__(
        self,
        redis_client: redis.Redis,
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = 0.85,
        hnsw_m: int = 32,
        ef_search: int = 64,
    ):
        self.redis = redis_client
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold
        self.dim = self.model.get_sentence_embedding_dimension()

        # Inner Product on L2-normalized vectors == Cosine Similarity
        self.index = faiss.IndexHNSWFlat(self.dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efSearch = ef_search
        self.id_counter = 0

    def embed(self, text: str) -> np.ndarray:
        vec = self.model.encode([text], normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)

    def lookup(self, prompt: str):
        if self.index.ntotal == 0:
            return None, 0.0, self.embed(prompt)

        vec = self.embed(prompt)
        scores, indices = self.index.search(vec, k=1)
        best_score = float(scores[0][0])
        best_id = int(indices[0][0])

        if best_id != -1 and best_score >= self.threshold:
            raw = self.redis.get(f"semantic_cache:item:{best_id}")
            if raw:
                return json.loads(raw), best_score, vec
        return None, best_score, vec

    def store(self, prompt: str, response: str, vec: np.ndarray):
        item_id = self.id_counter
        self.id_counter += 1
        self.index.add(vec)
        payload = json.dumps({"prompt": prompt, "response": response})
        self.redis.set(f"semantic_cache:item:{item_id}", payload)
