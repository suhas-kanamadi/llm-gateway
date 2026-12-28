import json
import re
from typing import Set, Tuple

import faiss
import numpy as np
import redis
from sentence_transformers import SentenceTransformer

# Pairs of opposing action/intent terms that often share high embedding overlap
POLARITY_PAIRS = [
    (
        {"enable", "enabled", "activate", "allow", "permit", "grant"},
        {"disable", "disabled", "deactivate", "deny", "block", "revoke"},
    ),
    (
        {"create", "add", "insert", "install", "attach", "mount"},
        {"delete", "remove", "drop", "uninstall", "detach", "unmount"},
    ),
    (
        {"start", "open", "begin", "launch", "run", "resume"},
        {"stop", "close", "end", "kill", "terminate", "pause", "halt"},
    ),
    (
        {"increase", "raise", "upgrade", "expand", "lock"},
        {"decrease", "lower", "downgrade", "shrink", "unlock"},
    ),
    (
        {"encrypt", "compress", "encode", "serialize", "show"},
        {"decrypt", "decompress", "decode", "deserialize", "hide"},
    ),
]

NEGATION_PATTERN = re.compile(
    r"\b(not|n't|no|never|without|cannot|can't|dont|don't|doesnt|doesn't|wont|won't)\b"
)
TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def _extract_polarity(text: str) -> Tuple[Set[str], bool]:
    """Returns (normalized_words, has_negation)."""
    low = text.lower()
    words = set(TOKEN_PATTERN.findall(low))
    # Handle common two-word phrasal opposites
    if "turn on" in low or "switch on" in low:
        words.add("enable")
    if "turn off" in low or "switch off" in low:
        words.add("disable")
    if "scale up" in low:
        words.add("increase")
    if "scale down" in low:
        words.add("decrease")
    has_negation = bool(NEGATION_PATTERN.search(low))
    return words, has_negation


def has_polarity_conflict(query: str, cached_prompt: str) -> bool:
    """Returns True if query and cached_prompt express conflicting polarity or negation."""
    q_words, q_neg = _extract_polarity(query)
    c_words, c_neg = _extract_polarity(cached_prompt)

    # 1. Negation mismatch (e.g., "use Redis" vs "do not use Redis")
    if q_neg != c_neg:
        return True

    # 2. Direct antonym pair conflict (e.g., "enable X" vs "disable X")
    for pos_set, neg_set in POLARITY_PAIRS:
        q_pos, q_neg_term = bool(q_words & pos_set), bool(q_words & neg_set)
        c_pos, c_neg_term = bool(c_words & pos_set), bool(c_words & neg_set)
        if (q_pos and c_neg_term and not q_neg_term) or (
            q_neg_term and c_pos and not q_pos
        ):
            return True

    return False


class SemanticCache:
    def __init__(
        self,
        redis_client: redis.Redis,
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = 0.78,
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
                hit_data = json.loads(raw)
                # Reject high-similarity hits with conflicting polarity/negation
                if has_polarity_conflict(prompt, hit_data.get("prompt", "")):
                    return None, best_score, vec
                return hit_data, best_score, vec
        return None, best_score, vec

    def store(self, prompt: str, response: str, vec: np.ndarray):
        item_id = self.id_counter
        self.id_counter += 1
        self.index.add(vec)
        payload = json.dumps({"prompt": prompt, "response": response})
        self.redis.set(f"semantic_cache:item:{item_id}", payload)
