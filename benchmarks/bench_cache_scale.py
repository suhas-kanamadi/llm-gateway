import time
import faiss
import numpy as np

DIM = 384
N_VECTORS = 1_000_000
N_QUERIES = 200

rng = np.random.default_rng(42)

# Synthetic L2-normalized vectors simulating all-MiniLM-L6-v2 embeddings
db_vecs = rng.standard_normal((N_VECTORS, DIM), dtype=np.float32)
faiss.normalize_L2(db_vecs)

queries = rng.standard_normal((N_QUERIES, DIM)).astype(np.float32)
faiss.normalize_L2(queries)

# 1. Baseline: Linear Brute-Force Scan (v1 style)
t0 = time.perf_counter()
for q in queries:
    scores = db_vecs @ q
    _ = int(np.argmax(scores))
linear_ms = ((time.perf_counter() - t0) / N_QUERIES) * 1000

# 2. FAISS HNSW Index (v2)
index = faiss.IndexHNSWFlat(DIM, 32, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = 64
index.hnsw.efSearch = 64

t_build = time.perf_counter()
index.add(db_vecs)
build_s = time.perf_counter() - t_build

t1 = time.perf_counter()
for q in queries:
    _, _ = index.search(q.reshape(1, -1), k=1)
hnsw_ms = ((time.perf_counter() - t1) / N_QUERIES) * 1000

print(f"Dataset: {N_VECTORS:,} vectors (dim={DIM}), {N_QUERIES} queries")
print(f"HNSW index build time:     {build_s:.3f} s")
print(f"Linear scan avg lookup:    {linear_ms:.3f} ms/query")
print(f"FAISS HNSW avg lookup:     {hnsw_ms:.3f} ms/query")
print(f"Speedup:                   {linear_ms / hnsw_ms:.2f}x")
