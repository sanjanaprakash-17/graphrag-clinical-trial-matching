"""Text-based retrievers: BM25, dense chunked retrieval and fusion."""
from __future__ import annotations

import os
import re
from collections import defaultdict

# Avoid a TensorFlow/Keras 3 clash inside transformers; this project only uses PyTorch.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be but by for from has have he her his i in is it its of on or she that the "
    "their there they this to was were will with who which patient year old man woman presents".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    """Okapi BM25 over trial text (k1=1.2, b=0.75), sparse inverted index."""

    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.ids, self.k1, self.b = ids, k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, text in enumerate(texts):
            toks = tokenize(text)
            lengths.append(len(toks))
            tf: dict[str, int] = defaultdict(int)
            for t in toks:
                tf[t] += 1
            for t, c in tf.items():
                self.postings[t].append((i, c))
        self.dl = np.array(lengths, dtype=np.float32)
        self.avgdl = float(self.dl.mean())
        self.n = len(ids)

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        scores = np.zeros(self.n, dtype=np.float32)
        for t in set(tokenize(query)):
            post = self.postings.get(t)
            if not post:
                continue
            df = len(post)
            idf = np.log(1 + (self.n - df + 0.5) / (df + 0.5))
            idx = np.fromiter((p[0] for p in post), dtype=np.int64, count=df)
            tf = np.fromiter((p[1] for p in post), dtype=np.float32, count=df)
            denom = tf + self.k1 * (1 - self.b + self.b * self.dl[idx] / self.avgdl)
            scores[idx] += idf * tf * (self.k1 + 1) / denom
        top = np.argpartition(-scores, min(k, self.n - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.ids[i], float(scores[i])) for i in top]


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    return [" ".join(words[i : i + size]) for i in range(0, len(words) - overlap, step)]


class DenseIndex:
    """Chunked dense retrieval. A trial's score is the max cosine similarity over its chunks."""

    def __init__(self, model_name: str, cache_dir: Path, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = 256
        self.cache_dir = Path(cache_dir)
        self.emb: np.ndarray | None = None
        self.chunk_trial: list[str] = []
        self.chunk_text: list[str] = []

    def build(self, ids: list[str], texts: list[str], size: int, overlap: int, batch: int = 128):
        emb_path = self.cache_dir / "dense_emb.npy"
        meta_path = self.cache_dir / "dense_chunks.npy"
        self.chunk_trial, self.chunk_text = [], []
        for nid, text in zip(ids, texts):
            for c in chunk_words(text, size, overlap):
                self.chunk_trial.append(nid)
                self.chunk_text.append(c)
        if emb_path.exists() and meta_path.exists():
            cached = np.load(meta_path, allow_pickle=True)
            if len(cached) == len(self.chunk_trial):
                self.emb = np.load(emb_path)
                return
        self.emb = self.model.encode(
            self.chunk_text, batch_size=batch, normalize_embeddings=True,
            show_progress_bar=True, convert_to_numpy=True,
        ).astype(np.float16)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, self.emb)
        np.save(meta_path, np.array(self.chunk_trial, dtype=object), allow_pickle=True)

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        sims = self.emb.astype(np.float32) @ q.astype(np.float32)
        best: dict[str, float] = {}
        order = np.argsort(-sims)[: k * 20]
        for i in order:
            t = self.chunk_trial[i]
            if t not in best:
                best[t] = float(sims[i])
                if len(best) >= k:
                    break
        return sorted(best.items(), key=lambda x: -x[1])


def rrf(ranked_lists: list[list[str]], weights: list[float] | None = None, k: int = 60) -> list[tuple[str, float]]:
    """Weighted Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d))."""
    weights = weights or [1.0] * len(ranked_lists)
    scores: dict[str, float] = defaultdict(float)
    for w, lst in zip(weights, ranked_lists):
        for rank, d in enumerate(lst, start=1):
            scores[d] += w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])
