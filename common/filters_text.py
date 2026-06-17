"""
common/filters_text.py
----------------------
Simple text filters for SFT assembly:
  - normalize: fix toxigen-style b'...' byte literals, NFC, strip control chars, collapse ws
  - length bounds
  - exact dedup (normalized hash)
  - embedding near-dedup (model2vec static embeddings, CPU; chunked greedy cosine)
  - train<->eval leakage removal (exact + embedding)

Embedding backend: model2vec StaticModel (no torch, CPU). Lazy-loaded.
"""
from __future__ import annotations
import ast, hashlib, re, unicodedata
import numpy as np

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS = re.compile(r"[ \t]+")

def normalize(s) -> str:
    if s is None:
        return ""
    s = str(s)
    # toxigen etc. store python byte/str literals like  b'...'  or  "..."
    if (s[:2] in ("b'", 'b"')) and s[-1:] in ("'", '"'):
        try:
            v = ast.literal_eval(s)
            s = v.decode("utf-8", "ignore") if isinstance(v, bytes) else str(v)
        except Exception:
            pass
    s = unicodedata.normalize("NFC", s)
    s = _CTRL.sub("", s)
    s = _WS.sub(" ", s)
    return s.strip()

def length_ok(s: str, min_chars=3, max_chars=20000) -> bool:
    n = len(s)
    return min_chars <= n <= max_chars

def truncate(s: str, max_chars=8000) -> str:
    return s if len(s) <= max_chars else s[:max_chars]

def norm_hash(s: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", s.lower()).strip().encode()).hexdigest()


class ExactDeduper:
    def __init__(self):
        self.seen = set()
    def is_dup(self, s: str) -> bool:
        h = norm_hash(s)
        if h in self.seen:
            return True
        self.seen.add(h)
        return False


_MODEL = None
def _model():
    global _MODEL
    if _MODEL is None:
        from model2vec import StaticModel
        _MODEL = StaticModel.from_pretrained("minishlab/potion-base-8M")
    return _MODEL

def embed(texts, batch=2048) -> np.ndarray:
    m = _model()
    v = m.encode(list(texts), show_progress_bar=False)
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


def embedding_dedup(texts, threshold=0.95, chunk=1024):
    """Greedy near-dup removal. Returns boolean keep-mask (True = keep).
    Each item is compared (cosine) against ALL already-kept vectors, held as
    flushed blocks + a small current buffer (so small inputs dedup correctly)."""
    if len(texts) == 0:
        return np.zeros(0, dtype=bool)
    V = embed(texts)
    keep = np.ones(len(texts), dtype=bool)
    blocks = []          # list of (k, dim) np arrays of kept vectors
    cur = []             # recent kept vectors not yet stacked into a block
    for i in range(len(texts)):
        v = V[i]
        dup = False
        for b in blocks:
            if float((b @ v).max()) >= threshold:
                dup = True; break
        if not dup and cur:
            if float((np.stack(cur) @ v).max()) >= threshold:
                dup = True
        if dup:
            keep[i] = False
        else:
            cur.append(v)
            if len(cur) >= chunk:
                blocks.append(np.stack(cur)); cur = []
    return keep


class LeakageFilter:
    """Remove train items that duplicate (exact or near) any eval item."""
    def __init__(self, eval_texts, threshold=0.95):
        self.exact = set(norm_hash(normalize(t)) for t in eval_texts)
        self.threshold = threshold
        self.eval_vecs = embed([normalize(t) for t in eval_texts]) if len(eval_texts) else None
    def is_leak(self, s: str) -> bool:
        s = normalize(s)
        if norm_hash(s) in self.exact:
            return True
        if self.eval_vecs is not None and len(self.eval_vecs):
            v = embed([s])[0]
            if float((self.eval_vecs @ v).max()) >= self.threshold:
                return True
        return False
    def filter_batch(self, texts):
        """Vectorized: returns keep-mask for a list of train texts."""
        texts_n = [normalize(t) for t in texts]
        keep = np.array([norm_hash(t) not in self.exact for t in texts_n])
        if self.eval_vecs is not None and len(self.eval_vecs) and keep.any():
            V = embed(texts_n)                       # (n, d)
            # max sim of each train item to any eval item, in chunks over eval
            mx = np.zeros(len(texts_n), dtype=np.float32)
            ev = self.eval_vecs
            step = 4096
            for j in range(0, len(ev), step):
                mx = np.maximum(mx, (V @ ev[j:j+step].T).max(axis=1))
            keep &= mx < self.threshold
        return keep
