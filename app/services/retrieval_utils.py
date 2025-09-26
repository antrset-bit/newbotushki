import re
import numpy as np
from typing import List, Dict, Tuple

STOP = {"и","в","на","по","под","о","об","за","для","к","от","до","с","со","из","у","что","как","это","то","не","да","ли","же"}

def normalize(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[^\wёа-я0-9\- ]+", " ", t)
    return " ".join(w for w in t.split() if w not in STOP)

def minmax_scale(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    a = arr.astype("float32")
    mn, mx = float(np.min(a)), float(np.max(a))
    if mx - mn < 1e-9:
        return np.ones_like(a, dtype="float32")
    return (a - mn) / (mx - mn)

def fuse_scores(bm25_scores: np.ndarray, dense_scores: np.ndarray, w_bm25: float = 0.5) -> np.ndarray:
    b = minmax_scale(bm25_scores)
    d = minmax_scale(dense_scores)
    return w_bm25 * b + (1.0 - w_bm25) * d

def ensure_section_boost(score: float, meta: Dict) -> float:
    title = (meta.get("section_title") or "").lower()
    if any(x in title for x in ["оплата","стоимость","ответственность","форс-мажор","форс мажор"]):
        return score * 1.15
    return score

class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = docs
        self.doc_lens = np.array([len(d) for d in docs], dtype="float32")
        self.avgdl = float(np.mean(self.doc_lens)) if len(self.doc_lens) else 1.0
        self.df = {}
        for d in docs:
            for t in set(d):
                self.df[t] = self.df.get(t, 0) + 1
        self.N = len(docs)

    def idf(self, term: str) -> float:
        # smoothed idf
        n = self.df.get(term, 0)
        return np.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def score(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype="float32")
        for i, doc in enumerate(self.docs):
            if not doc:
                continue
            dl = self.doc_lens[i]
            tf = {}
            for t in doc:
                tf[t] = tf.get(t, 0) + 1
            s = 0.0
            for q in query_tokens:
                f = tf.get(q, 0)
                if f == 0:
                    continue
                idf = self.idf(q)
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += idf * (f * (self.k1 + 1) / denom)
            scores[i] = s
        return scores

def mmr_select(query_vec: np.ndarray, cand_vecs: List[np.ndarray], k: int = 8, lambda_: float = 0.7) -> List[int]:
    if not cand_vecs:
        return []
    # normalize
    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    cand = np.stack([c / (np.linalg.norm(c) + 1e-12) for c in cand_vecs])
    sim = cand @ q  # cosine similarity
    selected = []
    rest = list(range(len(cand_vecs)))
    while rest and len(selected) < k:
        if not selected:
            i = int(max(rest, key=lambda j: sim[j]))
        else:
            div = np.max(cand[rest] @ cand[selected].T, axis=1)
            i = rest[int(np.argmax(lambda_ * sim[rest] - (1 - lambda_) * div))]
        selected.append(i); rest.remove(i)
    return selected
