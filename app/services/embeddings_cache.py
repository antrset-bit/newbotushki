import hashlib, json
from pathlib import Path
import numpy as np

CACHE = Path(".cache/embeddings.jsonl")
CACHE.parent.mkdir(parents=True, exist_ok=True)

def _h(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()

def get_cached(text: str, compute_fn):
    key = _h(text)
    if CACHE.exists():
        with CACHE.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    k, v = line.rstrip("\n").split("\t", 1)
                    if k == key:
                        return np.array(json.loads(v), dtype="float32")
                except Exception:
                    continue
    vec = compute_fn(text)
    try:
        with CACHE.open("a", encoding="utf-8") as f:
            f.write(key + "\t" + json.dumps(vec.tolist(), ensure_ascii=False) + "\n")
    except Exception:
        pass
    return np.array(vec, dtype="float32")
