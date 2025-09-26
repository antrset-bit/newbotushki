from typing import List, Tuple, Dict

# Placeholder LLM reranker — replace `llm_rank` with real LLM call if available.
def llm_rerank(query: str, candidates: List[Tuple[str, float, Dict]], top_k: int = 10):
    # Identity rerank: returns as-is when no LLM is configured.
    # Keep the interface so you can plug in later.
    return sorted(candidates, key=lambda x: x[1], reverse=True)[:top_k]
