# chunker.py — v2 (см. описание в начале файла)
# Сокращает число фрагментов и улучшает релевантность поиска.
# Полная документация — в комментарии ниже.
\"\"\"
Chunker v2 — меньше фрагментов, лучше поиск.

Что изменилось по умолчанию:
- Более крупные чанки: target=1600, min=900, max=2300, overlap=64.
- Заголовок всегда склеивается с ближайшим контентом (не остаётся одиночным).
- Списки стараемся держать целиком.
- Агрессивнее сливаем мелкие абзацы до min_size.
- Дедупликация по шинглам (5-словные), порог 0.97 — убирает почти-одинаковые куски.
- Мини-аннотация в конце чанка (1–2 предложения) помогает точности поиска.
\"\"\"

import re
from dataclasses import dataclass
from typing import List, Tuple, Optional

@dataclass
class ChunkingConfig:
    target_size: int = 1600
    min_size: int = 900
    max_size: int = 2300
    overlap: int = 64
    dedupe_threshold: float = 0.97
    keep_headings: bool = True
    join_bullets: bool = True
    fix_hyphenation: bool = True
    strip_inline_cruft: bool = True
    add_mini_summary: bool = True  # добавить 1–2 предложения в хвост чанка

_heading = re.compile(r"^(#{1,6}\s+|[A-ZА-ЯЁ][^\n]{0,60}\n[-=]{3,}\s*$)", re.M)
_bullet  = re.compile(r"^[ \t]*([\\-*•]|[0-9]+\\.)\\s+", re.M)

def _normalize(text: str, cfg: ChunkingConfig) -> str:
    t = text.replace(\"\\r\\n\", \"\\n\").replace(\"\\r\", \"\\n\")
    if cfg.fix_hyphenation:
        t = re.sub(r\"(\\w)-\\n(\\w)\", r\"\\1\\2\", t)
    t = re.sub(r\"[ \\t]+\", \" \", t)
    t = re.sub(r\"\\n{3,}\", \"\\n\\n\", t)
    if cfg.strip_inline_cruft:
        t = re.sub(r\"[\\u200B-\\u200D\\uFEFF]\", \"\", t)
    return t.strip()

def _sentences(paragraph: str) -> List[str]:
    parts = re.split(r\"(?<=[\\.\\?\\!;])\\s+(?=[A-ZА-ЯЁ0-9\\\"\\'\\(\\[])|(?<=\\n)\", paragraph)
    if len(parts) <= 1 and \". \" in paragraph:
        parts = paragraph.split(\". \")
        parts = [p + (\"\" if p.endswith(\".\") else \".\") for p in parts if p]
    return [p.strip() for p in parts if p and not p.isspace()]

def _paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r\"\\n\\s*\\n\", text) if p.strip()]

def _is_heading(block: str) -> bool:
    if _heading.search(block):
        return True
    lines = block.strip().split(\"\\n\")
    if len(lines) == 1 and 2 <= len(lines[0]) <= 80:
        line = lines[0]
        if sum(1 for c in line if c.isupper()) >= max(1, len(line)//5):
            return True
    return False

def _is_bullet_block(block: str) -> bool:
    return bool(_bullet.search(block))

def _shingles(text: str, k: int = 5) -> set:
    words = [w for w in re.findall(r\"\\w+\", text.lower()) if w]
    if len(words) < k:
        return set([\" \".join(words)]) if words else set()
    return set(\" \".join(words[i:i+k]) for i in range(0, len(words)-k+1))

def jaccard_shingles(a: str, b: str, k: int = 5) -> float:
    sa = _shingles(a, k); sb = _shingles(b, k)
    if not sa or not sb: return 0.0
    return len(sa & sb) / len(sa | sb)

def dedupe(chunks: List[str], threshold: float) -> List[str]:
    out: List[str] = []
    for c in chunks:
        if not any(jaccard_shingles(c, prev) >= threshold for prev in out):
            out.append(c)
    return out

def _mini_summary(text: str, max_sents: int = 2) -> str:
    sents = _sentences(text)
    if not sents: return \"\"
    if len(sents) <= max_sents: return \" \".join(sents)
    return (sents[0] + \" \" + sents[-1]).strip()

def chunk_text(text: str, cfg: Optional[ChunkingConfig] = None) -> List[str]:
    if cfg is None: cfg = ChunkingConfig()
    t = _normalize(text, cfg)
    paras = _paragraphs(t)

    blocks: List[Tuple[str, bool]] = [(p, _is_heading(p)) for p in paras]

    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0

    def flush():
        nonlocal buf, buf_len
        if not buf: return
        combined = \"\\n\\n\".join(buf).strip()
        if cfg.add_mini_summary:
            ann = _mini_summary(combined, 2)
            if ann: combined = combined + \"\\n\\n—\\n\" + ann
        chunks.append(combined)
        buf, buf_len = [], 0

    i = 0
    while i < len(blocks):
        text_i, is_head = blocks[i]

        if is_head and cfg.keep_headings:
            if i + 1 < len(blocks):
                nxt = blocks[i+1][0]
                candidate = text_i + \"\\n\\n\" + nxt
                if buf_len and buf_len + len(candidate) > cfg.max_size: flush()
                buf.append(candidate.strip()); buf_len += len(candidate)
                i += 2
            else:
                if buf_len and buf_len + len(text_i) > cfg.max_size: flush()
                buf.append(text_i.strip()); buf_len += len(text_i); i += 1

            while buf_len < cfg.min_size and i < len(blocks) and not blocks[i][1]:
                nxt = blocks[i][0]
                sep = \"\\n\" if _is_bullet_block(nxt) else \"\\n\\n\"
                addition = sep + nxt
                if buf_len + len(addition) <= cfg.max_size:
                    buf[-1] = (buf[-1] + addition).strip(); buf_len += len(addition); i += 1
                else:
                    break
            if buf_len >= cfg.target_size or buf_len >= cfg.max_size: flush()
            continue

        if cfg.join_bullets and _is_bullet_block(text_i):
            piece = text_i
        else:
            sents = _sentences(text_i)
            piece = \"\"
            for s in sents:
                tentative = (piece + \" \" + s).strip() if piece else s
                if len(tentative) <= cfg.target_size:
                    piece = tentative
                else:
                    if piece:
                        if buf_len and buf_len + len(piece) > cfg.max_size: flush()
                        buf.append(piece); buf_len += len(piece); piece = s
                    else:
                        piece = s

        if piece:
            if buf_len and buf_len + len(piece) > cfg.max_size: flush()
            buf.append(piece); buf_len += len(piece)

        while buf_len < cfg.min_size and i + 1 < len(blocks) and not blocks[i+1][1]:
            nxt = blocks[i+1][0]
            sep = \"\\n\" if _is_bullet_block(nxt) else \"\\n\\n\"
            addition = sep + nxt
            if buf_len + len(addition) <= cfg.max_size:
                buf[-1] = (buf[-1] + addition).strip(); buf_len += len(addition); i += 1
            else:
                break

        if buf_len >= cfg.target_size or buf_len >= cfg.max_size: flush()
        i += 1

    flush()

    if cfg.overlap and len(chunks) > 1:
        overlapped = [chunks[0]]
        for idx in range(1, len(chunks)):
            prev_tail = chunks[idx-1][-cfg.overlap:]
            overlapped.append((prev_tail + chunks[idx]).strip())
        chunks = overlapped

    if cfg.dedupe_threshold < 0.999:
        chunks = dedupe(chunks, cfg.dedupe_threshold)

    min_keep = max(120, cfg.min_size // 3)
    final = [c for c in chunks if len(c.strip()) >= min_keep]
    return final
