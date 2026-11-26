"""Podział tekstu na fragmenty, skopiowany dosłownie z narzędzia ESG (eg/graph.py, commit 1c8ef56)."""
from __future__ import annotations

from typing import List


def chunk_text(text: str, max_len: int = 600, overlap: int = 60) -> List[dict]:
    """Split text into consecutive, NON-overlapping groups of sentences.

    Sentences are appended until the group reaches ``max_len - overlap`` characters;
    ``overlap`` only lowers that threshold and does not create overlapping chunks.
    Sentences are joined without a space (``"".join``). Both behaviours are kept as they
    are because the published results were computed with them.
    """
    text = (text or "").strip()
    if not text:
        return []
    # split on sentence boundaries, then merge to reach ~max_len
    import re
    parts = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for p in parts:
        cur.append(p)
        cur_len += len(p)
        if cur_len >= max_len - overlap:
            chunks.append("".join(cur))
            cur = []
            cur_len = 0
    if cur:
        chunks.append("".join(cur))
    # dedupe identical
    seen = set()
    out: list[dict] = []
    for i, c in enumerate(chunks, start=1):
        c2 = c.strip()
        if not c2 or c2 in seen:
            continue
        seen.add(c2)
        out.append({"id": f"C{i}", "text": c2, "start": i, "end": len(chunks)})
    return out
