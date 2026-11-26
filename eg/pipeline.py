"""Fragmenty uzasadnienia tak jak w kroku K2 narzędzia ESG (eg/pipeline.py, commit 1c8ef56)."""
from __future__ import annotations

from typing import List

from eg.graph import chunk_text


def _case_text_chunks(text: str, start: int = 1) -> List[dict]:
    out = []
    cid = start
    for c in chunk_text(text, max_len=700):
        d = dict(c)
        d["id"] = f"C{cid}"
        d["source"] = "case_text"
        d["is_gold"] = False
        out.append(d)
        cid += 1
    return out
