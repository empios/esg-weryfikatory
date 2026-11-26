"""Minimalny wycinek pakietu `eg` (narzędzie Evidence Support Graph), potrzebny do odtworzenia benchmarku.

Zawiera tylko to, czego używają skrypty z `analizy/esg`: podział uzasadnienia na fragmenty
(`pipeline._case_text_chunks`, `graph.chunk_text`, skopiowane dosłownie z repozytorium narzędzia,
commit 1c8ef56) oraz stałe z `config`. Atomizacja, graf i krok K3 nie są tu potrzebne.
"""
