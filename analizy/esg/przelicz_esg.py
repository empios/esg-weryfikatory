"""Funkcje pomocnicze benchmarku: cache wyników NLI i przedziały Wilsona.

WERSJA PUBLICZNA. Zamrożony 12.11.2026 plik `przelicz_esg.py` zawiera też kod pierwszej wersji pracy
ESG, liczony na niepublicznych danych projektu (pilotaż i odpowiedzi systemu RAG). Ten kod nie jest
potrzebny do benchmarku na danych JuDDGES/pl-nsa i go tu nie ma. Funkcje poniżej są skopiowane
z oryginału bez zmian. Dlatego suma SHA-256 tego pliku nie zgadza się z `protokol_zamrozenie.json`;
oryginał można udostępnić do wglądu redakcji lub recenzentom (README, sekcja o sumach kontrolnych).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

Z = 1.959964

def wilson(k, n):
    if not n:
        return None
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def r4(x):
    return None if x is None else round(x, 4)


# ---------------------------------------------------------------- NLI z cache
class NLICache:
    def __init__(self, path: Path, nli_module):
        self.path = path
        self.N = nli_module
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.new = 0

    def __call__(self, premise: str, hypothesis: str) -> dict:
        key = hashlib.sha1((premise + "␞" + hypothesis).encode("utf-8")).hexdigest()
        if key not in self.data:
            r = self.N.nli_score(premise, hypothesis)
            self.data[key] = {"label": r.label.lower(), "score": r.score, "ent": r.prob_ent, "con": r.prob_con}
            self.new += 1
            if self.new % 500 == 0:
                self.save()
        return self.data[key]

    def save(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")


def is_sup(r, tau):
    return r["label"] == "entailment" and r["score"] >= tau


def is_con(r, tau):
    return r["label"] == "contradiction" and r["score"] >= tau


