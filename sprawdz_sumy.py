"""Sprawdza pliki repozytorium z sumami SHA-256 zapisanymi przy zamrożeniu protokołu (12.11.2026 19:31).

Siedem z dziewięciu zamrożonych plików jest tu w wersji oryginalnej i ich sumy muszą się zgadzać.
Dwa pliki są w wersji publicznej, bez odwołań do niepublicznych danych pilotażu (opis w README),
więc ich sumy się nie zgadzają; oryginały można udostępnić do wglądu redakcji lub recenzentom.

Użycie (z katalogu głównego repozytorium): python sprawdz_sumy.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WERSJE_PUBLICZNE = {
    "protokol_benchmark.md": "jedno sformułowanie w linii 11 (źródło danych pilotażu)",
    "analizy/esg/przelicz_esg.py": "tylko funkcje pomocnicze używane przez benchmark",
}

zamr = json.loads((ROOT / "protokol_zamrozenie.json").read_text(encoding="utf-8"))
print(f"zamrożenie z {zamr['data']}, plików: {len(zamr['pliki'])}")
bledy = 0
for sciezka, suma in zamr["pliki"].items():
    teraz = hashlib.sha256((ROOT / sciezka).read_bytes()).hexdigest()
    if teraz == suma:
        print(f"  zgodna    {sciezka}")
    elif sciezka in WERSJE_PUBLICZNE:
        print(f"  publiczna {sciezka} ({WERSJE_PUBLICZNE[sciezka]})")
    else:
        print(f"  NIEZGODNA {sciezka}")
        bledy += 1
sys.exit(1 if bledy else 0)
