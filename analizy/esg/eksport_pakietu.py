"""Eksport części testowej do czytelnych plików (dodane 26.11.2026 przy publikacji repozytorium).

Odtwarza konstrukcję z `przebieg_koncowy.construct` (te same ziarna) i zapisuje:
  tezy_test.jsonl            teza, jej orzeczenie oraz orzeczenia par N1 i N2 (identyfikatory i sygnatury)
  tezy_zmienione_test.jsonl  tezy poziomu N3: operator, teza oryginalna i zmieniona
  n2b_oceny_test.jsonl       120 par N2b z ocenami obu oceniających (Claude, Bielik)
Sprawdza też, czy liczby zgadzają się z pracą (314 orzeczeń, 395 tez, 908 tez zmieniających sens, 120 par N2b).

Użycie (z katalogu głównego repozytorium):
  python analizy/esg/eksport_pakietu.py --zbior dane/juddges_pl_nsa/zbior_test2.jsonl --repo . --wyniki wyniki/esg/koncowy
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import n2b  # noqa: E402
from przebieg_koncowy import construct  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zbior", type=Path, required=True)
    ap.add_argument("--czesc", default="test")
    ap.add_argument("--repo", type=Path, required=True, help="katalog z pakietem eg (w repozytorium: katalog główny)")
    ap.add_argument("--wyniki", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    J, T, M, P = construct(a)
    W = a.wyniki
    norm = lambda s: " ".join(s.split())  # noqa: E731

    with open(W / "tezy_test.jsonl", "w", encoding="utf-8") as f:
        for ti, t in enumerate(T):
            j, j1, j2 = J[t["j"]], J[t["n1"]], J[t["n2"]]
            f.write(json.dumps({"teza_nr": ti, "orzeczenie_id": j["id"], "sygnatura": j["sygnatura"], "teza": t["claim"],
                                "n1_orzeczenie_id": j1["id"], "n1_sygnatura": j1["sygnatura"],
                                "n2_orzeczenie_id": j2["id"], "n2_sygnatura": j2["sygnatura"],
                                "fragmentow": len(j["chunks"])}, ensure_ascii=False) + "\n")
    with open(W / "tezy_zmienione_test.jsonl", "w", encoding="utf-8") as f:
        for m in M:
            f.write(json.dumps({"teza_nr": m["t"], "orzeczenie_id": J[T[m["t"]]["j"]]["id"], "operator": m["op"],
                                "teza": T[m["t"]]["claim"], "teza_zmieniona": m["text"]}, ensure_ascii=False) + "\n")

    labels, _ = n2b._labels(SimpleNamespace(wyniki=W, czesc=a.czesc))
    key = json.loads((W / "n2b_klucz3.json").read_text(encoding="utf-8"))
    bielik = json.loads((W / "sedzia_bielik11b.json").read_text(encoding="utf-8")).get("n2b", {})
    by_pair = {(k["t"], norm(k["teza"])): bielik.get(i, {}).get("ocena") for i, k in key.items() if k["typ"] == "n2b"}
    lab = Counter()
    with open(W / "n2b_oceny_test.jsonl", "w", encoding="utf-8") as f:
        for p in P:
            k = (p["t_n2b"], norm(p["text"]))
            claude, uwaga = labels.get(k, (None, ""))
            lab[claude] += 1
            f.write(json.dumps({"teza_nr": p["t"], "orzeczenie_id": J[T[p["t"]]["j"]]["id"], "sygnatura": J[T[p["t"]]["j"]]["sygnatura"],
                                "teza_wlasna": T[p["t"]]["claim"], "teza_obca": p["text"], "nakladanie_slow": p["lex"],
                                "ocena_claude": claude, "uwaga_claude": uwaga, "ocena_bielik": by_pair.get(k)}, ensure_ascii=False) + "\n")

    changing = sum(m["op"] != "neutralna" for m in M)
    got = {"orzeczenia": len(J), "tezy": len(T), "tezy_zmienione_zmieniajace_sens": changing, "pary_n2b": len(P), "oceny_n2b": dict(lab)}
    want = {"orzeczenia": 314, "tezy": 395, "tezy_zmienione_zmieniajace_sens": 908, "pary_n2b": 120}
    print(json.dumps(got, ensure_ascii=False))
    bad = {k: (got[k], v) for k, v in want.items() if got[k] != v}
    print("zgodne z pracą" if not bad else f"NIEZGODNE: {bad}")


if __name__ == "__main__":
    main()
