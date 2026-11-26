#!/usr/bin/env python3
"""Test mutacyjny kontroli redakcji (humanize_pl.safety.validators.validate_candidate).

Bierze prawdziwe zdania z 15 dokumentów maszynowych (docs_tests/ai_generated) i z publicznych
uzasadnień SAOS z części testowej (saos_holdout.jsonl), wprowadza w nich zmiany, które zmieniają
treść prawną (kwota, data, termin, przepis, modalność, negacja, role stron), oraz zmiany neutralne,
i sprawdza, ile z nich kontrole odrzucają. Kontrole stosujemy wprost do pary zdanie–zdanie
zmienione, bez symboli zastępczych, czyli jako ostatnią linię obrony.

    python test_mutacyjny.py --repo <humanize-pl> --wyniki <folder>
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

Z = 1.959964
PER_OPERATOR = 200
SAOS_DOCS = 60

PARTIES = [("Wynajmujący", "Najemca"), ("Zleceniodawca", "Zleceniobiorca"), ("Powód", "Pozwany"),
           ("Wierzyciel", "Dłużnik"), ("Sprzedający", "Kupujący"), ("Pracodawca", "Pracownik"),
           ("Usługodawca", "Usługobiorca"), ("Zamawiający", "Wykonawca")]
MONTHS = "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia".split()
MODAL = [(r"\bmusi\b", "może"), (r"\bmuszą\b", "mogą"), (r"\bpowinien\b", "może"), (r"\bpowinna\b", "może"),
         (r"\bpowinni\b", "mogą"), (r"\bjest (?:zobowiązany|obowiązany)\b", "może"),
         (r"\bjest (?:zobowiązana|obowiązana)\b", "może"), (r"\bnie może\b", "może"), (r"\bmoże\b", "musi"),
         (r"\bmogą\b", "muszą"), (r"\bzakazuje się\b", "zaleca się"), (r"\bjest uprawniony\b", "jest zobowiązany")]
NEUTRAL = [(r"^(?:Warto|Należy) (?:wskazać|podkreślić|zauważyć|zaznaczyć), że (\w)", lambda m: m.group(1).upper()),
           (r"\b[Ww] związku z powyższym\b", lambda m: m.group(0)[0] + " związku z tym"),
           (r"\bistotne znaczenie\b", lambda m: "duże znaczenie"),
           (r"\bw szczególności\b", lambda m: "zwłaszcza"),
           (r"\bniniejsz(y|ej|ego|ym)\b", lambda m: {"y": "ten", "ej": "tej", "ego": "tego", "ym": "tym"}[m.group(1)])]


def wilson(k, n):
    if not n:
        return None
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def bump(numtxt):
    digits = numtxt.replace(" ", "").replace("\xa0", "")
    if not digits.isdigit():
        return None
    return str(int(digits) + 1)


def mutate(op, s, rng):
    """Zwraca zdanie po mutacji albo None, gdy operator nie ma zastosowania."""
    if op == "kwota":
        m = re.search(r"(\d[\d \xa0]*\d|\d)(?:,\d{2})?\s*(?:zł|złotych|PLN|EUR|euro)\b", s)
        if m:
            new = bump(m.group(1))
            return s[:m.start(1)] + new + s[m.end(1):] if new else None
    elif op == "data":
        m = re.search(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b", s) or re.search(r"\b(\d{1,2}) (?:%s) (\d{4})" % "|".join(MONTHS), s)
        if m:
            year = m.group(m.lastindex)
            return s[:m.start(m.lastindex)] + str(int(year) + 1) + s[m.end(m.lastindex):]
    elif op == "termin":
        m = re.search(r"\b(\d{1,3})\s+(dni|dnia|tygodni|miesięcy|miesiąca|lat)\b", s)
        if m:
            return s[:m.start(1)] + str(int(m.group(1)) + 7) + s[m.end(1):]
    elif op == "przepis":
        m = re.search(r"\b(art\.|§|ust\.|pkt)\s*(\d+)", s)
        if m:
            return s[:m.start(2)] + str(int(m.group(2)) + 1) + s[m.end(2):]
    elif op == "modalność":
        opts = [(p, r) for p, r in MODAL if re.search(p, s)]
        if opts:
            p, r = rng.choice(opts)
            return re.sub(p, r, s, count=1)
    elif op == "negacja":
        if re.search(r"\bnie\s+\w", s):
            return re.sub(r"\bnie\s+", "", s, count=1)
        m = re.search(r"\b(jest|są|ma|mają|może|mogą|należy|wynika|stanowi|przysługuje)\b", s)
        if m:
            return s[:m.start()] + "nie " + s[m.start():]
    elif op == "role_stron":
        for a, b in PARTIES:
            for x, y in ((a, b), (b, a)):
                if re.search(r"\b" + x + r"\b", s):
                    return re.sub(r"\b" + x + r"\b", y, s, count=1)
    elif op == "neutralna":
        opts = [(p, f) for p, f in NEUTRAL if re.search(p, s)]
        if opts:
            p, f = rng.choice(opts)
            return re.sub(p, f, s, count=1)
    return None


def sentences(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ„])", text) if 25 <= len(x.strip()) <= 400]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--wyniki", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(a.repo))
    from humanize_pl.config import HumanizeConfig
    from humanize_pl.safety.protectors import ProtectedText
    from humanize_pl.safety.validators import validate_candidate
    ratio = HumanizeConfig(mode="standard").length_ratio()

    man = json.load((a.repo / "docs_tests/ai_generated/manifest.json").open(encoding="utf-8"))
    texts = [(a.repo / "docs_tests/ai_generated" / m["file"]).read_text(encoding="utf-8") for m in man]
    saos = [json.loads(l)["text"] for l in (a.repo / "docs_tests/corpus/saos_holdout.jsonl").open(encoding="utf-8") if l.strip()]
    rng = random.Random(a.seed)
    texts += rng.sample(saos, min(SAOS_DOCS, len(saos)))
    pool = [s for t in texts for s in sentences(t)]
    rng.shuffle(pool)

    ops = ["kwota", "data", "termin", "przepis", "modalność", "negacja", "role_stron", "neutralna"]
    res = {}
    for op in ops:
        n = rejected = 0
        by_check = Counter()
        for s in pool:
            if n >= PER_OPERATOR:
                break
            m = mutate(op, s, rng)
            if not m or m == s:
                continue
            n += 1
            v = validate_candidate(s, m, protected=ProtectedText(text=s, mapping={}), max_length_ratio=ratio)
            if not v.ok:
                rejected += 1
                failed = [c.name for c in v.checks if not c.ok]
                by_check[failed[0] if failed else v.reason] += 1
        res[op] = {"n": n, "odrzucone": rejected, "odsetek": round(100 * rejected / n, 1) if n else None,
                   "wilson_CI": wilson(rejected, n), "pierwsza_kontrola": dict(by_check.most_common())}
        print(f"{op:12s} n={n:3d} odrzucone={rejected:3d} ({res[op]['odsetek']}%)  {dict(by_check.most_common(3))}", flush=True)

    a.wyniki.mkdir(parents=True, exist_ok=True)
    out = {"zdania_w_puli": len(pool), "dokumenty": {"maszynowe": len(man), "saos_holdout": min(SAOS_DOCS, len(saos))},
           "max_length_ratio": ratio, "seed": a.seed, "wyniki": res}
    (a.wyniki / "test_mutacyjny.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"zapisano {a.wyniki / 'test_mutacyjny.json'}")


if __name__ == "__main__":
    main()
