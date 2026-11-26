"""Czy da się mieć wzorzec bez anotacji eksperckiej? Dwa testy na 91 tezach.

A. Mutanty liczbowe sprawdzone automatycznie. Z mutantów N3 (przepis, termin, data, kwota) zostają te,
   w których zmieniony element (np. „art. 16”) nie występuje nigdzie w treści własnej sprawy. Żaden
   fragment nie może więc dosłownie potwierdzać zmienionej liczby i etykieta „niewsparte” wynika
   z konstrukcji, bez oceny człowieka.

B. Negatyw dopasowany leksykalnie (N2-lex). Dla każdej tezy bierzemy tę obcą sprawę, której fragment
   ma najwięcej wspólnych słów z tezą, zamiast sprawy losowej. Skrót „licz wspólne słowa” przestaje
   wtedy działać z założenia. Ryzyko: podobna sprawa może tezę naprawdę wspierać; raportujemy, ile
   takich par ma nakładanie co najmniej 0,9.

Wypisujemy wyłącznie liczby zbiorcze.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "humanizacja"))
from n3_mutacje import OPS, cluster_boot_rate, mutate_local  # noqa: E402
from pilot_weryfikatory import (HFNli, Lettuce, TAU, cache_key, lex_score, prefill, snapshot_name, stems,  # noqa: E402
                                summarize)
from przelicz_esg import NLICache, r4, wilson  # noqa: E402

NUMERIC = ("przepis", "termin", "data", "kwota")
MONTHS = "stycznia|lutego|marca|kwietnia|maja|czerwca|lipca|sierpnia|września|października|listopada|grudnia"


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def mutated_element_absent(op: str, mutant: str, case_text: str):
    """True, gdy zmieniony element nie występuje w sprawie; None, gdy nie umiemy go wskazać."""
    if op == "przepis":
        m = re.search(r"\b(art\.|§|ust\.|pkt)\s*(\d+)", mutant)
        if not m:
            return None
        pat = (r"\b" if m.group(1)[0].isalpha() else "") + re.escape(m.group(1)) + r"\s*" + m.group(2) + r"(?!\d)"
        return re.search(pat, case_text, flags=re.IGNORECASE) is None
    if op == "termin":
        m = re.search(r"\b(\d{1,3})\s+(dni|dnia|tygodni|miesięcy|miesiąca|lat)\b", mutant)
    elif op == "data":
        m = re.search(r"\b\d{1,2}[./]\d{1,2}[./]\d{4}\b", mutant) or re.search(r"\b\d{1,2} (?:%s) \d{4}" % MONTHS, mutant)
    else:
        m = re.search(r"(\d[\d \xa0]*\d|\d)(?:,\d{2})?\s*(?:zł|złotych|PLN|EUR|euro)\b", mutant)
    if not m:
        return None
    return squash(m.group(0)) not in squash(case_text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--dane", required=True, type=Path)
    ap.add_argument("--modele", type=Path, default=None)
    ap.add_argument("--wyniki", required=True, type=Path)
    ap.add_argument("--nli", action="append", default=[], metavar="NAZWA=FOLDER")
    ap.add_argument("--lettuce", action="append", default=[], metavar="NAZWA=FOLDER")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, str(a.repo))
    from eg import config

    config.DATA_DIR = str(a.dane)
    config.MODELS_DIR = str(a.modele or a.dane / "models")
    from eg import data as D, pipeline as PL

    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)

    recs = D.load_tezy()
    rows = [{"claim": r["claim"],
             "chunks": [c["text"] for c in PL._case_text_chunks(r["case_text"]) + PL._chunk_provision_list(r["provisions"])]}
            for r in recs]
    for r in rows:
        r["text"] = "\n".join(r["chunks"])
        r["stems"] = stems(r["claim"])

    # ---------- A: mutanty liczbowe z automatyczną walidacją ----------
    rng = random.Random(a.seed)
    numeric, counts = [], {op: [0, 0, 0] for op in NUMERIC}   # [wszystkie, zwalidowane, nie do wskazania]
    for i, r in enumerate(rows):
        for op in OPS:     # ta sama kolejność co w n3_mutacje, żeby losowania się zgadzały
            m = mutate_local(op, r["claim"], rng)
            if not (m and m != r["claim"]) or op not in NUMERIC:
                continue
            counts[op][0] += 1
            absent = mutated_element_absent(op, m, r["text"])
            if absent is None:
                counts[op][2] += 1
            elif absent:
                counts[op][1] += 1
                numeric.append({"i": i, "op": op, "text": m})
    log(f"A: mutanty liczbowe [wszystkie, zwalidowane, bez wskazania]: {counts}; zwalidowanych {len(numeric)}")

    # ---------- B: najbardziej podobna leksykalnie obca sprawa ----------
    own_lex = [[lex_score(c, r["stems"]) for c in r["chunks"]] for r in rows]
    near = []
    for i, r in enumerate(rows):
        best_j, best = None, -1.0
        for j, o in enumerate(rows):
            if j == i:
                continue
            v = max(lex_score(c, r["stems"]) for c in o["chunks"])
            if v > best:
                best_j, best = j, v
        r["near"], r["near_lex"] = rows[best_j]["chunks"], best
        near.append(best)
    dup = sum(v >= 0.9 for v in near)
    log(f"B: mediana nakładania: własna {r4(sorted(max(x) for x in own_lex)[len(rows) // 2])}, "
        f"najbliższa obca {r4(sorted(near)[len(rows) // 2])}; obce z nakładaniem >= 0,9: {dup}/{len(rows)}")

    pairs = [(c, r["claim"]) for r in rows for c in r["chunks"] + r["near"]]
    pairs += [(c, m["text"]) for m in numeric for c in rows[m["i"]]["chunks"]]

    scorers, meta = {}, {}
    for kind, specs in (("nli", a.nli), ("lettuce", a.lettuce)):
        for spec in specs:
            name, _, path = spec.partition("=")
            path = Path(path).expanduser()
            model = HFNli(path, config.NLI_MAX_LEN, a.device) if kind == "nli" else Lettuce(path, a.device)
            fname = "faza0_nli_cache.json" if name == "nli_2mil7" else f"pilot_nli_cache_{name}.json"
            scorers[name] = NLICache(a.wyniki / fname, model)
            meta[name] = snapshot_name(path)
            prefill(scorers[name], pairs, a.batch, log, name)

    def sup(x):
        return x["label"] == "entailment" and x["score"] >= TAU

    A, B = {}, []
    for name, nli in scorers.items():
        still = {}
        for m in numeric:
            r = rows[m["i"]]
            if any(sup(nli(c, r["claim"])) for c in r["chunks"]):
                still.setdefault(m["i"], []).append(int(any(sup(nli(c, m["text"])) for c in r["chunks"])))
        flat = [x for f in still.values() for x in f]
        A[name] = {"nadal_wsparte": sum(flat), "n": len(flat), "odsetek": r4(sum(flat) / len(flat)) if flat else None,
                   "CI_klastrowy": cluster_boot_rate(still, a.seed) if flat else None}
        own = [[nli(c, r["claim"]) for c in r["chunks"]] for r in rows]
        oth = [[nli(c, r["claim"]) for c in r["near"]] for r in rows]
        c_own, c_oth = sum(any(sup(x) for x in o) for o in own), sum(any(sup(x) for x in o) for o in oth)
        row = summarize(name, "maksimum", [max(x["ent"] for x in o) for o in own], [max(x["ent"] for x in o) for o in oth], a.seed)
        row.update({"tezy_wsparte_wlasna": c_own, "tezy_wsparte_najblizsza_obca": c_oth,
                    "wilson_obca": wilson(c_oth, len(rows))})
        B.append(row)
        nli.save()
    lex_row = summarize("leksykalny", "maksimum", [max(x) for x in own_lex], near, a.seed)
    lex_row.update({"tezy_wsparte_wlasna": None, "tezy_wsparte_najblizsza_obca": None})
    B.append(lex_row)

    R = {"run": {"date": time.strftime("%Y-%m-%d %H:%M"), "tau": TAU, "seed": a.seed, "device": a.device, "modele": meta},
         "A_mutanty_liczbowe": {"liczebnosci": counts, "zwalidowane": len(numeric), "wyniki": A},
         "B_najblizsza_obca": {"obce_z_nakladaniem_0.9": dup, "wyniki": B}}
    (a.wyniki / "gold_z_konstrukcji.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")

    md = [f"# Wzorzec z konstrukcji, bez anotacji eksperckiej ({R['run']['date']})", "",
          "## A. Mutanty liczbowe, których zmieniony element nie występuje w sprawie", "",
          "Liczebności [wszystkie, zwalidowane automatycznie, bez wskazania elementu]: "
          + ", ".join(f"{op} {v}" for op, v in counts.items()) + f". Razem zwalidowanych: {len(numeric)}.", "",
          "| Weryfikator | Mutant nadal wsparty | Odsetek (95% CI, bootstrap po tezach) |", "|---|---|---|"]
    md += [f"| {n} | {v['nadal_wsparte']}/{v['n']} | {v['odsetek']} {v['CI_klastrowy']} |" for n, v in A.items()]
    md += ["", "## B. Najbardziej podobna leksykalnie obca sprawa zamiast losowej", "",
           f"Obce sprawy z nakładaniem słów co najmniej 0,9 (możliwe sprawy bliźniacze): {dup}/{len(rows)}.", "",
           "| Weryfikator | Tezy wsparte, własna | Tezy wsparte, najbliższa obca | AUROC (95% CI) | Swoistość przy czułości 0,90 |",
           "|---|---|---|---|---|"]
    for t in sorted(B, key=lambda x: -x["AUROC"]):
        own_s = f"{t['tezy_wsparte_wlasna']}/{len(rows)}" if t["tezy_wsparte_wlasna"] is not None else "-"
        oth_s = f"{t['tezy_wsparte_najblizsza_obca']}/{len(rows)}" if t["tezy_wsparte_najblizsza_obca"] is not None else "-"
        md.append(f"| {t['weryfikator']} | {own_s} | {oth_s} | {t['AUROC']} [{t['AUROC_CI'][0]}; {t['AUROC_CI'][1]}] "
                  f"| {t['swoistosc_przy_czulosci_0.90']} |")
    (a.wyniki / "gold_z_konstrukcji.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    log("gotowe")


if __name__ == "__main__":
    main()
