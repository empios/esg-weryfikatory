"""Ślepa ocena próby etykiet benchmarku v1 (zbiór publiczny JuDDGES/pl-nsa).

Etykiety benchmarku wynikają z konstrukcji. Ten skrypt losuje próbę pozycji (oryginalne tezy, mutanty
językowe, mutanty neutralne, mutanty liczbowe, pary N2) i zapisuje je wymieszane, bez typu i bez wyników
weryfikatorów: oceniający widzi tylko dwa fragmenty orzeczenia i tezę. Po ocenie krok `podsumuj` łączy
oceny z kluczem.

Fragmenty: dwa fragmenty orzeczenia o największym udziale rdzeni ORYGINALNEJ tezy (dla mutanta te same
co dla oryginału; dla N2 dwa najlepsze fragmenty obcego orzeczenia). Ocena dotyczy więc tych dwóch
fragmentów, nie całego orzeczenia.

Kroki:
  losuj    -> ocena_proba.txt (do czytania), ocena_klucz.json (nie otwierać przed końcem oceny)
  podsumuj -> ocena_proby.md/.json na podstawie ocena_etykiety.tsv

Format ocen (TSV): id, wsparcie (T = wsparta, N = niewsparta, C = częściowo lub nie da się rozstrzygnąć),
forma (ok / zla: teza niegramatyczna lub bez sensu), uwaga.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "humanizacja"))

LANG_OPS = ("negacja", "antonim", "modalność", "zakres")
NUM_OPS = ("przepis", "termin", "data", "kwota")


def build(a):
    """Odtwarza tezy, N2 i mutanty dokładnie tak jak benchmark_v1.py (to samo ziarno)."""
    from gold_z_konstrukcji import mutated_element_absent
    from n3_mutacje import OPS, mutate_local
    from pilot_weryfikatory import stems

    sys.path.insert(0, str(a.repo))
    from eg import pipeline as PL

    J = [json.loads(line) for line in open(a.zbior, encoding="utf-8")]
    for j in J:
        j["chunks"] = [c["text"] for c in PL._case_text_chunks(j["tekst"])]
        j["cstems"] = [stems(c) for c in j["chunks"]]
    T = [{"j": ji, "claim": th, "stems": stems(th)} for ji, j in enumerate(J) for th in j["tezy"]]

    def lex_max(t, ji):
        s = t["stems"]
        return max((len(s & cs) / len(s) for cs in J[ji]["cstems"]), default=0.0) if s else 0.0

    by_split = {s: [i for i, j in enumerate(J) if j["czesc"] == s] for s in ("dev", "test")}
    rng = random.Random(a.seed)
    for t in T:
        others = [i for i in by_split[J[t["j"]]["czesc"]] if i != t["j"]]
        t["n1"] = rng.choice(others)
        t["n2"] = max(others, key=lambda i: lex_max(t, i))
    rngm = random.Random(a.seed)
    M = []
    for ti, t in enumerate(T):
        for op in OPS:
            m = mutate_local(op, t["claim"], rngm)
            if m and m != t["claim"]:
                num = op in NUM_OPS and mutated_element_absent(op, m, J[t["j"]]["tekst"]) is True
                M.append({"t": ti, "op": op, "text": m, "num": num})
    return J, T, M


def top_chunks(J, ji, s, k=2):
    order = sorted(range(len(J[ji]["chunks"])), key=lambda c: -(len(s & J[ji]["cstems"][c]) / len(s) if s else 0.0))[:k]
    return [J[ji]["chunks"][c] for c in sorted(order)]


def step_sample(a):
    J, T, M = build(a)
    rng = random.Random(a.seed_proby)
    items = []

    def add(kind, op, ti, text, ji):
        items.append({"typ": kind, "op": op, "t": ti, "czesc": J[T[ti]["j"]]["czesc"], "teza": text,
                      "fragmenty": top_chunks(J, ji, T[ti]["stems"])})

    for op in LANG_OPS:
        pool = [m for m in M if m["op"] == op]
        for m in rng.sample(pool, min(a.na_operator, len(pool))):
            add("mutant_jezykowy", op, m["t"], m["text"], T[m["t"]]["j"])
    for m in [m for m in M if m["op"] == "neutralna"]:
        add("mutant_neutralny", "neutralna", m["t"], m["text"], T[m["t"]]["j"])
    pool = [m for m in M if m["num"]]
    for m in rng.sample(pool, min(a.liczbowe, len(pool))):
        add("mutant_liczbowy", m["op"], m["t"], m["text"], T[m["t"]]["j"])
    for ti in rng.sample(range(len(T)), a.oryginaly):
        add("oryginal", "", ti, T[ti]["claim"], T[ti]["j"])
    for ti in rng.sample(range(len(T)), a.n2):
        add("n2", "", ti, T[ti]["claim"], T[ti]["n2"])

    rng.shuffle(items)
    key, lines = {}, []
    for k, it in enumerate(items, 1):
        iid = f"{k:03d}"
        key[iid] = {x: it[x] for x in ("typ", "op", "t", "czesc")}
        lines.append(f"### {iid}")
        lines += [f"F{n}: {' '.join(f.split())}" for n, f in enumerate(it["fragmenty"], 1)]
        lines.append(f"TEZA: {' '.join(it['teza'].split())}")
        lines.append("")
    (a.wyniki / "ocena_proba.txt").write_text("\n".join(lines), encoding="utf-8")
    (a.wyniki / "ocena_klucz.json").write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
    n_chars = sum(len(line) for line in lines)
    print(f"pozycji {len(items)}; znaków {n_chars}; wierszy {len(lines)}")


def step_summary(a):
    key = json.loads((a.wyniki / "ocena_klucz.json").read_text(encoding="utf-8"))
    lab = {}
    for line in (a.wyniki / "ocena_etykiety.tsv").read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 3 and p[0] in key:
            lab[p[0]] = {"wsparcie": p[1].strip(), "forma": p[2].strip(), "uwaga": p[3].strip() if len(p) > 3 else ""}
    missing = sorted(set(key) - set(lab))
    groups = defaultdict(list)
    for iid, k in key.items():
        if iid in lab:
            groups[(k["typ"], k["op"])].append(lab[iid])
            groups[(k["typ"], "razem")].append(lab[iid])
    expected = {"oryginal": "T", "mutant_neutralny": "T", "mutant_jezykowy": "N", "mutant_liczbowy": "N", "n2": "N"}
    rows, out = [], {"brak_ocen": missing, "grupy": {}}
    for (typ, op), xs in sorted(groups.items()):
        c = Counter(x["wsparcie"] for x in xs)
        bad = sum(x["forma"] != "ok" for x in xs)
        ok = c[expected[typ]]
        ok_form = sum(x["wsparcie"] == expected[typ] and x["forma"] == "ok" for x in xs)
        out["grupy"][f"{typ}/{op}"] = {"n": len(xs), "T": c["T"], "N": c["N"], "C": c["C"], "zla_forma": bad,
                                       "zgodne_z_konstrukcja": ok, "zgodne_i_poprawna_forma": ok_form}
        rows.append(f"| {typ} | {op or '-'} | {len(xs)} | {c['T']} | {c['N']} | {c['C']} | {bad} | {ok}/{len(xs)} | {ok_form}/{len(xs)} |")
    md = [f"# Ślepa ocena próby etykiet benchmarku v1 ({time.strftime('%Y-%m-%d %H:%M')})", "",
          "Oceniający: model językowy (Claude), jedna ocena na pozycję, bez wglądu w typ pozycji i wyniki weryfikatorów. "
          "To nie jest ocena ludzka. Ocena dotyczy dwóch fragmentów orzeczenia o największym nakładaniu z tezą, nie całego orzeczenia.", "",
          "T = wsparta, N = niewsparta, C = częściowo lub nierozstrzygalne. Etykieta z konstrukcji: oryginał i mutant neutralny T, pozostałe N.", "",
          "| Typ | Operator | n | T | N | C | Zła forma | Zgodne z konstrukcją | Zgodne i poprawna forma |", "|---|---|---|---|---|---|---|---|---|", *rows, ""]
    if missing:
        md.append(f"Brak ocen dla {len(missing)} pozycji.")
    (a.wyniki / "ocena_proby.md").write_text("\n".join(md), encoding="utf-8")
    (a.wyniki / "ocena_proby.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md))


def step_numeric(a):
    """Ostrzejsze sprawdzenie mutantów liczbowych: element faktycznie zmieniony, oryginał obecny w orzeczeniu, mutant nieobecny."""
    import re

    from gold_z_konstrukcji import MONTHS, squash

    pats = {"przepis": r"\b(?:art\.|§|ust\.|pkt)\s*\d+",
            "data": r"\b\d{1,2}[./]\d{1,2}[./]\d{4}\b|\b\d{1,2} (?:%s) \d{4}" % MONTHS,
            "termin": r"\b\d{1,3}\s+(?:dni|dnia|tygodni|miesięcy|miesiąca|lat)\b",
            "kwota": r"(?:\d[\d \xa0]*\d|\d)(?:,\d{2})?\s*(?:zł|złotych|PLN|EUR|euro)\b"}
    J, T, M = build(a)
    out = defaultdict(Counter)
    for m in M:
        if not m["num"]:
            continue
        op, text = m["op"], squash(J[T[m["t"]]["j"]]["tekst"])
        o, n = (re.findall(pats[op], s) for s in (T[m["t"]]["claim"], m["text"]))
        diff = [(x, y) for x, y in zip(o, n) if x != y] if len(o) == len(n) else []
        c = out[op]
        c["sprawdzone automatycznie"] += 1
        if len(diff) != 1:
            c["nie da się wskazać zmienionego elementu"] += 1
            continue
        x, y = (squash(s) for s in diff[0])
        end = r"(?!\d)" if op == "przepis" else ""
        orig_in = re.search(re.escape(x) + end, text, flags=re.IGNORECASE) is not None
        mut_in = re.search(re.escape(y) + end, text, flags=re.IGNORECASE) is not None
        c["oryginał obecny, mutant nieobecny"] += orig_in and not mut_in
        c["oryginału też nie ma w orzeczeniu"] += (not orig_in) and not mut_in
        c["mutant obecny w orzeczeniu"] += mut_in
    for op, c in out.items():
        print(op, dict(c))
    (a.wyniki / "ocena_liczbowe.json").write_text(json.dumps({k: dict(v) for k, v in out.items()}, ensure_ascii=False, indent=1), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("krok", choices=["losuj", "podsumuj", "liczbowe"])
    ap.add_argument("--zbior", type=Path)
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--wyniki", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42, help="ziarno konstrukcji, to samo co w benchmark_v1.py")
    ap.add_argument("--seed-proby", type=int, default=7)
    ap.add_argument("--na-operator", type=int, default=20)
    ap.add_argument("--liczbowe", type=int, default=15)
    ap.add_argument("--oryginaly", type=int, default=25)
    ap.add_argument("--n2", type=int, default=50)
    a = ap.parse_args(argv)
    if a.krok == "losuj":
        step_sample(a)
    elif a.krok == "liczbowe":
        step_numeric(a)
    else:
        step_summary(a)


if __name__ == "__main__":
    main()
