"""Pilotaż N3: minimalne mutacje tez zestawione z własną sprawą.

Każdą z 91 tez zmieniamy jednym operatorem (jedno słowo albo jedna liczba) tak, żeby zmienił się sens
prawny, i sprawdzamy, czy weryfikator nadal znajduje dla niej wsparcie we fragmentach własnej sprawy.
Operatory kwota, data, termin, przepis, modalność, negacja, role_stron i neutralna pochodzą z
`humanizacja/test_mutacyjny.py`; antonim i zakres są zdefiniowane tutaj. Operator neutralna nie zmienia
sensu i służy za kontrolę: po nim wsparcie powinno zostać.

Wypisujemy wyłącznie liczby zbiorcze. Mutantów nie sprawdzał człowiek: część zmian może nie zmieniać
sensu albo dawać zdanie niegramatyczne, więc odsetki „nadal wsparte” są górnym oszacowaniem błędu.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics as st
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "humanizacja"))
from pilot_weryfikatory import (HFNli, Lettuce, TAU, auroc, cache_key, lex_score, prefill, snapshot_name,  # noqa: E402
                                stems)
from przelicz_esg import NLICache, r4, wilson  # noqa: E402
from test_mutacyjny import mutate  # noqa: E402

ANT = "dopuszczaln|zgodn|zasadn|uprawnion|ważn|skuteczn|możliw|istotn|prawidłow|właściw|konieczn|wystarczając"
ZAKRES = [(r"\bwyłącznie\b", "także"), (r"\bjedynie\b", "również"), (r"\btylko\b", "również"),
          (r"\bnie później niż\b", "nie wcześniej niż"), (r"\bco najmniej\b", "co najwyżej"),
          (r"\bniezależnie od\b", "w zależności od")]
OPS = ["przepis", "negacja", "modalność", "antonim", "zakres", "termin", "data", "kwota", "role_stron", "neutralna"]
BOOT = 2000


def mutate_local(op: str, s: str, rng: random.Random):
    if op == "antonim":
        m = re.search(r"\b[Nn]ie(%s)(\w*)" % ANT, s)
        if m:
            word = m.group(1) + m.group(2)
            return s[:m.start()] + (word.capitalize() if s[m.start()] == "N" else word) + s[m.end():]
        m = re.search(r"\b(%s)(\w*)" % ANT, s, flags=re.IGNORECASE)
        if m:
            word = m.group(0)
            return s[:m.start()] + ("Nie" + word.lower() if word[0].isupper() else "nie" + word) + s[m.end():]
        return None
    if op == "zakres":
        opts = [(p, r) for p, r in ZAKRES if re.search(p, s)]
        if opts:
            p, r = rng.choice(opts)
            return re.sub(p, r, s, count=1)
        return None
    return mutate(op, s, rng)


def cluster_boot_rate(flags_by_thesis: dict, seed: int):
    """95% CI odsetka z bootstrapu klastrowego po tezach; flags_by_thesis: {teza: [0/1, ...]}."""
    keys = list(flags_by_thesis)
    if not keys:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(BOOT):
        pick = [flags_by_thesis[rng.choice(keys)] for _ in keys]
        flat = [x for f in pick for x in f]
        vals.append(sum(flat) / len(flat))
    vals.sort()
    return [r4(vals[int(0.025 * BOOT)]), r4(vals[int(0.975 * BOOT) - 1])]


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

    rng = random.Random(a.seed)
    mutants = []
    for i, r in enumerate(rows):
        for op in OPS:
            m = mutate_local(op, r["claim"], rng)
            if m and m != r["claim"]:
                mutants.append({"i": i, "op": op, "text": m})
    n_op = {op: sum(m["op"] == op for m in mutants) for op in OPS}
    log(f"{len(rows)} tez, {len(mutants)} mutantów: {n_op}")
    pairs = [(c, r["claim"]) for r in rows for c in r["chunks"]]
    pairs += [(c, m["text"]) for m in mutants for c in rows[m["i"]]["chunks"]]

    scorers, meta = {}, {}
    for kind, specs in (("nli", a.nli), ("lettuce", a.lettuce)):
        for spec in specs:
            name, _, path = spec.partition("=")
            path = Path(path).expanduser()
            model = HFNli(path, config.NLI_MAX_LEN, a.device) if kind == "nli" else Lettuce(path, a.device)
            # model z pracy dzieli cache z fazą 0, żeby tezy oryginalne miały wyniki z przebiegu na CPU
            fname = "faza0_nli_cache.json" if name == "nli_2mil7" else f"pilot_nli_cache_{name}.json"
            scorers[name] = NLICache(a.wyniki / fname, model)
            meta[name] = snapshot_name(path)
            prefill(scorers[name], pairs, a.batch, log, name)

    def sup(x):
        return x["label"] == "entailment" and x["score"] >= TAU

    names = list(scorers) + ["leksykalny"]
    cells = {name: {} for name in names}
    for name in names:
        per_op = {op: {"orig": [], "mut": [], "still": {}, "n_orig_sup": 0} for op in OPS}
        for m in mutants:
            r = rows[m["i"]]
            if name == "leksykalny":
                s_o, s_m = stems(r["claim"]), stems(m["text"])
                o_max = max(lex_score(c, s_o) for c in r["chunks"])
                m_max = max(lex_score(c, s_m) for c in r["chunks"])
                o_sup = m_sup = None
            else:
                nli = scorers[name]
                o = [nli(c, r["claim"]) for c in r["chunks"]]
                mu = [nli(c, m["text"]) for c in r["chunks"]]
                o_max, m_max = max(x["ent"] for x in o), max(x["ent"] for x in mu)
                o_sup, m_sup = any(sup(x) for x in o), any(sup(x) for x in mu)
            d = per_op[m["op"]]
            d["orig"].append(o_max)
            d["mut"].append(m_max)
            if o_sup:
                d["n_orig_sup"] += 1
                d["still"].setdefault(m["i"], []).append(int(m_sup))
        for op, d in per_op.items():
            if not d["orig"]:
                continue
            flat = [x for f in d["still"].values() for x in f]
            cells[name][op] = {
                "n": len(d["orig"]), "oryginal_wsparty": d["n_orig_sup"] if name != "leksykalny" else None,
                "mutant_nadal_wsparty": sum(flat) if name != "leksykalny" else None,
                "AUROC_oryginal_vs_mutant": r4(auroc(d["orig"], d["mut"])),
                "mutant_nizszy": sum(mu < o for o, mu in zip(d["orig"], d["mut"])),
                "sr_spadek_wyniku": r4(st.mean(o - mu for o, mu in zip(d["orig"], d["mut"])))}
        # razem: wszystkie operatory zmieniające sens
        changing = [op for op in OPS if op != "neutralna"]
        still = {}
        orig_all, mut_all = [], []
        for op in changing:
            for k, v in per_op[op]["still"].items():
                still.setdefault(k, []).extend(v)
            orig_all += per_op[op]["orig"]
            mut_all += per_op[op]["mut"]
        flat = [x for f in still.values() for x in f]
        cells[name]["razem"] = {
            "n": len(orig_all), "oryginal_wsparty": len(flat) if name != "leksykalny" else None,
            "mutant_nadal_wsparty": sum(flat) if name != "leksykalny" else None,
            "odsetek_nadal_wspartych": r4(sum(flat) / len(flat)) if flat else None,
            "CI_klastrowy": cluster_boot_rate(still, a.seed) if flat else None,
            "AUROC_oryginal_vs_mutant": r4(auroc(orig_all, mut_all)),
            "mutant_nizszy": sum(mu < o for o, mu in zip(orig_all, mut_all))}
        if name != "leksykalny":
            scorers[name].save()
        log(f"{name}: policzone")

    R = {"run": {"date": time.strftime("%Y-%m-%d %H:%M"), "tau": TAU, "seed": a.seed, "device": a.device, "modele": meta},
         "mutanty_wg_operatora": n_op, "wyniki": cells}
    (a.wyniki / "n3_mutacje.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")

    shown = [op for op in OPS if n_op[op]] + ["razem"]
    md = [f"# Pilotaż N3: mutacje tez wobec własnej sprawy ({R['run']['date']})", "",
          "Modele: " + "; ".join(f"{k} = {v}" for k, v in meta.items()) + f". Urządzenie: {a.device}.", "",
          "Liczba mutantów: " + ", ".join(f"{op} {n_op[op]}" for op in OPS) + ".", "",
          "## Mutant nadal wsparty (reguła „co najmniej jeden fragment”)", "",
          "Mianownik: mutanty tez, które w oryginale były wsparte. Mniej znaczy lepiej; w wierszu „neutralna” więcej znaczy lepiej.", "",
          "| Operator | " + " | ".join(n for n in names if n != "leksykalny") + " |",
          "|---|" + "---|" * (len(names) - 1)]
    for op in shown:
        row = []
        for name in names:
            if name == "leksykalny":
                continue
            c = cells[name].get(op)
            row.append(f"{c['mutant_nadal_wsparty']}/{c['oryginal_wsparty']}" if c and c["oryginal_wsparty"] else "-")
        md.append(f"| {op} | " + " | ".join(row) + " |")
    md += ["", "Razem, odsetek z 95% CI (bootstrap klastrowy po tezach): " +
           "; ".join(f"{n} {cells[n]['razem']['odsetek_nadal_wspartych']} {cells[n]['razem']['CI_klastrowy']}"
                     for n in names if n != "leksykalny") + ".", "",
           "## Czy wynik spada po mutacji (bez progu)", "",
           "AUROC maksymalnego wyniku tezy oryginalnej wobec zmutowanej; 0,5 oznacza brak reakcji. W nawiasie: w ilu parach mutant ma wynik niższy.", "",
           "| Operator | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for op in shown:
        row = []
        for name in names:
            c = cells[name].get(op)
            row.append(f"{c['AUROC_oryginal_vs_mutant']} ({c['mutant_nizszy']}/{c['n']})" if c else "-")
        md.append(f"| {op} | " + " | ".join(row) + " |")
    md += ["", "Mutantów nie sprawdzał człowiek. Wyniki tez oryginalnych dla modelu z pracy pochodzą z przebiegu na CPU, "
               "mutantów z przebiegu wsadowego na wskazanym urządzeniu."]
    (a.wyniki / "n3_mutacje.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    log("gotowe")


if __name__ == "__main__":
    main()
