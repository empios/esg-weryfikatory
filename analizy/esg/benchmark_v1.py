"""Benchmark v1: weryfikatory wsparcia twierdzeń na tezach orzeczeń NSA i WSA (pula z JuDDGES/pl-nsa).

Krok `buduj` (wymaga pyarrow): losuje warstwowo orzeczenia z puli (sąd x okres), dzieli je na dev i test,
rozdziela pola z kilkoma tezami i zapisuje `zbior_v1.jsonl`.

Krok `licz`: dla każdej tezy liczy wynik wsparcia wobec fragmentów
  własnego orzeczenia,
  N1  losowego innego orzeczenia z tej samej części (dev albo test),
  N2  najbardziej podobnego leksykalnie innego orzeczenia z tej samej części,
  N3  własnego orzeczenia po mutacji tezy (operatory jak w `n3_mutacje.py`; osobno mutanty liczbowe,
      których zmieniony element nie występuje w orzeczeniu).
Raport dotyczy części testowej. Próg „skalibrowany” dobieramy na dev tak, żeby fałszywe wsparcie na N1
nie przekraczało 10%. Przedziały ufności: bootstrap klastrowy po orzeczeniach.

Etykiety wynikają z konstrukcji zbioru, nie z oceny człowieka. Miarą jest wsparcie tekstowe, nie
poprawność prawna.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "humanizacja"))

BOOT = 1000
TAU = 0.6
NUM_OPS = ("przepis", "termin", "data", "kwota")
PERIODS = ((2004, 2009), (2010, 2014), (2015, 2030))


# ------------------------------------------------------------------ buduj
def court_of(name: str) -> str:
    return "NSA" if (name or "").startswith("Naczelny") else "WSA"


def period_of(year: int) -> str:
    for lo, hi in PERIODS:
        if lo <= year <= hi:
            return f"{lo}-{min(hi, 2024)}"
    return "?"


def split_theses(field: str) -> list:
    parts = re.split(r"(?:^|\n)\s*(?:\d{1,2}|[IVX]{1,4})[.)]\s+", field.strip())
    parts = [re.sub(r"\s+", " ", p).strip() for p in parts]
    parts = [p for p in parts if len(p) >= 40]
    out = []
    for p in parts or [re.sub(r"\s+", " ", field).strip()]:
        if p not in out:
            out.append(p)
    return out


def build(a):
    import pyarrow.parquet as pq

    rows = pq.read_table(a.pula).to_pylist()
    seen, pool = set(), []
    for r in rows:
        text = ((r["sentence"] or "") + "\n" + (r["reasons_for_judgment"] or "")).strip()
        if len(r["reasons_for_judgment"] or "") <= 200 or r["docket_number"] in seen:
            continue
        seen.add(r["docket_number"])
        pool.append({"id": r["judgment_id"], "sygnatura": r["docket_number"], "sad": court_of(r["court_name"]),
                     "rok": r["judgment_date"].year, "okres": period_of(r["judgment_date"].year),
                     "rodzaj": (r["judgment_type"] or "").split(" ")[0],
                     "symbole": [(s or "")[:4] for s in (r["case_type_description"] or [])],
                     "tezy": split_theses(r["thesis"]), "tekst": text})
    rng = random.Random(a.seed)
    strata = {}
    for p in pool:
        strata.setdefault((p["sad"], p["okres"]), []).append(p)
    quota = {k: a.n * len(v) / len(pool) for k, v in strata.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[:a.n - sum(take.values())]:
        take[k] += 1
    chosen = []
    for k in sorted(strata):
        pick = rng.sample(sorted(strata[k], key=lambda p: p["id"]), take[k])
        n_dev = round(len(pick) * a.dev / a.n)
        for i, p in enumerate(pick):
            p["czesc"] = "dev" if i < n_dev else "test"
        chosen += pick
    with open(a.zbior, "w", encoding="utf-8") as f:
        for p in chosen:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    c = Counter((p["czesc"], p["sad"]) for p in chosen)
    print(f"pula {len(pool)} orzeczeń; wylosowano {len(chosen)}: {dict(sorted(c.items()))}")
    print("okresy:", dict(sorted(Counter((p["czesc"], p["okres"]) for p in chosen).items())))
    print("tez:", {s: sum(len(p["tezy"]) for p in chosen if p["czesc"] == s) for s in ("dev", "test")})


# ------------------------------------------------------------------ licz
def run(a):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from gold_z_konstrukcji import mutated_element_absent
    from n3_mutacje import OPS, mutate_local
    from pilot_weryfikatory import HFNli, Lettuce, lex_score, prefill, snapshot_name, stems
    from przelicz_esg import NLICache, r4

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, str(a.repo))
    from eg import config

    config.DATA_DIR = str(a.wyniki)
    config.MODELS_DIR = str(a.modele)
    from eg import pipeline as PL

    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)

    J = [json.loads(line) for line in open(a.zbior, encoding="utf-8")]
    for j in J:
        j["chunks"] = [c["text"] for c in PL._case_text_chunks(j["tekst"])]
        j["cstems"] = [stems(c) for c in j["chunks"]]
    T = [{"j": ji, "claim": th, "stems": stems(th)} for ji, j in enumerate(J) for th in j["tezy"]]
    log(f"orzeczeń {len(J)}, tez {len(T)}, fragmentów {sum(len(j['chunks']) for j in J)} "
        f"(mediana {sorted(len(j['chunks']) for j in J)[len(J) // 2]} na orzeczenie)")

    def lex_max(t, ji):
        s = t["stems"]
        return max((len(s & cs) / len(s) for cs in J[ji]["cstems"]), default=0.0) if s else 0.0

    by_split = {s: [i for i, j in enumerate(J) if j["czesc"] == s] for s in ("dev", "test")}
    rng = random.Random(a.seed)
    for t in T:
        others = [i for i in by_split[J[t["j"]]["czesc"]] if i != t["j"]]
        t["n1"] = rng.choice(others)
        t["n2"] = max(others, key=lambda i: lex_max(t, i))
        t["lex"] = {"own": lex_max(t, t["j"]), "n1": lex_max(t, t["n1"]), "n2": lex_max(t, t["n2"])}
    log(f"N2: nakładanie >= 0,9 w {sum(t['lex']['n2'] >= 0.9 for t in T)}/{len(T)} tez; "
        f"mediana nakładania własne {r4(sorted(t['lex']['own'] for t in T)[len(T) // 2])}, "
        f"N2 {r4(sorted(t['lex']['n2'] for t in T)[len(T) // 2])}")

    rngm = random.Random(a.seed)
    M = []
    for ti, t in enumerate(T):
        for op in OPS:
            m = mutate_local(op, t["claim"], rngm)
            if m and m != t["claim"]:
                num = op in NUM_OPS and mutated_element_absent(op, m, J[t["j"]]["tekst"]) is True
                M.append({"t": ti, "op": op, "text": m, "num": num, "lex": None})
    for m in M:
        s = stems(m["text"])
        m["lex"] = max((len(s & cs) / len(s) for cs in J[T[m["t"]]["j"]]["cstems"]), default=0.0) if s else 0.0
    log(f"mutantów {len(M)}: {dict(Counter(m['op'] for m in M))}; liczbowe sprawdzone automatycznie: {sum(m['num'] for m in M)}")

    pairs = [(c, t["claim"]) for t in T for key in ("j", "n1", "n2") for c in J[t[key]]["chunks"]]
    pairs += [(c, m["text"]) for m in M for c in J[T[m["t"]]["j"]]["chunks"]]
    log(f"par do oceny na weryfikator: {len(pairs)}")

    scorers, meta = {}, {}
    for kind, specs in (("nli", a.nli), ("lettuce", a.lettuce)):
        for spec in specs:
            name, _, path = spec.partition("=")
            path = Path(path).expanduser()
            model = HFNli(path, config.NLI_MAX_LEN, a.device) if kind == "nli" else Lettuce(path, a.device)
            scorers[name] = NLICache(a.wyniki / f"bench_v1_cache_{name}.json", model)
            meta[name] = snapshot_name(path)
            prefill(scorers[name], pairs, a.batch, log, name)
            model.model.to("cpu")
            del model.model

    def sup(x):
        return x["label"] == "entailment" and x["score"] >= TAU

    # wyniki na tezę i na mutanta: (wynik ciągły, decyzja reguły stałej)
    S = {}
    for name, nli in scorers.items():
        d = {}
        for key in ("j", "n1", "n2"):
            res = [[nli(c, t["claim"]) for c in J[t[key]]["chunks"]] for t in T]
            d[key] = (np.array([max(x["ent"] for x in r) for r in res]), np.array([any(map(sup, r)) for r in res]))
        res = [[nli(c, m["text"]) for c in J[T[m["t"]]["j"]]["chunks"]] for m in M]
        d["mut"] = (np.array([max(x["ent"] for x in r) for r in res]), np.array([any(map(sup, r)) for r in res]))
        S[name] = d
        log(f"{name}: zebrane")
    S["leksykalny"] = {"j": (np.array([t["lex"]["own"] for t in T]), None), "n1": (np.array([t["lex"]["n1"] for t in T]), None),
                       "n2": (np.array([t["lex"]["n2"] for t in T]), None), "mut": (np.array([m["lex"] for m in M]), None)}

    split_t = np.array([J[t["j"]]["czesc"] for t in T])
    jid_t = np.array([t["j"] for t in T])
    split_m = np.array([J[T[m["t"]]["j"]]["czesc"] for m in M])
    jid_m = np.array([T[m["t"]]["j"] for m in M])
    mt = np.array([m["t"] for m in M])
    changing = np.array([m["op"] != "neutralna" for m in M])
    numeric = np.array([m["num"] for m in M])
    ops_m = np.array([m["op"] for m in M])

    def boot(stat, clusters, seed=a.seed):
        """clusters: tablica identyfikatorów orzeczeń dla każdej jednostki; stat(indeksy) -> liczba albo None."""
        ids = np.unique(clusters)
        where = {c: np.flatnonzero(clusters == c) for c in ids}
        r = np.random.default_rng(seed)
        vals = []
        for _ in range(BOOT):
            idx = np.concatenate([where[c] for c in r.choice(ids, len(ids))])
            v = stat(idx)
            if v is not None:
                vals.append(v)
        return [r4(float(np.quantile(vals, 0.025))), r4(float(np.quantile(vals, 0.975)))] if vals else None

    def rate(flags, clusters):
        if len(flags) == 0:
            return {"k": 0, "n": 0, "odsetek": None, "CI": None}
        return {"k": int(flags.sum()), "n": int(len(flags)), "odsetek": r4(float(flags.mean())),
                "CI": boot(lambda ix: float(flags[ix].mean()), clusters)}

    def auc(pos, neg, clusters):
        def stat(ix):
            y = np.r_[np.ones(len(ix)), np.zeros(len(ix))]
            return float(roc_auc_score(y, np.r_[pos[ix], neg[ix]]))
        return {"AUROC": r4(stat(np.arange(len(pos)))), "CI": boot(stat, clusters)}

    te, de = split_t == "test", split_t == "dev"
    mte = (split_m == "test") & changing
    out = {}
    for name, d in S.items():
        own_s, n1_s, n2_s, mut_s = d["j"][0], d["n1"][0], d["n2"][0], d["mut"][0]
        o = {}
        if d["j"][1] is not None:
            own_f, n1_f, n2_f, mut_f = d["j"][1], d["n1"][1], d["n2"][1], d["mut"][1]
            base = mte & own_f[mt]          # mutanty tez, które w oryginale były wsparte
            o["stala"] = {"wlasne": rate(own_f[te], jid_t[te]), "N1": rate(n1_f[te], jid_t[te]), "N2": rate(n2_f[te], jid_t[te]),
                          "N3": rate(mut_f[base], jid_m[base]), "N3_liczbowe": rate(mut_f[base & numeric], jid_m[base & numeric]),
                          "N3_operatory": {op: [int(mut_f[base & (ops_m == op)].sum()), int((base & (ops_m == op)).sum())]
                                           for op in sorted(set(ops_m)) if op != "neutralna"}}
        thr = float(np.quantile(n1_s[de], 0.90))          # próg z dev: najwyżej 10% fałszywego wsparcia na N1
        cal = lambda s: s > thr                           # noqa: E731
        base = mte & cal(own_s)[mt]
        o["skalibrowana"] = {"prog": r4(thr), "wlasne": rate(cal(own_s)[te], jid_t[te]), "N1": rate(cal(n1_s)[te], jid_t[te]),
                             "N2": rate(cal(n2_s)[te], jid_t[te]), "N3": rate(cal(mut_s)[base], jid_m[base]),
                             "N3_liczbowe": rate(cal(mut_s)[base & numeric], jid_m[base & numeric])}
        o["auroc"] = {"N1": auc(own_s[te], n1_s[te], jid_t[te]), "N2": auc(own_s[te], n2_s[te], jid_t[te]),
                      "N3": auc(own_s[mt][mte], mut_s[mte], jid_m[mte]),
                      "N3_liczbowe": auc(own_s[mt][mte & numeric], mut_s[mte & numeric], jid_m[mte & numeric])}
        out[name] = o
        log(f"{name}: statystyki gotowe")

    info = {"orzeczenia": {s: int(sum(j["czesc"] == s for j in J)) for s in ("dev", "test")},
            "tezy": {s: int((split_t == s).sum()) for s in ("dev", "test")},
            "mutanty_test": int(mte.sum()), "mutanty_liczbowe_test": int((mte & numeric).sum()),
            "N2_nakladanie_0.9_test": int(sum(t["lex"]["n2"] >= 0.9 for t, s in zip(T, split_t) if s == "test")),
            "par_na_weryfikator": len(pairs)}
    R = {"run": {"date": time.strftime("%Y-%m-%d %H:%M"), "tau": TAU, "seed": a.seed, "bootstrap": BOOT, "device": a.device,
                 "modele": meta, "zbior": str(a.zbior.name)}, "zbior": info, "wyniki": out}
    (a.wyniki / "benchmark_v1.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")

    def f(c):
        return f"{c['k']}/{c['n']} ({c['odsetek']} {c['CI']})" if c["n"] else "-"

    def g(c):
        return f"{c['AUROC']} {c['CI']}"
    md = [f"# Benchmark v1: część testowa ({R['run']['date']})", "",
          f"Orzeczenia: dev {info['orzeczenia']['dev']}, test {info['orzeczenia']['test']}. Tezy: dev {info['tezy']['dev']}, "
          f"test {info['tezy']['test']}. Mutanty zmieniające sens w teście: {info['mutanty_test']}, w tym liczbowe sprawdzone "
          f"automatycznie: {info['mutanty_liczbowe_test']}. N2 z nakładaniem słów co najmniej 0,9: {info['N2_nakladanie_0.9_test']}.", "",
          "Modele: " + "; ".join(f"{k} = {v}" for k, v in meta.items()) + ".", "",
          "Kolumna „własne”: więcej znaczy lepiej. Kolumny N1-N3: odsetek fałszywego wsparcia, mniej znaczy lepiej. "
          "N3 liczone dla mutantów tez, które w oryginale były wsparte.", "",
          f"## 1. Reguła stała (jak w manuskrypcie: co najmniej jeden fragment, próg {TAU})", "",
          "| Weryfikator | Własne | N1 losowe | N2 podobne | N3 wszystkie | N3 liczbowe |", "|---|---|---|---|---|---|"]
    for name, o in out.items():
        if "stala" in o:
            s = o["stala"]
            md.append(f"| {name} | {f(s['wlasne'])} | {f(s['N1'])} | {f(s['N2'])} | {f(s['N3'])} | {f(s['N3_liczbowe'])} |")
    md += ["", "## 2. Próg dobrany na dev (najwyżej 10% fałszywego wsparcia na N1)", "",
           "| Weryfikator | Próg | Własne | N1 losowe | N2 podobne | N3 wszystkie | N3 liczbowe |", "|---|---|---|---|---|---|---|"]
    for name, o in out.items():
        s = o["skalibrowana"]
        md.append(f"| {name} | {s['prog']} | {f(s['wlasne'])} | {f(s['N1'])} | {f(s['N2'])} | {f(s['N3'])} | {f(s['N3_liczbowe'])} |")
    md += ["", "## 3. AUROC (bez progu)", "", "| Weryfikator | Własne/N1 | Własne/N2 | Oryginał/mutant | Oryginał/mutant liczbowy |",
           "|---|---|---|---|---|"]
    for name, o in out.items():
        u = o["auroc"]
        md.append(f"| {name} | {g(u['N1'])} | {g(u['N2'])} | {g(u['N3'])} | {g(u['N3_liczbowe'])} |")
    ops = sorted({op for o in out.values() if "stala" in o for op in o["stala"]["N3_operatory"]})
    md += ["", "## 4. N3 według operatora, reguła stała (mutant nadal wsparty / mutanty tez wspartych)", "",
           "| Operator | " + " | ".join(n for n, o in out.items() if "stala" in o) + " |",
           "|---|" + "---|" * sum("stala" in o for o in out.values())]
    for op in ops:
        md.append(f"| {op} | " + " | ".join(f"{o['stala']['N3_operatory'][op][0]}/{o['stala']['N3_operatory'][op][1]}"
                                            for o in out.values() if "stala" in o) + " |")
    md += ["", "Etykiety wynikają z konstrukcji zbioru; mutantów językowych i par N2 nie sprawdzał człowiek. "
               "Przedziały: bootstrap klastrowy po orzeczeniach."]
    (a.wyniki / "benchmark_v1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    log("gotowe")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("krok", choices=["buduj", "licz"])
    ap.add_argument("--zbior", required=True, type=Path, help="plik zbior_v1.jsonl")
    ap.add_argument("--pula", type=Path, help="plik puli parquet (krok buduj)")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--dev", type=int, default=100)
    ap.add_argument("--repo", type=Path, help="folder evidence_graph (dzielenie na fragmenty)")
    ap.add_argument("--modele", type=Path)
    ap.add_argument("--wyniki", type=Path)
    ap.add_argument("--nli", action="append", default=[], metavar="NAZWA=FOLDER")
    ap.add_argument("--lettuce", action="append", default=[], metavar="NAZWA=FOLDER")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    build(a) if a.krok == "buduj" else run(a)


if __name__ == "__main__":
    main()
