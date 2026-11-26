"""Przebieg końcowy według `protokol_benchmark.md`.

Kroki (w tej kolejności):
  zamroz   -> protokol_zamrozenie.json: sumy SHA-256 protokołu i kodu z datą
  buduj    -> zbiór testowy z nieużytych orzeczeń puli (wymaga pyarrow); odmawia, gdy zamrożenie nie zgadza się z plikami
  n2b150   -> ogranicza pary N2b (z `n2b.py buduj`) do wylosowanych tez (domyślnie 120)
  proba    -> ślepa kontrola etykiet: mutanty N3, pary N2 i oryginały wymieszane
  licz     -> pięć weryfikatorów na wszystkich parach (wyniki w cache)
  analiza  -> tabele, przedziały 95% i 99%, rozstrzygnięcie hipotez H1-H5

Próbę generalną robi się tymi samymi krokami `licz` i `analiza` na części dev zbioru v1
(`--zbior zbior_v1.jsonl --czesc dev --wyniki wyniki/esg`); nie dotyka ona danych testowych.
Jednostką losowania w bootstrapie jest orzeczenie.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "humanizacja"))
from filtr_tez import kind  # noqa: E402
from mutator_v2 import NUM_OPS_V2, OPS_V2, mutate_v2  # noqa: E402

FROZEN = [ROOT / "protokol_benchmark.md", HERE / "przebieg_koncowy.py", HERE / "mutator_v2.py", HERE / "filtr_tez.py", HERE / "n2b.py",
          HERE / "pilot_weryfikatory.py", HERE / "przelicz_esg.py", HERE / "benchmark_v1.py", HERE.parent / "humanizacja" / "test_mutacyjny.py"]
FREEZE = ROOT / "protokol_zamrozenie.json"
CACHE = "bench_v1_cache_{}.json"          # ta sama nazwa co w przebiegach eksploracyjnych; katalog wyników jest inny
VERIFIERS = ["nli_2mil7", "nli_mnli_xnli", "nli_bge_m3", "lettuce_pl", "lettuce_v2"]
BOOT = 10000
AUDIT = {"negacja": 15, "antonim": 15, "zakres": 15, "modalność": 15, "przepis": 15, "data_aktu": 10, "role": 10}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def step_freeze(a):
    data = {"data": time.strftime("%Y-%m-%d %H:%M"), "pliki": {str(p.relative_to(ROOT)): sha(p) for p in FROZEN}}
    FREEZE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"zamrożono {len(FROZEN)} plików: {FREEZE.name}")


def check_freeze():
    if not FREEZE.exists():
        sys.exit("brak protokol_zamrozenie.json: najpierw krok `zamroz`")
    saved = json.loads(FREEZE.read_text(encoding="utf-8"))["pliki"]
    changed = [k for k, v in saved.items() if sha(ROOT / k) != v]
    if changed:
        sys.exit("pliki zmienione po zamrożeniu: " + ", ".join(changed))


# ------------------------------------------------------------------ dane
def step_build(a):
    import pyarrow.parquet as pq

    from benchmark_v1 import split_theses

    check_freeze()
    if a.zbior.exists():
        sys.exit(f"{a.zbior.name} już istnieje; części testowej nie buduje się drugi raz")
    used = {json.loads(line)["id"] for line in open(a.kalibracja, encoding="utf-8")}
    rows = pq.read_table(a.pula).to_pylist()
    seen, out, dropped = set(), [], Counter()
    for r in rows:
        if r["judgment_id"] in used:
            continue
        if r["docket_number"] in seen:
            dropped["powtórzona sygnatura"] += 1
            continue
        seen.add(r["docket_number"])
        text = r["reasons_for_judgment"] or ""
        if len(text) <= 200:
            dropped["uzasadnienie do 200 znaków"] += 1
            continue
        parts = split_theses(r["thesis"])
        kinds = [kind(t) for t in parts]
        theses = [t for t, k in zip(parts, kinds) if k not in ("sentencja", "pytanie")]
        dropped["tezy odfiltrowane"] += len(parts) - len(theses)
        if not theses:
            dropped["orzeczenie bez tezy po filtrze"] += 1
            continue
        year = r["judgment_date"].year
        out.append({"id": r["judgment_id"], "sygnatura": r["docket_number"], "sad": "NSA" if "Naczelny" in (r["court_name"] or "") else "WSA",
                    "rok": year, "okres": "2004-2009" if year <= 2009 else "2010-2014" if year <= 2014 else "2015-2024",
                    "rodzaj": r["judgment_type"], "tezy": theses, "urywki": [k == "urywek" for t, k in zip(parts, kinds) if k not in ("sentencja", "pytanie")],
                    "tekst": text, "czesc": "test"})
    a.zbior.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    print(f"część testowa: {len(out)} orzeczeń, {sum(len(r['tezy']) for r in out)} tez; pominięte: {dict(dropped)}")
    print("sąd:", dict(Counter(r["sad"] for r in out)), "okres:", dict(Counter(r["okres"] for r in out)))


def construct(a):
    """Tezy, fragmenty, N1, N2 i mutanty N3 dla wybranej części; pary N2b, jeśli są."""
    from pilot_weryfikatory import stems

    sys.path.insert(0, str(a.repo))
    from eg import pipeline as PL

    J = [json.loads(line) for line in open(a.zbior, encoding="utf-8")]
    J = [j for j in J if j["czesc"] == a.czesc]
    for j in J:
        j["chunks"] = [c["text"] for c in PL._case_text_chunks(j["tekst"])]
        j["cstems"] = [stems(c) for c in j["chunks"]]
    T = [{"j": ji, "claim": th, "stems": stems(th)} for ji, j in enumerate(J) for th in j["tezy"] if kind(th) not in ("sentencja", "pytanie")]

    def lex_max(s, ji):
        return max((len(s & cs) / len(s) for cs in J[ji]["cstems"]), default=0.0) if s else 0.0

    rng = random.Random(a.seed)
    for t in T:
        others = [i for i in range(len(J)) if i != t["j"]]
        t["n1"] = rng.choice(others)
        t["n2"] = max(others, key=lambda i: lex_max(t["stems"], i))
        t["lex"] = {"own": lex_max(t["stems"], t["j"]), "n1": lex_max(t["stems"], t["n1"]), "n2": lex_max(t["stems"], t["n2"])}
    rngm = random.Random(a.seed)
    M = []
    for ti, t in enumerate(T):
        for op in OPS_V2:
            m = mutate_v2(op, t["claim"], rngm, J[t["j"]]["tekst"])
            if m and m != t["claim"]:
                M.append({"t": ti, "op": op, "text": m, "lex": lex_max(stems(m), t["j"])})
    # pary N2b: indeks tezy w pliku n2b liczony jest po wszystkich tezach zbioru, więc łączymy po (sygnatura, tekst własnej tezy)
    P = []
    f = a.wyniki / f"n2b_{a.czesc}.jsonl"
    if f.exists():
        from n2b import load_set
        Jall, Tall = load_set(SimpleNamespace(zbior=a.zbior, repo=a.repo))
        where = {(J[t["j"]]["id"], t["claim"]): ti for ti, t in enumerate(T)}
        for p in map(json.loads, open(f, encoding="utf-8")):
            key = (Jall[p["j"]]["id"], Tall[p["t"]]["claim"])
            if key in where:
                P.append({"t": where[key], "t_n2b": p["t"], "text": p["teza_obca"], "lex": p["lex_obca"]})
    return J, T, M, P


def step_n2b150(a):
    f = a.wyniki / f"n2b_{a.czesc}.jsonl"
    full = a.wyniki / f"n2b_{a.czesc}_wszystkie.jsonl"
    if full.exists():
        sys.exit("pary N2b zostały już ograniczone")
    rows = [json.loads(line) for line in open(f, encoding="utf-8")]
    pick = set(random.Random(a.seed).sample(range(len(rows)), min(a.n2b, len(rows))))
    full.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for i, r in enumerate(rows) if i in pick) + "\n", encoding="utf-8")
    print(f"N2b: {len(pick)} z {len(rows)} par")


# ------------------------------------------------------------------ kontrola etykiet
def step_sample(a):
    from pilot_weryfikatory import stems

    J, T, M, _ = construct(a)
    rng = random.Random(a.seed + 7)

    def top(ji, st, k=2):
        order = sorted(range(len(J[ji]["chunks"])), key=lambda c: -(len(st & J[ji]["cstems"][c]) / len(st) if st else 0.0))[:k]
        return [J[ji]["chunks"][c] for c in sorted(order)]

    items = []
    for op, n in AUDIT.items():
        pool = [m for m in M if m["op"] == op]
        for m in rng.sample(pool, min(n, len(pool))):
            items.append({"typ": "n3", "op": op, "t": m["t"], "teza": m["text"], "fragmenty": top(T[m["t"]]["j"], T[m["t"]]["stems"])})
    for ti in rng.sample(range(len(T)), min(a.kontrola_n2, len(T))):
        items.append({"typ": "n2", "op": "", "t": ti, "teza": T[ti]["claim"], "fragmenty": top(T[ti]["n2"], T[ti]["stems"])})
    for ti in rng.sample(range(len(T)), min(a.kontrola_oryginaly, len(T))):
        items.append({"typ": "oryginal", "op": "", "t": ti, "teza": T[ti]["claim"], "fragmenty": top(T[ti]["j"], T[ti]["stems"])})
    rng.shuffle(items)
    key, lines = {}, []
    for k, it in enumerate(items, 1):
        iid = f"{k:03d}"
        key[iid] = {x: it[x] for x in ("typ", "op", "t", "teza")}
        lines.append(f"### {iid}")
        lines += [f"F{n}: {' '.join(f.split())}" for n, f in enumerate(it["fragmenty"], 1)]
        lines += [f"TEZA: {' '.join(it['teza'].split())}", ""]
    (a.wyniki / "kontrola_proba.txt").write_text("\n".join(lines), encoding="utf-8")
    (a.wyniki / "kontrola_klucz.json").write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
    print(f"kontrola: pozycji {len(items)} {dict(Counter(i['typ'] for i in items))}; znaków {sum(map(len, lines))}")


# ------------------------------------------------------------------ weryfikatory
def all_pairs(J, T, M, P):
    pairs = [(c, t["claim"]) for t in T for k in ("j", "n1", "n2") for c in J[t[k]]["chunks"]]
    pairs += [(c, m["text"]) for m in M for c in J[T[m["t"]]["j"]]["chunks"]]
    pairs += [(c, p["text"]) for p in P for c in J[T[p["t"]]["j"]]["chunks"]]
    return pairs


def step_run(a):
    from pilot_weryfikatory import HFNli, Lettuce, prefill
    from przelicz_esg import NLICache

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, str(a.repo))
    from eg import config

    config.DATA_DIR = str(a.wyniki)
    config.MODELS_DIR = str(a.modele)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)

    J, T, M, P = construct(a)
    pairs = all_pairs(J, T, M, P)
    log(f"orzeczeń {len(J)}, tez {len(T)}, mutantów {len(M)}, par N2b {len(P)}, par fragment-teza {len(pairs)}")
    for kind_, specs in (("nli", a.nli), ("lettuce", a.lettuce)):
        for spec in specs:
            name, _, path = spec.partition("=")
            path = Path(path).expanduser()
            model = HFNli(path, config.NLI_MAX_LEN, a.device) if kind_ == "nli" else Lettuce(path, a.device)
            prefill(NLICache(a.wyniki / CACHE.format(name), model), pairs, a.batch, log, name)
            model.model.to("cpu")
            del model.model
    log("gotowe")


# ------------------------------------------------------------------ analiza
def step_analysis(a):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    import n2b
    import ocena_proby
    from pilot_weryfikatory import TAU
    from przelicz_esg import NLICache

    J, T, M, P = construct(a)
    names = VERIFIERS + ["leksykalny"]
    nT, nJ = len(T), len(J)
    jt = np.array([t["j"] for t in T])
    mt = np.array([m["t"] for m in M])
    ops = np.array([m["op"] for m in M])
    changing = ops != "neutralna"
    labels, _ = n2b._labels(SimpleNamespace(wyniki=a.wyniki, czesc=a.czesc)) if P else ({}, None)
    lab = np.array([labels.get((p["t_n2b"], " ".join(p["text"].split())), (None, ""))[0] or "-" for p in P])
    pt = np.array([p["t"] for p in P], dtype=int)

    def sup(x):
        return x["label"] == "entailment" and x["score"] >= TAU

    S = {}
    for name in names:
        if name == "leksykalny":
            S[name] = {"own": np.array([t["lex"]["own"] for t in T]), "n1": np.array([t["lex"]["n1"] for t in T]),
                       "n2": np.array([t["lex"]["n2"] for t in T]), "mut": np.array([m["lex"] for m in M]),
                       "n2b": np.array([p["lex"] for p in P])}
            continue
        nli = NLICache(a.wyniki / CACHE.format(name), None)
        d = {}
        for key, rows in (("own", [(t["j"], t["claim"]) for t in T]), ("n1", [(t["n1"], t["claim"]) for t in T]),
                          ("n2", [(t["n2"], t["claim"]) for t in T]), ("mut", [(T[m["t"]]["j"], m["text"]) for m in M]),
                          ("n2b", [(T[p["t"]]["j"], p["text"]) for p in P])):
            res = [[nli(c, claim) for c in J[ji]["chunks"]] for ji, claim in rows]
            d[key] = np.array([max(x["ent"] for x in r) for r in res]) if res else np.array([])
            d[key + "_f"] = np.array([any(map(sup, r)) for r in res]) if res else np.array([], dtype=bool)
        S[name] = d

    # jedna macierz wag dla wszystkich miar: różnice między systemami i poziomami są sparowane
    W = np.random.default_rng(a.seed).multinomial(nJ, np.ones(nJ) / nJ, size=a.boot).astype(float)
    wt = W[:, jt]                                         # wagi tez
    wm = W[:, jt[mt]] if len(M) else np.zeros((a.boot, 0))
    wp = W[:, jt[pt]] if len(P) else np.zeros((a.boot, 0))

    def rate(flags, w):
        """(ocena punktowa, wektor ocen w losowaniach) odsetka flag."""
        f = flags.astype(float)
        den = w.sum(1)
        return (float(f.mean()) if len(f) else float("nan")), np.where(den > 0, (w * f).sum(1) / np.where(den > 0, den, 1), np.nan)

    def auc(pos, neg, wpos, wneg):
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        s = np.r_[pos, neg]
        point = float(roc_auc_score(y, s))
        vals = np.full(a.boot, np.nan)
        for b in range(a.boot):
            w = np.r_[wpos[b], wneg[b]]
            if w[:len(pos)].sum() > 0 and w[len(pos):].sum() > 0:
                vals[b] = roc_auc_score(y, s, sample_weight=w)
        return point, vals

    def ci(vals, level):
        lo = (100 - level) / 2
        return [round(float(np.nanpercentile(vals, lo)), 4), round(float(np.nanpercentile(vals, 100 - lo)), 4)]

    isN, isT = lab == "N", lab == "T"
    R = {}
    for name in names:
        d, r = S[name], {}
        r["auc_n1"] = auc(d["own"], d["n1"], wt, wt)
        r["auc_n2"] = auc(d["own"], d["n2"], wt, wt)
        r["auc_n3"] = auc(d["own"][mt[changing]], d["mut"][changing], wm[:, changing], wm[:, changing])
        if isN.any():
            r["auc_n2b"] = auc(d["own"][pt[isN]], d["n2b"][isN], wp[:, isN], wp[:, isN])
        if isN.any() and isT.any():
            r["auc_n2b_tn"] = auc(d["n2b"][isT], d["n2b"][isN], wp[:, isT], wp[:, isN])
        if name != "leksykalny":
            r["own"] = rate(d["own_f"], wt)
            r["n1"] = rate(d["n1_f"], wt)
            r["n2"] = rate(d["n2_f"], wt)
            base = changing & d["own_f"][mt]
            r["n3"] = rate(d["mut_f"][base], wm[:, base])
            r["n3_n"] = int(base.sum())
            for op in sorted(set(ops)):
                b2 = (ops == op) & d["own_f"][mt]
                r[f"n3_{op}"] = (int(d["mut_f"][b2].sum()), int(b2.sum()))
            if isN.any():
                r["n2b"] = rate(d["n2b_f"][isN], wp[:, isN])
                r["n2b_t"] = (int(d["n2b_f"][isT].sum()), int(isT.sum()))
        R[name] = r
        print(f"{name}: policzone", flush=True)

    # próg kalibrowany na zbiorze v1 (drugorzędne)
    cal = {}
    if a.kalibracja_wyniki:
        ns = SimpleNamespace(zbior=a.kalibracja, repo=a.repo, seed=a.seed)
        Jc, Tc, _ = ocena_proby.build(ns)
        for name in VERIFIERS:
            nli = NLICache(a.kalibracja_wyniki / CACHE.format(name), None)
            n1 = np.array([max(nli(c, t["claim"])["ent"] for c in Jc[t["n1"]]["chunks"]) for t in Tc])
            thr = float(np.quantile(n1, 0.90))
            d = S[name]
            base = changing & (d["own"] > thr)[mt]
            cal[name] = {"prog": round(thr, 4), "own": float((d["own"] > thr).mean()), "n1": float((d["n1"] > thr).mean()),
                         "n2": float((d["n2"] > thr).mean()), "n3": float((d["mut"][base] > thr).mean()) if base.any() else None}

    # hipotezy
    def diff(x, y):
        return x[0] - y[0], x[1] - y[1]

    def verdict(vals, bound, side):
        lo, hi = ci(vals, 99)
        return (lo > bound) if side == ">" else (hi < bound)

    H = []
    v = R["nli_2mil7"]["n1"]
    H.append(("H1", "fałszywe wsparcie modelu z pracy na N1 > 0,50", v[0], ci(v[1], 99), verdict(v[1], 0.50, ">")))
    for tier in ("auc_n1", "auc_n2"):
        for name in VERIFIERS:
            v = diff(R["leksykalny"][tier], R[name][tier])
            H.append(("H2", f"AUROC {tier[4:].upper()}: słowa minus {name} > 0", v[0], ci(v[1], 99), verdict(v[1], 0.0, ">")))
    for name in VERIFIERS:
        v = R[name]["n3"]
        H.append(("H3", f"mutanty przepuszczone przez {name} > 0,50", v[0], ci(v[1], 99), verdict(v[1], 0.50, ">")))
    v = R["leksykalny"]["auc_n3"]
    H.append(("H3", "AUROC oryginał/mutant dla liczenia słów < 0,55", v[0], ci(v[1], 99), verdict(v[1], 0.55, "<")))
    v = diff(R["nli_bge_m3"]["auc_n3"], R["leksykalny"]["auc_n3"])
    H.append(("H4", "AUROC oryginał/mutant: bge-m3 minus słowa > 0,10", v[0], ci(v[1], 99), verdict(v[1], 0.10, ">")))
    if isN.any():
        for name in VERIFIERS:
            if name != "nli_bge_m3":
                v = diff(R[name]["n2b"], R["nli_bge_m3"]["n2b"])
                H.append(("H5", f"N2b: fałszywe wsparcie {name} minus bge-m3 > 0,20", v[0], ci(v[1], 99), verdict(v[1], 0.20, ">")))
        v = diff(R["leksykalny"]["auc_n2"], R["leksykalny"]["auc_n2b"])
        H.append(("H5", "liczenie słów: AUROC na N2 minus AUROC na N2b > 0", v[0], ci(v[1], 99), verdict(v[1], 0.0, ">")))
    summary = {h: all(x[4] for x in H if x[0] == h) for h in sorted({x[0] for x in H})}

    # kontrola etykiet (jeśli oceniona)
    audit_rows, valid = [], None
    kf, lf = a.wyniki / "kontrola_klucz.json", a.wyniki / "kontrola_etykiety.tsv"
    if kf.exists() and lf.exists():
        key = json.loads(kf.read_text(encoding="utf-8"))
        got = {q[0]: q for q in (line.split("\t") for line in lf.read_text(encoding="utf-8").splitlines()) if len(q) >= 2 and q[0] in key}
        exp = {"n3": "N", "n2": "N", "oryginal": "T"}
        c = Counter()
        for i, q in got.items():
            k = key[i]
            grp = (k["typ"], k["op"] or "-")
            c[grp + ("n",)] += 1
            c[grp + (q[1].strip(),)] += 1
            c[grp + ("zgodne",)] += q[1].strip() == exp[k["typ"]]
            c[grp + ("zla",)] += len(q) > 2 and q[2].strip() == "zla"
        for typ, op in sorted({k[:2] for k in c}):
            g = (typ, op)
            audit_rows.append(f"| {typ} | {op} | {c[g + ('n',)]} | {c[g + ('T',)]} | {c[g + ('N',)]} | {c[g + ('C',)]} | {c[g + ('zla',)]} | {c[g + ('zgodne',)]}/{c[g + ('n',)]} |")
        text2idx = {(m["t"], m["text"]): i for i, m in enumerate(M)}
        ok = [text2idx[(key[i]["t"], key[i]["teza"])] for i, q in got.items()
              if key[i]["typ"] == "n3" and q[1].strip() == "N" and (len(q) < 3 or q[2].strip() != "zla") and (key[i]["t"], key[i]["teza"]) in text2idx]
        valid = np.zeros(len(M), bool)
        valid[ok] = True

    def fr(x, n=None):
        return f"{x[0]:.3f} {ci(x[1], 95)}"

    out = {"run": {"data": time.strftime("%Y-%m-%d %H:%M"), "czesc": a.czesc, "zbior": a.zbior.name, "bootstrap": a.boot, "seed": a.seed, "tau": TAU},
           "liczby": {"orzeczenia": nJ, "tezy": nT, "mutanty": int(changing.sum()), "n2b_pary": len(P), "n2b_oceny": dict(Counter(lab))},
           "hipotezy": [{"h": h, "warunek": w, "ocena": round(p, 4), "CI99": c9, "spelniony": bool(okk)} for h, w, p, c9, okk in H],
           "podsumowanie": summary, "kalibracja": cal}
    (a.wyniki / f"koncowy_{a.czesc}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    md = [f"# Przebieg końcowy, część {a.czesc} ({out['run']['data']})", "",
          f"Orzeczeń {nJ}, tez {nT}, mutantów zmieniających sens {int(changing.sum())}, par N2b {len(P)} (oceny: {dict(Counter(lab))}). "
          f"Bootstrap klastrowy po orzeczeniach, {a.boot} losowań; w tabelach przedziały 95%, hipotezy rozstrzygają przedziały 99%.", "",
          "## 1. Reguła stała: odsetki", "", "„Własne”: więcej znaczy lepiej. Pozostałe: fałszywe wsparcie, mniej znaczy lepiej.", "",
          "| Weryfikator | Własne | N1 | N2 | N3 | N2b (niewsparte) |", "|---|---|---|---|---|---|"]
    for name in VERIFIERS:
        r = R[name]
        md.append(f"| {name} | {fr(r['own'])} | {fr(r['n1'])} | {fr(r['n2'])} | {fr(r['n3'])} (n={r['n3_n']}) | {fr(r['n2b']) if 'n2b' in r else '-'} |")
    md += ["", "## 2. AUROC", "", "| System | Własne/N1 | Własne/N2 | Oryginał/mutant | Własne/N2b niewsparte | N2b wsparte/niewsparte |", "|---|---|---|---|---|---|"]
    for name in names:
        r = R[name]
        md.append(f"| {name} | {fr(r['auc_n1'])} | {fr(r['auc_n2'])} | {fr(r['auc_n3'])} | {fr(r['auc_n2b']) if 'auc_n2b' in r else '-'} | "
                  f"{fr(r['auc_n2b_tn']) if 'auc_n2b_tn' in r else '-'} |")
    md += ["", "## 3. Hipotezy", "", "| Hipoteza | Warunek | Ocena | Przedział 99% | Spełniony |", "|---|---|---|---|---|"]
    md += [f"| {h} | {w} | {p:.3f} | {c9} | {'tak' if okk else 'nie'} |" for h, w, p, c9, okk in H]
    md += ["", "Rozstrzygnięcie: " + "; ".join(f"{h} {'potwierdzona' if v else 'niepotwierdzona'}" for h, v in summary.items()) + ".", "",
           "## 4. N3 według operatora (eksploracyjne)", "", "| Operator | " + " | ".join(VERIFIERS) + " |", "|---|" + "---|" * len(VERIFIERS)]
    for op in sorted(set(ops)):
        md.append(f"| {op} | " + " | ".join(f"{R[n][f'n3_{op}'][0]}/{R[n][f'n3_{op}'][1]}" for n in VERIFIERS) + " |")
    if cal:
        md += ["", "## 5. Próg kalibrowany na zbiorze v1 (drugorzędne)", "", "| Weryfikator | Próg | Własne | N1 | N2 | N3 |", "|---|---|---|---|---|---|"]
        md += [f"| {n} | {c['prog']} | {c['own']:.3f} | {c['n1']:.3f} | {c['n2']:.3f} | {c['n3']:.3f} |" for n, c in cal.items()]
    if audit_rows:
        md += ["", "## 6. Kontrola etykiet przez model językowy", "", "Etykieta z konstrukcji: N3 i N2 niewsparte, oryginał wsparty.", "",
               "| Typ | Operator | n | T | N | C | Zła forma | Zgodne |", "|---|---|---|---|---|---|---|---|", *audit_rows, "",
               "Analiza wrażliwości: mutanty z próby ocenione jako niewsparte i poprawne językowo, nadal wsparte według weryfikatora: " +
               "; ".join(f"{n} {int(S[n]['mut_f'][valid & S[n]['own_f'][mt]].sum())}/{int((valid & S[n]['own_f'][mt]).sum())}" for n in VERIFIERS) + "."]
    (a.wyniki / f"koncowy_{a.czesc}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("krok", choices=["zamroz", "buduj", "n2b150", "proba", "licz", "analiza"])
    ap.add_argument("--zbior", type=Path, help="plik zbioru (testowy albo zbior_v1.jsonl w próbie generalnej)")
    ap.add_argument("--czesc", default="test")
    ap.add_argument("--pula", type=Path)
    ap.add_argument("--kalibracja", type=Path, help="zbior_v1.jsonl")
    ap.add_argument("--kalibracja-wyniki", type=Path, help="katalog z cache weryfikatorów dla zbioru v1")
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--modele", type=Path)
    ap.add_argument("--wyniki", type=Path)
    ap.add_argument("--nli", action="append", default=[], metavar="NAZWA=FOLDER")
    ap.add_argument("--lettuce", action="append", default=[], metavar="NAZWA=FOLDER")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--n2b", type=int, default=120)
    ap.add_argument("--kontrola-n2", type=int, default=30)
    ap.add_argument("--kontrola-oryginaly", type=int, default=15)
    a = ap.parse_args(argv)
    {"zamroz": step_freeze, "buduj": step_build, "n2b150": step_n2b150, "proba": step_sample, "licz": step_run, "analiza": step_analysis}[a.krok](a)


if __name__ == "__main__":
    main()
