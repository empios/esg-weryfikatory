"""N2b: trudniejszy negatyw. Obca teza o tym samym przepisie zestawiona z własnym orzeczeniem.

W N2 (benchmark_v1) własną tezę zestawialiśmy z najbardziej podobnym obcym orzeczeniem spośród
100-300 orzeczeń; liczenie wspólnych słów rozdziela takie pary bez trudu. Tutaj odwracamy kierunek:
orzeczenie zostaje, a zmienia się teza. Dla każdej tezy t orzeczenia j szukamy w 37 703 tezach zbioru
JuDDGES/pl-nsa (`tezy_metadane.parquet`) tezy innego orzeczenia, która
  - powołuje ten sam artykuł tego samego aktu co j (pole `extracted_legal_bases`),
  - nie jest powtórzeniem żadnej tezy orzeczenia j (Jaccard rdzeni < 0,6),
  - ma największy udział własnych rdzeni w którymś fragmencie orzeczenia j.
Etykieta z konstrukcji: „niewsparta”. To założenie jest słabsze niż w N1/N2 (ta sama reguła bywa
powtarzana w wielu orzeczeniach), dlatego krok `proba` losuje pary do ślepej oceny.

Kroki:
  buduj    -> n2b_<część>.jsonl (wymaga pyarrow)
  licz     -> n2b_<część>.md/.json (weryfikatory z cache bench_v1_cache_*.json + nowe pary)
  proba    -> n2b_proba.txt i n2b_klucz.json (pary N2b wymieszane z oryginałami)
  podsumuj -> n2b_ocena.md na podstawie n2b_etykiety.tsv

Kandydatów z części testowej zbioru v1 nie bierzemy.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "humanizacja"))
from filtr_tez import kind  # noqa: E402
from mutator_v2 import is_question  # noqa: E402

BOOT = 1000
TWIN = 0.6


def act_key(law: str) -> str:
    s = " ".join((law or "").lower().split())
    for cut in ("jednolitego tekstu ustawy", "jednolitego tekstu rozporządzenia", "jednolitego tekstu"):
        if cut in s:
            s = s.split(cut, 1)[1]
            break
    s = re.sub(r"^(ustawa|rozporządzenie|dekret)\b.*?\bz dnia \d{1,2} \w+ \d{4}\s*r?\.?", "", s)
    s = re.sub(r"[^\w ]", " ", s)
    return " ".join(s.split())[:80]


def art_keys(article: str) -> set:
    return set(re.findall(r"art\.?\s*(\d+[a-z]{0,2})", (article or "").lower()))


def basis_keys(bases) -> set:
    out = set()
    for b in bases or []:
        a = act_key(b.get("law"))
        if a:
            out |= {(a, n) for n in art_keys(b.get("article"))}
    return out


def load_set(a):
    from pilot_weryfikatory import stems

    sys.path.insert(0, str(a.repo))
    from eg import pipeline as PL

    J = [json.loads(line) for line in open(a.zbior, encoding="utf-8")]
    for j in J:
        j["chunks"] = [c["text"] for c in PL._case_text_chunks(j["tekst"])]
        j["cstems"] = [stems(c) for c in j["chunks"]]
    T = [{"j": ji, "claim": th, "stems": stems(th)} for ji, j in enumerate(J) for th in j["tezy"]]
    return J, T


def lex_max(s: set, cstems: list) -> float:
    return max((len(s & cs) / len(s) for cs in cstems), default=0.0) if s else 0.0


def step_build(a):
    import pyarrow.parquet as pq

    from benchmark_v1 import split_theses
    from pilot_weryfikatory import stems

    J, T = load_set(a)
    tab = pq.read_table(a.metadane, columns=["judgment_id", "docket_number", "thesis", "extracted_legal_bases"]).to_pylist()
    by_id = {r["judgment_id"]: r for r in tab}
    test_ids = {j["id"] for j in J if j["czesc"] == "test"}
    index = defaultdict(list)                       # (akt, artykuł) -> [nr kandydata]
    cands = []
    for r in tab:
        if r["judgment_id"] in test_ids:
            continue
        keys = basis_keys(r["extracted_legal_bases"])
        if not keys:
            continue
        for th in split_theses(r["thesis"]):
            th = " ".join(th.split())
            if not (80 <= len(th) <= 1500) or kind(th) is not None:
                continue       # bez sentencji, pytań i urywków
            cands.append({"id": r["judgment_id"], "sygn": r["docket_number"], "teza": th, "stems": stems(th)})
            for k in keys:
                index[k].append(len(cands) - 1)
    print(f"kandydatów: {len(cands)}; kluczy (akt, artykuł): {len(index)}", flush=True)

    path = a.wyniki / f"n2b_{a.czesc}.jsonl"
    old = {r["t"]: r for r in map(json.loads, open(path, encoding="utf-8"))} if a.zachowaj and path.exists() else {}
    out, skipped = [], Counter()
    for ji, j in enumerate(J):
        if j["czesc"] != a.czesc:
            continue
        mine = [ti for ti, t in enumerate(T) if t["j"] == ji and not is_question(t["claim"])]
        keys = basis_keys(by_id[j["id"]]["extracted_legal_bases"])
        pool = sorted({c for k in keys for c in index.get(k, [])})
        scored = []
        for c in pool:
            cd = cands[c]
            if cd["id"] == j["id"] or cd["sygn"] == j["sygnatura"]:
                continue
            if any(len(cd["stems"] & T[ti]["stems"]) / max(len(cd["stems"] | T[ti]["stems"]), 1) >= TWIN for ti in mine):
                skipped["powtórzenie własnej tezy"] += 1
                continue
            scored.append((lex_max(cd["stems"], j["cstems"]), c))
        scored.sort(reverse=True)
        keep = {ti: old[ti] for ti in mine if ti in old and kind(old[ti]["teza_obca"]) is None}
        used = {" ".join(r["teza_obca"].split()) for r in keep.values()}
        for ti in mine:
            if ti in keep:                              # z opcją --zachowaj dobre pary zostają, wymieniamy tylko odfiltrowane
                out.append(keep[ti])
                continue
            pick = next(((s, c) for s, c in scored if cands[c]["teza"] not in used), None)
            if pick is None:
                skipped["brak kandydata"] += 1
                continue
            used.add(cands[pick[1]]["teza"])
            out.append({"t": ti, "j": ji, "teza_obca": cands[pick[1]]["teza"], "sygn_obca": cands[pick[1]]["sygn"],
                        "lex_obca": round(pick[0], 4), "lex_wlasna": round(lex_max(T[ti]["stems"], j["cstems"]), 4),
                        "kandydatow": len(scored), **({"zamieniona": True} if ti in old else {})})
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    lo = sorted(r["lex_obca"] for r in out)
    lw = sorted(r["lex_wlasna"] for r in out)
    q = lambda v, p: v[int(p * (len(v) - 1))]       # noqa: E731
    print(f"par N2b: {len(out)}; wymienione: {sum(bool(r.get('zamieniona')) for r in out)}; pominięte: {dict(skipped)}")
    print(f"nakładanie obcej tezy z orzeczeniem: kwartyle {q(lo, .25)}, {q(lo, .5)}, {q(lo, .75)}; >= 0,9: {sum(x >= 0.9 for x in lo)}")
    print(f"nakładanie własnej tezy: kwartyle {q(lw, .25)}, {q(lw, .5)}, {q(lw, .75)}")
    print(f"mediana liczby kandydatów: {sorted(r['kandydatow'] for r in out)[len(out) // 2]}")


def read_pairs(a):
    return [json.loads(line) for line in open(a.wyniki / f"n2b_{a.czesc}.jsonl", encoding="utf-8")]


def step_run(a):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from pilot_weryfikatory import HFNli, Lettuce, TAU, prefill, snapshot_name, stems
    from przelicz_esg import NLICache, r4

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, str(a.repo))
    from eg import config

    config.DATA_DIR = str(a.wyniki)
    config.MODELS_DIR = str(a.modele)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)

    J, T = load_set(a)
    P = read_pairs(a)
    # dawny N2 dla tych samych tez: najbardziej podobne obce orzeczenie z tej samej części (jak w benchmark_v1.py)
    same = [i for i, j in enumerate(J) if j["czesc"] == a.czesc]
    for p in P:
        t = T[p["t"]]
        p["n2"] = max((i for i in same if i != p["j"]), key=lambda i: lex_max(t["stems"], J[i]["cstems"]))
    pairs = [(c, T[p["t"]]["claim"]) for p in P for c in J[p["j"]]["chunks"]]
    pairs += [(c, p["teza_obca"]) for p in P for c in J[p["j"]]["chunks"]]
    pairs += [(c, T[p["t"]]["claim"]) for p in P for c in J[p["n2"]]["chunks"]]
    log(f"par N2b {len(P)}; par fragment-teza {len(pairs)}")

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

    jid = np.array([p["j"] for p in P])

    def boot(stat):
        ids = np.unique(jid)
        where = {c: np.flatnonzero(jid == c) for c in ids}
        r = np.random.default_rng(a.seed)
        vals = [stat(np.concatenate([where[c] for c in r.choice(ids, len(ids))])) for _ in range(BOOT)]
        return [r4(float(np.quantile(vals, 0.025))), r4(float(np.quantile(vals, 0.975)))]

    def rate(flags):
        return {"k": int(flags.sum()), "n": int(len(flags)), "odsetek": r4(float(flags.mean())), "CI": boot(lambda ix: float(flags[ix].mean()))}

    def auc(pos, neg):
        def stat(ix):
            return float(roc_auc_score(np.r_[np.ones(len(ix)), np.zeros(len(ix))], np.r_[pos[ix], neg[ix]]))
        return {"AUROC": r4(stat(np.arange(len(pos)))), "CI": boot(stat)}

    out = {}
    for name in list(scorers) + ["leksykalny"]:
        if name == "leksykalny":
            own = np.array([p["lex_wlasna"] for p in P])
            n2b = np.array([p["lex_obca"] for p in P])
            n2 = np.array([lex_max(T[p["t"]]["stems"], J[p["n2"]]["cstems"]) for p in P])
            out[name] = {"auroc_N2b": auc(own, n2b), "auroc_N2": auc(own, n2)}
            continue
        nli = scorers[name]
        res = {k: [[nli(c, claim) for c in J[ji]["chunks"]] for ji, claim in rows] for k, rows in (
            ("own", [(p["j"], T[p["t"]]["claim"]) for p in P]), ("n2b", [(p["j"], p["teza_obca"]) for p in P]),
            ("n2", [(p["n2"], T[p["t"]]["claim"]) for p in P]))}
        s = {k: np.array([max(x["ent"] for x in r) for r in v]) for k, v in res.items()}
        f = {k: np.array([any(map(sup, r)) for r in v]) for k, v in res.items()}
        out[name] = {"wlasne": rate(f["own"]), "N2b": rate(f["n2b"]), "N2": rate(f["n2"]),
                     "auroc_N2b": auc(s["own"], s["n2b"]), "auroc_N2": auc(s["own"], s["n2"])}
        nli.save()
        log(f"{name}: policzone")

    lo = np.array([p["lex_obca"] for p in P])
    R = {"run": {"date": time.strftime("%Y-%m-%d %H:%M"), "tau": TAU, "czesc": a.czesc, "modele": meta},
         "pary": len(P), "nakladanie_obcej_mediana": r4(float(np.median(lo))), "wyniki": out}
    (a.wyniki / f"n2b_{a.czesc}.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")

    def fr(c):
        return f"{c['k']}/{c['n']} ({c['odsetek']} {c['CI']})"

    def g(c):
        return f"{c['AUROC']} {c['CI']}"
    md = [f"# N2b: obca teza o tym samym przepisie, część {a.czesc} ({R['run']['date']})", "",
          f"Par: {len(P)}. Mediana nakładania słów obcej tezy z orzeczeniem: {R['nakladanie_obcej_mediana']}; "
          f"własnej tezy: {r4(float(np.median([p['lex_wlasna'] for p in P])))}.", "",
          "Reguła stała (co najmniej jeden fragment, próg " + str(TAU) + "). „Własne”: więcej znaczy lepiej; N2 i N2b: fałszywe wsparcie, mniej znaczy lepiej. "
          "N2 to dawny poziom (własna teza, najbardziej podobne obce orzeczenie) dla tych samych tez.", "",
          "| Weryfikator | Własne | N2 | N2b | AUROC własne/N2 | AUROC własne/N2b |", "|---|---|---|---|---|---|"]
    for name, o in out.items():
        if "wlasne" in o:
            md.append(f"| {name} | {fr(o['wlasne'])} | {fr(o['N2'])} | {fr(o['N2b'])} | {g(o['auroc_N2'])} | {g(o['auroc_N2b'])} |")
        else:
            md.append(f"| {name} | - | - | - | {g(o['auroc_N2'])} | {g(o['auroc_N2b'])} |")
    md += ["", "Etykieta N2b wynika z konstrukcji i jest słabsza niż w N2: obca teza może wyrażać regułę, którą to orzeczenie też zawiera. "
               "Odsetek takich par szacuje ślepa ocena próby (n2b_ocena.md). Przedziały: bootstrap klastrowy po orzeczeniach."]
    (a.wyniki / f"n2b_{a.czesc}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    log("gotowe")


def step_sample(a):
    J, T = load_set(a)
    P = read_pairs(a)
    rng = random.Random(a.seed_proby)
    P_sorted = sorted(P, key=lambda p: p["lex_obca"])
    third = len(P_sorted) // 3
    strata = {"niskie": P_sorted[:third], "średnie": P_sorted[third:2 * third], "wysokie": P_sorted[2 * third:]}
    items = []
    from pilot_weryfikatory import stems

    def top(ji, s, k=2):
        order = sorted(range(len(J[ji]["chunks"])), key=lambda c: -(len(s & J[ji]["cstems"][c]) / len(s) if s else 0.0))[:k]
        return [J[ji]["chunks"][c] for c in sorted(order)]

    for name, pool in strata.items():
        for p in rng.sample(pool, min(a.na_warstwe, len(pool))):
            items.append({"typ": "n2b", "warstwa": name, "lex": p["lex_obca"], "teza": p["teza_obca"],
                          "fragmenty": top(p["j"], stems(p["teza_obca"]))})
    for p in rng.sample(P, a.oryginaly):
        items.append({"typ": "oryginal", "warstwa": "", "lex": p["lex_wlasna"], "teza": T[p["t"]]["claim"],
                      "fragmenty": top(p["j"], T[p["t"]]["stems"])})
    rng.shuffle(items)
    key, lines = {}, []
    for k, it in enumerate(items, 1):
        iid = f"{k:03d}"
        key[iid] = {x: it[x] for x in ("typ", "warstwa", "lex")}
        lines.append(f"### {iid}")
        lines += [f"F{n}: {' '.join(f.split())}" for n, f in enumerate(it["fragmenty"], 1)]
        lines += [f"TEZA: {' '.join(it['teza'].split())}", ""]
    (a.wyniki / "n2b_proba.txt").write_text("\n".join(lines), encoding="utf-8")
    (a.wyniki / "n2b_klucz.json").write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
    print(f"pozycji {len(items)}; wierszy {len(lines)}; znaków {sum(map(len, lines))}")


def step_summary(a):
    key = json.loads((a.wyniki / "n2b_klucz.json").read_text(encoding="utf-8"))
    groups = defaultdict(Counter)
    for line in (a.wyniki / "n2b_etykiety.tsv").read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 2 and p[0] in key:
            k = key[p[0]]
            groups[(k["typ"], k["warstwa"] or "-")][p[1].strip()] += 1
            if k["typ"] == "n2b":
                groups[("n2b", "razem")][p[1].strip()] += 1
    md = [f"# Ślepa ocena próby par N2b ({time.strftime('%Y-%m-%d %H:%M')})", "",
          "Oceniający: model językowy (Claude), bez wglądu w typ pozycji. T = wsparta, N = niewsparta, C = częściowo. "
          "Ocena z dwóch fragmentów orzeczenia o największym nakładaniu z pokazaną tezą. Etykieta z konstrukcji: N2b niewsparta, oryginał wsparty.", "",
          "| Typ | Warstwa nakładania | n | T | N | C |", "|---|---|---|---|---|---|"]
    for (typ, w), c in sorted(groups.items()):
        md.append(f"| {typ} | {w} | {sum(c.values())} | {c['T']} | {c['N']} | {c['C']} |")
    (a.wyniki / "n2b_ocena.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def step_agreement(a):
    """Decyzje weryfikatorów (reguła stała) na ocenionych parach N2b, osobno dla ocen N i T/C. Wszystko z cache."""
    from pilot_weryfikatory import TAU
    from przelicz_esg import NLICache

    J, _ = load_set(a)
    P = {" ".join(p["teza_obca"].split()): p for p in read_pairs(a)}
    key = json.loads((a.wyniki / "n2b_klucz.json").read_text(encoding="utf-8"))
    lab = {x.split("\t")[0]: x.split("\t")[1] for x in (a.wyniki / "n2b_etykiety.tsv").read_text(encoding="utf-8").splitlines() if x.strip()}
    text, cur = {}, None
    for line in (a.wyniki / "n2b_proba.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            cur = line[4:].strip()
        elif line.startswith("TEZA: "):
            text[cur] = line[6:]
    items = [(lab[i], P[text[i]]) for i in key if key[i]["typ"] == "n2b" and text[i] in P]
    names = sorted(f.name[len("bench_v1_cache_"):-5] for f in a.wyniki.glob("bench_v1_cache_*.json"))
    rows = []
    for name in names:
        cache = NLICache(a.wyniki / f"bench_v1_cache_{name}.json", None)
        dec = [(l, any(x["label"] == "entailment" and x["score"] >= TAU for x in (cache(c, p["teza_obca"]) for c in J[p["j"]]["chunks"]))) for l, p in items]
        rows.append(f"| {name} | {sum(d for l, d in dec if l == 'N')}/{sum(l == 'N' for l, d in dec)} | "
                    f"{sum(d for l, d in dec if l != 'N')}/{sum(l != 'N' for l, d in dec)} |")
    md = ["", "## Decyzje weryfikatorów na ocenionych parach (reguła stała)", "",
          f"Par dopasowanych: {len(items)}. Kolumna N: fałszywe wsparcie przy ocenie „niewsparta” (mniej znaczy lepiej). "
          "Kolumna T/C: wsparcie przy ocenie „wsparta” lub „częściowo” (tu wsparcie jest poprawne).", "",
          "| Weryfikator | Wsparte wśród N | Wsparte wśród T/C |", "|---|---|---|", *rows]
    with open(a.wyniki / "n2b_ocena.md", "a", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


def _round1(a):
    """Oceny z pierwszej próby (30 par) jako {tekst obcej tezy: (ocena, uwaga)}."""
    key = json.loads((a.wyniki / "n2b_klucz.json").read_text(encoding="utf-8"))
    lab = {x.split("\t")[0]: x.split("\t")[1:] for x in (a.wyniki / "n2b_etykiety.tsv").read_text(encoding="utf-8").splitlines() if x.strip()}
    out, cur = {}, None
    for line in (a.wyniki / "n2b_proba.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            cur = line[4:].strip()
        elif line.startswith("TEZA: ") and key[cur]["typ"] == "n2b":
            out[line[6:]] = (lab[cur][0], lab[cur][1] if len(lab[cur]) > 1 else "")
    return out


def step_sample_all(a):
    """Druga tura: wszystkie pary N2b bez oceny plus kilka oryginałów jako kontrola; trzy fragmenty na pozycję."""
    from pilot_weryfikatory import stems

    J, T = load_set(a)
    P = read_pairs(a)
    done = _round1(a)
    rng = random.Random(a.seed_proby + 1)

    def top(ji, st, k=3):
        order = sorted(range(len(J[ji]["chunks"])), key=lambda c: -(len(st & J[ji]["cstems"][c]) / len(st) if st else 0.0))[:k]
        return [J[ji]["chunks"][c] for c in sorted(order)]

    items = [{"typ": "n2b", "t": p["t"], "teza": p["teza_obca"], "fragmenty": top(p["j"], stems(p["teza_obca"]))}
             for p in P if " ".join(p["teza_obca"].split()) not in done]
    for p in rng.sample(P, a.oryginaly):
        items.append({"typ": "oryginal", "t": p["t"], "teza": T[p["t"]]["claim"], "fragmenty": top(p["j"], T[p["t"]]["stems"])})
    rng.shuffle(items)
    key, lines = {}, []
    for k, it in enumerate(items, 1):
        iid = f"{k:03d}"
        key[iid] = {"typ": it["typ"], "t": it["t"]}
        lines.append(f"### {iid}")
        lines += [f"F{n}: {' '.join(f.split())}" for n, f in enumerate(it["fragmenty"], 1)]
        lines += [f"TEZA: {' '.join(it['teza'].split())}", ""]
    (a.wyniki / "n2b_proba2.txt").write_text("\n".join(lines), encoding="utf-8")
    (a.wyniki / "n2b_klucz2.json").write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
    print(f"pozycji {len(items)} (N2b {sum(i['typ'] == 'n2b' for i in items)}); wierszy {len(lines)}; znaków {sum(map(len, lines))}")


def _norm(s: str) -> str:
    return " ".join(s.split())


def _labels(a):
    """Wszystkie dotychczasowe oceny par jako {(t, tekst obcej tezy): (ocena, uwaga)} oraz licznik kontroli."""
    store, ctrl = {}, Counter()
    saved = a.wyniki / f"n2b_{a.czesc}_ocenione.jsonl"
    if saved.exists():
        for r in map(json.loads, open(saved, encoding="utf-8")):
            if r.get("ocena"):
                store[(r["t"], _norm(r["teza_obca"]))] = (r["ocena"], r.get("uwaga", ""))
    for kf in sorted(a.wyniki.glob("n2b_klucz[3-9].json")):
        n = kf.stem[-1]
        key = json.loads(kf.read_text(encoding="utf-8"))
        for line in (a.wyniki / f"n2b_etykiety{n}.tsv").read_text(encoding="utf-8").splitlines():
            q = line.split("\t")
            if len(q) >= 2 and q[0] in key:
                k = key[q[0]]
                if k["typ"] == "n2b":
                    store[(k["t"], _norm(k["teza"]))] = (q[1].strip(), q[2].strip() if len(q) > 2 else "")
                else:
                    ctrl[q[1].strip()] += 1
    return store, ctrl


def step_sample_new(a):
    """Kolejna tura (od 3): pary bez oceny plus kilka oryginałów jako kontrola; trzy fragmenty na pozycję."""
    from pilot_weryfikatory import stems

    J, T = load_set(a)
    P = read_pairs(a)
    store, _ = _labels(a)
    rng = random.Random(a.seed_proby + a.tura)

    def top(ji, st, k=3):
        order = sorted(range(len(J[ji]["chunks"])), key=lambda c: -(len(st & J[ji]["cstems"][c]) / len(st) if st else 0.0))[:k]
        return [J[ji]["chunks"][c] for c in sorted(order)]

    items = [{"typ": "n2b", "t": p["t"], "teza": p["teza_obca"], "fragmenty": top(p["j"], stems(p["teza_obca"]))}
             for p in P if (p["t"], _norm(p["teza_obca"])) not in store]
    for p in rng.sample(P, min(a.oryginaly, len(P))):
        items.append({"typ": "oryginal", "t": p["t"], "teza": T[p["t"]]["claim"], "fragmenty": top(p["j"], T[p["t"]]["stems"])})
    rng.shuffle(items)
    key, lines = {}, []
    for k, it in enumerate(items, 1):
        iid = f"{k:03d}"
        key[iid] = {"typ": it["typ"], "t": it["t"], "teza": it["teza"]}
        lines.append(f"### {iid}")
        lines += [f"F{n}: {' '.join(f.split())}" for n, f in enumerate(it["fragmenty"], 1)]
        lines += [f"TEZA: {' '.join(it['teza'].split())}", ""]
    (a.wyniki / f"n2b_proba{a.tura}.txt").write_text("\n".join(lines), encoding="utf-8")
    (a.wyniki / f"n2b_klucz{a.tura}.json").write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
    print(f"tura {a.tura}: pozycji {len(items)} (N2b {sum(i['typ'] == 'n2b' for i in items)}); wierszy {len(lines)}; znaków {sum(map(len, lines))}")


def step_labelled(a):
    """Łączy obie tury ocen i liczy weryfikatory na parach N2b z ocenami (wszystko z cache)."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from pilot_weryfikatory import TAU, stems
    from przelicz_esg import NLICache, r4

    J, T = load_set(a)
    P = read_pairs(a)
    store, ctrl = _labels(a)
    if not store:                                       # pierwsze uruchomienie: tury 1 i 2 ze starych plików
        r1 = _round1(a)
        key2 = json.loads((a.wyniki / "n2b_klucz2.json").read_text(encoding="utf-8"))
        lab2 = {x.split("\t")[0]: x.split("\t")[1:] for x in (a.wyniki / "n2b_etykiety2.tsv").read_text(encoding="utf-8").splitlines() if x.strip()}
        r2 = {key2[i]["t"]: v for i, v in lab2.items() if key2[i]["typ"] == "n2b"}
        ctrl = Counter(v[0] for i, v in lab2.items() if key2[i]["typ"] == "oryginal")
        for p in P:
            v = r1.get(_norm(p["teza_obca"])) or r2.get(p["t"])
            if v:
                store[(p["t"], _norm(p["teza_obca"]))] = (v[0], v[1] if len(v) > 1 else "")
    for p in P:
        p["ocena"], p["uwaga"] = store.get((p["t"], _norm(p["teza_obca"])), (None, ""))
    missing = sum(p["ocena"] is None for p in P)
    (a.wyniki / f"n2b_{a.czesc}_ocenione.jsonl").write_text(
        "\n".join(json.dumps({k: p[k] for k in ("t", "j", "teza_obca", "sygn_obca", "lex_obca", "lex_wlasna", "ocena", "uwaga")}, ensure_ascii=False)
                  for p in P) + "\n", encoding="utf-8")
    P = [p for p in P if p["ocena"]]
    lab = np.array([p["ocena"] for p in P])
    jid = np.array([p["j"] for p in P])
    names = sorted(f.name[len("bench_v1_cache_"):-5] for f in a.wyniki.glob("bench_v1_cache_*.json"))

    def boot(stat, mask):
        ids = np.unique(jid[mask])
        where = {c: np.flatnonzero(mask & (jid == c)) for c in ids}
        r = np.random.default_rng(a.seed)
        vals = []
        for _ in range(BOOT):
            v = stat(np.concatenate([where[c] for c in r.choice(ids, len(ids))]))
            if v is not None:
                vals.append(v)
        return [r4(float(np.quantile(vals, 0.025))), r4(float(np.quantile(vals, 0.975)))] if vals else None

    def rate(flags, mask):
        return f"{int(flags[mask].sum())}/{int(mask.sum())} ({r4(float(flags[mask].mean()))} {boot(lambda ix: float(flags[ix].mean()), mask)})" if mask.any() else "-"

    def auc_unpaired(score, pos, neg):
        both = pos | neg

        def stat(ix):
            y = pos[ix].astype(int)
            return float(roc_auc_score(y, score[ix])) if 0 < y.sum() < len(y) else None
        return f"{r4(stat(np.flatnonzero(both)))} {boot(stat, both)}"

    def auc_paired(own, other, mask):
        def stat(ix):
            return float(roc_auc_score(np.r_[np.ones(len(ix)), np.zeros(len(ix))], np.r_[own[ix], other[ix]]))
        return f"{r4(stat(np.flatnonzero(mask)))} {boot(stat, mask)}"

    isN, isT = lab == "N", lab == "T"
    rows = []
    for name in names + ["leksykalny"]:
        if name == "leksykalny":
            own = np.array([p["lex_wlasna"] for p in P])
            oth = np.array([p["lex_obca"] for p in P])
            rows.append(f"| {name} | - | - | - | {auc_paired(own, oth, isN)} | {auc_unpaired(oth, isT, isN)} |")
            continue
        cache = NLICache(a.wyniki / f"bench_v1_cache_{name}.json", None)
        sup = lambda x: x["label"] == "entailment" and x["score"] >= TAU      # noqa: E731
        ro = [[cache(c, T[p["t"]]["claim"]) for c in J[p["j"]]["chunks"]] for p in P]
        rf = [[cache(c, p["teza_obca"]) for c in J[p["j"]]["chunks"]] for p in P]
        own_s, oth_s = (np.array([max(x["ent"] for x in r) for r in rr]) for rr in (ro, rf))
        own_f, oth_f = (np.array([any(map(sup, r)) for r in rr]) for rr in (ro, rf))
        rows.append(f"| {name} | {rate(own_f, np.ones(len(P), bool))} | {rate(oth_f, isN)} | {rate(oth_f, isT)} | "
                    f"{auc_paired(own_s, oth_s, isN)} | {auc_unpaired(oth_s, isT, isN)} |")
    c = Counter(lab)
    md = [f"# N2b z ocenami par, część {a.czesc} ({time.strftime('%Y-%m-%d %H:%M')})", "",
          f"Par ocenionych: {len(P)} (bez oceny: {missing}). Oceny: niewsparta {c['N']}, wsparta {c['T']}, częściowo {c['C']}. "
          f"Kontrola (oryginały w turach od 3.): {dict(ctrl)}; w turze 2: 6 z 6 wsparte.", "",
          "Oceniający: model językowy (Claude), na ślepo; pierwsza tura 30 par z dwóch fragmentów, druga z trzech. To nie jest ocena ludzka.", "",
          "Reguła stała (co najmniej jeden fragment, próg " + str(TAU) + "). Pary ocenione „częściowo” pominięte w kolumnach N i T.", "",
          "| Weryfikator | Własna teza wsparta | Obca niewsparta: fałszywe wsparcie | Obca wsparta: trafne wsparcie | AUROC własna / obca niewsparta | AUROC obca wsparta / obca niewsparta |",
          "|---|---|---|---|---|---|", *rows, "",
          "Ostatnia kolumna porównuje wyłącznie obce tezy (wsparte z niewspartymi), więc żadna nie jest przepisana z orzeczenia. "
          "Przedziały: bootstrap klastrowy po orzeczeniach."]
    (a.wyniki / f"n2b_{a.czesc}_ocenione.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("krok", choices=["buduj", "licz", "proba", "podsumuj", "zgodnosc", "proba2", "probaN", "ocenione"])
    ap.add_argument("--zbior", type=Path)
    ap.add_argument("--metadane", type=Path)
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--czesc", default="dev", choices=["dev", "test"])
    ap.add_argument("--modele", type=Path)
    ap.add_argument("--wyniki", required=True, type=Path)
    ap.add_argument("--nli", action="append", default=[], metavar="NAZWA=FOLDER")
    ap.add_argument("--lettuce", action="append", default=[], metavar="NAZWA=FOLDER")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seed-proby", type=int, default=11)
    ap.add_argument("--na-warstwe", type=int, default=10)
    ap.add_argument("--oryginaly", type=int, default=6)
    ap.add_argument("--tura", type=int, default=3)
    ap.add_argument("--zachowaj", action="store_true", help="buduj: zostaw dobre pary, wymień tylko odfiltrowane")
    a = ap.parse_args(argv)
    {"buduj": step_build, "licz": step_run, "proba": step_sample, "podsumuj": step_summary, "zgodnosc": step_agreement, "proba2": step_sample_all, "probaN": step_sample_new, "ocenione": step_labelled}[a.krok](a)


if __name__ == "__main__":
    main()
