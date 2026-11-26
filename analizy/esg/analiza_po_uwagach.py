"""Analizy eksploracyjne po uwagach promotora (26.11.2026).

Część testowa została zużyta w przebiegu końcowym, więc nic tutaj nie potwierdza hipotez.
Skrypt nie zmienia plików zamrożonych: importuje `construct` z `przebieg_koncowy.py` i czyta
cache weryfikatorów z przebiegu końcowego (brak pary w cache kończy się błędem, nic nie jest liczone od nowa).
Macierz wag bootstrapu powstaje z tego samego ziarna co w przebiegu końcowym, więc losowania są te same.

1. N2b: sparowana różnica AUROC bge-m3 minus liczenie słów (uwaga 3).
2. N3 na wspólnym mianowniku: mutanty tez wspartych w oryginale przez wszystkie pięć weryfikatorów (uwaga 12).
3. Kontrola zgodności z `koncowy_test.json` (te same liczby co w pracy).

Użycie (z folderu `_zrodla`):
  python analizy/esg/analiza_po_uwagach.py --zbior dane_zewnetrzne/juddges_pl_nsa/zbior_test2.jsonl \
      --repo ~/Documents/praca/evidence_graph --wyniki wyniki/esg/koncowy
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import n2b  # noqa: E402
from pilot_weryfikatory import TAU  # noqa: E402
from przebieg_koncowy import CACHE, VERIFIERS, construct  # noqa: E402
from przelicz_esg import NLICache  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zbior", type=Path, required=True)
    ap.add_argument("--czesc", default="test")
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--wyniki", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args(argv)
    a.repo = a.repo.expanduser()

    J, T, M, P = construct(a)
    nJ = len(J)
    jt = np.array([t["j"] for t in T])
    mt = np.array([m["t"] for m in M])
    ops = np.array([m["op"] for m in M])
    changing = ops != "neutralna"
    labels, _ = n2b._labels(SimpleNamespace(wyniki=a.wyniki, czesc=a.czesc))
    lab = np.array([labels.get((p["t_n2b"], " ".join(p["text"].split())), (None, ""))[0] or "-" for p in P])
    pt = np.array([p["t"] for p in P], dtype=int)
    isN = lab == "N"

    def sup(x):
        return x["label"] == "entailment" and x["score"] >= TAU

    S = {"leksykalny": {"own": np.array([t["lex"]["own"] for t in T]), "mut": np.array([m["lex"] for m in M]),
                        "n2b": np.array([p["lex"] for p in P])}}
    for name in VERIFIERS:
        nli = NLICache(a.wyniki / CACHE.format(name), None)
        d = {}
        for key, rows in (("own", [(t["j"], t["claim"]) for t in T]), ("mut", [(T[m["t"]]["j"], m["text"]) for m in M]),
                          ("n2b", [(T[p["t"]]["j"], p["text"]) for p in P])):
            res = [[nli(c, claim) for c in J[ji]["chunks"]] for ji, claim in rows]
            d[key] = np.array([max(x["ent"] for x in r) for r in res])
            d[key + "_f"] = np.array([any(map(sup, r)) for r in res])
        S[name] = d
        print(f"{name}: wczytane", flush=True)

    # te same losowania co w przebiegu końcowym
    W = np.random.default_rng(a.seed).multinomial(nJ, np.ones(nJ) / nJ, size=a.boot).astype(float)
    wm = W[:, jt[mt]]
    wp = W[:, jt[pt]]

    def rate(flags, w):
        f = flags.astype(float)
        den = w.sum(1)
        return float(f.mean()), np.where(den > 0, (w * f).sum(1) / np.where(den > 0, den, 1), np.nan)

    def auc(pos, neg, wpos, wneg):
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        s = np.r_[pos, neg]
        vals = np.full(a.boot, np.nan)
        for b in range(a.boot):
            w = np.r_[wpos[b], wneg[b]]
            if w[:len(pos)].sum() > 0 and w[len(pos):].sum() > 0:
                vals[b] = roc_auc_score(y, s, sample_weight=w)
        return float(roc_auc_score(y, s)), vals

    def ci(vals, level=95):
        lo = (100 - level) / 2
        return [round(float(np.nanpercentile(vals, lo)), 4), round(float(np.nanpercentile(vals, 100 - lo)), 4)]

    out = {"run": {"data": time.strftime("%Y-%m-%d %H:%M"), "bootstrap": a.boot, "seed": a.seed, "uwaga": "eksploracyjne"}}

    # 1. N2b: AUROC własne/N2b niewsparte i sparowana różnica
    A = {n: auc(S[n]["own"][pt[isN]], S[n]["n2b"][isN], wp[:, isN], wp[:, isN]) for n in VERIFIERS + ["leksykalny"]}
    dif = A["nli_bge_m3"][0] - A["leksykalny"][0], A["nli_bge_m3"][1] - A["leksykalny"][1]
    out["n2b"] = {"pary_niewsparte": int(isN.sum()), "oceny": dict(Counter(lab.tolist())),
                  "auroc": {n: {"ocena": round(v[0], 4), "CI95": ci(v[1])} for n, v in A.items()},
                  "roznica_bge_minus_slowa": {"ocena": round(dif[0], 4), "CI95": ci(dif[1]), "CI99": ci(dif[1], 99),
                                              "udzial_losowan_ponizej_zera": round(float(np.nanmean(dif[1] <= 0)), 4)}}

    # 2. N3 na wspólnym mianowniku
    common_t = np.all([S[n]["own_f"] for n in VERIFIERS], axis=0)          # tezy wsparte w oryginale przez wszystkich
    base = changing & common_t[mt]
    out["n3_wspolne"] = {"tezy": int(common_t.sum()), "tezy_wszystkie": len(T), "mutanty": int(base.sum()),
                         "orzeczenia": int(len(set(jt[common_t].tolist()))),
                         "odsetek_wspartych": {n: {"ocena": round(rate(S[n]["mut_f"][base], wm[:, base])[0], 4),
                                                   "CI95": ci(rate(S[n]["mut_f"][base], wm[:, base])[1])} for n in VERIFIERS}}
    out["n3_wspolne"]["wedlug_operatora"] = {op: {n: [int(S[n]["mut_f"][base & (ops == op)].sum()), int((base & (ops == op)).sum())]
                                                  for n in VERIFIERS} for op in sorted(set(ops[base].tolist()))}
    # mianowniki własne (jak w pracy) dla porównania
    out["n3_wlasne"] = {n: {"ocena": round(float(S[n]["mut_f"][changing & S[n]["own_f"][mt]].mean()), 4),
                            "n": int((changing & S[n]["own_f"][mt]).sum())} for n in VERIFIERS}

    # 4. N2b na parach niewspartych według obu oceniających (jeśli jest ocena drugiego oceniającego)
    sf = a.wyniki / "sedzia_bielik11b.json"
    if sf.exists():
        sedzia = json.loads(sf.read_text(encoding="utf-8")).get("n2b", {})
        klucz = json.loads((a.wyniki / "n2b_klucz3.json").read_text(encoding="utf-8"))
        drugi = {(k["t"], " ".join(k["teza"].split())): sedzia[i]["ocena"] for i, k in klucz.items() if k["typ"] == "n2b" and i in sedzia}
        lab2 = np.array([drugi.get((p["t_n2b"], " ".join(p["text"].split())), "-") for p in P])
        both = isN & (lab2 == "N")
        R4 = {n: rate(S[n]["n2b_f"][both], wp[:, both]) for n in VERIFIERS}
        A4 = {n: auc(S[n]["own"][pt[both]], S[n]["n2b"][both], wp[:, both], wp[:, both]) for n in VERIFIERS + ["leksykalny"]}
        A2 = auc(S["leksykalny"]["own"], np.array([t["lex"]["n2"] for t in T]), W[:, jt], W[:, jt])
        out["n2b_obaj"] = {"pary": int(both.sum()), "drugi_oceny": dict(Counter(lab2.tolist())),
                           "falszywe_wsparcie": {n: {"ocena": round(v[0], 4), "CI95": ci(v[1])} for n, v in R4.items()},
                           "H5_roznice_CI99": {n: {"ocena": round(R4[n][0] - R4["nli_bge_m3"][0], 4), "CI99": ci(R4[n][1] - R4["nli_bge_m3"][1], 99)}
                                               for n in VERIFIERS if n != "nli_bge_m3"},
                           "auroc": {n: {"ocena": round(v[0], 4), "CI95": ci(v[1])} for n, v in A4.items()},
                           "H5_slowa_N2_minus_N2b_CI99": {"ocena": round(A2[0] - A4["leksykalny"][0], 4), "CI99": ci(A2[1] - A4["leksykalny"][1], 99)},
                           "bge_minus_slowa": {"ocena": round(A4["nli_bge_m3"][0] - A4["leksykalny"][0], 4),
                                               "CI95": ci(A4["nli_bge_m3"][1] - A4["leksykalny"][1]),
                                               "CI99": ci(A4["nli_bge_m3"][1] - A4["leksykalny"][1], 99)}}

    # 3. kontrola zgodności z przebiegiem końcowym
    ref = json.loads((a.wyniki / f"koncowy_{a.czesc}.json").read_text(encoding="utf-8"))
    hyp = {h["warunek"]: h["ocena"] for h in ref["hipotezy"]}
    checks = {"H3 bge-m3 (mianownik własny)": (out["n3_wlasne"]["nli_bge_m3"]["ocena"], hyp["mutanty przepuszczone przez nli_bge_m3 > 0,50"]),
              "N2b par": (len(P), ref["liczby"]["n2b_pary"]),
              "AUROC N2b bge-m3 (tabela 4)": (round(A["nli_bge_m3"][0], 3), 0.891),
              "AUROC N2b liczenie słów (tabela 4)": (round(A["leksykalny"][0], 3), 0.795)}
    out["kontrola"] = {k: {"teraz": v[0], "wczesniej": v[1], "zgodne": abs(v[0] - v[1]) < 1e-3} for k, v in checks.items()}

    (a.wyniki / "po_uwagach.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# Analizy po uwagach promotora (eksploracyjne, {out['run']['data']})", "",
          f"Bootstrap po orzeczeniach, {a.boot} losowań, ziarno {a.seed} (te same losowania co w `koncowy_test`).", "",
          "## Kontrola zgodności z przebiegiem końcowym", "", "| Wielkość | Teraz | W przebiegu końcowym | Zgodne |", "|---|---|---|---|"]
    md += [f"| {k} | {v['teraz']} | {v['wczesniej']} | {'tak' if v['zgodne'] else 'NIE'} |" for k, v in out["kontrola"].items()]
    r = out["n2b"]["roznica_bge_minus_slowa"]
    md += ["", "## 1. N2b: AUROC własne / obca teza niewsparta", "",
           f"Pozytywy: te same {int(isN.sum())} orzeczeń z własną tezą; negatywy: {int(isN.sum())} par ocenionych jako niewsparte.", "",
           "| System | AUROC | 95% CI |", "|---|---|---|"]
    md += [f"| {n} | {v['ocena']:.3f} | {v['CI95']} |" for n, v in out["n2b"]["auroc"].items()]
    md += ["", f"Różnica bge-m3 minus liczenie słów: {r['ocena']:.3f}, 95% CI {r['CI95']}, 99% CI {r['CI99']}; "
               f"odsetek losowań z różnicą ≤ 0: {r['udzial_losowan_ponizej_zera']}.", "",
           "## 2. N3 na wspólnym mianowniku", "",
           f"Tezy wsparte w oryginale przez wszystkie pięć weryfikatorów: {out['n3_wspolne']['tezy']} z {len(T)} "
           f"({out['n3_wspolne']['orzeczenia']} orzeczeń); ich mutanty zmieniające sens: {out['n3_wspolne']['mutanty']}.", "",
           "| Weryfikator | Wspólny mianownik | 95% CI | Mianownik własny (praca) | n własne |", "|---|---|---|---|---|"]
    md += [f"| {n} | {v['ocena']:.3f} | {v['CI95']} | {out['n3_wlasne'][n]['ocena']:.3f} | {out['n3_wlasne'][n]['n']} |"
           for n, v in out["n3_wspolne"]["odsetek_wspartych"].items()]
    md += ["", "Według operatora (wsparte / wszystkie, wspólny mianownik):", "", "| Operator | " + " | ".join(VERIFIERS) + " |",
           "|---|" + "---|" * len(VERIFIERS)]
    md += [f"| {op} | " + " | ".join(f"{x[0]}/{x[1]}" for x in v.values()) + " |" for op, v in out["n3_wspolne"]["wedlug_operatora"].items()]
    if "n2b_obaj" in out:
        o = out["n2b_obaj"]
        md += ["", "## 3. N2b na parach niewspartych według obu oceniających (Claude i Bielik)", "",
               f"Par: {o['pary']} (z {int(isN.sum())} niewspartych według Claude'a); oceny Bielika na 120 parach: {o['drugi_oceny']}.", "",
               "| Weryfikator | Fałszywe wsparcie | 95% CI | AUROC własne/N2b | 95% CI |", "|---|---|---|---|---|"]
        md += [f"| {n} | {o['falszywe_wsparcie'][n]['ocena']:.3f} | {o['falszywe_wsparcie'][n]['CI95']} | {o['auroc'][n]['ocena']:.3f} | {o['auroc'][n]['CI95']} |"
               for n in VERIFIERS]
        md += [f"| leksykalny | - | - | {o['auroc']['leksykalny']['ocena']:.3f} | {o['auroc']['leksykalny']['CI95']} |", "",
               "Warunki H5 na tych parach (99% CI): " + "; ".join(f"{n} minus bge-m3 {v['ocena']:.3f} {v['CI99']}" for n, v in o["H5_roznice_CI99"].items())
               + f"; liczenie słów N2 minus N2b {o['H5_slowa_N2_minus_N2b_CI99']['ocena']:.3f} {o['H5_slowa_N2_minus_N2b_CI99']['CI99']}.",
               f"Różnica AUROC bge-m3 minus liczenie słów: {o['bge_minus_slowa']['ocena']:.3f}, 95% CI {o['bge_minus_slowa']['CI95']}, 99% CI {o['bge_minus_slowa']['CI99']}."]
    (a.wyniki / "po_uwagach.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
