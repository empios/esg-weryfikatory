"""Inne reguły łączenia wyników po fragmentach (analiza eksploracyjna po drugiej rundzie uwag promotora, 7.12.2026).

Pytanie: czy wada modelu z pilotażu znika przy innej regule niż reguła ESG ("co najmniej jeden fragment
z wynikaniem i prawdopodobieństwem co najmniej 0,6")? Skrypt czyta tylko cache weryfikatorów z przebiegu
końcowego (brak pary w cache kończy się błędem, żaden model nie jest uruchamiany) i importuje `construct`
z `przebieg_koncowy.py`, więc pary są te same co w pracy. Część testowa została zużyta w przebiegu końcowym,
więc wynik jest eksploracyjny.

Reguły decyzji (odsetek tez uznanych za wsparte):
  esg        co najmniej jeden fragment wspiera (etykieta wynikania, p >= 0,6): reguła z pracy
  dwa        co najmniej dwa fragmenty wspierają
  top3       średnia wyniku z trzech najlepszych fragmentów >= 0,6
  weto       reguła esg i żaden fragment nie przeczy (etykieta sprzeczności, p >= 0,6); tylko modele trójklasowe
Wyniki tezy do AUROC: max (jak w pracy), średnia z trzech najlepszych fragmentów, średnia ze wszystkich fragmentów.
Na N3 mianownikiem są zmienione wersje tez, które dana reguła uznała w oryginale za wsparte (jak w pracy).

Użycie (z katalogu głównego repozytorium, po rozpakowaniu wyników weryfikatorów):
  python analizy/esg/reguly_laczenia.py --zbior dane/juddges_pl_nsa/zbior_test2.jsonl \
      --repo . --wyniki wyniki/esg/koncowy
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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

TROJKLASOWE = {"nli_2mil7", "nli_mnli_xnli"}
REGULY = ["esg", "dwa", "top3", "weto"]
AGREGACJE = ["max", "top3", "srednia"]
POZIOMY = ["own", "n1", "n2", "mut", "n2b"]


class Strict(NLICache):
    def __call__(self, premise, hypothesis):
        import hashlib
        key = hashlib.sha1((premise + "␞" + hypothesis).encode("utf-8")).hexdigest()
        if key not in self.data:
            raise KeyError(f"brak pary w cache {self.path.name}")
        return self.data[key]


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

    rows = {"own": [(t["j"], t["claim"]) for t in T], "n1": [(t["n1"], t["claim"]) for t in T],
            "n2": [(t["n2"], t["claim"]) for t in T], "mut": [(T[m["t"]]["j"], m["text"]) for m in M],
            "n2b": [(T[p["t"]]["j"], p["text"]) for p in P]}

    def sup(x):
        return x["label"] == "entailment" and x["score"] >= TAU

    def con(x):
        return x["label"] == "contradiction" and x["score"] >= TAU

    W = np.random.default_rng(a.seed).multinomial(nJ, np.ones(nJ) / nJ, size=a.boot).astype(float)
    wts = {"own": W[:, jt], "n1": W[:, jt], "n2": W[:, jt], "mut": W[:, jt[mt]], "n2b": W[:, jt[pt]]}

    def rate(flags, w):
        f = flags.astype(float)
        den = w.sum(1)
        vals = np.where(den > 0, (w * f).sum(1) / np.where(den > 0, den, 1), np.nan)
        return float(f.mean()), [round(float(np.nanpercentile(vals, 2.5)), 4), round(float(np.nanpercentile(vals, 97.5)), 4)]

    def auc(pos, neg):
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        return round(float(roc_auc_score(y, np.r_[pos, neg])), 6)

    out = {"run": {"data": time.strftime("%Y-%m-%d %H:%M"), "bootstrap": a.boot, "seed": a.seed, "uwaga": "eksploracyjne"},
           "reguly": {}, "auroc": {}}
    for name in VERIFIERS:
        nli = Strict(a.wyniki / CACHE.format(name), None)
        F, Sc = {}, {}
        for lvl, rr in rows.items():
            res = [[nli(c, claim) for c in J[ji]["chunks"]] for ji, claim in rr]
            ent = [np.sort(np.array([x["ent"] for x in r]))[::-1] for r in res]
            nsup = np.array([sum(map(sup, r)) for r in res])
            ncon = np.array([sum(map(con, r)) for r in res])
            top3 = np.array([e[:3].mean() for e in ent])
            F[lvl] = {"esg": nsup >= 1, "dwa": nsup >= 2, "top3": top3 >= TAU, "weto": (nsup >= 1) & (ncon == 0)}
            Sc[lvl] = {"max": np.array([e[0] for e in ent]), "top3": top3, "srednia": np.array([e.mean() for e in ent])}
        R = {}
        for rule in REGULY:
            if rule == "weto" and name not in TROJKLASOWE:
                continue
            base = changing & F["own"][rule][mt]
            R[rule] = {"own": rate(F["own"][rule], wts["own"]), "n1": rate(F["n1"][rule], wts["n1"]),
                       "n2": rate(F["n2"][rule], wts["n2"]),
                       "n3": rate(F["mut"][rule][base], wts["mut"][:, base]) + (int(base.sum()),),
                       "n2b": rate(F["n2b"][rule][isN], wts["n2b"][:, isN])}
        out["reguly"][name] = R
        A = {}
        for ag in AGREGACJE:
            s = Sc
            A[ag] = {"n1": auc(s["own"][ag], s["n1"][ag]), "n2": auc(s["own"][ag], s["n2"][ag]),
                     "n3": auc(s["own"][ag][mt[changing]], s["mut"][ag][changing]),
                     "n2b": auc(s["own"][ag][pt[isN]], s["n2b"][ag][isN])}
        out["auroc"][name] = A
        print(f"{name}: policzone", flush=True)

    # kontrola: reguła esg i AUROC max muszą dać liczby z tabel 3 i 4
    ref = json.loads((a.wyniki / f"koncowy_{a.czesc}.json").read_text(encoding="utf-8"))
    out["kontrola"] = {"esg_n1_2mil7": out["reguly"]["nli_2mil7"]["esg"]["n1"][0],
                       "esg_n1_bge": out["reguly"]["nli_bge_m3"]["esg"]["n1"][0],
                       "auroc_max_n1_bge": out["auroc"]["nli_bge_m3"]["max"]["n1"],
                       "auroc_max_n3_bge": out["auroc"]["nli_bge_m3"]["max"]["n3"],
                       "auroc_max_n2b_bge": out["auroc"]["nli_bge_m3"]["max"]["n2b"]}
    (a.wyniki / "reguly_laczenia.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    md = [f"# Inne reguły łączenia wyników po fragmentach (eksploracyjne, {out['run']['data']})", "",
          "Odsetek tez uznanych za wsparte; w nawiasie 95% CI z bootstrapu po orzeczeniach (te same losowania co w przebiegu końcowym).", "",
          "| Weryfikator | Reguła | Własne | N1 | N2 | N3 (n) | N2b niewsparte |", "|---|---|---|---|---|---|---|"]
    for name, R in out["reguly"].items():
        for rule, r in R.items():
            md.append(f"| {name} | {rule} | {r['own'][0]:.3f} {r['own'][1]} | {r['n1'][0]:.3f} {r['n1'][1]} | {r['n2'][0]:.3f} {r['n2'][1]} | "
                      f"{r['n3'][0]:.3f} {r['n3'][1]} ({r['n3'][2]}) | {r['n2b'][0]:.3f} {r['n2b'][1]} |")
    md += ["", "## AUROC (ocena punktowa)", "", "| Weryfikator | Wynik tezy | Własne/N1 | Własne/N2 | Oryginał/zmieniona | Własne/N2b |", "|---|---|---|---|---|---|"]
    for name, A in out["auroc"].items():
        for ag, v in A.items():
            md.append(f"| {name} | {ag} | {v['n1']:.3f} | {v['n2']:.3f} | {v['n3']:.3f} | {v['n2b']:.3f} |")
    md += ["", "Kontrola z tabelami 3 i 4: " + ", ".join(f"{k} = {v}" for k, v in out["kontrola"].items())]
    (a.wyniki / "reguly_laczenia.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
