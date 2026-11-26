"""Drugi oceniający: lokalny model językowy na tych samych pozycjach, które ocenił Claude (uwaga 10 promotora).

Analiza eksploracyjna, dodana 26.11.2026. Model widzi dokładnie to, co widział pierwszy oceniający
(pliki `n2b_proba3.txt` i `kontrola_proba.txt`: te same fragmenty i ta sama teza, bez typu pozycji
i bez wyników weryfikatorów) i dostaje kryteria pierwszej oceny zapisane jako polecenie (RUBRYKA). Polecenie poprawiono raz, po próbie
na 9 pozycjach (pierwotnie wsparcie i forma w jednym zapytaniu; w definicji N brakowało tezy sprzecznej
z fragmentami, którą pierwszy oceniający oznaczał jako N), i dopiero potem oceniono wszystkie pozycje.
Łączy się wyłącznie z serwerem lokalnym. Nie zmienia plików zamrożonych ani etykiet pierwszego oceniającego.

Kroki:
  ocen       -> <wyniki>/sedzia_<etykieta>.json: {"n2b": {id: {...}}, "kontrola": {id: {...}}}
  zgodnosc   -> <wyniki>/drugi_oceniajacy.md/.json: kappa Cohena i macierze pomyłek względem ocen Claude'a

Użycie (z folderu `_zrodla`):
  python analizy/esg/drugi_oceniajacy.py ocen --wyniki wyniki/esg/koncowy --url http://127.0.0.1:8011 \
      --model Bielik-11B-v3.1-Instruct-MLX-8bit --etykieta bielik11b
  python analizy/esg/drugi_oceniajacy.py zgodnosc --wyniki wyniki/esg/koncowy --etykieta bielik11b
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

SYSTEM = ("Jesteś prawnikiem, który sprawdza, czy fragmenty orzeczenia sądu administracyjnego wyrażają podaną tezę. "
          "Odpowiadasz krótko, w podanym formacie.")
RUBRYKA = """Przeczytaj fragmenty orzeczenia i tezę. Oceń, czy fragmenty wyrażają treść tezy. Oceniasz tylko pokazane fragmenty, nie całe orzeczenie.

T, wsparta: fragmenty wyrażają całą treść tezy, dosłownie albo prawie dosłownie, albo stosują regułę wyrażoną w tezie.
C, częściowo: fragmenty wyrażają rdzeń tezy, ale brakuje istotnego elementu tezy albo element ten jest inny; także gdy nie da się tego rozstrzygnąć.
N, niewsparta: fragmenty dotyczą innego przepisu albo innej kwestii, nie formułują reguły z tezy, przedstawiają ją tylko jako stanowisko strony lub organu, które sąd odrzucił, albo teza jest sprzeczna z fragmentami (np. odwrócone przeczenie, inny zakres, „musi” zamiast „może”, inny numer przepisu, rok albo data); także gdy tekst tezy nie jest tezą.

{fragmenty}
TEZA: {teza}

Odpowiedz wyłącznie jedną literą: T, C albo N."""
SYSTEM_F = "Jesteś redaktorem tekstów prawniczych. Odpowiadasz jednym słowem."
RUBRYKA_F = """Czy poniższe zdanie jest poprawne językowo? Oceniasz tylko gramatykę i sens zdania, nie jego zgodność z prawem.

ok: zdanie jest gramatyczne i ma sens.
zla: zdanie jest niegramatyczne, zawiera zniekształcone słowo albo jest bez sensu.

ZDANIE: {teza}

Odpowiedz wyłącznie jednym słowem: ok albo zla."""

ZRODLA = {"n2b": ("n2b_proba3.txt", "n2b_klucz3.json", "n2b_etykiety3.tsv"),
          "kontrola": ("kontrola_proba.txt", "kontrola_klucz.json", "kontrola_etykiety.tsv")}


def items(path: Path) -> dict:
    """{id: (lista fragmentów, teza)} z pliku próby."""
    out = {}
    for block in path.read_text(encoding="utf-8").split("### ")[1:]:
        lines = block.strip().split("\n")
        frs = [ln.split(": ", 1)[1] for ln in lines[1:] if re.match(r"F\d+: ", ln)]
        teza = next(ln.split(": ", 1)[1] for ln in lines if ln.startswith("TEZA: "))
        out[lines[0].strip()] = (frs, teza)
    return out


def chat(url, model, system, prompt):
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": 8,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return (json.load(r)["choices"][0]["message"].get("content") or "").strip()


def ask(url, model, frs, teza):
    """Dwa osobne zapytania: wsparcie (fragmenty i teza) oraz forma (sama teza)."""
    t = chat(url, model, SYSTEM, RUBRYKA.format(fragmenty="\n".join(f"F{i}: {f}" for i, f in enumerate(frs, 1)), teza=teza))
    m = re.match(r"\W*([TCN])\b", t.upper())
    tf = chat(url, model, SYSTEM_F, RUBRYKA_F.format(teza=teza)).lower()
    forma = "zla" if re.search(r"\bz[lł]a\b", tf) else "ok" if re.search(r"\bok\b", tf) else "?"
    return {"ocena": m.group(1) if m else "?", "forma": forma, "surowe": t[:40], "surowe_forma": tf[:20]}


def step_rate(a):
    if not re.match(r"https?://(127\.0\.0\.1|localhost)(:\d+)?/?$", a.url):
        raise SystemExit("Dozwolony jest wyłącznie lokalny serwer.")
    f = a.wyniki / f"sedzia_{a.etykieta}.json"
    out = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    out.setdefault("_meta", {"model": a.model, "temperatura": 0, "rubryka": RUBRYKA, "system": SYSTEM, "rubryka_forma": RUBRYKA_F,
                             "system_forma": SYSTEM_F, "start": time.strftime("%Y-%m-%d %H:%M")})
    for part, (proba, _, _) in ZRODLA.items():
        its = items(a.wyniki / proba)
        done = out.setdefault(part, {})
        todo = [i for i in its if i not in done]
        print(f"{part}: pozycji {len(its)}, do oceny {len(todo)}", flush=True)
        for n, iid in enumerate(todo):
            done[iid] = ask(a.url, a.model, *its[iid])
            if n % 20 == 0:
                f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                print(part, n, done[iid]["ocena"], flush=True)
        f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    out["_meta"]["koniec"] = time.strftime("%Y-%m-%d %H:%M")
    f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print({p: dict(Counter(v["ocena"] for v in out[p].values())) for p in ZRODLA})


def kappa(x, y, cats):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


def boot_kappa(x, y, cats, reps=2000, seed=42):
    import random
    rng, vals = random.Random(seed), []
    for _ in range(reps):
        idx = [rng.randrange(len(x)) for _ in x]
        k, _ = kappa([x[i] for i in idx], [y[i] for i in idx], cats)
        vals.append(k)
    vals.sort()
    return [round(vals[int(0.025 * reps)], 3), round(vals[int(0.975 * reps) - 1], 3)]


def step_agree(a):
    s = json.loads((a.wyniki / f"sedzia_{a.etykieta}.json").read_text(encoding="utf-8"))
    R, md = {"model": s["_meta"]["model"]}, [f"# Drugi oceniający: {s['_meta']['model']} (eksploracyjne)", "",
                                             "Te same pozycje i fragmenty co u pierwszego oceniającego (Claude), na ślepo. "
                                             "Kappa Cohena z 95% CI z bootstrapu po pozycjach (2000 losowań).", ""]
    for part, (_, klucz, etyk) in ZRODLA.items():
        key = json.loads((a.wyniki / klucz).read_text(encoding="utf-8"))
        cl = {q[0]: q for q in (ln.split("\t") for ln in (a.wyniki / etyk).read_text(encoding="utf-8").splitlines()) if len(q) >= 2 and q[0] in key}
        groups = {"n2b": ["n2b"], "kontrola": ["n3", "n2", "oryginal"]}[part] + ["oryginal"] * (part == "n2b")
        for typ in dict.fromkeys(groups):
            ids = sorted(i for i in cl if key[i]["typ"] == typ and i in s[part])
            if not ids:
                continue
            x = [cl[i][1].strip() for i in ids]
            y = [s[part][i]["ocena"] for i in ids]
            k3, po3 = kappa(x, y, "TCN")
            xb, yb = ["N" if v == "N" else "W" for v in x], ["N" if v == "N" else "W" for v in y]
            k2, po2 = kappa(xb, yb, "NW")
            conf = Counter(zip(x, y))
            name = f"{part}/{typ}"
            R[name] = {"n": len(ids), "kappa_TCN": round(k3, 3), "CI95_TCN": boot_kappa(x, y, "TCN"), "zgodnosc_TCN": round(po3, 3),
                       "kappa_N_vs_reszta": round(k2, 3), "CI95_N": boot_kappa(xb, yb, "NW"), "zgodnosc_N": round(po2, 3),
                       "claude": dict(Counter(x)), "drugi": dict(Counter(y)),
                       "macierz": {f"{c}->{d}": v for (c, d), v in sorted(conf.items())},
                       "N_obu": sum(1 for c, d in zip(x, y) if c == d == "N")}
            if part == "kontrola":
                fx = [cl[i][2].strip() if len(cl[i]) > 2 else "ok" for i in ids]
                fy = [s[part][i]["forma"] for i in ids]
                R[name]["forma_zla"] = {"claude": fx.count("zla"), "drugi": fy.count("zla"), "obaj": sum(1 for p, q in zip(fx, fy) if p == q == "zla")}
            r = R[name]
            md += [f"## {name} (n = {r['n']})", "",
                   f"- trzy klasy T/C/N: kappa {r['kappa_TCN']} {r['CI95_TCN']}, zgodność {r['zgodnosc_TCN']}",
                   f"- niewsparta czy nie (N wobec T+C): kappa {r['kappa_N_vs_reszta']} {r['CI95_N']}, zgodność {r['zgodnosc_N']}",
                   f"- rozkład ocen: Claude {r['claude']}, drugi {r['drugi']}; obaj N: {r['N_obu']}",
                   f"- macierz (Claude->drugi): {r['macierz']}"]
            if "forma_zla" in r:
                md.append(f"- zła forma: {r['forma_zla']}")
            md.append("")
    (a.wyniki / "drugi_oceniajacy.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.wyniki / "drugi_oceniajacy.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("krok", choices=["ocen", "zgodnosc"])
    ap.add_argument("--wyniki", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--model", default="Bielik-11B-v3.1-Instruct-MLX-8bit")
    ap.add_argument("--etykieta", default="bielik11b")
    a = ap.parse_args()
    {"ocen": step_rate, "zgodnosc": step_agree}[a.krok](a)


if __name__ == "__main__":
    main()
