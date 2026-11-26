"""Pilotaż benchmarku: kilka weryfikatorów na 91 tezach z kontrolą negatywną (inna, losowa sprawa).

Dla każdej tezy liczymy wynik wsparcia względem każdego fragmentu własnej sprawy i sprawy przypisanej
losowo (to samo przypisanie co w `przelicz_esg.py`, ziarno 42). Wypisujemy wyłącznie liczby zbiorcze.

Weryfikatory:
  nli_2mil7   model z pracy, przez `eg.nli.nli_score`
  --nli       dowolny klasyfikator NLI z Hugging Face: NAZWA=FOLDER_SNAPSHOTU
  --lettuce   klasyfikator tokenów LettuceDetect: NAZWA=FOLDER_SNAPSHOTU
  leksykalny  odsetek słów tezy (pierwsze 5 liter, min. 3 litery) obecnych we fragmencie

LettuceDetect oznacza tokeny odpowiedzi jako wsparte albo zmyślone. Tu „odpowiedzią” jest teza, a wejście
ma format szablonu streszczenia z biblioteki („Streść następujący tekst: ... Wynik: ”). Wynik wsparcia to
średnie P(wsparty) po tokenach tezy; teza jest „wsparta” przez fragment, gdy żaden jej token nie ma
P(zmyślony) >= 0,5. To operacjonalizacja przyjęta w tym pilotażu, nie miara z pracy o LettuceDetect.

Reguły agregacji po fragmentach: maksimum (odpowiednik „co najmniej jednej krawędzi”), średnia z trzech
najwyższych, wyszukanie k fragmentów najbliższych leksykalnie i ocena tylko ich (k = 1, 3), a dla
LettuceDetect także cały dokument naraz (do 4 096 tokenów, nadmiar kontekstu jest obcinany).

Uwaga: pozytywy i negatywy wynikają tu z konstrukcji zbioru, nie z etykiet ludzkich. Punkty pracy
(swoistość przy czułości 0,90 i odwrotnie) dobrano na tych samych 91 tezach, więc są optymistyczne.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from przelicz_esg import NLICache, r4, wilson  # noqa: E402

TAU = 0.6
BOOT = 2000
WORD = re.compile(r"[^\W\d_]{3,}", re.UNICODE)
LETTUCE_PROMPT = "Streść następujący tekst:\n{text}\nWynik: "
LETTUCE_MAX_LEN = 4096


def cache_key(premise: str, hypothesis: str) -> str:
    return hashlib.sha1((premise + "␞" + hypothesis).encode("utf-8")).hexdigest()


def stems(text: str) -> set:
    return {w[:5] for w in WORD.findall(text.lower())}


def lex_score(chunk: str, claim_stems: set) -> float:
    return len(claim_stems & stems(chunk)) / len(claim_stems) if claim_stems else 0.0


def auroc(pos, neg) -> float:
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def boot_auroc(pos, neg, seed) -> list:
    rng = random.Random(seed)
    n = len(pos)
    vals = []
    for _ in range(BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(auroc([pos[i] for i in idx], [neg[i] for i in idx]))
    vals.sort()
    return [r4(vals[int(0.025 * BOOT)]), r4(vals[int(0.975 * BOOT) - 1])]


def operating_points(pos, neg) -> dict:
    """Swoistość przy czułości >= 0,90 i czułość przy swoistości >= 0,90 (progi dobrane na tych samych danych)."""
    best_spec, best_sens = None, None
    for t in sorted(set(pos) | set(neg)):
        sens = sum(p >= t for p in pos) / len(pos)
        spec = sum(n < t for n in neg) / len(neg)
        if sens >= 0.90 and (best_spec is None or spec > best_spec):
            best_spec = spec
        if spec >= 0.90 and (best_sens is None or sens > best_sens):
            best_sens = sens
    return {"swoistosc_przy_czulosci_0.90": r4(best_spec) if best_spec is not None else None,
            "czulosc_przy_swoistosci_0.90": r4(best_sens) if best_sens is not None else None}


def summarize(name, rule, pos, neg, seed) -> dict:
    return {"weryfikator": name, "regula": rule, "AUROC": r4(auroc(pos, neg)), "AUROC_CI": boot_auroc(pos, neg, seed),
            "wlasna_wyzsza": sum(p > n for p, n in zip(pos, neg)), "n": len(pos), **operating_points(pos, neg)}


class _Result:
    def __init__(self, d):
        self.label, self.score, self.prob_ent, self.prob_con = d["label"], d["score"], d["ent"], d["con"]


class HFNli:
    """Klasyfikator NLI z folderu snapshotu; te same parametry tokenizacji co w eg.nli."""

    def __init__(self, path: Path, max_len: int, device: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.device, self.max_len = torch, device, max_len
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path)).eval().to(device)
        self.labels = {i: lab.strip().lower() for i, lab in self.model.config.id2label.items()}
        self.ent = next(i for i, lab in self.labels.items() if lab == "entailment")
        con = [i for i, lab in self.labels.items() if lab == "contradiction"]
        self.con = con[0] if con else None   # modele dwuklasowe (entailment / not_entailment)

    def score_batch(self, pairs: list) -> list:
        enc = self.tok([p for p, _ in pairs], [h for _, h in pairs], max_length=self.max_len, truncation=True,
                       padding=True, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu()
        out = []
        for row in probs:
            top = int(row.argmax())
            out.append({"label": self.labels[top], "score": float(row[top]), "ent": float(row[self.ent]),
                        "con": float(row[self.con]) if self.con is not None else 0.0})
        return out

    def nli_score(self, premise, hypothesis):
        return _Result(self.score_batch([(premise, hypothesis)])[0])


class Lettuce:
    """Klasyfikator tokenów LettuceDetect (etykieta 1 = zmyślony); wejście jak w bibliotece lettucedetect."""

    def __init__(self, path: Path, device: str):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForTokenClassification.from_pretrained(str(path)).eval().to(device)

    @staticmethod
    def prompt(passages: list) -> str:
        return LETTUCE_PROMPT.format(text="\n".join(f"fragment {i + 1}: {p}" for i, p in enumerate(passages)))

    def score_prompts(self, items: list) -> list:
        """items: lista (prompt, teza)."""
        enc = self.tok([p for p, _ in items], [a for _, a in items], truncation="only_first", max_length=LETTUCE_MAX_LEN,
                       padding=True, return_tensors="pt")
        seq_ids = [enc.sequence_ids(i) for i in range(len(items))]
        with self.torch.no_grad():
            logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits.float()
        probs = self.torch.softmax(logits, dim=-1).cpu()
        out = []
        for i, sid in enumerate(seq_ids):
            hall = [float(probs[i, j, 1]) for j, s in enumerate(sid) if s == 1]
            worst = max(hall) if hall else 1.0
            ok = bool(hall) and worst < 0.5
            out.append({"label": "entailment" if ok else "neutral", "score": 1.0 if ok else worst,
                        "ent": 1.0 - st.mean(hall) if hall else 0.0, "con": worst})
        return out

    def score_batch(self, pairs: list) -> list:
        return self.score_prompts([(self.prompt([p]), h) for p, h in pairs])

    def nli_score(self, premise, hypothesis):
        return _Result(self.score_batch([(premise, hypothesis)])[0])


def prefill(cache: NLICache, pairs: list, batch: int, log, name: str):
    """Policz wsadowo brakujące pary i dopisz je do cache (ten sam klucz co NLICache)."""
    todo = {}
    for p, h in pairs:
        k = cache_key(p, h)
        if k not in cache.data and k not in todo:
            todo[k] = (p, h)
    items = sorted(todo.items(), key=lambda kv: len(kv[1][0]) + len(kv[1][1]))
    log(f"{name}: do policzenia {len(items)} par (w cache {len(pairs) - len(items)})")
    for i in range(0, len(items), batch):
        part = items[i:i + batch]
        for (k, _), res in zip(part, cache.N.score_batch([v for _, v in part])):
            cache.data[k] = res
        if (i // batch) % 40 == 39:
            log(f"{name}: {i + len(part)}/{len(items)}")
            cache.save()
    cache.save()


def snapshot_name(path: Path) -> str:
    return f"{path.parent.parent.name.replace('models--', '').replace('--', '/')} @ {path.name[:12]}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--dane", required=True, type=Path)
    ap.add_argument("--modele", type=Path, default=None)
    ap.add_argument("--wyniki", required=True, type=Path)
    ap.add_argument("--nli", action="append", default=[], metavar="NAZWA=FOLDER")
    ap.add_argument("--lettuce", action="append", default=[], metavar="NAZWA=FOLDER")
    ap.add_argument("--cache-nli", type=Path, action="append", default=[],
                    help="istniejące cache modelu z pracy do przyspieszenia (tylko odczyt)")
    ap.add_argument("--device", default="cpu", help="urządzenie dla modeli z --nli i --lettuce (cpu albo mps)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    a.wyniki.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(a.repo))
    from eg import config

    config.DATA_DIR = str(a.dane)
    config.MODELS_DIR = str(a.modele or a.dane / "models")
    from eg import data as D, nli as N, pipeline as PL

    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)

    # dane i przypisanie spraw jak w przelicz_esg.gold_set
    recs = D.load_tezy()
    rows = [{"claim": r["claim"],
             "chunks": [c["text"] for c in PL._case_text_chunks(r["case_text"]) + PL._chunk_provision_list(r["provisions"])]}
            for r in recs]
    rng = random.Random(a.seed)
    idx = list(range(len(rows)))
    perm = idx[:]
    while any(i == j for i, j in zip(idx, perm)) and len(idx) > 1:
        rng.shuffle(perm)
    for i, j in zip(idx, perm):
        rows[i]["other"] = rows[j]["chunks"]
    all_pairs = [(c, r["claim"]) for r in rows for c in r["chunks"] + r["other"]]
    log(f"{len(rows)} tez; pary własne {sum(len(r['chunks']) for r in rows)}, obce {sum(len(r['other']) for r in rows)}")

    scorers, meta, lettuce = {}, {}, {}
    base = NLICache(a.wyniki / "faza0_nli_cache.json", N)
    for p in a.cache_nli:
        if p.exists():
            for k, v in json.loads(p.read_text(encoding="utf-8")).items():
                if isinstance(v, dict) and {"label", "score", "ent"} <= set(v):
                    base.data.setdefault(k, v)
    scorers["nli_2mil7"] = base
    meta["nli_2mil7"] = config.NLI_MODEL_NAME
    for kind, specs in (("nli", a.nli), ("lettuce", a.lettuce)):
        for spec in specs:
            name, _, path = spec.partition("=")
            path = Path(path).expanduser()
            model = HFNli(path, config.NLI_MAX_LEN, a.device) if kind == "nli" else Lettuce(path, a.device)
            scorers[name] = NLICache(a.wyniki / f"pilot_nli_cache_{name}.json", model)
            meta[name] = snapshot_name(path)
            if kind == "lettuce":
                lettuce[name] = model
            prefill(scorers[name], all_pairs, a.batch, log, name)

    def sup(x):
        return x["label"] == "entailment" and x["score"] >= TAU

    table, pair_stats, scores = [], [], {}
    for name, nli in scorers.items():
        own = [[nli(c, r["claim"]) for c in r["chunks"]] for r in rows]
        oth = [[nli(c, r["claim"]) for c in r["other"]] for r in rows]
        nli.save()
        scores[name] = (own, oth)
        k_own, k_oth = sum(sup(x) for r in own for x in r), sum(sup(x) for r in oth for x in r)
        n_own, n_oth = sum(map(len, own)), sum(map(len, oth))
        c_own, c_oth = sum(any(sup(x) for x in r) for r in own), sum(any(sup(x) for x in r) for r in oth)
        pair_stats.append({"weryfikator": name, "pary_SUPPORTS_wlasna": [k_own, n_own, r4(k_own / n_own)],
                           "pary_SUPPORTS_obca": [k_oth, n_oth, r4(k_oth / n_oth)],
                           "tezy_wsparte_wlasna": [c_own, len(rows), wilson(c_own, len(rows))],
                           "tezy_wsparte_obca": [c_oth, len(rows), wilson(c_oth, len(rows))]})
        ent_own = [[x["ent"] for x in r] for r in own]
        ent_oth = [[x["ent"] for x in r] for r in oth]
        table.append(summarize(name, "maksimum", [max(r) for r in ent_own], [max(r) for r in ent_oth], a.seed))
        table.append(summarize(name, "średnia z 3 najwyższych",
                               [st.mean(sorted(r)[-3:]) for r in ent_own], [st.mean(sorted(r)[-3:]) for r in ent_oth], a.seed))
        log(f"{name}: policzone")

    # weryfikator leksykalny
    cs = [stems(r["claim"]) for r in rows]
    lex_own = [[lex_score(c, s) for c in r["chunks"]] for r, s in zip(rows, cs)]
    lex_oth = [[lex_score(c, s) for c in r["other"]] for r, s in zip(rows, cs)]
    table.append(summarize("leksykalny", "maksimum", [max(r) for r in lex_own], [max(r) for r in lex_oth], a.seed))

    # wyszukaj leksykalnie k fragmentów, oceń tylko je
    for name, (own, oth) in scores.items():
        for k in (1, 3):
            def topk(lex, res):
                order = sorted(range(len(lex)), key=lambda i: -lex[i])[:k]
                return max(res[i]["ent"] for i in order)
            table.append(summarize(name, f"{k} najbliższe leksykalnie, potem ocena",
                                   [topk(lx, rs) for lx, rs in zip(lex_own, own)],
                                   [topk(lx, rs) for lx, rs in zip(lex_oth, oth)], a.seed))

    # LettuceDetect: cały dokument naraz
    doc_stats = []
    for name, model in lettuce.items():
        own_d, oth_d, trunc = [], [], 0
        for n_done, r in enumerate(rows, 1):
            for target, chunks in ((own_d, r["chunks"]), (oth_d, r["other"])):
                prompt = model.prompt(chunks)
                trunc += len(model.tok(prompt, r["claim"])["input_ids"]) > LETTUCE_MAX_LEN
                target.append(model.score_prompts([(prompt, r["claim"])])[0])
            if n_done % 30 == 0:
                log(f"{name}, cały dokument: {n_done}/{len(rows)}")
        table.append(summarize(name, "cały dokument", [x["ent"] for x in own_d], [x["ent"] for x in oth_d], a.seed))
        doc_stats.append({"weryfikator": name, "tezy_wsparte_wlasna": sum(sup(x) for x in own_d),
                          "tezy_wsparte_obca": sum(sup(x) for x in oth_d), "n": len(rows),
                          "obciete_konteksty": trunc, "z": 2 * len(rows)})

    R = {"run": {"date": time.strftime("%Y-%m-%d %H:%M"), "tau": TAU, "seed": a.seed, "bootstrap": BOOT,
                 "device_dodatkowe": a.device, "modele": meta},
         "pary_i_tezy_przy_tau": pair_stats, "caly_dokument": doc_stats, "porownanie": table}
    (a.wyniki / "pilot_weryfikatory.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")

    md = [f"# Pilotaż: weryfikatory na 91 tezach ({R['run']['date']})", "",
          "Modele: " + "; ".join(f"{k} = {v}" for k, v in meta.items()) + f". Urządzenie modeli dodatkowych: {a.device}.", "",
          "## Reguła „co najmniej jeden fragment wspiera”", "",
          f"NLI: etykieta entailment i wynik ≥ {TAU}. LettuceDetect: żaden token tezy nie jest oznaczony jako zmyślony.", "",
          "| Weryfikator | Pary wsparte, własna | Pary wsparte, obca | Tezy wsparte, własna | Tezy wsparte, obca |",
          "|---|---|---|---|---|"]
    for p in pair_stats:
        md.append(f"| {p['weryfikator']} | {p['pary_SUPPORTS_wlasna'][0]}/{p['pary_SUPPORTS_wlasna'][1]} ({p['pary_SUPPORTS_wlasna'][2]}) "
                  f"| {p['pary_SUPPORTS_obca'][0]}/{p['pary_SUPPORTS_obca'][1]} ({p['pary_SUPPORTS_obca'][2]}) "
                  f"| {p['tezy_wsparte_wlasna'][0]}/{p['tezy_wsparte_wlasna'][1]} | {p['tezy_wsparte_obca'][0]}/{p['tezy_wsparte_obca'][1]} |")
    for d in doc_stats:
        md.append(f"| {d['weryfikator']}, cały dokument | - | - | {d['tezy_wsparte_wlasna']}/{d['n']} | {d['tezy_wsparte_obca']}/{d['n']} |")
    if doc_stats:
        md += ["", "Cały dokument: obcięte konteksty " + "; ".join(f"{d['weryfikator']} {d['obciete_konteksty']}/{d['z']}" for d in doc_stats) + "."]
    md += ["", "## Rozróżnianie własnej sprawy od obcej (bez progu)", "",
           "| Weryfikator | Agregacja | AUROC (95% CI) | Własna wyższa | Swoistość przy czułości 0,90 | Czułość przy swoistości 0,90 |",
           "|---|---|---|---|---|---|"]
    for t in sorted(table, key=lambda x: -x["AUROC"]):
        md.append(f"| {t['weryfikator']} | {t['regula']} | {t['AUROC']} [{t['AUROC_CI'][0]}; {t['AUROC_CI'][1]}] | {t['wlasna_wyzsza']}/{t['n']} "
                  f"| {t['swoistosc_przy_czulosci_0.90']} | {t['czulosc_przy_swoistosci_0.90']} |")
    md += ["", "Pozytywy i negatywy wynikają z konstrukcji zbioru (własna i losowa obca sprawa), nie z etykiet ludzkich. "
               "Punkty pracy dobrano na tych samych 91 tezach, więc są optymistyczne."]
    (a.wyniki / "pilot_weryfikatory.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    log("gotowe")


if __name__ == "__main__":
    main()
