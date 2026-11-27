"""AlignScoreCS jako szósty weryfikator (analiza eksploracyjna dodana 27.11.2026, po recenzji).

Model: krotima1/AlignScoreCS (rewizja 4c7bc4ee24dd), XLM-RoBERTa large douczona na czeskich i angielskich
danych zadań AlignScore. Używamy głowy trójklasowej i prawdopodobieństwa klasy „zgodne” (indeks 1), tak jak
funkcja `score` autorów. Teza jest jedną hipotezą (bez dzielenia na zdania), wynik tezy to maksimum po
fragmentach, a reguła ESG: klasa „zgodne” najbardziej prawdopodobna i jej prawdopodobieństwo >= 0,6.
Wagi czytamy przez torch.load(weights_only=True) do standardowej klasy transformers; kodu autorów nie uruchamiamy.

Część testowa została zużyta w przebiegu końcowym, więc wynik jest eksploracyjny. Pliki zamrożone się nie zmieniają.

Kroki (z katalogu głównego repozytorium, po rozpakowaniu cache: README):
  test     -> kilka par kontrolnych (przykłady autorów po czesku, polskie tezy: własne i obce orzeczenie)
  licz     -> cache wyników dla par części testowej i par N1 zbioru kalibracyjnego
  analiza  -> te same tabele co przebieg końcowy, z AlignScoreCS jako szóstym systemem (osobny katalog wyników)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NAME = "alignscore_cs"
ALIGNED = 1


class AlignScoreCSNli:
    def __init__(self, path: Path, device: str, max_len: int = 512):
        import torch
        from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaForSequenceClassification

        self.torch, self.device, self.max_len = torch, device, max_len
        self.tok = AutoTokenizer.from_pretrained(str(path))
        cfg = XLMRobertaConfig.from_json_file(str(path / "config.json"))
        self.model = XLMRobertaForSequenceClassification(cfg)
        state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
        res = self.model.load_state_dict(state, strict=False)
        unexpected = [k for k in res.unexpected_keys if not k.endswith("position_ids")]
        if res.missing_keys or unexpected:
            raise SystemExit(f"niezgodne wagi: brakuje {res.missing_keys[:5]}, nadmiarowe {unexpected[:5]}")
        self.model.eval().to(device)

    def score_batch(self, pairs: list) -> list:
        enc = self.tok([p for p, _ in pairs], [h for _, h in pairs], max_length=self.max_len, truncation=True,
                       padding=True, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu()
        out = []
        for row in probs:
            top = int(row.argmax())
            ok = top == ALIGNED
            out.append({"label": "entailment" if ok else "neutral", "score": float(row[top]),
                        "ent": float(row[ALIGNED]), "con": 0.0})
        return out


def args_test(a):
    return SimpleNamespace(zbior=a.zbior, czesc="test", repo=a.repo, wyniki=a.wyniki, seed=42)


def step_test(a):
    from pilot_weryfikatory import stems
    from przebieg_koncowy import construct

    m = AlignScoreCSNli(a.model, a.device)
    ctx = "Jaromír Jágr (68) střelil poslední gól sezóny do branky Dominika Haška. Davy šílely dokonce i po celém zápase."
    for cl in ["Dav šílel, když Jarda (68) střelil gól.", "Jaromír jágr nestřelil gól v sezóně.", "Dominik hašek je útočník"]:
        print(f"{m.score_batch([(ctx, cl)])[0]['ent']:.3f}  {cl}")
    J, T, M, P = construct(args_test(a))

    def best(ji, st):
        return max(J[ji]["chunks"], key=lambda c: len(st & set(w[:5] for w in c.lower().split())))

    for t in T[:6]:
        own = m.score_batch([(c, t["claim"]) for c in J[t["j"]]["chunks"]])
        oth = m.score_batch([(c, t["claim"]) for c in J[t["n1"]]["chunks"]])
        print(f"własne max {max(x['ent'] for x in own):.3f} | obce N1 max {max(x['ent'] for x in oth):.3f}")


def step_run(a):
    import ocena_proby
    from pilot_weryfikatory import prefill
    from przebieg_koncowy import CACHE, all_pairs, construct
    from przelicz_esg import NLICache

    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)

    m = AlignScoreCSNli(a.model, a.device)
    J, T, M, P = construct(args_test(a))
    prefill(NLICache(a.wyniki / CACHE.format(NAME), m), all_pairs(J, T, M, P), a.batch, log, NAME + " test")
    Jc, Tc, _ = ocena_proby.build(SimpleNamespace(zbior=a.kalibracja, repo=a.repo, seed=42))
    pairs = [(c, t["claim"]) for t in Tc for c in Jc[t["n1"]]["chunks"]]
    prefill(NLICache(a.kalibracja_wyniki / CACHE.format(NAME), m), pairs, a.batch, log, NAME + " kalibracja")
    log("gotowe")


def step_analysis(a):
    import przebieg_koncowy as PK

    out = a.wyniki.parent / "koncowy_z_alignscore"
    out.mkdir(exist_ok=True)
    for f in list(a.wyniki.glob("bench_v1_cache_*.json")) + list(a.wyniki.glob("*.tsv")) + list(a.wyniki.glob("*klucz*.json")) \
            + list(a.wyniki.glob("n2b_test*.jsonl")):
        link = out / f.name
        if not link.exists():
            os.symlink(f.resolve(), link)
    PK.VERIFIERS = PK.VERIFIERS + [NAME]
    PK.step_analysis(SimpleNamespace(zbior=a.zbior, czesc="test", repo=a.repo, wyniki=out, kalibracja=a.kalibracja,
                                     kalibracja_wyniki=a.kalibracja_wyniki, seed=42, boot=a.boot))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("krok", choices=["test", "licz", "analiza"])
    ap.add_argument("--zbior", type=Path, default=Path("dane/juddges_pl_nsa/zbior_test2.jsonl"))
    ap.add_argument("--kalibracja", type=Path, default=Path("dane/juddges_pl_nsa/zbior_v1.jsonl"))
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--wyniki", type=Path, default=Path("wyniki/esg/koncowy"))
    ap.add_argument("--kalibracja-wyniki", type=Path, default=Path("wyniki/esg"))
    ap.add_argument("--model", type=Path, default=Path("modele/AlignScoreCS"), help="folder z config.json, pytorch_model.bin i plikami tokenizera z krotima1/AlignScoreCS")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args(argv)
    {"test": step_test, "licz": step_run, "analiza": step_analysis}[a.krok](a)


if __name__ == "__main__":
    main()
