"""Pula tez do benchmarku ze zbioru JuDDGES/pl-nsa (Hugging Face), bez pobierania czegokolwiek z CBOSA.

Zbiór ma 46 plików parquet po 50 000 orzeczeń (ok. 330 MB samych uzasadnień na plik). Pliki 0-38 są
losowymi porcjami korpusu, pliki 39-45 to późniejsze uzupełnienia (głównie lata 2020-2025).

Krok `metadane`: z każdego pliku czyta tylko kolumny metadanych i tezę, zostawia orzeczenia z niepustą
tezą (ok. 150 MB pobrania, wynik ok. 10 MB).
Krok `pula`: losuje k plików spośród 0-38 (ziarno), pobiera z nich uzasadnienia i sentencje i zapisuje
orzeczenia z tezą wydane od wskazanego roku.

Wymaga `pyarrow` i `huggingface_hub`. Rewizja zbioru jest przypięta.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = "datasets/JuDDGES/pl-nsa"
REV = "595f2301210eb513c392b437153aa2c5f6683240"
META = ["judgment_id", "docket_number", "judgment_date", "judgment_type", "court_name", "case_type_description",
        "official_collection", "keywords", "thesis", "extracted_legal_bases"]
TEXT = ["reasons_for_judgment", "sentence"]
RANDOM_PARTS = 39   # pliki 0-38


def remote_files(fs):
    return sorted(fs.glob(f"{REPO}@{REV}/data/*.parquet"), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))


def with_thesis(t: pa.Table) -> pa.Table:
    return t.filter(pc.and_(pc.is_valid(t["thesis"]), pc.greater(pc.utf8_length(pc.utf8_trim_whitespace(t["thesis"])), 0)))


def step_meta(out: Path):
    fs = HfFileSystem()
    parts, total, t0 = [], 0, time.time()
    for k, f in enumerate(remote_files(fs)):
        with fs.open(f, "rb") as fh:
            t = pq.ParquetFile(fh).read(columns=META)
        total += t.num_rows
        t = t.append_column("plik", pa.array([k] * t.num_rows, pa.int16()))
        t = t.append_column("wiersz", pa.array(range(t.num_rows), pa.int32()))
        parts.append(with_thesis(t))
        print(f"[{time.time() - t0:5.0f} s] plik {k}: z tezą {parts[-1].num_rows}/{t.num_rows}", flush=True)
    tab = pa.concat_tables(parts)
    pq.write_table(tab, out / "tezy_metadane.parquet", compression="zstd")
    print(f"orzeczeń: {total}; z tezą: {tab.num_rows}")


def step_pool(out: Path, k: int, seed: int, year_from: int):
    fs = HfFileSystem()
    files = remote_files(fs)
    chosen = sorted(random.Random(seed).sample(range(RANDOM_PARTS), k))
    print(f"wylosowane pliki (ziarno {seed}): {chosen}", flush=True)
    parts, t0 = [], time.time()
    for idx in chosen:
        with fs.open(files[idx], "rb") as fh:
            t = pq.ParquetFile(fh).read(columns=META + TEXT)
        t = t.append_column("plik", pa.array([idx] * t.num_rows, pa.int16()))
        t = t.append_column("wiersz", pa.array(range(t.num_rows), pa.int32()))
        t = with_thesis(t)
        t = t.filter(pc.greater_equal(pc.year(t["judgment_date"]), year_from))
        parts.append(t)
        print(f"[{time.time() - t0:5.0f} s] plik {idx}: orzeczeń z tezą od {year_from} r.: {t.num_rows}", flush=True)
    tab = pa.concat_tables(parts)
    name = f"pula_tez_od{year_from}_pliki{'_'.join(map(str, chosen))}.parquet"
    pq.write_table(tab, out / name, compression="zstd")
    has = pc.sum(pc.greater(pc.utf8_length(pc.coalesce(tab["reasons_for_judgment"], "")), 200)).as_py()
    print(f"zapisano {name}: {tab.num_rows} orzeczeń, z uzasadnieniem dłuższym niż 200 znaków: {has}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("krok", choices=["metadane", "pula"])
    ap.add_argument("--wyjscie", required=True, type=Path)
    ap.add_argument("--pliki", type=int, default=2, help="ile losowych plików pobrać w kroku `pula`")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--od-roku", type=int, default=2004)
    a = ap.parse_args(argv)
    a.wyjscie.mkdir(parents=True, exist_ok=True)
    if a.krok == "metadane":
        step_meta(a.wyjscie)
    else:
        step_pool(a.wyjscie, a.pliki, a.seed, a.od_roku)


if __name__ == "__main__":
    main()
