# Weryfikatory wsparcia tez w orzeczeniach sądów administracyjnych (ESG)

Dane, kod i wyniki do pracy: Paweł Włodarczyk, *Lekkie weryfikatory wsparcia twierdzeń w polskich orzeczeniach sądów administracyjnych: ocena kroku NLI w Evidence Support Graph* (wersja angielska: *Lightweight claim-support verifiers on Polish administrative court judgments: evaluating the NLI step of the Evidence Support Graph*), Politechnika Gdańska, 2026, praca w przygotowaniu.

**English summary.** Data, code and results for a benchmark of five lightweight claim-support verifiers (three NLI classifiers, two LettuceDetect models) and a word-overlap baseline on 314 public judgments of Polish administrative courts (395 headnotes, JuDDGES/pl-nsa), with four tiers of negatives: a random other judgment (N1), the lexically most similar other judgment (N2), a foreign headnote on the same provision (N2b, labelled pair by pair by language models) and the headnote changed by one operator (N3). The Czech/English AlignScoreCS was added after the final run as an exploratory sixth verifier (no Polish MiniCheck or AlignScore exists). Verifier outputs are cached, so all tables can be recomputed without the models. Code: MIT; data: CC BY 4.0 (derived from JuDDGES/pl-nsa). Documentation below is in Polish.

## Co tu jest

| Ścieżka | Zawartość |
|---|---|
| `protokol_benchmark.md`, `protokol_zamrozenie.json` | protokół badania i sumy SHA-256 zapisane przed zbudowaniem części testowej (12.11.2026 19:31) |
| `sprawdz_sumy.py` | porównuje pliki repozytorium z sumami z zamrożenia |
| `analizy/esg/` | kod: budowa poziomów par, mutator tez (N3), filtr tez, pary N2b, uruchomienie weryfikatorów, analiza |
| `analizy/humanizacja/test_mutacyjny.py` | zamrożony moduł, z którego mutator bierze listę zmian neutralnych |
| `eg/` | wycinek narzędzia ESG: podział uzasadnienia na fragmenty (kopia dosłowna) |
| `dane/juddges_pl_nsa/` | `zbior_v1.jsonl` (400 orzeczeń, zbiór kalibracyjny), `zbior_test2.jsonl` (314 orzeczeń, część testowa), pula i metadane tez z JuDDGES/pl-nsa |
| `wyniki/esg/koncowy/` | przebieg końcowy (`koncowy_test.md`), analizy po recenzji (`po_uwagach.md`, `drugi_oceniajacy.md`, `reguly_laczenia.md`), oceny par, wyniki weryfikatorów |
| `wyniki/esg/koncowy_z_alignscore/` | tabele przebiegu końcowego z AlignScoreCS jako szóstym weryfikatorem (eksploracyjne, liczone po przebiegu końcowym) |
| `wyniki/esg/` | wyniki na zbiorze kalibracyjnym (eksploracyjne) i wyniki weryfikatorów potrzebne do progu kalibrowanego |

Najważniejsze pliki z danymi części testowej:

- `wyniki/esg/koncowy/tezy_test.jsonl`: 395 tez z identyfikatorem i sygnaturą orzeczenia oraz orzeczeniami par N1 i N2;
- `wyniki/esg/koncowy/tezy_zmienione_test.jsonl`: 918 tez zmienionych (908 zmieniających sens i 10 kontrolnych z synonimem);
- `wyniki/esg/koncowy/n2b_oceny_test.jsonl`: 120 par N2b z ocenami obu oceniających;
- `n2b_proba3.txt` i `kontrola_proba.txt`: dokładnie to, co widzieli oceniający (fragmenty i teza, bez typu pozycji); `n2b_klucz3.json` i `kontrola_klucz.json`: klucze; `n2b_etykiety3.tsv` i `kontrola_etykiety.tsv`: oceny Claude'a z uzasadnieniami; `sedzia_bielik11b.json`: oceny Bielika z pełnym poleceniem;
- `bench_v1_cache_<weryfikator>.json.gz`: wyniki weryfikatorów dla każdej pary fragment-teza (klucz: SHA-1 z fragmentu i tezy, bez tekstu).

## Odtworzenie wyników

Wymagania: Python 3.11 lub nowszy, `numpy`, `scikit-learn` (liczone na Pythonie 3.14, numpy 2.5, scikit-learn 1.9). Polecenia uruchamia się z katalogu głównego repozytorium.

Najpierw rozpakuj wyniki weryfikatorów:

```bash
find wyniki -name "*.json.gz" -exec gunzip -k {} \;
```

Tabele przebiegu końcowego (tabele 3-5 pracy; bootstrap 10 000 losowań, kilka minut):

```bash
python analizy/esg/przebieg_koncowy.py analiza --zbior dane/juddges_pl_nsa/zbior_test2.jsonl --czesc test --repo . --wyniki wyniki/esg/koncowy --kalibracja dane/juddges_pl_nsa/zbior_v1.jsonl --kalibracja-wyniki wyniki/esg
```

Analizy dodane po recenzji (wspólny mianownik N3, sparowana różnica AUROC na N2b, H5 na parach niewspartych według obu oceniających):

```bash
python analizy/esg/analiza_po_uwagach.py --zbior dane/juddges_pl_nsa/zbior_test2.jsonl --repo . --wyniki wyniki/esg/koncowy
```

Inne reguły łączenia wyników po fragmentach (tabele B3 i B4 pracy, eksploracyjne; z przedziałami ufności w `reguly_laczenia.md`):

```bash
python analizy/esg/reguly_laczenia.py --zbior dane/juddges_pl_nsa/zbior_test2.jsonl --repo . --wyniki wyniki/esg/koncowy
```

AlignScoreCS jako szósty weryfikator (te same tabele, osobny katalog wyników `wyniki/esg/koncowy_z_alignscore`):

```bash
python analizy/esg/alignscore_cs.py analiza
```

Zgodność oceniających i eksport plików części testowej:

```bash
python analizy/esg/drugi_oceniajacy.py zgodnosc --wyniki wyniki/esg/koncowy
```

```bash
python analizy/esg/eksport_pakietu.py --zbior dane/juddges_pl_nsa/zbior_test2.jsonl --repo . --wyniki wyniki/esg/koncowy
```

Weryfikatory od nowa (krok `licz`) wymagają też `torch` i `transformers` oraz modeli z Hugging Face w rewizjach z tabeli 2 pracy; ścieżki podaje się jako `--nli nli_bge_m3=<folder modelu>` i `--lettuce lettuce_pl=<folder modelu>`. Ocena drugim oceniającym (`drugi_oceniajacy.py ocen`) wymaga lokalnego serwera zgodnego z API OpenAI z modelem `speakleash/Bielik-11B-v3.1-Instruct-MLX-8bit` (rewizja `34766f39f435`). AlignScoreCS od nowa (`alignscore_cs.py licz`): pliki `config.json`, `pytorch_model.bin` (głowa trójklasowa) i pliki tokenizera z `krotima1/AlignScoreCS` w rewizji `4c7bc4ee24dd`, w folderze `modele/AlignScoreCS` (albo `--model <folder>`); wagi wczytuje się przez `torch.load(weights_only=True)`, bez kodu autorów modelu.

Krok `buduj` celowo nie zadziała: sprawdza sumy zamrożenia, a dwa pliki są tu w wersji publicznej (niżej). Część testowa jest już zbudowana (`zbior_test2.jsonl`).

## Protokół i sumy kontrolne

Protokół ustalono i zamrożono lokalnie przed zbudowaniem części testowej; nie był publicznie rejestrowany. `python sprawdz_sumy.py` pokazuje, że siedem z dziewięciu zamrożonych plików jest identycznych z wersją z zamrożenia. Dwa pliki są w wersji publicznej, bez odwołań do niepublicznych danych pilotażu:

- `protokol_benchmark.md`: zmienione jedno sformułowanie w linii 11, opisujące źródło 91 tez pilotażu; reszta pliku jest identyczna;
- `analizy/esg/przelicz_esg.py`: zostały tylko funkcje, których używa benchmark (cache wyników NLI, przedział Wilsona, zaokrąglenie), skopiowane bez zmian. Usunięty kod liczył pierwszą wersję pracy na niepublicznych danych i benchmark z niego nie korzysta.

Oryginały obu plików, zgodne z sumami, można udostępnić do wglądu redakcji albo recenzentom.

## Etykiety i oceniający

Etykiety pozytywów i poziomów N1, N2, N3 wynikają z konstrukcji par. Pary N2b i próbę kontrolną 140 pozycji ocenił na ślepo model Claude Fable 5.2 w interaktywnej sesji Claude Code (12-13.11.2026), bez stałego polecenia przez API i bez ustawianych parametrów. Te same pozycje ocenił po przebiegu końcowym Bielik-11B-v3.1-Instruct (lokalnie, temperatura 0, polecenie w `analizy/esg/drugi_oceniajacy.py`). Oceny ludzkiej nie było. Kryteria obu ocen opisuje dodatek A pracy.

## Czego tu nie ma

Danych pilotażu (91 tez z niepublicznych danych projektu) ani odpowiedzi systemu RAG z pierwszej wersji pracy. Skrypty pilotażowe `analizy/esg/pilot_weryfikatory.py`, `n3_mutacje.py` i `gold_z_konstrukcji.py` są w repozytorium, bo benchmark importuje z nich klasy weryfikatorów, operatory zmian i sprawdzenie zmian liczbowych; ich części uruchamiające pilotaż wymagają tych danych i pełnego narzędzia ESG.

## Licencje i cytowanie

Kod: licencja MIT (`LICENSE`). Dane i wyniki w `dane/` i `wyniki/`: CC BY 4.0 (`LICENSE-DATA.md`). Są pochodną zbioru JuDDGES/pl-nsa, który przy użyciu trzeba zacytować:

JuDDGES. (2025). *pl-nsa: Supreme Administrative Court of Poland judgements* [Zbiór danych]. Hugging Face. https://doi.org/10.57967/hf/8776 (rewizja `595f2301210eb513c392b437153aa2c5f6683240`).
