# Pula tez z JuDDGES/pl-nsa

Źródło: zbiór `JuDDGES/pl-nsa` na Hugging Face (orzeczenia sądów administracyjnych zebrane z orzeczenia.nsa.gov.pl do 5.03.2025 przez zespół Politechniki Wrocławskiej), rewizja `595f2301210eb513c392b437153aa2c5f6683240`. Opakowanie danych na licencji CC BY 4.0, dane pseudonimizowane. W pracy trzeba zacytować zbiór według jego karty.

Pobrano 12.11.2026 skryptem `analizy/esg/pobierz_juddges.py`. Z CBOSA niczego nie pobierano.

## Pliki

| Plik | Zawartość |
|---|---|
| `tezy_metadane.parquet` | 37 703 orzeczenia z niepustą tezą (1,67% z 2 254 392), same metadane i teza, bez uzasadnień. Kolumny `plik` i `wiersz` wskazują położenie w zbiorze źródłowym. |
| `pula_tez_od2004_pliki1_7.parquet` | 718 orzeczeń z tezą wydanych od 2004 r., z uzasadnieniem i sentencją, z dwóch wylosowanych części zbioru (1 i 7, ziarno 42). |

## Pula 718 orzeczeń

- Sąd: NSA 370, WSA 348.
- Rodzaj: wyrok 588, postanowienie 117, uchwała 13.
- Lata: 2004: 92, 2005-2009: 346, 2010-2014: 148, 2015-2019: 89, 2020-2024: 43.
- Uzasadnienie dłuższe niż 200 znaków: 715. Mediana długości 18,6 tys. znaków.
- Pole tezy bywa numerowane; po rozdzieleniu wychodzi ok. 893 tez (599 orzeczeń z jedną tezą, 119 z kilkoma).
- Symbol sprawy ma 709 orzeczeń, 147 różnych symboli.

## Ograniczenia

- Części 0-38 zbioru źródłowego są losowymi porcjami korpusu (ta sama mediana roku i ok. 900 orzeczeń z tezą w każdej), więc dwie części dają pulę zbliżoną do losowej. Części 39-45, czyli późniejsze uzupełnienia głównie z lat 2020-2025, nie wchodzą do losowania; najnowsze orzeczenia są przez to niedoreprezentowane.
- Tezę mają głównie orzeczenia uznane za istotne, więc pula nie reprezentuje ogółu orzecznictwa.
- Przed 2004 r. zbiór zawiera też orzeczenia jednoinstancyjnego NSA i Sądu Najwyższego; pominięto je.

## Odtworzenie

Potrzebne `pyarrow` i `huggingface_hub`.

```bash
python analizy/esg/pobierz_juddges.py metadane --wyjscie dane/juddges_pl_nsa
```

```bash
python analizy/esg/pobierz_juddges.py pula --wyjscie dane/juddges_pl_nsa --pliki 2 --seed 42 --od-roku 2004
```

Pierwszy krok pobiera ok. 150 MB, drugi ok. 660 MB (uzasadnienia czyta się całymi plikami po ok. 330 MB).
