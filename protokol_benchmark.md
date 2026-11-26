# Protokół badania: weryfikatory wsparcia tez na orzeczeniach sądów administracyjnych

Wersja z 12.11.2026. Protokół **nie jest publicznie rejestrowany** (decyzja autora); jest zamrażany lokalnie przed zbudowaniem części testowej: plik `protokol_zamrozenie.json` zapisuje datę i sumy SHA-256 tego dokumentu oraz kodu. Po zamrożeniu dokument się nie zmienia; odstępstwa trafiają do osobnej sekcji pracy. W pracy: „protokół ustalono przed zbudowaniem części testowej; nie był publicznie rejestrowany”.

W dalszej części „rejestracja” oznacza to lokalne zamrożenie.

## 1. Co jest już zużyte

Wszystko, co policzono do 12.11.2026, jest materiałem eksploracyjnym i tak będzie opisane w pracy:

- pilotaż na 91 tezach z niepublicznych danych projektu (nie wchodzi do pracy jako wynik);
- zbiór v1: 400 orzeczeń (100 dev, 300 test), w tym obejrzana część testowa;
- mutator v2, poziom N2b i filtr tez, zaprojektowane po obejrzeniu tych wyników.

Część testowa tego protokołu nie istnieje do chwili rejestracji. Powstaje jednym poleceniem z orzeczeń, których nikt dotąd nie użył.

## 2. Pytania i hipotezy

Praca mierzy **wsparcie tekstowe**: czy tekst orzeczenia mówi to, co teza. Nie mierzy poprawności prawnej.

Hipotezy potwierdzające (wszystkie na nowej części testowej; liczby w nawiasach to wyniki eksploracyjne, z których hipoteza pochodzi):

| Nr | Hipoteza | Warunek potwierdzenia |
|---|---|---|
| H1 | Wynik manuskryptu się powtarza: model mDeBERTa-2mil7 z regułą stałą daje fałszywe wsparcie w losowym obcym orzeczeniu w ponad połowie tez (0,68). | dolna granica przedziału odsetka na N1 > 0,50 |
| H2 | Liczenie wspólnych słów rozdziela własne i obce orzeczenie lepiej niż każdy z pięciu weryfikatorów (N1: 0,99 wobec 0,91; N2: 0,93 wobec 0,88). | różnica AUROC (słowa minus najlepszy weryfikator) > 0 na N1 i na N2 |
| H3 | Każdy weryfikator przepuszcza ponad połowę mutantów zmieniających sens (od 0,72 do 0,99), a liczenie słów ich nie widzi (0,51). | dla każdego weryfikatora dolna granica odsetka na N3 > 0,50; górna granica AUROC oryginał/mutant dla liczenia słów < 0,55 |
| H4 | Ranking odwraca się między poziomami: liczenie słów, najlepsze na N1, jest na N3 gorsze od najlepszego weryfikatora (0,51 wobec 0,70). | różnica AUROC oryginał/mutant (bge-m3 minus słowa) > 0,10 |
| H5 | Na negatywach bliskich słownie (N2b, pary z oceną „niewsparta”) rozróżnia tylko bge-m3 (fałszywe wsparcie 0,23 wobec 0,66-0,97), a przewaga liczenia słów znika (AUROC 0,77 wobec 0,97 na N2). | różnica odsetków (każdy z czterech pozostałych minus bge-m3) > 0,20; AUROC liczenia słów na N2b niższy niż na N2 |

Hipoteza jest potwierdzona tylko wtedy, gdy spełnione są wszystkie jej warunki. Niepotwierdzenie którejkolwiek jest wynikiem i zostanie opisane tak samo jak potwierdzenie.

## 3. Dane

- **Źródło:** `JuDDGES/pl-nsa` (Hugging Face), rewizja `595f2301210eb513c392b437153aa2c5f6683240`. Z CBOSA niczego się nie pobiera.
- **Pula:** 718 orzeczeń z tezą wydanych od 2004 r. (części 1 i 7 zbioru, ziarno 42), po usunięciu powtórzonych sygnatur i uzasadnień do 200 znaków: 714.
- **Zbiór kalibracyjny:** wszystkie 400 orzeczeń zbioru v1 (493 tezy). Służy wyłącznie do progów z punktu 6.
- **Część testowa:** wszystkie pozostałe orzeczenia puli, bez losowania. Po filtrze tez: **314 orzeczeń, 395 tez** (NSA 162, WSA 152; lata 2004-2009: 192, 2010-2014: 65, 2015-2024: 57).
- **Filtr tez** (`filtr_tez.py`): wpisy będące punktem sentencji albo pytaniem prawnym odpadają; urywki zostają i są oznaczone (w części testowej: 1).
- **Podział pola tezy** na tezy numerowane: jak w `benchmark_v1.split_theses`.
- **Fragmenty:** podział uzasadnienia funkcją `eg.pipeline._case_text_chunks` (najwyżej 700 znaków).
- **Jednostka niezależności:** orzeczenie. Wszystkie tezy jednego orzeczenia liczą się razem.

Ograniczenia zapisane z góry: tezę mają głównie orzeczenia uznane za istotne; lata 2020-2024 są słabo reprezentowane; tezy są w dużej części przepisane z uzasadnień.

## 4. Poziomy i etykiety

| Poziom | Para | Etykieta |
|---|---|---|
| Pozytyw | teza i własne orzeczenie | wsparta, z konstrukcji |
| N1 | teza i losowe inne orzeczenie części testowej (ziarno 42) | niewsparta, z konstrukcji |
| N2 | teza i inne orzeczenie części testowej o największym nakładaniu rdzeni słów | niewsparta, z konstrukcji |
| N2b | własne orzeczenie i obca teza o tym samym artykule tego samego aktu, najbardziej podobna słownie do orzeczenia | **oceniana para po parze** |
| N3 | własne orzeczenie i teza zmieniona jednym operatorem mutatora v2 | niewsparta, z konstrukcji |

Szczegóły:

- **N2b:** kandydaci z 37 703 tez zbioru źródłowego, bez orzeczeń części testowej, długość 80-1500 znaków, po filtrze tez, bez powtórzeń własnej tezy (Jaccard rdzeni < 0,6). Skrypt `n2b.py`. Etykiety dla losowych **120 tez** części testowej (ziarno 42). Do analiz wchodzą pary ocenione „niewsparta” i „wsparta”; ocenione „częściowo” są liczone i pomijane.
- **N3:** `mutator_v2.py`, operatory: negacja, antonim, zakres, modalność, role, przepis, data, data aktu, termin, kwota. Mutant liczbowy powstaje tylko wtedy, gdy oryginalny element jest w orzeczeniu, a zmienionego nie ma. Operator neutralny (synonim) służy za kontrolę. Mianownik odsetków: mutanty tez, które dany weryfikator uznał w oryginale za wsparte.

## 5. Badane systemy

| Nazwa | Model | Rewizja |
|---|---|---|
| model z pracy | MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 | `b5113eb38ab6` |
| mDeBERTa-mnli-xnli | MoritzLaurer/mDeBERTa-v3-base-mnli-xnli | `8adb042d524e` |
| bge-m3 | MoritzLaurer/bge-m3-zeroshot-v2.0 | `9abf1c8aaeb8` |
| LettuceDetect PL | KRLabsOrg/lettucedect-210m-eurobert-pl-v1 | `68a2e1b98a07` |
| LettuceDetect v2 | KRLabsOrg/lettucedect-v2-mmbert-base | `e4b105921ef7` |
| wspólne słowa | udział pięcioznakowych rdzeni tezy obecnych we fragmencie | nie dotyczy |

Dla LettuceDetect operacjonalizacja własna (teza jako odpowiedź, fragment jako kontekst; wynik to średnie prawdopodobieństwo „wsparte” po tokenach tezy), jak w `pilot_weryfikatory.py`. Innych systemów w części potwierdzającej nie ma.

## 6. Reguły decyzji

- **Reguła stała (główna):** teza jest wsparta, gdy co najmniej jeden fragment daje etykietę „wynikanie” z pewnością co najmniej 0,6; dla LettuceDetect, gdy w co najmniej jednym fragmencie żaden token tezy nie ma prawdopodobieństwa „niewsparte” od 0,5 w górę. Tak jak w manuskrypcie i w dotychczasowych przebiegach.
- **Próg kalibrowany (drugorzędna):** próg na maksimum wyniku po fragmentach, dobrany na zbiorze kalibracyjnym tak, żeby fałszywe wsparcie na N1 nie przekraczało 10%.
- **Bez progu:** AUROC na maksimum wyniku po fragmentach.

## 7. Analiza

- **Przedziały:** bootstrap klastrowy po orzeczeniach, 10 000 losowań, metoda percentylowa, ziarno 42. Różnice liczone w tych samych losowaniach (sparowane).
- **Poziom:** hipotezy rozstrzygają przedziały 99% (poprawka Bonferroniego na pięć hipotez). Przedziały 95% podawane opisowo.
- **Miary główne:** odsetek fałszywego wsparcia na N1, N2, N3 i N2b; odsetek wsparcia własnej tezy; AUROC własne/N1, własne/N2, własne/N2b, oryginał/mutant.
- **Eksploracyjne, tak oznaczone:** wyniki według operatora mutacji, sądu i okresu; próg kalibrowany; osobno tezy niemal dosłowne (nakładanie od 0,8) i pozostałe; pary N2b ocenione „wsparta” jako pozytywy nieprzepisane z orzeczenia.

## 8. Kontrola etykiet

Przed obejrzeniem jakichkolwiek wyników weryfikatorów na części testowej (przebieg może liczyć się równolegle w tle; jego wyniki trafiają wyłącznie do plików cache), na ślepo (bez typu pozycji):

- N2b: wszystkie 120 par, z trzech fragmentów o największym nakładaniu z pokazaną tezą (to są etykiety poziomu);
- N3: 95 mutantów (po 15 na operator: negacja, antonim, zakres, modalność, przepis; po 10: data aktu, role), z dwóch fragmentów;
- N2: 30 par; oryginały: 15; z dwóch fragmentów.

Oceniający: model językowy (Claude), jedna ocena na pozycję. W pracy: „ocena przez model językowy”, nie „ocena ludzka”. Skoro Claude ocenia etykiety, nie jest badanym systemem.

**Oceny ludzkiej nie będzie** (decyzja autora z 12.11.2026). Skutki zapisane z góry:

- twierdzenia potwierdzające opierają się na etykietach z konstrukcji (pozytyw, N1, N2, N3); kontrola modelem służy tylko analizie wrażliwości;
- poziom N2b ma etykiety wyłącznie od modelu, więc hipoteza H5 jest słabsza od pozostałych i tak będzie opisana;
- w ograniczeniach pracy: brak anotacji ludzkiej i brak miary zgodności między oceniającymi.

Użycie wyników kontroli: wyniki główne liczone są na etykietach z konstrukcji bez poprawek. Analiza wrażliwości powtarza je po usunięciu pozycji, które kontrola oceniła inaczej. Odsetek takich pozycji na każdym poziomie jest wynikiem.

## 9. Wykluczenia i odstępstwa

- Orzeczenie odpada, gdy po filtrze nie zostaje mu żadna teza.
- Para odpada, gdy weryfikator nie zwróci wyniku dla żadnego fragmentu; liczba takich par jest podawana.
- Żadnych zmian mutatora, filtra, doboru N2b, progów ani listy systemów po rejestracji. Jeśli zmiana okaże się konieczna (błąd w kodzie), wynik sprzed i po zmianie jest podawany obok siebie.

## 10. Kolejność

1. Próba generalna skryptu `przebieg_koncowy.py` na części dev zbioru v1 (bez danych testowych).
2. Zamrożenie: `przebieg_koncowy.py zamroz` zapisuje sumy SHA-256 protokołu i kodu. Krok `buduj` odmawia działania, jeśli którykolwiek zamrożony plik się zmienił.
3. Zbudowanie części testowej, poziomów N1, N2, N2b, N3.
4. Kontrola etykiet z punktu 8.
5. Jeden przebieg pięciu weryfikatorów.
6. Analiza z punktu 7, bez powtórek.

## 11. Poza zakresem tego protokołu

Sędziowie LLM, inne reguły agregacji (top-k, cały dokument), pozytywy sparafrazowane, kolejne modele. Mogą wejść do pracy wyłącznie jako analizy eksploracyjne na zbiorze kalibracyjnym albo jako osobne badanie.

## 12. Decyzje autora

Rozstrzygnięte 12.11.2026:

- oceny ludzkiej nie będzie (punkt 8);
- bez rejestracji na OSF; zamrożenie lokalne (wstęp).

Przyjęte jako domyślne, do zmiany tylko przed zamrożeniem:

- N2b na 120 tezach (nie na wszystkich 395); próba kontrolna 140 pozycji (punkt 8). Wielkości ograniczone nakładem oceny;
- progi liczbowe hipotez: 0,50; 0,55; 0,10; 0,20, ustawione poniżej wyników eksploracyjnych z zapasem.
