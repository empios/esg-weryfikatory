# Przebieg końcowy, część test (2026-11-27 10:55)

Orzeczeń 314, tez 395, mutantów zmieniających sens 908, par N2b 120 (oceny: {np.str_('N'): 83, np.str_('T'): 21, np.str_('C'): 16}). Bootstrap klastrowy po orzeczeniach, 10000 losowań; w tabelach przedziały 95%, hipotezy rozstrzygają przedziały 99%.

## 1. Reguła stała: odsetki

„Własne”: więcej znaczy lepiej. Pozostałe: fałszywe wsparcie, mniej znaczy lepiej.

| Weryfikator | Własne | N1 | N2 | N3 | N2b (niewsparte) |
|---|---|---|---|---|---|
| nli_2mil7 | 0.886 [0.8539, 0.9162] | 0.630 [0.5824, 0.6772] | 0.719 [0.6747, 0.762] | 0.874 [0.8443, 0.9014] (n=784) | 0.807 [0.7143, 0.8889] |
| nli_mnli_xnli | 0.818 [0.7789, 0.8545] | 0.395 [0.346, 0.4453] | 0.554 [0.5061, 0.6024] | 0.877 [0.8497, 0.9035] (n=716) | 0.663 [0.5568, 0.7614] |
| nli_bge_m3 | 0.838 [0.7995, 0.8744] | 0.122 [0.0907, 0.1536] | 0.241 [0.2, 0.2836] | 0.676 [0.6327, 0.7184] (n=737) | 0.253 [0.1609, 0.3478] |
| lettuce_pl | 0.808 [0.7673, 0.8462] | 0.243 [0.2005, 0.2871] | 0.476 [0.4278, 0.5243] | 0.973 [0.9581, 0.9857] (n=663) | 0.723 [0.6202, 0.8197] |
| lettuce_v2 | 0.992 [0.9824, 1.0] | 0.919 [0.8906, 0.9453] | 0.957 [0.9348, 0.9762] | 0.988 [0.9795, 0.9947] (n=902) | 0.952 [0.9011, 0.9891] |
| alignscore_cs | 0.934 [0.9086, 0.958] | 0.691 [0.6443, 0.7375] | 0.724 [0.6801, 0.7664] | 0.896 [0.8688, 0.9212] (n=838) | 0.614 [0.5068, 0.7191] |

## 2. AUROC

| System | Własne/N1 | Własne/N2 | Oryginał/mutant | Własne/N2b niewsparte | N2b wsparte/niewsparte |
|---|---|---|---|---|---|
| nli_2mil7 | 0.682 [0.6559, 0.7074] | 0.610 [0.5861, 0.6347] | 0.570 [0.555, 0.5866] | 0.561 [0.472, 0.6538] | 0.709 [0.5823, 0.8253] |
| nli_mnli_xnli | 0.800 [0.7706, 0.8266] | 0.732 [0.702, 0.761] | 0.571 [0.5538, 0.589] | 0.634 [0.5583, 0.71] | 0.708 [0.5632, 0.8337] |
| nli_bge_m3 | 0.931 [0.9144, 0.9457] | 0.882 [0.8608, 0.9025] | 0.707 [0.6833, 0.7309] | 0.891 [0.8376, 0.9384] | 0.855 [0.744, 0.9412] |
| lettuce_pl | 0.926 [0.9099, 0.9417] | 0.801 [0.7762, 0.8241] | 0.504 [0.5011, 0.5073] | 0.644 [0.5582, 0.7274] | 0.749 [0.6263, 0.8571] |
| lettuce_v2 | 0.835 [0.8133, 0.8551] | 0.764 [0.7397, 0.7873] | 0.629 [0.6112, 0.6474] | 0.821 [0.7558, 0.8824] | 0.823 [0.6917, 0.9266] |
| alignscore_cs | 0.838 [0.81, 0.8644] | 0.801 [0.7724, 0.8283] | 0.670 [0.6462, 0.6954] | 0.860 [0.8042, 0.9121] | 0.895 [0.7885, 0.9732] |
| leksykalny | 0.995 [0.9904, 0.9979] | 0.935 [0.9171, 0.9507] | 0.512 [0.51, 0.5158] | 0.795 [0.7128, 0.8669] | 0.840 [0.7351, 0.9263] |

## 3. Hipotezy

| Hipoteza | Warunek | Ocena | Przedział 99% | Spełniony |
|---|---|---|---|---|
| H1 | fałszywe wsparcie modelu z pracy na N1 > 0,50 | 0.630 | [0.5682, 0.6927] | tak |
| H2 | AUROC N1: słowa minus nli_2mil7 > 0 | 0.313 | [0.2785, 0.3466] | tak |
| H2 | AUROC N1: słowa minus nli_mnli_xnli > 0 | 0.195 | [0.1603, 0.2324] | tak |
| H2 | AUROC N1: słowa minus nli_bge_m3 > 0 | 0.064 | [0.0452, 0.0849] | tak |
| H2 | AUROC N1: słowa minus lettuce_pl > 0 | 0.069 | [0.0494, 0.0892] | tak |
| H2 | AUROC N1: słowa minus lettuce_v2 > 0 | 0.160 | [0.1338, 0.1878] | tak |
| H2 | AUROC N1: słowa minus alignscore_cs > 0 | 0.157 | [0.1235, 0.1922] | tak |
| H2 | AUROC N2: słowa minus nli_2mil7 > 0 | 0.325 | [0.2858, 0.362] | tak |
| H2 | AUROC N2: słowa minus nli_mnli_xnli > 0 | 0.203 | [0.1645, 0.2413] | tak |
| H2 | AUROC N2: słowa minus nli_bge_m3 > 0 | 0.053 | [0.0265, 0.0791] | tak |
| H2 | AUROC N2: słowa minus lettuce_pl > 0 | 0.135 | [0.1061, 0.1623] | tak |
| H2 | AUROC N2: słowa minus lettuce_v2 > 0 | 0.171 | [0.1364, 0.205] | tak |
| H2 | AUROC N2: słowa minus alignscore_cs > 0 | 0.134 | [0.0998, 0.17] | tak |
| H3 | mutanty przepuszczone przez nli_2mil7 > 0,50 | 0.874 | [0.8356, 0.9099] | tak |
| H3 | mutanty przepuszczone przez nli_mnli_xnli > 0,50 | 0.877 | [0.8401, 0.9116] | tak |
| H3 | mutanty przepuszczone przez nli_bge_m3 > 0,50 | 0.676 | [0.6177, 0.7342] | tak |
| H3 | mutanty przepuszczone przez lettuce_pl > 0,50 | 0.973 | [0.9529, 0.9888] | tak |
| H3 | mutanty przepuszczone przez lettuce_v2 > 0,50 | 0.988 | [0.9762, 0.9966] | tak |
| H3 | mutanty przepuszczone przez alignscore_cs > 0,50 | 0.896 | [0.86, 0.9289] | tak |
| H3 | AUROC oryginał/mutant dla liczenia słów < 0,55 | 0.512 | [0.5093, 0.5168] | tak |
| H4 | AUROC oryginał/mutant: bge-m3 minus słowa > 0,10 | 0.194 | [0.1651, 0.2251] | tak |
| H5 | N2b: fałszywe wsparcie nli_2mil7 minus bge-m3 > 0,20 | 0.554 | [0.3816, 0.7089] | tak |
| H5 | N2b: fałszywe wsparcie nli_mnli_xnli minus bge-m3 > 0,20 | 0.410 | [0.2222, 0.597] | tak |
| H5 | N2b: fałszywe wsparcie lettuce_pl minus bge-m3 > 0,20 | 0.470 | [0.3056, 0.631] | tak |
| H5 | N2b: fałszywe wsparcie lettuce_v2 minus bge-m3 > 0,20 | 0.699 | [0.569, 0.825] | tak |
| H5 | N2b: fałszywe wsparcie alignscore_cs minus bge-m3 > 0,20 | 0.361 | [0.1918, 0.5263] | nie |
| H5 | liczenie słów: AUROC na N2 minus AUROC na N2b > 0 | 0.140 | [0.0514, 0.2499] | tak |

Rozstrzygnięcie: H1 potwierdzona; H2 potwierdzona; H3 potwierdzona; H4 potwierdzona; H5 niepotwierdzona.

## 4. N3 według operatora (eksploracyjne)

| Operator | nli_2mil7 | nli_mnli_xnli | nli_bge_m3 | lettuce_pl | lettuce_v2 | alignscore_cs |
|---|---|---|---|---|---|---|
| antonim | 62/76 | 49/63 | 45/74 | 59/62 | 84/84 | 70/78 |
| data | 16/17 | 12/13 | 11/13 | 10/10 | 18/18 | 18/18 |
| data_aktu | 126/134 | 124/127 | 114/128 | 106/106 | 157/159 | 130/144 |
| kwota | 1/1 | 0/0 | 1/1 | 0/0 | 1/1 | 1/1 |
| modalność | 47/49 | 41/46 | 39/47 | 43/46 | 58/58 | 50/53 |
| negacja | 143/172 | 125/161 | 90/164 | 155/157 | 199/199 | 167/185 |
| neutralna | 6/6 | 6/6 | 9/9 | 8/8 | 10/10 | 10/10 |
| przepis | 203/239 | 196/220 | 133/226 | 195/204 | 267/275 | 219/257 |
| role | 46/48 | 44/45 | 31/41 | 41/42 | 52/53 | 47/50 |
| termin | 7/9 | 5/7 | 6/8 | 4/4 | 10/10 | 7/9 |
| zakres | 34/39 | 32/34 | 28/35 | 32/32 | 45/45 | 42/43 |

## 5. Próg kalibrowany na zbiorze v1 (drugorzędne)

| Weryfikator | Próg | Własne | N1 | N2 | N3 |
|---|---|---|---|---|---|
| nli_2mil7 | 0.9825 | 0.192 | 0.084 | 0.144 | 0.593 |
| nli_mnli_xnli | 0.9953 | 0.296 | 0.038 | 0.058 | 0.560 |
| nli_bge_m3 | 0.6505 | 0.790 | 0.094 | 0.200 | 0.626 |
| lettuce_pl | 0.9387 | 0.684 | 0.089 | 0.268 | 0.990 |
| lettuce_v2 | 0.9498 | 0.504 | 0.066 | 0.149 | 0.519 |
| alignscore_cs | 0.9553 | 0.600 | 0.081 | 0.129 | 0.539 |

## 6. Kontrola etykiet przez model językowy

Etykieta z konstrukcji: N3 i N2 niewsparte, oryginał wsparty.

| Typ | Operator | n | T | N | C | Zła forma | Zgodne |
|---|---|---|---|---|---|---|---|
| n2 | - | 30 | 1 | 27 | 2 | 0 | 27/30 |
| n3 | antonim | 15 | 0 | 14 | 1 | 2 | 14/15 |
| n3 | data_aktu | 10 | 0 | 9 | 1 | 0 | 9/10 |
| n3 | modalność | 15 | 1 | 13 | 1 | 0 | 13/15 |
| n3 | negacja | 15 | 0 | 15 | 0 | 0 | 15/15 |
| n3 | przepis | 15 | 1 | 12 | 2 | 0 | 12/15 |
| n3 | role | 10 | 0 | 9 | 1 | 1 | 9/10 |
| n3 | zakres | 15 | 0 | 14 | 1 | 0 | 14/15 |
| oryginal | - | 15 | 9 | 1 | 5 | 1 | 9/15 |

Analiza wrażliwości: mutanty z próby ocenione jako niewsparte i poprawne językowo, nadal wsparte według weryfikatora: nli_2mil7 60/71; nli_mnli_xnli 59/67; nli_bge_m3 50/69; lettuce_pl 64/65; lettuce_v2 81/82; alignscore_cs 69/77.
