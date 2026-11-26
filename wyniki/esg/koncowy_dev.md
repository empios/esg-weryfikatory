# Przebieg końcowy, część dev (2026-11-12 19:30)

Orzeczeń 100, tez 126, mutantów zmieniających sens 302, par N2b 118 (oceny: {np.str_('C'): 14, np.str_('N'): 77, np.str_('T'): 27}). Bootstrap klastrowy po orzeczeniach, 1000 losowań; w tabelach przedziały 95%, hipotezy rozstrzygają przedziały 99%.

## 1. Reguła stała: odsetki

„Własne”: więcej znaczy lepiej. Pozostałe: fałszywe wsparcie, mniej znaczy lepiej.

| Weryfikator | Własne | N1 | N2 | N3 | N2b (niewsparte) |
|---|---|---|---|---|---|
| nli_2mil7 | 0.897 [0.8346, 0.9482] | 0.754 [0.6803, 0.8254] | 0.778 [0.7036, 0.8456] | 0.857 [0.8054, 0.9041] (n=266) | 0.831 [0.7529, 0.9115] |
| nli_mnli_xnli | 0.817 [0.7479, 0.8828] | 0.452 [0.3695, 0.5362] | 0.635 [0.553, 0.7109] | 0.915 [0.8654, 0.9547] (n=236) | 0.662 [0.5616, 0.7722] |
| nli_bge_m3 | 0.810 [0.7459, 0.8661] | 0.103 [0.0551, 0.1572] | 0.214 [0.1475, 0.2899] | 0.718 [0.6512, 0.7782] (n=248) | 0.234 [0.1447, 0.3291] |
| lettuce_pl | 0.762 [0.6866, 0.832] | 0.183 [0.1181, 0.252] | 0.270 [0.1875, 0.3468] | 0.968 [0.9331, 0.9949] (n=216) | 0.701 [0.5833, 0.8001] |
| lettuce_v2 | 0.992 [0.975, 1.0] | 0.929 [0.8823, 0.969] | 0.944 [0.9023, 0.9825] | 0.993 [0.9818, 1.0] (n=299) | 0.974 [0.9306, 1.0] |

## 2. AUROC

| System | Własne/N1 | Własne/N2 | Oryginał/mutant | Własne/N2b niewsparte | N2b wsparte/niewsparte |
|---|---|---|---|---|---|
| nli_2mil7 | 0.649 [0.605, 0.6972] | 0.647 [0.6055, 0.6916] | 0.581 [0.5522, 0.6148] | 0.607 [0.5232, 0.6959] | 0.775 [0.6447, 0.8779] |
| nli_mnli_xnli | 0.742 [0.6873, 0.7954] | 0.689 [0.6308, 0.749] | 0.572 [0.5491, 0.6005] | 0.686 [0.6112, 0.7588] | 0.810 [0.6923, 0.9129] |
| nli_bge_m3 | 0.924 [0.8935, 0.9527] | 0.893 [0.8568, 0.9296] | 0.704 [0.6648, 0.7446] | 0.875 [0.82, 0.9275] | 0.905 [0.7865, 0.985] |
| lettuce_pl | 0.930 [0.9032, 0.9567] | 0.887 [0.8481, 0.9222] | 0.503 [0.4979, 0.5096] | 0.679 [0.5884, 0.7714] | 0.842 [0.7518, 0.918] |
| lettuce_v2 | 0.853 [0.8176, 0.8935] | 0.827 [0.7816, 0.8699] | 0.638 [0.6052, 0.6786] | 0.843 [0.7789, 0.9005] | 0.815 [0.7234, 0.9132] |
| leksykalny | 0.999 [0.998, 1.0] | 0.974 [0.9573, 0.9879] | 0.511 [0.5079, 0.5166] | 0.774 [0.6847, 0.8453] | 0.843 [0.7421, 0.9266] |

## 3. Hipotezy

| Hipoteza | Warunek | Ocena | Przedział 99% | Spełniony |
|---|---|---|---|---|
| H1 | fałszywe wsparcie modelu z pracy na N1 > 0,50 | 0.754 | [0.6559, 0.8548] | tak |
| H2 | AUROC N1: słowa minus nli_2mil7 > 0 | 0.351 | [0.2817, 0.4068] | tak |
| H2 | AUROC N1: słowa minus nli_mnli_xnli > 0 | 0.258 | [0.1858, 0.3283] | tak |
| H2 | AUROC N1: słowa minus nli_bge_m3 > 0 | 0.076 | [0.0436, 0.1153] | tak |
| H2 | AUROC N1: słowa minus lettuce_pl > 0 | 0.069 | [0.0336, 0.1083] | tak |
| H2 | AUROC N1: słowa minus lettuce_v2 > 0 | 0.146 | [0.0959, 0.1933] | tak |
| H2 | AUROC N2: słowa minus nli_2mil7 > 0 | 0.327 | [0.2674, 0.3784] | tak |
| H2 | AUROC N2: słowa minus nli_mnli_xnli > 0 | 0.285 | [0.1987, 0.3717] | tak |
| H2 | AUROC N2: słowa minus nli_bge_m3 > 0 | 0.081 | [0.0323, 0.1267] | tak |
| H2 | AUROC N2: słowa minus lettuce_pl > 0 | 0.088 | [0.0457, 0.14] | tak |
| H2 | AUROC N2: słowa minus lettuce_v2 > 0 | 0.148 | [0.0938, 0.1979] | tak |
| H3 | mutanty przepuszczone przez nli_2mil7 > 0,50 | 0.857 | [0.7854, 0.9147] | tak |
| H3 | mutanty przepuszczone przez nli_mnli_xnli > 0,50 | 0.915 | [0.8498, 0.964] | tak |
| H3 | mutanty przepuszczone przez nli_bge_m3 > 0,50 | 0.718 | [0.6325, 0.7968] | tak |
| H3 | mutanty przepuszczone przez lettuce_pl > 0,50 | 0.968 | [0.9152, 1.0] | tak |
| H3 | mutanty przepuszczone przez lettuce_v2 > 0,50 | 0.993 | [0.9798, 1.0] | tak |
| H3 | AUROC oryginał/mutant dla liczenia słów < 0,55 | 0.511 | [0.5069, 0.5183] | tak |
| H4 | AUROC oryginał/mutant: bge-m3 minus słowa > 0,10 | 0.193 | [0.1457, 0.2458] | tak |
| H5 | N2b: fałszywe wsparcie nli_2mil7 minus bge-m3 > 0,20 | 0.597 | [0.4468, 0.7469] | tak |
| H5 | N2b: fałszywe wsparcie nli_mnli_xnli minus bge-m3 > 0,20 | 0.429 | [0.2777, 0.579] | tak |
| H5 | N2b: fałszywe wsparcie lettuce_pl minus bge-m3 > 0,20 | 0.468 | [0.2753, 0.6386] | tak |
| H5 | N2b: fałszywe wsparcie lettuce_v2 minus bge-m3 > 0,20 | 0.740 | [0.6026, 0.8553] | tak |
| H5 | liczenie słów: AUROC na N2 minus AUROC na N2b > 0 | 0.200 | [0.1185, 0.3057] | tak |

Rozstrzygnięcie: H1 potwierdzona; H2 potwierdzona; H3 potwierdzona; H4 potwierdzona; H5 potwierdzona.

## 4. N3 według operatora (eksploracyjne)

| Operator | nli_2mil7 | nli_mnli_xnli | nli_bge_m3 | lettuce_pl | lettuce_v2 |
|---|---|---|---|---|---|
| antonim | 25/30 | 25/27 | 17/26 | 23/23 | 31/31 |
| data | 2/2 | 2/2 | 1/1 | 2/2 | 2/2 |
| data_aktu | 43/47 | 42/43 | 41/47 | 36/37 | 55/55 |
| modalność | 13/14 | 12/13 | 9/12 | 10/10 | 16/16 |
| negacja | 49/61 | 44/52 | 41/58 | 52/52 | 68/68 |
| neutralna | 1/1 | 2/2 | 2/2 | 1/1 | 2/2 |
| przepis | 76/87 | 70/76 | 49/80 | 68/70 | 95/97 |
| role | 9/10 | 10/11 | 9/10 | 7/10 | 12/12 |
| zakres | 11/15 | 11/12 | 11/14 | 11/12 | 18/18 |

## 5. Próg kalibrowany na zbiorze v1 (drugorzędne)

| Weryfikator | Próg | Własne | N1 | N2 | N3 |
|---|---|---|---|---|---|
| nli_2mil7 | 0.9825 | 0.222 | 0.095 | 0.111 | 0.580 |
| nli_mnli_xnli | 0.9953 | 0.278 | 0.103 | 0.111 | 0.429 |
| nli_bge_m3 | 0.6505 | 0.786 | 0.079 | 0.151 | 0.642 |
| lettuce_pl | 0.9387 | 0.706 | 0.087 | 0.135 | 0.985 |
| lettuce_v2 | 0.9498 | 0.484 | 0.040 | 0.087 | 0.492 |
