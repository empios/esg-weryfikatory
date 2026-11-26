# Analizy po uwagach promotora (eksploracyjne, 2026-11-26 13:11)

Bootstrap po orzeczeniach, 10000 losowań, ziarno 42 (te same losowania co w `koncowy_test`).

## Kontrola zgodności z przebiegiem końcowym

| Wielkość | Teraz | W przebiegu końcowym | Zgodne |
|---|---|---|---|
| H3 bge-m3 (mianownik własny) | 0.6757 | 0.6757 | tak |
| N2b par | 120 | 120 | tak |
| AUROC N2b bge-m3 (tabela 4) | 0.891 | 0.891 | tak |
| AUROC N2b liczenie słów (tabela 4) | 0.795 | 0.795 | tak |

## 1. N2b: AUROC własne / obca teza niewsparta

Pozytywy: te same 83 orzeczeń z własną tezą; negatywy: 83 par ocenionych jako niewsparte.

| System | AUROC | 95% CI |
|---|---|---|
| nli_2mil7 | 0.561 | [0.472, 0.6538] |
| nli_mnli_xnli | 0.634 | [0.5583, 0.71] |
| nli_bge_m3 | 0.891 | [0.8376, 0.9384] |
| lettuce_pl | 0.644 | [0.5582, 0.7274] |
| lettuce_v2 | 0.822 | [0.7558, 0.8824] |
| leksykalny | 0.795 | [0.7128, 0.8669] |

Różnica bge-m3 minus liczenie słów: 0.096, 95% CI [0.0176, 0.1793], 99% CI [-0.006, 0.21]; odsetek losowań z różnicą ≤ 0: 0.0089.

## 2. N3 na wspólnym mianowniku

Tezy wsparte w oryginale przez wszystkie pięć weryfikatorów: 218 z 395 (184 orzeczeń); ich mutanty zmieniające sens: 420.

| Weryfikator | Wspólny mianownik | 95% CI | Mianownik własny (praca) | n własne |
|---|---|---|---|---|
| nli_2mil7 | 0.879 | [0.8407, 0.913] | 0.874 | 784 |
| nli_mnli_xnli | 0.881 | [0.8449, 0.9133] | 0.877 | 716 |
| nli_bge_m3 | 0.636 | [0.5782, 0.6915] | 0.676 | 737 |
| lettuce_pl | 0.964 | [0.9427, 0.9828] | 0.973 | 663 |
| lettuce_v2 | 0.983 | [0.9698, 0.9948] | 0.988 | 902 |

Według operatora (wsparte / wszystkie, wspólny mianownik):

| Operator | nli_2mil7 | nli_mnli_xnli | nli_bge_m3 | lettuce_pl | lettuce_v2 |
|---|---|---|---|---|---|
| antonim | 36/41 | 31/41 | 24/41 | 38/41 | 41/41 |
| data | 6/6 | 6/6 | 5/6 | 6/6 | 6/6 |
| data_aktu | 58/64 | 63/64 | 54/64 | 64/64 | 63/64 |
| modalność | 26/27 | 26/27 | 24/27 | 26/27 | 27/27 |
| negacja | 85/102 | 80/102 | 53/102 | 100/102 | 102/102 |
| przepis | 111/131 | 116/131 | 72/131 | 123/131 | 126/131 |
| role | 27/28 | 28/28 | 20/28 | 27/28 | 27/28 |
| termin | 2/2 | 2/2 | 1/2 | 2/2 | 2/2 |
| zakres | 18/19 | 18/19 | 14/19 | 19/19 | 19/19 |

## 3. N2b na parach niewspartych według obu oceniających (Claude i Bielik)

Par: 78 (z 83 niewspartych według Claude'a); oceny Bielika na 120 parach: {'N': 86, 'T': 31, 'C': 3}.

| Weryfikator | Fałszywe wsparcie | 95% CI | AUROC własne/N2b | 95% CI |
|---|---|---|---|---|
| nli_2mil7 | 0.808 | [0.7143, 0.8923] | 0.562 | [0.4668, 0.6586] |
| nli_mnli_xnli | 0.667 | [0.5591, 0.7674] | 0.636 | [0.5575, 0.7159] |
| nli_bge_m3 | 0.244 | [0.1494, 0.3387] | 0.903 | [0.8515, 0.9472] |
| lettuce_pl | 0.705 | [0.6, 0.8068] | 0.664 | [0.5776, 0.7477] |
| lettuce_v2 | 0.949 | [0.8941, 0.9884] | 0.822 | [0.7537, 0.8838] |
| leksykalny | - | - | 0.801 | [0.7146, 0.8743] |

Warunki H5 na tych parach (99% CI): nli_2mil7 minus bge-m3 0.564 [0.3924, 0.7164]; nli_mnli_xnli minus bge-m3 0.423 [0.2368, 0.6125]; lettuce_pl minus bge-m3 0.462 [0.2941, 0.6296]; lettuce_v2 minus bge-m3 0.705 [0.5714, 0.8353]; liczenie słów N2 minus N2b 0.134 [0.0444, 0.2466].
Różnica AUROC bge-m3 minus liczenie słów: 0.101, 95% CI [0.0178, 0.189], 99% CI [-0.0071, 0.2239].
