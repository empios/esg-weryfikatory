# Drugi oceniający: Bielik-11B-v3.1-Instruct-MLX-8bit (eksploracyjne)

Te same pozycje i fragmenty co u pierwszego oceniającego (Claude), na ślepo. Kappa Cohena z 95% CI z bootstrapu po pozycjach (2000 losowań).

## n2b/n2b (n = 120)

- trzy klasy T/C/N: kappa 0.598 [0.469, 0.718], zgodność 0.817
- niewsparta czy nie (N wobec T+C): kappa 0.74 [0.593, 0.86], zgodność 0.892
- rozkład ocen: Claude {'N': 83, 'T': 21, 'C': 16}, drugi {'N': 86, 'T': 31, 'C': 3}; obaj N: 78
- macierz (Claude->drugi): {'C->N': 8, 'C->T': 8, 'N->C': 2, 'N->N': 78, 'N->T': 3, 'T->C': 1, 'T->T': 20}

## n2b/oryginal (n = 6)

- trzy klasy T/C/N: kappa 0.0 [0.0, nan], zgodność 0.833
- niewsparta czy nie (N wobec T+C): kappa nan [nan, nan], zgodność 1.0
- rozkład ocen: Claude {'T': 5, 'C': 1}, drugi {'T': 6}; obaj N: 0
- macierz (Claude->drugi): {'C->T': 1, 'T->T': 5}

## kontrola/n3 (n = 95)

- trzy klasy T/C/N: kappa 0.02 [-0.013, 0.058], zgodność 0.263
- niewsparta czy nie (N wobec T+C): kappa 0.038 [-0.024, 0.098], zgodność 0.326
- rozkład ocen: Claude {'N': 86, 'C': 7, 'T': 2}, drugi {'T': 65, 'N': 24, 'C': 6}; obaj N: 23
- macierz (Claude->drugi): {'C->N': 1, 'C->T': 6, 'N->C': 6, 'N->N': 23, 'N->T': 57, 'T->T': 2}
- zła forma: {'claude': 3, 'drugi': 7, 'obaj': 0}

## kontrola/n2 (n = 30)

- trzy klasy T/C/N: kappa 0.224 [0.0, 0.483], zgodność 0.9
- niewsparta czy nie (N wobec T+C): kappa 0.474 [0.0, 0.474], zgodność 0.933
- rozkład ocen: Claude {'N': 27, 'T': 1, 'C': 2}, drugi {'N': 29, 'T': 1}; obaj N: 27
- macierz (Claude->drugi): {'C->N': 1, 'C->T': 1, 'N->N': 27, 'T->N': 1}
- zła forma: {'claude': 0, 'drugi': 2, 'obaj': 0}

## kontrola/oryginal (n = 15)

- trzy klasy T/C/N: kappa 0.082 [0.0, 0.286], zgodność 0.6
- niewsparta czy nie (N wobec T+C): kappa -0.071 [0.0, nan], zgodność 0.867
- rozkład ocen: Claude {'C': 5, 'T': 9, 'N': 1}, drugi {'T': 14, 'N': 1}; obaj N: 0
- macierz (Claude->drugi): {'C->N': 1, 'C->T': 4, 'N->T': 1, 'T->T': 9}
- zła forma: {'claude': 1, 'drugi': 0, 'obaj': 0}

