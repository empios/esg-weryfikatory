"""Filtr pola „teza” zbioru JuDDGES/pl-nsa.

W polu tezy trafiają się wpisy, które tezą nie są: punkty sentencji („zasądzenie od … kwoty …”,
„uchylenie zaskarżonej decyzji …”), pytania prawne z uchwał oraz urywki zaczynające się od odesłania
do wcześniejszego zdania („Od tego dnia …”). Wykryte w ślepej ocenie par N2b (plan, sekcje 17-18).

kind(teza) zwraca:
  "sentencja"  - punkt rozstrzygnięcia, nie twierdzenie (do usunięcia wszędzie)
  "pytanie"    - pytanie prawne (do usunięcia wszędzie)
  "urywek"     - zdanie niezrozumiałe bez poprzedniego (nie nadaje się na obcą tezę; we własnych tezach do oznaczenia)
  None         - zwykła teza
"""
from __future__ import annotations

import re

RULING = (r"zasądz\w+|uchyl\w+ zaskarżon\w+|uchylenie\b|oddal\w+ skarg\w+|odrzuc\w+ skarg\w+|umorz\w+ postępowani\w+|"
          r"stwierdz\w+ nieważnoś\w+ zaskarżon\w+|stwierdz\w+,? że zaskarżon\w+")
OPENERS = (r"Od tego dnia|Od tej daty|W takim przypadku|W takim wypadku|W takiej sytuacji|W tej sytuacji|W tym przypadku|"
           r"Z tego względu|Z tych względów|Z tego powodu|Dlatego|Tym samym|Ponadto|Natomiast|Jednakże|Jednak|"
           r"Oznacza to|Wynika z tego|Powyższe|W związku z powyższym|W konsekwencji|Także|Również|Zatem|Stąd|Wobec tego")


def kind(s: str):
    t = " ".join(s.split())
    core = t.strip(' ";„”:')
    if core.endswith("?") or re.match(r"^\W*Czy\b", t):
        return "pytanie"
    if re.search(r"\[\s*\.{2,3}\s*\]", t) and len(t) < 300:
        return "sentencja"                       # znaczniki anonimizacji w krótkim wpisie: sentencja, nie teza
    if re.match(r"^\W*(?:%s)" % RULING, core) and core[:1].islower():
        return "sentencja"
    if re.search(r"tytułem zwrotu kosztów", t) and re.search(r"\bzasądz", t, re.IGNORECASE) and len(t) < 300:
        return "sentencja"
    if re.match(r"^\W*(?:%s)\b" % OPENERS, core):
        return "urywek"
    if re.search(r"\bw takim przypadku\b|\bw takiej sytuacji\b", core[:80], re.IGNORECASE) and len(core) < 250:
        return "urywek"
    return None
