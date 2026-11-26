"""Mutator tez, wersja 2 (po ślepej ocenie próby z 12.11.2026, plan sekcja 15).

Każdy operator zmienia jedno miejsce w tezie tak, żeby zmienił się sens, a zdanie zostało poprawne.
Różnice wobec wersji 1 (`n3_mutacje.mutate_local`):

- negacja: „nie” usuwamy albo wstawiamy tylko przy czasownikach, po których przypadek dopełnienia nie
  zależy od przeczenia (łącznik, „podlega”, „dotyczy”, „wymaga”, „wynika”, „przysługuje”, strona bierna
  z „być”). Pomijamy zdania z „ani”, „żaden”, „nikt”, „nic”, „nigdy” i konstrukcję „nie tylko”.
- antonim: lista par zamiast doklejania „nie-”; rzeczowniki na „-ość” tylko tam, gdzie forma z „nie-”
  jest zwykłym terminem (nieważność, niezgodność, nieskuteczność, niedopuszczalność, niezasadność,
  nieprawidłowość); „konieczny” zamieniamy na „zbędny”.
- zakres: „tylko / wyłącznie / jedynie” na „nie tylko”, nigdy po „nie”, „li”, „i”; pary „co najmniej /
  co najwyżej”, „nie później niż / nie wcześniej niż”, „niezależnie od / w zależności od”.
- modalność: tylko zmiany, które nie wynikają z oryginału: „może” na „musi”, „nie musi” na „nie może”,
  „uprawniony” na „zobowiązany”, „ma prawo” na „ma obowiązek”, „powinien być / musi być” na „nie musi
  być”. Pomijamy miejsca w zasięgu wcześniejszego przeczenia.
- przepis, termin, kwota, data, data_aktu: z tekstem orzeczenia mutant powstaje tylko wtedy, gdy
  oryginalny element występuje w orzeczeniu, a zmieniony nie. Data aktu w przywołaniu („ustawy z dnia…”)
  jest osobnym operatorem.
- role: „pierwszej / drugiej instancji”, „podatnik / organ podatkowy” (liczba pojedyncza),
  „wierzyciel” na „zobowiązany”.
- neutralna: bez zmian, z wersji 1.

`mutate_v2(op, teza, rng, tekst)` zwraca tezę po zmianie albo None. `is_question(teza)` wskazuje tezy
będące pytaniem prawnym; takich nie mutujemy i nie oceniamy.
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "humanizacja"))
from test_mutacyjny import NEUTRAL  # noqa: E402

OPS_V2 = ["przepis", "negacja", "modalność", "antonim", "zakres", "termin", "data", "data_aktu", "kwota", "role", "neutralna"]
NUM_OPS_V2 = ("przepis", "termin", "data", "data_aktu", "kwota")
MONTHS = "stycznia|lutego|marca|kwietnia|maja|czerwca|lipca|sierpnia|września|października|listopada|grudnia"

CONCORD = re.compile(r"\b(ani|żad\w+|nikt|nikogo|nikomu|nic|niczego|nigdy|nigdzie)\b", re.IGNORECASE)
NEG_BEFORE = re.compile(r"\b(nie|brak|bez|ani)\b", re.IGNORECASE)
SAFE_VERB = (r"jest|są|był|była|było|były|będzie|będą|został|została|zostało|zostały|zostanie|zostaną|"
             r"podlega|podlegają|przysługuje|przysługują|wynika|wynikają|dotyczy|dotyczą|wymaga|wymagają|"
             r"zależy|zależą|(?:może|mogą|powinien|powinna|powinno|powinny|musi|muszą) być")


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def is_question(s: str) -> bool:
    t = s.strip().strip('";„”')
    return t.endswith("?") or bool(re.match(r'^\W*Czy\b', s))


ABBR = {"art", "ust", "pkt", "dz", "r", "nr", "poz", "lit", "zm", "np", "tj", "ww", "tzw", "por", "in", "późn", "par", "sygn",
        "t", "j", "u", "o", "k", "p", "s", "a", "c", "w", "z", "m", "tekst", "jedn", "ze", "cyt", "zob", "wyr", "red", "prof", "dr"}


def sentence_span(s: str, pos: int):
    """Granice zdania wokół pozycji: kropka albo średnik przed wielką literą (bez skrótów), albo koniec tekstu."""
    cuts = []
    for m in re.finditer(r"(\w+|[)\]\"”/])([.;])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ„\"(])", s):
        if m.group(2) == "." and (m.group(1).lower() in ABBR or m.group(1).isdigit()):
            continue
        cuts.append(m.end())
    start = max([c for c in cuts if c <= pos], default=0)
    end = min([c for c in cuts if c > pos], default=len(s))
    return start, end


def clause_before(s: str, pos: int) -> str:
    """Tekst od początku zdania albo od ostatniego przecinka do pozycji."""
    start, _ = sentence_span(s, pos)
    left = s[start:pos]
    return left.rsplit(",", 1)[-1]


def in_quote(s: str, pos: int) -> bool:
    """Czy pozycja leży wewnątrz cudzysłowu (w obrębie zdania)."""
    a, _ = sentence_span(s, pos)
    left = s[a:pos]
    return left.count('"') % 2 == 1 or left.rfind("„") > left.rfind("”")


NEG_ADJ = re.compile(r"\bnie(?:dopuszczaln|zgodn|zasadn|uprawnion|ważn|skuteczn|możliw|istotn|prawidłow|właściw|wystarczając)\w*", re.IGNORECASE)
COPULA = re.compile(r"^(?:jest|są|był|była|było|były|będzie|będą|został|została|zostało|zostały|zostanie|zostaną)$", re.IGNORECASE)


def _cap(src: str, new: str) -> str:
    return new[0].upper() + new[1:] if src[:1].isupper() else new


# ------------------------------------------------------------------ negacja
def op_negation(s: str, rng: random.Random):
    cands = []
    for m in re.finditer(r"\b[Nn]ie (?=(?:%s)\b)" % SAFE_VERB, s):
        if in_quote(s, m.start()):
            continue
        a, b = sentence_span(s, m.start())
        sent = s[a:b]
        if CONCORD.search(sent) or re.search(r"\bnie tylko\b", sent, re.IGNORECASE):
            continue
        if len(re.findall(r"\bnie\b", s[a:m.start()].rsplit(",", 1)[-1], flags=re.IGNORECASE)) > 0:
            continue                                   # podwójne przeczenie w tej samej frazie
        rest = s[m.end():]
        cands.append(s[:m.start()] + (_cap(m.group(0), rest[:1]) + rest[1:]))
    for m in re.finditer(r"\b(?:%s)\b" % SAFE_VERB, s):
        a, b = sentence_span(s, m.start())
        if NEG_BEFORE.search(clause_before(s, m.start())) or CONCORD.search(s[a:b]) or in_quote(s, m.start()):
            continue
        if NEG_ADJ.search(clause_before(s, m.start())):
            continue                                   # „niedopuszczalne nie jest”
        prev = re.search(r"(\w+)\s*$", s[a:m.start()])
        if prev and COPULA.match(m.group(0)) and prev.group(1).lower().endswith(("ne", "ny", "na", "ni", "te", "ty", "ta", "ci")):
            continue                                   # szyk „dochodzone są”: wstawka dałaby „dochodzone nie są”
        if re.search(r"\b(to|tj\.|czyli)\s*$", s[a:m.start()], re.IGNORECASE):
            continue                                   # „to jest” w znaczeniu „czyli”
        if re.match(r"\s+(nie|także|również|tylko|jedynie|wyłącznie)\b", s[m.end():]):
            continue
        cands.append(s[:m.start()] + "nie " + s[m.start():])
    return rng.choice(cands) if cands else None


# ------------------------------------------------------------------ antonim
ADJ = r"(?:y|a|e|i|ą|ego|ej|emu|ym|ych|ymi|o)"
PREFIX_ADJ = ["dopuszczaln", "zgodn", "zasadn", "uprawnion", "ważn", "skuteczn", "możliw", "istotn", "prawidłow",
              "wystarczając"]
BODY = r"(?:organ\w*|sąd\w*|minist\w*|wojewod\w*|starost\w*)"
NEUTRAL_NOUN_CTX = re.compile(r"\b(ocen\w*|kontrol\w*|bada\w*|weryfik\w*|płaszczyźnie|kryteri\w*|względem|widzenia|kwesti\w*)\b[^,.;]{0,40}$",
                              re.IGNORECASE)
PREFIX_NOUN = ["dopuszczalnoś", "zgodnoś", "zasadnoś", "ważnoś", "skutecznoś", "prawidłowoś"]
ADVERB = ["prawidłowo", "skutecznie", "zasadnie"]


def op_antonym(s: str, rng: random.Random):
    cands = []
    # forma z „nie-” na formę bez
    stems_all = "|".join(PREFIX_ADJ) + "|" + "|".join(PREFIX_NOUN)
    for m in re.finditer(r"\b[Nn]ie((?:%s)\w*)" % stems_all, s):
        if re.match(r"(?:zgodnie|istotnie|możliwoś|właściwoś)", m.group(1), re.IGNORECASE) or in_quote(s, m.start()):
            continue
        if re.search(r"oś(?:ć|ci|cią)$", m.group(1)) and NEUTRAL_NOUN_CTX.search(s[:m.start()]):
            continue                                   # „ocena nieważności” nie zmienia się w zaprzeczenie
        cands.append(s[:m.start()] + _cap(m.group(0), m.group(1)) + s[m.end():])
    pats = [r"\b(?:%s)%s\b" % ("|".join(PREFIX_ADJ), ADJ), r"\b(?:%s)\b" % "|".join(ADVERB),
            r"(?<=\b%s\s)właściw%s\b" % ("organ", ADJ), r"\bwłaściw%s(?=\s+(?:%s|do\b|miejscowo|rzeczowo))" % (ADJ, BODY)]
    for pat in pats:
        for m in re.finditer(pat, s, flags=re.IGNORECASE):
            w = m.group(0)
            if w.lower() in ("zgodnie", "istotnie", "ważni", "zgodni", "właściwi", "możliwi"):
                continue
            if NEG_BEFORE.search(clause_before(s, m.start())) or in_quote(s, m.start()):
                continue
            cands.append(s[:m.start()] + _cap(w, "nie" + w.lower()) + s[m.end():])
    for m in re.finditer(r"\bkonieczn(%s)\b" % ADJ, s, flags=re.IGNORECASE):
        if NEG_BEFORE.search(clause_before(s, m.start())) or in_quote(s, m.start()):
            continue
        cands.append(s[:m.start()] + _cap(m.group(0), "zbędn" + m.group(1)) + s[m.end():])
    return rng.choice(cands) if cands else None


# ------------------------------------------------------------------ zakres
SCOPE_PAIRS = [(r"\bco najmniej\b", "co najwyżej"), (r"\bco najwyżej\b", "co najmniej"),
               (r"\bnie później niż\b", "nie wcześniej niż"), (r"\bnie wcześniej niż\b", "nie później niż"),
               (r"\bniezależnie od\b", "w zależności od")]


def op_scope(s: str, rng: random.Random):
    cands = []
    for m in re.finditer(r"\b(tylko|wyłącznie|jedynie)\b", s, flags=re.IGNORECASE):
        if re.search(r"\b(nie|li|i|lecz|ale|a)\s*$", s[:m.start()], re.IGNORECASE) or in_quote(s, m.start()):
            continue
        if re.match(r"\s+i\s+(wyłącznie|jedynie)\b", s[m.end():], re.IGNORECASE):
            continue
        if NEG_BEFORE.search(clause_before(s, m.start())):
            continue
        cands.append(s[:m.start()] + _cap(m.group(0), "nie tylko") + s[m.end():])
    for pat, rep in SCOPE_PAIRS:
        for m in re.finditer(pat, s, flags=re.IGNORECASE):
            if not in_quote(s, m.start()):
                cands.append(s[:m.start()] + _cap(m.group(0), rep) + s[m.end():])
    return rng.choice(cands) if cands else None


# ------------------------------------------------------------------ modalność
def op_modality(s: str, rng: random.Random):
    cands = []

    def add(m, rep):
        if not in_quote(s, m.start()):
            cands.append(s[:m.start()] + _cap(m.group(0), rep) + s[m.end():])

    for m in re.finditer(r"\bnie (musi|muszą)\b", s, flags=re.IGNORECASE):
        add(m, "nie może" if m.group(1).lower() == "musi" else "nie mogą")
    for m in re.finditer(r"\b(może|mogą)\b", s, flags=re.IGNORECASE):
        if NEG_BEFORE.search(clause_before(s, m.start())) or re.search(r"\bbyć\s*$", s[:m.start()], re.IGNORECASE):
            continue
        add(m, "musi" if m.group(1).lower() == "może" else "muszą")
    for m in re.finditer(r"\b(jest|są|był|była|byli) (uprawnion(?:y|a|e|i))\b", s, flags=re.IGNORECASE):
        if NEG_BEFORE.search(clause_before(s, m.start())):
            continue
        end = m.group(2)[len("uprawnion"):]
        add(m, m.group(1) + " zobowiązan" + end)
    for m in re.finditer(r"\b(ma|mają|miał|miała) prawo\b", s, flags=re.IGNORECASE):
        if NEG_BEFORE.search(clause_before(s, m.start())):
            continue
        add(m, m.group(1) + " obowiązek")
    for m in re.finditer(r"\b(powinien|powinna|powinno|musi|powinny|powinni|muszą) być\b", s, flags=re.IGNORECASE):
        if NEG_BEFORE.search(clause_before(s, m.start())) or CONCORD.search(s[slice(*sentence_span(s, m.start()))]):
            continue
        add(m, ("nie muszą" if m.group(1).lower() in ("powinny", "powinni", "muszą") else "nie musi") + " być")
    return rng.choice(cands) if cands else None


# ------------------------------------------------------------------ liczby i daty
DATE = r"\b\d{1,2}[./]\d{1,2}[./](\d{4})\b|\b\d{1,2} (?:%s) (\d{4})" % MONTHS
ACT = re.compile(r"\b(ustaw\w*|rozporządzeni\w*|dekret\w*|dyrektyw\w*|konwencj\w*)\b[^.;]{0,60}?\bz(?: dnia)?\s*$", re.IGNORECASE)


def _valid(orig: str, new: str, text, strict_end: str = "") -> bool:
    if text is None:
        return True
    t = squash(text)
    return (re.search(re.escape(squash(orig)) + strict_end, t) is not None
            and re.search(re.escape(squash(new)) + strict_end, t) is None)


def op_numeric(op: str, s: str, text):
    if op == "przepis":
        for m in re.finditer(r"\b(?:art\.|§|ust\.|pkt)\s*(\d+)", s):
            for step in (1, 2, 3):
                new = s[m.start():m.start(1)] + str(int(m.group(1)) + step)
                if _valid(m.group(0), new, text, r"(?!\d)"):
                    return s[:m.start()] + new + s[m.end():]
        return None
    if op in ("data", "data_aktu"):
        for m in re.finditer(DATE, s):
            if bool(ACT.search(s[:m.start()])) != (op == "data_aktu"):
                continue
            g = 1 if m.group(1) else 2
            new = s[m.start():m.start(g)] + str(int(m.group(g)) + 1)
            if _valid(m.group(0), new, text):
                return s[:m.start()] + new + s[m.end():]
        return None
    if op == "termin":
        for m in re.finditer(r"\b(\d{1,3})\s+(?:dni|tygodni|miesięcy|lat)\b", s):
            new = str(int(m.group(1)) + 7) + s[m.end(1):m.end()]
            if _valid(m.group(0), new, text):
                return s[:m.start()] + new + s[m.end():]
        return None
    if op == "kwota":
        for m in re.finditer(r"(\d[\d \xa0]*\d|\d)(?:,\d{2})?\s*(?:zł|złotych|PLN|EUR|euro)\b", s):
            digits = m.group(1).replace(" ", "").replace("\xa0", "")
            if not digits.isdigit():
                continue
            new = str(int(digits) * 2) + s[m.end(1):m.end()]
            if _valid(m.group(0), new, text):
                return s[:m.start()] + new + s[m.end():]
    return None


# ------------------------------------------------------------------ role
ROLE = [(r"\bpierwszej instancji\b", "drugiej instancji"), (r"\bdrugiej instancji\b", "pierwszej instancji"),
        (r"\bI instancji\b", "II instancji"), (r"\bII instancji\b", "I instancji"),
        (r"\borgan podatkowy\b", "podatnik"), (r"\borganu podatkowego\b", "podatnika"),
        (r"\borganowi podatkowemu\b", "podatnikowi"), (r"\borganem podatkowym\b", "podatnikiem"),
        (r"\bpodatnik\b", "organ podatkowy"), (r"\bpodatnika\b", "organu podatkowego"),
        (r"\bpodatnikowi\b", "organowi podatkowemu"), (r"\bpodatnikiem\b", "organem podatkowym"),
        (r"\bwierzyciel\b", "zobowiązany"), (r"\bwierzyciela\b(?! publiczn)", "zobowiązanego"), (r"\bwierzycielowi\b", "zobowiązanemu")]


def op_role(s: str, rng: random.Random):
    cands = []
    for pat, rep in ROLE:
        for m in re.finditer(pat, s, flags=re.IGNORECASE):
            if not in_quote(s, m.start()):
                cands.append(s[:m.start()] + _cap(m.group(0), rep) + s[m.end():])
    return rng.choice(cands) if cands else None


def mutate_v2(op: str, s: str, rng: random.Random, text=None):
    if is_question(s):
        return None
    if op == "negacja":
        return op_negation(s, rng)
    if op == "antonim":
        return op_antonym(s, rng)
    if op == "zakres":
        return op_scope(s, rng)
    if op == "modalność":
        return op_modality(s, rng)
    if op in NUM_OPS_V2:
        return op_numeric(op, s, text)
    if op == "role":
        return op_role(s, rng)
    if op == "neutralna":
        opts = [(p, f) for p, f in NEUTRAL if re.search(p, s)]
        if opts:
            p, f = rng.choice(opts)
            return re.sub(p, f, s, count=1)
    return None


def changed_span(orig: str, mut: str, pad: int = 70) -> str:
    """Krótki wycinek wokół zmienionego miejsca, do przeglądu: „…przed [oryginał → mutant] po…”."""
    i = 0
    while i < min(len(orig), len(mut)) and orig[i] == mut[i]:
        i += 1
    j = 0
    while j < min(len(orig), len(mut)) - i and orig[-1 - j] == mut[-1 - j]:
        j += 1
    a = orig.rfind(" ", 0, max(i - 1, 0)) + 1
    bo, bm = len(orig) - j, len(mut) - j
    eo = orig.find(" ", bo)
    eo = len(orig) if eo < 0 else eo
    em = bm + (eo - bo)
    return f"…{orig[max(a - pad, 0):a]}[{orig[a:eo]} → {mut[a:em]}]{orig[eo:eo + pad]}…"
