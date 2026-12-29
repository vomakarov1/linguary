"""Static IPA key and the signs used by one set of transcriptions.

`ipa_key` does not read a book. It walks each transcription left to right,
takes the longest reference sign at the current position, and skips one
character when nothing matches. The result is those signs in reference
order, without duplicates. A longer sign does not also list its parts
unless those parts occur on their own, except for the length mark `ː`,
which is included whenever any long vowel occurs.

Multi-character signs come first, before the single characters they contain.
All examples are book-neutral common English words, and the table covers 100%
of non-ASCII signs in normalized `en_UK.txt` and `en_US.txt`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class IpaSymbol:
    """One IPA sign with a fixed example, a Russian description, and a group id."""

    symbol: str
    example: str
    description: str
    group: str = ""


IPA_GROUP_LABELS: tuple[tuple[str, str], ...] = (
    ("short_vowels", "Краткие гласные"),
    ("long_vowels", "Долгие гласные"),
    ("diphthongs", "Дифтонги"),
    ("consonants", "Согласные"),
    ("stress", "Ударение и долгота"),
)

IPA_REFERENCE: tuple[IpaSymbol, ...] = (
    IpaSymbol("tʃ", "chin /tʃɪn/", "более твёрдое, чем русское «ч»", "consonants"),
    IpaSymbol("dʒ", "jump /dʒʌmp/", "звонкое «дж»", "consonants"),
    IpaSymbol("eɪ", "day /deɪ/", "«эй»", "diphthongs"),
    IpaSymbol("aɪ", "my /maɪ/", "«ай»", "diphthongs"),
    IpaSymbol("ɔɪ", "boy /bɔɪ/", "«ой»", "diphthongs"),
    IpaSymbol("aʊ", "now /naʊ/", "«ау»", "diphthongs"),
    IpaSymbol("əʊ", "go /ɡəʊ/ (UK)", "от слабого «э»/«а» к «у»; в US — /oʊ/", "diphthongs"),
    IpaSymbol("oʊ", "go /ɡoʊ/ (US)", "от «о» к «у»; в UK — /əʊ/", "diphthongs"),
    IpaSymbol("ɪə", "near /nɪə/", "от краткого «и» к слабому «э»/«а»", "diphthongs"),
    IpaSymbol("eə", "square /skweə/", "от «э» к слабому «э»/«а»", "diphthongs"),
    IpaSymbol("ʊə", "cure /kjʊə/", "от краткого «у» к слабому «э»/«а»", "diphthongs"),
    IpaSymbol("iː", "see /siː/", "долгое «и»", "long_vowels"),
    IpaSymbol("uː", "food /fuːd/", "долгое «у»", "long_vowels"),
    IpaSymbol("ɑː", "car /kɑː/", "долгое глубокое «а»", "long_vowels"),
    IpaSymbol("ɔː", "law /lɔː/", "долгое «о»", "long_vowels"),
    IpaSymbol(
        "ɜː",
        "bird /bɜːd/",
        "долгое напряжённое «э» (похоже на «ё» без «й», губы не округлять)",
        "long_vowels",
    ),
    IpaSymbol("ˈ", "begin /bɪˈɡɪn/", "ударение на следующем слоге", "stress"),
    IpaSymbol("ˌ", "afternoon /ˌɑːftəˈnuːn/", "второе, более слабое ударение в длинном слове", "stress"),
    IpaSymbol("ː", "see /siː/", "звук долгий", "stress"),
    IpaSymbol("ɪ", "sit /sɪt/", "краткий, между «и» и «ы»", "short_vowels"),
    IpaSymbol(
        "i",
        "happy /ˈhæpi/",
        "чистое «и» (в UK безударное — в конце слова и перед гласной; в US также долгое)",
        "short_vowels",
    ),
    IpaSymbol("e", "bed /bed/", "краткое «э»", "short_vowels"),
    IpaSymbol("ɛ", "bed /bɛd/", "открытое «э»", "short_vowels"),
    IpaSymbol("æ", "cat /kæt/", "между «э» и «а», рот открыт шире", "short_vowels"),
    IpaSymbol("ʌ", "cup /kʌp/", "краткое «а»", "short_vowels"),
    IpaSymbol("ɒ", "hot /hɒt/ (UK)", "краткое открытое «о»", "short_vowels"),
    IpaSymbol("ɑ", "father /ˈfɑðɝ/ (US)", "глубокое «а»", "short_vowels"),
    IpaSymbol("ɔ", "law /lɔ/ (US)", "открытое «о»", "short_vowels"),
    IpaSymbol("ʊ", "book /bʊk/", "краткое «у»", "short_vowels"),
    IpaSymbol(
        "ə",
        "cinema /ˈsɪnəmə/",
        "слабый безударный звук между «а» и «э» (как первое «о» в «молоко»)",
        "short_vowels",
    ),
    IpaSymbol("ɜ", "nurse /nɜs/", "как /ɜː/, но короткий", "short_vowels"),
    IpaSymbol("ɝ", "bird /bɝd/ (US)", "«ё» с призвуком «р» (US)", "short_vowels"),
    IpaSymbol("θ", "think /θɪŋk/", "глухой: кончик языка между зубами", "consonants"),
    IpaSymbol("ð", "this /ðɪs/", "звонкий: кончик языка между зубами", "consonants"),
    IpaSymbol("ʃ", "ship /ʃɪp/", "«ш»", "consonants"),
    IpaSymbol("ʒ", "vision /ˈvɪʒən/", "мягкое «ж»", "consonants"),
    IpaSymbol("ŋ", "sing /sɪŋ/", "«н» задней частью языка, без «г»", "consonants"),
    IpaSymbol("ɡ", "big /bɪɡ/", "твёрдое «г»", "consonants"),
    IpaSymbol("j", "yes /jɛs/", "«й» (как в «йод», не «дж»)", "consonants"),
    IpaSymbol("w", "well /wɛl/", "губы трубочкой, краткое «у»", "consonants"),
)

_GROUP_BY_SYMBOL: dict[str, str] = {item.symbol: item.group for item in IPA_REFERENCE}

_UK_ONLY_DISPLAY: dict[str, tuple[str, str]] = {
    "əʊ": ("go /ɡəʊ/", "от слабого «э»/«а» к «у»"),
    "i": ("happy /ˈhæpi/", "чистое безударное «и» (в конце слова и перед гласной)"),
    "ɒ": ("hot /hɒt/", "краткое открытое «о»"),
}

_US_ONLY_DISPLAY: dict[str, tuple[str, str]] = {
    "oʊ": ("go /ɡoʊ/", "от «о» к «у»"),
    "i": ("happy /ˈhæpi/", "чистое «и» (безударное в конце слова или долгое)"),
    "ɑ": ("father /ˈfɑðɝ/", "глубокое «а»"),
    "ɔ": ("law /lɔ/", "открытое «о»"),
    "ɝ": ("bird /bɝd/", "«ё» с призвуком «р»"),
}

_BY_LENGTH: tuple[IpaSymbol, ...] = tuple(
    sorted(IPA_REFERENCE, key=lambda item: len(item.symbol), reverse=True)
)


def ipa_symbol_display(
    symbol: IpaSymbol,
    *,
    ipa_variants: Iterable[str] | None = None,
    variants: Iterable[str] | None = None,
) -> tuple[str, str]:
    """Return variant-clean `(example, description)` for `symbol`."""
    raw = ipa_variants if ipa_variants is not None else variants
    active = (
        {item.strip().lower() for item in raw if item and item.strip()}
        if raw is not None
        else set()
    )
    if active == {"uk"}:
        return _UK_ONLY_DISPLAY.get(symbol.symbol, (symbol.example, symbol.description))
    if active == {"us"}:
        return _US_ONLY_DISPLAY.get(symbol.symbol, (symbol.example, symbol.description))
    return (symbol.example, symbol.description)


def ipa_key(ipas: Iterable[str]) -> tuple[IpaSymbol, ...]:
    """Signs from `IPA_REFERENCE` that occur in `ipas`, in reference order.

    Matching is greedy: at each position the longest reference sign wins.
    A character that starts no sign is skipped. One sign is returned once
    even when several transcriptions use it. Parts of a longer sign are
    included only when the same characters also occur outside that sign,
    except for the length mark `ː`, which is added whenever any matched
    symbol contains `ː`.
    """
    found: set[str] = set()
    for ipa in ipas:
        index = 0
        while index < len(ipa):
            matched = _match_at(ipa, index)
            if matched is None:
                index += 1
                continue
            found.add(matched.symbol)
            index += len(matched.symbol)
    if any("ː" in sym for sym in found):
        found.add("ː")
    return tuple(item for item in IPA_REFERENCE if item.symbol in found)


def _match_at(ipa: str, index: int) -> IpaSymbol | None:
    """Longest reference sign starting at `index`, if any."""
    for item in _BY_LENGTH:
        if ipa.startswith(item.symbol, index):
            return item
    return None
