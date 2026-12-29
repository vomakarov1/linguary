"""Coverage and neutrality tests for `IPA_REFERENCE` and `ipa_key`."""

from __future__ import annotations

from importlib import resources

from linguary.adapters.pronunciation.source import SNAPSHOT
from linguary.application.layout.ipa_reference import IPA_REFERENCE, ipa_key
from linguary.domain.pronunciation_normalize import normalize_display_ipa


def test_ipa_reference_uses_book_neutral_examples() -> None:
    examples = " ".join(item.example for item in IPA_REFERENCE)
    assert "Cheshire" not in examples
    assert "waistcoat" not in examples
    assert "weɪskəʊt" not in examples


def test_ipa_reference_covers_100_percent_of_normalized_en_uk_and_en_us() -> None:
    """Every non-ASCII symbol across all bundled UK and US rows is covered."""
    import gzip

    data_dir = resources.files("linguary.adapters.pronunciation").joinpath("data", SNAPSHOT)
    by_length = tuple(sorted((item.symbol for item in IPA_REFERENCE), key=len, reverse=True))
    uncovered: set[str] = set()
    total_rows = 0

    for filename, variant in (("en_UK.tsv.gz", "uk"), ("en_US.txt.gz", "us")):
        text = gzip.decompress(data_dir.joinpath(filename).read_bytes()).decode("utf-8")
        lines = text.splitlines()
        total_rows += len(lines)
        for line in lines:
            parts = line.split("\t")
            form, ipa_field = parts[0], parts[1]
            for part in ipa_field.split(","):
                stripped = part.strip()
                if not stripped:
                    continue
                display = normalize_display_ipa(stripped, variant=variant, form=form)
                index = 0
                while index < len(display):
                    matched = None
                    for symbol in by_length:
                        if display.startswith(symbol, index):
                            matched = symbol
                            break
                    if matched is not None:
                        index += len(matched)
                        continue
                    char = display[index]
                    if ord(char) > 127:
                        uncovered.add(char)
                    index += 1

    assert total_rows > 250_000
    assert uncovered == set(), f"Uncovered non-ASCII IPA symbols: {sorted(uncovered)}"


def test_ipa_key_handles_normalized_diphthongs_and_long_vowels() -> None:
    symbols = {item.symbol for item in ipa_key(("/ˈkɜːnəl/", "/nɪə/", "/skweə/", "/kjʊə/", "/ˌɑːftəˈnuːn/"))}
    assert {"ˈ", "ˌ", "ɜː", "ə", "ɪə", "eə", "ʊə", "ɑː", "uː", "j"} <= symbols


def test_ipa_key_includes_j_and_self_contained_eth_without_theta() -> None:
    entries = ipa_key(("/ðɪs/", "/jɔːnd/", "/pɪˈkjuːlɪə/"))
    by_symbol = {item.symbol: item for item in entries}
    assert "θ" not in by_symbol
    assert "ð" in by_symbol
    assert "то же" not in by_symbol["ð"].description.casefold()
    assert "кончик языка" in by_symbol["ð"].description.casefold()
    assert "j" in by_symbol
    assert "«й»" in by_symbol["j"].description


def test_ipa_reference_drops_t_adds_i_and_uses_epsilon_examples() -> None:
    by_symbol = {item.symbol: item for item in IPA_REFERENCE}
    assert "t" not in by_symbol

    assert "i" in by_symbol
    assert by_symbol["i"].example == "happy /ˈhæpi/"
    assert "UK" in by_symbol["i"].description
    assert "US" in by_symbol["i"].description

    happy_symbols = {item.symbol for item in ipa_key(("/ˈhæpi/",))}
    assert "i" in happy_symbols
    assert "iː" not in happy_symbols

    see_symbols = {item.symbol for item in ipa_key(("/siː/",))}
    assert "iː" in see_symbols
    assert "i" not in see_symbols

    assert by_symbol["j"].example == "yes /jɛs/"
    assert by_symbol["w"].example == "well /wɛl/"


def test_ipa_reference_non_diphthong_examples_introduce_no_foreign_diphthongs() -> None:
    by_symbol = {item.symbol: item for item in IPA_REFERENCE}
    assert by_symbol["tʃ"].example == "chin /tʃɪn/"
    assert by_symbol["ˈ"].example == "begin /bɪˈɡɪn/"
    assert by_symbol["ə"].example == "cinema /ˈsɪnəmə/"
    assert by_symbol["ɡ"].example == "big /bɪɡ/"

    diphthongs = {item.symbol for item in IPA_REFERENCE if item.group == "diphthongs"}
    for item in IPA_REFERENCE:
        if item.group == "diphthongs":
            continue
        used_in_example = {sym.symbol for sym in ipa_key((item.example,))}
        assert not (used_in_example & diphthongs), (
            f"Non-diphthong sign {item.symbol!r} example {item.example!r} introduces diphthongs "
            f"{sorted(used_in_example & diphthongs)}"
        )


def test_ipa_reference_uses_accessible_russian_wording_without_jargon() -> None:
    from linguary.application.layout.ipa_reference import ipa_symbol_display

    by_symbol = {item.symbol: item for item in IPA_REFERENCE}
    assert (
        by_symbol["ə"].description
        == "слабый безударный звук между «а» и «э» (как первое «о» в «молоко»)"
    )
    assert by_symbol["ˌ"].description == "второе, более слабое ударение в длинном слове"
    assert by_symbol["əʊ"].description == "от слабого «э»/«а» к «у»; в US — /oʊ/"
    assert by_symbol["ɪə"].description == "от краткого «и» к слабому «э»/«а»"
    assert by_symbol["eə"].description == "от «э» к слабому «э»/«а»"
    assert by_symbol["ʊə"].description == "от краткого «у» к слабому «э»/«а»"

    for item in IPA_REFERENCE:
        for variants in (None, frozenset({"uk"}), frozenset({"us"})):
            _, desc = ipa_symbol_display(item, ipa_variants=variants)
            folded = desc.casefold()
            assert "неясн" not in folded, (item.symbol, variants, desc)
            assert "побочн" not in folded, (item.symbol, variants, desc)


def test_ipa_key_for_uk_normalized_dress_and_diphthongs_omits_standalone_e() -> None:
    displayed = (
        normalize_display_ipa("/dres/", variant="uk", form="dress"),
        normalize_display_ipa("/ˈdeɪdres/", variant="uk", form="daydress"),
        normalize_display_ipa("/skweə/", variant="uk", form="square"),
        normalize_display_ipa("/mɑːʃˈmæləʊ/", variant="uk", form="marshmallow"),
    )
    symbols = {item.symbol for item in ipa_key(displayed)}
    assert "e" not in symbols
    assert {"ɛ", "eɪ", "eə", "ˌ", "ˈ", "ɑː", "æ", "əʊ"} <= symbols


def test_ipa_reference_happy_i_mentions_prevocalic_position_for_uk_and_covers_mysterious() -> None:
    from linguary.application.layout.ipa_reference import ipa_symbol_display

    by_symbol = {item.symbol: item for item in IPA_REFERENCE}
    _, uk_desc = ipa_symbol_display(by_symbol["i"], ipa_variants=frozenset({"uk"}))
    _, us_desc = ipa_symbol_display(by_symbol["i"], ipa_variants=frozenset({"us"}))
    assert "в конце слова и перед гласной" in uk_desc
    assert "в конце слова и перед гласной" in by_symbol["i"].description
    assert "перед гласной" not in us_desc

    normalized = normalize_display_ipa("/mɪˈstɪərɪəs/", variant="uk", form="mysterious")
    assert normalized == "/mɪˈstɪəriəs/"
    assert {"ˈ", "ɪ", "ɪə", "i", "ə"} <= {item.symbol for item in ipa_key((normalized,))}
