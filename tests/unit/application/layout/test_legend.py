"""Legend lines and the IPA key for the signs a book actually uses.

The legend is the mockup wording for layers that are present. It has no
chapter dictionary, self-check, indexes, or the introduction that names
Lewis Carroll. The IPA key is the static reference, filtered to signs that
occur.
"""

from __future__ import annotations

from linguary.application.layout.ipa_reference import IPA_REFERENCE, ipa_key
from linguary.application.layout.legend import LayoutFeatures, legend_lines

_ORIGINAL = "Абзац оригинала всегда идёт первым."
_TRANSLATION = (
    "Строка с линией слева — перевод этой части абзаца. "
    "Переведены не все абзацы: остальные вы читаете сами, с подсказками или без них. "
    "По мере чтения переводов становится меньше — так вы постепенно привыкаете к тексту. "
    "Старайтесь сначала прочитать абзац оригинала целиком и только потом сверяться с переводом."
)
_NOTES = (
    "Маленькая цифра после слова — номер примечания. "
    "Примечания стоят сразу под абзацем, и в каждом абзаце нумерация начинается с единицы. "
    "Слово жирным через тире — быстрый перевод; текст без тире — пояснение выражения или грамматики. "
    "Не пытайтесь заучивать все подсказки подряд: достаточно понять смысл и читать дальше."
)
_IPA = (
    "Транскрипция дана в косых чертах. "
    "UK и US — британское и американское произношение. Ключ к знакам — в следующем разделе."
)
_SPEAKERS = "В примечании «Говорит …» — кто произносит реплику, если она дана без перевода."
_POEM = "Стихи и песни в книге переведены цельными строками с сохранением смысла и живого ритма оригинала."
_LABELS = (
    "Игра слов.",
    "Ложный друг.",
    "Речь персонажа.",
    "Пародия.",
)
_SECTIONS = (
    ("previously", "«Previously in…» — короткое напоминание на языке оригинала перед главой"),
    ("who_is_who", "«Кто есть кто» — новые персонажи"),
    ("review", "«Повторим» — знакомые слова, которые снова встретятся"),
    ("before_you_read", "«Before You Read» — трудные места главы"),
)
_MOCKUP_SIGNS = (
    ("ˈ", "begin /bɪˈɡɪn/", "ударение на следующем слоге"),
    ("ː", "see /siː/", "звук долгий"),
    ("ɪ", "sit /sɪt/", "краткий, между «и» и «ы»"),
    ("æ", "cat /kæt/", "между «э» и «а», рот открыт шире"),
    ("ʌ", "cup /kʌp/", "краткое «а»"),
    ("ɜː", "bird /bɜːd/", "долгое напряжённое «э» (похоже на «ё» без «й», губы не округлять)"),
    ("ə", "cinema /ˈsɪnəmə/", "слабый безударный звук между «а» и «э» (как первое «о» в «молоко»)"),
    ("eɪ", "day /deɪ/", "«эй»"),
    ("əʊ", "go /ɡəʊ/ (UK)", "от слабого «э»/«а» к «у»; в US — /oʊ/"),
    ("θ", "think /θɪŋk/", "глухой: кончик языка между зубами"),
    ("ð", "this /ðɪs/", "звонкий: кончик языка между зубами"),
    ("ŋ", "sing /sɪŋ/", "«н» задней частью языка, без «г»"),
    ("j", "yes /jɛs/", "«й» (как в «йод», не «дж»)"),
    ("w", "well /wɛl/", "губы трубочкой, краткое «у»"),
    ("tʃ", "chin /tʃɪn/", "более твёрдое, чем русское «ч»"),
)


def _features(
    *,
    has_translation: bool = False,
    has_notes: bool = False,
    labels: frozenset[str] = frozenset(),
    has_ipa: bool = False,
    has_poems: bool = False,
    has_speakers: bool = False,
    sections: frozenset[str] = frozenset(),
    fades_translation: bool = True,
) -> LayoutFeatures:
    return LayoutFeatures(
        has_translation,
        has_notes,
        labels,
        has_ipa,
        has_poems,
        has_speakers,
        sections,
        fades_translation=fades_translation,
    )


def _symbols(ipas: list[str]) -> tuple[str, ...]:
    return tuple(item.symbol for item in ipa_key(ipas))


def _label_line(*labels: str) -> str:
    listed = ", ".join(label.rstrip(".") for label in labels) + "."
    return (
        "Пометка в начале примечания называет его вид: "
        f"{listed} Примечание без такой пометки объясняет слово, выражение или устройство фразы."
    )


def _section_line(*keys: str) -> str:
    text = {key: phrase for key, phrase in _SECTIONS}
    return "Перед главой: " + "; ".join(text[key] for key in keys) + "."


def test_ipa_key_lists_only_used_symbols() -> None:
    """Used signs keep the mockup example and description, in reference order."""
    by_symbol = {item.symbol: item for item in IPA_REFERENCE}
    assert len(by_symbol) == len(IPA_REFERENCE)
    for symbol, example, description in _MOCKUP_SIGNS:
        entry = by_symbol[symbol]
        assert (entry.symbol, entry.example, entry.description) == (symbol, example, description)
        assert entry.group
    order = tuple(item.symbol for item in IPA_REFERENCE)
    for longer, shorter in (
        ("tʃ", "ʃ"),
        ("dʒ", "ʒ"),
        ("eɪ", "e"),
        ("eɪ", "ɪ"),
        ("iː", "i"),
        ("ɜː", "ɜ"),
        ("ɜː", "ː"),
        ("əʊ", "ə"),
        ("əʊ", "ʊ"),
    ):
        assert order.index(longer) < order.index(shorter)

    used = _symbols(["/ˈweɪskəʊt/", "/kæt/", "/ˈweɪskəʊt/"])
    assert used == tuple(symbol for symbol in order if symbol in {"ˈ", "w", "eɪ", "əʊ", "æ"})
    assert "t" not in used
    assert "θ" not in used
    assert "ɪ" not in used
    assert "ə" not in used
    assert "ʊ" not in used
    assert ipa_key([]) == ()
    assert ipa_key(["", "/"]) == ()


def test_multichar_symbols_matched_greedily() -> None:
    """The longest sign wins. Its parts are listed only when they occur alone."""
    order = tuple(item.symbol for item in IPA_REFERENCE)
    cheshire = _symbols(["/ˈtʃeʃə/"])
    assert "tʃ" in cheshire
    assert "t" not in cheshire
    assert "ʃ" in cheshire
    assert "e" in cheshire
    assert cheshire == tuple(symbol for symbol in order if symbol in set(cheshire))

    assert _symbols(["/dʒʌmp/"]) == tuple(symbol for symbol in order if symbol in {"dʒ", "ʌ"})
    assert "ʒ" not in _symbols(["/dʒʌmp/"])
    assert _symbols(["/siː/"]) == ("iː", "ː")
    assert "i" not in _symbols(["/siː/"])
    assert _symbols(["/ˈhæpi/"]) == tuple(symbol for symbol in order if symbol in {"ˈ", "æ", "i"})

    assert _symbols(["/teɪl/"]) == ("eɪ",)
    assert "e" not in _symbols(["/teɪl/"])
    assert "ɪ" not in _symbols(["/teɪl/"])
    assert _symbols(["/bɜːd/"]) == ("ɜː", "ː")
    assert _symbols(["/ɡəʊ/"]) == ("əʊ", "ɡ")
    assert "ʊ" not in _symbols(["/əˈbaʊt/"])
    assert "aʊ" in _symbols(["/əˈbaʊt/"])
    assert _symbols(["/maɪ/"]) == ("aɪ",)
    assert _symbols(["/oʊ/"]) == ("oʊ",)
    assert "ɪ" not in _symbols(["/nɪə/"])
    assert "ə" not in _symbols(["/nɪə/"])

    both = _symbols(["/teɪl/", "/sɪt/", "/siː/", "/eː/"])
    assert "eɪ" in both and "ɪ" in both and "iː" in both and "ː" in both
    assert "t" not in both
    assert both.index("eɪ") < both.index("ɪ")
    assert both.index("eɪ") < both.index("ː")
    combined = _symbols(["/bɜːd eː/"])
    assert combined.index("ɜː") < combined.index("ː")
    assert _symbols(["xɪ"]) == ("ɪ",)


def test_legend_lists_only_present_labels() -> None:
    """Kind names that occur are listed in label order. Absent layers are omitted."""
    assert legend_lines(_features()) == ()
    lines = legend_lines(_features(
        has_notes=True,
        labels=frozenset({"Пародия.", "Игра слов.", "vocabulary", "не метка"}),
    ))
    assert lines == (
        _ORIGINAL,
        _NOTES,
        _label_line("Игра слов.", "Пародия."),
    )
    by_kind = legend_lines(_features(
        labels=frozenset({
            "false_friend",
            "grammar",
            "idiom",
            "cultural_reference",
            "semantic_relation",
            "wordplay",
        }),
    ))
    assert by_kind == (
        _ORIGINAL,
        _label_line("Игра слов.", "Ложный друг."),
    )
    assert _TRANSLATION not in lines
    assert _IPA not in lines
    assert _SPEAKERS not in lines
    assert _POEM not in lines


def test_legend_omits_dictionary_self_check_and_indexes() -> None:
    """A full legend still has no dictionary, self-check, index, or author introduction."""
    lines = legend_lines(_features(
        has_translation=True,
        has_notes=True,
        labels=frozenset(_LABELS),
        has_ipa=True,
        has_poems=True,
        has_speakers=True,
        sections=frozenset(key for key, _phrase in _SECTIONS),
    ))
    assert lines == (
        _ORIGINAL,
        _TRANSLATION,
        _NOTES,
        _label_line(*_LABELS),
        _IPA,
        _SPEAKERS,
        _POEM,
        _section_line("previously", "who_is_who", "review", "before_you_read"),
    )
    text = "\n".join(lines)
    for phrase in (
        "словарь",
        "самопроверк",
        "указател",
        "Кэрролл",
        "Льюис",
        "После главы",
        "В конце книги",
        "листать",
    ):
        assert phrase not in text
    partial = legend_lines(_features(
        sections=frozenset({"before_you_read", "who_is_who", "index", "dictionary"}),
    ))
    assert partial == (
        _ORIGINAL,
        _section_line("who_is_who", "before_you_read"),
    )


def test_poem_line_only_with_poems() -> None:
    """The subscript line follows the poem flag, not the parody label."""
    without = legend_lines(_features(
        has_translation=True,
        has_speakers=True,
        has_poems=False,
        labels=frozenset({"Пародия."}),
        sections=frozenset({"review"}),
    ))
    assert _POEM not in without
    assert _SPEAKERS in without
    assert _label_line("Пародия.") in without

    with_poems = legend_lines(_features(
        has_translation=True,
        has_speakers=True,
        has_poems=True,
        sections=frozenset({"previously", "review"}),
    ))
    assert with_poems.index(_SPEAKERS) < with_poems.index(_POEM)
    assert with_poems.index(_POEM) < with_poems.index(
        _section_line("previously", "review")
    )
    assert legend_lines(_features(has_poems=True)) == (_ORIGINAL, _POEM)


def test_legend_lines_include_progression_guidance_and_previously() -> None:
    """Legend translation line explains gradual reduction and includes Previously when present."""
    lines = legend_lines(_features(
        has_translation=True,
        has_notes=True,
        sections=frozenset({"previously"}),
    ))
    assert lines == (
        _ORIGINAL,
        _TRANSLATION,
        _NOTES,
        _section_line("previously"),
    )
    translation_line = lines[1]
    assert "По мере чтения переводов становится меньше" in translation_line
    assert "«Previously in…» — короткое напоминание на языке оригинала перед главой" in lines[-1]
    text = "\n".join(lines)
    for phrase in (
        "словарь",
        "самопроверк",
        "указател",
        "Кэрролл",
        "Льюис",
        "После главы",
        "В конце книги",
        "листать",
    ):
        assert phrase not in text


def test_legend_label_punctuation_section_period_and_fades_translation() -> None:
    """Labels join cleanly without '., ', sections end with '.', and fades_translation toggles progression sentence."""
    lines = legend_lines(_features(
        has_translation=True,
        labels=frozenset({"wordplay", "speech_style"}),
        sections=frozenset({"previously"}),
        fades_translation=False,
    ))
    assert "Игра слов, Речь персонажа." in lines[2]
    assert "Игра слов., Речь персонажа." not in lines[2]
    assert lines[3] == "Перед главой: «Previously in…» — короткое напоминание на языке оригинала перед главой."
    assert "По мере чтения переводов становится меньше" not in lines[1]
    assert "Старайтесь сначала прочитать абзац оригинала целиком" in lines[1]
    assert legend_lines(_features(fades_translation=True)) == ()
    assert legend_lines(_features(fades_translation=False)) == ()


def test_legend_honest_ipa_variants_and_standalone_ipa_description() -> None:
    """Legend reports only actual IPA variants (UK/US) and explains standalone `Произношение:` notes."""
    uk_only = legend_lines(
        LayoutFeatures(
            has_translation=False,
            has_notes=False,
            labels=frozenset(),
            has_ipa=True,
            has_poems=False,
            has_speakers=False,
            sections=frozenset(),
            ipa_variants=frozenset({"uk"}),
            has_standalone_ipa=True,
        )
    )
    assert len(uk_only) == 2
    assert "Все транскрипции даны в британском варианте (UK)." in uk_only[1]
    assert "US" not in uk_only[1]
    assert "Слова с произношением и кратким переводом (без цифры в тексте) идут отдельной строкой под абзацем." in uk_only[1]
    assert "Произношение:" not in uk_only[1]
    assert "a, b, c" not in uk_only[1]
    assert "Ключ к знакам — в следующем разделе." in uk_only[1]
    assert "на следующей странице" not in uk_only[1]

    us_only = legend_lines(
        LayoutFeatures(
            has_translation=False,
            has_notes=False,
            labels=frozenset(),
            has_ipa=True,
            has_poems=False,
            has_speakers=False,
            sections=frozenset(),
            ipa_variants=frozenset({"us"}),
            has_standalone_ipa=False,
        )
    )
    assert "Все транскрипции даны в американском варианте (US)." in us_only[1]
    assert "UK" not in us_only[1]
    assert "Слова с произношением" not in us_only[1]
    assert "Слова только с произношением" not in us_only[1]


def test_layout_features_show_ipa_variant() -> None:
    """`show_ipa_variant` hides the variant tag iff exactly one normalized variant is active."""
    base = dict(
        has_translation=False,
        has_notes=False,
        labels=frozenset(),
        has_ipa=True,
        has_poems=False,
        has_speakers=False,
        sections=frozenset(),
    )
    assert LayoutFeatures(**base, ipa_variants=frozenset({"uk"})).show_ipa_variant is False
    assert LayoutFeatures(**base, ipa_variants=frozenset({"us"})).show_ipa_variant is False
    assert LayoutFeatures(**base, ipa_variants=frozenset({"UK", "uk"})).show_ipa_variant is False
    assert LayoutFeatures(**base, ipa_variants=frozenset({"au"})).show_ipa_variant is True
    assert LayoutFeatures(**base, ipa_variants=frozenset({"uk", "us"})).show_ipa_variant is True
    assert LayoutFeatures(**base, ipa_variants=frozenset()).show_ipa_variant is True


def test_legend_lines_english_help_no_translation() -> None:
    """`english_help=True` without translation uses honest English-help notes, speaker wording, and letter IPA."""
    lines = legend_lines(
        LayoutFeatures(
            has_translation=False,
            has_notes=True,
            labels=frozenset({"wordplay", "false_friend"}),
            has_ipa=True,
            has_poems=False,
            has_speakers=True,
            sections=frozenset({"who_is_who"}),
            ipa_variants=frozenset({"uk"}),
            has_standalone_ipa=True,
            english_help=True,
        )
    )
    joined = "\n".join(lines)
    assert "Книга читается в оригинале без перевода абзацев." in joined
    assert "объясняют трудные слова и выражения на простом английском" in joined
    assert "быстрый перевод" not in joined
    assert "В примечании «Говорит …» — кто произносит реплику, если это не названо в тексте." in joined
    assert "если она дана без перевода" not in joined
    assert "Стихи и песни в книге переведены" not in joined
    assert "Слова только с произношением (без перевода) идут отдельной строкой под абзацем." in joined
    assert "Произношение:" not in joined
    assert "a, b, c" not in joined
    assert "Все транскрипции даны в британском варианте (UK)." in joined
    assert "US" not in joined

    # When translation IS present, standard bilingual notes and speaker wording stay active.
    with_translation = legend_lines(
        LayoutFeatures(
            has_translation=True,
            has_notes=True,
            labels=frozenset(),
            has_ipa=False,
            has_poems=False,
            has_speakers=True,
            sections=frozenset(),
            english_help=True,
        )
    )
    assert _NOTES in with_translation
    assert _SPEAKERS in with_translation

    # `english_help=True` alone with no active layers still returns empty tuple.
    assert (
        legend_lines(
            LayoutFeatures(
                has_translation=False,
                has_notes=False,
                labels=frozenset(),
                has_ipa=False,
                has_poems=False,
                has_speakers=False,
                sections=frozenset(),
                english_help=True,
            )
        )
        == ()
    )
