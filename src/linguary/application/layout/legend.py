"""Legend lines for the layers, labels, and sections a book actually uses.

The lines are the mockup's wording. A chapter dictionary, a self-check,
indexes, and the introduction that names the author are not included.
Nothing is read from a book and nothing is written.
"""

from __future__ import annotations

from dataclasses import dataclass

_ORIGINAL = "Абзац оригинала всегда идёт первым."
_TRANSLATION_FADING = (
    "Строка с линией слева — перевод этой части абзаца. "
    "Переведены не все абзацы: остальные вы читаете сами, с подсказками или без них. "
    "По мере чтения переводов становится меньше — так вы постепенно привыкаете к тексту. "
    "Старайтесь сначала прочитать абзац оригинала целиком и только потом сверяться с переводом."
)
_TRANSLATION_STEADY = (
    "Строка с линией слева — перевод этой части абзаца. "
    "Переведены не все абзацы: остальные вы читаете сами, с подсказками или без них. "
    "Старайтесь сначала прочитать абзац оригинала целиком и только потом сверяться с переводом."
)
_NOTES = (
    "Маленькая цифра после слова — номер примечания. "
    "Примечания стоят сразу под абзацем, и в каждом абзаце нумерация начинается с единицы. "
    "Слово жирным через тире — быстрый перевод; текст без тире — пояснение выражения или грамматики. "
    "Не пытайтесь заучивать все подсказки подряд: достаточно понять смысл и читать дальше."
)
_NOTES_ENGLISH_HELP = (
    "Книга читается в оригинале без перевода абзацев. "
    "Маленькая цифра после слова — номер примечания сразу под абзацем "
    "(в каждом абзаце нумерация начинается с единицы). "
    "Большинство примечаний объясняют трудные слова и выражения на простом английском; "
    "для игры слов, ложных друзей переводчика и культурных реалий даются короткие пояснения на русском. "
    "Не пытайтесь заучивать все подсказки подряд: достаточно понять смысл и читать дальше."
)
_IPA_PREFIX = "Транскрипция дана в косых чертах."
_IPA_UK_ONLY = "Все транскрипции даны в британском варианте (UK)."
_IPA_US_ONLY = "Все транскрипции даны в американском варианте (US)."
_IPA_BOTH = "UK и US — британское и американское произношение."
_IPA_STANDALONE = (
    "Слова с произношением и кратким переводом (без цифры в тексте) идут отдельной строкой под абзацем."
)
_IPA_STANDALONE_ENGLISH_HELP = (
    "Слова только с произношением (без перевода) идут отдельной строкой под абзацем."
)
_IPA_KEY_TAIL = "Ключ к знакам — в следующем разделе."
_IPA = f"{_IPA_PREFIX} {_IPA_BOTH} {_IPA_KEY_TAIL}"
_SPEAKERS = "В примечании «Говорит …» — кто произносит реплику, если она дана без перевода."
_SPEAKERS_NO_TRANSLATION = (
    "В примечании «Говорит …» — кто произносит реплику, если это не названо в тексте."
)
_POEM = "Стихи и песни в книге переведены цельными строками с сохранением смысла и живого ритма оригинала."
_LABEL_ORDER: tuple[tuple[str, str], ...] = (
    ("wordplay", "Игра слов."),
    ("false_friend", "Ложный друг."),
    ("speech_style", "Речь персонажа."),
    ("parody", "Пародия."),
)
_SECTION_ORDER: tuple[tuple[str, str], ...] = (
    ("previously", "«Previously in…» — короткое напоминание на языке оригинала перед главой"),
    ("who_is_who", "«Кто есть кто» — новые персонажи"),
    ("review", "«Повторим» — знакомые слова, которые снова встретятся"),
    (
        "speech_guide",
        "«Особенности разговорной речи» — памятка по нестандартным сокращениям в диалогах",
    ),
    ("before_you_read", "«Before You Read» — трудные места главы"),
)


@dataclass(frozen=True, slots=True)
class LayoutFeatures:
    """Layers, note labels, and front-matter sections present in one book.

    `labels` holds Russian note labels (`Игра слов.`) or difficulty kind ids
    (`wordplay`). `vocabulary` has no legend label. `sections` holds
    `previously`, `who_is_who`, `review`, `speech_guide`, and `before_you_read`.
    """

    has_translation: bool
    has_notes: bool
    labels: frozenset[str]
    has_ipa: bool
    has_poems: bool
    has_speakers: bool
    sections: frozenset[str]
    fades_translation: bool = True
    ipa_variants: frozenset[str] = frozenset()
    has_standalone_ipa: bool = False
    english_help: bool = False

    @property
    def show_ipa_variant(self) -> bool:
        """Show `(UK)`/`(US)` tag unless the whole book uses only UK or only US."""
        variants = {
            item.strip().lower()
            for item in self.ipa_variants
            if item and item.strip()
        }
        return variants not in ({"uk"}, {"us"})


def legend_lines(features: LayoutFeatures) -> tuple[str, ...]:
    """Legend sentences for the layers `features` actually contains.

    Every flag false and both sets empty returns an empty tuple. Otherwise
    the original-paragraph line is first. Each other line is omitted when
    its flag is off or its set has none of the known labels or sections.
    Labels and sections keep a fixed order, not the set's order.
    """
    labels = _labels(features.labels)
    sections = _sections(features.sections)
    if not (
        features.has_translation
        or features.has_notes
        or features.has_ipa
        or features.has_poems
        or features.has_speakers
        or features.labels
        or features.sections
    ):
        return ()
    lines = [_ORIGINAL]
    if features.has_translation:
        lines.append(
            _TRANSLATION_FADING if features.fades_translation else _TRANSLATION_STEADY
        )
    if features.has_notes:
        lines.append(
            _NOTES_ENGLISH_HELP
            if features.english_help and not features.has_translation
            else _NOTES
        )
    if labels:
        listed = ", ".join(label.rstrip(".") for label in labels) + "."
        lines.append(
            "Пометка в начале примечания называет его вид: "
            f"{listed} Примечание без такой пометки объясняет слово, выражение или устройство фразы."
        )
    if features.has_ipa:
        lines.append(_ipa_line(features))
    if features.has_speakers:
        lines.append(
            _SPEAKERS_NO_TRANSLATION if not features.has_translation else _SPEAKERS
        )
    if features.has_poems:
        lines.append(_POEM)
    if sections:
        lines.append("Перед главой: " + "; ".join(sections) + ".")
    return tuple(lines)


def _ipa_line(features: LayoutFeatures) -> str:
    """Honest IPA legend line reflecting active pronunciation variants and standalone IPA notes."""
    variants = {item.strip().lower() for item in features.ipa_variants if item and item.strip()}
    parts = [_IPA_PREFIX]
    if variants == {"uk"}:
        parts.append(_IPA_UK_ONLY)
    elif variants == {"us"}:
        parts.append(_IPA_US_ONLY)
    else:
        parts.append(_IPA_BOTH)
    if features.has_standalone_ipa:
        parts.append(
            _IPA_STANDALONE_ENGLISH_HELP
            if features.english_help
            else _IPA_STANDALONE
        )
    parts.append(_IPA_KEY_TAIL)
    return " ".join(parts)


def _labels(selected: frozenset[str]) -> tuple[str, ...]:
    """Known labels in legend order. A kind id and its text count once."""
    return tuple(text for kind, text in _LABEL_ORDER if kind in selected or text in selected)


def _sections(selected: frozenset[str]) -> tuple[str, ...]:
    """Known section phrases in reading order."""
    return tuple(phrase for key, phrase in _SECTION_ORDER if key in selected)
