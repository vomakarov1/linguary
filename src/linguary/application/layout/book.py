"""One book projection and the inputs shared by export and the web.

The projection calls the chapter and block helpers. It does not call a model
and it does not write. A missing active run is an empty result map, not an
error. Export readiness is not required.
"""

from __future__ import annotations

import logging
import re
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from linguary.application.a2_core_vocab import (
    is_core_a2_word,
    is_pure_filler_interjection,
    is_trivial_a1_hint,
)
from linguary.application.context_builder import textual_blocks
from linguary.application.errors import ApplicationError
from linguary.application.explained_expressions import expression_words
from linguary.application.layout.ipa_reference import IpaSymbol, ipa_key
from linguary.application.layout.legend import LayoutFeatures, legend_lines
from linguary.application.layout.notes import (
    _FALSE_FRIEND_WARNING_RE,
    _NOT_A_VERB_AFTER_TO,
    LayoutNote,
    _body,
    _evidences,
    _hint_anchor_spans,
    _hint_evidence_keys,
    _hint_matches_pronunciation,
    _hint_only_dropped,
    _ids_for,
    _last_anchor_end,
    _mismatching_ipa_form,
    _note_evidence_key,
    _note_only_dropped,
    _note_span_in_block,
    _preferred_hint_spans,
    _TAUTOLOGY_FILLER_EXACT,
    _strip_leading_headword,
    _trim_terminal_punctuation,
    adverb_dedup_key,
    fold_uk_us_vocab_key as _fold_uk_us_vocab_key,
    collect_block_notes_and_standalone_candidates,
    extract_translation_gloss_text,
    finalize_block_notes_with_standalone,
    find_hint_marker_end,
    hint_grounded_in_text,
    is_pure_translation_gloss_hint,
    note_matches_translation_gloss,
    ru_inflection_stem,
    ru_words_same_lexeme,
    vocabulary_dedup_key,
)
from linguary.application.layout.parts import LayoutPart, compose_parts
from linguary.application.layout.review import ReviewEntry
from linguary.application.layout.speech_guide import (
    DEFAULT_SPEECH_GUIDE_TITLE,
    SpeechGuide,
    build_chapter_speech_guide,
    difficulty_speech_markers,
    linked_result_texts_by_difficulty,
)
from linguary.application.layout.units import LayoutUnit, _whole_block_translation, block_units
from linguary.application.layout.who_is_who import WhoEntry, _content_chapter_numbers
from linguary.application.pronunciation_projection import (
    PronunciationOccurrence,
    project_pronunciations,
)
from linguary.application.verse import detect_verse_stanza_runs
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    DocumentBlock,
    DocumentSection,
    GlossaryHint,
    GlossarySnapshot,
    LanguageNote,
    TermConcept,
    glossary_key,
)
from linguary.domain.content_plan import (
    ContentPlan,
    ContextFact,
    Difficulty,
    HelpEvidence,
    SourceAnchor,
)
from linguary.domain.dialogue_quotes import (
    dialogue_quote_spans,
    has_dialogue_quotes,
    mask_dialogue_quotes,
    strip_dialogue_quotes,
)
from linguary.domain.pronunciation import (
    GLOSSARY_PRONUNCIATION_ENTRY_PREFIX,
    canonicalize_pronunciation_apostrophes,
)
from linguary.domain.pronunciation_normalize import (
    _GLOSSARY_PROPER_NAME_STOPWORDS,
    _OPAQUE_A1_IPA_EXCEPTIONS,
    are_pronunciation_cognates,
    has_opaque_spelling_or_rare_ipa,
    phonetic_difficulty_score,
    pronunciation_lemma_key,
    strip_regular_inflection_ipa,
    syllable_nuclei_count,
)

_logger = logging.getLogger(__name__)

MAX_STANDALONE_IPA_PER_CHAPTER = 15
_LONG_CHAPTER_WORD_THRESHOLD = 3_500
_MAX_LONG_CHAPTER_STANDALONE_IPA = 24
_STANDALONE_IPA_BUCKETS = 5
_MIN_STANDALONE_IPA_SCORE = 2
_CORE_A2_IPA_PENALTY = 3
_GLOSSARY_PROPER_NAME_TYPES: frozenset[ConceptType] = frozenset(
    {ConceptType.PERSON, ConceptType.PLACE, ConceptType.ORGANIZATION}
)
_BASIC_A1_IPA_STOPLIST: frozenset[str] = frozenset(
    {
        "above",
        "across",
        "along",
        "amigo",
        "amigos",
        "another",
        "anybody",
        "anyone",
        "anything",
        "anywhere",
        "around",
        "as",
        "avocado",
        "behind",
        "below",
        "beside",
        "between",
        "both",
        "cannot",
        "casino",
        "during",
        "each",
        "either",
        "espresso",
        "event",
        "events",
        "everybody",
        "everyone",
        "everything",
        "everywhere",
        "fiesta",
        "fight",
        "galosh",
        "galoshes",
        "gorilla",
        "half",
        "herself",
        "himself",
        "inside",
        "itself",
        "kimono",
        "koala",
        "motel",
        "myself",
        "neither",
        "nobody",
        "nowhere",
        "once",
        "origami",
        "other",
        "others",
        "ourselves",
        "outside",
        "safari",
        "several",
        "shook",
        "should",
        "siesta",
        "sight",
        "since",
        "somebody",
        "someone",
        "sombrero",
        "something",
        "somewhere",
        "themselves",
        "trolley",
        "tsunami",
        "umbrella",
        "until",
        "which",
        "while",
        "without",
        "yourself",
        "yourselves",
    }
)
_A1_PRIMARY_TRANSLATION_ROOTS: Mapping[str, frozenset[str]] = {
    "look": frozenset({"смотр", "посмотр", "гляд", "погляд", "взгляд"}),
    "turn": frozenset({"повор", "поверн", "верт"}),
    "work": frozenset({"работ"}),
    "mean": frozenset({"знач", "означ"}),
    "mind": frozenset({"разум"}),
    "matter": frozenset({"матер"}),
    "miss": frozenset({"скуч", "промах"}),
    "run": frozenset({"беж", "бег", "пробеж", "побеж"}),
    "leave": frozenset({"уход", "уйд", "уйт", "ушел", "ушл", "покид", "покин"}),
    "stand": frozenset({"стоя", "постоя", "стоят"}),
    "hold": frozenset({"держ", "удерж", "подерж"}),
    "drop": frozenset({"урон", "роня", "капл", "капел"}),
    "catch": frozenset({"лов", "пойм", "поим"}),
    "strike": frozenset({"удар"}),
    "call": frozenset({"зва", "зов", "звон", "позва", "позвон", "назв"}),
    "present": frozenset({"подар", "презент"}),
    "boot": frozenset({"ботин", "сапог", "сапож"}),
    "stone": frozenset({"камен", "камн"}),
    "bridge": frozenset({"мост"}),
    "lock": frozenset({"замок", "замк", "запер", "запир"}),
    "count": frozenset({"счит", "посчит", "счет", "подсч"}),
    "wood": frozenset({"дерев", "древес", "дров", "лесн"}),
    "plane": frozenset({"самолет"}),
    "gift": frozenset({"подар"}),
    "nurse": frozenset({"медсестр", "нян", "сиделк"}),
    "skirt": frozenset({"юбк", "юбоч"}),
    "throw": frozenset({"брос", "брош", "кида", "кину", "швыр"}),
    "pull": frozenset({"тян", "потян", "тащ", "дерг", "дерн"}),
    "bottle": frozenset({"бутыл"}),
    "bowl": frozenset({"миск", "мисоч", "чаш", "пиал"}),
    "pocket": frozenset({"карман"}),
    "clock": frozenset({"часик"}),
    "correct": frozenset({"правильн", "верн", "точн"}),
    "hurt": frozenset({"бол", "ран", "ушиб"}),
    "kick": frozenset({"пин", "пну", "пинок", "пинк", "ног"}),
    "ship": frozenset({"корабл", "судн", "судов"}),
    "class": frozenset({"класс", "урок", "занят"}),
}
_A1_PRIMARY_EXACT_WORDS: Mapping[str, frozenset[str]] = {
    "mind": frozenset({"ум", "ума", "уму", "умом", "уме"}),
    "matter": frozenset({"дело", "дела", "делу", "делом", "деле"}),
    "wood": frozenset({"лес", "леса", "лесу", "лесом", "лесе", "лесов", "лесам", "лесами", "лесах"}),
    "clock": frozenset({"часы", "часов", "часам", "часами", "часах"}),
}
_RU_WORD_RE = re.compile(r"[а-я]+")
_VOCATIVE_TITLE_PREFIX = (
    r"(?:(?:Mr|Mrs|Ms|Miss|Dr|Prof|Professor|Uncle|Aunt|Sir|Madam|Lord)\.?\s+)?"
)
_VOCATIVE_NAME_GROUP = rf"({_VOCATIVE_TITLE_PREFIX}[A-Z][a-z]+(?:[-’'][A-Za-z]+)?)"
_TRAILING_VOCATIVE_RE = re.compile(rf",\s+{_VOCATIVE_NAME_GROUP}\s*[.!?…,;—–-]*$")
_INLINE_TRAILING_VOCATIVE_RE = re.compile(rf",\s+{_VOCATIVE_NAME_GROUP}\s*[.!?…]")
_LEADING_VOCATIVE_RE = re.compile(rf"^{_VOCATIVE_NAME_GROUP}\s*[,!]")
_ROLL_CALL_MAX_WORDS = 12
_SPEAKER_RESET_NARRATIVE_SENTENCES = 2

_SHOWN_CERTAINTY = frozenset({"explicit", "inferred"})
_UNIT_SPEAKER_CERTAINTY = frozenset({"inferred"})
_WORD_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_FADING_PROGRESSION_WORDS_THRESHOLD = 25_000
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_OPEN_QUOTES = {"“": "”", "‘": "’", "«": "»", '"': '"'}
_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "st", "prof"})
_REMARK_VERBS = frozenset({
    "say", "says", "said", "saying",
    "ask", "asks", "asked", "asking",
    "reply", "replies", "replied", "replying",
    "answer", "answers", "answered", "answering",
    "tell", "tells", "told", "telling",
    "add", "adds", "added", "adding",
    "continue", "continues", "continued", "continuing",
    "repeat", "repeats", "repeated", "repeating",
    "explain", "explains", "explained", "explaining",
    "insist", "insists", "insisted", "insisting",
    "suggest", "suggests", "suggested", "suggesting",
    "agree", "agrees", "agreed", "agreeing",
    "order", "orders", "ordered", "ordering",
    "command", "commands", "commanded", "commanding",
    "beg", "begs", "begged", "begging",
    "urge", "urges", "urged", "urging",
    "remind", "reminds", "reminded", "reminding",
    "demand", "demands", "demanded", "demanding",
    "murmur", "murmurs", "murmured", "murmuring",
    "whisper", "whispers", "whispered", "whispering",
    "snap", "snaps", "snapped", "snapping",
    "mutter", "mutters", "muttered", "muttering",
    "shout", "shouts", "shouted", "shouting",
    "cry", "cries", "cried", "crying",
    "stammer", "stammers", "stammered", "stammering",
    "gasp", "gasps", "gasped", "gasping",
    "bellow", "bellows", "bellowed", "bellowing",
    "hiss", "hisses", "hissed", "hissing",
    "growl", "growls", "growled", "growling",
    "exclaim", "exclaims", "exclaimed", "exclaiming",
    "sob", "sobs", "sobbed", "sobbing",
    "plead", "pleads", "pleaded", "pleading",
    "retort", "retorts", "retorted", "retorting",
    "bark", "barks", "barked", "barking",
    "croak", "croaks", "croaked", "croaking",
    "splutter", "splutters", "spluttered", "spluttering",
    "drawl", "drawls", "drawled", "drawling",
    "sneer", "sneers", "sneered", "sneering",
    "sigh", "sighs", "sighed", "sighing",
    "groan", "groans", "groaned", "groaning",
    "yell", "yells", "yelled", "yelling",
    "shriek", "shrieks", "shrieked", "shrieking",
    "whimper", "whimpers", "whimpered", "whimpering",
    "thunder", "thunders", "thundered", "thundering",
    "roar", "roars", "roared", "roaring",
    "inquire", "inquires", "inquired", "inquiring",
    "enquire", "enquires", "enquired", "enquiring",
    "protest", "protests", "protested", "protesting",
    "confess", "confesses", "confessed", "confessing",
    "admit", "admits", "admitted", "admitting",
    "announce", "announces", "announced", "announcing",
    "declare", "declares", "declared", "declaring",
    "remark", "remarks", "remarked", "remarking",
    "interrupt", "interrupts", "interrupted", "interrupting",
    "warn", "warns", "warned", "warning",
    "mumble", "mumbles", "mumbled", "mumbling",
    "snarl", "snarls", "snarled", "snarling",
    "wail", "wailed", "wailing", "wails",
    "scream", "screams", "screamed", "screaming",
    "squeak", "squeaks", "squeaked", "squeaking",
    "rasp", "rasps", "rasped", "rasping",
    "blurt", "blurts", "blurted", "blurting",
    "scoff", "scoffs", "scoffed", "scoffing",
    "falter", "falters", "faltered", "faltering",
    "grunt", "grunts", "grunted", "grunting",
    "snort", "snorts", "snorted", "snorting",
    "whine", "whines", "whined", "whining",
    "boom", "booms", "boomed", "booming",
    "spit", "spits", "spat", "spitting",
    "moan", "moans", "moaned", "moaning",
})
_REMARK_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.IGNORECASE)
_WORD_FINAL_APOSTROPHE = re.compile(
    r"’(?=(?:\s+\w|[,;:])(?:[^‘’]|’(?=\w))*’(?!\w))"
)
_PREPOSITION_BEFORE_NAME_RE = re.compile(
    r"\b(?:at|to|for|with|from|about|after|of|behind|beside|toward|towards)\s+(?:(?:the|a|an)\s+)?$",
    re.IGNORECASE,
)
_POSSESSIVE_AFTER_NAME_RE = re.compile(r"['’]s\b|['’](?!\w)")
_PRECEDING_WORD_RE = re.compile(r"(?<!\w)([^\W\d_]+)\.?\s+$")
_SENTENCE_START_NON_NAMES = frozenset(
    {
        "the", "a", "an", "and", "but", "or", "so", "then", "now", "when",
        "while", "where", "as", "if", "for", "yet", "still", "suddenly",
        "meanwhile", "finally", "slowly", "quickly", "quietly", "loudly",
        "however", "soon", "later", "next", "after", "before", "until",
        "though", "although", "because", "since", "once", "here", "there",
        "even", "only", "just", "well", "oh", "yes", "no", "not", "all",
        "both", "each", "neither", "either", "poor", "old", "young", "little",
        "big", "dear", "good",
    }
)
_TITLE_TRANSLATIONS = {
    "mr": "мистер",
    "mrs": "миссис",
    "miss": "мисс",
    "ms": "мис",
    "uncle": "дядя",
    "aunt": "тётя",
    "auntie": "тётя",
    "professor": "профессор",
    "prof": "профессор",
    "dr": "доктор",
    "sir": "сэр",
    "madam": "мадам",
    "madame": "мадам",
    "lord": "лорд",
    "lady": "леди",
    "captain": "капитан",
    "colonel": "полковник",
    "general": "генерал",
    "king": "король",
    "queen": "королева",
    "prince": "принц",
    "princess": "принцесса",
    "saint": "святой",
    "st": "святой",
}
_RUSSIAN_TITLES = {
    **{glossary_key(translation): translation for translation in _TITLE_TRANSLATIONS.values()},
    "тетя": "тётя",
    "святая": "святая",
    "проф": "профессор",
    "д-р": "доктор",
    "г-н": "господин",
    "г-жа": "госпожа",
}
_SHORT_NAME_SKIP_PREFIXES = frozenset(
    {
        "mr",
        "mrs",
        "miss",
        "ms",
        "dr",
        "professor",
        "uncle",
        "aunt",
        "auntie",
        "sir",
        "lady",
        "lord",
        "king",
        "queen",
    }
)
_SHORT_NAME_STOPWORDS = _SHORT_NAME_SKIP_PREFIXES | frozenset(
    {
        "the",
        "a",
        "an",
        "she",
        "he",
        "her",
        "his",
        "they",
        "this",
        "that",
        "from",
        "also",
        "only",
        "note",
        "name",
        "short",
        "see",
    }
)
_SELF_ID_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "boy",
        "girl",
        "man",
        "woman",
        "kid",
        "mr",
        "mrs",
        "miss",
        "ms",
        "dr",
        "professor",
        "uncle",
        "aunt",
        "auntie",
    }
)
_LATIN_SHORT_NAME_RE = re.compile(r"\b([A-Z][a-z]+(?:[-'][A-Za-z]+)?)\b")
_LATIN_SINGLE_NAME_FULL_RE = re.compile(r"^[A-Z][a-z]+(?:[-'][A-Za-z]+)?$")
_NOTE_EN_PAREN_RU_RE = re.compile(
    r"\b([A-Z][a-z]+(?:[-'][A-Za-z]+)?)\s*\(\s*(?:сокр(?:ащ(?:[её]нно)?)?\.?\s+)?[«\"']?([А-ЯЁ][а-яё-]+(?:\s+[А-ЯЁ][а-яё-]+)?)[»\"']?\s*\)"
)
_NOTE_RU_PAREN_EN_RE = re.compile(
    r"(?<![А-Яа-яЁё])([А-ЯЁ][а-яё-]+(?:\s+[А-ЯЁ][а-яё-]+)?)\s*\(\s*[«\"']?([A-Z][a-z]+(?:[-'][A-Za-z]+)?)[»\"']?\s*\)"
)
_NOTE_EN_DASH_RU_RE = re.compile(
    r"[«\"']?\b([A-Z][a-z]+(?:[-'][A-Za-z]+)?)\b[»\"']?\s*[—–-]\s*(?:сокр(?:ащ(?:[её]нно)?)?\.?\s+)?[«\"']?([А-ЯЁ][а-яё-]+(?:\s+[А-ЯЁ][а-яё-]+)?)[»\"']?"
)
_NOTE_EN_ARROW_RU_RE = re.compile(
    r"[«\"']?\b([A-Z][a-z]+(?:[-'][A-Za-z]+)?(?:\.?\s+[A-Z][a-z]+(?:[-'][A-Za-z]+)?)?)\b[»\"']?\s*(?:→|->)\s*"
    r"[«\"']?([А-ЯЁа-яё][а-яё-]+(?:\s+[А-ЯЁ][а-яё-]+)?)[»\"']?"
)
_KINSHIP_TITLES = frozenset({"uncle", "aunt", "auntie"})
_HOUSEHOLD_TITLES = frozenset({"mr", "mrs", "miss", "ms", "мистер", "миссис", "мисс"})
_NOTE_SURNAME_MARKER_RE = re.compile(r"\bфамили\w*[\s:«\"'—–-]{0,6}$", re.IGNORECASE)
_SPEECH_STYLE_FIRST_SCENE_KEEP = 1
_SPEECH_STYLE_BOOK_CAP = 2
_SPEECH_STYLE_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
_SPEECH_STYLE_TOKEN = re.compile(r"[a-z]+(?:'[a-z]*)*|'[a-z]+", re.IGNORECASE)
_CONTRACTION_SUFFIXES = frozenset({"ll", "re", "ve", "d", "m", "s"})
_SPEECH_STYLE_STOPWORDS = frozenset(
    {
        "a", "an", "the", "i", "you", "he", "she", "it", "we", "they",
        "me", "him", "her", "us", "them", "my", "your", "his", "its", "our", "their",
        "to", "of", "in", "on", "at", "by", "for", "with", "from", "up", "out",
        "is", "am", "are", "was", "were", "be", "been",
        "do", "does", "did", "have", "has", "had",
        "will", "would", "can", "could", "not", "no",
        "and", "or", "but", "if", "that", "this", "so", "as", "all",
    }
)
_HINT_LOCAL_WINDOW_BLOCKS = 20
_PURE_GLOSS_REPEAT_CHAPTER_WINDOW = 2
_HINT_REINTRODUCE_CHAPTER_GAP = 3
_HINT_MAX_REINTRODUCTIONS = 1
_LATE_CHAPTER_CORE_A2_START = 6
_GRAMMAR_MIN_CHAPTER_GAP = 2
_GRAMMAR_PATTERN_RULES: tuple[tuple[str, re.Pattern[str], int, int], ...] = (
    (
        "used_to",
        re.compile(r"\bused\s+to\b|\bdid(?:n't|\s+not)\s+use\s+to\b", re.IGNORECASE),
        2,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "had_better",
        re.compile(r"\b(?:had|'d)\s+better\b", re.IGNORECASE),
        1,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "cant_help_ing",
        re.compile(
            r"\b(?:can't|cannot|can\s+not|couldn't|could\s+not)\s+help\b"
            r"(?:\s*\+\s*(?:v-?ing|-?ing|герунд)|\s+[a-z]{2,}ing\b)",
            re.IGNORECASE,
        ),
        2,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "would_rather",
        re.compile(r"\b(?:would|'d)\s+rather\b", re.IGNORECASE),
        1,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "modal_perfect",
        re.compile(
            r"\b(?:must|would|could|should|might|may)(?:\s+not|n't)?(?:\s+have|'ve)\b",
            re.IGNORECASE,
        ),
        3,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "wish_past",
        re.compile(
            r"\bwish(?:es|ed)?\s*\+\s*(?:past|прошедш|were|had)"
            r"|\bwish(?:es|ed)?\s+(?:i|he|she|we|they|you|it)\s+"
            r"(?:were|was|had|could|would|didn't|hadn't|weren't|knew|lived|spoke|went|came|did)\b"
            r"|\bwish\b.{0,45}(?:прошедш\w*\s+врем|past\s+simple|past\s+perfect|сослагательн|нереальн\w*\s+желан|were\s+вместо\s+was)",
            re.IGNORECASE,
        ),
        3,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "double_negative",
        re.compile(
            r"\bdouble\s+negat(?:ive|ion)\b"
            r"|двойн\w*\s+отрицан|два\s+отрицани"
            r"|\b(?:don't|doesn't|didn't|ain't|won't|can't|couldn't|wouldn't|shouldn't|wasn't|weren't|haven't|hasn't|hadn't|never)\b"
            r"[^.!?]{0,25}\b(?:nothing|nobody|no\s+one|nowhere|neither|none|no\s+[a-z]+)\b",
            re.IGNORECASE,
        ),
        3,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "preposition_stranding",
        re.compile(
            r"\bpreposition\s+stranding\b|\bstranded\s+preposition\b"
            r"|предлог\w*(?:\s+[«\"'(]?[a-z]{1,12}[»\"')]*?)?\s+"
            r"(?:(?:часто|обычно)\s+)?"
            r"(?:(?:стоит|уходит|вынесен\w*|оста[ёе]тся|переносится|ставится|оказывается)\s+)?"
            r"в\s+кон(?:ец|це)"
            r"|в\s+кон(?:ец|це)\s+(?:вопроса|предложения|фразы|придаточного)[^.!?]{0,30}предлог",
            re.IGNORECASE,
        ),
        3,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "passive_infinitive",
        re.compile(
            r"\bpassive\s+infinitive\b|(?:пассивн\w*|страдательн\w*)\s+инфинитив"
            r"|\bto\s+be\s*\+\s*(?:v3|3-?я|треть|причаст|past\s+participle)"
            r"|\bto\s+be\s+(?:seen|done|told|found|made|taken|given|kept|left|sent|heard|known|called|held|put|set|shown|written|read|built|bought|caught|chosen|drawn|driven|eaten|fed|felt|forgotten|forgiven|frozen|grown|hidden|hit|hurt|led|lent|lost|meant|met|paid|ridden|rung|said|shaken|shut|sold|spent|spoken|stolen|struck|swept|taught|thought|thrown|understood|woken|worn|won|[a-z]{3,}ed)\b",
            re.IGNORECASE,
        ),
        3,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "past_perfect",
        re.compile(
            r"\bpast\s+perfect\b|предпрошедш"
            r"|\bhad\s*\+\s*(?:v3|3-?я|треть\w*\s+форм|причаст|глагол|past\s+participle)"
            r"|(?:ранее|раньше|до)\s+(?:другого\s+)?(?:события|действия|момента)\s+в\s+прошлом",
            re.IGNORECASE,
        ),
        3,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "tag_question",
        re.compile(
            r"\b(?:tag\s+questions?|question\s+tags?)\b"
            r"|разделительн\w*\s+вопрос"
            r"|вопрос\w*(?:\s+с\s+[«\"']?хвостик\w*[»\"']?|-хвостик\w*)"
            r"|[«\"']?хвостик\w*[»\"']?\s+вопрос"
            r"|,\s*(?:won't|can't|shan't|(?:is|are|was|were|do|does|did|have|has|had|will|would|can|could|should|shall|must|may|might)(?:n't|\s+not)?)\s+(?:i|you|he|she|it|we|they|there|yeh)\s*\?",
            re.IGNORECASE,
        ),
        2,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "causative_let",
        re.compile(
            r"\blet\s+(?:(?:me|you|him|her|it|us|them|someone|somebody)|(?:the|a|an|my|our|their)\s+[a-z]+)\s+"
            r"(?:(?:go|do|see|come|leave|stay|speak|talk|try|know|have|take|be|make|play|read|run|pass)\b"
            r"|(?!(?:past|alone|out|down|up|in|off|through|to)\b)[a-z]+\b[^.!?]{0,80}(?:без\s+(?:частицы\s+)?[«„“\"‘']?to\b|bare\s+infinitive))"
            r"|\blet\s*\+\s*(?:объект|дополнение|object|sb)\b",
            re.IGNORECASE,
        ),
        1,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
    (
        "causative_make",
        re.compile(
            r"\bcausative\s+make\b"
            r"|каузатив\w*[^.!?]{0,45}\b(?:make|made)\b"
            r"|\b(?:make|makes|made|making)\b[^.!?]{0,45}каузатив"
            r"|\b(?:make|makes|made|making)\s+(?:someone|somebody|sb|smb)\s+do\b"
            r"|\b(?:make|makes|made|making)\s*\+\s*(?:someone|somebody|sb|smb|obj(?:ect)?|сущ|мест|дополн|кого)"
            r"|\b(?:make|makes|made|making)\b[^.!?]{0,65}(?:без\s+(?:частицы\s+)?[«\"'‘]?to[»\"'’]?|bare\s+infinitive|гол\w*\s+инфинитив)"
            r"|(?:без\s+(?:частицы\s+)?[«\"'‘]?to[»\"'’]?|bare\s+infinitive|гол\w*\s+инфинитив)[^.!?]{0,65}\b(?:make|makes|made|making)\b"
            r"|\b(?:make|makes|made|making)\s+(?:me|you|him|her|it|us|them)\s+(?!(?:a|an|the|of|to|for|in|on|at|up|out)\b)[a-z]{2,}\b[^.!?]{0,65}(?:застав\w*|вынужд\w*)",
            re.IGNORECASE,
        ),
        1,
        _GRAMMAR_MIN_CHAPTER_GAP,
    ),
)

_DIALECT_MODAL_A_RE = re.compile(
    r"\b(?:shouldn'ta|wouldn'ta|couldn'ta|mighta|musta|oughta|shoulda|woulda|coulda)\b",
    re.IGNORECASE,
)
_QUOTED_DECODING_PAIR_RE = re.compile(
    r"[«\"'‘“](['’]?[a-z][a-z'’-]{0,24})[»\"'’”]\s*(?:→|->|=>|=)\s*[«\"'‘“]([a-z][a-z\s'’-]{1,30})[»\"'’”]",
    re.IGNORECASE,
)
_UNQUOTED_DECODING_PAIR_RE = re.compile(
    r"\b([a-z]+'[a-z]{1,4})\s*(?:→|->|=>)\s*([a-z]+(?:\s+[a-z']+){1,3})\b",
    re.IGNORECASE,
)
_STANDARD_ENGLISH_CONTRACTION_RE = re.compile(
    r"^(?:"
    r"(?:must|would|could|should|might|may)(?:n't)?'ve"
    r"|(?:is|are|was|were|do|does|did|have|has|had|wo|would|ca|could|should|sha|must|might|need|dare|ought)n't"
    r"|(?:i|you|he|she|it|we|they|who|what|where|when|why|how|that|there|here)'(?:m|re|s|ve|d|ll)"
    r"|let's"
    r"|must|would|could|should|might|may|shall|will|can|have|has|had|not"
    r")$",
    re.IGNORECASE,
)
_TAG_QUESTION_EXPLICIT_RE = re.compile(
    r"\b(?:tag\s+questions?|question\s+tags?)\b"
    r"|разделительн\w*\s+вопрос"
    r"|вопрос\w*(?:\s+с\s+[«\"']?хвостик\w*[»\"']?|-хвостик\w*)"
    r"|[«\"']?хвостик\w*[»\"']?\s+вопрос",
    re.IGNORECASE,
)
_DIALECT_TAG_YEH_RE = re.compile(
    r",\s*(?:won't|can't|shan't|(?:is|are|was|were|do|does|did|have|has|had|will|would|can|could|should|shall|must|may|might)(?:n't|\s+not)?)\s+yeh\s*\?",
    re.IGNORECASE,
)
_DIALECT_YEH_PROSE_CUE_RE = re.compile(
    r"диалект|простореч|вместо\s+[«\"'‘]?you\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class _HintSeen:
    count: int
    last_shown_block: int
    last_shown_chapter: int
    last_counted_block: int
    last_counted_chapter: int = 0
    reintroductions: int = 0
    seen_translations: dict[str, int] = field(default_factory=dict)
    seen_pos_formats: dict[str, int] = field(default_factory=dict)
    seen_single_word_ru_pos: set[str] = field(default_factory=set)
    seen_expr_notes: dict[tuple[int, str], set[str]] = field(default_factory=dict)
    short_window_shows: int = 1
    has_false_friend: bool = False


@dataclass(frozen=True, slots=True)
class _StandaloneCandidate:
    block_index: int
    block_id: str
    occ: PronunciationOccurrence
    lemma: str
    score: int
    is_read_as_is: bool = False
    seen_in_prior_chapters: bool = False
    is_proper_noun: bool = False
    is_glossary_proper_name: bool = False
    book_occurrences: int = 0
    frequent_glossary_entity: bool = False
    is_core_a2_simple: bool = False


@dataclass(frozen=True, slots=True)
class _StagedBlock:
    block: DocumentBlock
    result: BlockProcessingResult | None
    treatments: tuple[BlockTreatment | None, ...]
    base_notes: tuple[LayoutNote, ...]
    speakers: Mapping[tuple[int, int], str | tuple[str, ...]]


@dataclass(slots=True)
class _GrammarSeen:
    count: int
    last_chapter: int
    seen_excerpt_stems: set[str] = field(default_factory=set)
    last_block_seq: int | None = None
    note_sense_stems: set[str] = field(default_factory=set)
    note_verb_words: set[str] = field(default_factory=set)
    is_false_friend: bool = False


@dataclass(frozen=True, slots=True)
class LayoutInputs:
    """Stored data one projection reads. Nothing here is computed from a model."""

    document: CanonicalDocument
    results: Mapping[str, BlockProcessingResult]
    analyses: Sequence[ChapterAnalysis]
    concepts: Sequence[TermConcept]
    reader_level: str | None
    english_help: bool = False
    glossary_snapshot: GlossarySnapshot | None = None


@dataclass(frozen=True, slots=True)
class ChapterLayout:
    """One section: reading units, and extras only when the section is content.

    `number` is none for front matter and for a notes-only section. Those
    sections still carry a unit for every block.
    """

    section_id: str
    number: int | None
    units: Mapping[str, tuple[LayoutUnit, ...]]
    who_is_who: tuple[WhoEntry, ...]
    review: tuple[ReviewEntry, ...]
    speech_guides: tuple[SpeechGuide, ...] = ()


@dataclass(frozen=True, slots=True)
class BookLayout:
    """The finished book: chapters in reading order, then the book-level pages."""

    chapters: Mapping[str, ChapterLayout]
    legend: tuple[str, ...]
    ipa_key: tuple[IpaSymbol, ...]
    who_is_who: tuple[WhoEntry, ...]
    features: LayoutFeatures


def build_layout_inputs(unit_of_work, book_id: str) -> LayoutInputs:
    """Load the document, active-run results, analyses, glossary, and conditions.

    `read_transaction` is used when the unit of work has it, otherwise
    `transaction`. No active run leaves `results` empty. No conditions leaves
    `reader_level` unset and `english_help` false. A missing book or document
    is an error. The run does not have to be finished, and chapters do not
    have to have a content plan.
    """
    with getattr(unit_of_work, "read_transaction", unit_of_work.transaction)() as transaction:
        if transaction.books.get(book_id) is None:
            raise ApplicationError(f"книги {book_id} нет в хранилище")
        document = transaction.documents.get(book_id)
        if document is None:
            raise ApplicationError(f"книга {book_id} не импортирована")
        run = transaction.runs.active_for_book(book_id)
        if run is None:
            results: dict[str, BlockProcessingResult] = {}
        else:
            results = {
                item.block_id: item for item in transaction.results.list_for_run(run.id)
            }
        analyses = tuple(transaction.analyses.list_for_book(book_id))
        concepts = tuple(transaction.glossary.list_for_book(book_id))
        reader_level, english_help = _reader_settings(transaction.work.latest_conditions(book_id))
        glossary_snapshot = getattr(run, "glossary_snapshot", None) if run is not None else None
    return LayoutInputs(
        document,
        results,
        analyses,
        concepts,
        reader_level,
        english_help,
        glossary_snapshot=glossary_snapshot,
    )


def standalone_ipa_limit_for_section(word_count: int) -> int:
    """Scale standalone IPA budget by chapter word count.

    Chapters up to 3,500 words stay in `[2, MAX_STANDALONE_IPA_PER_CHAPTER]`;
    longer chapters scale linearly up to 24.
    """
    if word_count <= 0:
        return 0
    if word_count <= _LONG_CHAPTER_WORD_THRESHOLD:
        return min(MAX_STANDALONE_IPA_PER_CHAPTER, max(2, word_count // 180))
    return min(
        _MAX_LONG_CHAPTER_STANDALONE_IPA,
        MAX_STANDALONE_IPA_PER_CHAPTER + (word_count - _LONG_CHAPTER_WORD_THRESHOLD) // 350,
    )


_TRANSPARENT_STANDALONE_SUFFIXES: tuple[str, ...] = (
    "ness", "less", "ful", "ment", "ish", "able", "ible",
)
_TRANSPARENT_STANDALONE_PREFIXES: tuple[str, ...] = (
    "un", "re", "de", "dis", "im", "in", "ex", "ad", "over", "under", "mis", "pre", "sub",
)


def _is_transparent_standalone_derivative(
    form: str,
    display_ipa: str,
    *,
    is_a2: bool,
) -> bool:
    """Return True when a standalone candidate is a transparent regular derivative of A1/A2."""
    folded = form.strip().casefold()
    letters = "".join(ch for ch in folded if "a" <= ch <= "z")
    if len(letters) < 4:
        return False
    lemma = pronunciation_lemma_key(form)
    if lemma in _OPAQUE_A1_IPA_EXCEPTIONS or folded in _OPAQUE_A1_IPA_EXCEPTIONS:
        return False
    # 1. A2-only: regular -ing/-ed/-s inflection of a transparent core A2 base (not un- prefix,
    #    preserving stress in stem IPA so `reviewing`/`answering`/`unheard`/`fastening` stay intact).
    if (
        is_a2
        and folded != lemma
        and not folded.startswith("un")
        and folded.endswith(("ing", "ed", "s"))
        and is_core_a2_word(lemma)
    ):
        stem_ipa = strip_regular_inflection_ipa(form, display_ipa, keep_stress=True)
        if (
            stem_ipa
            and not has_opaque_spelling_or_rare_ipa(lemma, f"/{stem_ipa}/")
            and phonetic_difficulty_score(lemma, f"/{stem_ipa}/") < 3
        ):
            return True
    if has_opaque_spelling_or_rare_ipa(form, display_ipa):
        return False
    # 2. Productive transparent suffix on a trivial A1 base (e.g. `goodness`, `darkness`, `weakness`).
    for base_word in (letters, lemma):
        for suffix in _TRANSPARENT_STANDALONE_SUFFIXES:
            if len(base_word) > len(suffix) + 2 and base_word.endswith(suffix):
                stem = base_word[: -len(suffix)]
                stems = [stem, stem + "e"]
                if stem.endswith("i") and len(stem) >= 3:
                    stems.append(stem[:-1] + "y")
                if len(stem) >= 4 and stem[-1] == stem[-2]:
                    stems.append(stem[:-1])
                if any(
                    cand not in _OPAQUE_A1_IPA_EXCEPTIONS and is_trivial_a1_hint(cand)
                    for cand in stems
                ):
                    return True
    # 3. A2-only: transparent 2-syllable prefix + A1/A2 stem without voicing/root shift
    #    (cuts `depressed`, `impressed`, `expressed`, `undressed`; keeps `deserve`, `preserve`, `restore`).
    if is_a2 and syllable_nuclei_count(display_ipa) <= 2:
        bare = display_ipa.strip().strip("/").split(",", 1)[0].strip()
        lemma_ipa = strip_regular_inflection_ipa(form, display_ipa, keep_stress=True) if folded != lemma else bare
        if lemma_ipa and phonetic_difficulty_score(lemma, f"/{lemma_ipa}/") <= 2:
            stress_idx = lemma_ipa.find("ˈ")
            stressed_tail = lemma_ipa[stress_idx + 1 :] if stress_idx >= 0 else lemma_ipa
            for prefix in _TRANSPARENT_STANDALONE_PREFIXES:
                if len(lemma) > len(prefix) + 3 and lemma.startswith(prefix):
                    stem = lemma[len(prefix) :]
                    if stem in _OPAQUE_A1_IPA_EXCEPTIONS or not (
                        is_trivial_a1_hint(stem) or is_core_a2_word(stem)
                    ):
                        continue
                    if stem.startswith("s") and stressed_tail.startswith("z"):
                        continue
                    if stressed_tail and phonetic_difficulty_score(stem, f"/{stressed_tail}/") == 0:
                        return True
    return False


def _has_seen_ipa_cognate(
    form: str,
    display_ipa: str,
    seen_entries: Sequence[tuple[str, str]],
) -> bool:
    return any(
        are_pronunciation_cognates(seen_form, seen_ipa, form, display_ipa)
        for seen_form, seen_ipa in seen_entries
    )


def _is_blocked_by_seen_cognate(
    occ: PronunciationOccurrence,
    seen_entries: Sequence[tuple[str, str]],
) -> bool:
    return not _is_glossary_approved_occ(occ) and _has_seen_ipa_cognate(
        occ.quote, occ.ipa, seen_entries
    )


def _attached_note_ipa_form(
    note: LayoutNote,
    block_prons: Sequence[PronunciationOccurrence],
) -> tuple[str, bool]:
    """Resolve `(surface_form, is_manual)` for a note carrying an attached IPA."""
    base = note.term.partition("(")[0].strip() if note.term else ""
    matched_occ = next(
        (
            occ
            for occ in block_prons
            if occ.ipa == note.ipa
            and occ.variant == note.variant
            and (
                (note.ipa_form and occ.quote.casefold() == note.ipa_form.casefold())
                or (not note.ipa_form and base and _hint_matches_pronunciation(base, occ.quote))
            )
        ),
        None,
    )
    if matched_occ is not None:
        return matched_occ.quote, _is_glossary_approved_occ(matched_occ)
    if note.ipa_form:
        return note.ipa_form, False
    parts = base.split()
    if len(parts) == 2 and parts[0].casefold() in {"to", "a", "an", "the"}:
        return parts[1], False
    return base, False


def _record_attached_note_ipas(
    notes: Sequence[LayoutNote],
    block_prons: Sequence[PronunciationOccurrence],
    seen_ipa_entries: list[tuple[str, str]],
) -> tuple[LayoutNote, ...]:
    """Deduplicate intra-block cognate IPAs on attached notes and record emitted `(form, ipa)` pairs."""
    updated: list[LayoutNote] = []
    changed = False
    for note in notes:
        if note.ipa is None:
            updated.append(note)
            continue
        form, is_manual = _attached_note_ipa_form(note, block_prons)
        if form and not is_manual and _has_seen_ipa_cognate(form, note.ipa, seen_ipa_entries):
            updated.append(replace(note, ipa=None, variant=None, ipa_form=None))
            changed = True
            continue
        if form:
            seen_ipa_entries.append((form, note.ipa))
        updated.append(note)
    return tuple(updated) if changed else tuple(notes)


def _should_attach_a2_hint_ipa(occ: PronunciationOccurrence) -> bool:
    """In CEFR A2 mode, skip attaching trivial A1 or score-0 core A2 IPA to glossary hints."""
    if _is_glossary_approved_occ(occ) or occ.preserve_case:
        return True
    folded = occ.quote.strip().casefold()
    lemma = pronunciation_lemma_key(occ.quote)
    if lemma in _OPAQUE_A1_IPA_EXCEPTIONS or folded in _OPAQUE_A1_IPA_EXCEPTIONS:
        return True
    if is_trivial_a1_hint(occ.quote):
        return False
    if is_core_a2_word(occ.quote) and phonetic_difficulty_score(occ.quote, occ.ipa) == 0:
        return False
    return True


def _occ_is_read_as_is(
    block: DocumentBlock,
    treatments: Sequence[BlockTreatment | None],
    occ: PronunciationOccurrence,
) -> bool:
    """Whether `occ` falls inside a `READ_AS_IS` block or segment."""
    spans = block.segment_spans
    if len(treatments) == len(spans) and len(spans) > 1:
        for span, mode in zip(spans, treatments, strict=True):
            if span.start <= occ.start < span.end:
                return mode is BlockTreatment.READ_AS_IS
    return bool(treatments) and treatments[0] is BlockTreatment.READ_AS_IS


def _is_glossary_approved_occ(occ: PronunciationOccurrence) -> bool:
    return (
        occ.source_ref is not None
        and occ.source_ref.startswith(GLOSSARY_PRONUNCIATION_ENTRY_PREFIX)
    )


def _proper_name_lookup_token(text: str) -> str:
    cleaned = (
        canonicalize_pronunciation_apostrophes(text)
        .strip()
        .casefold()
        .strip(".,;:!?\"'()[]")
    )
    if cleaned.endswith("'s") and len(cleaned) > 2:
        cleaned = cleaned[:-2]
    return cleaned


def _person_token_pairs(base_en: str, base_ru: str, *, include_joined: bool = False) -> list[tuple[str, str]]:
    """Pair individual name tokens from a multi-word PERSON source/translation entry."""
    en_raw = [tok.strip(",;/") for tok in base_en.split() if tok.strip(",;/")]
    ru_raw = [tok.strip(",;/") for tok in base_ru.split() if tok.strip(",;/")]
    en_t = [t for t in en_raw if glossary_key(t.rstrip(".")) not in _GLOSSARY_PROPER_NAME_STOPWORDS]
    ru_t = [t for t in ru_raw if glossary_key(t.rstrip(".")) not in _RUSSIAN_TITLES]
    pairs: list[tuple[str, str]] = []
    if not en_t or not ru_t:
        return pairs
    if len(en_t) == len(ru_t):
        if len(en_t) >= 2 or len(en_t) < len(en_raw):
            pairs.extend((e, r) for e, r in zip(en_t, ru_t, strict=True) if len(glossary_key(e)) >= 3)
        if include_joined and len(en_t) >= 2 and (len(en_t) < len(en_raw) or len(ru_t) < len(ru_raw)):
            pairs.append((" ".join(en_t), " ".join(ru_t)))
        return pairs
    en_cap = [e for e in en_t if any(c.isupper() for c in e) and len(glossary_key(e)) >= 3]
    ru_cap = [r for r in ru_t if any(c.isupper() for c in r) and len(glossary_key(r)) >= 2]
    if len(en_cap) == len(ru_cap) and en_cap:
        pairs.extend(zip(en_cap, ru_cap, strict=True))
        if include_joined and len(en_cap) >= 2:
            pairs.append((" ".join(en_cap), " ".join(ru_cap)))
    elif len(en_cap) >= 2 and len(ru_cap) >= 2:
        pairs.extend(((en_cap[0], ru_cap[0]), (en_cap[-1], ru_cap[-1])))
        if include_joined:
            pairs.extend(((f"{en_cap[0]} {en_cap[-1]}", f"{ru_cap[0]} {ru_cap[-1]}"), (" ".join(en_cap), " ".join(ru_cap))))
    elif include_joined and len(en_cap) >= 2 and len(ru_cap) == 1:
        pairs.extend(((en_cap[0], ru_cap[0]), (en_cap[-1], ru_cap[0])))
    return pairs


def _standalone_ipa_lookup_keys(quote: str) -> tuple[str, ...]:
    """Candidate normalized glossary keys for a standalone IPA surface form."""
    cleaned = canonicalize_pronunciation_apostrophes(quote).strip()
    if not cleaned:
        return ()
    forms = [cleaned]
    if cleaned.casefold().endswith("'s") and len(cleaned) > 2:
        forms.append(cleaned[:-2].strip())
    elif cleaned.endswith("'") and len(cleaned) > 2 and cleaned[-2].isalpha():
        forms.append(cleaned[:-1].strip())
    keys: list[str] = []
    for form in forms:
        key = glossary_key(form)
        if key and key not in keys:
            keys.append(key)
        if not key or key.endswith(("'s", "'")):
            continue
        for cand in (
            f"{key[:-3]}y" if len(key) > 4 and key.endswith("ies") else "",
            key[:-2] if len(key) > 4 and key.endswith(("shes", "ches", "xes", "zes", "ses")) else "",
            key[:-1] if len(key) > 3 and key.endswith("s") and not key.endswith("ss") else "",
        ):
            if cand and cand not in keys:
                keys.append(cand)
    return tuple(keys)


def _build_standalone_ipa_glossary_lookup(
    concepts: Sequence[TermConcept],
    language: str,
    *,
    glossary_snapshot: GlossarySnapshot | None = None,
) -> Callable[[PronunciationOccurrence], str | None]:
    """Tier-2 approved glossary translation lookup for standalone IPA notes."""
    norm_lang = _normalized_language(language)
    exact: dict[tuple[bool, str], set[str]] = {}
    tokens: dict[tuple[bool, str], set[str]] = {}
    aliases_map: dict[tuple[bool, str], set[str]] = {}

    def _put(bucket: dict[tuple[bool, str], set[str]], is_proper: bool, text: str, dst: str) -> None:
        if key := glossary_key(text):
            bucket.setdefault((is_proper, key), set()).add(dst)
            if key.startswith("the ") and len(key) > 4:
                bucket.setdefault((is_proper, key[4:]), set()).add(dst)

    def _is_proper_surface(text: str, kind: ConceptType) -> bool:
        if kind not in _GLOSSARY_PROPER_NAME_TYPES:
            return False
        stripped = text.strip()
        if stripped.casefold().startswith("the ") and len(stripped) > 4:
            stripped = stripped[4:].strip()
        return stripped[:1].isupper()

    def _register(raw_src: str, raw_tr: str, kind: ConceptType, aliases: Sequence[str] = ()) -> None:
        base_en = raw_src.strip().partition("(")[0].strip() or raw_src.strip()
        base_ru = raw_tr.strip().partition("(")[0].strip() or raw_tr.strip()
        if not base_en or not base_ru:
            return
        _put(exact, _is_proper_surface(raw_src, kind), raw_src, base_ru)
        _put(exact, _is_proper_surface(base_en, kind), base_en, base_ru)
        if kind is ConceptType.PERSON:
            for en_tok, ru_tok in _person_token_pairs(base_en, base_ru):
                _put(tokens, _is_proper_surface(en_tok, kind), en_tok, ru_tok.strip())
        for alias in aliases:
            alias_base = alias.partition("(")[0].strip() or alias
            _put(aliases_map, _is_proper_surface(alias_base, kind), alias_base, base_ru)

    seen_sources: set[str] = set()
    if glossary_snapshot is not None:
        for entry in glossary_snapshot.entries:
            if entry.status.is_user_decision and entry.translation.strip():
                _register(entry.source_text, entry.translation, entry.type, entry.aliases)
                if src_key := glossary_key(entry.source_text):
                    seen_sources.add(src_key)
    for concept in concepts:
        if not concept.status.is_user_decision or glossary_key(concept.canonical_source_text) in seen_sources:
            continue
        chosen = concept.variant_for(norm_lang)
        if chosen is not None and chosen.status.is_user_decision and chosen.text.strip():
            _register(concept.canonical_source_text, chosen.text, concept.type)

    def _lookup(occ: PronunciationOccurrence) -> str | None:
        keys = _standalone_ipa_lookup_keys(occ.quote)
        if not keys:
            return None
        lower = occ.quote.casefold()
        allow_proper = occ.preserve_case or (
            occ.quote[:1].isupper() and not is_trivial_a1_hint(lower) and not is_core_a2_word(lower)
        )
        proper_flags = (True, False) if allow_proper else (False,)
        for bucket in (exact, tokens, aliases_map):
            for is_proper in proper_flags:
                for key in keys:
                    vals = bucket.get((is_proper, key))
                    if vals and len(vals) == 1:
                        return next(iter(vals))
        return None

    return _lookup


def _glossary_proper_name_tokens(concepts: Sequence[TermConcept]) -> frozenset[str]:
    """Tokens of approved/locked `PERSON`/`PLACE`/`ORGANIZATION` glossary concepts."""
    tokens: set[str] = set()
    for concept in concepts:
        if concept.type not in _GLOSSARY_PROPER_NAME_TYPES:
            continue
        if not concept.status.is_user_decision:
            continue
        parts = canonicalize_pronunciation_apostrophes(
            concept.canonical_source_text
        ).strip().split()
        min_len = 2 if len(parts) == 1 else 3
        for part in parts:
            tok = _proper_name_lookup_token(part)
            if len(tok) >= min_len and tok not in _GLOSSARY_PROPER_NAME_STOPWORDS:
                tokens.add(tok)
    return frozenset(tokens)


def _select_chapter_standalone_ipa(
    candidates: Sequence[_StandaloneCandidate],
    *,
    total_blocks: int,
    limit: int = MAX_STANDALONE_IPA_PER_CHAPTER,
    mixed_treatments: bool = False,
) -> set[tuple[str, int, int]]:
    """Select up to `limit` standalone IPA occurrences evenly across 5 chapter quintiles."""
    if limit <= 0 or not candidates:
        return set()
    def _effective_score(cand: _StandaloneCandidate) -> int:
        eff = cand.score
        if not cand.is_core_a2_simple and cand.score >= _MIN_STANDALONE_IPA_SCORE:
            eff += int(cand.book_occurrences >= 5) + int(cand.book_occurrences >= 15)
        if (
            mixed_treatments
            and cand.is_read_as_is
            and not cand.is_core_a2_simple
            and cand.score >= _MIN_STANDALONE_IPA_SCORE
        ):
            eff += 2
        if cand.is_glossary_proper_name and cand.score >= _MIN_STANDALONE_IPA_SCORE:
            eff += 2
        if cand.seen_in_prior_chapters:
            eff -= 2
        if cand.is_core_a2_simple:
            eff -= _CORE_A2_IPA_PENALTY
        return eff

    eligible = [
        cand
        for cand in candidates
        if cand.score >= _MIN_STANDALONE_IPA_SCORE or cand.frequent_glossary_entity or _is_glossary_approved_occ(cand.occ)
    ]
    if not eligible:
        return set()

    def _rank(cand: _StandaloneCandidate) -> tuple[int, int, int, int, int]:
        return (
            -_effective_score(cand),
            1 if cand.is_core_a2_simple else 0,
            -cand.score,
            cand.block_index,
            cand.occ.start,
        )

    chosen_keys: set[tuple[str, int, int]] = set()
    chosen_entries: list[tuple[str, str]] = []

    def _try_take(cand: _StandaloneCandidate) -> bool:
        key = (cand.block_id, cand.occ.start, cand.occ.end)
        if key in chosen_keys or _is_blocked_by_seen_cognate(cand.occ, chosen_entries):
            return False
        chosen_keys.add(key)
        chosen_entries.append((cand.occ.quote, cand.occ.ipa))
        return True

    if len(eligible) <= limit:
        for cand in eligible:
            _try_take(cand)
        return chosen_keys

    buckets: list[list[_StandaloneCandidate]] = [
        [] for _ in range(_STANDALONE_IPA_BUCKETS)
    ]
    denom = max(1, total_blocks)
    for cand in eligible:
        bucket = min(
            _STANDALONE_IPA_BUCKETS - 1,
            (cand.block_index * _STANDALONE_IPA_BUCKETS) // denom,
        )
        buckets[bucket].append(cand)

    base_quota = limit // _STANDALONE_IPA_BUCKETS
    for bucket_items in buckets:
        if base_quota <= 0 or not bucket_items:
            continue
        bucket_items.sort(key=_rank)
        taken = 0
        if mixed_treatments:
            best_read = next(
                (
                    cand
                    for cand in bucket_items
                    if cand.is_read_as_is
                    and not cand.is_core_a2_simple
                    and cand.score >= _MIN_STANDALONE_IPA_SCORE
                    and not _is_blocked_by_seen_cognate(cand.occ, chosen_entries)
                ),
                None,
            )
            if best_read is not None and _try_take(best_read):
                taken = 1
        for cand in bucket_items:
            if taken >= base_quota:
                break
            if cand.is_core_a2_simple and _effective_score(cand) < _MIN_STANDALONE_IPA_SCORE:
                continue
            if _try_take(cand):
                taken += 1

    if len(chosen_keys) < limit:
        remaining = [
            cand
            for cand in eligible
            if (cand.block_id, cand.occ.start, cand.occ.end) not in chosen_keys
        ]
        remaining.sort(key=_rank)
        for cand in remaining:
            if len(chosen_keys) >= limit:
                break
            _try_take(cand)
    return chosen_keys


def _book_pronunciation_frequencies(
    document: CanonicalDocument,
    numbers: Mapping[str, int],
    pronunciations: Sequence[PronunciationOccurrence],
    concepts: Sequence[TermConcept],
    results: Mapping[str, BlockProcessingResult],
    glossary_proper_tokens: frozenset[str],
) -> tuple[dict[str, int], set[PronunciationOccurrence]]:
    if not pronunciations:
        return {}, set()
    term_forms = {
        concept.canonical_source_text.strip() for concept in concepts
        if concept.type in (ConceptType.TERM, ConceptType.FICTIONAL_CONCEPT)
        and concept.status.is_user_decision and len(concept.canonical_source_text.split()) == 1
    }
    lexicon_refs = {
        item.evidence.entry_id for result in results.values() for item in result.pronunciation_assistances
        if item.evidence.kind == "lexicon_form"
    }
    entity_forms: dict[PronunciationOccurrence, str] = {}
    for occ in pronunciations:
        if occ.source_ref not in lexicon_refs or phonetic_difficulty_score(occ.quote, occ.ipa) >= _MIN_STANDALONE_IPA_SCORE:
            continue
        if occ.quote in term_forms or (occ.preserve_case and occ.quote.casefold() in glossary_proper_tokens):
            entity_forms[occ] = occ.quote
        elif occ.quote.casefold() in term_forms:
            entity_forms[occ] = occ.quote.casefold()
    entities = set(entity_forms.values())
    frequencies: dict[str, int] = {}
    mentions: dict[str, int] = {}
    chapters: dict[str, set[str]] = {}
    candidate_forms = {occ.quote.casefold() for occ in pronunciations}
    for section in document.ordered_sections:
        if section.id not in numbers:
            continue
        for block in section.blocks:
            for word in re.findall(r"[\w]+(?:['’\-][\w]+)*", block.text):
                surface = word.removesuffix("'s").removesuffix("’s")
                folded = surface.casefold()
                if folded not in candidate_forms:
                    continue
                frequencies[folded] = frequencies.get(folded, 0) + 1
                for entity in {surface, folded} & entities:
                    mentions[entity] = mentions.get(entity, 0) + 1
                    chapters.setdefault(entity, set()).add(section.id)
    frequent = [entity for entity, count in mentions.items() if count >= 5 or len(chapters[entity]) >= 2]
    selected = set(sorted(frequent, key=lambda entity: (-mentions[entity], entity))[:15])
    return frequencies, {occ for occ, entity in entity_forms.items() if entity in selected}


def build_book_layout(inputs: LayoutInputs) -> BookLayout:
    """Project `inputs` into chapters, legend lines, and the book-level lists.

    Unit labels use inferred speaker facts only. Repeated speech styles still
    count explicit and inferred facts: the first 2 speech-style difficulties
    in a speaker's first scene/chapter and later difficulties with non-overlapping
    dialect lexemes are kept; repeated ones are removed from the plan copy and
    passed to `collect_block_notes_and_standalone_candidates` as `dropped_difficulty_ids`.
    Glossary hints undergo book-wide 3-stage deduplication and grammar `language_notes`
    are capped by 13 closed regex patterns via suppression/stripping index sets without
    mutating stored results. Standalone IPA candidates are selected in a chapter-wide
    second pass across 5 quintiles ranked by `phonetic_difficulty_score`. `previously`
    is included in `features.sections` when there are >= 2 content chapters and a
    non-last content chapter has a non-empty summary. Chapter review and the book
    who-is-who list stay empty.
    """
    document = inputs.document
    numbers = _content_chapter_numbers(document)
    facts = _speaker_facts(inputs.analyses)
    inferred_by_block = _inferred_facts_by_block(facts)
    all_facts_by_block = _all_facts_by_block(facts)
    has_speech_style = any(
        difficulty.kind == "speech_style"
        for analysis in inputs.analyses
        if analysis.content_plan is not None
        for difficulty in analysis.content_plan.difficulties
    )
    speaker_index = (
        _speaker_index(
            inputs.concepts,
            inputs.analyses,
            document.target_language,
            document,
        )
        if (inferred_by_block or has_speech_style or inputs.concepts or inputs.analyses)
        else None
    )
    plans = _plans_by_section(inputs.analyses)
    speech_guides_by_section, guide_explained_by_section = _build_book_speech_guides(
        document,
        inputs.analyses,
        inputs.results,
        facts,
        plans=plans,
        numbers=numbers,
        concepts=inputs.concepts,
        speaker_index=speaker_index,
    )
    dropped_by_section = _repeated_speech_style_ids(
        document,
        inputs.analyses,
        facts,
        concepts=inputs.concepts,
        speaker_index=speaker_index,
        guide_explained_by_section=guide_explained_by_section,
        results=inputs.results,
    )
    block_positions = _block_positions(document)
    pronunciations = project_pronunciations(tuple(document.blocks()), inputs.results)
    glossary_proper_tokens = _glossary_proper_name_tokens(inputs.concepts)
    frequencies, frequent_entity_occurrences = _book_pronunciation_frequencies(
        document, numbers, pronunciations, inputs.concepts, inputs.results, glossary_proper_tokens,
    )
    approved_proper_names = _approved_proper_name_translations(inputs.concepts, document.target_language)
    standalone_gloss_lookup = (
        None
        if inputs.english_help
        else _build_standalone_ipa_glossary_lookup(
            inputs.concepts,
            document.target_language,
            glossary_snapshot=inputs.glossary_snapshot,
        )
    )
    is_a2 = (
        isinstance(inputs.reader_level, str)
        and inputs.reader_level.strip().lower() == "a2"
    )
    hint_ipa_filter = _should_attach_a2_hint_ipa if is_a2 else None
    chapters: dict[str, ChapterLayout] = {}
    hint_history: dict[str, _HintSeen] = {}
    grammar_history: dict[str, _GrammarSeen] = {}
    seen_ipa_lemmas: set[str] = set()
    seen_ipa_entries: list[tuple[str, str]] = []
    prior_chapter_lemmas: set[str] = set()
    prons_by_block: dict[str, list[PronunciationOccurrence]] = {}
    for occ in pronunciations:
        prons_by_block.setdefault(occ.block_id, []).append(occ)
    critical_notes_suppressed = [0]
    block_seq = 0
    current_chapter_num = 0
    for section in document.ordered_sections:
        section_number = numbers.get(section.id)
        if section_number is not None:
            current_chapter_num = section_number
        dropped = dropped_by_section.get(section.id, frozenset())
        plan = _plan_without(plans.get(section.id), dropped)
        poem_block_ids = {
            poem_block.id
            for run in detect_verse_stanza_runs(section.ordered_blocks)
            for poem_block in run
        }
        staged_blocks: list[_StagedBlock] = []
        chapter_candidates: list[_StandaloneCandidate] = []
        glossary_selected_by_block: dict[str, list[PronunciationOccurrence]] = {}
        chapter_seen_lemmas: set[str] = set()
        seen_ipa_before_section = frozenset(seen_ipa_lemmas)
        seen_ipa_entries_before_section = tuple(seen_ipa_entries)
        has_read_as_is = False
        has_non_read_as_is = False
        turn_tracker = SpeakerTurnTracker()
        # Pass 1: deduplicate notes/hints, collect base notes and chapter standalone IPA candidates.
        for block_index, block in enumerate(section.ordered_blocks):
            result = inputs.results.get(block.id)
            treatments = _treatments(block, result)
            if result is not None:
                for mode in treatments:
                    if mode is BlockTreatment.READ_AS_IS:
                        has_read_as_is = True
                    elif mode is not None:
                        has_non_read_as_is = True
            base_notes: tuple[LayoutNote, ...] = ()
            if result is not None:
                suppressed_notes = _deduplicate_grammar_notes(
                    result,
                    dropped_difficulty_ids=dropped,
                    chapter_num=current_chapter_num,
                    history=grammar_history,
                    plan=plan,
                    hint_history=hint_history,
                    block_seq=block_seq,
                    critical_suppressed_counter=critical_notes_suppressed,
                    approved_proper_names=approved_proper_names,
                    block=block,
                )
                suppressed_hints, stripped_hints = _deduplicate_glossary_hints(
                    block,
                    result,
                    dropped_difficulty_ids=dropped,
                    block_seq=block_seq,
                    chapter_num=current_chapter_num,
                    history=hint_history,
                    plan=plan,
                    reader_level=inputs.reader_level,
                    suppressed_note_indices=suppressed_notes,
                    grammar_history=grammar_history,
                    approved_proper_names=approved_proper_names,
                )
                block_prons = prons_by_block.get(block.id, ())
                filtered_block_prons = tuple(
                    occ
                    for occ in block_prons
                    if not _is_blocked_by_seen_cognate(occ, seen_ipa_entries)
                )
                base_notes, unmatched = collect_block_notes_and_standalone_candidates(
                    block,
                    result,
                    plan,
                    filtered_block_prons,
                    english_help=inputs.english_help,
                    dropped_difficulty_ids=dropped,
                    suppressed_hint_indices=suppressed_hints,
                    stripped_hint_indices=stripped_hints,
                    suppressed_note_indices=suppressed_notes,
                    seen_ipa_lemmas=seen_ipa_lemmas,
                    source_language=document.source_language,
                    target_language=document.target_language,
                    attach_hint_ipa_filter=hint_ipa_filter,
                )
                # A hint can still disappear during anchoring or be covered by another note.
                if result.glossary_hints and _FLOOR_NUMBERING not in grammar_history and any(
                    _explains_floor_numbering(f"{note.term or ''} {piece}")
                    for note in base_notes if note.origin == "glossary_hint" for piece in note.body
                ):
                    grammar_history[_FLOOR_NUMBERING] = _GrammarSeen(1, current_chapter_num, last_block_seq=block_seq)
                base_notes = _record_attached_note_ipas(
                    base_notes, filtered_block_prons, seen_ipa_entries
                )
                for occ in unmatched:
                    lemma = pronunciation_lemma_key(occ.quote)
                    if not lemma or lemma in seen_ipa_lemmas:
                        continue
                    if (
                        occ.source_ref is not None
                        and occ.source_ref.startswith(GLOSSARY_PRONUNCIATION_ENTRY_PREFIX)
                    ):
                        seen_ipa_lemmas.add(lemma)
                        seen_ipa_entries.append((occ.quote, occ.ipa))
                        chapter_seen_lemmas.add(lemma)
                        glossary_selected_by_block.setdefault(block.id, []).append(occ)
                        continue
                    if lemma in chapter_seen_lemmas:
                        continue
                    if _has_seen_ipa_cognate(occ.quote, occ.ipa, seen_ipa_entries):
                        continue
                    is_proper_noun = occ.preserve_case
                    is_opaque_exception = (
                        lemma in _OPAQUE_A1_IPA_EXCEPTIONS
                        or occ.quote.strip().casefold() in _OPAQUE_A1_IPA_EXCEPTIONS
                    )
                    frequent_entity = occ in frequent_entity_occurrences
                    if not frequent_entity and not is_opaque_exception and (
                        is_trivial_a1_hint(occ.quote)
                        or is_trivial_a1_hint(lemma)
                        or occ.quote.strip().casefold() in _BASIC_A1_IPA_STOPLIST
                        or lemma in _BASIC_A1_IPA_STOPLIST
                        or (
                            not is_proper_noun
                            and _is_transparent_standalone_derivative(
                                occ.quote, occ.ipa, is_a2=is_a2
                            )
                        )
                    ):
                        continue
                    score = phonetic_difficulty_score(occ.quote, occ.ipa)
                    if score < _MIN_STANDALONE_IPA_SCORE and not frequent_entity:
                        continue
                    chapter_seen_lemmas.add(lemma)
                    is_glossary_proper_name = (
                        is_proper_noun
                        and _proper_name_lookup_token(occ.quote) in glossary_proper_tokens
                    )
                    is_core_a2_simple = (
                        is_a2
                        and not is_opaque_exception
                        and not frequent_entity
                        and not is_proper_noun
                        and is_core_a2_word(occ.quote)
                    )
                    chapter_candidates.append(
                        _StandaloneCandidate(
                            block_index=block_index,
                            block_id=block.id,
                            occ=occ,
                            lemma=lemma,
                            book_occurrences=frequencies.get(occ.quote.casefold(), 0),
                            frequent_glossary_entity=frequent_entity,
                            score=score,
                            is_read_as_is=_occ_is_read_as_is(block, treatments, occ),
                            seen_in_prior_chapters=lemma in prior_chapter_lemmas,
                            is_proper_noun=is_proper_noun,
                            is_glossary_proper_name=is_glossary_proper_name,
                            is_core_a2_simple=is_core_a2_simple,
                        )
                    )
            block_seq += 1
            block_facts = inferred_by_block.get(block.id, ())
            speakers = (
                _speakers_for_block(
                    block,
                    block_facts,
                    inputs.concepts,
                    inputs.analyses,
                    document.target_language,
                    treatments,
                    result,
                    document=document,
                    section_order=section.order,
                    _index=speaker_index,
                    block_positions=block_positions,
                )
                if block_facts
                else {}
            )
            visible_all_facts = tuple(
                fact
                for fact in all_facts_by_block.get(block.id, ())
                if not (
                    fact.certainty in _UNIT_SPEAKER_CERTAINTY
                    and _is_forward_only_speaker_fact(fact, block_positions)
                )
            )
            speakers = turn_tracker.process_block(
                block,
                speakers,
                block_all_facts=visible_all_facts,
                concepts=inputs.concepts,
                analyses=inputs.analyses,
                language=document.target_language,
                document=document,
                section_order=section.order,
                speaker_index=speaker_index,
            )
            staged_blocks.append(
                _StagedBlock(
                    block=block,
                    result=result,
                    treatments=treatments,
                    base_notes=base_notes,
                    speakers=speakers,
                )
            )
        # Between Pass 1 and Pass 2: transfer later-block verified IPA onto the first visible
        # glossary_hint of that lemma in the same chapter (avoiding lost or repeat-only IPA).
        _transfer_chapter_ipa_to_first_glossary_hints(
            staged_blocks,
            pronunciations,
            seen_ipa_before_section=seen_ipa_before_section,
            seen_ipa_entries_before_section=seen_ipa_entries_before_section,
            seen_ipa_lemmas=seen_ipa_lemmas,
            seen_ipa_entries=seen_ipa_entries,
            glossary_selected_by_block=glossary_selected_by_block,
            attach_hint_ipa_filter=hint_ipa_filter,
        )
        # Pass 2: select chapter standalone IPA across 5 quintiles and build block units.
        chapter_candidates = [
            cand
            for cand in chapter_candidates
            if cand.lemma not in seen_ipa_lemmas
            and not _has_seen_ipa_cognate(cand.occ.quote, cand.occ.ipa, seen_ipa_entries)
        ]
        section_word_count = sum(
            len(_WORD_TOKEN_RE.findall(block.text))
            for block in textual_blocks(section)
        )
        chosen_keys = _select_chapter_standalone_ipa(
            chapter_candidates,
            total_blocks=len(section.ordered_blocks),
            limit=standalone_ipa_limit_for_section(section_word_count),
            mixed_treatments=has_read_as_is and has_non_read_as_is,
        )
        selected_by_block: dict[str, list[PronunciationOccurrence]] = {
            block_id: list(items)
            for block_id, items in glossary_selected_by_block.items()
        }
        for cand in chapter_candidates:
            if (cand.block_id, cand.occ.start, cand.occ.end) in chosen_keys:
                seen_ipa_lemmas.add(cand.lemma)
                seen_ipa_entries.append((cand.occ.quote, cand.occ.ipa))
                selected_by_block.setdefault(cand.block_id, []).append(cand.occ)
        for items in selected_by_block.values():
            if len(items) > 1:
                items.sort(key=lambda item: (item.start, item.end))
        units: dict[str, tuple[LayoutUnit, ...]] = {}
        for staged in staged_blocks:
            final_notes: tuple[LayoutNote, ...] = ()
            if staged.result is not None:
                final_notes = finalize_block_notes_with_standalone(
                    staged.base_notes,
                    selected_by_block.get(staged.block.id, ()),
                    english_help=inputs.english_help,
                    gloss_lookup=standalone_gloss_lookup,
                )
            units[staged.block.id] = block_units(
                staged.block,
                staged.result,
                staged.treatments,
                final_notes,
                staged.speakers,
                source_language=document.source_language,
                target_language=document.target_language,
                is_poem=staged.block.id in poem_block_ids,
            )
        chapters[section.id] = ChapterLayout(
            section_id=section.id,
            number=section_number,
            units=units,
            who_is_who=(),  # Intentionally deferred: chapter cast cards are disabled until curated cast UX ships.
            review=(),  # Intentionally deferred: chapter review lists are disabled until spaced-repetition UX ships.
            speech_guides=speech_guides_by_section.get(section.id, ()),
        )
        if section_number is not None:
            for block in textual_blocks(section):
                for word in _WORD_TOKEN_RE.findall(block.text):
                    lemma = pronunciation_lemma_key(word)
                    if lemma:
                        prior_chapter_lemmas.add(lemma)
    features = _features(
        document,
        chapters,
        inputs.analyses,
        reader_level=inputs.reader_level,
        english_help=inputs.english_help,
    )
    return BookLayout(
        chapters=chapters,
        legend=legend_lines(features),
        ipa_key=ipa_key(_ipa_strings(chapters)),
        who_is_who=(),  # Intentionally deferred: book-level who-is-who page is disabled by default.
        features=features,
    )


def _reader_settings(conditions: object) -> tuple[str | None, bool]:
    """Reader level and English help from conditions. Both default when absent."""
    if conditions is None:
        return None, False
    payload = getattr(conditions, "payload", None)
    if not isinstance(payload, Mapping):
        return None, False
    level = payload.get("reader_level")
    reader_level = level if isinstance(level, str) else None
    return reader_level, bool(payload.get("english_help", False))


def _treatments(
    block: DocumentBlock,
    result: BlockProcessingResult | None,
) -> tuple[BlockTreatment | None, ...]:
    """One treatment per span. No result is all none. An empty result repeats the block mode."""
    count = len(block.segment_spans)
    if result is None:
        return (None,) * count
    if not result.segment_treatments:
        return (result.treatment,) * count
    return result.segment_treatments


def _plans_by_section(analyses: Sequence[ChapterAnalysis]) -> dict[str, ContentPlan]:
    """Latest content plan for each section. An analysis without one is skipped."""
    found: dict[str, ContentPlan] = {}
    for analysis in analyses:
        if analysis.content_plan is not None:
            found[analysis.section_id] = analysis.content_plan
    return found


def _speaker_facts(analyses: Sequence[ChapterAnalysis]) -> tuple[ContextFact, ...]:
    """Speaker facts with a name. `unknown` and other kinds are not shown."""
    found: list[ContextFact] = []
    for analysis in analyses:
        plan = analysis.content_plan
        if plan is None:
            continue
        for fact in plan.context_facts:
            if fact.kind != "speaker" or fact.certainty not in _SHOWN_CERTAINTY:
                continue
            if not isinstance(fact.value, str) or not fact.value.strip():
                continue
            found.append(fact)
    return tuple(found)


@dataclass(frozen=True, slots=True)
class _ShortNameSpec:
    """Canonical vs common short name for a non-titled PERSON concept."""

    canonical_en: str
    short_en: str
    short_ru: str
    available_from: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class _SpeakerIndex:
    """Pre-indexed user decisions, person candidates, and non-spoiler short-name counts."""

    language: str
    user_by_key: Mapping[str, str]
    candidate_by_key: Mapping[str, str]
    short_name_by_key: Mapping[str, _ShortNameSpec]
    source_names_by_key: Mapping[str, tuple[str, ...]]
    section_orders: tuple[int, ...]
    cumulative_counts: tuple[Mapping[str, int], ...]
    canonical_person_by_key: Mapping[str, str]
    person_name_tokens: tuple[tuple[str, str, tuple[str, ...]], ...]


def _all_facts_by_block(
    facts: Sequence[ContextFact],
) -> dict[str, tuple[ContextFact, ...]]:
    grouped: dict[str, list[ContextFact]] = {}
    for fact in facts:
        if fact.certainty in _SHOWN_CERTAINTY and isinstance(fact.value, str):
            grouped.setdefault(fact.subject_anchor.block_id, []).append(fact)
    return {block_id: tuple(items) for block_id, items in grouped.items()}


def _inferred_facts_by_block(
    facts: Sequence[ContextFact],
) -> dict[str, tuple[ContextFact, ...]]:
    grouped: dict[str, list[ContextFact]] = {}
    for fact in facts:
        if fact.certainty in _SHOWN_CERTAINTY and isinstance(fact.value, str):
            grouped.setdefault(fact.subject_anchor.block_id, []).append(fact)
    return {
        block_id: tuple(items)
        for block_id, items in grouped.items()
        if any(item.certainty in _UNIT_SPEAKER_CERTAINTY for item in items)
    }


def _is_valid_short_en(candidate: str, canonical_keys: set[str]) -> bool:
    stripped = candidate.strip()
    if len(stripped) < 2 or _LATIN_SINGLE_NAME_FULL_RE.fullmatch(stripped) is None:
        return False
    key = glossary_key(stripped)
    if not key or key in canonical_keys:
        return False
    return key.partition(" ")[0] not in _SHORT_NAME_STOPWORDS


def _extract_short_name_pair(
    concept: TermConcept,
    analyses: Sequence[ChapterAnalysis],
    language: str,
) -> tuple[str, str] | None:
    """Extract an explicit `(short_en, short_ru)` pair for a non-titled PERSON concept."""
    if concept.type is not ConceptType.PERSON:
        return None
    canonical = concept.canonical_source_text.strip()
    if not canonical:
        return None
    first_token = glossary_key(canonical).partition(" ")[0]
    if first_token in _SHORT_NAME_SKIP_PREFIXES or first_token in _RUSSIAN_TITLES:
        return None
    normalized = _normalized_language(language)
    russian = normalized == "ru"
    canonical_base = canonical.partition("(")[0].strip() or canonical
    canonical_keys = {
        key for key in (glossary_key(canonical), glossary_key(canonical_base)) if key
    }

    def _valid_target(text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        return not russian or _CYRILLIC.search(stripped) is not None

    candidate_tr: dict[str, str] = {}
    for analysis in analyses:
        for candidate in analysis.glossary_candidates:
            if candidate.type is not ConceptType.PERSON:
                continue
            cand_key = glossary_key(candidate.source_text)
            if not cand_key or cand_key in candidate_tr:
                continue
            translation = candidate.suggested_translation.strip()
            if not _valid_target(translation):
                continue
            candidate_tr[cand_key] = translation

    # (a) Explicit short name in parentheses of `canonical_source_text`.
    if "(" in canonical and ")" in canonical:
        inside = canonical.partition("(")[2].partition(")")[0].strip()
        if _is_valid_short_en(inside, canonical_keys):
            chosen = concept.variant_for(normalized)
            if chosen is not None and "(" in chosen.text and ")" in chosen.text:
                inside_ru = chosen.text.partition("(")[2].partition(")")[0].strip()
                if _valid_target(inside_ru):
                    return (inside, inside_ru)
            found_cand = candidate_tr.get(glossary_key(inside))
            if found_cand is not None:
                return (inside, found_cand)

    # (b) Explicit `Allie (Элли)` / `Элли (Allie)` / `Allie — Элли` / `Allie - Элли` in `concept.note`.
    note = concept.note.strip()
    if note:
        for pattern in (_NOTE_EN_PAREN_RU_RE, _NOTE_EN_DASH_RU_RE):
            for match in pattern.finditer(note):
                if _NOTE_SURNAME_MARKER_RE.search(note[: match.start()]) is not None:
                    continue
                short_en = match.group(1).strip()
                short_ru = match.group(2).strip()
                if _is_valid_short_en(short_en, canonical_keys) and _valid_target(short_ru):
                    return (short_en, short_ru)
        for match in _NOTE_RU_PAREN_EN_RE.finditer(note):
            if _NOTE_SURNAME_MARKER_RE.search(note[: match.start()]) is not None:
                continue
            short_ru = match.group(1).strip()
            short_en = match.group(2).strip()
            if _is_valid_short_en(short_en, canonical_keys) and _valid_target(short_ru):
                return (short_en, short_ru)
        # (c) Latin name in `concept.note` matching a `GlossaryCandidate(type=PERSON)` in `analyses`.
        for match in _LATIN_SHORT_NAME_RE.finditer(note):
            word = match.group(1).strip()
            if not _is_valid_short_en(word, canonical_keys):
                continue
            found_cand = candidate_tr.get(glossary_key(word))
            if found_cand is not None:
                return (word, found_cand)
    return None


def _extract_note_name_pairs(concept: TermConcept, language: str) -> tuple[tuple[str, str], ...]:
    """Extract personal/kinship name translations (`X → «Y»`, `Uncle X → «дядя Y»`) from concept note."""
    note = concept.note.strip()
    if not note or _normalized_language(language) != "ru":
        return ()
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    canonical = concept.canonical_source_text.strip()
    canonical_base = canonical.partition("(")[0].strip() or canonical
    c_keys = {k for k in (glossary_key(canonical), glossary_key(canonical_base)) if k}
    base_tokens = _WORD_TOKEN_RE.findall(canonical_base)
    first_tok = glossary_key(base_tokens[0]) if base_tokens else ""
    if len(base_tokens) >= 2 and first_tok in _HOUSEHOLD_TITLES:
        last_key = glossary_key(base_tokens[-1])
        if last_key and last_key not in _SHORT_NAME_STOPWORDS:
            c_keys.add(last_key)

    def _add(en_name: str, ru_name: str) -> None:
        key = glossary_key(en_name)
        if key and key not in seen and _CYRILLIC.search(ru_name) is not None:
            seen.add(key)
            pairs.append((en_name, ru_name))

    def _is_surname_context(pos: int) -> bool:
        return _NOTE_SURNAME_MARKER_RE.search(note[:pos]) is not None

    for m in _NOTE_EN_ARROW_RU_RE.finditer(note):
        en_raw, ru_raw = m.group(1).strip(), m.group(2).strip()
        en_parts, ru_parts = en_raw.split(), ru_raw.split()
        if len(en_parts) == 2 and len(ru_parts) == 2:
            en_head = glossary_key(en_parts[0])
            ru_head_mapped = _RUSSIAN_TITLES.get(glossary_key(ru_parts[0]))
            if en_head in _KINSHIP_TITLES and ru_head_mapped is not None:
                _add(en_raw, f"{ru_head_mapped} {ru_parts[1]}")
                if _is_valid_short_en(en_parts[1], set()):
                    _add(en_parts[1], ru_parts[1])
            elif concept.type is ConceptType.PERSON and ru_parts[0][0].isupper():
                _add(en_raw, ru_raw)
                if en_head not in _SHORT_NAME_SKIP_PREFIXES and _is_valid_short_en(en_parts[0], c_keys):
                    _add(en_parts[0], ru_parts[0])
        elif concept.type is ConceptType.PERSON and len(en_parts) == 1 and len(ru_parts) == 1:
            if not _is_surname_context(m.start()) and ru_raw[0].isupper() and _is_valid_short_en(en_raw, c_keys):
                _add(en_raw, ru_raw)

    if concept.type is ConceptType.PERSON and (first_tok in _SHORT_NAME_SKIP_PREFIXES or first_tok in _RUSSIAN_TITLES):
        for pattern in (_NOTE_EN_PAREN_RU_RE, _NOTE_EN_DASH_RU_RE):
            for m in pattern.finditer(note):
                if not _is_surname_context(m.start()) and _is_valid_short_en(m.group(1), c_keys):
                    _add(m.group(1).strip(), m.group(2).strip())
        for m in _NOTE_RU_PAREN_EN_RE.finditer(note):
            if not _is_surname_context(m.start()) and _is_valid_short_en(m.group(2), c_keys):
                _add(m.group(2).strip(), m.group(1).strip())
    return tuple(pairs)


def _counts_at(index: _SpeakerIndex, section_order: int | None) -> Mapping[str, int]:
    """Cumulative name counts across content sections with `order <= section_order`."""
    if not index.section_orders:
        return {}
    if section_order is None:
        return index.cumulative_counts[-1]
    pos = bisect_right(index.section_orders, section_order) - 1
    if pos < 0:
        return {}
    return index.cumulative_counts[pos]


def _speaker_index(
    concepts: Sequence[TermConcept],
    analyses: Sequence[ChapterAnalysis],
    language: str,
    document: CanonicalDocument | None,
) -> _SpeakerIndex:
    normalized = _normalized_language(language)
    russian = normalized == "ru"
    allowed = _content_section_ids(document)
    ordered_analyses = _analyses_in_reading_order(analyses, document, allowed)
    user_by_key: dict[str, str] = {}
    short_name_by_key: dict[str, _ShortNameSpec] = {}
    source_names_sets: dict[str, set[str]] = {}
    deferred_shorts: list[tuple[str, str, set[str]]] = []
    note_deferred: list[tuple[str, str, set[str]]] = []
    household_surname_keys: set[str] = set()
    non_titled_surname_owners: dict[str, set[str]] = {}
    titled_surname_owners: dict[str, set[str]] = {}
    for concept in concepts:
        key = glossary_key(concept.canonical_source_text)
        if not key or key in user_by_key:
            continue
        chosen = concept.variant_for(normalized)
        if chosen is not None and chosen.status.is_user_decision and chosen.text.strip():
            chosen_text = chosen.text.strip()
            user_by_key[key] = chosen_text
            target_key = glossary_key(chosen_text)
            if target_key:
                user_by_key.setdefault(target_key, chosen_text)
            canonical_base = (
                concept.canonical_source_text.partition("(")[0].strip()
                or concept.canonical_source_text.strip()
            )
            base_key = glossary_key(canonical_base)
            if concept.type is ConceptType.PERSON:
                en_toks = _WORD_TOKEN_RE.findall(canonical_base)
                if len(en_toks) >= 2:
                    en_head = glossary_key(en_toks[0])
                    last_en = glossary_key(en_toks[-1])
                    is_en_titled = en_head in _SHORT_NAME_SKIP_PREFIXES or en_head in _RUSSIAN_TITLES
                    if en_head not in _KINSHIP_TITLES and last_en and last_en not in _SHORT_NAME_STOPWORDS:
                        (titled_surname_owners if is_en_titled else non_titled_surname_owners).setdefault(
                            last_en, set()
                        ).add(base_key)
                    if en_head in _HOUSEHOLD_TITLES and last_en and last_en not in _SHORT_NAME_STOPWORDS:
                        household_surname_keys.add(last_en)
                ru_base = chosen_text.partition("(")[0].strip() or chosen_text
                ru_toks = _WORD_TOKEN_RE.findall(ru_base)
                if len(ru_toks) >= 2:
                    ru_head = glossary_key(ru_toks[0])
                    last_ru = glossary_key(ru_toks[-1])
                    is_ru_titled = ru_head in _RUSSIAN_TITLES
                    if ru_head not in {"дядя", "тётя", "тетя"} and last_ru and last_ru not in _RUSSIAN_TITLES:
                        (titled_surname_owners if is_ru_titled else non_titled_surname_owners).setdefault(
                            last_ru, set()
                        ).add(base_key)
                    if ru_head in _HOUSEHOLD_TITLES and last_ru and last_ru not in _RUSSIAN_TITLES:
                        household_surname_keys.add(last_ru)
            if (
                "(" in concept.canonical_source_text
                and base_key
                and base_key != key
                and base_key.partition(" ")[0] not in _SHORT_NAME_SKIP_PREFIXES
            ):
                base_ru = chosen_text.partition("(")[0].strip() or chosen_text
                user_by_key.setdefault(base_key, base_ru)
            pair = _extract_short_name_pair(concept, ordered_analyses, language)
            names_for_concept = {canonical_base}
            lookup_keys = [key, base_key, target_key]
            if pair is not None:
                short_en, short_ru = pair
                names_for_concept.add(short_en)
                spec = _ShortNameSpec(canonical_base, short_en, short_ru)
                for spec_key in (key, base_key, target_key):
                    if spec_key:
                        short_name_by_key.setdefault(spec_key, spec)
                short_key = glossary_key(short_en)
                if short_key:
                    deferred_shorts.append((short_key, short_ru, names_for_concept))
                short_ru_key = glossary_key(short_ru)
                if short_ru_key:
                    deferred_shorts.append((short_ru_key, short_ru, names_for_concept))
            for note_en, note_ru in _extract_note_name_pairs(concept, language):
                note_en_key = glossary_key(note_en)
                if note_en_key:
                    note_deferred.append((note_en_key, note_ru, {note_en}))
                note_ru_key = glossary_key(note_ru)
                if note_ru_key:
                    note_deferred.append((note_ru_key, note_ru, {note_en}))
            for lookup_key in lookup_keys:
                if lookup_key:
                    source_names_sets.setdefault(lookup_key, set()).update(names_for_concept)
    shared_surnames = {
        tok
        for tok in (non_titled_surname_owners.keys() | titled_surname_owners.keys())
        if len(non_titled_surname_owners.get(tok, ())) > 1 or len(titled_surname_owners.get(tok, ())) > 1
    }
    for spec_key in [k for k, spec in short_name_by_key.items() if glossary_key(spec.short_en) in shared_surnames]:
        short_name_by_key.pop(spec_key, None)
    for deferred_key, deferred_ru, deferred_names in deferred_shorts:
        if " " not in deferred_key and deferred_key in shared_surnames:
            continue
        if deferred_key not in user_by_key:
            user_by_key[deferred_key] = deferred_ru
            source_names_sets.setdefault(deferred_key, set()).update(deferred_names)
    note_blocked_surnames = shared_surnames | household_surname_keys
    for deferred_key, deferred_ru, deferred_names in note_deferred:
        if " " not in deferred_key and deferred_key in note_blocked_surnames:
            continue
        if deferred_key not in user_by_key:
            user_by_key[deferred_key] = deferred_ru
            source_names_sets.setdefault(deferred_key, set()).update(deferred_names)
    candidate_by_key: dict[str, str] = {}
    for analysis in ordered_analyses:
        for candidate in analysis.glossary_candidates:
            if candidate.type is not ConceptType.PERSON:
                continue
            key = glossary_key(candidate.source_text)
            if not key or key in candidate_by_key:
                continue
            translation = candidate.suggested_translation.strip()
            if not translation:
                continue
            if russian and _CYRILLIC.search(translation) is None:
                continue
            candidate_by_key[key] = translation
            target_key = glossary_key(translation)
            if target_key:
                candidate_by_key.setdefault(target_key, translation)
            source_names_sets.setdefault(key, set()).add(candidate.source_text.strip())
            if target_key:
                source_names_sets.setdefault(target_key, set()).add(candidate.source_text.strip())

    _register_candidate_short_names(
        concepts,
        ordered_analyses,
        user_by_key=user_by_key,
        candidate_by_key=candidate_by_key,
        short_name_by_key=short_name_by_key,
        source_names_sets=source_names_sets,
        russian=russian,
        document=document,
    )

    section_orders: list[int] = []
    cumulative_counts: list[dict[str, int]] = []
    if document is not None and short_name_by_key:
        needed_names = sorted(
            {
                name
                for spec in short_name_by_key.values()
                for name in (spec.canonical_en, spec.short_en)
                if name
            }
        )
        patterns = {
            name: (
                re.compile(rf"(?<!\w){re.escape(name)}(?!\w|['’]s\b)")
                if len(name.split()) == 1
                else re.compile(
                    rf"(?<!\w){r'\s+'.join(re.escape(part) for part in name.split())}(?!\w)"
                )
            )
            for name in needed_names
        }
        running = {name: 0 for name in needed_names}
        is_non_story = getattr(
            document,
            "is_non_story_section",
            getattr(document, "is_front_matter", lambda _s: False),
        )
        for section in document.ordered_sections:
            if is_non_story(section) or section.is_notes_only:
                continue
            for block in section.ordered_blocks:
                if not block.text:
                    continue
                for name, pattern in patterns.items():
                    matches = pattern.findall(block.text)
                    if matches:
                        running[name] += len(matches)
            section_orders.append(section.order)
            cumulative_counts.append(dict(running))

    source_names_by_key = {
        lookup_key: tuple(sorted(names))
        for lookup_key, names in source_names_sets.items()
    }
    canonical_person_by_key, person_name_tokens = _build_person_registry(
        concepts,
        ordered_analyses,
        user_by_key=user_by_key,
        candidate_by_key=candidate_by_key,
        short_name_by_key=short_name_by_key,
        source_names_by_key=source_names_by_key,
    )
    return _SpeakerIndex(
        normalized,
        user_by_key,
        candidate_by_key,
        short_name_by_key,
        source_names_by_key,
        tuple(section_orders),
        tuple(cumulative_counts),
        canonical_person_by_key,
        person_name_tokens,
    )


def _build_person_registry(
    concepts: Sequence[TermConcept],
    ordered_analyses: Sequence[ChapterAnalysis],
    *,
    user_by_key: Mapping[str, str],
    candidate_by_key: Mapping[str, str],
    short_name_by_key: Mapping[str, _ShortNameSpec],
    source_names_by_key: Mapping[str, tuple[str, ...]],
) -> tuple[dict[str, str], tuple[tuple[str, str, tuple[str, ...]], ...]]:
    """Build canonical PERSON alias map and `(canon_key, canonical_source, tokens)` tuples."""
    raw_persons: list[str] = []
    seen_raw: set[str] = set()
    for concept in concepts:
        if concept.type is ConceptType.PERSON and concept.canonical_source_text.strip():
            raw = concept.canonical_source_text.strip()
            if raw not in seen_raw:
                seen_raw.add(raw)
                raw_persons.append(raw)
    for analysis in ordered_analyses:
        for candidate in analysis.glossary_candidates:
            if candidate.type is ConceptType.PERSON and candidate.source_text.strip():
                raw = candidate.source_text.strip()
                if raw not in seen_raw:
                    seen_raw.add(raw)
                    raw_persons.append(raw)

    non_titled_owners: dict[str, set[str]] = {}
    titled_owners: dict[str, set[str]] = {}
    base_by_key: dict[str, str] = {}
    for raw in raw_persons:
        canonical = raw.partition("(")[0].strip() or raw
        key = glossary_key(canonical)
        if not key:
            continue
        base_by_key.setdefault(key, canonical)
        words = _WORD_TOKEN_RE.findall(canonical)
        if len(words) < 2:
            continue
        first_key = glossary_key(words[0])
        is_titled = first_key in _SHORT_NAME_SKIP_PREFIXES or first_key in _RUSSIAN_TITLES
        for word in words:
            tok_key = glossary_key(word)
            if (
                len(tok_key) < 2
                or tok_key in _SHORT_NAME_STOPWORDS
                or tok_key in _RUSSIAN_TITLES
            ):
                continue
            if is_titled:
                titled_owners.setdefault(tok_key, set()).add(key)
            else:
                non_titled_owners.setdefault(tok_key, set()).add(key)

    short_to_canon: dict[str, str] = {}
    for spec in short_name_by_key.values():
        canon_k = glossary_key(spec.canonical_en)
        short_k = glossary_key(spec.short_en)
        if canon_k and short_k:
            short_to_canon.setdefault(short_k, canon_k)
        short_ru_k = glossary_key(spec.short_ru)
        if canon_k and short_ru_k:
            short_to_canon.setdefault(short_ru_k, canon_k)

    canonical_by_key: dict[str, str] = {}
    canon_source_by_key: dict[str, str] = {}
    tokens_by_canon: dict[str, set[str]] = {}

    for raw in raw_persons:
        canonical = raw.partition("(")[0].strip() or raw
        base_key = glossary_key(canonical)
        if not base_key:
            continue
        words = _WORD_TOKEN_RE.findall(canonical)
        canon_key = base_key
        if len(words) == 1:
            if base_key in short_to_canon:
                canon_key = short_to_canon[base_key]
            elif (
                len(non_titled_owners.get(base_key, ())) == 1
                and len(titled_owners.get(base_key, ())) <= 1
            ):
                canon_key = next(iter(non_titled_owners[base_key]))
            elif (
                not non_titled_owners.get(base_key)
                and len(titled_owners.get(base_key, ())) == 1
            ):
                canon_key = next(iter(titled_owners[base_key]))

        canon_source_by_key.setdefault(canon_key, base_by_key.get(canon_key, canonical))
        token_set = tokens_by_canon.setdefault(canon_key, set())
        token_set.add(canonical)
        token_set.add(canon_source_by_key[canon_key])
        for variant in _name_variants(raw):
            token_set.add(variant)
            var_key = glossary_key(variant)
            if var_key:
                canonical_by_key.setdefault(var_key, canon_key)
                token_set.update(source_names_by_key.get(var_key, ()))
        canonical_by_key.setdefault(base_key, canon_key)
        canonical_by_key.setdefault(canon_key, canon_key)
        token_set.update(source_names_by_key.get(base_key, ()))
        token_set.update(source_names_by_key.get(canon_key, ()))

        spec = short_name_by_key.get(canon_key) or short_name_by_key.get(base_key)
        if spec is not None:
            token_set.add(spec.canonical_en)
            token_set.add(spec.short_en)
            for alias_text in (spec.canonical_en, spec.short_en, spec.short_ru):
                alias_k = glossary_key(alias_text)
                if alias_k:
                    canonical_by_key.setdefault(alias_k, canon_key)

        for lookup_k in (base_key, canon_key):
            tr = user_by_key.get(lookup_k) or candidate_by_key.get(lookup_k)
            if tr:
                tr_key = glossary_key(tr)
                if tr_key:
                    canonical_by_key.setdefault(tr_key, canon_key)

    for tok_key, owners in non_titled_owners.items():
        if len(owners) == 1 and len(titled_owners.get(tok_key, ())) <= 1:
            canonical_by_key.setdefault(tok_key, next(iter(owners)))
    for tok_key, owners in titled_owners.items():
        if len(owners) == 1 and not non_titled_owners.get(tok_key):
            canonical_by_key.setdefault(tok_key, next(iter(owners)))

    person_entries = tuple(
        (canon_key, canon_source_by_key[canon_key], tuple(sorted(tokens)))
        for canon_key, tokens in tokens_by_canon.items()
    )
    return canonical_by_key, person_entries


def _attributed_short_name(text: str, anchor: SourceAnchor, name: str) -> bool:
    if text[anchor.start:anchor.end] != anchor.quote:
        return False
    narrative = mask_dialogue_quotes(text)
    quotes = dialogue_quote_spans(text)
    pattern = re.compile(rf"(?<![\w'’‐‑-]){re.escape(name)}(?![\w'’‐‑-])")
    for match in pattern.finditer(narrative, anchor.start):
        if match.end() > anchor.end:
            break
        before = narrative[:match.start()]
        after = narrative[match.end():]
        following = re.match(r"\s+(?:[a-z]+ly\s+)?([a-z]+)\b", after, re.IGNORECASE)
        verb = following[1].casefold() if following else ""
        inflected = verb.endswith(("ed", "es")) or (verb.endswith("s") and not verb.endswith("ss"))
        if following and verb in _REMARK_VERBS and (inflected or verb in {"said", "told", "spat"}):
            verb_end = match.end() + following.end()
            if any(
                start >= verb_end and re.fullmatch(
                    r"(?:\s+(?:[a-z]+ly|to (?:himself|herself|themself|themselves)))?[ ,:\t\n]*",
                    text[verb_end:start],
                    re.IGNORECASE,
                )
                for start, _ in quotes
            ):
                return True
        previous = re.search(r"\b([A-Za-z]+)\s+$", before)
        if previous and previous[1].casefold() in _REMARK_VERBS:
            next_char = text[match.end():].lstrip()[:1]
            if next_char.isupper() or next_char.isdigit():
                continue
            for _, end in quotes:
                if end > previous.start():
                    break
                gap = text[end:previous.start()]
                if not re.fullmatch(r"[\s,–—]*", gap):
                    continue
                # The punctuation distinguishes a speech tag from a quoted title used as a subject.
                ending = text[max(0, end - 4):end - 1]
                if ending.endswith((",", "!", "?", "…", "...")) or re.search(r"[,–—]", gap):
                    return True
    return False


def _short_name_evidence(
    document: CanonicalDocument,
    analyses: Sequence[ChapterAnalysis],
    canonical_key: str,
    short_name: str,
) -> tuple[int, int] | None:
    sections = {section.id: section for section in document.ordered_sections}
    blocks = {
        block.id: (section.order, block.order, block.text)
        for section in sections.values()
        if not document.is_non_story_section(section) and not section.is_notes_only
        for block in section.ordered_blocks
    }
    evidence: list[tuple[int, int]] = []
    for analysis in analyses:
        for fact in _speaker_facts((analysis,)):
            if not fact.value or glossary_key(fact.value.partition("(")[0]) != canonical_key:
                continue
            anchors = (fact.subject_anchor, *fact.anchors)
            if any(anchor.block_id not in blocks for anchor in anchors):
                continue
            if any(_attributed_short_name(blocks[a.block_id][2], a, short_name) for a in fact.anchors):
                evidence.append(max(
                    (sections[analysis.section_id].order, -1),
                    max(blocks[a.block_id][:2] for a in anchors),
                ))
    return min(evidence, default=None)


def _register_candidate_short_names(
    concepts: Sequence[TermConcept],
    ordered_analyses: Sequence[ChapterAnalysis],
    *,
    user_by_key: Mapping[str, str],
    candidate_by_key: Mapping[str, str],
    short_name_by_key: dict[str, _ShortNameSpec],
    source_names_sets: dict[str, set[str]],
    russian: bool,
    document: CanonicalDocument | None,
) -> None:
    """Register non-colliding single-word short names for multi-word PERSON entries."""
    single_word_sources: dict[str, str] = {}
    multi_word_persons: dict[str, tuple[str, str]] = {}
    non_titled_owners: dict[str, set[str]] = {}
    titled_owners: dict[str, set[str]] = {}

    def _valid_target(text: str | None) -> bool:
        if not text or not text.strip():
            return False
        return not russian or _CYRILLIC.search(text) is not None

    def _record_person(raw_source: str) -> None:
        canonical = raw_source.partition("(")[0].strip() or raw_source.strip()
        if not canonical:
            return
        words = _WORD_TOKEN_RE.findall(canonical)
        if not words:
            return
        key = glossary_key(canonical)
        if not key:
            return
        if len(words) == 1:
            single_word_sources.setdefault(key, words[0])
            return
        first_key = glossary_key(words[0])
        is_titled = first_key in _SHORT_NAME_SKIP_PREFIXES or first_key in _RUSSIAN_TITLES
        for word in words:
            tok_key = glossary_key(word)
            if (
                len(tok_key) < 2
                or tok_key in _SHORT_NAME_STOPWORDS
                or tok_key in _RUSSIAN_TITLES
            ):
                continue
            if is_titled:
                titled_owners.setdefault(tok_key, set()).add(key)
            else:
                non_titled_owners.setdefault(tok_key, set()).add(key)
        if not is_titled and key not in multi_word_persons:
            target = user_by_key.get(key) or candidate_by_key.get(key)
            if _valid_target(target) and target is not None:
                multi_word_persons[key] = (canonical, target)

    for concept in concepts:
        if concept.type is ConceptType.PERSON:
            _record_person(concept.canonical_source_text)
    for analysis in ordered_analyses:
        for candidate in analysis.glossary_candidates:
            if candidate.type is ConceptType.PERSON:
                _record_person(candidate.source_text)

    if not multi_word_persons:
        return

    story_blocks: tuple[DocumentBlock, ...] | None = None

    def _get_story_blocks() -> tuple[DocumentBlock, ...]:
        nonlocal story_blocks
        if document is None:
            return ()
        if story_blocks is None:
            is_non_story = getattr(
                document,
                "is_non_story_section",
                getattr(document, "is_front_matter", lambda _s: False),
            )
            story_blocks = tuple(
                block
                for section in document.ordered_sections
                if not is_non_story(section) and not section.is_notes_only
                for block in section.ordered_blocks
                if block.text
            )
        return story_blocks

    def _doc_count(name: str) -> int:
        blocks = _get_story_blocks()
        if not blocks:
            return 0
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")
        return sum(len(pattern.findall(block.text)) for block in blocks)

    def _doc_non_possessive_count(word: str) -> int:
        blocks = _get_story_blocks()
        if not blocks:
            return 0
        pattern = re.compile(rf"(?<!\w){re.escape(word)}(?!\w|['’]s\b)")
        return sum(len(pattern.findall(block.text)) for block in blocks)

    def _doc_phrase_count(words_seq: Sequence[str]) -> int:
        blocks = _get_story_blocks()
        if not blocks or not words_seq:
            return 0
        pattern = re.compile(
            rf"(?<!\w){r'\s+'.join(re.escape(part) for part in words_seq)}(?!\w)"
        )
        return sum(len(pattern.findall(block.text)) for block in blocks)

    for canonical_key, (canonical_en, target_translation) in multi_word_persons.items():
        if canonical_key in short_name_by_key:
            continue
        target_key = glossary_key(target_translation)
        en_words = _WORD_TOKEN_RE.findall(canonical_en)
        matches: list[tuple[str, str]] = []
        seen_tokens: set[str] = set()
        for word in en_words:
            tok_key = glossary_key(word)
            if not tok_key or tok_key in seen_tokens:
                continue
            seen_tokens.add(tok_key)
            if not _is_valid_short_en(word, {canonical_key}):
                continue
            short_en = single_word_sources.get(tok_key)
            if short_en is None:
                continue
            if (
                len(non_titled_owners.get(tok_key, ())) > 1
                or len(titled_owners.get(tok_key, ())) > 1
            ):
                continue
            short_ru = user_by_key.get(tok_key) or candidate_by_key.get(tok_key)
            if not _valid_target(short_ru) or short_ru is None:
                continue
            if glossary_key(short_ru) == target_key:
                continue
            matches.append((short_en, short_ru))
        available_from = None
        if matches:
            if len(matches) == 1 or document is None:
                short_en, short_ru = matches[0]
            else:
                short_en, short_ru = max(
                    matches,
                    key=lambda item: (_doc_count(item[0]), -matches.index(item)),
                )
        else:
            # Synthesize a dominant first-name short form (e.g. `Thomas Blackwood` -> `Thomas` / `Томас`)
            # when no single-word candidate exists, the first name is unique across all PERSON entries,
            # and standalone non-possessive mentions dominate full-name mentions in story text.
            if document is None or len(en_words) < 2:
                continue
            first_en = en_words[0]
            first_en_key = glossary_key(first_en)
            if (
                not first_en_key
                or first_en_key in single_word_sources
                or not _is_valid_short_en(first_en, {canonical_key})
                or non_titled_owners.get(first_en_key) != {canonical_key}
                or bool(titled_owners.get(first_en_key))
            ):
                continue
            target_base = target_translation.partition("(")[0].strip() or target_translation
            ru_words = _WORD_TOKEN_RE.findall(target_base)
            if len(ru_words) < 2:
                continue
            first_ru = ru_words[0]
            first_ru_key = glossary_key(first_ru)
            if (
                len(first_ru) < 3
                or not first_ru_key
                or first_ru_key == target_key
                or first_ru_key in _RUSSIAN_TITLES
                or first_ru_key in _SHORT_NAME_SKIP_PREFIXES
                or not _valid_target(first_ru)
            ):
                continue
            canonical_count = _doc_phrase_count(en_words)
            standalone_first = max(0, _doc_non_possessive_count(first_en) - canonical_count)
            if standalone_first < 2 or standalone_first <= canonical_count:
                continue
            if first_en != first_en.lower() and _doc_count(first_en.lower()):
                available_from = _short_name_evidence(document, ordered_analyses, canonical_key, first_en)
                if available_from is None:
                    continue
            short_en, short_ru = first_en, first_ru
        spec = _ShortNameSpec(canonical_en, short_en, short_ru, available_from)
        for spec_key in (canonical_key, target_key):
            if spec_key:
                short_name_by_key.setdefault(spec_key, spec)
                source_names_sets.setdefault(spec_key, set()).add(short_en)


def _resolve_short_speaker_name(
    key: str,
    found: str,
    *,
    is_titled_value: bool,
    index: _SpeakerIndex,
    section_order: int | None,
    block_order: int | None,
) -> str:
    """Switch a non-titled person name to its dominant common short form when safe."""
    if not is_titled_value:
        spec = index.short_name_by_key.get(key)
        if spec is not None:
            if spec.available_from is not None and (
                section_order is None
                or (section_order, -1 if block_order is None else block_order) < spec.available_from
            ):
                return found
            counts = _counts_at(index, section_order)
            canonical_count = counts.get(spec.canonical_en, 0)
            short_count = counts.get(spec.short_en, 0)
            canonical_tokens = {
                glossary_key(tok) for tok in _WORD_TOKEN_RE.findall(spec.canonical_en)
            }
            if len(canonical_tokens) > 1 and glossary_key(spec.short_en) in canonical_tokens:
                short_count = max(0, short_count - canonical_count)
            if short_count > canonical_count:
                return spec.short_ru
    return found


def _speaker_name(
    value: str,
    concepts: Sequence[TermConcept],
    analyses: Sequence[ChapterAnalysis],
    language: str,
    *,
    document: CanonicalDocument | None = None,
    section_order: int | None = None,
    block_order: int | None = None,
    _index: _SpeakerIndex | None = None,
) -> str | None:
    """Russian (or other target) name for `value`, or none when it stays unresolved.

    Keys are the whole value, the text before `(`, and the text inside `(...)`.
    A user decision wins, then a person candidate from a content section (both
    switching to a non-spoiler dominant common short name for non-titled PERSON
    entries when `count(short_en) > count(canonical_en)` across sections
    `<= section_order`), then for Russian a title or kinship prefix plus the
    same lookup on the remainder. The English source is never returned on its own.
    """
    variants = _name_variants(value)
    if not variants:
        return None
    index = _index or _speaker_index(concepts, analyses, language, document)
    first_token = glossary_key(value).partition(" ")[0]
    is_titled_value = first_token in _SHORT_NAME_SKIP_PREFIXES or first_token in _RUSSIAN_TITLES
    for variant in variants:
        key = glossary_key(variant)
        found = index.user_by_key.get(key)
        if found is not None:
            return _resolve_short_speaker_name(
                key,
                found,
                is_titled_value=is_titled_value,
                index=index,
                section_order=section_order,
                block_order=block_order,
            )
    for variant in variants:
        key = glossary_key(variant)
        found = index.candidate_by_key.get(key)
        if found is not None:
            return _resolve_short_speaker_name(
                key,
                found,
                is_titled_value=is_titled_value,
                index=index,
                section_order=section_order,
                block_order=block_order,
            )
    if index.language == "ru":
        for variant in variants:
            found = _titled_name_from_index(variant, index)
            if found is not None:
                return found
    return None


def _strip_quoted_speech(text: str) -> str:
    """Strip quoted direct speech while preserving authorial narrative and plural possessives."""
    return strip_dialogue_quotes(text)


def _block_has_dialogue(text: str) -> bool:
    """Whether `text` contains quoted direct speech or opens with a dialogue dash."""
    if has_dialogue_quotes(text):
        return True
    stripped = text.lstrip()
    return bool(stripped) and _is_dialogue_opener(stripped, 0, len(stripped))


def _is_short_unattributed_dialogue(text: str) -> bool:
    """Whether `text` is a short (<= 12 words) direct-speech line without narrative attribution."""
    words = _WORD_TOKEN_RE.findall(text)
    if not words or len(words) > _ROLL_CALL_MAX_WORDS:
        return False
    if has_dialogue_quotes(text):
        return not _WORD_TOKEN_RE.findall(_strip_quoted_speech(text))
    stripped = text.lstrip()
    if stripped and _is_dialogue_opener(stripped, 0, len(stripped)):
        return not _speech_verb_in(stripped, 0, len(stripped))
    return False


def _narrative_sentence_count(text: str) -> int:
    """Count sentences in pure narrative text while ignoring common English abbreviations."""
    count = 0
    limit = len(text)
    index = 0
    while index < limit:
        if text[index] in ".!?…" and _ends_sentence(text, index, limit):
            count += 1
            while index + 1 < limit and text[index + 1] in ".!?…":
                index += 1
        index += 1
    if count == 0 and _WORD_TOKEN_RE.search(text) is not None:
        return 1
    return count


def _explicit_speakers_in_text(
    text: str,
    *,
    concepts: Sequence[TermConcept],
    analyses: Sequence[ChapterAnalysis],
    language: str,
    document: CanonicalDocument,
    section_order: int,
    block_order: int,
    speaker_index: _SpeakerIndex | None,
) -> set[str]:
    """Extract uniquely named explicit speaker display names from a dialogue block's narrative."""
    if speaker_index is None or not speaker_index.person_name_tokens:
        return set()
    narrative = _strip_quoted_speech(text).strip()
    if not narrative:
        lowered = text.casefold()
        if not any(
            marker in lowered
            for marker in ("my name", "call me", "i'm", "i’m", "i am", "introduced")
        ):
            return set()
    resolved: set[str] = set()
    for _canon_key, canonical_source, tokens in speaker_index.person_name_tokens:
        if not _part_explicitly_names_speaker(text, tokens, canonical_source):
            continue
        display = _speaker_name(
            canonical_source,
            concepts,
            analyses,
            language,
            document=document,
            section_order=section_order,
            block_order=block_order,
            _index=speaker_index,
        )
        if display is not None:
            resolved.add(display)
    return resolved


def _extract_quoted_segments(text: str) -> list[str]:
    """Extract interior text of top-level quoted dialogue segments from `text`."""
    segments: list[str] = []
    limit = len(text)
    index = 0
    while index < limit:
        char = text[index]
        if char in _OPEN_QUOTES:
            close = _matching_close(text, index, limit)
            if close is None:
                segments.append(text[index + 1 :].strip())
                break
            segments.append(text[index + 1 : close].strip())
            index = close + 1
            continue
        index += 1
    if not segments:
        stripped = text.lstrip()
        if stripped and _is_dialogue_opener(stripped, 0, len(stripped)):
            body = stripped.lstrip("—–-").strip()
            body = body.split(" — ", 1)[0].strip()
            if body:
                segments.append(body)
    return segments


def _extract_vocative_names(text: str) -> tuple[str, ...]:
    """Extract candidate addressee names from vocative positions inside dialogue."""
    found: list[str] = []
    seen: set[str] = set()
    for segment in _extract_quoted_segments(text):
        if not segment:
            continue
        for pattern in (_TRAILING_VOCATIVE_RE, _INLINE_TRAILING_VOCATIVE_RE, _LEADING_VOCATIVE_RE):
            for match in pattern.finditer(segment):
                candidate = match.group(1).strip()
                first_word = candidate.split()[0].rstrip(".").casefold()
                if first_word in _SENTENCE_START_NON_NAMES:
                    continue
                key = glossary_key(candidate)
                if key and key not in seen:
                    seen.add(key)
                    found.append(candidate)
    return tuple(found)


def _dialogue_addresses_speaker(
    text: str,
    *,
    current_speaker: str,
    target_speakers: set[str],
    concepts: Sequence[TermConcept],
    analyses: Sequence[ChapterAnalysis],
    language: str,
    document: CanonicalDocument,
    section_order: int,
    block_order: int,
    speaker_index: _SpeakerIndex | None,
) -> bool:
    """Whether dialogue in `text` directly addresses one of `target_speakers` (and not `current_speaker`)."""
    if not target_speakers:
        return False
    vocatives = _extract_vocative_names(text)
    if not vocatives:
        return False
    current_canon = _canonical_speaker_key(current_speaker, speaker_index)
    target_canons = {
        _canonical_speaker_key(name, speaker_index)
        for name in target_speakers
        if name
    }
    target_canons.discard("")
    target_canons.discard(current_canon)
    for voc_name in vocatives:
        resolved = _speaker_name(
            voc_name,
            concepts,
            analyses,
            language,
            document=document,
            section_order=section_order,
            block_order=block_order,
            _index=speaker_index,
        )
        if resolved is None and speaker_index is not None:
            canon_key = speaker_index.canonical_person_by_key.get(glossary_key(voc_name))
            if canon_key is not None:
                resolved = _speaker_name(
                    canon_key,
                    concepts,
                    analyses,
                    language,
                    document=document,
                    section_order=section_order,
                    block_order=block_order,
                    _index=speaker_index,
                )
        if resolved is not None and resolved != current_speaker and resolved in target_speakers:
            return True
        if speaker_index is not None:
            voc_canon = _canonical_speaker_key(voc_name, speaker_index)
            if voc_canon and voc_canon != current_canon and voc_canon in target_canons:
                return True
    return False


def _speaker_turn_name(value: str, index: _SpeakerIndex | None) -> str:
    """Use the full display name to track a turn when an evidenced alias becomes available."""
    if index is None:
        return value
    key = glossary_key(value)
    if key in index.user_by_key or key in index.candidate_by_key:
        return value
    canonical_key = _canonical_speaker_key(value, index)
    spec = index.short_name_by_key.get(canonical_key)
    if spec is None or spec.available_from is None or value != spec.short_ru:
        return value
    if any(other.short_ru == value and other.canonical_en != spec.canonical_en for other in index.short_name_by_key.values()):
        return value
    return index.user_by_key.get(canonical_key) or index.candidate_by_key.get(canonical_key) or value


@dataclass(slots=True)
class SpeakerTurnTracker:
    """Track dialogue turns in a section to suppress same-speaker and alternating roll-call labels."""

    last_speaker: str | None = None
    pair: tuple[str, str] | None = None
    pair_turns: int = 0
    narrative_sentences: int = 0

    def reset(self) -> None:
        self.last_speaker = None
        self.pair = None
        self.pair_turns = 0
        self.narrative_sentences = 0

    def process_block(
        self,
        block: DocumentBlock,
        speakers: dict[tuple[int, int], str | tuple[str, ...]],
        *,
        block_all_facts: Sequence[ContextFact],
        concepts: Sequence[TermConcept],
        analyses: Sequence[ChapterAnalysis],
        language: str,
        document: CanonicalDocument,
        section_order: int,
        speaker_index: _SpeakerIndex | None,
    ) -> dict[tuple[int, int], str | tuple[str, ...]]:
        """Suppress repeated labels on consecutive same-speaker or alternating 2-speaker short turns."""
        if speakers:
            self.narrative_sentences = 0
            unique_values = set(speakers.values())
            sole = next(iter(unique_values)) if len(unique_values) == 1 else None
            if not isinstance(sole, str):
                self.reset()
                return speakers
            name = _speaker_turn_name(sole, speaker_index)
            vocative_matches_other = False
            if self.pair is not None and name in self.pair:
                other_in_pair = self.pair[1] if self.pair[0] == name else self.pair[0]
                target_speakers = {
                    speaker
                    for speaker in (self.last_speaker, other_in_pair)
                    if speaker is not None and speaker != name
                }
                vocative_matches_other = _dialogue_addresses_speaker(
                    block.text,
                    current_speaker=name,
                    target_speakers=target_speakers,
                    concepts=concepts,
                    analyses=analyses,
                    language=language,
                    document=document,
                    section_order=section_order,
                    block_order=block.order,
                    speaker_index=speaker_index,
                )
            if not _is_short_unattributed_dialogue(block.text):
                self.last_speaker = name
                self.pair = None
                self.pair_turns = 0
                return {} if vocative_matches_other else speakers
            if name == self.last_speaker:
                self.pair = None
                self.pair_turns = 1
                return {}
            if self.pair is not None and name in self.pair:
                self.pair_turns += 1
                self.last_speaker = name
                if self.pair_turns >= 4 or vocative_matches_other:
                    return {}
                return speakers
            if self.last_speaker is not None and self.pair_turns == 1:
                self.pair = (self.last_speaker, name)
                self.pair_turns = 2
                self.last_speaker = name
                return speakers
            self.pair = None
            self.pair_turns = 1
            self.last_speaker = name
            return speakers

        if _block_has_dialogue(block.text):
            self.narrative_sentences = 0
            resolved_names: set[str] = set()
            if block_all_facts:
                resolved_names = {
                    name
                    for fact in block_all_facts
                    if isinstance(fact.value, str)
                    and (
                        name := _speaker_name(
                            fact.value,
                            concepts,
                            analyses,
                            language,
                            document=document,
                            section_order=section_order,
                            block_order=block.order,
                            _index=speaker_index,
                        )
                    )
                    is not None
                }
            if not resolved_names:
                resolved_names = _explicit_speakers_in_text(
                    block.text,
                    concepts=concepts,
                    analyses=analyses,
                    language=language,
                    document=document,
                    section_order=section_order,
                    block_order=block.order,
                    speaker_index=speaker_index,
                )
            if len(resolved_names) == 1:
                only_speaker = _speaker_turn_name(next(iter(resolved_names)), speaker_index)
                if only_speaker == self.last_speaker or _strip_quoted_speech(block.text).strip():
                    self.last_speaker = only_speaker
                    self.pair = None
                    self.pair_turns = 0
                    return speakers
            self.reset()
            return speakers

        self.narrative_sentences += _narrative_sentence_count(block.text)
        if self.narrative_sentences > _SPEAKER_RESET_NARRATIVE_SENTENCES:
            self.reset()
        return speakers


def _part_self_identifies_speaker(
    part_text: str,
    speaker_tokens: Sequence[str],
) -> bool:
    """Whether `part_text` explicitly introduces the speaker by a non-generic name token."""
    if not part_text or not speaker_tokens:
        return False
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in speaker_tokens:
        for token in _WORD_TOKEN_RE.findall(raw):
            folded = token.casefold()
            if len(folded) < 2 or folded in _SELF_ID_STOPWORDS or folded in seen:
                continue
            seen.add(folded)
            tokens.append(token)
    for tok in tokens:
        escaped = re.escape(tok)
        pattern = re.compile(
            rf"\b(?:my\s+name(?:'s|’s|\s+is)|i(?:'m|’m|\s+am)|call\s+me)\s+{escaped}\b"
            rf"|\bintroduced\s+(?:myself|meself)\b.{{0,25}}\b{escaped}\b",
            re.IGNORECASE | re.DOTALL,
        )
        if pattern.search(part_text) is not None:
            return True
    return False


def _part_explicitly_names_speaker(
    part_text: str,
    speaker_tokens: Sequence[str],
    fact_value: str | None = None,
) -> bool:
    """Whether `part_text` already names the speaker as a subject in narrative or self-intro.

    Protects against shared surnames with another title/first name (`Mr Dursley` !=
    `Petunia Dursley`), possessive forms (`Harry’s aunt`), prepositional objects
    (`looking at Dudley`), and plural possessives inside quoted speech (`Dursleys’`).
    """
    if not part_text:
        return False
    raw_names = list(dict.fromkeys(
        name for name in (*(speaker_tokens or ()), fact_value or "") if name and name.strip()
    ))
    if not raw_names:
        return False
    if _part_self_identifies_speaker(part_text, raw_names):
        return True
    narrative = _strip_quoted_speech(part_text)
    if not narrative.strip():
        return False

    own_titles: set[str] = set()
    own_tokens: set[str] = set()
    full_phrases: list[tuple[str, ...]] = []
    seen_phrases: set[tuple[str, ...]] = set()
    non_surname_tokens: set[str] = set()
    surname_candidates: set[str] = set()
    token_casing: dict[str, str] = {}

    for raw in raw_names:
        # Strip parenthetical notes like "Vernon Dursley (Uncle Vernon)" into separate variants.
        for variant in _name_variants(raw):
            words = _WORD_TOKEN_RE.findall(variant)
            if not words:
                continue
            folded_words = [w.casefold() for w in words]
            for word, folded in zip(words, folded_words, strict=True):
                if folded in _SHORT_NAME_SKIP_PREFIXES:
                    own_titles.add(folded)
                if len(folded) >= 2 and folded not in _SELF_ID_STOPWORDS:
                    own_tokens.add(folded)
                    token_casing.setdefault(folded, word)
            if len(words) >= 2:
                phrase_key = tuple(folded_words)
                if phrase_key not in seen_phrases:
                    seen_phrases.add(phrase_key)
                    full_phrases.append(tuple(words))
                # Trailing token of a multi-word name is a surname candidate unless also seen standalone/first.
                for w_idx, folded in enumerate(folded_words):
                    if len(folded) < 2 or folded in _SELF_ID_STOPWORDS or folded in _SHORT_NAME_SKIP_PREFIXES:
                        continue
                    if w_idx == len(folded_words) - 1:
                        surname_candidates.add(folded)
                    else:
                        non_surname_tokens.add(folded)
            else:
                folded = folded_words[0]
                if len(folded) >= 2 and folded not in _SELF_ID_STOPWORDS and folded not in _SHORT_NAME_SKIP_PREFIXES:
                    non_surname_tokens.add(folded)

    # 1. Check multi-word phrases (e.g. "Mr Dursley", "Petunia Dursley", "Uncle Vernon").
    for phrase in full_phrases:
        parts_re = []
        for idx, word in enumerate(phrase):
            escaped = re.escape(word)
            if idx < len(phrase) - 1 and word.casefold() in _SHORT_NAME_SKIP_PREFIXES:
                parts_re.append(rf"{escaped}\.?")
            else:
                parts_re.append(escaped)
        pattern = re.compile(rf"(?<!\w){r'\s+'.join(parts_re)}(?!\w)", re.IGNORECASE)
        for match in pattern.finditer(narrative):
            if _POSSESSIVE_AFTER_NAME_RE.match(narrative[match.end() :]) is not None:
                continue
            if _PREPOSITION_BEFORE_NAME_RE.search(narrative[: match.start()]) is not None:
                continue
            return True

    # 2. Check individual non-generic name tokens with surname/title/possessive/preposition guards.
    for folded, display_tok in token_casing.items():
        if folded in _SHORT_NAME_SKIP_PREFIXES:
            continue
        is_surname_only = folded in surname_candidates and folded not in non_surname_tokens
        pattern = re.compile(rf"(?<!\w){re.escape(display_tok)}(?!\w)", re.IGNORECASE)
        for match in pattern.finditer(narrative):
            if _POSSESSIVE_AFTER_NAME_RE.match(narrative[match.end() :]) is not None:
                continue
            prefix = narrative[: match.start()]
            prev_match = _PRECEDING_WORD_RE.search(prefix)
            if prev_match is not None:
                prev_word = prev_match.group(1)
                prev_folded = prev_word.casefold()
                if prev_folded in _SHORT_NAME_SKIP_PREFIXES:
                    if prev_folded not in own_titles:
                        continue
                    if _PREPOSITION_BEFORE_NAME_RE.search(narrative[: prev_match.start()]) is not None:
                        continue
                elif (
                    is_surname_only
                    and prev_word[0].isupper()
                    and prev_folded not in _SENTENCE_START_NON_NAMES
                    and prev_folded not in own_tokens
                ):
                    continue
            if _PREPOSITION_BEFORE_NAME_RE.search(prefix) is not None:
                continue
            return True
    return False


def _speaker_tokens_for_fact(value: str, index: _SpeakerIndex) -> tuple[str, ...]:
    """Candidate name strings from `fact.value`, matched canonical names, and short names."""
    raw_names: list[str] = [value]
    for variant in _name_variants(value):
        raw_names.extend(index.source_names_by_key.get(glossary_key(variant), ()))
    return tuple(dict.fromkeys(name for name in raw_names if name and name.strip()))


def _first_mention_pos(text: str, patterns: Sequence[re.Pattern[str]]) -> int | None:
    best: int | None = None
    for pattern in patterns:
        match = pattern.search(text)
        if match is not None and (best is None or match.start() < best):
            best = match.start()
    return best


def _joint_mention_patterns(
    raw_names: Sequence[str],
    shared_tokens: frozenset[str],
) -> tuple[tuple[re.Pattern[str], ...], tuple[re.Pattern[str], ...]]:
    full_patterns: list[re.Pattern[str]] = []
    distinct_patterns: list[re.Pattern[str]] = []
    fallback_patterns: list[re.Pattern[str]] = []
    seen_full: set[str] = set()
    seen_tokens: set[str] = set()
    for raw in raw_names:
        parts = _WORD_TOKEN_RE.findall(raw)
        if not parts:
            continue
        if len(parts) >= 2:
            full_key = " ".join(p.casefold() for p in parts)
            if full_key not in seen_full:
                seen_full.add(full_key)
                full_patterns.append(
                    re.compile(
                        rf"(?<!\w){r'\s+'.join(re.escape(p) for p in parts)}(?!\w)",
                        re.IGNORECASE,
                    )
                )
        for token in parts:
            folded = token.casefold()
            if (
                len(folded) < 2
                or folded in _SELF_ID_STOPWORDS
                or folded in _SHORT_NAME_SKIP_PREFIXES
                or folded in seen_tokens
            ):
                continue
            seen_tokens.add(folded)
            pattern = re.compile(rf"(?<!\w){re.escape(token)}(?!\w)", re.IGNORECASE)
            if folded not in shared_tokens:
                distinct_patterns.append(pattern)
            else:
                fallback_patterns.append(pattern)
    return tuple(full_patterns + distinct_patterns), tuple(fallback_patterns)


def _sort_joint_speakers(
    entries: Sequence[tuple[str, tuple[str, ...]]],
    block: DocumentBlock,
    document: CanonicalDocument | None,
    section_order: int | None,
) -> list[tuple[str, tuple[str, ...]]]:
    """Deterministically order joint speakers by first mention in block/chapter/book, then casefold."""
    token_owner_counts: dict[str, int] = {}
    for _, raw_names in entries:
        owned: set[str] = set()
        for raw in raw_names:
            for token in _WORD_TOKEN_RE.findall(raw):
                folded = token.casefold()
                if len(folded) >= 2 and folded not in _SELF_ID_STOPWORDS and folded not in _SHORT_NAME_SKIP_PREFIXES:
                    owned.add(folded)
        for tok in owned:
            token_owner_counts[tok] = token_owner_counts.get(tok, 0) + 1
    shared_tokens = frozenset(tok for tok, count in token_owner_counts.items() if count > 1)

    current_section = None
    earlier_sections = []
    if document is not None:
        for sec in document.ordered_sections:
            if section_order is not None and sec.order == section_order:
                current_section = sec
                break
            if any(b.id == block.id for b in sec.ordered_blocks):
                current_section = sec
                break
        if current_section is not None:
            is_non_story = getattr(
                document,
                "is_non_story_section",
                getattr(document, "is_front_matter", lambda _s: False),
            )
            earlier_sections = [
                sec
                for sec in document.ordered_sections
                if sec.order < current_section.order
                and not is_non_story(sec)
                and not sec.is_notes_only
            ]

    def first_in_blocks(
        blocks_seq: Sequence[DocumentBlock],
        patterns: Sequence[re.Pattern[str]],
    ) -> tuple[int, int] | None:
        if not patterns:
            return None
        for b_idx, b in enumerate(blocks_seq):
            if not b.text:
                continue
            pos = _first_mention_pos(b.text, patterns)
            if pos is not None:
                return (b_idx, pos)
        return None

    def sort_key(item: tuple[str, tuple[str, ...]]) -> tuple[int, int, int, int, str]:
        display_name, raw_names = item
        primary, secondary = _joint_mention_patterns(raw_names, shared_tokens)
        folded_name = display_name.casefold()

        # Tier 0: mentioned directly in this block.
        for pats in (primary, secondary):
            pos = _first_mention_pos(block.text, pats) if pats else None
            if pos is not None:
                return (0, 0, 0, pos, folded_name)

        # Tier 1: mentioned in the current chapter.
        if current_section is not None:
            for pats in (primary, secondary):
                found = first_in_blocks(current_section.ordered_blocks, pats)
                if found is not None:
                    return (1, 0, found[0], found[1], folded_name)

        # Tier 2: mentioned in earlier content chapters.
        if earlier_sections:
            for pats in (primary, secondary):
                if not pats:
                    continue
                for sec in earlier_sections:
                    found = first_in_blocks(sec.ordered_blocks, pats)
                    if found is not None:
                        return (2, sec.order, found[0], found[1], folded_name)

        return (3, 0, 0, 0, folded_name)

    return sorted(entries, key=sort_key)


def _is_forward_only_speaker_fact(
    fact: ContextFact,
    positions: Mapping[str, tuple[int, int]] | None,
) -> bool:
    """True when `fact.anchors` is non-empty and every anchor lies strictly after `subject_anchor`."""
    if not positions or not fact.anchors:
        return False
    subject_pos = positions.get(fact.subject_anchor.block_id)
    if subject_pos is None:
        return False
    anchor_positions = [
        positions[anchor.block_id]
        for anchor in fact.anchors
        if anchor.block_id in positions
    ]
    if not anchor_positions:
        return False
    return min(anchor_positions) > subject_pos


def _speakers_for_block(
    block: DocumentBlock,
    facts: Sequence[ContextFact],
    concepts: Sequence[TermConcept],
    analyses: Sequence[ChapterAnalysis],
    language: str,
    treatments: Sequence[BlockTreatment | None],
    result: BlockProcessingResult | None = None,
    *,
    document: CanonicalDocument | None = None,
    section_order: int | None = None,
    _index: _SpeakerIndex | None = None,
    block_positions: Mapping[str, tuple[int, int]] | None = None,
) -> dict[tuple[int, int], str | tuple[str, ...]]:
    """Inferred subject anchors whose shown part opens the line or continues its quote.

    Parts follow `compose_parts`, including the single unit used when a whole-block
    translation replaces those parts. Secondary anchors are ignored. A part that
    starts as narrative, with a quote only later, is absent. Parts where the speaker
    explicitly introduces themselves are skipped. Forward-only speaker facts whose
    evidence anchors all appear strictly after `subject_anchor` are suppressed to
    prevent spoilers. Joint speaker facts sharing the same `subject_anchor` become
    a deterministically ordered tuple of names; non-joint facts keep the first
    resolved name on a repeated part without merging.
    """
    positions = (
        block_positions
        if block_positions is not None
        else (_block_positions(document) if document is not None else None)
    )
    block_facts = [
        fact
        for fact in facts
        if fact.certainty in _UNIT_SPEAKER_CERTAINTY
        and isinstance(fact.value, str)
        and fact.subject_anchor.block_id == block.id
        and not _is_forward_only_speaker_fact(fact, positions)
    ]
    if not block_facts:
        return {}
    explicit_facts = [
        fact
        for fact in facts
        if fact.certainty == "explicit"
        and isinstance(fact.value, str)
        and fact.subject_anchor.block_id == block.id
    ]
    index = _index or _speaker_index(concepts, analyses, language, document)
    parts = _shown_parts(block, treatments, result)
    explicit_parts = {
        (part.start, part.end)
        for fact in explicit_facts
        for part in parts
        if _part_shows_speaker(block.text, part, fact.subject_anchor.start)
    }
    grouped_facts: dict[SourceAnchor, list[ContextFact]] = {}
    for fact in block_facts:
        grouped_facts.setdefault(fact.subject_anchor, []).append(fact)

    speakers: dict[tuple[int, int], str | tuple[str, ...]] = {}
    for anchor, group in grouped_facts.items():
        if any(fact.joint for fact in group):
            resolved_by_name: dict[str, list[str]] = {}
            for fact in group:
                if fact.value is None:
                    continue
                name = _speaker_name(
                    fact.value,
                    concepts,
                    analyses,
                    language,
                    document=document,
                    section_order=section_order,
                    block_order=block.order,
                    _index=index,
                )
                if name is None:
                    continue
                tokens = _speaker_tokens_for_fact(fact.value, index)
                resolved_by_name.setdefault(name, []).extend(tokens)
            if not resolved_by_name:
                continue
            entries = [
                (name, tuple(dict.fromkeys(tokens)))
                for name, tokens in resolved_by_name.items()
            ]
            if len(entries) >= 2:
                entries = _sort_joint_speakers(entries, block, document, section_order)
            for part in parts:
                bounds = (part.start, part.end)
                if bounds in explicit_parts or not _part_shows_speaker(
                    block.text, part, anchor.start
                ):
                    continue
                part_text = block.text[part.start : part.end]
                all_named = all(
                    _part_explicitly_names_speaker(
                        part_text, tokens, tokens[0] if tokens else None
                    )
                    for _, tokens in entries
                )
                if not all_named:
                    if len(entries) >= 2:
                        speakers.setdefault(bounds, tuple(name for name, _ in entries))
                    elif len(entries) == 1:
                        speakers.setdefault(bounds, entries[0][0])
            continue

        for fact in group:
            if fact.value is None:
                continue
            name = _speaker_name(
                fact.value,
                concepts,
                analyses,
                language,
                document=document,
                section_order=section_order,
                block_order=block.order,
                _index=index,
            )
            if name is None:
                continue
            speaker_tokens = _speaker_tokens_for_fact(fact.value, index)
            for part in parts:
                bounds = (part.start, part.end)
                if (
                    bounds not in explicit_parts
                    and _part_shows_speaker(block.text, part, anchor.start)
                    and not _part_explicitly_names_speaker(
                        block.text[part.start : part.end], speaker_tokens, fact.value
                    )
                ):
                    speakers.setdefault(bounds, name)
    return speakers


def _name_variants(value: str) -> tuple[str, ...]:
    """Whole name, the part before parentheses, and the part inside them."""
    text = value.strip()
    if not text:
        return ()
    found = [text]
    if "(" in text and ")" in text:
        before, _, rest = text.partition("(")
        inside, _, _ = rest.partition(")")
        if before.strip():
            found.append(before.strip())
        if inside.strip():
            found.append(inside.strip())
    variants: list[str] = []
    seen: set[str] = set()
    for variant in found:
        key = glossary_key(variant)
        if not key or key in seen:
            continue
        seen.add(key)
        variants.append(variant)
    return tuple(variants)


def _user_translation(
    variant: str,
    concepts: Sequence[TermConcept],
    language: str,
) -> str | None:
    """Approved or locked variant for this key. A suggestion does not count."""
    key = glossary_key(variant)
    if not key:
        return None
    normalized = _normalized_language(language)
    for concept in concepts:
        chosen = concept.variant_for(normalized)
        if chosen is None or not chosen.status.is_user_decision or not chosen.text.strip():
            continue
        chosen_text = chosen.text.strip()
        if key in {glossary_key(concept.canonical_source_text), glossary_key(chosen_text)}:
            return chosen_text
    return None


def _candidate_translation(
    variant: str,
    analyses: Sequence[ChapterAnalysis],
    language: str,
    document: CanonicalDocument | None,
) -> str | None:
    """Person suggestion from a content section. Russian text must use Cyrillic."""
    key = glossary_key(variant)
    if not key:
        return None
    russian = _normalized_language(language) == "ru"
    allowed = _content_section_ids(document)
    for analysis in _analyses_in_reading_order(analyses, document, allowed):
        for candidate in analysis.glossary_candidates:
            if candidate.type is not ConceptType.PERSON:
                continue
            translation = candidate.suggested_translation.strip()
            if not translation:
                continue
            if russian and _CYRILLIC.search(translation) is None:
                continue
            if key in {glossary_key(candidate.source_text), glossary_key(translation)}:
                return translation
    return None


def _titled_name_from_index(variant: str, index: _SpeakerIndex) -> str | None:
    """Russian title or kinship word plus a resolved remainder. No English fallback."""
    if index.language != "ru":
        return None
    token, separator, rest = glossary_key(variant).partition(" ")
    title = _TITLE_TRANSLATIONS.get(token) or _RUSSIAN_TITLES.get(token)
    if not separator or title is None or not rest.strip():
        return None
    key = glossary_key(rest)
    translated = index.user_by_key.get(key) or index.candidate_by_key.get(key)
    if translated is None:
        return None
    return f"{title} {translated}"


def _titled_name(
    variant: str,
    concepts: Sequence[TermConcept],
    analyses: Sequence[ChapterAnalysis],
    language: str,
    document: CanonicalDocument | None,
) -> str | None:
    """Russian title or kinship word plus a resolved remainder. No English fallback."""
    return _titled_name_from_index(
        variant,
        _speaker_index(concepts, analyses, language, document),
    )


def _normalized_language(language: str) -> str:
    return language.strip().lower()


def _content_section_ids(document: CanonicalDocument | None) -> frozenset[str] | None:
    """Content section ids, or none when the document was not passed in."""
    if document is None:
        return None
    is_non_story = getattr(
        document,
        "is_non_story_section",
        getattr(document, "is_front_matter", lambda _s: False),
    )
    return frozenset(
        section.id
        for section in document.ordered_sections
        if not is_non_story(section) and not section.is_notes_only
    )


def _analyses_in_reading_order(
    analyses: Sequence[ChapterAnalysis],
    document: CanonicalDocument | None,
    allowed: frozenset[str] | None,
) -> tuple[ChapterAnalysis, ...]:
    """Content analyses in section order. Without a document, keep the given order."""
    if document is None:
        return tuple(analyses)
    grouped: dict[str, list[ChapterAnalysis]] = {}
    for analysis in analyses:
        if allowed is not None and analysis.section_id not in allowed:
            continue
        grouped.setdefault(analysis.section_id, []).append(analysis)
    ordered: list[ChapterAnalysis] = []
    for section in document.ordered_sections:
        ordered.extend(grouped.get(section.id, ()))
    return tuple(ordered)


def _shown_parts(
    block: DocumentBlock,
    treatments: Sequence[BlockTreatment | None],
    result: BlockProcessingResult | None,
) -> tuple[LayoutPart, ...]:
    """Parts `block_units` will build, so a collapsed translation is one part."""
    chosen = tuple(treatments)
    parts = compose_parts(block, chosen)
    if _whole_block_translation(result, chosen) is None:
        return parts
    spans = block.segment_spans
    return (
        LayoutPart(
            start=spans[0].start,
            end=spans[-1].end,
            treatment=BlockTreatment.TRANSLATE,
            segments=tuple(range(len(spans))),
        ),
    )


def _part_shows_speaker(text: str, part: LayoutPart, anchor_start: int) -> bool:
    """Whether `anchor_start` belongs to the dialogue that opens this part."""
    opening_end = _opening_speech_end(text, part.start, part.end)
    if opening_end is not None and part.start <= anchor_start < opening_end:
        return True
    continued = _continued_speech_bounds(text, part.start)
    if continued is None:
        return False
    start, end = continued
    return start <= anchor_start < end


def _opening_speech_end(text: str, part_start: int, part_end: int) -> int | None:
    """End of the opening replica and its remark, when the part starts with one."""
    open_at = _first_nonspace(text, part_start, part_end)
    if open_at is None or not _is_dialogue_opener(text, open_at, part_end):
        return None
    limit = len(text)
    if text[open_at] not in _OPEN_QUOTES:
        return _sentence_end(text, open_at, limit)
    close = _matching_close(text, open_at, limit)
    if close is None:
        return limit
    return _remark_end(text, close, limit)


def _continued_speech_bounds(text: str, part_start: int) -> tuple[int, int] | None:
    """Quote opened before this part and still open there, through its remark."""
    if part_start <= 0:
        return None
    open_at = _outer_unclosed_open(text, part_start)
    if open_at is None:
        return None
    close = _matching_close(text, open_at, len(text))
    if close is None:
        return (open_at, len(text))
    if close < part_start:
        return None
    return (open_at, _remark_end(text, close, len(text)))


def _is_apostrophe(text: str, index: int) -> bool:
    """Whether `’` at `index` is an apostrophe inside a replica rather than its closer."""
    if text[index] != "’":
        return False
    if index + 1 < len(text) and text[index + 1].isalnum():
        return True
    if index > 0 and text[index - 1].isalnum():
        return _WORD_FINAL_APOSTROPHE.match(text, index) is not None
    return False


def _outer_unclosed_open(text: str, limit: int | None = None) -> int | None:
    """Index of the outermost quote that `text[:limit]` does not close."""
    end = len(text) if limit is None else min(limit, len(text))
    stack: list[tuple[int, str]] = []
    for index in range(end):
        char = text[index]
        if char in _OPEN_QUOTES:
            if char == '"' and stack and stack[-1][1] == '"':
                stack.pop()
            else:
                stack.append((index, _OPEN_QUOTES[char]))
        elif stack and char == stack[-1][1]:
            if char == "’" and _is_apostrophe(text, index):
                continue
            stack.pop()
    if not stack:
        return None
    return stack[0][0]


def _matching_close(text: str, open_index: int, limit: int) -> int | None:
    """Index of the quote that closes the opener at `open_index`, inside `limit`."""
    opener = text[open_index]
    if opener not in _OPEN_QUOTES:
        return None
    stack = [_OPEN_QUOTES[opener]]
    for index in range(open_index + 1, limit):
        char = text[index]
        if char in _OPEN_QUOTES:
            if char == '"' and stack and stack[-1] == '"':
                stack.pop()
            else:
                stack.append(_OPEN_QUOTES[char])
        elif stack and char == stack[-1]:
            if char == "’" and _is_apostrophe(text, index):
                continue
            stack.pop()
        if not stack:
            return index
    return None


def _remark_end(text: str, close_index: int, limit: int) -> int:
    """End of the reporting clause after a closing quote, before the next sentence.

    A period before the closing quote ends the sentence. A comma before the
    closing quote always continues into the reporting clause. After `?!…—`, a
    capital right after the quote stays in the remark when the clause before the
    next quote has a speech verb (`Harry said`, `I gasped`, `Dudley yelled`).
    """
    if (
        close_index > 0
        and text[close_index - 1] == "."
        and not text[:close_index].endswith("...")
    ):
        return close_index + 1
    index = close_index + 1
    while index < limit and text[index].isspace():
        index += 1
    if index >= limit:
        return limit
    if text[index] in _OPEN_QUOTES:
        return close_index + 1
    sentence_end = _sentence_end(text, close_index + 1, limit)
    clause_end = _next_open_quote(text, index, sentence_end)
    if close_index > 0 and text[close_index - 1] == ",":
        return clause_end
    if text[index].isupper() and not _speech_verb_in(text, index, clause_end):
        return close_index + 1
    return clause_end


def _next_open_quote(text: str, start: int, end: int) -> int:
    for index in range(start, end):
        if text[index] in _OPEN_QUOTES:
            return index
    return end


def _speech_verb_in(text: str, start: int, end: int) -> bool:
    """Whether the sentence slice contains a finite speech verb."""
    return any(
        match.group(0).casefold() in _REMARK_VERBS
        for match in _REMARK_WORD.finditer(text, start, end)
    )


def _sentence_end(text: str, start: int, limit: int) -> int:
    """Exclusive end of the sentence containing `start`, capped at `limit`."""
    index = start
    while index < limit:
        if text[index] in ".!?" and _ends_sentence(text, index, limit):
            return index + 1
        index += 1
    return limit


def _ends_sentence(text: str, index: int, limit: int) -> bool:
    """A terminator that is not an abbreviation dot and is followed by a break."""
    if text[index] == "." and _abbreviation_dot(text, index):
        return False
    next_index = index + 1
    return next_index >= limit or text[next_index].isspace()


def _abbreviation_dot(text: str, index: int) -> bool:
    word_start = index
    while word_start > 0 and text[word_start - 1].isalpha():
        word_start -= 1
    return text[word_start:index].casefold() in _ABBREVIATIONS


def _first_nonspace(text: str, start: int, end: int) -> int | None:
    index = start
    while index < end and text[index].isspace():
        index += 1
    if index >= end:
        return None
    return index


def _is_dialogue_opener(text: str, index: int, end: int) -> bool:
    """Opening quote or a dialogue dash, not a hyphen glued to a word."""
    char = text[index]
    if char in _OPEN_QUOTES or char in "—–":
        return True
    return char == "-" and index + 1 < end and text[index + 1] in " —–"


def _hint_segment_index(
    block: DocumentBlock,
    result: BlockProcessingResult,
    hint: GlossaryHint,
    *,
    plan: ContentPlan | None = None,
    dropped_difficulty_ids: frozenset[str] = frozenset(),
) -> int | None:
    """Segment index containing `hint`, or None for whole-block or unmatched hints."""
    spans = block.segment_spans
    treatments = result.segment_treatments
    if not treatments or len(treatments) != len(spans):
        return None
    evidences = _evidences(result)
    known = {} if plan is None else {item.id: item for item in plan.difficulties}
    raw_ids = _ids_for(evidences, _hint_evidence_keys(hint, result.block_id))
    ids = tuple(item_id for item_id in raw_ids if item_id not in dropped_difficulty_ids)
    anchor_spans = _hint_anchor_spans(ids, known, result.block_id)
    preferred_spans = _preferred_hint_spans(block, result)
    marker_end = find_hint_marker_end(
        block.text,
        hint.original,
        anchor_spans=anchor_spans,
        preferred_spans=preferred_spans,
    )
    if marker_end is None:
        return None
    for index, span in enumerate(spans):
        if span.start < marker_end <= span.end:
            return index
    return None


def _hint_is_glossary_only(
    block: DocumentBlock,
    result: BlockProcessingResult,
    hint: GlossaryHint,
    *,
    requires_hints: bool,
    plan: ContentPlan | None = None,
    dropped_difficulty_ids: frozenset[str] = frozenset(),
) -> bool:
    """Whether `hint` serves an untranslated `GLOSSARY_ONLY` block or segment."""
    if not requires_hints:
        return False
    if result.treatment is BlockTreatment.GLOSSARY_ONLY and not result.segment_treatments:
        return True
    seg_index = _hint_segment_index(
        block,
        result,
        hint,
        plan=plan,
        dropped_difficulty_ids=dropped_difficulty_ids,
    )
    if seg_index is None:
        return True
    return result.segment_treatments[seg_index].requires_glossary_hints


def _glossary_only_bucket(
    block: DocumentBlock,
    result: BlockProcessingResult,
    hint: GlossaryHint,
    *,
    plan: ContentPlan | None = None,
    dropped_difficulty_ids: frozenset[str] = frozenset(),
) -> int | None:
    """Bucket key (`None` for whole block, segment index for mixed `GLOSSARY_ONLY` segments)."""
    if result.treatment is BlockTreatment.GLOSSARY_ONLY and not result.segment_treatments:
        return None
    treatments = result.segment_treatments
    if not treatments or len(treatments) != len(block.segment_spans):
        return None
    glossary_segments = [
        index for index, mode in enumerate(treatments) if mode.requires_glossary_hints
    ]
    if len(glossary_segments) == 1:
        return glossary_segments[0]
    return _hint_segment_index(
        block,
        result,
        hint,
        plan=plan,
        dropped_difficulty_ids=dropped_difficulty_ids,
    )


def _hint_is_protected_a1(
    hint: GlossaryHint,
    block_id: str,
    evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty],
    dropped_difficulty_ids: frozenset[str],
) -> bool:
    """True when an A1 hint carries a non-empty note or links to a non-`vocabulary` difficulty."""
    if hint.note and hint.note.strip():
        return True
    if not known:
        return False
    raw_ids = _ids_for(evidences, _hint_evidence_keys(hint, block_id))
    return any(
        item_id not in dropped_difficulty_ids
        and item_id in known
        and known[item_id].kind != "vocabulary"
        for item_id in raw_ids
    )


def _hint_has_secondary_a1_meaning(hint: GlossaryHint) -> bool:
    """True when a polysemous A1 word carries a non-primary contextual Russian gloss."""
    key = vocabulary_dedup_key(hint.original)
    if not key or " " in key:
        return False
    primary_roots = _A1_PRIMARY_TRANSLATION_ROOTS.get(key)
    primary_exact = _A1_PRIMARY_EXACT_WORDS.get(key, frozenset())
    if primary_roots is None and not primary_exact:
        return False
    cleaned = _strip_leading_headword(hint.translation, hint.original)
    words = _RU_WORD_RE.findall(cleaned.casefold().replace("ё", "е"))
    if not words:
        return False
    for word in words:
        if word in primary_exact:
            return False
        if primary_roots is not None and any(word.startswith(root) for root in primary_roots):
            return False
    return True


def _normalized_translation_senses(translation: str, original: str = "") -> frozenset[str]:
    """Normalized Russian gloss clauses used to detect meaning shifts across occurrences."""
    cleaned = _strip_leading_headword(translation, original) if original else translation.strip()
    if not cleaned:
        return frozenset()
    senses: set[str] = set()
    for part in re.split(r"[,;/]", cleaned):
        base = re.sub(r"\([^)]*\)", " ", part)
        norm = re.sub(r"\s+", " ", base.casefold().replace("ё", "е")).strip(" .!?;:«»\"'()—–-")
        if not norm:
            norm = re.sub(r"\s+", " ", part.casefold().replace("ё", "е")).strip(" .!?;:«»\"'()—–-")
        if norm:
            senses.add(norm)
    return frozenset(senses)


def _approved_proper_name_translations(
    concepts: Sequence[TermConcept], language: str
) -> Mapping[str, frozenset[str]]:
    """Map normalized approved proper-name keys to approved target-language translations."""
    norm_lang = _normalized_language(language)
    mapping: dict[str, set[str]] = {}
    for concept in concepts:
        if concept.type not in _GLOSSARY_PROPER_NAME_TYPES or not concept.status.is_user_decision:
            continue
        chosen = concept.variant_for(norm_lang)
        if chosen is None or not chosen.status.is_user_decision or not chosen.text.strip():
            continue
        canonical, tr = concept.canonical_source_text.strip(), chosen.text.strip()
        base_en, base_ru = canonical.partition("(")[0].strip(), tr.partition("(")[0].strip()
        pairs = [(canonical, tr)] + (
            [(base_en, base_ru)] if base_en and base_ru and ("(" in canonical or "(" in tr) else []
        )
        if concept.type is ConceptType.PERSON:
            pairs.extend(_person_token_pairs(base_en, base_ru, include_joined=True))
        for src, dst in pairs:
            if (key := glossary_key(src)) and dst.strip():
                mapping.setdefault(key, set()).add(dst.strip())
                if key.startswith("the ") and len(key) > 4:
                    mapping.setdefault(key[4:], set()).add(dst.strip())
    return {k: frozenset(v) for k, v in mapping.items()}


def _proper_name_ru_matches(expected_ru: str, actual_ru: str, *, allow_filler: bool = False) -> bool:
    """Exact/inflectional Russian proper-name match (rejecting common-noun prefix collisions)."""
    exp_words = _RU_WORD_RE.findall(expected_ru.casefold().replace("ё", "е"))
    act_words = _RU_WORD_RE.findall(actual_ru.casefold().replace("ё", "е"))
    if not exp_words or not act_words:
        return False
    if any(ch.isupper() for ch in expected_ru) and not any(ch.isupper() for ch in actual_ru):
        return False
    used: set[int] = set()
    for ew in exp_words:
        idx = next((i for i, aw in enumerate(act_words) if i not in used and ru_words_same_lexeme(ew, aw)), None)
        if idx is None:
            return False
        used.add(idx)
    extra = [aw for i, aw in enumerate(act_words) if i not in used]
    return not extra if not allow_filler else all(w in _TAUTOLOGY_FILLER_EXACT for w in extra)


def _matches_approved_proper_name(
    original: str, text: str, approved: Mapping[str, frozenset[str]] | None, *, as_note: bool = False
) -> bool:
    if not approved:
        return False
    cleaned = canonicalize_pronunciation_apostrophes(original).strip()
    if cleaned.casefold().endswith("'s") and len(cleaned) > 2:
        cleaned = cleaned[:-2].strip()
    elif cleaned.endswith("'") and len(cleaned) > 2 and cleaned[-2].isalpha():
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        return False
    parts = cleaned.split(None, 1)
    ru_title = _TITLE_TRANSLATIONS.get(glossary_key(parts[0].rstrip("."))) if len(parts) == 2 else None
    name_part = parts[1] if (ru_title is not None or (len(parts) == 2 and parts[0].casefold() in {"the", "a", "an"})) else cleaned
    if not any(ch.isupper() for ch in name_part):
        return False
    targets: list[str] = list(approved.get(glossary_key(cleaned), ()))
    if ru_title is not None:
        targets.extend(f"{ru_title} {tr}" for tr in approved.get(glossary_key(parts[1]), ()))
    if not targets:
        return False
    actual = extract_translation_gloss_text(text, original) if as_note else _strip_leading_headword(text, original).strip()
    return bool(actual) and any(_proper_name_ru_matches(target, actual, allow_filler=as_note) for target in targets)


_RU_ASPECT_PREFIXES: tuple[str, ...] = ("про", "по", "вз", "вс", "у", "с")
_RU_TWO_PREFIX_ASPECT_PREFIXES: tuple[str, ...] = ("про", "по", "вз", "вс")
_RU_REFL_ASPECT_PREFIXES: tuple[str, ...] = ("пере", "на")
_RU_VERB_ASPECT_ENDINGS: tuple[str, ...] = (
    "ывать", "ивать", "овать", "евать", "ывала", "ивала", "ывало", "ивало",
    "ывали", "ивали", "ывает", "ивает", "ывают", "ивают", "ывал", "ивал",
    "нуть", "нула", "нуло", "нули", "нул", "ать", "ять", "еть", "ить", "уть", "оть", "ыть",
    "ала", "яла", "ела", "ила", "ула", "ало", "яло", "ело", "ило", "уло",
    "али", "яли", "ели", "или", "ули", "ает", "яет", "еет", "ует",
    "ают", "яют", "еют", "уют", "чет", "чут", "ал", "ял", "ел", "ил", "ул",
)


def _ru_verb_stem_and_refl(word: str) -> tuple[str, bool] | None:
    """Return `(stem, is_reflexive)` strictly for confirmed Russian verb forms, else `None`."""
    norm = word.casefold().replace("ё", "е")
    is_refl = norm.endswith(("ся", "сь")) and len(norm) > 6
    if is_refl:
        norm = norm[:-2]
    stem = next((norm[: -len(e)] for e in _RU_VERB_ASPECT_ENDINGS if norm.endswith(e) and len(norm) - len(e) >= 4), None)
    return None if stem is None else (stem, is_refl)


def _ru_allowed_aspect_prefixes(is_refl: bool) -> tuple[str, ...]:
    return (*_RU_ASPECT_PREFIXES, *_RU_REFL_ASPECT_PREFIXES) if is_refl else _RU_ASPECT_PREFIXES


def _ru_words_aspect_related(left: str, right: str) -> bool:
    """True when two confirmed Russian verb forms belong to one narrow aspectual/reciprocal family."""
    va, vb = _ru_verb_stem_and_refl(left), _ru_verb_stem_and_refl(right)
    if va is None or vb is None:
        return False
    (sa, ra), (sb, rb) = va, vb
    if sa == sb:
        return True
    # Pairwise base-vs-prefixed check preserves root-initial `с-` (`смотреть`/`посмотреть`, `скрипеть`/`проскрипеть`).
    (short_s, _short_r), (long_s, long_r) = ((sa, ra), (sb, rb)) if len(sa) <= len(sb) else ((sb, rb), (sa, ra))
    if len(short_s) >= 4 and long_s.endswith(short_s):
        if long_s[: -len(short_s)] in _ru_allowed_aspect_prefixes(long_r):
            return True
    # Two prefixed forms sharing a >=4-char root (`прошептать` vs `перешёптываться`);
    # single-letter `с-`/`у-` are excluded here so `спросить`/`попросить` and `уступить`/`поступить` never collide.
    two_a = (*_RU_TWO_PREFIX_ASPECT_PREFIXES, *_RU_REFL_ASPECT_PREFIXES) if ra else _RU_TWO_PREFIX_ASPECT_PREFIXES
    two_b = (*_RU_TWO_PREFIX_ASPECT_PREFIXES, *_RU_REFL_ASPECT_PREFIXES) if rb else _RU_TWO_PREFIX_ASPECT_PREFIXES
    roots_a = {sa[len(p) :] for p in two_a if sa.startswith(p) and len(sa) - len(p) >= 4}
    roots_b = {sb[len(p) :] for p in two_b if sb.startswith(p) and len(sb) - len(p) >= 4}
    return bool(roots_a & roots_b)


def _ru_note_verb_words(text: str | None) -> frozenset[str]:
    """Confirmed Russian verb tokens extracted from a note/gloss for aspect-pair matching."""
    if not text or not text.strip():
        return frozenset()
    cleaned = _RU_CONTRAST_CLAUSE_RE.sub(" ", text).casefold().replace("ё", "е")
    return frozenset(
        w for w in _RU_WORD_RE.findall(cleaned)
        if len(w) >= 5 and w not in _RU_NOTE_SENSE_STOPWORDS and _ru_verb_stem_and_refl(w) is not None
    )


def _verbal_noun_pair(left: str, right: str) -> bool:
    for verb, noun in ((left, right), (right, left)):
        v = re.fullmatch(r"([а-яё]{3,})(?:ать|ять|ить|еть)", verb)
        n = re.fullmatch(r"([а-яё]{3,}?)(?:ание|ение|ние|ие|ка)", noun)
        if v and n and any(v[1] == prefix + n[1] for prefix in ("", "по", "про", "за", "пере", "вы")):
            return True
    return False


def _hint_senses_match(
    left: str, right: str, *, same_chapter: bool, gap: int, allow_aspect_pair: bool,
) -> bool:
    return _sense_clauses_match(left, right, allow_aspect_pair=same_chapter and allow_aspect_pair) or (
        same_chapter and gap <= _HINT_LOCAL_WINDOW_BLOCKS and _verbal_noun_pair(left, right)
    )


def _sense_clauses_match(left: str, right: str, *, allow_aspect_pair: bool = False) -> bool:
    nl = left.casefold().replace("ё", "е")
    nr = right.casefold().replace("ё", "е")
    if nl == nr:
        return True
    lw = [w for w in _RU_WORD_RE.findall(nl) if len(w) >= 3 and w not in _RU_NOTE_SENSE_STOPWORDS]
    rw = [w for w in _RU_WORD_RE.findall(nr) if len(w) >= 3 and w not in _RU_NOTE_SENSE_STOPWORDS]
    if not lw or not rw:
        return False
    short, long = (lw, rw) if len(lw) <= len(rw) else (rw, lw)
    used: set[int] = set()
    for sw in short:
        idx = next(
            (
                i for i, lw_tok in enumerate(long)
                if i not in used and (ru_words_same_lexeme(sw, lw_tok) or (allow_aspect_pair and _ru_words_aspect_related(sw, lw_tok)))
            ),
            None,
        )
        if idx is None:
            return False
        used.add(idx)
    return True


def _a1_pre_suppressed_indices(
    block: DocumentBlock,
    result: BlockProcessingResult,
    *,
    requires_hints: bool,
    evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty],
    dropped_difficulty_ids: frozenset[str],
    only_dropped_by_index: Mapping[int, bool],
    glossary_only_by_index: Mapping[int, bool],
    bucket_by_index: Mapping[int, int | None],
    chapter_num: int = 0,
    history: Mapping[str, _HintSeen] | None = None,
    is_a2: bool = True,
    approved_proper_names: Mapping[str, frozenset[str]] | None = None,
    suppressed_note_indices: frozenset[int] = frozenset(),
) -> set[int]:
    """Select unprotected trivial A1, late-chapter core A2, and approved proper-name pure glosses to drop."""
    droppable_a1: dict[int, bool] = {}
    no_rescue_fallback: set[int] = set()
    glossary_buckets: dict[int | None, list[int]] = {}
    pre_suppressed: set[int] = set()
    for index, hint in enumerate(result.glossary_hints):
        protected = _hint_is_protected_a1(
            hint, result.block_id, evidences, known, dropped_difficulty_ids
        ) or _hint_has_secondary_a1_meaning(hint)
        is_filler = is_a2 and is_pure_filler_interjection(hint.original) and not protected
        is_droppable = is_filler or (is_a2 and is_trivial_a1_hint(hint.original) and not protected)
        if is_filler:
            no_rescue_fallback.add(index)
        if is_a2 and not is_droppable and chapter_num >= _LATE_CHAPTER_CORE_A2_START and not protected:
            key = vocabulary_dedup_key(hint.original)
            if bool(key) and " " not in key and is_core_a2_word(key):
                if not glossary_only_by_index[index] or (
                    history is not None
                    and (key in history or adverb_dedup_key(hint.original) in history)
                ):
                    is_droppable = True
        if (
            approved_proper_names
            and is_pure_translation_gloss_hint(hint, result.block_id, evidences, known, dropped_difficulty_ids)
            and _matches_approved_proper_name(hint.original, hint.translation, approved_proper_names)
        ):
            is_droppable = True
            no_rescue_fallback.add(index)
        droppable_a1[index] = is_droppable
        if not glossary_only_by_index[index]:
            if is_droppable and not (only_dropped_by_index[index] and not requires_hints):
                pre_suppressed.add(index)
        else:
            glossary_buckets.setdefault(bucket_by_index[index], []).append(index)
    for bucket, indices in glossary_buckets.items():
        if any(not droppable_a1[idx] for idx in indices) or _bucket_has_other_visible_help(
            block, result, bucket, evidences=evidences, known=known,
            dropped_difficulty_ids=dropped_difficulty_ids, suppressed_note_indices=suppressed_note_indices,
        ):
            for idx in indices:
                if droppable_a1[idx]:
                    pre_suppressed.add(idx)
        elif indices:
            eligible = [idx for idx in indices if idx not in no_rescue_fallback]
            if not eligible:
                pre_suppressed.update(indices)
            else:
                keep_idx = next(
                    (idx for idx in eligible if not only_dropped_by_index[idx]),
                    eligible[0],
                )
                for idx in indices:
                    if idx != keep_idx:
                        pre_suppressed.add(idx)
    return pre_suppressed


def _marker_in_bucket(
    block: DocumentBlock,
    bucket: int | None,
    marker: int | None,
) -> bool:
    """Whether `marker` falls inside `bucket` (`None` = whole block, `int` = segment index)."""
    if bucket is None:
        return True
    spans = block.segment_spans
    if bucket < 0 or bucket >= len(spans):
        return False
    is_last = bucket == len(spans) - 1
    if marker is None:
        return is_last
    seg = spans[bucket]
    if seg.start < marker <= seg.end:
        return True
    return is_last and not any(span.start < marker <= span.end for span in spans)


def _bucket_has_other_visible_help(
    block: DocumentBlock,
    result: BlockProcessingResult,
    bucket: int | None,
    *,
    evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty],
    dropped_difficulty_ids: frozenset[str],
    suppressed_note_indices: frozenset[int],
) -> bool:
    """True when `bucket` already contains a visible non-empty LanguageNote or FragmentAssistance."""
    for index, note in enumerate(result.language_notes):
        if index in suppressed_note_indices:
            continue
        if _note_only_dropped(note, evidences, dropped_difficulty_ids):
            continue
        if not _body(note.note):
            continue
        raw_ids = _ids_for(evidences, {_note_evidence_key(note)})
        ids = tuple(item_id for item_id in raw_ids if item_id not in dropped_difficulty_ids)
        span = _note_span_in_block(note, block.text, result.block_id, ids, known)
        marker = (
            None
            if span is None
            else _trim_terminal_punctuation(block.text, span[0], span[1])
        )
        if _marker_in_bucket(block, bucket, marker):
            return True
    for assistance in result.fragment_assistances:
        if not assistance.resolved or assistance.difficulty_id in dropped_difficulty_ids:
            continue
        if not _body(assistance.text or ""):
            continue
        marker = _last_anchor_end(block.id, assistance.anchors)
        if _marker_in_bucket(block, bucket, marker):
            return True
    return False


_IPA_WORD_RE = re.compile(r"[A-Za-z]+(?:[-'’][A-Za-z]+)*")
_TRAILING_IPA_WORD_RE = re.compile(r"[A-Za-z]+(?:[-'’][A-Za-z]+)*$")
_PAREN_IRREGULAR_TERM_RE = re.compile(
    r"^to\s+([A-Za-z]+(?:[-'’][A-Za-z]+)*)\s+\(([A-Za-z]+(?:[-'’][A-Za-z]+)*)\)$",
    re.IGNORECASE,
)


def _hint_transfer_forms(
    note: LayoutNote,
    block_text: str,
) -> tuple[str, str, tuple[str, ...]] | None:
    """Return `(vkey, headword, allowed_forms)` for a single-word `glossary_hint`, else `None`."""
    if note.origin != "glossary_hint" or not note.term:
        return None
    term = note.term.strip()
    if m := _PAREN_IRREGULAR_TERM_RE.fullmatch(term):
        vkey = vocabulary_dedup_key(f"to {m.group(1)}")
        return (vkey, m.group(2), (m.group(2),)) if vkey and " " not in vkey else None
    if "(" in term or ")" in term:
        return None
    parts = term.split()
    vkey = vocabulary_dedup_key(term)
    if not vkey or " " in vkey:
        return None
    if len(parts) == 1 and _IPA_WORD_RE.fullmatch(parts[0]):
        headword = parts[0]
        if len(headword) > 2 and headword[-2] in "'’‘ʼ" and headword[-1] in "sS":
            return vkey, headword, (headword, headword[:-2])
        return vkey, headword, (headword,)
    if len(parts) == 2 and _IPA_WORD_RE.fullmatch(parts[1]):
        prefix, headword = parts[0].casefold(), parts[1]
        if prefix == "to" and vkey == vocabulary_dedup_key(headword):
            forms: list[str] = [headword]
            if note.marker_end and 0 < note.marker_end <= len(block_text):
                w = _TRAILING_IPA_WORD_RE.search(block_text[: note.marker_end])
                if w and w.group(0).casefold() != headword.casefold() and _hint_matches_pronunciation(term, w.group(0)):
                    forms.append(w.group(0))
            return vkey, headword, tuple(forms)
        if prefix in {"a", "an", "the"}:
            return vkey, headword, (headword,)
    return None


def _occ_matches_hint_transfer(
    occ: PronunciationOccurrence,
    headword: str,
    allowed_forms: tuple[str, ...],
) -> bool:
    """Strict form check for chapter IPA transfer, with case match for `glossary_approved`."""
    quote = occ.quote.strip()
    if not quote:
        return False
    if occ.source_ref and occ.source_ref.startswith(GLOSSARY_PRONUNCIATION_ENTRY_PREFIX):
        return quote in allowed_forms and quote[0].isupper() == headword[0].isupper()
    return quote.casefold() in {form.casefold() for form in allowed_forms}


def _attached_note_ipa_lemma(
    note: LayoutNote,
    block_prons: Sequence[PronunciationOccurrence],
) -> str | None:
    """Lemma key of an IPA already attached to `note` on this block."""
    if note.ipa is None:
        return None
    if note.ipa_form:
        return pronunciation_lemma_key(note.ipa_form) or None
    base = note.term.partition("(")[0].strip() if note.term else ""
    for occ in block_prons:
        if occ.ipa == note.ipa and occ.variant == note.variant and (
            note.origin != "glossary_hint" or _hint_matches_pronunciation(base, occ.quote)
        ):
            return pronunciation_lemma_key(occ.quote) or None
    vkey = vocabulary_dedup_key(base) if base else ""
    return pronunciation_lemma_key(vkey) or None if vkey and " " not in vkey else None


def _transfer_chapter_ipa_to_first_glossary_hints(
    staged_blocks: list[_StagedBlock],
    pronunciations: Sequence[PronunciationOccurrence],
    *,
    seen_ipa_before_section: frozenset[str],
    seen_ipa_entries_before_section: Sequence[tuple[str, str]],
    seen_ipa_lemmas: set[str],
    seen_ipa_entries: list[tuple[str, str]],
    glossary_selected_by_block: dict[str, list[PronunciationOccurrence]],
    attach_hint_ipa_filter: Callable[[PronunciationOccurrence], bool] | None = None,
) -> None:
    """Move later-block verified IPA onto the first visible `glossary_hint` of that form in the chapter."""
    if not pronunciations or not staged_blocks:
        return
    block_index_by_id = {staged.block.id: idx for idx, staged in enumerate(staged_blocks)}
    section_prons = [occ for occ in pronunciations if occ.block_id in block_index_by_id]
    if not section_prons:
        return
    prons_by_block: dict[str, list[PronunciationOccurrence]] = {}
    for occ in section_prons:
        prons_by_block.setdefault(occ.block_id, []).append(occ)

    first_hint_by_vkey: dict[str, tuple[int, int, str, tuple[str, ...]]] = {}
    attached_hints_by_key: dict[tuple[str, str], list[tuple[int, int]]] = {}
    earliest_shown_by_lemma: dict[str, tuple[int, int]] = {}
    shown_entries_with_pos: list[tuple[tuple[int, int], str, str]] = []
    non_hint_ipa_forms: set[str] = set()
    for b_idx, staged in enumerate(staged_blocks):
        block_prons = prons_by_block.get(staged.block.id, ())
        for n_idx, note in enumerate(staged.base_notes):
            parsed = _hint_transfer_forms(note, staged.block.text)
            if parsed is not None:
                first_hint_by_vkey.setdefault(parsed[0], (b_idx, n_idx, parsed[1], parsed[2]))
            if note.ipa is None:
                continue
            lemma = _attached_note_ipa_lemma(note, block_prons)
            if note.origin == "glossary_hint":
                if parsed is not None and lemma:
                    attached_hints_by_key.setdefault((parsed[0], lemma), []).append((b_idx, n_idx))
            elif note.ipa_form:
                non_hint_ipa_forms.add(note.ipa_form.casefold())
            if lemma and lemma not in earliest_shown_by_lemma:
                earliest_shown_by_lemma[lemma] = (b_idx, n_idx)
            form_for_entry, _ = _attached_note_ipa_form(note, block_prons)
            if form_for_entry:
                shown_entries_with_pos.append(((b_idx, n_idx), form_for_entry, note.ipa))
    if not first_hint_by_vkey:
        return

    for block_id, items in glossary_selected_by_block.items():
        if (b_idx := block_index_by_id.get(block_id)) is None:
            continue
        for occ in items:
            lemma = pronunciation_lemma_key(occ.quote)
            if lemma and (b_idx, -1) < earliest_shown_by_lemma.get(lemma, (10**9, 0)):
                earliest_shown_by_lemma[lemma] = (b_idx, -1)
            shown_entries_with_pos.append(((b_idx, -1), occ.quote, occ.ipa))

    def _set_note_ipa(
        b_idx: int, n_idx: int, ipa: str | None, variant: str | None, ipa_form: str | None
    ) -> None:
        notes = list(staged_blocks[b_idx].base_notes)
        notes[n_idx] = replace(notes[n_idx], ipa=ipa, variant=variant, ipa_form=ipa_form)
        staged_blocks[b_idx] = replace(staged_blocks[b_idx], base_notes=tuple(notes))

    for target_vkey, (target_b_idx, target_n_idx, headword, allowed) in first_hint_by_vkey.items():
        target_note = staged_blocks[target_b_idx].base_notes[target_n_idx]
        if target_note.ipa is not None or not target_note.term:
            continue
        target_pos = (target_b_idx, target_n_idx)
        prior_entries = [
            *seen_ipa_entries_before_section,
            *(
                (seen_form, seen_ipa)
                for pos, seen_form, seen_ipa in shown_entries_with_pos
                if pos <= target_pos
            ),
        ]
        matching = [
            occ
            for occ in section_prons
            if block_index_by_id[occ.block_id] > target_b_idx
            and occ.quote.strip().casefold() not in non_hint_ipa_forms
            and (occ_lemma := pronunciation_lemma_key(occ.quote))
            and occ_lemma not in seen_ipa_before_section
            and earliest_shown_by_lemma.get(occ_lemma, (10**9, 0)) > target_pos
            and not _is_blocked_by_seen_cognate(occ, prior_entries)
            and _occ_matches_hint_transfer(occ, headword, allowed)
            and (attach_hint_ipa_filter is None or attach_hint_ipa_filter(occ))
        ]
        if not matching:
            continue
        target_term = target_note.term
        chosen = min(
            matching,
            key=lambda item: (
                0 if item.source_ref and item.source_ref.startswith(GLOSSARY_PRONUNCIATION_ENTRY_PREFIX) else 1,
                0 if item.quote.strip().casefold() == headword.casefold() else 1,
            ),
        )
        chosen_lemma = pronunciation_lemma_key(chosen.quote)
        _set_note_ipa(target_b_idx, target_n_idx, chosen.ipa, chosen.variant, _mismatching_ipa_form(target_term, chosen.quote))
        seen_ipa_lemmas.add(chosen_lemma)
        seen_ipa_entries.append((chosen.quote, chosen.ipa))
        shown_entries_with_pos.append((target_pos, chosen.quote, chosen.ipa))
        earliest_shown_by_lemma[chosen_lemma] = target_pos
        for b_idx, n_idx in attached_hints_by_key.get((target_vkey, chosen_lemma), ()):
            if (b_idx, n_idx) > target_pos:
                _set_note_ipa(b_idx, n_idx, None, None, None)
        for block_id in list(glossary_selected_by_block):
            if block_index_by_id.get(block_id, -1) <= target_b_idx:
                continue
            kept = [
                occ for occ in glossary_selected_by_block[block_id]
                if not (pronunciation_lemma_key(occ.quote) == chosen_lemma and _occ_matches_hint_transfer(occ, headword, allowed))
            ]
            if kept:
                glossary_selected_by_block[block_id] = kept
            else:
                del glossary_selected_by_block[block_id]


def _pure_gloss_pos_format(original: str) -> str | None:
    """POS-shape bucket for pure-gloss synonym dedup (`to <verb>` vs single-word non-`to`)."""
    words = expression_words(original)
    if len(words) == 2 and words[0] == "to" and words[1] not in _NOT_A_VERB_AFTER_TO:
        return "to_verb"
    if len(words) == 1 and words[0] != "to":
        return "single_word"
    return None


def _pure_gloss_pos_bucket(hint: GlossaryHint, key: str) -> str | None:
    """POS-shape bucket, keeping primary and secondary senses of polysemous A1 words separate."""
    base = _pure_gloss_pos_format(hint.original)
    if base is None and " " not in key:
        words = expression_words(hint.original)
        if len(words) >= 2 and words[0] in _HINT_LEADING_INTENSIFIER_WRAPPERS:
            base = "single_word"
    if base is None:
        return None
    if key in _A1_PRIMARY_TRANSLATION_ROOTS or key in _A1_PRIMARY_EXACT_WORDS:
        tier = "secondary_a1" if _hint_has_secondary_a1_meaning(hint) else "primary_a1"
        return f"{base}:{tier}"
    return base


_RU_DEGREE_WRAPPERS = frozenset({"очень", "такой", "такая", "такое", "такие", "так", "весьма", "довольно"})


def _all_single_word_ru_senses(tr_senses: frozenset[str], *, strip_degree: bool = False) -> bool:
    if not tr_senses:
        return False
    for sense in tr_senses:
        words = _RU_WORD_RE.findall(sense)
        if strip_degree:
            words = [w for w in words if w not in _RU_DEGREE_WRAPPERS]
        if len(words) > 1:
            return False
    return True


def _is_dialect_decoding_note(haystack: str) -> bool:
    """True when `haystack` decodes a non-standard/dialect form (excluding standard EN contractions)."""
    if _DIALECT_MODAL_A_RE.search(haystack) is not None:
        return True
    for pattern in (_QUOTED_DECODING_PAIR_RE, _UNQUOTED_DECODING_PAIR_RE):
        for match in pattern.finditer(haystack):
            lhs = match.group(1).strip()
            rhs = match.group(2).strip()
            if not lhs or not rhs or lhs.casefold() == rhs.casefold():
                continue
            if _STANDARD_ENGLISH_CONTRACTION_RE.fullmatch(lhs) is None:
                return True
    return False


_HINT_LEADING_INTENSIFIER_WRAPPERS = frozenset({"very", "that", "so", "quite", "really"})
_FALSE_FRIEND_PREFIXES = (
    "ложный друг:", "ложный друг.", "ложный друг переводчика:", "ложный друг переводчика.",
)


_QUOTED_EN_TERM = re.compile(r"""^\s*[«"“‘']([a-z]+)[»"”’']\s*[-–—:]""", re.I)
_LABELED_EN_TERM = re.compile(
    r"""^\s*ложный друг(?: переводчика)?[.:]\s*[«"“‘']?([a-z]+)\b""", re.I
)
_CONTRAST_GLOSSES = re.compile(
    r"""\s*[«"“‘'][а-яё][^»"”’']*[»"”’']\s*,\s*а\s+не\s+[«"“‘']([а-яё]+)[»"”’']""", re.I
)
_RU_TO_LATIN = str.maketrans(dict(zip(
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "a b v g d e yo zh z i y k l m n o p r s t u f kh ts ch sh shch _ y _ e yu ya".split(),
    strict=True,
)))


def _canonical_false_friend(text: str) -> bool:
    term = _QUOTED_EN_TERM.match(text)
    if term is None or (gloss := _CONTRAST_GLOSSES.match(text, term.end())) is None:
        return False
    source = re.sub(r"c(?=[aoucrl])", "k", term[1].casefold())
    cognate = gloss[1].casefold().translate(_RU_TO_LATIN).replace("_", "")
    return len(source) >= 4 and cognate.startswith(source[:4])


def _is_false_friend_note_text(text: str | None) -> bool:
    return bool(text and text.strip()) and (
        text.lstrip().casefold().startswith(_FALSE_FRIEND_PREFIXES)
        or _FALSE_FRIEND_WARNING_RE.search(text) is not None
        or _canonical_false_friend(text)
    )


def _hint_linked_kinds(
    hint: GlossaryHint, block_id: str, evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty], dropped_difficulty_ids: frozenset[str],
) -> frozenset[str]:
    if not known:
        return frozenset()
    return frozenset(
        known[i].kind for i in _ids_for(evidences, _hint_evidence_keys(hint, block_id))
        if i in known and i not in dropped_difficulty_ids
    )


def _normalized_hint_note_key(note: str | None) -> str:
    return "" if not note or not note.strip() else re.sub(r"\s+", " ", note.casefold().replace("ё", "е")).strip(" .!?;:«»\"'()—–-")


def _glossary_hint_dedup_info(
    hint: GlossaryHint, *, hint_kinds: frozenset[str]
) -> tuple[str, str, bool]:
    """Return `(hint_key, folded_term_key, is_false_friend_hint)` for glossary-hint dedup."""
    raw_key = adverb_dedup_key(hint.original)
    if not raw_key:
        return "", "", False
    is_ff = "false_friend" in hint_kinds or _is_false_friend_note_text(hint.note)
    ff_term_key, exact_uk_us_key, _ = _grammar_note_term_key(
        hint.original,
        allow_false_friend_wrappers=("cultural_reference" not in hint_kinds and "idiom" not in hint_kinds),
        is_false_friend=is_ff,
        note_text=hint.note or "",
    )
    if ff_term_key and ff_term_key != exact_uk_us_key:
        return ff_term_key, ff_term_key, is_ff
    key, folded_key = raw_key, exact_uk_us_key or raw_key
    words = expression_words(hint.original)
    if len(words) >= 2:
        start = 0
        while start < len(words) - 1 and words[start] in _HINT_LEADING_INTENSIFIER_WRAPPERS:
            start += 1
        if start > 0 and len(words) - start == 1:
            candidate = adverb_dedup_key(words[start])
            if len(candidate) >= 4 and not is_trivial_a1_hint(candidate):
                key, folded_key = candidate, _fold_uk_us_vocab_key(words[start]) or candidate
    return key, folded_key, is_ff


def _record_false_friend_in_grammar_history(
    grammar_history: dict[str, _GrammarSeen] | None, folded_key: str,
    chapter_num: int, block_seq: int, hint: GlossaryHint,
) -> None:
    if grammar_history is None or not folded_key:
        return
    stems = _ru_note_excerpt_stems(hint.translation) | _ru_note_excerpt_stems(hint.note)
    verbs = _ru_note_verb_words(hint.translation) | _ru_note_verb_words(hint.note)
    existing = grammar_history.get(g_key := f"term:{folded_key}")
    if existing is None:
        grammar_history[g_key] = _GrammarSeen(
            1, chapter_num, last_block_seq=block_seq,
            note_sense_stems=set(stems), note_verb_words=set(verbs), is_false_friend=True,
        )
        return
    existing.is_false_friend = True
    existing.last_chapter = max(existing.last_chapter, chapter_num)
    if existing.last_block_seq is None or block_seq > existing.last_block_seq:
        existing.last_block_seq = block_seq
    existing.note_sense_stems.update(stems)
    existing.note_verb_words.update(verbs)


def _can_rescue_glossary_only_hint(
    state: _HintSeen | None, term_state: _GrammarSeen | None, block_seq: int, chapter_num: int,
    *, segment_bucket: int | None = None,
) -> bool:
    if (state and state.has_false_friend) or (term_state and term_state.is_false_friend):
        return False
    if state is not None and state.last_shown_chapter == chapter_num:
        gap = block_seq - state.last_shown_block
        # A mixed untranslated segment can retain its one compact fallback.
        exhausted = state.short_window_shows >= 2 or (segment_bucket is None and state.count >= 2)
        if gap <= 1 or (gap <= _HINT_LOCAL_WINDOW_BLOCKS and exhausted):
            return False
    return not (
        term_state is not None
        and term_state.last_block_seq is not None
        and term_state.last_chapter == chapter_num
        and (block_seq - term_state.last_block_seq) <= 1
    )


def _deduplicate_glossary_hints(
    block: DocumentBlock,
    result: BlockProcessingResult,
    *,
    dropped_difficulty_ids: frozenset[str],
    block_seq: int,
    chapter_num: int,
    history: dict[str, _HintSeen],
    plan: ContentPlan | None = None,
    reader_level: str | None = None,
    suppressed_note_indices: frozenset[int] = frozenset(),
    grammar_history: dict[str, _GrammarSeen] | None = None,
    approved_proper_names: Mapping[str, frozenset[str]] | None = None,
) -> tuple[frozenset[int], frozenset[int]]:
    """Book-wide 3-stage deduplication for glossary hints without mutating `result`.

    - For `reader_level == "a2"`, unprotected trivial A1 hints (and in chapters 6+, single-word
      core A2 hints unconditionally on `TRANSLATE` or when already in `history` on `GLOSSARY_ONLY`)
      are filtered before updating `history` or `glossary_only_rescue`, keeping 1 fallback when a
      `GLOSSARY_ONLY` block or segment has only droppable hints.
    - After a gap > 3 chapters since last shown: on `GLOSSARY_ONLY`, allow at most 1 single
      reintroduction (`reintroductions < 1`, keeping `count = 3` so no new 3-show cycle begins);
      on `TRANSLATE`, never reintroduce.
    - Within a 20-block local window (or same chapter): suppress without inflating occurrence count.
    - 2nd–3rd occurrences: suppress on `TRANSLATE`, strip explanatory note on `GLOSSARY_ONLY`.
    - 4th+ occurrences: suppress unless eligible for the single `GLOSSARY_ONLY` reintroduction.
    - Untranslated `GLOSSARY_ONLY` blocks or segments retain at least one compact hint unless
      another visible `LanguageNote` or `FragmentAssistance` already serves that segment.
    """
    if not result.glossary_hints:
        return frozenset(), frozenset()
    evidences = _evidences(result)
    requires_hints = result.treatment.requires_glossary_hints or any(
        mode.requires_glossary_hints for mode in result.segment_treatments
    )
    only_dropped_by_index: dict[int, bool] = {}
    glossary_only_by_index: dict[int, bool] = {}
    bucket_by_index: dict[int, int | None] = {}
    for index, hint in enumerate(result.glossary_hints):
        only_dropped_by_index[index] = _hint_only_dropped(
            hint, result.block_id, evidences, dropped_difficulty_ids
        )
        hint_glossary_only = _hint_is_glossary_only(
            block,
            result,
            hint,
            requires_hints=requires_hints,
            plan=plan,
            dropped_difficulty_ids=dropped_difficulty_ids,
        )
        glossary_only_by_index[index] = hint_glossary_only
        if hint_glossary_only:
            bucket_by_index[index] = _glossary_only_bucket(
                block,
                result,
                hint,
                plan=plan,
                dropped_difficulty_ids=dropped_difficulty_ids,
            )

    is_a2 = isinstance(reader_level, str) and reader_level.strip().lower() == "a2"
    known = {} if plan is None else {item.id: item for item in plan.difficulties}
    pre_suppressed_a1 = (
        _a1_pre_suppressed_indices(
            block,
            result,
            requires_hints=requires_hints,
            evidences=evidences,
            known=known,
            dropped_difficulty_ids=dropped_difficulty_ids,
            only_dropped_by_index=only_dropped_by_index,
            glossary_only_by_index=glossary_only_by_index,
            bucket_by_index=bucket_by_index,
            chapter_num=chapter_num,
            history=history,
            is_a2=is_a2,
            approved_proper_names=approved_proper_names,
            suppressed_note_indices=suppressed_note_indices,
        )
        if (is_a2 or approved_proper_names)
        else set()
    )

    suppressed: set[int] = set(pre_suppressed_a1)
    stripped: set[int] = set()
    glossary_only_indices_by_bucket: dict[int | None, set[int]] = {}
    glossary_only_rescue_by_bucket: dict[int | None, list[tuple[int, int, int, str]]] = {}

    def _record_shown(
        st: _HintSeen, h_key: str, h_expr: str, h_note: str, h_senses: frozenset[str],
        h_pos: str | None, h_single_ru: bool, *, update_counted: bool = True,
    ) -> None:
        st.seen_translations.update({s: chapter_num for s in h_senses})
        if h_pos is not None:
            st.seen_pos_formats[h_pos] = chapter_num
            if h_single_ru:
                st.seen_single_word_ru_pos.add(h_pos)
        st.short_window_shows = (
            st.short_window_shows + 1
            if st.last_shown_chapter == chapter_num and (block_seq - st.last_shown_block) <= _HINT_LOCAL_WINDOW_BLOCKS
            else 1
        )
        st.last_shown_block, st.last_shown_chapter = block_seq, chapter_num
        if update_counted:
            st.last_counted_block, st.last_counted_chapter = block_seq, chapter_num
        if h_note:
            st.seen_expr_notes.setdefault((chapter_num, h_key), set()).add(h_note)
            if h_expr and h_expr != h_key:
                st.seen_expr_notes.setdefault((chapter_num, h_expr), set()).add(h_note)

    for index, hint in enumerate(result.glossary_hints):
        if index in pre_suppressed_a1:
            continue
        only_dropped = only_dropped_by_index[index]
        if only_dropped and not requires_hints:
            continue
        hint_glossary_only = glossary_only_by_index[index]
        bucket = bucket_by_index.get(index)
        if hint_glossary_only:
            glossary_only_indices_by_bucket.setdefault(bucket, set()).add(index)
        hint_kinds = _hint_linked_kinds(hint, result.block_id, evidences, known, dropped_difficulty_ids)
        key, folded_key, is_false_friend_hint = _glossary_hint_dedup_info(hint, hint_kinds=hint_kinds)
        if not key:
            continue
        norm_expr = " ".join(expression_words(hint.original))
        norm_note = _normalized_hint_note_key(hint.note)
        tr_senses = _normalized_translation_senses(hint.translation, hint.original)
        is_pure = is_pure_translation_gloss_hint(hint, result.block_id, evidences, known, dropped_difficulty_ids)
        pos_format = _pure_gloss_pos_bucket(hint, key)
        has_intensifier_wrapper = (
            " " not in key
            and len(hint_words := expression_words(hint.original)) >= 2
            and hint_words[0] in _HINT_LEADING_INTENSIFIER_WRAPPERS
        )
        has_single_word_ru = _all_single_word_ru_senses(tr_senses, strip_degree=has_intensifier_wrapper)
        state = history.get(key)
        term_state = (
            grammar_history.get(f"term:{folded_key}") or grammar_history.get(f"term:{key}")
            if grammar_history is not None
            else None
        )
        if chapter_num > 0 and term_state is not None and (
            term_state.last_block_seq is None or term_state.last_block_seq < block_seq
        ):
            ch_gap = chapter_num - term_state.last_chapter
            same_note_sense = not tr_senses or not term_state.note_sense_stems or any(
                any(
                    ru_words_same_lexeme(s_stem, n_stem)
                    for s_stem in _ru_note_excerpt_stems(s)
                    for n_stem in term_state.note_sense_stems
                )
                or (
                    ch_gap == 0
                    and is_pure
                    and bool(term_state.note_verb_words)
                    and any(
                        _ru_words_aspect_related(s_verb, n_verb)
                        for s_verb in _ru_note_verb_words(s)
                        for n_verb in term_state.note_verb_words
                    )
                )
                for s in tr_senses
            )
            if term_state.is_false_friend and (
                is_false_friend_hint or ((is_pure or not hint_glossary_only) and same_note_sense)
            ):
                suppressed.add(index)
                continue
            if (ch_gap == 0 and same_note_sense) or (
                is_pure and 0 < ch_gap <= _PURE_GLOSS_REPEAT_CHAPTER_WINDOW and bool(tr_senses) and bool(term_state.note_sense_stems) and same_note_sense
            ):
                suppressed.add(index)
                if hint_glossary_only and _can_rescue_glossary_only_hint(state, term_state, block_seq, chapter_num, segment_bucket=bucket):
                    count = state.count if state is not None else term_state.count
                    glossary_only_rescue_by_bucket.setdefault(bucket, []).append(
                        (1 if only_dropped else 0, count, index, key)
                    )
                continue
        if state is None:
            state = _HintSeen(1, block_seq, chapter_num, block_seq, chapter_num, short_window_shows=0)
            history[key] = state
            _record_shown(state, key, norm_expr, norm_note, tr_senses, pos_format, has_single_word_ru)
            if is_false_friend_hint:
                state.has_false_friend = True
                _record_false_friend_in_grammar_history(grammar_history, folded_key, chapter_num, block_seq, hint)
            continue
        if is_false_friend_hint and state.has_false_friend:
            suppressed.add(index)
            continue
        matched_chs = [
            ch
            for seen_s, ch in state.seen_translations.items()
            if any(
                _hint_senses_match(s, seen_s, same_chapter=ch == chapter_num,
                                   gap=block_seq - state.last_shown_block, allow_aspect_pair=is_pure)
                for s in tr_senses
            )
        ]
        same_pos_pure_synonym = (
            is_pure
            and not matched_chs
            and pos_format is not None
            and pos_format in state.seen_pos_formats
            and (
                pos_format.startswith("to_verb")
                or (has_single_word_ru and pos_format in state.seen_single_word_ru_pos)
            )
        )
        same_chapter_same_note = bool(norm_note) and (
            norm_note in state.seen_expr_notes.get((chapter_num, key), ())
            or (bool(norm_expr) and norm_note in state.seen_expr_notes.get((chapter_num, norm_expr), ()))
        )
        if tr_senses and state.seen_translations and not matched_chs and not same_pos_pure_synonym and not same_chapter_same_note:
            _record_shown(state, key, norm_expr, norm_note, tr_senses, pos_format, has_single_word_ru)
            if is_false_friend_hint:
                state.has_false_friend = True
                _record_false_friend_in_grammar_history(grammar_history, folded_key, chapter_num, block_seq, hint)
            continue
        if matched_chs:
            matched_ch = max(matched_chs)
        elif same_pos_pure_synonym and pos_format is not None:
            matched_ch = state.seen_pos_formats[pos_format]
        else:
            matched_ch = state.last_shown_chapter
        if (
            (chapter_num - state.last_shown_chapter) > _HINT_REINTRODUCE_CHAPTER_GAP
            and state.reintroductions < _HINT_MAX_REINTRODUCTIONS
            and hint_glossary_only
        ):
            state.count = 3
            state.reintroductions += 1
            _record_shown(state, key, norm_expr, norm_note, tr_senses, pos_format, has_single_word_ru)
            if is_false_friend_hint:
                state.has_false_friend = True
                _record_false_friend_in_grammar_history(grammar_history, folded_key, chapter_num, block_seq, hint)
            continue
        window_anchor = state.last_shown_block if hint_glossary_only else state.last_counted_block
        if (
            (chapter_num > 0 and chapter_num == state.last_shown_chapter)
            or (is_pure and chapter_num > 0 and 0 <= (chapter_num - matched_ch) <= _PURE_GLOSS_REPEAT_CHAPTER_WINDOW)
            or (block_seq - window_anchor) <= _HINT_LOCAL_WINDOW_BLOCKS
        ):
            if same_pos_pure_synonym and (
                (block_seq - state.last_counted_block) > _HINT_LOCAL_WINDOW_BLOCKS
                or (chapter_num > 0 and chapter_num > state.last_counted_chapter)
            ):
                state.count += 1
                state.last_counted_block = block_seq
                state.last_counted_chapter = chapter_num
            suppressed.add(index)
            if hint_glossary_only and _can_rescue_glossary_only_hint(state, term_state, block_seq, chapter_num, segment_bucket=bucket):
                glossary_only_rescue_by_bucket.setdefault(bucket, []).append(
                    (1 if only_dropped else 0, state.count, index, key)
                )
            continue
        if state.count >= 3:
            suppressed.add(index)
            if hint_glossary_only and _can_rescue_glossary_only_hint(state, term_state, block_seq, chapter_num, segment_bucket=bucket):
                glossary_only_rescue_by_bucket.setdefault(bucket, []).append(
                    (1 if only_dropped else 0, state.count, index, key)
                )
            continue
        # 2nd or 3rd occurrence outside the 20-block local window.
        state.count += 1
        state.last_counted_block = block_seq
        state.last_counted_chapter = chapter_num
        if same_pos_pure_synonym:
            suppressed.add(index)
            if hint_glossary_only and _can_rescue_glossary_only_hint(state, term_state, block_seq, chapter_num, segment_bucket=bucket):
                glossary_only_rescue_by_bucket.setdefault(bucket, []).append(
                    (1 if only_dropped else 0, state.count, index, key)
                )
        elif hint_glossary_only:
            if not tr_senses or bool(matched_chs):
                stripped.add(index)
            _record_shown(state, key, norm_expr, norm_note, tr_senses, pos_format, has_single_word_ru, update_counted=False)
            if is_false_friend_hint:
                state.has_false_friend = True
                _record_false_friend_in_grammar_history(grammar_history, folded_key, chapter_num, block_seq, hint)
        else:
            suppressed.add(index)
    for bucket, bucket_indices in glossary_only_indices_by_bucket.items():
        bucket_rescue = glossary_only_rescue_by_bucket.get(bucket)
        if not (bucket_indices and bucket_indices <= suppressed and bucket_rescue):
            continue
        if _bucket_has_other_visible_help(
            block, result, bucket, evidences=evidences, known=known,
            dropped_difficulty_ids=dropped_difficulty_ids, suppressed_note_indices=suppressed_note_indices,
        ):
            continue
        _, _, rescue_index, rescue_key = min(bucket_rescue)
        suppressed.discard(rescue_index)
        rescued_hint = result.glossary_hints[rescue_index]
        rescue_senses = _normalized_translation_senses(rescued_hint.translation, rescued_hint.original)
        rescue_pos = _pure_gloss_pos_bucket(rescued_hint, rescue_key)
        rescue_single_ru = _all_single_word_ru_senses(rescue_senses)
        rescue_norm_expr = " ".join(expression_words(rescued_hint.original))
        rescue_norm_note = _normalized_hint_note_key(rescued_hint.note)
        state = history.get(rescue_key)
        if (
            state is None
            or not rescue_senses
            or any(
                _hint_senses_match(a, b, same_chapter=seen_ch == chapter_num,
                                   gap=block_seq - state.last_shown_block, allow_aspect_pair=True)
                for a in rescue_senses
                for b, seen_ch in state.seen_translations.items()
            )
            or (
                bool(rescue_norm_note)
                and (
                    rescue_norm_note in state.seen_expr_notes.get((chapter_num, rescue_key), ())
                    or (bool(rescue_norm_expr) and rescue_norm_note in state.seen_expr_notes.get((chapter_num, rescue_norm_expr), ()))
                )
            )
        ):
            stripped.add(rescue_index)
        if state is None:
            state = _HintSeen(1, block_seq, chapter_num, block_seq, chapter_num, short_window_shows=0)
            history[rescue_key] = state
        _record_shown(state, rescue_key, rescue_norm_expr, rescue_norm_note, rescue_senses, rescue_pos, rescue_single_ru)
    if grammar_history is not None:
        floor_markers: dict[int, int] = {}
        for index, hint in enumerate(result.glossary_hints):
            if index in suppressed or index in stripped or not hint.note or (only_dropped_by_index[index] and not requires_hints):
                continue
            rule = _grammar_text_rule(hint.note, floor_term=hint.original)
            if rule is not None:
                key = rule[0]
                if key == _FLOOR_NUMBERING:
                    marker = find_hint_marker_end(block.text, hint.original)
                    if not only_dropped_by_index[index] and (
                        marker is not None or hint_grounded_in_text(block.text, hint.original)
                    ):
                        floor_markers[index] = marker or len(block.text)
                    continue
                seen = grammar_history.setdefault(key, _GrammarSeen(0, chapter_num))
                seen.count += 1
                seen.last_chapter = chapter_num
                seen.last_block_seq = block_seq
        if floor_markers and _FLOOR_NUMBERING not in grammar_history:
            del floor_markers[min(floor_markers, key=floor_markers.__getitem__)]
        for index in floor_markers:
            bucket = bucket_by_index.get(index)
            if (
                glossary_only_by_index[index]
                and not any(
                    hint_grounded_in_text(block.text, result.glossary_hints[other].original)
                    for other in glossary_only_indices_by_bucket[bucket] - suppressed - {index}
                )
                and not _bucket_has_other_visible_help(
                    block, result, bucket, evidences=evidences, known=known,
                    dropped_difficulty_ids=dropped_difficulty_ids,
                    suppressed_note_indices=suppressed_note_indices,
                )
            ):
                continue
            stripped.add(index)
    return frozenset(suppressed), frozenset(stripped)


_FLOOR_NUMBERING = "british_floor_numbering"
_FLOOR_TERM_RE = re.compile(r"\b(?:ground|first|second|third)[\s-]+floor\b", re.IGNORECASE)
_BRITISH_RE = re.compile(r"\b(?:британ\w*|великобритании|англии|british|uk)\b", re.IGNORECASE)
_FLOOR_COUNT_RE = re.compile(
    r"\b(?:(?:нумер\w*|(?:от)?сч[её]т\w*|считают)\s+этаж\w*|этаж\w*\s+(?:нумеруют|считают)"
    r"|британск\w*\s+нумераци\w*|floor\s+numbering"
    r"|на уровне (?:улицы|земли).{0,35}\bground floor\b.{0,60}\bfirst floor)\b",
    re.IGNORECASE,
)
_FLOOR_EQUIVALENTS = tuple(
    re.compile(
        rf"\b{term}[\s-]+floor\b[^.!?;]{{0,35}}?\b(?:{ordinal}|{number}(?:-?й|(?=\s+этаж)))\b",
        re.IGNORECASE,
    )
    for number, (term, ordinal) in enumerate((
        ("ground", "перв(?:ый|ому)"), ("first", "втор(?:ой|ому)"),
        ("second", "трет(?:ий|ьему)"), ("third", "четв[её]рт(?:ый|ому)"),
    ), start=1)
)
_FLOOR_SYSTEM_RE = re.compile(
    r"\b(?:у нас|наш|по-нашему|в России|по российской|в (?:Велико)?Британии|в Англии|у британцев)\b", re.IGNORECASE
)


def _explains_floor_numbering(text: str) -> bool:
    """Require a numbering cue or an explicit comparison, never a single translated floor."""
    if not _FLOOR_TERM_RE.search(text):
        return False
    if _BRITISH_RE.search(text) and _FLOOR_COUNT_RE.search(text):
        return True
    pairs = sum(bool(pattern.search(text)) for pattern in _FLOOR_EQUIVALENTS)
    return pairs >= 2 or (pairs == 1 and _FLOOR_SYSTEM_RE.search(text) is not None)


def _grammar_note_rule(note: LanguageNote) -> tuple[str, int, int] | None:
    """Classify a `LanguageNote` by cultural topic or one of the 13 grammar keys."""
    return _grammar_text_rule(f"{note.original_excerpt or ''} {note.note}")


def _grammar_text_rule(text: str, *, floor_term: str = "") -> tuple[str, int, int] | None:
    if _explains_floor_numbering(f"{floor_term} {text}"):
        return _FLOOR_NUMBERING, _CULTURAL_OR_TERM_CAP, 0
    haystack = text.translate(_SPEECH_STYLE_APOSTROPHES)
    dialect_decoding = _is_dialect_decoding_note(haystack)
    for key, pattern, cap, min_gap in _GRAMMAR_PATTERN_RULES:
        if key == "modal_perfect" and dialect_decoding:
            continue
        if (
            key == "tag_question"
            and _TAG_QUESTION_EXPLICIT_RE.search(haystack) is None
            and _DIALECT_TAG_YEH_RE.search(haystack) is not None
            and (dialect_decoding or _DIALECT_YEH_PROSE_CUE_RE.search(haystack) is not None)
        ):
            continue
        if pattern.search(haystack) is not None:
            return key, cap, min_gap
    return None


_CULTURAL_OR_TERM_CAP = 1
_LEXICAL_TERM_DEDUP_KINDS = frozenset({"false_friend", "vocabulary", "idiom"})
_PROTECTED_TERM_DEDUP_KINDS = frozenset({"speech_style", "wordplay", "parody"})
_LEXICAL_DISTINCT_SENSE_CAP = 2
_RU_NOTE_SENSE_STOPWORDS = frozenset(
    (
        "его ему ней нее них ним нем она оно они вас вам ваш ваша ваше ваши "
        "нас нам наш наша наше наши тебя тебе твой твоя твое твои меня мне мой моя мое мои "
        "себя себе собой свой своя свое свои это этот эта эти этого этой этому этим этом эту этих "
        "тот того той тому тем том тех кто кого кому кем ком что чего чему чем "
        "весь вся все всего всей всем всех сам сама само сами такой такая такое такие такого таким "
        "один одна одно одни другой другая другое другие который которая которое которые какой какая какое какие "
        "для под над при про без через между перед после около вокруг среди сквозь кроме вместо "
        "как так чтобы чтоб когда если хотя или либо уже еще лишь только даже вот тут там здесь "
        "где куда зачем почему также тоже ведь словно будто очень просто именно обычно часто иногда всегда "
        "быть есть был была было были будет будут будем буду мог могла могло могли может могут мочь "
        "стал стала стало стали стать имеет имеют иметь "
        "слово слова словом слове слов глагол глагола глаголом глаголе фразовый фразового фразовом "
        "оборот оборота оборотом выражение выражения выражении фраза фразы фразе идиома идиомы идиоме "
        "значение значения значении значением смысл смысле смысла контекст контексте контекста "
        "значит означает означают означать обозначает обозначают перевод переводе перевода переводится "
        "перевести передает передают используется используют употребляется употребляют "
        "буквально переносном переносный разговорное разговорный разговорная разговорном "
        "английском британском американском русском предложении тексте речи героя персонажа форма форме формы"
    ).split()
)


_RU_CONTRAST_CLAUSE_RE = re.compile(
    r"(?:\([^)]*не\s+путать[^)]*\)|(?:[,;—–]\s*|\s+)не\s+путать\b[^.!?;]*)",
    re.IGNORECASE,
)


def _ru_note_excerpt_stems(text: str | None) -> frozenset[str]:
    """Normalized Russian content stems (len >= 3, stopword-free, inflection-stemmed) for sense-shift checks."""
    if not text or not text.strip():
        return frozenset()
    cleaned = _RU_CONTRAST_CLAUSE_RE.sub(" ", text).casefold().replace("ё", "е")
    return frozenset(
        ru_inflection_stem(word)
        for word in _RU_WORD_RE.findall(cleaned)
        if len(word) >= 3 and word not in _RU_NOTE_SENSE_STOPWORDS
    )


def _linked_note_kinds(
    note: LanguageNote,
    evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty],
    dropped_difficulty_ids: frozenset[str],
) -> frozenset[str]:
    if not known:
        return frozenset()
    ids = _ids_for(evidences, {_note_evidence_key(note)})
    return frozenset(
        known[item_id].kind
        for item_id in ids
        if item_id in known and item_id not in dropped_difficulty_ids
    )


def _note_is_critical(
    note: LanguageNote,
    evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty],
    dropped_difficulty_ids: frozenset[str],
) -> bool:
    if not known:
        return False
    ids = _ids_for(evidences, {_note_evidence_key(note)})
    return any(
        item_id in known
        and item_id not in dropped_difficulty_ids
        and known[item_id].priority == "critical"
        for item_id in ids
    )


_FALSE_FRIEND_WRAPPER_CORES = frozenset(
    {
        "actual",
        "actually",
        "accurate",
        "brilliant",
        "eventually",
        "fabric",
        "familiar",
        "intelligent",
        "magazine",
        "nervous",
        "pretend",
        "realize",
        "sensible",
        "spectacles",
        "sympathetic",
    }
)
_NOTE_TERM_LEADING_WRAPPERS = frozenset(
    {
        "i", "you", "he", "she", "it", "we", "they",
        "i'm", "i've", "i'd", "i'll", "you're", "you've", "you'd", "you'll",
        "he's", "he'd", "he'll", "she's", "she'd", "she'll", "it's", "it'd", "it'll",
        "we're", "we've", "we'd", "we'll", "they're", "they've", "they'd", "they'll",
        "that's", "there's",
        "do", "does", "did", "don't", "doesn't", "didn't",
        "am", "is", "are", "was", "were", "isn't", "aren't", "wasn't", "weren't",
        "have", "has", "had", "haven't", "hasn't", "hadn't",
        "not", "really", "quite", "very", "so", "just", "that",
        "a", "an", "the",
    }
)
_NOTE_TERM_TRAILING_WRAPPERS = frozenset(
    {
        "i", "he", "she", "we", "they",
        "i'm", "i've", "i'd", "i'll", "he's", "she's", "we're", "they're",
        "do", "does", "did", "don't", "doesn't", "didn't",
        "am", "is", "are", "was", "were", "isn't", "aren't", "wasn't", "weren't",
        "have", "has", "had", "haven't", "hasn't", "hadn't",
    }
)
_NOTE_TERM_FF_EXTRA_LEADING_WRAPPERS = frozenset("without before after while for of in on by from".split())
_NOTE_TERM_FF_EXTRA_TRAILING_WRAPPERS = frozenset(
    {"you", "it", "that", "this", "him", "her", "them", "me", "us"}
)


_COORDINATING_CONJUNCTIONS = frozenset({"and", "or"})


def _strip_term_wrappers(
    words: tuple[str, ...],
    *,
    is_false_friend: bool,
) -> tuple[str, ...]:
    start = 0
    leading = _NOTE_TERM_LEADING_WRAPPERS
    if is_false_friend:
        leading |= _NOTE_TERM_FF_EXTRA_LEADING_WRAPPERS
    while start < len(words) - 1 and words[start] in leading:
        start += 1
    trailing_set = (
        _NOTE_TERM_TRAILING_WRAPPERS | _NOTE_TERM_FF_EXTRA_TRAILING_WRAPPERS
        if is_false_friend
        else _NOTE_TERM_TRAILING_WRAPPERS
    )
    end = len(words)
    while end > start + 1 and words[end - 1] in trailing_set:
        end -= 1
    return words[start:end]


def _extract_coordinating_false_friend_core(
    core: tuple[str, ...], *, is_false_friend: bool, allow_false_friend_wrappers: bool, note_text: str = "",
) -> str | None:
    """Extract a single false-friend keyword from a coordinating pair (e.g. `excited and nervous`)."""
    if len(core) < 3 or not any(tok in _COORDINATING_CONJUNCTIONS for tok in core[1:-1]):
        return None
    parts: list[list[str]] = [[]]
    for tok in core:
        (parts.append([]) if parts[-1] else None) if tok in _COORDINATING_CONJUNCTIONS else parts[-1].append(tok)
    non_empty = [tuple(part) for part in parts if part]
    if len(non_empty) < 2:
        return None
    candidates = [
        (stripped[0], folded)
        for part in non_empty
        if len(stripped := _strip_term_wrappers(part, is_false_friend=is_false_friend)) == 1
        and len(folded := _fold_uk_us_vocab_key(stripped[0])) >= 4
    ]
    if not candidates:
        return None
    if is_false_friend or allow_false_friend_wrappers:
        ff_matches = list(dict.fromkeys(f for _, f in candidates if f in _FALSE_FRIEND_WRAPPER_CORES))
        if len(ff_matches) == 1:
            return ff_matches[0]
    if is_false_friend and note_text:
        tokens = _WORD_TOKEN_RE.findall(note_text)
        note_words = {_fold_uk_us_vocab_key(t) for t in tokens} | {t.casefold() for t in tokens}
        mentioned = list(dict.fromkeys(f for raw, f in candidates if raw in note_words or f in note_words))
        if len(mentioned) == 1:
            return mentioned[0]
    return None


def _grammar_note_term_key(
    excerpt: str,
    *,
    allow_false_friend_wrappers: bool,
    is_false_friend: bool,
    note_text: str = "",
) -> tuple[str, str, str]:
    """Return `(dedup_key, exact_uk_us_key, raw_vocab_key)`.

    UK/US spelling folding and safe adverb folding apply to all notes; short-wrapper stripping
    (`didn't realise`, `Actually, I...`, `that nervous`) and coordinating-pair extraction
    (`excited and nervous`) apply only to `false_friend` notes or known false-friend cores so
    general polarity/idiom phrases (`doesn't matter`, `I'm afraid`, `not really`, `not likely`)
    never collapse onto bare words.
    """
    raw_key = adverb_dedup_key(excerpt)
    exact_key = _fold_uk_us_vocab_key(excerpt)
    dedup_key = exact_key
    words = expression_words(excerpt)
    if (is_false_friend or allow_false_friend_wrappers) and len(words) >= 2:
        core = _strip_term_wrappers(words, is_false_friend=is_false_friend)
        if len(core) == 1:
            core_folded = _fold_uk_us_vocab_key(core[0])
            if is_false_friend and len(core_folded) >= 4:
                dedup_key = core_folded
            elif allow_false_friend_wrappers and core_folded in _FALSE_FRIEND_WRAPPER_CORES:
                dedup_key = core_folded
        else:
            coord_core = _extract_coordinating_false_friend_core(
                core,
                is_false_friend=is_false_friend,
                allow_false_friend_wrappers=allow_false_friend_wrappers,
                note_text=note_text,
            )
            if is_false_friend and (term := _QUOTED_EN_TERM.match(note_text) or _LABELED_EN_TERM.match(note_text)):
                quoted = _fold_uk_us_vocab_key(term[1])
                if quoted in {_fold_uk_us_vocab_key(word) for word in core}:
                    coord_core = quoted
            if coord_core is not None:
                dedup_key = coord_core
    return dedup_key, exact_key, raw_key


def _is_sole_glossary_only_note(
    block: DocumentBlock | None,
    result: BlockProcessingResult,
    note_index: int,
    suppressed: set[int],
    *,
    evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty],
    dropped_difficulty_ids: frozenset[str],
    require_grounded_hints: bool = False,
) -> bool:
    """True when `result.language_notes[note_index]` is the only visible help in a GLOSSARY_ONLY bucket."""
    if block is None:
        return False
    note = result.language_notes[note_index]
    if not _body(note.note):
        return False
    raw_ids = _ids_for(evidences, {_note_evidence_key(note)})
    ids = tuple(i for i in raw_ids if i not in dropped_difficulty_ids)
    span = _note_span_in_block(note, block.text, result.block_id, ids, known)
    marker = None if span is None else _trim_terminal_punctuation(block.text, span[0], span[1])
    if result.segment_treatments:
        spans = block.segment_spans
        bucket = next((i for i, seg in enumerate(spans) if marker is not None and seg.start < marker <= seg.end), len(spans) - 1 if spans else None)
        if bucket is None or bucket >= len(result.segment_treatments) or result.segment_treatments[bucket] is not BlockTreatment.GLOSSARY_ONLY:
            return False
    else:
        if result.treatment is not BlockTreatment.GLOSSARY_ONLY:
            return False
        bucket = None
    for j, other in enumerate(result.language_notes):
        if j == note_index or j in suppressed or _note_only_dropped(other, evidences, dropped_difficulty_ids) or not _body(other.note):
            continue
        o_ids = tuple(i for i in _ids_for(evidences, {_note_evidence_key(other)}) if i not in dropped_difficulty_ids)
        o_span = _note_span_in_block(other, block.text, result.block_id, o_ids, known)
        o_marker = None if o_span is None else _trim_terminal_punctuation(block.text, o_span[0], o_span[1])
        if _marker_in_bucket(block, bucket, o_marker):
            return False
    for assistance in result.fragment_assistances:
        if assistance.resolved and assistance.difficulty_id not in dropped_difficulty_ids and _body(assistance.text or ""):
            if _marker_in_bucket(block, bucket, _last_anchor_end(block.id, assistance.anchors)):
                return False
    for hint in result.glossary_hints:
        if _hint_only_dropped(hint, result.block_id, evidences, dropped_difficulty_ids):
            continue
        h_ids = tuple(i for i in _ids_for(evidences, _hint_evidence_keys(hint, result.block_id)) if i not in dropped_difficulty_ids)
        h_marker = find_hint_marker_end(block.text, hint.original, anchor_spans=_hint_anchor_spans(h_ids, known, result.block_id))
        if require_grounded_hints and h_marker is None and not hint_grounded_in_text(block.text, hint.original):
            continue
        if _marker_in_bucket(block, bucket, h_marker):
            return False
    return True


def _deduplicate_grammar_notes(
    result: BlockProcessingResult,
    *,
    dropped_difficulty_ids: frozenset[str],
    chapter_num: int,
    history: dict[str, _GrammarSeen],
    plan: ContentPlan | None = None,
    hint_history: Mapping[str, _HintSeen] | None = None,
    block_seq: int | None = None,
    critical_suppressed_counter: list[int] | None = None,
    approved_proper_names: Mapping[str, frozenset[str]] | None = None,
    block: DocumentBlock | None = None,
) -> frozenset[int]:
    """Suppress repeated grammar, cultural-reference, false-friend, and short lexical `LanguageNote`s."""
    if not result.language_notes:
        return frozenset()
    evidences = _evidences(result)
    known = {} if plan is None else {item.id: item for item in plan.difficulties}
    suppressed: set[int] = set()
    indexed_notes = list(enumerate(result.language_notes))
    if len(indexed_notes) > 1 and (
        result.treatment.requires_glossary_hints or BlockTreatment.GLOSSARY_ONLY in result.segment_treatments
    ):
        # Decide whether a floor note is the sole help after other notes have been filtered.
        indexed_notes.sort(key=lambda item: _explains_floor_numbering(f"{item[1].original_excerpt} {item[1].note}"))
    for index, note in indexed_notes:
        if _note_only_dropped(note, evidences, dropped_difficulty_ids):
            continue
        is_critical = _note_is_critical(note, evidences, known, dropped_difficulty_ids)
        allow_sense_shift = False
        is_false_friend = False
        note_sense_stems: frozenset[str] = frozenset()
        note_verb_words: frozenset[str] = frozenset()
        linked_kinds = _linked_note_kinds(
            note, evidences, known, dropped_difficulty_ids
        )
        is_protected = bool(linked_kinds & _PROTECTED_TERM_DEDUP_KINDS)
        matched = (
            None
            if is_protected and "grammar" not in linked_kinds
            else _grammar_note_rule(note)
        )
        if (
            matched is not None
            and matched[0] == "modal_perfect"
            and "speech_style" in linked_kinds
        ):
            matched = None
        if matched is not None:
            key, cap, min_gap = matched
        else:
            is_cultural = "cultural_reference" in linked_kinds
            is_false_friend = (
                "false_friend" in linked_kinds or _is_false_friend_note_text(note.note)
            ) and not is_protected
            is_lexical_linked = (
                bool(linked_kinds)
                and not is_protected
                and linked_kinds <= _LEXICAL_TERM_DEDUP_KINDS
            )
            words = expression_words(note.original_excerpt)
            if (
                approved_proper_names
                and linked_kinds <= {"vocabulary"}
                and _matches_approved_proper_name(note.original_excerpt, note.note, approved_proper_names, as_note=True)
                and not _is_sole_glossary_only_note(
                    block, result, index, suppressed, evidences=evidences, known=known, dropped_difficulty_ids=dropped_difficulty_ids
                )
            ):
                suppressed.add(index)
                continue
            if not is_cultural and not is_false_friend:
                if (linked_kinds and not is_lexical_linked) or not (0 < len(words) <= 4):
                    continue
            term_key, exact_term_key, raw_term_key = _grammar_note_term_key(
                note.original_excerpt,
                allow_false_friend_wrappers=(not is_cultural and "idiom" not in linked_kinds),
                is_false_friend=is_false_friend,
                note_text=note.note,
            )
            if is_false_friend and " " in term_key:
                for word in words:
                    candidate = _fold_uk_us_vocab_key(word)
                    prior = history.get(f"term:{candidate}")
                    if prior and prior.is_false_friend:
                        term_key = candidate
                        break
            if not term_key:
                continue
            note_sense_stems = (
                _ru_note_excerpt_stems(note.translated_excerpt)
                or _ru_note_excerpt_stems(note.note)
            )
            note_verb_words = (
                _ru_note_verb_words(note.translated_excerpt)
                or _ru_note_verb_words(note.note)
            )
            if chapter_num > 0 and hint_history is not None and (
                linked_kinds <= {"vocabulary"} or is_false_friend
            ):
                hint_state = (
                    hint_history.get(raw_term_key)
                    or hint_history.get(exact_term_key)
                    or hint_history.get(term_key)
                )
                if hint_state is not None and (block_seq is None or hint_state.last_shown_block < block_seq):
                    same_ch_dup = (
                        not linked_kinds
                        and not is_false_friend
                        and hint_state.last_shown_chapter == chapter_num
                        and (
                            not hint_state.seen_translations
                            or not note_sense_stems
                            or any(
                                ru_words_same_lexeme(s_stem, n_stem)
                                for s in hint_state.seen_translations
                                for s_stem in _ru_note_excerpt_stems(s)
                                for n_stem in note_sense_stems
                            )
                        )
                    )
                    ff_hint_dup = is_false_friend and hint_state.has_false_friend
                    pure_dup = not is_false_friend and any(
                        note_matches_translation_gloss(note.note, note.original_excerpt, tr)
                        and 0 <= (chapter_num - shown_ch) <= _PURE_GLOSS_REPEAT_CHAPTER_WINDOW
                        for tr, shown_ch in hint_state.seen_translations.items()
                    )
                    if ff_hint_dup or (
                        (same_ch_dup or pure_dup)
                        and not _is_sole_glossary_only_note(
                            block, result, index, suppressed, evidences=evidences, known=known, dropped_difficulty_ids=dropped_difficulty_ids
                        )
                    ):
                        suppressed.add(index)
                        if ff_hint_dup and is_critical:
                            if critical_suppressed_counter is not None:
                                critical_suppressed_counter[0] += 1
                            _logger.warning(
                                "critical_note_suppressed: note_id=%s block_id=%s key=%s chapter=%d count=1 cap=1",
                                note.id,
                                result.block_id,
                                f"term:{term_key}",
                                chapter_num,
                            )
                        continue
            allow_sense_shift = is_lexical_linked and not is_false_friend and not is_cultural
            key, cap, min_gap = f"term:{term_key}", _CULTURAL_OR_TERM_CAP, 0
        excerpt_stems = (
            (
                _ru_note_excerpt_stems(note.translated_excerpt)
                or _ru_note_excerpt_stems(note.note)
            )
            if allow_sense_shift
            else frozenset()
        )
        state = history.get(key)
        if state is None:
            history[key] = _GrammarSeen(
                count=1,
                last_chapter=chapter_num,
                seen_excerpt_stems=set(excerpt_stems),
                last_block_seq=block_seq,
                note_sense_stems=set(note_sense_stems),
                note_verb_words=set(note_verb_words),
                is_false_friend=is_false_friend,
            )
            continue
        sense_shift = (
            allow_sense_shift
            and state.count < _LEXICAL_DISTINCT_SENSE_CAP
            and (
                not excerpt_stems
                or not state.seen_excerpt_stems
                or not (excerpt_stems & state.seen_excerpt_stems)
            )
        )
        bypass_gap = is_critical and chapter_num > state.last_chapter and state.count < cap
        if not sense_shift and (
            state.count >= cap
            or (not bypass_gap and (chapter_num - state.last_chapter) < min_gap)
        ):
            if key == _FLOOR_NUMBERING and _is_sole_glossary_only_note(
                block, result, index, suppressed, evidences=evidences, known=known,
                dropped_difficulty_ids=dropped_difficulty_ids, require_grounded_hints=True,
            ):
                continue
            suppressed.add(index)
            if is_critical:
                if critical_suppressed_counter is not None:
                    critical_suppressed_counter[0] += 1
                _logger.warning(
                    "critical_note_suppressed: note_id=%s block_id=%s key=%s chapter=%d count=%d cap=%d",
                    note.id,
                    result.block_id,
                    key,
                    chapter_num,
                    state.count,
                    cap,
                )
            continue
        state.count += 1
        state.last_chapter = chapter_num
        state.last_block_seq = block_seq
        if is_false_friend:
            state.is_false_friend = True
        if excerpt_stems:
            state.seen_excerpt_stems.update(excerpt_stems)
        if note_sense_stems:
            state.note_sense_stems.update(note_sense_stems)
        if note_verb_words:
            state.note_verb_words.update(note_verb_words)
    return frozenset(suppressed)


def _speech_style_lexemes(difficulty: Difficulty) -> frozenset[str]:
    """Normalized dialect lexemes/anchors for `difficulty`."""
    lexemes: set[str] = set()
    for anchor in difficulty.anchors:
        normalized = anchor.quote.translate(_SPEECH_STYLE_APOSTROPHES).casefold()
        tokens = _SPEECH_STYLE_TOKEN.findall(normalized)
        if not tokens:
            fallback = normalized.strip()
            if fallback:
                lexemes.add(fallback)
            continue
        significant: set[str] = set()
        for token in tokens:
            if token.endswith("in'") and len(token) >= 4:
                significant.add("-in'")
                continue
            if token.endswith("'") or token.startswith("'"):
                significant.add(token)
                continue
            if "'" in token:
                base, _, suffix = token.partition("'")
                if suffix in _CONTRACTION_SUFFIXES:
                    if base and base not in _SPEECH_STYLE_STOPWORDS and len(base) >= 2:
                        significant.add(base)
                        significant.add(token)
                    continue
            if token not in _SPEECH_STYLE_STOPWORDS:
                significant.add(token)
        if significant:
            lexemes.update(significant)
        else:
            lexemes.add(" ".join(tokens))
    return frozenset(lexemes)


def _difficulty_scene_key(
    section_id: str,
    plan: ContentPlan,
    position: tuple[int, int, int, str],
    positions: Mapping[str, tuple[int, int]],
) -> tuple[str, str | None]:
    """Scene identifier containing `position`, or `(section_id, None)` without scenes."""
    if not plan.scenes:
        return (section_id, None)
    block_pos = (position[0], position[1])
    for scene in plan.scenes:
        start = positions.get(scene.start_block_id)
        end = positions.get(scene.end_block_id)
        if start is not None and end is not None and start <= block_pos <= end:
            return (section_id, scene.id)
    return (section_id, None)


def _canonical_speaker_key(value: str, speaker_index: _SpeakerIndex | None) -> str:
    """Canonical PERSON key for `value`, merging short aliases into the concept key."""
    raw_key = glossary_key(value)
    if not raw_key or speaker_index is None:
        return raw_key
    mapped = speaker_index.canonical_person_by_key.get(raw_key)
    if mapped is not None:
        return mapped
    for variant in _name_variants(value):
        var_key = glossary_key(variant)
        mapped = speaker_index.canonical_person_by_key.get(var_key)
        if mapped is not None:
            return mapped
    return raw_key


def _narrative_person_keys(text: str, speaker_index: _SpeakerIndex | None) -> set[str]:
    """Canonical PERSON keys explicitly named in the narrative portion of `text`."""
    if speaker_index is None or not speaker_index.person_name_tokens or not text:
        return set()
    matches: set[str] = set()
    for canon_key, canonical_source, tokens in speaker_index.person_name_tokens:
        if _part_explicitly_names_speaker(text, tokens, canonical_source):
            matches.add(canon_key)
    return matches


def _required_points_person_keys(
    difficulty: Difficulty,
    speaker_index: _SpeakerIndex | None,
) -> set[str]:
    """Canonical PERSON keys explicitly named inside `difficulty.required_points`."""
    if speaker_index is None or not difficulty.required_points:
        return set()
    points_text = " ".join(
        pt.description.strip()
        for pt in difficulty.required_points
        if pt.description and pt.description.strip()
    )
    if not points_text:
        return set()
    cleaned_points = _POSSESSIVE_AFTER_NAME_RE.sub("", points_text)
    matches = _narrative_person_keys(cleaned_points, speaker_index)
    if matches:
        return matches
    en_owners: dict[str, set[str]] = {}
    ru_stem_owners: dict[str, set[str]] = {}
    for key, canon_key in speaker_index.canonical_person_by_key.items():
        if _CYRILLIC.search(key):
            for token in _RU_WORD_RE.findall(key.casefold().replace("ё", "е")):
                if len(token) < 4 or token in _RUSSIAN_TITLES:
                    continue
                stem = token[:-1] if len(token) >= 5 and token[-1] in "аяьй" else token
                ru_stem_owners.setdefault(stem, set()).add(canon_key)
        else:
            for token in _WORD_TOKEN_RE.findall(key.casefold()):
                if len(token) < 4 or token in _SHORT_NAME_STOPWORDS:
                    continue
                en_owners.setdefault(token, set()).add(canon_key)
    for token in _WORD_TOKEN_RE.findall(cleaned_points.casefold()):
        owners = en_owners.get(token)
        if owners is not None and len(owners) == 1:
            matches.update(owners)
    for ru_word in _RU_WORD_RE.findall(points_text.casefold().replace("ё", "е")):
        if len(ru_word) < 4:
            continue
        for stem, owners in ru_stem_owners.items():
            if len(owners) == 1 and ru_word.startswith(stem) and len(ru_word) - len(stem) <= 3:
                matches.update(owners)
    return matches


def _index_speech_style_context(
    document: CanonicalDocument,
    facts: Sequence[ContextFact],
    speaker_index: _SpeakerIndex | None,
) -> tuple[
    dict[str, tuple[int, int]],
    dict[str, DocumentBlock],
    dict[str, DocumentBlock],
    dict[str, list[SourceAnchor]],
    dict[str, set[str]],
]:
    positions = _block_positions(document)
    blocks_by_id: dict[str, DocumentBlock] = {}
    prev_block_by_id: dict[str, DocumentBlock] = {}
    for section in document.ordered_sections:
        ordered_blocks = section.ordered_blocks
        for idx, blk in enumerate(ordered_blocks):
            blocks_by_id[blk.id] = blk
            if idx > 0:
                prev_block_by_id[blk.id] = ordered_blocks[idx - 1]
    anchors_by_speaker: dict[str, list[SourceAnchor]] = {}
    block_speakers: dict[str, set[str]] = {}
    for fact in facts:
        if fact.kind != "speaker" or not isinstance(fact.value, str):
            continue
        key = _canonical_speaker_key(fact.value, speaker_index)
        if not key:
            continue
        speaker_anchors = anchors_by_speaker.setdefault(key, [])
        speaker_anchors.append(fact.subject_anchor)
        speaker_anchors.extend(fact.anchors)
        block_speakers.setdefault(fact.subject_anchor.block_id, set()).add(key)
    return positions, blocks_by_id, prev_block_by_id, anchors_by_speaker, block_speakers


def _resolve_speech_style_speaker_keys(
    difficulty: Difficulty,
    section_id: str,
    plan: ContentPlan,
    position: tuple[int, int, int, str],
    scene_key: tuple[str, str | None],
    *,
    positions: Mapping[str, tuple[int, int]],
    blocks_by_id: Mapping[str, DocumentBlock],
    prev_block_by_id: Mapping[str, DocumentBlock],
    anchors_by_speaker: Mapping[str, Sequence[SourceAnchor]],
    block_speakers: Mapping[str, set[str]],
    speaker_index: _SpeakerIndex | None,
) -> tuple[list[str], set[str]]:
    """Resolve canonical speaker key(s) for one `speech_style` difficulty."""
    matched_keys = [
        key
        for key, anchors in anchors_by_speaker.items()
        if _overlaps(difficulty.anchors, anchors)
    ]
    fallback_keys: set[str] = set()
    if not matched_keys:
        candidate_blocks = {
            difficulty.owner_block_id,
            *(anchor.block_id for anchor in difficulty.anchors),
        }
        for block_id in candidate_blocks:
            speakers_in_block = block_speakers.get(block_id)
            if speakers_in_block:
                fallback_keys.update(speakers_in_block)
        if len(fallback_keys) == 1:
            matched_keys = list(fallback_keys)
        elif not fallback_keys and speaker_index is not None:
            owner_block = blocks_by_id.get(difficulty.owner_block_id)
            if owner_block is None and difficulty.anchors:
                owner_block = blocks_by_id.get(difficulty.anchors[0].block_id)
            if owner_block is not None:
                narrative_keys = _narrative_person_keys(owner_block.text, speaker_index)
                if len(narrative_keys) == 1:
                    matched_keys = list(narrative_keys)
                elif not narrative_keys:
                    prev_block = prev_block_by_id.get(owner_block.id)
                    if prev_block is not None:
                        prev_pos = positions.get(prev_block.id)
                        if prev_pos is not None:
                            prev_scene = _difficulty_scene_key(
                                section_id,
                                plan,
                                (prev_pos[0], prev_pos[1], 0, ""),
                                positions,
                            )
                            if prev_scene == scene_key:
                                prev_keys = _narrative_person_keys(
                                    prev_block.text, speaker_index
                                )
                                if len(prev_keys) == 1:
                                    matched_keys = list(prev_keys)
            if not matched_keys:
                point_keys = _required_points_person_keys(difficulty, speaker_index)
                if len(point_keys) == 1:
                    matched_keys = list(point_keys)
    return matched_keys, fallback_keys


def _canon_person_source_patterns(
    canon_key: str,
    speaker_index: _SpeakerIndex,
) -> tuple[str | None, tuple[re.Pattern[str], ...]]:
    """Unambiguous source-language name patterns for `canon_key` (anti-spoiler checks)."""
    entry = next(
        (item for item in speaker_index.person_name_tokens if item[0] == canon_key),
        None,
    )
    if entry is None:
        return None, ()
    _, canonical_source, tokens = entry
    raw_candidates = list(dict.fromkeys((canonical_source, *tokens)))
    patterns: list[re.Pattern[str]] = []
    seen_exprs: set[str] = set()

    def _add_pattern(expr: str) -> None:
        if expr not in seen_exprs:
            seen_exprs.add(expr)
            patterns.append(re.compile(expr))

    for raw in raw_candidates:
        if not raw or _CYRILLIC.search(raw) is not None:
            continue
        for variant in _name_variants(raw):
            if not variant or _CYRILLIC.search(variant) is not None:
                continue
            words = _WORD_TOKEN_RE.findall(variant)
            if not words:
                continue
            if len(words) >= 2:
                parts: list[str] = []
                for idx, word in enumerate(words):
                    escaped = re.escape(word)
                    if idx == 0 and glossary_key(word) in _SHORT_NAME_SKIP_PREFIXES:
                        parts.append(rf"{escaped}\.?")
                    else:
                        parts.append(escaped)
                _add_pattern(rf"(?<!\w){r'\s+'.join(parts)}(?!\w)")
            for word in words:
                key = glossary_key(word)
                if (
                    len(key) < 2
                    or key in _SHORT_NAME_STOPWORDS
                    or key in _SHORT_NAME_SKIP_PREFIXES
                    or key in _RUSSIAN_TITLES
                ):
                    continue
                if speaker_index.canonical_person_by_key.get(key) == canon_key:
                    _add_pattern(rf"(?<!\w){re.escape(word)}(?!\w)")
    return canonical_source, tuple(patterns)


def _text_mentions_canon_person(
    text: str,
    patterns: Sequence[re.Pattern[str]],
) -> bool:
    if not text or not patterns:
        return False
    return any(pattern.search(text) is not None for pattern in patterns)


def _build_book_speech_guides(
    document: CanonicalDocument,
    analyses: Sequence[ChapterAnalysis],
    results: Mapping[str, BlockProcessingResult],
    facts: Sequence[ContextFact],
    *,
    plans: Mapping[str, ContentPlan],
    numbers: Mapping[str, int],
    concepts: Sequence[TermConcept],
    speaker_index: _SpeakerIndex | None,
) -> tuple[dict[str, tuple[SpeechGuide, ...]], dict[str, frozenset[str]]]:
    """Build speech guides and return the markers shown in each section’s own guide."""
    if document.source_language.strip().lower() != "en":
        return {}, {}
    positions, blocks_by_id, prev_block_by_id, anchors_by_speaker, block_speakers = (
        _index_speech_style_context(document, facts, speaker_index)
    )
    content_sections = tuple(
        section for section in document.ordered_sections if section.id in numbers
    )

    def _resolve_title(
        section: DocumentSection,
        plan: ContentPlan | None,
        first_dialect_pos: tuple[int, int],
        dialect_block_ids: frozenset[str],
    ) -> str:
        if plan is None or speaker_index is None:
            return DEFAULT_SPEECH_GUIDE_TITLE
        speech_diffs = [item for item in plan.difficulties if item.kind == "speech_style"]
        if not speech_diffs:
            return DEFAULT_SPEECH_GUIDE_TITLE
        resolved_canons: set[str] = set()
        for difficulty in speech_diffs:
            position = _appearance(difficulty, positions)
            scene_key = _difficulty_scene_key(section.id, plan, position, positions)
            matched_keys, _ = _resolve_speech_style_speaker_keys(
                difficulty,
                section.id,
                plan,
                position,
                scene_key,
                positions=positions,
                blocks_by_id=blocks_by_id,
                prev_block_by_id=prev_block_by_id,
                anchors_by_speaker=anchors_by_speaker,
                block_speakers=block_speakers,
                speaker_index=speaker_index,
            )
            if len(matched_keys) != 1:
                return DEFAULT_SPEECH_GUIDE_TITLE
            resolved_canons.add(matched_keys[0])
        if len(resolved_canons) != 1:
            return DEFAULT_SPEECH_GUIDE_TITLE
        canon_key = next(iter(resolved_canons))
        for block_id in dialect_block_ids:
            other_speakers = block_speakers.get(block_id)
            if other_speakers and any(key != canon_key for key in other_speakers):
                return DEFAULT_SPEECH_GUIDE_TITLE

        canonical_source, patterns = _canon_person_source_patterns(canon_key, speaker_index)
        if canonical_source is None or not patterns:
            return DEFAULT_SPEECH_GUIDE_TITLE

        named_in_prior = any(
            _text_mentions_canon_person(block.text, patterns)
            for earlier in content_sections
            if earlier.order < section.order
            for block in earlier.ordered_blocks
        )
        if not named_in_prior:
            return DEFAULT_SPEECH_GUIDE_TITLE

        first_block_idx, first_char_offset = first_dialect_pos
        named_before_first_dialect = False
        for idx, block in enumerate(section.ordered_blocks):
            if idx < first_block_idx:
                if _text_mentions_canon_person(block.text, patterns):
                    named_before_first_dialect = True
                    break
            elif idx == first_block_idx:
                if _text_mentions_canon_person(block.text[:first_char_offset], patterns):
                    named_before_first_dialect = True
                break
        if not named_before_first_dialect:
            return DEFAULT_SPEECH_GUIDE_TITLE

        display_name = _speaker_name(
            canonical_source,
            concepts,
            analyses,
            document.target_language,
            document=document,
            section_order=section.order,
            block_order=section.ordered_blocks[first_block_idx].order,
            _index=speaker_index,
        )
        if not display_name:
            return DEFAULT_SPEECH_GUIDE_TITLE
        return f"Особенности разговорной речи: {display_name}"

    guides_by_section: dict[str, tuple[SpeechGuide, ...]] = {}
    explained_by_section: dict[str, frozenset[str]] = {}
    previously_shown: set[str] = set()
    for section in document.ordered_sections:
        if section.id not in numbers:
            continue
        guide = build_chapter_speech_guide(
            section,
            plan=plans.get(section.id),
            results=results,
            previously_shown_markers=frozenset(previously_shown),
            source_language=document.source_language,
            resolve_title=_resolve_title,
        )
        if guide is not None:
            guides_by_section[section.id] = (guide,)
            previously_shown.update(guide.explained_markers)
            explained_by_section[section.id] = guide.explained_markers
    return guides_by_section, explained_by_section


def _repeated_speech_style_ids(
    document: CanonicalDocument,
    analyses: Sequence[ChapterAnalysis],
    facts: Sequence[ContextFact],
    *,
    concepts: Sequence[TermConcept] = (),
    speaker_index: _SpeakerIndex | None = None,
    guide_explained_by_section: Mapping[str, frozenset[str]] | None = None,
    results: Mapping[str, BlockProcessingResult] = {},
) -> dict[str, frozenset[str]]:
    """Repeated speech-style difficulties of one speaker, by owning section.

    The same canonical person is one speaker across chapters, whether the fact is
    explicit, inferred, or recovered from block narrative or `required_points`.
    The earliest anchor wins, not the difficulty id. Difficulties whose markers
    are already covered by a chapter speech guide are dropped up front. Nameless
    non-multispeaker difficulties whose markers uniquely overlap one named speaker
    are merged into that speaker's group. Each speaker keeps at most
    `_SPEECH_STYLE_FIRST_SCENE_KEEP` difficulties in their first scene and at most
    `_SPEECH_STYLE_BOOK_CAP` across the book; remaining speakerless non-multispeaker
    difficulties are deduplicated by `_speech_style_lexemes`.
    """
    if speaker_index is None and concepts:
        speaker_index = _speaker_index(concepts, analyses, document.target_language, document)
    positions, blocks_by_id, prev_block_by_id, anchors_by_speaker, block_speakers = (
        _index_speech_style_context(document, facts, speaker_index)
    )
    sections_by_id = {section.id: section for section in document.ordered_sections}
    guide_dropped: set[tuple[str, str]] = set()
    speech_markers_by_id: dict[tuple[str, str], frozenset[str]] = {}
    grouped: dict[
        str,
        list[tuple[tuple[int, int, int, str], str, Difficulty, tuple[str, str | None]]],
    ] = {}
    speaker_section_markers: dict[tuple[str, str], set[str]] = {}
    speaker_book_markers: dict[str, set[str]] = {}
    nameless_entries: list[
        tuple[
            tuple[int, int, int, str],
            str,
            Difficulty,
            tuple[str, str | None],
            frozenset[str],
        ]
    ] = []
    for analysis in analyses:
        plan = analysis.content_plan
        if plan is None:
            continue
        section = sections_by_id.get(analysis.section_id)
        linked_by_diff = (
            linked_result_texts_by_difficulty(section, plan, results)
            if section is not None and results
            else {}
        )
        section_guide_markers = (
            guide_explained_by_section.get(analysis.section_id, frozenset())
            if guide_explained_by_section is not None
            else frozenset()
        )
        for difficulty in plan.difficulties:
            if difficulty.kind != "speech_style":
                continue
            extra_texts = tuple(
                text for _, text in linked_by_diff.get(difficulty.id, ())
            )
            speech_markers = difficulty_speech_markers(
                difficulty, extra_texts=extra_texts
            )
            speech_markers_by_id[(analysis.section_id, difficulty.id)] = speech_markers
            if (
                section_guide_markers
                and speech_markers
                and speech_markers <= section_guide_markers
            ):
                guide_dropped.add((analysis.section_id, difficulty.id))
                continue
            position = _appearance(difficulty, positions)
            scene_key = _difficulty_scene_key(analysis.section_id, plan, position, positions)
            matched_keys, fallback_keys = _resolve_speech_style_speaker_keys(
                difficulty,
                analysis.section_id,
                plan,
                position,
                scene_key,
                positions=positions,
                blocks_by_id=blocks_by_id,
                prev_block_by_id=prev_block_by_id,
                anchors_by_speaker=anchors_by_speaker,
                block_speakers=block_speakers,
                speaker_index=speaker_index,
            )
            overlap_markers = speech_markers or _speech_style_lexemes(difficulty)
            if matched_keys:
                for key in matched_keys:
                    grouped.setdefault(key, []).append(
                        (position, analysis.section_id, difficulty, scene_key)
                    )
                    if overlap_markers:
                        speaker_section_markers.setdefault(
                            (analysis.section_id, key), set()
                        ).update(overlap_markers)
                        speaker_book_markers.setdefault(key, set()).update(overlap_markers)
            elif len(fallback_keys) <= 1:
                nameless_entries.append(
                    (position, analysis.section_id, difficulty, scene_key, overlap_markers)
                )

    for position, section_id, difficulty, scene_key, overlap_markers in nameless_entries:
        target_keys: list[str] = []
        if overlap_markers:
            same_section_matches = [
                spk
                for (sec_id, spk), markers in speaker_section_markers.items()
                if sec_id == section_id and (markers & overlap_markers)
            ]
            if len(same_section_matches) == 1:
                target_keys = same_section_matches
            elif not same_section_matches:
                book_matches = [
                    spk
                    for spk, markers in speaker_book_markers.items()
                    if markers & overlap_markers
                ]
                if len(book_matches) == 1:
                    target_keys = book_matches
        if not target_keys:
            lexemes = _speech_style_lexemes(difficulty)
            if lexemes:
                target_keys = [f"lexeme:{lex}" for lex in sorted(lexemes)]
        for key in target_keys:
            grouped.setdefault(key, []).append(
                (position, section_id, difficulty, scene_key)
            )

    kept: set[tuple[str, str]] = set()
    later: set[tuple[str, str]] = set()
    for items in grouped.values():
        items.sort(key=lambda entry: entry[0])
        first_scene = items[0][3]
        first_scene_kept = 0
        speaker_kept = 0
        shown_lexemes: set[str] = set()
        for _, section_id, difficulty, scene_key in items:
            section_guide_markers = (
                guide_explained_by_section.get(section_id, frozenset())
                if guide_explained_by_section is not None
                else frozenset()
            )
            lexemes = _speech_style_lexemes(difficulty)
            speech_markers = speech_markers_by_id.get(
                (section_id, difficulty.id), frozenset()
            )
            combined = lexemes | speech_markers
            effective_lexemes = (
                combined - section_guide_markers if section_guide_markers else combined
            )
            if speaker_kept >= _SPEECH_STYLE_BOOK_CAP:
                later.add((section_id, difficulty.id))
            elif scene_key == first_scene and first_scene_kept < _SPEECH_STYLE_FIRST_SCENE_KEEP:
                kept.add((section_id, difficulty.id))
                first_scene_kept += 1
                speaker_kept += 1
                shown_lexemes.update(effective_lexemes)
            elif effective_lexemes and not (effective_lexemes & shown_lexemes):
                kept.add((section_id, difficulty.id))
                speaker_kept += 1
                shown_lexemes.update(effective_lexemes)
            else:
                later.add((section_id, difficulty.id))
    dropped: dict[str, set[str]] = {}
    for section_id, difficulty_id in guide_dropped | (later - kept):
        dropped.setdefault(section_id, set()).add(difficulty_id)
    return {section_id: frozenset(ids) for section_id, ids in dropped.items()}


def _block_positions(document: CanonicalDocument) -> dict[str, tuple[int, int]]:
    """Section index and block index for every block, in reading order."""
    positions: dict[str, tuple[int, int]] = {}
    for section_index, section in enumerate(document.ordered_sections):
        for block_index, block in enumerate(section.ordered_blocks):
            positions[block.id] = (section_index, block_index)
    return positions


def _appearance(
    difficulty: Difficulty,
    positions: Mapping[str, tuple[int, int]],
) -> tuple[int, int, int, str]:
    """Earliest anchor of a difficulty. An anchor outside the document sorts last."""
    ranked: list[tuple[int, int, int]] = []
    for anchor in difficulty.anchors:
        located = positions.get(anchor.block_id)
        if located is None:
            continue
        ranked.append((located[0], located[1], anchor.start))
    if not ranked:
        return (10**9, 10**9, 10**9, difficulty.id)
    section_index, block_index, start = min(ranked)
    return (section_index, block_index, start, difficulty.id)


def _overlaps(
    left: Sequence[SourceAnchor],
    right: Sequence[SourceAnchor],
) -> bool:
    """Whether two half-open anchor ranges share a block and an offset."""
    for anchor in left:
        for other in right:
            if (
                anchor.block_id == other.block_id
                and anchor.start < other.end
                and other.start < anchor.end
            ):
                return True
    return False


def _plan_without(plan: ContentPlan | None, dropped: frozenset[str]) -> ContentPlan | None:
    """Copy of `plan` without the dropped difficulties. The stored plan is not changed.

    Evidence that pointed at a dropped difficulty is left off the copy so the
    plan stays valid. Other difficulties and the speaker facts stay.
    """
    if plan is None or not dropped:
        return plan
    kept = tuple(item for item in plan.difficulties if item.id not in dropped)
    if len(kept) == len(plan.difficulties):
        return plan
    evidence = tuple(
        item for item in plan.before_you_read_evidence if item.difficulty_id not in dropped
    )
    return replace(plan, difficulties=kept, before_you_read_evidence=evidence)


def _features(
    document: CanonicalDocument,
    chapters: Mapping[str, ChapterLayout],
    analyses: Sequence[ChapterAnalysis],
    *,
    reader_level: str | None,
    english_help: bool,
) -> LayoutFeatures:
    """Layers and section keys that the finished chapters actually contain.

    `previously` is set only when there are at least 2 content chapters and at
    least one non-last content chapter has a non-empty `chapter_summary`.
    Chapter who-is-who lists are empty, so that section key is not set. Before
    You Read is a section key when a content chapter's analysis has entries,
    except on A2 without English help. Labels are the strings written on notes,
    not kind ids that lost their label. `has_notes` is true only when some note
    has a number. An unnumbered «Говорит …» note sets `has_speakers` and does
    not turn on the numbered-notes line.
    """
    units = [
        unit
        for chapter in chapters.values()
        for grouped in chapter.units.values()
        for unit in grouped
    ]
    notes = [item.note for unit in units for item in unit.notes]
    ordered_content = sorted(
        (chapter for chapter in chapters.values() if chapter.number is not None),
        key=lambda chapter: chapter.number or 0,
    )
    content_ids = {chapter.section_id for chapter in ordered_content}
    sections: set[str] = set()
    if len(ordered_content) >= 2:
        earlier_content_ids = {chapter.section_id for chapter in ordered_content[:-1]}
        if any(
            analysis.section_id in earlier_content_ids
            and isinstance(analysis.chapter_summary, str)
            and analysis.chapter_summary.strip()
            for analysis in analyses
        ):
            sections.add("previously")
    if any(chapter.who_is_who for chapter in chapters.values()):
        sections.add("who_is_who")
    if any(chapter.review for chapter in chapters.values()):
        sections.add("review")
    if any(chapter.speech_guides for chapter in chapters.values()):
        sections.add("speech_guide")
    if (reader_level != "a2" or english_help) and any(
        analysis.before_you_read and analysis.section_id in content_ids for analysis in analyses
    ):
        sections.add("before_you_read")
    is_non_story = getattr(
        document,
        "is_non_story_section",
        getattr(document, "is_front_matter", lambda _s: False),
    )
    content_sections = tuple(
        section
        for section in document.ordered_sections
        if not is_non_story(section) and not section.is_notes_only
    )
    is_a2_translation_book = (
        isinstance(reader_level, str)
        and reader_level.strip().lower() == "a2"
        and not english_help
    )
    words_before_last = (
        sum(
            len(_WORD_TOKEN_RE.findall(block.text))
            for section in content_sections[:-1]
            for block in textual_blocks(section)
        )
        if is_a2_translation_book and len(content_sections) >= 2
        else 0
    )
    def _chapter_translation_share(chapter_group: Sequence[ChapterLayout]) -> tuple[int, int]:
        section_by_id = {section.id: section for section in document.ordered_sections}
        translated_words = 0
        total_words = 0
        for chapter in chapter_group:
            section = section_by_id.get(chapter.section_id)
            if section is None:
                continue
            block_by_id = {block.id: block for block in section.ordered_blocks}
            for block_id, grouped_units in chapter.units.items():
                block = block_by_id.get(block_id)
                if block is None:
                    continue
                for unit in grouped_units:
                    words = len(_WORD_TOKEN_RE.findall(block.text[unit.start : unit.end]))
                    total_words += words
                    if unit.translation and unit.translation.strip():
                        translated_words += words
        return translated_words, total_words

    fades_translation = False
    if (
        is_a2_translation_book
        and len(ordered_content) >= 2
        and words_before_last >= _FADING_PROGRESSION_WORDS_THRESHOLD
    ):
        split = len(ordered_content) // 2
        early_tr, early_total = _chapter_translation_share(ordered_content[:split])
        late_tr, late_total = _chapter_translation_share(ordered_content[split:])
        if early_total > 0 and late_total > 0:
            early_ratio = early_tr / early_total
            late_ratio = late_tr / late_total
            fades_translation = early_ratio > 0 and (early_ratio - late_ratio) >= 0.10

    ipa_variants = frozenset(
        note.variant.strip().lower()
        for note in notes
        if note.ipa and note.variant and note.variant.strip()
    )
    return LayoutFeatures(
        has_translation=any(unit.translation for unit in units),
        has_notes=any(item.number is not None for unit in units for item in unit.notes),
        labels=frozenset(
            label
            for note in notes
            if not note.is_standalone_ipa
            for label in note.labels
        ),
        has_ipa=any(note.ipa for note in notes),
        has_poems=any(
            unit.lines and bool(unit.translation and unit.translation.strip())
            for unit in units
        ),
        has_speakers=any(
            item.note.origin == "speaker" for unit in units for item in unit.notes
        ),
        sections=frozenset(sections),
        fades_translation=fades_translation,
        ipa_variants=ipa_variants,
        has_standalone_ipa=any(note.is_standalone_ipa for note in notes),
        english_help=english_help,
    )


def _ipa_strings(chapters: Mapping[str, ChapterLayout]) -> tuple[str, ...]:
    """IPA strings carried by notes, in reading order."""
    return tuple(
        item.note.ipa
        for chapter in chapters.values()
        for grouped in chapter.units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.ipa
    )
