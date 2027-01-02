"""Notes for one block: hints, language notes, assistance, and pronunciation.

The projection does not persist anything. Difficulties whose `anchors` tuples
are equal share one note. A marker is an offset in the block text; notes
without one keep their original order after the notes that have one.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from linguary.application.analysis_merge import find_quote_span
from linguary.application.explained_expressions import _same_word, expression_words
from linguary.application.pronunciation_projection import PronunciationOccurrence
from linguary.application.validators.pronunciation import sanitize_pronunciation_gloss
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    DocumentBlock,
    GlossaryHint,
    LanguageNote,
)
from linguary.domain.content_plan import (
    ContentEvidence,
    ContentPlan,
    Difficulty,
    HelpEvidence,
    SourceAnchor,
    artifact_key,
)
from linguary.domain.learning import FragmentAssistance
from linguary.domain.pronunciation import GLOSSARY_PRONUNCIATION_ENTRY_PREFIX
from linguary.domain.pronunciation_normalize import pronunciation_lemma_key

KIND_LABELS: Mapping[str, str | None] = {
    "wordplay": "Игра слов.",
    "grammar": None,
    "idiom": None,
    "cultural_reference": None,
    "semantic_relation": None,
    "false_friend": "Ложный друг.",
    "speech_style": "Речь персонажа.",
    "parody": "Пародия.",
    "vocabulary": None,
}
_CANONICAL_KIND_LABELS = tuple(dict.fromkeys(v for v in KIND_LABELS.values() if v))
STANDALONE_IPA_LABEL = "Произношение."

_REFERENCE_COLON = "Языковая справка:"
_REFERENCE = "Языковая справка"
_EDITORIAL_TAILS = (
    "; вариант стоит проверить",
    ". Вариант стоит проверить.",
)
_UNCONFIRMED_WORDPLAY = (
    "Это можно заметить как возможную игру слов, но текст книги не подтверждает её прямо."
)
_UNCONFIRMED_WORDPLAY_TAIL = ", но текст книги не подтверждает её прямо"
_TAG_QUESTION_LABEL = "Вопрос построен без is it"
_TAG_QUESTION_REPLACEMENT = "Вопрос построен без Are there"
_AGREEMENT_NOTE_PREFIXES = (
    "разговорное подтверждение чужих слов",
    "говорящий соглашается и ссылается",
)
_SPEECH_VERB_NOTE = "помета к глаголу речи"
_SIGNAL_KINDS = frozenset(
    {"wordplay", "false_friend", "speech_style", "parody", "cultural_reference"}
)
_PARTICLES = frozenset(
    {
        "about",
        "across",
        "along",
        "around",
        "aside",
        "away",
        "back",
        "by",
        "down",
        "in",
        "off",
        "on",
        "out",
        "over",
        "through",
        "up",
    }
)
# `to his surprise` is a prepositional phrase, not `to` + verb.
_NOT_A_VERB_AFTER_TO = frozenset(
    {
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "his",
        "her",
        "my",
        "their",
        "our",
        "your",
        "its",
        "him",
        "them",
        "me",
        "us",
        "you",
        "it",
        "himself",
        "herself",
        "myself",
        "themselves",
        "ourselves",
        "yourself",
        "yourselves",
    }
)
_RESULTATIVE_PARTICLES = frozenset(
    {
        "open",
        "shut",
        "closed",
        "free",
        "loose",
        "clear",
        "clean",
        "dry",
        "flat",
        "short",
        "still",
        "tight",
        "wide",
    }
)
# Particles and the prepositions that introduce an object after the verb.
_PHRASE_PREPOSITIONS = (
    _PARTICLES
    | _RESULTATIVE_PARTICLES
    | frozenset(
        {"at", "for", "from", "into", "of", "onto", "to", "with", "without", "upon", "against"}
    )
)
# Irregular or alternating forms only. Regular -ed/-ing stays on `_same_word` / `_regular_ed_stem`.
_IRREGULAR_VERB_FORMS: Mapping[str, frozenset[str]] = {
    "be": frozenset({"am", "is", "are", "was", "were", "been", "being"}),
    "bear": frozenset({"bore", "borne", "born"}),
    "beat": frozenset({"beat", "beaten"}),
    "become": frozenset({"became"}),
    "begin": frozenset({"began", "begun", "beginning"}),
    "bend": frozenset({"bent"}),
    "bet": frozenset({"bet", "betted", "betting"}),
    "bind": frozenset({"bound"}),
    "bite": frozenset({"bit", "bitten", "biting"}),
    "bleed": frozenset({"bled"}),
    "blow": frozenset({"blew", "blown"}),
    "break": frozenset({"broke", "broken"}),
    "bring": frozenset({"brought"}),
    "build": frozenset({"built"}),
    "burn": frozenset({"burnt", "burned"}),
    "burst": frozenset({"burst"}),
    "buy": frozenset({"bought"}),
    "cast": frozenset({"cast"}),
    "catch": frozenset({"caught"}),
    "choose": frozenset({"chose", "chosen", "choosing"}),
    "cling": frozenset({"clung"}),
    "come": frozenset({"came", "coming"}),
    "cost": frozenset({"cost"}),
    "creep": frozenset({"crept"}),
    "cut": frozenset({"cut", "cutting"}),
    "deal": frozenset({"dealt"}),
    "dig": frozenset({"dug", "digging"}),
    "do": frozenset({"does", "did", "done", "doing"}),
    "draw": frozenset({"drew", "drawn"}),
    "dream": frozenset({"dreamt", "dreamed"}),
    "drink": frozenset({"drank", "drunk"}),
    "drive": frozenset({"drove", "driven", "driving"}),
    "eat": frozenset({"ate", "eaten"}),
    "fall": frozenset({"fell", "fallen"}),
    "feed": frozenset({"fed"}),
    "feel": frozenset({"felt"}),
    "fight": frozenset({"fought"}),
    "find": frozenset({"found"}),
    "flee": frozenset({"fled"}),
    "fling": frozenset({"flung"}),
    "fly": frozenset({"flew", "flown"}),
    "forbid": frozenset({"forbade", "forbad", "forbidden"}),
    "forget": frozenset({"forgot", "forgotten", "forgetting"}),
    "forgive": frozenset({"forgave", "forgiven", "forgiving"}),
    "freeze": frozenset({"froze", "frozen", "freezing"}),
    "get": frozenset({"got", "gotten", "getting"}),
    "give": frozenset({"gave", "given", "giving"}),
    "go": frozenset({"goes", "went", "gone", "going"}),
    "grind": frozenset({"ground"}),
    "grow": frozenset({"grew", "grown"}),
    "hang": frozenset({"hung", "hanged"}),
    "have": frozenset({"has", "had", "having"}),
    "hear": frozenset({"heard"}),
    "hide": frozenset({"hid", "hidden", "hiding"}),
    "hit": frozenset({"hit", "hitting"}),
    "hold": frozenset({"held"}),
    "hurt": frozenset({"hurt"}),
    "keep": frozenset({"kept"}),
    "kneel": frozenset({"knelt", "kneeled"}),
    "know": frozenset({"knew", "known"}),
    "lay": frozenset({"laid"}),
    "lead": frozenset({"led"}),
    "lean": frozenset({"leant", "leaned"}),
    "leap": frozenset({"leapt", "leaped"}),
    "learn": frozenset({"learnt", "learned"}),
    "leave": frozenset({"left", "leaving"}),
    "lend": frozenset({"lent"}),
    "let": frozenset({"let", "letting"}),
    "lie": frozenset({"lay", "lain", "lied", "lying"}),
    "light": frozenset({"lit", "lighted"}),
    "lose": frozenset({"lost", "losing"}),
    "make": frozenset({"made", "making"}),
    "mean": frozenset({"meant"}),
    "meet": frozenset({"met"}),
    "pay": frozenset({"paid"}),
    "put": frozenset({"put", "putting"}),
    "read": frozenset({"read"}),
    "ride": frozenset({"rode", "ridden", "riding"}),
    "ring": frozenset({"rang", "rung"}),
    "rise": frozenset({"rose", "risen", "rising"}),
    "run": frozenset({"ran", "running"}),
    "say": frozenset({"said"}),
    "see": frozenset({"saw", "seen"}),
    "seek": frozenset({"sought"}),
    "sell": frozenset({"sold"}),
    "send": frozenset({"sent"}),
    "set": frozenset({"set", "setting"}),
    "shake": frozenset({"shook", "shaken", "shaking"}),
    "shine": frozenset({"shone", "shined", "shining"}),
    "shoot": frozenset({"shot"}),
    "show": frozenset({"showed", "shown"}),
    "shrink": frozenset({"shrank", "shrunk"}),
    "shut": frozenset({"shut", "shutting"}),
    "sing": frozenset({"sang", "sung"}),
    "sink": frozenset({"sank", "sunk"}),
    "sit": frozenset({"sat", "sitting"}),
    "sleep": frozenset({"slept"}),
    "slide": frozenset({"slid", "sliding"}),
    "sling": frozenset({"slung"}),
    "slit": frozenset({"slit", "slitting"}),
    "smell": frozenset({"smelt", "smelled"}),
    "speak": frozenset({"spoke", "spoken"}),
    "speed": frozenset({"sped", "speeded"}),
    "spell": frozenset({"spelt", "spelled"}),
    "spend": frozenset({"spent"}),
    "spill": frozenset({"spilt", "spilled"}),
    "spin": frozenset({"spun", "spinning"}),
    "spit": frozenset({"spat", "spitting"}),
    "split": frozenset({"split", "splitting"}),
    "spoil": frozenset({"spoilt", "spoiled"}),
    "spread": frozenset({"spread"}),
    "spring": frozenset({"sprang", "sprung"}),
    "stand": frozenset({"stood"}),
    "steal": frozenset({"stole", "stolen"}),
    "stick": frozenset({"stuck"}),
    "sting": frozenset({"stung"}),
    "stink": frozenset({"stank", "stunk"}),
    "stride": frozenset({"strode", "stridden", "striding"}),
    "strike": frozenset({"struck", "stricken", "striking"}),
    "swear": frozenset({"swore", "sworn"}),
    "sweep": frozenset({"swept"}),
    "swell": frozenset({"swelled", "swollen"}),
    "swim": frozenset({"swam", "swum", "swimming"}),
    "swing": frozenset({"swung"}),
    "take": frozenset({"took", "taken", "taking"}),
    "teach": frozenset({"taught"}),
    "tear": frozenset({"tore", "torn"}),
    "tell": frozenset({"told"}),
    "think": frozenset({"thought"}),
    "throw": frozenset({"threw", "thrown"}),
    "tread": frozenset({"trod", "trodden"}),
    "understand": frozenset({"understood"}),
    "wake": frozenset({"woke", "woken", "waked", "waking"}),
    "wear": frozenset({"wore", "worn"}),
    "weep": frozenset({"wept"}),
    "win": frozenset({"won", "winning"}),
    "wind": frozenset({"wound", "winded"}),
    "wring": frozenset({"wrung"}),
    "write": frozenset({"wrote", "written", "writing"}),
}
_IRREGULAR_TO_BASE: Mapping[str, str] = {
    form: base
    for base, forms in _IRREGULAR_VERB_FORMS.items()
    for form in forms
    if form not in _IRREGULAR_VERB_FORMS
}
_LEADING_TRANSLATION_BREAKS = frozenset(".!?—–-:;")
_APOSTROPHE_CHARS = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
_SURFACE_WORD = re.compile(r"\w+(?:'\w+)*")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_GROUNDING_WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*", re.UNICODE)
_GROUNDING_OUTER_PUNCT = ".,;:!?\"«»“”()[]"
_HINT_STOPWORDS = frozenset(
    {
        "the", "and", "for", "but", "nor", "yet", "not",
        "with", "from", "into", "onto", "upon", "than", "then",
        "that", "this", "these", "those",
        "you", "your", "yours", "she", "her", "hers", "him", "his",
        "its", "our", "ours", "they", "them", "their", "theirs",
        "who", "whom", "whose", "which", "what",
        "are", "was", "were", "been", "being", "have", "has", "had",
        "does", "did", "will", "would", "shall", "should", "can", "could",
        "may", "might", "must",
        "one", "ones", "two", "some", "any", "all", "very", "too", "also",
        "out", "off", "over", "under", "down", "back", "here", "there", "where", "when",
        "just", "much", "more", "most", "only", "even", "still", "now", "well",
        "good", "long", "time", "way", "man", "day", "thing",
        "take", "took", "make", "made", "get", "got", "go", "went",
        "come", "came", "give", "gave", "keep", "kept", "put", "set",
        "say", "said", "look", "see", "saw",
        "something", "someone", "somebody", "anything", "anyone", "oneself",
    }
)
_IRREGULAR_FORM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("fling", "flung"),
    ("creep", "crept"),
    ("swear", "swore", "sworn"),
    ("wear", "wore", "worn"),
    ("bleed", "bled"),
    ("catch", "caught"),
    ("tear", "tore", "torn"),
    ("buy", "bought"),
    ("die", "died", "dying"),
    ("mouse", "mice"),
    ("knife", "knives"),
    ("bring", "brought"),
    ("think", "thought"),
    ("teach", "taught"),
    ("fight", "fought"),
    ("seek", "sought"),
    ("freeze", "froze", "frozen"),
    ("break", "broke", "broken"),
    ("choose", "chose", "chosen"),
    ("speak", "spoke", "spoken"),
    ("steal", "stole", "stolen"),
    ("cling", "clung"),
    ("sting", "stung"),
    ("swing", "swung"),
    ("kneel", "knelt"),
    ("leap", "leapt"),
    ("sweep", "swept"),
    ("weep", "wept"),
    ("flee", "fled"),
    ("slide", "slid"),
    ("strike", "struck"),
    ("shrink", "shrank", "shrunk"),
    ("sink", "sank", "sunk"),
    ("spring", "sprang", "sprung"),
    ("hang", "hung"),
    ("dig", "dug"),
    ("spin", "spun"),
    ("stick", "stuck"),
    ("wind", "wound"),
    ("bind", "bound"),
    ("shoot", "shot"),
    ("child", "children"),
    ("foot", "feet"),
    ("tooth", "teeth"),
    ("goose", "geese"),
)
_IRREGULAR_LEMMA: dict[str, str] = {
    form: group[0]
    for group in _IRREGULAR_FORM_GROUPS
    for form in group
}
_ONE_SLOT = "one's"
_REFLEXIVE_SLOT = "oneself"
_REFLEXIVE_PRONOUNS = frozenset(
    {
        "myself",
        "yourself",
        "himself",
        "herself",
        "itself",
        "ourselves",
        "yourselves",
        "themselves",
        "oneself",
    }
)
_OBJECT_SLOTS = frozenset({"someone", "somebody", "something", "sb", "sth"})
_PERSONAL_OBJECT_WORDS = frozenset(
    {"me", "you", "him", "her", "it", "us", "them", "someone", "somebody", "sb"}
)
_THING_OBJECT_WORDS = frozenset({"it", "them", "this", "that", "something", "sth"})
_PLACEHOLDER_SLOTS = _OBJECT_SLOTS | frozenset({_ONE_SLOT, _REFLEXIVE_SLOT})
_INDIRECT_OBJECT_PRONOUNS = frozenset(
    {"me", "you", "him", "her", "it", "us", "them"}
)
_OBJECT_DETERMINER_FILLERS = frozenset(
    {
        "a",
        "an",
        "the",
        "my",
        "your",
        "his",
        "her",
        "its",
        "our",
        "their",
        "this",
        "that",
        "these",
        "those",
        "some",
        "any",
        "no",
        "own",
        "much",
        "more",
        "little",
        "less",
        "many",
        "enough",
        "good",
        "bad",
        "better",
        "worse",
        "extra",
    }
)
_NON_VERB_ED_WORDS = frozenset(
    {
        # Compound nouns ending in -shed / -bed
        "broomshed",
        "woodshed",
        "watershed",
        "bloodshed",
        "toolshed",
        "cowshed",
        "boatshed",
        "flowerbed",
        "riverbed",
        "seedbed",
        "sunbed",
        "deathbed",
        "hotbed",
        "seabed",
        "streambed",
        "sickbed",
        "daybed",
        "flatbed",
        "roadbed",
        # Non-verbs and irregular past forms ending in -red / -ped / -ed
        "hundred",
        "kindred",
        "hatred",
        "sacred",
        "biped",
        "moped",
        "infrared",
        "wicked",
        "naked",
        "ragged",
        "rugged",
        "crooked",
        "jagged",
        "beloved",
        "wretched",
        "dogged",
        "legged",
        "winged",
        "horned",
        "bearded",
        "haired",
        "eyed",
        "handed",
        "hearted",
        "minded",
        "headed",
        "faced",
        "footed",
        "sided",
        "moustached",
        "mustached",
        "spectacled",
        "talented",
        "gifted",
        "skilled",
        "ashamed",
        "shed",
        "bed",
        "red",
        "fed",
        "led",
        "fled",
        "bled",
        "bred",
        "sped",
        "wed",
        "sled",
        "shred",
        "tread",
    }
)
_ALWAYS_CAPITALIZED_IPA_WORDS = frozenset(
    {
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "christmas",
        "easter",
        "english",
        "british",
        "irish",
        "scottish",
        "welsh",
        "gaelic",
        "french",
        "german",
        "latin",
        "greek",
        "i",
    }
)
_DOUBLED_CONSONANTS = frozenset("bdgmnprt")
_LE_CONSONANTS = frozenset("bcdfgkpstz")
_SILENT_E_TAILS = (
    "v",
    "c",
    "dg",
    "cg",
    "u",
    "chang",
    "rang",
    "plung",
    "lung",
    "spong",
    "hing",
    "fring",
    "cring",
    "sing",
    "ting",
    "eng",
    "rg",
)
_SILENT_E_SYLLABLES = (
    "at",
    "ut",
    "ad",
    "id",
    "od",
    "ud",
    "cap",
    "shap",
    "scrap",
    "drap",
    "elop",
    "scop",
    "ok",
    "uk",
    "um",
    "ir",
    "or",
    "in",
    "it",
)
_NO_SILENT_E_WORDS = frozenset(
    {
        "visit",
        "limit",
        "credit",
        "edit",
        "vomit",
        "orbit",
        "habit",
        "merit",
        "profit",
        "spirit",
        "exhibit",
        "prohibit",
        "inherit",
        "deposit",
        "murmur",
        "augur",
        "favor",
        "favour",
        "honor",
        "honour",
        "labor",
        "labour",
        "color",
        "colour",
        "humor",
        "humour",
        "rumor",
        "rumour",
        "vapor",
        "vapour",
        "harbor",
        "harbour",
        "neighbor",
        "neighbour",
        "mirror",
        "terror",
        "horror",
        "error",
        "motor",
        "doctor",
        "factor",
        "actor",
        "author",
        "tutor",
        "tailor",
        "sailor",
        "anchor",
    }
)
_DASHES = ("—", "–", "-")
_RU_TOKEN = re.compile(r"[А-Яа-яЁё]+|[,;]")
_RU_INFINITIVE_ENDINGS = ("ть", "ться", "ти", "тись", "чь", "чься")
_RU_CONJUNCTIONS = frozenset({"и", "или", "да", "а", "но", "либо"})
_RU_PREPOSITIONS = frozenset(
    {
        "в",
        "во",
        "на",
        "за",
        "из",
        "изо",
        "к",
        "ко",
        "от",
        "ото",
        "по",
        "под",
        "подо",
        "над",
        "надо",
        "перед",
        "передо",
        "через",
        "с",
        "со",
        "у",
        "о",
        "об",
        "обо",
        "про",
        "для",
        "без",
        "безо",
        "до",
        "при",
        "сквозь",
        "между",
        "среди",
        "около",
        "вокруг",
        "после",
        "кроме",
        "вместо",
        "сверх",
    }
)
_RU_IRREGULAR = {
    "хихикнул": "хихикать",
    "хихикнула": "хихикать",
    "хихикнуло": "хихикать",
    "хихикнули": "хихикать",
    "поплелся": "поплестись",
    "поплелась": "поплестись",
    "поплелось": "поплестись",
    "поплелись": "поплестись",
    "пошел": "пойти",
    "пошла": "пойти",
    "пошло": "пойти",
    "пошли": "пойти",
}
_RU_PARTICLES = frozenset({"не", "ни"})
_RU_COMMON_ADVERBS = frozenset(
    {
        "очень",
        "сразу",
        "вдруг",
        "едва",
        "чуть",
        "почти",
        "совсем",
        "вновь",
        "опять",
        "снова",
        "всегда",
        "иногда",
        "никогда",
        "часто",
        "редко",
        "вперед",
        "назад",
        "вверх",
        "вниз",
        "прочь",
        "домой",
        "наружу",
        "внутрь",
        "рядом",
        "вместе",
        "наотрез",
        "вслух",
        "шепотом",
        "молча",
        "украдкой",
        "исподлобья",
        "исподтишка",
        "стремглав",
        "кубарем",
        "наспех",
        "назло",
        "напрочь",
        "попросту",
        "слишком",
        "уже",
        "еще",
        "все",
        "тут",
        "там",
        "здесь",
        "теперь",
        "потом",
        "затем",
    }
)
_RU_NON_ADVERB_O_E_NOUNS = frozenset(
    {
        "окно",
        "слово",
        "дело",
        "место",
        "небо",
        "море",
        "поле",
        "лицо",
        "тело",
        "утро",
        "лето",
        "сердце",
        "солнце",
        "дерево",
        "зеркало",
        "письмо",
        "кольцо",
        "крыло",
        "кресло",
        "масло",
        "платье",
        "стекло",
        "число",
        "ведро",
        "село",
        "мясо",
        "вино",
        "кино",
        "пальто",
        "радио",
        "метро",
        "фото",
        "жилье",
        "ружье",
        "белье",
        "копье",
        "зверье",
        "перо",
        "ребро",
        "бедро",
        "ядро",
        "древо",
        "чудо",
        "золото",
        "серебро",
        "железо",
        "молоко",
        "яблоко",
        "облако",
        "колено",
        "плечо",
        "веко",
        "горло",
        "брюхо",
        "пузо",
        "рыло",
        "жало",
        "шило",
        "мыло",
        "сало",
        "тесто",
        "гнездо",
        "судно",
        "добро",
    }
)
_RU_NON_VERB_PAST = frozenset(
    {
        "метел",
        "петел",
        "весел",
        "орел",
        "котел",
        "козел",
        "осел",
        "факел",
        "ангел",
        "дятел",
        "пепел",
        "предел",
        "отдел",
        "раздел",
        "прицел",
        "стул",
        "караул",
        "канал",
        "финал",
        "метал",
        "металл",
        "пенал",
        "бокал",
        "кинжал",
        "причал",
        "провал",
        "обвал",
        "завал",
        "журнал",
        "сигнал",
        "подвал",
        "вокзал",
        "кристалл",
        "портал",
        "квартал",
        "генерал",
        "адмирал",
        "минерал",
        "скал",
        "шкал",
        "зал",
        "вал",
        "бал",
        "пол",
        "стол",
        "ствол",
        "узел",
        "чехол",
        "купол",
        "символ",
        "идол",
        "титул",
        "мускул",
        "капсул",
        "формул",
        "смысл",
        "замысел",
        "умысел",
        "вымысел",
        "глагол",
        "посол",
        "укол",
        "раскол",
        "протокол",
    }
)
_RU_PAST = (
    ("нулись", "нуться"),
    ("нулась", "нуться"),
    ("нулось", "нуться"),
    ("нулся", "нуться"),
    ("лись", "ться"),
    ("лась", "ться"),
    ("лось", "ться"),
    ("лся", "ться"),
    ("нули", "нуть"),
    ("нула", "нуть"),
    ("нуло", "нуть"),
    ("нул", "нуть"),
    ("или", "ить"),
    ("ила", "ить"),
    ("ил", "ить"),
    ("ели", "еть"),
    ("ела", "еть"),
    ("ел", "еть"),
    ("али", "ать"),
    ("ала", "ать"),
    ("ал", "ать"),
    ("яли", "ять"),
    ("яла", "ять"),
    ("ял", "ять"),
    ("ыли", "ыть"),
    ("ыла", "ыть"),
    ("ыл", "ыть"),
)
_TAUTOLOGY_WORD_RE = re.compile(r"[а-яa-z0-9]+")
_TAUTOLOGY_FILLER_STEMS = (
    "люд",
    "человек",
    "вещ",
    "предмет",
    "мест",
    "действ",
    "состоян",
    "явлен",
    "процесс",
    "буквал",
    "означ",
    "значен",
    "слов",
    "выражен",
    "глагол",
    "форм",
)
_TAUTOLOGY_FILLER_EXACT = frozenset(
    {"это", "здесь", "тут", "то", "есть", "просто", "значит", "значат"}
)


@dataclass(frozen=True, slots=True)
class LayoutNote:
    """One block note before display numbering is assigned.

    `labels` are separate kind names. Only wordplay, false friend, speech style,
    and parody are shown; other kinds stay in `difficulty_kinds`. `marker_end`
    is an offset into the block text.
    """

    labels: tuple[str, ...]
    term: str | None
    ipa: str | None
    variant: str | None
    body: tuple[str, ...]
    marker_end: int | None
    origin: str
    difficulty_kinds: tuple[str, ...]
    ipa_form: str | None = None
    is_standalone_ipa: bool = False
    body_language: str | None = None
    source_span: tuple[int, int] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class _Draft:
    """One source item before equal-anchor difficulties are collapsed."""

    label_ids: tuple[str, ...]
    kind_ids: tuple[str, ...]
    term: str | None
    ipa: str | None
    variant: str | None
    body: tuple[str, ...]
    marker_end: int | None
    origin: str
    anchors: tuple[SourceAnchor, ...] | None
    ipa_form: str | None = None
    explicit_labels: tuple[str, ...] = ()
    is_standalone_ipa: bool = False
    body_language: str | None = None
    source_span: tuple[int, int] | None = None


@dataclass(slots=True)
class _PronunciationTarget:
    """One base note draft paired with its block spans for IPA attachment."""

    draft: _Draft
    spans: tuple[tuple[int, int], ...]
    original: str | None = None
    assistance_kind: str | None = None


def collect_block_notes_and_standalone_candidates(
    block: DocumentBlock,
    result: BlockProcessingResult,
    plan: ContentPlan | None,
    pronunciations: Sequence[PronunciationOccurrence],
    *,
    english_help: bool = False,
    dropped_difficulty_ids: frozenset[str] = frozenset(),
    suppressed_hint_indices: frozenset[int] = frozenset(),
    stripped_hint_indices: frozenset[int] = frozenset(),
    suppressed_note_indices: frozenset[int] = frozenset(),
    seen_ipa_lemmas: set[str] | None = None,
    source_language: str | None = None,
    target_language: str | None = None,
    attach_hint_ipa_filter: Callable[[PronunciationOccurrence], bool] | None = None,
) -> tuple[tuple[LayoutNote, ...], tuple[PronunciationOccurrence, ...]]:
    """Collect base notes (with merged IPA) and non-overlapping standalone IPA candidates."""
    evidences = _evidences(result)
    known = {} if plan is None else {item.id: item for item in plan.difficulties}
    requires_hints = result.treatment.requires_glossary_hints or any(
        mode.requires_glossary_hints for mode in result.segment_treatments
    )
    visible_hints: list[tuple[GlossaryHint, bool]] = []
    omitted_hints: list[GlossaryHint] = []
    for index, hint in enumerate(result.glossary_hints):
        if index in suppressed_hint_indices:
            omitted_hints.append(hint)
            continue
        only_dropped = _hint_only_dropped(hint, result.block_id, evidences, dropped_difficulty_ids)
        if only_dropped and not requires_hints:
            omitted_hints.append(hint)
            continue
        visible_hints.append((hint, only_dropped or index in stripped_hint_indices))
    visible_notes: list[LanguageNote] = []
    for index, note in enumerate(result.language_notes):
        if index in suppressed_note_indices:
            continue
        if _note_only_dropped(note, evidences, dropped_difficulty_ids):
            continue
        visible_notes.append(note)
    deduped_assistances = _deduplicate_fragment_assistances(
        [a for a in result.fragment_assistances if a.resolved and a.difficulty_id not in dropped_difficulty_ids],
        block.id, block.text, known,
    )
    preferred_spans = _preferred_hint_spans(block, result)
    visible_hints = _suppress_hints_covered_by_notes(
        block, result, visible_hints, visible_notes, evidences, known,
        dropped_difficulty_ids=dropped_difficulty_ids, preferred_spans=preferred_spans,
        visible_assistances=deduped_assistances,
    )
    hint_targets: list[_PronunciationTarget] = []
    for hint, strip_note in visible_hints:
        h_draft, h_span = _hint_draft_with_span(
            hint,
            None,
            block.text,
            result.block_id,
            evidences,
            known,
            result.treatment,
            strip_note=strip_note,
            dropped_difficulty_ids=dropped_difficulty_ids,
            preferred_spans=preferred_spans,
        )
        if h_draft is None:
            continue
        hint_targets.append(
            _PronunciationTarget(
                draft=h_draft,
                spans=() if h_span is None else (h_span,),
                original=hint.original,
            )
        )
    secondary_targets: list[_PronunciationTarget] = []
    for note in visible_notes:
        n_draft, n_span = _note_draft_with_span(
            note,
            block.text,
            evidences,
            known,
            dropped_difficulty_ids=dropped_difficulty_ids,
        )
        secondary_targets.append(
            _PronunciationTarget(
                draft=n_draft,
                spans=() if n_span is None else (n_span,),
            )
        )
    for assistance in deduped_assistances:
        a_draft = _assistance_draft(
            assistance,
            block.id,
            known,
            english_help=english_help,
            source_language=source_language,
            target_language=target_language,
            block_text=block.text,
        )
        a_spans = _assistance_marker_spans(assistance, block.id, block.text, a_draft.marker_end)
        secondary_targets.append(
            _PronunciationTarget(
                draft=a_draft,
                spans=a_spans,
                assistance_kind=assistance.kind,
            )
        )
    excluded_hints_meta: list[tuple[GlossaryHint, tuple[int, int] | None, int | None]] = []
    for hint in omitted_hints:
        raw_ids = _ids_for(evidences, _hint_evidence_keys(hint, result.block_id))
        anchor_spans = _hint_anchor_spans(raw_ids, known, result.block_id)
        e_span = find_hint_marker_span(
            block.text,
            hint.original,
            anchor_spans=anchor_spans,
            preferred_spans=preferred_spans,
        )
        e_marker = (
            None
            if e_span is None
            else _trim_terminal_punctuation(block.text, e_span[0], e_span[1])
        )
        excluded_hints_meta.append((hint, e_span, e_marker))
    unmatched = _attach_pronunciations(
        hint_targets,
        secondary_targets,
        pronunciations,
        block.id,
        excluded_hints=excluded_hints_meta,
        block_text=block.text,
        seen_ipa_lemmas=seen_ipa_lemmas,
        attach_hint_ipa_filter=attach_hint_ipa_filter,
    )
    drafts = [*(target.draft for target in hint_targets), *(target.draft for target in secondary_targets)]
    notes = [
        note
        for note in _collapse(
            drafts,
            plan,
            source_language=source_language,
            target_language=target_language,
        )
        if note.body or note.ipa
    ]
    return tuple(sorted(notes, key=_marker_key)), unmatched


def finalize_block_notes_with_standalone(
    base_notes: Sequence[LayoutNote],
    standalone: Sequence[PronunciationOccurrence],
    *,
    english_help: bool = False,
    gloss_lookup: Callable[[PronunciationOccurrence], str | None] | None = None,
) -> tuple[LayoutNote, ...]:
    """Append selected standalone IPA occurrences to `base_notes` in marker order."""
    if not standalone:
        return tuple(sorted(base_notes, key=_marker_key))
    extra = [
        note
        for item in standalone
        if (note := _note_from((_pronunciation_draft(item, english_help=english_help, gloss_lookup=gloss_lookup),), None)).body or note.ipa
    ]
    return tuple(sorted((*base_notes, *extra), key=_marker_key))


def block_notes(
    block: DocumentBlock,
    result: BlockProcessingResult,
    plan: ContentPlan | None,
    pronunciations: Sequence[PronunciationOccurrence],
    *,
    english_help: bool = False,
    dropped_difficulty_ids: frozenset[str] = frozenset(),
    suppressed_hint_indices: frozenset[int] = frozenset(),
    stripped_hint_indices: frozenset[int] = frozenset(),
    suppressed_note_indices: frozenset[int] = frozenset(),
    standalone_ipa_filter: Callable[[PronunciationOccurrence], bool] | None = None,
    seen_ipa_lemmas: set[str] | None = None,
    source_language: str | None = None,
    target_language: str | None = None,
    attach_hint_ipa_filter: Callable[[PronunciationOccurrence], bool] | None = None,
    gloss_lookup: Callable[[PronunciationOccurrence], str | None] | None = None,
) -> tuple[LayoutNote, ...]:
    """Project help for `block` into notes ordered by marker.

    Glossary hints, language notes, and resolved assistance keep the order
    they have on `result`. A pronunciation that matches or falls within a hint,
    language note, or resolved assistance merges into it without creating a
    second footnote on the same span. Any other pronunciation of this block
    follows them. `origin` is `glossary_hint`, `language_note`, `assistance`, or
    `pronunciation`. Items backed exclusively by `dropped_difficulty_ids` are
    omitted (for `GLOSSARY_ONLY`, a hint keeps its translation without the
    repeated dialect note). Hints in `suppressed_hint_indices` and language
    notes in `suppressed_note_indices` are skipped without mutating `result`;
    hints in `stripped_hint_indices` drop their explanatory note text while
    preserving `artifact_key` linkage. Empty notes are omitted before numbering.
    """
    base_notes, unmatched = collect_block_notes_and_standalone_candidates(
        block,
        result,
        plan,
        pronunciations,
        english_help=english_help,
        dropped_difficulty_ids=dropped_difficulty_ids,
        suppressed_hint_indices=suppressed_hint_indices,
        stripped_hint_indices=stripped_hint_indices,
        suppressed_note_indices=suppressed_note_indices,
        seen_ipa_lemmas=seen_ipa_lemmas,
        source_language=source_language,
        target_language=target_language,
        attach_hint_ipa_filter=attach_hint_ipa_filter,
    )
    selected = (
        unmatched
        if standalone_ipa_filter is None
        else tuple(item for item in unmatched if standalone_ipa_filter(item))
    )
    return finalize_block_notes_with_standalone(
        base_notes,
        selected,
        english_help=english_help,
        gloss_lookup=gloss_lookup,
    )


_LEADING_ARTICLES = frozenset({"a", "an", "the"})
_PROTECTED_ARTICLE_PHRASES = frozenset(
    {"a bit", "a few", "a little", "a lot", "a while", "a dozen", "the same", "the other", "the rest"}
)


def vocabulary_dedup_key(original: str) -> str:
    """Normalized lemma-like key for book-wide glossary hint deduplication."""
    words = expression_words(original)
    if not words:
        return original.strip().casefold()
    if len(words) >= 2 and words[0] == "to" and words[1] not in _NOT_A_VERB_AFTER_TO:
        words = words[1:]
    elif (
        len(words) >= 2
        and words[0] in _LEADING_ARTICLES
        and " ".join(words) not in _PROTECTED_ARTICLE_PHRASES
        and words[1] not in _IRREGULAR_TO_BASE
    ):
        words = words[1:]
    head = _canonical_vocab_word(words[0])
    if len(words) == 1:
        return head
    return " ".join((head, *words[1:]))


_SAFE_ADVERB_SUFFIX_FOLDS: tuple[tuple[str, str], ...] = (
    ("ously", "ous"),
    ("fully", "ful"),
    ("lessly", "less"),
)


def _fold_safe_adverb_word(word: str) -> str:
    for suffix, replacement in _SAFE_ADVERB_SUFFIX_FOLDS:
        if len(word) > len(suffix) + 1 and word.endswith(suffix):
            return f"{word[: -len(suffix)]}{replacement}"
    return word


def adverb_dedup_key(original: str) -> str:
    """Dedup key extending `vocabulary_dedup_key` with safe `-ously`/`-fully`/`-lessly` folding.

    Kept separate from `vocabulary_dedup_key` so `is_core_a2_word` checks never conflate
    B1-B2 `-ly` adverbs with simpler CEFR A2 roots.
    """
    base = vocabulary_dedup_key(original)
    if not base:
        return ""
    tokens = base.split()
    if len(tokens) == 1:
        return _fold_safe_adverb_word(tokens[0])
    return " ".join(_fold_safe_adverb_word(token) for token in tokens)


def _normalize_uk_us_term_word(word: str) -> str:
    """Fold UK `-ise`/`-yse`/`-isation` spellings (and inflections) onto `-ize`/`-yze`/`-ization`."""
    if len(word) < 5 or word.startswith("pris"):
        return word
    if word.endswith("iz") and not word.endswith(("quiz", "whiz", "biz")):
        return f"{word}e"
    if word.endswith("yz"):
        return f"{word}e"
    if len(word) < 6:
        return word
    for uk_suffix, us_suffix in (
        ("isations", "izations"),
        ("isation", "ization"),
        ("ising", "izing"),
        ("ised", "ized"),
        ("ises", "izes"),
        ("ise", "ize"),
        ("ysing", "yzing"),
        ("ysed", "yzed"),
        ("yses", "yzes"),
        ("yse", "yze"),
    ):
        if word.endswith(uk_suffix):
            return f"{word[:-len(uk_suffix)]}{us_suffix}"
    return word


def fold_uk_us_vocab_key(text: str) -> str:
    """Compute `adverb_dedup_key` with UK/US `-ise`/`-ize` spelling normalization."""
    words = expression_words(text)
    if not words:
        return ""
    pre_folded = " ".join(_normalize_uk_us_term_word(word) for word in words)
    base_key = adverb_dedup_key(pre_folded)
    if not base_key:
        return ""
    return " ".join(_normalize_uk_us_term_word(token) for token in base_key.split())


def _canonical_vocab_word(word: str) -> str:
    if word in _IRREGULAR_VERB_FORMS:
        return word
    irregular = _IRREGULAR_TO_BASE.get(word)
    if irregular is not None:
        return irregular
    ed = _regular_ed_stem(word)
    if ed is not None:
        return ed
    if len(word) > 5 and word.endswith("ing"):
        stem = word[:-3]
        if (
            len(stem) >= 4
            and stem[-1] == stem[-2]
            and stem[-1] in _DOUBLED_CONSONANTS
            and _is_vowel(stem, -3)
            and not _is_vowel(stem, -4)
        ):
            return stem[:-1]
        if _magic_e(stem):
            return stem + "e"
        return stem
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("shes", "ches", "xes", "zes", "sses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "os", "as")):
        return word[:-1]
    return word


def _hint_evidence_keys(hint: GlossaryHint, block_id: str) -> set[str]:
    content = {"original": hint.original, "translation": hint.translation, "note": hint.note}
    return {
        artifact_key("glossary_hint.note", block_id, content),
        artifact_key("glossary_hint.translation", block_id, content),
    }


def _note_evidence_key(note: LanguageNote) -> str:
    content = {
        "original_excerpt": note.original_excerpt,
        "note": note.note,
        "translated_excerpt": note.translated_excerpt,
    }
    return artifact_key("language_note.note", note.block_id, content)


def _hint_only_dropped(
    hint: GlossaryHint,
    block_id: str,
    evidences: Sequence[HelpEvidence],
    dropped: frozenset[str],
) -> bool:
    if not dropped:
        return False
    ids = _ids_for(evidences, _hint_evidence_keys(hint, block_id))
    return bool(ids) and set(ids) <= dropped


def _note_only_dropped(
    note: LanguageNote,
    evidences: Sequence[HelpEvidence],
    dropped: frozenset[str],
) -> bool:
    if not dropped:
        return False
    ids = _ids_for(evidences, {_note_evidence_key(note)})
    return bool(ids) and set(ids) <= dropped


def _evidences(result: BlockProcessingResult) -> tuple[HelpEvidence, ...]:
    """Help evidence stored on the result. An empty result has none."""
    evidence = result.content_evidence
    if not isinstance(evidence, ContentEvidence):
        return ()
    return tuple(item for item in evidence.evidence if isinstance(item, HelpEvidence))


_REPHRASE_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "that",
        "with",
        "for",
        "was",
        "were",
        "had",
        "his",
        "her",
        "him",
        "she",
        "you",
        "not",
        "but",
        "all",
        "are",
        "has",
        "have",
        "from",
        "this",
        "they",
        "into",
        "very",
        "just",
        "when",
        "then",
        "what",
        "out",
        "about",
    }
)
_REPHRASE_DASH_RE = re.compile(r"[—–-]+")
_REPHRASE_SPACE_RE = re.compile(r"\s+")
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?…]")
_SURROUNDING_QUOTES = " \t\r\n'\"‘’“”"


def _normalize_rephrase_exact(text: str) -> str:
    """Normalize assistance text for exact duplicate matching."""
    current = text.strip().casefold()
    while current:
        stripped = current.strip(_SURROUNDING_QUOTES).rstrip(".!?…").strip(_SURROUNDING_QUOTES)
        if stripped == current:
            break
        current = stripped
    current = _REPHRASE_DASH_RE.sub(" ", current)
    return _REPHRASE_SPACE_RE.sub(" ", current).strip()


def _rephrase_content_tokens(text: str) -> frozenset[str]:
    """Significant non-stopword content tokens for assistance similarity checks."""
    tokens: set[str] = set()
    for raw in expression_words(text):
        word = raw[:-2] if raw.endswith("'s") and len(raw) > 2 else raw
        if len(word) < 3 or word in _REPHRASE_STOPWORDS:
            continue
        lemma = _canonical_vocab_word(word)
        if len(lemma) >= 3 and lemma not in _REPHRASE_STOPWORDS:
            tokens.add(lemma)
    return frozenset(tokens)


def _is_sentence_shaped_lexical_hint(text: str) -> bool:
    """Whether a `lexical_hint` mistakenly has full-sentence form (>= 10 words, capital start, terminal `.!?`)."""
    unquoted = text.strip().strip(_SURROUNDING_QUOTES)
    if not unquoted or not unquoted[0].isupper() or unquoted[-1] not in ".!?":
        return False
    return len(expression_words(unquoted)) >= 10


def _assistance_block_span(
    assistance: FragmentAssistance,
    block_id: str,
    block_len: int,
) -> tuple[int, int] | None:
    local = [
        (anchor.start, anchor.end)
        for anchor in assistance.anchors
        if anchor.block_id == block_id and 0 <= anchor.start < anchor.end <= block_len
    ]
    if not local:
        return None
    return (min(start for start, _ in local), max(end for _, end in local))


def _has_sentence_boundary(block_text: str, left_end: int, right_start: int) -> bool:
    """Whether non-abbreviation terminal punctuation `[.!?…]` separates `left_end` and `right_start`."""
    if right_start <= left_end:
        return False
    gap = block_text[left_end:right_start]
    for match in _SENTENCE_BOUNDARY_RE.finditer(gap):
        ch = match.group(0)
        if ch != ".":
            return True
        abs_end = left_end + match.end()
        if _TITLE_ABBREV_RE.search(block_text[:abs_end]) is None:
            return True
    return False


def _same_sentence(
    block_text: str,
    span_a: tuple[int, int] | None,
    span_b: tuple[int, int] | None,
) -> bool:
    """Whether two spans lie in the same sentence (or cannot be separated by sentence punctuation)."""
    if span_a is None or span_b is None:
        return True
    s1, e1 = span_a
    s2, e2 = span_b
    if max(s1, s2) < min(e1, e2):
        return True
    if s1 <= s2:
        left_end = _trim_terminal_punctuation(block_text, s1, e1)
        return not _has_sentence_boundary(block_text, left_end, s2)
    left_end = _trim_terminal_punctuation(block_text, s2, e2)
    return not _has_sentence_boundary(block_text, left_end, s1)


def _assistance_has_visible_label(
    assistance: FragmentAssistance,
    known: Mapping[str, Difficulty],
) -> bool:
    difficulty = known.get(assistance.difficulty_id)
    if difficulty is None:
        return False
    if assistance.kind in {"lexical_hint", "sentence_rephrase"} and difficulty.kind == "speech_style":
        return False
    return KIND_LABELS.get(difficulty.kind) is not None


def _assistance_pair_is_duplicate(
    kind_a: str,
    text_a: str,
    norm_a: str,
    tokens_a: frozenset[str],
    kind_b: str,
    text_b: str,
    norm_b: str,
    tokens_b: frozenset[str],
) -> bool:
    exact = bool(norm_a) and norm_a == norm_b
    if kind_a == "lexical_hint" and kind_b == "lexical_hint":
        return exact
    inter = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    min_len = min(len(tokens_a), len(tokens_b))
    jaccard = inter / union if len(tokens_a) >= 4 and len(tokens_b) >= 4 and union > 0 else 0.0
    containment = inter / min_len if min_len > 0 else 0.0
    if kind_a == "sentence_rephrase" and kind_b == "sentence_rephrase":
        return exact or jaccard >= 0.45 or (min_len >= 6 and containment >= 0.65)
    # Mixed pair: sentence_rephrase <-> lexical_hint.
    lh_text = text_a if kind_a == "lexical_hint" else text_b
    if not _is_sentence_shaped_lexical_hint(lh_text):
        return False
    return exact or (min_len >= 4 and containment >= 0.75) or jaccard >= 0.55


def _deduplicate_fragment_assistances(
    assistances: Sequence[FragmentAssistance],
    block_id: str,
    block_text: str,
    known: Mapping[str, Difficulty],
) -> list[FragmentAssistance]:
    """Collapse duplicate same-sentence rephrases before IPA attachment while protecting `russian_explanation`."""
    if len(assistances) <= 1:
        return list(assistances)

    block_len = len(block_text)
    eligible: list[int] = []
    cleaned_texts: dict[int, str] = {}
    norms: dict[int, str] = {}
    token_sets: dict[int, frozenset[str]] = {}
    spans: dict[int, tuple[int, int] | None] = {}
    markers: dict[int, int | None] = {}
    word_counts: dict[int, int] = {}

    for idx, item in enumerate(assistances):
        if item.kind == "russian_explanation" or not item.resolved:
            continue
        body_pieces = _body(item.text or "")
        if not body_pieces:
            continue
        stripped_pieces, _ = _extract_leading_kind_labels(body_pieces, ())
        cleaned = " ".join(stripped_pieces)
        if not cleaned:
            continue
        eligible.append(idx)
        cleaned_texts[idx] = cleaned
        norms[idx] = _normalize_rephrase_exact(cleaned)
        token_sets[idx] = _rephrase_content_tokens(cleaned)
        spans[idx] = _assistance_block_span(item, block_id, block_len)
        markers[idx] = _last_anchor_end(block_id, item.anchors, block_text=block_text)
        word_counts[idx] = len(expression_words(cleaned))

    if len(eligible) <= 1:
        return list(assistances)

    parent = {idx: idx for idx in eligible}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[ry] = rx

    for pos_a, idx_a in enumerate(eligible):
        item_a = assistances[idx_a]
        for idx_b in eligible[pos_a + 1 :]:
            item_b = assistances[idx_b]
            if not _same_sentence(block_text, spans[idx_a], spans[idx_b]):
                continue
            if _assistance_pair_is_duplicate(
                item_a.kind,
                cleaned_texts[idx_a],
                norms[idx_a],
                token_sets[idx_a],
                item_b.kind,
                cleaned_texts[idx_b],
                norms[idx_b],
                token_sets[idx_b],
            ):
                _union(idx_a, idx_b)

    components: dict[int, list[int]] = {}
    for idx in eligible:
        components.setdefault(_find(idx), []).append(idx)

    suppressed: set[int] = set()
    for group in components.values():
        if len(group) <= 1:
            continue

        def _winner_key(idx: int) -> tuple[int, int, int, int, int, int, int, int]:
            item = assistances[idx]
            wc = word_counts[idx]
            marker = markers[idx]
            within_limit = 0 if wc <= 30 else 1
            informativeness = -len(token_sets[idx]) if wc <= 30 else wc
            length_tie = -wc if wc <= 30 else wc
            return (
                0 if _assistance_has_visible_label(item, known) else 1,
                0 if item.kind == "sentence_rephrase" else 1,
                within_limit,
                informativeness,
                length_tie,
                0 if marker is not None else 1,
                marker if marker is not None else 0,
                idx,
            )

        best = min(group, key=_winner_key)
        for idx in group:
            if idx != best:
                suppressed.add(idx)

    if not suppressed:
        return list(assistances)
    return [item for idx, item in enumerate(assistances) if idx not in suppressed]


def _assistance_marker_spans(
    assistance: FragmentAssistance,
    block_id: str,
    block_text: str,
    marker_end: int | None,
) -> tuple[tuple[int, int], ...]:
    """Return only the local anchor span(s) ending at `marker_end` after trimming terminal punctuation."""
    if marker_end is None:
        return ()
    text_len = len(block_text)
    matched: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for anchor in assistance.anchors:
        if anchor.block_id != block_id or not (0 <= anchor.start < anchor.end <= text_len):
            continue
        trimmed_end = _trim_terminal_punctuation(block_text, anchor.start, anchor.end)
        if trimmed_end != marker_end:
            continue
        bounds = (anchor.start, anchor.end)
        if bounds not in seen:
            seen.add(bounds)
            matched.append(bounds)
    return tuple(matched)


def _with_pronunciation(draft: _Draft, occ: PronunciationOccurrence) -> _Draft:
    """Attach `occ` to `draft`, preserving `term`, `body_language`, and inheriting fallback `marker_end`."""
    if draft.term is None:
        ipa_form = occ.quote.strip() or None
    else:
        ipa_form = _mismatching_ipa_form(draft.term, occ.quote)
    marker_end = occ.end if draft.marker_end is None else draft.marker_end
    return _Draft(
        label_ids=draft.label_ids,
        kind_ids=draft.kind_ids,
        term=draft.term,
        ipa=occ.ipa,
        variant=occ.variant,
        body=draft.body,
        marker_end=marker_end,
        origin=draft.origin,
        anchors=draft.anchors,
        ipa_form=ipa_form,
        explicit_labels=draft.explicit_labels,
        is_standalone_ipa=draft.is_standalone_ipa,
        body_language=draft.body_language,
    )


def _occ_matches_hint_target(
    occ: PronunciationOccurrence,
    original: str,
    span: tuple[int, int] | None,
    marker_end: int | None,
) -> bool:
    if _hint_matches_pronunciation(original, occ.quote):
        return True
    if span is not None and span[0] <= occ.start and occ.end <= span[1]:
        return True
    return marker_end is not None and occ.end == marker_end


def _occ_matches_single_word_span(
    occ: PronunciationOccurrence,
    target: _PronunciationTarget,
    *,
    block_text: str | None = None,
    require_marker_end: bool = True,
) -> bool:
    """Return True only when `target` covers a single word matching `occ` at its marker."""
    if len(target.spans) != 1:
        return False
    start, end = target.spans[0]
    if target.draft.marker_end is None:
        if require_marker_end:
            return False
        if block_text is not None:
            if not (0 <= start < end <= len(block_text)):
                return False
            if len(expression_words(block_text[start:end])) != 1:
                return False
            return (
                start <= occ.start
                and occ.end <= end
                and _trim_terminal_punctuation(block_text, occ.start, occ.end)
                == _trim_terminal_punctuation(block_text, start, end)
            )
        return occ.start == start and occ.end == end
    if block_text is None:
        return False
    if not (0 <= start < end <= len(block_text)):
        return False
    if len(expression_words(block_text[start:end])) != 1:
        return False
    if not (start <= occ.start and occ.end <= end):
        return False
    trimmed_span_end = _trim_terminal_punctuation(block_text, start, end)
    trimmed_marker_end = _trim_terminal_punctuation(block_text, start, target.draft.marker_end)
    trimmed_occ_end = _trim_terminal_punctuation(block_text, occ.start, occ.end)
    return trimmed_span_end == trimmed_marker_end and trimmed_occ_end == trimmed_span_end


def _occ_matches_assistance_target(
    occ: PronunciationOccurrence,
    target: _PronunciationTarget,
    *,
    block_text: str | None = None,
) -> bool:
    """Strict IPA predicate for `FragmentAssistance`: single-word non-rephrase only."""
    if target.assistance_kind == "sentence_rephrase":
        return False
    if target.assistance_kind not in {"lexical_hint", "russian_explanation"}:
        return False
    return _occ_matches_single_word_span(
        occ,
        target,
        block_text=block_text,
        require_marker_end=True,
    )


def _occ_matches_language_note_target(
    occ: PronunciationOccurrence,
    target: _PronunciationTarget,
    *,
    block_text: str | None = None,
) -> bool:
    """Strict IPA predicate for `LanguageNote`: never glue IPA into multi-word notes."""
    return _occ_matches_single_word_span(
        occ,
        target,
        block_text=block_text,
        require_marker_end=False,
    )


def _attach_pronunciations(
    hint_targets: Sequence[_PronunciationTarget],
    secondary_targets: Sequence[_PronunciationTarget],
    pronunciations: Sequence[PronunciationOccurrence],
    block_id: str,
    *,
    excluded_hints: Sequence[tuple[GlossaryHint, tuple[int, int] | None, int | None]] = (),
    block_text: str | None = None,
    seen_ipa_lemmas: set[str] | None = None,
    attach_hint_ipa_filter: Callable[[PronunciationOccurrence], bool] | None = None,
) -> tuple[PronunciationOccurrence, ...]:
    """Attach pronunciations to hints, language notes, and assistances without duplicate notes.

    Pass 1 pairs visible glossary hints (by quote match, enclosed span, or marker end),
    consuming extra copies of the same hint so they never leak as standalone IPA.
    Pass 2 merges remaining pronunciations into strict single-word non-empty language
    notes (`_occ_matches_language_note_target`) and strict single-word non-rephrase
    assistances (`_occ_matches_assistance_target`). Multi-word phrases never glue a
    single word's IPA into their header; non-matching candidates stay in `unmatched`.
    Pass 3 consumes pronunciations belonging to suppressed/dropped hints.
    When `seen_ipa_lemmas` is provided, already-seen lemmas are marked `used` before
    Pass 1 and every newly attached lemma is recorded and deduplicated within the block.
    """
    local = [item for item in pronunciations if item.block_id == block_id]
    used: set[int] = set()
    local_lemmas = [pronunciation_lemma_key(item.quote) for item in local]
    if seen_ipa_lemmas is not None:
        for index, lemma in enumerate(local_lemmas):
            if lemma and lemma in seen_ipa_lemmas:
                used.add(index)

    def _record_attached(attached_index: int) -> None:
        used.add(attached_index)
        if seen_ipa_lemmas is not None:
            lemma = local_lemmas[attached_index]
            if lemma:
                seen_ipa_lemmas.add(lemma)
                for other_index, other_lemma in enumerate(local_lemmas):
                    if other_lemma == lemma:
                        used.add(other_index)

    # Pass 1: visible glossary hints (first matching pronunciation fills the hint).
    for target in hint_targets:
        if not target.draft.body:
            continue
        span = target.spans[0] if target.spans else None
        original = target.original or ""
        for index, occ in enumerate(local):
            if index in used:
                continue
            if not _occ_matches_hint_target(occ, original, span, target.draft.marker_end):
                continue
            if attach_hint_ipa_filter is not None and not attach_hint_ipa_filter(occ):
                continue
            target.draft = _with_pronunciation(target.draft, occ)
            _record_attached(index)
            break
    for index, occ in enumerate(local):
        if index in used:
            continue
        if any(
            target.draft.body
            and _occ_matches_hint_target(
                occ,
                target.original or "",
                target.spans[0] if target.spans else None,
                target.draft.marker_end,
            )
            for target in hint_targets
        ):
            used.add(index)
    # Pass 2: visible language notes and resolved assistances (strictly skipping empty bodies).
    non_empty_secondary = [target for target in secondary_targets if target.draft.body]
    for index, occ in enumerate(local):
        if index in used:
            continue
        overlapping = [
            target
            for target in non_empty_secondary
            if (
                _occ_matches_assistance_target(occ, target, block_text=block_text)
                if target.draft.origin == "assistance"
                else _occ_matches_language_note_target(occ, target, block_text=block_text)
            )
        ]
        if not overlapping:
            continue
        available = next((target for target in overlapping if target.draft.ipa is None), None)
        if available is not None:
            available.draft = _with_pronunciation(available.draft, occ)
            _record_attached(index)
        else:
            used.add(index)
    # Pass 3: suppressed/dropped hints consume matching pronunciations.
    for index, occ in enumerate(local):
        if index in used:
            continue
        if any(
            _occ_matches_hint_target(occ, hint.original, span, marker_end)
            for hint, span, marker_end in excluded_hints
        ):
            used.add(index)
    return tuple(item for index, item in enumerate(local) if index not in used)


def _hint_matches_pronunciation(original: str, quote: str) -> bool:
    """Whether a pronunciation `quote` belongs to a glossary hint `original`."""
    if quote == original:
        return True
    stripped_original = original.strip()
    stripped_quote = quote.strip()
    if not stripped_original or not stripped_quote:
        return False
    if stripped_quote.casefold() == stripped_original.casefold():
        return True
    if (
        len(stripped_original) > 2
        and stripped_original[-2] in "'’‘ʼ"
        and stripped_original[-1] in "sS"
        and stripped_quote.casefold() == stripped_original[:-2].casefold()
    ):
        return True
    pattern = _verbal_infinitive_words(stripped_original)
    if not pattern:
        return False
    token_spans = _surface_token_spans(stripped_quote)
    if not token_spans:
        return False
    first_word, first_start, first_end = token_spans[0]
    matched_end = _match_verb_span(stripped_quote, first_word, first_start, first_end, pattern[0])
    if matched_end is None:
        return False
    rest = pattern[1:]
    if not rest:
        return len(token_spans) == 1 and matched_end == len(stripped_quote)
    tokens = [(word, end) for word, _, end in token_spans]
    return _match_phrase(tokens, 1, rest, text=stripped_quote) == tokens[-1][1]


def _preferred_hint_spans(
    block: DocumentBlock,
    result: BlockProcessingResult,
) -> tuple[tuple[int, int], ...]:
    """Segment spans prioritized for unanchored hints: `GLOSSARY_ONLY`, then `READ_AS_IS`."""
    spans = block.segment_spans
    treatments = result.segment_treatments
    if len(spans) <= 1 or not treatments or len(treatments) != len(spans):
        return ()
    glossary_spans = [
        (span.start, span.end)
        for span, mode in zip(spans, treatments, strict=True)
        if mode.requires_glossary_hints
    ]
    read_spans = [
        (span.start, span.end)
        for span, mode in zip(spans, treatments, strict=True)
        if mode is BlockTreatment.READ_AS_IS
    ]
    return tuple((*glossary_spans, *read_spans))


def _hint_anchor_spans(
    ids: Sequence[str],
    known: Mapping[str, Difficulty],
    block_id: str,
) -> tuple[tuple[int, int], ...]:
    """Anchor `(start, end)` spans in `block_id` for difficulties linked to a hint."""
    spans: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for item_id in ids:
        difficulty = known.get(item_id)
        if difficulty is None:
            continue
        for anchor in difficulty.anchors:
            if anchor.block_id != block_id:
                continue
            bounds = (anchor.start, anchor.end)
            if bounds not in seen:
                seen.add(bounds)
                spans.append(bounds)
    return tuple(spans)


_COMPACT_COVERING_NOTE_WORD_LIMIT = 6


def _note_covers_hint_translation(note_text: str, hint: GlossaryHint) -> bool:
    """Whether `note_text` already explains or quotes `hint.translation`."""
    translation = _strip_leading_headword(hint.translation, hint.original).strip()
    if not translation or not note_text.strip():
        return False
    if _note_quotes_translation(note_text, translation):
        return True
    folded_note = note_text.casefold().replace("ё", "е")
    folded_tr = translation.casefold().replace("ё", "е")
    for part in re.split(r"[,;/]", folded_tr):
        words = _TAUTOLOGY_WORD_RE.findall(part)
        significant = [word for word in words if len(word) >= 3]
        if not significant:
            continue
        if all(
            re.search(
                rf"(?<!\w){re.escape(word[:4] if len(word) >= 5 else word)}",
                folded_note,
            )
            is not None
            for word in significant
        ):
            return True
    return False


def _exact_note_span(
    text: str, quote: str, block_id: str, anchors: Sequence[SourceAnchor],
) -> tuple[int, int] | None:
    words = quote.strip().translate(_APOSTROPHE_CHARS).split()
    if not words:
        return None
    pattern = r"\s+".join(map(re.escape, words))
    matches = [
        match.span(1)
        for match in re.finditer(rf"(?<!\w)(?=({pattern})(?!\w))", text.translate(_APOSTROPHE_CHARS), re.IGNORECASE)
    ]
    anchor_spans = {
        (a.start, a.end) for a in anchors
        if a.block_id == block_id and text[a.start:a.end] == a.quote
    }
    anchored = [
        (start, end) for start, end in matches
        if any(start <= left < right <= end or left <= start < end <= right for left, right in anchor_spans)
    ]
    if anchored:
        return anchored[0] if len(anchored) == 1 else None
    return matches[0] if not anchor_spans and len(matches) == 1 else None


def _note_span_in_block(
    note: LanguageNote,
    text: str,
    block_id: str,
    note_ids: Sequence[str],
    known: Mapping[str, Difficulty],
) -> tuple[int, int] | None:
    span = _find_span(text, note.original_excerpt)
    if span is not None:
        return span
    text_len = len(text)
    for item_id in note_ids:
        difficulty = known.get(item_id)
        if difficulty is None:
            continue
        for anchor in difficulty.anchors:
            if anchor.block_id == block_id and 0 <= anchor.start < anchor.end <= text_len:
                return (anchor.start, anchor.end)
    return None


def _suppress_hints_covered_by_notes(
    block: DocumentBlock,
    result: BlockProcessingResult,
    visible_hints: list[tuple[GlossaryHint, bool]],
    visible_notes: Sequence[LanguageNote],
    evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty],
    *,
    dropped_difficulty_ids: frozenset[str] = frozenset(),
    preferred_spans: Sequence[tuple[int, int]] = (),
    visible_assistances: Sequence[FragmentAssistance] = (),
) -> list[tuple[GlossaryHint, bool]]:
    """Suppress glossary hints already covered by an overlapping visible language note.

    A hint is eligible for suppression only when an overlapping visible language note
    (with non-empty cleaned body) either strictly encloses the hint with a compact
    excerpt (`<= 6` words), shares a `difficulty_id` with the hint, or directly covers
    the hint's translation. Suppressed hints are NOT added to `excluded_hints`, so
    matching pronunciations can merge into a compact covering note (or a note ending
    at the same `marker_end`) in Pass 2, or remain available as standalone IPA when
    covered only by a long (`> 6` words) note at a different `marker_end`. Every
    `GLOSSARY_ONLY` segment (or whole block) keeps at least one visible
    hint/note/assistance inside its bounds.
    """
    if not visible_hints or (not visible_notes and not visible_assistances):
        return visible_hints

    active_notes: list[tuple[tuple[int, int], int, int, frozenset[str], str]] = []
    for note in visible_notes:
        if not _body(note.note):
            continue
        raw_note_ids = _ids_for(evidences, {_note_evidence_key(note)})
        note_ids = frozenset(
            item_id for item_id in raw_note_ids if item_id not in dropped_difficulty_ids
        )
        span = _note_span_in_block(note, block.text, result.block_id, tuple(note_ids), known)
        if span is None:
            continue
        marker = _trim_terminal_punctuation(block.text, span[0], span[1])
        word_count = len(expression_words(note.original_excerpt))
        active_notes.append((span, marker, word_count, note_ids, note.note))

    active_assistances = [
        (a_span, a.difficulty_id, a.text or "")
        for a in visible_assistances
        if _body(a.text or "") and (a_span := _assistance_block_span(a, block.id, len(block.text))) is not None
    ]
    if not active_notes and not active_assistances:
        return visible_hints

    hint_meta: list[tuple[tuple[int, int] | None, int | None, frozenset[str], bool]] = []
    for hint, _ in visible_hints:
        raw_ids = _ids_for(evidences, _hint_evidence_keys(hint, result.block_id))
        hint_ids = frozenset(
            item_id for item_id in raw_ids if item_id not in dropped_difficulty_ids
        )
        anchor_spans = _hint_anchor_spans(tuple(hint_ids), known, result.block_id)
        h_span = find_hint_marker_span(
            block.text,
            hint.original,
            anchor_spans=anchor_spans,
            preferred_spans=preferred_spans,
        )
        h_marker = (
            None
            if h_span is None
            else _trim_terminal_punctuation(block.text, h_span[0], h_span[1])
        )
        covered = False
        if h_span is not None:
            hs, he = h_span
            for n_span, _, n_words, n_ids, n_text in active_notes:
                ns, ne = n_span
                if max(hs, ns) >= min(he, ne):
                    continue
                # Strict enclosure preserves standalone lexical hints whose exact span
                # matches a stylistic/grammar note that does not repeat the translation.
                strictly_enclosed = ns <= hs and he <= ne and (ne - ns) > (he - hs)
                if (
                    (strictly_enclosed and n_words <= _COMPACT_COVERING_NOTE_WORD_LIMIT)
                    or bool(hint_ids & n_ids)
                    or _note_covers_hint_translation(n_text, hint)
                ):
                    covered = True
                    break
            if not covered:
                covered = any(
                    max(hs, a_span[0]) < min(he, a_span[1])
                    and (a_id in hint_ids or _note_covers_hint_translation(a_text, hint))
                    for a_span, a_id, a_text in active_assistances
                )
        hint_meta.append((h_span, h_marker, hint_ids, covered))

    if not any(covered for _, _, _, covered in hint_meta):
        return visible_hints

    spans = block.segment_spans
    treatments = result.segment_treatments
    if len(spans) > 1 and len(treatments) == len(spans):
        glossary_spans = [
            (span.start, span.end)
            for span, mode in zip(spans, treatments, strict=True)
            if mode.requires_glossary_hints
        ]
    elif result.treatment.requires_glossary_hints:
        glossary_spans = [(0, len(block.text))]
    else:
        glossary_spans = []

    assistance_markers = [
        marker
        for assistance in result.fragment_assistances
        if assistance.resolved
        and assistance.difficulty_id not in dropped_difficulty_ids
        and _body(assistance.text or "")
        and (marker := _last_anchor_end(block.id, assistance.anchors)) is not None
    ]

    kept_flags = [True] * len(visible_hints)
    for index, (_, h_marker, _, covered) in enumerate(hint_meta):
        if not covered:
            continue
        if glossary_spans and h_marker is not None:
            blocks_invariant = False
            for gs, ge in glossary_spans:
                if not (gs < h_marker <= ge):
                    continue
                remaining = sum(
                    1
                    for other_idx, (_, other_marker, _, _) in enumerate(hint_meta)
                    if other_idx != index
                    and kept_flags[other_idx]
                    and other_marker is not None
                    and gs < other_marker <= ge
                )
                remaining += sum(
                    1 for _, n_marker, _, _, _ in active_notes if gs < n_marker <= ge
                )
                remaining += sum(1 for a_marker in assistance_markers if gs < a_marker <= ge)
                if remaining < 1:
                    blocks_invariant = True
                    break
            if blocks_invariant:
                continue
        kept_flags[index] = False

    return [item for item, keep in zip(visible_hints, kept_flags, strict=True) if keep]


def find_hint_marker_span(
    text: str,
    original: str,
    *,
    anchor_spans: Sequence[tuple[int, int]] = (),
    preferred_spans: Sequence[tuple[int, int]] = (),
) -> tuple[int, int] | None:
    """Find `(start, end)` span for a glossary hint with anchor and segment priorities."""
    text_len = len(text)
    valid_anchors = [
        (a_start, a_end)
        for a_start, a_end in anchor_spans
        if 0 <= a_start < a_end <= text_len
    ]
    for a_start, a_end in valid_anchors:
        local = _find_span(text[a_start:a_end], original)
        if local is not None:
            return (a_start + local[0], a_start + local[1])
    if valid_anchors:
        return valid_anchors[0]
    for s_start, s_end in preferred_spans:
        if not (0 <= s_start < s_end <= text_len):
            continue
        local = _find_span(text[s_start:s_end], original)
        if local is not None:
            return (s_start + local[0], s_start + local[1])
    return _find_span(text, original)


def find_hint_marker_end(
    text: str,
    original: str,
    *,
    anchor_spans: Sequence[tuple[int, int]] = (),
    preferred_spans: Sequence[tuple[int, int]] = (),
) -> int | None:
    """Find marker offset for a glossary hint with anchor and segment priorities.

    Priority 1: explicit `Difficulty` anchor spans in this block (searching
    `_find_span` inside each valid span first, then falling back to the first
    valid anchor end).
    Priority 2: preferred segment spans (`GLOSSARY_ONLY`, then `READ_AS_IS`).
    Fallback: first match anywhere in `text`.
    Terminal sentence punctuation is trimmed when present.
    """
    span = find_hint_marker_span(
        text,
        original,
        anchor_spans=anchor_spans,
        preferred_spans=preferred_spans,
    )
    if span is None:
        return None
    return _trim_terminal_punctuation(text, span[0], span[1])


def _words_match_tautology(left: str, right: str) -> bool:
    if left == right:
        return True
    return len(left) >= 4 and len(right) >= 4 and left[:4] == right[:4]


def _clause_matches_tautology(clause_words: Sequence[str], note_words: Sequence[str]) -> bool:
    significant_tr = [word for word in clause_words if len(word) >= 2] or list(clause_words)
    matched_indices: set[int] = set()
    for tr_word in significant_tr:
        found = next(
            (
                idx
                for idx, note_word in enumerate(note_words)
                if idx not in matched_indices and _words_match_tautology(tr_word, note_word)
            ),
            None,
        )
        if found is None:
            return False
        matched_indices.add(found)
    remaining = [
        note_word for idx, note_word in enumerate(note_words) if idx not in matched_indices
    ]
    return all(
        note_word in _TAUTOLOGY_FILLER_EXACT or note_word.startswith(_TAUTOLOGY_FILLER_STEMS)
        for note_word in remaining
    )


_NOTE_GLOSS_CONTEXT_RE = re.compile(r"^(?:здесь|тут)\s+", re.IGNORECASE)
_NOTE_GLOSS_INTRO_RE = re.compile(r"^(?:слово|глагол|выражение|имя|название|термин|прозвище)\s+", re.IGNORECASE)
_NOTE_GLOSS_LINK_RE = re.compile(r"^(?:[—–:-]\s*|(?:это\s+)?(?:означает|значит|переводится\s+как)\s+)", re.IGNORECASE)
_RU_INFLECTION_SUFFIXES: tuple[str, ...] = (
    "аться", "яться", "иться", "еться", "уться", "оться", "ыться",
    "ешься", "ишься", "ается", "яется", "аются", "яются",
    "аями", "ьями", "аете", "яете", "аешь", "яешь",
    "ются", "ятся", "атся", "утся", "ется", "ится", "тесь", "ться",
    *(vowel + ending for vowel in "аяиеуоы" for ending in ("лся", "лась", "лось", "лись")),
    "лся", "лась", "лось", "лись",
    "ами", "ями", "ыми", "ими", "ого", "его", "ому", "ему",
    "аях", "ьев", "ьям", "ьях", "ать", "ять", "ить", "еть", "уть", "оть", "ыть",
    "ает", "яет", "ают", "яют", "аем", "яем", "ешь", "ишь", "ете", "ите",
    "ах", "ях", "ых", "их", "ов", "ев", "ей", "ой", "ою", "ею",
    "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие", "ую", "юю",
    "ом", "ем", "ым", "им", "ам", "ям", "ья", "ье", "ью", "ьи",
    "ют", "ят", "ся", "сь",
    "а", "я", "о", "е", "у", "ю", "ы", "и", "ь", "й",
)


def ru_inflection_stem(word: str) -> str:
    """Strip one standard Russian inflectional ending while preserving a >=3-char stem."""
    norm = word.casefold().replace("ё", "е")
    for suffix in _RU_INFLECTION_SUFFIXES:
        if norm.endswith(suffix) and len(norm) - len(suffix) >= 3:
            return norm[: -len(suffix)]
    return norm


_RU_PAST_L_ENDINGS: tuple[str, ...] = ("ал", "ял", "ел", "ил", "ул", "ол", "ыл")


def ru_words_same_lexeme(left: str, right: str) -> bool:
    """Whether two Russian words share an inflectional stem (including fleeting о/е and past -л)."""
    a = left.casefold().replace("ё", "е")
    b = right.casefold().replace("ё", "е")
    if a == b:
        return True
    sa, sb = ru_inflection_stem(a), ru_inflection_stem(b)
    if sa == sb:
        return True
    fa, fb = sa.replace("ь", ""), sb.replace("ь", "")
    if fa == fb and len(fa) >= 3:
        return True
    longer, shorter = (fa, fb) if len(fa) >= len(fb) else (fb, fa)
    if (
        len(shorter) >= 4
        and len(longer) == len(shorter) + 2
        and longer.startswith(shorter)
        and longer[-2:] in _RU_PAST_L_ENDINGS
    ):
        return True
    return (
        len(longer) == len(shorter) + 1
        and len(shorter) >= 3
        and longer[-2] in "ое"
        and (longer[:-2] + longer[-1]) == shorter
    )


def _is_tautological_gloss(translation: str, note: str) -> bool:
    """Whether a short 1-4 word note only restates `translation` (or one synonym) plus empty filler."""
    norm_tr = translation.casefold().replace("ё", "е")
    tr_words = _TAUTOLOGY_WORD_RE.findall(norm_tr)
    note_words = _TAUTOLOGY_WORD_RE.findall(note.casefold().replace("ё", "е"))
    if not tr_words or not (1 <= len(note_words) <= max(4, len(tr_words) + 2)):
        return False
    if _clause_matches_tautology(tr_words, note_words):
        return True
    clauses = [
        words
        for part in re.split(r"[,;/]", norm_tr)
        if (words := _TAUTOLOGY_WORD_RE.findall(part))
    ]
    return len(clauses) > 1 and any(
        _clause_matches_tautology(clause, note_words) for clause in clauses
    )


def extract_translation_gloss_text(note_text: str, excerpt: str) -> str:
    """Strip context/introducer/headword/link wrappers from a short gloss note."""
    pieces = _body(note_text)
    if not pieces:
        return ""
    text = _NOTE_GLOSS_CONTEXT_RE.sub("", " ".join(pieces).strip()).strip()
    text = _NOTE_GLOSS_INTRO_RE.sub("", text).strip()
    unquoted = text.lstrip("«\"'“‘")
    norm_unquoted = unquoted.translate(_APOSTROPHE_CHARS)
    for head in _headwords(excerpt):
        m = re.match(
            rf"{re.escape(head.translate(_APOSTROPHE_CHARS))}[»\"'”’]?\s*",
            norm_unquoted,
            re.IGNORECASE,
        )
        if m is not None and (rest := _NOTE_GLOSS_LINK_RE.sub("", unquoted[m.end() :].lstrip()).strip()):
            text = rest
            break
    return text.strip(" .!?;:«»\"'“”‘’()")


def is_pure_translation_gloss_hint(
    hint: GlossaryHint, block_id: str, evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty], dropped_difficulty_ids: frozenset[str],
) -> bool:
    """True when `hint` carries only a translation without linguistic/cultural explanation."""
    ids = tuple(i for i in _ids_for(evidences, _hint_evidence_keys(hint, block_id)) if i not in dropped_difficulty_ids)
    if any(i in known and known[i].kind != "vocabulary" for i in ids):
        return False
    cleaned = _cleaned_hint_note(hint.note)
    if not cleaned:
        return True
    base_tr = _strip_leading_headword(hint.translation, hint.original)
    if note_matches_translation_gloss(cleaned, hint.original, base_tr):
        return True
    candidate = _NOTE_GLOSS_CONTEXT_RE.sub("", cleaned).strip()
    candidate = _strip_leading_headword(candidate, hint.original)
    stripped = _strip_leading_translation(candidate, base_tr)
    return not stripped or _is_tautological_gloss(base_tr, stripped)


def note_matches_translation_gloss(note_text: str, excerpt: str, translation: str) -> bool:
    """True when `note_text` only restates `translation` for `excerpt` without extra explanation."""
    if not translation.strip():
        return False
    text = extract_translation_gloss_text(note_text, excerpt)
    return bool(text) and _is_tautological_gloss(translation, text)


def _hint_draft_with_span(
    hint: GlossaryHint,
    pronunciation: PronunciationOccurrence | None,
    text: str,
    block_id: str,
    evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty],
    treatment: BlockTreatment,
    *,
    strip_note: bool = False,
    dropped_difficulty_ids: frozenset[str] = frozenset(),
    preferred_spans: Sequence[tuple[int, int]] = (),
) -> tuple[_Draft | None, tuple[int, int] | None]:
    """Build a glossary hint draft together with its located span in `text`."""
    raw_ids = _ids_for(evidences, _hint_evidence_keys(hint, block_id))
    ids = tuple(item_id for item_id in raw_ids if item_id not in dropped_difficulty_ids)
    anchor_spans = _hint_anchor_spans(ids, known, block_id)
    span = find_hint_marker_span(
        text,
        hint.original,
        anchor_spans=anchor_spans,
        preferred_spans=preferred_spans,
    )
    if span is None and not hint_grounded_in_text(text, hint.original):
        return None, None
    marker_end = (
        None if span is None else _trim_terminal_punctuation(text, span[0], span[1])
    )
    cleaned_note = "" if strip_note else _cleaned_hint_note(hint.note)
    lexical = _plain_lexical(hint.original, ids, known)
    verbal = _verbal_infinitive_words(hint.original) is not None
    signaled = any(item_id in known and known[item_id].kind in _SIGNAL_KINDS for item_id in ids)
    kept_note = ""
    if cleaned_note and not (
        (lexical or verbal)
        and not signaled
        and _headword_gloss(cleaned_note, hint.original)
    ):
        kept_note = cleaned_note
    base_translation = _strip_leading_headword(hint.translation, hint.original)
    term: str | None = hint.original
    translation = base_translation
    pre_infinitive: str | None = None
    if verbal:
        infinitive = _to_infinitive_term(hint.original)
        if infinitive is not None:
            term = infinitive
            translation = _strip_leading_headword(translation, term)
    elif lexical:
        infinitive = _to_infinitive_term(hint.original)
        if infinitive is not None:
            stripped_tr = _strip_leading_headword(translation, infinitive)
            pre_infinitive = stripped_tr
            converted = _russian_past_to_infinitive(stripped_tr)
            if converted != stripped_tr or _has_russian_infinitive(stripped_tr):
                term = infinitive
                translation = converted
            else:
                translation = stripped_tr
    for candidate in (translation, pre_infinitive, base_translation):
        if candidate:
            kept_note = _strip_leading_translation(kept_note, candidate)
    if (
        kept_note
        and (lexical or verbal)
        and not signaled
        and _is_tautological_gloss(translation, kept_note)
    ):
        kept_note = ""
    long = (
        treatment is BlockTreatment.TRANSLATE
        and bool(cleaned_note)
        and len(expression_words(hint.original)) > 5
    )
    if long:
        term = None
        parts = [_capitalize_first(kept_note or cleaned_note)]
    elif _note_quotes_translation(kept_note, translation):
        if treatment is BlockTreatment.TRANSLATE and (
            _note_mentions_original(kept_note, hint.original)
            or any(
                item_id in known and known[item_id].help_kind == "explanation"
                for item_id in ids
            )
        ):
            term = None
            parts = [_capitalize_first(kept_note)]
        else:
            parts = [kept_note]
    else:
        parts = [translation]
        if kept_note:
            parts.append(kept_note)
    if term is not None and span is not None and marker_end is not None and span[0] < marker_end:
        term = _with_irregular_surface_form(term, text[span[0] : marker_end])
    if pronunciation is None:
        ipa_form = None
    elif term is None:
        ipa_form = pronunciation.quote.strip() or None
    else:
        ipa_form = _mismatching_ipa_form(term, pronunciation.quote)
    anchors = _shared_anchors(ids, known)
    return (
        _Draft(
            label_ids=ids,
            kind_ids=ids,
            term=term,
            ipa=None if pronunciation is None else pronunciation.ipa,
            variant=None if pronunciation is None else pronunciation.variant,
            body=_body(*parts),
            marker_end=marker_end,
            origin="glossary_hint",
            anchors=anchors,
            ipa_form=ipa_form,
            source_span=_exact_note_span(text, hint.original, block_id, anchors or ()),
        ),
        span,
    )


def _hint_draft(
    hint: GlossaryHint,
    pronunciation: PronunciationOccurrence | None,
    text: str,
    block_id: str,
    evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty],
    treatment: BlockTreatment,
    *,
    strip_note: bool = False,
    dropped_difficulty_ids: frozenset[str] = frozenset(),
    preferred_spans: Sequence[tuple[int, int]] = (),
) -> _Draft | None:
    """A glossary hint. The marker uses explicit anchors, then preferred spans, then `text`.

    Evidence keys use the stored hint fields, before the marker search and
    before a leading translation is cut out of the note or `strip_note` hides
    it. `term` and `body` may then drop a repeated sentence, a quoted or
    leading translation, or a headword gloss, and show a past-tense verb as an
    infinitive.
    """
    draft, _ = _hint_draft_with_span(
        hint,
        pronunciation,
        text,
        block_id,
        evidences,
        known,
        treatment,
        strip_note=strip_note,
        dropped_difficulty_ids=dropped_difficulty_ids,
        preferred_spans=preferred_spans,
    )
    return draft


_TRANSPARENT_IRREGULAR_FORMS = frozenset({"does", "goes", "has"})


def _with_irregular_surface_form(term: str, surface: str) -> str:
    """Pair a single-word infinitive `to <base>` term with its opaque irregular text form."""
    words = _verbal_infinitive_words(term)
    if words is None or len(words) != 1:
        return term
    surface_words = expression_words(surface)
    if len(surface_words) != 1:
        return term
    base = words[0]
    form = surface_words[0]
    if (
        form == base
        or form in _TRANSPARENT_IRREGULAR_FORMS
        or form.endswith("ing")
        or form in {f"{base}ed", f"{base}d", f"{base}{base[-1]}ed"}
    ):
        return term
    if form not in _IRREGULAR_VERB_FORMS.get(base, ()):
        return term
    return f"{term} ({form})"


def _mismatching_ipa_form(term: str, surface_form: str) -> str | None:
    """Return `surface_form` when it differs from `term` (ignoring paired `(form)`)."""
    quote_text = surface_form.strip()
    if not quote_text:
        return None
    term_folded = term.strip().casefold()
    quote_folded = quote_text.casefold()
    if quote_folded == term_folded or term_folded.endswith(f" ({quote_folded})"):
        return None
    return quote_text


def _note_draft_with_span(
    note: LanguageNote,
    text: str,
    evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty],
    *,
    dropped_difficulty_ids: frozenset[str] = frozenset(),
) -> tuple[_Draft, tuple[int, int] | None]:
    """A language note paired with its resolved block span."""
    raw_ids = _ids_for(evidences, {_note_evidence_key(note)})
    ids = tuple(item_id for item_id in raw_ids if item_id not in dropped_difficulty_ids)
    anchors = _shared_anchors(ids, known)
    exact_span = _exact_note_span(text, note.original_excerpt, note.block_id, anchors or ())
    span = exact_span or _note_span_in_block(note, text, note.block_id, ids, known)
    marker_end = (
        None if span is None else _trim_terminal_punctuation(text, span[0], span[1])
    )
    return (
        _Draft(
            label_ids=ids,
            kind_ids=ids,
            term=None,
            ipa=None,
            variant=None,
            body=_body(note.note),
            marker_end=marker_end,
            origin="language_note",
            anchors=anchors,
            source_span=exact_span,
        ),
        span,
    )


def _note_draft(
    note: LanguageNote,
    text: str,
    evidences: Sequence[HelpEvidence],
    known: Mapping[str, Difficulty],
    *,
    dropped_difficulty_ids: frozenset[str] = frozenset(),
) -> _Draft:
    """A language note. A missing excerpt is kept, with no marker."""
    draft, _ = _note_draft_with_span(
        note,
        text,
        evidences,
        known,
        dropped_difficulty_ids=dropped_difficulty_ids,
    )
    return draft


def _assistance_draft(
    assistance: FragmentAssistance,
    block_id: str,
    known: Mapping[str, Difficulty],
    *,
    english_help: bool,
    source_language: str | None = None,
    target_language: str | None = None,
    block_text: str | None = None,
) -> _Draft:
    """Resolved assistance. The marker is the last anchor end in this block.

    Under `english_help`, `lexical_hint` keeps its kind and loses the label.
    English-bodied assistance (`lexical_hint` / `sentence_rephrase`) also hides
    the Russian `speech_style` label (`Речь персонажа.`) to avoid RU+EN hybrids.
    """
    difficulty = known.get(assistance.difficulty_id)
    linked = () if difficulty is None else (difficulty.id,)
    is_source_body = assistance.kind in {"lexical_hint", "sentence_rephrase"}
    hide_label = (english_help and assistance.kind == "lexical_hint") or (
        is_source_body and difficulty is not None and difficulty.kind == "speech_style"
    )
    if is_source_body:
        body_language: str | None = source_language or "en"
    elif assistance.kind == "russian_explanation":
        body_language = target_language or "ru"
    else:
        body_language = target_language
    anchor = assistance.anchors[0] if len(assistance.anchors) == 1 else None
    source_span = None
    if anchor and anchor.block_id == block_id and block_text and block_text[anchor.start:anchor.end] == anchor.quote:
        source_span = (anchor.start, anchor.end)
    return _Draft(
        label_ids=() if hide_label else linked,
        kind_ids=linked,
        term=None,
        ipa=None,
        variant=None,
        body=_body(assistance.text or ""),
        marker_end=_last_anchor_end(block_id, assistance.anchors, block_text=block_text),
        origin="assistance",
        anchors=None if difficulty is None else difficulty.anchors,
        body_language=body_language,
        source_span=source_span,
    )


def _pronunciation_draft(
    item: PronunciationOccurrence,
    *,
    english_help: bool = False,
    gloss_lookup: Callable[[PronunciationOccurrence], str | None] | None = None,
) -> _Draft:
    """A pronunciation that did not match a glossary hint."""
    term = item.quote
    if (
        not item.preserve_case
        and term[:1].isupper()
        and not term.isupper()
        and term.casefold() not in _ALWAYS_CAPITALIZED_IPA_WORDS
    ):
        term = term.casefold()
    resolved_gloss: str | None = None
    if not english_help:
        resolved_gloss = sanitize_pronunciation_gloss(item.gloss, item.quote)
        prefer_glossary = item.preserve_case or (item.source_ref or "").startswith(GLOSSARY_PRONUNCIATION_ENTRY_PREFIX)
        if gloss_lookup is not None and (prefer_glossary or resolved_gloss is None):
            resolved_gloss = sanitize_pronunciation_gloss(gloss_lookup(item), item.quote) or resolved_gloss
    return _Draft(
        label_ids=(),
        kind_ids=(),
        term=term,
        ipa=item.ipa,
        variant=item.variant,
        body=(resolved_gloss,) if resolved_gloss is not None else (),
        marker_end=item.end,
        origin="pronunciation",
        anchors=None,
        explicit_labels=(STANDALONE_IPA_LABEL,),
        is_standalone_ipa=True,
        source_span=(item.start, item.end),
    )


def _ids_for(evidences: Sequence[HelpEvidence], keys: set[str]) -> tuple[str, ...]:
    """Difficulty ids whose stored artifact key is one of `keys`, without repeats."""
    return tuple(
        dict.fromkeys(item.difficulty_id for item in evidences if item.artifact_key in keys)
    )


def _shared_anchors(
    ids: Sequence[str],
    known: Mapping[str, Difficulty],
) -> tuple[SourceAnchor, ...] | None:
    """The anchor tuple when every linked difficulty has that same tuple.

    Mixed anchors stay on this note and do not pull another note in.
    """
    found = [known[item_id].anchors for item_id in dict.fromkeys(ids) if item_id in known]
    if not found:
        return None
    first = found[0]
    if all(anchors == first for anchors in found):
        return first
    return None


_TERMINAL_PUNCT = frozenset({".", "!", "?", "…", ",", ";", ":"})
_CLOSING_DOUBLE_QUOTES = frozenset({'"', "”"})
_TITLE_ABBREV_RE = re.compile(
    r"(?:(?i:(?<!\w)(?:mr|mrs|ms|dr|st|prof)\.|(?<!\w)[ap]\.m\.)|(?<!\w)[A-Z]\.)$"
)


def _trim_terminal_punctuation(text: str, start: int, end: int) -> int:
    """Move `end` left past sentence-ending punctuation and closing quotes.

    Protects dialect/possessive apostrophes (`flyin’`, `Dursleys’`), abbreviations
    (`Mr.`, `Mrs.`, `Ms.`, `Dr.`, `St.`, `Prof.`, `a.m.`, `p.m.`, single initials),
    and the lower bound `start`.
    """
    if end <= start or start < 0 or end > len(text):
        return end
    cur = end
    while cur > start:
        ch = text[cur - 1]
        if ch in _CLOSING_DOUBLE_QUOTES:
            cur -= 1
            continue
        if ch in {"’", "'"} and cur - 2 >= start and text[cur - 2] in _TERMINAL_PUNCT:
            cur -= 1
            continue
        if ch in _TERMINAL_PUNCT:
            if ch == "." and _TITLE_ABBREV_RE.search(text[start:cur]) is not None:
                break
            cur -= 1
            continue
        break
    if cur <= start or not any(c.isalnum() for c in text[start:cur]):
        return end
    return cur


def _normalize_match_text(text: str) -> str:
    cleaned = text.translate(_APOSTROPHE_CHARS).lower()
    return " ".join(cleaned.split())


def _word_stems(word: str) -> set[str]:
    stems = {word}
    if word in _IRREGULAR_LEMMA:
        stems.add(_IRREGULAR_LEMMA[word])
    if len(word) > 4 and word.endswith(("ies", "ied")):
        stems.add(word[:-3] + "y")
        stems.add(word[:-3])
    if len(word) > 4 and word.endswith("ying"):
        stems.add(word[:-4] + "ie")
    if len(word) > 5 and word.endswith("ing"):
        base = word[:-3]
        if not _is_monosyllabic_cvc(base):
            stems.add(base)
        stems.add(base + "e")
        if len(base) >= 4 and base[-1] == base[-2]:
            stems.add(base[:-1])
    if len(word) > 4 and word.endswith("ed"):
        base = word[:-2]
        if not _is_monosyllabic_cvc(base):
            stems.add(base)
        stems.add(word[:-1])
        if len(base) >= 4 and base[-1] == base[-2]:
            stems.add(base[:-1])
    if len(word) > 4 and word.endswith(("es", "er")):
        stems.add(word[:-2])
        stems.add(word[:-1])
    if len(word) > 5 and word.endswith("est"):
        stems.add(word[:-3])
        stems.add(word[:-2])
    if len(word) > 3 and word.endswith("s"):
        stems.add(word[:-1])
    if len(word) > 3 and word.endswith(("e", "y")):
        stems.add(word[:-1])
    for stem in tuple(stems):
        if stem in _IRREGULAR_LEMMA:
            stems.add(_IRREGULAR_LEMMA[stem])
    return {stem for stem in stems if len(stem) >= 3}


def _grounding_tokens(text: str) -> list[str]:
    """Extract normalized tokens, keeping contractions intact and stripping possessive `'s`."""
    tokens: list[str] = []
    for raw in _GROUNDING_WORD_RE.findall(_normalize_match_text(text)):
        if raw.endswith("'s") and len(raw) > 2:
            tokens.append(raw[:-2])
        else:
            tokens.append(raw)
    return tokens


def hint_grounded_in_text(source_text: str, original: str) -> bool:
    """Whether glossary hint `original` is grounded in `source_text`.

    Tries `_find_span` first (exact, apostrophe/case-normalized, gapped, or `to <verb>`
    inflection), then falls back to strict stem matching requiring every content word
    of `original` to match a content word stem in `source_text`.
    """
    if not source_text or not original or not original.strip():
        return False
    if _find_span(source_text, original) is not None:
        return True
    stripped = original.strip().strip(_GROUNDING_OUTER_PUNCT).strip()
    while len(stripped) >= 2 and stripped[0] in "'‘’" and stripped[-1] in "'‘’":
        stripped = stripped[1:-1].strip().strip(_GROUNDING_OUTER_PUNCT).strip()
    if not stripped:
        return False
    if stripped != original.strip() and _find_span(source_text, stripped) is not None:
        return True
    normalized_hint = _normalize_match_text(stripped)
    if normalized_hint.startswith("to ") and len(normalized_hint) > 3:
        bare = normalized_hint[3:].strip()
        if bare:
            normalized_hint = bare
    if normalized_hint.endswith("'"):
        return False
    hint_words = [
        word
        for word in _grounding_tokens(normalized_hint)
        if len(word) >= 3 and word not in _HINT_STOPWORDS
    ]
    if not hint_words:
        return False
    content_text_words = {
        word
        for word in _grounding_tokens(source_text)
        if len(word) >= 3 and word not in _HINT_STOPWORDS
    }
    if not content_text_words:
        return False
    text_stems: set[str] = set()
    for word in content_text_words:
        text_stems.update(_word_stems(word))
    return all(
        hint_word in content_text_words or bool(_word_stems(hint_word) & text_stems)
        for hint_word in hint_words
    )


def _find_span(text: str, quote: str) -> tuple[int, int] | None:
    """Span `(start, end)` of the first match of `quote`, or None when nothing matches.

    Exact word-bounded match wins first, then apostrophe-normalized exact and
    casefolded word-bounded matches, a single-sentence gapped phrase with
    `…`/`...`, or `to` plus a verb matched to an inflected phrase.
    """
    if not quote:
        return None
    exact = _word_bounded_span(text, quote, ignore_case=False)
    if exact is not None:
        return exact
    norm_text = text.translate(_APOSTROPHE_CHARS)
    norm_quote = quote.translate(_APOSTROPHE_CHARS)
    normalized = _word_bounded_span(norm_text, norm_quote, ignore_case=False)
    if normalized is not None:
        return normalized
    folded = _word_bounded_span(norm_text, norm_quote, ignore_case=True)
    if folded is not None:
        return folded
    gapped = _gapped_span(norm_text, norm_quote)
    if gapped is not None:
        return gapped
    return _infinitive_span(text, quote)


def _find_end(text: str, quote: str) -> int | None:
    """End of the first match of `quote`, or None when nothing matches."""
    span = _find_span(text, quote)
    return None if span is None else span[1]


def _word_bounded_span(text: str, quote: str, *, ignore_case: bool) -> tuple[int, int] | None:
    """Span of the first `quote` matching on word boundaries where edges are alphanumeric or apostrophe."""
    stripped = quote.strip()
    if not stripped:
        return None
    left_boundary = r"(?<!\w)" if stripped[0].isalnum() else ""
    right_boundary = r"(?!\w)" if (stripped[-1].isalnum() or stripped[-1] in "'’") else ""
    flags = re.IGNORECASE if ignore_case else 0
    pattern = re.compile(rf"{left_boundary}{re.escape(stripped)}{right_boundary}", flags)
    match = pattern.search(text)
    if match is None:
        return None
    return (match.start(), match.end())


_ELLIPSIS_GAP = re.compile(r"\s*(?:…|\.{3})\s*")
_GAP_BRIDGE = r"[,;:\"'‘’“”()]*\s+(?:[^\s.!?\r\n]+\s+){0,8}[\"'‘’“”(]*"
_CROSS_SENTENCE_MAX_GAP_CHARS = 160


def _gapped_span(text: str, quote: str) -> tuple[int, int] | None:
    """Span of a gapped phrase like `what does … do`, with cross-sentence fallback in the same block."""
    if "…" not in quote and "..." not in quote:
        return None
    parts = [part.strip() for part in _ELLIPSIS_GAP.split(quote.strip()) if part.strip()]
    if len(parts) < 2 or len(parts) > 4:
        return None
    pieces: list[str] = []
    for index, part in enumerate(parts):
        left_b = r"(?<!\w)" if part[0].isalnum() else ""
        right_b = r"(?!\w)" if part[-1].isalnum() else ""
        escaped = re.sub(r"\\ ", r"\\s+", re.escape(part))
        if index == 0:
            pieces.append(f"{left_b}{escaped}")
        else:
            pieces.append(f"{escaped}{right_b}")
    pattern = re.compile(_GAP_BRIDGE.join(pieces), re.IGNORECASE)
    match = pattern.search(text)
    if match is not None:
        return (match.start(), match.end())
    return _cross_sentence_gapped_span(text, parts)


def _cross_sentence_gapped_span(
    text: str,
    parts: Sequence[str],
    *,
    max_total_gap: int = _CROSS_SENTENCE_MAX_GAP_CHARS,
) -> tuple[int, int] | None:
    """Match gapped quote parts sequentially across sentence boundaries within the same block.

    Requires at least 3 parts or at least one multi-word part so tiny 2-word pairs
    like `not … to` never falsely bridge unrelated sentences.
    """
    if any(len(part) < 2 for part in parts):
        return None
    if len(parts) < 3 and not any(len(part.split()) >= 2 for part in parts):
        return None
    search_from = 0
    text_len = len(text)
    while search_from < text_len:
        first = find_quote_span(text[search_from:], parts[0], estimated_start=0)
        if first is None:
            return None
        first_start = search_from + first[0]
        first_end = search_from + first[1]
        cursor = first_end
        prev_end = first_end
        total_gap = 0
        matched = True
        for part in parts[1:]:
            found = find_quote_span(text[cursor:], part, estimated_start=0)
            if found is None:
                matched = False
                break
            abs_start = cursor + found[0]
            abs_end = cursor + found[1]
            gap = abs_start - prev_end
            if gap < 0:
                matched = False
                break
            total_gap += gap
            if total_gap > max_total_gap:
                matched = False
                break
            prev_end = abs_end
            cursor = abs_end
        if matched:
            return (first_start, prev_end)
        search_from = first_start + 1
    return None


def _verbal_infinitive_words(original: str) -> tuple[str, ...] | None:
    """Words after `to` when `original` is a verb infinitive, not `to his surprise`."""
    stripped = original.strip()
    if not stripped.casefold().startswith("to "):
        return None
    words = expression_words(stripped)
    if len(words) < 2 or words[0] != "to" or words[1] in _NOT_A_VERB_AFTER_TO:
        return None
    return words[1:]


def _match_verb_span(
    text: str,
    word: str,
    start: int,
    end: int,
    verb: str,
) -> int | None:
    """End offset of `word` matching `verb`, including colloquial `-in’` participles."""
    del start
    if _same_verb(word, verb):
        return end
    if (
        word.endswith("in")
        and len(word) >= 4
        and end < len(text)
        and text[end] in "'’"
        and _regular_present_or_participle(f"{word}g", verb)
    ):
        return end + 1
    return None


def _infinitive_span(text: str, quote: str) -> tuple[int, int] | None:
    """Span of `to` + verb matched to an inflected phrase in `text`."""
    pattern = _verbal_infinitive_words(quote)
    if not pattern:
        return None
    verb, rest = pattern[0], pattern[1:]
    token_spans = _surface_token_spans(text)
    tokens = [(word, end) for word, _, end in token_spans]
    for index, (word, start, end) in enumerate(token_spans):
        matched_end = _match_verb_span(text, word, start, end, verb)
        if matched_end is None:
            continue
        if not rest:
            return (start, matched_end)
        found = _match_phrase(tokens, index + 1, rest, text=text)
        if found is not None:
            return (start, found)
    return None


def _infinitive_end(text: str, quote: str) -> int | None:
    """End of `to` + verb matched to an inflected phrase in `text`."""
    span = _infinitive_span(text, quote)
    return None if span is None else span[1]


def _surface_token_spans(text: str) -> list[tuple[str, int, int]]:
    """Casefolded words and `(start, end)` offsets of each word in `text`."""
    normalized = text.translate(_APOSTROPHE_CHARS)
    return [
        (match.group(0).casefold(), match.start(), match.end())
        for match in _SURFACE_WORD.finditer(normalized)
    ]


def _surface_tokens(text: str) -> list[tuple[str, int]]:
    """Casefolded words and the exclusive end of each word in `text`."""
    return [(word, end) for word, _, end in _surface_token_spans(text)]


_SINGLE_CONSONANT_CVC_EXCEPTIONS = frozenset({"bus", "gas"})


def _is_monosyllabic_cvc(verb: str) -> bool:
    """Whether `verb` is a single-syllable CVC stem that must double before `-ed`/`-ing`."""
    if len(verb) < 3 or verb in _SINGLE_CONSONANT_CVC_EXCEPTIONS:
        return False
    if verb[-1] in "aeiouwxy" or not _is_vowel(verb, -2) or _is_vowel(verb, -3):
        return False
    vowel_groups = sum(
        1
        for i in range(len(verb))
        if _is_vowel(verb, i) and (i == 0 or not _is_vowel(verb, i - 1))
    )
    return vowel_groups == 1


def _regular_present_or_participle(surface: str, verb: str) -> bool:
    """Valid 3rd-person singular or `-ing` participle of `verb`."""
    if verb.endswith("o"):
        if surface in {f"{verb}es", f"{verb}s"}:
            return True
    elif verb.endswith(("s", "x", "z", "ch", "sh")):
        if surface == f"{verb}es":
            return True
    elif verb.endswith("y") and len(verb) >= 3 and verb[-2] not in "aeiou":
        if surface == f"{verb[:-1]}ies":
            return True
    elif surface == f"{verb}s":
        return True
    if _is_monosyllabic_cvc(verb):
        return surface == f"{verb}{verb[-1]}ing"
    if surface == f"{verb}ing":
        return True
    if verb.endswith("ie") and surface == f"{verb[:-2]}ying":
        return True
    if (
        verb.endswith("e")
        and len(verb) >= 3
        and not verb.endswith(("ee", "ye", "oe"))
        and surface == f"{verb[:-1]}ing"
    ):
        return True
    if (
        len(verb) >= 3
        and verb[-1] not in "aeiouwxy"
        and _is_vowel(verb, -2)
        and not _is_vowel(verb, -3)
        and surface == f"{verb}{verb[-1]}ing"
    ):
        return True
    return False


def _same_verb(surface: str, verb: str) -> bool:
    """Whether `surface` is `verb` or one of its inflected forms."""
    if surface == verb or surface in _IRREGULAR_VERB_FORMS.get(verb, ()):
        return True
    if verb == "be":
        return False
    if _regular_present_or_participle(surface, verb):
        return True
    if verb in _IRREGULAR_VERB_FORMS:
        return False
    if _is_monosyllabic_cvc(verb):
        return surface == f"{verb}{verb[-1]}ed"
    if _same_word(surface, verb):
        return True
    if _regular_ed_stem(surface) == verb:
        return True
    if verb.endswith("e"):
        return surface == f"{verb}d"
    if surface == f"{verb}ed":
        return True
    if verb.endswith("y") and len(verb) >= 3 and verb[-2] not in "aeiou":
        return surface == f"{verb[:-1]}ied"
    if (
        len(verb) >= 3
        and verb[-1] not in "aeiouwxy"
        and _is_vowel(verb, -2)
        and not _is_vowel(verb, -3)
    ):
        return surface == f"{verb}{verb[-1]}ed"
    return False


def _is_determiner_filler(word: str, *, end: int, text: str) -> bool:
    """Whether `word` is an inserted determiner or possessive before a noun phrase."""
    if word in _OBJECT_DETERMINER_FILLERS or word.endswith("'s"):
        return True
    return (
        word.endswith("s")
        and end < len(text)
        and text[end] in "'’"
        and end + 1 < len(text)
        and text[end + 1].isspace()
    )


def _match_phrase(
    tokens: Sequence[tuple[str, int]],
    index: int,
    pattern: tuple[str, ...],
    *,
    text: str = "",
) -> int | None:
    """End of `pattern` in `tokens` from `index`, allowing an object gap."""
    if pattern and pattern[0] in _PHRASE_PREPOSITIONS:
        for skip in range(3):
            found = _match_fixed(tokens, index + skip, pattern)
            if found is not None:
                return found
        return None
    found = _match_fixed(tokens, index, pattern)
    if found is not None:
        return found
    for skip in (1, 2):
        if index + skip < len(tokens) and all(
            _is_determiner_filler(word, end=end, text=text)
            for word, end in tokens[index : index + skip]
        ):
            found = _match_fixed(tokens, index + skip, pattern)
            if found is not None:
                return found
    if index < len(tokens) and tokens[index][0] in _INDIRECT_OBJECT_PRONOUNS:
        found = _match_fixed(tokens, index + 1, pattern)
        if found is not None:
            return found
    return _match_shifted_object(tokens, index, pattern)


def _match_fixed(
    tokens: Sequence[tuple[str, int]],
    index: int,
    pattern: tuple[str, ...],
) -> int | None:
    """End of a contiguous `pattern` with `one's`, `oneself`, and object slots."""
    memo: dict[tuple[int, int], int | None] = {}

    def _search(pos: int, pat: tuple[str, ...]) -> int | None:
        if not pat:
            if pos <= 0 or pos - 1 >= len(tokens):
                return None
            return tokens[pos - 1][1]
        key = (pos, len(pat))
        if key in memo:
            return memo[key]
        head, tail = pat[0], pat[1:]
        if head == _ONE_SLOT:
            for skip in range(3):
                if pos + skip > len(tokens):
                    break
                found = _search(pos + skip, tail)
                if found is not None:
                    memo[key] = found
                    return found
            memo[key] = None
            return None
        if head == _REFLEXIVE_SLOT:
            if pos >= len(tokens) or tokens[pos][0] not in _REFLEXIVE_PRONOUNS:
                memo[key] = None
                return None
            found = _search(pos + 1, tail)
            memo[key] = found
            return found
        if head in _OBJECT_SLOTS:
            if tail:
                for skip in range(1, 4):
                    if pos + skip > len(tokens):
                        break
                    found = _search(pos + skip, tail)
                    if found is not None:
                        memo[key] = found
                        return found
                memo[key] = None
                return None
            if pos >= len(tokens):
                memo[key] = None
                return None
            word = tokens[pos][0]
            if head in {"someone", "somebody", "sb"}:
                matched = word in _PERSONAL_OBJECT_WORDS
            elif head == "sth":
                matched = word in _THING_OBJECT_WORDS
            else:
                matched = word == "something"
            found = tokens[pos][1] if matched else None
            memo[key] = found
            return found
        if pos >= len(tokens) or tokens[pos][0] != head:
            memo[key] = None
            return None
        found = _search(pos + 1, tail)
        memo[key] = found
        return found

    return _search(index, pattern)


def _match_shifted_object(
    tokens: Sequence[tuple[str, int]],
    index: int,
    pattern: tuple[str, ...],
) -> int | None:
    """`throw a dirty look at` also matches `threw Uncle Vernon a dirty look`."""
    if len(pattern) < 2 or pattern[-1] not in _PHRASE_PREPOSITIONS:
        return None
    middle = pattern[:-1]
    if all(token in _PLACEHOLDER_SLOTS for token in middle):
        return None
    for skip in range(1, 3):
        found = _match_fixed(tokens, index + skip, middle)
        if found is not None:
            return found
    return None


def _strip_leading_translation(note: str, translation: str) -> str:
    """Drop a leading unquoted copy of `translation` and the punctuation after it.

    The copy must be the whole note or be followed by `.`, `!`, `?`, `—`, `–`,
    `-`, `:`, or `;`. A longer word that merely starts with the translation stays.
    """
    text = note.strip()
    quoted = translation.strip()
    if not text or not quoted or len(text) < len(quoted):
        return text
    if text[: len(quoted)].casefold() != quoted.casefold():
        return text
    rest = text[len(quoted) :].lstrip()
    if not rest:
        return ""
    if rest[0] not in _LEADING_TRANSLATION_BREAKS:
        return text
    return rest[1:].lstrip()


def _last_anchor_end(
    block_id: str,
    anchors: Sequence[SourceAnchor],
    *,
    block_text: str | None = None,
) -> int | None:
    """End of the rightmost anchor that belongs to this block."""
    local = [anchor for anchor in anchors if anchor.block_id == block_id]
    if not local:
        return None
    rightmost = max(local, key=lambda anchor: (anchor.end, anchor.start))
    if block_text is not None and 0 <= rightmost.start < rightmost.end <= len(block_text):
        return _trim_terminal_punctuation(block_text, rightmost.start, rightmost.end)
    return rightmost.end


_DECLENSION_TAIL = re.compile(
    r"\s*;\s*не\s+склоня(?:ется|ть)\.?$",
    re.IGNORECASE,
)
_DECLENSION_SENTENCE_CORE = (
    r"(?:"
    r"не\s+склонять|"
    r"(?:имя|фамилия|название)(?:\s+[А-ЯЁA-Z][\w-]*)?\s+не\s+склоня(?:ется|ть)|"
    r"при\s+слове\s+[«\"][^»\"]+[»\"]\s+(?:имя|фамилия|название)(?:\s+\S+)?\s+не\s+склоня(?:ется|ть)"
    r")\.?"
)
_DECLENSION_STANDALONE = re.compile(rf"^{_DECLENSION_SENTENCE_CORE}$", re.IGNORECASE)
_DECLENSION_TRAILING_SENTENCE = re.compile(
    rf"(?<=[.!?])\s+{_DECLENSION_SENTENCE_CORE}$", re.IGNORECASE
)


_HEADWORD_QUOTES = (("«", "»"), ('"', '"'), ("“", "”"), ("„", "“"), ("'", "'"))


def _strip_leading_headword(text: str, headword: str, *, exact: bool = False) -> str:
    """Drop a redundant headword and its separator.

    Plain `-` requires surrounding spaces so hyphenated compounds (`mini-юбка`,
    `Wi-Fi`) are preserved. Regex matching keeps slice indices exact under Unicode.
    """
    stripped = text.strip()
    if not stripped or not headword.strip():
        return stripped
    norm_text = stripped.translate(_APOSTROPHE_CHARS)
    for head in (headword.strip(),) if exact else _headwords(headword):
        norm_head = head.translate(_APOSTROPHE_CHARS)
        escaped = re.escape(norm_head)
        variants = "|".join(f"{left}{escaped}{right}" for left, right in _HEADWORD_QUOTES)
        match = re.match(
            rf"(?:{escaped}|{variants})(?:\s+[—–-]\s+|\s*[—–:]\s*)",
            norm_text,
            re.IGNORECASE,
        )
        if match is not None:
            candidate = stripped[match.end() :].lstrip()
            if candidate:
                return candidate
    return stripped


def _strip_declension_directive(text: str) -> str:
    """Remove translator-only Russian declension directives leaked into notes."""
    current = text.strip()
    if not current:
        return ""
    if _DECLENSION_STANDALONE.fullmatch(current):
        return ""
    current = _DECLENSION_TRAILING_SENTENCE.sub("", current).rstrip()
    had_period = current.endswith(".")
    trimmed = _DECLENSION_TAIL.sub("", current).rstrip()
    if trimmed != current:
        if had_period and trimmed and trimmed[-1] not in ".!?":
            return f"{trimmed}."
        return trimmed
    return current


def _body(*parts: str) -> tuple[str, ...]:
    """Drop reference phrases, speech-verb boilerplate, editorial tails, and AI disclaimers.

    A piece that becomes empty is omitted. The colon form of the reference
    phrase is removed first so a following colon is not left behind.
    """
    cleaned = []
    for part in parts:
        text = part.replace("\u00ad", "")
        text = text.replace(_REFERENCE_COLON, "").replace(_REFERENCE, "")
        text = _strip_speech_verb_note(text)
        text = _strip_editorial_tail(text)
        text = _strip_declension_directive(text)
        text = _strip_ai_disclaimer(text)
        if text:
            cleaned.append(text)
    return tuple(cleaned)


def _strip_ai_disclaimer(text: str) -> str:
    """Remove the unconfirmed-wordplay disclaimer and fix the Are there label.

    One neighboring space is removed with the sentence so a gap does not stay doubled.
    Spaces left by other cuts are kept.
    """
    current = _cut_piece(text, _UNCONFIRMED_WORDPLAY)
    current = _cut_piece(current, _UNCONFIRMED_WORDPLAY_TAIL)
    current = current.replace(_TAG_QUESTION_LABEL, _TAG_QUESTION_REPLACEMENT)
    return current.strip()


def _cut_piece(text: str, piece: str) -> str:
    """Remove `piece`, and one adjacent space when the piece sits between words."""
    spaced = f" {piece}"
    if spaced in text:
        text = text.replace(spaced, "")
    return text.replace(piece, "")


def _strip_speech_verb_note(text: str) -> str:
    """Remove a leading «помета к глаголу речи», with or without a colon."""
    current = text.strip()
    while current.casefold().startswith(_SPEECH_VERB_NOTE):
        rest = current[len(_SPEECH_VERB_NOTE) :].lstrip()
        if rest.startswith(":"):
            rest = rest[1:].lstrip()
        if rest == current:
            break
        current = rest
    return current


def _strip_editorial_tail(text: str) -> str:
    """Remove a trailing self-check remark. The same words mid-sentence stay."""
    current = text.strip()
    changed = True
    while changed:
        changed = False
        for tail in _EDITORIAL_TAILS:
            if current.endswith(tail):
                current = current[: -len(tail)].rstrip()
                changed = True
                break
    return current


def _agreement_restatement(note: str) -> bool:
    """True when a hint note only restates that the speaker agrees."""
    text = _strip_editorial_tail(
        note.replace(_REFERENCE_COLON, "").replace(_REFERENCE, "")
    ).casefold()
    return any(text.startswith(prefix) for prefix in _AGREEMENT_NOTE_PREFIXES)


def _cleaned_hint_note(note: str | None) -> str:
    """Hint note after boilerplate removal, or empty when it only restates agreement."""
    if not note or not note.strip() or _agreement_restatement(note):
        return ""
    pieces = _body(note)
    return pieces[0] if pieces else ""


def _plain_lexical(
    original: str,
    ids: Sequence[str],
    known: Mapping[str, Difficulty],
) -> bool:
    """A single word (including hyphenated) or a short `-ed` phrasal verb without a signal difficulty."""
    if any(item_id in known and known[item_id].kind in _SIGNAL_KINDS for item_id in ids):
        return False
    words = expression_words(original)
    if len(words) == 1:
        return True
    if words and len(original.strip().split()) == 1:
        return True
    return (
        len(words) == 2
        and words[1] in _PARTICLES
        and _regular_ed_stem(words[0]) is not None
    )


def _to_infinitive_term(original: str) -> str | None:
    """`to` + infinitive for a regular `-ed` verb or verb plus particle.

    An original that is already `to` plus a verb keeps that spelling.
    `to his surprise` is not an infinitive.
    """
    stripped = original.strip()
    if _verbal_infinitive_words(stripped) is not None:
        return stripped
    words = expression_words(original)
    if len(words) == 1:
        stem = _regular_ed_stem(words[0])
        return None if stem is None else f"to {stem}"
    if len(words) == 2 and words[1] in _PARTICLES:
        stem = _regular_ed_stem(words[0])
        return None if stem is None else f"to {stem} {words[1]}"
    return None


def _regular_ed_stem(word: str) -> str | None:
    """Dictionary stem of a regular English past form, without `to`."""
    if len(word) <= 3 or not word.endswith("ed") or word.casefold() in _NON_VERB_ED_WORDS:
        return None
    if word.endswith("ied") and len(word) > 4:
        return word[:-3] + "y"
    if word[-3] in "aeiou":
        return None
    if len(word) > 4 and word[-3] == "l" and word[-4] in _LE_CONSONANTS:
        return word[:-1]
    stem = word[:-2]
    if not any(char in "aeiou" for char in stem):
        return None
    if (
        len(stem) >= 4
        and stem[-1] == stem[-2]
        and stem[-1] in _DOUBLED_CONSONANTS
        and _is_vowel(stem, -3)
        and not _is_vowel(stem, -4)
    ):
        return stem[:-1]
    if _magic_e(stem):
        return stem + "e"
    return stem


def _is_vowel(stem: str, index: int) -> bool:
    """Whether `stem[index]` is a vowel. `u` after `q` is not."""
    if index < 0:
        index += len(stem)
    if index < 0 or index >= len(stem):
        return False
    char = stem[index]
    if char not in "aeiou":
        return False
    return not (char == "u" and index > 0 and stem[index - 1] == "q")


def _magic_e(stem: str) -> bool:
    """Whether `stem` dropped a silent `e` before `-ed`."""
    if stem == "us":
        return True
    if len(stem) < 3 or stem in _NO_SILENT_E_WORDS or stem[-1] in "aeiouwxy":
        return False
    if stem.endswith(_SILENT_E_TAILS):
        return True
    if stem.endswith("g") and not stem.endswith(("ng", "gg")) and _is_vowel(stem, -2):
        return True
    if stem.endswith("z") and not stem.endswith("zz"):
        return True
    if stem.endswith("s") and not stem.endswith("ss") and stem not in {"focus", "bias", "bus", "gas"}:
        return True
    vowels = [index for index in range(len(stem)) if _is_vowel(stem, index)]
    if len(vowels) == 1 and vowels[0] == len(stem) - 2:
        return True
    return (
        len(vowels) >= 2
        and _is_vowel(stem, -2)
        and not _is_vowel(stem, -3)
        and stem.endswith(_SILENT_E_SYLLABLES)
    )


def _headword_gloss(note: str, original: str) -> bool:
    """Whether `note` starts by repeating the English word or its stem and a dash."""
    folded = note.strip().casefold()
    for head in _headwords(original):
        if not folded.startswith(head):
            continue
        if folded[len(head) :].lstrip().startswith(_DASHES):
            return True
    return False


def _headwords(original: str) -> tuple[str, ...]:
    """Spellings that count as repeating `original` at the start of a gloss."""
    words = expression_words(original)
    heads: list[str] = []
    if words:
        heads.append(" ".join(words))
    bare = original.strip().casefold()
    if bare:
        heads.append(bare)
    infinitive = _verbal_infinitive_words(original)
    if infinitive:
        heads.append(" ".join(infinitive))
    stem = None
    if len(words) == 1:
        stem = _regular_ed_stem(words[0])
    elif len(words) == 2 and words[1] in _PARTICLES:
        stem = _regular_ed_stem(words[0])
        if stem:
            heads.append(f"{stem} {words[1]}")
    if stem:
        heads.append(stem)
    unique = list(dict.fromkeys(head for head in heads if head))
    unique.sort(key=len, reverse=True)
    return tuple(unique)


def _capitalize_first(text: str) -> str:
    """Capitalize the first alphabetic character of `text` when it is lowercase."""
    for idx, ch in enumerate(text):
        if ch.isalpha():
            if ch.islower():
                return text[:idx] + ch.upper() + text[idx + 1 :]
            return text
    return text


def _note_mentions_original(note: str, original: str) -> bool:
    """Whether `note` already mentions `original` (or its infinitive headword)."""
    if not note.strip() or not original.strip():
        return False
    norm_note = note.translate(_APOSTROPHE_CHARS).casefold()
    for head in _headwords(original):
        norm_head = head.translate(_APOSTROPHE_CHARS).casefold()
        if not norm_head:
            continue
        left_b = r"(?<!\w)" if norm_head[0].isalnum() else ""
        right_b = r"(?!\w)" if norm_head[-1].isalnum() else ""
        if re.search(rf"{left_b}{re.escape(norm_head)}{right_b}", norm_note) is not None:
            return True
    return False


def _note_quotes_translation(note: str, translation: str) -> bool:
    """Whether `note` already contains the translation inside « », "...", or “...”."""
    quoted = translation.strip()
    if not quoted or not note.strip():
        return False
    folded_note = note.casefold()
    folded_quoted = quoted.casefold()
    return any(
        f"{left}{folded_quoted}{right}" in folded_note
        for left, right in (("«", "»"), ('"', '"'), ("“", "”"))
    )


def _has_russian_infinitive(text: str) -> bool:
    """Whether `text` already contains a Russian verb infinitive."""
    return any(
        match.group(0).casefold().endswith(_RU_INFINITIVE_ENDINGS)
        for match in _RU_TOKEN.finditer(text)
    )


def _is_ru_verb_modifier(folded: str) -> bool:
    """Whether `folded` (lowercase, `ё` -> `е`) can precede a clause-head verb."""
    if folded in _RU_PARTICLES or folded in _RU_COMMON_ADVERBS:
        return True
    if folded.endswith(("ски", "ком", "ьем")):
        return len(folded) >= 5
    if folded.endswith(("о", "е")) and len(folded) >= 4:
        if folded in _RU_NON_ADVERB_O_E_NOUNS:
            return False
        if folded.endswith(("ое", "ее", "ние", "тие", "ство", "ище")):
            return False
        return True
    return False


def _russian_past_to_infinitive(text: str) -> str:
    """Past-tense Russian verbs in a clause head become infinitives. Other words stay."""
    converted_in_clause = False
    clause_blocked = False
    leading_modifiers = 0
    pieces: list[str] = []
    cursor = 0
    for match in _RU_TOKEN.finditer(text):
        pieces.append(text[cursor : match.start()])
        token = match.group(0)
        cursor = match.end()
        if token in {",", ";"}:
            converted_in_clause = False
            clause_blocked = False
            leading_modifiers = 0
            pieces.append(token)
            continue
        folded = token.casefold().replace("ё", "е")
        if folded in _RU_CONJUNCTIONS:
            converted_in_clause = False
            clause_blocked = False
            leading_modifiers = 0
            pieces.append(token)
            continue
        if converted_in_clause or clause_blocked:
            pieces.append(token)
            continue
        if folded in _RU_PREPOSITIONS:
            clause_blocked = True
            pieces.append(token)
            continue
        replaced = _russian_token(token)
        if replaced != token:
            converted_in_clause = True
            pieces.append(replaced)
            continue
        if leading_modifiers < 2 and _is_ru_verb_modifier(folded):
            leading_modifiers += 1
        else:
            clause_blocked = True
        pieces.append(token)
    pieces.append(text[cursor:])
    return "".join(pieces)


def _russian_token(word: str) -> str:
    key = word.casefold().replace("ё", "е")
    converted = _RU_IRREGULAR.get(key)
    if converted is None:
        converted = _regular_ru_past(key)
    if converted is None:
        return word
    if word[:1].isupper():
        return converted[:1].upper() + converted[1:]
    return converted


def _regular_ru_past(word: str) -> str | None:
    """Infinitive of a regular past form, or None when `word` is not one."""
    if word in _RU_NON_VERB_PAST:
        return None
    for ending, suffix in _RU_PAST:
        if not word.endswith(ending) or len(word) == len(ending):
            continue
        stem = word[: -len(ending)]
        minimum = 2 if suffix.startswith("ну") else 3
        if len(stem) < minimum:
            continue
        return stem + suffix
    return None


def _collapse(
    drafts: Sequence[_Draft],
    plan: ContentPlan | None,
    *,
    source_language: str | None = None,
    target_language: str | None = None,
) -> list[LayoutNote]:
    """Collapse drafts that share one difficulty anchor tuple into one note."""
    notes: list[LayoutNote] = []
    consumed = [False] * len(drafts)
    for index, draft in enumerate(drafts):
        if consumed[index]:
            continue
        if draft.anchors is None:
            consumed[index] = True
            notes.append(
                _note_from(
                    (draft,),
                    plan,
                    source_language=source_language,
                    target_language=target_language,
                )
            )
            continue
        group: list[_Draft] = []
        for other_index, other in enumerate(drafts):
            if consumed[other_index] or other.anchors != draft.anchors:
                continue
            consumed[other_index] = True
            group.append(other)
        notes.append(
            _note_from(
                tuple(group),
                plan,
                source_language=source_language,
                target_language=target_language,
            )
        )
    return notes


_FALSE_FRIEND_WARNING_RE = re.compile(
    r"\bне\s+пута(?:йте|ть)\s+со?\s+(?:русск|(?:словом\s+)?[«\"'„][А-Яа-яЁё])"
    r"|\bложн\w*\s+друг\w*\s+переводчик",
    re.IGNORECASE,
)


def _extract_leading_kind_labels(
    body: tuple[str, ...],
    labels: tuple[str, ...],
    *,
    suppress_promoted_labels: frozenset[str] = frozenset(),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Promote leading `KIND_LABELS` prefixes and false-friend warnings into `labels`."""
    if not body:
        return body, labels
    label_list = list(labels)
    false_friend_label = KIND_LABELS.get("false_friend")
    pieces = list(body)
    prefix_candidates = [
        pair
        for canonical in _CANONICAL_KIND_LABELS
        for stem in (canonical.strip().rstrip(".:").casefold(),)
        for pair in ((("ложный друг переводчика", canonical), (stem, canonical)) if stem == "ложный друг" else ((stem, canonical),))
    ]
    for index, raw_piece in enumerate(pieces):
        current, changed = raw_piece, True
        while changed:
            changed = False
            stripped = current.lstrip()
            folded = stripped.casefold()
            for stem, canonical in prefix_candidates:
                if index > 0 and canonical != false_friend_label:
                    continue
                for sep in (".", ":"):
                    prefix = f"{stem}{sep}"
                    if folded.startswith(prefix) and (rest := stripped[len(prefix) :].lstrip()):
                        if "а" <= rest[0] <= "я" or rest[0] == "ё":
                            rest = rest[0].upper() + rest[1:]
                        if canonical not in label_list and canonical not in suppress_promoted_labels:
                            label_list.append(canonical)
                        current, changed = rest, True
                        break
                if changed:
                    break
        pieces[index] = current
    if (
        false_friend_label is not None
        and false_friend_label not in label_list
        and false_friend_label not in suppress_promoted_labels
        and any(_FALSE_FRIEND_WARNING_RE.search(piece) for piece in pieces)
    ):
        label_list.append(false_friend_label)
    updated_body = tuple(pieces)
    return (body, labels) if updated_body == body and len(label_list) == len(labels) else (updated_body, tuple(label_list))


def _strip_duplicate_kind_prefixes(
    body: tuple[str, ...],
    labels: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Remove repeated prefixes and retain one body fragment if all are labels."""
    if not body or not labels:
        return body, labels
    base_stems = tuple(
        dict.fromkeys(
            label.strip().rstrip(".:").casefold()
            for label in labels
            if label and label.strip()
        )
    )
    if not base_stems:
        return body, labels
    match_stems: list[str] = []
    for stem in base_stems:
        if stem == "ложный друг":
            match_stems.append("ложный друг переводчика")
        match_stems.append(stem)
    stems = tuple(dict.fromkeys(match_stems))
    cleaned_pieces: list[str] = []
    fallback: tuple[str, str] | None = None
    for text in body:
        changed = True
        while changed:
            changed = False
            stripped = text.lstrip()
            folded = stripped.casefold()
            for stem in stems:
                if not folded.startswith(stem):
                    continue
                after = stripped[len(stem) :]
                rest: str | None = None
                if after.startswith((":", ".")):
                    rest = after[1:].lstrip()
                else:
                    after_ws = after.lstrip()
                    if after_ws.startswith(_DASHES):
                        rest = after_ws[1:].lstrip()
                if rest is not None:
                    if not rest and fallback is None:
                        fallback = stripped.rstrip(), stem
                    elif rest and ("а" <= rest[0] <= "я" or rest[0] == "ё"):
                        rest = rest[0].upper() + rest[1:]
                    text = rest
                    changed = True
                    break
        if text:
            cleaned_pieces.append(text)
    if not cleaned_pieces and fallback is not None:
        retained_text, retained_stem = fallback
        if retained_stem == "ложный друг переводчика":
            retained_stem = "ложный друг"
        remaining_labels = tuple(
            label for label in labels if label.strip().rstrip(".:").casefold() != retained_stem
        )
        return (retained_text,), remaining_labels
    return tuple(cleaned_pieces), labels


def _normalize_secondary_body_casing(body: tuple[str, ...]) -> tuple[str, ...]:
    """Capitalize Cyrillic secondary sentences ending in `.!?`; keep Latin headwords and short appositives untouched."""
    if len(body) < 2:
        return body
    normalized = [body[0]]
    changed = False
    for piece in body[1:]:
        stripped = piece.strip()
        if (
            stripped
            and ("а" <= stripped[0] <= "я" or stripped[0] == "ё")
            and stripped.rstrip("»\"')").endswith((".", "!", "?"))
        ):
            normalized.append(stripped[0].upper() + stripped[1:])
            changed = True
        else:
            normalized.append(piece)
    return tuple(normalized) if changed else body


def _deduplicate_headword_body(term: str, body: tuple[str, ...]) -> tuple[str, ...]:
    cleaned = tuple(_strip_leading_headword(piece, term, exact=True) for piece in body)
    if len(cleaned) >= 2 and cleaned[1] != body[1]:
        gloss = re.escape(cleaned[0].strip().rstrip("."))
        if re.match(rf"(?:это\s+)?[«\"“„']?{gloss}(?=[\s»\"”’',;:.!?]|$)", cleaned[1], re.IGNORECASE):
            return cleaned[1:]
    return cleaned


def _note_from(
    drafts: Sequence[_Draft],
    plan: ContentPlan | None,
    *,
    source_language: str | None = None,
    target_language: str | None = None,
) -> LayoutNote:
    """One note. Labels follow plan order; body pieces keep source order."""
    label_ids = [item_id for draft in drafts for item_id in draft.label_ids]
    kind_ids = [item_id for draft in drafts for item_id in draft.kind_ids]
    labels, kinds = _project(label_ids, kind_ids, plan)
    extra_labels = tuple(
        dict.fromkeys(
            label
            for draft in drafts
            for label in draft.explicit_labels
            if label not in labels
        )
    )
    all_labels = (*labels, *extra_labels)
    raw_body = tuple(piece for draft in drafts for piece in draft.body)
    body_language = _first(draft.body_language for draft in drafts)
    effective_source = source_language or "en"
    effective_target = target_language or "ru"
    speech_label = KIND_LABELS.get("speech_style")
    false_friend_label = KIND_LABELS.get("false_friend")
    suppress_set: set[str] = set()
    if body_language is not None and body_language == effective_source:
        if false_friend_label is not None:
            suppress_set.add(false_friend_label)
        if speech_label is not None and body_language != effective_target:
            suppress_set.add(speech_label)
    suppress_promoted = frozenset(suppress_set)
    promoted_body, promoted_labels = _extract_leading_kind_labels(
        raw_body,
        all_labels,
        suppress_promoted_labels=suppress_promoted,
    )
    cleaned_body, cleaned_labels = _strip_duplicate_kind_prefixes(promoted_body, promoted_labels)
    ipa_owner = next((draft for draft in drafts if draft.ipa is not None), None)
    term = _first(draft.term for draft in drafts)
    source_spans = {draft.source_span for draft in drafts if draft.body}
    if term is not None and not drafts[0].is_standalone_ipa:
        cleaned_body = _deduplicate_headword_body(term, cleaned_body)
    return LayoutNote(
        labels=cleaned_labels,
        term=term,
        ipa=None if ipa_owner is None else ipa_owner.ipa,
        variant=None if ipa_owner is None else ipa_owner.variant,
        body=_normalize_secondary_body_casing(cleaned_body),
        marker_end=_earliest(drafts),
        origin=drafts[0].origin,
        difficulty_kinds=kinds,
        ipa_form=None if ipa_owner is None else ipa_owner.ipa_form,
        is_standalone_ipa=any(draft.is_standalone_ipa for draft in drafts),
        body_language=body_language,
        source_span=source_spans.pop() if len(source_spans) == 1 else None,
    )


def _project(
    label_ids: Sequence[str],
    kind_ids: Sequence[str],
    plan: ContentPlan | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Russian labels and kind names in `plan.difficulties` order."""
    if plan is None:
        return (), ()
    labeled = set(label_ids)
    kinds = set(kind_ids)
    labels: list[str] = []
    difficulty_kinds: list[str] = []
    for difficulty in plan.difficulties:
        if difficulty.id in kinds:
            difficulty_kinds.append(difficulty.kind)
        if difficulty.id not in labeled:
            continue
        label = KIND_LABELS.get(difficulty.kind)
        if label is not None and label not in labels:
            labels.append(label)
    return tuple(labels), tuple(difficulty_kinds)


def _first(values: Iterable[str | None]) -> str | None:
    for value in values:
        if value is not None:
            return value
    return None


def _earliest(drafts: Sequence[_Draft]) -> int | None:
    markers = [draft.marker_end for draft in drafts if draft.marker_end is not None]
    if not markers:
        return None
    return min(markers)


def _marker_key(note: LayoutNote) -> tuple[bool, int]:
    """Marked notes by offset, then unmarked notes. Equal keys keep source order."""
    if note.marker_end is None:
        return (True, 0)
    return (False, note.marker_end)
