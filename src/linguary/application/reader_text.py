"""A conservative policy for final learner text; it makes no semantic guarantees."""
from collections.abc import Sequence
from dataclasses import replace
import re
import unicodedata

from linguary.application.a2_core_vocab import non_core_a2_words
from linguary.application.analysis_merge import _significant_summary_stems, dominant_script
from linguary.application.ports.language_detection import LanguageDetector
from linguary.application.retry_policy import ResultValidationError
from linguary.domain import BlockProcessingResult
from linguary.domain.llm_log import Violation

_SERVICE_TOKEN = re.compile(r'\b(?:b\d+|source_block_id|difficulty_id|artifact_index)\b', re.IGNORECASE)
_EXPLANATION_LABEL = re.compile(r'\[b\d+\]\s*(?:[:—–-]\s*)?', re.IGNORECASE)
_LEADING_EN_DASH = re.compile(r'^– ', re.MULTILINE)
_EXPLANATIONS = frozenset({'before_you_read.explanation', 'glossary_hint.note', 'language_note.note'})
_GLOSSARY_NOTE_MONOLOGUE_RE = re.compile(r'\?\s*(?:Нет|Да|Или|Точнее|Хотя)\s*:', re.IGNORECASE)
_INDECLINABLE_CLAIM_BEFORE_RE = re.compile(
    r'(?<![А-ЯЁа-яё-])(?P<open>[«"\'„“]\s*)?(?P<word>[А-ЯЁа-яё]{3,})(?![А-ЯЁа-яё])(?P<close>\s*[»"\'”])?'
    r'(?:\s*[—–-]\s*|\s+)(?:(?:обычно|здесь|как\s+правило)\s+)?не\s+склоня(?:ет|ют)ся\b',
    re.IGNORECASE,
)
_INDECLINABLE_CLAIM_AFTER_RE = re.compile(
    r'\bне\s+склоня(?:ет|ют)ся\s+'
    r'(?:(?P<meta>фамилия|имя|слово|название|прозвище|термин)\s+)?'
    r'(?P<open>[«"\'„“]\s*)?(?P<word>[А-ЯЁа-яё]{3,})(?![А-ЯЁа-яё])(?P<close>\s*[»"\'”])?',
    re.IGNORECASE,
)
_PREPOSITION_BEFORE_RE = re.compile(
    r'(?:^|[^\wА-ЯЁа-яё])'
    r'(?:в|во|на|у|для|при|по|о|об|от|из|к|с|со|без|под|над|перед|после|между|через)\s+$',
    re.IGNORECASE,
)
_CYRILLIC_WORD_RE = re.compile(r'[А-ЯЁа-яё]+')
_FEMALE_CAVEAT_RE = re.compile(r'(?:(?<!\w)жен\.(?!\w)|\b(?:женск\w*|женщин\w*)\b)', re.IGNORECASE)
_MALE_CAVEAT_RE = re.compile(r'(?:(?<!\w)муж\.(?!\w)|\b(?:мужск\w*|мужчин\w*)\b)', re.IGNORECASE)
_INDECLINABLE_META_WORDS: frozenset[str] = frozenset({
    'фамилия', 'имя', 'слово', 'название', 'прозвище', 'титул', 'термин',
    'существительное', 'выражение', 'форма', 'вариант', 'перевод', 'переводе',
    'текст', 'тексте', 'книга', 'книге', 'контексте', 'случае',
    'собственное', 'собственный', 'собственная', 'нарицательное',
    'она', 'оно', 'они', 'которое', 'которая', 'который', 'которые',
    'обычно', 'здесь', 'всегда', 'никогда', 'также', 'тоже',
})
_RU_DECLENSION_ENDINGS: frozenset[str] = frozenset({
    'а', 'я', 'у', 'ю', 'е', 'и', 'ы',
    'ом', 'ем', 'ой', 'ей', 'ою', 'ею', 'ью',
    'ов', 'ев', 'ам', 'ям', 'ами', 'ями', 'ах', 'ях',
})


def _top_level_clause_ends(text: str) -> list[int]:
    """Indices of `.`, `!`, or `;` at parenthesis depth 0 followed by whitespace or end."""
    ends: list[int] = []
    depth = 0
    for idx, ch in enumerate(text):
        if ch == '(':
            depth += 1
        elif ch == ')' and depth > 0:
            depth -= 1
        elif depth == 0 and ch in '.!;' and (idx + 1 == len(text) or text[idx + 1].isspace()):
            ends.append(idx)
    return ends


def _strip_note_monologue(text: str) -> str:
    """Drop internal LLM monologue leakage (`? Нет:` / `? Да:` / `? Или:` / `? Точнее:` / `? Хотя:`)."""
    match = _GLOSSARY_NOTE_MONOLOGUE_RE.search(text)
    if match is None:
        return text
    prefix = text[: match.start()]
    open_paren = prefix.rfind('(')
    if open_paren != -1 and ')' not in prefix[open_paren:]:
        return prefix[:open_paren].rstrip(' ,;:-—–')
    ends = _top_level_clause_ends(prefix)
    if not ends:
        return ''
    kept = prefix[: ends[-1] + 1].strip()
    return kept.rstrip(';').strip() if kept.endswith(';') else kept


def _split_note_clauses(text: str) -> list[str]:
    """Split note into top-level sentence/semicolon clauses without breaking inside parentheses."""
    clauses: list[str] = []
    start = 0
    for end in _top_level_clause_ends(text):
        segment = text[start : end + 1].strip()
        if segment:
            clauses.append(segment)
        start = end + 1
    tail = text[start:].strip()
    if tail:
        clauses.append(tail)
    return clauses


def _is_contradictory_indeclinable_clause(clause: str) -> bool:
    """True when a clause claims `<word> не склоняется` yet contains a declined form of that word."""
    claimed_words: list[tuple[str, bool]] = []
    for match in _INDECLINABLE_CLAIM_BEFORE_RE.finditer(clause):
        is_quoted = bool(match.group('open') and match.group('close'))
        if not is_quoted and _PREPOSITION_BEFORE_RE.search(clause[: match.start()]):
            continue
        claimed_words.append((match.group('word'), is_quoted))
    for match in _INDECLINABLE_CLAIM_AFTER_RE.finditer(clause):
        raw_word = match.group('word')
        is_quoted = bool(match.group('open') and match.group('close'))
        if match.group('meta') or is_quoted or raw_word[0].isupper():
            claimed_words.append((raw_word, is_quoted))
    if not claimed_words or (_FEMALE_CAVEAT_RE.search(clause) and _MALE_CAVEAT_RE.search(clause)):
        return False
    tokens = [tok.casefold().replace('ё', 'е') for tok in _CYRILLIC_WORD_RE.findall(clause)]
    for raw_word, is_quoted in claimed_words:
        norm_word = raw_word.casefold().replace('ё', 'е')
        if len(norm_word) < 3 or (not is_quoted and norm_word in _INDECLINABLE_META_WORDS):
            continue
        stems = (norm_word, norm_word[:-1]) if (len(norm_word) >= 4 and norm_word[-1] in 'аяеиоуыэюьй') else (norm_word,)
        if any(
            tok != norm_word and tok.startswith(stem) and tok[len(stem):] in _RU_DECLENSION_ENDINGS
            for tok in tokens for stem in stems
        ):
            return True
    return False


def sanitize_glossary_note(note: str) -> str:
    """Remove leaked LLM self-talk and self-contradictory indeclinability claims from a glossary note."""
    if not note or not note.strip():
        return ''
    cleaned = _strip_note_monologue(note.strip())
    if not cleaned:
        return ''
    kept = [clause for clause in _split_note_clauses(cleaned) if not _is_contradictory_indeclinable_clause(clause)]
    if not kept:
        return ''
    joined = ' '.join(kept).strip()
    return joined.rstrip(';').strip() if joined.endswith(';') else joined
# Keep short but informative paragraphs; lower scores mean the expected language is unlikely.
_A2_SUMMARY_LANGUAGE_MIN_PROBABILITY = 0.05
_A2_SUMMARY_HEADING_PREFIX_RE = re.compile(
    r"^(?:previously\s+in\s+(?:the\s+)?chapter(?:\s+[\w-]+)?|chapter(?:\s+[\w-]+)?\s+summary|summary)\s*[:—–-]\s*",
    re.IGNORECASE,
)
A2_SUMMARY_MAX_SENTENCES = 6
A2_SUMMARY_WARNING_MAX_WORDS = 22
A2_SUMMARY_HARD_MAX_SENTENCE_WORDS = 26
_A2_SUMMARY_MIN_ANCHOR_STEMS = 4
_DEFAULT_A2_WARNING_MAX_WORDS = 15
_TITLE_PERIOD = re.compile(r'\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St)\.', re.IGNORECASE)
_ABBREV_PERIOD = re.compile(r'\b(?:(?:e\.g|i\.e)\.|No\.(?=\s*\d))', re.IGNORECASE)
_INITIAL_PERIOD = re.compile(r'\b[A-Z]\.')
_ELLIPSIS_LOWER_RE = re.compile(r'\.{3}(?=\s*([^\W\d_]))')
_APOSTROPHES = str.maketrans({'\u2019': "'", '\u2018': "'", '\u02bc': "'", '`': "'"})
_A2_PRESENT_SIMPLE_DURATION_VERB = re.compile(
    r'\b(live|lives|stay|stays|work|works|know|knows)\b',
    re.IGNORECASE,
)
_A2_DURATION_FOR = re.compile(
    r'\bfor\s+(?:a\s+long\s+time|many\s+years|years|centuries|months)\b',
    re.IGNORECASE,
)
_A2_DETERMINER_BEFORE = re.compile(
    r'\b(?:a|an|the|my|your|his|her|its|our|their|this|that|these|those)\s*$',
    re.IGNORECASE,
)
_A2_NOMINAL_VERB_FORMS = frozenset({'live', 'lives', 'stay', 'stays', 'work', 'works'})
_A2_PREPOSITION_BEFORE = re.compile(
    r'\b(?:at|in|on|for|from|of|with|without|into|after|before|during|about)\s*$',
    re.IGNORECASE,
)
_A2_BASE_VERB_AUX_BEFORE = re.compile(
    r"(?:"
    r"(?:\b(?:have|has|had|will|would|did|haven't|hasn't|hadn't|won't|wouldn't|didn't"
    r"|can|could|may|might|must|should|shall|cannot|can't|couldn't|mightn't|mustn't|shouldn't)"
    r"|(?:'ve|'s|'ll|'d))"
    r"(?:\s+(?:not|never|always|still|just|already|only|also|really|probably|ever|rather|even|been|got|going|to)){0,3}"
    r"|\bto"
    r")\s*$",
    re.IGNORECASE,
)
_A2_QUESTION_AUX_BEFORE = re.compile(
    r"(?:^|[,;:]\s*|\b(?:and|but|or)\s+)[“\"']?"
    r"(?:haven't|hasn't|hadn't|won't|wouldn't|didn't|don't|doesn't"
    r"|can't|couldn't|mightn't|mustn't|shouldn't|shan't"
    r"|have|has|had|will|would|did|can|could|may|might|must|should|shall)"
    r"(?:\s+not)?"
    r"(?:\s+[A-Za-z']+){1,4}\s*$",
    re.IGNORECASE,
)
_A2_COORDINATED_MODAL_BEFORE = re.compile(
    r"(?:^|[,;:]\s*)"
    r"[^,;:]*\b(?:will|would|did|can|could|may|might|must|should|shall|'ll|'d)\b"
    r"[^,;:]*\band\s*$",
    re.IGNORECASE,
)
_A2_CLAUSE_BREAK_BETWEEN_VERB_AND_FOR = re.compile(
    r"(?:[;:]"
    r"|,\s*(?:and|but|or|so|yet|while|when|where|because|although|though)\b"
    r"|\bthat\s+(?:i|you|he|she|it|we|they|there)\b"
    r"|\b(?:which|who|whom|whose|where|when|while|because|although|though|if|unless"
    r"|have|has|had|will|would|did|wait|waits|waited|waiting|lived|stayed|worked|known)\b"
    r"|(?:'ve|'d|'ll)\b)",
    re.IGNORECASE,
)
_A2_IRREGULAR_PAST = (
    r"was|were|went|came|saw|had|did|made|took|gave|found|left|kept|met|felt|"
    r"told|said|got|became|began|held|ran|sat|stood|slept|spoke|wrote|built|"
    r"bought|brought|caught|taught|thought|knew|heard|lost|sent|spent|grew|"
    r"flew|drew|drove|rode|fell|broke|chose|ate|drank|sang|swam|won|hid|"
    r"woke|hung|dug|bit|fed|bled|fled|slid|shone|swore|dealt|meant|burnt|"
    r"learnt|dreamt|spelt|smelt|leant|spilt|spoilt|knelt|crept|wept|swept|leapt|wove|shrank|rang|sprang|"
    r"stole|froze|forgave|forbade|trod|tore|wore|blew|withdrew|stung|swung|"
    r"clung|flung|wrung|struck|stuck|spun|shook|threw|forgot|paid|laid|lit|"
    r"led|shot"
)
_A2_IRREGULAR_PAST_SET = frozenset(_A2_IRREGULAR_PAST.split("|")) | frozenset(
    {"could", "would", "might", "should"}
)
_A2_THAT_SUBJECT_PAST_VERB = re.compile(
    r"\b[Tt]hat\s+"
    r"(?:"
    r"[A-Z][A-Za-z'.]*(?:\s+(?:and\s+)?[A-Za-z'.]+){0,3}"
    r"|(?:[Tt]he|[Aa]n?|[Mm]y|[Yy]our|[Hh]is|[Hh]er|[Ii]ts|[Oo]ur|[Tt]heir"
    r"|[Tt]his|[Tt]hese|[Tt]hose|[Ss]ome|[Mm]any|[Aa]ll|[Bb]oth|[Ee]very|[Ee]ach"
    r"|[Oo]ne|[Tt]wo|[Tt]hree)\s+[A-Za-z']+(?:\s+[A-Za-z']+){0,2}"
    r")"
    rf"\s+(?:[a-z]{{2,}}ed|{_A2_IRREGULAR_PAST})\b"
)
_A2_SUMMARY_DIRECT_QUOTES_RE = re.compile(
    r'"[^"]*"|“[^”]*”|‘(?:[^‘’]|(?<=[A-Za-z])[’\'](?=[A-Za-z]))*’'
)
_A2_SUMMARY_NON_PARTICIPLE_ED = (
    r"(?!indeed\b|wicked\b|naked\b|sacred\b|hundred\b|speed\b|need\b|seed\b|"
    r"feed\b|bleed\b|breed\b|crooked\b|ragged\b|jagged\b|rugged\b|wretched\b|beloved\b)"
)
_A2_SUMMARY_PP_ADVERB = r"(?:not|never|already|just|always|ever|still|recently)"
_A2_SUMMARY_PP_V3 = (
    r"(?:been|stayed|lived|arrived|gone|seen|done|made|taken|given|come|found|"
    r"told|heard|left|kept|got|gotten|known|felt|thought|brought|caught|written|"
    r"spoken|broken|stolen|forgotten|lost|met|worked|waited|helped|asked|"
    r"had|begun|become|run|sat|stood|slept|built|bought|taught|sent|spent|grown|"
    r"flown|drawn|driven|ridden|risen|fallen|chosen|eaten|drunk|sung|swum|won|"
    r"hidden|shown|shaken|thrown|worn|held|paid|laid|understood|"
    r"learnt|burnt|dreamt|spelt|smelt|leant|leapt|spilt|spoilt|"
    r"woken|read|put|cut|shut|hit|hurt|set|let|beat|burst|cast|cost|split|spread|"
    rf"{_A2_SUMMARY_NON_PARTICIPLE_ED}[a-z]{{3,}}ed)\b"
)
_A2_SUMMARY_PP_AFTER_RE = re.compile(
    rf"^\s+(?:{_A2_SUMMARY_PP_ADVERB}\s+){{0,2}}{_A2_SUMMARY_PP_V3}",
    re.IGNORECASE,
)
_A2_SUMMARY_PRESENT_AUX_RE = re.compile(
    r"\b(?:is|are|does|has|isn't|aren't|doesn't|don't|(?:he|she|it|there)'s)\b",
    re.IGNORECASE,
)
_A2_SUMMARY_PRESENT_3SG_VERBS = (
    "goes|finds|arrives|tells|tries|meets|asks|takes|gives|learns|discovers|"
    "runs|helps|wants|needs|knows|thinks|lives|works|sees|hears|says|gets|"
    "makes|comes|leaves|opens|starts|plays|wins|loses|falls|escapes|catches|"
    "shows|explains|warns|promises|decides|refuses|hides|follows|enters|"
    "watches|waits|brings|sends|writes|reads|speaks|talks|looks|turns|moves|"
    "stays|keeps|holds|calls|feels|seems|becomes|walks|wakes|mutters|"
    "continues|stands|travels|sails|begins|pulls|pushes|drops|picks|carries|"
    "reaches|notices|realizes|realises|believes|remembers|forgets|agrees|"
    "laughs|cries|shouts|whispers|burns|drives|rows|shakes|knocks|scares|"
    "locks|throws|breaks|steals|fights|flies|climbs|jumps|wears|kills|saves|dies"
)
_A2_SUMMARY_PRESENT_3SG_RE = re.compile(
    rf"\b({_A2_SUMMARY_PRESENT_3SG_VERBS})\b",
    re.IGNORECASE,
)
_A2_SUMMARY_AMBIGUOUS_PLURAL_NOUNS = frozenset({
    "works", "leaves", "looks", "falls", "lives", "rows", "locks", "breaks", "flies",
    "runs", "starts", "plays", "wins", "shows", "watches", "talks", "turns", "moves",
    "stays", "keeps", "holds", "calls", "walks", "stands", "travels", "sails",
    "pulls", "pushes", "drops", "picks", "reaches", "laughs", "cries", "shouts",
    "whispers", "burns", "drives", "shakes", "knocks", "throws", "fights",
    "climbs", "jumps", "needs", "finds", "hides", "saves", "reads",
    "promises", "notices", "escapes", "scares", "catches", "waits",
})
_A2_SUMMARY_MODIFIER_WORD = (
    r"(?!(?:and|but|or|so|because|when|while|that|which|who|where)\b)[a-z]+"
)
_A2_SUMMARY_PLURAL_OR_PREP_BEFORE_RE = re.compile(
    r"\b(?:these|those|some|many|several|two|three|few|all|both|other|no|any|"
    rf"of|in|on|at|with|from|into|by|for|to|about|under|over)\s+(?:{_A2_SUMMARY_MODIFIER_WORD}\s+){{0,2}}$",
    re.IGNORECASE,
)
_A2_SUMMARY_DIRECT_DET_BEFORE_RE = re.compile(
    r"\b(?:the|a|an|his|her|their|our|my|its|every|each|another)\s+$",
    re.IGNORECASE,
)
_A2_SUMMARY_MODIFIED_DET_BEFORE_RE = re.compile(
    r"(?P<before>.*?)\b(?:the|a|an|his|her|their|our|my|its|this|that|every|each|another)"
    rf"\s+(?:{_A2_SUMMARY_MODIFIER_WORD}\s+){{1,2}}$",
    re.IGNORECASE,
)
_A2_SUMMARY_CLAUSE_START_BEFORE_DET_RE = re.compile(
    r"(?:^|[,:;(\[\u2014\u2013-]|\b(?:and|but|or|so|yet|that|when|while|where|"
    r"because|although|though|if|unless|before|after|until|as|since|then))\s*$",
    re.IGNORECASE,
)
_A2_SUMMARY_CLAUSE_SPLIT_RE = re.compile(
    r"[,;:\u2014\u2013]|(?<![A-Za-z-])(?:"
    r"and|but|or|so|because|when|while|that|which|who|where|"
    r"until|before|after|if|as|since|though|although|unless|whether"
    r")(?![A-Za-z-])",
    re.IGNORECASE,
)
_A2_SUMMARY_PAST_VERB_RE = re.compile(
    rf"\b(?:could|would|might|should|{_A2_IRREGULAR_PAST}|"
    rf"{_A2_SUMMARY_NON_PARTICIPLE_ED}[a-z]{{2,}}ed)\b",
    re.IGNORECASE,
)
_PLURAL_NOUN_PRE_MODIFIERS = frozenset({
    # Articles / determiners / quantifiers
    "the", "a", "an", "some", "many", "few", "several", "all", "both",
    "his", "her", "their", "its", "my", "our", "your", "these", "those",
    "no", "more", "other",
    # Prepositions
    "of", "with", "from", "about", "by", "for", "into", "on", "in", "at",
    "through", "under", "over", "between", "without",
    # Listing conjunctions
    "and", "or",
    # Descriptive adjectives
    "strange", "loud", "soft", "quiet", "dark", "small", "big", "old", "new",
    "sudden", "angry", "sharp", "heavy", "light", "low", "high", "faint",
    "distant", "wild", "cold", "warm", "bright", "deep", "quick", "slow",
    "short", "long", "hard", "secret", "magic", "magical", "bad", "good",
    "sad", "happy", "kind", "cruel", "tiny", "huge", "thin", "thick", "wet",
    "dry", "empty", "full", "open", "closed", "broken", "silent", "weird",
    "odd", "unusual", "mysterious",
})
_PREVIOUS_WORD_RE = re.compile(r"\b([A-Za-z]+)\s+$")
_INFINITIVE_TO_BEFORE_RE = re.compile(r"\bto\s+$", re.IGNORECASE)
_POSSESSIVE_BEFORE_RE = re.compile(r"'s\s+$", re.IGNORECASE)
_A2_PARTICIPLE_PRECEDER_RE = re.compile(
    r"\b(?:in|on|at|of|with|without|from|into|onto|through|under|over|"
    r"between|by|for|about|near|behind|beside|around|across|against|"
    r"toward|towards|after|before|during|some|many|few|several|all|both|"
    r"two|three|no|any|every|each|another|more|other|very|so|too|quite|"
    r"really|half|well|newly|badly)\s+$",
    re.IGNORECASE,
)
_A2_IRREGULAR_NOUN_GUARD_BEFORE_RE = re.compile(
    r"\b(?:in|on|at|of|with|without|from|into|for|about|no|any|one|every|"
    r"each|another|little|well|half|brightly|dimly|poorly|newly)\s+$",
    re.IGNORECASE,
)
_A2_IRREGULAR_NOUN_AMBIGUOUS = frozenset({"bit", "shot", "lit", "left"})
_A2_TRANSITIVE_PRESENT_BEFORE_RE = re.compile(
    rf"\b(?:{_A2_SUMMARY_PRESENT_3SG_VERBS})\s+$",
    re.IGNORECASE,
)
_NON_NOUN_FOLLOWERS_AFTER_PAST_VERB = frozenset({
    # Determiners & quantifiers
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "his",
    "her", "its", "our", "their", "some", "many", "few", "several", "all",
    "both", "each", "every", "either", "neither", "no", "any", "another",
    "other", "more", "most", "much", "one", "two", "three", "four", "five",
    "six", "seven", "eight", "nine", "ten",
    # Pronouns
    "me", "him", "us", "them", "it", "you", "himself", "herself", "themselves",
    "myself", "ourselves", "itself", "yourself", "someone", "somebody",
    "something", "anyone", "anybody", "anything", "everyone", "everybody",
    "everything", "nobody", "nothing",
    # Prepositions & particles
    "in", "on", "at", "to", "into", "onto", "from", "with", "without", "by",
    "for", "of", "off", "out", "up", "down", "over", "under", "through",
    "around", "about", "across", "along", "behind", "beside", "between",
    "near", "against", "toward", "towards", "away", "back", "inside",
    "outside", "above", "below", "past", "before", "after", "during",
    "until", "till", "since", "as", "like",
    # Conjunctions
    "and", "but", "or", "so", "yet", "if", "whether", "when", "while",
    "where", "because", "although", "though", "unless",
    # Common adverbs / predicatives after finite past verbs
    "not", "never", "always", "often", "sometimes", "soon", "then", "now",
    "here", "there", "again", "still", "already", "just", "only", "even",
    "also", "too", "very", "quite", "rather", "almost", "nearly", "hard",
    "fast", "well", "early", "late", "long", "loud", "soft", "quiet",
    "together", "alone", "apart", "forward", "backward", "backwards",
    "upstairs", "downstairs", "home", "open", "shut", "free", "ready",
    "alive", "dead", "empty", "full", "dark", "cold", "warm", "hot",
    "silent", "safe", "clear", "close", "far", "high", "low", "wrong",
    "right", "true", "real", "strange", "odd", "weird", "bad", "good",
    "sad", "happy", "angry", "afraid", "scared", "tired", "hungry", "sick",
})
_PREDICATIVE_ONLY_ED_ADJECTIVES = frozenset({
    "tired", "bored", "ashamed", "crowded", "exhausted", "stunned",
    "horrified", "terrified", "relieved", "pleased", "amazed", "excited",
    "confused", "embarrassed", "disappointed", "interested", "satisfied",
    "married", "dressed", "armed", "masked", "hooded", "cloaked", "bearded",
    "scared", "worried", "surprised", "frightened", "shocked", "puzzled",
    "annoyed", "thrilled", "amused", "depressed", "trapped", "alarmed",
    "astonished", "bewildered", "delighted", "disturbed", "dazed", "startled",
    "troubled", "wounded", "injured", "relaxed", "stressed", "frustrated",
    "disgusted", "locked", "closed",
})
_PREDICATIVE_IRREGULAR_ADJECTIVES = frozenset({"lost", "stuck"})
_A2_LINKING_AMBIGUOUS_VERBS = frozenset({"looks", "seems", "feels", "stays"})
_PREDICATIVE_FOLLOWING_PREPS = frozenset({"of", "with", "by", "about", "at", "in", "to", "for"})
_A2_SUMMARY_PRESENT_BASE_VERBS = (
    "have|do|go|find|arrive|tell|try|meet|ask|take|give|learn|discover|"
    "run|help|want|need|know|think|live|work|see|hear|say|get|make|come|"
    "leave|open|start|play|win|lose|fall|escape|catch|show|explain|warn|"
    "promise|decide|refuse|hide|follow|enter|watch|wait|bring|send|write|"
    "speak|talk|look|turn|move|stay|keep|hold|call|feel|seem|become|walk|"
    "wake|mutter|continue|stand|travel|sail|begin|pull|push|drop|pick|"
    "carry|reach|notice|realize|realise|believe|remember|forget|agree|"
    "laugh|cry|shout|whisper|burn|drive|row|shake|knock|scare|lock|throw|"
    "break|steal|fight|fly|climb|jump|wear|kill|save|die"
)
_A2_SUMMARY_PRESENT_BASE_RE = re.compile(
    rf"\b(?:they|we|I|you)\s+({_A2_SUMMARY_PRESENT_BASE_VERBS})\b",
    re.IGNORECASE,
)
_A2_SUMMARY_BASE_AUX_BEFORE_RE = re.compile(
    r"\b(?:did|didn't|will|won't|would|wouldn't|can|can't|could|couldn't|"
    r"may|might|must|should|shouldn't|shall|shan't|had|hadn't|"
    r"made|let|helped|saw|heard|watched)(?:\s+not)?\s*$",
    re.IGNORECASE,
)
_A2_SUMMARY_STORY_WORD_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
_A2_SUMMARY_MAX_EXTRA_B1_WORDS = 2


class ReaderTextError(ResultValidationError):
    def __init__(
        self,
        reason_code: str,
        *,
        kind: str | None = None,
        block_id: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.reason_code = reason_code
        self.kind = kind
        self.block_id = block_id
        self.detail = detail
        details = tuple(item for item in (kind, block_id, detail) if item)
        suffix = f" ({', '.join(details)})" if details else ''
        has_block = bool(block_id)
        safe_message = (
            ' '.join(f'{reason_code}: {detail}'.split())[:240]
            if detail
            else ' '.join(f'{reason_code}: Учебный текст требует повторной генерации'.split())[:240]
        )
        super().__init__(
            'Учебный текст требует повторной генерации: ' + reason_code + suffix,
            violation=Violation(
                reason_code,
                'reader_text',
                scope='local' if has_block else 'unit',
                block_ids=(block_id,) if has_block else (),
                artifact_kinds=(kind,) if kind else (),
                safe_message=safe_message,
            ),
        )


def _protected_spans(body, protected_quotes):
    spans = []
    for quote in protected_quotes:
        if not quote:
            continue
        start = 0
        while (start := body.find(quote, start)) >= 0:
            end = start + len(quote)
            # A plain source token does not protect a separately added bracket label.
            bracket_label = (re.fullmatch(r'b\d+', quote, re.I) is not None
                             and start > 0 and body[start - 1] == '['
                             and end < len(body) and body[end] == ']')
            if not bracket_label:
                spans.append((start, end))
            start = end
    return spans


def _outside_quotes(body, protected_quotes):
    chars = list(body)
    for start, end in _protected_spans(body, protected_quotes):
        chars[start:end] = ' ' * (end - start)
    return ''.join(chars)


def _split_sentences(paragraph: str) -> list[str]:
    """Split text into sentences without treating titles, abbreviations, initials, or mid-sentence ellipses as boundaries."""
    protected = _TITLE_PERIOD.sub(lambda match: match.group(0).replace('.', '\0'), paragraph)
    protected = _ABBREV_PERIOD.sub(lambda match: match.group(0).replace('.', '\0'), protected)
    protected = _INITIAL_PERIOD.sub(lambda match: match.group(0).replace('.', '\0'), protected)
    protected = _ELLIPSIS_LOWER_RE.sub(
        lambda match: '\0\0\0' if match.group(1).islower() else match.group(0),
        protected,
    )
    return [part.replace('\0', '.') for part in re.split(r'[.!?]+', protected) if part.strip()]


def _has_ungrammatical_present_for(sentence: str) -> bool:
    """Detect explicit Present Simple + `for <duration>` errors within one sentence."""
    normalized = sentence.translate(_APOSTROPHES)
    duration_matches = tuple(_A2_DURATION_FOR.finditer(normalized))
    if not duration_matches:
        return False
    for verb_match in _A2_PRESENT_SIMPLE_DURATION_VERB.finditer(normalized):
        verb = verb_match.group(1).casefold()
        prefix = normalized[:verb_match.start()]
        if _A2_DETERMINER_BEFORE.search(prefix) or (
            verb in _A2_NOMINAL_VERB_FORMS and _A2_PREPOSITION_BEFORE.search(prefix)
        ):
            continue
        is_base_verb = not verb.endswith('s')
        if is_base_verb and (
            _A2_BASE_VERB_AUX_BEFORE.search(prefix)
            or _A2_QUESTION_AUX_BEFORE.search(prefix)
            or _A2_COORDINATED_MODAL_BEFORE.search(prefix)
        ):
            continue
        for duration_match in duration_matches:
            if duration_match.start() < verb_match.end():
                continue
            between = normalized[verb_match.end():duration_match.start()]
            if not (
                _A2_CLAUSE_BREAK_BETWEEN_VERB_AND_FOR.search(between)
                or _A2_THAT_SUBJECT_PAST_VERB.search(between)
            ):
                return True
    return False


def _has_finite_past_predicate(
    fragment: str,
    *,
    from_end: bool = False,
    linking_verb: bool = False,
) -> bool:
    """Whether `fragment` contains a finite past-tense predicate in the same clause.

    Filters out attributive `-ed` participles after prepositions, determiners, or
    transitive verbs before nouns (e.g. `on closed doors`, `scared children`, `locked room`)
    and pure predicative `-ed` adjectives without an object (e.g. `looks tired`, `looks scared`).
    """
    if from_end:
        same_clause = _A2_SUMMARY_CLAUSE_SPLIT_RE.split(fragment)[-1]
    else:
        same_clause = _A2_SUMMARY_CLAUSE_SPLIT_RE.split(fragment, maxsplit=1)[0]
    for past_match in _A2_SUMMARY_PAST_VERB_RE.finditer(same_clause):
        if past_match.start() > 0 and same_clause[past_match.start() - 1] == "-":
            continue
        before = same_clause[:past_match.start()]
        if (
            _A2_DETERMINER_BEFORE.search(before) is not None
            or _INFINITIVE_TO_BEFORE_RE.search(before) is not None
            or _POSSESSIVE_BEFORE_RE.search(before) is not None
        ):
            continue
        lower_word = past_match.group(0).casefold()
        after_word = same_clause[past_match.end():]
        next_match = re.match(r"\s+([A-Za-z]+)", after_word)
        is_predicative_tail = (
            next_match is None
            or next_match.group(1).casefold() in _PREDICATIVE_FOLLOWING_PREPS
        )
        if lower_word in _A2_IRREGULAR_PAST_SET:
            if (
                lower_word in _A2_IRREGULAR_NOUN_AMBIGUOUS
                and _A2_IRREGULAR_NOUN_GUARD_BEFORE_RE.search(before) is not None
            ):
                continue
            if (
                linking_verb
                and not before.strip()
                and lower_word in _PREDICATIVE_IRREGULAR_ADJECTIVES
                and is_predicative_tail
            ):
                continue
            return True
        # Regular `-ed` token: reject attributive / predicative participle uses.
        if (
            _A2_PARTICIPLE_PRECEDER_RE.search(before) is not None
            or _A2_TRANSITIVE_PRESENT_BEFORE_RE.search(before) is not None
        ):
            continue
        prev_word_match = _PREVIOUS_WORD_RE.search(before)
        preceded_by_modifier = (
            not before.strip()
            or (
                prev_word_match is not None
                and prev_word_match.group(1).casefold() in _PLURAL_NOUN_PRE_MODIFIERS
            )
        )
        if preceded_by_modifier and next_match is not None:
            next_tok = next_match.group(1)
            if (
                next_tok[0].islower()
                and next_tok not in _NON_NOUN_FOLLOWERS_AFTER_PAST_VERB
                and not (next_tok.endswith("ly") and len(next_tok) > 3)
            ):
                continue
        if (
            lower_word in _PREDICATIVE_ONLY_ED_ADJECTIVES
            or (linking_verb and not before.strip())
        ) and is_predicative_tail:
            continue
        return True
    return False


def _is_plural_noun_use(word: str, prefix: str, after: str) -> bool:
    if word not in _A2_SUMMARY_AMBIGUOUS_PLURAL_NOUNS:
        return False
    if _has_finite_past_predicate(prefix, from_end=True):
        return True
    if _A2_SUMMARY_PLURAL_OR_PREP_BEFORE_RE.search(prefix) is not None:
        return True
    if _A2_SUMMARY_DIRECT_DET_BEFORE_RE.search(prefix) is not None:
        return True
    is_linking = word in _A2_LINKING_AMBIGUOUS_VERBS
    prev_word_match = _PREVIOUS_WORD_RE.search(prefix)
    if prev_word_match is not None:
        prev_raw = prev_word_match.group(1)
        prev_lower = prev_raw.casefold()
        before_prev = prefix[:prev_word_match.start()]
        is_proper_noun = prev_raw[0].isupper() and bool(before_prev.strip())
        if (
            not is_proper_noun
            and prev_lower in _PLURAL_NOUN_PRE_MODIFIERS
            and _has_finite_past_predicate(after, linking_verb=is_linking)
        ):
            return True
    mod_match = _A2_SUMMARY_MODIFIED_DET_BEFORE_RE.search(prefix)
    if mod_match is None:
        return False
    before_det = mod_match.group("before")
    if _A2_SUMMARY_CLAUSE_START_BEFORE_DET_RE.search(before_det) is None:
        return True
    return _has_finite_past_predicate(after, linking_verb=is_linking)


def _strip_direct_quotes_for_tense(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        quoted = match.group(0)
        inner = quoted[1:-1].rstrip()
        after = text[match.end():].lstrip()
        if inner and inner[-1] in ".!?" and (not after or after[0].isupper()):
            return ". "
        return " "

    return _A2_SUMMARY_DIRECT_QUOTES_RE.sub(_replace, text)


def _has_disallowed_present_tense_in_a2_summary(
    sentences: Sequence[str],
) -> tuple[int, str] | None:
    """Detect narrative Present Simple in English A2 chapter summaries.

    Strips direct quotes, permits Present Perfect (`has`/`have`/`'s` + V3),
    and avoids false positives on plural nouns preceded by determiners/prepositions
    and 0-2 modifiers.
    """
    for index, sentence in enumerate(sentences, start=1):
        without_quotes = _A2_SUMMARY_DIRECT_QUOTES_RE.sub(" ", sentence)
        normalized = without_quotes.translate(_APOSTROPHES)

        for aux_match in _A2_SUMMARY_PRESENT_AUX_RE.finditer(normalized):
            aux = aux_match.group(0).casefold()
            if (aux == "has" or aux.endswith("'s")) and _A2_SUMMARY_PP_AFTER_RE.match(
                normalized[aux_match.end():]
            ):
                continue
            return index, aux_match.group(0)

        for verb_match in _A2_SUMMARY_PRESENT_3SG_RE.finditer(normalized):
            verb = verb_match.group(1).casefold()
            prefix = normalized[:verb_match.start()]
            after = normalized[verb_match.end():]
            if _is_plural_noun_use(verb, prefix, after):
                continue
            return index, verb_match.group(1)

        for base_match in _A2_SUMMARY_PRESENT_BASE_RE.finditer(normalized):
            verb = base_match.group(1).casefold()
            prefix = normalized[:base_match.start()]
            if _A2_SUMMARY_BASE_AUX_BEFORE_RE.search(prefix) is not None:
                continue
            if verb == "have" and _A2_SUMMARY_PP_AFTER_RE.match(normalized[base_match.end():]):
                continue
            return index, base_match.group(0)

    return None


def _allowed_story_words(
    source_texts: Sequence[str],
    narrative_summary: str | None,
    known_names: Sequence[str],
) -> frozenset[str]:
    words: set[str] = set()
    sources: list[str] = list(source_texts)
    if narrative_summary and narrative_summary.strip():
        sources.append(narrative_summary)
    sources.extend(known_names)
    for text in sources:
        for match in _A2_SUMMARY_STORY_WORD_RE.finditer(text):
            norm = match.group(0).translate(_APOSTROPHES).casefold().strip("'-")
            if not norm:
                continue
            words.add(norm)
            if norm.endswith("'s") and len(norm) > 2:
                words.add(norm[:-2])
            if "-" in norm:
                for part in norm.split("-"):
                    clean = part.strip("'")
                    if clean:
                        words.add(clean)
                        if clean.endswith("'s") and len(clean) > 2:
                            words.add(clean[:-2])
    return frozenset(words)


def _story_word_stems(word: str) -> set[str]:
    stems: set[str] = {word}
    if word.endswith("ies") and len(word) > 4:
        stems.add(f"{word[:-3]}y")
    if word.endswith("ied") and len(word) > 4:
        stems.add(f"{word[:-3]}y")
    if word.endswith("es") and len(word) > 3:
        stems.add(word[:-2])
    if word.endswith("s") and len(word) > 2:
        stems.add(word[:-1])
    if word.endswith("ed") and len(word) >= 4:
        stems.add(word[:-1])
        if len(word) >= 5:
            base = word[:-2]
            stems.add(base)
            if len(base) >= 4 and base[-1] == base[-2]:
                stems.add(base[:-1])
    if word.endswith("ing") and len(word) >= 5:
        base = word[:-3]
        if len(base) >= 3:
            stems.add(base)
            stems.add(f"{base}e")
            if len(base) >= 4 and base[-1] == base[-2]:
                stems.add(base[:-1])
        elif len(base) == 2:
            stems.add(f"{base}e")
    return stems


def _in_allowed_story_words(word: str, allowed: frozenset[str]) -> bool:
    if word in allowed:
        return True
    for stem in _story_word_stems(word):
        if stem in allowed:
            return True
        if (
            f"{stem}s" in allowed
            or f"{stem}es" in allowed
            or f"{stem}ed" in allowed
            or f"{stem}ing" in allowed
        ):
            return True
        if stem.endswith("e") and len(stem) >= 3:
            if f"{stem}d" in allowed or f"{stem[:-1]}ing" in allowed:
                return True
        if stem.endswith("y") and len(stem) > 2:
            if f"{stem[:-1]}ies" in allowed or f"{stem[:-1]}ied" in allowed:
                return True
        if len(stem) >= 3 and stem[-1] not in "aeiouywx":
            doubled = f"{stem}{stem[-1]}"
            if f"{doubled}ed" in allowed or f"{doubled}ing" in allowed:
                return True
    return False


_A2_SUMMARY_US_PAST_TO_UK: dict[str, str] = {
    "learned": "learnt",
    "dreamed": "dreamt",
    "burned": "burnt",
    "spelled": "spelt",
}
_A2_SUMMARY_US_PAST_RE = re.compile(
    r"\b(learned|dreamed|burned|spelled)\b",
    re.IGNORECASE,
)
_A2_LEARNED_PRENOMINAL_BEFORE_RE = re.compile(
    r"\b(?:a|an|the|this|that|these|those|my|your|his|her|its|our|their|"
    r"some|many|very|most|more|quite|truly|deeply|highly)\s+$",
    re.IGNORECASE,
)
_A2_LEARNED_PRENOMINAL_AFTER_RE = re.compile(
    r"^(?:,\s+|\s+)(?!(?:to|that|about|from|of|by|in|on|at|with|for|how|what|why|when|"
    r"where|who|if|whether|it|him|her|them|more|much|nothing|everything|"
    r"something|anything|all|a|an|the|his|her|their|my|our|your|this|that)\b)[a-z]+",
    re.IGNORECASE,
)


def _find_us_past_form_in_uk_summary(
    text_outside_quotes: str,
    source_texts: tuple[str, ...],
) -> tuple[str, str] | None:
    """Find a US past form (`learned`/`dreamed`/`burned`/`spelled`) outside quotes and source_texts."""
    source_us_words = {
        match.group(1).lower()
        for source in source_texts
        for match in _A2_SUMMARY_US_PAST_RE.finditer(source)
    }
    for match in _A2_SUMMARY_US_PAST_RE.finditer(text_outside_quotes):
        raw = match.group(1)
        lowered = raw.lower()
        if lowered in source_us_words:
            continue
        if lowered == "learned":
            before = text_outside_quotes[: match.start()]
            after = text_outside_quotes[match.end() :]
            if (
                _A2_LEARNED_PRENOMINAL_BEFORE_RE.search(before) is not None
                and _A2_LEARNED_PRENOMINAL_AFTER_RE.match(after) is not None
            ):
                continue
        return raw, _A2_SUMMARY_US_PAST_TO_UK[lowered]
    return None


def validate_a2_summary(
    body: str,
    *,
    source_texts: tuple[str, ...],
    source_language: str,
    language_detector: LanguageDetector,
    narrative_summary: str | None = None,
    known_names: Sequence[str] = (),
    source_dialect: str | None = None,
) -> None:
    """Validate an A2 chapter summary.

    Requires a single source-language paragraph (no line breaks and no Russian
    translation mixed in).
    """
    stripped = body.strip()
    paragraphs = [part.strip() for part in re.split(r'\r?\n[ \t]*\r?\n+', stripped)]
    non_empty = [part for part in paragraphs if part]
    if len(non_empty) != 1 or '\n' in non_empty[0] or '\r' in non_empty[0]:
        line_count = len([line for line in stripped.splitlines() if line.strip()])
        raise ReaderTextError(
            'a2_summary_requires_single_source_paragraph',
            detail=(
                f'получено абзацев — {max(len(non_empty), line_count)}, '
                'требуется ровно один абзац на языке оригинала без перевода на русский'
            ),
        )
    paragraph = non_empty[0]
    source_script = dominant_script(' '.join(source_texts))
    summary_script = dominant_script(paragraph)
    if source_script is not None and summary_script != source_script:
        raise ReaderTextError(
            'a2_summary_requires_single_source_paragraph',
            detail=(
                'алфавит не совпадает с языком оригинала; '
                'требуется ровно один абзац на языке оригинала без перевода на русский'
            ),
        )
    if source_script != 'CYRILLIC' and any(
        unicodedata.name(char, '').startswith('CYRILLIC ')
        for char in paragraph
        if char.isalpha()
    ):
        raise ReaderTextError(
            'a2_summary_requires_single_source_paragraph',
            detail=(
                'обнаружена кириллица в одноязычном пересказе; '
                'требуется ровно один абзац на языке оригинала без перевода на русский'
            ),
        )
    source_language_probability = language_detector.probability_for_language(
        paragraph, source_language
    )
    if (
        source_language_probability is not None
        and source_language_probability < _A2_SUMMARY_LANGUAGE_MIN_PROBABILITY
    ):
        raise ReaderTextError(
            'a2_summary_requires_single_source_paragraph',
            detail=(
                f'текст не распознан как язык оригинала ({source_language}); '
                'требуется ровно один абзац на языке оригинала без перевода на русский'
            ),
        )
    if _A2_SUMMARY_HEADING_PREFIX_RE.match(paragraph):
        raise ReaderTextError(
            'a2_summary_disallowed_heading_prefix',
            detail=(
                'уберите служебный заголовок вроде «Previously in Chapter:» — '
                'начинайте сразу с первого предложения пересказа'
            ),
        )
    if ';' in paragraph:
        raise ReaderTextError(
            'a2_summary_disallowed_semicolon',
            detail=(
                'точка с запятой «;» запрещена в пересказе A2: '
                'разделите мысль на два отдельных коротких предложения'
            ),
        )
    sentences = _split_sentences(paragraph)
    sentence_count = len(sentences)
    if sentence_count > A2_SUMMARY_MAX_SENTENCES:
        raise ReaderTextError(
            'a2_summary_too_many_sentences',
            detail=(
                f'абзац 1: {sentence_count} предложений, '
                f'не больше {A2_SUMMARY_MAX_SENTENCES}'
            ),
        )
    for index, sentence in enumerate(sentences, start=1):
        word_count = len(re.findall(r'\w+', sentence))
        if word_count > A2_SUMMARY_HARD_MAX_SENTENCE_WORDS:
            raise ReaderTextError(
                'a2_summary_sentence_too_long',
                detail=(
                    f'предложение {index}: {word_count} слов, '
                    f'не больше {A2_SUMMARY_HARD_MAX_SENTENCE_WORDS}'
                ),
            )
    for index, sentence in enumerate(sentences, start=1):
        if _has_ungrammatical_present_for(sentence):
            raise ReaderTextError(
                'a2_summary_ungrammatical_present_for',
                detail=(
                    f'предложение {index}: Present Simple с for + длительность; '
                    'используйте Present Perfect или Past Simple'
                ),
            )
    if narrative_summary and narrative_summary.strip():
        narrative_script = dominant_script(narrative_summary)
        if (
            narrative_script is None
            or summary_script is None
            or narrative_script == summary_script
        ):
            narrative_stems = _significant_summary_stems(narrative_summary)
            summary_stems = _significant_summary_stems(paragraph)
            if (
                len(narrative_stems) >= _A2_SUMMARY_MIN_ANCHOR_STEMS
                and len(summary_stems) >= _A2_SUMMARY_MIN_ANCHOR_STEMS
                and not (narrative_stems & summary_stems)
            ):
                raise ReaderTextError(
                    'a2_summary_off_topic',
                    detail=(
                        'пересказ A2 не имеет общих значимых основ с narrative_summary; '
                        'требуется пересказ строго по фактам главы'
                    ),
                )
    if source_language.strip().lower() == 'en':
        outside_quotes = _strip_direct_quotes_for_tense(paragraph)
        tense_sentences = _split_sentences(outside_quotes)
        present_issue = _has_disallowed_present_tense_in_a2_summary(tense_sentences)
        if present_issue is not None:
            idx, verb = present_issue
            raise ReaderTextError(
                'a2_summary_present_tense_not_allowed',
                detail=(
                    f'предложение {idx}: обнаружено настоящее время ({verb!r}); '
                    'перепишите пересказ в прошедшем времени (Past Simple)'
                ),
            )
        if (source_dialect or '').strip().lower() == 'uk':
            us_issue = _find_us_past_form_in_uk_summary(outside_quotes, source_texts)
            if us_issue is not None:
                us_form, uk_form = us_issue
                raise ReaderTextError(
                    'a2_summary_us_spelling_in_uk_book',
                    detail=(
                        f'обнаружена американская форма ({us_form!r}) в британской книге (uk); '
                        f'используйте британскую форму {uk_form!r}'
                    ),
                )
        allowed_story = _allowed_story_words(source_texts, narrative_summary, known_names)
        extra_b1 = [
            word
            for word in non_core_a2_words(paragraph, known_names=known_names)
            if not _in_allowed_story_words(word, allowed_story)
        ]
        if len(extra_b1) > _A2_SUMMARY_MAX_EXTRA_B1_WORDS:
            sample = ', '.join(extra_b1[:5])
            raise ReaderTextError(
                'a2_summary_non_a2_vocabulary',
                detail=(
                    f'слишком много несюжетных слов выше уровня A2 ({len(extra_b1)}: {sample}); '
                    'замените их на простую лексику A1–A2'
                ),
            )


class ReaderTextPolicy:
    semantic_correctness = 'not_evaluated'

    def prepare(self, kind, body, protected_quotes=(), *, block_id=None):
        if body is None:
            return None
        original = body
        if kind == 'translation':
            body = _normalize_dialogue_dashes(body, protected_quotes)
        if kind in _EXPLANATIONS:
            spans = _protected_spans(body, protected_quotes)
            matches = [match for match in _EXPLANATION_LABEL.finditer(body)
                       if not any(start < match.end() and end > match.start() for start, end in spans)]
            for match in reversed(matches):
                body = body[:match.start()] + body[match.end():]
            body = body.strip()
        self.validate_final(kind, body, protected_quotes, block_id=block_id)
        for quote in protected_quotes:
            if quote and original.count(quote) != body.count(quote):
                # Removed service labels may happen to contain a short quoted source token.
                if re.fullmatch(r'b\d+', quote, re.I) is None:
                    raise ReaderTextError('protected_quote_changed', kind=kind, block_id=block_id)
        return body

    def validate_final(self, kind, body, protected_quotes=(), *, block_id=None):
        if not body or not body.strip():
            raise ReaderTextError('required_help_erased', kind=kind, block_id=block_id)
        outside = _outside_quotes(body, protected_quotes)
        if _SERVICE_TOKEN.search(outside):
            raise ReaderTextError('ambiguous_service_marker', kind=kind, block_id=block_id)
        if kind in _EXPLANATIONS and not re.search(r'\w', outside, re.UNICODE):
            raise ReaderTextError('required_help_erased', kind=kind, block_id=block_id)
        return body

    def warnings(self, kind, body, *, reader_level):
        if reader_level.strip().lower() != 'a2':
            return ()
        max_words = (
            A2_SUMMARY_WARNING_MAX_WORDS
            if kind == 'summary'
            else _DEFAULT_A2_WARNING_MAX_WORDS
        )
        if any(len(re.findall(r'\w+', sentence)) > max_words for sentence in _split_sentences(body)):
            return ('complexity_requires_review',)
        return ()

    def prepare_results(self, results, protected_quotes=()):
        checked = []
        for result in results:
            segment_translations = result.segment_translations
            if segment_translations:
                segment_translations = tuple(
                    self.prepare('translation', slot, protected_quotes, block_id=result.block_id)
                    if slot and slot.strip() else slot
                    for slot in segment_translations
                )
                translated = _rebuilt_translation(segment_translations)
            else:
                translated = self.prepare('translation', result.translated_text, protected_quotes, block_id=result.block_id) if result.translated_text is not None else None
            hints = tuple(replace(hint,
                translation=self.prepare('glossary_hint.translation', hint.translation, (hint.original,), block_id=result.block_id),
                note=self.prepare('glossary_hint.note', hint.note, (hint.original, hint.translation), block_id=result.block_id) if hint.note else hint.note)
                for hint in result.glossary_hints)
            notes = tuple(replace(note, note=self.prepare('language_note.note', note.note,
                          (note.original_excerpt, note.translated_excerpt or ''), block_id=result.block_id)) for note in result.language_notes)
            checked.append(replace(
                result,
                translated_text=translated,
                segment_translations=segment_translations,
                glossary_hints=hints,
                language_notes=notes,
            ))
        return tuple(checked)


def _normalize_dialogue_dashes(body, protected_quotes):
    """Replace a leading en dash in a reply with an em dash.

    A match overlapping a protected quote stays as written. Newlines before a
    dialogue dash stay intact so replies are not joined into mid-line text.
    """
    return _replace_outside_quotes(body, _LEADING_EN_DASH, '— ', protected_quotes)


def _replace_outside_quotes(body, pattern, replacement, protected_quotes):
    spans = _protected_spans(body, protected_quotes)

    def replace(match):
        if any(start < match.end() and end > match.start() for start, end in spans):
            return match.group(0)
        return match.expand(replacement)

    return pattern.sub(replace, body)


def _rebuilt_translation(slots):
    """Join via the domain method. A half-built result would reject the new slots."""
    carrier = object.__new__(BlockProcessingResult)
    object.__setattr__(carrier, 'segment_translations', slots)
    return BlockProcessingResult.rebuild_translation(carrier)


def prepare_analysis_payload(payload):
    """Prepare every generated analysis body before deriving plan evidence hashes."""
    policy = ReaderTextPolicy()
    protected = tuple(entry.expression for entry in payload.before_you_read)
    summary = policy.prepare('summary', payload.chapter_summary, protected)
    entries = tuple(replace(entry, explanation=policy.prepare('before_you_read.explanation',
        entry.explanation, (entry.expression,))) for entry in payload.before_you_read)
    candidates = []
    for candidate in payload.glossary_candidates:
        cleaned_note = sanitize_glossary_note(candidate.note) if candidate.note else ''
        prepared_note = (
            policy.prepare('glossary_hint.note', cleaned_note, (candidate.source_text,))
            if cleaned_note
            else ''
        )
        candidates.append(
            replace(
                candidate,
                suggested_translation=policy.prepare(
                    'glossary_hint.translation',
                    candidate.suggested_translation,
                    (candidate.source_text,),
                ),
                note=prepared_note,
            )
        )
    candidates = tuple(candidates)
    plan = payload.content_plan
    if plan is not None:
        evidence = []
        for item in plan.before_you_read_evidence:
            if item.artifact_index >= len(entries):
                raise ReaderTextError('required_help_reference_missing')
            excerpt = policy.prepare('before_you_read.explanation', item.body_excerpt,
                                     (entries[item.artifact_index].expression,))
            evidence.append(replace(item, body_excerpt=excerpt))
        plan = replace(plan, before_you_read_evidence=tuple(evidence))
    return replace(payload, chapter_summary=summary, before_you_read=entries,
                   glossary_candidates=candidates, content_plan=plan)


def record_reader_warnings(unit_of_work, response, channels, *, reader_level):
    """Warnings retain uncertainty without copying learner text into metadata."""
    policy = ReaderTextPolicy()
    warnings = [dict(kind=kind, reason=reason) for kind, body in channels
                for reason in policy.warnings(kind, body, reader_level=reader_level)]
    if not warnings or response.call_id is None:
        return
    from linguary.application.diagnostics import diagnostics_for, is_transient_lock_error
    try:
        with unit_of_work.transaction() as transaction:
            record = transaction.llm_calls.diagnostic_record(call_id=response.call_id)
            if record is None:
                raise ReaderTextError('diagnostic_metadata_missing')
            metadata = dict(record['metadata'])
            metadata['reader_warnings'] = warnings
            transaction.llm_calls.update_diagnostics(response.call_id, metadata=metadata)
    except Exception as error:
        if is_transient_lock_error(error):
            return
        diagnostics_for(unit_of_work).fail()



def source_quote_fragments(texts):
    """Protect exact quoted source strings without interpreting their meaning."""
    result = []
    for text in texts:
        for match in re.finditer(r'«([^»]+)»|“([^”]+)”|"([^"]+)"', text):
            result.extend((match.group(0), next(part for part in match.groups() if part is not None)))
    return tuple(result)
