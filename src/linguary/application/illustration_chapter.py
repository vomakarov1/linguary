"""Applicable appearance scoping, monochrome prompt rendering, and atomic chapter acceptance (`P3.T2`)."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Iterable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, replace
from typing import Any
from uuid import uuid4

from linguary.application.analysis_pass_cache import encode_illustration_pass
from linguary.application.context_builder import (
    _analysis_visible_origins,
    source_text_for_model,
    textual_blocks,
)
from linguary.application.illustration_context import (
    IllustrationContext,
    _collect_book_glossary_terms_ru,
    compact_safe_detail,
    fit_glossary_terms_to_wire_budget,
    is_context_limit_error,
    is_incompatible_route_error,
    is_transient_error,
    is_truncated_error,
    normalize_name_token,
    pack_items_by_wire_budget,
)
from linguary.application.illustration_dto import (
    IllustrationFactScopeResponse,
    IllustrationPromptResponse,
    IllustrationPromptV2Response,
)
from linguary.application.illustration_reference import (
    _card_forbidden_names,
    _contains_entity_name,
    _is_anonymous_person_descriptor,
    choose_canonical_name,
    display_name_at_position as _display_name_at_position,
    resolve_appearance_with_design_fallback,
)
from linguary.application.illustration_selection import (
    IllustrationSelection,
    SelectedMomentCard,
    SelectedMoments,
    effective_chapter_illustration_cap,
    effective_min_block_gap,
    moments_conflict_diversity,
)
from linguary.application.illustration_source import (
    IllustrationSource,
    IllustrationSourceSnapshot,
    SectionManifestEntry,
    compute_chapter_fingerprint,
)
from linguary.application.illustration_validation import (
    ChapterIllustrationPlan,
    IllustrationAppearance,
    IllustrationAppearancePart,
    IllustrationVisualPartSource,
    ValidatedMoment,
    compose_monochrome_prompt,
    dedupe_texts,
    filter_non_assumption_placeholders,
    find_daylight_contradiction_in_night_scene,
    find_monochrome_color_word,
    find_speech_bubble_term,
    has_cyrillic,
    monochrome_fact_description,
    resolve_insert_after_block_id,
    style_directive_for,
    validate_moment,
)
from linguary.application.illustrations import (
    advance_section_after_scope_failure,
    dispatch_scope_task,
    finalize_generation_state_in_tx,
    revoke_active_in_transaction,
    skip_scopes_and_supersede_tasks,
    stop_unsupported_generation_in_tx,
    supersede_tasks_for_scopes,
)
from linguary.application.llm_rejections import finalize_response, record_rejection
from linguary.application.ports.illustrations import IllustrationRuntimePort
from linguary.application.ports.llm import (
    LLMRequest,
    LLMResponse,
    LLMResponseFormatError,
    LLMResponseKind,
)
from linguary.application.ports.persistence import UnitOfWork
from linguary.application.prompts.illustrations import (
    _STAGE_INSTRUCTIONS,
    _V2_STAGE_INSTRUCTIONS,
)
from linguary.application.retry_policy import ResultValidationError, RetryPolicy
from linguary.domain import (
    AnalysisPassKind,
    AnalysisPassResult,
    BlockType,
    ErrorType,
    ProcessingTask,
    TaskError,
    TaskType,
    detect_english_variant,
    glossary_key,
)
from linguary.domain.book_conditions import thaw
from linguary.domain.content_plan import SourceAnchor, canonical_sha
from linguary.domain.illustration_appearance import (
    APPEARANCE_RULES_VERSION,
    BASIC_CLOTHING_SLOTS,
    CharacterCard,
    FactOperation,
    FormEvidence,
    VisualPart,
    is_underfootwear_only,
    resolve_character_appearance,
)
from linguary.domain.illustrations import (
    ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
    ILLUSTRATION_POLICY_VERSION,
    ILLUSTRATION_STYLE_MONOCHROME_INK,
    IllustrationAttemptState,
    IllustrationError,
    IllustrationGeneration,
    IllustrationGenerationState,
    IllustrationLimitError,
    IllustrationOwnershipError,
    IllustrationPolicy,
    IllustrationReasonCode,
    IllustrationRegistryKind,
    IllustrationScope,
    IllustrationScopeSpec,
    IllustrationScopeStage,
    IllustrationScopeState,
    IllustrationSettingsRevision,
    IllustrationValidationError,
    RegistryItem,
    format_position_key,
)
from linguary.domain.llm_log import LLMCallStage

_CLOTHING_STATE_CHANGE_SLOTS = frozenset({"upper", "lower", "footwear", "headwear"})
_TRANSIENT_STATE_CHANGE_SLOTS = frozenset({"accessory", "face", "surface"})
_CLOTHING_EXTRACT_RULES_VERSION = 2
_CLOTHING_NOUNS_PATTERN = (
    r"(?:robes?|cloaks?|coats?|jackets?|shirts?|trousers|pants|dress(?:es)?|gowns?|uniforms?|suits?|"
    r"pyjamas|pajamas|boots?|shoes?|tunics?|sweaters?|jumpers?|capes?|vests?|"
    r"scar(?:f|fs|ves)|hats?|caps?|gloves?|mittens?|socks?|stockings?|sandals?|belts?|clothes|clothing)"
)
_APPEARANCE_IN_COMPOSITION_RE = re.compile(
    r"\b(?:wears?|wearing|dressed in|clad in|clothed in|attired in|garbed in|haired"
    r"|(?:subjects?\s+\d+(?:\s+and\s+(?:subject\s+)?\d+)?|both\s+subjects?),?\s+in\s+"
    r"(?:(?:a|an|the|his|her|their)\s+)?(?:(?!(?:a|an|the|in|on|at|to|of|by|for|from|with|and|or)\b)[\w-]+\s+){0,2}"
    rf"{_CLOTHING_NOUNS_PATTERN}"
    r"|(?:blue|green|brown|hazel|grey|gray|dark|pale|almond|beetle|black|red|amber|emerald|silver|gold(?:en)?)-eyed"
    r"|fur[- ]covered"
    r"|(?:has|with) (?:[\w-]+ ){1,3}(?:hair|eyes|fur|skin|beard|scar|freckles)"
    r"|(?:is|appears as) (?:an? )?(?:child|adult|infant|teenager|man|woman|boy|girl|cat|dog))\b",
    re.IGNORECASE,
)
_DYNAMIC_EYE_EXPRESSION_RE = re.compile(
    r"\bwith\s+(?:wide|widened|squinted|squinting|squeezed-shut|startled|horrified|"
    r"shocked|tearful|frightened|bright|shining|gleaming|narrowed|closed|shut)\s+eyes\b",
    re.IGNORECASE,
)
_WEAR_DETERMINERS_PATTERN = r"(?:a|an|the|his|her|their)"
_WEAR_CLOTHING_OBJECT_PATTERN = (
    rf"(?:{_WEAR_DETERMINERS_PATTERN}\s+)?"
    rf"(?:(?!(?:{_WEAR_DETERMINERS_PATTERN}|and|or|but|then|as|after|before|when|while|where|because|"
    rf"until|from|under|through|with|over|at|in|into|past|towards?|by)\b)[\w-]+\s+){{0,4}}"
    rf"{_CLOTHING_NOUNS_PATTERN}\b"
)
_DYNAMIC_WEAR_EXPRESSION_RE = re.compile(
    r"\b(?:wears?|wearing)\s+"
    rf"(?:{_WEAR_DETERMINERS_PATTERN}\s+)?"
    rf"(?:(?!(?:{_WEAR_DETERMINERS_PATTERN}|{_CLOTHING_NOUNS_PATTERN}|with|in|over|under|and)\b)"
    r"[\w-]+(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s+)){0,4}"
    r"(?:expressions?|smiles?|grins?|frowns?|scowls?|smirks?|looks?|grimaces?|"
    r"sneers?|glares?|stares?|gazes?|air|demeanou?r)\b",
    re.IGNORECASE,
)
_PHRASAL_WEAR_RE = re.compile(
    r"\b(?:wears?|wearing)\s+(?:off|away|thin|"
    r"on(?!\s+(?:"
    rf"(?:{_WEAR_DETERMINERS_PATTERN}\s+)?(?:head|face|body|feet|hands|shoulders|neck)\b|"
    rf"{_WEAR_DETERMINERS_PATTERN}\s+(?:[\w-]+\s+){{1,4}}{_WEAR_CLOTHING_OBJECT_PATTERN})))\b"
    rf"(?!-|\s+{_WEAR_CLOTHING_OBJECT_PATTERN})",
    re.IGNORECASE,
)
_WEAR_CLOTHING_CONTINUATION_RE = re.compile(
    r"(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+)"
    r"(?!(?:pulls?|takes?|kicks?|slips?|peels?|shrugs?)\s+off\b)"
    rf"{_WEAR_CLOTHING_OBJECT_PATTERN}",
    re.IGNORECASE,
)
_DIRECT_SPEECH_START_RE = re.compile(r'^(?:["\u201c\u2018\'\u00ab]|[\u2014\u2013]\s*\w)')
_DIALOGUE_QUOTE_RE = re.compile(
    r'["\u201c\u201d\u00ab\u00bb]|(?:^|\s)[\'\u2018]|[,!?.…\u2014\u2013][\'\u2019](?=\s|$)|[\'\u2019](?=[,!?])'
)
_SENTENCE_BREAK_RE = re.compile(r"([.!?])\s+")
_ABBREV_BEFORE_DOT_RE = re.compile(
    r"(?:^|[\s\"'\u201c\u2018\u00ab(])(?:Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|Rev|[A-Z])$"
)
_SPEECH_LEAD_IN_END_RE = re.compile(
    r"\b(?:say|says|said|ask|asks|asked|reply|replies|replied|answer|answers|answered|"
    r"whisper|whispers|whispered|murmur|murmurs|murmured|mutter|mutters|muttered|"
    r"shout|shouts|shouted|yell|yells|yelled|cry|cries|cried|call|calls|called|"
    r"exclaim|exclaims|exclaimed|speak|speaks|spoke|declare|declares|declared|"
    r"announce|announces|announced|add|adds|added|continue|continues|continued|"
    r"hiss|hisses|hissed|snap|snaps|snapped|bark|barks|barked|roar|roars|roared|"
    r"growl|growls|growled|stammer|stammers|stammered|breathe|breathes|breathed|"
    r"read|reads|explain|explains|explained|warn|warns|warned|repeat|repeats|repeated|"
    r"remark|remarks|remarked|demand|demands|demanded|insist|insists|insisted|"
    r"respond|responds|responded|utter|utters|uttered)\b"
    r"(?:\s+(?:out|up|back|in|on|again|aloud|at\s+last|at\s+once|"
    r"softly|quietly|loudly|gently|sharply|coldly|warmly|angrily|sadly|slowly|quickly|"
    r"calmly|nervously|eagerly|hoarsely|firmly|politely|gravely|grimly|sternly|suddenly|"
    r"(?:to|at)\s+(?:him|her|them|me|us|the\s+[\w-]+|[A-Z][\w-]+(?:\s+[A-Z][\w-]+)?)|"
    r"in\s+a\s+(?:[\w-]+\s+){0,2}(?:voice|whisper|tone|murmur)))*"
    r"\s*\.$",
    re.IGNORECASE,
)


def _resolve_safe_insert_after(
    requested_block_id: str | None, *, anchors: Sequence[SourceAnchor], scene_end_block_id: str, section: Any,
) -> str:
    try:
        return resolve_insert_after_block_id(requested_block_id, anchors=anchors, scene_end_block_id=scene_end_block_id, section=section)
    except IllustrationValidationError:
        return resolve_insert_after_block_id(None, anchors=anchors, scene_end_block_id=scene_end_block_id, section=section)


def _resolve_source_variant(tx: UnitOfWork, book_id: str, document: Any) -> str | None:
    """Resolve `uk`/`us` English variant from book conditions with fallback to `document.source_language`."""
    conditions = tx.work.latest_conditions(book_id)
    raw_variant = conditions.pronunciation_variant if conditions is not None else None
    if isinstance(raw_variant, str) and (cleaned := raw_variant.strip().casefold()) in {"uk", "us"}:
        return cleaned
    raw_lang = getattr(document, "source_language", None)
    return detect_english_variant(raw_lang if isinstance(raw_lang, str) else None)


def _last_sentence(body: str) -> str:
    last_break = 0
    for match in _SENTENCE_BREAK_RE.finditer(body):
        if match.group(1) == ".":
            dot_pos = match.start(1)
            if (dot_pos > 0 and body[dot_pos - 1] == ".") or _ABBREV_BEFORE_DOT_RE.search(body[:dot_pos]) is not None:
                continue
        last_break = match.end()
    return body[last_break:] + "."


def _is_dialogue_lead_in_block(ordered_textual: Sequence[Any], pos: int) -> bool:
    """Return True if block `pos` introduces a following line/speech (`:` or speech verb before direct speech)."""
    if pos < 0 or pos + 1 >= len(ordered_textual):
        return False
    cur_text = source_text_for_model(ordered_textual[pos]).rstrip()
    if not cur_text:
        return False
    if cur_text.endswith(":"):
        return True
    next_text = source_text_for_model(ordered_textual[pos + 1]).lstrip()
    if not next_text or not _DIRECT_SPEECH_START_RE.match(next_text):
        return False
    if cur_text.endswith(","):
        return True
    if not cur_text.endswith(".") or not (body := cur_text[:-1].strip()):
        return False
    last_sentence = _last_sentence(body)
    return _DIALOGUE_QUOTE_RE.search(last_sentence) is None and _SPEECH_LEAD_IN_END_RE.search(last_sentence) is not None


def _adjust_insert_after_block_id(
    resolved_block_id: str, *, anchors: Sequence[SourceAnchor], scene_end_block_id: str, section: Any,
    occupied_positions: AbstractSet[int] = frozenset(), min_block_gap: int = 0,
) -> str:
    """Avoid splitting a dialogue lead-in from its reply strictly within `[last_evidence_pos, scene_end_pos]`."""
    ordered_textual = textual_blocks(section)
    pos_by_id = {b.id: idx for idx, b in enumerate(ordered_textual)}
    cand_pos = pos_by_id.get(resolved_block_id)
    if cand_pos is None or not _is_dialogue_lead_in_block(ordered_textual, cand_pos):
        return resolved_block_id
    base_pos: int = cand_pos
    last_evidence_pos = max(pos_by_id[a.block_id] for a in anchors if a.block_id in pos_by_id)
    scene_end_pos = pos_by_id.get(scene_end_block_id, len(ordered_textual) - 1)

    def _safe(pos: int) -> bool:
        return pos not in occupied_positions and (
            min_block_gap <= 0
            or all(abs(base_pos - o) < min_block_gap or abs(pos - o) >= min_block_gap for o in occupied_positions)
        )

    if cand_pos > last_evidence_pos:
        for prev_pos in range(cand_pos - 1, last_evidence_pos - 1, -1):
            if not _is_dialogue_lead_in_block(ordered_textual, prev_pos) and _safe(prev_pos):
                return ordered_textual[prev_pos].id
        if cand_pos + 1 <= scene_end_pos and not _is_dialogue_lead_in_block(ordered_textual, cand_pos + 1) and _safe(cand_pos + 1):
            return ordered_textual[cand_pos + 1].id
        return resolved_block_id
    return ordered_textual[cand_pos + 1].id if (cand_pos + 1 <= scene_end_pos and _safe(cand_pos + 1)) else resolved_block_id


def find_disallowed_appearance_in_composition(text: str) -> str | None:
    """Return the first disallowed appearance phrase in a PROMPT composition field, or None."""
    if not text or not text.strip():
        return None
    for match in _APPEARANCE_IN_COMPOSITION_RE.finditer(text):
        matched = match.group(0)
        if _DYNAMIC_EYE_EXPRESSION_RE.fullmatch(matched):
            continue
        expression = _DYNAMIC_WEAR_EXPRESSION_RE.match(text, match.start()) or _PHRASAL_WEAR_RE.match(
            text, match.start(),
        )
        if expression is not None and not _WEAR_CLOTHING_CONTINUATION_RE.match(text, expression.end()):
            continue
        return matched
    return None
_MAX_APPLICABLE_FACTS = 32
_MAX_FAST_PATH_PERMANENT_FACTS = 4
_MAX_FAST_PATH_DESC_EN = 400
_MAX_FAST_PATH_DESC_RU = 600
_DEFAULT_PROMPT_CONTEXT_BLOCK_CHARS = 700
_DEFAULT_PROMPT_CONTEXT_PREV_BLOCKS = 3
_MAX_PRIOR_ENVIRONMENT_CONTEXT_BYTES = 450
_PROMPT_CONTEXT_TIERS: tuple[tuple[int, int], ...] = (
    (_DEFAULT_PROMPT_CONTEXT_BLOCK_CHARS, _DEFAULT_PROMPT_CONTEXT_PREV_BLOCKS),
    (_DEFAULT_PROMPT_CONTEXT_BLOCK_CHARS, 2),
    (_DEFAULT_PROMPT_CONTEXT_BLOCK_CHARS, 1),
    (350, 1),
    (350, 0),
    (180, 0),
)
_LOCATION_WORD_RE = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
_RU_LOCATION_SUFFIX_RE = re.compile(
    r"(?:иями|ями|ами|ого|его|ому|ему|ыми|ими|ою|ею|ой|ей|ом|ем|ах|ях|"
    r"ий|ый|ая|яя|ое|ее|ие|ые|ую|юю|ии|ам|ям|ы|и|а|я|о|е|у|ю)$"
)
_LOCATION_STOPWORDS = frozenset(
    "the and for with from into onto over under near beside inside outside around through across "
    "behind before after above below between front back main upper lower side first second other same "
    "small large big little old new dark dim bright quiet empty narrow wide long short high low "
    "wooden stone brick broken shabby внутри снаружи около возле перед рядом через между после под над "
    "при для или этого этой этом больш маленьк стар нов темн светл пуст тих ветх деревянн каменн кирпичн заброшенн тесн".split()
)
_GENERIC_LOCATION_STEMS = frozenset(
    "дом здан комнат мест улиц двер порог крыльц "
    "house building room place street road door doorway step doorstep floor wall window corner number".split()
)
_TIME_SHIFT_OR_WAKING_RE = re.compile(
    r"(?<!tomorrow\s)(?<!yesterday\s)(?<!завтра\s)(?<!вчера\s)\b(?:"
    r"woke(?:\s+up)?|awoke|waken(?:ed|ing|s)?|awaken(?:ed|ing|s)?|wake(?:s|ing)?\s+up|"
    r"morning|daylight|sunlight|sunshine|sunrise|daybreak|at\s+dawn|early\s+dawn|"
    r"(?:the\s+)?(?:next|following)\s+(?:day|morning|afternoon|evening|week|month|year)|the\s+day\s+after|"
    r"(?:years|months|weeks|days)\s+(?:later|had\s+passed|passed)|"
    r"просыпа(?:ет|ют)ся|просну(?:л(?:ся|ась|ись)|вшись)|пробужда(?:ет|ют)ся|пробуди(?:л(?:ся|ась|ись)|вшись)|"
    r"утр(?:ом|а|о|енн\w*)|рассвет(?:е|а|ом|ает|ал\w*)?|дневн\w*\s+свет\w*|солнечн\w*\s+свет\w*|"
    r"на\s+следующ(?:ий|ее|ую)\s+(?:день|утро|вечер)|на\s+другой\s+день|"
    r"(?:спустя|через|прошл[оаи])\s+(?:\S+\s+){0,3}(?:дн(?:я|ей)|недел(?:ю|и|ь)|месяц(?:а|ев)?|год(?:а)?|лет)"
    r")\b",
    re.IGNORECASE,
)
_NIGHT_TIME_MARKERS_RE = re.compile(
    r"(?<!last\s)(?<!yesterday\s)(?<!tomorrow\s)(?<!good\s)"
    r"(?<!вчера\s)(?<!завтра\s)(?<!прошлой\s)(?<!прошлую\s)(?<!спокойной\s)\b(?:"
    r"midnight|nighttime|night-time|nightfall|moonlight|moonlit|starlight|starlit|"
    r"night(?!\s+(?:gown|shirt|cap|clothes|wear)\b)|"
    r"полноч\w*|полуноч\w*|ноч(?:ь|ью|и)|"
    r"ночн\w*(?!\s+(?:рубашк|сорочк|колпак|пижам|одежд)\w*)|"
    r"лунн\w*\s+свет\w*|зв[её]здн\w*\s+неб\w*"
    r")\b",
    re.IGNORECASE,
)
_DAYTIME_OR_DAWN_MARKERS_RE = re.compile(
    r"(?<!tomorrow\s)(?<!yesterday\s)(?<!until\s)"
    r"(?<!завтра\s)(?<!вчера\s)(?<!до\s)\b(?:"
    r"morning|daylight|sunlight|sunlit|sunny|sunshine|sunrise|daybreak|at\s+dawn|early\s+dawn|"
    r"afternoon|noon|midday|noonday|daytime|"
    r"утр(?:ом|а|о|енн\w*)|рассвет(?:е|а|ом|ает|ал\w*)?|"
    r"дн[её]м|полдень|полуденн\w*|солнечн\w*|"
    r"дневн(?:ой|ая|ое|ые|ого|ому|ым|ом|ую|ых|ыми)"
    r")\b",
    re.IGNORECASE,
)
_ENV_TAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "fire",
        re.compile(
            r"\b(?:fire(?:place|light|wood)?|hearth|flame\w*|blaz(?:e|ing|ed)|ember\w*|spark\w*|"
            r"burn(?:ing|s|ed|t)|kindl(?:e|ed|ing)|roaring\s+fire|crackling\s+fire|"
            r"камин\w*|огон\w*|огн\w*|плам\w*|очаг\w*|кост[её]р\w*|костр\w*|"
            r"разж\w*|развод\w*\s+огон\w*|разв[её]л\w*\s+огон\w*|горящ\w*|горит|горел\w*|пыла\w*|тле\w*|искр\w*|угл\w*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "weather",
        re.compile(
            r"\b(?:storm\w*|tempest\w*|thunder\w*|lightning|rain\w*|downpour|wind\w*|gale\w*|hurricane|"
            r"snow\w*|blizzard|fog\w*|mist\w*|wave\w*|sea\s+spray|freezing|damp|cold|chill\w*|"
            r"шторм\w*|бур[яиюе]\w*|гроз\w*|гром\w*|молни\w*|дожд\w*|ливн\w*|ливен\w*|"
            r"вет[её]р\w*|ветр\w*|вихр\w*|ураган\w*|снег\w*|метел\w*|вьюг\w*|туман\w*|волн\w*|прибо\w*|холод\w*|сыр\w*|мороз\w*|промок\w*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "time_light",
        re.compile(
            r"\b(?:night\w*|midnight|dark(?:ness|ened|ening)?|dim(?:ly|med)?|dusk|twilight|sunset|"
            r"moon(?:light|lit)?|starlight|shadow\w*|candle(?:light|s)?|lantern\w*|lamp\w*|torch\w*|"
            r"lighting|glow(?:ing|ed|s)?|morning|dawn|daylight|sunlight|sunshine|evening|"
            r"ноч\w*|полноч\w*|полуноч\w*|сумерк\w*|закат\w*|темн\w*|тьм\w*|мрак\w*|полумрак\w*|"
            r"освещ\w*|свет(?:ит|ил\w*|а|ом|е|л\w*)?|свеч\w*|фонар\w*|ламп\w*|факел\w*|люстр\w*|"
            r"лун\w*|зв[её]зд\w*|утр\w*|рассвет\w*|солнц\w*|солнечн\w*|дневн\w*|вечер\w*|погаш\w*|потуш\w*|погас\w*)\b",
            re.IGNORECASE,
        ),
    ),
)
_ENV_SPLIT_RE = re.compile(r"(?<=[.!?…;])\s+")
_DEFAULT_ZERO_UNRESOLVED_RU = (
    "Не удалось однозначно определить образы ключевых участников для выбранных моментов главы."
)
_CAPTION_MIN_WORDS = 4
_CAPTION_MAX_WORDS = 12
_CAPTION_BARE_STATE_ADJECTIVES = frozenset(
    {
        "surprised",
        "shocked",
        "sleeping",
        "angry",
        "scared",
        "frightened",
        "worried",
        "confused",
        "amazed",
        "exhausted",
        "smiling",
        "laughing",
        "crying",
    }
)
_CAPTION_DETERMINERS = frozenset(
    {"a", "an", "the", "his", "her", "their", "my", "our", "your"}
)
_CAPTION_WORD_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
_CAPTION_CLAUSE_SPLIT_RE = re.compile(r"[,;:!?()\u2014\u2013]")
_CAPTION_ALPHA_TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
_CAPTION_POSSESSIVE_SUFFIX_RE = re.compile(r"['’]s$", re.IGNORECASE)
_CASE_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_DOT_ABBREV_TITLES = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "st", "sr", "jr", "capt", "rev", "gen", "col", "lt", "sgt"}
)
_GENERIC_SINGLE_WORD_ROLES = frozenset(
    {
        "goblin", "barman", "bartender", "innkeeper", "landlord", "shopkeeper",
        "caretaker", "headmaster", "headmistress", "librarian", "teacher",
        "student", "pupil", "prefect", "policeman", "constable", "coachman",
        "conductor", "waiter", "waitress", "servant", "housekeeper", "watchman",
        "sentry", "soldier", "guard", "driver", "sailor", "clerk", "secretary",
        "assistant", "doctor", "nurse", "priest", "monk", "merchant", "customer",
        "visitor", "guest", "passenger", "traveller", "traveler", "messenger",
        "villager", "peasant", "beggar", "thief", "pirate", "ghost", "troll",
        "elf", "dwarf", "dragon", "snake", "serpent", "toad", "frog", "rat",
        "mouse", "spider", "horse", "pony", "bird", "creature", "beast",
        "monster", "animal", "gentleman", "fellow", "chap", "bloke", "lad",
        "lass", "neighbour", "neighbor", "cousin", "nephew", "niece",
        "grandmother", "grandfather", "grandma", "grandpa", "twin", "friend",
        "enemy", "companion", "owner", "manager", "boss", "chief", "leader",
        "voice", "shadow",
    }
)


def _parse_position_key(position_key: Any) -> tuple[int, int, int] | None:
    """Parse canonical `SSSSSS:BBBBBB:CCCCCCCC` position key into `(section, block, char)`."""
    if not isinstance(position_key, str) or not position_key:
        return None
    parts = position_key.split(":")
    if len(parts) != 3 or not all(p.isascii() and p.isdigit() for p in parts):
        return None
    return int(parts[0]), int(parts[1]), int(parts[2])


def _parse_section_order(position_key: Any) -> int | None:
    """Parse section order prefix from canonical `SSSSSS:BBBBBB:CCCCCCCC` position key."""
    if not isinstance(position_key, str) or not position_key:
        return None
    sec_part = position_key.split(":", 1)[0]
    if not (sec_part.isascii() and sec_part.isdigit()):
        return None
    return int(sec_part)


def _is_descriptive_caption_name(name: str) -> bool:
    """Return True if `name` is an anonymous/generic descriptor without a proper name."""
    cleaned = " ".join(str(name or "").split()).strip()
    if not cleaned:
        return True
    if _is_anonymous_person_descriptor(cleaned) or not _card_forbidden_names((cleaned,)):
        return True
    words = _CAPTION_WORD_RE.findall(cleaned)
    if not words:
        return True
    if len(words) >= 2 and all(not w[0].isupper() for w in words[1:]):
        return True
    return all(
        w.casefold() in _GENERIC_SINGLE_WORD_ROLES or not _card_forbidden_names((w,))
        for w in words
    )


def _is_allowed_name_gap(gap: str, prev_word: str) -> bool:
    if not gap or "\n" in gap or "\r" in gap:
        return False
    stripped = gap.strip(" \t")
    if stripped in {"", "-", "'", "\u2019"}:
        return True
    return stripped == "." and (len(prev_word) == 1 or prev_word in _DOT_ABBREV_TITLES)


def _contains_proper_name_case_sensitive(text: str, names: Sequence[str]) -> bool:
    """Return True if any proper name in `names` appears in `text` respecting capitalization (incl. ALL CAPS)."""
    if not text or not names:
        return False
    text_tokens = [
        (m.group(0).casefold(), m.group(0)[0].isupper(), m.start(), m.end())
        for m in _CASE_TOKEN_RE.finditer(text)
    ]
    if not text_tokens:
        return False
    text_len = len(text)
    for raw_name in names:
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        name_tokens = [
            (tok.casefold(), tok[0].isupper())
            for tok in _CASE_TOKEN_RE.findall(raw_name)
        ]
        n_len = len(name_tokens)
        if n_len == 0 or n_len > len(text_tokens):
            continue
        for start_idx in range(len(text_tokens) - n_len + 1):
            matched = True
            for offset, (n_word, req_upper) in enumerate(name_tokens):
                t_word, got_upper, t_start, _ = text_tokens[start_idx + offset]
                if t_word != n_word or (req_upper and not got_upper):
                    matched = False
                    break
                if offset > 0:
                    prev_word, _, _, prev_end = text_tokens[start_idx + offset - 1]
                    if not _is_allowed_name_gap(text[prev_end:t_start], prev_word):
                        matched = False
                        break
            if not matched:
                continue
            first_start = text_tokens[start_idx][2]
            last_end = text_tokens[start_idx + n_len - 1][3]
            if first_start > 0 and (text[first_start - 1].isalnum() or text[first_start - 1] == "_"):
                continue
            if last_end < text_len and (text[last_end].isalnum() or text[last_end] == "_"):
                continue
            return True
    return False


def _dedupe_english_names(raw_names: Iterable[Any]) -> tuple[str, ...]:
    """Return deduplicated non-empty, non-Cyrillic names preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in raw_names:
        if not isinstance(raw, str):
            continue
        cleaned = " ".join(raw.split()).strip()
        if not cleaned or has_cyrillic(cleaned):
            continue
        key = normalize_name_token(cleaned)
        if key and key not in seen:
            seen.add(key)
            out.append(cleaned)
    return tuple(out)


def _entity_proper_names(entity: Mapping[str, Any]) -> tuple[str, ...]:
    """Return non-Cyrillic proper-name variants (canonical + aliases) excluding descriptive aliases."""
    raw: list[Any] = [entity.get("canonical_name")]
    aliases = entity.get("aliases", ())
    if isinstance(aliases, Iterable) and not isinstance(aliases, (str, bytes)):
        raw.extend(aliases)

    lower_descriptor_norms: set[str] = set()
    lower_descriptor_tokens: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or has_cyrillic(item):
            continue
        cleaned = " ".join(item.split()).strip()
        if not cleaned or not _is_descriptive_caption_name(cleaned):
            continue
        if norm := normalize_name_token(cleaned):
            lower_descriptor_norms.add(norm)
        for tok in _CASE_TOKEN_RE.findall(cleaned):
            if tok[0].islower():
                lower_descriptor_tokens.add(tok.casefold())

    canonical_clean = " ".join(str(entity.get("canonical_name") or "").split()).strip()
    canonical_norm = normalize_name_token(canonical_clean) if canonical_clean else ""
    canonical_proper_tokens = (
        {
            tok.casefold()
            for tok in _CASE_TOKEN_RE.findall(canonical_clean)
            if tok[0].isupper() and _card_forbidden_names((tok,))
        }
        if canonical_clean and not _is_descriptive_caption_name(canonical_clean)
        else set()
    )

    out: list[str] = []
    for name in _dedupe_english_names(raw):
        if _is_descriptive_caption_name(name):
            continue
        norm = normalize_name_token(name)
        if norm != canonical_norm:
            if norm in lower_descriptor_norms:
                continue
            words = _CASE_TOKEN_RE.findall(name)
            if (
                len(words) == 1
                and words[0].casefold() in lower_descriptor_tokens
                and words[0].casefold() not in canonical_proper_tokens
            ):
                continue
        out.append(name)
    return tuple(out)


def _expand_forbidden_caption_names(proper_names: Sequence[str]) -> tuple[str, ...]:
    """Expand proper names into full names plus distinctive capitalized name parts (excluding titles)."""
    candidates: list[str] = []
    for name in proper_names:
        candidates.append(name)
        tokens = re.findall(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", name)
        non_title_tokens = [tok for tok in tokens if _card_forbidden_names((tok,))]
        if len(non_title_tokens) == 1:
            candidates.append(non_title_tokens[0])
        candidates.extend(
            tok for tok in non_title_tokens if len(tok) >= 3 and tok[0].isupper()
        )
    return tuple(
        name for name in _dedupe_english_names(candidates) if _card_forbidden_names((name,))
    )


def _dedupe_forbidden_caption_names(
    names: Sequence[str],
    *,
    allowed_caption_names: Sequence[str] = (),
) -> tuple[str, ...]:
    """Deduplicate forbidden caption names and omit bare parts overlapping an allowed proper caption_name."""
    allowed_proper = [
        name
        for name in _dedupe_english_names(allowed_caption_names)
        if not _is_descriptive_caption_name(name)
    ]
    return tuple(
        name
        for name in _dedupe_english_names(names)
        if not allowed_proper
        or not any(_contains_entity_name(allowed, (name,)) for allowed in allowed_proper)
    )


def _chapter_text_before_position(
    section_blocks: Sequence[Any],
    block_order_by_id: Mapping[str, int],
    event_position_key: str,
) -> str:
    """Return chapter source text strictly preceding `event_position_key` within the current section."""
    parsed = _parse_position_key(event_position_key)
    if parsed is None or not section_blocks:
        return ""
    _, event_block_idx, event_char_offset = parsed
    chunks: list[str] = []
    for blk in section_blocks:
        blk_idx = block_order_by_id.get(blk.id)
        if blk_idx is None or blk_idx > event_block_idx:
            continue
        if blk_idx < event_block_idx:
            text = source_text_for_model(blk).strip()
            if text:
                chunks.append(text)
        elif event_char_offset > 0:
            visible, origins = _analysis_visible_origins(blk)
            prefix = "".join(
                ch
                for ch, orig in zip(visible, origins, strict=True)
                if orig < event_char_offset
            ).strip()
            if prefix:
                chunks.append(prefix)
    return "\n".join(chunks)


def _caption_name_for_moment(
    entity: Mapping[str, Any],
    *,
    participant_name: str,
    event_position_key: str,
    section_blocks: Sequence[Any],
    block_order_by_id: Mapping[str, int],
) -> tuple[str | None, tuple[str, ...]]:
    """Select chapter-local anti-spoiler `(caption_name, forbidden_caption_names)` for a participant."""
    participant_clean = " ".join(str(participant_name or "").split()).strip()
    canonical = " ".join(str(entity.get("canonical_name") or "").split()).strip()
    base_display = " ".join(_display_name_at_position(entity, event_position_key).split()).strip()
    proper_names = _entity_proper_names(entity)

    if not proper_names:
        for candidate in (base_display, participant_clean):
            if candidate and not has_cyrillic(candidate):
                return candidate, ()
        return None, ()

    forbidden = _expand_forbidden_caption_names(proper_names)
    base_display_is_descriptive = (
        _is_descriptive_caption_name(base_display)
        or not _contains_proper_name_case_sensitive(base_display, forbidden)
    )

    # Never bypass global anti-spoiler from _display_name_at_position when alias_first_positions is present.
    raw_positions = entity.get("alias_first_positions")
    if (
        isinstance(raw_positions, Mapping)
        and raw_positions
        and event_position_key
        and base_display_is_descriptive
    ):
        descriptive_base = (
            base_display
            if base_display and not has_cyrillic(base_display)
            else (
                participant_clean
                if participant_clean and not has_cyrillic(participant_clean)
                else None
            )
        )
        return descriptive_base, forbidden

    participant_has_proper = bool(
        participant_clean
        and not has_cyrillic(participant_clean)
        and not _is_descriptive_caption_name(participant_clean)
        and _contains_proper_name_case_sensitive(participant_clean, forbidden)
    )
    mentioned_in_chapter = False
    if not participant_has_proper:
        prior_text = _chapter_text_before_position(
            section_blocks, block_order_by_id, event_position_key
        )
        mentioned_in_chapter = bool(
            prior_text and _contains_proper_name_case_sensitive(prior_text, proper_names)
        )

    if participant_has_proper or mentioned_in_chapter:
        for candidate in (base_display, canonical, participant_clean, proper_names[0]):
            if (
                candidate
                and not has_cyrillic(candidate)
                and not _is_descriptive_caption_name(candidate)
                and _contains_proper_name_case_sensitive(candidate, forbidden)
            ):
                return candidate, ()
        return (base_display if base_display and not has_cyrillic(base_display) else None), ()

    descriptive_caption = (
        participant_clean
        if participant_clean and not has_cyrillic(participant_clean)
        else (
            base_display
            if base_display and not has_cyrillic(base_display) and base_display_is_descriptive
            else None
        )
    )
    return descriptive_caption, forbidden


def _find_forbidden_caption_name(
    caption_en: str, forbidden_caption_names: Sequence[str]
) -> str | None:
    """Return the first forbidden name matched by word boundaries (case-insensitive) in `caption_en`."""
    for fname in forbidden_caption_names:
        if isinstance(fname, str) and (cleaned := fname.strip()) and _contains_entity_name(caption_en, (cleaned,)):
            return cleaned
    return None


def _find_bare_state_adj_proper_name(
    caption_en: str, participant_proper_names: Sequence[str]
) -> str | None:
    """Detect Russian calque `<state_adj/participle> <ProperName>` without a preceding determiner."""
    proper_tokens: set[str] = set()
    canonical_pairs: set[tuple[str, str]] = set()
    for raw_name in participant_proper_names:
        cleaned_name = " ".join(str(raw_name).split()).strip()
        if not cleaned_name or has_cyrillic(cleaned_name) or _is_descriptive_caption_name(cleaned_name):
            continue
        name_words = _CAPTION_ALPHA_TOKEN_RE.findall(cleaned_name)
        for idx, tok in enumerate(name_words):
            base = _CAPTION_POSSESSIVE_SUFFIX_RE.sub("", tok)
            if base and base[0].isupper() and _card_forbidden_names((base,)):
                proper_tokens.add(base.casefold())
            if idx + 1 < len(name_words):
                nxt_base = _CAPTION_POSSESSIVE_SUFFIX_RE.sub("", name_words[idx + 1])
                if base and nxt_base:
                    canonical_pairs.add((base.casefold(), nxt_base.casefold()))
    if not proper_tokens:
        return None

    for clause in _CAPTION_CLAUSE_SPLIT_RE.split(caption_en):
        tokens = _CAPTION_ALPHA_TOKEN_RE.findall(clause)
        for idx in range(len(tokens) - 1):
            cur = tokens[idx]
            cur_lower = cur.casefold()
            if cur_lower not in _CAPTION_BARE_STATE_ADJECTIVES:
                continue
            nxt = tokens[idx + 1]
            nxt_base = _CAPTION_POSSESSIVE_SUFFIX_RE.sub("", nxt)
            if not nxt_base or not nxt_base[0].isupper():
                continue
            nxt_lower = nxt_base.casefold()
            if nxt_lower not in proper_tokens or (cur_lower, nxt_lower) in canonical_pairs:
                continue
            prev_lower = tokens[idx - 1].casefold() if idx > 0 else None
            if prev_lower not in _CAPTION_DETERMINERS:
                return f"{cur} {nxt}"
    return None


def _validate_caption_en(
    caption_en: str,
    *,
    forbidden_caption_names: Sequence[str] = (),
    participant_proper_names: Sequence[str] = (),
) -> str | None:
    """Validate `caption_en` (empty/Cyrillic/len<=90/no-dot/anti-spoiler/no-calque/4..12 words)."""
    cleaned = " ".join(caption_en.split()).strip()
    if not cleaned:
        return (
            "поле caption_en не должно быть пустым "
            "(нужна короткая подпись из 5–8 простых английских слов без точки в конце)"
        )
    if has_cyrillic(cleaned):
        return "в поле caption_en обнаружена кириллица; пиши подпись строго на английском языке"
    if len(cleaned) > 90:
        return (
            f"поле caption_en превышает 90 символов ({len(cleaned)}); "
            "сократи до 5–8 простых слов"
        )
    if cleaned.endswith("."):
        return "поле caption_en не должно заканчиваться точкой"
    matched_forbidden = _find_forbidden_caption_name(cleaned, forbidden_caption_names)
    if matched_forbidden is not None:
        return (
            f"в поле caption_en нельзя раскрывать имя «{matched_forbidden}» до его упоминания в главе; "
            "используй переданный caption_name"
        )
    matched_calque = _find_bare_state_adj_proper_name(cleaned, participant_proper_names)
    if matched_calque is not None:
        return (
            f"в поле caption_en избегай кальки «{matched_calque}» без артикля; "
            "используй артикль или перестрой фразу через действие"
        )
    word_count = len(_CAPTION_WORD_RE.findall(cleaned))
    if word_count < _CAPTION_MIN_WORDS or word_count > _CAPTION_MAX_WORDS:
        return (
            f"поле caption_en должно содержать от {_CAPTION_MIN_WORDS} до {_CAPTION_MAX_WORDS} слов "
            f"(сейчас {word_count}); напиши короткую естественную подпись"
        )
    return None


def _summary_forbidden_caption_names(summary: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Extract deduplicated `forbidden_caption_names` from a PROMPT scope summary or its `request_input`."""
    if not isinstance(summary, Mapping):
        return ()
    req_in = summary.get("request_input")
    raw_items: list[Any] = []
    for src in (summary.get("forbidden_caption_names"), req_in.get("forbidden_caption_names") if isinstance(req_in, Mapping) else None):
        if isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
            raw_items.extend(src)
    return _dedupe_english_names(raw_items)


def _summary_is_confirmed_night(summary: Mapping[str, Any] | None) -> bool:
    """Return True when a PROMPT scope summary confirms a night-time scene."""
    if not isinstance(summary, Mapping):
        return False
    explicit = summary.get("is_confirmed_night")
    if isinstance(explicit, bool):
        return explicit
    req_in = summary.get("request_input")
    if not isinstance(req_in, Mapping):
        return False
    raw_prior = req_in.get("prior_environment_context")
    raw_summary = req_in.get("scene_summary")
    return _is_confirmed_night_scene(
        prior_environment_context=raw_prior if isinstance(raw_prior, str) else None,
        scene_summary=raw_summary if isinstance(raw_summary, str) else None,
    )


def _summary_caption_participant_names(summary: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Extract non-Cyrillic participant / `caption_name` strings from a PROMPT scope summary."""
    if not isinstance(summary, Mapping):
        return ()
    raw_names: list[Any] = []
    raw_cap_names = summary.get("caption_names")
    if isinstance(raw_cap_names, Mapping):
        raw_names.extend(raw_cap_names.values())
    elif isinstance(raw_cap_names, Sequence) and not isinstance(raw_cap_names, (str, bytes)):
        raw_names.extend(raw_cap_names)
    req_in = summary.get("request_input")
    for container, keys in (
        (req_in.get("characters") if isinstance(req_in, Mapping) else None, ("caption_name", "name_en")),
        (summary.get("characters"), ("caption_name", "name_en", "name_ru")),
    ):
        if isinstance(container, Sequence) and not isinstance(container, (str, bytes)):
            for ch in container:
                if isinstance(ch, Mapping):
                    raw_names.extend(ch.get(k) for k in keys)
    raw_ent_names = summary.get("entity_names")
    if isinstance(raw_ent_names, Sequence) and not isinstance(raw_ent_names, (str, bytes)):
        raw_names.extend(raw_ent_names)
    return _dedupe_english_names(raw_names)


def _default_id() -> str:
    return str(uuid4())


def _select_english_name(entity: Mapping[str, Any]) -> str | None:
    """Select the first non-Cyrillic name from `canonical_name` or sorted `aliases`."""
    candidates: list[str] = []
    raw_canonical = entity.get("canonical_name")
    canonical = str(raw_canonical).strip() if raw_canonical is not None else ""
    if canonical:
        candidates.append(canonical)
    raw_aliases = entity.get("aliases", ())
    if isinstance(raw_aliases, Iterable) and not isinstance(raw_aliases, (str, bytes)):
        candidates.extend(
            sorted(str(a).strip() for a in raw_aliases if a is not None and str(a).strip())
        )
    for name in candidates:
        if not has_cyrillic(name):
            return name
    return None


def _select_english_name_at_position(
    entity: Mapping[str, Any],
    event_position_key: str,
    display_name: str,
) -> str | None:
    """Select a spoiler-free non-Cyrillic display name visible at `event_position_key`."""
    cleaned_display = display_name.strip()
    if cleaned_display and not has_cyrillic(cleaned_display):
        return cleaned_display
    raw_positions = entity.get("alias_first_positions")
    if isinstance(raw_positions, Mapping) and raw_positions and event_position_key:
        eligible_en = [
            {"name": clean, "position_key": pos}
            for name, pos in raw_positions.items()
            if name is not None
            and (clean := str(name).strip())
            and not has_cyrillic(clean)
            and isinstance(pos, str)
            and pos
            and pos <= event_position_key
        ]
        return choose_canonical_name(eligible_en) or None
    return _select_english_name(entity)


def _trim_tail(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[-max_chars:]
    return "..." + text[-(max_chars - 3) :].lstrip()


def _extract_local_context_blocks(
    section_blocks: Sequence[Any],
    block_order_by_id: Mapping[str, int],
    card: SelectedMomentCard,
    *,
    max_chars_per_block: int = _DEFAULT_PROMPT_CONTEXT_BLOCK_CHARS,
    max_previous_blocks: int = _DEFAULT_PROMPT_CONTEXT_PREV_BLOCKS,
) -> tuple[str, ...]:
    """Build spoiler-free chronological `local_context_blocks` (up to `max_previous_blocks` preceding blocks in scene + action block up to action end)."""
    indexed_anchors = [
        (block_order_by_id[a.block_id], a)
        for a in card.anchors
        if a.block_id in block_order_by_id
    ]
    if not indexed_anchors:
        return ()
    action_idx, action_anchor = max(indexed_anchors, key=lambda item: (item[0], item[1].end))
    scene_start_idx = (
        block_order_by_id.get(card.scene_start_block_id, action_idx)
        if card.scene_start_block_id
        else 0
    )
    out: list[str] = []
    if max_previous_blocks > 0 and action_idx > scene_start_idx:
        prev_start = max(scene_start_idx, action_idx - max_previous_blocks)
        for prev_idx in range(prev_start, action_idx):
            prev_raw = " ".join(source_text_for_model(section_blocks[prev_idx]).split()).strip()
            if prev_raw:
                out.append(_trim_tail(prev_raw, max_chars_per_block))
    visible, origins = _analysis_visible_origins(section_blocks[action_idx])
    visible_prefix = "".join(
        ch for ch, orig in zip(visible, origins, strict=True) if orig < action_anchor.end
    )
    action_raw = " ".join(visible_prefix.split()).strip()
    if action_raw:
        out.append(_trim_tail(action_raw, max_chars_per_block))
    return tuple(out)


def _resolve_scene_context(
    entry: SectionManifestEntry,
    section_id: str,
    scene_id: str,
    *,
    max_location_chars: int = 240,
    max_summary_chars: int = 400,
) -> tuple[str | None, str | None]:
    """Lookup reference `(scene.location, scene.summary)` from `entry.scenes`."""
    for idx, scene in enumerate(entry.scenes):
        if scene.id == scene_id or f"{section_id}:scene:{idx}" == scene_id:
            loc = " ".join(str(scene.location or "").split()).strip()
            summary = " ".join(str(scene.summary or "").split()).strip()
            return (
                loc[:max_location_chars] if loc else None,
                summary[:max_summary_chars] if summary else None,
            )
    return None, None


def _resolve_scene_location_ru(
    entry: SectionManifestEntry,
    section_id: str,
    scene_id: str,
    *,
    max_chars: int = 240,
) -> str | None:
    """Lookup reference `scene.location` from `entry.scenes` when no registry location bound."""
    return _resolve_scene_context(
        entry, section_id, scene_id, max_location_chars=max_chars
    )[0]


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    """Truncate text cleanly to at most `max_bytes` UTF-8 bytes without splitting codepoints."""
    cleaned = " ".join(text.split()).strip()
    if not cleaned or max_bytes <= 0:
        return ""
    encoded = cleaned.encode("utf-8")
    if len(encoded) <= max_bytes:
        return cleaned
    if max_bytes <= 3:
        return encoded[:max_bytes].decode("utf-8", errors="ignore").strip()
    prefix = encoded[: max_bytes - 3].decode("utf-8", errors="ignore").rstrip()
    if " " in prefix:
        word_cut = prefix.rsplit(" ", 1)[0].rstrip(" ,;:-")
        if word_cut and len(word_cut.encode("utf-8")) >= (max_bytes - 3) // 2:
            prefix = word_cut
    prefix = prefix.rstrip(" ,;:-.")
    return f"{prefix}..." if prefix else encoded[:max_bytes].decode("utf-8", errors="ignore").strip()


def _normalize_location_text(text: str) -> str:
    lowered = text.casefold().replace("ё", "е")
    return " ".join(re.findall(r"[^\W_]+", lowered, re.UNICODE))


def _stem_location_token(word: str) -> str:
    if word.isascii():
        if len(word) > 4 and word.endswith("es"):
            return word[:-2]
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            return word[:-1]
        return word
    stem = word
    if len(stem) >= 5:
        stripped = _RU_LOCATION_SUFFIX_RE.sub("", stem)
        if len(stripped) >= 3:
            stem = stripped
    elif len(stem) == 4 and stem[-1] in "аяеиоуыю":
        stem = stem[:-1]
    if len(stem) >= 5 and stem[-2] in "ое" and stem[-1] not in "аеиоуыэюя":
        stem = stem[:-2] + stem[-1]
    return stem


def _location_token_sets(location: str) -> tuple[frozenset[str], frozenset[str]]:
    lowered = location.casefold().replace("ё", "е")
    nonstop: set[str] = set()
    specific: set[str] = set()
    for raw in _LOCATION_WORD_RE.findall(lowered):
        if raw in _LOCATION_STOPWORDS:
            continue
        stem = _stem_location_token(raw)
        if len(stem) < 3 or stem in _LOCATION_STOPWORDS:
            continue
        nonstop.add(stem)
        if stem not in _GENERIC_LOCATION_STEMS:
            specific.add(stem)
    return frozenset(specific), frozenset(nonstop)


def _locations_match(loc_a: str | None, loc_b: str | None) -> bool:
    """Return True when two scene locations refer to the same continuous physical place."""
    if not loc_a or not loc_b:
        return False
    norm_a = _normalize_location_text(loc_a)
    norm_b = _normalize_location_text(loc_b)
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    spec_a, nonstop_a = _location_token_sets(loc_a)
    spec_b, nonstop_b = _location_token_sets(loc_b)
    if spec_a and spec_b:
        overlap = len(spec_a & spec_b)
        return overlap > 0 and (overlap >= 2 or overlap * 2 >= min(len(spec_a), len(spec_b)))
    if not spec_a and not spec_b:
        return bool(nonstop_a) and nonstop_a == nonstop_b
    return False


def _has_time_shift_or_waking_marker(text: str | None) -> bool:
    if not text or not text.strip():
        return False
    return _TIME_SHIFT_OR_WAKING_RE.search(text) is not None


def _has_night_marker(text: str | None) -> bool:
    if not text or not text.strip():
        return False
    return _NIGHT_TIME_MARKERS_RE.search(text) is not None


def _has_daytime_or_dawn_marker(text: str | None) -> bool:
    if not text or not text.strip():
        return False
    return _DAYTIME_OR_DAWN_MARKERS_RE.search(text) is not None


def _is_confirmed_night_scene(
    *,
    prior_environment_context: str | None = None,
    scene_summary: str | None = None,
) -> bool:
    """Return True when pre-redaction `scene_summary` / `prior_environment_context` confirm night without dawn/day markers."""
    if _has_daytime_or_dawn_marker(scene_summary):
        return False
    if _has_night_marker(scene_summary):
        return True
    if _has_time_shift_or_waking_marker(scene_summary):
        return False
    if not prior_environment_context or not prior_environment_context.strip():
        return False
    if (
        _has_daytime_or_dawn_marker(prior_environment_context)
        or _has_time_shift_or_waking_marker(prior_environment_context)
    ):
        return False
    return _has_night_marker(prior_environment_context)


def _environment_tags(text: str) -> frozenset[str]:
    return frozenset(tag for tag, pattern in _ENV_TAG_PATTERNS if pattern.search(text))


def _truncate_env_fragment(text: str, max_bytes: int) -> str:
    cleaned = " ".join(text.split()).strip()
    if not cleaned or max_bytes <= 0:
        return ""
    if len(cleaned.encode("utf-8")) <= max_bytes:
        return cleaned
    front = _truncate_utf8_bytes(cleaned, max_bytes)
    match = next((m for _, pat in _ENV_TAG_PATTERNS if (m := pat.search(cleaned)) is not None), None)
    if match is None or _environment_tags(front) or max_bytes <= 3:
        return front
    from_match = cleaned[match.start() :]
    if len(from_match.encode("utf-8")) > max_bytes - 3:
        return f"...{_truncate_utf8_bytes(from_match, max_bytes - 3)}"
    raw_tail = cleaned.encode("utf-8")[-(max_bytes - 3) :].decode("utf-8", errors="ignore").lstrip()
    if " " in raw_tail:
        word_tail = raw_tail.split(" ", 1)[1].lstrip(" ,;:-")
        if word_tail and _environment_tags(word_tail):
            raw_tail = word_tail
    result = f"...{raw_tail}" if raw_tail else front
    return result if len(result.encode("utf-8")) <= max_bytes else _truncate_utf8_bytes(result, max_bytes)


def _fit_key_env_fragments(
    fragments: Sequence[tuple[int, str]], max_bytes: int,
) -> list[tuple[int, str]]:
    available = max_bytes - max(0, len(fragments) - 1)
    if not fragments or available <= 0:
        return []
    sizes = [len(text.encode("utf-8")) for _, text in fragments]
    if sum(sizes) <= available:
        return list(fragments)
    remaining, allocations, unassigned = available, [0] * len(fragments), set(range(len(fragments)))
    while unassigned:
        share = remaining // len(unassigned)
        settled = [i for i in unassigned if sizes[i] <= share]
        if not settled:
            for pos, i in enumerate(sorted(unassigned)):
                allocations[i] = share + (1 if pos < (remaining % len(unassigned)) else 0)
            break
        for i in settled:
            allocations[i] = sizes[i]
            remaining -= sizes[i]
            unassigned.remove(i)
    return [
        (order_idx, piece)
        for i, (order_idx, text) in enumerate(fragments)
        if allocations[i] > 0
        and (piece := text if sizes[i] <= allocations[i] else _truncate_env_fragment(text, allocations[i]))
    ]


def _split_environment_fragments(summary: str) -> list[str]:
    cleaned = " ".join(str(summary or "").split()).strip()
    if not cleaned:
        return []
    return [
        piece if piece[-1] in ".!?…;" else f"{piece}."
        for raw in _ENV_SPLIT_RE.split(cleaned)
        if (piece := raw.strip())
    ]


def _previous_content_entry(
    snapshot: IllustrationSourceSnapshot, entry: SectionManifestEntry,
) -> SectionManifestEntry | None:
    prev: SectionManifestEntry | None = None
    for candidate in snapshot.entries:
        if candidate.section_id == entry.section_id:
            return prev
        if not candidate.skipped:
            prev = candidate
    return None


def _prior_chapter_tail_sha256(
    snapshot: IllustrationSourceSnapshot, entry: SectionManifestEntry,
) -> str | None:
    prev_entry = _previous_content_entry(snapshot, entry)
    if prev_entry is None or not prev_entry.scenes:
        return None
    tail_scene = prev_entry.scenes[-1]
    return canonical_sha(
        {
            "section_id": prev_entry.section_id,
            "location": " ".join(str(tail_scene.location or "").split()).strip(),
            "summary": " ".join(str(tail_scene.summary or "").split()).strip(),
        }
    )


def _scene_opening_blocks(
    scene: Any,
    section_blocks: Sequence[Any],
    block_order_by_id: Mapping[str, int] | None,
    *,
    before_block_idx: int | None = None,
    limit: int = 2,
) -> tuple[str, ...]:
    if not section_blocks or not block_order_by_id:
        return ()
    start_idx = block_order_by_id.get(scene.start_block_id)
    end_idx = block_order_by_id.get(scene.end_block_id)
    if start_idx is None or end_idx is None:
        return ()
    if end_idx < start_idx:
        start_idx, end_idx = end_idx, start_idx
    if before_block_idx is not None:
        end_idx = min(end_idx, before_block_idx - 1)
    out: list[str] = []
    for idx in range(start_idx, end_idx + 1):
        blk = section_blocks[idx]
        if getattr(blk, "type", None) == BlockType.HEADING:
            continue
        if text := " ".join(source_text_for_model(blk).split()).strip():
            out.append(text)
            if len(out) >= limit:
                break
    return tuple(out)


def _pack_prior_environment_context(
    sources: Sequence[tuple[bool, str]],
    *,
    exclude_fragments: AbstractSet[str] = frozenset(),
    max_bytes: int = _MAX_PRIOR_ENVIRONMENT_CONTEXT_BYTES,
) -> str | None:
    frags: list[tuple[int, str, bool, frozenset[str]]] = []
    seen: set[str] = set(exclude_fragments)
    for is_opener, summary in sources:
        for piece in _split_environment_fragments(summary):
            key = piece.rstrip(".;!?… ").casefold()
            if not key or key in seen:
                continue
            seen.add(key)
            frags.append((len(frags), piece, is_opener, _environment_tags(piece)))
    if not frags:
        return None

    env_frags = [f for f in frags if f[3]]
    selected: dict[int, str] = {}

    if env_frags:
        # Guarantee earliest establishing env fragment + latest update for each env tag (e.g. lit fireplace).
        latest_by_tag: dict[str, int] = {}
        for order_idx, _text, _is_opener, tags in env_frags:
            for tag in tags:
                latest_by_tag[tag] = order_idx
        key_ids = {env_frags[0][0], *latest_by_tag.values()}
        key_frags = [(order_idx, text) for order_idx, text, _, _ in env_frags if order_idx in key_ids]
        extra_env = [(order_idx, text) for order_idx, text, _, _ in env_frags if order_idx not in key_ids]
        for order_idx, piece in _fit_key_env_fragments(key_frags, max_bytes):
            selected[order_idx] = piece

        def _try_add(order_idx: int, text: str) -> None:
            if order_idx in selected:
                return
            used = sum(len(t.encode("utf-8")) for t in selected.values()) + max(0, len(selected) - 1)
            add = len(text.encode("utf-8")) + (1 if selected else 0)
            if used + add <= max_bytes:
                selected[order_idx] = text

        for order_idx, text in extra_env:
            _try_add(order_idx, text)
        for order_idx, text, is_opener, _ in frags:
            if is_opener:
                _try_add(order_idx, text)
    else:
        opener_frags = [(order_idx, text) for order_idx, text, is_opener, _ in frags if is_opener]
        candidates = opener_frags or [(order_idx, text) for order_idx, text, _, _ in frags]
        used = 0
        for order_idx, text in candidates:
            size = len(text.encode("utf-8"))
            sep = 1 if selected else 0
            if used + sep + size <= max_bytes:
                selected[order_idx] = text
                used += sep + size
            elif not selected:
                if clipped := _truncate_utf8_bytes(text, max_bytes):
                    selected[order_idx] = clipped
                break

    if not selected:
        return None
    joined = " ".join(text for _, text in sorted(selected.items()))
    return _truncate_utf8_bytes(joined, max_bytes) or None


def _resolve_prior_environment_context(
    snapshot: IllustrationSourceSnapshot,
    entry: SectionManifestEntry,
    section_id: str,
    scene_id: str,
    *,
    local_context_blocks: Sequence[str] = (),
    section_blocks: Sequence[Any] = (),
    block_order_by_id: Mapping[str, int] | None = None,
    action_block_idx: int | None = None,
    max_bytes: int = _MAX_PRIOR_ENVIRONMENT_CONTEXT_BYTES,
) -> str | None:
    """Resolve bounded, location- and time-safe `prior_environment_context` (`<= 450` B)."""
    scene_index: int | None = None
    for idx, scene in enumerate(entry.scenes):
        if scene.id == scene_id or f"{section_id}:scene:{idx}" == scene_id:
            scene_index = idx
            break
    if scene_index is None:
        return None

    current_scene = entry.scenes[scene_index]
    current_location = " ".join(str(current_scene.location or "").split()).strip()
    current_summary = " ".join(str(current_scene.summary or "").split()).strip()
    if not current_location:
        return None

    current_opening = _scene_opening_blocks(
        current_scene, section_blocks, block_order_by_id, before_block_idx=action_block_idx,
    )
    if (
        _has_time_shift_or_waking_marker(current_summary)
        or any(_has_time_shift_or_waking_marker(blk) for blk in local_context_blocks)
        or any(_has_time_shift_or_waking_marker(blk) for blk in current_opening)
    ):
        return None

    exclude_frags = frozenset(
        piece.rstrip(".;!?… ").casefold()
        for piece in _split_environment_fragments(current_summary)
        if piece.rstrip(".;!?… ")
    )

    if scene_index == 0:
        prev_entry = _previous_content_entry(snapshot, entry)
        if prev_entry is None or not prev_entry.scenes:
            return None
        prev_scene = prev_entry.scenes[-1]
        if not _locations_match(prev_scene.location, current_location):
            return None
        return _pack_prior_environment_context(
            [(True, prev_scene.summary)],
            exclude_fragments=exclude_frags,
            max_bytes=max_bytes,
        )

    def _scene_starts_new_time(scene: Any) -> bool:
        if _has_time_shift_or_waking_marker(scene.summary):
            return True
        opening = _scene_opening_blocks(scene, section_blocks, block_order_by_id)
        return any(_has_time_shift_or_waking_marker(blk) for blk in opening)

    start = scene_index
    for idx in range(scene_index - 1, -1, -1):
        candidate_scene = entry.scenes[idx]
        if not _locations_match(candidate_scene.location, current_location):
            break
        start = idx
        if _scene_starts_new_time(candidate_scene):
            break

    if start == scene_index:
        return None

    sources: list[tuple[bool, str]] = []
    if start == 0 and not _scene_starts_new_time(entry.scenes[0]):
        prev_entry = _previous_content_entry(snapshot, entry)
        if (
            prev_entry is not None
            and prev_entry.scenes
            and _locations_match(prev_entry.scenes[-1].location, current_location)
        ):
            sources.append((True, prev_entry.scenes[-1].summary))
    for idx in range(start, scene_index):
        sources.append((idx == start, entry.scenes[idx].summary))
    return _pack_prior_environment_context(
        sources,
        exclude_fragments=exclude_frags,
        max_bytes=max_bytes,
    )


def _display_name_ru_at_position(
    entity: Mapping[str, Any],
    event_position_key: str,
    display_name_en: str,
) -> str:
    """Return spoiler-free localized Russian display name for `display_name_en`."""
    _ = event_position_key
    alias_tr = entity.get("alias_translations_ru")
    if isinstance(alias_tr, Mapping):
        direct = alias_tr.get(display_name_en)
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
        target_key = glossary_key(display_name_en)
        if target_key:
            for alias_name, tr in alias_tr.items():
                if (
                    isinstance(alias_name, str)
                    and isinstance(tr, str)
                    and tr.strip()
                    and glossary_key(alias_name) == target_key
                ):
                    return tr.strip()
    canonical = str(entity.get("canonical_name") or "").strip()
    canonical_tr = entity.get("glossary_translation_ru")
    if (
        canonical
        and isinstance(canonical_tr, str)
        and canonical_tr.strip()
        and (
            display_name_en == canonical
            or (
                glossary_key(display_name_en)
                and glossary_key(display_name_en) == glossary_key(canonical)
            )
        )
    ):
        return canonical_tr.strip()
    return display_name_en


def _entity_names(entity: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    raw_canonical = entity.get("canonical_name")
    if raw_canonical is not None and str(raw_canonical).strip():
        names.append(str(raw_canonical).strip())
    raw_aliases = entity.get("aliases", ())
    if isinstance(raw_aliases, Iterable) and not isinstance(raw_aliases, (str, bytes)):
        for alias in raw_aliases:
            if alias is not None and str(alias).strip():
                names.append(str(alias).strip())
    raw_tr = entity.get("glossary_translation_ru")
    if isinstance(raw_tr, str) and raw_tr.strip():
        names.append(raw_tr.strip())
    raw_alias_tr = entity.get("alias_translations_ru")
    if isinstance(raw_alias_tr, Mapping):
        for tr in raw_alias_tr.values():
            if isinstance(tr, str) and tr.strip():
                names.append(tr.strip())
    return list(dict.fromkeys(names))


def _dedupe_texts(items: Iterable[str]) -> tuple[str, ...]:
    """Deduplicate strings by whitespace/punctuation-insensitive casefolded key preserving order."""
    return dedupe_texts(items)


def _dedupe_semicolon_parts(items: Iterable[str]) -> list[str]:
    """Split semicolon-delimited fragments and deduplicate by normalized key preserving order."""
    parts: list[str] = []
    for item in items:
        for piece in str(item).split(";"):
            cleaned = " ".join(piece.split()).strip().rstrip(".;").strip()
            if cleaned:
                parts.append(cleaned)
    return list(_dedupe_texts(parts))


def _materialize_appearances_for_prompt(
    base_chars: Sequence[IllustrationAppearance],
    base_locs: Sequence[IllustrationAppearance],
    design_traits_by_key: Mapping[str, Mapping[str, Any]] | None,
    used_design_keys: Sequence[str],
    base_fallback_entity_ids: Sequence[str] = (),
) -> tuple[tuple[IllustrationAppearance, ...], tuple[IllustrationAppearance, ...]]:
    """Materialize final appearances strictly from `used_design_keys` (with legacy summary fallback)."""
    if design_traits_by_key is None:
        return tuple(base_chars), tuple(base_locs)

    fallback_eids = {str(eid) for eid in base_fallback_entity_ids}
    traits_by_entity: dict[str, list[Mapping[str, Any]]] = {}
    for key in dict.fromkeys(str(k) for k in used_design_keys):
        trait_info = design_traits_by_key.get(key)
        if not isinstance(trait_info, Mapping):
            continue
        eid = str(trait_info.get("entity_id", ""))
        if eid:
            traits_by_entity.setdefault(eid, []).append(trait_info)

    def _materialize_one(app: IllustrationAppearance) -> IllustrationAppearance:
        selected = traits_by_entity.get(app.entity_id, [])
        if not selected:
            clean_ru = "; ".join(_dedupe_semicolon_parts([app.description_ru]))
            clean_en = "; ".join(_dedupe_semicolon_parts([app.description_en]))
            return IllustrationAppearance(
                entity_id=app.entity_id,
                name_ru=app.name_ru,
                description_ru=clean_ru or app.description_ru.strip().rstrip(".;").strip(),
                description_en=clean_en or app.description_en.strip().rstrip(".;").strip(),
                fact_ids=app.fact_ids,
                assumptions_ru=filter_non_assumption_placeholders(app.assumptions_ru),
                name_en=app.name_en,
            )
        is_fallback = app.entity_id in fallback_eids
        ru_parts: list[str] = (
            [] if is_fallback else ([app.description_ru] if app.description_ru.strip() else [])
        )
        en_parts: list[str] = (
            [] if is_fallback else ([app.description_en] if app.description_en.strip() else [])
        )
        assumps: list[str] = list(app.assumptions_ru)
        for t in selected:
            d_ru = str(t.get("description_ru", "")).strip().rstrip(".;").strip()
            d_en = str(t.get("description_en", "")).strip().rstrip(".;").strip()
            a_ru = str(t.get("assumption_ru", "")).strip()
            if d_ru:
                ru_parts.append(d_ru)
            if d_en:
                en_parts.append(d_en)
            if a_ru:
                assumps.append(a_ru)
        desc_ru_clean = _dedupe_semicolon_parts(ru_parts)
        desc_en_clean = _dedupe_semicolon_parts(en_parts)
        return IllustrationAppearance(
            entity_id=app.entity_id,
            name_ru=app.name_ru,
            description_ru="; ".join(desc_ru_clean)
            or app.description_ru.strip().rstrip(".;").strip(),
            description_en="; ".join(desc_en_clean)
            or app.description_en.strip().rstrip(".;").strip(),
            fact_ids=app.fact_ids,
            assumptions_ru=filter_non_assumption_placeholders(assumps),
            name_en=app.name_en,
        )

    return (
        tuple(_materialize_one(c) for c in base_chars),
        tuple(_materialize_one(loc) for loc in base_locs),
    )


def _load_all_registry_items(
    tx: UnitOfWork,
    generation_id: str,
    *,
    entity_id: str | None = None,
    kind: IllustrationRegistryKind | None = None,
    max_position_key: str | None = None,
    include_back_applicable: bool = False,
) -> tuple[RegistryItem, ...]:
    items: list[RegistryItem] = []
    offset = 0
    while True:
        page, total = tx.illustrations.query_registry_items(
            generation_id,
            entity_id=entity_id,
            kind=kind,
            max_position_key=max_position_key,
            include_back_applicable=include_back_applicable,
            offset=offset,
            limit=200,
        )
        items.extend(page)
        offset += len(page)
        if offset >= total or not page:
            break
    return tuple(items)


def _has_confirmed_clothing_duration(fact: Mapping[str, Any]) -> bool:
    version = fact.get("extract_rules_version")
    return type(version) is int and version >= _CLOTHING_EXTRACT_RULES_VERSION


def _can_reuse_render_scope_payload(
    stage: IllustrationScopeStage,
    policy: IllustrationPolicy,
    reusable: IllustrationScope,
    *,
    target_summary: Mapping[str, Any] | None = None,
) -> bool:
    if reusable.payload is None or reusable.output_sha256 is None:
        return False
    if (
        stage is IllustrationScopeStage.PROMPT
        and policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
    ):
        comp = reusable.payload.get("scene_composition_en")
        if not isinstance(comp, str) or not comp.strip():
            return False
        if find_disallowed_appearance_in_composition(comp) is not None:
            return False
        night_summary = target_summary or reusable.summary
        if (
            _summary_is_confirmed_night(night_summary)
            and find_daylight_contradiction_in_night_scene(comp) is not None
        ):
            return False
        if "caption_en" not in reusable.payload:
            return target_summary is None
        raw_caption = reusable.payload.get("caption_en")
        if not isinstance(raw_caption, str):
            return False
        summary_for_check = target_summary if target_summary is not None else reusable.summary
        if (
            _validate_caption_en(
                raw_caption,
                forbidden_caption_names=_summary_forbidden_caption_names(summary_for_check),
                participant_proper_names=_summary_caption_participant_names(summary_for_check),
            )
            is not None
        ):
            return False
    return True


def _recompose_anchored_prompt_payload(
    payload: Mapping[str, Any],
    characters: Sequence[IllustrationAppearance | Mapping[str, Any]],
    style: str,
) -> tuple[dict[str, Any], str]:
    rebuilt = thaw(payload)
    composition = rebuilt.get("scene_composition_en")
    if isinstance(composition, str) and composition.strip():
        rebuilt["prompt_en"] = compose_monochrome_prompt(
            composition, characters, style, verbatim_appearances=True,
        )
    return rebuilt, canonical_sha(rebuilt)


def _form_class_forbidden_names(entity: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    names = _entity_names(entity)
    participant = entity.get("participant_name")
    if isinstance(participant, str) and (clean := participant.strip()) and clean not in names:
        names.append(clean)
    proper_names = [n for n in names if not _is_anonymous_person_descriptor(n)]
    cap_tokens = tuple(
        sorted(
            {
                tok
                for name in proper_names
                for tok in re.findall(r"[^\W\d_]+", name)
                if len(tok) >= 3 and tok[0].isupper() and _card_forbidden_names((tok,))
            }
        )
    )
    return _card_forbidden_names(proper_names), cap_tokens


def _sanitize_form_class_en(
    raw_form_class: Any,
    forbidden: tuple[tuple[str, ...], tuple[str, ...]],
    *,
    is_monochrome: bool,
) -> str | None:
    if not isinstance(raw_form_class, str):
        return None
    cleaned = " ".join(raw_form_class.split()).strip()
    forbidden_names, cap_tokens = forbidden
    if not cleaned or has_cyrillic(cleaned):
        return None
    if forbidden_names and _contains_entity_name(cleaned, forbidden_names):
        return None
    if any(re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", cleaned) for tok in cap_tokens):
        return None
    if is_monochrome:
        cleaned = monochrome_fact_description(cleaned).strip()
        if not cleaned or find_monochrome_color_word(cleaned, allowed_names=(), strict_palette=False):
            return None
    return cleaned


def _resolve_anchored_appearance(
    tx: UnitOfWork,
    generation_id: str,
    entity: Mapping[str, Any],
    card: SelectedMomentCard,
    scene_start: str,
    registry: dict[str, dict[str, Any]],
    *,
    style: str = ILLUSTRATION_STYLE_MONOCHROME_INK,
) -> IllustrationAppearance:
    entity_id = str(entity["entity_id"])
    position = card.event_position_key
    is_monochrome = style == ILLUSTRATION_STYLE_MONOCHROME_INK
    forbidden_names = _form_class_forbidden_names(entity)
    forms = [
        FormEvidence(
            f["form_key"],
            f["family"],
            f["age_band"],
            f["known_at_position_key"],
            form_class_en=_sanitize_form_class_en(
                f.get("form_class_en"), forbidden_names, is_monochrome=is_monochrome,
            ),
            delta_years=raw_delta if type(raw_delta := f.get("delta_years")) is int else None,
        )
        for f in entity["forms"]
    ]
    cards = [
        CharacterCard(
            FormEvidence(
                p["form_key"],
                p["family"],
                p["age_band"],
                p["design_cutoff_position_key"],
                form_class_en=_sanitize_form_class_en(
                    p.get("form_class_en"), forbidden_names, is_monochrome=is_monochrome,
                ),
            ),
            tuple(VisualPart(
                tuple(part["slots"]), part["description_en"], part["origin"],
                tuple(part["fact_ids"]), part["assumption_ru"],
            ) for part in p["parts"]),
        )
        for item in _load_all_registry_items(
            tx, generation_id, kind=IllustrationRegistryKind.DESIGN,
            entity_id=entity_id, max_position_key=position,
        )
        if (p := item.raw_payload()).get("schema_version") == 2
    ]
    card_fact_keys = {
        part.fact_ids
        for card_item in cards
        for part in card_item.parts
        if part.fact_ids
    }
    event_section_order = _parse_section_order(position)
    facts = []
    for item in _load_all_registry_items(
        tx, generation_id, kind=IllustrationRegistryKind.FACT,
        entity_id=entity_id, max_position_key=position,
    ):
        fact = item.raw_payload()
        if fact.get("schema_version") != 2 or not fact["slots"]:
            continue
        temporal_scope = fact["temporal_scope"]
        slots = fact["slots"]
        raw_desc_en = str(fact.get("description_en") or "")
        scene_only = temporal_scope == "episodic" or (
            temporal_scope == "state_change"
            and (
                bool(_TRANSIENT_STATE_CHANGE_SLOTS.intersection(slots))
                or (
                    bool(_CLOTHING_STATE_CHANGE_SLOTS.intersection(slots))
                    and not _has_confirmed_clothing_duration(fact)
                )
                or (
                    "footwear" in slots
                    and is_underfootwear_only(raw_desc_en)
                )
            )
        )
        if scene_only and item.position_key < scene_start:
            continue
        if (
            temporal_scope != "permanent"
            and "headwear" in slots
            and event_section_order is not None
            and (item_section_order := _parse_section_order(item.position_key)) is not None
            and item_section_order != event_section_order
        ):
            continue
        operation: FactOperation = "clear" if fact.get("operation") == "clear" else "set"
        desc_en = (
            ""
            if operation == "clear"
            else (monochrome_fact_description(raw_desc_en) if is_monochrome else raw_desc_en)
        )
        if not desc_en and (item.item_key,) not in card_fact_keys and operation != "clear":
            continue
        registry[item.item_key] = fact
        facts.append((
            item.position_key, fact["form_key"],
            VisualPart(
                tuple(slots),
                desc_en,
                "source_fact",
                (item.item_key,),
                temporal_scope=temporal_scope,
                operation=operation,
            ),
        ))
    resolved = resolve_character_appearance(forms, cards, facts, event_position=position)
    description = resolved.visual_anchor_en
    if not description or has_cyrillic(description) or (
        is_monochrome
        and find_monochrome_color_word(
            description, allowed_names=(), strict_palette=False,
        )
    ):
        raise IllustrationValidationError(
            IllustrationReasonCode.APPEARANCE_UNRESOLVED,
            "нет применимого монохромного описания"
            if is_monochrome
            else "нет применимого описания образа",
        )
    name = _display_name_at_position(entity, position)
    name_ru = _display_name_ru_at_position(entity, position, name)
    parts = tuple(
        IllustrationAppearancePart(
            slots=part.slots,
            description_en=part.description_en,
            origin=part.origin,
            fact_ids=part.fact_ids,
            assumption_ru=part.assumption_ru,
            sources=tuple(
                IllustrationVisualPartSource.from_dict({**fact, "fact_id": fid})
                if (fact := registry.get(fid)) is not None
                else IllustrationVisualPartSource(fact_id=fid)
                for fid in part.fact_ids
            ),
        )
        for part in resolved.parts
    )
    return IllustrationAppearance(
        entity_id,
        name_ru,
        name_ru,
        description,
        tuple(dict.fromkeys(fid for part in resolved.parts for fid in part.fact_ids)),
        dedupe_texts(part.assumption_ru for part in resolved.parts if part.assumption_ru),
        entity["participant_name"],
        form_key=resolved.form_key,
        form_label=resolved.form_label,
        visual_anchor_en=description,
        parts=parts,
    )


def _resolve_entity_name(
    name: str,
    *,
    expected_kind: str,
    entities: Sequence[Mapping[str, Any]],
) -> tuple[str, Mapping[str, Any] | None]:
    """Resolve a participant/location name against registry entities without guessing.

    Two-pass deterministic matching via `normalize_name_token`:
      1. Match `canonical_name` first; if unique -> resolved, if >=2 -> ambiguous.
      2. Only if Pass 1 had 0 matches, match `aliases`; if unique -> resolved, if >=2 -> ambiguous.

    Returns:
      - `("resolved", entity_payload)` when uniquely matched
      - `("ambiguous", None)` when 2+ distinct entities match (never merged or guessed!)
      - `("unmatched", None)` when no entity in the registry matches
    """
    cleaned_name = re.sub(r"\s*\(aliases:.*\)$", "", name, flags=re.IGNORECASE).strip()
    norm = normalize_name_token(cleaned_name)
    if not norm:
        return "unmatched", None

    canonical_matches: list[Mapping[str, Any]] = []
    for ent in entities:
        if str(ent.get("entity_kind", "")) != expected_kind:
            continue
        canonical = str(ent.get("canonical_name", ""))
        if canonical and normalize_name_token(canonical) == norm:
            canonical_matches.append(ent)
    if len(canonical_matches) == 1:
        return "resolved", canonical_matches[0]
    if len(canonical_matches) > 1:
        return "ambiguous", None

    alias_matches: list[Mapping[str, Any]] = []
    for ent in entities:
        if str(ent.get("entity_kind", "")) != expected_kind:
            continue
        aliases = [str(a) for a in ent.get("aliases", ()) if a is not None]
        if any(a and normalize_name_token(a) == norm for a in aliases):
            alias_matches.append(ent)
    if len(alias_matches) == 1:
        return "resolved", alias_matches[0]
    if len(alias_matches) > 1:
        return "ambiguous", None
    return "unmatched", None


def resolve_moments_with_shortlist_fallback(
    selected: SelectedMoments,
    *,
    entities: Sequence[Mapping[str, Any]],
) -> tuple[tuple[tuple[SelectedMomentCard, tuple[Mapping[str, Any], ...], tuple[Mapping[str, Any], ...]], ...], str | None]:
    """Bind winner moments to registry entities; fall back to LIFO shortlist on ambiguous identity.

    - If any key participant or location on a winner has an ambiguous (multi-entity) identity,
      never guess or merge; promote the next resolvable, diversity-compatible runner-up from the
      retained LIFO `shortlist` (using its `significance_ru` as `reason_ru`).
    - If shortlist is exhausted, drop the unresolvable moment (or return 0 with `zero_reason_ru`).
    """
    available_shortlist = list(selected.shortlist)
    accepted_cards: list[SelectedMomentCard] = []
    accepted_bound: list[tuple[SelectedMomentCard, tuple[Mapping[str, Any], ...], tuple[Mapping[str, Any], ...]]] = []
    rejected_ids: set[str] = set()

    def _try_bind(
        card: SelectedMomentCard,
    ) -> tuple[bool, tuple[Mapping[str, Any], ...], tuple[Mapping[str, Any], ...]]:
        chars: list[Mapping[str, Any]] = []
        locs: list[Mapping[str, Any]] = []
        seen_c: set[str] = set()
        seen_l: set[str] = set()
        for pname in card.participant_names:
            status, ent = _resolve_entity_name(pname, expected_kind="person", entities=entities)
            if status == "ambiguous":
                return False, (), ()
            if status == "resolved" and ent is not None:
                eid = str(ent["entity_id"])
                if eid not in seen_c:
                    seen_c.add(eid)
                    chars.append(ent)
        for lname in card.location_names:
            status, ent = _resolve_entity_name(lname, expected_kind="location", entities=entities)
            if status == "ambiguous":
                return False, (), ()
            if status == "resolved" and ent is not None:
                eid = str(ent["entity_id"])
                if eid not in seen_l:
                    seen_l.add(eid)
                    locs.append(ent)
        return True, tuple(chars), tuple(locs)

    for winner in selected.winners:
        ok, chars, locs = _try_bind(winner)
        if ok:
            accepted_cards.append(winner)
            accepted_bound.append((winner, chars, locs))
            continue

        # Key identity is ambiguous -> reject winner and seek diversity-compatible replacement from LIFO shortlist!
        rejected_ids.add(winner.candidate_id)
        for idx, runner in enumerate(list(available_shortlist)):
            if runner.candidate_id in rejected_ids or any(
                runner.candidate_id == w.candidate_id for w in accepted_cards
            ):
                continue
            if any(moments_conflict_diversity(runner, existing) for existing in accepted_cards):
                continue
            r_ok, r_chars, r_locs = _try_bind(runner)
            if not r_ok:
                rejected_ids.add(runner.candidate_id)
                continue
            promoted = replace(runner, reason_ru=runner.significance_ru)
            accepted_cards.append(promoted)
            accepted_bound.append((promoted, r_chars, r_locs))
            available_shortlist.pop(idx)
            break

    accepted_bound.sort(key=lambda item: (item[0].event_position_key, item[0].candidate_id))
    if not accepted_bound:
        zero_reason = (selected.zero_reason_ru or "").strip() or _DEFAULT_ZERO_UNRESOLVED_RU
        return (), zero_reason
    return tuple(accepted_bound), None


def _build_fact_scope_spec(
    *,
    section_id: str,
    section_order: int,
    section_title: str,
    scope_key: str,
    moment_card: SelectedMomentCard,
    entity: Mapping[str, Any],
    facts_page: Sequence[Mapping[str, Any]],
    page_index: int,
    total_pages: int,
    running_summary_ru: str,
    running_summary_en: str,
    running_applicable_ids: Sequence[str],
    is_consolidation: bool,
    max_applicable_fact_ids: int = _MAX_APPLICABLE_FACTS,
    glossary_terms_ru: Mapping[str, str] | None = None,
    revision: IllustrationSettingsRevision,
    route_id: str,
    reusable: IllustrationScope | None = None,
) -> IllustrationScopeSpec:
    policy = revision.settings.policy
    compact_facts = [
        {
            "fact_id": str(f["fact_id"]),
            "temporal_scope": str(f["temporal_scope"]),
            "position_key": str(f["position_key"]),
            "is_back_applicable": bool(f.get("is_back_applicable", False)),
            "description_ru": (
                str(f["description_ru"])[:80] if is_consolidation else str(f["description_ru"])
            ),
            "description_en": (
                str(f["description_en"])[:80] if is_consolidation else str(f["description_en"])
            ),
        }
        for f in facts_page
    ]
    event_pos = max(
        (a.position_key for a in moment_card.anchors),
        default=moment_card.event_position_key,
    )
    display_name = _display_name_at_position(entity, event_pos)
    request_input: dict[str, Any] = {
        "event_id": moment_card.candidate_id,
        "event_position_key": moment_card.event_position_key,
        "event_ru": moment_card.event_ru,
        "entity_id": str(entity["entity_id"]),
        "entity_name": display_name,
        "entity_kind": str(entity["entity_kind"]),
        "style": revision.settings.style,
        "page_index": page_index,
        "total_pages": total_pages,
        "is_consolidation": is_consolidation,
        "max_applicable_fact_ids": max_applicable_fact_ids,
        "running_summary_ru": running_summary_ru,
        "running_summary_en": running_summary_en,
        "facts": compact_facts,
    }
    if glossary_terms_ru:
        cleaned_gloss = {
            str(k): str(v)
            for k, v in glossary_terms_ru.items()
            if k is not None and str(k).strip() and v is not None and str(v).strip()
        }
        if cleaned_gloss:
            request_input["glossary_terms_ru"] = cleaned_gloss
    input_sha256 = canonical_sha(
        {
            "stage": IllustrationScopeStage.FACT_SCOPE.value,
            "request_input": request_input,
            "model_prompts": revision.settings.model_for_stage(IllustrationScopeStage.FACT_SCOPE),
            "route_id": route_id,
            "policy": policy.to_payload(),
        }
    )
    valid_ids = [str(f["fact_id"]) for f in facts_page]
    summary = {
        "depth": 0,
        "is_composite": len(facts_page) > 1 and not is_consolidation,
        "moment_id": moment_card.candidate_id,
        "entity_id": str(entity["entity_id"]),
        "entity_kind": str(entity["entity_kind"]),
        "entity_name": display_name,
        "entity_names": _entity_names(entity),
        "page_index": page_index,
        "total_pages": total_pages,
        "is_consolidation": is_consolidation,
        "max_applicable_fact_ids": max_applicable_fact_ids,
        "valid_fact_ids": valid_ids,
        "running_applicable_ids": list(running_applicable_ids),
        "ordered_block_ids": [a.block_id for a in moment_card.anchors],
        "request_input": request_input,
    }
    if reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None:
        return IllustrationScopeSpec(
            stage=IllustrationScopeStage.FACT_SCOPE,
            scope_key=scope_key,
            input_sha256=input_sha256,
            section_id=section_id,
            section_order=section_order,
            section_title=section_title,
            summary={**summary, "reused_from_scope_id": reusable.id},
            state=IllustrationScopeState.ACCEPTED,
            payload=reusable.payload,
            output_sha256=reusable.output_sha256,
        )
    return IllustrationScopeSpec(
        stage=IllustrationScopeStage.FACT_SCOPE,
        scope_key=scope_key,
        input_sha256=input_sha256,
        section_id=section_id,
        section_order=section_order,
        section_title=section_title,
        summary=summary,
        state=IllustrationScopeState.PENDING,
    )


def _build_prompt_scope_spec(
    *,
    section_id: str,
    section_order: int,
    section_title: str,
    scope_key: str,
    moment_card: SelectedMomentCard,
    characters: Sequence[IllustrationAppearance],
    locations: Sequence[IllustrationAppearance],
    allowed_fact_ids: Sequence[str],
    allowed_design_keys: Sequence[str],
    available_design_traits: Sequence[Mapping[str, Any]] = (),
    base_fallback_entity_ids: Sequence[str] = (),
    entity_names: Sequence[str] = (),
    scene_location_ru: str | None = None,
    scene_summary: str | None = None,
    prior_environment_context: str | None = None,
    is_confirmed_night: bool | None = None,
    anchor_quotes: Sequence[str] | None = None,
    local_context_blocks: Sequence[str] | None = None,
    glossary_terms_ru: Mapping[str, str] | None = None,
    caption_names: Mapping[str, str] | None = None,
    forbidden_caption_names: Sequence[str] = (),
    source_variant: str | None = None,
    revision: IllustrationSettingsRevision,
    route_id: str,
    reusable: IllustrationScope | None = None,
) -> IllustrationScopeSpec:
    policy = revision.settings.policy
    anchored = policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
    thawed_design_traits = [thaw(t) for t in available_design_traits]
    confirmed_night = (
        is_confirmed_night
        if is_confirmed_night is not None
        else _is_confirmed_night_scene(
            prior_environment_context=prior_environment_context,
            scene_summary=scene_summary,
        )
    )
    cleaned_forbidden_captions = list(
        _dedupe_forbidden_caption_names(
            forbidden_caption_names,
            allowed_caption_names=tuple(caption_names.values()) if caption_names else (),
        )
    )
    request_characters = (
        [
            {
                "entity_id": c.entity_id,
                "name_en": c.name_en,
                "description_en": c.description_en,
                **(
                    {"caption_name": cap_name}
                    if caption_names is not None
                    and (cap_name := str(caption_names.get(c.entity_id) or "").strip())
                    and not has_cyrillic(cap_name)
                    else {}
                ),
            }
            for c in characters
        ]
        if anchored
        else [c.to_dict() for c in characters]
    )
    request_input: dict[str, Any] = {
        "moment_id": moment_card.candidate_id,
        "scene_id": moment_card.scene_id,
        "title_ru": moment_card.title_ru,
        "event_ru": moment_card.event_ru,
        "reason_ru": moment_card.reason_ru,
        "style": revision.settings.style,
        "characters": request_characters,
        "locations": [loc.to_dict() for loc in locations],
        "allowed_fact_ids": list(allowed_fact_ids),
        "allowed_design_keys": list(allowed_design_keys),
        "available_design_traits": thawed_design_traits,
    }
    if source_variant is not None and (cleaned_variant := source_variant.strip().casefold()) in {"uk", "us"}:
        request_input["source_variant"] = cleaned_variant
    if not locations and scene_location_ru and scene_location_ru.strip():
        request_input["scene_location_ru"] = scene_location_ru.strip()[:240]
    if cleaned_forbidden_captions:
        request_input["forbidden_caption_names"] = cleaned_forbidden_captions
    else:
        if scene_summary and scene_summary.strip():
            request_input["scene_summary"] = scene_summary.strip()[:400]
        if prior_environment_context and prior_environment_context.strip():
            bounded_prior_env = _truncate_utf8_bytes(
                prior_environment_context, _MAX_PRIOR_ENVIRONMENT_CONTEXT_BYTES
            )
            if bounded_prior_env:
                request_input["prior_environment_context"] = bounded_prior_env
    raw_quotes = (
        [a.quote for a in moment_card.anchors if a.quote and a.quote.strip()]
        if anchor_quotes is None
        else [str(q) for q in anchor_quotes if q is not None and str(q).strip()]
    )
    cleaned_quotes = raw_quotes if anchored else [q.strip()[:240] for q in raw_quotes if q.strip()][:3]
    if cleaned_quotes:
        request_input["anchor_quotes"] = cleaned_quotes
    if local_context_blocks:
        cleaned_ctx = [
            cleaned
            for item in local_context_blocks
            if isinstance(item, str) and (cleaned := item.strip())
        ]
        if cleaned_ctx:
            request_input["local_context_blocks"] = cleaned_ctx
    if glossary_terms_ru:
        cleaned_gloss = {
            str(k): str(v)
            for k, v in glossary_terms_ru.items()
            if k is not None and str(k).strip() and v is not None and str(v).strip()
        }
        if cleaned_gloss:
            request_input["glossary_terms_ru"] = cleaned_gloss
    instructions_sha256 = canonical_sha(
        _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]
        if anchored
        else _STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]
    )
    input_sha256 = canonical_sha(
        {
            "stage": IllustrationScopeStage.PROMPT.value,
            "request_input": request_input,
            "model_prompts": revision.settings.model_for_stage(IllustrationScopeStage.PROMPT),
            "route_id": route_id,
            "style": revision.settings.style,
            "policy": policy.to_payload(),
            "instructions_sha256": instructions_sha256,
        }
    )
    summary = {
        "depth": 0,
        "is_composite": False,
        "moment_id": moment_card.candidate_id,
        "instructions_sha256": instructions_sha256,
        "moment_card": moment_card.to_dict(),
        "characters": [c.to_dict() for c in characters],
        "locations": [loc.to_dict() for loc in locations],
        "allowed_fact_ids": list(allowed_fact_ids),
        "allowed_design_keys": list(allowed_design_keys),
        "design_traits_by_key": {
            str(t["key"]): t for t in thawed_design_traits if t.get("key")
        },
        "base_fallback_entity_ids": list(dict.fromkeys(str(eid) for eid in base_fallback_entity_ids)),
        "entity_names": list(
            dict.fromkeys(str(n).strip() for n in entity_names if n is not None and str(n).strip())
        ),
        **(
            {"caption_names": dict(caption_names)}
            if caption_names
            else {}
        ),
        **(
            {"forbidden_caption_names": cleaned_forbidden_captions}
            if cleaned_forbidden_captions
            else {}
        ),
        "is_confirmed_night": confirmed_night,
        "ordered_block_ids": [a.block_id for a in moment_card.anchors],
        "request_input": request_input,
    }
    if reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None:
        reused_payload, reused_sha = (
            _recompose_anchored_prompt_payload(
                reusable.payload, summary["characters"], revision.settings.style,
            )
            if anchored
            else (reusable.payload, reusable.output_sha256)
        )
        return IllustrationScopeSpec(
            stage=IllustrationScopeStage.PROMPT,
            scope_key=scope_key,
            input_sha256=input_sha256,
            section_id=section_id,
            section_order=section_order,
            section_title=section_title,
            summary={**summary, "reused_from_scope_id": reusable.id},
            state=IllustrationScopeState.ACCEPTED,
            payload=reused_payload,
            output_sha256=reused_sha,
        )
    return IllustrationScopeSpec(
        stage=IllustrationScopeStage.PROMPT,
        scope_key=scope_key,
        input_sha256=input_sha256,
        section_id=section_id,
        section_order=section_order,
        section_title=section_title,
        summary=summary,
        state=IllustrationScopeState.PENDING,
    )


def _chapter_payload_has_anchored_parts(
    payload: Mapping[str, Any],
    *,
    entities_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    section_blocks: Sequence[Any] = (),
    block_order_by_id: Mapping[str, int] | None = None,
    section_order: int | None = None,
) -> bool:
    """Return True if cached anchored moments carry valid `parts` and valid `caption_en`."""
    raw_moments = payload.get("moments")
    if not isinstance(raw_moments, (list, tuple)):
        return True
    for moment in raw_moments:
        if not isinstance(moment, Mapping):
            continue
        raw_chars = moment.get("character_descriptions")
        if isinstance(raw_chars, (list, tuple)):
            for char in raw_chars:
                if isinstance(char, Mapping):
                    parts = char.get("parts")
                    if not isinstance(parts, (list, tuple)) or not parts:
                        return False
                    if any(
                        isinstance(part, Mapping)
                        and (
                            not str(part.get("description_en") or "").strip()
                            or (
                                part.get("origin") == "design_assumption"
                                and BASIC_CLOTHING_SLOTS.intersection(part.get("slots") or ())
                            )
                        )
                        for part in parts
                    ):
                        return False
        raw_caption = moment.get("caption_en")
        if not isinstance(raw_caption, str):
            return False
        participant_names: list[str] = []
        raw_forbidden: list[str] = []
        allowed_captions: list[str] = []
        event_pos: str | None = None
        if (
            entities_by_id
            and section_blocks
            and block_order_by_id is not None
            and section_order is not None
        ):
            raw_anchors = moment.get("anchors")
            if isinstance(raw_anchors, (list, tuple)):
                anchor_positions = [
                    format_position_key(section_order, block_order_by_id[bid], int(a["end"]))
                    for a in raw_anchors
                    if isinstance(a, Mapping)
                    and isinstance(bid := a.get("block_id"), str)
                    and bid in block_order_by_id
                    and isinstance(a.get("end"), int)
                ]
                if anchor_positions:
                    event_pos = max(anchor_positions)
        if isinstance(raw_chars, (list, tuple)):
            for char in raw_chars:
                if not isinstance(char, Mapping):
                    continue
                for key in ("caption_name", "name_en", "name_ru"):
                    if isinstance(val := char.get(key), str) and val.strip() and not has_cyrillic(val):
                        participant_names.append(val.strip())
                eid = str(char.get("entity_id") or "")
                ent = entities_by_id.get(eid) if entities_by_id else None
                if ent is not None:
                    participant_names.extend(_entity_proper_names(ent))
                    if event_pos is not None and block_order_by_id is not None:
                        cap_name, ent_forbidden = _caption_name_for_moment(
                            ent,
                            participant_name=str(char.get("name_en") or ""),
                            event_position_key=event_pos,
                            section_blocks=section_blocks,
                            block_order_by_id=block_order_by_id,
                        )
                        if cap_name:
                            allowed_captions.append(cap_name)
                            participant_names.append(cap_name)
                        raw_forbidden.extend(ent_forbidden)
        forbidden = _dedupe_forbidden_caption_names(
            raw_forbidden,
            allowed_caption_names=tuple(allowed_captions),
        )
        if (
            _validate_caption_en(
                raw_caption,
                forbidden_caption_names=forbidden,
                participant_proper_names=participant_names,
            )
            is not None
        ):
            return False
    return True


@dataclass(frozen=True, slots=True)
class _ValidationOutcome:
    ok: bool
    payload: Mapping[str, Any] | None = None
    reason_code: str = IllustrationReasonCode.MODEL_OUTPUT_INVALID.value
    repair_reason: str = ""


class IllustrationChapter:
    """Orchestrates chapter moment selection, chronological fact scoping, prompt rendering, and acceptance."""

    def __init__(
        self,
        unit_of_work: UnitOfWork,
        *,
        source: IllustrationSource,
        runtime: IllustrationRuntimePort,
        id_factory: Callable[[], str] | None = None,
        notify_work_available: Callable[[], None] | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self._uow = unit_of_work
        self._source = source
        self._runtime = runtime
        self._id_factory = id_factory or _default_id
        self._notify_work_available = notify_work_available
        self._retry_policy = retry_policy or RetryPolicy(max_attempts=3)
        self._sleep = sleep_fn or asyncio.sleep
        self._selection = IllustrationSelection(
            unit_of_work,
            source=source,
            runtime=runtime,
            id_factory=self._id_factory,
            notify_work_available=notify_work_available,
            retry_policy=self._retry_policy,
            sleep_fn=self._sleep,
            on_selection_ready=self._on_selection_ready,
        )

    @property
    def selection(self) -> IllustrationSelection:
        return self._selection

    def plan_chapter_scopes(
        self,
        tx: UnitOfWork,
        generation: IllustrationGeneration,
        snapshot: IllustrationSourceSnapshot,
        *,
        id_factory: Callable[[], str] | None = None,
    ) -> bool:
        """Plan `CHAPTER` scopes and start candidate extraction for requested chapters."""
        revision = tx.illustrations.get_settings(generation.book_id, generation.settings_id)
        if stop_unsupported_generation_in_tx(
            tx,
            generation,
            policy_version=revision.settings.policy.policy_version if revision is not None else None,
        ):
            return False
        factory = id_factory or self._id_factory
        if generation.registry_sha256 is None:
            return False
        if revision is None or not revision.settings.enabled:
            return False
        if not revision.settings.model_prompts:
            return False

        route_id = self._runtime.route_id()
        requested_set = set(generation.requested_sections)
        existing_chapters = {
            s.section_id: s
            for s in tx.illustrations.list_scopes(generation.id, stage=IllustrationScopeStage.CHAPTER)
            if s.section_id is not None
        }

        chapter_specs: list[IllustrationScopeSpec] = []
        reused_mirrors: list[tuple[str, str, Mapping[str, Any], str]] = []
        to_plan_sections: list[str] = []
        entities_by_id: dict[str, Mapping[str, Any]] | None = None
        sections_by_id: dict[str, Any] | None = None

        for entry in snapshot.entries:
            if entry.section_id in existing_chapters:
                ch_scope = existing_chapters[entry.section_id]
                if (
                    not entry.skipped
                    and entry.section_id in requested_set
                    and ch_scope.state is IllustrationScopeState.PENDING
                ):
                    to_plan_sections.append(entry.section_id)
                continue

            if entry.skipped:
                chapter_specs.append(
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.CHAPTER,
                        scope_key=f"chapter:{entry.section_id}",
                        input_sha256=canonical_sha(
                            {"section_id": entry.section_id, "skipped": True}
                        ),
                        section_id=entry.section_id,
                        section_order=entry.order,
                        section_title=entry.title,
                        state=IllustrationScopeState.SKIPPED,
                        reason_code=entry.skip_reason
                        or IllustrationReasonCode.NON_CONTENT_SECTION.value,
                        summary={"skipped": True},
                    )
                )
                continue

            if entry.section_id not in requested_set:
                continue

            anchored = (
                revision.settings.policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
            )
            stage_instructions = _V2_STAGE_INSTRUCTIONS if anchored else _STAGE_INSTRUCTIONS
            stage_instructions_sha256 = canonical_sha(
                {
                    IllustrationScopeStage.CANDIDATES.value: stage_instructions[
                        IllustrationScopeStage.CANDIDATES
                    ],
                    IllustrationScopeStage.PROMPT.value: stage_instructions[
                        IllustrationScopeStage.PROMPT
                    ],
                }
            )
            style_directive_sha256 = canonical_sha(
                style_directive_for(revision.settings.style)
            )
            prior_chapter_tail_sha256 = (
                _prior_chapter_tail_sha256(snapshot, entry) if anchored else None
            )
            chapter_fp = compute_chapter_fingerprint(
                entry,
                registry_sha256=generation.registry_sha256,
                policy_payload=revision.settings.policy.to_payload(),
                model_prompts=revision.settings.model_prompts,
                route_id=route_id,
                style=revision.settings.style,
                max_per_chapter=revision.settings.max_per_chapter,
                stage_models=revision.settings.stage_model_overrides(
                    frozenset(
                        {
                            IllustrationScopeStage.CANDIDATES,
                            IllustrationScopeStage.SELECTION,
                            IllustrationScopeStage.PROMPT,
                        }
                    )
                ),
                appearance_rules_version=APPEARANCE_RULES_VERSION if anchored else None,
                prior_chapter_tail_sha256=prior_chapter_tail_sha256,
                style_directive_sha256=style_directive_sha256,
                stage_instructions_sha256=stage_instructions_sha256,
            )
            reusable = tx.illustrations.find_reusable_scope(
                generation.book_id,
                stage=IllustrationScopeStage.CHAPTER,
                input_sha256=chapter_fp,
            )
            reusable_valid = (
                reusable is not None
                and reusable.payload is not None
                and reusable.output_sha256 is not None
            )
            if reusable_valid and anchored:
                assert reusable is not None and reusable.payload is not None
                if entities_by_id is None:
                    entities_by_id = {
                        str(item.raw_payload().get("entity_id") or item.item_key): item.raw_payload()
                        for item in _load_all_registry_items(
                            tx, generation.id, kind=IllustrationRegistryKind.ENTITY
                        )
                    }
                if sections_by_id is None:
                    doc = tx.documents.get(generation.book_id)
                    sections_by_id = (
                        {sec.id: sec for sec in doc.ordered_sections}
                        if doc is not None
                        else {}
                    )
                sec_obj = sections_by_id.get(entry.section_id)
                sec_blocks = textual_blocks(sec_obj) if sec_obj is not None else ()
                blk_order = {b.id: idx for idx, b in enumerate(sec_blocks)}
                reusable_valid = _chapter_payload_has_anchored_parts(
                    reusable.payload,
                    entities_by_id=entities_by_id,
                    section_blocks=sec_blocks,
                    block_order_by_id=blk_order,
                    section_order=entry.order,
                )
            if reusable_valid:
                assert (
                    reusable is not None
                    and reusable.payload is not None
                    and reusable.output_sha256 is not None
                )
                chapter_specs.append(
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.CHAPTER,
                        scope_key=f"chapter:{entry.section_id}",
                        input_sha256=chapter_fp,
                        section_id=entry.section_id,
                        section_order=entry.order,
                        section_title=entry.title,
                        state=IllustrationScopeState.PENDING,
                        summary={"reusable_scope_id": reusable.id},
                    )
                )
                reused_mirrors.append(
                    (entry.section_id, chapter_fp, reusable.payload, reusable.output_sha256)
                )
            else:
                chapter_specs.append(
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.CHAPTER,
                        scope_key=f"chapter:{entry.section_id}",
                        input_sha256=chapter_fp,
                        section_id=entry.section_id,
                        section_order=entry.order,
                        section_title=entry.title,
                        state=IllustrationScopeState.PENDING,
                        summary={},
                    )
                )
                to_plan_sections.append(entry.section_id)

        if chapter_specs:
            tx.illustrations.upsert_scopes(generation.id, chapter_specs)

        # Accept reused chapters atomically with fresh pass_mirror for this generation!
        if reused_mirrors:
            chapters_by_sec = {
                s.section_id: s
                for s in tx.illustrations.list_scopes(
                    generation.id, stage=IllustrationScopeStage.CHAPTER
                )
                if s.section_id is not None
            }
            for sec_id, fp, reused_payload, reused_out_sha in reused_mirrors:
                ch_scope = chapters_by_sec.get(sec_id)
                if ch_scope is None:
                    continue
                plan = ChapterIllustrationPlan.from_dict(
                    {**thaw(reused_payload), "generation_id": generation.id}
                )
                mirror_payload = encode_illustration_pass(plan)
                mirror = (
                    AnalysisPassResult(
                        id=factory(),
                        book_id=generation.book_id,
                        section_id=sec_id,
                        pass_kind=AnalysisPassKind.ILLUSTRATION_PREP,
                        scope_key=generation.id,
                        input_sha256=fp,
                        output_sha256=canonical_sha(mirror_payload),
                        conditions_id=snapshot.conditions_id,
                        attempt_id=None,
                        payload=mirror_payload,
                    )
                    if snapshot.conditions_id is not None
                    else None
                )
                tx.illustrations.accept_scope(
                    ch_scope.id,
                    attempt_id=None,
                    expected_input_sha256=fp,
                    payload=plan.to_dict(),
                    output_sha256=reused_out_sha,
                    summary={"moment_count": len(plan.moments), "reused": True},
                    pass_mirror=mirror,
                )

        dispatched = False
        for sec_id in to_plan_sections:
            _, sec_dispatched = self._selection.plan_scopes_in_tx(
                tx, generation, revision, snapshot, sec_id, id_factory=factory
            )
            if sec_dispatched:
                dispatched = True

        self._maybe_mark_generation_ready(tx, generation)
        finalize_generation_state_in_tx(tx, generation.book_id, generation.id)
        return dispatched

    async def run_task(self, task: ProcessingTask) -> None:
        """Execute one `PREPARE_CHAPTER_ILLUSTRATIONS` scope task (`CANDIDATES`/`SELECTION`/`FACT_SCOPE`/`PROMPT`)."""
        scope_id = task.scope_id
        if not scope_id:
            return
        with self._uow.transaction() as tx:
            scope = tx.illustrations.get_scope(scope_id)
        if scope is None:
            return
        if scope.stage in {IllustrationScopeStage.CANDIDATES, IllustrationScopeStage.SELECTION}:
            await self._selection.run_task(task)
            return
        if scope.stage in {IllustrationScopeStage.FACT_SCOPE, IllustrationScopeStage.PROMPT}:
            await self._run_render_scope_task(task)
            return

    def _on_selection_ready(
        self,
        tx: UnitOfWork,
        generation: IllustrationGeneration,
        revision: IllustrationSettingsRevision,
        snapshot: IllustrationSourceSnapshot,
        section_id: str,
    ) -> bool:
        """Triggered inside TX3 when `ALG-03` finalizes `SelectedMoments` for `section_id`."""
        return self._advance_chapter_rendering(
            tx, generation, revision, snapshot, section_id, id_factory=self._id_factory
        )

    def _advance_chapter_rendering(
        self,
        tx: UnitOfWork,
        generation: IllustrationGeneration,
        revision: IllustrationSettingsRevision,
        snapshot: IllustrationSourceSnapshot,
        section_id: str,
        *,
        id_factory: Callable[[], str],
    ) -> bool:
        """Advance `SelectedMoments -> FACT_SCOPE (chronological folding) -> PROMPT -> CHAPTER`."""
        chapter_scopes = tx.illustrations.list_scopes(
            generation.id, stage=IllustrationScopeStage.CHAPTER, section_id=section_id
        )
        if not chapter_scopes:
            return False
        chapter_scope = chapter_scopes[0]
        if chapter_scope.state is IllustrationScopeState.ACCEPTED:
            self._maybe_mark_generation_ready(tx, generation)
            return False

        entry = next((e for e in snapshot.entries if e.section_id == section_id), None)
        if entry is None or entry.skipped:
            return False
        document = tx.documents.get(generation.book_id)
        if document is None:
            return False
        section = next((s for s in document.ordered_sections if s.id == section_id), None)
        if section is None:
            return False

        try:
            selected = self._selection.selected_moments_in_tx(tx, generation.id, section_id)
        except IllustrationError:
            return False
        entity_items = _load_all_registry_items(
            tx, generation.id, kind=IllustrationRegistryKind.ENTITY
        )
        entities = [item.raw_payload() for item in entity_items]
        policy = revision.settings.policy
        anchored = policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
        if anchored:
            return self._advance_anchored_chapter_rendering(
                tx, generation, revision, snapshot, section_id,
                chapter_scope=chapter_scope, entry=entry, section=section,
                selected=selected, entities=entities, id_factory=id_factory,
                document=document,
            )
        bound_moments, zero_reason = resolve_moments_with_shortlist_fallback(selected, entities=entities)

        if not bound_moments:
            plan = ChapterIllustrationPlan(
                section_id=section_id,
                generation_id=generation.id,
                style=revision.settings.style,
                moments=(),
                zero_reason_ru=zero_reason or _DEFAULT_ZERO_UNRESOLVED_RU,
            )
            self._accept_chapter_plan(
                tx, generation, snapshot, chapter_scope, plan, id_factory=id_factory
            )
            return False

        # Step 1: Resolve appearances before requesting the composition.
        sizer = self._runtime.sizer_for(
            revision,
            LLMCallStage.ILLUSTRATION_CHAPTER,
            scope_stage=IllustrationScopeStage.FACT_SCOPE,
        )
        prompt_sizer = self._runtime.sizer_for(
            revision,
            LLMCallStage.ILLUSTRATION_CHAPTER,
            scope_stage=IllustrationScopeStage.PROMPT,
        )
        route_id = self._runtime.route_id()
        moment_priority_keys: set[str] = set()
        for _card, _chars, _locs in bound_moments:
            for ent in (*_chars, *_locs):
                for raw_name in _entity_names(ent):
                    k = glossary_key(raw_name)
                    if k:
                        moment_priority_keys.add(k)
        chapter_glossary_terms_ru = _collect_book_glossary_terms_ru(
            tx,
            generation.book_id,
            generation_id=generation.id,
            max_section_order=entry.order,
            priority_keys=frozenset(moment_priority_keys),
        )
        block_order_by_id = {b.id: idx for idx, b in enumerate(textual_blocks(section))}

        fact_scopes_all = tx.illustrations.list_scopes(
            generation.id, stage=IllustrationScopeStage.FACT_SCOPE, section_id=section_id
        )
        fact_scopes_by_key = {s.scope_key: s for s in fact_scopes_all}

        # Preload design items & per-(moment, entity) facts via SQL query_registry_items!
        dispatched = False
        pending_fact_scopes = False
        scoped_appearances_by_moment: dict[
            str,
            tuple[
                list[IllustrationAppearance],
                list[IllustrationAppearance],
                list[str],
                list[str],
                list[dict[str, Any]],
                list[str],
                list[str],
            ],
        ] = {}
        all_registry_facts: dict[str, dict[str, Any]] = {}

        for card, char_entities, loc_entities in bound_moments:
            event_pos = max(a.position_key for a in card.anchors)
            start_idx = (
                block_order_by_id.get(card.scene_start_block_id)
                if card.scene_start_block_id
                else None
            )
            scene_start_pos = format_position_key(
                entry.order, start_idx if start_idx is not None else 0, 0
            )
            char_apps: list[IllustrationAppearance] = []
            loc_apps: list[IllustrationAppearance] = []
            allowed_fids: list[str] = []
            allowed_dkeys: list[str] = []
            available_design_traits: list[dict[str, Any]] = []
            seen_design_keys: set[str] = set()
            base_fallback_eids: list[str] = []
            entity_names_all: list[str] = []

            for kind_bucket, ent_list in (("person", char_entities), ("location", loc_entities)):
                for ent in ent_list:
                    eid = str(ent["entity_id"])
                    entity_names_all.extend(_entity_names(ent))
                    # STRICT SQL chronological + back-applicable non-spoiler filter!
                    fact_items = _load_all_registry_items(
                        tx,
                        generation.id,
                        entity_id=eid,
                        kind=IllustrationRegistryKind.FACT,
                        max_position_key=event_pos,
                        include_back_applicable=True,
                    )
                    entity_facts = sorted(
                        [
                            fp
                            for fi in fact_items
                            if (fp := fi.raw_payload()) is not None
                            and (
                                str(fp.get("temporal_scope", "")) != "episodic"
                                or (scene_start_pos <= str(fp.get("position_key", "")) <= event_pos)
                            )
                        ],
                        key=lambda f: (str(f["position_key"]), str(f["fact_id"])),
                    )
                    for ef in entity_facts:
                        all_registry_facts[str(ef["fact_id"])] = ef

                    design_items = _load_all_registry_items(
                        tx,
                        generation.id,
                        entity_id=eid,
                        kind=IllustrationRegistryKind.DESIGN,
                    )
                    design_payloads = [di.raw_payload() for di in design_items]

                    display_name = _display_name_at_position(ent, event_pos)
                    display_name_ru = _display_name_ru_at_position(ent, event_pos, display_name)
                    eng_name = _select_english_name_at_position(ent, event_pos, display_name)
                    fallback_en = eng_name or (
                        "character" if kind_bucket == "person" else "location"
                    )

                    if not entity_facts:
                        # Keep DESIGN traits separate until PROMPT selects `used_design_keys`.
                        base_fallback_eids.append(eid)
                        for d in design_payloads:
                            dkey = f"{eid}:{d['trait']}"
                            if dkey in seen_design_keys:
                                continue
                            seen_design_keys.add(dkey)
                            allowed_dkeys.append(dkey)
                            available_design_traits.append(
                                {
                                    "key": dkey,
                                    "entity_id": eid,
                                    "entity_kind": kind_bucket,
                                    "trait": str(d["trait"]),
                                    "description_ru": str(d["description_ru"]),
                                    "description_en": str(d["description_en"]),
                                    "assumption_ru": str(d.get("assumption_ru", "")),
                                }
                            )
                        app = IllustrationAppearance(
                            entity_id=eid,
                            name_ru=display_name_ru,
                            description_ru=display_name_ru,
                            description_en=fallback_en,
                            fact_ids=(),
                            assumptions_ru=(),
                            name_en=eng_name,
                        )
                        (char_apps if kind_bucket == "person" else loc_apps).append(app)
                        continue

                    # Deterministic fast-path for clean permanent facts (skips redundant FACT_SCOPE LLM call):
                    # - 1 permanent fact (including back-applicable) without Cyrillic/color violations
                    # - 2..4 local permanent facts (section_order <= entry.order) within compact length bounds
                    if 1 <= len(entity_facts) <= _MAX_FAST_PATH_PERMANENT_FACTS:
                        ent_names_for_mono = _entity_names(ent)
                        fast_path_ok = False
                        joined_en = ""
                        joined_ru = ""
                        if len(entity_facts) == 1:
                            single_fact = entity_facts[0]
                            joined_en = str(single_fact.get("description_en", "")).strip()
                            joined_ru = str(single_fact.get("description_ru", "")).strip()
                            mono_ok = (
                                revision.settings.style != ILLUSTRATION_STYLE_MONOCHROME_INK
                                or (
                                    find_monochrome_color_word(
                                        joined_en,
                                        allowed_names=ent_names_for_mono,
                                        strict_palette=False,
                                    )
                                    is None
                                    and find_monochrome_color_word(
                                        joined_ru,
                                        allowed_names=ent_names_for_mono,
                                        strict_palette=False,
                                    )
                                    is None
                                )
                            )
                            fast_path_ok = bool(
                                str(single_fact.get("temporal_scope", "")) == "permanent"
                                and joined_en
                                and not has_cyrillic(joined_en)
                                and joined_ru
                                and mono_ok
                            )
                        else:
                            en_parts: list[str] = []
                            ru_parts: list[str] = []
                            all_local_perm = True
                            for f_item in entity_facts:
                                f_pos = str(f_item.get("position_key") or "")
                                f_sec = _parse_section_order(f_pos)
                                d_en = str(f_item.get("description_en", "")).strip()
                                d_ru = str(f_item.get("description_ru", "")).strip()
                                if (
                                    str(f_item.get("temporal_scope", "")) != "permanent"
                                    or f_sec is None
                                    or f_sec > entry.order
                                    or f_pos > event_pos
                                    or not d_en
                                    or has_cyrillic(d_en)
                                    or not d_ru
                                ):
                                    all_local_perm = False
                                    break
                                en_parts.append(d_en)
                                ru_parts.append(d_ru)
                            if all_local_perm:
                                joined_en = "; ".join(dict.fromkeys(en_parts))
                                joined_ru = "; ".join(dict.fromkeys(ru_parts))
                                mono_ok = (
                                    revision.settings.style != ILLUSTRATION_STYLE_MONOCHROME_INK
                                    or (
                                        find_monochrome_color_word(
                                            joined_en,
                                            allowed_names=ent_names_for_mono,
                                            strict_palette=False,
                                        )
                                        is None
                                        and find_monochrome_color_word(
                                            joined_ru,
                                            allowed_names=ent_names_for_mono,
                                            strict_palette=False,
                                        )
                                        is None
                                    )
                                )
                                fast_path_ok = bool(
                                    joined_en
                                    and joined_ru
                                    and len(joined_en) <= _MAX_FAST_PATH_DESC_EN
                                    and len(joined_ru) <= _MAX_FAST_PATH_DESC_RU
                                    and mono_ok
                                )
                        if fast_path_ok:
                            _, kept_design = resolve_appearance_with_design_fallback(
                                entity_facts,
                                design_payloads,
                                excluded_facts=(),
                                compact_description_en=joined_en,
                                compact_description_ru=joined_ru,
                            )
                            for d in kept_design:
                                dkey = f"{eid}:{d['trait']}"
                                if dkey in seen_design_keys:
                                    continue
                                seen_design_keys.add(dkey)
                                allowed_dkeys.append(dkey)
                                available_design_traits.append(
                                    {
                                        "key": dkey,
                                        "entity_id": eid,
                                        "entity_kind": kind_bucket,
                                        "trait": str(d["trait"]),
                                        "description_ru": str(d["description_ru"]),
                                        "description_en": str(d["description_en"]),
                                        "assumption_ru": str(d.get("assumption_ru", "")),
                                    }
                                )
                            fids_tuple = tuple(str(f["fact_id"]) for f in entity_facts)
                            allowed_fids.extend(fids_tuple)
                            app = IllustrationAppearance(
                                entity_id=eid,
                                name_ru=display_name_ru,
                                description_ru=joined_ru,
                                description_en=joined_en,
                                fact_ids=fids_tuple,
                                assumptions_ru=(),
                                name_en=eng_name,
                            )
                            (char_apps if kind_bucket == "person" else loc_apps).append(app)
                            continue

                    # Pack entity_facts chronologically into bounded pages for FACT_SCOPE folding!
                    def _make_fs_probe(
                        f_page: Sequence[Mapping[str, Any]],
                        cur_glossary: Mapping[str, str],
                        _card: SelectedMomentCard = card,
                        _ent: Mapping[str, Any] = ent,
                        _display_name: str = display_name,
                    ) -> LLMRequest[Any]:
                        fs_payload: dict[str, Any] = {
                            "event_id": _card.candidate_id,
                            "event_position_key": _card.event_position_key,
                            "event_ru": _card.event_ru,
                            "entity_id": str(_ent["entity_id"]),
                            "entity_name": _display_name,
                            "entity_kind": str(_ent["entity_kind"]),
                            "style": revision.settings.style,
                            "page_index": 0,
                            "total_pages": 1,
                            "is_consolidation": False,
                            "max_applicable_fact_ids": _MAX_APPLICABLE_FACTS,
                            "running_summary_ru": "x" * 600,
                            "running_summary_en": "x" * 600,
                            "facts": [
                                {
                                    "fact_id": str(f["fact_id"]),
                                    "temporal_scope": str(f["temporal_scope"]),
                                    "position_key": str(f["position_key"]),
                                    "is_back_applicable": bool(
                                        f.get("is_back_applicable", False)
                                    ),
                                    "description_ru": str(f["description_ru"]),
                                    "description_en": str(f["description_en"]),
                                }
                                for f in f_page
                            ],
                        }
                        if cur_glossary:
                            fs_payload["glossary_terms_ru"] = dict(cur_glossary)
                        return IllustrationContext.build_for_kind(
                            kind=LLMResponseKind.ILLUSTRATION_FACT_SCOPE,
                            stage=IllustrationScopeStage.FACT_SCOPE,
                            input_payload=fs_payload,
                            book_id=snapshot.book_id,
                            conditions_id=snapshot.conditions_id,
                            policy=policy,
                        )

                    bounded_fs_glossary: dict[str, str] = {}
                    if chapter_glossary_terms_ru:
                        heaviest_fact = max(
                            entity_facts,
                            key=lambda f: (
                                len(str(f.get("description_ru", "")).encode("utf-8"))
                                + len(str(f.get("description_en", "")).encode("utf-8"))
                            ),
                        )
                        bounded_fs_glossary = fit_glossary_terms_to_wire_budget(
                            chapter_glossary_terms_ru,
                            build_request=lambda g, _hf=heaviest_fact: _make_fs_probe([_hf], g),
                            sizer=sizer,
                            target_bytes=policy.initial_target_bytes,
                        )

                    def _build_fs_probe(
                        f_page: Sequence[Mapping[str, Any]],
                        _gloss: Mapping[str, str] = bounded_fs_glossary,
                    ) -> LLMRequest[Any]:
                        return _make_fs_probe(f_page, _gloss)

                    fact_pages = pack_items_by_wire_budget(
                        entity_facts,
                        build_request=_build_fs_probe,
                        sizer=sizer,
                        target_bytes=policy.initial_target_bytes,
                    )

                    # Sequential chronological folding across pages!
                    running_ru = ""
                    running_en = ""
                    accumulated_app_ids: list[str] = []
                    accumulated_excluded: set[str] = set()
                    accumulated_assumps: list[str] = []
                    folding_done = True

                    for p_idx, f_page in enumerate(fact_pages):
                        fkey = f"fact_scope:{section_id}:{card.candidate_id}:{eid}:p{p_idx:03d}"
                        existing_fs = fact_scopes_by_key.get(fkey)
                        if existing_fs is None:
                            draft = _build_fact_scope_spec(
                                section_id=section_id,
                                section_order=entry.order,
                                section_title=entry.title,
                                scope_key=fkey,
                                moment_card=card,
                                entity=ent,
                                facts_page=f_page,
                                page_index=p_idx,
                                total_pages=len(fact_pages),
                                running_summary_ru=running_ru,
                                running_summary_en=running_en,
                                running_applicable_ids=accumulated_app_ids,
                                is_consolidation=False,
                                glossary_terms_ru=bounded_fs_glossary,
                                revision=revision,
                                route_id=route_id,
                            )
                            reusable = tx.illustrations.find_reusable_scope(
                                generation.book_id,
                                stage=IllustrationScopeStage.FACT_SCOPE,
                                input_sha256=draft.input_sha256,
                            )
                            if reusable is not None:
                                draft = _build_fact_scope_spec(
                                    section_id=section_id,
                                    section_order=entry.order,
                                    section_title=entry.title,
                                    scope_key=fkey,
                                    moment_card=card,
                                    entity=ent,
                                    facts_page=f_page,
                                    page_index=p_idx,
                                    total_pages=len(fact_pages),
                                    running_summary_ru=running_ru,
                                    running_summary_en=running_en,
                                    running_applicable_ids=accumulated_app_ids,
                                    is_consolidation=False,
                                    glossary_terms_ru=bounded_fs_glossary,
                                    revision=revision,
                                    route_id=route_id,
                                    reusable=reusable,
                                )
                            created = tx.illustrations.upsert_scopes(generation.id, [draft])
                            existing_fs = created[0]
                            fact_scopes_by_key[fkey] = existing_fs
                            if existing_fs.state is IllustrationScopeState.PENDING:
                                dispatch_scope_task(
                                    tx,
                                    existing_fs,
                                    generation_id=generation.id,
                                    task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                                    id_factory=id_factory,
                                    book_id=generation.book_id,
                                )
                                dispatched = True
                        if existing_fs.state is not IllustrationScopeState.ACCEPTED:
                            folding_done = False
                            pending_fact_scopes = True
                            break

                        fs_pay = existing_fs.payload or {}
                        running_ru = str(fs_pay.get("compact_description_ru", ""))
                        running_en = str(fs_pay.get("compact_description_en", ""))
                        for ex_id in fs_pay.get("excluded_fact_ids", ()):
                            accumulated_excluded.add(str(ex_id))
                        if accumulated_excluded:
                            accumulated_app_ids = [
                                aid for aid in accumulated_app_ids if aid not in accumulated_excluded
                            ]
                        for app_id in fs_pay.get("applicable_fact_ids", ()):
                            aid_str = str(app_id)
                            if aid_str not in accumulated_excluded and aid_str not in accumulated_app_ids:
                                accumulated_app_ids.append(aid_str)
                        for a_ru in fs_pay.get("assumptions_ru", ()):
                            if str(a_ru).strip():
                                accumulated_assumps.append(str(a_ru).strip())

                    if not folding_done:
                        continue

                    # Cap accumulated_app_ids to <=32 via wire-budgeted consolidation FACT_SCOPE rounds!
                    consol_round = 0
                    consol_pending = False
                    while len(accumulated_app_ids) > _MAX_APPLICABLE_FACTS:
                        consol_facts = [
                            all_registry_facts[fid]
                            for fid in accumulated_app_ids
                            if fid in all_registry_facts
                        ]

                        def _make_consol_probe(
                            c_page: Sequence[Mapping[str, Any]],
                            cur_glossary: Mapping[str, str],
                            *,
                            _card: SelectedMomentCard = card,
                            _eid: str = eid,
                            _ent: Mapping[str, Any] = ent,
                            _display_name: str = display_name,
                        ) -> LLMRequest[Any]:
                            c_payload: dict[str, Any] = {
                                "event_id": _card.candidate_id,
                                "event_position_key": _card.event_position_key,
                                "event_ru": _card.event_ru,
                                "entity_id": _eid,
                                "entity_name": _display_name,
                                "entity_kind": str(_ent["entity_kind"]),
                                "style": revision.settings.style,
                                "page_index": 0,
                                "total_pages": 1,
                                "is_consolidation": True,
                                "max_applicable_fact_ids": _MAX_APPLICABLE_FACTS,
                                "running_summary_ru": "x" * 600,
                                "running_summary_en": "x" * 600,
                                "facts": [
                                    {
                                        "fact_id": str(f["fact_id"]),
                                        "temporal_scope": str(f["temporal_scope"]),
                                        "position_key": str(f["position_key"]),
                                        "is_back_applicable": bool(
                                            f.get("is_back_applicable", False)
                                        ),
                                        "description_ru": str(f["description_ru"])[:80],
                                        "description_en": str(f["description_en"])[:80],
                                    }
                                    for f in c_page
                                ],
                            }
                            if cur_glossary:
                                c_payload["glossary_terms_ru"] = dict(cur_glossary)
                            return IllustrationContext.build_for_kind(
                                kind=LLMResponseKind.ILLUSTRATION_FACT_SCOPE,
                                stage=IllustrationScopeStage.FACT_SCOPE,
                                input_payload=c_payload,
                                book_id=snapshot.book_id,
                                conditions_id=snapshot.conditions_id,
                                policy=policy,
                            )

                        bounded_consol_glossary: dict[str, str] = {}
                        if chapter_glossary_terms_ru and consol_facts:
                            heaviest_cf = max(
                                consol_facts,
                                key=lambda f: (
                                    len(str(f.get("description_ru", ""))[:80].encode("utf-8"))
                                    + len(str(f.get("description_en", ""))[:80].encode("utf-8"))
                                ),
                            )
                            bounded_consol_glossary = fit_glossary_terms_to_wire_budget(
                                chapter_glossary_terms_ru,
                                build_request=lambda g, _hf=heaviest_cf: _make_consol_probe(
                                    [_hf], g
                                ),
                                sizer=sizer,
                                target_bytes=policy.initial_target_bytes,
                            )

                        def _build_consol_probe(
                            c_page: Sequence[Mapping[str, Any]],
                            _gloss: Mapping[str, str] = bounded_consol_glossary,
                        ) -> LLMRequest[Any]:
                            return _make_consol_probe(c_page, _gloss)

                        consol_pages = pack_items_by_wire_budget(
                            consol_facts,
                            build_request=_build_consol_probe,
                            sizer=sizer,
                            target_bytes=policy.initial_target_bytes,
                        )
                        per_page_cap = (
                            _MAX_APPLICABLE_FACTS
                            if len(consol_pages) == 1
                            else max(1, _MAX_APPLICABLE_FACTS // len(consol_pages))
                        )
                        round_app_ids: list[str] = []
                        round_assumps: list[str] = []
                        round_ru = running_ru
                        round_en = running_en
                        for c_idx, c_page in enumerate(consol_pages):
                            consol_key = (
                                f"fact_scope:{section_id}:{card.candidate_id}:{eid}:consolidate"
                                if consol_round == 0 and len(consol_pages) == 1
                                else f"fact_scope:{section_id}:{card.candidate_id}:{eid}:consolidate:r{consol_round}:p{c_idx:03d}"
                            )
                            page_fids = [str(f["fact_id"]) for f in c_page]
                            existing_consol = fact_scopes_by_key.get(consol_key)
                            if existing_consol is None:
                                draft = _build_fact_scope_spec(
                                    section_id=section_id,
                                    section_order=entry.order,
                                    section_title=entry.title,
                                    scope_key=consol_key,
                                    moment_card=card,
                                    entity=ent,
                                    facts_page=c_page,
                                    page_index=c_idx,
                                    total_pages=len(consol_pages),
                                    running_summary_ru=round_ru,
                                    running_summary_en=round_en,
                                    running_applicable_ids=page_fids,
                                    is_consolidation=True,
                                    max_applicable_fact_ids=per_page_cap,
                                    glossary_terms_ru=bounded_consol_glossary,
                                    revision=revision,
                                    route_id=route_id,
                                )
                                reusable = tx.illustrations.find_reusable_scope(
                                    generation.book_id,
                                    stage=IllustrationScopeStage.FACT_SCOPE,
                                    input_sha256=draft.input_sha256,
                                )
                                if reusable is not None:
                                    draft = _build_fact_scope_spec(
                                        section_id=section_id,
                                        section_order=entry.order,
                                        section_title=entry.title,
                                        scope_key=consol_key,
                                        moment_card=card,
                                        entity=ent,
                                        facts_page=c_page,
                                        page_index=c_idx,
                                        total_pages=len(consol_pages),
                                        running_summary_ru=round_ru,
                                        running_summary_en=round_en,
                                        running_applicable_ids=page_fids,
                                        is_consolidation=True,
                                        max_applicable_fact_ids=per_page_cap,
                                        glossary_terms_ru=bounded_consol_glossary,
                                        revision=revision,
                                        route_id=route_id,
                                        reusable=reusable,
                                    )
                                created = tx.illustrations.upsert_scopes(generation.id, [draft])
                                existing_consol = created[0]
                                fact_scopes_by_key[consol_key] = existing_consol
                                if existing_consol.state is IllustrationScopeState.PENDING:
                                    dispatch_scope_task(
                                        tx,
                                        existing_consol,
                                        generation_id=generation.id,
                                        task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                                        id_factory=id_factory,
                                        book_id=generation.book_id,
                                    )
                                    dispatched = True
                            if existing_consol.state is not IllustrationScopeState.ACCEPTED:
                                consol_pending = True
                                pending_fact_scopes = True
                                break
                            c_pay = existing_consol.payload or {}
                            for ex_id in c_pay.get("excluded_fact_ids", ()):
                                accumulated_excluded.add(str(ex_id))
                            if accumulated_excluded:
                                round_app_ids = [
                                    aid for aid in round_app_ids if aid not in accumulated_excluded
                                ]
                            for fid in c_pay.get("applicable_fact_ids", ()):
                                fid_s = str(fid)
                                if fid_s not in accumulated_excluded and fid_s not in round_app_ids:
                                    round_app_ids.append(fid_s)
                            round_ru = str(c_pay.get("compact_description_ru", round_ru))
                            round_en = str(c_pay.get("compact_description_en", round_en))
                            for x in c_pay.get("assumptions_ru", ()):
                                if str(x).strip():
                                    round_assumps.append(str(x).strip())

                        if consol_pending:
                            break
                        prev_len = len(accumulated_app_ids)
                        accumulated_app_ids = round_app_ids
                        running_ru = round_ru
                        running_en = round_en
                        accumulated_assumps = round_assumps
                        consol_round += 1
                        if len(accumulated_app_ids) >= prev_len:
                            accumulated_app_ids = accumulated_app_ids[:_MAX_APPLICABLE_FACTS]
                            break

                    if consol_pending:
                        continue

                    # Keep non-conflicting DESIGN fallbacks separate until PROMPT selects `used_design_keys`!
                    applicable_fact_objs = [
                        all_registry_facts[fid]
                        for fid in accumulated_app_ids
                        if fid in all_registry_facts
                    ]
                    excluded_fact_objs = [
                        all_registry_facts[fid]
                        for fid in accumulated_excluded
                        if fid in all_registry_facts
                    ]
                    _, kept_design = resolve_appearance_with_design_fallback(
                        applicable_fact_objs,
                        design_payloads,
                        excluded_facts=excluded_fact_objs,
                        compact_description_en=running_en,
                        compact_description_ru=running_ru,
                    )
                    for d in kept_design:
                        dkey = f"{eid}:{d['trait']}"
                        if dkey in seen_design_keys:
                            continue
                        seen_design_keys.add(dkey)
                        allowed_dkeys.append(dkey)
                        available_design_traits.append(
                            {
                                "key": dkey,
                                "entity_id": eid,
                                "entity_kind": kind_bucket,
                                "trait": str(d["trait"]),
                                "description_ru": str(d["description_ru"]),
                                "description_en": str(d["description_en"]),
                                "assumption_ru": str(d.get("assumption_ru", "")),
                            }
                        )

                    allowed_fids.extend(accumulated_app_ids)
                    desc_ru_clean = _dedupe_semicolon_parts(
                        [running_ru] if running_ru.strip() else []
                    )
                    desc_en_clean = _dedupe_semicolon_parts(
                        [running_en] if running_en.strip() else []
                    )
                    if not desc_en_clean:
                        base_fallback_eids.append(eid)
                    app = IllustrationAppearance(
                        entity_id=eid,
                        name_ru=display_name_ru,
                        description_ru="; ".join(desc_ru_clean) or display_name_ru,
                        description_en="; ".join(desc_en_clean) or fallback_en,
                        fact_ids=tuple(accumulated_app_ids),
                        assumptions_ru=filter_non_assumption_placeholders(accumulated_assumps),
                        name_en=eng_name,
                    )
                    (char_apps if kind_bucket == "person" else loc_apps).append(app)

            scoped_appearances_by_moment[card.candidate_id] = (
                char_apps,
                loc_apps,
                list(dict.fromkeys(allowed_fids)),
                list(dict.fromkeys(allowed_dkeys)),
                available_design_traits,
                list(dict.fromkeys(base_fallback_eids)),
                list(dict.fromkeys(entity_names_all)),
            )

        if pending_fact_scopes:
            return dispatched

        # Step 2: PROMPT scopes for every bound moment!
        prompt_scopes_all = tx.illustrations.list_scopes(
            generation.id, stage=IllustrationScopeStage.PROMPT, section_id=section_id
        )
        prompt_by_key = {s.scope_key: s for s in prompt_scopes_all}
        pending_prompts = False
        validated_moments: list[ValidatedMoment] = []

        for card, _chars, _locs in bound_moments:
            (
                char_apps,
                loc_apps,
                allowed_fids,
                allowed_dkeys,
                avail_design_traits,
                base_fallback_eids,
                moment_entity_names,
            ) = scoped_appearances_by_moment[card.candidate_id]
            pkey = f"prompt:{section_id}:{card.candidate_id}"
            existing_p = prompt_by_key.get(pkey)
            if existing_p is None:
                scene_loc_ru = (
                    None
                    if loc_apps
                    else _resolve_scene_location_ru(entry, section_id, card.scene_id)
                )
                raw_anchor_quotes = [
                    a.quote.strip()[:240]
                    for a in card.anchors
                    if a.quote and a.quote.strip()
                ][:3]

                def _build_prompt_probe_payload(
                    cur_quotes: Sequence[str],
                    cur_gloss: Mapping[str, str],
                    _card: SelectedMomentCard = card,
                    _chars: Sequence[IllustrationAppearance] = char_apps,
                    _locs: Sequence[IllustrationAppearance] = loc_apps,
                    _fids: Sequence[str] = allowed_fids,
                    _dkeys: Sequence[str] = allowed_dkeys,
                    _dtraits: Sequence[Mapping[str, Any]] = avail_design_traits,
                    _sloc: str | None = scene_loc_ru,
                ) -> LLMRequest[Any]:
                    p_in: dict[str, Any] = {
                        "moment_id": _card.candidate_id,
                        "scene_id": _card.scene_id,
                        "title_ru": _card.title_ru,
                        "event_ru": _card.event_ru,
                        "reason_ru": _card.reason_ru,
                        "style": revision.settings.style,
                        "characters": [c.to_dict() for c in _chars],
                        "locations": [loc.to_dict() for loc in _locs],
                        "allowed_fact_ids": list(_fids),
                        "allowed_design_keys": list(_dkeys),
                        "available_design_traits": [thaw(t) for t in _dtraits],
                    }
                    if not _locs and _sloc and _sloc.strip():
                        p_in["scene_location_ru"] = _sloc.strip()[:240]
                    if cur_quotes:
                        p_in["anchor_quotes"] = list(cur_quotes)
                    if cur_gloss:
                        p_in["glossary_terms_ru"] = dict(cur_gloss)
                    return IllustrationContext.build_for_kind(
                        kind=LLMResponseKind.ILLUSTRATION_PROMPT,
                        stage=IllustrationScopeStage.PROMPT,
                        input_payload=p_in,
                        book_id=snapshot.book_id,
                        conditions_id=snapshot.conditions_id,
                        policy=policy,
                    )

                bounded_anchor_quotes: list[str] = []
                for q in raw_anchor_quotes:
                    cand_quotes = [*bounded_anchor_quotes, q]
                    if (
                        prompt_sizer.measure(_build_prompt_probe_payload(cand_quotes, {})).size_bytes
                        <= policy.initial_target_bytes
                    ):
                        bounded_anchor_quotes = cand_quotes
                    else:
                        break

                bounded_prompt_glossary: dict[str, str] = {}
                if chapter_glossary_terms_ru:
                    bounded_prompt_glossary = fit_glossary_terms_to_wire_budget(
                        chapter_glossary_terms_ru,
                        build_request=lambda g, _q=bounded_anchor_quotes: _build_prompt_probe_payload(
                            _q, g
                        ),
                        sizer=prompt_sizer,
                        target_bytes=policy.initial_target_bytes,
                    )
                draft = _build_prompt_scope_spec(
                    section_id=section_id,
                    section_order=entry.order,
                    section_title=entry.title,
                    scope_key=pkey,
                    moment_card=card,
                    characters=char_apps,
                    locations=loc_apps,
                    allowed_fact_ids=allowed_fids,
                    allowed_design_keys=allowed_dkeys,
                    available_design_traits=avail_design_traits,
                    base_fallback_entity_ids=base_fallback_eids,
                    entity_names=moment_entity_names,
                    scene_location_ru=scene_loc_ru,
                    anchor_quotes=bounded_anchor_quotes,
                    glossary_terms_ru=bounded_prompt_glossary,
                    revision=revision,
                    route_id=route_id,
                )
                reusable = tx.illustrations.find_reusable_scope(
                    generation.book_id,
                    stage=IllustrationScopeStage.PROMPT,
                    input_sha256=draft.input_sha256,
                )
                if reusable is not None:
                    draft = _build_prompt_scope_spec(
                        section_id=section_id,
                        section_order=entry.order,
                        section_title=entry.title,
                        scope_key=pkey,
                        moment_card=card,
                        characters=char_apps,
                        locations=loc_apps,
                        allowed_fact_ids=allowed_fids,
                        allowed_design_keys=allowed_dkeys,
                        available_design_traits=avail_design_traits,
                        base_fallback_entity_ids=base_fallback_eids,
                        entity_names=moment_entity_names,
                        scene_location_ru=scene_loc_ru,
                        anchor_quotes=bounded_anchor_quotes,
                        glossary_terms_ru=bounded_prompt_glossary,
                        revision=revision,
                        route_id=route_id,
                        reusable=reusable,
                    )
                created = tx.illustrations.upsert_scopes(generation.id, [draft])
                existing_p = created[0]
                prompt_by_key[pkey] = existing_p
                if existing_p.state is IllustrationScopeState.PENDING:
                    dispatch_scope_task(
                        tx,
                        existing_p,
                        generation_id=generation.id,
                        task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                        id_factory=id_factory,
                        book_id=generation.book_id,
                    )
                    dispatched = True

            if existing_p.state is not IllustrationScopeState.ACCEPTED:
                pending_prompts = True
                continue

            p_pay = existing_p.payload or {}
            anchors = tuple(
                SourceAnchor(
                    block_id=a.block_id, start=a.start, end=a.end, quote=a.quote
                )
                for a in card.anchors
            )
            insert_after = _adjust_insert_after_block_id(
                _resolve_safe_insert_after(
                    card.insert_after_block_id,
                    anchors=anchors,
                    scene_end_block_id=card.scene_end_block_id,
                    section=section,
                ),
                anchors=anchors,
                scene_end_block_id=card.scene_end_block_id,
                section=section,
            )

            used_design_keys = [str(k) for k in p_pay.get("used_design_keys", ())]
            depicted_raw = p_pay.get("depicted_entity_ids")
            depicted_set = (
                {str(x) for x in depicted_raw}
                if isinstance(depicted_raw, (list, tuple))
                else None
            )
            raw_traits_by_key = existing_p.summary.get("design_traits_by_key")
            design_traits_by_key = (
                raw_traits_by_key if isinstance(raw_traits_by_key, Mapping) else None
            )
            raw_fallback_eids = existing_p.summary.get("base_fallback_entity_ids", ())
            summary_fallback_eids = (
                tuple(str(eid) for eid in raw_fallback_eids)
                if isinstance(raw_fallback_eids, (list, tuple))
                else ()
            )
            if design_traits_by_key is None and (
                "characters" in existing_p.summary or "locations" in existing_p.summary
            ):
                final_chars = tuple(
                    app
                    for app in (
                        IllustrationAppearance.from_dict(c)
                        for c in existing_p.summary.get("characters", ())
                    )
                    if depicted_set is None or app.entity_id in depicted_set
                )
                final_locs = tuple(
                    app
                    for app in (
                        IllustrationAppearance.from_dict(loc)
                        for loc in existing_p.summary.get("locations", ())
                    )
                    if depicted_set is None or app.entity_id in depicted_set
                )
            else:
                filtered_chars = (
                    [c for c in char_apps if c.entity_id in depicted_set]
                    if depicted_set is not None
                    else char_apps
                )
                filtered_locs = (
                    [loc for loc in loc_apps if loc.entity_id in depicted_set]
                    if depicted_set is not None
                    else loc_apps
                )
                final_chars, final_locs = _materialize_appearances_for_prompt(
                    filtered_chars,
                    filtered_locs,
                    design_traits_by_key,
                    used_design_keys,
                    base_fallback_entity_ids=summary_fallback_eids,
                )

            moment = self._build_validated_moment(
                card=card,
                prompt_en=str(p_pay["prompt_en"]),
                final_chars=final_chars,
                final_locs=final_locs,
                extra_assumptions=[str(x) for x in p_pay.get("assumptions_ru", ())],
                snapshot=snapshot,
                section=section,
                registry=all_registry_facts,
                anchored_appearances=False,
                anchors=anchors,
                insert_after=insert_after,
                style_profile=revision.settings.style,
                allowed_names=moment_entity_names,
            )
            validated_moments.append(moment)

        if pending_prompts:
            return dispatched

        # Step 3: Atomically accept CHAPTER scope + AnalysisPassResult mirror!
        plan = ChapterIllustrationPlan(
            section_id=section_id,
            generation_id=generation.id,
            style=revision.settings.style,
            moments=tuple(validated_moments),
            zero_reason_ru=None if validated_moments else _DEFAULT_ZERO_UNRESOLVED_RU,
        )
        self._accept_chapter_plan(
            tx, generation, snapshot, chapter_scope, plan, id_factory=id_factory
        )
        return dispatched

    def _advance_anchored_chapter_rendering(
        self, tx: UnitOfWork, generation: IllustrationGeneration, revision: IllustrationSettingsRevision,
        snapshot: IllustrationSourceSnapshot, section_id: str, *, chapter_scope: IllustrationScope,
        entry: SectionManifestEntry, section: Any, selected: SelectedMoments,
        entities: Sequence[Mapping[str, Any]], id_factory: Callable[[], str],
        document: Any = None,
    ) -> bool:
        """Advance v2 anchored rendering with shortlist fallback and partial-moment degradation."""
        if not selected.winners:
            plan = ChapterIllustrationPlan(
                section_id=section_id, generation_id=generation.id, style=revision.settings.style,
                moments=(), zero_reason_ru=selected.zero_reason_ru or _DEFAULT_ZERO_UNRESOLVED_RU,
            )
            self._accept_chapter_plan(tx, generation, snapshot, chapter_scope, plan, id_factory=id_factory)
            return False

        policy = revision.settings.policy
        sizer = self._runtime.sizer_for(
            revision,
            LLMCallStage.ILLUSTRATION_CHAPTER,
            scope_stage=IllustrationScopeStage.PROMPT,
        )
        route_id = self._runtime.route_id()
        by_occurrence: dict[str, list[Mapping[str, Any]]] = {}
        for entity in entities:
            for occurrence in entity.get("occurrences", ()):
                by_occurrence.setdefault(occurrence["occurrence_key"], []).append(entity)

        section_blocks = textual_blocks(section)
        block_order_by_id = {b.id: idx for idx, b in enumerate(section_blocks)}
        target_cap = effective_chapter_illustration_cap(
            revision.settings.max_per_chapter,
            len(entry.block_digests),
            len(entry.scenes),
        )
        min_block_gap = effective_min_block_gap(len(entry.block_digests), target_cap)
        resolved_doc = document if document is not None else tx.documents.get(generation.book_id)
        source_variant = _resolve_source_variant(tx, generation.book_id, resolved_doc)
        prompt_by_key = {
            s.scope_key: s
            for s in tx.illustrations.list_scopes(generation.id, stage=IllustrationScopeStage.PROMPT, section_id=section_id)
        }
        all_registry_facts: dict[str, dict[str, Any]] = {}
        has_call_budget = (generation.calls_reserved + generation.calls_sent) < policy.max_calls_per_generation
        dispatched = False

        def _prepare_candidate(card: SelectedMomentCard, *, allow_new_dispatch: bool) -> tuple[IllustrationScope | None, str | None]:
            nonlocal dispatched
            pkey = f"prompt:{section_id}:{card.candidate_id}"
            existing_p = prompt_by_key.get(pkey)
            if existing_p is not None and existing_p.state in {
                IllustrationScopeState.FAILED,
                IllustrationScopeState.SKIPPED,
            }:
                return None, existing_p.reason_code or IllustrationReasonCode.MODEL_OUTPUT_INVALID.value
            if existing_p is not None:
                if existing_p.state is IllustrationScopeState.ACCEPTED:
                    for raw_char in existing_p.summary.get("characters", ()):
                        if isinstance(raw_char, Mapping) and raw_char.get("entity_id"):
                            for item in _load_all_registry_items(
                                tx, generation.id, kind=IllustrationRegistryKind.FACT,
                                entity_id=str(raw_char["entity_id"]), max_position_key=card.event_position_key,
                            ):
                                all_registry_facts[item.item_key] = item.raw_payload()
            else:
                participants: dict[str, Mapping[str, Any]] = {}
                for key, name in zip(card.participant_occurrence_keys, card.participant_names, strict=True):
                    owners = by_occurrence.get(key, ())
                    if len(owners) != 1:
                        return None, IllustrationReasonCode.PARTICIPANT_UNRESOLVED.value
                    participants.setdefault(owners[0]["entity_id"], {**owners[0], "participant_name": name})
                start_idx = block_order_by_id.get(card.scene_start_block_id) if card.scene_start_block_id else None
                scene_start_pos = format_position_key(entry.order, start_idx if start_idx is not None else 0, 0)
                try:
                    char_apps = [
                        _resolve_anchored_appearance(
                            tx,
                            generation.id,
                            ent,
                            card,
                            scene_start_pos,
                            all_registry_facts,
                            style=revision.settings.style,
                        )
                        for ent in participants.values()
                    ]
                except IllustrationValidationError as err:
                    return None, err.reason_code

                scene_loc_ru, raw_scene_summary = _resolve_scene_context(entry, section_id, card.scene_id)
                anchor_quotes = [a.quote for a in card.anchors if a.quote and a.quote.strip()][:3]
                caption_names: dict[str, str] = {}
                raw_forbidden_captions: list[str] = []
                for ent in participants.values():
                    cap_name, ent_forbidden = _caption_name_for_moment(
                        ent,
                        participant_name=str(ent.get("participant_name") or ""),
                        event_position_key=card.event_position_key,
                        section_blocks=section_blocks,
                        block_order_by_id=block_order_by_id,
                    )
                    if cap_name:
                        caption_names[str(ent["entity_id"])] = cap_name
                    raw_forbidden_captions.extend(ent_forbidden)
                forbidden_caption_names = _dedupe_forbidden_caption_names(
                    raw_forbidden_captions,
                    allowed_caption_names=tuple(caption_names.values()),
                )
                scene_summary = None if forbidden_caption_names else raw_scene_summary

                def _build_and_measure(
                    ctx_blocks: Sequence[str],
                    prior_env: str | None,
                    confirmed_night: bool,
                ) -> tuple[IllustrationScopeSpec, int]:
                    spec = _build_prompt_scope_spec(
                        section_id=section_id, section_order=entry.order, section_title=entry.title,
                        scope_key=pkey, moment_card=card, characters=char_apps, locations=(),
                        allowed_fact_ids=list(dict.fromkeys(fid for app in char_apps for fid in app.fact_ids)),
                        allowed_design_keys=(),
                        scene_location_ru=scene_loc_ru,
                        scene_summary=scene_summary,
                        prior_environment_context=prior_env,
                        is_confirmed_night=confirmed_night,
                        anchor_quotes=anchor_quotes,
                        local_context_blocks=ctx_blocks,
                        caption_names=caption_names,
                        forbidden_caption_names=forbidden_caption_names,
                        source_variant=source_variant,
                        revision=revision, route_id=route_id,
                    )
                    probe = IllustrationContext.build_for_kind(
                        kind=LLMResponseKind.ILLUSTRATION_PROMPT, stage=IllustrationScopeStage.PROMPT,
                        input_payload=spec.summary["request_input"], book_id=snapshot.book_id,
                        conditions_id=snapshot.conditions_id, policy=policy,
                    )
                    return spec, sizer.measure(probe).size_bytes

                ctx_candidates: list[tuple[str, ...]] = []
                prior_env_ctx_candidates: list[tuple[str, ...]] = []
                for max_chars, max_prev in _PROMPT_CONTEXT_TIERS:
                    candidate_ctx = _extract_local_context_blocks(
                        section_blocks,
                        block_order_by_id,
                        card,
                        max_chars_per_block=max_chars,
                        max_previous_blocks=max_prev,
                    )
                    if candidate_ctx and candidate_ctx not in ctx_candidates:
                        ctx_candidates.append(candidate_ctx)
                    if (
                        candidate_ctx
                        and max_chars >= _DEFAULT_PROMPT_CONTEXT_BLOCK_CHARS
                        and max_prev >= 1
                        and candidate_ctx not in prior_env_ctx_candidates
                    ):
                        prior_env_ctx_candidates.append(candidate_ctx)
                ctx_candidates.append(())

                indexed_action_blocks = [
                    block_order_by_id[a.block_id]
                    for a in card.anchors
                    if a.block_id in block_order_by_id
                ]
                action_block_idx = max(indexed_action_blocks) if indexed_action_blocks else None
                raw_prior_env_ctx = _resolve_prior_environment_context(
                    snapshot,
                    entry,
                    section_id,
                    card.scene_id,
                    local_context_blocks=ctx_candidates[0],
                    section_blocks=section_blocks,
                    block_order_by_id=block_order_by_id,
                    action_block_idx=action_block_idx,
                )
                is_confirmed_night = _is_confirmed_night_scene(
                    prior_environment_context=raw_prior_env_ctx,
                    scene_summary=raw_scene_summary,
                )
                prior_env_ctx = None if forbidden_caption_names else raw_prior_env_ctx
                budget_candidates: list[tuple[tuple[str, ...], str | None]] = []
                if prior_env_ctx is not None:
                    for candidate_ctx in prior_env_ctx_candidates or [ctx_candidates[0]]:
                        budget_candidates.append((candidate_ctx, prior_env_ctx))
                budget_candidates.extend((candidate_ctx, None) for candidate_ctx in ctx_candidates)

                draft: IllustrationScopeSpec | None = None
                draft_size = 0
                for candidate_ctx, candidate_prior_env in budget_candidates:
                    draft, draft_size = _build_and_measure(
                        candidate_ctx, candidate_prior_env, is_confirmed_night
                    )
                    if draft_size <= policy.initial_target_bytes:
                        break
                assert draft is not None
                if draft_size > policy.initial_target_bytes:
                    prompt_by_key[pkey] = tx.illustrations.upsert_scopes(
                        generation.id, [replace(draft, state=IllustrationScopeState.FAILED, reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value)]
                    )[0]
                    return None, IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value
                reusable = tx.illustrations.find_reusable_scope(
                    generation.book_id, stage=IllustrationScopeStage.PROMPT, input_sha256=draft.input_sha256
                )
                if reusable is not None and not _can_reuse_render_scope_payload(
                    IllustrationScopeStage.PROMPT,
                    policy,
                    reusable,
                    target_summary=draft.summary,
                ):
                    reusable = None
                if reusable is None and not allow_new_dispatch:
                    return None, IllustrationReasonCode.CALL_LIMIT_EXHAUSTED.value
                if reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None:
                    reused_payload, reused_sha = _recompose_anchored_prompt_payload(
                        reusable.payload, draft.summary.get("characters", ()), revision.settings.style,
                    )
                    draft = replace(
                        draft, state=IllustrationScopeState.ACCEPTED, payload=reused_payload,
                        output_sha256=reused_sha,
                        summary={**draft.summary, "reused_from_scope_id": reusable.id},
                    )
                existing_p = tx.illustrations.upsert_scopes(generation.id, [draft])[0]
                prompt_by_key[pkey] = existing_p
                if existing_p.state is IllustrationScopeState.PENDING:
                    dispatch_scope_task(
                        tx, existing_p, generation_id=generation.id,
                        task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS, id_factory=id_factory, book_id=generation.book_id,
                    )
                    dispatched = True
            return existing_p, None

        active_entries: list[tuple[SelectedMomentCard, IllustrationScope]] = []
        active_ids: set[str] = set()
        rejected_ids: set[str] = set()
        failure_reasons: list[str] = []
        slots_needed = 0

        # Pass 1: evaluate winners and any already-dispatched shortlist promotions.
        for winner in selected.winners:
            p_scope, err_code = _prepare_candidate(winner, allow_new_dispatch=True)
            if p_scope is None:
                rejected_ids.add(winner.candidate_id)
                failure_reasons.append(err_code or IllustrationReasonCode.APPEARANCE_UNRESOLVED.value)
                slots_needed += 1
            else:
                active_entries.append((winner, p_scope))
                active_ids.add(winner.candidate_id)

        for runner in selected.shortlist:
            existing_p = prompt_by_key.get(f"prompt:{section_id}:{runner.candidate_id}")
            if existing_p is None:
                continue
            if existing_p.state is IllustrationScopeState.FAILED:
                rejected_ids.add(runner.candidate_id)
                failure_reasons.append(existing_p.reason_code or IllustrationReasonCode.MODEL_OUTPUT_INVALID.value)
                continue
            if slots_needed <= 0 or any(
                moments_conflict_diversity(runner, cur, block_order_by_id=block_order_by_id, min_block_gap=min_block_gap)
                for cur, _ in active_entries
            ):
                continue
            promoted = replace(runner, reason_ru=runner.significance_ru)
            p_scope, err_code = _prepare_candidate(promoted, allow_new_dispatch=True)
            if p_scope is None:
                rejected_ids.add(runner.candidate_id)
                failure_reasons.append(err_code or IllustrationReasonCode.APPEARANCE_UNRESOLVED.value)
            else:
                active_entries.append((promoted, p_scope))
                active_ids.add(runner.candidate_id)
                slots_needed -= 1

        # Pass 2: fill remaining slots from unused shortlist respecting diversity.
        for runner in selected.shortlist:
            if slots_needed <= 0:
                break
            if runner.candidate_id in active_ids or runner.candidate_id in rejected_ids:
                continue
            if any(
                moments_conflict_diversity(runner, cur, block_order_by_id=block_order_by_id, min_block_gap=min_block_gap)
                for cur, _ in active_entries
            ):
                continue
            promoted = replace(runner, reason_ru=runner.significance_ru)
            p_scope, err_code = _prepare_candidate(promoted, allow_new_dispatch=has_call_budget)
            if p_scope is None:
                rejected_ids.add(runner.candidate_id)
                failure_reasons.append(err_code or IllustrationReasonCode.APPEARANCE_UNRESOLVED.value)
            else:
                active_entries.append((promoted, p_scope))
                active_ids.add(runner.candidate_id)
                slots_needed -= 1

        # Pass 3: fail only on 0 valid moments; wait for pending/running prompts; accept >=1.
        if not active_entries:
            fail_code = failure_reasons[0] if failure_reasons else IllustrationReasonCode.APPEARANCE_UNRESOLVED.value
            if not any(p.state is IllustrationScopeState.FAILED for p in prompt_by_key.values()):
                tx.illustrations.fail_scope(chapter_scope.id, reason_code=fail_code)
            finalize_generation_state_in_tx(tx, generation.book_id, generation.id, fallback_reason=fail_code)
            return False

        if any(p.state is not IllustrationScopeState.ACCEPTED for _, p in active_entries):
            return dispatched

        active_entries.sort(key=lambda item: (item[0].event_position_key, item[0].candidate_id))
        resolved_anchors_list = [
            tuple(SourceAnchor(block_id=a.block_id, start=a.start, end=a.end, quote=a.quote) for a in card.anchors)
            for card, _ in active_entries
        ]
        base_inserts = [
            _resolve_safe_insert_after(card.insert_after_block_id, anchors=a, scene_end_block_id=card.scene_end_block_id, section=section)
            for (card, _), a in zip(active_entries, resolved_anchors_list, strict=True)
        ]
        cur_pos = [block_order_by_id[ins] for ins in base_inserts]
        adjusted_inserts: list[str] = []
        for idx, ((card, _), card_anchors, base_ins) in enumerate(zip(active_entries, resolved_anchors_list, base_inserts, strict=True)):
            adj = _adjust_insert_after_block_id(
                base_ins, anchors=card_anchors, scene_end_block_id=card.scene_end_block_id, section=section,
                occupied_positions=frozenset(p for j, p in enumerate(cur_pos) if j != idx), min_block_gap=min_block_gap,
            )
            cur_pos[idx] = block_order_by_id[adj]
            adjusted_inserts.append(adj)

        validated_moments = [
            self._build_validated_moment(
                card=card,
                prompt_en=str(_recompose_anchored_prompt_payload(
                    existing_p.payload or {}, final_chars, revision.settings.style,
                )[0]["prompt_en"]),
                caption_en=str((existing_p.payload or {}).get("caption_en") or ""),
                final_chars=final_chars,
                final_locs=(),
                snapshot=snapshot,
                section=section,
                registry=all_registry_facts,
                anchored_appearances=True,
                anchors=card_anchors,
                insert_after=adj_insert,
                style_profile=revision.settings.style,
            )
            for (card, existing_p), card_anchors, adj_insert in zip(
                active_entries, resolved_anchors_list, adjusted_inserts, strict=True
            )
            for final_chars in (tuple(IllustrationAppearance.from_dict(c) for c in existing_p.summary.get("characters", ())),)
        ]
        plan = ChapterIllustrationPlan(
            section_id=section_id, generation_id=generation.id, style=revision.settings.style,
            moments=tuple(validated_moments), zero_reason_ru=None,
        )
        self._accept_chapter_plan(tx, generation, snapshot, chapter_scope, plan, id_factory=id_factory)
        return dispatched

    @staticmethod
    def _build_validated_moment(
        *,
        card: SelectedMomentCard,
        prompt_en: str,
        final_chars: tuple[IllustrationAppearance, ...],
        final_locs: tuple[IllustrationAppearance, ...],
        snapshot: IllustrationSourceSnapshot,
        section: Any,
        registry: Mapping[str, Any],
        anchored_appearances: bool,
        extra_assumptions: Sequence[str] = (),
        anchors: tuple[SourceAnchor, ...] | None = None,
        insert_after: str | None = None,
        style_profile: str = ILLUSTRATION_STYLE_MONOCHROME_INK,
        allowed_names: Sequence[str] = (),
        caption_en: str = "",
    ) -> ValidatedMoment:
        resolved_anchors = (
            anchors
            if anchors is not None
            else tuple(SourceAnchor(block_id=a.block_id, start=a.start, end=a.end, quote=a.quote) for a in card.anchors)
        )
        if insert_after is None:
            insert_after = _adjust_insert_after_block_id(
                _resolve_safe_insert_after(
                    card.insert_after_block_id,
                    anchors=resolved_anchors,
                    scene_end_block_id=card.scene_end_block_id,
                    section=section,
                ),
                anchors=resolved_anchors,
                scene_end_block_id=card.scene_end_block_id,
                section=section,
            )
        assumptions = filter_non_assumption_placeholders(
            [*extra_assumptions, *(a for app in (*final_chars, *final_locs) for a in app.assumptions_ru)]
        )
        return validate_moment(
            ValidatedMoment(
                id=card.candidate_id,
                scene_id=card.scene_id,
                title_ru=card.title_ru,
                reason_ru=card.reason_ru,
                event_ru=card.event_ru,
                prompt_en=prompt_en,
                insert_after_block_id=insert_after,
                anchors=resolved_anchors,
                character_descriptions=final_chars,
                location_descriptions=final_locs,
                assumptions_ru=assumptions,
                caption_en=caption_en,
            ),
            snapshot=snapshot,
            section=section,
            scene_start_block_id=card.scene_start_block_id,
            scene_end_block_id=card.scene_end_block_id,
            registry=registry,
            event_position_key=card.event_position_key,
            anchored_appearances=anchored_appearances,
            style_profile=style_profile,
            allowed_names=allowed_names,
        )

    def _accept_chapter_plan(
        self,
        tx: UnitOfWork,
        generation: IllustrationGeneration,
        snapshot: IllustrationSourceSnapshot,
        chapter_scope: IllustrationScope,
        plan: ChapterIllustrationPlan,
        *,
        id_factory: Callable[[], str],
    ) -> None:
        chapter_payload = plan.to_dict()
        output_sha = canonical_sha(chapter_payload)
        mirror_payload = encode_illustration_pass(plan)
        pass_mirror = (
            AnalysisPassResult(
                id=id_factory(),
                book_id=generation.book_id,
                section_id=plan.section_id,
                pass_kind=AnalysisPassKind.ILLUSTRATION_PREP,
                scope_key=generation.id,
                input_sha256=chapter_scope.input_sha256,
                output_sha256=canonical_sha(mirror_payload),
                conditions_id=snapshot.conditions_id,
                attempt_id=None,
                payload=mirror_payload,
            )
            if snapshot.conditions_id is not None
            else None
        )
        tx.illustrations.accept_scope(
            chapter_scope.id,
            attempt_id=None,
            expected_input_sha256=chapter_scope.input_sha256,
            payload=chapter_payload,
            output_sha256=output_sha,
            summary={"moment_count": len(plan.moments)},
            pass_mirror=pass_mirror,
        )
        section_children = [
            s
            for s in tx.illustrations.list_scopes(generation.id, section_id=plan.section_id)
            if s.stage is not IllustrationScopeStage.CHAPTER
        ]
        pending_children = [
            s for s in section_children if s.state is IllustrationScopeState.PENDING
        ]
        skip_scopes_and_supersede_tasks(tx, generation.book_id, pending_children)
        failed_child_ids = [
            s.id for s in section_children if s.state is IllustrationScopeState.FAILED
        ]
        supersede_tasks_for_scopes(tx, generation.book_id, failed_child_ids)
        self._maybe_mark_generation_ready(tx, generation)
        finalize_generation_state_in_tx(tx, generation.book_id, generation.id)

    async def _run_render_scope_task(self, task: ProcessingTask) -> None:
        scope_id = task.scope_id
        if not scope_id:
            return
        book_id = task.book_id
        generation_id = task.operation_id.split(":", 1)[0]

        repair_summary: str | None = None
        repairs_used = 0
        activation_calls_used = 0
        first_call = True
        notify_after = False

        while True:
            with self._uow.transaction() as tx:
                scope = tx.illustrations.get_scope(scope_id)
                if scope is None or scope.generation_id != generation_id:
                    return
                head = tx.illustrations.get_head(book_id)
                gen = tx.illustrations.get_generation(book_id, generation_id)
                if (
                    gen is None
                    or head.active_generation_id != gen.id
                    or gen.state is IllustrationGenerationState.REVOKED
                ):
                    if not first_call:
                        self._abort_stale_running_scope(
                            tx,
                            scope,
                            task_id=task.id,
                            book_id=book_id,
                            generation_id=generation_id,
                            reason_code=IllustrationReasonCode.STALE_ATTEMPT.value,
                        )
                    return
                revision = tx.illustrations.get_settings(book_id, gen.settings_id)
                if stop_unsupported_generation_in_tx(
                    tx,
                    gen,
                    policy_version=(
                        revision.settings.policy.policy_version if revision is not None else None
                    ),
                ):
                    return
                if (
                    revision is None
                    or head.settings_id != revision.id
                    or not revision.settings.enabled
                ):
                    if not first_call:
                        stale_code = (
                            IllustrationReasonCode.CHANNEL_DISABLED.value
                            if revision is not None and not revision.settings.enabled
                            else IllustrationReasonCode.SETTINGS_CHANGED.value
                        )
                        self._abort_stale_running_scope(
                            tx,
                            scope,
                            task_id=task.id,
                            book_id=book_id,
                            generation_id=generation_id,
                            reason_code=stale_code,
                        )
                    return
                snapshot = self._source.snapshot(tx, book_id)
                if (
                    not snapshot.compatible
                    or (snapshot.source_sha256 is not None and snapshot.source_sha256 != gen.source_sha256)
                    or (
                        gen.manifest_sha256 is not None
                        and snapshot.manifest_sha256 != gen.manifest_sha256
                    )
                ):
                    revoke_active_in_transaction(
                        tx, book_id, reason_code=IllustrationReasonCode.SOURCE_CHANGED.value
                    )
                    self._supersede_task(tx, task.id)
                    return

                section_id = scope.section_id
                if section_id is None:
                    return

                if first_call:
                    ch_scopes = tx.illustrations.list_scopes(
                        gen.id, stage=IllustrationScopeStage.CHAPTER, section_id=section_id
                    )
                    if (
                        scope.state is IllustrationScopeState.SKIPPED
                        or any(s.state is IllustrationScopeState.ACCEPTED for s in ch_scopes)
                    ):
                        if scope.state is IllustrationScopeState.PENDING:
                            skip_scopes_and_supersede_tasks(tx, book_id, [scope])
                        self._supersede_task(tx, task.id)
                        finalize_generation_state_in_tx(tx, book_id, gen.id)
                        return

                if first_call and scope.state is IllustrationScopeState.PENDING:
                    reusable = tx.illustrations.find_reusable_scope(
                        book_id, stage=scope.stage, input_sha256=scope.input_sha256
                    )
                    if (
                        reusable is not None
                        and _can_reuse_render_scope_payload(
                            scope.stage,
                            revision.settings.policy,
                            reusable,
                            target_summary=scope.summary,
                        )
                    ):
                        assert reusable.payload is not None and reusable.output_sha256 is not None
                        reused_payload, reused_sha = (
                            _recompose_anchored_prompt_payload(
                                reusable.payload,
                                scope.summary.get("characters", ()),
                                revision.settings.style,
                            )
                            if (
                                scope.stage is IllustrationScopeStage.PROMPT
                                and revision.settings.policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
                            )
                            else (reusable.payload, reusable.output_sha256)
                        )
                        tx.illustrations.accept_scope(
                            scope.id,
                            attempt_id=None,
                            expected_input_sha256=scope.input_sha256,
                            payload=reused_payload,
                            output_sha256=reused_sha,
                            summary={**thaw(scope.summary), "reused_from_scope_id": reusable.id},
                        )
                        if self._advance_chapter_rendering(
                            tx, gen, revision, snapshot, section_id, id_factory=self._id_factory
                        ):
                            notify_after = True
                        else:
                            finalize_generation_state_in_tx(tx, book_id, gen.id)
                        self._mark_task_succeeded(tx, task.id)
                        break

                policy = revision.settings.policy
                try:
                    if first_call:
                        attempt = tx.illustrations.claim_scope(
                            scope.id,
                            task_id=task.id,
                            expected_generation_id=gen.id,
                            max_calls=policy.max_calls_per_scope_activation,
                        )
                    else:
                        attempt = tx.illustrations.begin_next_attempt(
                            scope.id,
                            task_id=task.id,
                            expected_generation_id=gen.id,
                            max_calls=policy.max_calls_per_scope_activation,
                        )
                except IllustrationOwnershipError:
                    return
                except IllustrationLimitError as limit_err:
                    tx.illustrations.fail_scope(
                        scope.id, attempt_id=None, reason_code=limit_err.reason_code
                    )
                    self._mark_task_failed(tx, task.id, limit_err.reason_code)
                    notify_after = self._advance_after_prompt_failure(
                        tx, book_id=book_id, generation_id=gen.id, scope_id=scope.id, reason_code=limit_err.reason_code
                    )
                    break

                if gen.state is IllustrationGenerationState.QUEUED:
                    tx.illustrations.update_generation_state(
                        book_id, gen.id, state=IllustrationGenerationState.RUNNING, reason_code=None
                    )
                gen_number = gen.generation_number
                assigned_model = revision.settings.model_for_stage(scope.stage)

            first_call = False
            activation_calls_used += 1

            sizer = self._runtime.sizer_for(
                revision, LLMCallStage.ILLUSTRATION_CHAPTER, scope_stage=scope.stage
            )
            request = IllustrationContext.build(
                scope,
                snapshot,
                revision.settings,
                repair_summary=repair_summary,
                attempt_id=attempt.id,
                generation_number=gen_number,
                assigned_model=assigned_model,
            )
            wire = sizer.measure(request)
            if wire.size_bytes > policy.max_request_bytes:
                with self._uow.transaction() as tx:
                    tx.illustrations.release_reserved_call(
                        attempt.id, reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value
                    )
                    tx.illustrations.fail_scope(
                        scope.id,
                        attempt_id=None,
                        reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                    )
                    self._mark_task_failed(
                        tx, task.id, IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value
                    )
                    notify_after = self._advance_after_prompt_failure(
                        tx, book_id=book_id, generation_id=generation_id, scope_id=scope.id,
                        reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                    )
                break

            try:
                client = self._runtime.client_for(
                    revision, LLMCallStage.ILLUSTRATION_CHAPTER, scope_stage=scope.stage
                )
            except IllustrationError as route_err:
                with self._uow.transaction() as tx:
                    tx.illustrations.release_reserved_call(
                        attempt.id, reason_code=route_err.reason_code
                    )
                    tx.illustrations.fail_scope(
                        scope.id, attempt_id=None, reason_code=route_err.reason_code
                    )
                    self._mark_task_failed(tx, task.id, route_err.reason_code)
                    notify_after = self._advance_after_prompt_failure(
                        tx, book_id=book_id, generation_id=generation_id, scope_id=scope.id, reason_code=route_err.reason_code
                    )
                break

            with self._uow.transaction() as tx:
                head = tx.illustrations.get_head(book_id)
                gen = tx.illustrations.get_generation(book_id, generation_id)
                if (
                    gen is None
                    or head.active_generation_id != gen.id
                    or head.settings_id != revision.id
                    or gen.state is IllustrationGenerationState.REVOKED
                ):
                    try:
                        tx.illustrations.release_reserved_call(
                            attempt.id, reason_code=IllustrationReasonCode.STALE_ATTEMPT.value
                        )
                    except IllustrationOwnershipError:
                        pass
                    return
                if stop_unsupported_generation_in_tx(
                    tx, gen, policy_version=revision.settings.policy.policy_version
                ):
                    return
                try:
                    tx.illustrations.mark_attempt_sent(
                        attempt.id,
                        request_sha256=wire.sha256,
                        request_meta={
                            "stage": scope.stage.value,
                            "model": assigned_model,
                            "wire_bytes": wire.size_bytes,
                            "repair_turn": repairs_used,
                        },
                    )
                except IllustrationOwnershipError:
                    return

            response: LLMResponse[Any] | None = None
            validation: _ValidationOutcome | None = None
            call_error: Exception | None = None
            try:
                response = await client.generate(request)
                if response.truncated:
                    raise LLMResponseFormatError(
                        "ответ модели усечён по лимиту токенов", truncated=True
                    )
                validation = self._validate_render_response(scope, response.payload, revision)
            except Exception as err:
                call_error = err

            if call_error is not None:
                if response is not None:
                    record_rejection(self._uow, response, call_error)
                if is_context_limit_error(call_error):
                    self._finalize_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                    )
                    return
                if is_truncated_error(call_error):
                    if self._can_continue_activation(
                        activation_calls_used, scope.id, book_id, policy
                    ):
                        with self._uow.transaction() as tx:
                            tx.illustrations.record_attempt_outcome(
                                attempt.id,
                                state=IllustrationAttemptState.FAILED,
                                outcome={
                                    "reason_code": IllustrationReasonCode.PROVIDER_TRUNCATED.value
                                },
                            )
                        repair_summary = (
                            "Предыдущий ответ был обрезан по длине. "
                            "Верни компактный валидный JSON без повторов и лишних пробелов."
                        )
                        continue
                    self._finalize_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.PROVIDER_TRUNCATED.value,
                    )
                    return
                if is_transient_error(call_error):
                    if self._can_continue_activation(activation_calls_used, scope.id, book_id, policy):
                        with self._uow.transaction() as tx:
                            tx.illustrations.record_attempt_outcome(
                                attempt.id,
                                state=IllustrationAttemptState.FAILED,
                                outcome={"reason_code": IllustrationReasonCode.PROVIDER_ERROR.value},
                            )
                        decision = self._retry_policy.decide(
                            call_error, attempts=activation_calls_used
                        )
                        await self._sleep(decision.backoff_seconds)
                        continue
                    self._finalize_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.PROVIDER_ERROR.value,
                    )
                    return
                if isinstance(call_error, LLMResponseFormatError):
                    err_detail = str(call_error)
                    if (
                        repairs_used < policy.max_repair_turns
                        and self._can_continue_activation(activation_calls_used, scope.id, book_id, policy)
                    ):
                        with self._uow.transaction() as tx:
                            tx.illustrations.record_attempt_outcome(
                                attempt.id,
                                state=IllustrationAttemptState.REJECTED,
                                outcome={
                                    "reason_code": IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                                    "detail": compact_safe_detail(err_detail, max_bytes=256),
                                },
                            )
                        repairs_used += 1
                        repair_summary = err_detail
                        continue
                    self._finalize_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                        detail=err_detail,
                    )
                    return
                fallback_reason = (
                    IllustrationReasonCode.ROUTE_UNAVAILABLE.value
                    if is_incompatible_route_error(call_error)
                    else IllustrationReasonCode.PROVIDER_ERROR.value
                )
                self._finalize_failure(
                    book_id=book_id,
                    generation_id=generation_id,
                    task_id=task.id,
                    scope_id=scope.id,
                    attempt_id=attempt.id,
                    reason_code=fallback_reason,
                )
                return

            assert validation is not None
            if not validation.ok:
                detail_text = validation.repair_reason
                if response is not None:
                    record_rejection(self._uow, response, ResultValidationError(detail_text))
                if (
                    repairs_used < policy.max_repair_turns
                    and self._can_continue_activation(activation_calls_used, scope.id, book_id, policy)
                ):
                    with self._uow.transaction() as tx:
                        tx.illustrations.record_attempt_outcome(
                            attempt.id,
                            state=IllustrationAttemptState.REJECTED,
                            outcome={
                                "reason_code": validation.reason_code,
                                "detail": compact_safe_detail(detail_text, max_bytes=256),
                            },
                        )
                    repairs_used += 1
                    repair_summary = detail_text
                    continue
                self._finalize_failure(
                    book_id=book_id,
                    generation_id=generation_id,
                    task_id=task.id,
                    scope_id=scope.id,
                    attempt_id=attempt.id,
                    reason_code=validation.reason_code,
                    detail=detail_text,
                )
                return

            assert validation.payload is not None
            output_sha256 = canonical_sha(validation.payload)
            with self._uow.transaction() as tx:
                head = tx.illustrations.get_head(book_id)
                gen = tx.illustrations.get_generation(book_id, generation_id)
                cur_rev = tx.illustrations.get_settings(book_id, revision.id)
                stale_reason: str | None = None
                if gen is None or gen.state is IllustrationGenerationState.REVOKED:
                    stale_reason = IllustrationReasonCode.STALE_ATTEMPT.value
                elif head.active_generation_id != gen.id or head.settings_id != revision.id:
                    stale_reason = IllustrationReasonCode.SETTINGS_CHANGED.value
                elif cur_rev is None or not cur_rev.settings.enabled:
                    stale_reason = IllustrationReasonCode.CHANNEL_DISABLED.value
                elif cur_rev.settings.policy.policy_version != ILLUSTRATION_POLICY_VERSION:
                    stop_unsupported_generation_in_tx(
                        tx, gen, policy_version=cur_rev.settings.policy.policy_version
                    )
                    stale_reason = IllustrationReasonCode.STALE_ATTEMPT.value
                else:
                    cur_snap = self._source.snapshot(tx, book_id)
                    if (
                        not cur_snap.compatible
                        or (cur_snap.source_sha256 is not None and cur_snap.source_sha256 != gen.source_sha256)
                        or (
                            gen.manifest_sha256 is not None
                            and cur_snap.manifest_sha256 != gen.manifest_sha256
                        )
                    ):
                        stale_reason = IllustrationReasonCode.SOURCE_CHANGED.value

                if stale_reason is not None:
                    tx.illustrations.record_attempt_outcome(
                        attempt.id,
                        state=IllustrationAttemptState.STALE,
                        outcome={"reason_code": stale_reason},
                    )
                    finalize_response(self._uow, response, "stale", transaction=tx)
                    if stale_reason == IllustrationReasonCode.SOURCE_CHANGED.value:
                        revoke_active_in_transaction(
                            tx, book_id, reason_code=IllustrationReasonCode.SOURCE_CHANGED.value
                        )
                    elif stale_reason != IllustrationReasonCode.STALE_ATTEMPT.value:
                        try:
                            tx.illustrations.fail_scope(
                                scope.id, attempt_id=None, reason_code=stale_reason
                            )
                        except IllustrationOwnershipError:
                            pass
                        finalize_generation_state_in_tx(
                            tx, book_id, generation_id, fallback_reason=stale_reason
                        )
                    self._supersede_task(tx, task.id)
                    return

                try:
                    tx.illustrations.accept_scope(
                        scope.id,
                        attempt_id=attempt.id,
                        expected_input_sha256=scope.input_sha256,
                        payload=validation.payload,
                        output_sha256=output_sha256,
                        summary=scope.summary,
                    )
                except IllustrationOwnershipError:
                    tx.illustrations.record_attempt_outcome(
                        attempt.id,
                        state=IllustrationAttemptState.STALE,
                        outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                    )
                    finalize_response(self._uow, response, "stale", transaction=tx)
                    return

                finalize_response(self._uow, response, "accepted", transaction=tx)

                assert gen is not None
                if self._advance_chapter_rendering(
                    tx, gen, revision, cur_snap, section_id, id_factory=self._id_factory
                ):
                    notify_after = True
                else:
                    finalize_generation_state_in_tx(tx, book_id, gen.id)
                self._mark_task_succeeded(tx, task.id)
                break

        if notify_after and self._notify_work_available is not None:
            self._notify_work_available()

    def _validate_render_response(
        self,
        scope: IllustrationScope,
        payload: Any,
        revision: IllustrationSettingsRevision,
    ) -> _ValidationOutcome:
        if scope.stage is IllustrationScopeStage.FACT_SCOPE:
            if not isinstance(payload, IllustrationFactScopeResponse):
                return _ValidationOutcome(ok=False, repair_reason="ожидался ответ отбора фактов")
            expected_event_id = str(scope.summary.get("moment_id", ""))
            if payload.event_id != expected_event_id:
                return _ValidationOutcome(
                    ok=False, repair_reason=f"event_id должен быть {expected_event_id}"
                )
            valid_fids = set(str(fid) for fid in scope.summary.get("valid_fact_ids", ()))
            running_fids = set(str(fid) for fid in scope.summary.get("running_applicable_ids", ()))
            allowed = valid_fids | running_fids
            max_app = int(scope.summary.get("max_applicable_fact_ids", _MAX_APPLICABLE_FACTS))
            if len(payload.applicable_fact_ids) > max_app:
                return _ValidationOutcome(
                    ok=False, repair_reason=f"не более {max_app} applicable_fact_ids"
                )
            if any(fid not in allowed for fid in payload.applicable_fact_ids):
                return _ValidationOutcome(
                    ok=False, repair_reason="applicable_fact_ids содержит неизвестный или будущий fact_id"
                )
            if any(fid not in allowed for fid in payload.excluded_fact_ids):
                return _ValidationOutcome(
                    ok=False, repair_reason="excluded_fact_ids содержит неизвестный fact_id"
                )
            if set(payload.applicable_fact_ids) & set(payload.excluded_fact_ids):
                return _ValidationOutcome(
                    ok=False,
                    repair_reason="один и тот же fact_id не может быть одновременно в applicable и excluded",
                )
            if has_cyrillic(payload.compact_description_en):
                return _ValidationOutcome(
                    ok=False,
                    repair_reason="compact_description_en должен быть написан строго на английском языке без кириллицы",
                )
            if revision.settings.style == ILLUSTRATION_STYLE_MONOCHROME_INK:
                raw_names = scope.summary.get("entity_names")
                if isinstance(raw_names, (list, tuple)):
                    entity_names = [
                        str(n).strip()
                        for n in raw_names
                        if n is not None and str(n).strip()
                    ]
                else:
                    entity_names = []
                if not entity_names:
                    fallback_name = scope.summary.get("entity_name")
                    if fallback_name is not None and str(fallback_name).strip():
                        entity_names = [str(fallback_name).strip()]
                color_word = find_monochrome_color_word(
                    payload.compact_description_en,
                    allowed_names=entity_names,
                    strict_palette=False,
                )
                if color_word is not None:
                    return _ValidationOutcome(
                        ok=False,
                        repair_reason=(
                            f"для стиля monochrome_ink в compact_description_en нельзя использовать "
                            f"название цвета ({color_word}); передай признак через светлоту, контраст и фактуру"
                        ),
                    )
            return _ValidationOutcome(
                ok=True,
                payload={
                    "schema_version": 1,
                    "event_id": payload.event_id,
                    "applicable_fact_ids": list(dict.fromkeys(payload.applicable_fact_ids)),
                    "excluded_fact_ids": list(dict.fromkeys(payload.excluded_fact_ids)),
                    "compact_description_ru": payload.compact_description_ru.strip(),
                    "compact_description_en": payload.compact_description_en.strip(),
                    "assumptions_ru": list(
                        filter_non_assumption_placeholders(payload.assumptions_ru)
                    ),
                },
            )

        if scope.stage is IllustrationScopeStage.PROMPT:
            if revision.settings.policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY:
                if not isinstance(payload, IllustrationPromptV2Response):
                    return _ValidationOutcome(ok=False, repair_reason="ожидалась композиция v2")
                named_fields = (
                    ("action_en", payload.action_en),
                    ("staging_en", payload.staging_en),
                    ("setting_en", payload.setting_en),
                    ("camera_en", payload.camera_en),
                    ("lighting_en", payload.lighting_en),
                )
                sentences: list[str] = []
                for field_name, value in named_fields:
                    sentence = value.strip()
                    if not sentence:
                        return _ValidationOutcome(
                            ok=False,
                            repair_reason=f"поле {field_name} не должно быть пустым",
                        )
                    sentence = re.sub(r"\.{2,}$", ".", sentence)
                    sentences.append(sentence if sentence[-1] in ".!?" else sentence + ".")
                composition = " ".join(sentences)
                characters = scope.summary["characters"]
                expected = {str(index) for index in range(1, len(characters) + 1)}
                referenced = set(re.findall(r"\bsubjects?\s+(\d+)\b", composition, re.IGNORECASE))
                if not referenced <= expected:
                    return _ValidationOutcome(ok=False, repair_reason="используй только переданные метки участников")
                for field_name, value in named_fields:
                    if has_cyrillic(value):
                        return _ValidationOutcome(
                            ok=False,
                            repair_reason=(
                                f"в поле {field_name} обнаружена кириллица; "
                                "пиши композицию строго на английском языке"
                            ),
                        )
                for field_name, value in named_fields:
                    bubble_term = find_speech_bubble_term(value)
                    if bubble_term is not None:
                        return _ValidationOutcome(
                            ok=False,
                            repair_reason=(
                                f"в поле {field_name} запрещены комиксные облачка и надписи ({bubble_term}); "
                                "опиши сцену визуально без речевых облачков и текста"
                            ),
                        )
                is_monochrome = revision.settings.style == ILLUSTRATION_STYLE_MONOCHROME_INK
                if is_monochrome:
                    for field_name, value in named_fields:
                        color_word = find_monochrome_color_word(
                            value, allowed_names=(), strict_palette=False
                        )
                        if color_word is not None:
                            return _ValidationOutcome(
                                ok=False,
                                repair_reason=(
                                    f"в поле {field_name} для стиля monochrome_ink запрещён хроматический цвет ({color_word}); "
                                    "используй только светотень, контраст и фактуру туши"
                                ),
                            )
                for field_name, value in named_fields:
                    appearance_term = find_disallowed_appearance_in_composition(value)
                    if appearance_term is not None:
                        return _ValidationOutcome(
                            ok=False,
                            repair_reason=(
                                f"в поле {field_name} запрещено описывать внешность, возраст или одежду участников ({appearance_term}); "
                                "передай только действие, позу, эмоции, реквизит и окружение"
                            ),
                        )
                if _summary_is_confirmed_night(scope.summary):
                    for field_name, value in (
                        ("setting_en", payload.setting_en),
                        ("lighting_en", payload.lighting_en),
                    ):
                        daylight_term = find_daylight_contradiction_in_night_scene(value)
                        if daylight_term is not None:
                            return _ValidationOutcome(
                                ok=False,
                                repair_reason=(
                                    f"в поле {field_name} для подтверждённой ночной сцены недопустима "
                                    f"дневная или пасмурно-дневная формулировка ({daylight_term}); "
                                    "передай ночное небо, темноту и реальные источники света сцены"
                                ),
                            )
                caption_en = " ".join(payload.caption_en.split()).strip()
                caption_err = _validate_caption_en(
                    caption_en,
                    forbidden_caption_names=_summary_forbidden_caption_names(scope.summary),
                    participant_proper_names=_summary_caption_participant_names(scope.summary),
                )
                if caption_err is not None:
                    return _ValidationOutcome(ok=False, repair_reason=caption_err)
                return _ValidationOutcome(ok=True, payload={
                    "schema_version": 2,
                    "moment_id": scope.summary["moment_id"],
                    "scene_composition_en": composition,
                    "caption_en": caption_en,
                    "prompt_en": compose_monochrome_prompt(
                        composition, characters, revision.settings.style, verbatim_appearances=True,
                    ),
                })
            if not isinstance(payload, IllustrationPromptResponse):
                return _ValidationOutcome(ok=False, repair_reason="ожидался ответ композиции промта")
            expected_mid = str(scope.summary.get("moment_id", ""))
            if payload.moment_id != expected_mid:
                return _ValidationOutcome(
                    ok=False, repair_reason=f"moment_id должен быть {expected_mid}"
                )
            allowed_fids = set(str(fid) for fid in scope.summary.get("allowed_fact_ids", ()))
            allowed_dkeys = set(str(k) for k in scope.summary.get("allowed_design_keys", ()))
            if any(fid not in allowed_fids for fid in payload.used_fact_ids):
                return _ValidationOutcome(
                    ok=False, repair_reason="used_fact_ids содержит недопустимый или будущий fact_id"
                )
            if any(dk not in allowed_dkeys for dk in payload.used_design_keys):
                return _ValidationOutcome(
                    ok=False, repair_reason="used_design_keys содержит неизвестный ключ дизайна"
                )
            if has_cyrillic(payload.scene_composition_en):
                return _ValidationOutcome(
                    ok=False,
                    repair_reason="scene_composition_en должен быть написан строго на английском языке без кириллицы",
                )
            bubble_term = find_speech_bubble_term(payload.scene_composition_en)
            if bubble_term is not None:
                return _ValidationOutcome(
                    ok=False,
                    repair_reason=(
                        f"в scene_composition_en запрещены комиксные речевые облачка и подписи ({bubble_term}); "
                        "опиши сцену и эмоции героев чисто визуально без речевых облачков и надписей"
                    ),
                )
            if revision.settings.style == ILLUSTRATION_STYLE_MONOCHROME_INK:
                raw_names = scope.summary.get("entity_names")
                if isinstance(raw_names, (list, tuple)):
                    entity_names = [
                        str(n).strip()
                        for n in raw_names
                        if n is not None and str(n).strip()
                    ]
                else:
                    entity_names = []
                color_word = find_monochrome_color_word(
                    payload.scene_composition_en,
                    allowed_names=entity_names,
                    strict_palette=False,
                )
                if color_word is not None:
                    return _ValidationOutcome(
                        ok=False,
                        repair_reason=(
                            f"для стиля monochrome_ink в scene_composition_en нельзя использовать "
                            f"название цвета ({color_word}); передай различия через светлоту, контраст и фактуру"
                        ),
                    )
            base_characters = [
                IllustrationAppearance.from_dict(c) for c in scope.summary.get("characters", ())
            ]
            base_locations = [
                IllustrationAppearance.from_dict(loc) for loc in scope.summary.get("locations", ())
            ]
            raw_traits_by_key = scope.summary.get("design_traits_by_key")
            design_traits_by_key = (
                raw_traits_by_key if isinstance(raw_traits_by_key, Mapping) else None
            )
            raw_fallback_eids = scope.summary.get("base_fallback_entity_ids", ())
            fallback_eids = (
                tuple(str(eid) for eid in raw_fallback_eids)
                if isinstance(raw_fallback_eids, (list, tuple))
                else ()
            )
            depicted = payload.depicted_entity_ids
            if depicted is not None:
                if len(depicted) != len(set(depicted)):
                    return _ValidationOutcome(
                        ok=False,
                        repair_reason="depicted_entity_ids содержит дублирующиеся entity_id",
                    )
                allowed_entity_ids = {
                    app.entity_id for app in (*base_characters, *base_locations)
                }
                depicted_set = set(depicted)
                unknown_depicted = [eid for eid in depicted if eid not in allowed_entity_ids]
                if unknown_depicted:
                    return _ValidationOutcome(
                        ok=False,
                        repair_reason=(
                            "depicted_entity_ids содержит неизвестный entity_id: "
                            f"{', '.join(unknown_depicted)}"
                        ),
                    )
                fact_owners: dict[str, set[str]] = {}
                for app in (*base_characters, *base_locations):
                    for fid in app.fact_ids:
                        fact_owners.setdefault(fid, set()).add(app.entity_id)
                for fid in payload.used_fact_ids:
                    owners = fact_owners.get(fid)
                    if owners and not (owners & depicted_set):
                        return _ValidationOutcome(
                            ok=False,
                            repair_reason=(
                                f"used_fact_ids содержит факт {fid} сущности, "
                                "не указанной в depicted_entity_ids"
                            ),
                        )
                for dk in payload.used_design_keys:
                    owner_eid: str | None = None
                    if design_traits_by_key is not None and isinstance(
                        design_traits_by_key.get(dk), Mapping
                    ):
                        owner_eid = (
                            str(design_traits_by_key[dk].get("entity_id", "")).strip() or None
                        )
                    if owner_eid is None and ":" in dk:
                        owner_eid = dk.split(":", 1)[0].strip() or None
                    if owner_eid and owner_eid not in depicted_set:
                        return _ValidationOutcome(
                            ok=False,
                            repair_reason=(
                                f"used_design_keys содержит ключ {dk} сущности, "
                                "не указанной в depicted_entity_ids"
                            ),
                        )
                base_characters = [c for c in base_characters if c.entity_id in depicted_set]
                base_locations = [loc for loc in base_locations if loc.entity_id in depicted_set]

            characters, locations = _materialize_appearances_for_prompt(
                base_characters,
                base_locations,
                design_traits_by_key,
                payload.used_design_keys,
                base_fallback_entity_ids=fallback_eids,
            )
            try:
                prompt_en = compose_monochrome_prompt(
                    payload.scene_composition_en,
                    [*characters, *locations],
                    revision.settings.style,
                )
            except IllustrationValidationError as err:
                return _ValidationOutcome(ok=False, repair_reason=str(err))
            accepted_payload: dict[str, Any] = {
                "schema_version": 1,
                "moment_id": payload.moment_id,
                "scene_composition_en": payload.scene_composition_en.strip(),
                "prompt_en": prompt_en,
                "used_fact_ids": list(dict.fromkeys(payload.used_fact_ids)),
                "used_design_keys": list(dict.fromkeys(payload.used_design_keys)),
                "assumptions_ru": list(
                    filter_non_assumption_placeholders(payload.assumptions_ru)
                ),
            }
            if depicted is not None:
                accepted_payload["depicted_entity_ids"] = list(depicted)
            return _ValidationOutcome(ok=True, payload=accepted_payload)

        return _ValidationOutcome(ok=False, repair_reason="неподдерживаемый этап рендера")

    def _finalize_failure(
        self,
        *,
        book_id: str,
        generation_id: str,
        task_id: str,
        scope_id: str,
        attempt_id: str,
        reason_code: str,
        detail: str | None = None,
    ) -> None:
        outcome = (
            {
                "reason_code": reason_code,
                "detail": compact_safe_detail(detail, max_bytes=256),
            }
            if detail and detail.strip()
            else None
        )
        with self._uow.transaction() as tx:
            try:
                tx.illustrations.fail_scope(
                    scope_id,
                    attempt_id=attempt_id,
                    reason_code=reason_code,
                    outcome=outcome,
                )
            except IllustrationOwnershipError:
                tx.illustrations.record_attempt_outcome(
                    attempt_id,
                    state=IllustrationAttemptState.STALE,
                    outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                )
                return
            self._mark_task_failed(tx, task_id, reason_code)
            notify = self._advance_after_prompt_failure(
                tx, book_id=book_id, generation_id=generation_id, scope_id=scope_id, reason_code=reason_code
            )
        if notify and self._notify_work_available is not None:
            self._notify_work_available()

    def _advance_after_prompt_failure(
        self, tx: UnitOfWork, *, book_id: str, generation_id: str, scope_id: str, reason_code: str,
    ) -> bool:
        return advance_section_after_scope_failure(
            tx,
            book_id=book_id,
            generation_id=generation_id,
            scope_id=scope_id,
            stage=IllustrationScopeStage.PROMPT,
            reason_code=reason_code,
            source_snapshot_fn=self._source.snapshot,
            advance_fn=lambda t, g, r, sn, sid: self._advance_chapter_rendering(
                t, g, r, sn, sid, id_factory=self._id_factory
            ),
        )

    def _can_continue_activation(
        self,
        activation_calls_used: int,
        scope_id: str,
        book_id: str,
        policy: IllustrationPolicy,
    ) -> bool:
        if activation_calls_used >= policy.max_calls_per_scope_activation:
            return False
        with self._uow.transaction() as tx:
            scope = tx.illustrations.get_scope(scope_id)
            if scope is None:
                return False
            gen = tx.illustrations.get_generation(book_id, scope.generation_id)
            if gen is None:
                return False
            return (gen.calls_reserved + gen.calls_sent) < policy.max_calls_per_generation

    @staticmethod
    def _maybe_mark_generation_ready(
        tx: UnitOfWork,
        generation: IllustrationGeneration,
    ) -> None:
        chapter_scopes = tx.illustrations.list_scopes(
            generation.id, stage=IllustrationScopeStage.CHAPTER
        )
        if not chapter_scopes:
            return
        requested_set = set(generation.requested_sections)
        requested_scopes = [
            s for s in chapter_scopes if s.section_id in requested_set or s.state is IllustrationScopeState.SKIPPED
        ]
        if not requested_scopes:
            return
        if all(
            s.state in {IllustrationScopeState.ACCEPTED, IllustrationScopeState.SKIPPED}
            for s in chapter_scopes
        ) and all(
            any(s.section_id == sid and s.state in {IllustrationScopeState.ACCEPTED, IllustrationScopeState.SKIPPED} for s in chapter_scopes)
            for sid in requested_set
        ):
            tx.illustrations.update_generation_state(
                generation.book_id,
                generation.id,
                state=IllustrationGenerationState.READY,
                reason_code=None,
            )

    @staticmethod
    def _mark_task_succeeded(tx: UnitOfWork, task_id: str) -> None:
        task = tx.tasks.get(task_id)
        if task is None:
            return
        if task.status.value == "pending":
            task = task.start()
        if task.status.value == "running":
            tx.tasks.save(task.succeed())

    @staticmethod
    def _mark_task_failed(tx: UnitOfWork, task_id: str, reason_code: str) -> None:
        task = tx.tasks.get(task_id)
        if task is None:
            return
        if task.status.value == "pending":
            task = task.start()
        if task.status.value == "running":
            err_type = (
                ErrorType.CONFIGURATION
                if reason_code in {
                    IllustrationReasonCode.ROUTE_UNAVAILABLE.value,
                    IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                    IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                    IllustrationReasonCode.SCOPE_LIMIT_EXHAUSTED.value,
                    IllustrationReasonCode.CALL_LIMIT_EXHAUSTED.value,
                }
                else ErrorType.MODEL_OUTPUT
                if reason_code in {
                    IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                    IllustrationReasonCode.PROVIDER_TRUNCATED.value,
                }
                else ErrorType.PERMANENT
            )
            tx.tasks.save(task.fail(TaskError(type=err_type, message=reason_code)))

    @staticmethod
    def _supersede_task(tx: UnitOfWork, task_id: str) -> None:
        task = tx.tasks.get(task_id)
        if task is not None and task.status.value in {"pending", "running", "failed"}:
            tx.tasks.save(task.supersede())

    @staticmethod
    def _abort_stale_running_scope(
        tx: UnitOfWork,
        scope: IllustrationScope,
        *,
        task_id: str,
        book_id: str,
        generation_id: str,
        reason_code: str,
    ) -> None:
        if scope.state is IllustrationScopeState.RUNNING:
            try:
                tx.illustrations.fail_scope(
                    scope.id, attempt_id=None, reason_code=reason_code
                )
            except IllustrationOwnershipError:
                pass
            finalize_generation_state_in_tx(
                tx, book_id, generation_id, fallback_reason=reason_code
            )
        IllustrationChapter._supersede_task(tx, task_id)

    @staticmethod
    def _refresh_generation_state(
        tx: UnitOfWork,
        book_id: str,
        generation_id: str,
        reason_code: str,
    ) -> None:
        finalize_generation_state_in_tx(
            tx, book_id, generation_id, fallback_reason=reason_code
        )


__all__ = [
    "IllustrationChapter",
    "resolve_moments_with_shortlist_fallback",
]
