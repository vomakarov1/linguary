"""Structural completeness validation against final visible help bodies."""
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import re

from linguary.application.retry_policy import ResultValidationError
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    DocumentBlock,
    DomainError,
    without_footnote_markers,
)
from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key
from linguary.domain.inline_markup import strip_inline_italics
from linguary.domain.llm_log import Violation


def _validation_error(
    message: str,
    *,
    rule_code: str = 'content_plan',
    block_ids: Iterable[str] = (),
) -> ResultValidationError:
    local_blocks = tuple(dict.fromkeys(b for b in block_ids if b))
    violation = (
        Violation(
            rule_code,
            'translation_unit',
            scope='local',
            block_ids=local_blocks,
            safe_message=message,
        )
        if local_blocks
        else None
    )
    return ResultValidationError(message, violation=violation)


@dataclass(frozen=True, slots=True)
class Artifact:
    kind: str
    block_id: str
    key: str
    body: str
    quotes: tuple[str, ...]


def artifact_catalog(results, before_you_read, owner_block_ids):
    artifacts = []
    def add(kind, owner, content, body, quotes):
        artifacts.append(Artifact(kind, owner, artifact_key(kind, owner, content), body or '', quotes))
    for owner in owner_block_ids:
        for entry in before_you_read:
            add('before_you_read.explanation', owner, dict(expression=entry.expression, explanation=entry.explanation), entry.explanation, (entry.expression,))
    for result in results:
        for note in result.language_notes:
            add('language_note.note', note.block_id, dict(original_excerpt=note.original_excerpt, note=note.note, translated_excerpt=note.translated_excerpt), note.note, (note.original_excerpt, note.translated_excerpt or ''))
        for hint in result.glossary_hints:
            content = dict(original=hint.original, translation=hint.translation, note=hint.note)
            for field in ('note', 'translation'):
                add('glossary_hint.' + field, result.block_id, content, getattr(hint, field), (hint.original, hint.translation))
    return tuple(artifacts)


def _substance(text):
    return ''.join(re.findall(r'\w+', without_footnote_markers(text).casefold()))


_EXCERPT_QUOTE_NORM = str.maketrans({
    '“': '"',
    '”': '"',
    '«': '"',
    '»': '"',
    '„': '"',
    '‘': "'",
    '’': "'",
    'ʼ': "'",
    '`': "'",
    '‚': "'",
    '\u00ad': '',
    '\xa0': ' ',
})
_EXCERPT_ELLIPSIS_RE = re.compile(r'\s*(?:…|\.{3})\s*')
_CYRILLIC_WORD_RE = re.compile(r'^[А-Яа-яЁё]+$')


def _gapped_excerpt_parts(
    original_excerpt: str,
    *,
    max_parts: int = 4,
) -> tuple[str, ...] | None:
    if '…' not in original_excerpt and '...' not in original_excerpt:
        return None
    parts = tuple(
        part
        for raw in re.split(r'(?:…|\.{3})', original_excerpt)
        if (part := raw.strip())
    )
    if not (2 <= len(parts) <= max_parts) or any(len(part) < 2 for part in parts):
        return None
    return parts


def _original_excerpt_spans(
    source_text: str,
    original_excerpt: str,
    *,
    max_parts: int = 4,
    max_gap_chars: int | None = None,
) -> tuple[tuple[int, int, str], ...] | None:
    """Resolve `original_excerpt` in `source_text`, supporting gapped quotes with `…` / `...`."""
    from linguary.application.analysis_merge import _quote_spans, find_quote_span

    if not source_text or not original_excerpt or not original_excerpt.strip():
        return None
    if '…' not in original_excerpt and '...' not in original_excerpt:
        span = find_quote_span(source_text, original_excerpt)
        return (span,) if span is not None else None
    direct = find_quote_span(source_text, original_excerpt)
    if direct is not None:
        return (direct,)
    parts = _gapped_excerpt_parts(original_excerpt, max_parts=max_parts)
    if parts is None:
        return None
    first_spans = _quote_spans(source_text, parts[0])
    for first_span in first_spans:
        matched: list[tuple[int, int, str]] = [first_span]
        prev_end = first_span[1]
        ok = True
        for part in parts[1:]:
            rel = find_quote_span(source_text[prev_end:], part)
            if rel is None:
                ok = False
                break
            next_start = prev_end + rel[0]
            next_end = prev_end + rel[1]
            if next_start < prev_end or (
                max_gap_chars is not None and next_start - prev_end > max_gap_chars
            ):
                ok = False
                break
            matched.append((next_start, next_end, rel[2]))
            prev_end = next_end
        if ok:
            return tuple(matched)
    return None


def _is_pure_translate_result(result: BlockProcessingResult) -> bool:
    if result.treatment is not BlockTreatment.TRANSLATE:
        return False
    segment_treatments = getattr(result, 'segment_treatments', ()) or ()
    return not segment_treatments or all(
        mode is BlockTreatment.TRANSLATE for mode in segment_treatments
    )


def _note_translation_target(
    result: BlockProcessingResult,
    *,
    source_text: str,
    original_excerpt: str,
    block: DocumentBlock | None,
) -> str | None:
    """Return translated text to ground `translated_excerpt`, or None when not applicable."""
    from linguary.application.analysis_merge import _quote_spans

    segment_treatments = getattr(result, 'segment_treatments', ()) or ()
    if block is not None and segment_treatments and len(block.segment_spans) == len(segment_treatments):
        spans = _quote_spans(source_text, original_excerpt)
        if not spans:
            gapped = _original_excerpt_spans(source_text, original_excerpt)
            if not gapped:
                return None
            spans = [(gapped[0][0], gapped[-1][1], source_text[gapped[0][0]:gapped[-1][1]])]
        segment_translations = getattr(result, 'segment_translations', ()) or ()
        overlapping_translations: list[str] = []
        for quote_start, quote_end, _ in spans:
            span_has_translate = False
            for index, (seg_span, seg_mode) in enumerate(
                zip(block.segment_spans, segment_treatments, strict=True)
            ):
                if quote_start < seg_span.end and seg_span.start < quote_end and seg_mode is BlockTreatment.TRANSLATE:
                    span_has_translate = True
                    if index < len(segment_translations) and segment_translations[index]:
                        text = segment_translations[index]
                        if text not in overlapping_translations:
                            overlapping_translations.append(text)
            if not span_has_translate:
                # Never falsely reject notes that can be anchored in a GLOSSARY_ONLY/READ_AS_IS segment.
                return None
        if overlapping_translations:
            return ' '.join(overlapping_translations)
        return result.translated_text or ''
    if segment_treatments and not all(mode is BlockTreatment.TRANSLATE for mode in segment_treatments):
        return None
    if result.treatment is BlockTreatment.TRANSLATE:
        return result.translated_text or ''
    return None


def _excerpt_part_regex(
    part: str,
    lenient_quote_pattern: Callable[[str], str],
) -> str | None:
    stripped = part.strip()
    if not stripped:
        return None
    left_b = r'(?<!\w)' if stripped[0].isalnum() else ''
    right_b = r'(?!\w)' if stripped[-1].isalnum() else ''
    return f'{left_b}{lenient_quote_pattern(stripped)}{right_b}'


def _single_excerpt_matches(
    norm_target: str,
    norm_excerpt: str,
    lenient_quote_pattern: Callable[[str], str],
) -> bool:
    pattern = _excerpt_part_regex(norm_excerpt, lenient_quote_pattern)
    if pattern is not None:
        try:
            if re.search(pattern, norm_target, flags=re.IGNORECASE | re.DOTALL) is not None:
                return True
        except re.error:
            pass
    stripped = norm_excerpt.strip(' \t\r\n.,;:!?\"\'()[]—–-')
    if stripped and stripped != norm_excerpt:
        return _single_excerpt_matches(norm_target, stripped, lenient_quote_pattern)
    return False


def _gapped_excerpt_matches(
    norm_target: str,
    parts: list[str],
    lenient_quote_pattern: Callable[[str], str],
) -> bool:
    patterns = [
        pat
        for part in parts
        if (pat := _excerpt_part_regex(part, lenient_quote_pattern)) is not None
    ]
    if len(patterns) < 2:
        return len(patterns) == 1 and _single_excerpt_matches(
            norm_target, parts[0], lenient_quote_pattern
        )
    try:
        regex = re.compile(r'.*?'.join(patterns), flags=re.IGNORECASE | re.DOTALL)
    except re.error:
        return False
    return regex.search(norm_target) is not None


def _cyrillic_inflection_matches(norm_target: str, norm_excerpt: str) -> bool:
    from linguary.application.validators.language import _word_stem_pattern

    cleaned = norm_excerpt.strip(' \t\r\n.,;:!?\"\'()[]—–-')
    words = cleaned.split()
    if not words or len(words) > 4:
        return False
    word_patterns: list[str] = []
    has_inflected_cyrillic = False
    for word in words:
        if not _CYRILLIC_WORD_RE.fullmatch(word):
            return False
        if len(word) >= 5:
            stem_pat = _word_stem_pattern(word)
            if stem_pat.endswith('[а-яё]*'):
                stem_pat = stem_pat[:-1] + '{0,3}'
                has_inflected_cyrillic = True
            elif stem_pat.endswith('[а-яё]{1,3}ся'):
                has_inflected_cyrillic = True
            word_patterns.append(rf'(?<!\w){stem_pat}(?!\w)')
        else:
            word_patterns.append(rf'(?<!\w){re.escape(word)}(?!\w)')
    if not has_inflected_cyrillic:
        return False
    pattern = r'(?:\s|[,;:—–-]\s*)+'.join(word_patterns)
    return re.search(pattern, norm_target, flags=re.IGNORECASE) is not None


def _translated_excerpt_matches_normalized(
    norm_target: str,
    norm_excerpt: str,
    lenient_quote_pattern: Callable[[str], str],
) -> bool:
    if _single_excerpt_matches(norm_target, norm_excerpt, lenient_quote_pattern):
        return True
    if '…' in norm_excerpt or '...' in norm_excerpt:
        parts = [part.strip() for part in _EXCERPT_ELLIPSIS_RE.split(norm_excerpt.strip()) if part.strip()]
        if not parts:
            return False
        if len(parts) == 1:
            return _single_excerpt_matches(norm_target, parts[0], lenient_quote_pattern)
        if _gapped_excerpt_matches(norm_target, parts, lenient_quote_pattern):
            return True
        cleaned_parts = [part.strip(' \t\r\n.,;:!?\"\'()[]—–-') for part in parts]
        if (
            all(cleaned_parts)
            and cleaned_parts != parts
            and _gapped_excerpt_matches(norm_target, cleaned_parts, lenient_quote_pattern)
        ):
            return True
        return False
    return _cyrillic_inflection_matches(norm_target, norm_excerpt)


def _translated_excerpt_matches(target_text: str, translated_excerpt: str) -> bool:
    from linguary.application.analysis_merge import _lenient_quote_pattern

    norm_target = strip_inline_italics(target_text).translate(_EXCERPT_QUOTE_NORM)
    norm_excerpt = strip_inline_italics(translated_excerpt).translate(_EXCERPT_QUOTE_NORM)
    if _translated_excerpt_matches_normalized(norm_target, norm_excerpt, _lenient_quote_pattern):
        return True
    yo_target = norm_target.replace('ё', 'е').replace('Ё', 'Е')
    yo_excerpt = norm_excerpt.replace('ё', 'е').replace('Ё', 'Е')
    if yo_target != norm_target or yo_excerpt != norm_excerpt:
        return _translated_excerpt_matches_normalized(yo_target, yo_excerpt, _lenient_quote_pattern)
    return False


def validate_note_sources(
    results,
    source_texts,
    *,
    blocks: Mapping[str, DocumentBlock] | None = None,
    check_translated_excerpt: bool = False,
    check_glossary_hints: bool = False,
):
    """Reject ungrounded or repeated notes (and optionally glossary hints) before binding v3 evidence."""
    hint_grounded = None
    if check_glossary_hints:
        from linguary.application.layout.notes import hint_grounded_in_text

        hint_grounded = hint_grounded_in_text
    for result in results:
        seen = set()
        block = None if blocks is None else blocks.get(result.block_id)
        source_text = source_texts[result.block_id]
        if hint_grounded is not None:
            for hint in result.glossary_hints:
                if not hint_grounded(source_text, hint.original):
                    hint_preview = hint.original.strip()[:80]
                    raise _validation_error(
                        f'словарная подсказка отсутствует в исходном блоке ({result.block_id}): '
                        f'не найдена «{hint_preview}» — привязывай glossary_hints только к словам '
                        'из исходного текста этого блока (не переноси слова из соседних блоков)',
                        rule_code='hint_source_missing',
                        block_ids=(result.block_id,),
                    )
        for note in result.language_notes:
            if _original_excerpt_spans(source_text, note.original_excerpt) is None:
                excerpt_preview = note.original_excerpt.strip()[:80]
                raise _validation_error(
                    f'цитата языковой заметки отсутствует в исходном блоке ({result.block_id}): '
                    f'не найдена «{excerpt_preview}» — копируй original_excerpt дословно из текста блока '
                    '(при разрыве — 2–4 части в порядке следования через «…»)',
                    rule_code='note_quote_missing',
                    block_ids=(result.block_id,),
                )
            if (
                check_translated_excerpt
                and note.translated_excerpt is not None
                and note.translated_excerpt.strip()
            ):
                target_text = _note_translation_target(
                    result,
                    source_text=source_text,
                    original_excerpt=note.original_excerpt,
                    block=block,
                )
                if target_text is not None and not _translated_excerpt_matches(
                    target_text, note.translated_excerpt
                ):
                    raise _validation_error(
                        f'перевод цитаты языковой заметки отсутствует в переводе блока ({result.block_id}): '
                        'копируй translated_excerpt дословно из получившегося translated_text '
                        '(а при разрыве фраз в русском порядке слов разделяй части через ...)',
                        rule_code='note_translated_excerpt_missing',
                        block_ids=(result.block_id,),
                    )
            body = _substance(note.note)
            if body in seen:
                raise _validation_error(
                    f'повтор языковой заметки в исходном блоке ({result.block_id})',
                    rule_code='note_duplicate',
                    block_ids=(result.block_id,),
                )
            seen.add(body)


def _validate_difficulties(plan, owners, source_texts=None):
    for difficulty in plan.difficulties:
        if difficulty.owner_block_id not in owners:
            continue
        if difficulty.kind == 'grammar' and difficulty.help_kind != 'explanation':
            raise _validation_error(
                f'грамматическая трудность требует объяснения ({difficulty.id}, {difficulty.owner_block_id})',
                block_ids=(difficulty.owner_block_id,),
            )
        if source_texts is not None:
            for anchor in difficulty.anchors:
                try:
                    anchor.validate(source_texts)
                except DomainError as error:
                    local = (difficulty.owner_block_id,) if difficulty.owner_block_id in owners else ()
                    raise _validation_error(
                        f'{error} ({difficulty.id}, {anchor.block_id})',
                        block_ids=local,
                    ) from error


_ANCHOR_BOUNDING_BOX_MAX_GAP_CHARS = 160


def _quote_matches_anchor(
    quote: str,
    anchor_quote: str,
    difficulty_kind: str,
    *,
    source_block_text: str | None = None,
) -> bool:
    from linguary.application.analysis_merge import (
        _quote_matches_anchor as match_anchor,
        find_quote_span,
    )

    if match_anchor(quote, anchor_quote, difficulty_kind):
        return True
    parts = _gapped_excerpt_parts(quote)
    if parts is None:
        return False
    if _original_excerpt_spans(anchor_quote, quote) is not None:
        return True
    if source_block_text is not None:
        clean_source = without_footnote_markers(source_block_text)
        spans = _original_excerpt_spans(clean_source, quote)
        if spans is None:
            return False
        if any(match_anchor(part, anchor_quote, difficulty_kind) for part in parts):
            return True
        anchor_span = find_quote_span(clean_source, anchor_quote)
        if anchor_span is not None:
            if any(
                part_start < anchor_span[1] and anchor_span[0] < part_end
                for part_start, part_end, _ in spans
            ):
                return True
            gaps_compact = all(
                spans[idx + 1][0] - spans[idx][1] <= _ANCHOR_BOUNDING_BOX_MAX_GAP_CHARS
                for idx in range(len(spans) - 1)
            )
            if (
                gaps_compact
                and spans[0][0] <= anchor_span[0]
                and anchor_span[1] <= spans[-1][1]
            ):
                return True
        return False
    return any(match_anchor(part, anchor_quote, difficulty_kind) for part in parts)


def _hint_quote_matches_anchor(
    quote: str,
    anchor_quote: str,
    difficulty_kind: str,
    *,
    source_block_text: str | None = None,
) -> bool:
    if _quote_matches_anchor(
        quote,
        anchor_quote,
        difficulty_kind,
        source_block_text=source_block_text,
    ):
        return True
    from linguary.application.explained_expressions import expression_words
    from linguary.application.layout.notes import (
        _infinitive_end,
        _same_verb,
        _verbal_infinitive_words,
    )

    words = _verbal_infinitive_words(quote)
    if not words:
        return False
    if difficulty_kind == 'grammar' and len(anchor_quote.split()) > 1 and len(words) < 2:
        return False
    if _infinitive_end(anchor_quote, quote) is not None:
        return True
    if source_block_text is None:
        return False
    verb = words[0]
    if not any(_same_verb(word, verb) for word in expression_words(anchor_quote)):
        return False
    return _infinitive_end(without_footnote_markers(source_block_text), quote) is not None


def _matches_full_anchor(quote: str, anchor_quotes: tuple[str, ...]) -> bool:
    from linguary.application.analysis_merge import find_quote_span

    clean_quote = without_footnote_markers(quote).strip()
    if not clean_quote:
        return False
    return any(
        bool(anchor_quote)
        and find_quote_span(anchor_quote, clean_quote) is not None
        and find_quote_span(clean_quote, anchor_quote) is not None
        for anchor_quote in anchor_quotes
    )


def _validate_artifact_source(artifact, difficulty, source_texts=None):
    from linguary.application.layout.notes import _infinitive_end

    quote = without_footnote_markers(artifact.quotes[0]).strip()
    is_hint = artifact.kind.startswith('glossary_hint.')
    anchors = tuple(anchor for anchor in difficulty.anchors
        if artifact.kind == 'before_you_read.explanation' or anchor.block_id == artifact.block_id)
    if not quote or not any(
        (
            _hint_quote_matches_anchor(
                quote,
                without_footnote_markers(anchor.quote).strip(),
                difficulty.kind,
                source_block_text=(
                    source_texts.get(anchor.block_id) if source_texts is not None else None
                ),
            )
            if is_hint
            else _quote_matches_anchor(
                quote,
                without_footnote_markers(anchor.quote).strip(),
                difficulty.kind,
                source_block_text=(
                    source_texts.get(anchor.block_id) if source_texts is not None else None
                ),
            )
        )
        for anchor in anchors
    ):
        raise _validation_error(
            f'помощь не относится к исходной цитате трудности ({difficulty.id}, {artifact.block_id})',
            block_ids=(artifact.block_id,),
        )
    if source_texts is not None and not any(
        _original_excerpt_spans(
            without_footnote_markers(source_texts.get(anchor.block_id, '')),
            quote,
        )
        is not None
        or (
            is_hint
            and _infinitive_end(
                without_footnote_markers(source_texts.get(anchor.block_id, '')),
                quote,
            )
            is not None
        )
        for anchor in anchors
    ):
        raise _validation_error(
            f'цитата помощи отсутствует в исходном блоке ({difficulty.id}, {artifact.block_id})',
            block_ids=(artifact.block_id,),
        )


def _checked_content_coverage(
    plan,
    results,
    before_you_read,
    evidence,
    *,
    owner_block_ids,
    source_texts=None,
    validators_version=1,
    allow_translate_hint_note_for_explanation: bool = False,
):
    owners = set(owner_block_ids)
    if evidence.version != plan.version or evidence.plan_sha256 != plan.sha256 or {r.block_id for r in results} != owners:
        raise ResultValidationError('устаревший план или неполный состав владельцев помощи')
    if validators_version == 4:
        _validate_difficulties(plan, owners, source_texts)
    catalog = {(a.kind, a.block_id, a.key): a for a in artifact_catalog(results, before_you_read, owners)}
    results_by_id = {r.block_id: r for r in results}
    checked = []
    seen = set()
    for item in evidence.evidence:
        try:
            plan.validate_evidence(item)
        except DomainError as error:
            local = (item.block_id,) if item.block_id in owners else ()
            raise _validation_error(
                f'{error} ({item.difficulty_id}, {item.block_id})',
                block_ids=local,
            ) from error
        if item.block_id not in owners:
            raise _validation_error(f'свидетельство чужого владельца ({item.difficulty_id}, {item.block_id})')
        point = (item.difficulty_id, item.point_id)
        if validators_version == 4 and point in seen:
            raise _validation_error(
                f'повтор свидетельства одного смыслового аспекта ({item.difficulty_id}, {item.block_id})',
                block_ids=(item.block_id,),
            )
        seen.add(point)
        difficulty = next(d for d in plan.difficulties if d.id == item.difficulty_id)
        a = catalog.get((item.artifact_kind, item.block_id, item.artifact_key))
        if a is None or item.body_excerpt not in a.body:
            raise _validation_error(
                f'свидетельство не указывает на конечное тело помощи ({item.difficulty_id}, {item.block_id})',
                block_ids=(item.block_id,),
            )
        if validators_version == 4:
            _validate_artifact_source(a, difficulty, source_texts)
            if (
                not allow_translate_hint_note_for_explanation
                and item.artifact_kind == 'glossary_hint.note'
                and difficulty.help_kind == 'explanation'
                and _is_pure_translate_result(results_by_id[item.block_id])
            ):
                raise _validation_error(
                    f'объяснение трудности в переведённом блоке должно быть языковой заметкой, '
                    f'а не glossary_hint.note ({item.difficulty_id}, {item.block_id})',
                    rule_code='translate_explanation_must_be_language_note',
                    block_ids=(item.block_id,),
                )
        if item.artifact_kind.endswith('.translation'):
            if ((validators_version == 4 and difficulty.kind == 'grammar')
                    or difficulty.help_kind != 'lexical_hint' or not _substance(item.body_excerpt)):
                raise _validation_error(
                    f'перевод не покрывает объяснение ({item.difficulty_id}, {item.block_id})',
                    block_ids=(item.block_id,),
                )
        elif not _substance(item.body_excerpt) or _substance(item.body_excerpt) in {_substance(q) for q in (*a.quotes, *(anchor.quote for anchor in difficulty.anchors))}:
            raise _validation_error(
                f'цитата или перевод без объясняющего тела ({item.difficulty_id}, {item.block_id})',
                block_ids=(item.block_id,),
            )
        checked.append(item)
    covered = {(e.difficulty_id, e.point_id) for e in checked}
    required = {(d.id, p.id) for d in plan.difficulties if d.owner_block_id in owners for p in d.required_points}
    return tuple(checked), required - covered


def validate_content_coverage(plan, results, before_you_read, evidence, *, owner_block_ids, source_texts=None, validators_version=1):
    owners = set(owner_block_ids)
    checked, missing = _checked_content_coverage(plan, results, before_you_read, evidence,
        owner_block_ids=owner_block_ids, source_texts=source_texts, validators_version=validators_version)
    if missing or evidence.structural_coverage != 'complete':
        missing_difficulties = tuple(
            d for d in plan.difficulties
            if d.owner_block_id in owners
            and any((d.id, p.id) in missing for p in d.required_points)
        )
        missing_ids = tuple(d.id for d in missing_difficulties)
        missing_owners = tuple(dict.fromkeys(d.owner_block_id for d in missing_difficulties))
        suffix = f" ({', '.join(missing_ids)})" if missing_ids else ''
        raise _validation_error(
            'не все обязательные аспекты имеют конечное объяснение' + suffix,
            block_ids=missing_owners,
        )
    return checked


def resolve_content_coverage(
    plan,
    results,
    before_you_read,
    evidence,
    *,
    owner_block_ids,
    source_texts,
    validators_version=4,
    allow_translate_hint_note_for_explanation: bool = False,
):
    """Retain uncovered planned difficulties without accepting invalid evidence."""
    from linguary.domain.learning import FragmentAssistance

    if validators_version != 4:
        raise ResultValidationError('частичное покрытие требует версии проверки 4')
    owners = set(owner_block_ids)
    checked, missing = _checked_content_coverage(
        plan,
        results,
        before_you_read,
        evidence,
        owner_block_ids=owners,
        source_texts=source_texts,
        validators_version=validators_version,
        allow_translate_hint_note_for_explanation=allow_translate_hint_note_for_explanation,
    )
    unresolved = {owner: tuple(FragmentAssistance(d.id, tuple(p.id for p in d.required_points if (d.id, p.id) in missing),
        'unresolved', None, d.anchors) for d in plan.difficulties
        if d.owner_block_id == owner and any((d.id, p.id) in missing for p in d.required_points))
        for owner in owners}
    for owner in owners:
        covered = {(item.difficulty_id, item.point_id) for item in checked if item.block_id == owner}
        uncovered = {(item.difficulty_id, point_id) for item in unresolved[owner] for point_id in item.point_ids}
        required = {(difficulty.id, point.id) for difficulty in plan.difficulties
            if difficulty.owner_block_id == owner for point in difficulty.required_points}
        if covered & uncovered or covered | uncovered != required:
            raise _validation_error(
                f'покрытые и неразрешённые аспекты не совпадают с планом владельца ({owner})',
                block_ids=(owner,),
            )
    return checked, unresolved


def validate_saved_content_coverage(plan, results, before_you_read, *, owner_block_ids, source_texts,
        validators_version=4, english_help=False):
    """Recheck the persisted v4 disposition of every planned point without repairing it."""
    if validators_version != 4:
        raise ResultValidationError('частичное покрытие требует версии проверки 4')
    owners = set(owner_block_ids)
    if len(results) != len(owners) or {result.block_id for result in results} != owners:
        raise ResultValidationError('неполный состав владельцев помощи')
    _validate_difficulties(plan, owners, source_texts)
    if english_help:
        planned = {difficulty.id: difficulty for difficulty in plan.difficulties
            if difficulty.owner_block_id in owners}
        found = set()
        for result in results:
            if result.content_evidence and getattr(result.content_evidence, "evidence", ()):
                raise _validation_error(
                    f'помощь к фрагментам не должна дублировать свидетельства ({result.block_id})',
                    block_ids=(result.block_id,),
                )
            for assistance in result.fragment_assistances:
                difficulty = planned.get(assistance.difficulty_id)
                if (difficulty is None or difficulty.owner_block_id != result.block_id
                        or assistance.difficulty_id in found):
                    raise _validation_error(
                        f'чужая или повторная трудность помощи ({assistance.difficulty_id}, {result.block_id})',
                        block_ids=(result.block_id,),
                    )
                if (len(assistance.point_ids) != len(set(assistance.point_ids))
                        or set(assistance.point_ids) != {point.id for point in difficulty.required_points}):
                    raise _validation_error(
                        f'неполный состав смысловых пунктов помощи ({assistance.difficulty_id}, {result.block_id})',
                        block_ids=(result.block_id,),
                    )
                if assistance.anchors != difficulty.anchors:
                    raise _validation_error(
                        f'помощь не совпадает с точными привязками плана ({assistance.difficulty_id}, {result.block_id})',
                        block_ids=(result.block_id,),
                    )
                if assistance.kind == 'lexical_hint' and difficulty.help_kind != 'lexical_hint':
                    raise _validation_error(
                        f'лексическая подсказка не покрывает объяснение ({assistance.difficulty_id}, {result.block_id})',
                        block_ids=(result.block_id,),
                    )
                found.add(assistance.difficulty_id)
        if found != set(planned):
            missing_ids = tuple(d_id for d_id in planned if d_id not in found)
            missing_owners = tuple(dict.fromkeys(planned[d_id].owner_block_id for d_id in missing_ids))
            raise _validation_error(
                f"не все трудности получили явную помощь ({', '.join(missing_ids)})",
                block_ids=missing_owners,
            )
        return ()
    all_checked = []
    for result in results:
        evidence = result.content_evidence
        if not evidence:
            raise _validation_error(
                f'отсутствуют свидетельства содержательного плана ({result.block_id})',
                block_ids=(result.block_id,),
            )
        checked, missing = resolve_content_coverage(
            plan,
            (result,),
            before_you_read,
            evidence,
            owner_block_ids=(result.block_id,),
            source_texts=source_texts,
            validators_version=validators_version,
            allow_translate_hint_note_for_explanation=True,
        )
        expected = {item.difficulty_id: item for item in missing[result.block_id]}
        if evidence.structural_coverage != ('partial' if expected else 'complete'):
            raise _validation_error(
                f'состояние покрытия не совпадает с неразрешёнными аспектами ({result.block_id})',
                block_ids=(result.block_id,),
            )
        found = set()
        for assistance in result.fragment_assistances:
            expected_item = expected.get(assistance.difficulty_id)
            if (assistance.kind != 'unresolved' or expected_item is None
                    or assistance.difficulty_id in found):
                raise _validation_error(
                    f'чужая или повторная неразрешённая трудность ({assistance.difficulty_id}, {result.block_id})',
                    block_ids=(result.block_id,),
                )
            if (len(assistance.point_ids) != len(set(assistance.point_ids))
                    or set(assistance.point_ids) != set(expected_item.point_ids)):
                raise _validation_error(
                    f'неразрешённые аспекты не совпадают с остатком плана ({assistance.difficulty_id}, {result.block_id})',
                    block_ids=(result.block_id,),
                )
            if assistance.anchors != expected_item.anchors:
                raise _validation_error(
                    f'неразрешённая помощь не совпадает с точными привязками плана ({assistance.difficulty_id}, {result.block_id})',
                    block_ids=(result.block_id,),
                )
            found.add(assistance.difficulty_id)
        if found != set(expected):
            missing_ids = tuple(d_id for d_id in expected if d_id not in found)
            raise _validation_error(
                f"не все непокрытые аспекты явно отмечены ({', '.join((*missing_ids, result.block_id))})",
                block_ids=(result.block_id,),
            )
        all_checked.extend(checked)
    return tuple(all_checked)


def resolve_response_evidence(
    plan,
    payload,
    results,
    before_you_read,
    *,
    owner_block_ids,
    source_texts: Mapping[str, str] | None = None,
):
    catalog = artifact_catalog(results, before_you_read, owner_block_ids)
    evidence = [e for e in plan.before_you_read_evidence if e.block_id in owner_block_ids]
    by_owner = {r.block_id: r for r in results}
    for item in payload.content_evidence:
        owner, kind, index = item.source_block_id, item.artifact_kind, item.artifact_index
        try:
            result = by_owner[owner]
            if kind == 'before_you_read.explanation':
                entry = before_you_read[index]
                content = dict(expression=entry.expression, explanation=entry.explanation)
            elif kind == 'language_note.note':
                raw = payload.language_notes[index]
                if raw.source_block_id != owner:
                    raise IndexError
                local = sum(n.source_block_id == owner for n in payload.language_notes[:index])
                note = result.language_notes[local]
                content = dict(original_excerpt=note.original_excerpt, note=note.note, translated_excerpt=note.translated_excerpt)
            else:
                hint = result.glossary_hints[index]
                content = dict(original=hint.original, translation=hint.translation, note=hint.note)
            key = artifact_key(kind, owner, content)
            a = next(a for a in catalog if (a.kind, a.block_id, a.key) == (kind, owner, key))
        except (KeyError, IndexError, StopIteration) as error:
            local = (owner,) if owner in by_owner else ()
            raise _validation_error(
                f'ссылка на отсутствующий артефакт помощи ({item.difficulty_id}, {owner})',
                block_ids=local,
            ) from error
        excerpt = item.body_excerpt if plan.version == 3 else without_footnote_markers(item.body_excerpt)
        if plan.version == 3:
            from linguary.application.reader_text import ReaderTextPolicy
            excerpt = ReaderTextPolicy().prepare(kind, excerpt, a.quotes, block_id=owner)
        elif excerpt != item.body_excerpt:
            excerpt = excerpt.strip()
        if not excerpt:
            raise _validation_error(
                f'пустое свидетельство помощи ({item.difficulty_id}, {owner})',
                block_ids=(owner,),
            )
        if a.body and excerpt not in a.body and plan.version != 3:
            from linguary.application.analysis_merge import _quotation_key, find_quote_span
            span = find_quote_span(a.body, excerpt)
            if span is not None:
                excerpt = span[2]
            else:
                stripped = _quotation_key(excerpt)
                if stripped and stripped in a.body:
                    excerpt = stripped
        evidence.append(HelpEvidence(item.difficulty_id, item.point_id, kind, owner, a.key, excerpt))
    if not payload.content_evidence:
        from linguary.application.analysis_merge import find_quote_span
        from linguary.application.explained_expressions import _same_word

        covered = {(e.difficulty_id, e.point_id) for e in evidence}
        for difficulty in plan.difficulties:
            if difficulty.owner_block_id not in owner_block_ids:
                continue
            anchor_substances = {_substance(a.quote) for a in difficulty.anchors}
            for point in difficulty.required_points:
                if (difficulty.id, point.id) in covered:
                    continue
                matched = False
                for anchor in difficulty.anchors:
                    r = by_owner.get(anchor.block_id) if plan.version == 3 else (by_owner.get(anchor.block_id) or by_owner.get(difficulty.owner_block_id))
                    if r is None:
                        continue
                    anchor_quote = without_footnote_markers(anchor.quote).strip()
                    source_block_text = (
                        source_texts.get(anchor.block_id)
                        if source_texts is not None
                        else None
                    )
                    for note in r.language_notes:
                        note_quote = without_footnote_markers(note.original_excerpt).strip()
                        quote_ok = (
                            _quote_matches_anchor(
                                note_quote,
                                anchor_quote,
                                difficulty.kind,
                                source_block_text=source_block_text,
                            )
                            if plan.version == 3
                            else (
                                anchor_quote in note_quote
                                or note_quote in anchor_quote
                                or _same_word(anchor_quote, note_quote)
                                or find_quote_span(note_quote, anchor_quote) is not None
                                or find_quote_span(anchor_quote, note_quote) is not None
                                or _quote_matches_anchor(
                                    note_quote,
                                    anchor_quote,
                                    difficulty.kind,
                                    source_block_text=source_block_text,
                                )
                            )
                        )
                        if quote_ok:
                            body_excerpt = note.note
                            forbidden = anchor_substances | {_substance(note.original_excerpt), _substance(note.translated_excerpt or '')}
                            if body_excerpt and _substance(body_excerpt) not in forbidden:
                                excerpt = body_excerpt if plan.version == 3 else without_footnote_markers(body_excerpt)
                                if plan.version == 3:
                                    from linguary.application.reader_text import ReaderTextPolicy
                                    excerpt = ReaderTextPolicy().prepare('language_note.note', excerpt, (note.original_excerpt,), block_id=r.block_id)
                                elif excerpt != body_excerpt:
                                    excerpt = excerpt.strip()
                                if excerpt and _substance(excerpt) not in forbidden:
                                    content = dict(original_excerpt=note.original_excerpt, note=note.note, translated_excerpt=note.translated_excerpt)
                                    key = artifact_key('language_note.note', r.block_id, content)
                                    evidence.append(HelpEvidence(difficulty.id, point.id, 'language_note.note', r.block_id, key, excerpt))
                                    covered.add((difficulty.id, point.id))
                                    matched = True
                                    break
                    if matched:
                        break

                    for hint in r.glossary_hints:
                        hint_quote = without_footnote_markers(hint.original).strip()
                        quote_ok = (
                            _hint_quote_matches_anchor(
                                hint_quote,
                                anchor_quote,
                                difficulty.kind,
                                source_block_text=source_block_text,
                            )
                            if plan.version == 3
                            else (
                                anchor_quote in hint_quote
                                or hint_quote in anchor_quote
                                or _same_word(anchor_quote, hint_quote)
                                or find_quote_span(hint_quote, anchor_quote) is not None
                                or find_quote_span(anchor_quote, hint_quote) is not None
                                or _hint_quote_matches_anchor(
                                    hint_quote,
                                    anchor_quote,
                                    difficulty.kind,
                                    source_block_text=source_block_text,
                                )
                            )
                        )
                        if quote_ok:
                            if difficulty.help_kind == 'lexical_hint':
                                if plan.version == 3 and difficulty.kind == 'grammar':
                                    continue
                                kind = 'glossary_hint.translation'
                                body_excerpt = hint.translation
                                forbidden = anchor_substances
                            else:
                                if (
                                    difficulty.help_kind == 'explanation'
                                    and _is_pure_translate_result(r)
                                ):
                                    continue
                                kind = 'glossary_hint.note'
                                body_excerpt = hint.note
                                forbidden = anchor_substances | {_substance(hint.original), _substance(hint.translation)}
                            if body_excerpt and _substance(body_excerpt) not in forbidden:
                                excerpt = body_excerpt if plan.version == 3 else without_footnote_markers(body_excerpt)
                                if plan.version == 3:
                                    from linguary.application.reader_text import ReaderTextPolicy
                                    excerpt = ReaderTextPolicy().prepare(kind, excerpt, (hint.original,), block_id=r.block_id)
                                elif excerpt != body_excerpt:
                                    excerpt = excerpt.strip()
                                if excerpt and _substance(excerpt) not in forbidden:
                                    content = dict(original=hint.original, translation=hint.translation, note=hint.note)
                                    key = artifact_key(kind, r.block_id, content)
                                    evidence.append(HelpEvidence(difficulty.id, point.id, kind, r.block_id, key, excerpt))
                                    covered.add((difficulty.id, point.id))
                                    matched = True
                                    break
                    if matched:
                        break
    return ContentEvidence(plan.sha256, tuple(evidence), version=plan.version)


_TARGET_LANGUAGE_REQUIRED_DIFFICULTY_KINDS: Mapping[str, str] = {
    'false_friend': 'false_friend_requires_target_language',
    'wordplay': 'wordplay_requires_target_language',
    'parody': 'parody_requires_target_language',
}


def resolve_fragment_assistances(plan, payload, results, source_texts, *, owner_block_ids, before_you_read=(), glossary_entries=(), validators_version=1, blocks=()):
    """Bind structural assistance to the accepted plan; this is not a language assessment."""
    from linguary.application.correction import translation_covers_anchor
    from linguary.domain.learning import FragmentAssistance
    owners = set(owner_block_ids)
    if validators_version == 4:
        _validate_difficulties(plan, owners, source_texts)
    planned = {d.id: d for d in plan.difficulties if d.owner_block_id in owners}
    found = {}
    occurrences = set()
    by_owner = {r.block_id: r for r in results}
    blocks_by_id = {block.id: block for block in blocks}
    if payload.content_evidence:
        raise ResultValidationError('помощь к фрагментам не должна дублировать свидетельства')
    for item in payload.fragment_assistances:
        difficulty = planned.get(item.difficulty_id)
        if difficulty is None or item.difficulty_id in found:
            local = (difficulty.owner_block_id,) if difficulty is not None else ()
            details = f'{item.difficulty_id}, {difficulty.owner_block_id}' if difficulty is not None else item.difficulty_id
            raise _validation_error(
                f'чужая или повторная трудность помощи ({details})',
                block_ids=local,
            )
        if len(item.point_ids) != len(set(item.point_ids)) or set(item.point_ids) != {p.id for p in difficulty.required_points}:
            raise _validation_error(
                f'неполный состав смысловых пунктов помощи ({difficulty.id}, {difficulty.owner_block_id})',
                block_ids=(difficulty.owner_block_id,),
            )
        if validators_version in (3, 4) and item.kind not in {'russian_explanation', 'unresolved'}:
            required_rule_code = _TARGET_LANGUAGE_REQUIRED_DIFFICULTY_KINDS.get(difficulty.kind)
            if required_rule_code is not None:
                raise _validation_error(
                    f'трудность вида {difficulty.kind} требует объяснения на языке перевода ({difficulty.id}, {difficulty.owner_block_id})',
                    rule_code=required_rule_code,
                    block_ids=(difficulty.owner_block_id,),
                )
        if validators_version == 4 and item.kind == 'lexical_hint' and difficulty.help_kind != 'lexical_hint':
            raise _validation_error(
                f'лексическая подсказка не покрывает объяснение ({difficulty.id}, {difficulty.owner_block_id})',
                block_ids=(difficulty.owner_block_id,),
            )
        for anchor in difficulty.anchors:
            try:
                anchor.validate(source_texts)
            except DomainError as error:
                raise _validation_error(
                    f'{error} ({difficulty.id}, {anchor.block_id})',
                    block_ids=(difficulty.owner_block_id,),
                ) from error
            occurrence = (anchor.block_id, anchor.start, anchor.end)
            if occurrence in occurrences:
                raise _validation_error(
                    f'конкурирующая помощь к одному вхождению ({difficulty.id}, {anchor.block_id})',
                    block_ids=(difficulty.owner_block_id,),
                )
            occurrences.add(occurrence)
        result = by_owner[difficulty.owner_block_id]
        anchor_quotes = tuple(without_footnote_markers(a.quote).strip() for a in difficulty.anchors)
        translation_duplicate = False
        for anchor in difficulty.anchors:
            anchor_block = blocks_by_id.get(anchor.block_id)
            anchor_result = by_owner.get(anchor.block_id)
            if (
                anchor_block is not None
                and len(anchor_block.segments) >= 2
                and anchor_result is not None
            ):
                if translation_covers_anchor(anchor_result, anchor, anchor_block):
                    translation_duplicate = True
                    break
            elif anchor.block_id == difficulty.owner_block_id:
                translation_duplicate = bool(result.translated_text)
                if translation_duplicate:
                    break
        if (translation_duplicate
                or any(_matches_full_anchor(hint.original, anchor_quotes) for hint in result.glossary_hints)
                or any(_matches_full_anchor(note.original_excerpt, anchor_quotes) for note in result.language_notes)
                or any(_matches_full_anchor(entry.expression, anchor_quotes) for entry in before_you_read)):
            raise _validation_error(
                f'помощь к фрагменту дублирует материалы того же вхождения ({difficulty.id}, {difficulty.owner_block_id})',
                block_ids=(difficulty.owner_block_id,),
            )
        clean_text = strip_inline_italics(item.text) if item.text is not None else None
        if item.kind == 'russian_explanation':
            for entry in glossary_entries:
                if _matches_full_anchor(entry.source_text, anchor_quotes) and entry.translation.casefold() not in (clean_text or '').casefold():
                    raise _validation_error(
                        f'русская помощь не сохраняет принятое решение глоссария ({difficulty.id}, {difficulty.owner_block_id})',
                        block_ids=(difficulty.owner_block_id,),
                    )
        try:
            found[item.difficulty_id] = FragmentAssistance(item.difficulty_id, item.point_ids, item.kind, clean_text, difficulty.anchors)
        except DomainError as error:
            raise _validation_error(
                f'{error} ({difficulty.id}, {difficulty.owner_block_id})',
                block_ids=(difficulty.owner_block_id,),
            ) from error
    if set(found) != set(planned):
        missing_ids = tuple(d_id for d_id in planned if d_id not in found)
        missing_owners = tuple(dict.fromkeys(planned[d_id].owner_block_id for d_id in missing_ids))
        raise _validation_error(
            f"не все трудности получили явную помощь ({', '.join(missing_ids)})",
            block_ids=missing_owners,
        )
    return {owner: tuple(found[d.id] for d in plan.difficulties if d.owner_block_id == owner) for owner in owners}
