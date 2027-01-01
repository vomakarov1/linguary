"""Verified book-wide pronunciation occurrences shared by web and EPUB."""
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from linguary.application.validators.pronunciation import (
    group_pronunciations,
    is_complete_pronunciation_form,
    pronunciation_identity,
    sanitize_pronunciation_gloss,
)
from linguary.domain import BlockProcessingResult, DocumentBlock
from linguary.domain.errors import DomainError
from linguary.domain.pronunciation import (
    GLOSSARY_PRONUNCIATION_ENTRY_PREFIX,
    PronunciationAssistance,
)
from linguary.domain.pronunciation_normalize import (
    are_pronunciation_cognates,
    is_missing_polysyllabic_stress,
    normalize_display_ipa,
    pronunciation_lemma_key,
)


def _is_manual_pronunciation(item: PronunciationAssistance) -> bool:
    """Return True for manually approved/user-decided glossary pronunciations."""
    evidence = getattr(item, "evidence", None)
    if evidence is None:
        return False
    return (
        evidence.kind == "glossary_approved"
        or evidence.entry_id.startswith(GLOSSARY_PRONUNCIATION_ENTRY_PREFIX)
    )


def _display_ipa(item: PronunciationAssistance) -> str:
    """Normalize display IPA without letting dictionary errata override manual glossary entries."""
    return normalize_display_ipa(
        item.ipa,
        variant=item.variant,
        form=item.form,
        apply_errata=not _is_manual_pronunciation(item),
    )


def _is_excluded_unstressed_uk(item: PronunciationAssistance) -> bool:
    """Exclude auto-picked polysyllabic UK entries whose display IPA lacks primary stress."""
    if item.variant != "uk" or _is_manual_pronunciation(item):
        return False
    return is_missing_polysyllabic_stress(_display_ipa(item))


def _should_preserve_case(item: PronunciationAssistance) -> bool:
    """Preserve surface capitalization for confirmed proper nouns and capitalized glossary IPAs."""
    pos = (item.evidence.part_of_speech or "").strip().casefold()
    if pos in {"proper_noun", "proper noun"}:
        return True
    return _is_manual_pronunciation(item) and item.form[:1].isupper()


def pronunciation_projection_key(item) -> tuple[str, str, str]:
    """Normalized book-wide projection key `(lemma_key, variant, display_ipa_bare)`."""
    display_ipa = _display_ipa(item)
    return (
        pronunciation_lemma_key(item.form),
        item.variant,
        display_ipa.strip("/"),
    )


@dataclass(frozen=True, slots=True)
class PronunciationOccurrence:
    hint_id: str
    block_id: str
    start: int
    end: int
    quote: str
    ipa: str
    variant: Literal['uk', 'us']
    source_label: str
    source_ref: str | None
    is_primary: bool
    preserve_case: bool = False
    gloss: str | None = None


def project_pronunciations(
    blocks: Sequence[DocumentBlock],
    results: Mapping[str, BlockProcessingResult],
    *,
    initial_seen: Mapping[tuple[str, str, str], str] | None = None,
) -> tuple[PronunciationOccurrence, ...]:
    """Reject foreign/stale anchors and choose first occurrences in source order."""
    texts = {block.id: block.text for block in blocks}
    order = {block.id: index for index, block in enumerate(blocks)}
    accepted = []
    for block in blocks:
        result = results.get(block.id)
        if result is None or result.block_id != block.id:
            continue
        for item in result.pronunciation_assistances:
            if item.anchor.block_id != block.id:
                continue
            try:
                item.anchor.validate(texts)
            except DomainError:
                continue
            if not is_complete_pronunciation_form(block.text, item.anchor.start, item.anchor.end):
                continue
            if _is_excluded_unstressed_uk(item):
                continue
            accepted.append(item)
    projected = []
    seen_cognates: list[tuple[str, str, str, str]] = []
    for group in group_pronunciations(accepted, block_order=order):
        proj_key = pronunciation_projection_key(group.primary)
        norm_form, norm_ipa, variant = pronunciation_identity(group.primary)
        primary_display_ipa = _display_ipa(group.primary)
        is_manual_primary = _is_manual_pronunciation(group.primary)
        prior_hint_id = None
        if initial_seen:
            prior_hint_id = (
                initial_seen.get(proj_key)
                or initial_seen.get((norm_form, variant, norm_ipa))
                or initial_seen.get((norm_form, norm_ipa, variant))
            )
            if prior_hint_id is None and not is_manual_primary:
                for seen_key, seen_id in initial_seen.items():
                    if (
                        len(seen_key) == 3
                        and seen_key[1] == variant
                        and are_pronunciation_cognates(
                            seen_key[0], seen_key[2], group.primary.form, primary_display_ipa
                        )
                    ):
                        prior_hint_id = seen_id
                        break
        if prior_hint_id is None and not is_manual_primary:
            for seen_form, seen_ipa, seen_variant, seen_id in seen_cognates:
                if seen_variant == variant and are_pronunciation_cognates(
                    seen_form, seen_ipa, group.primary.form, primary_display_ipa
                ):
                    prior_hint_id = seen_id
                    break
        hint_id = prior_hint_id if prior_hint_id is not None else group.hint_id
        if prior_hint_id is None:
            seen_cognates.append((group.primary.form, primary_display_ipa, variant, hint_id))
        gloss_counts = Counter(
            cleaned for item in group.occurrences
            if (cleaned := sanitize_pronunciation_gloss(item.gloss, item.form, item.anchor.quote))
        )
        group_gloss = min(gloss_counts, key=lambda gloss: (-gloss_counts[gloss], len(gloss)), default=None)
        for item in group.occurrences:
            anchor = item.anchor
            display_ipa = _display_ipa(item)
            item_gloss = group_gloss
            if _is_manual_pronunciation(item) and isinstance(item.gloss, str):
                item_gloss = item.gloss.strip() or group_gloss
            projected.append(PronunciationOccurrence(
                hint_id, anchor.block_id, anchor.start, anchor.end, anchor.quote,
                display_ipa, item.variant, item.evidence.attribution, item.evidence.entry_id,
                prior_hint_id is None and item is group.primary,
                _should_preserve_case(item),
                gloss=item_gloss,
            ))
    return tuple(sorted(projected, key=lambda item: (order[item.block_id], item.start, item.end)))
