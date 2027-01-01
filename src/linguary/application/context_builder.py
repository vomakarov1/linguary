"""Context builder for model requests (PRD § 13, ADR § 3).

`ContextBuilder` is an application policy that determines exactly what the model sees. The
`LLMClient` port knows nothing of chapters, glossary, or blocks: it receives ready instruction
text and ready prompt input text.

Chapter analysis context consists of the textual blocks of that chapter and already approved
decisions of the book — glossary candidates from previous chapters. Text of neighbouring chapters
is not included: chapter analysis depends only on itself and accumulated candidates, so chapters
are analyzed strictly sequentially (PRD § 13, § 25). `PRESERVE_ONLY` and `DROP_WITH_WARNING`
blocks do not enter main or neighbouring context: they remain the responsibility of the importer
and exporter (ADR § 3).

Block group processing context consists of the group itself, the run glossary snapshot,
chapter translation instructions, and the chapter summary — a digest of that chapter's analysis.
Processing results of other groups are not included: this keeps tasks independent and results
reproducible (PRD § 13). Mandatory translation decisions are separated in context from optional
suggestions: approved, corrected, or pinned user decisions must be respected by the model, while
model variants without user decision and skipped items are suggestions (PRD § 11-12). User decisions
override chapter instructions: any instruction item that contradicts them is excluded from context
(`chapter_instructions`), and the context explicitly prioritizes decisions over instructions.

Legacy block regeneration adds neighbouring paragraphs to the single target, whereas legacy
group processing has no raw source neighbours. The v2 translation policy bounds the same source
context around both routes. Neighbours provide scene context without receiving target aliases
(PRD § 13, § 21.5).

Blocks are aliased in prompts with short identifiers `b1..bN` instead of stable UUIDs: in a chapter
with hundreds of paragraphs, UUID keys occupy significant portions of requests and responses, and
the model must echo each verbatim. Aliases cost only a few characters, transfer reliably, and live
for exactly one request — the reverse mapping is held here in `ChapterAnalysisContext`.

Instructions are written in Russian: the retry repair instruction (`retry_policy.build_repair_instruction`)
is written in the same language and is appended to this text.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, field
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, cast

from linguary.application.analysis_merge import (
    DEFAULT_MAX_FRAGMENT_BLOCKS,
    ChapterFragment,
    _candidate_groups,
    _merged_candidate_suggestion,
)
from linguary.application.block_labels import without_block_labels
from linguary.application.chapter_instructions import (
    instructions_respecting_glossary,
    note_respecting_glossary,
    prior_book_address_rules,
    prior_book_lexical_rules,
    explicit_short_form,
    prior_story_analyses,
    replace_rejected_glossary_variants,
)
from linguary.application.errors import ApplicationError
from linguary.application.layout.notes import vocabulary_dedup_key
from linguary.application.prompts import (
    build_v9_prompt_templates,
    english_help_reliability_v2,
    english_help_translation_prompt,
    monolithic_v5_prompt,
    narrative_prompt,
    pedagogical_prompt,
    pronunciation_candidates_compact_rule,
    pronunciation_candidates_rule,
    translation_prompt,
    translation_reliability_v2_core,
    validate_prompt_pack_version,
)
from linguary.application.llm_dto import (
    BlockResultResponse,
    ChapterAnalysisResponse,
    GlossaryCandidateResponse,
    NarrativeAnalysisResponse,
    PedagogicalAnalysisResponse,
    TranslationResultResponse,
)
from linguary.application.ports.llm import LLMRequest, LLMResponseKind
from linguary.application.translation_policy import LEGACY_TRANSLATION_POLICY, require_policy
from linguary.application.verse import detect_verse_stanza_runs
from linguary.domain.content_plan import ContentPlan, ContextFact, Difficulty, Scene, canonical_sha
from linguary.domain import BeforeYouReadEntry
from linguary.application.retry_policy import (
    ExpectedBlock,
    ResultExpectation,
    ResultValidationError,
)
from linguary.domain import (
    BlockTreatment,
    BlockType,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    DocumentBlock,
    DocumentSection,
    GlossaryCandidate,
    GlossarySnapshot,
    GlossarySnapshotEntry,
    InlineAnnotationType,
    SupportStatus,
    TranslationUnit,
    TranslationUnitItem,
    TreatmentPlan,
    TreatmentPlanItem,
    footnote_marker,
    footnote_references,
    glossary_key,
    TermConcept,
)
from linguary.domain.document import has_meaningful_part_title
from linguary.domain.name_translation import NameTranslationPolicy

_KEY_GLOSSARY_BACKFILL_TYPES = frozenset({
    ConceptType.PERSON,
    ConceptType.PLACE,
    ConceptType.ORGANIZATION,
    ConceptType.FICTIONAL_CONCEPT,
})

#: Maximum number of accumulated decisions from previous chapters passed into chapter analysis context.
#: By the end of a novel, candidates can number in the hundreds, whereas requests only need those
#: that actually recur: the list is capped to prevent context from ballooning with book size
#: (PRD § 13: context limit is configurable).
DEFAULT_MAX_ACCUMULATED_CANDIDATES = 200
DEFAULT_MAX_BACKFILL_BYTES = 12_000
DEFAULT_MAX_OPTIONAL_CONTEXT_BYTES = 24_000

#: Number of neighbouring textual blocks on each side seen by the model during single block regeneration.
#: PRD § 13 specifies "several neighbouring paragraphs": they provide scene context without turning
#: a single-block request into a full chapter request.
DEFAULT_REGENERATION_CONTEXT_BLOCKS = 2

#: Block types that are non-textual for reading even when fully supported by the importer.
#: An image is fully supported, but offers an image to the reader rather than text.
_NON_TEXTUAL_BLOCK_TYPES = frozenset({BlockType.IMAGE, BlockType.PAGE_BREAK})


class ContextBuildError(ApplicationError):
    """Request context cannot be assembled."""


@dataclass(frozen=True, slots=True)
class FragmentFindings:
    """Findings in previously processed parts of the chapter."""

    summary: str
    instructions: str
    expressions: tuple[str, ...]
    candidates: tuple[GlossaryCandidateResponse, ...] = ()


def is_textual(block: DocumentBlock) -> bool:
    """Whether the block is passed to the model as part of chapter text (PRD § 10.1).

    The model receives what the reader reads: a fully supported block with non-empty
    text. Everything else — preserved opaque structures (`PRESERVE_OPAQUE`), images,
    page breaks, empty blocks — remains the job of the importer and exporter.
    """
    return (
        block.support_status is SupportStatus.SUPPORTED
        and block.type not in _NON_TEXTUAL_BLOCK_TYPES
        and bool(block.text.strip())
    )


def textual_blocks(section: DocumentSection) -> tuple[DocumentBlock, ...]:
    """Chapter textual blocks in original document order."""
    return tuple(block for block in section.ordered_blocks if is_textual(block))


def notes_budget(*, unit_chars: int, chapter_chars: int, per_chapter: int) -> int:
    """Number of language notes allocated to the portion of the chapter in the request."""
    if chapter_chars <= 0:
        raise ContextBuildError(
            "длина главы для расчёта заметок должна быть положительной"
        )
    return max(1, round(per_chapter * unit_chars / chapter_chars))


def scaled_chapter_note_limit(effective_blocks: int, per_chapter: int) -> int:
    """Scale chapter note allowance for long chapters while capping short chapters.

    `per_chapter` is the configured base limit (`checks.language_notes_per_chapter`, default 8):
    - when `per_chapter <= 0` or `effective_blocks <= 0`, returns `0`;
    - when `per_chapter < 6` (explicit tight budget) or `effective_blocks <= 35`, keeps
      `min(effective_blocks, per_chapter)` without upward scaling;
    - for longer chapters (`effective_blocks > 35` and `per_chapter >= 6`), automatically scales
      upward via `max(per_chapter, min(18, round(effective_blocks / 12) + 4))`, capped by
      `effective_blocks` (reaching up to 18 notes unless `per_chapter` itself is higher).
    """
    if per_chapter <= 0 or effective_blocks <= 0:
        return 0
    if per_chapter < 6:
        return min(per_chapter, effective_blocks)
    if effective_blocks <= 35:
        return min(effective_blocks, per_chapter)
    scaled = max(per_chapter, min(18, round(effective_blocks / 12) + 4))
    return min(effective_blocks, scaled)


def chapter_note_limit(section: DocumentSection, per_chapter: int) -> int:
    """Compute effective language note limit for `section` using `scaled_chapter_note_limit`.

    Uses non-heading textual block count (falling back to total textual blocks when a section
    consists only of headings) so short chapters are capped and long chapters (> 35 body blocks)
    scale automatically from `per_chapter` up to 18 notes.
    For short chapters (`4 <= effective_blocks <= 35` and `< 2_200` words), applies a
    word-density cap `max(2, math.ceil(chapter_words / 250))`.
    """
    if per_chapter <= 0:
        return 0
    blocks = textual_blocks(section)
    if not blocks:
        return 0
    body_blocks = sum(1 for block in blocks if block.type is not BlockType.HEADING)
    effective_blocks = body_blocks if body_blocks > 0 else len(blocks)
    base_limit = scaled_chapter_note_limit(effective_blocks, per_chapter)
    if 4 <= effective_blocks <= 35:
        chapter_words = sum(len(block.text.split()) for block in blocks)
        if chapter_words < 2_200:
            density_cap = max(2, math.ceil(chapter_words / 250))
            return min(base_limit, density_cap)
    return base_limit


class AliasedBlocksContext:
    """Common base for contexts that address blocks via aliases `b1..bN`.

    The alias mapping is populated by subclasses: here we only handle parsing
    the model response, identical for both chapter analysis and block group processing.
    """

    __slots__ = ()

    block_ids_by_alias: Mapping[str, str]

    @property
    def aliases(self) -> tuple[str, ...]:
        """Aliases of provided blocks in original document order."""
        return tuple(self.block_ids_by_alias)

    def block_id_for(self, alias: str) -> str:
        """Stable block identifier for an alias returned by the model."""
        block_id = self.block_ids_by_alias.get(alias)
        if block_id is None:
            raise ContextBuildError(f"блок {alias} в запрос не передавался")
        return block_id


@dataclass(frozen=True, slots=True)
class ChapterAnalysisContext(AliasedBlocksContext):
    """Ready chapter analysis request along with metadata for parsing response.

    `block_ids_by_alias` maps model response aliases back to stable block IDs,
    `expectation` describes expected output as seen by the model: retry repair
    instructions list aliases rather than internal UUIDs.
    """

    section_id: str
    request: LLMRequest[ChapterAnalysisResponse | NarrativeAnalysisResponse | PedagogicalAnalysisResponse]
    block_ids_by_alias: Mapping[str, str]
    expectation: ResultExpectation
    visible_texts_by_alias: Mapping[str, str] = field(default_factory=dict)
    before_you_read_limit: int = 10
    language_notes_per_chapter: int = 8
    note_limits_by_block: Mapping[str, int] | None = None
    note_group_limits: tuple[tuple[tuple[str, ...], int], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "block_ids_by_alias", MappingProxyType(dict(self.block_ids_by_alias))
        )
        object.__setattr__(self, "visible_texts_by_alias", MappingProxyType(dict(self.visible_texts_by_alias)))
        if self.note_limits_by_block is not None:
            object.__setattr__(self, "note_limits_by_block", MappingProxyType(dict(self.note_limits_by_block)))


@dataclass(frozen=True, slots=True)
class _LazyTranslationInput:
    """Deferred evaluation of mandatory translation input without optional neighbours."""

    builder: ContextBuilder
    document: CanonicalDocument
    section: DocumentSection
    unit: TranslationUnit
    analysis: ChapterAnalysis
    glossary: GlossarySnapshot
    candidates: tuple[GlossaryCandidate, ...]
    recovery_child: bool = False
    pure_read_as_is_aliases: frozenset[str] = frozenset()
    pronunciation_version: int | None = None
    regeneration: bool = False
    segment_lines: bool = True
    explained_block: str | None = None
    shape_instructions: str = ""
    previously_glossed_lemmas: frozenset[str] = frozenset()
    book_false_friends: tuple[tuple[str, str], ...] = ()
    prior_speech_markers: tuple[str, ...] = ()
    prior_address_rules: tuple[str, ...] = ()
    prior_lexical_rules: tuple[str, ...] = ()

    def __call__(self) -> str:
        return self.builder._translation_input(
            document=self.document,
            section=self.section,
            unit=self.unit,
            analysis=self.analysis,
            glossary=self.glossary,
            candidates=self.candidates,
            neighbours=(),
            recovery_child=self.recovery_child,
            pure_read_as_is_aliases=self.pure_read_as_is_aliases,
            pronunciation_version=self.pronunciation_version,
            regeneration=self.regeneration,
            segment_lines=self.segment_lines,
            explained_block=self.explained_block,
            shape_instructions=self.shape_instructions,
            previously_glossed_lemmas=self.previously_glossed_lemmas,
            book_false_friends=self.book_false_friends,
            prior_speech_markers=self.prior_speech_markers,
            prior_address_rules=self.prior_address_rules,
            prior_lexical_rules=self.prior_lexical_rules,
        )

    def _fields_tuple(self) -> tuple[object, ...]:
        return (
            self.builder,
            self.document,
            self.section,
            self.unit,
            self.analysis,
            self.glossary,
            self.candidates,
            self.recovery_child,
            self.pure_read_as_is_aliases,
            self.pronunciation_version,
            self.regeneration,
            self.segment_lines,
            self.explained_block,
            self.shape_instructions,
            self.previously_glossed_lemmas,
            self.book_false_friends,
            self.prior_speech_markers,
            self.prior_address_rules,
            self.prior_lexical_rules,
        )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _LazyTranslationInput):
            return self._fields_tuple() == other._fields_tuple()
        if isinstance(other, str):
            return self() == other
        return NotImplemented


@dataclass(frozen=True, slots=True)
class TranslationContext(AliasedBlocksContext):
    """Ready request for processing a single block group (PRD § 13, ALG-04).

    `expectation` lists aliases along with treatments from the saved plan:
    retry repair instructions identify blocks as the model saw them and repeat
    the required treatment (ALG-05).

    `explained_expressions` — `Before You Read` expressions for this chapter: passed
    in the prompt to prevent duplication, with use case filtering out repeats if returned (PRD § 19.3).
    `explained_entries` also retains full explanations to compare note contents so that
    independent new linguistic facts about the same excerpt are not lost.
    `input_without_optional_neighbours` retains the mandatory request independently of raw
    source neighbours, allowing a capacity retry without editing any mandatory content.
    """

    section_id: str
    unit_id: str
    request: LLMRequest[TranslationResultResponse]
    block_ids_by_alias: Mapping[str, str]
    expectation: ResultExpectation
    explained_expressions: tuple[str, ...] = ()
    explained_entries: tuple[tuple[str, str], ...] = ()
    content_plan: ContentPlan | None = None
    before_you_read: tuple[BeforeYouReadEntry, ...] = ()
    _input_without_optional_neighbours: str | _LazyTranslationInput | None = None
    pure_read_as_is_aliases: frozenset[str] = frozenset()
    difficulty_ids_by_alias: Mapping[str, str] = field(default_factory=dict)

    def __init__(
        self,
        section_id: str,
        unit_id: str,
        request: LLMRequest[TranslationResultResponse],
        block_ids_by_alias: Mapping[str, str],
        expectation: ResultExpectation,
        explained_expressions: tuple[str, ...] = (),
        explained_entries: tuple[tuple[str, str], ...] = (),
        content_plan: ContentPlan | None = None,
        before_you_read: tuple[BeforeYouReadEntry, ...] = (),
        input_without_optional_neighbours: str | _LazyTranslationInput | None = None,
        pure_read_as_is_aliases: Iterable[str] = frozenset(),
        difficulty_ids_by_alias: Mapping[str, str] = MappingProxyType({}),
        *,
        _input_without_optional_neighbours: str | _LazyTranslationInput | None = None,
    ) -> None:
        object.__setattr__(self, "section_id", section_id)
        object.__setattr__(self, "unit_id", unit_id)
        object.__setattr__(self, "request", request)
        object.__setattr__(self, "block_ids_by_alias", block_ids_by_alias)
        object.__setattr__(self, "expectation", expectation)
        object.__setattr__(self, "explained_expressions", explained_expressions)
        object.__setattr__(self, "explained_entries", explained_entries)
        object.__setattr__(self, "content_plan", content_plan)
        object.__setattr__(self, "before_you_read", before_you_read)
        object.__setattr__(
            self,
            "_input_without_optional_neighbours",
            _input_without_optional_neighbours
            if _input_without_optional_neighbours is not None
            else input_without_optional_neighbours,
        )
        object.__setattr__(self, "pure_read_as_is_aliases", pure_read_as_is_aliases)
        object.__setattr__(self, "difficulty_ids_by_alias", difficulty_ids_by_alias)
        self.__post_init__()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "block_ids_by_alias", MappingProxyType(dict(self.block_ids_by_alias))
        )
        object.__setattr__(
            self, "pure_read_as_is_aliases", frozenset(self.pure_read_as_is_aliases)
        )
        object.__setattr__(
            self,
            "difficulty_ids_by_alias",
            MappingProxyType(dict(self.difficulty_ids_by_alias)),
        )

    @property
    def input_without_optional_neighbours(self) -> str | None:
        value = self._input_without_optional_neighbours
        if isinstance(value, _LazyTranslationInput):
            resolved = value()
            object.__setattr__(self, "_input_without_optional_neighbours", resolved)
            return resolved
        if callable(value):
            resolved = cast(str | None, value())
            object.__setattr__(self, "_input_without_optional_neighbours", resolved)
            return resolved
        return value

    def to_aliases(self, message: str) -> str:
        """Validation message with internal block IDs replaced by prompt aliases.

        Rejection reasons are sent to the model with repair instructions (ALG-05),
        while validation checks format messages using internal block IDs the model never saw.
        """
        replacements: dict[str, str] = {
            block_id: alias
            for alias, block_id in self.block_ids_by_alias.items()
            if block_id
        }
        for alias, difficulty_id in self.difficulty_ids_by_alias.items():
            if difficulty_id:
                replacements[difficulty_id] = alias
        if self.content_plan is not None:
            unit_block_ids = set(self.block_ids_by_alias.values())
            fact_index = 0
            for fact in self.content_plan.context_facts:
                if fact.subject_anchor.block_id not in unit_block_ids:
                    continue
                fact_index += 1
                if fact.id:
                    replacements.setdefault(fact.id, f"f{fact_index}")
        if not replacements:
            return message
        pattern = re.compile(
            r"(?<![0-9A-Za-z_-])(?:"
            + "|".join(
                re.escape(raw_id)
                for raw_id in sorted(replacements, key=len, reverse=True)
            )
            + r")(?![0-9A-Za-z_-])"
        )
        return pattern.sub(lambda match: replacements[match.group(0)], message)

    @property
    def has_optional_neighbours(self) -> bool:
        """Whether source neighbours can be removed after a verified capacity failure."""
        return self._input_without_optional_neighbours is not None

    def without_optional_neighbours(self) -> TranslationContext:
        """Keep all mandatory input, instructions, output identities and request metadata."""
        mandatory_input = self.input_without_optional_neighbours
        if mandatory_input is None:
            return self
        return replace(
            self,
            request=replace(self.request, input_text=mandatory_input),
            _input_without_optional_neighbours=None,
        )

    def to_block_ids(
        self, payload: TranslationResultResponse
    ) -> TranslationResultResponse:
        """Model response translated from prompt aliases back to group block IDs.

        An alias absent from the request indicates a result for a foreign block (PRD § 15).
        Composition checks operate on group block IDs, so such responses are rejected
        here with the same expectation as other blocking checks: retries get block lists
        rather than bare messages.
        """
        unknown = sorted(
            {
                alias
                for alias in (*payload.block_ids, *(
                    note.source_block_id for note in payload.language_notes
                ), *(e.source_block_id for e in payload.content_evidence))
                if alias not in self.block_ids_by_alias
            }
        )
        if unknown:
            raise ResultValidationError(
                f"ответ группы {self.unit_id} относится к блокам вне запроса: {unknown}",
                expectation=self.expectation,
            )
        returned_aliases = {block.source_block_id for block in payload.blocks}
        omitted_pure = self.pure_read_as_is_aliases - returned_aliases
        if omitted_pure:
            blocks_iter = iter(payload.blocks)
            merged_blocks: list[BlockResultResponse] = []
            for alias in self.block_ids_by_alias:
                if alias in omitted_pure:
                    merged_blocks.append(
                        BlockResultResponse(
                            source_block_id=self.block_id_for(alias),
                            treatment=BlockTreatment.READ_AS_IS,
                            translated_text=None,
                            glossary_hints=(),
                        )
                    )
                elif (next_block := next(blocks_iter, None)) is not None:
                    merged_blocks.append(
                        replace(
                            next_block,
                            source_block_id=self.block_id_for(next_block.source_block_id),
                        )
                    )
            for next_block in blocks_iter:
                merged_blocks.append(
                    replace(
                        next_block,
                        source_block_id=self.block_id_for(next_block.source_block_id),
                    )
                )
            resolved_blocks = tuple(merged_blocks)
        else:
            resolved_blocks = tuple(
                replace(block, source_block_id=self.block_id_for(block.source_block_id))
                for block in payload.blocks
            )
        return TranslationResultResponse(
            pronunciation_candidates=tuple(replace(candidate, anchor=replace(candidate.anchor,
                block_id=self.block_ids_by_alias.get(candidate.anchor.block_id, '')))
                for candidate in payload.pronunciation_candidates),
            fragment_assistances=tuple(
                replace(
                    item,
                    difficulty_id=self.difficulty_ids_by_alias.get(
                        item.difficulty_id, item.difficulty_id
                    ),
                )
                for item in payload.fragment_assistances
            ),
            content_evidence=tuple(
                replace(
                    e,
                    source_block_id=self.block_id_for(e.source_block_id),
                    difficulty_id=self.difficulty_ids_by_alias.get(
                        e.difficulty_id, e.difficulty_id
                    ),
                )
                for e in payload.content_evidence
            ),
            blocks=resolved_blocks,
            language_notes=tuple(
                replace(note, source_block_id=self.block_id_for(note.source_block_id))
                for note in payload.language_notes
            ),
        )


@dataclass(frozen=True, slots=True)
class _NeighbourBlocks:
    """Neighbouring source text on one side: paragraphs before or after the block."""

    title: str
    blocks: tuple[DocumentBlock, ...]


_STEM_SUFFIXES = ("'s", "ies", "ing", "ed", "es", "s")


def _stem_word(word: str) -> set[str]:
    stems = {word}
    for suf in _STEM_SUFFIXES:
        if word.endswith(suf) and len(word) > len(suf) + 2:
            base = word[:-len(suf)]
            stems.add(base)
            if suf == "ies":
                stems.add(base + "y")
    return stems


def _extract_word_stems(text: str) -> set[str]:
    words = re.findall(r"[A-Za-zА-Яа-я0-9]+", text.casefold())
    stems: set[str] = set()
    for w in words:
        stems.update(_stem_word(w))
    return stems


_GLOSSARY_STOP_WORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "from",
    "mr", "mrs", "ms", "miss", "dr", "sir", "st", "lady", "lord",
})


_INITIAL_BEFORE_SURNAME = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9])"
    r"(?:(?P<dotted>(?:[A-ZА-ЯЁ]\.\s*)+)"
    r"|(?P<honorific>\b(?:Mr|Mrs|Ms|Miss|Dr|Prof|Professor|Sir|Lady|Lord)\.?\s+)?"
    r"(?P<plain>(?:[A-ZА-ЯЁ]\s+)+))"
    r"(?P<surname>[A-Za-zА-Яа-яЁё]{2,})"
)

_FULL_NAME_CANDIDATE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9])"
    r"(?P<given>(?:[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё]+\s+){1,3})"
    r"(?P<surname>[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё]+)"
)


def _stems_overlap(left: str, right: str) -> bool:
    return bool(_stem_word(left) & _stem_word(right))


def _matches_initials_in_text(
    significant_words: Sequence[str],
    blocks_text: str,
    word_stems: set[str],
) -> bool:
    """Link initial-based person names (`Mr A. Pendelton`) with full names (`Arthur Pendelton`)."""
    if len(significant_words) < 2:
        return False
    surname = significant_words[-1]
    if len(surname) < 2 or not any(stem in word_stems for stem in _stem_word(surname)):
        return False
    given = significant_words[:-1]

    # Direction 1: full-name term (Arthur Pendelton) vs initial-form text (Mr A. Pendelton / A. Pendelton).
    if all(len(word) >= 2 and word[0].isalpha() for word in given):
        for match in _INITIAL_BEFORE_SURNAME.finditer(blocks_text):
            matched_surname = match.group("surname")
            if not matched_surname[0].isupper() or not _stems_overlap(
                surname, matched_surname.casefold()
            ):
                continue
            dotted = match.group("dotted")
            if dotted is not None:
                initials = tuple(ch.casefold() for ch in dotted if ch.isalpha())
            else:
                plain = match.group("plain") or ""
                initials = tuple(ch.casefold() for ch in plain if ch.isalpha())
                if not match.group("honorific") and initials and initials[0] in {"a", "i"}:
                    continue
            if initials and all(g.startswith(init) for g, init in zip(given, initials, strict=False)):
                return True

    # Direction 2: initial-form term (Mr A. Pendelton / A. Pendelton) vs full-name text (Arthur Pendelton).
    if all(len(word) == 1 and word.isalpha() for word in given):
        for match in _FULL_NAME_CANDIDATE.finditer(blocks_text):
            matched_surname = match.group("surname")
            if not _stems_overlap(surname, matched_surname.casefold()):
                continue
            raw_given = re.findall(r"[A-Za-zА-Яа-яЁё]+", match.group("given").casefold())
            candidate_given = [w for w in raw_given if w not in _GLOSSARY_STOP_WORDS]
            if len(candidate_given) < len(given):
                continue
            if all(cg.startswith(init) for cg, init in zip(candidate_given, given, strict=False)):
                return True
            if len(candidate_given) > len(given) and all(
                cg.startswith(init)
                for cg, init in zip(candidate_given[-len(given) :], given, strict=True)
            ):
                return True

    return False


def _matches_single_term_in_text(
    term_source: str,
    blocks_text: str,
    word_stems: set[str],
    haystack: str,
) -> bool:
    key = glossary_key(term_source)
    if not key:
        return False
    if key in haystack:
        return True
    term_words = re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", term_source.casefold())
    if not term_words:
        return False
    significant_words = [w for w in term_words if w not in _GLOSSARY_STOP_WORDS] or term_words
    if all(
        any(stem in word_stems for stem in _stem_word(w))
        for w in significant_words
    ):
        return True
    return _matches_initials_in_text(significant_words, blocks_text, word_stems)


def _matches_chapter_text(
    term_source: str,
    blocks_text: str,
    word_stems: set[str],
    *,
    normalized_blocks_text: str | None = None,
    aliases: Sequence[str] = (),
) -> bool:
    """Checks whether a glossary term (or any of its aliases) appears in the chapter text (P2.T2, AC-006)."""
    haystack = (
        glossary_key(blocks_text)
        if normalized_blocks_text is None
        else normalized_blocks_text
    )
    if _matches_single_term_in_text(term_source, blocks_text, word_stems, haystack):
        return True
    return any(
        _matches_single_term_in_text(alias, blocks_text, word_stems, haystack)
        for alias in aliases
    )


class ContextBuilder:
    """Assembles prompt context according to PRD § 13 policy."""

    def __init__(
        self,
        *,
        max_accumulated_candidates: int = DEFAULT_MAX_ACCUMULATED_CANDIDATES,
        regeneration_context_blocks: int = DEFAULT_REGENERATION_CONTEXT_BLOCKS,
        language_notes_per_chapter: int = 8,
        content_plan_profile: str = "content-plan-v3",
        max_unit_source_chars: int = 8000,
        max_unit_blocks: int = 16,
        reader_level: str = "b2",
        prompt_templates: Mapping[str, Any] | None = None,
        user_decisions: Iterable[TermConcept] = (),
        nonbinding_suggestions: Iterable[TermConcept | GlossaryCandidate] = (),
        name_translation_policy: NameTranslationPolicy | Mapping[str, object] | None = None,
        extract_scene_visual_facts: bool = False,
        pronunciation_variant: str | None = None,
    ) -> None:
        if content_plan_profile != "content-plan-v3":
            raise ContextBuildError("неизвестный профиль содержательного плана")
        if max_unit_source_chars < 1:
            raise ContextBuildError("предел размера группы должен быть положительным")
        if isinstance(max_unit_blocks, bool) or max_unit_blocks < 1:
            raise ContextBuildError("предел числа блоков в группе должен быть положительным")
        self._max_unit_source_chars = max_unit_source_chars
        self._max_unit_blocks = max_unit_blocks
        self._extract_scene_visual_facts = bool(extract_scene_visual_facts)
        self._pronunciation_variant: str | None = (
            pronunciation_variant.strip().lower()
            if isinstance(pronunciation_variant, str) and pronunciation_variant.strip()
            else None
        )
        self._content_plan_profile = "content-plan-v3"
        self._reader_level = reader_level.strip().lower()
        self._prompt_templates = MappingProxyType(dict(prompt_templates or {}))
        if prompt_templates is not None:
            try:
                validate_prompt_pack_version(
                    self._prompt_templates,
                    effective_profile=self._content_plan_profile,
                )
            except ValueError as exc:
                raise ContextBuildError(str(exc)) from None
        contract_marker = self._prompt_templates.get('analysis_contract_version')
        if contract_marker is not None and (type(contract_marker) is not int or contract_marker != 5):
            raise ContextBuildError('неизвестная версия контракта анализа')
        self._analysis_contract_version = 5
        saved_policy = self._prompt_templates.get('name_translation_policy')
        self._name_translation_policy = _name_policy(name_translation_policy if name_translation_policy is not None else saved_policy)
        self._user_decisions = tuple(user_decisions)
        self._nonbinding_suggestions = tuple(nonbinding_suggestions)
        self._english_help = bool(self._prompt_templates.get("english_help"))
        raw_pronunciation_version = self._prompt_templates.get('pronunciation_candidates_version')
        if raw_pronunciation_version is not None and (
                type(raw_pronunciation_version) is not int or raw_pronunciation_version not in {1, 2}
                or not self._prompt_templates.get('pronunciation_processing')):
            raise ContextBuildError('неизвестный режим кандидатов произношения')
        self._pronunciation_version: int | None = (
            raw_pronunciation_version if type(raw_pronunciation_version) is int else None
        )
        if max_accumulated_candidates < 0:
            raise ContextBuildError(
                "ограничение числа накопленных кандидатов не может быть отрицательным"
            )
        if regeneration_context_blocks < 0:
            raise ContextBuildError(
                "число соседних блоков контекста не может быть отрицательным"
            )
        if language_notes_per_chapter < 0:
            raise ContextBuildError(
                "число языковых заметок на главу не может быть отрицательным"
            )
        self._max_accumulated_candidates = max_accumulated_candidates
        self._regeneration_context_blocks = regeneration_context_blocks
        self._language_notes_per_chapter = language_notes_per_chapter

    @property
    def name_translation_policy(self) -> NameTranslationPolicy | None:
        return self._name_translation_policy

    def for_chapter_narrative_analysis(
        self, document: CanonicalDocument, section: DocumentSection,
        accumulated_candidates: Iterable[GlossaryCandidate] = (),
        user_decisions: Iterable[TermConcept] | None = None,
        nonbinding_suggestions: Iterable[TermConcept | GlossaryCandidate] | None = None,
        *, fragment: ChapterFragment | None = None, fragment_count: int = 1,
        findings: FragmentFindings | None = None,
    ) -> ChapterAnalysisContext:
        """Narrative source and glossary context, independent of reader settings."""
        if fragment_count < 1 or (fragment is not None and fragment.order >= fragment_count):
            raise ContextBuildError('фрагмент не входит в указанное число частей главы')
        blocks = fragment.blocks if fragment is not None else textual_blocks(section)
        if not blocks:
            raise ContextBuildError(f"глава {section.id} не содержит текстовых блоков")
        aliases = {_alias(i): b.id for i, b in enumerate(blocks, 1)}
        visible = {a: source_text_for_model(b) for a, b in zip(aliases, blocks, strict=True)}
        dynamic_notes: list[str] = []
        instructions = self._prompt_templates.get('narrative_analysis') or narrative_prompt(
            document.source_language,
            document.target_language,
            self._name_translation_policy,
            extract_scene_visual_facts=self._extract_scene_visual_facts,
        )
        if has_meaningful_part_title(section):
            dynamic_notes.append(
                'Это разделитель части с содержательным подзаголовком: верни scenes=[], '
                'вынеси ключевые неологизмы, термины и имена из заголовка в glossary_candidates, '
                f'а в chapter_summary верни нейтральный заголовок части на языке оригинала '
                f'({document.source_language}) без выдумывания сюжета.'
            )
        elif getattr(
            document,
            "is_non_story_section",
            getattr(document, "is_front_matter", lambda _s: False),
        )(section) or section.is_notes_only:
            dynamic_notes.append('Это служебный раздел: верни scenes=[].')
        if fragment is not None and fragment_count > 1:
            dynamic_notes.append(
                'Заполняй context_facts (speaker, pronoun_referent) для неатрибутированных/местоименных '
                'реплик и неоднозначных местоимений равномерно с первого до последнего диалогового '
                'блока текущего фрагмента, не пропуская начало нового фрагмента.'
            )
        if fragment is not None and findings is not None:
            dynamic_notes.append(
                'В translation_instructions этого фрагмента добавляй только новые указания: '
                'не повторяй уже зафиксированные в предыдущих частях пары обращения «ты/вы» и общий тон.'
            )
        return ChapterAnalysisContext(section_id=section.id,
            request=LLMRequest(kind=LLMResponseKind.CHAPTER_ANALYSIS_NARRATIVE,
                instructions=instructions, input_text=self._chapter_input(
                    document=document, section=section, blocks=blocks,
                    accumulated_candidates=accumulated_candidates, user_decisions=user_decisions,
                    nonbinding_suggestions=nonbinding_suggestions,
                    fragment_label=_fragment_label(fragment.order, fragment_count) if fragment else None,
                    findings=findings, visible_texts_by_alias=visible,
                    dynamic_notes=dynamic_notes),
                name_translation_policy_version=self._name_translation_policy.version if self._name_translation_policy else None),
            block_ids_by_alias=aliases, visible_texts_by_alias=visible,
            expectation=ResultExpectation(target_language=document.target_language,
                blocks=tuple(ExpectedBlock(block_id=a) for a in aliases)),
            before_you_read_limit=0, language_notes_per_chapter=0)

    def for_chapter_pedagogical_analysis(
        self, document: CanonicalDocument, section: DocumentSection, *,
        narrative_summary: str, narrative_instructions: str = "",
        context_facts: Sequence[ContextFact] = (),
        glossary_candidates: Iterable[GlossaryCandidate | GlossaryCandidateResponse] = (),
        accumulated_candidates: Iterable[GlossaryCandidate] = (),
        user_decisions: Iterable[TermConcept] | None = None,
        fragment: ChapterFragment | None = None, fragment_count: int = 1,
        before_you_read_limit: int | None = None,
        language_notes_limit: int | None = None,
        cumulative_words_before: int = 0,
        total_story_words: int = 0,
        prior_explained_topics: Sequence[str] = (),
        prior_chapter_topics: Sequence[str] = (),
        prior_glossed_lemmas: Sequence[str] = (),
    ) -> ChapterAnalysisContext:
        """Source-bound pedagogical context with existing chapter and group budgets."""
        if fragment_count < 1 or (fragment is not None and fragment.order >= fragment_count):
            raise ContextBuildError('фрагмент не входит в указанное число частей главы')
        order = fragment.order if fragment else 0
        fragment_a2_summary_check = (
            'Фрагментная проверка: даже если ниже показана только часть блоков, '
            'reader_chapter_summary обязан пересказывать всю главу целиком строго по '
            'chapter_summary из раздела «Принятый повествовательный анализ» '
            '(а не только события этого фрагмента).'
        )
        instructions = self._prompt_templates.get('pedagogical_analysis') or pedagogical_prompt(
            document.source_language,
            document.target_language,
            self._reader_level,
            english_help=self._english_help,
        )
        raw_decisions = tuple(self._user_decisions if user_decisions is None else user_decisions)
        chapter_candidates = _pedagogical_glossary_candidates(
            glossary_candidates,
            user_decisions=raw_decisions,
            target_language=document.target_language,
        )
        effective_notes = chapter_note_limit(section, self._language_notes_per_chapter)
        context = self._chapter_context(document=document, section=section,
            blocks=fragment.blocks if fragment else textual_blocks(section),
            accumulated_candidates=(*accumulated_candidates, *chapter_candidates),
            user_decisions=user_decisions,
            nonbinding_suggestions=(), instructions=instructions,
            fragment_label=_fragment_label(order, fragment_count) if fragment else None,
            before_you_read_limit=(10 // fragment_count + (order < 10 % fragment_count)
                if before_you_read_limit is None else before_you_read_limit),
            language_notes_limit=(effective_notes // fragment_count +
                (order < effective_notes % fragment_count)
                if language_notes_limit is None else language_notes_limit),
            pedagogical=True,
            extra_match_text=narrative_summary)
        aliases_by_block_id = {b_id: alias for alias, b_id in context.block_ids_by_alias.items()}
        accepted = (
            '\n\nПринятый повествовательный анализ '
            '(context_facts: b=блок, kind=тип, cert=уверенность, val=значение, q=цитата, joint=связанные блоки):\n'
            + json.dumps(
                dict(
                    chapter_summary=narrative_summary,
                    context_facts=_pedagogical_context_facts(context_facts, aliases_by_block_id),
                ),
                ensure_ascii=False,
                sort_keys=True,
                separators=(',', ':'),
            )
        )
        cleaned_narrative_instructions = narrative_instructions.strip()
        if cleaned_narrative_instructions:
            accepted += f'\nУказания переводчику:\n{cleaned_narrative_instructions}'
        extra_sections = [accepted]
        if (
            fragment is not None
            and fragment_count > 1
            and self._reader_level == 'a2'
        ):
            extra_sections.append('\n\n' + fragment_a2_summary_check)
        if self._reader_level == 'a2' and not self._english_help:
            extra_sections.append(
                '\n\n'
                + _a2_progression_guidance(
                    cumulative_words_before, total_story_words=total_story_words
                )
            )
        cleaned_prior_lemmas = tuple(
            dict.fromkeys(
                lemma.strip() for lemma in prior_glossed_lemmas if lemma and lemma.strip()
            )
        )
        if cleaned_prior_lemmas:
            extra_sections.append(
                '\n\nУже разобранная лексика прошлых глав '
                '(не планируй повторно в TRANSLATE и не трать бюджет заметок без нового значения): '
                + ', '.join(cleaned_prior_lemmas)
            )
        cleaned_chapter_topics = tuple(
            dict.fromkeys(topic.strip() for topic in prior_chapter_topics if topic and topic.strip())
        )
        if cleaned_chapter_topics:
            has_structured_memory = any(
                topic.casefold().startswith(("false_friend:", "speech_style:"))
                for topic in cleaned_chapter_topics
            )
            topics_guidance = (
                '(не планируй повторно без нового языкового аспекта; '
                'для false_friend соблюдай установленное значение, '
                'для speech_style не дублируй уже разобранные маркеры):\n'
                if has_structured_memory
                else '(не планируй повторно без нового языкового аспекта):\n'
            )
            extra_sections.append(
                '\n\nУже объяснено в предыдущих главах '
                + topics_guidance
                + '\n'.join(f'- {topic}' for topic in cleaned_chapter_topics)
            )
        cleaned_topics = tuple(
            dict.fromkeys(topic.strip() for topic in prior_explained_topics if topic and topic.strip())
        )
        if cleaned_topics:
            extra_sections.append(
                '\n\nУже объяснено в предыдущих фрагментах этой главы '
                '(не планируй повторно без нового языкового аспекта):\n'
                + '\n'.join(f'- {topic}' for topic in cleaned_topics)
            )
        return replace(context, request=replace(context.request,
            kind=LLMResponseKind.CHAPTER_ANALYSIS_PEDAGOGICAL,
            contract_version=2 if self._reader_level == 'a2' else 1,
            input_text=context.request.input_text + ''.join(extra_sections)))

    def narrative_input_sha256(
        self, document: CanonicalDocument, section: DocumentSection,
        accumulated_candidates: Iterable[GlossaryCandidate] = (),
        user_decisions: Iterable[TermConcept] | None = None,
        nonbinding_suggestions: Iterable[TermConcept | GlossaryCandidate] | None = None,
        *, model_dependencies: Mapping[str, object] | None = None,
        max_fragment_blocks: int = DEFAULT_MAX_FRAGMENT_BLOCKS,
    ) -> str:
        context = self.for_chapter_narrative_analysis(document, section, accumulated_candidates,
            user_decisions, nonbinding_suggestions)
        return canonical_sha(dict(schema_version=1, source=[(b.id, b.text) for b in textual_blocks(section)],
            source_language=document.source_language, target_language=document.target_language,
            name_policy=asdict(self._name_translation_policy) if self._name_translation_policy else None,
            instructions=context.request.instructions, input=context.request.input_text,
            model=dict(model_dependencies or {}), max_fragment_blocks=max_fragment_blocks))

    def pedagogical_input_sha256(
        self, document: CanonicalDocument, section: DocumentSection, *,
        narrative_output_sha256: str, narrative_summary: str = '',
        narrative_instructions: str = '',
        context_facts: Sequence[ContextFact] = (),
        glossary_candidates: Iterable[GlossaryCandidate | GlossaryCandidateResponse] = (),
        accumulated_candidates: Iterable[GlossaryCandidate] = (),
        user_decisions: Iterable[TermConcept] | None = None,
        model_dependencies: Mapping[str, object] | None = None,
        max_fragment_blocks: int = DEFAULT_MAX_FRAGMENT_BLOCKS,
        cumulative_words_before: int = 0,
        total_story_words: int = 0,
        prior_chapter_topics: Sequence[str] = (),
        prior_glossed_lemmas: Sequence[str] = (),
    ) -> str:
        context = self.for_chapter_pedagogical_analysis(document, section,
            narrative_summary=narrative_summary,
            narrative_instructions=narrative_instructions,
            context_facts=context_facts,
            glossary_candidates=glossary_candidates,
            accumulated_candidates=accumulated_candidates, user_decisions=user_decisions,
            cumulative_words_before=cumulative_words_before,
            total_story_words=total_story_words,
            prior_chapter_topics=prior_chapter_topics,
            prior_glossed_lemmas=prior_glossed_lemmas)
        sha_payload: dict[str, Any] = dict(schema_version=1, narrative_output_sha256=narrative_output_sha256,
            source=[(b.id, b.text) for b in textual_blocks(section)],
            instructions=context.request.instructions, input=context.request.input_text,
            contract_version=context.request.contract_version, reader_level=self._reader_level,
            english_help=self._english_help, before_you_read_limit=context.before_you_read_limit,
            notes=context.language_notes_per_chapter, note_limits=dict(context.note_limits_by_block or {}),
            note_groups=context.note_group_limits, model=dict(model_dependencies or {}),
            max_fragment_blocks=max_fragment_blocks)
        cleaned_lemmas = tuple(
            dict.fromkeys(
                lemma.strip() for lemma in prior_glossed_lemmas if lemma and lemma.strip()
            )
        )
        if cleaned_lemmas:
            sha_payload["prior_glossed_lemmas"] = cleaned_lemmas
        return canonical_sha(sha_payload)

    def for_chapter_analysis(
        self,
        *,
        document: CanonicalDocument,
        section: DocumentSection,
        accumulated_candidates: Iterable[GlossaryCandidate] = (),
        user_decisions: Iterable[TermConcept] | None = None,
        nonbinding_suggestions: Iterable[TermConcept | GlossaryCandidate] | None = None,
    ) -> ChapterAnalysisContext:
        """Context for analyzing a single chapter (PRD § 11, § 13, § 14, § 19).

        `accumulated_candidates` — glossary candidates from previous chapters in reading order.
        Text of neighbouring chapters is not passed.
        """
        blocks = textual_blocks(section)
        if not blocks:
            raise ContextBuildError(
                f"глава {section.id} не содержит текстовых блоков: анализировать нечего"
            )
        instructions = self._prompt_templates.get("analysis") or monolithic_v5_prompt(
            document.source_language,
            document.target_language,
            self._reader_level,
            scope="chapter",
            english_help=self._english_help,
            name_policy=self._name_translation_policy,
        )
        return self._chapter_context(
            document=document,
            section=section,
            blocks=blocks,
            accumulated_candidates=accumulated_candidates,
            instructions=instructions,
            user_decisions=user_decisions,
            nonbinding_suggestions=nonbinding_suggestions,
            fragment_label=None,
        )

    def for_chapter_fragment(
        self,
        *,
        document: CanonicalDocument,
        section: DocumentSection,
        fragment: ChapterFragment,
        fragment_count: int,
        accumulated_candidates: Iterable[GlossaryCandidate] = (),
        findings: FragmentFindings | None = None,
        user_decisions: Iterable[TermConcept] | None = None,
        nonbinding_suggestions: Iterable[TermConcept | GlossaryCandidate] | None = None,
    ) -> ChapterAnalysisContext:
        """Context for analyzing a single fragment of a long chapter (PRD § 14, ALG-03).

        Fallback scenario: chapters that do not fit into a single prompt are seen in parts.
        A fragment receives only its blocks — neither the rest of the chapter nor neighbouring
        chapters are in the request. Findings from previous parts help return a cumulative
        summary from chapter start to the end of the current fragment.
        """
        if fragment_count < 1 or fragment.order >= fragment_count:
            raise ContextBuildError(
                f"фрагмент {fragment.order} не входит в главу {section.id} "
                f"из {fragment_count} фрагментов"
            )
        effective_notes = chapter_note_limit(section, self._language_notes_per_chapter)
        instructions = self._prompt_templates.get("fragment") or monolithic_v5_prompt(
            document.source_language,
            document.target_language,
            self._reader_level,
            scope="fragment",
            english_help=self._english_help,
            name_policy=self._name_translation_policy,
        )
        return self._chapter_context(
            document=document,
            section=section,
            blocks=fragment.blocks,
            accumulated_candidates=accumulated_candidates,
            instructions=instructions,
            user_decisions=user_decisions,
            nonbinding_suggestions=nonbinding_suggestions,
            before_you_read_limit=10 // fragment_count + (fragment.order < 10 % fragment_count),
            language_notes_limit=(
                effective_notes // fragment_count
                + (fragment.order < effective_notes % fragment_count)
            ),
            fragment_label=_fragment_label(fragment.order, fragment_count),
            findings=findings if fragment.order > 0 else None,
        )

    def for_translation_unit(
        self,
        *,
        document: CanonicalDocument,
        section: DocumentSection,
        unit: TranslationUnit,
        analysis: ChapterAnalysis,
        glossary: GlossarySnapshot,
        book_candidates: Iterable[GlossaryCandidate] = (),
        recovery_child: bool = False,
        policy_version: str = LEGACY_TRANSLATION_POLICY,
        previously_glossed_lemmas: Collection[str] = (),
        book_false_friends: Sequence[tuple[str, str]] = (),
        prior_speech_markers: Sequence[str] = (),
        prior_analyses: Sequence[ChapterAnalysis] = (),
    ) -> TranslationContext:
        """Context for processing a single block group (PRD § 10, § 13, § 19.3, ALG-04).

        The request includes the group itself with treatments from the saved plan,
        the run glossary snapshot, chapter translation instructions, and its summary.
        Results from other groups and neighbouring chapter text are excluded. `book_candidates`
        contains candidates from all analyzed chapters: user-rejected model variants are known
        from them, so instructions referencing such variants are omitted.
        """
        policy = require_policy(policy_version)
        instructions = self._prompt_templates.get("translation") or translation_prompt(
            source_language=document.source_language,
            target_language=document.target_language,
            reader_level=self._reader_level,
            scope="unit",
            name_policy=self._name_translation_policy,
        )
        return self._translation_context(
            document=document,
            section=section,
            unit=unit,
            analysis=analysis,
            glossary=glossary,
            book_candidates=book_candidates,
            instructions=instructions,
            neighbours=(
                () if policy.version == LEGACY_TRANSLATION_POLICY
                else self._neighbours(section, unit, policy_version=policy.version, document=document)
            ),
            recovery_child=recovery_child,
            policy_version=policy.version,
            previously_glossed_lemmas=previously_glossed_lemmas,
            book_false_friends=book_false_friends,
            prior_speech_markers=prior_speech_markers,
            prior_analyses=prior_analyses,
        )

    def for_block_regeneration(
        self,
        *,
        document: CanonicalDocument,
        section: DocumentSection,
        unit: TranslationUnit,
        analysis: ChapterAnalysis,
        glossary: GlossarySnapshot,
        book_candidates: Iterable[GlossaryCandidate] = (),
        policy_version: str = LEGACY_TRANSLATION_POLICY,
        previously_glossed_lemmas: Collection[str] = (),
        book_false_friends: Sequence[tuple[str, str]] = (),
        prior_speech_markers: Sequence[str] = (),
        prior_analyses: Sequence[ChapterAnalysis] = (),
    ) -> TranslationContext:
        """Context for regenerating a single block (PRD § 13, § 19.3, § 21.5).

        The original block group is not recomputed: the model receives the chosen block
        with its plan treatment, the same chapter digest and glossary snapshot as standard
        processing, plus several neighbouring paragraphs for scene context. Neighbours do
        not receive aliases and no results are expected for them.
        """
        policy = require_policy(policy_version)
        if len(unit.items) != 1:
            raise ContextBuildError(
                f"повторная генерация выполняется по одному блоку, а группа {unit.id} "
                f"содержит {len(unit.items)}"
            )
        instructions = self._prompt_templates.get("regeneration") or translation_prompt(
            source_language=document.source_language,
            target_language=document.target_language,
            reader_level=self._reader_level,
            scope="regeneration",
            name_policy=self._name_translation_policy,
        )
        return self._translation_context(
            document=document,
            section=section,
            unit=unit,
            analysis=analysis,
            glossary=glossary,
            book_candidates=book_candidates,
            instructions=instructions,
            neighbours=self._neighbours(section, unit, policy_version=policy.version, document=document),
            policy_version=policy.version,
            regeneration=True,
            previously_glossed_lemmas=previously_glossed_lemmas,
            book_false_friends=book_false_friends,
            prior_speech_markers=prior_speech_markers,
            prior_analyses=prior_analyses,
        )

    def _translation_context(
        self,
        *,
        document: CanonicalDocument,
        section: DocumentSection,
        unit: TranslationUnit,
        analysis: ChapterAnalysis,
        glossary: GlossarySnapshot,
        book_candidates: Iterable[GlossaryCandidate],
        instructions: str,
        neighbours: Sequence[_NeighbourBlocks],
        recovery_child: bool = False,
        policy_version: str = LEGACY_TRANSLATION_POLICY,
        regeneration: bool = False,
        previously_glossed_lemmas: Collection[str] = (),
        book_false_friends: Sequence[tuple[str, str]] = (),
        prior_speech_markers: Sequence[str] = (),
        prior_analyses: Sequence[ChapterAnalysis] = (),
    ) -> TranslationContext:
        """Ready translation request for given blocks along with response parsing setup."""
        if analysis.content_plan is not None and self._content_plan_profile != analysis.content_plan.profile:
            raise ContextBuildError("сохранённый план требует соответствующий явный профиль")
        version = analysis.content_plan.version if analysis.content_plan is not None else 1
        pronunciation_version = self._pronunciation_version if document.source_language == 'en' else None
        if self._english_help:
            instructions = self._prompt_templates.get("english_help_processing") or english_help_translation_prompt(
                self._reader_level,
                target_language=document.target_language,
                source_dialect=self._pronunciation_variant,
            )
            if pronunciation_version is not None:
                pron_rule = self._prompt_templates.get("pronunciation_processing") or (
                    pronunciation_candidates_compact_rule(self._reader_level)
                    if pronunciation_version == 2
                    else pronunciation_candidates_rule(self._reader_level)
                )
                instructions += "\n\n" + pron_rule
            if policy_version != LEGACY_TRANSLATION_POLICY:
                instructions += "\n\n" + english_help_reliability_v2()
        else:
            if pronunciation_version is not None:
                pron_rule = self._prompt_templates.get("pronunciation_processing") or (
                    pronunciation_candidates_compact_rule(self._reader_level)
                    if pronunciation_version == 2
                    else pronunciation_candidates_rule(self._reader_level)
                )
                instructions += "\n\n" + pron_rule
            if policy_version != LEGACY_TRANSLATION_POLICY:
                instructions += "\n\n" + translation_reliability_v2_core()
        # Контракт 1: нет плана и нет english_help. Строгая схема v1 не принимает segments.
        contract_version = 4 if self._english_help else version
        segment_lines = contract_version != 1
        verse_block_ids = (
            frozenset()
            if self._english_help
            else frozenset(
                verse_block.id
                for run in detect_verse_stanza_runs(textual_blocks(section))
                for verse_block in run
            )
        )
        input_shape_instructions = (
            ""
            if self._english_help
            else _shape_instructions(
                unit,
                segment_lines=segment_lines,
                english_help=False,
                verse_block_ids=verse_block_ids,
            )
        )
        if unit.section_id != section.id:
            raise ContextBuildError(
                f"группа {unit.id} собрана из блоков главы {unit.section_id}, "
                f"а не {section.id}"
            )
        aliases = {
            _alias(index): item.block.id
            for index, item in enumerate(unit.items, start=1)
        }
        uncovered_owners = {d.owner_block_id for d in _uncovered_difficulties(analysis)}
        candidate_pure = frozenset(
            alias
            for alias, item in zip(aliases, unit.items, strict=True)
            if item.treatment is BlockTreatment.READ_AS_IS
            and item.block.id not in uncovered_owners
        )
        if len(unit.items) > 1:
            if len(candidate_pure) < len(unit.items):
                pure_read_as_is_aliases = candidate_pure
            elif (
                len(candidate_pure) == len(unit.items)
                and (self._pronunciation_version is not None or self._english_help)
            ):
                pure_read_as_is_aliases = candidate_pure - {_alias(1)}
            else:
                pure_read_as_is_aliases = frozenset()
        else:
            pure_read_as_is_aliases = frozenset()
        difficulty_ids_by_alias = _owned_difficulty_aliases(analysis, unit)
        candidates = tuple(
            dict.fromkeys(
                (
                    *analysis.glossary_candidates,
                    *(c for c in book_candidates if c.analysis_id != analysis.id),
                )
            )
        )
        a2_inline_notes = self._reader_level == "a2" and not self._english_help
        explained_block = "" if a2_inline_notes else _explained_expressions(analysis, section)
        normalized_prior_lemmas = frozenset(
            key
            for raw in previously_glossed_lemmas
            if isinstance(raw, str) and (key := vocabulary_dedup_key(raw))
        )
        normalized_false_friends = _normalize_book_false_friends(book_false_friends)
        normalized_speech_markers = _clean_prior_speech_markers(prior_speech_markers)
        normalized_prior_analyses = _ordered_prior_analyses(document, section, prior_analyses)
        prior_address_rules = (
            ()
            if self._english_help or not normalized_prior_analyses
            else prior_book_address_rules(
                normalized_prior_analyses,
                decisions=glossary.mandatory_entries,
            )
        )
        prior_lexical_rules = () if self._english_help else prior_book_lexical_rules(
            prior_story_analyses(document, section, prior_analyses), decisions=glossary.mandatory_entries
        )
        input_text = self._translation_input(
            document=document,
            section=section,
            unit=unit,
            analysis=analysis,
            glossary=glossary,
            candidates=candidates,
            recovery_child=recovery_child,
            pure_read_as_is_aliases=pure_read_as_is_aliases,
            pronunciation_version=pronunciation_version,
            regeneration=regeneration,
            segment_lines=segment_lines,
            explained_block=explained_block,
            neighbours=neighbours,
            shape_instructions=input_shape_instructions,
            previously_glossed_lemmas=normalized_prior_lemmas,
            book_false_friends=normalized_false_friends,
            prior_speech_markers=normalized_speech_markers,
            prior_address_rules=prior_address_rules,
            prior_lexical_rules=prior_lexical_rules,
        )
        mandatory_input = (
            _LazyTranslationInput(
                builder=self,
                document=document,
                section=section,
                unit=unit,
                analysis=analysis,
                glossary=glossary,
                candidates=candidates,
                recovery_child=recovery_child,
                pure_read_as_is_aliases=pure_read_as_is_aliases,
                pronunciation_version=pronunciation_version,
                regeneration=regeneration,
                segment_lines=segment_lines,
                explained_block=explained_block,
                shape_instructions=input_shape_instructions,
                previously_glossed_lemmas=normalized_prior_lemmas,
                book_false_friends=normalized_false_friends,
                prior_speech_markers=normalized_speech_markers,
                prior_address_rules=prior_address_rules,
                prior_lexical_rules=prior_lexical_rules,
            )
            if neighbours and policy_version != LEGACY_TRANSLATION_POLICY
            else None
        )
        return TranslationContext(
            section_id=section.id,
            unit_id=unit.id,
            request=LLMRequest.for_translation(
                pronunciation_candidates_version=pronunciation_version,
                contract_version=contract_version,
                name_translation_policy_version=self._name_translation_policy.version if self._name_translation_policy else None,
                instructions=instructions,
                input_text=input_text,
                block_aliases=tuple(aliases.items()),
            ),
            block_ids_by_alias=aliases,
            expectation=ResultExpectation(
                target_language=document.target_language,
                blocks=tuple(
                    ExpectedBlock(
                        block_id=alias,
                        treatment=item.treatment,
                        context_only=alias in pure_read_as_is_aliases,
                        segment_treatments=(
                            _stored_segment_modes(item)
                            if segment_lines
                            else item.segment_treatments
                        ),
                        whole_translation_allowed=(
                            not segment_lines and len(item.block.segments) >= 2
                        ),
                    )
                    for alias, item in zip(aliases, unit.items, strict=True)
                ),
            ),
            explained_expressions=() if a2_inline_notes else _before_you_read_expressions(analysis, section),
            explained_entries=() if a2_inline_notes else _before_you_read_entries(analysis, section),
            content_plan=analysis.content_plan,
            before_you_read=() if section.is_notes_only else analysis.before_you_read,
            input_without_optional_neighbours=mandatory_input,
            pure_read_as_is_aliases=pure_read_as_is_aliases,
            difficulty_ids_by_alias=difficulty_ids_by_alias,
        )

    def _translation_input(
        self,
        *,
        document: CanonicalDocument,
        section: DocumentSection,
        unit: TranslationUnit,
        analysis: ChapterAnalysis,
        glossary: GlossarySnapshot,
        candidates: Sequence[GlossaryCandidate],
        neighbours: Sequence[_NeighbourBlocks],
        recovery_child: bool = False,
        pure_read_as_is_aliases: frozenset[str] = frozenset(),
        pronunciation_version: int | None = None,
        regeneration: bool = False,
        segment_lines: bool = True,
        explained_block: str | None = None,
        shape_instructions: str = "",
        previously_glossed_lemmas: Collection[str] = (),
        book_false_friends: Sequence[tuple[str, str]] = (),
        prior_speech_markers: Sequence[str] = (),
        prior_address_rules: Sequence[str] = (),
        prior_lexical_rules: Sequence[str] = (),
    ) -> str:
        """Processing request prompt text: header, chapter digest, glossary, and blocks.

        `candidates` — candidates from book chapter analyses: used to check chapter and glossary
        instructions against user-rejected model suggestions.
        """
        if self._english_help:
            budget = 0
        elif analysis.scenes:
            budget = _scene_notes_budget(
                analysis, section, unit, per_chapter=self._language_notes_per_chapter,
            )
            if regeneration and self._language_notes_per_chapter > 0 and textual_blocks(section):
                budget = max(1, budget)
        else:
            budget = notes_budget(
                unit_chars=sum(len(item.block.text) for item in unit.items),
                chapter_chars=sum(len(block.text) for block in textual_blocks(section)),
                per_chapter=chapter_note_limit(section, self._language_notes_per_chapter),
            )
        if analysis.content_plan is not None and self._language_notes_per_chapter == 0:
            budget = 0
        target_blocks = [item.block for item in unit.items]
        for neighbour_group in neighbours:
            target_blocks.extend(neighbour_group.blocks)
        target_text = " ".join(block.text for block in target_blocks)
        word_stems = _extract_word_stems(target_text)
        normalized_target_text = glossary_key(target_text)

        filtered_mandatory = tuple(
            entry for entry in glossary.mandatory_entries
            if _matches_chapter_text(
                entry.source_text,
                target_text,
                word_stems,
                normalized_blocks_text=normalized_target_text,
                aliases=entry.aliases,
            )
        )
        filtered_suggested = self._suggested_entries(
            glossary,
            blocks_text=target_text,
            word_stems=word_stems,
            normalized_blocks_text=normalized_target_text,
        )

        notes_budget_line = (
            ""
            if self._english_help
            else (
                f"Ориентир количества языковых заметок: {budget}. "
                "Для необходимого объяснения можно превысить этот ориентир, в том числе дать три заметки одному фрагменту. "
                "Не теряй обязательную помощь из учебного плана ради количества. "
                "Каждая заметка должна быть привязана к исходнику; не повторяй уже объяснённое."
                if recovery_child and not analysis.scenes
                else f"В этом запросе — не больше {budget} языковых заметок."
            )
        )
        matched_prior_lemmas = _matched_previously_glossed_lemmas(
            previously_glossed_lemmas, unit
        )
        prior_lemmas_line = (
            "Лексика, уже объяснённая в прошлых главах (встречается в этом фрагменте; "
            "не дублируй в glossary_hints/language_notes без нового значения, "
            "кроме обязательной подсказки в GLOSSARY_ONLY): "
            + ", ".join(matched_prior_lemmas)
            if matched_prior_lemmas
            else ""
        )
        matched_false_friends = _matched_book_false_friends(
            book_false_friends, unit
        )
        false_friends_block = (
            "Ложные друзья переводчика по этой книге (соблюдай указанное значение во всех "
            "блоках этого фрагмента, включая перевод и glossary_hints в GLOSSARY_ONLY):\n"
            + "\n".join(
                f"- {lemma}: {description}"
                for lemma, description in matched_false_friends
            )
            if matched_false_friends
            else ""
        )
        cleaned_speech_markers = _clean_prior_speech_markers(prior_speech_markers)
        prior_speech_line = (
            "Особенности разговорной речи, уже объяснённые в прошлых главах "
            "(не объясняй эти маркеры повторно в language_notes без нового языкового аспекта): "
            + ", ".join(cleaned_speech_markers)
            if cleaned_speech_markers
            else ""
        )
        parts = [
            _chapter_header(document=document, section=section),
            _chapter_digest(
                analysis,
                glossary,
                candidates,
                prior_address_rules=prior_address_rules,
                prior_lexical_rules=prior_lexical_rules,
            ),
            _scene_context(analysis, section, unit),
            _explained_expressions(analysis, section) if explained_block is None else explained_block,
            notes_budget_line,
            _mandatory_decisions(
                _with_agreed_notes(filtered_mandatory, glossary, candidates),
                target_language=document.target_language,
            ),
            _glossary_suggestions(
                _with_agreed_notes(
                    filtered_suggested, glossary, candidates
                ),
                target_language=document.target_language,
            ),
            prior_lemmas_line,
            false_friends_block,
            prior_speech_line,
            _neighbour_context(neighbours),
            (
                f"Требования к форме блоков этого запроса:\n{shape_instructions}"
                if shape_instructions
                else ""
            ),
            _unit_blocks(
                unit,
                pure_read_as_is_aliases=pure_read_as_is_aliases,
                pronunciation_version=pronunciation_version,
                segment_lines=segment_lines,
                allow_italics=not self._english_help,
            ),
            _owned_content_plan(
                analysis,
                unit,
                decisions=glossary.mandatory_entries,
                chapter_candidates=candidates,
            ),
        ]
        return "\n\n".join(part for part in parts if part)

    def _neighbours(
        self, section: DocumentSection, unit: TranslationUnit,
        *, policy_version: str = LEGACY_TRANSLATION_POLICY,
        document: CanonicalDocument | None = None,
    ) -> tuple[_NeighbourBlocks, ...]:
        """Neighbouring source text around block: several paragraphs before and after (PRD § 13).

        Only textual blocks of the same chapter qualify as neighbours: neighbouring chapters
        represent different scenes, while preserved opaque elements and illustrations are not passed.
        """
        policy = require_policy(policy_version)
        limit = (
            self._regeneration_context_blocks if policy.version == LEGACY_TRANSLATION_POLICY
            else policy.neighbours_per_side
        )
        if limit == 0:
            return ()
        blocks = textual_blocks(section)
        requested = set(unit.block_ids)
        positions = [
            index for index, block in enumerate(blocks) if block.id in requested
        ]
        if not positions:
            return ()
        before = list(blocks[max(positions[0] - limit, 0) : positions[0]])
        if positions[0] < limit and document is not None:
            needed = limit - positions[0]
            ordered = document.ordered_sections
            current_idx = next((i for i, s in enumerate(ordered) if s.id == section.id), None)
            if current_idx is not None and current_idx > 0:
                for prev_sec in reversed(ordered[:current_idx]):
                    if not prev_sec.is_notes_only and not getattr(
                        document,
                        "is_non_story_section",
                        getattr(document, "is_front_matter", lambda _s: False),
                    )(prev_sec):
                        prev_blocks = textual_blocks(prev_sec)
                        if prev_blocks:
                            extra = list(prev_blocks[-needed:])
                            before = extra + before
                        break
        after = list(blocks[positions[-1] + 1 : positions[-1] + 1 + limit])
        if policy.max_neighbour_chars is not None:
            chars = sum(len(block.text) for block in (*before, *after))
            while chars > policy.max_neighbour_chars:
                # Remove the farthest whole block; the following side loses a tie.
                if len(after) >= len(before):
                    chars -= len(after[-1].text)
                    after = after[:-1]
                else:
                    chars -= len(before[0].text)
                    before = before[1:]
        return tuple(
            _NeighbourBlocks(title=title, blocks=tuple(found))
            for title, found in (("До блока:", before), ("После блока:", after))
            if found
        )

    def _suggested_entries(
        self,
        glossary: GlossarySnapshot,
        *,
        blocks_text: str | None = None,
        word_stems: set[str] | None = None,
        normalized_blocks_text: str | None = None,
    ) -> tuple[GlossarySnapshotEntry, ...]:
        """Optional glossary snapshot suggestions within context constraints.

        Mandatory decisions are not subject to this limit: they represent user decisions
        which the application has no right to truncate (PRD § 11).
        """
        mandatory = set(glossary.mandatory_entries)
        suggested = tuple(
            entry for entry in glossary.entries if entry not in mandatory
        )
        if blocks_text is not None:
            if word_stems is None:
                word_stems = _extract_word_stems(blocks_text)
            if normalized_blocks_text is None:
                normalized_blocks_text = glossary_key(blocks_text)
            suggested = tuple(
                entry for entry in suggested
                if _matches_chapter_text(
                    entry.source_text,
                    blocks_text,
                    word_stems,
                    normalized_blocks_text=normalized_blocks_text,
                    aliases=entry.aliases,
                ) or (
                    entry.type is ConceptType.TERM and (short := explicit_short_form(entry.note)) is not None
                    and re.search(rf"(?<!\w){re.escape(short[0])}(?!\w)", blocks_text, re.I)
                )
            )
        return suggested[: self._max_accumulated_candidates]

    def _chapter_context(
        self,
        *,
        document: CanonicalDocument,
        section: DocumentSection,
        blocks: Sequence[DocumentBlock],
        accumulated_candidates: Iterable[GlossaryCandidate | GlossaryCandidateResponse],
        instructions: str,
        user_decisions: Iterable[TermConcept] | None,
        nonbinding_suggestions: Iterable[TermConcept | GlossaryCandidate | GlossaryCandidateResponse] | None,
        fragment_label: str | None,
        findings: FragmentFindings | None = None,
        before_you_read_limit: int = 10,
        language_notes_limit: int | None = None,
        pedagogical: bool = False,
        extra_match_text: str = "",
    ) -> ChapterAnalysisContext:
        """Ready request for chapter blocks along with response parsing metadata."""
        aliases = {_alias(index): block.id for index, block in enumerate(blocks, start=1)}
        visible_texts_by_alias = {
            alias: source_text_for_model(block)
            for alias, block in zip(aliases, blocks, strict=True)
        }
        effective_per_chapter = chapter_note_limit(section, self._language_notes_per_chapter)
        note_limit = effective_per_chapter if language_notes_limit is None else min(language_notes_limit, effective_per_chapter)
        note_groups = self._analysis_note_groups(section, blocks)
        if self._english_help:
            before_you_read_limit = 0
            note_limit = 0
            note_groups = ()
        if section.is_notes_only:
            before_you_read_limit = 0
        limit_lines = ()
        if not self._english_help:
            a2_no_byr = (
                self._reader_level.strip().lower() == "a2"
                and not self._english_help
            )
            note_budget_line = (
                f'Бюджет обязательных заметок (help_kind="explanation") этого анализа: не более {note_limit} '
                '(словарные подсказки help_kind="lexical_hint" в GLOSSARY_ONLY не ограничены этим бюджетом).'
            )
            group_limits_line = "Пределы обязательных заметок по группам обработки: " + json.dumps([dict(blocks=[alias for alias, block_id in aliases.items() if block_id in ids], limit=limit) for ids, limit in note_groups], ensure_ascii=False, separators=(",", ":"))
            limit_lines = (
                (note_budget_line, group_limits_line)
                if a2_no_byr
                else (
                    f"В этом ответе не больше {before_you_read_limit} BYR.",
                    note_budget_line,
                    group_limits_line,
                )
            )
        chapter_chars = sum(len(t.text) for t in textual_blocks(section))
        dynamic_notes: tuple[str, ...] = ()
        if (
            self._reader_level == "a2"
            and self._pronunciation_variant == "uk"
            and document.source_language.strip().lower().split("-")[0] == "en"
        ):
            summary_field = "reader_chapter_summary" if pedagogical else "chapter_summary"
            dynamic_notes = (
                f"Стандарт {summary_field} — британский английский (en-GB): используй британские "
                "формы прошедшего времени (learnt, dreamt, burnt, spelt вместо "
                "learned/dreamed/burned/spelled) и однозначные A2-глаголы "
                "(например, «mentioned» вместо двусмысленного «named» в значении «упомянул»).",
            )
        return ChapterAnalysisContext(
            before_you_read_limit=before_you_read_limit,
            note_group_limits=note_groups,
            language_notes_per_chapter=note_limit,
            note_limits_by_block={b.id: 0 if self._english_help else (min(2, notes_budget(unit_chars=len(b.text), chapter_chars=chapter_chars, per_chapter=effective_per_chapter)) if effective_per_chapter else 0) for b in blocks},
            section_id=section.id,
            request=LLMRequest.for_chapter_analysis(
                contract_version=self._analysis_contract_version,
                name_translation_policy_version=self._name_translation_policy.version if self._name_translation_policy else None,
                instructions=instructions,
                input_text=self._chapter_input(
                    document=document,
                    section=section,
                    blocks=blocks,
                    accumulated_candidates=accumulated_candidates,
                    user_decisions=user_decisions,
                    nonbinding_suggestions=nonbinding_suggestions,
                    fragment_label=fragment_label,
                    findings=findings,
                    visible_texts_by_alias=visible_texts_by_alias,
                    limit_lines=limit_lines,
                    extra_match_text=extra_match_text,
                    label_segments=pedagogical,
                    pedagogical=pedagogical,
                    dynamic_notes=dynamic_notes,
                ),
            ),
            block_ids_by_alias=aliases,
            visible_texts_by_alias=visible_texts_by_alias,
            expectation=ResultExpectation(
                target_language=document.target_language,
                blocks=tuple(ExpectedBlock(block_id=alias) for alias in aliases),
            ),
        )

    def _analysis_note_groups(
        self, section: DocumentSection, blocks: Sequence[DocumentBlock],
    ) -> tuple[tuple[tuple[str, ...], int], ...]:
        # Grouping depends on source blocks rather than textual treatment mode.
        from linguary.application.translation_units import plan_translation_units
        from linguary.domain import BlockTreatment

        chapter = textual_blocks(section)
        plan = TreatmentPlan.of_treatments(
            section.id, ((b.id, BlockTreatment.READ_AS_IS) for b in chapter),
        )
        units = plan_translation_units(
            chapter, plan, id_factory=lambda: "budget",
            max_source_chars=self._max_unit_source_chars,
            max_blocks=self._max_unit_blocks,
        )
        visible = {b.id for b in blocks}
        chapter_chars = sum(len(b.text) for b in chapter)
        effective_per_chapter = chapter_note_limit(section, self._language_notes_per_chapter)
        result = []
        for unit in units:
            size = sum(len(item.block.text) for item in unit.items)
            capacity = notes_budget(unit_chars=size, chapter_chars=chapter_chars,
                                    per_chapter=effective_per_chapter)
            if effective_per_chapter == 0:
                capacity = 0
            cursor = 0
            share = 0
            owners = []
            for item in unit.items:
                end = cursor + len(item.block.text)
                if item.block.id in visible:
                    owners.append(item.block.id)
                    share += capacity * end // size - capacity * cursor // size
                cursor = end
            if owners:
                result.append((tuple(owners), share))
        return tuple(result)

    def _chapter_input(
        self,
        *,
        document: CanonicalDocument,
        section: DocumentSection,
        blocks: Sequence[DocumentBlock],
        accumulated_candidates: Iterable[GlossaryCandidate | GlossaryCandidateResponse],
        user_decisions: Iterable[TermConcept] | None,
        nonbinding_suggestions: Iterable[TermConcept | GlossaryCandidate | GlossaryCandidateResponse] | None,
        fragment_label: str | None,
        findings: FragmentFindings | None = None,
        visible_texts_by_alias: Mapping[str, str] | None = None,
        limit_lines: Sequence[str] = (),
        extra_match_text: str = "",
        label_segments: bool = False,
        pedagogical: bool = False,
        dynamic_notes: Sequence[str] = (),
    ) -> str:
        """Prompt text: chapter header, accepted book decisions, and aliased blocks."""
        blocks_text = " ".join(block.text for block in blocks)
        if extra_match_text:
            blocks_text = f"{blocks_text} {extra_match_text}".strip()
        word_stems = _extract_word_stems(blocks_text)
        normalized_blocks_text = glossary_key(blocks_text)

        parts = [_chapter_header(document=document, section=section, fragment_label=fragment_label)]
        if dynamic_notes:
            parts.append(
                "Особенности этого раздела/фрагмента:\n" + "\n".join(dynamic_notes)
            )
        decision_parts, already_shown_keys = self._chapter_decisions_section(
            document=document,
            section=section,
            blocks=blocks,
            blocks_text=blocks_text,
            word_stems=word_stems,
            normalized_blocks_text=normalized_blocks_text,
            accumulated_candidates=accumulated_candidates,
            user_decisions=user_decisions,
            nonbinding_suggestions=nonbinding_suggestions,
            pedagogical=pedagogical,
        )
        parts.extend(decision_parts)
        if findings is not None:
            parts.append(
                "Уже найдено в предыдущих частях главы:\n"
                f"Сводка: {findings.summary}\n"
                f"Указания: {findings.instructions}\n"
                f"Выражения: {', '.join(findings.expressions)}"
            )
            if findings.candidates:
                rendered_findings = _fragment_findings_candidates(
                    findings.candidates,
                    already_shown_keys=already_shown_keys,
                )
                if rendered_findings:
                    parts.append(rendered_findings)
        parts.append(_chapter_blocks(
            blocks, visible_texts_by_alias, label_segments=label_segments,
        ))
        if limit_lines:
            parts.append("\n".join(limit_lines))
        return "\n\n".join(parts)

    def _chapter_decisions_section(
        self,
        *,
        document: CanonicalDocument,
        section: DocumentSection,
        blocks: Sequence[DocumentBlock],
        blocks_text: str,
        word_stems: set[str],
        normalized_blocks_text: str,
        accumulated_candidates: Iterable[GlossaryCandidate | GlossaryCandidateResponse],
        user_decisions: Iterable[TermConcept] | None,
        nonbinding_suggestions: Iterable[TermConcept | GlossaryCandidate | GlossaryCandidateResponse] | None,
        pedagogical: bool = False,
    ) -> tuple[tuple[str, ...], set[str]]:
        """Renders previous-chapter decisions and suggestions for `_chapter_input`."""
        if self._name_translation_policy is None:
            selected_known = self._selected_candidates(
                accumulated_candidates,
                blocks=blocks,
                blocks_text=blocks_text,
                word_stems=word_stems,
                normalized_blocks_text=normalized_blocks_text,
            )
            already_shown_keys = {glossary_key(c.source_text) for c in selected_known}
            return (
                (
                    _known_decisions(
                        selected_known,
                        target_language=document.target_language,
                    ),
                ),
                already_shown_keys,
            )
        raw_decisions = tuple(self._user_decisions if user_decisions is None else user_decisions)
        raw_suggestions = tuple(self._nonbinding_suggestions if nonbinding_suggestions is None else nonbinding_suggestions)
        raw_accumulated = tuple(accumulated_candidates)

        decisions = tuple(
            d for d in raw_decisions
            if _matches_chapter_text(
                d.canonical_source_text,
                blocks_text,
                word_stems,
                normalized_blocks_text=normalized_blocks_text,
            )
        )
        suggestions = tuple(
            s for s in raw_suggestions
            if _matches_chapter_text(
                s.canonical_source_text if isinstance(s, TermConcept) else s.source_text,
                blocks_text,
                word_stems,
                normalized_blocks_text=normalized_blocks_text,
            )
        )
        matched_candidates = self._selected_candidates(
            raw_accumulated,
            blocks=blocks,
            blocks_text=blocks_text,
            word_stems=word_stems,
            normalized_blocks_text=normalized_blocks_text,
        )
        optional_items: list[TermConcept | GlossaryCandidate | GlossaryCandidateResponse] = [
            *suggestions,
            *matched_candidates,
        ]
        compact_backfill: tuple[TermConcept | GlossaryCandidate | GlossaryCandidateResponse, ...] = ()
        if not pedagogical and self._max_accumulated_candidates > 0:
            enrichment_for_selected, compact_backfill = self._backfilled_prior_candidates(
                raw_accumulated=raw_accumulated,
                raw_suggestions=raw_suggestions,
                raw_decisions=raw_decisions,
                already_selected=optional_items,
                target_language=document.target_language,
            )
            optional_items.extend(enrichment_for_selected)
        already_shown_keys = {
            glossary_key(concept.canonical_source_text)
            for concept in decisions
            if concept.status.is_user_decision
            and (variant := concept.variant_for(document.target_language)) is not None
            and variant.status.is_user_decision
        }
        already_shown_keys.update(
            key
            for item in optional_items
            if (key := _optional_item_key(item, document.target_language))
        )
        return (
            _name_context(
                decisions,
                optional_items,
                document.target_language,
                compact_backfill=compact_backfill,
            ),
            already_shown_keys,
        )

    def _selected_candidates[CandidateT: GlossaryCandidate | GlossaryCandidateResponse](
        self,
        candidates: Iterable[CandidateT],
        *,
        blocks: Sequence[DocumentBlock] | None = None,
        blocks_text: str | None = None,
        word_stems: set[str] | None = None,
        normalized_blocks_text: str | None = None,
    ) -> tuple[CandidateT, ...]:
        """Decisions from previous chapters that enter context.

        Duplicates of the same source text are collapsed, including obvious spelling
        variants (`glossary_key`): context needs the term itself, not how many chapters
        it appeared in. When overflowing, earlier chapter decisions are retained: key characters
        and places appear early and recur, while a one-off term from the latest chapter adds little.
        """
        filtered_candidates: Iterable[CandidateT] = candidates
        if blocks is not None or blocks_text is not None:
            if blocks_text is None:
                blocks_text = " ".join(block.text for block in (blocks or ()))
            if word_stems is None:
                word_stems = _extract_word_stems(blocks_text)
            if normalized_blocks_text is None:
                normalized_blocks_text = glossary_key(blocks_text)
            filtered_candidates = [
                c for c in candidates
                if _matches_chapter_text(
                    c.source_text,
                    blocks_text,
                    word_stems,
                    normalized_blocks_text=normalized_blocks_text,
                )
            ]

        selected: dict[str, CandidateT] = {}
        for candidate in filtered_candidates:
            if len(selected) >= self._max_accumulated_candidates:
                break
            selected.setdefault(glossary_key(candidate.source_text), candidate)
        return tuple(selected.values())

    def _backfilled_prior_candidates(
        self,
        *,
        raw_accumulated: Sequence[GlossaryCandidate | GlossaryCandidateResponse],
        raw_suggestions: Sequence[TermConcept | GlossaryCandidate | GlossaryCandidateResponse],
        raw_decisions: Sequence[TermConcept],
        already_selected: Sequence[TermConcept | GlossaryCandidate | GlossaryCandidateResponse],
        target_language: str,
    ) -> tuple[
        tuple[TermConcept | GlossaryCandidate | GlossaryCandidateResponse, ...],
        tuple[TermConcept | GlossaryCandidate | GlossaryCandidateResponse, ...],
    ]:
        """Split prior-chapter items into matched enrichment and unmatched compact backfill."""
        accepted_keys = {
            glossary_key(concept.canonical_source_text)
            for concept in raw_decisions
            if concept.status.is_user_decision
            and (variant := concept.variant_for(target_language)) is not None
            and variant.status.is_user_decision
        }
        enriched_keys: set[str] = set()
        for item in already_selected:
            key = _optional_item_key(item, target_language)
            if key and key not in accepted_keys:
                enriched_keys.add(key)

        backfilled_keys: set[str] = set()
        enrichment_for_selected: list[TermConcept | GlossaryCandidate | GlossaryCandidateResponse] = []
        compact_backfill: list[TermConcept | GlossaryCandidate | GlossaryCandidateResponse] = []
        for item in raw_suggestions:
            key = _optional_item_key(item, target_language)
            if not key or key in accepted_keys or key in enriched_keys or key in backfilled_keys:
                continue
            if len(enriched_keys) + len(backfilled_keys) >= self._max_accumulated_candidates:
                continue
            if _is_backfill_eligible(item, target_language):
                backfilled_keys.add(key)
                compact_backfill.append(item)
        for item in raw_accumulated:
            key = _optional_item_key(item, target_language)
            if not key or key in accepted_keys:
                continue
            if key in enriched_keys:
                # Enrich selected / SUGGESTED TermConcept entries with candidate metadata.
                enrichment_for_selected.append(item)
                continue
            if key in backfilled_keys:
                # Preserve opaque_name=false from later candidates for the same backfilled key.
                compact_backfill.append(item)
                continue
            if len(enriched_keys) + len(backfilled_keys) >= self._max_accumulated_candidates:
                continue
            if _is_backfill_eligible(item, target_language):
                backfilled_keys.add(key)
                compact_backfill.append(item)
        return tuple(enrichment_for_selected), tuple(compact_backfill)


def chapter_analysis_instructions(
    *, source_language: str, target_language: str, reader_level: str = "b2",
    english_help: bool = False, validators_version: int = 1,
) -> str:
    """Chapter analysis instructions (v9)."""
    del validators_version
    return monolithic_v5_prompt(
        source_language,
        target_language,
        reader_level,
        scope="chapter",
        english_help=english_help,
    )


def chapter_fragment_instructions(
    *, source_language: str, target_language: str, reader_level: str = "b2",
    english_help: bool = False, validators_version: int = 1,
) -> str:
    """Instructions for analyzing a fragment of a long chapter (v9)."""
    del validators_version
    return monolithic_v5_prompt(
        source_language,
        target_language,
        reader_level,
        scope="fragment",
        english_help=english_help,
    )


def translation_unit_instructions(
    *, source_language: str, target_language: str, reader_level: str = "b2"
) -> str:
    """Instructions for processing a block group (v9)."""
    return translation_prompt(
        source_language,
        target_language,
        reader_level,
        scope="unit",
    )


def block_regeneration_instructions(
    *, source_language: str, target_language: str, reader_level: str = "b2"
) -> str:
    """Instructions for regenerating a single block (v9)."""
    return translation_prompt(
        source_language,
        target_language,
        reader_level,
        scope="regeneration",
    )


def _difficulty_segment_treatments(
    difficulty: Difficulty,
    plan_items: Mapping[str, TreatmentPlanItem],
    blocks_by_id: Mapping[str, DocumentBlock],
) -> frozenset[BlockTreatment]:
    item = plan_items.get(difficulty.owner_block_id)
    if item is None:
        return frozenset()
    if not item.segment_treatments:
        return frozenset((item.treatment,))
    block = blocks_by_id.get(difficulty.owner_block_id)
    if block is None or len(block.segment_spans) != len(item.segment_treatments):
        return frozenset((item.treatment,))
    overlapping = {
        mode
        for anchor in difficulty.anchors
        if anchor.block_id == difficulty.owner_block_id
        for span, mode in zip(block.segment_spans, item.segment_treatments, strict=True)
        if anchor.start < span.end and span.start < anchor.end
    }
    return frozenset(overlapping) if overlapping else frozenset((item.treatment,))


def _scene_notes_budget(
    analysis: ChapterAnalysis, section: DocumentSection, unit: TranslationUnit, *, per_chapter: int,
) -> int:
    """Additive block allowances preserve mandatory help across scene/recovery boundaries.

    Reserve one note per uncovered READ_AS_IS explanation owner, then reserve one note
    for uncovered explanation owners on other treatments up to the chapter limit, and
    apportion the remainder by source length. Disjoint groups cannot receive more than
    the chapter allowance, even after atomic merges or recovery splits.
    """
    blocks = textual_blocks(section)
    blocks_by_id = {block.id: block for block in blocks}
    plan_items = {item.block_id: item for item in analysis.treatment_plan.items}
    uncovered = _uncovered_difficulties(analysis)
    modes_by_difficulty = {
        difficulty.id: (
            _difficulty_segment_treatments(difficulty, plan_items, blocks_by_id)
            if difficulty.owner_block_id in plan_items
            else frozenset((analysis.treatment_plan.treatment_for(difficulty.owner_block_id),))
        )
        for difficulty in uncovered
    }
    owners = {
        difficulty.owner_block_id for difficulty in uncovered
        if difficulty.help_kind == "explanation"
        and BlockTreatment.READ_AS_IS in modes_by_difficulty[difficulty.id]
    }
    chapter_limit = chapter_note_limit(section, per_chapter)
    if len(owners) > max(per_chapter, chapter_limit):
        raise ContextBuildError("обязательные объяснения превышают бюджет заметок главы")
    effective_per_chapter = max(len(owners), chapter_limit)
    if len(owners) < effective_per_chapter:
        extra_owners = {
            difficulty.owner_block_id for difficulty in uncovered
            if difficulty.owner_block_id not in owners
            and (
                difficulty.help_kind == "explanation"
                or (
                    difficulty.kind == "grammar"
                    and BlockTreatment.GLOSSARY_ONLY in modes_by_difficulty[difficulty.id]
                )
            )
        }
        for block in blocks:
            if len(owners) >= effective_per_chapter:
                break
            if block.id in extra_owners:
                owners.add(block.id)
    chapter_chars = sum(len(block.text) for block in blocks)
    remaining = max(0, effective_per_chapter - len(owners))
    targets = set(unit.block_ids)
    budget = 0
    cursor = 0
    for block in blocks:
        end = cursor + len(block.text)
        if block.id in targets:
            budget += int(block.id in owners)
            if chapter_chars:
                budget += remaining * end // chapter_chars - remaining * cursor // chapter_chars
        cursor = end
    return budget


def _format_alias_ranges(indices: Sequence[int]) -> str:
    """Format sorted 1-based block indices as compact alias spans (e.g. `b1..b4, b7`)."""
    spans: list[str] = []
    run_start = run_end = indices[0]
    for index in indices[1:]:
        if index == run_end + 1:
            run_end = index
        else:
            spans.append(
                _alias(run_start)
                if run_start == run_end
                else f"{_alias(run_start)}..{_alias(run_end)}"
            )
            run_start = run_end = index
    spans.append(
        _alias(run_start)
        if run_start == run_end
        else f"{_alias(run_start)}..{_alias(run_end)}"
    )
    return ", ".join(spans)


def _scene_context(
    analysis: ChapterAnalysis, section: DocumentSection, unit: TranslationUnit,
) -> str:
    """Scenes overlapping target blocks, using the whole chapter's source order."""
    if not analysis.scenes:
        return ""
    positions = {block.id: index for index, block in enumerate(section.ordered_blocks)}
    unit_positions = [
        (alias_index, positions[block_id])
        for alias_index, block_id in enumerate(unit.block_ids, start=1)
        if block_id in positions
    ]
    overlapping: list[tuple[Scene, list[int]]] = []
    for scene in sorted(analysis.scenes, key=lambda scene: positions[scene.start_block_id]):
        start, end = positions[scene.start_block_id], positions[scene.end_block_id]
        matched = [
            alias_index
            for alias_index, position in unit_positions
            if start <= position <= end
        ]
        if not matched:
            continue
        overlapping.append((scene, matched))
    include_ranges = len(overlapping) >= 2
    descriptions = []
    for scene, matched in overlapping:
        lines = ["Текущая сцена главы:"]
        if include_ranges:
            label = "Блок сцены" if len(matched) == 1 else "Блоки сцены"
            lines.append(f"{label}: {_format_alias_ranges(matched)}")
        if scene.location:
            lines.append(f"Место: {scene.location}")
        if scene.participants:
            lines.append(f"Участники: {', '.join(scene.participants)}")
        lines.append(scene.summary)
        descriptions.append("\n".join(lines))
    return "\n\n".join(descriptions)


def _ordered_prior_analyses(
    document: CanonicalDocument,
    section: DocumentSection,
    prior_analyses: Sequence[ChapterAnalysis],
) -> tuple[ChapterAnalysis, ...]:
    if not prior_analyses:
        return ()
    ordered_ids = {s.id for s in getattr(document, "ordered_sections", document.sections)}
    if any(ch.section_id in ordered_ids for ch in prior_analyses):
        known = prior_story_analyses(document, section, prior_analyses)
        unknown = tuple(ch for ch in prior_analyses if ch.section_id not in ordered_ids)
        return (*known, *unknown)
    return tuple(ch for ch in prior_analyses if ch.section_id != section.id)


def _chapter_digest(
    analysis: ChapterAnalysis,
    glossary: GlossarySnapshot,
    candidates: Sequence[GlossaryCandidate],
    *,
    prior_address_rules: Sequence[str] = (),
    prior_lexical_rules: Sequence[str] = (),
) -> str:
    """Chapter analysis digest: summary and translation instructions (PRD § 13).

    Glossary candidates are omitted here: approved book decisions arrive via the run snapshot,
    and unapproved candidates no longer exist after processing begins. Instructions were written
    prior to glossary review, so items contradicting user decisions are pruned to prevent stale
    model variants from overriding corrections (PRD § 11). Rejected variants are gathered from
    the whole book's candidates: a chapter analysis does not return candidates already decided
    in earlier chapters.
    """
    lines: list[str] = []
    if summary := analysis.chapter_summary.strip():
        lines.append(f"О чём эта глава:\n{summary}")
    if prior_address_rules:
        rules_text = "\n".join(f"- {rule}" for rule in prior_address_rules)
        lines.append(
            "Установленные в предыдущих главах обращения «ты/вы» "
            "(приоритет выше локальных указаний главы; соблюдай без переключений):\n"
            f"{rules_text}"
        )
    if prior_lexical_rules:
        lines.append("Установленные в предыдущих главах переводы терминов:\n" + "\n".join(prior_lexical_rules))
    instructions = instructions_respecting_glossary(
        analysis.translation_instructions,
        decisions=glossary.mandatory_entries,
        suggested_terms=tuple(e for e in glossary.entries if e not in glossary.mandatory_entries),
        chapter_candidates=candidates,
        prior_address_rules=prior_address_rules,
        prior_lexical_rules=prior_lexical_rules,
    )
    if instructions:
        lines.append(
            "Указания переводчику этой главы:\n"
            "Особенности речи передавай живо, сохраняя разговорный и просторечный регистр "
            "без сглаживания и без лубка; сохранённые указания главы подчинены этому принципу. "
            "Применяй их только к персонажам и местам, где особенность видна в оригинале.\n"
            f"{without_block_labels(instructions)}"
        )
    return "\n\n".join(lines)


def _with_agreed_notes(
    entries: Sequence[GlossarySnapshotEntry],
    glossary: GlossarySnapshot,
    candidates: Sequence[GlossaryCandidate],
) -> tuple[GlossarySnapshotEntry, ...]:
    """Snapshot entries with notes reconciled against decisions for other concepts (PRD § 11).

    The note of an unedited approved entry was generated by the model during analysis and may
    mention variants of other concepts that the user rejected. Rejected variants are known
    from candidates across all book chapter analyses.
    """
    return tuple(
        replace(
            entry,
            note=note_respecting_glossary(
                entry,
                decisions=glossary.mandatory_entries,
                chapter_candidates=candidates,
            ),
        )
        for entry in entries
    )


def _explained_expressions(analysis: ChapterAnalysis, section: DocumentSection) -> str:
    """Chapter `Before You Read` expressions and explanations (PRD § 19.1, § 19.3).

    Advance organizer material was compiled during chapter analysis, whereas hints and notes
    are generated later. Without this list, a phrase might be explained to the reader three times —
    in `Before You Read`, in a block glossary hint, and in a language note — and § 19.3 explicitly
    forbids notes from repeating hints.
    """
    entries = _before_you_read_entries(analysis, section)
    if not entries:
        return ""
    lines = [
        "Эти выражения главы читателю уже объяснены до начала чтения. Не объясняй их "
        "заново ни словарной подсказкой, ни языковой заметкой. Сравни содержание "
        "заметки с полным объяснением; самостоятельный новый факт допустим:"
    ]
    lines.extend(f"- {expression}: {explanation}" for expression, explanation in entries)
    return "\n".join(lines)


def _before_you_read_entries(
    analysis: ChapterAnalysis, section: DocumentSection
) -> tuple[tuple[str, str], ...]:
    """Full advance reading explanations accessible to the model and note filtering."""
    if section.is_notes_only:
        return ()
    return tuple(
        (entry.expression.strip(), entry.explanation.strip())
        for entry in analysis.before_you_read
        if entry.expression.strip()
    )


def _before_you_read_expressions(
    analysis: ChapterAnalysis, section: DocumentSection
) -> tuple[str, ...]:
    """Non-empty `Before You Read` expressions for the chapter in analysis order.

    A footnotes section does not receive `Before You Read`, so there are no expressions to repeat.
    """
    if section.is_notes_only:
        return ()
    return tuple(
        entry.expression.strip()
        for entry in analysis.before_you_read
        if entry.expression.strip()
    )


def _mandatory_decisions(
    entries: Sequence[GlossarySnapshotEntry], *, target_language: str
) -> str:
    """Mandatory translation guidance for the book: user decisions (PRD § 11-12)."""
    if not entries:
        return "Обязательных переводческих указаний по этой книге нет."
    lines = [
        f"Обязательные переводческие решения книги ({target_language}). Их принял "
        f"пользователь, и они сильнее указаний переводчику главы: если указание называет "
        f"другой вариант перевода или другой род, следуй решению. Соблюдай их дословно, "
        f"меняя только грамматическую форму:"
    ]
    lines.extend(_glossary_line(entry) for entry in entries)
    lines.append(_notes_legend(entries))
    return "\n".join(line for line in lines if line)


def _glossary_suggestions(
    entries: Sequence[GlossarySnapshotEntry], *, target_language: str
) -> str:
    """Optional glossary suggestions for the book (PRD § 11-12)."""
    if not entries:
        return ""
    lines = [
        f"Необязательные подсказки глоссария ({target_language}). При прочих равных "
        f"держись их, но точность важнее:"
    ]
    lines.extend(_glossary_line(entry) for entry in entries)
    lines.append(_notes_legend(entries))
    return "\n".join(line for line in lines if line)


def _notes_legend(entries: Sequence[GlossarySnapshotEntry]) -> str:
    """Legend for list brackets if at least one decision contains guidance.

    Guidance is a book-wide decision, not a single-request hint: character gender,
    once assigned, must hold across all chapters (PRD § 11).
    """
    if not any(entry.note.strip() for entry in entries):
        return ""
    return (
        "В скобках — переводческое указание по решению. Оно принято для всей книги: "
        "соблюдай его в каждом предложении, где оно применимо."
    )


def _glossary_line(entry: GlossarySnapshotEntry) -> str:
    """Glossary snapshot entry line with its translation guidance."""
    line = f"- {entry.source_text} [{entry.type}] -> {entry.translation}"
    return f"{line} ({entry.note.strip()})" if entry.note.strip() else line


def _neighbour_context(neighbours: Sequence[_NeighbourBlocks]) -> str:
    """Neighbouring source text: scene context that is not processed (PRD § 13)."""
    if not neighbours:
        return ""
    lines = [
        "Соседние абзацы главы — только для понимания сцены. Их не переводи, "
        "словарных подсказок к ним не давай и в ответ не включай:"
    ]
    for side in neighbours:
        lines.append(side.title)
        lines.extend(source_text_for_model(block) for block in side.blocks)
    return "\n\n".join(lines)


_ITALIC_ANNOTATION_TYPES = frozenset({
    InlineAnnotationType.ITALIC,
    InlineAnnotationType.EMPHASIS,
})


def _italic_spans(
    block: DocumentBlock,
    *,
    start: int = 0,
    end: int | None = None,
) -> tuple[tuple[int, int], ...]:
    """Merged non-empty single-line ITALIC/EMPHASIS offset intervals clamped to `[start, end)`."""
    text = block.text
    limit = len(text) if end is None else min(len(text), end)
    if start >= limit:
        return ()
    raw: list[tuple[int, int]] = []
    for annotation in block.inline_annotations:
        if annotation.type not in _ITALIC_ANNOTATION_TYPES:
            continue
        span_start = max(start, annotation.start)
        span_end = min(limit, annotation.end)
        if span_start < span_end:
            raw.append((span_start, span_end))
    if not raw:
        return ()
    raw.sort()
    merged: list[tuple[int, int]] = []
    cur_s, cur_e = raw[0]
    for s, e in raw[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    # Split on newlines and discard whitespace-only sub-spans.
    result: list[tuple[int, int]] = []
    for s, e in merged:
        pos = s
        while pos < e:
            nl = text.find("\n", pos, e)
            sub_end = e if nl == -1 else nl
            if text[pos:sub_end].strip():
                result.append((pos, sub_end))
            if nl == -1:
                break
            pos = nl + 1
    return tuple(result)


def _offset_in_spans(offset: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(s <= offset < e for s, e in spans)


def _wrap_italic_pieces(
    pieces: Sequence[tuple[str, tuple[int, ...]]],
    spans: Sequence[tuple[int, int]],
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Wrap contiguous single-line italic runs in balanced `<i>…</i>` tags preserving origins."""
    if not spans or not pieces:
        return tuple(pieces)
    chars: list[str] = []
    origins: list[int] = []
    for text_part, orig_part in pieces:
        chars.extend(text_part)
        origins.extend(orig_part)
    if not chars:
        return tuple(pieces)
    wrapped: list[tuple[str, tuple[int, ...]]] = []
    n = len(chars)
    idx = 0
    while idx < n:
        is_italic = chars[idx] != "\n" and _offset_in_spans(origins[idx], spans)
        end_idx = idx + 1
        while end_idx < n:
            next_italic = chars[end_idx] != "\n" and _offset_in_spans(origins[end_idx], spans)
            if next_italic != is_italic:
                break
            end_idx += 1
        chunk = "".join(chars[idx:end_idx])
        chunk_origins = tuple(origins[idx:end_idx])
        if not is_italic or not chunk.strip():
            wrapped.append((chunk, chunk_origins))
        else:
            lead = len(chunk) - len(chunk.lstrip())
            trail = len(chunk) - len(chunk.rstrip())
            core_end = len(chunk) - trail
            if lead > 0:
                wrapped.append((chunk[:lead], chunk_origins[:lead]))
            core = chunk[lead:core_end]
            core_origins = chunk_origins[lead:core_end]
            wrapped.append(("<i>", (core_origins[0],) * 3))
            wrapped.append((core, core_origins))
            wrapped.append(("</i>", (core_origins[-1],) * 4))
            if trail > 0:
                wrapped.append((chunk[core_end:], chunk_origins[core_end:]))
        idx = end_idx
    return tuple(wrapped)


def _wrap_visible_italics(
    visible: str,
    origins: tuple[int, ...],
    spans: Sequence[tuple[int, int]],
) -> str:
    """Wrap visible text with known source offsets in balanced single-line `<i>…</i>`."""
    if not spans or not visible:
        return visible
    pieces = _wrap_italic_pieces(((visible, origins),), spans)
    return "".join(part for part, _ in pieces)


def _model_text_pieces(
    block: DocumentBlock, *, footnote_markers: bool, include_italics: bool = False,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Text shown to the model, with the original offset of every kept character.

    Footnote calls are omitted in analysis. A translation marker keeps the offset of
    its call, so the segment that contains the call also contains `[^N]`. The caller
    strips the joined text the same way as before.
    """
    text = block.text
    end = _back_link_start(block) if block.type is BlockType.FOOTNOTE else len(text)
    pieces: list[tuple[str, tuple[int, ...]]] = []
    position = 0
    for ordinal, reference in enumerate(footnote_references(block), start=1):
        if reference.start < position or reference.end > end:
            continue
        before_end = reference.start
        if not footnote_markers and before_end > position and text[before_end - 1] == " " and (
            reference.end == end or text[reference.end] == " "
        ):
            before_end -= 1
        if before_end > position:
            pieces.append((text[position:before_end], tuple(range(position, before_end))))
        if footnote_markers:
            # Маркер стоит на месте вызова: сегмент с этим смещением сохраняет [^N].
            marker = footnote_marker(ordinal)
            pieces.append((marker, (reference.start,) * len(marker)))
        position = reference.end
    if end > position:
        pieces.append((text[position:end], tuple(range(position, end))))
    if include_italics:
        spans = _italic_spans(block, start=0, end=end)
        if spans:
            return _wrap_italic_pieces(pieces, spans)
    return tuple(pieces)


def source_text_for_model(
    block: DocumentBlock, *, footnote_markers: bool = False, include_italics: bool = False,
) -> str:
    """Block text as presented to the model.

    Differs from `block.text` in two ways. First, footnote back links — '↩', 'back', and similar
    tails that return readers to caller locations — are stripped. For the book this is navigation
    rather than footnote body text: the exporter recreates it from block markup. The model would see
    the back link as part of the text and transfer it into translation, creating a dead symbol.
    Back links are detected by markup rather than character matching: link at the end of footnote text
    pointing to an anchor within the book.

    Second, footnote call numbers in the middle of paragraphs are not shown as bare numbers to the model;
    otherwise they carry over as raw digits. For blocks being processed by the model, calls are passed
    as `[^N]` markers (`footnote_markers`): the model reproduces them in translation, and the exporter
    inserts original links in their place. In other cases — chapter analysis, neighbouring paragraphs —
    the call reference is simply omitted.
    """
    raw = "".join(
        piece
        for piece, _origins in _model_text_pieces(
            block, footnote_markers=footnote_markers, include_italics=include_italics
        )
    )
    return raw.strip()


def _analysis_visible_origins(block: DocumentBlock) -> tuple[str, tuple[int, ...]]:
    """Visible analysis text and the `block.text` offset of each of its characters."""
    return _visible_text_origins(block, footnote_markers=False)


def _visible_text_origins(
    block: DocumentBlock, *, footnote_markers: bool, include_italics: bool = False,
) -> tuple[str, tuple[int, ...]]:
    """Видимый текст и смещение в `block.text` каждого оставленного символа.

    Разбор тот же, что у анализа: крайние пробелы снимаются со всего блока.
    При `footnote_markers` маркер `[^N]` получает смещение своего вызова.
    """
    chars: list[str] = []
    origins: list[int] = []
    for piece, piece_origins in _model_text_pieces(
        block, footnote_markers=footnote_markers, include_italics=include_italics
    ):
        chars.extend(piece)
        origins.extend(piece_origins)
    raw = "".join(chars)
    visible = raw.strip()
    lead = len(raw) - len(raw.lstrip())
    return visible, tuple(origins[lead:lead + len(visible)])


def _span_chars_and_origins(
    visible: str, origins: tuple[int, ...], start: int, end: int
) -> tuple[str, tuple[int, ...]]:
    kept_chars: list[str] = []
    kept_origins: list[int] = []
    for char, origin in zip(visible, origins, strict=True):
        if start <= origin < end:
            kept_chars.append(char)
            kept_origins.append(origin)
    return "".join(kept_chars), tuple(kept_origins)


def _text_inside_span(visible: str, origins: tuple[int, ...], start: int, end: int) -> str:
    """Часть видимого текста со смещениями в полуинтервале [start, end)."""
    text, _ = _span_chars_and_origins(visible, origins, start, end)
    return text


def _back_link_start(block: DocumentBlock) -> int:
    """Start position of back link at end of footnote, or text length if none."""
    text = block.text
    tail = max(
        (
            annotation.start
            for annotation in block.inline_annotations
            if annotation.type is InlineAnnotationType.LINK
            and annotation.end >= len(text.rstrip())
            and text[: annotation.start].strip()
            and _points_to_book_anchor(annotation.target)
        ),
        default=None,
    )
    return len(text) if tail is None else tail


#: External URI scheme: `http:`, `mailto:`, etc. Importer preserves them as-is,
#: while internal book links are mapped to resource paths with anchors.
_EXTERNAL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _points_to_book_anchor(target: str | None) -> bool:
    """Whether link points to an internal book anchor within the same or another resource.

    Return links from chapter footnotes point to the same file, while returns from dedicated
    footnote pages point to the chapter file where the footnote was referenced. External URIs
    and anchorless file links are never return links: they are footnote content.
    """
    if not target or _EXTERNAL_SCHEME.match(target):
        return False
    _, separator, fragment = target.partition("#")
    return bool(separator and fragment)


# Только для запроса, где хотя бы один блок показан строками сегментов.
_SEGMENT_TRANSLATION_RULE = (
    "Для блока, показанного строками сегментов, включай в segments только сегменты "
    "в режиме TRANSLATE, оставь translated_text null и не переноси смысл между сегментами; "
    "сегменты GLOSSARY_ONLY и READ_AS_IS в segments не включай (или передай для них "
    "translated_text: null). Если среди сегментов блока есть GLOSSARY_ONLY, обязательно "
    "верни в glossary_hints 1–3 трудных слова или выражения именно из этого сегмента. "
    "Если одна непрерывная реплика диалога разбита на несколько "
    "сегментов, ставь тире «— » только в начале первого сегмента реплики, не повторяя "
    "«— » в последующих сегментах того же монолога."
)

# Только для запроса с блоками GLOSSARY_ONLY при segment_lines and not english_help.
_GLOSSARY_ONLY_HINTS_RULE = (
    "Для каждого блока в режиме GLOSSARY_ONLY обязательно верни не менее 1 словарной подсказки в glossary_hints."
)

# Только для запроса с PARAGRAPH-строками стихотворной строфы/двустишия (not english_help).
_VERSE_PARAGRAPH_TRANSLATION_RULE = (
    "Стихотворные строки и строфы (песни, считалки, загадки) в этом фрагменте переводи с приоритетом "
    "живого стихотворного размера и естественных рифм (без искажения смысла и деталей оригинала), "
    "сохраняя точное число строк и единое обращение «ты»/«вы». "
    "Внутри стиха допустимо гибко адаптировать громоздкий термин глоссария ради ритма и рифмы, "
    "не искажая его смысла. Не добавляй лишних многоточий «…» в конце стихотворных строк, если их нет в оригинале."
)

# Только для запроса, в котором есть блок POEM. В тексте модели остаётся `\n\n`.
_POEM_TRANSLATION_RULE = (
    "Стихотворный блок (стих, песню, загадку) переводи с приоритетом живого стихотворного размера "
    "и естественных рифм (без искажения смысла), строго с тем же числом строк, что и в оригинале; "
    "пустые строки строф сохраняй как \\n\\n. "
    "Внутри стиха допустимо гибко адаптировать громоздкий термин глоссария ради ритма и рифмы, "
    "не искажая его смысла. Не добавляй лишних многоточий «…» в конце стихотворных строк, если их нет в оригинале."
)

# Только для запроса, в котором хотя бы один переводимый блок/сегмент содержит исходный курсив.
_ITALIC_TRANSLATION_RULE = (
    "Курсив: фрагменты оригинала в тегах <i>…</i> (логическое ударение, мысли, названия, заклинания, письма) "
    "передавай курсивом <i>…</i> в русском переводе. Используй только парные <i> и </i> без атрибутов, "
    "без вложенности и строго внутри одной строки; другие HTML-теги запрещены."
)


def _unit_has_translatable_italics(
    unit: TranslationUnit, *, segment_lines: bool
) -> bool:
    for item in unit.items:
        modes = _stored_segment_modes(item) if segment_lines else ()
        if not modes:
            if item.treatment is BlockTreatment.TRANSLATE and _italic_spans(item.block):
                return True
        else:
            for segment, mode in zip(item.block.segments, modes, strict=True):
                if mode is BlockTreatment.TRANSLATE and _italic_spans(
                    item.block, start=segment.start, end=segment.end
                ):
                    return True
    return False


def _shape_instructions(
    unit: TranslationUnit,
    *,
    segment_lines: bool,
    english_help: bool = False,
    verse_block_ids: frozenset[str] = frozenset(),
) -> str:
    """Дополнение инструкции: GLOSSARY_ONLY, стихи, сегменты и курсив только когда они есть в запросе.

    Контракт 1 не показывает строки сегментов и не просит поле segments.
    """
    if english_help:
        return ""
    parts: list[str] = []
    if (
        segment_lines
        and not english_help
        and any(item.treatment is BlockTreatment.GLOSSARY_ONLY for item in unit.items)
    ):
        parts.append(_GLOSSARY_ONLY_HINTS_RULE)
    if (
        not english_help
        and verse_block_ids
        and any(
            item.block.type is BlockType.PARAGRAPH and item.block.id in verse_block_ids
            for item in unit.items
        )
    ):
        parts.append(_VERSE_PARAGRAPH_TRANSLATION_RULE)
    if segment_lines and any(len(item.block.segments) >= 2 for item in unit.items):
        parts.append(_SEGMENT_TRANSLATION_RULE)
    if any(item.block.type is BlockType.POEM for item in unit.items):
        parts.append(_POEM_TRANSLATION_RULE)
    if _unit_has_translatable_italics(unit, segment_lines=segment_lines):
        parts.append(_ITALIC_TRANSLATION_RULE)
    return "\n\n".join(parts)


def _stored_segment_modes(item: TranslationUnitItem) -> tuple[BlockTreatment, ...]:
    """Режим каждого сохранённого сегмента. Пустой кортеж — один промежуток.

    Пустые `segment_treatments` означают, что у всех сегментов режим блока.
    Один сохранённый сегмент в блок не записывается, поэтому `[bN.1]` не нужен.
    """
    block = item.block
    if len(block.segments) < 2:
        return ()
    modes = item.segment_treatments or (item.treatment,) * len(block.segments)
    if len(modes) != len(block.segments):
        raise ContextBuildError(
            f"у блока {block.id} {len(modes)} режимов сегментов "
            f"на {len(block.segments)} сегментов"
        )
    return modes


def _format_unit_block(
    index: int,
    item: TranslationUnitItem,
    pure_read_as_is_aliases: frozenset[str],
    *,
    segment_lines: bool,
    allow_italics: bool = True,
) -> str:
    """Строка блока и, для нескольких сегментов, пара строк на каждый сегмент."""
    alias = _alias(index)
    header = f"[{alias}] режим {item.treatment}"
    if alias in pure_read_as_is_aliases:
        header += " (только для контекста, в blocks не возвращать)"
    modes = _stored_segment_modes(item) if segment_lines else ()
    if not modes:
        return (
            f"{header}\n"
            f"{source_text_for_model(item.block, footnote_markers=True, include_italics=(allow_italics and item.treatment is BlockTreatment.TRANSLATE))}"
        )
    visible, origins = _visible_text_origins(item.block, footnote_markers=True)
    parts = [header]
    for number, (segment, mode) in enumerate(
        zip(item.block.segments, modes, strict=True), start=1,
    ):
        seg_text, seg_origins = _span_chars_and_origins(
            visible, origins, segment.start, segment.end
        )
        if allow_italics and mode is BlockTreatment.TRANSLATE:
            seg_spans = _italic_spans(item.block, start=segment.start, end=segment.end)
            seg_text = _wrap_visible_italics(seg_text, seg_origins, seg_spans)
        parts.append(f"[{alias}.{number}] режим {mode}\n{seg_text}")
    return "\n".join(parts)


def _unit_blocks(
    unit: TranslationUnit,
    pure_read_as_is_aliases: frozenset[str] = frozenset(),
    *,
    pronunciation_version: int | None = None,
    segment_lines: bool = True,
    allow_italics: bool = True,
) -> str:
    """Блоки группы с псевдонимами и режимами.

    Многосегментный блок контрактов 2–4 — строка блока и текст каждого сегмента.
    Контракт 1 и блок без сохранённых сегментов остаются двумя строками, без `[bN.1]`.
    """
    lines = ["Блоки для обработки:"]
    lines.extend(
        _format_unit_block(
            index,
            item,
            pure_read_as_is_aliases,
            segment_lines=segment_lines,
            allow_italics=allow_italics,
        )
        for index, item in enumerate(unit.items, start=1)
    )
    if pure_read_as_is_aliases and pronunciation_version:
        ordered_aliases = [
            alias
            for index in range(1, len(unit.items) + 1)
            if (alias := _alias(index)) in pure_read_as_is_aliases
        ] or sorted(pure_read_as_is_aliases)
        context_only = ", ".join(ordered_aliases)
        group_span = (
            f"b1..{_alias(len(unit.items))}" if len(unit.items) > 1 else _alias(1)
        )
        block_phrase = (
            f"включая блок READ_AS_IS ({context_only}), не возвращаемый в blocks"
            if len(ordered_aliases) == 1
            else f"включая блоки READ_AS_IS ({context_only}), не возвращаемые в blocks"
        )
        block_id_field = "block_id" if pronunciation_version == 2 else "anchor.block_id"
        lines.append(
            f"Кандидаты pronunciation_candidates отбирай по всем блокам группы ({group_span}), "
            f"{block_phrase}: ссылайся на {context_only} в {block_id_field}."
        )
    return "\n\n".join(lines)


def _alias(index: int) -> str:
    """Short block alias in requests."""
    return f"b{index}"


def _fragment_label(order: int, fragment_count: int) -> str:
    """Header label specifying fragment position within chapter."""
    return (
        f"Фрагмент главы: {order + 1}-й из {fragment_count}. "
        f"Остальные фрагменты главы тебе не показаны."
    )


def _chapter_header(
    *,
    document: CanonicalDocument,
    section: DocumentSection,
    fragment_label: str | None = None,
) -> str:
    """Prompt header: book, chapter, fragment position, and edition languages."""
    sections = document.ordered_sections
    position = next(
        (
            number
            for number, other in enumerate(sections, start=1)
            if other.id == section.id
        ),
        section.order + 1,
    )
    authors = ", ".join(document.metadata.authors)
    lines = [
        f"Книга: {document.metadata.title}."
        + (f" Автор: {authors}." if authors else ""),
        f"Глава: {section.title} ({position}-я по порядку чтения из {len(sections)}).",
    ]
    if fragment_label is not None:
        lines.append(fragment_label)
    lines.append(
        f"Язык оригинала: {document.source_language}. "
        f"Язык перевода: {document.target_language}."
    )
    return "\n".join(lines)


def _known_decisions(
    candidates: Sequence[GlossaryCandidate | GlossaryCandidateResponse], *, target_language: str
) -> str:
    """Already accepted book decisions: candidates of prior chapters and user decisions."""
    if not candidates:
        return "Предыдущие главы переводческих решений пока не дали."
    lines = [
        f"Принятые переводческие решения книги ({target_language}). "
        f"Повторяй их дословно:"
    ]
    lines.extend(_known_decision_line(candidate) for candidate in candidates)
    return "\n".join(lines)


def _known_decision_line(candidate: GlossaryCandidate | GlossaryCandidateResponse) -> str:
    """Accepted book decision line with its translation guidance."""
    line = (
        f"- {candidate.source_text} [{candidate.type}] -> "
        f"{candidate.suggested_translation}"
    )
    return f"{line} ({candidate.note.strip()})" if candidate.note.strip() else line


def _fragment_findings_candidates(
    candidates: Sequence[GlossaryCandidateResponse],
    *,
    already_shown_keys: frozenset[str] | set[str] = frozenset(),
) -> str:
    """Concise glossary candidates from earlier fragments of the same chapter."""
    filtered = [
        candidate
        for candidate in candidates
        if glossary_key(candidate.source_text) not in already_shown_keys
    ]
    if not filtered:
        return ""
    lines = [
        "Кандидаты глоссария из предыдущих частей этой главы:",
        "Сохраняй единообразие этих переводов и меняй перевод только при явных новых сведениях в тексте.",
    ]
    for candidate in filtered:
        line = f"- {candidate.source_text} [{candidate.type.value}] -> {candidate.suggested_translation}"
        note = (candidate.note or "").strip()
        if note:
            line = f"{line} ({note})"
        details: list[str] = []
        description = (candidate.description or "").strip()
        if description:
            details.append(f"описание: {description}")
        if candidate.name_translation_assessment is not None:
            opaque = "true" if candidate.name_translation_assessment.opaque_name else "false"
            details.append(f"непрозрачное={opaque}")
        if details:
            line = f"{line} — {'; '.join(details)}"
        lines.append(line)
    return "\n".join(lines)


def _name_policy(value: object) -> NameTranslationPolicy | None:
    if value is None:
        return None
    if isinstance(value, NameTranslationPolicy):
        return value
    if not isinstance(value, Mapping):
        raise ContextBuildError('недопустимая политика передачи имён')
    try:
        return NameTranslationPolicy(**cast(Mapping[str, Any], value))
    except (TypeError, ValueError):
        raise ContextBuildError('недопустимая политика передачи имён') from None


def _item_opaque_name(item: TermConcept | GlossaryCandidate | GlossaryCandidateResponse) -> bool | None:
    if isinstance(item, GlossaryCandidateResponse):
        assessment = item.name_translation_assessment
        return assessment.opaque_name if assessment is not None else None
    if isinstance(item, GlossaryCandidate):
        evidence = item.name_translation_evidence
        if evidence is None:
            return None
        flags = [
            obs.assessment.opaque_name
            for obs in evidence.observations
            if obs.assessment is not None
        ]
        if not flags:
            return None
        return False if any(flag is False for flag in flags) else True
    return None


def _optional_item_key(
    item: TermConcept | GlossaryCandidate | GlossaryCandidateResponse,
    language: str,
) -> str:
    if isinstance(item, (GlossaryCandidate, GlossaryCandidateResponse)):
        return glossary_key(item.source_text)
    if item.variant_for(language) is None:
        return ""
    return glossary_key(item.canonical_source_text)


def _is_backfill_eligible(
    item: TermConcept | GlossaryCandidate | GlossaryCandidateResponse,
    language: str,
) -> bool:
    if isinstance(item, GlossaryCandidate):
        return item.type in _KEY_GLOSSARY_BACKFILL_TYPES or item.requires_review
    if isinstance(item, GlossaryCandidateResponse):
        return item.type in _KEY_GLOSSARY_BACKFILL_TYPES or item.model_flagged_review
    if item.status.is_user_decision or item.variant_for(language) is None:
        return False
    return item.type in _KEY_GLOSSARY_BACKFILL_TYPES


def _format_optional_entry(
    entry: Mapping[str, object],
    *,
    include_note: bool,
    include_description: bool,
) -> str:
    line = f"- {entry['source']} [{entry['kind']}] -> {entry['translation']}"
    if include_note and entry["note"]:
        line = f"{line} ({entry['note']})"
    details: list[str] = []
    if include_description and entry["description"]:
        details.append(f"описание: {entry['description']}")
    if entry["opaque_name"] is False:
        details.append("непрозрачное=false")
    if details:
        line = f"{line} — {'; '.join(details)}"
    return line


def _joined_utf8_bytes(lines: Sequence[str]) -> int:
    if not lines:
        return 0
    return sum(len(line.encode("utf-8")) for line in lines) + (len(lines) - 1)


def _name_context(
    decisions: Sequence[TermConcept],
    suggestions: Sequence[TermConcept | GlossaryCandidate | GlossaryCandidateResponse],
    language: str,
    *,
    compact_backfill: Sequence[TermConcept | GlossaryCandidate | GlossaryCandidateResponse] = (),
    max_optional_bytes: int = DEFAULT_MAX_OPTIONAL_CONTEXT_BYTES,
    max_backfill_bytes: int = DEFAULT_MAX_BACKFILL_BYTES,
) -> tuple[str, str]:
    accepted: list[str] = []
    accepted_keys: set[str] = set()
    for concept in decisions:
        variant = concept.variant_for(language)
        if variant is None or not concept.status.is_user_decision or not variant.status.is_user_decision:
            continue
        accepted_keys.add(glossary_key(concept.canonical_source_text))
        line = f'- {concept.canonical_source_text} [{concept.type}] -> {variant.text}'
        accepted.append(f'{line} ({concept.note.strip()})' if concept.note.strip() else line)
    optional_entries: dict[str, dict[str, object]] = {}
    for item in suggestions:
        if isinstance(item, (GlossaryCandidate, GlossaryCandidateResponse)):
            source, kind, translation, note = item.source_text, item.type, item.suggested_translation, item.note.strip()
            description = item.description.strip()
            opaque_name = _item_opaque_name(item)
        else:
            variant = item.variant_for(language)
            if variant is None:
                continue
            source, kind, translation, note = item.canonical_source_text, item.type, variant.text, item.note.strip()
            description = ""
            opaque_name = None
        key = glossary_key(source)
        if key in accepted_keys:
            continue
        existing = optional_entries.get(key)
        if existing is None:
            optional_entries[key] = {
                "source": source,
                "kind": kind,
                "translation": translation,
                "note": note,
                "description": description,
                "opaque_name": opaque_name,
            }
        else:
            if not existing["note"] and note:
                existing["note"] = note
            if not existing["description"] and description:
                existing["description"] = description
            if opaque_name is False or (existing["opaque_name"] is None and opaque_name is not None):
                existing["opaque_name"] = opaque_name

    backfill_entries: dict[str, dict[str, object]] = {}
    for item in compact_backfill:
        if isinstance(item, (GlossaryCandidate, GlossaryCandidateResponse)):
            source, kind, translation = item.source_text, item.type, item.suggested_translation
            opaque_name = _item_opaque_name(item)
        else:
            variant = item.variant_for(language)
            if variant is None:
                continue
            source, kind, translation = item.canonical_source_text, item.type, variant.text
            opaque_name = None
        key = glossary_key(source)
        if key in accepted_keys or key in optional_entries:
            continue
        existing = backfill_entries.get(key)
        if existing is None:
            backfill_entries[key] = {
                "source": source,
                "kind": kind,
                "translation": translation,
                "note": "",
                "description": "",
                "opaque_name": opaque_name,
            }
        elif opaque_name is False or (existing["opaque_name"] is None and opaque_name is not None):
            existing["opaque_name"] = opaque_name

    optional = [
        _format_optional_entry(entry, include_note=True, include_description=True)
        for entry in optional_entries.values()
    ]
    if _joined_utf8_bytes(optional) > max_optional_bytes:
        optional = [
            _format_optional_entry(entry, include_note=True, include_description=False)
            for entry in optional_entries.values()
        ]
    if _joined_utf8_bytes(optional) > max_optional_bytes:
        optional = [
            _format_optional_entry(entry, include_note=False, include_description=False)
            for entry in optional_entries.values()
        ]

    optional_bytes = _joined_utf8_bytes(optional)
    backfill_bytes = 0
    for entry in backfill_entries.values():
        line = _format_optional_entry(entry, include_note=False, include_description=False)
        line_bytes = len(line.encode("utf-8"))
        backfill_sep = 1 if backfill_bytes > 0 else 0
        optional_sep = 1 if optional else 0
        if backfill_bytes + backfill_sep + line_bytes > max_backfill_bytes:
            break
        if optional_bytes + optional_sep + line_bytes > max_optional_bytes:
            break
        optional.append(line)
        optional_bytes += optional_sep + line_bytes
        backfill_bytes += backfill_sep + line_bytes

    return (
        f'Принятые решения пользователя ({language}); сохраняй форму дословно:\n' + ('\n'.join(accepted) if accepted else 'Нет.'),
        f'Необязательные подсказки ({language}); это не принятые решения:\n' + ('\n'.join(optional) if optional else 'Нет.'),
    )


def _labeled_segment_body(block: DocumentBlock, alias: str) -> str | None:
    """`[alias.k]` lines when the block stores more than one span.

    `segments == ()` is one span and stays unlabeled. `k` starts at 1 and follows
    the stored spans. Each line is the part of the analysis visible text inside
    that span, so a quote of the line still matches `source_text_for_model`.
    """
    if len(block.segments) < 2:
        return None
    visible, origins = _analysis_visible_origins(block)
    lines = [
        f"[{alias}.{index}] {_text_inside_span(visible, origins, segment.start, segment.end)}"
        for index, segment in enumerate(block.segments, start=1)
    ]
    return "\n".join(lines)


def _chapter_blocks(
    blocks: Sequence[DocumentBlock], visible_texts_by_alias: Mapping[str, str] | None = None,
    *, label_segments: bool = False,
) -> str:
    """Textual blocks of chapter under aliases."""
    lines = ["Текстовые блоки главы:"]
    rendered: list[str] = []
    for index, block in enumerate(blocks, start=1):
        alias = _alias(index)
        labeled = _labeled_segment_body(block, alias) if label_segments else None
        if labeled is not None:
            body = labeled
        elif visible_texts_by_alias is not None and alias in visible_texts_by_alias:
            body = visible_texts_by_alias[alias]
        else:
            body = source_text_for_model(block)
        rendered.append(f"[{alias}]\n{body}")
    lines.extend(rendered)
    return "\n\n".join(lines)


__all__ = [
    "DEFAULT_MAX_ACCUMULATED_CANDIDATES",
    "DEFAULT_MAX_BACKFILL_BYTES",
    "DEFAULT_MAX_OPTIONAL_CONTEXT_BYTES",
    "DEFAULT_REGENERATION_CONTEXT_BLOCKS",
    "AliasedBlocksContext",
    "ChapterAnalysisContext",
    "ContextBuildError",
    "ContextBuilder",
    "TranslationContext",
    "block_regeneration_instructions",
    "chapter_analysis_instructions",
    "chapter_fragment_instructions",
    "chapter_note_limit",
    "is_textual",
    "scaled_chapter_note_limit",
    "source_text_for_model",
    "textual_blocks",
    "translation_unit_instructions",
]


def _uncovered_difficulties(analysis: ChapterAnalysis) -> tuple[Difficulty, ...]:
    if analysis.content_plan is None:
        return ()
    covered_points = {
        (e.difficulty_id, e.point_id)
        for e in analysis.content_plan.before_you_read_evidence
    }
    return tuple(
        difficulty for difficulty in analysis.content_plan.difficulties
        if not difficulty.required_points or any(
            (difficulty.id, point.id) not in covered_points
            for point in difficulty.required_points
        )
    )


def _owned_difficulty_aliases(
    analysis: ChapterAnalysis, unit: TranslationUnit
) -> dict[str, str]:
    if analysis.content_plan is None:
        return {}
    unit_block_ids = {item.block.id for item in unit.items}
    mapping: dict[str, str] = {}
    for difficulty in _uncovered_difficulties(analysis):
        if difficulty.owner_block_id not in unit_block_ids:
            continue
        alias = f"d{len(mapping) + 1}"
        mapping[alias] = difficulty.id
    return mapping


def _owned_content_plan(
    analysis: ChapterAnalysis,
    unit: TranslationUnit,
    *,
    decisions: Sequence[GlossarySnapshotEntry] = (),
    chapter_candidates: Iterable[GlossaryCandidate] = (),
) -> str:
    if analysis.content_plan is None:
        return ""
    candidate_list = tuple(chapter_candidates)
    aliases = {item.block.id: _alias(i) for i, item in enumerate(unit.items, 1)}
    difficulties = []
    related = {}
    for difficulty in _uncovered_difficulties(analysis):
        if difficulty.owner_block_id not in aliases:
            continue
        value = asdict(difficulty)
        value.pop("priority", None)
        value["id"] = f"d{len(difficulties) + 1}"
        value["owner_block_id"] = aliases[difficulty.owner_block_id]
        for anchor in value["anchors"]:
            source_id = anchor["block_id"]
            if source_id not in aliases:
                related.setdefault(source_id, f"related-source-{len(related) + 1}")
            anchor["block_id"] = aliases.get(source_id, related.get(source_id))
            anchor.pop("start", None)
            anchor.pop("end", None)
        for point in value["required_points"]:
            point["description"] = replace_rejected_glossary_variants(
                point["description"],
                decisions=decisions,
                chapter_candidates=candidate_list,
            )
        difficulties.append(value)
    facts = []
    for fact in analysis.content_plan.context_facts:
        if fact.subject_anchor.block_id not in aliases:
            continue
        value = fact.to_dict()
        value["id"] = f"f{len(facts) + 1}"
        for anchor in (*value['anchors'], value['subject_anchor']):
            source_id = anchor['block_id']
            if source_id not in aliases:
                related.setdefault(source_id, f'related-source-{len(related) + 1}')
            anchor['block_id'] = aliases.get(source_id, related.get(source_id))
            anchor.pop("start", None)
            anchor.pop("end", None)
        facts.append(value)
    if not difficulties and not facts:
        return ""
    return "Обязательные аспекты и точные связанные привязки:\n" + json.dumps({
        "version": analysis.content_plan.version, "difficulties": difficulties,
        **({'context_facts': facts} if analysis.content_plan.version == 3 else {}),
    }, ensure_ascii=False, separators=(",", ":"))


def _pedagogical_glossary_candidates(
    candidates: Iterable[GlossaryCandidate | GlossaryCandidateResponse],
    *,
    user_decisions: Sequence[TermConcept] = (),
    target_language: str = "",
) -> tuple[GlossaryCandidate | GlossaryCandidateResponse, ...]:
    items = tuple(candidates)
    responses = [c for c in items if isinstance(c, GlossaryCandidateResponse)]
    merged_responses: list[GlossaryCandidateResponse] = []
    for group in _candidate_groups(responses):
        source_text, suggested_translation, note = _merged_candidate_suggestion(group)
        leading = max(group, key=lambda candidate: candidate.confidence)
        merged_responses.append(
            replace(
                leading,
                source_text=source_text,
                suggested_translation=suggested_translation,
                note=note,
            )
        )
    combined: list[GlossaryCandidate | GlossaryCandidateResponse] = [
        *(c for c in items if not isinstance(c, GlossaryCandidateResponse)),
        *merged_responses,
    ]
    if not user_decisions or not target_language:
        return tuple(combined)
    decisions_by_key = {
        glossary_key(d.canonical_source_text): (d, variant)
        for d in user_decisions
        if d.status.is_user_decision
        and (variant := d.variant_for(target_language)) is not None
        and variant.status.is_user_decision
    }
    if not decisions_by_key:
        return tuple(combined)
    return tuple(
        replace(
            item,
            suggested_translation=decision_pair[1].text,
            note=decision_pair[0].note.strip() or item.note,
        )
        if (decision_pair := decisions_by_key.get(glossary_key(item.source_text))) is not None
        else item
        for item in combined
    )


def _pedagogical_context_facts(
    context_facts: Sequence[ContextFact],
    aliases_by_block_id: Mapping[str, str],
) -> list[dict[str, object]]:
    facts: list[dict[str, object]] = []
    for fact in context_facts:
        block_alias = aliases_by_block_id.get(fact.subject_anchor.block_id)
        if block_alias is None:
            continue
        entry: dict[str, object] = {
            "b": block_alias,
            "kind": fact.kind,
            "cert": fact.certainty,
        }
        if fact.certainty != "unknown" and fact.value is not None:
            entry["val"] = fact.value
        if fact.subject_anchor.quote:
            entry["q"] = fact.subject_anchor.quote
        if fact.joint:
            entry["joint"] = True
        facts.append(entry)
    return facts


_UNIT_LEMMA_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+(?:['’-][A-Za-zА-Яа-яЁё0-9]+)*")
_FALSE_FRIEND_MATCH_WRAPPERS = frozenset(
    {
        "a", "an", "the", "that", "this", "so", "very", "quite", "too", "really", "just",
        "not", "do", "does", "did", "don't", "doesn't", "didn't",
        "am", "is", "are", "was", "were", "isn't", "aren't", "wasn't", "weren't",
        "have", "has", "had", "haven't", "hasn't", "hadn't",
        "i", "you", "he", "she", "it", "we", "they",
    }
)


def _fold_uk_us_lemma_word(word: str) -> str:
    """Fold UK `-ise`/`-yse`/`-isation` spellings onto `-ize`/`-yze`/`-ization` for lemma matching."""
    if len(word) < 5 or word.startswith("pris"):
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
        if len(word) >= 6 and word.endswith(uk_suffix):
            return f"{word[:-len(uk_suffix)]}{us_suffix}"
    return word


def _false_friend_core_lemma(lemma: str) -> str | None:
    """Single-word core lemma for wrapper-framed false friends (e.g. `didn't realise` -> `realise`)."""
    words = lemma.split()
    if len(words) < 2:
        return None
    core_words = [
        w for w in words if w.replace("’", "'") not in _FALSE_FRIEND_MATCH_WRAPPERS
    ]
    if len(core_words) != 1 or len(core_words[0]) < 4:
        return None
    return vocabulary_dedup_key(core_words[0]) or None


def _normalize_book_false_friends(
    book_false_friends: Sequence[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    """Deduplicate `(lemma, raw_description)` pairs preserving reading order and raw descriptions."""
    cleaned: list[tuple[str, str]] = []
    seen_lemmas: set[str] = set()
    for entry in book_false_friends:
        if not isinstance(entry, tuple) or len(entry) != 2:
            continue
        raw_lemma, raw_desc = entry
        if not isinstance(raw_lemma, str) or not isinstance(raw_desc, str):
            continue
        lemma = vocabulary_dedup_key(raw_lemma)
        desc = raw_desc.strip()
        if not lemma or not desc:
            continue
        core = _false_friend_core_lemma(lemma)
        canonical = core if core is not None else lemma
        dedup_key = " ".join(_fold_uk_us_lemma_word(w) for w in canonical.split())
        if dedup_key in seen_lemmas:
            continue
        seen_lemmas.add(dedup_key)
        cleaned.append((lemma, desc))
    return tuple(cleaned)


def _clean_prior_speech_markers(
    prior_speech_markers: Sequence[str],
) -> tuple[str, ...]:
    """Deduplicate prior-chapter speech markers case/apostrophe-insensitively."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in prior_speech_markers:
        if not isinstance(raw, str):
            continue
        compact = " ".join(raw.split()).strip()
        if not compact:
            continue
        norm = compact.replace("’", "'").replace("‘", "'").casefold()
        if norm in seen:
            continue
        seen.add(norm)
        cleaned.append(compact)
    return tuple(cleaned)


def _matched_book_false_friends(
    book_false_friends: Sequence[tuple[str, str]],
    unit: TranslationUnit,
) -> tuple[tuple[str, str], ...]:
    """Filter book-wide false friends down to lemmas occurring in `unit.items`."""
    normalized = _normalize_book_false_friends(book_false_friends)
    if not normalized:
        return ()
    unit_text = " ".join(item.block.text for item in unit.items)
    tokens = _UNIT_LEMMA_TOKEN_RE.findall(unit_text)
    if not tokens:
        return ()
    unit_lemmas = {
        key for tok in tokens if (key := vocabulary_dedup_key(tok))
    }
    unit_folded_lemmas = {_fold_uk_us_lemma_word(lemma) for lemma in unit_lemmas}
    unit_stems = _extract_word_stems(unit_text)
    ngram_cache: dict[int, set[str]] = {}
    matched: list[tuple[str, str]] = []
    for lemma, description in normalized:
        key_words = lemma.split()
        is_match = False
        if len(key_words) == 1:
            is_match = (
                lemma in unit_lemmas
                or _fold_uk_us_lemma_word(lemma) in unit_folded_lemmas
                or lemma in unit_stems
            )
        else:
            width = len(key_words)
            if width not in ngram_cache:
                ngram_cache[width] = {
                    vocabulary_dedup_key(" ".join(tokens[i : i + width]))
                    for i in range(len(tokens) - width + 1)
                }
            if lemma in ngram_cache[width]:
                is_match = True
            elif (core := _false_friend_core_lemma(lemma)) is not None and (
                core in unit_lemmas
                or _fold_uk_us_lemma_word(core) in unit_folded_lemmas
                or core in unit_stems
            ):
                is_match = True
        if is_match:
            matched.append((lemma, description))
    return tuple(matched)


def _matched_previously_glossed_lemmas(
    previously_glossed_lemmas: Collection[str],
    unit: TranslationUnit,
) -> tuple[str, ...]:
    """Filter previously glossed lemmas down to those actually present in `unit.items`."""
    if not previously_glossed_lemmas:
        return ()
    unit_text = " ".join(item.block.text for item in unit.items)
    tokens = _UNIT_LEMMA_TOKEN_RE.findall(unit_text)
    if not tokens:
        return ()
    unit_lemmas = {
        key for tok in tokens if (key := vocabulary_dedup_key(tok))
    }
    unit_stems = _extract_word_stems(unit_text)
    ngram_cache: dict[int, set[str]] = {}
    matched: set[str] = set()
    for raw in previously_glossed_lemmas:
        if not isinstance(raw, str):
            continue
        key = vocabulary_dedup_key(raw)
        if not key:
            continue
        key_words = key.split()
        if len(key_words) == 1:
            if key in unit_lemmas or key in unit_stems:
                matched.add(key)
        else:
            width = len(key_words)
            if width not in ngram_cache:
                ngram_cache[width] = {
                    vocabulary_dedup_key(" ".join(tokens[i : i + width]))
                    for i in range(len(tokens) - width + 1)
                }
            if key in ngram_cache[width]:
                matched.add(key)
    return tuple(sorted(matched))


_A2_RELATIVE_PROGRESS_MIN_STORY_WORDS = 15_000


def _a2_word_share_corridor(
    cumulative_words_before: int,
    *,
    total_story_words: int = 0,
) -> tuple[int, int]:
    """Target A2 translated-word share band by relative book progress (or raw words for short books)."""
    words = max(0, cumulative_words_before)
    if total_story_words >= _A2_RELATIVE_PROGRESS_MIN_STORY_WORDS:
        progress = max(0.0, min(1.0, words / total_story_words))
        if progress < 0.25:
            return (76, 84)
        if progress < 0.65:
            return (68, 76)
        return (58, 66)
    if words < 15_000:
        return (76, 84)
    if words < 45_000:
        return (68, 76)
    return (58, 66)


def _a2_progression_guidance(
    cumulative_words_before: int,
    *,
    total_story_words: int = 0,
) -> str:
    """Dynamic A2 progression corridor injected into pedagogical `input_text`."""
    words = max(0, cumulative_words_before)
    low, high = _a2_word_share_corridor(words, total_story_words=total_story_words)
    if total_story_words >= _A2_RELATIVE_PROGRESS_MIN_STORY_WORDS:
        progress = max(0.0, min(1.0, words / total_story_words))
        pct = round(progress * 100)
        stage_label = (
            "начало книги"
            if progress < 0.25
            else ("середина книги" if progress < 0.65 else "финал книги")
        )
        position_note = f"{stage_label}, {pct}% прочитано, прочитано до этой главы: {words} слов"
    else:
        progress = 0.0
        stage_label = (
            "начало книги"
            if words < 15_000
            else ("середина книги" if words < 45_000 else "финал книги")
        )
        position_note = f"{stage_label}, прочитано до этой главы: {words} слов"
    reply_window = "1–12 слов" if progress >= 0.35 else "1–10 слов"
    return (
        f"Ориентир адаптивной прогрессии A2 ({position_note}): "
        f"ориентировочный потолок для неадаптированной художественной прозы — обычно до ~{high}% "
        f"(типичный коридор {low}–{high}% слов главы в режиме TRANSLATE; по мере чтения книги доля перевода "
        "постепенно снижается). "
        "Простые реплики без диалекта (до 15 слов) и прозрачный нарратив (до 30 слов при ≤ 3 трудностях) "
        "переводи в GLOSSARY_ONLY, чтобы читатель тренировал чтение; основной прирост самостоятельного чтения "
        "направляй в первую очередь в GLOSSARY_ONLY. "
        "Анти-стена: избегай серий > 250 переведённых слов подряд без хотя бы 1 прозрачного блока "
        "GLOSSARY_ONLY или READ_AS_IS, если в эпизоде есть простые предложения или реплики. "
        f"Не переводить (оставлять READ_AS_IS): элементарные короткие реплики и простые фразы A1 "
        f"({reply_window} в Present/Past Simple из базовой лексики без диалекта, придаточных и идиом). "
        "Не оставлять bare (READ_AS_IS / GLOSSARY_ONLY без разбора): фразовые глаголы B1 "
        "(round on, put off, make out, get away with, turn out, give in, come across), "
        "идиоматические формулы (There was nothing else for it, out of the question, in no time), "
        "пассивный залог (was reminded of, were told, had been stolen), Past Perfect (had + V3) "
        "и газетный/вывесочный телеграфный синтаксис (BANK VAULT BREAK-IN LATEST). "
        "Предохранитель: это НЕ обязательный минимум — если книга или глава объективно простая "
        "(детская книга вроде Peppa Pig, graded reader, короткие базовые фразы A1/A2), "
        "переводи существенно меньше и не добавляй TRANSLATE к простым абзацам ради попадания в процент; "
        "если же глава объективно труднее обычного (плотный диалект, сложный синтаксис, письма или архаика), "
        "не снимай TRANSLATE с трудных блоков ради процента."
    )


_UNSET: Any = object()


def snapshot_prompt_templates(
    *,
    source_language,
    target_language,
    reader_level,
    profile="content-plan-v3",
    english_help=False,
    name_translation_policy=None,
    pronunciation_help_enabled=False,
    pronunciation_candidates_version: int = 1,
    validators_version=3,
    analysis_contract_version: Any = _UNSET,
    prompt_pack_version: int | None = None,
    extract_scene_visual_facts: bool = False,
    source_dialect: str | None = None,
):
    """Render immutable v9 instruction templates without book text or secrets."""
    if profile != "content-plan-v3":
        raise ContextBuildError("неизвестный профиль содержательного плана")
    if analysis_contract_version is _UNSET:
        analysis_contract_version = 5
    if type(analysis_contract_version) is not int or analysis_contract_version != 5:
        raise ContextBuildError('неизвестная версия контракта анализа')
    if prompt_pack_version is not None and (
        type(prompt_pack_version) is not int or prompt_pack_version != 2
    ):
        raise ContextBuildError('неизвестная версия пакета промптов')
    if (
        type(pronunciation_candidates_version) is not int
        or pronunciation_candidates_version not in {1, 2}
    ):
        raise ContextBuildError('неизвестный режим кандидатов произношения')
    pronunciation_level = reader_level
    reader_level = reader_level or 'b2'
    policy = _name_policy(name_translation_policy)
    if pronunciation_help_enabled and source_language != 'en':
        raise ContextBuildError('произношение требует английского оригинала')
    return build_v9_prompt_templates(
        source_language=source_language,
        target_language=target_language,
        reader_level=reader_level,
        english_help=english_help,
        name_policy=policy,
        pronunciation_help_enabled=pronunciation_help_enabled,
        pronunciation_level=pronunciation_level,
        pronunciation_candidates_version=pronunciation_candidates_version,
        analysis_contract_version=analysis_contract_version,
        extract_scene_visual_facts=extract_scene_visual_facts,
        source_dialect=source_dialect,
    )
