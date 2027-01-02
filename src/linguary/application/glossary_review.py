"""Book glossary: assembly from chapter candidates and selection of items requiring review (PRD § 11-12).

Candidates arrive from analyses of individual chapters, so a single source text appears in the book
as many times as chapters mentioned it — with differing types, confidences, and suggested translations.
This module aggregates these mentions into one review item per source text, recomputes the `requires_review`
flag using domain rules (DTO-01), and attaches any user decision already made.

Source texts are compared via `glossary_key`: obvious spelling variants (`Mr Wonka` and `Mr. Wonka`,
`WONKA'S FACTORY` and `Wonka's factory`) form a single item represented by the most frequent spelling,
with all spellings preserved on the item. Decisions are resolved using the same key. If differing
decisions were previously recorded for different spellings of the same item, they are not silently
merged: the active decision takes effect, and the item is marked with a decision conflict until the user
re-confirms a choice.

The user decision is owned by `TermConcept`: a concept exists strictly for source texts the user has
decided on. An item requiring review that lacks a concept remains unprocessed and blocks processing
(PRD § 12). An item that does not require review does not establish a concept and lives in the glossary
as an optional hint.

Filtering criteria are not re-decided here: they are owned by the domain (`compute_requires_review`).
The module is responsible for the inputs to these criteria at the book level and for display ordering.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
import re
from unicodedata import category

from linguary.application.chapter_instructions import address_note_clauses, note_respecting_glossary
from linguary.application.context_builder import textual_blocks
from linguary.application.errors import ApplicationError
from linguary.application.reader_text import sanitize_glossary_note
from linguary.domain import (
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    GlossaryCandidate,
    GlossarySnapshot,
    GlossarySnapshotEntry,
    TermConcept,
    TermStatus,
    compute_requires_review,
    glossary_key,
    spellings_by_preference,
    translations_conflict,
)
from linguary.domain.content_plan import ContextFact
from linguary.domain.glossary import _comparable_translation
from linguary.domain.name_translation import NameTranslationPolicy

#: Type ordering for review display (PRD § 12, § 21.3). Characters come first:
#: their translation choices affect the entire book, and obvious terms must not
#: obscure decisions the review was created for.
REVIEW_TYPE_ORDER: tuple[ConceptType, ...] = (
    ConceptType.PERSON,
    ConceptType.PLACE,
    ConceptType.ORGANIZATION,
    ConceptType.FICTIONAL_CONCEPT,
    ConceptType.TERM,
)

#: Concept types eligible for automatic mandatory promotion when exempted from manual review.
_AUTO_MANDATORY_TYPES: frozenset[ConceptType] = frozenset(
    {
        ConceptType.PERSON,
        ConceptType.PLACE,
        ConceptType.ORGANIZATION,
        ConceptType.FICTIONAL_CONCEPT,
    }
)

_PERSON_TITLES: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "miss",
        "dr",
        "professor",
        "sir",
        "lord",
        "lady",
        "uncle",
        "aunt",
        "madam",
        "madame",
        "captain",
        "master",
    }
)
_MALE_TITLES: frozenset[str] = frozenset({"mr", "sir", "lord", "uncle", "master"})
_FEMALE_TITLES: frozenset[str] = frozenset(
    {"mrs", "ms", "miss", "lady", "aunt", "madam", "madame"}
)
_PERSON_NAME_STOPWORDS: frozenset[str] = frozenset(
    {"the", "a", "an", "of", "and", "or", "in", "on", "at", "for", "from", "to", "with"}
)
_PERSON_TOKEN_RE = re.compile(r"^[a-z\u00c0-\u024fа-яё]+(?:['-][a-z\u00c0-\u024fа-яё]+)*$")
_TRANSLATION_WORD_RE = re.compile(r"[a-z\u00c0-\u024fа-яё]+(?:-[a-z\u00c0-\u024fа-яё]+)*")
_NOTE_MALE_GENDER_RE = re.compile(
    r"\b(?:мужск\w+\s+(?:род|им)\w*|мужчина|мальчик|юноша|старик|отец|брат|дядя)\b",
    re.IGNORECASE,
)
_NOTE_FEMALE_GENDER_RE = re.compile(
    r"\b(?:женск\w+\s+(?:род|им)\w*|женщина|девочка|девушка|старуха|мать|сестра|т[её]тя)\b",
    re.IGNORECASE,
)
_COMMON_ENGLISH_SURNAME_WORDS: frozenset[str] = frozenset(
    {
        "black",
        "white",
        "green",
        "brown",
        "grey",
        "gray",
        "wood",
        "stone",
        "hill",
        "long",
        "short",
        "small",
        "little",
        "young",
        "old",
        "rose",
        "bill",
        "page",
        "mark",
        "frank",
        "grace",
        "joy",
        "hope",
        "cross",
        "king",
        "queen",
        "prince",
        "knight",
        "cook",
        "baker",
        "smith",
        "miller",
        "taylor",
    }
)
_SENTENCE_START_BEFORE_TOKEN_RE = re.compile(
    r"(?:^|[.!?…][\"'”’»)\]]*\s+)[\s\"'“‘«(\[]*$"
)
_ABBREV_TITLE_BEFORE_TOKEN_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|St)\.\s+$", re.IGNORECASE
)
_DOT_TITLE_WORDS: frozenset[str] = frozenset({"mr", "mrs", "ms", "dr", "st"})
_SURFACE_WORD_RE = re.compile(
    r"[A-Za-z\u00c0-\u024fА-Яа-яЁё]+(?:['’-][A-Za-z\u00c0-\u024fА-Яа-яЁё]+)*"
)
_SINGULAR_PLURAL_MERGE_TYPES: frozenset[ConceptType] = frozenset(
    {
        ConceptType.TERM,
        ConceptType.FICTIONAL_CONCEPT,
        ConceptType.ORGANIZATION,
    }
)
_NON_EQUIVALENT_PLURALS: frozenset[str] = frozenset(
    {
        "glasses",
        "woods",
        "grounds",
        "arms",
        "customs",
        "goods",
        "quarters",
        "spirits",
        "spectacles",
        "commons",
        "manners",
        "scales",
        "letters",
        "papers",
        "works",
        "savings",
        "minutes",
    }
)


@dataclass(frozen=True, slots=True)
class _ParsedPersonKey:
    kind: int  # 0: First Last, 1: Title First Last, 2: Title Last, 3: Short (Last)
    title: str | None
    first: str | None
    surname: str


class GlossaryReviewError(ApplicationError):
    """Book glossary cannot be read or modified in its current state."""


class GlossaryReviewIncompleteError(GlossaryReviewError):
    """Unprocessed items requiring review remain (PRD § 12)."""


class GlossaryNotFoundError(GlossaryReviewError):
    """Book or glossary item was not found."""


@dataclass(frozen=True, slots=True)
class GlossaryReviewItem:
    """A single source text in the book glossary alongside the user's decision.

    Fields before `requires_review` describe what chapters reported; `decision`
    describes what the user chose.

    `suggested_note` is the translation directive proposed by chapters; the user decision
    carries its own directive in `decision.note`.

    `spellings` contains all spellings of the item across the book, with displayed
    `source_text` first. `superseded_decisions` contains previous decisions for other spellings
    of the same item: `decision` governs, while superseded decisions are pruned upon the user's
    next action.
    """

    concept_id: str
    source_text: str
    type: ConceptType
    suggested_translation: str
    confidence: float
    model_flagged_review: bool
    has_translation_conflict: bool
    requires_review: bool
    is_frequent: bool = True
    mention_count: int = 0
    chapter_count: int = 0
    decision: TermConcept | None = None
    suggested_note: str = ""
    spellings: tuple[str, ...] = ()
    superseded_decisions: tuple[TermConcept, ...] = ()
    exempt_type_review: bool = False

    @property
    def is_auto_mandatory(self) -> bool:
        """Key entity exempted from manual review by NameTranslationPolicy whose translation is enforced."""
        if self.decision is not None or not self.exempt_type_review:
            return False
        if self.type not in _AUTO_MANDATORY_TYPES:
            return False
        if not self.suggested_translation.strip():
            return False
        return self.is_frequent or self.mention_count >= 2 or self.chapter_count >= 2

    @property
    def model_doubts(self) -> bool:
        """Model asked to review an optional hint."""
        return self.model_flagged_review and not self.requires_review

    @property
    def other_spellings(self) -> tuple[str, ...]:
        """Item spellings other than the displayed primary spelling."""
        return tuple(
            spelling for spelling in self.spellings if spelling != self.source_text
        )

    @property
    def concept_type(self) -> ConceptType:
        """Concept type taking user decision into account: user may override model type."""
        return self.decision.type if self.decision is not None else self.type

    @property
    def superseded_concept_ids(self) -> tuple[str, ...]:
        """Identifiers of prior decisions superseded by this item's active decision."""
        return tuple(concept.id for concept in self.superseded_decisions)

    @property
    def has_decision_conflict(self) -> bool:
        """Whether prior decisions made on differing spellings of the item conflict."""
        if self.decision is None:
            return False
        chosen = _decision_signature(self.decision)
        return any(
            _decision_signature(other) != chosen for other in self.superseded_decisions
        )

    @property
    def note(self) -> str:
        """Active translation note for this item.

        User decision takes precedence over chapter suggestions: an empty note in the decision
        means no note is desired, not a fallback to the suggested note.
        """
        if self.decision is not None:
            return self.decision.note
        return self.suggested_note

    @property
    def pronunciation_ipa(self) -> str | None:
        """User-approved IPA transcription for this item, if explicitly set."""
        if self.decision is not None and self.decision.status.is_user_decision:
            return self.decision.pronunciation_ipa
        return None

    @property
    def is_decided(self) -> bool:
        """Whether the user has recorded a decision for this item."""
        return self.decision is not None

    @property
    def awaits_decision(self) -> bool:
        """Whether the item requires a review decision that has not yet been recorded."""
        return self.requires_review and self.decision is None


@dataclass(frozen=True, slots=True)
class GlossaryReview:
    """Book glossary structured for user review."""

    book_id: str
    book_status: BookStatus | None = None
    items: tuple[GlossaryReviewItem, ...] = ()
    is_editable: bool = True

    @property
    def requiring_review(self) -> tuple[GlossaryReviewItem, ...]:
        """Items on which the user is required to make a decision (PRD § 12)."""
        return tuple(item for item in self.items if item.requires_review)

    @property
    def awaiting_decision(self) -> tuple[GlossaryReviewItem, ...]:
        """Items requiring review that lack a decision."""
        return tuple(item for item in self.items if item.awaits_decision)

    @property
    def is_complete(self) -> bool:
        """Whether glossary review is complete."""
        return not self.awaiting_decision

    def item_for(self, source_text: str) -> GlossaryReviewItem | None:
        """Review item for any of its spellings, or `None` if not present in the book."""
        key = glossary_key(source_text)
        exact = next(
            (item for item in self.items if glossary_key(item.source_text) == key), None
        )
        if exact is not None:
            return exact
        return next(
            (
                item
                for item in self.items
                if any(glossary_key(spelling) == key for spelling in item.spellings)
            ),
            None,
        )

    def item_for_concept(self, concept_id: str) -> GlossaryReviewItem | None:
        """Review item by external concept ID."""
        return next(
            (item for item in self.items if item.concept_id == concept_id), None
        )

    def ensure_complete(self) -> None:
        """Verifies that no unprocessed items requiring review remain."""
        pending = self.awaiting_decision
        if pending:
            raise GlossaryReviewIncompleteError(
                f"проверка глоссария книги {self.book_id} не завершена: "
                f"элементов без решения — {len(pending)}, среди них "
                f"{', '.join(repr(item.source_text) for item in pending[:3])}"
            )

    def policy_summary_counts(self) -> dict[str, int]:
        """Detailed glossary breakdown separating explicit decisions from policy auto-approvals."""
        return {
            "total_items": len(self.items),
            "approved_explicit": sum(1 for item in self.items if item.decision is not None),
            "auto_approved_by_policy": sum(
                1 for item in self.items if item.is_auto_mandatory
            ),
            "awaiting_decision": sum(1 for item in self.items if item.awaits_decision),
            "model_flagged_review": sum(1 for item in self.items if item.model_flagged_review),
        }


def build_glossary_review(
    *,
    book_id: str,
    analyses: Iterable[ChapterAnalysis],
    confidence_threshold: float,
    decisions: Iterable[TermConcept] = (),
    count_mentions: Callable[[Sequence[str]], int] | None = None,
    min_mentions: int = 5,
    min_chapters: int = 3,
    total_chapters: int | None = None,
    name_translation_policy: NameTranslationPolicy | None = None,
    conditions_id: str | None = None,
    document: CanonicalDocument | None = None,
) -> GlossaryReview:
    """Assembles book glossary from candidates across all analyzed chapters (PRD § 11-12).

    A decision whose source text no longer appears in any chapter is excluded: the book
    glossary reflects what was found in its text, not an archive of stale decisions.
    """
    if document is not None:
        order_by_section = {s.id: i for i, s in enumerate(document.ordered_sections)}
        analyses = sorted(analyses, key=lambda a: order_by_section.get(a.section_id, 999999))
        if total_chapters is None:
            is_non_story = getattr(
                document,
                "is_non_story_section",
                getattr(document, "is_front_matter", lambda _s: False),
            )
            total_chapters = sum(
                1
                for section in document.ordered_sections
                if not is_non_story(section) and not section.is_notes_only
            )
    grouped: dict[str, list[GlossaryCandidate]] = {}
    context_facts: list[ContextFact] = []
    for analysis in analyses:
        for candidate in analysis.glossary_candidates:
            grouped.setdefault(glossary_key(candidate.source_text), []).append(candidate)
        if analysis.content_plan is not None and analysis.content_plan.context_facts:
            context_facts.extend(analysis.content_plan.context_facts)
    decided: dict[str, list[TermConcept]] = {}
    for concept in decisions:
        decided.setdefault(glossary_key(concept.canonical_source_text), []).append(concept)
    person_merged_keys = _merge_person_alias_groups(
        grouped, decided, context_facts=context_facts
    )
    singular_plural_merged_keys = _merge_singular_plural_groups(grouped, decided)
    doc_block_texts = (
        tuple(
            block.text
            for section in document.ordered_sections
            for block in textual_blocks(section)
        )
        if document is not None
        else None
    )
    person_extra_tokens = _unique_person_extra_tokens(grouped, decided)
    items = (
        _review_item(
            group,
            decisions=decided.get(key, ()),
            confidence_threshold=confidence_threshold,
            count_mentions=count_mentions,
            min_mentions=min_mentions,
            min_chapters=min_chapters,
            total_chapters=total_chapters,
            name_translation_policy=name_translation_policy,
            conditions_id=conditions_id,
            canonical_key=(
                key
                if (key in person_merged_keys or key in singular_plural_merged_keys)
                else None
            ),
            merge_kind=(
                "person"
                if key in person_merged_keys
                else ("singular_plural" if key in singular_plural_merged_keys else None)
            ),
            extra_person_tokens=person_extra_tokens.get(key, ()),
            doc_block_texts=doc_block_texts,
        )
        for key, group in grouped.items()
    )
    return GlossaryReview(book_id=book_id, items=tuple(sorted(items, key=_display_order)))


def _group_concept_type(
    group: Sequence[GlossaryCandidate],
    decisions: Sequence[TermConcept],
) -> ConceptType:
    if decisions:
        decision, _ = _chosen_decision(decisions, shown=group[0].source_text.strip())
        if decision is not None:
            return decision.type
    leading = max(group, key=lambda candidate: candidate.confidence)
    return next(
        (
            candidate.type
            for candidate in group
            if candidate.type.always_requires_review
        ),
        leading.type,
    )


def _parse_person_key(key: str) -> _ParsedPersonKey | None:
    tokens = key.split()
    if not tokens:
        return None
    for token in tokens:
        if token.endswith("'s") or token in _PERSON_NAME_STOPWORDS:
            return None
        if _PERSON_TOKEN_RE.fullmatch(token) is None:
            return None
    if len(tokens) == 1:
        token = tokens[0]
        if token in _PERSON_TITLES or len(token) < 2:
            return None
        return _ParsedPersonKey(kind=3, title=None, first=None, surname=token)
    if len(tokens) == 2:
        first, second = tokens
        if second in _PERSON_TITLES or len(second) < 2:
            return None
        if first in _PERSON_TITLES:
            return _ParsedPersonKey(kind=2, title=first, first=None, surname=second)
        if len(first) < 2:
            return None
        return _ParsedPersonKey(kind=0, title=None, first=first, surname=second)
    # 3+ tokens: e.g. "professor severus snape" or "albus percival dumbledore"
    surname = tokens[-1]
    if surname in _PERSON_TITLES or len(surname) < 2:
        return None
    if tokens[0] in _PERSON_TITLES:
        first = tokens[1]
        if first in _PERSON_TITLES or len(first) < 2:
            return None
        return _ParsedPersonKey(kind=1, title=tokens[0], first=first, surname=surname)
    if len(tokens[0]) < 2:
        return None
    return _ParsedPersonKey(kind=0, title=None, first=tokens[0], surname=surname)


_FIRST_NAME_TITLES: frozenset[str] = frozenset({"uncle", "aunt"})


def _title_gender(title: str | None) -> str | None:
    if title is None:
        return None
    if title in _MALE_TITLES:
        return "male"
    if title in _FEMALE_TITLES:
        return "female"
    return None


def _note_gender(note: str) -> str | None:
    if not note or not note.strip():
        return None
    has_male = _NOTE_MALE_GENDER_RE.search(note) is not None
    has_female = _NOTE_FEMALE_GENDER_RE.search(note) is not None
    if has_male == has_female:
        return None
    return "male" if has_male else "female"


def _context_fact_genders(context_facts: Sequence[ContextFact]) -> dict[str, set[str]]:
    genders_by_key: dict[str, set[str]] = {}
    for fact in context_facts:
        if fact.kind != "gender" or fact.certainty == "unknown":
            continue
        value = (fact.value or "").strip().casefold()
        if value not in {"male", "female"}:
            continue
        subject_key = glossary_key(fact.subject_anchor.quote)
        if subject_key:
            genders_by_key.setdefault(subject_key, set()).add(value)
    return genders_by_key


def _can_merge_decisions(
    keys: Sequence[str],
    decided: dict[str, list[TermConcept]],
) -> bool:
    groups_with_decisions = [(key, decided[key]) for key in keys if decided.get(key)]
    if len(groups_with_decisions) <= 1:
        return True
    signatures = {
        _decision_signature(concept)
        for _, concepts in groups_with_decisions
        for concept in concepts
    }
    return len(signatures) <= 1


def _absorb_alias_keys(
    canonical_key: str,
    other_keys: Sequence[str],
    grouped: dict[str, list[GlossaryCandidate]],
    decided: dict[str, list[TermConcept]],
    merged_canonical_keys: set[str],
) -> None:
    absorbed = False
    for other_key in other_keys:
        if other_key == canonical_key or other_key not in grouped:
            continue
        grouped[canonical_key].extend(grouped.pop(other_key))
        other_decisions = decided.pop(other_key, None)
        if other_decisions:
            decided.setdefault(canonical_key, []).extend(other_decisions)
        absorbed = True
    if absorbed:
        merged_canonical_keys.add(canonical_key)


def _merge_person_alias_groups(
    grouped: dict[str, list[GlossaryCandidate]],
    decided: dict[str, list[TermConcept]],
    *,
    context_facts: Sequence[ContextFact] = (),
) -> set[str]:
    """Conservatively merge PERSON alias groups (`Title Last` / `Title First` / `Short` with `First Last`)."""
    key_order = {key: idx for idx, key in enumerate(grouped)}
    cf_genders = _context_fact_genders(context_facts)

    def _collect_parsed() -> dict[str, _ParsedPersonKey]:
        parsed_map: dict[str, _ParsedPersonKey] = {}
        for key, group in grouped.items():
            if _group_concept_type(group, decided.get(key, ())) is not ConceptType.PERSON:
                continue
            parsed = _parse_person_key(key)
            if parsed is not None:
                parsed_map[key] = parsed
        return parsed_map

    def _pick_canonical(entries: Sequence[tuple[str, _ParsedPersonKey]]) -> str:
        canonical_key, _ = min(
            entries,
            key=lambda pair: (
                pair[1].kind,
                -len(grouped[pair[0]]),
                -max(c.confidence for c in grouped[pair[0]]),
                key_order[pair[0]],
            ),
        )
        return canonical_key

    merged_canonical_keys: set[str] = set()
    inferred_gender: dict[str, str] = {}

    def _infer_genders(parsed_map: dict[str, _ParsedPersonKey]) -> None:
        first_surnames: dict[str, set[str]] = {}
        surnames: set[str] = set()
        for parsed in parsed_map.values():
            if parsed.first is not None:
                first_surnames.setdefault(parsed.first, set()).add(parsed.surname)
                surnames.add(parsed.surname)
            elif parsed.kind == 2 and parsed.title not in _FIRST_NAME_TITLES:
                surnames.add(parsed.surname)
        for key, parsed in parsed_map.items():
            if key in inferred_gender:
                continue
            title_g = _title_gender(parsed.title)
            if title_g is not None:
                inferred_gender[key] = title_g
                continue
            found_genders: set[str] = set()
            for candidate in grouped[key]:
                note_g = _note_gender(candidate.note)
                if note_g is not None:
                    found_genders.add(note_g)
            if cf_genders:
                lookup_keys = {key, *(glossary_key(c.source_text) for c in grouped[key])}
                if (
                    parsed.first is not None
                    and len(first_surnames.get(parsed.first, ())) == 1
                    and parsed.first not in surnames
                ):
                    lookup_keys.add(parsed.first)
                for lookup in lookup_keys:
                    found_genders.update(cf_genders.get(lookup, ()))
            if len(found_genders) == 1:
                inferred_gender[key] = next(iter(found_genders))

    def _merge_exact_first_surname(
        entries: Sequence[tuple[str, _ParsedPersonKey]],
    ) -> None:
        by_first_in_family: dict[str, list[tuple[str, _ParsedPersonKey]]] = {}
        for key, parsed in entries:
            if parsed.first is not None:
                by_first_in_family.setdefault(parsed.first, []).append((key, parsed))
        for same_person in by_first_in_family.values():
            if len(same_person) < 2:
                continue
            genders = {
                g
                for k, p in same_person
                if (g := inferred_gender.get(k) or _title_gender(p.title)) is not None
            }
            if len(genders) > 1:
                continue
            if not _can_merge_decisions([k for k, _ in same_person], decided):
                continue
            canonical_key = _pick_canonical(same_person)
            _absorb_alias_keys(
                canonical_key,
                [k for k, _ in same_person if k != canonical_key],
                grouped,
                decided,
                merged_canonical_keys,
            )
            if len(genders) == 1:
                inferred_gender[canonical_key] = next(iter(genders))

    # Pass 1: Surname-based merging (single first name per surname, or exact (first, surname) pairs).
    parsed_map = _collect_parsed()
    _infer_genders(parsed_map)
    by_surname: dict[str, list[tuple[str, _ParsedPersonKey]]] = {}
    for key, parsed in parsed_map.items():
        by_surname.setdefault(parsed.surname, []).append((key, parsed))

    for entries in by_surname.values():
        if len(entries) < 2:
            continue
        first_names = {parsed.first for _, parsed in entries if parsed.first is not None}
        if len(first_names) <= 1:
            entry_genders = {
                g
                for k, p in entries
                if (g := inferred_gender.get(k) or _title_gender(p.title)) is not None
            }
            full_entries = [(k, p) for k, p in entries if p.first is not None]
            full_genders = {
                g
                for k, p in full_entries
                if (g := inferred_gender.get(k) or _title_gender(p.title)) is not None
            }
            has_gendered_title_last = any(
                p.kind == 2 and _title_gender(p.title) is not None
                for _, p in entries
            )
            if len(entry_genders) > 1 or (
                full_entries and has_gendered_title_last and not full_genders
            ):
                _merge_exact_first_surname(entries)
                continue
            if not _can_merge_decisions([k for k, _ in entries], decided):
                _merge_exact_first_surname(entries)
                continue
            canonical_key = _pick_canonical(entries)
            _absorb_alias_keys(
                canonical_key,
                [k for k, _ in entries if k != canonical_key],
                grouped,
                decided,
                merged_canonical_keys,
            )
            if len(entry_genders) == 1:
                inferred_gender[canonical_key] = next(iter(entry_genders))
        else:
            # Multi-first-name surname (e.g. Harry/James Potter, Vernon/Petunia Dursley):
            # merge exact (first, surname) variants like "Professor Severus Snape" + "Severus Snape".
            _merge_exact_first_surname(entries)

    # Pass 2: Atomic unique first-name aliases (`Neville` -> `Neville Longbottom`,
    # `Uncle Vernon` -> `Vernon Dursley`, `Aunt Petunia` -> `Petunia Dursley`).
    # Surname titles (`Mr`, `Mrs`, `Professor`, etc.) are NEVER treated as `Title First`.
    parsed_map = _collect_parsed()
    multi_by_first: dict[str, list[tuple[str, _ParsedPersonKey]]] = {}
    all_surnames: set[str] = set()
    for key, parsed in parsed_map.items():
        if parsed.first is not None:
            multi_by_first.setdefault(parsed.first, []).append((key, parsed))
            all_surnames.add(parsed.surname)
        elif parsed.kind == 2 and parsed.title not in _FIRST_NAME_TITLES:
            all_surnames.add(parsed.surname)

    pass2_candidates_by_target: dict[str, list[tuple[str, _ParsedPersonKey]]] = {}
    for key, parsed in parsed_map.items():
        if parsed.kind == 3:
            pass
        elif parsed.kind == 2 and parsed.title in _FIRST_NAME_TITLES:
            pass
        else:
            continue
        token = parsed.surname
        if token in all_surnames:
            continue
        targets = multi_by_first.get(token, ())
        if len(targets) != 1:
            continue
        target_key, _ = targets[0]
        if target_key == key:
            continue
        pass2_candidates_by_target.setdefault(target_key, []).append((key, parsed))

    for target_key, alias_entries in pass2_candidates_by_target.items():
        if target_key not in grouped:
            continue
        target_parsed = parsed_map[target_key]
        # Protect legacy DBs where a manual TermConcept exists only on a first-name alias
        # (absorbing it into an undecided `First Last` would overwrite `source_text` with the short alias).
        if not decided.get(target_key) and any(decided.get(k) for k, _ in alias_entries):
            continue
        genders = {
            g
            for g in (
                inferred_gender.get(target_key),
                _title_gender(target_parsed.title),
                *(inferred_gender.get(k) for k, _ in alias_entries),
                *(_title_gender(p.title) for _, p in alias_entries),
            )
            if g is not None
        }
        if len(genders) > 1:
            continue
        alias_keys = [k for k, _ in alias_entries]
        if not _can_merge_decisions([target_key, *alias_keys], decided):
            continue
        _absorb_alias_keys(target_key, alias_keys, grouped, decided, merged_canonical_keys)
        if len(genders) == 1:
            inferred_gender[target_key] = next(iter(genders))

    # Pass 3: Atomic gender-disambiguated `Title Last` for surnames with >= 1 `First Last`
    # (e.g. `Mrs Smith` -> `Jane Smith`, or `Mrs Dursley` -> `Petunia Dursley` when `Mr Dursley`
    # blocked Pass 1 or gender was resolved in Pass 2), ONLY when every `First Last` of that
    # surname has a known gender and exactly one matches the title's gender.
    parsed_map = _collect_parsed()
    _infer_genders(parsed_map)

    by_surname = {}
    for key, parsed in parsed_map.items():
        by_surname.setdefault(parsed.surname, []).append((key, parsed))

    for entries in by_surname.values():
        full_entries = [(k, p) for k, p in entries if p.first is not None]
        if not full_entries:
            continue
        if any(inferred_gender.get(k) is None for k, _ in full_entries):
            continue
        by_gender: dict[str, list[str]] = {}
        for k, _ in full_entries:
            by_gender.setdefault(inferred_gender[k], []).append(k)
        pass3_candidates_by_target: dict[str, list[str]] = {}
        for key, parsed in entries:
            if key not in grouped or parsed.kind != 2 or parsed.title in _FIRST_NAME_TITLES:
                continue
            g = _title_gender(parsed.title)
            if g is None:
                continue
            gender_targets = by_gender.get(g, ())
            if len(gender_targets) != 1:
                continue
            pass3_candidates_by_target.setdefault(gender_targets[0], []).append(key)
        for target_key, alias_keys in pass3_candidates_by_target.items():
            # Protect legacy DBs where a manual TermConcept exists only on `Title Last`
            # (absorbing it into an undecided `First Last` would overwrite canonical `source_text` with `Title Last`).
            if not decided.get(target_key) and any(decided.get(k) for k in alias_keys):
                continue
            if not _can_merge_decisions([target_key, *alias_keys], decided):
                continue
            _absorb_alias_keys(target_key, alias_keys, grouped, decided, merged_canonical_keys)

    return merged_canonical_keys


def _singular_candidates(key: str) -> tuple[str, ...]:
    """Candidate singular glossary keys for a plural English key."""
    tokens = key.split()
    if not tokens:
        return ()
    last = tokens[-1]
    if len(last) < 4 or last in _NON_EQUIVALENT_PLURALS:
        return ()
    if not last.isascii() or not last.isalpha():
        return ()
    prefix = " ".join(tokens[:-1])

    def _join(stem: str) -> str:
        return f"{prefix} {stem}" if prefix else stem

    candidates: list[str] = []
    if last.endswith("ies") and len(last) > 4:
        candidates.append(_join(last[:-3] + "y"))
    if last.endswith("oes") and len(last) > 4:
        candidates.append(_join(last[:-2]))
    if last.endswith(("shes", "ches", "xes", "zes", "sses")) and len(last) > 4:
        candidates.append(_join(last[:-2]))
    if last.endswith("ves") and len(last) > 4:
        candidates.append(_join(last[:-3] + "f"))
        candidates.append(_join(last[:-3] + "fe"))
    if last.endswith("s") and not last.endswith(("ss", "us", "is", "as", "os")):
        candidates.append(_join(last[:-1]))
    return tuple(dict.fromkeys(candidates))


def _merge_singular_plural_groups(
    grouped: dict[str, list[GlossaryCandidate]],
    decided: dict[str, list[TermConcept]],
) -> set[str]:
    """Safely merge plural TERM/FICTIONAL_CONCEPT/ORGANIZATION groups into their singular counterpart."""
    merged_canonical_keys: set[str] = set()
    for plural_key in list(grouped):
        if plural_key not in grouped:
            continue
        plural_type = _group_concept_type(
            grouped[plural_key], decided.get(plural_key, ())
        )
        if plural_type not in _SINGULAR_PLURAL_MERGE_TYPES:
            continue
        singular_key = next(
            (
                candidate
                for candidate in _singular_candidates(plural_key)
                if candidate != plural_key and candidate in grouped
            ),
            None,
        )
        if singular_key is None:
            continue
        singular_type = _group_concept_type(
            grouped[singular_key], decided.get(singular_key, ())
        )
        if singular_type not in _SINGULAR_PLURAL_MERGE_TYPES:
            continue
        # Protect legacy DBs where a manual TermConcept exists only on the plural key:
        # absorbing it into an undecided singular group would diverge canonical_source_text.
        if not decided.get(singular_key) and decided.get(plural_key):
            continue
        if not _can_merge_decisions([singular_key, plural_key], decided):
            continue
        _absorb_alias_keys(
            singular_key,
            [plural_key],
            grouped,
            decided,
            merged_canonical_keys,
        )
    return merged_canonical_keys


def glossary_snapshot(
    review: GlossaryReview,
    *,
    language: str,
    promote_exempt: bool = True,
) -> GlossarySnapshot:
    """Glossary snapshot used for executing a processing run (PRD § 11, § 13).

    Decisions are conveyed to the model by status: user decisions as `approved` (accepted
    or edited) and `locked` — mandatory translation directives; skipped items (`suggested`) —
    optional hints. Key entities exempted from manual review by `NameTranslationPolicy`
    (`is_auto_mandatory`) are promoted to `approved` while keeping their `note` with
    `note_verified=False` when `promote_exempt` is enabled so their canonical translation
    and model guidance remain available without propagating unreviewed model notes into
    `glossary_context_constraints`. Remaining items without a decision enter the
    snapshot as hints with the model's suggested translation.
    """
    return GlossarySnapshot(
        entries=tuple(
            entry
            for item in review.items
            if (
                entry := _snapshot_entry(
                    item, language=language, promote_exempt=promote_exempt
                )
            )
            is not None
        )
    )


def candidates_with_decisions(
    candidates: Iterable[GlossaryCandidate],
    decisions: Iterable[TermConcept],
    *,
    language: str,
    decided_only: Iterable[GlossaryCandidate] = (),
) -> tuple[GlossaryCandidate, ...]:
    """Candidates from prior chapters where user decisions override model suggestions.

    Subsequent chapter analysis repeats accumulated book decisions verbatim, so user
    choices are required: otherwise the chapter receives and repeats model suggestions
    the user already corrected (PRD § 11). Decisions match candidates by `glossary_key`
    and override translation, type, and note; skipped items are not user decisions and retain
    model suggestions. Decided candidates come first so context limits do not prune them.

    `decided_only` denotes candidates included only if accompanied by a user decision:
    during re-analysis, these are candidates from the current and subsequent chapters. User
    decisions govern the whole book, whereas subsequent chapter model suggestions offer
    nothing to the current chapter.

    Each candidate's note is sanitized of phrases mentioning model suggestions rejected
    by the user on other concepts: 'post at the entrance to Duskmere' when 'Duskmere' was
    chosen over 'Duskmeer'. Rejected suggestions are detected across all provided book
    candidates — identical to the processing context rule (`note_respecting_glossary`).
    """
    decided: dict[str, list[TermConcept]] = {}
    for concept in decisions:
        decided.setdefault(glossary_key(concept.canonical_source_text), []).append(concept)
    with_decision: list[GlossaryCandidate] = []
    without_decision: list[GlossaryCandidate] = []
    user_decisions: dict[str, GlossarySnapshotEntry] = {}
    marked = [
        *((candidate, False) for candidate in candidates),
        *((candidate, True) for candidate in decided_only),
    ]
    for candidate, needs_decision in marked:
        decision, _ = _chosen_decision(
            decided.get(glossary_key(candidate.source_text), ()),
            shown=candidate.source_text.strip(),
        )
        variant = decision.variant_for(language) if decision is not None else None
        if decision is None or variant is None or not decision.status.is_user_decision:
            if not needs_decision:
                without_decision.append(candidate)
            continue
        decided_candidate = replace(
            candidate,
            type=decision.type,
            suggested_translation=variant.text,
            note=decision.note,
        )
        with_decision.append(decided_candidate)
        user_decisions.setdefault(
            glossary_key(candidate.source_text),
            GlossarySnapshotEntry(
                source_text=decided_candidate.source_text,
                translation=variant.text,
                type=decision.type,
                status=decision.status,
                note=decision.note,
            ),
        )
    book_candidates = [candidate for candidate, _ in marked]
    return tuple(
        replace(
            candidate,
            note=note_respecting_glossary(
                candidate,
                decisions=tuple(user_decisions.values()),
                chapter_candidates=book_candidates,
            ),
        )
        for candidate in (*with_decision, *without_decision)
    )


def _person_token_spans_in_text(
    token: str,
    text: str,
    *,
    pattern: re.Pattern[str] | None = None,
    guard_sentence_start: bool | None = None,
) -> list[tuple[int, int]]:
    """Case-sensitive occurrences of a single-word PERSON token in `text`."""
    cleaned = token.strip()
    if not cleaned:
        return []
    compiled = (
        pattern
        if pattern is not None
        else re.compile(rf"(?<![A-Za-z’']){re.escape(cleaned)}(?![A-Za-z’'])")
    )
    check_start = (
        cleaned.casefold() in _COMMON_ENGLISH_SURNAME_WORDS
        if guard_sentence_start is None
        else guard_sentence_start
    )
    spans: list[tuple[int, int]] = []
    for match in compiled.finditer(text):
        if check_start:
            prefix = text[: match.start()]
            if (
                _SENTENCE_START_BEFORE_TOKEN_RE.search(prefix) is not None
                and _ABBREV_TITLE_BEFORE_TOKEN_RE.search(prefix) is None
            ):
                continue
        spans.append((match.start(), match.end()))
    return spans


def _count_person_token_mentions(token: str, block_texts: Iterable[str]) -> int:
    """Count case-sensitive occurrences of a single-word PERSON token across blocks.

    For tokens in `_COMMON_ENGLISH_SURNAME_WORDS` (e.g. `Black`, `Green`, `Wood`),
    occurrences at sentence start are ignored so common capitalized words do not inflate counts.
    """
    cleaned = token.strip()
    if not cleaned:
        return 0
    pattern = re.compile(rf"(?<![A-Za-z’']){re.escape(cleaned)}(?![A-Za-z’'])")
    guard_sentence_start = cleaned.casefold() in _COMMON_ENGLISH_SURNAME_WORDS
    return sum(
        len(
            _person_token_spans_in_text(
                cleaned,
                text,
                pattern=pattern,
                guard_sentence_start=guard_sentence_start,
            )
        )
        for text in block_texts
    )


def _spelling_raw_pattern(spelling: str) -> re.Pattern[str] | None:
    parts = spelling.strip().split()
    if not parts:
        return None
    regex_parts: list[str] = []
    for part in parts:
        stripped_dot = part.rstrip(".")
        if stripped_dot.casefold() in _DOT_TITLE_WORDS:
            regex_parts.append(re.escape(stripped_dot) + r"\.?")
        else:
            escaped = re.escape(part).replace(r"\'", "['’]").replace("’", "['’]")
            regex_parts.append(escaped)
    return re.compile(r"(?<!\w)" + r"\s+".join(regex_parts) + r"(?!\w)", re.IGNORECASE)


def _count_mentions_with_person_tokens(
    spellings: Sequence[str],
    extra_person_tokens: Sequence[str],
    block_texts: Sequence[str],
) -> int:
    """Non-overlapping count of spellings plus case-sensitive unique PERSON tokens."""
    spelling_patterns = tuple(
        pattern
        for spelling in spellings
        if (pattern := _spelling_raw_pattern(spelling)) is not None
    )
    token_specs = tuple(
        (
            token,
            re.compile(rf"(?<![A-Za-z’']){re.escape(token)}(?![A-Za-z’'])"),
            token.casefold() in _COMMON_ENGLISH_SURNAME_WORDS,
        )
        for token in extra_person_tokens
        if token.strip()
    )
    total = 0
    for text in block_texts:
        spans: list[tuple[int, int]] = []
        for pattern in spelling_patterns:
            for match in pattern.finditer(text):
                spans.append((match.start(), match.end()))
        for token, pattern, guard_start in token_specs:
            spans.extend(
                _person_token_spans_in_text(
                    token,
                    text,
                    pattern=pattern,
                    guard_sentence_start=guard_start,
                )
            )
        spans.sort(key=lambda span: (span[0], -(span[1] - span[0])))
        end = -1
        for start, stop in spans:
            if start >= end:
                total += 1
                end = stop
    return total


def _surface_token_for_key(spellings: Sequence[str], target_key: str) -> str:
    """Recover preferred case-sensitive surface spelling for a normalized PERSON token."""
    fallback: str | None = None
    for spelling in spellings:
        for word in _SURFACE_WORD_RE.findall(spelling):
            if glossary_key(word) != target_key:
                continue
            if word[:1].isupper() and not word.isupper():
                return word
            if fallback is None:
                fallback = word
    if fallback is not None and not fallback.isupper() and not fallback.islower():
        return fallback
    return target_key.capitalize()


def _unique_person_extra_tokens(
    grouped: dict[str, list[GlossaryCandidate]],
    decided: dict[str, list[TermConcept]],
) -> dict[str, tuple[str, ...]]:
    """Map multi-word PERSON group keys to unique single-word first/surname surface tokens."""
    person_keys = [
        key
        for key, group in grouped.items()
        if _group_concept_type(group, decided.get(key, ())) is ConceptType.PERSON
    ]
    token_groups: dict[str, set[str]] = {}
    for key in person_keys:
        tokens_in_group: set[str] = set()
        for candidate in grouped[key]:
            for raw_word in _SURFACE_WORD_RE.findall(candidate.source_text):
                tok = glossary_key(raw_word)
                if (
                    len(tok) >= 3
                    and not tok.endswith("'s")
                    and tok not in _PERSON_TITLES
                    and tok not in _PERSON_NAME_STOPWORDS
                ):
                    tokens_in_group.add(tok)
        for tok in tokens_in_group:
            token_groups.setdefault(tok, set()).add(key)

    result: dict[str, tuple[str, ...]] = {}
    for key in person_keys:
        parsed = _parse_person_key(key)
        if parsed is None or parsed.kind not in {0, 1, 2}:
            continue
        group = grouped[key]
        existing_spelling_keys = {glossary_key(c.source_text) for c in group}
        preferred_spellings = spellings_by_preference(
            (c.source_text, c.confidence) for c in group
        )
        candidate_tokens = [
            tok
            for tok in (parsed.first, parsed.surname)
            if tok is not None
            and len(tok) >= 3
            and tok not in _PERSON_TITLES
            and tok not in _PERSON_NAME_STOPWORDS
            and tok not in existing_spelling_keys
            and token_groups.get(tok) == {key}
        ]
        if candidate_tokens:
            result[key] = tuple(
                _surface_token_for_key(preferred_spellings, tok)
                for tok in dict.fromkeys(candidate_tokens)
            )
    return result


_CLAUSE_QUOTES = str.maketrans(dict.fromkeys("«»„“”‟‹›‘’'", '"'))


def _address_clause_key(clause: str) -> str:
    folded = " ".join(clause.casefold().translate(_CLAUSE_QUOTES).split())
    start, end = 0, len(folded)
    while start < end and (folded[start] == " " or category(folded[start]).startswith("P")):
        start += 1
    while end > start and (folded[end - 1] == " " or category(folded[end - 1]).startswith("P")):
        end -= 1
    return folded[start:end]


def _review_item(
    group: Sequence[GlossaryCandidate],
    *,
    decisions: Sequence[TermConcept],
    confidence_threshold: float,
    count_mentions: Callable[[Sequence[str]], int] | None,
    min_mentions: int,
    min_chapters: int,
    total_chapters: int | None = None,
    name_translation_policy: NameTranslationPolicy | None = None,
    conditions_id: str | None = None,
    canonical_key: str | None = None,
    merge_kind: str | None = None,
    extra_person_tokens: Sequence[str] = (),
    doc_block_texts: Sequence[str] | None = None,
) -> GlossaryReviewItem:
    """Review item constructed from mentions of a source text across chapters.

    The suggested translation is taken from the highest-confidence chapter, and review
    signals are aggregated: model flag from any chapter, type, and translation conflicts
    are evaluated alongside mention frequency. Stored candidates from multiple chapters
    are unified here.
    """
    primary_group = (
        [c for c in group if glossary_key(c.source_text) == canonical_key]
        if canonical_key is not None
        else list(group)
    )
    if not primary_group:
        primary_group = list(group)
    leading = max(primary_group, key=lambda candidate: candidate.confidence)
    candidates_with_translation = [
        candidate
        for candidate in primary_group
        if candidate.suggested_translation and candidate.suggested_translation.strip()
    ]
    if not candidates_with_translation and primary_group is not group:
        candidates_with_translation = [
            candidate
            for candidate in group
            if candidate.suggested_translation and candidate.suggested_translation.strip()
        ]
    if candidates_with_translation:
        translation_counts = Counter(
            _comparable_translation(candidate.suggested_translation)
            for candidate in candidates_with_translation
        )
        best_candidate = max(
            enumerate(candidates_with_translation),
            key=lambda pair: (
                translation_counts[_comparable_translation(pair[1].suggested_translation)],
                pair[1].confidence,
                -pair[0],
            ),
        )[1]
    else:
        best_candidate = leading
    if canonical_key is not None:
        primary_spellings = spellings_by_preference(
            (candidate.source_text, candidate.confidence) for candidate in primary_group
        )
        other_candidates = [
            candidate for candidate in group if glossary_key(candidate.source_text) != canonical_key
        ]
        other_spellings = spellings_by_preference(
            (candidate.source_text, candidate.confidence) for candidate in other_candidates
        )
        spellings = tuple(dict.fromkeys((*primary_spellings, *other_spellings)))
    else:
        spellings = spellings_by_preference(
            (candidate.source_text, candidate.confidence) for candidate in group
        )
    effective_min_chapters = (
        min(min_chapters, max(1, total_chapters // 2))
        if total_chapters is not None
        else min_chapters
    )
    decision, superseded = _chosen_decision(decisions, shown=spellings[0])
    concept_type = next(
        (
            candidate.type
            for candidate in group
            if candidate.type.always_requires_review
        ),
        leading.type,
    )
    effective_type = decision.type if decision is not None else concept_type
    if count_mentions is None:
        mention_count = 0
    else:
        mention_count = count_mentions(spellings)
        if (
            extra_person_tokens
            and doc_block_texts is not None
            and effective_type is ConceptType.PERSON
        ):
            mention_count = max(
                mention_count,
                _count_mentions_with_person_tokens(
                    spellings, extra_person_tokens, doc_block_texts
                ),
            )
    chapter_count = len({candidate.analysis_id for candidate in group})
    is_frequent = count_mentions is None or (
        mention_count >= min_mentions
        or chapter_count >= effective_min_chapters
    )
    model_flagged = any(candidate.model_flagged_review for candidate in group)
    observations = tuple(
        observation
        for candidate in group
        if candidate.name_translation_evidence is not None
        for observation in candidate.name_translation_evidence.observations
    )
    if name_translation_policy is None:
        confidence = leading.confidence
        conflict = _group_translations_conflict(
            group,
            primary_group=primary_group,
            canonical_key=canonical_key,
            merge_kind=merge_kind,
        )
        eligible = False
    else:
        confidence = min(candidate.confidence for candidate in group)
        if observations:
            confidence = min(confidence, *(item.confidence for item in observations))
        observation_proposals = tuple(
            (candidate.source_text, observation.suggested_translation)
            for candidate in group
            if candidate.name_translation_evidence is not None
            for observation in candidate.name_translation_evidence.observations
        )
        conflict = _group_translations_conflict(
            group,
            primary_group=primary_group,
            canonical_key=canonical_key,
            merge_kind=merge_kind,
            extra_proposals=observation_proposals,
        )
        model_flagged = model_flagged or any(
            item.model_flagged_review
            or (item.assessment is not None and bool(item.assessment.review_reasons))
            for item in observations
        )
        eligible = (
            conditions_id is not None
            and all(
                candidate.name_translation_evidence is not None
                and candidate.name_translation_evidence.supports(
                    name_translation_policy, conditions_id
                )
                for candidate in group
            )
            and not conflict
            and not model_flagged
            and confidence >= confidence_threshold
        )
    suggested_note = next(
        (
            cleaned
            for candidate in sorted(
                group, key=lambda candidate: candidate.confidence, reverse=True
            )
            if (cleaned := sanitize_glossary_note(candidate.note))
        ),
        "",
    )
    known_clauses = {_address_clause_key(clause) for clause in address_note_clauses(suggested_note)}
    for candidate in group:
        for clause in address_note_clauses(sanitize_glossary_note(candidate.note)):
            key = _address_clause_key(clause)
            if key in known_clauses:
                continue
            known_clauses.add(key)
            if not suggested_note.endswith((".", ";", "!", "?")):
                suggested_note += "."
            joined = f"{suggested_note} {clause}"
            parsed = tuple(address_note_clauses(joined))
            suggested_note = joined if parsed and parsed[-1] == clause else f"{suggested_note}\n{clause}"
    return GlossaryReviewItem(
        concept_id=decision.id if decision is not None else leading.id,
        source_text=spellings[0],
        type=concept_type,
        suggested_translation=best_candidate.suggested_translation,
        confidence=confidence,
        model_flagged_review=model_flagged,
        has_translation_conflict=conflict,
        is_frequent=is_frequent,
        mention_count=mention_count,
        chapter_count=chapter_count,
        requires_review=compute_requires_review(
            type=concept_type,
            confidence=confidence,
            model_flagged_review=model_flagged,
            confidence_threshold=confidence_threshold,
            has_translation_conflict=conflict,
            is_frequent=is_frequent,
            exempt_type_review=eligible,
        ),
        decision=decision,
        suggested_note=suggested_note,
        spellings=spellings,
        superseded_decisions=superseded,
        exempt_type_review=eligible,
    )


#: Priority order for resolving active decisions among multiple spellings of an item:
#: locked > approved > suggested.
_DECISION_PRIORITY: dict[TermStatus, int] = {
    TermStatus.LOCKED: 0,
    TermStatus.APPROVED: 1,
    TermStatus.SUGGESTED: 2,
}


def _chosen_decision(
    decisions: Sequence[TermConcept], *, shown: str
) -> tuple[TermConcept | None, tuple[TermConcept, ...]]:
    """Active item decision and superseded decisions from other spellings.

    Each item has a single decision; multiple decisions per key linger from older
    glossaries before spellings were unified. Decisions do not record timestamps,
    so 'latest' cannot be determined: strongest status wins, then matching the displayed
    spelling, then first stored. Divergence from other decisions is exposed
    via `has_decision_conflict`.
    """
    if not decisions:
        return None, ()
    ordered = sorted(
        enumerate(decisions),
        key=lambda pair: (
            _DECISION_PRIORITY[pair[1].status],
            pair[1].canonical_source_text.strip() != shown,
            pair[0],
        ),
    )
    chosen = ordered[0][1]
    return chosen, tuple(concept for _, concept in ordered[1:])


def _decision_signature(concept: TermConcept) -> tuple[object, ...]:
    """Attributes distinguishing decisions for the user: status, type, note, IPA, translation."""
    return (
        concept.status,
        concept.type,
        concept.note.strip(),
        concept.pronunciation_ipa,
        tuple(
            sorted(
                (variant.language, variant.text.strip(), variant.status)
                for variant in concept.variants
            )
        ),
    )


def _display_order(item: GlossaryReviewItem) -> tuple[bool, bool, bool, int, str]:
    """Review display order (PRD § 12).

    Items awaiting decision come first, then remaining items requiring review, then
    optional hints; grouped internally by concept type and source text.
    """
    return (
        not item.awaits_decision,
        not item.requires_review,
        not item.model_doubts,
        REVIEW_TYPE_ORDER.index(item.concept_type),
        item.source_text.casefold(),
    )


def _translation_words(text: str) -> list[str]:
    return _TRANSLATION_WORD_RE.findall(_comparable_translation(text))


def _translation_surname(text: str) -> str:
    words = _translation_words(text)
    return words[-1] if words else ""


def _translation_first_name(text: str) -> str:
    words = _translation_words(text)
    if not words:
        return ""
    if len(words) >= 2 and words[0] in _RUSSIAN_PERSON_TITLES:
        return words[1]
    return words[0]


_RUSSIAN_PERSON_TITLES: frozenset[str] = frozenset(
    {
        "мистер",
        "миссис",
        "мисс",
        "профессор",
        "доктор",
        "сэр",
        "леди",
        "лорд",
        "дядя",
        "тётя",
        "тетя",
        "мадам",
        "мастер",
        "капитан",
        "король",
        "королева",
        "принц",
        "принцесса",
    }
)


def _is_first_name_alias_source(source_text: str, canonical_parsed: _ParsedPersonKey | None) -> bool:
    if canonical_parsed is None or canonical_parsed.first is None:
        return False
    parsed = _parse_person_key(glossary_key(source_text))
    if parsed is None or parsed.first is not None:
        return False
    return (
        parsed.surname == canonical_parsed.first
        and parsed.surname != canonical_parsed.surname
    )


def _group_translations_conflict(
    group: Sequence[GlossaryCandidate],
    *,
    primary_group: Sequence[GlossaryCandidate],
    canonical_key: str | None = None,
    merge_kind: str | None = None,
    extra_proposals: Sequence[tuple[str, str]] = (),
) -> bool:
    if canonical_key is None:
        proposals = [candidate.suggested_translation for candidate in group]
        proposals.extend(proposal for _, proposal in extra_proposals)
        return translations_conflict(proposals)
    if merge_kind == "singular_plural":
        proposals_by_key: dict[str, list[str]] = {}
        for candidate in group:
            proposals_by_key.setdefault(glossary_key(candidate.source_text), []).append(
                candidate.suggested_translation
            )
        for source_text, proposal in extra_proposals:
            proposals_by_key.setdefault(glossary_key(source_text), []).append(proposal)
        return any(
            translations_conflict(proposals) for proposals in proposals_by_key.values()
        )
    if translations_conflict(candidate.suggested_translation for candidate in primary_group):
        return True
    canonical_parsed = _parse_person_key(canonical_key)
    primary_surnames = {
        surname
        for candidate in primary_group
        if (surname := _translation_surname(candidate.suggested_translation))
    }
    primary_firsts = {
        first
        for candidate in primary_group
        if (first := _translation_first_name(candidate.suggested_translation))
    }
    surnames = set(primary_surnames)
    firsts = set(primary_firsts)
    items: list[tuple[str, str]] = [
        (candidate.source_text, candidate.suggested_translation) for candidate in group
    ]
    items.extend(extra_proposals)
    for source_text, proposal in items:
        if _is_first_name_alias_source(source_text, canonical_parsed):
            alias_first = _translation_surname(proposal)
            if alias_first:
                firsts.add(alias_first)
        else:
            surname = _translation_surname(proposal)
            if surname:
                surnames.add(surname)
            parsed_source = _parse_person_key(glossary_key(source_text))
            if parsed_source is not None and parsed_source.first is not None:
                first = _translation_first_name(proposal)
                if first:
                    firsts.add(first)
    return len(surnames) > 1 or (bool(primary_firsts) and len(firsts) > 1)


def _snapshot_aliases(item: GlossaryReviewItem, *, source_text: str) -> tuple[str, ...]:
    """Distinct alias spellings of `item` excluding `source_text`, preserving order."""
    source_clean = source_text.strip()
    source_key = glossary_key(source_clean)
    aliases: list[str] = []
    seen_keys: set[str] = {source_key}
    for spelling in item.spellings:
        cleaned = spelling.strip()
        if not cleaned or cleaned == source_clean:
            continue
        key = glossary_key(cleaned)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        aliases.append(cleaned)
    return tuple(aliases)


def _snapshot_entry(
    item: GlossaryReviewItem, *, language: str, promote_exempt: bool = True
) -> GlossarySnapshotEntry | None:
    """Snapshot entry for a single item, or `None` if there is nothing to enforce on the model."""
    if item.decision is None:
        aliases = _snapshot_aliases(item, source_text=item.source_text)
        if promote_exempt and item.is_auto_mandatory:
            return GlossarySnapshotEntry(
                source_text=item.source_text,
                translation=item.suggested_translation,
                type=item.type,
                status=TermStatus.APPROVED,
                note=item.note,
                aliases=aliases,
                note_verified=False,
            )
        return GlossarySnapshotEntry(
            source_text=item.source_text,
            translation=item.suggested_translation,
            type=item.type,
            status=TermStatus.SUGGESTED,
            note=item.note,
            aliases=aliases,
        )
    variant = item.decision.variant_for(language)
    if variant is None:
        return None
    canonical = item.decision.canonical_source_text
    return GlossarySnapshotEntry(
        source_text=canonical,
        translation=variant.text,
        type=item.decision.type,
        status=item.decision.status,
        note=item.note,
        aliases=_snapshot_aliases(item, source_text=canonical),
        pronunciation_ipa=(
            item.decision.pronunciation_ipa
            if item.decision.status.is_user_decision
            else None
        ),
    )


__all__ = [
    "REVIEW_TYPE_ORDER",
    "GlossaryNotFoundError",
    "GlossaryReview",
    "GlossaryReviewError",
    "GlossaryReviewIncompleteError",
    "GlossaryReviewItem",
    "build_glossary_review",
    "candidates_with_decisions",
    "glossary_snapshot",
]
