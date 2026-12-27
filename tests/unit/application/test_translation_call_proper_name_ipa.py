"""Unit tests for glossary-backed proper-name IPA filters in TranslationCall."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from linguary.adapters.pronunciation.source import IpaDictPronunciationSource
from linguary.application.block_processing import (
    TranslationCall,
    _glossary_proper_name_filters,
)
from linguary.application.context_builder import TranslationContext
from linguary.application.llm_dto import (
    BlockResultResponse,
    PronunciationAnchorResponse,
    PronunciationCandidateResponse,
    PronunciationContextResponse,
    TranslationResultResponse,
)
from linguary.application.ports.llm import LLMRequest, LLMResponse, LLMResponseKind
from linguary.application.ports.pronunciation import SourceEntry, SourceLookupResult
from linguary.application.retry_policy import ResultExpectation, RetryPolicy
from linguary.application.validators import TranslationResultValidator
from linguary.domain import (
    BlockTreatment,
    BlockType,
    ConceptType,
    DocumentBlock,
    GlossarySnapshot,
    GlossarySnapshotEntry,
    LLMCallStage,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    SourceReference,
    TermStatus,
    TranslationUnit,
    TranslationUnitItem,
)
from linguary.domain.pronunciation import PronunciationEvidence


def _entry(
    source_text: str,
    concept_type: ConceptType,
    *,
    translation: str = "перевод",
    status: TermStatus = TermStatus.APPROVED,
    aliases: tuple[str, ...] = (),
) -> GlossarySnapshotEntry:
    return GlossarySnapshotEntry(
        source_text=source_text,
        translation=translation,
        type=concept_type,
        status=status,
        aliases=aliases,
    )


def _lexicon_entry(form: str, ipa: str, variant: str = "uk") -> SourceEntry:
    sha = "a" * 40
    filename = "en_UK.txt" if variant == "uk" else "en_US.txt"
    license_id = "GPL-3.0" if variant == "uk" else "MIT"
    return SourceEntry(
        form=form,
        ipa=ipa,
        variant=variant,  # type: ignore[arg-type]
        sense=None,
        grammatical_form=None,
        evidence=PronunciationEvidence(
            source_id="ipa-dict",
            source_version=f"ipa-dict@{sha}:parser-1",
            entry_id=f"{filename}:1:{form}",
            sense_id=None,
            part_of_speech=None,
            dictionary_form=form,
            dictionary_ipa=ipa,
            attribution="IPA-Dict",
            kind="lexicon_form",
            license_id=license_id,
            source_uri=f"https://raw.githubusercontent.com/open-dict-data/ipa-dict/{sha}/data/{filename}",
        ),
    )


class _MappingLexiconSource:
    configured = True

    def __init__(self, entries: tuple[SourceEntry, ...]) -> None:
        self._entries = entries

    async def lookup(self, form: str, variant: str) -> SourceLookupResult:
        matches = tuple(
            item for item in self._entries if item.form == form and item.variant == variant
        )
        return SourceLookupResult.found(matches) if matches else SourceLookupResult.missing()


class _StubLLMClient:
    def __init__(self, payload: TranslationResultResponse) -> None:
        self._payload = payload

    async def generate(self, request: LLMRequest) -> LLMResponse[TranslationResultResponse]:
        return LLMResponse(payload=self._payload, provider="stub", model="stub-model")


class _StubUnitOfWork:
    def __init__(self, active_run: ProcessingRun | None = None) -> None:
        self._active_run = active_run
        self._work = SimpleNamespace(
            get_binding=lambda _kind, _key: None,
        )
        self._results = SimpleNamespace(
            get=lambda _run_id, _block_id: None,
        )
        self._runs = SimpleNamespace(
            active_for_book=lambda _book_id: self._active_run,
        )

    @contextmanager
    def transaction(self):
        yield SimpleNamespace(
            work=self._work,
            results=self._results,
            runs=self._runs,
        )


def _make_validator() -> TranslationResultValidator:
    return TranslationResultValidator(
        target_language_min_share=0.6,
        language_check_min_length=20,
        repetition_ngram_size=5,
        repetition_min_repeats=4,
    )


def _v2_candidate(alias_block_id: str, quote: str) -> PronunciationCandidateResponse:
    return PronunciationCandidateResponse(
        anchor=PronunciationAnchorResponse(block_id=alias_block_id, quote=quote),
        form=quote,
        context=PronunciationContextResponse(None, None, None, is_proper_name=False),
        selection_reason="unpredictable_spelling",
    )


def _make_unit_and_context(
    texts: tuple[str, ...],
    *,
    book_id: str = "book-1",
    pronunciation_candidates_version: int = 2,
) -> tuple[TranslationUnit, TranslationContext]:
    items = []
    block_ids_by_alias: dict[str, str] = {}
    for idx, text in enumerate(texts, start=1):
        block = DocumentBlock.create(
            document_id=book_id,
            section_id="sec-1",
            type=BlockType.PARAGRAPH,
            order=idx - 1,
            text=text,
            source_reference=SourceReference("ch1.xhtml", f"/body/p[{idx}]"),
        )
        items.append(TranslationUnitItem(block=block, treatment=BlockTreatment.READ_AS_IS))
        block_ids_by_alias[f"b{idx}"] = block.id
    unit = TranslationUnit(id="unit-1", section_id="sec-1", items=tuple(items))
    request = LLMRequest(
        kind=LLMResponseKind.TRANSLATION_RESULT,
        instructions="system",
        input_text="user",
        book_id=book_id,
        stage=LLMCallStage.TRANSLATION_UNIT,
        pronunciation_candidates_version=pronunciation_candidates_version,
    )
    context = TranslationContext(
        section_id="sec-1",
        unit_id="unit-1",
        request=request,
        block_ids_by_alias=block_ids_by_alias,
        expectation=ResultExpectation(target_language="ru"),
    )
    return unit, context


def test_glossary_proper_name_filters_empty_and_none() -> None:
    assert _glossary_proper_name_filters(None) == (frozenset(), frozenset())
    assert _glossary_proper_name_filters(GlossarySnapshot()) == (frozenset(), frozenset())


def test_glossary_proper_name_filters_separates_person_keys_from_place_org_phrases() -> None:
    glossary = GlossarySnapshot(
        entries=(
            _entry("Uncle Vernon", ConceptType.PERSON),
            _entry("Professor McGonagall", ConceptType.PERSON),
            _entry("Hermione Granger", ConceptType.PERSON),
            _entry("Hagrid", ConceptType.PERSON, status=TermStatus.SUGGESTED),
            _entry("Leaky Cauldron", ConceptType.PLACE),
            _entry("Hogwarts", ConceptType.PLACE),
            _entry("Daily Prophet", ConceptType.ORGANIZATION),
            _entry("Gringotts", ConceptType.ORGANIZATION, status=TermStatus.LOCKED),
            _entry("Philosopher's Stone", ConceptType.FICTIONAL_CONCEPT),
            _entry("Muggle", ConceptType.FICTIONAL_CONCEPT),
            _entry("Quidditch", ConceptType.TERM),
            _entry("Cauldron", ConceptType.TERM),
        )
    )

    keys, phrases = _glossary_proper_name_filters(glossary)

    assert keys == frozenset(
        {"vernon", "mcgonagall", "hermione", "granger", "hagrid", "hogwarts", "gringotts"}
    )
    assert "uncle" not in keys
    assert "professor" not in keys
    assert "leaky" not in keys
    assert "cauldron" not in keys
    assert "daily" not in keys
    assert "prophet" not in keys
    assert "muggle" not in keys
    assert "quidditch" not in keys

    assert phrases == frozenset(
        {
            "uncle vernon",
            "professor mcgonagall",
            "hermione granger",
            "leaky cauldron",
            "daily prophet",
        }
    )


def test_glossary_proper_name_filters_handles_aliases_titles_initials_and_possessives() -> None:
    glossary = GlossarySnapshot(
        entries=(
            _entry(
                "Mr. Dursley",
                ConceptType.PERSON,
                aliases=("Mr. V. Dursley", "Vernon’s", "Dr. Strange", "St. Jude", "Mrs. Figg"),
            ),
            _entry(
                "Forbidden Forest",
                ConceptType.PLACE,
                aliases=("The Leaky Cauldron’s", "Ollivander’s"),
            ),
            _entry(
                "Ministry of Magic",
                ConceptType.ORGANIZATION,
                aliases=("Gringotts’",),
            ),
        )
    )

    keys, phrases = _glossary_proper_name_filters(glossary)

    assert keys == frozenset(
        {"dursley", "vernon", "strange", "jude", "figg", "ollivander", "gringotts"}
    )
    assert not (keys & {"mr", "mrs", "dr", "st", "v", "forbidden", "forest", "leaky", "cauldron"})
    assert phrases == frozenset(
        {
            "mr. dursley",
            "mr. v. dursley",
            "dr. strange",
            "st. jude",
            "mrs. figg",
            "forbidden forest",
            "the leaky cauldron",
            "ministry of magic",
        }
    )


def test_glossary_proper_name_filters_excludes_all_title_stoplist_entries() -> None:
    titles = (
        "Mr.",
        "Mrs.",
        "Ms.",
        "Miss",
        "Dr.",
        "Professor",
        "Uncle",
        "Aunt",
        "Sir",
        "Lord",
        "Lady",
        "King",
        "Queen",
        "Prince",
        "Captain",
        "Colonel",
        "Lieutenant",
        "Sergeant",
        "General",
        "Madam",
        "Father",
        "Mother",
        "Brother",
        "Sister",
        "Saint",
        "St.",
    )
    glossary = GlossarySnapshot(
        entries=tuple(
            _entry(f"{title} Smith{idx}", ConceptType.PERSON)
            for idx, title in enumerate(titles)
        )
    )

    keys, _phrases = _glossary_proper_name_filters(glossary)

    for title in titles:
        assert title.rstrip(".").casefold() not in keys
    assert all(f"smith{idx}" in keys for idx in range(len(titles)))


@pytest.mark.asyncio
async def test_translation_call_rejects_glossary_names_and_phrases_but_accepts_common_nouns() -> None:
    glossary = GlossarySnapshot(
        entries=(
            _entry("Uncle Vernon", ConceptType.PERSON),
            _entry("Professor McGonagall", ConceptType.PERSON),
            _entry("Hermione Granger", ConceptType.PERSON),
            _entry("Leaky Cauldron", ConceptType.PLACE),
            _entry("Hogwarts", ConceptType.PLACE),
        )
    )
    block_text = (
        "Hermione entered the Leaky Cauldron to buy a cauldron for the professor. "
        "Professor spoke softly about Hogwarts."
    )
    unit, context = _make_unit_and_context((block_text,))
    payload = TranslationResultResponse(
        blocks=(BlockResultResponse(source_block_id="b1", treatment=BlockTreatment.READ_AS_IS),),
        pronunciation_candidates=(
            _v2_candidate("b1", "Hermione"),
            _v2_candidate("b1", "Cauldron"),
            _v2_candidate("b1", "cauldron"),
            _v2_candidate("b1", "professor"),
            _v2_candidate("b1", "Professor"),
            _v2_candidate("b1", "Hogwarts"),
        ),
    )
    source = _MappingLexiconSource(
        (
            _lexicon_entry("hermione", "hɝmiˈoʊni", "uk"),
            _lexicon_entry("cauldron", "kˈɔːldɹən", "uk"),
            _lexicon_entry("professor", "pɹəfˈɛsə", "uk"),
            _lexicon_entry("hogwarts", "hˈɒɡwɔːts", "uk"),
        )
    )

    async def _no_sleep(_seconds: float) -> None:
        return None

    call = TranslationCall(
        unit_of_work=_StubUnitOfWork(),  # type: ignore[arg-type]
        llm_client=_StubLLMClient(payload),  # type: ignore[arg-type]
        retry_policy=RetryPolicy(max_attempts=1),
        validator=_make_validator(),
        sleep=_no_sleep,
        pronunciation_source=source,
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )

    result = await call.request(
        context,
        unit=unit,
        target_language="ru",
        note_ids=lambda: "ln-1",
        glossary=glossary,
    )

    accepted_quotes = [item.anchor.quote for item in result.results[0].pronunciation_assistances]
    assert accepted_quotes == ["cauldron", "professor", "Professor"]

    skipped_by_quote = {
        skip.candidate.anchor.quote: skip.reason for skip in result.pronunciation_skips
    }
    assert skipped_by_quote == {
        "Hermione": "proper_name",
        "Cauldron": "proper_name",
        "Hogwarts": "proper_name",
    }


@pytest.mark.asyncio
async def test_translation_call_uses_active_run_glossary_snapshot_with_real_ipa_dict() -> None:
    glossary = GlossarySnapshot(
        entries=(
            _entry("Hermione Granger", ConceptType.PERSON),
            _entry("Leaky Cauldron", ConceptType.PLACE),
        )
    )
    active_run = ProcessingRun(
        id="run-1",
        book_id="book-1",
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=glossary,
        llm_settings_snapshot=LLMSettingsSnapshot(provider="stub", model="stub-model"),
    )

    async def _no_sleep(_seconds: float) -> None:
        return None

    # US ipa-dict has lexicon_form entries for Hermione, Cauldron, and chaos.
    us_unit, us_context = _make_unit_and_context(
        ("Hermione watched the chaos inside the Leaky Cauldron.",)
    )
    us_payload = TranslationResultResponse(
        blocks=(BlockResultResponse(source_block_id="b1", treatment=BlockTreatment.READ_AS_IS),),
        pronunciation_candidates=(
            _v2_candidate("b1", "Hermione"),
            _v2_candidate("b1", "chaos"),
            _v2_candidate("b1", "Cauldron"),
        ),
    )
    us_call = TranslationCall(
        unit_of_work=_StubUnitOfWork(active_run=active_run),  # type: ignore[arg-type]
        llm_client=_StubLLMClient(us_payload),  # type: ignore[arg-type]
        retry_policy=RetryPolicy(max_attempts=1),
        validator=_make_validator(),
        sleep=_no_sleep,
        pronunciation_source=IpaDictPronunciationSource(),
        pronunciation_help_enabled=True,
        pronunciation_variant="us",
    )
    us_result = await us_call.request(
        us_context,
        unit=us_unit,
        target_language="ru",
        note_ids=lambda: "ln-1",
    )
    assert [item.anchor.quote for item in us_result.results[0].pronunciation_assistances] == [
        "chaos"
    ]
    assert {
        skip.candidate.anchor.quote: skip.reason for skip in us_result.pronunciation_skips
    } == {
        "Hermione": "proper_name",
        "Cauldron": "proper_name",
    }

    # UK ipa-dict has an unambiguous lexicon_form entry for cauldron.
    uk_unit, uk_context = _make_unit_and_context(
        ("She bought a cauldron inside the Leaky Cauldron.",)
    )
    uk_payload = TranslationResultResponse(
        blocks=(BlockResultResponse(source_block_id="b1", treatment=BlockTreatment.READ_AS_IS),),
        pronunciation_candidates=(
            _v2_candidate("b1", "cauldron"),
            _v2_candidate("b1", "Cauldron"),
        ),
    )
    uk_call = TranslationCall(
        unit_of_work=_StubUnitOfWork(active_run=active_run),  # type: ignore[arg-type]
        llm_client=_StubLLMClient(uk_payload),  # type: ignore[arg-type]
        retry_policy=RetryPolicy(max_attempts=1),
        validator=_make_validator(),
        sleep=_no_sleep,
        pronunciation_source=IpaDictPronunciationSource(),
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )
    uk_result = await uk_call.request(
        uk_context,
        unit=uk_unit,
        target_language="ru",
        note_ids=lambda: "ln-1",
    )
    assert [item.anchor.quote for item in uk_result.results[0].pronunciation_assistances] == [
        "cauldron"
    ]
    assert {
        skip.candidate.anchor.quote: skip.reason for skip in uk_result.pronunciation_skips
    } == {
        "Cauldron": "proper_name",
    }


@pytest.mark.asyncio
async def test_translation_call_accepts_titles_inside_person_phrases_and_rejects_surnames_and_place_nouns() -> None:
    glossary = GlossarySnapshot(
        entries=(
            _entry("Lieutenant Wickham", ConceptType.PERSON),
            _entry("Sergeant Cuff", ConceptType.PERSON),
            _entry("Colonel Fitzwilliam", ConceptType.PERSON),
            _entry("Professor McGonagall", ConceptType.PERSON),
            _entry("Leaky Cauldron", ConceptType.PLACE),
        )
    )
    block_text = (
        "Lieutenant Wickham met Sergeant Cuff, Colonel Fitzwilliam, "
        "and Professor McGonagall at the Leaky Cauldron."
    )
    unit, context = _make_unit_and_context((block_text,))
    payload = TranslationResultResponse(
        blocks=(BlockResultResponse(source_block_id="b1", treatment=BlockTreatment.READ_AS_IS),),
        pronunciation_candidates=(
            _v2_candidate("b1", "Lieutenant"),
            _v2_candidate("b1", "Wickham"),
            _v2_candidate("b1", "Sergeant"),
            _v2_candidate("b1", "Cuff"),
            _v2_candidate("b1", "Colonel"),
            _v2_candidate("b1", "Fitzwilliam"),
            _v2_candidate("b1", "Professor"),
            _v2_candidate("b1", "McGonagall"),
            _v2_candidate("b1", "Cauldron"),
        ),
    )
    source = _MappingLexiconSource(
        (
            _lexicon_entry("lieutenant", "lɛftˈɛnənt", "uk"),
            _lexicon_entry("wickham", "wˈɪkəm", "uk"),
            _lexicon_entry("sergeant", "sˈɑːdʒənt", "uk"),
            _lexicon_entry("cuff", "kˈʌf", "uk"),
            _lexicon_entry("colonel", "kˈɜːnəl", "uk"),
            _lexicon_entry("fitzwilliam", "fɪtswˈɪljəm", "uk"),
            _lexicon_entry("professor", "pɹəfˈɛsə", "uk"),
            _lexicon_entry("mcgonagall", "məɡˈɒnəɡəl", "uk"),
            _lexicon_entry("cauldron", "kˈɔːldɹən", "uk"),
        )
    )

    async def _no_sleep(_seconds: float) -> None:
        return None

    call = TranslationCall(
        unit_of_work=_StubUnitOfWork(),  # type: ignore[arg-type]
        llm_client=_StubLLMClient(payload),  # type: ignore[arg-type]
        retry_policy=RetryPolicy(max_attempts=1),
        validator=_make_validator(),
        sleep=_no_sleep,
        pronunciation_source=source,
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )

    result = await call.request(
        context,
        unit=unit,
        target_language="ru",
        note_ids=lambda: "ln-1",
        glossary=glossary,
    )

    assert [item.anchor.quote for item in result.results[0].pronunciation_assistances] == [
        "Lieutenant",
        "Sergeant",
        "Colonel",
        "Professor",
    ]
    assert {
        skip.candidate.anchor.quote: skip.reason for skip in result.pronunciation_skips
    } == {
        "Wickham": "proper_name",
        "Cuff": "proper_name",
        "Fitzwilliam": "proper_name",
        "McGonagall": "proper_name",
        "Cauldron": "proper_name",
    }


@pytest.mark.asyncio
async def test_translation_call_uk_accepts_dictionary_proper_nouns_and_blocks_phrase_nouns_and_absent_names() -> None:
    glossary = GlossarySnapshot(
        entries=(
            _entry("Hermione Granger", ConceptType.PERSON),
            _entry("Professor McGonagall", ConceptType.PERSON),
            _entry("Harry Potter", ConceptType.PERSON),
            _entry("Leaky Cauldron", ConceptType.PLACE),
            _entry("Edinburgh", ConceptType.PLACE),
        )
    )
    block_text = (
        "Hermione travelled from Edinburgh to Reading past the Thames with Harry Potter, "
        "while Professor McGonagall left the Leaky Cauldron. Reading remained busy."
    )
    unit, context = _make_unit_and_context((block_text,))
    payload = TranslationResultResponse(
        blocks=(BlockResultResponse(source_block_id="b1", treatment=BlockTreatment.READ_AS_IS),),
        pronunciation_candidates=(
            _v2_candidate("b1", "Hermione"),
            _v2_candidate("b1", "Edinburgh"),
            _v2_candidate("b1", "Reading"),
            _v2_candidate("b1", "Thames"),
            _v2_candidate("b1", "Potter"),
            _v2_candidate("b1", "McGonagall"),
            _v2_candidate("b1", "Cauldron"),
            _v2_candidate("b1", "Reading"),
        ),
    )

    async def _no_sleep(_seconds: float) -> None:
        return None

    call = TranslationCall(
        unit_of_work=_StubUnitOfWork(),  # type: ignore[arg-type]
        llm_client=_StubLLMClient(payload),  # type: ignore[arg-type]
        retry_policy=RetryPolicy(max_attempts=1),
        validator=_make_validator(),
        sleep=_no_sleep,
        pronunciation_source=IpaDictPronunciationSource(),
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )

    result = await call.request(
        context,
        unit=unit,
        target_language="ru",
        note_ids=lambda: "ln-1",
        glossary=glossary,
    )

    assert [(item.anchor.quote, item.ipa) for item in result.results[0].pronunciation_assistances] == [
        ("Hermione", "həˈmaɪəni"),
        ("Edinburgh", "ˈɛdɪnbrə"),
        ("Reading", "ˈrɛdɪŋ"),
        ("Thames", "tɛmz"),
    ]
    assert {
        skip.candidate.anchor.quote: skip.reason for skip in result.pronunciation_skips
    } == {
        "Potter": "proper_name",
        "McGonagall": "unknown_context",
        "Cauldron": "proper_name",
        "Reading": "proper_name",
    }
