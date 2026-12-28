"""Unit tests for Past Simple enforcement and CEFR A2 vocabulary filtering in English A2 summaries."""
from __future__ import annotations

import pytest

from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.models import Base
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.adapters.validation import Py3LangidDetector
from linguary.application.context_builder import ContextBuilder, snapshot_prompt_templates
from linguary.application.reader_text import (
    ReaderTextError,
    _in_allowed_story_words,
    validate_a2_summary,
)
from linguary.application.retry_policy import RetryPolicy
from linguary.application.use_cases.analyze_chapter import AnalyzeChapter, AnalyzeChapterCommand
from analysis_fakes import (
    BOOK_ID,
    FakeLanguageDetector,
    make_analysis_document,
    make_analysis_section,
    make_book_record,
)

LANGUAGE_DETECTOR = Py3LangidDetector()


def test_a2_summary_accepts_past_simple_and_present_perfect() -> None:
    validate_a2_summary(
        "Harry arrived at school and met Ron. They found a secret door.",
        source_texts=("Harry arrived at school and met Ron near a secret door.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        known_names=("Harry", "Ron"),
    )
    validate_a2_summary(
        "Mary has stayed in the tower for many years.",
        source_texts=("Mary has stayed in the tower for many years.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        known_names=("Mary",),
    )
    validate_a2_summary(
        "They read the letter and ran down the stairs.",
        source_texts=("They read the letter and ran down the stairs.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
    )
    validate_a2_summary(
        "They have stayed here.",
        source_texts=("They have stayed here.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
    )
    validate_a2_summary(
        "Did they find the key?",
        source_texts=("Did they find the key?",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
    )


@pytest.mark.parametrize(
    "summary",
    [
        "Harry arrives at school and finds a letter.",
        "The stone is hidden in the castle.",
        "They find a secret room.",
        "It's a dark night in the forest.",
        "There's a map on the table.",
        "He has a secret key in his pocket.",
        "The giant burns the old letter in the fire.",
        "Uncle Vernon drives to a small house by the sea.",
        "Hagrid rows across the cold water.",
        "The old boat shakes in the wind.",
        "A tall man knocks on the wooden door.",
        "The dark shadow scares the young boy.",
        "His uncle locks Harry in the small room.",
        "Ron throws a stone across the yard.",
        "The heavy branch breaks in the storm.",
        "A thief steals the silver key from the table.",
        "Harry fights the angry monster in the hall.",
        "A white owl flies over the dark roof.",
        "The boy climbs up the stone wall.",
        "The cat jumps onto the wooden chair.",
        "The wizard wears a long black coat.",
        "The cold wind kills the small flowers.",
        "Hermione saves her friend from danger.",
        "The old king dies at the end of winter.",
        "Harry cries in the dark.",
        "She leaves the room.",
        "He whispers to Ron.",
        "Harry walked into the room, and Ron cries in the dark.",
        "Harry opened the door and leaves.",
        "They have a cat.",
    ],
)
def test_a2_summary_rejects_present_simple_narrative(summary: str) -> None:
    with pytest.raises(ReaderTextError) as exc_info:
        validate_a2_summary(
            summary,
            source_texts=(summary,),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            known_names=("Harry", "Ron", "Hermione", "Hagrid", "Uncle Vernon"),
        )
    assert exc_info.value.reason_code == "a2_summary_present_tense_not_allowed"


def test_a2_summary_validation_priority_order() -> None:
    # 1. ungrammatical Present Simple + for <duration> takes precedence over Present Simple.
    with pytest.raises(ReaderTextError) as exc_for:
        validate_a2_summary(
            "Mary lives in the tall tower for many years.",
            source_texts=("Mary lived in the tall tower.",),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            known_names=("Mary",),
        )
    assert exc_for.value.reason_code == "a2_summary_ungrammatical_present_for"

    # 2. off-topic summary with Present Simple verb `sails` MUST fail as `a2_summary_off_topic`
    #    strictly BEFORE `a2_summary_present_tense_not_allowed`.
    narrative = (
        "Nick and Allie woke up in Everlost, met Lief in the forest, "
        "and walked toward the Twin Towers."
    )
    with pytest.raises(ReaderTextError) as exc_off_topic:
        validate_a2_summary(
            "Captain Morgan sails across the stormy ocean looking for golden treasure on an empty island.",
            source_texts=("Nick and Allie walked in the forest.",),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            narrative_summary=narrative,
        )
    assert exc_off_topic.value.reason_code == "a2_summary_off_topic"

    # 3. on-topic Present Simple with extra B1 words fails on Present Simple before B1 vocab.
    with pytest.raises(ReaderTextError) as exc_present:
        validate_a2_summary(
            "Nick arrives bewildered and reluctantly decides consequently to enter the forest.",
            source_texts=("Nick entered the forest.",),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            narrative_summary=narrative,
            known_names=("Nick",),
        )
    assert exc_present.value.reason_code == "a2_summary_present_tense_not_allowed"


@pytest.mark.parametrize(
    "summary",
    [
        "Harry read the works of the old wizard in the library.",
        "Lief showed his green leaves to Allie in the forest.",
        "His green leaves fell softly onto the stone path.",
        "People gave Harry many strange looks on the train.",
        "They reached the dark falls before the sun went down.",
        "The dark falls sounded loud in the quiet night.",
        "They kept their secret lives hidden from the village.",
        "The rows of wooden chairs stood empty in the hall.",
        "He checked the locks on the heavy front door.",
        "They took two short breaks along the long road.",
        "The flies buzzed near the warm kitchen lamp.",
        "Harry heard cries in the dark.",
        "She saw leaves on the ground.",
        "They heard whispers in the hall.",
        "He saved lives.",
        "He kept his promises.",
        "After two escapes, he returned.",
        "They saw notices on the wall.",
        "Harry had many scares during the night.",
        "The team made good catches in the rain.",
        "They endured long waits at the station.",
        'Hagrid shouted "The train leaves now!" and ran to the gate.',
        "Hagrid shouted “It’s a magic door!” and opened the gate.",
        "Hagrid shouted ‘He knows the truth!’ before they left.",
    ],
)
def test_a2_summary_allows_plural_nouns_and_direct_quotes(summary: str) -> None:
    validate_a2_summary(
        summary,
        source_texts=(summary,),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        known_names=("Harry", "Hagrid", "Lief", "Allie"),
    )


@pytest.mark.parametrize(
    ("lang", "summary", "source"),
    [
        (
            "de",
            "Der Junge findet einen Brief und geht zur Schule.",
            "Der Junge findet einen Brief und geht zur Schule.",
        ),
        (
            "es",
            "El niño encuentra una carta y va a la escuela.",
            "El niño encuentra una carta y va a la escuela.",
        ),
        (
            "fr",
            "Le garçon trouve une lettre et va à l'école.",
            "Le garçon trouve une lettre et va à l'école.",
        ),
    ],
)
def test_a2_summary_skips_english_tense_and_cefr_checks_for_other_languages(
    lang: str, summary: str, source: str
) -> None:
    validate_a2_summary(
        summary,
        source_texts=(source,),
        source_language=lang,
        language_detector=LANGUAGE_DETECTOR,
    )


def test_a2_summary_b1_vocabulary_filter_rejects_ungrounded_and_allows_story_words() -> None:
    # > 2 non-core A2 words absent from source_texts / narrative_summary / known_names -> rejected.
    with pytest.raises(ReaderTextError) as exc_info:
        validate_a2_summary(
            "Harry felt bewildered and reluctantly stepped inside; consequently he stayed quiet."
            .replace(";", "."),
            source_texts=("Harry opened the door and stepped inside quietly.",),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            narrative_summary=None,
            known_names=("Harry",),
        )
    assert exc_info.value.reason_code == "a2_summary_non_a2_vocabulary"

    # Story vocabulary present in source_texts (`wand`, `owl`, `cauldron`) and names in `known_names`
    # pass cleanly even when `narrative_summary=None`.
    validate_a2_summary(
        "Hagrid helped Harry buy a wand, an owl, and a cauldron before Hogwarts.",
        source_texts=(
            "Harry bought a wand and a cauldron, and Hagrid gave him an owl for Hogwarts.",
        ),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        narrative_summary=None,
        known_names=("Hagrid", "Harry", "Hogwarts"),
    )


def test_a2_summary_b1_vocabulary_exact_threshold_two_passes_three_fails() -> None:
    # Exactly 2 ungrounded non-core A2 words (`bewildered`, `reluctantly`) -> passes.
    validate_a2_summary(
        "Harry felt bewildered and reluctantly stepped inside.",
        source_texts=("Harry opened the door and stepped inside quietly.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        narrative_summary=None,
        known_names=("Harry",),
    )

    # Exactly 3 ungrounded non-core A2 words (`bewildered`, `reluctantly`, `consequently`) -> fails.
    with pytest.raises(ReaderTextError) as exc_info:
        validate_a2_summary(
            "Harry felt bewildered and reluctantly stepped inside. Consequently he stayed quiet.",
            source_texts=("Harry opened the door and stepped inside quietly.",),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            narrative_summary=None,
            known_names=("Harry",),
        )
    assert exc_info.value.reason_code == "a2_summary_non_a2_vocabulary"


@pytest.mark.parametrize(
    ("word", "allowed", "expected"),
    [
        ("vanished", frozenset({"vanish"}), True),
        ("vanish", frozenset({"vanished"}), True),
        ("vanished", frozenset({"vanishing"}), True),
        ("walking", frozenset({"walk"}), True),
        ("walk", frozenset({"walking"}), True),
        ("escaped", frozenset({"escape"}), True),
        ("escape", frozenset({"escaped"}), True),
        ("escaping", frozenset({"escape"}), True),
        ("escaped", frozenset({"escaping"}), True),
        ("sobbed", frozenset({"sob"}), True),
        ("sob", frozenset({"sobbing"}), True),
        ("mysteries", frozenset({"mystery"}), True),
        ("mystery", frozenset({"mysteries"}), True),
        ("carried", frozenset({"carry"}), True),
        ("cauldrons", frozenset({"cauldron"}), True),
        ("cauldron", frozenset({"cauldrons"}), True),
        ("bewildered", frozenset({"opened", "stepped"}), False),
        ("bar", frozenset({"bard"}), False),
    ],
)
def test_in_allowed_story_words_morphology(
    word: str, allowed: frozenset[str], expected: bool
) -> None:
    assert _in_allowed_story_words(word, allowed) is expected


def test_a2_summary_allows_inflected_story_words_from_source() -> None:
    validate_a2_summary(
        "The wizard vanished while carrying cauldrons and escaping the castle.",
        source_texts=("The wizard will vanish if you carry a cauldron and escape the castle.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
    )


async def test_staged_a2_cumulative_summary_grounds_vocab_from_earlier_fragment(tmp_path) -> None:
    engine = create_database_engine(tmp_path / "cumulative_a2.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        section = make_analysis_section(
            texts=(
                "Harry found a cauldron, a broomstick, and parchment in the room.",
                "Harry opened the door and walked outside.",
            )
        )
        document = make_analysis_document((section,))
        with uow.transaction() as tx:
            tx.books.add(make_book_record())
            tx.documents.save(document)

        narrative_frag_1 = FakeReply.of_payload(
            dict(
                translation_instructions="Сохранять простые имена.",
                chapter_summary="Harry looked inside the room.",
                glossary_candidates=[],
                context_facts=[],
                scenes=[
                    dict(
                        start_block_id="b1",
                        end_block_id="b1",
                        summary="Гарри осмотрел комнату.",
                        location="Room",
                        participants=["Harry"],
                        visual_facts=[],
                        visual_assumptions=[],
                    )
                ],
            )
        )
        narrative_frag_2 = FakeReply.of_payload(
            dict(
                translation_instructions="Сохранять простые имена.",
                chapter_summary="Harry looked inside the room and then walked outside.",
                glossary_candidates=[],
                context_facts=[],
                scenes=[
                    dict(
                        start_block_id="b1",
                        end_block_id="b1",
                        summary="Гарри вышел наружу.",
                        location="Outside",
                        participants=["Harry"],
                        visual_facts=[],
                        visual_assumptions=[],
                    )
                ],
            )
        )
        pedagogical_frag_1 = FakeReply.of_payload(
            dict(
                reader_chapter_summary=(
                    "Harry found a cauldron, a broomstick, and parchment in the room."
                ),
                treatment_plan=[dict(source_block_id="b1", treatment="TRANSLATE")],
                before_you_read=[],
                difficulties=[],
                before_you_read_evidence=[],
            )
        )
        pedagogical_frag_2 = FakeReply.of_payload(
            dict(
                reader_chapter_summary=(
                    "Harry found a cauldron, a broomstick, and parchment, "
                    "and then he walked outside."
                ),
                treatment_plan=[dict(source_block_id="b1", treatment="TRANSLATE")],
                before_you_read=[],
                difficulties=[],
                before_you_read_evidence=[],
            )
        )
        client = FakeLLMClient(
            [narrative_frag_1, narrative_frag_2, pedagogical_frag_1, pedagogical_frag_2]
        )
        context_builder = ContextBuilder(
            content_plan_profile="content-plan-v3",
            reader_level="a2",
            language_notes_per_chapter=8,
            prompt_templates=snapshot_prompt_templates(
                source_language="en",
                target_language="ru",
                reader_level="a2",
                profile="content-plan-v3",
                english_help=False,
            ),
        )
        use_case = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=client,
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=0.8,
            context_builder=context_builder,
            staged_analysis=True,
            max_fragment_blocks=1,
        )
        result = await use_case(AnalyzeChapterCommand(BOOK_ID, "section-1"))
        assert result.analysis.is_complete
        assert "cauldron" in result.analysis.chapter_summary
        assert "broomstick" in result.analysis.chapter_summary
        assert "parchment" in result.analysis.chapter_summary
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    "summary",
    [
        "Harry has learnt the rule and has burnt the old paper.",
        "She has dreamt of home and has spelt her name clearly.",
        "He has smelt smoke and has leant against the door.",
        "The cat has leapt up, has spilt milk, and has spoilt dinner.",
        "He spelt the name, smelt smoke, leant back, spilt tea, and spoilt it.",
    ],
)
def test_ws4_a2_summary_accepts_uk_v3_and_irregular_past_forms(summary: str) -> None:
    validate_a2_summary(
        summary,
        source_texts=(summary,),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        known_names=("Harry",),
        source_dialect="uk",
    )


@pytest.mark.parametrize("us_verb", ["learned", "dreamed", "burned", "spelled"])
def test_ws4_a2_summary_uk_rejects_us_past_outside_quotes_and_source(us_verb: str) -> None:
    summary = f"Harry {us_verb} something strange in the dark hall."
    with pytest.raises(ReaderTextError) as exc_info:
        validate_a2_summary(
            summary,
            source_texts=("Harry saw something strange in the dark hall.",),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            known_names=("Harry",),
            source_dialect="uk",
        )
    assert exc_info.value.reason_code == "a2_summary_us_spelling_in_uk_book"

    # Neutral or US dialect allows it.
    validate_a2_summary(
        summary,
        source_texts=("Harry saw something strange in the dark hall.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        known_names=("Harry",),
        source_dialect=None,
    )
    # Direct quote or exact presence in source_texts is allowed under uk.
    validate_a2_summary(
        summary,
        source_texts=(f"Harry {us_verb} it yesterday in the dark hall.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        known_names=("Harry",),
        source_dialect="uk",
    )
    validate_a2_summary(
        f'Harry said "I {us_verb} it yesterday" in the dark hall.',
        source_texts=("Harry spoke in the dark hall.",),
        source_language="en",
        language_detector=LANGUAGE_DETECTOR,
        known_names=("Harry",),
        source_dialect="uk",
    )


def test_ws4_a2_summary_uk_allows_prenominal_adjective_learned() -> None:
    for summary in (
        "Harry met a learned man in the small quiet room.",
        "The very learned wizard opened the heavy door.",
        "She spoke with a learned, kind teacher at school.",
    ):
        validate_a2_summary(
            summary,
            source_texts=("Harry met a quiet man in the small room.",),
            source_language="en",
            language_detector=LANGUAGE_DETECTOR,
            known_names=("Harry",),
            source_dialect="uk",
        )


async def test_ws4_container_wires_pronunciation_variant_uk_into_analysis_summary_validation(
    tmp_path,
) -> None:
    """WS-4: container.py forwards pronunciation_variant='uk' into _analysis_sequence -> ContextBuilder -> validate_a2_summary."""
    import zipfile

    from linguary.adapters.config.settings import (
        AppSettings,
        CheckSettings,
        LLMSettings,
        ReadingSettings,
        StorageSettings,
    )
    from linguary.application.use_cases.register_book import RegisterBookCommand
    from linguary.composition import build_application, drain_tasks
    from linguary.domain import LLMCallStage, TaskStatus

    epub_path = tmp_path / "uk_story.epub"
    with zipfile.ZipFile(epub_path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="id">uk-book-1</dc:identifier>'
            '<dc:title>UK Story</dc:title><dc:language>en-GB</dc:language></metadata>'
            '<manifest><item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>'
            '<spine><itemref idref="ch1"/></spine></package>',
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Chapter 1</title></head>'
            '<body><h1>Chapter 1</h1><p>Arthur opened the old door and found a quiet secret in the dark room.</p></body></html>',
        )

    class _UKAnalysisClient:
        supports_staged_analysis = True

        def __init__(self) -> None:
            self.requests: list = []
            self.ped_calls = 0

        async def generate(self, request):
            self.requests.append(request)
            if request.stage is LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE:
                reply = FakeReply.of_payload(
                    dict(
                        translation_instructions="- Держи ясный тон.",
                        chapter_summary="Arthur opened the old door and found a quiet secret.",
                        glossary_candidates=[],
                        context_facts=[],
                        scenes=[
                            dict(
                                start_block_id="b1",
                                end_block_id="b2",
                                summary="Артур открыл дверь.",
                                location="Room",
                                participants=["Arthur"],
                                visual_facts=[],
                                visual_assumptions=[],
                            )
                        ],
                    )
                )
            else:
                self.ped_calls += 1
                summary = (
                    "Arthur opened the old door and learned a quiet secret."
                    if self.ped_calls == 1
                    else "Arthur opened the old door and learnt a quiet secret."
                )
                reply = FakeReply.of_payload(
                    dict(
                        reader_chapter_summary=summary,
                        treatment_plan=[
                            dict(source_block_id="b1", treatment="READ_AS_IS"),
                            dict(source_block_id="b2", treatment="TRANSLATE"),
                        ],
                        before_you_read=[],
                        difficulties=[],
                        before_you_read_evidence=[],
                    )
                )
            return await FakeLLMClient([reply]).generate(request)

    fake_client = _UKAnalysisClient()
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "data")),
            llm=LLMSettings(
                provider="fake",
                model="fake-m",
                api_key="k",
                staged_analysis=True,
                max_attempts=2,
            ),
            reading=ReadingSettings(reader_level="a2"),
            checks=CheckSettings(extract_scene_visual_facts=False),
        ),
        llm_client=fake_client,
    )
    try:
        app.register_book(
            RegisterBookCommand(
                book_id="uk-book-1",
                source_epub_path=str(epub_path),
                title="UK Story",
                source_language="en",
                target_language="ru",
            )
        )
        await app.start_import("uk-book-1")
        assert all(t.status is TaskStatus.SUCCEEDED for t in await drain_tasks(app))

        conditions = app.book_conditions.ensure_initial_for_analysis(
            "uk-book-1",
            reader_level="a2",
            pronunciation_help_enabled=True,
            pronunciation_variant="uk",
            validate_conditions=app.book_runtime.settings_for,
        )
        async with app.book_runtime.lease(conditions.id, "analysis") as generation:
            assert generation.analysis._analyze_chapter._context_builder._pronunciation_variant == "uk"

        await app.analysis.start("uk-book-1")
        tasks = await drain_tasks(app)
        assert all(t.status is TaskStatus.SUCCEEDED for t in tasks), [t.last_error for t in tasks]

        ped_requests = [
            req for req in fake_client.requests if req.stage is LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL
        ]
        # Attempt 1 (`learned`) was rejected by validate_a2_summary(..., source_dialect='uk') and retried!
        assert len(ped_requests) == 2
        assert "en-GB" in ped_requests[0].input_text
        assert "learnt" in ped_requests[0].input_text
        assert "mentioned" in ped_requests[0].input_text
        assert any("learnt" in repair for repair in ped_requests[1].repair_instructions)

        with app.unit_of_work.read_transaction() as tx:
            analyses = tx.analyses.list_for_book("uk-book-1")
        assert len(analyses) == 1
        assert "learnt" in analyses[0].chapter_summary
        assert "learned" not in analyses[0].chapter_summary
    finally:
        await app.aclose()

