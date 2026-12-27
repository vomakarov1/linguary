"""A small invented book exercises the real pinned lexicon without a network."""

from dataclasses import asdict, replace
import json
import socket
import zipfile

from fastapi.testclient import TestClient
from lxml import etree

from linguary.adapters.config import AppSettings, LLMSettings, StorageSettings
from linguary.adapters.epub import EpubExportWriter, verify_exported_epub
from linguary.adapters.llm import FakeReply
from tests.correction_fakes import CorrectionAwareFakeLLMClient as FakeLLMClient
from linguary.adapters.pronunciation.source import (
    SOURCE_VERSION,
    UK_SOURCE_VERSION,
    US_SOURCE_VERSION,
)
from linguary.application.ports.epub import EpubWriteRequest
from linguary.application.pronunciation_projection import project_pronunciations
from linguary.application.use_cases.approve_glossary import StartProcessingCommand
from linguary.application.use_cases.reset_processing import ChooseBookConditions
from linguary.composition import build_application, drain_tasks
from linguary.domain import TaskStatus
from linguary.web import create_app
from test_book_conditions import store_imported
from test_pronunciation_selection import analysis_reply, candidate, processing_reply, regenerate


TEXTS = ('the colonel joined the queue.', 'I read by the queue near the quay. Xyzzy saw the queue.')
TRANSLATIONS = ('Полковник встал в очередь.', 'Я читал у очереди возле причала. Икси увидел очередь.')
EXPECTED = {
    'uk': {'colonel': 'ˈkɜːnəl', 'queue': 'kjuː', 'quay': 'kiː'},
    'us': {'colonel': 'ˈkɝnəɫ', 'queue': 'ˈkju'},
}
EXPECTED_DISPLAY = {
    'uk': {'colonel': '/ˈkɜːnəl/', 'queue': '/kjuː/', 'quay': '/kiː/'},
    'us': {'colonel': '/ˈkɝnəl/', 'queue': '/kju/'},
}


def _candidates(text):
    items = []
    for form in ('colonel', 'queue', 'quay', 'read', 'the', 'Xyzzy'):
        start = text.find(form)
        while start >= 0:
            proposed = candidate(form, start=start, proper=form == 'Xyzzy')
            if form == 'read':
                proposed = replace(proposed, selection_reason='context_dependent')
            items.append(proposed)
            start = text.find(form, start + len(form))
    return sorted(items, key=lambda item: item.anchor.start)


async def _small_book(tmp_path, variant):
    replies = [analysis_reply(treatment='TRANSLATE'), analysis_reply(treatment='TRANSLATE')]
    replies += [processing_reply(_candidates(text), treatment='TRANSLATE', translated_text=translation)
                for text, translation in zip(TEXTS, TRANSLATIONS, strict=True)]
    replies += [processing_reply(_candidates(TEXTS[0]), treatment='TRANSLATE', translated_text=TRANSLATIONS[0])] * 2
    fake = FakeLLMClient(replies)
    app = build_application(settings=AppSettings(
        llm=LLMSettings(model='small-book', api_key='synthetic', proxy_mode='direct', staged_analysis=False),
        storage=StorageSettings(data_root=str(tmp_path / 'data')),
    ), llm_client=fake)
    store_imported(app, tuple((text,) for text in TEXTS))
    with app.unit_of_work.transaction() as tx:
        document = tx.documents.get('book-1')
    conditions = ChooseBookConditions(app.book_conditions, app.book_runtime)('book-1',
        action='reanalyze', expected_revision=0, settings_revision=0, confirmed=True,
        pronunciation_help_enabled=True, pronunciation_variant=variant)
    assert conditions.payload['pronunciation_versions']['source'] == SOURCE_VERSION
    await app.analysis.start('book-1')
    tasks = await drain_tasks(app)
    assert all(task.status is TaskStatus.SUCCEEDED for task in tasks), [task.last_error for task in tasks]
    run = app.start_processing()(StartProcessingCommand('book-1'))
    await app.processing.start('book-1')
    tasks = await drain_tasks(app)
    assert all(task.status is TaskStatus.SUCCEEDED for task in tasks), [task.last_error for task in tasks]
    return app, fake, document, run


def _no_network(*args, **kwargs):
    raise AssertionError('Small-book processing and export must stay offline')


async def _assert_small_book(tmp_path, monkeypatch, variant):
    monkeypatch.setattr(socket, 'create_connection', _no_network)
    app, fake, document, run = await _small_book(tmp_path, variant)
    try:
        blocks = tuple(document.blocks())
        with app.unit_of_work.transaction() as tx:
            stored = {item.block_id: item for item in tx.results.list_for_run(run.id)}
            assert tx.documents.get('book-1') == document
            for block in blocks:
                result = stored[block.id]
                binding = tx.work.get_binding('result', f'{run.id}:{block.id}')
                archive = tx.work.get_artifact(binding['artifact_revision_id'])
                assert archive['body']['result']['pronunciation_assistances'] == [asdict(item) for item in result.pronunciation_assistances]
        projected = project_pronunciations(blocks, stored)
        expected = EXPECTED[variant]
        expected_display = EXPECTED_DISPLAY[variant]
        assert {item.quote: item.ipa for item in projected} == expected_display
        assert len(projected) == (5 if variant == 'uk' else 4)
        assert all(item.variant == variant and item.quote not in ('read', 'the', 'Xyzzy') for item in projected)
        queues = [item for item in projected if item.quote == 'queue']
        assert len(queues) == 3 and sum(item.is_primary for item in queues) == 1
        assert len({item.hint_id for item in queues}) == 1
        assert [stored[block.id].translated_text for block in blocks] == list(TRANSLATIONS)
        expected_source_version = UK_SOURCE_VERSION if variant == 'uk' else US_SOURCE_VERSION
        for result in stored.values():
            for item in result.pronunciation_assistances:
                assert item.evidence.kind == 'lexicon_form' and item.evidence.source_version == expected_source_version
                assert item.evidence.sense_id is item.evidence.part_of_speech is None
        with TestClient(create_app(application=app, run_background_worker=False), base_url=app.settings.server.base_url) as client:
            whole = client.get('/books/book-1/result').json()
            actual = [item for chapter in whole['chapters'] for block in chapter['blocks']
                      for item in block['pronunciation_assistances']]
            assert actual == [asdict(item) for item in projected]
            repeated = client.get(f'/books/book-1/blocks/{blocks[1].id}').json()
            assert repeated['pronunciation_assistances'] == [asdict(item) for item in projected if item.block_id == blocks[1].id]
            assert client.get('/pronunciation-sources').status_code == 200
        target = tmp_path / f'ipa-dict-{variant}.epub'
        from linguary.application.layout.book import LayoutInputs, build_book_layout
        layout = build_book_layout(LayoutInputs(document, stored, (), (), None))
        EpubExportWriter().write(EpubWriteRequest(
            document=document, target_path=str(target), block_results=stored, layout=layout,
        ))
        assert verify_exported_epub(target) == ()
        parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
        with zipfile.ZipFile(target) as archive:
            roots = [
                etree.fromstring(archive.read(name), parser=parser)
                for name in archive.namelist()
                if name.endswith('.xhtml') and not name.endswith('linguary/legend.xhtml')
            ]
            provenance, = [json.loads(archive.read(name)) for name in archive.namelist() if name.endswith('pronunciation-sources.json')]
        references = [node for root in roots for node in root.iter() if 'lg-ref' in (node.get('class') or '').split()]
        notes = [node for root in roots for node in root.iter() if 'lg-ipa' in (node.get('class') or '').split()]
        # Standalone IPA deduplicates repeated lemmas (`queue` shown once across the book) without inline markers.
        assert references == [] and len(notes) == len(expected)
        assert sum(node.get('{http://www.idpf.org/2007/ops}type') == 'backlink' for root in roots for node in root.iter()) == 0
        assert provenance['schema_version'] == 2
        assert {entry['form']: entry['ipa'] for entry in provenance['entries']} == expected
        assert {entry['form']: entry['display_ipa'] for entry in provenance['entries']} == expected_display
        sources = provenance['sources']
        assert all(
            sources[entry['source_idx']]['license_id'] == ('CC-BY-SA-4.0' if variant == 'uk' else 'MIT')
            for entry in provenance['entries']
        )
        for request in fake.requests:
            outgoing = request.instructions + request.input_text
            assert SOURCE_VERSION not in outgoing and 'raw.githubusercontent.com' not in outgoing
            assert all(ipa not in outgoing for ipa in expected.values())
    finally:
        await app.aclose()


async def test_ipa_dict_small_book_uk(tmp_path, monkeypatch):
    await _assert_small_book(tmp_path, monkeypatch, 'uk')


async def test_ipa_dict_small_book_us(tmp_path, monkeypatch):
    await _assert_small_book(tmp_path, monkeypatch, 'us')


async def test_ipa_dict_small_book_reprocessing_and_source_failure(tmp_path, monkeypatch):
    from linguary.adapters.pronunciation import source

    monkeypatch.setattr(socket, 'create_connection', _no_network)
    app, _, document, run = await _small_book(tmp_path, 'uk')
    try:
        block = document.sections[0].blocks[0]
        with app.unit_of_work.transaction() as tx:
            before = tx.results.get(run.id, block.id)
            old_binding = tx.work.get_binding('result', f'{run.id}:{block.id}')
        await regenerate(app, block.id)
        with app.unit_of_work.transaction() as tx:
            regenerated = tx.results.get(run.id, block.id)
            assert regenerated == before
            new_binding = tx.work.get_binding('result', f'{run.id}:{block.id}')
            assert new_binding['artifact_revision_id'] != old_binding['artifact_revision_id']
            old = tx.work.get_artifact(old_binding['artifact_revision_id'])
            assert old['body']['result']['pronunciation_assistances'] == [asdict(item) for item in before.pronunciation_assistances]
        source._load_index.cache_clear()
        monkeypatch.setattr(source, '_read_resource', lambda filename: (_ for _ in ()).throw(OSError('unavailable')))
        await regenerate(app, block.id)
        with app.unit_of_work.transaction() as tx:
            assert tx.results.get(run.id, block.id) == before
            assert tx.documents.get('book-1') == document
    finally:
        source._load_index.cache_clear()
        await app.aclose()


async def test_glossary_approved_pronunciation_end_to_end_epub_and_epubcheck(tmp_path, monkeypatch):
    """MR 5b E2E: empty LLM pronunciation_candidates -> glossary_approved IPAs in layout, ipa-key, notices, and epubcheck 0/0/0."""
    from linguary.adapters.validation.epubcheck import EpubCheckValidator
    from linguary.application.layout.book import LayoutInputs, build_book_layout
    from linguary.application.ports.export_validation import ExportValidationRequest
    from linguary.application.use_cases.approve_glossary import (
        GlossaryDecision,
        GlossaryDecisionCommand,
    )
    from linguary.domain import ConceptType

    monkeypatch.setattr(socket, 'create_connection', _no_network)
    ch1_text = (
        "Professor McGonagall met Hagrid and Dumbledore beside Gryffindor tower, "
        "while McGonagall’s cat watched Flamel."
    )
    ch2_text = (
        "McGonagall, Hagrid, Gryffindor, Dumbledore, and Flamel returned to the hall."
    )

    def _gl_analysis_reply():
        data = json.loads(analysis_reply(treatment='TRANSLATE').content)
        data['glossary_candidates'] = [
            dict(
                source_text=src,
                type=ctype.value,
                suggested_translation=tr,
                confidence=0.95,
                model_flagged_review=True,
                note=None,
                name_translation_assessment=None,
            )
            for src, ctype, tr in (
                ('McGonagall', ConceptType.PERSON, 'Макгонагалл'),
                ('Hagrid', ConceptType.PERSON, 'Хагрид'),
                ('Gryffindor', ConceptType.ORGANIZATION, 'Гриффиндор'),
                ('Dumbledore', ConceptType.PERSON, 'Дамблдор'),
                ('Flamel', ConceptType.PERSON, 'Фламель'),
            )
        ]
        return FakeReply.of_payload(data)

    # LLM emits ZERO pronunciation_candidates for both chapters!
    replies = [
        _gl_analysis_reply(),
        _gl_analysis_reply(),
        processing_reply(
            (),
            treatment='TRANSLATE',
            translated_text='Профессор Макгонагалл встретила Хагрида и Дамблдора у башни Гриффиндора, а кошка Макгонагалл наблюдала за Фламелем.',
        ),
        processing_reply(
            (),
            treatment='TRANSLATE',
            translated_text='Макгонагалл, Хагрид, Гриффиндор, Дамблдор и Фламель вернулись в зал.',
        ),
    ]
    fake = FakeLLMClient(replies)
    app = build_application(
        settings=AppSettings(
            llm=LLMSettings(
                model='glossary-ipa-e2e',
                api_key='synthetic',
                proxy_mode='direct',
                staged_analysis=False,
            ),
            storage=StorageSettings(data_root=str(tmp_path / 'data')),
        ),
        llm_client=fake,
    )
    try:
        document = store_imported(app, ((ch1_text,), (ch2_text,)))
        ChooseBookConditions(app.book_conditions, app.book_runtime)(
            'book-1',
            action='reanalyze',
            expected_revision=0,
            settings_revision=0,
            confirmed=True,
            pronunciation_help_enabled=True,
            pronunciation_variant='uk',
        )
        await app.analysis.start('book-1')
        tasks = await drain_tasks(app)
        assert all(task.status is TaskStatus.SUCCEEDED for task in tasks), [
            task.last_error for task in tasks
        ]

        # Approve 4 names with user IPA; explicitly SKIP Flamel (remains SUGGESTED -> must never emit IPA).
        approved_ipas = {
            'McGonagall': '/məˈɡɒnəɡəl/',
            'Hagrid': '/ˈhæɡrɪd/',
            'Gryffindor': '/ˈɡrɪfɪndɔː/',
            'Dumbledore': '/ˈdʌmbəldɔː/',
        }
        app.approve_glossary.apply_batch(
            'book-1',
            (
                *(
                    GlossaryDecisionCommand(
                        book_id='book-1',
                        source_text=name,
                        decision=GlossaryDecision.ACCEPT,
                        pronunciation_ipa=ipa,
                    )
                    for name, ipa in approved_ipas.items()
                ),
                GlossaryDecisionCommand(
                    book_id='book-1',
                    source_text='Flamel',
                    decision=GlossaryDecision.SKIP,
                ),
            ),
        )

        run = app.start_processing()(StartProcessingCommand('book-1'))
        await app.processing.start('book-1')
        tasks = await drain_tasks(app)
        assert all(task.status is TaskStatus.SUCCEEDED for task in tasks), [
            task.last_error for task in tasks
        ]

        # Approved glossary IPAs must NEVER leak into LLM requests.
        for request in fake.requests:
            outgoing = request.instructions + request.input_text
            for ipa in approved_ipas.values():
                assert ipa.strip('/') not in outgoing

        with app.unit_of_work.transaction() as tx:
            stored = {item.block_id: item for item in tx.results.list_for_run(run.id)}
            analyses = tx.analyses.list_for_book('book-1')
            concepts = tx.glossary.list_for_book('book-1')

        # Both chapters match all 4 approved names (and never possessive McGonagall’s or SUGGESTED Flamel).
        blocks = tuple(document.blocks())
        for block in blocks:
            forms = [item.form for item in stored[block.id].pronunciation_assistances]
            assert sorted(forms) == sorted(approved_ipas)
            assert 'Flamel' not in forms
            assert all(
                item.evidence.kind == 'glossary_approved'
                and item.evidence.source_id == 'book-glossary'
                for item in stored[block.id].pronunciation_assistances
            )

        # Layout shows each approved glossary name ONCE on first mention (Ch. 1), deduplicated in Ch. 2.
        layout = build_book_layout(LayoutInputs(document, stored, analyses, concepts, 'a2'))
        ch1_ipas = [
            numbered.note.ipa
            for units in layout.chapters[document.sections[0].id].units.values()
            for unit in units
            for numbered in unit.notes
            if numbered.note.ipa
        ]
        ch2_ipas = [
            numbered.note.ipa
            for units in layout.chapters[document.sections[1].id].units.values()
            for unit in units
            for numbered in unit.notes
            if numbered.note.ipa
        ]
        assert set(ch1_ipas) == set(approved_ipas.values())
        assert ch2_ipas == []

        # All IPA signs from approved glossary transcriptions appear in layout.ipa_key.
        key_symbols = {item.symbol for item in layout.ipa_key}
        assert {'ˈ', 'ɡ', 'ə', 'ɒ', 'æ', 'ɪ', 'ɔː', 'ʌ', 'ː'} <= key_symbols

        # Export EPUB and inspect ipa-key.xhtml, pronunciation-sources.json, pronunciation-sources.xhtml.
        target = tmp_path / 'glossary-approved-uk.epub'
        export_doc = replace(
            document,
            metadata=replace(
                document.metadata,
                identifier='urn:uuid:11111111-2222-4333-8444-555555555555',
            ),
        )
        EpubExportWriter().write(
            EpubWriteRequest(
                document=export_doc,
                target_path=str(target),
                block_results=stored,
                layout=layout,
            )
        )
        assert verify_exported_epub(target) == ()

        parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
        with zipfile.ZipFile(target) as archive:
            ipa_key_bytes = next(
                archive.read(name) for name in archive.namelist() if name.endswith('ipa-key.xhtml')
            )
            sources_xhtml_bytes = next(
                archive.read(name)
                for name in archive.namelist()
                if name.endswith('pronunciation-sources.xhtml')
            )
            provenance = json.loads(
                next(
                    archive.read(name)
                    for name in archive.namelist()
                    if name.endswith('pronunciation-sources.json')
                )
            )

        ipa_key_text = ''.join(etree.fromstring(ipa_key_bytes, parser=parser).itertext())
        for sym in ('ˈ', 'ɡ', 'ə', 'ɒ', 'æ', 'ɪ', 'ɔː', 'ʌ', 'ː'):
            assert sym in ipa_key_text

        sources_text = ''.join(etree.fromstring(sources_xhtml_bytes, parser=parser).itertext())
        assert 'Утверждённый глоссарий книги' in sources_text
        assert 'book-glossary' in sources_text
        assert 'GPL' not in sources_text
        assert 'GNU GENERAL PUBLIC LICENSE' not in sources_text

        assert provenance['schema_version'] == 2
        assert provenance['sources'] == [
            {
                'source_id': 'book-glossary',
                'source_version': 'book-glossary:v1',
                'license_id': None,
                'source_uri': None,
            }
        ]
        assert {e['form']: e['display_ipa'] for e in provenance['entries']} == approved_ipas
        assert all(e['source_idx'] == 0 for e in provenance['entries'])

        # Run real epubcheck when installed in the environment (must be 0 fatals / 0 errors / 0 warnings).
        validator = EpubCheckValidator()
        if validator.availability().available:
            report = validator.validate(ExportValidationRequest(epub_path=str(target)))
            assert report.available is True
            assert report.issues == (), f"EPUBCheck reported issues: {report.issues}"
    finally:
        await app.aclose()
