"""Block-level results, retries, and EPUB export (API-01, P4.T3)."""

from __future__ import annotations

from dataclasses import replace
from urllib.parse import quote

import pytest
from lxml import html

from fastapi.testclient import TestClient
from web_scenario import (
    pin_conditions,
    SOURCE_TEXT,
    TRANSLATED_TEXT,
    failed_task,
    glossary_candidate,
    hinted_result,
    repetition_warning,
    start_run,
    store_book,
    store_task,
    translated_result,
)

from linguary.application.book_overview import ResultBlockSummary
from linguary.application.ports.persistence import ExportValidationStatus
from linguary.composition import Application, drain_tasks
from linguary.domain import (
    BlockProcessingResult,
    BlockSegment,
    BlockTreatment,
    BlockType,
    BookStatus,
    DocumentBlock,
    LanguageNote,
    InlineAnnotation,
    InlineAnnotationType,
    ProcessingTask,
    SourceReference,
    TaskStatus,
    TaskType,
)
from linguary.web.routes.export import download_filename
from linguary.web.schemas import ResultBlockResponse


def _plain_source(node) -> str:
    """Reading-unit source with marker links and separators removed and line breaks kept."""
    parts: list[str] = []
    if node.text:
        parts.append(node.text)
    for child in node:
        classes = (child.get("class") or "").split()
        if child.tag == "br":
            parts.append("\n")
        elif child.tag == "a" and "lg-ref" in classes:
            pass
        elif child.tag == "sup" and "lg-ref-sep" in classes:
            pass
        else:
            parts.append(_plain_source(child))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def test_result_exposes_blocks_warnings_and_epubcheck_status(
    client: TestClient, application: Application
) -> None:
    """Result preserves block order and displays warnings and EPUBCheck status."""
    scenario = store_book(
        application,
        status=BookStatus.COMPLETED,
        treatments={
            0: (BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
        },
    )
    block_ids = scenario.block_ids()
    warning = repetition_warning()
    start_run(
        application,
        scenario,
        results=(
            translated_result(block_ids[0], warnings=(warning,)),
            hinted_result(block_ids[1]),
        ),
    )
    with application.unit_of_work.transaction() as uow:
        book = uow.books.get(scenario.book_id)
        assert book is not None
        uow.books.save(
            replace(
                book,
                export_validation_status=ExportValidationStatus.PASSED,
            )
        )

    response = client.get(f"/books/{scenario.book_id}/result")

    assert response.status_code == 200
    body = response.json()
    assert body["book_id"] == scenario.book_id
    assert body["status"] == BookStatus.COMPLETED.value
    assert body["export_validation_status"] == "passed"
    assert body["export_validation_status_label"] == "EPUBCheck пройден"
    assert body["epubcheck_hint"] is None
    assert body["warnings"]["total"] == 1
    assert body["warnings"]["result_warnings"][0]["block_id"] == block_ids[0]
    assert len(body["chapters"]) == 1
    blocks = body["chapters"][0]["blocks"]
    assert [block["block_id"] for block in blocks] == list(block_ids)
    assert blocks[0]["original_text"] == scenario.section().ordered_blocks[0].text
    assert blocks[0]["translated_text"] is not None
    assert blocks[0]["warnings"][0]["kind"] == "repetition"
    assert blocks[1]["translated_text"] is None
    assert blocks[1]["glossary_hints"][0]["original"] == "truth"


def test_result_block_keeps_its_chapter_number_and_planned_treatment(
    client: TestClient, application: Application
) -> None:
    """Individual block is retrieved with its chapter number, treatment, and stored result."""
    scenario = store_book(
        application,
        status=BookStatus.COMPLETED,
        chapters=((SOURCE_TEXT, SOURCE_TEXT), (SOURCE_TEXT,)),
        treatments={1: (BlockTreatment.GLOSSARY_ONLY,)},
    )
    block_id = scenario.block_ids(1)[0]
    start_run(application, scenario, results=(hinted_result(block_id),))

    response = client.get(f"/books/{scenario.book_id}/blocks/{block_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["block_id"] == block_id
    assert body["section_id"] == scenario.section(1).id
    assert body["chapter_number"] == 2
    assert body["treatment"] == BlockTreatment.GLOSSARY_ONLY.value
    assert body["translated_text"] is None
    assert body["glossary_hints"][0]["original"] == "truth"


def test_result_block_without_stored_result_shows_only_its_plan(
    client: TestClient, application: Application
) -> None:
    """Unprocessed block is returned with planned treatment and without result."""
    scenario = store_book(application, status=BookStatus.PROCESSING)
    block_id = scenario.block_ids()[0]
    start_run(application, scenario)

    response = client.get(f"/books/{scenario.book_id}/blocks/{block_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["treatment"] == BlockTreatment.TRANSLATE.value
    assert body["original_text"] == SOURCE_TEXT
    assert body["translated_text"] is None
    assert body["language_notes"] == []
    assert body["warnings"] == []


def test_unknown_book_result_returns_404(client: TestClient) -> None:
    """Unknown book does not resolve into an empty result."""
    response = client.get("/books/unknown/result")

    assert response.status_code == 404


def test_failed_task_retry_returns_pending_task(
    client: TestClient, application: Application
) -> None:
    """Retry clears task error and returns its new state."""
    scenario = store_book(application, status=BookStatus.PROCESSING)
    task = store_task(application, task=failed_task(scenario))

    response = client.post(f"/tasks/{task.id}/retry")

    assert response.status_code == 200
    assert response.json() == {
        "id": task.id,
        "book_id": scenario.book_id,
        "task_type": TaskType.PROCESS_TRANSLATION_UNIT.value,
        "task_type_label": "Обработка главы",
        "scope_id": scenario.section().id,
        "status": TaskStatus.PENDING.value,
        "status_label": "Ожидает выполнения",
        "attempts": 1,
        "is_retryable": False,
    }


def test_unknown_task_retry_returns_404(client: TestClient) -> None:
    """Unknown task retry is distinguished from a state conflict."""
    response = client.post("/tasks/unknown/retry")

    assert response.status_code == 404


def test_regeneration_returns_only_the_target_block(
    client: TestClient, application: Application
) -> None:
    """Regeneration schedules a task and returns fragment of the target block."""
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT)
    block_ids = scenario.block_ids()
    start_run(
        application,
        scenario,
        results=tuple(translated_result(block_id) for block_id in block_ids),
    )

    pin_conditions(application, scenario.book_id)
    response = client.post(
        f"/books/{scenario.book_id}/blocks/{block_ids[0]}/regenerate"
    )

    assert response.status_code == 202
    body = response.json()
    assert body["block_id"] == block_ids[0]
    assert "blocks" not in body
    assert body["regeneration_task"] == {
        "id": "task-1",
        "book_id": scenario.book_id,
        "task_type": TaskType.REGENERATE_BLOCK.value,
        "task_type_label": "Повторная генерация блока",
        "scope_id": block_ids[0],
        "status": TaskStatus.PENDING.value,
        "status_label": "Ожидает выполнения",
        "attempts": 0,
        "is_retryable": False,
    }
    with application.unit_of_work.transaction() as uow:
        run = uow.runs.active_for_book(scenario.book_id)
        assert run is not None
        assert [result.block_id for result in uow.results.list_for_run(run.id)] == list(
            block_ids
        )


def test_regeneration_makes_the_previous_export_stale(
    client: TestClient, application: Application
) -> None:
    """After block modification, prior EPUBCheck status is invalidated."""
    scenario = store_book(application, status=BookStatus.COMPLETED)
    block_ids = scenario.block_ids()
    start_run(
        application,
        scenario,
        results=tuple(translated_result(block_id) for block_id in block_ids),
    )
    with application.unit_of_work.transaction() as uow:
        book = uow.books.get(scenario.book_id)
        assert book is not None
        uow.books.save(
            replace(book, export_validation_status=ExportValidationStatus.PASSED)
        )

    pin_conditions(application, scenario.book_id)
    response = client.post(
        f"/books/{scenario.book_id}/blocks/{block_ids[0]}/regenerate"
    )

    assert response.status_code == 202
    with application.unit_of_work.transaction() as uow:
        book = uow.books.get(scenario.book_id)
        assert book is not None
        assert book.status is BookStatus.PROCESSING
        assert book.export_validation_status is None


def test_html_regeneration_redirects_back_to_the_result_tab(
    client: TestClient, application: Application
) -> None:
    """Browser form does not render a raw HTML fragment or JSON instead of a page."""
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT)
    block_ids = scenario.block_ids()
    start_run(
        application,
        scenario,
        results=tuple(translated_result(block_id) for block_id in block_ids),
    )

    pin_conditions(application, scenario.book_id)
    response = client.post(
        f"/books/{scenario.book_id}/blocks/{block_ids[0]}/regenerate",
        headers={"accept": "text/html"},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == (
        f"/books/{scenario.book_id}/result#block-{block_ids[0]}"
    )


def test_fragment_regeneration_returns_the_updated_result_block(
    client: TestClient, application: Application
) -> None:
    """Frontend receives a single formatted block without reloading the full page."""
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT)
    block_ids = scenario.block_ids()
    start_run(
        application,
        scenario,
        results=tuple(translated_result(block_id) for block_id in block_ids),
    )

    pin_conditions(application, scenario.book_id)
    response = client.post(
        f"/books/{scenario.book_id}/blocks/{block_ids[0]}/regenerate",
        headers={
            "accept": "text/html",
            "x-linguary-fragment": "result-block",
        },
    )

    assert response.status_code == 200
    assert 'data-result-block' in response.text
    assert 'data-regenerate-form' in response.text
    assert "Повторная генерация блока" in response.text
    assert "Ожидает выполнения" in response.text
    assert 'data-active-task="true"' in response.text
    assert "<!doctype html>" not in response.text


def test_regenerating_block_shows_progress_right_after_refresh_is_requested(
    client: TestClient, application: Application
) -> None:
    """Immediately after refresh request, block indicates that regeneration is running (QA-14).

    The block is marked busy, the button is disabled and reflects the in-progress state
    instead of remaining an active button that could easily be clicked again.
    """
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT)
    block_ids = scenario.block_ids()
    start_run(
        application,
        scenario,
        results=tuple(translated_result(block_id) for block_id in block_ids),
    )

    pin_conditions(application, scenario.book_id)
    response = client.post(
        f"/books/{scenario.book_id}/blocks/{block_ids[0]}/regenerate",
        headers={"accept": "text/html", "x-linguary-fragment": "result-block"},
    )

    assert 'aria-busy="true"' in response.text
    assert "<button type=\"submit\" disabled>Обновляется</button>" in response.text
    assert "Блок обновится автоматически" in response.text
    assert 'class="spinner"' in response.text


def test_fragment_result_block_polling_returns_the_current_block(
    client: TestClient, application: Application
) -> None:
    """Polling a single block returns the same partial template without scheduling a task."""
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT)
    block_ids = scenario.block_ids()
    start_run(
        application,
        scenario,
        results=tuple(translated_result(block_id) for block_id in block_ids),
    )

    response = client.get(
        f"/books/{scenario.book_id}/blocks/{block_ids[0]}",
        headers={
            "accept": "text/html",
            "x-linguary-fragment": "result-block",
        },
    )

    assert response.status_code == 200
    assert f'id="block-{block_ids[0]}"' in response.text
    assert 'data-regenerate-form' in response.text
    assert "Задача:" not in response.text
    with application.unit_of_work.transaction() as uow:
        assert uow.tasks.list_for_book(scenario.book_id) == ()


def test_batch_result_block_fragment_uses_one_snapshot_for_requested_groups(
    client: TestClient, application: Application, monkeypatch,
) -> None:
    from lxml import html
    from linguary.web.routes import result as result_route

    scenario, _, _ = _split_result_scenario(application)
    block_ids = scenario.block_ids()
    original_book_result = result_route.book_result
    original_projection = result_route.project_pronunciations
    snapshots = []
    projections = []

    def snapshot(*args):
        snapshots.append(1)
        return original_book_result(*args)

    def project(*args):
        projections.append(1)
        return original_projection(*args)

    monkeypatch.setattr(result_route, "book_result", snapshot)
    monkeypatch.setattr(result_route, "project_pronunciations", project)
    response = client.get(
        f"/books/{scenario.book_id}/blocks",
        params=[("block_id", block_ids[0]), ("block_id", block_ids[1]),
                ("block_id", block_ids[2])],
        headers={"accept": "text/html", "x-linguary-fragment": "result-blocks"},
    )

    assert response.status_code == 200
    tree = html.fromstring(response.text)
    assert tree.get("data-result-blocks") is not None
    assert len(tree.xpath('./article[@data-result-block]')) == 3
    returned_ids = set(tree.xpath('.//form[@data-regenerate-form]/@data-block-id'))
    assert returned_ids == set(block_ids[:3])
    assert len(snapshots) == len(projections) == 1


def test_batch_result_block_fragment_rejects_more_than_128_ids_without_reflection(
    client: TestClient,
) -> None:
    marker = "private-block-id"
    response = client.get(
        "/books/unknown/blocks",
        params=[("block_id", marker)] * 129,
        headers={"accept": "text/html", "x-linguary-fragment": "result-blocks"},
    )

    assert response.status_code == 422
    assert marker not in response.text
    assert "Некорректный список блоков." in response.text


def test_batch_result_block_fragment_rejects_id_over_512_characters_without_reflection(
    client: TestClient,
) -> None:
    marker = "x" * 513
    response = client.get(
        "/books/unknown/blocks",
        params={"block_id": marker},
        headers={"accept": "text/html", "x-linguary-fragment": "result-blocks"},
    )

    assert response.status_code == 422
    assert marker not in response.text
    assert "Некорректный список блоков." in response.text


def test_unknown_block_regeneration_returns_404(
    client: TestClient, application: Application
) -> None:
    """Regeneration of an unknown block does not schedule a background task."""
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT)
    start_run(application, scenario)

    pin_conditions(application, scenario.book_id)
    response = client.post(
        f"/books/{scenario.book_id}/blocks/unknown/regenerate"
    )

    assert response.status_code == 404
    with application.unit_of_work.transaction() as uow:
        assert uow.tasks.list_for_book(scenario.book_id) == ()


def test_export_is_rejected_with_unfinished_mandatory_task(
    client: TestClient, application: Application
) -> None:
    """Pending mandatory task prevents scheduling export with `409`."""
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT)
    start_run(
        application,
        scenario,
        results=tuple(
            translated_result(block_id) for block_id in scenario.block_ids()
        ),
    )
    store_task(
        application,
        task=ProcessingTask(
            id="task-processing",
            book_id=scenario.book_id,
            task_type=TaskType.PROCESS_TRANSLATION_UNIT,
            scope_id=scenario.section().id,
        ),
    )

    response = client.post(f"/books/{scenario.book_id}/export")

    assert response.status_code == 409
    assert "незавершённые обязательные задачи" in response.json()["detail"]
    with application.unit_of_work.transaction() as uow:
        export_tasks = [
            task
            for task in uow.tasks.list_for_book(scenario.book_id)
            if task.task_type is TaskType.EXPORT_BOOK
        ]
    assert export_tasks == []


async def test_html_result_header_tracks_export_until_download_is_available(
    client: TestClient, application: Application
) -> None:
    """Result header displays EPUB assembly and subsequently a download link."""
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT)
    start_run(
        application,
        scenario,
        results=tuple(
            translated_result(block_id) for block_id in scenario.block_ids()
        ),
    )

    started = client.post(f"/books/{scenario.book_id}/export")
    pending = client.get(
        f"/books/{scenario.book_id}/result",
        headers={
            "accept": "text/html",
            "x-linguary-fragment": "result-header",
        },
    )
    await drain_tasks(application)
    completed = client.get(
        f"/books/{scenario.book_id}/result",
        headers={
            "accept": "text/html",
            "x-linguary-fragment": "result-header",
        },
    )

    assert started.status_code == 202
    assert "Сборка EPUB: Ожидает выполнения" in pending.text
    assert "Скачать EPUB" not in pending.text
    assert "Скачать EPUB" in completed.text
    assert f"/books/{scenario.book_id}/download" in completed.text


async def test_download_serves_epub_only_after_successful_export(
    client: TestClient, application: Application
) -> None:
    """Before completion download is rejected; once ready, an EPUB attachment is served."""
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT)
    start_run(
        application,
        scenario,
        results=tuple(
            translated_result(block_id) for block_id in scenario.block_ids()
        ),
    )

    started = client.post(f"/books/{scenario.book_id}/export")
    pending_download = client.get(f"/books/{scenario.book_id}/download")
    finished = await drain_tasks(application)
    download = client.get(f"/books/{scenario.book_id}/download")

    assert started.status_code == 202
    assert started.json()["task_type"] == TaskType.EXPORT_BOOK.value
    assert pending_download.status_code == 409
    assert [task.status for task in finished] == [TaskStatus.SUCCEEDED]
    assert download.status_code == 200
    assert download.headers["content-type"] == "application/epub+zip"
    assert "attachment" in download.headers["content-disposition"]
    assert download.content.startswith(b"PK")


async def test_repeated_export_replaces_the_completed_task(
    client: TestClient, application: Application
) -> None:
    """Completed idempotency key does not prevent building the EPUB again."""
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT)
    start_run(
        application,
        scenario,
        results=tuple(
            translated_result(block_id) for block_id in scenario.block_ids()
        ),
    )
    first = client.post(f"/books/{scenario.book_id}/export")
    await drain_tasks(application)

    second = client.post(f"/books/{scenario.book_id}/export")

    assert first.json()["id"] == "task-1"
    assert second.status_code == 202
    assert second.json()["id"] == "task-2"
    assert client.get(f"/books/{scenario.book_id}/download").status_code == 409


def test_unknown_book_download_returns_404(client: TestClient) -> None:
    """Downloading an unknown book returns `404`."""
    response = client.get("/books/unknown/download")

    assert response.status_code == 404


async def test_download_is_named_after_the_book_and_target_language(
    client: TestClient, application: Application
) -> None:
    """Downloaded book is named after book title and target language rather than `translated.epub`."""
    scenario = store_book(
        application, status=BookStatus.READY_TO_EXPORT, title="The Keeper's Light"
    )
    start_run(
        application,
        scenario,
        results=tuple(
            translated_result(block_id) for block_id in scenario.block_ids()
        ),
    )
    client.post(f"/books/{scenario.book_id}/export")
    await drain_tasks(application)

    download = client.get(f"/books/{scenario.book_id}/download")

    assert download.status_code == 200
    disposition = download.headers["content-disposition"]
    expected = quote("The Keeper's Light (ru).epub")
    assert f"filename*=utf-8''{expected}" in disposition
    assert "translated.epub" not in disposition


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        pytest.param("The Keeper's Light", "The Keeper's Light (ru).epub", id="plain"),
        pytest.param("../../etc/passwd", "etc passwd (ru).epub", id="path-like"),
        pytest.param('A: "B"?\n', "A B (ru).epub", id="reserved-characters"),
        pytest.param(" ... ", "book (ru).epub", id="nothing-left"),
    ],
)
def test_download_filename_is_safe_for_the_file_system(title: str, expected: str) -> None:
    """Title from EPUB metadata does not break the filename beyond a single filename."""
    assert download_filename(title, "ru") == expected


def test_result_block_shows_footnote_marker_as_the_original_label() -> None:
    """Result screen displays footnote reference identically to the original label (QA-08)."""
    text = "Her face.[1] A pity."
    block = DocumentBlock.create(
        document_id="book-1",
        section_id="section-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text=text,
        source_reference=SourceReference(
            resource_path="chapter1.xhtml", structural_path="/body/p[1]"
        ),
        inline_annotations=(
            InlineAnnotation(
                type=InlineAnnotationType.FOOTNOTE_REFERENCE,
                start=text.index("[1]"),
                end=text.index("[1]") + 3,
                target="chapter1.xhtml#fn1",
            ),
        ),
    )
    result = BlockProcessingResult(
        block_id=block.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Её лицо.[^1] Жаль.",
    )

    response = ResultBlockResponse.of_block(
        ResultBlockSummary(
            block=block,
            chapter_number=1,
            treatment=BlockTreatment.TRANSLATE,
            result=result,
        )
    )

    assert response.translated_text == "Её лицо.[1] Жаль."


def test_result_api_returns_units_per_block(client: TestClient, application: Application) -> None:
    """Each block carries the chapter layout's units. Grammar and idiom add no note label."""
    from linguary.application.book_overview import ResultChapterSummary
    from linguary.application.layout.book import ChapterLayout
    from linguary.domain.content_plan import (
        ContentEvidence,
        ContentPlan,
        ContextFact,
        Difficulty,
        HelpEvidence,
        RequiredPoint,
        SourceAnchor,
        artifact_key,
    )
    from linguary.web.schemas import ResultChapterResponse

    text = "“hello,” she said softly."
    poem = "Twinkle."
    scenario = store_book(
        application,
        status=BookStatus.COMPLETED,
        chapters=((text, poem),),
        glossary_candidates={
            0: (
                glossary_candidate(
                    candidate_id="candidate-alice",
                    source_text="Alice",
                    suggested_translation="Алиса",
                ),
            ),
        },
    )
    paragraph, verse = scenario.section().ordered_blocks
    verse = replace(verse, type=BlockType.POEM)
    section = scenario.section()
    document = replace(scenario.document, sections=(replace(section, blocks=(paragraph, verse)),))
    hello = text.index("hello")
    softly_at = text.index("softly")
    spoken = "“hello,”"
    note = LanguageNote(
        id="ln-hello",
        block_id=paragraph.id,
        original_excerpt="hello",
        note="Пояснение.",
    )
    note_key = artifact_key(
        "language_note.note",
        paragraph.id,
        {
            "original_excerpt": note.original_excerpt,
            "note": note.note,
            "translated_excerpt": note.translated_excerpt,
        },
    )
    grammar = Difficulty(
        "d-grammar",
        (SourceAnchor(paragraph.id, hello, hello + len("hello"), "hello"),),
        paragraph.id,
        "grammar",
        "useful",
        "explanation",
        (RequiredPoint("p-grammar", "Explain the form"),),
    )
    idiom = Difficulty(
        "d-idiom",
        (SourceAnchor(paragraph.id, softly_at, softly_at + len("softly"), "softly"),),
        paragraph.id,
        "idiom",
        "useful",
        "explanation",
        (RequiredPoint("p-idiom", "Explain the phrase"),),
    )
    speaker_anchor = SourceAnchor(paragraph.id, text.index(spoken), text.index(spoken) + len(spoken), spoken)
    speaker = ContextFact(
        "speaker-alice",
        "speaker",
        (speaker_anchor,),
        speaker_anchor,
        "Alice",
        "inferred",
    )
    plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(grammar, idiom),
        context_facts=(speaker,),
    )
    evidences = (
        HelpEvidence("d-grammar", "p-grammar", "language_note.note", paragraph.id, note_key, note.note),
        HelpEvidence("d-idiom", "p-idiom", "language_note.note", paragraph.id, note_key, note.note),
    )
    with application.unit_of_work.transaction() as uow:
        analysis = uow.analyses.get_for_section(scenario.book_id, section.id)
        assert analysis is not None
        uow.documents.save(document)
        uow.analyses.save(scenario.book_id, replace(analysis, content_plan=plan))
    start_run(
        application,
        scenario,
        results=(
            replace(
                translated_result(paragraph.id),
                language_notes=(note,),
                content_evidence=ContentEvidence(plan.sha256, evidences, version=3),
            ),
            translated_result(verse.id),
        ),
    )

    body = client.get(f"/books/{scenario.book_id}/result").json()
    chapter = body["chapters"][0]
    assert "groups" not in chapter
    blocks = {block["block_id"]: block for block in chapter["blocks"]}
    spoken = blocks[paragraph.id]["units"]
    assert spoken == [{
        "start": 0,
        "end": len(text),
        "original": text,
        "translation": TRANSLATED_TEXT,
        "speaker": "Алиса",
        "notes": [{
            "number": 1,
            "marker_label": "1",
            "labels": [],
            "term": None,
            "ipa": None,
            "ipa_form": None,
            "variant": None,
            "body": ["Пояснение."],
            "body_language": None,
            "marker_end": hello + len("hello"),
            "is_standalone_ipa": False,
        }],
        "continues": False,
        "ends_paragraph": True,
        "lines": False,
    }]
    assert spoken[0]["notes"][0]["labels"] != ["Грамматика., Идиома."]
    assert blocks[verse.id]["units"] == [{
        "start": 0,
        "end": len(poem),
        "original": poem,
        "translation": TRANSLATED_TEXT,
        "speaker": None,
        "notes": [],
        "continues": False,
        "ends_paragraph": True,
        "lines": True,
    }]
    polled = client.get(f"/books/{scenario.book_id}/blocks/{paragraph.id}").json()
    assert polled["units"] == spoken
    assert "member_block_ids" not in polled
    assert "member_blocks" not in polled

    bare = ResultBlockSummary(block=paragraph, chapter_number=1)
    without_layout = ResultChapterResponse.of_chapter(ResultChapterSummary(
        section_id=section.id, chapter_number=1, title="Chapter", blocks=(bare,), layout=None,
    ))
    omitted = ResultChapterResponse.of_chapter(ResultChapterSummary(
        section_id=section.id,
        chapter_number=1,
        title="Chapter",
        blocks=(bare,),
        layout=ChapterLayout(section.id, 1, {}, (), ()),
    ))
    assert without_layout.blocks[0].units == ()
    assert omitted.blocks[0].units == ()


def test_regenerate_block_still_works(client: TestClient, application: Application) -> None:
    """Regeneration still enqueues the same block and returns that block, not a group."""
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT)
    block_id = scenario.block_ids()[0]
    text = scenario.section().ordered_blocks[0].text
    start_run(
        application,
        scenario,
        results=tuple(translated_result(identifier) for identifier in scenario.block_ids()),
    )
    pin_conditions(application, scenario.book_id)

    response = client.post(f"/books/{scenario.book_id}/blocks/{block_id}/regenerate")

    assert response.status_code == 202
    body = response.json()
    assert body["block_id"] == block_id
    assert "member_block_ids" not in body
    assert "member_blocks" not in body
    assert "groups" not in body
    assert body["units"] == [{
        "start": 0,
        "end": len(text),
        "original": text,
        "translation": TRANSLATED_TEXT,
        "speaker": None,
        "notes": [],
        "continues": False,
        "ends_paragraph": True,
        "lines": False,
    }]
    assert body["regeneration_task"]["task_type"] == TaskType.REGENERATE_BLOCK.value
    assert body["regeneration_task"]["scope_id"] == block_id
    assert body["regeneration_task"]["status"] == TaskStatus.PENDING.value


def test_mixed_block_shows_translation_only_under_translated_unit(
    client: TestClient, application: Application,
) -> None:
    """An untranslated unit stays empty and does not inherit the block's joined translation."""
    text = "Plain words. Clear words."
    assert (text[:12], text[12:]) == ("Plain words.", " Clear words.")
    scenario = store_book(application, status=BookStatus.COMPLETED, chapters=((text,),))
    block = scenario.section().ordered_blocks[0]
    segmented = replace(block, segments=(
        BlockSegment(0, 12, 0),
        BlockSegment(12, len(text), 1),
    ))
    section = scenario.section()
    document = replace(scenario.document, sections=(replace(section, blocks=(segmented,)),))
    joined = "Ясные слова."
    with application.unit_of_work.transaction() as uow:
        uow.documents.save(document)
    start_run(application, scenario, results=(BlockProcessingResult(
        segmented.id,
        BlockTreatment.TRANSLATE,
        translated_text=joined,
        segment_treatments=(BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE),
        segment_translations=(None, joined),
    ),))

    body = client.get(f"/books/{scenario.book_id}/blocks/{segmented.id}").json()
    book = client.get(f"/books/{scenario.book_id}/result").json()

    assert body["translated_text"] == joined
    assert [(unit["start"], unit["end"], unit["original"], unit["translation"]) for unit in body["units"]] == [
        (0, 12, "Plain words.", None),
        (13, len(text), "Clear words.", joined),
    ]
    assert body["units"][0]["translation"] is None
    assert [unit["continues"] for unit in body["units"]] == [False, True]
    assert [unit["ends_paragraph"] for unit in body["units"]] == [False, True]
    assert book["chapters"][0]["blocks"][0]["units"] == body["units"]


def _split_result_scenario(application):
    from linguary.domain.learning import FragmentAssistance
    from linguary.domain.content_plan import SourceAnchor

    parts = ("  Hard phrase. ", "Simple sentence. Hard phrase.\n", "Separate.", "Other.")
    scenario = store_book(application, status=BookStatus.READY_TO_EXPORT, chapters=(parts,))
    section = scenario.section()
    blocks = tuple(replace(block, attributes={"split_group": "paragraph"}) if index in (0, 1, 3)
                   else block for index, block in enumerate(section.blocks))
    document = replace(scenario.document, sections=(replace(section, blocks=blocks),))
    with application.unit_of_work.transaction() as uow:
        analysis = uow.analyses.get_for_section(scenario.book_id, section.id)
        assert analysis is not None
        uow.documents.save(document)
        uow.analyses.save(scenario.book_id, analysis)
    scenario = replace(scenario, document=document)
    results = []
    for index, block in enumerate(blocks):
        items = ()
        if index < 2:
            start = block.text.index("Hard phrase")
            items = (FragmentAssistance(difficulty_id=f"difficulty-{index}", point_ids=(f"point-{index}",),
                      kind="lexical_hint", text=f"Help {index}",
                      anchors=(SourceAnchor(block.id, start, start + 11, "Hard phrase"),)),)
        results.append(replace(translated_result(block.id), fragment_assistances=items))
    start_run(application, scenario, results=results)
    return scenario, tuple(results), "".join(parts[:2])


def test_result_groups_only_adjacent_parts_and_keeps_exact_occurrences(client, application):
    scenario, _, original = _split_result_scenario(application)
    ids = scenario.block_ids()
    texts = [block.text for block in scenario.section().ordered_blocks]
    body = client.get(f"/books/{scenario.book_id}/result").json()
    blocks = body["chapters"][0]["blocks"]
    assert "groups" not in body["chapters"][0]
    assert [block["block_id"] for block in blocks] == list(ids)
    assert [block["original_text"] for block in blocks] == texts
    assert original not in {block["original_text"] for block in blocks}
    assert blocks[0]["fragment_assistance"][0]["anchors"][0] == {
        "block_id": ids[0], "start": 2, "end": 13, "quote": "Hard phrase"}
    assert blocks[1]["fragment_assistance"][0]["anchors"][0] == {
        "block_id": ids[1], "start": 17, "end": 28, "quote": "Hard phrase"}
    assert blocks[2]["fragment_assistance"] == []
    assert blocks[3]["fragment_assistance"] == []
    page = html.fromstring(client.get(f"/books/{scenario.book_id}/result", headers={"accept": "text/html"}).text)
    assert 'class="fragment-assistance"' not in html.tostring(page, encoding=str)
    for index in (0, 1):
        article = page.xpath('//article[@data-result-block]')[index]
        source = article.xpath('.//p[@class="lg-src"]')[0]
        notes = article.xpath('.//ol[@class="lg-notes"]')[0]
        assert _plain_source(source) == texts[index].rstrip(" \t\r\n")
        assert f"Help {index}" in notes.text_content()
        assert list(source.getparent()).index(source) < list(notes.getparent()).index(notes)
    for block_id, block in zip(ids[:2], blocks[:2], strict=True):
        polled = client.get(f"/books/{scenario.book_id}/blocks/{block_id}")
        assert polled.json()["block_id"] == block_id
        assert "member_block_ids" not in polled.json()
        assert polled.json()["original_text"] == block["original_text"]
        assert polled.json()["fragment_assistance"] == block["fragment_assistance"]


def test_unresolved_kind_stays_in_json_and_the_page_omits_the_placeholder(client, application):
    scenario, results, original = _split_result_scenario(application)
    item = replace(results[1].fragment_assistances[0], kind="unresolved", text=None)
    with application.unit_of_work.transaction() as uow:
        uow.results.replace_results(scenario.run_id, [results[0], replace(results[1], fragment_assistances=(item,)), *results[2:]])
    response = client.get(f"/books/{scenario.book_id}/blocks/{scenario.block_ids()[1]}")
    body = response.json()
    assert body["block_id"] == scenario.block_ids()[1]
    assert "member_block_ids" not in body
    assert body["original_text"] == scenario.section().ordered_blocks[1].text
    assert body["original_text"] != original
    assert body["fragment_assistance"][0]["kind"] == "unresolved"
    assert body["fragment_assistance"][0]["text"] is None
    page = client.get(f"/books/{scenario.book_id}/result", headers={"accept": "text/html"}).text
    rendered = html.fromstring(page)
    second = rendered.xpath('//article[@data-result-block]')[1]
    assert 'data-kind="unresolved"' not in page
    assert "Трудность пока не объяснена" not in page
    assert "Help 1" not in second.text_content()
    assert _plain_source(second.xpath('.//p[@class="lg-src"]')[0]) == scenario.section().ordered_blocks[1].text.rstrip(" \t\r\n")


@pytest.mark.parametrize("failed", [False, True], ids=["updated", "failed"])
def test_group_polling_preserves_siblings_during_member_regeneration(client, application, failed):
    scenario, results, original = _split_result_scenario(application)
    ids = scenario.block_ids()
    pin_conditions(application, scenario.book_id)
    headers = {"accept": "text/html", "x-linguary-fragment": "result-block"}
    own_text = scenario.section().ordered_blocks[1].text
    pending = client.post(f"/books/{scenario.book_id}/blocks/{ids[1]}/regenerate", headers=headers)
    assert pending.status_code == 200, pending.text
    pending_tree = html.fromstring(pending.text)
    assert _plain_source(pending_tree.xpath('.//p[@class="lg-src"]')[0]) == own_text.rstrip(" \t\r\n")
    assert original not in pending_tree.text_content()
    assert f'id="block-{ids[0]}"' not in pending.text
    assert 'class="fragment-assistance"' not in pending.text
    assert "Help 1" in pending_tree.text_content()
    assert "Help 0" not in pending_tree.text_content()
    assert 'data-active-task="true"' in pending.text
    with application.unit_of_work.transaction() as uow:
        task = next(task for task in uow.tasks.list_for_book(scenario.book_id)
                    if task.task_type is TaskType.REGENERATE_BLOCK)
        uow.tasks.save(replace(task, status=TaskStatus.FAILED if failed else TaskStatus.SUCCEEDED,
                               last_error=failed_task(scenario).last_error if failed else None))
        if not failed:
            updated = replace(results[1], fragment_assistances=(replace(results[1].fragment_assistances[0], text="Updated help"),))
            uow.results.replace_results(scenario.run_id, [results[0], updated, *results[2:]])
    helps = ("Help 0", "Help 1" if failed else "Updated help")
    for index, block_id in enumerate(ids[:2]):
        block_text = scenario.section().ordered_blocks[index].text
        response = client.get(f"/books/{scenario.book_id}/blocks/{block_id}", headers=headers)
        rendered = html.fromstring(response.text)
        assert response.status_code == 200
        assert _plain_source(rendered.xpath('.//p[@class="lg-src"]')[0]) == block_text.rstrip(" \t\r\n")
        assert original not in rendered.text_content()
        assert 'data-active-task="true"' not in response.text
        assert 'class="fragment-assistance"' not in response.text
        assert helps[index] in rendered.text_content()
        assert helps[1 - index] not in rendered.text_content()
        assert f'id="block-{block_id}"' in response.text
        assert f'id="block-{ids[1 - index]}"' not in response.text
        block = client.get(f"/books/{scenario.book_id}/blocks/{block_id}").json()
        assert block["block_id"] == block_id
        assert "member_block_ids" not in block
        assert block["original_text"] == block_text
        anchors = results[index].fragment_assistances[0].anchors
        assert [item["anchors"] for item in block["fragment_assistance"]] == [[
            {"block_id": anchor.block_id, "start": anchor.start, "end": anchor.end,
             "quote": anchor.quote} for anchor in anchors
        ]]


@pytest.fixture
def application(configured_application):
    return configured_application


@pytest.fixture
def client(configured_client):
    return configured_client


@pytest.mark.parametrize('fragment', ['book', 'html', 'block', 'result-header'])
def test_result_tasks_are_loaded_once_without_per_member_reads(
    client, application, monkeypatch, fragment,
):
    """Result and group polling share one task batch; header polling skips block states."""
    from linguary.web.routes import result as result_route

    scenario, _, _ = _split_result_scenario(application)
    ids = scenario.block_ids()
    for index, task_status in enumerate((TaskStatus.PENDING, TaskStatus.FAILED, TaskStatus.SUCCEEDED)):
        store_task(application, task=ProcessingTask(
            id=f'regeneration-{index}', book_id=scenario.book_id,
            task_type=TaskType.REGENERATE_BLOCK, scope_id=ids[index], status=task_status,
            last_error=failed_task(scenario).last_error if task_status is TaskStatus.FAILED else None,
        ))
    with application.unit_of_work.transaction() as tx:
        repository_type = type(tx.tasks)
    original_list = repository_type.list_for_book
    batches = []

    def list_once(repository, book_id):
        batches.append(book_id)
        return original_list(repository, book_id)

    def no_individual_read(*args, **kwargs):
        raise AssertionError('Result must not load task states per block')

    monkeypatch.setattr(repository_type, 'list_for_book', list_once)
    monkeypatch.setattr(repository_type, 'find_by_identity', no_individual_read)
    headers = {}
    endpoint = f'/books/{scenario.book_id}/result'
    if fragment == 'result-header':
        monkeypatch.setattr(result_route, '_regeneration_tasks', no_individual_read)
        headers = {'accept': 'text/html', 'x-linguary-fragment': fragment}
    elif fragment == 'block':
        endpoint = f'/books/{scenario.book_id}/blocks/{ids[0]}'
    elif fragment == 'html':
        headers = {'accept': 'text/html'}
    response = client.get(endpoint, headers=headers)
    assert response.status_code == 200
    assert batches == [scenario.book_id]
    if fragment == 'result-header':
        assert 'data-result-header' in response.text
        assert 'data-result-block' not in response.text
    elif fragment == 'html':
        assert 'data-result-block' in response.text
    else:
        blocks = [response.json()] if fragment == 'block' else response.json()['chapters'][0]['blocks']
        tasks = {block['block_id']: block['regeneration_task'] for block in blocks}
        assert tasks[ids[0]]['status'] == 'pending'
        if fragment == 'block':
            assert set(tasks) == {ids[0]}
        else:
            assert tasks[ids[1]]['status'] == 'failed'
            if fragment == 'book':
                assert tasks[ids[2]] is None
                assert tasks[ids[3]] is None


def _pronunciation_results(application):
    from linguary.domain.content_plan import SourceAnchor
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    scenario = store_book(application, status=BookStatus.COMPLETED, chapters=(('zorph',), ('zorph',)))
    results = []
    for section in scenario.document.ordered_sections:
        block, = section.ordered_blocks
        item = PronunciationAssistance(SourceAnchor(block.id, 0, 5, 'zorph'), 'zorph', 'zɔːp', 'uk', f'ph-synthetic-{block.id}',
            PronunciationEvidence('private-source', 'private-version', 'entry-1', 'private-sense', 'verb',
                                  'zorph', 'zɔːp', 'Invented test data'))
        results.append(BlockProcessingResult(block_id=block.id, treatment=BlockTreatment.READ_AS_IS,
                                             pronunciation_assistances=(item,)))
    start_run(application, scenario, results=tuple(reversed(results)))
    return scenario


def test_pronunciation_notices_route_is_offline_and_allowlisted(client, monkeypatch):
    import socket
    from linguary.adapters.pronunciation.source import SOURCE_VERSION
    from linguary.composition import container

    def no_network(*args, **kwargs):
        raise AssertionError('Source notices must not use the network')

    monkeypatch.setattr(socket, 'create_connection', no_network)
    response = client.get('/pronunciation-sources')
    assert response.status_code == 200
    assert response.headers['content-type'] == 'text/plain; charset=utf-8'
    assert SOURCE_VERSION in response.text
    assert all(text in response.text for text in ('MIT License', 'CC-BY-SA-4.0', 'en_UK.tsv.gz', 'en_US.txt.gz'))
    assert 'GNU GENERAL PUBLIC LICENSE' not in response.text
    assert 'GPL-3.0' not in response.text
    assert client.get('/pronunciation-sources?filename=/etc/passwd&url=https://example.com').text == response.text
    assert client.get('/pronunciation-sources/manifest.json').status_code == 404
    from linguary.adapters.epub import pronunciation_notices
    with monkeypatch.context() as corrupt:
        corrupt.setitem(pronunciation_notices._NOTICE_HASHES, 'NOTICE.md', '0' * 64)
        assert client.get('/pronunciation-sources').status_code == 503

    def unavailable():
        raise OSError('/private/internal/LICENSES.txt')

    monkeypatch.setattr(container, 'load_pronunciation_source_notices', unavailable, raising=False)
    failed = client.get('/pronunciation-sources')
    assert failed.status_code == 503
    assert '/private/' not in failed.text


def test_pronunciation_sources_link_follows_the_ipa_key_without_attribution(client, application):
    from lxml import html

    scenario = _pronunciation_results(application)
    block_id = scenario.block_ids()[0]
    with application.unit_of_work.transaction() as tx:
        result = tx.results.get(scenario.run_id, block_id)
        item, = result.pronunciation_assistances
        tx.results.replace_results(scenario.run_id, [replace(result, pronunciation_assistances=(replace(
            item, evidence=replace(item.evidence, attribution='<script id="source-injection">bad</script>'),
        ),))])
    response = client.get(f'/books/{scenario.book_id}/result', headers={'accept': 'text/html'})
    assert response.status_code == 200
    tree = html.fromstring(response.text)
    assert not tree.xpath('//script[@id="source-injection"]')
    assert 'source-injection' not in response.text
    links = tree.xpath('//table[@class="lg-key"]/following-sibling::p[1]/a[@class="pronunciation-source-notices"]')
    assert len(links) == 1 and links[0].get('href').endswith('/pronunciation-sources')


def test_result_page_links_pronunciation_sources_and_hides_attribution(client, application):
    scenario = _pronunciation_results(application)
    response = client.get(f'/books/{scenario.book_id}/result', headers={'accept': 'text/html'})
    assert response.status_code == 200
    tree = html.fromstring(response.text)
    link, = tree.xpath('//a[@class="pronunciation-source-notices"]')
    assert link.get('href').endswith('/pronunciation-sources')
    assert '/zɔːp/' in response.text
    assert 'Invented test data' not in response.text and 'entry-1' not in response.text
    assert 'private-' not in response.text


def test_pronunciation_result_and_fragment_contract(client, application, monkeypatch):
    from linguary.web.routes import result as route
    captured = []
    original_render = route.render

    def render(*args, **kwargs):
        captured.append(kwargs.get('block') or kwargs.get('data'))
        return original_render(*args, **kwargs)

    monkeypatch.setattr(route, 'render', render)
    scenario = _pronunciation_results(application)
    full = client.get(f'/books/{scenario.book_id}/result').json()
    primary = full['chapters'][0]['blocks'][0]['pronunciation_assistances'][0]
    repeated = full['chapters'][1]['blocks'][0]['pronunciation_assistances'][0]
    assert primary['is_primary'] is True and repeated['is_primary'] is False
    assert primary['hint_id'] == repeated['hint_id']
    assert primary['source_ref'] == 'entry-1' and primary['source_label'] == 'Invented test data'
    assert 'private-' not in str(full)
    identifier = scenario.block_ids(1)[0]
    fragment = client.get(f'/books/{scenario.book_id}/blocks/{identifier}').json()
    assert fragment['pronunciation_assistances'] == [repeated]
    assert 'member_blocks' not in fragment
    response = client.get(f'/books/{scenario.book_id}/blocks/{identifier}',
                          headers={'accept': 'text/html', 'x-linguary-fragment': 'result-block'})
    assert response.status_code == 200
    assert captured[-1].model_dump(mode='json')['pronunciation_assistances'] == [repeated]
    assert fragment['original_text'] == 'zorph'


def test_pronunciation_fragment_uses_book_snapshot(client, application, monkeypatch):
    from linguary.web.routes import result as route
    scenario = _pronunciation_results(application)
    identifier = scenario.block_ids(1)[0]
    store_task(application, task=ProcessingTask(id='pronunciation-regeneration', book_id=scenario.book_id,
        task_type=TaskType.REGENERATE_BLOCK, scope_id=identifier))
    original = route.book_result
    snapshots = []

    def snapshot(*args):
        summary = original(*args)
        snapshots.append(summary)
        with application.unit_of_work.transaction() as tx:
            tx.results.replace_results(scenario.run_id, [BlockProcessingResult(
                block_id=scenario.block_ids()[0], treatment=BlockTreatment.READ_AS_IS)])
        return summary

    monkeypatch.setattr(route, 'book_result', snapshot)
    response = client.get(f'/books/{scenario.book_id}/blocks/{identifier}')
    assert response.status_code == 200 and len(snapshots) == 1
    assert response.json()['pronunciation_assistances'][0]['is_primary'] is False
    assert response.json()['regeneration_task']['id'] == 'pronunciation-regeneration'


GROUPS_HEADERS = {'accept': 'text/html', 'x-linguary-fragment': 'result-groups'}


def _groups_tree(client, scenario):
    from lxml import html
    response = client.get(f'/books/{scenario.book_id}/result', headers=GROUPS_HEADERS)
    assert response.status_code == 200
    tree = html.fromstring(response.text)
    assert tree.get('data-result-page') is not None
    assert tree.get('data-result-url') == f'/books/{scenario.book_id}/result'
    assert tree.get('data-blocks-url') == f'/books/{scenario.book_id}/blocks'
    for link in tree.xpath('.//a[@class="lg-ref"]'):
        assert len(tree.xpath('//*[@id=$target]', target=link.get('href')[1:])) == 1
    return tree


def test_result_groups_fragment_matches_full_book_snapshot(client, application, monkeypatch):
    from lxml import html
    from linguary.web.routes import result as route
    from linguary.web import schemas

    scenario = _pronunciation_results(application)
    endpoint = f'/books/{scenario.book_id}/result'
    full = html.fromstring(client.get(endpoint, headers={'accept': 'text/html'}).text)
    expected, = full.xpath('//*[@data-result-page]')
    original = route.book_result
    original_projection = schemas.project_pronunciations
    snapshots, projections = [], []

    def snapshot(*args):
        summary = original(*args)
        snapshots.append(summary)
        with application.unit_of_work.transaction() as tx:
            results = tx.results.list_for_run(scenario.run_id)
            tx.results.replace_results(scenario.run_id, [
                replace(result, pronunciation_assistances=()) if result.block_id == scenario.block_ids()[0]
                else result for result in results])
        return summary

    def project(*args, **kwargs):
        projections.append(1)
        return original_projection(*args, **kwargs)

    monkeypatch.setattr(route, 'book_result', snapshot)
    monkeypatch.setattr(schemas, 'project_pronunciations', project)
    actual = _groups_tree(client, scenario)
    assert len(snapshots) == len(projections) == 1
    assert html.tostring(actual, with_tail=False) == html.tostring(expected, with_tail=False)
    refreshed = _groups_tree(client, scenario)
    assert not refreshed.xpath('.//a[@class="pronunciation-repeat"]')
    assert len(refreshed.xpath('.//span[@class="lg-ipa"]')) == 1


def test_pronunciation_groups_refresh_leaves_the_later_blocks_own_ipa_note(client, application):
    scenario = _pronunciation_results(application)
    before = _groups_tree(client, scenario)
    old_item = before.xpath('.//span[@class="lg-ipa"]/ancestor::span[contains(@class, "lg-ipa-item")][1]')[0]
    old_id = old_item.get('id')
    assert old_id is not None
    with application.unit_of_work.transaction() as tx:
        results = tx.results.list_for_run(scenario.run_id)
        tx.results.replace_results(scenario.run_id, [
            replace(result, pronunciation_assistances=()) if result.block_id == scenario.block_ids()[0]
            else result for result in results])
    after = _groups_tree(client, scenario)
    item, = after.xpath('.//span[@class="lg-ipa"]/ancestor::span[contains(@class, "lg-ipa-item")][1]')
    assert item.get('id') is not None and item.get('id') != old_id
    assert item.xpath('ancestor::article')[0].get('id') == f'block-{scenario.block_ids(1)[0]}'
    assert not after.xpath('.//a[@class="pronunciation-repeat"]')


def test_pronunciation_groups_refresh_restores_each_blocks_own_ipa_note(client, application):
    scenario = _pronunciation_results(application)
    with application.unit_of_work.transaction() as tx:
        results = tx.results.list_for_run(scenario.run_id)
        tx.results.replace_results(scenario.run_id, [
            replace(result, pronunciation_assistances=()) if result.block_id == scenario.block_ids()[0]
            else result for result in results])
    before = _groups_tree(client, scenario)
    assert before.xpath('.//span[@class="lg-ipa"]')[0].xpath('ancestor::article')[0].get('id') == f'block-{scenario.block_ids(1)[0]}'
    with application.unit_of_work.transaction() as tx:
        tx.results.replace_results(scenario.run_id, list(results))
    after = _groups_tree(client, scenario)
    notes = after.xpath('.//span[@class="lg-ipa"]')
    # Restoring chapter 1 makes chapter 1 the single book-wide standalone IPA for `zorp`.
    assert len(notes) == 1
    assert not after.xpath('.//a[@class="pronunciation-repeat"]')
    assert [note.xpath('ancestor::article')[0].get('id') for note in notes] == [
        f'block-{scenario.block_ids()[0]}',
    ]


def test_pronunciation_groups_refresh_shows_a_changed_ipa_on_its_own_note(client, application):
    scenario = _pronunciation_results(application)
    with application.unit_of_work.transaction() as tx:
        results = tx.results.list_for_run(scenario.run_id)
        updated = []
        for result in results:
            if result.block_id == scenario.block_ids()[0]:
                item, = result.pronunciation_assistances
                result = replace(result, pronunciation_assistances=(replace(
                    item, ipa='zɒp', hint_id='ph-changed-synthetic', evidence=replace(item.evidence, dictionary_ipa='zɒp')),))
            updated.append(result)
        tx.results.replace_results(scenario.run_id, updated)
    after = _groups_tree(client, scenario)
    # Book-wide lemma deduplication keeps chapter 1's updated IPA note for `zorp`.
    assert len(after.xpath('.//span[@class="lg-ipa"]')) == 1
    assert not after.xpath('.//a[@class="pronunciation-repeat"]')
    assert '/zɒp/' in after.text_content()


def test_result_groups_fragment_keeps_group_members_and_tasks(client, application):
    scenario, _, original = _split_result_scenario(application)
    ids = scenario.block_ids()
    for index, state in enumerate((TaskStatus.FAILED, TaskStatus.RUNNING, TaskStatus.SUCCEEDED, TaskStatus.PENDING)):
        store_task(application, task=ProcessingTask(
            id=f'group-task-{index}', book_id=scenario.book_id, scope_id=ids[index],
            task_type=TaskType.REGENERATE_BLOCK, status=state,
            last_error=failed_task(scenario).last_error if state is TaskStatus.FAILED else None))
    tree = _groups_tree(client, scenario)
    assert len(tree.xpath('.//*[@data-result-block]')) == 4
    assert len(tree.xpath('.//*[@data-active-task="true"]')) == 2
    assert _plain_source(tree.xpath('.//p[@class="lg-src"]')[0]) == scenario.section().ordered_blocks[0].text.rstrip(" \t")
    assert original not in tree.text_content()
    assert tree.xpath('//form[@data-regenerate-form]/@action') == [
        f'/books/{scenario.book_id}/blocks/{identifier}/regenerate' for identifier in ids]
    assert tree.xpath('//form[@data-regenerate-form]/@data-block-id') == list(ids)
    assert len(tree.xpath('.//*[@class="task-state"]')) == 3
    assert 'Задача: Повторная генерация блока /' in tree.text_content()


@pytest.mark.parametrize('empty', [False, True], ids=['legacy', 'empty'])
def test_result_groups_fragment_empty_and_legacy(client, application, empty):
    scenario = store_book(application, status=BookStatus.COMPLETED, chapters=() if empty else (('Legacy text.',),))
    if not empty:
        start_run(application, scenario, results=(translated_result(scenario.block_ids()[0]),))
    tree = _groups_tree(client, scenario)
    assert len(tree.xpath('.//*[@data-result-block]')) == (0 if empty else 1)
    assert not tree.xpath('.//*[@class="pronunciation"]')
    assert not tree.xpath('.//*[@data-result-header] | .//*[@class="book-tabs"]')
    assert '<!doctype' not in client.get(f'/books/{scenario.book_id}/result', headers=GROUPS_HEADERS).text


def test_analyze_initial_conditions_pause_resume_and_restart_routes_and_pending_filter_polling(
    client: TestClient, application: Application
) -> None:
    from dataclasses import asdict
    import json
    from uuid import uuid4
    from lxml import html
    from linguary.application.book_conditions import payload_digest
    from linguary.domain.book_conditions import thaw
    from linguary.application.correction import CorrectionInputs, correction_input_fingerprint
    from linguary.application.correction_dto import (
        CORRECTION_VERSIONS_V2,
        CorrectionSnapshotV2,
        parse_correction_snapshot,
    )
    from linguary.application.recovery import NOTES_POLICY, RecoveryPolicy, root_manifest
    from linguary.application.translation_policy import CURRENT_TRANSLATION_POLICY
    from linguary.domain.content_plan import canonical_sha
    from linguary.domain.correction import CORRECTION_POLICY_VERSION_V2, CorrectionCandidate
    from linguary.domain.recovery import CallAttempt, RecoveryRoot, RecoveryScope

    # 1. Initial conditions form on IMPORTED book & POST /books/{book_id}/analyze with options + empty body compatibility
    imported = store_book(
        application,
        book_id="book-imported-init",
        status=BookStatus.IMPORTED,
        analysed_chapters=(),
        chapters=((SOURCE_TEXT, "Second sentence."),),
    )
    source_path = application.paths.source_epub(imported.book_id)
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(b"synthetic epub bytes")
    with application.unit_of_work.transaction() as tx:
        book_rec = tx.books.get(imported.book_id)
        tx.books.save(replace(book_rec, source_epub_path=str(source_path)))

    detail_html = client.get(
        f"/books/{imported.book_id}", headers={"accept": "text/html"}
    ).text
    assert 'name="reader_level"' in detail_html
    assert 'name="english_help"' in detail_html
    assert 'name="pronunciation_help_enabled"' in detail_html
    assert 'name="seed_first_chapter"' in detail_html

    analyzed_resp = client.post(
        f"/books/{imported.book_id}/analyze",
        json={
            "reader_level": "a2",
            "english_help": True,
            "pronunciation_help_enabled": True,
            "pronunciation_variant": "uk",
            "seed_first_chapter": True,
        },
    )
    assert analyzed_resp.status_code == 202, analyzed_resp.text
    with application.unit_of_work.transaction() as tx:
        cond = tx.work.latest_conditions(imported.book_id)
        assert cond is not None
        assert cond.payload["reader_level"] == "a2"
        assert cond.payload["english_help"] is True
        assert cond.pronunciation_help_enabled is True
        assert cond.pronunciation_variant == "uk"
        assert cond.payload["checks"]["seed_first_chapter"] is True

    empty_imported = store_book(
        application,
        book_id="book-imported-empty",
        status=BookStatus.IMPORTED,
        analysed_chapters=(),
        chapters=((SOURCE_TEXT,),),
    )
    empty_path = application.paths.source_epub(empty_imported.book_id)
    empty_path.parent.mkdir(parents=True, exist_ok=True)
    empty_path.write_bytes(b"synthetic empty body epub")
    with application.unit_of_work.transaction() as tx:
        book_rec2 = tx.books.get(empty_imported.book_id)
        tx.books.save(replace(book_rec2, source_epub_path=str(empty_path)))
    assert client.post(f"/books/{empty_imported.book_id}/analyze").status_code == 202

    # 2. Pause & resume routes and detail/quality_review template states
    pause_resp = client.post(f"/books/{imported.book_id}/pause")
    assert pause_resp.status_code == 200, pause_resp.text
    assert pause_resp.json()["pause_requested"] is True
    assert pause_resp.json()["is_paused"] is True

    paused_html = client.get(
        f"/books/{imported.book_id}", headers={"accept": "text/html"}
    ).text
    assert f'/books/{imported.book_id}/resume' in paused_html
    # Prefilled reanalyze form reflects saved conditions (a2, english_help, seed_first_chapter)
    paused_tree = html.fromstring(paused_html)
    reanalyze_form = paused_tree.xpath(
        f'//form[@action="/books/{imported.book_id}/conditions"][.//input[@name="action" and @value="reanalyze"]]'
    )[0]
    assert reanalyze_form.xpath('.//select[@name="reader_level"]/option[@value="a2" and @selected]')
    assert reanalyze_form.xpath('.//input[@name="english_help" and @checked]')
    assert reanalyze_form.xpath('.//input[@name="seed_first_chapter" and @checked]')

    resume_resp = client.post(f"/books/{imported.book_id}/resume")
    assert resume_resp.status_code == 200, resume_resp.text
    assert resume_resp.json()["is_paused"] is False

    # 3. RestartTranslation route (200/202, 409 on generation conflict, 404 on missing root/book)
    restart_scenario = store_book(
        application,
        book_id="book-restart-web",
        status=BookStatus.PROCESSING,
        chapters=((SOURCE_TEXT, "Another block to translate."),),
    )
    restart_source = application.paths.source_epub(restart_scenario.book_id)
    restart_source.parent.mkdir(parents=True, exist_ok=True)
    restart_source.write_bytes(b"synthetic restart epub")
    with application.unit_of_work.transaction() as tx:
        b_rec = tx.books.get(restart_scenario.book_id)
        tx.books.save(replace(b_rec, source_epub_path=str(restart_source)))
    pin_conditions(application, restart_scenario.book_id)
    start_run(application, restart_scenario)

    ordered_blocks = tuple(restart_scenario.block_ids(0))
    with application.unit_of_work.transaction() as tx:
        r_cond = tx.work.latest_conditions(restart_scenario.book_id)
        r_run = tx.runs.active_for_book(restart_scenario.book_id)
        r_analysis = tx.analyses.get_for_section(
            restart_scenario.book_id, restart_scenario.section(0).id
        )
        policy = RecoveryPolicy(**asdict(application.settings.recovery))
        manifest = root_manifest(
            book_id=restart_scenario.book_id,
            conditions_id=r_cond.id,
            glossary_sha=payload_digest(r_run.glossary_snapshot.to_digest_payload()),
            analysis_sha=payload_digest(asdict(r_analysis)),
            plan_sha=None,
            ordered_blocks=ordered_blocks,
            treatments=tuple("TRANSLATE" for _ in ordered_blocks),
            boundaries=tuple((bid,) for bid in ordered_blocks),
            atomic_intervals=tuple((bid,) for bid in ordered_blocks),
            max_source_chars=4000,
            policy=policy,
            block_chars={bid: 20 for bid in ordered_blocks},
        )
        manifest.update(
            notes_policy=NOTES_POLICY,
            active_run_id=r_run.id,
            historical_coverage=[],
        )
        root = RecoveryRoot(
            str(uuid4()),
            restart_scenario.book_id,
            r_cond.id,
            str(uuid4()),
            manifest,
            calls_used=policy.max_calls,
            status="stopped",
            reason="limit",
            operation_kind="translation",
            policy_version=CURRENT_TRANSLATION_POLICY,
        )
        tx.work.add_root(root)
        for bid in ordered_blocks:
            tx.work.add_scope(
                RecoveryScope(str(uuid4()), root.id, (bid,))
            )
    store_task(application, task=failed_task(restart_scenario))

    limit_detail_html = client.get(
        f"/books/{restart_scenario.book_id}", headers={"accept": "text/html"}
    ).text
    assert f"/books/{restart_scenario.book_id}/recovery/{root.id}/restart" in limit_detail_html
    # A provider failure keeps its own retry. A limit stop is not an ordinary task retry.
    limit_page = html.fromstring(limit_detail_html)
    provider_retry = limit_page.xpath(
        '//form[contains(@class, "failure") and @action="/tasks/task-failed/retry"]'
    )
    assert len(provider_retry) == 1
    assert "Обработка главы: провайдер не ответил" in provider_retry[0].text_content()
    assert provider_retry[0].xpath('.//button[normalize-space()="Повторить"]')
    retry_actions = limit_page.xpath(
        '//form[contains(@action, "/tasks/") and contains(@action, "/retry")]/@action'
    )
    assert set(retry_actions) == {"/tasks/task-failed/retry"}
    assert f"/tasks/{root.id}/retry" not in limit_detail_html

    assert (
        client.post(
            f"/books/missing/recovery/{root.id}/restart",
            json={"expected_generation": 0, "confirmed": True},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/books/{restart_scenario.book_id}/recovery/{uuid4()}/restart",
            json={"expected_generation": 0, "confirmed": True},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/books/{restart_scenario.book_id}/recovery/{root.id}/restart",
            json={"expected_generation": 99, "confirmed": True},
        ).status_code
        == 409
    )
    restarted = client.post(
        f"/books/{restart_scenario.book_id}/recovery/{root.id}/restart",
        json={"expected_generation": 0, "confirmed": True},
    )
    assert restarted.status_code in (200, 202), restarted.text
    assert restarted.json()["successor_root_id"]
    # Second restart on superseded root conflicts with 409
    assert (
        client.post(
            f"/books/{restart_scenario.book_id}/recovery/{root.id}/restart",
            json={"expected_generation": 0, "confirmed": True},
        ).status_code
        == 409
    )

    # 4. Pending corrections filter on result page and ?filter=pending_corrections in data-result-url
    corr_scenario = store_book(
        application,
        book_id="book-pending-filter",
        status=BookStatus.READY_TO_EXPORT,
        chapters=(("First chapter block.",), ("Second chapter clean block.",)),
    )
    corr_source = application.paths.source_epub(corr_scenario.book_id)
    corr_source.parent.mkdir(parents=True, exist_ok=True)
    corr_source.write_bytes(b"synthetic corr epub")
    b1 = corr_scenario.block_ids(0)[0]
    b2 = corr_scenario.block_ids(1)[0]
    with application.unit_of_work.transaction() as tx:
        c_rec = tx.books.get(corr_scenario.book_id)
        tx.books.save(replace(c_rec, source_epub_path=str(corr_source)))
    pin_conditions(application, corr_scenario.book_id)
    start_run(
        application,
        corr_scenario,
        results=(translated_result(b1), translated_result(b2)),
    )
    with application.unit_of_work.transaction() as tx:
        c_cond = tx.work.latest_conditions(corr_scenario.book_id)
        c_run = tx.runs.active_for_book(corr_scenario.book_id)
        c_doc = tx.documents.get(corr_scenario.book_id)
        c_sec = corr_scenario.section(0)
        c_analysis = tx.analyses.get_for_section(corr_scenario.book_id, c_sec.id)
        corr_policy = CorrectionSnapshotV2(
            model="fake",
            route={"provider": "fake", "base_url": "http://fake", "proxy": None, "route_id": "fake"},
            parameters={
                "temperature": 0.0,
                "max_output_tokens": 1000,
                "timeout_seconds": 30,
                "max_attempts": 1,
                "max_unit_source_chars": 4000,
                "input_price_per_mtok": 0.0,
                "output_price_per_mtok": 0.0,
            },
            prompt="Correct chapter.",
            review_prompt="Review candidate.",
            versions=CORRECTION_VERSIONS_V2,
        ).to_payload()
        tx.work.bind(
            "run",
            c_run.id,
            book_id=corr_scenario.book_id,
            conditions_id=c_cond.id,
            payload={"schema_version": 1, "correction": corr_policy},
        )
        res_b1 = tx.results.get(c_run.id, b1)
        tx.work.bind(
            "result",
            f"{c_run.id}:{b1}",
            book_id=corr_scenario.book_id,
            conditions_id=c_cond.id,
            payload={"schema_version": 1},
        )
        bindings = tx.work.result_bindings(c_run.id)
        snapshot = parse_correction_snapshot(corr_policy)
        inputs = CorrectionInputs(
            c_doc,
            c_sec,
            c_analysis,
            c_run,
            c_cond,
            snapshot,
            tuple(c_sec.ordered_blocks),
            {b1: res_b1},
            {b1: bindings.get(b1)},
            {},
        )
        gen = tx.work.observe_correction_input(
            c_run.id, b1, correction_input_fingerprint(inputs, b1)
        )
        inputs = inputs.with_updated_state(input_generations={b1: gen})
        proposed = replace(res_b1, translated_text="Исправленный вариант перевода.")
        cand_id = str(uuid4())
        attempt_id = str(uuid4())
        tx.work.add_attempt(
            CallAttempt(
                attempt_id,
                corr_scenario.book_id,
                state="accepted",
                conditions_id=c_cond.id,
                run_id=c_run.id,
                context={
                    "schema_version": 1,
                    "stage": "chapter_correction",
                    "policy_version": CORRECTION_POLICY_VERSION_V2,
                    "ordered_block_ids": [b1],
                },
            )
        )
        cand_payload = {
            "schema_version": 1,
            "book_id": corr_scenario.book_id,
            "run_id": c_run.id,
            "conditions_id": c_cond.id,
            "section_id": c_sec.id,
            "block_id": b1,
            "input_sha256": inputs.checksums[b1],
            "input_generation": gen,
            "group_id": attempt_id,
            "proposal_attempt_id": attempt_id,
            "context_sha256": inputs.context_sha256,
            "source_binding": thaw(bindings.get(b1)),
            "original": {"text": c_sec.ordered_blocks[0].text},
            "current_result": json.loads(json.dumps(asdict(res_b1))),
            "result": json.loads(json.dumps(asdict(proposed))),
            "proposal": {
                "issues": [
                    {
                        "source_quote": "First chapter",
                        "current_evidence": {"kind": "quote", "quote": "Перевод"},
                        "problem": "Неточность смысла.",
                        "minimal_fix_reason": "Уточнение по контексту.",
                    }
                ]
            },
            "evidence_valid": False,
        }
        tx.work.add_correction_candidates(
            (
                CorrectionCandidate(
                    candidate_id=cand_id,
                    run_id=c_run.id,
                    book_id=corr_scenario.book_id,
                    section_id=c_sec.id,
                    block_id=b1,
                    conditions_id=c_cond.id,
                    group_id=attempt_id,
                    proposal_attempt_id=attempt_id,
                    input_generation=gen,
                    input_sha256=inputs.checksums[b1],
                    proposal_sha256=canonical_sha(cand_payload),
                    state="awaiting_human",
                    payload=cand_payload,
                    review={"verdict": "uncertain", "reason": "Нужна проверка человеком"},
                ),
            )
        )

    filtered_page = client.get(
        f"/books/{corr_scenario.book_id}/result?filter=pending_corrections",
        headers={"accept": "text/html"},
    )
    assert filtered_page.status_code == 200
    assert "First chapter block." in filtered_page.text
    assert "Second chapter clean block." not in filtered_page.text

    filtered_groups = client.get(
        f"/books/{corr_scenario.book_id}/result?filter=pending_corrections",
        headers=GROUPS_HEADERS,
    )
    assert filtered_groups.status_code == 200
    fg_tree = html.fromstring(filtered_groups.text)
    assert (
        fg_tree.get("data-result-url")
        == f"/books/{corr_scenario.book_id}/result?filter=pending_corrections"
    )
    assert len(fg_tree.xpath(".//*[@data-result-block]")) == 1


async def test_pause_lifecycle_restricts_inactive_statuses_clears_on_stage_end_and_manual_start_and_shows_in_result_header(
    configured_client: TestClient, configured_application: Application
) -> None:
    from linguary.application.block_processing import complete_processing
    from linguary.application.use_cases.analyze_chapter import ChapterAnalysisSequence

    client = configured_client
    application = configured_application

    # 1. PauseBook rejects statuses outside active queues (`ANALYZING`, `PROCESSING`)
    ready_book = store_book(
        application,
        book_id="book-pause-ready",
        status=BookStatus.READY_TO_EXPORT,
        chapters=((SOURCE_TEXT,),),
    )
    ready_src = application.paths.source_epub(ready_book.book_id)
    ready_src.parent.mkdir(parents=True, exist_ok=True)
    ready_src.write_bytes(b"synthetic ready epub")
    with application.unit_of_work.transaction() as tx:
        rec = tx.books.get(ready_book.book_id)
        tx.books.save(replace(rec, source_epub_path=str(ready_src)))
    pin_conditions(application, ready_book.book_id)
    start_run(
        application,
        ready_book,
        results=tuple(translated_result(bid) for bid in ready_book.block_ids()),
    )

    assert client.post(f"/books/{ready_book.book_id}/pause").status_code == 409

    # 2. If a book has an active pause binding (e.g. paused in PROCESSING or leftover in DB),
    # result header shows pause status + resume action, and manual POST /export clears pause so export runs.
    with application.unit_of_work.transaction() as tx:
        cond = tx.work.latest_conditions(ready_book.book_id)
        tx.work.set_book_paused(ready_book.book_id, cond.id, True)

    header_paused = client.get(
        f"/books/{ready_book.book_id}/result",
        headers={"accept": "text/html", "x-linguary-fragment": "result-header"},
    )
    assert header_paused.status_code == 200
    assert f'/books/{ready_book.book_id}/resume' in header_paused.text

    export_resp = client.post(f"/books/{ready_book.book_id}/export")
    assert export_resp.status_code == 202
    with application.unit_of_work.transaction() as tx:
        assert tx.work.is_book_paused(ready_book.book_id) is False
    finished_export = await drain_tasks(application)
    assert [t.status for t in finished_export] == [TaskStatus.SUCCEEDED]

    # 3. Manual POST /analyze clears pause; completing analysis (without auto_start_processing) clears pause,
    # while auto_start_processing preserves pause; manual POST /process clears pause;
    # completing processing (`PROCESSING -> READY_TO_EXPORT`) clears pause.
    analysing_book = store_book(
        application,
        book_id="book-pause-stages",
        status=BookStatus.ANALYZING,
        chapters=((SOURCE_TEXT,),),
    )
    stage_src = application.paths.source_epub(analysing_book.book_id)
    stage_src.parent.mkdir(parents=True, exist_ok=True)
    stage_src.write_bytes(b"synthetic stage epub")
    with application.unit_of_work.transaction() as tx:
        rec = tx.books.get(analysing_book.book_id)
        tx.books.save(replace(rec, source_epub_path=str(stage_src)))
    pin_conditions(application, analysing_book.book_id)

    assert client.post(f"/books/{analysing_book.book_id}/pause").status_code == 200
    with application.unit_of_work.transaction() as tx:
        assert tx.work.is_book_paused(analysing_book.book_id) is True

    # Manual POST /analyze clears pause
    assert client.post(f"/books/{analysing_book.book_id}/analyze").status_code == 202
    with application.unit_of_work.transaction() as tx:
        assert tx.work.is_book_paused(analysing_book.book_id) is False
        cond = tx.work.latest_conditions(analysing_book.book_id)
        tx.books.save(replace(tx.books.get(analysing_book.book_id), status=BookStatus.ANALYZING))
        tx.work.set_book_paused(analysing_book.book_id, cond.id, True)

    seq_manual = ChapterAnalysisSequence(
        unit_of_work=application.unit_of_work,
        queue=application.task_queue,
        analyze_chapter=None,  # type: ignore[arg-type]
        auto_start_processing=False,
    )
    assert seq_manual._try_complete_analysis(analysing_book.book_id) is False
    with application.unit_of_work.transaction() as tx:
        assert tx.books.get(analysing_book.book_id).status is BookStatus.GLOSSARY_REVIEW
        assert tx.work.is_book_paused(analysing_book.book_id) is False
        # When auto_approve_glossary + auto_start_processing triggers automatic transition, pause stays set
        tx.books.save(replace(tx.books.get(analysing_book.book_id), status=BookStatus.ANALYZING))
        tx.work.set_book_paused(analysing_book.book_id, cond.id, True)

    async def _noop_start(_bid: str) -> None:
        return None

    with application.unit_of_work.transaction() as tx:
        # Enable auto_approve_glossary + auto_start_processing on conditions for auto-transition test
        application.book_conditions.create(
            tx,
            tx.books.get(analysing_book.book_id),
            application.runtime_settings.revision,
        )
        # Update checks via new conditions with auto_approve_glossary
    seq_auto = ChapterAnalysisSequence(
        unit_of_work=application.unit_of_work,
        queue=application.task_queue,
        analyze_chapter=None,  # type: ignore[arg-type]
        auto_start_processing=True,
        start_processing=_noop_start,
    )
    with application.unit_of_work.transaction() as tx:
        from linguary.domain.book_conditions import BookConditions, thaw
        from uuid import uuid4
        latest = tx.work.latest_conditions(analysing_book.book_id)
        payload = thaw(latest.payload)
        payload.setdefault("checks", {})["auto_approve_glossary"] = True
        payload["checks"]["auto_start_processing"] = True
        cond_auto = BookConditions(
            str(uuid4()),
            analysing_book.book_id,
            latest.revision + 1,
            payload,
            latest.created_at,
        )
        tx.work.add_conditions(cond_auto)
        tx.work.set_book_paused(analysing_book.book_id, cond_auto.id, True)

    assert seq_auto._try_complete_analysis(analysing_book.book_id) is True
    with application.unit_of_work.transaction() as tx:
        assert tx.work.is_book_paused(analysing_book.book_id) is True

    # Manual POST /process clears pause
    proc_resp = client.post(f"/books/{analysing_book.book_id}/process")
    assert proc_resp.status_code == 202, proc_resp.text
    with application.unit_of_work.transaction() as tx:
        assert tx.work.is_book_paused(analysing_book.book_id) is False

    # Now pause during PROCESSING while last task finishes -> complete_processing clears pause
    assert client.post(f"/books/{analysing_book.book_id}/pause").status_code == 200
    with application.unit_of_work.transaction() as tx:
        run = tx.runs.active_for_book(analysing_book.book_id)
        for t in tx.tasks.list_for_book(analysing_book.book_id):
            tx.tasks.delete(t.id)
        tx.runs.delete(run.id)
    start_run(
        application,
        analysing_book,
        results=tuple(translated_result(bid) for bid in analysing_book.block_ids()),
    )
    with application.unit_of_work.transaction() as tx:
        cond_latest = tx.work.latest_conditions(analysing_book.book_id)
        tx.books.save(replace(tx.books.get(analysing_book.book_id), status=BookStatus.PROCESSING))
        tx.work.set_book_paused(analysing_book.book_id, cond_latest.id, True)

    complete_processing(
        application.unit_of_work,
        book_id=analysing_book.book_id,
        finished_task_id=None,
        task_types=(TaskType.PROCESS_TRANSLATION_UNIT,),
    )
    with application.unit_of_work.transaction() as tx:
        assert tx.books.get(analysing_book.book_id).status is BookStatus.READY_TO_EXPORT
        assert tx.work.is_book_paused(analysing_book.book_id) is False


def test_web_analyze_and_reanalyze_forms_handle_unchecked_seed_and_existing_conditions_revisions(
    settings, llm_client, web_task_ids
) -> None:
    from lxml import html
    from linguary.adapters.config import CheckSettings, LLMSettings
    from linguary.composition import build_application
    from linguary.web import create_app

    seeded_settings = replace(
        settings,
        llm=LLMSettings(model="fake-model", api_key="test-key"),
        checks=CheckSettings(seed_first_chapter=True),
    )
    app = build_application(
        settings=seeded_settings,
        llm_client=llm_client,
        task_id_factory=web_task_ids,
    )
    try:
        scenario = store_book(
            app,
            book_id="book-seed-form",
            status=BookStatus.IMPORTED,
            analysed_chapters=(),
            chapters=((SOURCE_TEXT,),),
        )
        src = app.paths.source_epub(scenario.book_id)
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(b"synthetic seed form epub")
        with app.unit_of_work.transaction() as tx:
            rec = tx.books.get(scenario.book_id)
            tx.books.save(replace(rec, source_epub_path=str(src)))

        with TestClient(
            create_app(application=app, run_background_worker=False),
            base_url=app.settings.server.base_url,
        ) as client:
            # Initially unchecked conditions_id falls back to default_seed_first_chapter=True
            init_tree = html.fromstring(
                client.get(f"/books/{scenario.book_id}", headers={"accept": "text/html"}).text
            )
            assert init_tree.xpath('//form[contains(@action,"/analyze")]//input[@name="seed_first_chapter" and @checked]')

            # 1. Submitting HTML form without `seed_first_chapter` (unchecked box) disables it despite default True
            r1 = client.post(
                f"/books/{scenario.book_id}/analyze",
                data={"reader_level": "b1"},
                headers={"accept": "text/html"},
                follow_redirects=False,
            )
            assert r1.status_code == 303
            with app.unit_of_work.transaction() as tx:
                c1 = tx.work.latest_conditions(scenario.book_id)
                assert c1.revision == 1
                assert c1.payload["reader_level"] == "b1"
                assert c1.payload["english_help"] is False
                assert c1.payload["checks"]["seed_first_chapter"] is False

            # 2. Divergent options on non-IMPORTED book (`ANALYZING`) fail with 409
            conflict_json = client.post(
                f"/books/{scenario.book_id}/analyze",
                json={"reader_level": "c1"},
            )
            assert conflict_json.status_code == 409
            conflict_html = client.post(
                f"/books/{scenario.book_id}/analyze",
                data={"reader_level": "c1"},
                headers={"accept": "text/html"},
            )
            assert conflict_html.status_code == 409
            assert "reason_code" not in conflict_html.text

            # 3. `reanalyze` HTML form with checked seed -> revision 2 (seed=True), then unchecked seed -> revision 3 (seed=False)
            rev = app.runtime_settings.revision
            r2 = client.post(
                f"/books/{scenario.book_id}/conditions",
                data={
                    "action": "reanalyze",
                    "reader_level": "a2",
                    "english_help": "true",
                    "seed_first_chapter": "true",
                    "expected_revision": "1",
                    "settings_revision": str(rev),
                    "confirmed": "true",
                },
                headers={"accept": "text/html"},
                follow_redirects=False,
            )
            assert r2.status_code == 303
            with app.unit_of_work.transaction() as tx:
                c2 = tx.work.latest_conditions(scenario.book_id)
                assert c2.revision == 2
                assert c2.payload["checks"]["seed_first_chapter"] is True

            r3 = client.post(
                f"/books/{scenario.book_id}/conditions",
                data={
                    "action": "reanalyze",
                    "reader_level": "a2",
                    "expected_revision": "2",
                    "settings_revision": str(rev),
                    "confirmed": "true",
                },
                headers={"accept": "text/html"},
                follow_redirects=False,
            )
            assert r3.status_code == 303
            with app.unit_of_work.transaction() as tx:
                c3 = tx.work.latest_conditions(scenario.book_id)
                assert c3.revision == 3
                assert c3.payload["english_help"] is False
                assert c3.payload["checks"]["seed_first_chapter"] is False

            # Saved seed_first_chapter=False is not overridden by default_seed_first_chapter=True in detail.html
            after_reanalyze_tree = html.fromstring(
                client.get(f"/books/{scenario.book_id}", headers={"accept": "text/html"}).text
            )
            assert not after_reanalyze_tree.xpath(
                '//form[contains(@action,"/analyze")]//input[@name="seed_first_chapter" and @checked]'
            )

            # 4. Submitting modified options in `POST /analyze` on clean IMPORTED book creates revision 4
            r4 = client.post(
                f"/books/{scenario.book_id}/analyze",
                data={
                    "reader_level": "c1",
                    "english_help": "true",
                    "pronunciation_help_enabled": "true",
                    "pronunciation_variant": "us",
                    "seed_first_chapter": "true",
                },
                headers={"accept": "text/html"},
                follow_redirects=False,
            )
            assert r4.status_code == 303
            with app.unit_of_work.transaction() as tx:
                c4 = tx.work.latest_conditions(scenario.book_id)
                assert c4.revision == 4
                assert c4.payload["reader_level"] == "c1"
                assert c4.payload["english_help"] is True
                assert c4.pronunciation_help_enabled is True
                assert c4.pronunciation_variant == "us"
                assert c4.payload["checks"]["seed_first_chapter"] is True
    finally:
        app.dispose()


def test_pending_corrections_filter_recomputes_primary_pronunciations_and_preserves_header_filter_url(
    client: TestClient, application: Application
) -> None:
    from dataclasses import asdict
    import json
    from uuid import uuid4
    from lxml import html
    from linguary.application.correction import CorrectionInputs, correction_input_fingerprint
    from linguary.application.correction_dto import (
        CORRECTION_VERSIONS_V2,
        CorrectionSnapshotV2,
        parse_correction_snapshot,
    )
    from linguary.domain.book_conditions import thaw
    from linguary.domain.content_plan import SourceAnchor, canonical_sha
    from linguary.domain.correction import CORRECTION_POLICY_VERSION_V2, CorrectionCandidate
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence
    from linguary.domain.recovery import CallAttempt

    ch1_text = "The colonel arrived early."
    ch2_b1_text = "Later the colonel spoke softly."
    ch2_b2_text = "The colonel nodded again."
    scenario = store_book(
        application,
        book_id="book-filter-pronunciation",
        status=BookStatus.READY_TO_EXPORT,
        chapters=((ch1_text,), (ch2_b1_text, ch2_b2_text)),
    )
    src = application.paths.source_epub(scenario.book_id)
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"synthetic filter pronunciation epub")
    with application.unit_of_work.transaction() as tx:
        rec = tx.books.get(scenario.book_id)
        tx.books.save(replace(rec, source_epub_path=str(src)))
    pin_conditions(application, scenario.book_id)

    b_ch1 = scenario.block_ids(0)[0]
    b_ch2_1, b_ch2_2 = scenario.block_ids(1)
    evidence = PronunciationEvidence(
        source_id="synthetic-dict",
        source_version="v1",
        entry_id="entry-colonel",
        sense_id="sense-1",
        part_of_speech="noun",
        dictionary_form="colonel",
        dictionary_ipa="ˈkɜː.nəl",
        attribution="Synthetic Dictionary",
    )

    def _occ(bid: str, text: str, hint_id: str) -> PronunciationAssistance:
        pos = text.index("colonel")
        return PronunciationAssistance(
            anchor=SourceAnchor(bid, pos, pos + len("colonel"), "colonel"),
            form="colonel",
            ipa="ˈkɜː.nəl",
            variant="uk",
            hint_id=hint_id,
            evidence=evidence,
        )

    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                block_id=b_ch1,
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Полковник прибыл рано.",
                pronunciation_assistances=(_occ(b_ch1, ch1_text, "ph-ch1-colonel"),),
            ),
            BlockProcessingResult(
                block_id=b_ch2_1,
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Позже полковник заговорил тихо.",
                pronunciation_assistances=(_occ(b_ch2_1, ch2_b1_text, "ph-ch2-colonel"),),
            ),
            BlockProcessingResult(
                block_id=b_ch2_2,
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Полковник снова кивнул.",
                pronunciation_assistances=(_occ(b_ch2_2, ch2_b2_text, "ph-ch2-repeat"),),
            ),
        ),
    )

    with application.unit_of_work.transaction() as tx:
        cond = tx.work.latest_conditions(scenario.book_id)
        run = tx.runs.active_for_book(scenario.book_id)
        doc = tx.documents.get(scenario.book_id)
        sec2 = scenario.section(1)
        analysis2 = tx.analyses.get_for_section(scenario.book_id, sec2.id)
        corr_policy = CorrectionSnapshotV2(
            model="fake",
            route={"provider": "fake", "base_url": "http://fake", "proxy": None, "route_id": "fake"},
            parameters={
                "temperature": 0.0,
                "max_output_tokens": 1000,
                "timeout_seconds": 30,
                "max_attempts": 1,
                "max_unit_source_chars": 4000,
                "input_price_per_mtok": 0.0,
                "output_price_per_mtok": 0.0,
            },
            prompt="Correct chapter.",
            review_prompt="Review candidate.",
            versions=CORRECTION_VERSIONS_V2,
        ).to_payload()
        tx.work.bind(
            "run",
            run.id,
            book_id=scenario.book_id,
            conditions_id=cond.id,
            payload={"schema_version": 1, "correction": corr_policy},
        )
        for bid in (b_ch2_1, b_ch2_2):
            tx.work.bind(
                "result",
                f"{run.id}:{bid}",
                book_id=scenario.book_id,
                conditions_id=cond.id,
                payload={"schema_version": 1},
            )
        bindings = tx.work.result_bindings(run.id)
        snapshot = parse_correction_snapshot(corr_policy)
        res_map = {bid: tx.results.get(run.id, bid) for bid in (b_ch2_1, b_ch2_2)}
        inputs = CorrectionInputs(
            doc,
            sec2,
            analysis2,
            run,
            cond,
            snapshot,
            tuple(sec2.ordered_blocks),
            res_map,
            {bid: bindings.get(bid) for bid in (b_ch2_1, b_ch2_2)},
            {},
        )
        gens = {
            bid: tx.work.observe_correction_input(
                run.id, bid, correction_input_fingerprint(inputs, bid)
            )
            for bid in (b_ch2_1, b_ch2_2)
        }
        inputs = inputs.with_updated_state(input_generations=gens)
        attempt_id = str(uuid4())
        tx.work.add_attempt(
            CallAttempt(
                attempt_id,
                scenario.book_id,
                state="accepted",
                conditions_id=cond.id,
                run_id=run.id,
                context={
                    "schema_version": 1,
                    "stage": "chapter_correction",
                    "policy_version": CORRECTION_POLICY_VERSION_V2,
                    "ordered_block_ids": [b_ch2_1, b_ch2_2],
                },
            )
        )
        candidates_to_add = []
        for idx, bid in enumerate((b_ch2_1, b_ch2_2)):
            cur = res_map[bid]
            prop = replace(cur, translated_text=f"Исправленный перевод {idx}.")
            payload = {
                "schema_version": 1,
                "book_id": scenario.book_id,
                "run_id": run.id,
                "conditions_id": cond.id,
                "section_id": sec2.id,
                "block_id": bid,
                "input_sha256": inputs.checksums[bid],
                "input_generation": gens[bid],
                "group_id": attempt_id,
                "proposal_attempt_id": attempt_id,
                "context_sha256": inputs.context_sha256,
                "source_binding": thaw(bindings.get(bid)),
                "original": {"text": sec2.ordered_blocks[idx].text},
                "current_result": json.loads(json.dumps(asdict(cur))),
                "result": json.loads(json.dumps(asdict(prop))),
                "proposal": {
                    "issues": [
                        {
                            "source_quote": "colonel",
                            "current_evidence": {"kind": "quote", "quote": "полковник"},
                            "problem": "Оттенок.",
                            "minimal_fix_reason": "Точнее.",
                        }
                    ]
                },
                "evidence_valid": False,
            }
            candidates_to_add.append(
                CorrectionCandidate(
                    candidate_id=str(uuid4()),
                    run_id=run.id,
                    book_id=scenario.book_id,
                    section_id=sec2.id,
                    block_id=bid,
                    conditions_id=cond.id,
                    group_id=attempt_id,
                    proposal_attempt_id=attempt_id,
                    input_generation=gens[bid],
                    input_sha256=inputs.checksums[bid],
                    proposal_sha256=canonical_sha(payload),
                    state="awaiting_human",
                    payload=payload,
                    review={"verdict": "uncertain", "reason": "Нужна проверка"},
                )
            )
        tx.work.add_correction_candidates(tuple(candidates_to_add))

    filtered_json = client.get(
        f"/books/{scenario.book_id}/result?filter=pending_corrections"
    ).json()
    assert len(filtered_json["chapters"]) == 1
    blocks = filtered_json["chapters"][0]["blocks"]
    assert "groups" not in filtered_json["chapters"][0]
    assert len(blocks) == 2
    assert blocks[0]["pronunciation_assistances"][0]["is_primary"] is True
    assert blocks[0]["pronunciation_assistances"][0]["hint_id"] == "ph-ch2-colonel"
    assert blocks[1]["pronunciation_assistances"][0]["is_primary"] is False
    assert blocks[1]["pronunciation_assistances"][0]["hint_id"] == "ph-ch2-colonel"

    filtered_html = client.get(
        f"/books/{scenario.book_id}/result?filter=pending_corrections",
        headers={"accept": "text/html"},
    )
    assert filtered_html.status_code == 200
    # Chapter 1 already showed standalone `colonel`, so chapter 2 repeats are deduplicated in HTML layout.
    assert filtered_html.text.count('class="lg-ipa"') == 0
    assert 'class="pronunciation-repeat"' not in filtered_html.text
    assert "ph-ch2-colonel" not in filtered_html.text
    assert "ph-ch1-colonel" not in filtered_html.text
    page_tree = html.fromstring(filtered_html.text)
    assert (
        page_tree.xpath("//*[@data-result-header]")[0].get("data-result-url")
        == f"/books/{scenario.book_id}/result?filter=pending_corrections"
    )

    header_frag = client.get(
        f"/books/{scenario.book_id}/result?filter=pending_corrections",
        headers={"accept": "text/html", "x-linguary-fragment": "result-header"},
    )
    assert header_frag.status_code == 200
    frag_tree = html.fromstring(header_frag.text)
    assert (
        frag_tree.get("data-result-url")
        == f"/books/{scenario.book_id}/result?filter=pending_corrections"
    )
    unfiltered_frag = client.get(
        f"/books/{scenario.book_id}/result",
        headers={"accept": "text/html", "x-linguary-fragment": "result-header"},
    )
    assert (
        html.fromstring(unfiltered_frag.text).get("data-result-url")
        == f"/books/{scenario.book_id}/result"
    )


def test_result_header_fragment_preserves_epub_ready_and_pause_without_building_chapters(
    client: TestClient, application: Application, monkeypatch
) -> None:
    from lxml import html
    from linguary.application import book_overview as overview_module
    from linguary.application.book_overview import book_result
    from linguary.web.routes import result as result_route

    scenario = store_book(
        application,
        book_id="book-header-lightweight",
        status=BookStatus.READY_TO_EXPORT,
        chapters=((SOURCE_TEXT, "Second quote part."),),
    )
    src = application.paths.source_epub(scenario.book_id)
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"synthetic header epub")

    with application.unit_of_work.transaction() as tx:
        rec = tx.books.get(scenario.book_id)
        tx.books.save(replace(rec, source_epub_path=str(src)))
    conditions = pin_conditions(application, scenario.book_id)
    start_run(
        application,
        scenario,
        results=tuple(translated_result(bid) for bid in scenario.block_ids()),
    )
    with application.unit_of_work.transaction() as tx:
        tx.work.set_book_paused(scenario.book_id, conditions.id, True)

    summary_no_chapters = book_result(
        application.unit_of_work, scenario.book_id, include_chapters=False
    )
    assert summary_no_chapters.chapters == ()
    assert summary_no_chapters.epub_ready is True
    assert summary_no_chapters.pause_requested is True
    assert summary_no_chapters.is_paused is True
    assert summary_no_chapters.conditions["conditions_id"] == conditions.id
    assert summary_no_chapters.recovery["covered"] == len(scenario.block_ids())
    assert summary_no_chapters.quality_review["state"] == "not-requested"
    assert summary_no_chapters.ordinary_cost["currency"] == "USD"

    seen_kwargs: list[dict] = []
    original_book_result = result_route.book_result

    def spy_book_result(*args, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return original_book_result(*args, **kwargs)

    def fail_if_chapters_built(*args, **kwargs):
        raise AssertionError("result-header must not assemble chapters or warnings")

    monkeypatch.setattr(result_route, "book_result", spy_book_result)
    monkeypatch.setattr(overview_module, "_warnings_of", fail_if_chapters_built)
    monkeypatch.setattr(overview_module, "_reading_support_coverage", fail_if_chapters_built)

    header_resp = client.get(
        f"/books/{scenario.book_id}/result",
        headers={"accept": "text/html", "x-linguary-fragment": "result-header"},
    )
    assert header_resp.status_code == 200
    assert seen_kwargs == [{"include_chapters": False}]
    header_tree = html.fromstring(header_resp.text)
    assert header_tree.xpath('.//form[@data-export-form]')
    assert header_tree.xpath(f'.//form[@action="/books/{scenario.book_id}/resume"]')
    assert "Обязательная обработка завершена: EPUB готов к сборке." in header_resp.text

    notified: list[int] = []
    monkeypatch.setattr(application.worker_pool, "notify", lambda: notified.append(1))
    retryable = store_task(application, task=failed_task(scenario))
    retry_resp = client.post(f"/tasks/{retryable.id}/retry")
    assert retry_resp.status_code == 200
    assert notified == [1]


def test_quality_review_partial_uses_default_seed_first_chapter_on_result_page(
    settings, llm_client, web_task_ids
) -> None:
    from lxml import html
    from linguary.adapters.config import CheckSettings, LLMSettings, ReadingSettings
    from linguary.composition import build_application
    from linguary.web import create_app

    seeded_settings = replace(
        settings,
        llm=LLMSettings(model="fake-model", api_key="test-key"),
        reading=ReadingSettings(reader_level="a2"),
        checks=CheckSettings(seed_first_chapter=True),
    )
    app = build_application(
        settings=seeded_settings,
        llm_client=llm_client,
        task_id_factory=web_task_ids,
    )
    try:
        scenario = store_book(
            app,
            book_id="book-result-default-seed",
            status=BookStatus.READY_TO_EXPORT,
            chapters=((SOURCE_TEXT,),),
        )
        start_run(
            app,
            scenario,
            results=(translated_result(scenario.block_ids()[0]),),
        )
        with TestClient(
            create_app(application=app, run_background_worker=False),
            base_url=app.settings.server.base_url,
        ) as client:
            result_html = client.get(
                f"/books/{scenario.book_id}/result",
                headers={"accept": "text/html"},
            )
            assert result_html.status_code == 200
            tree = html.fromstring(result_html.text)
            reanalyze_form = tree.xpath(
                f'//form[@action="/books/{scenario.book_id}/conditions"][.//input[@name="action" and @value="reanalyze"]]'
            )[0]
            assert reanalyze_form.xpath(
                './/input[@name="seed_first_chapter" and @checked]'
            )
            assert reanalyze_form.xpath(
                './/select[@name="reader_level"]/option[@value="a2" and @selected]'
            )

            with app.unit_of_work.transaction() as tx:
                book = tx.books.get(scenario.book_id)
                app.book_conditions.create(
                    tx,
                    book,
                    app.runtime_settings.revision,
                    reader_level="c1",
                    english_help=False,
                    pronunciation_help_enabled=False,
                    pronunciation_variant=None,
                    seed_first_chapter=False,
                )

            saved_html = client.get(
                f"/books/{scenario.book_id}/result",
                headers={"accept": "text/html"},
            )
            assert saved_html.status_code == 200
            saved_tree = html.fromstring(saved_html.text)
            saved_form = saved_tree.xpath(
                f'//form[@action="/books/{scenario.book_id}/conditions"][.//input[@name="action" and @value="reanalyze"]]'
            )[0]
            assert not saved_form.xpath(
                './/input[@name="seed_first_chapter" and @checked]'
            )
            assert saved_form.xpath(
                './/select[@name="reader_level"]/option[@value="c1" and @selected]'
            )
    finally:
        app.dispose()


def test_result_endpoint_renders_joint_speaker_string_and_plural_note(
    client: TestClient, application: Application
) -> None:
    """Web result endpoint serializes joint speakers as a single str and plural 'Говорят ...' note."""
    from linguary.domain import TreatmentPlan, TreatmentPlanItem
    from linguary.domain.content_plan import ContentPlan, ContextFact, SourceAnchor

    intro_text = "Harry Potter glanced at Ron Weasley."
    chorus_text = "‘Hermione!’ they said together."
    scenario = store_book(
        application,
        status=BookStatus.READY_TO_EXPORT,
        chapters=((intro_text, chorus_text),),
        glossary_candidates={
            0: (
                glossary_candidate(
                    candidate_id="candidate-harry",
                    source_text="Harry Potter",
                    suggested_translation="Гарри Поттер",
                ),
                glossary_candidate(
                    candidate_id="candidate-ron",
                    source_text="Ron Weasley",
                    suggested_translation="Рон",
                ),
            ),
        },
    )
    section = scenario.section()
    intro_block, chorus_block = section.ordered_blocks
    anchor = SourceAnchor(chorus_block.id, 0, len("‘Hermione!’"), "‘Hermione!’")
    plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        context_facts=(
            ContextFact("sp-ron", "speaker", (anchor,), anchor, "Ron Weasley", "inferred", joint=True),
            ContextFact("sp-harry", "speaker", (anchor,), anchor, "Harry Potter", "inferred", joint=True),
        ),
    )
    with application.unit_of_work.transaction() as uow:
        analysis = uow.analyses.get_for_section(scenario.book_id, section.id)
        assert analysis is not None
        uow.analyses.save(
            scenario.book_id,
            replace(
                analysis,
                content_plan=plan,
                treatment_plan=TreatmentPlan(
                    section.id,
                    items=(
                        TreatmentPlanItem(intro_block.id, BlockTreatment.READ_AS_IS),
                        TreatmentPlanItem(chorus_block.id, BlockTreatment.READ_AS_IS),
                    ),
                ),
            ),
        )
    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(intro_block.id, BlockTreatment.READ_AS_IS),
            BlockProcessingResult(chorus_block.id, BlockTreatment.READ_AS_IS),
        ),
    )

    body = client.get(f"/books/{scenario.book_id}/result").json()
    blocks = {b["block_id"]: b for b in body["chapters"][0]["blocks"]}
    chorus_unit = blocks[chorus_block.id]["units"][0]
    assert chorus_unit["speaker"] == "Гарри Поттер и Рон"
    assert chorus_unit["notes"][0]["body"] == ["Говорят Гарри Поттер и Рон"]


def test_result_dto_origin_excluded_show_ipa_variant_on_block_and_unit_trimming(
    client: TestClient, application: Application
) -> None:
    """`ResultNoteResponse.origin` is excluded from JSON; `show_ipa_variant` lives on block, not unit."""
    from linguary.application.layout.notes import LayoutNote
    from linguary.application.layout.units import LayoutUnit, NumberedNote
    from linguary.web.schemas import ResultNoteResponse, ResultUnitResponse

    speaker_note = NumberedNote(
        None,
        LayoutNote(
            labels=(),
            term=None,
            ipa=None,
            variant=None,
            body=("Говорит Алиса",),
            marker_end=None,
            origin="speaker",
            difficulty_kinds=(),
        ),
    )
    note_dto = ResultNoteResponse.of_note(speaker_note)
    assert note_dto.origin == "speaker"
    assert "origin" not in note_dto.model_dump()

    text = "First part. \t Second part.  "
    first_unit = LayoutUnit(
        block_id="b1",
        start=0,
        end=14,
        translation=None,
        speaker=None,
        notes=(
            NumberedNote(
                1,
                LayoutNote(
                    labels=(),
                    term="part",
                    ipa=None,
                    variant=None,
                    body=("часть",),
                    marker_end=13,
                    origin="glossary_hint",
                    difficulty_kinds=(),
                ),
            ),
        ),
        continues=False,
        ends_paragraph=False,
        lines=False,
    )
    first_dto = ResultUnitResponse.of_unit(first_unit, text)
    assert first_dto.original == "First part."
    assert first_dto.start == 0
    assert first_dto.end == 11
    assert first_dto.notes[0].marker_end == 11

    second_unit = LayoutUnit(
        block_id="b1",
        start=11,
        end=len(text),
        translation=None,
        speaker=None,
        notes=(
            NumberedNote(
                1,
                LayoutNote(
                    labels=(),
                    term="second",
                    ipa=None,
                    variant=None,
                    body=("второй",),
                    marker_end=12,
                    origin="glossary_hint",
                    difficulty_kinds=(),
                ),
            ),
        ),
        continues=True,
        ends_paragraph=True,
        lines=False,
    )
    second_dto = ResultUnitResponse.of_unit(second_unit, text)
    assert second_dto.original == "Second part."
    assert second_dto.start == 14
    assert second_dto.end == 26
    assert second_dto.notes[0].marker_end == 14

    # Single-variant book sets `show_ipa_variant=False` on ResultBlockResponse (not on unit),
    # both on `/result` and on `/blocks/{block_id}`.
    scenario = _pronunciation_results(application)
    result_payload = client.get(f"/books/{scenario.book_id}/result").json()
    first_block = result_payload["chapters"][0]["blocks"][0]
    assert first_block["show_ipa_variant"] is False
    assert "show_ipa_variant" not in first_block["units"][0]
    assert "origin" not in first_block["units"][0]["notes"][0]

    polled = client.get(f"/books/{scenario.book_id}/blocks/{first_block['block_id']}").json()
    assert polled["show_ipa_variant"] is False
    assert "show_ipa_variant" not in polled["units"][0]
    assert "origin" not in polled["units"][0]["notes"][0]

    # `ResultUnitResponse.of_unit` trims `\r\n` for prose (`lines=False`) and keeps `\n` for poems (`lines=True`).
    nl_text = "Line one.\r\n\nLine two.\r\n"
    prose_u = LayoutUnit("b-nl", 10, len(nl_text), None, None, (), True, True, False)
    prose_dto = ResultUnitResponse.of_unit(prose_u, nl_text)
    assert prose_dto.original == "Line two."
    poem_u = LayoutUnit("b-nl", 0, len("Line one.\n"), None, None, (), False, True, True)
    poem_dto = ResultUnitResponse.of_unit(poem_u, "Line one.\n")
    assert poem_dto.original == "Line one.\n"


def test_http_result_and_block_endpoints_render_inline_italics_safely(
    client: TestClient, application: Application
) -> None:
    """End-to-end HTTP `GET /books/{id}/result` and `GET /books/{id}/blocks/{bid}` render valid `<i>…</i>` and escape foreign HTML."""
    scenario = store_book(
        application,
        status=BookStatus.COMPLETED,
        chapters=(("Never say that.", "Unsafe markup check."),),
        treatments={0: (BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE)},
    )
    valid_id, unsafe_id = scenario.block_ids()
    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                valid_id,
                BlockTreatment.TRANSLATE,
                translated_text="<i>Никогда</i> не говори <i>так</i> & x < y.",
            ),
            BlockProcessingResult(
                unsafe_id,
                BlockTreatment.TRANSLATE,
                translated_text="<i>Опасно</i> и <script>alert(1)</script>.",
            ),
        ),
    )

    # 1. Full HTML result page
    result_html = client.get(
        f"/books/{scenario.book_id}/result",
        headers={"accept": "text/html"},
    )
    assert result_html.status_code == 200
    assert "<i>Никогда</i> не говори <i>так</i> &amp; x &lt; y." in result_html.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in result_html.text
    assert "<script>alert(1)</script>" not in result_html.text
    result_tree = html.fromstring(result_html.text)
    valid_tr = result_tree.xpath(f'//article[@id="block-{valid_id}"]//p[contains(@class, "lg-tr")]')[0]
    assert [el.text for el in valid_tr.xpath("./i")] == ["Никогда", "так"]
    unsafe_tr = result_tree.xpath(f'//article[@id="block-{unsafe_id}"]//p[contains(@class, "lg-tr")]')[0]
    assert unsafe_tr.xpath(".//script | .//i") == []

    # 2. Single-block HTML fragment endpoint `GET /books/{id}/blocks/{bid}`
    block_headers = {"accept": "text/html", "x-linguary-fragment": "result-block"}
    valid_frag = client.get(f"/books/{scenario.book_id}/blocks/{valid_id}", headers=block_headers)
    assert valid_frag.status_code == 200
    assert "<i>Никогда</i> не говори <i>так</i> &amp; x &lt; y." in valid_frag.text
    valid_frag_tree = html.fromstring(valid_frag.text)
    assert [el.text for el in valid_frag_tree.xpath('.//p[contains(@class, "lg-tr")]/i')] == [
        "Никогда",
        "так",
    ]

    unsafe_frag = client.get(f"/books/{scenario.book_id}/blocks/{unsafe_id}", headers=block_headers)
    assert unsafe_frag.status_code == 200
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in unsafe_frag.text
    assert "<script>alert(1)</script>" not in unsafe_frag.text
    unsafe_frag_tree = html.fromstring(unsafe_frag.text)
    assert unsafe_frag_tree.xpath('.//p[contains(@class, "lg-tr")]//script') == []
    assert unsafe_frag_tree.xpath('.//p[contains(@class, "lg-tr")]//i') == []


@pytest.mark.parametrize("mode", ["off", "flagged_only"])
def test_web_ui_exposes_correction_mode_on_detail_and_result_endpoints(
    client: TestClient, application: Application, mode: str
) -> None:
    """Books processed with `correction_mode` (`off` / `flagged_only`) expose `correction_mode` on JSON and render Web UI cleanly."""
    scenario = store_book(
        application,
        book_id=f"book-corr-mode-{mode}",
        status=BookStatus.READY_TO_EXPORT,
        treatments={0: (BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE)},
    )
    conditions = pin_conditions(application, scenario.book_id)
    start_run(
        application,
        scenario,
        results=tuple(translated_result(bid) for bid in scenario.block_ids()),
    )
    with application.unit_of_work.transaction() as uow:
        uow.work.bind(
            "run",
            scenario.run_id,
            book_id=scenario.book_id,
            conditions_id=conditions.id,
            payload={
                "schema_version": 1,
                "note_numbering": "story-v1",
                "correction_mode": mode,
            },
        )

    detail_json = client.get(f"/books/{scenario.book_id}")
    assert detail_json.status_code == 200
    assert detail_json.json()["correction_mode"] == mode

    result_json = client.get(f"/books/{scenario.book_id}/result")
    assert result_json.status_code == 200
    assert result_json.json()["correction_mode"] == mode

    detail_html = client.get(f"/books/{scenario.book_id}", headers={"accept": "text/html"})
    assert detail_html.status_code == 200

    result_html = client.get(
        f"/books/{scenario.book_id}/result",
        headers={"accept": "text/html"},
    )
    assert result_html.status_code == 200


def test_result_block_renders_letter_ipa_markers_and_note_body_language(
    client: TestClient, application: Application
) -> None:
    """Regular notes keep `1, 2` with `lang` from `body_language`, while standalone IPA uses `a`."""
    from linguary.domain.content_plan import SourceAnchor
    from linguary.domain.learning import FragmentAssistance
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    text = "She gave a faint mysterious smile."
    scenario = store_book(
        application,
        book_id="book-web-ipa-markers-lang",
        status=BookStatus.COMPLETED,
        chapters=((text,),),
        treatments={0: (BlockTreatment.READ_AS_IS,)},
    )
    block, = scenario.section().ordered_blocks
    faint_start = text.index("faint")
    mysterious_start = text.index("mysterious")
    smile_start = text.index("smile")

    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                block_id=block.id,
                treatment=BlockTreatment.READ_AS_IS,
                fragment_assistances=(
                    FragmentAssistance(
                        difficulty_id="diff-faint",
                        point_ids=("p-faint",),
                        kind="lexical_hint",
                        text="weak, soft, hard to see",
                        anchors=(
                            SourceAnchor(
                                block.id,
                                faint_start,
                                faint_start + len("faint"),
                                "faint",
                            ),
                        ),
                    ),
                    FragmentAssistance(
                        difficulty_id="diff-smile",
                        point_ids=("p-smile",),
                        kind="russian_explanation",
                        text="Тёплая улыбка.",
                        anchors=(
                            SourceAnchor(
                                block.id,
                                smile_start,
                                smile_start + len("smile"),
                                "smile",
                            ),
                        ),
                    ),
                ),
                pronunciation_assistances=(
                    PronunciationAssistance(
                        anchor=SourceAnchor(
                            block.id,
                            mysterious_start,
                            mysterious_start + len("mysterious"),
                            "mysterious",
                        ),
                        form="mysterious",
                        ipa="mɪˈstɪərɪəs",
                        variant="uk",
                        hint_id="ph-mysterious",
                        evidence=PronunciationEvidence(
                            "private-source",
                            "v1",
                            "e-mysterious",
                            "s1",
                            "adj",
                            "mysterious",
                            "mɪˈstɪərɪəs",
                            "Synthetic",
                        ),
                    ),
                ),
            ),
        ),
    )

    payload = client.get(f"/books/{scenario.book_id}/result").json()
    notes_json = payload["chapters"][0]["blocks"][0]["units"][0]["notes"]
    assert [
        (n["number"], n["marker_label"], n["body_language"], n["is_standalone_ipa"])
        for n in notes_json
    ] == [
        (1, "1", "en", False),
        (None, None, None, True),
        (2, "2", "ru", False),
    ]

    for response in (
        client.get(f"/books/{scenario.book_id}/result", headers={"accept": "text/html"}),
        client.get(
            f"/books/{scenario.book_id}/blocks/{block.id}",
            headers={"accept": "text/html", "x-linguary-fragment": "result-block"},
        ),
    ):
        assert response.status_code == 200
        tree = html.fromstring(response.text)
        refs = tree.xpath('//p[@class="lg-src"]//a[contains(@class, "lg-ref")]')
        assert [ref.xpath("./sup")[0].text for ref in refs] == ["1", "2"]
        assert all("lg-ref-ipa" not in (ref.get("class") or "").split() for ref in refs)

        regular_items = tree.xpath('//ol[@class="lg-notes"]/li[not(contains(@class, "lg-ipa-group"))]')
        assert len(regular_items) == 2
        assert regular_items[0].xpath('./span[@class="lg-num"]')[0].text == "1"
        en_p, = regular_items[0].xpath("./p")
        assert en_p.get("lang") == "en"
        assert en_p.text == "weak, soft, hard to see"

        assert regular_items[1].xpath('./span[@class="lg-num"]')[0].text == "2"
        ru_p, = regular_items[1].xpath("./p")
        assert ru_p.get("lang") == "ru"
        assert ru_p.text == "Тёплая улыбка."

        ipa_group, = tree.xpath('//ol[@class="lg-notes"]/li[contains(@class, "lg-ipa-group")]')
        ipa_item, = ipa_group.xpath('./span[@class="lg-ipa-item"]')
        assert ipa_item.xpath('./span[@class="lg-num"]') == []
        assert ipa_item.xpath('./span[@class="lg-term"]')[0].text == "mysterious"
        assert ipa_item.xpath('./span[@class="lg-ipa"]')[0].text == "/mɪˈstɪəriəs/"
        assert ipa_group.text_content().strip() == "mysterious /mɪˈstɪəriəs/"


def test_result_groups_renders_grouped_ipa_key_without_us_noise_for_uk_book(
    client: TestClient, application: Application
) -> None:
    """`result_groups.html` groups IPA key in canonical `IPA_GROUP_LABELS` order and cleans UK-only copy."""
    from linguary.application.book_overview import BookResultSummary
    from linguary.application.layout.ipa_reference import IPA_GROUP_LABELS, IpaSymbol
    from linguary.domain.content_plan import SourceAnchor
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence
    from linguary.web.schemas import BookResultResponse

    text = "The zorpblat echoed softly."
    scenario = store_book(
        application,
        book_id="book-uk-grouped-ipa-key",
        status=BookStatus.COMPLETED,
        chapters=((text,),),
        treatments={0: (BlockTreatment.READ_AS_IS,)},
    )
    block, = scenario.section().ordered_blocks
    word_start = text.index("zorpblat")
    # Covers all 5 canonical groups: short_vowels (ɒ, i), long_vowels (ɔː), diphthongs (əʊ),
    # consonants (tʃ), stress (ˈ).
    uk_ipa = "ˈtʃɒɔːəʊi"
    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                block_id=block.id,
                treatment=BlockTreatment.READ_AS_IS,
                pronunciation_assistances=(
                    PronunciationAssistance(
                        anchor=SourceAnchor(
                            block.id,
                            word_start,
                            word_start + len("zorpblat"),
                            "zorpblat",
                        ),
                        form="zorpblat",
                        ipa=uk_ipa,
                        variant="uk",
                        hint_id="ph-zorpblat",
                        evidence=PronunciationEvidence(
                            "private-source",
                            "v1",
                            "e-zorpblat",
                            "s1",
                            "noun",
                            "zorpblat",
                            uk_ipa,
                            "Synthetic",
                        ),
                    ),
                ),
            ),
        ),
    )

    payload = client.get(f"/books/{scenario.book_id}/result").json()
    ipa_rows = payload["ipa_key"]
    expected_groups = [group_id for group_id, _ in IPA_GROUP_LABELS]
    expected_labels = [label for _, label in IPA_GROUP_LABELS]

    seen_groups: list[str] = []
    for row in ipa_rows:
        if not seen_groups or seen_groups[-1] != row["group"]:
            seen_groups.append(row["group"])
    assert seen_groups == expected_groups

    by_symbol = {row["symbol"]: row for row in ipa_rows}
    assert by_symbol["əʊ"]["example"] == "go /ɡəʊ/"
    assert by_symbol["əʊ"]["description"] == "от слабого «э»/«а» к «у»"
    assert by_symbol["tʃ"]["example"] == "chin /tʃɪn/"
    assert by_symbol["ˈ"]["example"] == "begin /bɪˈɡɪn/"
    assert "US" not in by_symbol["i"]["description"]
    assert "перед гласным" not in by_symbol["i"]["description"]
    assert "(UK)" not in by_symbol["ɒ"]["example"]

    tree = _groups_tree(client, scenario)
    # Legend key notice is plain text inside <p>, without an <a href="#ipa-key"> hyperlink.
    legend_key_paragraphs = [
        p for p in tree.xpath('.//section[@class="lg-sec"]/p') if "Ключ к знакам" in p.text_content()
    ]
    assert len(legend_key_paragraphs) == 1
    assert legend_key_paragraphs[0].xpath('.//a') == []
    assert tree.xpath('.//a[@href="#ipa-key"]') == []

    table, = tree.xpath('.//table[@class="lg-key"]')
    group_headers = [
        cell.text_content().strip()
        for cell in table.xpath('./tbody/tr[@class="lg-key-group"]/th[@colspan="3"]')
    ]
    assert group_headers == expected_labels
    table_text = table.text_content()
    assert "US" not in table_text
    assert "(UK)" not in table_text
    assert "chin /tʃɪn/" in table_text
    assert "begin /bɪˈɡɪn/" in table_text
    assert tree.xpath('.//a[@class="pronunciation-source-notices"]/@href') == [
        f"{client.base_url}/pronunciation-sources"
    ]

    # Fallback to `conditions["pronunciation_variant"]` when pronunciations are empty,
    # plus fallback group for custom 3-arg IpaSymbol.
    with application.unit_of_work.transaction() as uow:
        book_rec = uow.books.get(scenario.book_id)
        assert book_rec is not None
    fallback_dto = BookResultResponse.of_result(
        BookResultSummary(
            book=book_rec,
            conditions={"pronunciation_variant": "uk"},
            ipa_key=(
                IpaSymbol("əʊ", "go /ɡəʊ/ (UK)", "от слабого «э»/«а» к «у»; в US — /oʊ/", "diphthongs"),
                IpaSymbol("ʔ", "uh-oh /ˈʌʔəʊ/", "гортанная смычка"),
            ),
        )
    )
    assert fallback_dto.ipa_key[0].example == "go /ɡəʊ/"
    assert fallback_dto.ipa_key[0].description == "от слабого «э»/«а» к «у»"
    assert fallback_dto.ipa_key[0].group == "diphthongs"
    assert fallback_dto.ipa_key[0].group_label == "Дифтонги"
    assert fallback_dto.ipa_key[1].group == "other"
    assert fallback_dto.ipa_key[1].group_label == "Прочие знаки"

    css = client.get("/static/linguary.css").text
    assert "tr.lg-key-group th" in css
    assert ".lg-example-ref-ipa" not in css


async def test_mr4_persisted_a2_layout_rules_match_across_web_and_epub_export(
    client: TestClient, application: Application
) -> None:
    """MR 4: Web result and EPUB export apply identical pure-gloss dedup, approved-name filter,
    sense preservation, explanation preservation, and GLOSSARY_ONLY reserve on persisted results."""
    from zipfile import ZipFile

    from linguary.domain import ConceptType, GlossaryHint, TermConcept, TermStatus, TermVariant
    from linguary.domain.content_plan import ContentEvidence, ContentPlan, SourceAnchor
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    c1_t0 = "Hogwarts had a cauldron, a pocket, and a heavy trunk near Diagon Alley."
    c2_t0 = "A cauldron stood near a goblet beside a tree trunk."
    c2_t1 = "The cauldron bubbled loudly."
    scenario = store_book(
        application,
        status=BookStatus.READY_TO_EXPORT,
        chapters=((c1_t0,), (c2_t0, c2_t1)),
        treatments={
            0: (BlockTreatment.GLOSSARY_ONLY,),
            1: (BlockTreatment.GLOSSARY_ONLY, BlockTreatment.GLOSSARY_ONLY),
        },
    )
    plan = ContentPlan(version=3, profile="content-plan-v3")
    with application.unit_of_work.transaction() as uow:
        book = uow.books.get(scenario.book_id)
        assert book is not None
        application.book_conditions.create(
            uow, book, application.runtime_settings.revision, reader_level="a2"
        )
        for analysis in uow.analyses.list_for_book(scenario.book_id):
            uow.analyses.save(scenario.book_id, replace(analysis, content_plan=plan))
        for concept in (
            TermConcept(
                "c-hog-int", scenario.book_id, ConceptType.PLACE, "Hogwarts", TermStatus.APPROVED,
                (TermVariant("c-hog-int", "ru", "Хогвартс", TermStatus.APPROVED),),
            ),
            TermConcept(
                "c-diag-int", scenario.book_id, ConceptType.PLACE, "Diagon Alley", TermStatus.APPROVED,
                (TermVariant("c-diag-int", "ru", "Косой переулок", TermStatus.APPROVED),),
            ),
        ):
            uow.glossary.save(concept)
    b1_0, = scenario.block_ids(0)
    b2_0, b2_1 = scenario.block_ids(1)
    caul_start = c2_t1.index("cauldron")
    ev = ContentEvidence(plan.sha256, (), version=plan.version)
    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                b1_0,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(
                    GlossaryHint("Hogwarts", "Хогвартс"),          # approved proper name pure gloss -> dropped
                    GlossaryHint("pocket", "карман"),              # expanded A1 simple word -> dropped
                    GlossaryHint("Diagon Alley", "Косой переулок", "Игра слов: звучит как diagonally."),
                    GlossaryHint("cauldron", "котёл"),
                    GlossaryHint("trunk", "сундук"),
                ),
                content_evidence=ev,
            ),
            BlockProcessingResult(
                b2_0,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(
                    GlossaryHint("cauldron", "котёл"),       # repeated pure gloss in Ch2 -> suppressed
                    GlossaryHint("goblet", "кубок"),         # first needed hint -> kept
                    GlossaryHint("trunk", "ствол дерева"),   # different sense -> preserved
                ),
                language_notes=(
                    LanguageNote("ln-c2-dup", b2_0, "cauldron", "«cauldron» — котёл."),
                ),
                content_evidence=ev,
            ),
            BlockProcessingResult(
                b2_1,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(GlossaryHint("cauldron", "котёл"),),  # sole hint + IPA -> kept as reserve
                pronunciation_assistances=(
                    PronunciationAssistance(
                        SourceAnchor(b2_1, caul_start, caul_start + len("cauldron"), "cauldron"),
                        "cauldron", "ˈkɔːldrən", "uk", "ph-c2-caul",
                        PronunciationEvidence("synthetic", "v1", "e-caul", "s-1", "noun", "cauldron", "ˈkɔːldrən", "Synthetic"),
                    ),
                ),
                content_evidence=ev,
            ),
        ),
    )

    pin_conditions(application, scenario.book_id)
    web_body = client.get(f"/books/{scenario.book_id}/result").json()
    web_blocks = {b["block_id"]: b for ch in web_body["chapters"] for b in ch["blocks"]}
    assert [n["term"] for n in web_blocks[b1_0]["units"][0]["notes"]] == ["cauldron", "trunk", "Diagon Alley"]
    assert [(n["term"], n["body"]) for n in web_blocks[b2_0]["units"][0]["notes"]] == [
        ("goblet", ["кубок"]),
        ("trunk", ["ствол дерева"]),
    ]
    assert [(n["term"], n["body"]) for n in web_blocks[b2_1]["units"][0]["notes"]] == [
        ("cauldron", ["котёл"]),
    ]

    export_resp = client.post(f"/books/{scenario.book_id}/export")
    assert export_resp.status_code == 202, export_resp.text
    assert all(t.status is TaskStatus.SUCCEEDED for t in await drain_tasks(application))
    dl = client.get(f"/books/{scenario.book_id}/download")
    assert dl.status_code == 200

    from io import BytesIO
    with ZipFile(BytesIO(dl.content)) as zf:
        ch_docs = [
            html.fromstring(zf.read(next(n for n in zf.namelist() if n.endswith(sec.source_resource_path))))
            for sec in scenario.document.ordered_sections
        ]
    ch1_tree, ch2_tree = ch_docs
    ch1_note_texts = [li.text_content() for li in ch1_tree.xpath('.//ol[@class="lg-notes"]/li')]
    ch2_note_texts = [li.text_content() for li in ch2_tree.xpath('.//ol[@class="lg-notes"]/li')]

    assert any("Diagon Alley" in t and "diagonally" in t for t in ch1_note_texts)
    assert any("cauldron" in t and "котёл" in t for t in ch1_note_texts)
    assert any("trunk" in t and "сундук" in t for t in ch1_note_texts)
    assert not any("Хогвартс" in t for t in ch1_note_texts)
    assert not any("карман" in t for t in ch1_note_texts)

    # Ch2 EPUB matches Web: `goblet`, `trunk` (ствол дерева), and sole-reserve `cauldron` (котёл),
    # with ZERO duplicate `«cauldron» — котёл.` LanguageNote!
    assert len(ch2_note_texts) == 3
    assert any("goblet" in t and "кубок" in t for t in ch2_note_texts)
    assert any("trunk" in t and "ствол дерева" in t for t in ch2_note_texts)
    assert sum(1 for t in ch2_note_texts if "cauldron" in t and "котёл" in t) == 1


async def test_mr5_persisted_uk_ipa_projection_and_a2_priority_match_across_web_and_epub(
    client: TestClient, application: Application
) -> None:
    """MR 5: Web result and EPUB export produce identical UK IPA normalization, unstressed filter,
    manual override preservation, updated `ə` reference, and A2 simple-word deprioritization."""
    from io import BytesIO
    from zipfile import ZipFile

    from linguary.domain import GlossaryHint
    from linguary.domain.content_plan import ContentEvidence, ContentPlan, SourceAnchor
    from linguary.domain.pronunciation import (
        GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        GLOSSARY_PRONUNCIATION_SOURCE_ID,
        GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
        PronunciationAssistance,
        PronunciationEvidence,
    )

    filler = " ".join(["calm"] * 45)
    t0 = f"A scented ghost will appear and disappear near direction {filler}."
    t1 = f"The creature roasted a marshmallow beside quidditch {filler}."
    t2 = f"She wore a daydress near the mirror {filler}."
    scenario = store_book(
        application,
        book_id="book-mr5-uk-ipa-parity",
        status=BookStatus.READY_TO_EXPORT,
        chapters=((t0, t1, t2),),
        treatments={
            0: (
                BlockTreatment.READ_AS_IS,
                BlockTreatment.TRANSLATE,
                BlockTreatment.GLOSSARY_ONLY,
            ),
        },
    )
    plan = ContentPlan(version=3, profile="content-plan-v3")
    with application.unit_of_work.transaction() as uow:
        book = uow.books.get(scenario.book_id)
        assert book is not None
        application.book_conditions.create(
            uow,
            book,
            application.runtime_settings.revision,
            reader_level="a2",
            pronunciation_variant="uk",
        )
        for analysis in uow.analyses.list_for_book(scenario.book_id):
            uow.analyses.save(scenario.book_id, replace(analysis, content_plan=plan))

    b0, b1, b2 = scenario.block_ids(0)
    ev = ContentEvidence(plan.sha256, (), version=plan.version)

    def _auto(block_id: str, text: str, word: str, ipa: str, pid: str) -> PronunciationAssistance:
        start = text.index(word)
        return PronunciationAssistance(
            SourceAnchor(block_id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            pid,
            PronunciationEvidence(
                "wiktionary-kaikki",
                "wiktionary-kaikki@2026-10-30:parser-1",
                f"uk:1:{word}",
                None,
                None,
                word,
                ipa,
                "Wiktionary",
                kind="lexicon_form",
                license_id="CC-BY-SA-4.0",
                source_uri="https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz",
            ),
        )

    def _manual(block_id: str, text: str, word: str, ipa: str, pid: str) -> PronunciationAssistance:
        start = text.index(word)
        return PronunciationAssistance(
            SourceAnchor(block_id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            pid,
            PronunciationEvidence(
                GLOSSARY_PRONUNCIATION_SOURCE_ID,
                GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
                f"glossary:{word}:uk",
                None,
                None,
                word,
                ipa,
                GLOSSARY_PRONUNCIATION_ATTRIBUTION,
                kind="glossary_approved",
            ),
        )

    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                b0,
                BlockTreatment.READ_AS_IS,
                pronunciation_assistances=(
                    _auto(b0, t0, "scented", "sɛntɪd", "ph-scented-auto"),
                    _auto(b0, t0, "appear", "əˈpɪə", "ph-appear"),
                    _auto(b0, t0, "disappear", "ˌdɪsəˈpɪə", "ph-disappear"),
                    _manual(b0, t0, "direction", "dɪˈrɛkʃən", "ph-dir-manual"),
                ),
                content_evidence=ev,
            ),
            BlockProcessingResult(
                b1,
                BlockTreatment.TRANSLATE,
                translated_text="Существо поджарило зефир рядом с квиддичем.",
                pronunciation_assistances=(
                    _auto(b1, t1, "creature", "ˈkriːtʃə", "ph-creature"),
                    _auto(b1, t1, "marshmallow", "mɑːʃˈmæləʊ", "ph-marshmallow"),
                    _manual(b1, t1, "quidditch", "kwɪdɪtʃ", "ph-quid-manual"),
                ),
                content_evidence=ev,
            ),
            BlockProcessingResult(
                b2,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(
                    GlossaryHint("daydress", "повседневное платье"),
                    GlossaryHint("mirror", "зеркало"),
                ),
                pronunciation_assistances=(
                    _auto(b2, t2, "daydress", "ˈdeɪdres", "ph-daydress"),
                    _auto(b2, t2, "mirror", "ˈmɪrə", "ph-mirror"),
                ),
                content_evidence=ev,
            ),
        ),
    )

    pin_conditions(application, scenario.book_id)
    web_body = client.get(f"/books/{scenario.book_id}/result").json()
    web_blocks = {b["block_id"]: b for ch in web_body["chapters"] for b in ch["blocks"]}

    # Persisted auto-picked unstressed UK `scented /sɛntɪd/` is excluded; manual `direction` & `quidditch` survive;
    # A2 simple `appear` & `disappear` lose standalone slots to `creature` & `marshmallow` (`/ˌmɑːʃˈmæləʊ/`);
    # attached `daydress` (`/ˈdeɪdrɛs/`) & `mirror` (`/ˈmɪrə/`) survive.
    assert [
        (n["term"], n["ipa"], n["variant"], n["is_standalone_ipa"])
        for n in web_blocks[b0]["units"][0]["notes"]
    ] == [("direction", "/dɪˈrɛkʃən/", "uk", True)]
    assert [
        (n["term"], n["ipa"], n["variant"], n["is_standalone_ipa"])
        for n in web_blocks[b1]["units"][0]["notes"]
    ] == [
        ("creature", "/ˈkriːtʃə/", "uk", True),
        ("marshmallow", "/ˌmɑːʃˈmæləʊ/", "uk", True),
        ("quidditch", "/kwɪdɪtʃ/", "uk", True),
    ]
    assert [
        (n["term"], n["ipa"], n["is_standalone_ipa"])
        for n in web_blocks[b2]["units"][0]["notes"]
    ] == [
        ("daydress", "/ˈdeɪdrɛs/", False),
        ("mirror", "/ˈmɪrə/", False),
    ]
    assert "scented" not in {
        occ["quote"] for b in web_blocks.values() for occ in b.get("pronunciations", [])
    }

    web_ipa_by_symbol = {row["symbol"]: row for row in web_body["ipa_key"]}
    assert "e" not in web_ipa_by_symbol
    assert {"ɛ", "eɪ", "ə"} <= set(web_ipa_by_symbol)
    assert (
        web_ipa_by_symbol["ə"]["description"]
        == "слабый безударный звук между «а» и «э» (как первое «о» в «молоко»)"
    )

    web_tree = _groups_tree(client, scenario)
    web_html_text = web_tree.text_content()
    assert "/ˌmɑːʃˈmæləʊ/" in web_html_text
    assert "/ˈdeɪdrɛs/" in web_html_text
    assert "/kwɪdɪtʃ/" in web_html_text
    assert "/sɛntɪd/" not in web_html_text
    assert "слабый безударный звук между «а» и «э» (как первое «о» в «молоко»)" in web_html_text

    # Export EPUB and verify exact parity with Web.
    export_resp = client.post(f"/books/{scenario.book_id}/export")
    assert export_resp.status_code == 202, export_resp.text
    assert all(t.status is TaskStatus.SUCCEEDED for t in await drain_tasks(application))
    dl = client.get(f"/books/{scenario.book_id}/download")
    assert dl.status_code == 200

    with ZipFile(BytesIO(dl.content)) as zf:
        sec_path = scenario.document.ordered_sections[0].source_resource_path
        ch_tree = html.fromstring(
            zf.read(next(n for n in zf.namelist() if n.endswith(sec_path)))
        )
        ipa_key_tree = html.fromstring(
            zf.read(next(n for n in zf.namelist() if n.endswith("ipa-key.xhtml")))
        )

    epub_ol_texts = [li.text_content() for li in ch_tree.xpath('.//ol[@class="lg-notes"]/li')]
    epub_aux_texts = [li.text_content() for li in ch_tree.xpath('.//ul[@class="lg-notes-aux"]/li')]
    assert ch_tree.xpath('.//ol[@class="lg-notes"]//li//p | .//ul[@class="lg-notes-aux"]//li//p') == []
    epub_joined = "\n".join((*epub_ol_texts, *epub_aux_texts))
    assert "/ˈdeɪdrɛs/" in "\n".join(epub_ol_texts)
    assert "/ˈmɪrə/" in "\n".join(epub_ol_texts)
    assert "/ˌmɑːʃˈmæləʊ/" in "\n".join(epub_aux_texts)
    assert "/dɪˈrɛkʃən/" in "\n".join(epub_aux_texts)
    assert "/kwɪdɪtʃ/" in "\n".join(epub_aux_texts)
    assert "/ˈkriːtʃə/" in "\n".join(epub_aux_texts)
    assert "/ˌmɑːʃˈmæləʊ/" in epub_joined
    assert "/ˈdeɪdrɛs/" in epub_joined
    assert "/ˈmɪrə/" in epub_joined
    assert "/dɪˈrɛkʃən/" in epub_joined
    assert "/kwɪdɪtʃ/" in epub_joined
    assert "/ˈkriːtʃə/" in epub_joined
    assert "/sɛntɪd/" not in epub_joined
    assert "/əˈpɪə/" not in epub_joined
    assert "/ˌdɪsəˈpɪə/" not in epub_joined

    epub_key_symbols = [
        cell.text_content().strip()
        for cell in ipa_key_tree.xpath('.//table[@class="lg-key"]//td[1]')
    ]
    assert epub_key_symbols == [row["symbol"] for row in web_body["ipa_key"]]
    assert "e" not in epub_key_symbols
    assert "слабый безударный звук между «а» и «э» (как первое «о» в «молоко»)" in ipa_key_tree.text_content()


@pytest.mark.asyncio
async def test_mr5_web_and_epub_parity_for_titled_speakers_cumulative_pause_false_friend_and_aspect_dedup(
    client: TestClient, application: Application
) -> None:
    """MR 5: Web and EPUB match for Uncle/Aunt speakers from note, 2+1 pause reset, `Ложный друг.` on GlossaryHint, and aspect dedup."""
    from io import BytesIO
    from zipfile import ZipFile

    from linguary.domain import (
        ConceptType,
        GlossaryHint,
        TermConcept,
        TermStatus,
        TermVariant,
    )
    from linguary.domain.content_plan import ContentEvidence, ContentPlan, ContextFact, SourceAnchor

    t0 = "‘Get inside!’"
    t1 = "‘Hello,’ said Harry."
    t2 = "The snake jabbed its tail at a sign. Harry peered at it."
    t3 = "Boa Constrictor, Brazil."
    t4 = "‘Was it nice there?’"
    t5 = "She adjusted her spectacles and began to whisper."
    t6 = "He whispered near the cauldron."
    t7 = "They kept whispering."

    scenario = store_book(
        application,
        book_id="book-mr5-a2-parity",
        status=BookStatus.READY_TO_EXPORT,
        chapters=((t0, t1, t2, t3, t4, t5, t6, t7),),
        treatments={
            0: (
                BlockTreatment.READ_AS_IS,
                BlockTreatment.READ_AS_IS,
                BlockTreatment.READ_AS_IS,
                BlockTreatment.READ_AS_IS,
                BlockTreatment.READ_AS_IS,
                BlockTreatment.GLOSSARY_ONLY,
                BlockTreatment.GLOSSARY_ONLY,
                BlockTreatment.GLOSSARY_ONLY,
            ),
        },
    )
    b0, b1, b2, b3, b4, b5, b6, b7 = scenario.block_ids(0)
    plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        context_facts=(
            ContextFact("f-vern", "speaker", (SourceAnchor(b0, 0, len(t0), t0),), SourceAnchor(b0, 0, len(t0), t0), "Uncle Vernon", "inferred"),
            ContextFact("f-h4", "speaker", (SourceAnchor(b4, 0, len(t4), t4),), SourceAnchor(b4, 0, len(t4), t4), "Harry", "inferred"),
        ),
    )
    concepts = (
        TermConcept(
            id="c-mr-d",
            book_id=scenario.book_id,
            type=ConceptType.PERSON,
            canonical_source_text="Mr Dursley",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-mr-d", "ru", "мистер Дёрсли", TermStatus.APPROVED),),
            note="Мужской род; Vernon → «Вернон».",
        ),
        TermConcept(
            id="c-harry",
            book_id=scenario.book_id,
            type=ConceptType.PERSON,
            canonical_source_text="Harry",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-harry", "ru", "Гарри", TermStatus.APPROVED),),
        ),
    )
    with application.unit_of_work.transaction() as uow:
        book = uow.books.get(scenario.book_id)
        assert book is not None
        application.book_conditions.create(
            uow, book, application.runtime_settings.revision, reader_level="a2",
        )
        for analysis in uow.analyses.list_for_book(scenario.book_id):
            uow.analyses.save(scenario.book_id, replace(analysis, content_plan=plan))
        for concept in concepts:
            uow.glossary.save(concept)

    ev = ContentEvidence(plan.sha256, (), version=plan.version)
    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(b0, BlockTreatment.READ_AS_IS, content_evidence=ev),
            BlockProcessingResult(b1, BlockTreatment.READ_AS_IS, content_evidence=ev),
            BlockProcessingResult(b2, BlockTreatment.READ_AS_IS, content_evidence=ev),
            BlockProcessingResult(b3, BlockTreatment.READ_AS_IS, content_evidence=ev),
            BlockProcessingResult(b4, BlockTreatment.READ_AS_IS, content_evidence=ev),
            BlockProcessingResult(
                b5,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(
                    GlossaryHint("spectacles", "очки", "Не путайте с русским «спектакль»."),
                    GlossaryHint("to whisper", "шептать"),
                ),
                content_evidence=ev,
            ),
            BlockProcessingResult(
                b6,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(
                    GlossaryHint("whispered", "прошептать"),
                    GlossaryHint("cauldron", "котёл"),
                ),
                content_evidence=ev,
            ),
            BlockProcessingResult(
                b7,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(GlossaryHint("whispering", "перешёптываться"),),
                content_evidence=ev,
            ),
        ),
    )

    pin_conditions(application, scenario.book_id)
    web_body = client.get(f"/books/{scenario.book_id}/result").json()
    web_blocks = {b["block_id"]: b for ch in web_body["chapters"] for b in ch["blocks"]}

    assert web_blocks[b0]["units"][0]["speaker"] == "дядя Вернон"
    assert web_blocks[b4]["units"][0]["speaker"] == "Гарри"
    spec_note = next(n for n in web_blocks[b5]["units"][0]["notes"] if n["term"] == "spectacles")
    assert spec_note["labels"] == ["Ложный друг."]
    assert [n["term"] for n in web_blocks[b6]["units"][0]["notes"]] == ["cauldron"]
    assert [(n["term"], n["body"]) for n in web_blocks[b7]["units"][0]["notes"]] == [
        ("whispering", ["перешёптываться"]),
    ]

    export_resp = client.post(f"/books/{scenario.book_id}/export")
    assert export_resp.status_code == 202, export_resp.text
    assert all(t.status is TaskStatus.SUCCEEDED for t in await drain_tasks(application))
    dl = client.get(f"/books/{scenario.book_id}/download")
    assert dl.status_code == 200
    with ZipFile(BytesIO(dl.content)) as zf:
        sec_path = scenario.document.ordered_sections[0].source_resource_path
        ch_text = html.fromstring(
            zf.read(next(n for n in zf.namelist() if n.endswith(sec_path)))
        ).text_content()

    assert "Говорит дядя Вернон" in ch_text
    assert "Говорит Гарри" in ch_text
    assert "Ложный друг." in ch_text
    assert "прошептать" not in ch_text
    assert "перешёптываться" in ch_text


@pytest.mark.asyncio
async def test_mr6_uk_ipa_web_and_epub_end_to_end(
    client: TestClient, application: Application
) -> None:
    """MR 6 end-to-end: Web and EPUB match on `faltered`, `mysterious`, `beard`, `to guess (guess /ɡɛs/)`,
    `to cling (clung) /klʌŋ/`, standalone selection (`climbing`/`scissors`/`handkerchief`/`sign` vs `daughter`/`amigo`),
    and UK IPA key copy for `i`."""
    from io import BytesIO
    from zipfile import ZipFile

    from linguary.domain import GlossaryHint
    from linguary.domain.content_plan import ContentEvidence, ContentPlan, SourceAnchor
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    filler = " ".join(["quietly"] * 500)
    t0 = f"Can you guess why he faltered near the mysterious beard? {filler}"
    t1 = f"She clung while climbing with scissors, a handkerchief, and a sign. {filler}"
    t2 = f"His daughter greeted an amigo at the doorway. {filler}"
    scenario = store_book(
        application,
        book_id="book-mr6-uk-ipa",
        status=BookStatus.COMPLETED,
        chapters=((t0, t1, t2),),
        treatments={
            0: (
                BlockTreatment.GLOSSARY_ONLY,
                BlockTreatment.GLOSSARY_ONLY,
                BlockTreatment.READ_AS_IS,
            )
        },
    )
    b0, b1, b2 = [blk.id for blk in scenario.section().ordered_blocks]

    def _p(block_id: str, text: str, word: str, ipa: str, pid: str) -> PronunciationAssistance:
        start = text.index(word)
        return PronunciationAssistance(
            SourceAnchor(block_id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            pid,
            PronunciationEvidence(
                "wiktionary-kaikki",
                "wiktionary-kaikki@2026-10-30:parser-1",
                f"uk:1:{word}",
                None,
                None,
                word,
                ipa,
                "Wiktionary",
                kind="lexicon_form",
                license_id="CC-BY-SA-4.0",
                source_uri="https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz",
            ),
        )

    plan = ContentPlan(version=3, profile="content-plan-v3")
    with application.unit_of_work.transaction() as uow:
        book = uow.books.get(scenario.book_id)
        assert book is not None
        application.book_conditions.create(
            uow, book, application.runtime_settings.revision, reader_level="a2",
        )
        for analysis in uow.analyses.list_for_book(scenario.book_id):
            uow.analyses.save(scenario.book_id, replace(analysis, content_plan=plan))

    ev = ContentEvidence(plan.sha256, (), version=plan.version)
    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                b0,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(GlossaryHint("to guess", "угадать"),),
                pronunciation_assistances=(
                    _p(b0, t0, "guess", "ɡɛs", "p-guess"),
                    _p(b0, t0, "faltered", "ˈfɒltəd", "p-faltered"),
                    _p(b0, t0, "mysterious", "mɪˈstɪərɪəs", "p-mysterious"),
                    _p(b0, t0, "beard", "bˈiəd", "p-beard"),
                ),
                content_evidence=ev,
            ),
            BlockProcessingResult(
                b1,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(GlossaryHint("to cling", "цепляться"),),
                pronunciation_assistances=(
                    _p(b1, t1, "clung", "klʌŋ", "p-clung"),
                    _p(b1, t1, "climbing", "ˈklaɪmɪŋ", "p-climbing"),
                    _p(b1, t1, "scissors", "ˈsɪzəz", "p-scissors"),
                    _p(b1, t1, "handkerchief", "ˈhæŋkətʃɪf", "p-handkerchief"),
                    _p(b1, t1, "sign", "saɪn", "p-sign"),
                ),
                content_evidence=ev,
            ),
            BlockProcessingResult(
                b2,
                BlockTreatment.READ_AS_IS,
                pronunciation_assistances=(
                    _p(b2, t2, "daughter", "ˈdɔːtə", "p-daughter"),
                    _p(b2, t2, "amigo", "əˈmiːɡəʊ", "p-amigo"),
                ),
                content_evidence=ev,
            ),
        ),
    )

    pin_conditions(application, scenario.book_id)
    web_json = client.get(f"/books/{scenario.book_id}/result").json()
    by_sym = {row["symbol"]: row for row in web_json["ipa_key"]}
    assert "в конце слова и перед гласной" in by_sym["i"]["description"]

    web_html = client.get(f"/books/{scenario.book_id}/result", headers={"accept": "text/html"}).text
    web_text = html.fromstring(web_html).text_content()

    export_resp = client.post(f"/books/{scenario.book_id}/export")
    assert export_resp.status_code == 202, export_resp.text
    assert all(t.status is TaskStatus.SUCCEEDED for t in await drain_tasks(application))
    dl = client.get(f"/books/{scenario.book_id}/download")
    assert dl.status_code == 200
    with ZipFile(BytesIO(dl.content)) as zf:
        sec_path = scenario.document.ordered_sections[0].source_resource_path
        ch_text = html.fromstring(
            zf.read(next(n for n in zf.namelist() if n.endswith(sec_path)))
        ).text_content()
        ipa_key_text = html.fromstring(
            zf.read(next(n for n in zf.namelist() if n.endswith("ipa-key.xhtml")))
        ).text_content()

    for rendered in (web_text, ch_text):
        assert "to guess (guess /ɡɛs/)" in rendered
        assert "to cling (clung) /klʌŋ/" in rendered
        assert "faltered /ˈfɔːltəd/" in rendered
        assert "mysterious /mɪˈstɪəriəs/" in rendered
        assert "beard /bɪəd/" in rendered
        assert "climbing /ˈklaɪmɪŋ/" in rendered
        assert "scissors /ˈsɪzəz/" in rendered
        assert "handkerchief /ˈhæŋkətʃɪf/" in rendered
        assert "sign /saɪn/" in rendered
        assert "daughter /" not in rendered
        assert "amigo /" not in rendered
    assert "в конце слова и перед гласной" in ipa_key_text



