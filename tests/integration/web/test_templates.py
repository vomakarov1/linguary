"""HTML screens of server Web UI (P4.T4)."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest
from fastapi.testclient import TestClient
from lxml import html
from web_scenario import (
    WebScenario,
    glossary_candidate,
    hinted_result,
    start_run,
    store_book,
    store_task,
    translated_result,
)

from linguary.application.ports.persistence import ExportValidationStatus
from linguary.application.use_cases.approve_glossary import (
    GlossaryDecision,
    GlossaryDecisionCommand,
)
from linguary.composition import Application
from linguary.domain import (
    BlockProcessingResult,
    BlockSegment,
    BlockTreatment,
    BlockType,
    BookStatus,
    ConceptType,
    ErrorType,
    GlossaryHint,
    LanguageNote,
    ProcessingTask,
    TaskError,
    TaskStatus,
    TaskType,
)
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
from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

HTML_HEADERS = {"accept": "text/html"}
RESULT_FRAGMENT_HEADERS = {**HTML_HEADERS, "x-linguary-fragment": "result-block"}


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


def _pronunciation_book(
    application: Application,
    *,
    texts: tuple[str, ...] = ("zorph", "zorph"),
    variant: Literal["uk", "us"] = "uk",
    meaning: bool = False,
    source_label: str = "Invented test data",
) -> WebScenario:
    """Persist invented pronunciations without contacting a dictionary."""
    treatment = BlockTreatment.GLOSSARY_ONLY if meaning else BlockTreatment.READ_AS_IS
    scenario = store_book(
        application,
        status=BookStatus.COMPLETED,
        chapters=tuple((text,) for text in texts),
        treatments={index: (treatment,) for index in range(len(texts))},
    )
    results = []
    for section in scenario.document.ordered_sections:
        block, = section.ordered_blocks
        positions = [
            index for index in range(len(block.text))
            if block.text.startswith("zorph", index)
        ]
        pronunciations = tuple(
            PronunciationAssistance(
                anchor=SourceAnchor(block.id, index, index + 5, "zorph"),
                form="zorph", ipa="ˈzɔːp", variant=variant, hint_id="ph-invented",
                evidence=PronunciationEvidence(
                    "private-source", "private-version", "entry-invented", "private-sense",
                    "noun", "zorph", "ˈzɔːp", source_label,
                ),
            )
            for index in positions
        )
        results.append(BlockProcessingResult(
            block_id=block.id, treatment=treatment,
            glossary_hints=(GlossaryHint("zorph", "выдуманное значение", "тестовая помета"),) if meaning else (),
            pronunciation_assistances=pronunciations,
        ))
    start_run(application, scenario, results=tuple(reversed(results)))
    return scenario


@pytest.mark.parametrize("variant", ["uk", "us"])
def test_pronunciation_template_shows_one_ipa_note_per_block_without_repeat_or_attribution(
    client: TestClient, application: Application, variant: Literal["uk", "us"]
) -> None:
    scenario = _pronunciation_book(application, variant=variant)
    response = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)
    tree = html.fromstring(response.text)
    notes = tree.xpath('//ol[@class="lg-notes"]/li')

    assert len(notes) == 1
    assert not tree.xpath('//a[@class="pronunciation-repeat"]')
    note = notes[0]
    assert {"lg-note-plain", "lg-ipa-group"} <= set((note.get("class") or "").split())
    assert note.xpath('./span[@class="lg-kind"]') == []
    ipa_item, = note.xpath('./span[@class="lg-ipa-item"]')
    term = ipa_item.xpath('./span[@class="lg-term"]')[0]
    ipa = ipa_item.xpath('./span[@class="lg-ipa"]')[0]
    assert term.text == "zorph"
    assert ipa.text == "/zɔːp/"
    assert (ipa.tail or "").strip() == ""
    assert f"({variant.upper()})" not in note.text_content()
    assert tree.xpath('//a[contains(@class, "lg-ref")]') == []
    assert not ipa_item.xpath('./span[@class="lg-num"]')
    assert response.text.count("/zɔːp/") == 1
    assert "Invented test data" not in response.text
    assert "entry-invented" not in response.text
    assert "private-" not in response.text


def test_pronunciation_template_without_translation(
    client: TestClient, application: Application
) -> None:
    scenario = _pronunciation_book(application, texts=("zorph",))
    tree = html.fromstring(client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS).text)

    assert tree.xpath('//span[@class="lg-ipa"]')
    assert not tree.xpath('//p[@class="lg-tr"] | //*[@class="translation"]')
    assert "В оригинале" in tree.text_content()


def test_pronunciation_template_combines_dictionary_meaning(
    client: TestClient, application: Application
) -> None:
    scenario = _pronunciation_book(application, texts=("A zorph.",), meaning=True)
    tree = html.fromstring(client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS).text)
    ipa, = tree.xpath('//span[@class="lg-ipa"]')
    item = ipa.getparent()
    term, = item.xpath('./span[@class="lg-term"]')

    assert item.tag == "li"
    assert term.tail == " "
    assert ipa.tail == " — "
    assert "выдуманное значение" in item.text_content()
    assert "тестовая помета" in item.text_content()
    assert len(tree.xpath('//article//li')) == 1
    assert tree.text_content().count("выдуманное значение") == 1


def test_pronunciation_template_separates_pieces_of_one_note(
    client: TestClient, application: Application
) -> None:
    """Two pieces of one note do not run together. EPUB already inserts this dash."""
    scenario = _pronunciation_book(application, texts=("A zorph.",), meaning=True)
    response = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)
    tree = html.fromstring(response.text)
    ipa, = tree.xpath('//span[@class="lg-ipa"]')
    paragraphs = ipa.getparent().xpath("./p")

    assert [paragraph.text for paragraph in paragraphs] == [
        "выдуманное значение",
        "тестовая помета",
    ]
    assert paragraphs[0].tail == " — "
    assert "</p> — <p>" in response.text


def test_pronunciation_template_folds_a_repeated_quote_into_one_note(
    client: TestClient, application: Application
) -> None:
    scenario = _pronunciation_book(application, texts=("zorph and zorph",), meaning=True)
    tree = html.fromstring(client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS).text)
    note, = tree.xpath('//ol[@class="lg-notes"]/li')

    assert "выдуманное значение" in note.text_content()
    assert note.xpath('./span[@class="lg-ipa"]')
    assert not tree.xpath('//a[@class="pronunciation-repeat"]')
    assert len(tree.xpath('//span[@class="lg-ipa"]')) == 1
    assert tree.text_content().count("выдуманное значение") == 1


def test_pronunciation_template_original_unchanged(
    client: TestClient, application: Application
) -> None:
    original = '“zorph” <em> & zorph…'
    scenario = _pronunciation_book(application, texts=(original,))
    tree = html.fromstring(client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS).text)
    source, = tree.xpath('//p[@class="lg-src"]')

    assert _plain_source(source) == original
    assert not source.xpath('.//*[not((self::a and contains(@class, "lg-ref")) or self::sup)]')
    refs = source.xpath('.//a[contains(@class, "lg-ref")]')
    assert refs == []


def test_pronunciation_template_fragment_refresh(
    client: TestClient, application: Application
) -> None:
    scenario = _pronunciation_book(application)
    primary_response = client.get(
        f"/books/{scenario.book_id}/blocks/{scenario.block_ids()[0]}", headers=RESULT_FRAGMENT_HEADERS,
    )
    primary = html.fromstring(primary_response.text)
    assert primary.xpath('//span[@class="lg-ipa"]')[0].text == "/zɔːp/"
    assert "Произношение:" not in primary.text_content()
    assert "(UK)" not in primary.text_content()
    assert 'class="lg-key"' not in primary_response.text
    for _ in range(2):
        response = client.get(
            f"/books/{scenario.book_id}/blocks/{scenario.block_ids(1)[0]}", headers=RESULT_FRAGMENT_HEADERS,
        )
        tree = html.fromstring(response.text)
        # Second occurrence of the same lemma `zorp` is deduplicated from standalone notes.
        assert tree.xpath('//span[@class="lg-ipa"]') == []
        assert not tree.xpath('//a[@class="pronunciation-repeat"] | //details[@class="ipa-guide"] | //table[@class="lg-key"]')
        assert _plain_source(tree.xpath('//p[@class="lg-src"]')[0]) == "zorph"

    identifier = scenario.block_ids()[0]
    with application.unit_of_work.transaction() as uow:
        result = next(item for item in uow.results.list_for_run(scenario.run_id) if item.block_id == identifier)
        previous, = result.pronunciation_assistances
        updated = replace(
            previous, ipa="ˈzɛp", hint_id="ph-refreshed",
            evidence=replace(previous.evidence, dictionary_ipa="ˈzɛp"),
        )
        uow.results.replace_results(scenario.run_id, [replace(result, pronunciation_assistances=(updated,))])
    response = client.get(
        f"/books/{scenario.book_id}/blocks/{identifier}", headers=RESULT_FRAGMENT_HEADERS,
    )
    tree = html.fromstring(response.text)
    assert tree.xpath('//span[@class="lg-ipa"]')[0].text == "/zɛp/"
    assert not tree.xpath('//a[@class="pronunciation-repeat"] | //details[@class="ipa-guide"] | //table[@class="lg-key"]')
    assert _plain_source(tree.xpath('//p[@class="lg-src"]')[0]) == "zorph"


def test_ipa_key_is_visible_once_and_the_block_fragment_has_no_guide(
    client: TestClient, application: Application
) -> None:
    scenario = _pronunciation_book(application, texts=("zorph",))
    response = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)
    fragment = client.get(
        f"/books/{scenario.book_id}/blocks/{scenario.block_ids()[0]}", headers=RESULT_FRAGMENT_HEADERS,
    )
    tree = html.fromstring(response.text)
    table, = tree.xpath('//table[@class="lg-key"]')

    assert not tree.xpath('//details[@class="ipa-guide"]')
    assert 'class="lg-key"' not in fragment.text
    assert table.get("hidden") is None
    assert not table.xpath('.//script | .//iframe | .//*[@hidden] | .//*[@aria-hidden="true"]')
    assert "ɔː" in table.text_content()
    assert "долгое «о»" in table.text_content()
    assert "Международный фонетический алфавит" not in response.text
    assert "вторичное" not in response.text


def test_pronunciation_template_omits_attribution_without_injecting_markup(
    client: TestClient, application: Application
) -> None:
    label = '<script>alert("source")</script>'
    scenario = _pronunciation_book(application, texts=("zorph",), source_label=label)
    response = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)
    tree = html.fromstring(response.text)

    assert tree.xpath('//span[@class="lg-ipa"]')
    assert not tree.xpath('//script[not(@src)]')
    assert "alert(" not in response.text
    assert label not in response.text


def test_pronunciation_template_without_confirmed_assistance(
    client: TestClient, application: Application
) -> None:
    scenario = store_book(application, status=BookStatus.COMPLETED)
    start_run(application, scenario)
    tree = html.fromstring(client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS).text)

    assert not tree.xpath('//*[@class="pronunciation"] | //a[@class="pronunciation-repeat"] | //details[@class="ipa-guide"]')


def test_root_redirects_to_books_screen(client: TestClient) -> None:
    """Root of local server opens the first UI screen."""
    redirect = client.get("/", headers=HTML_HEADERS, follow_redirects=False)
    response = client.get("/", headers=HTML_HEADERS)

    assert redirect.status_code == 303
    assert redirect.headers["location"] == "/books"
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Загрузить" in response.text


def test_books_screen_renders_upload_and_existing_books(
    client: TestClient, application: Application
) -> None:
    """Book list returns HTML with upload form and book row."""
    store_book(application, status=BookStatus.GLOSSARY_REVIEW)

    response = client.get("/books", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Pride and Prejudice" in response.text
    assert "Загрузить" in response.text


def test_books_screen_warns_about_sending_the_book_to_an_external_provider(
    client: TestClient,
) -> None:
    """Upload form warns that book text is sent to an external service (PRD § 4.1, § 21.2)."""
    response = client.get("/books", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "Текст книги целиком отправляется внешнему провайдеру LLM" in response.text


def test_book_detail_screen_renders_progress_and_failed_actions(
    client: TestClient, application: Application
) -> None:
    """Card displays progress, navigation, and book actions."""
    scenario = store_book(
        application,
        status=BookStatus.PROCESSING,
        treatments={0: (BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY)},
    )
    start_run(
        application,
        scenario,
        results=(translated_result(scenario.block_ids()[0]),),
    )

    response = client.get(f"/books/{scenario.book_id}", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "50%" in response.text
    assert "Глоссарий" in response.text
    assert "Результат" in response.text


def test_imported_book_screen_explains_missing_llm_configuration(
    client: TestClient, application: Application
) -> None:
    """After import without LLM, screen explicitly explains why analysis cannot proceed."""
    scenario = store_book(
        application,
        status=BookStatus.IMPORTED,
        analysed_chapters=(),
    )

    response = client.get(f"/books/{scenario.book_id}", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "Импорт завершён" in response.text
    assert "LLM не настроена" in response.text
    assert "Начать анализ" not in response.text


def test_start_analysis_form_redirects_back_to_the_book(
    configured_client: TestClient, configured_application: Application
) -> None:
    """HTML analysis command schedules task and redirects browser to book card."""
    scenario = store_book(
        configured_application,
        status=BookStatus.IMPORTED,
        analysed_chapters=(),
    )

    response = configured_client.post(
        f"/books/{scenario.book_id}/analyze",
        headers=HTML_HEADERS,
        follow_redirects=False,
    )

    with configured_application.unit_of_work.transaction() as uow:
        tasks = uow.tasks.list_for_book(scenario.book_id)
    assert response.status_code == 303
    assert response.headers["location"] == f"/books/{scenario.book_id}"
    assert len(tasks) == 1


def test_glossary_screen_renders_read_only_state_after_processing_started(
    client: TestClient, application: Application
) -> None:
    """After processing starts, HTML glossary displays read-only mode."""
    scenario = store_book(
        application,
        status=BookStatus.PROCESSING,
        glossary_candidates={0: (glossary_candidate(),)},
    )

    response = client.get(f"/books/{scenario.book_id}/glossary", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "Только чтение" in response.text
    assert "экране результата" in response.text
    assert "Принять" not in response.text


def test_glossary_screen_explains_analysis_read_only_state(
    client: TestClient, application: Application
) -> None:
    """During analysis, HTML glossary explains temporary read-only state."""
    scenario = store_book(
        application,
        status=BookStatus.ANALYZING,
        glossary_candidates={0: (glossary_candidate(),)},
    )

    response = client.get(f"/books/{scenario.book_id}/glossary", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "Анализ ещё идёт" in response.text
    assert "редактирование откроется после анализа" in response.text
    assert "Принять" not in response.text


@pytest.mark.parametrize(
    "status",
    [
        pytest.param(BookStatus.GLOSSARY_REVIEW, id="after-reset-to-review"),
        pytest.param(BookStatus.READY_TO_PROCESS, id="before-start"),
    ],
)
def test_glossary_screen_folds_decision_actions_of_decided_items(
    client: TestClient, application: Application, status: BookStatus
) -> None:
    """Decision on an item can be modified while glossary is editable (QA-07).

    Decision actions for a decided item are collapsed under "Change decision" to prevent
    screen clutter, while note editing remains accessible separately: character gender
    and other book-level notes are visible after name translation is accepted (PRD § 11, § 21.3).
    """
    candidate = glossary_candidate()
    scenario = store_book(
        application, status=status, glossary_candidates={0: (candidate,)}
    )
    application.approve_glossary(
        GlossaryDecisionCommand(
            book_id=scenario.book_id,
            source_text=candidate.source_text,
            concept_id=candidate.id,
            decision=GlossaryDecision.ACCEPT,
        )
    )

    response = client.get(f"/books/{scenario.book_id}/glossary", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "Требуют решения: 0" in response.text
    assert "Решение: принято." in response.text
    assert "Принять все требующие решения" not in response.text
    folded = response.text[response.text.index("<details"):response.text.index("</details>")]
    assert "<summary>Изменить решение</summary>" in folded
    for action in ("accept", "correct", "lock", "skip"):
        assert f'name="action" value="{action}"' in folded
    assert 'name="text"' in folded
    assert response.text.count('name="action"') == 4
    assert "Сохранить указание" in response.text


def test_glossary_screen_offers_to_change_an_optional_hint(
    client: TestClient, application: Application
) -> None:
    """An optional hint that does not require review can also be corrected (QA-07)."""
    candidate = glossary_candidate(
        source_text="entailed estate",
        suggested_translation="заповедное имение",
        concept_type=ConceptType.TERM,
    )
    scenario = store_book(application, glossary_candidates={0: (candidate,)})

    response = client.get(f"/books/{scenario.book_id}/glossary", headers=HTML_HEADERS)

    assert "Не требует решения." in response.text
    assert "<summary>Изменить решение</summary>" in response.text
    assert 'name="action" value="correct"' in response.text


def test_glossary_screen_names_return_to_the_model_variant_for_corrected_item(
    client: TestClient, application: Application
) -> None:
    """For a corrected item, "Accept" is labeled as returning to the model variant."""
    candidate = glossary_candidate()
    scenario = store_book(application, glossary_candidates={0: (candidate,)})
    application.approve_glossary(
        GlossaryDecisionCommand(
            book_id=scenario.book_id,
            source_text=candidate.source_text,
            concept_id=candidate.id,
            decision=GlossaryDecision.CORRECT,
            translation="господин Беннет",
        )
    )

    response = client.get(f"/books/{scenario.book_id}/glossary", headers=HTML_HEADERS)

    assert "Вернуть вариант модели: мистер Беннет" in response.text
    assert 'value="господин Беннет"' in response.text


def test_glossary_screen_offers_to_change_the_concept_type(
    client: TestClient, application: Application
) -> None:
    """Concept type is visible in Russian and editable via correction form (QA-11, T2)."""
    candidate = glossary_candidate()
    scenario = store_book(application, glossary_candidates={0: (candidate,)})

    response = client.get(f"/books/{scenario.book_id}/glossary", headers=HTML_HEADERS)

    assert "Тип: действующее лицо." in response.text
    assert '<select name="type"' in response.text
    assert '<option value="person" selected>действующее лицо</option>' in response.text
    assert '<option value="term">термин</option>' in response.text


def test_glossary_screen_shows_other_spellings_of_the_item(
    client: TestClient, application: Application
) -> None:
    """Merged spellings of the same name are visible in its item (QA-11)."""
    first = glossary_candidate(candidate_id="candidate-first", source_text="Mr. Bennet")
    second = glossary_candidate(
        candidate_id="candidate-second", source_text="MR BENNET", confidence=0.9
    )
    scenario = store_book(
        application, glossary_candidates={0: (first, second)},
        chapters=(("Mr. Bennet " * 5,),),
    )

    response = client.get(f"/books/{scenario.book_id}/glossary", headers=HTML_HEADERS)

    assert "<h2>Mr. Bennet</h2>" in response.text
    assert "Другие написания: MR BENNET." in response.text
    assert "Требуют решения: 1" in response.text


def test_glossary_page_marks_model_doubts(
    client: TestClient, application: Application
) -> None:
    candidate = glossary_candidate(
        concept_type=ConceptType.TERM,
        source_text="parlour trick",
        suggested_translation="салонный фокус",
        model_flagged_review=True,
    )
    scenario = store_book(
        application,
        chapters=(
            ("That parlour trick appeared once.",),
            ("Elizabeth walked through the garden.",),
            ("Jane read the letter quietly.",),
            ("The carriage arrived at dusk.",),
        ),
        glossary_candidates={0: (candidate,)},
    )

    response = client.get(f"/books/{scenario.book_id}/glossary", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "Модель сомневается." in response.text
    assert "Требуют решения: 0" in response.text


def test_book_detail_screen_starts_processing_after_glossary_is_complete(
    client: TestClient, application: Application
) -> None:
    """After closing glossary, book card offers initiating processing."""
    candidate = glossary_candidate()
    scenario = store_book(application, glossary_candidates={0: (candidate,)})
    application.approve_glossary(
        GlossaryDecisionCommand(
            book_id=scenario.book_id,
            source_text=candidate.source_text,
            concept_id=candidate.id,
            decision=GlossaryDecision.ACCEPT,
        )
    )

    response = client.get(f"/books/{scenario.book_id}", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "Глоссарий готов" in response.text
    assert "Начать обработку" in response.text
    assert "Открыть глоссарий" not in response.text


def test_plan_and_warnings_screens_render_book_diagnostics(
    client: TestClient, application: Application
) -> None:
    """HTML plan and warning screens use the same data as JSON API."""
    scenario = store_book(
        application,
        chapters=(("Первый абзац.", "Второй абзац."),),
        treatments={0: (BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY)},
    )

    plan = client.get(f"/books/{scenario.book_id}/plan", headers=HTML_HEADERS)
    warnings = client.get(f"/books/{scenario.book_id}/warnings", headers=HTML_HEADERS)

    assert plan.status_code == 200
    assert "План обработки" in plan.text
    assert "Chapter 1" in plan.text
    assert "Первый абзац." in plan.text
    assert "Словарные подсказки" in plan.text
    assert warnings.status_code == 200
    assert "Предупреждений нет" in warnings.text


def test_plan_screen_renders_empty_state_before_analysis(
    client: TestClient, application: Application
) -> None:
    """Prior to analysis, HTML plan tab explains why data is not yet available."""
    scenario = store_book(
        application,
        status=BookStatus.IMPORTED,
        analysed_chapters=(),
    )

    response = client.get(f"/books/{scenario.book_id}/plan", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "План появится после анализа книги" in response.text
    assert "Пока нет данных анализа" in response.text


def test_result_screen_renders_blocks_and_export_status(
    client: TestClient, application: Application
) -> None:
    """Result displays original, translation, hints, and EPUBCheck status."""
    scenario = store_book(
        application,
        status=BookStatus.COMPLETED,
        treatments={0: (BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY)},
    )
    block_ids = scenario.block_ids()
    start_run(
        application,
        scenario,
        results=(translated_result(block_ids[0]), hinted_result(block_ids[1])),
    )
    with application.unit_of_work.transaction() as uow:
        book = uow.books.get(scenario.book_id)
        assert book is not None
        uow.books.save(
            replace(book, export_validation_status=ExportValidationStatus.NOT_VALIDATED)
        )

    response = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "Общепризнанная истина" in response.text
    assert "truth" in response.text
    assert "EPUBCheck не выполнялся" in response.text
    assert "Скачать EPUB" in response.text
    assert f"/books/{scenario.book_id}/download" in response.text
    assert "/static/linguary.js" in response.text
    assert "data-regenerate-form" in response.text


def test_result_screen_hides_export_action_before_processing_finishes(
    client: TestClient, application: Application
) -> None:
    """Before processing completes, HTML result does not offer building EPUB."""
    scenario = store_book(
        application,
        status=BookStatus.READY_TO_PROCESS,
        treatments={0: (BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY)},
    )

    response = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "EPUB можно собрать после завершения обработки книги" in response.text
    assert "Собрать EPUB" not in response.text


def test_result_screen_explains_that_epub_is_stale_after_changes(
    client: TestClient, application: Application
) -> None:
    """Completed result without up-to-date EPUB explicitly prompts rebuilding the book."""
    scenario = store_book(
        application,
        status=BookStatus.READY_TO_EXPORT,
        treatments={0: (BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY)},
    )
    block_ids = scenario.block_ids()
    start_run(
        application,
        scenario,
        results=(translated_result(block_ids[0]), hinted_result(block_ids[1])),
    )

    response = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "EPUB нужно собрать после последних изменений" in response.text
    assert "Собрать EPUB" in response.text
    assert "Скачать EPUB" not in response.text


def test_result_screen_offers_return_to_glossary_review(
    client: TestClient, application: Application
) -> None:
    """Result screen provides confirmed return to glossary review (PRD § 21.5)."""
    scenario = store_book(
        application,
        status=BookStatus.PROCESSING,
        treatments={0: (BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY)},
    )
    start_run(
        application,
        scenario,
        results=(translated_result(scenario.block_ids()[0]),),
    )

    response = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert (
        "Возврат к проверке глоссария удалит текущие результаты обработки"
        in response.text
    )
    assert f'action="/books/{scenario.book_id}/reset"' in response.text
    assert 'name="confirmed"' in response.text


def test_result_screen_hides_return_to_glossary_before_processing_starts(
    client: TestClient, application: Application
) -> None:
    """Prior to processing start, there is nothing to reset, so action is hidden."""
    scenario = store_book(application, status=BookStatus.READY_TO_PROCESS)

    response = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "Вернуться к проверке глоссария" not in response.text


def test_reset_form_returns_the_browser_to_glossary_review(
    client: TestClient, application: Application
) -> None:
    """Confirmed return from browser cancels run and opens glossary."""
    scenario = store_book(application, status=BookStatus.PROCESSING)
    start_run(
        application,
        scenario,
        results=(translated_result(scenario.block_ids()[0]),),
    )

    response = client.post(
        f"/books/{scenario.book_id}/reset",
        data={"confirmed": "true"},
        headers=HTML_HEADERS,
        follow_redirects=False,
    )

    with application.unit_of_work.transaction() as uow:
        assert uow.runs.active_for_book(scenario.book_id) is None
        assert uow.books.get(scenario.book_id).status is BookStatus.GLOSSARY_REVIEW
    assert response.status_code == 303
    assert response.headers["location"] == f"/books/{scenario.book_id}/glossary"


def test_system_config_screen_renders_first_run_state(client: TestClient) -> None:
    """Configuration screen displays unconfigured LLM and does not expose key."""
    response = client.get("/system/config", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "LLM не настроена" in response.text
    assert "test-key" not in response.text


def test_system_config_screen_exposes_editable_llm_settings(
    client: TestClient,
) -> None:
    """The configuration screen provides editable connection and model fields."""
    response = client.get("/system/config", headers=HTML_HEADERS)
    tree = html.fromstring(response.text)

    assert response.status_code == 200
    assert tree.xpath('//input[@name="base_url"]')
    assert tree.xpath('//input[@name="api_key" and @type="password"]')
    assert tree.xpath('//input[@name="model"]')


def test_system_config_screen_warns_about_the_external_provider(
    client: TestClient,
) -> None:
    """Configuration screen warns about sending book text to external party (PRD § 21.6)."""
    response = client.get("/system/config", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "Текст книги целиком отправляется внешнему провайдеру LLM" in response.text


def test_result_screen_explains_unavailable_epubcheck(
    client: TestClient, application: Application,
) -> None:
    """The result page explains how to enable an unavailable EPUB check."""
    scenario = store_book(application, status=BookStatus.COMPLETED)
    start_run(application, scenario)
    with application.unit_of_work.transaction() as uow:
        book = uow.books.get(scenario.book_id)
        assert book is not None
        uow.books.save(
            replace(book, export_validation_status=ExportValidationStatus.NOT_VALIDATED)
        )
    response = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)

    assert response.status_code == 200
    assert "Внешняя проверка EPUBCheck необязательна" in response.text
    assert "~/.linguary/epubcheck" in response.text


def test_system_config_screen_renders_reading_level_control(client: TestClient) -> None:
    """Configuration screen exposes the supported reader levels as a form control."""
    response = client.get("/system/config", headers=HTML_HEADERS)
    tree = html.fromstring(response.text)

    assert response.status_code == 200
    select, = tree.xpath('//select[@name="reader_level"]')
    assert select.get("id") == "settings-reader_level"
    assert [option.get("value") for option in select.xpath("./option")] == [
        "a2", "b1", "b2", "c1"
    ]
    assert select.xpath('./option[@value="b2"][@selected]')



@pytest.mark.parametrize(
    ("decision", "translation", "label"),
    [
        pytest.param(GlossaryDecision.ACCEPT, None, "принято", id="accept"),
        pytest.param(
            GlossaryDecision.CORRECT, "господин Беннет", "исправлено", id="correct"
        ),
        pytest.param(GlossaryDecision.LOCK, None, "зафиксировано", id="lock"),
        pytest.param(GlossaryDecision.SKIP, None, "пропущено", id="skip"),
    ],
)
def test_glossary_screen_names_the_decision_in_russian(
    client: TestClient,
    application: Application,
    decision: GlossaryDecision,
    translation: str | None,
    label: str,
) -> None:
    """Item decision is labeled in Russian rather than `approved` status (QA-06)."""
    candidate = glossary_candidate()
    scenario = store_book(application, glossary_candidates={0: (candidate,)})
    application.approve_glossary(
        GlossaryDecisionCommand(
            book_id=scenario.book_id,
            source_text=candidate.source_text,
            concept_id=candidate.id,
            decision=decision,
            translation=translation,
        )
    )

    response = client.get(f"/books/{scenario.book_id}/glossary", headers=HTML_HEADERS)

    assert f"Решение: {label}." in response.text
    for status in ("approved", "locked", "suggested"):
        assert status not in response.text


def test_glossary_screen_shows_model_confidence(
    client: TestClient, application: Application
) -> None:
    """Model confidence is displayed for each glossary item (QA-14)."""
    candidate = glossary_candidate(confidence=0.62, model_flagged_review=True)
    scenario = store_book(application, glossary_candidates={0: (candidate,)})

    response = client.get(f"/books/{scenario.book_id}/glossary", headers=HTML_HEADERS)

    assert "Уверенность модели: 62%" in response.text
    assert "модель просит проверить вариант" in response.text


def test_plan_screen_explains_what_a_complete_plan_means(
    client: TestClient, application: Application
) -> None:
    """Plan completeness is labeled clearly with explanation rather than a single word (QA-14)."""
    scenario = store_book(application)

    response = client.get(f"/books/{scenario.book_id}/plan", headers=HTML_HEADERS)

    assert "План полный" in response.text
    assert "Все главы проанализированы" in response.text
    assert ">Полный<" not in response.text


def test_plan_screen_explains_what_an_incomplete_plan_means(
    client: TestClient, application: Application
) -> None:
    """Incomplete plan explains what is still missing (QA-14)."""
    scenario = store_book(
        application, chapters=(("First.",), ("Second.",)), analysed_chapters=(0,)
    )

    response = client.get(f"/books/{scenario.book_id}/plan", headers=HTML_HEADERS)

    assert "План неполный" in response.text
    assert "ещё не проанализирована" in response.text


def test_notes_page_is_not_shown_as_an_ordinary_chapter(
    client: TestClient, application: Application
) -> None:
    """A notes-only page is not labeled as a regular chapter on plan and result screens (QA-04)."""
    scenario = store_book(
        application,
        status=BookStatus.COMPLETED,
        chapters=(("Первый абзац.",), ("Текст сноски.",)),
        notes_chapters=(1,),
    )
    start_run(application, scenario)

    plan = client.get(f"/books/{scenario.book_id}/plan", headers=HTML_HEADERS)
    result = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)

    for page in (plan, result):
        assert page.status_code == 200
        assert "Глава 1 - Chapter 1" in page.text
        assert "Сноски - Chapter 2" in page.text
        assert "Глава 2" not in page.text


def test_result_groups_wrapper_and_refresh_url(client, application):
    scenario = _pronunciation_book(application)
    endpoint = f'/books/{scenario.book_id}/result'
    for headers in (HTML_HEADERS, {**HTML_HEADERS, 'x-linguary-fragment': 'result-groups'}):
        tree = html.fromstring(client.get(endpoint, headers=headers).text)
        root, = tree.xpath('//*[@data-result-page]')
        assert root.get('data-result-url') == endpoint
        assert len(root.xpath('.//*[@data-result-block]')) == 2
        assert not root.xpath('.//*[@data-result-header] | .//form[contains(@action, "/reset")]')


def test_result_groups_template_keeps_original_and_one_ipa_key(client, application):
    original = '  A zorph.\n'
    scenario = _pronunciation_book(application, texts=(original, 'zorph'))
    tree = html.fromstring(client.get(f'/books/{scenario.book_id}/result', headers={
        **HTML_HEADERS, 'x-linguary-fragment': 'result-groups'}).text)
    root, = tree.xpath('//*[@data-result-page]')
    assert [_plain_source(source) for source in root.xpath('.//p[@class="lg-src"]')] == [original.rstrip(" \t\r\n"), 'zorph']
    assert len(root.xpath('.//table[@class="lg-key"]')) == 1
    assert not root.xpath('.//details[@class="ipa-guide"] | .//a[@class="pronunciation-repeat"]')
    assert len(root.xpath('.//span[@class="lg-ipa"]')) == 1


def test_result_block_renders_ipa_form_standalone_class_and_adjacent_separator(
    client: TestClient, application: Application
) -> None:
    """WP1: Web UI renders `ipa_form`, grouped `Произношение:` without inline IPA markers, and `<sup class="lg-ref-sep">,</sup>`."""
    text = "He yawned beside the colonel."
    scenario = store_book(
        application,
        status=BookStatus.COMPLETED,
        chapters=((text,),),
        treatments={0: (BlockTreatment.GLOSSARY_ONLY,)},
    )
    block, = scenario.document.ordered_sections[0].ordered_blocks
    yawn_start = text.index("yawned")
    colonel_start = text.index("colonel")
    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                block_id=block.id,
                treatment=BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(GlossaryHint("to yawn", "зевать"),),
                language_notes=(LanguageNote("ln-1", block.id, "yawned", "прошедшее время"),),
                pronunciation_assistances=(
                    PronunciationAssistance(
                        SourceAnchor(block.id, yawn_start, yawn_start + len("yawned"), "yawned"),
                        "yawned",
                        "jˈɔːnd",
                        "uk",
                        "ph-yawned",
                        PronunciationEvidence(
                            "synthetic", "v1", "e-yawned", "s-1", "verb", "yawned", "jˈɔːnd", "Synthetic"
                        ),
                    ),
                    PronunciationAssistance(
                        SourceAnchor(block.id, colonel_start, colonel_start + len("colonel"), "colonel"),
                        "colonel",
                        "kˈɜːnəl",
                        "uk",
                        "ph-colonel",
                        PronunciationEvidence(
                            "synthetic", "v1", "e-colonel", "s-1", "noun", "colonel", "kˈɜːnəl", "Synthetic"
                        ),
                    ),
                ),
            ),
        ),
    )
    response = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)
    tree = html.fromstring(response.text)
    source, = tree.xpath('//p[@class="lg-src"]')
    assert _plain_source(source) == text
    seps = source.xpath('.//sup[@class="lg-ref-sep"]')
    assert len(seps) == 1 and seps[0].text == ","
    ipa_refs = source.xpath('.//a[contains(@class, "lg-ref-ipa")]')
    assert ipa_refs == []

    notes_text = ["".join(li.itertext()) for li in tree.xpath('//ol[@class="lg-notes"]/li')]
    assert any("to yawn (yawned /jɔːnd/) — зевать" in item for item in notes_text)
    assert any(item == "colonel /ˈkɜːnəl/" for item in notes_text)
    assert all("(UK)" not in item for item in notes_text)
    ipa_group = tree.xpath('//ol[@class="lg-notes"]/li[contains(@class, "lg-ipa-group")]')
    assert len(ipa_group) == 1
    assert len(ipa_group[0].xpath('./span[@class="lg-ipa-item"]')) == 1


def test_result_page_versions_updated_script(client, application):
    scenario = _pronunciation_book(application)
    tree = html.fromstring(client.get(f'/books/{scenario.book_id}/result', headers=HTML_HEADERS).text)
    assert tree.xpath('//script/@src')[0].endswith('/static/linguary.js?v=5')
    assert tree.xpath('//link[@rel="stylesheet"]/@href')[0].endswith('/static/linguary.css?v=6')


def _units_book(application: Application) -> WebScenario:
    """Two-part paragraph with a marked note and a speaker, plus a poem note without a marker."""
    paragraph = "Alice heard a tale. “Then,” she left."
    poem = "How doth\nImprove,\n\nAnd pour"
    scenario = store_book(
        application,
        book_id="book-layout-units",
        status=BookStatus.COMPLETED,
        chapters=((paragraph, poem),),
    )
    paragraph_id, poem_id = scenario.block_ids()
    cut = paragraph.index(" “")
    tale_end = paragraph.index("tale") + len("tale")
    then_at = paragraph.index("Then")
    tale = LanguageNote("note-tale", paragraph_id, "tale", "Сказка здесь — история.")
    tale_key = artifact_key(
        "language_note.note",
        paragraph_id,
        {
            "original_excerpt": tale.original_excerpt,
            "note": tale.note,
            "translated_excerpt": tale.translated_excerpt,
        },
    )
    tale_anchor = SourceAnchor(paragraph_id, tale_end - len("tale"), tale_end, "tale")
    point = RequiredPoint("form", "Explain the form")
    difficulties = (
        Difficulty("grammar", (tale_anchor,), paragraph_id, "grammar", "useful", "explanation", (point,)),
        Difficulty(
            "idiom",
            (tale_anchor,),
            paragraph_id,
            "idiom",
            "useful",
            "explanation",
            (RequiredPoint("sense", "Explain the sense"),),
        ),
    )
    evidence = (
        HelpEvidence("grammar", "form", "language_note.note", paragraph_id, tale_key, tale.note),
        HelpEvidence("idiom", "sense", "language_note.note", paragraph_id, tale_key, tale.note),
    )
    speaker = SourceAnchor(paragraph_id, then_at, then_at + len("Then"), "Then")
    plan = ContentPlan(
        3,
        "content-plan-v3",
        difficulties,
        evidence,
        context_facts=(
            ContextFact("speaker-alice", "speaker", (speaker,), speaker, "Alice", "inferred"),
        ),
    )
    with application.unit_of_work.transaction() as tx:
        document = tx.documents.get(scenario.book_id)
        analysis = tx.analyses.get_for_section(scenario.book_id, scenario.section().id)
        section = document.ordered_sections[0]
        first, second = section.ordered_blocks
        blocks = (
            replace(
                first,
                segments=(BlockSegment(0, cut, 0), BlockSegment(cut, len(paragraph), 1)),
            ),
            replace(second, type=BlockType.POEM),
        )
        tx.documents.save(replace(document, sections=(replace(section, blocks=blocks),)))
        tx.analyses.save(
            scenario.book_id,
            replace(
                analysis,
                content_plan=plan,
                glossary_candidates=(
                    glossary_candidate(
                        book_id=scenario.book_id,
                        candidate_id="candidate-alice",
                        source_text="Alice",
                        suggested_translation="Алиса",
                    ),
                ),
            ),
        )
    poem_note = LanguageNote("note-poem", poem_id, "absent-excerpt", "Без маркера.")
    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                paragraph_id,
                BlockTreatment.TRANSLATE,
                "Потом она ушла.",
                language_notes=(tale,),
                content_evidence=ContentEvidence(plan.sha256, evidence, version=3),
                segment_treatments=(BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE),
                segment_translations=(None, "Потом она ушла."),
            ),
            BlockProcessingResult(
                poem_id,
                BlockTreatment.TRANSLATE,
                "Как крокодил\nСвой хвост,\n\nИ льёт",
                language_notes=(poem_note,),
            ),
        ),
    )
    return scenario


def _two_part_page(application: Application, book_id: str) -> WebScenario:
    """One paragraph split into a source part and a translated part."""
    text = "Plain words. Clear words."
    cut = text.index(" Clear")
    scenario = store_book(
        application,
        book_id=book_id,
        status=BookStatus.COMPLETED,
        chapters=((text,),),
    )
    block_id = scenario.block_ids()[0]
    with application.unit_of_work.transaction() as tx:
        document = tx.documents.get(scenario.book_id)
        analysis = tx.analyses.get_for_section(scenario.book_id, scenario.section().id)
        section = document.ordered_sections[0]
        block = section.ordered_blocks[0]
        saved = replace(
            block,
            segments=(BlockSegment(0, cut, 0), BlockSegment(cut, len(text), 1)),
        )
        tx.documents.save(replace(document, sections=(replace(section, blocks=(saved,)),)))
        tx.analyses.save(scenario.book_id, analysis)
    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                block_id,
                BlockTreatment.TRANSLATE,
                "Ясные слова.",
                segment_treatments=(BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE),
                segment_translations=(None, "Ясные слова."),
            ),
        ),
    )
    return scenario


def test_result_page_renders_units_like_book(client: TestClient, application: Application) -> None:
    """Reading units use the book classes, markers, and one legend."""
    scenario = _units_book(application)
    endpoint = f"/books/{scenario.book_id}/result"
    response = client.get(endpoint, headers=HTML_HEADERS)
    tree = html.fromstring(response.text)
    paragraph, poem = tree.xpath("//article")
    units = paragraph.xpath('./div[contains(concat(" ", @class, " "), " lg-unit ")]')
    assert [unit.get("class") for unit in units] == ["lg-unit", "lg-unit lg-cont lg-end"]
    original, translated = units
    assert not original.xpath('./p[@class="lg-tr"]')
    source = original.xpath('./p[@class="lg-src"]')[0]
    link = source.xpath('./a[@class="lg-ref"]')[0]
    assert source.text == "Alice heard a tale"
    assert link.tail == "."
    assert link.get("href") == f'#{original.xpath("./ol[@class=\'lg-notes\']/li")[0].get("id")}'
    assert link.xpath("./sup")[0].text == "1"
    assert original.xpath('.//span[@class="lg-kind"]') == []
    translated_row = translated.xpath('./p[@class="lg-tr"]')[0]
    assert translated_row.xpath('./span[@class="lg-speaker"]') == []
    assert translated_row.text_content().strip() == "Потом она ушла."
    poem_source = poem.xpath('.//p[@class="lg-src"]')[0]
    poem_unit_div = poem.xpath('./div[contains(concat(" ", @class, " "), " lg-unit ")]')[0]
    assert "lg-poem" in (poem_unit_div.get("class") or "").split()
    assert all("lg-poem" not in (u.get("class") or "").split() for u in units)
    poem_text = "How doth\nImprove,\n\nAnd pour"
    assert len(poem_source.xpath("./br")) == poem_text.count("\n")
    assert b"<br" in html.tostring(poem_source).split(b"Improve,")[1].split(b"And pour")[0]
    assert poem_source.xpath("./br")[1].tail is None or poem_source.xpath("./br")[1].getnext().tag == "br"
    bare = poem.xpath('.//ol[@class="lg-notes"]/li')
    assert len(bare) == 1 and "Без маркера." in bare[0].text_content()
    assert not bare[0].xpath('.//span[@class="lg-num"]')
    assert not poem.xpath('.//a[@class="lg-ref"]')
    legend = client.get(endpoint).json()["legend"]
    shown = tree.xpath('//section[@class="lg-sec"]')
    assert len(shown) == 1
    assert [item.text_content() for item in shown[0].xpath("./p")] == list(legend)
    assert response.text.count("Как устроена эта книга") == 1
    assert not tree.xpath('//table[@class="lg-key"]')
    assert "Абзац оригинала всегда идёт первым." in legend


def test_no_part_labels_in_web(client: TestClient, application: Application) -> None:
    """The page has continuing units and no part captions, frames, or group root."""
    scenario = _two_part_page(application, "book-no-parts")
    page = client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS)
    tree = html.fromstring(page.text)

    assert "Часть " not in page.text
    assert "Part " not in page.text
    assert "result-fragment" not in page.text
    assert "linguary-paragraph-fragment" not in page.text
    assert tree.xpath('//*[contains(concat(" ", @class, " "), " lg-cont ")]')
    stylesheet = client.get("/static/linguary.css").text
    script = client.get("/static/linguary.js").text
    assert ".result-fragment" not in stylesheet
    assert ".lg-unit" in stylesheet
    assert "data-result-groups" not in script
    assert "data-result-page" in script


def test_block_actions_kept(
    configured_client: TestClient, configured_application: Application
) -> None:
    """Refresh, the task line, and a correction stay inside the unit article."""
    from test_correction_candidates_ui import _seed_book_with_awaiting_human_candidate

    book_id, block_id, _candidate = _seed_book_with_awaiting_human_candidate(
        configured_application, book_id="book-actions-kept"
    )
    store_task(
        configured_application,
        task=ProcessingTask(
            id="regen-kept",
            book_id=book_id,
            task_type=TaskType.REGENERATE_BLOCK,
            scope_id=block_id,
            status=TaskStatus.FAILED,
            last_error=TaskError(type=ErrorType.TRANSIENT, message="сбой", detail="x"),
        ),
    )
    tree = html.fromstring(
        configured_client.get(f"/books/{book_id}/result", headers=HTML_HEADERS).text
    )
    form = tree.xpath(f'//form[@data-regenerate-form][@data-block-id="{block_id}"]')[0]
    article = form.xpath("ancestor::article[1]")[0]
    button = form.xpath("./button")[0]

    assert button.text == "Обновить"
    assert button.get("disabled") is None
    assert "Задача: Повторная генерация блока /" in article.text_content()
    assert article.xpath('.//details[@class="correction-candidate"]')
    assert article.xpath('./div[contains(concat(" ", @class, " "), " lg-unit ")]')


def test_ipa_table_rendered_in_web(client: TestClient, application: Application) -> None:
    """The IPA key is one table for the book. An empty key renders no block."""
    scenario = _pronunciation_book(application)
    endpoint = f"/books/{scenario.book_id}/result"
    tree = html.fromstring(client.get(endpoint, headers=HTML_HEADERS).text)
    payload = client.get(endpoint).json()
    rows = payload.get("ipa_key")
    assert rows, sorted(payload)
    table, = tree.xpath('//table[@class="lg-key"]')

    assert len(tree.xpath('//section[contains(concat(" ", @class, " "), " chapter ")]')) == 2
    assert not table.xpath('ancestor::section[contains(concat(" ", @class, " "), " chapter ")]')
    assert [cell.text_content() for cell in table.xpath("./thead//th")] == ["Знак", "Пример", "Как звучит"]
    body = table.xpath('./tbody/tr[not(contains(concat(" ", @class, " "), " lg-key-group "))]')
    assert len(body) == len(rows) > 0
    assert table.xpath('./tbody/tr[contains(concat(" ", @class, " "), " lg-key-group ")]')
    for row, item in zip(body, rows, strict=True):
        cells = [cell.text_content() for cell in row.xpath("./td")]
        assert cells == [item["symbol"], item["example"], item["description"]]

    quiet = store_book(
        application,
        book_id="book-no-ipa",
        status=BookStatus.COMPLETED,
        chapters=(("Plain sentence.",),),
    )
    start_run(
        application,
        quiet,
        results=(BlockProcessingResult(quiet.block_ids()[0], BlockTreatment.READ_AS_IS),),
    )
    quiet_endpoint = f"/books/{quiet.book_id}/result"
    page = client.get(quiet_endpoint, headers=HTML_HEADERS)
    payload = client.get(quiet_endpoint).json()
    assert payload["legend"] == []
    assert payload["ipa_key"] == []
    assert "Как устроена эта книга" not in page.text
    assert "Ключ к транскрипции" not in page.text
    assert 'class="lg-key"' not in page.text


def test_result_block_groups_multiple_standalone_ipa_and_orders_mixed_unit_with_speaker(
    client: TestClient, application: Application
) -> None:
    """Multiple standalone IPA collapse into one `lg-ipa-group`; mixed `1, 2, 3` keeps speaker last."""
    from linguary.web.views import templates

    text = "“Fancy seeing colonel beside whistle,” she whispered."
    fancy_end = text.index("Fancy") + len("Fancy")
    colonel_end = text.index("colonel") + len("colonel")
    whistle_end = text.index("whistle") + len("whistle")
    block = {
        "block_id": "sec-1:b1",
        "block_type": "paragraph",
        "treatment_label": "С подсказками",
        "regeneration_task": None,
        "correction_candidates": (),
        "show_ipa_variant": False,
        "units": (
            {
                "start": 0,
                "end": len(text),
                "original": text,
                "translation": None,
                "speaker": "Алиса",
                "continues": False,
                "ends_paragraph": True,
                "lines": False,
                "notes": (
                    {
                        "number": 1,
                        "labels": (),
                        "term": "fancy",
                        "ipa": None,
                        "ipa_form": None,
                        "variant": None,
                        "body": ("надо же",),
                        "marker_end": fancy_end,
                        "is_standalone_ipa": False,
                        "origin": "glossary_hint",
                    },
                    {
                        "number": 2,
                        "labels": ("Произношение.",),
                        "term": "colonel",
                        "ipa": "/ˈkɜːnəl/",
                        "ipa_form": None,
                        "variant": "uk",
                        "body": (),
                        "marker_end": colonel_end,
                        "is_standalone_ipa": True,
                        "origin": "pronunciation",
                    },
                    {
                        "number": 3,
                        "labels": (),
                        "term": "whistle",
                        "ipa": "/ˈwɪsəl/",
                        "ipa_form": None,
                        "variant": "uk",
                        "body": ("свисток",),
                        "marker_end": whistle_end,
                        "is_standalone_ipa": False,
                        "origin": "glossary_hint",
                    },
                    {
                        "number": None,
                        "labels": (),
                        "term": None,
                        "ipa": None,
                        "ipa_form": None,
                        "variant": None,
                        "body": ("Говорит Алиса",),
                        "marker_end": None,
                        "is_standalone_ipa": False,
                        "origin": "speaker",
                    },
                ),
            },
        ),
    }
    rendered = templates.env.get_template("partials/result_block.html").render(
        block=block, book_id="book-mixed"
    )
    tree = html.fromstring(rendered)
    refs = tree.xpath('//p[@class="lg-src"]//a[contains(@class, "lg-ref")]')
    assert [ref.xpath("./sup")[0].text for ref in refs] == ["1", "3"]
    assert all("lg-ref-ipa" not in (ref.get("class") or "").split() for ref in refs)

    items = tree.xpath('//ol[@class="lg-notes"]/li')
    assert len(items) == 4
    assert items[0].xpath('./span[@class="lg-num"]')[0].text == "1"
    assert items[1].xpath('./span[@class="lg-num"]')[0].text == "3"
    assert {"lg-note-plain", "lg-ipa-group"} <= set((items[2].get("class") or "").split())
    assert items[2].xpath('./span[@class="lg-kind"]') == []
    ipa_item, = items[2].xpath('./span[@class="lg-ipa-item"]')
    assert ipa_item.xpath('./span[@class="lg-num"]') == []
    assert items[2].text_content().strip() == "colonel /ˈkɜːnəl/"
    assert "(UK)" not in items[2].text_content()
    assert "(UK)" not in items[1].text_content()
    assert "lg-note-plain" in (items[3].get("class") or "").split()
    assert items[3].text_content().strip() == "Говорит Алиса"

    # Multiple standalone IPA in one block collapse into one `lg-ipa-group` with `; ` separator.
    multi_text = "The colonel met a queue."
    scenario = store_book(
        application,
        book_id="book-multi-ipa",
        status=BookStatus.COMPLETED,
        chapters=((multi_text,),),
        treatments={0: (BlockTreatment.READ_AS_IS,)},
    )
    b, = scenario.document.ordered_sections[0].ordered_blocks
    c_at = multi_text.index("colonel")
    q_at = multi_text.index("queue")
    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                block_id=b.id,
                treatment=BlockTreatment.READ_AS_IS,
                pronunciation_assistances=(
                    PronunciationAssistance(
                        SourceAnchor(b.id, c_at, c_at + len("colonel"), "colonel"),
                        "colonel", "kˈɜːnəl", "uk", "ph-colonel",
                        PronunciationEvidence("s", "v1", "e1", "s1", "noun", "colonel", "kˈɜːnəl", "S"),
                    ),
                    PronunciationAssistance(
                        SourceAnchor(b.id, q_at, q_at + len("queue"), "queue"),
                        "queue", "kjˈuː", "uk", "ph-queue",
                        PronunciationEvidence("s", "v1", "e2", "s1", "noun", "queue", "kjˈuː", "S"),
                    ),
                ),
            ),
        ),
    )
    page_tree = html.fromstring(
        client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS).text
    )
    lis = page_tree.xpath('//ol[@class="lg-notes"]/li')
    assert len(lis) == 1
    assert {"lg-note-plain", "lg-ipa-group"} <= set((lis[0].get("class") or "").split())
    assert lis[0].xpath('./span[@class="lg-kind"]') == []
    ipa_items = lis[0].xpath('./span[@class="lg-ipa-item"]')
    assert len(ipa_items) == 2
    assert ipa_items[0].get("id") != ipa_items[1].get("id")
    assert ipa_items[0].tail == "; "
    assert "(UK)" not in lis[0].text_content()
    assert page_tree.xpath('//a[contains(@class, "lg-ref")]') == []
    assert lis[0].text_content().strip() == "colonel /ˈkɜːnəl/; queue /kjuː/"


def test_result_block_shows_variant_on_mixed_book_and_hides_on_single_variant_fragments(
    client: TestClient, application: Application
) -> None:
    """Mixed UK+US book shows `(UK)`/`(US)` on full page and fragment; single-variant hides it."""
    t1 = "A colonel."
    t2 = "A queue."
    scenario = store_book(
        application,
        book_id="book-mixed-variants",
        status=BookStatus.COMPLETED,
        chapters=((t1, t2),),
        treatments={0: (BlockTreatment.READ_AS_IS, BlockTreatment.READ_AS_IS)},
    )
    b1, b2 = scenario.document.ordered_sections[0].ordered_blocks
    c_at = t1.index("colonel")
    q_at = t2.index("queue")
    start_run(
        application,
        scenario,
        results=(
            BlockProcessingResult(
                block_id=b1.id,
                treatment=BlockTreatment.READ_AS_IS,
                pronunciation_assistances=(
                    PronunciationAssistance(
                        SourceAnchor(b1.id, c_at, c_at + len("colonel"), "colonel"),
                        "colonel", "kˈɜːnəl", "uk", "ph-c",
                        PronunciationEvidence("s", "v1", "e1", "s1", "noun", "colonel", "kˈɜːnəl", "S"),
                    ),
                ),
            ),
            BlockProcessingResult(
                block_id=b2.id,
                treatment=BlockTreatment.READ_AS_IS,
                pronunciation_assistances=(
                    PronunciationAssistance(
                        SourceAnchor(b2.id, q_at, q_at + len("queue"), "queue"),
                        "queue", "kjˈu", "us", "ph-q",
                        PronunciationEvidence("s", "v1", "e2", "s1", "noun", "queue", "kjˈu", "S"),
                    ),
                ),
            ),
        ),
    )
    full = html.fromstring(
        client.get(f"/books/{scenario.book_id}/result", headers=HTML_HEADERS).text
    )
    assert "(UK)" in full.text_content()
    assert "(US)" in full.text_content()
    frag_uk = html.fromstring(
        client.get(f"/books/{scenario.book_id}/blocks/{b1.id}", headers=RESULT_FRAGMENT_HEADERS).text
    )
    frag_us = html.fromstring(
        client.get(f"/books/{scenario.book_id}/blocks/{b2.id}", headers=RESULT_FRAGMENT_HEADERS).text
    )
    assert "(UK)" in frag_uk.text_content()
    assert "(US)" in frag_us.text_content()

    # Batch fragment `/books/{id}/blocks` on single-variant book also hides `(UK)`.
    single = _pronunciation_book(application, texts=("zorph",), variant="uk")
    single_bid = single.block_ids()[0]
    batch = html.fromstring(
        client.get(
            f"/books/{single.book_id}/blocks",
            params={"block_id": single_bid},
            headers={**HTML_HEADERS, "x-linguary-fragment": "result-blocks"},
        ).text
    )
    assert batch.xpath('//span[@class="lg-ipa"]')[0].text == "/zɔːp/"
    assert "Произношение:" not in batch.text_content()
    assert "(UK)" not in batch.text_content()


def test_result_block_renders_language_note_ipa_heading_tr_and_clamped_start_marker() -> None:
    """`result_block.html` renders `LanguageNote` IPA, `lg-heading-tr`, and marker at `unit.start`."""
    from linguary.application.layout.notes import LayoutNote
    from linguary.application.layout.units import LayoutUnit, NumberedNote
    from linguary.web.schemas import ResultUnitResponse
    from linguary.web.views import templates

    # 1) LanguageNote with merged IPA (`term=None, ipa_form=..., ipa=...`) and heading `lg-heading-tr`.
    heading_block = {
        "block_id": "sec-1:h1",
        "block_type": "heading",
        "treatment_label": "Перевод",
        "regeneration_task": None,
        "correction_candidates": (),
        "show_ipa_variant": False,
        "units": (
            {
                "start": 0,
                "end": 18,
                "original": "A comprehensive.",
                "translation": "Общеобразовательная.",
                "speaker": None,
                "continues": False,
                "ends_paragraph": True,
                "lines": False,
                "notes": (
                    {
                        "number": 1,
                        "labels": (),
                        "term": None,
                        "ipa": "/ˌkɒmprɪˈhɛnsɪv/",
                        "ipa_form": "comprehensive",
                        "variant": "uk",
                        "body": ("общеобразовательная школа",),
                        "marker_end": 15,
                        "is_standalone_ipa": False,
                        "origin": "language_note",
                    },
                    {
                        "number": 2,
                        "labels": (),
                        "term": None,
                        "ipa": "/skuːl/",
                        "ipa_form": None,
                        "variant": "uk",
                        "body": ("школа",),
                        "marker_end": 16,
                        "is_standalone_ipa": False,
                        "origin": "language_note",
                    },
                ),
            },
        ),
    }
    heading_tree = html.fromstring(
        templates.env.get_template("partials/result_block.html").render(
            block=heading_block, book_id="book-heading"
        )
    )
    tr, = heading_tree.xpath('//p[contains(@class, "lg-tr")]')
    assert {"lg-tr", "lg-heading-tr"} <= set((tr.get("class") or "").split())
    li_with_form, li_without_form = heading_tree.xpath('//ol[@class="lg-notes"]/li')
    assert li_with_form.xpath('./span[@class="lg-ipa-form"]')[0].text == "comprehensive"
    assert li_with_form.xpath('./span[@class="lg-ipa"]')[0].text == "/ˌkɒmprɪˈhɛnsɪv/"
    assert "comprehensive /ˌkɒmprɪˈhɛnsɪv/ — общеобразовательная школа" in li_with_form.text_content()
    assert "(UK)" not in li_with_form.text_content()
    assert li_without_form.xpath('./span[@class="lg-ipa-form"]') == []
    assert "/skuːl/ — школа" in li_without_form.text_content()

    # 2) Trimmed `continues=True` unit with marker clamped to `render_start == unit.start`.
    full_text = "First.   Second. "
    raw_unit = LayoutUnit(
        block_id="sec-1:b2",
        start=6,
        end=len(full_text),
        translation=None,
        speaker=None,
        notes=(
            NumberedNote(
                1,
                LayoutNote(
                    labels=(),
                    term="first",
                    ipa=None,
                    variant=None,
                    body=("первый",),
                    marker_end=7,
                    origin="glossary_hint",
                    difficulty_kinds=(),
                ),
            ),
        ),
        continues=True,
        ends_paragraph=True,
        lines=False,
    )
    unit_dto = ResultUnitResponse.of_unit(raw_unit, full_text)
    assert unit_dto.original == "Second."
    assert unit_dto.start == 9
    assert unit_dto.end == 16
    assert unit_dto.notes[0].marker_end == 9

    cont_tree = html.fromstring(
        templates.env.get_template("partials/result_block.html").render(
            block={
                "block_id": "sec-1:b2",
                "block_type": "paragraph",
                "treatment_label": "С подсказками",
                "regeneration_task": None,
                "correction_candidates": (),
                "show_ipa_variant": False,
                "units": (unit_dto,),
            },
            book_id="book-trim",
        )
    )
    refs = cont_tree.xpath('//p[@class="lg-src"]//a[contains(@class, "lg-ref")]')
    assert len(refs) == 1
    assert refs[0].xpath("./sup")[0].text == "1"
    assert _plain_source(cont_tree.xpath('//p[@class="lg-src"]')[0]) == "Second."


def test_web_stylesheet_eink_and_epub_parity(client: TestClient) -> None:
    """`web/static/linguary.css` mirrors `_STYLESHEET` e-ink rules and `.lg-tr` ordering."""
    import re

    sheet = client.get("/static/linguary.css").text
    lg_tr_match = re.search(r"(?:^|\n)\.lg-tr\s*\{([^}]+)\}", sheet)
    assert lg_tr_match is not None
    lg_tr_body = lg_tr_match.group(1)
    assert "-webkit-hyphens: auto;" in lg_tr_body
    assert "-epub-hyphens: auto;" in lg_tr_body
    assert "hyphens: auto;" in lg_tr_body

    heading_tr_match = re.search(r"\.lg-tr\.lg-heading-tr\s*\{([^}]+)\}", sheet)
    center_tr_match = re.search(r"\.center\s+\.lg-tr,\s*\.center\s+\.lg-notes\s*\{([^}]+)\}", sheet)
    assert heading_tr_match is not None
    assert center_tr_match is not None
    assert heading_tr_match.start() > lg_tr_match.end()
    assert center_tr_match.start() > lg_tr_match.end()
    assert "text-align: left;" in center_tr_match.group(1)

    ipa_match = re.search(r"(?:^|\n)\.lg-ipa\s*\{([^}]+)\}", sheet)
    assert ipa_match is not None
    assert "Charis SIL" in ipa_match.group(1)
    assert "DejaVu Sans" in ipa_match.group(1)
    assert "hyphens: none;" in ipa_match.group(1)

    ipa_group_match = re.search(r"\.lg-notes\s*>\s*li\.lg-ipa-group\s*\{([^}]+)\}", sheet)
    assert ipa_group_match is not None
    assert "margin-top: 0.25em;" in ipa_group_match.group(1)

    assert ".lg-unit.lg-end.lg-unit-compact" in sheet

    ref_sup_match = re.search(
        r"a\.lg-ref\s+sup,\s*\.lg-num\s*\{([^}]+)\}", sheet
    )
    assert ref_sup_match is not None
    assert "font-style: normal;" in ref_sup_match.group(1)
    assert "font-weight: normal;" in ref_sup_match.group(1)

    assert "a.lg-ref-ipa" not in sheet
    assert ".lg-example-ref-ipa" not in sheet


def test_result_block_renders_inline_italics_safely_and_escapes_foreign_html() -> None:
    """`result_block.html` renders valid `<i>…</i>` via `render_translation_italics` and escapes foreign HTML."""
    from linguary.web.views import templates

    template = templates.env.get_template("partials/result_block.html")

    def _render_translation(translation: str, *, lines: bool = False) -> str:
        return template.render(
            block={
                "block_id": "sec-1:b1",
                "block_type": "poem" if lines else "paragraph",
                "treatment_label": "Перевод",
                "regeneration_task": None,
                "correction_candidates": (),
                "show_ipa_variant": False,
                "units": (
                    {
                        "start": 0,
                        "end": 12,
                        "original": "Never & x < y",
                        "translation": translation,
                        "speaker": None,
                        "continues": False,
                        "ends_paragraph": True,
                        "lines": lines,
                        "notes": (),
                    },
                ),
            },
            book_id="book-italics",
        )

    # 1) Valid italics + HTML-special characters (&, <): <i> is rendered, & and < are escaped.
    valid_html = _render_translation("<i>Никогда</i> & x < y")
    valid_tree = html.fromstring(valid_html)
    tr, = valid_tree.xpath('//p[contains(@class, "lg-tr")]')
    italics = tr.xpath("./i")
    assert [el.text for el in italics] == ["Никогда"]
    assert "<i>Никогда</i> &amp; x &lt; y" in valid_html

    # 2) Malicious / foreign HTML or unbalanced italics fail closed with full escaping.
    for payload, escaped_snippet in (
        ("<i>Никогда</i> & <script>x</script>", "&lt;script&gt;x&lt;/script&gt;"),
        ('<i onclick="alert(1)">x</i>', "&lt;i onclick="),
        ("<b>жирный</b>", "&lt;b&gt;жирный&lt;/b&gt;"),
        ("<i>незакрытый курсив", "незакрытый курсив"),
    ):
        unsafe_html = _render_translation(payload)
        unsafe_tree = html.fromstring(unsafe_html)
        unsafe_tr, = unsafe_tree.xpath('//p[contains(@class, "lg-tr")]')
        assert unsafe_tr.xpath(".//script | .//b | .//i") == []
        assert "<script>" not in unsafe_html
        assert escaped_snippet in unsafe_html

    # 3) Multiline verse (`lines=True`): preserves <br> and isolates per-line rendering safely.
    verse_html = _render_translation("<i>Первая</i>\nВторая & <i>третья</i>", lines=True)
    verse_tree = html.fromstring(verse_html)
    verse_tr, = verse_tree.xpath('//p[contains(@class, "lg-tr")]')
    assert [el.text for el in verse_tr.xpath("./i")] == ["Первая", "третья"]
    assert len(verse_tr.xpath("./br")) == 1
    assert "<i>Первая</i><br>Вторая &amp; <i>третья</i>" in verse_html

    mixed_verse_html = _render_translation("<i>Никогда</i>\n<script>x</script>", lines=True)
    mixed_verse_tree = html.fromstring(mixed_verse_html)
    mixed_tr, = mixed_verse_tree.xpath('//p[contains(@class, "lg-tr")]')
    assert [el.text for el in mixed_tr.xpath("./i")] == ["Никогда"]
    assert mixed_tr.xpath(".//script") == []
    assert "<i>Никогда</i><br>&lt;script&gt;x&lt;/script&gt;" in mixed_verse_html


def test_correction_candidate_partial_renders_inline_italics_safely_and_escapes_foreign_html() -> None:
    """`partials/correction_candidate.html` renders valid `<i>…</i>` and escapes foreign HTML."""
    from linguary.web.views import templates

    template = templates.env.get_template("partials/correction_candidate.html")
    rendered = template.render(
        book_id="book-corr-italics",
        result_filter=None,
        block={
            "block_id": "sec-1:b1",
            "correction_candidates": (
                {
                    "candidate_id": "cand-1",
                    "state": "awaiting_human",
                    "original_text": "Never say that.",
                    "current_result": {
                        "translated_text": "<i>Никогда</i> & x < y",
                        "glossary_hints": (),
                        "language_notes": (),
                    },
                    "proposed_result": {
                        "translated_text": "<i>Никогда</i> и <script>alert(1)</script>",
                        "glossary_hints": (),
                        "language_notes": (),
                    },
                    "issues": (),
                    "evidence_valid": True,
                    "review_reason": None,
                    "proposal_sha256": "a" * 64,
                    "input_sha256": "b" * 64,
                },
            ),
        },
    )
    tree = html.fromstring(rendered)
    assert [el.text for el in tree.xpath("//details//p/i")] == ["Никогда"]
    assert tree.xpath(".//script") == []
    assert "<i>Никогда</i> &amp; x &lt; y" in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<script>" not in rendered


def test_english_help_checkbox_copy_states_no_translation_in_detail_and_reanalyze_forms(
    configured_client: TestClient,
    configured_application: Application,
) -> None:
    """Both `books/detail.html` and `partials/quality_review.html` clearly describe `english_help` as original-only without Russian translations."""
    scenario = store_book(
        configured_application,
        book_id="book-eh-copy",
        status=BookStatus.IMPORTED,
    )
    response = configured_client.get(f"/books/{scenario.book_id}", headers=HTML_HEADERS)
    assert response.status_code == 200
    tree = html.fromstring(response.text)

    expected_label = (
        "Только оригинал + пояснения на простом английском "
        "(без русского перевода абзацев и стихов)"
    )
    expected_hint = (
        "Для A2 по умолчанию рекомендуется обычный режим с выборочным русским переводом "
        "(оставьте выключенным)."
    )

    checkboxes = tree.xpath('//input[@type="checkbox" and @name="english_help"]')
    assert len(checkboxes) == 2
    for checkbox in checkboxes:
        label = checkbox.getparent()
        assert label.tag == "label"
        label_text = " ".join(label.text_content().split())
        assert expected_label in label_text
        assert expected_hint in label_text
        smalls = label.xpath("./small")
        assert len(smalls) == 1
        assert expected_hint in " ".join(smalls[0].text_content().split())


def test_result_block_standalone_ipa_renders_gloss_only_when_body_nonempty() -> None:
    """MR Q4: `result_block.html` renders ` — <span class="lg-ipa-gloss">` inside `.lg-ipa-item` only when `body` is present."""
    from linguary.web.views import templates

    def _render(show_variant: bool):
        block = {
            "block_id": "sec-1:b-ipa",
            "block_type": "paragraph",
            "treatment_label": "Перевод",
            "regeneration_task": None,
            "correction_candidates": (),
            "show_ipa_variant": show_variant,
            "units": (
                {
                    "start": 0,
                    "end": 29,
                    "original": "A mysterious colonel arrived.",
                    "translation": "Прибыл таинственный полковник.",
                    "speaker": None,
                    "continues": False,
                    "ends_paragraph": True,
                    "lines": False,
                    "notes": (
                        {
                            "number": None,
                            "labels": (),
                            "term": "mysterious",
                            "ipa": "/mɪˈstɪəriəs/",
                            "ipa_form": None,
                            "variant": "uk",
                            "body": ("таинственный",),
                            "marker_end": 12,
                            "is_standalone_ipa": True,
                            "origin": "pronunciation",
                        },
                        {
                            "number": None,
                            "labels": (),
                            "term": "colonel",
                            "ipa": "/ˈkɜːnəl/",
                            "ipa_form": None,
                            "variant": "uk",
                            "body": (),
                            "marker_end": 20,
                            "is_standalone_ipa": True,
                            "origin": "pronunciation",
                        },
                    ),
                },
            ),
        }
        return html.fromstring(
            templates.env.get_template("partials/result_block.html").render(
                block=block, book_id="book-ipa-gloss"
            )
        )

    single_tree = _render(show_variant=False)
    li_single, = single_tree.xpath('//ol[@class="lg-notes"]/li')
    assert li_single.text_content().strip() == "mysterious /mɪˈstɪəriəs/ — таинственный; colonel /ˈkɜːnəl/"
    items_single = li_single.xpath('./span[@class="lg-ipa-item"]')
    assert [el.text for el in items_single[0].xpath('./span[@class="lg-ipa-gloss"]')] == ["таинственный"]
    assert items_single[1].xpath('./span[@class="lg-ipa-gloss"]') == []

    mixed_tree = _render(show_variant=True)
    li_mixed, = mixed_tree.xpath('//ol[@class="lg-notes"]/li')
    assert li_mixed.text_content().strip() == "mysterious /mɪˈstɪəriəs/ (UK) — таинственный; colonel /ˈkɜːnəl/ (UK)"


