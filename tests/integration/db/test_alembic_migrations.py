"""Alembic migrations: application on an empty database and model compliance."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import Engine, JSON, inspect

from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.models import Base

#: Canonical SQL-01 tables.
EXPECTED_TABLES = (
    "books",
    "sections",
    "document_blocks",
    "resources",
    "import_warnings",
    "term_concepts",
    "term_variants",
    "glossary_candidates",
    "chapter_analyses",
    "treatment_plan_items",
    "processing_runs",
    "block_results",
    "language_notes",
    "result_warnings",
    "processing_tasks",
    "llm_call_logs",
    "system_settings",
)


def test_upgrade_creates_schema_on_empty_database(
    alembic_config: Config, database_path: Path
) -> None:
    """`alembic upgrade head` on an empty file creates all SQL-01 tables."""
    assert not database_path.exists()

    command.upgrade(alembic_config, "head")

    engine = create_database_engine(database_path)
    try:
        tables = set(inspect(engine).get_table_names())
    finally:
        engine.dispose()
    assert set(EXPECTED_TABLES) <= tables, (
        f"migration did not create tables: {sorted(set(EXPECTED_TABLES) - tables)}"
    )


CASCADE_BOOK_ID_INDEXES = (
    ("correction_candidates", "ix_correction_candidates_book_id"),
    ("llm_attempts", "ix_llm_attempts_book_id"),
    ("processing_runs", "ix_processing_runs_book_id"),
)


def test_migrated_schema_matches_models(alembic_config: Config, engine: Engine) -> None:
    """Schema after migration matches ORM models: no discrepancies."""
    for table, index_name in CASCADE_BOOK_ID_INDEXES:
        names = {index["name"] for index in inspect(engine).get_indexes(table)}
        assert index_name in names, f"table {table} is missing index {index_name}: {sorted(names)}"

    with engine.connect() as connection:
        context = MigrationContext.configure(connection)
        differences = compare_metadata(context, Base.metadata)
    assert not differences, f"schema diverged from models: {differences}"

    command.downgrade(alembic_config, "0014")
    for table, index_name in CASCADE_BOOK_ID_INDEXES:
        names = {index["name"] for index in inspect(engine).get_indexes(table)}
        assert (
            index_name not in names
        ), f"after rollback of 0014, table {table} still has index {index_name}"

    command.upgrade(alembic_config, "head")
    for table, index_name in CASCADE_BOOK_ID_INDEXES:
        names = {index["name"] for index in inspect(engine).get_indexes(table)}
        assert index_name in names, f"table {table} is missing index {index_name}: {sorted(names)}"

    with engine.connect() as connection:
        context = MigrationContext.configure(connection)
        differences = compare_metadata(context, Base.metadata)
    assert not differences, f"schema diverged from models after repeating 0015: {differences}"


def test_downgrade_removes_schema(alembic_config: Config, engine: Engine) -> None:
    """Downgrade to base revision removes all schema tables."""
    command.downgrade(alembic_config, "base")

    tables = set(inspect(engine).get_table_names())
    assert not set(EXPECTED_TABLES) & tables, (
        f"tables remained after downgrade: {sorted(set(EXPECTED_TABLES) & tables)}"
    )


@pytest.mark.parametrize(
    ("table", "index_name"),
    [
        pytest.param("books", "ix_books_status", id="books-status"),
        pytest.param(
            "document_blocks",
            "ix_document_blocks_book_id_section_id",
            id="blocks-book-section",
        ),
        pytest.param(
            "glossary_candidates",
            "ix_glossary_candidates_requires_review",
            id="candidates-requires-review",
        ),
        pytest.param(
            "processing_runs", "uq_processing_runs_active_book", id="runs-active-book"
        ),
        pytest.param(
            "processing_tasks", "ix_processing_tasks_status", id="tasks-status"
        ),
        pytest.param(
            "llm_call_logs", "ix_llm_call_logs_book_id_stage", id="llm-book-stage"
        ),
        pytest.param(
            "result_warnings", "ix_result_warnings_run_id_block_id", id="warnings-run-block"
        ),
        pytest.param(
            "correction_candidates",
            "ix_correction_candidates_book_id",
            id="candidates-book-id",
        ),
        pytest.param(
            "llm_attempts", "ix_llm_attempts_book_id", id="llm-attempts-book-id"
        ),
        pytest.param(
            "processing_runs", "ix_processing_runs_book_id", id="runs-book-id"
        ),
    ],
)
def test_migration_creates_required_index(
    engine: Engine, table: str, index_name: str
) -> None:
    """SQL-01 indexes are created by the migration under expected names."""
    names = {index["name"] for index in inspect(engine).get_indexes(table)}
    assert index_name in names, f"table {table} is missing index {index_name}: {sorted(names)}"


def test_upgrade_creates_system_settings(engine):
    from sqlalchemy import text
    assert 'system_settings' in inspect(engine).get_table_names()
    with engine.connect() as connection:
        assert connection.execute(text('SELECT count(*) FROM system_settings')).scalar() == 0


def test_upgrade_from_0003_preserves_books(alembic_config, database_path):
    from sqlalchemy import text
    command.upgrade(alembic_config, '0003')
    engine = create_database_engine(database_path)
    try:
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO books (id, title, authors_json, source_language, "
                "target_language, status, source_epub_path, created_at) "
                "VALUES ('existing', 'Book', '[]', 'en', 'ru', 'imported', "
                "'source.epub', '2026-10-10 00:00:00')"
            ))
            before = connection.execute(text('SELECT * FROM books')).all()
        command.upgrade(alembic_config, 'head')
        with engine.connect() as connection:
            assert connection.execute(text('SELECT * FROM books')).all() == before
    finally:
        engine.dispose()


@pytest.mark.parametrize('id,revision', [(2, 1), (1, 0)])
def test_settings_singleton_constraint(engine, id, revision):
    from sqlalchemy import text
    from sqlalchemy.exc import IntegrityError
    with engine.begin() as connection:
        with pytest.raises(IntegrityError):
            connection.execute(text('INSERT INTO system_settings (id,revision) VALUES (:id,:revision)'), dict(id=id, revision=revision))


def test_downgrade_removes_system_settings(alembic_config, engine):
    command.downgrade(alembic_config, '0003')
    tables = inspect(engine).get_table_names()
    assert 'system_settings' not in tables
    assert 'books' in tables


def test_upgrade_0004_preserves_settings_and_adds_proxy_column(alembic_config, database_path):
    import json
    from sqlalchemy import text
    command.upgrade(alembic_config, '0004')
    engine = create_database_engine(database_path)
    values = dict(provider='openai_compatible', model='old', base_url='http://localhost', requests_per_minute=None, concurrency=1)
    try:
        with engine.begin() as connection:
            connection.execute(text('INSERT INTO system_settings (id, revision, overrides_json, api_key) VALUES (1, 7, :values, :key)'), {'values': json.dumps(values), 'key': 'key'})
        command.upgrade(alembic_config, 'head')
        with engine.begin() as connection:
            row = connection.execute(text('SELECT * FROM system_settings')).mappings().one()
            assert row['revision'] == 7 and row['api_key'] == 'key'
            assert row['proxy_url'] is None and json.loads(row['overrides_json']) == values
            connection.execute(text('UPDATE system_settings SET overrides_json=:values, proxy_url=:url'), {'values': json.dumps({**values, 'proxy_mode': 'custom'}), 'url': 'http://alice:password@localhost'})
        command.downgrade(alembic_config, '0004')
        assert 'proxy_url' not in {column['name'] for column in inspect(engine).get_columns('system_settings')}
        with engine.connect() as connection:
            row = connection.execute(text('SELECT * FROM system_settings')).mappings().one()
            assert row['revision'] == 7 and row['api_key'] == 'key'
            assert json.loads(row['overrides_json']) == values
    finally:
        engine.dispose()


@pytest.fixture
def content_rows(unit_of_work):
    from persistence_factories import (
        make_analysis, make_book, make_concept, make_document, make_run,
        make_translated_result,
    )
    with unit_of_work.transaction() as uow:
        uow.books.add(make_book())
        uow.documents.save(make_document())
        uow.glossary.save(make_concept())
        uow.analyses.save('book-1', make_analysis())
        uow.runs.add(make_run())
        uow.results.replace_results('run-1', [make_translated_result()])


CONTENT_COLUMNS = (
    ('chapter_analyses', 'content_plan_json'),
    ('block_results', 'content_evidence_json'),
)


def test_content_upgrade_preserves_legacy_rows(alembic_config, engine, content_rows):
    from sqlalchemy import text
    from linguary.adapters.db.system_settings import SystemSettingsStore
    store = SystemSettingsStore(engine)
    settings = store.save(dict(provider='openai_compatible', model='test', base_url='http://localhost:8080/v1', requests_per_minute=None, concurrency=2), None, expected_revision=0)
    command.downgrade(alembic_config, '0005')
    with engine.connect() as connection:
        before = {
            name: connection.execute(text(f'SELECT * FROM {name}')).all()
            for name in ('chapter_analyses', 'block_results', 'treatment_plan_items', 'glossary_candidates', 'term_concepts', 'system_settings')
        }
    command.upgrade(alembic_config, '0006')
    with engine.connect() as connection:
        for name, rows in before.items():
            columns = list(rows[0]._mapping)
            after = connection.execute(text(f"SELECT {', '.join(columns)} FROM {name}")).all()
            assert after == rows
        for table, column in CONTENT_COLUMNS:
            assert connection.execute(text(
                f'SELECT {column} IS NULL, typeof({column}) FROM {table}'
            )).one() == (1, 'null')
    assert store.load() == settings


@pytest.mark.parametrize('table,column', CONTENT_COLUMNS)
@pytest.mark.parametrize('payload', ['null', '[]', '"private-book-text"', '0', 'true', '{broken-private-book-text'])
def test_content_json_rejects_nonobjects_on_read(engine, content_rows, table, column, payload):
    from sqlalchemy import select, text
    from linguary.application.ports.persistence import PersistenceError
    model = Base.metadata.tables[table]
    with engine.begin() as connection:
        connection.execute(text(f'UPDATE {table} SET {column} = :payload'), {'payload': payload})
    with engine.connect() as connection:
        with pytest.raises(PersistenceError) as caught:
            connection.execute(select(model.c[column])).all()
    assert 'private-book-text' not in str(caught.value)
    assert caught.value.__cause__ is None


@pytest.mark.parametrize('table,column', CONTENT_COLUMNS)
def test_content_json_writes_none_as_sql_null(engine, content_rows, table, column):
    from sqlalchemy import select, text, update
    model = Base.metadata.tables[table]
    with engine.begin() as connection:
        connection.execute(update(model).values({column: {'version': 2}}))
        assert connection.execute(select(model.c[column])).scalar_one() == {'version': 2}
        connection.execute(update(model).values({column: None}))
        assert connection.execute(text(f'SELECT {column} IS NULL FROM {table}')).scalar_one() == 1
        assert connection.execute(select(model.c[column])).scalar_one() is None


@pytest.mark.parametrize('table,column', CONTENT_COLUMNS)
@pytest.mark.parametrize('payload', [[], 'private-book-text', 0, True, JSON.NULL])
def test_content_json_rejects_nonobjects_on_write(engine, content_rows, table, column, payload):
    from sqlalchemy import update
    from linguary.application.ports.persistence import PersistenceError
    with pytest.raises(PersistenceError) as caught, engine.begin() as connection:
        connection.execute(update(Base.metadata.tables[table]).values({column: payload}))
    assert 'private-book-text' not in str(caught.value)


@pytest.mark.parametrize('table,column', CONTENT_COLUMNS)
@pytest.mark.parametrize('payload', ['{}', 'null', '{"version": 999}', '{broken'])
def test_content_downgrade_refuses_all_nonnull_before_ddl(
    alembic_config, engine, content_rows, table, column, payload,
):
    from sqlalchemy import text
    command.downgrade(alembic_config, '0011')
    with engine.begin() as connection:
        connection.execute(text(f'UPDATE {table} SET {column} = :payload'), {'payload': payload})
    from sqlalchemy import event
    ddl = []

    def track_ddl(connection, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith(('ALTER ', 'DROP ', 'CREATE ')):
            ddl.append(statement)

    event.listen(Engine, 'before_cursor_execute', track_ddl)
    try:
        with pytest.raises(RuntimeError, match='содержательного'):
            command.downgrade(alembic_config, '0005')
    finally:
        event.remove(Engine, 'before_cursor_execute', track_ddl)
    assert ddl == []
    with engine.connect() as connection:
        assert connection.execute(text('SELECT version_num FROM alembic_version')).scalar_one() == '0011'
        assert connection.execute(text(f'SELECT {column} FROM {table}')).scalar_one() == payload
        for target, name in CONTENT_COLUMNS:
            assert name in {item['name'] for item in inspect(connection).get_columns(target)}


def test_content_null_downgrade_keeps_analysis_children(alembic_config, engine, content_rows, unit_of_work):
    from persistence_factories import make_analysis
    command.downgrade(alembic_config, '0005')
    command.upgrade(alembic_config, '0006')
    command.upgrade(alembic_config, 'head')
    with unit_of_work.transaction() as uow:
        assert uow.analyses.get_for_section('book-1', 'section-1') == make_analysis()


def test_content_downgrade_old_sqlite_fails_before_ddl(engine, content_rows, monkeypatch):
    import importlib.util
    path = Path(__file__).resolve().parents[3] / 'alembic/versions/0006_content_plan.py'
    spec = importlib.util.spec_from_file_location('content_plan_migration', path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    with engine.connect() as connection:
        monkeypatch.setattr(connection.dialect, 'server_version_info', (3, 34, 0))
        monkeypatch.setattr(migration.op, 'get_bind', lambda: connection)
        dropped = []
        monkeypatch.setattr(migration.op, 'drop_column', lambda *args: dropped.append(args))
        with pytest.raises(RuntimeError, match=r'SQLite 3\.35'):
            migration.downgrade()
        assert dropped == []
        for target, name in CONTENT_COLUMNS:
            assert name in {item['name'] for item in inspect(connection).get_columns(target)}


def test_fragment_upgrade_preserves_0007_rows(alembic_config, engine, content_rows):
    from sqlalchemy import text
    command.downgrade(alembic_config, '0007')
    with engine.connect() as connection:
        before = connection.execute(text('SELECT * FROM block_results')).all()
    command.upgrade(alembic_config, 'head')
    with engine.connect() as connection:
        columns = list(before[0]._mapping)
        assert connection.execute(text(f"SELECT {', '.join(columns)} FROM block_results")).all() == before
        assert connection.execute(text('SELECT fragment_assistance_json IS NULL FROM block_results')).scalar_one() == 1
    column, = [c for c in inspect(engine).get_columns('block_results') if c['name'] == 'fragment_assistance_json']
    assert column['nullable'] and isinstance(column['type'], JSON)


@pytest.mark.parametrize('payload', ['[{"kind":"unresolved"}]', '[]', 'null'])
def test_fragment_downgrade_refuses_nonnull_before_ddl(alembic_config, engine, content_rows, payload):
    from sqlalchemy import event, text
    command.downgrade(alembic_config, '0011')
    with engine.begin() as connection:
        connection.execute(text('UPDATE block_results SET fragment_assistance_json=:payload'), {'payload': payload})
    ddl = []
    def track_ddl(connection, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith(('ALTER ', 'DROP ', 'CREATE ')):
            ddl.append(statement)
    event.listen(Engine, 'before_cursor_execute', track_ddl)
    try:
        with pytest.raises(RuntimeError, match='помощь к фрагментам'):
            command.downgrade(alembic_config, '0007')
    finally:
        event.remove(Engine, 'before_cursor_execute', track_ddl)
    assert ddl == []
    with engine.connect() as connection:
        assert connection.execute(text('SELECT fragment_assistance_json FROM block_results')).scalar_one() == payload
        assert connection.execute(text('SELECT version_num FROM alembic_version')).scalar_one() == '0011'


def test_pronunciation_upgrade_preserves_0009_rows(alembic_config, engine, content_rows):
    from sqlalchemy import text
    command.downgrade(alembic_config, '0009')
    with engine.connect() as connection:
        before = connection.execute(text('SELECT * FROM block_results')).all()
    command.upgrade(alembic_config, 'head')
    with engine.connect() as connection:
        columns = list(before[0]._mapping)
        assert connection.execute(text(f"SELECT {', '.join(columns)} FROM block_results")).all() == before
        assert connection.execute(text('SELECT pronunciation_assistances_json IS NULL FROM block_results')).scalar_one() == 1
    column, = [c for c in inspect(engine).get_columns('block_results') if c['name'] == 'pronunciation_assistances_json']
    assert column['nullable'] and isinstance(column['type'], JSON)


@pytest.mark.parametrize('payload', ['[{"ipa":"invented"}]', '[]', 'null'])
def test_pronunciation_migration_refuses_data_loss(alembic_config, engine, content_rows, payload):
    from sqlalchemy import event, text
    command.downgrade(alembic_config, '0011')
    with engine.begin() as connection:
        connection.execute(text('UPDATE block_results SET pronunciation_assistances_json=:payload'), {'payload': payload})
    ddl = []
    def track_ddl(connection, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith(('ALTER ', 'DROP ', 'CREATE ')):
            ddl.append(statement)
    event.listen(Engine, 'before_cursor_execute', track_ddl)
    try:
        with pytest.raises(RuntimeError, match='произношени'):
            command.downgrade(alembic_config, '0009')
    finally:
        event.remove(Engine, 'before_cursor_execute', track_ddl)
    assert ddl == []
    with engine.connect() as connection:
        assert connection.execute(text('SELECT pronunciation_assistances_json FROM block_results')).scalar_one() == payload
        assert connection.execute(text('SELECT version_num FROM alembic_version')).scalar_one() == '0011'


def test_analysis_pass_migration_upgrade_and_downgrade(alembic_config, engine):
    from sqlalchemy import text
    command.downgrade(alembic_config, '0015')
    assert 'analysis_pass_results' not in inspect(engine).get_table_names()
    command.upgrade(alembic_config, '0016')
    # Alembic replaces the table through another connection; refresh pooled SQLite schema state.
    engine.dispose()
    indexes = {index['name'] for index in inspect(engine).get_indexes('analysis_pass_results')}
    assert 'ix_analysis_pass_results_book_id' in indexes
    keys = {tuple(key['column_names']) for key in inspect(engine).get_unique_constraints('analysis_pass_results')}
    assert ('book_id', 'section_id', 'pass_kind', 'scope_key') in keys
    with engine.connect() as connection:
        assert connection.execute(text('SELECT count(*) FROM analysis_pass_results')).scalar_one() == 0
    command.downgrade(alembic_config, '0015')
    assert 'analysis_pass_results' not in inspect(engine).get_table_names()
    assert 'chapter_analyses' in inspect(engine).get_table_names()


def test_0020_term_concept_pronunciation_ipa_upgrade_downgrade_and_roundtrip(
    alembic_config: Config, engine: Engine, content_rows, unit_of_work
) -> None:
    """Migration 0020 safely adds/drops `term_concepts.pronunciation_ipa` and preserves `term_variants`."""
    from dataclasses import replace
    from sqlalchemy import event, text
    from linguary.domain import (
        BlockProcessingResult,
        BlockTreatment,
        ConceptType,
        GlossarySnapshot,
        GlossarySnapshotEntry,
        LLMSettingsSnapshot,
        ProcessingRun,
        ProcessingRunStatus,
        TermConcept,
        TermStatus,
        TermVariant,
    )
    from linguary.domain.content_plan import SourceAnchor
    from linguary.domain.pronunciation import (
        GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        GLOSSARY_PRONUNCIATION_SOURCE_ID,
        GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
        PronunciationAssistance,
        PronunciationEvidence,
    )

    # 1. Existing concept row has NULL pronunciation_ipa; downgrade to 0019 preserves concept + variants.
    with engine.connect() as connection:
        before_concepts = connection.execute(
            text("SELECT id, book_id, type, canonical_source_text, status, note FROM term_concepts")
        ).all()
        before_variants = connection.execute(
            text("SELECT concept_id, language, text, status FROM term_variants")
        ).all()
        assert before_concepts and before_variants
        assert connection.execute(
            text("SELECT pronunciation_ipa IS NULL FROM term_concepts")
        ).scalar_one() == 1

    command.downgrade(alembic_config, "0019")
    engine.dispose()
    assert "pronunciation_ipa" not in {
        col["name"] for col in inspect(engine).get_columns("term_concepts")
    }
    with engine.connect() as connection:
        assert connection.execute(
            text("SELECT id, book_id, type, canonical_source_text, status, note FROM term_concepts")
        ).all() == before_concepts
        assert connection.execute(
            text("SELECT concept_id, language, text, status FROM term_variants")
        ).all() == before_variants

    # 2. Re-upgrade to head restores column matching ORM metadata.
    command.upgrade(alembic_config, "head")
    engine.dispose()
    col = next(c for c in inspect(engine).get_columns("term_concepts") if c["name"] == "pronunciation_ipa")
    assert col["nullable"] is True
    with engine.connect() as connection:
        differences = compare_metadata(MigrationContext.configure(connection), Base.metadata)
    assert not differences

    # 3. Persisting non-null pronunciation_ipa blocks downgrade BEFORE any DDL.
    concept_with_ipa = TermConcept(
        id="concept-ipa-1",
        book_id="book-1",
        type=ConceptType.PERSON,
        canonical_source_text="McGonagall",
        status=TermStatus.APPROVED,
        pronunciation_ipa="/məˈɡɒnəɡəl/",
        variants=(
            TermVariant("concept-ipa-1", "ru", "Макгонагалл", TermStatus.APPROVED),
        ),
    )
    with unit_of_work.transaction() as tx:
        tx.glossary.save(concept_with_ipa)
        loaded = tx.glossary.get("concept-ipa-1")
        assert loaded == concept_with_ipa

    ddl: list[str] = []

    def track_ddl(connection, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith(("ALTER ", "DROP ", "CREATE ")):
            ddl.append(statement)

    event.listen(Engine, "before_cursor_execute", track_ddl)
    try:
        with pytest.raises(RuntimeError, match="транскрипции глоссария"):
            command.downgrade(alembic_config, "0019")
    finally:
        event.remove(Engine, "before_cursor_execute", track_ddl)
    assert ddl == []

    # 4. Backward-compatible snapshot decoding (legacy entry without pronunciation_ipa + new entry with it)
    #    and BlockProcessingResult with kind='glossary_approved'.
    with unit_of_work.transaction() as tx:
        legacy_run = tx.runs.active_for_book("book-1")
        assert legacy_run is not None
        assert all(e.pronunciation_ipa is None for e in legacy_run.glossary_snapshot.entries)
        tx.runs.save(replace(legacy_run, status=ProcessingRunStatus.CANCELLED))
        new_run = ProcessingRun(
            id="run-ipa-2",
            book_id="book-1",
            status=ProcessingRunStatus.ACTIVE,
            glossary_snapshot=GlossarySnapshot(
                entries=(
                    GlossarySnapshotEntry(
                        source_text="McGonagall",
                        translation="Макгонагалл",
                        type=ConceptType.PERSON,
                        status=TermStatus.APPROVED,
                        pronunciation_ipa="/məˈɡɒnəɡəl/",
                    ),
                )
            ),
            llm_settings_snapshot=LLMSettingsSnapshot(provider="fake", model="m"),
        )
        tx.runs.add(new_run)
        loaded_run = tx.runs.active_for_book("book-1")
        assert loaded_run == new_run
        assert loaded_run.glossary_snapshot.entries[0].pronunciation_ipa == "/məˈɡɒnəɡəl/"

        doc = tx.documents.get("book-1")
        assert doc is not None
        first_block = doc.sections[0].blocks[0]
        quote = first_block.text[:4]
        ev = PronunciationEvidence(
            source_id=GLOSSARY_PRONUNCIATION_SOURCE_ID,
            source_version=GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
            entry_id=f"glossary:{quote}:uk",
            sense_id=None,
            part_of_speech=None,
            dictionary_form=quote,
            dictionary_ipa="məˈɡɒnəɡəl",
            attribution=GLOSSARY_PRONUNCIATION_ATTRIBUTION,
            kind="glossary_approved",
        )
        block_res = BlockProcessingResult(
            block_id=first_block.id,
            treatment=BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                PronunciationAssistance(
                    SourceAnchor(first_block.id, 0, len(quote), quote),
                    quote,
                    "məˈɡɒnəɡəl",
                    "uk",
                    "ph-gl-1",
                    ev,
                ),
            ),
        )
        tx.results.replace_results("run-ipa-2", [block_res])
        reloaded = tx.results.get("run-ipa-2", first_block.id)
        assert reloaded == block_res
        assert reloaded.pronunciation_assistances[0].evidence.kind == "glossary_approved"
