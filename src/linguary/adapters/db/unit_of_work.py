"""Unit of work on top of a SQLAlchemy session.

The transaction boundary is established by the application use case: it opens `transaction()`,
executes modifications via repositories, and exits the block. Exiting without exceptions commits
the changes, while exceptions roll back the entire transaction, ensuring that partially saved
results for a single `TranslationUnit` never occur (PRD § 17).

Repositories exist only within an active transaction: accessing them outside is a contract
violation rather than a silent opening of an implicit transaction.

A single instance serves the entire application, so the active session is stored not on the
object itself, but in the execution context (`ContextVar`): web requests in FastAPI worker threads,
background worker tasks, and use case coroutines run concurrently, each managing its own
transaction. A shared instance field would make them share a single transaction, causing concurrent
operations to fail with "transaction already opened".
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
from pathlib import Path

from sqlalchemy import Engine, text
from sqlalchemy.exc import OperationalError
from time import sleep

from linguary.adapters.db.illustration_repository import SqlAlchemyIllustrationRepository
from linguary.adapters.db.work_state import SqlAlchemyWorkRepository
from sqlalchemy.orm import Session, sessionmaker

from linguary.adapters.db.engine import create_session_factory
from linguary.adapters.db.repositories import (
    SqlAlchemyBlockResultRepository,
    SqlAlchemyBookRepository,
    SqlAlchemyChapterAnalysisRepository,
    SqlAlchemyDocumentRepository,
    SqlAlchemyGlossaryRepository,
    SqlAlchemyLLMCallLogRepository,
    SqlAlchemyProcessingRunRepository,
    SqlAlchemyTaskRepository,
)
from linguary.application.ports.persistence import PersistenceError

#: Instance counter: `ContextVar` name is used solely for diagnostic purposes.
_INSTANCES = count(1)


class SqlAlchemyUnitOfWork:
    """Transactional boundary for application use cases on top of SQLite."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory
        self.diagnostics_policy = None
        self.diagnostics_clock = None
        self._current: ContextVar[Session | None] = ContextVar(
            f"linguary_unit_of_work_{next(_INSTANCES)}", default=None
        )

    @classmethod
    def for_engine(cls, engine: Engine) -> SqlAlchemyUnitOfWork:
        """Create a unit of work with a default session factory for a given engine."""
        return cls(create_session_factory(engine))

    @contextmanager
    def transaction(self) -> Generator[SqlAlchemyUnitOfWork]:
        """Open a transaction and make repositories accessible.

        Nested transactions within the same execution context remain prohibited: they would
        indicate that the use case failed to define an explicit transaction boundary. A concurrent
        transaction in another request or background task is not considered nested because it has
        its own context.
        """
        if self._current.get() is not None:
            raise PersistenceError(
                "транзакция уже открыта: вложенные транзакции не поддерживаются"
            )
        session = self._session_factory()
        token = self._current.set(session)
        try:
            try:
                with session.begin():
                    # Acquire SQLite's writer lock before application work: retries never
                    # replay user code or encompass a physical model request.
                    for attempt in range(1, 11):
                        try:
                            session.connection().exec_driver_sql("BEGIN IMMEDIATE")
                            break
                        except OperationalError as error:
                            if 'locked' not in str(error).lower() and 'busy' not in str(error).lower():
                                raise
                            if attempt == 10:
                                raise PersistenceError('база данных занята после ограниченного повтора') from None
                            sleep(min(0.005 * attempt, 0.02))
                    yield self
            except OperationalError as error:
                if 'locked' in str(error).lower() or 'busy' in str(error).lower():
                    raise PersistenceError('база данных занята') from None
                raise
        finally:
            self._current.reset(token)
            session.close()

    @contextmanager
    def read_transaction(self) -> Generator[SqlAlchemyUnitOfWork]:
        """Open a read-only transaction without acquiring SQLite's writer lock."""
        if self._current.get() is not None:
            raise PersistenceError(
                "транзакция уже открыта: вложенные транзакции не поддерживаются"
            )
        session = self._session_factory()
        token = self._current.set(session)
        try:
            try:
                with session.begin():
                    yield self
            except OperationalError as error:
                if 'locked' in str(error).lower() or 'busy' in str(error).lower():
                    raise PersistenceError('база данных занята') from None
                raise
        finally:
            self._current.reset(token)
            session.close()

    @property
    def books(self) -> SqlAlchemyBookRepository:
        """Book repository."""
        return SqlAlchemyBookRepository(self._active_session())

    @property
    def documents(self) -> SqlAlchemyDocumentRepository:
        """Canonical document model repository."""
        return SqlAlchemyDocumentRepository(self._active_session())

    @property
    def glossary(self) -> SqlAlchemyGlossaryRepository:
        """Glossary repository."""
        return SqlAlchemyGlossaryRepository(self._active_session())

    @property
    def analyses(self) -> SqlAlchemyChapterAnalysisRepository:
        """Chapter analysis repository."""
        return SqlAlchemyChapterAnalysisRepository(self._active_session())

    @property
    def runs(self) -> SqlAlchemyProcessingRunRepository:
        """Processing run repository."""
        return SqlAlchemyProcessingRunRepository(self._active_session())

    @property
    def results(self) -> SqlAlchemyBlockResultRepository:
        """Block processing result repository."""
        return SqlAlchemyBlockResultRepository(self._active_session())

    @property
    def tasks(self) -> SqlAlchemyTaskRepository:
        """Local task repository."""
        return SqlAlchemyTaskRepository(self._active_session())

    @property
    def llm_calls(self) -> SqlAlchemyLLMCallLogRepository:
        """LLM call log repository."""
        return SqlAlchemyLLMCallLogRepository(self._active_session(), policy=self.diagnostics_policy, clock=self.diagnostics_clock)

    @property
    def work(self) -> SqlAlchemyWorkRepository:
        """Versioned work, provenance, and monetary reservations."""
        return SqlAlchemyWorkRepository(self._active_session())

    @property
    def illustrations(self) -> SqlAlchemyIllustrationRepository:
        """Optional book illustration preparation storage."""
        return SqlAlchemyIllustrationRepository(self._active_session())

    def _resolve_engine(self) -> Engine:
        kw = getattr(self._session_factory, "kw", None)
        bind = kw.get("bind") if isinstance(kw, Mapping) else None
        if isinstance(bind, Engine):
            return bind
        if bind is not None and isinstance(getattr(bind, "engine", None), Engine):
            return bind.engine
        session = self._session_factory()
        try:
            bind = session.get_bind()
            if isinstance(bind, Engine):
                return bind
            if isinstance(getattr(bind, "engine", None), Engine):
                return bind.engine
        finally:
            session.close()
        raise PersistenceError("не удалось получить подключение к базе данных")

    def database_size_bytes(self) -> int:
        """Current database footprint on disk in bytes, including any `-wal` journal."""
        engine = self._resolve_engine()
        database = engine.url.database
        if database and database != ":memory:":
            db_path = Path(database)
            wal_path = Path(f"{db_path}-wal")
            total = db_path.stat().st_size if db_path.exists() else 0
            if wal_path.exists():
                total += wal_path.stat().st_size
            return total
        with engine.connect() as connection:
            page_count = int(connection.execute(text("PRAGMA page_count")).scalar() or 0)
            page_size = int(connection.execute(text("PRAGMA page_size")).scalar() or 0)
            return page_count * page_size

    def vacuum(self) -> None:
        """Checkpoint WAL (`TRUNCATE`) and run `VACUUM` outside any transaction."""
        if self._current.get() is not None:
            raise PersistenceError(
                "VACUUM нельзя выполнять внутри активной транзакции"
            )
        engine = self._resolve_engine()
        try:
            with engine.connect().execution_options(
                isolation_level="AUTOCOMMIT"
            ) as connection:
                pre_row = connection.execute(
                    text("PRAGMA wal_checkpoint(TRUNCATE)")
                ).fetchone()
                if pre_row is not None and int(pre_row[0]) != 0:
                    raise PersistenceError(
                        "база данных занята активным подключением "
                        "(например, открыт Web UI или работает воркер): "
                        "остановите активные процессы и повторите операцию"
                    )
                connection.execute(text("VACUUM"))
                post_row = connection.execute(
                    text("PRAGMA wal_checkpoint(TRUNCATE)")
                ).fetchone()
                if post_row is not None and int(post_row[0]) != 0:
                    raise PersistenceError(
                        "база данных занята активным подключением после VACUUM "
                        "(например, открыт Web UI или работает воркер): "
                        "остановите активные процессы и повторите операцию"
                    )
        except OperationalError as error:
            lowered = str(error).lower()
            if "locked" in lowered or "busy" in lowered:
                raise PersistenceError(
                    "база данных заблокирована другим процессом "
                    "(например, открыт Web UI или работает воркер): "
                    "остановите активные процессы и повторите операцию"
                ) from None
            raise

    def _active_session(self) -> Session:
        """Active transaction session in current execution context."""
        session = self._current.get()
        if session is None:
            raise PersistenceError(
                "репозиторий доступен только внутри transaction(): "
                "прикладной сценарий обязан задать транзакционную границу явно"
            )
        return session


__all__ = ["SqlAlchemyUnitOfWork"]
