"""Base application layer errors."""

from __future__ import annotations

from collections.abc import Iterable


class ApplicationError(Exception):
    """Application use case execution error.

    Base class for use case errors: invalid user commands, illegal state transitions,
    or rejected outputs from external systems. Adapters map infrastructure failures
    to subclasses of this class at their boundaries.
    """


class GlossaryFactConflictError(ApplicationError):
    """Frozen glossary snapshot contradicts chapter content-plan context facts.

    Non-retriable input conflict: both the chapter analysis content plan and the frozen
    glossary snapshot are immutable inputs to translation, so retrying LLM calls cannot
    resolve the mismatch.
    """

    def __init__(
        self,
        *,
        section_id: str | None = None,
        conflicts: Iterable[str] = (),
        message: str | None = None,
    ) -> None:
        self.section_id = section_id
        self.conflicts = tuple(conflicts)
        if message is None:
            details = "; ".join(self.conflicts) if self.conflicts else "несовместимые факты"
            chapter_label = f"главы {section_id}" if section_id else "книги"
            message = (
                f"конфликт замороженного глоссария и анализа {chapter_label}: {details}. "
                "Проверьте заметку рода в глоссарии или запустите повторный анализ книги."
            )
        super().__init__(message)
