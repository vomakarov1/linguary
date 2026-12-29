"""Use case for embedding generated illustrations into an exported EPUB.

Loads the book's `CanonicalDocument` through `UnitOfWork.read_transaction()`, projects its
sections and ordered blocks into a clean mapping, and delegates container rewriting and
image optimization to the `EpubIllustrationEmbedder` port. Stays completely agnostic of
SQLite, EPUB XML, Pillow, and filesystem paths (ADR § 3).
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass

from linguary.application.errors import ApplicationError
from linguary.application.ports.epub import (
    EmbedIllustrationsRequest,
    EmbedIllustrationsResult,
    EpubIllustrationEmbedder,
    illustration_sections_from_document,
)
from linguary.application.ports.persistence import UnitOfWork


class EmbedIllustrationsError(ApplicationError):
    """Illustrations cannot be embedded for the requested book."""


class EmbedIllustrationsBookNotFoundError(EmbedIllustrationsError):
    """Requested book does not exist in storage."""


@dataclass(frozen=True, slots=True)
class EmbedIllustrationsCommand:
    """Command to embed generated illustrations from a manifest into a book's EPUB."""

    book_id: str
    epub_path: str
    manifest_path: str
    output_path: str | None = None
    allowed_root: str | None = None
    style: str | None = None
    max_image_bytes: int | None = None
    max_image_dimension: int | None = None
    jpeg_quality: int | None = None
    optimize_images: bool = True

    def __post_init__(self) -> None:
        if not self.book_id.strip():
            raise EmbedIllustrationsError("идентификатор книги пуст")
        if not self.epub_path.strip():
            raise EmbedIllustrationsError("путь к входному EPUB-файлу пуст")
        if not self.manifest_path.strip():
            raise EmbedIllustrationsError("путь к манифесту иллюстраций пуст")
        if self.output_path is not None and not self.output_path.strip():
            raise EmbedIllustrationsError("путь к итоговому EPUB-файлу пуст")
        if self.allowed_root is not None and not self.allowed_root.strip():
            raise EmbedIllustrationsError("путь к разрешённому каталогу изображений пуст")


def _read_transaction(unit_of_work: UnitOfWork) -> AbstractContextManager[UnitOfWork]:
    return getattr(unit_of_work, "read_transaction", unit_of_work.transaction)()


class EmbedIllustrations:
    """Loads canonical sections/blocks for a book and embeds illustrations into an EPUB."""

    def __init__(
        self,
        *,
        unit_of_work: UnitOfWork,
        embedder: EpubIllustrationEmbedder,
    ) -> None:
        self._unit_of_work = unit_of_work
        self._embedder = embedder

    def __call__(self, command: EmbedIllustrationsCommand) -> EmbedIllustrationsResult:
        """Embed illustrations using the book's canonical document section/block mapping."""
        with _read_transaction(self._unit_of_work) as transaction:
            book = transaction.books.get(command.book_id)
            if book is None:
                raise EmbedIllustrationsBookNotFoundError(
                    f"книга {command.book_id} не найдена"
                )
            document = transaction.documents.get(command.book_id)
            if document is None or not document.sections:
                raise EmbedIllustrationsError(
                    f"документ книги {command.book_id} не импортирован или не содержит разделов"
                )
            sections = illustration_sections_from_document(document)

        return self._embedder.embed(
            EmbedIllustrationsRequest(
                epub_path=command.epub_path,
                manifest_path=command.manifest_path,
                sections=sections,
                output_path=command.output_path,
                allowed_root=command.allowed_root,
                style=command.style,
                max_image_bytes=command.max_image_bytes,
                max_image_dimension=command.max_image_dimension,
                jpeg_quality=command.jpeg_quality,
                optimize_images=command.optimize_images,
            )
        )


__all__ = [
    "EmbedIllustrations",
    "EmbedIllustrationsBookNotFoundError",
    "EmbedIllustrationsCommand",
    "EmbedIllustrationsError",
    "EmbedIllustrationsResult",
]
