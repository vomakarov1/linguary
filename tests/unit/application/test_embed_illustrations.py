"""Unit tests for `EmbedIllustrations` use case (`application/use_cases/embed_illustrations.py`)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

import pytest

from linguary.application.ports.epub import (
    EmbeddedIllustration,
    EmbedIllustrationsRequest,
    EmbedIllustrationsResult,
    EpubIllustrationEmbedError,
    IllustrationBlockMapping,
    IllustrationSectionMapping,
)
from linguary.application.ports.persistence import BookRecord
from linguary.application.use_cases.embed_illustrations import (
    EmbedIllustrations,
    EmbedIllustrationsBookNotFoundError,
    EmbedIllustrationsCommand,
    EmbedIllustrationsError,
)
from linguary.domain import (
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    SourceReference,
    SupportStatus,
)


class _FakeBooksRepo:
    def __init__(self, books: dict[str, BookRecord]) -> None:
        self._books = books

    def get(self, book_id: str) -> BookRecord | None:
        return self._books.get(book_id)


class _FakeDocumentsRepo:
    def __init__(self, documents: dict[str, CanonicalDocument]) -> None:
        self._documents = documents

    def get(self, book_id: str) -> CanonicalDocument | None:
        return self._documents.get(book_id)


class _FakeReadUnitOfWork:
    def __init__(
        self,
        *,
        books: dict[str, BookRecord],
        documents: dict[str, CanonicalDocument],
        expose_read_transaction: bool = True,
    ) -> None:
        self.books = _FakeBooksRepo(books)
        self.documents = _FakeDocumentsRepo(documents)
        self.in_transaction = False
        self.read_tx_calls = 0
        self.write_tx_calls = 0
        if expose_read_transaction:
            self.read_transaction = self._read_transaction

    @contextmanager
    def _read_transaction(self) -> Iterator[_FakeReadUnitOfWork]:
        self.read_tx_calls += 1
        self.in_transaction = True
        try:
            yield self
        finally:
            self.in_transaction = False

    @contextmanager
    def transaction(self) -> Iterator[_FakeReadUnitOfWork]:
        self.write_tx_calls += 1
        self.in_transaction = True
        try:
            yield self
        finally:
            self.in_transaction = False


class _RecordingEmbedder:
    def __init__(self, uow: _FakeReadUnitOfWork, result: EmbedIllustrationsResult) -> None:
        self._uow = uow
        self._result = result
        self.requests: list[EmbedIllustrationsRequest] = []
        self.uow_was_in_tx_during_embed: list[bool] = []

    def embed(self, request: EmbedIllustrationsRequest) -> EmbedIllustrationsResult:
        self.requests.append(request)
        self.uow_was_in_tx_during_embed.append(self._uow.in_transaction)
        return self._result


def _book_record(book_id: str) -> BookRecord:
    return BookRecord(
        id=book_id,
        metadata=BookMetadata(title="Sample Book"),
        source_language="en",
        target_language="ru",
        status=BookStatus.COMPLETED,
        source_epub_path="/tmp/source.epub",
        created_at=datetime(2026, 12, 29, tzinfo=UTC),
    )


def _sample_document(book_id: str) -> CanonicalDocument:
    sec1 = DocumentSection(
        id="sec-2",
        document_id=book_id,
        title="Chapter 2",
        order=1,
        source_resource_path="Text/ch2.xhtml",
        blocks=(
            DocumentBlock(
                id="blk-2b",
                section_id="sec-2",
                type=BlockType.PARAGRAPH,
                order=1,
                text="Second block in ch2.",
                source_reference=SourceReference("Text/ch2.xhtml", "p[1]"),
                support_status=SupportStatus.SUPPORTED,
            ),
            DocumentBlock(
                id="blk-2a",
                section_id="sec-2",
                type=BlockType.HEADING,
                order=0,
                text="Chapter Two",
                source_reference=SourceReference("Text/ch2.xhtml", "h1[0]"),
                support_status=SupportStatus.SUPPORTED,
            ),
        ),
    )
    sec0 = DocumentSection(
        id="sec-1",
        document_id=book_id,
        title="Chapter 1",
        order=0,
        source_resource_path="Text/ch1.xhtml",
        blocks=(
            DocumentBlock(
                id="blk-1a",
                section_id="sec-1",
                type=BlockType.PARAGRAPH,
                order=0,
                text="Opening line.",
                source_reference=SourceReference("Text/ch1.xhtml", "p[0]"),
                support_status=SupportStatus.SUPPORTED,
            ),
        ),
    )
    return CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Sample Book"),
        source_language="en",
        target_language="ru",
        sections=(sec1, sec0),
    )


def _sample_result() -> EmbedIllustrationsResult:
    return EmbedIllustrationsResult(
        epub_path="/tmp/out.epub",
        style="ink_watercolor",
        images_embedded=1,
        original_image_bytes=2048,
        embedded_image_bytes=512,
        embedded=(
            EmbeddedIllustration(
                moment_id="m1",
                section_id="sec-1",
                chapter_zip_path="OEBPS/Text/ch1.xhtml",
                image_zip_path="OEBPS/images/m1.jpg",
                manifest_id="lg-ill-m1",
                media_type="image/jpeg",
                match_strategy="exact",
                optimization_backend="pil",
                original_bytes=2048,
                embedded_bytes=512,
                width=850,
                height=638,
            ),
        ),
        failed_embeds=(),
        optimization_warnings=(),
        css_updated=True,
    )


def test_embed_illustrations_uses_read_transaction_closes_before_io_and_projects_sections() -> None:
    book_id = "book-1"
    uow = _FakeReadUnitOfWork(
        books={book_id: _book_record(book_id)},
        documents={book_id: _sample_document(book_id)},
    )
    expected = _sample_result()
    embedder = _RecordingEmbedder(uow, expected)
    use_case = EmbedIllustrations(unit_of_work=uow, embedder=embedder)  # type: ignore[arg-type]

    result = use_case(
        EmbedIllustrationsCommand(
            book_id=book_id,
            epub_path="/tmp/in.epub",
            manifest_path="/tmp/manifest.json",
            output_path="/tmp/out.epub",
            allowed_root="/tmp/illustrations",
            style="ink_watercolor",
            max_image_bytes=1024 * 1024,
            max_image_dimension=850,
            jpeg_quality=72,
            optimize_images=False,
        )
    )

    assert result == expected
    assert uow.read_tx_calls == 1
    assert uow.write_tx_calls == 0
    assert embedder.uow_was_in_tx_during_embed == [False]
    assert len(embedder.requests) == 1

    req = embedder.requests[0]
    assert req.epub_path == "/tmp/in.epub"
    assert req.manifest_path == "/tmp/manifest.json"
    assert req.output_path == "/tmp/out.epub"
    assert req.allowed_root == "/tmp/illustrations"
    assert req.style == "ink_watercolor"
    assert req.max_image_bytes == 1024 * 1024
    assert req.max_image_dimension == 850
    assert req.jpeg_quality == 72
    assert req.optimize_images is False
    assert list(req.sections) == ["sec-1", "sec-2"]
    assert req.sections["sec-2"] == IllustrationSectionMapping(
        section_id="sec-2",
        source_resource_path="Text/ch2.xhtml",
        blocks=(
            IllustrationBlockMapping(
                id="blk-2a",
                type="Heading",
                order=0,
                text="Chapter Two",
            ),
            IllustrationBlockMapping(
                id="blk-2b",
                type="Paragraph",
                order=1,
                text="Second block in ch2.",
            ),
        ),
    )


def test_embed_illustrations_falls_back_to_transaction_when_uow_has_no_read_transaction() -> None:
    book_id = "book-1"
    uow = _FakeReadUnitOfWork(
        books={book_id: _book_record(book_id)},
        documents={book_id: _sample_document(book_id)},
        expose_read_transaction=False,
    )
    embedder = _RecordingEmbedder(uow, _sample_result())
    use_case = EmbedIllustrations(unit_of_work=uow, embedder=embedder)  # type: ignore[arg-type]

    use_case(
        EmbedIllustrationsCommand(
            book_id=book_id,
            epub_path="/tmp/in.epub",
            manifest_path="/tmp/manifest.json",
        )
    )

    assert uow.read_tx_calls == 0
    assert uow.write_tx_calls == 1
    assert embedder.uow_was_in_tx_during_embed == [False]


def test_embed_illustrations_rejects_missing_book_and_unimported_document() -> None:
    book_id = "book-1"
    empty_doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Empty"),
        source_language="en",
        target_language="ru",
        sections=(),
    )

    # 1. Missing book
    uow_missing = _FakeReadUnitOfWork(books={}, documents={})
    embedder_missing = _RecordingEmbedder(uow_missing, _sample_result())
    with pytest.raises(EmbedIllustrationsBookNotFoundError):
        EmbedIllustrations(unit_of_work=uow_missing, embedder=embedder_missing)(  # type: ignore[arg-type]
            EmbedIllustrationsCommand(
                book_id=book_id,
                epub_path="/tmp/in.epub",
                manifest_path="/tmp/manifest.json",
            )
        )
    assert embedder_missing.requests == []

    # 2. Book exists, document absent
    uow_no_doc = _FakeReadUnitOfWork(books={book_id: _book_record(book_id)}, documents={})
    embedder_no_doc = _RecordingEmbedder(uow_no_doc, _sample_result())
    with pytest.raises(EmbedIllustrationsError):
        EmbedIllustrations(unit_of_work=uow_no_doc, embedder=embedder_no_doc)(  # type: ignore[arg-type]
            EmbedIllustrationsCommand(
                book_id=book_id,
                epub_path="/tmp/in.epub",
                manifest_path="/tmp/manifest.json",
            )
        )
    assert embedder_no_doc.requests == []

    # 3. Book exists, document has zero sections
    uow_empty = _FakeReadUnitOfWork(
        books={book_id: _book_record(book_id)},
        documents={book_id: empty_doc},
    )
    embedder_empty = _RecordingEmbedder(uow_empty, _sample_result())
    with pytest.raises(EmbedIllustrationsError):
        EmbedIllustrations(unit_of_work=uow_empty, embedder=embedder_empty)(  # type: ignore[arg-type]
            EmbedIllustrationsCommand(
                book_id=book_id,
                epub_path="/tmp/in.epub",
                manifest_path="/tmp/manifest.json",
            )
        )
    assert embedder_empty.requests == []


def test_embed_illustrations_command_and_request_reject_empty_paths() -> None:
    with pytest.raises(EmbedIllustrationsError):
        EmbedIllustrationsCommand(book_id="  ", epub_path="/a.epub", manifest_path="/m.json")
    with pytest.raises(EmbedIllustrationsError):
        EmbedIllustrationsCommand(book_id="b1", epub_path=" ", manifest_path="/m.json")
    with pytest.raises(EmbedIllustrationsError):
        EmbedIllustrationsCommand(book_id="b1", epub_path="/a.epub", manifest_path="")
    with pytest.raises(EmbedIllustrationsError):
        EmbedIllustrationsCommand(
            book_id="b1", epub_path="/a.epub", manifest_path="/m.json", output_path="  "
        )
    with pytest.raises(EmbedIllustrationsError):
        EmbedIllustrationsCommand(
            book_id="b1", epub_path="/a.epub", manifest_path="/m.json", allowed_root=""
        )

    with pytest.raises(EpubIllustrationEmbedError):
        EmbedIllustrationsRequest(epub_path="", manifest_path="/m.json", sections={})
    with pytest.raises(EpubIllustrationEmbedError):
        EmbedIllustrationsRequest(epub_path="/a.epub", manifest_path="  ", sections={})
    with pytest.raises(EpubIllustrationEmbedError):
        EmbedIllustrationsRequest(
            epub_path="/a.epub", manifest_path="/m.json", sections={}, output_path=""
        )
    with pytest.raises(EpubIllustrationEmbedError):
        EmbedIllustrationsRequest(
            epub_path="/a.epub", manifest_path="/m.json", sections={}, allowed_root=" "
        )
