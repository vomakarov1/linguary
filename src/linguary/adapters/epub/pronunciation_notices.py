"""Offline notices for the pinned pronunciation data shipped with the application."""

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib import resources
import json
import re

from linguary.adapters.pronunciation.source import BUNDLED_VERIFIED_SOURCES, SNAPSHOT, SOURCE_VERSION
from linguary.application.ports.epub import EpubWriteRequest
from linguary.application.pronunciation_projection import project_pronunciations
from linguary.domain.document import DocumentSection, SectionRole
from linguary.domain.pronunciation import GLOSSARY_PRONUNCIATION_SOURCE_ID


_NOTICE_HASHES = {
    'NOTICE.md': '571f21f089f80dae8f52fc094aa7c1c243f82d99bcd12cbddc6ccd9e7e934837',
    'LICENSES.txt': 'a35bc160da1df57dd79594315bdc9c54ce5bccc264037a55118891c5fa32a5bc',
}

_GLOSSARY_PRONUNCIATION_NOTICE = (
    '# Утверждённый глоссарий книги\n\n'
    'Часть транскрипций в этой книге (источник `book-glossary` в файле метаданных) '
    'задана и утверждена пользователем в глоссарии книги (например, для вымышленных '
    'имён и реалий). Они проверены по знакам ключа к транскрипции '
    'и не заимствованы из внешних словарных наборов.'
)


IPA_KEY_LINK_LABEL = 'Ключ к знакам'

_EPUB_NOTICE_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r'Полные\s+применимые\s+тексты\s+и\s+авторские\s+уведомления\s+находятся\s+'
            r'в\s+`LICENSES\.txt`\s+рядом\s+с\s+этим\s+файлом\.'
        ),
        'Полные применимые тексты лицензий и авторские уведомления приведены ниже на '
        'этой странице.',
    ),
    (
        re.compile(r'приведённые\s+в\s+`LICENSES\.txt`\.'),
        'приведённые ниже в этом разделе.',
    ),
)


def format_epub_pronunciation_notices(raw_text: str) -> str:
    """Adapt bundled pronunciation notices for the self-contained EPUB sources page."""
    text = raw_text
    for pattern, replacement in _EPUB_NOTICE_REWRITES:
        text = pattern.sub(replacement, text)
    return text


def sources_ipa_key_href(href: str | None) -> str | None:
    """Address of the IPA key page, or none when that page is not in the book.

    A blank value and an external address are not a link.
    """
    if not isinstance(href, str):
        return None
    candidate = href.strip()
    if not candidate or _external_href(candidate):
        return None
    return candidate


def _external_href(href: str) -> bool:
    scheme, separator, _ = href.partition(':')
    return bool(separator) and scheme.isalpha()


def load_pronunciation_source_notices() -> str:
    """Return only the known snapshot's complete, verified notices."""
    directory = resources.files('linguary.adapters.pronunciation').joinpath('data', SNAPSHOT)
    texts = []
    for name, digest in _NOTICE_HASHES.items():
        content = directory.joinpath(name).read_bytes()
        if sha256(content).hexdigest() != digest:
            raise ValueError('invalid pronunciation source notices')
        texts.append(content.decode('utf-8'))
    return (
        f'Источники транскрипций: Wiktionary (Kaikki) / ipa-dict\nВерсия: {SOURCE_VERSION}\n\n'
        + '\n\n'.join(texts)
    )


@dataclass(frozen=True, slots=True)
class PronunciationNoticeBundle:
    text: str
    entries: tuple[dict[str, str | None], ...]

    def provenance_json(self) -> bytes:
        sources: list[dict[str, str | None]] = []
        source_indices: dict[tuple[str | None, str | None, str | None, str | None], int] = {}
        compact_entries: list[dict[str, str | int | None]] = []
        for entry in self.entries:
            source_key = (
                entry.get('source_id'),
                entry.get('source_version'),
                entry.get('license_id'),
                entry.get('source_uri'),
            )
            source_idx = source_indices.get(source_key)
            if source_idx is None:
                source_idx = len(sources)
                source_indices[source_key] = source_idx
                sources.append({
                    'source_id': source_key[0],
                    'source_version': source_key[1],
                    'license_id': source_key[2],
                    'source_uri': source_key[3],
                })
            compact_entries.append({
                'form': entry.get('form'),
                'ipa': entry.get('ipa'),
                'display_ipa': entry.get('display_ipa'),
                'variant': entry.get('variant'),
                'entry_id': entry.get('entry_id'),
                'source_idx': source_idx,
            })
        return json.dumps(
            {'schema_version': 2, 'sources': sources, 'entries': compact_entries},
            ensure_ascii=False,
            separators=(',', ':'),
        ).encode('utf-8')


def _default_exported_sections(request: EpubWriteRequest) -> tuple[DocumentSection, ...]:
    section_role = getattr(request.document, 'section_role', None)
    if section_role is None:
        return request.document.ordered_sections
    return tuple(
        section
        for section in request.document.ordered_sections
        if section_role(section) not in {SectionRole.PROMO_INSERT, SectionRole.PREVIEW_EXCERPT}
    )


def _layout_visible_ipa_by_block(
    request: EpubWriteRequest,
    sections: Sequence[DocumentSection],
) -> dict[str, set[tuple[str, str | None]]]:
    """Return `block_id -> {(display_ipa, variant)}` for blocks projected in `request.layout`."""
    layout = request.layout
    if layout is None:
        return {}
    visible: dict[str, set[tuple[str, str | None]]] = {}
    for section in sections:
        chapter = layout.chapters.get(section.id)
        if chapter is None:
            continue
        for block_id, units in chapter.units.items():
            visible[block_id] = {
                (numbered.note.ipa, numbered.note.variant)
                for unit in units
                for numbered in unit.notes
                if numbered.note.ipa
            }
    return visible


def pronunciation_notice_bundle(
    request: EpubWriteRequest,
    *,
    sections: Sequence[DocumentSection] | None = None,
) -> PronunciationNoticeBundle | None:
    """Include provenance only for the accepted occurrences shown in exported sections."""
    selected = tuple(sections) if sections is not None else _default_exported_sections(request)
    blocks = tuple(block for section in selected for block in section.ordered_blocks)
    visible_display = {
        (item.block_id, item.start, item.end, item.quote, item.variant,
         item.source_ref, item.source_label): item.ipa
        for item in project_pronunciations(blocks, request.block_results)
    }
    layout_visible = _layout_visible_ipa_by_block(request, selected)
    entries: dict[tuple[str, str], dict[str, str | None]] = {}
    has_lexicon = False
    has_glossary = False
    for block in blocks:
        result = request.block_results.get(block.id)
        if result is None or result.block_id != block.id:
            continue
        block_layout_ipa = layout_visible.get(block.id)
        for item in result.pronunciation_assistances:
            evidence = item.evidence
            key = (item.anchor.block_id, item.anchor.start, item.anchor.end, item.anchor.quote,
                   item.variant, evidence.entry_id, evidence.attribution)
            display_ipa = visible_display.get(key)
            if (
                evidence.kind not in ('lexicon_form', 'glossary_approved')
                or item.anchor.block_id != block.id
                or display_ipa is None
            ):
                continue
            if block_layout_ipa is not None and (display_ipa, item.variant) not in block_layout_ipa:
                continue
            if evidence.kind == 'lexicon_form':
                if (evidence.source_id, evidence.source_version, evidence.license_id) not in BUNDLED_VERIFIED_SOURCES:
                    raise ValueError('pronunciation source notices are unavailable')
                has_lexicon = True
            else:
                if evidence.source_id != GLOSSARY_PRONUNCIATION_SOURCE_ID:
                    raise ValueError('pronunciation source notices are unavailable')
                has_glossary = True
            entry: dict[str, str | None] = dict(
                form=item.form,
                ipa=item.ipa,
                display_ipa=display_ipa,
                variant=item.variant,
                source_id=evidence.source_id,
                source_version=evidence.source_version,
                license_id=evidence.license_id,
                entry_id=evidence.entry_id,
                source_uri=evidence.source_uri,
            )
            entries.setdefault((evidence.source_version, evidence.entry_id), entry)
    if not entries:
        return None
    parts: list[str] = []
    if has_glossary:
        parts.append(_GLOSSARY_PRONUNCIATION_NOTICE)
    if has_lexicon:
        parts.append(format_epub_pronunciation_notices(load_pronunciation_source_notices()))
    return PronunciationNoticeBundle('\n\n'.join(parts), tuple(entries.values()))
