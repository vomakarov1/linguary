"""Pinned local pronunciations (Wiktionary/Kaikki UK RP + ipa-dict US)."""
import asyncio
from dataclasses import dataclass
from functools import cache, lru_cache
import gzip
from hashlib import sha256
from importlib import resources
import json
import re
from types import MappingProxyType

from linguary.application.ports.pronunciation import SourceEntry, SourceLookupResult, _valid_ipa, valid_lookup_form
from linguary.domain.pronunciation import PronunciationEvidence, canonicalize_pronunciation_apostrophes


SNAPSHOT = '2026-10-30-kaikki-uk_ipa-dict-us'
UK_SOURCE_ID = 'wiktionary-kaikki'
UK_SOURCE_VERSION = 'wiktionary-kaikki@2026-10-30:parser-1'
UK_SOURCE_URI = 'https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz'
US_COMMIT = '972cd67dd5f96bc5660e28070cde26e3928abcd7'
US_SOURCE_ID = 'ipa-dict'
US_SOURCE_VERSION = f'ipa-dict@{US_COMMIT}:parser-1'
US_SOURCE_URI = f'https://raw.githubusercontent.com/open-dict-data/ipa-dict/{US_COMMIT}/data/en_US.txt'
SOURCE_VERSION = f'{UK_SOURCE_VERSION}+{US_SOURCE_VERSION}'

BUNDLED_VERIFIED_SOURCES: frozenset[tuple[str, str, str]] = frozenset({
    (UK_SOURCE_ID, UK_SOURCE_VERSION, 'CC-BY-SA-4.0'),
    (US_SOURCE_ID, US_SOURCE_VERSION, 'MIT'),
})


@dataclass(frozen=True, slots=True)
class _SnapshotSpec:
    filename: str
    source_id: str
    source_version: str
    license_id: str
    source_uri: str
    fmt: str
    compressed_bytes: int
    uncompressed_bytes: int
    lines: int
    compressed_sha256: str
    uncompressed_sha256: str
    attribution_label: str


_FILES: dict[str, _SnapshotSpec] = {
    'uk': _SnapshotSpec(
        filename='en_UK.tsv.gz',
        source_id=UK_SOURCE_ID,
        source_version=UK_SOURCE_VERSION,
        license_id='CC-BY-SA-4.0',
        source_uri=UK_SOURCE_URI,
        fmt='tsv3',
        compressed_bytes=873077,
        uncompressed_bytes=3479771,
        lines=130794,
        compressed_sha256='e7bdb3eeadc7e1ce221d706c6518971a3612c36f1a2d7f39fdefdbd094255276',
        uncompressed_sha256='2d678a0f9975234bcb73e1d00187159dca39f753bf77982616e04fc5ab6005a5',
        attribution_label=f'Wiktionary / Kaikki en_UK.tsv.gz (CC-BY-SA-4.0), snapshot {SNAPSHOT}',
    ),
    'us': _SnapshotSpec(
        filename='en_US.txt.gz',
        source_id=US_SOURCE_ID,
        source_version=US_SOURCE_VERSION,
        license_id='MIT',
        source_uri=US_SOURCE_URI,
        fmt='tsv2',
        compressed_bytes=872334,
        uncompressed_bytes=3180267,
        lines=125927,
        compressed_sha256='b60748aaaa0ac74b4a8c9c2640a8e31498cc82f8f6f77fb251a82a530ac8eb06',
        uncompressed_sha256='2af6f154a5c363275f052d1f85acedef38ed185ca9745aa4314be77f6b70de67',
        attribution_label=f'ipa-dict en_US.txt.gz (MIT), snapshot {US_COMMIT}',
    ),
}
_VALID_FLAGS: frozenset[str] = frozenset({'', 'P', 'P_HOMO'})


class DisabledPronunciationSource:
    configured = False

    async def lookup(self, form, variant):
        return SourceLookupResult.unavailable('source_disabled')


def _read_resource(filename):
    return resources.files('linguary.adapters.pronunciation').joinpath('data', SNAPSHOT, filename).read_bytes()


def _parse_pronunciations(field):
    wrappers = tuple(re.finditer(r'/([^/]*)/', field))
    if not wrappers or field[:wrappers[0].start()].strip() or field[wrappers[-1].end():].strip():
        return ()
    previous = wrappers[0]
    for wrapper in wrappers[1:]:
        if field[previous.end():wrapper.start()].strip() != ',':
            return ()
        previous = wrapper
    alternatives = tuple(part.strip() for wrapper in wrappers for part in wrapper[1].split(','))
    if any(not _valid_ipa(part) or any(char.isspace() or char in '()|/' for char in part)
           for part in alternatives):
        return ()
    return tuple(dict.fromkeys(alternatives))


def _parse_rows(text, variant):
    rows, invalid = {}, set()
    for number, line in enumerate(text.splitlines(), 1):
        if line.count('\t') != 1:
            raise ValueError('invalid snapshot row')
        form, field = line.split('\t')
        if not form or not field:
            raise ValueError('empty snapshot row')
        if not valid_lookup_form(form):
            continue
        alternatives = _parse_pronunciations(field)
        if not alternatives:
            invalid.add(form)
        items = rows.setdefault(form, {})
        for ipa in alternatives:
            items.setdefault(ipa, number)
    return MappingProxyType({form: () if form in invalid else tuple(items.items())
                             for form, items in rows.items()})


def _parse_flagged_rows(text, variant):
    rows, flags, invalid = {}, {}, set()
    for number, line in enumerate(text.splitlines(), 1):
        if line.count('\t') != 2:
            raise ValueError('invalid snapshot row')
        form, field, flag = line.split('\t')
        if not form or not field or flag not in _VALID_FLAGS:
            raise ValueError('invalid snapshot row')
        if not valid_lookup_form(form):
            continue
        alternatives = _parse_pronunciations(field)
        if not alternatives:
            invalid.add(form)
        previous_flag = flags.get(form)
        if previous_flag is not None and previous_flag != flag:
            invalid.add(form)
        else:
            flags[form] = flag
        items = rows.setdefault(form, {})
        for ipa in alternatives:
            items.setdefault(ipa, number)
    index = MappingProxyType({form: () if form in invalid else tuple(items.items())
                              for form, items in rows.items()})
    flag_map = MappingProxyType({form: '' if form in invalid else flags[form] for form in rows})
    return index, flag_map


_LOADED_INDICES: dict[str, tuple[MappingProxyType, MappingProxyType]] = {}


def _verify_manifest_record(manifest, variant: str, spec: _SnapshotSpec) -> None:
    if (not isinstance(manifest, dict)
            or manifest.get('schema_version') != 2
            or manifest.get('snapshot') != SNAPSHOT
            or manifest.get('parser_version') != 2
            or manifest.get('source_version') != SOURCE_VERSION
            or not isinstance(manifest.get('files'), dict)):
        raise ValueError('invalid snapshot manifest')
    record = manifest['files'].get(spec.filename)
    if not isinstance(record, dict):
        raise ValueError('invalid snapshot manifest')
    expected_fields = {
        'variant': variant,
        'source_id': spec.source_id,
        'source_version': spec.source_version,
        'license_id': spec.license_id,
        'source_uri': spec.source_uri,
        'compression': 'gzip',
        'format': spec.fmt,
        'bytes': spec.compressed_bytes,
        'uncompressed_bytes': spec.uncompressed_bytes,
        'lines': spec.lines,
        'sha256': spec.compressed_sha256,
        'uncompressed_sha256': spec.uncompressed_sha256,
    }
    if any(record.get(key) != value for key, value in expected_fields.items()):
        raise ValueError('invalid snapshot manifest')


@cache
def _load_index(variant):
    spec = _FILES[variant]
    manifest = json.loads(_read_resource('manifest.json'))
    _verify_manifest_record(manifest, variant, spec)
    compressed = _read_resource(spec.filename)
    if len(compressed) != spec.compressed_bytes or sha256(compressed).hexdigest() != spec.compressed_sha256:
        raise ValueError('invalid snapshot checksum')
    raw = gzip.decompress(compressed)
    if len(raw) != spec.uncompressed_bytes or sha256(raw).hexdigest() != spec.uncompressed_sha256:
        raise ValueError('invalid snapshot checksum')
    text = raw.decode('utf-8')
    if len(text.splitlines()) != spec.lines:
        raise ValueError('invalid snapshot length')
    if spec.fmt == 'tsv3':
        loaded = _parse_flagged_rows(text, variant)
    else:
        loaded = (_parse_rows(text, variant), MappingProxyType({}))
    _LOADED_INDICES[variant] = loaded
    return loaded


@lru_cache(maxsize=1)
def known_english_words() -> frozenset[str]:
    """Cached casefolded union of forms from bundled `en_UK.tsv.gz` and `en_US.txt.gz`."""
    words: set[str] = set()
    for spec in _FILES.values():
        text = gzip.decompress(_read_resource(spec.filename)).decode('utf-8')
        for line in text.splitlines():
            form, separator, _ = line.partition('\t')
            if separator and valid_lookup_form(form):
                words.add(canonicalize_pronunciation_apostrophes(form).casefold())
    return frozenset(words)


class IpaDictPronunciationSource:
    configured = True

    async def lookup(self, form, variant):
        if variant not in _FILES or not valid_lookup_form(form):
            return SourceLookupResult.missing()
        if _load_index.cache_info().currsize == 0:
            _LOADED_INDICES.clear()
        loaded = _LOADED_INDICES.get(variant)
        if loaded is None:
            try:
                loaded = await asyncio.to_thread(_load_index, variant)
            except (OSError, ValueError, TypeError, KeyError, UnicodeError, EOFError):
                return SourceLookupResult.unavailable('source_unavailable')
            _LOADED_INDICES[variant] = loaded
        index, flag_map = loaded
        lookup_form = form
        pronunciations = index.get(lookup_form)
        if pronunciations is None:
            canonical_form = canonicalize_pronunciation_apostrophes(form)
            if canonical_form != form:
                lookup_form = canonical_form
                pronunciations = index.get(lookup_form)
        if not pronunciations:
            return SourceLookupResult.missing()
        spec = _FILES[variant]
        flag = flag_map.get(lookup_form, '')
        is_proper = flag in {'P', 'P_HOMO'}
        requires_mid_sentence = flag == 'P_HOMO'
        part_of_speech = 'proper_noun' if is_proper else None
        entries = tuple(
            SourceEntry(
                lookup_form,
                ipa,
                variant,
                None,
                None,
                PronunciationEvidence(
                    source_id=spec.source_id,
                    source_version=spec.source_version,
                    entry_id=f'{SNAPSHOT}:{spec.filename}:{number}:{lookup_form}:{sha256(ipa.encode()).hexdigest()[:16]}',
                    sense_id=None,
                    part_of_speech=part_of_speech,
                    dictionary_form=lookup_form,
                    dictionary_ipa=ipa,
                    attribution=spec.attribution_label,
                    kind='lexicon_form',
                    license_id=spec.license_id,
                    source_uri=spec.source_uri,
                ),
                proper_name_confirmed=is_proper,
                proper_name_requires_mid_sentence=requires_mid_sentence,
            )
            for ipa, number in pronunciations
        )
        return SourceLookupResult.found(entries)
