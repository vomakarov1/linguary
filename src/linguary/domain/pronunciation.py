"""Accepted pronunciation of one exact occurrence and its durable evidence."""
import re
from dataclasses import dataclass
from typing import Literal

from linguary.domain.content_plan import SourceAnchor
from linguary.domain.errors import DomainError
from linguary.domain.pronunciation_normalize import validate_learner_ipa


GLOSSARY_PRONUNCIATION_SOURCE_ID = 'book-glossary'
GLOSSARY_PRONUNCIATION_SOURCE_VERSION = 'book-glossary:v1'
GLOSSARY_PRONUNCIATION_ATTRIBUTION = 'Утверждённый глоссарий книги'
GLOSSARY_PRONUNCIATION_ENTRY_PREFIX = 'glossary:'
APPROVED_TERM_HINT_PREFIX = 'ph-approved-term-'
_APPROVED_TERM_HINT_ID_RE = re.compile(re.escape(APPROVED_TERM_HINT_PREFIX) + r'[0-9a-f]{64}')
_GLOSSARY_SOURCE_VERSION_RE = re.compile(r'book-glossary:v[1-9][0-9]*')


_APOSTROPHE_TABLE = str.maketrans({'’': "'", '‘': "'", 'ʼ': "'"})


def canonicalize_pronunciation_apostrophes(text: str) -> str:
    return text.translate(_APOSTROPHE_TABLE)


def canonical_pronunciation_form(text: str) -> str:
    return canonicalize_pronunciation_apostrophes(text).casefold()


@dataclass(frozen=True, slots=True)
class PronunciationEvidence:
    source_id: str
    source_version: str
    entry_id: str
    sense_id: str | None
    part_of_speech: str | None
    dictionary_form: str
    dictionary_ipa: str
    attribution: str
    rule_id: str | None = None
    rule_version: str | None = None
    kind: Literal['dictionary_sense', 'lexicon_form', 'glossary_approved'] = 'dictionary_sense'
    license_id: str | None = None
    source_uri: str | None = None

    def __post_init__(self) -> None:
        for name in ('source_id', 'source_version', 'entry_id',
                     'dictionary_form', 'dictionary_ipa', 'attribution'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise DomainError('неполное свидетельство произношения')
        if self.kind not in ('dictionary_sense', 'lexicon_form', 'glossary_approved'):
            raise DomainError('неизвестный вид свидетельства произношения')
        if any(value is not None and (not isinstance(value, str) or not value.strip())
               for value in (self.license_id, self.source_uri)):
            raise DomainError('некорректные сведения об источнике произношения')
        if self.kind == 'lexicon_form':
            if (self.sense_id is not None
                    or self.rule_id is not None or self.rule_version is not None
                    or not self._has_pinned_lexicon_source()):
                raise DomainError('некорректное свидетельство точной формы лексикона')
            if self.part_of_speech is not None and (
                    self.source_id != 'wiktionary-kaikki'
                    or self.part_of_speech != 'proper_noun'):
                raise DomainError('некорректное свидетельство точной формы лексикона')
        elif self.kind == 'glossary_approved':
            if (self.source_id != GLOSSARY_PRONUNCIATION_SOURCE_ID
                    or _GLOSSARY_SOURCE_VERSION_RE.fullmatch(self.source_version) is None
                    or not self.entry_id.startswith(GLOSSARY_PRONUNCIATION_ENTRY_PREFIX)
                    or not self.entry_id[len(GLOSSARY_PRONUNCIATION_ENTRY_PREFIX):].strip()
                    or self.sense_id is not None
                    or self.part_of_speech is not None
                    or self.rule_id is not None or self.rule_version is not None
                    or self.license_id is not None or self.source_uri is not None):
                raise DomainError('некорректное свидетельство утверждённого глоссария')
        elif any(not isinstance(value, str) or not value.strip()
                 for value in (self.sense_id, self.part_of_speech)):
            raise DomainError('неполное свидетельство произношения')
        if (self.rule_id is None) != (self.rule_version is None):
            raise DomainError('правило словоформы требует идентификатора и версии')
        if self.rule_id is not None and any(not isinstance(value, str) or not value.strip()
                                            for value in (self.rule_id, self.rule_version)):
            raise DomainError('некорректное правило словоформы')

    def _has_pinned_lexicon_source(self) -> bool:
        if self.source_id == 'wiktionary-kaikki':
            version = re.fullmatch(
                r'wiktionary-kaikki@(\d{4}-\d{2}-\d{2}):parser-[1-9][0-9]*',
                self.source_version,
            )
            return (
                version is not None
                and self.license_id == 'CC-BY-SA-4.0'
                and self.source_uri == 'https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz'
            )
        version = re.fullmatch(r'ipa-dict@([a-f0-9]{40}):parser-[1-9][0-9]*', self.source_version)
        if self.source_id != 'ipa-dict' or version is None:
            return False
        snapshot = version[1]
        for filename, license_id in (('en_UK.txt', 'GPL-3.0'), ('en_US.txt', 'MIT')):
            uri = f'https://raw.githubusercontent.com/open-dict-data/ipa-dict/{snapshot}/data/{filename}'
            if self.license_id == license_id and self.source_uri == uri:
                return True
        return False

    @property
    def lexicon_variant(self) -> Literal['uk', 'us'] | None:
        if self.kind != 'lexicon_form' or self.source_uri is None:
            return None
        if self.source_id == 'wiktionary-kaikki':
            return 'uk'
        return 'uk' if self.source_uri.endswith('/data/en_UK.txt') else 'us'


@dataclass(frozen=True, slots=True)
class PronunciationAssistance:
    anchor: SourceAnchor
    form: str
    ipa: str
    variant: Literal['uk', 'us']
    hint_id: str
    evidence: PronunciationEvidence
    gloss: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.anchor, SourceAnchor) or not isinstance(self.evidence, PronunciationEvidence):
            raise DomainError('произношение требует привязки и свидетельства')
        if any(not isinstance(value, str) or not value.strip() for value in (self.form, self.ipa, self.hint_id)):
            raise DomainError('неполная помощь произношения')
        if self.gloss is not None and (not isinstance(self.gloss, str) or not self.gloss.strip()):
            raise DomainError('некорректный перевод произношения')
        if (self.variant not in {'uk', 'us'}
                or canonical_pronunciation_form(self.form) != canonical_pronunciation_form(self.anchor.quote)):
            raise DomainError('произношение не соответствует варианту или фактической форме')
        if self.evidence.kind == 'lexicon_form' and self.variant != self.evidence.lexicon_variant:
            raise DomainError('вариант произношения не соответствует источнику лексикона')
        if self.evidence.kind == 'glossary_approved':
            validate_learner_ipa(self.ipa, variant=self.variant)
        ordinary_term_case = (
            self.evidence.kind == "lexicon_form" and self.evidence.part_of_speech is None
            and self.evidence.dictionary_form == self.form.casefold() and self.form == self.anchor.quote
            and _APPROVED_TERM_HINT_ID_RE.fullmatch(self.hint_id) is not None
        )
        if self.evidence.rule_id is None and (
                (self.form != self.evidence.dictionary_form and not ordinary_term_case)
                or self.ipa != self.evidence.dictionary_ipa):
            raise DomainError('производное произношение требует проверяемого правила')
