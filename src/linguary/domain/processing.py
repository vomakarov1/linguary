"""Book processing: computational block unit, results, and processing runs.

`TranslationUnit` is a transient grouping of sequential textual blocks for a single LLM call.
Results are persisted separately for each input block, but only after successful validation
of the entire group (PRD § 10, § 17; ADR § 3).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from linguary.domain.content_plan import ContentEvidence
from linguary.domain.document import DocumentBlock
from linguary.domain.errors import (
    ActiveRunConflictError,
    BlockOrderError,
    BlockResultError,
    MissingBlockResultError,
    NonTextualBlockError,
    ProcessingRunError,
    TranslationUnitError,
    TreatmentMismatchError,
    UnknownBlockError,
)
from linguary.domain.glossary import ConceptType, TermStatus
from linguary.domain.learning import LanguageNote, FragmentAssistance
from linguary.domain.treatment import BlockTreatment, TreatmentPlan, strongest_treatment
from linguary.domain.pronunciation import PronunciationAssistance


@dataclass(frozen=True, slots=True)
class GlossaryHint:
    """Translation of an individual word or short expression within a block."""

    original: str
    translation: str
    note: str | None = None

    def __post_init__(self) -> None:
        if not self.original.strip():
            raise BlockResultError("исходное выражение словарной подсказки пусто")
        if not self.translation.strip():
            raise BlockResultError(f"перевод подсказки {self.original!r} пуст")


class ResultWarningKind(StrEnum):
    """Kinds of non-blocking warnings attached to processing results (PRD § 15)."""

    REPETITION = "repetition"
    DROPPED_BLOCK = "dropped_block"
    QUALITY = "quality"


@dataclass(frozen=True, slots=True)
class ResultWarning:
    """Warning persisted alongside the result that does not block processing."""

    kind: ResultWarningKind
    message: str

    def __post_init__(self) -> None:
        if not self.message.strip():
            raise BlockResultError("текст замечания к результату пуст")


@dataclass(frozen=True, slots=True)
class BlockProcessingResult:
    """Processing result for a single input block.

    Composition rules are determined by the treatment from the persisted plan (PRD § 14, § 15):
    full translation is required and permitted only for `TRANSLATE`; for `GLOSSARY_ONLY`
    glossary hints are mandatory; for `READ_AS_IS` there is neither translation nor hints.
    Each segment keeps its own mode. The block mode is only the strongest of them,
    and `translated_text` joins the translations of `TRANSLATE` segments.
    """

    block_id: str
    treatment: BlockTreatment
    translated_text: str | None = None
    glossary_hints: tuple[GlossaryHint, ...] = ()
    language_notes: tuple[LanguageNote, ...] = ()
    warnings: tuple[ResultWarning, ...] = ()
    content_evidence: ContentEvidence | tuple[()] = ()
    fragment_assistances: tuple[FragmentAssistance, ...] = ()
    pronunciation_assistances: tuple[PronunciationAssistance, ...] = ()
    segment_treatments: tuple[BlockTreatment, ...] = ()
    segment_translations: tuple[str | None, ...] = ()

    def __post_init__(self) -> None:
        if not self.block_id.strip():
            raise BlockResultError("результат не привязан к блоку")
        if not self.treatment.is_textual:
            raise NonTextualBlockError(
                f"блок {self.block_id} с режимом {self.treatment} не имеет результата обработки"
            )
        has_translation = bool(self.translated_text and self.translated_text.strip())
        if self.treatment.requires_translation and not has_translation:
            raise BlockResultError(f"для блока {self.block_id} обязателен полный перевод")
        if not self.treatment.allows_translation and self.translated_text is not None:
            raise BlockResultError(
                f"для блока {self.block_id} с режимом {self.treatment} полный перевод недопустим"
            )
        if self.treatment.requires_glossary_hints and not self.glossary_hints:
            raise BlockResultError(
                f"для блока {self.block_id} обязательны словарные подсказки"
            )
        if not self.treatment.allows_glossary_hints and self.glossary_hints:
            raise BlockResultError(
                f"для блока {self.block_id} с режимом {self.treatment} "
                "словарные подсказки недопустимы"
            )
        if not isinstance(self.pronunciation_assistances, tuple) or any(
                not isinstance(item, PronunciationAssistance) for item in self.pronunciation_assistances):
            raise BlockResultError('некорректная помощь произношения')
        anchors = [(item.anchor.start, item.anchor.end) for item in self.pronunciation_assistances]
        if len(anchors) != len(set(anchors)):
            raise BlockResultError('повтор произношения для одного вхождения')
        if any(item.anchor.block_id != self.block_id for item in self.pronunciation_assistances):
            raise BlockResultError('произношение связано с другим блоком')
        difficulty_ids = [help.difficulty_id for help in self.fragment_assistances]
        if len(difficulty_ids) != len(set(difficulty_ids)):
            raise BlockResultError('повтор помощи к трудности блока')
        if any(self.block_id not in {a.block_id for a in help.anchors} for help in self.fragment_assistances):
            raise BlockResultError('помощь не связана с исходным блоком')
        for note in self.language_notes:
            if note.block_id != self.block_id:
                raise BlockResultError(
                    f"заметка {note.id} привязана к другому блоку: {note.block_id}"
                )
        self._ensure_segment_translation()

    def rebuild_translation(self) -> str | None:
        """Joins non-empty segment translations. None when no segment is translated."""
        parts = [text for text in self.segment_translations if text and text.strip()]
        if not parts:
            return None
        return " ".join(parts)

    def _ensure_segment_translation(self) -> None:
        """Checks per-segment modes, translations, and glossary hints."""
        treatments = self.segment_treatments
        translations = self.segment_translations
        if not treatments and not translations:
            return
        if len(treatments) != len(translations):
            raise BlockResultError(
                f"число переводов сегментов блока {self.block_id} не совпадает с числом режимов"
            )
        if any(not treatment.is_textual for treatment in treatments):
            raise BlockResultError(
                f"режим сегмента блока {self.block_id} должен быть текстовым"
            )
        for treatment, translation in zip(treatments, translations, strict=True):
            has_text = bool(translation and translation.strip())
            if treatment.requires_translation and not has_text:
                raise BlockResultError(
                    f"для сегмента блока {self.block_id} с режимом TRANSLATE обязателен перевод"
                )
            if not treatment.requires_translation and translation is not None:
                raise BlockResultError(
                    f"для сегмента блока {self.block_id} с режимом {treatment} перевод недопустим"
                )
        if self.translated_text != self.rebuild_translation():
            raise BlockResultError(
                f"полный перевод блока {self.block_id} "
                "должен совпадать со склейкой переводов сегментов"
            )
        if any(treatment is BlockTreatment.GLOSSARY_ONLY for treatment in treatments):
            if not self.glossary_hints:
                raise BlockResultError(
                    f"для блока {self.block_id} обязательны словарные подсказки"
                )
        elif (
            all(treatment is BlockTreatment.READ_AS_IS for treatment in treatments)
            and self.glossary_hints
        ):
            raise BlockResultError(
                f"для блока {self.block_id} с режимом READ_AS_IS словарные подсказки недопустимы"
            )
        if self.treatment is not strongest_treatment(treatments):
            raise BlockResultError(
                f"режим блока {self.block_id} должен быть сильнейшим из режимов сегментов"
            )


@dataclass(frozen=True, slots=True)
class TranslationUnitItem:
    """A unit block alongside its treatment mode from the persisted plan."""

    block: DocumentBlock
    treatment: BlockTreatment
    segment_treatments: tuple[BlockTreatment, ...] = ()

    def __post_init__(self) -> None:
        if not self.treatment.is_textual:
            raise NonTextualBlockError(
                f"блок {self.block.id} с режимом {self.treatment} не передаётся модели"
            )
        segments = self.segment_treatments
        if not segments:
            return
        if any(not treatment.is_textual for treatment in segments):
            raise NonTextualBlockError(
                f"блок {self.block.id} содержит нетекстовый режим сегмента"
            )
        if len(segments) < 2 or self.treatment is not strongest_treatment(segments):
            raise TranslationUnitError(
                f"режим блока {self.block.id} не согласован с режимами сегментов"
            )


@dataclass(frozen=True, slots=True)
class TranslationUnit:
    """A group of sequential textual blocks within a chapter for a single LLM call.

    A computational unit rather than storage: results of individual blocks are persisted.
    """

    id: str
    section_id: str
    items: tuple[TranslationUnitItem, ...]

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise TranslationUnitError("идентификатор группы блоков пуст")
        if not self.items:
            raise TranslationUnitError(f"группа блоков {self.id} пуста")
        seen: set[str] = set()
        previous_order: int | None = None
        for item in self.items:
            if item.block.section_id != self.section_id:
                raise TranslationUnitError(
                    f"блок {item.block.id} принадлежит другой главе: {item.block.section_id}"
                )
            if item.block.id in seen:
                raise TranslationUnitError(
                    f"блок {item.block.id} встречается в группе {self.id} дважды"
                )
            if previous_order is not None and item.block.order <= previous_order:
                raise BlockOrderError(
                    f"блоки группы {self.id} идут не в порядке исходного документа"
                )
            seen.add(item.block.id)
            previous_order = item.block.order

    @classmethod
    def of_blocks(
        cls, *, id: str, blocks: Iterable[DocumentBlock], plan: TreatmentPlan
    ) -> TranslationUnit:
        """Constructs a unit from chapter blocks, reading treatments from the persisted plan.

        `PRESERVE_ONLY` and `DROP_WITH_WARNING` blocks do not enter the unit: attempting
        to include such a block is an invariant violation rather than a filtering trigger.
        """
        ordered = tuple(blocks)
        if not ordered:
            raise TranslationUnitError(f"группа блоков {id} пуста")
        items: list[TranslationUnitItem] = []
        for block in ordered:
            resolved = plan.segment_treatments_for(block.id, len(block.segment_spans))
            # Identical modes stay collapsed, matching the plan and legacy results.
            segment_treatments = () if len(set(resolved)) == 1 else resolved
            items.append(
                TranslationUnitItem(
                    block=block,
                    treatment=plan.treatment_for(block.id),
                    segment_treatments=segment_treatments,
                )
            )
        return cls(
            id=id,
            section_id=ordered[0].section_id,
            items=tuple(items),
        )

    @property
    def blocks(self) -> tuple[DocumentBlock, ...]:
        """Unit blocks in source document order."""
        return tuple(item.block for item in self.items)

    @property
    def block_ids(self) -> tuple[str, ...]:
        """Unit block identifiers in source document order."""
        return tuple(item.block.id for item in self.items)

    def treatment_for(self, block_id: str) -> BlockTreatment:
        """Block treatment mode for a unit block per the persisted plan."""
        for item in self.items:
            if item.block.id == block_id:
                return item.treatment
        raise UnknownBlockError(f"блок {block_id} отсутствует в группе {self.id}")

    def validate_results(self, results: Sequence[BlockProcessingResult]) -> None:
        """Blocking validations for results of the entire unit (PRD § 15).

        Validates presence of all expected blocks, absence of unknown blocks, order
        preservation, and match of the block mode and segment modes with the plan.
        Any violation aborts persistence of the entire unit: partially persisted
        results are disallowed.
        """
        expected = self.block_ids
        returned = tuple(result.block_id for result in results)
        unknown = set(returned) - set(expected)
        if unknown:
            raise UnknownBlockError(
                f"группа {self.id} получила результат для чужих блоков: {sorted(unknown)}"
            )
        missing = set(expected) - set(returned)
        if missing:
            raise MissingBlockResultError(
                f"в результате группы {self.id} нет блоков: {sorted(missing)}"
            )
        if returned != expected:
            raise BlockOrderError(
                f"порядок блоков в результате группы {self.id} не совпадает с исходным"
            )
        for result, item in zip(results, self.items, strict=True):
            if result.treatment is not item.treatment:
                raise TreatmentMismatchError(
                    f"режим блока {result.block_id} в ответе модели ({result.treatment}) "
                    f"не совпадает с планом ({item.treatment})"
                )
            if result.segment_treatments != item.segment_treatments:
                raise TreatmentMismatchError(
                    f"режимы сегментов блока {result.block_id} в ответе модели "
                    "не совпадают с планом"
                )


class ProcessingRunStatus(StrEnum):
    """State of a book processing run."""

    ACTIVE = "active"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class GlossarySnapshotEntry:
    """Approved translation decision at the time of launching a processing run.

    `note` is translation guidance for this decision: what cannot be expressed by a single
    translation variant but must remain consistent throughout the book (PRD § 11).
    `note_verified` is `False` for unreviewed model notes kept on auto-mandatory entries:
    they still inform translation prompts, while `glossary_context_constraints` skips them.
    """

    source_text: str
    translation: str
    type: ConceptType
    status: TermStatus
    note: str = ""
    aliases: tuple[str, ...] = ()
    note_verified: bool = True
    pronunciation_ipa: str | None = None

    def __post_init__(self) -> None:
        if not self.source_text.strip():
            raise ProcessingRunError("исходный текст записи снимка глоссария пуст")
        if not self.translation.strip():
            raise ProcessingRunError(f"перевод записи {self.source_text!r} пуст")
        if self.pronunciation_ipa is not None:
            if not isinstance(self.pronunciation_ipa, str) or not self.pronunciation_ipa.strip():
                raise ProcessingRunError(f"транскрипция записи {self.source_text!r} пуста")
            if not self.status.is_user_decision:
                raise ProcessingRunError(
                    f"запись {self.source_text!r} без утверждения пользователем не может иметь транскрипцию"
                )


@dataclass(frozen=True, slots=True)
class GlossarySnapshot:
    """Glossary snapshot with which a processing run is executed."""

    entries: tuple[GlossarySnapshotEntry, ...] = ()

    def __post_init__(self) -> None:
        texts = [entry.source_text for entry in self.entries]
        if len(set(texts)) != len(texts):
            raise ProcessingRunError("снимок глоссария содержит повторяющиеся исходные тексты")

    @property
    def mandatory_entries(self) -> tuple[GlossarySnapshotEntry, ...]:
        """User decisions passed to the model as mandatory."""
        return tuple(entry for entry in self.entries if entry.status.is_user_decision)

    def to_digest_payload(self) -> dict[str, list[dict[str, object]]]:
        """Canonical JSON-ready payload for stable digests across schema additions.

        Omits `pronunciation_ipa` when `None` so runs created before MR 5b keep
        byte-identical digests (`glossary_sha` / `glossary_sha256`).
        """
        return {
            "entries": [
                {
                    "source_text": entry.source_text,
                    "translation": entry.translation,
                    "type": entry.type.value,
                    "status": entry.status.value,
                    "note": entry.note,
                    "aliases": list(entry.aliases),
                    "note_verified": entry.note_verified,
                    **(
                        {"pronunciation_ipa": entry.pronunciation_ipa}
                        if entry.pronunciation_ipa is not None
                        else {}
                    ),
                }
                for entry in self.entries
            ]
        }


@dataclass(frozen=True, slots=True)
class LLMSettingsSnapshot:
    """LLM settings captured at the time of launching a processing run."""

    provider: str
    model: str
    temperature: float | None = None
    max_output_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ProcessingRunError("провайдер LLM в снимке настроек не задан")
        if not self.model.strip():
            raise ProcessingRunError("модель LLM в снимке настроек не задана")
        if self.max_output_tokens is not None and self.max_output_tokens <= 0:
            raise ProcessingRunError("лимит выходных токенов должен быть положительным")


@dataclass(frozen=True, slots=True)
class ProcessingRun:
    """Book processing run with a snapshot of glossary and LLM settings.

    A book has at most one active run at any given time: concurrent result sets
    never accumulate (ADR § 3).
    """

    id: str
    book_id: str
    status: ProcessingRunStatus
    glossary_snapshot: GlossarySnapshot
    llm_settings_snapshot: LLMSettingsSnapshot

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ProcessingRunError("идентификатор запуска обработки пуст")
        if not self.book_id.strip():
            raise ProcessingRunError("запуск обработки не привязан к книге")

    @property
    def is_active(self) -> bool:
        """Whether this run is the currently active run for the book."""
        return self.status is ProcessingRunStatus.ACTIVE


def active_run(runs: Iterable[ProcessingRun]) -> ProcessingRun | None:
    """The sole active run of the book or `None` if no run is active."""
    active = [run for run in runs if run.is_active]
    if len(active) > 1:
        raise ActiveRunConflictError(
            f"у книги больше одного активного запуска обработки: {[run.id for run in active]}"
        )
    return active[0] if active else None
