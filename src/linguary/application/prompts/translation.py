"""Deduplicated v9 prompt builders for block-unit translation and English Help processing."""

from __future__ import annotations

from linguary.application.prompts.shared import (
    base_language_code,
    dialogue_and_style_rules,
    english_help_level_guidance,
    name_policy_rules,
    note_discipline_rules,
)
from linguary.domain.name_translation import NameTranslationPolicy

_UNIT_SCOPE_V9 = (
    "Тебе дают несколько идущих подряд текстовых блоков одной главы с заранее выбранными "
    "режимами (менять их нельзя). Соседние абзацы (если переданы) даны только для контекста "
    "сцены — их не переводи и в ответ не включай."
)

_REGENERATION_SCOPE_V9 = (
    "Тебе дают один целевой текстовый блок главы с заранее выбранным режимом "
    "(менять его нельзя) и соседние абзацы для контекста сцены. Обработай только целевой "
    "блок: соседние абзацы не переводи, не давай к ним подсказок и не включай в ответ."
)


def translation_prompt(
    source_language: str,
    target_language: str,
    reader_level: str,
    *,
    scope: str,
    name_policy: NameTranslationPolicy | None = None,
) -> str:
    """Build deduplicated v9 translation/regeneration system instructions."""
    level = (reader_level or "b2").strip().lower()
    tgt_is_ru = base_language_code(target_language) == "ru"
    scope_text = _REGENERATION_SCOPE_V9 if scope == "regeneration" else _UNIT_SCOPE_V9
    segment_dash_rule = (
        " Если непрерывная реплика разбита на сегменты, тире «— » ставь только в начале первого сегмента."
        if tgt_is_ru
        else ""
    )
    byr_clause = "" if level == "a2" else " (не повторяй уже покрытое в Before You Read)"

    plan_lines = [
        "2. Работа с учебным планом (content-plan-v3):",
        f"- Выполни все required_points назначенных владельцам трудностей минимальной помощью в пределах режимов и бюджета заметок{byr_clause}. Перевод или цитата не заменяют объяснение; для help_kind=\"explanation\" или kind=\"grammar\" одной словарной подсказки без note недостаточно — дай содержательную заметку (или note). Соседние anchors служат контекстом и не требуют отдельного результата. Решения глоссария сильнее формулировок required_points.",
        "- Учитывай список уже объяснённой лексики прошлых глав из запроса: не дублируй её без нового значения (кроме обязательной подсказки GLOSSARY_ONLY).",
    ]
    if level == "a2":
        plan_lines.append(
            "- Для скрытых конструкций выше A2 (модальный перфект, what-придаточное «то, что», отрыв предлога) "
            "при непереведённом блоке дай ясную грамматическую заметку. Двойное отрицание вида "
            "«not saying ... isn’t ...» передавай и объясняй утвердительно "
            "(«not saying the plan isn’t clever» → «не отрицаю, что план удачный»)."
        )

    sections = [
        f"Ты готовишь учебное издание книги ({source_language} → {target_language}, уровень читателя: {level.upper()}).\n"
        f"{scope_text}",
        "\n".join(
            [
                "1. blocks[] — ровно по одному результату на каждый целевой блок (кроме помеченных «(только для контекста, в blocks не возвращать)») в исходном порядке.",
                "- Обязательные решения глоссария книги соблюдай дословно (менять допустимо только грамматическую форму); они сильнее указаний переводчику главы.",
                "- Поле treatment обязательно повторяет назначенный режим из запроса (менять режим нельзя). В blocks[].source_block_id и language_notes[].source_block_id всегда указывай ID целого блока bN (никогда не bN.M).",
                "- Режимы:",
                f"  - TRANSLATE: полный литературный перевод в translated_text целиком на {target_language}, доведённый до конца (без обрывов, незакрытых кавычек/скобок), без деления и склейки абзацев.",
                "  - GLOSSARY_ONLY: translated_text=null; обязательно верни 1–3 трудных слова или выражения в glossary_hints.",
                "  - READ_AS_IS: translated_text=null, glossary_hints=[].",
                "- Блоки без меток сегментов [bN.M]: перевод в translated_text, segments=[].",
                f"- Блоки со строками сегментов [bN.1]..[bN.k]: translated_text=null; в segments[] включай только сегменты TRANSLATE с точным 1-based номером M из [bN.M] (не с 0, без перенумерации пропущенных). Не переноси смысл между сегментами. В смешанном блоке с сегментом GLOSSARY_ONLY обязательно верни 1–3 словарные подсказки именно из этого сегмента.{segment_dash_rule} Если сегмент TRANSLATE идёт после непереведённого сегмента, не оставляй в переводе «висячее» местоимение 3-го лица — восстанови существительное.",
                "- Стихи: стихотворный блок (POEM) и стихотворные строфы переводи живым естественным ритмичным языком (допустима лёгкая рифма без искажения смысла), но строго с тем же числом строк (не подменяя текстовые строки пустыми) и единым обращением; пустые строки строф сохраняй как \\n\\n.",
                "- Сноски: маркеры вида [^1] переноси в translated_text без изменений (не заменяя цифрой или словом), в сегментированном блоке — строго в перевод того же сегмента, где стоит маркер; в подсказки и заметки не включай.",
                "- Курсив: парные теги <i>…</i> в оригинале сохраняй как <i>…</i> без атрибутов, вложенности и переносов строки (другие HTML-теги запрещены).",
            ]
        ),
        "\n".join(plan_lines),
        f"3. {dialogue_and_style_rules(target_language=target_language)}",
        f"4. {note_discipline_rules(level, source_language=source_language, target_language=target_language)}",
    ]
    if name_policy is not None:
        sections.append(
            f"5. {name_policy_rules(name_policy, source_language=source_language, target_language=target_language, with_assessment=False)}"
        )
    sections.append(
        "Итог: никаких служебных комментариев и извинений; строго соблюдай JSON-схему, "
        "целостность фраз, правила прямой речи и бюджет заметок."
    )
    return "\n\n".join(sections)


def english_help_translation_prompt(
    reader_level: str,
    *,
    target_language: str = "ru",
) -> str:
    """Build compact v9 system instructions for English Help block processing."""
    level = (reader_level or "b2").strip().lower()
    return "\n".join(
        [
            f"Режим English Help (чтение на языке оригинала с точечной помощью, уровень: {level.upper()}).",
            "Все целевые блоки обрабатываются как READ_AS_IS: в blocks[] (кроме помеченных «(только для контекста, в blocks не возвращать)») возвращай translated_text=null, glossary_hints=[], segments=[]; language_notes=[] всегда.",
            "- Верни fragment_assistances {difficulty_id, point_ids, kind, text}: по одному элементу на каждую трудность плана, владелец которой входит в запрос (difficulty_id и полный набор point_ids копируй точно из плана; смещения не возвращай).",
            "- Выбор kind:",
            "  - lexical_hint — ТОЛЬКО если в плане у трудности help_kind=\"lexical_hint\" (короткое определение или простой синоним на английском);",
            f"  - для help_kind=\"explanation\" используй sentence_rephrase (одна понятная английская переформулировка трудного предложения) или russian_explanation (краткое объяснение на языке {target_language}, только если английскую помощь дать нельзя; обязательно сохраняй точный перевод из обязательного глоссария);",
            "  - unresolved (text=null) — только если нельзя дать никакую помощь. Для всех kind != \"unresolved\" поле text обязательно непусто.",
            f"- {english_help_level_guidance(level)} Не добавляй помощь к понятным предложениям и не дублируй исходную фразу в объяснении. Если трудностей нет, fragment_assistances=[].",
        ]
    )


__all__ = [
    "english_help_translation_prompt",
    "translation_prompt",
]
