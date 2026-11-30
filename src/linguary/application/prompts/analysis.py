"""Deduplicated v9 prompt builders for narrative, pedagogical, and monolithic chapter analysis."""

from __future__ import annotations

from linguary.application.prompts.shared import (
    base_language_code,
    name_policy_rules,
    quote_anchor_v5_rule,
)
from linguary.domain.name_translation import NameTranslationPolicy


def compact_treatment_guidance(reader_level: str, *, target_language: str = "ru") -> str:
    """Compact level-specific treatment selection matrix for v9 analysis prompts."""
    del target_language
    level = (reader_level or "b2").strip().lower()
    if level == "a2":
        return "\n".join(
            [
                "Читатель уровня A2 нуждается в высокой поддержке. Длина блока сама по себе не определяет режим — опирайся на матрицу:",
                "- TRANSLATE (ориентир 65–80% блоков; соблюдай целевой коридор доли переведённых слов из запроса): сложный синтаксис, придаточные, времена сложнее Simple/Continuous, >3 слов выше A2, диалект/ненормативная речь, витиеватые диалоги, развёрнутые описания, содержательные заголовки глав (без грамматических сносок).",
                "- GLOSSARY_ONLY (до 25% блоков, тренировка чтения): прозрачные реплики без диалекта ≤15 слов и простой нарратив ≤30 слов с базовой грамматикой при наличии 1–3 слов выше A2 (если слов выше A2 нет — READ_AS_IS). Прозрачную реплику ≤10 слов с 1 небазовым глаголом речи, покрытым подсказкой, допустимо оставлять в GLOSSARY_ONLY.",
                "- READ_AS_IS: только элементарные реплики и короткие фразы целиком из базовой лексики A1–A2 (приветствия, простые 1–8-словные реплики без придаточных, причастий, авторских действий и небазовых глаголов речи; не переводи в GLOSSARY_ONLY ради рода it). Соседним параллельным репликам одного диалога задавай согласованные режимы.",
                "- Стоп-лист: в READ_AS_IS запрещена любая лексика выше A2 (включая небазовые глаголы мимики/речи вроде winked, groaned, chuckled, peered). Не оставляй без перевода и отдельного разбора (обязателен TRANSLATE либо языковая заметка): пассивный залог (was reminded of, were told), Past Perfect (had + V3), Present Perfect, модальные перфекты (might have been), модальный would, фразовые глаголы B1 (round on, put off, make out, get away with), отрыв предлога (What...for?), what-придаточные («то, что»), восклицательная инверсия (How wrong he was), разговорные формулы (I suppose so, What brings you here, out of the question), сарказм/ирония, идиомы смены состояния (turned pale, fell silent), газетные телеграфные заголовки (ALL CAPS вне речи), сложное дополнение (saw/heard + объект + глагол), вложенные придаточные, эллиптические/модально-причастные обороты (should be waiting, looking relieved) и вторичные значения (great «огромный», cool «спокойный», work «сработать», hall «прихожая»).",
                "- Двойное отрицание вида «not saying ... isn’t ...» (например, «not saying the plan isn’t clever» — «не отрицаю, что план удачный») трактуй и объясняй утвердительно.",
            ]
        )
    if level == "b1":
        return "\n".join(
            [
                "Читатель уровня B1 нуждается в повышенной поддержке при чтении художественного оригинала. Длина блока не определяет режим; при сомнении выбирай TRANSLATE:",
                "- TRANSLATE (ориентир 50–70% блоков): большинство сюжетных, описательных и синтаксически сложных абзацев, непрозрачные времена и идиоматика.",
                "- GLOSSARY_ONLY (ориентир ≥20% блоков): простой синтаксис и ясный ход действий с незнакомыми словами уровня B2+; подсказывай их щедро.",
                "- READ_AS_IS: прозрачные диалоги и простые повествовательные предложения без трудной лексики.",
            ]
        )
    if level == "c1":
        return "\n".join(
            [
                "Читатель уровня C1 нуждается в минимальной помощи; сохраняй максимальное погружение в оригинал. Длина блока не определяет режим; при сомнении выбирай READ_AS_IS:",
                "- READ_AS_IS (ориентир 65–85% блоков): всё понятное продвинутому читателю оставляй без перевода и подсказок.",
                "- GLOSSARY_ONLY: редкие авторские термины, архаизмы, узкие реалии и необычные идиомы.",
                "- TRANSLATE (ориентир 10–25% блоков): только исключительные места с предельно запутанным или архаичным синтаксисом.",
            ]
        )
    return "\n".join(
        [
            "Читатель уровня B1–B2: выбирай помощь по пониманию смысла, а не по длине блока; при сомнении выбирай более лёгкий режим (ориентир самопроверки: TRANSLATE ≤60% блоков и ≤70% объёма текста, GLOSSARY_ONLY ≥15% блоков — это не жёсткая квота):",
            "- TRANSLATE: непрозрачный синтаксис или смысловые связи, которые подсказки не прояснят (например: «Were it not for what he left unsaid, I should never have suspected her»).",
            "- GLOSSARY_ONLY: ясная цепочка «кто сделал что где» с 1–3 редкими словами, идиомами или реалиями (например: длинный абзац «He entered the courtyard, put down his valise and waited by the portcullis» — достаточно подсказок к valise, portcullis).",
            "- READ_AS_IS: прозрачная лексика и простые связи (даже в длинных абзацах и диалогах без редких слов).",
        ]
    )


def _glossary_candidates_section(
    *,
    target_language: str,
    name_policy: NameTranslationPolicy | None,
    include_scenes_ref: bool,
) -> str:
    tgt_is_ru = base_language_code(target_language) == "ru"
    unnamed_target = (
        "в scenes[].participants и context_facts"
        if include_scenes_ref
        else "в context_facts"
    )
    nickname_sentence = (
        " Описательные прозвища с заглавной буквы («Iron Hand») прозрачны (`opaque_name=false`) "
        "и при переводе по смыслу получают `applied_method=\"meaning\"`."
        if name_policy is not None
        else ""
    )
    opaque_ref = " и `непрозрачное=false`" if name_policy is not None else ""
    ru_declension = (
        " Титулы перед именем пиши со строчной («мистер», «профессор»). "
        "Несклоняемость указывай лишь для реально несклоняемых форм (на -и/-е/-о/-у/-ю; "
        "женские фамилии на согласный не склоняются, мужские на согласный склоняются всегда; "
        "мужские титулы «мистер/профессор/доктор/директор» склоняются: «мистера», «профессора Миллер»). "
        "Для составных топонимов («Бейкер-стрит», «Оквуд-лейн») род и склоняемость — по нормам русского языка. "
        "Для многословных артефактов/понятий фиксируй в note строчный регистр краткой нарицательной отсылки "
        "(«the Ring» → «кольцо» со строчной)."
        if tgt_is_ru
        else ""
    )
    return "\n".join(
        [
            "2. glossary_candidates (единообразные решения по книге; типы: person, place, organization, fictional_concept, term):",
            "- Включай имена действующих персонажей (включая сквозных второстепенных), вымышленные и малоизвестные места, организации, вымышленные понятия, повторяющиеся спецтермины, вымышленные книги/авторов из цитат. Обычную лексику и реальные топонимы с единственным устоявшимся переводом не добавляй.",
            "- Одна каноническая запись на сущность (не плоди отдельно имя и форму с титулом/фамилией). Притяжательное «'s» не входит в фамилию («Bertie Bott's» → «Берти Ботт», не «Боттс»). Личные имена (в т.ч. без фамилии: Clara, Arthur, Nora) всегда имеют type=\"person\", никогда не type=\"term\".",
            "- Не помечай type=\"person\": бытовые предметы, игрушки, игры, блюда, напитки, торговые марки и нарицательные слова (даже названные в честь людей — при необходимости это term), случайно выдуманных в диалоге людей, фоновых дикторов, клички животных (сюжетно важную «говорящую» кличку передавай по смыслу как term или с пояснением в note/description) и собирательные названия семей во множественном числе.",
            f"- Не включай в glossary_candidates обычные строчные обозначения неназванных персонажей (the boy, the stranger и т. п.) — используй их временно только {unnamed_target} до первого появления имени.{nickname_sentence}",
            f"- В source_text и suggested_translation не добавляй лишних кавычек; в suggested_translation — ровно один вариант на языке {target_language} без скобок и слэшей. Соблюдай обязательные решения глоссария и опирайся на справочные подсказки прошлых глав (включая description{opaque_ref}), не меняя удачный вариант без оснований.",
            f"- description (для всех 5 типов): 1–2 предложения на языке {target_language} строго до первого упоминания в этой главе и по прошлым главам, без спойлеров текущей и будущих глав и без отписок («упоминается впервые»).",
            f"- note: внутренние пометы (род персонажа/животного/топонима, «ты/вы», правила склоняемости), фиксируй готовое решение без открытых дилемм.{ru_declension}",
        ]
    )


def _translation_instructions_section(
    *,
    target_language: str,
    fragment_only_new: bool = False,
) -> str:
    extra = " Возвращай только новые указания." if fragment_only_new else ""
    return "\n".join(
        [
            "3. translation_instructions:",
            f"- 3–8 кратких общих правил на языке {target_language} строками вида «- ...»: голос рассказчика, речевые особенности персонажей (без искусственной имитации), пары «ты/вы», сквозные предметы и реалии сеттинга главы, многозначные слова («term» — срок/триместр, одежда в ед. ч.); для британских этажей (ground/first/second/third floor) зафиксируй единую конвенцию перевода этажей на всю книгу без переключения систем счёта.{extra}",
            "- Не превращай в поблочный подстрочник, не дублируй переводы из глоссария (просто ссылайся на него), не используй метки блоков (b1, b8) и не ссылайся на технические границы фрагмента («в конце фрагмента») — привязывай ограничения к сюжетным событиям. Для стихов и песен требуй естественную ритмичную передачу с сохранением числа строк и пустых строк строф (\\n\\n).",
        ]
    )


def _context_facts_bullets(*, include_quote_rule: bool) -> list[str]:
    lines: list[str] = []
    if include_quote_rule:
        lines.append(f"- {quote_anchor_v5_rule()}")
    lines.extend(
        [
            "- anchors всегда непуст (≥1 опора); при certainty=\"unknown\" ставь value=null; для kind=\"gender\" используй значения male / female и в subject_anchor строго один персонаж (не группу через «and»).",
            "- В subject_anchor — дословная цитата из блока: для speaker — саму реплику (или её начало в кавычках), ремарку («said Nora») клади в anchors; для gender/pronoun_referent — местоимение/именную группу, опору — в anchors.",
            "- Для speaker: value = канонический source_text (certainty=\"explicit\", если имя в словах автора, иначе \"inferred\"). Не спойлерь имя анонимных обозначений до называния.",
            "- При маскировке, сокрытии имени или розыгрыше (персонаж выдаёт себя за другого до развязки) НЕ раскрывай настоящее имя до разоблачения: ставь certainty=\"unknown\" или пропусти speaker.",
            "- Хоровая реплика нескольких персонажей — по факту speaker на каждого с тем же subject_anchor и joint=true; в остальных случаях joint=false.",
            "- Без противоречащих атрибуций для одного subject_anchor (кроме joint=true) и без противоречий глоссарию.",
        ]
    )
    return lines


def _treatment_plan_section(reader_level: str, *, target_language: str) -> str:
    return "\n".join(
        [
            "1. treatment_plan (ровно один элемент на каждый видимый b1..bN в исходном порядке):",
            compact_treatment_guidance(reader_level, target_language=target_language),
            "- Сегментация: для односегментного блока (без меток [bN.1]) и для блока с единым режимом возвращай segments=[]. Если режимы внутри блока различаются, верни в segments[] ВСЕ сегменты блока 1..k без пропусков и дублей (treatment блока = сильнейший режим его сегментов). Разные режимы внутри одного предложения запрещены; не более 1–2 переходов на абзац; не разрывай одну реплику в кавычках между TRANSLATE и GLOSSARY_ONLY. Стихотворные строфы обрабатывай единым режимом.",
            "- Если блок содержит ≥3 сегментов ([bN.1]..[bN.k]) и ≥2 простых прозрачных предложения рядом со сложными — дроби через segments. Не оставляй короткий сегмент, впервые вводящий ключевой предмет/существо, без перевода, если следующий переводимый сегмент ссылается на него только местоимением 3-го лица.",
            '- Пример элемента с сегментами: {"source_block_id":"b7","treatment":"TRANSLATE","segments":[{"index":1,"treatment":"READ_AS_IS"},{"index":2,"treatment":"TRANSLATE"}]}.',
        ]
    )


def _standard_difficulties_bullets(reader_level: str) -> list[str]:
    level = (reader_level or "b2").strip().lower()
    help_kind_rule = (
        "  - Для TRANSLATE и READ_AS_IS используй только help_kind=\"explanation\"; lexical_hint допустим только в GLOSSARY_ONLY."
        if level == "a2"
        else "  - Для TRANSLATE и READ_AS_IS используй только help_kind=\"explanation\"; lexical_hint допустим только в GLOSSARY_ONLY или при полном покрытии аспекта в before_you_read."
    )
    lines = [
        "- Поля каждой трудности: id, anchors [{block_id, quote, start, end}], owner_block_id, kind (vocabulary, grammar, idiom, cultural_reference, speech_style, false_friend, semantic_relation, wordplay, parody), priority (critical, useful), help_kind (explanation, lexical_hint), required_points [{id, description}].",
        f"- {quote_anchor_v5_rule()} В owner_block_id также всегда указывай ID целого блока bN (никогда не bN.M).",
        "- owner_block_id входит в anchors; массив anchors обязан охватывать все слова, разбираемые в required_points. Не создавай две трудности с одинаковым якорем в одном блоке — объединяй аспекты в required_points.",
        "- В required_points блока bK запрещено цитировать более поздние блоки b(K+1)..bN и спойлерить нераскрытые тайны/смыслы; соблюдай ограничения translation_instructions.",
        "- Выбор kind и help_kind:",
        "  - Незнакомое слово, редкое значение знакомого слова, глагол речи/движения → kind=\"vocabulary\" (не wordplay/idiom). В GLOSSARY_ONLY/READ_AS_IS проверяй каждое знаменательное слово выше уровня (вкл. редкие значения и титулы); в GLOSSARY_ONLY для слова/короткого оборота без грамматической ловушки ставь help_kind=\"lexical_hint\" (вне бюджета объяснений).",
        "  - wordplay — все говорящие названия (мест, магазинов, предметов), каламбуры, анаграммы/зеркальные надписи (в TRANSLATE и GLOSSARY_ONLY, help_kind=\"explanation\", пометка «Игра слов.»); idiom — переносный оборот; false_friend — ложное сходство (actual, magazine, sympathetic, fabric); speech_style — диалект/акцент/ненормативная грамматика (we was, ain't, don't know nothin', goin'): при первом развёрнутом появлении героя (≥2 маркеров в главе) планируй одну сводную трудность («Речь персонажа.») с 3–5 основными маркерами в required_points, дальше — только новые; parody — назови имя-прототип/текст в required_points; cultural_reference — ключевая реалия (напр., Bonfire Night — 5 ноября, костры и фейерверки), и в TRANSLATE.",
        "  - Для grammar, wordplay, parody, cultural_reference и semantic_relation всегда ставь help_kind=\"explanation\".",
        help_kind_rule,
        "- priority: critical — если без объяснения исказятся сюжет, логика, ирония, каламбур, реалия или ключевая грамматика; useful — для остальной лексики и оттенков.",
        "- Соблюдай бюджет объяснений главы и групп из запроса (верхние пределы). В TRANSLATE планируй ≤1–2 заметки на абзац и ≤50% бюджета главы на TRANSLATE при наличии трудных GLOSSARY_ONLY/READ_AS_IS. Не планируй заметки на базовую лексику, прозрачные интернационализмы и темы из «Уже объяснено...» без нового аспекта.",
    ]
    if level == "a2":
        lines.extend(
            [
                "- Приоритет — реальные ловушки A2→B1 (had had, can't help + V-ing, had better, модальный перфект, what «то, что», отрыв предлога, обратный порядок слов «On went her old jacket», let + объект + глагол, стяжения ’d/’ll/’ve), привязывай к первому появлению в главе: одной подсказки мало, нужен TRANSLATE или explanation.",
                "- В required_points для A2 избегай названий времён (Past/Present Perfect) и терминов («инверсия», «эллипсис», «дериват», «окказиональный», «V2/V3») — объясняй смысловую/временную связь простыми словами.",
            ]
        )
    return lines


def _english_help_difficulties_bullets(reader_level: str) -> list[str]:
    level = (reader_level or "b2").strip().lower()
    level_upper = level.upper()
    lines = [
        "- Поля: id, anchors [{block_id, quote, start, end}], owner_block_id, kind (vocabulary, grammar, idiom, cultural_reference, speech_style, false_friend, semantic_relation, wordplay, parody), priority (critical, useful), help_kind (explanation, lexical_hint), required_points [{id, description}].",
        f"- {quote_anchor_v5_rule()} В owner_block_id — целый блок bN (не bN.M); owner_block_id входит в anchors, без пересечений.",
        "- Бюджет (приоритет critical > useful): ≤1 help_kind=\"explanation\" на предложение (отдельные слова выноси как lexical_hint); на абзац ≤2–3 (≤35 слов), ≤4–5 (36–80 слов), потолок ≤7 (>80 слов). Для lexical_hint — ровно 1 короткий required_point (≤8 слов).",
        f"- Отбор (помощь читателю уровня {level_upper}): пропускай базовые A1–A2 слова, интернационализмы и уже разобранную лексику прошлых глав без смены значения; покрывай B1+ барьеры, идиомы, диалект и редкие значения. Понятные фразы оставляй без трудностей.",
        '- kind/help_kind: незнакомое слово или глагол речи/движения → kind="vocabulary", help_kind="lexical_hint" (допустим в READ_AS_IS); грамматика, идиомы, false_friend, wordplay, parody (с прототипом), cultural_reference, semantic_relation → help_kind="explanation".',
        "- speech_style — только реальный диалект/просторечие/акцент/архаика или яркая манера героя (не формулы писем, диктор и авторскую речь); при первом развёрнутом появлении диалектного героя — одна сводная трудность (3–5 маркеров).",
    ]
    if level == "a2":
        lines.append(
            '- Для A2 отмечай синтаксические ловушки с help_kind="explanation" '
            "(обратный порядок слов, предпрошедшее, модальный перфект, let + объект + глагол, "
            "what-придаточные, отрыв предлога), простыми словами описывая связь в required_points."
        )
    lines.append(
        "- В required_points блока bK не цитируй b(K+1)..bN и без спойлеров. "
        "Не добавляй русские объяснения и языковые заметки в этот проход."
    )
    return lines


def _reader_chapter_summary_section(*, source_language: str, target_language: str) -> str:
    return "\n".join(
        [
            "4. reader_chapter_summary:",
            "- Адаптируй полную сводку chapter_summary из раздела «Принятый повествовательный анализ» для читателя A2 (всегда по всей главе целиком, даже если ниже показан один фрагмент), сохраняя ключевые имена и события из chapter_summary.",
            f"- Формат: ровно 1 абзац без переносов строк (\\n) на языке оригинала ({source_language}), 3–5 коротких предложений (≤12–15 слов на фразу), простая лексика A2 (избегай редких предметных B1–C1 слов — заменяй описаниями вроде «small old house», «small boat», «did not allow»), стандартные кавычки языка оригинала (не «ёлочки»), без перевода на {target_language}, без служебного заголовка («Previously in Chapter:») и без точки с запятой «;».",
            "- Грамматика и точность: активный залог (без пассива вроде «are lost»); пиши весь абзац строго в прошедшем времени (Past Simple) без переключения на Present Simple, а длительность с «for» передавай через Past Simple или отдельную фразу (запрещён неграмматичный Present Simple + for + длительность). Строго по фактам главы, без выдумок; чётко отделяй эпиграф/вставную цитату книги от прямой речи (например: «At the end, a quote from [Author]'s book explained...»).",
        ]
    )


def narrative_prompt(
    source_language: str,
    target_language: str,
    name_policy: NameTranslationPolicy | None = None,
    *,
    extract_scene_visual_facts: bool = False,
) -> str:
    """Build deduplicated v9 Narrative pass system instructions."""
    visual_facts_line = (
        "- visual_facts — строго три поля: anchor {block_id, quote} (блок строго внутри границ [start_block_id..end_block_id] этой сцены; никогда не subject_anchor!), subject, detail. Только видимые глазом детали сцены (внешность, одежда, позы, предметы, свет, обстановка); без звуков, запахов, мыслей и ощущений. Неподтверждённое выноси в visual_assumptions."
        if extract_scene_visual_facts
        else "- visual_facts=[] и visual_assumptions=[] (оставляй оба списка пустыми)."
    )
    sections = [
        f"Проход narrative-v1. Анализируй только переданные исходные блоки ({source_language} → {target_language}).\n"
        "Верни: chapter_summary, glossary_candidates, translation_instructions, context_facts, scenes.",
        "\n".join(
            [
                "1. chapter_summary:",
                f"- Фактическая сводка событий главы на языке оригинала ({source_language}), 3–5 предложений.",
                "- При анализе фрагмента сожми единый пересказ с начала главы до текущего фрагмента в те же 3–5 предложений (не дописывая абзац к каждому фрагменту). Ключевые понятия из глоссария называй их каноническим source_text. Строго по фактам сцены (не смешивай разные события), без оценок и догадок о будущем.",
            ]
        ),
        _glossary_candidates_section(
            target_language=target_language,
            name_policy=name_policy,
            include_scenes_ref=True,
        ),
        _translation_instructions_section(target_language=target_language),
        "\n".join(
            [
                "4. context_facts (speaker, gender, pronoun_referent):",
                *_context_facts_bullets(include_quote_rule=True),
            ]
        ),
        "\n".join(
            [
                f"5. scenes (summary, location, visual_facts.detail, visual_assumptions — на языке {target_language}; participants — на {source_language}; anchor.quote — дословная цитата оригинала):",
                "- Непрерывно покрывай все блоки b1..bN в исходном порядке без пропусков и пересечений (начальные заголовки главы b1, b2 включай в первую сцену); для служебных разделов scenes=[]. Разбивай эпизоды при смене места, времени суток, ключевых участников или события (ориентир 5–25 блоков на сцену, не объединяй 40+ разнородных блоков).",
                f"- participants — на языке оригинала ({source_language}) в канонической форме, без смешения языков и без спойлера нераскрытого имени.",
                visual_facts_line,
                "- Ставь continues_previous_scene=true у первой сцены нового фрагмента, если она продолжает последнюю сцену предыдущего.",
            ]
        ),
    ]
    if name_policy is not None:
        sections.append(
            name_policy_rules(
                name_policy,
                source_language=source_language,
                target_language=target_language,
                with_assessment=True,
            )
        )
    return "\n\n".join(sections)


def pedagogical_english_help_prompt(
    source_language: str,
    reader_level: str,
    *,
    target_language: str = "ru",
) -> str:
    """Build compact v9 Pedagogical pass instructions for English Help mode."""
    level = (reader_level or "b2").strip().lower()
    sections = [
        f"Проход pedagogical-v1 в режиме English Help ({source_language}, уровень читателя: {level.upper()}).\n"
        "Принятые повествовательные факты и решения глоссария обязательны. "
        "Исходные блоки — единственный источник точных цитат.",
        "\n".join(
            [
                "1. treatment_plan:",
                "- Верни ровно один элемент на каждый видимый b1..bN в исходном порядке.",
                '- Для ВСЕХ блоков выбирай treatment="READ_AS_IS" и segments=[]. Не назначай TRANSLATE и GLOSSARY_ONLY.',
            ]
        ),
        "\n".join(
            [
                "2. difficulties (точечная помощь рядом с оригиналом, допустим []):",
                *_english_help_difficulties_bullets(level),
            ]
        ),
        "3. before_you_read:\n- Всегда верни before_you_read: [].",
    ]
    if level == "a2":
        sections.append(
            _reader_chapter_summary_section(
                source_language=source_language,
                target_language=target_language,
            )
        )
    return "\n\n".join(sections)


def pedagogical_prompt(
    source_language: str,
    target_language: str,
    reader_level: str,
    *,
    english_help: bool = False,
) -> str:
    """Build deduplicated v9 Pedagogical pass system instructions."""
    if english_help:
        return pedagogical_english_help_prompt(
            source_language,
            reader_level,
            target_language=target_language,
        )
    level = (reader_level or "b2").strip().lower()
    byr_body = (
        "- Верни before_you_read: []. Все трудные места планируй для language_notes под абзацем."
        if level == "a2"
        else (
            f"- Верни не больше указанного в запросе лимита (до 10) ключевых тематических опор и семантических "
            f"ловушек главы (без имён персонажей, уникальных топонимов, банальной лексики и спойлеров). "
            f"Поле expression — дословно из текста; explanation — кратко и содержательно на языке {target_language} "
            "без переводческих инструкций (голый перевод или цитата не заменяют объяснение). "
            "Если before_you_read полностью покрывает аспект трудности, не требуй лишней заметки."
        )
    )
    sections = [
        f"Проход pedagogical-v1 ({source_language} → {target_language}, уровень читателя: {level.upper()}).\n"
        "Принятые повествовательные факты и решения глоссария обязательны. "
        "Исходные блоки — единственный источник точных цитат.",
        _treatment_plan_section(level, target_language=target_language),
        "\n".join(
            [
                "2. difficulties (учебный план трудностей, допустим []):",
                *_standard_difficulties_bullets(level),
            ]
        ),
        f"3. before_you_read:\n{byr_body}",
    ]
    if level == "a2":
        sections.append(
            _reader_chapter_summary_section(
                source_language=source_language,
                target_language=target_language,
            )
        )
    return "\n\n".join(sections)


def monolithic_v5_prompt(
    source_language: str,
    target_language: str,
    reader_level: str,
    *,
    scope: str,
    english_help: bool = False,
    name_policy: NameTranslationPolicy | None = None,
) -> str:
    """Build deduplicated v9 Monolithic CHAPTER_ANALYSIS v5 prompt (staged_analysis=False)."""
    level = (reader_level or "b2").strip().lower()
    eh_suffix = ", режим English Help" if english_help else ""
    if scope == "fragment":
        scope_line = (
            "Анализируй только переданный фрагмент главы (остальной главы и соседних глав ты не видишь). "
            "Переводить сейчас не нужно."
        )
    else:
        scope_line = (
            "Анализируй только эту главу (соседних глав ты не видишь). Переводить сейчас не нужно."
        )

    if english_help:
        treatment_section = "\n".join(
            [
                "1. treatment_plan:",
                '- Верни ровно один элемент на каждый видимый b1..bN в исходном порядке с treatment="READ_AS_IS" и segments=[]. Не назначай TRANSLATE и GLOSSARY_ONLY.',
            ]
        )
    else:
        treatment_section = _treatment_plan_section(level, target_language=target_language)

    if english_help or level == "a2":
        byr_section = "4. before_you_read:\n- Всегда верни before_you_read: []."
    else:
        frag_byr = (
            " Возвращай только новые выражения, не повторяя предыдущие части."
            if scope == "fragment"
            else ""
        )
        byr_section = (
            "4. before_you_read:\n"
            f"- Верни не больше указанного в запросе лимита (до 10) ключевых тематических опор и семантических "
            f"ловушек главы (без имён персонажей, уникальных топонимов, банальной лексики и спойлеров). "
            f"Поле expression — дословно из текста; explanation — кратко и содержательно на языке {target_language} "
            "без переводческих инструкций (голый перевод или цитата не заменяют объяснение). "
            f"Если before_you_read полностью покрывает аспект трудности, не требуй лишней заметки.{frag_byr}"
        )

    if level == "a2":
        frag_summary_line = (
            "- Для фрагмента верни единый сжатый пересказ от начала главы до конца фрагмента строго по фактам."
            if scope == "fragment"
            else "- Строго по фактам этой главы, без прошлых глав и догадок о будущих."
        )
        summary_section = "\n".join(
            [
                "5. chapter_summary:",
                f"- Ровно 1 абзац без переносов строк (\\n) на языке оригинала ({source_language}), 3–5 коротких предложений (≤12–15 слов), простая лексика A2 (избегай редких предметных B1–C1 слов — заменяй описаниями вроде «small old house», «small boat», «did not allow»), стандартные кавычки оригинала (не «ёлочки»), без перевода на {target_language}, без заголовка («Previously in Chapter:») и без «;».",
                "- Активный залог (без пассива вроде «are lost»); пиши весь абзац строго в прошедшем времени (Past Simple) без переключения на Present Simple, длительность с «for» — через Past Simple или отдельную фразу (без Present Simple + for + длительность). Отделяй вставную цитату книги от прямой речи («At the end, a quote from [Author]'s book explained...»).",
                frag_summary_line,
            ]
        )
    else:
        frag_summary_line = (
            "- При анализе фрагмента сожми единый пересказ с начала главы до текущего фрагмента в те же 3–5 предложений (не дописывая абзац к каждому фрагменту). Ключевые понятия из глоссария называй их каноническим source_text. Строго по фактам сцены (не смешивай разные события), без оценок и догадок о будущем."
            if scope == "fragment"
            else "- Только события этой главы; ключевые понятия из глоссария называй их каноническим source_text. Строго по фактам сцены (не смешивай разные события), без оценок и догадок о будущем."
        )
        summary_section = "\n".join(
            [
                "5. chapter_summary:",
                f"- Фактическая сводка событий главы на языке оригинала ({source_language}), 3–5 предложений.",
                frag_summary_line,
            ]
        )

    diff_bullets = (
        _english_help_difficulties_bullets(level)
        if english_help
        else _standard_difficulties_bullets(level)
    )
    content_plan_section = "\n".join(
        [
            "6. content_plan (difficulties и context_facts):",
            "difficulties:",
            *diff_bullets,
            "context_facts (speaker, gender, pronoun_referent):",
            *_context_facts_bullets(include_quote_rule=False),
        ]
    )

    sections = [
        f"Контракт CHAPTER_ANALYSIS v5 ({source_language} → {target_language}, уровень читателя: {level.upper()}{eh_suffix}).\n"
        f"{scope_line}",
        treatment_section,
        _glossary_candidates_section(
            target_language=target_language,
            name_policy=name_policy,
            include_scenes_ref=False,
        ),
        _translation_instructions_section(
            target_language=target_language,
            fragment_only_new=(scope == "fragment"),
        ),
        byr_section,
        summary_section,
        content_plan_section,
    ]
    if name_policy is not None:
        sections.append(
            name_policy_rules(
                name_policy,
                source_language=source_language,
                target_language=target_language,
                with_assessment=True,
            )
        )
    return "\n\n".join(sections)


__all__ = [
    "compact_treatment_guidance",
    "monolithic_v5_prompt",
    "narrative_prompt",
    "pedagogical_english_help_prompt",
    "pedagogical_prompt",
]
