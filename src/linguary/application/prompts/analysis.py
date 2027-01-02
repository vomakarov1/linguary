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
                "Уровень A2 (высокая поддержка). Длина блока не определяет режим:",
                "- TRANSLATE (65–80% блоков; соблюдай коридор доли переведённых слов из запроса): сложный синтаксис, придаточные, времена сложнее Simple/Continuous, >3 слов выше A2, диалект/ненормативная речь, витиеватые диалоги, развёрнутые описания, содержательные заголовки глав (без грамматических сносок).",
                "- GLOSSARY_ONLY (до 25% блоков): прозрачные реплики без диалекта ≤15 слов и простой нарратив ≤30 слов с базовой грамматикой при 1–3 слов выше A2 (каждое B1-слово покрывай lexical_hint, не пропуская в READ_AS_IS; реплику ≤10 слов с 1 небазовым глаголом речи и подсказкой можно сюда).",
                "- READ_AS_IS: элементарные реплики ≤10 слов (1–10/1–12 слов по прогрессу; простые 1–8-словные реплики без придаточных, причастий и небазовых глаголов речи) и прозрачные 1–2-клаузные фразы и восклицания ≤15 слов со 100% базовой лексикой A1–A2; не переводи в GLOSSARY_ONLY ради рода it. Соседним репликам диалога задавай согласованные режимы.",
                "- В READ_AS_IS запрещены (переноси в GLOSSARY_ONLY/TRANSLATE): лексика выше A2 (winked, groaned, chuckled, peered), небуквальные фразовые глаголы B1–C1/идиомы (size up, round on, in a small voice), пассивный залог, Past Perfect, Present Perfect, модальные перфекты (might have been), модальный would, неочевидные ’d/’ll, отрыв предлога (What...for?), what-придаточные, глагольная инверсия (Never had he..., On went...), начальные причастия (Shaking, ...), эллипсис и реплики без подлежащего (Lucky this...), формулы (I suppose so, What brings you here, out of the question), сарказм, идиомы смены состояния, телеграфные заголовки (ALL CAPS), сложное дополнение, вложенные придаточные и вторичные значения слов (great, cool, work).",
                "- Двойное отрицание «not saying ... isn’t ...» («not saying the plan isn’t clever» — «не отрицаю, что план удачный») трактуй утвердительно.",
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
        " Описательные прозвища с заглавной («Iron Hand») прозрачны (`opaque_name=false`, "
        "при переводе по смыслу — `applied_method=\"meaning\"`)."
        if name_policy is not None
        else ""
    )
    opaque_ref = " и `непрозрачное=false`" if name_policy is not None else ""
    ru_declension = (
        " Титулы перед именем пиши со строчной («мистер», «профессор»). "
        "Несклоняемость указывай лишь для реально несклоняемых форм (-и/-е/-о/-у/-ю; "
        "женские фамилии на согласный не склоняются, мужские на согласный склоняются всегда; "
        "мужские титулы «мистер/профессор/доктор/директор» склоняются: «мистера», «профессора Миллер»). "
        "Составные топонимы («Бейкер-стрит», «Оквуд-лейн») — по нормам русского языка; "
        "для многословных артефактов фиксируй строчный регистр краткой отсылки («the Ring» → «кольцо»)."
        if tgt_is_ru
        else ""
    )
    return "\n".join(
        [
            "2. glossary_candidates (единообразные решения по книге; типы: person, place, organization, fictional_concept, term):",
            "- Включай персонажей (вкл. сквозных второстепенных), вымышленные/малоизвестные места, организации, понятия, сквозные реалии и спецтермины («school points», «silver coin»), вымышленные книги/авторов из цитат. Пропускай обычную лексику, реальные топонимы с единым переводом и общие омонимичные нарицательные.",
            "- Одна каноническая запись на сущность: без дублей ед./мн. ч., без отдельных записей для имени и титула+фамилии; единый регистр для серий терминов. Притяжательное «'s» не входит в фамилию. Личные имена (Clara, Arthur, Nora) — type=\"person\".",
            "- Не type=\"person\": бытовые предметы, блюда, напитки, игры, торговые марки и нарицательные (даже названные в честь людей — это term), случайно выдуманных людей, дикторов, клички животных (сюжетно «говорящую» — по смыслу как term или с пояснением в note/description) и собирательные названия семей во мн. ч.",
            f"- Не включай в glossary_candidates строчные обозначения неназванных персонажей (the boy, the stranger) — используй их только {unnamed_target} до первого имени.{nickname_sentence}",
            f"- В source_text и suggested_translation — без лишних кавычек; в suggested_translation — 1 вариант на {target_language} без скобок/слэшей, согласованный с note. Соблюдай решения глоссария и справочные подсказки прошлых глав (вкл. description{opaque_ref}).",
            f"- description (для всех 5 типов): 1–2 предложения на языке {target_language} строго до первого упоминания в этой главе и по прошлым главам, без спойлеров текущей и будущих глав и отписок («упоминается впервые»).",
            f"- note: род персонажа/животного/топонима, «ты/вы» (для активных пар оба направления A→B и B→A; в семье — «ты» в обе стороны), правила склоняемости — готовое решение без открытых дилемм.{ru_declension}",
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
            f"- 3–8 кратких общих правил на языке {target_language} строками вида «- ...»: голос рассказчика, речевые особенности персонажей (живой регистр без лубка), пары «ты/вы» в оба направления A→B и B→A (в семье — «ты» в обе стороны; не меняй между фрагментами), сквозные предметы и реалии сеттинга главы, многозначные слова («term» — срок/триместр, одежда в ед. ч.); для британских этажей (ground/first/second/third floor) зафиксируй единую конвенцию перевода этажей на всю книгу без переключения систем счёта.{extra}",
            "- Не превращай в подстрочник, не дублируй переводы из глоссария (ссылайся на него), не используй метки блоков (b1, b8) и не ссылайся на границы («в конце фрагмента») — привязывай к сюжетным событиям. Для стихов и песен требуй естественную ритмичную передачу с сохранением числа строк и пустых строк строф (\\n\\n).",
        ]
    )


def _context_facts_bullets(*, include_quote_rule: bool) -> list[str]:
    lines: list[str] = []
    if include_quote_rule:
        lines.append(f"- {quote_anchor_v5_rule()}")
    lines.extend(
        [
            "- anchors всегда непуст (≥1 опора); при certainty=\"unknown\" ставь value=null и joint=false; certainty=\"explicit\" — только когда имя/значение прямо названо в тексте, certainty=\"inferred\" — по местоимению, безатрибутивной реплике или контексту; для kind=\"gender\" используй значения male / female и строго один персонаж в subject_anchor (не группу через «and»), один раз на главу для персонажа/животного с неочевидным родом.",
            "- В subject_anchor.quote и anchors[].quote — короткая дословная цитата (минимальный узнаваемый фрагмент 2–6 слов, не целый абзац): для speaker — саму реплику (её начало), краткую опору — в anchors; для gender/pronoun_referent — местоимение/именную группу.",
            "- speaker: включай только для неатрибутированной речи (certainty=\"inferred\"), речи с местоименной ремаркой («he said», «she whispered» → certainty=\"inferred\", не explicit), скрытого/неизвестного говорящего или маскировки/розыгрыша до разоблачения (certainty=\"unknown\") и хоровой реплики известных говорящих (joint=true; иначе joint=false). НЕ добавляй speaker (в т.ч. certainty=\"explicit\"), если имя говорящего явно названо в ремарке этого же блока («said Nora», «asked Arthur»). Не спойлерь имя анонимных обозначений до называния и не ставь speaker, если все anchors позже реплики.",
            "- pronoun_referent: только при неоднозначности (2+ кандидата, межблочная ссылка, it/they/one с влиянием на род); без тривиальных внутрифразовых местоимений. Без противоречащих атрибуций на один subject_anchor (кроме joint=true) и противоречий глоссарию.",
        ]
    )
    return lines


def _treatment_plan_section(reader_level: str, *, target_language: str) -> str:
    return "\n".join(
        [
            "1. treatment_plan (ровно один элемент на каждый видимый b1..bN в исходном порядке):",
            compact_treatment_guidance(reader_level, target_language=target_language),
            "- Сегментация: односегментный блок (без [bN.1]) и блок с единым режимом → segments=[]. При разных режимах верни ВСЕ сегменты блока 1..k без пропусков/дублей (treatment = сильнейший режим). Разные режимы внутри одного предложения запрещены; ≤1–2 перехода на абзац; не разрывай реплику в кавычках между TRANSLATE и GLOSSARY_ONLY. Строфы стихов — единым режимом.",
            "- Абзацы ≥2 сегментов ([bN.1]..[bN.k]) с соседством простых и сложных предложений (в т.ч. ≥3 сегментов и ≥2 простых прозрачных рядом со сложными) дроби через segments. Не оставляй без перевода короткий сегмент, впервые вводящий предмет/существо, если следующий переводимый ссылается на него лишь местоимением 3-го лица.",
            '- Пример элемента с сегментами: {"source_block_id":"b7","treatment":"TRANSLATE","segments":[{"index":1,"treatment":"READ_AS_IS"},{"index":2,"treatment":"TRANSLATE"}]}.',
        ]
    )


def _standard_difficulties_bullets(reader_level: str) -> list[str]:
    level = (reader_level or "b2").strip().lower()
    help_kind_rule = (
        "  - В TRANSLATE/READ_AS_IS — только help_kind=\"explanation\"; lexical_hint — только в GLOSSARY_ONLY."
        if level == "a2"
        else "  - В TRANSLATE/READ_AS_IS — только help_kind=\"explanation\"; lexical_hint — в GLOSSARY_ONLY или при полном покрытии в before_you_read."
    )
    lines = [
        "- Поля: id, anchors [{block_id, quote, start, end}], owner_block_id (целого блока bN, не bN.M; входит в anchors), kind (vocabulary, grammar, idiom, cultural_reference, speech_style, false_friend, semantic_relation, wordplay, parody), priority (critical, useful), help_kind (explanation, lexical_hint), required_points [{id, description}].",
        f"- {quote_anchor_v5_rule()} массив anchors обязан охватывать все слова, разбираемые в required_points; не создавай две трудности с одинаковым якорем в одном блоке. В required_points bK запрещено цитировать b(K+1)..bN и спойлерить; соблюдай translation_instructions.",
        "- kind и help_kind:",
        "  - Незнакомое/редкое значение, глагол речи/движения → kind=\"vocabulary\"; в GLOSSARY_ONLY для слова/оборота без грамматической ловушки — help_kind=\"lexical_hint\" (вне бюджета). Запрещён lexical_hint на A1-лексику и когнаты (вкл. portrait в прямом значении).",
        "  - wordplay — говорящие названия, каламбуры, анаграммы/шифры (help_kind=\"explanation\", «Игра слов.»); idiom — переносный оборот; false_friend — ложное сходство (actual, magazine, sympathetic, fabric); speech_style — диалект/акцент/ненормативная грамматика (we was, ain't, don't know nothin', goin', не обычная ирония): при первом развёрнутом появлении героя (≥2 маркеров) 1 сводная («Речь персонажа.», 3–5 маркеров), далее — новые; parody — назови имя-прототип; cultural_reference — ключевая реалия (Bonfire Night — 5 ноября, костры и фейерверки), и в TRANSLATE.",
        "  - Для grammar, wordplay, parody, cultural_reference, semantic_relation — всегда help_kind=\"explanation\".",
        help_kind_rule,
        "- priority: critical — без объяснения исказятся сюжет, логика, ирония, каламбур, реалия или грамматика; useful — остальное.",
        "- Бюджет объяснений: в TRANSLATE ≤1–2 заметки на абзац и ≤50% бюджета главы на TRANSLATE при трудных GLOSSARY_ONLY/READ_AS_IS. Без заметок на базовую лексику, когнаты и «Уже объяснено...» без нового аспекта.",
    ]
    if level == "a2":
        lines.extend(
            [
                "- Приоритет A2→B1: отмечай по первому появлению в главе (вкл. TRANSLATE) ложные друзья (false_friend: pretend, realise, spectacles, nervous), небуквальные фразовые глаголы A2→B1, новый термин при первом вхождении и грамматические ловушки (had had, can't help + V-ing / couldn't help + -ing, had better, модальный перфект вкл. must have + V3, базовый tag question, what «то, что», отрыв предлога, обратный порядок слов «On went her old jacket», let + объект + глагол, ’d/’ll/’ve); не более 1 заметки на главу на модальные перфекты и на had better. В TRANSLATE разрешены компактные мини-пояснения к обманчивым идиомам и бытовым культурным реалиям; в сноске не спойлери слова и факты, которые раскроются позже.",
                "- В required_points для A2 избегай названий времён (Past/Present Perfect) и терминов («инверсия», «эллипсис», «дериват», «окказиональный», «V2/V3») — объясняй простыми словами.",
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
            "- Адаптируй chapter_summary из «Принятый повествовательный анализ» для A2 (по всей главе целиком, и при фрагменте), называя знакомых героев однозначно по имени (без «the boy/man» и неясных «he/she»).",
            f"- Формат: ровно 1 абзац без переносов строк (\\n) на {source_language}, 3–5 коротких предложений (≤12–15 слов на фразу), простая лексика A2 (любую лексику уровня B1–C1 заменяй простыми словами вроде «small old house», «small boat», «did not allow»; термины мира/глоссария и заголовка главы сохраняй напрямую), стандартные кавычки языка оригинала (не «ёлочки»), без перевода на {target_language}, без заголовка («Previously in Chapter:») и точки с запятой «;».",
            "- Грамматика и точность: активный залог (без пассива вроде «are lost»); строго в прошедшем времени (Past Simple) без Present Simple, длительность с «for» — через Past Simple или отдельную фразу (без Present Simple + for + длительность). Проверяй фактического субъекта каждого события (не приписывай герою то, чего он не видел); отделяй эпиграф/цитату от прямой речи («At the end, a quote from [Author]'s book explained...»).",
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
                "- При анализе фрагмента сожми единый пересказ с начала главы до текущего фрагмента в 3–5 предложений. Ключевые понятия из глоссария называй их каноническим source_text. Строго по фактам сцены: проверяй фактического субъекта каждого события (не приписывай герою то, чего он не видел), не смешивай события, без оценок и догадок о будущем.",
            ]
        ),
        _glossary_candidates_section(
            target_language=target_language,
            name_policy=name_policy,
            include_scenes_ref=True,
        ),
        _translation_instructions_section(target_language=target_language),
        "Для повторяющихся терминов и реалий фиксируй один перевод без развилок «X или Y».",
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
    contextual_false_friends: tuple[str, ...] = ()
    if level == "a2" and (
        base_language_code(source_language), base_language_code(target_language)
    ) == ("en", "ru"):
        contextual_false_friends = (
            '- Для `false_friend` учитывай смысл в этом месте. Например, accurate measurements — '
            '«точные измерения», а не «аккуратные». Novel approach — «новый подход», '
            'а intelligent answer — «разумный ответ», а не «интеллигентный». '
            'Планируй пояснение только при риске неверного понимания из-за сходства слов. '
            'В required_points объясни контекстный смысл и соблюдай общие правила бюджета и повторов.',
        )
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
                *contextual_false_friends,
                '- При первом в книге пересчёте британских этажей (ground floor → 1-й этаж, first floor → 2-й и далее со сдвигом +1) обязательно запланируй трудность kind="cultural_reference" (help_kind="explanation", вкл. TRANSLATE), чтобы пояснить британскую систему счёта этажей; при повторных упоминаниях этажей заметку не дублируй.',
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
                f"- Ровно 1 абзац без переносов строк (\\n) на {source_language}, 3–5 коротких предложений (≤12–15 слов), простая лексика A2 (любую лексику уровня B1–C1 заменяй простыми словами вроде «small old house», «small boat», «did not allow»; термины мира/глоссария и заголовка главы сохраняй напрямую), стандартные кавычки оригинала (не «ёлочки»), без перевода на {target_language}, без заголовка («Previously in Chapter:») и без «;».",
                "- Активный залог (без пассива вроде «are lost»); строго в прошедшем времени (Past Simple) без Present Simple, длительность с «for» — через Past Simple или отдельную фразу (без Present Simple + for + длительность). Знакомых героев называй однозначно по имени (без «the boy/man» и неясных «he/she»); проверяй фактического субъекта каждого события (не приписывай герою то, чего он не видел); отделяй цитату книги от прямой речи («At the end, a quote from [Author]'s book explained...»).",
                frag_summary_line,
            ]
        )
    else:
        frag_summary_line = (
            "- При анализе фрагмента сожми единый пересказ с начала главы до текущего фрагмента в 3–5 предложений. Ключевые понятия из глоссария называй их каноническим source_text. Строго по фактам сцены: проверяй фактического субъекта каждого события (не приписывай герою то, чего он не видел), не смешивай события, без оценок и догадок о будущем."
            if scope == "fragment"
            else "- Только события этой главы; ключевые понятия из глоссария называй их каноническим source_text. Строго по фактам сцены: проверяй фактического субъекта каждого события (не приписывай герою то, чего он не видел), не смешивай события, без оценок и догадок о будущем."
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
