# Данные произношения Wiktionary (Kaikki) и ipa-dict

Встроенный офлайн-снимок `2026-10-30-kaikki-uk_ipa-dict-us` объединяет два
закреплённых словарных источника (CC-BY-SA-4.0 и MIT):

- `en_UK.tsv.gz` — CC-BY-SA-4.0. Британский (UK RP) набор извлечён из
  [English Wiktionary](https://en.wiktionary.org/) через дамп
  [Kaikki / wiktextract от 2026-10-30](https://kaikki.org/dictionary/English/)
  (SHA-256 исходного дампа `4d03b6cba283744756c57ff661c2c6cbfe34fcf8ff513a966576cf7d97e91a99`).
  При сборке выполнена нормализация знаков под `IPA_REFERENCE`, достроены
  отсутствующие регулярные формы `-s/-es` и `-ed` из таблиц словоформ Wiktionary,
  сохранена пометка словарных имён собственных (`P` / `P_HOMO`), а также проведена
  кросс-валидация и восполнение единичных пропусков парсера по набору
  [Britfone 3.0.1](https://github.com/JoseLlarena/Britfone) Хосе Льярены
  (Jose Llarena, MIT, SHA-256 `59f197e98520856d1cc88e380beb54e4314d8712efc4d588b6778819c502d920`).
- `en_US.txt.gz` — MIT. Американский набор (`en_US.txt`, сжатый без потерь
  `gzip`) взят без изменений содержимого из
  [ipa-dict, ревизия 972cd67dd5f96bc5660e28070cde26e3928abcd7](https://github.com/open-dict-data/ipa-dict/tree/972cd67dd5f96bc5660e28070cde26e3928abcd7).
  Набор основан на `CMUdict-IPA` Линляна Чжана (Lingliang Zhang, MIT), данные
  которого происходят из `CMUdict` Университета Карнеги — Меллона, с добавлением
  ударений через `syllabify` Кайла Гормана (Kyle Gorman, MIT). Общие материалы
  `ipa-dict`: Copyright (c) 2016 dohliam, MIT.

Полные применимые тексты и авторские уведомления находятся в `LICENSES.txt` рядом
с этим файлом. Для проверки и воспроизводимой сборки доступны закреплённые ссылки:

- UK (Wiktionary / Kaikki): https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz
- UK кросс-проверка (Britfone 3.0.1): https://raw.githubusercontent.com/JoseLlarena/Britfone/master/britfone.main.3.0.1.csv
- US (ipa-dict): https://raw.githubusercontent.com/open-dict-data/ipa-dict/972cd67dd5f96bc5660e28070cde26e3928abcd7/data/en_US.txt
- Манифест версии: `wiktionary-kaikki@2026-10-30:parser-1+ipa-dict@972cd67dd5f96bc5660e28070cde26e3928abcd7:parser-1`.

## Происхождение и ограничения

Британский набор (`en_UK.tsv.gz`) содержит словоформу, нормализованное RP IPA и
флаг словарного имени собственного (`P` для однозначных имён собственных из
Wiktionary `pos == "name"`, `P_HOMO` для имён и капитонимов со строчным
омографом). Американский набор (`en_US.txt.gz`) содержит написание и IPA без
значений слов и частей речи.

Несколько чтений омографов сохраняются в одном поле, чтобы автоматический отбор
не подставлял спорное чтение без контекстного разбора. Наличие единственной IPA
в записи не гарантирует полноту всех региональных вариантов или отсутствие
ошибок в исходном общественном словаре.

Закреплённые ссылки на тексты лицензий и уведомлений:

- Wiktionary / CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/
- Kaikki / wiktextract: https://kaikki.org/dictionary/English/
- Britfone: https://github.com/JoseLlarena/Britfone/blob/master/LICENSE.txt
- ipa-dict: https://github.com/open-dict-data/ipa-dict/blob/972cd67dd5f96bc5660e28070cde26e3928abcd7/LICENSE
- CMUdict-IPA: https://github.com/lingz/cmudict-ipa/blob/629483e9a7fa5b9ff11bb83e3fda6dcc25c5c511/LICENSE
- syllabify: https://github.com/kylebgorman/syllabify/blob/d816db784436e9de87ec1ef9bd11b8e229853710/syllabify.py
- CMUdict: https://github.com/cmusphinx/cmudict/blob/74790861f652b15e4ac49015a90074ad62a27690/LICENSE

Для распространения британских словарных данных действуют условия CC-BY-SA-4.0
(совместно с MIT для заимствованных из Britfone записей), для американских —
условия MIT и уведомление CMUdict, приведённые в `LICENSES.txt`. Эти уведомления
описывают добавленные словарные данные и сами по себе не определяют правовой
режим целого произведения, в которое включены подсказки.
