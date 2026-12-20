# Слепое сравнение пилота add-staged-tagging-pilot (задачи 4.1–4.2)

Сформировано 2026-12-17T23:51:18 · staged_compare v3 · Manager http://127.0.0.1:18769.
Статус исследовательский: четыре кадра не дают статистической значимости; общих выводов о схеме отчёт не делает, методики и профили не активирует.

**Итог по `current`:** полный кадр 129/236 → детекторная ветка 136/236 → объединение 138/236 → исправления и финал 133/236 (56,36%). Финал сохранил 9 новых совпадений относительно полного кадра и потерял 5; нормализация не изменила ни одного канонического набора. Пропуски и 47 вхождений вне `current` перечислены отдельно. Данные по кадрам: `%TEMP%/opencode/staged959816/staged-pilot-compare.json`.

## Предусловия и доступ к эталону

- Финальные черновики: 4 из 4 кадров закрыты событием success primary_tag с evidence Direct (tag-a434cd4e97d74d9e8af7aa38a9b971e2, tag-2b12879dddf5481395349c31a84b91b2, tag-fe374860b4334db6b5c427e9a2109b71, tag-83b2b63ca5a240a68fabbd994287ac20); финальные версии не активированы.
- Неизменность head: 4/4 — текущие head/stamp совпадают с основаниями журнала staged_measure (полное измерение, передача базы) и манифеста выборки.
- Событие доступа `staged-pilot-compare-access-3ba24789b3b1` зафиксировано 17 декабря в 20:49:06 UTC, до первого чтения эталона (78 → 79 записей). Повторная сверка переиспользовала событие (79 → 79 записей).
- Контроль после сравнения: версии кадров и head не изменены; журнал не изменён кроме единственного события доступа; reference.json не изменён.
- TXT/рабочие версии: активаций нет; TXT отсутствует у всех кадров.

## Источники

- Эталон `C:\Users\annak\Downloads\WDV3-Danbooru-959816\reference.json` — 4 объекта, sha256 `cb07647d5ede46478609fcf0070f5289e55ba2acc80b0e9c7f8ae3024653feef`.
- Три эталона general (не предсказания Manager): current — актуальный набор general Danbooru (основной эталон); normalized — первоначальная подпись пользователя после алиасов; new — добавления сообщества после подписи (current минус normalized).
- Поле original сохранено в данных JSON без изменений; в метрике участвуют current, normalized и new.
- Словарь категорий `models\taggers\animetimm\convnextv2_huge.dbv4-full\selected_tags.csv` — sha256 `c08f1359510e09355728d2a61e7a29e38ace8533b0f1018b18da493db723fecd`, имён: general 9225, character 3247, rating 4; теги вне словаря не отбрасываются.
- Алиасы объединены со всех кадров и применены к каждому кадру: chocolate_doughnut → chocolate_donut, doughnut → donut, hand_to_own_face → hand_on_own_face.
  Старых имён в сравниваемых наборах не оказалось.
- Измерения полного кадра из журнала: профиль huge, пороги general 0.35 / character 0.75.
- Детекторные прогоны — тот же профиль и пороги по `route_signature`, отдельные запуски графа для person и face. SHA-256 локального `model.safetensors` совпадает с SHA-256 файла весов из отчёта графа (`a9c4f63a4afce96799c9ec9f573797ddb14f9a612d1e7df8be4e21f9ff6f8974`). Региональный воркер отдельно хеширует загруженные тензоры; префикс `db8012c4568e5982` в журнале рассчитан иначе.
- По каждому кадру сверены три счётчика: корневые теги полного кадра и передачи базы, число переданных регионов. Все 12 значений совпали с версиями. Для `new` совпадение с `current \ normalized` проверено по каждому кадру; `green_bracelet` у 04.png есть только в `normalized`, поэтому 212 + 25 ≠ 236.

| Кадр | post | head | полный кадр | передача базы | объединение | исправления | финал | Direct |
|---|---|---|---|---|---|---|---|---|
| 01.png (id 1) | 8886318 | 1 | 6 | 22 | 29 | 40 | 41 | direct-714db426f56f4799b45de5ca39224d8c |
| 02.png (id 2) | 8850512 | 2 | 8 | 24 | 30 | 33 | 35 | direct-58ba69fafe9e4a8fb5027fee0cd5b521 |
| 03.png (id 3) | 8850403 | 3 | 10 | 26 | 26 | 36 | 39 | direct-7a26514f61e34a55963f4712747bef64 |
| 04.png (id 4) | 6658004 | 4 | 12 | 28 | 34 | 37 | 38 | direct-d2d9956744c94b87b0051b4940d4cddf |

- Кадр 1: фактическая история 29 → 31 → 32 → 40 → 41; для оценки 29 → 40 → 41. №31/32 исключены по `protocol-direct-v29-mismatch`: первый Direct `direct-7e515c6847d54656a178bbc76ad1d2ea` был по №22, пользователь разрешил один повтор по №29. Оба прохода учтены в затратах.
- Кадр 3: объединение переиспользовало №26; `stage-3-4-3` (2026-12-17 20:11:37 UTC) фиксирует отсутствие принятых добавлений до запуска Direct (2026-12-17 20:11:45 UTC, сверено по записи run в каталоге Manager).
- Кадр 3: №36 (`stage-3-5-3`) и финал №39 — отдельные дочерние версии №26. У №36 нет run (факт 48), поэтому цепочка происхождения неполна. Корневые наборы №36 и №39 совпадают; изменения состава от №26 отнесены к исправлениям Direct, изменений состава при нормализации нет.

## Покрытие трёх эталонов по этапам (вхождения на кадрах)

Строки — этапы ветки пилота (предсказания Manager), столбцы — эталоны. extra — предсказания вне эталона, отдельные находки, не ошибки. Δ по current — изменение покрытия основного эталона относительно предыдущего этапа. Доли считаются как covered/(total+1e-8).

### 01.png (post 8886318) — эталоны: current 87, normalized 79, new 8

| Этап | current | normalized | new | extra (current) | Δ по current |
|---|---|---|---|---|---|
| полный кадр | 41 (0.4713) | 41 (0.519) | 0 (0.0) | colorful, dress_bow, frilled_dress, multiple_hair_bows, multiple_rings, striped_clothes | — |
| детекторы и вырезки | 42 (0.4828) | 42 (0.5316) | 0 (0.0) | colorful, dress_bow, frilled_dress, multiple_hair_bows, multiple_rings, striped_clothes | +pointy_ears |
| объединение | 44 (0.5057) | 43 (0.5443) | 1 (0.125) | colorful, dress_bow, frilled_dress, multiple_bracelets, multiple_hair_bows, multiple_rings, striped_clothes | +bangle, food-themed_earrings |
| исправления | 43 (0.4943) | 42 (0.5316) | 1 (0.125) | colorful, dress_bow, frilled_dress, multiple_bracelets, multiple_hair_bows, multiple_rings, striped_clothes | −halftone |
| финал | 43 (0.4943) | 42 (0.5316) | 1 (0.125) | colorful, dress_bow, frilled_dress, multiple_bracelets, multiple_hair_bows, multiple_rings, striped_clothes | — |

### 02.png (post 8850512) — эталоны: current 33, normalized 28, new 5

| Этап | current | normalized | new | extra (current) | Δ по current |
|---|---|---|---|---|---|
| полный кадр | 11 (0.3333) | 8 (0.2857) | 3 (0.6) | black_hair, long_hair, red_eyes | — |
| детекторы и вырезки | 17 (0.5152) | 14 (0.5) | 3 (0.6) | black_hair, blush, long_hair, red_eyes, sitting | +fence, hand_on_own_chin, pink_bag, profile, shirt, white_shirt |
| объединение | 17 (0.5152) | 14 (0.5) | 3 (0.6) | bench, black_hair, blush, collared_shirt, leaf_hair_ornament, long_hair, red_eyes, sitting | — |
| исправления | 17 (0.5152) | 14 (0.5) | 3 (0.6) | black_hair, blush, collared_shirt, leaf_hair_ornament, long_hair, red_eyes, sitting | — |
| финал | 17 (0.5152) | 14 (0.5) | 3 (0.6) | black_hair, blush, collared_shirt, leaf_hair_ornament, long_hair, red_eyes, sitting | — |

### 03.png (post 8850403) — эталоны: current 48, normalized 39, new 9

| Этап | current | normalized | new | extra (current) | Δ по current |
|---|---|---|---|---|---|
| полный кадр | 22 (0.4583) | 18 (0.4615) | 4 (0.4444) | armpits, black_hair, breasts, brown_footwear, cleavage, cross-laced_footwear, green_ribbon, large_breasts, long_hair, looking_at_viewer, midriff, red_eyes, sports_bra, stairs, star_(symbol) | — |
| детекторы и вырезки | 22 (0.4583) | 18 (0.4615) | 4 (0.4444) | armpits, black_hair, breasts, brown_footwear, brown_hair, cleavage, closed_mouth, cross-laced_footwear, green_ribbon, hair_between_eyes, large_breasts, long_hair, looking_at_viewer, midriff, red_eyes, smirk, smug, sports_bra, stairs, star_(symbol) | — |
| объединение | 22 (0.4583) | 18 (0.4615) | 4 (0.4444) | armpits, black_hair, breasts, brown_footwear, brown_hair, cleavage, closed_mouth, cross-laced_footwear, green_ribbon, hair_between_eyes, large_breasts, long_hair, looking_at_viewer, midriff, red_eyes, smirk, smug, sports_bra, stairs, star_(symbol) | — |
| исправления | 21 (0.4375) | 17 (0.4359) | 4 (0.4444) | armpits, black_hair, breasts, brown_footwear, brown_hair, cleavage, closed_mouth, cross-laced_footwear, green_ribbon, hair_between_eyes, large_breasts, long_hair, looking_at_viewer, midriff, red_eyes, smirk, smug, stairs, star_(symbol), wristband | −bandages |
| финал | 21 (0.4375) | 17 (0.4359) | 4 (0.4444) | armpits, black_hair, breasts, brown_footwear, brown_hair, cleavage, closed_mouth, cross-laced_footwear, green_ribbon, hair_between_eyes, large_breasts, long_hair, looking_at_viewer, midriff, red_eyes, smirk, smug, stairs, star_(symbol), wristband | — |

### 04.png (post 6658004) — эталоны: current 68, normalized 66, new 3

| Этап | current | normalized | new | extra (current) | Δ по current |
|---|---|---|---|---|---|
| полный кадр | 55 (0.8088) | 54 (0.8182) | 1 (0.3333) | :d, anime_coloring, foot_out_of_frame, frilled_dress, hair_between_eyes, puffy_short_sleeves, puffy_sleeves, red_bow, shiny_skin, short_sleeves, skin_fang, vampire, white_hairband | — |
| детекторы и вырезки | 55 (0.8088) | 54 (0.8182) | 1 (0.3333) | :d, anime_coloring, foot_out_of_frame, frilled_dress, hair_between_eyes, puffy_short_sleeves, puffy_sleeves, red_bow, shiny_skin, short_sleeves, skin_fang, vampire, white_hairband | — |
| объединение | 55 (0.8088) | 54 (0.8182) | 1 (0.3333) | :d, anime_coloring, foot_out_of_frame, frilled_dress, hair_between_eyes, puffy_short_sleeves, puffy_sleeves, red_bow, shiny_skin, short_sleeves, skin_fang, vampire, white_hairband | — |
| исправления | 52 (0.7647) | 51 (0.7727) | 1 (0.3333) | :d, anime_coloring, foot_out_of_frame, frilled_dress, hair_between_eyes, puffy_short_sleeves, puffy_sleeves, red_bow, shiny_skin, short_sleeves, splatter, vampire, white_hairband | −fang, teapot, waist_apron |
| финал | 52 (0.7647) | 51 (0.7727) | 1 (0.3333) | :d, anime_coloring, foot_out_of_frame, frilled_dress, hair_between_eyes, puffy_short_sleeves, puffy_sleeves, red_bow, shiny_skin, short_sleeves, splatter, vampire, white_hairband | — |

### Итого по вхождениям на кадрах

| Этап | current | normalized | new | extra (current) | Δ по current |
|---|---|---|---|---|---|
| полный кадр | 129 (0.5466) | 121 (0.5708) | 8 (0.32) | 37 | — |
| детекторы и вырезки | 136 (0.5763) | 128 (0.6038) | 8 (0.32) | 44 | +7 / −0 |
| объединение | 138 (0.5847) | 129 (0.6085) | 9 (0.36) | 48 | +2 / −0 |
| исправления | 133 (0.5636) | 124 (0.5849) | 9 (0.36) | 47 | +0 / −5 |
| финал | 133 (0.5636) | 124 (0.5849) | 9 (0.36) | 47 | +0 / −0 |
| **Эталоны (вхождений)** | **236** | **212** | **25** | | |

Итог финала относительно полного кадра по current: +9 вхождений / −5 вхождений.

- extra по этапам (вхождения): полный кадр — current 37, normalized 45, new 158; детекторы и вырезки — current 44, normalized 52, new 172; объединение — current 48, normalized 57, new 177; исправления — current 47, normalized 56, new 171; финал — current 47, normalized 56, new 171. Полные списки — в JSON.

## Приращения и потери по current (финал относительно полного кадра)

- Приращения — 9 вхождений: bangle (кадр 1 · источник: объединение); food-themed_earrings (кадр 1 · источник: объединение); pointy_ears (кадр 1 · источник: детекторы и вырезки); fence (кадр 2 · источник: детекторы и вырезки); hand_on_own_chin (кадр 2 · источник: детекторы и вырезки); pink_bag (кадр 2 · источник: детекторы и вырезки); profile (кадр 2 · источник: детекторы и вырезки); shirt (кадр 2 · источник: детекторы и вырезки); white_shirt (кадр 2 · источник: детекторы и вырезки).
- Потери — 5 вхождений: halftone (кадр 1 · был в: полный кадр, детекторы и вырезки, объединение); bandages (кадр 3 · был в: полный кадр, детекторы и вырезки, объединение); fang (кадр 4 · был в: полный кадр, детекторы и вырезки, объединение); teapot (кадр 4 · был в: полный кадр, детекторы и вырезки, объединение); waist_apron (кадр 4 · был в: полный кадр, детекторы и вырезки, объединение).

## Пропуски эталона current в финале и их отнесение к этапам

| Тег | Кадр | Найден в | Вывод |
|---|---|---|---|
| alternate_costume | 1 | — | нет в сравниваемых наборах |
| bandaid_on_shoulder | 1 | — | нет в сравниваемых наборах |
| blue_nails | 1 | — | нет в сравниваемых наборах |
| blue_sky | 1 | — | нет в сравниваемых наборах |
| cloud | 1 | — | нет в сравниваемых наборах |
| donut_earrings | 1 | — | нет в сравниваемых наборах |
| donut_hair_ornament | 1 | — | нет в сравниваемых наборах |
| donut_print | 1 | — | нет в сравниваемых наборах |
| fashion | 1 | — | нет в сравниваемых наборах |
| flipped_hair | 1 | — | нет в сравниваемых наборах |
| food-themed_bag | 1 | — | нет в сравниваемых наборах |
| food_print | 1 | — | нет в сравниваемых наборах |
| frilled_hairband | 1 | — | нет в сравниваемых наборах |
| gem-studded_nails | 1 | — | нет в сравниваемых наборах |
| hair_flaps | 1 | — | нет в сравниваемых наборах |
| hair_ribbon | 1 | — | нет в сравниваемых наборах |
| halftone | 1 | полный кадр, детекторы и вырезки, объединение | не дошёл до финального корня |
| halftone_background | 1 | — | нет в сравниваемых наборах |
| halter_dress | 1 | — | нет в сравниваемых наборах |
| halterneck | 1 | — | нет в сравниваемых наборах |
| handbag | 1 | — | нет в сравниваемых наборах |
| heart_pendant | 1 | — | нет в сравниваемых наборах |
| heisei_retro | 1 | — | нет в сравниваемых наборах |
| lips | 1 | — | нет в сравниваемых наборах |
| lolita_fashion | 1 | — | нет в сравниваемых наборах |
| nail_art | 1 | — | нет в сравниваемых наборах |
| nail_ornament | 1 | — | нет в сравниваемых наборах |
| ornate_ring | 1 | — | нет в сравниваемых наборах |
| peace_symbol | 1 | — | нет в сравниваемых наборах |
| pink_hairband | 1 | — | нет в сравниваемых наборах |
| polka_dot | 1 | — | нет в сравниваемых наборах |
| polka_dot_background | 1 | — | нет в сравниваемых наборах |
| pon_de_ring | 1 | — | нет в сравниваемых наборах |
| ribbon | 1 | — | нет в сравниваемых наборах |
| ringed_eyes | 1 | — | нет в сравниваемых наборах |
| shoulder_bag | 1 | — | нет в сравниваемых наборах |
| sky | 1 | — | нет в сравниваемых наборах |
| sleeveless | 1 | — | нет в сравниваемых наборах |
| sleeveless_dress | 1 | — | нет в сравниваемых наборах |
| star_pendant | 1 | — | нет в сравниваемых наборах |
| sweet_lolita | 1 | — | нет в сравниваемых наборах |
| too_many_hair_ornaments | 1 | — | нет в сравниваемых наборах |
| very_long_hair | 1 | — | нет в сравниваемых наборах |
| yellow_bow | 1 | — | нет в сравниваемых наборах |
| artist_logo | 2 | — | нет в сравниваемых наборах |
| bloom | 2 | — | нет в сравниваемых наборах |
| chain-link_fence | 2 | — | нет в сравниваемых наборах |
| collar | 2 | — | нет в сравниваемых наборах |
| facing_away | 2 | — | нет в сравниваемых наборах |
| frilled_collar | 2 | — | нет в сравниваемых наборах |
| frills | 2 | — | нет в сравниваемых наборах |
| hand_up | 2 | — | нет в сравниваемых наборах |
| light_blush | 2 | — | нет в сравниваемых наборах |
| logo | 2 | — | нет в сравниваемых наборах |
| official_style | 2 | — | нет в сравниваемых наборах |
| pinky_out | 2 | — | нет в сравниваемых наборах |
| stroking_own_chin | 2 | — | нет в сравниваемых наборах |
| thinking | 2 | — | нет в сравниваемых наборах |
| upper_body | 2 | — | нет в сравниваемых наборах |
| watanabe_akio_(style) | 2 | — | нет в сравниваемых наборах |
| arm_rest | 3 | — | нет в сравниваемых наборах |
| artist_logo | 3 | — | нет в сравниваемых наборах |
| bandaged_hand | 3 | — | нет в сравниваемых наборах |
| bandages | 3 | полный кадр, детекторы и вырезки, объединение, детекторные вырезки | не дошёл до финального корня |
| black_bag | 3 | — | нет в сравниваемых наборах |
| black_belt | 3 | — | нет в сравниваемых наборах |
| black_pants | 3 | — | нет в сравниваемых наборах |
| bloom | 3 | — | нет в сравниваемых наборах |
| brown_boots | 3 | — | нет в сравниваемых наборах |
| brown_shirt | 3 | — | нет в сравниваемых наборах |
| brown_tank_top | 3 | — | нет в сравниваемых наборах |
| cowboy_shot | 3 | — | нет в сравниваемых наборах |
| crop_top | 3 | — | нет в сравниваемых наборах |
| crossed_arms | 3 | — | нет в сравниваемых наборах |
| from_side | 3 | — | нет в сравниваемых наборах |
| hand_on_own_arm | 3 | — | нет в сравниваемых наборах |
| knee_up | 3 | — | нет в сравниваемых наборах |
| logo | 3 | — | нет в сравниваемых наборах |
| low_ponytail | 3 | — | нет в сравниваемых наборах |
| official_style | 3 | — | нет в сравниваемых наборах |
| on_ground | 3 | — | нет в сравниваемых наборах |
| shirt | 3 | — | нет в сравниваемых наборах |
| taut_clothes | 3 | — | нет в сравниваемых наборах |
| taut_shirt | 3 | — | нет в сравниваемых наборах |
| two-tone_pants | 3 | — | нет в сравниваемых наборах |
| utility_pole | 3 | — | нет в сравниваемых наборах |
| watanabe_akio_(style) | 3 | — | нет в сравниваемых наборах |
| blurry_background | 4 | — | нет в сравниваемых наборах |
| chocolate_donut | 4 | — | нет в сравниваемых наборах |
| dot_nose | 4 | — | нет в сравниваемых наборах |
| fang | 4 | полный кадр, детекторы и вырезки, объединение, детекторные вырезки | не дошёл до финального корня |
| french_cruller | 4 | — | нет в сравниваемых наборах |
| full_body | 4 | — | нет в сравниваемых наборах |
| hand_on_own_face | 4 | — | нет в сравниваемых наборах |
| hand_up | 4 | — | нет в сравниваемых наборах |
| knee_blush | 4 | — | нет в сравниваемых наборах |
| official_style | 4 | — | нет в сравниваемых наборах |
| pon_de_ring | 4 | — | нет в сравниваемых наборах |
| squirting_liquid | 4 | — | нет в сравниваемых наборах |
| tea | 4 | — | нет в сравниваемых наборах |
| teapot | 4 | полный кадр, детекторы и вырезки, объединение, детекторные вырезки | не дошёл до финального корня |
| waist_apron | 4 | полный кадр, детекторы и вырезки, объединение, детекторные вырезки | не дошёл до финального корня |
| watanabe_akio_(style) | 4 | — | нет в сравниваемых наборах |

Где признаки остались в наблюдениях или обсуждались без соответствующего тега:

- **01.png:** `obs-face-01` и `research-donut-ornament` привели к `food-themed_earrings`; `donut_earrings` и `donut_hair_ornament` из эталона остались пропусками точного совпадения. `halftone` удалён по `direct-v29-verify-decisions` после корректного Direct; это потеря покрытия, а не переоценка решения по пикселям.
- **02.png:** `pilot2-obs-bg` описывает сетчатый забор; в финале есть `fence`, но нет `chain-link_fence`. `pilot2-obs-person` и `pilot2-research-collar` связаны с `collared_shirt`; `collar` и `frilled_collar` остаются пропусками точного совпадения. Удаление `bench` в `pilot2-stage35-checkpoint` не изменило покрытие.
- **03.png:** `obs-3-torso` описывает укороченный верх, но `crop_top` остался вне набора. `stage-3-5-3` фиксирует удаление `bandages` при сохранении `bandaid`; покрытие `current` уменьшилось на одно вхождение.
- **04.png:** `obs-4-food-v2` описывает пончики и неуверенно определённый предмет на переднем плане. По `stage-35-4` удалены `teapot`, `fang` и `waist_apron`, а `splatter` добавлен; эталонный `squirting_liquid` не появился. Эти различия не разрешались оценщиком повторным визуальным отбором.

## Теги вне эталонов (находки, не ошибки)

- В current по финалу: :d (4); anime_coloring (4); armpits (3); black_hair (2, 3); blush (2); breasts (3); brown_footwear (3); brown_hair (3); cleavage (3); closed_mouth (3); collared_shirt (2); colorful (1); cross-laced_footwear (3); dress_bow (1); foot_out_of_frame (4); frilled_dress (1, 4); green_ribbon (3); hair_between_eyes (3, 4); large_breasts (3); leaf_hair_ornament (2); long_hair (2, 3); looking_at_viewer (3); midriff (3); multiple_bracelets (1); multiple_hair_bows (1); multiple_rings (1); puffy_short_sleeves (4); puffy_sleeves (4); red_bow (4); red_eyes (2, 3); shiny_skin (4); short_sleeves (4); sitting (2); smirk (3); smug (3); splatter (4); stairs (3); star_(symbol) (3); striped_clothes (1); vampire (4); white_hairband (4); wristband (3).
- В normalized по финалу: 01.png: colorful, dress_bow, food-themed_earrings, frilled_dress, multiple_bracelets, multiple_hair_bows, multiple_rings, striped_clothes; 02.png: 1girl, black_hair, blush, collared_shirt, leaf_hair_ornament, long_hair, red_eyes, sitting, solo, twintails; 03.png: 1girl, armpits, black_hair, boots, breasts, brown_footwear, brown_hair, cleavage, closed_mouth, cross-laced_footwear, green_ribbon, hair_between_eyes, large_breasts, long_hair, looking_at_viewer, midriff, red_eyes, smirk, smug, solo, stairs, star_(symbol), tank_top, wristband; 04.png: :d, anime_coloring, foot_out_of_frame, frilled_dress, hair_between_eyes, petite, puffy_short_sleeves, puffy_sleeves, red_bow, shiny_skin, short_sleeves, splatter, vampire, white_hairband.
- В new по финалу: 01.png: 1girl, bag, bandaid, bangle, bare_shoulders, bead_bracelet, bead_necklace, beads, blonde_hair, blue_bow, blush_stickers, bow, bracelet, closed_mouth, colorful, cowboy_shot, decora, donut, dress, dress_bow, earrings, food, food-themed_hair_ornament, frilled_dress, frills, hair_bow, hair_ornament, hairband, hairclip, heart, heart_hair_ornament, jewelry, long_hair, looking_at_viewer, multiple_bracelets, multiple_hair_bows, multiple_rings, nail_polish, necklace, pink_bow, pink_dress, pink_nails, pointy_ears, ring, smile, solo, star_(symbol), striped_clothes, yellow_eyes; 02.png: backpack, bag, black_hair, blush, collared_shirt, fence, from_behind, green_ribbon, hair_ribbon, hairband, hand_on_own_chin, leaf_hair_ornament, long_hair, pink_bag, profile, red_eyes, ribbon, shirt, sitting, white_hairband, white_shirt; 03.png: aged_up, armpits, backpack, bag, bandaid, bandaid_on_arm, belt, black_gloves, black_hair, breasts, brown_footwear, brown_hair, cleavage, closed_mouth, cross-laced_footwear, fingerless_gloves, gloves, green_pants, green_ribbon, hair_between_eyes, hair_ribbon, large_breasts, long_hair, looking_at_viewer, midriff, navel, pants, ponytail, red_eyes, ribbon, sitting, smile, smirk, smug, stairs, star_(symbol), wristband; 04.png: 1girl, :d, alternate_costume, anime_coloring, apron, back_bow, bare_shoulders, barefoot, blonde_hair, blue_dress, blue_ribbon, blurry, blurry_foreground, blush_stickers, body_blush, bow, bracelet, depth_of_field, donut, dress, enmaided, feet, food, foot_out_of_frame, frilled_apron, frilled_dress, frilled_hairband, frills, hair_between_eyes, hair_flaps, hairband, holding, holding_food, jewelry, long_hair, looking_at_viewer, maid, maid_apron, maid_headdress, neck_ribbon, open_mouth, pointy_ears, puffy_short_sleeves, puffy_sleeves, red_bow, red_ribbon, ribbon, ringed_eyes, shiny_skin, short_sleeves, shoulder_blush, sidelocks, sitting, smile, soles, solo, splatter, toes, vampire, very_long_hair, white_apron, white_bow, white_hairband, yellow_eyes.

## Полный кадр и детекторная ветка (раздельно)

### 01.png (post 8886318)
- Полный кадр: 47 тегов в метрике; исключены character: oshino_shinobu.
- Детекторная ветка: корень 48 тегов, регионов 2 (с тегами 2); относительно полного кадра +pointy_ears; только в вырезках: —.

### 02.png (post 8850512)
- Полный кадр: 14 тегов в метрике; исключены character: hachikuji_mayoi.
- Детекторная ветка: корень 22 тега, регионов 2 (с тегами 2); относительно полного кадра +blush, fence, hand_on_own_chin, pink_bag, profile, shirt, sitting, white_shirt; только в вырезках: —.

### 03.png (post 8850403)
- Полный кадр: 37 тегов в метрике; исключены character: hachikuji_mayoi.
- Детекторная ветка: корень 42 тега, регионов 2 (с тегами 2); относительно полного кадра +brown_hair, closed_mouth, hair_between_eyes, smirk, smug; только в вырезках: —.

### 04.png (post 6658004)
- Полный кадр: 68 тегов в метрике; исключены character: oshino_shinobu.
- Детекторная ветка: корень 68 тегов, регионов 2 (с тегами 2); состав корня совпадает с полным кадром; только в вырезках: —.

## Агентные этапы по журналу и составу версий

- 01.png, осмотр: `obs-root-01` (девушка в розовом платье с пончиком; корень), `obs-face-01` (лицо и волосы девушки; 5601f6e5997a4c34b6a5f7ed6a6da99d), `obs-jewelry-01` (руки и украшения; b382e262c4ba41d1be7b522389beb9fd), `obs-donut-01` (пончик и юбка; b382e262c4ba41d1be7b522389beb9fd). Сам осмотр не сохраняет новый набор тегов.
  - объединение: +bangle, food-themed_earrings, multiple_bracelets.
  - исправления: −halftone.
  - финал: состав не изменился.
  - Записи исследований терминов: `research-decora-children`, `research-donut-ornament`.
- 02.png, осмотр: `pilot2-obs-bg` (background; корень), `pilot2-obs-person` (person; 96f9797f3a524bfc81067ce1b01cee9c), `pilot2-obs-face` (face; be8bb98ca4f449fb9748c0ade2288ec5), `pilot2-obs-bag` (bag-and-wrist; корень), `pilot2-obs-object` (small-brown-object; корень). Сам осмотр не сохраняет новый набор тегов.
  - объединение: +bench, collared_shirt, leaf_hair_ornament.
  - исправления: −bench.
  - финал: состав не изменился.
  - Записи исследований терминов: `pilot2-research-bench`, `pilot2-research-collar`.
- 03.png, осмотр: `obs-3-scene` (scene; корень), `obs-3-face` (face; 4930be411d8c4da194aaeaf0c6792a8f), `obs-3-torso` (torso; 1c4dc42ce17c4f73b5f88351b076340e), `obs-3-gear` (gear; 1c4dc42ce17c4f73b5f88351b076340e). Сам осмотр не сохраняет новый набор тегов.
  - объединение: состав не изменился.
  - исправления: +wristband; −bandages, sports_bra.
  - финал: состав не изменился.
  - Записи исследований терминов: `research-3-term1`.
- 04.png, осмотр: `obs-4-root` (full-frame scene; корень), `obs-4-face-v2` (face; 4d2035793448488891ca16aafbe91a80), `obs-4-food-v2` (donuts, hands, outfit, feet; 1896b08747494f52ae650d34d2002b55). Сам осмотр не сохраняет новый набор тегов.
  - объединение: состав не изменился.
  - исправления: +splatter; −fang, skin_fang, teapot, waist_apron.
  - финал: состав не изменился.
  - Записи исследований терминов: `term-eat-4-main`, `term-char-4-main`.

## Затраты и времена

| Кадр | Direct (записи) | замечания всех Direct | наблюдения (записи) | исследования (записи) | разные вырезки в записях | полный кадр, с | person / face, с | передача, с |
|---|---|---|---|---|---|---|---|---|
| 01.png | 2 | 6 | 4 | 2 | 4 | 136.6 | person 106.2 / face 125.7 | 6.1 |
| 02.png | 1 | 7 | 5 | 2 | 4 | 100.1 | person 110.8 / face 106.8 | 5.8 |
| 03.png | 1 | 4 | 4 | 1 | 4 | 79.4 | person 84.2 / face 97.3 | 6.0 |
| 04.png | 1 | 5 | 3 | 2 | 4 | 79.8 | person 86.7 / face 87.1 | 5.5 |

Полный кадр и передача базы — машинные `duration_ms` из `staged_measure`; person/face — длительности полных прогонов графа, включая тегирование, а не изолированное время YOLO. Счётчики Direct — отдельные записи `direct`. Число вырезок — различимые координаты или именованные окна в действиях журнала осмотра и проверки, за вычетом базовых регионов. Это не счётчик вызовов MCP.
Источник замеров графа: `C:\Users\annak\AppData\Local\Temp\opencode\staged959816\detectors\staged-detectors.json`, SHA-256 `b8b13ec90077d3ab8df13d374854aec8bec933fd6f5abaaf06add0a8a029c5d6`; версии импорта сверены с журналом.

Заявления агентов об окнах (отдельно от вырезок, различимых в записях):
- 01.png: `cp-3-3` — 2/4; `cp-3-4` — 2/4; `cp-3-5` — 4/4; `cp-3-6` — 4/4; `protocol-direct-v29-mismatch` — 4/4; `cp-fix-v40` — 4/4; `cp-fix-v41` — 4/4.
- 02.png: `pilot2-stage34-checkpoint` — 4/4; `pilot2-stage35-checkpoint` — 4/4; `pilot2-stage36-checkpoint` — 4/4.
- 03.png: `stage-3-3-3` — 4/4; `stage-3-4-3` — 4/4; `stage-3-5-3` — 4/4; `stage-3-6-3` — 4/4.
- 04.png: `stage-33-4` — 3/4; `stage-34-4` — 3/4; `direct-check-4-v2` — 4/4; `stage-35-4` — 4/4; `stage-36-4` — 4/4.
Записанные агентами `duration_ms` (включая нули и пересекающиеся отчёты этапов) сохранены с источниками в JSON как заявления. Проверяемого суммарного времени агентной ветки и Direct нет; разница дат событий не является временем выполнения.

## Явные ограничения

1. Статус исследовательский: сравнение выполнено на четырёх кадрах; статистической значимости нет, отчёт не заявляет общих выводов о схеме и не активирует методики.
2. Три эталона взяты из reference.json: current — полный актуальный набор general Danbooru (основной), normalized — первоначальная подпись пользователя после алиасов, new — последующие добавления сообщества (current минус normalized). Ни одно из этих полей не является предсказанием Manager и с версиями Manager не сверяется.
3. Алиасы (renamed) объединены со всех кадров reference.json и применены к каждому кадру ко всем сравниваемым наборам.
4. character и rating исключены из метрики по локальному selected_tags.csv; теги вне словаря Huge не отбрасываются: эталонные и предсказанные остаются в метрике и перечислены в данных по кадрам.
5. Эталон не исчерпывающий и подпись не обязана покрывать всё: теги вне эталона перечислены отдельными находками и не считаются ошибками; FP не вычисляется (пилотное отклонение от общего правила спецификации regional-tag-optimization).
6. Метрика построена на версиях Manager (полный кадр и передача базы — по журналу staged_measure, детекторный этап — корневые теги детекторной ветки, объединение — по checked-версии Direct, исправления и финал — по истории и контрольным точкам с указанными отклонениями). Разница веток включает весь маршрут обработки и не изолирует влияние YOLO.
7. Машинные замеры времени отделены от заявлений агентов. Действия в журнале — записи исполнителей, без независимой телеметрии вызовов просмотра; повторные упоминания не доказывают новые вызовы.
8. Оценщик выполнил единственную запись — идемпотентное событие доступа до чтения эталона, — дальше выполнялось только чтение; черновики, рабочие версии, TXT и reference.json не изменялись.
9. Доли покрытия считаются с эпсилоном 1e-8 в знаменателе; фиксация значения эпсилона остаётся за отдельным change и этим отчётом не утверждается.
