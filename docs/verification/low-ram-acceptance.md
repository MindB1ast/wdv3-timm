# Приёмка Low RAM 4.1: копия №3177 и папка из трёх кадров

Дата: 18 декабря 2026. Задача `add-low-ram-stage-scheduling` 4.1.

Отчёт разделён на реальные, контролируемые и недоступные ветки. Рабочий код не изменялся; использованы только временные изолированные хранилища. Пределы монитора: `reserve_mib=768`, `tree_limit_mib=4608`, `poll_seconds=0.25` (Windows private/RSS и доступная физическая RAM).

- Доступно физической RAM на старте: **2721.5 МиБ**.
- Python 3.12.15; платформа win32.
- TXT-хеши пилота до/после: **49 шт., совпадение=True**.

## 1. Реальная копия №3177: тёплый прогон и фильтры без инференса

Скопированы только `target.jpg`/`reserve.jpg`, `evidence` и профиль пилота из `docs/verification/optimizer-pilot.md`; модели Huge/YOLO не запускались (хуки загрузки/групп заменены запретом). Ключи Huge/YOLO и модели не подменялись.

- Итог: **complete**, групп процессов: **0**, wall 71.198 с; все модельные вызовы нулевые: **True**.
- RAM родителя: пик RSS 534.32 МиБ, private 996.28 МиБ, минимум доступной 2018.66 МиБ.
- Диск store: 11454881 → 11454881 байт (+0); артефакты по стадиям до {'evidence': 4, 'wd_crop': 3, 'wd_full': 1, 'yolo_geometry': 2} после {'evidence': 4, 'wd_crop': 3, 'wd_full': 1, 'yolo_geometry': 2}.

| Ветка | evidence_ref совпал | merged_tags совпал | caption | вызовы моделей | evidence_ref |
|---|---|---|---|---|---:|
| `full` | True | True | 1girl, bare_shoulders, blonde_hair, blush_stickers, bracelet, dress, full_body, jewelry, long_hair, looking_at_viewer, oshino_shinobu, pointy_ears, sandals, solo, standing, white_dress, yellow_eyes | True | `ddd464876637…` |
| `threshold` | True | True | 1girl, bare_shoulders, blonde_hair, blush_stickers, bracelet, dress, full_body, jewelry, long_hair, looking_at_viewer, oshino_shinobu, pointy_ears, sandals, solo, standing, sundress, white_dress, yellow_eyes | True | `ddd464876637…` |
| `yolo` | True | True | 1girl, :<, bare_shoulders, blonde_hair, blush_stickers, bow, bracelet, dress, full_body, jewelry, long_hair, looking_at_viewer, oshino_shinobu, pointy_ears, portrait, sandals, simple_background, solo, standing, white_dress, yellow_eyes | True | `b1ed1dfd3728…` |
| `rule` | True | True | 1girl, :<, bare_shoulders, blonde_hair, blush_stickers, bow, bracelet, dress, full_body, jewelry, long_hair, looking_at_viewer, oshino_shinobu, pointy_ears, portrait, sandals, simple_background, solo, standing, white_dress, yellow_eyes | True | `f34cfd58943f…` |
| `padding` | True | True | 1girl, :<, bare_shoulders, blonde_hair, blush_stickers, bow, bracelet, collarbone, donut, dress, food, full_body, jewelry, long_hair, looking_at_viewer, oshino_shinobu, pointy_ears, portrait, sandals, solo, standing, white_dress, yellow_eyes | True | `143c1bb1abee…` |

Пороги и правила: `threshold` использует тот же `evidence_ref`, что `full`, и добавляет `sundress`; `rule` совпадает с `yolo` по `merged_tags`; `padding` даёт `collarbone`, `donut`, `food` вместо `simple_background` и переиспользует старый cache-артефакт. Все проверки: **True**.

## 2. Маленькая папка: контролируемый холодный/повторный прогон

Три кадра разного размера: `frame-01.png` 48×32, `frame-02.png` 32×48, `frame-03.png` 60×24. Fixture-хуки WD/YOLO, реальный `ProcessGroupRunner`/`Scripts.stage_worker` и `LowRamMonitor`; PID и события worker-процессов настоящие. Исходные TXT неизменны: **True**.

- Холодный прогон: wall 2.735 с; группы ['yolo', 'wd']; счётчики групп {'sam_inference': 0, 'wd_inference': 6, 'wd_load': 0, 'yolo_inference': 3, 'yolo_load': 0}; monitor models {'wd': {'calls': 6, 'loads': 1}, 'yolo': {'calls': 3, 'loads': 1}}; geometry_attempts {'body': 3}.
  - `yolo`: PID 15920, status completed, private peak 511.18 МиБ, RSS peak 46.11 МиБ, min available 2221.47 МиБ, phases [('prepare', 0.803, 4), ('inference', 0.15, 2)].
  - `wd`: PID 9824, status completed, private peak 511.3 МиБ, RSS peak 46.49 МиБ, min available 2179.09 МиБ, phases [('prepare', 0.838, 4), ('inference', 0.269, 2)].
- Диск после cold: 61506 → 86987 байт, артефакты {} → {'evidence': 6, 'wd_crop': 3, 'wd_full': 3, 'yolo_geometry': 3}.
- События PID: ['start', 'end', 'start', 'end'], PIDs [15920, 9824], без перекрытия=True, мертвы после=True.

- Порог (0.25 → 0.4): groups=0, model_calls={'sam_inference': 0, 'wd_inference': 0, 'wd_load': 0, 'yolo_inference': 0, 'yolo_load': 0}, wall=0.081 с, bytes_delta=0, checks={'all_actions_reused': True, 'all_complete': True, 'groups_empty': True, 'no_model_calls': True, 'no_new_worker_events': True, 'ribbon_removed_by_threshold': True}.
- Правило only_from_source=[bow]: groups=0, model_calls={'sam_inference': 0, 'wd_inference': 0, 'wd_load': 0, 'yolo_inference': 0, 'yolo_load': 0}, wall=0.279 с, bytes_delta=13938, checks={'all_actions_reused': True, 'all_complete': True, 'groups_empty': True, 'no_model_calls': True, 'no_new_worker_events': True, 'owner_changed_for_bow': True, 'same_caption_as_yolo': True}.
- Padding 0 → 20%: groups=1, model_calls={'sam_inference': 0, 'wd_inference': 3, 'wd_load': 0, 'yolo_inference': 0, 'yolo_load': 0}, wall=1.267 с, bytes_delta=23218, checks={'complete': True, 'full_and_geometry_artifacts_reused': True, 'geometry_reused': True, 'monitor_completed': {'monitor_completed': True, 'no_stop': True, 'ok': True, 'private_within_limit': True, 'reserve_respected': True, 'returncode_zero': True, 'samples_positive': True}, 'no_yolo_model_calls': True, 'only_new_wd_worker_event': True, 'only_one_wd_group': True, 'only_wd_crop_computed': True, 'padding_view_changed': True, 'wd_inference_three': True}.
  - padding группа: loader=wd, actions=[{'artifact_id': '1e3ddb5e8afd071a4596438f419bc6d889389fc1f9644c3400306224e44c45ef', 'reason': 'cache_miss', 'source': None, 'stage': 'wd_crop', 'status': 'computed'}, {'artifact_id': '1c9403b89b6d532e3ee12ccc237fd6468aceca5414a0c1d2a7401498a4551ea8', 'reason': 'cache_miss', 'source': None, 'stage': 'wd_crop', 'status': 'computed'}, {'artifact_id': '271a13865853979b6cf3aa6dbd88f18ab0d114a6dc3b7f41fc5cb8ff29fd97b3', 'reason': 'cache_miss', 'source': None, 'stage': 'wd_crop', 'status': 'computed'}], PID=13812, private peak=511.38 МиБ, min available=2149.2 МиБ.
- Полный повтор всех пяти вариантов: groups=0, model_calls={'sam_inference': 0, 'wd_inference': 0, 'wd_load': 0, 'yolo_inference': 0, 'yolo_load': 0}, wall=0.584 с, новых worker-событий=0, bytes_delta=0; checks={'all_actions_reused': True, 'body_regions_match_prior': True, 'captions_match_prior': True, 'complete': True, 'groups_empty': True, 'no_counts_or_models': True, 'no_model_calls': True, 'no_new_worker_events': True}.
- Все проверки контролируемой ветки: **True**.

## 3. Реальный локальный YOLO person (отдельная ветка)

- Статус: **complete**; план: groups=[{'keys': 1, 'loader': 'yolo', 'sources': ['person'], 'stages': ['yolo_geometry']}].
- PID процесса: 4268 (root 9904), returncode=0, monitor=completed, private peak=1027.3 МиБ, RSS peak=517.93 МиБ, min available=1780.16 МиБ.
- Счётчики: {'sam_inference': 0, 'wd_inference': 0, 'wd_load': 0, 'yolo_inference': 1, 'yolo_load': 1}, monitor models {'yolo': {'calls': 1, 'loads': 1}}; plan=7.066 с, wall=26.034 с; процессы завершены: process_alive_after=False, child_alive_after=False.
- Артефакт геометрии person совпал с пилотом: True; WD full/старый crop переиспользованы: True.

## 4. Недоступные ветки

- **real Huge #3177 cold / repeat inference** — not_run: LowRamMonitor automatically stopped Huge during inference with reason reserve_below_minimum; no retry was performed after the stop. Current available physical RAM is ~2721.5 MiB; a compatible copy of the previous real evidence was used for warm reuse/filter checks without inference instead.
- **real SAM 3.1 Transformers CPU FP32 / combined** — not_run: LowRamMonitor automatically stopped SAM during loading with reason reserve_below_minimum (no receipt); combined requires the same geometry; no retry was performed after the stop.
- **fresh cold Huge+YOLO on reserve.jpg / reserve frame** — not_run: The pilot never ran reserve.jpg (no evidence exists); cold Huge/SAM inference is intentionally unavailable in this low-memory acceptance.

## Блокеры для 4.2

- Реальный холодный Huge и реальный SAM 3.1 / combined не запускались: LowRamMonitor автоматически остановил Huge на инференсе и SAM при загрузке по причине reserve_below_minimum; повтор после остановки не проводили; их геометрия/маски не измерены. 4.2 не может подтвердить их эквивалентность без отдельного безопасного запуска.
- Для завершённых веток доступна проверка тегов/порогов/правил/padding на копии evidence и контролируемых кадрах; отдельный реальный YOLO person проверен только на одном кадре №3177 и без Huge/SAM.

