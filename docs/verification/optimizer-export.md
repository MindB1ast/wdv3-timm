# Проверка экспорта оптимизатора (5.3)

**Граф:** `WDV3 Optimizer Parity`  
**Файл:** [`examples/WDV3 Optimizer Parity.json`](../../examples/WDV3%20Optimizer%20Parity.json)  
**SHA-256:** `0cd2d8dada6c32e8ae4943d0c3c7acca50ab4e69ef4604ff3419bd1fcad1db6a`  
**Профиль Python:** [`examples/optimizer-parity-profile.json`](../../examples/optimizer-parity-profile.json)  
**Публикация:** подтверждена 18 декабря 2026 года в активном профиле Desktop.

Перед проверкой вызван `server_info`: comfy-cli не обнаружил работающий
сервер. Для активного профиля Desktop запущен `audit.publish_workflows`
с одним вышеуказанным файлом. Запрос
`http://127.0.0.1:8188/userdata?dir=workflows&recurse=true` отказал в
соединении (`WinError 10061`) до записи. Для повторной публикации временно
запущен локальный сервер установленной ComfyUI на `127.0.0.1:18781`.
`audit.publish_workflows` опубликовал один граф. Рекурсивный `/userdata`
вернул `WDV3 Tests/WDV3 Optimizer Parity.json`, SHA-256 опубликованного файла
совпал с исходным. Имя в редакторе:
**Workflows → WDV3 Tests → WDV3 Optimizer Parity**. На временной копии издатель сохранил
граф с правкой пользователя и создал отдельный файл с суффиксом.

## Сквозная проверка

На контролируемом кадре Python записал raw-оценки и геометрию YOLO/SAM
через `CandidateExecutor`; входы моделей заданы синтетической фикстурой.
Затем установленный CPU backend ComfyUI выполнил экспортированный граф
через `validate_prompt` и `PromptExecutor` в режиме `reuse_only`.
Граф не вызывал WD/детекторы и записал `report.json` с PNG-активами
только во временную папку. Проверено:

- исходный и повторно загруженный переносимый профили дали те же
  канонические теги, области, маску SAM, правила и причины решений;
- `bow` пришёл из `hair:0`, `ribbon` — из `body:0`, `blur` исключён
  глобальным regex;
- изменённое правило даёт расхождения `tags` и `rules`, изменение bbox —
  `regions`, отсутствующая маска блокирует совпадение;
- новый SAM prompt не может использовать старую геометрию, а
  неполный Python-результат, чужой профиль, хеш манифеста и правка
  экспортированного графа не проходят сверку.

Вместе с тестами исполнителя, persistent runtime и evidence выполнено
27 тестов. `openspec validate add-wdv3-optimizer --strict` прошёл.
