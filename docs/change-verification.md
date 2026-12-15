# Проверка изменений

В GitHub откройте **Actions → CI → нужный запуск → Artifacts → change-verification**. На PR в `main` и push в `main` профиль `comfy` проверяет код без весов. JSON хранится 7 дней и публикуется даже при падении теста, если удалось его создать. Сводка и подробности ошибок находятся в логе **Change verification (CPU)**. Тесты самого исполнителя — отдельный шаг. При сбое установки до старта команды смотрите лог установки.

Из корня проекта в окружении с `requirements.txt` и OpenSpec CLI 1.15.0 в PATH:

```powershell
python -B -m audit.verify_change
python -B -m unittest audit.test_verify_change
```

Первая команда проверяет все спеки и активные changes в строгом режиме, затем независимо запускает 15 модулей без весов. Вторая проверяет сам исполнитель. В Windows без активации окружения замените `python` на `.venv/Scripts/python.exe`.

На группу базовых тестов отводится 180 секунд, на `test_region_filter_outcomes` — 360 секунд из-за повторной обработки сохранённых данных для разных правил.

Для изменений нод запустите расширенный профиль. Он включает базовые проверки и отдельные CPU-процессы для `test_workflow_snapshot`, `test_comfy_nodes`, `test_result_files_ui`, `test_child_subtraction_ui` и `test_padding_ui`, без скачивания моделей. Укажите каталог, содержащий `comfy` и `comfy_api`, и Python со всеми зависимостями нод:

```powershell
$env:COMFY_ROOT = 'C:\My Tools\ComfyUI'
$env:COMFY_PYTHON = "$env:COMFY_ROOT\.venv\Scripts\python.exe"
python -B -m audit.verify_change --profile comfy
```

Альтернатива — `--comfy-root` и `--comfy-python` (по умолчанию текущий Python). При повторе укажите те же пути или сохраните переменные окружения. Пути не записываются в JSON.

### Реальные модели

Только при явном `--scenario yolo-cpu`, `sam-cpu` или `yolo-sam-cpu` после обычных проверок вызывается `audit.run_comfy_cpu`. Нужны Linux, `curl`, `COMFY_ROOT` и окружение из `audit/install_comfy_cpu.sh`. Пример: `python -B -m audit.verify_change --profile comfy --scenario yolo-cpu`. Исполнитель скачивает проверяемые по хешам веса в `temp/verification-model-cache`, использует контрольное изображение и сохраняет диагностику в отдельном `temp/comfy-*/run`. На Windows используйте ручной workflow **ComfyUI CPU pipelines** в Actions: локальный исполнитель требует POSIX. Без `--scenario` реальный прогон имеет статус `not_requested`.

Сводка выводится в терминал, JSON — в `temp/verification.json`. Для отдельного запуска укажите `--report temp/other.json` (путь предназначен для перезаписи). `pass` означает успех, `fail` — ошибку, `unavailable` — отсутствие инструмента, `not_requested` — невыбранный этап. Обязательные этапы должны пройти без пропусков. Ненулевой код также возвращается при невозможности записать отчёт.

При ошибке выполните `retry` из отчёта в том же окружении, например `python -B -m unittest audit.test_result_package`. После исправления повторите весь профиль: одиночный `unittest` не запрещает пропуски. Подробный вывод сбоя остаётся в консоли. Чтобы добавить автономную CPU-регрессию, внесите имя модуля без `audit.` в `BASE` в `audit/verify_change.py` и проверьте число тестов в JSON. Не добавляйте туда сценарии с загрузкой весов.
