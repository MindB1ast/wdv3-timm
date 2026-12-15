# Развёртывание WDV3 Manager · 15 декабря 2026

Windows 11 x86-64, Python 3.12 через uv. Локальный снимок файлов поставки,
`git clone -c core.longpaths=true` в `Чистый клон`, пустая папка `Данные`,
отдельный порт 8898. Без длинных путей Git прервал checkout двух старых
тестовых TXT. В PATH оставлены системные папки и uv, Node.js недоступен.

- `start_manager.bat --detach` из другого каталога создал окружение, базы,
  кэш. В браузере проверены галерея и 10 861 имя двух WD. Публичные CSV
  совпали по SHA-256 с локальными. Для двух AnimeTimm без доступа получен
  HTTP 401; хеши зафиксированы по локальным файлам, загрузка с токеном не
  проверялась. Повторный запуск после остановки с `PIP_NO_INDEX=1` и
  недоступным HTTP(S)-прокси открыл тот же словарь с новым PID.
- В отдельной папке проверены отсутствие Python, отказ установки без
  индекса, повтор с сетью, повторный `install.bat`, запуск двух процессов
  одновременно с устаревшим маркером (один PID на 8896).
- Установленный ComfyUI Desktop через `.venv` в режиме CPU на 8196:
  62 ноды WDV3; до запроса нет каталога менеджера. Чужой Origin — 403.
  Дважды выбрано «Меню → WDV3 → WDV3 Manager», обе вкладки открыли
  8897. Проверены тестовая карточка, повтор через `start_manager.bat
  --no-browser`, одинаковые идентификатор и PID 23724. Очередь пуста.
- `npm --prefix manager ci` и `npm --prefix manager run build` дали побайтно
  одинаковый комплект до и после сборки. Ruff пройден.
- `.venv-manager/Scripts/python.exe -B -m unittest audit.test_manager_deployment
  audit.test_dataset_manager audit.test_knowledge` — 18 тестов; в `.venv`
  `python -B -m unittest audit.test_comfy_nodes` — 6 тестов.
- `openspec validate add-manager-deployment-and-comfyui-integration --strict` — OK.
