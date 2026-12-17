# Анализ временных рядов

Приложение анализирует CSV: находит точечные аномалии и структурные изменения, показывает график и сохраняет результаты в SQLite.

## Установка и запуск

Проверено на Python 3.11. В Linux из корня проекта:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m flask --app app.main run --debug
```

Откройте `http://127.0.0.1:5000`. График Plotly загружается из CDN, поэтому для него нужен интернет.

Проверки и демонстрация:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_demo.py
```

## Данные и аналитика

Для анализа загрузите CSV размером до 10 МБ со столбцами `timestamp` и `value`. Даты сортируются, повторы усредняются, пропуски обрабатываются выбранным профилем. Эти изменения отражаются в предупреждениях и метаданных. Индексы событий относятся к подготовленному ряду; результаты хранятся в `app/analysis.db`, время записи — UTC.

Сайт использует профиль `fast`: глобальный MAD с порогом 3,5 и PELT с моделью `l2`. Профиль `quality` доступен при вызове `AnalysisService`: он использует IQR с множителем 1,5, PELT `rbf`, отклоняет пропуски и принимает до 1200 наблюдений после подготовки. Ни один профиль не гарантирует более точный результат на любом ряду.

MAD и IQR не учитывают сезонность и локальную норму. Штраф PELT `l2` зависит от масштаба ряда. Усреднение повторных дат может сгладить пик, а заполнение пропусков не восстанавливает исходные значения. Подробнее — в [описании методов и экспериментов](docs/analytics.md).

## Командная обработка

Обработка одного CSV:

```bash
.venv/bin/python -m scripts.process_file data/demo/mixed.csv
```

`.venv/bin/python -m scripts.process_incoming` обрабатывает CSV из `data/incoming/` и переносит обработанные файлы в `data/processed/`. Повторы среди пакетных файлов определяются по SHA-256; загрузки с сайта эта проверка не учитывает. Не меняйте файлы во время обработки.

## Служба на Debian

Управление службой `time-series-anomaly-detection.service`:

```bash
sudo systemctl start time-series-anomaly-detection.service
sudo systemctl stop time-series-anomaly-detection.service
sudo systemctl restart time-series-anomaly-detection.service
sudo systemctl status time-series-anomaly-detection.service
```

Инструкции и проверенное состояние — в [документации развёртывания](docs/deployment.md).

## Структура

```text
app/main.py          маршруты Flask
app/storage.py       хранение истории в SQLite
app/analysis/        подготовка данных, детекторы и эксперименты
app/templates/       HTML-страницы
app/static/          стили и графики
scripts/             демонстрация и обработка CSV
data/demo/           демонстрационные CSV
data/results/        сохранённые результаты экспериментов
notebooks/           исследование и сравнение методов
docs/                документация
tests/               тесты
```

Дополнительно: [аналитика](docs/analytics.md), [развёртывание](docs/deployment.md), [веб-часть](docs/web.md).
