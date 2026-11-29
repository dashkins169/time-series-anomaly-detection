# Обнаружение аномалий и структурных изменений во временных рядах

Учебный групповой проект на Python. Аналитическая часть принимает временной
ряд, выполняет preprocessing, обнаруживает точечные аномалии и structural
changes, а затем возвращает стабильный JSON-контракт для Flask-части.

## Быстрый запуск

Проект рассчитан на **Python 3.10+** и Linux/macOS.

**Рекомендуемая версия — Python 3.11.**
В чистом клоне GitHub на macOS с Python 3.11.18 успешно выполнены
219 тестов (`219 passed, 6 skipped`).

Python 3.9 и более ранние версии не поддерживаются.
Перед установкой зависимостей проверьте версию командой
`python --version`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Проверка проекта:

```bash
python -m pytest -q
```

На текущем состоянии проекта полный набор тестов завершается результатом
`219 passed, 6 skipped`. Пропущены только опциональные reference-тесты NAB,
которые запускаются при наличии переменной `NAB_REFERENCE_PATH`.

Последняя зафиксированная чистая Linux ARM64 Docker-проверка с зависимостями из
`requirements.txt` дала `169 passed, 6 skipped`. Она была выполнена до последних
добавленных тестов воспроизводимости; поэтому текущие `219 passed, 6 skipped`
подтверждены локально, но не выдаются за повторно проверенный Linux-результат.

## Демонстрация для комиссии

Детерминированный сценарий запускается одной командой:

```bash
python scripts/run_demo.py
```

Скрипт использует один и тот же полный входной ряд для двух профилей:

1. создаёт временной ряд с точечным выбросом и сдвигом среднего;
2. передаёт записи в `AnalysisService` с профилем `fast`;
3. повторяет анализ с профилем `quality`;
4. показывает найденные аномалии, structural changes и metadata для обоих
   профилей;
5. отдельно демонстрирует ошибки для пропуска в строгом профиле и некорректной
   даты.

Скрипт не использует Flask, SQLite или внешний интернет, поэтому подходит для
локальной защиты аналитической части.

## Демонстрационные CSV для веб-приложения

Каталог [data/demo/](data/demo/) содержит четыре детерминированных почасовых
ряда по 288 наблюдений в формате `timestamp,value`:

| Файл | Seed | Истинные события |
|---|---:|---|
| [normal.csv](data/demo/normal.csv) | 5101 | специально добавленных событий нет |
| [anomalies.csv](data/demo/anomalies.csv) | 5102 | 5 точечных аномалий |
| [change_points.csv](data/demo/change_points.csv) | 5103 | 3 изменения среднего |
| [mixed.csv](data/demo/mixed.csv) | 5104 | 4 аномалии и 2 изменения среднего |

Истинная разметка хранится отдельно в
[manifest.json](data/demo/manifest.json), а фактические ответы неизменённых
профилей `fast` и `quality` — в
[analysis_results.json](data/demo/analysis_results.json). Ground-truth колонки
в CSV не добавляются.

Генератор использует существующий `SyntheticSeriesGenerator`:

```bash
python scripts/generate_demo_data.py --output-dir data/demo_regenerated
```

Каталог `data/demo/` уже содержит frozen-версию `demo_series_v1`. Скрипт
[generate_demo_data.py](scripts/generate_demo_data.py) отказывается
перезаписывать существующий каталог, поэтому для повторной проверки нужно
указывать новый `--output-dir`.

## Подключение к Flask

Веб-слой должен вызывать только `AnalysisService` из
[app/analysis/service.py](app/analysis/service.py). Внутренние детекторы и
`AnalysisPipeline` не должны импортироваться непосредственно в HTTP-route.

Минимальная схема route:

1. получить JSON-массив записей `[{"timestamp": ..., "value": ...}]`;
2. выбрать `fast` по умолчанию или явно `quality` через параметр запроса;
3. вызвать `service.analyze(records, include_data=False)`;
4. вернуть payload со статусом `200`;
5. преобразовать `AnalysisInputError.to_dict()` в ответ со статусом `400`.

Полный пример Flask-адаптера, формат успешного ответа и формат ошибок находятся
в [docs/analysis_contract.md](docs/analysis_contract.md).

## Архитектура аналитического слоя

Поток обработки:

```text
JSON-like records / DataFrame
            |
            v
    AnalysisService
            |
            v
    TimeSeriesPreprocessor
      | сортировка дат
      | проверка колонок и типов
      | обработка дубликатов и пропусков
            |
            +-------------------+
            v                   v
     AnomalyDetector     ChangePointDetector
       MAD / IQR          PELT l2
       Rolling MAD        PELT RBF
                           BinSeg / Window
            |                   |
            +---------+---------+
                      v
              JSON serialization
```

Основные модули находятся в [app/analysis/](app/analysis/):

- [preprocessing.py](app/analysis/preprocessing.py) — подготовка ряда;
- [anomaly_detector.py](app/analysis/anomaly_detector.py) — MAD;
- [baselines.py](app/analysis/baselines.py) — IQR, Rolling MAD и базовые
  change-point методы;
- [change_point_detector.py](app/analysis/change_point_detector.py) — PELT;
- [pipeline.py](app/analysis/pipeline.py) — последовательный запуск компонентов;
- [service.py](app/analysis/service.py) — фасад для веб-части;
- [serialization.py](app/analysis/serialization.py) — JSON-совместимый ответ.

## Методы

### Точечные аномалии

Для MAD используется modified MAD z-score:

\[
z_i = 0.67448975 \cdot
\frac{x_i - \operatorname{median}(x)}{MAD(x)}.
\]

Точка считается аномальной, если `|z_i| >= threshold`. Дополнительно в
benchmark сравниваются IQR и Rolling MAD.

### Контроль восстановленных значений

Если preprocessing заполняет пропуски, JSON-ответ содержит `imputed_mask`,
`imputed_indices` и `imputed_count` в metadata. Маска выровнена с подготовленным
рядом: например, для ряда `[1.0, null, 3.0]` после интерполяции она будет
`[false, true, false]`. Это позволяет веб-части показать пользователю, какие
наблюдения были восстановлены, не смешивая их с исходными данными.

Если несколько исходных строк имеют одинаковый timestamp, каноническое
значение вычисляется как среднее. Дополнительно metadata содержит
`duplicate_details` со статистикой группы (`count`, `mean`, `minimum`,
`maximum`, `std`). Например, значения `0` и `20` сохраняются как среднее `10`,
но их разброс остаётся виден клиенту; это помогает обнаруживать риск потери
точечного пика при preprocessing.

Для контроля временной структуры metadata также содержит `is_regular`,
`frequency`, `gap_count` и `largest_gap_seconds`. Например, для timestamps
`00:00 → 01:00 → 03:00` результат будет содержать `is_regular=false`,
`gap_count=1` и `largest_gap_seconds=7200`. Это диагностическая информация:
нерегулярный ряд не изменяется автоматически, а индексы событий остаются
позиционными индексами подготовленного ряда.

Timezone обрабатывается строго: ряд должен быть полностью naive или использовать
одну timezone. NAB adapter также отклоняет смешанные timezone в данных и label
windows, чтобы не допустить неявного сдвига временной шкалы.

### Структурные изменения

Методы ищут позиции, в которых ряд естественно разделяется на сегменты:

- PELT `l2` — изменения среднего;
- PELT `rbf` — более общие изменения распределения;
- Binary Segmentation — рекурсивное разбиение;
- Window — локальное сравнение соседних окон.

PELT RBF показывает высокое качество на некоторых сценариях, но scaling-анализ
показал существенно больший runtime при росте длины ряда.

## Контракт ошибок

Ошибки возвращаются через [AnalysisInputError](app/analysis/errors.py) и имеют
стабильные коды `AnalysisErrorCode`:

- `INVALID_RECORDS`;
- `EMPTY_TIME_SERIES`;
- `MISSING_COLUMNS`;
- `INVALID_TIMESTAMP`;
- `INVALID_VALUES`;
- `INVALID_FREQUENCY`;
- `INPUT_TOO_LONG`.

В поле `details` передаются безопасные сведения: отсутствующие колонки, имя
проблемного поля, число ошибочных записей и первые позиции ошибок. Исходные
значения пользователя не включаются. Полный контракт описан в
[docs/analysis_contract.md](docs/analysis_contract.md).

## Эксперименты и результаты

Подробная история решений находится в
[docs/project_history.md](docs/project_history.md), а краткое резюме — в
[docs/project_summary.md](docs/project_summary.md).

Основные артефакты:

- [synthetic anomaly summary](data/results/synthetic_anomaly_overall_summary.csv)
  и [synthetic change-point summary](data/results/synthetic_change_point_overall_summary.csv)
  — финальная оценка на 30 evaluation seed;
- [original NAB](data/results/nab_summary.csv) и
  [original TCPD](data/results/tcpd_runs.csv) — исходный real benchmark с общей
  конфигурацией;
- [real_synthetic_selected/](data/results/real_synthetic_selected/) — отдельный
  перенос параметров synthetic tuning на 3 NAB и 10 TCPD рядов, включая
  `manifest.json`;
- [stage4v_v1/](data/results/stage4v_v1/) — sensitivity-анализ и runtime полного
  `AnalysisService(profile="fast")`;
- [real_runtime_summary.csv](data/results/real_runtime_summary.csv) и
  [runtime_scaling_estimates.csv](data/results/runtime_scaling_estimates.csv) —
  отдельные detector-only runtime-эксперименты;
- [data/results/figures/](data/results/figures/) — демонстрационные графики.

Воспроизводимый stage 4В запускается командой:

```bash
python scripts/run_stage4v.py
```

Synthetic-selected real benchmark запускается командой:

```bash
python scripts/run_real_synthetic_selected.py
```

Оба целевых каталога уже содержат frozen-результаты. Скрипты по умолчанию
откажутся их перезаписывать. Для повторной проверки stage 4В следует указать
новый каталог через `--output-dir`. Для real benchmark новый запуск также нужно
сохранять отдельно; флаг `--overwrite` не следует использовать для официальных
артефактов.

Экспериментальный ноутбук [experiments.ipynb](notebooks/experiments.ipynb)
читает frozen CSV и не перезапускает основной synthetic benchmark.

Подробности:

- [итоговая исследовательская сводка](docs/project_summary.md);
- [реальные NAB/TCPD данные](docs/real_data.md);
- [анализ ошибок и ограничений](docs/error_analysis.md);
- [контракт аналитического API](docs/analysis_contract.md);
- [история разработки](docs/project_history.md).

### Экспериментальное окружение

`requirements.txt` фиксирует основное поддерживаемое окружение проекта, но не
совпадает с фактическим окружением двух последних сохранённых экспериментов.
Manifest synthetic-selected real benchmark фиксирует CPython 3.12.3, NumPy
2.5.5, pandas 3.1.1, SciPy 1.18.1, ruptures 1.1.10 и дополнительные версии
инструментов. Manifest stage 4В фиксирует те же версии основных аналитических
зависимостей и платформу macOS ARM64.

Отдельный `requirements-experiments.txt` не добавлен: указанные сочетания версий
не проверялись как самостоятельный lock-файл в чистом Linux. Для проверки
численных результатов источником среды служат manifests, а runtime следует
повторно измерять на целевом компьютере. Измерения stage 4В не включают Flask,
HTTP, сеть, JSON text encoding и конкурентную нагрузку и не являются SLA.

Внешние датасеты находятся в [data/external/](data/external/). Их можно
загрузить заново командой:

```bash
python app/analysis/real_data.py --destination data/external
```

## Разделение ответственности

Аналитическая часть отвечает за preprocessing, детекторы, метрики, benchmark,
тесты и JSON-контракт. Веб-часть отвечает за Flask routes, интерфейс, SQLite,
CRON и systemd. Flask должен вызывать `AnalysisService`, не включая алгоритмы
непосредственно в HTTP-обработчики.
