# Контракт аналитического слоя

Документ описывает интерфейс между аналитической частью проекта и веб-частью
на Flask. Аналитический слой не зависит от Flask, HTTP, SQLite или systemd.

## 1. Точка входа

Основной фасад — `AnalysisService`:

```python
from app.analysis.service import AnalysisService

service = AnalysisService()
payload = service.analyze(records)
```

По умолчанию используется профиль `fast`. Для выбора более точных, но более
дорогих алгоритмов можно передать профиль `quality`:

```python
fast_service = AnalysisService(profile="fast")
quality_service = AnalysisService(profile="quality")
```

Профили имеют следующий состав:

| Профиль | Аномалии | Structural changes | Назначение |
|---|---|---|---|
| `fast` | MAD, threshold `3.5` | PELT `l2`, dynamic penalty | основной MVP/default |
| `quality` | IQR, multiplier `1.5` | PELT `rbf`, penalty `5.0` | offline или более точный режим; пропуски отклоняются; максимум `1200` наблюдений после preprocessing |

Профиль не меняет формат ответа. В `fast` используется интерполяция пропусков,
а в `quality` по умолчанию используется строгая политика `reject`: ряд с
пропусками отклоняется до запуска детекторов. Название профиля и фактический
`fill_method` возвращаются в metadata. Если передан пользовательский
`AnalysisPipeline`, он считается полностью настроенным, поэтому одновременно
передавать `profile` или `fill_method` в `AnalysisService` нельзя.

### Политика выбора профиля

`fast` является обязательным default для MVP и веб-запросов без явно указанного
профиля. Он использует MAD и PELT `l2`. Существующие production-like runtime
benchmark измеряют отдельные конфигурации детектора PELT, а не полный путь
текущего `fast` через `AnalysisService`, поэтому их результаты не являются
гарантией времени ответа веб-приложения.

У PELT `l2` с dynamic penalty есть ограничение: penalty `max(log(n), 1)` не
масштабируется вместе со значениями ряда, тогда как `l2`-стоимость использует
квадраты отклонений. Поэтому умножение всех значений на 10 или 100 может
изменить найденное разбиение. В `fast` не выполняется автоматическая
нормализация: перед вызовом сервиса следует использовать сопоставимые единицы
измерения или явно выбрать собственную политику масштабирования.

`quality` включается только явным аргументом `profile="quality"`. Он использует
IQR и PELT RBF и предназначен для offline-анализа, когда важнее чувствительность
к изменениям распределения, чем минимальная latency. PELT RBF не следует
автоматически назначать для длинных online-рядов: его runtime на `n=2400` уже
составил около 21 секунды.

Для защиты веб-приложения от длительного расчёта профиль `quality` принимает не
более `1200` наблюдений после preprocessing. Если регуляризация или сохранение
внеплановых timestamp увеличивает ряд сверх этого значения, сервис возвращает
ошибку `INPUT_TOO_LONG` и не запускает детекторы. Профиль `fast` этим ограничением
не обладает.

Автоматическое переключение профиля по длине ряда пока не вводится. Это сохраняет
предсказуемость API: один и тот же аргумент `profile` всегда выбирает один и тот
же набор алгоритмов. Решение может быть пересмотрено после отдельного benchmark
на целевой инфраструктуре веб-приложения.

### Политика пропусков

`TimeSeriesPreprocessor` поддерживает следующие значения `fill_method`:

- `interpolate` — линейная интерполяция по времени;
- `ffill` — заполнение предыдущим наблюдением;
- `bfill` — заполнение следующим наблюдением;
- `reject` — немедленная ошибка `INVALID_VALUES`, если есть пропуски;
- `none` — оставить пропуски без заполнения для специализированного внешнего
  сценария.

`AnalysisService(fill_method=...)` позволяет явно выбрать политику. Вызов
`AnalysisService(profile="quality")` автоматически использует `reject`, если
политика не задана отдельно. Это предотвращает молчаливое сглаживание
потенциальной аномалии в строгом профиле.

Режим `none` сохраняет пропуски при самостоятельном вызове
`TimeSeriesPreprocessor`. Полный `AnalysisPipeline` не передаёт такие значения
детекторам: если после preprocessing остались пропуски, `AnalysisService`
возвращает `INVALID_VALUES` с их количеством и первыми позициями. Поэтому
`AnalysisService(fill_method="none")` успешно выполняется только для ряда без
пропущенных значений.

Метод `analyze` принимает либо:

1. последовательность словарей, полученную из JSON;
2. `pandas.DataFrame`, если данные уже были подготовлены веб-слоем.

Для веб-приложения рекомендуется передавать последовательность словарей.

## 2. Формат входных данных

Каждая запись должна содержать две колонки:

```json
{
  "timestamp": "2024-01-01T00:00:00",
  "value": 10.5
}
```

### Политика разбора timestamp

По умолчанию сервис принимает ISO 8601 и уже созданные объекты
`datetime.datetime` или `pandas.Timestamp`. Неоднозначные даты вроде
`03.04.2024` и числовые timestamp без явной единицы отклоняются с кодом
`INVALID_TIMESTAMP`.

Для формата `день.месяц.год` формат передаётся явно:

```python
service = AnalysisService(timestamp_format="%d.%m.%Y")
```

Для Unix timestamp необходимо указать единицу `s` или `ms`:

```python
seconds_service = AnalysisService(timestamp_unit="s")
milliseconds_service = AnalysisService(timestamp_unit="ms")
```

Числовые строки, например `"1712102400"`, считаются Unix timestamp только
при заданном `timestamp_unit`. Без него они отклоняются. Параметры
`timestamp_format` и `timestamp_unit` взаимоисключающие, чтобы один вход не
мог трактоваться двумя разными способами. Это не меняет формат успешного
JSON-ответа.

После преобразования значения проверяются на конечность. `inf` и `-inf`
отклоняются с кодом `INVALID_VALUES`; обычные `NaN` по-прежнему обрабатываются
политикой профиля: интерполируются в `fast` и отклоняются в `quality`.

Полный запрос может содержать несколько записей:

```json
[
  {"timestamp": "2024-01-01T00:00:00", "value": 10.0},
  {"timestamp": "2024-01-01T01:00:00", "value": 10.4},
  {"timestamp": "2024-01-01T02:00:00", "value": 10.2}
]
```

Обработка выполняется в следующем порядке:

1. преобразование записей в `DataFrame`;
2. проверка дат и числовых значений;
3. сортировка по времени;
4. объединение дубликатов timestamp усреднением;
5. обработка пропусков согласно `fill_method`;
6. обнаружение точечных аномалий методом modified MAD z-score;
7. обнаружение structural changes алгоритмом PELT.

При `fill_method="interpolate"` и других режимах, которые заполняют
пропуски, сервис сохраняет происхождение восстановленных значений в metadata.
`imputed_mask` выровнен с подготовленным рядом из поля `data`: значение
`true` означает, что соответствующая позиция была пропущена во входе и затем
заполнена. При самостоятельном preprocessing с `fill_method="none"` все
элементы маски равны `false`; полный pipeline отклоняет оставшиеся пропуски до
запуска детекторов. При `fill_method="reject"` ряд с пропусками отклоняется ещё
на этапе preprocessing.

Для timestamp действует явное правило timezone: полностью naive ряд и ряд,
где все значения используют одну timezone, разрешены. Смесь naive и aware
timestamp, а также несколько разных timezone в одном ряду отклоняются с кодом
`INVALID_TIMESTAMP`; автоматического перевода naive дат в UTC нет.
Внешний NAB adapter использует ту же строгую политику: смешанные timezone в CSV
или в anomaly windows отклоняются до запуска benchmark с явной ошибкой adapter.

## 3. Пользовательские имена колонок

Если входные колонки называются иначе, их можно указать при создании сервиса:

```python
service = AnalysisService(
    timestamp_column="date",
    value_column="metric",
)

payload = service.analyze(
    [
        {"date": "2024-01-01", "metric": 10.0},
        {"date": "2024-01-02", "metric": 11.0},
    ]
)
```

При передаче пользовательского `AnalysisPipeline` значения `timestamp_column`
и `value_column` в `AnalysisService` должны совпадать с именами колонок в
`pipeline.preprocessor`. Несогласованная конфигурация отклоняется при создании
сервиса, включая случаи, которые ранее могли работать только при
`include_data=False`.

Во внешнем JSON ответе имена полей остаются стабильными: `timestamp` и
`value`.

## 4. Параметр `include_data`

По умолчанию результат содержит подготовленный временной ряд:

```python
payload = service.analyze(records, include_data=True)
```

Если веб-интерфейсу нужны только найденные события, данные можно исключить:

```python
payload = service.analyze(records, include_data=False)
```

Это уменьшает размер ответа для длинных временных рядов.

### Нормализация JSON-значений

Сериализатор рекурсивно преобразует значения, которые могут появиться в
результате аналитики или metadata:

- numpy-скаляры преобразуются в стандартные Python-типы;
- numpy-массивы преобразуются во вложенные JSON-списки;
- `NaN`, `Infinity`, `-Infinity`, `pd.NA` и `NaT` становятся `null`;
- `pandas.Timestamp`, `datetime`, `date` и `numpy.datetime64` становятся
  ISO-строками.

Неподдерживаемый тип вызывает `TypeError`, чтобы некорректное значение не было
молча потеряно при формировании ответа.

## 5. Формат успешного ответа

```json
{
  "data": [
    {
      "timestamp": "2024-01-01T00:00:00",
      "value": 10.0
    }
  ],
  "anomalies": {
    "items": [
      {
        "index": 5,
        "timestamp": "2024-01-01T05:00:00",
        "value": 42.0,
        "score": 8.31
      }
    ],
    "method": "mad",
    "threshold": 3.5
  },
  "change_points": {
    "items": [
      {
        "index": 100,
        "timestamp": "2024-01-05T04:00:00"
      }
    ],
    "method": "pelt",
    "parameters": {
      "model": "l2",
      "penalty": 4.6,
      "penalty_mode": "dynamic",
      "penalty_lambda": null,
      "scale_source": "not_applicable",
      "min_size": 2,
      "sample_count": 200
    }
  },
  "metadata": {
    "missing_timestamps": [],
    "imputed_mask": [false],
    "imputed_indices": [],
    "imputed_count": 0,
    "is_regular": true,
    "frequency": null,
    "gap_count": 0,
    "largest_gap_seconds": 3600.0,
    "was_regularized": false,
    "duplicate_group_count": 0,
    "duplicate_row_count": 0,
    "duplicate_timestamps": [],
    "duplicate_details": [],
    "fill_method": "interpolate",
    "anomaly_count": 1,
    "change_point_count": 1,
    "profile": "fast"
  }
}
```

### Индексы событий

`index` — позиционный индекс в подготовленном временном ряду, а не исходный
индекс pandas. Поэтому после сортировки, регуляризации и удаления дубликатов
индексы относятся к данным из поля `data`.

`duplicate_group_count` показывает число timestamp-групп, в которых было две
или более исходных строк. `duplicate_row_count` показывает число объединённых
строк сверх одной строки на группу, а `duplicate_timestamps` содержит
timestamps таких групп. Значения в каждой группе по-прежнему объединяются
средним; эти поля делают потенциальную потерю точечного пика наблюдаемой для
клиента и экспериментов.

`duplicate_details` содержит подробную статистику для каждой группы с двумя и
более строками:

```json
[
  {
    "timestamp": "2024-01-01T01:00:00",
    "count": 2,
    "mean": 10.0,
    "minimum": 0.0,
    "maximum": 20.0,
    "std": 14.1421356237
  }
]
```

`count` — число исходных строк в группе. `mean`, `minimum`, `maximum` и `std`
считаются по доступным числовым значениям до заполнения пропусков; `std` —
выборочное стандартное отклонение с `ddof=1`. Если статистику невозможно
вычислить из-за отсутствия значений, в JSON возвращается `null`. Для
детекторов каноническим значением остаётся `mean`, поэтому подробная
статистика делает возможное сглаживание пика наблюдаемым, но не меняет
результаты текущих алгоритмов.

`imputed_mask` имеет ту же длину и порядок, что и `data`. Поле
`imputed_indices` содержит позиционные индексы элементов маски со значением
`true`, а `imputed_count` равен числу таких элементов. Эти поля позволяют
клиенту отличить исходное наблюдение от значения, восстановленного на этапе
preprocessing, не меняя результаты детекторов.

`is_regular` описывает подготовленный ряд, который получает детектор. Он равен
`true`, если все последовательные интервалы между timestamp имеют одинаковую
длительность в секундах. `gap_count` — число интервалов, которые больше
минимального наблюдаемого шага, а `largest_gap_seconds` — максимальная
длительность интервала. Для ряда из одной точки `is_regular=true`,
`gap_count=0` и `largest_gap_seconds=0.0`.

`frequency` содержит явно заданную пользователем частоту регуляризации или
`null`, если частота не задавалась. Эти поля диагностируют временную структуру,
но не изменяют нерегулярный ряд автоматически. Индексы событий остаются
позиционными индексами подготовленного `data`.

### Интерпретация аномалий

Для каждой точечной аномалии возвращаются:

- `value` — значение ряда;
- `score` — модифицированный MAD z-score;
- `threshold` — порог срабатывания.

Modified MAD z-score вычисляется как:

\[
z_i = 0.67448975 \cdot \frac{x_i - \operatorname{median}(x)}{MAD(x)},
\]

где `MAD` — медиана абсолютных отклонений от медианы ряда. Аномалией
считается точка, для которой `|z_i| >= threshold`.

### Интерпретация structural changes

`change_points.items` содержит точки начала новых сегментов. Последняя точка
ряда не считается structural change. `parameters` сохраняет фактически
использованные параметры PELT, включая эффективный penalty.

По умолчанию используется `penalty_mode="dynamic"` с penalty
`max(log(n), 1)`. Это сохраняет обратную совместимость с прежними вызовами.

Для PELT l2 можно явно включить экспериментальный режим
`penalty_mode="robust_scale"`:

\[
\beta = \lambda \hat{\sigma}^{2}\log(n),
\qquad
\hat{\sigma}=1.4826\cdot MAD(x).
\]

В этом режиме `penalty_lambda` по умолчанию равен `1.0`. Явный числовой
`penalty` с `robust_scale` запрещён, чтобы не было двух конкурирующих правил
расчёта штрафа. Явный `penalty` по-прежнему разрешён в режиме `dynamic`.

Если `MAD=0`, используется `std` как fallback. Для полностью константного
ряда используется dynamic penalty. Для очень коротких рядов применяется
положительный floor `max(log(n), 1)`, чтобы penalty не стал нулевым. Поле `scale_source` показывает фактически
использованный источник: `mad`, `std_fallback`, `dynamic_fallback` или
`not_applicable`.

## 6. Ошибки аналитического слоя

Некорректные входные данные приводят к `AnalysisInputError`:

```python
from app.analysis.errors import AnalysisInputError

try:
    payload = service.analyze(records)
except AnalysisInputError as error:
    error_payload = error.to_dict()
```

Формат ошибки:

```json
{
  "error": {
    "code": "INVALID_VALUES",
    "message": "Value column contains non-numeric values",
    "details": {
      "column": "value",
      "invalid_count": 1,
      "invalid_positions": [0]
    }
  }
}
```

Коды представлены Enum `AnalysisErrorCode` из
[errors.py](../app/analysis/errors.py). В JSON они сериализуются как строки:

| Код | Причина |
| --- | --- |
| `INVALID_RECORDS` | вход не является последовательностью записей или запись не является mapping |
| `EMPTY_TIME_SERIES` | передан пустой ряд |
| `MISSING_COLUMNS` | отсутствует `timestamp` или `value` |
| `INVALID_TIMESTAMP` | дата отсутствует или не преобразуется в timestamp |
| `INVALID_VALUES` | значение нечисловое или пропуск не удалось заполнить |
| `INVALID_FREQUENCY` | задана некорректная частота регуляризации |
| `INPUT_TOO_LONG` | профиль `quality` получил более `1200` наблюдений после preprocessing |
| `INVALID_TIME_SERIES` | резервный общий код для прочих ошибок временного ряда |

Поле `details` содержит безопасную диагностическую информацию и не включает
исходные пользовательские значения:

| Код | Поля `details` |
| --- | --- |
| `INVALID_RECORDS` | `input_type`, `expected` или `invalid_positions`, `invalid_count`, `expected_record_type` |
| `EMPTY_TIME_SERIES` | `row_count` |
| `MISSING_COLUMNS` | `required_columns`, `missing_columns` |
| `INVALID_TIMESTAMP` | `column`, `invalid_count`, первые позиции `invalid_positions` |
| `INVALID_VALUES` | для нечислового значения: `column`, `invalid_count`, первые позиции `invalid_positions`; для `fill_method="reject"`: `column`, `fill_method`, `missing_count`, `missing_timestamps`; для оставшихся после preprocessing пропусков: `column`, `fill_method`, `remaining_missing_count`, первые `missing_positions` |
| `INVALID_FREQUENCY` | `frequency` |
| `INPUT_TOO_LONG` | `profile`, `max_observations`, `observed_observations` |

Списки позиций ограничены первыми десятью элементами, чтобы диагностическое
сообщение не разрасталось на больших входных данных.

Аналитический слой не выбирает HTTP-код. Flask может преобразовать ошибку,
например, в `400 Bad Request`:

```python
from flask import jsonify

try:
    payload = service.analyze(request.get_json())
except AnalysisInputError as error:
    return jsonify(error.to_dict()), 400

return jsonify(payload), 200
```

### Минимальный Flask-адаптер

Веб-слой может хранить два заранее созданных сервиса и выбирать профиль по
параметру запроса. Внутренние классы детекторов при этом не импортируются:

```python
from flask import Flask, jsonify, request

from app.analysis.errors import AnalysisInputError
from app.analysis.service import AnalysisService

app = Flask(__name__)
services = {
    "fast": AnalysisService(),
    "quality": AnalysisService(profile="quality"),
}


@app.post("/api/analyze")
def analyze():
    profile = request.args.get("profile", "fast")
    if profile not in services:
        return jsonify({
            "error": {
                "code": "INVALID_PROFILE",
                "message": "profile must be either 'fast' or 'quality'",
            }
        }), 400

    try:
        payload = services[profile].analyze(
            request.get_json(),
            include_data=False,
        )
    except AnalysisInputError as error:
        return jsonify(error.to_dict()), 400

    return jsonify(payload), 200
```

В этом примере `INVALID_PROFILE` проверяется веб-слоем, потому что это ошибка
параметра HTTP-запроса, а остальные ошибки входного временного ряда формирует
`AnalysisService`. Для запроса без `profile` используется `fast`; для
`/api/analyze?profile=quality` используется `quality`. Параметр
`include_data=False` уменьшает размер ответа, если веб-интерфейсу нужны только
события и metadata.

## 7. Граница ответственности участников

### Аналитическая часть

- валидация и preprocessing временного ряда;
- MAD и PELT;
- метрики и эксперименты;
- `AnalysisService`;
- формат результата и доменных ошибок;
- тесты аналитического контракта.

### Веб-часть

- HTTP routes;
- чтение JSON из запроса;
- преобразование `AnalysisInputError` в HTTP-ответ;
- Flask templates/API;
- SQLite, CRON и systemd.

## 8. Ограничения

- сервис предназначен для одного временного ряда за вызов;
- ряд должен содержать минимум несколько корректных наблюдений;
- значения должны быть числовыми после preprocessing;
- `include_data=True` может давать большой ответ для длинного ряда;
- параметры MAD и PELT по умолчанию подходят для MVP, но должны проверяться
  на benchmark из [notebooks/experiments.ipynb](../notebooks/experiments.ipynb).
