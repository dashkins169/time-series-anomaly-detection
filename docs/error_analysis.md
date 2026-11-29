# Критический анализ ошибок benchmark

Документ фиксирует разбор характерных ошибок аналитической части на уже
сохранённых результатах synthetic, NAB и TCPD benchmark. На этом этапе
алгоритмы и параметры не изменялись: используются frozen-настройки из
`RealBenchmarkConfig` и профилей pipeline.

Источники чисел:

- [synthetic anomaly summary](../data/results/synthetic_anomaly_overall_summary.csv);
- [synthetic change-point summary](../data/results/synthetic_change_point_overall_summary.csv);
- [NAB runs](../data/results/nab_runs.csv) и [NAB summary](../data/results/nab_summary.csv);
- [TCPD runs](../data/results/tcpd_runs.csv);
- [synthetic-selected real results](../data/results/real_synthetic_selected/);
- [runtime summary](../data/results/real_runtime_summary.csv);
- [stage 4В sensitivity и full-service runtime](../data/results/stage4v_v1/).

## Как интерпретируются ошибки

Для point anomalies используются precision, recall и F1:

\[
F_1 = \frac{2PR}{P + R}.
\]

Для NAB дополнительно используется time-aware score:

\[
NAB = 100 \cdot \frac{Raw - Null}{Perfect - Null}.
\]

Поэтому F1 и NAB отвечают на разные вопросы. F1 проверяет факт попадания в
истинную точку или окно, а NAB учитывает время detection и накопленный штраф за
false positive. Отрицательный normalized NAB score означает `Raw < Null`, то
есть выбранный detector получил меньшую weighted utility, чем null detector,
который не выдаёт тревог. Это не отрицательный F1 и не ошибка формулы.

Для TCPD `official_f1` использует сопоставление change points в пределах
`tolerance`, а `covering` сравнивает получившиеся сегменты целиком. Высокий
recall не означает хорошую сегментацию, если detector создаёт много лишних
границ.

## NAB: ambient temperature

Истинные окна после позиционного преобразования:

```text
[3540, 3902], [5999, 6361]
```

| Метод | Предсказания | Ложные точки вне окон | Первое попадание в окнах | Standard NAB |
|---|---:|---:|---|---:|
| MAD | 0 | 0 | нет | 0.000 |
| IQR | 35 | 8 | 3702, 6174 | 72.152 |
| Rolling MAD | 335 | 305 | 3574, 6072 | -609.538 |

Для MAD:

```text
median = 71.858
MAD = 2.937
max modified z-score = 3.307
threshold = 3.5
```

Следовательно, `3.307 < 3.5`, и detector закономерно не выдаёт ни одной
точки. Это не ошибка реализации: threshold делает MAD слишком консервативным
для данного ряда.

IQR находит оба окна, но поздно: задержка первого попадания составляет 162 и
175 наблюдений. Rolling MAD обнаруживает окна раньше, но 305 из 335 предсказаний
находятся вне истинных окон. Именно поэтому его NAB score отрицательный.

График: [ambient + IQR](../data/results/figures/nab_ambient_temperature_system_failure_iqr.png).

## NAB: machine temperature

Для ряда с четырьмя окнами получены следующие результаты:

| Метод | Предсказания | Ложные точки вне окон | Standard NAB |
|---|---:|---:|---:|
| MAD | 1746 | 620 | -654.220 |
| IQR | 2294 | 961 | -1085.306 |
| Rolling MAD | 857 | 762 | -881.252 |

IQR имеет лучший point-wise F1 (`0.584` против `0.561` у MAD), но худший NAB.
Причина — большее число ложных тревог. Это пример, который важно показать на
защите: выбор метода по одной метрике приводит к другому выводу, чем выбор по
time-aware operational score.

## TCPD: bank

Экспертная разметка `bank` не содержит change points:

```text
annotation_union = []
```

При одинаковом penalty `5.0`:

| Метод | Предсказания | Aggregate F1 | Official F1 | Covering |
|---|---:|---:|---:|---:|
| PELT l2 | 0 | 1.000 | 1.000 | 1.000 |
| PELT RBF | 15 | 0.000 | 0.118 | 0.182 |

PELT RBF интерпретирует повторяющиеся локальные изменения уровня как изменения
распределения. На этом контрольном ряду RBF даёт false positive. Ненулевой
`official_f1` возникает из-за TCPDBench-совместимой технической границы `0`,
тогда как aggregate F1 по внутренним событиям равен нулю. Covering измеряет
сходство сегментаций и поэтому также может быть ненулевым. Эти метрики нельзя
подменять друг другом.

График RBF: [bank + PELT RBF](../data/results/figures/tcpd_bank_pelt_rbf.png).

## TCPD: construction

Union экспертных точек равен `[136, 192, 193, 205, 217]`.

| Метод | Предсказания | Official precision | Official recall | Official F1 | Covering |
|---|---:|---:|---:|---:|---:|
| PELT l2 | 63 | 0.094 | 1.000 | 0.171 | 0.034 |
| PELT RBF | 5 | 0.500 | 0.867 | 0.634 | 0.385 |

PELT l2 выдаёт границы почти через каждые пять наблюдений. Он получает высокий
recall, потому что среди 63 точек находятся близкие к разметке позиции, но
precision и covering низкие. RBF теряет часть экспертных точек, зато строит
значительно более компактную сегментацию.

График: [construction + PELT RBF](../data/results/figures/tcpd_construction_pelt_rbf.png).

## TCPD: jfk passengers

Union экспертных точек равен `[296, 299, 302, 326, 382]`.

| Метод | Предсказания | Official precision | Official recall | Official F1 | Covering |
|---|---:|---:|---:|---:|---:|
| PELT l2 | 93 | 0.064 | 1.000 | 0.120 | 0.021 |
| PELT RBF | 4 | 0.400 | 0.633 | 0.490 | 0.606 |

Здесь RBF также устраняет переобнаружение, но пропускает часть экспертных
точек. Высокий covering (`0.606`) показывает, что сегменты в среднем описаны
лучше, хотя point-wise recall не максимален.

График: [jfk passengers + PELT RBF](../data/results/figures/tcpd_jfk_passengers_pelt_rbf.png).

## Компромисс качество/runtime

По [runtime summary](../data/results/real_runtime_summary.csv) средний median
runtime на TCPD составляет:

| Метод | Средний median runtime |
|---|---:|
| Window | 2.457 ms |
| BinSeg | 6.307 ms |
| PELT l2 | 6.867 ms |
| PELT RBF | 7.874 ms |

Для synthetic benchmark PELT RBF даёт лучший F1, но scaling-оценка показывает
наиболее быстрый рост runtime у RBF. Поэтому его разумно использовать в
`quality`-профиле для offline-анализа, но не назначать безусловным default для
веб-запросов.

## Выводы для архитектуры и защиты

1. `fast` остаётся обоснованным MVP-профилем и не использует самый дорогой
   detector, но сам профиль не предоставляет гарантированного latency.
2. `quality` оправдан для анализа сложных распределительных изменений, но
   результат зависит от типа ряда.
3. Ни один метод нельзя объявить универсальным лидером по всем датасетам.
4. Для комиссии нужно показывать одновременно F1, official score или covering
   и runtime.
5. Detector-only и full-service runtime следует показывать раздельно;
   результаты обоих уровней приведены ниже.

## Production-like runtime benchmark

Чтобы не запускать дорогой PELT RBF без оценки риска, сначала были проверены
быстрые методы на рядах длиной `5000` и `10000`. Для каждой длины использовались
3 seed и 3 повтора на одинаковых синтетических входах. Результаты сохранены в
[production_runtime](../data/results/production_runtime/).

| Метод | n=5000 | n=10000 |
|---|---:|---:|
| PELT l2 | 0.112 s | 0.341 s |
| Window | 0.020 s | 0.039 s |

При удвоении длины ряда runtime PELT l2 вырос примерно в 3.0 раза, а Window —
примерно в 2.0 раза. Оба метода остаются быстрее одной секунды на `n=10000`.

Это detector-only наблюдение поддерживает дальнейшее рассмотрение PELT l2 и
Window для latency-sensitive сценариев, но не гарантирует время всего сервиса.
PELT RBF не запускался на этих длинах: предыдущий benchmark уже измерил около
`21 s` на `n=2400`, поэтому его запуск на `n=5000` без отдельного ограничения
времени не был бы оправдан. Это ограничение явно фиксируется, а не заменяется
непроверенной экстраполяцией.

## Sensitivity точечных аномалий

В stage 4В использовались 20 seed, длина 300 и frozen-параметры MAD 3.5, IQR
1.5 и Rolling MAD 5 с окном 7. Для изолированных аномалий pooled F1 изменялся с
амплитудой следующим образом:

| Амплитуда | MAD | IQR | Rolling MAD |
|---|---:|---:|---:|
| 3σ | 0.494 | 0.511 | 0.122 |
| 5σ | 0.902 | 0.727 | 0.246 |
| 8σ | 0.945 | 0.727 | 0.394 |

MAD стал надёжнее при увеличении амплитуды и сохранил мало FP — по 7 на все 20
запусков каждого isolated-сценария. IQR нашёл все 5σ/8σ события, но имел по 45
FP. Rolling MAD дал 140 FP в каждом isolated-сценарии и низкий F1.

На рядах без размеченных событий общее число FP составило:

| Сценарий | MAD | IQR | Rolling MAD |
|---|---:|---:|---:|
| stationary | 7 | 47 | 139 |
| trend | 0 | 2 | 140 |
| seasonality | 0 | 0 | 197 |

Это показывает чувствительность конкретной локальной конфигурации Rolling MAD
к тренду и сезонности. Эксперимент ограничен нормальным шумом, длиной 300 и
20 seed; он не доказывает универсальное превосходство глобальных методов.

## Runtime полного `fast`

Stage 4В отдельно измеряет полный вызов
`AnalysisService(profile="fast").analyze(records, include_data=True)`. После
одного warm-up выполнялось десять повторов. На `n=2400` медианы составили 453.9
ms для stationary, 305.2 ms для one shift, 216.0 ms для multiple shifts и
235.3 ms для trend. Максимумы составили соответственно 503.8, 339.0, 248.1 и
351.5 ms.

Измерение включает DataFrame, preprocessing, MAD, PELT и построение Python-
ответа, но не Flask, HTTP, сеть, JSON text encoding, базу данных или конкурентную
нагрузку. Оно выполнено на одном macOS ARM64 компьютере; значения нельзя
переносить на production как SLA. Наблюдаемый разброс, например p95 126.6 ms
против median 55.1 ms для stationary `n=600`, также показывает влияние текущей
нагрузки машины.
