# Реальные данные: минимальный профиль

На первом этапе используются небольшие подмножества двух официальных наборов:

- [Numenta Anomaly Benchmark](https://github.com/numenta/NAB) для точечных
  аномалий;
- [Turing Change Point Dataset](https://github.com/alan-turing-institute/TCPD)
  для структурных изменений.

## Выбранные данные

Из NAB загружаются три ряда из `realKnownCause`:

- `ambient_temperature_system_failure.csv`;
- `machine_temperature_system_failure.csv`;
- `ec2_request_latency_system_failure.csv`.

Также загружается официальный `labels/combined_windows.json`. В NAB аномалии
заданы временными окнами, поэтому на следующем этапе нужно явно определить,
как переводить окно `[start, end]` в разметку наблюдений для наших метрик.

Из TCPD загружаются десять одномерных рядов:

```text
bank, jfk_passengers, brent_spot, centralia, co2_canada,
construction, gdp_argentina, gdp_croatia, nile, well_log
```

Разметка TCPD находится в `annotations.json`. Для каждого выбранного ряда
сохраняются пять annotator-разметок. Индексы TCPD начинаются с нуля, поэтому
при переводе в формат проекта нельзя молча сдвигать позиции на единицу.

## Загрузка

Из корня проекта выполняется:

```bash
python -m app.analysis.real_data
```

По умолчанию файлы сохраняются в `data/external/`. Для повторного скачивания:

```bash
python -m app.analysis.real_data --overwrite
```

Загрузчик проверяет, что:

- NAB CSV имеет колонки `timestamp` и `value`;
- JSON-разметка NAB является объектом;
- TCPD-ряд одномерный и содержит согласованные `n_obs`, временной индекс и
  значения;
- TCPD `time.index` строго возрастает и не содержит дубликатов, поскольку
  annotator-разметка задаётся позиционными индексами;
- для каждого выбранного TCPD-ряда присутствуют ровно пять annotator-разметок.

Сырые внешние данные не должны изменять алгоритмы из `app/analysis/`. Сначала
они проходят проверку формата, затем отдельным этапом будут преобразованы в
таблицы, совместимые с preprocessing и change-point метриками.

## Контракты адаптеров

Модуль `app/analysis/real_data_adapters.py` использует два явных dataclass:

- `NABAnomalyDataset` содержит DataFrame, исходные интервалы аномалий и
  рассчитанные индексы аномальных наблюдений;
- `TCPDChangePointDataset` содержит DataFrame, исходные индексы наблюдений и
  mapping из пяти annotator ID в кортежи change-point индексов.

`NABAnomalyDataset.anomaly_indices` относится только к исходному DataFrame
`dataset.data`, который возвращает адаптер. Это raw positional index space:
индексы вычисляются после сортировки по timestamp, но до project
preprocessing. Если preprocessing объединяет дубликаты, удаляет пропуски или
добавляет регулярные timestamps, длина и позиции ряда могут измениться.

Поэтому для метрик после preprocessing источником истины остаются
`anomaly_windows`. Их нужно повторно перевести в позиции подготовленного
DataFrame через `nab_timestamp_windows_to_indices`. Например, два исходных
наблюдения с одинаковым timestamp могут иметь raw-индексы `0` и `1`, а после
объединения соответствовать одному prepared-индексу `0`. Нельзя переносить
`anomaly_indices` в подготовленный ряд напрямую.

Для TCPD дата `1970-01-01 + index дней` является техническим timestamp для
общего интерфейса pipeline. Она не интерпретируется как реальная календарная
дата: исходные позиции сохраняются отдельно в `time_indices`. Неупорядоченный
или повторяющийся `time.index` отклоняется адаптером. Иначе preprocessing мог
бы отсортировать значения по техническому timestamp, а annotator-разметка
осталась бы привязана к старому порядку наблюдений.

Границы NAB-интервалов считаются включительными. Например, для окна
`[01:00, 02:00]` и почасового ряда аномальными будут индексы наблюдений с
временами `01:00` и `02:00`.

## Метрики внешних данных

Модуль `app/analysis/real_metrics.py` содержит отдельные протоколы для двух
типов разметки.

Для NAB функция `evaluate_nab_metrics` возвращает:

- `index_based` — точечное сравнение индексов через существующий
  `evaluate_anomalies`;
- `event_based` — оконное сравнение. Сначала соседние предсказанные индексы
  объединяются в один интервал, затем интервалы сопоставляются с истинными
  окнами один-к-одному по пересечению.

Anomaly windows задаются inclusive-интервалами `(start, end)`. Они должны быть
отсортированы по `start` и не пересекаться. Соседние окна, например `(1, 2)` и
`(3, 4)`, допустимы, поскольку не имеют общего индекса.

- `official` — официальный time-aware NAB score для трёх application profiles:
  `standard`, `reward_low_fp_rate` и `reward_low_fn_rate`. Каждый профиль
  содержит `raw_score`, `null_score`, `perfect_score` и
  `normalized_score`.

Официальный score реализован для бинарных результатов текущих детекторов:
предсказанный индекс получает anomaly score `1`, остальные индексы — `0`, что
эквивалентно фиксированному threshold внутри `(0, 1]`. Для каждой anomaly
window сохраняется только максимальный вклад одного обнаружения. Раннее
обнаружение получает больший вклад по scaled sigmoid-функции, а ложные
срабатывания после окна накапливают отрицательный вклад. Первые 15% ряда
исключаются как NAB probationary period.

Нормализация повторяет NAB: `0` соответствует null detector без предсказаний,
а `100` — perfect detector, который обнаруживает каждое окно на его левой
границе. Поэтому score может быть отрицательным, если ложные тревоги делают
результат хуже null baseline. Прежние `index_based` и `event_based` сохранены,
поскольку они нужны для сравнения F1-протокола с официальной time-aware
метрикой.

Для score-based протокола детекторы дополнительно возвращают полный вектор
`score_series`, то есть score каждой позиции ряда, а не только обнаруженных
индексов. Функция `evaluate_nab_scores` применяет явно переданный threshold к
этому вектору и затем использует тот же time-aware scorer. Функция
`select_nab_threshold` предназначена только для tuning-выборки: подбор threshold
по evaluation-разметке создал бы data leakage. В текущем real benchmark
используются замороженные threshold из `RealBenchmarkConfig`, поэтому score-based
результаты не оптимизируются на тех же NAB-окнах, на которых оцениваются.

### Независимая проверка по официальному NAB

В проект добавлен опциональный differential-тест
`tests/test_nab_reference.py`. Он не импортирует NAB в рабочий код и не добавляет
его в зависимости проекта. Если официальный репозиторий Numenta NAB уже скачан
локально, проверку можно запустить так:

```bash
NAB_REFERENCE_PATH=/path/to/NAB pytest -q tests/test_nab_reference.py
```

Тест сравнивает raw score нашей реализации с `nab/sweeper.py` на фиксированном
ряду и во всех трёх cost profiles. Reference-код NAB документирует входные
anomaly scores в диапазоне `[0, 1]`, поэтому fixture соблюдает это ограничение.
Это именно проверка формулы time-aware scoring. Она не означает, что score MAD
или IQR автоматически нормализован в `[0, 1]`: в нашем benchmark исходные score
и frozen threshold сохраняются без искусственного масштабирования.

Для scores выше `1` используется отдельная внутренняя проверка эквивалентности:
после применения фиксированного threshold результат сравнивается с бинарным
протоколом по тем же индексам. Это подтверждает обработку реальных MAD/IQR
scores, но не расширяет официальный входной контракт NAB.

Например, предсказания `[10, 11, 12, 30]` превращаются в два события
`[10, 12]` и `[30, 30]`. Поэтому продолжительный сигнал внутри одного окна не
штрафуется за каждое наблюдение, но отдельное лишнее событие считается FP.

Для перевода исходных timestamp-окон адаптеров в индексные окна используется
`nab_timestamp_windows_to_indices`. Функция возвращает именно позиции строк
подготовленного DataFrame, поэтому результат не зависит от его исходных labels
индекса.

Для TCPD функция `evaluate_tcpd_metrics` возвращает:

- `per_annotator` — отдельные `DetectionMetrics` для каждой экспертной
  разметки;
- `mean_precision`, `mean_recall`, `mean_f1` — простые средние по экспертам;
- `aggregate_precision`, `aggregate_recall`, `aggregate_f1` — прежняя
  проектная агрегация: precision относительно объединения экспертных точек,
  среднее recall по экспертам и их гармоническое среднее;
- `official_precision`, `official_recall`, `official_f1` — boundary-aware
  TCPDBench-протокол. В каждую разметку и в предсказания добавляется точка `0`,
  после чего истинные точки сопоставляются с ближайшими неиспользованными
  предсказаниями в пределах `tolerance`. Формула соответствует
  [реализации TCPDBench](https://raw.githubusercontent.com/alan-turing-institute/TCPDBench/master/analysis/scripts/metrics.py);
- `covering` — среднее сходство разбиений ряда на сегменты.

Для covering ряд длины `T` разбивается полуинтервалами `[start, end)` с
техническими границами `0` и `T`. Для каждого истинного сегмента выбирается
максимальный Jaccard с предсказанным сегментом и результат взвешивается длиной
истинного сегмента. Это не то же самое, что F1 отдельных change-point
индексов: covering оценивает качество всей сегментации.

TCPD-адаптер проверяет, что annotation-индексы являются целыми и лежат внутри
ряда. После этой проверки корректные технические endpoints `0` и `T - 1`
удаляются из annotator-разметок: официальный TCPDBench удаляет такие точки до
расчёта F1 и covering, поскольку они не являются структурными изменениями.
Остальные индексы сохраняются без сдвига.

### Ряды без истинных structural changes

Официальные TCPDBench-метрики сохраняются без изменений, но итоговые таблицы
нельзя интерпретировать только по общему среднему. Если у всех annotator-ов
пустая разметка, ряд относится к группе `without_change_points`; иначе — к
`with_change_points`. Для такого разбиения используется
`summarize_tcpd_runs_by_annotation_status` из
`app.analysis.real_experiments`.

Функция агрегирует строки `tcpd_runs`, а не строки
`tcpd_annotator_runs`: пять экспертных разметок не считаются пятью
независимыми временными рядами. Для каждой группы выводятся число рядов,
число запусков, средний `official_f1` и средний `covering`.

Это нужно потому, что boundary-aware протокол добавляет техническую границу
`0`. Для пустой разметки и пустого предсказания получается идеальный score:
`T = {0}`, `X = {0}`, поэтому `precision = recall = F1 = 1`. Такой результат
соответствует TCPDBench, но не доказывает способность метода находить реальные
структурные изменения.

## Два протокола real benchmark

CSV-результаты TCPD были пересчитаны после перехода на boundary-aware протокол.
В них одновременно сохранены `aggregate_*` для сравнения с прежним проектным
протоколом и корректные `official_*`.

Модуль `app/analysis/real_experiments.py` запускает фиксированный набор
детекторов без настройки на тестовых реальных данных:

- NAB: MAD, IQR и Rolling MAD;
- TCPD: PELT `l2`, PELT `rbf`, Binary Segmentation и Window.

В проекте различаются две замороженные конфигурации:

- `real_original_fixed_v1` — исходный pilot benchmark: MAD `3.5`, IQR `1.5`,
  Rolling MAD `3.5` с окном `7` и общий penalty `5.0` для четырёх
  change-point методов;
- `real_synthetic_selected_v1` — отдельная конфигурация переноса параметров,
  выбранных только на synthetic tuning: MAD `3.5`, IQR `1.5`, Rolling MAD
  `5.0` с окном `7`, PELT `l2` `10.0`, PELT RBF `5.0`, BinSeg `10.0` и
  Window `10.0` с шириной `20`.

Исходные CSV в `data/results/` относятся к `real_original_fixed_v1` и не
перезаписываются вторым протоколом. Отдельный полный запуск synthetic-selected
конфигурации уже выполнен командой:

```bash
python scripts/run_real_synthetic_selected.py
```

Он сохранил четыре таблицы и [manifest](../data/results/real_synthetic_selected/manifest.json)
в [отдельном каталоге](../data/results/real_synthetic_selected/). Существующие
файлы защищены от случайной перезаписи. Manifest фиксирует источники параметров,
фактические настройки всех семи методов, 3 NAB- и 10 TCPD-рядов, версии Python
и зависимостей, preprocessing, метрики, tolerance и детерминированную seed
policy. Параметры не подбирались по NAB/TCPD-разметке.

Для каждого запуска сохраняются размер ряда, число предсказаний, метрики
качества и runtime. Результат представлен четырьмя DataFrame:

- `nab_runs` — одна строка на NAB-метод и ряд, включая binary и score-based raw
  и normalized score всех трёх официальных профилей;
- `nab_summary` — одна строка на метод с corpus-level нормализацией: сначала
  суммируются raw/null/perfect scores по всем выбранным рядам, затем считается
  один итоговый normalized score;
- `tcpd_runs` — одна строка на TCPD-метод и ряд с агрегированными метриками;
- `tcpd_annotator_runs` — отдельная строка для каждого annotator.

Пример запуска из Python:

```python
from app.analysis.real_experiments import run_real_benchmark

result = run_real_benchmark()
result.nab_runs
result.nab_summary
result.tcpd_runs
result.tcpd_annotator_runs
```

Сравнение NAB по среднему F1 трёх рядов и corpus-level standard NAB score:

| Метод | Конфигурация | Index F1 | Event F1 | Normalized NAB |
|---|---|---:|---:|---:|
| MAD | original | 0.2175 | 0.1661 | -263.785 |
| MAD | synthetic-selected | 0.2175 | 0.1661 | -263.785 |
| IQR | original | 0.2512 | 0.1835 | -468.557 |
| IQR | synthetic-selected | 0.2512 | 0.1835 | -468.557 |
| Rolling MAD | original | 0.0592 | 0.0174 | -617.161 |
| Rolling MAD | synthetic-selected | 0.0404 | 0.0239 | -331.778 |

У MAD и IQR параметры совпали, поэтому совпали и метрики. Повышение threshold
Rolling MAD с 3.5 до 5.0 уменьшило штраф NAB, то есть результат стал менее
отрицательным, но одновременно снизило index F1 и немного повысило event F1.
Это не является одновременным улучшением по всем критериям.

Средние TCPD-результаты по 10 рядам:

| Метод | Конфигурация | Official F1 | Aggregate F1 | Covering | Среднее число CP |
|---|---|---:|---:|---:|---:|
| PELT `l2` | original | 0.5105 | 0.4704 | 0.3014 | 41.5 |
| PELT `l2` | synthetic-selected | 0.5205 | 0.4812 | 0.3075 | 40.9 |
| BinSeg | original | 0.5101 | 0.4699 | 0.3024 | 41.6 |
| BinSeg | synthetic-selected | 0.5215 | 0.4806 | 0.3053 | 40.7 |
| Window | original | 0.6697 | 0.5744 | 0.5585 | 7.6 |
| Window | synthetic-selected | 0.6697 | 0.5744 | 0.5585 | 7.6 |
| PELT RBF | original | 0.6834 | 0.5924 | 0.5842 | 4.7 |
| PELT RBF | synthetic-selected | 0.6834 | 0.5924 | 0.5842 | 4.7 |

Penalty PELT `l2` и BinSeg изменился с 5 до 10 и дал небольшое описательное
улучшение средних значений. У PELT RBF penalty остался равен 5. Window получил
penalty 10, но на этих десяти рядах его predictions и метрики не изменились.
Из-за малого числа рядов эти различия не интерпретируются как статистически
значимые.

Original-артефакты: [NAB runs](../data/results/nab_runs.csv),
[NAB summary](../data/results/nab_summary.csv),
[TCPD runs](../data/results/tcpd_runs.csv) и
[annotator rows](../data/results/tcpd_annotator_runs.csv). Synthetic-selected
артефакты находятся в [real_synthetic_selected](../data/results/real_synthetic_selected/).

## Визуализация

Модуль `app/analysis/visualizations.py` строит PNG без запуска Jupyter и без
изменения исходных ноутбуков. Функция `generate_real_figures` по умолчанию
создаёт три NAB-графика с IQR и три TCPD-графика:

- `bank` с PELT `l2`;
- `brent_spot` с PELT RBF;
- `well_log` с PELT RBF.

Файлы сохраняются в `data/results/figures/`. На NAB показываются timestamp,
значение ряда, истинные окна и предсказанные точки. На TCPD используется
нулевой observation index, поскольку timestamp там технический; на графике
показываются все пять annotator-разметок и предсказания выбранного метода.

## Runtime benchmark

Функция `run_real_runtime_benchmark` из
`app/analysis/runtime_benchmark.py` измеряет только `detector.detect` на уже
подготовленных внешних рядах. После одного warm-up вызова выполняется 15
повторов для каждой пары «датасет — метод». Для каждой группы сохраняются
среднее, медиана, стандартное отклонение, min/max и два 95%-х интервала:
Student t для среднего и percentile bootstrap для среднего.

Полный запуск дал 49 групп и 735 измерений. Результаты находятся в:

- `data/results/real_runtime_runs.csv`;
- `data/results/real_runtime_summary.csv`.

Эти результаты позволяют сравнить фактическое время на выбранных реальных рядах.
Они не заменяют scaling-эксперимент: для вывода о росте стоимости при увеличении
длины ряда нужно отдельно фиксировать несколько значений `n`.
