# calories-oip-server

Сервер инференса по **[Open Inference Protocol v2](https://github.com/kserve/open-inference-protocol)** (REST) для табличной модели
[`panchsan123/calories-burned-predictor`](https://huggingface.co/panchsan123/calories-burned-predictor):
по 7 биометрическим признакам предсказывает, сколько килокалорий сожжено за тренировку.

```bash
docker run --rm -p 8080:8080 ghcr.io/vysotskiy-den/calories-oip-server:latest
```

| | |
|---|---|
| Образ | `ghcr.io/vysotskiy-den/calories-oip-server` (`latest`, `sha-<commit>`, `X.Y.Z` для тегов `vX.Y.Z`) |
| Платформы | `linux/amd64`, `linux/arm64` (один мультиплатформенный тег, обе собраны и протестированы нативно) |
| Порт | `8080` |
| Имя модели / версия | `calories` / `1` |
| Вход | `features`: `FP32`, `[-1, 7]` |
| Выход | `calories`: `FP32`, `[-1, 1]` (ккал) |
| Python-зависимости образа | `fastapi`, `uvicorn`, `onnx` (+ их транзитивные зависимости; `pip` удалён) |
| Размер | ≈ 71 МБ сжатый (в registry), ≈ 300 МБ распакованный |

## Содержание

1. [Модель](#модель)
2. [API](#api)
3. [Устойчивость к фаззингу](#устойчивость-к-фаззингу)
4. [Запуск локально](#запуск-локально)
5. [CI/CD](#cicd)
6. [Зависимости и SBOM](#зависимости-и-sbom)
7. [Нагрузочное тестирование](#нагрузочное-тестирование)
8. [Kubernetes (ДЗ2)](#kubernetes-дз2)
9. [Структура репозитория](#структура-репозитория)

## Модель

MLP `7 → 128 → 64 → 32 → 1` (ReLU), обучена на Kaggle-датасете «Calories Burned During Exercise»,
по карточке модели RMSE 1.79 ккал, R² 0.9992. Лицензия MIT.

| # | Признак | Единицы |
|---|---|---|
| 0 | `Gender` | 1 = мужчина, 0 = женщина |
| 1 | `Age` | лет |
| 2 | `Height` | см |
| 3 | `Weight` | кг |
| 4 | `Duration` | минут тренировки |
| 5 | `Heart_Rate` | уд/мин (средний пульс) |
| 6 | `Body_Temp` | °C |

**Почему модель пересобрана.** Опубликованный на HF `model.onnx` неполный: 3 из 8 тензоров весов вынесены во
внешний файл `model.onnx.data`, который автор не загрузил, поэтому модель как есть не загружается.
[`scripts/build_model.py`](scripts/build_model.py) воспроизводимо собирает рабочую версию
[`models/calories/1/model.onnx`](models/calories/1/model.onnx):

1. скачивает `model.onnx`, `best_model.pt`, `config.json` с HF на зафиксированной ревизии и сверяет SHA-256;
2. проверяет, что тензоры, которые *есть* в ONNX, побитово совпадают с `best_model.pt` (это одна и та же модель);
3. дописывает недостающие тензоры из `best_model.pt`;
4. встраивает в граф `StandardScaler` из `config.json` (`Sub` → `Div`), поэтому на вход подаются
   **сырые** признаки, а не нормированные;
5. сверяет результат с независимой реализацией на PyTorch: max |Δ| = 3·10⁻⁵ ккал на 256 случайных строках.

```bash
uv run --group convert python scripts/build_model.py   # результат побайтно воспроизводим
```

> Пример из карточки модели (`мужчина, 28, 175, 72, 30, 145, 40.5`) обещает «~260.4 kcal», но опубликованные веса
> дают **323.8** и в PyTorch, и в ONNX: число в карточке устарело.

**Инференс без onnxruntime.** `onnxruntime` нет в списке разрешённых библиотек, поэтому граф исполняется
небольшим NumPy-исполнителем ([`app/runtime.py`](app/runtime.py)): `Gemm`, `MatMul`, `Add`, `Sub`, `Mul`, `Div`,
`Relu`, `Identity`. Модель загружается и валидируется через `onnx` (`onnx.checker`, `full_check`). При старте
исполнитель сверяется с эталонной реализацией `onnx.reference`, а для графа с другими операторами сервер сам
переключится на `onnx.reference.ReferenceEvaluator`. Тесты сверяют результат с `onnxruntime` (вне образа).

## API

Все эндпоинты Open Inference Protocol v2 (REST). Интерактивная документация доступна по `/docs`, схема по `/openapi.json`.

| Метод | Путь | Ответ |
|---|---|---|
| GET | `/v2/health/live` | `{"live": true}` |
| GET | `/v2/health/ready` | `{"ready": true}` |
| GET | `/v2` | метаданные сервера |
| GET | `/v2/models/calories` | метаданные модели (сигнатура) |
| GET | `/v2/models/calories/versions/1` | то же для версии |
| GET | `/v2/models/calories/ready` | `{"name": "calories", "ready": true}` |
| GET | `/v2/models/calories/versions/1/ready` | то же для версии |
| POST | `/v2/models/calories/infer` | инференс |
| POST | `/v2/models/calories/versions/1/infer` | инференс конкретной версии |

```bash
$ curl -s localhost:8080/v2/models/calories
{"name":"calories","versions":["1"],"platform":"onnx",
 "inputs":[{"name":"features","datatype":"FP32","shape":[-1,7]}],
 "outputs":[{"name":"calories","datatype":"FP32","shape":[-1,1]}],
 "parameters":{"source":"https://huggingface.co/panchsan123/calories-burned-predictor",
               "features":"[\"Gender\", \"Age\", \"Height\", \"Weight\", \"Duration\", \"Heart_Rate\", \"Body_Temp\"]"}}

$ curl -s localhost:8080/v2/models/calories/infer -H 'Content-Type: application/json' -d '{
    "id": "req-1",
    "inputs": [{"name": "features", "shape": [2, 7], "datatype": "FP32",
                "data": [1, 28, 175, 72, 30, 145, 40.5,  0, 45, 160, 60, 10, 90, 39.5]}]}'
{"model_name":"calories","model_version":"1","id":"req-1",
 "outputs":[{"name":"calories","datatype":"FP32","shape":[2,1],"data":[323.8019104003906,46.516109466552734]}]}
```

`data` можно передавать плоским списком в row-major порядке (как выше) или вложенным, по строке на пример:
`[[1, 28, 175, 72, 30, 145, 40.5], [0, 45, ...]]`. Необязательное поле `outputs` выбирает выходы (у модели один),
`parameters` принимаются (строка, число или bool).

**Ошибки** возвращаются в формате протокола, `{"error": "<описание>"}`:

| Код | Когда |
|---|---|
| 400 | невалидный JSON, нарушение схемы, неверные имя, тип или форма тензора, `data` не соответствует `shape`, NaN/Infinity, значение вне диапазона float32, батч > 1024 |
| 404 | неизвестная модель, версия или путь |
| 405 | неверный HTTP-метод (с заголовком `Allow`) |
| 503 | база признаков недоступна (только для запросов с `parameters.user_id`) |
| 413 | тело запроса > 1 МиБ (проверяется и по `Content-Length`, и при chunked-передаче) |

## Устойчивость к фаззингу

Сервер проверяют фаззингом по сигнатуре входа, поэтому главный принцип такой: **любой вход даёт либо 200 с
корректным ответом, либо 4xx с `{"error": ...}`, и никогда 5xx**.

* **Строгая схема из сигнатуры модели.** Pydantic-модели запроса генерируются из входов ONNX-графа, поэтому
  `/openapi.json` описывает ровно то, что принимает сервер: `name` = `"features"`, `datatype` = `"FP32"`,
  `shape` = `[1..1024, 7]`, элементы `data` — конечные числа в диапазоне float32, плоские (7…7168) или вложенные
  (1…1024 строк по 7). Строгий режим: `"1"`, `true`, `null` числами не считаются; булево значение не проходит как
  измерение формы.
* **Кросс-полевая проверка** (длина `data` = `shape[0]·7` или `shape[0]` строк) отдаёт понятный 400.
* **Численная устойчивость.** Граф считается во float64, результат насыщается до диапазона float32. Поэтому
  любой допустимый вход, даже `3.4e38`, даёт конечный FP32-ответ, а не `inf` или ошибку сериализации.
* **Битые тела запросов:** обрезанный JSON, не UTF-8, глубина вложенности 100 000, целые числа из 5000 цифр,
  `null` или массив вместо объекта, другой `Content-Type`, пустое тело — на всё 400.
* **Ресурсы.** Лимит тела 1 МиБ и батча 1024 строки. Модель загружается и проверяется до старта воркеров
  (fail fast).
* **Тесты.** 80 pytest-тестов, из них 50+ негативных ([`tests/test_api.py`](tests/test_api.py)). В CI запущенный
  контейнер фаззится через [Schemathesis](https://schemathesis.readthedocs.io): `--mode all` (позитивные и
  негативные данные), фазы examples, coverage, fuzzing и stateful, 300 примеров на операцию, все проверки
  (`not_a_server_error`, соответствие схеме ответа, статус-кодов, content-type, `negative_data_rejection`,
  `unsupported_method` и т. д.), после чего логи контейнера проверяются на 5xx и трейсбеки.

  Исключена одна проверка, `positive_data_acceptance`. JSON Schema не умеет выразить «длина `data` =
  `shape[0] × 7`», поэтому запрос `shape: [1, 7]` с 14 числами формально проходит по схеме. По протоколу же такой
  тензор противоречив, и правильный ответ на него 400, а не 200.

## Запуск локально

Нужен [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # зависимости (runtime + dev)
uv run pytest                # тесты
uv run python -m app         # сервер на :8080
```

Docker:

```bash
docker build -t calories-oip:local .
docker run --rm -p 8080:8080 --cpus 4 --memory 16g calories-oip:local
```

Переменные окружения:

| Переменная | По умолчанию | |
|---|---|---|
| `PORT` | `8080` | |
| `WORKERS` | `4` | процессы uvicorn (= 4 CPU) |
| `MODEL_NAME` / `MODEL_VERSION` | `calories` / `1` | |
| `MODEL_PATH` | `/srv/models/calories/1/model.onnx` | |
| `MAX_BATCH_SIZE` | `1024` | |
| `MAX_BODY_BYTES` | `1048576` | |
| `FEATURE_DB_HOST` / `FEATURE_DB_PORT` | – / `6379` | Redis с признаками; без хоста запросы с `user_id` получают 400 |
| `FEATURE_DB_PASSWORD` | – | пароль Redis |
| `LOG_LEVEL` | `info` | |
| `ACCESS_LOG` | `true` | |

Устройство образа ([`Dockerfile`](Dockerfile)):
* сборка в два этапа: зависимости ставятся `uv` в venv по `requirements.txt` с хешами (экспорт из `uv.lock`), в
  финальный образ копируется только venv;
* база `python:3.13-slim-trixie`, `pip` и `ensurepip` удалены;
* процесс работает от непривилегированного пользователя (uid 10001), образ работает с `--read-only` и
  `--cap-drop ALL`;
* `HEALTHCHECK` по `/v2/health/ready`, `OMP_NUM_THREADS=1` (параллелизм дают воркеры, а не BLAS-потоки).

## CI/CD

[`.github/workflows/ci.yml`](.github/workflows/ci.yml), GitHub Actions:

```
lint-test ──▶ image (linux/amd64 на x86-раннере, linux/arm64 на ARM-раннере, параллельно) ──▶ publish
```

1. **lint-test:** `ruff check`, `ruff format --check`, синхронность `requirements.txt` ↔ `uv.lock`, pytest.
2. **image**, отдельно для каждой платформы на нативном раннере:
   1. сборка образа (кэш BuildKit в GHA);
   2. проверка размера < 1 ГБ;
   3. запуск с `--cpus 4 --memory 16g --read-only --cap-drop ALL` и ожидание `healthy`;
   4. smoke-тест: эталонное значение 323.8 ккал и 400 на плохой запрос;
   5. фаззинг Schemathesis против контейнера, затем проверка логов на 5xx;
   6. SBOM (syft) и проверка, что в нём только разрешённые пакеты;
   7. Trivy (падает на исправимых CRITICAL);
   8. push по дайджесту со SBOM- и provenance-аттестациями.
3. **publish:** склеивает оба протестированных дайджеста в один мультиплатформенный тег
   (`docker buildx imagetools create`), проверяет состав платформ, сжатый размер в registry < 1 ГБ для каждой и
   анонимный `docker pull`.

На pull request выполняется всё, кроме публикации. Push в `main` даёт теги `latest` и `sha-xxxxxxx`, тег `v1.2.3`
даёт `1.2.3` и `1.2`. Отчёты (pytest, Schemathesis, SBOM, логи контейнера) сохраняются как артефакты запуска.

## Зависимости и SBOM

Разрешённые в образе библиотеки: `fastapi`, `uvicorn`, `grpcio`, `onnx`, `safetensors`. Используются `fastapi`,
`uvicorn` (без `[standard]`: никаких `uvloop`, `httptools` и т. п.) и `onnx`. Остальное в образе — их транзитивные
зависимости:

```
fastapi ─ starlette, pydantic, pydantic-core, anyio, idna, typing-extensions,
          typing-inspection, annotated-types, annotated-doc, opentelemetry-api
uvicorn ─ click, h11
onnx    ─ numpy, protobuf, ml-dtypes
```

[`scripts/check_sbom.py`](scripts/check_sbom.py) строит замыкание зависимостей разрешённых библиотек по
`uv.lock` и сверяет с ним SBOM образа (syft JSON, CycloneDX или SPDX). Проверка выполняется в CI. SBOM также
прикрепляется к образу в GHCR как аттестация (`docker buildx imagetools inspect --format '{{json .SBOM}}' <image>`).

## Нагрузочное тестирование

**Итог:** под лимитом 4 CPU сервер держит **≈ 4 500–4 900 запросов/с** (≈ 24 000 предсказаний/с при смешанных
батчах) без единой ошибки: **3,5 млн запросов, 0 ошибок, 0 ответов 5xx**. На рабочей нагрузке (32 одновременных
клиента) p99 = 14 мс, память стабильна, около 320 МиБ. Узкое место — CPU: лимит в 4 ядра выбирается полностью
уже с 16 клиентов, дальше растёт только задержка.

### Методика

| | |
|---|---|
| Образ | `ghcr.io/vysotskiy-den/calories-oip-server:1.0.0` (опубликованный релиз, linux/amd64) |
| Ограничения контейнера | `--cpus 4 --memory 16g`, настройки по умолчанию: 4 воркера uvicorn, access-лог включён |
| Генератор нагрузки | [Locust](https://locust.io) 2.48, 4 процесса, на том же хосте вне контейнера ([`loadtest/locustfile.py`](loadtest/locustfile.py)) |
| Хост | AMD Ryzen 9 7945HX (32 потока), WSL2, Docker 29.1 |
| Модель нагрузки | закрытый цикл без пауз: число пользователей = число одновременных запросов |
| Смесь запросов | инференс 1 строки (вес 10) · батч 32 строки (2) · метаданные модели (1) · readiness (1) |
| Проверка ответов | код 200 **и** форма выхода `[batch, 1]`, иначе запрос считается ошибкой |
| Метрики сервера | `docker stats` каждые ~2 с (CPU, RAM) |

Запуск ([`loadtest/run.sh`](loadtest/run.sh)) и анализ ([`loadtest/analyze.py`](loadtest/analyze.py)):

```bash
IMAGE=ghcr.io/vysotskiy-den/calories-oip-server:1.0.0 loadtest/run.sh step
IMAGE=ghcr.io/vysotskiy-den/calories-oip-server:1.0.0 USERS=32 DURATION=5m loadtest/run.sh sustained
uv run --group load python loadtest/analyze.py step        # таблица + график
uv run --group load python loadtest/analyze.py sustained
```

Сырые результаты (CSV Locust с посекундной историей, HTML-отчёты, `docker stats`) лежат в
[`loadtest/results/`](loadtest/results/).

### 1. Ступенчатая нагрузка: где насыщение

От 16 до 256 одновременных пользователей, +16 каждые 30 с (8 минут, 2,16 млн запросов). RPS посчитан по
приросту счётчика запросов за ступень, перцентили взяты по последним ~10 с ступени.

![Ступенчатая нагрузка](docs/step_load.png)

| Пользователи | RPS | p50, мс | p95, мс | p99, мс | Ошибки | CPU контейнера | RAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4 131 | 4 | 7 | 7 | 0 % | 397 % | 340 MiB |
| 32 | 4 665 | 5 | 13 | 14 | 0 % | 407 % | 341 MiB |
| 64 | 4 828 | 12 | 20 | 23 | 0 % | 406 % | 342 MiB |
| 96 | 4 956 | 19 | 32 | 35 | 0 % | 406 % | 343 MiB |
| 128 | 4 679 | 28 | 35 | 44 | 0 % | 406 % | 344 MiB |
| 160 | 4 721 | 34 | 45 | 55 | 0 % | 406 % | 344 MiB |
| 192 | 4 694 | 42 | 50 | 62 | 0 % | 403 % | 344 MiB |
| 224 | 4 479 | 48 | 64 | 70 | 0 % | 393 % | 344 MiB |
| 256 | 4 578 | 58 | 68 | 74 | 0 % | 396 % | 344 MiB |

<details><summary>Все 16 ступеней</summary>

| Пользователи | RPS | p50, мс | p95, мс | p99, мс | Ошибки | CPU контейнера | RAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4 131 | 4 | 7 | 7 | 0 % | 397 % | 340 MiB |
| 32 | 4 665 | 5 | 13 | 14 | 0 % | 407 % | 341 MiB |
| 48 | 4 545 | 11 | 14 | 17 | 0 % | 407 % | 342 MiB |
| 64 | 4 828 | 12 | 20 | 23 | 0 % | 406 % | 342 MiB |
| 80 | 4 804 | 16 | 24 | 30 | 0 % | 408 % | 346 MiB |
| 96 | 4 956 | 19 | 32 | 35 | 0 % | 406 % | 343 MiB |
| 112 | 4 750 | 24 | 33 | 38 | 0 % | 403 % | 343 MiB |
| 128 | 4 679 | 28 | 35 | 44 | 0 % | 406 % | 344 MiB |
| 144 | 4 683 | 32 | 38 | 44 | 0 % | 400 % | 344 MiB |
| 160 | 4 721 | 34 | 45 | 55 | 0 % | 406 % | 344 MiB |
| 176 | 4 694 | 39 | 46 | 50 | 0 % | 405 % | 344 MiB |
| 192 | 4 694 | 42 | 50 | 62 | 0 % | 403 % | 344 MiB |
| 208 | 4 623 | 46 | 53 | 63 | 0 % | 405 % | 344 MiB |
| 224 | 4 479 | 48 | 64 | 70 | 0 % | 393 % | 344 MiB |
| 240 | 4 797 | 53 | 64 | 77 | 0 % | 406 % | 354 MiB |
| 256 | 4 578 | 58 | 68 | 74 | 0 % | 396 % | 344 MiB |

</details>

### 2. Длительная нагрузка: стабильность

32 пользователя (точка на плато пропускной способности с минимальной задержкой) в течение 5 минут.

| Запрос | Запросов | RPS | p50, мс | p95, мс | p99, мс | p99.9, мс | max, мс | Ошибки |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| POST infer [batch=1] | 944 886 | 3 221 | 7 | 12 | 14 | 22 | 84 | 0 |
| POST infer [batch=32] | 188 995 | 644 | 7 | 12 | 14 | 23 | 84 | 0 |
| GET model metadata | 94 624 | 323 | 7 | 12 | 13 | 21 | 63 | 0 |
| GET health/ready | 94 233 | 321 | 7 | 12 | 13 | 21 | 72 | 0 |
| **Всего** | **1 322 738** | **4 509** | **7** | **12** | **14** | **22** | **84** | **0** |

* Пропускная способность по минутам: 4 534 → 4 460 → 4 433 → 4 463 → 4 560 RPS, деградации нет.
* p99 в скользящем окне всё время держался в пределах 13–15 мс.
* CPU контейнера 400 % (лимит выбран полностью), RAM 317–323 МиБ на протяжении всего прогона: утечек нет.
* Инференс: 3 221 + 644 × 32 ≈ **23 800 предсказаний/с**.

### Выводы

1. **Ошибок нет ни при какой нагрузке.** Ни одного неуспешного ответа или неверного выхода из 3,5 млн запросов,
   в логах контейнера только `200`. При перегрузке сервер не падает и не теряет запросы, а ставит их в очередь:
   задержка растёт линейно с числом клиентов. Это закон Литтла: p50 ≈ пользователи / RPS, например
   256 / 4 578 ≈ 56 мс при измеренных 58 мс.
2. **Ограничивает CPU, а не память.** 4 ядра загружены на 100 % уже с 16 клиентов, RAM занимает около 340 МиБ
   из доступных 16 ГБ. Рост памяти под нагрузкой не наблюдается.
3. **Стоимость запроса почти целиком — HTTP, JSON и валидация, а не модель.** На один запрос уходит ≈ 0,85 мс
   CPU (4 ядра / ~4 700 RPS), а сама модель (замер `OnnxModel.predict`, 1 поток) считается за ~50 мкс на 1 строку
   и ~100 мкс на 32 строки. Поэтому батч из 32 строк обслуживается так же быстро, как одна строка (p50 7 мс у
   обоих). Для высокой пропускной способности клиентам выгоднее слать батчи.
4. **Рекомендуемая рабочая точка: до ~32 одновременных запросов.** При ней пропускная способность близка к
   максимуму (~4,5–4,7 тыс. RPS), p99 ≤ 15 мс. Дальше растёт только задержка, а горизонтально сервис масштабируется
   репликами.

**Ограничения измерения.** Генератор нагрузки работал на том же хосте, сеть шла через WSL2 и docker-proxy, так что
абсолютные задержки включают эти накладные расходы. Лимит `--memory 16g` на этой машине фактически ограничен
памятью WSL (7,35 ГБ), но сервису нужно меньше 0,4 ГБ, поэтому на результат это не влияет. Тест проводился с
настройками по умолчанию (access-лог включён). Отключение лога (`ACCESS_LOG=0`) — очевидный резерв пропускной
способности, но отдельно не измерялось.

## Kubernetes (ДЗ2)

Ветка `hw2`, образ `ghcr.io/vysotskiy-den/calories-oip-server-hw2`. Манифесты лежат в [`k8s/`](k8s/), параметры
проверки в [`check.yaml`](check.yaml), примеры запросов в [`examples/`](examples/).

| Объект | Имя | Что делает |
|---|---|---|
| Deployment | `inference` | 2 реплики, образ `1.1.0`, requests 100m / 128Mi, limits 1 CPU / 256Mi |
| Service | `inference` | ClusterIP, порт 80 → 8080 |
| ConfigMap | `inference-config` | `MODEL_NAME`, `MODEL_PATH`; `UPDATE_IMAGE`, `request.json`, `db.json` для скрипта проверки |
| PVC | `inference-data` | файлы модели, реплики монтируют том только для чтения |
| Job | `model-download` | один раз скачивает модель и сверяет SHA-256 |
| HPA | `inference` | 2–3 реплики, цель 60 % CPU |
| Secret | `inference-db` | пароль базы признаков |
| Deployment, Service, ConfigMap | `inference-redis`, `inference-redis-seed` | тестовая база признаков (Redis) и её начальные данные |

### Развернуть

Нужны Docker, `kubectl` и [kind](https://kind.sigs.k8s.io). Для HPA в кластере должен быть metrics-server.

```bash
kind create cluster --config cluster/kind.yaml
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.9.2/components.yaml
# только для kind: у kubelet самоподписанный сертификат
kubectl -n kube-system patch deployment metrics-server --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'

kubectl create namespace mlops-hw2
kubectl config set-context --current --namespace=mlops-hw2
kubectl apply -f k8s/
kubectl rollout status deployment/inference
```

### Inference-запрос

```bash
kubectl port-forward service/inference 8080:80 &
curl -s localhost:8080/v2/models/calories
curl -s localhost:8080/v2/models/calories/infer -H 'Content-Type: application/json' -d @examples/request.json
# "outputs":[{"name":"calories","datatype":"FP32","shape":[2,1],"data":[323.8019104003906,46.516109466552734]}]
```

Внутри кластера сервис доступен по адресу `http://inference.mlops-hw2.svc`.

### Модель и пробы

* `MODEL_PATH` указывает на том, а не на копию модели внутри образа. Пока Job не закончил, init-контейнер ждёт файл;
  он появляется атомарно (`mv`), поэтому частично скачанную модель реплика не увидит.
* Сервер открывает порт только после загрузки и самопроверки модели, поэтому `/v2/health/ready` отвечает 200 лишь
  тогда, когда модель загружена. Проба не содержит имени модели: иначе смена `MODEL_NAME` сломала бы её.
* После смены `MODEL_NAME` в ConfigMap нужен перезапуск: `kubectl rollout restart deployment/inference`.

### Обновление и откат

`1.1.0` и `1.2.0` отличаются только номером версии, он виден в метаданных модели как `parameters.server_version`.

```bash
kubectl set image deployment/inference inference=ghcr.io/vysotskiy-den/calories-oip-server-hw2:1.2.0
kubectl rollout status deployment/inference   # server_version: 1.2.0
kubectl rollout undo deployment/inference     # server_version: 1.1.0
```

### База признаков

Если в запросе есть `parameters.user_id`, сервис читает из Redis ключ `features:<user_id>` (JSON-объект) и заменяет
им соответствующие столбцы входного тензора. В примере это профиль пользователя: пол, возраст, рост и вес;
длительность, пульс и температура приходят в запросе. Запросы без `user_id` к базе не обращаются, и её
недоступность не влияет на готовность реплик.

```bash
infer() { curl -s localhost:8080/v2/models/calories/infer -H 'Content-Type: application/json' -d @examples/request-db.json; }
infer    # вес 72 кг -> 323.80 ккал
kubectl exec deploy/inference-redis -- redis-cli SET features:user-1 '{"Gender": 1, "Age": 28, "Height": 175, "Weight": 95}'
infer    # вес 95 кг -> 333.94 ккал
```

Клиент Redis ([`app/features.py`](app/features.py)) написан на стандартной библиотеке: список зависимостей образа
ограничен условиями курса. Пароль в [`k8s/redis.yaml`](k8s/redis.yaml) тестовый и действует только внутри
локального кластера; для настоящей базы Secret создают отдельно и в репозиторий не кладут.

## Структура репозитория

```
app/
  main.py          FastAPI-приложение: эндпоинты OIP, обработчики ошибок, OpenAPI
  schemas.py       Pydantic-схемы; схемы запроса строятся из сигнатуры модели
  runtime.py       загрузка ONNX и NumPy-исполнитель графа
  middleware.py    лимит размера тела (413 в формате протокола)
  features.py      чтение признаков пользователя из Redis
  config.py        настройки из переменных окружения
  __main__.py      точка входа: python -m app (uvicorn, воркеры)
models/calories/1/model.onnx   исправленная модель (артефакт scripts/build_model.py)
scripts/
  build_model.py   сборка модели с HF и её верификация
  check_sbom.py    проверка SBOM по списку разрешённых библиотек
tests/             pytest: runtime (сверка с onnxruntime и onnx.reference) и API (контракт, 50+ негативных кейсов)
loadtest/          Locust-сценарий, скрипты прогона и анализа, results/ — сырые результаты
k8s/               манифесты Kubernetes (ДЗ2)
check.yaml         параметры скрипта проверки ДЗ2
examples/          примеры inference-запросов
cluster/kind.yaml  локальный кластер
docs/step_load.png график ступенчатой нагрузки
Dockerfile, .dockerignore, requirements.txt (lock с хешами), pyproject.toml, uv.lock
.github/workflows/ci.yml
```
