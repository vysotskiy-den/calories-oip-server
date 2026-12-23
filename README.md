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
8. [Структура репозитория](#структура-репозитория)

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

> **Статус: инструменты готовы, тест ещё не запускался.** Результаты появятся здесь после согласованного прогона.

**Методика.** [Locust](https://locust.io) ([`loadtest/locustfile.py`](loadtest/locustfile.py)) работает вне
контейнера, сервер ограничен как у проверяющего: `--cpus 4 --memory 16g`, 4 воркера uvicorn.
[`loadtest/run.sh`](loadtest/run.sh) поднимает контейнер, раз в 2 с снимает `docker stats` и сохраняет CSV- и
HTML-отчёты Locust в `loadtest/results/`.

Смесь запросов: инференс 1 строки (вес 10), батч из 32 строк (вес 2), метаданные (1), readiness (1). Ответы
проверяются, то есть неверная форма выхода тоже считается ошибкой. Пользователи шлют запросы без пауз, так что
число пользователей равно конкурентности.

| Сценарий | Команда | Цель |
|---|---|---|
| Ступенчатая нагрузка | `loadtest/run.sh step` | 16 → 256 пользователей, +16 каждые 30 с: найти точку насыщения |
| Длительная нагрузка | `USERS=64 DURATION=5m loadtest/run.sh sustained` | стабильность на рабочей нагрузке |

**Результаты:** _будут добавлены._

## Структура репозитория

```
app/
  main.py          FastAPI-приложение: эндпоинты OIP, обработчики ошибок, OpenAPI
  schemas.py       Pydantic-схемы; схемы запроса строятся из сигнатуры модели
  runtime.py       загрузка ONNX и NumPy-исполнитель графа
  middleware.py    лимит размера тела (413 в формате протокола)
  config.py        настройки из переменных окружения
  __main__.py      точка входа: python -m app (uvicorn, воркеры)
models/calories/1/model.onnx   исправленная модель (артефакт scripts/build_model.py)
scripts/
  build_model.py   сборка модели с HF и её верификация
  check_sbom.py    проверка SBOM по списку разрешённых библиотек
tests/             pytest: runtime (сверка с onnxruntime и onnx.reference) и API (контракт, 50+ негативных кейсов)
loadtest/          Locust-сценарий и скрипт прогона
Dockerfile, .dockerignore, requirements.txt (lock с хешами), pyproject.toml, uv.lock
.github/workflows/ci.yml
```
