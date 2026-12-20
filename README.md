# SmartMail

Я хотел проверить, получится ли разложить почту по папкам, если заранее не знать, какие темы встречаются в письмах.

Вот какую папку SmartMail предложил для письма с подтверждением рейса из Нью-Йорка в Лондон.

> flight, booking, flight booking, departure, london

Название получилось длинным. Для названия я беру пять самых характерных слов и фраз по TF-IDF. Если подходящей группы нет, письмо получает метку `Uncategorized`.

Сервис принимает тему и текст письма на английском и возвращает рекомендацию. Доступа к почтовому ящику у него нет.

## Как попробовать на Windows

Нужен Docker Desktop в режиме Linux-контейнеров. Всё работает на CPU, отдельно ставить Python и Git не придётся. Данные уже есть в репозитории. При первом запуске Docker скачает зависимости, а скрипт обучения загрузит бесплатную модель `all-MiniLM-L6-v2` с Hugging Face.

Скачайте [ZIP с проектом](https://github.com/Meledos/Mail_analiz_ai/archive/refs/heads/main.zip), распакуйте и откройте **командную строку Windows (CMD)** в папке с `Dockerfile`. Подстановка `%cd%` в командах ниже работает в CMD.

Сначала соберите образ и обучите модель на 1 684 письмах.

```cmd
mkdir models_repro
docker build -t smartmail-repro .
docker run --rm -v "%cd%\models_repro:/app/models" -v "%cd%\data:/app/data:ro" smartmail-repro python -m src.train
```

Результат останется в `models_repro`. При повторном обучении файлы в этой папке перезапишутся.

Теперь запустите API. Эта команда проверит модель на 15 письмах, зарегистрирует её во временном реестре MLflow и запустит сервер, если проверка прошла.

```cmd
docker run --rm -p 127.0.0.1:8001:8000 -e MLFLOW_TRACKING_URI=sqlite:////tmp/mlflow_repro.db -v "%cd%\models_repro:/app/models:ro" -v "%cd%\data:/app/data:ro" smartmail-repro sh -c "python -m src.tracking && python -m uvicorn src.api:app --host 0.0.0.0 --port 8000"
```

Когда появится `Application startup complete`, откройте [Swagger](http://127.0.0.1:8001/docs). В разделе **POST /predict** нажмите **Try it out**, вставьте письмо и нажмите **Execute**.

```json
{
  "subject": "Flight Booking Confirmation",
  "body": "Your flight from New York to London has been confirmed."
}
```

Посмотрите на `folder_name`. Для этого письма там должны быть слова `flight` и `booking`. В одном запуске у меня получился кластер 23, после повторного обучения — 21. Тема осталась той же.

Поле `strength` показывает, насколько хорошо письмо вписывается в кластер. Значение 0,8 не означает, что ответ верен с вероятностью 80%. Если оставить оба поля пустыми, API вернёт HTTP 422.

Готовность сервиса можно проверить через [GET /health](http://127.0.0.1:8001/health), а загруженную версию модели — через [GET /version](http://127.0.0.1:8001/version) или [GET /model_info](http://127.0.0.1:8001/model_info).

Чтобы остановить сервер, нажмите **Ctrl+C**. Временный реестр удалится вместе с контейнером. Файлы в `models_repro` останутся.

## Почему я выбрал HDBSCAN

Я начал с [TF-IDF и KMeans](baseline.ipynb). Задал 16 групп и сравнил их с исходной разметкой. На тестовых письмах с одной меткой этот вариант оказался ближе к разметке по обеим метрикам.

| Модель | ARI | NMI |
|---|---:|---:|
| TF-IDF + KMeans | 0,697 | 0,757 |
| MiniLM + UMAP + HDBSCAN | 0,516 | 0,715 |

У KMeans есть неудобная для почты особенность. Он отправит письмо в одну из 16 папок, даже если по смыслу оно ни на что не похоже. Мне хотелось оставить такие письма без папки и посмотреть, какие темы выделятся сами.

Во [втором варианте](Semantic.ipynb) MiniLM переводит текст в вектор из 384 чисел, UMAP сокращает его до 10, а HDBSCAN ищет группы похожих писем. Получилось 29 тематических групп. Даже письма о перелётах разделились на несколько тем, среди которых бронирования и изменения времени вылета.

Для API я оставил этот вариант. Насколько удобно пользоваться такими узкими папками в реальном ящике, пока не проверял. Весь набор из 2 105 писем синтетический.

### Где модель ошиблась

Для проверки я использовал [15 примеров](data/eval.json). Для обычных писем проверяю, есть ли в названии папки хотя бы одно ожидаемое слово или словосочетание. Для писем на постороннюю тему ожидаю кластер `-1`.

Прошли **14 из 15**. Письмо о Сатурне осталось без папки, как и ожидалось. А вопрос о корнях орхидеи после пересадки попал в «Платежи». Этот пример я оставил в проверке.

Для публикации нужно пройти хотя бы 12 проверок из 15. Подробности о данных, метриках и пороге есть в [паспорте проекта](project_passport.md).

## Как устроен проект

За обучение отвечает [train.py](src/train.py), за обработку нового письма — [predict.py](src/predict.py). Если хочется разобраться, как письмо проходит путь от HTTP-запроса до ответа, начните с [api.py](src/api.py) и [model_loader.py](src/model_loader.py).

Ниже собраны команды для работы с экспериментами и версиями. Для одного запроса через Swagger этот раздел можно пропустить.

<details>
<summary>Проверить регистрацию модели отдельно от API</summary>

После обучения в `models_repro` можно создать пустой реестр, опубликовать модель и сразу загрузить её по алиасу `champion`.

```cmd
docker run --rm -e MLFLOW_TRACKING_URI=sqlite:////tmp/mlflow_repro.db -v "%cd%\models_repro:/app/models:ro" -v "%cd%\data:/app/data:ro" smartmail-repro sh -c "python -m src.tracking && python -m src.check_registry"
```

В конце должны появиться версия 1 со статусом `READY` и два предсказания. Каждый запуск создаёт отдельную временную базу.

</details>

<details>
<summary>Запустить MLflow и API с сохранением экспериментов</summary>

В полной конфигурации я использовал Docker Desktop с 15,28 ГиБ доступной памяти. Если памяти мало, начните с одного контейнера из инструкции выше.

В новой копии проекта выполните `copy .env.example .env`. В файле `.env` задайте разные случайные значения для `POSTGRES_PASSWORD`, `AIRFLOW_JWT_SECRET` и `AIRFLOW_SECRET_KEY`. Для пароля PostgreSQL удобно взять шестнадцатеричную строку, так как пароль входит в адрес подключения. Не загружайте `.env` в GitHub.

Проверьте, что порты 5000, 8000 и 8080 свободны и другая копия SmartMail остановлена. Здесь обучение записывает файлы в `models`. Если там есть нужная модель, заранее сохраните копию.

```cmd
docker compose config --quiet
docker compose build api
docker compose up -d --wait mlflow
docker compose run --rm --no-deps -v ./models:/app/models -v ./data:/app/data:ro api python -m src.train
docker compose run --rm -v ./models:/app/models:ro -v ./data:/app/data:ro api python -m src.tracking
```

Дождитесь сообщения об успешной публикации модели. Затем запустите API.

```cmd
docker compose up -d api
docker compose logs --tail 30 api
```

Откройте [MLflow](http://127.0.0.1:5000) и [Swagger](http://127.0.0.1:8000/docs). В Compose API слушает порт **8000**. База MLflow хранится в `mlflow_storage`, файлы моделей — в `mlartifacts`, журнал API — в `logs`.

</details>

<details>
<summary>Запустить DAG в Airflow</summary>

Сначала запустите MLflow и API через Compose по инструкции выше.

```cmd
docker compose build airflow-scheduler
docker compose up -d
docker compose ps -a
docker compose exec airflow-apiserver cat /opt/airflow/simple_auth_manager_passwords.json.generated
```

Последняя команда покажет пароль пользователя `admin`. Не публикуйте этот вывод. Войдите в [Airflow](http://127.0.0.1:8080), включите `smartmail_pipeline` и нажмите ▶.

Задача `prepare` проверяет файлы, `evaluate` оценивает модель и записывает результаты в MLflow. Если `validate` подтверждает, что пройдено хотя бы 80% проверок, `publish` регистрирует новую версию и назначает ей алиас `champion`.

DAG берёт готовые файлы из `models`. Повторный запуск без обучения может создать ещё одну версию той же модели.

API загружает модель при старте. После публикации выполните `docker compose restart api` и сверьте [версию в API](http://127.0.0.1:8000/version) с `champion` в MLflow.

</details>

<details>
<summary>Запустить тесты и разобраться в проверках CI</summary>

Для этих команд нужен образ `smartmail-repro` из первой части инструкции.

```cmd
docker run --rm -v "%cd%\tests:/app/tests:ro" -v "%cd%\requirements-test.txt:/app/requirements-test.txt:ro" smartmail-repro sh -c "python -m pip install -r requirements-test.txt && python -m pytest tests/ -v"
docker run --rm -v "%cd%\data:/app/data:ro" -v "%cd%\artifacts:/app/artifacts:ro" smartmail-repro python -m src.ci_gate
```

В тестах API модель заменена тестовой реализацией. Скрипт [ci_gate.py](src/ci_gate.py) сверяет контрольную сумму набора и идентификаторы писем, затем проверяет сохранённые предсказания. Поэтому зелёный CI сам по себе ничего не говорит о качестве новых весов.

Если меняли код, пересоберите образ. Чтобы проверить модель из `models_repro` заново, обновите отчёт в `artifacts` и повторите команду с `src.ci_gate`.

```cmd
docker run --rm -v "%cd%\models_repro:/app/models:ro" -v "%cd%\data:/app/data:ro" -v "%cd%\artifacts:/app/artifacts" smartmail-repro python -m src.evaluate
```

[SmartMail CI](.github/workflows/ci.yml) запускается при push и pull request. Для ручного запуска откройте в GitHub **Actions → SmartMail CI → Run workflow**.

</details>

<details>
<summary>Посмотреть время ответа и ошибки API</summary>

В Compose можно отправить 45 тестовых писем и 3 пустых запроса. Они попадут в общую статистику. Если нужны только реальные запросы, пропустите первую команду.

```cmd
docker compose exec api python -m src.simulate_requests
docker compose exec api python -m src.monitoring
type logs\requests.jsonl
```

Скрипт считает метрики по последним 100 запросам к `/predict`. Общее число запросов берёт из всего журнала. Первый вызов модели учитывается отдельно. У меня он занял около 11,5 секунды, а среднее время для 44 запросов после прогрева составило 47 мс. Найти конкретный запрос в журнале можно по значению заголовка `X-Request-ID`.

</details>

### Откат

После второй публикации проверьте, что в MLflow у `SmartMail-Semantic` есть алиас `previous`. Чтобы вернуть эту версию, выполните в CMD команды ниже.

```cmd
docker compose run --rm api python -m src.rollback
docker compose restart api
docker compose logs --tail 30 api
```

Скрипт меняет `champion` и `previous` местами. Повторный запуск вернёт версию, с которой вы начали. Проверьте `/version` и отправьте письмо о перелёте ещё раз.

Остановить сервисы и сохранить данные можно командой `docker compose down`.

## Если что-то пошло не так

- **Контейнер не видит письма.** Откройте CMD в корне проекта. Проверьте, что `dir data` показывает `semantic_train.json` и `eval.json`.
- **API не находит `champion`.** Проверьте результат `src.tracking` или журнал задачи `validate`. Если первая модель не прошла проверку, API пока нечего загружать.
- **В ошибке есть путь `data\models`.** Такое случалось при загрузке в Docker модели, зарегистрированной из Windows. Повторите регистрацию внутри контейнера.
- **MLflow пишет `Git SHA is not available`.** В образе API нет Git. Эксперимент продолжится, но идентификатор коммита придётся записать вручную.
