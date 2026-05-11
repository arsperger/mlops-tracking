# MLOps HW04: Tracking

Решение учебного задания: обучение и дообучение ResNet18 для бинарной
классификации AI-vs-Human изображений с интеграцией TensorBoard, MinIO (S3)
и DVC-пайплайном.

## Структура

```
.
├── train_model.ipynb          # Итоговый отчёт с выполненными ячейками
├── docker-compose.yml         # MinIO (S3 API: 9100, Web UI: 9101)
├── pyproject.toml / uv.lock   # Зависимости (uv)
├── params.yaml                # Гиперпараметры стадий пайплайна
├── dvc.yaml / dvc.lock        # DVC pipeline (train_v1 -> finetune_v2)
├── .dvc/config                # DVC remote: s3://models/dvcstore (MinIO)
├── metrics/
│   ├── v1.json                # Финальные метрики базовой модели
│   └── v2.json                # Финальные метрики дообученной модели
└── src/
    ├── data.py                # ImageDataset, transforms, DataLoader
    ├── model.py               # build_resnet18, save/load checkpoint
    ├── engine.py              # train_epoch, validate
    ├── s3_utils.py            # boto3-клиент MinIO + upload/download
    ├── train.py               # Стадия train_v1
    └── finetune.py            # Стадия finetune_v2
```

Не коммитятся (в .gitignore): `.venv/`, `models/`, `my_logs/`,
`ai-vs-human-generated-dataset-hw/`, `.dvc/config.local`.

## Требования

- Python 3.10+
- Docker + Docker Compose
- [uv](https://docs.astral.sh/uv/) для управления окружением
- ~6 ГБ свободного места (датасет + образ MinIO + чекпоинты)

## Как запустить

### 1. Окружение

```bash
uv sync
source .venv/bin/activate
```

### 2. Датасет

Скачать датасет по ссылке из условия задания и распаковать в корень так,
чтобы получилась структура:

```
ai-vs-human-generated-dataset-hw/
├── Train_1/{train.csv, train_data/}
├── Test_1/{test.csv,  test_data/}
├── Train_2/{train.csv, train_data/}
└── Test_2/{test.csv,  test_data/}
```

CSV содержит колонки `file_name`, `label` (0/1).

### 3. MinIO (S3)

```bash
docker compose up -d
```

- S3 API: http://localhost:9100
- Web UI: http://localhost:9101 (логин/пароль `minioadmin` / `minioadmin`)

Порты сдвинуты с 9000/9001, чтобы не конфликтовать с PyTorch DataLoader
worker-сокетами на CPU-машине.

### 4. DVC remote (один раз)

```bash
dvc remote modify --local minio access_key_id minioadmin
dvc remote modify --local minio secret_access_key minioadmin
```

### 5. Запуск пайплайна

```bash
dvc repro          # train_v1 -> finetune_v2 с кешированием
dvc dag            # граф стадий
dvc metrics show   # метрики v1 и v2 в одной таблице
dvc push           # загрузить артефакты в MinIO
```

### 6. TensorBoard

```bash
tensorboard --logdir=my_logs
```

Доступно на http://localhost:6006: `train/*`, `test/*` по эпохам,
`train/batch_loss` по шагам, вкладка HPARAMS с финальными метриками.

## Воспроизводимость

`dvc.lock` фиксирует MD5-хеши входов (`src/`, датасеты, `params.yaml`),
команды и выходов (`models/*.pt`, `metrics/*.json`). Повторный `dvc repro`
без изменений ничего не пересчитывает; при изменении входов перезапускаются
только затронутые стадии.

Артефакты моделей хранятся в MinIO двумя способами:
- ручной upload в S3 по детерминированным ключам
  (`s3://models/resnet18/v1/...`, `.../v2/...`) — выполняется внутри стадий;
- DVC-кеш (`s3://models/dvcstore/...`) — наполняется через `dvc push`.

## Артефакты после прогона

- `models/resnet18_v1.pt` (~45 МБ) — базовая модель
- `models/resnet18_v2.pt` (~45 МБ) — дообученная
- `metrics/v1.json`, `metrics/v2.json`
- `my_logs/resnet18_v1_*`, `my_logs/resnet18_v2_*` — TensorBoard логи

## Условие

1. Обучить модель
   - Train_1 / Test_1 — базовая модель.
   - Train_2 / Test_2 — дообучение и пайплайн.
   - PyTorch + шаблон [train_model.ipynb](./train_model.ipynb).
2. Интеграция с TensorBoard
   - Перед стартом обучения сохранить параметры.
   - В конце каждой эпохи логировать метрики обучения и тестирования.
3. Интеграция с S3
   - Развернуть MinIO через `docker compose up`.
   - Выкладывать артефакты модели после обучения.
4. DVC-пайплайн
   - Дообучение на Train_2 со скачиванием базовой модели из S3.
   - Тестирование на Test_2, выкладка новой версии в S3.
   - Логирование параметров и метрик дообучения.
   - `dvc.yaml` со стадиями + распечатка графа.
5. Сравнить v1 и v2, сделать вывод (см. раздел "Вывод" в notebook).
6. Положить выполненный notebook в публичный git.

Датасеты: https://disk.yandex.ru/d/uW1XErC4YM3Wpg
