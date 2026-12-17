# Распознавание рукописных цифр MNIST на NumPy

Цель курсовой — обучить нейросеть распознавать цифры от 0 до 9. Каждое изображение
размером 28 × 28 будет представлено вектором из 784 яркостей. Сеть должна вычислить
10 оценок, по одной на класс. Предсказанием будет класс с наибольшей оценкой.

## Первый этап. Один нейрон

[В отчёте](REPORT.md) есть ручной расчёт для трёх входов. В
[mnist_numpy/layers.py](mnist_numpy/layers.py) тот же расчёт выполняет
`Neuron.forward`: находит взвешенную сумму со смещением и применяет ReLU.
ReLU возвращает максимум из нуля и поданного значения.

Нужен Python 3.10 или новее. Из корня проекта в PowerShell выполните:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest tests.test_neuron -v
```

Для тестов первого этапа данные MNIST не требуются.

## Второй этап. Полносвязный слой

`Dense` вычисляет взвешенные суммы для нескольких объектов и нейронов одной
матричной операцией. `ReLU` применяет активацию и запоминает, через какие
элементы нужно пропустить градиент. [В отчёте](REPORT.md) есть пример для двух
объектов и двух нейронов.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_layers -v
```

## Третий этап. Логиты и потери

`softmax_cross_entropy` принимает оценки классов и правильные метки. Она
возвращает среднюю потерю по батчу и градиент этой потери по каждой оценке.
Проверка из задания с логитами `[1000, -1000]` и правильным классом `1`
даёт потерю `2000`.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_loss -v
```

## Четвёртый этап. Сеть и обучение

Модель `MLP` состоит из двух полносвязных слоёв с ReLU между ними.
`train_epoch` перемешивает данные, обрабатывает их мини-батчами и
обновляет параметры после расчёта градиентов обоих слоёв.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_model tests.test_training -v
.\.venv\Scripts\python.exe -m unittest discover -v
```

Данные и запуск эксперимента обслуживают `mnist_numpy/data.py` и `train.py`
из шаблона задания. Для быстрой проверки на MNIST выполните:

```powershell
.\.venv\Scripts\python.exe -m mnist_numpy.data
.\.venv\Scripts\python.exe train.py --epochs 2 --limit-train 1024 --run-dir runs/quick
```

Скачанные данные сохраняются в `data/mnist/`. Результаты запуска
`history.csv` и `metrics.json` сохраняются в `runs/quick/`.

## Пятый этап. Эксперимент на MNIST

Сравните ширины 32 и 64 на валидационной выборке. Во всех запусках
используются 10 эпох, размер батча 128, скорость обучения 0.1 и seed 42.
Результаты по эпохам и обоснование выбора приведены в [отчёте](REPORT.md).

```powershell
.\.venv\Scripts\python.exe train.py --hidden-size 32 --epochs 10 --batch-size 128 --learning-rate 0.1 --seed 42 --run-dir runs/width32
.\.venv\Scripts\python.exe train.py --hidden-size 64 --epochs 10 --batch-size 128 --learning-rate 0.1 --seed 42 --run-dir runs/width64
```

По валидационной точности выбрана ширина 64. В финальном запуске
`--test` добавляет оценку на всех 10 000 тестовых изображениях.

```powershell
.\.venv\Scripts\python.exe train.py --hidden-size 64 --epochs 10 --batch-size 128 --learning-rate 0.1 --seed 42 --test --run-dir runs/final
```

Для повторного запуска укажите новый каталог в `--run-dir`.
В каждом каталоге метрики по эпохам находятся в `history.csv`,
а параметры и итоговые метрики — в `metrics.json`. Финальный запуск
дополнительно сохраняет `confusion.csv` и `mistakes.csv`.
Чтобы посмотреть одно из изображений, разобранных в отчёте, выполните:

```powershell
.\.venv\Scripts\python.exe -m mnist_numpy.data --split test --index 1232
```
