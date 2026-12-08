# Автоматическая оценка недвижимости (Москва)

Регрессионная модель для автоматической оценки рыночной стоимости квартиры
на основе физико-технических параметров и транспортной доступности.

**Целевая переменная:** `Price` (рыночная стоимость, RUB)
**Тип задачи:** Регрессия
**Модель:** CatBoostRegressor с log-преобразованием целевой переменной

---

## Быстрый старт

```bash
# 1. Установить зависимости
pip install -r requirements.txt

# 2. Запустить весь пайплайн (от EDA до What-If)
python src/01_eda.py
python src/01_eda_part2.py
python src/01_eda_part3.py
python src/01_eda_part4.py
python src/02_preprocessing.py
python src/03_encoding.py
python src/05_training.py
python src/06_evaluation.py
python src/07_what_if.py

# 3. Посмотреть результаты
# plots/evaluation/evaluation_plots.png  — графики оценки
# plots/evaluation/what_if_results.txt   — анализ влияния признаков
# src/final_report.md                    — полный отчёт
```

---

## Структура проекта

```
Moscow_regression/
│
├── src/                          # Исходный код (пайплайн ML)
│   ├── 01_eda.py                 #   EDA-1: пропуски, распределение Price
│   ├── 01_eda_part2.py           #   EDA-2: метро, площади, этажи
│   ├── 01_eda_part3.py           #   EDA-3: комнаты, типы домов, кардинальность
│   ├── 01_eda_part4.py           #   EDA-4: корреляции, статистика по группам
│   ├── 02_preprocessing.py       #   Очистка, фильтрация выбросов, новые признаки
│   ├── 03_encoding.py            #   Кодирование, разделение на train/val/test
│   ├── 04_pipeline.py            #   Базовый пайплайн (CatBoost + NumericScaler)
│   ├── 05_training.py            #   Тюнинг гиперпараметров, smearing correction
│   ├── 06_evaluation.py          #   Финальная оценка, метрики, визуализация
│   ├── 07_what_if.py             #   What-If анализ влияния признаков на цену
│   ├── eda_summary.md            #   Сводка по EDA
│   └── final_report.md           #   Полный финальный отчёт
│
├── data/                         # Данные
│   ├── raw/
│   │   └── data.csv              #   Исходные данные (22 676 строк, 12 колонок)
│   └── processed/                #   Обработанные данные (результат пайплайна)
│       ├── preprocessed.csv      #     Очищенные данные (14 634 строк, 22 колонки)
│       ├── X_train.csv           #     Признаки — train (10 248 строк)
│       ├── X_val.csv             #     Признаки — validation (2 190 строк)
│       ├── X_test.csv            #     Признаки — test (2 196 строк)
│       ├── y_train.npy           #     Целевая переменная (log_price) — train
│       ├── y_val.npy             #     Целевая переменная (log_price) — val
│       ├── y_test.npy            #     Целевая переменная (log_price) — test
│       ├── y_test_pred.npy       #     Предсказания модели (в RUB)
│       └── y_val_pred.npy        #     Предсказания модели (в RUB)
│
├── models/                       # Обученные модели
│   └── saved/
│       ├── best_pipeline.pkl     #   Лучшая модель (из 05_training.py)
│       ├── pipeline.pkl          #   Базовая модель (из 04_pipeline.py)
│       └── smearing_factor.npy   #   Duan's smearing correction (0.9999)
│
├── flat_4/                       # Доп. модель для квартир до 4 комнат
│   ├── train_flat4.py            #   Обучение подмодели (price_per_sqm)
│   ├── data_filtered.csv         #   Отфильтрованные данные (11 659 строк)
│   ├── model_flat4.pkl           #   Сохранённая модель
│   ├── y_test_pred.npy           #   Предсказания
│   └── y_test_pred_pps.npy       #   Предсказания в price_per_sqm
│
├── plots/                        # Визуализации
│   ├── eda/                      #   (пусто — для будущих EDA-графиков)
│   └── evaluation/
│       ├── evaluation_plots.png  #   4 панели: predicted vs actual, error dist,
│       │                          #   RMSE by region, RMSE by rooms
│       ├── feature_importance.png #   Топ-15 признаков по важности
│       ├── plot_interpretation.md #   Руководство по интерпретации графиков
│       └── what_if_results.txt   #   Результаты What-If анализа
│
├── Plan/
│   └── plan.md                   #   План проекта (8 этапов)
│
├── notebooks/                    # (пусто — для Jupyter-ноутбуков)
├── tests/                        # (пусто — тесты не реализованы)
├── catboost_info/                #   Внутренние файлы CatBoost (TensorBoard-логи)
├── requirements.txt              #   Зависимости Python
├── task.md                       #   Формальная постановка задачи
└── README.md                     #   Этот файл
```

---

## Описание каждого этапа

### Этап 1. Разведочный анализ данных (EDA)

| Файл | Что делает |
|------|-----------|
| `src/01_eda.py` | Загружает `data/raw/data.csv`. Проверяет пропуски, анализирует распределение `Price` (диапазон, среднее, медиана, аномалии с ценой 1 рубль). Выводит `describe()` для всех числовых колонок. |
| `src/01_eda_part2.py` | Исследует `Minutes to metro` (уникальные значения, топ-значения). Проверяет логику площадей: Living > Area, Kitchen > Living, Kitchen/Living ratio. Проверяет логику этажей: Floor > Number of floors. |
| `src/01_eda_part3.py` | Анализирует `Number of rooms` (распределение), `Apartment type`, `Metro station` (547 уникальных станций — высокая кардинальность), `Region`, `Renovation`. Проверяет выбросы: Floor > 50, Area > 500, Price beyond Q1/Q99. |
| `src/01_eda_part4.py` | Вычисляет корреляции Пирсона между числовыми признаками и `Price`. Показывает уникальные значения `Renovation`. Выводит статистику цены по Region, Number of rooms, Apartment type. |

**Результат:** `src/eda_summary.md` — сводка по всем найденным проблемам в данных.

---

### Этап 2. Предобработка данных

| Файл | Что делает |
|------|-----------|
| `src/02_preprocessing.py` | **Ключевой скрипт очистки.** Удаляет 8 042 записи (35.5%) по 10 фильтрам: Price <= 0, Floor > Number of floors, Number of floors > 50, Floor > 50, Area > 500, нарушения логики площадей, Kitchen/Living ratio вне 0.05–0.5. Заполняет пропуски: числовые — медианой, категориальные — "Unknown", Minutes to metro — медианой по региону. Создаёт 10 новых признаков: `is_first_floor`, `is_last_floor`, `is_middle_floor`, `floor_ratio`, `living_to_area_ratio`, `log_price`, `log_area`, `log_living_area`, `log_kitchen_area`, `price_per_sqm`. |

**Результат:** `data/processed/preprocessed.csv` (14 634 строк, 22 колонки).

---

### Этап 3. Кодирование и разделение данных

| Файл | Что делает |
|------|-----------|
| `src/03_encoding.py` | Загружает `preprocessed.csv`. Целевая переменная — `log_price` (log1p от Price). Определяет 16 числовых и 4 категориальных признака. Кодирует `Renovation` порядочно (0–3). Делит данные 70/15/15 (train/validation/test). Применяет `StandardScaler` к числовым признакам. |

**Результат:** `data/processed/X_train.csv`, `X_val.csv`, `X_test.csv`, `y_train.npy`, `y_val.npy`, `y_test.npy`.

---

### Этап 4. Построение пайплайна

| Файл | Что делает |
|------|-----------|
| `src/04_pipeline.py` | Строит базовый `sklearn.pipeline.Pipeline`: `NumericScaler` (StandardScaler для числовых) + `CatBoostRegressor` (early stopping, 50 раундов). Обучает на train, валидирует на val. Сохраняет базовую модель. |

**Результат:** `models/saved/pipeline.pkl`.

---

### Этап 5. Обучение и настройка модели

| Файл | Что делает |
|------|-----------|
| `src/05_training.py` | **Ключевой скрипт обучения.** Тестирует 8 конфигураций гиперпараметров CatBoost. Применяет **Duan's smearing correction** для обратного преобразования из log-пространства. Использует взвешенную регрессию (sqrt(Area)) — большие квартиры получают больший вес. Выбирает лучшую модель по валидационному RMSE. Вычисляет feature importance. |

**Результат:** `models/saved/best_pipeline.pkl`, `models/saved/smearing_factor.npy`, `data/processed/y_test_pred.npy`.

---

### Этап 6. Оценка модели

| Файл | Что делает |
|------|-----------|
| `src/06_evaluation.py` | Загружает лучшую модель. Вычисляет RMSE/MAE/R2 на тестовой выборке (в RUB). Проверяет ограничение: RMSE <= 15% от средней цены. Группирует ошибки по Region, Number of rooms, Renovation. Строит 4 панели визуализации и график feature importance. |

**Результат:** `plots/evaluation/evaluation_plots.png`, `plots/evaluation/feature_importance.png`.

---

### Этап 7. What-If анализ

| Файл | Что делает |
|------|-----------|
| `src/07_what_if.py` | Загружает лучшую модель и оригинальные данные. Запускает 8 сценариев: площадь +/-20%, расстояние до метро +/-50%, количество комнат, тип дома, этаж, ремонт, регион, комбинированный премиум/эконом. Показывает, как изменения характеристик влияют на предсказанную цену. |

**Результат:** `plots/evaluation/what_if_results.txt`.

---

### Дополнительно

| Файл | Что делает |
|------|-----------|
| `flat_4/train_flat4.py` | Специализированная модель для квартир до 4 комнат (Area <= 200). Предсказывает `price_per_sqm` и умножает на площадь. |
| `src/final_report.md` | Полный финальный отчёт: 11 секций с описанием каждого шага, метрик и выводов. |
| `src/eda_summary.md` | Сводка результатов EDA-анализа. |
| `plots/evaluation/plot_interpretation.md` | Руководство по интерпретации графиков оценки модели. |
| `Plan/plan.md` | План проекта на 8 этапов. |
| `task.md` | Формальная постановка задачи. |

---

## Данные

### Исходные данные (`data/raw/data.csv`)
- **22 676 строк**, 12 колонок
- Признаки: `Apartment type`, `Metro station`, `Minutes to metro`, `Region`, `Number of rooms`, `Area`, `Living area`, `Kitchen area`, `Floor`, `Number of floors`, `Renovation`
- Целевая переменная: `Price`

### Обработанные данные (`data/processed/`)
- **14 634 строки** после очистки (удалено 35.5%)
- 22 колонки: 16 числовых + 4 категориальных + производные признаки
- Разделение: train (10 248), validation (2 190), test (2 196)

---

## Модель

**Архитектура:** CatBoostRegressor + log1p целевой переменной + Duan's smearing correction + sqrt(Area) взвешивание

**Лучшие гиперпараметры:**
- iterations=1000, learning_rate=0.03, depth=6
- l2_leaf_reg=5, random_strength=2, subsample=0.8, colsample_bylevel=0.8

**Метрики на тесте:**
- RMSE = 8.71 млн руб. (21.3% от средней цены)
- MAE = 1.12 млн руб.
- R² = 0.9994

**Топ-3 признака:**
1. `price_per_sqm` — 41.2%
2. `log_area` — 18.8%
3. `Area` — 11.4%

---

## Зависимости

```
pandas
numpy
scikit-learn
catboost
matplotlib
seaborn
```

Установка: `pip install -r requirements.txt`
