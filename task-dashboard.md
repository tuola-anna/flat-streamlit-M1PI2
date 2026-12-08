---
name: Task Dashboard
description: Создание дашборда, демонстрирующего работу модели.
---

# 1 Цели
1. Получить страницу с дашбордом, на котором пользователь может указать параметры и увидеть прогноз цены квартиры
2. Выложить задачу на облако share.streamlit.io
3. Настроить непрерывный деплой

# 2 Требования к оформлению
 - **Цвета**: #1E90FF, #5b5beb, #ef4aba
 - Мобильная верстка обязательна
 - Использовать `.streamlit/config.toml` для кастомных цветов
 - `st.set_page_config` — layout="wide", title="Прогноз цены квартиры"

# 3 Параметры
Используй **параметры модели**:
- `Minutes to metro` (int, 0–60)
- `Area` (int, 20–300)
- `Living area` (int, 10–200)
- `Kitchen area` (int, 5–50)
- `Floor` (int, 1–50)
- `Number of floors` (int, 1–50)
- `Number of rooms` (int, 0–6)
- `Renovation` (select: "Without renovation", "Cosmetic", "European-style renovation", "Designer")
- `Apartment type` (selectbox: список из данных)
- `Metro station` (selectbox: список из данных, 547 станций)
- `Region` (select: "Moscow", "Moscow region")

# 4 Модель и прогноз

## 4.1 Загрузка модели
- Модель: `models/saved/best_pipeline.pkl` (joblib, CatBoostRegressor pipeline)
- Smearing factor: `models/saved/smearing_factor.npy` (значение: 0.9999)
- Кеширование: `@st.cache_data` для загрузки модели и smearing factor

## 4.2 Feature engineering
Пользователь вводит 11 сырых параметров — приложение само вычисляет производные признаки:

**Флаги этажей:**
- `is_first_floor = (Floor == 1).astype(int)`
- `is_last_floor = (Floor == Number of floors).astype(int)`
- `is_middle_floor = ((Floor != 1) & (Floor != Number of floors)).astype(int)`

**Отношения:**
- `floor_ratio = Floor / Number of floors`
- `living_to_area_ratio = Living area / Area`

**Логарифмы (log1p):**
- `log_area = np.log1p(Area)`
- `log_living_area = np.log1p(Living area)`
- `log_kitchen_area = np.log1p(Kitchen area)`

**Цена за м² (не используется в модели):**
- `price_per_sqm = Price / Area` — **не нужен для прогноза**

## 4.3 Кодирование категориальных признаков
- `Renovation` → ordinal: "Without renovation"=0, "Cosmetic"=1, "European-style renovation"=2, "Designer"=3
- `Metro station`, `Apartment type`, `Region` → CatBoost обрабатывает categorical из коробки

## 4.4 Числовые признаки (16 total)
```
["Minutes to metro", "Number of rooms", "Area", "Living area", "Kitchen area",
 "Floor", "Number of floors", "is_first_floor", "is_last_floor", "is_middle_floor",
 "floor_ratio", "living_to_area_ratio", "log_area", "log_living_area",
 "log_kitchen_area", "price_per_sqm"]
```
После сборки DataFrame — `pipeline.predict(features_df)`

## 4.5 Обратная трансформация
Модель предсказывает в log-пространстве:
```python
y_pred_log = pipeline.predict(features_df)
y_pred = np.expm1(y_pred_log) * smearing_factor
```
Отображение: `f"{y_pred:,.0f} ₽"` (например: `42 500 000 ₽`)

# 5 Справочные данные
- Станции метро, типы квартир, регионы — брать из `data/raw/data.csv`
- Сохранить уникальные значения при старте, кешировать через `@st.cache_data`
- При несуществующей станции метро — показывать `st.warning` и предлагать выбрать из списка

# 6 Обработка ошибок
- Если модель не загрузилась — `st.error("Модель не найдена: models/saved/best_pipeline.pkl")`
- Если smearing factor отсутствует — `st.error("Smearing factor не найден")`
- Валидация диапазонов: `st.number_input` с `min_value`, `max_value`
- Вывод за пределами разумного (>500 млн или <1 млн) — `st.warning`

# 7 Структура проекта
```
Moscow_regression/
├── app.py                          # Streamlit приложение (корень!)
├── .streamlit/
│   └── config.toml                 # Кастомные цвета, theme.base
├── models/saved/
│   ├── best_pipeline.pkl
│   └── smearing_factor.npy
├── data/raw/data.csv               # Для справочных списков
├── src/                            # ML пайплайн (не трогать)
├── requirements.txt                # + streamlit
└── .github/workflows/
    └── streamlit.yml               # CI/CD на push
```

# 8 Зависимости
Добавить в `requirements.txt`:
```
streamlit
```
Остальные пакеты уже есть: `pandas`, `numpy`, `scikit-learn`, `catboost`, `matplotlib`, `seaborn`

# 9 CI/CD (GitHub Actions)
Файл: `.github/workflows/streamlit.yml`
- Триггер: `push` на ветку `main`
- Действие: `streamlit-py` action для деплоя на share.streamlit.io
- Или: webhook / manual deploy через Streamlit Cloud

# 10 Linting
- Строго `ruff` (наследование Black + Flake8)
- Форматирование кода по стандарту PEP 8
- Запрет на `wildcard imports` (`from x import *`)
