"""
Этап 3. Предобработка данных (Preprocessing)

Задачи:
  3.1. Обработка выбросов
  3.2. Заполнение пропусков
  3.3. Создание производных признаков
"""

import pandas as pd
import numpy as np

# =============================================================================
# Загрузка данных
# =============================================================================
df = pd.read_csv("data/raw/data.csv")
print(f"Исходная выборка: {df.shape[0]} строк, {df.shape[1]} колонок")
print(f"Пропуски до обработки:\n{df.isnull().sum().sum()}")
print()

# =============================================================================
# 3.1. Обработка выбросов
# =============================================================================

# Сохраняем исходное количество для отчётности
initial_count = len(df)

# --- 3.1.1. Price: явные аномалии ---
# Цена не может быть <= 0
before = len(df)
df = df[df["Price"] > 0].copy()
print(f"3.1.1 Удалено записей с Price <= 0: {before - len(df)}")

# --- 3.1.2. Minutes to metro: выброс 999 ---
before = len(df)
# В данных 999 нет, но на всякий случай обрабатываем
df.loc[df["Minutes to metro"] == 999, "Minutes to metro"] = np.nan
print(f"3.1.2 Заменено Minutes to metro = 999 на NaN: {before - len(df)}")

# --- 3.1.3. Floor > Number of floors (физически невозможно) ---
before = len(df)
df = df[df["Floor"] <= df["Number of floors"]].copy()
print(f"3.1.3 Удалено записей с Floor > Number of floors: {before - len(df)}")

# --- 3.1.4. Number of floors > 50 (выбросы) ---
before = len(df)
df = df[df["Number of floors"] <= 50].copy()
print(f"3.1.4 Удалено записей с Number of floors > 50: {before - len(df)}")

# --- 3.1.5. Floor > 50 (выбросы) ---
before = len(df)
df = df[df["Floor"] <= 50].copy()
print(f"3.1.5 Удалено записей с Floor > 50: {before - len(df)}")

# --- 3.1.6. Area > 500 (выбросы) ---
before = len(df)
df = df[df["Area"] <= 500].copy()
print(f"3.1.6 Удалено записей с Area > 500: {before - len(df)}")

# --- 3.1.7. Физическая логика площадей ---
# Area > 0, Living area > 0, Kitchen area > 0
before = len(df)
df = df[
    (df["Area"] > 0) &
    (df["Living area"] > 0) &
    (df["Kitchen area"] > 0)
].copy()
print(f"3.1.7 Удалено записей с Area/Living/Kitchen <= 0: {before - len(df)}")

# Living area <= Area
before = len(df)
df = df[df["Living area"] <= df["Area"]].copy()
print(f"3.1.8 Удалено записей с Living area > Area: {before - len(df)}")

# Kitchen area <= Living area
before = len(df)
df = df[df["Kitchen area"] <= df["Living area"]].copy()
print(f"3.1.9 Удалено записей с Kitchen area > Living area: {before - len(df)}")

# --- 3.1.10. Доля кухни: Kitchen / Living в пределах 0.1–0.3 ---
before = len(df)
df = df[
    (df["Kitchen area"] / df["Living area"] >= 0.05) &
    (df["Kitchen area"] / df["Living area"] <= 0.5)
].copy()
print(f"3.1.10 Удалено записей с Kitchen/Living вне диапазона 0.05–0.5: {before - len(df)}")

print(f"\nИтого удалено записей: {initial_count - len(df)} ({100*(initial_count - len(df))/initial_count:.1f}%)")
print(f"Осталось записей: {len(df)}")
print()

# =============================================================================
# 3.2. Заполнение пропусков
# =============================================================================

# Проверяем, есть ли пропуски после фильтрации
missing_before = df.isnull().sum()
print("Пропуски до заполнения:")
print(missing_before[missing_before > 0])
print()

if missing_before.sum() > 0:
    # Числовые — медианой
    numeric_cols = ["Minutes to metro", "Number of rooms", "Area",
                    "Living area", "Kitchen area", "Floor", "Number of floors"]
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"Заполнен пропуск в '{col}' медианой: {median_val}")

    # Категориальные — класс "Unknown"
    categorical_cols = ["Apartment type", "Metro station", "Region", "Renovation"]
    for col in categorical_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna("Unknown")
            print(f"Заполнен пропуск в '{col}' значением 'Unknown'")

    # Minutes to metro — если метро нет, заполняем медианой по региону
    if df["Minutes to metro"].isnull().any():
        median_by_region = df.groupby("Region")["Minutes to metro"].transform("median")
        df["Minutes to metro"] = df["Minutes to metro"].fillna(median_by_region)
        print("Заполнен пропуск в 'Minutes to metro' медианой по региону")

missing_after = df.isnull().sum().sum()
print(f"\nПропуски после заполнения: {missing_after}")
print()

# =============================================================================
# 3.3. Создание производных признаков
# =============================================================================

# Флаги для первого/последнего этажа
df["is_first_floor"] = (df["Floor"] == 1).astype(int)
df["is_last_floor"] = (df["Floor"] == df["Number of floors"]).astype(int)
df["is_middle_floor"] = ((df["Floor"] != 1) & (df["Floor"] != df["Number of floors"])).astype(int)

# Отношение этажа к этажности
df["floor_ratio"] = df["Floor"] / df["Number of floors"]

# Отношение жилой площади к общей
df["living_to_area_ratio"] = df["Living area"] / df["Area"]

# Логарифмирование (борьба со скошенностью)
df["log_price"] = np.log1p(df["Price"])
df["log_area"] = np.log1p(df["Area"])
df["log_living_area"] = np.log1p(df["Living area"])
df["log_kitchen_area"] = np.log1p(df["Kitchen area"])

# Цена за квадратный метр (для анализа)
df["price_per_sqm"] = df["Price"] / df["Area"]

print("Созданные производные признаки:")
derived_cols = ["is_first_floor", "is_last_floor", "is_middle_floor",
                "floor_ratio", "living_to_area_ratio",
                "log_price", "log_area", "log_living_area", "log_kitchen_area",
                "price_per_sqm"]
for col in derived_cols:
    print(f"  {col}: min={df[col].min():.4f}, max={df[col].max():.4f}, "
          f"mean={df[col].mean():.4f}")

print()

# =============================================================================
# Сохранение результата
# =============================================================================
df.to_csv("data/processed/preprocessed.csv", index=False)
print(f"Обработанные данные сохранены: {df.shape[0]} строк, {df.shape[1]} колонок")
