"""
Этап 4. Кодирование признаков (Encoding)

Задачи:
  4.1. Масштабирование числовых признаков (StandardScaler)
  4.2. Кодирование категориальных признаков (CatBoost)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder

# =============================================================================
# Загрузка обработанных данных
# =============================================================================
df = pd.read_csv("data/processed/preprocessed.csv")
print(f"Загружено: {df.shape[0]} строк, {df.shape[1]} колонок")
print()

# =============================================================================
# Подготовка целевой переменной
# =============================================================================
y = df["log_price"].values  # Используем log_price для борьбы со скошенностью

# =============================================================================
# Определение признаков
# =============================================================================

# Числовые признаки (исходные + производные)
numeric_features = [
    "Minutes to metro",
    "Number of rooms",
    "Area",
    "Living area",
    "Kitchen area",
    "Floor",
    "Number of floors",
    "is_first_floor",
    "is_last_floor",
    "is_middle_floor",
    "floor_ratio",
    "living_to_area_ratio",
    "log_area",
    "log_living_area",
    "log_kitchen_area",
    "price_per_sqm",
]

# Категориальные признаки (CatBoost обработает их из коробки)
categorical_features = [
    "Apartment type",
    "Metro station",
    "Region",
    "Renovation",
]

# =============================================================================
# 4.2. Кодирование категориальных признаков
# =============================================================================

# Renovation — упорядоченное кодирование (0–3)
renovation_order = ["Without renovation", "Cosmetic", "European-style renovation", "Designer"]
df["Renovation_encoded"] = df["Renovation"].map(
    {name: idx for idx, name in enumerate(renovation_order)}
)

# Проверяем, что все значения закодированы
print("Кодирование Renovation:")
print(df["Renovation_encoded"].value_counts().sort_index())
print()

# =============================================================================
# Разделение на train/validation/test (70/15/15)
# =============================================================================
X_temp, X_test, y_temp, y_test = train_test_split(
    df[numeric_features + categorical_features + ["Renovation_encoded"]],
    y,
    test_size=0.15,
    random_state=42,
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.176,  # ~15% от оставшихся 85% ≈ 15% от всего
    random_state=42,
)

print(f"Train: {X_train.shape[0]} строк")
print(f"Validation: {X_val.shape[0]} строк")
print(f"Test: {X_test.shape[0]} строк")
print()

# =============================================================================
# 4.1. Масштабирование числовых признаков
# =============================================================================
scaler = StandardScaler()

X_train[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_val[numeric_features] = scaler.transform(X_val[numeric_features])
X_test[numeric_features] = scaler.transform(X_test[numeric_features])

print("Масштабирование выполнено (StandardScaler)")
print()

# =============================================================================
# Проверка данных
# =============================================================================
print("Train — первые 3 строки:")
print(X_train.head(3))
print()

print("Категориальные признаки (train):")
for col in categorical_features:
    print(f"  {col}: {X_train[col].nunique()} уникальных")
print(f"  Renovation_encoded: {X_train['Renovation_encoded'].nunique()} уникальных")
print()

# =============================================================================
# Сохранение
# =============================================================================
X_train.to_csv("data/processed/X_train.csv", index=False)
X_val.to_csv("data/processed/X_val.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)
np.save("data/processed/y_train.npy", y_train)
np.save("data/processed/y_val.npy", y_val)
np.save("data/processed/y_test.npy", y_test)

print("Данные сохранены:")
print("  data/processed/X_train.csv")
print("  data/processed/X_val.csv")
print("  data/processed/X_test.csv")
print("  data/processed/y_train.npy")
print("  data/processed/y_val.npy")
print("  data/processed/y_test.npy")
