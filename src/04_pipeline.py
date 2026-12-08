"""
Этап 5. Построение ML-пайплайна

Задачи:
  5.1. Использовать sklearn.pipeline.Pipeline
  5.2. ColumnTransformer — разделение на числовые и категориальные
  5.3. StandardScaler для числовых
  5.4. CatBoostRegressor для модели
  5.5. Документировать каждый шаг
"""

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostRegressor
import joblib

# =============================================================================
# Загрузка данных
# =============================================================================
X_train = pd.read_csv("data/processed/X_train.csv")
X_val = pd.read_csv("data/processed/X_val.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = np.load("data/processed/y_train.npy")
y_val = np.load("data/processed/y_val.npy")
y_test = np.load("data/processed/y_test.npy")

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
print()

# =============================================================================
# Определение признаков
# =============================================================================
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

categorical_features = [
    "Apartment type",
    "Metro station",
    "Region",
    "Renovation",
]

# =============================================================================
# 5.1-5.3. Кастомный трансформер для масштабирования числовых признаков
# =============================================================================
class NumericScaler(BaseEstimator, TransformerMixin):
    """Масштабирует только числовые признаки, категориальные пропускает."""
    
    def __init__(self, numeric_features=None):
        self.numeric_features = numeric_features
        self.scaler = StandardScaler()
    
    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.scaler.fit(X[self.numeric_features])
        else:
            self.scaler.fit(X[:, :len(self.numeric_features)])
        return self
    
    def transform(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            X_scaled = X.copy()
            X_scaled[self.numeric_features] = self.scaler.transform(X[self.numeric_features])
            return X_scaled
        else:
            X_new = X.copy()
            X_new[:, :len(self.numeric_features)] = self.scaler.transform(X[:, :len(self.numeric_features)])
            return X_new

# =============================================================================
# 5.4. CatBoostRegressor — модель
# =============================================================================
model = CatBoostRegressor(
    iterations=1000,          # Максимальное количество деревьев
    learning_rate=0.05,       # Скорость обучения
    depth=6,                  # Глубина деревьев
    loss_function="RMSE",     # Метрика оптимизации
    eval_metric="RMSE",       # Метрика для early stopping
    random_seed=42,           # Для воспроизводимости
    verbose=200,              # Вывод каждые 200 итераций
    l2_leaf_reg=3,            # L2-регуляризация (борьба с переобучением)
    random_strength=1,        # Случайность для регуляризации
    subsample=0.8,            # Subsample для регуляризации
    colsample_bylevel=0.8,    # Доля признаков на каждом уровне
    early_stopping_rounds=50, # Early stopping
)

# =============================================================================
# 5.1-5.2. Построение полного пайплайна
# =============================================================================
pipeline = Pipeline(steps=[
    ("scaler", NumericScaler(numeric_features=numeric_features)),
    ("classifier", model),
])

print("Пайплайн построен:")
print(pipeline)
print()

# =============================================================================
# Обучение пайплайна
# =============================================================================
print("Обучение пайплайна...")
print("-" * 60)
pipeline.fit(
    X_train, y_train,
    classifier__cat_features=categorical_features,
    classifier__eval_set=(X_val, y_val),
)
print("-" * 60)
print()

# =============================================================================
# Предварительная оценка на train/val
# =============================================================================
y_train_pred = pipeline.predict(X_train)
y_val_pred = pipeline.predict(X_val)

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate(y_true, y_pred, name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name}:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  R2:   {r2:.4f}")
    print()

evaluate(y_train, y_train_pred, "Train")
evaluate(y_val, y_val_pred, "Validation")

# =============================================================================
# Сохранение пайплайна
# =============================================================================
joblib.dump(pipeline, "models/saved/pipeline.pkl")
print("Пайплайн сохранён: models/saved/pipeline.pkl")
