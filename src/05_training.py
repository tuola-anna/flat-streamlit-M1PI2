"""
Этап 6. Обучение и настройка модели (обновлённый)

Добавлено:
  - Duan's smearing correction при обратном преобразовании из log-пространства
  - Взвешенная регрессия: веса пропорциональны Area (большие квартиры важнее)
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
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

# Загружаем оригинальные данные для расчёта весов
df_processed = pd.read_csv("data/processed/preprocessed.csv")

# Повторяем тот же split для получения Area по индексам
from sklearn.model_selection import train_test_split
_, df_test_idx = train_test_split(df_processed.index, test_size=0.15, random_state=42)
_, df_test_idx = train_test_split(df_test_idx, test_size=0.176, random_state=42)

# Получаем Area для train/val/test
df_temp_idx, _ = train_test_split(df_processed.index, test_size=0.15, random_state=42)
df_train_val_idx, _ = train_test_split(df_temp_idx, test_size=0.176, random_state=42)

area_train = df_processed.loc[df_train_val_idx, "Area"].values
area_val = df_processed.loc[df_test_idx, "Area"].values

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
print()

# =============================================================================
# Расчёт весов: sqrt(Area) — даёт больший вес большим квартирам
# =============================================================================
w_train = np.sqrt(area_train)
w_val = np.sqrt(area_val)
# Нормализуем веса, чтобы среднее было ~1
w_train = w_train / w_train.mean()
w_val = w_val / w_val.mean()

print(f"Веса (sqrt Area): min={w_train.min():.2f}, max={w_train.max():.2f}, mean={w_train.mean():.2f}")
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
# Кастомный трансформер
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
# Duan's Smearing Correction
# =============================================================================
def compute_smearing_factor(y_true, y_pred):
    """
    Duan's smearing correction:
    При обратном преобразовании log(y) -> y возникает смещение из-за
    нелинейности exp(). Коррекция: multiply_by = mean(exp(residuals)).
    """
    residuals = y_true - y_pred
    return np.mean(np.exp(residuals))

# =============================================================================
# 6.3. Подбор гиперпараметров с весами и smearing correction
# =============================================================================
param_grid = [
    {"iterations": 500, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3, "random_strength": 1, "subsample": 0.8, "colsample_bylevel": 0.8},
    {"iterations": 500, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 5, "random_strength": 1, "subsample": 0.8, "colsample_bylevel": 0.8},
    {"iterations": 500, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 10, "random_strength": 2, "subsample": 0.7, "colsample_bylevel": 0.7},
    {"iterations": 1000, "learning_rate": 0.03, "depth": 6, "l2_leaf_reg": 5, "random_strength": 2, "subsample": 0.8, "colsample_bylevel": 0.8},
    {"iterations": 500, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 5, "random_strength": 1, "subsample": 0.8, "colsample_bylevel": 0.8},
    {"iterations": 500, "learning_rate": 0.05, "depth": 4, "l2_leaf_reg": 10, "random_strength": 2, "subsample": 0.8, "colsample_bylevel": 0.8},
    {"iterations": 300, "learning_rate": 0.1, "depth": 6, "l2_leaf_reg": 5, "random_strength": 1, "subsample": 0.8, "colsample_bylevel": 0.8},
    {"iterations": 500, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 5, "random_strength": 1, "subsample": 0.6, "colsample_bylevel": 0.7},
]

print("Подбор гиперпараметров (с весами + smearing correction)...")
print("-" * 60)

best_rmse = float("inf")
best_params = None
best_pipeline = None
best_smearing = None

for i, params in enumerate(param_grid):
    pipeline = __import__('sklearn.pipeline').pipeline.Pipeline(steps=[
        ("scaler", NumericScaler(numeric_features=numeric_features)),
        ("classifier", CatBoostRegressor(
            loss_function="RMSE",
            eval_metric="RMSE",
            random_seed=42,
            verbose=500,
            **params,
        )),
    ])
    
    # Обучаем с весами
    pipeline.fit(
        X_train, y_train,
        classifier__cat_features=categorical_features,
        classifier__eval_set=(X_val, y_val),
        classifier__sample_weight=w_train,  # <-- Веса
    )
    
    # Предсказания в log-пространстве
    y_train_pred_log = pipeline.predict(X_train)
    y_val_pred_log = pipeline.predict(X_val)
    
    # Duan's smearing correction
    smearing = compute_smearing_factor(y_train, y_train_pred_log)
    
    # Обратное преобразование с коррекцией
    y_train_pred = np.expm1(y_train_pred_log) * smearing
    y_val_pred = np.expm1(y_val_pred_log) * smearing
    
    # RMSE в реальном пространстве
    val_rmse = np.sqrt(mean_squared_error(np.expm1(y_val), y_val_pred))
    
    print(f"Вариант {i+1}: RMSE={val_rmse:,.0f} (smearing={smearing:.4f}) | {params}")
    
    if val_rmse < best_rmse:
        best_rmse = val_rmse
        best_params = params
        best_pipeline = pipeline
        best_smearing = smearing

print("-" * 60)
print(f"Лучший RMSE на validation: {best_rmse:,.0f} руб.")
print(f"Лучшие параметры: {best_params}")
print(f"Smearing factor: {best_smearing:.4f}")
print()

# =============================================================================
# 6.4. Оценка лучшей модели
# =============================================================================
y_train_pred_log = best_pipeline.predict(X_train)
y_val_pred_log = best_pipeline.predict(X_val)
y_test_pred_log = best_pipeline.predict(X_test)

# Smearing correction + обратное преобразование
y_train_pred = np.expm1(y_train_pred_log) * best_smearing
y_val_pred = np.expm1(y_val_pred_log) * best_smearing
y_test_pred = np.expm1(y_test_pred_log) * best_smearing

def evaluate(y_true_log, y_pred_log, y_pred, name):
    rmse = np.sqrt(mean_squared_error(np.expm1(y_true_log), y_pred))
    mae = mean_absolute_error(np.expm1(y_true_log), y_pred)
    r2 = r2_score(np.expm1(y_true_log), y_pred)
    print(f"{name}:")
    print(f"  RMSE: {rmse:,.0f} руб.")
    print(f"  MAE:  {mae:,.0f} руб.")
    print(f"  R2:   {r2:.6f}")
    print()

evaluate(y_train, y_train_pred_log, y_train_pred, "Train")
evaluate(y_val, y_val_pred_log, y_val_pred, "Validation")
evaluate(y_test, y_test_pred_log, y_test_pred, "Test")

# =============================================================================
# Проверка переобучения
# =============================================================================
train_rmse = np.sqrt(mean_squared_error(np.expm1(y_train), y_train_pred))
val_rmse = np.sqrt(mean_squared_error(np.expm1(y_val), y_val_pred))
gap = val_rmse - train_rmse
print(f"Разница RMSE (train vs val): {gap:,.0f} руб.")
if gap < train_rmse * 0.05:
    print("  Статус: ПЕРЕОБУЧЕНИЕ МИНИМАЛЬНОЕ")
elif gap < train_rmse * 0.15:
    print("  Статус: УМЕРЕННОЕ ПЕРЕОБУЧЕНИЕ")
else:
    print("  Статус: СИЛЬНОЕ ПЕРЕОБУЧЕНИЕ — нужно усилить регуляризацию")
print()

# =============================================================================
# Feature importance
# =============================================================================
print("Feature importance (топ-10):")
best_model = best_pipeline.named_steps["classifier"]
importances = best_model.feature_importances_
feat_names = list(X_train.columns)
importance_df = pd.DataFrame({
    "feature": feat_names,
    "importance": importances,
}).sort_values("importance", ascending=False)
print(importance_df.head(10).to_string(index=False))
print()

# =============================================================================
# Сохранение лучшей модели + smearing factor
# =============================================================================
joblib.dump(best_pipeline, "models/saved/best_pipeline.pkl")
# Сохраняем smearing factor отдельно
np.save("models/saved/smearing_factor.npy", best_smearing)
# Сохраняем предсказания для оценки
np.save("data/processed/y_test_pred.npy", y_test_pred)
np.save("data/processed/y_val_pred.npy", y_val_pred)
print(f"Пайплайн сохранён: models/saved/best_pipeline.pkl")
print(f"Smearing factor сохранён: models/saved/smearing_factor.npy ({best_smearing:.4f})")
print(f"Предсказания сохранены: data/processed/y_test_pred.npy")
