"""
Этап 7. Валидация и оценка

Задачи:
  7.1. Вычислить метрики на тестовой выборке (RMSE, MAE, R²)
  7.2. Проверить ограничение: RMSE <= 15% от средней цены в тесте
  7.3. Группировка ошибок по Region и Number of rooms
  7.4. Визуализация: predicted vs actual, residual plot
  7.5. Feature importance
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# =============================================================================
# Кастомный трансформер (для unpickling модели)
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
# Загрузка данных и модели
# =============================================================================
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = np.load("data/processed/y_test.npy")
pipeline = joblib.load("models/saved/best_pipeline.pkl")

# Загружаем smearing factor
smearing_factor = np.load("models/saved/smearing_factor.npy")
print(f"Smearing factor: {smearing_factor:.4f}")
print()

# Загружаем обработанные данные для анализа по группам
df_processed = pd.read_csv("data/processed/preprocessed.csv")

# Повторяем ТОЧНО тот же split, что был в этапе 4 (03_encoding.py)
# Чтобы получить те же индексы test-выборки
numeric_features = [
    "Minutes to metro", "Number of rooms", "Area", "Living area",
    "Kitchen area", "Floor", "Number of floors",
    "is_first_floor", "is_last_floor", "is_middle_floor",
    "floor_ratio", "living_to_area_ratio",
    "log_area", "log_living_area", "log_kitchen_area", "price_per_sqm",
]
categorical_features = ["Apartment type", "Metro station", "Region", "Renovation"]

# В 03_encoding.py split был на DataFrame с Renovation_encoded
# Добавляем Renovation_encoded в df_processed для точного воспроизведения split
renovation_order = ["Without renovation", "Cosmetic", "European-style renovation", "Designer"]
df_processed["Renovation_encoded"] = df_processed["Renovation"].map(
    {name: idx for idx, name in enumerate(renovation_order)}
)

feature_cols = numeric_features + categorical_features + ["Renovation_encoded"]
X_all = df_processed[feature_cols]

# Тот же split, что в 03_encoding.py
_, test_df = train_test_split(X_all, test_size=0.15, random_state=42)

# Используем сохранённые X_test и y_test для метрик
# Предсказания уже вычислены в training и сохранены (уже в рублях, с smearing correction)
y_test_pred = np.load("data/processed/y_test_pred.npy")

# Переводим из log-пространства обратно в рубли только для actual
y_test_actual = np.expm1(y_test)
# y_test_pred уже в рублях (smearing correction применён в training)
y_test_predicted = y_test_pred

print("=" * 60)
print("ЭТАП 7. ВАЛИДАЦИЯ И ОЦЕНКА")
print("=" * 60)
print()

# =============================================================================
# 7.1-7.2. Метрики на тестовой выборке
# =============================================================================
# RMSE/MAE в реальном пространстве (с smearing correction)
rmse_actual = np.sqrt(mean_squared_error(y_test_actual, y_test_predicted))
mae_actual = mean_absolute_error(y_test_actual, y_test_predicted)
mean_price_test = y_test_actual.mean()

# R² в log-пространстве (корректное сравнение)
y_test_pred_log = pipeline.predict(X_test)
r2 = r2_score(y_test, y_test_pred_log)

print("7.1. МЕТРИКИ НА ТЕСТОВОЙ ВЫБОРКЕ (в рублях):")
print("-" * 60)
print(f"  RMSE:    {rmse_actual:,.0f} руб.")
print(f"  MAE:     {mae_actual:,.0f} руб.")
print(f"  R2:      {r2:.4f}")
print(f"  Средняя цена в тесте: {mean_price_test:,.0f} руб.")
print()

# =============================================================================
# 7.2. Проверка ограничения: RMSE <= 15% от средней цены
# =============================================================================
rmse_percent = (rmse_actual / mean_price_test) * 100
print("7.2. ПРОВЕРКА ОГРАНИЧЕНИЯ:")
print("-" * 60)
print(f"  RMSE / Средняя цена = {rmse_percent:.2f}%")
if rmse_percent <= 15:
    print(f"  Статус: ПРОВЕДЕНО (RMSE <= 15% от средней цены)")
else:
    print(f"  Статус: НЕ ПРОВЕДЕНО (RMSE > 15% от средней цены)")
print()

# =============================================================================
# 7.3. Группировка ошибок по Region и Number of rooms
# =============================================================================
print("7.3. ГРУППИРОВКА ОШИБОК:")
print("-" * 60)

# Создаём DataFrame с предсказаниями и категориальными признаками
df_test_eval = test_df.copy()
df_test_eval["actual_price"] = y_test_actual
df_test_eval["predicted_price"] = y_test_predicted
df_test_eval["error"] = df_test_eval["actual_price"] - df_test_eval["predicted_price"]
df_test_eval["abs_error"] = df_test_eval["error"].abs()
df_test_eval["pct_error"] = (df_test_eval["error"] / df_test_eval["actual_price"] * 100).abs()

# По Region
print("\n  По Region:")
region_stats = df_test_eval.groupby("Region").agg(
    count=("actual_price", "count"),
    mean_price=("actual_price", "mean"),
    mean_pred=("predicted_price", "mean"),
    rmse=("error", lambda x: np.sqrt(np.mean(x**2))),
    mae=("abs_error", "mean"),
    pct_error=("pct_error", "mean"),
).round(2)
print(region_stats.to_string())

# По Number of rooms
print("\n  По Number of rooms:")
rooms_stats = df_test_eval.groupby("Number of rooms").agg(
    count=("actual_price", "count"),
    mean_price=("actual_price", "mean"),
    mean_pred=("predicted_price", "mean"),
    rmse=("error", lambda x: np.sqrt(np.mean(x**2))),
    mae=("abs_error", "mean"),
    pct_error=("pct_error", "mean"),
).round(2)
print(rooms_stats.to_string())

# По Renovation
print("\n  По Renovation:")
reno_stats = df_test_eval.groupby("Renovation").agg(
    count=("actual_price", "count"),
    mean_price=("actual_price", "mean"),
    rmse=("error", lambda x: np.sqrt(np.mean(x**2))),
    pct_error=("pct_error", "mean"),
).round(2)
print(reno_stats.to_string())
print()

# =============================================================================
# 7.4. Визуализация
# =============================================================================
print("7.4. ВИЗУАЛИЗАЦИЯ:")
print("-" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# --- 7.4.1. Predicted vs Actual ---
ax1 = axes[0, 0]
ax1.scatter(df_test_eval["actual_price"], df_test_eval["predicted_price"],
            alpha=0.3, s=10, color="steelblue")
# Диагональ
min_val = min(df_test_eval["actual_price"].min(), df_test_eval["predicted_price"].min())
max_val = max(df_test_eval["actual_price"].max(), df_test_eval["predicted_price"].max())
ax1.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal")
ax1.set_xlabel("Actual Price (руб.)", fontsize=12)
ax1.set_ylabel("Predicted Price (руб.)", fontsize=12)
ax1.set_title("Predicted vs Actual Price", fontsize=14)
ax1.legend()
ax1.set_xscale("log")
ax1.set_yscale("log")

# --- 7.4.2. Residual Distribution ---
ax2 = axes[0, 1]
ax2.hist(df_test_eval["pct_error"], bins=100, color="steelblue", edgecolor="white", alpha=0.7)
ax2.axvline(x=rmse_percent, color="red", linestyle="--", linewidth=2, label=f"RMSE = {rmse_percent:.1f}%")
ax2.set_xlabel("Absolute % Error", fontsize=12)
ax2.set_ylabel("Count", fontsize=12)
ax2.set_title("Distribution of Absolute % Error", fontsize=14)
ax2.legend()

# --- 7.4.3. Errors by Region ---
ax3 = axes[1, 0]
region_rmse = df_test_eval.groupby("Region")["error"].agg(lambda x: np.sqrt(np.mean(x**2)))
region_rmse.plot(kind="bar", ax=ax3, color="steelblue")
ax3.set_xlabel("Region", fontsize=12)
ax3.set_ylabel("RMSE (руб.)", fontsize=12)
ax3.set_title("RMSE by Region", fontsize=14)
ax3.tick_params(axis="x", rotation=45)

# --- 7.4.4. Errors by Number of Rooms ---
ax4 = axes[1, 1]
rooms_rmse = df_test_eval.groupby("Number of rooms")["error"].agg(lambda x: np.sqrt(np.mean(x**2)))
ax4.plot(rooms_rmse.index, rooms_rmse.values, "o-", color="steelblue", linewidth=2)
ax4.set_xlabel("Number of Rooms", fontsize=12)
ax4.set_ylabel("RMSE (руб.)", fontsize=12)
ax4.set_title("RMSE by Number of Rooms", fontsize=14)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("plots/evaluation/evaluation_plots.png", dpi=150, bbox_inches="tight")
print("  Графики сохранены: plots/evaluation/evaluation_plots.png")
print()

# =============================================================================
# 7.5. Feature importance
# =============================================================================
print("7.5. FEATURE IMPORTANCE (топ-15):")
print("-" * 60)
best_model = pipeline.named_steps["classifier"]
importances = best_model.feature_importances_
feat_names = list(X_test.columns)
importance_df = pd.DataFrame({
    "feature": feat_names,
    "importance": importances,
}).sort_values("importance", ascending=False)
print(importance_df.head(15).to_string(index=False))
print()

# --- Визуализация feature importance ---
fig, ax = plt.subplots(figsize=(10, 8))
top_n = 15
top_importance = importance_df.head(top_n)
bars = ax.barh(range(top_n), top_importance["importance"].values, color="steelblue")
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_importance["feature"].values)
ax.set_xlabel("Importance", fontsize=12)
ax.set_title(f"Top {top_n} Feature Importance", fontsize=14)
ax.invert_yaxis()
for bar, val in zip(bars, top_importance["importance"].values):
    ax.text(val + 0.5, bar.get_y() + bar.get_height()/2, f"{val:.1f}%", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("plots/evaluation/feature_importance.png", dpi=150, bbox_inches="tight")
print("  Feature importance сохранена: plots/evaluation/feature_importance.png")
print()

# =============================================================================
# Итоговый отчёт
# =============================================================================
print("=" * 60)
print("ИТОГОВЫЙ ОТЧЁТ")
print("=" * 60)
print(f"  RMSE:      {rmse_actual:,.0f} руб. ({rmse_percent:.1f}% от средней цены)")
print(f"  MAE:       {mae_actual:,.0f} руб.")
print(f"  R2:        {r2:.4f}")
print(f"  Ограничение: {'ПРОВЕДЕНО' if rmse_percent <= 15 else 'НЕ ПРОВЕДЕНО'} (RMSE <= 15%)")
print(f"  Средняя цена в тесте: {mean_price_test:,.0f} руб.")
print(f"  Размер тестовой выборки: {len(df_test_eval)}")
print("=" * 60)
