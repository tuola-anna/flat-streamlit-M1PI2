"""
What-If Analysis - How apartment features affect predicted price.
Uses original data from preprocessed.csv for display.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path


class NumericScaler(BaseEstimator, TransformerMixin):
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


# Load model
MODEL_PATH = Path("models/saved/best_pipeline.pkl")
SMEARING_PATH = Path("models/saved/smearing_factor.npy")
pipeline = joblib.load(MODEL_PATH)
smearing_factor = float(np.load(SMEARING_PATH))

print("=" * 70)
print("  WHAT-IF ANALYSIS - How apartment features affect predicted price")
print("=" * 70)
print(f"  Model:      {MODEL_PATH}")
print(f"  Smearing:   {smearing_factor:.4f}")
print(f"  Features:   {len(pipeline.named_steps['classifier'].feature_importances_)}")
print("=" * 70)
print()

# Load data
X_test = pd.read_csv("data/processed/X_test.csv")
y_test_pred = np.load("data/processed/y_test_pred.npy")
df_orig = pd.read_csv("data/processed/preprocessed.csv")

# Replicate the same split to get test indices
y = df_orig["log_price"].values
X_all = df_orig[["Minutes to metro", "Number of rooms", "Area", "Living area",
                  "Kitchen area", "Floor", "Number of floors", "is_first_floor",
                  "is_last_floor", "is_middle_floor", "floor_ratio",
                  "living_to_area_ratio", "log_area", "log_living_area",
                  "log_kitchen_area", "price_per_sqm", "Apartment type",
                  "Metro station", "Region", "Renovation"]]
X_train, X_test_split, y_train, y_test_split = train_test_split(
    X_all, y, test_size=0.15, random_state=42)
X_train2, X_val, y_train2, y_val = train_test_split(
    X_train, y_train, test_size=0.176, random_state=42)
test_indices = X_test_split.index.tolist()
idx_map = {i: test_indices[i] for i in range(len(test_indices))}


def predict_price(row):
    pred_log = pipeline.predict(row.to_frame().T)[0]
    return np.expm1(pred_log) * smearing_factor


def show_prediction(row, label="Base apartment"):
    price = predict_price(row)
    oi = idx_map.get(row.name, 0)
    orig = df_orig.iloc[oi]
    print(f"  {label}:")
    print(f"    Predicted price:     {price:,.0f} RUB")
    print(f"    Total area:          {orig['Area']:.1f} sq.m.")
    print(f"    Living area:          {orig['Living area']:.1f} sq.m.")
    print(f"    Kitchen:              {orig['Kitchen area']:.1f} sq.m.")
    print(f"    Rooms:                {orig['Number of rooms']}")
    print(f"    Floor:                {orig['Floor']} / {orig['Number of floors']}")
    print(f"    To metro (min):       {orig['Minutes to metro']:.0f}")
    print(f"    Renovation:           {orig['Renovation']}")
    print(f"    Building type:        {orig['Apartment type']}")
    print(f"    Region:               {orig['Region']}")
    print()
    return price


def _set(row, *pairs):
    for key, val in zip(pairs[::2], pairs[1::2]):
        row[key] = val
    return row


# SCENARIO 1: Area
print()
print("=" * 70)
print("  SCENARIO 1 - Impact of total area on price")
print("=" * 70)
base_idx = 0
base_row = X_test.iloc[base_idx].copy()
base_price = show_prediction(base_row, "Base apartment")
for name, mult in [("-20% area", 0.8), ("-10% area", 0.9), ("+10% area", 1.1), ("+20% area", 1.2)]:
    row = base_row.copy()
    row = _set(row, "Area", row["Area"] * mult, "Living area", row["Living area"] * mult)
    price = predict_price(row)
    pct = (price - base_price) / base_price * 100
    arrow = "up" if pct > 0 else "down" if pct < 0 else "flat"
    print(f"  {name:15s}: {price:,.0f} RUB  ({arrow} {abs(pct):.1f}%)")

# SCENARIO 2: Metro
print()
print("=" * 70)
print("  SCENARIO 2 - Impact of distance to metro")
print("=" * 70)
base_row2 = X_test.iloc[base_idx].copy()
base_price2 = show_prediction(base_row2, "Base apartment")
for name, mult in [("-50% to metro", 0.5), ("-25% to metro", 0.75),
                    ("+25% to metro", 1.25), ("+50% to metro", 1.5)]:
    row = base_row2.copy()
    row["Minutes to metro"] = max(1, row["Minutes to metro"] * mult)
    price = predict_price(row)
    pct = (price - base_price2) / base_price2 * 100
    arrow = "up" if pct > 0 else "down" if pct < 0 else "flat"
    print(f"  {name:15s}: {price:,.0f} RUB  ({arrow} {abs(pct):.1f}%)")

# SCENARIO 3: Rooms
print()
print("=" * 70)
print("  SCENARIO 3 - Impact of number of rooms")
print("=" * 70)
base_row3 = X_test.iloc[base_idx].copy()
base_price3 = show_prediction(base_row3, "Base apartment")
rooms = base_row3["Number of rooms"]
for offset in [-1, 0, 1, 2]:
    nr = max(0, rooms + offset)
    suffix = "" if offset == 0 else f" ({'+' if offset > 0 else ''}{offset})"
    row = base_row3.copy()
    row["Number of rooms"] = nr
    price = predict_price(row)
    pct = (price - base_price3) / base_price3 * 100
    arrow = "up" if pct > 0 else "down" if pct < 0 else "flat"
    print(f"  {nr} rooms.{suffix:6s}: {price:,.0f} RUB  ({arrow} {abs(pct):.1f}%)")

# SCENARIO 4: Building type
print()
print("=" * 70)
print("  SCENARIO 4 - Building type comparison")
print("=" * 70)
base_row4 = X_test.iloc[base_idx].copy()
base_price4 = show_prediction(base_row4, "Base apartment")
for apt in X_test["Apartment type"].unique()[:6]:
    row = base_row4.copy()
    row["Apartment type"] = apt
    price = predict_price(row)
    pct = (price - base_price4) / base_price4 * 100
    arrow = "up" if pct > 0 else "down" if pct < 0 else "flat"
    print(f"  {str(apt):20s}: {price:,.0f} RUB  ({arrow} {abs(pct):.1f}%)")

# SCENARIO 5: Floor
print()
print("=" * 70)
print("  SCENARIO 5 - Impact of floor")
print("=" * 70)
base_row5 = X_test.iloc[base_idx].copy()
total_floors = base_row5["Number of floors"]
base_floor = base_row5["Floor"]
base_price5 = show_prediction(base_row5, "Base apartment")
for off in [-2, -1, 0, 1, 2]:
    nf = max(1, min(int(total_floors), base_floor + off))
    label = "base" if off == 0 else f"{'up' if off > 0 else 'down'} {abs(off)} fl"
    row = base_row5.copy()
    row["Floor"] = nf
    price = predict_price(row)
    pct = (price - base_price5) / base_price5 * 100
    arrow = "up" if pct > 0 else "down" if pct < 0 else "flat"
    print(f"  Floor {nf} ({label:10s}): {price:,.0f} RUB  ({arrow} {abs(pct):.1f}%)")

# SCENARIO 6: Renovation
print()
print("=" * 70)
print("  SCENARIO 6 - Renovation type comparison")
print("=" * 70)
base_row6 = X_test.iloc[base_idx].copy()
base_price6 = show_prediction(base_row6, "Base apartment")
for ren in X_test["Renovation"].unique()[:6]:
    row = base_row6.copy()
    row["Renovation"] = ren
    price = predict_price(row)
    pct = (price - base_price6) / base_price6 * 100
    arrow = "up" if pct > 0 else "down" if pct < 0 else "flat"
    print(f"  {str(ren):25s}: {price:,.0f} RUB  ({arrow} {abs(pct):.1f}%)")

# SCENARIO 7: Region
print()
print("=" * 70)
print("  SCENARIO 7 - Region comparison")
print("=" * 70)
base_row7 = X_test.iloc[base_idx].copy()
base_price7 = show_prediction(base_row7, "Base apartment")
for reg in X_test["Region"].unique():
    row = base_row7.copy()
    row["Region"] = reg
    price = predict_price(row)
    pct = (price - base_price7) / base_price7 * 100
    arrow = "up" if pct > 0 else "down" if pct < 0 else "flat"
    print(f"  {str(reg):25s}: {price:,.0f} RUB  ({arrow} {abs(pct):.1f}%)")

# SCENARIO 8: Combined
print()
print("=" * 70)
print("  SCENARIO 8 - Combined: Premium vs Economy")
print("=" * 70)
print()
premium = X_test.iloc[base_idx].copy()
premium = _set(premium, "Area", premium["Area"] * 1.3,
               "Living area", premium["Living area"] * 1.3,
               "Minutes to metro", max(1, premium["Minutes to metro"] * 0.5),
               "Number of rooms", premium["Number of rooms"] + 1)
print("  Premium (base +30% area, closer to metro, +1 room):")
pp = show_prediction(premium, "")
print(f"    Gain vs base:  {pp - base_price7:,.0f} RUB ({(pp / base_price7 - 1) * 100:.1f}%)")
print()
economy = X_test.iloc[base_idx].copy()
economy = _set(economy, "Area", economy["Area"] * 0.7,
               "Living area", economy["Living area"] * 0.7,
               "Minutes to metro", economy["Minutes to metro"] * 1.5,
               "Number of rooms", max(0, economy["Number of rooms"] - 1))
print("  Economy (base -30% area, farther from metro, -1 room):")
ep = show_prediction(economy, "")
print(f"    Loss vs base:  {ep - base_price7:,.0f} RUB ({(ep / base_price7 - 1) * 100:.1f}%)")

# Feature importance
print()
print("=" * 70)
print("  FEATURE IMPORTANCE - Top 10")
print("=" * 70)
model = pipeline.named_steps["classifier"]
imps = model.feature_importances_
feat_names = list(X_test.columns)
imp_df = pd.DataFrame({"feature": feat_names, "importance": imps}).sort_values("importance", ascending=False)
print(imp_df.head(10).to_string(index=False))
print()

# Summary
print("=" * 70)
print("  SUMMARY")
print("=" * 70)
print(f"  Base apartment (index {base_idx}):")
print(f"    Predicted price:  {base_price7:,.0f} RUB")
print(f"    Actual price:     {y_test_pred[base_idx]:,.0f} RUB")
if y_test_pred[base_idx] > 0:
    err_pct = abs(y_test_pred[base_idx] - base_price7) / y_test_pred[base_idx] * 100
    print(f"    Error:            {abs(y_test_pred[base_idx] - base_price7):,.0f} RUB ({err_pct:.1f}%)")
print()
print("=" * 70)
print("  Done!")
print("=" * 70)
