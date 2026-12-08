"""Streamlit dashboard for apartment price prediction."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
import streamlit as st
import joblib

# ---------------------------------------------------------------------------
# Custom transformer required by the pickled pipeline
# ---------------------------------------------------------------------------
class NumericScaler(BaseEstimator, TransformerMixin):
    """Scales only numeric features, passes categorical ones through."""

    def __init__(self, numeric_features=None):
        self.numeric_features = numeric_features
        self.scaler = StandardScaler()

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.scaler.fit(X[self.numeric_features])
        else:
            self.scaler.fit(X[:, : len(self.numeric_features)])
        return self

    def transform(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            X_scaled = X.copy()
            X_scaled[self.numeric_features] = self.scaler.transform(
                X[self.numeric_features]
            )
            return X_scaled
        else:
            X_new = X.copy()
            X_new[:, : len(self.numeric_features)] = self.scaler.transform(
                X[:, : len(self.numeric_features)]
            )
            return X_new


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "saved" / "best_pipeline.pkl"
SMEAR_PATH = BASE_DIR / "models" / "saved" / "smearing_factor.npy"
UNIQUE_PATH = BASE_DIR / "data" / "unique_values.json"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Прогноз цены квартиры",
    layout="wide",
    page_icon=":material/home:",
)

# ---------------------------------------------------------------------------
# Cache: load model, smearing factor, unique values
# ---------------------------------------------------------------------------
@st.cache_data
def load_model():
    """Load the trained CatBoost pipeline."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_smearing_factor():
    """Load the smearing factor."""
    if not SMEAR_PATH.exists():
        return None
    return np.load(SMEAR_PATH, allow_pickle=True).item()


@st.cache_data
def load_unique_values():
    """Load precomputed unique values from data."""
    if not UNIQUE_PATH.exists():
        return None
    with open(UNIQUE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Sidebar — input parameters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header(":material/settings: Параметры квартиры")

    minutes_to_metro = st.number_input(
        "Минут до метро",
        min_value=0,
        max_value=60,
        value=15,
        help="Время пешком до ближайшей станции метро",
    )

    area = st.number_input(
        "Общая площадь (м²)",
        min_value=20,
        max_value=300,
        value=50,
        help="Общая площадь квартиры",
    )

    living_area = st.number_input(
        "Жилая площадь (м²)",
        min_value=10,
        max_value=200,
        value=30,
        help="Суммарная площадь жилых комнат",
    )

    kitchen_area = st.number_input(
        "Площадь кухни (м²)",
        min_value=5,
        max_value=50,
        value=10,
        help="Площадь кухни",
    )

    floor = st.number_input(
        "Этаж",
        min_value=1,
        max_value=50,
        value=5,
        help="Номер этажа",
    )

    num_floors = st.number_input(
        "Этажей в доме",
        min_value=1,
        max_value=50,
        value=17,
        help="Общее количество этажей в доме",
    )

    num_rooms = st.number_input(
        "Количество комнат",
        min_value=0,
        max_value=6,
        value=2,
        help="Общее количество комнат в квартире",
    )

    renovation = st.segmented_control(
        "Ремонт",
        options=[
            "Без ремонта",
            "Косметический",
            "Евроремонт",
            "Дизайнерский",
        ],
        default="Косметический",
        help="Тип ремонта в квартире",
    )

    region = st.segmented_control(
        "Регион",
        options=["Москва", "Московская область"],
        default="Москва",
        help="Расположение квартиры",
    )

# ---------------------------------------------------------------------------
# Load data & model
# ---------------------------------------------------------------------------
model = load_model()
smearing_factor = load_smearing_factor()
unique_values = load_unique_values()

# Errors
if model is None:
    st.error("Модель не найдена: models/saved/best_pipeline.pkl")
    st.stop()

if smearing_factor is None:
    st.error("Smearing factor не найден: models/saved/smearing_factor.npy")
    st.stop()

if unique_values is None:
    st.error("Справочные данные не найдены: data/unique_values.json")
    st.stop()

# ---------------------------------------------------------------------------
# Metro & apartment type selectors
# ---------------------------------------------------------------------------
metro_options = sorted(unique_values["metro_stations"])
apartment_types = sorted(unique_values["apartment_types"])

col_metro, col_apt = st.columns(2)

with col_metro:
    selected_metro = st.selectbox(
        "Станция метро",
        options=metro_options,
        help="Ближайшая станция метро",
    )

with col_apt:
    apartment_type = st.selectbox(
        "Тип квартиры",
        options=apartment_types,
        help="Новостройка или вторичное жильё",
    )

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def build_features(
    minutes_to_metro: int,
    area: int,
    living_area: int,
    kitchen_area: int,
    floor: int,
    num_floors: int,
    num_rooms: int,
    renovation: str,
    metro: str,
    apartment_type: str,
    region: str,
):
    """Build feature DataFrame matching the trained pipeline."""

    # Floor flags
    is_first_floor = int(floor == 1)
    is_last_floor = int(floor == num_floors)
    is_middle_floor = int((floor != 1) and (floor != num_floors))

    # Ratios
    floor_ratio = floor / num_floors if num_floors > 0 else 0.5
    living_to_area_ratio = living_area / area if area > 0 else 0.0

    # Log transforms
    log_area = np.log1p(area)
    log_living_area = np.log1p(living_area)
    log_kitchen_area = np.log1p(kitchen_area)

    # Renovation encoding
    renovation_map = {
        "Без ремонта": 0,
        "Косметический": 1,
        "Евроремонт": 2,
        "Дизайнерский": 3,
    }
    renovation_encoded = renovation_map.get(renovation, 1)

    features = pd.DataFrame(
        {
            "Minutes to metro": [minutes_to_metro],
            "Number of rooms": [num_rooms],
            "Area": [area],
            "Living area": [living_area],
            "Kitchen area": [kitchen_area],
            "Floor": [floor],
            "Number of floors": [num_floors],
            "is_first_floor": [is_first_floor],
            "is_last_floor": [is_last_floor],
            "is_middle_floor": [is_middle_floor],
            "floor_ratio": [floor_ratio],
            "living_to_area_ratio": [living_to_area_ratio],
            "log_area": [log_area],
            "log_living_area": [log_living_area],
            "log_kitchen_area": [log_kitchen_area],
            "price_per_sqm": [0.0],  # placeholder, not used by model
        }
    )

    # Append categorical columns (order matches training data)
    features["Renovation"] = [renovation_encoded]
    features["Metro station"] = [metro]
    features["Apartment type"] = [apartment_type]
    features["Region"] = [region]

    return features, {
        "is_first_floor": is_first_floor,
        "is_last_floor": is_last_floor,
        "is_middle_floor": is_middle_floor,
        "floor_ratio": round(floor_ratio, 4),
        "living_to_area_ratio": round(living_to_area_ratio, 4),
        "log_area": round(log_area, 4),
        "log_living_area": round(log_living_area, 4),
        "log_kitchen_area": round(log_kitchen_area, 4),
    }


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
features_df, feature_vals = build_features(
    minutes_to_metro=minutes_to_metro,
    area=area,
    living_area=living_area,
    kitchen_area=kitchen_area,
    floor=floor,
    num_floors=num_floors,
    num_rooms=num_rooms,
    renovation=renovation,
    metro=selected_metro,
    apartment_type=apartment_type,
    region=region,
)

with st.spinner("Выполняется прогноз..."):
    y_pred_log = model.predict(features_df)
    y_pred = np.expm1(y_pred_log) * smearing_factor

price = y_pred[0]

# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------
st.title(":material/home: Прогноз цены квартиры")

st.markdown("---")

# Price highlight
col_left, col_right = st.columns([2, 1])

with col_left:
    st.metric(
        label="Прогнозируемая цена",
        value=f"{price:,.0f} ₽".replace(",", " "),
        delta=None,
    )

with col_right:
    price_per_sqm = price / area if area > 0 else 0
    st.metric(
        label="Цена за м²",
        value=f"{price_per_sqm:,.0f} ₽".replace(",", " "),
    )

# Warning for extreme values
if price > 500_000_000:
    st.warning(
        ":warning: Прогноз превышает 500 млн ₽. Проверьте введённые параметры."
    )
elif price < 1_000_000:
    st.warning(
        ":warning: Прогноз ниже 1 млн ₽. Проверьте введённые параметры."
    )

# Feature summary
st.markdown("---")
st.subheader(":material.info: Введённые параметры")

summary_data = pd.DataFrame(
    {
        "Параметр": [
            "Минут до метро",
            "Общая площадь",
            "Жилая площадь",
            "Площадь кухни",
            "Этаж",
            "Этажей в доме",
            "Количество комнат",
            "Ремонт",
            "Станция метро",
            "Тип квартиры",
            "Регион",
        ],
        "Значение": [
            f"{minutes_to_metro} мин",
            f"{area} м²",
            f"{living_area} м²",
            f"{kitchen_area} м²",
            f"{floor} из {num_floors}",
            f"{num_floors}",
            str(num_rooms),
            renovation,
            selected_metro,
            apartment_type,
            region,
        ],
    }
)

st.dataframe(
    summary_data,
    width="stretch",
    hide_index=True,
)

# Feature values used by model
st.subheader(":material/graphic_eq: Значения признаков для модели")

feature_summary = pd.DataFrame(
    {
        "Признак": [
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
        ],
        "Значение": [
            minutes_to_metro,
            num_rooms,
            area,
            living_area,
            kitchen_area,
            floor,
            num_floors,
            feature_vals["is_first_floor"],
            feature_vals["is_last_floor"],
            feature_vals["is_middle_floor"],
            feature_vals["floor_ratio"],
            feature_vals["living_to_area_ratio"],
            feature_vals["log_area"],
            feature_vals["log_living_area"],
            feature_vals["log_kitchen_area"],
        ],
    }
)

st.dataframe(
    feature_summary,
    width="stretch",
    hide_index=True,
)

# Footer
st.markdown("---")
st.caption(
    "Прогноз основан на модели CatBoostRegressor, обученной на данных "
    "о продажах квартир в Москве и Московской области."
)
