import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr",
           "promo_used", "rating", "avg_prep_min", "price_tier", "hour_sin",
           "hour_cos", "is_peak", "restaurant_freq", "distance_x_rain"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

_restaurants = None


def _get_restaurants():
    global _restaurants
    if _restaurants is None:
        _restaurants = pd.read_csv("data/restaurants.csv")
    return _restaurants


def build_features(df, freq_counts):
    """Turn raw order rows into clues. freq_counts = {restaurant_id: training order count}."""
    out = df.merge(_get_restaurants(), on="restaurant_id", how="left")
    ts = pd.to_datetime(out["order_ts"])
    out["hour"] = ts.dt.hour
    out["is_peak"] = out["hour"].between(19, 21).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0)
    raining = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["distance_x_rain"] = out["distance_km"] * raining
    band = pd.cut(out["distance_km"], bins=[0, 3, 6, np.inf], labels=["short", "medium", "long"])
    out["distance_band"] = band.astype(object)
    for c in CATEGORICAL:
        out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out[NUMERIC + CATEGORICAL]


def make_preprocessing(drop_first=True):
    """Fill blanks, scale numbers, one-hot the words. Learns only from the data it is fitted on."""
    drop = "first" if drop_first else None
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(drop=drop, handle_unknown="ignore",
                                            sparse_output=False)), CATEGORICAL),
    ])


def eta_split(train):
    """The one practice-quiz split (80/20) used everywhere in Stage 1."""
    return train_test_split(train, test_size=0.2, random_state=42)