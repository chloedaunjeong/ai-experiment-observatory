"""Preprocessing. It lives inside the sklearn Pipeline, so it is fit on the
training rows only and simply applied to validation and test rows."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def feature_columns(df: pd.DataFrame, include_leaky: bool = False) -> list[str]:
    cols = [c for c in df.columns if c != config.TARGET]
    if not include_leaky:
        cols = [c for c in cols if c not in config.LEAKY_FEATURES]
    return cols


def split_xy(df: pd.DataFrame, include_leaky: bool = False):
    X = df[feature_columns(df, include_leaky)]
    y = (df[config.TARGET] == config.POSITIVE_LABEL).astype(int)
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    # "unknown" is kept as its own category: in this dataset it is a real answer
    # (the bank did not record it), not a missing value to impute.
    categorical = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype) in ("string", "str", "category")]
    numeric = [c for c in X.columns if c not in categorical]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )
