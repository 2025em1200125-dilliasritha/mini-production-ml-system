"""Shared feature definitions and the leak-free preprocessing ColumnTransformer."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CONTINUOUS = ["tenure_months", "monthly_charges", "total_charges", "avg_weekly_sessions",
              "support_tickets_30d", "payment_failures_90d", "days_since_last_login"]
BINARY = ["auto_pay_enabled", "discount_active"]
CATEGORICAL = ["contract_type", "plan_tier", "billing_channel", "region"]
FEATURES = CONTINUOUS + BINARY + CATEGORICAL
TARGET = "churn_next_cycle"
ID_COL, DATE_COL = "subscriber_id", "snapshot_date"


class IQROutlierClipper(BaseEstimator, TransformerMixin):
    """Winsorise to [Q1 - k*IQR, Q3 + k*IQR] using bounds learned on TRAIN only.

    If a column has IQR == 0 (sparse count features) the 0.5% / 99.5% quantiles are used
    instead, so the clipper never collapses a column to a constant. NaNs pass through
    untouched (the imputer handles them next).
    """

    def __init__(self, k: float = 3.0):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        lo, hi = q1 - self.k * iqr, q3 + self.k * iqr
        flat = iqr == 0
        if flat.any():
            lo[flat] = np.nanpercentile(X[:, flat], 0.5, axis=0)
            hi[flat] = np.nanpercentile(X[:, flat], 99.5, axis=0)
        self.lower_, self.upper_ = lo, hi
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, names=None):
        return np.asarray(names)


def build_preprocessor() -> ColumnTransformer:
    cont = Pipeline([("clip", IQROutlierClipper(3.0)),
                     ("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())])
    binary = Pipeline([("impute", SimpleImputer(strategy="most_frequent"))])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("cont", cont, CONTINUOUS), ("bin", binary, BINARY),
                              ("cat", cat, CATEGORICAL)], verbose_feature_names_out=False)
