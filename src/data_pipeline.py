"""Ingestion and leak-free chronological splitting.

A label matures one billing cycle after its snapshot, so a 1-month purge gap separates
partitions (no training label period overlaps the next window):
    TRAIN : 2024-07 .. 2025-06   (12 snapshots)
    gap   : 2025-07
    VALID : 2025-08 .. 2025-09   (threshold / hyper-parameter selection)
    gap   : 2025-10
    TEST  : 2025-11 .. 2025-12   (touched once, for final reporting)
"""
from pathlib import Path

import pandas as pd

from src.preprocessing import DATE_COL, FEATURES, TARGET

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "churn_panel.csv"
WINDOWS = {"train": ("2024-07-01", "2025-06-01"),
           "valid": ("2025-08-01", "2025-09-01"),
           "test": ("2025-11-01", "2025-12-01")}


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[DATE_COL])
    return df.sort_values(DATE_COL, kind="stable").reset_index(drop=True)


def temporal_split(df: pd.DataFrame) -> dict:
    parts = {k: df[(df[DATE_COL] >= a) & (df[DATE_COL] <= b)].copy() for k, (a, b) in WINDOWS.items()}
    assert parts["train"][DATE_COL].max() < parts["valid"][DATE_COL].min() < parts["test"][DATE_COL].min()
    return parts


def xy(part: pd.DataFrame):
    return part[FEATURES], part[TARGET].to_numpy()
