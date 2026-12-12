"""Single source of truth for Indonesian holiday & Ramadan calendar features (2017-2030)."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Major Indonesian national & religious holidays affecting staple food demand (2017-2030)
# Includes: Tahun Baru Masehi, Tahun Baru Imlek, Idulfitri, Iduladha, Natal
MAJOR_HOLIDAYS_STR = [
    # 2017
    "2017-01-01", "2017-01-28", "2017-06-25", "2017-09-01", "2017-12-25",
    # 2018
    "2018-01-01", "2018-02-16", "2018-06-15", "2018-08-22", "2018-12-25",
    # 2019
    "2019-01-01", "2019-02-05", "2019-06-05", "2019-08-11", "2019-12-25",
    # 2020
    "2020-01-01", "2020-01-25", "2020-05-24", "2020-07-31", "2020-12-25",
    # 2021
    "2021-01-01", "2021-02-12", "2021-05-13", "2021-07-20", "2021-12-25",
    # 2022
    "2022-01-01", "2022-02-01", "2022-05-02", "2022-07-09", "2022-12-25",
    # 2023
    "2023-01-01", "2023-01-22", "2023-04-22", "2023-06-29", "2023-12-25",
    # 2024
    "2024-01-01", "2024-02-10", "2024-04-10", "2024-06-17", "2024-12-25",
    # 2025
    "2025-01-01", "2025-01-29", "2025-03-31", "2025-06-06", "2025-12-25",
    # 2026
    "2026-01-01", "2026-02-17", "2026-03-20", "2026-05-27", "2026-12-25",
    # 2027
    "2027-01-01", "2027-02-06", "2027-03-09", "2027-05-16", "2027-12-25",
    # 2028
    "2028-01-01", "2028-01-26", "2028-02-26", "2028-05-05", "2028-12-25",
    # 2029
    "2029-01-01", "2029-02-13", "2029-02-14", "2029-04-24", "2029-12-25",
    # 2030
    "2030-01-01", "2030-02-03", "2030-02-04", "2030-04-13", "2030-12-25",
    # 2031 anchor so late-Dec 2030 never goes negative
    "2031-01-01",
]

# Approximate/official Ramadan date ranges in Indonesia (2017-2030)
RAMADAN_WINDOWS = [
    ("2017-05-27", "2017-06-24"),
    ("2018-05-17", "2018-06-14"),
    ("2019-05-06", "2019-06-04"),
    ("2020-04-24", "2020-05-23"),
    ("2021-04-13", "2021-05-12"),
    ("2022-04-03", "2022-05-01"),
    ("2023-03-23", "2023-04-21"),
    ("2024-03-12", "2024-04-09"),
    ("2025-03-01", "2025-03-30"),
    ("2026-02-19", "2026-03-19"),
    ("2027-02-08", "2027-03-08"),
    ("2028-01-28", "2028-02-25"),
    ("2029-01-16", "2029-02-13"),
    ("2030-01-05", "2030-02-03"),
    ("2030-12-26", "2031-01-23"),
]

HOLIDAYS_ARR = np.array(sorted(pd.to_datetime(MAJOR_HOLIDAYS_STR)), dtype="datetime64[ns]")
RAMADAN_STARTS = np.array([pd.Timestamp(s) for s, _ in RAMADAN_WINDOWS], dtype="datetime64[ns]")
RAMADAN_ENDS = np.array([pd.Timestamp(e) for _, e in RAMADAN_WINDOWS], dtype="datetime64[ns]")


def add_calendar_features(df: pd.DataFrame, date_col: str = "Tanggal") -> pd.DataFrame:
    """Attach vectorized seasonal, holiday proximity, and Ramadan indicators."""
    out = df.copy()
    dt = pd.to_datetime(out[date_col])
    vals = dt.values.astype("datetime64[ns]")

    out["Hari_Dalam_Tahun"] = dt.dt.dayofyear.astype(int)
    out["Hari_Dalam_Minggu"] = dt.dt.dayofweek.astype(int)

    # Days until NEXT holiday (0 on holiday itself, positive before next holiday)
    next_idx = np.clip(np.searchsorted(HOLIDAYS_ARR, vals, side="left"), 0, len(HOLIDAYS_ARR) - 1)
    days_to_next = ((HOLIDAYS_ARR[next_idx] - vals) / np.timedelta64(1, "D")).astype(int)
    out["Jarak_Ke_Hari_Raya"] = np.maximum(days_to_next, 0)

    # Days since PREVIOUS holiday (0 on holiday itself, positive after holiday)
    prev_idx = np.clip(np.searchsorted(HOLIDAYS_ARR, vals, side="right") - 1, 0, len(HOLIDAYS_ARR) - 1)
    days_since_prev = ((vals - HOLIDAYS_ARR[prev_idx]) / np.timedelta64(1, "D")).astype(int)

    # Pre-holiday window: H-14 to H-1 before a major holiday
    out["Is_Pre_Holiday_14d"] = ((days_to_next >= 1) & (days_to_next <= 14)).astype(int)
    # Post-holiday window: H+0 to H+7 after a major holiday
    out["Is_Post_Holiday_7d"] = ((days_since_prev >= 0) & (days_since_prev <= 7)).astype(int)

    # Ramadan indicator (vectorized across all Ramadan windows)
    in_ramadan = np.zeros(len(vals), dtype=bool)
    for start_d, end_d in zip(RAMADAN_STARTS, RAMADAN_ENDS):
        in_ramadan |= (vals >= start_d) & (vals <= end_d)
    out["Is_Ramadan"] = in_ramadan.astype(int)

    return out
