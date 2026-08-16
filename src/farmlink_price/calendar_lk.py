"""Sri Lankan demand calendar.

Vegetable demand in Sri Lanka is not a smooth weekly cycle. It spikes around
Poya (full-moon) days, collapses during the Sinhala & Tamil New Year shutdown
when the Dambulla economic centre effectively closes, and lifts ahead of
Christmas and Thai Pongal. Encoding these explicitly is worth more than any
amount of extra Fourier terms, because the effect is a level shift on a known
date rather than a smooth seasonal wave.

Poya days are computed astronomically (mean synodic month) rather than
hard-coded, so the calendar extends to any future date without maintenance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Reference new moon: 2000-01-06 18:14 UTC (standard epoch used in lunar
# phase calculations). Mean synodic month from IAU.
_NEW_MOON_EPOCH = pd.Timestamp("2000-01-06 18:14:00")
_SYNODIC_MONTH = 29.530588853
_NEW_TO_FULL = _SYNODIC_MONTH / 2.0


def full_moon_dates(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Full-moon (Poya) dates between start and end, inclusive.

    Uses the mean synodic month. Drift versus true syzygy is under ~14 hours
    across the 2016-2026 window, which cannot move a Poya to a different
    calendar day often enough to matter for a daily price model.
    """
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    k0 = int(np.floor((start - _NEW_MOON_EPOCH).days / _SYNODIC_MONTH)) - 2
    k1 = int(np.ceil((end - _NEW_MOON_EPOCH).days / _SYNODIC_MONTH)) + 2

    stamps = [
        _NEW_MOON_EPOCH + pd.Timedelta(days=k * _SYNODIC_MONTH + _NEW_TO_FULL)
        for k in range(k0, k1 + 1)
    ]
    days = pd.DatetimeIndex(sorted({s.normalize() for s in stamps}))
    return days[(days >= start.normalize()) & (days <= end.normalize())]


def _fixed_festivals(years: range) -> dict[str, list[pd.Timestamp]]:
    """Festivals that fall on (near-)fixed Gregorian dates."""
    out: dict[str, list[pd.Timestamp]] = {
        "sinhala_tamil_new_year": [],
        "thai_pongal": [],
        "christmas": [],
        "independence_day": [],
    }
    for y in years:
        # Aluth Avurudu - the single biggest demand + supply disruption of the
        # year. Markets shut, trucking stops, prices gap on reopening.
        out["sinhala_tamil_new_year"] += [
            pd.Timestamp(year=y, month=4, day=13),
            pd.Timestamp(year=y, month=4, day=14),
        ]
        out["thai_pongal"] += [
            pd.Timestamp(year=y, month=1, day=14),
            pd.Timestamp(year=y, month=1, day=15),
        ]
        out["christmas"] += [pd.Timestamp(year=y, month=12, day=25)]
        out["independence_day"] += [pd.Timestamp(year=y, month=2, day=4)]
    return out


def build_calendar(start, end) -> pd.DataFrame:
    """Daily calendar frame with festival flags and distance-to-event features.

    Returns one row per calendar day with:
      is_poya, is_vesak_poya, is_new_year, is_pongal, is_christmas,
      days_to_new_year, days_since_new_year, days_to_poya, days_since_poya,
      festival_window (any major event within +/-3 days),
      plus weekday / month / Fourier seasonality terms.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    idx = pd.date_range(start, end, freq="D")
    cal = pd.DataFrame(index=idx)
    cal.index.name = "Date"

    poya = full_moon_dates(start, end)
    cal["is_poya"] = cal.index.isin(poya).astype(int)
    # Vesak is the Poya falling in May - the largest religious observance and a
    # distinct demand pattern (vegetarian dansal feeding, so veg demand spikes).
    vesak = pd.DatetimeIndex([d for d in poya if d.month == 5])
    cal["is_vesak_poya"] = cal.index.isin(vesak).astype(int)

    fest = _fixed_festivals(range(start.year - 1, end.year + 2))
    cal["is_new_year"] = cal.index.isin(fest["sinhala_tamil_new_year"]).astype(int)
    cal["is_pongal"] = cal.index.isin(fest["thai_pongal"]).astype(int)
    cal["is_christmas"] = cal.index.isin(fest["christmas"]).astype(int)

    def _signed_distance(events: list[pd.Timestamp]) -> tuple[pd.Series, pd.Series]:
        ev = pd.DatetimeIndex(sorted(set(events)))
        if len(ev) == 0:
            z = pd.Series(999, index=cal.index)
            return z, z.copy()
        vals = ev.values.astype("datetime64[D]").astype(int)
        cur = cal.index.values.astype("datetime64[D]").astype(int)
        pos = np.searchsorted(vals, cur)
        nxt = np.where(pos < len(vals), vals[np.clip(pos, 0, len(vals) - 1)], vals[-1])
        prv = np.where(pos > 0, vals[np.clip(pos - 1, 0, len(vals) - 1)], vals[0])
        to = pd.Series(np.clip(nxt - cur, 0, 180), index=cal.index)
        since = pd.Series(np.clip(cur - prv, 0, 180), index=cal.index)
        return to, since

    cal["days_to_new_year"], cal["days_since_new_year"] = _signed_distance(
        fest["sinhala_tamil_new_year"]
    )
    cal["days_to_poya"], cal["days_since_poya"] = _signed_distance(list(poya))

    major = (
        fest["sinhala_tamil_new_year"]
        + fest["thai_pongal"]
        + fest["christmas"]
        + list(poya)
    )
    to_major, since_major = _signed_distance(major)
    cal["festival_window"] = ((to_major <= 3) | (since_major <= 3)).astype(int)

    # Calendar seasonality
    cal["dow"] = cal.index.dayofweek
    cal["is_sunday"] = (cal["dow"] == 6).astype(int)
    cal["month"] = cal.index.month
    cal["day_of_year"] = cal.index.dayofyear
    cal["year"] = cal.index.year

    # Maha (Oct-Mar, main monsoon crop) vs Yala (Apr-Sep) cultivation seasons.
    # Harvest arrivals differ structurally between them.
    cal["is_maha_season"] = cal.index.month.isin([10, 11, 12, 1, 2, 3]).astype(int)

    # Smooth annual seasonality without one-hot-ing 365 days.
    for k in (1, 2, 3):
        ang = 2 * np.pi * k * cal["day_of_year"] / 365.25
        cal[f"sin_{k}"] = np.sin(ang)
        cal[f"cos_{k}"] = np.cos(ang)

    return cal.reset_index()
