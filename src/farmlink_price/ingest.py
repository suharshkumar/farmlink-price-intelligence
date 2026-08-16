"""Data acquisition.

Two upstream sources, both free and unauthenticated:

1. Daily wholesale/retail vegetable prices for Dambulla and Pettah, published
   by the Central Bank of Sri Lanka in its daily price reports and packaged
   for redistribution as the CRAN dataset `vegetablesSriLanka` (GPL-3).
2. Daily reanalysis weather for the three agro-climatic zones that feed those
   markets, from the Open-Meteo historical archive (ERA5).

Both are cached to data/raw so the rest of the pipeline is reproducible and
runs offline after the first fetch.
"""
from __future__ import annotations

import io
import tarfile
import warnings
from pathlib import Path

import pandas as pd
import requests

from . import config as C

_UA = {"User-Agent": "farmlink-price-intelligence/1.0 (research prototype)"}


# --------------------------------------------------------------------------
# Prices
# --------------------------------------------------------------------------
def download_price_archive(force: bool = False) -> Path:
    """Fetch the CRAN source tarball and cache the embedded .rda."""
    rda_path = C.RAW / "vegetables_srilanka.rda"
    if rda_path.exists() and not force:
        return rda_path

    resp = requests.get(C.CRAN_PKG_URL, timeout=120, headers=_UA)
    resp.raise_for_status()

    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tar:
        member = tar.extractfile(C.CRAN_RDA_MEMBER)
        if member is None:
            raise RuntimeError(f"{C.CRAN_RDA_MEMBER} missing from CRAN tarball")
        rda_path.write_bytes(member.read())

    return rda_path


def load_prices(force: bool = False) -> pd.DataFrame:
    """Return tidy prices: Date, Item, Type, Market, Price (LKR/kg).

    The R `Date` column deserialises as days-since-epoch, and the tibble class
    stack triggers a wall of harmless "missing constructor" warnings from
    `rdata`; both are handled here so callers get a plain DataFrame.
    """
    import rdata  # imported lazily: only needed on a cold cache

    out = C.RAW / "prices_raw.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)

    rda_path = download_price_archive(force=force)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = rdata.parser.parse_file(rda_path)
        converted = rdata.conversion.convert(parsed)

    df = converted["vegetables.srilanka"]
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(df["Date"], unit="D", origin="1970-01-01"),
            "Item": df["Item"].astype(str),
            "Type": df["Type"].astype(str),
            "Market": df["Market"].astype(str),
            "Price": pd.to_numeric(df["Price"], errors="coerce"),
        }
    ).sort_values(["Item", "Market", "Type", "Date"], ignore_index=True)

    df.to_parquet(out, index=False)
    return df


# --------------------------------------------------------------------------
# Weather
# --------------------------------------------------------------------------
def fetch_weather_site(
    site: str, lat: float, lon: float, start: str, end: str, force: bool = False
) -> pd.DataFrame:
    """Daily ERA5 reanalysis for one location, cached to parquet."""
    out = C.RAW / f"weather_{site}.parquet"
    if out.exists() and not force:
        cached = pd.read_parquet(out)
        if cached["Date"].min() <= pd.Timestamp(start) and cached["Date"].max() >= pd.Timestamp(end):
            return cached

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(C.WEATHER_DAILY_VARS),
        "timezone": "Asia/Colombo",
    }
    resp = requests.get(C.OPEN_METEO_URL, params=params, timeout=180, headers=_UA)
    resp.raise_for_status()
    daily = resp.json()["daily"]

    wx = pd.DataFrame(daily).rename(columns={"time": "Date"})
    wx["Date"] = pd.to_datetime(wx["Date"])
    wx.insert(1, "site", site)
    wx.to_parquet(out, index=False)
    return wx


def load_weather(start: str, end: str, force: bool = False) -> pd.DataFrame:
    """Long-format weather for every configured supply zone."""
    out = C.RAW / "weather_all.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)

    frames = [
        fetch_weather_site(site, lat, lon, start, end, force=force)
        for site, (lat, lon) in C.WEATHER_SITES.items()
    ]
    wx = pd.concat(frames, ignore_index=True)
    wx.to_parquet(out, index=False)
    return wx


def ingest_all(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch prices, then weather spanning the price window plus a lead-in.

    The lead-in matters: rainfall 60-90 days before harvest is the mechanism by
    which weather moves price, so the weather series must start well before the
    first price observation or the earliest rows lose their lagged features.
    """
    prices = load_prices(force=force)
    start = (prices["Date"].min() - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    end = prices["Date"].max().strftime("%Y-%m-%d")
    weather = load_weather(start, end, force=force)
    return prices, weather
