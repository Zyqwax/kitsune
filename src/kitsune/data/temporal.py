"""Bolum 5 ve 7.7 zaman sozlesmesi: kesim hesaplama ve sizintisiz suzme."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Sequence

import pandas as pd

from kitsune.config import HORIZONS, SAFE_DAILY_CUTOFF_HOUR_UTC


def ensure_utc_timestamp(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    """Her turlu tarih/saat degerini UTC timezone-aware pd.Timestamp'e cevirir."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(timezone.utc)
    return ts.tz_convert(timezone.utc)


def ensure_utc_series(series: pd.Series) -> pd.Series:
    """Bir pandas serisini UTC timezone-aware datetime64[ns, UTC] serisine cevirir."""
    if series.empty:
        return pd.to_datetime(series, utc=True)
    return pd.to_datetime(series, utc=True)


def compute_cutoff(
    kickoff_utc: str | datetime | pd.Timestamp,
    horizon: str,
    has_exact_kickoff_time: bool = True,
) -> pd.Timestamp:
    """Baslama saatine ve ufka (T-24h / T-45m) gore tahmin kesimini dondurur.

    Saat bilgisi eksik tarihsel satirlarda (has_exact_kickoff_time=False),
    gun ici ayni tarih maclarinin sizmasini engellemek icin guvenli gunluk kesim uygulanir.
    """
    if horizon not in HORIZONS:
        raise ValueError(f"Gecersiz ufuk: {horizon}. Beklenen: {list(HORIZONS.keys())}")
    ko = ensure_utc_timestamp(kickoff_utc)
    if not has_exact_kickoff_time:
        return safe_historical_cutoff(ko)
    return ko - HORIZONS[horizon]


def safe_historical_cutoff(match_date_utc: str | datetime | pd.Timestamp) -> pd.Timestamp:
    """Saat bilgisi olmayan tarihsel satirlar icin gun baslangici (00:00Z - 1 sn) kesimi."""
    ts = ensure_utc_timestamp(match_date_utc).normalize()
    if SAFE_DAILY_CUTOFF_HOUR_UTC > 0:
        ts = ts + pd.Timedelta(hours=SAFE_DAILY_CUTOFF_HOUR_UTC)
    return ts - pd.Timedelta(seconds=1)


def filter_available_as_of(
    df: pd.DataFrame,
    cutoff_at: str | datetime | pd.Timestamp,
    mode: Literal["live", "historical"] = "live",
    target_fixture_id: str | None = None,
    require_finished: bool = False,
    available_col: str = "available_at",
    first_seen_col: str = "first_seen_at",
    finished_col: str = "match_finished_at",
) -> pd.DataFrame:
    """Zaman sozlesmesine gore sizintisiz kayitlari suzer.

    Kurallar (bolum 5):
    - available_at <= cutoff_at
    - mode == 'live' ise ve first_seen_at varsa: first_seen_at <= cutoff_at
    - target_fixture_id verilirse fixture_id != target_fixture_id
    - require_finished=True ise mac bitis zamani (match_finished_at <= cutoff_at) zorunlu
    """
    if df.empty:
        return df.copy()

    cutoff = ensure_utc_timestamp(cutoff_at)
    avail = ensure_utc_series(df[available_col])
    mask = avail.notna() & (avail <= cutoff)

    if mode == "live" and first_seen_col in df.columns:
        seen = ensure_utc_series(df[first_seen_col])
        mask &= seen.notna() & (seen <= cutoff)

    if target_fixture_id is not None and "fixture_id" in df.columns:
        mask &= df["fixture_id"] != target_fixture_id

    if require_finished:
        if finished_col not in df.columns:
            raise KeyError(
                f"require_finished=True icin '{finished_col}' sutunu zorunludur."
            )
        fin = ensure_utc_series(df[finished_col])
        mask &= fin.notna() & (fin <= cutoff)

    return df.loc[mask].copy()


def latest_version_as_of(
    df: pd.DataFrame,
    cutoff_at: str | datetime | pd.Timestamp,
    key_cols: Sequence[str],
    mode: Literal["live", "historical"] = "live",
    order_cols: Sequence[str] = ("available_at", "ingested_at"),
    available_col: str = "available_at",
) -> pd.DataFrame:
    """Kesim ani itibariyla her anahtar icin bilinen en son surumu secer."""
    eligible = filter_available_as_of(
        df=df,
        cutoff_at=cutoff_at,
        mode=mode,
        available_col=available_col,
    )
    if eligible.empty:
        return eligible

    sort_by = [col for col in order_cols if col in eligible.columns]
    for col in sort_by:
        eligible[col] = ensure_utc_series(eligible[col])
    if sort_by:
        eligible = eligible.sort_values(sort_by, kind="mergesort")
    return eligible.drop_duplicates(subset=list(key_cols), keep="last").reset_index(drop=True)


def resolve_fixture_state_as_of(
    fixture_versions_df: pd.DataFrame,
    as_of: str | datetime | pd.Timestamp,
    mode: Literal["live", "historical"] = "live",
) -> pd.DataFrame:
    """Belirli bir anda bilinen en guncel fikstur surumlerini dondurur (erteleme duyarli)."""
    return latest_version_as_of(
        df=fixture_versions_df,
        cutoff_at=as_of,
        key_cols=("fixture_id",),
        mode=mode,
        order_cols=("available_at", "ingested_at", "version_id"),
    )
