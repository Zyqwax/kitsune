"""Football-Data.co.uk veri cekici: 11 hedef lig, 2006/07-2026/27, onbellek ve Parquet/DuckDB kaydi.

Kullanim:
    python scripts/fetch_football_data.py --pilot-only --out-dir data
    python scripts/fetch_football_data.py --out-dir data
"""

from __future__ import annotations

import argparse
import io
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

import pandas as pd

from kitsune.config import PILOT_LEAGUES, TARGET_LEAGUES
from kitsune.data.ingestion import (
    archive_raw_payload,
    ingest_combined_maclar_csv,
    normalize_season_label,
)
from kitsune.data.schema import ParquetDuckDBStore

URL_TEMPLATE = "https://www.football-data.co.uk/mmz4281/{sezon}/{lig}.csv"

RAW_COLUMNS: tuple[str, ...] = (
    "Date",
    "Time",
    "Referee",
    "HomeTeam",
    "AwayTeam",
    "FTHG",
    "FTAG",
    "FTR",
    "HTHG",
    "HTAG",
    "HS",
    "AS",
    "HST",
    "AST",
    "HC",
    "AC",
    "HF",
    "AF",
    "HY",
    "AY",
    "HR",
    "AR",
    "B365H",
    "B365D",
    "B365A",
    "PSH",
    "PSD",
    "PSA",
    "AvgH",
    "AvgD",
    "AvgA",
    "MaxH",
    "MaxD",
    "MaxA",
    "B365CH",
    "B365CD",
    "B365CA",
    "PSCH",
    "PSCD",
    "PSCA",
    "AvgCH",
    "AvgCD",
    "AvgCA",
)


def season_codes(start_year: int, end_year: int) -> list[str]:
    """Baslangic-bitis yili araligindan Football-Data sezon kodlari ('0607'..'2627') uretir."""
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(start_year, end_year + 1)]


def _download_bytes_with_backoff(url: str, retries: int = 3, base_sleep: float = 0.6) -> bytes | None:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; KitsuneResearch/0.1)"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if attempt == retries - 1:
                raise
        except Exception:
            if attempt == retries - 1:
                raise
        time.sleep(base_sleep * (2**attempt))
    return None


def fetch_single_season(
    league: str,
    season_code: str,
    cache_dir: Path,
    raw_archive_dir: Path,
    refresh: bool = False,
    retries: int = 3,
    sleep_sec: float = 0.4,
) -> pd.DataFrame | None:
    """Tek lig-sezon CSV dosyasini onbellekten okur veya indirip arsivler."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{league}_{season_code}.csv"

    payload: bytes | None = None
    if cache_file.exists() and not refresh:
        payload = cache_file.read_bytes()
    else:
        url = URL_TEMPLATE.format(sezon=season_code, lig=league)
        try:
            payload = _download_bytes_with_backoff(url, retries=retries, base_sleep=max(sleep_sec, 0.3))
        except Exception as exc:
            print(f"  ATLANDI {league} {season_code}: {exc}")
            return None
        if payload is None:
            return None
        cache_file.write_bytes(payload)
        archive_raw_payload(
            archive_dir=raw_archive_dir,
            source="football_data_co_uk",
            request_scope=f"{league}:{season_code}",
            payload=payload,
            schema_license_version="fd_csv_v1",
            ext="csv",
        )
        time.sleep(sleep_sec)

    try:
        text = payload.decode("latin-1", errors="replace")
        df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    except Exception as exc:
        print(f"  PARSE HATASI {league} {season_code}: {exc}")
        return None

    if df.empty or "HomeTeam" not in df.columns or "AwayTeam" not in df.columns:
        return None

    df = df.reindex(columns=list(RAW_COLUMNS))
    df["Date"] = df["Date"].astype(str).str.strip()
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTR"]).copy()
    if df.empty:
        return None

    df["Lig"] = league
    df["LigAdi"] = TARGET_LEAGUES.get(league, league)
    df["Sezon"] = normalize_season_label(season_code)
    df["SezonKodu"] = season_code
    return df


def fetch_all(
    leagues: Sequence[str],
    start_year: int,
    end_year: int,
    out_dir: Path,
    refresh: bool = False,
    retries: int = 3,
    sleep_sec: float = 0.4,
) -> Path:
    """Secili lig/sezonlari indirir, maclar.csv ve Parquet/DuckDB tablolarini yazar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "raw_cache"
    raw_archive_dir = out_dir / "raw_archive"
    codes = season_codes(start_year, end_year)

    parts: list[pd.DataFrame] = []
    for lg in leagues:
        for code in codes:
            print(f"Kontrol/Indirme: {lg} ({normalize_season_label(code)})")
            df = fetch_single_season(
                league=lg,
                season_code=code,
                cache_dir=cache_dir,
                raw_archive_dir=raw_archive_dir,
                refresh=refresh,
                retries=retries,
                sleep_sec=sleep_sec,
            )
            if df is not None and not df.empty:
                parts.append(df)

    if not parts:
        raise RuntimeError("Hicbir gecerli mac verisi indirilemedi.")

    combined = pd.concat(parts, ignore_index=True)
    combined["_sort_dt"] = pd.to_datetime(combined["Date"], dayfirst=True, format="mixed", errors="coerce")
    combined = combined.sort_values(["_sort_dt", "Lig", "HomeTeam"]).drop(columns=["_sort_dt"]).reset_index(drop=True)

    maclar_path = out_dir / "maclar.csv"
    combined.to_csv(maclar_path, index=False)
    print(f"\nToplam {len(combined)} mac -> {maclar_path}")

    # Kanonik tablolari Parquet/DuckDB deposuna da yaz
    tables = ingest_combined_maclar_csv(combined)
    store = ParquetDuckDBStore(out_dir / "parquet_lake", db_path=out_dir / "kitsune.duckdb")
    if not tables["fixture_version"].empty:
        store.write_parquet("fixture_version", tables["fixture_version"], partition_cols=("league_code", "season"))
    if not tables["team_match"].empty:
        store.write_parquet("team_match", tables["team_match"], partition_cols=("league_code", "season"))
    if not tables["odds_snapshot"].empty:
        store.write_parquet("odds_snapshot", tables["odds_snapshot"])

    # Kapsam ozeti
    summary = (
        combined.groupby(["Lig", "LigAdi"], sort=True)
        .agg(
            mac=("FTR", "size"),
            ilk_sezon=("Sezon", "min"),
            son_sezon=("Sezon", "max"),
            saat_dolu_pct=("Time", lambda s: round(float(s.notna().mean() * 100), 1)),
            sut_dolu_pct=("HS", lambda s: round(float(s.notna().mean() * 100), 1)),
            oran_oncesi_pct=("B365H", lambda s: round(float(s.notna().mean() * 100), 1)),
            oran_kapanis_pct=("B365CH", lambda s: round(float(s.notna().mean() * 100), 1)),
        )
        .reset_index()
    )
    summary_path = out_dir / "fetch_coverage_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("\nLig Kapsam Ozeti:")
    print(summary.to_string(index=False))
    return maclar_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Kitsune Football-Data.co.uk veri cekici")
    parser.add_argument("--leagues", nargs="*", default=None, help="Ornegin: T1 E0 E1")
    parser.add_argument("--pilot-only", action="store_true", help="Yalniz T1, E0 ve E1 indir")
    parser.add_argument("--start-year", type=int, default=2006)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--refresh", action="store_true", help="Onbellekteki CSV'leri yeniden indir")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=0.4)
    args = parser.parse_args()

    if args.leagues:
        leagues = list(args.leagues)
    elif args.pilot_only:
        leagues = list(PILOT_LEAGUES) + ["E1"]
    else:
        leagues = list(TARGET_LEAGUES.keys())

    fetch_all(
        leagues=leagues,
        start_year=args.start_year,
        end_year=args.end_year,
        out_dir=args.out_dir,
        refresh=args.refresh,
        retries=args.retries,
        sleep_sec=args.sleep,
    )


if __name__ == "__main__":
    main()
