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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Sequence

import pandas as pd

from kitsune.config import FOOTBALLCSV_MIRROR_MAP, PILOT_LEAGUES, TARGET_LEAGUES
from kitsune.data.ingestion import (
    archive_raw_payload,
    clean_and_deduplicate_maclar_df,
    convert_footballcsv_mirror_df,
    convert_xgabora_matches_df,
    ingest_combined_maclar_csv,
    normalize_season_label,
    parse_footballcsv_ucl_zip,
    parse_openfootball_uefa_zip,
)
from kitsune.data.schema import ParquetDuckDBStore

URL_TEMPLATE = "https://www.football-data.co.uk/mmz4281/{sezon}/{lig}.csv"
MIRROR_URL_TEMPLATE = "https://raw.githubusercontent.com/footballcsv/cache.footballdata/master/{szn_dir}/{fname}"
XGABORA_MATCHES_URL = "https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data/main/data/Matches.csv"
OPENFOOTBALL_UCL_ZIP_URL = "https://codeload.github.com/openfootball/champions-league/zip/refs/heads/master"
FOOTBALLCSV_UCL_ZIP_URL = "https://codeload.github.com/footballcsv/europe-champions-league/zip/refs/heads/master"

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


def fetch_mirror_season(
    league: str,
    season_code: str,
    cache_dir: Path,
    raw_archive_dir: Path,
    refresh: bool = False,
    retries: int = 2,
) -> pd.DataFrame | None:
    """GitHub footballcsv/cache.footballdata yedek aynasindan tek lig-sezon indirir."""
    mirror_file = FOOTBALLCSV_MIRROR_MAP.get(league)
    if mirror_file is None:
        return None
    szn_label = normalize_season_label(season_code)
    szn_dir = szn_label.replace("/", "-")
    if szn_dir > "2023-24":
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"mirror_{league}_{season_code}.csv"
    payload: bytes | None = None
    if cache_file.exists() and not refresh:
        payload = cache_file.read_bytes()
    else:
        url = MIRROR_URL_TEMPLATE.format(szn_dir=szn_dir, fname=mirror_file)
        try:
            payload = _download_bytes_with_backoff(url, retries=retries, base_sleep=0.3)
        except Exception:
            return None
        if payload is None:
            return None
        cache_file.write_bytes(payload)
        archive_raw_payload(
            archive_dir=raw_archive_dir,
            source="footballcsv_github_mirror",
            request_scope=f"{league}:{season_code}",
            payload=payload,
            schema_license_version="footballcsv_v1",
            ext="csv",
        )

    try:
        raw_df = pd.read_csv(io.StringIO(payload.decode("utf-8", errors="replace")))
    except Exception:
        return None
    converted = convert_footballcsv_mirror_df(raw_df, league_code=league, season_code=season_code)
    return converted if not converted.empty else None


def fetch_xgabora_mirror(
    leagues: Sequence[str],
    start_year: int,
    end_year: int,
    cache_dir: Path,
    refresh: bool = False,
) -> pd.DataFrame | None:
    """xgabora/Club-Football-Match-Data (Matches.csv) tam istatistikli ve oranli yedek aynasini indirir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "xgabora_Matches.csv"
    if not cache_file.exists() or refresh:
        print(f"Tam istatistikli yedek ayna indiriliyor: {XGABORA_MATCHES_URL}")
        try:
            payload = _download_bytes_with_backoff(XGABORA_MATCHES_URL, retries=2, base_sleep=0.5)
        except Exception as exc:
            print(f"  ATLANDI xgabora Matches.csv: {exc}")
            return None
        if payload is None:
            return None
        cache_file.write_bytes(payload)

    raw_df = pd.read_csv(cache_file, low_memory=False)
    conv = convert_xgabora_matches_df(raw_df, leagues=leagues, start_year=start_year, end_year=end_year)
    print(f"xgabora Matches.csv donusturuldu: {len(conv)} satir ({len(leagues)} lig).")
    return conv if not conv.empty else None


def fetch_uefa_tournaments(
    start_year: int,
    end_year: int,
    cache_dir: Path,
    refresh: bool = False,
) -> list[pd.DataFrame]:
    """openfootball ve footballcsv arsivlerinden UCL, UEL ve UECL maclarini indirip cevirir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[pd.DataFrame] = []
    sources = (
        ("openfootball_ucl.zip", OPENFOOTBALL_UCL_ZIP_URL, parse_openfootball_uefa_zip),
        ("footballcsv_ucl.zip", FOOTBALLCSV_UCL_ZIP_URL, parse_footballcsv_ucl_zip),
    )
    for fname, url, parser_fn in sources:
        zpath = cache_dir / fname
        if not zpath.exists() or refresh:
            print(f"UEFA arsivi indiriliyor: {url}")
            try:
                payload = _download_bytes_with_backoff(url, retries=2, base_sleep=0.5)
                if payload is not None:
                    zpath.write_bytes(payload)
            except Exception as exc:
                print(f"  ATLANDI {fname}: {exc}")
                continue
        if zpath.exists():
            df_u = parser_fn(zpath, start_year=start_year, end_year=end_year)
            if not df_u.empty:
                print(f"  + {fname}: {len(df_u)} UEFA maci islendi.")
                out.append(df_u)
    return out


def fetch_all(
    leagues: Sequence[str],
    start_year: int,
    end_year: int,
    out_dir: Path,
    refresh: bool = False,
    retries: int = 3,
    sleep_sec: float = 0.4,
    use_mirror: bool = True,
    try_primary: bool = False,
    include_uefa: bool = True,
) -> Path:
    """Secili lig/sezonlari indirir, mevcut maclar.csv ile birlestirir ve Parquet/DuckDB tablolarini yazar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "raw_cache"
    raw_archive_dir = out_dir / "raw_archive"
    codes = season_codes(start_year, end_year)
    maclar_path = out_dir / "maclar.csv"

    parts: list[pd.DataFrame] = []
    existing_pairs: set[tuple[str, str]] = set()
    if maclar_path.exists():
        existing_df = pd.read_csv(maclar_path, low_memory=False)
        if not existing_df.empty and {"Lig", "Sezon"}.issubset(existing_df.columns):
            parts.append(existing_df)
            existing_pairs = set(
                zip(
                    existing_df["Lig"].astype(str).str.strip(),
                    existing_df["Sezon"].astype(str).map(normalize_season_label),
                )
            )
            print(f"Mevcut maclar.csv yuklendi: {len(existing_df)} satir, {len(existing_pairs)} lig-sezon.")

    missing_jobs = [
        (lg, code)
        for lg in leagues
        for code in codes
        if (lg, normalize_season_label(code)) not in existing_pairs
    ]
    print(f"Eksik lig-sezon isi sayisi: {len(missing_jobs)}")

    if try_primary and missing_jobs:
        still_missing: list[tuple[str, str]] = []
        for lg, code in missing_jobs:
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
            else:
                still_missing.append((lg, code))
        missing_jobs = still_missing

    if use_mirror:
        xg_df = fetch_xgabora_mirror(
            leagues=leagues,
            start_year=start_year,
            end_year=end_year,
            cache_dir=cache_dir,
            refresh=refresh,
        )
        if xg_df is not None and not xg_df.empty:
            parts.append(xg_df)
            xg_pairs = set(zip(xg_df["Lig"].astype(str), xg_df["Sezon"].astype(str)))
            missing_jobs = [
                (lg, code) for lg, code in missing_jobs if (lg, normalize_season_label(code)) not in xg_pairs
            ]

    if include_uefa:
        parts.extend(fetch_uefa_tournaments(start_year=start_year, end_year=end_year, cache_dir=cache_dir, refresh=refresh))

    if use_mirror and missing_jobs:
        print(f"Ikincil aynadan (footballcsv) {len(missing_jobs)} lig-sezon paralel indiriliyor...")
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = {
                pool.submit(
                    fetch_mirror_season,
                    lg,
                    code,
                    cache_dir,
                    raw_archive_dir,
                    refresh,
                    2,
                ): (lg, code)
                for lg, code in missing_jobs
            }
            for fut in as_completed(futs):
                lg, code = futs[fut]
                df = fut.result()
                if df is not None and not df.empty:
                    parts.append(df)
                    print(f"  + {lg} {normalize_season_label(code)}: {len(df)} mac")

    if not parts:
        raise RuntimeError("Hicbir gecerli mac verisi bulunamadi veya indirilemedi.")

    combined = clean_and_deduplicate_maclar_df(pd.concat(parts, ignore_index=True))
    combined.to_csv(maclar_path, index=False)
    print(f"\nToplam {len(combined)} temiz ve tekil mac -> {maclar_path}")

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
    parser = argparse.ArgumentParser(description="Kitsune Football-Data.co.uk + ayna veri cekici")
    parser.add_argument("--leagues", nargs="*", default=None, help="Ornegin: T1 E0 E1")
    parser.add_argument("--pilot-only", action="store_true", help="Yalniz T1, E0 ve E1 indir")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--refresh", action="store_true", help="Onbellekteki CSV'leri yeniden indir")
    parser.add_argument("--use-mirror", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--try-primary", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-uefa", action=argparse.BooleanOptionalAction, default=True)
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
        use_mirror=args.use_mirror,
        try_primary=args.try_primary,
        include_uefa=args.include_uefa,
    )


if __name__ == "__main__":
    main()
