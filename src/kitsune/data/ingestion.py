"""Veri alicilari, ham arsiv tekillestirme ve pilot kapsama denetimi."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from kitsune.config import ALL_LEAGUES, TARGET_LEAGUES
from kitsune.data.schema import MissingStatus
from kitsune.data.temporal import ensure_utc_series, ensure_utc_timestamp

_ALIASES_PATH = Path(__file__).with_name("team_aliases.json")
_TEAM_ALIASES: dict[str, str] = (
    json.loads(_ALIASES_PATH.read_text(encoding="utf-8")) if _ALIASES_PATH.exists() else {}
)


def compute_sha256(payload: bytes) -> str:
    """Ham icerik ozeti icin SHA-256 hesaplar."""
    return hashlib.sha256(payload).hexdigest()


def archive_raw_payload(
    archive_dir: str | Path,
    source: str,
    request_scope: str,
    payload: bytes,
    schema_license_version: str = "v1",
    ext: str = "json",
    ingested_at: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Ayni icerik tekrar indiyse tek dosya saklayan ham arsiv kaydi uretir."""
    root = Path(archive_dir)
    root.mkdir(parents=True, exist_ok=True)
    digest = compute_sha256(payload)
    target = root / f"{source}_{digest}.{ext.lstrip('.')}"
    deduplicated = target.exists()
    if not deduplicated:
        target.write_bytes(payload)
    ts = ensure_utc_timestamp(pd.Timestamp.now("UTC")) if ingested_at is None else ensure_utc_timestamp(ingested_at)
    return {
        "ingestion_id": f"{source}:{digest[:12]}",
        "source": source,
        "request_scope": request_scope,
        "ingested_at": ts,
        "content_sha256": digest,
        "schema_license_version": schema_license_version,
        "raw_path": str(target),
        "deduplicated": deduplicated,
    }


def normalize_season_label(raw_season: str) -> str:
    """Sezon kodunu ('0607', '2425', '2024-25', '2024/25') kanonik 'YYYY/YY' bicimine cevirir."""
    s = str(raw_season).strip()
    if "/" in s and len(s) == 7:
        return s
    if "-" in s and len(s) == 7:
        return s.replace("-", "/")
    if s.isdigit() and len(s) == 4:
        y1 = int(s[:2])
        century = 1900 if y1 >= 90 else 2000
        return f"{century + y1}/{s[2:]}"
    return s


_PYRAMID_NAMESPACE: dict[str, str] = {
    "E0": "E0",
    "E1": "E0",
    "D1": "D1",
    "D2": "D1",
    "SP1": "SP1",
    "SP2": "SP1",
    "I1": "I1",
    "I2": "I1",
    "F1": "F1",
    "F2": "F1",
    "T1": "T1",
    "T2": "T1",
    "N1": "N1",
    "P1": "P1",
    "B1": "B1",
    "SC0": "SC0",
    "G1": "G1",
}


def _canonical_team_id(league_code: str, team_name: str) -> str:
    raw_name = str(team_name).strip()
    eff_league = league_code
    if ":" in raw_name:
        ns_part, raw_name = raw_name.split(":", 1)
        eff_league = ns_part.strip()
        raw_name = raw_name.strip()
    ascii_name = (
        raw_name.replace("ß", "ss")
        .replace("ẞ", "SS")
        .replace("ø", "o")
        .replace("Ø", "O")
        .replace("ł", "l")
        .replace("Ł", "L")
    )
    ascii_name = unicodedata.normalize("NFKD", ascii_name).encode("ascii", "ignore").decode("ascii")
    slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in ascii_name)
    while "__" in slug:
        slug = slug.replace("__", "_")
    slug = slug.strip("_")
    slug = _TEAM_ALIASES.get(slug, slug)
    ns = _PYRAMID_NAMESPACE.get(eff_league, eff_league)
    return f"{ns}:{slug}"


def _parse_football_data_kickoff(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    has_time = pd.Series(False, index=df.index)
    dates = df["Date"].astype(str).str.strip()
    if "Time" in df.columns:
        times = df["Time"].astype("string").fillna("").str.strip()
        has_time = times.str.match(r"^\d{1,2}:\d{2}$")
        combined = pd.Series(np.where(has_time, dates + " " + times, dates + " 00:00"), index=df.index)
    else:
        combined = pd.Series(dates + " 00:00", index=df.index)
    parsed = pd.to_datetime(combined, dayfirst=True, format="mixed", errors="coerce", utc=True)
    # ISO YYYY-MM-DD fallback
    missing_mask = parsed.isna()
    if missing_mask.any():
        parsed.loc[missing_mask] = pd.to_datetime(
            combined.loc[missing_mask],
            errors="coerce",
            utc=True,
        )
    return parsed, has_time


def _first_valid_float(row: dict[str, Any] | pd.Series, candidates: tuple[str, ...]) -> float:
    for col in candidates:
        val_raw = row.get(col)
        if val_raw is not None and pd.notna(val_raw):
            try:
                val = float(val_raw)
                if np.isfinite(val) and val > 1.0:
                    return val
            except (TypeError, ValueError):
                continue
    return float("nan")


def _safe_nonneg_float(val_raw: Any) -> float:
    if val_raw is None or pd.isna(val_raw):
        return float("nan")
    try:
        val = float(val_raw)
        return val if np.isfinite(val) and val >= 0.0 else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def ingest_football_data_csv(
    source_df_or_path: pd.DataFrame | str | Path,
    league_code: str,
    season: str,
    source_name: str = "football_data_co_uk",
    publish_delay_hours: float = 3.0,
    odds_are_closing: bool | None = None,
) -> dict[str, pd.DataFrame]:
    """Football-Data.co.uk CSV'sini fixture_version, team_match ve odds_snapshot tablolarina donusturur.

    Not: Saat bilgisi eksik satirlarda has_exact_kickoff_time=False isaretlenir ve
    mac istatistigi yayin zamani muhafazakar olarak ertesi gun + publish_delay_hours atanir.
    Mac oncesi oranlar (B365H/PSH/AvgH/MaxH) is_closing_odds=False, kapanis oranlari
    (B365CH/PSCH/AvgCH) is_closing_odds=True olarak ayri kaydedilir.
    """
    if isinstance(source_df_or_path, (str, Path)):
        raw = pd.read_csv(source_df_or_path, low_memory=False)
    else:
        raw = source_df_or_path.copy()

    season_norm = normalize_season_label(season)
    raw = raw.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)
    kickoffs, has_exact_time = _parse_football_data_kickoff(raw)
    now_utc = ensure_utc_timestamp(pd.Timestamp.now("UTC"))
    delay_td = pd.Timedelta(hours=publish_delay_hours)
    sched_delta = pd.Timedelta(days=14)
    day_delta = pd.Timedelta(hours=24)
    match_delta = pd.Timedelta(minutes=115)

    fixture_rows: list[dict[str, Any]] = []
    team_rows: list[dict[str, Any]] = []
    odds_rows: list[dict[str, Any]] = []

    records = raw.to_dict("records")
    for ko, exact_raw, row in zip(kickoffs.tolist(), has_exact_time.tolist(), records):
        if pd.isna(ko):
            continue
        exact_t = bool(exact_raw)
        home_id = _canonical_team_id(league_code, row["HomeTeam"])
        away_id = _canonical_team_id(league_code, row["AwayTeam"])
        date_key = ko.strftime("%Y%m%d")
        fixture_id = f"{league_code}_{season_norm}_{date_key}_{home_id.split(':')[1]}_{away_id.split(':')[1]}"

        fthg = _safe_nonneg_float(row.get("FTHG"))
        ftag = _safe_nonneg_float(row.get("FTAG"))
        finished = np.isfinite(fthg) and np.isfinite(ftag)
        finished_at = ko + (match_delta if exact_t else day_delta) if finished else pd.NaT
        # Saat yoksa muhafazakar ertesi gun kesimi + gecikme
        avail_stats = (finished_at + delay_td) if finished else pd.NaT
        ref_val = row.get("Referee")
        referee_id = str(ref_val).strip() if ref_val is not None and pd.notna(ref_val) and str(ref_val).strip() else None
        hthg = _safe_nonneg_float(row.get("HTHG"))
        htag = _safe_nonneg_float(row.get("HTAG"))
        ftr_val = row.get("FTR")
        res_label = str(ftr_val).strip() if ftr_val is not None and pd.notna(ftr_val) else None

        fixture_rows.append(
            {
                "fixture_id": fixture_id,
                "version_id": 1,
                "league_code": league_code,
                "season": season_norm,
                "home_team_id": home_id,
                "away_team_id": away_id,
                "kickoff_utc": ko,
                "has_exact_kickoff_time": exact_t,
                "venue_id": f"venue:{home_id}",
                "referee_id": referee_id,
                "is_neutral": False,
                "status": "FINISHED" if finished else "SCHEDULED",
                "ft_home_goals": fthg if finished else np.nan,
                "ft_away_goals": ftag if finished else np.nan,
                "ht_home_goals": hthg,
                "ht_away_goals": htag,
                "result_label": res_label,
                "event_at": ko,
                # Fikstur programi mac oncesi bilinir; sonuc ancak mac bitimi + gecikme sonrasinda erisilir
                "available_at": ko - sched_delta,
                "first_seen_at": ko - sched_delta,
                "ingested_at": now_utc,
                "match_finished_at": finished_at,
                "stats_available_at": avail_stats,
                "is_reconstructed": True,
            }
        )

        if finished:
            hs = _safe_nonneg_float(row.get("HS"))
            as_ = _safe_nonneg_float(row.get("AS"))
            hst = _safe_nonneg_float(row.get("HST"))
            ast = _safe_nonneg_float(row.get("AST"))
            if np.isfinite(hs) and np.isfinite(hst) and hst > hs:
                hst = np.nan
            if np.isfinite(as_) and np.isfinite(ast) and ast > as_:
                ast = np.nan
            common = {
                "fixture_id": fixture_id,
                "league_code": league_code,
                "season": season_norm,
                "source": source_name,
                "metric_version": "fd_csv_v1",
                "xg": np.nan,
                "xga": np.nan,
                "npxg": np.nan,
                "npxga": np.nan,
                "psxg": np.nan,
                "psxg_against": np.nan,
                "possession": np.nan,
                "ppda": np.nan,
                "extra_time_minutes": 0.0,
                "points_deduction": 0.0,
                "match_finished_at": finished_at,
                "event_at": ko,
                "available_at": avail_stats,
                "first_seen_at": avail_stats,
                "ingested_at": now_utc,
            }
            team_rows.append(
                {
                    **common,
                    "team_id": home_id,
                    "opponent_id": away_id,
                    "is_home": True,
                    "goals_for": fthg,
                    "goals_against": ftag,
                    "ht_goals_for": hthg,
                    "ht_goals_against": htag,
                    "shots": hs,
                    "shots_on_target": hst,
                    "shots_against": as_,
                    "shots_on_target_against": ast,
                    "corners": _safe_nonneg_float(row.get("HC")),
                    "fouls": _safe_nonneg_float(row.get("HF")),
                    "yellow_cards": _safe_nonneg_float(row.get("HY")),
                    "red_cards": _safe_nonneg_float(row.get("HR")),
                }
            )
            team_rows.append(
                {
                    **common,
                    "team_id": away_id,
                    "opponent_id": home_id,
                    "is_home": False,
                    "goals_for": ftag,
                    "goals_against": fthg,
                    "ht_goals_for": htag,
                    "ht_goals_against": hthg,
                    "shots": as_,
                    "shots_on_target": ast,
                    "shots_against": hs,
                    "shots_on_target_against": hst,
                    "corners": _safe_nonneg_float(row.get("AC")),
                    "fouls": _safe_nonneg_float(row.get("AF")),
                    "yellow_cards": _safe_nonneg_float(row.get("AY")),
                    "red_cards": _safe_nonneg_float(row.get("AR")),
                }
            )

        pre_match_closing = bool(odds_are_closing) if odds_are_closing is not None else False
        pre_pub_at = ko if pre_match_closing else ko - pd.Timedelta(hours=24)
        for bm, cols in (
            ("Bet365", (("B365H",), ("B365D",), ("B365A",))),
            ("Pinnacle", (("PSH",), ("PSD",), ("PSA",))),
            ("MarketAvg", (("AvgH",), ("AvgD",), ("AvgA",))),
            ("MarketMax", (("MaxH",), ("MaxD",), ("MaxA",))),
        ):
            oh = _first_valid_float(row, cols[0])
            od = _first_valid_float(row, cols[1])
            oa = _first_valid_float(row, cols[2])
            if np.isfinite(oh) and np.isfinite(od) and np.isfinite(oa):
                odds_rows.append(
                    {
                        "fixture_id": fixture_id,
                        "bookmaker": bm,
                        "odds_home": oh,
                        "odds_draw": od,
                        "odds_away": oa,
                        "total_goals_line": np.nan,
                        "asian_handicap_line": np.nan,
                        "is_closing_odds": pre_match_closing,
                        "snapshot_version": 1,
                        "published_at": pre_pub_at,
                        "available_at": pre_pub_at,
                        "first_seen_at": pre_pub_at,
                        "ingested_at": now_utc,
                    }
                )

        for bm, cols in (
            ("Bet365", (("B365CH",), ("B365CD",), ("B365CA",))),
            ("Pinnacle", (("PSCH",), ("PSCD",), ("PSCA",))),
            ("MarketAvg", (("AvgCH",), ("AvgCD",), ("AvgCA",))),
        ):
            oh = _first_valid_float(row, cols[0])
            od = _first_valid_float(row, cols[1])
            oa = _first_valid_float(row, cols[2])
            if np.isfinite(oh) and np.isfinite(od) and np.isfinite(oa):
                odds_rows.append(
                    {
                        "fixture_id": fixture_id,
                        "bookmaker": f"{bm}_closing",
                        "odds_home": oh,
                        "odds_draw": od,
                        "odds_away": oa,
                        "total_goals_line": np.nan,
                        "asian_handicap_line": np.nan,
                        "is_closing_odds": True,
                        "snapshot_version": 2,
                        "published_at": ko,
                        "available_at": ko,
                        "first_seen_at": ko,
                        "ingested_at": now_utc,
                    }
                )

    return {
        "fixture_version": pd.DataFrame(fixture_rows),
        "team_match": pd.DataFrame(team_rows),
        "odds_snapshot": pd.DataFrame(odds_rows),
    }


def ingest_combined_maclar_csv(
    source_df_or_path: pd.DataFrame | str | Path,
    publish_delay_hours: float = 3.0,
    odds_are_closing: bool | None = None,
) -> dict[str, pd.DataFrame]:
    """Birlesik `maclar.csv` dosyasini (Lig, Sezon sutunlu) kanonik tablolara donusturur."""
    if isinstance(source_df_or_path, (str, Path)):
        raw = pd.read_csv(source_df_or_path, low_memory=False)
    else:
        raw = source_df_or_path.copy()

    league_col = "Lig" if "Lig" in raw.columns else ("league_code" if "league_code" in raw.columns else None)
    season_col = "Sezon" if "Sezon" in raw.columns else ("season" if "season" in raw.columns else None)
    if league_col is None or season_col is None:
        raise KeyError("Birlesik maclar.csv icinde 'Lig'/'league_code' ve 'Sezon'/'season' sutunlari gereklidir.")

    all_fx, all_tm, all_odds = [], [], []
    for (lg, szn), grp in raw.groupby([league_col, season_col], sort=True):
        ing = ingest_football_data_csv(
            grp,
            league_code=str(lg).strip(),
            season=normalize_season_label(str(szn)),
            publish_delay_hours=publish_delay_hours,
            odds_are_closing=odds_are_closing,
        )
        if not ing["fixture_version"].empty:
            all_fx.append(ing["fixture_version"])
        if not ing["team_match"].empty:
            all_tm.append(ing["team_match"])
        if not ing["odds_snapshot"].empty:
            all_odds.append(ing["odds_snapshot"])

    return {
        "fixture_version": pd.concat(all_fx, ignore_index=True) if all_fx else pd.DataFrame(),
        "team_match": pd.concat(all_tm, ignore_index=True) if all_tm else pd.DataFrame(),
        "odds_snapshot": pd.concat(all_odds, ignore_index=True) if all_odds else pd.DataFrame(),
    }


def build_pilot_coverage_report(
    expected_fixtures: pd.DataFrame,
    provider_records: pd.DataFrame,
    data_family: str,
    horizon: str,
    entity_mappings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Bolum 4 pilot denetimi: lig x sezon x veri_ailesi x tahmin_ufku kapsama tablosu.

    Olculenler: beklenen, bulunan, eslesen, kesimde kullanilabilir mac sayisi,
    ilk/son kapsam tarihi, yayin gecikmesi p50/p95, sonradan degisen kayit orani, karantina sayisi.
    """
    if expected_fixtures.empty:
        return pd.DataFrame()

    exp = expected_fixtures.copy()
    exp["kickoff_utc"] = ensure_utc_series(exp["kickoff_utc"])
    exp["cutoff_at"] = ensure_utc_series(exp["cutoff_at"])

    prov = provider_records.copy()
    if not prov.empty:
        prov["available_at"] = ensure_utc_series(prov["available_at"])
        if "event_at" in prov.columns:
            prov["event_at"] = ensure_utc_series(prov["event_at"])

    rows: list[dict[str, Any]] = []
    for (league, season), grp in exp.groupby(["league_code", "season"], sort=True):
        expected_ids = set(grp["fixture_id"])
        sub = prov[prov["fixture_id"].isin(expected_ids)] if not prov.empty else prov

        found_ids = set(sub["fixture_id"]) if not sub.empty else set()
        if "match_status" in sub.columns:
            matched_sub = sub[sub["match_status"] != MissingStatus.UNMATCHED_ENTITY.value]
        else:
            matched_sub = sub
        matched_ids = set(matched_sub["fixture_id"]) if not matched_sub.empty else set()

        merged = grp[["fixture_id", "cutoff_at", "kickoff_utc"]].merge(
            matched_sub, on="fixture_id", how="inner"
        )
        usable = (
            merged[merged["available_at"] <= merged["cutoff_at"]]
            if not merged.empty
            else merged
        )
        usable_ids = set(usable["fixture_id"]) if not usable.empty else set()

        delays_min = np.array([], dtype=float)
        if not merged.empty and "event_at" in merged.columns:
            valid_d = merged.dropna(subset=["available_at", "event_at"])
            if not valid_d.empty:
                delays_min = (
                    (valid_d["available_at"] - valid_d["event_at"]).dt.total_seconds() / 60.0
                ).to_numpy()

        amended_rate = 0.0
        if not matched_sub.empty and "snapshot_version" in matched_sub.columns:
            ver_counts = matched_sub.groupby("fixture_id")["snapshot_version"].nunique()
            amended_rate = float((ver_counts > 1).mean()) if len(ver_counts) > 0 else 0.0

        quarantine_count = 0
        if entity_mappings is not None and not entity_mappings.empty:
            quarantine_count = int((entity_mappings["status"] == "quarantine").sum())

        expected_n = len(expected_ids)
        rows.append(
            {
                "league_code": league,
                "season": season,
                "data_family": data_family,
                "horizon": horizon,
                "expected_count": expected_n,
                "found_count": len(found_ids),
                "matched_count": len(matched_ids),
                "available_at_cutoff_count": len(usable_ids),
                "coverage_pct": round(100.0 * len(usable_ids) / max(expected_n, 1), 2),
                "first_date": grp["kickoff_utc"].min(),
                "last_date": grp["kickoff_utc"].max(),
                "delay_p50_min": float(np.percentile(delays_min, 50)) if delays_min.size else np.nan,
                "delay_p95_min": float(np.percentile(delays_min, 95)) if delays_min.size else np.nan,
                "amended_rate": amended_rate,
                "quarantine_count": quarantine_count,
                "missing_breakdown_json": json.dumps(
                    {
                        "not_found": expected_n - len(found_ids),
                        "unmatched": len(found_ids) - len(matched_ids),
                        "after_cutoff": len(matched_ids) - len(usable_ids),
                    }
                ),
            }
        )
    return pd.DataFrame(rows)


MACLAR_COLUMNS: tuple[str, ...] = (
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
    "Lig",
    "LigAdi",
    "Sezon",
    "SezonKodu",
)


def convert_footballcsv_mirror_df(
    raw_df: pd.DataFrame,
    league_code: str,
    season_code: str,
) -> pd.DataFrame:
    """GitHub footballcsv/cache.footballdata (Date, Team 1, FT, HT, Team 2) CSV'sini maclar.csv semasina cevirir."""
    if raw_df.empty or not {"Date", "Team 1", "FT", "Team 2"}.issubset(raw_df.columns):
        return pd.DataFrame(columns=list(MACLAR_COLUMNS))

    parsed_dt = pd.to_datetime(raw_df["Date"], errors="coerce")
    ft_scores = raw_df["FT"].astype(str).str.strip().str.extract(r"^(\d+)-(\d+)$")
    valid = parsed_dt.notna() & ft_scores[0].notna() & ft_scores[1].notna()
    if not valid.any():
        return pd.DataFrame(columns=list(MACLAR_COLUMNS))

    sub = raw_df.loc[valid].copy()
    fthg = ft_scores.loc[valid, 0].astype(int)
    ftag = ft_scores.loc[valid, 1].astype(int)
    ftr = np.where(fthg > ftag, "H", np.where(ftag > fthg, "A", "D"))

    hthg = np.full(len(sub), np.nan, dtype=float)
    htag = np.full(len(sub), np.nan, dtype=float)
    if "HT" in sub.columns:
        ht_scores = sub["HT"].astype(str).str.strip().str.extract(r"^(\d+)-(\d+)$")
        ht_valid = ht_scores[0].notna() & ht_scores[1].notna()
        if ht_valid.any():
            hthg[ht_valid.to_numpy()] = ht_scores.loc[ht_valid, 0].astype(float).to_numpy()
            htag[ht_valid.to_numpy()] = ht_scores.loc[ht_valid, 1].astype(float).to_numpy()

    season_norm = normalize_season_label(season_code)
    out = pd.DataFrame(
        {
            "Date": parsed_dt.loc[valid].dt.strftime("%d/%m/%Y").to_numpy(),
            "HomeTeam": sub["Team 1"].astype(str).str.strip().to_numpy(),
            "AwayTeam": sub["Team 2"].astype(str).str.strip().to_numpy(),
            "FTHG": fthg.to_numpy(),
            "FTAG": ftag.to_numpy(),
            "FTR": ftr,
            "HTHG": hthg,
            "HTAG": htag,
            "Lig": league_code,
            "LigAdi": TARGET_LEAGUES.get(league_code, league_code),
            "Sezon": season_norm,
            "SezonKodu": season_code,
        }
    )
    return out.reindex(columns=list(MACLAR_COLUMNS))


def convert_xgabora_matches_df(
    raw_df: pd.DataFrame,
    leagues: Sequence[str] | None = None,
    start_year: int = 2000,
    end_year: int = 2026,
) -> pd.DataFrame:
    """xgabora/Club-Football-Match-Data (Matches.csv) tablosunu maclar.csv semasina cevirir."""
    req_cols = {"Division", "MatchDate", "HomeTeam", "AwayTeam", "FTHome", "FTAway"}
    if raw_df.empty or not req_cols.issubset(raw_df.columns):
        return pd.DataFrame(columns=list(MACLAR_COLUMNS))

    target_set = set(leagues) if leagues is not None else set(TARGET_LEAGUES.keys())
    div_s = raw_df["Division"].astype(str).str.strip()
    dt = pd.to_datetime(raw_df["MatchDate"], format="%Y-%m-%d", errors="coerce")
    fthg = pd.to_numeric(raw_df["FTHome"], errors="coerce")
    ftag = pd.to_numeric(raw_df["FTAway"], errors="coerce")

    start_yr = np.where(dt.dt.month >= 7, dt.dt.year, dt.dt.year - 1)
    # COVID-19 2019/20 sezonu Temmuz 2020 maclari 2019/20 sezonuna aittir
    covid_july = (dt.dt.year == 2020) & (dt.dt.month == 7)
    start_yr = np.where(covid_july, 2019, start_yr)
    valid = (
        div_s.isin(target_set)
        & dt.notna()
        & fthg.notna()
        & ftag.notna()
        & (start_yr >= start_year)
        & (start_yr <= end_year)
    )
    if not valid.any():
        return pd.DataFrame(columns=list(MACLAR_COLUMNS))

    sub = raw_df.loc[valid].copy()
    dt_v = dt.loc[valid]
    yr_v = start_yr[valid.to_numpy()]
    sezon_codes = [f"{int(y) % 100:02d}{(int(y) + 1) % 100:02d}" for y in yr_v]
    sezon_labels = [normalize_season_label(c) for c in sezon_codes]

    fthg_v = fthg.loc[valid].astype(int)
    ftag_v = ftag.loc[valid].astype(int)
    ftr_v = np.where(fthg_v > ftag_v, "H", np.where(ftag_v > fthg_v, "A", "D"))

    if "MatchTime" in sub.columns:
        t_raw = sub["MatchTime"].astype("string").fillna("").str.strip()
        t_ext = t_raw.str.extract(r"^(\d{1,2}:\d{2})")[0]
        time_vals = t_ext.to_numpy()
    else:
        time_vals = np.full(len(sub), np.nan, dtype=object)

    def _num(col: str) -> np.ndarray:
        if col not in sub.columns:
            return np.full(len(sub), np.nan, dtype=float)
        return pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=float)

    odd_h = _num("OddHome")
    odd_d = _num("OddDraw")
    odd_a = _num("OddAway")
    lig_v = div_s.loc[valid].to_numpy()

    out = pd.DataFrame(
        {
            "Date": dt_v.dt.strftime("%d/%m/%Y").to_numpy(),
            "Time": time_vals,
            "HomeTeam": sub["HomeTeam"].astype(str).str.strip().to_numpy(),
            "AwayTeam": sub["AwayTeam"].astype(str).str.strip().to_numpy(),
            "FTHG": fthg_v.to_numpy(),
            "FTAG": ftag_v.to_numpy(),
            "FTR": ftr_v,
            "HTHG": _num("HTHome"),
            "HTAG": _num("HTAway"),
            "HS": _num("HomeShots"),
            "AS": _num("AwayShots"),
            "HST": _num("HomeTarget"),
            "AST": _num("AwayTarget"),
            "HC": _num("HomeCorners"),
            "AC": _num("AwayCorners"),
            "HF": _num("HomeFouls"),
            "AF": _num("AwayFouls"),
            "HY": _num("HomeYellow"),
            "AY": _num("AwayYellow"),
            "HR": _num("HomeRed"),
            "AR": _num("AwayRed"),
            "B365H": odd_h,
            "B365D": odd_d,
            "B365A": odd_a,
            "AvgH": odd_h,
            "AvgD": odd_d,
            "AvgA": odd_a,
            "MaxH": _num("MaxHome"),
            "MaxD": _num("MaxDraw"),
            "MaxA": _num("MaxAway"),
            "Lig": lig_v,
            "LigAdi": [TARGET_LEAGUES.get(str(lg), str(lg)) for lg in lig_v],
            "Sezon": sezon_labels,
            "SezonKodu": sezon_codes,
        }
    )
    return out.reindex(columns=list(MACLAR_COLUMNS))


def clean_and_deduplicate_maclar_df(df: pd.DataFrame) -> pd.DataFrame:
    """Negatif gol/sut, tutarsiz sut (HST > HS), <= 1.0 oran ve kopya maclari temizler."""
    if df.empty:
        return df.reindex(columns=list(MACLAR_COLUMNS))

    work = df.reindex(columns=list(MACLAR_COLUMNS)).copy()
    work = work.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "Lig"]).copy()

    for col in ("FTHG", "FTAG", "HTHG", "HTAG", "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"):
        vals = pd.to_numeric(work[col], errors="coerce")
        work[col] = vals.where(vals >= 0, np.nan)

    work = work.dropna(subset=["FTHG", "FTAG"]).copy()
    work.loc[work["HST"] > work["HS"], "HST"] = np.nan
    work.loc[work["AST"] > work["AS"], "AST"] = np.nan

    odds_cols = (
        "B365H", "B365D", "B365A", "PSH", "PSD", "PSA", "AvgH", "AvgD", "AvgA",
        "MaxH", "MaxD", "MaxA", "B365CH", "B365CD", "B365CA", "PSCH", "PSCD", "PSCA",
        "AvgCH", "AvgCD", "AvgCA",
    )
    for col in odds_cols:
        vals = pd.to_numeric(work[col], errors="coerce")
        work[col] = vals.where(vals > 1.0, np.nan)

    work["Lig"] = work["Lig"].astype(str).str.strip()
    work["Sezon"] = work["Sezon"].astype(str).map(normalize_season_label)
    work["FTR"] = np.where(
        work["FTHG"] > work["FTAG"], "H", np.where(work["FTAG"] > work["FTHG"], "A", "D")
    )

    dt = pd.to_datetime(work["Date"].astype(str).str.strip(), dayfirst=True, format="mixed", errors="coerce")
    work = work.loc[dt.notna()].copy()
    work["_iso_dt"] = dt.loc[dt.notna()]
    covid_july = (work["_iso_dt"].dt.year == 2020) & (work["_iso_dt"].dt.month == 7)
    work.loc[covid_july, "Sezon"] = "2019/20"
    work.loc[covid_july, "SezonKodu"] = "1920"
    work["_date_key"] = work["_iso_dt"].dt.strftime("%Y%m%d")
    work["_h_id"] = [_canonical_team_id(lg, hm) for lg, hm in zip(work["Lig"], work["HomeTeam"])]
    work["_a_id"] = [_canonical_team_id(lg, aw) for lg, aw in zip(work["Lig"], work["AwayTeam"])]
    # Tam istatistikli, hakemli ve kapanis oranli satirlara her zaman oncelik ver
    work["_rich_score"] = (
        work["HS"].notna().astype(int) * 4
        + work["B365H"].notna().astype(int) * 3
        + work["B365CH"].notna().astype(int) * 2
        + work["Referee"].notna().astype(int) * 2
        + work["Time"].notna().astype(int)
        + work["HTHG"].notna().astype(int)
    )
    work = work.sort_values(
        ["_iso_dt", "Lig", "_h_id", "_a_id", "_rich_score"],
        ascending=[True, True, True, True, False],
        kind="mergesort",
    )
    work = work.drop_duplicates(subset=["Lig", "_date_key", "_h_id", "_a_id"], keep="first")
    work = work.drop(columns=["_iso_dt", "_date_key", "_h_id", "_a_id", "_rich_score"]).reset_index(drop=True)
    return work


_COUNTRY3_TO_NS: dict[str, str] = {
    "ENG": "E0",
    "ESP": "SP1",
    "GER": "D1",
    "ITA": "I1",
    "FRA": "F1",
    "MCO": "F1",
    "TUR": "T1",
    "NED": "N1",
    "POR": "P1",
    "BEL": "B1",
    "SCO": "SC0",
    "GRE": "G1",
}

_MONTH_MAP: dict[str, int] = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}

_OPENFB_DATE_RE = re.compile(
    r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})(?:\s+(\d{4}))?\s*$"
)
_OPENFB_MATCH_RE = re.compile(
    r"^\s*(?:(\d{1,2}:\d{2})\s+)?(.+?)\s+v\s+(.+?)\s{2,}(.+?)\s*$"
)


def _split_team_country(raw_team: str) -> tuple[str, str]:
    s = raw_team.strip()
    m = re.match(r"^(.+?)\s*\(([A-Z]{3})\)$", s)
    if m:
        name = m.group(1).strip()
        c3 = m.group(2).strip()
        ns = _COUNTRY3_TO_NS.get(c3, c3)
        return name, ns
    return s, "UEFA"


def _parse_openfootball_score(score_str: str) -> tuple[int, int, float, float] | None:
    s = score_str.strip()
    if "a.e.t." in s:
        m_parens = re.search(r"\((\d+)-(\d+)(?:\s*,\s*(\d+)-(\d+))?\)", s)
        if m_parens:
            ft_h, ft_a = int(m_parens.group(1)), int(m_parens.group(2))
            ht_h = float(m_parens.group(3)) if m_parens.group(3) is not None else np.nan
            ht_a = float(m_parens.group(4)) if m_parens.group(4) is not None else np.nan
            return ft_h, ft_a, ht_h, ht_a
        m_aet = re.search(r"(\d+)-(\d+)\s+a\.e\.t\.", s)
        if m_aet:
            return int(m_aet.group(1)), int(m_aet.group(2)), np.nan, np.nan
        return None
    m_norm = re.match(r"^(\d+)-(\d+)(?:\s+\((\d+)-(\d+)\))?", s)
    if not m_norm:
        return None
    ft_h, ft_a = int(m_norm.group(1)), int(m_norm.group(2))
    ht_h = float(m_norm.group(3)) if m_norm.group(3) is not None else np.nan
    ht_a = float(m_norm.group(4)) if m_norm.group(4) is not None else np.nan
    return ft_h, ft_a, ht_h, ht_a


def parse_openfootball_uefa_zip(
    zip_path: str | Path,
    start_year: int = 2000,
    end_year: int = 2026,
) -> pd.DataFrame:
    """openfootball/champions-league zip arsivinden UCL, UEL ve UECL maclarini cikarir."""
    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".txt"):
                continue
            parts = name.split("/")
            if len(parts) < 3:
                continue
            szn_dir, fname = parts[-2], parts[-1]
            if not re.match(r"^\d{4}-\d{2}$", szn_dir):
                continue
            szn_start_yr = int(szn_dir[:4])
            if szn_start_yr < start_year or szn_start_yr > end_year:
                continue
            if fname in ("cl.txt", "clq.txt"):
                comp = "UCL"
            elif fname in ("el.txt", "elq.txt"):
                comp = "UEL"
            elif fname in ("conf.txt", "confq.txt"):
                comp = "UECL"
            else:
                continue

            szn_label = normalize_season_label(szn_dir)
            szn_code = f"{szn_start_yr % 100:02d}{(szn_start_yr + 1) % 100:02d}"
            text = zf.read(name).decode("utf-8", errors="replace")
            cur_date: str | None = None
            cur_time: str | None = None

            for raw_line in text.splitlines():
                line = raw_line.rstrip()
                if not line.strip() or line.lstrip().startswith(("#", "=", "▪")):
                    continue
                m_dt = _OPENFB_DATE_RE.match(line)
                if m_dt:
                    mon = _MONTH_MAP[m_dt.group(1)]
                    day = int(m_dt.group(2))
                    if m_dt.group(3):
                        yr = int(m_dt.group(3))
                    elif szn_start_yr == 2019 and mon == 8:
                        yr = 2020  # COVID 2019/20 Agustos 2020 final turnuvasi
                    else:
                        yr = szn_start_yr if mon >= 7 else szn_start_yr + 1
                    cur_date = f"{day:02d}/{mon:02d}/{yr:04d}"
                    cur_time = None
                    continue

                if cur_date is None:
                    continue
                m_match = _OPENFB_MATCH_RE.match(line)
                if not m_match:
                    continue
                if m_match.group(1):
                    cur_time = m_match.group(1)
                parsed_score = _parse_openfootball_score(m_match.group(4))
                if parsed_score is None:
                    continue
                ft_h, ft_a, ht_h, ht_a = parsed_score
                h_name, h_ns = _split_team_country(m_match.group(2))
                a_name, a_ns = _split_team_country(m_match.group(3))
                rows.append(
                    {
                        "Date": cur_date,
                        "Time": cur_time,
                        "HomeTeam": f"{h_ns}:{h_name}",
                        "AwayTeam": f"{a_ns}:{a_name}",
                        "FTHG": ft_h,
                        "FTAG": ft_a,
                        "FTR": "H" if ft_h > ft_a else ("A" if ft_a > ft_h else "D"),
                        "HTHG": ht_h,
                        "HTAG": ht_a,
                        "Lig": comp,
                        "LigAdi": ALL_LEAGUES.get(comp, comp),
                        "Sezon": szn_label,
                        "SezonKodu": szn_code,
                    }
                )
    if not rows:
        return pd.DataFrame(columns=list(MACLAR_COLUMNS))
    return pd.DataFrame(rows).reindex(columns=list(MACLAR_COLUMNS))


def _parse_fcsv_uefa_team(raw_team: str) -> str:
    s = str(raw_team).strip()
    m = re.match(r"^(.+?)\s*›\s*([A-Z]{3})\b", s)
    if m:
        name = m.group(1).strip()
        c3 = m.group(2).strip()
        ns = _COUNTRY3_TO_NS.get(c3, c3)
        return f"{ns}:{name}"
    return f"UEFA:{s}"


def parse_footballcsv_ucl_zip(
    zip_path: str | Path,
    start_year: int = 2000,
    end_year: int = 2026,
) -> pd.DataFrame:
    """footballcsv/europe-champions-league zip arsivinden erken UCL sezonlarini (2000/01+) cikarir."""
    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".csv"):
                continue
            parts = name.split("/")
            if len(parts) < 3:
                continue
            szn_dir = parts[-2]
            if not re.match(r"^\d{4}-\d{2}$", szn_dir):
                continue
            szn_start_yr = int(szn_dir[:4])
            if szn_start_yr < start_year or szn_start_yr > end_year:
                continue
            szn_label = normalize_season_label(szn_dir)
            szn_code = f"{szn_start_yr % 100:02d}{(szn_start_yr + 1) % 100:02d}"
            raw_df = pd.read_csv(zf.open(name))
            if raw_df.empty or not {"Date", "Team 1", "FT", "Team 2"}.issubset(raw_df.columns):
                continue
            clean_d = (
                raw_df["Date"]
                .astype(str)
                .str.replace(r"^\([A-Za-z]+\)\s*", "", regex=True)
                .str.replace(r"\s*\(W\d+\)$", "", regex=True)
                .str.strip()
            )
            dt = pd.to_datetime(clean_d, errors="coerce")
            ft_scores = raw_df["FT"].astype(str).str.strip().str.extract(r"^(\d+)-(\d+)$")
            valid = dt.notna() & ft_scores[0].notna() & ft_scores[1].notna()
            if not valid.any():
                continue
            sub = raw_df.loc[valid].copy()
            fthg = ft_scores.loc[valid, 0].astype(int).to_numpy()
            ftag = ft_scores.loc[valid, 1].astype(int).to_numpy()

            hthg = np.full(len(sub), np.nan, dtype=float)
            htag = np.full(len(sub), np.nan, dtype=float)
            if "HT" in sub.columns:
                ht_scores = sub["HT"].astype(str).str.strip().str.extract(r"^(\d+)-(\d+)$")
                ht_valid = ht_scores[0].notna() & ht_scores[1].notna()
                if ht_valid.any():
                    hthg[ht_valid.to_numpy()] = ht_scores.loc[ht_valid, 0].astype(float).to_numpy()
                    htag[ht_valid.to_numpy()] = ht_scores.loc[ht_valid, 1].astype(float).to_numpy()

            dates_fmt = dt.loc[valid].dt.strftime("%d/%m/%Y").to_numpy()
            homes = [_parse_fcsv_uefa_team(v) for v in sub["Team 1"].tolist()]
            aways = [_parse_fcsv_uefa_team(v) for v in sub["Team 2"].tolist()]
            for d_s, h_s, a_s, hg, ag, hhg, hag in zip(dates_fmt, homes, aways, fthg, ftag, hthg, htag):
                rows.append(
                    {
                        "Date": d_s,
                        "HomeTeam": h_s,
                        "AwayTeam": a_s,
                        "FTHG": int(hg),
                        "FTAG": int(ag),
                        "FTR": "H" if hg > ag else ("A" if ag > hg else "D"),
                        "HTHG": hhg,
                        "HTAG": hag,
                        "Lig": "UCL",
                        "LigAdi": ALL_LEAGUES.get("UCL", "UEFA Champions League"),
                        "Sezon": szn_label,
                        "SezonKodu": szn_code,
                    }
                )
    if not rows:
        return pd.DataFrame(columns=list(MACLAR_COLUMNS))
    return pd.DataFrame(rows).reindex(columns=list(MACLAR_COLUMNS))
