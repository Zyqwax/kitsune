"""Veri alicilari, ham arsiv tekillestirme ve pilot kapsama denetimi."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from kitsune.data.schema import MissingStatus
from kitsune.data.temporal import ensure_utc_series, ensure_utc_timestamp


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
    ts = ensure_utc_timestamp(pd.Timestamp.utcnow()) if ingested_at is None else ensure_utc_timestamp(ingested_at)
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
}


def _canonical_team_id(league_code: str, team_name: str) -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(team_name).strip())
    while "__" in slug:
        slug = slug.replace("__", "_")
    ns = _PYRAMID_NAMESPACE.get(league_code, league_code)
    return f"{ns}:{slug.strip('_')}"


def _parse_football_data_kickoff(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    has_time = pd.Series(False, index=df.index)
    dates = df["Date"].astype(str).str.strip()
    if "Time" in df.columns:
        times = df["Time"].fillna("").astype(str).str.strip()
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


def _first_valid_float(row: pd.Series, candidates: tuple[str, ...]) -> float:
    for col in candidates:
        if col in row.index and pd.notna(row[col]):
            try:
                val = float(row[col])
                if np.isfinite(val) and val > 1.0:
                    return val
            except (TypeError, ValueError):
                continue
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
        raw = pd.read_csv(source_df_or_path)
    else:
        raw = source_df_or_path.copy()

    season_norm = normalize_season_label(season)
    raw = raw.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)
    kickoffs, has_exact_time = _parse_football_data_kickoff(raw)
    now_utc = ensure_utc_timestamp(pd.Timestamp.utcnow())
    delay_td = pd.Timedelta(hours=publish_delay_hours)

    fixture_rows: list[dict[str, Any]] = []
    team_rows: list[dict[str, Any]] = []
    odds_rows: list[dict[str, Any]] = []

    for idx, row in raw.iterrows():
        ko = kickoffs.iloc[idx]
        if pd.isna(ko):
            continue
        exact_t = bool(has_exact_time.iloc[idx])
        home_id = _canonical_team_id(league_code, row["HomeTeam"])
        away_id = _canonical_team_id(league_code, row["AwayTeam"])
        date_key = ko.strftime("%Y%m%d")
        fixture_id = f"{league_code}_{season_norm}_{date_key}_{home_id.split(':')[1]}_{away_id.split(':')[1]}"

        fthg = row.get("FTHG")
        ftag = row.get("FTAG")
        finished = pd.notna(fthg) and pd.notna(ftag)
        match_dur = pd.Timedelta(minutes=115) if exact_t else pd.Timedelta(hours=24)
        finished_at = ko + match_dur if finished else pd.NaT
        # Saat yoksa muhafazakar ertesi gun kesimi + gecikme
        avail_stats = (finished_at + delay_td) if finished else pd.NaT
        ref_val = row.get("Referee")
        referee_id = str(ref_val).strip() if pd.notna(ref_val) and str(ref_val).strip() else None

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
                "ft_home_goals": float(fthg) if finished else np.nan,
                "ft_away_goals": float(ftag) if finished else np.nan,
                "ht_home_goals": float(row["HTHG"]) if pd.notna(row.get("HTHG")) else np.nan,
                "ht_away_goals": float(row["HTAG"]) if pd.notna(row.get("HTAG")) else np.nan,
                "result_label": str(row["FTR"]).strip() if pd.notna(row.get("FTR")) else None,
                "event_at": ko,
                # Fikstur programi mac oncesi bilinir; sonuc ancak mac bitimi + gecikme sonrasinda erisilir
                "available_at": ko - pd.Timedelta(days=14),
                "first_seen_at": ko - pd.Timedelta(days=14),
                "ingested_at": now_utc,
                "match_finished_at": finished_at,
                "stats_available_at": avail_stats,
                "is_reconstructed": True,
            }
        )

        if finished:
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
                    "goals_for": float(fthg),
                    "goals_against": float(ftag),
                    "shots": float(row["HS"]) if pd.notna(row.get("HS")) else np.nan,
                    "shots_on_target": float(row["HST"]) if pd.notna(row.get("HST")) else np.nan,
                    "shots_against": float(row["AS"]) if pd.notna(row.get("AS")) else np.nan,
                    "shots_on_target_against": float(row["AST"]) if pd.notna(row.get("AST")) else np.nan,
                    "corners": float(row["HC"]) if pd.notna(row.get("HC")) else np.nan,
                    "fouls": float(row["HF"]) if pd.notna(row.get("HF")) else np.nan,
                    "yellow_cards": float(row["HY"]) if pd.notna(row.get("HY")) else np.nan,
                    "red_cards": float(row["HR"]) if pd.notna(row.get("HR")) else np.nan,
                }
            )
            team_rows.append(
                {
                    **common,
                    "team_id": away_id,
                    "opponent_id": home_id,
                    "is_home": False,
                    "goals_for": float(ftag),
                    "goals_against": float(fthg),
                    "shots": float(row["AS"]) if pd.notna(row.get("AS")) else np.nan,
                    "shots_on_target": float(row["AST"]) if pd.notna(row.get("AST")) else np.nan,
                    "shots_against": float(row["HS"]) if pd.notna(row.get("HS")) else np.nan,
                    "shots_on_target_against": float(row["HST"]) if pd.notna(row.get("HST")) else np.nan,
                    "corners": float(row["AC"]) if pd.notna(row.get("AC")) else np.nan,
                    "fouls": float(row["AF"]) if pd.notna(row.get("AF")) else np.nan,
                    "yellow_cards": float(row["AY"]) if pd.notna(row.get("AY")) else np.nan,
                    "red_cards": float(row["AR"]) if pd.notna(row.get("AR")) else np.nan,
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
        raw = pd.read_csv(source_df_or_path)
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
