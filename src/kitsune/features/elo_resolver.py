"""Kesim-kilitli Elo ve form cozucu: bilinmeyen takimlari onbellekten veya aynadan tamamlar."""

from __future__ import annotations

import io
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from kitsune.config import FOOTBALLCSV_MIRROR_MAP
from kitsune.data.ingestion import (
    _canonical_team_id,
    convert_footballcsv_mirror_df,
    convert_xgabora_matches_df,
    ingest_combined_maclar_csv,
    ingest_football_data_csv,
    normalize_season_label,
)
from kitsune.data.temporal import compute_cutoff, ensure_utc_series, ensure_utc_timestamp
from kitsune.features.elo_form import PointInTimeElo, PointInTimeTeamForm
from kitsune.features.squad_context import ContextAndMarketFeatureBuilder

MIRROR_URL_TEMPLATE = "https://raw.githubusercontent.com/footballcsv/cache.footballdata/master/{szn_dir}/{fname}"


def _season_for_timestamp(ts: pd.Timestamp) -> str:
    start_year = ts.year if ts.month >= 7 else ts.year - 1
    return f"{start_year}/{(start_year + 1) % 100:02d}"


def _prior_season_codes(cutoff: pd.Timestamp, count: int = 2) -> list[str]:
    start_year = cutoff.year if cutoff.month >= 7 else cutoff.year - 1
    years = [start_year - i for i in range(count, -1, -1)]
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in years]


@dataclass
class EloAndFormResolver:
    """Bilinen gecmisi yukler; eksik takim varsa kesim oncesi veriyi cekip Elo + form uretir."""

    parquet_dir: Path = Path("data/parquet_lake")
    maclar_csv: Path = Path("data/maclar.csv")
    cache_dir: Path = Path("data/raw_cache")
    fixtures_df: pd.DataFrame | None = field(default=None)
    team_matches_df: pd.DataFrame | None = field(default=None)

    def ensure_loaded(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self.fixtures_df is not None and self.team_matches_df is not None:
            return self.fixtures_df, self.team_matches_df

        fx_glob = self.parquet_dir / "fixture_version" / "**" / "*.parquet"
        tm_glob = self.parquet_dir / "team_match" / "**" / "*.parquet"
        if (self.parquet_dir / "fixture_version").exists() and (self.parquet_dir / "team_match").exists():
            con = duckdb.connect()
            fx = con.execute(
                f"SELECT * FROM read_parquet('{fx_glob}', hive_partitioning=true, union_by_name=true)"
            ).df()
            tm = con.execute(
                f"SELECT * FROM read_parquet('{tm_glob}', hive_partitioning=true, union_by_name=true)"
            ).df()
            # Hive partitioning season'i integer okuyabiliyor; fixture_id'den kanonik season koru
            if "fixture_id" in fx.columns and not fx.empty:
                fx["season"] = fx["fixture_id"].astype(str).str.split("_").str[1].map(normalize_season_label)
            if "fixture_id" in tm.columns and not tm.empty:
                tm["season"] = tm["fixture_id"].astype(str).str.split("_").str[1].map(normalize_season_label)
            self.fixtures_df = fx
            self.team_matches_df = tm
            return fx, tm

        if self.maclar_csv.exists():
            tables = ingest_combined_maclar_csv(self.maclar_csv)
            self.fixtures_df = tables["fixture_version"]
            self.team_matches_df = tables["team_match"]
            return self.fixtures_df, self.team_matches_df

        self.fixtures_df = pd.DataFrame()
        self.team_matches_df = pd.DataFrame()
        return self.fixtures_df, self.team_matches_df

    def _resolve_team_id(self, team_input: str, league_code: str, tm: pd.DataFrame) -> str:
        raw = team_input.strip()
        if ":" in raw:
            lg_part, slug_part = raw.split(":", 1)
            return _canonical_team_id(lg_part.strip(), slug_part.strip())

        cand = _canonical_team_id(league_code, raw)
        if not tm.empty and (tm["team_id"].astype(str) == cand).any():
            return cand

        slug = cand.split(":", 1)[1]
        if not tm.empty:
            known = tm["team_id"].astype(str).unique().tolist()
            exact_slug = [t for t in known if t.split(":", 1)[-1] == slug]
            if exact_slug:
                return sorted(exact_slug)[0]
            partial = [t for t in known if slug in t.split(":", 1)[-1]]
            if partial:
                return sorted(partial)[0]
        return cand

    def _fetch_league_history_as_of(
        self,
        league_code: str,
        cutoff_at: pd.Timestamp,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        fx_parts, tm_parts = [], []

        xg_cache = self.cache_dir / "xgabora_Matches.csv"
        if xg_cache.exists():
            try:
                raw_xg = pd.read_csv(xg_cache, low_memory=False)
                sub_xg = raw_xg[raw_xg["Division"].astype(str).str.strip() == league_code]
                if not sub_xg.empty:
                    conv_xg = convert_xgabora_matches_df(
                        sub_xg, leagues=[league_code], start_year=max(2000, cutoff_at.year - 4), end_year=cutoff_at.year
                    )
                    for szn, grp in conv_xg.groupby("Sezon", sort=True):
                        ing_xg = ingest_football_data_csv(
                            grp, league_code=league_code, season=str(szn), source_name="xgabora_resolver_cache"
                        )
                        if not ing_xg["fixture_version"].empty:
                            fx_parts.append(ing_xg["fixture_version"])
                        if not ing_xg["team_match"].empty:
                            tm_parts.append(ing_xg["team_match"])
            except Exception:
                pass

        mirror_file = FOOTBALLCSV_MIRROR_MAP.get(league_code)
        if mirror_file is not None and not fx_parts:
            for code in _prior_season_codes(cutoff_at, count=2):
                szn_label = normalize_season_label(code)
                szn_dir = szn_label.replace("/", "-")
                if szn_dir > "2023-24":
                    continue
                cache_file = self.cache_dir / f"mirror_{league_code}_{code}.csv"
                payload: bytes | None = None
                if cache_file.exists():
                    payload = cache_file.read_bytes()
                else:
                    url = MIRROR_URL_TEMPLATE.format(szn_dir=szn_dir, fname=mirror_file)
                    try:
                        req = urllib.request.Request(url, headers={"User-Agent": "kitsune-resolver/1.0"})
                        with urllib.request.urlopen(req, timeout=15) as resp:
                            payload = resp.read()
                        cache_file.write_bytes(payload)
                    except Exception:
                        payload = None
                if payload is None:
                    continue
                try:
                    raw_df = pd.read_csv(io.StringIO(payload.decode("utf-8", errors="replace")))
                except Exception:
                    continue
                converted = convert_footballcsv_mirror_df(raw_df, league_code=league_code, season_code=code)
                if converted.empty:
                    continue
                ing = ingest_football_data_csv(
                    converted,
                    league_code=league_code,
                    season=szn_label,
                    source_name="footballcsv_resolver_cache",
                )
                if not ing["fixture_version"].empty:
                    fx_parts.append(ing["fixture_version"])
                if not ing["team_match"].empty:
                    tm_parts.append(ing["team_match"])

        fx_out = pd.concat(fx_parts, ignore_index=True) if fx_parts else pd.DataFrame()
        tm_out = pd.concat(tm_parts, ignore_index=True) if tm_parts else pd.DataFrame()
        return fx_out, tm_out

    def resolve_match(
        self,
        home_team: str,
        away_team: str,
        kickoff_utc: str | pd.Timestamp,
        league_code: str = "UEFA",
        horizon: str = "T-45m",
        min_matches: int = 5,
        allow_fetch: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Hedef mac icin kesinlikle cutoff_at oncesi Elo, form, H2H ve baglam ozelliklerini uretir."""
        fx_all, tm_all = self.ensure_loaded()
        ko_ts = ensure_utc_timestamp(kickoff_utc)
        cutoff_ts = compute_cutoff(ko_ts, horizon=horizon, has_exact_kickoff_time=True)

        home_id = self._resolve_team_id(home_team, league_code, tm_all)
        away_id = self._resolve_team_id(away_team, league_code, tm_all)

        # SERT SIZINTI KILIDI: Yalnizca cutoff_at oncesinde bitmis ve yayinlanmis maclar
        if not tm_all.empty:
            fin_tm = ensure_utc_series(tm_all["match_finished_at"])
            av_tm = ensure_utc_series(tm_all["available_at"])
            tm_hist = tm_all.loc[fin_tm.notna() & av_tm.notna() & (fin_tm <= cutoff_ts) & (av_tm <= cutoff_ts)].copy()
        else:
            tm_hist = pd.DataFrame()

        fetched_leagues: list[str] = []
        if allow_fetch:
            for tid in (home_id, away_id):
                n_prior = int((tm_hist["team_id"].astype(str) == tid).sum()) if not tm_hist.empty else 0
                t_lg = tid.split(":", 1)[0]
                if (
                    n_prior < min_matches
                    and (t_lg in FOOTBALLCSV_MIRROR_MAP or (self.cache_dir / "xgabora_Matches.csv").exists())
                    and t_lg not in fetched_leagues
                ):
                    _, tm_new = self._fetch_league_history_as_of(t_lg, cutoff_ts)
                    if not tm_new.empty:
                        fin_n = ensure_utc_series(tm_new["match_finished_at"])
                        av_n = ensure_utc_series(tm_new["available_at"])
                        tm_new = tm_new.loc[fin_n.notna() & av_n.notna() & (fin_n <= cutoff_ts) & (av_n <= cutoff_ts)].copy()
                        if not tm_new.empty:
                            if tm_hist.empty:
                                tm_hist = tm_new
                            else:
                                known_fids = set(tm_hist["fixture_id"].astype(str))
                                tm_new = tm_new[~tm_new["fixture_id"].astype(str).isin(known_fids)]
                                if not tm_new.empty:
                                    tm_hist = pd.concat([tm_hist, tm_new], ignore_index=True)
                            fetched_leagues.append(t_lg)

        target_season = _season_for_timestamp(ko_ts)
        target_fid = f"{league_code}_{target_season}_{ko_ts.strftime('%Y%m%d')}_{home_id.split(':')[-1]}_{away_id.split(':')[-1]}"
        target_fx = pd.DataFrame(
            [
                {
                    "fixture_id": target_fid,
                    "league_code": league_code,
                    "season": target_season,
                    "home_team_id": home_id,
                    "away_team_id": away_id,
                    "kickoff_utc": ko_ts,
                    "cutoff_at": cutoff_ts,
                    "has_exact_kickoff_time": True,
                    "is_neutral": False,
                }
            ]
        )

        # Elo tüm kronolojik geçmiş üzerinden hesaplanır; Form/H2H son ~3 sezon + hedef takim maclariyla hizlanir
        elo_feat = PointInTimeElo().compute_features(target_fx, tm_hist, mode="historical")
        if not tm_hist.empty:
            recent_cutoff = cutoff_ts - pd.Timedelta(days=1100)
            ev_s = ensure_utc_series(tm_hist["event_at"])
            relevant_lgs = {league_code, home_id.split(":")[0], away_id.split(":")[0]}
            tm_form_slice = tm_hist[
                (ev_s >= recent_cutoff)
                | (tm_hist["team_id"].isin([home_id, away_id]))
                | (tm_hist["league_code"].isin(relevant_lgs))
            ].copy()
        else:
            tm_form_slice = tm_hist

        form_feat = PointInTimeTeamForm().compute_features(target_fx, tm_form_slice, mode="historical")
        ctx_feat = ContextAndMarketFeatureBuilder().compute_features(target_fx, tm_form_slice, mode="historical")

        feat_df = pd.concat(
            [
                target_fx.reset_index(drop=True),
                elo_feat.drop(columns=["fixture_id"]).reset_index(drop=True),
                form_feat.drop(columns=["fixture_id"]).reset_index(drop=True),
                ctx_feat.drop(columns=["fixture_id"]).reset_index(drop=True),
            ],
            axis=1,
        )

        home_cnt = int((tm_hist["team_id"].astype(str) == home_id).sum()) if not tm_hist.empty else 0
        away_cnt = int((tm_hist["team_id"].astype(str) == away_id).sum()) if not tm_hist.empty else 0
        meta = {
            "fixture_id": target_fid,
            "home_team_id": home_id,
            "away_team_id": away_id,
            "cutoff_at": cutoff_ts.isoformat(),
            "home_matches_found": home_cnt,
            "away_matches_found": away_cnt,
            "fetched_leagues": fetched_leagues,
            "elo_home": float(feat_df.iloc[0]["elo_home"]),
            "elo_away": float(feat_df.iloc[0]["elo_away"]),
            "elo_cross_diff": float(feat_df.iloc[0]["elo_cross_diff"]),
        }
        return feat_df, meta
