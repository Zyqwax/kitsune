"""Oyuncu/kadro ozellikleri, takvim-yolculuk-hava-hakem baglami ve marjsiz piyasa oranlari."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from kitsune.data.schema import LineupStatus
from kitsune.data.temporal import ensure_utc_series, filter_available_as_of, latest_version_as_of


POSITION_GROUPS: tuple[str, ...] = ("GK", "CB", "FULLBACK", "MID", "WING", "FWD")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Iki stat koordinati arasindaki yaklasik kure mesafesini (km) hesaplar."""
    if not all(np.isfinite([lat1, lon1, lat2, lon2])):
        return float("nan")
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return float(2.0 * r * math.asin(min(1.0, math.sqrt(a))))


def normalize_1x2_odds(odds_home: float, odds_draw: float, odds_away: float) -> tuple[float, float, float]:
    """Ondalik 1X2 oranlarindan ters oran toplamina bolerek marj arindirilmis (A, D, H) olasilik uretir."""
    if not all(np.isfinite([odds_home, odds_draw, odds_away])):
        return float("nan"), float("nan"), float("nan")
    if odds_home <= 1.0 or odds_draw <= 1.0 or odds_away <= 1.0:
        return float("nan"), float("nan"), float("nan")
    inv_a = 1.0 / odds_away
    inv_d = 1.0 / odds_draw
    inv_h = 1.0 / odds_home
    overround = inv_a + inv_d + inv_h
    return float(inv_a / overround), float(inv_d / overround), float(inv_h / overround)


@dataclass
class SquadFeatureBuilder:
    """Pozisyon bazli kismi havuzlanmis oyuncu gucu, beklenen dakika, omurga devamlılıgı ve 11 senaryolari."""

    player_prior_minutes: float = 450.0

    def _estimate_player_ratings(
        self,
        avail_player_matches: pd.DataFrame,
        league_code: str,
    ) -> tuple[dict[str, float], dict[str, float]]:
        if avail_player_matches.empty:
            return {}, {pos: 0.0 for pos in POSITION_GROUPS}

        pm = avail_player_matches.copy()
        # Hucum + savunma + kaleci kurtaris katkisindan birlesik per-90 oyuncu skoru
        mins = pm["minutes"].fillna(0.0).clip(lower=1.0)
        xg_xa = pm.get("xg", pd.Series(0.0, index=pm.index)).fillna(0.0) + pm.get("xa", pd.Series(0.0, index=pm.index)).fillna(0.0)
        def_act = pm.get("defensive_actions", pd.Series(0.0, index=pm.index)).fillna(0.0)
        gk_prev = pm.get("psxg_prevented", pd.Series(0.0, index=pm.index)).fillna(0.0)
        pm["raw_score"] = (xg_xa * 3.0 + def_act * 0.15 + gk_prev * 2.5) * (90.0 / mins)

        pos_priors: dict[str, float] = {}
        lg_pm = pm[pm["league_code"] == league_code]
        for pos in POSITION_GROUPS:
            sub = lg_pm[lg_pm["position_group"] == pos] if not lg_pm.empty else pm[pm["position_group"] == pos]
            if sub.empty:
                sub = pm[pm["position_group"] == pos]
            pos_priors[pos] = float(sub["raw_score"].mean()) if not sub.empty else 0.0

        player_ratings: dict[str, float] = {}
        for pid, grp in pm.groupby("player_id", sort=False):
            pos = str(grp["position_group"].iloc[-1]) if "position_group" in grp else "MID"
            prior = pos_priors.get(pos, 0.0)
            tot_min = float(grp["minutes"].fillna(0.0).sum())
            if tot_min <= 0.0:
                player_ratings[str(pid)] = prior
                continue
            w_mean = float(np.average(grp["raw_score"], weights=grp["minutes"].fillna(0.0).clip(lower=1.0)))
            shrunk = (tot_min * w_mean + self.player_prior_minutes * prior) / (tot_min + self.player_prior_minutes)
            player_ratings[str(pid)] = float(shrunk)

        return player_ratings, pos_priors

    def build_scenario_table(
        self,
        fixture_row: pd.Series,
        lineups_df: pd.DataFrame,
        player_matches_df: pd.DataFrame,
        availability_df: pd.DataFrame | None = None,
        mode: str = "live",
    ) -> tuple[pd.DataFrame, str]:
        """Tek bir mac icin T-45m resmi 11 veya T-24h olasi 11 senaryolarini cikarir."""
        cutoff = ensure_utc_series(pd.Series([fixture_row["cutoff_at"]])).iloc[0]
        fid = str(fixture_row["fixture_id"])
        league = str(fixture_row["league_code"])

        avail_pm = filter_available_as_of(
            player_matches_df, cutoff_at=cutoff, mode=mode, target_fixture_id=fid, require_finished=True  # type: ignore[arg-type]
        )
        p_ratings, pos_priors = self._estimate_player_ratings(avail_pm, league)

        avail_lu = filter_available_as_of(lineups_df, cutoff_at=cutoff, mode=mode) if not lineups_df.empty else lineups_df  # type: ignore[arg-type]
        fx_lu = avail_lu[avail_lu["fixture_id"] == fid] if not avail_lu.empty else avail_lu

        official = fx_lu[fx_lu["lineup_kind"] == "official"] if not fx_lu.empty else fx_lu
        if not official.empty:
            status = LineupStatus.RESMI.value
            chosen = official.copy()
            chosen["scenario_id"] = chosen.get("scenario_id", "official")
            chosen["scenario_weight"] = 1.0
        else:
            expected = fx_lu[fx_lu["lineup_kind"] == "expected"] if not fx_lu.empty else fx_lu
            if not expected.empty:
                status = LineupStatus.BEKLENEN.value
                chosen = expected.copy()
                if "scenario_id" not in chosen.columns:
                    chosen["scenario_id"] = "expected"
                if "scenario_weight" not in chosen.columns:
                    chosen["scenario_weight"] = 1.0
            else:
                return pd.DataFrame(), LineupStatus.BILINMIYOR.value

        # Kesim oncesi uygunluk/sakatlik cezasi (unavailable ise beklenen dakika 0'a cekilir)
        unavailable_players: set[str] = set()
        if availability_df is not None and not availability_df.empty:
            av_sub = latest_version_as_of(
                availability_df[availability_df["fixture_id"] == fid],
                cutoff_at=cutoff,
                key_cols=("player_id",),
                mode=mode,  # type: ignore[arg-type]
            )
            if not av_sub.empty:
                unavailable_players = set(
                    av_sub[av_sub["availability_status"].isin(["injured", "suspended", "out"])]["player_id"].astype(str)
                )

        # Son 5 mactaki kaleci ve stoper omurgasi devamlılıgi
        recent_pm = avail_pm.sort_values("event_at") if not avail_pm.empty else avail_pm

        scenario_rows: list[dict[str, Any]] = []
        for scen_id, s_grp in chosen.groupby("scenario_id", sort=True):
            s_weight = float(s_grp["scenario_weight"].iloc[0]) if "scenario_weight" in s_grp.columns else 1.0
            row_feat: dict[str, Any] = {
                "fixture_id": fid,
                "scenario_id": str(scen_id),
                "scenario_weight": s_weight,
                "lineup_status": status,
            }
            for side, tid in (("home", str(fixture_row["home_team_id"])), ("away", str(fixture_row["away_team_id"]))):
                t_lu = s_grp[s_grp["team_id"] == tid].copy()
                if t_lu.empty:
                    row_feat[f"{side}_xi_strength"] = float("nan")
                    row_feat[f"{side}_bench_strength"] = float("nan")
                    row_feat[f"{side}_gk_strength"] = float("nan")
                    row_feat[f"{side}_backbone_continuity"] = float("nan")
                    continue

                t_lu["p_rating"] = t_lu.apply(
                    lambda r: p_ratings.get(str(r["player_id"]), pos_priors.get(str(r.get("position_group", "MID")), 0.0)),
                    axis=1,
                )
                exp_min_series = (
                    t_lu["expected_minutes"]
                    if "expected_minutes" in t_lu.columns
                    else pd.Series(np.nan, index=t_lu.index, dtype=float)
                )
                default_min = pd.Series(
                    np.where(t_lu["is_starter"], 80.0, 15.0),
                    index=t_lu.index,
                    dtype=float,
                )
                exp_min = exp_min_series.fillna(default_min).to_numpy(dtype=float)
                is_out = t_lu["player_id"].astype(str).isin(unavailable_players).to_numpy()
                exp_min = np.where(is_out, 0.0, exp_min)

                starters = t_lu[t_lu["is_starter"] == True]  # noqa: E712
                bench = t_lu[t_lu["is_starter"] == False]  # noqa: E712

                s_weights = exp_min[t_lu["is_starter"] == True]  # noqa: E712
                if s_weights.sum() > 0:
                    xi_strength = float(np.average(starters["p_rating"], weights=s_weights))
                else:
                    xi_strength = float(starters["p_rating"].mean()) if not starters.empty else float("nan")

                bench_strength = float(bench["p_rating"].mean()) if not bench.empty else float("nan")
                gk_sub = starters[starters["position_group"] == "GK"]
                gk_strength = float(gk_sub["p_rating"].mean()) if not gk_sub.empty else pos_priors.get("GK", 0.0)

                # Kaleci + stoper omurgasinin onceki maclarla ortusme orani
                continuity = float("nan")
                if not recent_pm.empty:
                    team_prev = recent_pm[(recent_pm["team_id"] == tid) & (recent_pm["is_starter"] == True)]  # noqa: E712
                    if not team_prev.empty:
                        last_fid = team_prev["fixture_id"].iloc[-1]
                        prev_bb = set(
                            team_prev[
                                (team_prev["fixture_id"] == last_fid)
                                & (team_prev["position_group"].isin(["GK", "CB"]))
                            ]["player_id"].astype(str)
                        )
                        curr_bb = set(
                            starters[starters["position_group"].isin(["GK", "CB"])]["player_id"].astype(str)
                        )
                        if prev_bb:
                            continuity = float(len(prev_bb & curr_bb) / len(prev_bb))

                row_feat[f"{side}_xi_strength"] = xi_strength
                row_feat[f"{side}_bench_strength"] = bench_strength
                row_feat[f"{side}_gk_strength"] = gk_strength
                row_feat[f"{side}_backbone_continuity"] = continuity

            h_xi = row_feat.get("home_xi_strength", float("nan"))
            a_xi = row_feat.get("away_xi_strength", float("nan"))
            row_feat["diff_xi_strength"] = (h_xi - a_xi) if np.isfinite(h_xi) and np.isfinite(a_xi) else float("nan")
            scenario_rows.append(row_feat)

        scen_df = pd.DataFrame(scenario_rows)
        if not scen_df.empty and scen_df["scenario_weight"].sum() > 0:
            scen_df["scenario_weight"] = scen_df["scenario_weight"] / scen_df["scenario_weight"].sum()
        return scen_df, status

    def compute_features(
        self,
        fixtures_df: pd.DataFrame,
        lineups_df: pd.DataFrame,
        player_matches_df: pd.DataFrame,
        availability_df: pd.DataFrame | None = None,
        mode: str = "live",
    ) -> pd.DataFrame:
        """Senaryo agirlikli tek satirlik kadro ozet ozelliklerini uretir."""
        if fixtures_df.empty:
            return pd.DataFrame()
        df = fixtures_df.copy()
        df["cutoff_at"] = ensure_utc_series(df["cutoff_at"])
        out: list[dict[str, Any]] = []
        numeric_cols = [
            "home_xi_strength",
            "away_xi_strength",
            "home_bench_strength",
            "away_bench_strength",
            "home_gk_strength",
            "away_gk_strength",
            "home_backbone_continuity",
            "away_backbone_continuity",
            "diff_xi_strength",
        ]
        for _, fx in df.iterrows():
            scen_df, status = self.build_scenario_table(
                fx, lineups_df=lineups_df, player_matches_df=player_matches_df, availability_df=availability_df, mode=mode
            )
            agg: dict[str, Any] = {"fixture_id": str(fx["fixture_id"]), "lineup_status": status}
            if scen_df.empty:
                for col in numeric_cols:
                    agg[col] = float("nan")
            else:
                w = scen_df["scenario_weight"].to_numpy(dtype=float)
                for col in numeric_cols:
                    vals = scen_df[col].to_numpy(dtype=float)
                    valid = np.isfinite(vals)
                    if valid.any() and w[valid].sum() > 0:
                        agg[col] = float(np.average(vals[valid], weights=w[valid]))
                    else:
                        agg[col] = float("nan")
            out.append(agg)
        return pd.DataFrame(out, index=df.index)


@dataclass
class ContextAndMarketFeatureBuilder:
    """Dinlenme saati (kupa/UEFA dahil), yolculuk, hava (reanaliz disi), hakem ve marjsiz oran ozellikleri."""

    def compute_features(
        self,
        fixtures_df: pd.DataFrame,
        team_matches_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
        odds_df: pd.DataFrame | None = None,
        mode: str = "live",
    ) -> pd.DataFrame:
        if fixtures_df.empty:
            return pd.DataFrame()

        df = fixtures_df.copy()
        df["kickoff_utc"] = ensure_utc_series(df["kickoff_utc"])
        df["cutoff_at"] = ensure_utc_series(df["cutoff_at"])
        ko_ns_all = pd.DatetimeIndex(df["kickoff_utc"]).as_unit("ns").asi8
        cutoff_ns_all = pd.DatetimeIndex(df["cutoff_at"]).as_unit("ns").asi8

        # Takim maclarini ready_at sirasina gore onceden indeksle
        tm_index: dict[str, dict[str, Any]] = {}
        if not team_matches_df.empty:
            tm = team_matches_df.copy()
            ev_s = ensure_utc_series(tm["event_at"])
            av_s = ensure_utc_series(tm["available_at"])
            fin_s = ensure_utc_series(tm["match_finished_at"])
            valid = ev_s.notna() & av_s.notna() & fin_s.notna()
            if mode == "live" and "first_seen_at" in tm.columns:
                seen_s = ensure_utc_series(tm["first_seen_at"])
                valid &= seen_s.notna()
            else:
                seen_s = None
            tm = tm.loc[valid].copy()
            if not tm.empty:
                ev_ns = pd.DatetimeIndex(ev_s.loc[valid]).as_unit("ns").asi8
                av_ns = pd.DatetimeIndex(av_s.loc[valid]).as_unit("ns").asi8
                fin_ns = pd.DatetimeIndex(fin_s.loc[valid]).as_unit("ns").asi8
                ready_ns = np.maximum(av_ns, fin_ns)
                if seen_s is not None:
                    ready_ns = np.maximum(ready_ns, pd.DatetimeIndex(seen_s.loc[valid]).as_unit("ns").asi8)
                tm["_ready_ns"] = ready_ns
                tm["_event_ns"] = ev_ns
                tm["_fin_ns"] = fin_ns
                tm = tm.sort_values("_ready_ns", kind="mergesort")
                for tid, grp in tm.groupby("team_id", sort=False):
                    tm_index[str(tid)] = {
                        "ready_ns": grp["_ready_ns"].to_numpy(dtype=np.int64),
                        "event_ns": grp["_event_ns"].to_numpy(dtype=np.int64),
                        "fin_ns": grp["_fin_ns"].to_numpy(dtype=np.int64),
                        "fids": grp["fixture_id"].astype(str).to_numpy(),
                        "extra_time": (
                            grp["extra_time_minutes"].fillna(0.0).to_numpy(dtype=float)
                            if "extra_time_minutes" in grp.columns
                            else np.zeros(len(grp), dtype=float)
                        ),
                    }

        ctx_by_fid: dict[str, pd.DataFrame] = {}
        if context_df is not None and not context_df.empty:
            ctx = context_df.copy()
            ctx["available_at"] = ensure_utc_series(ctx["available_at"])
            # Kesinlikle reanaliz (mac saati olcumu) satirlarini canli tahmine alma
            if "is_reanalysis" in ctx.columns:
                ctx = ctx[ctx["is_reanalysis"] == False].copy()  # noqa: E712
            if not ctx.empty:
                ctx_by_fid = {str(k): g for k, g in ctx.groupby("fixture_id", sort=False)}

        odds_index: dict[str, tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray]] = {}
        if odds_df is not None and not odds_df.empty:
            odds = odds_df.copy()
            if "is_closing_odds" in odds.columns:
                odds = odds[odds["is_closing_odds"] == False].copy()  # noqa: E712
            if not odds.empty:
                av_o = ensure_utc_series(odds["available_at"])
                valid_o = av_o.notna()
                if mode == "live" and "first_seen_at" in odds.columns:
                    seen_o = ensure_utc_series(odds["first_seen_at"])
                    valid_o &= seen_o.notna()
                else:
                    seen_o = None
                oh = pd.to_numeric(odds["odds_home"], errors="coerce").to_numpy(dtype=float)
                od = pd.to_numeric(odds["odds_draw"], errors="coerce").to_numpy(dtype=float)
                oa = pd.to_numeric(odds["odds_away"], errors="coerce").to_numpy(dtype=float)
                valid_o &= np.isfinite(oh) & np.isfinite(od) & np.isfinite(oa) & (oh > 1.0) & (od > 1.0) & (oa > 1.0)

                odds = odds.loc[valid_o].copy()
                if not odds.empty:
                    av_ns_o = pd.DatetimeIndex(av_o.loc[valid_o]).as_unit("ns").asi8
                    eff_ns_o = av_ns_o
                    if seen_o is not None:
                        seen_ns_o = pd.DatetimeIndex(seen_o.loc[valid_o]).as_unit("ns").asi8
                        eff_ns_o = np.maximum(av_ns_o, seen_ns_o)
                    odds["_eff_ns"] = eff_ns_o
                    odds["_av_ns"] = av_ns_o
                    if "ingested_at" in odds.columns:
                        ing_o = ensure_utc_series(odds["ingested_at"])
                        odds["_ing_ns"] = np.where(
                            ing_o.notna(),
                            pd.DatetimeIndex(ing_o.fillna(pd.Timestamp(0, tz="UTC"))).as_unit("ns").asi8,
                            0,
                        )
                    else:
                        odds["_ing_ns"] = 0

                    oh_v = oh[valid_o.to_numpy()]
                    od_v = od[valid_o.to_numpy()]
                    oa_v = oa[valid_o.to_numpy()]
                    inv_a = 1.0 / oa_v
                    inv_d = 1.0 / od_v
                    inv_h = 1.0 / oh_v
                    ov = inv_a + inv_d + inv_h
                    odds["_pa"] = inv_a / ov
                    odds["_pd"] = inv_d / ov
                    odds["_ph"] = inv_h / ov
                    odds = odds.sort_values(["_av_ns", "_ing_ns"], kind="mergesort")
                    for fid_k, grp in odds.groupby("fixture_id", sort=False):
                        odds_index[str(fid_k)] = (
                            grp["_eff_ns"].to_numpy(dtype=np.int64),
                            grp["bookmaker"].astype(str).tolist() if "bookmaker" in grp.columns else [""] * len(grp),
                            grp["_pa"].to_numpy(dtype=float),
                            grp["_pd"].to_numpy(dtype=float),
                            grp["_ph"].to_numpy(dtype=float),
                        )

        day_ns = 86_400_000_000_000
        rows: list[dict[str, Any]] = []
        fids_list = df["fixture_id"].astype(str).tolist()
        homes_list = df["home_team_id"].astype(str).tolist()
        aways_list = df["away_team_id"].astype(str).tolist()
        has_ctx = bool(ctx_by_fid)
        ko_ts_list = df["kickoff_utc"].tolist() if has_ctx else [None] * len(fids_list)
        cutoff_ts_list = df["cutoff_at"].tolist() if has_ctx else [None] * len(fids_list)

        for fid, home_id, away_id, cutoff_ts, ko_ns, c_ns in zip(
            fids_list, homes_list, aways_list, cutoff_ts_list, ko_ns_all, cutoff_ns_all
        ):
            c_ns_i = int(c_ns)
            ko_ns_i = int(ko_ns)
            row: dict[str, Any] = {"fixture_id": fid}
            for side, tid in (("home", home_id), ("away", away_id)):
                t_data = tm_index.get(tid)
                end = int(np.searchsorted(t_data["ready_ns"], c_ns_i, side="right")) if t_data is not None else 0

                if end == 0 or t_data is None:
                    row[f"{side}_rest_hours"] = float("nan")
                    row[f"{side}_matches_7d"] = 0
                    row[f"{side}_matches_14d"] = 0
                    row[f"{side}_matches_30d"] = 0
                    row[f"{side}_extra_time_30d"] = 0.0
                    continue

                fids_sub = t_data["fids"][:end]
                fin_sub = t_data["fin_ns"][:end]
                ev_sub = t_data["event_ns"][:end]
                et_sub = t_data["extra_time"][:end]
                if fids_sub[-1] == fid or (end > 1 and fid in fids_sub[-4:]):
                    keep_m = fids_sub != fid
                    fin_sub = fin_sub[keep_m]
                    ev_sub = ev_sub[keep_m]
                    et_sub = et_sub[keep_m]

                if len(fin_sub) == 0:
                    row[f"{side}_rest_hours"] = float("nan")
                    row[f"{side}_matches_7d"] = 0
                    row[f"{side}_matches_14d"] = 0
                    row[f"{side}_matches_30d"] = 0
                    row[f"{side}_extra_time_30d"] = 0.0
                    continue

                last_fin_ns = int(np.max(fin_sub))
                row[f"{side}_rest_hours"] = float((ko_ns_i - last_fin_ns) / 3.6e12)
                row[f"{side}_matches_7d"] = int(np.sum(ev_sub >= ko_ns_i - 7 * day_ns))
                row[f"{side}_matches_14d"] = int(np.sum(ev_sub >= ko_ns_i - 14 * day_ns))
                w30 = ev_sub >= ko_ns_i - 30 * day_ns
                row[f"{side}_matches_30d"] = int(np.sum(w30))
                row[f"{side}_extra_time_30d"] = float(np.sum(et_sub[w30]))

            if np.isfinite(row["home_rest_hours"]) and np.isfinite(row["away_rest_hours"]):
                row["diff_rest_hours"] = row["home_rest_hours"] - row["away_rest_hours"]
            else:
                row["diff_rest_hours"] = float("nan")

            # Baglam ve hava durumu (kesim oncesi en son yayin)
            row["temperature_c"] = float("nan")
            row["precipitation_mm"] = float("nan")
            row["wind_kph"] = float("nan")
            row["travel_distance_km"] = float("nan")
            row["is_approx_distance"] = True

            if has_ctx and fid in ctx_by_fid:
                fx_ctx = latest_version_as_of(
                    ctx_by_fid[fid],
                    cutoff_at=cutoff_ts,
                    key_cols=("fixture_id",),
                    mode=mode,  # type: ignore[arg-type]
                )
                if not fx_ctx.empty:
                    c = fx_ctx.iloc[0]
                    row["temperature_c"] = float(c.get("temperature_c", float("nan")))
                    row["precipitation_mm"] = float(c.get("precipitation_mm", float("nan")))
                    row["wind_kph"] = float(c.get("wind_kph", float("nan")))
                    if pd.notna(c.get("home_lat")) and pd.notna(c.get("away_lat")):
                        row["travel_distance_km"] = haversine_km(
                            float(c["away_lat"]), float(c["away_lon"]), float(c["home_lat"]), float(c["home_lon"])
                        )

            # Kesim anindaki marj duzeltilmis piyasa uzlasisi (A, D, H)
            o_entry = odds_index.get(fid)
            if o_entry is None:
                row["mkt_p_away"] = float("nan")
                row["mkt_p_draw"] = float("nan")
                row["mkt_p_home"] = float("nan")
                row["mkt_bookmaker_count"] = 0
            else:
                o_eff, o_bm, o_pa, o_pd, o_ph = o_entry
                latest_by_bm: dict[str, tuple[float, float, float]] = {}
                for k_i in range(len(o_eff)):
                    if int(o_eff[k_i]) <= c_ns_i:
                        latest_by_bm[o_bm[k_i]] = (float(o_pa[k_i]), float(o_pd[k_i]), float(o_ph[k_i]))
                if latest_by_bm:
                    vals = list(latest_by_bm.values())
                    n_bm = len(vals)
                    row["mkt_p_away"] = sum(v[0] for v in vals) / n_bm
                    row["mkt_p_draw"] = sum(v[1] for v in vals) / n_bm
                    row["mkt_p_home"] = sum(v[2] for v in vals) / n_bm
                    row["mkt_bookmaker_count"] = n_bm
                else:
                    row["mkt_p_away"] = float("nan")
                    row["mkt_p_draw"] = float("nan")
                    row["mkt_p_home"] = float("nan")
                    row["mkt_bookmaker_count"] = 0

            rows.append(row)

        return pd.DataFrame(rows, index=df.index)
