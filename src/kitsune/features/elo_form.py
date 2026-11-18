"""Kesim-duyarli (point-in-time) Elo, lig tablosu ve takim formu ozellikleri."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from kitsune.config import LEAGUE_BASE_ELO, SUPPORT_LEAGUES
from kitsune.data.temporal import ensure_utc_series, ensure_utc_timestamp, filter_available_as_of


@dataclass
class PointInTimeElo:
    """Her macin kendi tahmin kesimi (cutoff_at) itibariyla Elo hesaplar.

    Sadece shift(1) kullanmak yerine (available_at <= cutoff_at AND match_finished_at <= cutoff_at)
    sartini saglayan gecmis maclari olay sirasina gore isler; ayni saatte oynanan maclardan sizma olmaz.
    """

    base_rating: float = 1500.0
    k_factor: float = 24.0
    support_k_factor_mult: float = 0.6
    home_advantage: float = 65.0
    season_carryover: float = 0.78
    promotion_league_offset: float = -110.0

    def expected_home_score(self, home_elo: float, away_elo: float, is_neutral: bool = False) -> float:
        adv = 0.0 if is_neutral else self.home_advantage
        diff = (home_elo + adv) - away_elo
        return float(1.0 / (1.0 + 10.0 ** (-diff / 400.0)))

    def compute_features(
        self,
        fixtures_df: pd.DataFrame,
        team_matches_df: pd.DataFrame | None = None,
        mode: str = "live",
    ) -> pd.DataFrame:
        """Verilen fiksturler icin her satirin `cutoff_at` ani itibariyla Elo ozelliklerini dondurur.

        Gerekli fixture sutunlari: fixture_id, league_code, season, home_team_id, away_team_id,
        kickoff_utc, cutoff_at. Bitmis maclarda ft_home_goals, ft_away_goals, match_finished_at,
        stats_available_at (veya available_at) bulunur.
        """
        if fixtures_df.empty:
            return pd.DataFrame()

        df = fixtures_df.copy()
        df["kickoff_utc"] = ensure_utc_series(df["kickoff_utc"])
        df["cutoff_at"] = ensure_utc_series(df["cutoff_at"])

        # Guncelleme kaynaklari: bitmis lig veya destek maclari
        updates: list[tuple[pd.Timestamp, str, str, str, float, float, bool, str, str]] = []
        avail_col = "stats_available_at" if "stats_available_at" in df.columns else "available_at"

        if team_matches_df is not None and not team_matches_df.empty:
            tm = team_matches_df[team_matches_df["is_home"] == True].copy()  # noqa: E712
            tm["match_finished_at"] = ensure_utc_series(tm["match_finished_at"])
            tm["available_at"] = ensure_utc_series(tm["available_at"])
            has_seen = "first_seen_at" in tm.columns
            if has_seen:
                tm["first_seen_at"] = ensure_utc_series(tm["first_seen_at"])
            for row in tm.to_dict("records"):
                gf, ga, fin_at, eff_avail = row.get("goals_for"), row.get("goals_against"), row.get("match_finished_at"), row.get("available_at")
                if pd.isna(gf) or pd.isna(ga) or pd.isna(fin_at) or pd.isna(eff_avail):
                    continue
                if mode == "live" and has_seen and pd.notna(row.get("first_seen_at")):
                    eff_avail = max(eff_avail, row["first_seen_at"])
                ready_at = max(fin_at, eff_avail)
                updates.append(
                    (
                        ready_at,
                        str(row["fixture_id"]),
                        str(row["team_id"]),
                        str(row["opponent_id"]),
                        float(gf),
                        float(ga),
                        False,
                        str(row["league_code"]),
                        str(row["season"]),
                    )
                )
        else:
            has_seen = "first_seen_at" in df.columns
            for row in df.to_dict("records"):
                hg, ag, fin_at, av_raw = row.get("ft_home_goals"), row.get("ft_away_goals"), row.get("match_finished_at"), row.get(avail_col)
                if pd.isna(hg) or pd.isna(ag) or pd.isna(fin_at) or pd.isna(av_raw):
                    continue
                fin_t = ensure_utc_timestamp(fin_at)
                av_t = ensure_utc_timestamp(av_raw)
                if mode == "live" and has_seen and pd.notna(row.get("first_seen_at")):
                    av_t = max(av_t, ensure_utc_timestamp(row["first_seen_at"]))
                ready_at = max(fin_t, av_t)
                updates.append(
                    (
                        ready_at,
                        str(row["fixture_id"]),
                        str(row["home_team_id"]),
                        str(row["away_team_id"]),
                        float(hg),
                        float(ag),
                        bool(row.get("is_neutral", False)),
                        str(row["league_code"]),
                        str(row["season"]),
                    )
                )

        # Zaman sirali olay kuyrugu: ayni zaman damgasinda sorgular (predict) guncellemeden once islenmez,
        # cunku sart: ready_at <= cutoff_at -> once ready_at <= cutoff_at guncellemelerini uygula.
        updates.sort(key=lambda x: x[0])
        queries = sorted(
            [
                (
                    cutoff_val,
                    idx,
                    str(row["fixture_id"]),
                    str(row["home_team_id"]),
                    str(row["away_team_id"]),
                    bool(row.get("is_neutral", False)),
                    str(row["league_code"]),
                    str(row["season"]),
                )
                for idx, cutoff_val, row in zip(df.index.tolist(), df["cutoff_at"].tolist(), df.to_dict("records"))
            ],
            key=lambda x: x[0],
        )

        ratings: dict[str, float] = {}
        last_season: dict[str, str] = {}
        last_league: dict[str, str] = {}
        dom_league: dict[str, str] = {}
        match_counts: dict[str, int] = {}

        def _get_rating(team_id: str, league: str, season: str) -> float:
            if team_id not in ratings:
                ratings[team_id] = self.base_rating
                last_season[team_id] = season
                last_league[team_id] = league
                if league not in SUPPORT_LEAGUES:
                    dom_league[team_id] = league
                match_counts[team_id] = 0
                return ratings[team_id]
            if league not in SUPPORT_LEAGUES:
                if last_season[team_id] != season:
                    # Sezon gecisinde ortalamaya cekme + lig degisimi (yukselme/dusme) onculu
                    r = self.season_carryover * ratings[team_id] + (1.0 - self.season_carryover) * self.base_rating
                    prev_lg = dom_league.get(team_id, last_league[team_id])
                    if prev_lg in ("E1", "T2", "D2", "SP2", "I2", "F2") and league in ("E0", "T1", "D1", "SP1", "I1", "F1"):
                        r += self.promotion_league_offset
                    elif prev_lg in ("E0", "T1", "D1", "SP1", "I1", "F1") and league in ("E1", "T2", "D2", "SP2", "I2", "F2"):
                        r -= self.promotion_league_offset
                    ratings[team_id] = r
                    last_season[team_id] = season
                last_league[team_id] = league
                dom_league[team_id] = league
            return ratings[team_id]

        out_records: dict[int, dict[str, Any]] = {}
        u_idx = 0
        n_updates = len(updates)

        for cutoff_at, orig_idx, q_fid, h_team, a_team, neutral, q_league, q_season in queries:
            while u_idx < n_updates and updates[u_idx][0] <= cutoff_at:
                _, u_fid, uh, ua, hg, ag, u_neutral, u_league, u_season = updates[u_idx]
                u_idx += 1
                if u_fid == q_fid:
                    # Hedef macin kendisi asla erken islenmez
                    continue
                rh = _get_rating(uh, u_league, u_season)
                ra = _get_rating(ua, u_league, u_season)
                exp_h = self.expected_home_score(rh, ra, is_neutral=u_neutral)
                actual_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
                k = self.k_factor * (self.support_k_factor_mult if u_league in SUPPORT_LEAGUES else 1.0)
                gd = abs(hg - ag)
                gd_mult = 1.0 if gd <= 1 else (1.5 if gd == 2 else (1.75 + (gd - 3) * 0.125))
                delta = k * gd_mult * (actual_h - exp_h)
                ratings[uh] = rh + delta
                ratings[ua] = ra - delta
                match_counts[uh] = match_counts.get(uh, 0) + 1
                match_counts[ua] = match_counts.get(ua, 0) + 1

            r_home = _get_rating(h_team, q_league, q_season)
            r_away = _get_rating(a_team, q_league, q_season)
            h_lg = dom_league.get(h_team, q_league)
            a_lg = dom_league.get(a_team, q_league)
            r_home_cross = r_home + (LEAGUE_BASE_ELO.get(h_lg, self.base_rating) - self.base_rating)
            r_away_cross = r_away + (LEAGUE_BASE_ELO.get(a_lg, self.base_rating) - self.base_rating)
            adv = 0.0 if neutral else self.home_advantage
            out_records[orig_idx] = {
                "fixture_id": q_fid,
                "elo_home": r_home,
                "elo_away": r_away,
                "elo_diff": (r_home + adv) - r_away,
                "elo_expected_home": self.expected_home_score(r_home, r_away, is_neutral=neutral),
                "elo_cross_diff": (r_home_cross + adv) - r_away_cross,
                "elo_cross_expected_home": self.expected_home_score(r_home_cross, r_away_cross, is_neutral=neutral),
                "elo_home_matches": match_counts.get(h_team, 0),
                "elo_away_matches": match_counts.get(a_team, 0),
            }

        ordered = [out_records[i] for i in df.index]
        return pd.DataFrame(ordered, index=df.index)


@dataclass
class PointInTimeTeamForm:
    """Kesim aninda takim istatistikleri, form (5/10/20 + ustel), rakip duzeltmesi ve lig tablosu.

    Kurallar (bolum 3 & 5):
    - Lehine/aleyhine ayri saklanir, sonra ev-deplasman farki ve eslesme etkilesimi uretilir.
    - Ornek sayisi ozellik olarak tutulur; az orneklemde lig ortalamasina kismi havuzlama yapilir.
    - Eksik olcumler (NaN) asla sifira cevrilmez.
    """

    windows: tuple[int, ...] = (5, 10, 20)
    exp_decay: float = 0.85
    prior_strength: float = 6.0
    metrics: tuple[str, ...] = (
        "goals_for",
        "goals_against",
        "ht_goals_for",
        "ht_goals_against",
        "shots",
        "shots_against",
        "shots_on_target",
        "shots_on_target_against",
        "corners",
        "fouls",
        "yellow_cards",
        "red_cards",
        "xg",
        "xga",
        "npxg",
        "npxga",
    )
    h2h_prior_strength: float = 4.0

    def _ewm_mean(self, values: np.ndarray) -> float:
        valid = values[~np.isnan(values)]
        if valid.size == 0:
            return float("nan")
        n = valid.size
        weights = self.exp_decay ** np.arange(n - 1, -1, -1, dtype=float)
        return float(np.sum(valid * weights) / np.sum(weights))

    def _shrunk_mean(self, values: np.ndarray, league_prior: float) -> tuple[float, int]:
        valid = values[~np.isnan(values)]
        n = int(valid.size)
        if n == 0:
            return float("nan"), 0
        raw_mean = float(np.mean(valid))
        if np.isnan(league_prior):
            return raw_mean, n
        shrunk = (n * raw_mean + self.prior_strength * league_prior) / (n + self.prior_strength)
        return float(shrunk), n

    def compute_features(
        self,
        fixtures_df: pd.DataFrame,
        team_matches_df: pd.DataFrame,
        mode: str = "live",
    ) -> pd.DataFrame:
        """Her hedef macin `cutoff_at` ani itibariyla sızıntısız form ve puan tablosu ozellikleri.

        `team_matches_df` hazirlanma zamanina (`ready_at`) gore onceden indekslenerek
        her hedef mac icin O(log N) searchsorted ile taranir.
        """
        if fixtures_df.empty:
            return pd.DataFrame()

        df = fixtures_df.copy()
        df["cutoff_at"] = ensure_utc_series(df["cutoff_at"])
        cutoff_ns_all = pd.DatetimeIndex(df["cutoff_at"]).as_unit("ns").asi8

        # Takim, H2H ve lig-sezon prefix indekslerini olustur
        team_index: dict[str, dict[str, Any]] = {}
        lg_prefix: dict[tuple[str, str], dict[str, Any]] = {}
        h2h_index: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        global_prefix: dict[str, Any] | None = None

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
                    seen_ns = pd.DatetimeIndex(seen_s.loc[valid]).as_unit("ns").asi8
                    ready_ns = np.maximum(ready_ns, seen_ns)

                tm["_ready_ns"] = ready_ns
                tm["_event_ns"] = ev_ns
                gf_num = pd.to_numeric(tm["goals_for"], errors="coerce")
                ga_num = pd.to_numeric(tm["goals_against"], errors="coerce")
                tm["_is_draw"] = np.where(gf_num.notna() & ga_num.notna(), (gf_num == ga_num).astype(float), np.nan)
                tm = tm.sort_values(["_ready_ns", "_event_ns"], kind="mergesort").reset_index(drop=True)

                def _build_prefix_entry(sub_df: pd.DataFrame) -> dict[str, Any]:
                    r_arr = sub_df["_ready_ns"].to_numpy(dtype=np.int64)
                    fid_arr = sub_df["fixture_id"].astype(str).to_numpy()
                    m_csum: dict[str, np.ndarray] = {}
                    m_ccnt: dict[str, np.ndarray] = {}
                    m_vals: dict[str, np.ndarray] = {}
                    for m in (*self.metrics, "_is_draw"):
                        if m in sub_df.columns:
                            v = sub_df[m].to_numpy(dtype=float)
                            not_na = ~np.isnan(v)
                            if not_na.any():
                                m_vals[m] = v
                                m_csum[m] = np.cumsum(np.where(not_na, v, 0.0))
                                m_ccnt[m] = np.cumsum(not_na.astype(np.int64))
                    return {"ready_ns": r_arr, "fids": fid_arr, "vals": m_vals, "csum": m_csum, "ccnt": m_ccnt}

                global_prefix = _build_prefix_entry(tm)
                for (lg_k, szn_k), grp in tm.groupby(["league_code", "season"], sort=False):
                    lg_prefix[(str(lg_k), str(szn_k))] = _build_prefix_entry(grp)

                tm_home = tm[tm["is_home"] == True]  # noqa: E712
                if not tm_home.empty and "opponent_id" in tm_home.columns:
                    t1_s = tm_home["team_id"].astype(str)
                    t2_s = tm_home["opponent_id"].astype(str)
                    pair_lo = np.where(t1_s <= t2_s, t1_s, t2_s)
                    pair_hi = np.where(t1_s <= t2_s, t2_s, t1_s)
                    tm_home = tm_home.assign(_plo=pair_lo, _phi=pair_hi)
                    for (p_lo, p_hi), grp in tm_home.groupby(["_plo", "_phi"], sort=False):
                        gf_h = pd.to_numeric(grp["goals_for"], errors="coerce").to_numpy(dtype=float)
                        ga_h = pd.to_numeric(grp["goals_against"], errors="coerce").to_numpy(dtype=float)
                        h2h_index[(str(p_lo), str(p_hi))] = (
                            grp["_ready_ns"].to_numpy(dtype=np.int64),
                            grp["fixture_id"].astype(str).to_numpy(),
                            grp["team_id"].astype(str).to_numpy(),
                            gf_h - ga_h,
                        )

                for tid, grp in tm.groupby("team_id", sort=False):
                    ev_arr = grp["_event_ns"].to_numpy(dtype=np.int64)
                    is_mono = bool(len(ev_arr) <= 1 or np.all(ev_arr[:-1] <= ev_arr[1:]))
                    t_metrics = {
                        m: grp[m].to_numpy(dtype=float)
                        for m in self.metrics
                        if m in grp.columns
                    }
                    team_index[str(tid)] = {
                        "ready_ns": grp["_ready_ns"].to_numpy(dtype=np.int64),
                        "event_ns": ev_arr,
                        "fids": grp["fixture_id"].astype(str).to_numpy(),
                        "leagues": grp["league_code"].astype(str).to_numpy(),
                        "seasons": grp["season"].astype(str).to_numpy(),
                        "is_home": grp["is_home"].to_numpy(dtype=bool),
                        "goals_for": grp["goals_for"].to_numpy(dtype=float),
                        "goals_against": grp["goals_against"].to_numpy(dtype=float),
                        "points_deduction": (
                            grp["points_deduction"].fillna(0.0).to_numpy(dtype=float)
                            if "points_deduction" in grp.columns
                            else np.zeros(len(grp), dtype=float)
                        ),
                        "metrics": t_metrics,
                        "is_event_monotonic": is_mono,
                    }

        def _prefix_mean(entry: dict[str, Any] | None, m: str, c_ns: int, target_fid: str) -> float:
            if entry is None or m not in entry["csum"]:
                return float("nan")
            end = int(np.searchsorted(entry["ready_ns"], c_ns, side="right"))
            if end == 0:
                return float("nan")
            total = float(entry["csum"][m][end - 1])
            cnt = int(entry["ccnt"][m][end - 1])
            # Hedef mac cutoff oncesinde yanlislikla kayitliysa son birkac satirdan temizle
            tail_lo = max(0, end - 4)
            tail_fids = entry["fids"][tail_lo:end]
            if np.any(tail_fids == target_fid):
                for j in range(tail_lo, end):
                    if entry["fids"][j] == target_fid:
                        val = entry["vals"][m][j]
                        if not np.isnan(val):
                            total -= float(val)
                            cnt -= 1
            return (total / cnt) if cnt > 0 else float("nan")

        rows: list[dict[str, Any]] = []
        fids_list = df["fixture_id"].astype(str).tolist()
        leagues_list = df["league_code"].astype(str).tolist()
        seasons_list = df["season"].astype(str).tolist()
        homes_list = df["home_team_id"].astype(str).tolist()
        aways_list = df["away_team_id"].astype(str).tolist()

        for fid, league, season, home_id, away_id, c_ns in zip(
            fids_list, leagues_list, seasons_list, homes_list, aways_list, cutoff_ns_all
        ):
            feat: dict[str, Any] = {"fixture_id": fid}

            lg_entry = lg_prefix.get((league, season))
            league_priors: dict[str, float] = {}
            for m in self.metrics:
                val = _prefix_mean(lg_entry, m, int(c_ns), fid)
                if np.isnan(val):
                    val = _prefix_mean(global_prefix, m, int(c_ns), fid)
                league_priors[m] = val

            feat["league_season_avg_goals"] = league_priors.get("goals_for", float("nan"))
            draw_r = _prefix_mean(lg_entry, "_is_draw", int(c_ns), fid)
            if np.isnan(draw_r):
                draw_r = _prefix_mean(global_prefix, "_is_draw", int(c_ns), fid)
            feat["league_draw_rate"] = draw_r if np.isfinite(draw_r) else 0.26

            pair_key = (home_id, away_id) if home_id <= away_id else (away_id, home_id)
            h2h_entry = h2h_index.get(pair_key)
            if h2h_entry is None:
                feat["h2h_matches"] = 0
                feat["h2h_home_gd_shrunk"] = 0.0
            else:
                h_rns, h_fids, h_homes, h_gds = h2h_entry
                h_end = int(np.searchsorted(h_rns, int(c_ns), side="right"))
                if h_end == 0:
                    feat["h2h_matches"] = 0
                    feat["h2h_home_gd_shrunk"] = 0.0
                else:
                    gd_sum = 0.0
                    gd_cnt = 0
                    for h_i in range(h_end):
                        if h_fids[h_i] == fid:
                            continue
                        g_diff = h_gds[h_i]
                        if np.isfinite(g_diff):
                            gd_sum += float(g_diff) if h_homes[h_i] == home_id else -float(g_diff)
                            gd_cnt += 1
                    feat["h2h_matches"] = gd_cnt
                    feat["h2h_home_gd_shrunk"] = float(gd_sum / (gd_cnt + self.h2h_prior_strength)) if gd_cnt > 0 else 0.0

            for side, tid in (("home", home_id), ("away", away_id)):
                t_data = team_index.get(tid)
                if t_data is None:
                    end = 0
                else:
                    end = int(np.searchsorted(t_data["ready_ns"], int(c_ns), side="right"))

                if end == 0 or t_data is None:
                    feat[f"{side}_season_played"] = 0
                    feat[f"{side}_season_points"] = 0.0
                    feat[f"{side}_season_ppg"] = float("nan")
                    for m in self.metrics:
                        feat[f"{side}_{m}_ewm"] = float("nan")
                        feat[f"{side}_{m}_shrunk"] = float("nan")
                        feat[f"{side}_{m}_n"] = 0
                        for w in self.windows:
                            feat[f"{side}_{m}_last{w}"] = float("nan")
                        feat[f"{side}_{m}_venue_ewm"] = float("nan")
                    continue

                idx_slice = np.arange(end)
                fids_sub = t_data["fids"][idx_slice]
                if np.any(fids_sub == fid):
                    idx_slice = idx_slice[fids_sub != fid]

                if not t_data["is_event_monotonic"] and len(idx_slice) > 1:
                    idx_slice = idx_slice[np.argsort(t_data["event_ns"][idx_slice], kind="mergesort")]

                if len(idx_slice) == 0:
                    feat[f"{side}_season_played"] = 0
                    feat[f"{side}_season_points"] = 0.0
                    feat[f"{side}_season_ppg"] = float("nan")
                    for m in self.metrics:
                        feat[f"{side}_{m}_ewm"] = float("nan")
                        feat[f"{side}_{m}_shrunk"] = float("nan")
                        feat[f"{side}_{m}_n"] = 0
                        for w in self.windows:
                            feat[f"{side}_{m}_last{w}"] = float("nan")
                        feat[f"{side}_{m}_venue_ewm"] = float("nan")
                    continue

                s_mask = (t_data["leagues"][idx_slice] == league) & (t_data["seasons"][idx_slice] == season)
                played_s = int(np.sum(s_mask))
                if played_s > 0:
                    s_idx = idx_slice[s_mask]
                    gf_s = t_data["goals_for"][s_idx]
                    ga_s = t_data["goals_against"][s_idx]
                    pts_arr = np.where(gf_s > ga_s, 3.0, np.where(gf_s == ga_s, 1.0, 0.0))
                    deductions = float(np.sum(t_data["points_deduction"][s_idx]))
                    pts_total = float(np.sum(pts_arr) - deductions)
                    feat[f"{side}_season_played"] = played_s
                    feat[f"{side}_season_points"] = pts_total
                    feat[f"{side}_season_ppg"] = pts_total / played_s
                else:
                    feat[f"{side}_season_played"] = 0
                    feat[f"{side}_season_points"] = 0.0
                    feat[f"{side}_season_ppg"] = float("nan")

                venue_mask = t_data["is_home"][idx_slice] == (side == "home")
                venue_idx = idx_slice[venue_mask]

                for m in self.metrics:
                    m_arr = t_data["metrics"].get(m)
                    if m_arr is None:
                        vals = np.array([], dtype=float)
                        s_vals = np.array([], dtype=float)
                    else:
                        vals = m_arr[idx_slice]
                        s_vals = m_arr[venue_idx]

                    ewm_val = self._ewm_mean(vals)
                    shrunk_all, n_all = self._shrunk_mean(vals, league_priors[m])
                    feat[f"{side}_{m}_ewm"] = ewm_val
                    feat[f"{side}_{m}_shrunk"] = shrunk_all
                    feat[f"{side}_{m}_n"] = n_all

                    for w in self.windows:
                        tail = vals[-w:]
                        valid_tail = tail[~np.isnan(tail)]
                        feat[f"{side}_{m}_last{w}"] = float(np.mean(valid_tail)) if valid_tail.size > 0 else float("nan")

                    feat[f"{side}_{m}_venue_ewm"] = self._ewm_mean(s_vals)

            # Ev-deplasman farki ve rakibe gore duzeltilmis hucum-savunma etkilesimi
            for m_for, m_ag in (
                ("goals_for", "goals_against"),
                ("xg", "xga"),
                ("npxg", "npxga"),
                ("shots_on_target", "shots_on_target_against"),
            ):
                ha_att = feat.get(f"home_{m_for}_ewm", float("nan"))
                aa_def = feat.get(f"away_{m_ag}_ewm", float("nan"))
                aa_att = feat.get(f"away_{m_for}_ewm", float("nan"))
                ha_def = feat.get(f"home_{m_ag}_ewm", float("nan"))
                feat[f"diff_{m_for}_ewm"] = ha_att - aa_att if np.isfinite(ha_att) and np.isfinite(aa_att) else float("nan")
                feat[f"matchup_home_{m_for}_vs_away_{m_ag}"] = (
                    0.5 * (ha_att + aa_def) if np.isfinite(ha_att) and np.isfinite(aa_def) else float("nan")
                )
                feat[f"matchup_away_{m_for}_vs_home_{m_ag}"] = (
                    0.5 * (aa_att + ha_def) if np.isfinite(aa_att) and np.isfinite(ha_def) else float("nan")
                )

            # Ilk yari / ikinci yari momentumu, sut isabet orani, disiplin (kart/faul) ozellikleri
            for side in ("home", "away"):
                gf_e = feat.get(f"{side}_goals_for_ewm", float("nan"))
                ht_e = feat.get(f"{side}_ht_goals_for_ewm", float("nan"))
                feat[f"{side}_2h_goals_for_ewm"] = gf_e - ht_e if np.isfinite(gf_e) and np.isfinite(ht_e) else float("nan")

                sh_e = feat.get(f"{side}_shots_ewm", float("nan"))
                sot_e = feat.get(f"{side}_shots_on_target_ewm", float("nan"))
                feat[f"{side}_shot_acc_ewm"] = sot_e / max(sh_e, 1.0) if np.isfinite(sh_e) and np.isfinite(sot_e) else float("nan")

                yc_e = feat.get(f"{side}_yellow_cards_ewm", float("nan"))
                rc_e = feat.get(f"{side}_red_cards_ewm", float("nan"))
                feat[f"{side}_cards_ewm"] = (
                    yc_e + 3.0 * (rc_e if np.isfinite(rc_e) else 0.0) if np.isfinite(yc_e) else float("nan")
                )

            def _diff_col(col_suffix: str) -> float:
                hv = feat.get(f"home_{col_suffix}", float("nan"))
                av = feat.get(f"away_{col_suffix}", float("nan"))
                return float(hv - av) if np.isfinite(hv) and np.isfinite(av) else float("nan")

            feat["diff_ht_goals_for_ewm"] = _diff_col("ht_goals_for_ewm")
            feat["diff_2h_goals_for_ewm"] = _diff_col("2h_goals_for_ewm")
            feat["diff_shot_acc_ewm"] = _diff_col("shot_acc_ewm")
            feat["diff_cards_ewm"] = _diff_col("cards_ewm")
            feat["diff_fouls_ewm"] = _diff_col("fouls_ewm")

            rows.append(feat)

        return pd.DataFrame(rows, index=df.index)
