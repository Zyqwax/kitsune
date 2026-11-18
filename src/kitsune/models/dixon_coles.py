"""Dixon-Coles (1997) cift degiskenli Poisson + zaman agirlikli + lig havuzlamali skor modeli."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from kitsune.config import CLASSES
from kitsune.data.temporal import ensure_utc_series
from kitsune.models.contracts import BaseMatchModel, align_proba_to_adh, validate_and_normalize_probs


def _dc_tau_vec(hg: np.ndarray, ag: np.ndarray, lam: np.ndarray, mu: np.ndarray, rho: float) -> np.ndarray:
    """0-0, 1-0, 0-1 ve 1-1 hucreleri icin Dixon-Coles dusuk skor duzeltme carpani."""
    tau = np.ones_like(lam, dtype=float)
    m00 = (hg == 0) & (ag == 0)
    m10 = (hg == 1) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m11 = (hg == 1) & (ag == 1)
    tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
    tau[m10] = 1.0 + mu[m10] * rho
    tau[m01] = 1.0 + lam[m01] * rho
    tau[m11] = 1.0 - rho
    return np.clip(tau, 1e-6, None)


@dataclass
class DixonColesModel(BaseMatchModel):
    """Ligler arasi kismi havuzlamali ve yukselme onculu iceren Dixon-Coles skor modeli."""

    xi: float = 0.0018  # Gunluk zaman bozunma hizi (exp(-xi * days))
    max_train_days: float = 1825.0  # Son ~5 sezon (eski inaktif takimlarin ortalamayi bozmasini onler)
    l2_team: float = 0.05  # Kismi havuzlama duzenlileştirmesi
    l2_team_with_dyn: float = 8.0  # Dinamik Elo/form aktifken takim artiklari icin guclu L2
    l2_league_home: float = 0.2
    l2_dyn: float = 1.0  # Kesim-duyarli dinamik Elo/form katsayilari duzenlilestirmesi
    max_goals: int = 10
    promotion_attack_offset: float = -0.15
    promotion_defense_offset: float = 0.15
    version: str = "dixon-coles-v3"

    teams_: dict[str, int] = field(default_factory=dict, init=False)
    leagues_: dict[str, int] = field(default_factory=dict, init=False)
    attack_: np.ndarray = field(default_factory=lambda: np.array([]), init=False)
    defense_: np.ndarray = field(default_factory=lambda: np.array([]), init=False)
    global_home_adv_: float = field(default=0.25, init=False)
    league_home_offset_: np.ndarray = field(default_factory=lambda: np.array([]), init=False)
    league_goal_offset_: np.ndarray = field(default_factory=lambda: np.array([]), init=False)
    base_rate_: float = field(default=0.1, init=False)
    rho_: float = field(default=0.0, init=False)
    gamma_elo_: float = field(default=0.0, init=False)
    gamma_form_: float = field(default=0.0, init=False)
    team_last_league_: dict[str, str] = field(default_factory=dict, init=False)
    _cal_pipe: Any = field(default=None, init=False, repr=False)

    @staticmethod
    def _extract_dynamic_covariates(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Kesim-duyarli Elo farki ve EWM gol-hizi eslesme sapmalarini cikarir."""
        n = len(df)
        if n == 0:
            z = np.zeros(0, dtype=float)
            return z, z, z

        if "elo_diff" in df.columns:
            raw_elo = pd.to_numeric(df["elo_diff"], errors="coerce").to_numpy(dtype=float) / 400.0
            x_elo = np.where(np.isfinite(raw_elo), np.clip(raw_elo, -3.0, 3.0), 0.0)
        else:
            x_elo = np.zeros(n, dtype=float)

        if {
            "matchup_home_goals_for_vs_away_goals_against",
            "matchup_away_goals_for_vs_home_goals_against",
        }.issubset(df.columns):
            m_h = pd.to_numeric(
                df["matchup_home_goals_for_vs_away_goals_against"], errors="coerce"
            ).to_numpy(dtype=float)
            m_a = pd.to_numeric(
                df["matchup_away_goals_for_vs_home_goals_against"], errors="coerce"
            ).to_numpy(dtype=float)
        elif {
            "home_goals_for_ewm",
            "away_goals_against_ewm",
            "away_goals_for_ewm",
            "home_goals_against_ewm",
        }.issubset(df.columns):
            hgf = pd.to_numeric(df["home_goals_for_ewm"], errors="coerce").to_numpy(dtype=float)
            aga = pd.to_numeric(df["away_goals_against_ewm"], errors="coerce").to_numpy(dtype=float)
            agf = pd.to_numeric(df["away_goals_for_ewm"], errors="coerce").to_numpy(dtype=float)
            hga = pd.to_numeric(df["home_goals_against_ewm"], errors="coerce").to_numpy(dtype=float)
            m_h = 0.5 * (hgf + aga)
            m_a = 0.5 * (agf + hga)
        else:
            z = np.zeros(n, dtype=float)
            return x_elo, z, z

        if "league_season_avg_goals" in df.columns:
            raw_lg = pd.to_numeric(df["league_season_avg_goals"], errors="coerce").to_numpy(dtype=float)
            lg_avg = np.where(np.isfinite(raw_lg) & (raw_lg > 0.1), raw_lg, 1.35)
        else:
            lg_avg = np.full(n, 1.35, dtype=float)

        x_form_h = np.where(np.isfinite(m_h), np.clip(m_h - lg_avg, -1.5, 1.5), 0.0)
        x_form_a = np.where(np.isfinite(m_a), np.clip(m_a - lg_avg, -1.5, 1.5), 0.0)
        return x_elo, x_form_h, x_form_a

    @staticmethod
    def _poisson_tau_loss_and_grad(
        raw_log_lam: np.ndarray,
        raw_log_mu: np.ndarray,
        rho: float,
        hg: np.ndarray,
        ag: np.ndarray,
        lg_fac: np.ndarray,
        weights: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray, float]:
        """Vektorel Poisson + Dixon-Coles tau negatif log-olabilirligi ve log_lam/log_mu/rho gradyanlari."""
        clip_lam = (raw_log_lam >= -4.0) & (raw_log_lam <= 2.5)
        clip_mu = (raw_log_mu >= -4.0) & (raw_log_mu <= 2.5)
        log_lam = np.clip(raw_log_lam, -4.0, 2.5)
        log_mu = np.clip(raw_log_mu, -4.0, 2.5)
        lam = np.exp(log_lam)
        mu = np.exp(log_mu)

        tau = _dc_tau_vec(hg, ag, lam, mu, rho)
        tau_active = tau > 1e-6

        ll = -lam + hg * log_lam - mu + ag * log_mu - lg_fac + np.log(tau)
        data_nll = float(-np.sum(weights * ll))

        m00 = (hg == 0) & (ag == 0)
        m10 = (hg == 1) & (ag == 0)
        m01 = (hg == 0) & (ag == 1)
        m11 = (hg == 1) & (ag == 1)

        d_tau_d_log_lam = np.zeros_like(lam)
        d_tau_d_log_lam[m00] = -lam[m00] * mu[m00] * rho
        d_tau_d_log_lam[m01] = lam[m01] * rho
        d_tau_d_log_lam = np.where(tau_active, d_tau_d_log_lam, 0.0)

        d_tau_d_log_mu = np.zeros_like(mu)
        d_tau_d_log_mu[m00] = -lam[m00] * mu[m00] * rho
        d_tau_d_log_mu[m10] = mu[m10] * rho
        d_tau_d_log_mu = np.where(tau_active, d_tau_d_log_mu, 0.0)

        d_tau_d_rho = np.zeros_like(lam)
        d_tau_d_rho[m00] = -lam[m00] * mu[m00]
        d_tau_d_rho[m10] = mu[m10]
        d_tau_d_rho[m01] = lam[m01]
        d_tau_d_rho[m11] = -1.0
        d_tau_d_rho = np.where(tau_active, d_tau_d_rho, 0.0)

        g_log_lam = weights * (lam - hg - d_tau_d_log_lam / tau) * clip_lam
        g_log_mu = weights * (mu - ag - d_tau_d_log_mu / tau) * clip_mu
        g_rho = float(-np.sum(weights * (d_tau_d_rho / tau)))
        return data_nll, g_log_lam, g_log_mu, g_rho

    @staticmethod
    def _build_cal_features(
        raw_p: np.ndarray,
        x_elo: np.ndarray,
        x_form_h: np.ndarray,
        x_form_a: np.ndarray,
    ) -> np.ndarray:
        """Skor matrisi log-oranlari ve dinamik farklardan 1X2 kalibrasyon matrisi uretir."""
        log_p = np.log(np.clip(raw_p, 1e-6, 1.0))
        return np.column_stack(
            [
                log_p[:, 2] - log_p[:, 0],
                log_p[:, 1] - 0.5 * (log_p[:, 0] + log_p[:, 2]),
                np.abs(log_p[:, 2] - log_p[:, 0]),
                x_elo,
                x_form_h - x_form_a,
            ]
        )

    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "DixonColesModel":
        """Iki asamali dinamik+artik Poisson uyumu ve skor matrisi kalibrasyonu ogrenir."""
        required = {"home_team_id", "away_team_id", "ft_home_goals", "ft_away_goals", "kickoff_utc"}
        missing = required - set(df.columns)
        if missing:
            raise KeyError(f"DixonColesModel egitimi icin eksik sutunlar: {missing}")

        train = df.dropna(subset=["ft_home_goals", "ft_away_goals"]).copy()
        if train.empty:
            raise ValueError("DixonColesModel egitimi icin gecerli skorlu mac bulunamadi.")

        self._cal_pipe = None
        ko = ensure_utc_series(train["kickoff_utc"])
        ref_time = ko.max()
        if self.max_train_days is not None and self.max_train_days > 0:
            recent_mask = (ref_time - ko).dt.total_seconds() / 86400.0 <= self.max_train_days
            if int(recent_mask.sum()) >= 100:
                train = train.loc[recent_mask].copy()
                ko = ko.loc[recent_mask]

        days_ago = np.clip((ref_time - ko).dt.total_seconds().to_numpy(dtype=float) / 86400.0, 0.0, None)
        weights = np.exp(-self.xi * days_ago)

        leagues_series = train["league_code"].astype(str) if "league_code" in train else pd.Series("UNK", index=train.index)
        unique_teams = sorted(set(train["home_team_id"].astype(str)) | set(train["away_team_id"].astype(str)))
        unique_leagues = sorted(set(leagues_series))

        self.teams_ = {t: i for i, t in enumerate(unique_teams)}
        self.leagues_ = {lg: i for i, lg in enumerate(unique_leagues)}

        # Takimlarin son goruldugu lig (yukselme/dusme onculu icin)
        self.team_last_league_ = {}
        for _, r in train.sort_values("kickoff_utc").iterrows():
            lg_val = str(r.get("league_code", "UNK"))
            self.team_last_league_[str(r["home_team_id"])] = lg_val
            self.team_last_league_[str(r["away_team_id"])] = lg_val

        h_idx = np.array([self.teams_[t] for t in train["home_team_id"].astype(str)], dtype=int)
        a_idx = np.array([self.teams_[t] for t in train["away_team_id"].astype(str)], dtype=int)
        l_idx = np.array([self.leagues_[lg] for lg in leagues_series], dtype=int)
        is_neutral = (
            train["is_neutral"].fillna(False).to_numpy(dtype=bool)
            if "is_neutral" in train.columns
            else np.zeros(len(train), dtype=bool)
        )
        hg = train["ft_home_goals"].to_numpy(dtype=int)
        ag = train["ft_away_goals"].to_numpy(dtype=int)
        x_elo, x_form_h, x_form_a = self._extract_dynamic_covariates(train)

        n_t = len(unique_teams)
        n_l = len(unique_leagues)
        lg_fac = gammaln(hg + 1.0) + gammaln(ag + 1.0)
        base_init = float(np.log(max(0.5, 0.5 * (hg.mean() + ag.mean()))))
        has_dyn = bool(np.any(np.abs(x_elo) > 1e-6) or np.any(np.abs(x_form_h) > 1e-6))

        # Asama 1: Dinamik Elo/form ve lig seviyelerini takim sabit etkisiz ogren
        warm_tail: np.ndarray | None = None
        if has_dyn:
            s1_gh = 0
            s1_loff = 1
            s1_lgoal = 1 + n_l
            s1_base = 1 + 2 * n_l
            s1_rho = s1_base + 1
            s1_gelo = s1_base + 2
            s1_gform = s1_base + 3

            x1_0 = np.zeros(2 * n_l + 5, dtype=float)
            x1_0[s1_gh] = 0.25
            x1_0[s1_base] = base_init
            x1_0[s1_rho] = -0.05
            bounds1: list[tuple[float | None, float | None]] = (
                [(-0.5, 1.5)]
                + [(-0.8, 0.8)] * (2 * n_l)
                + [(-1.5, 1.5), (-0.35, 0.35), (-0.5, 2.0), (-1.0, 1.5)]
            )

            def stage1_obj(params: np.ndarray) -> tuple[float, np.ndarray]:
                g_home = params[s1_gh]
                l_off = params[s1_loff:s1_lgoal]
                l_goal = params[s1_lgoal:s1_base]
                base_r = params[s1_base]
                rho = params[s1_rho]
                gamma_elo = params[s1_gelo]
                gamma_form = params[s1_gform]

                home_term = np.where(is_neutral, 0.0, g_home + l_off[l_idx])
                lg_goal_term = l_goal[l_idx]
                raw_log_lam = base_r + lg_goal_term + home_term + gamma_elo * x_elo + gamma_form * x_form_h
                raw_log_mu = base_r + lg_goal_term - gamma_elo * x_elo + gamma_form * x_form_a
                data_nll, g_lam, g_mu, g_rho = self._poisson_tau_loss_and_grad(
                    raw_log_lam, raw_log_mu, rho, hg, ag, lg_fac, weights
                )
                pen = self.l2_league_home * (np.sum(l_off ** 2) + np.sum(l_goal ** 2)) + self.l2_dyn * (
                    gamma_elo ** 2 + gamma_form ** 2
                )
                grad = np.zeros_like(params)
                g_home_eff = np.where(is_neutral, 0.0, g_lam)
                grad[s1_gh] = float(np.sum(g_home_eff))
                np.add.at(grad[s1_loff:s1_lgoal], l_idx, g_home_eff)
                grad[s1_loff:s1_lgoal] += 2.0 * self.l2_league_home * l_off
                np.add.at(grad[s1_lgoal:s1_base], l_idx, g_lam + g_mu)
                grad[s1_lgoal:s1_base] += 2.0 * self.l2_league_home * l_goal
                grad[s1_base] = float(np.sum(g_lam + g_mu))
                grad[s1_rho] = g_rho
                grad[s1_gelo] = float(np.sum((g_lam - g_mu) * x_elo) + 2.0 * self.l2_dyn * gamma_elo)
                grad[s1_gform] = float(np.sum(g_lam * x_form_h + g_mu * x_form_a) + 2.0 * self.l2_dyn * gamma_form)
                return data_nll + float(pen), grad

            res1 = minimize(stage1_obj, x1_0, jac=True, method="L-BFGS-B", bounds=bounds1, options={"maxiter": 150})
            s1_p = res1.x
            gamma_elo_fixed = float(s1_p[s1_gelo])
            gamma_form_fixed = float(s1_p[s1_gform])
            warm_tail = s1_p[: s1_rho + 1]
        else:
            gamma_elo_fixed = 0.0
            gamma_form_fixed = 0.0

        # Asama 2: Sabitlenmis dinamik katkilar ustune guclu duzenlilestirilmis takim artigi ogren
        dyn_lam = gamma_elo_fixed * x_elo + gamma_form_fixed * x_form_h
        dyn_mu = -gamma_elo_fixed * x_elo + gamma_form_fixed * x_form_a
        eff_l2_team = self.l2_team_with_dyn if has_dyn else self.l2_team

        idx_gh = 2 * n_t
        idx_loff = idx_gh + 1
        idx_lgoal = idx_loff + n_l
        idx_base = idx_lgoal + n_l
        idx_rho = idx_base + 1

        x2_0 = np.zeros(2 * n_t + 2 * n_l + 3, dtype=float)
        if warm_tail is not None:
            x2_0[idx_gh:] = warm_tail
        else:
            x2_0[idx_gh] = 0.25
            x2_0[idx_base] = base_init
            x2_0[idx_rho] = -0.05

        bounds2: list[tuple[float | None, float | None]] = (
            [(-2.5, 2.5)] * (2 * n_t)
            + [(-0.5, 1.5)]
            + [(-0.8, 0.8)] * (2 * n_l)
            + [(-1.5, 1.5), (-0.35, 0.35)]
        )

        def stage2_obj(params: np.ndarray) -> tuple[float, np.ndarray]:
            att = params[:n_t]
            defn = params[n_t : 2 * n_t]
            g_home = params[idx_gh]
            l_off = params[idx_loff:idx_lgoal]
            l_goal = params[idx_lgoal:idx_base]
            base_r = params[idx_base]
            rho = params[idx_rho]

            home_term = np.where(is_neutral, 0.0, g_home + l_off[l_idx])
            lg_goal_term = l_goal[l_idx]
            raw_log_lam = base_r + lg_goal_term + att[h_idx] + defn[a_idx] + home_term + dyn_lam
            raw_log_mu = base_r + lg_goal_term + att[a_idx] + defn[h_idx] + dyn_mu

            data_nll, g_lam, g_mu, g_rho = self._poisson_tau_loss_and_grad(
                raw_log_lam, raw_log_mu, rho, hg, ag, lg_fac, weights
            )
            mean_att = float(np.mean(att))
            mean_def = float(np.mean(defn))
            penalty = (
                eff_l2_team * (np.sum(att ** 2) + np.sum(defn ** 2))
                + self.l2_league_home * (np.sum(l_off ** 2) + np.sum(l_goal ** 2))
                + 10.0 * (mean_att ** 2 + mean_def ** 2)
            )
            grad = np.zeros_like(params)
            g_att = grad[:n_t]
            g_def = grad[n_t : 2 * n_t]
            np.add.at(g_att, h_idx, g_lam)
            np.add.at(g_att, a_idx, g_mu)
            g_att += 2.0 * eff_l2_team * att + (20.0 / n_t) * mean_att

            np.add.at(g_def, a_idx, g_lam)
            np.add.at(g_def, h_idx, g_mu)
            g_def += 2.0 * eff_l2_team * defn + (20.0 / n_t) * mean_def

            g_home_eff = np.where(is_neutral, 0.0, g_lam)
            grad[idx_gh] = float(np.sum(g_home_eff))
            np.add.at(grad[idx_loff:idx_lgoal], l_idx, g_home_eff)
            grad[idx_loff:idx_lgoal] += 2.0 * self.l2_league_home * l_off

            np.add.at(grad[idx_lgoal:idx_base], l_idx, g_lam + g_mu)
            grad[idx_lgoal:idx_base] += 2.0 * self.l2_league_home * l_goal

            grad[idx_base] = float(np.sum(g_lam + g_mu))
            grad[idx_rho] = g_rho
            return data_nll + float(penalty), grad

        res2 = minimize(stage2_obj, x2_0, jac=True, method="L-BFGS-B", bounds=bounds2, options={"maxiter": 250})
        p = res2.x
        att = p[:n_t]
        defn = p[n_t : 2 * n_t]
        shift_att = float(np.mean(att))
        shift_def = float(np.mean(defn))
        self.attack_ = att - shift_att
        self.defense_ = defn - shift_def
        self.base_rate_ = float(p[idx_base] + shift_att + shift_def)
        self.global_home_adv_ = float(p[idx_gh])
        self.league_home_offset_ = p[idx_loff:idx_lgoal]
        self.league_goal_offset_ = p[idx_lgoal:idx_base]
        self.rho_ = float(p[idx_rho])
        self.gamma_elo_ = gamma_elo_fixed
        self.gamma_form_ = gamma_form_fixed

        # Asama 3: Skor matrisi 1X2 log-oran kalibrasyonu
        if len(train) >= 60:
            raw_p, _ = self._raw_score_matrix_batch(train, x_elo, x_form_h, x_form_a)
            y_tr = np.where(hg > ag, "H", np.where(hg < ag, "A", "D"))
            if set(y_tr) == set(CLASSES):
                cal_x = self._build_cal_features(raw_p, x_elo, x_form_h, x_form_a)
                w_mean = float(np.mean(weights))
                w_norm = weights / w_mean if w_mean > 0 else weights
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(C=0.5, max_iter=500)),
                    ]
                )
                pipe.fit(cal_x, y_tr, clf__sample_weight=w_norm)
                self._cal_pipe = pipe

        return self

    def _team_params(self, team_id: str, league_code: str) -> tuple[float, float]:
        if team_id not in self.teams_:
            return self.promotion_attack_offset, self.promotion_defense_offset
        idx = self.teams_[team_id]
        att = float(self.attack_[idx])
        defn = float(self.defense_[idx])
        prev_lg = self.team_last_league_.get(team_id, league_code)
        if prev_lg in ("E1", "T2", "D2", "SP2", "I2", "F2") and league_code in ("E0", "T1", "D1", "SP1", "I1", "F1"):
            att += self.promotion_attack_offset
            defn += self.promotion_defense_offset
        elif prev_lg in ("E0", "T1", "D1", "SP1", "I1", "F1") and league_code in ("E1", "T2", "D2", "SP2", "I2", "F2"):
            att -= self.promotion_attack_offset
            defn -= self.promotion_defense_offset
        return att, defn

    def _raw_score_matrix_batch(
        self,
        df: pd.DataFrame,
        x_elo: np.ndarray,
        x_form_h: np.ndarray,
        x_form_a: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Tum satirlar icin vektorel [0, max_goals] cift degiskenli Poisson skor matrisi olasiliklari."""
        n = len(df)
        if n == 0:
            return np.empty((0, 3), dtype=float), np.empty(0, dtype=float)

        h_ids = df["home_team_id"].astype(str).tolist()
        a_ids = df["away_team_id"].astype(str).tolist()
        lgs = df["league_code"].astype(str).tolist() if "league_code" in df.columns else ["UNK"] * n
        neutrals = (
            df["is_neutral"].fillna(False).to_numpy(dtype=bool)
            if "is_neutral" in df.columns
            else np.zeros(n, dtype=bool)
        )

        log_lam = np.empty(n, dtype=float)
        log_mu = np.empty(n, dtype=float)
        has_lgoal = len(self.league_goal_offset_) > 0
        for i, (hid, aid, lg, is_n) in enumerate(zip(h_ids, a_ids, lgs, neutrals)):
            h_att, h_def = self._team_params(hid, lg)
            a_att, a_def = self._team_params(aid, lg)
            lg_idx = self.leagues_.get(lg)
            l_off = float(self.league_home_offset_[lg_idx]) if lg_idx is not None else 0.0
            l_goal = float(self.league_goal_offset_[lg_idx]) if lg_idx is not None and has_lgoal else 0.0
            home_term = 0.0 if is_n else (self.global_home_adv_ + l_off)
            log_lam[i] = (
                self.base_rate_
                + l_goal
                + h_att
                + a_def
                + home_term
                + self.gamma_elo_ * x_elo[i]
                + self.gamma_form_ * x_form_h[i]
            )
            log_mu[i] = (
                self.base_rate_
                + l_goal
                + a_att
                + h_def
                - self.gamma_elo_ * x_elo[i]
                + self.gamma_form_ * x_form_a[i]
            )

        lam = np.exp(np.clip(log_lam, -4.0, 2.5))
        mu = np.exp(np.clip(log_mu, -4.0, 2.5))

        goals = np.arange(self.max_goals + 1, dtype=float)
        dim = len(goals)
        lg_g1 = gammaln(goals + 1.0)
        p_h = np.exp(-lam[:, None] + goals[None, :] * np.log(np.maximum(lam, 1e-9))[:, None] - lg_g1[None, :])
        p_a = np.exp(-mu[:, None] + goals[None, :] * np.log(np.maximum(mu, 1e-9))[:, None] - lg_g1[None, :])
        mat = p_h[:, :, None] * p_a[:, None, :]

        if self.max_goals >= 1:
            mat[:, 0, 0] *= np.maximum(1e-6, 1.0 - lam * mu * self.rho_)
            mat[:, 1, 0] *= np.maximum(1e-6, 1.0 + mu * self.rho_)
            mat[:, 0, 1] *= np.maximum(1e-6, 1.0 + lam * self.rho_)
            mat[:, 1, 1] *= np.maximum(1e-6, 1.0 - self.rho_)

        total_mass = mat.sum(axis=(1, 2))
        tails = np.maximum(0.0, 1.0 - total_mass)
        mat /= np.maximum(total_mass, 1e-12)[:, None, None]

        tril_r, tril_c = np.tril_indices(dim, k=-1)
        triu_r, triu_c = np.triu_indices(dim, k=1)
        diag_idx = np.arange(dim)
        p_home = mat[:, tril_r, tril_c].sum(axis=1)
        p_draw = mat[:, diag_idx, diag_idx].sum(axis=1)
        p_away = mat[:, triu_r, triu_c].sum(axis=1)
        raw_probs = validate_and_normalize_probs(np.column_stack([p_away, p_draw, p_home]))
        return raw_probs, tails

    def predict_proba_and_tail(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """('A', 'D', 'H') olasiliklari ile kesilen skor kuyrugu kutlesini (tail_mass) dondurur."""
        if not self.teams_:
            raise RuntimeError("DixonColesModel henuz egitilmedi.")
        if df.empty:
            return np.empty((0, 3), dtype=float), np.empty(0, dtype=float)

        x_elo, x_form_h, x_form_a = self._extract_dynamic_covariates(df)
        probs, tails = self._raw_score_matrix_batch(df, x_elo, x_form_h, x_form_a)
        if self._cal_pipe is not None:
            cal_x = self._build_cal_features(probs, x_elo, x_form_h, x_form_a)
            cal_probs = align_proba_to_adh(
                self._cal_pipe.predict_proba(cal_x),
                self._cal_pipe.named_steps["clf"].classes_,
            )
            probs = validate_and_normalize_probs(0.80 * cal_probs + 0.20 * probs)
        return probs, tails

    def predict_proba_adh(self, df: pd.DataFrame) -> np.ndarray:
        probs, _ = self.predict_proba_and_tail(df)
        return probs
