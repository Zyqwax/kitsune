"""Toplam gol beklentisi, Alt/Ust (Over/Under) ve Gol Araligi tahmin modelleri."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from kitsune.data.schema import LineupStatus
from kitsune.models.baselines import compute_recency_weights
from kitsune.models.rich_model import EXPANDED_FEATURE_COLS, LGBMClassifier

OU_LINES: tuple[float, ...] = (0.5, 1.5, 2.5, 3.5, 4.5, 5.5)
POPULAR_OU_LINES: tuple[str, ...] = ("1.5", "2.5", "3.5", "4.5")
TEAM_OU_LINES: tuple[float, ...] = (0.5, 1.5)
POPULAR_TEAM_OU_LINES: tuple[str, ...] = ("0.5", "1.5")

DISJOINT_GOAL_RANGES: tuple[tuple[str, int, int], ...] = (
    ("0-1", 0, 1),
    ("2-3", 2, 3),
    ("4-5", 4, 5),
    ("6+", 6, 10),
)

POPULAR_GOAL_RANGES: tuple[tuple[str, int, int], ...] = (
    ("0-1", 0, 1),
    ("0-2", 0, 2),
    ("1-2", 1, 2),
    ("1-3", 1, 3),
    ("2-3", 2, 3),
    ("2-4", 2, 4),
    ("3-4", 3, 4),
    ("3-5", 3, 5),
    ("3-6", 3, 6),
    ("4-5", 4, 5),
    ("4-6", 4, 6),
    ("6+", 6, 10),
)


def _num_col(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def _build_feature_matrix(df: pd.DataFrame, active_cols: Sequence[str]) -> np.ndarray:
    if not active_cols:
        return np.empty((len(df), 0), dtype=float)
    cols = [_num_col(df, c) for c in active_cols]
    return np.column_stack(cols)


def _build_classifier(
    n_samples: int,
    *,
    use_lightgbm: bool,
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    min_child_samples: int,
    reg_lambda: float,
    random_state: int,
) -> Any:
    if use_lightgbm and LGBMClassifier is not None and n_samples >= 60:
        return LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_child_samples=min_child_samples,
            reg_lambda=reg_lambda,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            verbose=-1,
        )
    if n_samples >= 30:
        return HistGradientBoostingClassifier(
            max_iter=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_leaf=max(5, min(min_child_samples, n_samples // 4)),
            l2_regularization=reg_lambda,
            random_state=random_state,
        )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=500)),
        ]
    )


def _fit_classifier(est: Any, x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> Any:
    if isinstance(est, Pipeline):
        est.fit(x, y, clf__sample_weight=weights)
    else:
        est.fit(x, y, sample_weight=weights)
    return est


def _est_classes(est: Any) -> list[Any]:
    if isinstance(est, Pipeline):
        return list(est.named_steps["clf"].classes_)
    return list(est.classes_)


def _weighted_signal_prior(
    signals: list[tuple[np.ndarray, float]],
    default_val: float,
    n: int,
    min_valid: float = 0.05,
) -> np.ndarray:
    num = np.zeros(n, dtype=float)
    den = np.zeros(n, dtype=float)
    for vals, w in signals:
        ok = np.isfinite(vals) & (vals > min_valid)
        num = np.where(ok, num + w * vals, num)
        den = np.where(ok, den + w, den)
    return np.where(den > 0.0, num / np.maximum(den, 1e-9), float(default_val))


def _effective_elo_diff(df: pd.DataFrame) -> np.ndarray:
    elo_d = _num_col(df, "elo_cross_diff")
    raw_elo = _num_col(df, "elo_diff")
    return np.where(np.isfinite(elo_d), elo_d, raw_elo)


def estimate_prior_total_goals(df: pd.DataFrame, default_total: float = 2.65) -> np.ndarray:
    """Kesim oncesi form, xG, lig ortalamasi ve Elo farkindan beklenen toplam gol onculu uretir."""
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=float)

    m_h = _num_col(df, "matchup_home_goals_for_vs_away_goals_against")
    m_a = _num_col(df, "matchup_away_goals_for_vs_home_goals_against")
    hgf = _num_col(df, "home_goals_for_ewm")
    agf = _num_col(df, "away_goals_for_ewm")
    hga = _num_col(df, "home_goals_against_ewm")
    aga = _num_col(df, "away_goals_against_ewm")
    m_xg_h = _num_col(df, "matchup_home_xg_vs_away_xga")
    m_xg_a = _num_col(df, "matchup_away_xg_vs_home_xga")
    xg_h = _num_col(df, "home_xg_ewm")
    xg_a = _num_col(df, "away_xg_ewm")
    lg_avg = _num_col(df, "league_season_avg_goals")

    signals: list[tuple[np.ndarray, float]] = [
        (m_h + m_a, 0.40),
        (0.5 * ((hgf + agf) + (hga + aga)), 0.25),
        (np.where(np.isfinite(m_xg_h + m_xg_a), m_xg_h + m_xg_a, xg_h + xg_a), 0.25),
        (2.0 * lg_avg, 0.20),
    ]
    prior = _weighted_signal_prior(signals, default_total, n, min_valid=0.2)
    elo_eff = _effective_elo_diff(df)
    elo_boost = np.where(np.isfinite(elo_eff), 0.08 * np.clip(np.abs(elo_eff) / 400.0, 0.0, 2.0), 0.0)
    return np.clip(prior + elo_boost, 0.9, 5.5)


def estimate_prior_team_goals(
    df: pd.DataFrame,
    default_home: float = 1.48,
    default_away: float = 1.17,
) -> tuple[np.ndarray, np.ndarray]:
    """Kesim oncesi ev ve deplasman beklenen gol onculunu ayri ayri uretir."""
    n = len(df)
    if n == 0:
        z = np.empty(0, dtype=float)
        return z, z

    m_h = _num_col(df, "matchup_home_goals_for_vs_away_goals_against")
    m_a = _num_col(df, "matchup_away_goals_for_vs_home_goals_against")
    hgf = _num_col(df, "home_goals_for_ewm")
    agf = _num_col(df, "away_goals_for_ewm")
    hga = _num_col(df, "home_goals_against_ewm")
    aga = _num_col(df, "away_goals_against_ewm")
    h_ven = _num_col(df, "home_goals_for_venue_ewm")
    a_ven = _num_col(df, "away_goals_for_venue_ewm")
    m_xg_h = _num_col(df, "matchup_home_xg_vs_away_xga")
    m_xg_a = _num_col(df, "matchup_away_xg_vs_home_xga")
    xg_h = _num_col(df, "home_xg_ewm")
    xg_a = _num_col(df, "away_xg_ewm")
    lg_avg = _num_col(df, "league_season_avg_goals")

    home_signals = [
        (m_h, 0.35),
        (0.5 * (hgf + aga), 0.25),
        (h_ven, 0.15),
        (np.where(np.isfinite(m_xg_h), m_xg_h, xg_h), 0.25),
        (lg_avg * 1.10, 0.15),
    ]
    away_signals = [
        (m_a, 0.35),
        (0.5 * (agf + hga), 0.25),
        (a_ven, 0.15),
        (np.where(np.isfinite(m_xg_a), m_xg_a, xg_a), 0.25),
        (lg_avg * 0.90, 0.15),
    ]

    prior_h = _weighted_signal_prior(home_signals, default_home, n, min_valid=0.05)
    prior_a = _weighted_signal_prior(away_signals, default_away, n, min_valid=0.05)
    elo_eff = _effective_elo_diff(df)
    h_elo = np.where(np.isfinite(elo_eff), 0.10 * np.clip(elo_eff / 400.0, -1.5, 2.0), 0.0)
    a_elo = np.where(np.isfinite(elo_eff), -0.10 * np.clip(elo_eff / 400.0, -2.0, 1.5), 0.0)
    return np.clip(prior_h + h_elo, 0.35, 3.6), np.clip(prior_a + a_elo, 0.30, 3.2)


def poisson_goal_pmf(lam: np.ndarray, max_goals: int = 10) -> np.ndarray:
    """Toplam gol beklentisi (lambda) icin [0, max_goals] Poisson olasilik kutle dagilimini uretir."""
    lam_arr = np.clip(np.asarray(lam, dtype=float).ravel(), 0.2, 8.0)
    if lam_arr.size == 0:
        return np.empty((0, max_goals + 1), dtype=float)
    goals = np.arange(max_goals + 1, dtype=float)
    log_p = -lam_arr[:, None] + goals[None, :] * np.log(lam_arr)[:, None] - gammaln(goals + 1.0)[None, :]
    pmf = np.clip(np.exp(log_p), 1e-12, None)
    return pmf / pmf.sum(axis=1, keepdims=True)


def _metric_float(m: dict[str, Any], key: str, default: float) -> float:
    val = m.get(key)
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def compute_squad_goal_shift(lineup_data: dict[str, Any] | None) -> float:
    """Mac gunu kadro tamligi, 11 kalitesi ve kaleci gucune gore toplam gol beklentisi kaymasi."""
    if not lineup_data or lineup_data.get("status") == LineupStatus.BILINMIYOR.value:
        return 0.0
    home_m = (lineup_data.get("home") or {}).get("metrics") or {}
    away_m = (lineup_data.get("away") or {}).get("metrics") or {}
    if not home_m or not away_m:
        return 0.0

    comp_sum = _metric_float(home_m, "completeness_delta", 0.0) + _metric_float(away_m, "completeness_delta", 0.0)
    xi_avg = 0.5 * (_metric_float(home_m, "xi_strength", 65.0) + _metric_float(away_m, "xi_strength", 65.0))
    gk_avg = 0.5 * (_metric_float(home_m, "gk_strength", 65.0) + _metric_float(away_m, "gk_strength", 65.0))

    shift = 0.025 * comp_sum + 0.015 * (xi_avg - 65.0) + 0.012 * (65.0 - gk_avg)
    return float(np.clip(shift, -0.45, 0.45))


def compute_squad_team_goal_shifts(lineup_data: dict[str, Any] | None) -> tuple[float, float]:
    """Mac gunu kadro etkisini ev ve deplasman gol beklentisi kaymalarina ayirir."""
    if not lineup_data or lineup_data.get("status") == LineupStatus.BILINMIYOR.value:
        return 0.0, 0.0
    home_m = (lineup_data.get("home") or {}).get("metrics") or {}
    away_m = (lineup_data.get("away") or {}).get("metrics") or {}
    if not home_m or not away_m:
        return 0.0, 0.0

    comp_h = _metric_float(home_m, "completeness_delta", 0.0)
    comp_a = _metric_float(away_m, "completeness_delta", 0.0)
    xi_h = _metric_float(home_m, "xi_strength", 65.0)
    xi_a = _metric_float(away_m, "xi_strength", 65.0)
    gk_h = _metric_float(home_m, "gk_strength", 65.0)
    gk_a = _metric_float(away_m, "gk_strength", 65.0)

    home_shift = float(np.clip(0.025 * comp_h + 0.015 * (xi_h - 65.0) + 0.012 * (65.0 - gk_a), -0.30, 0.30))
    away_shift = float(np.clip(0.025 * comp_a + 0.015 * (xi_a - 65.0) + 0.012 * (65.0 - gk_h), -0.30, 0.30))
    return home_shift, away_shift


def _valid_goal_train_slice(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    train, hg_arr, ag_arr = _valid_team_goal_train_slice(df)
    return train, hg_arr + ag_arr


def _valid_team_goal_train_slice(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if "ft_home_goals" not in df.columns or "ft_away_goals" not in df.columns:
        raise KeyError("Gol modeli egitimi icin 'ft_home_goals' ve 'ft_away_goals' sutunlari gereklidir.")
    hg = pd.to_numeric(df["ft_home_goals"], errors="coerce")
    ag = pd.to_numeric(df["ft_away_goals"], errors="coerce")
    valid_mask = hg.notna() & ag.notna() & (hg >= 0) & (ag >= 0)
    train = df.loc[valid_mask].copy()
    if train.empty:
        raise ValueError("Gol modeli egitimi icin gecerli skorlu mac bulunamadi.")
    return (
        train,
        hg.loc[valid_mask].to_numpy(dtype=int),
        ag.loc[valid_mask].to_numpy(dtype=int),
    )


def _fit_binary_target(
    x_in: np.ndarray,
    y_bin: np.ndarray,
    weights: np.ndarray,
    *,
    use_lightgbm: bool,
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    min_child_samples: int,
    reg_lambda: float,
    random_state: int,
) -> Any:
    if int(np.sum(y_bin == 1)) < 3 or int(np.sum(y_bin == 0)) < 3:
        return None
    est = _build_classifier(
        len(y_bin),
        use_lightgbm=use_lightgbm,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_samples=min_child_samples,
        reg_lambda=reg_lambda,
        random_state=random_state,
    )
    return _fit_classifier(est, x_in, y_bin, weights)


def _predict_binary_prob(
    est: Any,
    x_in: np.ndarray,
    prior_prob: np.ndarray,
    core_anchor_weight: float,
) -> np.ndarray:
    if est is None:
        return prior_prob
    classes = _est_classes(est)
    if 1 not in classes:
        return prior_prob
    p_tree = est.predict_proba(x_in)[:, classes.index(1)]
    w = float(np.clip(core_anchor_weight, 0.0, 1.0))
    return w * prior_prob + (1.0 - w) * p_tree


def _enforce_line_monotonicity(p_over_mat: np.ndarray) -> np.ndarray:
    out = np.clip(p_over_mat.copy(), 0.01, 0.99)
    for j in range(1, out.shape[1]):
        out[:, j] = np.clip(np.minimum(out[:, j], out[:, j - 1] - 1e-3), 0.01, 0.99)
    return out


@dataclass
class OverUnderModel:
    """Poisson toplam gol ankrajli LightGBM/HGB coklu baraj Alt/Ust (Over/Under) modeli."""

    feature_cols: Sequence[str] = EXPANDED_FEATURE_COLS
    use_lightgbm: bool = True
    n_estimators: int = 70
    learning_rate: float = 0.03
    max_depth: int = 3
    min_child_samples: int = 25
    reg_lambda: float = 5.0
    core_anchor_weight: float = 0.45
    random_state: int = 42
    version: str = "kitsune-pulse-v1"

    active_cols_: list[str] = field(default_factory=list, init=False)
    base_total_goals_: float | None = field(default=None, init=False)
    base_home_goals_: float | None = field(default=None, init=False)
    base_away_goals_: float | None = field(default=None, init=False)
    _estimators_: dict[float, Any] = field(default_factory=dict, init=False, repr=False)
    _home_estimators_: dict[float, Any] = field(default_factory=dict, init=False, repr=False)
    _away_estimators_: dict[float, Any] = field(default_factory=dict, init=False, repr=False)

    def _fit_kwargs(self) -> dict[str, Any]:
        return {
            "use_lightgbm": self.use_lightgbm,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
        }

    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "OverUnderModel":
        train, hg, ag = _valid_team_goal_train_slice(df)
        total_goals = hg + ag
        self.active_cols_ = [c for c in self.feature_cols if c in train.columns and train[c].notna().any()]
        self.base_total_goals_ = float(np.clip(np.mean(total_goals), 1.2, 4.5))
        self.base_home_goals_ = float(np.clip(np.mean(hg), 0.6, 2.8))
        self.base_away_goals_ = float(np.clip(np.mean(ag), 0.5, 2.5))

        prior_lam = estimate_prior_total_goals(train, default_total=self.base_total_goals_)
        prior_h, prior_a = estimate_prior_team_goals(
            train, default_home=self.base_home_goals_, default_away=self.base_away_goals_
        )
        pmf = poisson_goal_pmf(prior_lam, max_goals=10)
        pmf_h = poisson_goal_pmf(prior_h, max_goals=8)
        pmf_a = poisson_goal_pmf(prior_a, max_goals=8)
        weights = compute_recency_weights(train)
        x_base = _build_feature_matrix(train, self.active_cols_)
        kw = self._fit_kwargs()

        self._estimators_ = {}
        for line in OU_LINES:
            k_min = int(np.floor(line)) + 1
            p_pois_over = np.clip(pmf[:, k_min:].sum(axis=1), 0.01, 0.99)
            x_line = np.hstack([x_base, prior_lam[:, None], p_pois_over[:, None]])
            self._estimators_[line] = _fit_binary_target(
                x_line, (total_goals > line).astype(int), weights, **kw
            )

        self._home_estimators_ = {}
        self._away_estimators_ = {}
        for line in TEAM_OU_LINES:
            k_min = int(np.floor(line)) + 1
            p_pois_h = np.clip(pmf_h[:, k_min:].sum(axis=1), 0.01, 0.99)
            p_pois_a = np.clip(pmf_a[:, k_min:].sum(axis=1), 0.01, 0.99)
            self._home_estimators_[line] = _fit_binary_target(
                np.hstack([x_base, prior_h[:, None], p_pois_h[:, None]]),
                (hg > line).astype(int),
                weights,
                **kw,
            )
            self._away_estimators_[line] = _fit_binary_target(
                np.hstack([x_base, prior_a[:, None], p_pois_a[:, None]]),
                (ag > line).astype(int),
                weights,
                **kw,
            )
        return self

    def _predict_lines_matrix(
        self,
        lines: tuple[float, ...],
        estimators: dict[float, Any],
        x_base: np.ndarray,
        lam: np.ndarray,
        pmf: np.ndarray,
    ) -> np.ndarray:
        mat = np.empty((len(lam), len(lines)), dtype=float)
        for j, line in enumerate(lines):
            k_min = int(np.floor(line)) + 1
            p_pois_over = np.clip(pmf[:, k_min:].sum(axis=1), 0.01, 0.99)
            x_line = np.hstack([x_base, lam[:, None], p_pois_over[:, None]])
            mat[:, j] = _predict_binary_prob(
                estimators.get(line), x_line, p_pois_over, self.core_anchor_weight
            )
        return _enforce_line_monotonicity(mat)

    @staticmethod
    def _format_team_line(line_str: str, side: str, side_label: str, p_o: float) -> dict[str, Any]:
        p_u = round(1.0 - p_o, 4)
        is_over = p_o >= 0.5
        over_code = f"{side_label} {line_str}Ü"
        under_code = f"{side_label} {line_str}A"
        pick_code = over_code if is_over else under_code
        pick_lbl = f"{side_label} {line_str} {'Üst' if is_over else 'Alt'}"
        pick_p = p_o if is_over else p_u
        return {
            "line": line_str,
            "side": side,
            "side_label": side_label,
            "p_over": p_o,
            "p_under": p_u,
            "odds_over": round(1.0 / max(p_o, 1e-6), 2),
            "odds_under": round(1.0 / max(p_u, 1e-6), 2),
            "over_code": over_code,
            "under_code": under_code,
            "pick": pick_code,
            "pick_label": pick_lbl,
            "pick_prob": pick_p,
            "pick_odds": round(1.0 / max(pick_p, 1e-6), 2),
        }

    def predict_ou(
        self,
        df: pd.DataFrame,
        lineup_data: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if self.base_total_goals_ is None:
            raise RuntimeError("OverUnderModel henuz egitilmedi.")
        if df.empty:
            return []

        goal_shift = compute_squad_goal_shift(lineup_data)
        h_shift, a_shift = compute_squad_team_goal_shifts(lineup_data)
        prior_lam = estimate_prior_total_goals(df, default_total=self.base_total_goals_)
        prior_h, prior_a = estimate_prior_team_goals(
            df,
            default_home=getattr(self, "base_home_goals_", None) or 1.48,
            default_away=getattr(self, "base_away_goals_", None) or 1.17,
        )
        lam = np.clip(prior_lam + goal_shift, 0.8, 5.8)
        lam_h = np.clip(prior_h + h_shift, 0.25, 4.0)
        lam_a = np.clip(prior_a + a_shift, 0.20, 3.6)

        pmf = poisson_goal_pmf(lam, max_goals=10)
        pmf_h = poisson_goal_pmf(lam_h, max_goals=8)
        pmf_a = poisson_goal_pmf(lam_a, max_goals=8)
        x_base = _build_feature_matrix(df, self.active_cols_)

        p_over_mat = self._predict_lines_matrix(OU_LINES, self._estimators_, x_base, lam, pmf)
        p_home_mat = self._predict_lines_matrix(
            TEAM_OU_LINES, getattr(self, "_home_estimators_", {}), x_base, lam_h, pmf_h
        )
        p_away_mat = self._predict_lines_matrix(
            TEAM_OU_LINES, getattr(self, "_away_estimators_", {}), x_base, lam_a, pmf_a
        )

        line_to_idx = {f"{line:.1f}": j for j, line in enumerate(OU_LINES)}
        team_to_idx = {f"{line:.1f}": j for j, line in enumerate(TEAM_OU_LINES)}
        results: list[dict[str, Any]] = []
        for i in range(len(df)):
            lines_dict: dict[str, dict[str, Any]] = {}
            for line_str in POPULAR_OU_LINES:
                j = line_to_idx[line_str]
                p_o = round(float(p_over_mat[i, j]), 4)
                p_u = round(1.0 - p_o, 4)
                is_over = p_o >= 0.5
                pick_code = f"{line_str}Ü" if is_over else f"{line_str}A"
                pick_lbl = f"{line_str} Üst" if is_over else f"{line_str} Alt"
                pick_p = p_o if is_over else p_u
                lines_dict[line_str] = {
                    "line": line_str,
                    "p_over": p_o,
                    "p_under": p_u,
                    "odds_over": round(1.0 / max(p_o, 1e-6), 2),
                    "odds_under": round(1.0 / max(p_u, 1e-6), 2),
                    "over_code": f"{line_str}Ü",
                    "under_code": f"{line_str}A",
                    "pick": pick_code,
                    "pick_label": pick_lbl,
                    "pick_prob": pick_p,
                    "pick_odds": round(1.0 / max(pick_p, 1e-6), 2),
                }

            team_lines = {
                "home": {
                    ls: self._format_team_line(ls, "home", "Ev", round(float(p_home_mat[i, team_to_idx[ls]]), 4))
                    for ls in POPULAR_TEAM_OU_LINES
                },
                "away": {
                    ls: self._format_team_line(ls, "away", "Dep", round(float(p_away_mat[i, team_to_idx[ls]]), 4))
                    for ls in POPULAR_TEAM_OU_LINES
                },
            }

            p25 = lines_dict["2.5"]
            best_cand = max(
                (
                    (lines_dict[ls]["pick_prob"], ls, lines_dict[ls]["pick"], lines_dict[ls]["pick_label"])
                    for ls in ("1.5", "2.5", "3.5")
                ),
                key=lambda item: item[0],
            )
            results.append(
                {
                    "model": "kitsune-pulse-v1",
                    "model_type": "over_under",
                    "predicts": "Maç Toplam (1.5/2.5/3.5/4.5) ve Ev/Deplasman Takım (0.5/1.5) Alt / Üst Olasılıkları",
                    "expected_total_goals": round(float(lam[i]), 2),
                    "expected_home_goals": round(float(lam_h[i]), 2),
                    "expected_away_goals": round(float(lam_a[i]), 2),
                    "squad_goal_shift": round(float(goal_shift), 2),
                    "primary_line": "2.5",
                    "p_over": p25["p_over"],
                    "p_under": p25["p_under"],
                    "odds_over": p25["odds_over"],
                    "odds_under": p25["odds_under"],
                    "pick": p25["pick"],
                    "pick_label": p25["pick_label"],
                    "argmax_pick": p25["pick"],
                    "argmax_label": p25["pick_label"],
                    "balanced_pick": best_cand[2],
                    "balanced_label": f"{best_cand[3]} (%{best_cand[0] * 100:.1f})",
                    "lines": lines_dict,
                    "team_lines": team_lines,
                }
            )
        return results


def _disjoint_band_label(total_goals: int) -> str:
    for name, lo, hi in DISJOINT_GOAL_RANGES:
        if lo <= total_goals <= hi or (name == "6+" and total_goals >= lo):
            return name
    return "6+"


@dataclass
class GoalRangeModel:
    """Poisson gol kutle dagilimi ankrajli ayrık ve esnek gol araligi tahmin modeli."""

    feature_cols: Sequence[str] = EXPANDED_FEATURE_COLS
    use_lightgbm: bool = True
    n_estimators: int = 70
    learning_rate: float = 0.03
    max_depth: int = 3
    min_child_samples: int = 25
    reg_lambda: float = 5.0
    core_anchor_weight: float = 0.45
    random_state: int = 42
    version: str = "kitsune-spectrum-v1"

    active_cols_: list[str] = field(default_factory=list, init=False)
    base_total_goals_: float | None = field(default=None, init=False)
    _estimator_: Any = field(default=None, init=False, repr=False)

    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "GoalRangeModel":
        train, total_goals = _valid_goal_train_slice(df)
        self.active_cols_ = [c for c in self.feature_cols if c in train.columns and train[c].notna().any()]
        self.base_total_goals_ = float(np.clip(np.mean(total_goals), 1.2, 4.5))

        prior_lam = estimate_prior_total_goals(train, default_total=self.base_total_goals_)
        pmf = poisson_goal_pmf(prior_lam, max_goals=10)
        pois_bands = np.column_stack([pmf[:, lo : hi + 1].sum(axis=1) for _, lo, hi in DISJOINT_GOAL_RANGES])

        band_labels = np.array([_disjoint_band_label(int(g)) for g in total_goals])
        unique_bands, counts = np.unique(band_labels, return_counts=True)
        self._estimator_ = None
        if len(unique_bands) >= 2 and len(train) >= 12 and int(np.min(counts)) >= 2:
            x_base = _build_feature_matrix(train, self.active_cols_)
            x_train = np.hstack([x_base, prior_lam[:, None], pois_bands])
            weights = compute_recency_weights(train)
            est = _build_classifier(
                len(train),
                use_lightgbm=self.use_lightgbm,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_child_samples=self.min_child_samples,
                reg_lambda=self.reg_lambda,
                random_state=self.random_state,
            )
            self._estimator_ = _fit_classifier(est, x_train, band_labels, weights)
        return self

    def predict_ranges(
        self,
        df: pd.DataFrame,
        lineup_data: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if self.base_total_goals_ is None:
            raise RuntimeError("GoalRangeModel henuz egitilmedi.")
        if df.empty:
            return []

        goal_shift = compute_squad_goal_shift(lineup_data)
        prior_lam = estimate_prior_total_goals(df, default_total=self.base_total_goals_)
        lam = np.clip(prior_lam + goal_shift, 0.8, 5.8)
        pmf = poisson_goal_pmf(lam, max_goals=10)
        pois_bands = np.column_stack([pmf[:, lo : hi + 1].sum(axis=1) for _, lo, hi in DISJOINT_GOAL_RANGES])

        band_names = [name for name, _, _ in DISJOINT_GOAL_RANGES]
        if self._estimator_ is not None:
            x_base = _build_feature_matrix(df, self.active_cols_)
            x_in = np.hstack([x_base, lam[:, None], pois_bands])
            raw_tree = self._estimator_.predict_proba(x_in)
            classes = _est_classes(self._estimator_)
            tree_bands = np.zeros_like(pois_bands)
            for b_idx, b_name in enumerate(band_names):
                if b_name in classes:
                    tree_bands[:, b_idx] = raw_tree[:, classes.index(b_name)]
            row_sums = tree_bands.sum(axis=1, keepdims=True)
            tree_bands = np.where(row_sums > 0.0, tree_bands / np.maximum(row_sums, 1e-12), pois_bands)
            w = float(np.clip(self.core_anchor_weight, 0.0, 1.0))
            band_probs = w * pois_bands + (1.0 - w) * tree_bands
        else:
            band_probs = pois_bands

        band_probs = np.clip(band_probs, 1e-4, None)
        band_probs /= band_probs.sum(axis=1, keepdims=True)

        # Ayrık bant olasılıklarını Poisson içi göreli ağırlıklarla tam [0..10] dağılımına yay
        adj_pmf = np.zeros_like(pmf)
        for b_idx, (_, lo, hi) in enumerate(DISJOINT_GOAL_RANGES):
            sub_mass = pmf[:, lo : hi + 1].sum(axis=1, keepdims=True)
            rel_w = pmf[:, lo : hi + 1] / np.maximum(sub_mass, 1e-12)
            adj_pmf[:, lo : hi + 1] = band_probs[:, [b_idx]] * rel_w
        adj_pmf /= np.maximum(adj_pmf.sum(axis=1, keepdims=True), 1e-12)

        narrow_keys = ("0-1", "1-2", "2-3", "3-4", "4-5")
        wide_keys = ("0-2", "1-3", "2-4", "3-5", "3-6", "4-6")

        results: list[dict[str, Any]] = []
        for i in range(len(df)):
            disjoint_dict: dict[str, dict[str, Any]] = {}
            for name, lo, hi in DISJOINT_GOAL_RANGES:
                p_r = round(float(adj_pmf[i, lo : hi + 1].sum()), 4)
                disjoint_dict[name] = {
                    "range": name,
                    "label": f"{name} Gol",
                    "prob": p_r,
                    "p_complement": round(1.0 - p_r, 4),
                    "odds": round(1.0 / max(p_r, 1e-6), 2),
                }

            popular_dict: dict[str, dict[str, Any]] = {}
            for name, lo, hi in POPULAR_GOAL_RANGES:
                p_r = round(float(adj_pmf[i, lo : hi + 1].sum()), 4)
                popular_dict[name] = {
                    "range": name,
                    "label": f"{name} Gol",
                    "prob": p_r,
                    "p_complement": round(1.0 - p_r, 4),
                    "odds": round(1.0 / max(p_r, 1e-6), 2),
                }

            exact_goals = {
                "0": round(float(adj_pmf[i, 0]), 4),
                "1": round(float(adj_pmf[i, 1]), 4),
                "2": round(float(adj_pmf[i, 2]), 4),
                "3": round(float(adj_pmf[i, 3]), 4),
                "4": round(float(adj_pmf[i, 4]), 4),
                "5": round(float(adj_pmf[i, 5]), 4),
                "6+": round(float(adj_pmf[i, 6:].sum()), 4),
            }

            best_disjoint = max(disjoint_dict.values(), key=lambda d: d["prob"])
            best_narrow = max((popular_dict[k] for k in narrow_keys), key=lambda d: d["prob"])
            best_wide = max((popular_dict[k] for k in wide_keys), key=lambda d: d["prob"])

            results.append(
                {
                    "model": "kitsune-spectrum-v1",
                    "model_type": "goal_range",
                    "predicts": "Maç Toplam Gol Aralığı (0-1, 1-2, 0-2, 2-3, 2-4, 3-5, 3-6, 4-5, 6+)",
                    "expected_total_goals": round(float(lam[i]), 2),
                    "squad_goal_shift": round(float(goal_shift), 2),
                    "pick": best_disjoint["range"],
                    "pick_label": best_disjoint["label"],
                    "pick_prob": best_disjoint["prob"],
                    "pick_odds": best_disjoint["odds"],
                    "argmax_pick": best_disjoint["range"],
                    "argmax_label": best_disjoint["label"],
                    "balanced_pick": best_wide["range"],
                    "balanced_label": (
                        f"{best_narrow['label']} (%{best_narrow['prob'] * 100:.1f}) · "
                        f"{best_wide['label']} (%{best_wide['prob'] * 100:.1f})"
                    ),
                    "disjoint_ranges": disjoint_dict,
                    "popular_ranges": popular_dict,
                    "exact_goals": exact_goals,
                }
            )
        return results


@dataclass
class BttsModel:
    """Poisson takim gol olasiligi ankrajli Karsilikli Gol (KG Var / KG Yok) modeli."""

    feature_cols: Sequence[str] = EXPANDED_FEATURE_COLS
    use_lightgbm: bool = True
    n_estimators: int = 70
    learning_rate: float = 0.03
    max_depth: int = 3
    min_child_samples: int = 25
    reg_lambda: float = 5.0
    core_anchor_weight: float = 0.45
    random_state: int = 42
    version: str = "kitsune-sync-v1"

    active_cols_: list[str] = field(default_factory=list, init=False)
    base_home_goals_: float | None = field(default=None, init=False)
    base_away_goals_: float | None = field(default=None, init=False)
    _estimator_: Any = field(default=None, init=False, repr=False)
    _home_score_est_: Any = field(default=None, init=False, repr=False)
    _away_score_est_: Any = field(default=None, init=False, repr=False)

    def _fit_kwargs(self) -> dict[str, Any]:
        return {
            "use_lightgbm": self.use_lightgbm,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
        }

    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "BttsModel":
        train, hg, ag = _valid_team_goal_train_slice(df)
        self.active_cols_ = [c for c in self.feature_cols if c in train.columns and train[c].notna().any()]
        self.base_home_goals_ = float(np.clip(np.mean(hg), 0.6, 2.8))
        self.base_away_goals_ = float(np.clip(np.mean(ag), 0.5, 2.5))

        lam_h, lam_a = estimate_prior_team_goals(
            train, default_home=self.base_home_goals_, default_away=self.base_away_goals_
        )
        p_h1 = np.clip(1.0 - np.exp(-lam_h), 0.02, 0.98)
        p_a1 = np.clip(1.0 - np.exp(-lam_a), 0.02, 0.98)
        p_pois_btts = np.clip(p_h1 * p_a1, 0.01, 0.97)

        x_base = _build_feature_matrix(train, self.active_cols_)
        weights = compute_recency_weights(train)
        kw = self._fit_kwargs()

        self._home_score_est_ = _fit_binary_target(
            np.hstack([x_base, lam_h[:, None], p_h1[:, None]]), (hg >= 1).astype(int), weights, **kw
        )
        self._away_score_est_ = _fit_binary_target(
            np.hstack([x_base, lam_a[:, None], p_a1[:, None]]), (ag >= 1).astype(int), weights, **kw
        )
        x_btts = np.hstack([x_base, lam_h[:, None], lam_a[:, None], p_h1[:, None], p_a1[:, None], p_pois_btts[:, None]])
        self._estimator_ = _fit_binary_target(
            x_btts, ((hg >= 1) & (ag >= 1)).astype(int), weights, **kw
        )
        return self

    def predict_btts(
        self,
        df: pd.DataFrame,
        lineup_data: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if self.base_home_goals_ is None or self.base_away_goals_ is None:
            raise RuntimeError("BttsModel henuz egitilmedi.")
        if df.empty:
            return []

        h_shift, a_shift = compute_squad_team_goal_shifts(lineup_data)
        prior_h, prior_a = estimate_prior_team_goals(
            df, default_home=self.base_home_goals_, default_away=self.base_away_goals_
        )
        lam_h = np.clip(prior_h + h_shift, 0.25, 4.0)
        lam_a = np.clip(prior_a + a_shift, 0.20, 3.6)

        p_h1_prior = np.clip(1.0 - np.exp(-lam_h), 0.02, 0.98)
        p_a1_prior = np.clip(1.0 - np.exp(-lam_a), 0.02, 0.98)
        p_pois_btts = np.clip(p_h1_prior * p_a1_prior, 0.01, 0.97)
        x_base = _build_feature_matrix(df, self.active_cols_)

        p_h_raw = np.clip(
            _predict_binary_prob(
                self._home_score_est_,
                np.hstack([x_base, lam_h[:, None], p_h1_prior[:, None]]),
                p_h1_prior,
                self.core_anchor_weight,
            ),
            0.02,
            0.98,
        )
        p_a_raw = np.clip(
            _predict_binary_prob(
                self._away_score_est_,
                np.hstack([x_base, lam_a[:, None], p_a1_prior[:, None]]),
                p_a1_prior,
                self.core_anchor_weight,
            ),
            0.02,
            0.98,
        )
        x_btts = np.hstack(
            [x_base, lam_h[:, None], lam_a[:, None], p_h1_prior[:, None], p_a1_prior[:, None], p_pois_btts[:, None]]
        )
        p_yes_raw = _predict_binary_prob(self._estimator_, x_btts, p_pois_btts, self.core_anchor_weight)

        results: list[dict[str, Any]] = []
        for i in range(len(df)):
            ph = float(p_h_raw[i])
            pa = float(p_a_raw[i])
            lo_b = max(0.01, ph + pa - 0.99)
            hi_b = max(lo_b, min(ph, pa) - 0.005)
            py = float(np.clip(p_yes_raw[i], lo_b, hi_b))

            raw_cells = np.array([py, ph - py, pa - py, 1.0 - ph - pa + py], dtype=float)
            raw_cells = np.clip(raw_cells, 1e-4, None)
            raw_cells /= raw_cells.sum()

            p_both = round(float(raw_cells[0]), 4)
            p_home_only = round(float(raw_cells[1]), 4)
            p_away_only = round(float(raw_cells[2]), 4)
            p_none = round(max(0.0, 1.0 - p_both - p_home_only - p_away_only), 4)

            p_yes = p_both
            p_no = round(1.0 - p_yes, 4)
            p_h_scores = round(p_both + p_home_only, 4)
            p_a_scores = round(p_both + p_away_only, 4)

            is_yes = p_yes >= 0.5
            pick_lbl = "KG Var" if is_yes else "KG Yok"
            pick_code = "KGV" if is_yes else "KGY"
            pick_p = p_yes if is_yes else p_no

            scenarios = {
                "both": {
                    "key": "both",
                    "label": "İki Takım da Atar (KG Var)",
                    "prob": p_both,
                    "odds": round(1.0 / max(p_both, 1e-6), 2),
                },
                "home_only": {
                    "key": "home_only",
                    "label": "Sadece Ev Atar (KG Yok)",
                    "prob": p_home_only,
                    "odds": round(1.0 / max(p_home_only, 1e-6), 2),
                },
                "away_only": {
                    "key": "away_only",
                    "label": "Sadece Dep Atar (KG Yok)",
                    "prob": p_away_only,
                    "odds": round(1.0 / max(p_away_only, 1e-6), 2),
                },
                "none": {
                    "key": "none",
                    "label": "Gol Olmaz 0-0 (KG Yok)",
                    "prob": p_none,
                    "odds": round(1.0 / max(p_none, 1e-6), 2),
                },
            }
            best_sc = max(scenarios.values(), key=lambda s: s["prob"])

            results.append(
                {
                    "model": "kitsune-sync-v1",
                    "model_type": "btts",
                    "predicts": "Karşılıklı Gol (KG Var / KG Yok) ve Takım Gol Senaryoları",
                    "expected_home_goals": round(float(lam_h[i]), 2),
                    "expected_away_goals": round(float(lam_a[i]), 2),
                    "expected_total_goals": round(float(lam_h[i] + lam_a[i]), 2),
                    "squad_goal_shift": round(float(h_shift + a_shift), 2),
                    "p_yes": p_yes,
                    "p_no": p_no,
                    "odds_yes": round(1.0 / max(p_yes, 1e-6), 2),
                    "odds_no": round(1.0 / max(p_no, 1e-6), 2),
                    "p_home_scores": p_h_scores,
                    "p_away_scores": p_a_scores,
                    "odds_home_scores": round(1.0 / max(p_h_scores, 1e-6), 2),
                    "odds_away_scores": round(1.0 / max(p_a_scores, 1e-6), 2),
                    "pick": pick_lbl,
                    "pick_code": pick_code,
                    "pick_label": pick_lbl,
                    "pick_prob": pick_p,
                    "pick_odds": round(1.0 / max(pick_p, 1e-6), 2),
                    "argmax_pick": pick_code,
                    "argmax_label": pick_lbl,
                    "balanced_pick": best_sc["key"],
                    "balanced_label": f"{best_sc['label'].split(' (')[0]} (%{best_sc['prob'] * 100:.1f})",
                    "scenarios": scenarios,
                }
            )
        return results
