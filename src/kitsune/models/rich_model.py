"""Zengin agac modeli, T-24h senaryo ortalamasi, piyasa duzeltme modeli ve cekirdek yedek yonlendiricisi."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from kitsune.config import CLASSES
from kitsune.models.baselines import (
    BetaLogisticModel,
    ClassFrequencyModel,
    EloProbabilityModel,
    compute_recency_weights,
)
from kitsune.models.contracts import BaseMatchModel, align_proba_to_adh, validate_and_normalize_probs

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover - fallback to sklearn HGB if lightgbm wheel missing
    LGBMClassifier = None


CORE_FEATURE_COLS: tuple[str, ...] = (
    "elo_diff",
    "elo_expected_home",
    "home_goals_for_ewm",
    "home_goals_against_ewm",
    "away_goals_for_ewm",
    "away_goals_against_ewm",
    "home_shots_ewm",
    "away_shots_ewm",
    "home_shots_on_target_ewm",
    "away_shots_on_target_ewm",
    "home_season_ppg",
    "away_season_ppg",
    "league_season_avg_goals",
    "diff_goals_for_ewm",
    "diff_shots_on_target_ewm",
    "home_goals_for_shrunk",
    "away_goals_for_shrunk",
    "home_goals_against_shrunk",
    "away_goals_against_shrunk",
    "home_goals_for_venue_ewm",
    "away_goals_for_venue_ewm",
    "matchup_home_goals_for_vs_away_goals_against",
    "matchup_away_goals_for_vs_home_goals_against",
    "matchup_home_shots_on_target_vs_away_shots_on_target_against",
    "matchup_away_shots_on_target_vs_home_shots_on_target_against",
    "home_corners_ewm",
    "away_corners_ewm",
    "diff_rest_hours",
)

EXPANDED_FEATURE_COLS: tuple[str, ...] = CORE_FEATURE_COLS + (
    "elo_cross_diff",
    "league_draw_rate",
    "home_ht_goals_for_ewm",
    "away_ht_goals_for_ewm",
    "diff_ht_goals_for_ewm",
    "home_2h_goals_for_ewm",
    "away_2h_goals_for_ewm",
    "diff_2h_goals_for_ewm",
    "home_shot_acc_ewm",
    "away_shot_acc_ewm",
    "diff_shot_acc_ewm",
    "home_cards_ewm",
    "away_cards_ewm",
    "diff_cards_ewm",
    "diff_fouls_ewm",
    "h2h_matches",
    "h2h_home_gd_shrunk",
)

XG_FEATURE_COLS: tuple[str, ...] = (
    "home_xg_ewm",
    "home_xga_ewm",
    "away_xg_ewm",
    "away_xga_ewm",
    "home_npxg_ewm",
    "away_npxg_ewm",
    "diff_xg_ewm",
    "matchup_home_xg_vs_away_xga",
    "matchup_away_xg_vs_home_xga",
)

SQUAD_FEATURE_COLS: tuple[str, ...] = (
    "home_xi_strength",
    "away_xi_strength",
    "home_bench_strength",
    "away_bench_strength",
    "home_gk_strength",
    "away_gk_strength",
    "home_backbone_continuity",
    "away_backbone_continuity",
    "diff_xi_strength",
)

CONTEXT_FEATURE_COLS: tuple[str, ...] = (
    "home_rest_hours",
    "away_rest_hours",
    "diff_rest_hours",
    "home_matches_14d",
    "away_matches_14d",
    "travel_distance_km",
    "temperature_c",
    "precipitation_mm",
    "wind_kph",
)


@dataclass
class RichTabularModel(BaseMatchModel):
    """Cekirdek model (BetaLogistic) ankrajli ve eksik olcumleri (NaN) koruyan LightGBM/HGB modeli."""

    feature_cols: Sequence[str] = (
        CORE_FEATURE_COLS + XG_FEATURE_COLS + SQUAD_FEATURE_COLS + CONTEXT_FEATURE_COLS
    )
    use_lightgbm: bool = True
    n_estimators: int = 60
    learning_rate: float = 0.03
    max_depth: int = 3
    min_child_samples: int = 30
    reg_lambda: float = 5.0
    core_anchor_weight: float = 0.55
    random_state: int = 42
    version: str = "rich-tabular-v1"

    active_cols_: list[str] = field(default_factory=list, init=False)
    _estimator: Any = field(default=None, init=False, repr=False)
    _core_model: BaseMatchModel | None = field(default=None, init=False, repr=False)

    def _new_core_model(self, df: pd.DataFrame) -> BaseMatchModel:
        if any(c in df.columns and df[c].notna().any() for c in BetaLogisticModel.feature_cols):
            if "elo_diff" in df.columns and "home_goals_for_ewm" in df.columns:
                return BetaLogisticModel()
        if "elo_diff" in df.columns and df["elo_diff"].notna().any():
            return EloProbabilityModel()
        return ClassFrequencyModel()

    def _compute_oof_core_probs(self, df: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
        if len(df) >= 60:
            oof = np.zeros((len(df), len(CLASSES)), dtype=float)
            kf = KFold(n_splits=3, shuffle=False)
            for tr_idx, val_idx in kf.split(df):
                m = self._new_core_model(df.iloc[tr_idx])
                m.fit(df.iloc[tr_idx], labels[tr_idx])
                oof[val_idx] = m.predict_proba_adh(df.iloc[val_idx])
            return validate_and_normalize_probs(oof)
        m = self._new_core_model(df)
        m.fit(df, labels)
        return m.predict_proba_adh(df)

    def _augment_with_core_log_probs(self, df: pd.DataFrame, core_probs: np.ndarray) -> np.ndarray:
        base_x = df[self.active_cols_].to_numpy(dtype=float)
        core_log = np.log(np.clip(validate_and_normalize_probs(core_probs), 1e-6, 1.0))
        return np.hstack([base_x, core_log])

    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray) -> "RichTabularModel":
        self.active_cols_ = [c for c in self.feature_cols if c in df.columns and df[c].notna().any()]
        if not self.active_cols_:
            raise ValueError("RichTabularModel icin uygun girdi sutunu bulunamadi.")

        labels = np.asarray([str(v) for v in y])
        core_oof = self._compute_oof_core_probs(df, labels)
        self._core_model = self._new_core_model(df).fit(df, labels)
        x = self._augment_with_core_log_probs(df, core_oof)

        if self.use_lightgbm and LGBMClassifier is not None:
            est = LGBMClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_child_samples=self.min_child_samples,
                reg_lambda=self.reg_lambda,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=self.random_state,
                verbose=-1,
            )
        else:
            est = HistGradientBoostingClassifier(
                max_iter=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_child_samples,
                l2_regularization=self.reg_lambda,
                random_state=self.random_state,
            )
        weights = compute_recency_weights(df)
        est.fit(x, labels, sample_weight=weights)
        self._estimator = est
        return self

    def predict_proba_adh(self, df: pd.DataFrame) -> np.ndarray:
        if self._estimator is None or self._core_model is None:
            raise RuntimeError("RichTabularModel henuz egitilmedi.")
        x_df = pd.DataFrame(index=df.index)
        for col in self.active_cols_:
            x_df[col] = df[col].to_numpy(dtype=float) if col in df.columns else np.nan
        core_probs = self._core_model.predict_proba_adh(df)
        core_log = np.log(np.clip(core_probs, 1e-6, 1.0))
        x = np.hstack([x_df.to_numpy(dtype=float), core_log])
        raw = self._estimator.predict_proba(x)
        p_tree = align_proba_to_adh(raw, self._estimator.classes_)
        w = float(np.clip(self.core_anchor_weight, 0.0, 1.0))
        return validate_and_normalize_probs(w * core_probs + (1.0 - w) * p_tree)

    def predict_with_lineup_scenarios(
        self,
        base_fixture_df: pd.DataFrame,
        scenarios_df: pd.DataFrame,
    ) -> np.ndarray:
        """T-24h icin olasi 11 senaryolarinin her birini skorlayip agirlikli 1X2 ortalamasi alir."""
        if len(base_fixture_df) != 1:
            raise ValueError("predict_with_lineup_scenarios tek maclik satir bekler.")
        if scenarios_df.empty:
            return self.predict_proba_adh(base_fixture_df)

        expanded = pd.concat([base_fixture_df] * len(scenarios_df), ignore_index=True)
        for col in scenarios_df.columns:
            if col in self.active_cols_:
                expanded[col] = scenarios_df[col].to_numpy()

        weights = scenarios_df["scenario_weight"].to_numpy(dtype=float)
        weights = np.clip(weights, 0.0, None)
        if weights.sum() <= 0:
            weights = np.ones(len(scenarios_df), dtype=float)
        weights = weights / weights.sum()

        scen_probs = self.predict_proba_adh(expanded)
        avg_prob = np.sum(scen_probs * weights[:, None], axis=0, keepdims=True)
        return validate_and_normalize_probs(avg_prob)


@dataclass
class MarketAdjustedModel(BaseMatchModel):
    """Ayni kesimdeki piyasa olasiliklarina futbol ozellikleriyle duzeltme ogrenen ayri aday (bolum 6.3)."""

    feature_cols: Sequence[str] = CORE_FEATURE_COLS + XG_FEATURE_COLS + SQUAD_FEATURE_COLS
    c_reg: float = 0.25
    version: str = "market-adjusted-v1"
    active_cols_: list[str] = field(default_factory=list, init=False)
    _pipe: Pipeline | None = field(default=None, init=False, repr=False)

    def _build_design(self, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        mkt_cols = ["mkt_p_away", "mkt_p_draw", "mkt_p_home"]
        for c in mkt_cols:
            if c not in df.columns:
                raise KeyError(f"MarketAdjustedModel icin '{c}' sutunu zorunludur.")
        mkt = np.clip(df[mkt_cols].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
        mkt_logits = np.log(mkt)
        mkt_logits = mkt_logits - np.mean(mkt_logits, axis=1, keepdims=True)
        x_feat = df[cols].to_numpy(dtype=float) if cols else np.empty((len(df), 0), dtype=float)
        return np.hstack([mkt_logits, x_feat])

    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray) -> "MarketAdjustedModel":
        valid_mask = df[["mkt_p_away", "mkt_p_draw", "mkt_p_home"]].notna().all(axis=1)
        sub = df.loc[valid_mask]
        if sub.empty:
            raise ValueError("MarketAdjustedModel egitimi icin gecerli piyasa oranli mac yok.")
        y_arr = np.asarray([str(v) for v in y])[valid_mask.to_numpy()]
        self.active_cols_ = [c for c in self.feature_cols if c in sub.columns and sub[c].notna().any()]
        x = self._build_design(sub, self.active_cols_)
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=self.c_reg, max_iter=1000)),
            ]
        )
        weights = compute_recency_weights(sub)
        pipe.fit(x, y_arr, clf__sample_weight=weights)
        self._pipe = pipe
        return self

    def predict_proba_adh(self, df: pd.DataFrame) -> np.ndarray:
        if self._pipe is None:
            raise RuntimeError("MarketAdjustedModel henuz egitilmedi.")
        x = self._build_design(df, self.active_cols_)
        raw = self._pipe.predict_proba(x)
        return align_proba_to_adh(raw, self._pipe.named_steps["clf"].classes_)


@dataclass
class FallbackModelRouter:
    """Zengin veri eksikse dogrulanmis cekirdek modele dusen uretim yonlendiricisi."""

    core_model: BaseMatchModel
    rich_model: BaseMatchModel | None = None
    required_rich_cols: Sequence[str] = ("home_xg_ewm", "away_xg_ewm")
    min_required_fraction: float = 1.0
    version: str = "router-v1"

    def predict_routed(self, df: pd.DataFrame) -> pd.DataFrame:
        """Her mac icin ya zengin modeli ya da yedek cekirdek modeli calistirir ve bayraklari yazar."""
        if df.empty:
            return pd.DataFrame(
                columns=["p_away", "p_draw", "p_home", "is_fallback_core", "missing_flags"]
            )

        core_probs = self.core_model.predict_proba_adh(df)
        out_probs = core_probs.copy()
        is_fallback = np.ones(len(df), dtype=bool)
        missing_flags: list[str] = []

        present_req = [c for c in self.required_rich_cols if c in df.columns]
        if self.rich_model is not None and present_req:
            rich_probs = self.rich_model.predict_proba_adh(df)
            req_mat = df[present_req].notna().to_numpy(dtype=float)
            frac = req_mat.mean(axis=1) * (len(present_req) / max(len(self.required_rich_cols), 1))
            use_rich = frac >= self.min_required_fraction
            out_probs[use_rich] = rich_probs[use_rich]
            is_fallback[use_rich] = False
        else:
            use_rich = np.zeros(len(df), dtype=bool)

        for i in range(len(df)):
            missing_cols = [
                c
                for c in self.required_rich_cols
                if c not in df.columns or pd.isna(df.iloc[i][c])
            ]
            missing_flags.append(
                json.dumps(
                    {
                        "fallback_to_core": bool(is_fallback[i]),
                        "missing_rich_cols": missing_cols,
                    }
                )
            )

        norm = validate_and_normalize_probs(out_probs)
        return pd.DataFrame(
            {
                "p_away": norm[:, 0],
                "p_draw": norm[:, 1],
                "p_home": norm[:, 2],
                "is_fallback_core": is_fallback,
                "missing_flags": missing_flags,
            },
            index=df.index,
        )
