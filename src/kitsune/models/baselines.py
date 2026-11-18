"""Ilk kiyaslar: sinif frekansi, Elo olasiligi ve beta lojistik regresyonu."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from kitsune.config import CLASSES
from kitsune.data.temporal import ensure_utc_series
from kitsune.models.contracts import BaseMatchModel, align_proba_to_adh, validate_and_normalize_probs


def compute_recency_weights(df: pd.DataFrame, half_life_days: float = 1260.0) -> np.ndarray:
    """Egitim orneklerine yakin tarih agirligi ve Elo soguk-baslangic indirimi uygular."""
    n = len(df)
    if n == 0:
        return np.ones(0, dtype=float)

    weights = np.ones(n, dtype=float)
    if "kickoff_utc" in df.columns and half_life_days > 0:
        ko = ensure_utc_series(df["kickoff_utc"])
        ref = ko.max()
        if pd.notna(ref):
            days_ago = np.clip((ref - ko).dt.total_seconds().to_numpy(dtype=float) / 86400.0, 0.0, None)
            weights = np.where(np.isfinite(days_ago), np.exp(-np.log(2.0) * days_ago / half_life_days), 1.0)

    if "elo_home_matches" in df.columns and "elo_away_matches" in df.columns:
        h_m = pd.to_numeric(df["elo_home_matches"], errors="coerce").fillna(5.0).to_numpy(dtype=float)
        a_m = pd.to_numeric(df["elo_away_matches"], errors="coerce").fillna(5.0).to_numpy(dtype=float)
        cold_start = (h_m < 5.0) | (a_m < 5.0)
        weights = np.where(cold_start, weights * 0.3, weights)

    mean_w = float(np.mean(weights))
    if np.isfinite(mean_w) and mean_w > 0:
        weights = weights / mean_w
    return weights


@dataclass
class ClassFrequencyModel(BaseMatchModel):
    """Lig bazli kismi havuzlanmis sinif frekansi taban modeli."""

    prior_strength: float = 30.0
    version: str = "baseline-class-freq-v1"
    global_probs_: np.ndarray = field(default_factory=lambda: np.array([1 / 3, 1 / 3, 1 / 3]))
    league_probs_: dict[str, np.ndarray] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray) -> "ClassFrequencyModel":
        labels = np.asarray([str(v) for v in y])
        counts = np.array([np.sum(labels == c) for c in CLASSES], dtype=float)
        self.global_probs_ = validate_and_normalize_probs((counts + 1.0) / (counts.sum() + 3.0))[0]

        self.league_probs_ = {}
        if "league_code" in df.columns:
            for lg, idx in df.groupby("league_code", sort=False).groups.items():
                pos = df.index.get_indexer(idx)
                sub_y = labels[pos]
                lg_counts = np.array([np.sum(sub_y == c) for c in CLASSES], dtype=float)
                blended = (lg_counts + self.prior_strength * self.global_probs_) / (
                    lg_counts.sum() + self.prior_strength
                )
                self.league_probs_[str(lg)] = validate_and_normalize_probs(blended)[0]
        return self

    def predict_proba_adh(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        out = np.tile(self.global_probs_, (n, 1))
        if "league_code" in df.columns:
            for i, lg in enumerate(df["league_code"].astype(str)):
                if lg in self.league_probs_:
                    out[i] = self.league_probs_[lg]
        return validate_and_normalize_probs(out)


def elo_draw_prob(elo_diff: float, draw_base: float = 0.28, scale: float = 280.0) -> float:
    """Davidson / |elo_diff| yaklasimiyla Elo farkindan beraberlik olasiligi uretir."""
    if not np.isfinite(elo_diff):
        return float(draw_base)
    return float(np.clip(draw_base * np.exp(-0.5 * (abs(elo_diff) / scale) ** 2), 0.05, 0.45))


@dataclass
class EloProbabilityModel(BaseMatchModel):
    """Elo farki uzerinden kalibre edilmis coklu sinif lojistik taban modeli."""

    c_reg: float = 1.0
    version: str = "baseline-elo-v1"
    _pipeline: Pipeline | None = field(default=None, init=False, repr=False)

    def _extract_x(self, df: pd.DataFrame) -> np.ndarray:
        if "elo_cross_diff" in df.columns:
            diff = pd.to_numeric(df["elo_cross_diff"], errors="coerce").to_numpy(dtype=float)
            if "elo_diff" in df.columns:
                raw_d = pd.to_numeric(df["elo_diff"], errors="coerce").to_numpy(dtype=float)
                diff = np.where(np.isfinite(diff), diff, raw_d)
        elif "elo_diff" in df.columns:
            diff = pd.to_numeric(df["elo_diff"], errors="coerce").to_numpy(dtype=float)
        else:
            raise KeyError("EloProbabilityModel icin 'elo_diff' sutunu gereklidir.")
        abs_diff = np.abs(diff)
        sq_diff = (diff / 400.0) ** 2
        if "league_draw_rate" in df.columns:
            ldr = pd.to_numeric(df["league_draw_rate"], errors="coerce").to_numpy(dtype=float)
            return np.column_stack([diff, abs_diff, sq_diff, ldr])
        return np.column_stack([diff, abs_diff, sq_diff])

    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray) -> "EloProbabilityModel":
        x = self._extract_x(df)
        labels = np.asarray([str(v) for v in y])
        weights = compute_recency_weights(df)
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=self.c_reg, max_iter=1000)),
            ]
        )
        pipe.fit(x, labels, clf__sample_weight=weights)
        self._pipeline = pipe
        return self

    def predict_proba_adh(self, df: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("Model henuz egitilmedi.")
        x = self._extract_x(df)
        raw = self._pipeline.predict_proba(x)
        return align_proba_to_adh(raw, self._pipeline.named_steps["clf"].classes_)


@dataclass
class BetaLogisticModel(BaseMatchModel):
    """Kesim-duyarli Elo ve ustel agirlikli takim formu uzerindeki beta referans lojistik regresyonu."""

    feature_cols: Sequence[str] = (
        "elo_diff",
        "elo_expected_home",
        "home_goals_for_ewm",
        "home_goals_against_ewm",
        "away_goals_for_ewm",
        "away_goals_against_ewm",
        "home_shots_on_target_ewm",
        "away_shots_on_target_ewm",
        "diff_goals_for_ewm",
        "home_goals_for_shrunk",
        "away_goals_for_shrunk",
        "home_goals_against_shrunk",
        "away_goals_against_shrunk",
        "matchup_home_goals_for_vs_away_goals_against",
        "matchup_away_goals_for_vs_home_goals_against",
        "diff_shots_on_target_ewm",
        "diff_rest_hours",
    )
    c_reg: float = 0.5
    version: str = "beta-logistic-v1"
    active_cols_: list[str] = field(default_factory=list, init=False)
    _pipeline: Pipeline | None = field(default=None, init=False, repr=False)

    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray) -> "BetaLogisticModel":
        self.active_cols_ = [c for c in self.feature_cols if c in df.columns and df[c].notna().any()]
        if not self.active_cols_:
            raise ValueError("BetaLogisticModel icin uygun girdi sutunu bulunamadi.")
        x = df[self.active_cols_].to_numpy(dtype=float)
        labels = np.asarray([str(v) for v in y])
        weights = compute_recency_weights(df)
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=self.c_reg, max_iter=1000)),
            ]
        )
        pipe.fit(x, labels, clf__sample_weight=weights)
        self._pipeline = pipe
        return self

    def predict_proba_adh(self, df: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("BetaLogisticModel henuz egitilmedi.")
        x = df[self.active_cols_].to_numpy(dtype=float)
        raw = self._pipeline.predict_proba(x)
        return align_proba_to_adh(raw, self._pipeline.named_steps["clf"].classes_)
