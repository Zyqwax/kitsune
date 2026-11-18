"""Ileri yuruyen test (walk-forward), iki orneklem, katki deneyi (ablation), blok bootstrap ve gecis kapisi."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from kitsune.config import BOOTSTRAP_CI_LEVEL, MIN_LOG_LOSS_IMPROVEMENT, PILOT_LEAGUES
from kitsune.data.temporal import ensure_utc_series
from kitsune.evaluation.metrics import compute_log_loss, evaluate_predictions, per_match_log_loss
from kitsune.models.contracts import BaseMatchModel, validate_and_normalize_probs


def block_bootstrap_ci(
    df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    probs_baseline: np.ndarray,
    probs_candidate: np.ndarray,
    block_size_matches: int = 10,
    n_boot: int = 500,
    ci_level: float = BOOTSTRAP_CI_LEVEL,
    random_state: int = 42,
) -> dict[str, float]:
    """Lig x sezon icinde ardisik mac haftasi bloklarini ornekleyerek log-loss farki %95 GA hesaplar.

    delta = candidate_loss - baseline_loss (negatif deger aday modelin daha iyi oldugunu gosterir).
    """
    ll_base = per_match_log_loss(y_true, probs_baseline)
    ll_cand = per_match_log_loss(y_true, probs_candidate)
    deltas = ll_cand - ll_base
    if len(deltas) == 0:
        return {"mean_delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "improvement": float("nan")}

    work = df.copy().reset_index(drop=True)
    work["_delta"] = deltas
    if "kickoff_utc" in work.columns:
        work = work.sort_values(["league_code", "season", "kickoff_utc"] if "league_code" in work and "season" in work else ["kickoff_utc"])

    blocks: list[np.ndarray] = []
    group_cols = [c for c in ("league_code", "season") if c in work.columns]
    if group_cols:
        for _, grp in work.groupby(group_cols, sort=False):
            vals = grp["_delta"].to_numpy()
            for start in range(0, len(vals), block_size_matches):
                blocks.append(vals[start : start + block_size_matches])
    else:
        vals = work["_delta"].to_numpy()
        for start in range(0, len(vals), block_size_matches):
            blocks.append(vals[start : start + block_size_matches])

    rng = np.random.default_rng(random_state)
    n_blocks = len(blocks)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        picked = rng.integers(0, n_blocks, size=n_blocks)
        sample = np.concatenate([blocks[i] for i in picked])
        boot_means[b] = float(np.mean(sample))

    alpha = 1.0 - ci_level
    mean_delta = float(np.mean(deltas))
    return {
        "mean_delta": mean_delta,
        "improvement": float(-mean_delta),
        "ci_low": float(np.percentile(boot_means, 100.0 * alpha / 2.0)),
        "ci_high": float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0))),
        "n_blocks": int(n_blocks),
    }


def check_promotion_gate(
    df_common: pd.DataFrame,
    y_col: str,
    probs_baseline: np.ndarray,
    probs_candidate: np.ndarray,
    min_improvement: float = MIN_LOG_LOSS_IMPROVEMENT,
    priority_leagues: Sequence[str] = PILOT_LEAGUES,
    n_boot: int = 500,
) -> dict[str, Any]:
    """Bolum 7.6 gecis kuralini denetler: >= 0.003 iyilesme + GA kotulesmeye uzanmamali + oncelikli lig/beraberlik kontrolu."""
    y = df_common[y_col]
    boot = block_bootstrap_ci(
        df_common, y_true=y, probs_baseline=probs_baseline, probs_candidate=probs_candidate, n_boot=n_boot
    )
    base_eval = evaluate_predictions(df_common, probs_baseline, y_col=y_col)
    cand_eval = evaluate_predictions(df_common, probs_candidate, y_col=y_col)

    improvement = boot["improvement"]
    ci_no_regression = boot["ci_high"] < 0.0
    meets_threshold = improvement >= min_improvement

    # Oncelikli ligler ve beraberlik kalibrasyonu denetimi
    priority_regressions: list[str] = []
    if "by_league" in base_eval and "by_league" in cand_eval:
        for lg in priority_leagues:
            if lg in base_eval["by_league"] and lg in cand_eval["by_league"]:
                if cand_eval["by_league"][lg]["log_loss"] > base_eval["by_league"][lg]["log_loss"] + 0.005:
                    priority_regressions.append(lg)

    draw_cal_worse = cand_eval.get("draw_ece", 0.0) > base_eval.get("draw_ece", 0.0) + 0.01

    passed = bool(
        meets_threshold
        and ci_no_regression
        and not priority_regressions
        and not draw_cal_worse
    )
    return {
        "passed": passed,
        "baseline_log_loss": base_eval["log_loss"],
        "candidate_log_loss": cand_eval["log_loss"],
        "improvement": improvement,
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "meets_threshold": bool(meets_threshold),
        "ci_no_regression": bool(ci_no_regression),
        "priority_regressions": priority_regressions,
        "draw_cal_worse": bool(draw_cal_worse),
    }


def evaluate_common_and_full(
    df_all: pd.DataFrame,
    rich_mask: pd.Series | np.ndarray,
    probs_baseline_all: np.ndarray,
    probs_routed_all: np.ndarray,
    y_col: str = "result_label",
) -> dict[str, Any]:
    """Bolum 7.3 iki orneklem degerlendirmesi: ortak zengin set + tum hedef maclar (yedekli)."""
    mask = np.asarray(rich_mask, dtype=bool)
    p_base = validate_and_normalize_probs(probs_baseline_all)
    p_rout = validate_and_normalize_probs(probs_routed_all)

    common_df = df_all.loc[mask]
    common_report = (
        evaluate_predictions(common_df, p_rout[mask], y_col=y_col) if mask.any() else {"n_matches": 0}
    )
    common_gate = (
        check_promotion_gate(common_df, y_col=y_col, probs_baseline=p_base[mask], probs_candidate=p_rout[mask])
        if mask.sum() >= 20
        else {"passed": False, "reason": "Yetersiz ortak mac"}
    )
    full_report = evaluate_predictions(df_all, p_rout, y_col=y_col)
    full_base_report = evaluate_predictions(df_all, p_base, y_col=y_col)

    missing_dist = {}
    if (~mask).any() and "league_code" in df_all.columns:
        missing_dist = df_all.loc[~mask, "league_code"].value_counts().to_dict()

    return {
        "common_sample": {
            "n_matches": int(mask.sum()),
            "coverage_pct": round(100.0 * float(mask.mean()), 2) if len(mask) else 0.0,
            "candidate": common_report,
            "gate": common_gate,
        },
        "full_target_sample": {
            "n_matches": int(len(df_all)),
            "fallback_count": int((~mask).sum()),
            "missing_by_league": missing_dist,
            "baseline": full_base_report,
            "candidate_routed": full_report,
        },
    }


@dataclass
class WalkForwardRunner:
    """Sezon ve tarih bloklarinda sizintisiz train -> cal -> test ileri yuruyen test kosucusu."""

    y_col: str = "result_label"

    def run_season_folds(
        self,
        df: pd.DataFrame,
        model_factory: Callable[[], BaseMatchModel],
        test_seasons: Sequence[str],
        max_history_seasons: int | None = None,
    ) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
        """Her test sezonu icin yalniz onceki sezonlarda egitip ileri zaman tahminleri biriktirir."""
        work = df.sort_values("kickoff_utc").copy()
        work["kickoff_utc"] = ensure_utc_series(work["kickoff_utc"])
        all_seasons = sorted(work["season"].astype(str).unique())

        pred_frames: list[pd.DataFrame] = []
        pred_probs: list[np.ndarray] = []

        for test_szn in test_seasons:
            if test_szn not in all_seasons:
                continue
            idx_s = all_seasons.index(test_szn)
            prior_seasons = all_seasons[:idx_s]
            if not prior_seasons:
                continue
            if max_history_seasons is not None:
                prior_seasons = prior_seasons[-max_history_seasons:]

            train_df = work[work["season"].astype(str).isin(prior_seasons) & work[self.y_col].notna()]
            test_df = work[(work["season"].astype(str) == str(test_szn)) & work[self.y_col].notna()]
            if train_df.empty or test_df.empty:
                continue

            model = model_factory()
            model.fit(train_df, train_df[self.y_col])
            probs = model.predict_proba_adh(test_df)
            pred_frames.append(test_df)
            pred_probs.append(probs)

        if not pred_frames:
            return pd.DataFrame(), np.empty((0, 3)), {"n_matches": 0}

        combined_df = pd.concat(pred_frames, axis=0)
        combined_probs = np.vstack(pred_probs)
        report = evaluate_predictions(combined_df, combined_probs, y_col=self.y_col)
        return combined_df, combined_probs, report

    def run_depth_experiment(
        self,
        df: pd.DataFrame,
        model_factory: Callable[[], BaseMatchModel],
        test_seasons: Sequence[str],
        depths: Sequence[int] = (5, 10, 15, 20),
    ) -> pd.DataFrame:
        """Ayni gelecek test maclarinda 5/10/15/20 sezonluk tarih derinligini kiyaslar (bolum 6.1)."""
        rows: list[dict[str, Any]] = []
        for d in depths:
            _, _, rep = self.run_season_folds(
                df=df, model_factory=model_factory, test_seasons=test_seasons, max_history_seasons=d
            )
            rows.append(
                {
                    "history_seasons": d,
                    "n_matches": rep.get("n_matches", 0),
                    "log_loss": rep.get("log_loss", float("nan")),
                    "rps": rep.get("rps", float("nan")),
                    "brier": rep.get("brier", float("nan")),
                }
            )
        return pd.DataFrame(rows)
