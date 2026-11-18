"""Dogal log-loss, A-D-H sirali RPS, Brier, guvenilirlik egrisi ve dilim raporlari."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss as sk_log_loss

from kitsune.config import CLASSES
from kitsune.models.contracts import validate_and_normalize_probs


def _encode_y_onehot(y_true: np.ndarray | pd.Series) -> np.ndarray:
    labels = np.asarray([str(v) for v in y_true])
    unknown = set(labels) - set(CLASSES)
    if unknown:
        raise ValueError(f"Gecersiz sonuc siniflari: {unknown}. Beklenen: {CLASSES}")
    onehot = np.zeros((len(labels), len(CLASSES)), dtype=float)
    for i, c in enumerate(CLASSES):
        onehot[:, i] = (labels == c).astype(float)
    return onehot


def per_match_log_loss(y_true: np.ndarray | pd.Series, probs_adh: np.ndarray) -> np.ndarray:
    """Her mac icin dogal logaritma tabanli log-loss vektoru dondurur."""
    p = validate_and_normalize_probs(probs_adh)
    onehot = _encode_y_onehot(y_true)
    chosen = np.sum(p * onehot, axis=1)
    return -np.log(np.clip(chosen, 1e-12, 1.0))


def compute_log_loss(y_true: np.ndarray | pd.Series, probs_adh: np.ndarray) -> float:
    """Tek sinifli dilimlerde bile labels=['A','D','H'] ile guvenli dogal log-loss."""
    p = validate_and_normalize_probs(probs_adh)
    labels = [str(v) for v in y_true]
    if not labels:
        return float("nan")
    return float(sk_log_loss(labels, p, labels=list(CLASSES)))


def compute_rps(y_true: np.ndarray | pd.Series, probs_adh: np.ndarray) -> float:
    """('A', 'D', 'H') siralamasi ile cok sinifli Ranked Probability Score."""
    p = validate_and_normalize_probs(probs_adh)
    onehot = _encode_y_onehot(y_true)
    cdf_p = np.cumsum(p, axis=1)[:, :-1]
    cdf_y = np.cumsum(onehot, axis=1)[:, :-1]
    return float(np.mean(np.sum((cdf_p - cdf_y) ** 2, axis=1) / (len(CLASSES) - 1)))


def compute_brier_multiclass(y_true: np.ndarray | pd.Series, probs_adh: np.ndarray) -> float:
    """Cok sinifli Brier skoru."""
    p = validate_and_normalize_probs(probs_adh)
    onehot = _encode_y_onehot(y_true)
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def compute_accuracy(y_true: np.ndarray | pd.Series, probs_adh: np.ndarray) -> float:
    """En yuksek olasilikli sinif dogrulugu."""
    p = validate_and_normalize_probs(probs_adh)
    labels = np.asarray([str(v) for v in y_true])
    pred_labels = np.asarray(CLASSES)[np.argmax(p, axis=1)]
    return float(np.mean(pred_labels == labels)) if len(labels) else float("nan")


def reliability_curve_table(
    y_true: np.ndarray | pd.Series,
    probs_adh: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Her sinif ('A', 'D', 'H') icin guvenilirlik egrisi tablosu uretir."""
    p = validate_and_normalize_probs(probs_adh)
    onehot = _encode_y_onehot(y_true)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    n = len(p)

    for c_idx, cls_name in enumerate(CLASSES):
        p_c = p[:, c_idx]
        y_c = onehot[:, c_idx]
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            mask = (p_c >= lo) & (p_c <= hi if b == n_bins - 1 else p_c < hi)
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            mean_pred = float(p_c[mask].mean())
            emp_freq = float(y_c[mask].mean())
            rows.append(
                {
                    "class": cls_name,
                    "bin_lo": float(lo),
                    "bin_hi": float(hi),
                    "count": cnt,
                    "mean_predicted": mean_pred,
                    "empirical_freq": emp_freq,
                    "abs_cal_error": abs(mean_pred - emp_freq),
                    "ece_contrib": (cnt / max(n, 1)) * abs(mean_pred - emp_freq),
                }
            )
    return pd.DataFrame(rows)


def evaluate_predictions(
    df: pd.DataFrame,
    probs_adh: np.ndarray,
    y_col: str = "result_label",
) -> dict[str, Any]:
    """Mac agirlikli, lig ortalamali ve alt dilimlere bolunmus kapsamli degerlendirme ozeti."""
    valid = df[y_col].notna()
    sub = df.loc[valid].copy()
    p = validate_and_normalize_probs(probs_adh)[valid.to_numpy()]
    y = sub[y_col].astype(str).to_numpy()

    if len(sub) == 0:
        return {"n_matches": 0}

    rel = reliability_curve_table(y, p)
    draw_rel = rel[rel["class"] == "D"]
    draw_ece = float(draw_rel["ece_contrib"].sum()) if not draw_rel.empty else 0.0

    summary: dict[str, Any] = {
        "n_matches": int(len(sub)),
        "log_loss": compute_log_loss(y, p),
        "rps": compute_rps(y, p),
        "brier": compute_brier_multiclass(y, p),
        "accuracy": compute_accuracy(y, p),
        "draw_ece": draw_ece,
        "draw_mean_pred": float(p[:, 1].mean()),
        "draw_actual_rate": float(np.mean(y == "D")),
    }

    if "league_code" in sub.columns:
        lg_losses = []
        by_league: dict[str, dict[str, Any]] = {}
        for lg, idx in sub.groupby("league_code", sort=True).groups.items():
            pos = sub.index.get_indexer(idx)
            lg_ll = compute_log_loss(y[pos], p[pos])
            lg_losses.append(lg_ll)
            by_league[str(lg)] = {
                "n_matches": int(len(pos)),
                "log_loss": lg_ll,
                "rps": compute_rps(y[pos], p[pos]),
            }
        summary["macro_league_log_loss"] = float(np.mean(lg_losses))
        summary["by_league"] = by_league

    if "season" in sub.columns:
        by_season: dict[str, dict[str, Any]] = {}
        for szn, idx in sub.groupby("season", sort=True).groups.items():
            pos = sub.index.get_indexer(idx)
            by_season[str(szn)] = {
                "n_matches": int(len(pos)),
                "log_loss": compute_log_loss(y[pos], p[pos]),
                "rps": compute_rps(y[pos], p[pos]),
            }
        summary["by_season"] = by_season

    # Saat bilgisi eksik tarihsel satirlar icin ayri raporlama (bolum 2.3)
    if "has_exact_kickoff_time" in sub.columns:
        exact_mask = sub["has_exact_kickoff_time"].fillna(True).to_numpy(dtype=bool)
        if exact_mask.any():
            summary["log_loss_exact_time"] = compute_log_loss(y[exact_mask], p[exact_mask])
        if (~exact_mask).any():
            summary["log_loss_missing_time_safe_cutoff"] = compute_log_loss(y[~exact_mask], p[~exact_mask])

    # Ozel dilimler (beraberlik, sezon basi, yukselme, eksik kadro)
    slices: dict[str, float] = {}
    draw_mask = y == "D"
    if draw_mask.any():
        slices["draw_only_log_loss"] = compute_log_loss(y[draw_mask], p[draw_mask])
    if "is_season_start" in sub.columns and sub["is_season_start"].fillna(False).any():
        m = sub["is_season_start"].fillna(False).to_numpy(dtype=bool)
        slices["season_start_log_loss"] = compute_log_loss(y[m], p[m])
    if "is_promoted_match" in sub.columns and sub["is_promoted_match"].fillna(False).any():
        m = sub["is_promoted_match"].fillna(False).to_numpy(dtype=bool)
        slices["promoted_team_log_loss"] = compute_log_loss(y[m], p[m])
    if "lineup_status" in sub.columns:
        m = (sub["lineup_status"] != "resmi").to_numpy(dtype=bool)
        if m.any():
            slices["missing_official_lineup_log_loss"] = compute_log_loss(y[m], p[m])
    summary["slices"] = slices
    return summary
