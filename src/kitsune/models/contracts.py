"""Bolum 2.2 sinif esleme sozlesmesi ve olasilik dogrulama yardimcilari."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np
import pandas as pd

from kitsune.config import CLASSES, PROBABILITY_EPS


def validate_and_normalize_probs(
    probs: np.ndarray,
    eps: float = PROBABILITY_EPS,
) -> np.ndarray:
    """Olasilik matrisinin (N, 3) negatif olmamasini ve satir toplaminin 1 olmasini saglar."""
    arr = np.asarray(probs, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != len(CLASSES):
        raise ValueError(f"Beklenen sutun sayisi {len(CLASSES)} (A, D, H), gelen: {arr.shape[1]}")
    if np.any(~np.isfinite(arr)):
        raise ValueError("Tahmin olasiliklari NaN veya sonsuz iceremez.")
    if np.any(arr < -1e-9):
        raise ValueError(f"Tahmin olasiliklari negatif olamaz; min={arr.min()}")

    clipped = np.clip(arr, eps, None)
    row_sums = clipped.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("Satir olasilik toplami sifir veya negatif olamaz.")
    return clipped / row_sums


def align_proba_to_adh(
    raw_proba: np.ndarray,
    model_classes: Sequence[Any],
) -> np.ndarray:
    """Modelin `classes_` alanini okuyup sutunlari kanonik ('A', 'D', 'H') sirasina esler."""
    arr = np.asarray(raw_proba, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    class_list = [str(c).strip() for c in model_classes]
    if arr.shape[1] != len(class_list):
        raise ValueError(
            f"Olasilik sutun sayisi ({arr.shape[1]}) ile classes_ ({len(class_list)}) uyusmuyor."
        )

    aligned = np.zeros((arr.shape[0], len(CLASSES)), dtype=float)
    class_to_idx = {label: idx for idx, label in enumerate(class_list)}
    for out_idx, canonical_label in enumerate(CLASSES):
        if canonical_label in class_to_idx:
            aligned[:, out_idx] = arr[:, class_to_idx[canonical_label]]

    return validate_and_normalize_probs(aligned)


def probs_to_prediction_df(
    probs_adh: np.ndarray,
    index: pd.Index | None = None,
) -> pd.DataFrame:
    """(N, 3) 'A, D, H' matrisini adlandirilmis p_home, p_draw, p_away DataFrame'ine donusturur."""
    norm = validate_and_normalize_probs(probs_adh)
    return pd.DataFrame(
        {
            "p_away": norm[:, 0],
            "p_draw": norm[:, 1],
            "p_home": norm[:, 2],
        },
        index=index,
    )


class BaseMatchModel(ABC):
    """Tum tahmin modellerinin ortak arayuzu; kanonik cikti sirasi daima ('A', 'D', 'H')."""

    classes_: tuple[str, str, str] = CLASSES
    version: str = "base-v1"

    @abstractmethod
    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray) -> "BaseMatchModel":
        raise NotImplementedError

    @abstractmethod
    def predict_proba_adh(self, df: pd.DataFrame) -> np.ndarray:
        """('A', 'D', 'H') sirasinda (N, 3) olasilik matrisi dondurur."""
        raise NotImplementedError

    def predict_named(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adlandirilmis alanlarla (p_home, p_draw, p_away) DataFrame dondurur."""
        probs = self.predict_proba_adh(df)
        return probs_to_prediction_df(probs, index=df.index)
