"""Ufuk ve kapsama duyarli sicaklik kalibrasyonu ile tamamlayici model birlestirme."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from kitsune.config import CLASSES
from kitsune.models.contracts import validate_and_normalize_probs


def _log_loss_from_probs(probs_adh: np.ndarray, y: np.ndarray) -> float:
    p = validate_and_normalize_probs(probs_adh)
    idx_map = {c: i for i, c in enumerate(CLASSES)}
    target_idx = np.array([idx_map[str(lbl)] for lbl in y], dtype=int)
    chosen = p[np.arange(len(y)), target_idx]
    return float(-np.mean(np.log(chosen)))


@dataclass
class TemperatureCalibrator:
    """Sonraki donem kalibrasyon bolumunde ufuk (ve istege bagli yedek modu) bazinda sicaklik olceklemesi."""

    temperatures_: dict[str, float] = field(default_factory=dict)
    default_temperature_: float = 1.0
    version: str = "temp-cal-v1"

    @staticmethod
    def apply_temperature(probs_adh: np.ndarray, temperature: float) -> np.ndarray:
        p = validate_and_normalize_probs(probs_adh)
        logits = np.log(p) / max(float(temperature), 0.1)
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        return validate_and_normalize_probs(exp_l / np.sum(exp_l, axis=1, keepdims=True))

    def fit(
        self,
        probs_adh: np.ndarray,
        y: np.ndarray | pd.Series,
        horizons: pd.Series | np.ndarray | None = None,
    ) -> "TemperatureCalibrator":
        p = validate_and_normalize_probs(probs_adh)
        y_arr = np.asarray([str(v) for v in y])

        def _fit_one(sub_p: np.ndarray, sub_y: np.ndarray) -> float:
            if len(sub_y) < 10:
                return 1.0
            res = minimize(
                lambda t: _log_loss_from_probs(self.apply_temperature(sub_p, float(t[0])), sub_y),
                x0=np.array([1.0]),
                bounds=[(0.3, 3.0)],
                method="L-BFGS-B",
            )
            return float(res.x[0])

        self.default_temperature_ = _fit_one(p, y_arr)
        self.temperatures_ = {}
        if horizons is not None:
            h_arr = np.asarray([str(h) for h in horizons])
            for h_val in np.unique(h_arr):
                mask = h_arr == h_val
                self.temperatures_[h_val] = _fit_one(p[mask], y_arr[mask])
        return self

    def transform(
        self,
        probs_adh: np.ndarray,
        horizons: pd.Series | np.ndarray | None = None,
    ) -> np.ndarray:
        p = validate_and_normalize_probs(probs_adh)
        if horizons is None or not self.temperatures_:
            return self.apply_temperature(p, self.default_temperature_)

        h_arr = np.asarray([str(h) for h in horizons])
        out = np.zeros_like(p)
        for i, h_val in enumerate(h_arr):
            t = self.temperatures_.get(h_val, self.default_temperature_)
            out[i] = self.apply_temperature(p[i : i + 1], t)[0]
        return validate_and_normalize_probs(out)


@dataclass
class EnsembleBlender:
    """Sonraki donem tahminleri uzerinden basit agirlikli olasilik birlestiricisi."""

    weights_: np.ndarray = field(default_factory=lambda: np.array([1.0]))
    version: str = "ensemble-blend-v1"

    def fit(self, model_probs_list: list[np.ndarray], y: np.ndarray | pd.Series) -> "EnsembleBlender":
        if not model_probs_list:
            raise ValueError("En az bir model olasilik matrisi gereklidir.")
        y_arr = np.asarray([str(v) for v in y])
        m = len(model_probs_list)
        norm_list = [validate_and_normalize_probs(p) for p in model_probs_list]

        def obj(raw_w: np.ndarray) -> float:
            w = np.exp(raw_w - np.max(raw_w))
            w = w / np.sum(w)
            blended = sum(wi * pi for wi, pi in zip(w, norm_list))
            return _log_loss_from_probs(blended, y_arr)

        res = minimize(obj, x0=np.zeros(m, dtype=float), method="BFGS")
        w = np.exp(res.x - np.max(res.x))
        self.weights_ = w / np.sum(w)
        return self

    def transform(self, model_probs_list: list[np.ndarray]) -> np.ndarray:
        if len(model_probs_list) != len(self.weights_):
            raise ValueError("Model sayisi egitilen agirlik sayisi ile uyusmuyor.")
        blended = sum(
            float(w) * validate_and_normalize_probs(p)
            for w, p in zip(self.weights_, model_probs_list)
        )
        return validate_and_normalize_probs(blended)
