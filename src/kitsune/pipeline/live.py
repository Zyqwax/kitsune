"""Bolum 8 canli tahmin hatti: T-24h / T-45m kesimi, mükerrer önleme, erteleme ve puanlama."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from kitsune.data.temporal import compute_cutoff, ensure_utc_timestamp, resolve_fixture_state_as_of
from kitsune.models.calibration import TemperatureCalibrator
from kitsune.models.contracts import validate_and_normalize_probs
from kitsune.models.rich_model import FallbackModelRouter


@dataclass
class LivePredictionService:
    """Fikstur kesim aninda tahmin uretir, ertelemeyi surumler ve sonucu puanlar."""

    router: FallbackModelRouter
    calibrator: TemperatureCalibrator | None = None
    feature_version: str = "feat-v1"
    data_manifest: str = "manifest-v1"
    records: list[dict[str, Any]] = field(default_factory=list)

    def _active_key_exists(self, fixture_id: str, horizon: str, cutoff_at_iso: str) -> bool:
        for rec in self.records:
            if (
                not rec["is_superseded"]
                and rec["fixture_id"] == fixture_id
                and rec["horizon"] == horizon
                and rec["cutoff_at"] == cutoff_at_iso
            ):
                return True
        return False

    def _supersede_prior_kickoff(self, fixture_id: str, horizon: str, new_kickoff_iso: str) -> None:
        for rec in self.records:
            if (
                not rec["is_superseded"]
                and rec["fixture_id"] == fixture_id
                and rec["horizon"] == horizon
                and rec["kickoff_utc"] != new_kickoff_iso
            ):
                rec["is_superseded"] = True

    def generate_predictions(
        self,
        fixture_versions_df: pd.DataFrame,
        features_df: pd.DataFrame,
        horizon: str,
        as_of: pd.Timestamp | str | None = None,
    ) -> list[dict[str, Any]]:
        """Belirtilen kesim/ufuk icin aktif fiksturlere tahmin uretir (idempotent & erteleme duyarli)."""
        now_utc = ensure_utc_timestamp(pd.Timestamp.utcnow()) if as_of is None else ensure_utc_timestamp(as_of)
        current_fx = resolve_fixture_state_as_of(fixture_versions_df, as_of=now_utc, mode="live")
        if current_fx.empty or features_df.empty:
            return []

        merged = current_fx.merge(features_df, on="fixture_id", how="inner", suffixes=("", "_feat"))
        routed = self.router.predict_routed(merged)
        probs = routed[["p_away", "p_draw", "p_home"]].to_numpy(dtype=float)
        if self.calibrator is not None:
            probs = self.calibrator.transform(probs, horizons=pd.Series([horizon] * len(merged)))
        probs = validate_and_normalize_probs(probs)

        new_records: list[dict[str, Any]] = []
        for idx, (_, row) in enumerate(merged.iterrows()):
            if pd.isna(row.get("kickoff_utc")):
                # Guvenilir saat yoksa tahmini beklemeye al (bolum 8.2)
                continue
            ko = ensure_utc_timestamp(row["kickoff_utc"])
            exact_t = bool(row.get("has_exact_kickoff_time", True))
            cutoff = compute_cutoff(ko, horizon=horizon, has_exact_kickoff_time=exact_t)
            ko_iso = ko.isoformat().replace("+00:00", "Z")
            cutoff_iso = cutoff.isoformat().replace("+00:00", "Z")
            gen_iso = now_utc.isoformat().replace("+00:00", "Z")
            fid = str(row["fixture_id"])

            # Erteleme/saat degisimi olduysa eski tahmini gecersiz isaretle (gecmisi koru)
            self._supersede_prior_kickoff(fid, horizon=horizon, new_kickoff_iso=ko_iso)
            # Yeniden deneme ayni mac+ufuk+kesim icin mukerrer yayin uretmez
            if self._active_key_exists(fid, horizon=horizon, cutoff_at_iso=cutoff_iso):
                continue

            is_fb = bool(routed.iloc[idx]["is_fallback_core"])
            model_ver = (
                self.router.core_model.version
                if is_fb or self.router.rich_model is None
                else self.router.rich_model.version
            )
            record = {
                "prediction_id": f"pred-{uuid.uuid4().hex[:12]}",
                "fixture_id": fid,
                "league_code": str(row.get("league_code", "")),
                "horizon": horizon,
                "kickoff_utc": ko_iso,
                "cutoff_at": cutoff_iso,
                "generated_at": gen_iso,
                "p_home": round(float(probs[idx, 2]), 6),
                "p_draw": round(float(probs[idx, 1]), 6),
                "p_away": round(float(probs[idx, 0]), 6),
                "lineup_status": str(row.get("lineup_status", "bilinmiyor")),
                "missing_flags": str(routed.iloc[idx]["missing_flags"]),
                "is_fallback_core": is_fb,
                "model_version": model_ver,
                "calibration_version": self.calibrator.version if self.calibrator else "uncalibrated",
                "feature_version": self.feature_version,
                "data_manifest": self.data_manifest,
                "is_superseded": False,
                "scored_result_label": None,
                "scored_version": 0,
            }
            self.records.append(record)
            new_records.append(record)
        return new_records

    def score_results(self, results_df: pd.DataFrame) -> int:
        """Onaylanan normal sure sonuclarini esler; sonradan duzeltilen etiketi surumleyerek gunceller."""
        updated = 0
        if results_df.empty:
            return updated
        label_map = {
            str(r["fixture_id"]): str(r["result_label"])
            for _, r in results_df.dropna(subset=["result_label"]).iterrows()
            if str(r.get("status", "FINISHED")) == "FINISHED"
        }
        for rec in self.records:
            fid = rec["fixture_id"]
            if fid in label_map and rec["scored_result_label"] != label_map[fid]:
                rec["scored_result_label"] = label_map[fid]
                rec["scored_version"] = int(rec["scored_version"]) + 1
                updated += 1
        return updated

    def export_daily_files(self, out_dir: str | Path, date_tag: str) -> tuple[Path, Path]:
        """Gunluk JSON ve CSV teslim dosyalarini yazar (bolum 8.4)."""
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        json_path = root / f"predictions_{date_tag}.json"
        csv_path = root / f"predictions_{date_tag}.csv"
        json_path.write_text(json.dumps(self.records, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(self.records).to_csv(csv_path, index=False)
        return json_path, csv_path
