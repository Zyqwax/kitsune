"""Kitsune OpenAI uyumlu API sunucusu (/v1/chat/completions, /v1/models, /v1/predict) ve Web UI."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from web.auth_store import AuthAndQuotaStore
from kitsune.config import ALL_LEAGUES, CLASSES
from kitsune.model_names import canonical_model_id
from kitsune.data.ingestion import _canonical_team_id
from kitsune.data.live_feed import ESPN_LEAGUE_SLUGS, LiveFixtureAndSquadFeed, apply_squad_probability_shift
from kitsune.data.schema import LineupStatus
from kitsune.data.temporal import compute_cutoff, ensure_utc_series
from kitsune.features.elo_form import PointInTimeElo, PointInTimeTeamForm
from kitsune.features.elo_resolver import EloAndFormResolver
from kitsune.features.squad_context import ContextAndMarketFeatureBuilder
from kitsune.models.baselines import EloProbabilityModel
from kitsune.models.goals import BttsModel, GoalRangeModel, OverUnderModel
from kitsune.models.rich_model import EXPANDED_FEATURE_COLS, RichTabularModel

AVAILABLE_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "kitsune-rich-v1",
        "icon": "/model-icons/rich.svg",
        "object": "model",
        "owned_by": "kitsune",
        "name": "Kitsune Rich v1",
        "predicts": "Maç Sonucu Olasılıkları (1X2: MS1 Ev / MS0 Beraberlik / MS2 Deplasman)",
        "tagline": "Çok Sinyalli · Maç Günü Kadro Duyarlı 1X2",
        "badge": "Önerilen",
        "version": "v1.4",
        "architecture": "LightGBM + Kadro Elo Kayması",
        "accent": "#E8642C",
        "description": (
            "Ligler arası kalibreli Elo puanlarını, üstel ağırlıklı gol/şut/kart formunu, "
            "ilk yarı ve ikinci yarı ivmesini, kafa kafaya (H2H) geçmişini ve maç günü "
            "ilk 11 + yedek derinliğini birleştiren ana tahmin modeli."
        ),
        "capabilities": [
            "16 Lig + UEFA Kupaları",
            "T-45dk / T-24s Kesim",
            "Resmi & Tahmini Kadro Etkisi",
            "Sızıntısız Point-in-Time",
        ],
    },
    {
        "id": "kitsune-elo-v1",
        "icon": "/model-icons/elo.svg",
        "object": "model",
        "owned_by": "kitsune",
        "name": "Kitsune Elo v1",
        "predicts": "Lig Gücü Kalibreli Maç Sonucu (1X2: MS1 / MS0 / MS2)",
        "tagline": "Hafif · Lig Katsayılı Kalibreli Elo",
        "badge": "Hızlı",
        "version": "v1.2",
        "architecture": "Lojistik Elo + Beraberlik Kalibrasyonu",
        "accent": "#E8642C",
        "description": (
            "Takımların lig gücüne göre düzeltilmiş güncel Elo farkı ve beraberlik eğilimi "
            "üzerinden düşük gecikmeli, yorumlanabilir temel 1X2 olasılıkları üretir."
        ),
        "capabilities": [
            "Lig Katsayılı Elo",
            "Düşük Gecikme",
            "Kadro Düzeltme Uyumlu",
            "Referans Olasılık",
        ],
    },
    {
        "id": "kitsune-pulse-v1",
        "icon": "/model-icons/pulse.svg",
        "object": "model",
        "owned_by": "kitsune",
        "name": "Kitsune Pulse v1",
        "predicts": "Maç Toplam (1.5/2.5/3.5/4.5) ve Ev/Dep Takım (0.5/1.5) Alt / Üst Olasılıkları",
        "tagline": "Maç & Takım Barajları · 2.5Ü / 2.5A · Ev/Dep 0.5 & 1.5 A/Ü",
        "badge": "Alt / Üst",
        "version": "v1.1",
        "architecture": "Poisson Gol Ankrajlı LightGBM + Monoton Baraj Kalibrasyonu",
        "accent": "#E8642C",
        "description": (
            "Maçtaki beklenen toplam ve takım bazlı golü, hücum/savunma formunu, şut temposunu ve maç günü "
            "kadro etkisini birleştirerek 1.5/2.5/3.5/4.5 maç golü ile Ev/Deplasman 0.5 ve 1.5 Alt/Üst "
            "barajları için tutarlı olasılıklar ve adil oranlar üretir."
        ),
        "capabilities": [
            "1.5 / 2.5 / 3.5 / 4.5 Toplam A/Ü",
            "Ev & Dep 0.5 / 1.5 A/Ü",
            "Monoton Olasılık Garantisi",
            "Kadro Gol Etkisi",
        ],
    },
    {
        "id": "kitsune-spectrum-v1",
        "icon": "/model-icons/spectrum.svg",
        "object": "model",
        "owned_by": "kitsune",
        "name": "Kitsune Spectrum v1",
        "predicts": "Toplam Gol Aralığı Olasılıkları (0-1, 1-2, 0-2, 2-3, 2-4, 3-5, 3-6, 4-5, 6+)",
        "tagline": "Toplam Gol Dağılımı · Ayrık & Esnek Gol Aralıkları",
        "badge": "Gol Aralığı",
        "version": "v1.0",
        "architecture": "Çok Sınıflı LightGBM + Poisson Gol Kütle Dağılımı",
        "accent": "#E8642C",
        "description": (
            "Maçın tam gol sayısı dağılımını (0'dan 6+ gole kadar) tahmin ederek hem standart "
            "ayrık gol aralıklarına (0-1, 2-3, 4-5, 6+) hem de popüler esnek gol aralıklarına "
            "(1-2, 0-2, 1-3, 2-4, 3-5, 3-6) olasılık ve adil oran verir."
        ),
        "capabilities": [
            "0-1 / 2-3 / 4-5 / 6+ Ayrık",
            "1-2 / 0-2 / 3-6 Popüler Aralık",
            "Tam Gol Dağılımı (0..6+)",
            "Kadro Gol Etkisi",
        ],
    },
    {
        "id": "kitsune-sync-v1",
        "icon": "/model-icons/sync.svg",
        "object": "model",
        "owned_by": "kitsune",
        "name": "Kitsune Sync v1",
        "predicts": "Karşılıklı Gol Olasılıkları (KG Var / KG Yok) ve 4'lü Takım Gol Senaryoları",
        "tagline": "Karşılıklı Gol · KG Var / KG Yok & Takım Skor Senaryoları",
        "badge": "KG Var / Yok",
        "version": "v1.0",
        "architecture": "Takım Gol Ankrajlı LightGBM + Tutarlı 4 Senaryo Dağılımı",
        "accent": "#E8642C",
        "description": (
            "Ev sahibi ve deplasman takımlarının ayrı ayrı gol atma beklentisini, saha içi gol formunu, "
            "rakip savunma zafiyetlerini ve kaleci/kadro etkisini birleştirerek KG Var / KG Yok olasılıkları, "
            "adil oranlar ve 4'lü skor senaryosu dağılımı üretir."
        ),
        "capabilities": [
            "KG Var / KG Yok Olasılığı",
            "Ev & Dep Gol Atma İhtimali",
            "4'lü Gol Senaryosu Dağılımı",
            "Kadro & Kaleci Etkisi",
        ],
    },
)


def _format_team_label(team_id: str) -> str:
    if ":" not in team_id:
        return team_id
    lg, slug = team_id.split(":", 1)
    pretty = " ".join(w.capitalize() for w in slug.split("_") if w)
    return f"{pretty} ({lg})"


def _safe_float(val: Any) -> float | None:
    try:
        f = float(val)
        return round(f, 4) if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _pick_label(code: str) -> str:
    return {"H": "Ev Sahibi (MS1)", "D": "Beraberlik (MS0)", "A": "Deplasman (MS2)"}.get(code, code)


def _default_auth_db_path(data_dir: Path) -> Path:
    custom = os.environ.get("KITSUNE_DB_PATH", "").strip()
    return Path(custom) if custom else (data_dir / "kitsune_app.sqlite")


@dataclass
class KitsuneAPIService:
    """Egitilmis modelleri ve Elo cozucuyu yonetir; OpenAI ve REST uclarini sunar."""

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    train_from_season: str = "2020/21"
    resolver: EloAndFormResolver | None = None
    rich_model: RichTabularModel | None = None
    elo_model: EloProbabilityModel | None = None
    ou_model: OverUnderModel | None = None
    goal_range_model: GoalRangeModel | None = None
    btts_model: BttsModel | None = None
    live_feed: LiveFixtureAndSquadFeed | None = None
    auth_store: AuthAndQuotaStore | None = None
    teams: list[dict[str, str]] = field(default_factory=list)
    total_matches: int = 0
    _team_counts: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _ready_event: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _init_error: str | None = field(default=None, init=False, repr=False)

    def initialize(self) -> None:
        """Veri deposunu yukler, Elo onbellegini hazirlar ve modelleri yukler/egitir."""
        try:
            self._initialize_impl()
        except Exception as exc:
            self._init_error = str(exc)
            print(f"KitsuneAPIService initialize hatasi: {exc}")
        finally:
            self._ready_event.set()

    def _initialize_impl(self) -> None:
        if self.resolver is None:
            self.resolver = EloAndFormResolver(
                parquet_dir=self.data_dir / "parquet_lake",
                maclar_csv=self.data_dir / "maclar.csv",
                cache_dir=self.data_dir / "raw_cache",
            )
        if self.live_feed is None:
            self.live_feed = LiveFixtureAndSquadFeed(cache_dir=self.data_dir / "raw_cache")
        if self.auth_store is None:
            self.auth_store = AuthAndQuotaStore(db_path=_default_auth_db_path(self.data_dir))
        admin_user = os.environ.get("KITSUNE_ADMIN_USER", "").strip()
        admin_pass = os.environ.get("KITSUNE_ADMIN_PASS", "")
        if admin_user and admin_pass:
            self.auth_store.ensure_user(admin_user, admin_pass, role="admin")
        fx_all, tm_all = self.resolver.ensure_loaded()
        self.total_matches = int(len(fx_all))

        if not tm_all.empty:
            self._team_counts = {
                str(k): int(v) for k, v in tm_all["team_id"].astype(str).value_counts().to_dict().items()
            }
        if not tm_all.empty and not self.teams:
            unique_ids = sorted(tm_all["team_id"].astype(str).unique().tolist())
            self.teams = [
                {
                    "team_id": tid,
                    "league": tid.split(":", 1)[0] if ":" in tid else "",
                    "name": tid.split(":", 1)[-1].replace("_", " "),
                    "label": _format_team_label(tid),
                }
                for tid in unique_ids
            ]

        self.resolver.precompute_latest_elo_state()

        bundle_path = self.artifacts_dir / "serving_models.joblib"
        loaded_train_matches: int | None = None
        if bundle_path.exists():
            bundle = joblib.load(bundle_path)
            if isinstance(bundle, dict):
                if self.rich_model is None and "rich_model" in bundle:
                    self.rich_model = bundle["rich_model"]
                if self.elo_model is None and "elo_model" in bundle:
                    self.elo_model = bundle["elo_model"]
                if self.ou_model is None and "ou_model" in bundle:
                    self.ou_model = bundle["ou_model"]
                if self.goal_range_model is None and "goal_range_model" in bundle:
                    self.goal_range_model = bundle["goal_range_model"]
                if self.btts_model is None and "btts_model" in bundle:
                    self.btts_model = bundle["btts_model"]
                loaded_train_matches = bundle.get("train_matches")

        # Pickled model instances may still carry the former public version IDs.
        for model, model_id in (
            (self.ou_model, "kitsune-pulse-v1"),
            (self.goal_range_model, "kitsune-spectrum-v1"),
            (self.btts_model, "kitsune-sync-v1"),
        ):
            if model is not None:
                model.version = model_id

        if self.ou_model is not None and not hasattr(self.ou_model, "_home_estimators_"):
            self.ou_model = None

        if (
            self.rich_model is not None
            and self.elo_model is not None
            and self.ou_model is not None
            and self.goal_range_model is not None
            and self.btts_model is not None
        ):
            if loaded_train_matches is not None:
                print(f"Modeller yuklendi: {bundle_path} (egitim={loaded_train_matches} mac)")
            self._ready_event.set()
            return

        if fx_all.empty or tm_all.empty:
            raise RuntimeError(f"Egitim verisi bulunamadi: {self.data_dir}")

        print(f"Eksik servis modelleri egitiliyor (season >= {self.train_from_season})...")
        t0 = time.time()
        fin_s = ensure_utc_series(fx_all["match_finished_at"])
        train_fx = fx_all[
            (fx_all["season"].astype(str) >= self.train_from_season)
            & fin_s.notna()
            & fx_all["result_label"].notna()
        ].copy()
        if train_fx.empty:
            train_fx = fx_all[
                fin_s.notna() & fx_all["ft_home_goals"].notna() & fx_all["ft_away_goals"].notna()
            ].copy()
        train_fx["cutoff_at"] = [
            compute_cutoff(k, "T-45m", has_exact_kickoff_time=bool(e))
            for k, e in zip(train_fx["kickoff_utc"], train_fx["has_exact_kickoff_time"])
        ]

        elo_tr = PointInTimeElo().compute_features(train_fx, tm_all, mode="historical")
        form_tr = PointInTimeTeamForm().compute_features(train_fx, tm_all, mode="historical")
        ctx_tr = ContextAndMarketFeatureBuilder().compute_features(train_fx, tm_all, mode="historical")
        train_ds = pd.concat(
            [
                train_fx.reset_index(drop=True),
                elo_tr.drop(columns=["fixture_id"]).reset_index(drop=True),
                form_tr.drop(columns=["fixture_id"]).reset_index(drop=True),
                ctx_tr.drop(columns=["fixture_id"]).reset_index(drop=True),
            ],
            axis=1,
        )

        if self.elo_model is None:
            self.elo_model = EloProbabilityModel().fit(train_ds, train_ds["result_label"])
        if self.rich_model is None:
            self.rich_model = RichTabularModel(
                feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=True, n_estimators=80
            ).fit(train_ds, train_ds["result_label"])
        if self.ou_model is None:
            self.ou_model = OverUnderModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=True).fit(train_ds)
        if self.goal_range_model is None:
            self.goal_range_model = GoalRangeModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=True).fit(train_ds)
        if self.btts_model is None:
            self.btts_model = BttsModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=True).fit(train_ds)

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "rich_model": self.rich_model,
                "elo_model": self.elo_model,
                "ou_model": self.ou_model,
                "goal_range_model": self.goal_range_model,
                "btts_model": self.btts_model,
                "train_from_season": self.train_from_season,
                "train_matches": len(train_ds),
            },
            bundle_path,
        )
        print(f"Modeller egitildi ve kaydedildi ({len(train_ds)} mac, {time.time() - t0:.1f} sn) -> {bundle_path}")
        self._ready_event.set()

    def _model_output(self, probs_adh: np.ndarray, draw_margin: float) -> dict[str, Any]:
        raw_pa, raw_pd, raw_ph = float(probs_adh[0]), float(probs_adh[1]), float(probs_adh[2])
        argmax_pick = CLASSES[int(np.argmax(probs_adh))]
        dm = max(0.0, min(float(draw_margin), 0.50))
        w_a = raw_pa
        w_d = raw_pd * float(np.exp(dm * 3.5))
        w_h = raw_ph
        total = max(w_a + w_d + w_h, 1e-12)
        pa, pd_, ph = w_a / total, w_d / total, w_h / total
        balanced_pick = (
            "D"
            if (pd_ >= max(ph, pa) - dm or (abs(ph - pa) <= dm and pd_ >= 0.22))
            else CLASSES[int(np.argmax([pa, pd_, ph]))]
        )
        return {
            "model_type": "1x2",
            "predicts": "Maç Sonucu Olasılıkları (1X2: MS1 / MS0 / MS2)",
            "p_home": round(ph, 4),
            "p_draw": round(pd_, 4),
            "p_away": round(pa, 4),
            "raw_p_home": round(raw_ph, 4),
            "raw_p_draw": round(raw_pd, 4),
            "raw_p_away": round(raw_pa, 4),
            "draw_margin": round(dm, 4),
            "odds_ms1": round(1.0 / max(ph, 1e-6), 2),
            "odds_ms0": round(1.0 / max(pd_, 1e-6), 2),
            "odds_ms2": round(1.0 / max(pa, 1e-6), 2),
            "argmax_pick": argmax_pick,
            "argmax_label": _pick_label(argmax_pick),
            "balanced_pick": balanced_pick,
            "balanced_label": _pick_label(balanced_pick),
        }

    def _resolve_display_team_id(self, name: str, league_code: str) -> str:
        """Dis kaynak veya kullanici takim adini veritabanindaki kanonik team_id'ye cozer."""
        raw = str(name or "").strip()
        if not raw or self.resolver is None:
            return raw
        if ":" in raw:
            return raw
        _, tm_all = self.resolver.ensure_loaded()
        cand = self.resolver._resolve_team_id(raw, league_code, tm_all)
        if self._team_counts.get(cand, 0) > 0:
            return cand

        slug = cand.split(":", 1)[-1]
        tokens = [t for t in slug.split("_") if t and t not in {"fc", "afc", "cf", "sk", "fk", "jk", "sc", "ac", "sv", "bk", "city", "town", "united", "albion", "hotspur", "wanderers"}]
        short_slug = "_".join(tokens) if tokens else slug
        if short_slug != slug:
            cand2 = self.resolver._resolve_team_id(short_slug.replace("_", " "), league_code, tm_all)
            if self._team_counts.get(cand2, 0) > 0:
                return cand2

        matches = []
        for t in self.teams:
            ts = t["team_id"].split(":", 1)[-1]
            if ts == short_slug or (len(short_slug) >= 4 and (short_slug in ts or ts in slug)):
                same_lg = 1 if t["league"] == league_code else 0
                matches.append((same_lg, self._team_counts.get(t["team_id"], 0), t["team_id"]))
        if matches:
            matches.sort(reverse=True)
            return matches[0][2]
        return cand

    def get_upcoming_fixtures(
        self,
        league_code: str = "ALL",
        query: str = "",
        days: int = 14,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Gelecek fiksturleri cekip kanonik Kitsune takim kimlikleriyle esler."""
        if self.live_feed is None:
            self.live_feed = LiveFixtureAndSquadFeed(cache_dir=self.data_dir / "raw_cache")
        fixtures = self.live_feed.list_upcoming_fixtures(
            league_code=league_code, query=query, days=days, limit=limit
        )
        for fx in fixtures:
            fx["home_team_id"] = self._resolve_display_team_id(fx["home_name"], fx["league_code"])
            fx["away_team_id"] = self._resolve_display_team_id(fx["away_name"], fx["league_code"])
        return fixtures

    def get_fixture_lineup(self, **kwargs: Any) -> dict[str, Any]:
        """Secili mac icin resmi veya tahmini kadro bilgisini dondurur."""
        if self.live_feed is None:
            self.live_feed = LiveFixtureAndSquadFeed(cache_dir=self.data_dir / "raw_cache")
        return self.live_feed.get_match_lineup(**kwargs)

    def predict_fixture(
        self,
        home: str,
        away: str,
        kickoff_utc: str | None = None,
        league_code: str = "UEFA",
        horizon: str = "T-45m",
        draw_margin: float = 0.05,
        allow_fetch: bool = True,
        event_id: str | None = None,
        espn_league_slug: str | None = None,
        home_espn_id: str | None = None,
        away_espn_id: str | None = None,
        include_lineup: bool = True,
        custom_lineup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Tek mac icin olasilik, adil oran, Elo, form ve mac gunu kadro ozelliklerini dondurur."""
        if not self._ready_event.is_set():
            self._ready_event.wait(timeout=60.0)
        if self._init_error:
            raise RuntimeError(f"Sunucu baslatma hatasi: {self._init_error}")
        if (
            self.resolver is None
            or self.rich_model is None
            or self.elo_model is None
            or self.ou_model is None
            or self.goal_range_model is None
            or self.btts_model is None
        ):
            raise RuntimeError("KitsuneAPIService henuz baslatilmadi (initialize() cagrilmali).")

        if not kickoff_utc:
            ko_ts = (pd.Timestamp.now("UTC") + pd.Timedelta(hours=24)).replace(microsecond=0)
            ko_str = ko_ts.isoformat()
        else:
            ko_str = str(kickoff_utc).strip()

        home_resolved = self._resolve_display_team_id(home, league_code)
        away_resolved = self._resolve_display_team_id(away, league_code)

        with self._lock:
            target_df, meta = self.resolver.resolve_match(
                home_team=home_resolved,
                away_team=away_resolved,
                kickoff_utc=ko_str,
                league_code=league_code,
                horizon=horizon,
                allow_fetch=allow_fetch,
            )
            p_rich_base = self.rich_model.predict_proba_adh(target_df)[0]
            p_elo_base = self.elo_model.predict_proba_adh(target_df)[0]

        lineup_data: dict[str, Any] | None = None
        if include_lineup and self.live_feed is not None and (allow_fetch or custom_lineup is not None):
            lineup_data = self.live_feed.get_match_lineup(
                event_id=event_id,
                espn_league_slug=espn_league_slug,
                league_code=league_code,
                home_espn_id=home_espn_id,
                away_espn_id=away_espn_id,
                home_name=home,
                away_name=away,
                custom_lineup=custom_lineup,
            )

        p_rich, squad_meta = apply_squad_probability_shift(p_rich_base, lineup_data)
        p_elo, _ = apply_squad_probability_shift(p_elo_base, lineup_data)

        rich_out = self._model_output(p_rich, draw_margin=draw_margin)
        elo_out = self._model_output(p_elo, draw_margin=draw_margin)
        for out_dict, base_arr in ((rich_out, p_rich_base), (elo_out, p_elo_base)):
            out_dict["base_p_away"] = round(float(base_arr[0]), 4)
            out_dict["base_p_draw"] = round(float(base_arr[1]), 4)
            out_dict["base_p_home"] = round(float(base_arr[2]), 4)
            out_dict["squad_elo_shift"] = squad_meta["net_elo_shift"]

        ou_out = self.ou_model.predict_ou(target_df, lineup_data=lineup_data)[0]
        gr_out = self.goal_range_model.predict_ranges(target_df, lineup_data=lineup_data)[0]
        btts_out = self.btts_model.predict_btts(target_df, lineup_data=lineup_data)[0]

        home_m = ((lineup_data or {}).get("home") or {}).get("metrics") or {}
        away_m = ((lineup_data or {}).get("away") or {}).get("metrics") or {}
        lineup_status = (lineup_data or {}).get("status", LineupStatus.BILINMIYOR.value)

        row = target_df.iloc[0]
        return {
            "match_info": {
                "fixture_id": meta["fixture_id"],
                "event_id": event_id or "",
                "league_code": league_code,
                "league_name": ALL_LEAGUES.get(league_code, league_code),
                "horizon": horizon,
                "kickoff_utc": str(row["kickoff_utc"]),
                "cutoff_at": meta["cutoff_at"],
                "home_team_id": meta["home_team_id"],
                "away_team_id": meta["away_team_id"],
                "home_label": _format_team_label(meta["home_team_id"]),
                "away_label": _format_team_label(meta["away_team_id"]),
                "home_matches_found": meta["home_matches_found"],
                "away_matches_found": meta["away_matches_found"],
                "fetched_leagues": meta["fetched_leagues"],
                "lineup_status": lineup_status,
            },
            "models": {
                "kitsune-rich-v1": rich_out,
                "kitsune-elo-v1": elo_out,
                "kitsune-pulse-v1": ou_out,
                "kitsune-spectrum-v1": gr_out,
                "kitsune-sync-v1": btts_out,
            },
            "key_features": {
                "elo_home": _safe_float(row.get("elo_home")),
                "elo_away": _safe_float(row.get("elo_away")),
                "elo_cross_diff": _safe_float(row.get("elo_cross_diff")),
                "expected_total_goals": ou_out["expected_total_goals"],
                "home_goals_for_ewm": _safe_float(row.get("home_goals_for_ewm")),
                "away_goals_for_ewm": _safe_float(row.get("away_goals_for_ewm")),
                "home_goals_against_ewm": _safe_float(row.get("home_goals_against_ewm")),
                "away_goals_against_ewm": _safe_float(row.get("away_goals_against_ewm")),
                "h2h_matches": int(row.get("h2h_matches", 0) or 0),
                "h2h_home_gd_shrunk": _safe_float(row.get("h2h_home_gd_shrunk")),
                "home_rest_hours": _safe_float(row.get("home_rest_hours")),
                "away_rest_hours": _safe_float(row.get("away_rest_hours")),
                "lineup_status": lineup_status,
                "home_xi_strength": _safe_float(home_m.get("xi_strength")),
                "away_xi_strength": _safe_float(away_m.get("xi_strength")),
                "home_bench_strength": _safe_float(home_m.get("bench_strength")),
                "away_bench_strength": _safe_float(away_m.get("bench_strength")),
                "home_backbone_continuity": _safe_float(home_m.get("backbone_continuity")),
                "away_backbone_continuity": _safe_float(away_m.get("backbone_continuity")),
                "squad_elo_shift": squad_meta["net_elo_shift"],
            },
            "lineup": lineup_data,
        }

    def parse_chat_prompt(self, text: str) -> dict[str, Any]:
        """Serbest metin veya JSON mesajindan (home, away, kickoff, league) cikarir."""
        raw = text.strip()
        if not raw:
            raise ValueError("Bos mesaj gonderildi. Ornek: 'Galatasaray vs Fenerbahce'")

        if raw.startswith("{"):
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict) and "home" in obj and "away" in obj:
                    return {
                        "home": str(obj["home"]),
                        "away": str(obj["away"]),
                        "kickoff_utc": obj.get("kickoff_utc") or obj.get("kickoff"),
                        "league_code": str(obj.get("league_code") or obj.get("league") or "UEFA"),
                        "horizon": str(obj.get("horizon") or "T-45m"),
                        "draw_margin": float(obj.get("draw_margin", 0.05)),
                    }
            except json.JSONDecodeError:
                pass

        # Opsiyonel tarih/saat yakala (YYYY-MM-DD veya YYYY-MM-DDTHH:MM(:SS)?Z?)
        kickoff_utc: str | None = None
        m_dt = re.search(r"\b(20\d{2}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?Z?)?)\b", raw)
        if m_dt:
            dt_str = m_dt.group(1).replace(" ", "T")
            if len(dt_str) == 10:
                dt_str += "T18:00:00Z"
            elif not dt_str.endswith("Z") and "+" not in dt_str:
                dt_str += "Z"
            kickoff_utc = dt_str
            raw = (raw[: m_dt.start()] + " " + raw[m_dt.end() :]).strip()

        # Opsiyonel lig kodu yakala
        league_code = "UEFA"
        for lg in sorted(ALL_LEAGUES.keys(), key=len, reverse=True):
            m_lg = re.search(rf"(?:^|\s|\()({re.escape(lg)})(?:\)|\s|$)", raw)
            if m_lg and ":" not in raw:
                league_code = lg
                raw = (raw[: m_lg.start()] + " " + raw[m_lg.end() :]).strip()
                break

        # Takimlari 'vs', 'v', '-', 'ile' ayiricisiyla bol
        cleaned = re.sub(r"[?!.,;]+$", "", raw).strip()
        parts = re.split(r"\s+(?:vs\.?|v\.?|ile)\s+|\s+-\s+", cleaned, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise ValueError(
                "Mac formati anlasilamadi. Ornek: 'Galatasaray vs Aston Villa' veya 'T1:galatasaray - E0:aston_villa 2026-11-24'"
            )

        return {
            "home": parts[0].strip(),
            "away": parts[1].strip(),
            "kickoff_utc": kickoff_utc,
            "league_code": league_code,
            "horizon": "T-45m",
            "draw_margin": 0.05,
        }

    def handle_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        """OpenAI /v1/chat/completions istegini isler ve yanit sozlugu dondurur."""
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("'messages' alani bos olmayan bir liste olmalidir.")

        user_text = ""
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    user_text = " ".join(
                        str(c.get("text", "")) for c in content if isinstance(c, dict)
                    ).strip()
                else:
                    user_text = str(content).strip()
                break
        if not user_text:
            raise ValueError("Kullanici mesaji ('role': 'user') bulunamadi.")

        req_model = canonical_model_id(str(payload.get("model") or "kitsune-rich-v1"))
        valid_ids = tuple(m["id"] for m in AVAILABLE_MODELS)
        active_model = req_model if req_model in valid_ids else "kitsune-rich-v1"

        parsed = self.parse_chat_prompt(user_text)
        pred = self.predict_fixture(**parsed, include_lineup=False)

        m_info = pred["match_info"]
        models_out = pred["models"]
        main_1x2_id = "kitsune-elo-v1" if active_model == "kitsune-elo-v1" else "kitsune-rich-v1"
        alt_1x2_id = "kitsune-rich-v1" if main_1x2_id == "kitsune-elo-v1" else "kitsune-elo-v1"
        primary_1x2 = models_out[main_1x2_id]
        other_1x2 = models_out[alt_1x2_id]
        ou = models_out["kitsune-pulse-v1"]
        gr = models_out["kitsune-spectrum-v1"]
        bt = models_out["kitsune-sync-v1"]
        kf = pred["key_features"]

        ou_lines_md = "\n".join(
            f"  - **{ln} A/Ü:** `{l_obj['over_code']}` `%{l_obj['p_over']*100:.1f}` ({l_obj['odds_over']:.2f}) | "
            f"`{l_obj['under_code']}` `%{l_obj['p_under']*100:.1f}` ({l_obj['odds_under']:.2f}) → **{l_obj['pick']}**"
            for ln, l_obj in ou["lines"].items()
        )
        team_lines = ou.get("team_lines") or {}
        team_ou_parts = []
        for side_key in ("home", "away"):
            for ln in ("0.5", "1.5"):
                tl = (team_lines.get(side_key) or {}).get(ln)
                if tl:
                    team_ou_parts.append(
                        f"**{tl['over_code']}:** `%{tl['p_over']*100:.1f}` ({tl['odds_over']:.2f}) / "
                        f"**{tl['under_code']}:** `%{tl['p_under']*100:.1f}` ({tl['odds_under']:.2f})"
                    )
        team_ou_md = " | ".join(team_ou_parts)
        disjoint_md = " | ".join(
            f"**{rng}:** `%{obj['prob']*100:.1f}` ({obj['odds']:.2f})"
            for rng, obj in gr["disjoint_ranges"].items()
        )
        pop_keys = ("0-2", "1-2", "1-3", "2-4", "3-5", "3-6", "4-5")
        pop_md = " | ".join(
            f"**{k}:** `%{gr['popular_ranges'][k]['prob']*100:.1f}` ({gr['popular_ranges'][k]['odds']:.2f})"
            for k in pop_keys
            if k in gr["popular_ranges"]
        )
        sc_md = " | ".join(
            f"**{s['label'].split(' (')[0]}:** `%{s['prob']*100:.1f}` ({s['odds']:.2f})"
            for s in (bt.get("scenarios") or {}).values()
        )

        content_md = (
            f"### {m_info['home_label']} vs {m_info['away_label']}\n"
            f"- **Müsabaka / Kesim:** `{m_info['league_code']}` (`{m_info['horizon']}`, kesim: `{m_info['cutoff_at']}`) · Seçili Model: `{active_model}`\n"
            f"- **Maç Sonucu 1X2 (`{main_1x2_id}`):**\n"
            f"  - **MS1 (Ev):** `%{primary_1x2['p_home']*100:.1f}` (Adil Oran: **{primary_1x2['odds_ms1']:.2f}**)\n"
            f"  - **MS0 (Beraberlik):** `%{primary_1x2['p_draw']*100:.1f}` (Adil Oran: **{primary_1x2['odds_ms0']:.2f}**)\n"
            f"  - **MS2 (Deplasman):** `%{primary_1x2['p_away']*100:.1f}` (Adil Oran: **{primary_1x2['odds_ms2']:.2f}**)\n"
            f"  - **Standart Tahmin:** **{primary_1x2['argmax_label']}** | **Dengeli Tahmin:** **{primary_1x2['balanced_label']}**\n"
            f"- **Alternatif 1X2 (`{alt_1x2_id}`):** `H={other_1x2['p_home']:.3f}, D={other_1x2['p_draw']:.3f}, A={other_1x2['p_away']:.3f}` "
            f"(Oranlar: `{other_1x2['odds_ms1']:.2f} / {other_1x2['odds_ms0']:.2f} / {other_1x2['odds_ms2']:.2f}`)\n"
            f"- **Kitsune Pulse v1 · Alt / Üst (`kitsune-pulse-v1` · Beklenen Gol `{ou['expected_total_goals']:.2f}` · Ana Tahmin: `{ou['pick']}`):**\n"
            f"{ou_lines_md}\n"
            f"  - **Ev/Dep 0.5 & 1.5 A/Ü:** {team_ou_md}\n"
            f"- **Kitsune Sync v1 · Karşılıklı Gol (`kitsune-sync-v1` · Tahmin: `{bt['pick']}` / `{bt['pick_code']}`):**\n"
            f"  - **KG Var:** `%{bt['p_yes']*100:.1f}` (Oran: **{bt['odds_yes']:.2f}**) | "
            f"**KG Yok:** `%{bt['p_no']*100:.1f}` (Oran: **{bt['odds_no']:.2f}**)\n"
            f"  - **Gol Senaryoları:** {sc_md}\n"
            f"- **Kitsune Spectrum v1 · Gol Aralığı (`kitsune-spectrum-v1` · Ana Aralık: `{gr['pick_label']}` `%{gr['pick_prob']*100:.1f}`):**\n"
            f"  - **Ayrık Aralıklar:** {disjoint_md}\n"
            f"  - **Popüler Esnek Aralıklar:** {pop_md}\n"
            f"- **Özet Veriler:** Elo `{kf['elo_home']:.0f}` vs `{kf['elo_away']:.0f}` "
            f"(lig-düzeltmeli fark `{kf['elo_cross_diff']:+.1f}`), "
            f"Kayıtlı maç `{m_info['home_matches_found']}` / `{m_info['away_matches_found']}`, "
            f"H2H `{kf['h2h_matches']}` maç."
        )

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": active_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content_md},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": len(user_text.split()), "completion_tokens": len(content_md.split()), "total_tokens": len(user_text.split()) + len(content_md.split())},
            "kitsune_prediction": pred,
        }
