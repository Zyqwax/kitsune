"""Kitsune OpenAI uyumlu API sunucusu (/v1/chat/completions, /v1/models, /v1/predict) ve Web UI."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd

from kitsune.api.auth_store import AuthAndQuotaStore
from kitsune.config import ALL_LEAGUES, CLASSES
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
        "object": "model",
        "owned_by": "kitsune",
        "name": "Kitsune Rich v1",
        "predicts": "Maç Sonucu Olasılıkları (1X2: MS1 Ev / MS0 Beraberlik / MS2 Deplasman)",
        "tagline": "Çok Sinyalli · Maç Günü Kadro Duyarlı 1X2",
        "badge": "Önerilen",
        "version": "v1.4",
        "architecture": "LightGBM + Kadro Elo Kayması",
        "accent": "#c4ef75",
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
        "object": "model",
        "owned_by": "kitsune",
        "name": "Kitsune Elo v1",
        "predicts": "Lig Gücü Kalibreli Maç Sonucu (1X2: MS1 / MS0 / MS2)",
        "tagline": "Hafif · Lig Katsayılı Kalibreli Elo",
        "badge": "Hızlı",
        "version": "v1.2",
        "architecture": "Lojistik Elo + Beraberlik Kalibrasyonu",
        "accent": "#9fbaf5",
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
        "id": "kitsune-ou-v1",
        "object": "model",
        "owned_by": "kitsune",
        "name": "Kitsune Alt/Üst v1",
        "predicts": "Maç Toplam (1.5/2.5/3.5/4.5) ve Ev/Dep Takım (0.5/1.5) Alt / Üst Olasılıkları",
        "tagline": "Maç & Takım Barajları · 2.5Ü / 2.5A · Ev/Dep 0.5 & 1.5 A/Ü",
        "badge": "Alt / Üst",
        "version": "v1.1",
        "architecture": "Poisson Gol Ankrajlı LightGBM + Monoton Baraj Kalibrasyonu",
        "accent": "#f4cf79",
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
        "id": "kitsune-goal-range-v1",
        "object": "model",
        "owned_by": "kitsune",
        "name": "Kitsune Gol Aralığı v1",
        "predicts": "Toplam Gol Aralığı Olasılıkları (0-1, 1-2, 0-2, 2-3, 2-4, 3-5, 3-6, 4-5, 6+)",
        "tagline": "Toplam Gol Dağılımı · Ayrık & Esnek Gol Aralıkları",
        "badge": "Gol Aralığı",
        "version": "v1.0",
        "architecture": "Çok Sınıflı LightGBM + Poisson Gol Kütle Dağılımı",
        "accent": "#8ddfae",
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
        "id": "kitsune-btts-v1",
        "object": "model",
        "owned_by": "kitsune",
        "name": "Kitsune KG Var/Yok v1",
        "predicts": "Karşılıklı Gol Olasılıkları (KG Var / KG Yok) ve 4'lü Takım Gol Senaryoları",
        "tagline": "Karşılıklı Gol · KG Var / KG Yok & Takım Skor Senaryoları",
        "badge": "KG Var / Yok",
        "version": "v1.0",
        "architecture": "Takım Gol Ankrajlı LightGBM + Tutarlı 4 Senaryo Dağılımı",
        "accent": "#f49b91",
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
                "kitsune-ou-v1": ou_out,
                "kitsune-goal-range-v1": gr_out,
                "kitsune-btts-v1": btts_out,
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

        req_model = str(payload.get("model") or "kitsune-rich-v1")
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
        ou = models_out["kitsune-ou-v1"]
        gr = models_out["kitsune-goal-range-v1"]
        bt = models_out["kitsune-btts-v1"]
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
            f"- **Alt / Üst (`kitsune-ou-v1` · Beklenen Gol `{ou['expected_total_goals']:.2f}` · Ana Tahmin: `{ou['pick']}`):**\n"
            f"{ou_lines_md}\n"
            f"  - **Ev/Dep 0.5 & 1.5 A/Ü:** {team_ou_md}\n"
            f"- **Karşılıklı Gol (`kitsune-btts-v1` · Tahmin: `{bt['pick']}` / `{bt['pick_code']}`):**\n"
            f"  - **KG Var:** `%{bt['p_yes']*100:.1f}` (Oran: **{bt['odds_yes']:.2f}**) | "
            f"**KG Yok:** `%{bt['p_no']*100:.1f}` (Oran: **{bt['odds_no']:.2f}**)\n"
            f"  - **Gol Senaryoları:** {sc_md}\n"
            f"- **Gol Aralığı (`kitsune-goal-range-v1` · Ana Aralık: `{gr['pick_label']}` `%{gr['pick_prob']*100:.1f}`):**\n"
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


FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="16" fill="#c4ef75"/>'
    '<path d="M14 14l13 10 5-2 5 2 13-10-3 20-15 17-15-17z" fill="none" stroke="#152214" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round"/>'
    '<circle cx="25.5" cy="34" r="2.8" fill="#152214"/>'
    '<circle cx="38.5" cy="34" r="2.8" fill="#152214"/>'
    '</svg>'
)

WEB_UI_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Kitsune — Zaman Kesimli 1X2 Futbol Tahmin Platformu</title>
  <meta name="description" content="16 hedef lig ve UEFA kupalarında T-45dk / T-24s sızıntısız zaman kesimi, canlı fikstür seçimi ve maç günü kadrosuyla 1X2 futbol tahmin olasılıkları." />
  <meta name="keywords" content="futbol tahmin, 1X2 olasılık, maç tahmini, Elo futbol, maç günü kadrosu, Kitsune" />
  <meta name="robots" content="index, follow" />
  <meta name="theme-color" content="#0b0f0e" />
  <meta property="og:type" content="website" />
  <meta property="og:locale" content="tr_TR" />
  <meta property="og:site_name" content="Kitsune" />
  <meta property="og:title" content="Kitsune — Zaman Kesimli 1X2 Futbol Tahmin Platformu" />
  <meta property="og:description" content="Gelecek maçları seç, tahmini ve resmi ilk 11 + yedek kadrosuyla sızıntısız 1X2 olasılıklarını ve adil oranları gör." />
  <meta name="twitter:card" content="summary" />
  <meta name="twitter:title" content="Kitsune — 1X2 Futbol Tahmin Platformu" />
  <meta name="twitter:description" content="16 lig ve UEFA kupalarında canlı fikstür, kadro duyarlı 1X2 olasılıkları ve adil oranlar." />
  <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
  <link rel="manifest" href="/manifest.webmanifest" />
  <script type="application/ld+json">
  {"@context":"https://schema.org","@type":"WebApplication","name":"Kitsune","applicationCategory":"SportsApplication","operatingSystem":"Web","inLanguage":"tr","description":"16 hedef lig ve UEFA kupalarında zaman kesimli 1X2 futbol tahmin platformu."}
  </script>
  <style>
    :root {
      color-scheme: dark;
      --bg:#0b0f0e; --side:#101614; --panel:#161e1b; --field:#1c2722; --border:#2b3a32;
      --text:#eef4ee; --muted:#95a89b; --accent:#c4ef75; --home:#8ddfae; --draw:#f4cf79; --away:#9fbaf5; --danger:#f49b91;
    }
    * { box-sizing:border-box; }
    html, body { margin:0; max-width:100%; overflow-x:hidden; }
    body { min-height:100vh; min-height:100dvh; background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,sans-serif; line-height:1.45; }
    .app-shell { display:flex; min-height:100vh; min-height:100dvh; width:100%; max-width:100%; overflow-x:hidden; }
    .sidebar { width:280px; flex:0 0 280px; background:var(--side); border-right:1px solid var(--border); display:flex; flex-direction:column; padding:16px 14px; gap:14px; position:sticky; top:0; height:100vh; height:100dvh; }
    .side-backdrop { display:none; position:fixed; inset:0; background:rgba(0,0,0,.62); z-index:25; }
    .side-backdrop.open { display:block; }
    .brand-row { display:flex; align-items:center; justify-content:space-between; gap:10px; }
    .brand { display:flex; align-items:center; gap:10px; font-size:1rem; font-weight:800; letter-spacing:.07em; }
    .brand-mark { display:grid; place-items:center; width:32px; height:32px; border-radius:9px; color:#152214; background:var(--accent); font-size:1rem; }
    .new-btn { width:100%; display:flex; align-items:center; justify-content:center; gap:8px; background:var(--accent); color:#162313; border:0; border-radius:11px; padding:11px 14px; font:inherit; font-weight:800; cursor:pointer; }
    .new-btn:hover { background:#d5fa94; }
    .side-label { font-size:.72rem; font-weight:750; color:var(--muted); text-transform:uppercase; letter-spacing:.09em; padding:0 4px; }
    .history-list { flex:1; overflow-y:auto; display:flex; flex-direction:column; gap:6px; padding-right:2px; }
    .hist-item { width:100%; text-align:left; background:transparent; border:1px solid transparent; border-radius:10px; padding:9px 10px; color:var(--text); font:inherit; cursor:pointer; transition:background .12s, border-color .12s; }
    .hist-item:hover { background:var(--panel); border-color:var(--border); }
    .hist-item.active { background:rgba(196,239,117,.11); border-color:rgba(196,239,117,.35); }
    .hist-title { font-size:.84rem; font-weight:650; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .hist-sub { font-size:.74rem; color:var(--muted); display:flex; justify-content:space-between; gap:8px; margin-top:2px; }
    .hist-empty { font-size:.82rem; color:var(--muted); padding:10px 6px; }
    .side-footer { display:flex; flex-direction:column; gap:10px; padding-top:10px; border-top:1px solid var(--border); }
    .quota-box { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:11px 12px; }
    .quota-top { display:flex; justify-content:space-between; align-items:center; font-size:.8rem; font-weight:700; }
    .quota-num { color:var(--accent); font-variant-numeric:tabular-nums; }
    .quota-track { height:6px; background:var(--field); border-radius:99px; overflow:hidden; margin:7px 0 5px; }
    .quota-fill { height:100%; background:var(--accent); transition:width .25s; }
    .quota-sub { font-size:.73rem; color:var(--muted); }
    .auth-row { display:flex; align-items:center; justify-content:space-between; gap:8px; }
    .auth-user { font-size:.82rem; font-weight:650; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .main-area { flex:1; min-width:0; display:flex; flex-direction:column; }
    .topbar { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:14px 24px; border-bottom:1px solid var(--border); background:rgba(11,15,14,.85); backdrop-filter:blur(8px); position:sticky; top:0; z-index:10; }
    .topbar-left { display:flex; align-items:center; gap:10px; min-width:0; flex:1; }
    #topbarTitle { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .menu-btn { display:none; background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:9px; padding:7px 10px; font:inherit; cursor:pointer; flex:0 0 auto; }
    .mobile-only { display:none; }
    .badge { color:var(--muted); font-size:.78rem; border:1px solid var(--border); background:var(--panel); border-radius:999px; padding:5px 11px; white-space:nowrap; }
    .content { width:100%; max-width:880px; margin:0 auto; padding:24px 20px 64px; }
    .card { background:var(--panel); border:1px solid var(--border); border-radius:16px; padding:20px; margin-bottom:16px; }
    .section-head { display:flex; justify-content:space-between; gap:12px; align-items:center; flex-wrap:wrap; margin-bottom:14px; }
    h1, h2 { margin:0; letter-spacing:-.02em; }
    h1 { font-size:1.35rem; }
    h2 { font-size:1.08rem; }
    .sub, .hint { color:var(--muted); font-size:.82rem; }
    .grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; }
    .full { grid-column:1 / -1; }
    label { display:block; margin-bottom:6px; font-size:.82rem; font-weight:650; }
    input, select { width:100%; min-height:42px; background:var(--field); color:var(--text); border:1px solid var(--border); border-radius:10px; padding:8px 12px; font:inherit; }
    input:focus, select:focus, button:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
    input[type=range] { min-height:0; padding:0; accent-color:var(--accent); }
    .btn { background:var(--accent); color:#162313; border:0; border-radius:10px; padding:11px 18px; font:inherit; font-weight:800; cursor:pointer; }
    .btn:hover { background:#d5fa94; }
    .btn:disabled { opacity:.55; cursor:wait; }
    .btn-ghost { background:var(--field); color:var(--text); border:1px solid var(--border); border-radius:9px; padding:8px 13px; font:inherit; font-size:.84rem; font-weight:650; cursor:pointer; }
    .btn-ghost:hover { border-color:var(--accent); color:var(--accent); }
    .fx-toolbar { display:grid; grid-template-columns:minmax(0,1.6fr) minmax(0,1fr) auto; gap:10px; margin-bottom:12px; }
    .fx-list { border:1px solid var(--border); border-radius:12px; overflow:hidden; background:#111715; max-height:520px; overflow-y:auto; }
    .fx-row { width:100%; display:grid; grid-template-columns:1fr auto 1fr auto; align-items:center; gap:12px; padding:12px 15px; border:0; border-bottom:1px solid rgba(43,58,50,.55); background:transparent; color:var(--text); font:inherit; text-align:left; cursor:pointer; transition:background .12s; }
    .fx-row:last-child { border-bottom:0; }
    .fx-row:hover { background:rgba(196,239,117,.08); }
    .fx-row.active { background:rgba(196,239,117,.14); box-shadow:inset 3px 0 0 var(--accent); }
    .fx-side { display:flex; align-items:center; gap:9px; min-width:0; }
    .fx-side.home { justify-content:flex-start; }
    .fx-side.away { justify-content:flex-end; text-align:right; }
    .fx-name { font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .fx-crest { width:24px; height:24px; object-fit:contain; flex:0 0 24px; border-radius:4px; }
    .fx-crest-lg { width:36px; height:36px; object-fit:contain; flex:0 0 36px; border-radius:6px; }
    .fx-crest-ph { width:24px; height:24px; border-radius:50%; background:var(--field); border:1px solid var(--border); display:grid; place-items:center; font-size:.68rem; font-weight:750; color:var(--muted); flex:0 0 24px; }
    .fx-crest-ph.lg { width:36px; height:36px; font-size:.82rem; flex:0 0 36px; }
    .fx-dash { color:var(--muted); font-weight:700; }
    .fx-time { display:flex; align-items:center; gap:8px; justify-content:flex-end; font-size:.82rem; color:var(--muted); white-space:nowrap; font-variant-numeric:tabular-nums; }
    .fx-lg { font-size:.7rem; font-weight:750; padding:2px 7px; border-radius:999px; background:var(--field); border:1px solid var(--border); color:var(--accent); }
    .fx-empty { padding:24px; text-align:center; color:var(--muted); font-size:.88rem; }
    .confirm-matchup { display:flex; align-items:center; justify-content:space-between; gap:14px; flex-wrap:wrap; background:var(--field); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:14px; }
    .confirm-teams { display:flex; align-items:center; gap:12px; flex-wrap:wrap; font-size:1.12rem; font-weight:750; }
    .confirm-team { display:flex; align-items:center; gap:8px; }
    .confirm-actions { display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; margin-top:14px; }
    .range-heading { display:flex; justify-content:space-between; gap:8px; }
    .range-heading output { color:var(--accent); font-variant-numeric:tabular-nums; }
    .prob-bar { display:flex; height:11px; border-radius:99px; overflow:hidden; margin:16px 0 12px; }
    .seg-h { background:var(--home); } .seg-d { background:var(--draw); } .seg-a { background:var(--away); }
    .odds-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin:12px 0; }
    .odd-box, .stat-item { background:var(--field); border:1px solid var(--border); border-radius:10px; padding:12px; }
    .odd-title, .odd-prob, .stat-k { color:var(--muted); font-size:.78rem; }
    .odd-val { font-size:1.55rem; font-weight:800; margin:3px 0; }
    .stats-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:10px; margin-top:14px; }
    .stat-v { font-weight:700; margin-top:2px; font-size:.94rem; }
    .pill { display:inline-block; padding:4px 9px; border-radius:999px; font-size:.76rem; font-weight:700; background:#2a3d2d; color:var(--accent); margin:2px; border:1px solid transparent; }
    .pill-warn { background:rgba(244,207,121,.16); color:var(--draw); border-color:rgba(244,207,121,.4); }
    .pill-ok { background:rgba(141,223,174,.16); color:var(--home); border-color:rgba(141,223,174,.4); }
    .squad-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; margin-top:14px; }
    .squad-col { background:#111715; border:1px solid var(--border); border-radius:12px; padding:13px; }
    .squad-col h3 { margin:0 0 8px; font-size:.95rem; display:flex; justify-content:space-between; align-items:center; }
    .squad-sub { font-size:.73rem; font-weight:750; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; margin:10px 0 5px; }
    .pl-row { display:grid; grid-template-columns:36px minmax(0,1fr) auto auto; align-items:center; gap:7px; padding:5px 0; border-bottom:1px solid rgba(43,58,50,.45); font-size:.83rem; }
    .pl-row:last-child { border-bottom:0; }
    .pl-pos { font-size:.68rem; font-weight:800; text-align:center; padding:2px 4px; border-radius:6px; background:var(--field); color:var(--muted); border:1px solid var(--border); }
    .pl-name { font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .pl-meta { font-size:.71rem; color:var(--muted); }
    .pl-rate { font-size:.74rem; font-weight:800; color:var(--accent); padding:2px 6px; border-radius:6px; background:#213124; }
    .pl-role { min-height:28px; padding:2px 6px; font-size:.74rem; width:auto; border-radius:7px; }
    details { border-top:1px solid var(--border); margin-top:14px; padding-top:12px; }
    summary { cursor:pointer; font-weight:700; font-size:.9rem; }
    details .grid { margin-top:14px; }
    .lineup-details { border-top:0; margin-top:0; padding-top:0; }
    .lineup-summary { list-style:none; display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }
    .lineup-summary::-webkit-details-marker { display:none; }
    .lineup-details:not([open]) .lineup-toggle-hint::before { content:'Göster ▼'; }
    .lineup-details[open] .lineup-toggle-hint::before { content:'Gizle ▲'; }
    .err { color:#ffccc5; background:#462723; border:1px solid var(--danger); padding:10px 13px; border-radius:10px; margin-top:12px; font-size:.86rem; }
    .modal-backdrop { position:fixed; inset:0; background:rgba(0,0,0,.68); display:grid; place-items:center; z-index:40; padding:16px; }
    .modal-card { width:100%; max-width:400px; background:var(--panel); border:1px solid var(--border); border-radius:16px; padding:22px; }
    .tab-row { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:14px; }
    .tab-btn { background:var(--field); color:var(--muted); border:1px solid var(--border); border-radius:9px; padding:8px; font:inherit; font-weight:700; cursor:pointer; }
    .tab-btn.active { background:var(--accent); color:#162313; border-color:var(--accent); }
    .land-wrap { min-height:100vh; background:radial-gradient(ellipse at 80% 0%, rgba(36,64,45,.55) 0, transparent 48%), var(--bg); }
    .land-nav { max-width:1100px; margin:0 auto; padding:18px 24px; display:flex; align-items:center; justify-content:space-between; gap:16px; border-bottom:1px solid var(--border); }
    .land-links { display:flex; align-items:center; gap:18px; font-size:.9rem; }
    .land-links a { color:var(--muted); text-decoration:none; font-weight:600; }
    .land-links a:hover { color:var(--text); }
    .land-main { max-width:1100px; margin:0 auto; padding:52px 24px 80px; }
    .hero { max-width:740px; padding-bottom:46px; }
    .hero-eyebrow { display:inline-flex; align-items:center; gap:8px; color:var(--accent); font-size:.78rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; background:rgba(196,239,117,.1); border:1px solid rgba(196,239,117,.25); padding:5px 12px; border-radius:999px; }
    .hero h1 { font-size:clamp(2.2rem,5vw,3.5rem); letter-spacing:-.04em; line-height:1.08; margin:16px 0 14px; }
    .hero p { color:var(--muted); font-size:1.05rem; margin:0 0 24px; max-width:620px; }
    .hero-cta { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
    .land-sec { margin-top:46px; }
    .land-sec-title { font-size:1.35rem; margin:0 0 6px; }
    .model-cards-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; margin-top:16px; }
    .model-card { background:var(--panel); border:1px solid var(--border); border-radius:16px; padding:22px; display:flex; flex-direction:column; gap:12px; }
    .model-head { display:flex; align-items:center; justify-content:space-between; gap:12px; }
    .model-id-row { display:flex; align-items:center; gap:12px; }
    .model-icon { width:44px; height:44px; border-radius:12px; display:grid; place-items:center; background:var(--field); border:1px solid var(--border); flex:0 0 44px; }
    .model-title { font-size:1.1rem; font-weight:800; margin:0; }
    .model-tag { font-size:.8rem; color:var(--muted); }
    .model-desc { font-size:.9rem; color:var(--text); opacity:.9; margin:0; }
    .model-predicts { background:rgba(196,239,117,.07); border:1px solid rgba(196,239,117,.22); border-radius:10px; padding:9px 11px; font-size:.82rem; }
    .model-predicts strong { display:block; font-size:.72rem; text-transform:uppercase; letter-spacing:.07em; color:var(--accent); margin-bottom:2px; }
    .model-explain { background:var(--field); border:1px solid var(--border); border-radius:12px; padding:12px 14px; font-size:.84rem; }
    .model-explain-head { display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; margin-bottom:4px; }
    .model-explain-target { color:var(--accent); font-weight:700; font-size:.82rem; margin-bottom:4px; }
    .model-tabs { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }
    .model-tab-btn { background:var(--field); color:var(--muted); border:1px solid var(--border); border-radius:999px; padding:6px 13px; font:inherit; font-size:.8rem; font-weight:700; cursor:pointer; transition:all .12s; }
    .model-tab-btn:hover { border-color:var(--accent); color:var(--text); }
    .model-tab-btn.active { background:var(--accent); color:#162313; border-color:var(--accent); }
    .ou-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; margin:12px 0; }
    .ou-card { background:var(--field); border:1px solid var(--border); border-radius:12px; padding:12px 13px; }
    .ou-card.primary { border-color:rgba(244,207,121,.55); background:rgba(244,207,121,.06); }
    .ou-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px; font-weight:750; font-size:.9rem; }
    .ou-sides { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:8px; }
    .ou-side { background:#121916; border:1px solid var(--border); border-radius:9px; padding:8px 10px; }
    .ou-side.win { border-color:rgba(196,239,117,.5); }
    .ou-side-lbl { font-size:.73rem; color:var(--muted); font-weight:700; }
    .ou-side-val { font-size:1.15rem; font-weight:800; margin:2px 0; }
    .gr-sub-title { font-size:.76rem; font-weight:750; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; margin:14px 0 8px; }
    .gr-disjoint-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; margin:10px 0; }
    .gr-pop-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(130px,1fr)); gap:8px; margin:8px 0; }
    .gr-chip { background:var(--field); border:1px solid var(--border); border-radius:10px; padding:9px 10px; }
    .gr-chip.win { border-color:rgba(141,223,174,.55); background:rgba(141,223,174,.08); }
    .gr-chip-title { font-size:.82rem; font-weight:750; }
    .gr-chip-prob { font-size:1.05rem; font-weight:800; margin:2px 0; }
    .quick-summary-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:10px; margin-top:14px; padding-top:14px; border-top:1px solid var(--border); }
    .quick-card { background:#111715; border:1px solid var(--border); border-radius:12px; padding:11px 12px; text-align:left; color:var(--text); font:inherit; cursor:pointer; }
    .quick-card:hover { border-color:var(--accent); }
    .cap-list { display:flex; flex-wrap:wrap; gap:6px; }
    .cap-pill { font-size:.74rem; font-weight:650; padding:4px 9px; border-radius:999px; background:var(--field); border:1px solid var(--border); color:var(--muted); }
    .feature-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; margin-top:16px; }
    .hidden { display:none !important; }
    @media (max-width:860px) {
      .model-cards-grid, .feature-grid, .ou-grid, .quick-summary-grid { grid-template-columns:1fr; }
      .gr-disjoint-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
      .land-links { display:none; }
      .sidebar { position:fixed; left:0; top:0; z-index:30; width:min(84vw,300px); transform:translateX(-100%); transition:transform .2s; }
      .sidebar.open { transform:translateX(0); box-shadow:0 0 40px rgba(0,0,0,.6); }
      .menu-btn, .mobile-only { display:inline-block; }
      .topbar { padding:11px 14px; }
      .content { padding:14px 12px 48px; }
      .card { padding:15px; border-radius:14px; }
      .fx-toolbar { grid-template-columns:1fr; }
      .fx-list { max-height:52dvh; }
      .fx-row { grid-template-columns:minmax(0,1fr) auto minmax(0,1fr); gap:6px; padding:11px 12px; }
      .fx-time { grid-column:1 / -1; justify-content:flex-start; }
      .grid, .squad-grid { grid-template-columns:1fr; }
      .full { grid-column:auto; }
    }
    @media (max-width:600px) {
      #statusBadge { display:none; }
      .land-nav { padding:14px 14px; }
      .land-main { padding:28px 14px 52px; }
      .hero h1 { font-size:1.85rem; }
      input, select { font-size:16px; }
      .odds-grid { gap:6px; }
      .odd-box { padding:9px 7px; }
      .odd-val { font-size:1.25rem; }
      .stats-grid { grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; }
      .pl-row { grid-template-columns:32px minmax(0,1fr) auto auto; gap:5px; font-size:.8rem; }
      .pl-role { font-size:13px; padding:2px 4px; }
      .confirm-teams { font-size:1rem; gap:8px; }
    }
  </style>
</head>
<body>
  <div id="landingPage" class="land-wrap">
    <nav class="land-nav">
      <div class="brand">
        <span class="brand-mark">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4l5 4 3-1 3 1 5-4-1 8-7 8-7-8z"/><circle cx="9.5" cy="12" r="1" fill="currentColor"/><circle cx="14.5" cy="12" r="1" fill="currentColor"/></svg>
        </span>
        KITSUNE
      </div>
      <div class="land-links">
        <a href="#modelsShowcase">Modeller</a>
        <a href="#featuresShowcase">Özellikler</a>
        <a href="/app" onclick="event.preventDefault(); openAppScreen();">Tahminler</a>
      </div>
      <div style="display:flex; align-items:center; gap:8px;">
        <button type="button" class="btn" onclick="openAppScreen()">Tahminlere Başla →</button>
      </div>
    </nav>

    <main class="land-main">
      <section class="hero">
        <span class="hero-eyebrow">Point-in-Time · 1X2 · Alt/Üst · Gol Aralığı · KG Var/Yok</span>
        <h1>Gelecek maçları seç, kadro ve verilerle tahmin et.</h1>
        <p>16 hedef lig ve UEFA kupalarında sızıntısız zaman kesimi (T-45dk / T-24s), canlı fikstür seçimi ve maç günü ilk 11 + yedek etkisiyle 1X2, Alt/Üst, Gol Aralığı ve KG Var/Yok olasılıkları üretin.</p>
        <div class="hero-cta">
          <button type="button" class="btn" onclick="openAppScreen()">Tahmin Ekranına Geç →</button>
          <a href="#modelsShowcase" class="btn-ghost" style="text-decoration:none;">Modelleri İncele</a>
          <span id="landingStatsBadge" class="badge">Yükleniyor…</span>
        </div>
      </section>

      <section id="modelsShowcase" class="land-sec">
        <h2 class="land-sec-title">Modeller</h2>
        <div class="sub">1X2 maç sonucu, maç/takım Alt/Üst barajları (Ev/Dep 0.5–1.5 dahil), toplam gol aralığı ve KG Var/Yok modelleri — her birinin neyi tahmin ettiği ve mimarisi aşağıda.</div>
        <div id="modelCardsGrid" class="model-cards-grid"></div>
      </section>

      <section id="featuresShowcase" class="land-sec">
        <h2 class="land-sec-title">Neler Sunar?</h2>
        <div class="feature-grid">
          <div class="card" style="margin:0;">
            <h3 style="margin:0 0 6px; font-size:1rem;">Canlı Fikstür &amp; Arama</h3>
            <div class="sub">Takım veya lig seçerek yaklaşan maçları listele, tek onayla tahmin üret.</div>
          </div>
          <div class="card" style="margin:0;">
            <h3 style="margin:0 0 6px; font-size:1rem;">Maç Günü Kadrosu</h3>
            <div class="sub">Tahmini ve açıklanan resmi ilk 11 + yedek gücü olasılıklara doğrudan yansır.</div>
          </div>
          <div class="card" style="margin:0;">
            <h3 style="margin:0 0 6px; font-size:1rem;">Hesap &amp; Kayıtlı Geçmiş</h3>
            <div class="sub">Misafir olarak günde 3, üye girişiyle günde 20 tahmin hakkı ve kalıcı geçmiş.</div>
          </div>
        </div>
      </section>
    </main>
  </div>

  <div id="appShell" class="app-shell hidden">
    <div id="sidebarBackdrop" class="side-backdrop" onclick="toggleSidebar(false)"></div>
    <aside id="sidebar" class="sidebar">
      <div class="brand-row">
        <a href="/" class="brand" style="color:inherit; text-decoration:none;" onclick="event.preventDefault(); openLandingScreen();">
          <span class="brand-mark">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4l5 4 3-1 3 1 5-4-1 8-7 8-7-8z"/><circle cx="9.5" cy="12" r="1" fill="currentColor"/><circle cx="14.5" cy="12" r="1" fill="currentColor"/></svg>
          </span>
          KITSUNE
        </a>
        <button type="button" class="menu-btn" onclick="toggleSidebar(false)">✕</button>
      </div>
      <button type="button" id="newPredictionSideBtn" class="new-btn" onclick="showSelectScreen()">＋ Yeni Tahmin</button>
      <div class="side-label">Geçmiş Tahminler</div>
      <div id="historyList" class="history-list">
        <div class="hist-empty">Henüz tahmin yapılmadı.</div>
      </div>
      <div class="side-footer">
        <div id="quotaBox" class="quota-box">
          <div class="quota-top">
            <span>Günlük Tahmin Hakkı</span>
            <span id="quotaNum" class="quota-num">3 / 3</span>
          </div>
          <div class="quota-track"><div id="quotaFill" class="quota-fill" style="width:100%;"></div></div>
          <div id="quotaSub" class="quota-sub">Misafir · 3/gün (Üye: 20/gün)</div>
        </div>
        <div id="authBox" class="auth-row">
          <span id="authUserLabel" class="auth-user">Misafir</span>
          <button type="button" id="authActionBtn" class="btn-ghost" onclick="openAuthModal()">Giriş / Kayıt</button>
        </div>
      </div>
    </aside>

    <div class="main-area">
      <header class="topbar">
        <div class="topbar-left">
          <button type="button" class="menu-btn" onclick="toggleSidebar(true)">☰</button>
          <strong id="topbarTitle">Maç Seçimi</strong>
        </div>
        <div style="display:flex; align-items:center; gap:8px; flex:0 0 auto;">
          <span id="mobileQuotaBadge" class="badge mobile-only">Hak: 3/3</span>
          <span id="statusBadge" class="badge" role="status">Yükleniyor…</span>
        </div>
      </header>

      <main class="content">
        <section id="screenSelect">
          <div class="card">
            <div class="section-head">
              <h1>Gelecek Maçlar</h1>
              <span class="sub">Maçı seç, sonraki ekranda onayla</span>
            </div>
            <div class="fx-toolbar">
              <input id="fixtureSearch" type="search" placeholder="Takım ara (ör. Aston Villa, Galatasaray)…" oninput="onFixtureSearchInput()" />
              <select id="fixtureLeagueSel" onchange="loadFixtures()">
                <option value="ALL">Popüler Ligler &amp; UEFA</option>
                <option value="T1">T1 — Süper Lig</option>
                <option value="E0">E0 — Premier League</option>
                <option value="UCL">UCL — Şampiyonlar Ligi</option>
                <option value="UEL">UEL — Avrupa Ligi</option>
                <option value="UECL">UECL — Konferans Ligi</option>
                <option value="SP1">SP1 — La Liga</option>
                <option value="I1">I1 — Serie A</option>
                <option value="D1">D1 — Bundesliga</option>
                <option value="F1">F1 — Ligue 1</option>
                <option value="N1">N1 — Eredivisie</option>
                <option value="P1">P1 — Primeira Liga</option>
                <option value="E1">E1 — Championship</option>
                <option value="SC0">SC0 — Premiership</option>
                <option value="B1">B1 — Pro League</option>
                <option value="G1">G1 — Super League</option>
              </select>
              <button type="button" class="btn-ghost" onclick="loadFixtures()">Yenile</button>
            </div>
            <div id="fixtureList" class="fx-list">
              <div class="fx-empty">Fikstürler yükleniyor…</div>
            </div>

            <details>
              <summary>Manuel Maç Seçimi</summary>
              <div class="grid">
                <div class="full">
                  <label for="leagueSel">Lig</label>
                  <select id="leagueSel" onchange="filterTeams()"></select>
                </div>
                <div>
                  <label for="homeInput">Ev sahibi</label>
                  <input id="homeInput" list="homeList" autocomplete="off" placeholder="Takım adı…" />
                  <datalist id="homeList"></datalist>
                </div>
                <div>
                  <label for="awayInput">Deplasman</label>
                  <input id="awayInput" list="awayList" autocomplete="off" placeholder="Takım adı…" />
                  <datalist id="awayList"></datalist>
                </div>
                <div class="full">
                  <label for="kickoffInput">Maç saati (UTC)</label>
                  <input id="kickoffInput" type="datetime-local" />
                </div>
              </div>
              <div style="margin-top:14px;">
                <button type="button" class="btn" onclick="selectManualMatch()">Maçı Seç →</button>
              </div>
            </details>
            <div id="selectErr" class="err hidden" role="alert"></div>
          </div>
        </section>

        <section id="screenPredict" class="hidden">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:14px; flex-wrap:wrap;">
            <button type="button" id="newPredictionTopBtn" class="btn-ghost" onclick="showSelectScreen()">← Yeni Tahmin</button>
            <span id="predictQuotaHint" class="badge"></span>
          </div>

          <div id="confirmCard" class="card">
            <div class="confirm-matchup">
              <div class="confirm-teams">
                <span class="confirm-team"><span id="confHomeLogo"></span><span id="confHomeName">-</span></span>
                <span class="fx-dash">vs</span>
                <span class="confirm-team"><span id="confAwayName">-</span><span id="confAwayLogo"></span></span>
              </div>
              <span id="confMeta" class="sub"></span>
            </div>
            <div class="grid">
              <div class="full">
                <label for="horizonSel">Tahmin zamanı</label>
                <select id="horizonSel"><option value="T-45m">Maçtan 45 dk önce (T-45m)</option><option value="T-24h">Maçtan 24 saat önce (T-24h)</option></select>
              </div>
            </div>
            <div class="confirm-actions">
              <button type="button" id="predictBtn" class="btn" onclick="runPredict(false)">Tahmini Onayla ve Oluştur</button>
              <span id="confirmNote" class="sub">Onayladığınızda 1 tahmin hakkı kullanılır; tüm modeller (1X2, Alt/Üst, Gol Aralığı) ve maç günü kadrosu birlikte hesaplanır.</span>
            </div>
            <div id="predictErr" class="err hidden" role="alert"></div>
          </div>

          <div id="resultCard" class="card hidden">
            <div class="section-head">
              <div>
                <h2 id="resTitle" style="font-size:1.2rem;"></h2>
                <div id="resMeta" class="sub"></div>
              </div>
              <div>
                <span id="badgeArgmax" class="pill"></span>
                <span id="badgeBalanced" class="pill" style="border-color:var(--draw); background:rgba(245,158,11,0.18);"></span>
                <span id="badgeSquad" class="pill"></span>
              </div>
            </div>

            <div id="resultModelTabs" class="model-tabs"></div>
            <div id="resModelInfo" class="model-explain" style="margin-bottom:14px;"></div>

            <div id="view1x2">
              <div class="prob-bar">
                <div id="barH" class="seg-h"></div>
                <div id="barD" class="seg-d"></div>
                <div id="barA" class="seg-a"></div>
              </div>

              <div class="odds-grid">
                <div class="odd-box">
                  <div class="odd-title">MS1 — Ev Sahibi</div>
                  <div id="oddH" class="odd-val">-</div>
                  <div id="probH" class="odd-prob">-</div>
                </div>
                <div class="odd-box">
                  <div class="odd-title">MS0 — Beraberlik</div>
                  <div id="oddD" class="odd-val">-</div>
                  <div id="probD" class="odd-prob">-</div>
                </div>
                <div class="odd-box">
                  <div class="odd-title">MS2 — Deplasman</div>
                  <div id="oddA" class="odd-val">-</div>
                  <div id="probA" class="odd-prob">-</div>
                </div>
              </div>

              <div id="drawMarginWrap" style="margin-top:12px;">
                <div class="range-heading"><label for="drawMargin">Beraberlik duyarlılığı</label><output id="drawMarginVal" for="drawMargin">0.05</output></div>
                <input id="drawMargin" type="range" min="0" max="0.40" step="0.01" value="0.05" oninput="onDrawMarginChange(this.value)" />
              </div>
            </div>

            <div id="viewOverUnder" class="hidden">
              <div class="prob-bar">
                <div id="barOuOver" class="seg-h"></div>
                <div id="barOuUnder" class="seg-a"></div>
              </div>
              <div id="ouMetaLine" class="sub" style="margin-bottom:10px;"></div>
              <div class="gr-sub-title">Maç Toplam Gol Barajları (1.5 / 2.5 / 3.5 / 4.5)</div>
              <div id="ouLinesGrid" class="ou-grid"></div>
              <div class="gr-sub-title">Ev &amp; Deplasman Takım Gol Barajları (0.5 / 1.5 Alt-Üst)</div>
              <div id="ouTeamLinesGrid" class="ou-grid"></div>
            </div>

            <div id="viewGoalRange" class="hidden">
              <div class="prob-bar">
                <div id="barGr01" style="background:var(--away);"></div>
                <div id="barGr23" style="background:var(--home);"></div>
                <div id="barGr45" style="background:var(--draw);"></div>
                <div id="barGr6p" style="background:var(--accent);"></div>
              </div>
              <div id="grMetaLine" class="sub" style="margin-bottom:6px;"></div>
              <div class="gr-sub-title">Standart Ayrık Gol Aralıkları (Toplam %100)</div>
              <div id="grDisjointGrid" class="gr-disjoint-grid"></div>
              <div class="gr-sub-title">Popüler Esnek Gol Aralıkları (1-2, 0-2, 2-4, 3-6, 4-5…)</div>
              <div id="grPopularGrid" class="gr-pop-grid"></div>
              <div class="gr-sub-title">Kesin Gol Sayısı Dağılımı</div>
              <div id="grExactGrid" class="gr-pop-grid"></div>
            </div>

            <div id="viewBtts" class="hidden">
              <div class="prob-bar">
                <div id="barBttsYes" class="seg-h"></div>
                <div id="barBttsNo" class="seg-a"></div>
              </div>
              <div id="bttsMetaLine" class="sub" style="margin-bottom:10px;"></div>
              <div id="bttsCardsGrid" class="ou-grid"></div>
              <div class="gr-sub-title">Takım Gol Atma İhtimali</div>
              <div id="bttsTeamScoreGrid" class="ou-grid"></div>
              <div class="gr-sub-title">4'lü Skor Senaryosu Dağılımı (Toplam %100)</div>
              <div id="bttsScenariosGrid" class="gr-disjoint-grid"></div>
            </div>

            <div class="stats-grid" id="statsGrid"></div>
            <div id="allModelsOverview"></div>
          </div>

          <div id="lineupCard" class="card hidden">
            <details id="lineupDetails" class="lineup-details">
              <summary class="lineup-summary">
                <div>
                  <h2>Maç Günü Kadrosu (İlk 11 &amp; Yedekler)</h2>
                  <div id="lineupMeta" class="sub"></div>
                </div>
                <span class="pill lineup-toggle-hint" aria-hidden="true"></span>
              </summary>
              <div style="margin-top:14px;">
                <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px;">
                  <button type="button" id="refreshLineupBtn" class="btn-ghost" onclick="refreshOfficialLineup()">Resmi Kadroyu Kontrol Et</button>
                  <button type="button" id="recalcLineupBtn" class="btn" onclick="runPredict(true)">Kadroyla Güncelle (1 Hak)</button>
                </div>
                <div class="stats-grid" id="squadStatsGrid"></div>
                <div class="squad-grid" id="squadColumns"></div>
              </div>
            </details>
          </div>
        </section>
      </main>
    </div>
  </div>

  <div id="authModal" class="modal-backdrop hidden" onclick="if(event.target===this) closeAuthModal()">
    <div class="modal-card">
      <div class="section-head">
        <h2>Hesap</h2>
        <button type="button" class="btn-ghost" onclick="closeAuthModal()">✕</button>
      </div>
      <div class="tab-row">
        <button type="button" id="tabLogin" class="tab-btn active" onclick="setAuthMode('login')">Giriş Yap</button>
        <button type="button" id="tabReg" class="tab-btn" onclick="setAuthMode('register')">Kayıt Ol</button>
      </div>
      <div style="display:flex; flex-direction:column; gap:10px;">
        <div>
          <label for="authUser">Kullanıcı adı</label>
          <input id="authUser" autocomplete="username" placeholder="En az 3 karakter" />
        </div>
        <div>
          <label for="authPass">Şifre</label>
          <input id="authPass" type="password" autocomplete="current-password" placeholder="En az 4 karakter" />
        </div>
        <div class="sub">Üye girişiyle günlük hak 20'ye çıkar ve geçmiş tahminleriniz hesabınıza kaydedilir.</div>
        <div id="authErr" class="err hidden"></div>
        <button type="button" id="authSubmitBtn" class="btn" onclick="submitAuth()">Giriş Yap</button>
      </div>
    </div>
  </div>

  <script>
    let allTeams = [];
    let currentFixtures = [];
    let selectedFixture = null;
    let manualDraft = null;
    let lastPredictionData = null;
    let historyItems = [];
    let activeHistoryId = null;
    let authState = { authenticated: false, username: null, daily_limit: 3, used_today: 0, remaining: 3 };
    let authMode = 'login';
    let searchTimer = null;
    let availableModels = [];
    let activeModelId = 'kitsune-rich-v1';

    function modelIconSvg(id, accent) {
      if (id === 'kitsune-elo-v1') {
        return `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="${esc(accent || '#9fbaf5')}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/></svg>`;
      }
      if (id === 'kitsune-ou-v1') {
        return `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="${esc(accent || '#f4cf79')}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 16V4m0 0L3 8m4-4l4 4"/><path d="M17 8v12m0 0l4-4m-4 4l-4-4"/></svg>`;
      }
      if (id === 'kitsune-goal-range-v1') {
        return `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="${esc(accent || '#8ddfae')}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="12" width="4" height="8" rx="1"/><rect x="10" y="6" width="4" height="14" rx="1"/><rect x="17" y="9" width="4" height="11" rx="1"/></svg>`;
      }
      if (id === 'kitsune-btts-v1') {
        return `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="${esc(accent || '#f49b91')}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8h13m0 0l-3-3m3 3l-3 3"/><path d="M20 16H7m0 0l3-3m-3 3l3 3"/></svg>`;
      }
      return `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="${esc(accent || '#c4ef75')}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4l5 4 3-1 3 1 5-4-1 8-7 8-7-8z"/><circle cx="9.5" cy="12" r="1" fill="${esc(accent || '#c4ef75')}"/><circle cx="14.5" cy="12" r="1" fill="${esc(accent || '#c4ef75')}"/></svg>`;
    }

    function getModelMeta(id) {
      return availableModels.find(m => m.id === id) || null;
    }

    function renderModelExplainHtml(meta, fallbackId = '') {
      if (!meta) return `<div class="sub">${esc(fallbackId)}</div>`;
      return `
        <div class="model-explain-head">
          <strong>${esc(meta.name || meta.id)}</strong>
          <span class="pill">${esc(meta.badge || meta.version || '')}</span>
        </div>
        <div class="model-explain-target">Neyi tahmin eder? ${esc(meta.predicts || meta.tagline || '')}</div>
        <div class="sub">${esc(meta.description || '')}</div>
      `;
    }

    function renderModelsShowcase(models) {
      availableModels = models || [];
      const box = document.getElementById('modelCardsGrid');
      if (!box) return;
      box.innerHTML = availableModels.map(m => {
        const caps = (m.capabilities || []).map(c => `<span class="cap-pill">${esc(c)}</span>`).join('');
        const predictsBlock = m.predicts
          ? `<div class="model-predicts"><strong>Neyi Tahmin Eder?</strong><div>${esc(m.predicts)}</div></div>`
          : '';
        return `<div class="model-card">
          <div class="model-head">
            <div class="model-id-row">
              <div class="model-icon">${modelIconSvg(m.id, m.accent)}</div>
              <div>
                <h3 class="model-title">${esc(m.name || m.id)}</h3>
                <div class="model-tag">${esc(m.tagline || '')}</div>
              </div>
            </div>
            <span class="pill">${esc(m.badge || m.version || 'v1')}</span>
          </div>
          ${predictsBlock}
          <p class="model-desc">${esc(m.description || '')}</p>
          <div class="sub">Mimari: ${esc(m.architecture || '-')} · Sürüm: ${esc(m.version || 'v1')}</div>
          <div class="cap-list">${caps}</div>
        </div>`;
      }).join('');
    }

    function openAppScreen(push = true) {
      document.getElementById('landingPage').classList.add('hidden');
      document.getElementById('appShell').classList.remove('hidden');
      document.title = 'Maç Seçimi · Kitsune';
      if (push && window.location.pathname !== '/app') {
        history.pushState({ view: 'app' }, '', '/app');
      }
    }

    function openLandingScreen(push = true) {
      document.getElementById('appShell').classList.add('hidden');
      document.getElementById('landingPage').classList.remove('hidden');
      document.title = 'Kitsune — Zaman Kesimli 1X2 Futbol Tahmin Platformu';
      if (push && window.location.pathname !== '/') {
        history.pushState({ view: 'landing' }, '', '/');
      }
    }

    window.addEventListener('popstate', () => {
      if (window.location.pathname === '/app') openAppScreen(false);
      else openLandingScreen(false);
    });

    function selectResultModel(modelId) {
      activeModelId = modelId;
      if (lastPredictionData) renderPrediction(lastPredictionData);
    }

    function getGuestId() {
      let gid = localStorage.getItem('kitsune_guest_id');
      if (!gid) {
        gid = 'g_' + Math.random().toString(36).slice(2, 12) + Date.now().toString(36);
        localStorage.setItem('kitsune_guest_id', gid);
      }
      return gid;
    }

    function getAuthToken() {
      return localStorage.getItem('kitsune_auth_token') || '';
    }

    async function apiFetch(url, opts = {}) {
      const headers = new Headers(opts.headers || {});
      headers.set('X-Guest-Id', getGuestId());
      const tok = getAuthToken();
      if (tok) {
        headers.set('Authorization', 'Bearer ' + tok);
        headers.set('X-Session-Token', tok);
      }
      return fetch(url, { ...opts, headers });
    }

    async function parseJsonSafe(res) {
      const text = await res.text();
      try {
        return JSON.parse(text);
      } catch (e) {
        throw new Error(`Sunucu geçici yanıt veremedi (HTTP ${res.status}). Sayfayı yenileyip tekrar deneyin.`);
      }
    }

    function esc(s) {
      return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }

    function crestHtml(url, name, large = false) {
      const cls = large ? 'fx-crest-lg' : 'fx-crest';
      const phCls = large ? 'fx-crest-ph lg' : 'fx-crest-ph';
      const abbr = esc((name || '?').slice(0, 2).toUpperCase());
      if (!url) return `<span class="${phCls}">${abbr}</span>`;
      return `<img class="${cls}" src="${esc(url)}" alt="" loading="lazy" onerror="this.outerHTML='<span class=&quot;${phCls}&quot;>${abbr}</span>'" />`;
    }

    function pickLabel(code) {
      return { H: 'Ev Sahibi (MS1)', D: 'Beraberlik (MS0)', A: 'Deplasman (MS2)' }[code] || code;
    }

    function formatKickoffTr(iso) {
      if (!iso) return '-';
      const d = new Date(iso);
      if (Number.isNaN(d.getTime())) return iso;
      return d.toLocaleDateString('tr-TR', { day: 'numeric', month: 'short' }) + ' · ' +
             d.toLocaleTimeString('tr-TR', { hour: '2-digit', minute: '2-digit' });
    }

    function toggleSidebar(open) {
      document.getElementById('sidebar').classList.toggle('open', open);
      document.getElementById('sidebarBackdrop').classList.toggle('open', open);
    }

    function showSelectScreen() {
      activeHistoryId = null;
      document.getElementById('screenSelect').classList.remove('hidden');
      document.getElementById('screenPredict').classList.add('hidden');
      document.getElementById('topbarTitle').textContent = 'Maç Seçimi';
      if (window.location.pathname === '/app') document.title = 'Maç Seçimi · Kitsune';
      renderHistory();
      toggleSidebar(false);
    }

    function showPredictScreen(title = 'Tahmin Onayı') {
      document.getElementById('screenSelect').classList.add('hidden');
      document.getElementById('screenPredict').classList.remove('hidden');
      document.getElementById('topbarTitle').textContent = title;
      document.title = `${title} · Kitsune`;
      toggleSidebar(false);
    }

    function updateQuotaUI(q) {
      if (!q) return;
      authState.daily_limit = q.daily_limit ?? authState.daily_limit;
      authState.used_today = q.used_today ?? authState.used_today;
      authState.remaining = q.remaining ?? Math.max(0, authState.daily_limit - authState.used_today);
      const pct = Math.max(0, Math.min(100, (authState.remaining / Math.max(1, authState.daily_limit)) * 100));
      document.getElementById('quotaNum').textContent = `${authState.remaining} / ${authState.daily_limit}`;
      document.getElementById('quotaFill').style.width = pct + '%';
      document.getElementById('quotaSub').textContent = authState.authenticated
        ? (authState.role === 'admin' ? `Admin · Günlük ${authState.daily_limit} hak` : `Üye · Günlük ${authState.daily_limit} hak`)
        : 'Misafir · 3/gün (Üye: 20/gün)';
      document.getElementById('mobileQuotaBadge').textContent = `Kalan Hak: ${authState.remaining}/${authState.daily_limit}`;
      document.getElementById('predictQuotaHint').textContent = `Kalan Hak: ${authState.remaining} / ${authState.daily_limit}`;
      document.getElementById('authUserLabel').textContent = authState.authenticated ? `@${authState.username}` : 'Misafir';
      const authBtn = document.getElementById('authActionBtn');
      if (authState.authenticated) {
        authBtn.textContent = 'Çıkış';
        authBtn.onclick = logoutAuth;
      } else {
        authBtn.textContent = 'Giriş / Kayıt';
        authBtn.onclick = openAuthModal;
      }
    }

    function renderHistory() {
      const box = document.getElementById('historyList');
      if (!historyItems.length) {
        box.innerHTML = '<div class="hist-empty">Henüz kayıtlı tahmin yok.</div>';
        return;
      }
      box.innerHTML = historyItems.map((h, i) => {
        const cls = activeHistoryId === h.id ? ' active' : '';
        return `<button type="button" class="hist-item${cls}" onclick="openHistoryItem(${i})">
          <div class="hist-title">${esc(h.home_label)} vs ${esc(h.away_label)}</div>
          <div class="hist-sub"><span>${esc(h.league_code)} · ${esc(h.pick_label)}</span><span>%${(Number(h.p_home)*100).toFixed(0)}</span></div>
        </button>`;
      }).join('');
    }

    function openHistoryItem(idx) {
      const item = historyItems[idx];
      if (!item || !item.payload) return;
      activeHistoryId = item.id;
      selectedFixture = null;
      manualDraft = null;
      const mi = item.payload.match_info || {};
      populateConfirmCard(mi.home_label, mi.away_label, '', '', `${mi.league_code || ''} · ${formatKickoffTr(mi.kickoff_utc)}`);
      document.getElementById('confirmCard').classList.add('hidden');
      const ld = document.getElementById('lineupDetails');
      if (ld) ld.open = false;
      showPredictScreen(`${mi.home_label} vs ${mi.away_label}`);
      renderPrediction(item.payload);
      renderHistory();
    }

    async function refreshAuthStatus() {
      try {
        const res = await apiFetch('/v1/auth/status');
        const data = await res.json();
        if (res.ok) {
          authState = data;
          historyItems = data.history || [];
          updateQuotaUI(data);
          renderHistory();
        }
      } catch (e) {}
    }

    function openAuthModal() {
      document.getElementById('authErr').classList.add('hidden');
      document.getElementById('authModal').classList.remove('hidden');
    }

    function closeAuthModal() {
      document.getElementById('authModal').classList.add('hidden');
    }

    function setAuthMode(mode) {
      authMode = mode;
      document.getElementById('tabLogin').classList.toggle('active', mode === 'login');
      document.getElementById('tabReg').classList.toggle('active', mode === 'register');
      document.getElementById('authSubmitBtn').textContent = mode === 'login' ? 'Giriş Yap' : 'Kayıt Ol';
    }

    async function submitAuth() {
      const err = document.getElementById('authErr');
      err.classList.add('hidden');
      const username = document.getElementById('authUser').value.trim();
      const password = document.getElementById('authPass').value;
      const url = authMode === 'login' ? '/v1/auth/login' : '/v1/auth/register';
      try {
        const res = await apiFetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ username, password }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error?.message || 'İşlem başarısız');
        if (data.token) localStorage.setItem('kitsune_auth_token', data.token);
        authState = data;
        historyItems = data.history || [];
        updateQuotaUI(data);
        renderHistory();
        closeAuthModal();
      } catch (e) {
        err.textContent = e.message;
        err.classList.remove('hidden');
      }
    }

    async function logoutAuth() {
      await apiFetch('/v1/auth/logout', { method: 'POST', body: '{}' });
      localStorage.removeItem('kitsune_auth_token');
      await refreshAuthStatus();
    }

    function applyDrawMargin(modelOut, dmRaw) {
      const dm = Math.max(0, Math.min(Number(dmRaw) || 0, 0.50));
      const rawH = modelOut.raw_p_home ?? modelOut.p_home;
      const rawD = modelOut.raw_p_draw ?? modelOut.p_draw;
      const rawA = modelOut.raw_p_away ?? modelOut.p_away;
      const wD = rawD * Math.exp(dm * 3.5);
      const total = Math.max(rawH + wD + rawA, 1e-12);
      const ph = rawH / total, pd = wD / total, pa = rawA / total;
      let balanced = modelOut.argmax_pick;
      if (pd >= Math.max(ph, pa) - dm || (Math.abs(ph - pa) <= dm && pd >= 0.22)) {
        balanced = 'D';
      } else {
        balanced = ph >= pd && ph >= pa ? 'H' : (pa >= pd && pa >= ph ? 'A' : 'D');
      }
      return {
        p_home: ph, p_draw: pd, p_away: pa,
        odds_ms1: 1.0 / Math.max(ph, 1e-6),
        odds_ms0: 1.0 / Math.max(pd, 1e-6),
        odds_ms2: 1.0 / Math.max(pa, 1e-6),
        argmax_label: modelOut.argmax_label,
        balanced_label: pickLabel(balanced),
      };
    }

    function onDrawMarginChange(val) {
      const num = Number.parseFloat(val) || 0;
      document.getElementById('drawMarginVal').textContent = num.toFixed(2);
      if (lastPredictionData) renderPrediction(lastPredictionData, num);
    }

    async function initApp() {
      if (window.location.pathname === '/app') openAppScreen(false);
      else openLandingScreen(false);
      const tomorrow = new Date(Date.now() + 24 * 3600 * 1000);
      document.getElementById('kickoffInput').value = tomorrow.toISOString().slice(0, 16);
      try {
        const [hRes, tRes, mRes] = await Promise.all([apiFetch('/health'), apiFetch('/v1/teams'), apiFetch('/v1/models')]);
        const health = await hRes.json();
        const tData = await tRes.json();
        const mData = await mRes.json();
        document.getElementById('statusBadge').textContent = `${health.total_matches.toLocaleString('tr-TR')} maç`;
        document.getElementById('landingStatsBadge').textContent = `${health.total_matches.toLocaleString('tr-TR')} maç · ${health.total_teams} takım`;
        renderModelsShowcase(mData.data || []);

        allTeams = tData.teams || [];
        const sel = document.getElementById('leagueSel');
        const entries = Object.entries(tData.leagues || {});
        sel.add(new Option('UEFA — Avrupa Kupaları', 'UEFA', true, true));
        for (const [code, name] of entries) {
          if (code !== 'UEFA') sel.add(new Option(`${code} — ${name}`, code));
        }
        filterTeams();
      } catch (e) {
        document.getElementById('statusBadge').textContent = 'Bağlantı hatası';
      }
      await Promise.all([refreshAuthStatus(), loadFixtures()]);
    }

    function onFixtureSearchInput() {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(loadFixtures, 320);
    }

    async function loadFixtures() {
      const box = document.getElementById('fixtureList');
      const lg = document.getElementById('fixtureLeagueSel').value;
      const q = document.getElementById('fixtureSearch').value.trim();
      box.innerHTML = '<div class="fx-empty">Fikstürler yükleniyor…</div>';
      try {
        const res = await apiFetch(`/v1/fixtures?league=${encodeURIComponent(lg)}&q=${encodeURIComponent(q)}`);
        const data = await parseJsonSafe(res);
        if (!res.ok) throw new Error(data.error?.message || 'Fikstür alınamadı');
        currentFixtures = data.fixtures || [];
        renderFixtures(currentFixtures);
      } catch (e) {
        box.innerHTML = `<div class="fx-empty">${esc(e.message)}</div>`;
      }
    }

    function renderFixtures(fixtures) {
      const box = document.getElementById('fixtureList');
      if (!fixtures.length) {
        box.innerHTML = '<div class="fx-empty">Gelecek maç bulunamadı.</div>';
        return;
      }
      box.innerHTML = fixtures.map((fx, idx) => {
        const activeCls = selectedFixture && selectedFixture.event_id === fx.event_id ? ' active' : '';
        return `<button type="button" class="fx-row${activeCls}" onclick="selectFixture(${idx})">
          <span class="fx-side home">${crestHtml(fx.home_logo, fx.home_name)}<span class="fx-name">${esc(fx.home_name)}</span></span>
          <span class="fx-dash">-</span>
          <span class="fx-side away"><span class="fx-name">${esc(fx.away_name)}</span>${crestHtml(fx.away_logo, fx.away_name)}</span>
          <span class="fx-time"><span class="fx-lg">${esc(fx.league_code)}</span><span>${esc(formatKickoffTr(fx.kickoff_utc))}</span></span>
        </button>`;
      }).join('');
    }

    function populateConfirmCard(hName, aName, hLogo, aLogo, metaText) {
      document.getElementById('confHomeName').textContent = hName;
      document.getElementById('confAwayName').textContent = aName;
      document.getElementById('confHomeLogo').innerHTML = crestHtml(hLogo, hName, true);
      document.getElementById('confAwayLogo').innerHTML = crestHtml(aLogo, aName, true);
      document.getElementById('confMeta').textContent = metaText;
    }

    function selectFixture(idx) {
      const fx = currentFixtures[idx];
      if (!fx) return;
      selectedFixture = fx;
      manualDraft = null;
      activeHistoryId = null;
      lastPredictionData = null;
      document.getElementById('confirmCard').classList.remove('hidden');
      document.getElementById('resultCard').classList.add('hidden');
      document.getElementById('lineupCard').classList.add('hidden');
      const ld = document.getElementById('lineupDetails');
      if (ld) ld.open = false;
      document.getElementById('predictErr').classList.add('hidden');
      populateConfirmCard(
        fx.home_name, fx.away_name, fx.home_logo, fx.away_logo,
        `${fx.league_name} · ${formatKickoffTr(fx.kickoff_utc)}`
      );
      renderFixtures(currentFixtures);
      showPredictScreen(`${fx.home_name} vs ${fx.away_name}`);
    }

    function selectManualMatch() {
      const errBox = document.getElementById('selectErr');
      errBox.classList.add('hidden');
      const home = teamValue('homeInput'), away = teamValue('awayInput');
      if (!home || !away) {
        errBox.textContent = 'Lütfen iki takımı da girin.';
        errBox.classList.remove('hidden');
        return;
      }
      if (home.toLocaleLowerCase('tr-TR') === away.toLocaleLowerCase('tr-TR')) {
        errBox.textContent = 'Ev sahibi ve deplasman takımları farklı olmalı.';
        errBox.classList.remove('hidden');
        return;
      }
      const koRaw = document.getElementById('kickoffInput').value;
      if (!koRaw) {
        errBox.textContent = 'Lütfen maç saatini girin.';
        errBox.classList.remove('hidden');
        return;
      }
      selectedFixture = null;
      activeHistoryId = null;
      lastPredictionData = null;
      const lg = document.getElementById('leagueSel').value;
      manualDraft = { home, away, league_code: lg, kickoff_utc: koRaw + ':00Z' };
      document.getElementById('confirmCard').classList.remove('hidden');
      document.getElementById('resultCard').classList.add('hidden');
      document.getElementById('lineupCard').classList.add('hidden');
      const ld = document.getElementById('lineupDetails');
      if (ld) ld.open = false;
      document.getElementById('predictErr').classList.add('hidden');
      populateConfirmCard(
        document.getElementById('homeInput').value.trim(),
        document.getElementById('awayInput').value.trim(),
        '', '', `${lg} · ${formatKickoffTr(manualDraft.kickoff_utc)}`
      );
      showPredictScreen('Tahmin Onayı');
    }

    function filterTeams() {
      const lg = document.getElementById('leagueSel').value;
      const list = (lg === 'UEFA' || lg === 'UCL' || lg === 'UEL' || lg === 'UECL')
        ? allTeams
        : allTeams.filter(t => t.league === lg);
      for (const id of ['homeList', 'awayList']) {
        const datalist = document.getElementById(id);
        datalist.replaceChildren(...list.map(t => new Option(t.label, t.label)));
      }
    }

    function teamValue(id) {
      const value = document.getElementById(id).value.trim();
      return allTeams.find(t => t.label === value)?.team_id || value;
    }

    function collectCustomLineup() {
      const selects = document.querySelectorAll('#squadColumns select[data-side][data-pid]');
      if (!selects.length) return null;
      const res = { home_starter_ids: [], home_bench_ids: [], away_starter_ids: [], away_bench_ids: [] };
      selects.forEach(sel => {
        const side = sel.dataset.side, pid = sel.dataset.pid, role = sel.value;
        if (role === 'starter') res[`${side}_starter_ids`].push(pid);
        else if (role === 'bench') res[`${side}_bench_ids`].push(pid);
      });
      return res;
    }

    async function runPredict(useCustomLineup = false) {
      const btn = document.getElementById('predictBtn');
      const errBox = document.getElementById('predictErr');
      errBox.classList.add('hidden');
      btn.disabled = true;
      try {
        let body;
        if (selectedFixture) {
          body = {
            home: selectedFixture.home_team_id || selectedFixture.home_name,
            away: selectedFixture.away_team_id || selectedFixture.away_name,
            league_code: selectedFixture.league_code,
            kickoff_utc: selectedFixture.kickoff_utc,
            event_id: selectedFixture.event_id,
            espn_league_slug: selectedFixture.espn_league_slug,
            home_espn_id: selectedFixture.home_espn_id,
            away_espn_id: selectedFixture.away_espn_id,
            horizon: document.getElementById('horizonSel').value,
            draw_margin: parseFloat(document.getElementById('drawMargin').value),
            include_lineup: true,
          };
        } else if (manualDraft) {
          body = {
            ...manualDraft,
            horizon: document.getElementById('horizonSel').value,
            draw_margin: parseFloat(document.getElementById('drawMargin').value),
            include_lineup: true,
          };
        } else {
          throw new Error('Önce bir maç seçin.');
        }
        if (useCustomLineup) body.custom_lineup = collectCustomLineup();

        const res = await apiFetch('/v1/predict', {
          method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
        });
        const data = await parseJsonSafe(res);
        if (!res.ok) throw new Error(data.error?.message || 'Tahmin hatası');
        if (data.quota) updateQuotaUI(data.quota);
        if (data.history_id) activeHistoryId = data.history_id;
        renderPrediction(data);
        await refreshAuthStatus();
      } catch (e) {
        errBox.textContent = e.message;
        errBox.classList.remove('hidden');
      } finally {
        btn.disabled = false;
      }
    }

    async function refreshOfficialLineup() {
      const btn = document.getElementById('refreshLineupBtn');
      btn.disabled = true;
      try {
        const params = new URLSearchParams();
        if (selectedFixture) {
          params.set('event_id', selectedFixture.event_id || '');
          params.set('league', selectedFixture.league_code || '');
          params.set('espn_league_slug', selectedFixture.espn_league_slug || '');
          params.set('home_espn_id', selectedFixture.home_espn_id || '');
          params.set('away_espn_id', selectedFixture.away_espn_id || '');
          params.set('home', selectedFixture.home_name || '');
          params.set('away', selectedFixture.away_name || '');
        } else if (manualDraft) {
          params.set('league', manualDraft.league_code);
          params.set('home', manualDraft.home);
          params.set('away', manualDraft.away);
        }
        params.set('force_refresh', 'true');
        const res = await apiFetch('/v1/lineup?' + params.toString());
        const lu = await res.json();
        if (res.ok && lastPredictionData) {
          lastPredictionData.lineup = lu;
          renderLineup(lu, lastPredictionData.models['kitsune-rich-v1'], lastPredictionData.key_features);
        }
      } finally {
        btn.disabled = false;
      }
    }

    function renderPrediction(data, overrideDm = null) {
      lastPredictionData = data;
      const dm = overrideDm !== null ? overrideDm : (Number.parseFloat(document.getElementById('drawMargin')?.value) || 0);
      const m = data.match_info;
      const modelsMap = data.models || {};
      if (!modelsMap[activeModelId]) {
        activeModelId = modelsMap['kitsune-rich-v1'] ? 'kitsune-rich-v1' : (Object.keys(modelsMap)[0] || 'kitsune-rich-v1');
      }
      const activeId = activeModelId;
      const kf = data.key_features || {};

      document.getElementById('resultCard').classList.remove('hidden');
      document.getElementById('resTitle').textContent = `${m.home_label} vs ${m.away_label}`;
      document.getElementById('resMeta').textContent =
        `${m.league_name} (${m.horizon}) · Kesim: ${m.cutoff_at} · Maç: ${m.home_matches_found} / ${m.away_matches_found}`;

      const badgeSquad = document.getElementById('badgeSquad');
      if (m.lineup_status === 'resmi') {
        badgeSquad.textContent = 'Resmi Kadro';
        badgeSquad.className = 'pill pill-ok';
      } else if (m.lineup_status === 'beklenen') {
        badgeSquad.textContent = 'Tahmini Kadro';
        badgeSquad.className = 'pill pill-warn';
      } else {
        badgeSquad.textContent = 'Kadro Yok';
        badgeSquad.className = 'pill';
      }

      const tabsOrder = availableModels.length
        ? availableModels.map(x => x.id)
        : Object.keys(modelsMap);
      document.getElementById('resultModelTabs').innerHTML = tabsOrder
        .filter(id => modelsMap[id])
        .map(id => {
          const meta = getModelMeta(id);
          const lbl = meta ? meta.name : id;
          return `<button type="button" class="model-tab-btn${id === activeId ? ' active' : ''}" onclick="selectResultModel('${esc(id)}')">${esc(lbl)}</button>`;
        }).join('');

      document.getElementById('resModelInfo').innerHTML = renderModelExplainHtml(getModelMeta(activeId), activeId);

      const view1x2 = document.getElementById('view1x2');
      const viewOu = document.getElementById('viewOverUnder');
      const viewGr = document.getElementById('viewGoalRange');
      const viewBt = document.getElementById('viewBtts');
      view1x2.classList.add('hidden');
      viewOu.classList.add('hidden');
      viewGr.classList.add('hidden');
      viewBt.classList.add('hidden');

      const renderOuCardHtml = (lo, titleText, isPrimary) => {
        const oPct = (lo.p_over * 100).toFixed(1);
        const uPct = (lo.p_under * 100).toFixed(1);
        const overWin = lo.p_over >= lo.p_under;
        return `<div class="ou-card${isPrimary ? ' primary' : ''}">
          <div class="ou-head">
            <span>${esc(titleText)}</span>
            <span class="pill">${esc(lo.pick)} (%${(lo.pick_prob * 100).toFixed(1)})</span>
          </div>
          <div class="prob-bar" style="height:8px;margin:6px 0;">
            <div class="seg-h" style="width:${oPct}%;"></div>
            <div class="seg-a" style="width:${uPct}%;"></div>
          </div>
          <div class="ou-sides">
            <div class="ou-side${overWin ? ' win' : ''}">
              <div class="ou-side-lbl">${esc(lo.over_code)} · Üst</div>
              <div class="ou-side-val">%${oPct}</div>
              <div class="odd-prob">Adil Oran: ${Number(lo.odds_over).toFixed(2)}</div>
            </div>
            <div class="ou-side${!overWin ? ' win' : ''}">
              <div class="ou-side-lbl">${esc(lo.under_code)} · Alt</div>
              <div class="ou-side-val">%${uPct}</div>
              <div class="odd-prob">Adil Oran: ${Number(lo.odds_under).toFixed(2)}</div>
            </div>
          </div>
        </div>`;
      };

      if (activeId === 'kitsune-ou-v1' && modelsMap['kitsune-ou-v1']) {
        viewOu.classList.remove('hidden');
        const ou = modelsMap['kitsune-ou-v1'];
        document.getElementById('badgeArgmax').textContent = `2.5 Ana: ${ou.pick_label} (${ou.pick})`;
        document.getElementById('badgeBalanced').textContent = `En Güçlü: ${ou.balanced_label}`;

        const pOverPct = (ou.p_over * 100).toFixed(1);
        const pUnderPct = (ou.p_under * 100).toFixed(1);
        document.getElementById('barOuOver').style.width = pOverPct + '%';
        document.getElementById('barOuUnder').style.width = pUnderPct + '%';
        const gShift = Number(ou.squad_goal_shift || 0);
        const shiftTxt = gShift ? ` · Kadro Gol Kayması: ${gShift >= 0 ? '+' : ''}${gShift.toFixed(2)}` : '';
        const teamExpTxt = (ou.expected_home_goals !== undefined && ou.expected_away_goals !== undefined)
          ? ` (Ev: ${Number(ou.expected_home_goals).toFixed(2)} · Dep: ${Number(ou.expected_away_goals).toFixed(2)})`
          : '';
        document.getElementById('ouMetaLine').textContent =
          `Beklenen Toplam Gol: ${Number(ou.expected_total_goals).toFixed(2)}${teamExpTxt} · 2.5 Üst %${pOverPct} / 2.5 Alt %${pUnderPct}${shiftTxt}`;

        const lineOrder = ['1.5', '2.5', '3.5', '4.5'];
        document.getElementById('ouLinesGrid').innerHTML = lineOrder
          .filter(ln => ou.lines && ou.lines[ln])
          .map(ln => renderOuCardHtml(ou.lines[ln], `${ln} Alt / Üst`, ln === '2.5'))
          .join('');

        const tl = ou.team_lines || {};
        const teamCards = [];
        for (const [sideKey, sideTitle] of [['home', 'Ev Sahibi'], ['away', 'Deplasman']]) {
          for (const ln of ['0.5', '1.5']) {
            if (tl[sideKey] && tl[sideKey][ln]) {
              teamCards.push(renderOuCardHtml(tl[sideKey][ln], `${sideTitle} ${ln} Alt / Üst`, ln === '0.5'));
            }
          }
        }
        document.getElementById('ouTeamLinesGrid').innerHTML = teamCards.join('');
      } else if (activeId === 'kitsune-btts-v1' && modelsMap['kitsune-btts-v1']) {
        viewBt.classList.remove('hidden');
        const bt = modelsMap['kitsune-btts-v1'];
        document.getElementById('badgeArgmax').textContent = `KG Tahmini: ${bt.pick} (${bt.pick_code})`;
        document.getElementById('badgeBalanced').textContent = `Senaryo: ${bt.balanced_label}`;

        const yesPct = (bt.p_yes * 100).toFixed(1);
        const noPct = (bt.p_no * 100).toFixed(1);
        document.getElementById('barBttsYes').style.width = yesPct + '%';
        document.getElementById('barBttsNo').style.width = noPct + '%';
        document.getElementById('bttsMetaLine').textContent =
          `Beklenen Gol -> Ev: ${Number(bt.expected_home_goals).toFixed(2)} · Dep: ${Number(bt.expected_away_goals).toFixed(2)} · KG Var %${yesPct} / KG Yok %${noPct}`;

        const yesWin = bt.p_yes >= bt.p_no;
        document.getElementById('bttsCardsGrid').innerHTML = `
          <div class="odd-box" style="${yesWin ? 'border-color:rgba(141,223,174,.55);' : ''}">
            <div class="odd-title">KG Var (İki Takım da Gol Atar)</div>
            <div class="odd-val">${Number(bt.odds_yes).toFixed(2)}</div>
            <div class="odd-prob">%${yesPct} Olasılık</div>
          </div>
          <div class="odd-box" style="${!yesWin ? 'border-color:rgba(159,186,245,.55);' : ''}">
            <div class="odd-title">KG Yok (En Az Biri Gol Atamaz)</div>
            <div class="odd-val">${Number(bt.odds_no).toFixed(2)}</div>
            <div class="odd-prob">%${noPct} Olasılık</div>
          </div>
        `;

        document.getElementById('bttsTeamScoreGrid').innerHTML = `
          <div class="gr-chip">
            <div class="gr-chip-title">Ev Sahibi Gol Atar (1+)</div>
            <div class="gr-chip-prob">%${(bt.p_home_scores * 100).toFixed(1)}</div>
            <div class="odd-prob">Adil Oran: ${Number(bt.odds_home_scores).toFixed(2)}</div>
          </div>
          <div class="gr-chip">
            <div class="gr-chip-title">Deplasman Gol Atar (1+)</div>
            <div class="gr-chip-prob">%${(bt.p_away_scores * 100).toFixed(1)}</div>
            <div class="odd-prob">Adil Oran: ${Number(bt.odds_away_scores).toFixed(2)}</div>
          </div>
        `;

        const sc = bt.scenarios || {};
        const scOrder = ['both', 'home_only', 'away_only', 'none'];
        document.getElementById('bttsScenariosGrid').innerHTML = scOrder
          .filter(k => sc[k])
          .map(k => {
            const obj = sc[k];
            const isBest = bt.balanced_pick === k;
            return `<div class="gr-chip${isBest ? ' win' : ''}">
              <div class="gr-chip-title">${esc(obj.label.split(' (')[0])}</div>
              <div class="gr-chip-prob">%${(obj.prob * 100).toFixed(1)}</div>
              <div class="odd-prob">Oran: ${Number(obj.odds).toFixed(2)}</div>
            </div>`;
          }).join('');
      } else if (activeId === 'kitsune-goal-range-v1' && modelsMap['kitsune-goal-range-v1']) {
        viewGr.classList.remove('hidden');
        const gr = modelsMap['kitsune-goal-range-v1'];
        document.getElementById('badgeArgmax').textContent = `Ayrık Tercih: ${gr.pick_label} (%${(gr.pick_prob * 100).toFixed(1)})`;
        document.getElementById('badgeBalanced').textContent = `Esnek: ${gr.balanced_label}`;

        const dj = gr.disjoint_ranges || {};
        document.getElementById('barGr01').style.width = ((dj['0-1']?.prob || 0) * 100).toFixed(1) + '%';
        document.getElementById('barGr23').style.width = ((dj['2-3']?.prob || 0) * 100).toFixed(1) + '%';
        document.getElementById('barGr45').style.width = ((dj['4-5']?.prob || 0) * 100).toFixed(1) + '%';
        document.getElementById('barGr6p').style.width = ((dj['6+']?.prob || 0) * 100).toFixed(1) + '%';
        document.getElementById('grMetaLine').textContent =
          `Beklenen Toplam Gol: ${Number(gr.expected_total_goals).toFixed(2)} · Mavi: 0-1 · Yeşil: 2-3 · Sarı: 4-5 · Açık Yeşil: 6+`;

        const djOrder = ['0-1', '2-3', '4-5', '6+'];
        document.getElementById('grDisjointGrid').innerHTML = djOrder
          .filter(k => dj[k])
          .map(k => {
            const obj = dj[k];
            const isBest = gr.pick === k;
            return `<div class="gr-chip${isBest ? ' win' : ''}">
              <div class="gr-chip-title">${esc(obj.label)}</div>
              <div class="gr-chip-prob">%${(obj.prob * 100).toFixed(1)}</div>
              <div class="odd-prob">Oran: ${Number(obj.odds).toFixed(2)}</div>
            </div>`;
          }).join('');

        const pop = gr.popular_ranges || {};
        const popOrder = ['0-2', '1-2', '1-3', '2-4', '3-4', '3-5', '3-6', '4-5', '4-6'];
        document.getElementById('grPopularGrid').innerHTML = popOrder
          .filter(k => pop[k])
          .map(k => {
            const obj = pop[k];
            const isBest = gr.balanced_pick === k;
            return `<div class="gr-chip${isBest ? ' win' : ''}">
              <div class="gr-chip-title">${esc(obj.label)}</div>
              <div class="gr-chip-prob">%${(obj.prob * 100).toFixed(1)}</div>
              <div class="odd-prob">Oran: ${Number(obj.odds).toFixed(2)}</div>
            </div>`;
          }).join('');

        const ex = gr.exact_goals || {};
        const exOrder = ['0', '1', '2', '3', '4', '5', '6+'];
        document.getElementById('grExactGrid').innerHTML = exOrder
          .filter(k => ex[k] !== undefined)
          .map(k => {
            const p = Number(ex[k]);
            return `<div class="gr-chip">
              <div class="gr-chip-title">${esc(k)} Gol</div>
              <div class="gr-chip-prob">%${(p * 100).toFixed(1)}</div>
              <div class="odd-prob">Oran: ${(1.0 / Math.max(p, 1e-6)).toFixed(2)}</div>
            </div>`;
          }).join('');
      } else {
        view1x2.classList.remove('hidden');
        const main1x2Id = activeId === 'kitsune-elo-v1' ? 'kitsune-elo-v1' : 'kitsune-rich-v1';
        const altId = main1x2Id === 'kitsune-rich-v1' ? 'kitsune-elo-v1' : 'kitsune-rich-v1';
        const richRaw = modelsMap[main1x2Id] || modelsMap['kitsune-rich-v1'];
        const r = applyDrawMargin(richRaw, dm);
        const el = applyDrawMargin(modelsMap[altId] || richRaw, dm);
        const altTag = altId === 'kitsune-elo-v1' ? 'Elo' : 'Rich';

        document.getElementById('badgeArgmax').textContent = `Standart: ${r.argmax_label}`;
        document.getElementById('badgeBalanced').textContent = `Dengeli: ${r.balanced_label}`;

        const ph = (r.p_home * 100).toFixed(1), pd = (r.p_draw * 100).toFixed(1), pa = (r.p_away * 100).toFixed(1);
        document.getElementById('barH').style.width = ph + '%';
        document.getElementById('barD').style.width = pd + '%';
        document.getElementById('barA').style.width = pa + '%';

        document.getElementById('oddH').textContent = r.odds_ms1.toFixed(2);
        document.getElementById('oddD').textContent = r.odds_ms0.toFixed(2);
        document.getElementById('oddA').textContent = r.odds_ms2.toFixed(2);
        document.getElementById('probH').textContent = `%${ph} (${altTag}: ${el.odds_ms1.toFixed(2)})`;
        document.getElementById('probD').textContent = `%${pd} (${altTag}: ${el.odds_ms0.toFixed(2)})`;
        document.getElementById('probA').textContent = `%${pa} (${altTag}: ${el.odds_ms2.toFixed(2)})`;
      }

      const expGoals = kf.expected_total_goals ?? modelsMap['kitsune-ou-v1']?.expected_total_goals;
      const shiftVal = kf.squad_elo_shift ?? 0;
      const shiftStr = (shiftVal >= 0 ? '+' : '') + Number(shiftVal).toFixed(1);
      const stats = [
        ['Ev Elo', kf.elo_home?.toFixed(0) ?? '-'],
        ['Dep Elo', kf.elo_away?.toFixed(0) ?? '-'],
        ['Elo Farkı', (kf.elo_cross_diff >= 0 ? '+' : '') + (kf.elo_cross_diff?.toFixed(1) ?? '-')],
        ['Beklenen Gol', expGoals !== undefined && expGoals !== null ? Number(expGoals).toFixed(2) : '-'],
        ['Kadro Etkisi', shiftStr],
        ['Ev Gol (EWM)', kf.home_goals_for_ewm?.toFixed(2) ?? '-'],
        ['Dep Gol (EWM)', kf.away_goals_for_ewm?.toFixed(2) ?? '-'],
        ['H2H', `${kf.h2h_matches ?? 0} maç (${kf.h2h_home_gd_shrunk ?? 0})`],
      ];
      document.getElementById('statsGrid').innerHTML = stats.map(
        ([k, v]) => `<div class="stat-item"><div class="stat-k">${k}</div><div class="stat-v">${v}</div></div>`
      ).join('');

      const qCards = [];
      if (modelsMap['kitsune-rich-v1']) {
        const rSum = applyDrawMargin(modelsMap['kitsune-rich-v1'], dm);
        qCards.push(`<button type="button" class="quick-card" onclick="selectResultModel('kitsune-rich-v1')">
          <div class="odd-title">1X2 · Kitsune Rich v1</div>
          <div class="stat-v">${esc(rSum.balanced_label)}</div>
          <div class="odd-prob">%${(rSum.p_home*100).toFixed(0)} / %${(rSum.p_draw*100).toFixed(0)} / %${(rSum.p_away*100).toFixed(0)}</div>
        </button>`);
      }
      if (modelsMap['kitsune-ou-v1']) {
        const ouSum = modelsMap['kitsune-ou-v1'];
        qCards.push(`<button type="button" class="quick-card" onclick="selectResultModel('kitsune-ou-v1')">
          <div class="odd-title">Alt/Üst · Kitsune Alt/Üst v1</div>
          <div class="stat-v">${esc(ouSum.pick_label)} (${esc(ouSum.pick)})</div>
          <div class="odd-prob">2.5Ü %${(ouSum.p_over*100).toFixed(1)} · 2.5A %${(ouSum.p_under*100).toFixed(1)}</div>
        </button>`);
      }
      if (modelsMap['kitsune-goal-range-v1']) {
        const grSum = modelsMap['kitsune-goal-range-v1'];
        const p12 = grSum.popular_ranges?.['1-2']?.prob;
        const p02 = grSum.popular_ranges?.['0-2']?.prob;
        qCards.push(`<button type="button" class="quick-card" onclick="selectResultModel('kitsune-goal-range-v1')">
          <div class="odd-title">Gol Aralığı · Kitsune v1</div>
          <div class="stat-v">${esc(grSum.pick_label)} (%${(grSum.pick_prob*100).toFixed(1)})</div>
          <div class="odd-prob">1-2: %${p12 ? (p12*100).toFixed(1) : '-'} · 0-2: %${p02 ? (p02*100).toFixed(1) : '-'}</div>
        </button>`);
      }
      if (modelsMap['kitsune-btts-v1']) {
        const btSum = modelsMap['kitsune-btts-v1'];
        qCards.push(`<button type="button" class="quick-card" onclick="selectResultModel('kitsune-btts-v1')">
          <div class="odd-title">KG Var/Yok · Kitsune v1</div>
          <div class="stat-v">${esc(btSum.pick_label)} (%${(btSum.pick_prob*100).toFixed(1)})</div>
          <div class="odd-prob">Var %${(btSum.p_yes*100).toFixed(1)} · Yok %${(btSum.p_no*100).toFixed(1)}</div>
        </button>`);
      }
      document.getElementById('allModelsOverview').innerHTML = qCards.length
        ? `<div class="quick-summary-grid">${qCards.join('')}</div>`
        : '';

      const lineupBase = modelsMap['kitsune-rich-v1'] || modelsMap[activeId] || {};
      renderLineup(data.lineup, lineupBase, kf);
    }

    function renderLineup(lineup, richRaw, kf) {
      const card = document.getElementById('lineupCard');
      if (!lineup || lineup.status === 'bilinmiyor') {
        card.classList.add('hidden');
        return;
      }
      card.classList.remove('hidden');
      const statusText = lineup.status === 'resmi' ? 'Resmi Kadro' : 'Tahmini Kadro';
      const customNote = lineup.is_custom ? ' · Düzenlendi' : '';
      const baseNote = (richRaw.base_p_home !== undefined)
        ? ` · Baz: %${(richRaw.base_p_home*100).toFixed(1)} / %${(richRaw.base_p_draw*100).toFixed(1)} / %${(richRaw.base_p_away*100).toFixed(1)}`
        : '';
      document.getElementById('lineupMeta').textContent = statusText + customNote + baseNote;

      const hm = lineup.home?.metrics || {};
      const am = lineup.away?.metrics || {};
      const sStats = [
        ['Ev 11 / Yedek', `${hm.xi_strength ?? '-'} / ${hm.bench_strength ?? '-'}`],
        ['Dep 11 / Yedek', `${am.xi_strength ?? '-'} / ${am.bench_strength ?? '-'}`],
        ['Omurga', `%${Math.round((hm.backbone_continuity ?? 0)*100)} vs %${Math.round((am.backbone_continuity ?? 0)*100)}`],
        ['Tamlık', `${hm.completeness_delta ?? 0} vs ${am.completeness_delta ?? 0}`],
      ];
      document.getElementById('squadStatsGrid').innerHTML = sStats.map(
        ([k, v]) => `<div class="stat-item"><div class="stat-k">${k}</div><div class="stat-v">${v}</div></div>`
      ).join('');

      const renderPlayer = (p, side, role) => {
        const subMeta = p.pos_group === 'GK'
          ? `11:${p.starts} · Kurt:${p.saves}`
          : `11:${p.starts} · G:${p.goals} · A:${p.assists}`;
        return `<div class="pl-row">
          <span class="pl-pos">${esc(p.pos_group)}</span>
          <div style="min-width:0;">
            <div class="pl-name">${esc(p.name)}</div>
            <div class="pl-meta">${esc(subMeta)}</div>
          </div>
          <span class="pl-rate">${Number(p.rating).toFixed(1)}</span>
          <select class="pl-role" data-side="${side}" data-pid="${esc(p.player_id)}">
            <option value="starter"${role==='starter'?' selected':''}>İlk 11</option>
            <option value="bench"${role==='bench'?' selected':''}>Yedek</option>
            <option value="out"${role==='out'?' selected':''}>Dışı</option>
          </select>
        </div>`;
      };

      const renderCol = (sideData, side, titlePrefix) => {
        const starters = sideData?.starters || [];
        const bench = sideData?.bench || [];
        const out = sideData?.out || [];
        const fm = sideData?.formation ? ` (${esc(sideData.formation)})` : '';
        return `<div class="squad-col">
          <h3><span>${titlePrefix}: ${esc(sideData?.team_name || '')}${fm}</span><span class="hint">${starters.length} + ${bench.length}</span></h3>
          <div class="squad-sub">İlk 11 (${starters.length})</div>
          ${starters.map(p => renderPlayer(p, side, 'starter')).join('') || '<div class="hint">Oyuncu yok</div>'}
          <div class="squad-sub">Yedekler (${bench.length})</div>
          ${bench.map(p => renderPlayer(p, side, 'bench')).join('') || '<div class="hint">Yedek yok</div>'}
          ${out.length ? `<details style="margin-top:8px;padding-top:8px;"><summary class="hint">Diğer (${out.length})</summary>${out.map(p => renderPlayer(p, side, 'out')).join('')}</details>` : ''}
        </div>`;
      };

      document.getElementById('squadColumns').innerHTML =
        renderCol(lineup.home, 'home', 'Ev') + renderCol(lineup.away, 'away', 'Dep');
    }

    initApp();
  </script>
</body>
</html>
"""


def create_http_server(service: KitsuneAPIService, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """OpenAI uyumlu REST API ve Web UI sunucusunu olusturur."""

    class KitsuneHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Guest-Id, X-Session-Token")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _ensure_auth_store(self) -> AuthAndQuotaStore:
            if service.auth_store is None:
                service.auth_store = AuthAndQuotaStore(db_path=_default_auth_db_path(service.data_dir))
            return service.auth_store

        def _extract_auth_headers(self) -> tuple[str, str]:
            auth_h = str(self.headers.get("Authorization") or "").strip()
            token = ""
            if auth_h.lower().startswith("bearer "):
                token = auth_h[7:].strip()
            if not token:
                token = str(self.headers.get("X-Session-Token") or "").strip()
            guest_id = str(self.headers.get("X-Guest-Id") or self.client_address[0] or "anon").strip()
            return token, guest_id

        def _get_actor(self) -> dict[str, Any]:
            token, guest_id = self._extract_auth_headers()
            return self._ensure_auth_store().resolve_actor(token=token, guest_id=guest_id)

        def _safe_write(self, raw: bytes) -> None:
            try:
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_text(self, status: int, body: str, content_type: str) -> None:
            raw = body.encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self._safe_write(raw)

        def _origin(self) -> str:
            proto = str(self.headers.get("X-Forwarded-Proto") or "http").split(",")[0].strip()
            host_h = str(self.headers.get("Host") or f"{host}:{port}").strip()
            return f"{proto}://{host_h}"

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._safe_write(raw)

        def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
            self._send_json(status, {"error": {"message": message, "type": err_type}})

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Istek govdesi JSON nesnesi olmalidir.")
            return data

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)

            if path in ("/favicon.svg", "/favicon.ico"):
                self._send_text(HTTPStatus.OK, FAVICON_SVG, "image/svg+xml; charset=utf-8")
                return

            if path == "/robots.txt":
                origin = self._origin()
                robots = f"User-agent: *\nAllow: /\nAllow: /app\nDisallow: /v1/\nSitemap: {origin}/sitemap.xml\n"
                self._send_text(HTTPStatus.OK, robots, "text/plain; charset=utf-8")
                return

            if path == "/sitemap.xml":
                origin = self._origin()
                xml = (
                    '<?xml version="1.0" encoding="UTF-8"?>\n'
                    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                    f"  <url><loc>{origin}/</loc><changefreq>daily</changefreq><priority>1.0</priority></url>\n"
                    f"  <url><loc>{origin}/app</loc><changefreq>hourly</changefreq><priority>0.9</priority></url>\n"
                    "</urlset>\n"
                )
                self._send_text(HTTPStatus.OK, xml, "application/xml; charset=utf-8")
                return

            if path in ("/manifest.webmanifest", "/site.webmanifest"):
                manifest = {
                    "name": "Kitsune — 1X2 Futbol Tahmin Platformu",
                    "short_name": "Kitsune",
                    "description": "Zaman kesimli 1X2 futbol tahmin ve maç günü kadro analiz platformu.",
                    "start_url": "/app",
                    "scope": "/",
                    "display": "standalone",
                    "background_color": "#0b0f0e",
                    "theme_color": "#c4ef75",
                    "lang": "tr",
                    "icons": [{"src": "/favicon.svg", "sizes": "any", "type": "image/svg+xml"}],
                }
                self._send_text(
                    HTTPStatus.OK,
                    json.dumps(manifest, ensure_ascii=False),
                    "application/manifest+json; charset=utf-8",
                )
                return

            if path in ("/", "/app"):
                raw = WEB_UI_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self._safe_write(raw)
                return

            if path == "/health":
                ready = service._ready_event.is_set()
                status_str = "error" if service._init_error else ("ok" if ready else "initializing")
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": status_str,
                        "error": service._init_error,
                        "total_matches": service.total_matches,
                        "total_teams": len(service.teams),
                        "models": [m["id"] for m in AVAILABLE_MODELS],
                    },
                )
                return

            if path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": m["id"],
                                "object": "model",
                                "created": 1763490000,
                                "owned_by": m["owned_by"],
                                "name": m["name"],
                                "predicts": m.get("predicts", ""),
                                "tagline": m["tagline"],
                                "badge": m["badge"],
                                "version": m["version"],
                                "architecture": m["architecture"],
                                "accent": m["accent"],
                                "description": m["description"],
                                "capabilities": m["capabilities"],
                            }
                            for m in AVAILABLE_MODELS
                        ],
                    },
                )
                return

            if path == "/v1/teams":
                lg_filter = (qs.get("league") or [""])[0].strip()
                q_filter = (qs.get("q") or [""])[0].strip().lower()
                teams_out = service.teams
                if lg_filter:
                    teams_out = [t for t in teams_out if t["league"] == lg_filter]
                if q_filter:
                    teams_out = [
                        t for t in teams_out if q_filter in t["name"].lower() or q_filter in t["team_id"].lower()
                    ]
                self._send_json(HTTPStatus.OK, {"leagues": ALL_LEAGUES, "teams": teams_out})
                return

            if path == "/v1/fixtures":
                lg_filter = (qs.get("league") or ["ALL"])[0].strip()
                q_filter = (qs.get("q") or [""])[0].strip()
                try:
                    days = int((qs.get("days") or ["14"])[0])
                except ValueError:
                    days = 14
                try:
                    fixtures = service.get_upcoming_fixtures(league_code=lg_filter, query=q_filter, days=days)
                    self._send_json(
                        HTTPStatus.OK,
                        {"leagues": ALL_LEAGUES, "supported_leagues": list(ESPN_LEAGUE_SLUGS.keys()), "fixtures": fixtures},
                    )
                except Exception as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            if path == "/v1/lineup":
                event_id = (qs.get("event_id") or [""])[0].strip() or None
                lg_code = (qs.get("league") or [""])[0].strip()
                espn_slug = (qs.get("espn_league_slug") or [""])[0].strip() or None
                home_name = (qs.get("home") or [""])[0].strip()
                away_name = (qs.get("away") or [""])[0].strip()
                home_espn_id = (qs.get("home_espn_id") or [""])[0].strip() or None
                away_espn_id = (qs.get("away_espn_id") or [""])[0].strip() or None
                force_refresh = ((qs.get("force_refresh") or ["false"])[0].strip().lower() in {"1", "true", "yes"})
                try:
                    lineup = service.get_fixture_lineup(
                        event_id=event_id,
                        espn_league_slug=espn_slug,
                        league_code=lg_code,
                        home_espn_id=home_espn_id,
                        away_espn_id=away_espn_id,
                        home_name=home_name,
                        away_name=away_name,
                        force_refresh=force_refresh,
                    )
                    self._send_json(HTTPStatus.OK, lineup)
                except Exception as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            if path == "/v1/auth/status":
                try:
                    store = self._ensure_auth_store()
                    actor = self._get_actor()
                    self._send_json(HTTPStatus.OK, {**actor, "history": store.list_history(actor)})
                except Exception as exc:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "internal_error")
                return

            if path == "/v1/history":
                try:
                    store = self._ensure_auth_store()
                    actor = self._get_actor()
                    self._send_json(HTTPStatus.OK, {"history": store.list_history(actor)})
                except Exception as exc:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "internal_error")
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Bilinmeyen endpoint: {path}", "not_found_error")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, f"Gecersiz JSON: {exc}")
                return

            if path == "/v1/auth/register":
                store = self._ensure_auth_store()
                _, guest_id = self._extract_auth_headers()
                try:
                    res = store.register_user(
                        username=str(body.get("username") or ""),
                        password=str(body.get("password") or ""),
                        guest_id=guest_id,
                    )
                    self._send_json(HTTPStatus.OK, {**res, "history": store.list_history(res)})
                except Exception as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            if path == "/v1/auth/login":
                store = self._ensure_auth_store()
                _, guest_id = self._extract_auth_headers()
                try:
                    res = store.login_user(
                        username=str(body.get("username") or ""),
                        password=str(body.get("password") or ""),
                        guest_id=guest_id,
                    )
                    self._send_json(HTTPStatus.OK, {**res, "history": store.list_history(res)})
                except Exception as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            if path == "/v1/auth/logout":
                store = self._ensure_auth_store()
                token, guest_id = self._extract_auth_headers()
                store.logout_token(token)
                actor = store.resolve_actor(token="", guest_id=guest_id)
                self._send_json(HTTPStatus.OK, {**actor, "history": store.list_history(actor)})
                return

            if path == "/v1/predict":
                home = str(body.get("home") or "").strip()
                away = str(body.get("away") or "").strip()
                if not home or not away:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "'home' ve 'away' alanlari zorunludur.")
                    return
                try:
                    store = self._ensure_auth_store()
                    actor = self._get_actor()
                except Exception as exc:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"DB hatasi: {exc}", "internal_error")
                    return
                if actor["remaining"] <= 0:
                    self._send_error_json(
                        HTTPStatus.TOO_MANY_REQUESTS,
                        f"Günlük tahmin hakkınız doldu ({actor['used_today']}/{actor['daily_limit']}). Daha fazla hak için giriş yapın.",
                        "rate_limit_exceeded",
                    )
                    return
                try:
                    out = service.predict_fixture(
                        home=home,
                        away=away,
                        kickoff_utc=body.get("kickoff_utc") or body.get("kickoff"),
                        league_code=str(body.get("league_code") or body.get("league") or "UEFA"),
                        horizon=str(body.get("horizon") or "T-45m"),
                        draw_margin=float(body.get("draw_margin", 0.05)),
                        allow_fetch=bool(body.get("allow_fetch", True)),
                        event_id=body.get("event_id"),
                        espn_league_slug=body.get("espn_league_slug"),
                        home_espn_id=body.get("home_espn_id"),
                        away_espn_id=body.get("away_espn_id"),
                        include_lineup=bool(body.get("include_lineup", True)),
                        custom_lineup=body.get("custom_lineup") if isinstance(body.get("custom_lineup"), dict) else None,
                    )
                    quota_info = store.consume_quota(actor["actor_key"], actor["daily_limit"])
                    hist_item = store.save_prediction(actor, out)
                    out["quota"] = quota_info
                    out["history_id"] = hist_item["id"]
                    self._send_json(HTTPStatus.OK, out)
                except PermissionError as exc:
                    self._send_error_json(HTTPStatus.TOO_MANY_REQUESTS, str(exc), "rate_limit_exceeded")
                except Exception as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            if path == "/v1/chat/completions":
                try:
                    resp = service.handle_chat_completion(body)
                except Exception as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                    return

                if body.get("stream"):
                    chunk_payload = {
                        "id": resp["id"],
                        "object": "chat.completion.chunk",
                        "created": resp["created"],
                        "model": resp["model"],
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": resp["choices"][0]["message"]["content"]},
                                "finish_reason": None,
                            }
                        ],
                    }
                    stop_payload = {
                        "id": resp["id"],
                        "object": "chat.completion.chunk",
                        "created": resp["created"],
                        "model": resp["model"],
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    sse_bytes = (
                        f"data: {json.dumps(chunk_payload, ensure_ascii=False)}\n\n"
                        f"data: {json.dumps(stop_payload, ensure_ascii=False)}\n\n"
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self._send_cors_headers()
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(sse_bytes)))
                    self._safe_write(sse_bytes)
                    return

                self._send_json(HTTPStatus.OK, resp)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Bilinmeyen endpoint: {path}", "not_found_error")

    return ThreadingHTTPServer((host, port), KitsuneHandler)
