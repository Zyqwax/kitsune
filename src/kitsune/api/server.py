"""Kitsune OpenAI uyumlu API sunucusu (/v1/chat/completions, /v1/models, /v1/predict) ve Web UI."""

from __future__ import annotations

import json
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

from kitsune.config import ALL_LEAGUES, CLASSES
from kitsune.data.temporal import compute_cutoff, ensure_utc_series
from kitsune.features.elo_form import PointInTimeElo, PointInTimeTeamForm
from kitsune.features.elo_resolver import EloAndFormResolver
from kitsune.features.squad_context import ContextAndMarketFeatureBuilder
from kitsune.models.baselines import EloProbabilityModel
from kitsune.models.rich_model import EXPANDED_FEATURE_COLS, RichTabularModel

AVAILABLE_MODELS: tuple[dict[str, str], ...] = (
    {
        "id": "kitsune-rich-v1",
        "object": "model",
        "owned_by": "kitsune",
        "description": "LightGBM tabanli genisletilmis 1X2 tahmin modeli (Elo + form + HT/2H + sut + kart + H2H)",
    },
    {
        "id": "kitsune-elo-v1",
        "object": "model",
        "owned_by": "kitsune",
        "description": "Ligler arasi kalibreli Elo + beraberlik olasilik modeli",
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


@dataclass
class KitsuneAPIService:
    """Egitilmis modelleri ve Elo cozucuyu yonetir; OpenAI ve REST uclarini sunar."""

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    train_from_season: str = "2020/21"
    resolver: EloAndFormResolver | None = None
    rich_model: RichTabularModel | None = None
    elo_model: EloProbabilityModel | None = None
    teams: list[dict[str, str]] = field(default_factory=list)
    total_matches: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def initialize(self) -> None:
        """Veri deposunu yukler, Elo onbellegini hazirlar ve modelleri yukler/egitir."""
        if self.resolver is None:
            self.resolver = EloAndFormResolver(
                parquet_dir=self.data_dir / "parquet_lake",
                maclar_csv=self.data_dir / "maclar.csv",
                cache_dir=self.data_dir / "raw_cache",
            )
        fx_all, tm_all = self.resolver.ensure_loaded()
        self.total_matches = int(len(fx_all))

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

        if self.rich_model is not None and self.elo_model is not None:
            return

        bundle_path = self.artifacts_dir / "serving_models.joblib"
        if bundle_path.exists():
            bundle = joblib.load(bundle_path)
            if isinstance(bundle, dict) and "rich_model" in bundle and "elo_model" in bundle:
                self.rich_model = bundle["rich_model"]
                self.elo_model = bundle["elo_model"]
                print(
                    f"Modeller yuklendi: {bundle_path} (egitim={bundle.get('train_matches', '?')} mac)"
                )
                return

        if fx_all.empty or tm_all.empty:
            raise RuntimeError(f"Egitim verisi bulunamadi: {self.data_dir}")

        print(f"Servis modelleri egitiliyor (season >= {self.train_from_season})...")
        t0 = time.time()
        fin_s = ensure_utc_series(fx_all["match_finished_at"])
        train_fx = fx_all[
            (fx_all["season"].astype(str) >= self.train_from_season)
            & fin_s.notna()
            & fx_all["result_label"].notna()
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

        self.elo_model = EloProbabilityModel().fit(train_ds, train_ds["result_label"])
        self.rich_model = RichTabularModel(
            feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=True, n_estimators=80
        ).fit(train_ds, train_ds["result_label"])

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "rich_model": self.rich_model,
                "elo_model": self.elo_model,
                "train_from_season": self.train_from_season,
                "train_matches": len(train_ds),
            },
            bundle_path,
        )
        print(f"Modeller egitildi ve kaydedildi ({len(train_ds)} mac, {time.time() - t0:.1f} sn) -> {bundle_path}")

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

    def predict_fixture(
        self,
        home: str,
        away: str,
        kickoff_utc: str | None = None,
        league_code: str = "UEFA",
        horizon: str = "T-45m",
        draw_margin: float = 0.05,
        allow_fetch: bool = True,
    ) -> dict[str, Any]:
        """Tek mac icin olasilik, adil oran, Elo ve form ozelliklerini dondurur."""
        if self.resolver is None or self.rich_model is None or self.elo_model is None:
            raise RuntimeError("KitsuneAPIService henuz baslatilmadi (initialize() cagrilmali).")

        if not kickoff_utc:
            ko_ts = (pd.Timestamp.now("UTC") + pd.Timedelta(hours=24)).replace(microsecond=0)
            ko_str = ko_ts.isoformat()
        else:
            ko_str = str(kickoff_utc).strip()

        with self._lock:
            target_df, meta = self.resolver.resolve_match(
                home_team=home,
                away_team=away,
                kickoff_utc=ko_str,
                league_code=league_code,
                horizon=horizon,
                allow_fetch=allow_fetch,
            )
            p_rich = self.rich_model.predict_proba_adh(target_df)[0]
            p_elo = self.elo_model.predict_proba_adh(target_df)[0]

        row = target_df.iloc[0]
        return {
            "match_info": {
                "fixture_id": meta["fixture_id"],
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
            },
            "models": {
                "kitsune-rich-v1": self._model_output(p_rich, draw_margin=draw_margin),
                "kitsune-elo-v1": self._model_output(p_elo, draw_margin=draw_margin),
            },
            "key_features": {
                "elo_home": _safe_float(row.get("elo_home")),
                "elo_away": _safe_float(row.get("elo_away")),
                "elo_cross_diff": _safe_float(row.get("elo_cross_diff")),
                "home_goals_for_ewm": _safe_float(row.get("home_goals_for_ewm")),
                "away_goals_for_ewm": _safe_float(row.get("away_goals_for_ewm")),
                "home_goals_against_ewm": _safe_float(row.get("home_goals_against_ewm")),
                "away_goals_against_ewm": _safe_float(row.get("away_goals_against_ewm")),
                "h2h_matches": int(row.get("h2h_matches", 0) or 0),
                "h2h_home_gd_shrunk": _safe_float(row.get("h2h_home_gd_shrunk")),
                "home_rest_hours": _safe_float(row.get("home_rest_hours")),
                "away_rest_hours": _safe_float(row.get("away_rest_hours")),
            },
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
        active_model = req_model if req_model in ("kitsune-rich-v1", "kitsune-elo-v1") else "kitsune-rich-v1"

        parsed = self.parse_chat_prompt(user_text)
        pred = self.predict_fixture(**parsed)

        m_info = pred["match_info"]
        primary = pred["models"][active_model]
        other_name = "kitsune-elo-v1" if active_model == "kitsune-rich-v1" else "kitsune-rich-v1"
        other = pred["models"][other_name]
        kf = pred["key_features"]

        content_md = (
            f"### {m_info['home_label']} vs {m_info['away_label']}\n"
            f"- **Müsabaka / Kesim:** `{m_info['league_code']}` (`{m_info['horizon']}`, kesim: `{m_info['cutoff_at']}`)\n"
            f"- **Ana Model (`{active_model}`):**\n"
            f"  - **MS1 (Ev):** `%{primary['p_home']*100:.1f}` (Adil Oran: **{primary['odds_ms1']:.2f}**)\n"
            f"  - **MS0 (Beraberlik):** `%{primary['p_draw']*100:.1f}` (Adil Oran: **{primary['odds_ms0']:.2f}**)\n"
            f"  - **MS2 (Deplasman):** `%{primary['p_away']*100:.1f}` (Adil Oran: **{primary['odds_ms2']:.2f}**)\n"
            f"  - **Standart Tahmin:** **{primary['argmax_label']}** | **Dengeli Tahmin:** **{primary['balanced_label']}**\n"
            f"- **Alternatif (`{other_name}`):** `H={other['p_home']:.3f}, D={other['p_draw']:.3f}, A={other['p_away']:.3f}` "
            f"(Oranlar: `{other['odds_ms1']:.2f} / {other['odds_ms0']:.2f} / {other['odds_ms2']:.2f}`)\n"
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


WEB_UI_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Kitsune — Maç tahmini</title>
  <style>
    :root { color-scheme: dark; --bg:#0c1110; --panel:#151d1a; --field:#1d2924; --border:#304137; --text:#eff6ee; --muted:#a5b7aa; --accent:#c4ef75; --home:#8ddfae; --draw:#f4cf79; --away:#9fbaf5; --danger:#f49b91; }
    * { box-sizing:border-box; }
    body { margin:0; min-height:100vh; background:radial-gradient(ellipse at 85% 0%,#243a29 0,transparent 40%),var(--bg); color:var(--text); font-family:system-ui,-apple-system,sans-serif; line-height:1.5; }
    .wrap { max-width:1100px; margin:auto; padding:28px 24px 64px; }
    header { display:flex; align-items:center; justify-content:space-between; gap:16px; padding-bottom:24px; border-bottom:1px solid var(--border); }
    .brand { display:flex; align-items:center; gap:12px; font-size:1.1rem; font-weight:800; letter-spacing:.08em; }
    .brand-mark { display:grid; place-items:center; width:38px; height:38px; border-radius:12px; color:#192719; background:var(--accent); font-size:1.2rem; }
    .badge { color:var(--muted); font-size:.8rem; border:1px solid var(--border); background:var(--panel); border-radius:999px; padding:7px 12px; }
    .intro { padding:42px 0 26px; max-width:660px; }
    .eyebrow { color:var(--accent); font-size:.75rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }
    h1 { margin:8px 0; font-size:clamp(2rem,5vw,3.2rem); letter-spacing:-.045em; line-height:1.1; }
    .sub, .hint { color:var(--muted); }
    .sub { margin-top:5px; font-size:.9rem; }
    .intro p { margin:10px 0 0; color:var(--muted); }
    .card { background:var(--panel); border:1px solid var(--border); border-radius:18px; padding:24px; margin-bottom:18px; }
    .section-head { display:flex; justify-content:space-between; gap:12px; align-items:baseline; margin-bottom:20px; }
    h2 { margin:0; font-size:1.15rem; letter-spacing:-.02em; }
    .section-head span, .hint { font-size:.82rem; }
    .grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px; }
    .full { grid-column:1 / -1; }
    label { display:block; margin-bottom:7px; font-size:.85rem; font-weight:650; }
    input, select { width:100%; min-height:48px; background:var(--field); color:var(--text); border:1px solid var(--border); border-radius:10px; padding:10px 13px; font:inherit; }
    input:focus, select:focus, button:focus-visible, summary:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
    input[type=range] { min-height:0; padding:0; accent-color:var(--accent); }
    .hint { margin:6px 0 0; }
    details { border-top:1px solid var(--border); margin-top:24px; padding-top:18px; }
    summary { cursor:pointer; font-weight:700; }
    details .grid { margin-top:18px; }
    .range-heading { display:flex; justify-content:space-between; gap:8px; }
    .range-heading output { color:var(--accent); font-variant-numeric:tabular-nums; }
    .btn-row { display:flex; align-items:center; gap:16px; margin-top:24px; }
    .btn { background:var(--accent); color:#162313; border:0; border-radius:10px; padding:13px 22px; font:inherit; font-weight:800; cursor:pointer; }
    .btn:hover { background:#d5fa94; }
    .btn:disabled { opacity:.6; cursor:wait; }
    .result-heading { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
    .prob-bar { display:flex; height:12px; border-radius:99px; overflow:hidden; margin:22px 0 14px; }
    .seg-h { background:var(--home); } .seg-d { background:var(--draw); } .seg-a { background:var(--away); }
    .odds-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin:14px 0; }
    .odd-box, .stat-item { background:var(--field); border:1px solid var(--border); border-radius:10px; padding:14px; }
    .odd-title, .odd-prob, .stat-k { color:var(--muted); font-size:.8rem; }
    .odd-val { font-size:1.65rem; font-weight:800; margin:4px 0; }
    .stats-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:10px; margin-top:18px; }
    .stat-v { font-weight:700; margin-top:3px; }
    .pill { display:inline-block; padding:5px 10px; border-radius:999px; font-size:.78rem; font-weight:700; background:#2a3d2d; color:var(--accent); margin:3px; }
    .err { color:#ffccc5; background:#462723; border:1px solid var(--danger); padding:12px 14px; border-radius:10px; margin-top:16px; }
    .hidden { display:none; }
    @media (max-width:600px) { .wrap { padding:20px 16px 40px; } header { align-items:flex-start; } .badge { max-width:170px; } .intro { padding:32px 0 22px; } .card { padding:18px; } .grid { grid-template-columns:1fr; } .full { grid-column:auto; } .section-head { display:block; } .btn-row { align-items:stretch; flex-direction:column; } .odds-grid { gap:6px; } .odd-box { padding:10px; } .odd-val { font-size:1.3rem; } }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand"><span class="brand-mark">K</span> KITSUNE</div>
      <div id="statusBadge" class="badge" role="status">Veriler yükleniyor…</div>
    </header>
    <div class="intro">
      <div class="eyebrow">Maç öncesi analiz · 1X2</div>
      <h1>Maçı seç, tahmini gör.</h1>
      <p>Takımları ve maç zamanını belirle; modelin olasılıklarını, adil oranlarını ve öne çıkan verileri incele.</p>
    </div>
    <main>
      <div class="card">
        <div class="section-head"><h2>Maç bilgileri</h2><span class="sub">Tahmin için bilgileri doldur</span></div>
        <div class="grid">
          <div class="full">
            <label for="leagueSel">Müsabaka / lig</label>
            <select id="leagueSel" onchange="filterTeams()"></select>
            <p class="hint">Avrupa kupaları veya farklı liglerden takımlar için UEFA seçin.</p>
          </div>
          <div>
            <label for="homeInput">Ev sahibi</label>
            <input id="homeInput" list="homeList" autocomplete="off" placeholder="Takım adı ara…" />
            <datalist id="homeList"></datalist>
          </div>
          <div>
            <label for="awayInput">Deplasman</label>
            <input id="awayInput" list="awayList" autocomplete="off" placeholder="Takım adı ara…" />
            <datalist id="awayList"></datalist>
          </div>
          <div class="full">
            <label for="kickoffInput">Maç tarihi ve saati <span class="hint">(UTC)</span></label>
            <input id="kickoffInput" type="datetime-local" />
            <p class="hint">Saati UTC olarak girin; Türkiye saati UTC'den 3 saat ileridedir.</p>
          </div>
        </div>
        <details>
          <summary>Gelişmiş ayarlar</summary>
          <div class="grid">
            <div>
              <label for="horizonSel">Tahmin zamanı</label>
              <select id="horizonSel"><option value="T-45m">Maçtan 45 dakika önce</option><option value="T-24h">Maçtan 24 saat önce</option></select>
              <p class="hint">Modelin hangi zamana kadar bilinen verileri kullanacağını belirler.</p>
            </div>
            <div>
              <div class="range-heading"><label for="drawMargin">Beraberlik duyarlılığı</label><output id="drawMarginVal" for="drawMargin">0.05</output></div>
              <input id="drawMargin" type="range" min="0" max="0.40" step="0.01" value="0.05" oninput="onDrawMarginChange(this.value)" />
              <p class="hint">Beraberlik olasılığını ve dengeli seçim toleransını artırır. 0.00 = ham model çıktısı, varsayılan: 0.05.</p>
            </div>
          </div>
        </details>
        <div class="btn-row"><button id="predictBtn" class="btn" onclick="runPredict()">Tahmini oluştur →</button><span class="hint">Olasılıklar maç öncesi verilere dayanır.</span></div>
        <div id="predictErr" class="err hidden" role="alert"></div>
      </div>

      <div id="resultCard" class="card hidden">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
          <div>
            <h2 id="resTitle" style="margin:0; font-size:1.25rem;"></h2>
            <div id="resMeta" class="sub"></div>
          </div>
          <div>
            <span id="badgeArgmax" class="pill"></span>
            <span id="badgeBalanced" class="pill" style="border-color:var(--draw); background:rgba(245,158,11,0.18);"></span>
          </div>
        </div>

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

        <div class="stats-grid" id="statsGrid"></div>
      </div>
    </main>

  </div>

  <script>
    let allTeams = [];
    let lastPredictionData = null;

    function pickLabel(code) {
      return { H: 'Ev Sahibi (MS1)', D: 'Beraberlik (MS0)', A: 'Deplasman (MS2)' }[code] || code;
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
        p_home: ph,
        p_draw: pd,
        p_away: pa,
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
      const tomorrow = new Date(Date.now() + 24 * 3600 * 1000);
      document.getElementById('kickoffInput').value = tomorrow.toISOString().slice(0, 16);
      try {
      const [hRes, tRes] = await Promise.all([fetch('/health'), fetch('/v1/teams')]);
      const health = await hRes.json();
      const tData = await tRes.json();
      document.getElementById('statusBadge').textContent =
        `Hazır · ${health.total_matches.toLocaleString('tr-TR')} maç · ${health.total_teams} takım`;

      allTeams = tData.teams || [];
      const sel = document.getElementById('leagueSel');
      const entries = Object.entries(tData.leagues || {});
      const uefaOpt = new Option('UEFA — Avrupa Kupaları / Karma', 'UEFA', true, true);
      sel.add(uefaOpt);
      for (const [code, name] of entries) {
        if (code !== 'UEFA') sel.add(new Option(`${code} — ${name}`, code));
      }
      filterTeams();
      } catch (e) {
        document.getElementById('statusBadge').textContent = 'Veriler yüklenemedi';
        const err = document.getElementById('predictErr');
        err.textContent = 'Takım verileri yüklenemedi. Sunucuyu kontrol edip sayfayı yenileyin.';
        err.classList.remove('hidden');
      }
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

    async function runPredict() {
      const btn = document.getElementById('predictBtn');
      const errBox = document.getElementById('predictErr');
      errBox.classList.add('hidden');
      document.getElementById('resultCard').classList.add('hidden');
      btn.disabled = true;
      try {
        const home = teamValue('homeInput'), away = teamValue('awayInput');
        if (!home || !away) throw new Error('Lütfen iki takımı da seçin.');
        if (home.toLocaleLowerCase('tr-TR') === away.toLocaleLowerCase('tr-TR')) throw new Error('Ev sahibi ve deplasman takımları farklı olmalı.');
        const koRaw = document.getElementById('kickoffInput').value;
        if (!koRaw) throw new Error('Lütfen maç tarihini ve saatini girin.');
        const koIso = koRaw ? (koRaw + ':00Z') : null;
        const body = {
          home,
          away,
          league_code: document.getElementById('leagueSel').value,
          kickoff_utc: koIso,
          horizon: document.getElementById('horizonSel').value,
          draw_margin: parseFloat(document.getElementById('drawMargin').value),
        };
        const res = await fetch('/v1/predict', {
          method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error?.message || 'Tahmin hatası');
        renderPrediction(data);
      } catch (e) {
        errBox.textContent = e.message;
        errBox.classList.remove('hidden');
      } finally {
        btn.disabled = false;
      }
    }

    function renderPrediction(data, overrideDm = null) {
      lastPredictionData = data;
      const dm = overrideDm !== null ? overrideDm : (Number.parseFloat(document.getElementById('drawMargin').value) || 0);
      const m = data.match_info;
      const r = applyDrawMargin(data.models['kitsune-rich-v1'], dm);
      const el = applyDrawMargin(data.models['kitsune-elo-v1'], dm);
      const kf = data.key_features;
      document.getElementById('resultCard').classList.remove('hidden');
      document.getElementById('resTitle').textContent = `${m.home_label} vs ${m.away_label}`;
      document.getElementById('resMeta').textContent =
        `${m.league_name} (${m.horizon}) · Kesim: ${m.cutoff_at} · Geçmiş maç: ${m.home_matches_found} / ${m.away_matches_found}`;
      document.getElementById('badgeArgmax').textContent = `Standart: ${r.argmax_label}`;
      document.getElementById('badgeBalanced').textContent = `Dengeli: ${r.balanced_label}`;

      const ph = (r.p_home * 100).toFixed(1), pd = (r.p_draw * 100).toFixed(1), pa = (r.p_away * 100).toFixed(1);
      const bH = document.getElementById('barH'), bD = document.getElementById('barD'), bA = document.getElementById('barA');
      bH.style.width = ph + '%';
      bD.style.width = pd + '%';
      bA.style.width = pa + '%';

      document.getElementById('oddH').textContent = r.odds_ms1.toFixed(2);
      document.getElementById('oddD').textContent = r.odds_ms0.toFixed(2);
      document.getElementById('oddA').textContent = r.odds_ms2.toFixed(2);
      document.getElementById('probH').textContent = `%${ph} (Elo: ${el.odds_ms1.toFixed(2)})`;
      document.getElementById('probD').textContent = `%${pd} (Elo: ${el.odds_ms0.toFixed(2)})`;
      document.getElementById('probA').textContent = `%${pa} (Elo: ${el.odds_ms2.toFixed(2)})`;

      const stats = [
        ['Ev Elo', kf.elo_home?.toFixed(0) ?? '-'],
        ['Deplasman Elo', kf.elo_away?.toFixed(0) ?? '-'],
        ['Lig-Düzeltmeli Elo Farkı', (kf.elo_cross_diff >= 0 ? '+' : '') + (kf.elo_cross_diff?.toFixed(1) ?? '-')],
        ['Ev Gol Formu (EWM)', kf.home_goals_for_ewm?.toFixed(2) ?? '-'],
        ['Dep Gol Formu (EWM)', kf.away_goals_for_ewm?.toFixed(2) ?? '-'],
        ['H2H Maç / Fark', `${kf.h2h_matches} maç (${kf.h2h_home_gd_shrunk ?? 0})`],
      ];
      document.getElementById('statsGrid').innerHTML = stats.map(
        ([k, v]) => `<div class="stat-item"><div class="stat-k">${k}</div><div class="stat-v">${v}</div></div>`
      ).join('');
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
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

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

            if path == "/":
                raw = WEB_UI_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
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
                            {"id": m["id"], "object": "model", "created": 1763490000, "owned_by": m["owned_by"]}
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

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Bilinmeyen endpoint: {path}", "not_found_error")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, f"Gecersiz JSON: {exc}")
                return

            if path == "/v1/predict":
                home = str(body.get("home") or "").strip()
                away = str(body.get("away") or "").strip()
                if not home or not away:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "'home' ve 'away' alanlari zorunludur.")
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
                    )
                    self._send_json(HTTPStatus.OK, out)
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
                    self.end_headers()
                    self.wfile.write(sse_bytes)
                    return

                self._send_json(HTTPStatus.OK, resp)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Bilinmeyen endpoint: {path}", "not_found_error")

    return ThreadingHTTPServer((host, port), KitsuneHandler)
