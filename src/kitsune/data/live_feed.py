"""Canli fikstur listesi, mac gunu tahmini/resmi kadro cozumu ve kadro bazli 1X2 olasilik duzeltmesi."""

from __future__ import annotations

import json
import re
import threading
import time
import unicodedata
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from kitsune.config import ALL_LEAGUES
from kitsune.data.schema import LineupStatus

ESPN_BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"

ESPN_LEAGUE_SLUGS: dict[str, str] = {
    "T1": "tur.1",
    "E0": "eng.1",
    "E1": "eng.2",
    "D1": "ger.1",
    "D2": "ger.2",
    "SP1": "esp.1",
    "SP2": "esp.2",
    "I1": "ita.1",
    "I2": "ita.2",
    "F1": "fra.1",
    "F2": "fra.2",
    "N1": "ned.1",
    "P1": "por.1",
    "B1": "bel.1",
    "SC0": "sco.1",
    "G1": "gre.1",
    "UCL": "uefa.champions",
    "UEL": "uefa.europa",
    "UECL": "uefa.europa.conf",
}

ESPN_SLUG_TO_LEAGUE: dict[str, str] = {v: k for k, v in ESPN_LEAGUE_SLUGS.items()}

DEFAULT_POPULAR_LEAGUES: tuple[str, ...] = ("T1", "E0", "UCL", "UEL", "SP1", "I1", "D1", "F1")


def _normalize_text(text: str) -> str:
    """Turkce/Avrupa karakterlerini kucuk ASCII arama metnine cevirir."""
    replaced = (
        str(text)
        .replace("ı", "i")
        .replace("İ", "I")
        .replace("ß", "ss")
        .replace("ø", "o")
        .replace("Ø", "O")
    )
    norm = unicodedata.normalize("NFKD", replaced).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", norm).strip().lower()


def _normalize_pos_group(raw_pos: str) -> str:
    """ESPN pozisyon kisaltmalarini 4 ana gruba (GK, DEF, MID, FWD) esler."""
    p = str(raw_pos or "").strip().upper()
    if p in {"G", "GK"} or p.startswith("GOAL"):
        return "GK"
    if (
        p in {"D", "CD", "CB", "LB", "RB", "FB", "WB", "LWB", "RWB", "SW"}
        or p.startswith("CD-")
        or p.startswith("D-")
        or "DEF" in p
        or "BACK" in p
    ):
        return "DEF"
    if (
        p in {"F", "CF", "ST", "FW", "LW", "RW", "SS", "LF", "RF"}
        or p.startswith("F-")
        or "FORW" in p
        or "STRIK" in p
        or "WING" in p
    ):
        return "FWD"
    return "MID"


def _slug_to_league_code(slug: str) -> str:
    if slug in ESPN_SLUG_TO_LEAGUE:
        return ESPN_SLUG_TO_LEAGUE[slug]
    if slug.startswith("uefa."):
        return "UEFA"
    return "CUP"


def _extract_logo(team_obj: dict[str, Any]) -> str:
    raw = ""
    if team_obj.get("logo"):
        raw = str(team_obj["logo"])
    else:
        logos = team_obj.get("logos") or []
        if isinstance(logos, list) and logos and isinstance(logos[0], dict):
            raw = str(logos[0].get("href") or "")
    if raw.startswith("https://a.espncdn.com/") or raw.startswith("http://a.espncdn.com/"):
        stripped = raw.replace("https://", "").replace("http://", "")
        return f"https://wsrv.nl/?url={urllib.parse.quote(stripped, safe='/')}&w=64&h=64"
    return raw


def _normalize_iso_utc(raw_date: str) -> str:
    s = str(raw_date or "").strip()
    if not s:
        return ""
    if s.endswith("Z") and len(s) == 17:  # YYYY-MM-DDTHH:MMZ
        return s[:-1] + ":00Z"
    return s


def _player_photo_url(athlete: dict[str, Any]) -> str:
    """Prefer the provider photo, then try ESPN's numeric player-ID image path."""
    headshot = athlete.get("headshot")
    raw = headshot.get("href", "") if isinstance(headshot, dict) else headshot
    if isinstance(raw, str):
        url = raw.strip()
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme == "https" and parsed.netloc:
            return url
    player_id = str(athlete.get("id") or "")
    if player_id.isascii() and player_id.isdigit():
        return f"https://a.espncdn.com/i/headshots/soccer/players/full/{player_id}.png"
    return ""


def _athlete_stat_map(athlete: dict[str, Any]) -> dict[str, float]:
    stats_out: dict[str, float] = {}
    cats = athlete.get("statistics", {}).get("splits", {}).get("categories", [])
    if not isinstance(cats, list):
        return stats_out
    for cat in cats:
        for st in cat.get("stats", []) or []:
            name = str(st.get("name") or "")
            if not name:
                continue
            try:
                stats_out[name] = float(st.get("value", 0.0) or 0.0)
            except (TypeError, ValueError):
                stats_out[name] = 0.0
    return stats_out


def apply_squad_probability_shift(
    probs_adh: np.ndarray,
    lineup_data: dict[str, Any] | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Kadro eksigi, omurga devamlılıgi ve derinlige gore (A, D, H) olasiliklarini gunceller."""
    base = np.asarray(probs_adh, dtype=float).ravel()
    if base.shape != (3,):
        raise ValueError(f"Olasilik vektoru (3,) boyutunda olmali, alinan: {base.shape}")
    base = np.clip(base, 1e-6, 1.0)
    base = base / base.sum()

    neutral_meta: dict[str, Any] = {
        "applied": False,
        "lineup_status": LineupStatus.BILINMIYOR.value,
        "net_elo_shift": 0.0,
        "completeness_edge": 0.0,
        "continuity_edge": 0.0,
        "depth_edge": 0.0,
    }
    if not lineup_data or lineup_data.get("status") == LineupStatus.BILINMIYOR.value:
        return base, neutral_meta

    home_m = (lineup_data.get("home") or {}).get("metrics") or {}
    away_m = (lineup_data.get("away") or {}).get("metrics") or {}
    if not home_m or not away_m:
        return base, neutral_meta

    completeness_edge = float(home_m.get("completeness_delta", 0.0)) - float(away_m.get("completeness_delta", 0.0))
    continuity_edge = (
        float(home_m.get("backbone_continuity", 1.0)) - float(away_m.get("backbone_continuity", 1.0))
    ) * 4.0
    depth_edge = (
        float(home_m.get("active_weighted_strength", 65.0)) - float(away_m.get("active_weighted_strength", 65.0))
    ) * 0.25

    net_elo_shift = float(np.clip((completeness_edge * 1.15 + continuity_edge + depth_edge) * 8.0, -85.0, 85.0))
    tau = net_elo_shift / 160.0

    # Kanonik sira: (A, D, H)
    weights = np.array([np.exp(-tau), np.exp(-0.15 * abs(tau)), np.exp(tau)], dtype=float)
    adj = base * weights
    adj = adj / adj.sum()

    meta = {
        "applied": True,
        "lineup_status": str(lineup_data.get("status")),
        "net_elo_shift": round(net_elo_shift, 2),
        "completeness_edge": round(completeness_edge, 2),
        "continuity_edge": round(continuity_edge, 2),
        "depth_edge": round(depth_edge, 2),
    }
    return adj, meta


@dataclass
class LiveFixtureAndSquadFeed:
    """ESPN acik JSON uclari uzerinden gelecek fikstur, takim aramasi ve kadro cozumleyici."""

    cache_dir: Path = Path("data/raw_cache")
    timeout_sec: float = 6.0
    _mem_cache: dict[str, tuple[float, Any]] = field(default_factory=dict, init=False, repr=False)
    _team_dir: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def _get_json(self, url: str, ttl_sec: int = 600, force_refresh: bool = False) -> dict[str, Any]:
        now = time.time()
        if not force_refresh:
            with self._lock:
                cached = self._mem_cache.get(url)
                if cached is not None and (now - cached[0]) < ttl_sec:
                    return cached[1]

        req = urllib.request.Request(url, headers={"User-Agent": "kitsune-live-feed/1.0"})
        data: Any = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except Exception:
                if attempt == 0:
                    time.sleep(0.25)
        if data is None:
            with self._lock:
                cached = self._mem_cache.get(url)
                if cached is not None:
                    return cached[1]
            return {}

        if isinstance(data, dict):
            with self._lock:
                self._mem_cache[url] = (now, data)
            return data
        return {}

    def _register_team(self, espn_id: str, name: str, slug: str, logo: str = "") -> None:
        if not espn_id or not name:
            return
        with self._lock:
            prev = self._team_dir.get(espn_id)
            eff_slug = slug if slug and not slug.startswith("uefa.") else (prev["espn_slug"] if prev else slug)
            self._team_dir[espn_id] = {
                "espn_id": str(espn_id),
                "name": str(name),
                "norm_name": _normalize_text(name),
                "espn_slug": eff_slug,
                "logo": logo or (prev["logo"] if prev else ""),
            }

    def _ensure_team_directory(self, slugs: tuple[str, ...]) -> None:
        def _fetch_teams(slug: str) -> None:
            data = self._get_json(f"{ESPN_BASE_URL}/{slug}/teams", ttl_sec=86400)
            teams = data.get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", [])
            for item in teams:
                t = item.get("team") or {}
                self._register_team(
                    str(t.get("id") or ""),
                    str(t.get("displayName") or t.get("name") or ""),
                    slug,
                    _extract_logo(t),
                )

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_fetch_teams, slugs))

    def find_espn_team_for_name(self, name: str, league_code: str = "") -> dict[str, Any] | None:
        """Manuel veya dis takim adindan ESPN takim kaydini bulur."""
        norm_q = _normalize_text(name.split(":", 1)[-1].replace("_", " "))
        if not norm_q:
            return None
        slugs_to_load: list[str] = []
        if league_code in ESPN_LEAGUE_SLUGS:
            slugs_to_load.append(ESPN_LEAGUE_SLUGS[league_code])
        for lg in DEFAULT_POPULAR_LEAGUES:
            s = ESPN_LEAGUE_SLUGS[lg]
            if s not in slugs_to_load:
                slugs_to_load.append(s)

        with self._lock:
            loaded = bool(self._team_dir)
        if not loaded or (league_code in ESPN_LEAGUE_SLUGS):
            self._ensure_team_directory(tuple(slugs_to_load[:8]))

        with self._lock:
            entries = list(self._team_dir.values())
        exact = [e for e in entries if e["norm_name"] == norm_q]
        if exact:
            return exact[0]
        partial = [e for e in entries if norm_q in e["norm_name"] or e["norm_name"] in norm_q]
        if partial:
            partial.sort(key=lambda e: len(e["norm_name"]))
            return partial[0]
        return None

    def _parse_event(
        self,
        ev: dict[str, Any],
        default_slug: str = "",
        default_league_name: str = "",
    ) -> dict[str, Any] | None:
        comps = ev.get("competitions") or []
        if not comps:
            return None
        comp = comps[0]
        status_type = (comp.get("status") or ev.get("status") or {}).get("type") or {}
        if status_type.get("completed") is True:
            return None

        competitors = comp.get("competitors") or []
        home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if home_c is None or away_c is None:
            return None

        ev_league = ev.get("league") or {}
        espn_slug = str(ev_league.get("slug") or default_slug or "")
        league_code = _slug_to_league_code(espn_slug)
        league_name = str(
            ev_league.get("shortName")
            or ev_league.get("name")
            or default_league_name
            or ALL_LEAGUES.get(league_code, league_code)
        )

        ht = home_c.get("team") or {}
        at = away_c.get("team") or {}
        h_id = str(ht.get("id") or "")
        a_id = str(at.get("id") or "")
        h_name = str(ht.get("displayName") or ht.get("shortDisplayName") or ht.get("name") or "")
        a_name = str(at.get("displayName") or at.get("shortDisplayName") or at.get("name") or "")
        h_logo = _extract_logo(ht)
        a_logo = _extract_logo(at)
        if not h_name or not a_name:
            return None

        self._register_team(h_id, h_name, espn_slug, h_logo)
        self._register_team(a_id, a_name, espn_slug, a_logo)

        kickoff_utc = _normalize_iso_utc(str(comp.get("date") or ev.get("date") or ""))
        if not kickoff_utc:
            return None

        return {
            "event_id": str(ev.get("id") or ""),
            "league_code": league_code,
            "league_name": league_name,
            "espn_league_slug": espn_slug,
            "kickoff_utc": kickoff_utc,
            "home_name": h_name,
            "away_name": a_name,
            "home_team_id": h_name,
            "away_team_id": a_name,
            "home_espn_id": h_id,
            "away_espn_id": a_id,
            "home_logo": h_logo,
            "away_logo": a_logo,
            "status_detail": str(status_type.get("shortDetail") or status_type.get("description") or "Planli"),
        }

    def list_upcoming_fixtures(
        self,
        league_code: str = "ALL",
        query: str = "",
        days: int = 14,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Secili lig veya takim aramasina gore gelecek fiksturleri UTC sirasiyla dondurur."""
        lg_norm = (league_code or "ALL").strip().upper()
        if lg_norm in {"", "ALL"}:
            target_leagues = DEFAULT_POPULAR_LEAGUES
        elif lg_norm == "UEFA":
            target_leagues = ("UCL", "UEL", "UECL")
        elif lg_norm in ESPN_LEAGUE_SLUGS:
            target_leagues = (lg_norm,)
        else:
            target_leagues = DEFAULT_POPULAR_LEAGUES

        slugs = [ESPN_LEAGUE_SLUGS[lg] for lg in target_leagues if lg in ESPN_LEAGUE_SLUGS]
        events_by_id: dict[str, dict[str, Any]] = {}
        now_utc = time.strftime("%Y-%m-%d", time.gmtime())

        def _fetch_scoreboard(slug: str) -> None:
            sb = self._get_json(f"{ESPN_BASE_URL}/{slug}/scoreboard", ttl_sec=300)
            lg_meta = (sb.get("leagues") or [{}])[0]
            lg_name = str(lg_meta.get("shortName") or lg_meta.get("name") or "")
            for ev in sb.get("events", []) or []:
                parsed = self._parse_event(ev, default_slug=slug, default_league_name=lg_name)
                if parsed and parsed["event_id"]:
                    events_by_id[parsed["event_id"]] = parsed

            # Tek bir lig secildiginde sonraki takvim gunlerini de ekle (2 tarih penceresi)
            if len(slugs) == 1:
                cal = [str(c)[:10] for c in (lg_meta.get("calendar") or []) if str(c)[:10] >= now_utc]
                seen_dates = {ev["kickoff_utc"][:10] for ev in events_by_id.values()}
                extra_dates = [d.replace("-", "") for d in cal if d not in seen_dates][:2]
                for d_str in extra_dates:
                    sb2 = self._get_json(f"{ESPN_BASE_URL}/{slug}/scoreboard?dates={d_str}", ttl_sec=600)
                    for ev in sb2.get("events", []) or []:
                        parsed = self._parse_event(ev, default_slug=slug, default_league_name=lg_name)
                        if parsed and parsed["event_id"]:
                            events_by_id[parsed["event_id"]] = parsed

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_fetch_scoreboard, slugs))

        norm_q = _normalize_text(query)
        if len(norm_q) >= 2:
            dir_slugs = tuple(ESPN_LEAGUE_SLUGS[lg] for lg in DEFAULT_POPULAR_LEAGUES)
            if len(slugs) == 1 and slugs[0] not in dir_slugs:
                dir_slugs = (slugs[0],) + dir_slugs
            self._ensure_team_directory(dir_slugs)
            with self._lock:
                matched_teams = [
                    t for t in self._team_dir.values() if norm_q in t["norm_name"]
                ]
            matched_teams.sort(key=lambda t: (0 if t["norm_name"].startswith(norm_q) else 1, len(t["norm_name"])))
            for t in matched_teams[:2]:
                sch = self._get_json(
                    f"{ESPN_BASE_URL}/all/teams/{t['espn_id']}/schedule?fixture=true",
                    ttl_sec=300,
                )
                for ev in sch.get("events", []) or []:
                    parsed = self._parse_event(ev)
                    if parsed and parsed["event_id"]:
                        events_by_id[parsed["event_id"]] = parsed

        fixtures = list(events_by_id.values())
        if norm_q:
            fixtures = [
                fx
                for fx in fixtures
                if norm_q in _normalize_text(fx["home_name"])
                or norm_q in _normalize_text(fx["away_name"])
                or norm_q in _normalize_text(fx["league_name"])
                or norm_q == _normalize_text(fx["league_code"])
            ]

        if days > 0 and not norm_q:
            cutoff_max = time.strftime("%Y-%m-%dT23:59:59Z", time.gmtime(time.time() + days * 86400))
            in_window = [fx for fx in fixtures if fx["kickoff_utc"] <= cutoff_max]
            if in_window:
                fixtures = in_window

        fixtures.sort(key=lambda fx: fx["kickoff_utc"])
        return fixtures[: max(1, limit)]

    def _build_roster_ratings(self, athletes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        parsed: list[dict[str, Any]] = []
        raw_apps: list[float] = []
        for ath in athletes:
            pid = str(ath.get("id") or "")
            name = str(ath.get("displayName") or ath.get("fullName") or ath.get("shortName") or "")
            if not pid or not name:
                continue
            pos_obj = ath.get("position") or {}
            pos_abbr = str(pos_obj.get("abbreviation") or pos_obj.get("name") or "")
            pos_group = _normalize_pos_group(pos_abbr)
            st = _athlete_stat_map(ath)
            appearances = max(0, int(round(st.get("appearances", 0.0))))
            sub_ins = max(0, min(appearances, int(round(st.get("subIns", 0.0)))))
            starts = max(0, appearances - sub_ins)
            w_app = float(starts) + 0.35 * float(sub_ins)
            raw_apps.append(w_app)
            parsed.append(
                {
                    "player_id": pid,
                    "name": name,
                    "photo_url": _player_photo_url(ath),
                    "jersey": str(ath.get("jersey") or ""),
                    "position": pos_abbr or pos_group,
                    "pos_group": pos_group,
                    "appearances": appearances,
                    "starts": starts,
                    "sub_ins": sub_ins,
                    "goals": int(round(st.get("totalGoals", 0.0))),
                    "assists": int(round(st.get("goalAssists", 0.0))),
                    "shots_on_target": int(round(st.get("shotsOnTarget", 0.0))),
                    "total_shots": int(round(st.get("totalShots", 0.0))),
                    "saves": int(round(st.get("saves", 0.0))),
                    "goals_conceded": int(round(st.get("goalsConceded", 0.0))),
                    "yellow_cards": int(round(st.get("yellowCards", 0.0))),
                    "red_cards": int(round(st.get("redCards", 0.0))),
                    "_w_app": w_app,
                }
            )

        max_app = max(raw_apps + [1.0])
        for p in parsed:
            est_minutes = 82.0 * p["starts"] + 20.0 * p["sub_ins"]
            reg_ratio = p["_w_app"] / max_app
            if p["pos_group"] == "GK":
                raw_p90 = (p["saves"] * 0.45 - p["goals_conceded"] * 0.20) * (90.0 / max(est_minutes, 45.0))
            else:
                raw_p90 = (
                    p["goals"] * 3.2
                    + p["assists"] * 2.2
                    + p["shots_on_target"] * 0.45
                    + p["total_shots"] * 0.12
                    - p["yellow_cards"] * 0.15
                    - p["red_cards"] * 0.8
                ) * (90.0 / max(est_minutes, 45.0))
            shrunk_p90 = (est_minutes * raw_p90 + 360.0 * 0.35) / (est_minutes + 360.0)
            p["rating"] = round(float(np.clip(56.0 + 22.0 * reg_ratio + 5.5 * shrunk_p90, 45.0, 95.0)), 1)
            p.pop("_w_app", None)

        parsed.sort(key=lambda x: (x["starts"], x["appearances"], x["rating"]), reverse=True)
        return parsed

    def _select_expected_squad(
        self, rated_players: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        if not rated_players:
            return [], [], []

        used: set[str] = set()
        starters: list[dict[str, Any]] = []
        ranked = sorted(rated_players, key=lambda p: (p["starts"], p["appearances"], p["rating"]), reverse=True)

        def _pick(pos: str, count: int) -> None:
            for p in ranked:
                if len(starters) >= 11 or count <= 0:
                    break
                if p["player_id"] not in used and p["pos_group"] == pos:
                    used.add(p["player_id"])
                    starters.append(p)
                    count -= 1

        _pick("GK", 1)
        _pick("DEF", 3)
        _pick("MID", 2)
        _pick("FWD", 1)

        pos_counts = {"GK": sum(1 for p in starters if p["pos_group"] == "GK"), "DEF": 3, "MID": 2, "FWD": 1}
        pos_caps = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}
        for p in ranked:
            if len(starters) >= 11:
                break
            if p["player_id"] in used:
                continue
            pg = p["pos_group"]
            if pos_counts.get(pg, 0) < pos_caps.get(pg, 5):
                used.add(p["player_id"])
                starters.append(p)
                pos_counts[pg] = pos_counts.get(pg, 0) + 1

        for p in ranked:
            if len(starters) >= 11:
                break
            if p["player_id"] not in used:
                used.add(p["player_id"])
                starters.append(p)

        # Yedekler: 1 yedek kaleci + saha oyunculari (toplam max 9)
        bench: list[dict[str, Any]] = []
        rem = [p for p in rated_players if p["player_id"] not in used]
        rem.sort(key=lambda p: (p["appearances"], p["sub_ins"], p["rating"]), reverse=True)
        for p in rem:
            if p["pos_group"] == "GK":
                used.add(p["player_id"])
                bench.append(p)
                break
        for p in rem:
            if len(bench) >= 9:
                break
            if p["player_id"] not in used:
                used.add(p["player_id"])
                bench.append(p)

        out = [p for p in rated_players if p["player_id"] not in used]
        pos_order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
        starters.sort(key=lambda p: (pos_order.get(p["pos_group"], 4), -p["rating"]))
        return starters, bench, out

    def _compute_side_metrics(
        self,
        starters: list[dict[str, Any]],
        bench: list[dict[str, Any]],
        all_rated: list[dict[str, Any]],
        ideal_xi_strength: float,
        ideal_bench_strength: float,
    ) -> dict[str, Any]:
        if not starters and not all_rated:
            return {
                "xi_strength": 60.0,
                "bench_strength": 55.0,
                "gk_strength": 60.0,
                "backbone_continuity": 1.0,
                "ideal_weighted_strength": 59.25,
                "active_weighted_strength": 59.25,
                "completeness_delta": 0.0,
            }

        raw_xi = float(np.mean([p["rating"] for p in starters])) if starters else 50.0
        missing_xi = max(0, 11 - len(starters))
        has_gk = any(p["pos_group"] == "GK" for p in starters)
        xi_strength = raw_xi - missing_xi * 2.5 - (0.0 if has_gk else 3.0)

        bench_strength = float(np.mean([p["rating"] for p in bench])) if bench else max(48.0, xi_strength - 8.0)
        gk_list = [p["rating"] for p in starters if p["pos_group"] == "GK"]
        gk_strength = float(np.mean(gk_list)) if gk_list else max(50.0, xi_strength - 3.0)

        top_backbone = sorted(all_rated, key=lambda p: (p["starts"], p["rating"]), reverse=True)[:5]
        starter_ids = {p["player_id"] for p in starters}
        if top_backbone:
            continuity = float(sum(1 for p in top_backbone if p["player_id"] in starter_ids) / len(top_backbone))
        else:
            continuity = 1.0

        ideal_weighted = 0.85 * ideal_xi_strength + 0.15 * ideal_bench_strength
        active_weighted = 0.85 * xi_strength + 0.15 * bench_strength
        return {
            "xi_strength": round(xi_strength, 2),
            "bench_strength": round(bench_strength, 2),
            "gk_strength": round(gk_strength, 2),
            "backbone_continuity": round(continuity, 3),
            "ideal_weighted_strength": round(ideal_weighted, 2),
            "active_weighted_strength": round(active_weighted, 2),
            "completeness_delta": round(active_weighted - ideal_weighted, 2),
        }

    def _apply_official_roster(
        self,
        official_entries: list[dict[str, Any]],
        rated_players: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        by_id = {p["player_id"]: p for p in rated_players}
        by_name = {_normalize_text(p["name"]): p for p in rated_players}
        pos_priors: dict[str, float] = {}
        for pg in ("GK", "DEF", "MID", "FWD"):
            vals = [p["rating"] for p in rated_players if p["pos_group"] == pg]
            pos_priors[pg] = round(float(np.mean(vals)), 1) if vals else 60.0

        starters: list[dict[str, Any]] = []
        bench: list[dict[str, Any]] = []
        used: set[str] = set()
        for entry in official_entries:
            ath = entry.get("athlete") or {}
            pid = str(ath.get("id") or "")
            name = str(ath.get("displayName") or ath.get("shortName") or "")
            if not name:
                continue
            matched = by_id.get(pid) or by_name.get(_normalize_text(name))
            pos_raw = str((entry.get("position") or {}).get("abbreviation") or "")
            if matched is not None:
                p_obj = dict(matched)
                if pos_raw and pos_raw != "SUB":
                    p_obj["position"] = pos_raw
                    p_obj["pos_group"] = _normalize_pos_group(pos_raw)
            else:
                pg = _normalize_pos_group(pos_raw)
                p_obj = {
                    "player_id": pid or _normalize_text(name),
                    "name": name,
                    "jersey": str(entry.get("jersey") or ""),
                    "position": pos_raw or pg,
                    "pos_group": pg,
                    "appearances": 0,
                    "starts": 0,
                    "sub_ins": 0,
                    "goals": 0,
                    "assists": 0,
                    "shots_on_target": 0,
                    "total_shots": 0,
                    "saves": 0,
                    "goals_conceded": 0,
                    "yellow_cards": 0,
                    "red_cards": 0,
                    "rating": pos_priors.get(pg, 60.0),
                }
            # An official entry may supply a newer photo than the team roster.
            photo_url = _player_photo_url(ath)
            if photo_url and (ath.get("headshot") or not p_obj.get("photo_url")):
                p_obj["photo_url"] = photo_url
            p_obj.setdefault("photo_url", "")
            used.add(p_obj["player_id"])
            if entry.get("starter"):
                starters.append(p_obj)
            else:
                bench.append(p_obj)

        out = [p for p in rated_players if p["player_id"] not in used]
        return starters, bench, out

    def _apply_custom_selection(
        self,
        rated_players: list[dict[str, Any]],
        starter_ids: list[str] | None,
        bench_ids: list[str] | None,
        fallback_starters: list[dict[str, Any]],
        fallback_bench: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        if starter_ids is None and bench_ids is None:
            used = {p["player_id"] for p in fallback_starters + fallback_bench}
            out = [p for p in rated_players if p["player_id"] not in used]
            return fallback_starters, fallback_bench, out

        by_id = {p["player_id"]: p for p in rated_players}
        s_set = set(str(x) for x in (starter_ids or []))
        b_set = set(str(x) for x in (bench_ids or [])) - s_set
        starters = [by_id[pid] for pid in (starter_ids or []) if pid in by_id] if starter_ids is not None else [
            p for p in fallback_starters if p["player_id"] not in b_set
        ]
        if bench_ids is not None:
            bench = [by_id[pid] for pid in bench_ids if pid in by_id and pid not in s_set]
        else:
            bench = [p for p in fallback_bench if p["player_id"] not in s_set]
        used = {p["player_id"] for p in starters + bench}
        out = [p for p in rated_players if p["player_id"] not in used]
        return starters, bench, out

    def get_match_lineup(
        self,
        *,
        event_id: str | None = None,
        espn_league_slug: str | None = None,
        league_code: str = "",
        home_espn_id: str | None = None,
        away_espn_id: str | None = None,
        home_name: str = "",
        away_name: str = "",
        force_refresh: bool = False,
        custom_lineup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Mac gunu resmi (aciklandiysa) veya sezon istatistigi tabanli tahmini kadro + yedek uretir."""
        slug = str(espn_league_slug or ESPN_LEAGUE_SLUGS.get(league_code, "")).strip()
        h_id = str(home_espn_id or "").strip()
        a_id = str(away_espn_id or "").strip()

        if not h_id and home_name:
            found_h = self.find_espn_team_for_name(home_name, league_code=league_code)
            if found_h:
                h_id = found_h["espn_id"]
                if not slug:
                    slug = found_h["espn_slug"]
        if not a_id and away_name:
            found_a = self.find_espn_team_for_name(away_name, league_code=league_code)
            if found_a:
                a_id = found_a["espn_id"]
                if not slug:
                    slug = found_a["espn_slug"]

        summary_data: dict[str, Any] = {}
        if event_id and slug:
            summary_data = self._get_json(
                f"{ESPN_BASE_URL}/{slug}/summary?event={urllib.parse.quote(str(event_id))}",
                ttl_sec=120,
                force_refresh=force_refresh,
            )

        official_by_side: dict[str, list[dict[str, Any]]] = {}
        formations: dict[str, str] = {}
        for r_item in summary_data.get("rosters", []) or []:
            ha = str(r_item.get("homeAway") or "")
            entries = r_item.get("roster") or []
            if ha in {"home", "away"} and len(entries) >= 11:
                official_by_side[ha] = entries
                if r_item.get("formation"):
                    formations[ha] = str(r_item["formation"])

        def _fetch_side_roster(tid: str) -> list[dict[str, Any]]:
            if not tid:
                return []
            candidate_slugs: list[str] = []
            with self._lock:
                dir_entry = self._team_dir.get(tid)
            if dir_entry and dir_entry.get("espn_slug"):
                candidate_slugs.append(str(dir_entry["espn_slug"]))
            if slug and slug not in candidate_slugs:
                candidate_slugs.append(slug)
            for c_slug in candidate_slugs:
                res = self._get_json(f"{ESPN_BASE_URL}/{c_slug}/teams/{tid}/roster", ttl_sec=3600)
                athletes = res.get("athletes") or []
                if athletes:
                    return self._build_roster_ratings(athletes)
            return []

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_h = pool.submit(_fetch_side_roster, h_id)
            f_a = pool.submit(_fetch_side_roster, a_id)
            h_rated = f_h.result()
            a_rated = f_a.result()

        if not h_rated and not a_rated and not official_by_side:
            return {
                "status": LineupStatus.BILINMIYOR.value,
                "event_id": event_id or "",
                "is_custom": False,
                "home": {"team_name": home_name, "starters": [], "bench": [], "out": [], "metrics": {}},
                "away": {"team_name": away_name, "starters": [], "bench": [], "out": [], "metrics": {}},
            }

        has_official = bool(official_by_side.get("home") or official_by_side.get("away"))
        status = LineupStatus.RESMI.value if has_official else LineupStatus.BEKLENEN.value

        side_payloads: dict[str, dict[str, Any]] = {}
        for side, t_name, rated in (("home", home_name, h_rated), ("away", away_name, a_rated)):
            ideal_xi, ideal_bench, _ = self._select_expected_squad(rated)
            ideal_m = self._compute_side_metrics(ideal_xi, ideal_bench, rated, 60.0, 55.0)
            ideal_xi_str = ideal_m["xi_strength"] if ideal_xi else 60.0
            ideal_bench_str = ideal_m["bench_strength"] if ideal_bench else 55.0

            if side in official_by_side:
                starters, bench, out = self._apply_official_roster(official_by_side[side], rated)
                seen_ids = {p["player_id"] for p in rated}
                all_pool = rated + [p for p in starters + bench if p["player_id"] not in seen_ids]
            else:
                starters, bench, out = self._select_expected_squad(rated)
                all_pool = rated

            if custom_lineup:
                s_ids = custom_lineup.get(f"{side}_starter_ids")
                b_ids = custom_lineup.get(f"{side}_bench_ids")
                starters, bench, out = self._apply_custom_selection(all_pool, s_ids, b_ids, starters, bench)

            metrics = self._compute_side_metrics(starters, bench, all_pool, ideal_xi_str, ideal_bench_str)
            side_payloads[side] = {
                "team_name": t_name,
                "formation": formations.get(side, ""),
                "starters": starters,
                "bench": bench,
                "out": out,
                "metrics": metrics,
            }

        return {
            "status": status,
            "event_id": event_id or "",
            "espn_league_slug": slug,
            "is_custom": bool(custom_lineup),
            "home": side_payloads["home"],
            "away": side_payloads["away"],
        }
