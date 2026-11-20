"""Kitsune OpenAI uyumlu REST API sunucusu ve web/pages/ statik dosya sunumu."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from kitsune.config import ALL_LEAGUES
from kitsune.data.live_feed import ESPN_LEAGUE_SLUGS
from web.auth_store import AuthAndQuotaStore
from web.service import AVAILABLE_MODELS, KitsuneAPIService, _default_auth_db_path

PAGES_DIR = Path(__file__).resolve().parent / "pages"

_STATIC_ROUTES: dict[str, tuple[str, str]] = {
    "/": ("landing.html", "text/html; charset=utf-8"),
    "/app": ("app.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/landing.css": ("landing.css", "text/css; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/shared.js": ("shared.js", "application/javascript; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/model-icons/rich.svg": ("model-icons/rich.svg", "image/svg+xml; charset=utf-8"),
    "/model-icons/elo.svg": ("model-icons/elo.svg", "image/svg+xml; charset=utf-8"),
    "/model-icons/pulse.svg": ("model-icons/pulse.svg", "image/svg+xml; charset=utf-8"),
    "/model-icons/spectrum.svg": ("model-icons/spectrum.svg", "image/svg+xml; charset=utf-8"),
    "/model-icons/sync.svg": ("model-icons/sync.svg", "image/svg+xml; charset=utf-8"),
    "/logo.svg": ("logo.svg", "image/svg+xml; charset=utf-8"),
    "/fonts/space-grotesk-latin.woff2": ("fonts/space-grotesk-latin.woff2", "font/woff2"),
    "/fonts/space-grotesk-latin-ext.woff2": ("fonts/space-grotesk-latin-ext.woff2", "font/woff2"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml; charset=utf-8"),
    "/favicon.ico": ("favicon.svg", "image/svg+xml; charset=utf-8"),
}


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

        def _send_bytes(self, status: int, raw: bytes, content_type: str) -> None:
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self._safe_write(raw)

        def _send_text(self, status: int, body: str, content_type: str) -> None:
            self._send_bytes(status, body.encode("utf-8"), content_type)

        def _origin(self) -> str:
            proto = str(self.headers.get("X-Forwarded-Proto") or "http").split(",")[0].strip()
            host_h = str(self.headers.get("Host") or f"{host}:{port}").strip()
            return f"{proto}://{host_h}"

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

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

            if path in _STATIC_ROUTES:
                fname, ctype = _STATIC_ROUTES[path]
                file_path = PAGES_DIR / fname
                if not file_path.is_file():
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Statik dosya bulunamadi: {fname}", "not_found_error")
                    return
                self._send_bytes(HTTPStatus.OK, file_path.read_bytes(), ctype)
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
                    "description": "Zaman kesimli 1X2, Alt/Üst, Gol Aralığı ve KG Var/Yok futbol tahmin platformu.",
                    "start_url": "/app",
                    "scope": "/",
                    "display": "standalone",
                    "background_color": "#14110F",
                    "theme_color": "#E8642C",
                    "lang": "tr",
                    "icons": [{"src": "/favicon.svg", "sizes": "any", "type": "image/svg+xml"}],
                }
                self._send_text(
                    HTTPStatus.OK,
                    json.dumps(manifest, ensure_ascii=False),
                    "application/manifest+json; charset=utf-8",
                )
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
                                "icon": m["icon"],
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
                force_refresh = (qs.get("force_refresh") or ["false"])[0].strip().lower() in {"1", "true", "yes"}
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
