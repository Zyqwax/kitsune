"""Kullanici kimlik dogrulama, gunluk tahmin kotasi (misafir: 3, uye: 20) ve tahmin gecmisi deposu."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kitsune.model_names import normalize_prediction_models

GUEST_DAILY_LIMIT = 3
USER_DAILY_LIMIT = 20
ADMIN_DAILY_LIMIT = 9999


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _hash_password(password: str, salt_hex: str | None = None) -> str:
    salt = salt_hex or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), 100_000).hex()
    return f"{salt}${dk}"


def _verify_password(password: str, stored: str) -> bool:
    if "$" not in stored:
        return False
    salt_hex, expected_hex = stored.split("$", 1)
    try:
        candidate = _hash_password(password, salt_hex=salt_hex)
    except ValueError:
        return False
    return hmac.compare_digest(candidate, stored)


@dataclass
class AuthAndQuotaStore:
    """SQLite tabanli kullanici oturumlari, gunluk kota ve kalici tahmin gecmisi."""

    db_path: Path = Path("data/kitsune_app.sqlite")
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.db_path = Path(self.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._conn() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS quota_usage (
                    actor_key TEXT NOT NULL,
                    day_utc TEXT NOT NULL,
                    used_count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (actor_key, day_utc)
                );
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id TEXT PRIMARY KEY,
                    actor_key TEXT NOT NULL,
                    user_id INTEGER,
                    created_at TEXT NOT NULL,
                    home_label TEXT NOT NULL,
                    away_label TEXT NOT NULL,
                    league_code TEXT NOT NULL,
                    kickoff_utc TEXT NOT NULL,
                    pick_label TEXT NOT NULL,
                    p_home REAL NOT NULL,
                    p_draw REAL NOT NULL,
                    p_away REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_hist_actor ON prediction_history (actor_key, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_hist_user ON prediction_history (user_id, created_at DESC);
                """
            )
            cols = {r[1] for r in con.execute("PRAGMA table_info(users)").fetchall()}
            if "role" not in cols:
                con.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=10.0)

    def _migrate_guest_history(self, con: sqlite3.Connection, guest_id: str, user_id: int) -> None:
        clean_guest = (guest_id or "").strip()[:120]
        if not clean_guest:
            return
        con.execute(
            "UPDATE prediction_history SET actor_key = ?, user_id = ? WHERE actor_key = ? AND user_id IS NULL",
            (f"user:{user_id}", user_id, f"guest:{clean_guest}"),
        )

    def register_user(self, username: str, password: str, guest_id: str = "") -> dict[str, Any]:
        clean_user = str(username or "").strip()
        if not (3 <= len(clean_user) <= 32):
            raise ValueError("Kullanıcı adı 3 ile 32 karakter arasında olmalıdır.")
        if len(str(password or "")) < 4:
            raise ValueError("Şifre en az 4 karakter olmalıdır.")

        now_iso = _utc_now_iso()
        pw_hash = _hash_password(str(password))
        token = secrets.token_urlsafe(32)
        with self._lock, self._conn() as con:
            existing = con.execute(
                "SELECT id FROM users WHERE LOWER(username) = LOWER(?)", (clean_user,)
            ).fetchone()
            if existing is not None:
                raise ValueError("Bu kullanıcı adı zaten kayıtlı.")
            cur = con.execute(
                "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
                (clean_user, pw_hash, now_iso),
            )
            user_id = int(cur.lastrowid)
            con.execute(
                "INSERT INTO sessions(token, user_id, created_at) VALUES (?, ?, ?)",
                (token, user_id, now_iso),
            )
            self._migrate_guest_history(con, guest_id, user_id)

        actor = self.resolve_actor(token=token, guest_id=guest_id)
        return {**actor, "token": token}

    def login_user(self, username: str, password: str, guest_id: str = "") -> dict[str, Any]:
        clean_user = str(username or "").strip()
        if not clean_user or not password:
            raise ValueError("Kullanıcı adı ve şifre zorunludur.")

        token = secrets.token_urlsafe(32)
        now_iso = _utc_now_iso()
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT id, password_hash FROM users WHERE LOWER(username) = LOWER(?)", (clean_user,)
            ).fetchone()
            if row is None or not _verify_password(str(password), str(row[1])):
                raise ValueError("Kullanıcı adı veya şifre hatalı.")
            user_id = int(row[0])
            con.execute(
                "INSERT INTO sessions(token, user_id, created_at) VALUES (?, ?, ?)",
                (token, user_id, now_iso),
            )
            self._migrate_guest_history(con, guest_id, user_id)

        actor = self.resolve_actor(token=token, guest_id=guest_id)
        return {**actor, "token": token}

    def logout_token(self, token: str) -> None:
        clean_tok = (token or "").strip()
        if not clean_tok:
            return
        with self._lock, self._conn() as con:
            con.execute("DELETE FROM sessions WHERE token = ?", (clean_tok,))

    def resolve_actor(self, token: str = "", guest_id: str = "") -> dict[str, Any]:
        clean_tok = (token or "").strip()
        clean_guest = (guest_id or "anon").strip()[:120] or "anon"
        day = _today_utc()

        with self._lock, self._conn() as con:
            user_row = None
            if clean_tok:
                user_row = con.execute(
                    "SELECT u.id, u.username, u.role FROM sessions s JOIN users u ON s.user_id = u.id WHERE s.token = ?",
                    (clean_tok,),
                ).fetchone()

            if user_row is not None:
                user_id = int(user_row[0])
                username = str(user_row[1])
                role = str(user_row[2] or "user")
                actor_key = f"user:{user_id}"
                daily_limit = ADMIN_DAILY_LIMIT if role == "admin" else USER_DAILY_LIMIT
                authenticated = True
            else:
                user_id = None
                username = None
                role = "guest"
                actor_key = f"guest:{clean_guest}"
                daily_limit = GUEST_DAILY_LIMIT
                authenticated = False

            q_row = con.execute(
                "SELECT used_count FROM quota_usage WHERE actor_key = ? AND day_utc = ?",
                (actor_key, day),
            ).fetchone()
            used_today = int(q_row[0]) if q_row is not None else 0

        return {
            "authenticated": authenticated,
            "user_id": user_id,
            "username": username,
            "role": role,
            "actor_key": actor_key,
            "daily_limit": daily_limit,
            "used_today": used_today,
            "remaining": max(0, daily_limit - used_today),
        }

    def ensure_user(self, username: str, password: str, role: str = "admin") -> dict[str, Any]:
        """Kullaniciyi olusturur veya mevcutsa sifresini ve rolunu gunceller."""
        clean_user = str(username or "").strip()
        if not (3 <= len(clean_user) <= 32):
            raise ValueError("Kullanıcı adı 3 ile 32 karakter arasında olmalıdır.")
        if len(str(password or "")) < 4:
            raise ValueError("Şifre en az 4 karakter olmalıdır.")
        now_iso = _utc_now_iso()
        pw_hash = _hash_password(str(password))
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT id FROM users WHERE LOWER(username) = LOWER(?)", (clean_user,)
            ).fetchone()
            if row is None:
                cur = con.execute(
                    "INSERT INTO users(username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                    (clean_user, pw_hash, role, now_iso),
                )
                uid = int(cur.lastrowid)
            else:
                uid = int(row[0])
                con.execute(
                    "UPDATE users SET password_hash = ?, role = ? WHERE id = ?",
                    (pw_hash, role, uid),
                )
        return {"user_id": uid, "username": clean_user, "role": role}

    def consume_quota(self, actor_key: str, daily_limit: int) -> dict[str, int]:
        day = _today_utc()
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT used_count FROM quota_usage WHERE actor_key = ? AND day_utc = ?",
                (actor_key, day),
            ).fetchone()
            used = int(row[0]) if row is not None else 0
            if used >= daily_limit:
                raise PermissionError(
                    f"Günlük tahmin hakkınız doldu ({used}/{daily_limit}). Daha fazla hak için giriş yapın veya yarın tekrar deneyin."
                )
            con.execute(
                """
                INSERT INTO quota_usage(actor_key, day_utc, used_count) VALUES (?, ?, 1)
                ON CONFLICT(actor_key, day_utc) DO UPDATE SET used_count = used_count + 1
                """,
                (actor_key, day),
            )
            new_used = used + 1
        return {
            "daily_limit": daily_limit,
            "used_today": new_used,
            "remaining": max(0, daily_limit - new_used),
        }

    def save_prediction(self, actor: dict[str, Any], prediction_payload: dict[str, Any]) -> dict[str, Any]:
        hist_id = uuid.uuid4().hex[:16]
        created_at = _utc_now_iso()
        mi = prediction_payload.get("match_info") or {}
        rich = (prediction_payload.get("models") or {}).get("kitsune-rich-v1") or {}

        home_label = str(mi.get("home_label") or "")
        away_label = str(mi.get("away_label") or "")
        league_code = str(mi.get("league_code") or "")
        kickoff_utc = str(mi.get("kickoff_utc") or "")
        pick_label = str(rich.get("balanced_label") or rich.get("argmax_label") or "")
        p_home = float(rich.get("p_home") or 0.0)
        p_draw = float(rich.get("p_draw") or 0.0)
        p_away = float(rich.get("p_away") or 0.0)
        payload_json = json.dumps(prediction_payload, ensure_ascii=False, default=str)

        with self._lock, self._conn() as con:
            con.execute(
                """
                INSERT INTO prediction_history(
                    id, actor_key, user_id, created_at,
                    home_label, away_label, league_code, kickoff_utc,
                    pick_label, p_home, p_draw, p_away, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    hist_id,
                    str(actor["actor_key"]),
                    actor.get("user_id"),
                    created_at,
                    home_label,
                    away_label,
                    league_code,
                    kickoff_utc,
                    pick_label,
                    p_home,
                    p_draw,
                    p_away,
                    payload_json,
                ),
            )
        return {
            "id": hist_id,
            "created_at": created_at,
            "home_label": home_label,
            "away_label": away_label,
            "league_code": league_code,
            "kickoff_utc": kickoff_utc,
            "pick_label": pick_label,
            "p_home": p_home,
            "p_draw": p_draw,
            "p_away": p_away,
        }

    def list_history(self, actor: dict[str, Any], limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._conn() as con:
            if actor.get("user_id") is not None:
                rows = con.execute(
                    """
                    SELECT id, created_at, home_label, away_label, league_code, kickoff_utc,
                           pick_label, p_home, p_draw, p_away, payload_json
                    FROM prediction_history
                    WHERE user_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (actor["user_id"], int(limit)),
                ).fetchall()
            else:
                rows = con.execute(
                    """
                    SELECT id, created_at, home_label, away_label, league_code, kickoff_utc,
                           pick_label, p_home, p_draw, p_away, payload_json
                    FROM prediction_history
                    WHERE actor_key = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (str(actor["actor_key"]), int(limit)),
                ).fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                payload = normalize_prediction_models(json.loads(r[10]))
            except Exception:
                payload = None
            out.append(
                {
                    "id": r[0],
                    "created_at": r[1],
                    "home_label": r[2],
                    "away_label": r[3],
                    "league_code": r[4],
                    "kickoff_utc": r[5],
                    "pick_label": r[6],
                    "p_home": r[7],
                    "p_draw": r[8],
                    "p_away": r[9],
                    "payload": payload,
                }
            )
        return out
