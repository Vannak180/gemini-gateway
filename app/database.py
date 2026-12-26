"""Database, encryption-at-rest, schema initialization, and backup helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

PACIFIC_TZ = ZoneInfo("America/Los_Angeles")


def get_database_url() -> str:
    """Return configured PostgreSQL connection string from environment, if any."""
    return (os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL") or "").strip()


def is_demo_mode() -> bool:
    """Return True when running as a public portfolio playground sandbox."""
    return os.environ.get("DEMO_MODE", "").strip().lower() in ("1", "true", "yes")


def is_postgres() -> bool:
    """Return True when configured to use PostgreSQL (e.g., Neon Postgres)."""
    if is_demo_mode():
        return False
    return get_database_url().startswith(("postgres://", "postgresql://"))


def resolve_data_dir() -> Path:
    """Resolve persistent data directory lazily from environment or safe local fallback."""
    if is_demo_mode():
        path = Path("/tmp/gemini-gateway-demo")
        path.mkdir(parents=True, exist_ok=True)
        return path
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        path = Path(env_dir)
    else:
        app_data = Path("/app/data")
        local_data = Path(__file__).resolve().parent.parent / "data"
        if app_data.exists() or os.access("/app", os.W_OK):
            path = app_data
        elif local_data.parent.exists() and os.access(local_data.parent, os.W_OK):
            path = local_data
        else:
            path = Path("/tmp/gemini-gateway-data")
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_db_path() -> Path:
    """Return SQLite database file path inside the resolved data directory."""
    return resolve_data_dir() / "gateway.db"


def get_secret_key_path() -> Path:
    """Return Fernet secret key file path inside the resolved data directory."""
    return resolve_data_dir() / ".secret.key"


_DB_LOCK = threading.RLock()
_FERNET_LOCK = threading.Lock()
_CACHED_FERNET: Fernet | None = None
_INIT_LOCK = threading.Lock()
_DB_INITIALIZED = False
_LAST_RPD_CHECK_TS = 0.0


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def pacific_today_str() -> str:
    """Return current date string in America/Los_Angeles (Pacific Time)."""
    return datetime.now(PACIFIC_TZ).strftime("%Y-%m-%d")


def get_fernet() -> Fernet:
    """Load Fernet key from FERNET_SECRET_KEY env var or local {DATA_DIR}/.secret.key."""
    global _CACHED_FERNET
    with _FERNET_LOCK:
        if _CACHED_FERNET is not None:
            return _CACHED_FERNET
        env_key = os.environ.get("FERNET_SECRET_KEY", "").strip()
        if env_key:
            _CACHED_FERNET = Fernet(env_key.encode("utf-8"))
            return _CACHED_FERNET
        if is_postgres():
            raise RuntimeError(
                "FERNET_SECRET_KEY environment variable is required when using PostgreSQL."
            )
        secret_key_path = get_secret_key_path()
        if secret_key_path.exists():
            key_bytes = secret_key_path.read_bytes().strip()
        else:
            key_bytes = Fernet.generate_key()
            secret_key_path.write_bytes(key_bytes)
            try:
                os.chmod(secret_key_path, 0o600)
            except OSError:
                pass
        _CACHED_FERNET = Fernet(key_bytes)
        return _CACHED_FERNET


def encrypt_api_key(raw_key: str) -> str:
    """Encrypt a Gemini API key using AES-based Fernet encryption."""
    return get_fernet().encrypt(raw_key.strip().encode("utf-8")).decode("utf-8")


def decrypt_api_key(token: str) -> str:
    """Decrypt a stored Fernet-encrypted API key."""
    return get_fernet().decrypt(token.encode("utf-8")).decode("utf-8")


def mask_api_key(raw_key: str) -> str:
    """Mask an API key so only prefix and suffix are visible (e.g. AIzaSy12••••9xYz)."""
    key = raw_key.strip()
    if len(key) >= 12:
        return f"{key[:8]}••••{key[-4:]}"
    if len(key) > 6:
        return f"{key[:3]}••••{key[-3:]}"
    return "••••"


def hash_api_key(raw_key: str) -> str:
    """Compute a deterministic SHA-256 digest for duplicate detection."""
    return hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random salt."""
    salt_bytes = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 200_000)
    return f"pbkdf2_sha256${base64.b64encode(salt_bytes).decode()}${base64.b64encode(dk).decode()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash."""
    try:
        scheme, b64_salt, b64_dk = stored_hash.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        salt_bytes = base64.b64decode(b64_salt.encode())
        expected = base64.b64decode(b64_dk.encode())
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 200_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _derive_passphrase_fernet(passphrase: str, salt: bytes) -> Fernet:
    """Derive a portable Fernet cipher from a user passphrase and salt."""
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=200_000,
    )
    key = base64.urlsafe_b64encode(kdf.derive(passphrase.encode("utf-8")))
    return Fernet(key)


class _PGConnWrapper:
    """Lightweight psycopg connection wrapper accepting SQLite-style '?' placeholders."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] | None = None) -> Any:
        pg_sql = sql.replace("?", "%s")
        if params is None:
            return self._conn.execute(pg_sql)
        return self._conn.execute(pg_sql, params)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


@contextmanager
def get_conn() -> Iterator[Any]:
    """Yield a PostgreSQL (Neon) connection when DATABASE_URL is set, else local SQLite."""
    if is_postgres():
        import psycopg
        from psycopg.rows import dict_row

        raw_conn = psycopg.connect(
            get_database_url(),
            row_factory=dict_row,
            prepare_threshold=None,
        )
        conn = _PGConnWrapper(raw_conn)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return

    with _DB_LOCK:
        conn = sqlite3.connect(str(get_db_path()), check_same_thread=False, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


DEFAULT_FREE_TIER_MODELS: list[dict[str, Any]] = [
    {
        "model_id": "gemini-2.5-flash",
        "display_name": "Gemini 2.5 Flash",
        "rpm_limit": 10,
        "rpd_limit": 250,
        "tpm_limit": 250_000,
        "category": "balanced",
        "khmer_recommendation": (
            "ល្អបំផុតសម្រាប់ការងារទូទៅ និងឆ្លាតវៃរហ័ស៖ សាកសមសម្រាប់ Chatbot, n8n Automation, "
            "សង្ខេបអត្ថបទ ភាសាខ្មែរ/អង់គ្លេស និងការបង្កើត JSON Structured Output។"
        ),
    },
    {
        "model_id": "gemini-2.5-flash-lite",
        "display_name": "Gemini 2.5 Flash-Lite",
        "rpm_limit": 15,
        "rpd_limit": 1000,
        "tpm_limit": 250_000,
        "category": "high-throughput",
        "khmer_recommendation": (
            "សន្សំសំចៃបំផុត និងមានកូតាប្រចាំថ្ងៃខ្ពស់ (1,000 RPD/គណនី)៖ "
            "ល្អសម្រាប់កិច្ចការបរិមាណច្រើន ការបកប្រែអត្ថបទខ្លីៗ Classification និង Webhook រហ័ស។"
        ),
    },
    {
        "model_id": "gemini-2.5-pro",
        "display_name": "Gemini 2.5 Pro",
        "rpm_limit": 5,
        "rpd_limit": 100,
        "tpm_limit": 250_000,
        "category": "reasoning",
        "khmer_recommendation": (
            "ជំនាញវិភាគស៊ីជម្រៅ និងសរសេរកូដស្មុគស្មាញ៖ ប្រើសម្រាប់ Debugging កូដ, "
            "គណិតវិទ្យា, វិភាគឯកសារវែងៗ ឬ Reasoning ដែលត្រូវការភាពត្រឹមត្រូវខ្ពស់ (កូតាតិច 100 RPD/គណនី)។"
        ),
    },
    {
        "model_id": "gemini-2.0-flash",
        "display_name": "Gemini 2.0 Flash",
        "rpm_limit": 15,
        "rpd_limit": 200,
        "tpm_limit": 1_000_000,
        "category": "general",
        "khmer_recommendation": (
            "ល្បឿនលឿន និងមាន TPM ខ្ពស់ (1M tokens/នាទី)៖ សាកសមសម្រាប់វិភាគរូបភាព Multimodal, "
            "ដំណើរការទិន្នន័យបរិមាណច្រើន និង Workflow បន្ទាន់ក្នុង n8n។"
        ),
    },
]


_SQLITE_DDL: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS api_keys (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        label TEXT NOT NULL,
        encrypted_key TEXT NOT NULL,
        masked_key TEXT NOT NULL,
        key_hash TEXT NOT NULL UNIQUE,
        status TEXT NOT NULL DEFAULT 'active',
        today_requests INTEGER NOT NULL DEFAULT 0,
        total_requests INTEGER NOT NULL DEFAULT 0,
        success_requests INTEGER NOT NULL DEFAULT 0,
        rate_limit_hits INTEGER NOT NULL DEFAULT 0,
        last_used_at TEXT,
        last_error TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS model_cooldowns (
        key_id INTEGER NOT NULL,
        model_id TEXT NOT NULL,
        cooldown_until REAL NOT NULL,
        reason TEXT,
        PRIMARY KEY (key_id, model_id),
        FOREIGN KEY (key_id) REFERENCES api_keys(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS models_catalog (
        model_id TEXT PRIMARY KEY,
        display_name TEXT NOT NULL,
        rpm_limit INTEGER NOT NULL DEFAULT 10,
        rpd_limit INTEGER NOT NULL DEFAULT 250,
        tpm_limit INTEGER NOT NULL DEFAULT 250000,
        khmer_recommendation TEXT NOT NULL DEFAULT '',
        category TEXT NOT NULL DEFAULT 'general',
        is_active INTEGER NOT NULL DEFAULT 1,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS virtual_keys (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        project_name TEXT NOT NULL UNIQUE,
        virtual_key TEXT NOT NULL UNIQUE,
        is_active INTEGER NOT NULL DEFAULT 1,
        today_requests INTEGER NOT NULL DEFAULT 0,
        total_requests INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        last_used_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS request_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        epoch_ts REAL NOT NULL,
        virtual_key_name TEXT NOT NULL,
        protocol TEXT NOT NULL,
        account_label TEXT NOT NULL,
        key_id INTEGER,
        model TEXT NOT NULL,
        status_code INTEGER NOT NULL,
        latency_ms INTEGER NOT NULL,
        failover_trace TEXT NOT NULL DEFAULT '',
        is_stream INTEGER NOT NULL DEFAULT 0,
        auto_switches INTEGER NOT NULL DEFAULT 0
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_request_logs_epoch ON request_logs(epoch_ts DESC)",
    "CREATE INDEX IF NOT EXISTS idx_model_cooldowns_until ON model_cooldowns(cooldown_until)",
]

_POSTGRES_DDL: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS api_keys (
        id SERIAL PRIMARY KEY,
        label TEXT NOT NULL,
        encrypted_key TEXT NOT NULL,
        masked_key TEXT NOT NULL,
        key_hash TEXT NOT NULL UNIQUE,
        status TEXT NOT NULL DEFAULT 'active',
        today_requests INTEGER NOT NULL DEFAULT 0,
        total_requests INTEGER NOT NULL DEFAULT 0,
        success_requests INTEGER NOT NULL DEFAULT 0,
        rate_limit_hits INTEGER NOT NULL DEFAULT 0,
        last_used_at TEXT,
        last_error TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS model_cooldowns (
        key_id INTEGER NOT NULL,
        model_id TEXT NOT NULL,
        cooldown_until DOUBLE PRECISION NOT NULL,
        reason TEXT,
        PRIMARY KEY (key_id, model_id),
        FOREIGN KEY (key_id) REFERENCES api_keys(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS models_catalog (
        model_id TEXT PRIMARY KEY,
        display_name TEXT NOT NULL,
        rpm_limit INTEGER NOT NULL DEFAULT 10,
        rpd_limit INTEGER NOT NULL DEFAULT 250,
        tpm_limit INTEGER NOT NULL DEFAULT 250000,
        khmer_recommendation TEXT NOT NULL DEFAULT '',
        category TEXT NOT NULL DEFAULT 'general',
        is_active INTEGER NOT NULL DEFAULT 1,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS virtual_keys (
        id SERIAL PRIMARY KEY,
        project_name TEXT NOT NULL UNIQUE,
        virtual_key TEXT NOT NULL UNIQUE,
        is_active INTEGER NOT NULL DEFAULT 1,
        today_requests INTEGER NOT NULL DEFAULT 0,
        total_requests INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        last_used_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS request_logs (
        id SERIAL PRIMARY KEY,
        timestamp TEXT NOT NULL,
        epoch_ts DOUBLE PRECISION NOT NULL,
        virtual_key_name TEXT NOT NULL,
        protocol TEXT NOT NULL,
        account_label TEXT NOT NULL,
        key_id INTEGER,
        model TEXT NOT NULL,
        status_code INTEGER NOT NULL,
        latency_ms INTEGER NOT NULL,
        failover_trace TEXT NOT NULL DEFAULT '',
        is_stream INTEGER NOT NULL DEFAULT 0,
        auto_switches INTEGER NOT NULL DEFAULT 0
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_request_logs_epoch ON request_logs(epoch_ts DESC)",
    "CREATE INDEX IF NOT EXISTS idx_model_cooldowns_until ON model_cooldowns(cooldown_until)",
]


def ensure_db_initialized() -> None:
    """Lazily initialize database schema and seed data once per process."""
    global _DB_INITIALIZED
    if _DB_INITIALIZED:
        return
    with _INIT_LOCK:
        if _DB_INITIALIZED:
            return
        init_db()


def init_db() -> None:
    """Initialize DB tables, encryption key (local mode), and default seed data."""
    global _DB_INITIALIZED
    # Ensure local Fernet key exists before DB operations in SQLite mode
    if not is_postgres():
        get_fernet()

    ddl_statements = _POSTGRES_DDL if is_postgres() else _SQLITE_DDL

    with get_conn() as conn:
        if is_postgres():
            # Prevent concurrent cold-start workers from racing on CREATE TABLE IF NOT EXISTS
            conn.execute("SELECT pg_advisory_xact_lock(72839104)")
        for stmt in ddl_statements:
            conn.execute(stmt)

        # Seed default settings only if missing (zero-hardcode override safe)
        initial_password = os.environ.get("ADMIN_PASSWORD") or "admin123"
        default_settings = {
            "admin_password_hash": hash_password(initial_password),
            "session_secret": secrets.token_hex(32),
            "routing_strategy": "round_robin",
            "cooldown_seconds": "60",
            "max_retries": "5",
            "last_rpd_reset_date": pacific_today_str(),
            "total_auto_switches": "0",
        }
        for k, v in default_settings.items():
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT (key) DO NOTHING",
                (k, v),
            )

        # Seed default Free Tier models if catalog is empty
        model_count = int(conn.execute("SELECT COUNT(*) AS cnt FROM models_catalog").fetchone()["cnt"])
        if model_count == 0:
            now = utc_now_iso()
            for model in DEFAULT_FREE_TIER_MODELS:
                conn.execute(
                    """
                    INSERT INTO models_catalog
                    (model_id, display_name, rpm_limit, rpd_limit, tpm_limit, khmer_recommendation, category, is_active, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                    ON CONFLICT (model_id) DO NOTHING
                    """,
                    (
                        model["model_id"],
                        model["display_name"],
                        model["rpm_limit"],
                        model["rpd_limit"],
                        model["tpm_limit"],
                        model["khmer_recommendation"],
                        model["category"],
                        now,
                    ),
                )

        # Seed default virtual project keys if table is empty
        vk_count = int(conn.execute("SELECT COUNT(*) AS cnt FROM virtual_keys").fetchone()["cnt"])
        if vk_count == 0:
            now = utc_now_iso()
            for project in ("n8n-shorts", "quickmenu-bot"):
                conn.execute(
                    """
                    INSERT INTO virtual_keys (project_name, virtual_key, is_active, created_at)
                    VALUES (?, ?, 1, ?)
                    """,
                    (project, f"sk-gw-{secrets.token_urlsafe(24)}", now),
                )

        # Seed realistic sandbox data in Portfolio Playground mode
        if is_demo_mode():
            key_count = int(conn.execute("SELECT COUNT(*) AS cnt FROM api_keys").fetchone()["cnt"])
            if key_count == 0:
                now_iso = utc_now_iso()
                now_ts = time.time()
                demo_keys = [
                    ("Account-1 (Primary)", "AIzaSyDemoPrimaryKey0000000001aA", 42, 45, 42, 3),
                    ("Account-2 (Backup)", "AIzaSyDemoBackupKey00000000002bB", 36, 38, 36, 2),
                    ("Account-3 (Overflow)", "AIzaSyDemoOverflowKey000000003cC", 21, 23, 21, 2),
                ]
                inserted_ids: list[tuple[int, str]] = []
                for label, raw_key, today_r, total_r, ok_r, rl_r in demo_keys:
                    cur = conn.execute(
                        """
                        INSERT INTO api_keys
                        (label, encrypted_key, masked_key, key_hash, status, today_requests,
                         total_requests, success_requests, rate_limit_hits, last_used_at, created_at)
                        VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?)
                        RETURNING id
                        """,
                        (
                            label,
                            encrypt_api_key(raw_key),
                            mask_api_key(raw_key),
                            hash_api_key(raw_key),
                            today_r,
                            total_r,
                            ok_r,
                            rl_r,
                            now_iso,
                            now_iso,
                        ),
                    )
                    inserted_ids.append((int(cur.fetchone()["id"]), label))

                conn.execute(
                    "UPDATE settings SET value = '7' WHERE key = 'total_auto_switches'"
                )
                conn.execute(
                    "UPDATE virtual_keys SET today_requests = 64, total_requests = 312, last_used_at = ? WHERE project_name = 'n8n-shorts'",
                    (now_iso,),
                )
                conn.execute(
                    "UPDATE virtual_keys SET today_requests = 35, total_requests = 184, last_used_at = ? WHERE project_name = 'quickmenu-bot'",
                    (now_iso,),
                )

                demo_logs = [
                    (98, "n8n-shorts", "OpenAI", inserted_ids[0], "gemini-2.5-flash", 200, 214, f"{inserted_ids[0][1]} (200 OK)", 0, 0),
                    (86, "quickmenu-bot", "Gemini", inserted_ids[1], "gemini-2.5-flash-lite", 200, 148, f"{inserted_ids[1][1]} (200 OK)", 0, 0),
                    (74, "n8n-shorts", "OpenAI", inserted_ids[1], "gemini-2.5-flash", 200, 392, f"{inserted_ids[0][1]} (429 → Cooldown 60s) → {inserted_ids[1][1]} (200 OK)", 1, 1),
                    (63, "quickmenu-bot", "OpenAI", inserted_ids[2], "gemini-2.5-pro", 200, 612, f"{inserted_ids[2][1]} (200 OK)", 0, 0),
                    (52, "n8n-shorts", "Gemini", inserted_ids[0], "gemini-2.0-flash", 200, 189, f"{inserted_ids[0][1]} (200 OK)", 0, 0),
                    (41, "n8n-shorts", "OpenAI", inserted_ids[2], "gemini-2.5-flash", 200, 441, f"{inserted_ids[1][1]} (429 → Cooldown 60s) → {inserted_ids[2][1]} (200 OK)", 0, 1),
                    (31, "quickmenu-bot", "OpenAI", inserted_ids[1], "gemini-2.5-flash-lite", 200, 132, f"{inserted_ids[1][1]} (200 OK)", 1, 0),
                    (22, "n8n-shorts", "Gemini", inserted_ids[0], "gemini-2.5-flash", 200, 226, f"{inserted_ids[0][1]} (200 OK)", 0, 0),
                    (13, "quickmenu-bot", "OpenAI", inserted_ids[2], "gemini-2.5-flash", 200, 205, f"{inserted_ids[2][1]} (200 OK)", 0, 0),
                    (5, "n8n-shorts", "OpenAI", inserted_ids[1], "gemini-2.5-flash", 200, 198, f"{inserted_ids[1][1]} (200 OK)", 1, 0),
                ]
                for age_s, vk_name, proto, (kid, lbl), model, status_c, lat, trace, is_str, sw in demo_logs:
                    ts_val = now_ts - age_s
                    ts_iso = datetime.fromtimestamp(ts_val, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    conn.execute(
                        """
                        INSERT INTO request_logs
                        (timestamp, epoch_ts, virtual_key_name, protocol, account_label, key_id, model,
                         status_code, latency_ms, failover_trace, is_stream, auto_switches)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (ts_iso, ts_val, vk_name, proto, lbl, kid, model, status_c, lat, trace, is_str, sw),
                    )

    _DB_INITIALIZED = True


def reset_demo_db() -> None:
    """Reset the ephemeral Portfolio Playground database back to initial seeded state."""
    global _DB_INITIALIZED
    if not is_demo_mode():
        raise RuntimeError("reset_demo_db() is only allowed when DEMO_MODE=true.")
    with _INIT_LOCK:
        with _DB_LOCK:
            data_dir = resolve_data_dir()
            for fname in ("gateway.db", "gateway.db-wal", "gateway.db-shm"):
                fpath = data_dir / fname
                if fpath.exists():
                    try:
                        fpath.unlink()
                    except OSError:
                        pass
            _DB_INITIALIZED = False
            init_db()


def get_setting(key: str, default: str | None = None) -> str | None:
    """Read a single setting value from SQLite."""
    with get_conn() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    """Upsert a setting key/value pair."""
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )


def get_gateway_settings() -> dict[str, Any]:
    """Return configurable routing and gateway settings."""
    with get_conn() as conn:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
        raw = {r["key"]: r["value"] for r in rows}
    return {
        "routing_strategy": raw.get("routing_strategy", "round_robin"),
        "cooldown_seconds": int(raw.get("cooldown_seconds", "60")),
        "max_retries": int(raw.get("max_retries", "5")),
        "last_rpd_reset_date": raw.get("last_rpd_reset_date", pacific_today_str()),
        "total_auto_switches": int(raw.get("total_auto_switches", "0")),
    }


def increment_auto_switches(delta: int = 1) -> None:
    """Atomically increment the global 429/failover auto-switches saved counter."""
    if delta <= 0:
        return
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO settings (key, value) VALUES ('total_auto_switches', ?)
            ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(settings.value AS INTEGER) + ? AS TEXT)
            """,
            (str(delta), delta),
        )


def maybe_reset_daily_rpd(min_interval_seconds: float = 30.0) -> bool:
    """Throttled daily RPD reset check suitable for serverless request hooks."""
    global _LAST_RPD_CHECK_TS
    now = time.time()
    if (now - _LAST_RPD_CHECK_TS) < min_interval_seconds:
        return False
    _LAST_RPD_CHECK_TS = now
    return reset_daily_rpd_if_needed(force=False)


def reset_daily_rpd_if_needed(force: bool = False) -> bool:
    """Reset today_requests to 0 when date in America/Los_Angeles rolls past 00:00."""
    current_pt_date = pacific_today_str()
    with get_conn() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = 'last_rpd_reset_date'").fetchone()
        last_date = row["value"] if row else None
        if force or last_date != current_pt_date:
            conn.execute("UPDATE api_keys SET today_requests = 0")
            conn.execute("UPDATE virtual_keys SET today_requests = 0")
            conn.execute(
                "INSERT INTO settings (key, value) VALUES ('last_rpd_reset_date', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (current_pt_date,),
            )
            return True
    return False


def list_api_keys_raw() -> list[dict[str, Any]]:
    """Return all API key rows including encrypted tokens (internal router use only)."""
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM api_keys ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]


def list_api_keys_safe() -> list[dict[str, Any]]:
    """Return API key metadata with masked prefixes and active per-model cooldowns."""
    now = time.time()
    with get_conn() as conn:
        conn.execute("DELETE FROM model_cooldowns WHERE cooldown_until <= ?", (now,))
        keys = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, label, masked_key, status, today_requests, total_requests,
                       success_requests, rate_limit_hits, last_used_at, last_error, created_at
                FROM api_keys ORDER BY id ASC
                """
            ).fetchall()
        ]
        cooldowns = conn.execute(
            "SELECT key_id, model_id, cooldown_until, reason FROM model_cooldowns WHERE cooldown_until > ?",
            (now,),
        ).fetchall()

    cd_map: dict[int, list[dict[str, Any]]] = {}
    for cd in cooldowns:
        rem = max(1, int(round(cd["cooldown_until"] - now)))
        cd_map.setdefault(cd["key_id"], []).append(
            {
                "model_id": cd["model_id"],
                "remaining_seconds": rem,
                "reason": cd["reason"] or "429",
            }
        )

    for k in keys:
        k["model_cooldowns"] = cd_map.get(k["id"], [])
    return keys


def add_api_key(label: str, raw_key: str) -> dict[str, Any]:
    """Encrypt and store a verified Gemini API key."""
    clean_key = raw_key.strip()
    clean_label = label.strip()
    key_hash = hash_api_key(clean_key)
    masked = mask_api_key(clean_key)
    encrypted = encrypt_api_key(clean_key)
    now = utc_now_iso()

    with get_conn() as conn:
        existing = conn.execute("SELECT id, label FROM api_keys WHERE key_hash = ?", (key_hash,)).fetchone()
        if existing:
            raise ValueError(f"Duplicate API key (already saved under '{existing['label']}').")
        cur = conn.execute(
            """
            INSERT INTO api_keys (label, encrypted_key, masked_key, key_hash, status, created_at)
            VALUES (?, ?, ?, ?, 'active', ?)
            RETURNING id
            """,
            (clean_label, encrypted, masked, key_hash, now),
        )
        new_id = cur.fetchone()["id"]
        row = conn.execute(
            """
            SELECT id, label, masked_key, status, today_requests, total_requests,
                   success_requests, rate_limit_hits, last_used_at, last_error, created_at
            FROM api_keys WHERE id = ?
            """,
            (new_id,),
        ).fetchone()
    result = dict(row)
    result["model_cooldowns"] = []
    return result


def get_decrypted_key(key_id: int) -> str | None:
    """Decrypt and return the raw Gemini API key for internal routing."""
    with get_conn() as conn:
        row = conn.execute("SELECT encrypted_key FROM api_keys WHERE id = ?", (key_id,)).fetchone()
        if not row:
            return None
        return decrypt_api_key(row["encrypted_key"])


def toggle_api_key_status(key_id: int) -> dict[str, Any] | None:
    """Toggle an API key between 'active' and 'disabled' (or recover 'quarantined' -> 'active')."""
    with get_conn() as conn:
        row = conn.execute("SELECT id, status FROM api_keys WHERE id = ?", (key_id,)).fetchone()
        if not row:
            return None
        new_status = "disabled" if row["status"] == "active" else "active"
        clear_err = ", last_error = NULL" if new_status == "active" else ""
        conn.execute(f"UPDATE api_keys SET status = ?{clear_err} WHERE id = ?", (new_status, key_id))
        if new_status == "active":
            conn.execute("DELETE FROM model_cooldowns WHERE key_id = ?", (key_id,))
        updated = conn.execute(
            "SELECT id, label, masked_key, status, last_error FROM api_keys WHERE id = ?",
            (key_id,),
        ).fetchone()
        return dict(updated)


def delete_api_key(key_id: int) -> bool:
    """Delete an API key and its associated cooldowns."""
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
        return cur.rowcount > 0


def clear_key_cooldowns(key_id: int) -> int:
    """Clear all model-specific cooldowns for a given key."""
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM model_cooldowns WHERE key_id = ?", (key_id,))
        return cur.rowcount


def set_model_cooldown(key_id: int, model_id: str, cooldown_until: float, reason: str) -> None:
    """Persist a model-specific cooldown timestamp for (key_id, model_id)."""
    norm_model = model_id.strip().removeprefix("models/")
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO model_cooldowns (key_id, model_id, cooldown_until, reason)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key_id, model_id) DO UPDATE SET
                cooldown_until = excluded.cooldown_until,
                reason = excluded.reason
            """,
            (key_id, norm_model, cooldown_until, reason),
        )


def load_active_cooldowns() -> dict[tuple[int, str], float]:
    """Load non-expired (key_id, model_id) cooldowns from SQLite."""
    now = time.time()
    with get_conn() as conn:
        conn.execute("DELETE FROM model_cooldowns WHERE cooldown_until <= ?", (now,))
        rows = conn.execute(
            "SELECT key_id, model_id, cooldown_until FROM model_cooldowns WHERE cooldown_until > ?",
            (now,),
        ).fetchall()
        return {(int(r["key_id"]), str(r["model_id"])): float(r["cooldown_until"]) for r in rows}


def record_key_success(key_id: int) -> None:
    """Update usage counters on a successful upstream request."""
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE api_keys
            SET today_requests = today_requests + 1,
                total_requests = total_requests + 1,
                success_requests = success_requests + 1,
                last_used_at = ?,
                last_error = NULL
            WHERE id = ?
            """,
            (now, key_id),
        )


def record_key_rate_limit(key_id: int, error_msg: str) -> None:
    """Record a 429/503 hit against a key without counting it as a completed success."""
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE api_keys
            SET total_requests = total_requests + 1,
                rate_limit_hits = rate_limit_hits + 1,
                last_used_at = ?,
                last_error = ?
            WHERE id = ?
            """,
            (now, error_msg[:500], key_id),
        )


def quarantine_key(key_id: int, error_msg: str) -> None:
    """Mark an invalid/unauthorized key (401/403) as quarantined."""
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE api_keys
            SET status = 'quarantined',
                total_requests = total_requests + 1,
                last_used_at = ?,
                last_error = ?
            WHERE id = ?
            """,
            (now, error_msg[:500], key_id),
        )


def record_key_client_error(key_id: int, error_msg: str) -> None:
    """Record a non-rotatable 400 client error attempt on a key."""
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE api_keys
            SET today_requests = today_requests + 1,
                total_requests = total_requests + 1,
                last_used_at = ?,
                last_error = ?
            WHERE id = ?
            """,
            (now, error_msg[:500], key_id),
        )


def list_models_catalog(active_only: bool = False) -> list[dict[str, Any]]:
    """List models in the catalog."""
    sql = "SELECT * FROM models_catalog"
    if active_only:
        sql += " WHERE is_active = 1"
    sql += " ORDER BY is_active DESC, rpd_limit DESC, model_id ASC"
    with get_conn() as conn:
        rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]


def get_model_info(model_id: str) -> dict[str, Any] | None:
    """Get a single model entry by normalized ID."""
    norm = model_id.removeprefix("models/")
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM models_catalog WHERE model_id = ?", (norm,)).fetchone()
        return dict(row) if row else None


def upsert_model(
    model_id: str,
    display_name: str,
    rpm_limit: int,
    rpd_limit: int,
    tpm_limit: int = 250_000,
    khmer_recommendation: str = "",
    category: str = "general",
    is_active: int = 1,
) -> dict[str, Any]:
    """Insert or update a model entry in models_catalog."""
    norm = model_id.strip().removeprefix("models/")
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO models_catalog
            (model_id, display_name, rpm_limit, rpd_limit, tpm_limit, khmer_recommendation, category, is_active, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_id) DO UPDATE SET
                display_name = excluded.display_name,
                rpm_limit = excluded.rpm_limit,
                rpd_limit = excluded.rpd_limit,
                tpm_limit = excluded.tpm_limit,
                khmer_recommendation = excluded.khmer_recommendation,
                category = excluded.category,
                is_active = excluded.is_active,
                updated_at = excluded.updated_at
            """,
            (
                norm,
                display_name.strip() or norm,
                max(1, int(rpm_limit)),
                max(1, int(rpd_limit)),
                max(1000, int(tpm_limit)),
                khmer_recommendation.strip(),
                category.strip() or "general",
                1 if is_active else 0,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM models_catalog WHERE model_id = ?", (norm,)).fetchone()
        return dict(row)


def delete_model(model_id: str) -> bool:
    """Remove a model from models_catalog."""
    norm = model_id.strip().removeprefix("models/")
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM models_catalog WHERE model_id = ?", (norm,))
        return cur.rowcount > 0


def list_virtual_keys() -> list[dict[str, Any]]:
    """List all virtual project keys."""
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM virtual_keys ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]


def create_virtual_key(project_name: str) -> dict[str, Any]:
    """Create a new sk-gw-... virtual key for a project."""
    clean_name = project_name.strip()
    if not clean_name:
        raise ValueError("Project name cannot be empty.")
    token = f"sk-gw-{secrets.token_urlsafe(24)}"
    now = utc_now_iso()
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM virtual_keys WHERE LOWER(project_name) = LOWER(?)", (clean_name,)
        ).fetchone()
        if existing:
            raise ValueError(f"Project '{clean_name}' already exists.")
        cur = conn.execute(
            "INSERT INTO virtual_keys (project_name, virtual_key, is_active, created_at) VALUES (?, ?, 1, ?) RETURNING id",
            (clean_name, token, now),
        )
        new_id = cur.fetchone()["id"]
        row = conn.execute("SELECT * FROM virtual_keys WHERE id = ?", (new_id,)).fetchone()
        return dict(row)


def toggle_virtual_key(vk_id: int) -> dict[str, Any] | None:
    """Enable or disable a virtual key."""
    with get_conn() as conn:
        row = conn.execute("SELECT id, is_active FROM virtual_keys WHERE id = ?", (vk_id,)).fetchone()
        if not row:
            return None
        next_val = 0 if row["is_active"] else 1
        conn.execute("UPDATE virtual_keys SET is_active = ? WHERE id = ?", (next_val, vk_id))
        updated = conn.execute("SELECT * FROM virtual_keys WHERE id = ?", (vk_id,)).fetchone()
        return dict(updated)


def delete_virtual_key(vk_id: int) -> bool:
    """Delete a virtual key."""
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM virtual_keys WHERE id = ?", (vk_id,))
        return cur.rowcount > 0


def authenticate_virtual_key(token: str) -> dict[str, Any] | None:
    """Verify an incoming sk-gw-... virtual key and return its project record if active."""
    if not token:
        return None
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM virtual_keys WHERE virtual_key = ? AND is_active = 1",
            (token.strip(),),
        ).fetchone()
        return dict(row) if row else None


def record_virtual_key_usage(vk_id: int) -> None:
    """Increment request counts on an authenticated virtual project key."""
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE virtual_keys
            SET today_requests = today_requests + 1,
                total_requests = total_requests + 1,
                last_used_at = ?
            WHERE id = ?
            """,
            (now, vk_id),
        )


def log_request(
    virtual_key_name: str,
    protocol: str,
    account_label: str,
    key_id: int | None,
    model: str,
    status_code: int,
    latency_ms: int,
    failover_trace: str,
    is_stream: bool = False,
    auto_switches: int = 0,
) -> None:
    """Persist a completed gateway request to request_logs (keeping latest 5,000 rows)."""
    now_iso = utc_now_iso()
    epoch_ts = time.time()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO request_logs
            (timestamp, epoch_ts, virtual_key_name, protocol, account_label, key_id, model,
             status_code, latency_ms, failover_trace, is_stream, auto_switches)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                epoch_ts,
                virtual_key_name,
                protocol,
                account_label,
                key_id,
                model,
                int(status_code),
                int(latency_ms),
                failover_trace,
                1 if is_stream else 0,
                int(auto_switches),
            ),
        )
        conn.execute(
            """
            DELETE FROM request_logs
            WHERE id NOT IN (SELECT id FROM request_logs ORDER BY id DESC LIMIT 5000)
            """
        )


def get_recent_logs(limit: int = 50) -> list[dict[str, Any]]:
    """Fetch the most recent request logs."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM request_logs ORDER BY id DESC LIMIT ?", (max(1, min(limit, 500)),)
        ).fetchall()
        return [dict(r) for r in rows]


def get_dashboard_stats() -> dict[str, Any]:
    """Compute real-time KPIs, 10s rolling traffic buckets, keys, models, and logs."""
    now = time.time()
    cutoff_60s = now - 60.0
    cutoff_120s = now - 120.0

    keys = list_api_keys_safe()
    models = list_models_catalog(active_only=False)
    virtual_keys = list_virtual_keys()
    settings = get_gateway_settings()
    recent_logs = get_recent_logs(50)

    active_keys_count = sum(1 for k in keys if k["status"] == "active" and not k["model_cooldowns"])
    ready_or_cd_active = sum(1 for k in keys if k["status"] == "active")
    total_keys_count = len(keys)
    today_total_requests = sum(k["today_requests"] for k in keys)

    now_pt = datetime.now(PACIFIC_TZ)
    today_midnight_pt = now_pt.replace(hour=0, minute=0, second=0, microsecond=0)
    cutoff_pt_today = today_midnight_pt.timestamp()

    with get_conn() as conn:
        rpm_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM request_logs WHERE epoch_ts >= ?", (cutoff_60s,)
        ).fetchone()
        realtime_rpm = rpm_row["cnt"] if rpm_row else 0

        model_rpm_rows = conn.execute(
            """
            SELECT model, COUNT(*) AS cnt
            FROM request_logs
            WHERE epoch_ts >= ?
            GROUP BY model
            """,
            (cutoff_60s,),
        ).fetchall()
        model_rpm_map = {str(r["model"]): int(r["cnt"]) for r in model_rpm_rows}

        model_rpd_rows = conn.execute(
            """
            SELECT model, COUNT(*) AS cnt
            FROM request_logs
            WHERE epoch_ts >= ? AND status_code >= 200 AND status_code < 300
            GROUP BY model
            """,
            (cutoff_pt_today,),
        ).fetchall()
        model_rpd_map = {str(r["model"]): int(r["cnt"]) for r in model_rpd_rows}

        traffic_rows = conn.execute(
            """
            SELECT epoch_ts, status_code, auto_switches
            FROM request_logs
            WHERE epoch_ts >= ?
            ORDER BY epoch_ts ASC
            """,
            (cutoff_120s,),
        ).fetchall()

    # Build 12 buckets of 10 seconds covering the last 2 minutes
    bucket_start = now - 120.0
    buckets: list[dict[str, Any]] = []
    for i in range(12):
        b_end = bucket_start + (i + 1) * 10.0
        dt_label = datetime.fromtimestamp(b_end).strftime("%H:%M:%S")
        buckets.append({"label": dt_label, "ok_200": 0, "switches_429": 0})

    for row in traffic_rows:
        idx = int((row["epoch_ts"] - bucket_start) // 10.0)
        if idx < 0:
            idx = 0
        elif idx >= 12:
            idx = 11
        if 200 <= row["status_code"] < 300:
            buckets[idx]["ok_200"] += 1
        if row["auto_switches"] > 0:
            buckets[idx]["switches_429"] += row["auto_switches"]
        elif row["status_code"] == 429:
            buckets[idx]["switches_429"] += 1

    # Add calculated total pool capacity per model summed across active keys
    for m in models:
        m["active_keys_count"] = ready_or_cd_active
        m["pool_rpm_capacity"] = ready_or_cd_active * int(m["rpm_limit"])
        m["pool_tpm_capacity"] = ready_or_cd_active * int(m["tpm_limit"])
        m["pool_rpd_capacity"] = ready_or_cd_active * int(m["rpd_limit"])
        m["current_rpm"] = model_rpm_map.get(m["model_id"], 0)
        m["today_used"] = model_rpd_map.get(m["model_id"], 0)

    # Pacific Time reset countdown
    tomorrow_midnight_pt = (now_pt + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    seconds_until_reset = max(0, int((tomorrow_midnight_pt - now_pt).total_seconds()))

    return {
        "kpis": {
            "active_keys": ready_or_cd_active,
            "ready_keys_now": active_keys_count,
            "total_keys": total_keys_count,
            "realtime_rpm": realtime_rpm,
            "today_requests": today_total_requests,
            "auto_switches_saved": settings["total_auto_switches"],
        },
        "traffic_series": buckets,
        "keys": keys,
        "models": models,
        "virtual_keys": virtual_keys,
        "settings": settings,
        "recent_logs": recent_logs,
        "pacific_time": {
            "current": now_pt.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "seconds_until_reset": seconds_until_reset,
        },
    }


def export_backup(passphrase: str | None = None) -> dict[str, Any]:
    """Export all gateway configuration, models, virtual keys, and encrypted API keys."""
    with get_conn() as conn:
        settings_rows = conn.execute(
            "SELECT key, value FROM settings WHERE key NOT IN ('admin_password_hash', 'session_secret')"
        ).fetchall()
        models_rows = conn.execute("SELECT * FROM models_catalog").fetchall()
        vk_rows = conn.execute("SELECT * FROM virtual_keys").fetchall()
        key_rows = conn.execute("SELECT * FROM api_keys ORDER BY id ASC").fetchall()

    salt_b64 = ""
    mode = "instance_fernet"
    portable_cipher: Fernet | None = None
    if passphrase and passphrase.strip():
        salt = secrets.token_bytes(16)
        salt_b64 = base64.b64encode(salt).decode("utf-8")
        portable_cipher = _derive_passphrase_fernet(passphrase.strip(), salt)
        mode = "passphrase_fernet"

    exported_keys: list[dict[str, Any]] = []
    for k in key_rows:
        enc_token = k["encrypted_key"]
        if portable_cipher is not None:
            raw_key = decrypt_api_key(enc_token)
            enc_token = portable_cipher.encrypt(raw_key.encode("utf-8")).decode("utf-8")
        exported_keys.append(
            {
                "label": k["label"],
                "encrypted_key": enc_token,
                "masked_key": k["masked_key"],
                "key_hash": k["key_hash"],
                "status": k["status"],
                "today_requests": k["today_requests"],
                "total_requests": k["total_requests"],
                "success_requests": k["success_requests"],
                "rate_limit_hits": k["rate_limit_hits"],
                "created_at": k["created_at"],
            }
        )

    return {
        "format": "gemini-gateway-backup-v1",
        "exported_at": utc_now_iso(),
        "encryption_mode": mode,
        "salt": salt_b64,
        "settings": {r["key"]: r["value"] for r in settings_rows},
        "models_catalog": [dict(m) for m in models_rows],
        "virtual_keys": [
            {
                "project_name": v["project_name"],
                "virtual_key": v["virtual_key"],
                "is_active": v["is_active"],
                "today_requests": v["today_requests"],
                "total_requests": v["total_requests"],
                "created_at": v["created_at"],
            }
            for v in vk_rows
        ],
        "api_keys": exported_keys,
    }


def import_backup(payload: dict[str, Any], passphrase: str | None = None) -> dict[str, int]:
    """Restore gateway configuration, models, virtual keys, and encrypted API keys."""
    if payload.get("format") != "gemini-gateway-backup-v1":
        raise ValueError("Invalid backup file format.")

    mode = payload.get("encryption_mode", "instance_fernet")
    portable_cipher: Fernet | None = None
    if mode == "passphrase_fernet":
        if not passphrase or not passphrase.strip():
            raise ValueError("This backup requires the export passphrase to decrypt API keys.")
        salt_b64 = payload.get("salt", "")
        salt = base64.b64decode(salt_b64.encode("utf-8"))
        portable_cipher = _derive_passphrase_fernet(passphrase.strip(), salt)

    # Pre-validate & re-encrypt all API keys before mutating DB
    prepared_keys: list[dict[str, Any]] = []
    for k in payload.get("api_keys", []):
        enc_token = k.get("encrypted_key", "")
        try:
            if portable_cipher is not None:
                raw_key = portable_cipher.decrypt(enc_token.encode("utf-8")).decode("utf-8")
            else:
                raw_key = decrypt_api_key(enc_token)
        except InvalidToken as exc:
            raise ValueError(
                f"Failed to decrypt API key '{k.get('label', 'unknown')}'. "
                "Check your passphrase or ensure .secret.key matches the source instance."
            ) from exc

        prepared_keys.append(
            {
                "label": k["label"],
                "encrypted_key": encrypt_api_key(raw_key),
                "masked_key": mask_api_key(raw_key),
                "key_hash": hash_api_key(raw_key),
                "status": k.get("status", "active"),
                "today_requests": int(k.get("today_requests", 0)),
                "total_requests": int(k.get("total_requests", 0)),
                "success_requests": int(k.get("success_requests", 0)),
                "rate_limit_hits": int(k.get("rate_limit_hits", 0)),
                "created_at": k.get("created_at") or utc_now_iso(),
            }
        )

    counts = {"settings": 0, "models": 0, "virtual_keys": 0, "api_keys": 0}
    with get_conn() as conn:
        for s_key, s_val in (payload.get("settings") or {}).items():
            if s_key in ("admin_password_hash", "session_secret"):
                continue
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(s_key), str(s_val)),
            )
            counts["settings"] += 1

        for m in payload.get("models_catalog", []):
            norm = str(m["model_id"]).strip().removeprefix("models/")
            conn.execute(
                """
                INSERT INTO models_catalog
                (model_id, display_name, rpm_limit, rpd_limit, tpm_limit, khmer_recommendation, category, is_active, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    rpm_limit = excluded.rpm_limit,
                    rpd_limit = excluded.rpd_limit,
                    tpm_limit = excluded.tpm_limit,
                    khmer_recommendation = excluded.khmer_recommendation,
                    category = excluded.category,
                    is_active = excluded.is_active,
                    updated_at = excluded.updated_at
                """,
                (
                    norm,
                    m.get("display_name", norm),
                    int(m.get("rpm_limit", 10)),
                    int(m.get("rpd_limit", 250)),
                    int(m.get("tpm_limit", 250_000)),
                    m.get("khmer_recommendation", ""),
                    m.get("category", "general"),
                    int(m.get("is_active", 1)),
                    m.get("updated_at") or utc_now_iso(),
                ),
            )
            counts["models"] += 1

        for vk in payload.get("virtual_keys", []):
            conn.execute(
                """
                INSERT INTO virtual_keys
                (project_name, virtual_key, is_active, today_requests, total_requests, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_name) DO UPDATE SET
                    virtual_key = excluded.virtual_key,
                    is_active = excluded.is_active
                """,
                (
                    vk["project_name"],
                    vk["virtual_key"],
                    int(vk.get("is_active", 1)),
                    int(vk.get("today_requests", 0)),
                    int(vk.get("total_requests", 0)),
                    vk.get("created_at") or utc_now_iso(),
                ),
            )
            counts["virtual_keys"] += 1

        for pk in prepared_keys:
            conn.execute(
                """
                INSERT INTO api_keys
                (label, encrypted_key, masked_key, key_hash, status, today_requests, total_requests, success_requests, rate_limit_hits, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(key_hash) DO UPDATE SET
                    label = excluded.label,
                    encrypted_key = excluded.encrypted_key,
                    status = excluded.status
                """,
                (
                    pk["label"],
                    pk["encrypted_key"],
                    pk["masked_key"],
                    pk["key_hash"],
                    pk["status"],
                    pk["today_requests"],
                    pk["total_requests"],
                    pk["success_requests"],
                    pk["rate_limit_hits"],
                    pk["created_at"],
                ),
            )
            counts["api_keys"] += 1

    return counts
