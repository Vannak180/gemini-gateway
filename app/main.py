"""FastAPI application entry point, admin endpoints, auth, and lifecycle management."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import random
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app import database
from app.protocol_adapter import create_gateway_router
from app.router_engine import (
    RouterEngine,
    daily_pacific_reset_loop,
    get_gemini_base_url,
    normalize_model_id,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
SESSION_COOKIE_NAME = "gw_admin_session"
SESSION_TTL_SECONDS = 7 * 86400

router_engine = RouterEngine()
_http_client: httpx.AsyncClient | None = None


def get_http_client() -> httpx.AsyncClient:
    """Return shared async HTTPX client, initializing lazily if needed."""
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )
    return _http_client


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize DB, warm cooldown cache, start PT reset loop (non-Vercel), and clean up."""
    global _http_client
    database.ensure_db_initialized()
    router_engine.load_cooldowns_from_db()

    _http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0),
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
    )

    stop_event = asyncio.Event()
    reset_task: asyncio.Task[None] | None = None
    if not os.environ.get("VERCEL"):
        reset_task = asyncio.create_task(daily_pacific_reset_loop(stop_event))
    try:
        yield
    finally:
        stop_event.set()
        if reset_task is not None:
            reset_task.cancel()
            try:
                await reset_task
            except asyncio.CancelledError:
                pass
        if _http_client is not None:
            await _http_client.aclose()
            _http_client = None


app = FastAPI(
    title="Multi-Account Gemini API Auto-Switcher Gateway",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def ensure_serverless_ready(request: Request, call_next: Any) -> Response:
    """Ensure DB schema is initialized and run throttled Pacific Time RPD reset check."""
    if request.url.path != "/health":
        database.ensure_db_initialized()
        try:
            database.maybe_reset_daily_rpd()
        except Exception:
            pass
    return await call_next(request)


# ----------------------------------------------------------------------
# Session Authentication Helpers
# ----------------------------------------------------------------------


def _is_https_request(request: Request) -> bool:
    """Detect HTTPS both directly and behind reverse proxies."""
    if request.url.scheme == "https":
        return True
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    return forwarded_proto.split(",")[0].strip().lower() == "https"


def _sign_session_token() -> str:
    secret = (database.get_setting("session_secret") or "").encode("utf-8")
    payload = json.dumps({"iat": int(time.time()), "exp": int(time.time()) + SESSION_TTL_SECONDS}).encode("utf-8")
    b64_payload = base64.urlsafe_b64encode(payload).decode("utf-8").rstrip("=")
    sig = hmac.new(secret, b64_payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{b64_payload}.{sig}"


def _verify_session_token(token: str | None) -> bool:
    if not token or "." not in token:
        return False
    secret_str = database.get_setting("session_secret")
    if not secret_str:
        return False
    try:
        b64_payload, sig = token.split(".", 1)
        expected_sig = hmac.new(
            secret_str.encode("utf-8"), b64_payload.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return False
        padded = b64_payload + "=" * (-len(b64_payload) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8"))
        return int(data.get("exp", 0)) > int(time.time())
    except Exception:
        return False


def require_admin(request: Request) -> None:
    """FastAPI dependency enforcing valid admin session cookie on /api/admin/* endpoints."""
    if database.is_demo_mode():
        return
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not _verify_session_token(token):
        raise HTTPException(status_code=401, detail="Admin authentication required.")


# ----------------------------------------------------------------------
# Request Schemas
# ----------------------------------------------------------------------


class LoginPayload(BaseModel):
    password: str


class ChangePasswordPayload(BaseModel):
    current_password: str
    new_password: str = Field(min_length=4)


class VerifyAddKeyPayload(BaseModel):
    label: str = Field(min_length=1, max_length=100)
    api_key: str = Field(min_length=10, max_length=500)


class ModelUpsertPayload(BaseModel):
    model_id: str = Field(min_length=1, max_length=120)
    display_name: str = Field(min_length=1, max_length=150)
    rpm_limit: int = Field(ge=1, le=100000)
    rpd_limit: int = Field(ge=1, le=10000000)
    tpm_limit: int = Field(default=250000, ge=1000, le=100000000)
    khmer_recommendation: str = Field(default="")
    category: str = Field(default="general")
    is_active: bool = True


class ModelUpdatePayload(BaseModel):
    display_name: str = Field(min_length=1, max_length=150)
    rpm_limit: int = Field(ge=1, le=100000)
    rpd_limit: int = Field(ge=1, le=10000000)
    tpm_limit: int = Field(default=250000, ge=1000, le=100000000)
    khmer_recommendation: str = Field(default="")
    category: str = Field(default="general")
    is_active: bool = True


class VirtualKeyCreatePayload(BaseModel):
    project_name: str = Field(min_length=1, max_length=100)


class SettingsUpdatePayload(BaseModel):
    routing_strategy: str = Field(pattern="^(round_robin|least_used|fill_first)$")
    cooldown_seconds: int = Field(ge=1, le=3600)
    max_retries: int = Field(ge=1, le=50)


class DemoSimulatePayload(BaseModel):
    scenario: str = Field(default="ok", pattern="^(ok|failover_429|burst|quarantine_401|reset)$")
    model: str = Field(default="gemini-2.5-flash", min_length=1, max_length=120)
    protocol: str = Field(default="OpenAI", pattern="^(OpenAI|Gemini)$")


# ----------------------------------------------------------------------
# Health & Static Dashboard
# ----------------------------------------------------------------------


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "pacific_date": database.pacific_today_str()}


@app.get("/")
async def serve_dashboard() -> FileResponse:
    """Serve the single-page monitoring & management dashboard."""
    return FileResponse(INDEX_HTML_PATH)


# ----------------------------------------------------------------------
# Admin Authentication Endpoints
# ----------------------------------------------------------------------


@app.get("/api/admin/auth/status")
async def auth_status(request: Request) -> dict[str, bool]:
    """Check whether the caller holds a valid admin session cookie."""
    if database.is_demo_mode():
        return {"authenticated": True, "demo_mode": True}
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return {"authenticated": _verify_session_token(token), "demo_mode": False}


@app.post("/api/admin/auth/login")
async def auth_login(payload: LoginPayload, request: Request, response: Response) -> dict[str, bool]:
    """Verify admin password and issue signed HttpOnly session cookie."""
    stored_hash = database.get_setting("admin_password_hash") or ""
    if not database.verify_password(payload.password, stored_hash):
        raise HTTPException(status_code=401, detail="Invalid admin password.")
    token = _sign_session_token()
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
        max_age=SESSION_TTL_SECONDS,
    )
    return {"authenticated": True}


@app.post("/api/admin/auth/logout")
async def auth_logout(response: Response) -> dict[str, bool]:
    """Clear the admin session cookie."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"authenticated": False}


@app.post("/api/admin/auth/password", dependencies=[Depends(require_admin)])
async def auth_change_password(
    payload: ChangePasswordPayload, request: Request, response: Response
) -> dict[str, Any]:
    """Change the admin dashboard password from the UI."""
    if database.is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail="Password changes are disabled in Portfolio Playground mode.",
        )
    stored_hash = database.get_setting("admin_password_hash") or ""
    if not database.verify_password(payload.current_password, stored_hash):
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    database.set_setting("admin_password_hash", database.hash_password(payload.new_password))
    token = _sign_session_token()
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
        max_age=SESSION_TTL_SECONDS,
    )
    return {"ok": True, "message": "Password updated successfully."}


# ----------------------------------------------------------------------
# Admin Dashboard Stats & Key Vault
# ----------------------------------------------------------------------


@app.get("/api/admin/stats", dependencies=[Depends(require_admin)])
async def admin_stats() -> dict[str, Any]:
    """Return real-time KPIs, 10s interval chart series, keys, models, virtual keys, and logs."""
    return database.get_dashboard_stats()


@app.post("/api/admin/keys/verify-and-add", dependencies=[Depends(require_admin)])
async def admin_verify_and_add_key(payload: VerifyAddKeyPayload) -> dict[str, Any]:
    """Check for duplicates, validate key against Google /v1beta/models, encrypt, and store."""
    raw_key = payload.api_key.strip()
    label = payload.label.strip()

    # Duplicate check before external validation call
    key_hash = database.hash_api_key(raw_key)
    for existing in database.list_api_keys_raw():
        if existing["key_hash"] == key_hash:
            raise HTTPException(
                status_code=409,
                detail=f"Duplicate API key: already registered as '{existing['label']}'.",
            )

    if database.is_demo_mode():
        try:
            saved = database.add_api_key(label=label, raw_key=raw_key)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        models_found = len(database.list_models_catalog(active_only=True))
        return {"ok": True, "key": saved, "models_found": models_found}

    # Verify live against Google Gemini /v1beta/models
    verify_url = f"{get_gemini_base_url()}/v1beta/models"
    client = get_http_client()
    try:
        resp = await client.get(
            verify_url,
            headers={"x-goog-api-key": raw_key},
            timeout=15.0,
        )
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to contact Google Gemini API for verification: {exc}",
        ) from exc

    if resp.status_code != 200:
        err_msg = f"HTTP {resp.status_code}"
        try:
            err_json = resp.json()
            err_msg = err_json.get("error", {}).get("message", err_msg)
        except Exception:
            pass
        raise HTTPException(
            status_code=400,
            detail=f"API Key verification failed: {err_msg}",
        )

    models_found = 0
    try:
        models_found = len(resp.json().get("models", []))
    except Exception:
        pass

    try:
        saved = database.add_api_key(label=label, raw_key=raw_key)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return {"ok": True, "key": saved, "models_found": models_found}


@app.post("/api/admin/keys/{key_id}/toggle", dependencies=[Depends(require_admin)])
async def admin_toggle_key(key_id: int) -> dict[str, Any]:
    """Enable/disable a key or recover a quarantined key back to active."""
    updated = database.toggle_api_key_status(key_id)
    if updated is None:
        raise HTTPException(status_code=404, detail="API key not found.")
    if updated["status"] == "active":
        router_engine.clear_cooldowns_for_key(key_id)
    return {"ok": True, "key": updated}


@app.post("/api/admin/keys/{key_id}/reset-cooldown", dependencies=[Depends(require_admin)])
async def admin_reset_key_cooldown(key_id: int) -> dict[str, Any]:
    """Immediately clear all model-specific cooldowns for a key."""
    cleared = router_engine.clear_cooldowns_for_key(key_id)
    return {"ok": True, "cleared": cleared}


@app.delete("/api/admin/keys/{key_id}", dependencies=[Depends(require_admin)])
async def admin_delete_key(key_id: int) -> dict[str, Any]:
    """Delete an API key from the vault."""
    router_engine.clear_cooldowns_for_key(key_id)
    deleted = database.delete_api_key(key_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="API key not found.")
    return {"ok": True}


# ----------------------------------------------------------------------
# Admin Model Catalog & Google Sync
# ----------------------------------------------------------------------


@app.post("/api/admin/models/sync", dependencies=[Depends(require_admin)])
async def admin_sync_models() -> dict[str, Any]:
    """Dynamically fetch available generateContent models from Google API."""
    if database.is_demo_mode():
        existing_ids = {m["model_id"] for m in database.list_models_catalog(active_only=False)}
        extra_models = [
            (
                "gemini-2.5-flash-preview",
                "Gemini 2.5 Flash Preview",
                10,
                250,
                250_000,
                "ម៉ូដែលសាកល្បងថ្មីពី Google AI (Simulated Playground Sync)៖ សាកសមសម្រាប់សាកល្បងមុខងារថ្មីៗ។",
                "balanced",
            ),
            (
                "gemini-2.0-flash-lite",
                "Gemini 2.0 Flash-Lite",
                30,
                1500,
                1_000_000,
                "ល្បឿនលឿនបំផុត (Simulated Playground Sync)៖ សាកសមសម្រាប់ Webhook និង Automation បរិមាណច្រើន។",
                "high-throughput",
            ),
        ]
        added = 0
        for mid, dname, rpm, rpd, tpm, note, cat in extra_models:
            if mid not in existing_ids:
                database.upsert_model(mid, dname, rpm, rpd, tpm, note, cat, is_active=1)
                added += 1
        models = database.list_models_catalog(active_only=False)
        return {"ok": True, "synced_count": len(models), "added_count": added, "models": models}

    keys = database.list_api_keys_raw()
    active_key_row = next((k for k in keys if k["status"] == "active"), None)
    if active_key_row is None:
        raise HTTPException(
            status_code=400,
            detail="Add at least one active Gemini API key first to sync models from Google.",
        )

    raw_key = database.get_decrypted_key(int(active_key_row["id"]))
    if not raw_key:
        raise HTTPException(status_code=500, detail="Unable to decrypt key for model sync.")

    sync_url = f"{get_gemini_base_url()}/v1beta/models?pageSize=100"
    client = get_http_client()
    try:
        resp = await client.get(sync_url, headers={"x-goog-api-key": raw_key}, timeout=20.0)
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"Google API unreachable: {exc}") from exc

    if resp.status_code != 200:
        raise HTTPException(
            status_code=resp.status_code,
            detail=f"Google /v1beta/models returned HTTP {resp.status_code}.",
        )

    payload = resp.json()
    remote_models = payload.get("models", [])
    existing_map = {m["model_id"]: m for m in database.list_models_catalog(active_only=False)}
    synced_count = 0
    added_count = 0

    for item in remote_models:
        methods = item.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        model_id = normalize_model_id(str(item.get("name", "")))
        if not model_id:
            continue

        display_name = str(item.get("displayName") or model_id)
        existing = existing_map.get(model_id)
        if existing:
            # Preserve custom limits and Khmer notes while refreshing display_name if needed
            database.upsert_model(
                model_id=model_id,
                display_name=existing["display_name"] or display_name,
                rpm_limit=int(existing["rpm_limit"]),
                rpd_limit=int(existing["rpd_limit"]),
                tpm_limit=int(existing["tpm_limit"]),
                khmer_recommendation=existing["khmer_recommendation"],
                category=existing["category"],
                is_active=int(existing["is_active"]),
            )
        else:
            # Infer sensible category for newly synced Google models
            lower = model_id.lower()
            if "lite" in lower:
                rpm, rpd, tpm, cat = 15, 1000, 250_000, "high-throughput"
                note = "ម៉ូដែលល្បឿនលឿន និងសន្សំសំចៃកូតា៖ សាកសមសម្រាប់ការងារបរិមាណច្រើន និង Automation។"
            elif "pro" in lower:
                rpm, rpd, tpm, cat = 5, 100, 250_000, "reasoning"
                note = "ម៉ូដែលកម្រិតខ្ពស់៖ សាកសមសម្រាប់ការវិភាគស៊ីជម្រៅ សរសេរកូដ និង Reasoning ស្មុគស្មាញ។"
            else:
                rpm, rpd, tpm, cat = 10, 250, 250_000, "balanced"
                note = "ម៉ូដែលថ្មីពី Google AI៖ សាកសមសម្រាប់ Chatbot, JSON Output និងការងារទូទៅ។"

            database.upsert_model(
                model_id=model_id,
                display_name=display_name,
                rpm_limit=rpm,
                rpd_limit=rpd,
                tpm_limit=tpm,
                khmer_recommendation=note,
                category=cat,
                is_active=1,
            )
            added_count += 1
        synced_count += 1

    return {
        "ok": True,
        "synced_count": synced_count,
        "added_count": added_count,
        "models": database.list_models_catalog(active_only=False),
    }


@app.post("/api/admin/models", dependencies=[Depends(require_admin)])
async def admin_upsert_model(payload: ModelUpsertPayload) -> dict[str, Any]:
    """Create or update a model entry in the catalog."""
    model = database.upsert_model(
        model_id=payload.model_id,
        display_name=payload.display_name,
        rpm_limit=payload.rpm_limit,
        rpd_limit=payload.rpd_limit,
        tpm_limit=payload.tpm_limit,
        khmer_recommendation=payload.khmer_recommendation,
        category=payload.category,
        is_active=1 if payload.is_active else 0,
    )
    return {"ok": True, "model": model}


@app.put("/api/admin/models/{model_id:path}", dependencies=[Depends(require_admin)])
async def admin_update_model(model_id: str, payload: ModelUpdatePayload) -> dict[str, Any]:
    """Update quotas, active status, and Khmer usage notes for an existing model."""
    model = database.upsert_model(
        model_id=model_id,
        display_name=payload.display_name,
        rpm_limit=payload.rpm_limit,
        rpd_limit=payload.rpd_limit,
        tpm_limit=payload.tpm_limit,
        khmer_recommendation=payload.khmer_recommendation,
        category=payload.category,
        is_active=1 if payload.is_active else 0,
    )
    return {"ok": True, "model": model}


@app.delete("/api/admin/models/{model_id:path}", dependencies=[Depends(require_admin)])
async def admin_delete_model(model_id: str) -> dict[str, Any]:
    """Delete a model from the catalog."""
    deleted = database.delete_model(model_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Model not found.")
    return {"ok": True}


# ----------------------------------------------------------------------
# Admin Virtual Project Keys & Gateway Settings
# ----------------------------------------------------------------------


@app.post("/api/admin/virtual-keys", dependencies=[Depends(require_admin)])
async def admin_create_virtual_key(payload: VirtualKeyCreatePayload) -> dict[str, Any]:
    """Create a new sk-gw-... virtual key for a project or workflow."""
    try:
        vk = database.create_virtual_key(payload.project_name)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "virtual_key": vk}


@app.post("/api/admin/virtual-keys/{vk_id}/toggle", dependencies=[Depends(require_admin)])
async def admin_toggle_virtual_key(vk_id: int) -> dict[str, Any]:
    """Enable or disable a virtual project key."""
    vk = database.toggle_virtual_key(vk_id)
    if vk is None:
        raise HTTPException(status_code=404, detail="Virtual key not found.")
    return {"ok": True, "virtual_key": vk}


@app.delete("/api/admin/virtual-keys/{vk_id}", dependencies=[Depends(require_admin)])
async def admin_delete_virtual_key(vk_id: int) -> dict[str, Any]:
    """Revoke and delete a virtual project key."""
    deleted = database.delete_virtual_key(vk_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Virtual key not found.")
    return {"ok": True}


@app.put("/api/admin/settings", dependencies=[Depends(require_admin)])
async def admin_update_settings(payload: SettingsUpdatePayload) -> dict[str, Any]:
    """Update configurable gateway routing strategy, cooldown seconds, and max retries."""
    database.set_setting("routing_strategy", payload.routing_strategy)
    database.set_setting("cooldown_seconds", str(payload.cooldown_seconds))
    database.set_setting("max_retries", str(payload.max_retries))
    return {"ok": True, "settings": database.get_gateway_settings()}


# ----------------------------------------------------------------------
# Admin Encrypted Backup & Restore
# ----------------------------------------------------------------------


@app.get("/api/admin/backup/export", dependencies=[Depends(require_admin)])
async def admin_export_backup(passphrase: str | None = Query(default=None)) -> JSONResponse:
    """Export all keys (Fernet-encrypted), virtual keys, models catalog, and settings."""
    data = database.export_backup(passphrase=passphrase)
    filename = f"gemini-gateway-backup-{database.pacific_today_str()}.json"
    return JSONResponse(
        content=data,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/admin/backup/import", dependencies=[Depends(require_admin)])
async def admin_import_backup(
    request: Request, passphrase: str | None = Query(default=None)
) -> dict[str, Any]:
    """Restore keys, virtual keys, models catalog, and settings from an exported backup JSON."""
    try:
        raw_body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

    if not isinstance(raw_body, dict):
        raise HTTPException(status_code=400, detail="Backup payload must be a JSON object.")

    backup_obj = (
        raw_body["backup"]
        if "backup" in raw_body and isinstance(raw_body.get("backup"), dict)
        else raw_body
    )
    effective_passphrase = passphrase or raw_body.get("passphrase")

    try:
        counts = database.import_backup(backup_obj, passphrase=effective_passphrase)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    router_engine.load_cooldowns_from_db()
    return {"ok": True, "restored": counts}


# ----------------------------------------------------------------------
# Portfolio Playground Simulation Endpoint (DEMO_MODE only)
# ----------------------------------------------------------------------


def _run_demo_step(scenario: str, model_id: str, protocol: str) -> dict[str, Any]:
    norm_model = normalize_model_id(model_id)
    settings = database.get_gateway_settings()
    strategy = settings["routing_strategy"]
    cooldown_s = max(1, int(settings["cooldown_seconds"]))
    vkeys = database.list_virtual_keys()
    vk = random.choice([v for v in vkeys if v["is_active"]] or vkeys) if vkeys else None
    vk_name = vk["project_name"] if vk else "playground-demo"
    if vk:
        database.record_virtual_key_usage(int(vk["id"]))

    if scenario == "ok":
        key_row = router_engine.select_next_key(norm_model, strategy, set())
        if key_row is None:
            database.log_request(
                vk_name, protocol, "None", None, norm_model, 503, 18, "No eligible active keys available"
            )
            return {"status_code": 503, "trace": "No eligible active keys available"}
        kid, lbl = int(key_row["id"]), str(key_row["label"])
        database.record_key_success(kid)
        trace = f"{lbl} (200 OK)"
        database.log_request(
            vk_name, protocol, lbl, kid, norm_model, 200, random.randint(160, 380), trace
        )
        return {"status_code": 200, "trace": trace}

    if scenario == "failover_429":
        k1 = router_engine.select_next_key(norm_model, strategy, set())
        if k1 is None:
            database.log_request(
                vk_name, protocol, "None", None, norm_model, 503, 18, "No eligible active keys available"
            )
            return {"status_code": 503, "trace": "No eligible active keys available"}
        id1, lbl1 = int(k1["id"]), str(k1["label"])
        router_engine.mark_model_cooldown(id1, norm_model, cooldown_s, "HTTP 429 (Simulated)")
        database.record_key_rate_limit(id1, "HTTP 429: Simulated quota limit hit")
        database.increment_auto_switches(1)

        k2 = router_engine.select_next_key(norm_model, strategy, {id1})
        if k2 is None:
            trace = f"{lbl1} (429 → Cooldown {cooldown_s}s) → No backup key available"
            database.log_request(vk_name, protocol, lbl1, id1, norm_model, 429, 210, trace, auto_switches=1)
            return {"status_code": 429, "trace": trace}
        id2, lbl2 = int(k2["id"]), str(k2["label"])
        database.record_key_success(id2)
        trace = f"{lbl1} (429 → Cooldown {cooldown_s}s) → {lbl2} (200 OK)"
        database.log_request(
            vk_name, protocol, lbl2, id2, norm_model, 200, random.randint(310, 560), trace, auto_switches=1
        )
        return {"status_code": 200, "trace": trace}

    # quarantine_401
    k1 = router_engine.select_next_key(norm_model, strategy, set())
    if k1 is None:
        return {"status_code": 503, "trace": "No eligible active keys available"}
    id1, lbl1 = int(k1["id"]), str(k1["label"])
    database.quarantine_key(id1, "HTTP 401: Simulated invalid API key")
    database.increment_auto_switches(1)
    k2 = router_engine.select_next_key(norm_model, strategy, {id1})
    if k2 is None:
        trace = f"{lbl1} (401 → Quarantined) → No backup key available"
        database.log_request(vk_name, protocol, lbl1, id1, norm_model, 401, 180, trace, auto_switches=1)
        return {"status_code": 401, "trace": trace}
    id2, lbl2 = int(k2["id"]), str(k2["label"])
    database.record_key_success(id2)
    trace = f"{lbl1} (401 → Quarantined) → {lbl2} (200 OK)"
    database.log_request(
        vk_name, protocol, lbl2, id2, norm_model, 200, random.randint(290, 510), trace, auto_switches=1
    )
    return {"status_code": 200, "trace": trace}


@app.post("/api/admin/demo/simulate")
async def demo_simulate(payload: DemoSimulatePayload) -> dict[str, Any]:
    """Run interactive simulations when DEMO_MODE=true (disabled in production)."""
    if not database.is_demo_mode():
        raise HTTPException(status_code=404, detail="Not found")

    if payload.scenario == "reset":
        database.reset_demo_db()
        router_engine.load_cooldowns_from_db()
        return {"ok": True, "message": "Playground sandbox reset to initial state."}

    if payload.scenario == "burst":
        results = []
        for idx in range(5):
            step_scenario = "failover_429" if idx == 2 else "ok"
            proto = "OpenAI" if idx % 2 == 0 else "Gemini"
            results.append(_run_demo_step(step_scenario, payload.model, proto))
        ok_count = sum(1 for r in results if r["status_code"] == 200)
        return {
            "ok": True,
            "message": f"Burst ×5 complete ({ok_count}/5 returned 200 OK, including 1 simulated 429 failover).",
            "results": results,
        }

    result = _run_demo_step(payload.scenario, payload.model, payload.protocol)
    return {"ok": True, "message": result["trace"], "result": result}


# Mount OpenAI & Gemini Native API gateway routes
app.include_router(create_gateway_router(router_engine, get_http_client))
