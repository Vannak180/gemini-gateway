"""Smart multi-key routing engine, model-specific cooldowns, and failover loop."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx

from app import database

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"


def get_gemini_base_url() -> str:
    """Return configurable Gemini upstream base URL."""
    return os.environ.get("GEMINI_API_BASE_URL", DEFAULT_GEMINI_BASE_URL).rstrip("/")


def normalize_model_id(model_id: str) -> str:
    """Normalize model names by stripping optional 'models/' prefix."""
    return model_id.strip().removeprefix("models/")


@dataclass
class UpstreamResult:
    """Container for a completed non-streaming upstream call."""

    status_code: int
    body: bytes
    content_type: str
    account_label: str
    key_id: int | None
    latency_ms: int
    failover_trace: str
    auto_switches: int


@dataclass
class UpstreamStreamSession:
    """Container for an opened streaming upstream response ready to relay."""

    response: httpx.Response | None
    error_status: int | None
    error_body: bytes
    error_content_type: str
    account_label: str
    key_id: int | None
    start_perf: float
    failover_trace: list[str]
    auto_switches: int


class _MockStreamResponse:
    """Simulated upstream Gemini streaming response for Portfolio Playground mode."""

    status_code = 200

    def __init__(self, text: str, use_sse: bool = True) -> None:
        self._text = text
        self._use_sse = use_sse

    def _build_chunks(self) -> list[dict[str, Any]]:
        words = self._text.split(" ")
        chunks: list[dict[str, Any]] = []
        step = max(1, (len(words) + 2) // 3)
        for i in range(0, len(words), step):
            piece = " ".join(words[i : i + step])
            if i + step < len(words):
                piece += " "
            is_last = i + step >= len(words)
            cand: dict[str, Any] = {"content": {"parts": [{"text": piece}], "role": "model"}}
            if is_last:
                cand["finishReason"] = "STOP"
            chunk: dict[str, Any] = {"candidates": [cand]}
            if is_last:
                chunk["usageMetadata"] = {
                    "promptTokenCount": 14,
                    "candidatesTokenCount": max(8, len(words)),
                    "totalTokenCount": 14 + max(8, len(words)),
                }
            chunks.append(chunk)
        return chunks

    async def aiter_lines(self) -> AsyncIterator[str]:
        for chunk in self._build_chunks():
            await asyncio.sleep(0.05)
            yield f"data: {json.dumps(chunk)}"

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for chunk in self._build_chunks():
            await asyncio.sleep(0.05)
            if self._use_sse:
                yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
            else:
                yield (json.dumps(chunk) + "\n").encode("utf-8")

    async def aclose(self) -> None:
        return None


class RouterEngine:
    """Thread-safe key selection, (key_id, model_id) cooldown tracker, and retry loop."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cooldowns: dict[tuple[int, str], float] = {}
        self._rr_last_key_id: int = 0
        self._last_cooldown_sync: float = 0.0

    def load_cooldowns_from_db(self) -> None:
        """Warm in-memory cooldown cache from persistent SQLite state."""
        active = database.load_active_cooldowns()
        with self._lock:
            self._cooldowns = active

    def mark_model_cooldown(
        self, key_id: int, model_id: str, duration_seconds: int, reason: str = "429"
    ) -> None:
        """Place only (key_id, model_id) into cooldown without blocking other models."""
        norm_model = normalize_model_id(model_id)
        until = time.time() + max(1, int(duration_seconds))
        with self._lock:
            self._cooldowns[(key_id, norm_model)] = until
        database.set_model_cooldown(key_id, norm_model, until, reason)

    def clear_cooldowns_for_key(self, key_id: int) -> int:
        """Clear all model-specific cooldowns for a key in memory and DB."""
        with self._lock:
            to_delete = [pair for pair in self._cooldowns if pair[0] == key_id]
            for pair in to_delete:
                del self._cooldowns[pair]
        return database.clear_key_cooldowns(key_id)

    def is_in_cooldown(self, key_id: int, model_id: str, now: float | None = None) -> bool:
        """Return True if (key_id, model_id) is currently in active cooldown."""
        norm_model = normalize_model_id(model_id)
        ts = now if now is not None else time.time()
        with self._lock:
            until = self._cooldowns.get((key_id, norm_model))
            if until is None:
                return False
            if until <= ts:
                del self._cooldowns[(key_id, norm_model)]
                return False
            return True

    def select_next_key(
        self,
        model_id: str,
        strategy: str,
        excluded_ids: set[int],
    ) -> dict[str, Any] | None:
        """Pick the next eligible active API key according to the configured strategy."""
        norm_model = normalize_model_id(model_id)
        all_keys = database.list_api_keys_raw()
        model_info = database.get_model_info(norm_model)
        rpd_limit = int(model_info["rpd_limit"]) if model_info else 100_000
        now = time.time()

        if database.is_postgres() and (now - self._last_cooldown_sync) >= 2.0:
            active = database.load_active_cooldowns()
            with self._lock:
                self._cooldowns = active
                self._last_cooldown_sync = now

        eligible: list[dict[str, Any]] = []
        for k in all_keys:
            if k["status"] != "active":
                continue
            if k["id"] in excluded_ids:
                continue
            if self.is_in_cooldown(k["id"], norm_model, now=now):
                continue
            eligible.append(k)

        if not eligible:
            return None

        below_rpd = [k for k in eligible if int(k["today_requests"]) < rpd_limit]
        pool = below_rpd if below_rpd else eligible

        if strategy == "least_used":
            pool.sort(key=lambda k: (int(k["today_requests"]), int(k["total_requests"]), int(k["id"])))
            return pool[0]

        if strategy == "fill_first":
            pool.sort(key=lambda k: int(k["id"]))
            return pool[0]

        # Default: round_robin (cursor-based across sorted IDs for fairness during cooldowns)
        pool.sort(key=lambda k: int(k["id"]))
        with self._lock:
            chosen = next((k for k in pool if int(k["id"]) > self._rr_last_key_id), pool[0])
            self._rr_last_key_id = int(chosen["id"])
            return chosen

    def _build_upstream_url(self, model_id: str, action: str, stream: bool) -> str:
        """Build the Google Gemini REST API endpoint URL."""
        norm_model = normalize_model_id(model_id)
        base = get_gemini_base_url()
        url = f"{base}/v1beta/models/{norm_model}:{action}"
        if stream:
            url += "?alt=sse"
        return url

    @staticmethod
    def _extract_error_snippet(body: bytes) -> str:
        text = body.decode("utf-8", errors="replace").strip()
        return text[:300] if text else "Upstream error"

    async def execute_with_failover(
        self,
        client: httpx.AsyncClient,
        model_id: str,
        action: str,
        payload: dict[str, Any],
        protocol: str,
        virtual_key_name: str,
    ) -> UpstreamResult:
        """Execute a non-streaming Gemini request with smart error classification and failover."""
        norm_model = normalize_model_id(model_id)
        settings = database.get_gateway_settings()
        strategy = settings["routing_strategy"]
        cooldown_seconds = max(1, int(settings["cooldown_seconds"]))
        max_retries = max(1, int(settings["max_retries"]))

        url = self._build_upstream_url(norm_model, action, stream=False)
        start_perf = time.perf_counter()
        tried_ids: set[int] = set()
        trace: list[str] = []
        auto_switches = 0
        last_status = 503
        last_body = (
            b'{"error":{"code":503,"message":"No active Gemini API keys available in pool.","status":"UNAVAILABLE"}}'
        )
        last_ct = "application/json"
        last_label = "None"
        last_key_id: int | None = None

        if database.is_demo_mode():
            key_row = self.select_next_key(norm_model, strategy, tried_ids)
            if key_row is None:
                latency_ms = int((time.perf_counter() - start_perf) * 1000)
                trace_str = "No eligible active keys available"
                database.log_request(
                    virtual_key_name=virtual_key_name,
                    protocol=protocol,
                    account_label="None",
                    key_id=None,
                    model=norm_model,
                    status_code=503,
                    latency_ms=latency_ms,
                    failover_trace=trace_str,
                    is_stream=False,
                    auto_switches=0,
                )
                return UpstreamResult(
                    status_code=503,
                    body=last_body,
                    content_type=last_ct,
                    account_label="None",
                    key_id=None,
                    latency_ms=latency_ms,
                    failover_trace=trace_str,
                    auto_switches=0,
                )
            key_id = int(key_row["id"])
            label = str(key_row["label"])
            database.record_key_success(key_id)
            trace_str = f"{label} (200 OK • Simulated)"
            modalities = [
                str(m).upper()
                for m in ((payload.get("generationConfig") or {}).get("responseModalities") or [])
            ]
            if "AUDIO" in modalities:
                # 0.25s of silent 24kHz 16-bit mono PCM for simulated TTS playground calls
                pcm_b64 = base64.b64encode(b"\x00\x00" * 6000).decode("ascii")
                mock_json: dict[str, Any] = {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "inlineData": {
                                            "mimeType": "audio/L16;codec=pcm;rate=24000",
                                            "data": pcm_b64,
                                        }
                                    }
                                ],
                                "role": "model",
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 8,
                        "candidatesTokenCount": 12,
                        "totalTokenCount": 20,
                    },
                }
            else:
                mock_text = (
                    f"[Portfolio Playground] Simulated response routed through {label} "
                    f"for model '{norm_model}' using strategy '{strategy}'."
                )
                mock_json = {
                    "candidates": [
                        {
                            "content": {"parts": [{"text": mock_text}], "role": "model"},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 14,
                        "candidatesTokenCount": 19,
                        "totalTokenCount": 33,
                    },
                }
            latency_ms = max(145, int((time.perf_counter() - start_perf) * 1000))
            database.log_request(
                virtual_key_name=virtual_key_name,
                protocol=protocol,
                account_label=label,
                key_id=key_id,
                model=norm_model,
                status_code=200,
                latency_ms=latency_ms,
                failover_trace=trace_str,
                is_stream=False,
                auto_switches=0,
            )
            return UpstreamResult(
                status_code=200,
                body=json.dumps(mock_json).encode("utf-8"),
                content_type="application/json",
                account_label=label,
                key_id=key_id,
                latency_ms=latency_ms,
                failover_trace=trace_str,
                auto_switches=0,
            )

        for _attempt in range(max_retries):
            key_row = self.select_next_key(norm_model, strategy, tried_ids)
            if key_row is None:
                break

            key_id = int(key_row["id"])
            label = str(key_row["label"])
            tried_ids.add(key_id)
            last_label = label
            last_key_id = key_id

            raw_key = database.get_decrypted_key(key_id)
            if not raw_key:
                trace.append(f"{label} (Decrypt Error → Skip)")
                continue

            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": raw_key,
            }

            try:
                resp = await client.post(url, json=payload, headers=headers)
            except httpx.RequestError as exc:
                last_status = 503
                last_body = f'{{"error":{{"code":503,"message":"Upstream network error: {str(exc)}"}}}}'.encode(
                    "utf-8"
                )
                last_ct = "application/json"
                self.mark_model_cooldown(key_id, norm_model, min(cooldown_seconds, 15), "NetworkError")
                database.record_key_rate_limit(key_id, f"NetworkError: {exc}")
                database.increment_auto_switches(1)
                auto_switches += 1
                trace.append(f"{label} (Network Error → Failover)")
                continue

            status = resp.status_code
            body = resp.content
            ct = resp.headers.get("content-type", "application/json")
            last_status = status
            last_body = body
            last_ct = ct

            if 200 <= status < 300:
                database.record_key_success(key_id)
                trace.append(f"{label} ({status} OK)")
                latency_ms = int((time.perf_counter() - start_perf) * 1000)
                trace_str = " → ".join(trace)
                database.log_request(
                    virtual_key_name=virtual_key_name,
                    protocol=protocol,
                    account_label=label,
                    key_id=key_id,
                    model=norm_model,
                    status_code=status,
                    latency_ms=latency_ms,
                    failover_trace=trace_str,
                    is_stream=False,
                    auto_switches=auto_switches,
                )
                return UpstreamResult(
                    status_code=status,
                    body=body,
                    content_type=ct,
                    account_label=label,
                    key_id=key_id,
                    latency_ms=latency_ms,
                    failover_trace=trace_str,
                    auto_switches=auto_switches,
                )

            err_snippet = self._extract_error_snippet(body)

            if status == 400:
                # 400 Bad Request: client payload issue, do NOT rotate keys
                database.record_key_client_error(key_id, err_snippet)
                trace.append(f"{label} (400 Bad Request - No Retry)")
                latency_ms = int((time.perf_counter() - start_perf) * 1000)
                trace_str = " → ".join(trace)
                database.log_request(
                    virtual_key_name=virtual_key_name,
                    protocol=protocol,
                    account_label=label,
                    key_id=key_id,
                    model=norm_model,
                    status_code=400,
                    latency_ms=latency_ms,
                    failover_trace=trace_str,
                    is_stream=False,
                    auto_switches=auto_switches,
                )
                return UpstreamResult(
                    status_code=400,
                    body=body,
                    content_type=ct,
                    account_label=label,
                    key_id=key_id,
                    latency_ms=latency_ms,
                    failover_trace=trace_str,
                    auto_switches=auto_switches,
                )

            if status in (401, 403):
                # 401/403: quarantine dead/unauthorized key and failover immediately
                database.quarantine_key(key_id, f"HTTP {status}: {err_snippet}")
                database.increment_auto_switches(1)
                auto_switches += 1
                trace.append(f"{label} ({status} → Quarantined)")
                continue

            if status in (429, 503):
                # 429/503: model-specific cooldown and immediate key rotation
                self.mark_model_cooldown(key_id, norm_model, cooldown_seconds, f"HTTP {status}")
                database.record_key_rate_limit(key_id, f"HTTP {status}: {err_snippet}")
                database.increment_auto_switches(1)
                auto_switches += 1
                trace.append(f"{label} ({status} → Cooldown {cooldown_seconds}s)")
                continue

            # Other unexpected 4xx/5xx upstream status
            if 500 <= status < 600:
                database.record_key_rate_limit(key_id, f"HTTP {status}: {err_snippet}")
                database.increment_auto_switches(1)
                auto_switches += 1
                trace.append(f"{label} ({status} → Failover)")
                continue

            # Non-400 4xx (e.g. 404 model not found): return immediately without rotating
            database.record_key_client_error(key_id, err_snippet)
            trace.append(f"{label} ({status} - No Retry)")
            break

        if not trace:
            trace.append("No eligible active keys available")

        latency_ms = int((time.perf_counter() - start_perf) * 1000)
        trace_str = " → ".join(trace)
        database.log_request(
            virtual_key_name=virtual_key_name,
            protocol=protocol,
            account_label=last_label,
            key_id=last_key_id,
            model=norm_model,
            status_code=last_status,
            latency_ms=latency_ms,
            failover_trace=trace_str,
            is_stream=False,
            auto_switches=auto_switches,
        )
        return UpstreamResult(
            status_code=last_status,
            body=last_body,
            content_type=last_ct,
            account_label=last_label,
            key_id=last_key_id,
            latency_ms=latency_ms,
            failover_trace=trace_str,
            auto_switches=auto_switches,
        )

    async def open_stream_with_failover(
        self,
        client: httpx.AsyncClient,
        model_id: str,
        action: str,
        payload: dict[str, Any],
        use_sse: bool = True,
    ) -> UpstreamStreamSession:
        """Open a streaming Gemini connection with pre-stream error classification & failover."""
        norm_model = normalize_model_id(model_id)
        settings = database.get_gateway_settings()
        strategy = settings["routing_strategy"]
        cooldown_seconds = max(1, int(settings["cooldown_seconds"]))
        max_retries = max(1, int(settings["max_retries"]))

        url = self._build_upstream_url(norm_model, action, stream=use_sse)
        start_perf = time.perf_counter()
        tried_ids: set[int] = set()
        trace: list[str] = []
        auto_switches = 0
        last_status = 503
        last_body = (
            b'{"error":{"code":503,"message":"No active Gemini API keys available in pool.","status":"UNAVAILABLE"}}'
        )
        last_ct = "application/json"
        last_label = "None"
        last_key_id: int | None = None

        if database.is_demo_mode():
            key_row = self.select_next_key(norm_model, strategy, tried_ids)
            if key_row is None:
                return UpstreamStreamSession(
                    response=None,
                    error_status=503,
                    error_body=last_body,
                    error_content_type=last_ct,
                    account_label="None",
                    key_id=None,
                    start_perf=start_perf,
                    failover_trace=["No eligible active keys available"],
                    auto_switches=0,
                )
            key_id = int(key_row["id"])
            label = str(key_row["label"])
            mock_text = (
                f"[Portfolio Playground] Streaming response routed through {label} "
                f"for model '{norm_model}' using strategy '{strategy}'."
            )
            return UpstreamStreamSession(
                response=_MockStreamResponse(mock_text, use_sse=use_sse),  # type: ignore[arg-type]
                error_status=None,
                error_body=b"",
                error_content_type="",
                account_label=label,
                key_id=key_id,
                start_perf=start_perf,
                failover_trace=[f"{label} (200 OK • Simulated)"],
                auto_switches=0,
            )

        for _attempt in range(max_retries):
            key_row = self.select_next_key(norm_model, strategy, tried_ids)
            if key_row is None:
                break

            key_id = int(key_row["id"])
            label = str(key_row["label"])
            tried_ids.add(key_id)
            last_label = label
            last_key_id = key_id

            raw_key = database.get_decrypted_key(key_id)
            if not raw_key:
                trace.append(f"{label} (Decrypt Error → Skip)")
                continue

            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": raw_key,
            }

            req = client.build_request("POST", url, json=payload, headers=headers)
            try:
                resp = await client.send(req, stream=True)
            except httpx.RequestError as exc:
                last_status = 503
                last_body = f'{{"error":{{"code":503,"message":"Upstream network error: {str(exc)}"}}}}'.encode(
                    "utf-8"
                )
                last_ct = "application/json"
                self.mark_model_cooldown(key_id, norm_model, min(cooldown_seconds, 15), "NetworkError")
                database.record_key_rate_limit(key_id, f"NetworkError: {exc}")
                database.increment_auto_switches(1)
                auto_switches += 1
                trace.append(f"{label} (Network Error → Failover)")
                continue

            status = resp.status_code
            if 200 <= status < 300:
                trace.append(f"{label} ({status} OK)")
                return UpstreamStreamSession(
                    response=resp,
                    error_status=None,
                    error_body=b"",
                    error_content_type="",
                    account_label=label,
                    key_id=key_id,
                    start_perf=start_perf,
                    failover_trace=trace,
                    auto_switches=auto_switches,
                )

            # Non-200: consume error payload, close stream, classify
            body = await resp.aread()
            ct = resp.headers.get("content-type", "application/json")
            await resp.aclose()
            last_status = status
            last_body = body
            last_ct = ct
            err_snippet = self._extract_error_snippet(body)

            if status == 400:
                database.record_key_client_error(key_id, err_snippet)
                trace.append(f"{label} (400 Bad Request - No Retry)")
                return UpstreamStreamSession(
                    response=None,
                    error_status=400,
                    error_body=body,
                    error_content_type=ct,
                    account_label=label,
                    key_id=key_id,
                    start_perf=start_perf,
                    failover_trace=trace,
                    auto_switches=auto_switches,
                )

            if status in (401, 403):
                database.quarantine_key(key_id, f"HTTP {status}: {err_snippet}")
                database.increment_auto_switches(1)
                auto_switches += 1
                trace.append(f"{label} ({status} → Quarantined)")
                continue

            if status in (429, 503):
                self.mark_model_cooldown(key_id, norm_model, cooldown_seconds, f"HTTP {status}")
                database.record_key_rate_limit(key_id, f"HTTP {status}: {err_snippet}")
                database.increment_auto_switches(1)
                auto_switches += 1
                trace.append(f"{label} ({status} → Cooldown {cooldown_seconds}s)")
                continue

            if 500 <= status < 600:
                database.record_key_rate_limit(key_id, f"HTTP {status}: {err_snippet}")
                database.increment_auto_switches(1)
                auto_switches += 1
                trace.append(f"{label} ({status} → Failover)")
                continue

            database.record_key_client_error(key_id, err_snippet)
            trace.append(f"{label} ({status} - No Retry)")
            break

        if not trace:
            trace.append("No eligible active keys available")

        return UpstreamStreamSession(
            response=None,
            error_status=last_status,
            error_body=last_body,
            error_content_type=last_ct,
            account_label=last_label,
            key_id=last_key_id,
            start_perf=start_perf,
            failover_trace=trace,
            auto_switches=auto_switches,
        )


async def daily_pacific_reset_loop(stop_event: asyncio.Event) -> None:
    """Background task checking Pacific Time midnight rollover to reset RPD counters."""
    while not stop_event.is_set():
        try:
            database.reset_daily_rpd_if_needed(force=False)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=30.0)
        except asyncio.TimeoutError:
            continue
