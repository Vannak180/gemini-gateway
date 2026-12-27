"""Dual-protocol API adapter for OpenAI-compatible and Gemini Native REST endpoints."""

from __future__ import annotations

import base64
import io
import json
import re
import time
import uuid
import wave
from typing import Any, AsyncIterator

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from app import database
from app.router_engine import RouterEngine, normalize_model_id

DATA_URI_RE = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)
AUDIO_RATE_RE = re.compile(r"rate=(\d+)", re.IGNORECASE)
AUDIO_CHANNELS_RE = re.compile(r"channels=(\d+)", re.IGNORECASE)

DEFAULT_TTS_MODEL = "gemini-3.8-flash-lite-tts"
TTS_MODEL_FALLBACK_CHAIN = [
    "gemini-3.8-flash-lite-tts",
    "gemini-3.8-flash-tts",
    "gemini-3.1-flash-tts-preview",
]
OPENAI_TTS_MODEL_MAP = {
    "tts-1": DEFAULT_TTS_MODEL,
    "tts-1-hd": DEFAULT_TTS_MODEL,
    "gpt-4o-mini-tts": DEFAULT_TTS_MODEL,
}
OPENAI_VOICE_MAP = {
    "alloy": "Kore",
    "echo": "Charon",
    "fable": "Fenrir",
    "onyx": "Orus",
    "nova": "Aoede",
    "shimmer": "Zephyr",
    "ash": "Puck",
    "sage": "Leda",
    "coral": "Leda",
}


def pcm_to_wav(
    pcm_bytes: bytes,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw linear PCM audio bytes in a standard RIFF WAVE container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _parse_audio_mime(mime_type: str) -> tuple[int, int]:
    """Extract (sample_rate, channels) from a Gemini audio mimeType string."""
    rate_match = AUDIO_RATE_RE.search(mime_type or "")
    chan_match = AUDIO_CHANNELS_RE.search(mime_type or "")
    sample_rate = int(rate_match.group(1)) if rate_match else 24000
    channels = int(chan_match.group(1)) if chan_match else 1
    return sample_rate, channels


def _extract_gemini_audio(gemini_json: dict[str, Any]) -> tuple[bytes, str]:
    """Extract decoded audio bytes and mimeType from a Gemini generateContent JSON response."""
    candidates = gemini_json.get("candidates") or []
    for cand in candidates:
        parts = (cand.get("content") or {}).get("parts") or []
        for part in parts:
            if not isinstance(part, dict):
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                raw_b64 = inline["data"]
                mime_type = str(inline.get("mimeType") or inline.get("mime_type") or "audio/L16;codec=pcm;rate=24000")
                return base64.b64decode(raw_b64), mime_type
    raise ValueError("Gemini response did not contain an audio payload.")

FINISH_REASON_MAP = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
}


def extract_virtual_key(request: Request) -> str:
    """Extract virtual gateway key from Authorization Bearer, x-goog-api-key, or ?key=."""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    goog_key = request.headers.get("x-goog-api-key", "")
    if goog_key:
        return goog_key.strip()
    query_key = request.query_params.get("key", "")
    if query_key:
        return query_key.strip()
    return ""


def require_virtual_key(request: Request, protocol: str) -> dict[str, Any]:
    """Authenticate an incoming gateway request against active Virtual Project Keys."""
    token = extract_virtual_key(request)
    vk = database.authenticate_virtual_key(token)
    if vk is not None:
        return vk

    if protocol == "OpenAI":
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": "Invalid or missing virtual API key. Provide a valid sk-gw-... key.",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
        )
    raise HTTPException(
        status_code=401,
        detail={
            "error": {
                "code": 401,
                "message": "Invalid or missing gateway virtual API key.",
                "status": "UNAUTHENTICATED",
            }
        },
    )


def _convert_content_parts(content: Any) -> list[dict[str, Any]]:
    """Translate OpenAI string or multimodal array content into Gemini parts."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"text": content}] if content else []
    if not isinstance(content, list):
        return [{"text": str(content)}]

    parts: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            if item:
                parts.append({"text": item})
            continue
        if not isinstance(item, dict):
            continue

        item_type = item.get("type", "")
        if item_type in ("text", "input_text"):
            text_val = item.get("text", "")
            if text_val:
                parts.append({"text": text_val})
        elif item_type == "image_url":
            img_obj = item.get("image_url", {})
            url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj)
            match = DATA_URI_RE.match(url.strip())
            if match:
                mime_type, b64_data = match.group(1), match.group(2)
                parts.append({"inlineData": {"mimeType": mime_type, "data": b64_data}})
            elif url:
                parts.append({"fileData": {"mimeType": "image/jpeg", "fileUri": url}})
    return parts


def translate_openai_to_gemini(body: dict[str, Any]) -> dict[str, Any]:
    """Translate an OpenAI /v1/chat/completions payload to a Gemini generateContent payload."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty array.")

    system_texts: list[str] = []
    contents: list[dict[str, Any]] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).lower()
        raw_content = msg.get("content")

        if role in ("system", "developer"):
            if isinstance(raw_content, str) and raw_content.strip():
                system_texts.append(raw_content)
            elif isinstance(raw_content, list):
                for part in raw_content:
                    if isinstance(part, dict) and part.get("text"):
                        system_texts.append(str(part["text"]))
            continue

        gemini_role = "model" if role == "assistant" else "user"
        parts = _convert_content_parts(raw_content)
        if not parts:
            parts = [{"text": ""}]

        # Merge consecutive turns with the same role for strict Gemini alternation
        if contents and contents[-1]["role"] == gemini_role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": gemini_role, "parts": parts})

    if not contents:
        contents = [{"role": "user", "parts": [{"text": ""}]}]

    payload: dict[str, Any] = {"contents": contents}
    if system_texts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}

    gen_config: dict[str, Any] = {}
    if body.get("temperature") is not None:
        gen_config["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        gen_config["topP"] = body["top_p"]

    max_tokens = body.get("max_tokens")
    if max_tokens is None:
        max_tokens = body.get("max_completion_tokens")
    if max_tokens is not None:
        gen_config["maxOutputTokens"] = int(max_tokens)

    stop = body.get("stop")
    if isinstance(stop, str) and stop:
        gen_config["stopSequences"] = [stop]
    elif isinstance(stop, list) and stop:
        gen_config["stopSequences"] = [str(s) for s in stop if s is not None]

    if body.get("seed") is not None:
        gen_config["seed"] = int(body["seed"])

    response_format = body.get("response_format")
    if isinstance(response_format, dict):
        rf_type = response_format.get("type")
        if rf_type == "json_object":
            gen_config["responseMimeType"] = "application/json"
        elif rf_type == "json_schema":
            gen_config["responseMimeType"] = "application/json"
            json_schema = response_format.get("json_schema") or {}
            if isinstance(json_schema, dict) and "schema" in json_schema:
                gen_config["responseSchema"] = json_schema["schema"]

    if gen_config:
        payload["generationConfig"] = gen_config

    return payload


def _extract_candidate_text(candidate: dict[str, Any]) -> str:
    """Extract non-thought assistant text from a Gemini candidate."""
    content = candidate.get("content") or {}
    parts = content.get("parts") or []
    texts: list[str] = []
    for part in parts:
        if isinstance(part, dict) and "text" in part and not part.get("thought"):
            texts.append(str(part["text"]))
    return "".join(texts)


def _map_finish_reason(raw_reason: str | None) -> str | None:
    if not raw_reason:
        return None
    return FINISH_REASON_MAP.get(raw_reason, "stop")


def translate_gemini_to_openai(gemini_json: dict[str, Any], model_id: str) -> dict[str, Any]:
    """Translate a Gemini generateContent JSON response to OpenAI chat.completion format."""
    candidates = gemini_json.get("candidates") or []
    choices: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        text = _extract_candidate_text(cand)
        finish_reason = _map_finish_reason(cand.get("finishReason")) or "stop"
        choices.append(
            {
                "index": idx,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }
        )

    if not choices:
        choices.append(
            {
                "index": 0,
                "message": {"role": "assistant", "content": ""},
                "finish_reason": "stop",
            }
        )

    usage_meta = gemini_json.get("usageMetadata") or {}
    prompt_tokens = int(usage_meta.get("promptTokenCount", 0))
    completion_tokens = int(usage_meta.get("candidatesTokenCount", 0))
    total_tokens = int(usage_meta.get("totalTokenCount", prompt_tokens + completion_tokens))

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": choices,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }


def _openai_error_from_upstream(status_code: int, body: bytes) -> dict[str, Any]:
    """Wrap upstream Gemini error payload into an OpenAI-style error envelope."""
    message = body.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(message)
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
            message = parsed["error"].get("message", message)
    except Exception:
        pass
    err_type = "rate_limit_error" if status_code == 429 else "invalid_request_error" if status_code == 400 else "api_error"
    return {
        "error": {
            "message": message,
            "type": err_type,
            "code": str(status_code),
        }
    }


def create_gateway_router(router_engine: RouterEngine, get_http_client: Any) -> APIRouter:
    """Create FastAPI APIRouter exposing OpenAI-compatible and Gemini Native endpoints."""
    api = APIRouter(tags=["Gateway"])

    # ------------------------------------------------------------------
    # OpenAI-Compatible Endpoints
    # ------------------------------------------------------------------

    @api.get("/v1/models")
    async def openai_list_models(request: Request) -> JSONResponse:
        require_virtual_key(request, "OpenAI")
        models = database.list_models_catalog(active_only=True)
        now_ts = int(time.time())
        data = [
            {
                "id": m["model_id"],
                "object": "model",
                "created": now_ts,
                "owned_by": "google",
            }
            for m in models
        ]
        return JSONResponse({"object": "list", "data": data})

    @api.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request) -> Response:
        vk = require_virtual_key(request, "OpenAI")
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}},
            ) from exc

        raw_model = str(body.get("model") or "").strip()
        if not raw_model:
            raise HTTPException(
                status_code=400,
                detail={"error": {"message": "Missing required field: 'model'.", "type": "invalid_request_error"}},
            )
        norm_model = normalize_model_id(raw_model)

        try:
            gemini_payload = translate_openai_to_gemini(body)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": {"message": str(exc), "type": "invalid_request_error"}},
            ) from exc

        database.record_virtual_key_usage(int(vk["id"]))
        client: httpx.AsyncClient = get_http_client()
        is_stream = bool(body.get("stream", False))

        if not is_stream:
            result = await router_engine.execute_with_failover(
                client=client,
                model_id=norm_model,
                action="generateContent",
                payload=gemini_payload,
                protocol="OpenAI",
                virtual_key_name=vk["project_name"],
            )
            if 200 <= result.status_code < 300:
                gemini_json = json.loads(result.body.decode("utf-8"))
                openai_resp = translate_gemini_to_openai(gemini_json, norm_model)
                return JSONResponse(openai_resp, status_code=200)
            return JSONResponse(
                _openai_error_from_upstream(result.status_code, result.body),
                status_code=result.status_code,
            )

        # Streaming SSE path
        session = await router_engine.open_stream_with_failover(
            client=client,
            model_id=norm_model,
            action="streamGenerateContent",
            payload=gemini_payload,
            use_sse=True,
        )
        if session.response is None:
            err_status = session.error_status or 503
            latency_ms = int((time.perf_counter() - session.start_perf) * 1000)
            database.log_request(
                virtual_key_name=vk["project_name"],
                protocol="OpenAI",
                account_label=session.account_label,
                key_id=session.key_id,
                model=norm_model,
                status_code=err_status,
                latency_ms=latency_ms,
                failover_trace=" → ".join(session.failover_trace),
                is_stream=True,
                auto_switches=session.auto_switches,
            )
            return JSONResponse(
                _openai_error_from_upstream(err_status, session.error_body),
                status_code=err_status,
            )

        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created_ts = int(time.time())
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        async def sse_generator() -> AsyncIterator[bytes]:
            assert session.response is not None
            sent_role = False
            sent_finish = False
            last_usage: dict[str, int] | None = None
            try:
                async for line in session.response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data:"):
                        raw_data = line[5:].strip()
                        if not raw_data or raw_data == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(raw_data)
                        except json.JSONDecodeError:
                            continue

                        if not sent_role:
                            sent_role = True
                            role_evt = {
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": norm_model,
                                "choices": [
                                    {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
                                ],
                            }
                            yield f"data: {json.dumps(role_evt)}\n\n".encode("utf-8")

                        usage_meta = chunk.get("usageMetadata")
                        if isinstance(usage_meta, dict):
                            p_tok = int(usage_meta.get("promptTokenCount", 0))
                            c_tok = int(usage_meta.get("candidatesTokenCount", 0))
                            t_tok = int(usage_meta.get("totalTokenCount", p_tok + c_tok))
                            last_usage = {
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                                "total_tokens": t_tok,
                            }

                        candidates = chunk.get("candidates") or []
                        if candidates:
                            cand = candidates[0]
                            text = _extract_candidate_text(cand)
                            if text:
                                text_evt = {
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": norm_model,
                                    "choices": [
                                        {"index": 0, "delta": {"content": text}, "finish_reason": None}
                                    ],
                                }
                                yield f"data: {json.dumps(text_evt)}\n\n".encode("utf-8")

                            mapped_finish = _map_finish_reason(cand.get("finishReason"))
                            if mapped_finish:
                                sent_finish = True
                                finish_evt = {
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": norm_model,
                                    "choices": [
                                        {"index": 0, "delta": {}, "finish_reason": mapped_finish}
                                    ],
                                }
                                yield f"data: {json.dumps(finish_evt)}\n\n".encode("utf-8")

                if not sent_finish:
                    finish_evt = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": norm_model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(finish_evt)}\n\n".encode("utf-8")

                if include_usage and last_usage is not None:
                    usage_evt = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": norm_model,
                        "choices": [],
                        "usage": last_usage,
                    }
                    yield f"data: {json.dumps(usage_evt)}\n\n".encode("utf-8")

                yield b"data: [DONE]\n\n"
            finally:
                await session.response.aclose()
                if session.key_id is not None:
                    database.record_key_success(session.key_id)
                latency_ms = int((time.perf_counter() - session.start_perf) * 1000)
                database.log_request(
                    virtual_key_name=vk["project_name"],
                    protocol="OpenAI",
                    account_label=session.account_label,
                    key_id=session.key_id,
                    model=norm_model,
                    status_code=200,
                    latency_ms=latency_ms,
                    failover_trace=" → ".join(session.failover_trace),
                    is_stream=True,
                    auto_switches=session.auto_switches,
                )

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.post("/v1/audio/speech")
    async def openai_audio_speech(request: Request) -> Response:
        vk = require_virtual_key(request, "OpenAI")
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}},
            ) from exc

        text_input = str(body.get("input") or "").strip()
        if not text_input:
            raise HTTPException(
                status_code=400,
                detail={"error": {"message": "Missing or empty required field: 'input'.", "type": "invalid_request_error"}},
            )

        raw_model = str(body.get("model") or "").strip()
        norm_model = normalize_model_id(raw_model) if raw_model else DEFAULT_TTS_MODEL
        if norm_model.lower() in OPENAI_TTS_MODEL_MAP:
            norm_model = OPENAI_TTS_MODEL_MAP[norm_model.lower()]

        raw_voice = str(body.get("voice") or "Kore").strip()
        voice_name = OPENAI_VOICE_MAP.get(raw_voice.lower(), raw_voice) or "Kore"

        instructions = str(body.get("instructions") or "").strip()
        prompt_text = f"{instructions}\n\n{text_input}" if instructions else text_input

        response_format = str(body.get("response_format") or "wav").strip().lower()

        gemini_payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {
                            "voiceName": voice_name,
                        }
                    }
                },
            },
        }

        database.record_virtual_key_usage(int(vk["id"]))
        client: httpx.AsyncClient = get_http_client()

        candidate_models: list[str] = [norm_model]
        if "tts" in norm_model.lower():
            for fallback_model in TTS_MODEL_FALLBACK_CHAIN:
                if fallback_model not in candidate_models:
                    candidate_models.append(fallback_model)

        result = None
        used_model = norm_model
        for candidate_model in candidate_models:
            result = await router_engine.execute_with_failover(
                client=client,
                model_id=candidate_model,
                action="generateContent",
                payload=gemini_payload,
                protocol="OpenAI",
                virtual_key_name=vk["project_name"],
            )
            used_model = candidate_model
            if 200 <= result.status_code < 300:
                break
            if result.status_code not in (429, 503, 404):
                break

        assert result is not None
        if not (200 <= result.status_code < 300):
            return JSONResponse(
                _openai_error_from_upstream(result.status_code, result.body),
                status_code=result.status_code,
            )

        try:
            gemini_json = json.loads(result.body.decode("utf-8"))
            audio_bytes, mime_type = _extract_gemini_audio(gemini_json)
        except Exception as exc:
            return JSONResponse(
                {
                    "error": {
                        "message": f"Failed to extract audio from Gemini response: {exc}",
                        "type": "api_error",
                        "code": "audio_extraction_error",
                    }
                },
                status_code=502,
            )

        model_header = {"X-Gateway-Model-Used": used_model}
        base_mime = mime_type.split(";")[0].strip().lower()
        if base_mime in ("audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/ogg", "audio/flac"):
            return Response(content=audio_bytes, status_code=200, media_type=base_mime, headers=model_header)

        if response_format == "pcm":
            return Response(content=audio_bytes, status_code=200, media_type="audio/pcm", headers=model_header)

        sample_rate, channels = _parse_audio_mime(mime_type)
        wav_bytes = pcm_to_wav(audio_bytes, sample_rate=sample_rate, channels=channels, sample_width=2)
        return Response(
            content=wav_bytes,
            status_code=200,
            media_type="audio/wav",
            headers={"Content-Disposition": 'inline; filename="speech.wav"', **model_header},
        )

    # ------------------------------------------------------------------
    # Gemini Native REST Endpoints
    # ------------------------------------------------------------------

    @api.get("/v1beta/models")
    async def gemini_list_models(request: Request) -> JSONResponse:
        require_virtual_key(request, "Gemini")
        models = database.list_models_catalog(active_only=True)
        return JSONResponse(
            {
                "models": [
                    {
                        "name": f"models/{m['model_id']}",
                        "displayName": m["display_name"],
                        "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
                    }
                    for m in models
                ]
            }
        )

    @api.post("/v1beta/models/{model_action:path}")
    async def gemini_native_generate(model_action: str, request: Request) -> Response:
        vk = require_virtual_key(request, "Gemini")
        if ":" not in model_action:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "code": 400,
                        "message": "Expected '/v1beta/models/{model}:generateContent' or ':streamGenerateContent'.",
                        "status": "INVALID_ARGUMENT",
                    }
                },
            )

        raw_model, action = model_action.rsplit(":", 1)
        norm_model = normalize_model_id(raw_model)
        if action not in ("generateContent", "streamGenerateContent"):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "code": 400,
                        "message": f"Unsupported Gemini action: '{action}'.",
                        "status": "INVALID_ARGUMENT",
                    }
                },
            )

        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": 400, "message": f"Invalid JSON body: {exc}", "status": "INVALID_ARGUMENT"}},
            ) from exc

        database.record_virtual_key_usage(int(vk["id"]))
        client: httpx.AsyncClient = get_http_client()

        if action == "generateContent":
            result = await router_engine.execute_with_failover(
                client=client,
                model_id=norm_model,
                action="generateContent",
                payload=payload,
                protocol="Gemini",
                virtual_key_name=vk["project_name"],
            )
            return Response(
                content=result.body,
                status_code=result.status_code,
                media_type=result.content_type.split(";")[0],
            )

        # Native streamGenerateContent
        use_sse = request.query_params.get("alt") == "sse"
        session = await router_engine.open_stream_with_failover(
            client=client,
            model_id=norm_model,
            action="streamGenerateContent",
            payload=payload,
            use_sse=use_sse,
        )
        if session.response is None:
            err_status = session.error_status or 503
            latency_ms = int((time.perf_counter() - session.start_perf) * 1000)
            database.log_request(
                virtual_key_name=vk["project_name"],
                protocol="Gemini",
                account_label=session.account_label,
                key_id=session.key_id,
                model=norm_model,
                status_code=err_status,
                latency_ms=latency_ms,
                failover_trace=" → ".join(session.failover_trace),
                is_stream=True,
                auto_switches=session.auto_switches,
            )
            return Response(
                content=session.error_body,
                status_code=err_status,
                media_type=session.error_content_type.split(";")[0] or "application/json",
            )

        async def passthrough_stream() -> AsyncIterator[bytes]:
            assert session.response is not None
            try:
                async for chunk in session.response.aiter_bytes():
                    if chunk:
                        yield chunk
            finally:
                await session.response.aclose()
                if session.key_id is not None:
                    database.record_key_success(session.key_id)
                latency_ms = int((time.perf_counter() - session.start_perf) * 1000)
                database.log_request(
                    virtual_key_name=vk["project_name"],
                    protocol="Gemini",
                    account_label=session.account_label,
                    key_id=session.key_id,
                    model=norm_model,
                    status_code=200,
                    latency_ms=latency_ms,
                    failover_trace=" → ".join(session.failover_trace),
                    is_stream=True,
                    auto_switches=session.auto_switches,
                )

        media_type = "text/event-stream" if use_sse else "application/json"
        return StreamingResponse(
            passthrough_stream(),
            media_type=media_type,
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return api
