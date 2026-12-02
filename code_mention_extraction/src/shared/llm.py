from __future__ import annotations

import json
import time
from typing import Any
from urllib import error, request


DEFAULT_MODEL = "Qwen3.6-27B"


def is_qwen3_thinking_capable_model(model: str) -> bool:
    # Qwen documents enable_thinking as a chat-template switch:
    # https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/quickstart.md
    return "qwen3" in model.lower().replace("_", "-")


def request_json_completion(
    *,
    system_prompt: str,
    user_prompt: str,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout: float,
    response_schema: dict[str, Any] | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
) -> dict[str, Any]:
    """Request one JSON object without retries or response repair."""

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    for name, value in (
        ("top_p", top_p),
        ("top_k", top_k),
        ("min_p", min_p),
        ("presence_penalty", presence_penalty),
        ("repetition_penalty", repetition_penalty),
    ):
        if value is not None:
            payload[name] = value
    if response_schema is None:
        payload["response_format"] = {"type": "json_object"}
    else:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": response_schema,
        }
    if is_qwen3_thinking_capable_model(model):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["enable_thinking"] = False
    http_request = request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    started_at = time.perf_counter()
    try:
        with request.urlopen(http_request, timeout=timeout) as response:
            response_json = json.loads(response.read().decode("utf-8"), parse_int=str)
    except error.HTTPError as exc:
        body_text = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(body_text)
        except json.JSONDecodeError:
            body = None
        details = body.get("error") if isinstance(body, dict) else None
        details = details if isinstance(details, dict) else {}
        return {
            "ok": False,
            "error": f"HTTPError {exc.code}: {body_text}",
            # Preserve structured transport evidence so callers can distinguish
            # an input-capacity rejection from unrelated HTTP 4xx failures.
            "http_status": exc.code,
            "error_message": str(details.get("message") or ""),
            "error_type": str(details.get("type") or ""),
            "error_param": str(details.get("param") or ""),
            "error_code": details.get("code"),
        }
    except error.URLError as exc:
        return {"ok": False, "error": f"URLError: {exc.reason}"}
    except TimeoutError as exc:
        return {"ok": False, "error": f"TimeoutError: {exc}"}
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {"ok": False, "error": f"InvalidResponse: {exc}"}
    if not isinstance(response_json, dict):
        return {"ok": False, "error": "InvalidResponse: expected an object"}
    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return {"ok": False, "error": "InvalidResponse: missing choices"}
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        return {"ok": False, "error": "InvalidResponse: invalid message"}
    content = str(message.get("content") or message.get("reasoning_content") or "").strip()
    return {
        "ok": True,
        "content": content,
        "finish_reason": choices[0].get("finish_reason"),
        "usage": response_json.get("usage"),
        "latency_seconds": time.perf_counter() - started_at,
    }
