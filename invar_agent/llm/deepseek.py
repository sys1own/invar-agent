"""Native DeepSeek API adapter.

Wraps the OpenAI Python SDK against DeepSeek's OpenAI-compatible Chat
Completions API (``https://api.deepseek.com``) and routes every call through
:func:`invar_agent.config.resolve_tier_model` so the FAST tier always lands on
``deepseek-flash`` and the REASONING tier on ``deepseek-v4-pro``.

DeepSeek thinking mode rejects sampling parameters, so ``temperature`` /
``top_p`` are omitted when thinking is active and forwarded when thinking is
explicitly disabled (``thinking=False`` or builder transport). ``seed`` is never
sent to DeepSeek.
"""
from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx

from invar_agent.config import Tier, resolve_tier_model
from invar_agent.llm.errors import (
    LLMProviderError,
    builder_transport_active,
    call_with_retries,
    extract_upstream_error,
    is_retryable_status,
)
from invar_agent.llm.telemetry import current_llm_context, extract_usage_tokens, record_llm_call
from invar_agent.llm.response_capture import capture_response

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_PROVIDER = "deepseek"


def _llm_response(**kwargs: Any):
    """Build an LLMResponse without a hard import cycle with ``clients``."""
    from invar_agent.llm.clients import LLMResponse

    return LLMResponse(**kwargs)


class DeepSeekChatClient:
    """Tier-bound DeepSeek chat client compatible with ``ChatLLMClient``.

    The model is resolved once at construction from ``resolve_tier_model``
    (explicit override -> ``DEEPSEEK_MODEL_<TIER>`` env -> file config ->
    defaults), so a FAST client always talks to ``deepseek-flash`` and a
    REASONING client to ``deepseek-v4-pro``.
    """

    def __init__(
        self,
        tier: Tier = Tier.FAST,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Any = None,
    ) -> None:
        self.tier = tier if isinstance(tier, Tier) else Tier(str(tier))
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = (base_url or DEEPSEEK_BASE_URL).rstrip("/")
        # Explicit model wins; otherwise resolve through the tier router.
        self.model = model or resolve_tier_model(DEEPSEEK_PROVIDER, self.tier)
        self._client = client  # injectable OpenAI client (tests / custom wiring)
        self._injected_client = client is not None
        self._last_response = None

    # -- OpenAI SDK access -----------------------------------------------------

    def _openai_client(self):
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("DEEPSEEK_API_KEY not configured; cannot call DeepSeek.")
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=httpx.Timeout(90.0, connect=20.0),
                max_retries=0,
            )
        return self._client

    # -- error mapping ---------------------------------------------------------

    def _map_error(self, exc: Exception) -> Optional[LLMProviderError]:
        """Map OpenAI SDK / httpx exceptions to the shared LLMProviderError."""
        try:
            import openai  # noqa: PLC0415
        except ImportError:  # pragma: no cover - openai is a required dependency
            openai = None
        if openai is not None and isinstance(exc, openai.APIStatusError):
            status = getattr(exc, "status_code", None)
            body = getattr(exc, "body", None)
            response = getattr(exc, "response", None)
            if body is None and response is not None:
                body = getattr(response, "text", "") or str(exc)
            headers = dict(getattr(response, "headers", {}) or {})
            message, request_id = extract_upstream_error(
                status or 0, body, headers, api_key=self.api_key,
            )
            return LLMProviderError(
                DEEPSEEK_PROVIDER, self.model, status_code=status,
                upstream_message=message, request_id=request_id,
                retryable=is_retryable_status(status or 0), api_key=self.api_key,
            )
        if openai is not None and isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
            return LLMProviderError(
                DEEPSEEK_PROVIDER, self.model, status_code=None,
                upstream_message=f"{type(exc).__name__}: {exc}", retryable=True,
                api_key=self.api_key,
            )
        if isinstance(exc, httpx.TimeoutException):
            return LLMProviderError(
                DEEPSEEK_PROVIDER, self.model, status_code=None,
                upstream_message=f"Request timed out: {exc}", retryable=True,
                api_key=self.api_key,
            )
        if isinstance(exc, httpx.HTTPError):
            return LLMProviderError(
                DEEPSEEK_PROVIDER, self.model, status_code=None,
                upstream_message=f"Transport error: {exc}", retryable=True,
                api_key=self.api_key,
            )
        return None

    # -- chat interface (mirrors ChatLLMClient) ---------------------------------

    def generate(self, messages: List[Dict[str, str]], temperature: float = 0.2,
                 max_tokens: int = 4096, thinking: Optional[bool] = None,
                 json_object: bool = False, *, top_p: Optional[float] = None,
                 extra_payload: Optional[Dict[str, Any]] = None) -> str:
        """Multi-turn chat completion; returns the assistant message content.

        Forwards ``temperature`` and ``top_p`` when thinking is disabled and omits
        them when thinking is enabled. ``seed`` is never sent to DeepSeek.
        429/5xx/timeout failures are retried with backoff; every failure is
        raised as :class:`LLMProviderError` with the upstream detail preserved.
        """
        start = time.perf_counter()

        extra_eb = (extra_payload or {}).get("extra_body") if extra_payload else None
        extra_thinking_disabled = (
            isinstance(extra_eb, dict)
            and isinstance(extra_eb.get("thinking"), dict)
            and extra_eb["thinking"].get("type") == "disabled"
        )
        thinking_disabled = (
            (thinking is False)
            or (thinking is None and builder_transport_active())
            or extra_thinking_disabled
        )
        if thinking is True and not extra_thinking_disabled:
            thinking_disabled = False

        extra: Dict[str, Any] = {}
        if json_object:
            extra["response_format"] = {"type": "json_object"}
        if thinking_disabled:
            # DeepSeek thinking mode burns the whole completion budget on
            # reasoning (observed: 1024/1024 tokens, empty content). Planning
            # calls disable it explicitly; non-thinking mode accepts sampling params.
            extra["extra_body"] = {"thinking": {"type": "disabled"}}
            extra["temperature"] = float(temperature)
            extra["top_p"] = float(top_p) if top_p is not None else 1.0
        if extra_payload:
            extra.update(extra_payload)
        if not thinking_disabled:
            extra.pop("temperature", None)
            extra.pop("top_p", None)
        extra.pop("seed", None)

        idle_timeout = float(os.environ.get("INVAR_DEEPSEEK_IDLE_TIMEOUT",
            os.environ.get("INVAR_DEEPSEEK_WALL_TIMEOUT", "180.0")))
        ctx = current_llm_context()
        tier_val = self.tier.value if isinstance(self.tier, Tier) else str(self.tier)
        est_input_chars = sum(len(str(m.get("content") or "")) for m in (messages or []))
        est_input_tokens = max(1, est_input_chars // 4)

        def _call_once(budget_val: int, extra_override: Optional[Dict[str, Any]] = None):
            req_extra = extra_override if extra_override is not None else extra
            try:
                client = self._openai_client()
                if not self._injected_client:
                    client = client.with_options(timeout=httpx.Timeout(idle_timeout, connect=20.0), max_retries=0)
                if builder_transport_active() and callable(getattr(client, "with_options", None)):
                    client = client.with_options(max_retries=0)
                if not self._injected_client:
                    import sys as _sys
                    try:
                        _sys.stderr.write(
                            f"[LLM_DISPATCH] phase={ctx.get('phase') or 'deepseek_generate'} "
                            f"tier={ctx.get('tier') or tier_val} model={self.model} "
                            f"est_input_tokens={est_input_tokens} max_tokens={budget_val} "
                            f"thinking={'disabled' if req_extra.get('extra_body') else 'auto'}\n"
                        )
                        _sys.stderr.flush()
                    except Exception:
                        pass
                    last_chunk_at = time.monotonic()
                    stream = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        max_tokens=budget_val,
                        stream=True,
                        stream_options={"include_usage": True},
                        **req_extra,
                    )
                    content_parts: List[str] = []
                    reasoning_parts: List[str] = []
                    finish_reason: Optional[str] = None
                    usage_obj: Any = None
                    try:
                        for chunk in stream:
                            now = time.monotonic()
                            if now - last_chunk_at > idle_timeout:
                                raise LLMProviderError(DEEPSEEK_PROVIDER, self.model,
                                    upstream_message=f"Streaming idle timeout after {idle_timeout:.0f}s without a chunk",
                                    retryable=True, api_key=self.api_key)
                            last_chunk_at = now
                            if getattr(chunk, "usage", None) is not None:
                                usage_obj = chunk.usage
                            choices = getattr(chunk, "choices", None) or ()
                            if choices:
                                ch = choices[0]
                                if getattr(ch, "finish_reason", None):
                                    finish_reason = ch.finish_reason
                                delta = getattr(ch, "delta", None)
                                text_delta = getattr(delta, "content", None) if delta is not None else None
                                if text_delta:
                                    content_parts.append(text_delta)
                                reason_delta = getattr(delta, "reasoning_content", None) if delta is not None else None
                                if reason_delta:
                                    reasoning_parts.append(reason_delta)
                    finally:
                        closer = getattr(stream, "close", None)
                        if callable(closer):
                            try:
                                closer()
                            except Exception:
                                pass
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(
                                    content="".join(content_parts),
                                    reasoning_content="".join(reasoning_parts),
                                ),
                                finish_reason=finish_reason,
                            )
                        ],
                        usage=usage_obj,
                    )
                return client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=budget_val,
                    **req_extra,
                )
            except Exception as exc:  # map SDK errors, keep the rest as-is
                if isinstance(exc, LLMProviderError):
                    raise
                mapped = self._map_error(exc)
                if mapped is not None:
                    raise mapped from exc
                raise

        wire_attempt = 0
        last_rec = None
        last_tok_meta = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cache_hit_tokens": 0}

        def _call_and_capture(budget_val, req_extra):
            nonlocal wire_attempt, last_rec, last_tok_meta
            wire_attempt += 1
            req_start = time.perf_counter()
            response = call_with_retries(lambda: _call_once(budget_val, req_extra))
            req_latency_s = time.perf_counter() - req_start
            usage_i = getattr(response, "usage", None)
            tok_i = extract_usage_tokens(usage_i)
            if response.choices:
                choice = response.choices[0]
                if tok_i["reasoning_tokens"] == 0:
                    r_text = getattr(choice.message, "reasoning_content", "") or ""
                    if r_text:
                        tok_i["reasoning_tokens"] = max(1, len(r_text) // 4)
                capture_response(
                    dict(model=self.model, messages=messages, max_tokens=budget_val, **req_extra),
                    getattr(choice.message, "content", "") or "",
                    phase=ctx.get("phase") or "deepseek_generate",
                    attempt=(ctx.get("attempt") or 1) + wire_attempt - 1,
                    finish_reason=getattr(choice, "finish_reason", None),
                    api_key=self.api_key,
                )
            last_tok_meta = tok_i
            last_rec = record_llm_call(
                model=self.model,
                tier=ctx.get("tier") or tier_val,
                phase=ctx.get("phase") or "deepseek_generate",
                prompt_tokens=tok_i["prompt_tokens"],
                completion_tokens=tok_i["completion_tokens"],
                reasoning_tokens=tok_i["reasoning_tokens"],
                cache_hit_tokens=tok_i["cache_hit_tokens"],
                latency_s=req_latency_s,
                attempt=(ctx.get("attempt") or 1) + wire_attempt - 1,
            )
            return response

        response = _call_and_capture(max_tokens, extra)
        # Thinking models spend completion tokens on reasoning first; when the
        # budget is exhausted the visible content comes back empty with
        # finish_reason="length". Retry at most ONCE with a bounded budget (<=16384),
        # disabling thinking on FAST tier so it never loops in empty chain-of-thought.
        budget = max_tokens
        max_retry_budget = 16384
        for _ in range(0 if builder_transport_active() else 1):
            choice0 = response.choices[0]
            _raw_content = choice0.message.content or ""
            _txt = _raw_content.strip()
            # DeepSeek U+0020 whitespace-only stall: non-empty whitespace with no visible payload.
            _whitespace_only = len(_raw_content) > 0 and len(_txt) == 0
            _truncated_json = (
                getattr(choice0, "finish_reason", None) == "length"
                and _txt.startswith(("{", "```"))
                and not _txt.endswith(("}", "```"))
            )
            if _txt and not _truncated_json:
                break
            if not _whitespace_only and (
                getattr(choice0, "finish_reason", None) != "length" or budget >= max_retry_budget
            ):
                break
            budget = min(max(budget * 2, 4096), max_retry_budget)
            retry_extra = dict(extra)
            if self.tier == Tier.FAST and not self._injected_client:
                retry_extra["extra_body"] = {"thinking": {"type": "disabled"}}
                retry_extra["temperature"] = float(temperature)
                retry_extra["top_p"] = float(top_p) if top_p is not None else 1.0
            retry_extra.pop("seed", None)
            response = _call_and_capture(budget, retry_extra)
        latency = (time.perf_counter() - start) * 1000.0
        choice0_final = response.choices[0]
        choice_msg = choice0_final.message
        choice = getattr(choice_msg, "content", "") or ""
        raw_tc = getattr(choice_msg, "tool_calls", None) or []
        tc_list = []
        for tc in raw_tc:
            if isinstance(tc, dict):
                tc_list.append(tc)
            else:
                fn = getattr(tc, "function", None)
                tc_list.append({
                    "id": getattr(tc, "id", ""),
                    "type": getattr(tc, "type", "function"),
                    "function": {
                        "name": getattr(fn, "name", "") if fn else "",
                        "arguments": getattr(fn, "arguments", "") if fn else "",
                    },
                })
        tok_meta = last_tok_meta
        rec = last_rec
        self._last_response = _llm_response(
            content=choice,
            input_tokens=tok_meta["prompt_tokens"],
            output_tokens=tok_meta["completion_tokens"],
            reasoning_tokens=tok_meta["reasoning_tokens"],
            cache_hit_tokens=tok_meta["cache_hit_tokens"],
            model=self.model,
            latency_ms=latency,
            latency_s=rec.latency_s,
            tier=rec.tier,
            phase=rec.phase,
            attempt=rec.attempt,
            finish_reason=getattr(choice0_final, "finish_reason", None),
            refusal=getattr(choice_msg, "refusal", None),
            tool_calls=tc_list,
        )
        return choice

    def complete(self, prompt: str, system: Optional[str] = None,
                 max_tokens: int = 4096, temperature: float = 0.0,
                 thinking: Optional[bool] = None,
                 json_object: bool = False):
        """Single-turn completion compatible with the LLMClient protocol."""
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        if json_object:
            messages = _ensure_json_keyword_in_system(messages)
        content = self.generate(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
            json_object=json_object,
        )
        if self._last_response is not None:
            return self._last_response
        return _llm_response(content=content, model=self.model)

    def generate_structured(
        self,
        schema: Any,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 4096,
        thinking: Optional[bool] = False,
    ) -> Any:
        """ARCH-008: Strict JSON-mode generation validated against a Pydantic schema.

        Always enables `response_format={"type": "json_object"}` (guaranteeing 'json'
        in the static system prefix), parses strictly without sub-object salvage,
        and raises typed StructuredOutputError on EMPTY / TRUNCATED / INVALID_JSON / SCHEMA.
        """
        safe_msgs = _ensure_json_keyword_in_system(messages)
        raw = self.generate(
            safe_msgs,
            max_tokens=max_tokens,
            thinking=thinking,
            json_object=True,
        )
        data = parse_strict_json(raw)
        if schema is None:
            return data
        try:
            return schema.model_validate(data)
        except Exception as exc:
            path = ""
            if hasattr(exc, "errors") and callable(exc.errors):
                errs = exc.errors()
                if errs:
                    path = ".".join(str(p) for p in errs[0].get("loc", ()))
            raise StructuredOutputError("SCHEMA", str(exc), path=path or None) from exc


class StructuredOutputError(ValueError):
    """Typed structured-JSON failure (ARCH-008 / BUG-022): EMPTY, TRUNCATED, INVALID_JSON, SCHEMA."""

    def __init__(self, code: str, message: str, *, pos: Optional[int] = None, path: Optional[str] = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.pos = pos
        self.path = path


def _ensure_json_keyword_in_system(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """DeepSeek requires the word 'json' in the prompt whenever response_format=json_object."""
    msgs = [dict(m) for m in (messages or [])]
    if any("json" in str(m.get("content") or "").lower() for m in msgs):
        return msgs
    if msgs and msgs[0].get("role") == "system":
        msgs[0]["content"] = str(msgs[0].get("content") or "") + "\nRespond with a valid JSON object."
    else:
        msgs.insert(0, {"role": "system", "content": "Respond with a single valid JSON object."})
    return msgs


def parse_strict_json(raw: str) -> Dict[str, Any]:
    """Strict JSON parser with ZERO lenient sub-object salvage (BUG-022)."""
    text = (raw or "").strip()
    if not text:
        raise StructuredOutputError("EMPTY", "Model returned an empty or whitespace-only response")
    # Strip optional markdown code fences ONLY if the entire response is one fenced block
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
        else:
            raise StructuredOutputError("TRUNCATED", "Response ended inside an unclosed markdown fence")
    if not text:
        raise StructuredOutputError("EMPTY", "Model returned an empty fenced block")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        if text.startswith("{") and not text.rstrip().endswith("}"):
            raise StructuredOutputError("TRUNCATED", f"Truncated JSON object at pos {exc.pos}: {exc.msg}", pos=exc.pos) from exc
        raise StructuredOutputError("INVALID_JSON", f"Invalid JSON at pos {exc.pos}: {exc.msg}", pos=exc.pos) from exc
    if not isinstance(parsed, dict):
        raise StructuredOutputError("INVALID_JSON", f"Expected top-level JSON object, got {type(parsed).__name__}")
    return parsed


def complete(prompt: str, tier: Tier = Tier.FAST, *, api_key: Optional[str] = None,
             system: Optional[str] = None, max_tokens: int = 4096,
             model: Optional[str] = None, client: Any = None,
             json_object: bool = False, thinking: Optional[bool] = None):
    """One-shot DeepSeek completion; resolves the model via ``resolve_tier_model``."""
    adapter = DeepSeekChatClient(tier=tier, api_key=api_key, model=model, client=client)
    return adapter.complete(
        prompt,
        system=system,
        max_tokens=max_tokens,
        json_object=json_object,
        thinking=thinking,
    )


def validate_api_key(api_key: str, base_url: Optional[str] = None,
                     client: Optional[httpx.Client] = None) -> Dict[str, Any]:
    """Validate a DeepSeek key via ``GET /models``.

    Returns ``{"valid": bool, "error": Optional[str], "models": [...]}``.
    ``client`` may be an ``httpx.Client`` (e.g. built on ``httpx.MockTransport``)
    for testing; otherwise a short-lived client is created.
    """
    base = (base_url or DEEPSEEK_BASE_URL).rstrip("/")
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0)
    try:
        resp = http.get(f"{base}/models", headers={"Authorization": f"Bearer {api_key}"})
    except httpx.HTTPError as exc:
        return {"valid": False, "error": f"DeepSeek validation request failed: {exc}", "models": []}
    finally:
        if owns_client:
            http.close()

    if resp.status_code == 200:
        try:
            data = resp.json()
        except ValueError:
            data = {}
        models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
        return {"valid": True, "error": None, "models": models}

    detail = ""
    try:
        payload = resp.json()
        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict):
            detail = str(err.get("message") or err)
        elif isinstance(payload, dict):
            detail = str(payload.get("message") or "")
    except ValueError:
        detail = resp.text[:200]
    message = f"DeepSeek rejected the API key (HTTP {resp.status_code})"
    if detail:
        message = f"{message}: {detail}"
    return {"valid": False, "error": message, "models": []}
