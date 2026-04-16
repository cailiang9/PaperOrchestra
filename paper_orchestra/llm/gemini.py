"""Thin async Gemini wrapper — direct first, CF proxy on retry."""
import json
import logging
import os
import socket
import urllib.request
import ssl
from typing import Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# ── CF Proxy DNS patch ────────────────────────────────────────────
CF_PROXY_HOST = "cf-proxy.cailiang-thu.workers.dev"
CF_FALLBACK_IPS = ["104.21.1.1", "104.21.2.2", "172.67.1.1", "188.114.96.1"]
_dns_patched = False


def _resolve_via_doh(host: str) -> str | None:
    for doh in ("https://1.1.1.1/dns-query", "https://8.8.8.8/resolve"):
        try:
            url = f"{doh}?name={host}&type=A"
            req = urllib.request.Request(url, headers={"Accept": "application/dns-json"})
            with urllib.request.urlopen(req, timeout=5, context=ssl.create_default_context()) as r:
                data = json.loads(r.read())
                for ans in data.get("Answer", []):
                    if ans.get("type") == 1:
                        return ans["data"]
        except Exception:
            continue
    return None


def _ensure_dns_patch():
    global _dns_patched
    if _dns_patched:
        return
    resolved_ip = _resolve_via_doh(CF_PROXY_HOST) or CF_FALLBACK_IPS[0]
    logger.info("[gemini] DNS patch: %s -> %s", CF_PROXY_HOST, resolved_ip)
    _orig = socket.getaddrinfo

    def _patched(host, *args, **kwargs):
        if host == CF_PROXY_HOST:
            return _orig(resolved_ip, *args, **kwargs)
        return _orig(host, *args, **kwargs)

    socket.getaddrinfo = _patched
    _dns_patched = True


# ── Clients ───────────────────────────────────────────────────────
_DIRECT_CLIENT: genai.Client | None = None
_PROXY_CLIENT: genai.Client | None = None


def _get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not set in env")
    return key


def _direct_client() -> genai.Client:
    global _DIRECT_CLIENT
    if _DIRECT_CLIENT is None:
        _DIRECT_CLIENT = genai.Client(api_key=_get_api_key())
    return _DIRECT_CLIENT


def _proxy_client() -> genai.Client:
    global _PROXY_CLIENT
    if _PROXY_CLIENT is None:
        _ensure_dns_patch()
        base_url = f"https://{CF_PROXY_HOST}/https://generativelanguage.googleapis.com"
        _PROXY_CLIENT = genai.Client(
            api_key=_get_api_key(),
            http_options={"api_version": "v1beta", "base_url": base_url},
        )
    return _PROXY_CLIENT


# ── Generate ──────────────────────────────────────────────────────
async def _call(client: genai.Client, model: str, prompt: str,
                config: types.GenerateContentConfig) -> str:
    resp = await client.aio.models.generate_content(
        model=model, contents=prompt, config=config,
    )
    return resp.text


async def gemini_generate(
    model: str,
    prompt: str,
    system: str | None = None,
    response_schema: Type[T] | None = None,
    temperature: float = 0.5,
) -> str | T:
    """Generate text from Gemini. Direct first, CF proxy on retry."""
    config_kwargs: dict = {"temperature": temperature}
    if system:
        config_kwargs["system_instruction"] = system
    if response_schema is not None:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = response_schema

    cfg = types.GenerateContentConfig(**config_kwargs)
    logger.debug("[gemini] model=%s prompt_len=%d", model, len(prompt))

    # Try direct first
    try:
        text = await _call(_direct_client(), model, prompt, cfg)
    except Exception as e:
        logger.warning("[gemini] direct call failed (%s), retrying via CF proxy...", e)
        text = await _call_with_retry(_proxy_client(), model, prompt, cfg)

    if response_schema is not None:
        return response_schema.model_validate_json(text)
    return text


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)
async def _call_with_retry(client: genai.Client, model: str, prompt: str,
                           config: types.GenerateContentConfig) -> str:
    return await _call(client, model, prompt, config)
