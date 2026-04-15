"""Thin async Gemini wrapper with retry."""
import logging
import os
from typing import Type, TypeVar

import google.generativeai as genai
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_INITIALIZED = False


def _ensure_init():
    global _INITIALIZED
    if _INITIALIZED:
        return
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in env")
    genai.configure(api_key=api_key)
    _INITIALIZED = True


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)
async def gemini_generate(
    model: str,
    prompt: str,
    system: str | None = None,
    response_schema: Type[T] | None = None,
    temperature: float = 0.5,
) -> str | T:
    """Generate text from Gemini, optionally with structured pydantic output."""
    _ensure_init()
    gen_kwargs: dict = {"temperature": temperature}
    if response_schema is not None:
        gen_kwargs["response_mime_type"] = "application/json"
        gen_kwargs["response_schema"] = response_schema

    m = genai.GenerativeModel(model_name=model, system_instruction=system)
    logger.debug("[gemini] model=%s prompt_len=%d", model, len(prompt))
    resp = await m.generate_content_async(prompt, generation_config=gen_kwargs)
    text = resp.text
    if response_schema is not None:
        return response_schema.model_validate_json(text)
    return text
