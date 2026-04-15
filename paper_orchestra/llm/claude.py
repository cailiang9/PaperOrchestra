"""Thin async Claude wrapper using anthropic SDK."""
import logging
import os

from anthropic import AsyncAnthropic
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

_CLIENT: AsyncAnthropic | None = None


def _client() -> AsyncAnthropic:
    global _CLIENT
    if _CLIENT is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY not set in env")
        _CLIENT = AsyncAnthropic()
    return _CLIENT


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)
async def claude_generate(
    model: str,
    prompt: str,
    system: str | None = None,
    max_tokens: int = 8192,
    temperature: float = 0.5,
) -> str:
    """Generate text from Claude. Returns concatenated text content."""
    c = _client()
    logger.debug("[claude] model=%s prompt_len=%d", model, len(prompt))
    msg = await c.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system or "You are a helpful assistant.",
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in msg.content if hasattr(block, "text"))
