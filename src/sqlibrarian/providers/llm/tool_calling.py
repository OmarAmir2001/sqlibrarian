# src/sqlibrarian/providers/llm/tool_calling.py
"""Talks to any OpenAI-compatible server that supports tool calling (Groq by default),
for the agent without fine-tuning. Which server, model and key is a setting.

Groq's free tier has a per-minute and a per-day token limit. A per-minute 429 waits and
tries again; a per-day 429 raises DailyLimitError, so a run stops, keeps what it wrote,
and continues tomorrow with the same command.
"""

import asyncio
from dataclasses import dataclass, field

import openai

from sqlibrarian.core.config import get_settings
from sqlibrarian.core.errors import UnavailableError
from sqlibrarian.core.log import get_logger

log = get_logger(__name__)
MINUTE_RETRIES = 6  # waits for the per-minute limit before giving up on one call


class DailyLimitError(UnavailableError):
    """The free tier's daily token limit is used up: stop, continue tomorrow."""

    code = "daily_limit"


@dataclass(frozen=True)
class ToolCall:
    """The model asks us to run one tool: which one, and its arguments (as JSON text)."""

    id: str
    name: str
    arguments: str


@dataclass
class LLMReply:
    """What the model wrote, the tools it asks for, and what it cost."""

    text: str
    tokens_in: int
    tokens_out: int
    tool_calls: list[ToolCall] = field(default_factory=list)


class ToolCallingLLM:
    def __init__(self, model: str | None = None) -> None:
        s = get_settings()
        self.model = model or s.AGENT_MODEL
        self.client = openai.AsyncOpenAI(
            base_url=s.AGENT_BASE_URL,
            api_key=s.require("GROQ_API_KEY"),
            timeout=s.AGENT_TIMEOUT_SECONDS,
            max_retries=0,  # our own waiting below: the per-day limit must stop, not retry
        )

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        """One call. With tools, the model may ask for tools instead of answering."""
        extra = {"tools": tools} if tools else {}
        for attempt in range(1, MINUTE_RETRIES + 1):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0, **extra
                )
                break
            except openai.RateLimitError as e:
                text = str(e).lower()
                if "per day" in text or "tokens per day" in text or "(tpd)" in text:
                    raise DailyLimitError("the free tier's daily limit is used up") from e
                wait = float(e.response.headers.get("retry-after", 15)) + 1
                log.info("llm.rate_limited", wait_seconds=wait, attempt=attempt)
                await asyncio.sleep(wait)
            except openai.OpenAIError as e:
                raise UnavailableError(f"model server: {type(e).__name__}") from e
        else:
            raise UnavailableError("model server: still rate limited after several waits")
        message = response.choices[0].message
        calls = [
            ToolCall(c.id, c.function.name, c.function.arguments or "{}")
            for c in message.tool_calls or []
        ]
        usage = response.usage
        return LLMReply(
            text=message.content or "",
            tokens_in=usage.prompt_tokens if usage else 0,
            tokens_out=usage.completion_tokens if usage else 0,
            tool_calls=calls,
        )
