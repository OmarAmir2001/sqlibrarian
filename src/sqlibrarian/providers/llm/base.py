# src/sqlibrarian/providers/llm/base.py
from typing import Protocol


class SqlModel(Protocol):
    """Anything that turns chat messages into a reply. The ask service depends on this,
    never on one server: llama.cpp, vLLM, or a fake in the tests."""

    async def complete(self, messages: list[dict]) -> str: ...

    async def aclose(self) -> None: ...
