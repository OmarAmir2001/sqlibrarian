# src/sqlibrarian/services/agent.py
"""The agent without fine-tuning: a large model picks tools, our code runs them, in a loop
with strict limits (at most AGENT_MAX_STEPS model calls and AGENT_TOKEN_BUDGET tokens per
question). Built to be compared with the fine-tuned model on the same questions."""

from dataclasses import dataclass, field
from string import Template

from sqlibrarian.core.config import get_settings
from sqlibrarian.core.log import get_logger
from sqlibrarian.prompts import load_prompt
from sqlibrarian.providers.llm.tool_calling import ToolCall, ToolCallingLLM
from sqlibrarian.services.agent_tools import SPECS, AgentTools, ToolCost, as_json
from sqlibrarian.services.identity import Identity

log = get_logger(__name__)


@dataclass
class AgentResult:
    answer: str
    sql: str  # the last query that ran without error: the one the answer is based on
    steps: int  # agent model calls
    calls: int  # all model calls, write_sql's included
    tokens_in: int
    tokens_out: int
    rows_sent: int  # database rows shown to the outside model
    stopped: str = ""  # "", "max_steps" or "token_budget"
    trace: list[dict] = field(default_factory=list)  # each tool call and its result, for reading


def assistant_message(text: str, calls: list[ToolCall]) -> dict:
    """The model's reply as it expects to see it again: its text and the tools it asked for."""
    message: dict = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in calls
        ]
    return message


class AgentService:
    def __init__(self, llm: ToolCallingLLM, tools: AgentTools) -> None:
        s = get_settings()
        self.llm = llm
        self.tools = tools
        self.prompt = load_prompt("agent", s.AGENT_PROMPT_VERSION)
        self.max_steps = s.AGENT_MAX_STEPS
        self.budget = s.AGENT_TOKEN_BUDGET

    async def answer(self, question: str, identity: Identity) -> AgentResult:
        # The rules, with one line per table filled in (no data), so it needn't spend a step
        tables = "\n".join(b.splitlines()[0] for b in self.tools.blocks.values())
        rules = Template(self.prompt.rules).substitute(tables=tables)
        messages = [
            {"role": "system", "content": rules},
            {"role": "user", "content": self.prompt.question.substitute(question=question)},
        ]
        cost, trace = ToolCost(), []
        tokens_in = tokens_out = steps = 0
        answer, stopped = "", "max_steps"
        while steps < self.max_steps:
            # 1. The model answers, or asks for tools
            reply = await self.llm.chat(messages, SPECS)
            steps += 1
            tokens_in += reply.tokens_in
            tokens_out += reply.tokens_out
            if not reply.tool_calls:
                answer, stopped = reply.text, ""
                break
            # 2. Our code runs each tool; its result goes back to the model
            messages.append(assistant_message(reply.text, reply.tool_calls))
            for call in reply.tool_calls:
                result = await self.tools.run(call, identity, cost)
                trace.append({"tool": call.name, "arguments": call.arguments, "result": result})
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": as_json(result)}
                )
            # 3. The budget covers every call, write_sql's included
            if tokens_in + tokens_out + cost.tokens_in + cost.tokens_out > self.budget:
                stopped = "token_budget"
                break
        # No answer within the limits: nothing is scored (an exploratory query is not an answer)
        result = AgentResult(
            answer=answer, sql="" if stopped else cost.last_good_sql,
            steps=steps, calls=steps + cost.calls,
            tokens_in=tokens_in + cost.tokens_in, tokens_out=tokens_out + cost.tokens_out,
            rows_sent=cost.rows_sent, stopped=stopped, trace=trace,
        )  # fmt: skip
        log.info(
            "agent.done", steps=result.steps, calls=result.calls, tokens_in=result.tokens_in,
            tokens_out=result.tokens_out, rows_sent=result.rows_sent, stopped=stopped or "answered",
        )  # fmt: skip
        return result
