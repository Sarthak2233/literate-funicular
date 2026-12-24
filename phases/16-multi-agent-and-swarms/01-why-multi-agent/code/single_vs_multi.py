"""
Single-agent vs. multi-agent comparison (pipeline and parallel fan-out).

Docs: phases/16-multi-agent-and-swarms/01-why-multi-agent/docs/en.md
Ported to Python stdlib from the original TypeScript demo.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from typing import Awaitable, Callable


@dataclass
class LLMResponse:
    output: str
    tokens: int
    calls: int


@dataclass
class AgentResult:
    content: str
    tokens_used: int
    tool_calls: int


@dataclass
class AgentMessage:
    sender: str
    recipient: str
    content: str
    timestamp: float


@dataclass
class SpecialistAgent:
    name: str
    system_prompt: str
    run: Callable[[str], Awaitable[AgentResult]]


async def fake_llm_call(system_prompt: str, user_message: str) -> LLMResponse:
    input_length = len(system_prompt) + len(user_message)
    simulated_tokens = input_length // 4 + 500
    await asyncio.sleep(0.05)
    return LLMResponse(
        output=f"[Response to: {user_message[:80]}...]",
        tokens=simulated_tokens,
        calls=random.randint(1, 5),
    )


async def single_agent_approach(task: str) -> AgentResult:
    system_prompt = (
        "You are a full-stack developer. You must:\n"
        "1. Research the requirements\n"
        "2. Write the code\n"
        "3. Review the code for bugs\n"
        "4. Write tests\n"
        "Do ALL of these in a single conversation."
    )

    context_window: list[str] = []
    total_tokens = 0
    total_tool_calls = 0

    research = await fake_llm_call(system_prompt, f"Research: {task}")
    context_window.append(research.output)
    total_tokens += research.tokens
    total_tool_calls += research.calls

    code = await fake_llm_call(
        system_prompt,
        "Given this research:\n"
        + "\n".join(context_window)
        + f"\n\nNow write code for: {task}",
    )
    context_window.append(code.output)
    total_tokens += code.tokens
    total_tool_calls += code.calls

    review = await fake_llm_call(
        system_prompt,
        "Given all previous context:\n"
        + "\n".join(context_window)
        + "\n\nReview the code.",
    )
    context_window.append(review.output)
    total_tokens += review.tokens
    total_tool_calls += review.calls

    return AgentResult(
        content="\n---\n".join(context_window),
        tokens_used=total_tokens,
        tool_calls=total_tool_calls,
    )


def create_specialist(name: str, system_prompt: str) -> SpecialistAgent:
    async def run(user_input: str) -> AgentResult:
        result = await fake_llm_call(system_prompt, user_input)
        return AgentResult(
            content=result.output,
            tokens_used=result.tokens,
            tool_calls=result.calls,
        )

    return SpecialistAgent(name=name, system_prompt=system_prompt, run=run)


researcher = create_specialist(
    "researcher",
    "You are a technical researcher. Read documentation, find patterns, and "
    "summarize findings. Output only the facts needed for implementation.",
)

coder = create_specialist(
    "coder",
    "You are a senior Python developer. Given requirements and research notes, "
    "write clean, tested code. Nothing else.",
)

reviewer = create_specialist(
    "reviewer",
    "You are a code reviewer. Find bugs, security issues, and logic errors. "
    "Be specific. Cite line numbers.",
)


async def multi_agent_pipeline(task: str) -> AgentResult:
    messages: list[AgentMessage] = []
    total_tokens = 0
    total_tool_calls = 0

    research_result = await researcher.run(task)
    messages.append(
        AgentMessage("researcher", "coder", research_result.content, time.time())
    )
    total_tokens += research_result.tokens_used
    total_tool_calls += research_result.tool_calls

    coder_input = "\n".join(
        f"[From {m.sender}]: {m.content}" for m in messages if m.recipient == "coder"
    )
    code_result = await coder.run(coder_input)
    messages.append(
        AgentMessage("coder", "reviewer", code_result.content, time.time())
    )
    total_tokens += code_result.tokens_used
    total_tool_calls += code_result.tool_calls

    reviewer_input = "\n".join(
        f"[From {m.sender}]: {m.content}" for m in messages if m.recipient == "reviewer"
    )
    review_result = await reviewer.run(reviewer_input)
    messages.append(
        AgentMessage("reviewer", "orchestrator", review_result.content, time.time())
    )
    total_tokens += review_result.tokens_used
    total_tool_calls += review_result.tool_calls

    return AgentResult(
        content="\n\n".join(
            f"[{m.sender} -> {m.recipient}]: {m.content}" for m in messages
        ),
        tokens_used=total_tokens,
        tool_calls=total_tool_calls,
    )


async def multi_agent_fan_out(task: str) -> AgentResult:
    messages: list[AgentMessage] = []
    total_tokens = 0
    total_tool_calls = 0

    requirements_agent = create_specialist(
        "requirements",
        "You are a requirements analyst. Extract functional and non-functional "
        "requirements. Be exhaustive.",
    )

    research_result, requirements_result = await asyncio.gather(
        researcher.run(f"Research technical approach for: {task}"),
        requirements_agent.run(f"Analyze requirements for: {task}"),
    )

    messages.append(
        AgentMessage("researcher", "coder", research_result.content, time.time())
    )
    messages.append(
        AgentMessage("requirements", "coder", requirements_result.content, time.time())
    )
    total_tokens += research_result.tokens_used + requirements_result.tokens_used
    total_tool_calls += research_result.tool_calls + requirements_result.tool_calls

    coder_input = "\n".join(
        f"[From {m.sender}]: {m.content}" for m in messages if m.recipient == "coder"
    )
    code_result = await coder.run(coder_input)
    messages.append(
        AgentMessage("coder", "reviewer", code_result.content, time.time())
    )
    total_tokens += code_result.tokens_used
    total_tool_calls += code_result.tool_calls

    review_result = await reviewer.run(code_result.content)
    total_tokens += review_result.tokens_used
    total_tool_calls += review_result.tool_calls

    return AgentResult(
        content="\n\n".join(
            f"[{m.sender} -> {m.recipient}]: {m.content}" for m in messages
        ),
        tokens_used=total_tokens,
        tool_calls=total_tool_calls,
    )


async def main() -> None:
    task = "Build a rate limiter middleware for a Python API"

    print("=== SINGLE AGENT APPROACH ===\n")
    single_result = await single_agent_approach(task)
    print(f"Tokens used: {single_result.tokens_used}")
    print(f"Tool calls: {single_result.tool_calls}")
    print("Context: everything in one window\n")

    print("=== MULTI-AGENT PIPELINE ===\n")
    pipeline_result = await multi_agent_pipeline(task)
    print(f"Tokens used: {pipeline_result.tokens_used}")
    print(f"Tool calls: {pipeline_result.tool_calls}")
    print("Context: each agent gets only what it needs\n")

    print("=== MULTI-AGENT FAN-OUT ===\n")
    fan_out_result = await multi_agent_fan_out(task)
    print(f"Tokens used: {fan_out_result.tokens_used}")
    print(f"Tool calls: {fan_out_result.tool_calls}")
    print("Context: researcher + requirements run in parallel\n")

    print("=== COMPARISON ===\n")
    print(
        f"Single agent context pollution: all {single_result.tokens_used} tokens in one window"
    )
    print(
        f"Multi-agent isolation: {pipeline_result.tokens_used} total tokens across 3 isolated windows"
    )
    print("Fan-out parallelism: research + requirements ran simultaneously")


if __name__ == "__main__":
    asyncio.run(main())
