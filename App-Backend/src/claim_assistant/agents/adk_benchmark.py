import asyncio
import time
from typing import Any

from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.genai import types

from claim_assistant.agents.orchestrator_agent.orchestrator_graph import run_orchestrator
from claim_assistant.config.settings import GEMINI_CHAT_MODEL
from claim_assistant.tools.claims import get_claim_details
from claim_assistant.tools.knowledge import search_knowledge


def build_adk_claims_agent(model_name: str = GEMINI_CHAT_MODEL) -> Agent:
    return Agent(
        name="claim_assistant_adk_benchmark",
        model=model_name,
        description="Motor claims assistant using claim lookup and knowledge search tools.",
        instruction=(
            "You are Claim Assistant, an internal motor claims assistant for Northstar Assurance. "
            "Use get_claim_details for specific claim IDs and search_knowledge for policy or SOP questions. "
            "Cite document_id values when answering from search_knowledge."
        ),
        tools=[get_claim_details, search_knowledge],
    )


async def _run_adk_async(prompt: str, user_id: str, session_id: str, agent: Agent) -> str:
    runner = InMemoryRunner(agent=agent, app_name="claim_assistant_adk_benchmark")
    await runner.session_service.create_session(
        app_name="claim_assistant_adk_benchmark",
        user_id=user_id,
        session_id=session_id,
    )
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    final_parts: list[str] = []
    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=content):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if getattr(part, "text", None):
                    final_parts.append(str(part.text))
    return "\n".join(final_parts).strip()


def run_adk_benchmark(
    prompt: str,
    user_id: str = "benchmark_user",
    session_id: str = "benchmark_session",
    model_name: str = GEMINI_CHAT_MODEL,
) -> dict[str, Any]:
    start = time.perf_counter()
    agent = build_adk_claims_agent(model_name=model_name)
    answer = asyncio.run(_run_adk_async(prompt=prompt, user_id=user_id, session_id=session_id, agent=agent))
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "framework": "google_adk",
        "prompt": prompt,
        "answer": answer,
        "duration_ms": duration_ms,
    }


def compare_langgraph_vs_adk(prompt: str, role: str = "claims_officer") -> dict[str, Any]:
    lg_start = time.perf_counter()
    lg_result = run_orchestrator(prompt=prompt, role=role)
    lg_duration_ms = round((time.perf_counter() - lg_start) * 1000, 2)

    adk_result = run_adk_benchmark(prompt=prompt)
    return {
        "langgraph": {
            "framework": "langgraph",
            "route": lg_result.get("route"),
            "result": lg_result.get("result"),
            "duration_ms": lg_duration_ms,
        },
        "google_adk": adk_result,
    }
