import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from claim_assistant.agents.react_loop import parse_tool_message_content
from claim_assistant.config import database

_GREETING_WORDS = {"hi", "hello", "hey", "thanks", "thank you", "help"}


class FakeToolCallingLLM:
    def __init__(self, bound_tools: list[Any] | None = None, structured_schema: Any = None) -> None:
        self.bound_tools = bound_tools or []
        self.structured_schema = structured_schema

    def bind_tools(self, tools: list[Any]) -> "FakeToolCallingLLM":
        return FakeToolCallingLLM(bound_tools=tools, structured_schema=self.structured_schema)

    def with_structured_output(self, schema: Any, method: str = "json_schema") -> "FakeToolCallingLLM":
        del method
        return FakeToolCallingLLM(bound_tools=self.bound_tools, structured_schema=schema)

    def invoke(self, messages: list[BaseMessage]) -> Any:
        if self.structured_schema is not None:
            return self._handle_structured_output(messages)
        if not self.bound_tools:
            return self._handle_unbound(messages)

        tool_names: list[str] = []
        for tool_obj in self.bound_tools:
            tool_names.append(getattr(tool_obj, "name", ""))

        if "tool_get_claim_details" in tool_names:
            return self._handle_assessment_turn(messages)

        return self._handle_chat_turn(messages)

    def _handle_structured_output(self, messages: list[BaseMessage]) -> Any:
        last_text = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                last_text = str(msg.content)
                break
        match = re.search(r"\bCLM-\d+\b", last_text.upper())
        if match:
            return self.structured_schema(route="claim_assessment", claim_id=match.group(0))
        if "assess" in last_text.lower() and "claim" in last_text.lower():
            return self.structured_schema(route="claim_assessment", claim_id=None)
        return self.structured_schema(route="chat", claim_id=None)

    def _handle_unbound(self, messages: list[BaseMessage]) -> AIMessage:
        last_text = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                last_text = str(msg.content)
                break

        if "Tool limit reached" in last_text:
            return AIMessage(content="Tool limit reached. Final summary based on available tool outputs.")

        lower = last_text.lower()
        if re.search(r"\bclm-\d+\b", lower):
            return AIMessage(content="claim_assessment")
        return AIMessage(content="chat")

    def _handle_chat_turn(self, messages: list[BaseMessage]) -> AIMessage:
        tool_messages: list[ToolMessage] = []
        last_human = ""
        for msg in messages:
            if isinstance(msg, ToolMessage):
                tool_messages.append(msg)
            elif isinstance(msg, HumanMessage):
                last_human = str(msg.content)

        if tool_messages:
            last_payload = parse_tool_message_content(tool_messages[-1].content)
            if isinstance(last_payload, dict) and last_payload.get("count", 0) == 0:
                return AIMessage(content="Insufficient evidence in the available documents to answer this question.")
            return AIMessage(content="Based on the policy documents, comprehensive motor policies apply [1].")

        cleaned = last_human.strip().lower().rstrip("!.?")
        if cleaned in _GREETING_WORDS or "what can you do" in cleaned:
            return AIMessage(
                content="Hello! I am Claim Assistant, your Motor Claims Resolution Assistant. How can I help you?"
            )

        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "tool_search_knowledge",
                    "args": {"query": last_human},
                    "id": "call-qa-1",
                }
            ],
        )

    def _handle_assessment_turn(self, messages: list[BaseMessage]) -> AIMessage:
        called: dict[str, dict[str, Any]] = {}
        first_human = ""
        for msg in messages:
            if isinstance(msg, HumanMessage) and not first_human:
                first_human = str(msg.content)
            elif isinstance(msg, ToolMessage):
                payload = parse_tool_message_content(msg.content)
                if isinstance(payload, dict):
                    called[str(msg.name)] = payload

        if "tool_get_claim_details" not in called:
            match = re.search(r"\bCLM-\d+\b", first_human.upper())
            claim_id = "CLM-1001"
            if match:
                claim_id = match.group(0)
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tool_get_claim_details",
                        "args": {"claim_id": claim_id},
                        "id": "call-claim-1",
                    }
                ],
            )

        claim = called["tool_get_claim_details"]
        if not claim.get("ok"):
            return AIMessage(content=f"Claim not found: {claim.get('claim_id', '')}.")

        if "tool_lookup_policy_coverage" not in called:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tool_lookup_policy_coverage",
                        "args": {
                            "policy_number": str(claim.get("policy_number", "")),
                            "incident_date": str(claim.get("incident_date", "")),
                            "damage_type": str(claim.get("damage_type", "")),
                        },
                        "id": "call-policy-1",
                    }
                ],
            )

        if "tool_search_knowledge" not in called:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tool_search_knowledge",
                        "args": {"query": f"{claim.get('damage_type', '')} policy and SOP requirements"},
                        "id": "call-rag-1",
                    }
                ],
            )

        if "tool_calculate_repair_estimate" not in called:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tool_calculate_repair_estimate",
                        "args": {
                            "damage_type": str(claim.get("damage_type", "")),
                            "vehicle_type": str(claim.get("vehicle_type", "")),
                            "severity": str(claim.get("severity", "")),
                        },
                        "id": "call-estimate-1",
                    }
                ],
            )

        return AIMessage(
            content=f"Assessment complete for {claim.get('claim_id')} ({claim.get('damage_type')}) [1]."
        )


def make_fake_chat_model(*args: Any, **kwargs: Any) -> FakeToolCallingLLM:
    del args, kwargs
    return FakeToolCallingLLM()


@pytest.fixture
def offline_llm(monkeypatch: Any) -> None:
    monkeypatch.setattr(
        "claim_assistant.agents.orchestrator_agent.orchestrator_graph.build_chat_model",
        make_fake_chat_model,
    )
    monkeypatch.setattr(
        "claim_assistant.agents.chat_agent.chat_graph.build_chat_model",
        make_fake_chat_model,
    )
    monkeypatch.setattr(
        "claim_assistant.agents.assessment_agent.nodes.build_chat_model",
        make_fake_chat_model,
    )


@pytest.fixture(autouse=True)
def isolate_checkpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    savers: dict[str, database.SqliteSaver] = {}
    monkeypatch.setattr(database, "_CHECKPOINTERS", savers)
    monkeypatch.setattr(database, "SQLITE_DB_PATH", tmp_path / "claim_assistant.db")
    try:
        yield
    finally:
        for saver in savers.values():
            saver.conn.close()
