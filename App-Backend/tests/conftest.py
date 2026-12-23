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

        is_assessment = False
        for msg in messages:
            if isinstance(msg, HumanMessage) and str(msg.content).startswith("Assess motor insurance claim"):
                is_assessment = True
                break
        if is_assessment:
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
        for message in messages:
            if isinstance(message, ToolMessage):
                payload = parse_tool_message_content(message.content)
                if isinstance(payload, dict) and payload.get("count"):
                    citation = " [1]"
                else:
                    citation = ""
                return AIMessage(content=f"Assessment complete{citation}.")
        return AIMessage(
            content="",
            tool_calls=[{"name": "tool_search_knowledge", "args": {"query": "Policy and SOP"}, "id": "call-rag-1"}],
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
def isolate_database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setattr(database, "_CHECKPOINTERS", {})
    monkeypatch.setattr(database, "_ENGINES", {})
    monkeypatch.setattr(database, "_SESSION_FACTORIES", {})
    monkeypatch.setattr(database, "SQLITE_DB_PATH", tmp_path / "claim_assistant.db")
    try:
        yield
    finally:
        for saver in database._CHECKPOINTERS.values():
            saver.conn.close()
        for engine in database._ENGINES.values():
            engine.dispose()
