from typing import Any

from langchain_core.messages import AIMessage

from claim_assistant.agents.orchestrator_agent.orchestrator_graph import run_orchestrator
from claim_assistant.agents.react_loop import should_continue_tools


def _stub_retrieve(**kwargs: Any) -> list[dict[str, Any]]:
    del kwargs
    return [
        {
            "chunk_id": "POL-001-chunk-0",
            "text": "Comprehensive motor policy covers windscreen glass with INR 1500 deductible.",
            "metadata": {
                "document_id": "POL-001",
                "source_type": "policy",
                "title": "Comprehensive Motor Policy",
            },
        }
    ]


def _patch_retrieve(monkeypatch: Any) -> None:
    monkeypatch.setattr("claim_assistant.agents.chat_agent.chat_graph.hybrid_retrieve", _stub_retrieve)
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_retrieve)


def test_orchestrator_routes_to_claim_agent(monkeypatch: Any, offline_llm: None) -> None:
    del offline_llm
    _patch_retrieve(monkeypatch)
    output = run_orchestrator(
        prompt="Please assess CLM-1001",
        role="claims_officer",
        thread_id="orch-claim-1001",
    )
    assert output["route"] == "claim_assessment"
    assert output["result"]["recommendation"] == "ready_for_human_review"
    assert len(output["result"]["citations"]) == 1
    assert "routed:claim_assessment" in output["events"]


def test_orchestrator_routes_to_chat_agent_with_rag_tool(monkeypatch: Any, offline_llm: None) -> None:
    del offline_llm
    _patch_retrieve(monkeypatch)
    output = run_orchestrator(
        prompt="What is the deductible for comprehensive motor policies?",
        role="claims_officer",
        thread_id="orch-qa-1",
    )
    assert output["route"] == "chat"
    assert "answer" in output["result"]
    assert output["result"]["retrieved_count"] == 1
    assert len(output["result"]["citations"]) == 1
    assert "routed:chat" in output["events"]


def test_orchestrator_greeting_skips_rag_tool(monkeypatch: Any, offline_llm: None) -> None:
    del offline_llm
    _patch_retrieve(monkeypatch)
    output = run_orchestrator(
        prompt="hi",
        role="claims_officer",
        thread_id="orch-hi-1",
    )
    assert output["route"] == "chat"
    assert "Hello" in output["result"]["answer"]
    assert output["result"]["retrieved_count"] == 0
    assert output["result"]["citations"] == []


def test_orchestrator_structured_routing_redirects_when_assessment_disallowed(offline_llm: None) -> None:
    del offline_llm
    output = run_orchestrator(
        prompt="Please assess this motor claim for me",
        role="claims_officer",
        thread_id="orch-structured-redirect",
        allow_assessment=False,
    )
    assert output["route"] == "claim_assessment"
    assert "redirected:assessment_tab" in output["events"]
    assert "Assessment tab" in output["result"]["answer"]


def test_react_loop_guards_prevent_infinite_tool_loops() -> None:
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "tool_search_knowledge", "args": {"query": "test"}, "id": "c1"}],
    )

    assert (
        should_continue_tools(
            {
                "messages": [tool_call_msg],
                "step_count": 6,
                "max_steps": 6,
                "consecutive_tool_errors": 0,
                "seen_tool_calls": [],
            }
        )
        == "force_finalize"
    )
    assert (
        should_continue_tools(
            {
                "messages": [tool_call_msg],
                "step_count": 1,
                "max_steps": 6,
                "consecutive_tool_errors": 2,
                "seen_tool_calls": [],
            }
        )
        == "force_finalize"
    )
    assert (
        should_continue_tools(
            {
                "messages": [tool_call_msg],
                "step_count": 1,
                "max_steps": 6,
                "consecutive_tool_errors": 0,
                "seen_tool_calls": ['tool_search_knowledge:{"query": "test"}'],
            }
        )
        == "force_finalize"
    )
