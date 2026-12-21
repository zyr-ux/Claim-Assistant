from typing import Any

from claim_assistant.agents.adk_benchmark import build_adk_claims_agent, compare_langgraph_vs_adk


def test_build_adk_claims_agent() -> None:
    agent = build_adk_claims_agent()
    assert agent.name == "claim_assistant_adk_benchmark"
    assert len(agent.tools) == 2


def test_compare_langgraph_vs_adk_structure(monkeypatch: Any) -> None:
    def _fake_orchestrator(prompt: str, role: str = "claims_officer") -> dict[str, Any]:
        del prompt, role
        return {"route": "chat", "result": {"answer": "LangGraph reply"}}

    def _fake_adk(prompt: str) -> dict[str, Any]:
        return {"framework": "google_adk", "prompt": prompt, "answer": "ADK reply", "duration_ms": 10.0}

    monkeypatch.setattr("claim_assistant.agents.adk_benchmark.run_orchestrator", _fake_orchestrator)
    monkeypatch.setattr("claim_assistant.agents.adk_benchmark.run_adk_benchmark", _fake_adk)

    comparison = compare_langgraph_vs_adk("What is covered?")
    assert comparison["langgraph"]["framework"] == "langgraph"
    assert comparison["langgraph"]["route"] == "chat"
    assert comparison["google_adk"]["framework"] == "google_adk"
    assert comparison["google_adk"]["answer"] == "ADK reply"
