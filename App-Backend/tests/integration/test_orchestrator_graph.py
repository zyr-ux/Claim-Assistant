from knowledge_hub.agents.orchestrator_agent.orchestrator_graph import run_orchestrator


def test_orchestrator_routes_to_claim_agent() -> None:
    output = run_orchestrator(
        prompt="Please assess CLM-1001",
        role="claims_officer",
        thread_id="orch-claim-1001",
    )
    assert output["route"] == "claim_assessment"
    assert output["result"]["recommendation"] == "ready_for_human_review"
    assert "routed:claim_assessment" in output["events"]


def test_orchestrator_routes_to_qa_agent() -> None:
    output = run_orchestrator(
        prompt="What is the deductible for comprehensive motor policies?",
        role="claims_officer",
        thread_id="orch-qa-1",
    )
    assert output["route"] == "qa"
    assert "answer" in output["result"]
    assert "routed:qa" in output["events"]
