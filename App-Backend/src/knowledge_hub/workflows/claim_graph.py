from typing import Any, cast

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from knowledge_hub.workflows.nodes import (
    calculate_estimate_node,
    check_policy_node,
    human_review_node,
    load_claim_node,
    prepare_assessment_node,
    retrieve_evidence_node,
)
from knowledge_hub.workflows.routing import route_after_assessment, route_after_load
from knowledge_hub.workflows.state import ClaimAssessmentState

_DEFAULT_CHECKPOINTER = MemorySaver()


def build_claim_graph(checkpointer: MemorySaver | None = None):
    graph = StateGraph(cast(Any, ClaimAssessmentState))
    graph.add_node("load_claim", load_claim_node)
    graph.add_node("check_policy", check_policy_node)
    graph.add_node("retrieve_evidence", retrieve_evidence_node)
    graph.add_node("calculate_estimate", calculate_estimate_node)
    graph.add_node("prepare_assessment", prepare_assessment_node)
    graph.add_node("human_review", human_review_node)

    graph.add_edge(START, "load_claim")
    graph.add_conditional_edges(
        "load_claim",
        route_after_load,
        {
            "check_policy": "check_policy",
            "end_not_found": END,
        },
    )
    graph.add_edge("check_policy", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "calculate_estimate")
    graph.add_edge("calculate_estimate", "prepare_assessment")
    graph.add_conditional_edges(
        "prepare_assessment",
        route_after_assessment,
        {
            "human_review": "human_review",
            "end_complete": END,
        },
    )
    graph.add_edge("human_review", END)

    saver = checkpointer
    if saver is None:
        saver = _DEFAULT_CHECKPOINTER
    return graph.compile(checkpointer=saver)
