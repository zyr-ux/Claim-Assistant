from pathlib import Path
from typing import Any, cast

from langgraph.graph import END, START, StateGraph

from claim_assistant.agents.assessment_agent.routing import route_after_assessment, route_after_load
from claim_assistant.agents.assessment_agent.state import ClaimAssessmentState
from claim_assistant.config.database import get_checkpointer


def build_claim_graph(checkpointer: Any = None, *, db_path: Path | None = None):
    from claim_assistant.agents.assessment_agent.nodes import (
        assessment_agent_node,
        assessment_tools_node,
        calculate_estimate_node,
        check_policy_node,
        finalize_assessment_node,
        force_finalize_assessment_node,
        human_review_node,
        load_claim_node,
        prepare_assessment_chat_node,
        route_assessment_tools,
    )

    graph = StateGraph(cast(Any, ClaimAssessmentState))
    graph.add_node("load_claim", load_claim_node)
    graph.add_node("check_policy", check_policy_node)
    graph.add_node("calculate_estimate", calculate_estimate_node)
    graph.add_node("prepare_assessment_chat", prepare_assessment_chat_node)
    graph.add_node("assessment_agent", assessment_agent_node)
    graph.add_node("assessment_tools", assessment_tools_node)
    graph.add_node("force_finalize", force_finalize_assessment_node)
    graph.add_node("finalize_assessment", finalize_assessment_node)
    graph.add_node("human_review", human_review_node)

    graph.add_edge(START, "load_claim")
    graph.add_conditional_edges(
        "load_claim", route_after_load, {"check_policy": "check_policy", "finalize": "finalize_assessment"}
    )
    graph.add_edge("check_policy", "calculate_estimate")
    graph.add_edge("calculate_estimate", "prepare_assessment_chat")
    graph.add_edge("prepare_assessment_chat", "assessment_agent")
    graph.add_conditional_edges(
        "assessment_agent",
        route_assessment_tools,
        {
            "tools": "assessment_tools",
            "force_finalize": "force_finalize",
            "done": "finalize_assessment",
        },
    )
    graph.add_edge("assessment_tools", "assessment_agent")
    graph.add_edge("force_finalize", "finalize_assessment")
    graph.add_conditional_edges(
        "finalize_assessment",
        route_after_assessment,
        {
            "human_review": "human_review",
            "end_complete": END,
        },
    )
    graph.add_edge("human_review", END)

    saver = checkpointer
    if saver is None:
        saver = get_checkpointer(db_path)
    return graph.compile(checkpointer=saver)
