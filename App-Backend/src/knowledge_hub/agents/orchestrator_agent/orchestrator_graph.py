import operator
import re
from typing import Annotated, Any, cast

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from knowledge_hub.agents.qa_agent.qa_graph import build_qa_graph
from knowledge_hub.config.settings import GEMINI_CHAT_MODEL
from knowledge_hub.agents.assessment_agent.assessment_graph import _DEFAULT_CHECKPOINTER, build_claim_graph

ORCHESTRATOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are the KnowledgeHub router. Classify the user request as either "
            "'claim_assessment' (when assessing a specific claim ID like CLM-1001) or 'qa' "
            "(for general policy, SOP, or historical questions). Reply with ONLY one word: "
            "claim_assessment or qa.",
        ),
        ("human", "{prompt}"),
    ]
)


class OrchestratorState(TypedDict):
    prompt: str
    role: str
    session_id: str | None
    thread_id: str
    claim_id: str | None
    route: str
    result: dict[str, Any]
    events: Annotated[list[str], operator.add]


def _extract_claim_id(text: str) -> str | None:
    match = re.search(r"\bCLM-\d+\b", text.upper())
    if match:
        return match.group(0)
    return None


def route_node(state: OrchestratorState) -> dict[str, Any]:
    explicit_claim_id = state.get("claim_id")
    if explicit_claim_id:
        return {
            "claim_id": explicit_claim_id,
            "route": "claim_assessment",
            "events": ["routed:claim_assessment"],
        }

    detected_claim_id = _extract_claim_id(state["prompt"])
    if detected_claim_id:
        return {
            "claim_id": detected_claim_id,
            "route": "claim_assessment",
            "events": ["routed:claim_assessment"],
        }

    llm = ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL, temperature=0)
    messages = ORCHESTRATOR_PROMPT.format_messages(prompt=state["prompt"])
    response = llm.invoke(messages)
    decision = str(getattr(response, "content", response)).strip().lower()
    if "claim_assessment" in decision:
        return {
            "route": "claim_assessment",
            "events": ["routed:claim_assessment"],
        }
    return {
        "route": "qa",
        "events": ["routed:qa"],
    }


def route_after_classify(state: OrchestratorState) -> str:
    if state.get("route") == "claim_assessment":
        return "claim_agent"
    return "qa_agent"


def qa_agent_node(state: OrchestratorState) -> dict[str, Any]:
    qa_graph = build_qa_graph()
    thread_id = state.get("session_id") or state.get("thread_id", "default")
    qa_result = qa_graph.invoke(
        {
            "question": state["prompt"],
            "role": state.get("role", "claims_officer"),
            "top_k": 5,
            "source_types": None,
            "session_id": state.get("session_id"),
            "history_text": "",
            "chunks": [],
            "answer": "",
            "citations": [],
            "retrieved_count": 0,
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    return {
        "result": {
            "question": state["prompt"],
            "answer": qa_result.get("answer", ""),
            "citations": qa_result.get("citations", []),
            "retrieved_count": qa_result.get("retrieved_count", 0),
        },
        "events": ["qa_completed"],
    }


def claim_agent_node(state: OrchestratorState) -> dict[str, Any]:
    claim_graph = build_claim_graph(checkpointer=_DEFAULT_CHECKPOINTER)
    claim_id = state.get("claim_id") or ""
    thread_id = state.get("thread_id", "default")
    claim_result = claim_graph.invoke(
        {
            "claim_id": claim_id,
            "role": state.get("role", "claims_officer"),
            "step_count": 0,
            "max_steps": 10,
            "claim": None,
            "policy_check": None,
            "estimate": None,
            "policy_findings": None,
            "evidence_findings": None,
            "recommendation": "",
            "summary": "",
            "citations": [],
            "human_decision": None,
            "events": [],
            "error": None,
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    return {
        "result": claim_result,
        "events": ["claim_assessment_completed"],
    }


def build_orchestrator_graph(checkpointer: MemorySaver | None = None):
    graph = StateGraph(cast(Any, OrchestratorState))
    graph.add_node("route", route_node)
    graph.add_node("qa_agent", qa_agent_node)
    graph.add_node("claim_agent", claim_agent_node)

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        route_after_classify,
        {
            "qa_agent": "qa_agent",
            "claim_agent": "claim_agent",
        },
    )
    graph.add_edge("qa_agent", END)
    graph.add_edge("claim_agent", END)

    saver = checkpointer
    if saver is None:
        saver = _DEFAULT_CHECKPOINTER
    return graph.compile(checkpointer=saver)


def run_orchestrator(
    prompt: str,
    role: str = "claims_officer",
    session_id: str | None = None,
    thread_id: str = "default",
    claim_id: str | None = None,
) -> dict[str, Any]:
    compiled = build_orchestrator_graph()
    result = compiled.invoke(
        {
            "prompt": prompt,
            "role": role,
            "session_id": session_id,
            "thread_id": thread_id,
            "claim_id": claim_id,
            "route": "",
            "result": {},
            "events": [],
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    return {
        "route": result.get("route", ""),
        "result": result.get("result", {}),
        "events": result.get("events", []),
    }
