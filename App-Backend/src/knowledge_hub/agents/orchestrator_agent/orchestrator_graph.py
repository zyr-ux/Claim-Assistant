import operator
import re
from typing import Annotated, Any, cast

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from knowledge_hub.agents.assessment_agent.assessment_graph import _DEFAULT_CHECKPOINTER, build_claim_graph
from knowledge_hub.agents.assessment_agent.state import build_initial_claim_state
from knowledge_hub.agents.chat_agent.chat_graph import build_chat_graph
from knowledge_hub.agents.guardrails import validate_user_input
from knowledge_hub.agents.orchestrator_agent.prompts import ORCHESTRATOR_ROUTING_PROMPT, ORCHESTRATOR_SYSTEM_PROMPT
from knowledge_hub.config.settings import GEMINI_CHAT_MODEL
from knowledge_hub.schemas.agents import RouteDecision

ORCHESTRATOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", ORCHESTRATOR_ROUTING_PROMPT),
        ("human", "{prompt}"),
    ]
)


class OrchestratorState(TypedDict):
    prompt: str
    role: str
    top_k: int
    source_types: list[str] | None
    session_id: str | None
    thread_id: str
    claim_id: str | None
    allow_assessment: bool
    system_prompt: str
    route: str
    result: dict[str, Any]
    events: Annotated[list[str], operator.add]


def input_guardrail_node(state: OrchestratorState) -> dict[str, Any]:
    prompt = state.get("prompt", "")
    is_valid, reason = validate_user_input(prompt)
    if not is_valid:
        return {
            "route": "blocked",
            "result": {
                "question": prompt,
                "answer": reason,
                "citations": [],
                "retrieved_count": 0,
            },
            "events": ["guardrail:input_blocked"],
        }
    return {"events": ["guardrail:input_passed"]}


def route_after_guardrail(state: OrchestratorState) -> str:
    if state.get("route") == "blocked":
        return "blocked"
    return "route"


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
    structured_llm = llm.with_structured_output(RouteDecision, method="json_schema")
    decision = cast(RouteDecision, structured_llm.invoke(messages))
    if decision.route == "claim_assessment":
        routed_state: dict[str, Any] = {
            "route": "claim_assessment",
            "events": ["routed:claim_assessment"],
        }
        if decision.claim_id:
            routed_state["claim_id"] = decision.claim_id
        return routed_state
    return {
        "route": "chat",
        "events": ["routed:chat"],
    }


def route_after_classify(state: OrchestratorState) -> str:
    if state.get("route") == "claim_assessment":
        return "claim_agent"
    return "chat_agent"


def chat_agent_node(state: OrchestratorState) -> dict[str, Any]:
    chat_graph = build_chat_graph()
    thread_id = state.get("session_id") or state.get("thread_id", "default")
    system_prompt = state.get("system_prompt") or ORCHESTRATOR_SYSTEM_PROMPT
    chat_result = chat_graph.invoke(
        {
            "question": state["prompt"],
            "role": state.get("role", "claims_officer"),
            "top_k": state.get("top_k", 5),
            "source_types": state.get("source_types"),
            "session_id": state.get("session_id"),
            "system_prompt": system_prompt,
            "history_text": "",
            "chunks": [],
            "answer": "",
            "citations": [],
            "retrieved_count": 0,
            "step_count": 0,
            "max_steps": 6,
            "consecutive_tool_errors": 0,
            "seen_tool_calls": [],
        },
        config={"configurable": {"thread_id": thread_id}, "recursion_limit": 20},
    )
    return {
        "result": {
            "question": state["prompt"],
            "answer": chat_result.get("answer", ""),
            "citations": chat_result.get("citations", []),
            "retrieved_count": chat_result.get("retrieved_count", 0),
        },
        "events": ["chat_completed"],
    }


def claim_agent_node(state: OrchestratorState) -> dict[str, Any]:
    claim_id = state.get("claim_id") or ""
    if state.get("allow_assessment") is False:
        target = ""
        if claim_id:
            target = f" for {claim_id}"
        return {
            "result": {
                "question": state["prompt"],
                "answer": (
                    f"Claim assessment{target} requires the full assessment workflow and human review. "
                    "Please switch to the Assessment tab to run it."
                ),
                "citations": [],
                "retrieved_count": 0,
            },
            "events": ["redirected:assessment_tab"],
        }

    claim_graph = build_claim_graph(checkpointer=_DEFAULT_CHECKPOINTER)
    thread_id = state.get("thread_id", "default")
    system_prompt = state.get("system_prompt") or ORCHESTRATOR_SYSTEM_PROMPT
    initial_state = build_initial_claim_state(
        claim_id=claim_id,
        role=state.get("role", "claims_officer"),
        max_steps=10,
        system_prompt=system_prompt,
    )
    claim_result = claim_graph.invoke(
        initial_state,
        config={"configurable": {"thread_id": thread_id}, "recursion_limit": 25},
    )
    return {
        "result": claim_result,
        "events": ["claim_assessment_completed"],
    }


def build_orchestrator_graph(checkpointer: MemorySaver | None = None):
    graph = StateGraph(cast(Any, OrchestratorState))
    graph.add_node("input_guardrail", input_guardrail_node)
    graph.add_node("route", route_node)
    graph.add_node("chat_agent", chat_agent_node)
    graph.add_node("claim_agent", claim_agent_node)

    graph.add_edge(START, "input_guardrail")
    graph.add_conditional_edges(
        "input_guardrail",
        route_after_guardrail,
        {
            "blocked": END,
            "route": "route",
        },
    )
    graph.add_conditional_edges(
        "route",
        route_after_classify,
        {
            "chat_agent": "chat_agent",
            "claim_agent": "claim_agent",
        },
    )
    graph.add_edge("chat_agent", END)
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
    top_k: int = 5,
    source_types: list[str] | None = None,
    allow_assessment: bool = True,
) -> dict[str, Any]:
    compiled = build_orchestrator_graph()
    result = compiled.invoke(
        {
            "prompt": prompt,
            "role": role,
            "top_k": top_k,
            "source_types": source_types,
            "session_id": session_id,
            "thread_id": thread_id,
            "claim_id": claim_id,
            "allow_assessment": allow_assessment,
            "system_prompt": ORCHESTRATOR_SYSTEM_PROMPT,
            "route": "",
            "result": {},
            "events": [],
        },
        config={"configurable": {"thread_id": thread_id}, "recursion_limit": 25},
    )
    return {
        "route": result.get("route", ""),
        "result": result.get("result", {}),
        "events": result.get("events", []),
    }
