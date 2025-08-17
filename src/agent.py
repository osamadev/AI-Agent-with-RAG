from __future__ import annotations
import os
import json
from typing import Any, Dict, List, Optional, TypedDict, Literal, Annotated

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, AnyMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from .schemas import (
    UserIntent,
    AnswerResponse,
    CalculationResponse,
    SummaryResponse,
    ConversationTurn,
)
from .prompts import get_intent_classification_prompt, get_chat_prompt_template
from .retrieval import get_retriever
from .tools import create_calculator_tool

load_dotenv()


MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
INDEX_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "sessions", "index"))


class AgentState(TypedDict, total=False):
    user_input: str
    intent: UserIntent
    next_step: Literal["qa_agent", "summarization_agent", "calculation_agent", "end"]
    conversation_history: List[ConversationTurn]
    conversation_summary: str
    active_documents: List[str]
    current_response: Dict[str, Any]
    tools_used: List[str]
    session_id: str
    user_id: str


def _format_history_for_prompt(history: List[ConversationTurn]) -> str:
    lines = []
    for t in history[-10:]:  # last 10 turns
        lines.append(f"[{t.timestamp.isoformat()}] USER: {t.user_input}")
        lines.append(f"[{t.timestamp.isoformat()}] ASSISTANT: {t.agent_response_text}")
    return "\n".join(lines) if lines else "(no prior history)"


def classify_intent(state: AgentState) -> AgentState:
    """Use structured output to classify intent and set next_step."""
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
    prompt = get_intent_classification_prompt()
    history_str = _format_history_for_prompt(state.get("conversation_history", []))

    # Format the prompt with the actual values
    formatted_prompt = prompt.format(
        user_input=state["user_input"],
        conversation_history=history_str
    )

    structured = llm.with_structured_output(UserIntent)
    result: UserIntent = structured.invoke(formatted_prompt)

    # Fallback: determine next step
    mapping = {
        "qa": "qa_agent",
        "summarization": "summarization_agent",
        "calculation": "calculation_agent",
    }
    next_step = mapping.get(result.intent_type, "qa_agent")

    state["intent"] = result
    state["next_step"] = next_step  
    return state


def qa_agent(state: AgentState) -> AgentState:
    """Retrieve context and answer with citations via structured output."""
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
    retriever = get_retriever(data_dir=DATA_DIR, index_dir=INDEX_DIR, embed_model=EMBED_MODEL)

    docs = retriever.invoke(state["user_input"])
    context = []
    source_ids: List[str] = []
    for d in docs:
        cid = str(d.metadata.get("id", d.metadata.get("source", "unknown")))
        source_ids.append(cid)
        context.append(f"[{cid}]\n{d.page_content}")

    chat_prompt = get_chat_prompt_template("qa")
    messages = chat_prompt.format_messages(chat_history=[],
                                           user_input=f"Context:\n\n{chr(10).join(context)}\n\nQuestion: {state['user_input']}")

    structured = llm.with_structured_output(AnswerResponse)
    answer: AnswerResponse = structured.invoke(messages)

    # Ensure sources are populated
    if not answer.sources:
        answer.sources = list(dict.fromkeys(source_ids))

    state["current_response"] = answer.model_dump()
    state["active_documents"] = answer.sources
    return state


def summarization_agent(state: AgentState) -> AgentState:
    """Summarize relevant documents."""
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
    retriever = get_retriever(data_dir=DATA_DIR, index_dir=INDEX_DIR, embed_model=EMBED_MODEL)

    docs = retriever.invoke(state["user_input"])
    context = []
    source_ids: List[str] = []
    for d in docs:
        cid = str(d.metadata.get("id", d.metadata.get("source", "unknown")))
        source_ids.append(cid)
        context.append(f"[{cid}]\n{d.page_content}")

    chat_prompt = get_chat_prompt_template("summarization")
    messages = chat_prompt.format_messages(chat_history=[],
                                           user_input=f"Context:\n\n{chr(10).join(context)}\n\nTask: {state['user_input']}")

    structured = llm.with_structured_output(SummaryResponse)
    summary: SummaryResponse = structured.invoke(messages)

    if not summary.sources:
        summary.sources = list(dict.fromkeys(source_ids))

    # Convert to a unified response envelope for memory
    unified = {
        "type": "summary",
        "summary": summary.summary,
        "key_points": summary.key_points,
        "sources": summary.sources,
        "confidence": summary.confidence,
        "timestamp": summary.timestamp.isoformat(),
    }
    state["current_response"] = unified
    state["active_documents"] = summary.sources
    return state


def calculation_agent(state: AgentState) -> AgentState:
    """Perform a calculation with a clear explanation and structured output."""
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
    calc_tool = create_calculator_tool()

    # Ask the model to (1) extract or format an expression, (2) explain steps
    prompt = get_chat_prompt_template("calculation")
    tool_instructions = (
        "If the user asks to calculate something, return a single arithmetic expression on one line "
        "that we can feed to the calculator tool. Use only +, -, *, /, //, %, **, and parentheses."
    )
    messages = prompt.format_messages(
        chat_history=[],
        user_input=f"{state['user_input']}\n\n{tool_instructions}"
    )

    # Let the LLM propose an expression in plain text
    expr_msg = llm.invoke(messages)
    expression = (expr_msg.content or "").strip().splitlines()[0]
    tool_output = calc_tool.invoke({"expression": expression})

    # Build a clear explanation prompt including the tool result
    explain_messages = [
        AIMessage(content=f"Expression: {expression}\nToolOutput: {tool_output}\n"
                          f"Explain step-by-step how the result is obtained.")
    ]
    structured = llm.with_structured_output(CalculationResponse)
    response: CalculationResponse = structured.invoke(explain_messages)

    # Ensure expression and confidence are set
    if not getattr(response, "expression", None):
        response.expression = expression  
    if not getattr(response, "confidence", None):
        response.confidence = 0.8  

    state["current_response"] = response.model_dump()
    state.setdefault("tools_used", [])
    state["tools_used"].append("calculator")
    return state


def add_user_message(state: AgentState) -> AgentState:
    """Add user message to the conversation."""
    return state

def update_memory(state: AgentState) -> AgentState:
    """Append the current turn to conversation history and finalize."""
    conversation: List[ConversationTurn] = state.get("conversation_history", [])
    # Build a text response for memory
    resp_text = ""
    if state.get("current_response"):
        r = state["current_response"]
        resp_text = r.get("answer") or r.get("summary") or r.get("explanation") or json.dumps(r)

    turn = ConversationTurn(
        user_input=state["user_input"],
        agent_intent=state["intent"].intent_type if state.get("intent") else "unknown",
        agent_response_text=resp_text,
        tools_used=state.get("tools_used", []),
        sources=state.get("active_documents", []),
        session_id=state.get("session_id"),
        user_id=state.get("user_id"),
    )
    conversation.append(turn)
    state["conversation_history"] = conversation
    
    state["next_step"] = "end"  
    return state


def create_workflow() -> Any:
    """Create and compile the LangGraph workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("add_user_message", add_user_message)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("qa_agent", qa_agent)
    graph.add_node("summarization_agent", summarization_agent)
    graph.add_node("calculation_agent", calculation_agent)
    graph.add_node("update_memory", update_memory)

    graph.set_entry_point("add_user_message")
    graph.add_edge("add_user_message", "classify_intent")
    
    # Conditional edges from classifier based on next_step
    def route_to_agent(state: AgentState) -> str:
        return state.get("next_step", "qa_agent")
    
    graph.add_conditional_edges(
        "classify_intent",
        route_to_agent,
        {
            "qa_agent": "qa_agent",
            "summarization_agent": "summarization_agent", 
            "calculation_agent": "calculation_agent",
        }
    )

    # Each agent → update_memory
    graph.add_edge("qa_agent", "update_memory")
    graph.add_edge("summarization_agent", "update_memory")
    graph.add_edge("calculation_agent", "update_memory")

    # Final
    graph.add_edge("update_memory", END)

    app = graph.compile()
    return app
