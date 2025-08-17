from __future__ import annotations
import os
import json
import uuid
from typing import List

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

from .agent import create_workflow, AgentState

load_dotenv()

class DocumentAssistant:
    """High-level orchestrator around the LangGraph workflow."""

    def __init__(self, session_id: str | None = None, user_id: str | None = None):
        self.session_id = session_id or str(uuid.uuid4())
        self.user_id = user_id or "anonymous"
        self.app = create_workflow()
        self.state: AgentState = {
            "conversation_history": [],
            "conversation_summary": "",
            "active_documents": [],
            "current_response": {},
            "tools_used": [],
            "session_id": self.session_id,
            "user_id": self.user_id,
        }
        self.messages = []  # Handle messages separately from state
        self._ensure_session_dir()

    def _ensure_session_dir(self):
        sess_dir = os.path.join(os.path.dirname(__file__), "..", "sessions")
        os.makedirs(sess_dir, exist_ok=True)

    def _save_session(self):
        path = os.path.join(os.path.dirname(__file__), "..", "sessions", f"{self.session_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._jsonify_state(self.state), f, ensure_ascii=False, indent=2, default=str)

    def _jsonify_state(self, state: AgentState):
        # Convert non-serializable fields
        out = dict(state)
        out["messages"] = [m.dict() if hasattr(m, "dict") else str(m) for m in self.messages]
        out["conversation_history"] = [t.model_dump(mode="json") for t in out.get("conversation_history", [])]
        return out

    def ask(self, user_input: str) -> str:
        """Run one turn: classify → agent → memory, return assistant text response."""
        # Create a copy of the state to avoid modifying the original
        current_state = dict(self.state)
        
        # Add user message to messages
        self.messages.append(HumanMessage(content=user_input))
        
        # Inject new input
        current_state["user_input"] = user_input

        # Run the graph once (classify → agent → memory → end)
        final_state = self.app.invoke(current_state)
        self.state = final_state  # persist

        # Extract best-effort text for display
        resp = final_state.get("current_response", {})
        
        # Handle different response types
        if resp.get("type") == "summary":
            text = resp.get("summary", "")
        elif resp.get("explanation"):
            text = resp.get("explanation", "")
        elif resp.get("answer"):
            text = resp.get("answer", "")
        else:
            text = json.dumps(resp)
        
        # Add AI response to messages
        self.messages.append(AIMessage(content=text))
        
        self._save_session()
        return text
