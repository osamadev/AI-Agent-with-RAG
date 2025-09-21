from __future__ import annotations
from datetime import datetime, timezone
from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class AnswerResponse(BaseModel):
    """Structured output for Q&A answers with citations."""
    question: str = Field(..., description="The original user question")
    answer: str = Field(..., description="The generated answer text")
    sources: List[str] = Field(default_factory=list, description="List of source document IDs used")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0 and 1")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="When the response was generated")


class UserIntent(BaseModel):
    """Structured output for intent classification."""
    intent_type: Literal["qa", "summarization", "calculation", "unknown"] = Field(...)
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0 and 1")
    reasoning: str = Field(..., description="Explanation for the classification")


class CalculationResponse(BaseModel):
    """Structured output for calculation agent results."""
    expression: str = Field(..., description="Mathematical expression that was evaluated")
    result: float = Field(..., description="Numeric result of the expression")
    steps: List[str] = Field(default_factory=list, description="Step-by-step explanation")
    explanation: str = Field(..., description="Clear textual explanation of the calculation")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0 and 1")


class SummaryResponse(BaseModel):
    """Structured output for summarization results."""
    summary: str
    key_points: List[str] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0 and 1")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ConversationTurn(BaseModel):
    """Record of a single conversation turn for memory."""
    user_input: str
    agent_intent: Literal["qa", "summarization", "calculation", "unknown"]
    agent_response_text: str
    tools_used: List[str] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    session_id: Optional[str] = None
    user_id: Optional[str] = None
