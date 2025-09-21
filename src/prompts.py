from __future__ import annotations

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder

QA_SYSTEM_PROMPT = """You are a precise document Q&A assistant.
- Answer ONLY based on the provided context.
- Cite sources using their given IDs in a "Sources: [id1, id2]" line.
- If the answer cannot be found in the context, say you don't know.
- Be concise, but accurate.
- Provide a confidence score between 0 and 1 based on how certain you are about your answer."""

SUMMARIZATION_SYSTEM_PROMPT = """You are a document summarization assistant.
- Produce a crisp summary and 3-7 key bullet points.
- Include a "Sources: [id1, id2]" line with the document IDs used.
- Do not invent facts not present in the context.
- Provide a confidence score between 0 and 1 based on how well the documents support the summary."""

CALCULATION_SYSTEM_PROMPT = """You are a careful calculation assistant.
- If the user gives an expression, evaluate it step-by-step.
- If numbers are in the context, extract them and compute as requested.
- Always explain your steps clearly and show the final result.
- Provide a confidence score between 0 and 1 based on how certain you are about the calculation."""


def get_intent_classification_prompt() -> PromptTemplate:
    """Prompt for intent classification: qa | summarization | calculation | unknown."""
    template = """
You are an intent classifier for a multi-agent assistant handling documents.
Classify the user's latest request into one of: qa, summarization, calculation, unknown.
Return a structured object with:
- intent_type (one of qa, summarization, calculation, unknown)
- confidence (0..1)
- reasoning (brief explanation)

Conversation history:
{conversation_history}

User input:
{user_input}
"""
    return PromptTemplate(
        input_variables=["user_input", "conversation_history"],
        template=template.strip()
    )


def get_chat_prompt_template(intent_type: str) -> ChatPromptTemplate:
    """Return an intent-specific chat prompt template with chat history placeholder."""
    if intent_type == "summarization":
        system = SUMMARIZATION_SYSTEM_PROMPT
    elif intent_type == "calculation":
        system = CALCULATION_SYSTEM_PROMPT
    else:
        system = QA_SYSTEM_PROMPT

    return ChatPromptTemplate.from_messages(
        [
            ("system", system),
            MessagesPlaceholder("chat_history"),
            ("human", "{user_input}"),
        ]
    )
