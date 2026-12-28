"""A small tool-using agent on top of the RAG assistant.

With a language model configured (LLM_BACKEND=openai or ollama) a LangChain
agent decides which tool to call. Without one, a simple rule-based router
calls the same tools, so the app and the tests run with no API key.
"""
import os

from src.answer import REFUSAL, SYSTEM_RULES
from src.tools import format_passages, make_tools, parse_salary, salary_check

AGENT_RULES = (
    SYSTEM_RULES + " You have two tools: search_guidance (look things up) and "
    "check_salary (compare a salary with the minimum). Always search before "
    "answering. For salary questions, also call check_salary.")
SALARY_WORDS = ("salary", "paid", "pay ", "threshold", "earn", "£")


def get_chat_model():
    """Return a LangChain chat model, or None if no model is configured."""
    backend = os.getenv("LLM_BACKEND", "none").lower()
    if backend == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    if backend == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.2"), temperature=0)
    return None


def run_rule_router(question, retriever, min_score=0.12):
    """No-model path: always search, and add a salary check if one is asked."""
    hits = retriever.search(question, k=4)
    if not hits or hits[0][1] < min_score:
        return {"answer": REFUSAL, "tools_used": ["search_guidance"], "mode": "rules"}
    used = ["search_guidance"]
    parts = []
    salary = parse_salary(question)
    if salary and any(w in question.lower() for w in SALARY_WORDS):
        used.append("check_salary")
        parts.append(salary_check(salary, "new entrant" in question.lower()))
    parts.append(format_passages(hits[:3]))
    return {"answer": "\n\n".join(parts), "tools_used": used, "mode": "rules"}


def run_llm_agent(question, retriever, model):
    """Model path: a LangChain agent chooses the tools."""
    from langchain.agents import create_agent
    agent = create_agent(model, make_tools(retriever), system_prompt=AGENT_RULES)
    result = agent.invoke({"messages": [("user", question)]})
    messages = result["messages"]
    used = [call["name"] for m in messages for call in getattr(m, "tool_calls", [])]
    return {"answer": messages[-1].content, "tools_used": used, "mode": "agent"}


def run_agent(question, retriever, model=None):
    question = (question or "").strip()[:500]
    model = model or get_chat_model()
    if model is None:
        return run_rule_router(question, retriever)
    return run_llm_agent(question, retriever, model)
