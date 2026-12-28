from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.agent import run_agent, run_rule_router
from src.retrieve import Retriever
from src.tools import parse_salary, salary_check

CHUNKS = [
    {"id": "0", "url": "https://x.gov.uk/a", "title": "A", "section": "Salary",
     "text": "The minimum salary threshold depends on the job and the applicant."},
    {"id": "1", "url": "https://x.gov.uk/b", "title": "B", "section": "English",
     "text": "You must prove your knowledge of English to a set level."},
]
LIMITS = {"general_minimum_gbp": 41700, "new_entrant_minimum_gbp": 33400,
          "checked": "test", "note": "Check GOV.UK."}


def test_salary_check_general_and_new_entrant():
    assert "is below" in salary_check(35000, False, LIMITS)
    assert "meets" in salary_check(35000, True, LIMITS)
    assert "meets" in salary_check(45000, False, LIMITS)


def test_parse_salary_formats():
    assert parse_salary("is £35,000 enough?") == 35000
    assert parse_salary("what about 38k") == 38000
    assert parse_salary("how do I apply") is None


def test_router_refuses_off_topic():
    out = run_rule_router("How do I bake a chocolate cake?", Retriever(CHUNKS))
    assert out["answer"].startswith("I could not find")


def test_router_calls_salary_tool_when_asked():
    out = run_rule_router("Is a salary of £30,000 a problem for the threshold?",
                          Retriever(CHUNKS))
    assert out["tools_used"] == ["search_guidance", "check_salary"]


class FakeToolModel(GenericFakeChatModel):
    """Fake chat model that accepts tools, so the agent loop runs offline."""

    def bind_tools(self, tools, **kwargs):
        return self


def test_llm_agent_loop_with_fake_model():
    call = AIMessage(content="", tool_calls=[
        {"name": "search_guidance", "args": {"query": "English level"}, "id": "t1"}])
    final = AIMessage(content="You must prove your English [1].")
    model = FakeToolModel(messages=iter([call, final]))
    out = run_agent("What English level do I need?", Retriever(CHUNKS), model=model)
    assert out["mode"] == "agent"
    assert out["tools_used"] == ["search_guidance"]
    assert "English" in out["answer"]
