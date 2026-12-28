from fastapi.testclient import TestClient

from src import api
from src.retrieve import Retriever

CHUNKS = [
    {"id": "1", "url": "https://x.gov.uk/b", "title": "B", "section": "English",
     "text": "You must prove your knowledge of English to a set level."},
]
api._retriever = Retriever(CHUNKS)
client = TestClient(api.app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_and_sources():
    r = client.post("/ask", json={"question": "What English level do I need?"})
    assert r.status_code == 200
    assert r.json()["sources"]


def test_ask_refuses_off_topic():
    r = client.post("/ask", json={"question": "How do I bake a chocolate cake?"})
    assert r.json()["refused"] is True


def test_empty_question_is_rejected():
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_agent_endpoint_reports_tools():
    r = client.post("/agent", json={"question": "What English level do I need?"})
    assert "search_guidance" in r.json()["tools_used"]
