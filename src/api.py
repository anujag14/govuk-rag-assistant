"""A small FastAPI service around the assistant: POST /ask and POST /agent."""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.answer import answer
from src.retrieve import Retriever, load_chunks

app = FastAPI(title="GOV.UK guidance assistant API")
_retriever = None


def get_retriever():
    """Build the retriever once, on first use."""
    global _retriever
    if _retriever is None:
        _retriever = Retriever(load_chunks())
    return _retriever


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question):
    return answer(body.question, get_retriever())


@app.post("/agent")
def agent(body: Question):
    return run_agent(body.question, get_retriever())
