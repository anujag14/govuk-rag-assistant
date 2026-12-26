"""Find the chunks most relevant to a question (TF-IDF search)."""
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CHUNKS_FILE = Path(__file__).resolve().parent.parent / "data" / "chunks.jsonl"


def load_chunks(path=CHUNKS_FILE):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        texts = [f"{c['section']} {c['text']}" for c in chunks]
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, question, k=4):
        """Return up to k (chunk, score) pairs, best first."""
        if not question.strip():
            return []
        q = self.vectorizer.transform([question])
        scores = cosine_similarity(q, self.matrix).ravel()
        order = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]
