"""Measure retrieval and answer quality on a hand-written question set."""
import csv
import json
from pathlib import Path

from src.answer import answer
from src.retrieve import Retriever, load_chunks

ROOT = Path(__file__).resolve().parent.parent


def score_row(row, result):
    """Return a dict of checks for one question."""
    answerable = row["answerable"].strip().lower() == "yes"
    if not answerable:
        return {"answerable": False, "refused_ok": result["refused"]}
    urls = [s["url"] for s in result["sources"]]
    hit = any(row["expected_source"] in u for u in urls)
    words = [w.strip().lower() for w in row["must_contain"].split("|") if w.strip()]
    correct = all(w in result["answer"].lower() for w in words)
    return {"answerable": True, "retrieval_hit": hit, "answer_correct": correct}


def summarise(scores):
    a = [s for s in scores if s["answerable"]]
    u = [s for s in scores if not s["answerable"]]

    def rate(xs, key):
        return round(100 * sum(x[key] for x in xs) / len(xs), 1) if xs else None
    return {"n_answerable": len(a), "n_unanswerable": len(u),
            "retrieval_hit_rate_pct": rate(a, "retrieval_hit"),
            "answer_correct_pct": rate(a, "answer_correct"),
            "correct_refusal_pct": rate(u, "refused_ok")}


def main():
    retriever = Retriever(load_chunks())
    scores, skipped = [], 0
    with open(ROOT / "data" / "eval_questions.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["must_contain"].strip() == "TODO":
                skipped += 1
                continue
            scores.append(score_row(row, answer(row["question"], retriever)))
    summary = summarise(scores)
    summary["skipped_unfinished_rows"] = skipped
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "eval_results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
