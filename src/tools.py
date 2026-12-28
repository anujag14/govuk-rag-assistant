"""Tools the agent can call. Plain functions first, LangChain wrappers second."""
import json
import re
from pathlib import Path

from langchain_core.tools import tool

THRESHOLDS_FILE = Path(__file__).resolve().parent.parent / "data" / "thresholds.json"


def load_thresholds(path=THRESHOLDS_FILE):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def salary_check(salary_gbp, new_entrant=False, thresholds=None):
    """Compare a yearly salary with the general Skilled Worker minimum.

    This checks only the general minimum figures. The job's own going rate
    may be higher, so the answer always says to confirm on GOV.UK.
    """
    t = thresholds or load_thresholds()
    limit = t["new_entrant_minimum_gbp"] if new_entrant else t["general_minimum_gbp"]
    label = "new entrant" if new_entrant else "general"
    verdict = "meets" if salary_gbp >= limit else "is below"
    return (f"A salary of £{salary_gbp:,.0f} {verdict} the {label} minimum of "
            f"£{limit:,.0f} (GOV.UK, checked {t['checked']}). {t['note']}")


def format_passages(hits):
    """Number the retrieved passages so the model can cite them."""
    return "\n\n".join(
        f"[{i}] ({c['section']}) {c['text']} (source: {c['url']})"
        for i, (c, _) in enumerate(hits, 1)) or "No relevant passages found."


def parse_salary(text):
    """Pull a salary like '£35,000' or '35k' out of a question, or None."""
    m = re.search(r"£\s?(\d[\d,]*(?:\.\d+)?)\s?(k)?|\b(\d{2,3})\s?k\b", text, re.I)
    if not m:
        return None
    if m.group(1):
        value = float(m.group(1).replace(",", ""))
        return value * 1000 if m.group(2) else value
    return float(m.group(3)) * 1000


def make_tools(retriever):
    """Build the LangChain tools, bound to a retriever."""

    @tool
    def search_guidance(query: str) -> str:
        """Search the GOV.UK Skilled Worker visa guidance. Returns numbered passages."""
        return format_passages(retriever.search(query, k=4))

    @tool
    def check_salary(salary_gbp: float, new_entrant: bool = False) -> str:
        """Check a yearly salary in GBP against the general or new-entrant minimum."""
        return salary_check(salary_gbp, new_entrant)

    return [search_guidance, check_salary]
