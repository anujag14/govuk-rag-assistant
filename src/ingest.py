"""Download public pages, clean them and split them into small chunks."""
import json
import re
import sys
from pathlib import Path

import requests
from bs4 import BeautifulSoup

DATA = Path(__file__).resolve().parent.parent / "data"
HEADERS = {"User-Agent": "rag-assistant-portfolio-project/1.0"}


def chunk_text(text, size=180, overlap=30):
    """Split text into chunks of about `size` words that overlap a little."""
    words = text.split()
    if not words:
        return []
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def clean_html(html):
    """Return (title, [(section_heading, text), ...]) from a page."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    main = soup.find("main") or soup.body or soup
    title = (soup.title.string or "").strip() if soup.title else ""
    sections, heading, buf = [], title or "Introduction", []
    for el in main.find_all(["h1", "h2", "h3", "p", "li"]):
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
        if not text:
            continue
        if el.name in ("h1", "h2", "h3"):
            if buf:
                sections.append((heading, " ".join(buf)))
            heading, buf = text, []
        else:
            buf.append(text)
    if buf:
        sections.append((heading, " ".join(buf)))
    return title, sections


def build_chunks(url, title, sections):
    out = []
    for heading, text in sections:
        for i, piece in enumerate(chunk_text(text)):
            out.append({"id": f"{len(out)}", "url": url, "title": title,
                        "section": heading, "text": piece})
    return out


def main():
    urls = [u.strip() for u in (DATA / "urls.txt").read_text().splitlines()
            if u.strip() and not u.startswith("#")]
    all_chunks = []
    for url in urls:
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
        except requests.RequestException as exc:
            print(f"SKIPPED {url}: {exc}")
            continue
        title, sections = clean_html(r.text)
        chunks = build_chunks(url, title, sections)
        print(f"{url}: {len(chunks)} chunks")
        all_chunks.extend(chunks)
    for i, c in enumerate(all_chunks):
        c["id"] = str(i)
    out = DATA / "chunks.jsonl"
    out.write_text("\n".join(json.dumps(c) for c in all_chunks), encoding="utf-8")
    print(f"Saved {len(all_chunks)} chunks to {out}")
    if not all_chunks:
        sys.exit(1)


if __name__ == "__main__":
    main()
