"""Fetch the first pages of open-access papers from PMC, and abstracts from PubMed.

Uses NCBI E-utilities `efetch` on the PMC database, which returns article XML
for several articles per request. PMC includes the body for open-access
articles and leaves it out for the rest. Only the excerpt (about two pages of
text) is kept, in processed/paper-excerpts/<PMCID>.txt under the data root; it
is used to classify papers and is not published.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
from lab_datasets.http import RateLimiter, get
from lab_storage import LocalStorage

from research_landscape.relevance import excerpts_from_jats

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BATCH = 20
REQUEST_INTERVAL_S = 0.34  # NCBI asks for at most three requests a second without a key
TOOL = "ai-lab-research-landscape"  # identifies the client; no personal details


def excerpts_dir(storage: LocalStorage) -> Path:
    return storage.processed("paper-excerpts")


def load_excerpt(storage: LocalStorage, pmcid: str) -> str | None:
    path = excerpts_dir(storage) / f"{pmcid}.txt"
    return path.read_text(encoding="utf-8") if path.exists() else None


@dataclass(frozen=True)
class Fetched:
    requested: int
    with_body: int
    requests: int


def fetch_excerpts(
    pmcids: Sequence[str],
    storage: LocalStorage,
    http: httpx.Client,
    *,
    limiter: RateLimiter | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Fetched:
    """Fetch excerpts for PMCIDs that do not have one yet; safe to rerun."""
    folder = excerpts_dir(storage)
    folder.mkdir(parents=True, exist_ok=True)
    tried = folder / "no-body.txt"  # PMCIDs PMC returned without a body
    skip = set(tried.read_text().split()) if tried.exists() else set()
    todo = [p for p in pmcids if p not in skip and not (folder / f"{p}.txt").exists()]
    limiter = limiter or RateLimiter(REQUEST_INTERVAL_S)
    with_body = requests = 0
    for start in range(0, len(todo), BATCH):
        batch = todo[start : start + BATCH]
        resp = get(
            http,
            EFETCH,
            {
                "db": "pmc",
                "id": ",".join(p.removeprefix("PMC") for p in batch),
                "tool": TOOL,
            },
            name="NCBI efetch",
            limiter=limiter,
        )
        requests += 1
        found = excerpts_from_jats(resp.content)
        for pmcid, text in found.items():
            (folder / f"{pmcid}.txt").write_text(text, encoding="utf-8")
        with_body += len(found)
        missing = [p for p in batch if p not in found]
        if missing:
            with tried.open("a", encoding="utf-8") as f:
                f.write("\n".join(missing) + "\n")
        if progress:
            progress(min(start + BATCH, len(todo)), len(todo))
    return Fetched(len(todo), with_body, requests)


# --- abstracts from PubMed, for papers stored without one ------------------------

ABSTRACT_BATCH = 100


def abstracts_dir(storage: LocalStorage) -> Path:
    return storage.processed("paper-abstracts")


def load_abstract(storage: LocalStorage, pmid: str) -> str | None:
    path = abstracts_dir(storage) / f"{pmid}.txt"
    return path.read_text(encoding="utf-8") if path.exists() else None


def abstracts_from_pubmed(xml: bytes) -> dict[str, str]:
    """Abstract text keyed by PMID, for articles that have one."""
    found: dict[str, str] = {}
    for article in ET.fromstring(xml).iter("PubmedArticle"):
        pmid = (article.findtext(".//MedlineCitation/PMID") or "").strip()
        abstract = article.find(".//Abstract")
        text = (
            " ".join(" ".join(abstract.itertext()).split())
            if abstract is not None
            else ""
        )
        if pmid and text:
            found[pmid] = text
    return found


def fetch_abstracts(
    pmids: Sequence[str],
    storage: LocalStorage,
    http: httpx.Client,
    *,
    limiter: RateLimiter | None = None,
) -> Fetched:
    """Fetch PubMed abstracts for PMIDs not tried before; safe to rerun."""
    folder = abstracts_dir(storage)
    folder.mkdir(parents=True, exist_ok=True)
    tried = folder / "no-abstract.txt"
    skip = set(tried.read_text().split()) if tried.exists() else set()
    todo = [p for p in pmids if p not in skip and not (folder / f"{p}.txt").exists()]
    limiter = limiter or RateLimiter(REQUEST_INTERVAL_S)
    found_total = requests = 0
    for start in range(0, len(todo), ABSTRACT_BATCH):
        batch = todo[start : start + ABSTRACT_BATCH]
        resp = get(
            http,
            EFETCH,
            {"db": "pubmed", "id": ",".join(batch), "retmode": "xml", "tool": TOOL},
            name="NCBI efetch (PubMed)",
            limiter=limiter,
        )
        requests += 1
        found = abstracts_from_pubmed(resp.content)
        for pmid, text in found.items():
            (folder / f"{pmid}.txt").write_text(text, encoding="utf-8")
        found_total += len(found)
        missing = [p for p in batch if p not in found]
        if missing:
            with tried.open("a", encoding="utf-8") as f:
                f.write("\n".join(missing) + "\n")
    return Fetched(len(todo), found_total, requests)
