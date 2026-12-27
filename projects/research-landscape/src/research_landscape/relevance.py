"""Is a paper about AI? A transparent, versioned rule over title, abstract and body.

The publication queries trade precision for recall: Europe PMC matches AI terms
anywhere in the full text, and some OpenAlex terms ("multimodal", "transformer")
have non-AI meanings. So every stored paper is judged again here, and the page
counts only papers judged ``ai``.

The rule reads the strongest evidence available. A clear AI term in the title or
abstract decides it. Otherwise, the first pages of the body decide it when the
open full text is available: a paper whose method is AI names it repeatedly in its
introduction and methods, while a passing mention appears once or twice. The
thresholds are provisional until they are measured against hand labels.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Literal

VERSION = "ai-relevance@3"  # 2: "AI-enabled" counts; 3: "AI" defined otherwise does not

Label = Literal["ai", "mention", "not_ai", "unknown"]
Basis = Literal["title", "abstract", "body", "none"]

# Terms that mean AI on their own.
CLEAR_TERMS: tuple[str, ...] = (
    "machine learning",
    "deep learning",
    "artificial intelligence",
    "neural network",
    "neural networks",
    "language model",
    "language models",
    "foundation model",
    "foundation models",
    "generative model",
    "generative models",
    "diffusion model",
    "diffusion models",
    "reinforcement learning",
    "graph neural network",
    "self-supervised",
    "contrastive learning",
    "convolutional",
    "natural language processing",
    "computer vision",
    "random forest",
    "gradient boosting",
    "support vector machine",
    "transformer model",
    "transformer-based",
    "vision transformer",
    "protein language model",
    "virtual cell",
    "LLM",
    "LLMs",
    "AI",
)
_CASE_SENSITIVE = {"LLM", "LLMs", "AI"}  # "ai" and "llm" in lower case are noise

# Body mentions of clear terms needed to call a paper AI, and to call it a mention.
BODY_AI_MIN = 3
BODY_MENTION_MIN = 1
EXCERPT_WORDS = 1500  # about two printed pages


def _pattern(terms: tuple[str, ...], case_sensitive: bool) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    flags = 0 if case_sensitive else re.IGNORECASE
    # Phrases must not sit inside a longer hyphenated word. "AI" and "LLM" may
    # start one ("AI-enabled", "LLM-based"), which is how titles often use them.
    after = r"(?!\w)" if case_sensitive else r"(?![\w-])"
    return re.compile(rf"(?<![\w-])(?:{alternatives}){after}", flags)


_CLEAR = _pattern(tuple(t for t in CLEAR_TERMS if t not in _CASE_SENSITIVE), False)
_CLEAR_CASED = _pattern(tuple(_CASE_SENSITIVE), True)


# "aromatase inhibitor (AI)": clinical papers define AI as other things.
_AI_DEFINED = re.compile(r"((?:[A-Za-z-]+\s+){1,4})\(AIs?\)")


def _ai_means_something_else(text: str) -> bool:
    meanings = [m.group(1).lower() for m in _AI_DEFINED.finditer(text)]
    return bool(meanings) and not any("artificial intelligence" in m for m in meanings)


def hits(text: str) -> int:
    """Number of clear AI terms in ``text``.

    Bare "AI" is not counted when the text defines the abbreviation as
    something other than artificial intelligence.
    """
    cased = _CLEAR_CASED.findall(text)
    if _ai_means_something_else(text):
        cased = [c for c in cased if not c.startswith("AI")]
    return len(_CLEAR.findall(text)) + len(cased)


@dataclass(frozen=True)
class Relevance:
    label: Label
    basis: Basis
    hits: int  # clear-term hits in the text that decided it


def judge(title: str, abstract: str, excerpt: str | None) -> Relevance:
    """Label one paper from its title, abstract and (optional) body excerpt."""
    if (n := hits(title)) > 0:
        return Relevance("ai", "title", n)
    if (n := hits(abstract)) > 0:
        return Relevance("ai", "abstract", n)
    if excerpt:
        n = hits(excerpt)
        if n >= BODY_AI_MIN:
            return Relevance("ai", "body", n)
        return Relevance("mention" if n >= BODY_MENTION_MIN else "not_ai", "body", n)
    if abstract.strip():
        return Relevance("not_ai", "abstract", 0)
    return Relevance("unknown", "none", 0)


# --- body excerpts from PMC article XML (JATS) ------------------------------------

_SKIP = {
    "fig",
    "table-wrap",
    "disp-formula",
    "supplementary-material",
    "fn",
    "ref-list",
    "ack",
}


def _text(element: ET.Element) -> list[str]:
    """Running text of ``element``, leaving out figures, tables and formulas."""
    if element.tag in _SKIP or element.tag.startswith("{"):  # MathML and friends
        return [element.tail or ""]
    parts = [element.text or ""]
    for child in element:
        parts += _text(child)
    parts.append(element.tail or "")
    return parts


def excerpts_from_jats(xml: bytes, words: int = EXCERPT_WORDS) -> dict[str, str]:
    """The first ``words`` words of each article body, keyed by PMCID.

    Articles without a body (PMC withholds it for some licences) are left out.
    """
    root = ET.fromstring(xml)
    articles = [root] if root.tag == "article" else root.findall("article")
    found: dict[str, str] = {}
    for article in articles:
        pmcid = next(
            (
                (e.text or "").strip()
                for e in article.iter("article-id")
                if e.get("pub-id-type") == "pmcid"
            ),
            "",
        )
        body = article.find("body")
        if not pmcid or body is None:
            continue
        text = " ".join(" ".join(_text(body)).split()[:words])
        if text:
            found[pmcid if pmcid.startswith("PMC") else f"PMC{pmcid}"] = text
    return found
