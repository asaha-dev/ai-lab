"""Commands for AI-relevance judgments: judge papers, sample them, score the rule."""

from __future__ import annotations

import csv
import random
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from lab_publications import Publication, Scheme
from lab_storage import LocalStorage

from research_landscape import relevance
from research_landscape.fulltext import load_abstract, load_excerpt


def judge_all(
    papers: Mapping[str, Publication], storage: LocalStorage
) -> dict[str, relevance.Relevance]:
    found = {}
    for pid, paper in papers.items():
        pmcid = paper.identifiers.get(Scheme.PMCID)
        pmid = paper.identifiers.get(Scheme.PMID)
        excerpt = load_excerpt(storage, pmcid) if pmcid else None
        abstract = paper.abstract or (
            (load_abstract(storage, pmid) or "") if pmid else ""
        )
        found[pid] = relevance.judge(paper.title, abstract, excerpt)
    return found


def needs_body(papers: Mapping[str, Publication]) -> list[str]:
    """PMCIDs of papers that the title and abstract do not settle."""
    return sorted(
        pmcid
        for p in papers.values()
        if (pmcid := p.identifiers.get(Scheme.PMCID))
        and relevance.judge(p.title, p.abstract, None).label != "ai"
    )


def needs_abstract(papers: Mapping[str, Publication]) -> list[str]:
    """PMIDs of papers stored without an abstract."""
    return sorted(
        pmid
        for p in papers.values()
        if not p.abstract.strip() and (pmid := p.identifiers.get(Scheme.PMID))
    )


def summary(judged: Mapping[str, relevance.Relevance]) -> str:
    by = Counter((r.label, r.basis) for r in judged.values())
    total = len(judged)
    labels = Counter(r.label for r in judged.values())
    lines = [f"{total} papers judged with {relevance.VERSION}"]
    for label in ("ai", "mention", "not_ai", "unknown"):
        n = labels.get(label, 0)
        parts = ", ".join(
            f"{basis} {by[(label, basis)]}"
            for basis in ("title", "abstract", "body", "none")
            if by[(label, basis)]
        )
        lines.append(f"  {label:8} {n:5} ({n / total:.0%})  by {parts or '-'}")
    return "\n".join(lines)


def write_sample(
    papers: Mapping[str, Publication],
    judged: Mapping[str, relevance.Relevance],
    out: Path,
    n: int,
    seed: int,
) -> int:
    """A simple random sample to label by hand; the rule's verdict is hidden.

    Hiding the verdict keeps the labels independent of the rule being tested.
    """
    ids = sorted(judged)
    chosen = random.Random(seed).sample(ids, min(n, len(ids)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["publication_id", "title", "url", "your_label"])
        for pid in chosen:
            p = papers[pid]
            w.writerow([pid, p.title, p.url, ""])
    return len(chosen)


def score(labelled: Path, judged: Mapping[str, relevance.Relevance]) -> str:
    """Precision and recall of the rule's ``ai`` label against hand labels.

    Hand labels are ``ai`` or ``not_ai``; blank rows are skipped.
    """
    tp = fp = fn = tn = 0
    skipped = 0
    with labelled.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            truth = row["your_label"].strip().lower()
            verdict = judged.get(row["publication_id"])
            if truth not in ("ai", "not_ai") or verdict is None:
                skipped += 1
                continue
            predicted = verdict.label == "ai"
            actual = truth == "ai"
            tp += predicted and actual
            fp += predicted and not actual
            fn += actual and not predicted
            tn += not predicted and not actual
    n = tp + fp + fn + tn
    precision = f"{tp / (tp + fp):.0%} ({tp}/{tp + fp})" if tp + fp else "n/a"
    recall = f"{tp / (tp + fn):.0%} ({tp}/{tp + fn})" if tp + fn else "n/a"
    return (
        f"{n} labelled papers scored ({skipped} skipped)\n"
        f"  precision of 'ai': {precision}\n"
        f"  recall of 'ai':    {recall}\n"
        f"  labelled ai {tp + fn}, not ai {fp + tn}"
    )
