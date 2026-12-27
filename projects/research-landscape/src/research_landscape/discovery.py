"""Find deal announcements in press-release and news feeds, as leads for the intake.

A feed entry becomes a lead when it names a tracked pharma or biotech
organisation, uses deal language and is about AI (or also names an AI-native
or AI-research organisation). AI companies such as NVIDIA can be the partner but
not the whole lead, so their own news posts do not count. Leads are only
pointers: the intake reads the linked page itself, and nothing reaches the page
without approval. Matching is deliberately simple and visible, so a missed or
spurious lead can be traced to a name or a word.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources

import yaml
from lab_industry.schemas import Org, OrgGroup
from lab_releases import Release
from lab_releases.sources.rss import Feed

from research_landscape.relevance import hits

DEAL_WORDS = re.compile(
    r"\b(collaborat\w*|partner\w*|agreements?|licen[cs]\w*|acqui\w*|alliances?|"
    r"invest\w*|deal|joins|option to|co-develop\w*)\b",
    re.IGNORECASE,
)


def feeds() -> list[Feed]:
    text = resources.files("research_landscape").joinpath("deal_feeds.yaml")
    rows = yaml.safe_load(text.read_text(encoding="utf-8")) or []
    return [Feed(url=r["url"], source=r["source"], kind="news") for r in rows]


# Short names that are ordinary words, so they would match unrelated text.
AMBIGUOUS_SHORT = {"Generate", "Relation"}
# Names that press releases use but the profiles do not carry.
EXTRA_NAMES: dict[str, tuple[str, ...]] = {
    "roche": ("Roche", "Genentech"),
    "merck": ("MSD",),
    "jnj": ("Janssen",),
    "ukb": ("UK Biobank",),
}


def _names(org: Org) -> list[str]:
    # Matching is case-sensitive, so "Recursion" matches the company and
    # "recursion" does not.
    names = {org.name, *org.affiliations, *EXTRA_NAMES.get(org.id, ())}
    if org.short not in AMBIGUOUS_SHORT:
        names.add(org.short)
    return sorted(names, key=len, reverse=True)


def org_patterns(orgs: Mapping[str, Org]) -> dict[str, re.Pattern[str]]:
    return {
        oid: re.compile(
            r"(?<![\w-])(?:" + "|".join(re.escape(n) for n in _names(o)) + r")(?![\w-])"
        )
        for oid, o in orgs.items()
    }


@dataclass(frozen=True)
class Lead:
    url: str
    title: str
    published: str  # ISO date or ""
    source: str
    orgs: tuple[str, ...]


def match(
    entries: Iterable[Release],
    orgs: Mapping[str, Org],
    patterns: Mapping[str, re.Pattern[str]] | None = None,
) -> list[Lead]:
    """Entries that look like AI deals involving a tracked organisation."""
    patterns = patterns or org_patterns(orgs)
    leads: dict[str, Lead] = {}
    for entry in entries:
        text = f"{entry.title} {entry.summary}"
        found = tuple(sorted(oid for oid, p in patterns.items() if p.search(text)))
        if not found or not DEAL_WORDS.search(text):
            continue
        groups = {orgs[o].group for o in found}
        if not groups & {OrgGroup.PHARMA, OrgGroup.BIOTECH}:
            continue  # no life-sciences organisation to anchor the deal
        ai_side = groups & {OrgGroup.BIOTECH, OrgGroup.RESEARCH}
        if not (ai_side or hits(text) > 0):
            continue
        published = entry.published.isoformat() if entry.published else ""
        leads.setdefault(
            entry.url, Lead(entry.url, entry.title, published, entry.publisher, found)
        )
    return list(leads.values())


def describe(leads: Sequence[Lead]) -> str:
    return "\n".join(
        f"  {lead.published or '----------'}  {','.join(lead.orgs):24}  {lead.title[:80]}"
        for lead in leads
    )
