"""Deal intake: draft a deal record from an announcement, check it, reconcile it.

A person supplies a link; a model reads the page and proposes fields, each with
the sentence it came from. Everything after that is plain code: the quotes must
appear in the page, amounts are parsed from the quotes rather than taken from
the model, party names must resolve to organisation profiles, and a deal that
matches one already known gains a source instead of becoming a duplicate.
Nothing here writes to the repository; approval is a separate step.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from decimal import Decimal
from html.parser import HTMLParser
from typing import Literal
from urllib.parse import urlsplit

from lab_industry.schemas import Deal, DealType, Money, Org, OrgGroup, Source, Status
from pydantic import BaseModel, Field

EXTRACTOR = "deal-intake@1"
MATCH_WINDOW_MONTHS = 2  # same parties announced this close together: same deal

Layer = Literal[
    "target-id",
    "molecule-design",
    "preclinical",
    "clinical-dev",
    "regulatory-ops",
    "manufacturing",
    "platform",
]


class Extracted(BaseModel):
    """What the model returns for one page. Quotes must be copied verbatim."""

    is_deal: bool = Field(
        description="true only if the page announces an agreement between organisations"
    )
    parties: list[str] = Field(
        description="names of the organisations in the agreement, as written"
    )
    announced: str = Field(description="announcement date, YYYY-MM-DD or YYYY-MM")
    deal_types: list[DealType]
    layer: Layer = Field(description="where in drug development the deal applies")
    area: str = Field(description="therapeutic or functional area, a few words")
    terms: str = Field(description="what each side provides, one sentence")
    evidence_quote: str = Field(
        description="the sentence from the page that states the agreement, verbatim"
    )
    upfront_text: str = Field(description='upfront payment as written, or ""')
    upfront_quote: str = Field(description='sentence containing it, verbatim, or ""')
    headline_text: str = Field(description='total or "up to" value as written, or ""')
    headline_quote: str = Field(description='sentence containing it, verbatim, or ""')


class Conflict(BaseModel):
    field: str
    current: str
    proposed: str
    source: str  # URL of the page that proposed the new value


class Draft(BaseModel):
    """A deal awaiting review, with what the reviewer needs to judge it."""

    deal: Deal
    problems: list[str] = []  # checks that failed; fix or reject before approving
    conflicts: list[Conflict] = []  # values two sources disagree on
    quotes: dict[str, str] = {}  # field -> sentence it came from
    updates: str | None = None  # id of the approved deal this draft would replace
    panel: list[str] = []  # where two extractors disagreed and what the critic chose


# --- page text --------------------------------------------------------------------

_SKIP = {"script", "style", "noscript", "svg", "nav", "header", "footer", "form"}
_BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "section", "article"}


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: object) -> None:
        if tag in _SKIP:
            self._skipping += 1
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP and self._skipping:
            self._skipping -= 1
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(data)


def page_text(html: str) -> str:
    """Readable text of an HTML page: no scripts, menus or footers, tidy spacing."""
    parser = _TextParser()
    parser.feed(html)
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)


def _normalise(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(text.split()).lower()


def quote_found(quote: str, text: str) -> bool:
    return bool(quote.strip()) and _normalise(quote) in _normalise(text)


# --- money ------------------------------------------------------------------------

_CURRENCY = {"us$": "USD", "$": "USD", "usd": "USD", "€": "EUR", "eur": "EUR"}
_CURRENCY |= {"£": "GBP", "gbp": "GBP", "chf": "CHF"}
MIN_BARE_AMOUNT = 10_000  # smallest amount accepted without a unit
_UNIT = {"billion": 1000, "bn": 1000, "b": 1000, "million": 1, "mn": 1, "m": 1}
_MONEY = re.compile(
    r"(?P<cur>US\$|\$|€|£|USD|EUR|GBP|CHF)\s?(?P<num>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(?P<unit>billion|bn|million|mn|b|m)\b)?",
    re.IGNORECASE,
)


def parse_money(text: str) -> Money | None:
    """The first amount in `text`, in millions; None when there is none."""
    match = _MONEY.search(text)
    if match is None:
        return None
    number = Decimal(match["num"].replace(",", ""))
    unit = (match["unit"] or "").lower()
    if not unit and number < MIN_BARE_AMOUNT:
        # "$2" with no unit is almost always a fragment of "$2.6 billion";
        # refusing it makes the check flag the field instead of storing $2.
        return None
    millions = number * _UNIT[unit] if unit else number / 1_000_000
    return Money(millions=millions, currency=_CURRENCY[match["cur"].lower()])


# --- organisations ----------------------------------------------------------------


def _names(org: Org) -> set[str]:
    return {_normalise(n) for n in (org.id, org.name, org.short, *org.affiliations)}


def resolve(name: str, orgs: Mapping[str, Org]) -> Org | None:
    """The profile whose name, short name or affiliation phrase matches `name`."""
    wanted = _normalise(name)
    for org in orgs.values():
        names = _names(org)
        if wanted in names or any(n and n in wanted.split(" ") for n in names):
            return org
    for org in orgs.values():  # "Eli Lilly and Company" contains "eli lilly"
        if any(len(n) > 3 and n in wanted for n in _names(org)):
            return org
    return None


def _slug(text: str) -> str:
    # Cut before stripping, so a cut that lands on a hyphen cannot leave "--".
    return re.sub(r"[^a-z0-9]+", "-", text.lower())[:40].strip("-") or "partner"


# --- dates ------------------------------------------------------------------------


def partial_date(value: str) -> str | None:
    match = re.match(r"^(\d{4})(?:-(\d{2}))?", value.strip())
    if match is None or not 1990 <= int(match[1]) <= 2100:
        return None
    month = match[2]
    return f"{match[1]}-{month}" if month and 1 <= int(month) <= 12 else match[1]


_MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "jan",
            "feb",
            "mar",
            "apr",
            "may",
            "jun",
            "jul",
            "aug",
            "sep",
            "oct",
            "nov",
            "dec",
        ],
        start=1,
    )
}
_URL_DATE = re.compile(r"/(20\d{2})/(0[1-9]|1[0-2])/")
_TEXT_DATE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},\s+"
    r"(20\d{2})\b",
    re.IGNORECASE,
)


def page_date(text: str, url: str) -> str | None:
    """The announcement month from the URL path or the first dated line, if any.

    Press releases carry a dateline ("BOSTON, March 3, 2026") near the top and
    news URLs often carry /2026/03/; both are more reliable than a model's guess.
    """
    if match := _URL_DATE.search(url):
        return f"{match[1]}-{match[2]}"
    if match := _TEXT_DATE.search(text[:3000]):
        return f"{match[2]}-{_MONTHS[match[1].lower()[:3]]:02d}"
    return None


def _months(value: str) -> int:
    year, _, month = value.partition("-")
    return int(year) * 12 + (int(month) if month else 6)


# --- draft and reconcile ----------------------------------------------------------


def draft_deal(
    extracted: Extracted,
    text: str,
    url: str,
    orgs: Mapping[str, Org],
    today: date,
) -> Draft:
    """Turn the model's proposal into a checked draft; failures become problems."""
    problems: list[str] = []
    quotes: dict[str, str] = {}
    if not extracted.is_deal:
        problems.append("the model judged that this page does not announce a deal")

    for name, quote in [
        ("agreement", extracted.evidence_quote),
        ("upfront", extracted.upfront_quote),
        ("headline", extracted.headline_quote),
    ]:
        if not quote.strip():
            continue
        quotes[name] = quote
        if not quote_found(quote, text):
            problems.append(f"{name} quote does not appear in the page")

    def money(field: str, written: str, quote: str) -> Money | None:
        if not written.strip():
            return None
        value = parse_money(written)
        if value is None:
            problems.append(f"{field}: no amount found in {written!r}")
        elif not quote_found(written, quote):
            problems.append(f"{field}: {written!r} is not in its quote")
        return value

    upfront = money("upfront", extracted.upfront_text, extracted.upfront_quote)
    headline = money("headline", extracted.headline_text, extracted.headline_quote)
    if upfront and headline and headline.millions < upfront.millions:
        problems.append("headline is below the upfront payment; dropped the headline")
        headline = None
    if upfront and headline and upfront.currency != headline.currency:
        problems.append("upfront and headline currencies differ; dropped the headline")
        headline = None

    resolved = [(name, resolve(name, orgs)) for name in extracted.parties]
    watched = [org for _, org in resolved if org is not None]
    pharma = next((o for o in watched if o.group is OrgGroup.PHARMA), None)
    pharma = pharma or (watched[0] if watched else None)
    if pharma is None:
        problems.append("no party matches a watched organisation")
    others = [(n, o) for n, o in resolved if o is None or o is not pharma]
    if others:
        name, org = others[0]
        partner = org.id if org is not None else name
    else:
        partner = "unknown"
        problems.append("could not identify the partner")

    announced = partial_date(extracted.announced)
    stated = page_date(text, url)
    if stated is not None:
        if announced is not None and announced[:7] != stated[: len(announced)]:
            problems.append(
                f"model date {announced} differs from the page's {stated}; "
                "used the page's"
            )
        announced = stated
    elif announced is None:
        problems.append(f"announcement date {extracted.announced!r} is not a date")
        announced = str(today.year)

    types = list(dict.fromkeys(extracted.deal_types)) or [DealType.CONSORTIUM]
    if not extracted.deal_types:
        problems.append("no deal type given")
    pharma_id = pharma.id if pharma else "unknown"
    deal = Deal(
        id=f"{pharma_id}-{_slug(partner)}-{announced[:4]}",
        pharma=pharma_id,
        partner=partner,
        announced=announced,
        deal_types=types,
        layer=extracted.layer,
        area=extracted.area.strip() or "unspecified",
        terms=extracted.terms.strip(),
        upfront=upfront,
        headline=headline,
        status=Status.UNVERIFIED,
        sources=[Source(label=urlsplit(url).hostname or url, url=url)],
        last_checked=today,
        extracted_by=EXTRACTOR,
        reviewed=False,
    )
    return Draft(deal=deal, problems=problems, quotes=quotes)


def same_deal(a: Deal, b: Deal) -> bool:
    if a.pharma != b.pharma or _slug(a.partner) != _slug(b.partner):
        return False
    return abs(_months(a.announced) - _months(b.announced)) <= MATCH_WINDOW_MONTHS


_COMPARED = ("announced", "deal_types", "layer", "area", "terms", "upfront", "headline")


def _shown(value: object) -> str:
    if isinstance(value, Money):
        return f"{value.millions} {value.currency} (millions)"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return "" if value is None else str(value)


def reconcile(new: Draft, known: Iterable[Draft | Deal]) -> Draft:
    """Merge `new` into a matching known deal, if any; otherwise return it as is.

    The known record wins: a new source fills only empty fields, and any value
    that differs is listed as a conflict for the reviewer, never overwritten.
    """
    for item in known:
        current = item.deal if isinstance(item, Draft) else item
        if not same_deal(current, new.deal):
            continue
        source_url = str(new.deal.sources[0].url)
        if any(str(s.url) == source_url for s in current.sources):
            return Draft(
                deal=current,
                problems=["this link is already a source of the deal"],
                updates=current.id if isinstance(item, Deal) else None,
            )
        fields: dict[str, object] = {}
        conflicts = list(item.conflicts) if isinstance(item, Draft) else []
        for name in _COMPARED:
            mine, theirs = getattr(current, name), getattr(new.deal, name)
            if mine in (None, "", "unspecified") and theirs not in (None, ""):
                fields[name] = theirs
            elif theirs not in (None, "", "unspecified") and mine != theirs:
                conflicts.append(
                    Conflict(
                        field=name,
                        current=_shown(mine),
                        proposed=_shown(theirs),
                        source=source_url,
                    )
                )
        sources = [*current.sources, *new.deal.sources]
        hosts = {s.url.host for s in sources}
        merged = current.model_copy(
            update=fields
            | {
                "sources": sources,
                "last_checked": new.deal.last_checked,
                "reviewed": False,
            }
        )
        problems = list(item.problems) if isinstance(item, Draft) else []
        problems += new.problems
        if len(hosts) >= 2 and merged.status is Status.UNVERIFIED:
            problems.append(
                "two independent sources now support this deal: consider verified"
            )
        quotes = (item.quotes if isinstance(item, Draft) else {}) | {
            f"{k} ({urlsplit(source_url).hostname})": v for k, v in new.quotes.items()
        }
        updates = item.id if isinstance(item, Deal) else item.updates
        return Draft(
            deal=Deal.model_validate(merged.model_dump()),
            problems=problems,
            conflicts=conflicts,
            quotes=quotes,
            updates=updates,
            panel=(list(item.panel) if isinstance(item, Draft) else []) + new.panel,
        )
    return new


def unique_id(deal: Deal, taken: Sequence[str]) -> Deal:
    if deal.id not in taken:
        return deal
    n = 2
    while f"{deal.id}-{n}" in taken:
        n += 1
    return deal.model_copy(update={"id": f"{deal.id}-{n}"})


def panel_notes(
    a: Extracted | None, b: Extracted | None, final: Extracted
) -> list[str]:
    """Fields where the two extractions differ, and which one the critic kept."""
    if a is None or b is None:
        missing = "A" if a is None else "B"
        return [f"extractor {missing} produced nothing; the critic saw one candidate"]
    notes = []
    for name in Extracted.model_fields:
        va, vb, vf = getattr(a, name), getattr(b, name), getattr(final, name)
        if va == vb:
            if vf != va:
                notes.append(f"{name}: A and B agreed; the critic changed it")
            continue
        chose = "A" if vf == va else "B" if vf == vb else "neither"
        notes.append(f"{name}: A={_brief(va)} B={_brief(vb)}; critic chose {chose}")
    return notes


def _brief(value: object) -> str:
    text = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
    return repr(text if len(text) <= 60 else text[:57] + "...")
