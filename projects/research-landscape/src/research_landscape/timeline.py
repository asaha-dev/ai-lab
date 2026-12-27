"""Data for timeline views: dated events, and weekly snapshots of counts.

Two kinds of timeline need different data. "When things happened" comes from
the dates on records, so `events` can be rebuilt from the stores at any time
and is never the source of truth. "How the picture changed" needs numbers as
they stood on each run, which cannot be recovered later, so every build appends
a snapshot: one row per organisation and metric for that run date.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from lab_industry.dataset import Dataset
from lab_publications import Publication

from research_landscape.fda_devices import Device
from research_landscape.trials import Trial

Precision = Literal["year", "month", "day"]

ALL_ORGS = "*"  # snapshot rows that describe the whole landscape


@dataclass(frozen=True)
class Event:
    id: str  # "<kind>:<record id>", stable across rebuilds
    date: str  # ISO date, padded to the first day of the period
    precision: Precision  # how much of `date` the source actually stated
    kind: str  # deal, compute, regulatory, asset-discontinued, publication
    orgs: tuple[str, ...]  # organisation ids involved
    title: str
    source: str  # URL of the first source, or "" when none
    record: str  # where the record lives, e.g. "deals.yaml#lilly-chai-2026"


@dataclass(frozen=True)
class Snapshot:
    org: str  # organisation id, or ALL_ORGS
    metric: str
    value: float


def from_partial(value: str) -> tuple[str, Precision]:
    """'2026-03' -> ('2026-03-01', 'month'); '2026' -> ('2026-01-01', 'year')."""
    parts = value.split("-")
    if len(parts) == 1:
        return f"{parts[0]}-01-01", "year"
    if len(parts) == 2:
        return f"{parts[0]}-{parts[1]}-01", "month"
    return value, "day"


def events(
    data: Dataset,
    papers: Mapping[str, Sequence[Publication]],
    trials: Sequence[Trial] = (),
    devices: Sequence[tuple[str, Device]] = (),
) -> list[Event]:
    """Every dated thing on the page, oldest first."""
    found: list[Event] = []
    for org, device in devices:
        found.append(
            Event(
                f"fda-device:{device.submission}",
                device.decided.isoformat(),
                "day",
                "fda-device",
                (org,),
                f"FDA authorization: {device.name} ({device.company})",
                device.url,
                f"fda-ai-devices#{device.submission}",
            )
        )
    for trial in trials:
        if not trial.start:
            continue
        day, precision = from_partial(trial.start)
        found.append(
            Event(
                f"trial-start:{trial.nct_id}",
                day,
                precision,
                "trial-start",
                (trial.org,),
                f"{trial.title} (phase {trial.phase_label})",
                trial.url,
                f"clinical-trials.sqlite#{trial.nct_id}",
            )
        )
    for deal in data.deals:
        day, precision = from_partial(deal.announced)
        orgs = (deal.pharma, *((deal.partner,) if deal.partner in data.orgs else ()))
        found.append(
            Event(
                f"deal:{deal.id}",
                day,
                precision,
                "deal",
                orgs,
                f"{deal.pharma} and {deal.partner}: {', '.join(deal.deal_types)}",
                str(deal.sources[0].url) if deal.sources else "",
                f"deals.yaml#{deal.id}",
            )
        )
    for cluster in data.compute:
        if cluster.announced is None:
            continue
        day, precision = from_partial(cluster.announced)
        found.append(
            Event(
                f"compute:{cluster.id}",
                day,
                precision,
                "compute",
                (cluster.org,),
                f"{cluster.system} ({cluster.gpus} GPUs)",
                str(cluster.sources[0].url) if cluster.sources else "",
                f"compute.yaml#{cluster.id}",
            )
        )
    for event in data.regulatory:
        day, precision = from_partial(event.announced)
        found.append(
            Event(
                f"regulatory:{event.id}",
                day,
                precision,
                "regulatory",
                (),
                event.title,
                str(event.sources[0].url) if event.sources else "",
                f"regulatory.yaml#{event.id}",
            )
        )
    for asset in data.assets:
        if asset.discontinued is None:
            continue
        day, precision = from_partial(asset.discontinued)
        found.append(
            Event(
                f"asset-discontinued:{asset.id}",
                day,
                precision,
                "asset-discontinued",
                (asset.developer,) if asset.developer in data.orgs else (),
                f"{asset.name} discontinued",
                str(asset.sources[0].url) if asset.sources else "",
                f"assets.yaml#{asset.id}",
            )
        )
    linked: dict[str, tuple[Publication, set[str]]] = {}
    for org, items in papers.items():
        for paper in items:
            linked.setdefault(paper.id, (paper, set()))[1].add(org)
    for paper, paper_orgs in linked.values():
        if paper.published is None:
            continue
        found.append(
            Event(
                f"publication:{paper.id}",
                paper.published.isoformat(),
                "day",
                "publication",
                tuple(sorted(paper_orgs)),
                paper.title,
                paper.url,
                f"publications.sqlite#{paper.id}",
            )
        )
    return sorted(found, key=lambda e: (e.date, e.id))


def snapshot(
    data: Dataset,
    papers: Mapping[str, Sequence[Publication]],
    candidates_open: int,
    today: date,
    ai_ids: set[str] | None = None,
    trials: Sequence[Trial] = (),
) -> list[Snapshot]:
    """Counts as they stand today, per organisation and for the whole landscape.

    ``ai_ids`` are papers the relevance rule judged to be about AI; when given,
    ``papers_ai`` is recorded next to ``papers_total``, which stays unchanged.
    """
    week_ago = today - timedelta(days=7)
    rows: list[Snapshot] = []
    for org in sorted(data.orgs):
        items = papers.get(org, ())
        deals = sum(org in (d.pharma, d.partner) for d in data.deals)
        rows += [
            Snapshot(org, "papers_total", len(items)),
            Snapshot(
                org,
                "papers_last_7_days",
                sum(1 for p in items if p.published and p.published > week_ago),
            ),
            Snapshot(org, "citations", sum(p.cited_by for p in items)),
            Snapshot(org, "deals", deals),
        ]
        if ai_ids is not None:
            rows.append(Snapshot(org, "papers_ai", sum(p.id in ai_ids for p in items)))
        own = [t for t in trials if t.org == org]
        if own:
            rows += [
                Snapshot(org, "trials_total", len(own)),
                Snapshot(org, "trials_active", sum(t.active for t in own)),
            ]
    distinct = {p.id for items in papers.values() for p in items}
    rows += [
        Snapshot(ALL_ORGS, "papers_total", len(distinct)),
        Snapshot(ALL_ORGS, "deals", len(data.deals)),
        Snapshot(ALL_ORGS, "candidates_open", candidates_open),
    ]
    if ai_ids is not None:
        rows.append(Snapshot(ALL_ORGS, "papers_ai", len(distinct & ai_ids)))
    return rows


def as_rows(items: Iterable[Event]) -> list[tuple[str, ...]]:
    return [
        (
            e.id,
            e.date,
            e.precision,
            e.kind,
            ",".join(e.orgs),
            e.title,
            e.source,
            e.record,
        )
        for e in items
    ]
