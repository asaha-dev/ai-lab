"""Timeline data: dated events derived from records, and weekly snapshots."""

import dataclasses
from datetime import date
from pathlib import Path

from lab_industry import load_dataset
from lab_industry.dataset import Dataset
from lab_industry.schemas import Deal, Source
from lab_publications import Publication
from research_landscape import timeline
from research_landscape.state import LandscapeState

TODAY = date(2026, 12, 26)


def paper(pid: str, published: date | None, cited_by: int = 0) -> Publication:
    return Publication(
        id=pid,
        identifiers={},
        title=f"Paper {pid}",
        published=published,
        cited_by=cited_by,
        url=f"https://example.org/{pid}",
    )


def dataset_with_a_deal() -> tuple[Dataset, str, str]:
    data = load_dataset()
    pharma, partner = sorted(data.orgs)[:2]
    deal = Deal(
        id="synthetic-deal-2026",
        pharma=pharma,
        partner=partner,
        announced="2026-03",
        deal_types=["model-licence"],
        layer="discovery",
        area="oncology",
        status="verified",
        sources=[Source(url="https://example.org/release", label="Release")],
        last_checked=TODAY,
    )
    return dataclasses.replace(data, deals=(deal,)), pharma, partner


def test_partial_dates_keep_their_precision() -> None:
    assert timeline.from_partial("2026") == ("2026-01-01", "year")
    assert timeline.from_partial("2026-03") == ("2026-03-01", "month")
    assert timeline.from_partial("2026-03-14") == ("2026-03-14", "day")


def test_events_merge_records_and_papers_oldest_first() -> None:
    data, pharma, partner = dataset_with_a_deal()
    shared = paper("doi:10.1/a", date(2025, 6, 1))
    papers = {
        pharma: [shared, paper("doi:10.1/undated", None)],
        partner: [shared],
    }
    found = timeline.events(data, papers)
    assert [e.kind for e in found] == ["publication", "deal"]
    publication, deal = found
    assert publication.orgs == tuple(sorted((pharma, partner)))  # one event, both orgs
    assert deal.precision == "month" and deal.date == "2026-03-01"
    assert deal.orgs == (pharma, partner)
    assert deal.source == "https://example.org/release"
    assert deal.record == "deals.yaml#synthetic-deal-2026"


def test_snapshot_counts_per_org_and_overall() -> None:
    data, pharma, partner = dataset_with_a_deal()
    papers = {
        pharma: [paper("a", date(2026, 12, 22), 5), paper("b", date(2026, 1, 1), 2)],
        partner: [paper("a", date(2026, 12, 22), 5)],
    }
    rows = {
        (s.org, s.metric): s.value for s in timeline.snapshot(data, papers, 7, TODAY)
    }
    assert rows[(pharma, "papers_total")] == 2
    assert rows[(pharma, "papers_last_7_days")] == 1
    assert rows[(pharma, "citations")] == 7
    assert rows[(partner, "deals")] == 1
    assert rows[(timeline.ALL_ORGS, "papers_total")] == 2  # distinct papers
    assert rows[(timeline.ALL_ORGS, "candidates_open")] == 7


def test_snapshots_append_by_day_and_events_are_rebuilt(tmp_path: Path) -> None:
    with LandscapeState(tmp_path / "s.sqlite") as state:
        state.put_snapshot(date(2026, 12, 19), [("roche", "papers_total", 10)])
        state.put_snapshot(TODAY, [("roche", "papers_total", 12)])
        state.put_snapshot(TODAY, [("roche", "papers_total", 13)])  # rerun same day
        assert state.snapshots("roche") == [
            ("2026-12-19", "roche", "papers_total", 10.0),
            ("2026-12-26", "roche", "papers_total", 13.0),
        ]
        row = ("deal:x", "2026-03-01", "month", "deal", "a,b", "t", "", "deals.yaml#x")
        state.replace_events([row])
        state.replace_events([row])  # rebuilt, not doubled
        assert state.events() == [row]
        assert state.events(since=date(2026, 4, 1)) == []
        assert state.counts()["snapshots"] == 2
