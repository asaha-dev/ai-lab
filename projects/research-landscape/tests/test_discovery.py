"""Deal discovery from feeds: matching rules and the leads table (no network)."""

from datetime import date
from pathlib import Path

from lab_industry import load_dataset
from lab_releases import Release, ReleaseSource, rss_id
from research_landscape import discovery
from research_landscape.state import LandscapeState


def entry(title: str, summary: str = "", url: str | None = None) -> Release:
    link = url or f"https://example.org/{abs(hash(title))}"
    return Release(
        id=rss_id(link),
        source=ReleaseSource.RSS,
        kind="news",
        title=title,
        url=link,
        publisher="Feed",
        published=date(2026, 12, 20),
        summary=summary,
    )


ORGS = load_dataset().orgs


def name(org_id: str) -> str:
    return ORGS[org_id].name


def test_pharma_ai_deal_is_a_lead_and_plain_news_is_not() -> None:
    pharma = next(o for o in ORGS.values() if o.group.value == "pharma")
    leads = discovery.match(
        [
            entry(
                f"{pharma.name} announces collaboration on machine learning for discovery"
            ),
            entry(f"{pharma.name} reports third-quarter results"),  # no deal language
            entry(f"{pharma.name} enters licensing agreement for an antibody"),  # no AI
        ],
        ORGS,
    )
    assert [lead.orgs for lead in leads] == [(pharma.id,)]


def test_ai_native_partner_counts_without_ai_words() -> None:
    (lead,) = discovery.match(
        [entry(f"{name('insilico')} and a partner sign a licensing agreement")], ORGS
    )
    assert lead.orgs == ("insilico",)


def test_short_names_and_lowercase_words_do_not_match() -> None:
    leads = discovery.match(
        [entry("Startups generate partnership interest in machine learning")], ORGS
    )
    assert leads == []


def test_duplicate_links_and_dismissed_leads(tmp_path: Path) -> None:
    lead = ("https://x/1", "t", "2026-12-20", "Feed", "insilico")
    with LandscapeState(tmp_path / "s.sqlite") as state:
        assert state.add_leads([lead, lead]) == 1
        state.set_lead_status(["https://x/1"], "dismissed")
        assert state.add_leads([lead]) == 0  # seen before: stays dismissed
        assert state.leads("new") == [] and len(state.leads("dismissed")) == 1


def test_feed_list_is_loaded() -> None:
    assert all(f.url.startswith("https://") for f in discovery.feeds())


def test_ai_company_news_alone_is_not_a_lead() -> None:
    # Regression: NVIDIA newsroom posts with "invest" or "joins" became leads.
    nv = name("nvidia")
    leads = discovery.match(
        [
            entry(f"What should companies invest in? A post from {nv}"),
            entry(f"{nv} founder joins agent safety panel"),
            entry(f"{nv} and {name('insilico')} announce a collaboration"),
        ],
        ORGS,
    )
    assert [lead.orgs for lead in leads] == [("insilico", "nvidia")]


def test_known_announcements_are_found() -> None:
    # Regression: "Lilly" alone and the plural "Agreements" were missed.
    leads = discovery.match(
        [
            entry("Lilly partners with NVIDIA to build an AI supercomputer"),
            entry("Tempus Signs Expanded Strategic Agreements with AstraZeneca"),
            entry("Generate:Biomedicines enters a collaboration with Novartis"),
        ],
        ORGS,
    )
    assert [lead.orgs for lead in leads] == [
        ("lilly", "nvidia"),
        ("astrazeneca", "tempus"),
        ("generate", "novartis"),
    ]
