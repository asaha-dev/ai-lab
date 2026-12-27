"""Deal intake: page text, checks and reconciliation, with synthetic companies and
announcements only. The model is not called; its output is given directly."""

import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from lab_industry import DataError, load_dataset
from lab_industry.dataset import DATA_DIR
from lab_industry.schemas import DealType, Org, OrgGroup, Status
from research_landscape import deal_intake
from research_landscape.deals import (
    Extracted,
    draft_deal,
    page_text,
    parse_money,
    reconcile,
    resolve,
)

TODAY = date(2026, 12, 26)
ORGS = {
    "acme": Org(
        id="acme",
        name="Acme Pharmaceuticals",
        short="Acme",
        group=OrgGroup.PHARMA,
        segment="builders",
        affiliations=["Acme Pharmaceuticals"],
    ),
    "novamind": Org(
        id="novamind",
        name="NovaMind Bio",
        short="NovaMind",
        group=OrgGroup.BIOTECH,
        segment="platforms",
    ),
}
PAGE = """Acme Pharmaceuticals and NovaMind Bio announce AI drug discovery collaboration
BOSTON, March 3, 2026 -- Acme Pharmaceuticals and NovaMind Bio today announced a
multi-target collaboration to design small molecules with generative AI.
NovaMind will receive $45 million upfront.
The agreement is worth up to $1.2 billion including milestones."""
URL = "https://news.acme.example/2026/novamind"


def extracted(**changes: Any) -> Extracted:
    base: dict[str, Any] = {
        "is_deal": True,
        "parties": ["Acme Pharmaceuticals", "NovaMind Bio"],
        "announced": "2026-03-03",
        "deal_types": [DealType.ASSET_LICENCE],
        "layer": "molecule-design",
        "area": "small molecules",
        "terms": "NovaMind designs molecules for several Acme targets",
        "evidence_quote": "Acme Pharmaceuticals and NovaMind Bio today announced a "
        "multi-target collaboration to design small molecules with generative AI.",
        "upfront_text": "$45 million",
        "upfront_quote": "NovaMind will receive $45 million upfront.",
        "headline_text": "up to $1.2 billion",
        "headline_quote": "The agreement is worth up to $1.2 billion including "
        "milestones.",
    }
    return Extracted.model_validate(base | changes)


def test_page_text_drops_scripts_and_menus() -> None:
    html = (
        "<html><head><script>var x=1</script><style>p{}</style></head><body>"
        "<nav>Home | News</nav><h1>Title</h1><p>First&nbsp;line.</p>"
        "<p>Second   line.</p><footer>Cookies</footer></body></html>"
    )
    assert page_text(html) == "Title\nFirst line.\nSecond line."


@pytest.mark.parametrize(
    ("text", "millions", "currency"),
    [
        ("$45 million", "45", "USD"),
        ("up to $1.2 billion", "1200", "USD"),
        ("US$2.75B", "2750", "USD"),
        ("€50M", "50", "EUR"),
        ("$3,000,000", "3", "USD"),
    ],
)
def test_parse_money(text: str, millions: str, currency: str) -> None:
    money = parse_money(text)
    assert money is not None
    assert (money.millions, money.currency) == (Decimal(millions), currency)
    assert parse_money("undisclosed terms") is None


def test_parse_money_refuses_fragments_without_a_unit() -> None:
    # Regression: "$2" cut from "$2.6 billion" was stored as $0.000002 million.
    assert parse_money("$2") is None
    assert parse_money("$2 upfront") is None
    assert parse_money("$250,000") == parse_money("$0.25 million")


def test_resolve_party_names() -> None:
    assert resolve("Acme Pharmaceuticals, Inc.", ORGS) is ORGS["acme"]
    assert resolve("NovaMind", ORGS) is ORGS["novamind"]
    assert resolve("Unrelated Corp", ORGS) is None


def test_a_good_extraction_becomes_a_clean_draft() -> None:
    draft = draft_deal(extracted(), PAGE, URL, ORGS, TODAY)
    deal = draft.deal
    assert draft.problems == []
    assert (deal.id, deal.pharma, deal.partner) == (
        "acme-novamind-2026",
        "acme",
        "novamind",
    )
    assert deal.announced == "2026-03"
    assert deal.upfront is not None and deal.upfront.millions == 45
    assert deal.headline is not None and deal.headline.millions == 1200
    assert (deal.status, deal.reviewed, deal.extracted_by) == (
        Status.UNVERIFIED,
        False,
        "deal-intake@1",
    )


def test_invented_quotes_and_amounts_are_caught() -> None:
    draft = draft_deal(
        extracted(
            headline_text="up to $2 billion",  # not what the page says
            evidence_quote="Acme acquires NovaMind outright.",  # not in the page
        ),
        PAGE,
        URL,
        ORGS,
        TODAY,
    )
    assert "agreement quote does not appear in the page" in draft.problems
    assert any("'up to $2 billion' is not in its quote" in p for p in draft.problems)


def test_unknown_parties_and_non_deals_are_flagged() -> None:
    draft = draft_deal(
        extracted(is_deal=False, parties=["Unrelated Corp", "Other Ltd"]),
        PAGE,
        URL,
        ORGS,
        TODAY,
    )
    assert "no party matches a watched organisation" in draft.problems
    assert any("does not announce a deal" in p for p in draft.problems)


def test_a_second_link_reconciles_into_the_same_deal() -> None:
    first = draft_deal(
        extracted(upfront_text="", upfront_quote=""), PAGE, URL, ORGS, TODAY
    )
    report = """NovaMind Bio signed a deal with Acme Pharmaceuticals worth $1.5 billion.
    Acme pays $45 million upfront."""
    second = draft_deal(
        extracted(
            announced="2026-04",
            evidence_quote="NovaMind Bio signed a deal with Acme Pharmaceuticals "
            "worth $1.5 billion.",
            upfront_quote="Acme pays $45 million upfront.",
            headline_text="$1.5 billion",
            headline_quote="NovaMind Bio signed a deal with Acme Pharmaceuticals "
            "worth $1.5 billion.",
        ),
        report,
        "https://trade.example/acme-novamind",
        ORGS,
        TODAY,
    )
    merged = reconcile(second, [first])
    deal = merged.deal
    assert deal.id == first.deal.id
    assert [s.url.host for s in deal.sources] == ["news.acme.example", "trade.example"]
    assert deal.upfront is not None and deal.upfront.millions == 45  # filled in
    assert deal.headline is not None and deal.headline.millions == 1200  # kept
    assert {c.field for c in merged.conflicts} == {"announced", "headline"}
    assert any("consider verified" in p for p in merged.problems)

    again = reconcile(second, [merged])
    assert "this link is already a source of the deal" in again.problems


def test_deals_far_apart_in_time_stay_separate() -> None:
    first = draft_deal(extracted(), PAGE, URL, ORGS, TODAY)
    undated = PAGE.replace("March 3, 2026", "today")
    later = draft_deal(extracted(announced="2027-01"), undated, URL + "/2", ORGS, TODAY)
    assert reconcile(later, [first]) is later


def test_approve_moves_a_clean_draft_into_deals_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LAB_DATA_ROOT", str(tmp_path / "root"))
    data_dir = tmp_path / "data"
    shutil.copytree(DATA_DIR, data_dir)
    pharma = next(iter(load_dataset(data_dir).orgs))  # any watched profile id
    draft = draft_deal(extracted(), PAGE, URL, ORGS, TODAY)
    # A partner without a profile is named in free text.
    deal = draft.deal.model_copy(
        update={"pharma": pharma, "partner": "NovaMind Bio", "id": f"{pharma}-example"}
    )
    clean = draft.model_copy(update={"deal": deal})
    storage = deal_intake.LocalStorage()
    deal_intake.save_draft(storage, clean)

    blocked = draft.model_copy(
        update={"deal": deal.model_copy(update={"id": "blocked"}), "problems": ["x"]}
    )
    deal_intake.save_draft(storage, blocked)
    with pytest.raises(ValueError, match="problems"):
        deal_intake.approve("blocked", None, data_dir)

    # An id reference to an organisation with no profile fails validation; the
    # file is restored and the draft kept.
    before = (data_dir / "deals.yaml").read_text()
    bad = deal.model_copy(update={"id": "bad-ref", "partner": "novamind"})
    deal_intake.save_draft(storage, draft.model_copy(update={"deal": bad}))
    with pytest.raises(DataError):
        deal_intake.approve("bad-ref", None, data_dir)
    assert (data_dir / "deals.yaml").read_text() == before
    assert "bad-ref" in deal_intake.load_drafts(storage)

    approved = deal_intake.approve(deal.id, Status.VERIFIED, data_dir)
    assert approved.reviewed and approved.status is Status.VERIFIED
    saved = yaml.safe_load((data_dir / "deals.yaml").read_text())
    assert [d["id"] for d in saved] == [deal.id]
    assert load_dataset(data_dir).deals[0].partner == "NovaMind Bio"
    assert deal.id not in deal_intake.load_drafts(storage)


def test_the_page_date_wins_over_the_model() -> None:
    from research_landscape.deals import page_date

    assert page_date("x", "https://news.example/2026/03/29/deal.html") == "2026-03"
    assert (
        page_date("BOSTON, March 3, 2026 -- Acme", "https://x.example/a") == "2026-03"
    )
    assert page_date("no date here", "https://x.example/a") is None
    draft = draft_deal(extracted(announced="2023-05"), PAGE, URL, ORGS, TODAY)
    assert draft.deal.announced == "2026-03"
    assert any("differs from the page's 2026-03" in p for p in draft.problems)


def test_failed_links_are_kept_until_they_succeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LAB_DATA_ROOT", str(tmp_path))
    storage = deal_intake.LocalStorage()
    deal_intake.record_failure(storage, URL, "HTTP 403: Access Denied\n<html>", TODAY)
    assert deal_intake.load_failures(storage) == {
        URL: {"error": "HTTP 403: Access Denied", "date": "2026-12-26"}
    }
    # Regression: the failures list shares the drafts folder and must not be
    # read as a draft, which broke every extraction after the first failure.
    assert deal_intake.load_drafts(storage) == {}
    deal_intake.clear_failure(storage, URL)
    assert deal_intake.load_failures(storage) == {}


class ScriptedPanel:
    """Answers by model: two extractors that disagree, and a critic."""

    def __init__(self, replies: dict[str, Extracted]) -> None:
        self.replies = replies
        self.seen: list[tuple[str, str]] = []

    async def complete(self, request: Any) -> Any:
        from lab_llm import ChatResponse

        self.seen.append((request.model, request.messages[-1]["content"]))
        text = self.replies[request.model].model_dump_json()
        return ChatResponse(text, request.model, 100, 50, "stop", "r")

    async def aclose(self) -> None:
        pass


def test_panel_records_disagreements_and_the_critics_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    monkeypatch.setenv("LAB_DATA_ROOT", str(tmp_path))
    models = {"a": "ex-a", "b": "ex-b", "critic": "judge"}
    no_headline = extracted(headline_text="", headline_quote="")
    client = ScriptedPanel(
        {"ex-a": no_headline, "ex-b": extracted(), "judge": extracted()}
    )
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    final, notes = asyncio.run(
        deal_intake.panel_extract(
            PAGE, "item", models, client=client, provider=provider
        )
    )
    assert final.headline_text == "up to $1.2 billion"
    assert [m for m, _ in client.seen] == ["ex-a", "ex-b", "judge"]
    critic_prompt = client.seen[2][1]
    assert "Extraction A:" in critic_prompt and "Extraction B:" in critic_prompt
    assert '"headline_text":""' in critic_prompt  # A's candidate, as sent
    assert any(n.startswith("headline_text:") and "critic chose B" in n for n in notes)
    agents = {
        s.name: s for s in exporter.get_finished_spans() if "invoke_agent" in s.name
    }
    panel = agents["invoke_agent deal-panel"]
    for role in ("extractor-a", "extractor-b", "critic"):
        child = agents[f"invoke_agent {role}"]
        assert child.parent is not None
        assert child.parent.span_id == panel.context.span_id


def test_queue_tracks_states_and_renders_a_refreshing_page(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from research_landscape.queue import Queue, render_queue

    work = Queue(tmp_path / "queue.json", tmp_path / "queue.html")
    assert work.add(["https://a.example/1", "https://b.example/2"]) == 2
    first, second = work.items
    first.state, first.draft, first.seconds = "drafted", "acme-novamind-2026", 41.0
    second.state, second.error = "failed", "HTTP 403"
    work.save()
    assert work.add(["https://a.example/1", "https://b.example/2"]) == 1  # retry
    reloaded = Queue(tmp_path / "queue.json", tmp_path / "queue.html")
    assert [i.state for i in reloaded.items] == ["drafted", "queued"]
    page = render_queue(work.items, datetime(2026, 12, 26, tzinfo=UTC))
    assert 'http-equiv="refresh"' in page and "acme-novamind-2026" in page
    assert "1 drafted" in page and "1 queued" in page
    assert (tmp_path / "queue.html").exists()


def test_queue_link_only_in_local_builds() -> None:
    from research_landscape.report import render

    data = load_dataset()
    assert "queue.html" not in render(data, {}, TODAY)
    assert "queue.html" in render(data, {}, TODAY, local=True)


def test_long_partner_names_still_make_valid_ids() -> None:
    from research_landscape.deals import _slug

    # Regression: the cut landed on a hyphen and produced "...-chemical--2026".
    slug = _slug("CAS, a division of the American Chemical Society")
    assert not slug.endswith("-") and "--" not in slug and len(slug) <= 40


def test_a_second_batch_is_refused_while_one_holds_the_queue(tmp_path: Path) -> None:
    from research_landscape.queue import QueueBusy, exclusive

    path = tmp_path / "queue.json"
    with exclusive(path), pytest.raises(QueueBusy), exclusive(path):
        pass
    with exclusive(path):  # released once the first batch ends
        pass
