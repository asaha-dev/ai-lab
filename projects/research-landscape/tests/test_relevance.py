"""AI-relevance rule, PMC excerpts, batched fetching and scoring (no network)."""

import sqlite3
from pathlib import Path

import httpx
import pytest
from lab_datasets.http import RateLimiter
from lab_publications import Publication, Scheme
from lab_storage import LocalStorage
from research_landscape import relevance, relevance_run
from research_landscape.fulltext import fetch_excerpts, load_excerpt
from research_landscape.state import LandscapeState


def jats(pmcid: str, body: str | None) -> str:
    body_xml = f"<body>{body}</body>" if body is not None else ""
    return (
        f"<article><front><article-meta><article-id pub-id-type='pmcid'>{pmcid}"
        f"</article-id></article-meta></front>{body_xml}<back><ref-list>"
        "<ref>deep learning deep learning</ref></ref-list></back></article>"
    )


def test_title_then_abstract_decide() -> None:
    assert relevance.judge(
        "A deep learning model for X", "", None
    ) == relevance.Relevance("ai", "title", 1)
    r = relevance.judge("Lipid nanoparticles", "We used machine learning.", None)
    assert (r.label, r.basis) == ("ai", "abstract")


def test_body_needs_repeated_mentions() -> None:
    ai = "We trained a neural network. The neural network and machine learning model."
    assert relevance.judge("t", "an abstract", ai).label == "ai"
    passing = "Future work could use machine learning."
    assert relevance.judge("t", "an abstract", passing) == relevance.Relevance(
        "mention", "body", 1
    )
    assert relevance.judge("t", "an abstract", "no such terms").label == "not_ai"


def test_no_text_is_unknown_and_ambiguous_words_do_not_count() -> None:
    assert relevance.judge("Composite endpoints", "", None).label == "unknown"
    # "multimodal" and lower-case "ai" are not clear terms on their own
    r = relevance.judge(
        "Multimodal analgesia", "Multimodal therapy, ai-assisted?", None
    )
    assert r.label == "not_ai"
    assert relevance.hits("the AI model and an LLM") == 2
    assert relevance.hits("said in Thai") == 0


def test_excerpts_skip_back_matter_figures_and_cap_length() -> None:
    body = (
        "<sec><title>Intro</title><p>We study cells.</p>"
        "<fig><caption>neural network diagram</caption></fig>"
        "<table-wrap>machine learning</table-wrap><p>More text.</p></sec>"
    )
    xml = f"<pmc-articleset>{jats('PMC1', body)}{jats('PMC2', None)}</pmc-articleset>"
    found = relevance.excerpts_from_jats(xml.encode())
    assert found == {"PMC1": "Intro We study cells. More text."}  # PMC2 has no body
    long = relevance.excerpts_from_jats(
        jats("PMC3", "<p>" + "w " * 50 + "</p>").encode(), 10
    )
    assert len(long["PMC3"].split()) == 10


def test_fetch_is_batched_resumable_and_remembers_missing_bodies(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ids = request.url.params["id"].split(",")
        calls.append(request.url.params["id"])
        assert request.url.params["tool"] and "email" not in request.url.params
        articles = "".join(
            jats(f"PMC{i}", "<p>text</p>" if i != "2" else None) for i in ids
        )
        return httpx.Response(200, text=f"<pmc-articleset>{articles}</pmc-articleset>")

    storage = LocalStorage(tmp_path)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    done = fetch_excerpts(
        ["PMC1", "PMC2", "PMC3"], storage, http, limiter=RateLimiter(0)
    )
    assert (done.requested, done.with_body, done.requests) == (3, 2, 1)
    assert (
        load_excerpt(storage, "PMC1") == "text"
        and load_excerpt(storage, "PMC2") is None
    )
    again = fetch_excerpts(
        ["PMC1", "PMC2", "PMC3"], storage, http, limiter=RateLimiter(0)
    )
    assert again.requests == 0 and calls == ["1,2,3"]  # nothing refetched


def paper(
    pid: str, title: str, abstract: str = "", pmcid: str | None = None
) -> Publication:
    ids = {Scheme.PMCID: pmcid} if pmcid else {}
    return Publication(id=pid, identifiers=ids, title=title, abstract=abstract)


def test_only_unsettled_papers_need_a_body() -> None:
    papers = {
        "a": paper("a", "Deep learning for X", pmcid="PMC1"),
        "b": paper("b", "Cell biology", "abstract", pmcid="PMC2"),
        "c": paper("c", "No pmcid"),
    }
    assert relevance_run.needs_body(papers) == ["PMC2"]


def test_sample_hides_verdicts_and_score_reports_denominators(tmp_path: Path) -> None:
    papers = {
        "a": paper("a", "Deep learning for X"),
        "b": paper("b", "Cell biology", "abstract"),
        "c": paper("c", "Machine learning for Y"),
    }
    judged = relevance_run.judge_all(papers, LocalStorage(tmp_path))
    out = tmp_path / "sample.csv"
    assert relevance_run.write_sample(papers, judged, out, 10, seed=1) == 3
    assert "label,basis" not in out.read_text() and ",ai" not in out.read_text()
    out.write_text(
        "publication_id,title,url,your_label\na,t,u,ai\nb,t,u,not_ai\nc,t,u,not_ai\n"
    )
    report = relevance_run.score(out, judged)
    assert "precision of 'ai': 50% (1/2)" in report
    assert "recall of 'ai':    100% (1/1)" in report


def test_relevance_is_stored_per_rule_version(tmp_path: Path) -> None:
    with LandscapeState(tmp_path / "s.sqlite") as state:
        state.put_relevance("v1", [("p1", "ai", "title", 2)])
        state.put_relevance("v1", [("p1", "not_ai", "body", 0)])  # rerun replaces
        state.put_relevance("v2", [("p1", "ai", "abstract", 1)])
        assert state.relevance("v1") == {"p1": ("not_ai", "body", 0)}
        assert state.relevance("v2") == {"p1": ("ai", "abstract", 1)}
        with pytest.raises(sqlite3.IntegrityError):  # label outside the CHECK list
            state.put_relevance("v1", [("p2", "maybe", "title", 0)])


def test_ai_compounds_count() -> None:
    # Regression (rule version 2): "AI-enabled" and "LLM-based" were missed.
    assert relevance.hits("AI-enabled drug discovery with LLM-based agents") == 2
    assert relevance.hits("GenAI and non-AI tools") == 0  # still not inside words


def test_ai_defined_as_something_else_does_not_count() -> None:
    # Rule version 3: clinical papers define AI as other things.
    assert relevance.hits("an aromatase inhibitor (AI) was given; AI therapy") == 0
    assert relevance.hits("artificial intelligence (AI) and AI models") == 3
    assert relevance.hits("an aromatase inhibitor (AI) and a neural network") == 1


def test_pubmed_abstracts_fill_papers_stored_without_one(tmp_path: Path) -> None:
    from research_landscape.fulltext import fetch_abstracts

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["db"] == "pubmed"
        return httpx.Response(
            200,
            text="<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>11</PMID>"
            "<Article><Abstract><AbstractText>We trained a deep learning model."
            "</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle>"
            "<PubmedArticle><MedlineCitation><PMID>12</PMID></MedlineCitation>"
            "</PubmedArticle></PubmedArticleSet>",
        )

    storage = LocalStorage(tmp_path)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    papers = {
        "a": Publication(
            id="a", identifiers={Scheme.PMID: "11"}, title="Meeting abstract"
        ),
        "b": Publication(id="b", identifiers={Scheme.PMID: "12"}, title="Other"),
        "c": Publication(
            id="c", identifiers={Scheme.PMID: "13"}, title="t", abstract="x"
        ),
    }
    assert relevance_run.needs_abstract(papers) == ["11", "12"]
    done = fetch_abstracts(["11", "12"], storage, http, limiter=RateLimiter(0))
    assert (done.with_body, done.requests) == (1, 1)
    assert fetch_abstracts(["11", "12"], storage, http).requests == 0  # remembered
    judged = relevance_run.judge_all(papers, storage)
    assert (judged["a"].label, judged["a"].basis) == ("ai", "abstract")
    assert judged["b"].label == "unknown"
