"""ClinicalTrials.gov trials: parsing, paging, sponsor filter, store and page (no network)."""

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
from lab_datasets.http import RateLimiter
from lab_industry import load_dataset
from research_landscape import timeline, trials
from research_landscape.report import render


def study(
    nct: str, sponsor: str, status: str = "RECRUITING", start: str = "2025-04"
) -> dict[str, Any]:
    return {
        "protocolSection": {
            "identificationModule": {"nctId": nct, "briefTitle": f"Study {nct}"},
            "statusModule": {
                "overallStatus": status,
                "startDateStruct": {"date": start},
                "lastUpdatePostDateStruct": {"date": "2026-12-01"},
            },
            "sponsorCollaboratorsModule": {"leadSponsor": {"name": sponsor}},
            "designModule": {"phases": ["PHASE1", "PHASE2"]},
            "conditionsModule": {"conditions": ["IPF"]},
        }
    }


def test_parse_and_display_fields() -> None:
    t = trials.parse(study("NCT1", "InSilico Medicine Hong Kong Limited"), "insilico")
    assert t.url == "https://clinicaltrials.gov/study/NCT1"
    assert t.phase_label == "1/2" and t.active and t.conditions == ("IPF",)
    assert trials.sponsored_by(t, ["Insilico Medicine"])  # subsidiary, any case
    assert not trials.sponsored_by(t, ["Recursion Pharmaceuticals"])


def test_fetch_follows_page_tokens() -> None:
    seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen.append(params)
        if "pageToken" not in params:
            return httpx.Response(
                200, json={"studies": [study("NCT1", "A")], "nextPageToken": "p2"}
            )
        return httpx.Response(200, json={"studies": [study("NCT2", "A")]})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    found = list(trials.fetch(http, "Acme", limiter=RateLimiter(0)))
    assert [s["protocolSection"]["identificationModule"]["nctId"] for s in found] == [
        "NCT1",
        "NCT2",
    ]
    assert seen[0]["query.lead"] == "Acme" and seen[1]["pageToken"] == "p2"


def test_store_upserts_and_keeps_first_retrieval(tmp_path: Path) -> None:
    with trials.TrialStore(tmp_path / "t.sqlite") as store:
        first = datetime(2026, 12, 1, tzinfo=UTC)
        assert (
            store.upsert("insilico", [study("NCT1", "Insilico Medicine")], first) == 1
        )
        later = datetime(2026, 12, 26, tzinfo=UTC)
        assert (
            store.upsert(
                "insilico", [study("NCT1", "Insilico Medicine", "COMPLETED")], later
            )
            == 0
        )
        (t,) = store.trials()
        assert t.status == "COMPLETED" and store.last_retrieved() == later.isoformat()
        row = store._conn.execute("SELECT first_retrieved FROM trials").fetchone()
        assert row[0] == first.isoformat()


def test_sponsor_list_names_known_organisations() -> None:
    orgs = load_dataset().orgs
    assert trials.sponsors() and set(trials.sponsors()) <= set(orgs)


def test_trials_on_page_with_credit_and_in_timeline() -> None:
    data = load_dataset()
    trial = trials.parse(study("NCT9", "Insilico Medicine"), "insilico")
    page = render(
        data,
        {},
        date(2026, 12, 26),
        trials=[trial],
        trials_retrieved="2026-12-26T10:00:00+00:00",
    )
    assert (
        "NCT9" in page
        and "ClinicalTrials.gov" in page
        and "retrieved 2026-12-26" in page
    )
    assert "Trials sponsored" not in render(data, {}, date(2026, 12, 26))
    (event,) = timeline.events(data, {}, [trial])
    assert (event.kind, event.date, event.precision) == (
        "trial-start",
        "2025-04-01",
        "month",
    )
    rows = {
        (s.org, s.metric): s.value
        for s in timeline.snapshot(data, {}, 0, date(2026, 12, 26), None, [trial])
    }
    assert rows[("insilico", "trials_active")] == 1
