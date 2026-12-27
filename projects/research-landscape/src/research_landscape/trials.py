"""Clinical trials sponsored by AI-native drug developers, from ClinicalTrials.gov.

Trials are fetched data, like papers: they live in their own store
(databases/clinical-trials.sqlite) keyed by NCT id, with the raw record and
when it was first and last retrieved. The ClinicalTrials.gov terms ask anyone
who republishes the data to credit the source and show when it was processed,
so the page prints both.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import httpx
import yaml
from lab_datasets.http import RateLimiter, get_object

API = "https://clinicaltrials.gov/api/v2/studies"
REQUEST_INTERVAL_S = 1.0  # well under the API's published limit
PAGE_SIZE = 100
ACTIVE = {
    "RECRUITING",
    "ACTIVE_NOT_RECRUITING",
    "ENROLLING_BY_INVITATION",
    "NOT_YET_RECRUITING",
}


def sponsors() -> dict[str, list[str]]:
    """Organisation id -> lead-sponsor phrases, from trial_sponsors.yaml."""
    text = resources.files("research_landscape").joinpath("trial_sponsors.yaml")
    data = yaml.safe_load(text.read_text(encoding="utf-8")) or {}
    return {str(k): [str(p) for p in v] for k, v in data.items()}


@dataclass(frozen=True)
class Trial:
    nct_id: str
    org: str
    title: str
    lead_sponsor: str
    status: str
    phases: tuple[str, ...]
    start: str  # "2024-04-25" or "2024-04", as registered
    conditions: tuple[str, ...]
    last_update: str

    @property
    def url(self) -> str:
        return f"https://clinicaltrials.gov/study/{self.nct_id}"

    @property
    def active(self) -> bool:
        return self.status in ACTIVE

    @property
    def phase_label(self) -> str:
        names = [
            p.replace("EARLY_PHASE1", "Early 1").replace("PHASE", "")
            for p in self.phases
        ]
        return "/".join(names) if names and names != ["NA"] else "n/a"


def parse(study: Mapping[str, Any], org: str) -> Trial:
    """One API study record as a Trial."""
    p = study.get("protocolSection", {})
    ident = p.get("identificationModule", {})
    status = p.get("statusModule", {})
    design = p.get("designModule", {})
    return Trial(
        nct_id=ident["nctId"],
        org=org,
        title=ident.get("briefTitle", ""),
        lead_sponsor=p.get("sponsorCollaboratorsModule", {})
        .get("leadSponsor", {})
        .get("name", ""),
        status=status.get("overallStatus", ""),
        phases=tuple(design.get("phases", [])),
        start=status.get("startDateStruct", {}).get("date", ""),
        conditions=tuple(p.get("conditionsModule", {}).get("conditions", [])),
        last_update=status.get("lastUpdatePostDateStruct", {}).get("date", ""),
    )


def sponsored_by(trial: Trial, phrases: Sequence[str]) -> bool:
    name = trial.lead_sponsor.lower()
    return any(phrase.lower() in name for phrase in phrases)


def fetch(
    http: httpx.Client,
    phrase: str,
    *,
    limiter: RateLimiter | None = None,
) -> Iterator[dict[str, Any]]:
    """Raw study records whose lead sponsor matches ``phrase``, all pages."""
    limiter = limiter or RateLimiter(REQUEST_INTERVAL_S)
    token: str | None = None
    while True:
        params: dict[str, Any] = {"query.lead": phrase, "pageSize": PAGE_SIZE}
        if token:
            params["pageToken"] = token
        page = get_object(http, API, params, name="ClinicalTrials.gov", limiter=limiter)
        yield from page.get("studies", [])
        token = page.get("nextPageToken")
        if not token:
            return


_SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
    nct_id          TEXT PRIMARY KEY,
    org             TEXT NOT NULL,
    raw             TEXT NOT NULL,   -- the API record as retrieved
    first_retrieved TEXT NOT NULL,
    last_retrieved  TEXT NOT NULL
);
"""


class TrialStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.executescript(_SCHEMA)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._conn.close()

    def upsert(
        self,
        org: str,
        studies: Sequence[Mapping[str, Any]],
        now: datetime | None = None,
    ) -> int:
        """Store studies for ``org``; returns how many were new."""
        stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds")
        before = self.count()
        with self._conn:
            self._conn.executemany(
                "INSERT INTO trials VALUES (?,?,?,?,?) ON CONFLICT (nct_id) DO UPDATE "
                "SET org = excluded.org, raw = excluded.raw, "
                "last_retrieved = excluded.last_retrieved",
                [
                    (
                        s["protocolSection"]["identificationModule"]["nctId"],
                        org,
                        json.dumps(s, sort_keys=True),
                        stamp,
                        stamp,
                    )
                    for s in studies
                ],
            )
        return self.count() - before

    def count(self) -> int:
        return int(self._conn.execute("SELECT count(*) FROM trials").fetchone()[0])

    def trials(self) -> list[Trial]:
        rows = self._conn.execute("SELECT org, raw FROM trials")
        found = [parse(json.loads(raw), org) for org, raw in rows]
        return sorted(found, key=lambda t: (t.start, t.nct_id), reverse=True)

    def last_retrieved(self) -> str | None:
        row = self._conn.execute("SELECT max(last_retrieved) FROM trials").fetchone()
        return str(row[0]) if row[0] is not None else None
