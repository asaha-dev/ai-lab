"""FDA's list of AI-enabled medical devices: authorizations per year and by tracked organisations.

The FDA publishes the list as a CSV (decision date, submission number, device,
company, review panel, product code). Each retrieval is kept unchanged in
raw/fda-ai-devices/<date>/devices.csv with a manifest (URL, time, SHA-256, row
count), and the build reads the newest one. The FDA describes the list as not
comprehensive, and the page says so.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
from lab_datasets.http import SourceError, get
from lab_storage import LocalStorage

PAGE = (
    "https://www.fda.gov/medical-devices/software-medical-device-samd/"
    "artificial-intelligence-enabled-medical-devices"
)
CSV_URL = "https://www.fda.gov/media/178541/download?attachment"
COLUMNS = (
    "Date of Final Decision",
    "Submission Number",
    "Device",
    "Company",
    "Panel (Lead)",
    "Primary Product Code",
)


@dataclass(frozen=True)
class Device:
    decided: date
    submission: str
    name: str
    company: str
    panel: str

    @property
    def url(self) -> str:
        # The FDA databases are searchable by submission number; the list page is
        # the stable public reference.
        return PAGE


def parse(text: str) -> list[Device]:
    """Rows of the FDA CSV; raises SourceError if the columns change."""
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise SourceError(f"FDA device list columns changed; missing {missing}")
    devices = []
    for row in reader:
        month, day, year = (int(x) for x in row["Date of Final Decision"].split("/"))
        devices.append(
            Device(
                decided=date(year, month, day),
                submission=row["Submission Number"].strip(),
                name=row["Device"].strip(),
                company=row["Company"].strip(),
                panel=row["Panel (Lead)"].strip(),
            )
        )
    return sorted(devices, key=lambda d: (d.decided, d.submission), reverse=True)


def per_year(devices: Sequence[Device], since: int) -> list[tuple[int, int]]:
    counts = Counter(d.decided.year for d in devices if d.decided.year >= since)
    return sorted(counts.items())


def by_org(
    devices: Sequence[Device], patterns: Mapping[str, re.Pattern[str]]
) -> list[tuple[str, Device]]:
    """(organisation id, device) for devices whose company names a tracked org."""
    return [
        (oid, d) for d in devices for oid, p in patterns.items() if p.search(d.company)
    ]


def folder(storage: LocalStorage) -> Path:
    return storage.raw("fda-ai-devices")


def fetch(
    http: httpx.Client, storage: LocalStorage, now: datetime | None = None
) -> Path:
    """Download the list into a dated folder with a manifest; returns the CSV path."""
    now = now or datetime.now(UTC)
    resp = get(http, CSV_URL, name="FDA AI-enabled device list")
    text = resp.content.decode("utf-8-sig")
    devices = parse(text)  # refuse to store a file we cannot read
    target = folder(storage) / now.date().isoformat()
    target.mkdir(parents=True, exist_ok=True)
    path = target / "devices.csv"
    path.write_bytes(resp.content)
    manifest = {
        "url": CSV_URL,
        "page": PAGE,
        "retrieved": now.isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(resp.content).hexdigest(),
        "rows": len(devices),
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return path


def latest(storage: LocalStorage) -> tuple[list[Device], str] | None:
    """Devices from the newest retrieval and its date, or None if never fetched."""
    dated = (
        sorted(folder(storage).glob("*/devices.csv"))
        if folder(storage).exists()
        else []
    )
    if not dated:
        return None
    path = dated[-1]
    return parse(path.read_text(encoding="utf-8-sig")), path.parent.name
