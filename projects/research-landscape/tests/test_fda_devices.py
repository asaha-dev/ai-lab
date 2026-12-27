"""FDA AI-enabled device list: parsing, guards, matching, storage and page (no network)."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest
from lab_datasets.http import SourceError
from lab_industry import load_dataset
from lab_storage import LocalStorage
from research_landscape import discovery, fda_devices, timeline
from research_landscape.report import render

CSV = (
    "\ufeffDate of Final Decision,Submission Number,Device,Company,Panel (Lead),"
    "Primary Product Code\n"
    '09/25/2026,K261,Tempus ECG-MR,"Tempus AI, Inc.",Cardiovascular,QYE\n'
    "05/30/2025,K251,Opulus Lymphoma Precision,Roche Molecular Systems,Pathology,X\n"
    "03/01/2024,K241,Chest X-ray triage,Acme Imaging,Radiology,Y\n"
)


def test_parse_count_and_match_tracked_companies() -> None:
    devices = fda_devices.parse(CSV)
    assert [d.submission for d in devices] == ["K261", "K251", "K241"]
    assert devices[0].decided == date(2026, 9, 25)
    assert fda_devices.per_year(devices, since=2025) == [(2025, 1), (2026, 1)]
    orgs = load_dataset().orgs
    found = fda_devices.by_org(devices, discovery.org_patterns(orgs))
    assert [(o, d.submission) for o, d in found] == [
        ("tempus", "K261"),
        ("roche", "K251"),
    ]


def test_changed_columns_are_refused() -> None:
    with pytest.raises(SourceError, match="columns changed"):
        fda_devices.parse("Date,Device\n01/01/2026,X\n")


def test_fetch_keeps_dated_raw_file_with_manifest(tmp_path: Path) -> None:
    http = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text=CSV))
    )
    storage = LocalStorage(tmp_path)
    assert fda_devices.latest(storage) is None
    path = fda_devices.fetch(http, storage, datetime(2026, 12, 27, tzinfo=UTC))
    manifest = json.loads((path.parent / "manifest.json").read_text())
    assert path.parent.name == "2026-12-27" and manifest["rows"] == 3
    assert len(manifest["sha256"]) == 64
    devices, retrieved = fda_devices.latest(storage) or ([], "")
    assert len(devices) == 3 and retrieved == "2026-12-27"


def test_devices_on_page_and_in_timeline() -> None:
    data = load_dataset()
    devices = fda_devices.parse(CSV)
    org_devices = fda_devices.by_org(devices, discovery.org_patterns(data.orgs))
    page = render(
        data,
        {},
        date(2026, 12, 27),
        devices_per_year=fda_devices.per_year(devices, 2021),
        org_devices=org_devices,
        devices_retrieved="2026-12-27",
    )
    assert "AI-enabled medical devices" in page and "Tempus ECG-MR" in page
    assert "not comprehensive" in page
    kinds = [e.kind for e in timeline.events(data, {}, (), org_devices)]
    assert kinds == ["fda-device", "fda-device"]
