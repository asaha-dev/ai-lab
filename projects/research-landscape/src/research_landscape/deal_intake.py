"""I/O for the deal intake: fetch a page, ask the model, keep drafts, approve.

Drafts live in the data root (state/research-landscape/deal-drafts/), outside
the public repository; `approve` writes the reviewed record into the curated
deals.yaml for a normal reviewed commit. The page text is kept next to the
drafts so a reviewer can check every quote against what was actually read.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml
from lab_datasets.http import SourceError, default_client, get_text
from lab_industry import load_dataset
from lab_industry.dataset import DATA_DIR
from lab_industry.schemas import Deal, Status
from lab_llm import (
    ModelClient,
    Outcome,
    Task,
    TracerProvider,
    agent_span,
    open_harness,
    parse_config,
)
from lab_storage import LocalStorage
from pydantic import ValidationError

from research_landscape.deals import (
    Draft,
    Extracted,
    draft_deal,
    page_text,
    panel_notes,
    reconcile,
    unique_id,
)
from research_landscape.queue import Queue, exclusive
from research_landscape.state import APPLICATION

CONFIG = Path(__file__).with_name("llm.yaml")
MAX_PAGE_CHARS = 12_000  # about 3,000 tokens: a press release fits, a site does not
DEALS_HEADER = (
    "# Deals drafted from public announcements by `research-landscape deal add <url>`\n"
    "# and moved here by `research-landscape deal approve <id>` after review.\n"
)

SYSTEM = """You read one public announcement and extract a deal record.
Copy every quote exactly as it appears in the page, word for word.
If a value is not stated, give an empty string; never estimate or calculate.
Amounts: give the text as written, such as "$45 million" or "up to $1.2 billion".
Answer only with JSON matching the schema."""

EXTRACT: Task[str, Extracted] = Task(
    name="deal-extract",
    version="1",
    system=SYSTEM,
    render=lambda text: f"Announcement:\n\n{text}",
    output=Extracted,
)


CRITIC_SYSTEM = """You check two extractions of the same announcement against the page.
For every field, keep the value the page supports. If the two differ, choose the one
the page supports; if neither is supported, give an empty string, false or an empty
list. Copy quotes exactly as they appear in the page, word for word.
Answer only with JSON matching the schema."""

CRITIC: Task[tuple[str, str, str], Extracted] = Task(
    name="deal-critic",
    version="1",
    system=CRITIC_SYSTEM,
    render=lambda x: (
        f"Announcement:\n\n{x[0]}\n\nExtraction A:\n{x[1]}\n\nExtraction B:\n{x[2]}"
    ),
    output=Extracted,
)

PANEL_TASKS = {
    "a": f"{EXTRACT.name}-a",
    "b": f"{EXTRACT.name}-b",
    "critic": CRITIC.name,
}


def drafts_dir(storage: LocalStorage) -> Path:
    return storage.state(APPLICATION) / "deal-drafts"


def load_drafts(storage: LocalStorage) -> dict[str, Draft]:
    folder = drafts_dir(storage)
    if not folder.exists():
        return {}
    drafts = {}
    for path in sorted(folder.glob("*.yaml")):
        if path == failures_path(storage):  # the failures list shares the folder
            continue
        draft = Draft.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        drafts[draft.deal.id] = draft
    return drafts


def save_draft(storage: LocalStorage, draft: Draft) -> Path:
    folder = drafts_dir(storage)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{draft.deal.id}.yaml"
    data = draft.model_dump(mode="json", exclude_defaults=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path


def failures_path(storage: LocalStorage) -> Path:
    return drafts_dir(storage) / "failed.yaml"


def load_failures(storage: LocalStorage) -> dict[str, dict[str, str]]:
    path = failures_path(storage)
    if not path.exists():
        return {}
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def _save_failures(storage: LocalStorage, failures: dict[str, dict[str, str]]) -> None:
    path = failures_path(storage)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(failures, sort_keys=True, allow_unicode=True))


def record_failure(storage: LocalStorage, url: str, error: str, today: date) -> None:
    """Keep links that produced no draft, so a blocked page is not forgotten."""
    failures = load_failures(storage)
    failures[url] = {"error": error.splitlines()[0][:300], "date": today.isoformat()}
    _save_failures(storage, failures)


def clear_failure(storage: LocalStorage, url: str) -> None:
    failures = load_failures(storage)
    if failures.pop(url, None) is not None:
        _save_failures(storage, failures)


def fetch_page(url: str) -> str:
    with default_client(timeout_s=30.0) as http:
        return page_text(get_text(http, url, name=url))


def keep_page(storage: LocalStorage, url: str, text: str) -> None:
    folder = drafts_dir(storage) / "pages"
    folder.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(url.encode()).hexdigest()[:16]
    (folder / f"{name}.txt").write_text(f"{url}\n\n{text}", encoding="utf-8")


async def extract(text: str, item_id: str, model: str | None = None) -> Extracted:
    storage = LocalStorage()
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["state_dir"] = str(storage.path("state/llm"))
    if model is not None:  # compare models: use only this one, local and free
        raw["models"].setdefault(model, {"provider": "ollama"})
        raw["tasks"][EXTRACT.name]["models"] = [model]
    config = parse_config(raw)
    async with open_harness(config) as runner:
        [result] = await runner.run(EXTRACT, [(item_id, text)])
    if result.outcome is not Outcome.OK or result.output is None:
        raise SourceError(f"extraction failed: {result.outcome.value}: {result.error}")
    return result.output


def _panel_config(
    storage: LocalStorage, models: dict[str, str] | None
) -> dict[str, Any]:
    """Harness config for the panel; roles' models come from llm.yaml unless given."""
    raw: dict[str, Any] = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["state_dir"] = str(storage.path("state/llm"))
    for role, task_name in PANEL_TASKS.items():
        if models is not None and role in models:
            raw["models"].setdefault(models[role], {"provider": "ollama"})
            raw["tasks"][task_name]["models"] = [models[role]]
    return raw


async def panel_extract(
    page: str,
    item_id: str,
    models: dict[str, str] | None = None,
    *,
    client: ModelClient | None = None,
    provider: TracerProvider | None = None,
) -> tuple[Extracted, list[str]]:
    """Two extractors read the page independently; a third model chooses per field.

    Each role runs in its own invoke_agent span, so the trace shows the panel as
    branches under one item. The code checks still run afterwards.
    """
    config = parse_config(_panel_config(LocalStorage(), models))
    role_model = {r: config.tasks[n].models[0] for r, n in PANEL_TASKS.items()}
    async with open_harness(config, client=client, provider=provider) as runner:
        tracer = runner.tracer
        candidates: dict[str, Extracted | None] = {}
        with agent_span(tracer, "deal-panel", item_id):
            for role in ("a", "b"):
                task: Task[str, Extracted] = dataclasses.replace(
                    EXTRACT, name=f"{EXTRACT.name}-{role}"
                )
                with agent_span(tracer, f"extractor-{role}", role_model[role]):
                    [result] = await runner.run(task, [(item_id, page)])
                candidates[role] = result.output
            a, b = candidates["a"], candidates["b"]
            if a is None and b is None:
                raise SourceError("both extractors failed")
            shown = [c.model_dump_json() if c else "(no extraction)" for c in (a, b)]
            with agent_span(tracer, "critic", role_model["critic"]):
                both: tuple[str, str, str] = (page, shown[0], shown[1])
                [judged] = await runner.run(CRITIC, [(item_id, both)])
    final = judged.output or a or b
    assert final is not None
    notes = panel_notes(a, b, final)
    if judged.output is None:
        notes.append("the critic failed; used the first available extraction")
    return final, notes


def add(
    url: str,
    text_file: Path | None,
    today: date,
    model: str | None = None,
    mode: str = "single",
) -> Draft:
    storage = LocalStorage()
    text = text_file.read_text(encoding="utf-8") if text_file else fetch_page(url)
    if not text.strip():
        raise SourceError("the page has no readable text; save it and use --text-file")
    keep_page(storage, url, text)
    page = text[:MAX_PAGE_CHARS]
    orgs = load_dataset().orgs
    if mode == "panel":
        extracted, notes = asyncio.run(panel_extract(page, url))
        draft = draft_deal(extracted, text, url, orgs, today)
        draft = draft.model_copy(update={"panel": notes})
        return _store(storage, draft, url)
    extracted = asyncio.run(extract(page, url, model))
    draft = draft_deal(extracted, text, url, orgs, today)
    fixable = [p for p in draft.problems if "used the page's" not in p]
    if fixable:
        # One corrective pass: show the model what the checks found, as the
        # harness does for invalid JSON. The better of the two drafts is kept.
        retry = asyncio.run(extract(page + _feedback(fixable), url, model))
        second = draft_deal(retry, text, url, orgs, today)
        if len(second.problems) < len(draft.problems):
            draft = second
    return _store(storage, draft, url)


def _store(storage: LocalStorage, draft: Draft, url: str) -> Draft:
    drafts = load_drafts(storage)
    approved = load_dataset().deals
    merged = reconcile(draft, [*approved, *drafts.values()])
    if merged is draft:  # a new deal: give it an id nothing else uses
        taken = [d.id for d in approved] + list(drafts)
        merged = draft.model_copy(update={"deal": unique_id(draft.deal, taken)})
    save_draft(storage, merged)
    clear_failure(storage, url)
    return merged


def _feedback(problems: list[str]) -> str:
    listed = "\n".join(f"- {p}" for p in problems)
    return (
        "\n\nA previous extraction from this page had these problems:\n"
        f"{listed}\nCopy quotes word for word from the page above, and leave a "
        "field empty when the page does not state it."
    )


def approve(deal_id: str, status: Status | None, data_dir: Path = DATA_DIR) -> Deal:
    storage = LocalStorage()
    drafts = load_drafts(storage)
    if deal_id not in drafts:
        raise KeyError(f"no draft named {deal_id}")
    draft = drafts[deal_id]
    if draft.problems or draft.conflicts:
        raise ValueError(
            "resolve the draft's problems and conflicts first (edit the draft file, "
            "then remove them)"
        )
    deal = draft.deal.model_copy(
        update={"reviewed": True} | ({"status": status} if status else {})
    )
    deal = Deal.model_validate(deal.model_dump())
    path = data_dir / "deals.yaml"
    existing = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    replaced = draft.updates or deal.id
    kept = [d for d in existing if d.get("id") != replaced]
    kept.append(deal.model_dump(mode="json", exclude_defaults=True))
    before = path.read_text(encoding="utf-8")
    path.write_text(
        DEALS_HEADER + yaml.safe_dump(kept, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    try:
        load_dataset(data_dir)  # references and uniqueness, checked now
    except Exception:
        path.write_text(before, encoding="utf-8")  # leave the file as it was
        raise
    (drafts_dir(storage) / f"{deal_id}.yaml").unlink()
    return deal


def queue(storage: LocalStorage) -> Queue:
    return Queue(
        drafts_dir(storage) / "queue.json",
        storage.results(APPLICATION) / "queue.html",
    )


def run_batch(
    urls: list[str],
    today: date,
    model: str | None = None,
    mode: str = "single",
) -> Queue:
    """Process links one at a time, recording each one's state as it changes."""
    storage = LocalStorage()
    with exclusive(queue(storage).path):
        work = queue(storage)  # read after taking the lock, never before
        work.add(urls)
        _process(work, storage, today, model, mode)
    return work


def _process(
    work: Queue, storage: LocalStorage, today: date, model: str | None, mode: str
) -> None:
    for item in work.pending():
        item.state, item.started = "running", datetime.now(UTC).isoformat()
        item.seconds = item.draft = item.error = None
        work.save()
        began = time.monotonic()
        try:
            draft = add(item.url, None, today, model, mode)
        except (SourceError, ValidationError) as e:
            record_failure(storage, item.url, str(e), today)
            item.state, item.error = "failed", str(e).splitlines()[0][:200]
        else:
            item.state, item.draft = "drafted", draft.deal.id
            item.problems = len(draft.problems) + len(draft.conflicts)
        item.seconds = time.monotonic() - began
        work.save()


def show(draft: Draft) -> str:
    deal = draft.deal
    lines = [
        f"draft {deal.id}" + (f" (updates {draft.updates})" if draft.updates else ""),
        f"  {deal.pharma} + {deal.partner}, {deal.announced}",
        f"  types: {', '.join(deal.deal_types)}; layer: {deal.layer}; area: {deal.area}",
        f"  terms: {deal.terms}",
        f"  upfront: {deal.upfront.millions if deal.upfront else '-'}  "
        f"headline: {deal.headline.millions if deal.headline else '-'} (millions)",
        f"  sources: {', '.join(str(s.url) for s in deal.sources)}",
    ]
    lines += [f"  quote [{k}]: {v}" for k, v in draft.quotes.items()]
    lines += [f"  PANEL: {n}" for n in draft.panel]
    lines += [f"  PROBLEM: {p}" for p in draft.problems]
    lines += [
        f"  CONFLICT {c.field}: {c.current!r} vs {c.proposed!r} ({c.source})"
        for c in draft.conflicts
    ]
    return "\n".join(lines)
