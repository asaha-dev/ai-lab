"""A visible queue for batch deal intake.

`deal batch` records every link's state in queue.json in the data root and
rewrites a small self-refreshing HTML page after each change, so the work in
progress can be watched in a browser next to the landscape page. The page is a
local tool: it is written next to the page but never linked from a public build.
"""

from __future__ import annotations

import fcntl
import html
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

State = Literal["queued", "running", "drafted", "failed"]


class QueueItem(BaseModel):
    url: str
    state: State = "queued"
    started: str | None = None
    seconds: float | None = None
    draft: str | None = None  # draft id when drafted
    problems: int = 0  # checks the draft failed
    error: str | None = None  # why no draft was produced


class QueueBusy(RuntimeError):
    """Another batch holds the queue."""


@contextmanager
def exclusive(
    path: Path,
    busy: str = "another deal batch is running; wait for it or stop it first",
) -> Iterator[None]:
    """Hold a lock beside ``path`` for one batch at a time.

    Each batch keeps the queue in memory and saves it whole, so two batches at
    once overwrite each other's progress and compete for the CPU. The lock is
    released when the process exits, including after a crash.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / f"{path.name}.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise QueueBusy(busy) from e
        yield


class Queue:
    """Queue state on disk; every change is written immediately."""

    def __init__(self, path: Path, page: Path) -> None:
        self.path = path
        self.page = page
        self.items: list[QueueItem] = []
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.items = [QueueItem.model_validate(i) for i in raw]

    def add(self, urls: Sequence[str]) -> int:
        """Queue links not already waiting or done; failed links are retried."""
        current = {i.url: i for i in self.items}
        added = 0
        for url in urls:
            item = current.get(url)
            if item is None:
                self.items.append(QueueItem(url=url))
                added += 1
            elif item.state == "failed":
                item.state, item.error = "queued", None
                added += 1
        self.save()
        return added

    def pending(self) -> list[QueueItem]:
        return [i for i in self.items if i.state in ("queued", "running")]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = [i.model_dump(exclude_defaults=True) for i in self.items]
        self.path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        self.page.parent.mkdir(parents=True, exist_ok=True)
        self.page.write_text(render_queue(self.items, datetime.now(UTC)), "utf-8")


_COLOURS: dict[State, str] = {
    "queued": "#6b7280",
    "running": "#2563eb",
    "drafted": "#15803d",
    "failed": "#b91c1c",
}


def render_queue(items: Sequence[QueueItem], now: datetime) -> str:
    """The queue as a page that reloads itself every 10 seconds."""
    counts = Counter(i.state for i in items)
    done = [i.seconds for i in items if i.seconds is not None]
    average = f"{sum(done) / len(done):.0f} s per link" if done else "no timings yet"
    summary = " · ".join(f"{counts.get(s, 0)} {s}" for s in _COLOURS)
    rows = []
    for n, item in enumerate(items, start=1):
        url = html.escape(item.url)
        detail = ""
        if item.draft:
            extra = f", {item.problems} problems" if item.problems else ""
            detail = html.escape(f"{item.draft}{extra}")
        elif item.error:
            detail = html.escape(item.error)
        seconds = f"{item.seconds:.0f} s" if item.seconds is not None else ""
        colour = _COLOURS[item.state]
        rows.append(
            f"<tr><td>{n}</td><td><a href='{url}'>{url}</a></td>"
            f"<td><b style='color:{colour}'>{item.state}</b></td>"
            f"<td>{seconds}</td><td>{detail}</td></tr>"
        )
    stamp = now.strftime("%Y-%m-%d %H:%M:%S UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<title>Deal intake queue</title>
<style>
body {{ font: 15px/1.5 system-ui, sans-serif; margin: 2rem; color: #111; }}
table {{ border-collapse: collapse; width: 100%; font-size: .87rem; }}
th, td {{ border-bottom: 1px solid #ddd; padding: .35rem .5rem; text-align: left;
  vertical-align: top; }}
td:nth-child(2) {{ max-width: 38rem; overflow-wrap: anywhere; }}
.muted {{ color: #6b7280; }}
</style></head><body>
<p><a href="index.html">← Landscape page</a></p>
<h1>Deal intake queue</h1>
<p>{summary} · {average}</p>
<p class="muted">Updated {stamp}; this page reloads every 10 seconds.
Review drafts with <code>research-landscape deal list</code>.</p>
<table><thead><tr><th>#</th><th>Link</th><th>State</th><th>Time</th>
<th>Draft or error</th></tr></thead><tbody>
{"".join(rows)}
</tbody></table></body></html>
"""
